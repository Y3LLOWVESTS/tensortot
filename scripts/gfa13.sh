#!/bin/bash
set -euo pipefail
umask 077
export LC_ALL=C GGML_CPU_TILED_MM=0 GGML_CPU_TILED_MM_FORCE=0
cd "$(dirname "$0")/.."
action=${1:-run}
which_model=${2:-all}
case "$which_model" in tiny|smol|qwen|small|all) ;; *) echo "Use tiny, smol, small, qwen or all" >&2; exit 2;; esac
case "$action" in
    review|verify|build|run|stock|trial) ;;
    *) echo "bash scripts/gfa13.sh [review|build|verify|run|stock|trial] [tiny|smol|small|qwen|all]" >&2; exit 2;;
esac
d="$PWD/build/gfa13"
e=${GFA13_ENGINE:-"$d/runtime"}
if [[ "$action" == build || "$action" == run || "$action" == stock || "$action" == trial ]]; then
    mkdir -p "$d" runs/gfa13
    [[ $(df -Pk . | awk 'END{print $4}') -gt 3145728 ]] || { echo "Low disk space" >&2;exit 1; }
    echo "Building GFA13 on Intel macOS"
    bash scripts/gfa13-build.sh > "$d/build.log" 2>&1 || { tail -16 "$d/build.log" >&2;exit 1; }
    if [[ "$action" == build ]]; then echo "GFA13 build PASS"; exit 0; fi
    run=$(mktemp -d "$PWD/runs/gfa13/run.XXXXXX")
    echo "GFA13 | $run"
    {
        sw_vers
        uname -m
        rustc --version
        /usr/bin/cc --version | head -1
        cmake --version | head -1
        echo "fixture=repeat width=24 limit=24 threads=4 tiled=off"
        shasum -a 256 native/gfa13/* native/gfa12/draft.rs native/gfa10/{layout.h,fold.inc} native/gfa08/CMakeLists.txt scripts/gfa13*.sh third_party/gfa13/SHA256SUMS
        (cd "$e/bin" && shasum -a 256 lib{llama,ggml,ggml-cpu,ggml-base}.dylib)
        (cd "$d" && shasum -a 256 stock trial libggml-cpu.1.dylib)
    } > "$run/build.txt"
fi
if [[ "$action" == review ]]; then
    shasum -a 256 -s -c evidence/gfa13/SHA256SUMS
fi
benchmark_arm(){
    local arm=$1 path="$e/bin" output=ref.f32
    if [[ "$arm" == trial ]]; then path="$d:$path";output=trial.f32; fi
    [[ "$(stat -f '%d:%i:%m:%z' "$model")" == "$identity" ]]
    echo "$id | $arm"
    DYLD_LIBRARY_PATH="$path" "$d/$arm" "$model" repeat 24 "$out/$output" > "$out/$arm.txt" 2>&1 || { tail -3 "$out/$arm.txt" >&2;return 1; }
    [[ "$(stat -f '%d:%i:%m:%z' "$model")" == "$identity" ]]
    if [[ "$action" != run ]]; then tail -1 "$out/$arm.txt";fi
}
while read -r id name bytes nv sha; do
    [[ "$which_model" == all || "$which_model" == "$id" || ( "$which_model" == small && "$id" != qwen ) ]] || continue
    if [[ "$action" == review ]]; then
        for folder in evidence/gfa13/"$id"/*;do
            [[ -d "$folder" ]] || continue
            [[ "$(cat "$folder/model.sha256")" == "$sha" ]]
            printf '%s %s | ' "$id" "$(basename "$folder")"
            if [[ "$id" == qwen && -f "$folder/prefix.sha256" ]]; then
                bash scripts/gfa13-prefix.sh "$folder" "$nv"
            else
                bash scripts/gfa13-report.sh "$folder" "$nv"
            fi
        done
        continue
    fi
    case "$id" in tiny) model=${TINY_GGUF:-};; smol) model=${SMOL_GGUF:-};; qwen) model=${QWEN_GGUF:-};; esac
    if [[ -z "$model" ]]; then
        model="$PWD/models/$name"
        if [[ ! -f "$model" ]]; then model="$HOME/Downloads/$name"; fi
    fi
    [[ -f "$model" && "$(stat -f %z "$model")" == "$bytes" ]] || { echo "Missing or wrong size: $name" >&2;exit 1; }
    identity=$(stat -f '%d:%i:%m:%z' "$model")
    echo "Checking $name"
    digest=$(/usr/bin/openssl dgst -sha256 "$model" | awk '{print $NF}')
    [[ "$digest" == "$sha" ]] || { echo "$id SHA-256 mismatch" >&2;exit 1; }
    if [[ "$action" == verify ]]; then echo "$id SHA-256 PASS";continue;fi
    orders="stock-first trial-first"
    if [[ "$id" == qwen ]]; then orders=trial-first; fi
    if [[ "$action" != run ]]; then orders=single; fi
    for order in $orders; do
        out="$run/$id/$order"
        mkdir -p "$out"
        echo "$sha" > "$out/model.sha256"
        echo "$identity" > "$out/identity"
        case "$order" in
            stock-first) benchmark_arm stock;benchmark_arm trial;;
            trial-first) benchmark_arm trial;benchmark_arm stock;;
            single) benchmark_arm "$action";continue;;
        esac
        bash scripts/gfa13-compare.sh "$out" "$nv" | tee "$out/summary.txt"
    done
done < native/gfa13/models.tsv
