#!/bin/bash
set -euo pipefail
umask 077
export LC_ALL=C GGML_CPU_TILED_MM=0 GGML_CPU_TILED_MM_FORCE=0
cd "$(dirname "$0")/.."
stage=${1:-all}
profile=${2:-screen}
case "$stage" in 14|15|16|all) ;; *) echo "Use 14, 15, 16 or all" >&2;exit 2;; esac
case "$profile" in screen|full|review|build) ;; *) echo "Use screen, full, review or build" >&2;exit 2;; esac
[[ $# -le 2 ]] || { echo "Unexpected argument" >&2;exit 2; }
if [[ "$stage" == all ]];then stages="14 15 16";else stages="$stage";fi
if [[ "$profile" == review ]];then
    for num in $stages;do
        pointer="runs/gfa$num/latest"
        [[ -s "$pointer" ]] || { echo "GFA$num has no run yet";continue; }
        bash scripts/gfa-next-report.sh "$(cat "$pointer")"
    done
    exit 0
fi
reverse=${GFA_REVERSE:-0}
serial=${GFA_STOCK:-0}
[[ "$reverse" =~ ^[01]$ && "$serial" =~ ^[01]$ ]] || { echo "GFA_STOCK and GFA_REVERSE take 0 or 1" >&2;exit 2; }
[[ "$(uname -m)" == x86_64 && "$(uname)" == Darwin ]] || { echo "Intel macOS required" >&2;exit 1; }
[[ "$PWD" != *" "* ]] || { echo "Use a checkout path without spaces" >&2;exit 1; }
[[ $(df -Pk . | awk 'END{print $4}') -gt 3145728 ]] || { echo "Need more than 3 GiB free on this volume" >&2;exit 1; }
if [[ "$profile" != build ]];then
    read -r id name bytes nv sha < <(awk '$1=="qwen"{print}' native/gfa13/models.tsv)
    model=${QWEN_GGUF:-"$PWD/models/$name"}
    if [[ -z "${QWEN_GGUF:-}" && ! -f "$model" ]];then model="$HOME/Downloads/$name";fi
    [[ -f "$model" && "$(stat -f %z "$model")" == "$bytes" ]] || { echo "Set QWEN_GGUF to $name ($bytes bytes)" >&2;exit 1; }
    identity=$(stat -f '%d:%i:%m:%z' "$model")
fi
d="$PWD/build/gfa_next"
mkdir -p "$d"
old="$HOME/Desktop/tensortot/build/gfa08/ollama-f15458bf676886a48e2d8792f8cf6735fae19794"
if [[ -z "${GFA13_ENGINE:-}" && ! -f build/gfa13/runtime/ready && -f "$old/bin/libllama.dylib" && -f "$old/_deps/llama_cpp-build/ggml/src/CMakeFiles/ggml-cpu.dir/link.txt" ]];then
    if (cd "$old/bin" && sed -n '/  libllama.dylib$/,/  libggml-base.dylib$/p' "$OLDPWD/evidence/gfa13/environment.txt" | shasum -a 256 -s -c -) 2>/dev/null;then
        export GFA13_ENGINE="$old"
    fi
fi
e=${GFA13_ENGINE:-"$PWD/build/gfa13/runtime"}
echo "Preparing the CPU backend. Build log in build/gfa_next/build.log"
bash scripts/gfa-next-build.sh >"$d/build.log" 2>&1 || { tail -16 "$d/build.log" >&2;exit 1; }
if [[ "$profile" == build ]];then echo "Build complete";exit 0;fi
echo "Verifying $name once for this invocation"
[[ "$(/usr/bin/openssl dgst -sha256 "$model" | awk '{print $NF}')" == "$sha" ]] || { echo "Qwen SHA-256 mismatch" >&2;exit 1; }
if [[ "$serial" == 1 ]];then echo "Independent serial stock enabled. Large runs may take hours.";fi

prepare_fixture(){
    local fixture=$1 limit=$2 ref=$3 cap=$4 rounds=$5
    shift 5
    if [[ "$profile" == full ]];then rounds=$limit;fi
    local arms=("$@")
    if [[ "$serial" == 1 ]];then arms+=(stock:1:0:0);fi
    local i index item mode width flags adaptive maxrounds
    for ((i=0;i<${#arms[@]};i++));do
        index=$i
        if [[ "$reverse" == 1 ]];then index=$(( ${#arms[@]} - i - 1 ));fi
        item=${arms[$index]}
        IFS=: read -r mode width flags adaptive <<<"$item"
        maxrounds=$rounds
        if [[ "$mode" == stock ]];then maxrounds=$limit;fi
        printf '%s\t%s\t%s\t%d\t%d\t%d\t%d\t%d\t%d\n' "$fixture" "$mode" "$ref" "$limit" "$cap" "$width" "$flags" "$adaptive" "$maxrounds" >>"$run/plan.tsv"
    done
}

run_stage(){
    local num=$1 run out fixture mode ref limit cap width flags adaptive rounds binary path
    mkdir -p "runs/gfa$num"
    run=$(mktemp -d "$PWD/runs/gfa$num/$profile.XXXXXX")
    echo "GFA$num | $run"
    printf '%s\n' "$run" >"runs/gfa$num/latest"
    {
        echo "GFA$num profile=$profile reverse=$reverse stock=$serial model_sha256=$sha threads=4 tiled=off"
        git rev-parse HEAD 2>/dev/null || echo "source archive"
        sw_vers
        rustc --version
        /usr/bin/cc --version | head -1
        shasum -a 256 native/gfa_next/* native/gfa13/{common.hpp,stream.h,models.tsv} native/gfa12/draft.rs native/gfa10/{layout.h,fold.inc} scripts/gfa-next*.sh scripts/gfa1{4,5,6}.sh scripts/gfa13-runtime.sh third_party/gfa13/{engine.sha256,SHA256SUMS}
        (cd "$d" && shasum -a 256 stock trial libggml-cpu.1.dylib)
        (cd "$e/bin" && shasum -a 256 lib{llama,ggml,ggml-cpu,ggml-base}.dylib)
    } >"$run/build.txt"
    limit=64
    if [[ "$profile" == full ]];then limit=192;fi
    case "$num" in
        14) prepare_fixture repeat "$limit" w24 64 4 w24:24:0:0 panel24:24:1:0 panel48:48:1:0 panel64:64:1:0;;
        15) prepare_fixture repeat "$limit" panel64 64 4 panel64:64:1:0 reuse64:64:3:0 q6x4:64:5:0 both64:64:7:0;;
        16)
            prepare_fixture repeat 256 w24 256 12 w24:24:0:0 adaptive128:128:7:1 adaptive256:256:7:1
            limit=4
            if [[ "$profile" == full ]];then limit=24;fi
            for fixture in code story chat;do
                prepare_fixture "$fixture" "$limit" w24 256 "$limit" w24:24:0:0 adaptive256:256:7:1
            done;;
    esac
    while read -r fixture mode ref limit cap width flags adaptive rounds;do
        out="$run/$fixture/$mode"
        mkdir -p "$out"
        binary=trial;path="$d:$e/bin"
        if [[ "$mode" == stock ]];then binary=stock;path="$e/bin";fi
        echo "  $fixture / $mode | up to $limit tokens in $rounds passes"
        [[ "$(stat -f '%d:%i:%m:%z' "$model")" == "$identity" ]] || { echo "Model changed" >&2;exit 1; }
        if ! DYLD_LIBRARY_PATH="$path" "$d/$binary" "$model" "$fixture" "$limit" "$cap" "$width" "$flags" "$adaptive" "$rounds" "$out" >"$out/run.log" 2>&1;then
            tail -4 "$out/run.log" >&2
            echo "Stopped. Partial records retained at $run" >&2
            exit 1
        fi
        [[ "$(stat -f '%d:%i:%m:%z' "$model")" == "$identity" ]] || { echo "Model changed" >&2;exit 1; }
    done <"$run/plan.tsv"
    (cd "$run" && shasum -a 256 plan.tsv build.txt */*/{run.log,rounds.tsv,scores.tsv,prompt.ids,result.tsv} >SHA256SUMS)
    bash scripts/gfa-next-report.sh "$run" | tee "$run/summary.txt"
}
for num in $stages;do run_stage "$num";done
