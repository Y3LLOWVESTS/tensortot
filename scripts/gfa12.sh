#!/bin/bash
set -euo pipefail
umask 077
export LC_ALL=C
cd "$(dirname "$0")/.."
mode="${1:-run}"
case "$mode" in
    review) cat evidence/gfa12/summary.txt; exit 0;;
    build|run|stock|trial|verify) ;;
    *) echo "Use build, verify, run, stock, trial or review" >&2; exit 2;;
esac
pin=f15458bf676886a48e2d8792f8cf6735fae19794
engine="${GFA12_ENGINE:-$PWD/build/gfa08/ollama-$pin}"
name=Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
model="${GFA_MODEL:-$PWD/models/$name}"
if [[ -z "${GFA_MODEL:-}" && ! -f "$model" ]]; then model="$HOME/Downloads/$name"; fi
if [[ "$mode" == verify ]]; then GLIMMER_GGUF="$model" bash scripts/glimmer-model.sh; exit 0; fi
mkdir -p build/gfa12 runs/gfa12
d="$PWD/build/gfa12"
if [[ "$mode" == build || ! -x "$d/trial" || ! -x "$d/stock" || ! -f "$d/source.sha256" ]] || ! shasum -a 256 -s -c "$d/source.sha256"; then
    echo "Building CPU benchmark"
    GFA12_ENGINE="$engine" bash scripts/gfa12-build.sh > "$d/build.log" 2>&1 || { tail -16 "$d/build.log" >&2; exit 1; }
    shasum -a 256 native/gfa12/* native/gfa10/{fold.inc,layout.h} scripts/gfa12-build.sh "$engine"/bin/{libllama,libggml,libggml-base,libggml-cpu}.dylib > "$d/source.sha256"
fi
if [[ "$mode" == build ]]; then echo "GFA12 build PASS"; exit 0; fi
[[ -f "$model" && "$(stat -f %z "$model")" == 15686273440 ]] || { echo "Set GFA_MODEL to the pinned checkpoint" >&2; exit 1; }
fixture="${GFA12_FIXTURE:-repeat}"
steps="${GFA12_STEPS:-3}"
width="${GFA12_WIDTH:-extended}"
[[ "$fixture" == repeat || "$fixture" == story ]] || exit 2
[[ "$steps" =~ ^([1-9]|1[0-9]|2[0-9]|3[0-2])$ && "$width" =~ ^(1|8|16|24|extended)$ ]] || exit 2
[[ "$(df -Pk "$PWD" | awk 'END{print $4}')" -ge 4194304 ]] || { echo "Low disk space" >&2; exit 1; }
id="$(stat -f '%d:%i:%m:%z' "$model")"
if [[ "$mode" == trial ]]; then
    run="${2:?supply a completed stock run folder}"
    [[ -f "$run/ref.f32" && -f "$run/config" && -f "$run/stock.txt" ]] || exit 1
    [[ "$(cat "$run/config")" == "$fixture $steps $id" ]] || { echo "Fixture, steps or checkpoint mismatch"; exit 1; }
    grep -q '^stock decisions=' "$run/stock.txt"
    (cd "$run" && shasum -a 256 -s -c reference.sha256)
    cmp "$d/source.sha256" "$run/source.sha256"
    trial="$(mktemp -d "$run/trial.XXXXXX")"
else
    run="$(mktemp -d "$PWD/runs/gfa12/run.XXXXXX")"
    trial="$run"
    echo "$fixture $steps $id" > "$run/config"
    cp "$d/source.sha256" "$run/"
fi
echo "GFA12 | $trial | no automatic checkpoint hash"
export GGML_CPU_TILED_MM=0 GGML_CPU_TILED_MM_FORCE=0
if [[ "$mode" != trial ]]; then
    DYLD_LIBRARY_PATH="$engine/bin" "$d/stock" "$model" "$fixture" "$steps" "$run/ref.f32" 2>&1 | tee "$run/stock.txt"
    (cd "$run" && shasum -a 256 ref.f32 stock.txt config > reference.sha256)
fi
if [[ "$mode" == stock ]]; then exit 0; fi
[[ "$id" == "$(stat -f '%d:%i:%m:%z' "$model")" ]]
DYLD_LIBRARY_PATH="$d:$engine/bin" "$d/trial" "$model" "$fixture" "$run/ref.f32" "$width" 2>&1 | tee "$trial/trial.txt"
[[ "$id" == "$(stat -f '%d:%i:%m:%z' "$model")" ]]
bash scripts/gfa12-summary.sh "$run/stock.txt" "$trial/trial.txt" | tee "$trial/summary.txt"
