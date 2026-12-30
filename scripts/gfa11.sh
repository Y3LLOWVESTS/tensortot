#!/bin/bash
set -euo pipefail
umask 077
export LC_ALL=C
kit="$(cd "$(dirname "$0")/.." && pwd)"
mode="${1:-quick}"
gold="$kit/evidence/gfa11"
case "$mode" in
    review) cat "$gold/summary.txt"; exit 0;;
    check|quick|slice|field|draft|fresh|wide|edit|ffn|cold) ;;
    *) echo "Use check, quick, field, slice, fresh, wide, ffn, cold, draft, edit or review" >&2; exit 2;;
esac
root="${GFA11_ROOT:-$kit}"
cd "$root"
root="$PWD"
[[ "$(uname -s)/$(uname -m)" == Darwin/x86_64 ]] || { echo "Intel macOS required" >&2; exit 1; }
cap="${GFA_CAPTURE:-$root/runs/gfa08/capture.vnUtXQ}"
if [[ "${GFA11_ARCHIVE:-0}" == 1 ]]; then
    shasum -a 256 -c -s "$gold/baseline.sha256"
    echo "LOCK   | archived binaries, inputs and reports match"
else
    awk '$2 ~ /^(native|scripts|src)\//' "$gold/baseline.sha256" | shasum -a 256 -s -c -
    if [[ "$mode" != draft && "$mode" != edit && "$mode" != field ]]; then
        if [[ "${GFA11_REGENERATED:-0}" == 1 ]]; then
            (cd "$cap" && shasum -a 256 -s -c capture.sha256)
            grep -qx "engine_kind=ollama" "$cap/provenance.txt"
            grep -qx "engine_commit=f15458bf676886a48e2d8792f8cf6735fae19794" "$cap/provenance.txt"
            grep -qx "steps=4" "$cap/provenance.txt"
            grep -qx "lanes=8" "$cap/provenance.txt"
            grep -qx "model_bytes=15686273440" "$cap/provenance.txt"
            grep -q "^CAPTURE PASS" "$cap/capture.txt"
            [[ "$(stat -f %z "$cap/activations.f32")" == 851968 && "$(stat -f %z "$cap/activations.q8k")" == 242944 ]]
            echo "GFA11 | independent regenerated capture (not archive equality)"
        else
            awk '$2 ~ /activations\.(f32|q8k)$/ {sub(/^.*\//,"",$2);print $1 "  " $2}' "$gold/baseline.sha256" | (cd "$cap" && shasum -a 256 -s -c -)
        fi
    fi
    echo "GFA11 | source checks passed, local binaries"
fi
if [[ "$mode" == check ]]; then exit 0; fi
pin="$root/build/gfa08/ollama-f15458bf676886a48e2d8792f8cf6735fae19794"
src="$pin/_deps/llama_cpp-src"
native="$kit/native/gfa11"
cfg="$root/build/gfa10"
model="${GFA_MODEL:-$root/models/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf}"
if [[ -z "${GFA_MODEL:-}" && ! -f "$model" ]]; then model="$HOME/Downloads/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"; fi
tiny="$root/models/SmolLM2-135M-Instruct-Q4_K_M.gguf"
if [[ "$mode" != draft && "$mode" != edit ]]; then
    [[ -f "$model" && "$(stat -f '%z' "$model")" == 15686273440 ]] || { echo "Expected the Glimmer INT4 Q4_K fixture" >&2; exit 1; }
    before="$(stat -f '%d:%i:%m:%z' "$model")"
fi
if [[ "$mode" == quick || "$mode" == draft || "$mode" == edit ]]; then
    [[ "$(shasum -a 256 "$tiny" | awk '{print $1}')" == 2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d ]] || { echo "SmolLM2 fixture mismatch" >&2; exit 1; }
fi
base="${GFA11_OUT:-$kit/runs/gfa11}"
mkdir -p "$base"
run="$(mktemp -d "$base/run.XXXXXX")"
run="$(cd "$run" && pwd)"
bin="$(mktemp -d "${TMPDIR:-/tmp}/gfa11.XXXXXX")"
trap 'rm -f "$bin/field" "$bin/inventory" "$bin/adapter"; rmdir "$bin" 2>/dev/null || true' EXIT
{
    echo "mode=$mode"
    if [[ "$mode" != draft && "$mode" != edit && "$mode" != field ]]; then
        echo "capture_mode=${GFA11_REGENERATED:-0}"
        shasum -a 256 "$cap/activations.f32" "$cap/activations.q8k"
    fi
    echo "Glimmer_identity=${before:-unused} full_hash=skip"
    rustc --version
    /usr/bin/c++ --version | head -1
    (cd "$kit" && shasum -a 256 scripts/gfa11.sh native/gfa11/* evidence/gfa11/baseline.sha256)
} > "$run/provenance.txt"
if [[ "$mode" != field ]]; then
    /usr/bin/c++ -std=c++17 -O3 -mavx2 -mfma -mf16c -Wno-deprecated-declarations -I"$root/native/gfa10" -I"$src/include" -I"$src/ggml/include" "$native/probe.cpp" "$cfg/libggml-cpu.1.dylib" "$pin"/bin/{libllama,libggml,libggml-base}.dylib -Wl,-rpath,"$cfg" -Wl,-rpath,"$pin/bin" -o "$bin/adapter"
fi
if [[ "$mode" == field || "$mode" == quick ]]; then
    rustc --edition 2021 -O -C overflow-checks=yes "$root/native/glimmer02/main.rs" -o "$bin/inventory"
    rustc --edition 2021 -O -C overflow-checks=yes "$native/field.rs" -o "$bin/field"
fi
export DYLD_LIBRARY_PATH="$cfg:$pin/bin" GGML_CPU_TILED_MM_FORCE=0
unset GFA11_CONTROL GFA11_EDIT GFA11_COLD
{
    if [[ "$mode" == cold || "$mode" == ffn ]]; then
        GFA11_COLD=1 GGML_CPU_TILED_MM=1 "$bin/adapter" ffn "$model" "$cap" "$run/cold.tsv"
    fi
    if [[ "$mode" == ffn ]]; then
        GGML_CPU_TILED_MM=1 "$bin/adapter" ffn "$model" "$cap" "$run/ffn.tsv"
    fi
    if [[ "$mode" == fresh || "$mode" == quick ]]; then
        GGML_CPU_TILED_MM=1 "$bin/adapter" fresh "$model" "$cap" "$run/fresh.tsv"
    fi
    if [[ "$mode" == wide || "$mode" == quick ]]; then
        GGML_CPU_TILED_MM=1 "$bin/adapter" wide "$model" "$cap" "$run/wide.tsv"
    fi
    if [[ "$mode" == slice || "$mode" == quick ]]; then
        GGML_CPU_TILED_MM=1 "$bin/adapter" slice "$model" "$cap" "$run/slice.tsv"
    fi
    if [[ "$mode" == field || "$mode" == quick ]]; then
        "$bin/inventory" "$model" "$run" inventory > "$run/inventory.txt"
        "$bin/field" "$model" "$run/tensors.tsv" "$run/fields.tsv"
        awk -F '\t' '$2=="plain"{sum+=$5} END{printf "DECODE | plain integer rANS %d us for 718848 B raw across three held-out slices\n",sum}' "$run/fields.tsv"
    fi
    if [[ "$mode" == draft || "$mode" == quick ]]; then
        echo "SmolLM2 | stock vector path, greedy 32 decisions, mirrored, decode only"
        GGML_CPU_TILED_MM=0 "$bin/adapter" draft "$tiny" "$run/draft.tsv"
        echo "SmolLM2 | stock tiled control on repeat, independent greedy reference"
        GFA11_CONTROL=1 GGML_CPU_TILED_MM=1 "$bin/adapter" draft "$tiny" "$run/tiled.tsv"
    fi
    if [[ "$mode" == edit || "$mode" == quick ]]; then
        GFA11_EDIT=1 GGML_CPU_TILED_MM=0 "$bin/adapter" draft "$tiny" "$run/edit.tsv"
    fi
} | tee "$run/summary.txt"
if [[ "$mode" != draft && "$mode" != edit ]]; then
    [[ "$before" == "$(stat -f '%d:%i:%m:%z' "$model")" ]] || { echo "Glimmer metadata changed" >&2; exit 1; }
fi
echo "$run"
