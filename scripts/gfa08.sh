#!/bin/bash
set -euo pipefail
umask 077
export LC_ALL=C
cd "$(dirname "$0")/.."
root="$PWD"
mode="${1:-capture}"
case "$mode" in capture|check|replay) ;; *) echo "Usage: bash scripts/gfa08.sh [capture|check|replay DIR]" >&2; exit 2;; esac
[[ "$(uname -m)" == x86_64 ]] || { echo "GFA08 requires Intel AVX2/F16C" >&2; exit 1; }
[[ -z "${GFA07_TRACE+x}" ]] || { echo "Unset GFA07_TRACE" >&2; exit 2; }
awk 'length($1)==64 {print}' evidence/gfa07b/manifest.txt | shasum -a 256 -c - >/dev/null
name=Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
model="${GFA_MODEL:-$root/models/$name}"
if [[ -z "${GFA_MODEL:-}" && ! -f "$model" ]]; then model="$HOME/Downloads/$name"; fi
[[ -f "$model" ]] || { echo "Set GFA_MODEL to the pinned Glimmer checkpoint" >&2; exit 1; }
model="$(cd "$(dirname "$model")" && pwd)/$(basename "$model")"
mkdir -p build/gfa08 runs/gfa08
rustc --edition=2021 -O -C overflow-checks=yes native/gfa08/prepare.rs -o build/gfa08/prepare
if [[ "$mode" == check ]]; then
  echo "PASS | GFA07B source hashes | Rust trace preparation compiled | capture not tested"
  exit 0
fi
if [[ "$mode" == capture ]]; then
  [[ $# -le 1 ]] || exit 2
  ollama="${GFA_OLLAMA_SRC:-}"
  src="${GFA_LLAMA_SRC:-}"
  if [[ -z "$src" && -z "$ollama" ]]; then
    for p in "$root/vendor/llama.cpp" "$HOME/Desktop/llama.cpp" "$HOME/llama.cpp"; do
      if [[ -f "$p/include/llama.h" ]]; then src="$p"; break; fi
    done
  fi
  if [[ -n "$ollama" ]]; then
    [[ -z "$src" && -f "$ollama/llama/server/CMakeLists.txt" ]] || { echo "Set exactly one valid engine source path" >&2; exit 1; }
    engine="$(cd "$ollama" && pwd)"
    engine_kind=ollama
    engine_option="-DGFA_OLLAMA_SRC=$engine"
  else
    [[ -n "$src" && -f "$src/include/llama.h" ]] || {
      echo "No compatible source checkout. Installed Ollama contains a Glimmer-capable runtime; its source is needed for the capture adapter. See docs/GFA08.md." >&2
      exit 1
    }
    engine="$(cd "$src" && pwd)"
    engine_kind=llama
    engine_option="-DGFA_LLAMA_SRC=$engine"
    if ! grep -R -q '"muse-glimmer"' "$engine/src"; then echo "Warning: this checkout does not explicitly advertise muse-glimmer; model loading may fail." >&2; fi
  fi
  sha="$(git -C "$engine" rev-parse HEAD)"
  [[ -z "$(git -C "$engine" status --porcelain --untracked-files=no)" ]] || { echo "Use a clean engine source checkout" >&2; exit 1; }
  steps="${GFA08_STEPS:-4}"
  [[ "$steps" =~ ^[2-9]$ ]] || { echo "GFA08_STEPS must be 2..9" >&2; exit 2; }
  out="$(mktemp -d "$root/runs/gfa08/capture.XXXXXX")"
  echo "GFA08 | $out"
  build="$root/build/gfa08/$engine_kind-$sha"
  cat > "$out/provenance.txt" <<META
engine_kind=$engine_kind
engine_commit=$sha
model=$model
model_bytes=$(stat -f %z "$model")
steps=$steps
lanes=8
capture=teacher_forced_cpu_layer0_gate_up
quantizer=ggml_cpu_Q8_K
META
  shasum -a 256 native/gfa08/*.cpp native/gfa08/*.rs native/gfa08/CMakeLists.txt scripts/gfa08.sh >> "$out/provenance.txt"
  if [[ ! -x "$build/bin/gfa08-capture" || native/gfa08/capture.cpp -nt "$build/bin/gfa08-capture" || native/gfa08/CMakeLists.txt -nt "$build/bin/gfa08-capture" ]]; then
    echo "Building CPU capture adapter (log: $out/build.log)"
    (
      cmake -S native/gfa08 -B "$build" -DCMAKE_BUILD_TYPE=Release "$engine_option"
      cmake --build "$build" --config Release --target gfa08-capture -j 2
    ) > "$out/build.log" 2>&1 || { tail -15 "$out/build.log" >&2; exit 1; }
  fi
  if [[ "$engine_kind" == ollama && -f "$engine/LLAMA_CPP_VERSION" ]]; then
    printf 'llama_cpp_pin=%s\n' "$(cat "$engine/LLAMA_CPP_VERSION")" >> "$out/provenance.txt"
  fi
  shasum -a 256 "$build/bin/gfa08-capture" >> "$out/provenance.txt"
  [[ "$(stat -f %z "$model")" == 15686273440 ]] || { echo "Glimmer file size mismatch" >&2; exit 1; }
  printf "Checkpoint size PASS | full SHA-256 SKIP (manual verify only)\n" | tee "$out/model-check.txt"
  "$build/bin/gfa08-capture" "$model" "$out" "$steps" 2> "$out/engine.log" | tee "$out/capture.txt"
  grep -q '^CAPTURE PASS' "$out/capture.txt"
  (cd "$out" && shasum -a 256 activations.f32 activations.q8k tokens.tsv provenance.txt capture.txt model-check.txt > capture.sha256)
else
  [[ $# == 2 && -d "$2" ]] || { echo "Usage: bash scripts/gfa08.sh replay RUN_DIRECTORY" >&2; exit 2; }
  out="$(cd "$2" && pwd)"
fi
(cd "$out" && shasum -a 256 -c capture.sha256 >/dev/null)
grep -q '^CAPTURE PASS' "$out/capture.txt"
build/gfa08/prepare "$out" | tee "$out/activation-stats.txt"
export GFA_MODEL="$model"
GFA07_TRACE="$out/trace.i8" bash scripts/gfa07.sh > "$out/replay.log"
replay="$(tail -1 "$out/replay.log")"
[[ -f "$replay/times.tsv" ]] || { echo "Missing GFA07 replay evidence" >&2; exit 1; }
cp "$replay"/{times.tsv,manifest.txt,report.txt} "$out/"
grep -A6 '^external_i8 ' "$out/report.txt"
predicted="$(awk '/^Combined predicted visits/ {print $5}' "$out/activation-stats.txt")"
observed="$(awk -F '\t' '$1=="external_i8" && $3=="combined" && $4==0 {print $6}' "$out/times.tsv")"
[[ "$predicted" == "$observed" ]] || { echo "Combined visit accounting mismatch: $predicted vs $observed" >&2; exit 1; }
awk -F '\t' '$1=="external_i8" && $4==0 {visits[$3]=$6} END {
  if (!visits["packed"] || !visits["shared8"] || !visits["adaptive"] || !visits["combined"]) exit 1
  printf "Combined | %.2f%% fewer logical visits vs packed | %.2f%% vs shared8\n",100*(1-visits["combined"]/visits["packed"]),100*(1-visits["combined"]/visits["shared8"])
  printf "Adaptive | %.2f%% fewer logical visits vs packed | %.2f%% vs shared8\n",100*(1-visits["adaptive"]/visits["packed"]),100*(1-visits["adaptive"]/visits["shared8"])
}' "$out/times.tsv" | tee "$out/visit-summary.txt"
echo "PASS | captured Q8_K codes | GFA07 packed-reference bitwise check | no native logit equivalence claim | $out"
