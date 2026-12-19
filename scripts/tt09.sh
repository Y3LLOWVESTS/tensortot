set -euo pipefail
umask 077
export LC_ALL=C
cd "$(dirname "$0")/.."
mode="${1:-all}"
case "$mode" in
  review|stock)
    last=evidence/tt09
    if [[ -f runs/tt09/latest ]]; then
      last="$(cat runs/tt09/latest)"
      [[ "$last" =~ ^runs/tt09/launch\.[a-zA-Z0-9]+$ && ! -L "$last" ]] || exit 1
    fi
    if [[ "$mode" == review ]]; then
      cat "$last/summary.txt"
      if [[ -f "$last/stock-summary.txt" ]]; then cat "$last/stock-summary.txt"; fi
      exit 0
    fi
    [[ -f "$last/cases.jsonl" ]] || { echo 'Run bash scripts/tt09.sh first.' >&2; exit 1; } ;;
  all|check|full|tiny|smol|speed) ;;
  *) echo 'Use all, full, tiny, smol, speed, stock, review or check.' >&2; exit 2 ;;
esac
[[ "$(uname -sm)" == "Darwin x86_64" && "$(rustc -C target-cpu=native --print cfg)" == *'target_feature="avx2"'* ]] || { echo 'Expected Intel macOS with AVX2.' >&2; exit 1; }
tiny="${TINY_GGUF:-models/stories15M-q4_0.gguf}"
smol="${SMOL_GGUF:-models/SmolLM2-135M-Instruct-Q4_K_M.gguf}"
if [[ ! -f "$tiny" && -z "${TINY_GGUF:-}" ]]; then tiny="$HOME/Downloads/stories15M-q4_0.gguf"; fi
if [[ ! -f "$smol" && -z "${SMOL_GGUF:-}" ]]; then smol="$HOME/Downloads/SmolLM2-135M-Instruct-Q4_K_M.gguf"; fi
if [[ "$mode" == smol ]]; then tiny=""; fi
if [[ "$mode" == tiny ]]; then smol=""; fi
if [[ "$mode" == stock ]]; then
  if ! grep -q '"model":"tiny"' "$last/cases.jsonl"; then tiny=""; fi
  if ! grep -q '"model":"smol"' "$last/cases.jsonl"; then smol=""; fi
fi
if [[ -n "$smol" && ! -f "$smol" && -z "${SMOL_GGUF:-}" && "$mode" != smol && "$mode" != stock ]]; then
  echo 'SmolLM2 not found, running TinyStories only.'
  smol=""
fi
td=skip
sd=skip
if [[ -n "$tiny" ]]; then
  [[ -f "$tiny" ]] || { echo 'Set TINY_GGUF to the TinyStories file.' >&2; exit 1; }
  td="$(shasum -a 256 < "$tiny" | cut -d ' ' -f1)"
  [[ "$td" == 6151b1929d7f5aa3385d9ddef3393e55587c0a55de661562322bc51dfda93a04 ]] || { echo "TinyStories digest mismatch." >&2; exit 1; }
fi
if [[ -n "$smol" ]]; then
  [[ -f "$smol" ]] || { echo 'Set SMOL_GGUF to the SmolLM2 file.' >&2; exit 1; }
  sd="$(shasum -a 256 < "$smol" | cut -d ' ' -f1)"
  [[ "$sd" == 2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d ]] || { echo "SmolLM2 digest mismatch." >&2; exit 1; }
fi
shasum -a 256 -q -c native/tt09/reference.sha256
for d in build runs build/tt09 runs/tt09; do
  [[ ! -L "$d" ]] || exit 1
  mkdir -p "$d"
done
if [[ "$mode" == stock ]]; then
  bash scripts/tt09-stock.sh "$last" "$tiny" "$smol"
  exit 0
fi
build="$(mktemp -d build/tt09/tmp.XXXXXX)"
trap 'rm -rf "$build"' EXIT
{
  rustc -Vv
  sw_vers -productVersion
  uname -m
  rustc -C target-cpu=native --print cfg | grep '^target_feature='
  echo 'rustc --edition=2021 -C opt-level=3 -C target-cpu=native -C overflow-checks=yes'
  shasum -a 256 scripts/tt09.sh native/tt09/*.rs native/tt09/reference.sha256
} > "$build/key"
bin="build/tt09/lab-$(shasum -a 256 < "$build/key" | cut -d ' ' -f1)"
[[ ! -L "$bin" ]] || exit 1
if [[ ! -x "$bin" ]]; then
  rustc --edition=2021 -C opt-level=3 -C target-cpu=native -C overflow-checks=yes native/tt09/main.rs -o "$build/lab"
  mv "$build/lab" "$bin"
fi
if [[ "$mode" == check ]]; then echo 'TT09 build and input checks passed.'; exit 0; fi
out="$(mktemp -d runs/tt09/launch.XXXXXX)"
echo "TT09 | $out | $mode"
{
  cat "$build/key"
  printf 'tiny=%s\nsmol=%s\nmode=%s\nthreads=4\n' "$td" "$sd" "$mode"
  shasum -a 256 "$bin"
} > "$out/build.txt"
"$bin" "$tiny" "$smol" "$out" "$mode" | tee "$out/summary.txt"
(cd "$out" && shasum -a 256 decode.tsv cases.jsonl build.txt > inputs.sha256)
printf '%s\n' "$out" > "$out/latest"
mv "$out/latest" runs/tt09/latest
if [[ "${TT09_STOCK:-1}" == 1 ]]; then
  if ! bash scripts/tt09-stock.sh "$out" "$tiny" "$smol"; then
    echo 'llama.cpp comparison incomplete. Rust results saved. Retry with bash scripts/tt09.sh stock.' | tee "$out/stock-summary.txt"
  fi
fi
