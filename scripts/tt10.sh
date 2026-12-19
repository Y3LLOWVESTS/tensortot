set -euo pipefail
umask 077
export LC_ALL=C
cd "$(dirname "$0")/.."
mode="${1:-run}"
case "$mode" in
  review)
    last=evidence/tt10
    if [[ -f runs/tt10/latest ]]; then
      last="$(cat runs/tt10/latest)"
      [[ "$last" =~ ^runs/tt10/launch\.[a-zA-Z0-9]+$ && ! -L "$last" ]] || exit 1
    fi
    cat "$last/summary.txt"
    if [[ -f "$last/agreement.txt" ]]; then cat "$last/agreement.txt"; fi
    exit 0 ;;
  run|full|check|empty) ;;
  *) echo 'Use run, full, check, empty, or review.' >&2; exit 2 ;;
esac
cfg="$(rustc -C target-cpu=native --print cfg)"
[[ "$(uname -sm)" == "Darwin x86_64" && "$cfg" == *'target_feature="avx2"'* ]] || { echo 'This batch requires an Intel Mac with AVX2.' >&2; exit 1; }
tiny="${TINY_GGUF:-models/stories15M-q4_0.gguf}"
smol="${SMOL_GGUF:-models/SmolLM2-135M-Instruct-Q4_K_M.gguf}"
if [[ ! -f "$tiny" && -z "${TINY_GGUF:-}" ]]; then tiny="$HOME/Downloads/stories15M-q4_0.gguf"; fi
if [[ ! -f "$smol" && -z "${SMOL_GGUF:-}" ]]; then smol="$HOME/Downloads/SmolLM2-135M-Instruct-Q4_K_M.gguf"; fi
digest_file(){
  [[ -f "$1" ]] && shasum -a 256 < "$1" | cut -d ' ' -f1
}
td=6151b1929d7f5aa3385d9ddef3393e55587c0a55de661562322bc51dfda93a04
sd=2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d
[[ "$(digest_file "$tiny")" == "$td" ]] || { echo 'Expected the TT09 TinyStories checkpoint. Set TINY_GGUF to that file.' >&2; exit 1; }
if [[ "$(digest_file "$smol")" != "$sd" ]]; then smol=-; sd=skip; fi
shasum -a 256 -q -c native/tt10/reference.sha256
for d in build runs build/tt10 runs/tt10; do
  [[ ! -L "$d" ]] || exit 1
  mkdir -p "$d"
done
build="$(mktemp -d build/tt10/tmp.XXXXXX)"
trap 'rm -rf "$build"' EXIT
lib=/Applications/Ollama.app/Contents/Resources
bridge=skip
if [[ "$mode" != empty && "${TT10_ROWS:-1}" == 1 && "$cfg" == *'target_feature="f16c"'* && "$cfg" == *'target_feature="fma"'* && "$(digest_file "$lib/libggml-base.1.dylib")" == 0262b6bd04e1947c2e4e8d21979bd71814bf514367e4f572c0c2b2f011645047 && "$(digest_file "$lib/libggml-cpu-haswell.so")" == 492e891fdba647d0bd3f90de666559b523143a7b75560db2e905ff023c91a50b ]]; then bridge=enabled; fi
flags=(--edition=2021 -C opt-level=3 -C target-cpu=native -C overflow-checks=yes)
{
  rustc -Vv
  sw_vers -productVersion
  uname -m
  echo "$cfg" | grep '^target_feature='
  echo "rustc ${flags[*]}"
  shasum -a 256 native/tt10/*.rs native/tt10/cases.tsv native/tt10/reference.sha256 scripts/tt10.*
} > "$build/key"
key="$(digest_file "$build/key")"
bin="build/tt10/lab-$key"
ref="build/tt10/rows-$key"
[[ ! -L "$bin" && ! -L "$ref" ]] || exit 1
if [[ ! -x "$bin" ]]; then
  rustc "${flags[@]}" native/tt10/main.rs -o "$build/lab"
  mv "$build/lab" "$bin"
fi
if [[ "$bridge" == enabled && ! -x "$ref" ]]; then
  rustc "${flags[@]}" -Clink-arg="-Wl,-rpath,$lib" native/tt10/reference.rs -o "$build/ref"
  mv "$build/ref" "$ref"
fi
if [[ "$mode" == check ]]; then echo "TT10 build and input checks passed | optional row comparison $bridge"; exit 0; fi
out="$(mktemp -d runs/tt10/launch.XXXXXX)"
reps=1
if [[ "$mode" == full ]]; then reps=2; fi
echo "TT10 | $out | $mode"
{
  cat "$build/key"
  printf 'tiny=%s\nsmol=%s\nmode=%s\nthreads=4\nrows=%s\n' "$td" "$sd" "$mode" "$bridge"
  shasum -a 256 "$bin"
  if [[ "$bridge" == enabled ]]; then shasum -a 256 "$ref" "$lib/libggml-base.1.dylib" "$lib/libggml-cpu-haswell.so"; fi
} > "$out/build.txt"
"$bin" "$tiny" "$out" "$reps" "$mode" | tee "$out/summary.txt"
if [[ "$mode" != empty ]]; then
  sources=("$out/tiny.jsonl")
  if [[ "$bridge" == enabled ]]; then
    if "$ref" "$lib" "$tiny" "$smol" "$out"; then
      sources+=("$out/native.jsonl")
      if [[ "$smol" == - ]]; then echo 'SmolLM2 unavailable or digest changed. Only TinyStories was compared.'; fi
    else
      echo 'Optional GGML arithmetic check failed. The Rust measurements are saved.' >&2
    fi
  else
    echo 'Optional GGML arithmetic check skipped. It requires the pinned Ollama libraries, FMA and F16C.'
  fi
  if command -v jq >/dev/null; then
    bash scripts/tt10-agreement.sh "$out" "${sources[@]}"
  else
    echo 'External comparisons skipped because jq is unavailable.'
  fi
fi
(cd "$out" && shasum -a 256 ./*) > "$build/digests"
mv "$build/digests" "$out/results.sha256"
printf '%s\n' "$out" > "$out/latest"
mv "$out/latest" runs/tt10/latest
