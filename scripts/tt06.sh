set -euo pipefail
umask 077
export LC_ALL=C
cd "$(dirname "$0")/.."
case "${1:-all}" in
  review)
    folder=evidence/tt06
    if [[ -f runs/tt06/latest ]]; then folder="$(cat runs/tt06/latest)"; fi
    cat "$folder/summary.txt"
    exit 0 ;;
  all|check) ;;
  *) echo "Use all, check or review." >&2; exit 2 ;;
esac
[[ "$(uname -sm)" == "Darwin x86_64" && "$(rustc -C target-cpu=native --print cfg)" == *'target_feature="avx2"'* ]] || { echo 'Expected an Intel Mac with AVX2.' >&2; exit 1; }
model="${TINY_GGUF:-models/stories15M-q4_0.gguf}"
if [[ ! -f "$model" && -z "${TINY_GGUF:-}" ]]; then model="$HOME/Downloads/stories15M-q4_0.gguf"; fi
[[ -f "$model" ]] || { echo 'Set TINY_GGUF to stories15M-q4_0.gguf.' >&2; exit 1; }
digest="$(shasum -a 256 < "$model" | cut -d ' ' -f1)"
[[ "$digest" == 6151b1929d7f5aa3385d9ddef3393e55587c0a55de661562322bc51dfda93a04 ]] || { echo 'Wrong model digest.' >&2; exit 1; }
(cd native/tt04/baseline && shasum -a 256 -q -c ../ids.sha256)
for dir in build runs build/tt06 runs/tt06; do
  [[ ! -L "$dir" ]] || exit 1
  mkdir -p "$dir"
done
out="$(mktemp -d runs/tt06/launch.XXXXXX)"
{
  rustc -Vv
  sw_vers -productVersion
  uname -m
  printf 'model=%s\n' "$digest"
  rustc -C target-cpu=native --print cfg | grep '^target_feature='
  shasum -a 256 scripts/tt06.sh native/tt06/*.rs native/tt04/src/{shared,paths,packed,panel,joint,fused}.rs native/tt04/baseline/{model,projection}.rs native/tt04/ids.sha256 src/{blocks,gguf,vision}.rs
} > "$out/build.txt"
bin="build/tt06/lab-$(shasum -a 256 < "$out/build.txt" | cut -d ' ' -f1)"
if [[ ! -x "$bin" ]]; then
  rustc --edition=2021 -C opt-level=3 -C target-cpu=native -C overflow-checks=yes native/tt06/main.rs -o "$out/lab"
  mv "$out/lab" "$bin"
fi
if [[ "${1:-all}" == check ]]; then echo 'TT06 model + fixtures + build PASS'; exit 0; fi
printf 'TT06 | %s\n' "$out"
"$bin" "$model" "$out" | tee "$out/summary.txt"
printf '%s\n' "$out" > "$out/latest"
mv "$out/latest" runs/tt06/latest
