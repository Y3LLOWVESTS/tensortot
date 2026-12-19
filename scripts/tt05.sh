set -euo pipefail
umask 077
export LC_ALL=C
cd "$(dirname "$0")/.."
case "${1:-all}" in
 review)
  path=evidence/tt05
  if [[ -f runs/tt05/latest ]]; then path="$(cat runs/tt05/latest)"; fi
  cat "$path/summary.txt"
  exit 0 ;;
 all|check) ;;
 *) echo "Use all, review or check." >&2; exit 2 ;;
esac
[[ "$(uname -sm)" == "Darwin x86_64" && "$(rustc -C target-cpu=native --print cfg)" == *'target_feature="avx2"'* ]] || { echo "TT05 requires Intel macOS with AVX2." >&2; exit 1; }
file=stories15M-q4_0.gguf
model="${TINY_GGUF:-models/$file}"
if [[ ! -f "$model" && -z "${TINY_GGUF:-}" ]]; then model="$HOME/Downloads/$file"; fi
[[ -f "$model" ]] || { echo "Set TINY_GGUF to the path of $file." >&2; exit 1; }
hash="$(shasum -a 256 < "$model" | cut -d ' ' -f1)"
[[ "$hash" == 6151b1929d7f5aa3385d9ddef3393e55587c0a55de661562322bc51dfda93a04 ]] || { echo 'Wrong model digest. See docs/TT05.md.' >&2; exit 1; }
(cd native/tt04/baseline && shasum -a 256 -q -c ../ids.sha256)
for dir in build runs build/tt05 runs/tt05; do
 [[ ! -L "$dir" ]] || exit 1
 mkdir -p "$dir"
done
out="$(mktemp -d runs/tt05/launch.XXXXXX)"
{
 rustc -Vv
 sw_vers -productVersion
 sysctl -n machdep.cpu.brand_string 2>/dev/null || uname -m
 printf 'model=%s\n' "$hash"
 shasum -a 256 scripts/tt05.sh native/tt05/*.rs native/tt04/{src,baseline}/*.rs native/tt04/ids.sha256 src/{vision,gguf,blocks}.rs
} > "$out/build.txt"
bin="build/tt05/lab-$(shasum -a 256 "$out/build.txt" | cut -d ' ' -f1)"
if [[ ! -x "$bin" ]]; then
 rustc --edition=2021 -C opt-level=3 -C target-cpu=native -C overflow-checks=yes native/tt05/main.rs -o "$out/lab"
 mv "$out/lab" "$bin"
fi
if [[ "${1:-all}" == check ]]; then echo 'TT05 build, model and fixtures PASS'; exit 0; fi
printf 'TT05 | %s\n' "$out"
"$bin" "$model" "$out" | tee "$out/summary.txt"
printf '%s\n' "$out" > "$out/latest"
mv "$out/latest" runs/tt05/latest
