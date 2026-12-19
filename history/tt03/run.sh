set -euo pipefail
umask 077
cd "$(dirname "$0")"
model="${TINY_GGUF:-$HOME/Downloads/stories15M-q4_0.gguf}"
[[ "$(shasum -a 256 "$model" | cut -d ' ' -f1)" == 6151b1929d7f5aa3385d9ddef3393e55587c0a55de661562322bc51dfda93a04 ]] || { echo 'TinyStories model mismatch' >&2; exit 1; }
(cd baseline && shasum -a 256 -q -c -) < ids.sha256
out="$(mktemp -d "${TMPDIR:-/tmp}/tt03.XXXXXX")"
echo "$out"
rustc -V > "$out/build.txt"
shasum -a 256 src/*.rs baseline/*.rs run.sh >> "$out/build.txt"
rustc --edition=2021 -C opt-level=3 -C target-cpu=native -C overflow-checks=yes src/main.rs -o "$out/lab"
"$out/lab" "$model" "$out" "${1:-decode}" | tee "$out/result.txt"
if [[ -f "$out/story.reply" ]]; then
  (cd "$out" && shasum -a 256 *.reply *.prompt) > "$out/text.sha256"
  head -3 "$out/text.sha256"
fi
