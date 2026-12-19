set -euo pipefail
cd "$(dirname "$0")"
model="${1:-$HOME/Downloads/stories15M-q4_0.gguf}"
test "$(shasum -a 256 "$model" | cut -d ' ' -f 1)" = 6151b1929d7f5aa3385d9ddef3393e55587c0a55de661562322bc51dfda93a04
out=$(mktemp -d "${TMPDIR:-/tmp}/tt02.XXXXXX")
echo "$out"
flags=()
if [[ "${PARTS:-4}" == 4 ]]; then flags=(--cfg parallel); fi
rustc ${flags[@]+"${flags[@]}"} --edition=2021 -C opt-level=3 -C target-cpu=native -C overflow-checks=yes native/tt02/lab.rs -o "$out/lab"
"$out/lab" "$model" "$out" 3
(cd "$out" && shasum -a 256 -c -) < ids.sha256
