set -euo pipefail
umask 077
export LC_ALL=C
cd "$(dirname "$0")/.."
smol="${SMOL_GGUF:-models/SmolLM2-135M-Instruct-Q4_K_M.gguf}"
if [[ ! -f "$smol" && -z "${SMOL_GGUF:-}" ]]; then smol="$HOME/Downloads/SmolLM2-135M-Instruct-Q4_K_M.gguf"; fi
[[ "$(uname -sm)" == "Darwin x86_64" && "$(rustc -C target-cpu=native --print cfg)" == *'target_feature="avx2"'* ]] || exit 1
[[ -f "$smol" && "$(shasum -a 256 < "$smol" | cut -d ' ' -f1)" == 2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d ]] || { echo 'Set SMOL_GGUF to the pinned model.' >&2; exit 1; }
shasum -a 256 -q -c native/tt09/reference.sha256
for d in runs runs/tt09 build build/tt09; do
  [[ ! -L "$d" ]] || exit 1
  mkdir -p "$d"
done
out="$(mktemp -d runs/tt09/long.XXXXXX)"
echo "TT09 transfer | $out"
{
  rustc -Vv
  sw_vers -productVersion
  uname -m
  rustc -C target-cpu=native --print cfg | grep '^target_feature='
  echo 'rustc --edition=2021 -C opt-level=3 -C target-cpu=native -C overflow-checks=yes | threads=4'
  shasum -a 256 scripts/tt09-long.sh native/tt09/long/*.rs native/tt09/{field,compact,trial}.rs native/tt09/reference.sha256
} > "$out/build.txt"
bin="build/tt09/long-$(shasum -a 256 < "$out/build.txt" | cut -d ' ' -f1)"
[[ ! -L "$bin" ]] || exit 1
if [[ ! -x "$bin" ]]; then
  rustc --edition=2021 -C opt-level=3 -C target-cpu=native -C overflow-checks=yes native/tt09/long/main.rs -o "$out/lab"
  mv "$out/lab" "$bin"
fi
echo 'smol=2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d' >> "$out/build.txt"
"$bin" "$smol" "$out" | tee "$out/summary.txt"
(cd "$out" && shasum -a 256 decode.tsv cases.jsonl build.txt > inputs.sha256)
if [[ "${TT09_STOCK:-1}" == 1 ]]; then
  bash scripts/tt09-stock.sh "$out" "" "$smol" || echo "llama.cpp unavailable for transfer. Rust evidence in $out"
fi
