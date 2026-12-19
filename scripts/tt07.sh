set -euo pipefail
umask 077
export LC_ALL=C
cd "$(dirname "$0")/.."
case "${1:-all}" in
  review)
    folder=evidence/tt07
    if [[ -f runs/tt07/latest ]]; then folder="$(cat runs/tt07/latest)"; fi
    cat "$folder/summary.txt"
    exit 0 ;;
  all|check) ;;
  *) echo "Use all, check or review." >&2; exit 2 ;;
esac
[[ "$(uname -sm)" == "Darwin x86_64" && "$(rustc -C target-cpu=native --print cfg)" == *'target_feature="avx2"'* ]] || { echo 'Expected an Intel Mac with AVX2.' >&2; exit 1; }
model="${TINY_GGUF:-models/stories15M-q4_0.gguf}"
if [[ ! -f "$model" && -z "${TINY_GGUF:-}" ]]; then model="$HOME/Downloads/stories15M-q4_0.gguf"; fi
[[ -f "$model" ]] || { echo 'Set TINY_GGUF to stories15M-q4_0.gguf.' >&2; exit 1; }
smol="${SMOL_GGUF:-models/SmolLM2-135M-Instruct-Q4_K_M.gguf}"
if [[ ! -f "$smol" && -z "${SMOL_GGUF:-}" ]]; then smol="$HOME/Downloads/SmolLM2-135M-Instruct-Q4_K_M.gguf"; fi
smol_hash=skipped
if [[ "${TT07_TINY_ONLY:-0}" == 1 ]]; then smol=""; elif [[ -f "$smol" ]]; then
  smol_hash="$(shasum -a 256 < "$smol" | cut -d " " -f1)"
  [[ "$smol_hash" == 2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d ]] || { echo "Wrong SmolLM2 digest." >&2; exit 1; }
elif [[ -n "${SMOL_GGUF:-}" ]]; then echo "Missing SMOL_GGUF" >&2; exit 1; else smol=""; fi
digest="$(shasum -a 256 < "$model" | cut -d ' ' -f1)"
[[ "$digest" == 6151b1929d7f5aa3385d9ddef3393e55587c0a55de661562322bc51dfda93a04 ]] || { echo 'Wrong model digest.' >&2; exit 1; }
(cd native/tt04/baseline && shasum -a 256 -q -c ../ids.sha256)
for dir in build runs build/tt07 runs/tt07; do
  [[ ! -L "$dir" ]] || exit 1
  mkdir -p "$dir"
done
out="$(mktemp -d runs/tt07/launch.XXXXXX)"
{
  rustc -Vv
  sw_vers -productVersion
  uname -m
  printf 'model=%s\n' "$digest"
  echo "smol=$smol_hash"
  rustc -C target-cpu=native --print cfg | grep '^target_feature='
  shasum -a 256 scripts/tt07.sh native/tt07/*.rs native/tt06/{kernels,lookup,bridge,short}.rs native/tt04/src/{shared,paths,packed,panel,joint,fused}.rs native/tt04/baseline/{model,projection}.rs native/tt04/ids.sha256 src/{blocks,gguf,vision}.rs
} > "$out/build.txt"
bin="build/tt07/lab-$(shasum -a 256 < "$out/build.txt" | cut -d ' ' -f1)"
if [[ ! -x "$bin" ]]; then
  rustc --edition=2021 -C opt-level=3 -C target-cpu=native -C overflow-checks=yes native/tt07/main.rs -o "$out/lab"
  mv "$out/lab" "$bin"
fi
if [[ "${1:-all}" == check ]]; then echo 'TT07 model + fixtures + build PASS'; exit 0; fi
printf 'TT07 | %s\n' "$out"
if [[ -n "$smol" ]]; then set -- "$smol"; else set --; fi
"$bin" "$model" "$out" "$@" | tee "$out/summary.txt" | awk '/^(fixed_v1|Teacher |TinyStories |short |long |fresh |Cert [ ]*\||Overall |Dense arithmetic|All replies|H |TT07 complete)/ {print; fflush()} /^mode / {section++} section==1 && /^(mode |Dense |Fine |Team|Verified |Flash |Anchor |Recover )/ {print; fflush()}'
printf '%s\n' "$out" > "$out/latest"
mv "$out/latest" runs/tt07/latest
