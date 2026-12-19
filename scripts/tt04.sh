set -euo pipefail
umask 077
export LC_ALL=C
cd "$(dirname "$0")/.."
mode="${1:-all}"
case "$mode" in
 review)
  path="${2:-}"
  if [[ -z "$path" && -f runs/tt04/latest ]]; then path="$(cat runs/tt04/latest)"; fi
  cat "${path:-evidence/tt04}/summary.txt"
  exit 0 ;;
 all|field|exact|native) ;;
 *) echo 'Use all, exact, field, native or review [run-directory]' >&2; exit 2 ;;
esac
fail(){ printf 'TT04 stopped. %s\n' "$*" >&2; exit 1; }
[[ "$(uname -sm)" == "Darwin x86_64" ]] && [[ "$(rustc -C target-cpu=native --print cfg)" == *'target_feature="avx2"'* ]] || fail 'This build requires an AVX2 Intel Mac.'
for dir in models build runs build/tt04 runs/tt04; do
 [[ ! -L "$dir" ]] || fail "Expected a real directory at $dir"
 mkdir -p "$dir"
done
digest(){ shasum -a 256 "$1" | cut -d ' ' -f1; }
cache_model(){
 local name="$1" input="$2" hash="$3" dst="models/$1" tmp
 [[ ! -L "$dst" ]] || return 1
 if [[ ! -f "$dst" ]]; then
  [[ -n "$input" ]] || input="$HOME/Downloads/$name"
  [[ -f "$input" ]] || return 1
  git check-ignore -q "$dst" || return 1
  tmp="$(mktemp models/.tt04.XXXXXX)" || return 1
  if ! cp "$input" "$tmp" || [[ "$(digest "$tmp")" != "$hash" ]]; then rm -f "$tmp"; return 1; fi
  mv -n "$tmp" "$dst" || return 1
  rm -f "$tmp"
 fi
 [[ "$(digest "$dst")" == "$hash" ]] || return 1
 printf '%s' "$dst"
}
tiny="$(cache_model stories15M-q4_0.gguf "${TINY_GGUF:-}" 6151b1929d7f5aa3385d9ddef3393e55587c0a55de661562322bc51dfda93a04)" || fail 'Missing or mismatched TinyStories GGUF. See docs/TT04.md.'
smol=''
if [[ "$mode" == all || "$mode" == native ]]; then
 smol="$(cache_model SmolLM2-135M-Instruct-Q4_K_M.gguf "${SMOL_GGUF:-}" 2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d)" || smol=''
fi
(cd native/tt04/baseline && shasum -a 256 -q -c ../ids.sha256)
out="$(mktemp -d runs/tt04/launch.XXXXXX)"
printf 'TT04 | %s\n' "$out"
{
 rustc -Vv
 sysctl -n machdep.cpu.brand_string 2>/dev/null || uname -m
 sw_vers -productVersion
 git rev-parse HEAD
 shasum -a 256 src/{blocks,gguf,vision}.rs native/tt04/src/*.rs native/tt04/baseline/*.rs native/tt04/ids.sha256 native/tt04/native.sh scripts/tt04.sh
} > "$out/build.txt"
bin="build/tt04/lab-$(digest "$out/build.txt")"
printf 'mode=%s\n' "$mode" >> "$out/build.txt"
shasum -a 256 "$tiny" ${smol:+"$smol"} >> "$out/build.txt"
if [[ "$mode" != native && ! -x "$bin" ]]; then
 rustc --edition=2021 -C opt-level=3 -C target-cpu=native -C overflow-checks=yes native/tt04/src/main.rs -o "$out/lab"
 mv "$out/lab" "$bin"
fi
{
 if [[ "$mode" != native ]]; then
  "$bin" "$tiny" "$out" "$mode" ${smol:+"$smol"}
  if [[ -e "$out/operator.tsv" ]]; then
   awk -F '\t' 'NR>1 && ($2=="dense" || ($2=="mapped" && $3==2)) {t[$2]+=$6;n[$2]+=$5} END{printf "FFN operator only | dense %.2f vs mapped+2 %.2f us | approximate, excluded from decode\n",t["dense"]/n["dense"]/1000,t["mapped"]/n["mapped"]/1000}' "$out/operator.tsv"
  fi
 fi
 if [[ "$mode" == all || "$mode" == native ]]; then
  if [[ -z "$smol" ]]; then printf 'SmolLM2 skipped | missing or mismatched GGUF\n'; fi
  if [[ "$mode" == native || "${TT04_NATIVE:-1}" != 0 ]]; then
   if ! bash native/tt04/native.sh "$out" "$tiny" "$smol" 2>"$out/native.log"; then
    printf 'Native screen incomplete | see %s/native.log\n' "$out"
    if [[ "$mode" == native ]]; then exit 1; fi
   fi
  else printf 'Native screen disabled\n'; fi
 fi
} | tee "$out/summary.txt"
printf '%s\n' "$out" > "$out/latest"
mv "$out/latest" runs/tt04/latest
