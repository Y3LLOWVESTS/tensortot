set -euo pipefail
umask 077
export LC_ALL=C
cd "$(dirname "$0")/.."
src="$1"
tiny="$2"
smol="$3"
(cd "$src" && shasum -a 256 -q -c inputs.sha256)
root="$(mktemp -d "$src/native.XXXXXX")"
server="${SERVER:-}"
if [[ -z "$server" ]]; then
  if [[ -x build/native/bin/llama-server ]]; then
    server="$PWD/build/native/bin/llama-server"
  elif command -v llama-server >/dev/null; then
    server="$(command -v llama-server)"
  else
    server=/Applications/Ollama.app/Contents/Resources/llama-server
  fi
fi
[[ -x "$server" ]] && command -v jq >/dev/null && command -v curl >/dev/null || { echo 'Set SERVER to a compatible llama-server and install jq and curl.' >&2; exit 1; }
scratch="$(mktemp -d /tmp/tt09.XXXXXX)"
sock="$scratch/ref.sock"
pid=""
stop_ref(){
  if [[ -n "$pid" ]]; then
    kill "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
    pid=""
  fi
  rm -f "$sock"
}
cleanup_ref(){ stop_ref; rm -rf "$scratch"; }
trap cleanup_ref EXIT
trap 'exit 130' INT TERM
local_req(){ curl -q --noproxy '*' --unix-socket "$sock" --connect-timeout 5 --max-time 60 -fsS "$@"; }
{
  "$server" --version 2>&1
  shasum -a 256 "$server" scripts/tt09-stock.sh scripts/tt09-compare.jq
  echo 'CPU 4 threads | 1 slot | 128 context | no cache reuse | raw IDs | temperature 0 | seed 42'
} > "$root/reference.txt"
run_model(){
  local family="$1" model="$2" i rep row ok=0
  [[ -n "$model" ]] || return 0
  local expected=6151b1929d7f5aa3385d9ddef3393e55587c0a55de661562322bc51dfda93a04
  if [[ "$family" == smol ]]; then expected=2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d; fi
  [[ -f "$model" && "$(shasum -a 256 < "$model" | cut -d " " -f1)" == "$expected" ]] || { echo "Unexpected $family model." >&2; return 1; }
  printf "%s=%s\n" "$family" "$expected" >> "$root/reference.txt"
  jq -cs --arg m "$family" '[.[] | select(.model==$m and (.model!="tiny" or (.case|startswith("long")|not)) and (.mode=="BoundDense" or .mode=="TeamBase" or .mode=="LongSymByte")) | select((.case|test("^(story|forest|boy|new0|hold0|hold6|smol[045678]|long[0-3])$")))] | if length==0 then error("No reference cases") else . end' "$src/cases.jsonl" > "$scratch/picks"
  "$server" -m "$model" --offline --host "$sock" --no-webui -ngl 0 -t 4 -tb 4 -np 1 -c 128 --no-cache-prompt --cache-ram 0 --no-context-shift --spec-type none > "$scratch/startup" 2>&1 &
  pid=$!
  for ((i=0;i<100;i++)); do
    kill -0 "$pid" 2>/dev/null || break
    if [[ -S "$sock" ]] && local_req http://localhost/health 2>/dev/null | jq -e '.status=="ok"' >/dev/null; then ok=1; break; fi
    sleep 0.15
  done
  if [[ "$ok" != 1 ]]; then
    tail -6 "$scratch/startup" > "$root/startup-tail.txt"
    echo "llama.cpp did not start. See $root/startup-tail.txt" >&2
    return 1
  fi
  for rep in -1 0 1; do
    jq -c --argjson rep "$rep" 'if $rep<0 then .[:1] elif $rep==1 then reverse else . end | .[] | {case,model,cap,prompt}' "$scratch/picks" > "$scratch/queue"
    while IFS= read -r row; do
      jq -c '{prompt,n_predict:.cap,temperature:0,repeat_penalty:1,frequency_penalty:0,presence_penalty:0,cache_prompt:false,return_tokens:true,seed:42,stream:false}' <<< "$row" > "$scratch/request"
      local_req -H 'Content-Type: application/json' --data-binary "@$scratch/request" http://localhost/completion > "$scratch/response"
      jq -ce --argjson r "$row" --argjson rep "$rep" '
        select(.truncated==false and .timings.cache_n==0 and (.timings.prompt_n==($r.prompt|length)) and .timings.predicted_ms>0 and (.tokens|type)=="array" and
        (.tokens|length)==.timings.predicted_n and (.tokens|length)>0 and (.tokens|length)<=$r.cap and
        ((.stop_type=="limit" and (.tokens|length)==$r.cap) or .stop_type=="eos")) |
        {model:$r.model,case:$r.case,rep:$rep,ids:.tokens,stop:.stop_type,ms:.timings.predicted_ms,prefix:.timings.prompt_n}
      ' "$scratch/response" >> "$root/native.jsonl" || { echo "Incompatible timings, token count or cache status for $family" >&2; return 1; }
    done < "$scratch/queue"
  done
  stop_ref
}
run_model tiny "$tiny"
run_model smol "$smol"
jq -se --slurpfile tt "$src/cases.jsonl" -f scripts/tt09-compare.jq "$root/native.jsonl" > "$root/agreement.json"
jq -r '.[] | "llama.cpp \(.model) \(.run) | \(.cases) starts | \(.server_rate) server tok/s | \(.agreement) | first mismatch \(.first_failure // "none")"' "$root/agreement.json" | tee "$root/report"
cp "$root/report" "$root/temp"
mv "$root/temp" "$src/stock-summary.txt"
echo "Native measurements | $root"
