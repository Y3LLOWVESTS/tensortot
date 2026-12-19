set -euo pipefail
umask 077
out="$1"
tiny="$2"
smol="${3:-}"
server="${SERVER:-/Applications/Ollama.app/Contents/Resources/llama-server}"
[[ -x "$server" ]] && command -v jq >/dev/null && command -v curl >/dev/null || { echo "Missing llama-server, jq or curl" >&2; exit 1; }
runtime="$(mktemp -d /tmp/tt04.XXXXXX)"
sock="$runtime/check.sock"
pid=''
stop_server(){
 if [[ -n "$pid" ]]; then
  kill "$pid" 2>/dev/null || true
  wait "$pid" 2>/dev/null || true
  pid=''
 fi
}
cleanup(){ stop_server; rm -rf "$runtime"; }
trap cleanup EXIT
trap 'exit 130' INT TERM
local_http(){ curl -q --noproxy '*' --unix-socket "$sock" --max-time 45 -fsS "$@"; }
start_engine(){
 local model="$1" mode="$2" step
 local args=(-m "$model" --offline --host "$sock" --no-webui -ngl 0 -t 4 -tb 4 -np 1 -c 256 --no-cache-prompt --cache-ram 0 --no-context-shift)
 if [[ "$mode" == ngram ]]; then
  args+=(--spec-type ngram-simple --spec-ngram-simple-size-n 3 --spec-ngram-simple-size-m 8 --spec-draft-n-max 8)
 else
  args+=(--spec-type none)
 fi
 rm -f "$sock"
 "$server" "${args[@]}" > "$runtime/log" 2>&1 &
 pid=$!
 for ((step=0;step<100;step++)); do
  kill -0 "$pid" 2>/dev/null || break
  if [[ -S "$sock" ]] && local_http http://localhost/health 2>/dev/null | jq -e '.status=="ok"' >/dev/null; then return; fi
  sleep 0.15
 done
 tail -5 "$runtime/log" >&2
 exit 1
}
trial(){
 local label="$1" mode="$2" json="$3" limit="$4"
 jq -n --argjson p "$json" --argjson n "$limit" '{prompt:$p,n_predict:$n,temperature:0,seed:42,repeat_penalty:1,cache_prompt:false,stream:false,return_tokens:true}' > "$runtime/request"
 local_http -H 'Content-Type: application/json' --data-binary "@$runtime/request" http://localhost/completion > "$runtime/response"
 jq -ce --arg l "$label" --arg m "$mode" --argjson n "$limit" 'select(.truncated==false and .timings.cache_n==0 and .timings.predicted_ms>0 and (.tokens|length)==.timings.predicted_n and (.tokens|length)>0 and (.tokens|length)<=$n and (.stop_type=="eos" or (.stop_type=="limit" and (.tokens|length)==$n)))|{case:$l,mode:$m,ids:.tokens,stop:.stop_type,prefix:.timings.prompt_n,ms:.timings.predicted_ms}' "$runtime/response" >> "$out/native.jsonl"
}
shasum -a 256 "$server" >> "$out/build.txt"
start_engine "$tiny" stock
trial boy stock '[1,9038,2501,263,931,29892,727,471,263,2217,8023,4257,4335,29889,4335]' 1
stop_server
jq -er 'select(.prefix==15) | "Native boy after 15 IDs | next \(.ids[0]) vs Rust 471"' "$out/native.jsonl"
[[ -n "$smol" ]] || exit 0
for mode in stock ngram; do
 start_engine "$smol" "$mode"
 local_http -H 'Content-Type: application/json' --data-binary '{"prompt":"Hello","n_predict":4,"temperature":0,"cache_prompt":false,"stream":false}' http://localhost/completion >/dev/null
 trial prose "$mode" '"Explain in simple words why a computer needs memory."' 48
 trial copy "$mode" '"Repeat the following twice. The gate is green and the second fence is blue. The gate is green and the second fence is blue."' 48
 stop_server
done
jq -ser 'map(select(.case!="boy")) | group_by(.case) | if length==2 and all(.[]; length==2 and .[0].ids==.[1].ids and .[0].stop==.[1].stop and .[0].prefix==.[1].prefix) then flatten | group_by(.mode) | map("\(.[0].mode) \((map(.ids|length)|add)*1000/(map(.ms)|add)|floor)") | "SmolLM2 native screen | "+join(" / ")+" tok/s, IDs match" else "SmolLM2 native screen | disagreement, rate withheld" end' "$out/native.jsonl"
