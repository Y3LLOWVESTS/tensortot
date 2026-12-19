for tool in jq curl; do command -v "$tool" >/dev/null || fail "Missing $tool"; done
server="${SERVER:-}"
if [[ -z "$server" ]]; then
    for bin in "$PWD/build/tt01/native/bin/llama-server" "$PWD/build/native/bin/llama-server" /Applications/Ollama.app/Contents/Resources/llama-server "$(command -v llama-server || true)"; do
        if [[ -x "$bin" && -f "$bin" ]]; then server="$bin"; break; fi
    done
fi
[[ -n "$server" && -x "$server" ]] || fail "Set SERVER to a compatible llama-server executable."
runtime="$(mktemp -d /tmp/tt01.XXXXXX)"
pid=''
stop_server() {
    if [[ -n "$pid" ]]; then
        kill "$pid" 2>/dev/null || true
        wait "$pid" 2>/dev/null || true
        pid=''
    fi
}
trap 'stop_server; rm -rf "$runtime"' EXIT
trap 'exit 130' INT TERM
"$server" --help > "$runtime/help" 2>&1
for feature in --spec-ngram-simple-size-n --spec-ngram-simple-size-m --no-cache-prompt --offline ngram-simple .sock; do
    grep -qF -- "$feature" "$runtime/help" || fail "Server lacks $feature. Use a recent compatible llama.cpp build."
done
lock="$(file_sha "$server")"
{
    printf 'server_sha256=%s\n' "$lock"
    "$server" --version 2>&1
    for library in "$(dirname "$server")"/libllama*.dylib "$(dirname "$server")"/libggml*.dylib "$(dirname "$server")"/libggml-cpu*.so; do
        if [[ -f "$library" && ! -L "$library" ]]; then printf '%s %s\n' "$(file_sha "$library")" "$(basename "$library")"; fi
    done
} >> "$out/config.txt"
for title in "${cases[@]}"; do
    jq -n --arg p "$(prompt_for "$title")" --argjson n "$limit" '{prompt:$p,n_predict:$n,temperature:0,seed:42,repeat_penalty:1,cache_prompt:false,stream:false,return_tokens:true,ignore_eos:false}' > "$out/$title.request.json"
done
sock="$runtime/runner.sock"
local_http() { curl -q --noproxy '*' --unix-socket "$sock" --max-time 180 -fsS "$@"; }
start_engine() {
    local mode="$1" step
    local args=(-m "$gguf" --offline --host "$sock" --no-webui -ngl 0 -t "$threads" -tb "$threads" -np 1 -c "$ctx" --no-cache-prompt --cache-ram 0 --no-context-shift)
    if [[ "$mode" == ngram ]]; then
        args+=(--spec-type ngram-simple --spec-ngram-simple-size-n 3 --spec-ngram-simple-size-m 8 --spec-draft-n-max 8)
    else
        args+=(--spec-type none)
    fi
    [[ "$(file_sha "$server")" == "$lock" ]] || fail "Engine changed during comparison."
    rm -f "$sock"
    "$server" "${args[@]}" > "$runtime/log" 2>&1 &
    pid=$!
    for ((step=0;step<300;step++)); do
        kill -0 "$pid" 2>/dev/null || break
        if [[ -S "$sock" ]] && local_http http://localhost/health 2>/dev/null | jq -e '.status=="ok"' > /dev/null; then return; fi
        sleep 0.2
    done
    tail -12 "$runtime/log" >&2
    fail "The $mode server could not start on its private socket."
}
request_trial() {
    local name="$1" result="$runtime/response" elapsed
    elapsed="$(local_http -H 'Content-Type: application/json' --data-binary "@$out/$name.request.json" -o "$result" -w '%{time_total}' http://localhost/completion)" || { tail -8 "$runtime/log" >&2; fail "Completion failed"; }
    if ! jq -ce --arg mode "$mode" --arg name "$name" --argjson rep "$rep" --argjson wall "$elapsed" --argjson cap "$limit" --argjson ctx "$ctx" '
      select(.truncated==false and .timings.cache_n==0 and .timings.prompt_n>0 and .timings.predicted_ms>0
        and (.tokens|type)=="array" and (.tokens|length)>1 and (.tokens|length)<=$cap
        and (.tokens|length)==.timings.predicted_n and .timings.prompt_n+(.tokens|length)<=$ctx
        and (.stop_type=="eos" or .stop_type=="limit" or .stop_type=="word")
        and (.stop_type!="limit" or (.tokens|length)==$cap)
        and all(.tokens[]; type=="number" and .>=0 and .==floor))
      |{mode:$mode,case:$name,rep:$rep,n:(.tokens|length),ids:.tokens,stop:.stop_type,prefix:.timings.prompt_n,
        prompt_ms:.timings.prompt_ms,decode_ms:.timings.predicted_ms,wall_ms:($wall*1000),
        draft:(.timings.draft_n // null),accepted:(.timings.draft_n_accepted // null)}' "$result" >> "$out/samples.jsonl"; then
        jq '{stop_type,truncated,timings,ids:(.tokens|length),tokens_predicted}' "$result" >&2 || true
        fail "Missing or inconsistent token, cache, stop or timing fields for $name. No speedup credited."
    fi
}
for ((rep=1;rep<=reps;rep++)); do
    if ((rep%2==1)); then order=(stock ngram); else order=(ngram stock); fi
    for mode in "${order[@]}"; do
        start_engine "$mode"
        local_http -H 'Content-Type: application/json' --data-binary '{"prompt":"Hello","n_predict":8,"temperature":0,"cache_prompt":false,"stream":false}' http://localhost/completion > /dev/null
        for title in "${cases[@]}"; do request_trial "$title"; done
        stop_server
    done
done
bash scripts/tt01/report.sh "$out" "$reps" "${cases[@]}"
