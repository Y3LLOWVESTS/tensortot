#!/bin/bash
set -euo pipefail
api=http://127.0.0.1:11434/api
local_api() { curl -q --noproxy '*' --max-time 240 -fsS "$@"; }
tags="$(local_api "$api/tags")" || fail "Start the Ollama app for this optional mode. The lab and engine modes work independently."
name="${OLLAMA_MODEL:-}"
if [[ -z "$name" ]]; then
    printf 'Installed model names follow. Choose a local model with OLLAMA_MODEL. No models are downloaded.\n'
    jq -r '.models[].name' <<< "$tags"
    exit 0
fi
case "$name" in *cloud*|*Cloud*|*CLOUD*|*remote*) fail "Use a local model." ;; esac
digest="$(jq -er --arg m "$name" '.models[] | select(.name==$m and (.remote_host // "")=="" and (.remote_model // "")=="") | .digest' <<< "$tags")" || fail "Choose an exact installed local tag."
request="$(jq -nc --arg m "$name" '{model:$m}')"
local_api -H 'Content-Type: application/json' -d "$request" "$api/show" | jq -e '(.remote_host // "")=="" and (.remote_model // "")=="" and .details.format=="gguf" and (.model_info|type)=="object" and (.model_info|length)>0' >/dev/null || fail "Cannot confirm a local GGUF model."
mkdir -p runs
out="$(mktemp -d "$PWD/runs/tt01-ollama.XXXXXX")"
printf 'Run folder  %s\n' "$out"
printf 'model=%s\ndigest=%s\n' "$name" "$digest" > "$out/config.txt"
local_api "$api/version" >> "$out/config.txt"
jq -n --arg m "$name" --arg p "$(prompt_for general)" --argjson t "$threads" '{model:$m,prompt:$p,raw:true,stream:false,options:{temperature:0,seed:42,num_predict:64,num_thread:$t,num_ctx:1024}}' > "$out/request.json"
for ((i=0;i<=reps;i++)); do
    local_api -H 'Content-Type: application/json' --data-binary "@$out/request.json" "$api/generate" > "$out/sample.json"
    jq -e '.done==true and .eval_count>0 and .eval_duration>0 and (.error==null)' "$out/sample.json" > /dev/null || fail "Incomplete Ollama response."
    hash="$(jq -c '[.response,.thinking,.eval_count,.done_reason]' "$out/sample.json" | shasum -a 256 | cut -d ' ' -f1)"
    if ((i==0)); then first="$hash"; continue; fi
    [[ "$hash" == "$first" ]] || fail "Greedy text, count or stop reason changed between runs."
    jq -c --arg hash "$hash" '{hash:$hash,eval_count,eval_duration,prompt_eval_count,prompt_eval_cached_count,prompt_eval_duration,total_duration,load_duration,done_reason}' "$out/sample.json" >> "$out/samples.jsonl"
done
rm -f "$out/sample.json"
jq -sr '"Ollama local screen | \(map(.eval_count)|add) output tokens | \(((map(.eval_count)|add)*1e9/(map(.eval_duration)|add)*100|round)/100) eval tok/s | text and count stable | raw IDs unavailable"' "$out/samples.jsonl"
printf 'PASS\n' > "$out/complete"
