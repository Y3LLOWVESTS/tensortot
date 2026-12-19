set -euo pipefail
umask 077
cd "$(dirname "$0")"
api=http://127.0.0.1:11434/api
tag=tensortot-stock:latest
digest=6151b1929d7f5aa3385d9ddef3393e55587c0a55de661562322bc51dfda93a04
call_local() { curl -q --noproxy '*' --max-time 45 -fsS -H 'Content-Type: application/json' "$@"; }
meta="$(jq -nc --arg m "$tag" '{model:$m}')"
info="$(call_local -d "$meta" "$api/show")"
jq -e --arg sha "$digest" '(.remote_host // "")=="" and (.remote_model // "")=="" and (.details.format=="gguf") and (.modelfile|contains($sha)) and ((.parameters // "")=="")' <<< "$info" >/dev/null || { echo 'Expected original local TinyStories GGUF without options.' >&2; exit 1; }
bench_dir="$(mktemp -d "${TMPDIR:-/tmp}/tt03-stock.XXXXXX")"
echo "$bench_dir"
call_local "$api/version" > "$bench_dir/version.json"
names=(story forest boy)
prompts=('Once upon a time, there was a little girl named' 'One day, in the forest, a little dog' 'Once upon a time, there was a little boy named Tom.')
for r in 0 1 2 3; do
  for i in 0 1 2; do
    j=$(((i+r)%3))
    label="${names[$j]}"
    request="$(jq -nc --arg m "$tag" --arg p "${prompts[$j]}" '{model:$m,prompt:$p,raw:true,stream:false,options:{num_predict:64,temperature:0,seed:42}}')"
    response="$(call_local -d "$request" "$api/generate")"
    jq -e '.done and .eval_count==64 and .eval_duration>0 and .done_reason=="length" and (.error==null)' <<< "$response" >/dev/null || { echo "Unexpected termination $label" >&2; exit 1; }
    hash="$(jq -j '.response' <<< "$response" | shasum -a 256 | cut -d ' ' -f 1)"
    if [[ "$r" == 0 ]]; then
      ref[$j]="$hash"
    fi
    jq -c --arg l "$label" --arg h "$hash" --arg ref "${ref[$j]}" --argjson r "$r" '{case:$l,rep:$r,sha256:$h,stable:($h==$ref),prompt_eval_count,prompt_eval_cached_count,eval_count,eval_duration,load_duration,total_duration,done_reason}' <<< "$response" >> "$bench_dir/stock.jsonl"
  done
done
call_local "$api/ps" | jq -c --arg m "$tag" '.models[]|select(.name==$m)|{name,digest,size,size_vram,context_length}' > "$bench_dir/backend.json"
jq -sr 'map(select(.rep>0)) | def rate: ((map(.eval_count)|add)*1e9/(map(.eval_duration)|add)*100|round)/100; "Ollama greedy 64 | \(rate) eval tok/s | stable=\(all(.stable))", (group_by(.case)[] | "\(.[0].case) \(rate)")' "$bench_dir/stock.jsonl"
