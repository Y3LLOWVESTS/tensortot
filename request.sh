set -euo pipefail
cd "$(dirname "$0")"
label="${1:-stock}"
mode="${2:-general}"
case "$label" in *[!a-zA-Z0-9_-]*|'') exit 2;; esac
case "$mode" in
    story) prompt='Once upon a time, a little fox found a key.'; count=64 ;;
    general) prompt='Explain why a large language model can be limited by memory bandwidth. Give one numerical example.'; count=128 ;;
    copy) prompt='Copy the following text exactly, including punctuation. Start immediately. The gate is green, the second fence is blue, and the last house on the street has a red mailbox. Every Tuesday a small dog waits on that porch until the mail carrier arrives. The gate is green, the second fence is blue, and the last house on the street has a red mailbox.'; count=64 ;;
    code) prompt='Write a Rust function that returns the sum of the squares of the signed 16-bit integers in a slice using a 64-bit accumulator. Then give an example.'; count=128 ;;
    *) printf 'Choose story, general, copy or code.\n' >&2; exit 2 ;;
esac
port="${PORT:-8181}"
case "$port" in *[!0-9]*|'') exit 2;; esac
mkdir -p runs
out="$(mktemp -d "$PWD/runs/$label.$mode.XXXXXX")"
jq -n --arg p "$prompt" --argjson n "$count" '{prompt:$p,n_predict:$n,temperature:0,seed:42,repeat_penalty:1,cache_prompt:false,stream:false,return_tokens:true,ignore_eos:true}' > "$out/request.json"
for i in 0 1 2 3; do
    response="$out/$i.json"
    curl --noproxy '*' -fsS --max-time 180 -H 'Content-Type: application/json' --data-binary "@$out/request.json" -o "$response" -w '%{time_total}\n' "http://127.0.0.1:$port/completion" > "$out/$i.seconds"
    jq -e --argjson n "$count" '(.tokens|length)==$n and .timings.predicted_n==$n and .timings.predicted_ms>0 and (.truncated!=true) and ((.timings.cache_n // 0)==0)' "$response" > /dev/null || { printf 'Check token count, truncation, caching and server timing fields in %s\n' "$response" >&2; exit 1; }
    jq -c '.tokens' "$response" > "$out/$i.ids"
    if test "$i" != 0; then
        cmp -s "$out/0.ids" "$out/$i.ids" || { printf 'Within-run ID mismatch in %s\n' "$out" >&2; exit 1; }
    fi
done
jq -s -r '[.[].timings.predicted_per_second] | sort | "median_server_reported_tps=\(.[1])"' "$out"/{1,2,3}.json
printf 'Fixed-length screen saved in %s\n' "$out"
