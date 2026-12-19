set -euo pipefail
export LC_ALL=C
cd "$(dirname "$0")/.."
out="$1"
shift
jq -c --slurpfile prior evidence/tt10/origin/prior.jsonl --slurpfile server evidence/tt10/origin/native.jsonl -f scripts/tt10.jq "$@" > "$out/agreement.jsonl"
jq -rs '
 group_by(.model,.suite)[] |
 . as $g |
 (group_by(.mode)|map(
   . as $m | (if $m[0].suite=="long" then 4 else 6 end) as $goal |
   if length!=$goal or (map(.case)|unique|length)!=$goal then error("incomplete group") else
   "\($m[0].mode) \(map(select(.server_match))|length)/\(length)" end
 )) as $rows |
 "Saved llama.cpp | \($g[0].model) \($g[0].suite) | \($rows|join(", "))"
' "$out/agreement.jsonl" | tee "$out/agreement.txt"
