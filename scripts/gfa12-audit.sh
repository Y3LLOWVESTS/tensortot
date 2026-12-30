#!/bin/bash
set -euo pipefail
export LC_ALL=C
cd "$(dirname "$0")/.."
base=evidence/gfa12
shasum -a 256 -s -c "$base/source.sha256"
bash scripts/gfa12-summary.sh "$base/pilot/stock.txt" "$base/pilot/trial.txt"
bash scripts/gfa12-summary.sh "$base/pilot/stock.txt" "$base/extended.txt"
awk '
function v(key,i,x){for(i=1;i<=NF;i++){split($i,x,"=");if(x[1]==key)return x[2]}return -1}
$2 ~ /^round=/ {
    if(v("calls")!=417||v("weights_B")!=14911064064||v("committed")>v("evaluated"))bad=1
    us[$1]+=v("us"); n[$1]+=v("committed");count++
}
$2 ~ /^decisions=/ {
    if(us[$1]!=v("decode_us")||n[$1]!=v("decisions")||v("stock_ids")!="3/3"||v("stock_logits")!="606144/606144"||$NF!="MATCH_CHECKED")bad=1
    if($1!="w24" && (v("vs24_ids")!=(n[$1] "/" n[$1])||v("vs24_logits")!=((n[$1]*202048) "/" (n[$1]*202048))))bad=1
    passed++
}
END{if(bad||passed!=4||count!=8)exit 1;print "Recorded traversal counts, timings and comparison totals PASS"}
' "$base/extended.txt"
