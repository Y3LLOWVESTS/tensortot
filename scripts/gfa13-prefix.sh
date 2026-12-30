#!/bin/bash
set -euo pipefail
export LC_ALL=C
cd "${1:?archive}"
nv=${2:?vocabulary size}
[[ "$nv" == 151936 && "$(head -1 stock.txt)" == "$(head -1 trial.txt)" ]]
awk 'NR==1 {s=$1} END{exit !(NR==2 && length(s)==64 && s==$1)}' prefix.sha256
awk -v v="$nv" '
function key(k, i,a){
    for(i=2;i<=NF;i++){split($i,a,"=");if(a[1]==k)return a[2]+0}
    bad=1;return -1
}
/^prefill_us=/ {split($1,a,"=");if(FILENAME=="stock.txt")sp=a[2];else tp=a[2]}
/^stock step=/ {n++;if(n!=key("step"))bad=1;ids[n]=key("id");s+=key("us")}
/^stock decisions=/ {bad=1}
/^w24 round=/ {
    if(++rounds!=1||key("committed")!=24||key("evaluated")!=24||key("hit")!=23)bad=1
    t=key("us");sub(/.* ids=/,"");if(split($0,x,",")!=24)bad=1
    for(i=1;i<=n;i++)if(ids[i]!=x[i])bad=1
}
/^w24 decisions=/ {if(key("decisions")!=24||key("decode_us")!=t||key("accepted")!=23||key("offered")!=23)bad=1;done++}
END{
    if(bad||n!=19||s<=0||t<=0||sp<=0||tp<=0||done!=1)exit 1
    printf "PARTIAL | stock %d at %.6f tok/s | Window24 24 at %.6f tok/s | %.4fx rate | first %d %.4fx decode, %.4fx incl. prefill | %d identical logits | last 5 unchecked\n",n,n*1e6/s,24e6/t,24*s/(n*t),n,s/t,(s+sp)/(t+tp),n*v
}' stock.txt trial.txt
