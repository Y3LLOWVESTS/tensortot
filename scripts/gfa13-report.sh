#!/bin/bash
set -euo pipefail
export LC_ALL=C
cd "${1:?run folder}"
nv=${2:?vocabulary size}
cmp -s stock.ids trial.ids
[[ "$(head -1 stock.txt)" == "$(head -1 trial.txt)" ]]
awk 'NR==1 {s=$1} END{exit !(NR==2 && length(s)==64 && s==$1)}' scores.sha256
awk -v v="$nv" '
function getkey(k, i,a) {
    for(i=2;i<=NF;i++){split($i,a,"=");if(a[1]==k)return a[2]+0}
    bad=1;return -1
}
FILENAME=="stock.ids" {seq[++n]=$1;next}
/^prefill_us=/{split($1,a,"=");if(FILENAME=="stock.txt")sp=a[2];else tp=a[2];next}
/^stock step=/ {s+=getkey("us");ns++;if(ns!=getkey("step")||getkey("id")!=seq[ns])bad=1;next}
/^stock decisions=/ {sc=getkey("decisions");st=getkey("decode_us");next}
/^w24 round=/ {
    t+=getkey("us");nr++;take=getkey("committed");sz=getkey("evaluated");h=getkey("hit")
    if(take<1||take>sz||sz>24-nt||nr!=getkey("round")||h!=take-1)bad=1
    offered+=sz-1;hit+=h
    sub(/.* ids=/,"");if(split($0,x,",")!=take)bad=1
    for(j=1;j<=take;j++)if(x[j]!=seq[++nt])bad=1
    next
}
/^w24 decisions=/ {tc=getkey("decisions");tt=getkey("decode_us");if(getkey("rounds")!=nr||getkey("accepted")!=hit||getkey("offered")!=offered)bad=1}
END{
    if(bad||n<1||n>24||v<=0||ns!=n||nt!=n||sc!=n||tc!=n||s!=st||t!=tt||s<=0||t<=0||sp<=0||tp<=0){print "Incomplete or inconsistent run" > "/dev/stderr";exit 1}
    printf "%d tokens | stock %.6f tok/s | Window24 %.6f tok/s | %.4fx decode | %.4fx incl. prefill | %d/%d accepted | %d rounds | %d identical logits\n",n,n*1e6/s,n*1e6/t,s/t,(s+sp)/(t+tp),hit,offered,nr,n*v
}' stock.ids stock.txt trial.txt
