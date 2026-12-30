#!/bin/bash
set -euo pipefail
export LC_ALL=C
awk '
function value(key, i,x){
    for(i=1;i<=NF;i++){
        split($i,x,"=")
        if(x[1]==key)return x[2]
    }
    return -1
}
NR==FNR && /^stock step=/ { n++; t+=value("us");next }
NR!=FNR && /^w[0-9]+ decisions=/ {
    if(!n||t<=0) exit 2
    if(!seen++)printf "Stock | %d positions | %.3f s | %.6f tok/s\n",n,t/1000000,n*1000000/t
    d=value("decisions")+0; z=value("decode_us")+0
    if(z<=0||d<=0)exit 2
    ok=($NF=="EXACT"||$NF=="MATCH_CHECKED")
    if(!ok){printf "%s | output mismatch, no qualified speedup\n",$1;bad=1;next}
    if(d==n)printf "%s | %d positions | %.3f s | %.6f tok/s | %.3fx matched length\n",$1,d,z/1000000,d*1000000/z,t/z
    else printf "%s | %d positions | %.3f s | %.6f tok/s | different output lengths, stock checks %s\n",$1,d,z/1000000,d*1000000/z,value("stock_ids")
}
END{if(!seen||bad)exit 1}
' "$1" "$2"
