#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ "${1:-saved}" == saved ]]; then
    roots=(evidence/tt21/small evidence/tt21/confirm)
else
    roots=("$(cat "runs/tt21/$1")")
fi
for d in "${roots[@]}"; do
(cd "$d" && shasum -a 256 -qc results.sha256)
for data in "$d"/*/trials.tsv; do
echo "$data"
awk -F '\t' 'NR==1{next}
{
 m=$2
 if(!n[m])modes[++nm]=m
 n[m]++;time[m]+=$4/$3;first[m]+=$14;tok[m]+=$5;ok[m]+=$6;len[m]+=$8;hit[m]+=$9;fix[m]+=$10;lost[m]+=$11;recovered[m]+=$12;prefix[m]+=$13
}
END{
 print "mode        tok/s  us/tok first_us  full   same-history  +fixed  -lost  first_fixed  prefix"
 for(i=1;i<=nm;i++){
 m=modes[i]
 printf "%-10s %7.0f  %6.2f %7.2f %d/%d    ",m,tok[m]*1e9/time[m],time[m]/tok[m]/1000,first[m]/tok[m]/1000,ok[m],n[m]
 if(m~/^(Dense|TeamDense|Simd)$/)print "-"
 else printf "%3d/%-3d       %3d    %3d        %2d        %d\n",hit[m],len[m],fix[m],lost[m],recovered[m],prefix[m]
 }
}' "$data"
done
done
