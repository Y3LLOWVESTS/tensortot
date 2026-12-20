#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
d="$(cat "runs/tt21/$1")"
(cd "$d" && shasum -a 256 -qc results.sha256)
awk -F '\t' 'NR==1{next}
{
 m=$2
 if(!n[m])modes[++nm]=m
 n[m]++;time[m]+=$4/$3;tok[m]+=$5;ok[m]+=$6;len[m]+=$8;hit[m]+=$9;fix[m]+=$10;lost[m]+=$11;recovered[m]+=$12;prefix[m]+=$13
}
END{
 print "mode        tok/s  us/tok  full   same-history  +fixed  -lost  first_fixed  prefix"
 for(i=1;i<=nm;i++){
 m=modes[i]
 printf "%-10s %7.0f  %6.2f  %d/%d    ",m,tok[m]*1e9/time[m],time[m]/tok[m]/1000,ok[m],n[m]
 if(m~/^(Dense|TeamDense|Simd)$/)print "-"
 else printf "%3d/%-3d       %3d    %3d        %2d        %d\n",hit[m],len[m],fix[m],lost[m],recovered[m],prefix[m]
 }
}' "$d/trials.tsv"
