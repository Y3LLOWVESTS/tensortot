#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
d=evidence/tt21b
if [[ "${1:-saved}" == latest ]]; then d="$(cat runs/tt21b/latest)"; fi
(cd "$d" && shasum -a 256 -qc results.sha256)
awk -F '\t' 'NR>1{
 m=$3
 if(!(m in ns))order[++k]=m
 ns[m]+=$6; t[m]+=$5; b[m]+=$7;h[m]+=$8
 if($4==0){matches[m]+=$10;miss[m]+=$12;n[m]++;dec[m]+=$13}
}
END{
 print "method     tok/s   xDense    xTeam  matches  omitted   body_us  head_us"
 for(i=1;i<=k;i++){
 m=order[i];rate=t[m]*1e9/ns[m]
 printf "%-9s %7.1f %7.3f %7.3f    %2d/%d    %3d/%d  %7.2f  %7.2f\n",m,rate*1.,rate*ns["Dense"]/t["Dense"]/1e9,rate*ns["TeamDense"]/t["TeamDense"]/1e9,matches[m],n[m],miss[m],dec[m],b[m]/t[m]/1000,h[m]/t[m]/1000
 }
}' "$d/trials.tsv"
