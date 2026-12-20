#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
base="$PWD/evidence/tt14"
(cd "$base" && shasum -a 256 -qc results.sha256)
shasum -a 256 -qc native/tt14/base.sha256
awk '$2 ~ /^(native|scripts)\// && length($1)==64' "$base/build.txt" | shasum -a 256 -qc -
d="$base"
if [[ "${1:-}" == latest ]]; then
    d="$(cat runs/tt14/latest)"
    (cd "$d" && shasum -a 256 -qc results.sha256)
fi
for group in warm cold extended novel; do
    cmp "$base/$group.ids" "$d/$group.ids"
    awk -F '\t' 'NR==FNR{if(FNR>1){rate[$1]=$2;ok[$1]=$5;n[$1]=$6}next}
    FNR>1{if($5<=0 || seen[$1,$2,$3]++)bad=1;ns[$2]+=$5;tok[$2]+=$4;if($3==0){count[$2]++;same[$2]+=$6}}
    END{for(m in rate){if(ns[m]<=0||count[m]!=n[m]||same[m]!=ok[m])exit 1;delta=tok[m]*1e9/ns[m]-rate[m];if(delta>0.0051||delta< -0.0051)bad=1}if(bad)exit 1}' "$d/$group-rates.tsv" "$d/$group.tsv"
done
awk -F '\t' 'FNR>1&&$3==0{n[$2]++;m[$2]+=$6;s[$2]+=$9;r[$2]+=$11;c[$2]+=$10}END{for(i in n){if(n[i]!=98)exit 1;print i,m[i]"/"n[i],"unchecked",s[i],"replayed",r[i],"corrected",c[i]}}' "$d"/{warm,cold,extended,novel}.tsv
