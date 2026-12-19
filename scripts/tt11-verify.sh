#!/bin/bash
set -euo pipefail
export LC_ALL=C
cd "$(dirname "$0")/.."
base="$PWD"
(cd evidence/tt11 && shasum -a 256 -qc results.sha256)
shasum -a 256 -qc native/tt11/base.sha256
awk '$2 ~ /^(native|scripts)\// && length($1)==64' evidence/tt11/build.txt | shasum -a 256 -qc -
target="${1:-evidence/tt11}"
if [[ "$target" == latest ]]; then target="$(cat runs/tt11/latest)"; fi
if [[ "$target" != evidence/tt11 ]]; then
    (cd "$target" && shasum -a 256 -qc results.sha256 && shasum -a 256 -qc "$base/evidence/tt11/ids.sha256")
    for f in warm-audit fresh-audit confirm-audit; do cmp "$target/$f.tsv" "evidence/tt11/$f.tsv"; done
fi
awk -F '\t' 'FNR==1{next} {if($2!=$4+$5+$6 || $3!=$4+$5)exit 1; n+=$2; r+=$4; a+=$11}END{printf "Audited %d positions | Rapid %d | Rank %d\n",n,r,a;if(n!=1792)exit 1}' "$target"/{warm,fresh,confirm}-audit.tsv
for setname in warm cold confirm extended; do
    awk -F '\t' '
    NR==FNR {if(FNR>1){rate[$1]=$2;matches[$1]=$5;starts[$1]=$6;prop[$1]=$7;acc[$1]=$8}next}
    FNR==1{next}
    {
        m=$2; key=m SUBSEP $1 SUBSEP $3
        if(seen[key]++ || $5<=0 || $9>$8 || $9+$11!=$4+($12=="eos"))bad=1
        if(m ~ /^(Dense|TeamDense|TwinRapid|TwinRank|Select|Route|Bigram)$/ && !$6)bad=1
        outputs[m]+=$4;ns[m]+=$5;proposed[m]+=$8;accepted[m]+=$9
        if($3==0){count[m]++;same[m]+=$6}
    }
    END{
        for(m in rate){
            if(!ns[m] || count[m]!=starts[m] || same[m]!=matches[m] || proposed[m]!=prop[m] || accepted[m]!=acc[m])exit 1
            delta=1e9*outputs[m]/ns[m]-rate[m];if(delta< -0.0051 || delta>0.0051)bad=1
        }
        if(count["TwinRank"]!=count["Dense"] || !count["Dense"] || bad)exit 1
    }' "$target/$setname-rates.tsv" "$target/$setname.tsv"
done
echo "TT11 evidence verified | $target"
