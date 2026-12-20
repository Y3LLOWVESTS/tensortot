#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-saved}" in saved|latest) ;; *) exit 2;; esac
bash scripts/tt16-verify.sh
for batch in tt17; do
    ref="evidence/$batch"
    (cd "$ref" && shasum -a 256 -qc results.sha256)
    shasum -a 256 -qc "native/$batch/base.sha256"
    awk '$2 ~ /^(native|scripts)\// && length($1)==64' "$ref/build.txt" | shasum -a 256 -qc -
    d="$ref"
    if [[ "$batch" == tt17 && "${1:-saved}" == latest ]]; then
        d=$(cat runs/tt17/latest)
        (cd "$d" && shasum -a 256 -qc results.sha256)
        (cd "$d" && shasum -a 256 -qc "$OLDPWD/$ref/ids.sha256")
    fi
    for g in warm cold novel extended holdout; do
        case "$g" in warm) n=18;reps=2;; cold|novel) n=16;reps=1;; extended) n=48;reps=1;; holdout) n=16;reps=1;; esac
        awk -F '\t' -v n="$n" -v reps="$reps" -v batch="$batch" '
        NR==FNR{if(FNR>1){nmodes++;rate[$1]=$2;x[$1]=$3;team[$1]=$4;ok[$1]=$5;if($6!=n)bad=1}next}
        FNR>1{m=$2;if(!(m in rate)||$5<=0||$3>=reps||$3<0||seen[$1,m,$3]++)bad=1;ns[m]+=$5;tok[m]+=$4;count[m]++;same[m]+=$6}
        function abs(x){return x<0?-x:x}
        END{
          for(m in rate){if(ns[m]<=0||count[m]!=n*reps||same[m]!=ok[m]*reps)exit 1;v[m]=tok[m]*1e9/ns[m]}
          if(nmodes!=9||ok["Dense"]!=n||ok["TeamDense"]!=n)exit 1
          for(m in v)if(abs(v[m]-rate[m])>0.0051||abs(v[m]/v["Dense"]-x[m])>.000051||abs(v[m]/v["TeamDense"]-team[m])>.000051)bad=1
          if(bad)exit 1
        }' "$d/$g-rates.tsv" "$d/$g.tsv"
    done
    awk -F '\t' 'FNR>1&&$3==0{n[$2]++;m[$2]+=$6}END{for(i in n){if(n[i]!=114)exit 1;if(m[i]==114)print i}}' "$d"/{warm,cold,extended,novel,holdout}.tsv | LC_ALL=C sort | tr '\n' ' '
    echo "| $batch verified across 114 starts"
done
awk -F '\t' 'NR>1{if($2!=768||$4>$12||$5>$12||$6>$12||$7>$12||$8>$12||$9<$10||$10<$11||$9>$2)exit 1}END{if(NR!=4)exit 1}' "$d/audit.tsv"
echo 'TT17 | checked 2,304 first-layer cache writes in the saved audit'
