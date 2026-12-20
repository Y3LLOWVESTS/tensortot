#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-saved}" in
    saved) dirs=(evidence/tt22/{probe,check,refine,curve,confirm,fresh,stress,isolate,blind}) ;;
    probe|check|refine|curve|confirm|fresh|stress|isolate|blind) dirs=("$(cat "runs/tt22/$1")") ;;
    *) exit 2 ;;
esac
for d in "${dirs[@]}"; do
    (cd "$d" && shasum -a 256 -qc results.sha256)
    echo "$d"
    awk -F '\t' 'FNR>1{
        m=$2
        if(!n[m])order[++k]=m
        n[m]++;ns[m]+=$5;t[m]+=$4;b[m]+=$6;h[m]+=$7;ok[m]+=$8;sk[m]+=$10
    }END{
        print "method      tok/s  xDense  xTeam   full  body_us  head_us skips"
        for(i=1;i<=k;i++){m=order[i];rate=t[m]*1e9/ns[m]
            printf "%-10s %6.0f %6.2f %6.2f   %d/%d %8.2f %7.2f %4d\n",m,rate,rate*ns["Dense"]/t["Dense"]/1e9,rate*ns["TeamDense"]/t["TeamDense"]/1e9,ok[m]/2,n[m]/2,b[m]/t[m]/1000,h[m]/t[m]/1000,sk[m]/2
        }
    }' "$d/trials.tsv"
    awk -F '\t' 'NR>1{printf "%s %.1f ",$1,$3/$2/1000} END{print "us/step"}' "$d/profile.tsv"
done
