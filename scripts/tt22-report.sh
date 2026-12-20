#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-saved}" in
    pooled)
        bash scripts/tt22-verify.sh
        awk -F '\t' '
        FNR>1 && $2~/^(Dense|TeamDense|Simd|Fine|Spin)$/{
            m=$2
            if(!n[m])order[++k]=m
            n[m]++;ns[m]+=$5;t[m]+=$4;b[m]+=$6;h[m]+=$7;ok[m]+=$8
            if(labels[$1,m,$3]++) exit 1
        }END{
            print "method      tok/s   xDense  xTeam  xSimd    full   body_us head_us"
            for(i=1;i<=k;i++){
                m=order[i]
                if(n[m]!=78)exit 1
                rate=t[m]*1e9/ns[m]
                printf "%-10s %7.1f   %5.2f   %4.2f   %4.2f   %2d/%d %8.2f %7.2f\n",m,rate,rate*ns["Dense"]/t["Dense"]/1e9,rate*ns["TeamDense"]/t["TeamDense"]/1e9,rate*ns["Simd"]/t["Simd"]/1e9,ok[m]/2,n[m]/2,b[m]/t[m]/1000,h[m]/t[m]/1000
            }
        }' evidence/tt22/{curve,confirm,fresh,stress,blind}/trials.tsv
        awk 'FNR>1 && $2~/^(Simd|Spin|Fine)$/{
            m=$2;if(!n[m])o[++k]=m;n[m]+=$3
            for(i=4;i<=9;i++)s[m,i]+=$i
        }END{
            print "profile     qkv    attn  output gate_up  active    down  steps"
            for(j=1;j<=k;j++){
                m=o[j];printf "%-8s",m
                for(i=4;i<=9;i++)printf "%8.2f",s[m,i]/n[m]/1000
                print "  " n[m]
            }
        }' evidence/tt22/{curve,confirm,fresh,stress,blind}/components.tsv
        awk 'NR>1{n+=$3;b+=$4;c+=$5;p+=$6;f+=$7}END{printf "%d Q4 blocks, %d linear, changes in slope %.3f%%, permuted %.3f%%, paired %.3f%%\n",n,f,b/n/30*100,c/n/30*100,p/n/28*100}' evidence/tt22/refine/curvature.tsv
        exit 0 ;;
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
