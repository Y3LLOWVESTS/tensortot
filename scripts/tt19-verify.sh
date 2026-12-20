#!/bin/bash
set -euo pipefail
export LC_ALL=C
cd "$(dirname "$0")/.."
ref=evidence/tt19
case "${1:-saved}" in
    saved) d="$ref" ;;
    repeat) d="$ref/repeat" ;;
    latest) d="$(cat runs/tt19/latest)"
        [[ "$d" =~ ^runs/tt19/launch\.[a-zA-Z0-9]+$ && ! -L "$d" ]] || exit 1
        (cd "$d" && shasum -a 256 -qc results.sha256 && shasum -a 256 -qc "$OLDPWD/$ref/ids.sha256")
        cmp "$d/diagnosis.tsv" "$ref/diagnosis.tsv"
        cmp "$d/audit.tsv" "$ref/audit.tsv" ;;
    *) echo 'Use saved, repeat, or latest after an unmodified full run.' >&2; exit 2 ;;
esac
(cd "$ref" && shasum -a 256 -qc results.sha256)
(cd "$ref/pilot" && shasum -a 256 -qc results.sha256)
(cd "$ref/repeat" && shasum -a 256 -qc results.sha256)
for item in ids.sha256 audit.tsv diagnosis.tsv; do cmp "$ref/$item" "$ref/repeat/$item"; done
shasum -a 256 -qc native/tt19/base.sha256
for b in "$ref/build.txt" "$d/build.txt"; do
    awk '$2 ~ /^(native|scripts)\// && length($1)==64' "$b" | shasum -a 256 -qc -
    grep -q 'threads=4 mode=full warm_repeats=2' "$b"
done
cmp evidence/tt18/audit.tsv "$d/audit.tsv"
for group in warm cold novel extended holdout extra; do
    reps=1
    case "$group" in warm) n=18; reps=2;; cold|novel|holdout) n=16;; extended) n=48;; extra) n=14;; esac
    awk -F '\t' -v n="$n" -v reps="$reps" '
    function abs(x){return x<0?-x:x}
    NR==FNR{
        if(FNR==1)next
        if(($1 in rate)||$6!=n) bad=1
        rate[$1]=$2;x[$1]=$3;t[$1]=$4;ok[$1]=$5;lo[$1]=$7;nr++;next
    }
    FNR==1{next}
    {
        m=$2;r=$3
        if(!(m in rate)||NF!=16||r>=reps||r<0||seen[$1,m,r]++||$5<=0||$4<0||$6!=($7==0)||($8!="limit"&&$8!="eos"))bad=1
        if(($13+$14+$15+$16)>$5)bad=1
        if(m ~ /Pair$/ && ($11>$12||$12*2-$11>$4+($8=="eos")))bad=1
        if(m=="Compact"&&($6!=hit[$1,"Echo",r]||$7!=first[$1,"Echo",r]))bad=1
        if(m=="Vector"&&($6!=hit[$1,"Branch",r]||$7!=first[$1,"Branch",r]))bad=1
        hit[$1,m,r]=$6;first[$1,m,r]=$7
        ns[m]+=$5;tok[m]+=$4;count[m]++;same[m]+=$6;tn[m,r]+=$4;ts[m,r]+=$5
    }
    END{
        split("Dense TeamDense Simd Echo Compact Branch EchoPair WidePair SelectPair Carry Vector Prune",modes," ")
        if(nr!=12||ok["Dense"]!=n||ok["TeamDense"]!=n)exit 1
        for(i=1;i<=12;i++)if(!(modes[i] in rate))exit 1
        for(m in rate){
            if(count[m]!=n*reps||same[m]!=ok[m]*reps||ns[m]<=0)exit 1
            v[m]=tok[m]*1e9/ns[m]
            for(r=0;r<reps;r++){
                if(ts[m,r]<=0||tn["Dense",r]<=0)exit 1
                q=tn[m,r]/ts[m,r]/(tn["Dense",r]/ts["Dense",r])
                if(!r||q<low[m])low[m]=q
            }
        }
        for(m in v)if(abs(v[m]-rate[m])>.0051||abs(v[m]/v["Dense"]-x[m])>.000051||abs(v[m]/v["TeamDense"]-t[m])>.000051||abs(low[m]-lo[m])>.000051)bad=1
        if(bad)exit 1
    }' "$d/$group-rates.tsv" "$d/$group.tsv"
    if [[ "${1:-saved}" == latest ]]; then
        awk -F '\t' '
        NR==FNR{
           if($2=="Dense"){starts++;p[$1]=$3;c[$1]=$4;truth[$1]=$5}
           if($3!=p[$1]||$4!=c[$1])exit 1
           paths++
           id[$1,$2]=$5;next
        }
        FNR==1{next}
        {
           body=id[$1,$2];gold=truth[$1]
           if(!length(gold)||!length(body)|| (body==gold)!=$6)exit 1
           gsub(/\[|\]|,/," ",body);gsub(/\[|\]|,/," ",gold)
           n=split(body,a," ");m=split(gold,b," ");j=1
           while(j<=n&&j<=m&&a[j]==b[j])j++
           if((a[n]==2?"eos":"limit")!=$8||n-(a[n]==2)!=$4||n>c[$1]||($8=="limit"&&n!=c[$1])||($6?0:j)!=$7)exit 1
           if($3==0)k++
        }
        END{if(paths!=k||k!=starts*12)exit 1}' "$d/$group.ids" "$d/$group.tsv"
    fi
done
awk -F '\t' '
NR==FNR{
    if(FNR==1)next
    if(NF!=24||($1 in count)||$3+$6+$7!=$2||$5>$4||$6>$4||$19>$18||$16-$3!=$20-$21||$22>$2)bad=1
    count[$1]=$2;first[$1]=$8;branch[$1]=$24;num++;n+=$2;next
}
FNR>1&&$3==0{
    if(!($1 in count))bad=1
    if($2=="Dense"&&count[$1]!=$4+($8=="eos"))bad=1
    if($2=="Echo"&&$7!=first[$1])bad=1
    if($2=="Branch"&&$7!=branch[$1])bad=1
    starts[$2]++;matches[$2]+=$6
}
END{
    if(bad||num!=128)exit 1
    for(m in starts)if(starts[m]!=num)exit 1
    printf "TT19 | %d starts | %d decisions | full matches",num,n
    split("Dense TeamDense Simd Echo Compact Branch EchoPair WidePair SelectPair Carry Vector Prune",modes," ")
    for(i=1;i<=12;i++)if(matches[modes[i]]==num)printf " %s",modes[i]
    print ""
}' "$d/diagnosis.tsv" "$d"/{warm,cold,novel,extended,holdout,extra}.tsv
