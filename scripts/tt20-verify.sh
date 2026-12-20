#!/bin/bash
set -euo pipefail
export LC_ALL=C
cd "$(dirname "$0")/.."
ref=evidence/tt20
case "${1:-saved}" in
    saved) d="$ref" ;;
    latest) d="$(cat runs/tt20/latest)"
        [[ "$d" =~ ^runs/tt20/launch\.[a-zA-Z0-9]+$ && ! -L "$d" ]] || exit 1
        (cd "$d" && shasum -a 256 -qc results.sha256 && shasum -a 256 -qc "$OLDPWD/$ref/ids.sha256")
        cmp "$d/audit.tsv" "$ref/audit.tsv" ;;
    *) echo 'Use saved or latest after an unmodified full run.' >&2; exit 2 ;;
esac
(cd "$ref" && shasum -a 256 -qc results.sha256)
(cd "$ref/pilot" && shasum -a 256 -qc results.sha256)
shasum -a 256 -qc native/tt20/base.sha256
for b in "$ref/build.txt" "$d/build.txt"; do
    awk '$2 ~ /^(native|scripts)\// && length($1)==64' "$b" | shasum -a 256 -qc -
    grep -q 'threads=4 mode=full warm_repeats=2' "$b"
done
for sub in probe micro; do (cd "$ref/$sub" && shasum -a 256 -qc results.sha256); done
awk -F '\t' 'NR>1{if($3!=$10)exit 1; n++; for(i=5;i<=22;i++)agree[i]+=($i==$3)}END{if(n!=24||agree[9]!=12||agree[11]!=17||agree[16]!=23)exit 1}' "$ref/probe/probe.tsv"
for group in warm cold novel extended holdout extra blind; do
    reps=1
    case "$group" in warm) n=18; reps=2;; cold|novel|holdout) n=16;; extended) n=48;; extra) n=14;; blind) n=8;; esac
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
        if(m~/^(Agree|Margin|Lock)$/ && ($12>$11||$11>$4+($8=="eos")))bad=1
        if(m=="Seeded"&&($6!=hit[$1,"Simd",r]||$7!=first[$1,"Simd",r]))bad=1
        hit[$1,m,r]=$6;first[$1,m,r]=$7
        ns[m]+=$5;tok[m]+=$4;count[m]++;same[m]+=$6;tn[m,r]+=$4;ts[m,r]+=$5
    }
    END{
        split("Dense TeamDense Simd Prune Native Orbit Shift More Recall Lens Agree Margin Lock Seeded Compact",modes," ")
        if(nr!=15||ok["Dense"]!=n||ok["TeamDense"]!=n)exit 1
        for(i=1;i<=15;i++)if(!(modes[i] in rate))exit 1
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
        END{if(paths!=k||k!=starts*15)exit 1}' "$d/$group.ids" "$d/$group.tsv"
    fi
done
awk -F '\t' '
NR==FNR{
    if(FNR==1)next
    if(NF!=14||($1 in count)||$10>$2||$12>$11||$11>$2)bad=1
    for(j=3;j<=9;j++)if($j<0||$j>$10)bad=1
    count[$1]=$2;first[$1]=$13;missing[$1]=$14;num++;n+=$2;next
}
FNR>1&&$3==0{
    if(!($1 in count))bad=1
    if($2=="Dense"&&count[$1]!=$4+($8=="eos"))bad=1
    if($2=="Recall"&&$7!=first[$1])bad=1
    if($2=="Lens"&&missing[$1]>0&&($7==0||$7>missing[$1]))bad=1
    starts[$2]++;matches[$2]+=$6
}
END{
    if(bad||num!=136)exit 1
    for(m in starts)if(starts[m]!=num)exit 1
    printf "TT20 | %d starts | %d decisions | full matches",num,n
    split("Dense TeamDense Simd Prune Native Orbit Shift More Recall Lens Agree Margin Lock Seeded Compact",modes," ")
    for(i=1;i<=15;i++)if(matches[modes[i]]==num)printf " %s",modes[i]
    print ""
}' "$d/audit.tsv" "$d"/{warm,cold,novel,extended,holdout,extra,blind}.tsv
