#!/bin/bash
set -euo pipefail
export LC_ALL=C
cd "$(dirname "$0")/.."
ref=evidence/tt20c
case "${1:-saved}" in
    saved) d="$ref" ;;
    latest) d="$(cat runs/tt20c/latest)"
        [[ "$d" =~ ^runs/tt20c/launch\.[a-zA-Z0-9]+$ && ! -L "$d" ]] || exit 1
        (cd "$d" && shasum -a 256 -qc results.sha256)
        for t in reasons overlap features; do cmp "$d/$t.tsv" "$ref/$t.tsv"; done ;;
    *) exit 2 ;;
esac
(cd "$ref" && shasum -a 256 -qc results.sha256)
shasum -a 256 -qc native/tt20c/base.sha256
for file in "$ref/build.txt" "$d/build.txt"; do
    awk '$2 ~ /^(native|scripts|evidence)\// && length($1)==64' "$file" | shasum -a 256 -qc -
done
awk -F '\t' '
FNR==1{next}
FILENAME~/overlap.tsv$/{seen[$1]=$2;overlap+=$2;cases+=($2>0);next}
FILENAME~/tt20b\/audit.tsv$/{expected[$1,"Recall"]=$3;count[$1]=$2;next}
FILENAME~/tt20\/audit.tsv$/{expected[$1,"More"]=$7;next}
{
    m=$2
    if(NF!=14||!($1 in seen)||$3!=count[$1]||s[$1,m]++||($3!=$4+$5+$6+$7)||$4+$9-$10!=$8||$14<$4||$14>$3)bad=1
    if(($1,m) in expected && expected[$1,m]!=$4)bad=1
    n[m]++;for(i=3;i<=10;i++)sum[m,i]+=$i
    if(!seen[$1]){clean[m]+=$4;cn[m]+=$3}
    top[m]+=$14;first[m,$12]++;one[m]+=($11==1);full[m]+=($11==0);wide[m]+=($13==0)
}
END{
    if(bad||n["Recall"]!=144||n["More"]!=144)exit 1
    printf "TT20C | full teacher histories shared on %d decisions in %d cases\n",overlap,cases
    print "mode\tn\thit4\toutside\tno_vote\toutscored\thit12\trescued\tlost\ttop8\tfailed_at_1\tcomplete4\tcomplete12\tclean_hits"
    for(m in n){
       printf "%s",m
       for(i=3;i<=10;i++)printf "\t%d",sum[m,i]
       printf "\t%d\t%d\t%d\t%d\t%d/%d\n",top[m],one[m],full[m],wide[m],clean[m],cn[m]
       printf "First error %s | outside %d | no_vote %d | outscored %d\n",m,first[m,"outside"],first[m,"no_vote"],first[m,"outscored"]
    }
}' "$d/overlap.tsv" evidence/tt20b/audit.tsv evidence/tt20/audit.tsv "$d/reasons.tsv"
cat "$d/features.tsv"
