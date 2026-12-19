#!/bin/bash
set -euo pipefail
export LC_ALL=C
cd "$(dirname "$0")/.."
base="$PWD"
record=evidence/tt12
(cd "$record" && shasum -a 256 -qc results.sha256)
shasum -a 256 -qc native/tt12/base.sha256
awk '$2 ~ /^(native|scripts)\// && length($1)==64' "$record/build.txt" | shasum -a 256 -qc -
target="${1:-$record}"
if [[ "$target" == latest ]]; then target="$(cat runs/tt12/latest)"; fi
if [[ "$target" != "$record" ]]; then
    (cd "$target" && shasum -a 256 -qc results.sha256 && shasum -a 256 -qc "$base/$record/ids.sha256")
    for f in warm-audit novel-audit warm-depth novel-depth; do cmp "$record/$f.tsv" "$target/$f.tsv"; done
fi
awk -F '\t' '
FNR==1{next}
{
    if($6+$14-$15!=$8 || $3>$2 || $6>$3 || $8>$3 || $10>$2*15072 || $11>$10 || $12>$10 || $11<256*$2 || $12<256*$2)bad=1
    n+=$2
}
END{if(bad || n!=1280)exit 1}' "$target"/{warm,novel}-audit.tsv
awk -F '\t' 'FNR>1 && ($3+$11-$12!=$4 || $10>$2){exit 1}' "$target"/{warm,novel}-depth.tsv
for group in warm novel cold extended; do
    repetitions=1
    case "$group" in
        warm) prompts=18; repetitions=2 ;;
        novel) prompts=8 ;;
        cold) prompts=16 ;;
        extended) prompts=48 ;;
    esac
    gzip -dc "$record/$group.ids.gz" | awk -v total="$prompts" -v reps="$repetitions" -F '\t' '
    function abs(x){return x<0?-x:x}
    FILENAME=="-"{
        if(NF!=5)bad=1
        key=$1 SUBSEP $2
        if(key in ids)bad=1
        ids[key]=$5
        if($2=="Dense"){prompt[$1]=$3;limit[$1]=$4;ref[$1]=$5}
        if(prompt[$1]!=$3 || limit[$1]!=$4)bad=1
        gsub(/[][]/,"",$5)
        len=split($5,tok,/, /)
        if(len<1 || len>$4)bad=1
        for(i=1;i<=len;i++){
            if(tok[i]!~/^[0-9]+$/ || tok[i]>=32000 || (tok[i]==2 && i<len))bad=1
        }
        eos=(tok[len]==2)
        if(!eos && len!=$4)bad=1
        outputs[key]=len-eos
        stop[key]=eos?"eos":"limit"
        eq[key]=(ids[key]==ref[$1])
        gold=ref[$1];gsub(/[][]/,"",gold)
        n=split(gold,r,/, /)
        i=1;while(i<=len && i<=n && r[i]==tok[i])i++
        diff[key]=eq[key]?0:i
        num++
        next
    }
    FNR==1{next}
    FILENAME ~ /-rates.tsv$/{
        if($1 in rate || $6!=total)bad=1
        rate[$1]=$2;rd[$1]=$3;rt[$1]=$4;ok[$1]=$5;worst[$1]=$7;nm++
        next
    }
    {
        m=$2;k=$1 SUBSEP m
        if(!(m in rate) || !(k in ids) || $3<0 || $3>=reps || seen[k,$3]++ || $5<=0)bad=1
        if(outputs[k]!=$4 || stop[k]!=$8 || eq[k]!=$6 || diff[k]!=$7)bad=1
        if(m~/^(Dense|TeamDense|Band4|Band7)$/ && !$6)bad=1
        ns[m]+=$5;out[m]+=$4;matches[m]+=$6;count[m]++
        pt[m,$3]+=$5;pn[m,$3]+=$4
    }
    END{
        if(nm!=18 || num!=nm*total)exit 1
        for(m in rate){
            if(ns[m]<=0 || count[m]!=total*reps || matches[m]!=ok[m]*reps)exit 1
            speed[m]=1e9*out[m]/ns[m]
            if(abs(speed[m]-rate[m])>0.0051)bad=1
        }
        for(m in rate){
            if(abs(speed[m]/speed["Dense"]-rd[m])>0.000051 || abs(speed[m]/speed["TeamDense"]-rt[m])>0.000051)bad=1
            low=1e20
            for(i=0;i<reps;i++){
                x=pn[m,i]*pt["Dense",i]/(pt[m,i]*pn["Dense",i])
                if(x<low)low=x
            }
            if(abs(low-worst[m])>0.000051)bad=1
        }
        if(bad)exit 1
    }' - "$target/$group-rates.tsv" "$target/$group.tsv"
done
awk '$2 ~ /^(native|scripts)\// && length($1)==64' "$record/repair-build.txt" | shasum -a 256 -qc -
for group in warm novel cold extended repair; do
    digest="$(gzip -dc "$record/$group.ids.gz" | shasum -a 256 | cut -d ' ' -f1)"
    grep -Fqx "$digest  $group.ids" "$record"/{ids,repair-ids}.sha256
done
if [[ "${2:-}" == repair ]]; then
    audit="$(cat runs/tt12/latest-repair)"
    (cd "$audit" && shasum -a 256 -qc results.sha256 && shasum -a 256 -qc "$base/$record/repair-ids.sha256")
    cmp "$audit/repair.tsv" "$record/repair.tsv"
    cmp "$audit/changes.tsv" "$record/changes.tsv"
fi
awk -F '\t' 'FNR>1{if($8>$3||$9>$8||$7!=1||$5!=1)bad=1; n+=$3;r+=$8;s+=$9;u+=$4;v+=$6}END{if(bad||NR!=107||n!=7808||r!=439||s!=2||u!=105||v!=104)exit 1}' "$record/repair.tsv"
{
    for group in warm cold novel extended; do gzip -dc "$record/$group.ids.gz" | awk -F '\t' '$2=="Dense"{printf "%s\t%s\t%s\t%s\n",$1,$3,$4,$5}'; done
} | cmp - <(gzip -dc "$record/repair.ids.gz" | sed -n '1,90p')
echo "TT12 evidence verified | 18 paths, 90 starts | 1,280 audited decisions | repair on 106 starts | $target"
