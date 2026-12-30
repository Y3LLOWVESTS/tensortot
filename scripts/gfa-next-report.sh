#!/bin/bash
set -euo pipefail
export LC_ALL=C
cd "${1:?run directory}"
echo "Review | $PWD"
[[ -s plan.tsv ]] || { echo "Missing run plan" >&2;exit 1; }
complete=0
if [[ -s SHA256SUMS ]];then
    shasum -a 256 -s -c SHA256SUMS
    complete=1
else
    echo "Incomplete run. No speedups qualified."
fi
while read -r fixture mode ref limit cap width flags adaptive rounds;do
    dir="$fixture/$mode"
    if [[ ! -s "$dir/result.tsv" ]];then
        [[ "$complete" == 0 ]] || exit 1
        continue
    fi
    awk -F '\t' -v limit="$limit" -v width="$width" -v maxrounds="$rounds" '
        FILENAME==ARGV[1] {
            if(NR!=1||NF!=11||($1!="partial"&&$1!="limit"&&$1!="eog")||$2<1||$2>limit||$3<=0||$4<=0)bad=1
            if(($1=="limit"&&$2!=limit)||($1=="partial"&&($2>=limit||$6!=maxrounds)))bad=1
            n=$2;t=$3;first=$5;r=$6;hits=$7;offers=$8;reuse=$10;pack=$11;next
        }
        FILENAME==ARGV[2] {
            if(NF!=3||$1!=FNR||$2<0||$2>=151936||length($3)!=64||$3~/[^a-f0-9]/)bad=1
            ids++;next
        }
        FNR>1 {
            if(NF!=9||$1!=FNR-1||$2<1||$2>width||$2>limit-count||$3<1||$3>$2||$4!=$3-1||$5<=0)bad=1
            if(FNR==2&&$5!=first)bad=1
            count+=$3;dt+=$5;h+=$4;o+=$2-1;rr++;u+=$8;q+=$9
        }
        END{if(bad||ids!=n||count!=n||dt!=t||rr!=r||r>maxrounds||h!=hits||o!=offers||u!=reuse||q!=pack)exit 1}
    ' "$dir/result.tsv" "$dir/scores.tsv" "$dir/rounds.tsv" || { echo "Invalid evidence in $dir" >&2;exit 1; }
done <plan.tsv
compare_outputs(){
    local left=$1 right=$2 a b na nb common
    if [[ ! -s "$right/result.tsv" ]];then echo missing;return;fi
    read -r a na _ <"$left/result.tsv"
    read -r b nb _ <"$right/result.tsv"
    common=$((na<nb?na:nb))
    if ! cmp -s "$left/prompt.ids" "$right/prompt.ids";then
        echo MISMATCH
    elif [[ "$a" == partial || "$b" == partial ]];then
        if cmp -s <(head -n "$common" "$left/scores.tsv") <(head -n "$common" "$right/scores.tsv");then
            echo "prefix-$common"
        else
            echo MISMATCH
        fi
    elif [[ "$a" != "$b" || "$na" != "$nb" ]] || ! cmp -s "$left/scores.tsv" "$right/scores.tsv";then
        echo MISMATCH
    else
        echo match
    fi
}
bad=0
echo "Decode rates include verification and rollback. Ratios require matching IDs, score hashes and stop."
while read -r fixture mode ref limit cap width flags adaptive rounds;do
    dir="$fixture/$mode";base="$fixture/$ref"
    if [[ ! -s "$dir/result.tsv" ]];then echo "$dir | unfinished";continue;fi
    read -r end n dt pre first nr hits offers disk reuse packed <"$dir/result.tsv"
    status=$(compare_outputs "$dir" "$base")
    stock=off
    if [[ -d "$fixture/stock" ]];then stock=$(compare_outputs "$dir" "$fixture/stock");fi
    if [[ "$status" == MISMATCH || "$stock" == MISMATCH ]];then bad=1;fi
    if [[ "$mode" == "$ref" && "$status" == match ]];then status=control;fi
    ratio=-
    if [[ "$complete" == 1 && "$mode" != stock && "$status" == match && ( "$stock" == off || "$stock" == match ) ]];then
        ratio=$(awk -v dt="$dt" -v pre="$pre" '{printf "%.3fx decode, %.3fx incl. prefill",$3/dt,($3+$4)/(dt+pre)}' "$base/result.tsv")
    fi
    if [[ "$complete" == 1 && "$mode" != stock && "$stock" == match && ( "$status" == control || "$status" == match ) ]];then
        stock=$(awk -v dt="$dt" '{printf "match %.3fx decode",$3/dt}' "$fixture/stock/result.tsv")
    fi
    rate=$(awk -v dt="$dt" -v n="$n" 'BEGIN{printf "%.5f",n*1000000/dt}')
    echo "$dir | $end $n tok | $rate tok/s | $hits/$offers accepted in $nr passes | vs $ref $status $ratio | stock=$stock | reuse=$reuse Q6=$packed"
    if (( (flags & 2) && !reuse ));then echo "  No gate/up reuse observed in decode.";fi
done <plan.tsv
if [[ "$bad" == 1 ]];then echo "Output mismatch. Do not promote the affected variant." >&2;exit 1;fi
