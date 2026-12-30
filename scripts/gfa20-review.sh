#!/bin/bash
set -euo pipefail
export LC_ALL=C
cd "$(dirname "$0")/../evidence/gfa20"
for key in ref128 cache48 cache126 cache384;do
    cmp -s ref128/prompt.ids "$key/prompt.ids"
    cmp -s ref128/scores.tsv "$key/scores.tsv"
    awk '$1!=NR || NF!=2 {exit 1} END{if(NR!=256)exit 1}' "$key/scores.tsv"
    slots=$(awk -v k="$key" '$2==k{print $6}' plan.tsv)
    if [[ "$key" != ref128 ]];then
        awk 'NR==2 && $1=="ref128" && $2=="EXACT" && $3==256 && $4==256 && $5==0 && $6==256 && $7==256 && $8==0 && $9==0{ok=1} END{exit !(ok && NR==2)}' "$key/compare.tsv"
    fi
    awk -v k="$key" -v s="$slots" 'NR==FNR{if(FNR>1){passes++; tokens+=$3; hits+=$4; us+=$5; bytes+=$6}next}
    {width=(k=="ref128"?128:256)
     if($1!="limit" || tokens!=256 || $2!=tokens || $3!=us || $4<=0 || passes!=256/width || $6!=passes || hits!=256-passes || $7!=hits || $8!=hits || $9!=bytes || $12!=width || $17!=s || $18!=s)exit 1
     printf "%-9s %.4f t/s | %.3f incl | %.2f GB read | %d passes\n",k,tokens*1e6/us,tokens*1e6/(us+$4),bytes/1e9,passes
     rows++} END{if(rows!=1)exit 1}' "$key/rounds.tsv" "$key/result.tsv"
done
echo "Archived IDs and comparison records agree | raw logits require a fresh local run"
