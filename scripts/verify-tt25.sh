#!/bin/bash
set -euo pipefail
export LC_ALL=C
cd "$(dirname "$0")/.."
shasum -a 256 -qc native/tt25/source.sha256
(cd evidence/tt25 && shasum -a 256 -qc results.sha256)
awk -F '\t' '
NR==1 {next}
NF!=13 || seen[$1]++ || $5>$6 || $6>$4 || $7>$8 || $8!=15 || $12<=0 || $13!=($12>=600) {bad=1}
{
 if($2!="SEED" && (!accepted[$2] || $3!=depth[$2]+1))bad=1
 if($13==1){h++;accepted[$1]=1;if($3>0)m++}
 depth[$1]=$3;n++
 if($13==1 && $7==$8)w++
}
END {if(bad||n!=500||h!=424||m!=401||w!=0)exit 1
printf "TT25 | %d trials | %d retained at 600x+ | %d rejected | %d high-range mutations | %d exact\n",n,h,n-h,m,w}
' evidence/tt25/ledger.tsv
awk -F '\t' 'NR==1||$13==1' evidence/tt25/ledger.tsv | cmp -s - evidence/tt25/high.tsv
awk -F '\t' 'FNR==NR {if(FNR>1)seen[$1]=$0;next} FNR>1&&(!($1 in seen)||$0!=seen[$1]){bad=1} END{exit bad}' evidence/tt25/high.tsv evidence/tt25/frontier.tsv
