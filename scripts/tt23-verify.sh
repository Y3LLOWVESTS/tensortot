#!/bin/bash
set -euo pipefail
export LC_ALL=C
cd "$(dirname "$0")/.."
shasum -a 256 -qc native/tt21/base.sha256
shasum -a 256 -qc native/tt22/source.sha256
shasum -a 256 -qc native/tt23/source.sha256
(cd evidence/tt23 && shasum -a 256 -qc results.sha256)
awk -F '\t' '
    NR==1 {if(NF!=19)exit 1;next}
    {
        if(NF!=19 || seen[$1]++ || $9>$10 || $6<0 || $7<0)exit 1
        if($3!="error" && $3!="time" && $3!="stress" && $3!="endtime" && $3!="survivor")exit 1
        if($3=="error" || $3=="time"){if($9!=0 || $10!=0)exit 1}
        else {if($10!=7 || $11<=0 || $12<=0 || $13<=0 || $14<=0 || $5>0.010000001 || $8>=0.99)exit 1}
        if($3=="survivor"){if($9!=7 || $17<=1.01)exit 1;n++}
    }
    END {if(NR!=86 || n!=1)exit 1;printf "TT23 | %d archived candidates | %d stress-qualified | fresh holdout unused\n",NR-1,n}
' evidence/tt23/results.tsv
