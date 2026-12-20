#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
d=$(cat runs/tt17/latest)
(cd "$d" && shasum -a 256 -qc results.sha256)
awk -F '\t' '
$2=="Dense" {
  gsub(/\[|\]|,/, " ", $3)
  gsub(/\[|\]|,/, " ", $5)
  n=split($3,p," ")
  r=split($5,t," ")
  starts++
  for (i=1;i<=r;i++){
    context=""
    for (lag=1;lag<=32;lag++){
      context=(n>=lag?p[n+1-lag]:"_")"/"context
      if(lag!=1&&lag!=2&&lag!=4&&lag!=8&&lag!=16&&lag!=32)continue
      k=lag SUBSEP context
      c=++observed[k,t[i]]
      if(c>peak[k]){peak[k]=c;correct[lag]++}
    }
    p[++n]=t[i]
    decisions++
  }
}
END{
  print "window\tstarts\tdecisions\tupper_correct\tunavoidable_errors"
  for(lag=1;lag<=32;lag*=2)printf "%d\t%d\t%d\t%d\t%d\n",lag,starts,decisions,correct[lag],decisions-correct[lag]
}' "$d"/{warm,cold,extended,novel,holdout}.ids
