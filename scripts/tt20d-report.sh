#!/bin/bash
set -euo pipefail
export LC_ALL=C
cd "$(dirname "$0")/.."
mode="${1:-saved}"
bash scripts/tt20d-verify.sh "$mode"
d=evidence/tt20d
if [[ "$mode" == latest ]]; then d="$(cat runs/tt20d/latest)"; fi
awk -F '\t' '
FNR>1{
  m=$2
  if(!(m in seen)){order[++k]=m;seen[m]=1}
  if($3==0){
    matches[m]+=$6; cases[m]++; tokens[m]+=$4; time[m]+=$5
    fallback[m]+=$11;changed[m]+=$12
  }
  if(FILENAME~/\/warm.tsv$/){warm[m]+=$4;ns[m]+=$5;draft[m]+=$14;body[m]+=$15;head[m]+=$16}
}
END{
  print "Warm includes both rotations. The pool counts the first pass of each group."
  print "mode\twarm_tps\txDense\txTeam\tmatched\tpool_tps\tpool_xDense\tpool_xTeam\twarm_draft_us\tbody_us\thead_us\tfallback\tchanged"
  for(i=1;i<=k;i++){
    m=order[i]; a=warm[m]*1e9/ns[m];b=tokens[m]*1e9/time[m]
    printf "%s\t%.2f\t%.3f\t%.3f\t%d/%d\t%.2f\t%.3f\t%.3f\t",m,a,a*ns["Dense"]/warm["Dense"]/1e9,a*ns["TeamDense"]/warm["TeamDense"]/1e9,matches[m],cases[m],b,b*time["Dense"]/tokens["Dense"]/1e9,b*time["TeamDense"]/tokens["TeamDense"]/1e9
    if(!body[m])print "-\t-\t-\t-\t-"
    else printf "%.2f\t%.2f\t%.2f\t%s\n",draft[m]/warm[m]/1000,body[m]/warm[m]/1000,head[m]/warm[m]/1000,fallback[m]"\t"changed[m]
  }
  printf "Warm 600x budget %.4f us per token at %.0f tokens/s\n",ns["Dense"]/warm["Dense"]/600000,600e9*warm["Dense"]/ns["Dense"]
}' "$d"/{warm,cold,novel,extended,holdout,extra,blind,second}.tsv
awk -F '\t' 'FNR==1{for(i=2;i<=NF;i++)name[i]=$i;next}
{
  for(i=2;i<=8;i++){total[i]+=$i;if($1~/^second-/)novel[i]+=$i;else old[i]+=$i}
}
END{
  print "Dense history counts | first 136 | new 8 | all"
  for(i=2;i<=8;i++)printf "%s\t%d\t%d\t%d\n",name[i],old[i],novel[i],total[i]
}' "$d/audit.tsv"
awk -F '\t' 'FNR>1{c[$2,$4]++;one[$2]+=($3==1);n[$2]++}END{
for(m in n)printf "%s | %d first errors | %d at step one | %d outside | %d no_vote | %d outscored\n",m,n[m],one[m],c[m,"outside"],c[m,"no_vote"],c[m,"outscored"]
}' "$d/first.tsv"
