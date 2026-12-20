#!/bin/bash
set -euo pipefail
export LC_ALL=C
cd "$(dirname "$0")/.."
mode="${1:-saved}"
bash scripts/tt19-verify.sh "$mode"
d=evidence/tt19
if [[ "$mode" == repeat ]]; then d="$d/repeat"; fi
if [[ "$mode" == latest ]]; then d="$(cat runs/tt19/latest)"; fi
awk -F '\t' '
FNR>1{
  m=$2
  if(!(m in seen)){order[++k]=m;seen[m]=1}
  if($3==0){
    matches[m]+=$6; cases[m]++; tokens[m]+=$4; time[m]+=$5
    if(m~/Pair$/){tried[m]+=$12;accepted[m]+=$12-$11}
  }
  if(FILENAME~/\/warm.tsv$/){warm[m]+=$4;ns[m]+=$5;draft[m]+=$14;body[m]+=$15;head[m]+=$16}
}
END{
  print "Warm includes both rotations. The pool counts the first pass of each group."
  print "mode\twarm_tps\txDense\txTeam\tmatched\tpool_tps\tpool_xDense\tpool_xTeam\twarm_draft_us\tbody_us\thead_us\taccepted/tried"
  for(i=1;i<=k;i++){
    m=order[i]; a=warm[m]*1e9/ns[m];b=tokens[m]*1e9/time[m]
    printf "%s\t%.2f\t%.3f\t%.3f\t%d/%d\t%.2f\t%.3f\t%.3f\t",m,a,a*ns["Dense"]/warm["Dense"]/1e9,a*ns["TeamDense"]/warm["TeamDense"]/1e9,matches[m],cases[m],b,b*time["Dense"]/tokens["Dense"]/1e9,b*time["TeamDense"]/tokens["TeamDense"]/1e9
    if(!body[m])print "-\t-\t-\t-"
    else printf "%.2f\t%.2f\t%.2f\t%s\n",draft[m]/warm[m]/1000,body[m]/warm[m]/1000,head[m]/warm[m]/1000,(tried[m]?accepted[m]"/"tried[m]:"-")
  }
  printf "Warm 600x budget %.4f us per token at %.0f tokens/s\n",ns["Dense"]/warm["Dense"]/600000,600e9*warm["Dense"]/ns["Dense"]
}' "$d"/{warm,cold,novel,extended,holdout,extra}.tsv
awk -F '\t' 'FNR>1{
    for(j=2;j<=NF;j++)x[j]+=$j
    if($8==1)imm++
    if($8>0)lost++
    if($1~/^tt19-/){n+=$2;e+=$3;b+=$16;p+=$22}
}
END{
  printf "Dense histories | %d steps | Echo %d | Branch %d | Prune %d\n",x[2],x[3],x[16],x[22]
  printf "First error | %d immediate | %d/%d in bank | %d outside bank and absent in history\n",imm,lost-x[9],lost,x[10]
  printf "Echo misses | %d in bank | %d outside bank | %d outside and unseen\n",x[7],x[6],x[5]
  printf "Echo ideal blocks | %.3f, %.3f, %.3f decisions per round at widths 2, 4, 8\n",x[2]/x[13],x[2]/x[14],x[2]/x[15]
  printf "TT19 extra | %d steps | Echo %d | Branch %d | Prune %d\n",n,e,b,p
}' "$d/diagnosis.tsv"
awk -F '\t' '
FNR>1&&$3==0&&($2=="Echo"||$2=="Branch"||$2=="Prune"){
  if($7==1){immediate[$2]++;failed[FILENAME,$1]++}
  if($2=="Echo")c++
}
END{
  for(i in failed)if(failed[i]==3)all++
  printf "First token misses | Echo %d | Branch %d | Prune %d | all three %d/%d\n",immediate["Echo"],immediate["Branch"],immediate["Prune"],all,c
}' "$d"/{warm,cold,novel,extended,holdout,extra}.tsv
