set -euo pipefail
cd "$(dirname "$0")"
(cd baseline && shasum -a 256 -q -c -) < ids.sha256
awk -F '\t' '
FNR>1{n[$4]+=$5; t[$4]+=$7; if($4=="tt02")a[FILENAME,$1,$2]=$7; if($4=="tt03")b[FILENAME,$1,$2]=$7}
END{
 for(i in a){if(!(i in b))exit 1; pairs++; if(a[i]>b[i])wins++}
 if(pairs!=18 || n["tt03"]!=1152 || n["tt02"]!=1152 || n["fused"]!=1152)exit 1
 printf "Rust pooled | TT02 %.2f fused %.2f TT03 %.2f tok/s | %d/%d pairs faster\n",1152e9/t["tt02"],1152e9/t["fused"],1152e9/t["tt03"],wins,pairs
}' results/initial/decode.tsv results/decode.tsv
jq -sr 'map(select(.rep>0)) | if (length==18 and all(.stable and .eval_count==64)) then "Stock API greedy screen | \(((map(.eval_count)|add)*1e9/(map(.eval_duration)|add)*100|round)/100) eval tok/s" else error("Unexpected stock data") end' results/stock.jsonl results/stock2.jsonl
for label in story forest boy; do
  expected="$(awk -v p="$label.reply" '$2==p {print $1}' results/text.sha256)"
  jq -sr --arg n "$label" --arg x "$expected" 'map(select(.case==$n))| if length==8 and all(.sha256==$x) then "\($n) reply bytes match" else "\($n) reply bytes differ" end' results/stock.jsonl results/stock2.jsonl
done
awk -F '\t' 'NR>1{a[$3]+=$5;b[$3]+=$6}END{for(i in a)if(a[i]/b[i]>peak){peak=a[i]/b[i];best=i}printf "Best perfect verification %.3fx at m=%s\n",peak,best}' results/verify.tsv
awk -F '\t' 'NR>1&&$3==96{x[$1,$2]=$4}END{for(i=0;i<=5;i+=5) printf "Layer %d | retained energy 96/768 | orbit %.2f%% learned map %.2f%% PCA %.2f%% hindsight %.2f%%\n",i,100*x[i,"orbit"],100*x[i,"mapped"],100*x[i,"pca24"],100*x[i,"oracle"]}' results/routing.tsv
awk 'NR>1{print $1, $5/$4}' results/access-final.tsv | LC_ALL=C sort -k1,1 -k2,2n | awk 'NR%6==3{v=$2}NR%6==4{printf "%s %.3f us/bank\n",$1,(v+$2)/2000}'
