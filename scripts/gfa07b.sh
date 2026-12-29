#!/bin/bash
set -euo pipefail
umask 077
export LC_ALL=C
cd "$(dirname "$0")/.."
[[ $# == 0 && -z "${GFA07_TRACE+x}" ]] || { echo "Use bash scripts/gfa07b.sh with GFA07_TRACE unset" >&2; exit 2; }
ref=evidence/gfa07b
mkdir -p runs/gfa07b
out=$(mktemp -d runs/gfa07b/lock.XXXXXX)
echo "GFA07B | $out"
work=$(mktemp -d "$out/build.XXXXXX")
trap 'rm -rf "$work"' EXIT
if [[ -z "${GFA_MODEL:-}" && ! -f models/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf ]]; then export GFA_MODEL="$HOME/Downloads/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"; fi
export GFA_MODEL="${GFA_MODEL:-$PWD/models/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf}"
if [[ "$GFA_MODEL" != /* ]]; then export GFA_MODEL="$PWD/$GFA_MODEL"; fi
awk 'length($1)==64 {print}' "$ref/manifest.txt" > "$out/sources.sha256"
shasum -a 256 -c "$out/sources.sha256" > "$out/source-check.txt"
while read -r hash path; do
  mkdir -p "$work/$(dirname "$path")"
  cp "$path" "$work/$path"
done < "$out/sources.sha256"
cat > "$out/config.lock" <<'LOCK'
reference=GFA07/screen.LXEgIy
model=Muse-Glimmer-1.5-30B-INT4-Q4_K
scope=synthetic_sparse
selection=min_logical_visits_then_min_median_ns
selected=adaptive
mode=4
historical_fastest_by_median_ns=reuse
threads=1
lanes=8
steps=9
gate_rows=128
up_rows=128
blocks_per_row=26
delta_limit=8
valid_cache_bypass_percent=90
cold_start=included
warmups=1
rotated_passes=5
flags=--edition=2021 -C opt-level=3 -C target-cpu=native -C overflow-checks=yes
LOCK
(cd "$work" && bash scripts/gfa07.sh) > "$out/original.log"
cp "$work"/runs/gfa07/screen.*/{manifest.txt,report.txt,times.tsv} "$out/"
diff -u "$ref/manifest.txt" "$out/manifest.txt"
grep -Fxq 'synthetic_sparse | 9 steps | changed 456/425984 | keep/delta/full 1608/48/8' "$out/report.txt"
grep -A6 '^synthetic_sparse ' "$out/report.txt" | grep -Fq 'PASS | 18432 bitwise scores per arm'
awk -F '\t' '
function med(a, i,j,k) {
  for(i=0;i<5;i++){
    k=0
    for(j=0;j<5;j++) if(a[j]<a[i] || (a[j]==a[i] && j<i)) k++
    if(k==2) return a[i]
  }
}
FNR==1 {run++; next}
$1=="synthetic_sparse" {
  key=$3 SUBSEP $4
  if ($2!=9 || $4!~/^[0-4]$/ || $5<=0 || seen[run,key]++) exit 2
  sig=$6 FS $7 FS $8
  if(run==1) original[key]=sig
  else if(original[key]!=sig) exit 3
  if($3=="adaptive" && ($6!=20992 || $8!=638976)) exit 4
  if($3=="packed" && $6!=479232) exit 5
  if($3=="shared8" && $6!=59904) exit 6
  t[run,$3,$4]=$5
  v[$3]=$6
}
END {
  split("packed shared8 reuse combined adaptive",names," ")
  print "arm\tvisits\told_us\tnew_us\told_vs_packed\tnew_vs_packed\told_vs_shared8\tnew_vs_shared8"
  for(i=1;i<=5;i++){
    name=names[i]
    for(r=1;r<=2;r++){
      for(p=0;p<5;p++){
        a[p]=t[r,name,p]
        if(a[p]<=0) exit 7
        b[p]=int(1000*t[r,"packed",p]/a[p])
        c[p]=int(1000*t[r,"shared8",p]/a[p])
      }
      m[r,name]=med(a)
      packed[r]=med(b)
      shared[r]=med(c)
    }
    if(v[name]<20992) exit 8
    printf "%s\t%d\t%d\t%d\t%.3f\t%.3f\t%.3f\t%.3f\n",name,v[name],int(m[1,name]/1000),int(m[2,name]/1000),packed[1]/1000,packed[2]/1000,shared[1]/1000,shared[2]/1000
  }
  for(i=1;i<=5;i++){
    name=names[i]
    if(m[1,name]<m[1,"reuse"] || (v[name]==20992 && m[1,name]<m[1,"adaptive"])) exit 9
  }
}' "$ref/times.tsv" "$out/times.tsv" > "$out/comparison.tsv"
cat "$out/comparison.tsv"
echo "PASS | adaptive locked | 20992/479232 logical visits | 18432 bitwise scores per pass | timing descriptive" | tee "$out/status.txt"
