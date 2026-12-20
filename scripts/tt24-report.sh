#!/bin/bash
set -euo pipefail
export LC_ALL=C
cd "$(dirname "$0")/.."
session="${1:-horizon-v1}"
case "$session" in ''|.*|*[!a-zA-Z0-9_-]*) exit 2 ;; esac
out="runs/tt24/$session"
[[ -d "$out/results" ]] || { echo "No results yet"; exit 0; }
tmp="$(mktemp)"
trap 'rm -f "$tmp"' EXIT
find "$out/results" -type f -name '*.tsv' -exec cat {} + > "$tmp"
awk -F '\t' '
NF==21 {
 n++; if($10==$11 && $15>=53) exact++;
 for(i=1;i<=3;i++){
   target=(i==1?53:i==2?88:600);
   if($15>=target){k[i]++; if($10==$11)pass[i]++; if($8>h[i] || ($8==h[i] && $15>x[i])){h[i]=$8;x[i]=$15;d[i]=$7;id[i]=$1;coverage[i]=$9;m[i]=$10;total[i]=$11}}
 }
 if($6==0 && $15>raw){raw=$15;rawid=$1;rate=$12;}
 if($10==$11 && $15>faith){faith=$15;faithid=$1;}
}
END{
 printf "Completed %d | stress-qualified 53x+ %d\n",n,exact
 printf "Fastest approximate: %s %.2fx (%.0f tok/s)\n",rawid,raw,rate
 printf "Fastest all-matching: %s %.2fx\n",faithid,faith
 for(i=1;i<=3;i++)printf "Target %dx | %d measured in range | %d exact | best draft agreement %d/%d | coverage %d/%d | replies %d/%d | %.2fx %s\n",(i==1?53:i==2?88:600),k[i],pass[i],h[i],d[i],coverage[i],d[i],m[i],total[i],x[i],id[i]
}' "$tmp"
printf '%s\n' 'Best draft ranking accuracy (no repair), top 10:'
awk -F '\t' '$6==0 {printf "%.8f\t%s\t%s/%s hits\t%s/%s covered\t%s/%s replies\t%.2fx\n",$8/$7,$1,$8,$7,$9,$7,$10,$11,$15}' "$tmp" | sort -nr | head -10 || true
if [[ -f "$out/winner" ]]; then printf 'Frozen stress winner: '; cat "$out/winner"; fi
if [[ -d "$out/validation" ]]; then cat "$out/header.tsv" "$out"/validation/*.tsv; fi
