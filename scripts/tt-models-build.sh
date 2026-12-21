#!/bin/bash
set -euo pipefail
export LC_ALL=C
cd "$(dirname "$0")/.."
out="${1:-research-models}"
mkdir -p "$out/profiles"
header=$'name\tengine\tconfig\tparent\tdecisions\thits\tcovered\treplies\tprompts\ttok_s\tdense_tok_s\tx_dense\tsource'
tmp="$(mktemp)"
trap 'rm -f "$tmp"' EXIT
awk -F '\t' 'BEGIN{OFS="\t"} $6==0&&$15>=600 {print "tt24-"$1,"tt24",$1,"-", $7,$8,$9,$10,$11,$12,$13,$15,FILENAME}' evidence/tt24/{fast,expanded}/results/*.tsv > "$tmp"
for s in evidence/tt25/high.tsv evidence/tt25/user-frontier/ledger.tsv; do
    tag=pilot
    [[ "$s" != */user-frontier/* ]] || tag=frontier
    awk -F '\t' -v s="$s" -v tag="$tag" 'BEGIN{OFS="\t"} NR>1&&$13==1&&$12>=600 {print "tt25-"tag"-"$1,"tt25",$1,$2,$4,$5,$6,$7,$8,$10,$11,$12,s}' "$s" >> "$tmp"
done
{
    printf '%s\n' "$header"
    sort "$tmp"
} > "$out/registry.tsv"
while IFS=$'\t' read -r name engine id source; do
    [[ "$name" != name ]] || continue
    row="$(awk -F '\t' -v n="$name" -v e="$engine" -v id="$id" -v s="$source" 'BEGIN{OFS="\t"} $2==e&&$3==id&&$13==s {$1=n;print}' "$tmp")"
    [[ -n "$row" && "$row" != *$'\n'* ]] || { echo "Missing or ambiguous profile $name" >&2; exit 1; }
    printf '%s\n%s\n' "$header" "$row" > "$out/profiles/$name.tsv"
done < research-models/highlights.tsv
printf 'Registry: %s high-range measurements | named profiles: %s\n' "$(($(wc -l < "$out/registry.tsv")-1))" "$(find "$out/profiles" -name '*.tsv' | wc -l | tr -d ' ')"
