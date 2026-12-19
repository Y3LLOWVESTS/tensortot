#!/bin/bash
set -euo pipefail
out="$1"; reps="$2"; shift 2
printf 'case\tIDs\tstock_tps\tngram_tps\tdecode_x\twall_x\tpaired_median_x\t10x_goal_tps\tdrafted\taccepted\n' > "$out/engine.tsv"
status=0
for title in "$@"; do
    if ! jq -sre --arg c "$title" --argjson r "$reps" '
        def fmt: (.*1000|round)/1000;
        def rate: (map(.n)|add)*1000/(map(.decode_ms)|add);
        def total($k): if all(.[]; .[$k]!=null) then map(.[$k])|add else "unknown" end;
        map(select(.case==$c)) as $set |
        ($set|map(select(.mode=="stock"))|sort_by(.rep)) as $a |
        ($set|map(select(.mode=="ngram"))|sort_by(.rep)) as $b |
        if (($a|map(.rep))!=[range(1;$r+1)] or ($b|map(.rep))!=[range(1;$r+1)]) then error("Incomplete pairs")
        elif any($set[]; .ids!=$a[0].ids or .stop!=$a[0].stop or .prefix!=$a[0].prefix) then
            (first($set[]|select(.ids!=$a[0].ids or .stop!=$a[0].stop or .prefix!=$a[0].prefix))) as $bad |
            ([range(0;([$bad.n,$a[0].n]|max))|select($bad.ids[.]!=$a[0].ids[.])][0] // "stop/prefix") as $diff |
            error("\($c) \($bad.mode) rep \($bad.rep) differs at zero-based index \($diff)")
        else [$c,$a[0].n,($a|rate|fmt),($b|rate|fmt),(($b|rate)/($a|rate)|fmt),
             (($a|map(.wall_ms)|add)/($b|map(.wall_ms)|add)|fmt),
             ([range(0;$r)|$a[.].decode_ms/$b[.].decode_ms]|sort|.[($r/2|floor)]|fmt),
             ($a|rate*10|fmt),($b|total("draft")),($b|total("accepted"))]|@tsv end' "$out/samples.jsonl" >> "$out/engine.tsv"; then
        printf '%s\tMISMATCH_OR_INCOMPLETE\n' "$title" >> "$out/engine.tsv"
        status=1
    fi
done
cat "$out/engine.tsv"
exit "$status"
