#!/bin/bash
set -euo pipefail
export LC_ALL=C
cd "$(dirname "$0")/.."
shasum -a 256 -qc native/tt26/source.sha256
for mode in stress full; do
    d="evidence/tt26/$mode"
    (cd "$d" && shasum -a 256 -qc results.sha256)
    shasum -a 256 native/tt21/*.sha256 native/tt{22,23,24,25,26}/source.sha256 | diff -u - <(grep '  native/' "$d/build.txt")
    awk -F '\t' -v mode="$mode" '
    function check(ok) {if (!ok) {bad=1; print "TT26 mismatch", FILENAME,FNR > "/dev/stderr"; exit 1}}
    BEGIN {
        reps=(mode=="stress"?2:1)
        cases=(mode=="stress"?15:160)
        total=(mode=="stress"?1264:12352)
        n=split("Dense TeamDense TT24 TT25 Gate24 Gate25 Mix24 Mix25 Simd Proof24 Proof25 Pair24 Pair25",names," ")
        for(i=1;i<=n;i++) times[names[i]]=(i<=2?1:reps)
    }
    FNR==1 {next}
    NR==FNR {
        check(NF==10 && ($2=="TT24" || $2=="TT25") && !seen[$1,$2]++)
        check($4+$6-$7==$5 && $4<=$8 && $5<=$8 && $8<=$10 && $9<=$10 && $10<=$3)
        decisions[$1,$2]=$3
        misses[$1,substr($2,3)]=$3-$4
        audits++
        next
    }
    {
        check(NF==16 && $2 in times && ($3==0 || ($3==1 && times[$2]==2)) && !row[$1,$2,$3]++)
        check($4>0 && $5>0 && $16~/^\[[0-9]+(, [0-9]+)*\]$/ && split($16,a,", ")==$4)
        if ($2=="Dense") {
            gold[$1]=$16
            check($4==decisions[$1,"TT24"] && $4==decisions[$1,"TT25"])
            starts++; tokens+=$4
        }
        check($1 in gold && $6==($16==gold[$1]))
        g=split(gold[$1],b,", ")
        sub(/^\[/,"",a[1]); sub(/\]$/,"",a[$4])
        sub(/^\[/,"",b[1]); sub(/\]$/,"",b[g])
        for(j=1;j<=g && j<=$4 && a[j]==b[j];j++) {}
        check($7==($6?0:j))
        if ($2~/^(TeamDense|Simd|Proof|Pair)/) check($6==1)
        if ($2~/^Proof/) check($12==misses[$1,substr($2,6)] && $13==$4)
        if ($2~/^Pair/) check($13+$15==$4 && $15<=$14 && $14<=$13 && $14-$15<=$12)
        count[$2]++
    }
    END {
        if(bad) exit 1
        check(starts==cases && tokens==total && audits==2*starts)
        for(i=1;i<=n;i++) check(count[names[i]]==times[names[i]]*starts)
        print "TT26", mode, starts,"starts |",tokens,"decisions | saved IDs and correction counts verified"
    }' "$d/audit.tsv" "$d/replies.tsv"
done
