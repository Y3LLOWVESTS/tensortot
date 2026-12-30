#!/bin/bash
set -euo pipefail
umask 077
export LC_ALL=C GGML_CPU_TILED_MM=0 GGML_CPU_TILED_MM_FORCE=0
cd "$(dirname "$0")/.."
base="$PWD/runs/gfa20-24"
action=${1:-run}
die(){ echo "$*" >&2;exit 1; }
[[ $# -le 1 ]] || die "Use flagship, pair, run, resume, next or review"
case "$action" in
    run|flagship|pair) ;;
    review|resume|next)
        [[ -s "$base/latest" ]] || die "No batch found"
        run=$(cat "$base/latest")
        [[ "$run" == "$base"/batch.?????? && -s "$run/plan.tsv" ]] || die "Invalid batch"
        if [[ "$action" == review || -f "$run/finished" ]];then
            echo "$run"
            cat "$run/summary.txt"
            if [[ ! -f "$run/finished" ]];then echo "Incomplete";fi
            exit 0
        fi
        ;;
    *) die "Use flagship, pair, run, resume, next or review";;
esac
[[ "$(uname -s)" == Darwin && "$(uname -m)" == x86_64 && "$PWD" != *" "* ]] || die "Requires Intel macOS and repo path without spaces"
name=Qwen3-32B-Q4_K_M.gguf
model=${QWEN_GGUF:-"$PWD/models/$name"}
if [[ -z "${QWEN_GGUF:-}" && ! -f "$model" ]];then model="$HOME/Downloads/$name";fi
[[ -f "$model" && "$(stat -L -f %z "$model")" == 19762149024 ]] || die "Set QWEN_GGUF to $name"
identity(){ stat -L -f '%d:%i:%m:%c:%z' "$model"; }
now=$(identity)
space(){ [[ $(df -Pk . | awk 'END{print $4}') -gt 4194304 ]] || die "Need over 4 GiB free"; }
space
ulimit -c 0
mkdir -p "$base" runs/gfa15-19
lock="$PWD/runs/gfa15-19/lock"
mkdir "$lock" 2>/dev/null || die "Another GFA batch may be active. Check $lock"
trap 'rmdir "$lock" 2>/dev/null || true' EXIT
trap 'exit 130' INT TERM HUP
if [[ "$action" == run || "$action" == flagship || "$action" == pair ]];then
    run=$(mktemp -d "$base/batch.XXXXXX")
    if [[ "$action" == run ]];then
        cp native/gfa20/plan.tsv "$run/plan.tsv"
    else
        awk -v mode="$action" '$2=="ref128" || $2=="cache126" || (mode=="pair" && $2=="cache384")' native/gfa20/plan.tsv >"$run/plan.tsv"
        echo "$action" >"$run/focused"
    fi
    cp native/gfa20/prior.txt "$run/prior.txt"
    printf '%s\n' "$now" >"$run/identity"
    printf '%s\n' "$model" >"$run/model.path"
    mkdir "$run/bin"
    echo "Building private CPU adapter | $run"
    if ! /bin/bash scripts/gfa20-24-build.sh "$run/bin" >"$run/build.log" 2>&1;then
        tail -12 "$run/build.log" >&2
        die "Build stopped | $run/build.log"
    fi
    echo "GFA20-24 | Qwen3-32B Q4_K_M | greedy CPU4 | local comparisons | no checksums" >"$run/summary.txt"
    printf '%s\n' "$run" >"$base/latest"
else
    old=$(cat "$run/identity")
    [[ "$model" == "$(cat "$run/model.path")" && "${old#*:}" == "${now#*:}" ]] || die "Model path, inode, timestamps or size changed. Start a new run."
    if [[ "$old" != "$now" ]];then echo "Device number changed. Other metadata matches.";fi
fi
d="$run/bin"
engine=$(cat "$d/engine")
[[ -x "$d/trial" && -x "$d/basis" && -f "$engine/bin/libggml.dylib" ]] || die "Missing runtime"
echo "GFA20–24 | $run"
export GFA_PRIOR="$run/prior.txt"
trial(){ DYLD_LIBRARY_PATH="$d:$engine/bin" "$d/trial" "$@"; }
summary(){
    {
        echo "GFA20-24 | Qwen3-32B Q4_K_M | greedy CPU4 | decode and incl prefill | local references"
        while read -r s key rest;do
            if [[ -f "$run/$key/complete" ]];then
                printf 'GFA%s %s | %s\n' "$s" "$key" "$(cat "$run/$key/line.txt")"
            elif [[ -s "$run/$key/failed" ]];then
                printf 'GFA%s %s | stopped | %s\n' "$s" "$key" "$(cat "$run/$key/failed")"
            fi
        done <"$run/plan.tsv"
    } >"$run/summary.tmp"
    mv "$run/summary.tmp" "$run/summary.txt"
}
skip_arm(){
    echo "SKIP $*" >"$out/line.txt"
    touch "$out/skipped" "$out/complete"
    cat "$out/line.txt"
    summary
}
stop_arm(){
    tail -5 "$out/run.log" >&2
    tail -1 "$out/run.log" >"$out/failed"
    summary
    die "Stopped | $out/run.log | resume retries, next skips a guarded arm"
}
winner(){
    local k
    for k in base256 cache48 cache126 cache384;do
        if [[ -f "$run/$k/exact" ]];then
            awk -v k="$k" '{print $3,k}' "$run/$k/result.tsv"
        fi
    done | sort -n | awk 'NR==1{print $2}'
}
sample="$run/ref128/sample.dat"
while read -r stage key fixture limit cap slots predictor save reference capture;do
    out="$run/$key"
    if [[ -f "$out/complete" ]];then continue;fi
    mkdir -p "$out"
    printf 'GFA%s %s | ' "$stage" "$key"
    if [[ "$action" == next ]];then
        [[ ! -f "$run/focused" ]] || die "Use resume after a memory stop in a focused benchmark"
        [[ "$key" != ref128 && -s "$out/failed" ]] && grep -Eq 'system swap-out limit|low memory headroom' "$out/failed" || die "next only skips an interrupted memory guard after ref128"
        skip_arm "memory guard"
        action=resume
        continue
    fi
    if [[ "$reference" != - && -f "$run/$reference/skipped" ]];then
        skip_arm "control skipped"
        continue
    fi
    if [[ "$key" == long512 && -f "$run/long384/skipped" ]];then
        skip_arm "smaller window guarded"
        continue
    fi
    if [[ -f "$out/run.log" ]];then
        attempt=$(mktemp -d "$out/prior.XXXXXX")
        mv "$out/run.log" "$attempt/"
        for f in failed rounds.tsv scores.tsv compare.tsv result.tsv line.txt;do
            if [[ -f "$out/$f" ]];then mv "$out/$f" "$attempt/";fi
        done
    fi
    space
    [[ "$(identity)" == "$now" ]] || die "Model changed"
    case "$fixture" in
        screen)
            trial screen "$sample" "$out" >"$out/line.txt" 2>"$out/run.log" || stop_arm
            ;;
        offline)
            "$d/basis" "$sample" >"$out/line.txt" 2>"$out/run.log" || stop_arm
            ;;
        *)
            kernel=0
            if [[ "$key" == promoted ]];then
                kernel=$(cat "$run/kernels/choice")
                if [[ "$kernel" == 0 ]];then skip_arm "no qualifying kernel";continue;fi
                best=$(winner)
                if [[ -z "$best" ]];then skip_arm "no exact 256-wide control";continue;fi
                read -r cap slots < <(awk -v k="$best" '$2==k{print $5,$6}' "$run/plan.tsv")
                printf '%s\n' "$best" >"$out/matched"
            fi
            left=-
            if [[ "$reference" != - ]];then left="$run/$reference";fi
            rounds=12
            if ! trial "$model" "$fixture" "$limit" "$cap" "$cap" 23 "$predictor" "$rounds" "$out" "$save" "$left" - "$slots" "$kernel" "$capture" >"$out/run.log" 2>&1;then
                stop_arm
            fi
            [[ "$(identity)" == "$now" ]] || die "Model changed during trial"
            [[ -s "$out/line.txt" && -s "$out/result.tsv" ]] || die "Missing result"
            if [[ "$key" == ref128 && ! -s "$sample" ]];then die "Missing activation samples";fi
            if [[ "$reference" != - ]] && awk 'NR==2 && $2=="EXACT"{ok=1} END{exit !ok}' "$out/compare.tsv";then
                touch "$out/exact"
                if [[ "$key" == promoted ]];then
                    ratio=$(awk 'NR==1{t=$3;next}{printf "%.3f",t/$3}' "$run/$best/result.tsv" "$out/result.tsv")
                    printf '%s vs_%s=%sx\n' "$(cat "$out/line.txt")" "$best" "$ratio" >"$out/combined"
                    mv "$out/combined" "$out/line.txt"
                fi
            fi
            ;;
    esac
    [[ -s "$out/line.txt" ]] || die "Empty output"
    if [[ -f "$run/focused" ]];then
        awk -v name="$key" 'NR==1{ref=(name=="ref128"); ok=($1=="limit" && $2==256 && $6==(ref?2:1) && $7==(ref?254:255) && $8==$7 && $12==(ref?128:256))} END{exit !(NR==1 && ok)}' "$out/result.tsv" || die "Unexpected trajectory | $out"
        if [[ "$key" != ref128 ]];then
            [[ -f "$out/exact" ]] || die "Logit or token mismatch | $out/compare.tsv"
            slots_expected=$slots
            awk -v n="$slots_expected" '$17==n && $18==n {ok=1} END{exit !ok}' "$out/result.tsv" || die "Cache reduced under memory pressure | $out/result.tsv"
        fi
        for file in scores.tsv prompt.ids;do
            cmp -s "$out/$file" "evidence/gfa20/$key/$file" || die "Archived token sequence differs | $out/$file"
        done
    fi
    touch "$out/complete"
    cat "$out/line.txt"
    summary
done <"$run/plan.tsv"
summary
touch "$run/finished"
echo "Batch finished. Paste the output of bash scripts/gfa20-24.sh review"
