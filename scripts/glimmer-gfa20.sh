#!/bin/bash
set -euo pipefail
umask 077
ulimit -c 0
export LC_ALL=C GGML_CPU_TILED_MM=0 GGML_CPU_TILED_MM_FORCE=0
cd "$(dirname "$0")/.."
root=$PWD
base="$root/runs/glimmer-gfa20"
die(){ echo "$*" >&2; exit 1; }
archive=evidence/glimmer-gfa20
check_record(){
    local dir=$1
    cmp -s "$archive/prompt.ids" "$dir/prompt.ids" || die "Prompt IDs differ"
    cmp -s "$archive/scores.tsv" "$dir/scores.tsv" || die "Generated IDs differ"
    awk 'NF!=1 || $1<0 || $1>=202048 {bad=1} END{exit (bad || NR!=21)}' "$dir/prompt.ids"
    awk 'NF!=2 || $1!=NR || $2<0 || $2>=202048 {bad=1} END{exit (bad || NR!=256)}' "$dir/scores.tsv"
    awk 'NR==FNR {
        if(FNR==1)next
        if($1!=++passes || $2!=128 || $3!=128 || $4!=127 || $5<=0 || $7!=14911064064 || $10!=$7 || $11!=0 || $12!=0)bad=1
        elapsed+=$5
        next
    }
    {
        rows++
        if($1!="limit" || $2!=256 || $3!=elapsed || $4<=0 || $6!=2 || $7!=254 || $8!=254 || $12!=128 || $17!=0 || $18!=0)bad=1
        pre=$4
    }
    END{
        if(bad || passes!=2 || rows!=1)exit 1
        printf "Glimmer GFA20 | 256 tokens | %.4f t/s | %.3f incl prefill | 254/254 accepted | archived IDs match\n",256e6/elapsed,256e6/(elapsed+pre)
    }' "$dir/rounds.tsv" "$dir/result.tsv" || die "Unexpected trajectory or timing record"
}
case "${1:-run}" in
    archive) check_record "$archive"; exit 0;;
    review)
        run=$(cat "$base/latest")
        [[ -f "$run/ref128/complete" ]] || die "No completed local reference"
        check_record "$run/ref128"
        exit 0;;
    run|flagship) ;;
    *) die "Use run, flagship, archive or review";;
esac
[[ "$(uname -m)" == x86_64 && "$(uname -s)" == Darwin && "$root" != *" "* ]] || die "Intel macOS and a path without spaces required"
name=Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
model=${GLIMMER_GGUF:-"$HOME/Downloads/$name"}
if [[ -z "${GLIMMER_GGUF:-}" && ! -f "$model" ]];then model="$root/models/$name";fi
[[ -f "$model" && "$(stat -L -f %z "$model")" == 15686273440 ]] || die "Wait for the 15,686,273,440-byte Glimmer download to finish"
identity(){ stat -L -f '%d:%i:%m:%c:%z' "$model"; }
now=$(identity)
space(){ [[ "$(df -Pk . | awk 'END{print $4}')" -gt 4194304 ]] || die "Need more than 4 GiB free"; }
space
mkdir -p "$base" runs/gfa15-19
lock="$root/runs/gfa15-19/lock"
mkdir "$lock" 2>/dev/null || die "Another GFA batch may be running"
trap 'rmdir "$lock" 2>/dev/null || true' EXIT
trap 'exit 130' INT TERM HUP
run=$(mktemp -d "$base/batch.XXXXXX")
out="$run/ref128"
mkdir "$run/bin" "$run/adapter" "$out"
echo "Glimmer 1.5 | GFA20 ref128 | $run"
for sub in gfa12 gfa13 gfa_next;do ln -s "$root/native/$sub" "$run/$sub";done
cp native/gfa20/* "$run/adapter/"
cp native/glimmer-gfa20/{engine.hpp,hook.inc} "$run/adapter/"
if ! /bin/bash scripts/gfa20-24-build.sh "$run/bin" "$run/adapter" >"$run/build.log" 2>&1;then
    tail -12 "$run/build.log" >&2
    die "Build stopped | $run/build.log"
fi
engine=$(cat "$run/bin/engine")
space
[[ "$(identity)" == "$now" ]] || die "Model metadata changed"
if ! DYLD_LIBRARY_PATH="$run/bin:$engine/bin" "$run/bin/trial" "$model" repeat 256 128 128 23 1 4 "$out" 1 - - 0 0 0 >"$out/run.log" 2>&1;then
    tail -6 "$out/run.log" >&2
    die "Stopped | $out/run.log"
fi
[[ "$(identity)" == "$now" ]] || die "Model changed during trial"
[[ "$(stat -f %z "$out/ref.f32")" == 206897152 ]] || die "Incomplete logit capture"
check_record "$out" | tee "$run/summary.txt"
touch "$out/complete"
echo "$run" >"$base/latest"
