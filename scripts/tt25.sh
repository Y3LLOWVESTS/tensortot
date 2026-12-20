#!/bin/bash
set -euo pipefail
umask 077
export LC_ALL=C
cd "$(dirname "$0")/.."
mode="${1:-search}"
session="${2:-frontier-v1}"
seconds="${3:-1800}"
floor="${4:-600}"
cap="${5:-0}"
seed="${6:-horizon-v1}"
for a in "$session" "$seed"; do
    case "$a" in ''|.*|*[!a-zA-Z0-9_-]*) echo "Invalid session name" >&2; exit 2 ;; esac
done
out="runs/tt25/$session"
if [[ "$mode" == report ]]; then
    [[ -s "$out/high.tsv" ]] || { echo "No completed TT25 trials"; exit 0; }
    echo "TT25 high-range frontier | floor $(cat "$out/floor")x"
    awk -F '\t' 'NR>1 {n++;if($13==1)h++;if($13==1 && $7==$8)w++}END{printf "Trials %d | retained %d | rejected %d | exact high-range %d\n",n,h,n-h,w}' "$out/ledger.tsv"
    printf '%s\n' 'Best retained candidates by next-token ranking:'
    awk -F '\t' 'NR>1 {printf "%08d\t%08d\t%s | %.1fx | %s/%s hits | %s/%s covered | %s/%s replies\n",$5,$6,$1,$12,$5,$4,$6,$4,$7,$8}' "$out/high.tsv" | sort -r | sed -n '1,10p' | cut -f3-
    if [[ -s "$out/validation.tsv" ]]; then cat "$out/validation.tsv"; fi
    exit 0
fi
case "$mode" in search|validate) ;; *) echo "Usage: bash scripts/tt25.sh search|validate|report [session] [seconds] [floor] [trial cap,0=unlimited] [TT24 session]" >&2; exit 2 ;; esac
[[ "$seconds" =~ ^[0-9]+$ && "$seconds" -gt 0 && "$cap" =~ ^[0-9]+$ ]] || exit 2
case "$floor" in 53|88|600) ;; *) echo "Use floor 53, 88 or 600" >&2; exit 2 ;; esac
[[ "$(uname -sm)" == "Darwin x86_64" ]] || { echo "Use the pinned Intel Mac adapter" >&2; exit 1; }
cfg="$(rustc -C target-cpu=native --print cfg)"
[[ "$cfg" == *'target_feature="avx2"'* && "$cfg" == *'target_feature="fma"'* ]] || { echo "AVX2 and FMA required" >&2; exit 1; }
model="${TINY_GGUF:-models/stories15M-q4_0.gguf}"
if [[ ! -f "$model" && -z "${TINY_GGUF:-}" ]]; then model="$HOME/Downloads/stories15M-q4_0.gguf"; fi
td=6151b1929d7f5aa3385d9ddef3393e55587c0a55de661562322bc51dfda93a04
[[ -f "$model" && "$(shasum -a 256 < "$model" | cut -d ' ' -f1)" == "$td" ]] || { echo 'Set TINY_GGUF to the pinned stories15M-q4_0.gguf.' >&2; exit 1; }
shasum -a 256 -qc native/tt21/base.sha256
shasum -a 256 -qc native/tt22/source.sha256
shasum -a 256 -qc native/tt23/source.sha256
shasum -a 256 -qc native/tt24/source.sha256
mkdir -p "$out" build/tt25
if ! mkdir "$out/lock" 2>/dev/null; then
    echo "Session locked. Check $out/lock/pid; only remove lock after process exits." >&2
    exit 1
fi
printf '%s\n' "$$" > "$out/lock/pid"
trap 'rm -f "$out/lock/pid"; rmdir "$out/lock"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
if [[ -f "$out/floor" ]]; then
    [[ "$(cat "$out/floor")" == "$floor" ]] || { echo "Floor locked; use a new session." >&2; exit 1; }
else
    printf '%s\n' "$floor" > "$out/floor"
fi
if [[ ! -f runs/tt21/teacher ]]; then TINY_GGUF="$model" bash scripts/tt21-prepare.sh; fi
cache="$(cat runs/tt21/teacher)"
[[ "$cache" =~ ^runs/tt21/teacher\.[a-zA-Z0-9]+$ && ! -L "$cache" ]] || exit 1
(cd "$cache" && shasum -a 256 -qc "$OLDPWD/native/tt21/data.sha256")
flags=(--edition=2021 -C opt-level=3 -C target-cpu=native -C overflow-checks=yes)
{
    rustc -Vv
    echo "rustc ${flags[*]}"
    echo "model=$td"
    shasum -a 256 native/tt21/*.sha256 native/tt22/source.sha256 native/tt23/source.sha256 native/tt24/source.sha256 native/tt25/*.rs scripts/tt25.sh
} > "$out/build.pending"
if [[ -f "$out/build.txt" ]]; then
    cmp -s "$out/build.txt" "$out/build.pending" || { echo "Source or compiler changed. Choose a new session." >&2; exit 1; }
    rm "$out/build.pending"
else
    mv "$out/build.pending" "$out/build.txt"
fi
key="$(shasum -a 256 "$out/build.txt" | cut -d ' ' -f1)"
bin="build/tt25/lab-$key"
if [[ ! -x "$bin" ]]; then
    temp="$(mktemp "$out/lab.XXXXXX")"
    rustc "${flags[@]}" native/tt25/main.rs -o "$temp"
    mv "$temp" "$bin"
fi
if [[ "$mode" == search && -s "$out/winner" ]]; then
    echo "Frozen stress winner already exists; use validate or a new session."
else
    "$bin" "$model" "$out" "$cache" "$mode" "$seconds" "$floor" "$cap" "runs/tt24/$seed/results" | tee -a "$out/summary.txt"
fi
if [[ "$mode" == search && -s "$out/winner" && ! -s "$out/validation.tsv" ]]; then
    "$bin" "$model" "$out" "$cache" validate 86400 "$floor" 0 "runs/tt24/$seed/results" | tee -a "$out/summary.txt"
fi
bash scripts/tt25.sh report "$session"
