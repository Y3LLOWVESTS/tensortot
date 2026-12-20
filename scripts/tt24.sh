#!/bin/bash
set -euo pipefail
umask 077
export LC_ALL=C
cd "$(dirname "$0")/.."
mode="${1:-fast}"
session="${2:-horizon-v1}"
case "$session" in ''|.*|*[!a-zA-Z0-9_-]*) echo "Invalid session name" >&2; exit 2 ;; esac
out="runs/tt24/$session"
if [[ "$mode" == report ]]; then
    bash scripts/tt24-report.sh "$session"
    exit 0
fi
case "$mode" in
    fast) seconds="${3:-900}" ;;
    exhaustive) seconds="${3:-28800}" ;;
    smoke) seconds="${3:-120}" ;;
    validate) seconds=86400 ;;
    *) echo "Usage: bash scripts/tt24.sh fast|exhaustive|smoke|validate|report [session] [seconds]" >&2; exit 2 ;;
esac
[[ "$seconds" =~ ^[0-9]+$ && "$seconds" -gt 0 ]] || exit 2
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
mkdir -p "$out" build/tt24
if ! mkdir "$out/lock" 2>/dev/null; then
    echo "Session locked. Check $out/lock/pid and verify that process has exited before removing the lock." >&2
    exit 1
fi
printf '%s\n' "$$" > "$out/lock/pid"
trap 'rm -f "$out/lock/pid"; rmdir "$out/lock"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
if [[ ! -f runs/tt21/teacher ]]; then TINY_GGUF="$model" bash scripts/tt21-prepare.sh; fi
cache="$(cat runs/tt21/teacher)"
[[ "$cache" =~ ^runs/tt21/teacher\.[a-zA-Z0-9]+$ && ! -L "$cache" ]] || exit 1
(cd "$cache" && shasum -a 256 -qc "$OLDPWD/native/tt21/data.sha256")
flags=(--edition=2021 -C opt-level=3 -C target-cpu=native -C overflow-checks=yes)
{
    rustc -Vv
    echo "rustc ${flags[*]}"
    echo "model=$td"
    shasum -a 256 native/tt21/*.sha256 native/tt22/source.sha256 native/tt23/source.sha256 native/tt24/*.rs scripts/tt24*.sh
} > "$out/build.pending"
if [[ -f "$out/build.txt" ]]; then
    cmp -s "$out/build.txt" "$out/build.pending" || { echo "Source or compiler changed. Choose a new session name." >&2; exit 1; }
    rm "$out/build.pending"
else
    mv "$out/build.pending" "$out/build.txt"
fi
key="$(shasum -a 256 "$out/build.txt" | cut -d ' ' -f1)"
bin="build/tt24/lab-$key"
if [[ ! -x "$bin" ]]; then
    temp="$(mktemp "$out/lab.XXXXXX")"
    rustc "${flags[@]}" native/tt24/main.rs -o "$temp"
    mv "$temp" "$bin"
fi
echo "TT24 | $session | $mode | budget $seconds seconds"
"$bin" "$model" "$out" "$cache" "$mode" "$seconds" | tee -a "$out/summary.txt"
if [[ "$mode" != validate && "$mode" != smoke && -s "$out/winner" && ! -d "$out/validation" ]]; then
    "$bin" "$model" "$out" "$cache" validate 86400 | tee -a "$out/summary.txt"
fi
bash scripts/tt24.sh report "$session"
