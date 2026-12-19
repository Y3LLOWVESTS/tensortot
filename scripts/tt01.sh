#!/bin/bash
set -euo pipefail
export LC_ALL=C
umask 077
cd "$(dirname "$0")/.."
source scripts/tt01/common.sh
action="${1:-lab}"
model="${2:-tiny}"
reps="${REPS:-3}"
threads="${THREADS:-2}"
case "$reps" in 1|3|5) ;; *) fail "REPS must be 1, 3 or 5";; esac
case "$threads" in 1|2|3|4|5|6|7|8) ;; *) fail "Set THREADS to 1 through 8";; esac
case "$action" in
    ollama) source scripts/tt01/ollama.sh; exit 0 ;;
    build) exec bash scripts/tt01/build.sh ;;
    all)
        bash scripts/tt01.sh lab tiny
        bash scripts/tt01.sh engine tiny
        bash scripts/tt01.sh engine smol
        exit 0 ;;
    lab|engine|verify|bench) ;;
    *) fail "Usage: bash scripts/tt01.sh [lab|engine|ollama|bench|verify|build|all] [tiny|smol]" ;;
esac
if [[ "$action" == lab && "$model" != tiny ]]; then fail "Row reuse is limited to TinyStories."; fi
select_model "$model"
[[ "$action" != lab ]] || threads=1
mkdir -p runs build/tt01
out="$(mktemp -d "$PWD/runs/tt01-$action-$model.XXXXXX")"
printf 'Run folder  %s\n' "$out"
{
    printf 'action=%s\nmodel=%s\nsha256=%s\nthreads=%s\nreps=%s\ncontext=%s\n' "$action" "$model" "$digest" "$threads" "$reps" "$ctx"
    date -u '+utc=%Y-%m-%dT%H:%M:%SZ'
    uname -smr
    if command -v sw_vers >/dev/null; then sw_vers; fi
    if command -v sysctl >/dev/null; then sysctl machdep.cpu.brand_string hw.physicalcpu hw.logicalcpu hw.memsize 2>/dev/null || true; fi
    git rev-parse HEAD 2>/dev/null || true
    shasum -a 256 scripts/tt01.sh scripts/tt01/*.sh native/tt01/*.rs native/tt01/*.cpp src/gguf.rs src/blocks.rs
} > "$out/config.txt"
case "$action" in
    lab)
        rustc -V >> "$out/config.txt"
        flags=(--edition=2021 -C opt-level=3 -C target-cpu=native -C overflow-checks=yes)
        printf 'rustc %s\n' "${flags[*]}" >> "$out/config.txt"
        rustc "${flags[@]}" native/tt01/lab.rs -o "$out/lab"
        "$out/lab" "$gguf" "$out" "$reps"
        rm -f "$out/lab"
        (cd "$out" && shasum -a 256 *.ids > ids.sha256)
        ;;
    engine) source scripts/tt01/engine.sh ;;
    verify|bench) source scripts/tt01/native.sh ;;
esac
printf 'PASS\n' > "$out/complete"
