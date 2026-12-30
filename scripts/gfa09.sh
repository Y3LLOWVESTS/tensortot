#!/bin/bash
set -euo pipefail
umask 077
export LC_ALL=C
kit="$(cd "$(dirname "$0")/.." && pwd)"
root="${GFA09_ROOT:-$kit}"
cd "$root"
mode="${1:-run}"
[[ "$mode" == run || "$mode" == check ]] || { echo "Use check or run" >&2; exit 2; }
[[ "$(uname -m)" == x86_64 ]] || { echo "GFA09 requires Intel macOS" >&2; exit 1; }
build="$PWD/build/gfa08/ollama-f15458bf676886a48e2d8792f8cf6735fae19794"
src="$build/_deps/llama_cpp-src"
objdir="$build/_deps/llama_cpp-build/ggml/src"
bin="$build/bin"
native="$kit/native/gfa09"
out="${GFA09_BUILD:-$PWD/build/gfa09}"
mkdir -p "$out"
out="$(cd "$out" && pwd)"
[[ -f "$src/ggml/src/ggml-cpu/ggml-cpu.c" && -f "$objdir/CMakeFiles/ggml-cpu.dir/link.txt" && -f "$bin/libllama.dylib" ]] || { echo "Complete GFA08 first; existing build required." >&2; exit 1; }
flags="$objdir/CMakeFiles/ggml-cpu.dir/flags.make"
ccsrc="$src/ggml/src/ggml-cpu/ggml-cpu.c"
qsrc="$src/ggml/src/ggml-cpu/arch/x86/quants.c"
[[ "$(grep -c '^void ggml_compute_forward_mul_mat(' "$ccsrc")" == 1 && "$(grep -c 'If tiled is supported, it will execute the full op here' "$ccsrc")" == 1 ]] || { echo "Unexpected GFA08 CPU source" >&2; exit 1; }
fingerprint="$(shasum -a 256 "$ccsrc" "$qsrc" "$flags" "$native"/* "$0" "$objdir/CMakeFiles/ggml-cpu.dir/link.txt" "$bin/libggml-cpu.dylib" "$bin/libllama.dylib" | shasum -a 256 | awk '{print $1}')"
if [[ ! -x "$out/gfa09" || ! -f "$out/libggml-cpu.1.dylib" || "$(cat "$out/fingerprint" 2>/dev/null || true)" != "$fingerprint" ]]; then
    echo "GFA09 | compiling two CPU translation units; reusing GFA08 libraries"
    (
        set -e
        awk -v hook="$native/hook.inc" '
            /^void ggml_compute_forward_mul_mat\(/ { while ((getline line < hook) > 0) print line; close(hook) }
            /If tiled is supported, it will execute the full op here/ {
                print "    if (gfa09_mul_mat(params, dst)) {"
                print "        ggml_compute_forward_mul_mat_scale(params, dst);"
                print "        return;"
                print "    }"
            }
            {print}
        ' "$ccsrc" > "$out/cpu.c"
        cat "$qsrc" "$native/shared8.inc" > "$out/quants.c"
        read -r -a defs <<< "$(sed -n 's/^C_DEFINES = //p' "$flags")"
        read -r -a incs <<< "$(sed -n 's/^C_INCLUDES = //p' "$flags")"
        read -r -a cflags <<< "$(sed -n 's/^C_FLAGS = //p' "$flags")"
        /usr/bin/cc "${defs[@]}" "${incs[@]}" "${cflags[@]}" -c "$out/cpu.c" -o "$out/cpu.o"
        /usr/bin/cc "${defs[@]}" "${incs[@]}" "${cflags[@]}" -I"$src/ggml/src/ggml-cpu/arch/x86" -c "$out/quants.c" -o "$out/quants.o"
        objs=()
        while IFS= read -r f; do
            f="${f#\"}"; f="${f%\"}"
            case "$f" in
                */ggml-cpu/ggml-cpu.c.o) objs+=("$out/cpu.o");;
                */ggml-cpu/arch/x86/quants.c.o) objs+=("$out/quants.o");;
                *) objs+=("$objdir/$f");;
            esac
        done < <(grep -o '"CMakeFiles/ggml-cpu.dir/[^"]*\.o"' "$objdir/CMakeFiles/ggml-cpu.dir/link.txt")
        [[ "${#objs[@]}" -ge 10 ]] || exit 1
        /usr/bin/c++ -dynamiclib -O3 -Wl,-headerpad_max_install_names -compatibility_version 1.0.0 -current_version 1.3.0 -install_name @rpath/libggml-cpu.1.dylib -o "$out/libggml-cpu.1.dylib" "${objs[@]}" "$bin/libggml-base.dylib" -framework Accelerate -Wl,-rpath,"$bin"
        /usr/bin/c++ -O3 -std=c++17 -I"$src/include" -I"$src/ggml/include" "$native/bench.cpp" "$out/libggml-cpu.1.dylib" "$bin/libllama.dylib" "$bin/libggml.dylib" "$bin/libggml-base.dylib" -Wl,-rpath,"$out" -Wl,-rpath,"$bin" -o "$out/gfa09"
        printf '%s\n' "$fingerprint" > "$out/fingerprint"
    ) > "$out/build.log" 2>&1 || { tail -25 "$out/build.log" >&2; exit 1; }
fi
if [[ "$mode" == check ]]; then
    echo "PASS | isolated Native Shared8 backend and generation benchmark built | runtime not tested"
    exit 0
fi
model="${GFA_MODEL:-$PWD/models/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf}"
if [[ -z "${GFA_MODEL:-}" && ! -f "$model" ]]; then model="$HOME/Downloads/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"; fi
[[ -f "$model" && "$(stat -f %z "$model")" == 15686273440 ]] || { echo "Missing pinned Glimmer checkpoint" >&2; exit 1; }
steps="${GFA09_STEPS:-2}"
order="${GFA09_ORDER:-stock-first}"
baseline="${GFA09_BASELINE:-both}"
[[ "$steps" =~ ^[2-4]$ && ( "$order" == stock-first || "$order" == shared-first ) && ( "$baseline" == stock || "$baseline" == packed || "$baseline" == both ) ]] || exit 2
disk_kb() { df -Pk "$HOME" | awk 'END {print $4}'; }
swap_mb() { sysctl -n vm.swapusage | awk '{for(i=1;i<=NF;i++) if($i=="used"){v=$(i+2);if(v~/G$/){sub(/G$/,"",v);v*=1024}else{sub(/M$/,"",v)};print int(v)}}'; }
[[ "$(disk_kb)" -ge 6291456 && "$(swap_mb)" -lt 4096 ]] || { echo "Insufficient disk or swap headroom (need >=6 GiB disk and <4 GiB used swap)." >&2; exit 1; }
mkdir -p runs/gfa09
run="$(mktemp -d "$PWD/runs/gfa09/run.XXXXXX")"
echo "GFA09 | $run"
printf "Checkpoint size PASS | full SHA-256 SKIP (manual verify only)\n" | tee "$run/model-check.txt"
printf 'model=%s\nsteps=%s\norder=%s\nengine=%s\nbaseline=%s\n' "$model" "$steps" "$order" "$build" "$baseline" > "$run/provenance.txt"
shasum -a 256 "$native"/* "$0" "$out/gfa09" "$out/libggml-cpu.1.dylib" "$bin/libllama.dylib" >> "$run/provenance.txt"
pid= guard=
cleanup() {
    [[ -z "$guard" ]] || kill "$guard" 2>/dev/null || true
    [[ -z "$pid" ]] || kill -TERM "$pid" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
DYLD_LIBRARY_PATH="$out:$bin" "$out/gfa09" "$model" "$steps" "$order" "$baseline" > >(tee "$run/report.txt") 2> "$run/engine.log" &
pid=$!
(
    while kill -0 "$pid" 2>/dev/null; do
        sleep 10
        if [[ "$(disk_kb)" -lt 4194304 || "$(swap_mb)" -ge 4096 ]]; then
            echo "GFA09 stopped by disk/swap guard" | tee "$run/guard.txt" >&2
            kill -TERM "$pid" 2>/dev/null || true
            exit
        fi
    done
) &
guard=$!
if wait "$pid"; then
    pid=
else
    rc=$?
    pid=
    tail -12 "$run/engine.log" >&2
    exit "$rc"
fi
kill "$guard" 2>/dev/null || true
guard=
echo "$run"
