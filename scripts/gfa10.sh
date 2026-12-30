#!/bin/bash
set -euo pipefail
umask 077
export LC_ALL=C
kit="$(cd "$(dirname "$0")/.." && pwd)"
root="${GFA10_ROOT:-$kit}"
cd "$root"
mode="${1:-run}"
[[ "$mode" == run || "$mode" == check || "$mode" == projection || "$mode" == native || "$mode" == smoke ]] || { echo "Use check, projection, native, run or smoke" >&2; exit 2; }
[[ "$(uname -m)" == x86_64 ]] || { echo "GFA10 requires Intel macOS" >&2; exit 1; }
build="$PWD/build/gfa08/ollama-f15458bf676886a48e2d8792f8cf6735fae19794"
src="$build/_deps/llama_cpp-src"
objdir="$build/_deps/llama_cpp-build/ggml/src"
bin="$build/bin"
native="$kit/native/gfa10"
out="${GFA10_BUILD:-$PWD/build/gfa10}"
mkdir -p "$out"
out="$(cd "$out" && pwd)"
[[ -f "$src/ggml/src/ggml-cpu/ggml-cpu.c" && -f "$objdir/CMakeFiles/ggml-cpu.dir/link.txt" && -f "$bin/libllama.dylib" ]] || { echo "Complete GFA08 first; existing build required." >&2; exit 1; }
flags="$objdir/CMakeFiles/ggml-cpu.dir/flags.make"
ccsrc="$src/ggml/src/ggml-cpu/ggml-cpu.c"
qsrc="$src/ggml/src/ggml-cpu/arch/x86/quants.c"
[[ "$(grep -c '^void ggml_compute_forward_mul_mat(' "$ccsrc")" == 1 && "$(grep -c 'If tiled is supported, it will execute the full op here' "$ccsrc")" == 1 ]] || { echo "Unexpected GFA08 CPU source" >&2; exit 1; }
fingerprint="$(shasum -a 256 "$ccsrc" "$qsrc" "$flags" "$native"/* "$kit/scripts/gfa10.sh" "$objdir/CMakeFiles/ggml-cpu.dir/link.txt" "$bin/libggml-cpu.dylib" "$bin/libllama.dylib" | shasum -a 256 | awk '{print $1}')"
if [[ ! -x "$out/gfa10" || ! -f "$out/libggml-cpu.1.dylib" || "$(cat "$out/fingerprint" 2>/dev/null || true)" != "$fingerprint" ]]; then
    echo "GFA10 | compiling two CPU translation units; reusing GFA08 libraries"
    (
        set -e
        awk -v hook="$native/hook.inc" '
            /^void ggml_compute_forward_mul_mat\(/ { while ((getline line < hook) > 0) print line; close(hook) }
            /If tiled is supported, it will execute the full op here/ {
                print "    if (gfa10_mul_mat(params, dst)) {"
                print "        ggml_compute_forward_mul_mat_scale(params, dst);"
                print "        return;"
                print "    }"
            }
            {print}
        ' "$ccsrc" > "$out/cpu.c"
        cat "$qsrc" "$native/fold.inc" > "$out/quants.c"
        read -r -a defs <<< "$(sed -n 's/^C_DEFINES = //p' "$flags")"
        read -r -a incs <<< "$(sed -n 's/^C_INCLUDES = //p' "$flags")"
        read -r -a cflags <<< "$(sed -n 's/^C_FLAGS = //p' "$flags")"
        /usr/bin/cc "${defs[@]}" "${incs[@]}" "${cflags[@]}" -I"$native" -c "$out/cpu.c" -o "$out/cpu.o"
        /usr/bin/cc "${defs[@]}" "${incs[@]}" "${cflags[@]}" -I"$src/ggml/src/ggml-cpu/arch/x86" -I"$native" -c "$out/quants.c" -o "$out/quants.o"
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
        /usr/bin/c++ -O3 -std=c++17 -I"$src/include" -I"$src/ggml/include" "$native/bench.cpp" "$out/libggml-cpu.1.dylib" "$bin/libllama.dylib" "$bin/libggml.dylib" "$bin/libggml-base.dylib" -Wl,-rpath,"$out" -Wl,-rpath,"$bin" -o "$out/gfa10"
        printf '%s\n' "$fingerprint" > "$out/fingerprint"
    ) > "$out/build.log" 2>&1 || { tail -25 "$out/build.log" >&2; exit 1; }
fi
if [[ "$mode" == check ]]; then
    echo "PASS | GFA10 compiled"
    exit 0
fi
export GGML_CPU_TILED_MM=1 GGML_CPU_TILED_MM_FORCE=0
export DYLD_LIBRARY_PATH="$out:$bin"
model="${GFA_MODEL:-$PWD/models/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf}"
if [[ -z "${GFA_MODEL:-}" && ! -f "$model" ]]; then model="$HOME/Downloads/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"; fi
capture="${GFA_CAPTURE:-$PWD/runs/gfa08/capture.vnUtXQ}"
steps="${GFA10_STEPS:-2}"
chunk="${GFA10_CHUNK:-0}"
order="${GFA10_ORDER:-stock-first}"
[[ "$steps" =~ ^[1-4]$ && ( "$chunk" == 0 || "$chunk" == 128 ) && ( "$order" == stock-first || "$order" == fold-first ) ]] || exit 2
if [[ "$mode" == smoke ]]; then
    "$out/gfa10" native "${GFA10_SMOKE_MODEL:-$PWD/models/SmolLM2-135M-Instruct-Q4_K_M.gguf}" "$chunk" 2 "$order"
    exit
fi
[[ -f "$model" && "$(stat -f %z "$model")" == 15686273440 ]] || { echo "Missing Glimmer checkpoint" >&2; exit 1; }
run_root="${GFA10_RUN_ROOT:-$PWD/runs/gfa10}"
mkdir -p "$run_root"
run="$(mktemp -d "$run_root/run.XXXXXX")"
echo "GFA10 | $run | metadata check, no checkpoint SHA-256"
printf 'model=%s\nsize=%s\nfile_identity=%s\nfull_hash=SKIP\nsteps=%s\nengine=%s\ncapture=%s\n' "$model" "$(stat -f %z "$model")" "$(stat -f '%d:%i:%m' "$model")" "$steps" "$build" "$capture" > "$run/provenance.txt"
if [[ "$mode" == projection || "$mode" == run ]]; then
    [[ -f "$capture/activations.f32" && -f "$capture/activations.q8k" ]] || { echo "Existing GFA08 capture required; set GFA_CAPTURE" >&2; exit 1; }
    "$out/gfa10" projection "$model" "$capture" 2> "$run/projection-error.txt" | tee "$run/projection.txt" || { tail -10 "$run/projection-error.txt" >&2; exit 1; }
    selected="$(sed -n 's/^SELECT chunk=\([0-9]*\) speedup=.*/\1/p' "$run/projection.txt")"
    [[ "$selected" == 0 || "$selected" == 128 ]] || exit 1
    if [[ -z "${GFA10_CHUNK:-}" ]]; then chunk="$selected"; fi
    if [[ "$mode" == projection ]]; then echo "$run"; exit 0; fi
    if ! awk -F'[= ]+' '/^SELECT chunk=/{ok=($5>=1.10&&$7>1)} END{exit !ok}' "$run/projection.txt"; then
        echo "GFA10 | projection timing gate not met; native skipped (use native to test independently)"
        echo "$run"; exit 0
    fi
fi
disk_kb() { df -Pk "$HOME" | awk 'END {print $4}'; }
swap_mb() { sysctl -n vm.swapusage | awk '{for(i=1;i<=NF;i++) if($i=="used"){v=$(i+2);if(v~/G$/){sub(/G$/,"",v);v*=1024}else{sub(/M$/,"",v)};print int(v)}}'; }
swap="$(swap_mb 2>/dev/null || true)"
[[ "$swap" =~ ^[0-9]+$ && "$(disk_kb)" -ge 6291456 && "$swap" -lt 4096 ]] || { echo "Insufficient or unavailable disk/swap headroom for full generation (>=6 GiB free, <4 GiB used swap)." >&2; exit 1; }
printf 'chunk=%s\norder=%s\n' "$chunk" "$order" >> "$run/provenance.txt"
echo "GFA10 | native | $steps paired rounds | chunk=$chunk | $order, alternating"
pid= guard=
cleanup() {
    [[ -z "$guard" ]] || kill "$guard" 2>/dev/null || true
    [[ -z "$pid" ]] || kill -TERM "$pid" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
"$out/gfa10" native "$model" "$chunk" "$steps" "$order" > >(tee "$run/report.txt") 2> "$run/engine.log" &
pid=$!
(
    while kill -0 "$pid" 2>/dev/null; do
        sleep 10
        poll_swap="$(swap_mb 2>/dev/null || true)"
        if [[ ! "$poll_swap" =~ ^[0-9]+$ || "$(disk_kb)" -lt 4194304 || "$poll_swap" -ge 4096 ]]; then
            echo "GFA10 stopped by disk/swap guard" | tee "$run/guard.txt" >&2
            kill -TERM "$pid" 2>/dev/null || true
            exit
        fi
    done
) &
guard=$!
if wait "$pid"; then pid=; else rc=$?; pid=; tail -12 "$run/engine.log" >&2; exit "$rc"; fi
kill "$guard" 2>/dev/null || true
guard=
echo "$run"
