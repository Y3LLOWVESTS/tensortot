#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD
pin=f15458bf676886a48e2d8792f8cf6735fae19794
e="${GFA12_ENGINE:-$root/build/gfa08/ollama-$pin}"
src="$e/_deps/llama_cpp-src"
obj="$e/_deps/llama_cpp-build/ggml/src"
bin="$e/bin"
d="$root/native/gfa12"
prev="$root/native/gfa10"
out="$root/build/gfa12"
mkdir -p "$out"
[[ "$(uname -m)" == x86_64 && "$(uname)" == Darwin ]] || { echo "Intel macOS required" >&2; exit 1; }
if [[ ! -e "$bin/libllama.dylib" ]]; then
    ollama="${GFA_OLLAMA_SRC:-$root/vendor/ollama-gfa08}"
    [[ "$(git -C "$ollama" rev-parse HEAD)" == "$pin" ]] || { echo "Missing pinned Ollama checkout. See docs/GFA12.md" >&2; exit 1; }
    cmake -G "Unix Makefiles" -S native/gfa08 -B "$e" -DCMAKE_BUILD_TYPE=Release -DGFA_OLLAMA_SRC="$ollama"
    cmake --build "$e" --target gfa08-capture -j 2
fi
[[ "$(git -C "$src" rev-parse HEAD)" == 3ea58b123c87a5a9f414fd9cd7476092655e6b8f ]] || exit 1
flags="$obj/CMakeFiles/ggml-cpu.dir/flags.make"
c="$src/ggml/src/ggml-cpu/ggml-cpu.c"
q="$src/ggml/src/ggml-cpu/arch/x86/quants.c"
[[ "$(grep -c 'If tiled is supported' "$c")" == 1 && "$(grep -c '^void ggml_compute_forward_mul_mat(' "$c")" == 1 ]] || exit 1
awk -v h="$d/hook.inc" '
/^void ggml_compute_forward_mul_mat\(/ {while((getline line<h)>0)print line;close(h)}
/If tiled is supported/ {print "    if(t12_mul(params,dst)){ggml_compute_forward_mul_mat_scale(params,dst);return;}"}
{print}' "$c" > "$out/cpu.c"
cat "$q" "$prev/fold.inc" > "$out/quants.c"
read -r -a defs <<< "$(sed -n 's/^C_DEFINES = //p' "$flags")"
read -r -a incl <<< "$(sed -n 's/^C_INCLUDES = //p' "$flags")"
read -r -a cf <<< "$(sed -n 's/^C_FLAGS = //p' "$flags")"
for file in cpu quants; do
    /usr/bin/cc "${defs[@]}" "${incl[@]}" "${cf[@]}" -I"$d" -I"$prev" -I"$(dirname "$q")" -c "$out/$file.c" -o "$out/$file.o"
done
objects=()
while IFS= read -r f; do
    f="${f#\"}"; f="${f%\"}"
    case "$f" in
        */ggml-cpu/ggml-cpu.c.o) objects+=("$out/cpu.o");;
        */ggml-cpu/arch/x86/quants.c.o) objects+=("$out/quants.o");;
        *) objects+=("$obj/$f");;
    esac
done < <(grep -o '"CMakeFiles/ggml-cpu.dir/[^"]*\.o"' "$obj/CMakeFiles/ggml-cpu.dir/link.txt")
[[ "${#objects[@]}" -ge 10 ]]
/usr/bin/c++ -dynamiclib -O3 -compatibility_version 1.0.0 -current_version 1.3.0 -install_name @rpath/libggml-cpu.1.dylib -o "$out/libggml-cpu.1.dylib" "${objects[@]}" "$bin/libggml-base.dylib" -framework Accelerate -Wl,-rpath,"$bin"
common=(-O3 -std=c++17 -Wno-deprecated-declarations -I"$src/include" -I"$src/ggml/include")
libs=("$bin"/{libllama,libggml,libggml-base}.dylib -Wl,-rpath,"$bin")
/usr/bin/c++ "${common[@]}" "$d/stock.cpp" "$bin/libggml-cpu.dylib" "${libs[@]}" -o "$out/stock"
rustc --edition=2021 --crate-type=staticlib -C opt-level=3 -C panic=abort "$d/draft.rs" -o "$out/libdraft.a"
/usr/bin/c++ "${common[@]}" "$d/trial.cpp" "$out/libdraft.a" "$out/libggml-cpu.1.dylib" -Wl,-rpath,"$out" "${libs[@]}" -o "$out/trial"
