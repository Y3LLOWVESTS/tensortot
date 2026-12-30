#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD
out=${1:?absolute build folder}
d=${2:-"$root/native/gfa20"}
prev="$root/native/gfa10"
local_engine="$root/build/gfa20/runtime"
ready(){
    local dir=$1
    [[ -f "$dir/bin/libllama.dylib" && -f "$dir/bin/libggml-base.dylib" &&
       -f "$dir/_deps/llama_cpp-src/ggml/src/ggml-cpu/ggml-cpu.c" &&
       -s "$dir/_deps/llama_cpp-build/ggml/src/CMakeFiles/ggml-cpu.dir/link.txt" &&
       -s "$dir/_deps/llama_cpp-build/ggml/src/CMakeFiles/ggml-cpu.dir/flags.make" ]]
}
e=${GFA13_ENGINE:-}
if [[ -z "$e" ]];then
    for candidate in "$local_engine";do
        if ready "$candidate";then e="$candidate";break;fi
    done
fi
if [[ -z "$e" ]];then
    e=$local_engine
    unset OLLAMA_LLAMA_CPP_SOURCE
    mkdir -p "$e/_deps"
    tar -xzf third_party/gfa13/ollama.tar.gz -C "$e/_deps"
    tar -xzf third_party/gfa13/llama.cpp.tar.gz -C "$e/_deps"
    [[ "$(cat "$e/_deps/ollama/LLAMA_CPP_VERSION")" == b13448 ]]
    cmake -G "Unix Makefiles" -S native/gfa08 -B "$e" -DCMAKE_BUILD_TYPE=Release \
        -DGFA_OLLAMA_SRC="$e/_deps/ollama" -DFETCHCONTENT_SOURCE_DIR_LLAMA_CPP="$e/_deps/llama_cpp-src" \
        -DFETCHCONTENT_FULLY_DISCONNECTED=ON
    cmake --build "$e" --target gfa08-capture -j 2
fi
[[ "$e" == /* && "$e" != *" "* ]] && ready "$e" || { echo "Need an absolute, compatible GFA13_ENGINE path without spaces";exit 1; }
src="$e/_deps/llama_cpp-src"
obj="$e/_deps/llama_cpp-build/ggml/src"
bin="$e/bin"
echo "Runtime $e"
printf '%s\n' "$e" >"$out/engine"
flags="$obj/CMakeFiles/ggml-cpu.dir/flags.make"
c="$src/ggml/src/ggml-cpu/ggml-cpu.c"
q="$src/ggml/src/ggml-cpu/arch/x86/quants.c"
[[ "$(grep -c 'If tiled is supported' "$c")" == 1 && "$(grep -c '^void ggml_compute_forward_mul_mat(' "$c")" == 1 ]] || exit 1
awk -v h="$d/hook.inc" '
/^void ggml_compute_forward_mul_mat\(/ {while((getline line<h)>0)print line;close(h)}
/If tiled is supported/ {print "    if(t13_mul(params,dst)){ggml_compute_forward_mul_mat_scale(params,dst);return;}"}
{print}' "$c" > "$out/cpu.c"
cat "$q" "$prev/fold.inc" "$root/native/gfa_next/q6.inc" "$d/kernels.inc" > "$out/quants.c"
read -r -a defs <<< "$(sed -n 's/^C_DEFINES = //p' "$flags")"
read -r -a incl <<< "$(sed -n 's/^C_INCLUDES = //p' "$flags")"
read -r -a cf <<< "$(sed -n 's/^C_FLAGS = //p' "$flags")"
for file in cpu quants; do
    /usr/bin/cc "${defs[@]}" "${incl[@]}" "${cf[@]}" -I"$d" -I"$root/native/gfa13" -I"$prev" -I"$(dirname "$q")" -c "$out/$file.c" -o "$out/$file.o"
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
dest="$out"
engine="$e"
d="$out"
obj="$engine/_deps/llama_cpp-build/src"
flags="$obj/CMakeFiles/llama.dir/flags.make"
read -r -a opts <<< "$(sed -n 's/^CXX_.* = //p' "$flags" | tr '\n' ' ')"
awk '/if \(prefetch > 0\) \{/ && !patched { print "        prefetch = 0;"; patched=1 } {print} END{exit !patched}' "$src/src/llama-mmap.cpp" >"$dest/mmap.cpp"
/usr/bin/c++ "${opts[@]}" -c "$dest/mmap.cpp" -o "$dest/mmap.o"
objects=()
while read -r file;do
    case "$file" in
        CMakeFiles/llama.dir/llama-mmap.cpp.o) objects+=("$dest/mmap.o");;
        *) objects+=("$obj/$file");;
    esac
done < <(grep -Eo 'CMakeFiles/llama.dir/[^ "]+\.o( |")' "$obj/CMakeFiles/llama.dir/link.txt" | tr -d '"')
[[ " ${objects[*]} " == *" $dest/mmap.o "* ]]
/usr/bin/c++ -dynamiclib -compatibility_version 1.0.0 -current_version 1.2.0 -install_name @rpath/libllama.1.dylib -o "$dest/libllama.1.dylib" "${objects[@]}" "$bin/libggml.dylib" "$d/libggml-cpu.1.dylib" "$bin/libggml-base.dylib" -Wl,-rpath,"$bin"

d=${2:-"$root/native/gfa20"}
common=(-O3 -mavx2 -std=c++17 -Wno-deprecated-declarations -I"$src/include" -I"$src/ggml/include")
libs=("$out/libllama.1.dylib" "$bin"/{libggml,libggml-base}.dylib -Wl,-rpath,"$bin")
rustc --edition=2021 --crate-type=staticlib -C opt-level=3 -C panic=abort "$d/plan.rs" -o "$out/libdraft.a"
rustc --edition=2021 -O "$d/basis.rs" -o "$out/basis"
/usr/bin/c++ "${common[@]}" "$d/compare.cpp" "$out/libdraft.a" "$out/libggml-cpu.1.dylib" -Wl,-rpath,"$out" "${libs[@]}" -o "$out/trial"
