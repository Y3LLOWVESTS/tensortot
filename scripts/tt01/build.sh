#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/tt01/common.sh
command -v cmake >/dev/null || fail "CMake is required only for the optional native build."
command -v c++ >/dev/null || fail "A C++17 compiler is required."
src="$PWD/vendor/llama.cpp"
build="$PWD/build/tt01/native"
mkdir -p vendor build/tt01
pin="$PWD/build/tt01/engine.commit"
if [[ ! -e "$src" ]]; then
    [[ ! -f "$pin" ]] || fail "Restore the pinned checkout first. See $pin"
    git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "$src"
fi
[[ -f "$src/include/llama.h" && "$(git -C "$src" rev-parse --show-toplevel)" == "$src" ]] || fail "Expected the llama.cpp Git checkout in vendor/llama.cpp."
[[ -z "$(git -C "$src" status --porcelain)" ]] || fail "Use an unmodified engine checkout."
sha="$(git -C "$src" rev-parse HEAD)"
if [[ -f "$pin" ]]; then [[ "$(cat "$pin")" == "$sha" ]] || fail "Pinned engine changed."; fi
log="$PWD/build/tt01/build.log"
printf "Building the CPU engine. Build messages go to %s\n" "$log"
build_engine() {
    cmake -S "$src" -B "$build" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=ON -DGGML_METAL=OFF -DGGML_CUDA=OFF -DGGML_BACKEND_DL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_UI=OFF || return 1
    cmake --build "$build" --config Release --target llama-bench llama-server -j 2 || return 1
    c++ -O3 -std=c++17 -I"$src/include" -I"$src/ggml/include" native/tt01/verify.cpp -L"$build/bin" -L"$build/lib" -L"$build/src" -Wl,-rpath,"$build/bin" -Wl,-rpath,"$build/lib" -Wl,-rpath,"$build/src" -lllama -o "$build/bin/tt01-verify"
}
build_engine > "$log" 2>&1 || { tail -12 "$log" >&2; fail "Native build failed"; }
printf '%s\n' "$sha" > "$pin"
shasum -a 256 native/tt01/verify.cpp "$build"/bin/{llama-server,llama-bench,tt01-verify} > build/tt01/engine.sha256
printf 'Pinned native engine %s\n' "$sha"
