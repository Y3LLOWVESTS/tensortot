#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD
[[ "$(uname -m)" == x86_64 && "$(uname)" == Darwin ]] || { echo "Intel macOS required" >&2; exit 1; }
[[ $root != *" "* ]] || { echo "Use a checkout path without spaces" >&2; exit 1; }
unset OLLAMA_LLAMA_CPP_SOURCE
e="$root/build/gfa13/runtime"
src="$e/_deps/llama_cpp-src"
shasum -a 256 -s -c third_party/gfa13/SHA256SUMS
fingerprint=$(shasum -a 256 third_party/gfa13/SHA256SUMS native/gfa08/CMakeLists.txt scripts/gfa13-runtime.sh | shasum -a 256 | awk '{print $1}')
if [[ -s "$e/ready" && "$(cat "$e/ready")" == "$fingerprint" && -f "$e/bin/libllama.dylib" ]]; then exit 0; fi
if [[ -e "$e/ready" && "$(cat "$e/ready")" != "$fingerprint" ]]; then
    echo "Source set changed. Move build/gfa13/runtime aside, then rerun." >&2
    exit 1
fi
mkdir -p "$e/_deps"
tar -xzf third_party/gfa13/ollama.tar.gz -C "$e/_deps"
tar -xzf third_party/gfa13/llama.cpp.tar.gz -C "$e/_deps"
[[ "$(cat "$e/_deps/ollama/LLAMA_CPP_VERSION")" == b13448 ]]
cmake -G "Unix Makefiles" -S native/gfa08 -B "$e" -DCMAKE_BUILD_TYPE=Release -DGFA_OLLAMA_SRC="$e/_deps/ollama" -DFETCHCONTENT_SOURCE_DIR_LLAMA_CPP="$src" -DFETCHCONTENT_FULLY_DISCONNECTED=ON
if [[ ${1:-build} == configure ]]; then exit 0; fi
cmake --build "$e" --target gfa08-capture -j 2
echo "$fingerprint" > "$e/ready"
