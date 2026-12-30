#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
ollama=${1:?Ollama source tree}
llama=${2:?llama.cpp source tree}
o=f15458bf676886a48e2d8792f8cf6735fae19794
l=3ea58b123c87a5a9f414fd9cd7476092655e6b8f
mkdir -p third_party/gfa13
git -C "$ollama" archive --format=tar --prefix=ollama/ "$o" LICENSE LLAMA_CPP_VERSION cmake/apply-git-patches.cmake llama/server/CMakeLists.txt llama/compat | gzip -n > third_party/gfa13/ollama.tar.gz
git -C "$llama" archive --format=tar --prefix=llama_cpp-src/ "$l" LICENSE AUTHORS CMakeLists.txt cmake common ggml include licenses src tools vendor ui/apps/chat/CMakeLists.txt ui/apps/chat/LICENSE ui/apps/chat/ui.cpp.in ui/apps/chat/ui.h.in scripts/ui-assets.cmake ':(exclude,glob)**/*.py' ':(exclude,glob)**/*.png' | gzip -n > third_party/gfa13/llama.cpp.tar.gz
shasum -a 256 third_party/gfa13/*.tar.gz > third_party/gfa13/SHA256SUMS
