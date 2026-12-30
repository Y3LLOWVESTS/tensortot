# CPU source snapshots for GFA13

These are compressed source trees for the offline benchmark build. No pretrained model, weight data, user prompts, application binaries or build cache are included. The original license files are in the archives. The top-level notices are also reproduced here.

| Archive | Upstream | Git object |
|---|---|---|
| ollama.tar.gz | https://github.com/ollama/ollama | f15458bf676886a48e2d8792f8cf6735fae19794 |
| llama.cpp.tar.gz | https://github.com/ggml-org/llama.cpp | 3ea58b123c87a5a9f414fd9cd7476092655e6b8f (b13448) |

The source selection in `scripts/gfa13-sources.sh` keeps the CMake inputs and the source dependencies needed by the CPU target. Ollama supplies the server build definitions, compatibility layer and its loader patch. CMake applies that patch to the private unpacked llama.cpp tree. `engine.sha256` identifies the two patched loaders and both CPU translation units before the benchmark hook is inserted. The two stock CPU objects are replaced only in the separate experimental library. Everything generated goes under `build/gfa13/`.

To inspect the original commit IDs and file lists, run these commands from the root of the repository.

```bash
shasum -a 256 -c third_party/gfa13/SHA256SUMS
for f in third_party/gfa13/*.tar.gz; do gzip -dc "$f" | git get-tar-commit-id; done
```

Maintainers can regenerate the archives from two local Git checkouts containing the pinned revisions. This step overwrites the source archives and refreshes their compressed checksums. Compression and Git versions may affect archive bytes.

```bash
bash scripts/gfa13-sources.sh /path/to/ollama /path/to/llama.cpp
```
