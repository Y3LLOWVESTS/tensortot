# Working in the existing tensortot checkout

The scaffold replaces only the fresh-folder setup instructions in section 2 of the [build plan](../tensortot_Build_Plan.md). Your original root README, Git configuration, ignore rules and local test file stay in place. The starter's README is [here](STARTER.md). Its Rust files, five scripts, Cargo files, project instructions and pilot evidence are copied unchanged from the starter archive with SHA-256 `2b7ca64e41404da16d274bc562d4b5cb8efe03be9e66fa2e64a918f665dc3ba2`.

From the repository root, use `bash scripts/check.sh` for a short offline check without weights. It verifies the original motion against the arithmetic observer, followed by the designed matrix calculation. The scaffold runs it once automatically on a new install. Recheck the initial file hashes with `shasum -a 256 -q -c SHA256SUMS` before editing. Later source edits will intentionally change those hashes. The manifest excludes the preexisting README, ignore rules and local data.

Use `bash run.sh` for the optional model pilot. The two read-only GGUF defaults are in Downloads. A third, optional gate window can be read from the K8DNZ corpus if present. You can pass explicit paths in that order. No K8DNZ checkout is required to build or use the new crate. See the [snapshot](../reference/k8dnz/README.md) for exact provenance.

Keep models and builds out of Git. Place every generated .ttplan under the ignored runs directory. Baseline and request scripts need a separately installed engine and jq. Read [the native work order](../native/README.md) before starting them. The preserved evidence describes the pilot, with no measured end-to-end token speedup.
