set -euo pipefail
cd "$(dirname "$0")/.."
tmp="$(mktemp -d "${TMPDIR:-/tmp}/tensortot-check.XXXXXX")"
trap 'rm -rf "$tmp"' EXIT
rustc --edition=2021 -C overflow-checks=yes reference/k8dnz/check.rs -o "$tmp/reference"
"$tmp/reference"
cargo run --quiet --offline --locked --release
