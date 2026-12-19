set -euo pipefail
cd "$(dirname "$0")"
RUSTFLAGS="-C target-cpu=native" cargo run --quiet --profile timing --locked --offline -- --field
