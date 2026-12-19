set -euo pipefail
cd "$(dirname "$0")"
model="${1:-$HOME/Downloads/stories15M-q4_0.gguf}"
test "$(shasum -a 256 "$model" | cut -d ' ' -f 1)" = 6151b1929d7f5aa3385d9ddef3393e55587c0a55de661562322bc51dfda93a04 || { printf 'TinyStories SHA-256 mismatch\n' >&2; exit 1; }
RUSTFLAGS="-C target-cpu=native" cargo run --quiet --release --locked --offline -- --head "$model"
