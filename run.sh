set -euo pipefail
cd "$(dirname "$0")"
small="${1:-$HOME/Downloads/stories15M-q4_0.gguf}"
large="${2:-$HOME/Downloads/SmolLM2-135M-Instruct-Q4_K_M.gguf}"
window="${3:-$HOME/Desktop/K8DNZ/universal-tensors/corpus/development/F03/Q4_0/gguf/e665bb12beb7580b79e7c65fbfa0fe2c2550ae8f3214019bf5c956cfce2286d0.bin}"
verify() {
    test -f "$1" || { printf 'Missing input %s\n' "$1" >&2; exit 1; }
    local actual
    actual="$(shasum -a 256 "$1" | cut -d ' ' -f 1)"
    test "$actual" = "$2" || { printf 'Hash mismatch %s\n' "$1" >&2; exit 1; }
}
verify "$small" 6151b1929d7f5aa3385d9ddef3393e55587c0a55de661562322bc51dfda93a04
verify "$large" 2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d
set -- "$small" "$large"
if test -f "$window"; then
    verify "$window" f8eeb563363999118ec7202666648ce906248b4c37eaf37760d18eb220a884a2
    set -- "$@" "$window"
else
    printf 'Optional SmolLM2 Q4_0 window absent. Skipping that fit.\n' >&2
fi
cargo run --quiet --release --locked --offline -- "$@"
