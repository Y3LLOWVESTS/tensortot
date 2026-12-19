set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
res="${GGML_DIR:-/Applications/Ollama.app/Contents/Resources}"
model="${SMOL_GGUF:-models/SmolLM2-135M-Instruct-Q4_K_M.gguf}"
if [[ ! -f "$model" && -z "${SMOL_GGUF:-}" ]]; then model="$HOME/Downloads/SmolLM2-135M-Instruct-Q4_K_M.gguf"; fi
[[ -f "$res/libggml-base.dylib" ]] || { echo 'Set GGML_DIR to the directory with libggml-base.dylib.' >&2; exit 1; }
[[ "$(shasum -a 256 < "$model" | cut -d ' ' -f1)" == 2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d ]] || { echo "Wrong SmolLM2 digest." >&2; exit 1; }
scratch="$(mktemp -d "${TMPDIR:-/tmp}/tt07-ref.XXXXXX")"
trap 'rm -rf "$scratch"' EXIT
ln -s "$PWD/src" "$scratch/src"
dir="$scratch/native/tt07"
mkdir -p "$dir"
for ver in tt04 tt06; do ln -s "$PWD/native/$ver" "$scratch/native/$ver"; done
cp native/tt07/*.rs scripts/tt07/compare.rs "$dir"
sed -e '/^fn main()/,$d' -e 's|^mod smol;|mod smol{include!("smol.rs");include!("compare.rs");}|' native/tt07/main.rs > "$dir/main.rs"
echo 'fn main(){ smol::compare(Path::new(&env::args().nth(1).unwrap())); }' >> "$dir/main.rs"
rustc -A unused --edition 2021 -C opt-level=3 -C target-cpu=native -L "$res" -l dylib=ggml-base -C link-arg="-Wl,-rpath,$res" "$dir/main.rs" -o "$scratch/lab"
shasum -a 256 "$res/libggml-base.dylib"
"$scratch/lab" "$model"
