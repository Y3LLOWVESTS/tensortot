set -euo pipefail
cd "$(dirname "$0")"
bench="${BENCH:-$PWD/build/native/bin/llama-bench}"
test -x "$bench" || { printf 'Set BENCH to the absolute path of llama-bench.\n' >&2; exit 1; }
threads="${THREADS:-1,2,4}"
mkdir -p runs
out="$(mktemp -d "$PWD/runs/stock.XXXXXX")"
for id in tiny smol; do
    if test "$id" = tiny; then
        m="${1:-$HOME/Downloads/stories15M-q4_0.gguf}"
        expected=6151b1929d7f5aa3385d9ddef3393e55587c0a55de661562322bc51dfda93a04
        pp=32
        tg=64
    else
        m="${2:-$HOME/Downloads/SmolLM2-135M-Instruct-Q4_K_M.gguf}"
        expected=2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d
        pp=128
        tg=128
    fi
    test "$(shasum -a 256 "$m" | cut -d ' ' -f 1)" = "$expected" || { printf 'Input mismatch %s\n' "$m" >&2; exit 1; }
    printf '%s  %s\n' "$expected" "$id" >> "$out/models.sha256"
    "$bench" -m "$m" -ngl 0 -p "$pp" -n "$tg" -t "$threads" -r 3 -o json > "$out/$id.json"
    jq -er '.[] | [.build_commit,.n_threads,.n_prompt,.n_gen, (.samples_ts|sort|.[1])] | @tsv' "$out/$id.json"
done
printf 'Stock measurements saved in %s\n' "$out"
