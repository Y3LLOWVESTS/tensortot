fail() { printf 'TT01 stopped. %s\n' "$*" >&2; exit 1; }
file_sha() { shasum -a 256 "$1" | cut -d ' ' -f 1; }
select_model() {
    case "$1" in
        tiny)
            gguf="${TINY_GGUF:-$HOME/Downloads/stories15M-q4_0.gguf}"
            digest=6151b1929d7f5aa3385d9ddef3393e55587c0a55de661562322bc51dfda93a04
            ctx=128; limit=64; pp=32; cases=(story) ;;
        smol)
            gguf="${SMOL_GGUF:-$HOME/Downloads/SmolLM2-135M-Instruct-Q4_K_M.gguf}"
            digest=2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d
            ctx=1024; limit=128; pp=128; cases=(general code copy) ;;
        *) fail "Choose tiny or smol." ;;
    esac
    [[ -f "$gguf" ]] || fail "Missing $gguf. Set TINY_GGUF or SMOL_GGUF to the frozen model."
    [[ "$(file_sha "$gguf")" == "$digest" ]] || fail "Model SHA-256 differs from the build plan."
}
prompt_for() {
    case "$1" in
        story) printf '%s' 'Once upon a time, there was a little girl named' ;;
        general) printf '%s' 'Explain why a large language model can be limited by memory bandwidth. Give one numerical example.' ;;
        code) printf '%s' 'Write a Rust function that returns the sum of the squares of the signed 16-bit integers in a slice using a 64-bit accumulator. Then give an example.' ;;
        copy) printf '%s' 'Copy the following text exactly, including punctuation. Start immediately. The gate is green, the second fence is blue, and the last house on the street has a red mailbox. Every Tuesday a small dog waits on that porch until the mail carrier arrives. The gate is green, the second fence is blue, and the last house on the street has a red mailbox.' ;;
        *) fail "Unknown workload" ;;
    esac
}
