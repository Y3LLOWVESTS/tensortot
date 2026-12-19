bin="$PWD/build/tt01/native/bin"
[[ -f build/tt01/engine.commit && -f build/tt01/engine.sha256 ]] || fail "Run bash scripts/tt01.sh build once before bench or verify."
shasum -a 256 -q -c build/tt01/engine.sha256 || fail "Rebuild the changed native files."
cat build/tt01/engine.commit build/tt01/engine.sha256 >> "$out/config.txt"
if [[ "$action" == bench ]]; then
    "$bin/llama-bench" -m "$gguf" -ngl 0 -p "$pp" -n "$limit" -t 1,2,4 -r "$reps" -o json > "$out/bench.json" 2> "$out/bench.log" || { tail -8 "$out/bench.log" >&2; fail "llama-bench failed"; }
    printf 'threads\tprompt_n\tgen_n\tmedian_tok_s\n'
    jq -er '.[] | [.n_threads,.n_prompt,.n_gen, (.samples_ts|sort|.[length/2|floor])] | @tsv' "$out/bench.json"
else
    printf 'workload\tkv_depth\tm\tscored\tT1_ms\tV_ms\tremove_ms\tceiling_x\tbudget10_ms\n' > "$out/verify.tsv"
    for title in "${cases[@]}"; do
        "$bin/tt01-verify" "$gguf" "$ctx" "$threads" "$reps" "$title" "$(prompt_for "$title")" "$out" >> "$out/verify.tsv" 2> "$out/adapter.log" || { tail -8 "$out/adapter.log" >&2; fail "Native verifier failed"; }
    done
    cat "$out/verify.tsv"
    if grep -q 'ID_DRIFT' "$out/verify.tsv"; then fail "Serial and batch choices differed. Affected ceilings were withheld."; fi
fi
