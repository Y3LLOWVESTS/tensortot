#!/bin/bash
set -euo pipefail
umask 077
export LC_ALL=C
cd "$(dirname "$0")/.."
mode="${1:-list}"
registry="research-models/registry.tsv"
case "$mode" in
    list)
        if [[ "${2:-}" == all ]]; then cat "$registry"; else
            head -1 "$registry"
            for f in research-models/profiles/*.tsv; do tail -n +2 "$f"; done
        fi
        exit 0 ;;
    export)
        session="${2:-frontier-v1}"
        case "$session" in ''|.*|*[!a-zA-Z0-9_-]*) exit 2 ;; esac
        out="${3:-runs/model-catalog/export-$session}"
        mkdir -p "$out"
        awk -F '\t' -v out="$out" 'FNR==1{h=$0;next} {if($1 !~ /^[a-zA-Z0-9_-]+$/)exit 1;p=out"/"$1".tsv";print h "\n" $0 > p;close(p)}' "$registry" research-models/profiles/*.tsv
        if [[ -f "runs/tt25/$session/ledger.tsv" ]]; then
            awk -F '\t' -v out="$out" -v tag="$session" -v h="$(head -1 "$registry")" 'BEGIN{OFS="\t"} NR>1&&$13==1&&$12>=600{
                name="tt25-live-"tag"-"$1;if(name !~ /^[a-zA-Z0-9_-]+$/)exit 1;
                p=out"/"name".tsv";print h > p;print name,"tt25",$1,$2,$4,$5,$6,$7,$8,$10,$11,$12,FILENAME > p;close(p)
            }' "runs/tt25/$session/ledger.tsv"
        fi
        echo "Individual recipe profiles saved in $out | $(find "$out" -maxdepth 1 -type f -name '*.tsv' | wc -l | tr -d ' ') files"
        exit 0 ;;
    run) ;;
    *) echo "Usage: bash scripts/tt-models.sh list [all] | export [tt25-session] [destination] | run <profile-name-or-tsv> [stress|full]" >&2; exit 2 ;;
esac
name="${2:?Specify model profile}"
suite="${3:-stress}"
case "$suite" in stress|full) ;; *) exit 2 ;; esac
if [[ -f "$name" ]]; then
    row="$(awk 'NR==2{print} END{if(NR!=2)exit 1}' "$name")"
elif [[ -f "research-models/profiles/$name.tsv" ]]; then
    row="$(tail -1 "research-models/profiles/$name.tsv")"
else
    row="$(awk -F '\t' -v n="$name" '$1==n{print}' "$registry")"
fi
[[ -n "$row" && "$row" != *$'\n'* ]] || { echo "Unknown or ambiguous model profile" >&2; exit 1; }
IFS=$'\t' read -r alias engine id parent decisions hits covered replies prompts rate dense x source <<< "$row"
case "$alias" in ''|.*|*[!a-zA-Z0-9_-]*) exit 2 ;; esac
case "$engine" in tt24|tt25) ;; *) exit 2 ;; esac
[[ "$id" =~ ^f[0-9]+-w[0-9]+-n[0-9]+-b[0-9]+-r0(-a[0-9]+-c[0-9]+-t[0-9]+-g-?[0-9]+-e[0-9]+)?$ ]] || exit 2
[[ "$(uname -sm)" == "Darwin x86_64" ]] || { echo "Use the pinned Intel Mac adapter" >&2; exit 1; }
cfg="$(rustc -C target-cpu=native --print cfg)"
[[ "$cfg" == *'target_feature="avx2"'* && "$cfg" == *'target_feature="fma"'* ]] || { echo "AVX2 and FMA required" >&2; exit 1; }
model="${TINY_GGUF:-models/stories15M-q4_0.gguf}"
if [[ ! -f "$model" && -z "${TINY_GGUF:-}" ]]; then model="$HOME/Downloads/stories15M-q4_0.gguf"; fi
td=6151b1929d7f5aa3385d9ddef3393e55587c0a55de661562322bc51dfda93a04
[[ -f "$model" && "$(shasum -a 256 < "$model" | cut -d ' ' -f1)" == "$td" ]] || { echo "Set TINY_GGUF to the pinned checkpoint." >&2; exit 1; }
for d in tt22 tt23 tt24 tt25 model_catalog; do shasum -a 256 -qc "native/$d/source.sha256"; done
shasum -a 256 -qc native/tt21/base.sha256
if [[ ! -f runs/tt21/teacher ]]; then TINY_GGUF="$model" bash scripts/tt21-prepare.sh; fi
cache="$(cat runs/tt21/teacher)"
[[ "$cache" =~ ^runs/tt21/teacher\.[a-zA-Z0-9]+$ && ! -L "$cache" ]] || exit 1
(cd "$cache" && shasum -a 256 -qc "$OLDPWD/native/tt21/data.sha256")
mkdir -p build/model-catalog runs/model-catalog
out="$(mktemp -d "runs/model-catalog/$alias.XXXXXX")"
flags=(--edition=2021 -C opt-level=3 -C target-cpu=native -C overflow-checks=yes)
{
    rustc -Vv
    echo "rustc ${flags[*]}"
    echo "model=$td"
    shasum -a 256 native/tt21/*.sha256 native/tt{22,23,24,25}/source.sha256 native/model_catalog/*.rs scripts/tt-models.sh
} > "$out/build.txt"
key="$(shasum -a 256 "$out/build.txt" | cut -d ' ' -f1)"
bin="build/model-catalog/lab-$key"
if [[ ! -x "$bin" ]]; then
    temp="$(mktemp "$out/lab.XXXXXX")"
    rustc "${flags[@]}" native/model_catalog/main.rs -o "$temp"
    mv "$temp" "$bin"
fi
printf '%s\n%s\n' "$(head -1 "$registry")" "$row" > "$out/profile.tsv"
echo "Profile $alias | $suite | archived $rate draft tok/s, $x x Dense"
"$bin" "$model" "$out" "$cache" "$engine" "$id" "$suite" | tee "$out/summary.txt"
(cd "$out" && shasum -a 256 *.tsv *.txt *.ids 2>/dev/null > results.sha256) || {
    (cd "$out" && shasum -a 256 *.tsv *.txt > results.sha256)
}
echo "Saved $out"
