#!/bin/bash
set -euo pipefail
export LC_ALL=C
cd "$(dirname "$0")/.."
root="$(git rev-parse --show-toplevel)"
cd "$root"
out="$root/codebundles"
[[ ! -L "$out" ]] || { printf 'Refusing symlink: %s\n' "$out" >&2; exit 1; }
mkdir -p "$out"
tmp="$(mktemp "$out/.codebundle.XXXXXX")"
trap 'rm -f "$tmp" "$tmp.paths"' EXIT
git ls-files --cached --others --exclude-standard -z | sort -zu > "$tmp.paths"
count=0
{
    printf '# tensortot codebundle\n\n'
    printf 'Generated: %s\n\n' "$(date '+%Y-%m-%d %H:%M:%S %Z')"
    printf 'Branch: %s\n\n' "$(git rev-parse --abbrev-ref HEAD)"
    printf 'Base commit: %s\n\n' "$(git rev-parse HEAD)"
    printf 'Working-tree source, including uncommitted and untracked files.\n'
    while IFS= read -r -d '' path; do
        case "/$path/" in
            */.git/*|*/target/*|*/build/*|*/vendor/*|*/runs/*|*/models/*|*/cache/*|*/tmp/*|*/codebundles/*|*/docs/*|*/evidence/*|*/reports/*|*/artifacts/*|*/outputs/*|*/data/*|*/node_modules/*|*/.venv/*|*/.idea/*|*/.vscode/*|*/secrets/*) continue ;;
        esac
        case "$path" in
            Cargo.toml|*/Cargo.toml|Cargo.lock|*/Cargo.lock|rustfmt.toml|.rustfmt.toml|clippy.toml|.clippy.toml|rust-toolchain|rust-toolchain.toml|*/CMakeLists.txt|CMakeLists.txt|*/Makefile|Makefile|*.cmake) lang=text ;;
            .gitignore) lang=text ;;
            *.rs) lang=rust ;;
            *.jq) lang=jq ;;
            *.sh|*.bash) lang=bash ;;
            *.c|*.h) lang=c ;;
            *.cc|*.cpp|*.cxx|*.hpp|*.hh|*.hxx|*.inl|*.ipp|*.inc) lang=cpp ;;
            *.metal) lang=cpp ;;
            *.swift) lang=swift ;;
            *.wgsl) lang=wgsl ;;
            *.S|*.s|*.asm) lang=asm ;;
            *) continue ;;
        esac
        [[ -f "$path" && ! -L "$path" ]] || continue
        parent="$path"
        while [[ "$parent" == */* ]]; do
            parent="${parent%/*}"
            [[ ! -L "$parent" ]] || continue 2
        done
        if git check-ignore --no-index -q -- "$path"; then continue; fi
        if [[ -s "$path" ]] && ! grep -Iq '' "$path"; then continue; fi
        fence='~~~'
        while grep -Fq -- "$fence" "$path"; do fence="$fence~"; done
        printf '\n## %s\n\n%s%s\n' "$path" "$fence" "$lang"
        cat "$path"
        printf '\n%s\n' "$fence"
        count=$((count+1))
    done < "$tmp.paths"
    printf '\nFiles included: %d\n' "$count"
} > "$tmp"
[[ "$count" -gt 0 ]] || { printf 'No source files found.\n' >&2; exit 1; }
stamp="$(date '+%Y%m%d-%H%M%S')"
suffix="${tmp##*.}"
file="$out/codebundle-$stamp-$suffix.md"
mv "$tmp" "$file"
printf 'Codebundle: %s | %d files | %s bytes\n' "$file" "$count" "$(wc -c < "$file" | tr -d '[:space:]')"
