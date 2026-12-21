#!/bin/bash
set -euo pipefail
export LC_ALL=C
cd "$(dirname "$0")/.."
tmp="$(mktemp -d "${TMPDIR:-/tmp}/tt-repo.XXXXXX")"
trap 'rm -rf "$tmp"' EXIT
commit="$(git rev-parse --verify HEAD)"
git archive "$commit" | tar -xf - -C "$tmp"
git ls-files --cached --others --exclude-standard | grep -E '\.(sh|rs|jq|cc|c|cpp|h|bash)$|(^|/)Cargo\.(lock|toml)$' | sort -u > "$tmp/live"
git ls-tree -r --name-only "$commit" | grep -E '\.(sh|rs|jq|cc|c|cpp|h|bash)$|(^|/)Cargo\.(lock|toml)$' | sort -u > "$tmp/committed"
diff -u "$tmp/committed" "$tmp/live"
while IFS= read -r file; do
    cmp -s "$tmp/$file" "$file" || { echo "Different from HEAD or missing locally: $file" >&2; exit 1; }
done < "$tmp/committed"
cd "$tmp"
for script in scripts/tt01.sh history/tt0{2,3}/run.sh scripts/tt0{4..9}.sh scripts/tt{10..19}.sh scripts/tt20{,b,c,d}.sh scripts/tt21{,b}.sh scripts/tt22{,-verify,-report}.sh scripts/tt21-prepare.sh scripts/tt21{,b}-report.sh scripts/tt09-compare.jq scripts/tt10.jq native/tt10/cases.tsv native/tt12/repair/starts.tsv native/tt15/profile/additional.tsv; do
    [[ -s "$script" ]] || { echo "Missing in Git: $script" >&2; exit 1; }
done
for file in native/tt09/reference.sha256 native/tt{11..19}/base.sha256 native/tt20{,b,c,d}/base.sha256; do shasum -a 256 -qc "$file"; done
(cd native/tt04/baseline && shasum -a 256 -qc ../ids.sha256)
shasum -a 256 -qc RESEARCH.sha256
bash scripts/tt19-verify.sh
bash scripts/tt20-verify.sh
bash scripts/tt20b-verify.sh
bash scripts/tt20c-report.sh > /dev/null
bash scripts/tt20d-verify.sh
bash scripts/tt21-verify.sh
bash scripts/tt22-verify.sh
bash scripts/tt23-verify.sh
bash scripts/verify-tt24.sh
bash scripts/verify-tt25.sh
bash scripts/verify-model-catalog.sh
bash scripts/verify-tt26.sh
echo "TT01-TT26 + model catalog | $(wc -l < committed | tr -d ' ') source and build files match HEAD | checked archived inputs ${commit:0:12}"
