set -euo pipefail
umask 077
cd "$(dirname "$0")/native-control"
source scripts/tt01/common.sh
threads=4
reps=1
select_model "${1:-smol}"
out="$(mktemp -d "${TMPDIR:-/tmp}/tt03-native.XXXXXX")"
echo "$out"
printf 'sha256=%s\nthreads=%s\ncontext=%s\n' "$digest" "$threads" "$ctx" > "$out/config.txt"
source scripts/tt01/engine.sh
