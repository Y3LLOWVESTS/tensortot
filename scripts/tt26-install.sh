#!/bin/bash
set -euo pipefail
src="$(cd "$(dirname "$0")/.." && pwd)"
repo="${TENSORTOT_REPO:-$HOME/Desktop/tensortot}"
action="${1:---install}"
case "$action" in --install|--stress|--full) ;; *) echo "Use --install, --stress or --full" >&2; exit 2 ;; esac
[[ "$(git -C "$repo" branch --show-current)" == main ]] || { echo "Switch the destination TensorTot checkout to main." >&2; exit 1; }
git -C "$repo" pull --quiet --ff-only "$src" research/tt26
cd "$repo"
bash scripts/verify-tt26.sh
echo "TT26 installed on main | $(git rev-parse --short HEAD)"
if [[ "$action" != --install ]]; then
    caffeinate -i bash scripts/tt26.sh "${action#--}"
fi
