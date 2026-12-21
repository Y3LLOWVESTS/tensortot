#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-}" in
    cpu) [[ $# -eq 1 ]] && exec bash scripts/tt40.sh micro ;;
    cpu-expanded) [[ $# -eq 1 ]] && exec bash scripts/tt41.sh micro ;;
    metal)
        [[ $# -le 2 ]] && exec bash scripts/gpu02.sh "${2:-micro}" ;;
    wgpu) [[ $# -eq 1 ]] && exec bash scripts/gpu01.sh wgpu ;;
    devices) [[ $# -eq 1 ]] && exec bash scripts/gpu01.sh devices ;;
esac
printf 'Usage: bash scripts/tensortot.sh cpu|cpu-expanded|metal [micro|full]|wgpu|devices\n' >&2
exit 2
