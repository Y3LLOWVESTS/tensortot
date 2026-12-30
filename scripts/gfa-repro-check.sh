#!/bin/bash
set -euo pipefail
export LC_ALL=C
cd "$(dirname "$0")/.."
shasum -a 256 -s -c evidence/gfa-reproduction/SHA256SUMS
echo "GFA08–12 source and evidence inventory PASS"
bash scripts/gfa12-audit.sh
