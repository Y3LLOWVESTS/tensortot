#!/bin/bash
set -euo pipefail
exec /bin/bash "$(dirname "$0")/gfa-next.sh" 15 "$@"
