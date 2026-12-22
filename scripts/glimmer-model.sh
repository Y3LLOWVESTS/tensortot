#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
name=Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
repo=meta-models/Muse-Glimmer-1.5-30B-GGUF
revision=916bf4e
expected=ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91
size=15686273440
default_model="$PWD/models/$name"
if [[ ! -f "$default_model" && -f "$HOME/Downloads/$name" ]]; then
  default_model="$HOME/Downloads/$name"
fi
model="${GLIMMER_GGUF:-$default_model}"
case "${1:-check}" in
  check) ;;
  download)
    if [[ ! -f "$model" ]]; then
      if [[ -n "${GLIMMER_GGUF:-}" ]]; then
        echo "Unset GLIMMER_GGUF for download to models/ or place the file at the selected path." >&2
        exit 1
      fi
      command -v hf >/dev/null || { echo "Install/authenticate the Hugging Face CLI or download the official file manually." >&2; exit 1; }
      mkdir -p models
      hf download "$repo" "$name" --revision "$revision" --local-dir models
      model="$PWD/models/$name"
    fi
    ;;
  *) echo "Use check or download" >&2; exit 1 ;;
esac
[[ -f "$model" ]] || { echo "Missing checkpoint: $model" >&2; exit 1; }
[[ "$(stat -f %z "$model")" == "$size" ]] || { echo "Wrong checkpoint byte length" >&2; exit 1; }
actual="$(shasum -a 256 "$model" | awk '{print $1}')"
[[ "$actual" == "$expected" ]] || { echo "Wrong checkpoint SHA-256: $actual" >&2; exit 1; }
printf 'GLIMMER model SHA-256 PASS | %s bytes | %s\n' "$size" "$model"
