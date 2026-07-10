#!/usr/bin/env bash
# Copy uqlab_core from uqlab-streamlit into this repo (vendor sync).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SRC="${UQLAB_STREAMLIT_ROOT:-$ROOT/../uqlab-streamlit}/src/uqlab_core"
DEST="$ROOT/src/uqlab_core"

if [[ ! -d "$SRC" ]]; then
  echo "Source not found: $SRC" >&2
  echo "Set UQLAB_STREAMLIT_ROOT to the uqlab-streamlit checkout." >&2
  exit 1
fi

rsync -a --delete \
  --exclude '__pycache__' --exclude '*.pyc' --exclude '.pytest_cache' --exclude '.git' \
  "$SRC/" "$DEST/"

echo "Synced uqlab_core → $DEST"
