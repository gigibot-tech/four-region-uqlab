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

# four-region-benchmark: repo root has a pointer AGENTS.md, not full uqlab-streamlit doc
README="$DEST/README.md"
AGENTS="$DEST/AGENTS.md"
if [[ -f "$README" ]]; then
  perl -i -pe 's|\(and repo root \[\`../../AGENTS\.md\`\]\(../../AGENTS\.md\)\)\.|. Repo pointer: [`../../AGENTS.md`](../../AGENTS.md). Full UQLab lab: [`../../../uqlab-streamlit/AGENTS.md`](../../../uqlab-streamlit/AGENTS.md).|' "$README"
fi
if [[ -f "$AGENTS" ]]; then
  perl -i -pe 's|<!-- Primary agent focus for notebook and assignment work\. Parent: ../../AGENTS\.md -->|<!-- Primary agent focus for notebook and assignment work. Repo pointer: ../../AGENTS.md → uqlab-streamlit/AGENTS.md -->|' "$AGENTS"
  perl -i -pe 's|See \[\`notebooks/AGENTS\.md\`\]\(../../notebooks/AGENTS\.md\)\.|See [`notebooks/AGENTS.md`](../../notebooks/AGENTS.md) (→ [`uqlab-streamlit/notebooks/AGENTS.md`](../../../uqlab-streamlit/notebooks/AGENTS.md)).|' "$AGENTS"
fi
