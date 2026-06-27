#!/usr/bin/env bash
# Re-sync src/ from uqlab-streamlit (notebook-only by default; pass --with-tests for orchestrator).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
UPSTREAM="${UQLAB_SRC:-$(cd "$ROOT/../uqlab-streamlit" && pwd)}"
python "$ROOT/scripts/build_subset.py" --upstream "$UPSTREAM" --dest "$ROOT" "$@"
