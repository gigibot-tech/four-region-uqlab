#!/usr/bin/env bash
# List four-region noise/sparsity sweep preset grids (read-only; runs live in uqlab-streamlit).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
STREAMLIT="${UQLAB_STREAMLIT_ROOT:-$ROOT/../uqlab-streamlit}"
SCRIPT="$STREAMLIT/scripts/analysis/four_region_validation.py"

if [[ ! -f "$SCRIPT" ]]; then
  echo "Sweep preset script not found: $SCRIPT" >&2
  echo "Set UQLAB_STREAMLIT_ROOT to the uqlab-streamlit checkout." >&2
  exit 1
fi

if [[ -x "$ROOT/.venv/bin/python" ]]; then
  PYTHON="$ROOT/.venv/bin/python"
elif [[ -x "$STREAMLIT/.venv/bin/python" ]]; then
  PYTHON="$STREAMLIT/.venv/bin/python"
else
  PYTHON="${PYTHON:-python3}"
fi

"$PYTHON" "$SCRIPT" --list-sweeps
