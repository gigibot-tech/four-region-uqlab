#!/usr/bin/env bash
# Copy Step 6 analysis/ trees from uqlab-streamlit paper runs into this repo.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SRC_ROOT="${UQLAB_STREAMLIT_ROOT:-$ROOT/../uqlab-streamlit}/results/notebook_four_region_paper"
DEST_ROOT="$ROOT/results/notebook_four_region_paper"
ARTIFACTS="$ROOT/artifacts"
ZIP="$ARTIFACTS/notebook_four_region_paper_analysis.zip"

RUNS=(
  fashion_mlp
  fashion_mlp_stronger
  cifar_resnet
  cifar_resnet_stronger
  cifar_dinov2_stronger
)

if [[ ! -d "$SRC_ROOT" ]]; then
  echo "Source not found: $SRC_ROOT" >&2
  echo "Set UQLAB_STREAMLIT_ROOT to the uqlab-streamlit checkout." >&2
  exit 1
fi

for run in "${RUNS[@]}"; do
  src="$SRC_ROOT/$run/analysis"
  if [[ ! -d "$src" ]]; then
    echo "Missing analysis dir: $src" >&2
    exit 1
  fi
  mkdir -p "$DEST_ROOT/$run"
  rsync -a --delete --exclude '.DS_Store' "$src/" "$DEST_ROOT/$run/analysis/"
  echo "Synced $run/analysis"
done

mkdir -p "$ARTIFACTS"
rm -f "$ZIP"
(
  cd "$DEST_ROOT"
  zip -qr "$ZIP" . -x '*.DS_Store' '*/.DS_Store'
)

echo "Local tree → $DEST_ROOT"
echo "Zip archive → $ZIP ($(du -h "$ZIP" | cut -f1))"
