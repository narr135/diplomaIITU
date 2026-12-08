#!/usr/bin/env bash
# Clean-clone ablation: same speakers/content without AAC + room-tone matching.
# Run after the matched-corpus pipeline.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

CONTAINER="${CONTAINER:-diploma-jupyter-rocm}"
SLICE="data/manifests/segments_corpus_clean.csv"

echo "== clean slice =="
make --no-print-directory slice-corpus-clean CONTAINER="$CONTAINER"

echo "== features =="
make --no-print-directory features CONTAINER="$CONTAINER" SLICE="$SLICE"

echo "== SVM + GMM =="
make --no-print-directory eval CONTAINER="$CONTAINER" SLICE="$SLICE"

echo "== summary =="
make --no-print-directory summary CONTAINER="$CONTAINER"

echo "done: reports/summary.csv (clean rows)"
