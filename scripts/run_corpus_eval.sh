#!/usr/bin/env bash
# Run the full matched-corpus pipeline after the clone synthesis finishes.
#
#   bash scripts/run_corpus_eval.sh
#
# Set CONTAINER=... to target another container.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

CONTAINER="${CONTAINER:-diploma-jupyter-rocm}"
SLICE="data/manifests/segments_corpus_matched.csv"

echo "== slice =="
make --no-print-directory slice-corpus CONTAINER="$CONTAINER"

echo "== eGeMAPS + LFCC =="
make --no-print-directory features CONTAINER="$CONTAINER" SLICE="$SLICE"

echo "== SVM + GMM =="
make --no-print-directory eval CONTAINER="$CONTAINER" SLICE="$SLICE"

echo "== WavLM embeddings =="
make --no-print-directory features-wavlm CONTAINER="$CONTAINER" SLICE="$SLICE"

echo "== linear (WavLM) =="
make --no-print-directory eval-wavlm CONTAINER="$CONTAINER" SLICE="$SLICE"

echo "== summary =="
make --no-print-directory summary CONTAINER="$CONTAINER"

echo "done: reports/summary.csv"
