#!/usr/bin/env bash
set -euo pipefail

: "${JUPYTER_TOKEN:=diploma}"
: "${JUPYTER_PORT:=8888}"
: "${WORKDIR:=/workspace}"
: "${JUPYTER_ROOT_DIR:=/workspace}"

mkdir -p "${HOME}/.jupyter" "${HOME}/.cache" 2>/dev/null || true

cd "${WORKDIR}"

exec jupyter lab \
  --ip=0.0.0.0 \
  --port="${JUPYTER_PORT}" \
  --no-browser \
  --ServerApp.root_dir="${JUPYTER_ROOT_DIR}" \
  --ServerApp.token="${JUPYTER_TOKEN}" \
  --ServerApp.password="" \
  --ServerApp.allow_origin="*" \
  --ServerApp.allow_remote_access=True \
  --ServerApp.iopub_data_rate_limit=100000000 \
  "$@"
