#!/usr/bin/env bash
# Minimal system dependencies for the production dashboard images.
# The CUDA base may have Python 3.10; install 3.12 from deadsnakes when needed.
set -euo pipefail

USER_UID="${USER_UID:-1000}"
USER_GID="${USER_GID:-1000}"
INSTALL_MIGRAPHX="${INSTALL_MIGRAPHX:-0}"
export DEBIAN_FRONTEND=noninteractive

if ! command -v apt-get >/dev/null 2>&1; then
  echo "error: production images expect Debian/Ubuntu (apt-get not found)" >&2
  exit 1
fi

apt-get update
apt-get install -y --no-install-recommends \
  ca-certificates \
  curl \
  ffmpeg \
  libgomp1 \
  libsndfile1

# MIGraphX is the ROCm ONNX Runtime provider used by the production dashboard.
if [ "${INSTALL_MIGRAPHX}" = "1" ]; then
  apt-get install -y --no-install-recommends migraphx
fi

if ! command -v python3 >/dev/null 2>&1; then
  apt-get install -y --no-install-recommends python3 python3-venv
fi

PYTHON_BIN="python3"
if ! python3 -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)' 2>/dev/null; then
  apt-get install -y --no-install-recommends software-properties-common
  add-apt-repository -y ppa:deadsnakes/ppa
  apt-get update
  apt-get install -y --no-install-recommends python3.12 python3.12-venv
  PYTHON_BIN="python3.12"
fi

if ! "${PYTHON_BIN}" -m ensurepip --version >/dev/null 2>&1; then
  if [ "${PYTHON_BIN}" = "python3.12" ]; then
    apt-get install -y --no-install-recommends python3.12-venv
  else
    apt-get install -y --no-install-recommends python3-venv
  fi
fi

"${PYTHON_BIN}" -m venv /opt/venv
/opt/venv/bin/python -m pip install --upgrade pip setuptools wheel

GROUP_NAME="$(getent group "${USER_GID}" | cut -d: -f1 || true)"
if [ -z "${GROUP_NAME}" ]; then
  groupadd --gid "${USER_GID}" dev
  GROUP_NAME=dev
fi

if ! getent passwd "${USER_UID}" >/dev/null 2>&1; then
  useradd --create-home --uid "${USER_UID}" --gid "${GROUP_NAME}" \
    --shell /bin/bash dev
fi

# Base images such as ROCm already have uid 1000 but no /home/dev, while the
# image sets HOME=/home/dev. MIOpen and other runtimes need a writable cache.
install -d -m 0755 -o "${USER_UID}" -g "${GROUP_NAME}" /home/dev
install -d -m 0755 -o "${USER_UID}" -g "${GROUP_NAME}" /home/dev/.cache

rm -rf /var/lib/apt/lists/*
