#!/usr/bin/env bash
# System-level dependencies shared by the CPU and ROCm images.
# The ROCm base image also needs these (ffmpeg/libsndfile are not bundled).
set -euo pipefail

USER_UID="${USER_UID:-1000}"
USER_GID="${USER_GID:-1000}"

if ! command -v apt-get >/dev/null 2>&1; then
  echo "error: this scaffold expects a Debian/Ubuntu base image (apt-get not found)" >&2
  exit 1
fi

apt-get update
apt-get install -y --no-install-recommends \
  ca-certificates \
  curl \
  espeak-ng \
  ffmpeg \
  git \
  libgomp1 \
  libsndfile1 \
  sox \
  libsox-fmt-all \
  unzip
rm -rf /var/lib/apt/lists/*

# Reuse an existing group with this GID if the base image already defines one.
GROUP_NAME="$(getent group "${USER_GID}" | cut -d: -f1 || true)"
if [ -z "${GROUP_NAME}" ]; then
  groupadd --gid "${USER_GID}" dev
  GROUP_NAME=dev
fi

# Best-effort account creation: gives `whoami`, git, and shell prompts a name.
if ! getent passwd "${USER_UID}" >/dev/null 2>&1; then
  useradd --create-home --uid "${USER_UID}" --gid "${GROUP_NAME}" \
    --shell /bin/bash dev || true
fi

# Always normalise ownership of the paths the container writes to.
install -d -o "${USER_UID}" -g "${USER_GID}" \
  /workspace \
  /home/dev \
  /home/dev/.cache \
  /home/dev/.cache/huggingface \
  /home/dev/.jupyter
