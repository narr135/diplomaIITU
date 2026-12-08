# syntax=docker/dockerfile:1.7
#
# Single-image definition used for both CPU and ROCm builds.
#
#   CPU:  make build       -> BASE_IMAGE=python:3.12-slim-bookworm, installs CPU torch
#   GPU:  make build-rocm  -> BASE_IMAGE=rocm/pytorch:... , reuses the bundled ROCm torch
#
ARG BASE_IMAGE=python:3.12-slim-bookworm

FROM ${BASE_IMAGE}

ARG UID=1000
ARG GID=1000
ARG INSTALL_TORCH=1
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
ARG INSTALL_TTS=0

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/workspace \
    HF_HOME=/home/dev/.cache/huggingface \
    TOKENIZERS_PARALLELISM=false

COPY docker/install-system.sh /tmp/install-system.sh
RUN USER_UID="${UID}" USER_GID="${GID}" bash /tmp/install-system.sh \
    && rm -f /tmp/install-system.sh

COPY requirements/ /tmp/requirements/
RUN python3 -m pip install --ignore-installed --upgrade pip setuptools wheel \
    && if [ "${INSTALL_TORCH}" = "1" ]; then \
         python3 -m pip install torch --index-url "${TORCH_INDEX_URL}"; \
       fi \
    && python3 -m pip install \
         -r /tmp/requirements/base.txt \
         -r /tmp/requirements/audio.txt \
         -r /tmp/requirements/ml.txt \
         -r /tmp/requirements/export.txt \
         -r /tmp/requirements/app.txt \
         -r /tmp/requirements/dev.txt \
    && if [ "${INSTALL_TTS}" = "1" ]; then \
         python3 -m pip install -r /tmp/requirements/tts.txt; \
       fi \
    && rm -rf /tmp/requirements

COPY docker/entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod 0755 /usr/local/bin/entrypoint.sh

ENV HOME=/home/dev
# Numeric user keeps bind-mounted file ownership aligned with the host even if
# the base image already has a uid 1000 account.
USER ${UID}:${GID}

WORKDIR /workspace
EXPOSE 8888

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
