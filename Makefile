SHELL := /bin/bash
.DEFAULT_GOAL := help

# Load local overrides (JUPYTER_TOKEN, JUPYTER_PORT, HF_CACHE, ...).
-include .env

PROJECT_DIR := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
HOST_UID := $(shell id -u)
HOST_GID := $(shell id -g)
RENDER_GID := $(shell getent group render 2>/dev/null | cut -d: -f3)
VIDEO_GID := $(shell getent group video 2>/dev/null | cut -d: -f3)

CPU_BASE ?= python:3.12-slim-bookworm
ROCM_BASE ?= rocm/pytorch:rocm10.1.0_ubuntu24.04_py3.12_pytorch_release_2.14.0

IMAGE ?= diploma-jupyter:cpu
ROCM_IMAGE ?= diploma-jupyter:rocm
CONTAINER ?= diploma-jupyter
ROCM_CONTAINER ?= diploma-jupyter-rocm

JUPYTER_PORT ?= 8888
DASHBOARD_PORT ?= 7860
JUPYTER_TOKEN ?= diploma
HF_CACHE ?= $(HOME)/.cache/huggingface
INSTALL_TTS ?= 0

# Dashboard CPU defaults. Override on the command line, e.g.
#   make dashboard ASR_MODEL=small.en ASR_BEAM=5
ASR_MODEL ?= base.en
ASR_BEAM ?= 1
ASR_THREADS ?= 0
TORCH_THREADS ?= 0

# Production dashboard images (no Jupyter, no training tools).
PROD_CPU_IMAGE ?= diploma-prod:cpu
PROD_CUDA_IMAGE ?= diploma-prod:cuda
PROD_ROCM_IMAGE ?= diploma-prod:rocm
PROD_PORT ?= 7860
PROD_MODELS ?= $(PROJECT_DIR)/models
CUDA_BASE ?= nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04
ROCM_PROD_BASE ?= rocm/dev-ubuntu-24.04:7.2.4

PROD_COMMON := -d --rm \
	-p $(PROD_PORT):7860 \
	-v $(PROD_MODELS):/workspace/models \
	-v $(HF_CACHE):/home/dev/.cache/huggingface \
	-e DIPLOMA_ROOT=/workspace \
	-e DIPLOMA_ASR_MODEL=$(ASR_MODEL) \
	-e DIPLOMA_ASR_BEAM=$(ASR_BEAM) \
	-e DIPLOMA_ASR_THREADS=$(ASR_THREADS)

# Synthetic manifests that exist on disk (slice A: piper, slice B: clean clones).
SYNTHETIC_MANIFESTS := $(wildcard data/manifests/segments_piper.csv) $(wildcard data/manifests/segments_xtts_clean.csv)

# Manifest under evaluation; override on the command line for the full corpus.
SLICE ?= data/manifests/segments_slice.csv
SLICE_STEM := $(basename $(notdir $(SLICE)))
EGEMAPS_FEATURES := data/features/egemaps_$(SLICE_STEM).parquet
LFCC_FEATURES := data/features/lfcc_$(SLICE_STEM).npz
WAVLM_FEATURES := data/features/wavlm_$(SLICE_STEM).parquet

GPU_FLAGS := --device=/dev/kfd --device=/dev/dri \
	$(if $(RENDER_GID),--group-add $(RENDER_GID),) \
	$(if $(VIDEO_GID),--group-add $(VIDEO_GID),) \
	--security-opt seccomp=unconfined --ipc=host

# Shared docker run flags (volume, env, shm).
RUN_FLAGS := \
	-p $(JUPYTER_PORT):8888 \
	-p $(DASHBOARD_PORT):7860 \
	-e JUPYTER_TOKEN=$(JUPYTER_TOKEN) \
	-e DIPLOMA_DATA_DIR=/workspace/DATASET \
	-e DIPLOMA_ROOT=/workspace \
	-v $(PROJECT_DIR):/workspace \
	-v $(HF_CACHE):/home/dev/.cache/huggingface \
	-w /workspace \
	--shm-size=8g

.PHONY: help build build-rocm build-prod-cpu build-prod-cuda build-prod-rocm prepare up up-rocm prod-cpu prod-cuda prod-rocm prod-down prod-logs down logs shell url inventory qa manifest preprocess transcribe transcripts-summary piper piper-matched xtts noise-bank corpus-xtts slice slice-corpus slice-corpus-clean audit features features-wavlm eval eval-wavlm train-final train-final-wavlm export-onnx export-content-onnx export-fluency-json fluency-data fluency-train corpus-eval clean-ablation summary batch-summary dashboard dashboard-fast predict checkpoints test lint fmt clean clean-images

help: ## Show this help
	@awk 'BEGIN {FS = ":.*##"; printf "\nUsage: make <target>\n\n"} \
	  /^[a-zA-Z0-9_-]+:.*##/ {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)
	@printf "\nJupyterLab: http://localhost:%s/lab?token=%s\n\n" "$(JUPYTER_PORT)" "$(JUPYTER_TOKEN)"

build: ## Build the CPU dev image (Jupyter + full toolchain)
	docker build -f Dockerfile -t $(IMAGE) \
		--build-arg BASE_IMAGE=$(CPU_BASE) \
		--build-arg UID=$(HOST_UID) \
		--build-arg GID=$(HOST_GID) \
		--build-arg INSTALL_TORCH=1 \
		--build-arg INSTALL_TTS=$(INSTALL_TTS) \
		.

build-rocm: ## Build the ROCm dev image (Jupyter + full toolchain)
	docker build -f Dockerfile -t $(ROCM_IMAGE) \
		--build-arg BASE_IMAGE=$(ROCM_BASE) \
		--build-arg UID=$(HOST_UID) \
		--build-arg GID=$(HOST_GID) \
		--build-arg INSTALL_TORCH=0 \
		--build-arg INSTALL_TTS=$(INSTALL_TTS) \
		.

build-prod-cpu: ## Build the lean CPU production dashboard image
	docker build -f Dockerfile.prod -t $(PROD_CPU_IMAGE) \
		--build-arg BASE_IMAGE=$(CPU_BASE) \
		--build-arg UID=$(HOST_UID) \
		--build-arg GID=$(HOST_GID) \
		--build-arg ORT_PACKAGE=onnxruntime \
		.

build-prod-cuda: ## Build the lean CUDA 12.4 production dashboard image
	docker build -f Dockerfile.prod -t $(PROD_CUDA_IMAGE) \
		--build-arg BASE_IMAGE=$(CUDA_BASE) \
		--build-arg UID=$(HOST_UID) \
		--build-arg GID=$(HOST_GID) \
		--build-arg ORT_PACKAGE=onnxruntime-gpu==1.19.2 \
		.

build-prod-rocm: ## Build the lean ROCm production dashboard image (GPU detector/content)
	docker build -f Dockerfile.prod -t $(PROD_ROCM_IMAGE) \
		--build-arg BASE_IMAGE=$(ROCM_PROD_BASE) \
		--build-arg UID=$(HOST_UID) \
		--build-arg GID=$(HOST_GID) \
		--build-arg ORT_PACKAGE=onnxruntime-migraphx==1.27.1 \
		--build-arg INSTALL_MIGRAPHX=1 \
		.

prod-cpu: prepare ## Run the CPU production dashboard on http://localhost:$(PROD_PORT)
	@docker rm -f diploma-prod-cpu >/dev/null 2>&1 || true
	docker run $(PROD_COMMON) --name diploma-prod-cpu -e DIPLOMA_DEVICE=cpu $(PROD_CPU_IMAGE)
	@echo "dashboard: http://localhost:$(PROD_PORT)"

prod-cuda: prepare ## Run the CUDA production dashboard (requires NVIDIA toolkit)
	@docker rm -f diploma-prod-cuda >/dev/null 2>&1 || true
	docker run $(PROD_COMMON) --name diploma-prod-cuda --gpus all -e DIPLOMA_DEVICE=cuda $(PROD_CUDA_IMAGE)
	@echo "dashboard: http://localhost:$(PROD_PORT)"

prod-rocm: prepare ## Run the ROCm production dashboard (GPU detector/content, CPU ASR)
	@docker rm -f diploma-prod-rocm >/dev/null 2>&1 || true
	docker run $(PROD_COMMON) --name diploma-prod-rocm $(GPU_FLAGS) \
		-e DIPLOMA_DEVICE=rocm \
		-e DIPLOMA_ASR_DEVICE=cpu \
		-e DIPLOMA_ORT_CACHE=/workspace/models/.migraphx_cache \
		-e MIOPEN_USER_DB_PATH=/tmp/miopen \
		-e MIOPEN_CUSTOM_CACHE_DIR=/tmp/miopen \
		$(PROD_ROCM_IMAGE)
	@echo "dashboard: http://localhost:$(PROD_PORT)"

prod-down: ## Stop and remove all production dashboard containers
	@docker rm -f diploma-prod-cpu diploma-prod-cuda diploma-prod-rocm >/dev/null 2>&1 || true

prod-logs: ## Follow production dashboard logs (PROD_CONTAINER=...)
	docker logs -f $(or $(PROD_CONTAINER),diploma-prod-cpu)

prepare:
	@mkdir -p "$(HF_CACHE)"

up: prepare ## Start JupyterLab (CPU) in the background
	@docker rm -f $(CONTAINER) >/dev/null 2>&1 || true
	@docker run -d --rm --name $(CONTAINER) $(RUN_FLAGS) $(IMAGE) >/dev/null
	@sleep 2
	@$(MAKE) --no-print-directory url

up-rocm: prepare ## Start JupyterLab (ROCm/GPU) in the background
	@docker rm -f $(ROCM_CONTAINER) >/dev/null 2>&1 || true
	@docker run -d --rm --name $(ROCM_CONTAINER) $(GPU_FLAGS) $(RUN_FLAGS) $(ROCM_IMAGE) >/dev/null
	@sleep 2
	@$(MAKE) --no-print-directory url

url: ## Print the JupyterLab URL/token
	@echo "JupyterLab: http://localhost:$(JUPYTER_PORT)/lab?token=$(JUPYTER_TOKEN)"

down: ## Stop and remove the dev container(s)
	@docker rm -f $(CONTAINER) $(ROCM_CONTAINER) >/dev/null 2>&1 || true

logs: ## Follow container logs (CONTAINER=... to pick one)
	docker logs -f $(CONTAINER)

shell: ## Open a bash shell in the running container
	docker exec -it $(CONTAINER) bash

inventory: ## Probe DATASET and write raw manifest + report
	docker exec $(CONTAINER) python3 -m scripts.inventory_dataset

qa: ## Per-file audio QA (channels, levels, silence)
	docker exec $(CONTAINER) python3 -m scripts.qa_audio

manifest: ## Canonical human.csv + speaker-disjoint folds
	docker exec $(CONTAINER) python3 -m scripts.build_human_manifest

preprocess: ## 16 kHz normalisation, VAD, segment index
	docker exec $(CONTAINER) python3 -m src.preprocess.pipeline

transcribe: ## faster-whisper transcripts (override MODEL=...)
	docker exec $(CONTAINER) python3 -m scripts.transcribe --model $(or $(MODEL),small.en)

transcripts-summary: ## Freeze-check the M2 transcripts
	docker exec $(CONTAINER) python3 -m scripts.summarize_transcripts

piper: ## Generate Piper spoof segments (slice A negatives)
	docker exec $(CONTAINER) python3 -m scripts.make_piper_spoof --download

piper-matched: ## Generate channel-matched Piper spoof segments
	docker exec $(CONTAINER) python3 -m scripts.make_piper_spoof --condition matched --download

xtts: ## Generate XTTS-v2 student clones (slice B, matched negatives)
	docker exec $(CONTAINER) python3 -m scripts.make_xtts_spoof

noise-bank: ## Build the room-tone noise bank from human recordings
	docker exec $(CONTAINER) python3 -m scripts.build_noise_bank

corpus-xtts: ## Clone every speaker into clean + matched conditions
	docker exec $(CONTAINER) python3 -m scripts.make_xtts_spoof --speakers all --max-chars 2000 --condition both

slice: ## Build the thin evaluation slice (human + clean synthetic) and audit it
	docker exec $(CONTAINER) python3 -m scripts.build_slice --synthetic $(SYNTHETIC_MANIFESTS) --max-human-per-speaker 10 --max-synthetic-per-recording 10
	docker exec $(CONTAINER) python3 -m scripts.audit_slice

slice-corpus: ## Build the full corpus slice: human + matched clones + capped Piper
	docker exec $(CONTAINER) python3 -m scripts.build_slice --human data/manifests/segments_human.csv --synthetic data/manifests/segments_xtts_matched.csv data/manifests/segments_piper_matched.csv --output data/manifests/segments_corpus_matched.csv --max-human-per-speaker 0 --max-synthetic-per-recording 0 10
	docker exec $(CONTAINER) python3 -m scripts.audit_slice --manifest data/manifests/segments_corpus_matched.csv --output reports/audit_corpus_matched.json

slice-corpus-clean: ## Ablation slice: human + clean clones + capped clean Piper
	docker exec $(CONTAINER) python3 -m scripts.build_slice --human data/manifests/segments_human.csv --synthetic data/manifests/segments_xtts_clean.csv data/manifests/segments_piper.csv --output data/manifests/segments_corpus_clean.csv --max-human-per-speaker 0 --max-synthetic-per-recording 0 10
	docker exec $(CONTAINER) python3 -m scripts.audit_slice --manifest data/manifests/segments_corpus_clean.csv --output reports/audit_corpus_clean.json

audit: ## Audit the slice manifest for leakage/label/path errors
	docker exec $(CONTAINER) python3 -m scripts.audit_slice --manifest $(SLICE)

features: ## Extract eGeMAPS + LFCC for $(SLICE)
	docker exec $(CONTAINER) python3 -m scripts.extract_features --manifest $(SLICE) --feature egemaps --force
	docker exec $(CONTAINER) python3 -m scripts.extract_features --manifest $(SLICE) --feature lfcc --force

features-wavlm: ## Frozen WavLM embeddings for $(SLICE)
	docker exec $(CONTAINER) python3 -m scripts.extract_wavlm --manifest $(SLICE) --force

eval: ## Score SVM + GMM on $(SLICE), speaker_cv + LOGO
	docker exec $(CONTAINER) python3 -m src.eval.run --manifest $(SLICE) --features $(EGEMAPS_FEATURES) --model svm
	docker exec $(CONTAINER) python3 -m src.eval.run --manifest $(SLICE) --features $(LFCC_FEATURES) --model gmm
	docker exec $(CONTAINER) python3 -m src.eval.run --manifest $(SLICE) --features $(EGEMAPS_FEATURES) --model svm --protocol logo
	docker exec $(CONTAINER) python3 -m src.eval.run --manifest $(SLICE) --features $(LFCC_FEATURES) --model gmm --protocol logo

eval-wavlm: ## Linear head on WavLM embeddings, speaker_cv + LOGO
	docker exec $(CONTAINER) python3 -m src.eval.run --manifest $(SLICE) --features $(WAVLM_FEATURES) --model linear
	docker exec $(CONTAINER) python3 -m src.eval.run --manifest $(SLICE) --features $(WAVLM_FEATURES) --model linear --protocol logo

summary: ## Aggregate all evaluation reports into reports/summary.csv
	docker exec $(CONTAINER) python3 -m scripts.summarize_evaluations

batch-summary: ## Per-batch (AUDIO1/AUDIO2) EER breakdown
	docker exec $(CONTAINER) python3 -m scripts.summarize_batches

train-final: ## Fit + save the SVM/eGeMAPS detector bundle for the dashboard
	docker exec $(CONTAINER) python3 -m scripts.train_final --manifest $(SLICE) --features $(EGEMAPS_FEATURES) --model svm --feature egemaps

train-final-wavlm: ## Fit + save the WavLM/linear detector bundle for the dashboard
	docker exec $(CONTAINER) python3 -m scripts.train_final --manifest $(SLICE) --features $(WAVLM_FEATURES) --model linear --feature wavlm

export-onnx: ## Export the final detector bundle to ONNX and verify parity
	docker exec $(CONTAINER) python3 -m scripts.export_onnx

export-content-onnx: ## Export MiniLM + tokenizer for lean production
	docker exec $(CONTAINER) python3 -m scripts.export_content_onnx

export-fluency-json: ## Export the fluency head to a scikit-learn-free JSON bundle
	docker exec $(CONTAINER) python3 -m scripts.export_fluency_json

fluency-data: ## Build Speechocean762 fluency features
	docker exec $(CONTAINER) python3 -m scripts.build_fluency_dataset --workers 8

fluency-train: ## Train the fluency low/medium/high head
	docker exec $(CONTAINER) python3 -m scripts.train_fluency

corpus-eval: ## Slice + features + all evals + summary for the matched corpus
	bash scripts/run_corpus_eval.sh

clean-ablation: ## Matched-vs-clean channel ablation (SVM + GMM)
	bash scripts/run_clean_ablation.sh

dashboard: ## Launch the Gradio dashboard on http://localhost:$(DASHBOARD_PORT)
	docker exec \
		-e DIPLOMA_ASR_MODEL=$(ASR_MODEL) \
		-e DIPLOMA_ASR_BEAM=$(ASR_BEAM) \
		-e DIPLOMA_ASR_THREADS=$(ASR_THREADS) \
		-e DIPLOMA_TORCH_THREADS=$(TORCH_THREADS) \
		$(CONTAINER) python3 -m src.dashboard.app

dashboard-fast: ## Fastest dashboard preset (tiny.en, greedy, 4 threads)
	$(MAKE) --no-print-directory dashboard ASR_MODEL=tiny.en ASR_BEAM=1 ASR_THREADS=4

predict: ## Score one WAV with the offline detector (INPUT=path)
	docker exec $(CONTAINER) python3 -m scripts.predict --input $(INPUT)

checkpoints: ## Verify pinned pretrained checkpoint hashes
	docker exec $(CONTAINER) python3 scripts/verify_checkpoints.py

test: ## Run the test suite inside the container
	docker exec $(CONTAINER) pytest -q

lint: ## Ruff check
	docker exec $(CONTAINER) ruff check src scripts tests

fmt: ## Format with black
	docker exec $(CONTAINER) black src scripts tests

clean: down prod-down ## Stop containers and remove generated caches
	@rm -rf .pytest_cache .ruff_cache .mypy_cache
	@find . -type d -name __pycache__ -not -path './DATASET/*' -prune -exec rm -rf {} + 2>/dev/null || true

clean-images: ## Remove the built images (dev + production)
	@docker rmi -f $(IMAGE) $(ROCM_IMAGE) $(PROD_CPU_IMAGE) $(PROD_CUDA_IMAGE) $(PROD_ROCM_IMAGE) >/dev/null 2>&1 || true
