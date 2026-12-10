# Speaking Feedback and Speech Authenticity

A diploma project that listens to a student's spoken English response and does two things:

1. **Speaking feedback** - measures pace, pauses, filler words, pitch, loudness and vocal stability, then produces a 0-100 report with practical recommendations.
2. **Authenticity check** - estimates whether the recording is a real human voice or synthetic/cloned speech.

Everything runs locally. The final detector runs on CPU, including a self-contained ONNX export. No audio or transcript is sent to a cloud service.

This README is written for group members who do not work with machine learning. You do not need to understand the models to run the dashboard or reproduce the results.

---

## Two ways to run

| Mode | Images | Approx size | Contains | Use |
|---|---|---|---|---|
| Development | `diploma-jupyter:cpu` 4.9 GB, `diploma-jupyter:rocm` 40 GB | JupyterLab, training tools, PyTorch, scikit-learn, pytest, full dependency set | Data preparation, cloning, training, model exports, tests, development dashboard |
| Production | `diploma-prod:cpu` 2.3 GB, `diploma-prod:cuda` 8.7 GB, `diploma-prod:rocm` 19 GB | Runtime only: audio analysis, ASR, ONNX Runtime, Gradio, report generation | Deploy the dashboard |

Production images do **not** include Jupyter, PyTorch, scikit-learn, transformers, pytest or training tools. The authenticity detector runs as ONNX; content assessment uses an ONNX MiniLM encoder and tokenizer; the fluency head uses a small JSON/numpy backend. The ROCm production image accelerates the detector and content encoder with MIGraphX; ASR stays on CPU because CTranslate2 has no ROCm backend.

## Quick start

The production CPU image is enough for the dashboard:

```bash
cp .env.example .env

# One-time: create the deployment models in the development container.
make build
make up
make export-onnx
make export-content-onnx
make export-fluency-json

# Build and run the production dashboard.
make build-prod-cpu
make prod-cpu
```

Open <http://localhost:7860>. Stop with `make prod-down`.

Optional platform install scripts for Linux, macOS and Windows/WSL 2 are described in [Install and deploy](docs/install.md#optional-install-scripts).

The production images mount `./models` from the host. If you already have the exported models, copy `models/` from the training machine and skip the development step.

## Documentation

| Guide | Contents |
|---|---|
| [Install and deploy](docs/install.md) | Requirements, development container, model exports, CPU/CUDA/ROCm production images, ports, shutdown |
| [Windows / WSL 2](docs/wsl.md) | WSL installation, Docker Engine via `get-docker.sh`, `make`, project location, GPU notes, cleanup |
| [Using the dashboard](docs/usage.md) | Tabs, score meaning, content assessment, CPU-laptop settings, offline detector CLI |
| [Data and pipeline](docs/pipeline.md) | What is and is not in git, corpus facts, full step-by-step pipeline |
| [Command reference](docs/commands.md) | Every supported `make` target and typical run time |
| [Results](docs/results.md) | EER numbers, per-batch results, reliability notes |
| [Troubleshooting](docs/troubleshooting.md) | Docker, dashboard, dataset, GPU and production issues |
| [Development](docs/development.md) | Repository layout, tests, privacy, conventions, licenses |

## Project at a glance

- **Corpus:** 107 recordings, 66 assigned speakers, about 7.39 hours (batches `AUDIO1` and `AUDIO2`).
- **Final detector:** frozen WavLM-base-plus embeddings with a linear head, exported to ONNX and Platt-calibrated.
- **Content assessment:** MiniLM sentence embeddings plus key-term coverage.
- **Overall score weights:** content 30, fluency 30, pace 15, vocal stability 15, loudness 10.

The score is **formative feedback**, not an official grade. The authenticity result is a research estimate, not proof of misconduct.

## License

The source code is provided for the diploma project. Third-party data and models keep their own licenses; see [Development](docs/development.md#license).
