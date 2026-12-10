# Troubleshooting

Common problems grouped by area. For first-time setup see [Install and deploy](install.md).

[Back to README](../README.md)

---

## Docker and containers

**`docker: command not found` or permission denied**
Start Docker and make sure your user can run it:

```bash
docker ps
```

If that fails with a permission error, add your user to the `docker` group and log out/in.

**`docker compose` is missing**
Expected. The Makefile uses plain `docker`; ignore the compose file.

**The container name does not match**
The CPU container is `diploma-jupyter`; the ROCm container is `diploma-jupyter-rocm`. Commands default to the CPU name. If only the GPU container is running:

```bash
make preprocess CONTAINER=diploma-jupyter-rocm
```

**Files are owned by root or cannot be written**
Rebuild the image so it uses your UID/GID:

```bash
make build
```

The Makefile passes `id -u` and `id -g` automatically.

**Port 8888 or 7860 is already in use**

```bash
make up JUPYTER_PORT=8890
make up DASHBOARD_PORT=7862
```

The dashboard inside the container stays on 7860; only the host mapping changes.

**Jupyter asks for a password**
Use the token from `make url`, or set `JUPYTER_TOKEN` in `.env`.

## Dashboard

**`make dashboard` says the container is not running**
Run `make up` (CPU development) or `make up-rocm` (ROCm development) first. For production, use `make prod-cpu`, `make prod-cuda` or `make prod-rocm`; those start their own container.

**The dashboard is slow on the first analysis**
Whisper is downloaded on first use (about 150 MB for `base.en`, 500 MB for `small.en`). In the development dashboard, the joblib detector downloads WavLM (about 360 MB) and the torch content encoder downloads MiniLM (about 80 MB) if their ONNX/JSON replacements are absent. Production uses local ONNX files. Wait once; later requests reuse the cache.

**The dashboard cannot download models**
Whisper is downloaded on first use. Production content assessment uses the local MiniLM ONNX encoder, and the developer joblib path may download WavLM/MiniLM. If the machine is offline, pre-download Whisper and mount `~/.cache/huggingface`, and copy the `models/` directory with the ONNX/JSON files.

**The authenticity panel says no model is loaded**
The development dashboard looks for `models/spoof_bundle.onnx` or `models/spoof_bundle.joblib`. The production dashboard requires the ONNX files. Create/copy them with:

```bash
make export-onnx
```

If you need to retrain first:

```bash
make train-final-wavlm SLICE=data/manifests/segments_corpus_matched.csv
make export-onnx
```

**Model import is rejected**
The importer accepts self-contained ONNX detectors only, with input `input_values`, output `score`, and a metadata JSON containing `feature`, `threshold`, `scale` and `sample_rate`. Use the Model tab's exported zip as the reference format.

**Model import warns about missing smoke clips**
The validator uses two short clips under `data/dashboard/`. They are not committed because they contain student audio. If both are missing, validation falls back to a synthetic tone and the warning is informational; the model can still be imported. Create `smoke_human.wav` and `smoke_clone.wav` for a human/clone smoke check.

**Content assessment says "No model answer supplied"**
Fill the instructor model answer in the Response tab, or add a preset to `configs/content.yaml`. An empty model answer skips content and renormalizes the remaining score weights.

**Key terms are reported as missing**
Key terms are matched as normalized phrases. Add spelling variants as aliases with `|`, for example `synthetic speech|cloned speech|AI-generated speech`.

**The fluency row says "gated; rubric used"**
The fluency classifier was not confident enough, so the rule-based fluency score is used instead. Adjust `model_gate` in `configs/rubric.yaml` if the gate is too strict.

**The PDF looks plain**
That is intentional: the report is designed to be readable and printable, not decorative.

## Dataset and pipeline

**`DATASET/` is missing**
Place the raw corpus at `./DATASET` with `AUDIO1/` and `AUDIO2/` subfolders, or set `DIPLOMA_DATA_DIR` to the folder that contains both. The folder is read-only from the pipeline's point of view.

**`FileNotFoundError` in a later stage**
Run the stages in order: inventory, qa, manifest, preprocess, transcribe, noise-bank, then the synthetic/slice stages. Later stages read manifests produced by earlier ones.

**Stereo files with one silent channel**
The pipeline detects and keeps the active channel per file. Do not convert the corpus to mono beforehand; that would discard the wrong channel in about half the files.

**Whisper returns empty or very short text**
Check `reports/transcripts_summary.json`. A low-confidence recording usually means sparse speech or a noisy file; the pipeline flags it rather than silently accepting it.

## Production images

**The production dashboard says no detector model**
`models/spoof_bundle.onnx` or `models/spoof_bundle.onnx.json` is missing. Create them in the development container with `make export-onnx`, or copy the whole `models/` directory from the training machine.

**Content assessment fails in production**
`models/minilm/model.onnx` or `models/minilm/tokenizer.json` is missing. Run `make export-content-onnx` in development. Production has no PyTorch or transformers, so it cannot fall back to the Hugging Face encoder.

**The fluency row is missing in production**
`models/fluency_bundle.json` is missing. Run `make export-fluency-json` in development. Production has no scikit-learn, so the joblib bundle is not used there.

**`sklearn`, `torch`, `transformers`, `jupyter` or `pytest` is absent in production**
That is intentional. The production images contain only the audio, ASR, ONNX, dashboard and report runtime. Use the development image for training and exports.

**`prod-cuda` fails with “could not select device driver”**
Install the NVIDIA Container Toolkit and verify `nvidia-smi` on the host and `docker run --gpus all ... nvidia-smi`. The CUDA image needs `--gpus all`; `make prod-cuda` adds it.

**The CUDA image runs on CPU instead of the GPU**
The image only requests `CUDAExecutionProvider` when `/dev/nvidia0` exists inside the container. Start it with `make prod-cuda` (which passes `--gpus all`), and confirm the host has a working NVIDIA driver. If the device is absent, the dashboard deliberately falls back to CPU. ONNX Runtime GPU is pinned to 1.19.2 because the CUDA 12.4/cuDNN 9 base is not compatible with newer CUDA 12.8/13 wheels.

**The CUDA build fails while installing Python 3.12**
The CUDA 12.4 base is Ubuntu 22.04. The build installs Python 3.12 from the deadsnakes PPA, which needs network access. Retry; or use the CPU production image.

**ROCm production ASR does not use the GPU**
That is intentional. faster-whisper/CTranslate2 has no ROCm backend, so ASR runs on CPU. The authenticity detector and content encoder do use the GPU through ONNX Runtime MIGraphX.

**The first ROCm analysis takes about a minute**
MIGraphX compiles the detector and content encoder for the GPU on first use. The compiled models are cached under `models/.migraphx_cache/`; later runs and restarts reuse them. Check the log for `Model Compile: Complete`. If you change models or see stale results, delete `models/.migraphx_cache/` and let it rebuild.

**ROCm production silently falls back to CPU**
Check that `/dev/kfd` and `/dev/dri` are available and that `make prod-rocm` started the container with them. The dashboard log should show the MIGraphX provider when it is active. If the GPU build fails, the detector still works on CPU.

**Port 7860 is already in use**
The development dashboard and production default to 7860. Use `make prod-cpu PROD_PORT=7862` or `make up DASHBOARD_PORT=7862`.

## GPU, ROCm and TTS

**GPU is not visible in the container**

```bash
ls /dev/kfd /dev/dri
docker exec diploma-jupyter-rocm python3 -c \
  "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Make sure your user is in the `video` and `render` groups. `make up-rocm` passes the host GIDs automatically.

**The first ROCm build is enormous**
The `rocm/pytorch` base image is tens of gigabytes. Later builds reuse the cache.

**`import TTS` fails after installing Coqui**
Use Coqui 0.26.2:

```bash
docker exec diploma-jupyter-rocm pip install "coqui-tts==0.26.2"
```

Newer versions require `torchcodec`, which is not compatible with the ROCm PyTorch build used here.

**XTTS asks for a license**
The first run prompts for the non-commercial CPML terms. Answer `y` once. The downloaded model is cached under `data/synthetic/xtts/tts_home`.

**`espeak-ng` is missing**
XTTS needs it for phonemisation:

```bash
docker exec -u root diploma-jupyter-rocm apt-get update
docker exec -u root diploma-jupyter-rocm apt-get install -y espeak-ng
```

**The clone run is extremely slow on CPU**
Use the ROCm container for `corpus-xtts`. The CPU image can run it but will take far longer.

## Disk, memory and rebuilds

**The project directory is very large**
`DATASET/`, `data/`, `models/*.onnx` and `reports/eval_*/scores.csv` account for most of it. They are excluded from git and from the Docker build context. Remove old generated data if you need space.

**`pip` times out during a build**
PyPI can be slow. Retry the build; the cached layers are reused. For a manual install:

```bash
docker exec diploma-jupyter-rocm pip install --timeout 120 --retries 5 <package>
```

**After changing requirements, the image is stale**
Rebuild:

```bash
make build
make build-rocm
```

**I want a clean rebuild**
`make clean` stops containers and removes caches. `make clean-images` removes the images. Your data and models on disk are not deleted.
