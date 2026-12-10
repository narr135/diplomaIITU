# Install and deploy

This guide covers the development container, deployment-model preparation, the three production images, ports and shutdown. For dashboard behaviour see [Using the dashboard](usage.md).

[Back to README](../README.md)

---

## What you need

| Requirement | Notes |
|---|---|
| Linux | Tested on this machine; macOS should work with Docker Desktop. Windows uses WSL 2; see [Windows: WSL 2](wsl.md) |
| Docker | Version 24 or newer; the `docker compose` plugin is not required |
| Make | The supported entry point for every command |
| Raw corpus | `DATASET/AUDIO1` and `DATASET/AUDIO2` (or set `DIPLOMA_DATA_DIR`); only for training/evaluation, not needed to run the production dashboard |
| NVIDIA GPU (optional) | For the CUDA production image; requires the NVIDIA Container Toolkit |
| ROCm GPU (optional) | For the ROCm development image and the ROCm production image; requires a working ROCm driver |

The production CPU image is enough for the dashboard. The CUDA production image uses the GPU for Whisper/CT2, content embeddings and ONNX Runtime when available, and falls back to CPU. The ROCm production image uses the GPU for the authenticity detector and content embeddings through ONNX Runtime MIGraphX; faster-whisper/CTranslate2 has no ROCm backend, so ASR stays on CPU. The ROCm development image is the training/cloning container.

## Optional: install scripts

The same container builds can be run with the platform scripts in `scripts/install/`. By default they check Docker and `make`, create `.env` if needed, and build the selected images. Pass `--install-deps` (or `-InstallDeps` on Windows) to install missing prerequisites first. Models are still prepared separately.

| Platform | Script | Available containers |
|---|---|---|
| Linux | `scripts/install/linux.sh` | `dev-cpu`, `dev-rocm`, `prod-cpu`, `prod-cuda`, `prod-rocm` |
| macOS | `scripts/install/macos.sh` | `dev-cpu`, `prod-cpu` (no CUDA/ROCm in Linux containers) |
| Windows / WSL 2 | `scripts/install/windows.ps1` | `dev-cpu`, `prod-cpu`, `prod-cuda` (ROCm needs native Linux) |

```bash
# Linux: build, install prerequisites first, or only check
bash scripts/install/linux.sh prod-cpu
bash scripts/install/linux.sh --install-deps prod-cpu --start
bash scripts/install/linux.sh --check

# macOS
bash scripts/install/macos.sh prod-cpu --start
bash scripts/install/macos.sh --install-deps prod-cpu --start

# Windows PowerShell, from the repository root
powershell -ExecutionPolicy Bypass -File .\scripts\install\windows.ps1 -Container prod-cpu -Start
powershell -ExecutionPolicy Bypass -File .\scripts\install\windows.ps1 -InstallDeps -Container prod-cpu
powershell -ExecutionPolicy Bypass -File .\scripts\install\windows.ps1 -Clone -InstallDeps -Container prod-cpu -Start
```

On Linux and WSL, `--install-deps` uses apt/dnf/pacman for `make`, `git` and `curl`, then installs Docker Engine with `get-docker.sh` and adds your user to the `docker` group. Docker group changes usually require `wsl --shutdown` or a logout before they apply.

Run the scripts as your normal user, not as root:

- **Linux:** the script calls `sudo` and asks for your user password.
- **Windows / WSL:** run it from a normal PowerShell window. `-InstallDeps` calls `sudo` *inside WSL*, so it asks for your Linux/WSL password, not Windows UAC. Windows Administrator mode is only needed for the initial `wsl --install`.
- **macOS:** do not run the script with `sudo`. Xcode Command Line Tools and the Homebrew Docker Desktop cask may ask for admin confirmation themselves.

On macOS, `--install-deps` requests Xcode Command Line Tools and installs Docker Desktop with Homebrew when Homebrew is available; otherwise it prints the download link. You may need to open Docker Desktop once.

`--all` builds every image supported on that platform and can use a lot of disk. `--start` is limited to one container so dashboards do not compete for the same port. Use `--check` to verify prerequisites and GPU availability without building. Models are still prepared separately, as described in Step 2.

---

## Step 1: development container

Use the development image once to prepare models, and for any training or cloning.

```bash
cp .env.example .env

# CPU development image (Jupyter + training tools)
make build
make up

# or ROCm development image
make build-rocm
make up-rocm
```

The JupyterLab URL is printed by `make url` (default <http://localhost:8888/lab?token=diploma>).

The ROCm development image uses the GPU for WavLM feature extraction and XTTS cloning when the container sees `/dev/kfd` and `/dev/dri`; `make up-rocm` passes them. If no GPU is available, the training and cloning scripts fall back to CPU automatically. Set `DIPLOMA_DEVICE=cpu` to force CPU explicitly.

The development dashboard is optional:

```bash
make dashboard                                  # CPU dev container
make dashboard CONTAINER=diploma-jupyter-rocm   # ROCm dev container
```

The commands target `diploma-jupyter` by default. If only the ROCm container is running, pass `CONTAINER=diploma-jupyter-rocm` to commands that use `docker exec`:

```bash
make qa CONTAINER=diploma-jupyter-rocm
```

The development image is not the deployment image. It contains Jupyter, PyTorch, scikit-learn and the training tools.

## Step 2: prepare deployment models

The production images mount `./models` from the host. They need:

```text
models/spoof_bundle.onnx
models/spoof_bundle.onnx.json
models/fluency_bundle.json
models/minilm/model.onnx
models/minilm/tokenizer.json
```

Create them once in the development container:

```bash
make export-onnx          # detector: PyTorch bundle -> ONNX + calibration
make export-content-onnx  # MiniLM sentence encoder + tokenizer
make export-fluency-json  # fluency head without scikit-learn
```

Or copy the whole `models/` directory from the training machine. Verify:

```bash
ls models/spoof_bundle.onnx models/spoof_bundle.onnx.json \
   models/fluency_bundle.json models/minilm/model.onnx
```

The first export downloads WavLM/MiniLM once. If you skip the content or fluency export, production loses content assessment or the fluency head.

## Step 3: production dashboard

Production images bake the code and configs but mount `./models`; they contain no Jupyter, PyTorch, scikit-learn, transformers, pytest or training tools.

### CPU production

```bash
make build-prod-cpu
make prod-cpu
```

Open <http://localhost:7860>. Follow logs with `make prod-logs PROD_CONTAINER=diploma-prod-cpu`. Stop with `make prod-down`.

### CUDA production

Requires an NVIDIA GPU, a recent driver, and the NVIDIA Container Toolkit (`nvidia-smi` should work, and Docker must support `--gpus all`).

```bash
make build-prod-cuda
make prod-cuda
```

The CUDA image is based on CUDA 12.4 + cuDNN 9 (Ubuntu 22.04 with Python 3.12 from deadsnakes). ONNX Runtime GPU is pinned to 1.19.2, the CUDA 12.x/cuDNN 9 build that matches this base; newer PyPI wheels require CUDA 12.8 or 13. Whisper/CTranslate2, content embeddings and ONNX Runtime use the GPU when available and fall back to CPU.

### ROCm production

```bash
make build-prod-rocm
make prod-rocm
```

The ROCm production image uses ONNX Runtime's MIGraphX provider for the detector and content encoder. It accelerates the GPU-heavy scoring steps; ASR stays on CPU because CTranslate2 has no ROCm backend. If the GPU or provider is unavailable, ONNX Runtime falls back to CPU. The first analysis compiles both ONNX graphs for the GPU and can take about a minute; the results are cached under `models/.migraphx_cache/` for later restarts. The image is pinned to ROCm 7.2.4 to match the ONNX Runtime MIGraphX wheel.

### Production model updates

The `./models` directory is mounted, so replacing models does not require rebuilding the image. Restart the production container after changing the active model:

```bash
make prod-down
make prod-cpu          # or prod-cuda / prod-rocm
```

Model imports made in the Model tab are written to `./models/imported` on the host.

### Ports

Development JupyterLab uses `JUPYTER_PORT` (default 8888):

```bash
make up JUPYTER_PORT=8890
```

The development dashboard uses `DASHBOARD_PORT` (default 7860). Production uses `PROD_PORT` (default 7860). Do not run both on 7860 at the same time:

```bash
make prod-cpu PROD_PORT=7862
```

The same `PROD_PORT` applies to `prod-cuda` and `prod-rocm`.

---

## Stopping the dashboard and container

### Development container

`make dashboard` runs in the foreground. Press `Ctrl+C` in that terminal to stop the dashboard.

Then stop and remove the development containers:

```bash
make down
```

`make down` removes both `diploma-jupyter` (CPU) and `diploma-jupyter-rocm` (ROCm) if they exist.

If the development dashboard was started in the background:

```bash
docker exec diploma-jupyter pkill -f 'src.dashboard.app'
docker exec diploma-jupyter-rocm pkill -f 'src.dashboard.app'
make down
```

### Production container

```bash
make prod-down
```

This removes `diploma-prod-cpu`, `diploma-prod-cuda` and `diploma-prod-rocm`.

Individually:

```bash
docker rm -f diploma-prod-cpu
docker rm -f diploma-prod-cuda
docker rm -f diploma-prod-rocm
```

The production containers are started with `--rm`, so removing them stops the dashboard.

### Dedicated CPU dashboard container

Some laptops use a separately named CPU dashboard container. Remove it with:

```bash
docker rm -f diploma-dashboard-cpu
```

Check what is still running:

```bash
docker ps
```

Your data, models and reports are stored on the host and are not deleted by stopping or removing the containers.

### Cleanup commands

| Command | Effect |
|---|---|
| `make down` | Stop and remove the development containers |
| `make prod-down` | Stop and remove the production containers |
| `docker rm -f diploma-dashboard-cpu` | Remove the dedicated CPU dashboard container |
| `make clean` | Stop all containers and remove Python caches |
| `make clean-images` | Remove the development and production images |
