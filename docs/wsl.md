# Windows: WSL 2 setup and usage

This guide runs the project inside **WSL 2** on Windows. The supported minimal setup is:

- WSL 2 with Ubuntu;
- Docker Engine installed with `get-docker.sh`;
- `make` from apt.

Docker Desktop is **not required**.

If Docker Desktop is already installed, use its WSL integration instead of running `get-docker.sh`; do not install both Docker Desktop and Docker Engine in the same distribution.

The project then runs the same Linux containers as on a native Linux host. Keep the repository inside the WSL filesystem, not on `/mnt/c/...`; bind mounts and file access are much slower on Windows drives.

[Back to README](../README.md) | [Install and deploy](install.md)

---

## 1. Install WSL 2

Open **PowerShell as Administrator**:

```powershell
wsl --install -d Ubuntu-24.04
```

If WSL is already installed but outdated:

```powershell
wsl --update
wsl --set-default-version 2
```

Reboot if Windows asks. Launch **Ubuntu** from the Start menu and create your Linux username and password.

Check the version from PowerShell:

```powershell
wsl -l -v
```

The Ubuntu entry must show `VERSION 2`. If it shows `1`:

```powershell
wsl --set-version Ubuntu-24.04 2
```

## 2. Enable systemd

Docker Engine is a system service, so enable systemd inside WSL.

Inside Ubuntu:

```bash
sudo tee /etc/wsl.conf >/dev/null <<'EOF'
[boot]
systemd=true
EOF
```

Then from PowerShell:

```powershell
wsl --shutdown
```

Reopen Ubuntu. Verify:

```bash
systemctl is-system-running
```

`running` or `degraded` is fine; `offline` means systemd is not active.

## 3. Install base tools

Inside Ubuntu:

```bash
sudo apt update
sudo apt install -y make git curl ca-certificates
```

Check:

```bash
make --version
git --version
```

This is the minimum needed for the project. Python, Jupyter, PyTorch and the model toolchain live inside the containers, not in WSL.

## 4. Install Docker Engine

If you plan to use `scripts/install/windows.ps1 -InstallDeps`, it can install `make`, `git`, `curl` and Docker Engine inside WSL for you. Run the script from a **normal PowerShell window**: it uses `sudo` inside WSL, so it asks for your Linux/WSL password, not Windows UAC. Administrator PowerShell is only needed for the initial `wsl --install`. Otherwise, install them manually as follows.

Inside Ubuntu:

```bash
curl -fsSL https://get.docker.com | sudo sh
```

Allow your user to run Docker without `sudo`:

```bash
sudo usermod -aG docker "$USER"
```

Then close the WSL terminal and reopen it, or shut WSL down from PowerShell:

```powershell
wsl --shutdown
```

Reopen Ubuntu and verify:

```bash
docker run --rm hello-world
docker info
```

The `hello-world` container should print a success message. If Docker cannot connect to the daemon, check:

```bash
sudo systemctl status docker
```

### Optional memory limit

WSL uses a large share of Windows RAM by default. To cap it, create `C:\Users\<you>\.wslconfig` on Windows:

```ini
[wsl2]
memory=12GB
processors=8
swap=4GB
```

Then run `wsl --shutdown` from PowerShell. Use smaller values on a laptop; 8 GB is enough for the CPU production dashboard.

## 5. Get the project into WSL

Clone or copy the repository into the Linux home directory:

```bash
cd ~
git clone <repository-url> diploma
cd diploma
```

If the project is currently on a Windows drive, copy it instead of working from `/mnt/c`:

```bash
cp -r /mnt/c/Users/<you>/Desktop/diploma ~/diploma
cd ~/diploma
```

Set the line-ending policy once, so shell scripts and Makefiles do not get Windows `CRLF` endings:

```bash
git config --global core.autocrlf input
```

If a script already fails with `bad interpreter` or `\r`, convert it:

```bash
sudo apt install -y dos2unix
find . -type f \( -name '*.sh' -o -name 'Dockerfile*' -o -name 'Makefile' \) -print0 | xargs -0 dos2unix
```

## 6. Run the dashboard

You can build and start a container with the Windows installer script:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\install\windows.ps1 -Container prod-cpu -Start
```

To clone the project into WSL and install prerequisites in one go:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\install\windows.ps1 `
  -Clone -InstallDeps -Container prod-cpu -Start
```

By default the script uses the repository that contains `windows.ps1`. `-Clone` clones the default GitHub repository (`https://github.com/narr135/diplomaIITU.git`) into `$HOME/diploma` inside WSL, or reuses that directory if it is already a clone. Use `-RepoUrl` and `-InstallDir` to override them.

The script checks WSL, Docker Engine and `make`, then runs the Linux installer inside WSL. Use `-InstallDeps` to install `make`, `git`, `curl` and Docker Engine first, `-All` to build `dev-cpu`, `prod-cpu` and `prod-cuda`, and `-Check` to verify prerequisites without building. ROCm containers are not available under WSL.

Alternatively, run the commands manually.

For the production CPU dashboard:

```bash
cp .env.example .env
make build-prod-cpu
make prod-cpu PROD_PORT=7862
```

Open <http://localhost:7862> in the Windows browser. WSL forwards `localhost` ports automatically.

The production image needs the exported models in `./models`:

```bash
make export-onnx
make export-content-onnx
make export-fluency-json
```

Those commands run inside the development container, so build and start it once first:

```bash
make build
make up
make export-onnx
make export-content-onnx
make export-fluency-json
make down
```

Alternatively copy the `models/` directory from the training machine.

Stop the production dashboard:

```bash
make prod-down
```

For development with JupyterLab:

```bash
make build
make up
make url
```

JupyterLab runs on <http://localhost:8888/lab?token=diploma> by default.

### Ports in WSL

| Service | Default port |
|---|---|
| JupyterLab | `8888` |
| Development dashboard | `7860` |
| Production dashboard | `7860` (`PROD_PORT`) |

Use `PROD_PORT=7862` when the development dashboard is already using 7860:

```bash
make prod-cpu PROD_PORT=7862
```

## 7. GPU notes

### NVIDIA CUDA

WSL 2 can expose an NVIDIA GPU to Docker. Install the **Windows NVIDIA driver** (not a Linux display driver inside WSL), then verify inside Ubuntu:

```bash
nvidia-smi
```

If that works, install the NVIDIA Container Toolkit inside WSL:

```bash
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
  | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg

curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
  | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
  | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

sudo apt update
sudo apt install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

Verify:

```bash
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
```

Then the CUDA production image can run:

```bash
make build-prod-cuda
make prod-cuda
```

The image checks for `/dev/nvidia0` and falls back to CPU when the GPU is not exposed.

### AMD ROCm

The ROCm images assume a native Linux host with `/dev/kfd` and `/dev/dri`. AMD ROCm inside WSL 2 is not a supported path for this project. Use native Ubuntu for the ROCm development/production images, or use the CPU production image in WSL:

```bash
make build-prod-cpu
make prod-cpu
```

## 8. Stopping and cleanup

Stop the project containers:

```bash
make prod-down
make down
```

Stop WSL itself from PowerShell:

```powershell
wsl --shutdown
```

Remove old images if Windows disk usage grows:

```bash
docker system df
make clean-images
```

Docker images live inside the WSL virtual disk (`ext4.vhdx`). Removing images with `make clean-images` is the simplest way to reclaim space.

## 9. Troubleshooting

**`docker: command not found`**
The Docker install did not complete, or the shell was opened before installation. Reopen WSL and run `docker --version`.

**`permission denied while trying to connect to the Docker daemon socket`**
The user was added to the `docker` group but the session is old:

```bash
sudo usermod -aG docker "$USER"
```

Then `wsl --shutdown` from PowerShell and reopen Ubuntu.

**`System has not been booted with systemd`**
Repeat the `/etc/wsl.conf` step, run `wsl --shutdown`, and reopen Ubuntu.

**`make: command not found`**

```bash
sudo apt update
sudo apt install -y make
```

**The build or dashboard is very slow**
The project is probably on `/mnt/c/...`. Move it into the Linux home directory:

```bash
cp -r /mnt/c/Users/<you>/... ~/diploma
```

**`bad interpreter: /bin/bash^M` or `\r` errors**
Convert line endings as shown in section 5, and set `git config --global core.autocrlf input`.

**Port 7860 is already in use**

```bash
make prod-cpu PROD_PORT=7862
```

**`make prod-cuda` cannot find the GPU**
Install the NVIDIA Container Toolkit, verify `nvidia-smi` in WSL, and check that Docker was restarted after `nvidia-ctk runtime configure`.

**The WSL disk is full**
Check `docker system df` and `df -h /`. Remove old images and generated data:

```bash
make clean-images
```

**The Windows browser cannot open `localhost`**
Make sure the container is running (`docker ps`) and use the host port printed by the Makefile, for example <http://localhost:7862>. A VPN or corporate proxy can interfere with WSL localhost forwarding.
