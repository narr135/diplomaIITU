#!/usr/bin/env bash
# Shared installer for the development and production containers.
# Use scripts/install/linux.sh, scripts/install/macos.sh or
# scripts/install/windows.ps1 rather than calling this file directly.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$ROOT"

PLATFORM="${DIPLOMA_INSTALL_PLATFORM:-}"
if [ -z "$PLATFORM" ]; then
  case "$(uname -s)" in
    Darwin) PLATFORM=macos ;;
    *)
      if grep -qi microsoft /proc/version 2>/dev/null; then
        PLATFORM=wsl
      else
        PLATFORM=linux
      fi
      ;;
  esac
fi

case "$PLATFORM" in
  linux)  ALL_CONTAINERS=(dev-cpu dev-rocm prod-cpu prod-cuda prod-rocm) ;;
  wsl)    ALL_CONTAINERS=(dev-cpu prod-cpu prod-cuda) ;;
  macos)  ALL_CONTAINERS=(dev-cpu prod-cpu) ;;
  *)      echo "error: unknown platform: $PLATFORM" >&2; exit 1 ;;
esac

START=0
CHECK=0
ALL=0
INSTALL_DEPS=0
CONTAINERS=()
PROG="${DIPLOMA_INSTALL_NAME:-$0}"

usage() {
  cat <<EOF
Usage: $PROG [options] [container ...]

Containers:
  dev-cpu     Development image with JupyterLab and training tools
  dev-rocm    Development image on ROCm (Linux only)
  prod-cpu    Lean CPU production dashboard
  prod-cuda   Lean CUDA production dashboard
  prod-rocm   Lean ROCm production dashboard (Linux only)

Options:
  --all       Build every container supported on this platform
  --start     Start the selected container (exactly one container)
  --check     Check prerequisites and GPU availability; do not build
  --install-deps
              Install Docker and make first (Linux: apt/dnf/pacman + get-docker.sh;
              macOS: Xcode Command Line Tools + Homebrew Docker Desktop)
  -h, --help  Show this help

Platform: $PLATFORM
Supported here: ${ALL_CONTAINERS[*]}

Examples:
  bash scripts/install/linux.sh prod-cpu
  bash scripts/install/linux.sh prod-cpu --start
  bash scripts/install/linux.sh --all
  bash scripts/install/macos.sh prod-cpu --start
  powershell -File scripts/install/windows.ps1 -Container prod-cpu -Start
EOF
}

fail() {
  printf 'error: %s\n' "$*" >&2
  exit 1
}

warn() {
  printf 'warning: %s\n' "$*" >&2
}

contains() {
  local needle="$1"
  shift
  local item
  for item in "$@"; do
    [ "$item" = "$needle" ] && return 0
  done
  return 1
}

has_nvidia() {
  command -v nvidia-smi >/dev/null 2>&1
}

has_rocm() {
  [ -e /dev/kfd ] && [ -d /dev/dri ]
}

run_root() {
  if [ "$(id -u)" -eq 0 ]; then
    "$@"
  else
    sudo "$@"
  fi
}

install_deps_linux() {
  printf '[install] Installing Linux dependencies\n'
  if command -v apt-get >/dev/null 2>&1; then
    run_root apt-get update
    run_root apt-get install -y make git curl ca-certificates
  elif command -v dnf >/dev/null 2>&1; then
    run_root dnf install -y make git curl ca-certificates
  elif command -v pacman >/dev/null 2>&1; then
    run_root pacman -Sy --noconfirm make git curl ca-certificates
  else
    fail "No supported package manager found. Install make, git and curl manually."
  fi

  if ! command -v docker >/dev/null 2>&1; then
    printf '[install] Installing Docker Engine with get-docker.sh\n'
    if [ "$(id -u)" -eq 0 ]; then
      curl -fsSL https://get.docker.com | sh
    else
      curl -fsSL https://get.docker.com | sudo sh
    fi
  fi

  if [ "$(id -u)" -ne 0 ] && getent group docker >/dev/null 2>&1; then
    run_root usermod -aG docker "$USER"
    printf '[install] Ensured %s is in the docker group\n' "$USER"
  fi

  if command -v systemctl >/dev/null 2>&1; then
    run_root systemctl enable --now docker >/dev/null 2>&1 || \
      warn "Could not start Docker with systemctl; start it manually."
  fi

  if ! docker info >/dev/null 2>&1; then
    warn "Docker is installed, but this shell cannot use it yet."
    warn "Restart WSL or log out/in, then rerun without --install-deps."
  fi
}

install_deps_macos() {
  printf '[install] Installing macOS dependencies\n'
  if ! xcode-select -p >/dev/null 2>&1; then
    printf '[install] Requesting Xcode Command Line Tools (make, git, curl)\n'
    xcode-select --install || true
    warn "Finish the Xcode Command Line Tools installer, then rerun without --install-deps."
  fi

  if ! command -v docker >/dev/null 2>&1; then
    if command -v brew >/dev/null 2>&1; then
      printf '[install] Installing Docker Desktop with Homebrew\n'
      brew install --cask docker || fail "Homebrew could not install Docker Desktop."
    else
      fail "Docker Desktop is not installed. Install it from https://www.docker.com/products/docker-desktop/ or install Homebrew."
    fi
  fi

  if ! docker info >/dev/null 2>&1; then
    warn "Docker Desktop is installed but not running. Open it, then rerun without --install-deps."
  fi
}

install_deps() {
  case "$PLATFORM" in
    linux|wsl) install_deps_linux ;;
    macos) install_deps_macos ;;
    *) fail "unsupported platform: $PLATFORM" ;;
  esac
}

check_prereqs() {
  command -v docker >/dev/null 2>&1 || fail "Docker not found. Install Docker first; see docs/install.md or docs/wsl.md."
  command -v make >/dev/null 2>&1 || fail "make not found. Install it first; see docs/install.md or docs/wsl.md."
  docker info >/dev/null 2>&1 || fail "Docker is installed but the daemon is not reachable. Start Docker and retry."
}

container_gpu() {
  case "$1" in
    dev-rocm|prod-rocm) echo rocm ;;
    prod-cuda) echo cuda ;;
    *) echo none ;;
  esac
}

require_gpu() {
  local container="$1"
  local gpu
  gpu="$(container_gpu "$container")"
  case "$gpu" in
    rocm)
      has_rocm || fail "$container needs /dev/kfd and /dev/dri. Use a native Linux ROCm host, or start a CPU container instead."
      ;;
    cuda)
      has_nvidia || fail "$container needs an NVIDIA GPU and driver. Install the NVIDIA Container Toolkit, or start diploma-prod:cpu instead."
      ;;
  esac
}

build_container() {
  local container="$1"
  printf '\n[install] Building %s\n' "$container"
  case "$container" in
    dev-cpu) make build ;;
    dev-rocm) make build-rocm ;;
    prod-cpu) make build-prod-cpu ;;
    prod-cuda) make build-prod-cuda ;;
    prod-rocm) make build-prod-rocm ;;
  esac
}

start_container() {
  local container="$1"
  printf '\n[install] Starting %s\n' "$container"
  case "$container" in
    dev-cpu)
      make up
      make url
      ;;
    dev-rocm)
      make up-rocm
      make url
      ;;
    prod-cpu)
      make prod-cpu
      ;;
    prod-cuda)
      make prod-cuda
      ;;
    prod-rocm)
      make prod-rocm
      ;;
  esac
}

run_hint() {
  case "$1" in
    dev-cpu) echo "make up" ;;
    dev-rocm) echo "make up-rocm" ;;
    prod-cpu) echo "make prod-cpu" ;;
    prod-cuda) echo "make prod-cuda" ;;
    prod-rocm) echo "make prod-rocm" ;;
  esac
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --start) START=1 ;;
    --check) CHECK=1 ;;
    --all) ALL=1 ;;
    --install-deps) INSTALL_DEPS=1 ;;
    -h|--help) usage; exit 0 ;;
    -*)
      fail "unknown option: $1 (use --help)"
      ;;
    *)
      CONTAINERS+=("$1")
      ;;
  esac
  shift
done

if [ "$CHECK" = 1 ] && [ "$START" = 1 ]; then
  fail "--check and --start cannot be used together"
fi

if [ "$ALL" = 1 ]; then
  [ "${#CONTAINERS[@]}" -eq 0 ] || fail "--all cannot be combined with explicit container names"
  CONTAINERS=("${ALL_CONTAINERS[@]}")
fi

if [ "${#CONTAINERS[@]}" -eq 0 ]; then
  CONTAINERS=(prod-cpu)
fi

for container in "${CONTAINERS[@]}"; do
  if ! contains "$container" "${ALL_CONTAINERS[@]}"; then
    fail "$container is not available on $PLATFORM; supported: ${ALL_CONTAINERS[*]}"
  fi
done

if [ "$START" = 1 ] && [ "${#CONTAINERS[@]}" -ne 1 ]; then
  fail "--start requires exactly one container; select one with an explicit name"
fi

if [ "$INSTALL_DEPS" = 1 ]; then
  install_deps
fi

check_prereqs

if [ "$CHECK" = 1 ]; then
  printf '[install] Platform: %s\n' "$PLATFORM"
  printf '[install] Selected: %s\n' "${CONTAINERS[*]}"
  for container in "${CONTAINERS[@]}"; do
    case "$(container_gpu "$container")" in
      rocm)
        if has_rocm; then
          printf '[install] %s: ROCm device available\n' "$container"
        else
          warn "$container: ROCm device not available; it can be built but not started"
        fi
        ;;
      cuda)
        if has_nvidia; then
          printf '[install] %s: NVIDIA driver available\n' "$container"
        else
          warn "$container: NVIDIA driver not available; it can be built but not started"
        fi
        ;;
      *)
        printf '[install] %s: CPU\n' "$container"
        ;;
    esac
  done
  printf '[install] Prerequisites OK\n'
  exit 0
fi

if [ ! -f .env ] && [ -f .env.example ]; then
  cp .env.example .env
  printf '[install] Created .env from .env.example\n'
fi

for container in "${CONTAINERS[@]}"; do
  build_container "$container"
done

if [ "$START" = 1 ]; then
  container="${CONTAINERS[0]}"
  require_gpu "$container"
  start_container "$container"
  exit 0
fi

printf '\n[install] Built: %s\n' "${CONTAINERS[*]}"
printf '[install] Models are not exported automatically. See docs/install.md#step-2-prepare-deployment-models if ./models is incomplete.\n'
printf '[install] Run a container with:\n'
for container in "${CONTAINERS[@]}"; do
  printf '  %-10s %s\n' "$container" "$(run_hint "$container")"
done
