#!/usr/bin/env bash
# Linux entry point for the container installer.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DIPLOMA_INSTALL_NAME="scripts/install/linux.sh" exec bash "$SCRIPT_DIR/containers.sh" "$@"
