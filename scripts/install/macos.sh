#!/usr/bin/env bash
# macOS entry point for the container installer. CPU images only.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ "$(uname -s)" != "Darwin" ]; then
  echo "error: this script is for macOS. Use scripts/install/linux.sh on Linux." >&2
  exit 1
fi

DIPLOMA_INSTALL_PLATFORM=macos DIPLOMA_INSTALL_NAME="scripts/install/macos.sh" exec bash "$SCRIPT_DIR/containers.sh" "$@"
