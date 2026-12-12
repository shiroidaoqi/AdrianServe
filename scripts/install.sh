#!/usr/bin/env bash
set -euo pipefail

echo "Installing AdrianServe..."

INSTALL_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/adrianserve/app"
mkdir -p "$INSTALL_DIR"

if ! command -v python3 >/dev/null 2>&1; then
  echo "Error: Python 3.11+ is required." >&2
  exit 1
fi

if ! python3 -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)"; then
  echo "Error: Python 3.11+ is required." >&2
  exit 1
fi

VENV_DIR="$INSTALL_DIR/.venv"
if [ ! -d "$VENV_DIR" ]; then
  python3 -m venv "$VENV_DIR"
fi

INSTALL_SPEC="${ADRIANSERVE_INSTALL_SPEC:-https://github.com/shiroidaoqi/AdrianServe/archive/refs/heads/main.zip}"

if command -v uv >/dev/null 2>&1; then
  uv pip install --python "$VENV_DIR/bin/python" --upgrade "$INSTALL_SPEC"
else
  "$VENV_DIR/bin/python" -m pip install --upgrade pip
  "$VENV_DIR/bin/pip" install --upgrade "$INSTALL_SPEC"
fi

mkdir -p "$HOME/.local/bin"
ln -sf "$VENV_DIR/bin/adrianserve" "$HOME/.local/bin/adrianserve"

echo ""
echo "AdrianServe installed successfully!"
echo "Ensure ~/.local/bin is in PATH, then run:"
echo "  adrianserve probe"
echo "  adrianserve up --open"
