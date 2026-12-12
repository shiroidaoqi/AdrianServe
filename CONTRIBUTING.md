# Contributing to AdrianServe

Thank you for your interest in contributing to AdrianServe!

## Development Setup

1. Clone the repository and create a Python 3.11+ virtual environment with `uv`:
   ```bash
   uv venv .venv
   uv pip install --python .venv/Scripts/python.exe -e ".[dev]"
   ```
   *(On Linux/macOS use `.venv/bin/python`.)*

2. Run tests and linting:
   ```bash
   pytest
   ruff check .
   ```

3. Build the web UI (requires Node.js 20+):
   ```bash
   cd web
   npm install
   npm run build
   ```

## Guidelines

- **Zero binaries or weights**: Never commit `.exe`, `.dll`, `.so`, `.gguf`, `.safetensors`, `.strata`, or database files.
- **Zero personal data**: Never include personal paths, private IP addresses, tokens, or proprietary third-party logos.
- **Schema & Firewall discipline**: Any new tuning parameter must be added explicitly to `schema/tuning_patch.schema.json`, `adrianserve/config/models.py`, and `adrianserve/config/firewall.py` with tests.
- **Community Recipes**: Share sanitized hardware tuning profiles via `recipes/` conforming to `schema/recipe.schema.json`.
- **License**: All contributions are licensed under the Apache License, Version 2.0.
