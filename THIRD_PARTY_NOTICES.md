# Third-Party Notices

AdrianServe does not bundle or redistribute inference engine binaries or proprietary CUDA runtime libraries. When a user chooses to install an engine or pull model weights, AdrianServe downloads official upstream artifacts directly from their respective publishers on the user's machine.

> **CUDA Runtime Notice**: NVIDIA CUDA runtime libraries and driver components are **never** redistributed by AdrianServe. Any CUDA-enabled engine builds are fetched directly by the user from upstream open-source releases or installed via the user's own system/container environment subject to NVIDIA's upstream terms.

## Frontend Packages (`web/`)

| Package | Version / Source | License | Purpose |
| --- | --- | --- | --- |
| `react` / `react-dom` | `19.1.0` | MIT | UI rendering runtime |
| `bilalgursen/liquid-glass` | Vendored MIT components | MIT | WebGL2 / CSS Liquid Glass UI primitives |
| `@ui-sdk/core`, `@ui-sdk/react` | `0.1.0-beta.13` (`vercel-labs/ui`) | Apache-2.0 | UI SDK primitives |
| `@hugeicons/react`, `@hugeicons/core-free-icons` | `^1.1.0` | MIT | Iconography |
| `tailwindcss`, `@tailwindcss/vite` | `4.1.11` | MIT | Utility CSS framework |
| `clsx`, `tailwind-merge` | Latest | MIT | Classname utilities |

## Python Dependencies (`pyproject.toml`)

| Package | Constraint | License | Purpose |
| --- | --- | --- | --- |
| `aiohttp` | `>=3.10` | Apache-2.0 | Async HTTP server, proxy, and downloader |
| `pyyaml` | `>=6.0` | MIT | Catalog and recipe YAML parsing/export |
| `jsonschema` | `>=4.23` | MIT | Strict JSON Schema validation & tuning firewall |
| `pydantic` | `>=2.9` | MIT | Typed configuration & runtime models |
| `psutil` | `>=6.0` | BSD-3-Clause | System RAM, CPU, disk, and process inspection |
| `pystray` *(optional `tray-win`)* | `>=0.19` | LGPL-3.0-or-later | Optional Windows system tray icon |
| `pillow` *(optional `tray-win`)* | `>=10.4` | HPND | Optional tray icon image rendering |
| `pywin32` *(optional `tray-win`)* | `>=306` | PSF-2.0 | Optional Windows shell/session integration |

## Runtime-Downloaded Inference Engines (User-Fetched Only)

| Engine | Upstream Repository | License | Notes |
| --- | --- | --- | --- |
| `llama.cpp` | `ggml-org/llama.cpp` | MIT | Cross-platform GGUF inference (CUDA, Vulkan, ROCm, SYCL, CPU) |
| `ik_llama.cpp` | `ikawrakow/ik_llama.cpp` | MIT | High-performance GGUF / MoE CPU+GPU hybrid inference |
| `Strata` | `Niko1221/Strata` | MIT | Optional NVIDIA CUDA MoE runtime (user-downloaded only) |
| `Ollama` | `ollama/ollama` | MIT | Local LLM runner & OpenAI-compatible serving binary (user-downloaded or system PATH) |
| `vLLM` | `vllm-project/vllm` | Apache-2.0 | Linux high-throughput Safetensors/CUDA serving (isolated `uv venv` or container) |
| `SGLang` | `sgl-project/sglang` | Apache-2.0 | High-throughput LLM/VLM serving engine (Linux isolated `uv venv` or container) |
