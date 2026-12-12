# AdrianServe

**Cross-platform local LLM inference control plane** — Hardware-aware VRAM solver, 3-source model hub, engine-aware Tuning Lab & 5-step onboarding, transactional tuning firewall with automatic LKG rollback, native MCP server, and an Apple-grade Liquid Glass web console.

[English](README.md) | [简体中文](README.zh-CN.md)

---

## Key Capabilities

- **Hardware-Aware `ProfileSolver` (`green / yellow / red`)**: Probes NVIDIA (`cuda`), AMD (`rocm`/`vulkan`), Intel (`sycl`/`vulkan`), and CPU SIMD (`avx2`/`avx512`/`neon`) to compute exact weight + KV-cache + OS compositor headroom (`768 MiB` Windows DWM / `512 MiB` Linux desktop / `256 MiB` headless) and automatic MoE hybrid CPU+GPU offload plans.
- **Engine-Aware 5-Step Onboarding & Beginner-Friendly Tuning Lab**: Guides first-time users through hardware scan, Hugging Face / ModelScope mirror latency probing, engine setup, 1-click scenario presets (`Smart Recommended`, `Fast Response`, `Long Context` up to 32K–256K, `VRAM Saver`) tailored to the selected engine's real parameters, and security setup — while keeping expert knobs cleanly collapsed with plain-language explanations and a live segmented VRAM bar.
- **Transactional Tuning Firewall & Auto-Tuner**: Every tuning mutation is validated against `schema/tuning_patch.schema.json` (blocking administrative keys & shell metacharacters), snapshots Last Known Good (`LKG`), hot-swaps under a writer-priority RW-lock, runs a smoke probe, and **automatically rolls back to LKG** on crash, OOM, or failed health check.
- **Smart 3-Source Model Hub**: Search & inspect GGUF/Safetensors repositories across Hugging Face, HF-Mirror, and ModelScope with shard grouping, `mmproj` vision attachment, Range-resumable downloads, `1.15x` disk pre-flight checks, GGUF magic/SHA-256 verification, zero-copy local weight scanning, and clean disk deletion.
- **Native MCP Server (9 Atomic Tools)**: Run via `adrianserve mcp` (JSON-RPC 2.0 `stdio`) or HTTP `/mcp` so coding agents (Claude Code, OpenCode, Cursor, Codex) can inspect hardware, propose/benchmark tuning patches, trigger LKG rollbacks, and submit `DownloadTicket` requests gated by `agent_policy`.
- **Lifecycle Guardrails**: Idle Auto-Unload watchdog (auto-wakes on incoming `/v1/*` requests), instant **Game Mode Lock** (frees all VRAM and returns `503` on `/v1/*`), and opt-in **Memory Boost** with a strict critical-process safelist.
- **Hardened OpenAI-Compatible Proxy**: Serves `/v1/models`, `/v1/chat/completions`, and `/v1/responses` with TTFT & `tok/s` SQLite WAL telemetry, client attribution, loopback `local_bypass` vs forced non-loopback `password` auth (`HttpOnly; SameSite=Strict`), IPv6 `/64` brute-force `429` lockout, CSRF checks, and strict CSP.

---

## Architecture

```mermaid
flowchart LR
    Clients["OpenAI Clients / IDEs<br/>(OpenCode, Cursor, Cherry Studio)"] -->|/v1/*| Proxy
    Agents["AI Coding Agents<br/>(MCP stdio / HTTP)"] -->|/mcp| MCP["MCP Server<br/>(9 Atomic Tools)"]
    Browser["Liquid Glass Web Console<br/>(React 19 + WebGL2)"] -->|/api/v1/* + SSE| Proxy

    subgraph AdrianServe["AdrianServe Control Plane (:8088)"]
        Proxy["Hardened aiohttp Proxy<br/>Auth / CSRF / CSP / Rate Limit"]
        Lifecycle["EngineLifecycleManager<br/>Writer-Priority RW-Lock<br/>Idle Unload & Game Mode"]
        Tuning["TuningFirewall + AutoTuner<br/>Engine-Aware Presets & LKG Rollback"]
        Solver["HardwareProber + ProfileSolver"]
        Hub["RepoInspector + Downloader<br/>(HF / HF-Mirror / ModelScope)"]
        Store[("SQLite WAL<br/>Usage / Audit / Benchmarks")]
    end

    Proxy --> Lifecycle
    MCP --> Tuning
    MCP --> Hub
    Tuning --> Lifecycle
    Lifecycle -->|subprocess :8080 / daemon| Engine["llama.cpp / ik_llama.cpp / Strata / Ollama / vLLM / SGLang / BYO"]
    Proxy --> Store
```

---

## Engine & Platform Matrix

| Engine | Formats | Windows | Linux | Backends | Tunable Scope & Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **llama.cpp** | GGUF | Yes | Yes | CUDA, ROCm, Vulkan, SYCL, CPU | Default universal backend; full GGUF tuning |
| **ik_llama.cpp** | GGUF | Yes | Yes | CUDA, CPU | Optimized MoE / IQ quants; full GGUF tuning |
| **Strata (CUDA MoE)** | GGUF / Strata | Optional | Optional | CUDA | Context length (`4K–256K`), GPU layers, CPU threads |
| **Ollama** | GGUF / Ollama tags | Yes | Yes | CUDA, ROCm, CPU | Managed daemon or auto-detected `localhost:11434` |
| **vLLM** | Safetensors | No (WSL2/Docker) | Yes (`uv` venv) | CUDA, ROCm | Context length, `gpu_memory_utilization`, tensor parallel |
| **SGLang** | Safetensors | No (WSL2/Docker) | Yes (`uv` venv) | CUDA, ROCm | Context length, static VRAM fraction, tensor parallel |
| **BYO / Custom Engines** | OpenAI HTTP / Binary | Yes | Yes | External / Custom | Connect LM Studio, remote OpenAI APIs, or local binaries |

---

## Quickstart: Deploy & Chat Locally in Minutes

The production Liquid Glass SPA (`adrianserve/web_dist/`) is already bundled in the repository, so **end users only need Python 3.11+ (no Node.js or C++ compiler required)**.

### 1. One-Line Install

**Windows (PowerShell):**
```powershell
irm https://raw.githubusercontent.com/shiroidaoqi/AdrianServe/main/scripts/install.ps1 | iex
adrianserve probe
adrianserve up --open
```

**Linux / macOS:**
```bash
curl -fsSL https://raw.githubusercontent.com/shiroidaoqi/AdrianServe/main/scripts/install.sh | bash
adrianserve probe
adrianserve up --open
```

### 2. Direct `pip` Install from GitHub (No Git Required)
```bash
pip install https://github.com/shiroidaoqi/AdrianServe/archive/refs/heads/main.zip
adrianserve up --open
```

### 3. Clone & Run from Source (Development)
```bash
git clone https://github.com/shiroidaoqi/AdrianServe.git
cd AdrianServe
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1 | Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
adrianserve up --host 127.0.0.1 --port 8088 --open
```

### 4. Docker Compose
```bash
git clone https://github.com/shiroidaoqi/AdrianServe.git
cd AdrianServe
docker compose up -d --build
```

### First-Time Model Setup (in the Web Console)
1. Open **http://127.0.0.1:8088** (automatically opened with `--open`) and walk through the **5-step Onboarding Wizard** (Hardware Scan → Mirror Latency Probe → Engine & Model → Performance Mode → Security).
2. In **Models & Engines**, click **Install** on `llama.cpp` (or connect Ollama / a custom endpoint), then download a GGUF model from **Catalog** / **Remote Search** or **Scan Local** existing `.gguf` folders.
3. Click **Activate** (or use Overview's Hot Switch) — your local OpenAI-compatible API is immediately live at **`http://127.0.0.1:8088/v1`**!

---

## MCP Setup for AI Agents

Add AdrianServe to your MCP client configuration (Claude Code, OpenCode, Cursor, Codex, etc.):

```json
{
  "mcpServers": {
    "adrianserve": {
      "command": "adrianserve",
      "args": ["mcp"]
    }
  }
}
```

Or connect via HTTP JSON-RPC at `http://127.0.0.1:8088/mcp`. See [AGENTS.md](AGENTS.md) for the 9 atomic tools and agent safety invariants.

---

## CLI Reference

```text
adrianserve --version
adrianserve up [--host 127.0.0.1] [--port 8088] [--data-dir PATH] [--password PASS] [--open]
adrianserve probe [--json]
adrianserve engines {list|install|activate} [engine_id] [--model MODEL_ID]
adrianserve models {list|scan|inspect|pull} ...
adrianserve tune {propose|apply|rollback|auto} ...
adrianserve bench [--prompt-tokens 512] [--max-tokens 128]
adrianserve mcp
adrianserve recipe {list|export} [--title "..."]
adrianserve tray [--url http://127.0.0.1:8088]
```

---

## Security Policy & Contributing

- See [SECURITY.md](SECURITY.md) for bind/authentication guarantees and vulnerability reporting.
- See [CONTRIBUTING.md](CONTRIBUTING.md) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for development setup and license attributions (Apache-2.0).
