<div align="center">

<img src="docs/assets/hero-banner.png" alt="AdrianServe" width="100%" />

<br />

<h1>AdrianServe</h1>

<p>
  <strong>Cross-Platform Local LLM Inference Control Plane</strong><br />
  <sub>Hardware-Aware VRAM Solver · Engine-Aware Tuning · 3-Source Model Hub · Native MCP Server · Apple-Grade Liquid Glass UI</sub>
</p>

<p>
  <a href="https://github.com/shiroidaoqi/AdrianServe/actions/workflows/ci.yml">
    <img src="https://img.shields.io/github/actions/workflow/status/shiroidaoqi/AdrianServe/ci.yml?branch=main&style=flat-square&label=CI&logo=github" alt="CI Status" />
  </a>
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.11+" />
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-Apache--2.0-0A84FF?style=flat-square" alt="License Apache-2.0" />
  </a>
  <img src="https://img.shields.io/badge/Engines-7%2B%20%26%20Custom-6366F1?style=flat-square" alt="7+ Engines" />
  <img src="https://img.shields.io/badge/MCP-9%20Atomic%20Tools-10B981?style=flat-square" alt="MCP 9 Tools" />
</p>

<p>
  <a href="README.md">简体中文</a> &nbsp;|&nbsp; <strong>English</strong>
</p>

<p>
  <a href="#liquid-glass-workbench">Workbench</a> &nbsp;·&nbsp;
  <a href="#why-adrianserve">Capabilities</a> &nbsp;·&nbsp;
  <a href="#architecture">Architecture</a> &nbsp;·&nbsp;
  <a href="#quickstart-deploy--chat-locally-in-minutes">Quickstart</a> &nbsp;·&nbsp;
  <a href="#engine--tuning-matrix">Engine Matrix</a> &nbsp;·&nbsp;
  <a href="#mcp-setup-for-ai-agents">MCP Setup</a>
</p>

</div>

---

## Liquid Glass Workbench

AdrianServe ships a luminous **React 19 + WebGL2 Liquid Glass Console** directly inside the package — guiding you from hardware probing and mirror testing to engine selection, live VRAM modeling, and 1-slide GPU release.

<p align="center">
  <img src="docs/assets/ui-overview.png" alt="AdrianServe Overview Console" width="100%" />
  <br />
  <sub><b>Overview Console</b>: Live GPU telemetry, segmented VRAM fuel gauge, hot engine/model switching (including Ollama & custom APIs), and Game Mode Lock</sub>
</p>

<table>
  <tr>
    <td width="50%" align="center">
      <img src="docs/assets/ui-onboarding.png" alt="5-Step Onboarding Wizard" width="100%" />
      <br />
      <sub><b>5-Step Onboarding Wizard</b>: Hardware probe, multi-stream download setup, local engine/weight auto-scan, and engine+RAM matched presets</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/assets/ui-tuning.png" alt="Engine-Aware Tuning Lab - Strata CUDA MoE" width="100%" />
      <br />
      <sub><b>Engine-Aware Tuning · Strata CUDA MoE</b>: DS-Flash hybrid 256K presets with VRAM + system RAM pool modeling</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="docs/assets/ui-models.png" alt="Model Hub & Local Auto-Scan" width="100%" />
      <br />
      <sub><b>Model Hub & Auto-Scan</b>: 1-click cache auto-discovery (Ollama / LM Studio / HF / MS / Strata), manual path bind, and 3-source search</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/assets/ui-tuning-llamacpp.png" alt="Dynamic Context Ceiling - llama.cpp" width="100%" />
      <br />
      <sub><b>Dynamic VRAM Ceiling · llama.cpp</b>: Caps Full GPU cleanly at 32K on 8GB VRAM and unlocks longer context via Hybrid GPU+RAM</sub>
    </td>
  </tr>
</table>

---

## Why AdrianServe

| Capability | What It Solves |
| :--- | :--- |
| **Hardware-Aware `ProfileSolver`** | Probes NVIDIA (`CUDA`), AMD (`ROCm` / `Vulkan`), Intel (`SYCL` / `Vulkan`), and CPU SIMD; computes **dynamic hardware+engine safe context ceilings** from real VRAM and RAM budgets (never blindly capping at 256K), accounting for OS compositor VRAM reserve and hybrid RAM offload. |
| **Engine-Aware Tuning & Auto-Rollback** | `llama.cpp`, `Strata (CUDA MoE)`, `vLLM / SGLang`, and `Ollama` each surface real supported controls and dynamic presets (Full GPU caps strictly by VRAM, Hybrid GPU+RAM unlocks longer context, and Strata CPU+GPU+RAM DS-Flash scales up to `256K` when RAM allows). Every patch validates through `TuningFirewall`, snapshots `LKG`, and **auto-rolls back** on failure. |
| **Multi-Stream Downloads & Auto-Scan** | Default **`6x` parallel HTTP Range streams** (`1–16` configurable) with live throughput/ETA, **1-click install cancel**, optional GitHub mirror prefix/proxy, `1.15x` disk pre-flight checks, and **1-click local weight auto-scan** across AdrianServe, LM Studio, Ollama (`manifests + blobs`), Hugging Face, ModelScope, Strata, and Jan caches plus persistent manual custom paths/files. |
| **Unified Engine Auto-Discovery** | Auto-detects pre-installed `llama.cpp`, `ik_llama.cpp`, `Strata`, and `Ollama` from `PATH` and standard OS directories (plus manual folder/binary scan to avoid re-downloading), alongside `vLLM`, `SGLang`, custom OpenAI-compatible endpoints, and local binaries. |
| **VRAM Lifecycle & Game Mode Lock** | Idle Auto-Unload watchdog frees VRAM after inactivity (auto-waking on `/v1/*` requests); instant **Game Mode Lock** clears VRAM and safely returns `503` while gaming or rendering. |
| **Native MCP + Hardened Proxy** | 9 atomic **MCP tools** (`adrianserve mcp` & `/mcp`) let Claude Code, OpenCode, Cursor, and Codex tune safely within policy guardrails; hardened `/v1/*` OpenAI proxy tracks TTFT & `tok/s` in SQLite WAL. |

---

## Architecture

<p align="center">
  <img src="docs/assets/architecture-visual.png" alt="AdrianServe Architecture" width="100%" />
</p>

<details>
<summary>Expand Mermaid Architecture Diagram</summary>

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

</details>

---

## Quickstart: Deploy & Chat Locally in Minutes

> [!TIP]
> The production Liquid Glass SPA (`adrianserve/web_dist/`) is already bundled in the repository — **end users only need Python 3.11+ (no Node.js or C++ compiler required)**.

### 1. One-Line Install (Recommended)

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

### First-Time Model Setup
1. Open **http://127.0.0.1:8088** (automatically opened with `--open`) and complete the **5-step Onboarding Wizard** — probe mirror latencies, tune multi-stream download concurrency, auto-scan existing local engines/weights, and pick a hardware+engine matched performance profile.
2. In **Models & Engines**, bind detected local binaries or run accelerated multi-stream installs, auto-scan common model caches (or click **Add Path Manually** to bind extra drives / `.gguf` files), or search Hugging Face / HF-Mirror / ModelScope.
3. Click **Activate** — your OpenAI-compatible endpoint is immediately live at **`http://127.0.0.1:8088/v1`**.

---

## Engine & Tuning Matrix

| Engine | Formats | Windows | Linux | Backends | Tunable Scope & Notes |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **llama.cpp** | GGUF | ✅ | ✅ | CUDA, ROCm, Vulkan, SYCL, CPU | Default universal backend; full GGUF tuning |
| **ik_llama.cpp** | GGUF | ✅ | ✅ | CUDA, CPU | Optimized MoE / IQ quants; full GGUF tuning |
| **Strata (CUDA MoE)** | GGUF / Strata | Optional | Optional | CUDA | Context length (`4K–256K`), GPU layers, CPU threads |
| **Ollama** | GGUF / Tags | ✅ | ✅ | CUDA, ROCm, CPU | Managed daemon or auto-detected `localhost:11434` |
| **vLLM** | Safetensors | WSL2 / Docker | ✅ (`uv` venv) | CUDA, ROCm | Context length, `gpu_memory_utilization`, tensor parallel |
| **SGLang** | Safetensors | WSL2 / Docker | ✅ (`uv` venv) | CUDA, ROCm | Context length, static VRAM fraction, tensor parallel |
| **BYO / Custom Engines** | OpenAI HTTP / Binary | ✅ | ✅ | External / Custom | Connect LM Studio, remote OpenAI APIs, or local binaries |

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

Or connect via HTTP JSON-RPC at `http://127.0.0.1:8088/mcp`. See [AGENTS.md](AGENTS.md) for the 9 atomic tools and safety invariants.

---

## CLI Reference

<details>
<summary>Expand CLI Commands</summary>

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

</details>

---

## Security Policy & Contributing

- See [SECURITY.md](SECURITY.md) for bind/authentication guarantees and vulnerability reporting.
- See [CONTRIBUTING.md](CONTRIBUTING.md) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for development setup and attributions (**Apache-2.0**).
