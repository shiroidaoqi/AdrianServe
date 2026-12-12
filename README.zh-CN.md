# AdrianServe

**跨平台本地大模型推理控制平面** — 硬件感知显存求解器、三源智能模型中心、引擎感知调优实验室与 5 步开箱向导、事务级调参防火墙与自动 LKG 回滚、原生 MCP 服务端，以及 Apple 级液态玻璃控制台。

[English](README.md) | [简体中文](README.zh-CN.md)

---

## 核心特性

- **硬件感知 `ProfileSolver`（绿 / 黄 / 红三档适配）**：自动探测 NVIDIA（CUDA）、AMD（ROCm / Vulkan）、Intel（SYCL / Vulkan）及 CPU SIMD（AVX2 / AVX512 / NEON），精确计算模型权重 + KV 缓存 + 系统桌面合成器预留显存（Windows DWM `768 MiB` / Linux 桌面 `512 MiB` / 无头服务器 `256 MiB`），自动生成 MoE 异构卸载策略。
- **引擎感知 5 步首次引导 & 零门槛调优实验室**：首次启动涵盖「硬件扫描 → 镜像测速与存储 → 引擎与模型 → 性能方案 → 安全设置」，并根据所选引擎真实支持的参数动态生成 4 套一键场景预设（`智能推荐` / `极速响应` / `超长记忆 32K–256K` / `省显存防爆`）；默认隐藏高阶底层旋钮，附带每项通俗解释与可视化分段显存估算条。
- **事务级调参防火墙与自动寻优器（Auto-Tuner）**：所有调参补丁均经 `schema/tuning_patch.schema.json` 白名单校验（严禁管理字段与 Shell 注入字符），执行前自动保存 `LKG`（Last Known Good）快照，在写优先读写锁下无缝热重启，并执行冒烟探针验证；若子进程崩溃或 OOM，**自动回滚至 LKG**。
- **三源智能模型中心（HF / HF-Mirror / ModelScope）**：支持关键词搜索与仓库探测、GGUF 分片自动聚合、`mmproj` 视觉权重关联、HTTP Range 断点续传、`1.15x` 磁盘余量预检、GGUF 魔数与 SHA-256 校验，以及零拷贝本地目录扫描与一键磁盘清理。
- **原生 MCP 服务端（9 大原子工具）**：支持 `adrianserve mcp`（JSON-RPC 2.0 `stdio`）与 HTTP `/mcp` 挂载，让 AI 编程助手（Claude Code、OpenCode、Cursor、Codex 等）安全查看硬件、预演/应用/压测调参、回滚 LKG、导出脱敏配方，并在 `agent_policy` 配额与审批门禁下提交下载工单。
- **生命周期守护**：支持**闲置自动卸载（Idle Auto-Unload）**与来请求自动唤醒、一键**游戏模式锁（Game Mode Lock）**立即释放全部显存（`/v1/*` 返回 `503`），以及默认关闭、严格保护系统进程的**可选内存加速清理（Boost Mode）**。
- **加固 OpenAI 兼容代理**：提供 `/v1/models`、`/v1/chat/completions` 与 `/v1/responses` 流式/非流式代理，SQLite WAL 记录 TTFT、生成速度与客户端归因，支持环回免密与非环回强制密码认证（`HttpOnly; SameSite=Strict`）、IPv6 `/64` 防爆破 `429` 锁定、CSRF 校验与严格 CSP。

---

## 系统架构

```mermaid
flowchart LR
    Clients["OpenAI 客户端 / IDE<br/>(OpenCode, Cursor, Cherry Studio)"] -->|/v1/*| Proxy
    Agents["AI 编程助手<br/>(MCP stdio / HTTP)"] -->|/mcp| MCP["MCP 服务端<br/>(9 个原子工具)"]
    Browser["液态玻璃控制台<br/>(React 19 + WebGL2)"] -->|/api/v1/* + SSE| Proxy

    subgraph AdrianServe["AdrianServe 控制平面 (:8088)"]
        Proxy["加固 aiohttp 代理<br/>鉴权 / CSRF / CSP / 防爆破"]
        Lifecycle["EngineLifecycleManager<br/>写优先读写锁<br/>闲置卸载与游戏模式锁"]
        Tuning["TuningFirewall + AutoTuner<br/>引擎感知方案与 LKG 自动回滚"]
        Solver["HardwareProber + ProfileSolver"]
        Hub["RepoInspector + Downloader<br/>(HF / HF-Mirror / ModelScope)"]
        Store[("SQLite WAL<br/>用量 / 审计 / 压测")]
    end

    Proxy --> Lifecycle
    MCP --> Tuning
    MCP --> Hub
    Tuning --> Lifecycle
    Lifecycle -->|子进程 :8080 / 守护进程| Engine["llama.cpp / ik_llama.cpp / Strata / Ollama / vLLM / SGLang / BYO"]
    Proxy --> Store
```

---

## 引擎与平台支持矩阵

| 引擎 | 模型格式 | Windows | Linux | 后端支持 | 调优范围与说明 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **llama.cpp** | GGUF | 支持 | 支持 | CUDA, ROCm, Vulkan, SYCL, CPU | 默认全平台引擎，支持完整 GGUF 调参 |
| **ik_llama.cpp** | GGUF | 支持 | 支持 | CUDA, CPU | 针对 MoE 与 IQ 量化优化，支持完整 GGUF 调参 |
| **Strata (CUDA MoE)** | GGUF / Strata | 可选 | 可选 | CUDA | 上下文（`4K–256K`）、GPU 卸载层数、CPU 线程数 |
| **Ollama** | GGUF / Ollama 标签 | 支持 | 支持 | CUDA, ROCm, CPU | 自动复用本机 `11434` 服务或托管启动 |
| **vLLM** | Safetensors | 不支持（WSL2/Docker） | 支持（`uv` 环境） | CUDA, ROCm | 上下文长度、`gpu_memory_utilization`、张量并行 |
| **SGLang** | Safetensors | 不支持（WSL2/Docker） | 支持（`uv` 环境） | CUDA, ROCm | 上下文长度、静态显存占比、张量并行 |
| **BYO / 自定义引擎** | OpenAI HTTP / 本地程序 | 支持 | 支持 | 外部接口 / 自定义 | 可挂载 LM Studio、远程兼容 API 或本地二进制 |

---

## 30 秒部署与 3 分钟开启本地对话

仓库已内置预构建好的前端控制台资源（`adrianserve/web_dist/`），**普通用户仅需 Python 3.11+（无需安装 Node.js 或编译工具）** 即可直接运行。

### 方式一：一键安装脚本（最省心）

**Windows（PowerShell）：**
```powershell
irm https://raw.githubusercontent.com/shiroidaoqi/AdrianServe/main/scripts/install.ps1 | iex
adrianserve probe
adrianserve up --open
```

**Linux / macOS：**
```bash
curl -fsSL https://raw.githubusercontent.com/shiroidaoqi/AdrianServe/main/scripts/install.sh | bash
adrianserve probe
adrianserve up --open
```

### 方式二：`pip` 直接从 GitHub 归档安装（无需 Git）
```bash
pip install https://github.com/shiroidaoqi/AdrianServe/archive/refs/heads/main.zip
adrianserve up --open
```

### 方式三：克隆源码运行（开发模式）
```bash
git clone https://github.com/shiroidaoqi/AdrianServe.git
cd AdrianServe
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1 | Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
adrianserve up --host 127.0.0.1 --port 8088 --open
```

### 方式四：Docker Compose 部署
```bash
git clone https://github.com/shiroidaoqi/AdrianServe.git
cd AdrianServe
docker compose up -d --build
```

### 三步开启第一个本地模型
1. 访问 **http://127.0.0.1:8088**（使用 `--open` 会自动打开），完成 **5 步首次启动引导**（包含国内外镜像测速与场景性能方案选择）。
2. 进入 **「模型与引擎」**：一键安装 `llama.cpp`（或接入 Ollama / 自定义 API 端点），随后在模型目录 / 远端搜索下载模型，或点击「扫描本地权重」导入已有 `.gguf` 文件。
3. 点击模型 **「激活」**（或在总览页使用热切换激活）——本地 OpenAI 兼容接口立即就绪：**`http://127.0.0.1:8088/v1`**！

---

## MCP 接入配置

在你的 AI 编程客户端（Claude Code、OpenCode、Cursor、Codex 等）中添加如下配置：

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

也可以在代理运行时直接通过 HTTP JSON-RPC 访问 `http://127.0.0.1:8088/mcp`。详细工具清单与安全守则见 [AGENTS.md](AGENTS.md)。

---

## CLI 命令一览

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

## 安全与开源协议

- 安全策略与漏洞反馈请参见 [SECURITY.md](SECURITY.md)。
- 贡献指南与第三方开源致谢请参见 [CONTRIBUTING.md](CONTRIBUTING.md) 与 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)（Apache-2.0）。
