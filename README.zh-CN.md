<div align="center">

<img src="docs/assets/hero-banner.png" alt="AdrianServe" width="100%" />

<br />

<h1>AdrianServe</h1>

<p>
  <strong>跨平台本地大模型推理控制平面</strong><br />
  <sub>硬件感知显存求解 · 引擎感知调优 · 三源模型中心 · 原生 MCP 服务端 · Apple 级液态玻璃工作台</sub>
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
  <strong>简体中文</strong> &nbsp;|&nbsp; <a href="README.en.md">English</a>
</p>

<p>
  <a href="#液态玻璃工作台一览">工作台预览</a> &nbsp;·&nbsp;
  <a href="#为什么选择-adrianserve">核心亮点</a> &nbsp;·&nbsp;
  <a href="#系统架构">系统架构</a> &nbsp;·&nbsp;
  <a href="#30-秒极速部署与-3-分钟上手">30 秒部署</a> &nbsp;·&nbsp;
  <a href="#推理引擎与调优能力矩阵">引擎矩阵</a> &nbsp;·&nbsp;
  <a href="#ai-编程助手-mcp-接入">MCP 接入</a>
</p>

</div>

---

## 液态玻璃工作台一览

AdrianServe 采用基于 React 19 与 WebGL2 光学折射构建的 **Apple 级浅色液态玻璃工作台**——无需记任何命令行参数，从首次引导、模型检索、引擎切换、显存估算到游戏模式释放显存，全部可视化完成。

<p align="center">
  <img src="docs/assets/ui-overview.png" alt="AdrianServe 总览控制台" width="100%" />
  <br />
  <sub><b>总览控制台</b>：实时 GPU 遥测、分段显存燃油表、热切换引擎与模型（支持 Ollama / 自定义端点）、一键游戏模式锁</sub>
</p>

<table>
  <tr>
    <td width="50%" align="center">
      <img src="docs/assets/ui-onboarding.png" alt="5 步新手开箱向导" width="100%" />
      <br />
      <sub><b>5 步开箱引导</b>：硬件探测、多线程加速与本机引擎/权重自动扫描、CPU+GPU+RAM 混合性能方案</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/assets/ui-tuning.png" alt="引擎感知调优实验室 - Strata CUDA MoE" width="100%" />
      <br />
      <sub><b>引擎感知调优 · Strata CUDA MoE</b>：DS-Flash 混合 256K 上下文预设与显存 + 系统内存协同估算</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="docs/assets/ui-models.png" alt="7 大推理引擎矩阵与模型仓库" width="100%" />
      <br />
      <sub><b>模型中心与本地扫描</b>：一键自动扫描常见缓存、手动补充自定义目录/单文件及三源远端检索</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/assets/ui-tuning-llamacpp.png" alt="动态显存上限 · llama.cpp" width="100%" />
      <br />
      <sub><b>动态上下文安全上限 · llama.cpp</b>：全速 GPU 依显存自动限幅（32K），混合加速实时解锁更长上下文</sub>
    </td>
  </tr>
</table>

---

## 为什么选择 AdrianServe

| 核心能力 | 实际解决的痛点 |
| :--- | :--- |
| **硬件感知 `ProfileSolver`** | 自动探测 NVIDIA (`CUDA`)、AMD (`ROCm` / `Vulkan`)、Intel (`SYCL` / `Vulkan`) 与 CPU SIMD；依据真实显存、系统内存与引擎策略实时计算**动态安全上下文上限**（不再盲目给 256K），精确扣除桌面显存占用并协同评估系统内存占用。 |
| **引擎感知调优 & 自动回滚** | `llama.cpp`、`Strata (CUDA MoE)`、`vLLM / SGLang`、`Ollama` 各自展示真实生效的参数与自适应场景方案（`llama.cpp` 全速 GPU 依显存自动限幅、混合加速自动解锁；`Strata` 结合 CPU+GPU+RAM 混合池与 DS-Flash 最高支持 `256K`）；所有修改经过 `TuningFirewall` 校验、保存 `LKG` 快照并在异常时**自动回滚**。 |
| **多线程加速下载 & 本地自动扫描** | 默认 **`6x` HTTP Range 多线程并发**（支持 `1–16` 线程调节、实时速率/ETA 与一键**取消安装**、GitHub 加速前缀与代理）；启动及一键**自动扫描本机权重**覆盖 AdrianServe、LM Studio、Ollama（`manifests + blobs`）、Hugging Face、ModelScope、Strata、Jan 等目录，支持**手动补充自定义目录或单文件**并持久记住。 |
| **统一多引擎矩阵与自动发现** | 启动自动探测本机 `PATH` 及常见目录已安装的 `llama.cpp`、`ik_llama.cpp`、`Strata`、`Ollama`（直接绑定免重复下载，也支持手动扫描目录），内置 7 大引擎与自由接入外部 **OpenAI 兼容端点**或本地二进制程序。 |
| **显存生命周期与游戏模式锁** | 支持闲置超时自动卸载释放显存（收到新 `/v1/*` 请求时无缝热唤醒）；一键滑动开启 **游戏模式显存锁（Game Mode Lock）** 立即清空全部 GPU 显存占用（推理端点安全返回 `503`），打游戏、剪视频不抢卡。 |
| **原生 MCP + 加固代理** | 内置 `9` 个原子级 **MCP 工具**（`stdio` 与 HTTP `/mcp`），让 Claude Code、OpenCode、Cursor、Codex 安全调参与申请下载；`/v1/*` 代理支持环回免密、外网强制密码鉴权、防爆破 `429` 锁定及 SQLite WAL 全链路用量遥测。 |

---

## 系统架构

<p align="center">
  <img src="docs/assets/architecture-visual.png" alt="AdrianServe 系统架构图" width="100%" />
</p>

<details>
<summary>展开可复制 Mermaid 架构图</summary>

```mermaid
flowchart LR
    Clients["OpenAI 客户端 / IDE<br/>(OpenCode, Cursor, Cherry Studio)"] -->|/v1/*| Proxy
    Agents["AI 编程助手<br/>(MCP stdio / HTTP)"] -->|/mcp| MCP["MCP 服务端<br/>(9 个原子工具)"]
    Browser["液态玻璃工作台<br/>(React 19 + WebGL2)"] -->|/api/v1/* + SSE| Proxy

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

</details>

---

## 30 秒极速部署与 3 分钟上手

> [!TIP]
> 仓库已内嵌编译完毕的前端控制台资源（`adrianserve/web_dist/`），**普通用户仅需 Python 3.11+，无需安装 Node.js、Rust 或 C++ 编译工具** 即可一步启动。

### 方式一：一键安装脚本（推荐）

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

### 方式二：`pip` 直接从 GitHub 安装（无需安装 Git）
```bash
pip install https://github.com/shiroidaoqi/AdrianServe/archive/refs/heads/main.zip
adrianserve up --open
```

### 方式三：克隆源码运行（开发者模式）
```bash
git clone https://github.com/shiroidaoqi/AdrianServe.git
cd AdrianServe
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1 | Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
adrianserve up --host 127.0.0.1 --port 8088 --open
```

### 方式四：Docker Compose 容器部署
```bash
git clone https://github.com/shiroidaoqi/AdrianServe.git
cd AdrianServe
docker compose up -d --build
```

### 3 步开启你的第一个本地模型
1. 浏览器访问 **http://127.0.0.1:8088**（使用 `--open` 参数会自动拉起），完成 **5 步首次启动引导**：支持源站延迟测试、多线程并发数设置、一键扫描本机已安装引擎与缓存权重，并按引擎与硬件动态匹配性能方案。
2. 打开 **「模型与引擎」**：自动发现或一键扫描本机现有引擎与权重（支持 `手动添加路径` 指定额外盘符或 `.gguf` 文件）；也可高速多线程拉取引擎，并在 **精选推荐 / 远端搜索** 检索 Hugging Face / 魔搭模型。
3. 点击 **「激活」** 或在 **总览页热切换** 启动——你的本地 OpenAI 兼容接口立刻在 **`http://127.0.0.1:8088/v1`** 就绪，可直接接入任意客户端或 IDE！

---

## 推理引擎与调优能力矩阵

| 引擎 | 支持格式 | Windows | Linux | 计算后端 | 调优实验室支持范围 |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **llama.cpp** | GGUF | ✅ | ✅ | CUDA, ROCm, Vulkan, SYCL, CPU | 全平台默认主力；支持完整 GGUF 调优与 KV 量化 |
| **ik_llama.cpp** | GGUF | ✅ | ✅ | CUDA, CPU | 针对 MoE 与 IQ 量化深度优化；支持完整 GGUF 调优 |
| **Strata (CUDA MoE)** | GGUF / Strata | 可选 | 可选 | CUDA | 上下文长度（`4K–256K`）、GPU 卸载层数、CPU 线程数 |
| **Ollama** | GGUF / 标签 | ✅ | ✅ | CUDA, ROCm, CPU | 自动复用本地 `11434` 或托管启动；支持标签热激活 |
| **vLLM** | Safetensors | WSL2 / Docker | ✅（`uv` 隔离） | CUDA, ROCm | 上下文长度、`gpu_memory_utilization`、张量并行 |
| **SGLang** | Safetensors | WSL2 / Docker | ✅（`uv` 隔离） | CUDA, ROCm | 上下文长度、静态显存占比、张量并行 |
| **BYO / 自定义引擎** | OpenAI HTTP / 本地程序 | ✅ | ✅ | 外部接口 / 自定义 | 挂载 LM Studio、云端 API 或任意自定义推理二进制 |

---

## AI 编程助手 MCP 接入

将 AdrianServe 写入 Claude Code、OpenCode、Cursor 或 Codex 的 MCP 客户端配置，即可让 Agent 在严格防火墙与审批门禁下读取硬件、预演调优与检索模型：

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

代理运行期间也可通过 HTTP JSON-RPC 直接连入 `http://127.0.0.1:8088/mcp`。全部 9 个原子工具与安全守则见 [AGENTS.md](AGENTS.md)。

---

## CLI 命令行速查

<details>
<summary>展开查看完整 CLI 命令列表</summary>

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

## 安全与开源协议

- 网络绑定加固、防爆破锁定与漏洞反馈方式请参见 [SECURITY.md](SECURITY.md)。
- 本地研发构建规范、测试指南与第三方开源致谢请参见 [CONTRIBUTING.md](CONTRIBUTING.md) 与 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)（**Apache-2.0** 开源协议）。
