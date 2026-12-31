# MewCode

基于 Python 构建的终端原生 AI 编码助手，支持多模型流式工具执行、OS 级命令沙箱、本地混合记忆检索、MCP 协议集成、基于 Git Worktree 隔离的多 Agent 协作，以及结构化可观测性与离线评测体系。

## 系统架构

```mermaid
flowchart TB
    UI["交互入口<br/>Textual TUI / 无头模式 (-p) / 远程 Web UI (--remote)"]
    RT["AgentSessionRuntime 与 Agent 主循环<br/>流式输出、指数退避重试与故障转移、轨迹防护、上下文压缩"]
    TOOLS["工具注册与执行层<br/>Read / Edit / Write / Grep / Glob / Bash / MCP / Skills"]
    PERM["安全与隔离层<br/>四级权限模式、路径沙箱、OS 沙箱 (Seatbelt / bwrap / Windows MXC)"]
    JOBS["统一命令运行器<br/>前后台任务调度、资源预算与并发准入、进程树回收"]
    MEM["记忆与上下文工程<br/>分层指令加载、会话记忆、决策日志、本地混合检索 (LanceDB + BM25)"]
    MULTI["多 Agent 与工作区隔离<br/>子 Agent、Agent Teams、共享任务板、Git Worktree 生命周期"]
    OBS["可观测性与离线评测<br/>JSONL Span 链路、成本核算、DuckDB 分析、隔离评测框架"]

    UI --> RT
    RT --> TOOLS
    RT --> MEM
    RT --> MULTI
    RT --> OBS
    TOOLS --> PERM
    TOOLS --> JOBS
    MULTI --> JOBS
```

## 核心特性

- **高可用多模型 Agent 内核 (`mewcode/agent.py`, `mewcode/client.py`, `mewcode/runtime.py`)**
  - 原生支持 Anthropic（含 Extended Thinking 往返透传与 Prompt Cache）及 OpenAI 兼容协议。
  - 内置 429/5xx/流中断指数退避重试、多 Provider 故障转移、轻量辅助任务快速模型路由（`fast_model`），以及死循环与成本预算熔断（`TrajectoryGuard`）。
  - 提供三种运行模式：交互式 Textual TUI、单轮无头 CLI（`-p`，支持 `text` 与 `stream-json` NDJSON 流式事件输出）以及浏览器远程界面（`--remote`）。

- **编码工具链与统一执行生命周期 (`mewcode/tools/`, `mewcode/jobs/`)**
  - 原子多 Hunk `EditFile`，自动保留原文件 LF/CRLF 换行符、行尾空白容错、先读后写校验及写入后毫秒级 Python 语法诊断。
  - 非阻塞 `Grep`（优先 `rg`，自动降级至 Python 剪枝遍历）与 `Glob`，配套文件历史快照与 `/rewind` 回滚。
  - 统一 `JobManager` 管理前后台命令，支持会话级并发准入、输出字节上限、有界历史保留及跨平台进程树回收（Windows 下集成 Job Object）。

- **分层权限控制与 OS 沙箱 (`mewcode/permissions/`, `mewcode/sandbox/`)**
  - 支持四种权限模式（`default`、`accept_edits`、`plan`、`bypass`），结合声明式 allow/ask/deny 规则、高危命令拦截与工作区路径沙箱。
  - 提供 macOS Seatbelt、Linux `bubblewrap` 与 Windows 访问隔离策略适配，以及可配置生命周期 Hooks（`mewcode/hooks/`）。

- **上下文工程与混合记忆检索 (`mewcode/context/`, `mewcode/memory/`, `mewcode/decisionlog/`)**
  - 支持工具结果溢写预算、微压缩（Micro-Compact）与摘要压缩，并在压缩后通过结构化恢复附件保持工作上下文连贯。
  - 支持层级指令文件（`MEWCODE.md`、`AGENTS.md`、按路径触发规则）、文件化长期记忆、结构化决策日志，以及可选的本地混合检索（LanceDB 向量 + FTS/BM25）。

- **MCP 协议与可扩展技能 (`mewcode/mcp/`, `mewcode/skills/`)**
  - 支持 stdio、Streamable HTTP 与 SSE 三类 MCP 传输协议，提供延迟工具发现（`ToolSearch`）、超时恢复与幂等保护。
  - 支持基于 Markdown 的自定义 Skills 与 Slash 命令系统（`mewcode/commands/`）。

- **SubAgent、Agent Teams 与 Git Worktree 隔离 (`mewcode/agents/`, `mewcode/teams/`, `mewcode/worktree/`)**
  - 内置 `general-purpose`、`explore`、`plan`、`verification` 四类子 Agent，支持上下文 Fork 与后台任务完成通知。
  - 支持多 Agent 团队协作，提供文件锁保护的共享任务板、DAG 环检测、结构化信箱协议、进程内/终端窗格（tmux / iTerm2）Worker 调度，以及 Git Worktree 隔离与安全合入工具。

- **可观测性与离线评测 (`mewcode/observability/`, `mewcode/eval/`)**
  - 对齐 OpenTelemetry GenAI 语义约定的 Span 采集（`session` / `llm` / `tool` / `compact`），自动脱敏敏感字段并导出 JSONL，内置价格表核算与 DuckDB 分析。
  - 基于 Git Worktree 隔离的离线评测框架（`evals/`），支持客观检查项、LLM-as-Judge 评分与零依赖静态 HTML 报告生成。

## 环境要求

- Python `>= 3.11`
- [uv](https://docs.astral.sh/uv/)（推荐）或 `pip`
- Git（用于 Worktree 隔离与离线评测）

## 快速开始

### 1. 安装依赖

```bash
# 使用 uv 安装（推荐）
uv sync

# 安装可选扩展：真实 token 计数（tiktoken）与本地混合记忆检索（LanceDB + fastembed）
uv sync --extra tokenizer --extra hybrid
```

或使用 `pip` 以可编辑模式安装：

```bash
pip install -e .
```

### 2. 配置模型与运行参数

在项目目录 `.mewcode/config.yaml`（或用户目录 `~/.mewcode/config.yaml`）中创建配置文件：

```yaml
providers:
  - name: anthropic-official
    protocol: anthropic
    base_url: https://api.anthropic.com
    api_key: "your-api-key-here"
    model: claude-sonnet-4-20250514
    thinking: true

permission_mode: default

execution:
  max_active: 4
  max_background: 2
  retained_completed: 128
  completed_tail_mib: 16
  resource_limits:
    enabled: false
    memory_mib: 1024
    active_processes: 32
    cpu_percent: 20

mcp_servers:
  - name: context7
    command: npx
    args: ["-y", "@upstash/context7-mcp"]

enable_coordinator_mode: false
```

### 3. 启动运行

```bash
# 启动交互式终端界面（TUI）
uv run mewcode

# 指定权限模式启动
uv run mewcode --mode accept_edits

# 无头单轮模式执行任务
uv run mewcode -p "分析 mewcode/runtime.py 的核心装配流程"

# 无头模式输出 NDJSON 流式事件
uv run mewcode -p "运行 tests/test_agent.py" --output-format stream-json

# 启动远程 Web UI（默认监听 http://localhost:18888）
uv run mewcode --remote
```

## 目录结构

```text
mewcode/
  __main__.py          # CLI 入口（TUI / 无头模式 / 远程模式 / 队友 Worker）
  agent.py             # Agent 主循环、流式处理、工具分发与自动压缩
  app.py               # Textual TUI 应用层
  client.py            # Anthropic/OpenAI 客户端、重试与多 Provider 故障转移
  runtime.py           # 统一会话运行时装配层
  agents/              # SubAgent 加载、工具过滤、上下文 Fork 与任务管理
  commands/            # Slash 命令注册、解析、补全与处理器
  context/             # Token 预算、微压缩/摘要压缩与恢复附件
  decisionlog/         # 结构化架构决策存储
  eval/                # 隔离评测调度、客观检查、裁判打分与 HTML 报告
  filehistory/         # 文件快照与 /rewind 回滚
  hooks/               # 工具调用与生命周期 Hook 引擎
  jobs/                # 统一前后台命令运行器与 Windows Job Object 封装
  mcp/                 # MCP 客户端、延迟加载、超时与崩溃恢复
  memory/              # 指令加载、会话/长期记忆、记忆治理与混合检索
  observability/       # Span 记录、JSONL 导出、成本核算与 DuckDB 分析
  permissions/         # 权限模式、声明式规则、高危拦截与路径沙箱
  sandbox/             # OS 沙箱适配器（Seatbelt / bubblewrap / Windows）
  skills/              # Skill 解析、加载与执行器
  teams/               # 多 Agent 协调器、信箱协议、共享任务板与护栏
  tools/               # 内置文件、检索、Shell、MCP、任务与 Worktree 工具
  worktree/            # Git Worktree 生命周期与安全合入
evals/                 # 评测用例、评分标准、评测脚本与示例报告
scripts/               # 基准测试与恢复能力评测脚本
tests/                 # 单元、集成与验收测试套件
```

## 开发与测试

```bash
# 运行全量测试
uv run pytest

# 运行指定模块测试
uv run pytest tests/test_agent.py tests/test_permissions.py -q
```
