# AI 支持 EwokOS 项目（`projects/ai`）

## 1. 项目概述

本项目为 EwokOS（ARM64，树莓派 3B 为首要目标）提供 AI 原生 shell 能力，并在 Linux 上以同一 Rust 核心提供用户态 `ai` 工具与 shell 集成。核心目标与约束：

- **用户态 Agent**：AI 逻辑全部位于用户态，不修改 `kernel/`；复用 EwokOS 的 libc、VFS、pipe/fork/exec 能力。
- **只提议、不自动执行**：`ai` 仅产生说明和单行命令提议（标记行 `@@EWOK_AI_CMD@@<command>`）；交互 shell 展示说明并询问 `[y/N]`，只有用户输入精确的 `y` 或 `Y`（裁剪两侧空白；`yes`/`yxxx` 一律取消）后才执行，绝不静默执行。
- **只读工具**：`read_file`、`grep`、`glob` 仅只读；`shell` 工具只生成提议；`write_file`/`edit_file` 等写工具本期禁用且未实现。
- **零外部依赖核心**：`ai-core` 使用 `#![no_std]` + `alloc`，无第三方 crate，自带严格 JSON 解析/序列化和 OpenAI 兼容适配器。
- **远程推理**：默认调用 OpenAI 兼容接口（`provider=deepseek`、`base_url=https://api.deepseek.com/v1`、`model=deepseek-chat`），支持 SSE 流式读取与 `mock` 可脚本化 provider。
- **会话与审计**：会话以 append-only JSONL 持久化（单会话 ≤256 KiB，超出从最早事件裁剪至 192 KiB）；每次请求写 `$HOME/.ai/audit.jsonl`（0700/0600、不含 API key）。
- **双平台复用**：EwokOS 侧 `/bin/ai` 为静态 aarch64 ELF，通过 `shim.c` + `libtinyhttpsc`（BearSSL）访问网络；Linux 侧 `ai` 使用 `ureq` 并通过 `ai.sh` 集成 bash/zsh `command_not_found_handle(r)`。

> **重要安全提示**：EwokOS libc 当前 `getentropy` 为非密码学软件 PRNG（SplitMix64），内核无硬件 TRNG 接口；在实现硬件熵源前，**禁止在真实树莓派目标板上使用真实 API key**（仅允许 mock / QEMU / Linux 宿主测试）。详见第 9 节与审计报告 AUD-H1。

---

## 2. 核心功能模块

### 2.1 `crates/ai-core`（共享核心，`no_std + alloc`）

| 模块 | 核心职责 |
|---|---|
| `src/types.rs` | `AiError`（含退出码映射）、`Role`、`Message`、`ContentBlock`、`ToolCall`、`SessionEvent`、`AgentOptions` 等公共类型 |
| `src/http.rs` | `HttpRequest`、`HttpResponse`、`HttpClient` trait；回调约定 `true` 继续、`false` 主动中止 |
| `src/platform.rs` | `Platform` trait：文件读写/权限/目录/时间/熵/标准输入输出抽象，供 `ai-ewokos` 与 `ai-linux` 实现 |
| `src/pathutil.rs` | 词法路径归一化、目录边界判定、`$HOME` 展开、session ID 校验（`[A-Za-z0-9_-]{1,64}`） |
| `src/config.rs` | 5 层配置合并、默认配置、allowed_roots 边界过滤、deny 列表并集、API key 读取/权限校验、mock_script 解析 |
| `src/json.rs` | 严格 JSON 解析/序列化（字符串转义、`\uXXXX`、深度 ≤64、`to_string`/`parse`/`parse_bytes`） |
| `src/context.rs` | `Context` 服务容器（配置、系统提示词、工具注册表、cwd/PATH） |
| `src/plugin.rs` | 编译期静态插件 `PromptPlugin`/`ReadOnlyToolsPlugin`/`ShellProposalPlugin` 与 `base_bundle()` |
| `src/prompt.rs` | 系统提示词四段：角色、环境、工具规则、安全规则 |
| `src/session.rs` | JSONL 会话读写、损坏尾行修复、孤儿 tool 结果裁剪、大小裁剪、`derive_messages` |
| `src/llm/mod.rs` | `LlmAdapter` trait、`MockAdapter`（计划默认 mock 规则 + mock_script 循环消费）、`redact_secret` |
| `src/llm/openai.rs` | OpenAI Chat Completions 请求构造、SSE 解析（`content`/`reasoning_content`/`tool_calls`、多行 `data:`、半行/UTF-8 跨 chunk、`[DONE]` 截断检测）、非流式 JSON 兼容解析、错误脱敏 |
| `src/tools/mod.rs` | 工具管线 `pre_execute → guards → execute → post_execute`，输出上限与参数校验 |
| `src/tools/guards.rs` | shell 提议护栏（cmdline/换行/超长/`&&`/deny_commands/`rm -r`+`/`/`dd of=`）、路径护栏（allowed_roots/deny_read_paths） |
| `src/tools/builtin.rs` | `ShellTool`、`ReadFileTool`、`GrepTool`、`GlobTool` 实现（含只读限制） |
| `src/agent.rs` | `AgentLoop`：最多 `max_steps`（默认 4）步；执行只读工具并回填；遇 `shell` 提议或无 `tool_calls` 终止；写会话事件 |
| `src/cli.rs` | `ai_cli_run(args, p, h) -> i32`：`ask`/`chat`/`session`/`config`、提示词/stdin、审计写入、退出码 0/2/3 |

### 2.2 `crates/ai-ewokos` 与 `shim.c`（EwokOS 适配层）

- `crates/ai-ewokos/src/lib.rs`：
  - 定义 `[lib] name = "ai"`、`crate-type = ["staticlib"]`；
  - 提供 libc 分配器封装、panic handler（写 stderr 并 `exit(1)`）、导出 C ABI `main`；
  - `EwokPlatform` 实现 `Platform`，`EwokHttpClient` 实现 `HttpClient`；
  - 通过 `extern "C"` 调用 `shim.c` 的 `ai_shim_*` 与 `libtinyhttpsc` 的 `Https*` 接口。
- `shim.c`：封装 EwokOS 特定系统能力（文件权限/原子写/目录、目录枚举回调、`CLOCK_REALTIME`、`getentropy`、流式读回调桥接等）。
- `Makefile`：构建 `shim.o`、交叉编译 `libai.a`、构建 `libtinyhttpsc`，并链接生成静态 `/bin/ai`。
- `libtinyhttpsc` 补丁：`BearHttpsClientOne.c/.h` 使 TLS 验证时间使用 `CLOCK_REALTIME`、失败 fail-closed；`getentropy` 改调系统真接口且失败清除状态；`BR_USE_GETENTROPY=1`。

### 2.3 `crates/ai-linux` 与 `linux/ai.sh`（Linux 用户态实现）

- `crates/ai-linux/src/main.rs`：Linux `main` 入口（读取进程 argv 并调用 `ai_cli_run`）。
- `crates/ai-linux/src/platform.rs`：`LinuxPlatform` 实现 `Platform`（std 文件/权限/目录/时间/熵/stdio）。
- `crates/ai-linux/src/http.rs`：`LinuxHttpClient`（`ureq` + `tls`，`.redirects(0)`、`.timeout(...)`、错误映射 `AiError::Http`）。
- `crates/ai-linux/src/tests.rs`：Linux 平台/HTTP/队列环境单测。
- `linux/ai.sh`：bash/zsh 集成脚本：
  - 交互 shell 未知命令时调用 `ai ask --mode shell --session linux-$$`；
  - 展示说明并询问 `[y/N]`；确认后在当前 shell 执行（bash 通过 `PROMPT_COMMAND` 主 shell drain，zsh 通过 `precmd_functions`）；
  - 批准队列 `$HOME/.ai/approved/queue-$$.cmd`（0600，原子 mktemp+mv，PID/权限/属主/控制字符校验）；
  - 支持 `EWOK_AI_SHELL=0/1`、`EWOK_AI_BIN`、`EWOK_AI_FORCE_TEST`（仅测试）。

### 2.4 EwokOS shell 桥接与配置（主仓库其他路径）

| 路径 | 说明 |
|---|---|
| `system/basic/bin/shell/ai_bridge.c` | 自然语言路由与桥接：`ai_shell_enabled`/`ai_shell_should_handle`/`ai_shell_try_handle`；pipe+fork 执行 `/bin/ai`；120s 看门狗；256 KiB 输出上限；解析 `@@EWOK_AI_CMD@@`；C 侧二次护栏；确认交互；按未引用 `;` 分段执行；C 审计 |
| `system/basic/bin/shell/shell.c`、`shell.h`、`Makefile` | 交互主循环钩子（`add_history` 前调用 `ai_shell_try_handle`）、导出 `find_exec`/`exec_segment` 供桥接复用、`SHELL_OBJS` 增加 `ai_bridge.o` |
| `hardwares/raspix/system/etc/basic/ai/ai.json` | 默认运行时配置（provider/base_url/model/timeout/max_tokens 等） |
| `hardwares/raspix/system/etc/basic/ai/policy.json` | 默认安全策略（`require_confirmation`、`deny_commands`、`disabled_tools`、`allowed_roots`、`deny_read_paths`） |

---

## 3. 代码目录结构

```text
projects/ai/
├── README.md                     # 本说明文件
├── Cargo.toml                    # workspace（ai-core / ai-ewokos / ai-linux）
├── Cargo.lock                    # 锁定依赖（支持 --locked；ai-core 无外部依赖，ai-linux 依赖 ureq 2.x）
├── Makefile                      # EwokOS 构建目标（all/host/test/clean/tinyhttpsc）
├── shim.c                        # EwokOS C shim（ai_shim_* 与 tinyhttpsc 桥接）
├── .cargo/config.toml            # aarch64-unknown-none 构建参数
├── crates/
│   ├── ai-core/                  # 共享核心（no_std + alloc，零外部 crate）
│   │   ├── Cargo.toml
│   │   └── src/
│   │       ├── lib.rs / types.rs / http.rs / platform.rs / pathutil.rs
│   │       ├── config.rs / json.rs / context.rs / plugin.rs / prompt.rs
│   │       ├── session.rs / agent.rs / cli.rs
│   │       ├── llm/{mod.rs, openai.rs}
│   │       ├── tools/{mod.rs, guards.rs, builtin.rs}
│   │       └── tests.rs / tests_contract.rs / testutil.rs
│   ├── ai-ewokos/                # EwokOS 平台适配 + staticlib + main 入口
│   │   ├── Cargo.toml
│   │   └── src/lib.rs
│   └── ai-linux/                 # Linux 平台实现
│       ├── Cargo.toml
│       └── src/{main.rs, platform.rs, http.rs, tests.rs}
└── linux/
    └── ai.sh                     # bash/zsh 集成脚本
```

主仓库相关文件：

```text
system/basic/bin/shell/
├── shell.c / shell.h / Makefile  # 交互钩子与 find_exec/exec_segment 导出
└── ai_bridge.c                   # AI shell 桥接与二次护栏

hardwares/raspix/system/etc/basic/ai/
├── ai.json
└── policy.json

projects/browser/libs/ewebview/libtinyhttpsc/
├── include/tinyhttpsc/BearHttpsClientOne.h
└── src/BearHttpsClientOne.c      # 本项目 TLS 时间/熵源补丁
```

> 内部审计与规范文档位于工作区 `.trae/documents/`（被 `.gitignore` 忽略，不随仓库分发）：
> `AI支持EwokOS内核执行计划.md`、`AI支持EwokOS代码审计报告.md`、`AI支持EwokOS后续开发代码规范.md`。

---

## 4. 环境配置步骤

### 4.1 构建环境（EwokOS 交叉编译）

1. **工具链**：确保 aarch64 裸机工具链可用，构建命令前设置：
   ```bash
   export PATH=/opt/aarch64-none-elf/bin:$PATH
   ```
2. **Rust 工具链**：安装 nightly/稳定 Rust 与裸机 target：
   ```bash
   rustup target add aarch64-unknown-none
   rustc --version && cargo --version
   ```
3. **依赖锁定**：仓库包含 `projects/ai/Cargo.lock`；首次构建需能访问 crates.io 下载 `ureq`（仅 Linux 目标；`ai-ewokos` 交叉构建不需要网络）。建议使用 `--locked` 保证可复现。
4. **代码位置**：EwokOS SDK 头文件与库由 `hardwares/raspix/system` 的 `make x` 生成（`build_aarch64` 目录）；`projects/ai/Makefile` 依赖 `../make.inc` 与 `$(SDK_DIR)`。

### 4.2 构建命令

在 `hardwares/raspix/system/` 下执行（顺序固定）：

```bash
export PATH=/opt/aarch64-none-elf/bin:$PATH
# 全量构建系统与镜像
make x            # 构建系统/镜像基础设施（含网络链 libsocket、libtinyhttpsc 等）
make projs ai     # 仅构建 projects/ai 并合并到 rootfs
make sd           # 打包 root_aarch64.img（约 4 分钟）

# 仅修改 projects/ai 交叉代码后：
make projs ai && make sd
```

约束：
- **不要在 `make projs ai` 之后再执行 `make x`**（会覆盖合并结果/回退构建顺序）。
- 若修改了 `system/basic/bin/shell/*`、`hardwares/raspix/system/etc/basic/ai/*` 等系统组件，需重新执行 `make x` → `make projs ai` → `make sd`。
- 子模块 `projects`、`hardwares` 与嵌套子模块 `projects/browser/libs/ewebview` 需在对应版本（见仓库 gitlink）。

独立构建/测试 `projects/ai`：

```bash
cd projects/ai

# 交叉构建 ai-ewokos 静态库（host 需安装 aarch64-unknown-none target）
cargo build --release --locked --target-dir /tmp/ai-target --target aarch64-unknown-none -p ai-ewokos

# Linux 二进制
cargo build --release --locked --target-dir /tmp/ai-target -p ai-linux
# 产物：/tmp/ai-target/release/ai

# host 单元测试（不依赖交叉工具链）
cargo test --locked --target-dir /tmp/ai-core-test -p ai-core
cargo test --locked --target-dir /tmp/ai-linux-test -p ai-linux

# Makefile 快捷目标（等价于不带 --locked/target-dir 的形式，推荐正式验证用上面的显式命令）
make host    # cargo build --release -p ai-linux
make test    # cargo test -p ai-core
make clean
```

### 4.3 运行时配置（两平台通用）

配置文件查找与合并顺序（后者覆盖前者）：

1. 内置默认值（`config.rs` 常量，与 `ai.json` 模板一致）
2. `/etc/ai/ai.json`
3. `/etc/ai/policy.json`
4. `$HOME/.ai/ai.json`
5. `$HOME/.ai/policy.json`

`$HOME` 展开规则：字符串/数组中的 `$HOME` 前替换为真实 `HOME`；未设置 `HOME` 回退 `/home/root`。

默认 `ai.json`（`hardwares/raspix/system/etc/basic/ai/ai.json`）：

```json
{
  "provider": "deepseek",
  "base_url": "https://api.deepseek.com/v1",
  "model": "deepseek-chat",
  "max_tokens": 512,
  "temperature": 0,
  "timeout_ms": 30000,
  "max_steps": 4,
  "session_dir": "$HOME/.ai/sessions"
}
```

默认 `policy.json`（`hardwares/raspix/system/etc/basic/ai/policy.json`）：

```json
{
  "require_confirmation": true,
  "deny_commands": [
    "reboot", "halt", "poweroff", "shutdown", "mkfs",
    "passwd", "su", "sudo", "mount", "umount"
  ],
  "disabled_tools": ["write_file", "edit_file"],
  "allowed_roots": ["$HOME", "/tmp"],
  "deny_read_paths": [
    "$HOME/.ai/key",
    "$HOME/.ai/sessions",
    "$HOME/.ai/audit.jsonl"
  ]
}
```

补充说明：
- `allowed_roots` 以 `/etc/ai/ai.json` 提供的根目录为边界过滤，仅保留落入其中的候选根；`deny_read_paths` 取 5 层配置的并集并优先于 allowed_roots；`deny_commands` 取 5 层并集；`disabled_tools` 默认禁用写工具。
- `mock_script` 可选：非空字符串数组，按会话内请求顺序循环消费；元素可为字符串（命令提议）或 `{"text": "..."}`/`{"command": "..."}`；仅配置 `mock_script` 未显式配置 provider 时也会以 mock 运行。
- **API key 配置**（优先级从高到低）：
  1. 环境变量 `EWOK_AI_API_KEY`（非空直接使用，不回写、不打印）；
  2. key 文件路径（默认 `$HOME/.ai/key`，可由配置 `api_key_file` 修改）；文件权限必须满足 `mode & 0o077 == 0`（推荐 `chmod 600 $HOME/.ai/key`），否则报错 exit 2。
- **EwokOS 网络与时间（真机）**：
  - 默认 `/etc/xwin/init.rd` 中 `wland`/`netd`/`telnetd`/`sshd` 为注释状态；真机测试时仅在测试设备本地配置 `/etc/wlan/network.json` 并临时启用相关服务，不要修改仓库默认 `init.rd`。
  - DNS 固定为 `223.5.5.5`（优先）、`8.8.8.8`；需确保 DNS/出网可达。
  - 证书校验使用 `CLOCK_REALTIME`，真机需先通过 `timed`/NTP 校时（时间停在 1970 会导致证书有效期校验 fail-closed）。
  - **熵源门禁**：当前 libc `getentropy` 为非密码学 PRNG，真机不得使用真实 API key（见第 9 节）。
- **Linux**：`ai` 使用系统 `$HOME` 与常规文件权限；凭证放置同上（`$HOME/.ai/key` 0600 或 `EWOK_AI_API_KEY`）。

---

## 5. 运行指南

### 5.1 CLI 使用（EwokOS `/bin/ai` 与 Linux `ai` 一致）

```text
Usage:
  ai ask [--mode shell] [--session ID] [--provider P] [--thinking | --thinking-full | --no-thinking] [prompt]
  ai chat [--session ID] [--provider P] [--thinking | --thinking-full | --no-thinking]
  ai session list
  ai session show <ID>
  ai model [show]
  ai model set [--url URL] [--model MODEL] [--api-key-stdin]
  ai config
provider P: deepseek | openai | mock; session ID: [A-Za-z0-9_-]{1,64}
```

| 命令 | 行为与退出码 |
|---|---|
| `ai ask [--mode shell] [--session ID] [--provider P] [--thinking\|--thinking-full\|--no-thinking] [prompt]` | 无 `[prompt]` 时从 stdin 读到 EOF（上限 1 MiB），有 `[prompt]` 时不读 stdin；`--provider` 覆盖配置；`--mode shell` 时 stdout 末行为 `@@EWOK_AI_CMD@@<单行命令>`（无提议则无标记行）；成功 0，参数/配置/密钥/会话/JSON/IO/护栏错误 2，网络/TLS/超时/API 错误 3 |
| `ai chat [--session ID] [--provider P]` | 多轮 REPL，逐行读 stdin；处理到 EOF、`exit`、`quit` 正常退出 0；显示 `proposed command: ...`（若有提议） |
| `ai session list` | 列出 `$HOME/.ai/sessions/*.jsonl` 摘要：`<id>\tevents=<n>\tlast_ts=<ms>\t<首条用户消息摘要>`；目录不存在返回 0 |
| `ai session show <ID>` | 展示会话事件（`session: ...`、`user [...]`、`assistant [...]`、`tool_call[...]`、`tool[...]`）；非法 ID/不存在返回 2 |
| `ai model [show]` | 输出当前模型配置（`provider`、`base_url`、`model`、`api_key_source`），不显示 key 明文 |
| `ai model set [--url URL] [--model MODEL] [--api-key-stdin]` | 更新 `$HOME/.ai/ai.json`（保留其他字段）并可选项写入 API key 文件（默认 `$HOME/.ai/key`，0600）。密钥通过 `--api-key-stdin` 从 stdin 读取并关闭终端回显；命令行 `--api-key KEY` 已禁用，避免密钥暴露在进程参数中。`--url` 必须为 HTTPS；无参数至少提供一项；不打印 key |
| `ai config` | 输出公开配置 JSON（不含 key 明文，只含 `api_key_source` 来源标签）；配置警告写到 stderr 并返回 0 |
| 启动检查（`ask`/`chat`） | 运行前检查默认模型是否可用：provider 非 `mock` 时需有效 HTTPS `base_url`、模型名与可读 API key；不可用且 stdin 为 TTY 时自动进入交互式配置向导（Base URL/Model/API Key，回车接受默认值）并保存配置；非 TTY 环境返回退出码 2 并提示 `ai model set` |

**`ask`/`chat` 思维链与工具进度交互展示**：所有交互信息只写 `stderr`，不污染 `stdout` 的答案或 `@@EWOK_AI_CMD@@` 标记。默认 `EWOK_AI_THINKING=auto`：当 `stderr` 是 TTY（本地终端、PTY、shell 桥接子进程）时自动开启，否则保持安静。界面使用纯 ASCII 标签与回车单行刷新（无 ANSI 光标移动/颜色码，兼容 EwokOS 控制台与串口）：SSE 流式推理实时刷新步骤、耗时与思考字符数状态行；每轮结束后在 `stderr` 输出缩进隔离的 `[thinking]` 区块；工具调用显示 `[tool]` 开始/结果（`shell` 明确标为 `propose command`，确认前不执行）；最终答案前输出 `[answer]` 分隔行。模型输出文本先对 API key 全文脱敏并写入会话/显示（`OpenAiAdapter` 统一处理），TUI 侧再脱敏一次并过滤 ESC/C0/C1 控制字符；默认预览最长取头 4096 + 尾 1024 字符，`--thinking-full` 或 `EWOK_AI_THINKING=full` 显示至 65536 字符上限。`--no-thinking` 或 `EWOK_AI_THINKING=0` 可关闭；`--thinking` 或 `EWOK_AI_THINKING=1` 在非 TTY 也强制输出。注意：DeepSeek 的 `deepseek-chat` 为非思考模式模型（不返回 `reasoning_content`），界面会显示状态与工具步骤并提示无推理内容；要查看真实思维链请用 `ai model set --model deepseek-reasoner` 切换到推理模型。

示例：

```bash
# 使用 mock provider 验证提议流程（无需网络/密钥）
ai ask --provider mock --mode shell "list files"
# 输出说明 + 末行：@@EWOK_AI_CMD@@ls

# 从 stdin 输入 prompt
echo "show current directory" | ai ask --provider mock --mode shell --session demo

# 多轮对话 / 会话查看
ai chat --provider mock --session demo
ai session list
ai session show demo

# 设置模型地址、模型与 API key
printf '%s\n' 'sk-...' | ai model set --url https://api.deepseek.com/v1 --model deepseek-chat --api-key-stdin
ai model

# 查看当前生效配置（不含 key）
ai config
```

### 5.2 EwokOS 交互 shell 自动路由

- 在交互 shell 中输入自然语言（或未知命令）时自动调用 `/bin/ai ask --mode shell --session shell-<pid>`：
  - 已存在命令正常执行；
  - `!` 前缀强制按 shell 命令执行（剥离 `!` 后交给原 shell）；
  - 含未引用 `;`/`|`/`&`/`>`/`<` 的输入按原 shell 语法处理，不触发 AI；
  - `exit`/`cd`/`export`/`history`/`set_stdio` 内建命令、绝对/相对路径命令不触发 AI；
  - `-c` 一次性命令、脚本模式、管道 stdin 不触发 AI；本地 TTY 与交互式 SSH/telnet 登录 shell（`CONSOLE_ID=ssh/telnet`，即使 sshd/telnetd 使用管道 stdin）会启用自动路由。
- AI 输出：非标记行直接展示解释；若末段存在 `@@EWOK_AI_CMD@@<cmd>` 提议：
  1. 先经过 C 侧二次护栏（拒绝换行/`&&`/超 1024B/deny_commands/`rm -rf /`/`dd of=` 等）；被拒时打印原因，不执行；
  2. 打印 `AI proposes to execute: <cmd>` 并询问 `Execute? [y/N] `；
  3. 仅精确输入 `y`/`Y`（裁剪两侧空白）确认后按未引用 `;` 分段调用 `exec_segment` 在当前 shell 执行（内建命令在父 shell 生效）；`yes`/`yxxx` 等其他输入打印 `Cancelled`；
  4. 每次桥接决策写 C 审计行到 `$HOME/.ai/audit.jsonl`（字段 `event`/`exec`/`cmd`/`accepted`/`ts`，`event` 为 `shell_bridge`）；
  5. `/bin/ai` 缺失、非 0 退出、超时（120s 看门狗）或无自然语言回复时回退原路径（如 `'<cmd>' not found!`），不挂起 shell。

### 5.3 QEMU 调试（raspi3b）

```bash
# 使用镜像副本或 -snapshot，避免污染正式镜像
cp hardwares/raspix/system/root_aarch64.img /tmp/root_aarch64_test.img
cd hardwares/raspix/kernel
qemu-system-aarch64 -M raspi3b -kernel kernel8.img \
  -drive file=/tmp/root_aarch64_test.img,format=raw,if=sd \
  -display none -serial null -serial mon:stdio
# 登录：root / root
```

说明：QEMU `raspi3b` 无 WiFi 模型，无法在 QEMU 中验证板载网络/真实 API；可使用 mock 配置验证桥接、确认、审计、护栏与回退。串口输入建议分块慢发（单条 >100B 高速灌入可能丢字节）。

### 5.4 Linux shell 集成

```bash
# 1. 构建 ai 并安装到 PATH
cargo build --release --locked --target-dir /tmp/ai-target -p ai-linux
install -m 755 /tmp/ai-target/release/ai ~/.local/bin/ai   # 确保 ~/.local/bin 在 PATH

# 2. 配置凭证（二选一）
export EWOK_AI_API_KEY="sk-..."            # 或
install -d -m 700 ~/.ai && install -m 600 /path/to/key ~/.ai/key

# 3. 在 ~/.bashrc 或 ~/.zshrc 中 source
source /path/to/ewokos/projects/ai/linux/ai.sh

# 4. 可选环境变量
export EWOK_AI_SHELL=0        # 关闭 AI hook
export EWOK_AI_BIN=ai         # 指定 ai 路径
```

交互式 bash/zsh 中直接输入自然语言即可触发；确认后命令在当前 shell 执行（`cd`/`export` 生效）。脚本实现要点：
- bash：`command_not_found_handle` 在子 shell 中确认 `y` 后原子写入 `$HOME/.ai/approved/queue-$$.cmd`（0600），由主 shell `PROMPT_COMMAND`（`_ewok_ai_drain_approved`）认领校验后在主 shell `eval`；
- zsh：`command_not_found_handler` + `precmd_functions` 完成相同流程；
- 取消（`n`/空/EOF/Ctrl-D）不写入、不执行、不残留；
- 早退 127 时输出 `<cmd>: command not found`；
- 仅允许交互式 shell，脚本/`-c`/非 tty 默认不触发。

### 5.5 产物与日志位置

| 项目 | 路径/说明 |
|---|---|
| 正式镜像 | `hardwares/raspix/system/root_aarch64.img` |
| 构建根目录 | `hardwares/raspix/system/build_aarch64/`（`bin/ai`、`bin/shell`、`etc/ai/*.json`） |
| 会话文件 | `$HOME/.ai/sessions/<session-id>.jsonl`（0600） |
| 审计日志 | `$HOME/.ai/audit.jsonl`（0600；Rust 字段 `ts/session/provider/model/prompt_summary/proposal/error`；C 桥接行含 `event: shell_bridge`） |
| 批准队列（Linux） | `$HOME/.ai/approved/queue-$$.cmd`（0600，主 shell 认领后删除） |
| API key | `$HOME/.ai/key`（0600）或 `EWOK_AI_API_KEY` |

---

## 6. 关键接口/函数使用说明

### 6.1 Rust 核心接口

#### `HttpClient`（`src/http.rs`）

```rust
pub struct HttpRequest {
    pub url: String,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
    pub timeout_ms: u64,
}
pub struct HttpResponse { pub status: u16, pub error_code: i32 }

pub trait HttpClient {
    fn post(
        &mut self,
        req: &HttpRequest,
        on_chunk: &mut dyn FnMut(&[u8]) -> bool,
    ) -> Result<HttpResponse, AiError>;
}
```

- `on_chunk` 返回 `true` 继续接收，返回 `false` 主动中止；
- EwokOS 适配约定：tinyhttpsc 回调返回 `0` 继续/非 0 中止，平台层负责把 `true → 0`、`false → -1` 并记录 `user_aborted`；主动中止后正常返回 `Ok(HttpResponse)`，仅非主动中止的非 0 才返回 `Err(AiError::Http)`；
- `status` 非 2xx、`error_code != 0` 或传输失败均错误（CLI 映射 exit 3）；错误消息必须用 `redact_secret` 脱敏。

#### `Platform`（`src/platform.rs`）

| 方法 | 说明 |
|---|---|
| `read_file(path, max_bytes) -> Result<Vec<u8>, AiError>` | 读取文件字节；超过 `max_bytes` 或不存在返回 `Io` 错误 |
| `write_file_0600(path, data) -> Result<(), AiError>` | 原子写 0600（先写 `path.tmp` 再 `rename` 覆盖） |
| `append_file_0600(path, data) -> Result<(), AiError>` | 以 0600 追加（不存在则创建） |
| `mkdirs_0700(path) -> Result<(), AiError>` | 递归创建 0700 目录，已存在返回 `Ok` |
| `rename(from, to) -> Result<(), AiError>` | 重命名并覆盖目标 |
| `list_dir(path) -> Result<Vec<String>, AiError>` | 列出目录条目名（不含 `.`/`..`） |
| `file_mode(path) -> Result<u32, AiError>` | 返回权限位（key 校验使用 `mode & 0o077`） |
| `getcwd() -> Result<String, AiError>` | 当前绝对工作目录 |
| `getenv(key) -> Option<String>` | 读取环境变量 |
| `time_ms() -> u64` | 当前 epoch 毫秒 |
| `sleep_ms(ms) -> Result<(), AiError>` | 休眠 |
| `entropy(buf: &mut [u8]) -> Result<(), AiError>` | 填充熵随机字节 |
| `read_stdin(buf: &mut [u8]) -> Result<usize, AiError>` | 读标准输入，返回字节数，`0` 为 EOF |
| `write_stdout(data) -> Result<(), AiError>` | 全部写完或错误 |
| `write_stderr(data) -> Result<(), AiError>` | 默认转发 `write_stdout`，平台层应覆盖为 fd 2 |
| `is_stdin_tty() -> bool` | stdin 是否为 TTY（配置向导交互判定），默认 `false` |
| `is_stderr_tty() -> bool` | stderr 是否为 TTY（思维链/进度 TUI 自动开关判定），默认 `false` |

> `Platform` 在计划原 14 个方法外增加了 `read_stdin`/`write_stdout`/`write_stderr`（见审计报告 AUD-D1）、`is_stdin_tty`/`is_stderr_tty`（默认返回 `false`，Linux/EwokOS 分别用 `is_terminal`/`isatty` 实现），用于保持 `ai_cli_run` 签名不变、支持内存测试并隔离 TTY UI。

#### `ai_cli_run`（`src/cli.rs`）

```rust
pub fn ai_cli_run(mut args: Vec<String>, p: &mut dyn Platform, h: &mut dyn HttpClient) -> i32
```

- `args` 可以是 `argv[1..]`（首元素为子命令）或完整 `argv`（首元素为可执行文件路径，自动识别）；
- 返回进程退出码（0/2/3），**不调用 `exit`**；
- EwokOS `ai-ewokos` 与 Linux `ai-linux` 的 `main` 均直接调用本函数；
- 测试可在内存 `MemPlatform`/`MockHttp` 上直接调用（见 `tests_contract.rs`）。

#### 配置与密钥（`src/config.rs`）

```rust
pub struct Config { /* provider, base_url, model, max_tokens, temperature,
                       timeout_ms, max_steps, session_dir, api_key_file,
                       mock_script, require_confirmation, deny_commands,
                       disabled_tools, allowed_roots, deny_read_paths, warnings */ }

impl Config {
    pub fn load(p: &mut dyn Platform) -> Result<Config, AiError>;
    pub fn load_api_key(&self, p: &dyn Platform) -> Result<(String, KeySource), AiError>;
    pub fn to_public_json(&self, api_key_source: &str) -> JsonValue;
    pub fn api_key_source_label(&self, p: &dyn Platform) -> String;
}
```

- `Config::load` 按 5 层顺序合并并记录 `warnings`；`load_api_key` 环境变量优先，否则读 key 文件并校验 `mode & 0o077 == 0`；
- 注意：当前未强制校验 `base_url` 为 HTTPS（审计报告 AUD-H2，后续应修复）。

#### 会话（`src/session.rs`）

```rust
pub const SESSION_MAX_BYTES: usize = 256 * 1024;
pub const SESSION_TRIM_TARGET_BYTES: usize = 192 * 1024;

pub struct Session { /* ... */ }
impl Session {
    pub fn open(p: &mut dyn Platform, dir: &str, id: &str) -> Result<Session, AiError>;
    pub fn append(&mut self, p: &mut dyn Platform, event: SessionEvent) -> Result<(), AiError>;
}
pub fn derive_messages(events: &[SessionEvent]) -> Vec<Message>;
```

- `open`：不存在时创建空文件；存在时逐行解析，丢弃并截去不完整/损坏尾行，重建会话；读取上限 64 MiB；
- `append`：追加一行 JSON；若超过 256 KiB，从最早事件裁剪至 192 KiB 并原子重写文件；裁剪时清理孤儿 `ToolResult`；
- 会话事件类型：`User`、`Assistant`、`ToolResult`（带 `ts`、`text`/`content`、`tool_calls`）。

#### LLM 适配器（`src/llm/mod.rs`、`openai.rs`）

```rust
pub trait LlmAdapter {
    fn complete(
        &mut self,
        opts: &AgentOptions,
        messages: &[Message],
        tools: &[ToolSpec],
        http: &mut dyn HttpClient,
    ) -> Result<LlmResponse, AiError>;
}
```

- `OpenAiAdapter`：POST `{base_url}/chat/completions`，请求头 `Content-Type: application/json`、`Authorization: Bearer <key>`，`stream: true`；解析 SSE 的 `content`/`reasoning_content`/`tool_calls`，合并多行 `data:`，处理跨 chunk 半行/UTF-8，要求 `[DONE]` 否则按截断错误；兼容非流式 JSON 响应（首个非空字符为 `{` 时）；错误片段长度 ≤200 字符并脱敏。
- `MockAdapter`：未配置 `mock_script` 时，输入含 `"list"`（不区分大小写）或计划约定的中文关键词（源码中以 `\u{5217}\u{51fa}` 表示）返回提议 `ls`，否则返回纯文本 `MOCK_OK`；配置 `mock_script` 时按顺序循环消费（字符串为命令提议，`{"text": ...}` 为纯文本，`{"command": ...}` 为命令；`error` 步骤返回 HTTP 错误）。

#### 工具与护栏（`src/tools/`）

- `ToolRegistry::execute_pipeline(...)`：唯一对外执行入口，顺序为 `pre_execute → guards（权限/参数）→ execute → post_execute（结果截断/包装）`；
- 内置工具：
  - `shell`：仅返回提议命令，不执行；
  - `read_file`：最大读取 64 KiB（`read_file(..., 65536 + 1)` 判限），拒绝目录/越界/deny 路径；
  - `grep`：字面量子串搜索，深度 ≤8、文件数 ≤500、总输出 ≤256 KiB；单文件最多扫描 512 KiB；
  - `glob`：`*`/`**` 通配，深度 ≤8、匹配数 ≤500、总输出 ≤256 KiB；
- `guards.rs`：`check_shell_command`/`guard_shell_command`、`check_read_path`、`parse_cmain_args` 等；与 C 侧解析语义保持同步（修改 `shell.c` 解析时三处必须同步）。

### 6.2 C `shim.c` 与 `ai-ewokos` FFI

Rust 侧在 `ai-ewokos/src/lib.rs` 中声明并调用以下 C 函数（签名必须与 `shim.c`/tinyhttpsc 头文件逐项一致）：

| 函数 | 说明 |
|---|---|
| `ai_shim_stat_mode(path, &mode)` / `ai_shim_chmod_0600(path)` | 读取权限位/收紧 0600 |
| `ai_shim_unlink(path)` / `ai_shim_rename(from, to)` | 删除/重命名 |
| `ai_shim_open_read(path)` / `ai_shim_open_write_0600(path, append)` | 打开文件；写文件强制 0600 |
| `ai_shim_read_once(fd, buf, len)` / `ai_shim_write_all(fd, buf, len)` | 单次读/循环写全部 |
| `ai_shim_mkdir_p_0700(path, tighten_existing)` | 递归建目录并收紧权限 |
| `ai_shim_list_dir(path, cb, user_data)` | 目录枚举回调 |
| `ai_shim_getcwd` / `ai_shim_clock_realtime_ms` / `ai_shim_sleep_ms` / `ai_shim_getentropy` | 环境/时间/休眠/熵 |
| `ai_shim_setenv` | 设置环境变量（内部使用） |
| `ai_shim_https_read_body_stream(fn, req, resp, user_cb, user_data)` | 将 tinyhttpsc 流回调桥接到 Rust：`true→0` 继续，`false→-1` 并记录 `user_aborted` |

tinyhttpsc 调用约束：`HttpsRequestSetMaxRedirections(req, 0)`、不调用 `HttpsRequestSetInsecure`、`HttpsRequestSetTimeout` 设置超时；`HttpsRequestSendBodyStr`/AddHeader 遵循库复制语义；`HttpsResponseError` 返回 `bool`、`GetStatusCode` 返回 `int`。

### 6.3 Shell 桥接接口（`system/basic/bin/shell/ai_bridge.c`）

| 函数 | 说明 |
|---|---|
| `int ai_shell_enabled(int fd_in, const char* oneshot)` | 是否启用 AI 路由：`oneshot != NULL` 或 `_script_mode` 返回 0；`EWOK_AI_SHELL=0` 关闭；`=1` 强制（`fd_in == 0`）；否则要求 `fd_in == 0`，且在本地 TTY（`isatty(0) == 1`）或交互式远程登录（`CONSOLE_ID` 为 `ssh`/`telnet`）时返回 1 |
| `int ai_shell_should_handle(char* cmd)` | 判断输入是否走 AI：剥离前导空白；`!` 前缀剥离 `!` 并返回 0（交原 shell）；空行/`#` 注释、含未引用 `;|&><`、内建命令、绝对/相对路径命令、`find_exec` 可找到的命令返回 0；否则返回 1 |
| `int ai_shell_try_handle(char* cmd, int fd_in, const char* oneshot)` | 在交互主循环 `add_history` 前调用；返回 1 表示已完整处理（含用户取消/护栏拒绝/纯文本回答），返回 0 表示回退原 shell 路径 |
| `static int guard_proposal(const char* cmd, char* reason, size_t rsz)` | C 侧二次护栏：空命令、>1024B、换行/`\r`、含 `&&`、逐段首 token deny_commands、`rm` 递归 + `/` 目标、`dd of=` |
| `static void bridge_audit(const char* cmd, int accepted, int exec_flag)` | 追加 C 审计 JSON 行（`event/exec/cmd/accepted/ts`）到 `$HOME/.ai/audit.jsonl`（0700/0600），失败仅告警 |
| `find_exec` / `exec_segment`（由 `shell.c` 导出） | 桥接复用 shell 的 PATH 查找与单段执行逻辑，确保内建命令在父 shell 生效 |

标记协议：AI 输出末段 `@@EWOK_AI_CMD@@<单行命令>`；桥接仅取最后一个标记行的命令作为提议，其余行作为说明打印；无标记行时按纯文本回答处理并返回 1（不回退 `not found!`）。

### 6.4 Linux 脚本接口（`projects/ai/linux/ai.sh`）

| 函数 | 说明 |
|---|---|
| `_ewok_ai_shell_common()` | 公共处理流程：非交互/关闭/递归保护判定 → 调 `ai ask --mode shell` → 解析标记 → 控制字符/`&&` 检查 → 展示/确认 → 入队（bash/zsh 子 shell）或直接执行 |
| `_ewok_ai_enqueue_approved()` | 原子写 `$HOME/.ai/approved/queue-$$.cmd`（0600、mktemp+mv、两行 PID+命令） |
| `_ewok_ai_drain_approved()` | bash `PROMPT_COMMAND`/zsh `precmd_functions` 钩子：认领队列、校验属主/权限/格式/NUL/控制字符、删除后 `eval`，保留进入时 `$?` |
| `_ewok_ai_approved_dir()` | 校验/创建 0700 批准目录（拒绝符号链接、校验 EUID 属主） |
| `_ewok_ai_has_bad_ctrl()` | 检测控制字符（除 `\t` 外 C0/DEL） |
| `command_not_found_handle()` / `command_not_found_handler()` | bash/zsh 入口，委托 `_ewok_ai_shell_common` |
| `_ewok_ai_not_found_msg()` | 早退 127 时输出原生风格 `<cmd>: command not found` |

---

## 7. 测试与验证

- **host 单测**：`ai-core` 覆盖 Host 1–9 契约（含 mock、SSE 跨 chunk/多行/截断、JSON 边界、配置合并/key 权限、session 修复/裁剪、工具限额/护栏、错误脱敏/退出码）当前 48 项通过；`ai-linux` 7 项通过。
- **C 桥接测试**：宿主机 C 单测与 QEMU Q1–Q10 / G1–G4 验证（脚本与日志可按审计记录在 `/tmp` 下；QEMU 需使用镜像副本+`-snapshot`）。
- **Linux PTY 回归**：真实 bash 与 zsh 交互派发、父 shell `cd/export` 持久、取消无残留、队列对抗（权限/符号链接/伪造多行/NUL/PID）、`-c`/非交互回退。
- **护栏对拍**：修改 `guards.rs` 或 `ai_bridge.c` 时必须运行 C/Rust 差分与随机变异测试（危险样本绕过数必须为 0）。
- **构建一致性**：确认正式镜像、`build_aarch64/bin/ai`、`bin/shell`、`etc/ai/*.json` 与源码一致且镜像不含 API key；`/bin/ai` 为静态 ELF。

示例测试命令见 4.2 节。测试失败/文案变更时同步更新测试断言与文档（代码注释/提示/日志/错误统一英文，源文件不得出现 CJK 字符）。

---

## 8. 开发约束与代码规范

- 完整规范见 `.trae/documents/AI支持EwokOS后续开发代码规范.md`（内部文档）；要点：
  - 代码注释、提示、日志、错误、系统提示词统一英文；协议常量/标识符/JSON 字段保持原样；
  - `ai-core` 保持 `no_std + alloc`、零外部依赖、`forbid(unsafe_code)`；库代码禁止 `unwrap`/`expect`/`panic!`；外部输入必须做长度/深度/数量上限；
  - 平台差异只放在 `ai-ewokos`/`ai-linux`；`shell.c`、`cmain.c`、`guards.rs`、`ai_bridge.c` 的解析语义必须同步；
  - AI 只提议不自动执行；`write_file`/`edit_file` 等写工具保持禁用；
  - 修改系统组件后严格按 `make x` → `make projs ai` → `make sd` 顺序构建；不修改 `kernel/`。

---

## 9. 已知限制与安全说明（摘自审计报告）

1. **熵源门禁（高）**：EwokOS libc `getentropy` 为非密码学软件 PRNG；真机使用真实 API key 前需实现硬件 TRNG/内核熵池或保持禁用真实 key（AUD-H1）。
2. **`base_url` 未强制 HTTPS（高）**：当前配置入口未校验 scheme，Linux `ureq` 可能明文 HTTP 携带 key；建议在配置加载与请求构造处强制 `https://`（AUD-H2）。
3. **C 护栏未检查重定向目标**：`> /path` 空 stage 被放行且 `shell.c` 仍会截断目标；建议拒绝或校验重定向（AUD-M2）。
4. **符号链接/临时文件加固**：`.tmp` 固定路径、`mkdirs_0700`/`mkdir_p_0700` 对符号链接校验不足、路径 guard 未解析符号链接（AUD-M3/M4）。
5. **审计缺少 `logd` klog 摘要**（AUD-M1）；自定义 `session_dir` 未自动加入 `deny_read_paths`（AUD-M8）；Linux `ai.sh` 缺少二次 deny 护栏（AUD-M9）；zsh `-i -c` 队列残留（AUD-M5）；C 兜底 deny 名单硬编码（AUD-M6）。
6. **默认网络服务**：`init.rd` 中 `wland`/`netd` 默认注释；真机需本地启用并校时（`timed`/NTP），否则证书校验 fail-closed。
7. **其他**：审计报告还包含测试有效性（如多行 SSE 用例）、`Session::open` 在 `session list` 的修复副作用、构建产物遗留等低风险项，完整清单见 `AI支持EwokOS代码审计报告.md`。

---

## 10. 相关文档

- 执行计划：`.trae/documents/AI支持EwokOS内核执行计划.md`
- 审计报告：`.trae/documents/AI支持EwokOS代码审计报告.md`
- 代码规范：`.trae/documents/AI支持EwokOS后续开发代码规范.md`
