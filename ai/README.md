# AI Support for EwokOS (`projects/ai`)

## 1. Overview

This project provides AI-native shell capabilities for EwokOS (ARM64, with Raspberry Pi 3B as the primary target), and on Linux provides a user-space `ai` tool and shell integration built on the same Rust core. Core goals and constraints:

- **User-space Agent**: All AI logic resides in user space; `kernel/` is not modified. The project reuses EwokOS's libc, VFS, and pipe/fork/exec capabilities.
- **Propose-only, never auto-execute**: `ai` only produces explanations and single-line command proposals (marker line `@@EWOK_AI_CMD@@<command>`); the interactive shell displays the explanation and asks `[y/N]`, and executes only after the user enters an exact `y` or `Y` (surrounding whitespace trimmed; `yes`/`yxxx` are cancelled). It never executes silently.
- **Read-only tools**: `read_file`, `grep`, and `glob` are read-only; the `shell` tool only generates proposals; write tools such as `write_file`/`edit_file` are disabled and unimplemented in this phase.
- **Zero-external-dependency core**: `ai-core` uses `#![no_std]` + `alloc`, has no third-party crates, and ships its own strict JSON parser/serializer and OpenAI-compatible adapter.
- **Remote inference**: By default calls an OpenAI-compatible interface (`provider=deepseek`, `base_url=https://api.deepseek.com/v1`, `model=deepseek-chat`), supports SSE streaming reads, and has a scriptable `mock` provider.
- **Sessions and audit**: Sessions are persisted as append-only JSONL (single session ≤256 KiB; when exceeded, the oldest events are trimmed down to 192 KiB); every request writes to `$HOME/.ai/audit.jsonl` (0700/0600, no API key included).
- **Dual-platform reuse**: On EwokOS, `/bin/ai` is a static aarch64 ELF that accesses the network through `shim.c` + `libtinyhttpsc` (BearSSL); on Linux, `ai` uses `ureq` and integrates with bash/zsh `command_not_found_handle(r)` via `ai.sh`.

> **Important security notice**: The current EwokOS libc `getentropy` is a non-cryptographic software PRNG (SplitMix64), and the kernel has no hardware TRNG interface. Before a hardware entropy source is implemented, **using a real API key on real Raspberry Pi target hardware is forbidden** (mock / QEMU / Linux host testing only). See Section 9 and audit item AUD-H1 for details.

---

## 2. Core Functional Modules

### 2.1 `crates/ai-core` (shared core, `no_std + alloc`)

| Module | Core responsibility |
|---|---|
| `src/types.rs` | Public types such as `AiError` (including exit-code mapping), `Role`, `Message`, `ContentBlock`, `ToolCall`, `SessionEvent`, and `AgentOptions` |
| `src/http.rs` | `HttpRequest`, `HttpResponse`, and the `HttpClient` trait; callback convention: `true` continues, `false` actively aborts |
| `src/platform.rs` | `Platform` trait: abstraction for file read/write/permissions/directories/time/entropy/stdin-stdout, implemented by `ai-ewokos` and `ai-linux` |
| `src/pathutil.rs` | Lexical path normalization, directory boundary checks, `$HOME` expansion, session ID validation (`[A-Za-z0-9_-]{1,64}`) |
| `src/config.rs` | 5-layer configuration merge, default configuration, allowed_roots boundary filtering, deny-list union, API key loading/permission validation, mock_script parsing |
| `src/json.rs` | Strict JSON parsing/serialization (string escaping, `\uXXXX`, depth ≤64, `to_string`/`parse`/`parse_bytes`) |
| `src/context.rs` | `Context` service container (configuration, system prompt, tool registry, cwd/PATH) |
| `src/plugin.rs` | Compile-time static plugins `PromptPlugin`/`ReadOnlyToolsPlugin`/`ShellProposalPlugin` and `base_bundle()` |
| `src/prompt.rs` | Four sections of the system prompt: role, environment, tool rules, security rules |
| `src/session.rs` | JSONL session read/write, corrupted trailing-line repair, orphan tool-result trimming, size trimming, `derive_messages` |
| `src/llm/mod.rs` | `LlmAdapter` trait, `MockAdapter` (plan-default mock rules + cyclic consumption of mock_script), `redact_secret` |
| `src/llm/openai.rs` | OpenAI Chat Completions request construction, SSE parsing (`content`/`reasoning_content`/`tool_calls`, multi-line `data:`, split lines/UTF-8 across chunks, `[DONE]` truncation detection), non-streaming JSON compatibility parsing, error redaction |
| `src/tools/mod.rs` | Tool pipeline `pre_execute → guards → execute → post_execute`, output limits and argument validation |
| `src/tools/guards.rs` | Shell proposal guardrails (cmdline/newline/overlength/`&&`/deny_commands/`rm -r`+`/`/`dd of=`), path guardrails (allowed_roots/deny_read_paths) |
| `src/tools/builtin.rs` | `ShellTool`, `ReadFileTool`, `GrepTool`, `GlobTool` implementations (including read-only restrictions) |
| `src/agent.rs` | `AgentLoop`: at most `max_steps` (default 4) steps; executes read-only tools and feeds results back; stops on a `shell` proposal or absence of `tool_calls`; writes session events |
| `src/cli.rs` | `ai_cli_run(args, p, h) -> i32`: `ask`/`chat`/`session`/`config`, prompt/stdin, audit writes, exit codes 0/2/3 |

### 2.2 `crates/ai-ewokos` and `shim.c` (EwokOS adaptation layer)

- `crates/ai-ewokos/src/lib.rs`:
  - Defines `[lib] name = "ai"` and `crate-type = ["staticlib"]`;
  - Provides libc allocator wrappers, a panic handler (writes to stderr and calls `exit(1)`), and exports the C ABI `main`;
  - `EwokPlatform` implements `Platform`, and `EwokHttpClient` implements `HttpClient`;
  - Calls `shim.c`'s `ai_shim_*` and `libtinyhttpsc`'s `Https*` interfaces via `extern "C"`.
- `shim.c`: Wraps EwokOS-specific system capabilities (file permissions/atomic writes/directories, directory enumeration callbacks, `CLOCK_REALTIME`, `getentropy`, streaming read callback bridging, etc.).
- `Makefile`: Builds `shim.o`, cross-compiles `libai.a`, builds `libtinyhttpsc`, and links the static `/bin/ai`.
- `libtinyhttpsc` patches: `BearHttpsClientOne.c/.h` make TLS verification time use `CLOCK_REALTIME` and fail closed on failure; `getentropy` is changed to call the real system interface and clears state on failure; `BR_USE_GETENTROPY=1`.

### 2.3 `crates/ai-linux` and `linux/ai.sh` (Linux user-space implementation)

- `crates/ai-linux/src/main.rs`: Linux `main` entry point (reads process argv and calls `ai_cli_run`).
- `crates/ai-linux/src/platform.rs`: `LinuxPlatform` implements `Platform` (std files/permissions/directories/time/entropy/stdio).
- `crates/ai-linux/src/http.rs`: `LinuxHttpClient` (`ureq` + `tls`, `.redirects(0)`, `.timeout(...)`, error mapping to `AiError::Http`).
- `crates/ai-linux/src/tests.rs`: Linux platform/HTTP/queue environment unit tests.
- `linux/ai.sh`: bash/zsh integration script:
  - On an unknown command in an interactive shell, calls `ai ask --mode shell --session linux-$$`;
  - Displays the explanation and asks `[y/N]`; after confirmation, executes in the current shell (bash drains in the main shell via `PROMPT_COMMAND`, zsh via `precmd_functions`);
  - Approved queue `$HOME/.ai/approved/queue-$$.cmd` (0600, atomic mktemp+mv, PID/permission/owner/control-character validation);
  - Supports `EWOK_AI_SHELL=0/1`, `EWOK_AI_BIN`, `EWOK_AI_FORCE_TEST` (testing only).

### 2.4 EwokOS shell bridge and configuration (other paths in the main repository)

| Path | Description |
|---|---|
| `system/basic/bin/shell/ai_bridge.c` | Natural-language routing and bridging: `ai_shell_enabled`/`ai_shell_should_handle`/`ai_shell_try_handle`; pipe+fork execution of `/bin/ai`; 120s watchdog; 256 KiB output limit; parses `@@EWOK_AI_CMD@@`; C-side secondary guardrail; confirmation interaction; execution split by unquoted `;`; C audit |
| `system/basic/bin/shell/shell.c`, `shell.h`, `Makefile` | Interactive main-loop hook (calls `ai_shell_try_handle` before `add_history`), exports `find_exec`/`exec_segment` for bridge reuse, adds `ai_bridge.o` to `SHELL_OBJS` |
| `hardwares/raspix/system/etc/basic/ai/ai.json` | Default runtime configuration (provider/base_url/model/timeout/max_tokens, etc.) |
| `hardwares/raspix/system/etc/basic/ai/policy.json` | Default security policy (`require_confirmation`, `deny_commands`, `disabled_tools`, `allowed_roots`, `deny_read_paths`) |

---

## 3. Code Directory Structure

```text
projects/ai/
├── README.md                     # This project documentation file
├── Cargo.toml                    # workspace (ai-core / ai-ewokos / ai-linux)
├── Cargo.lock                    # Locked dependencies (supports --locked; ai-core has no external dependencies, ai-linux depends on ureq 2.x)
├── Makefile                      # EwokOS build targets (all/host/test/clean/tinyhttpsc)
├── shim.c                        # EwokOS C shim (ai_shim_* and tinyhttpsc bridge)
├── .cargo/config.toml            # aarch64-unknown-none build parameters
├── crates/
│   ├── ai-core/                  # Shared core (no_std + alloc, zero external crates)
│   │   ├── Cargo.toml
│   │   └── src/
│   │       ├── lib.rs / types.rs / http.rs / platform.rs / pathutil.rs
│   │       ├── config.rs / json.rs / context.rs / plugin.rs / prompt.rs
│   │       ├── session.rs / agent.rs / cli.rs
│   │       ├── llm/{mod.rs, openai.rs}
│   │       ├── tools/{mod.rs, guards.rs, builtin.rs}
│   │       └── tests.rs / tests_contract.rs / testutil.rs
│   ├── ai-ewokos/                # EwokOS platform adapter + staticlib + main entry
│   │   ├── Cargo.toml
│   │   └── src/lib.rs
│   └── ai-linux/                 # Linux platform implementation
│       ├── Cargo.toml
│       └── src/{main.rs, platform.rs, http.rs, tests.rs}
└── linux/
    └── ai.sh                     # bash/zsh integration script
```

Related files in the main repository:

```text
system/basic/bin/shell/
├── shell.c / shell.h / Makefile  # Interactive hook and find_exec/exec_segment exports
└── ai_bridge.c                   # AI shell bridge and secondary guardrail

hardwares/raspix/system/etc/basic/ai/
├── ai.json
└── policy.json

projects/browser/libs/ewebview/libtinyhttpsc/
├── include/tinyhttpsc/BearHttpsClientOne.h
└── src/BearHttpsClientOne.c      # TLS clock/entropy source patches for this project
```

> Internal audit and specification documents live in the workspace under `.trae/documents/` (ignored by `.gitignore`, not distributed with the repository): the AI support EwokOS kernel execution plan, the AI support EwokOS code audit report, and the AI support EwokOS follow-up development coding standard.

---

## 4. Environment Setup

### 4.1 Build environment (EwokOS cross-compilation)

1. **Toolchain**: Ensure the aarch64 bare-metal toolchain is available; set before build commands:
   ```bash
   export PATH=/opt/aarch64-none-elf/bin:$PATH
   ```
2. **Rust toolchain**: Install nightly/stable Rust and the bare-metal target:
   ```bash
   rustup target add aarch64-unknown-none
   rustc --version && cargo --version
   ```
3. **Dependency locking**: The repository contains `projects/ai/Cargo.lock`; the first build needs access to crates.io to download `ureq` (Linux target only; `ai-ewokos` cross-builds do not need the network). Using `--locked` is recommended for reproducibility.
4. **Code location**: EwokOS SDK headers and libraries are generated by `make x` under `hardwares/raspix/system` (in the `build_aarch64` directory); `projects/ai/Makefile` depends on `../make.inc` and `$(SDK_DIR)`.

### 4.2 Build commands

Run under `hardwares/raspix/system/` (fixed order):

```bash
export PATH=/opt/aarch64-none-elf/bin:$PATH
# Full build of the system and image
make x            # Build system/image infrastructure (including network chain libsocket, libtinyhttpsc, etc.)
make projs ai     # Build only projects/ai and merge into rootfs
make sd           # Package root_aarch64.img (about 4 minutes)

# After modifying only projects/ai cross-compiled code:
make projs ai && make sd
```

Constraints:
- **Do not run `make x` after `make projs ai`** (it overwrites the merge result/rolls back the build order).
- If system components such as `system/basic/bin/shell/*` or `hardwares/raspix/system/etc/basic/ai/*` are modified, re-run `make x` → `make projs ai` → `make sd`.
- The submodules `projects` and `hardwares`, plus the nested submodule `projects/browser/libs/ewebview`, must be at their corresponding versions (see the repository gitlinks).

Building/testing `projects/ai` standalone:

```bash
cd projects/ai

# Cross-build the ai-ewokos static library (the host needs the aarch64-unknown-none target installed)
cargo build --release --locked --target-dir /tmp/ai-target --target aarch64-unknown-none -p ai-ewokos

# Linux binary
cargo build --release --locked --target-dir /tmp/ai-target -p ai-linux
# Artifact: /tmp/ai-target/release/ai

# Host unit tests (no cross toolchain required)
cargo test --locked --target-dir /tmp/ai-core-test -p ai-core
cargo test --locked --target-dir /tmp/ai-linux-test -p ai-linux

# Makefile convenience targets (equivalent to forms without --locked/target-dir; the explicit commands above are recommended for formal verification)
make host    # cargo build --release -p ai-linux
make test    # cargo test -p ai-core
make clean
```

### 4.3 Runtime configuration (common to both platforms)

Configuration file lookup and merge order (later overrides earlier):

1. Built-in defaults (`config.rs` constants, consistent with the `ai.json` template)
2. `/etc/ai/ai.json`
3. `/etc/ai/policy.json`
4. `$HOME/.ai/ai.json`
5. `$HOME/.ai/policy.json`

`$HOME` expansion rules: a leading `$HOME` in strings/arrays is replaced with the real `HOME`; if `HOME` is unset, fall back to `/home/root`.

Default `ai.json` (`hardwares/raspix/system/etc/basic/ai/ai.json`):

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

Default `policy.json` (`hardwares/raspix/system/etc/basic/ai/policy.json`):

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

Additional notes:
- `allowed_roots` is filtered using the root directories provided by `/etc/ai/ai.json` as the boundary, keeping only candidate roots that fall inside; `deny_read_paths` is the union across the 5 configuration layers and takes precedence over allowed_roots; `deny_commands` is the union across the 5 layers; `disabled_tools` disables write tools by default.
- `mock_script` is optional: a non-empty string array consumed cyclically in the order of requests within a session; elements may be strings (command proposals) or `{"text": "..."}`/`{"command": "..."}`; when only `mock_script` is configured and provider is not explicitly set, the adapter still runs in mock mode.
- **API key configuration** (highest to lowest priority):
  1. Environment variable `EWOK_AI_API_KEY` (used directly when non-empty; never written back or printed);
  2. Key file path (default `$HOME/.ai/key`, configurable via `api_key_file`); file permissions must satisfy `mode & 0o077 == 0` (recommended `chmod 600 $HOME/.ai/key`), otherwise an error is reported with exit 2.
- **EwokOS network and time (real hardware)**:
  - In the default `/etc/xwin/init.rd`, `wland`/`netd`/`telnetd`/`sshd` are commented out; for real-hardware testing, configure `/etc/wlan/network.json` locally on the test device only and temporarily enable the related services; do not modify the repository's default `init.rd`.
  - DNS is fixed to `223.5.5.5` (preferred) and `8.8.8.8`; ensure DNS/outbound connectivity is reachable.
  - Certificate verification uses `CLOCK_REALTIME`; real hardware must synchronize time via `timed`/NTP first (a clock stuck at 1970 causes certificate validity checks to fail closed).
  - **Entropy gate**: the current libc `getentropy` is a non-cryptographic PRNG; real hardware must not use real API keys (see Section 9).
- **Linux**: `ai` uses the system `$HOME` and regular file permissions; credentials are placed as above (`$HOME/.ai/key` with 0600, or `EWOK_AI_API_KEY`).

---

## 5. Running Guide

### 5.1 CLI usage (identical for EwokOS `/bin/ai` and Linux `ai`)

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

| Command | Behavior and exit codes |
|---|---|
| `ai ask [--mode shell] [--session ID] [--provider P] [--thinking\|--thinking-full\|--no-thinking] [prompt]` | Without `[prompt]`, reads from stdin until EOF (limit 1 MiB); with `[prompt]`, stdin is not read; `--provider` overrides configuration; with `--mode shell`, the last line of stdout is `@@EWOK_AI_CMD@@<single-line command>` (no marker line if there is no proposal); exit 0 on success, 2 for argument/configuration/key/session/JSON/IO/guardrail errors, 3 for network/TLS/timeout/API errors |
| `ai chat [--session ID] [--provider P]` | Multi-turn REPL reading stdin line by line; exits 0 normally at EOF, `exit`, or `quit`; displays `proposed command: ...` (if a proposal exists) |
| `ai session list` | Lists `$HOME/.ai/sessions/*.jsonl` summaries: `<id>\tevents=<n>\tlast_ts=<ms>\t<first user message summary>`; returns 0 if the directory does not exist |
| `ai session show <ID>` | Displays session events (`session: ...`, `user [...]`, `assistant [...]`, `tool_call[...]`, `tool[...]`); invalid ID or nonexistent session returns 2 |
| `ai model [show]` | Outputs current model configuration (`provider`, `base_url`, `model`, `api_key_source`) without printing the key |
| `ai model set [--url URL] [--model MODEL] [--api-key-stdin]` | Updates `$HOME/.ai/ai.json` (preserving other fields) and optionally writes the API key file (default `$HOME/.ai/key`, 0600). The key is read from stdin with terminal echo disabled via `--api-key-stdin`; plain `--api-key KEY` on argv is rejected to avoid leaking the key into process arguments. `--url` must be HTTPS; requires at least one option; never prints the key |
| `ai config` | Outputs public configuration JSON (no plaintext key, only the `api_key_source` source label); configuration warnings are written to stderr and it returns 0 |
| Startup check (`ask`/`chat`) | Before running, checks whether the default model is runnable: for non-`mock` providers a valid HTTPS `base_url`, model name and readable API key are required; if not ready and stdin is a TTY, starts the interactive setup wizard (Base URL/Model/API Key, Enter accepts defaults) and saves config; non-TTY environments exit 2 and suggest `ai model set` |

**Thinking-chain and tool progress UI (`ask`/`chat`)**: all interactive UI goes to `stderr` only and never pollutes the final answer or the `@@EWOK_AI_CMD@@` marker on `stdout`. Default mode is `auto`: enabled when `stderr` is a TTY (local terminal, PTY, or shell bridge child) and quiet otherwise. Rendering uses plain ASCII labels with CR in-place line updates (no ANSI cursor movement or color codes, safe on EwokOS console and serial terminals): live SSE reasoning updates a one-line spinner/step/elapsed/reasoning-char status; each completed model turn prints an indented `[thinking]` block; tool calls print `[tool]` start/completion lines (`shell` is explicitly labeled `propose command` and never executes before confirmation); `[answer]` separates stderr UI from the final stdout answer. `OpenAiAdapter` redacts the API key from `content`, `reasoning`, and tool-call arguments before session persistence, and the TUI redacts again, strips ESC/C0/C1 control characters, and bounds display (preview keeps up to 4096 head + 1024 tail chars; `--thinking-full` or `EWOK_AI_THINKING=full` shows up to 65536 chars). Use `--no-thinking` or `EWOK_AI_THINKING=0` to disable, or `--thinking` / `EWOK_AI_THINKING=1` to force output on non-TTY stderr. Note: DeepSeek's default `deepseek-chat` is a non-thinking model and returns no `reasoning_content` (UI shows progress and an explicit no-reasoning notice); switch with `ai model set --model deepseek-reasoner` to see real model chain-of-thought.

Examples:

```bash
# Verify the proposal flow with the mock provider (no network/key required)
ai ask --provider mock --mode shell "list files"
# Outputs explanation + last line: @@EWOK_AI_CMD@@ls

# Provide the prompt via stdin
echo "show current directory" | ai ask --provider mock --mode shell --session demo

# Multi-turn conversation / session inspection
ai chat --provider mock --session demo
ai session list
ai session show demo

# Set model endpoint, model name and API key
printf '%s\n' 'sk-...' | ai model set --url https://api.deepseek.com/v1 --model deepseek-chat --api-key-stdin
ai model

# View the effective configuration (no key)
ai config
```

### 5.2 EwokOS interactive shell auto-routing

- Entering natural language (or an unknown command) in the interactive shell automatically invokes `/bin/ai ask --mode shell --session shell-<pid>`:
  - Existing commands execute normally;
  - A `!` prefix forces execution as a shell command (the `!` is stripped and the rest is handed to the original shell);
  - Input containing unquoted `;`/`|`/`&`/`>`/`<` is handled with the original shell syntax and does not trigger AI;
  - Built-in commands `exit`/`cd`/`export`/`history`/`set_stdio`, and absolute/relative path commands, do not trigger AI;
  - One-shot `-c` commands, script mode, and piped stdin do not trigger AI; local TTYs and interactive SSH/telnet login shells (`CONSOLE_ID=ssh/telnet`, even though sshd/telnetd drive stdin through pipes) enable automatic routing.
- AI output: non-marker lines are displayed directly as explanations; if a `@@EWOK_AI_CMD@@<cmd>` proposal exists in the final segment:
  1. First passes the C-side secondary guardrail (rejects newlines/`&&`/>1024B/deny_commands/`rm -rf /`/`dd of=`, etc.); on rejection the reason is printed and nothing is executed;
  2. Prints `AI proposes to execute: <cmd>` and asks `Execute? [y/N] `;
  3. Only after confirmation with an initial `y`/`Y`, splits by unquoted `;` and calls `exec_segment` to execute in the current shell (built-ins take effect in the parent shell); any other input prints `Cancelled`;
  4. Every bridge decision writes a C audit line to `$HOME/.ai/audit.jsonl` (fields `event`/`exec`/`cmd`/`accepted`/`ts`, with `event` set to `shell_bridge`);
  5. If `/bin/ai` is missing, exits non-zero, times out (120s watchdog), or produces no natural-language reply, falls back to the original path (e.g., `'<cmd>' not found!`) without hanging the shell.

### 5.3 QEMU debugging (raspi3b)

```bash
# Use an image copy or -snapshot to avoid polluting the release image
cp hardwares/raspix/system/root_aarch64.img /tmp/root_aarch64_test.img
cd hardwares/raspix/kernel
qemu-system-aarch64 -M raspi3b -kernel kernel8.img \
  -drive file=/tmp/root_aarch64_test.img,format=raw,if=sd \
  -display none -serial null -serial mon:stdio
# Login: root / root
```

Note: QEMU `raspi3b` has no WiFi model, so on-board networking/real APIs cannot be verified in QEMU; a mock configuration can be used to verify bridging, confirmation, audit, guardrails, and fallback. Serial input should be sent slowly in chunks (a single line >100B sent at high speed may drop bytes).

### 5.4 Linux shell integration

```bash
# 1. Build ai and install it on PATH
cargo build --release --locked --target-dir /tmp/ai-target -p ai-linux
install -m 755 /tmp/ai-target/release/ai ~/.local/bin/ai   # Ensure ~/.local/bin is on PATH

# 2. Configure credentials (either option)
export EWOK_AI_API_KEY="sk-..."            # or
install -d -m 700 ~/.ai && install -m 600 /path/to/key ~/.ai/key

# 3. Source in ~/.bashrc or ~/.zshrc
source /path/to/ewokos/projects/ai/linux/ai.sh

# 4. Optional environment variables
export EWOK_AI_SHELL=0        # Disable the AI hook
export EWOK_AI_BIN=ai         # Specify the ai path
```

Typing natural language directly in interactive bash/zsh triggers AI; after confirmation the command executes in the current shell (`cd`/`export` take effect). Script implementation highlights:
- bash: `command_not_found_handle` confirms `y` in a subshell, then atomically writes `$HOME/.ai/approved/queue-$$.cmd` (0600); the main shell `PROMPT_COMMAND` (`_ewok_ai_drain_approved`) claims and validates it, then runs `eval` in the main shell;
- zsh: `command_not_found_handler` + `precmd_functions` implement the same flow;
- Cancel (`n`/empty/EOF/Ctrl-D) writes nothing, executes nothing, and leaves no residue;
- On early exit 127, prints `<cmd>: command not found`;
- Interactive shells only; scripts/`-c`/non-tty do not trigger by default.

### 5.5 Artifacts and log locations

| Item | Path/description |
|---|---|
| Release image | `hardwares/raspix/system/root_aarch64.img` |
| Build root directory | `hardwares/raspix/system/build_aarch64/` (`bin/ai`, `bin/shell`, `etc/ai/*.json`) |
| Session files | `$HOME/.ai/sessions/<session-id>.jsonl` (0600) |
| Audit log | `$HOME/.ai/audit.jsonl` (0600; Rust fields `ts/session/provider/model/prompt_summary/proposal/error`; C bridge lines contain `event: shell_bridge`) |
| Approved queue (Linux) | `$HOME/.ai/approved/queue-$$.cmd` (0600, deleted after the main shell claims it) |
| API key | `$HOME/.ai/key` (0600) or `EWOK_AI_API_KEY` |

---

## 6. Key Interfaces/Functions

### 6.1 Rust core interfaces

#### `HttpClient` (`src/http.rs`)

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

- `on_chunk` returning `true` continues receiving; returning `false` actively aborts;
- EwokOS adapter convention: the tinyhttpsc callback returns `0` to continue/non-zero to abort; the platform layer maps `true → 0`, `false → -1` and records `user_aborted`; after an active abort it returns `Ok(HttpResponse)` normally, and only a non-zero result not caused by active abort returns `Err(AiError::Http)`;
- Non-2xx `status`, `error_code != 0`, or transport failure are all errors (CLI maps to exit 3); error messages must be redacted with `redact_secret`.

#### `Platform` (`src/platform.rs`)

| Method | Description |
|---|---|
| `read_file(path, max_bytes) -> Result<Vec<u8>, AiError>` | Reads file bytes; exceeding `max_bytes` or nonexistence returns an `Io` error |
| `write_file_0600(path, data) -> Result<(), AiError>` | Atomic write with 0600 (writes `path.tmp` first, then `rename` to overwrite) |
| `append_file_0600(path, data) -> Result<(), AiError>` | Appends with 0600 (creates if missing) |
| `mkdirs_0700(path) -> Result<(), AiError>` | Recursively creates a 0700 directory; returns `Ok` if it already exists |
| `rename(from, to) -> Result<(), AiError>` | Renames and overwrites the target |
| `list_dir(path) -> Result<Vec<String>, AiError>` | Lists directory entry names (excluding `.`/`..`) |
| `file_mode(path) -> Result<u32, AiError>` | Returns permission bits (key validation uses `mode & 0o077`) |
| `getcwd() -> Result<String, AiError>` | Current absolute working directory |
| `getenv(key) -> Option<String>` | Reads an environment variable |
| `time_ms() -> u64` | Current epoch milliseconds |
| `sleep_ms(ms) -> Result<(), AiError>` | Sleeps |
| `entropy(buf: &mut [u8]) -> Result<(), AiError>` | Fills with random entropy bytes |
| `read_stdin(buf: &mut [u8]) -> Result<usize, AiError>` | Reads stdin, returns byte count; `0` means EOF |
| `write_stdout(data) -> Result<(), AiError>` | Writes all or errors |
| `write_stderr(data) -> Result<(), AiError>` | Defaults to forwarding to `write_stdout`; platform layers should override it to fd 2 |
| `is_stdin_tty() -> bool` | Whether stdin is a TTY (interactive setup wizard decision); defaults to `false` |
| `is_stderr_tty() -> bool` | Whether stderr is a TTY (thinking/progress UI auto default); defaults to `false` |

> In addition to the 14 methods originally planned, `Platform` adds `read_stdin`/`write_stdout`/`write_stderr` (AUD-D1) and `is_stdin_tty`/`is_stderr_tty` (default `false`, overridden on Linux/EwokOS with `is_terminal`/`isatty`) to keep the `ai_cli_run` signature unchanged, support in-memory tests, and isolate TTY UI from stdout contracts.

#### `ai_cli_run` (`src/cli.rs`)

```rust
pub fn ai_cli_run(mut args: Vec<String>, p: &mut dyn Platform, h: &mut dyn HttpClient) -> i32
```

- `args` may be `argv[1..]` (first element is the subcommand) or the full `argv` (first element is the executable path, auto-detected);
- Returns the process exit code (0/2/3), and **does not call `exit`**;
- Both the EwokOS `ai-ewokos` and Linux `ai-linux` `main` functions call this function directly;
- Tests can call it directly on in-memory `MemPlatform`/`MockHttp` (see `tests_contract.rs`).

#### Configuration and key (`src/config.rs`)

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

- `Config::load` merges in the 5-layer order and records `warnings`; `load_api_key` prefers the environment variable, otherwise reads the key file and validates `mode & 0o077 == 0`;
- Note: `base_url` is currently not enforced to be HTTPS (audit item AUD-H2; to be fixed later).

#### Sessions (`src/session.rs`)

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

- `open`: Creates an empty file if missing; if present, parses line by line, discards and truncates incomplete/corrupted trailing lines, and rebuilds the session; read limit 64 MiB;
- `append`: Appends one JSON line; if it exceeds 256 KiB, trims from the oldest events down to 192 KiB and atomically rewrites the file; trimming cleans up orphan `ToolResult` entries;
- Session event types: `User`, `Assistant`, `ToolResult` (with `ts`, `text`/`content`, `tool_calls`).

#### LLM adapter (`src/llm/mod.rs`, `openai.rs`)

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

- `OpenAiAdapter`: POSTs to `{base_url}/chat/completions` with headers `Content-Type: application/json` and `Authorization: Bearer <key>`, `stream: true`; parses SSE `content`/`reasoning_content`/`tool_calls`, merges multi-line `data:`, handles split lines/UTF-8 across chunks, requires `[DONE]` or treats it as a truncation error; also supports non-streaming JSON responses (when the first non-whitespace character is `{`); error snippets are ≤200 characters and redacted.
- `MockAdapter`: When `mock_script` is not configured, input containing `"list"` (case-insensitive) or the keyword agreed in the plan (represented in source as `\u{5217}\u{51fa}`) returns proposal `ls`, otherwise returns plain text `MOCK_OK`; when `mock_script` is configured, it is consumed cyclically in order (a string is a command proposal, `{"text": ...}` is plain text, `{"command": ...}` is a command; an `error` step returns an HTTP error).

#### Tools and guardrails (`src/tools/`)

- `ToolRegistry::execute_pipeline(...)`: the only external execution entry point, ordered as `pre_execute → guards (permissions/arguments) → execute → post_execute (result truncation/wrapping)`;
- Built-in tools:
  - `shell`: only returns a proposed command, never executes;
  - `read_file`: reads at most 64 KiB (`read_file(..., 65536 + 1)` to detect the limit), rejects directories/out-of-bounds/denied paths;
  - `grep`: literal substring search, depth ≤8, file count ≤500, total output ≤256 KiB; scans at most 512 KiB per file;
  - `glob`: `*`/`**` wildcards, depth ≤8, match count ≤500, total output ≤256 KiB;
- `guards.rs`: `check_shell_command`/`guard_shell_command`, `check_read_path`, `parse_cmain_args`, etc.; parsing semantics must stay in sync with the C side (when modifying parsing in `shell.c`, all three places must be updated together).

### 6.2 C `shim.c` and `ai-ewokos` FFI

The Rust side declares and calls the following C functions in `ai-ewokos/src/lib.rs` (signatures must match the `shim.c`/tinyhttpsc headers item by item):

| Function | Description |
|---|---|
| `ai_shim_stat_mode(path, &mode)` / `ai_shim_chmod_0600(path)` | Read permission bits / tighten to 0600 |
| `ai_shim_unlink(path)` / `ai_shim_rename(from, to)` | Delete / rename |
| `ai_shim_open_read(path)` / `ai_shim_open_write_0600(path, append)` | Open files; writes enforce 0600 |
| `ai_shim_read_once(fd, buf, len)` / `ai_shim_write_all(fd, buf, len)` | Single read / write-all loop |
| `ai_shim_mkdir_p_0700(path, tighten_existing)` | Recursively create directories and tighten permissions |
| `ai_shim_list_dir(path, cb, user_data)` | Directory enumeration callback |
| `ai_shim_getcwd` / `ai_shim_clock_realtime_ms` / `ai_shim_sleep_ms` / `ai_shim_getentropy` | Environment / time / sleep / entropy |
| `ai_shim_setenv` | Set environment variable (used internally) |
| `ai_shim_https_read_body_stream(fn, req, resp, user_cb, user_data)` | Bridges tinyhttpsc streaming callbacks to Rust: `true→0` continues, `false→-1` and records `user_aborted` |

tinyhttpsc usage constraints: `HttpsRequestSetMaxRedirections(req, 0)`, do not call `HttpsRequestSetInsecure`, set timeout with `HttpsRequestSetTimeout`; `HttpsRequestSendBodyStr`/AddHeader follow the library's copy semantics; `HttpsResponseError` returns `bool`, `GetStatusCode` returns `int`.

### 6.3 Shell bridge interfaces (`system/basic/bin/shell/ai_bridge.c`)

| Function | Description |
|---|---|
| `int ai_shell_enabled(int fd_in, const char* oneshot)` | Whether AI routing is enabled: returns 0 if `oneshot != NULL` or `_script_mode`; `EWOK_AI_SHELL=0` disables; `=1` forces (`fd_in == 0`); otherwise requires `fd_in == 0` and returns 1 for a local TTY (`isatty(0) == 1`) or an interactive remote login (`CONSOLE_ID` is `ssh`/`telnet`) |
| `int ai_shell_should_handle(char* cmd)` | Decides whether input goes to AI: strips leading whitespace; a `!` prefix strips `!` and returns 0 (hand to original shell); blank lines/`#` comments, input with unquoted `;|&><`, built-ins, absolute/relative path commands, and commands found by `find_exec` return 0; otherwise returns 1 |
| `int ai_shell_try_handle(char* cmd, int fd_in, const char* oneshot)` | Called before `add_history` in the interactive main loop; returns 1 if fully handled (including user cancel/guardrail rejection/plain-text answer), returns 0 to fall back to the original shell path |
| `static int guard_proposal(const char* cmd, char* reason, size_t rsz)` | C-side secondary guardrail: empty command, >1024B, newline/`\r`, `&&`, first token of each segment against deny_commands, `rm` recursive + `/` target, `dd of=` |
| `static void bridge_audit(const char* cmd, int accepted, int exec_flag)` | Appends a C audit JSON line (`event/exec/cmd/accepted/ts`) to `$HOME/.ai/audit.jsonl` (0700/0600); failures only warn |
| `find_exec` / `exec_segment` (exported by `shell.c`) | The bridge reuses the shell's PATH lookup and single-segment execution logic so built-ins take effect in the parent shell |

Marker protocol: the final segment of AI output is `@@EWOK_AI_CMD@@<single-line command>`; the bridge takes only the command on the last marker line as the proposal and prints the remaining lines as explanations; if there is no marker line, it is treated as a plain-text answer and returns 1 (no fallback to `not found!`).

### 6.4 Linux script interfaces (`projects/ai/linux/ai.sh`)

| Function | Description |
|---|---|
| `_ewok_ai_shell_common()` | Common flow: non-interactive/disabled/recursion-guard checks → invoke `ai ask --mode shell` → parse marker → control-character/`&&` checks → display/confirm → enqueue (bash/zsh subshell) or execute directly |
| `_ewok_ai_enqueue_approved()` | Atomically writes `$HOME/.ai/approved/queue-$$.cmd` (0600, mktemp+mv, two lines: PID+command) |
| `_ewok_ai_drain_approved()` | bash `PROMPT_COMMAND`/zsh `precmd_functions` hook: claims the queue, validates owner/permissions/format/NUL/control characters, deletes it and then runs `eval`, preserving `$?` from entry |
| `_ewok_ai_approved_dir()` | Validates/creates the 0700 approved directory (rejects symlinks, checks EUID ownership) |
| `_ewok_ai_has_bad_ctrl()` | Detects control characters (C0/DEL except `\t`) |
| `command_not_found_handle()` / `command_not_found_handler()` | bash/zsh entry points delegating to `_ewok_ai_shell_common` |
| `_ewok_ai_not_found_msg()` | Prints native-style `<cmd>: command not found` on early exit 127 |

---

## 7. Testing and Verification

- **Host unit tests**: `ai-core` covers Host 1–9 contracts (including mock, SSE across chunks/multi-line/truncation, JSON boundaries, config merge/key permissions, session repair/trimming, tool limits/guardrails, error redaction/exit codes) with 48 passing tests currently; `ai-linux` has 7 passing tests.
- **C bridge tests**: Host C unit tests and QEMU Q1–Q10 / G1–G4 verification (scripts and logs may be placed under `/tmp` per audit records; QEMU must use an image copy + `-snapshot`).
- **Linux PTY regression**: Real bash and zsh interactive dispatch, parent-shell `cd/export` persistence, no residue on cancel, queue adversarial cases (permissions/symlinks/forged multi-line/NUL/PID), `-c`/non-interactive fallback.
- **Guardrail differential testing**: When modifying `guards.rs` or `ai_bridge.c`, C/Rust differential and random mutation tests must be run (the number of dangerous-sample bypasses must be 0).
- **Build consistency**: Verify that the release image, `build_aarch64/bin/ai`, `bin/shell`, and `etc/ai/*.json` match the source and that the image contains no API key; `/bin/ai` is a static ELF.

See Section 4.2 for example test commands. When tests fail or wording changes, update test assertions and documentation accordingly (code comments/prompts/logs/errors are uniformly English; source files must not contain CJK characters).

---

## 8. Development Constraints and Coding Standards

- The full specification is in the internal follow-up development coding standard under `.trae/documents/`; key points:
  - Code comments, prompts, logs, errors, and system prompts are uniformly in English; protocol constants/identifiers/JSON fields remain as-is;
  - `ai-core` keeps `no_std + alloc`, zero external dependencies, and `forbid(unsafe_code)`; library code must not use `unwrap`/`expect`/`panic!`; external input must be bounded in length/depth/count;
  - Platform differences live only in `ai-ewokos`/`ai-linux`; parsing semantics in `shell.c`, `cmain.c`, `guards.rs`, and `ai_bridge.c` must stay in sync;
  - AI only proposes and never auto-executes; write tools such as `write_file`/`edit_file` remain disabled;
  - After modifying system components, build strictly in the order `make x` → `make projs ai` → `make sd`; do not modify `kernel/`.

---

## 9. Known Limitations and Security Notes (from the Audit Report)

1. **Entropy gate (High)**: EwokOS libc `getentropy` is a non-cryptographic software PRNG; before using real API keys on real hardware, a hardware TRNG/kernel entropy pool must be implemented, or real keys must remain disabled (AUD-H1).
2. **`base_url` not enforced as HTTPS (High)**: The current configuration entry does not validate the scheme; Linux `ureq` may carry the key over plaintext HTTP; enforcing `https://` at configuration load and request construction is recommended (AUD-H2).
3. **C guardrail does not check redirection targets**: `> /path` with an empty stage is allowed and `shell.c` still truncates the target; rejecting or validating redirections is recommended (AUD-M2).
4. **Symlink/temporary file hardening**: Fixed `.tmp` paths, insufficient symlink validation in `mkdirs_0700`/`mkdir_p_0700`, and path guards not resolving symlinks (AUD-M3/M4).
5. **Audit lacks `logd` klog summaries** (AUD-M1); a custom `session_dir` is not automatically added to `deny_read_paths` (AUD-M8); Linux `ai.sh` lacks a secondary deny guardrail (AUD-M9); zsh `-i -c` leaves queue residue (AUD-M5); the C fallback deny list is hardcoded (AUD-M6).
6. **Default network services**: `wland`/`netd` in `init.rd` are commented out by default; real hardware must enable them locally and synchronize time (`timed`/NTP), otherwise certificate verification fails closed.
7. **Other**: The audit report also includes low-risk items such as test effectiveness (e.g., multi-line SSE cases), the repair side effect of `Session::open` during `session list`, and leftover build artifacts; see the internal code audit report for the full list.

---

## 10. Related Documents

- Execution plan: the AI support EwokOS kernel execution plan under `.trae/documents/` (internal document)
- Audit report: the AI support EwokOS code audit report under `.trae/documents/` (internal document)
- Coding standard: the AI support EwokOS follow-up development coding standard under `.trae/documents/` (internal document)
