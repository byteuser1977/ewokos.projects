# evokes.apps
more apps for evokes

Larger standalone projects built by `make projs` (see `Makefile`'s `DIRS`).
Highlights:

- **PyTorch** (`PyTorch/`) — milestone: an inference-first, PyTorch-compatible
  `torch` subset (libtorch.a C core + dlopen'd `_torch` CPython extension +
  pure-Python `torch`/`torch.nn` package) dispatching through KUDA on the
  CPython 3.12 port; guest suite in `data/test/pytorch/`
- **vLLM** (`vLLM/`) — milestone: a vLLM-compatible serving subset on the
  torch subset + KUDA — offline `LLM`/`SamplingParams` engine with
  continuous batching, paged KV blocks (CoW, prefix caching), GGUF/HF/
  npz loading with Q4_K/Q6_K keep-quantized weights, and an
  OpenAI-compatible HTTP server (`python3 -m
  vllm.entrypoints.openai.api_server`, SSE streaming); guest suite in
  `data/test/vllm/`
- **SGLang** (`SGLang/`) — milestone: an SGLang-compatible serving subset
  on the vLLM subset — RadixAttention radix-tree KV prefix cache (LRU
  eviction, lock refs, dedup), cache-aware LPM continuous-batching
  scheduler with retract preemption, offline `sglang.Engine` and
  `python3 -m sglang.launch_server` (native `/generate` + OpenAI routes,
  SSE streaming); pure Python, no C module of its own (imports `vllm`);
  guest suite in `data/test/sglang/`
- **python** (`python/3.12/`) — static CPython 3.12 port; builds the plain
  interpreter + stdlib extensions only. PyTorch/vLLM drive its explicit
  `torch-ext`/`vllm-ext` targets to install `_torch`/`_vllm` as dlopen'd
  extensions into lib-dynload (dependency direction: PyTorch/vLLM → Python)
- **kuda** (`kuda/`) — CUDA-driver-API-compatible compute layer (CPU sim +
  per-machine BSP back ends)
- **llm** (`llm/`) — on-device quantized LLM inference over KUDA
- **kllm** (`kllm/`) — ported q4o dense/legacy LLM engine on KUDA; Orin
  fused decode path (QKV/FFN/norm+RoPE/attention/argmax) builds by default
  with `make projs` and stages `bin/kllm` + `models/kllm_ops.cubin`
- **clitools** (`clitools/`) — 33 Linux/POSIX-compatible CLI utilities
  (text processing, file operations, archive/compression, system management:
  `awk` `bc` `sed` `sort` `diff` `xargs` `less` `tar` `gzip` `zip` `unzip`
  `ln` `touch` `du` `dd` `which` `env` `free` `uptime` `df` `mount` `umount`
  `whoami` `uname` `date` ...); shared `tool.mk` builds every `tools/<name>/`
  command into `rootfs/bin`, with a 153-test host suite (`make test`) and
  AArch64 cross-build. See [`clitools/README.md`](clitools/README.md) and
  [wiki 35](../docs/wiki/35-clitools.md) ([中文](../docs/wiki/35-clitools.zh.md)).
- **nshdesk** (`nshdesk/`, git submodule of `purefactory/ewokos-desktop`) —
  AArch64 native desktop stack (`deskd` compositor, `audiod` mixer, `xdeskd`
  `/dev/x` bridge, `/bin/nsh` multi-app TSX runtime, `libdesk.a`/`libdui.a`,
  and desktop apps). Stages into `$(SDK_DIR)` and `$(SDK_DIR)/rootfs` without
  replacing `/etc/init.rd` or board drivers by default; pass
  `DESK_TAKEOVER_INIT=1 DESK_INSTALL_BOARD_DRIVERS=1` to boot directly into
  desktop with board drivers (e.g. `make projs nshdesk DESK_TAKEOVER_INIT=1 DESK_INSTALL_BOARD_DRIVERS=1 && make sd`).
  Skips automatically on non-`aarch64` or hosts without Rust `>= 1.97` +
  `aarch64-unknown-linux-musl`.
- GPU API stacks (`opengl/`, `vulkan/`, `opencl/`), `sdl2`, `imgui`, `nx11`,
  browser, `lighttpd`, `git`, emulators (`macemu`, `minivmac`, `nesemu`,
  `re3`) and games
