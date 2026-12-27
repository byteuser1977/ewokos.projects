# SGLang — an SGLang-compatible serving subset on the vLLM/torch/KUDA stack

Hand-written SGLang-compatible inference/serving layer for EwokOS (no
upstream SGLang vendored), built on [`projects/vLLM`](../vLLM/README.md)
(the vLLM subset), [`projects/PyTorch`](../PyTorch/README.md) (the `torch`
subset) and [`projects/kuda`](../kuda/README.md) (the CUDA-compatible
compute layer). It follows the same precedent as `projects/llm` /
`projects/PyTorch` / `projects/vLLM`: a clearly promised subset,
everything else fails honestly.

This is the next **serving-framework** consumer of the stack: vLLM
proved continuous batching over paged KV blocks; SGLang adds the
features that define it upstream — **RadixAttention** (a radix-tree KV
prefix cache shared across requests and turns, with LRU eviction),
a **cache-aware LPM scheduler** (longest-prefix-match admission order,
retract preemption that keeps the retracted prefix cached), the
`sglang.Engine` offline API and `python3 -m sglang.launch_server`.

The model forward, GGUF/HF/npz loaders, tokenizers, sampler and Sequence
state are **imported from the vllm package** (dependency direction
follows ownership: SGLang → vLLM → PyTorch → Python); there is no C
module of its own. Everything SGLang-specific is pure Python.

## Promise surface

- **Offline engine** — `sglang.Engine(model_path, device=..., ...)` with
  `.generate(prompt, sampling_params)` / `.generate(input_ids=...)`,
  `.chat(messages, ...)`, `.flush_cache()`, `.get_server_info()`.
  Results are upstream-shaped dicts: `{"text", "output_ids",
  "meta_info": {id, finish_reason, prompt_tokens, completion_tokens,
  cached_tokens}}`; `cached_tokens` reports how many prompt tokens the
  radix cache skipped. `sampling_params` is a dict: `max_new_tokens`,
  `temperature`, `top_p`, `top_k` (-1 = all), `stop`, `ignore_eos`,
  `presence_penalty`, `frequency_penalty`, `repetition_penalty`, `seed`.
- **RadixAttention** — page-granular radix tree over token ids; full
  pages enter the tree only after their K/V is computed; running
  requests lock-ref their path; eviction is LRU over unlocked leaves;
  insert deduplicates private pages against the tree; prompt AND output
  pages stay cached after a request finishes (multi-turn reuse).
  `disable_radix_cache=True` turns matching off (pages free on finish).
- **Scheduler** — continuous batching (chunked prefill + decode mixed
  in one step), `schedule_policy="lpm"` (default, longest cached prefix
  first, FCFS ties) or `"fcfs"`; `max_running_requests`,
  `chunked_prefill_size`; retract preemption returns a request to the
  waiting queue with its computed full pages still cached, so the
  re-prefill normally hits its own prefix.
- **Model formats / devices** — inherited from the vLLM subset: GGUF
  (llama/mistral/qwen2/qwen3/gemma/gemma2/phi3 traits, Q4_K/Q6_K kept
  quantized for 256-divisible projections), HF `config.json` +
  `model.safetensors` + `tokenizer.json`, npz fixtures; `"cpu"` and
  `"kuda"` (`"cuda"` aliases kuda). On KUDA devices loading is
  device-resident (inherited from the vLLM subset): weights stream into
  device-only torch storages in chunks, KV pages and rope tables are
  allocated on device — on the Strix Halo g2d backend that memory is the
  kernel's `sys_dma` pool, so model capacity scales with device memory
  rather than the process heap.
- **Server** — `python3 -m sglang.launch_server --model-path PATH
  [--host H] [--port N] [--served-model-name NAME] [--device cpu|kuda]
  [--page-size N] [--num-pages N] [--mem-budget-mb N]
  [--disable-radix-cache] [--schedule-policy lpm|fcfs]
  [--max-running-requests N] [--chunked-prefill-size N]
  [--random-seed N]`. Native routes: `GET /health`,
  `GET /get_model_info`, `GET /get_server_info`, `POST /generate`
  (text or input_ids, `"stream": true` as cumulative SSE),
  `POST /flush_cache`. OpenAI routes: `GET /v1/models`,
  `POST /v1/completions`, `POST /v1/chat/completions` (SSE when
  `"stream": true`) — wire shaping reuses the vLLM subset's protocol
  helpers. Default port 30000, as upstream.

## Deviations from upstream SGLang

| Area | Upstream | This subset |
|---|---|---|
| models | dozens of architectures | dense families only (llama/mistral/qwen2/qwen3/gemma/gemma2/phi3, via the vLLM subset); hybrid/MoE archs rejected at load |
| RadixAttention | token-level tree (page_size=1), GPU radix kernels | page-granular tree (`page_size`, default 16; 1 gives token-level); attention is the vLLM subset's pure-Python/torch reference over paged KV |
| frontend language | `sgl.gen`/`select`/`fork`, `@sgl.function`, interpreter | not ported; the Engine/HTTP surface is the promise (multi-turn reuse works through `Engine.chat` + the radix cache) |
| parallel sampling | `n` / `parallel_sample_num`, fork | rejected honestly (`n=1` only) |
| scheduling | cache-aware LPM + DFS-weight, chunked prefill, overlap schedule | LPM/FCFS, chunked prefill, retract; single engine thread, no overlap |
| preemption | retract with cache retention | same idea: retracted full pages stay in the tree (evictable) |
| distributed | TP/DP/EP, multi-node | single process, single thread (KUDA context is process-wide) |
| serving | FastAPI/uvicorn, tokenizer/scheduler/detokenizer processes, ZMQ | stdlib `http.server.ThreadingHTTPServer`; a global lock serializes engine steps (HTTP threads only parse/serialize) |
| speculative decoding | EAGLE, draft models | none |
| structured output | xgrammar/outlines, regex/JSON guides | none; unsupported fields rejected |
| API server launch | `python -m sglang.launch_server` | identical module form — EwokOS execs only ELF images (no `/bin/sh`, no shebang) |

Unsupported `Engine`/`ServerArgs`/`sampling_params` fields raise
`TypeError`/`ValueError` at construction — never a silent mis-compute.

## Architecture

```
sglang/
  __init__.py                  Engine re-export, __version__
  launch_server.py             python3 -m sglang.launch_server (argparse)
  srt/
    server_args.py             ServerArgs (validated subset)
    sampling_params.py         dict -> vllm SamplingParams (validated)
    mem_cache/radix_cache.py   RadixCache: radix tree + page pool + LRU
    managers/scheduler.py      cache-aware continuous batching, retract
    entrypoints/engine.py      Engine: add_request/step/abort, meta_info
    entrypoints/http_server.py ThreadingHTTPServer + Handler (native+OpenAI)
```

The HTTP server holds a global lock **per engine step** (not per
request), exactly as the vLLM subset: concurrent requests interleave
their decode tokens through one cache-aware scheduler. The
`server_bind` override skips `getsockname()`/`getfqdn()` (unsupported by
the EwokOS socket layer); the server always binds a concrete host:port.

## Build & run

```bash
# host selftests (clang + KUDA CPU sim, no SDK needed; builds _torch/_vllm
# through the vLLM subset's script and shares its tiny fixtures/oracle)
bash projects/SGLang/scripts/run_host_selftest.sh    # unit suite (39 tests)
bash projects/SGLang/scripts/test_http.sh            # HTTP protocol (16 checks)

# guest build: SGLang installs the pure-Python sglang package into
# site-packages; it auto-builds vLLM (which auto-builds PyTorch/kuda and
# drives the python port's torch-ext/vllm-ext targets) when absent.
make -C porting.qemu/system ARCH=aarch64 HW=virt projs Python PyTorch vLLM SGLang
make -C porting.qemu/system ARCH=aarch64 HW=virt sd

# in the guest
python3 /data/test/sglang/run_all.py                 # 39 tests
python3 /lib/python3.12/site-packages/sglang/examples/generate.py MODEL --device kuda
python3 -m sglang.launch_server --model-path MODEL --host 0.0.0.0 --port 30000
```

`projects/Makefile` orders `SGLang: Python vLLM` (vLLM already pulls
PyTorch); there is no `sglang-ext` target because there is no C module.

## Verification

- **Host unit suite**: 39 unittest cases — radix cache (page-aligned
  match/insert, lock refs vs eviction, dedup, LRU order, cascading leaf
  eviction, flush, disabled mode), scheduler (LPM queue-jumping, FCFS
  head blocking, chunked prefill budget, running cap, decode page
  boundaries, retract + cache-hit re-admission, output-page caching),
  engine (greedy vs the pure-Python reference forward, GGUF pair-RoPE,
  gemma2 fixture inheritance, radix reuse `cached_tokens`,
  cache/no-cache sampling equivalence, stop strings, capacity cap,
  seeded determinism, batching invariance, input_ids, flush_cache,
  cpu↔kuda, chat, honest rejections).
- **Host HTTP suite**: `scripts/test_http.sh` drives a real subprocess
  server — health/model_info, /generate schema + determinism + radix
  reuse + flush_cache + input_ids + cumulative SSE, OpenAI models/chat/
  completions non-stream + SSE, usage arithmetic, 400/404 handling,
  concurrent batching (16 checks).
- **Guest (QEMU virt, aarch64)**: verified — `python3
  /data/test/sglang/run_all.py` ran the same 39 cases in-process
  (`Ran 39 tests ... OK`, cpu and kuda devices); the fixtures/oracle
  come from the shared `/data/test/vllm` suite (regenerated under
  `/tmp/vllm_guest_fixtures`). Guest loopback HTTP clients are limited
  by the EwokOS TCP stack, so server verification was host→guest over
  QEMU user-net hostfwd against `python3 -m sglang.launch_server
  --host 0.0.0.0 --port 30000`: `/health` (200), `/get_model_info`,
  `/get_server_info`, `/generate` (deterministic greedy, repeat call
  reports `cached_tokens=4` radix reuse), `/flush_cache`
  (`flushed_pages=3`), `/v1/models`, `/v1/completions`,
  `/v1/chat/completions`, and both SSE modes (cumulative native
  `/generate`, delta chat chunks) — all as for the vLLM subset.
- **Real board (8gen3, Adreno 690)**: verified — the pure-Python
  package and test suite deployed onto a board already running the
  torch/vLLM stack; `python3 /data/test/sglang/run_all.py` ran the same
  39 cases in-process (`Ran 39 tests ... OK`, 2.98 s, cpu↔kuda
  equivalence included). Server verified host→board over WLAN, 17/17
  checks: health/model_info/server_info, greedy determinism, radix
  reuse (`cached_tokens=4`), flush_cache reset, input_ids, cumulative
  native SSE, OpenAI models/completions/chat (non-stream + delta SSE),
  usage arithmetic, 400/404. The board's `_torch.so` links the portable
  KUDA CPU-sim runtime (device name `EwokOS KUDA sim (CPU)`), so `kuda`
  there is the same simulation backend as on QEMU; a BSP operator image
  via `TORCH_KUDA_IMAGE` requires a BSP-linked KUDA runtime (the native
  `llm`/kudacc Adreno path).
- **Real GPU board (AMD Strix Halo, Radeon 8060S gfx1151)**: verified —
  the same 39 cases ran on the *actual GPU* in 0.939 s (`Ran 39 tests
  ... OK`, device `AMD Radeon 8060S (gfx1151, Strix Halo)`), with
  `TORCH_KUDA_IMAGE=/lib/kuda/ops.gfx1151` and a BSP-linked `_torch.so`
  whose KUDA backend dispatches through g2dd's CL transport
  (`CL_DISPATCH_KARG`) — compute coexists with the live GUI instead of
  taking the GPU exclusively (g2dd idles at 0% CPU; the window system
  keeps rendering). torch matmul correctness checked separately
  (ones(256)² = 256 exact; arange(4)² matches a pure-Python reference).
- **Device-resident 1B end-to-end (same Strix Halo board)**: verified —
  `Engine`/`launch_server` with `--device cuda` load a real ~800 MB GGUF
  (Llama-3.2-1B, `/llama.gguf`) fully into the kernel's `sys_dma` device
  memory (weights + KV + rope never enter the process heap; model load
  ~28 s). Offline greedy decode of the "Count" prompt matches the native
  Linux vLLM reference (2.78 s generate). `python3 -m sglang.launch_server
  --model-path /llama.gguf --device cuda --host 0.0.0.0 --port 30000`
  served the same model over the network: `/health`, `/get_model_info`
  and `/generate` verified host→board — a 24-token `/generate` returns
  the reference continuation exactly, three consecutive requests return
  identical text (device-memory recycling is stable), the python3
  process stays at 43 MB heap / 2 MB shm, and the GUI stays alive
  throughout.

## Threading & process model

Single process, single engine thread — inherited from the vLLM subset
(the KUDA context is process-wide and not thread-safe). Upstream's
multi-process TokenizerManager/Scheduler/DetokenizerManager ZMQ pipeline
collapses into one Engine object; the HTTP threads only parse/serialize.