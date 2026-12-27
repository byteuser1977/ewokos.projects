# vLLM — a vLLM-compatible serving subset on KUDA + the torch subset

Hand-written vLLM-compatible inference/serving layer for EwokOS (no
upstream vLLM vendored), built on [`projects/PyTorch`](../PyTorch/README.md)
(the `torch` subset) and [`projects/kuda`](../kuda/README.md) (the
CUDA-compatible compute layer). It follows the same precedent as
`projects/llm` / `projects/PyTorch`: a clearly promised subset, everything
else fails honestly. The engine, scheduler, paged KV cache, sampler and
OpenAI protocol are pure Python; the model forward runs on the torch
subset, whose covered operators dispatch through KUDA.

This is the **serving-framework** consumer of the stack: `projects/llm`
proved hand-written quantized decode on KUDA, `projects/PyTorch` brought a
framework-level tensor API, and `projects/vLLM` adds the *engine* around
it — continuous batching, paged attention blocks, an offline `LLM` API and
an OpenAI-compatible HTTP server.

## Promise surface

- **Offline engine** — `vllm.LLM(model, device=..., ...)` with
  `.generate(prompts, SamplingParams)` and `.chat(messages, ...)`;
  `SamplingParams` (`n`, `temperature`, `top_p`, `top_k`, `max_tokens`,
  `stop`, `seed`, `presence_penalty`, `frequency_penalty`,
  `repetition_penalty`, `ignore_eos`); `RequestOutput` / `CompletionOutput`
  with per-token ids, text, finish reason and usage.
- **LLMEngine** — `add_request` / `step` / `abort_request` /
  `has_unfinished_requests`; a continuous-batching scheduler that mixes
  prefill and decode in one step, paged KV block manager (block tables,
  ref-counted physical blocks, copy-on-write fork for parallel sampling),
  optional prefix caching, and a sampler with the penalties above.
- **Model formats** — GGUF (llama/mistral/qwen2/qwen3/gemma/gemma2/phi3
  arch traits),
  HuggingFace `config.json` + `model.safetensors` + `tokenizer.json`, and
  the torch-subset `.npz` fixture with a `config.json` sidecar. F32/F16/
  BF16 safetensors and the ggml quantized types dequantize to fp32; Q4_K/
  Q6_K layer projections whose row length is a multiple of 256 are kept as
  raw blocks and run through the KUDA `q4k_gemv`/`q6k_gemv` kernels.
  Both GGUF spellings of the attention output projection (llama.cpp's
  standard `attn_output.weight` and the older `attn_o.weight`) map to
  `self_attn.o_proj.weight`. On KUDA devices the loader streams tensors
  into device-only torch storages in row chunks (`torch._kuda_alloc` +
  `_kuda_upload_at`), and KV caches + rope tables are allocated directly
  on device (`zeros_device`) — weights never pass through the process
  heap, so model capacity scales with device memory (the kernel's
  `sys_dma` pool on the Strix Halo g2d backend).
- **OpenAI entrypoint** — `python3 -m vllm.entrypoints.openai.api_server
  --model PATH [--host H] [--port N] [--served-model-name NAME]
  [--device cpu|kuda] [--max-num-seqs N] [--num-blocks N]
  [--enable-prefix-caching]`. Routes: `GET /v1/models`,
  `POST /v1/completions`, `POST /v1/chat/completions`; the latter two honour
  `"stream": true` as Server-Sent Events terminated by `data: [DONE]`.
- **Devices** — `"cpu"` and `"kuda"` (`"cuda"` aliases kuda), inherited
  from the torch subset.

## Deviations from upstream vLLM

| Area | Upstream | This subset |
|---|---|---|
| models | dozens of architectures | dense families only (llama/mistral/qwen2/qwen3/gemma/gemma2/phi3 traits, mirroring the projects/llm table); hybrid/MoE archs rejected at load. gemma (1+w) norms fold at load, phi3 fused qkv/gate_up byte-split at load, sliding windows cap the context (llm.c style) instead of masking per layer |
| attention | PagedAttention CUDA kernels, flash-attn | pure-Python/torch reference attention over paged KV blocks; KUDA carries the linear/norm/activation ops |
| dtype | fp16/bf16/fp8/... compute | fp32 compute; Q4_K/Q6_K **weights-only** blocks for 256-divisible projections, everything else dequantized to fp32 |
| distributed | tensor/pipeline parallel, Ray | single process, single thread (the KUDA context is process-wide, not thread-safe) |
| scheduling | chunked prefill, speculation, priority | continuous batching (prefill+decode mixed), FCFS; no chunked prefill / speculation |
| sampling | beam search, logprobs, guided decoding, logits processors | greedy/top-k/top-p + penalties; unsupported fields rejected at construction |
| serving | FastAPI/uvicorn, async engine, metrics | stdlib `http.server.ThreadingHTTPServer`; a global lock serializes engine steps (HTTP threads only parse/serialize), so concurrent requests share one batching scheduler |
| quantization | AWQ/GPTQ/FP8/... | ggml Q4_K/Q6_K only (the KUDA kernel set) |
| API server launch | `vllm serve` CLI | `python3 -m vllm.entrypoints.openai.api_server` — EwokOS execs only ELF images (no `/bin/sh`, no shebang), so the module form is the entrypoint, exactly as upstream vLLM is launched |

Unsupported `LLM`/`SamplingParams` fields raise `TypeError` at
construction; unsupported architectures raise `ValueError` at load — never
a silent mis-compute.

## Architecture

```
vllm/
  __init__.py            LLM (offline entrypoint), re-exports
  sampling_params.py     SamplingParams (validated)
  outputs.py             RequestOutput / CompletionOutput
  config.py              ModelConfig / CacheConfig / SchedulerConfig
  tokenizer.py           get_tokenizer (GGUF / HF / npz byte-level + chat)
  sampling.py            sampler (greedy/top-k/top-p + penalties, seeded)
  engine/
    llm_engine.py        LLMEngine: add_request/step/abort, output assembly
    scheduler.py         continuous-batching scheduler (prefill+decode)
    block_manager.py     paged KV blocks, block tables, CoW fork, prefix cache
    sequence.py          Sequence / SequenceGroup state
  model_executor/
    loader.py            detect_format + load_gguf/load_hf/load_npz
    layers.py            RMSNorm / Linear / attention / MLP on torch
    llama.py             LlamaModel forward (GQA, RoPE pair/neox, gemma/gemma2/phi3 traits)
  entrypoints/openai/
    api_server.py        ThreadingHTTPServer + Handler (models/completions/chat)
    protocol.py          request parsing + response/chunk shaping, ApiError
```

The HTTP server holds a global lock **per engine step** (not per request):
HTTP threads parse/serialize concurrently, but every `engine.step()` is
serialized because the torch subset and KUDA contexts are single-threaded.
Concurrent requests therefore interleave their decode tokens through one
continuous-batching scheduler rather than running independent engines.

## Build & run

```bash
# host selftests (clang + KUDA CPU sim, no SDK needed)
bash projects/PyTorch/scripts/run_host_selftest.sh     # torch C core (109 asserts)
bash projects/vLLM/scripts/run_host_selftest.sh        # engine/unit suite (82 tests)
bash projects/vLLM/scripts/test_openai.sh              # OpenAI protocol (13 checks)

# guest build: PyTorch stages libtorch.a/torch.h, vLLM stages the gguf/tok
# libs + installs the vllm package; each then drives the python port's
# torch-ext/vllm-ext target to link _torch/_vllm as dlopen'd .so's into
# lib-dynload.  Python itself builds the plain interpreter only.
make -C porting.qemu/system ARCH=aarch64 HW=virt projs PyTorch vLLM Python
make -C porting.qemu/system ARCH=aarch64 HW=virt sd

# in the guest
python3 /data/test/vllm/run_all.py                     # 67 tests (engine + quant + archs)
python3 /lib/python3.12/site-packages/vllm/examples/generate.py MODEL --device kuda
python3 -m vllm.entrypoints.openai.api_server --model MODEL --port 8080
```

`projects/Makefile` orders `PyTorch: Python` and `vLLM: Python PyTorch`;
kuda is auto-built by `PyTorch/Makefile` when `libkuda.a` is not staged,
and vLLM auto-builds the gguf/tok archives from `projects/llm` when absent.

## Verification

- **torch C selftest**: 109 known-value assertions incl. Q4_K/Q6_K
  dequantize + quantized-linear CPU↔KUDA equivalence and device-only
  storage checks (`PyTorch/tests/test_torch.c`).
- **vLLM host suite**: 82 unittest cases — paged block manager (CoW,
  prefix cache), continuous-batching scheduler, sampler, GGUF/HF/npz
  loaders + tokenizers (incl. the `attn_output`/`attn_o` GGUF spelling
  regression), Q4_K/Q6_K quantized linear + keep-quantized GGUF
  loading, gemma/gemma2/phi3 arch variants (trait configs, cross-format
  weight identity, softcap/post-norm logits, chat templates), a
  device-resident suite (chunked device upload, device quantized linear,
  `zeros_device` KV/rope, device-to-device CoW block copies, ops on
  device-only operands), and end-to-end generate on cpu and kuda against
  a pure-Python reference forward.
- **OpenAI protocol (host)**: `scripts/test_openai.sh` drives a real
  subprocess server — models, chat/completions non-stream + SSE, greedy
  determinism, stop strings, usage arithmetic, concurrent batching, 400/
  404 handling, early-disconnect survival (13 checks).
- **Guest (QEMU virt)**: `data/test/vllm/run_all.py` 67 OK,
  `data/test/pytorch/run_all.py` 23 OK, `data/test/python/run_all.py`
  119 OK. The OpenAI server is additionally verified host→guest over QEMU
  user-net hostfwd (`/v1/models`, chat non-stream, chat/completions SSE).
- **Real GPU board (AMD Strix Halo, gfx1151)**: a real ~800 MB
  Llama-3.2-1B GGUF loads fully device-resident into the kernel's
  `sys_dma` memory (g2dd-transport KUDA BSP) and greedy decode matches
  the native Linux vLLM reference token-for-token; the python3 heap stays
  at 43 MB with the GUI live. The SGLang subset serves this same engine
  over HTTP from the board (see `projects/SGLang`).

Guest loopback HTTP *clients* are limited by the EwokOS TCP stack (no
`getsockname`, no ephemeral `bind(0)`, non-blocking send returns EAGAIN
before connect completes), so the in-guest OpenAI verification is done
host→guest; the server itself binds a concrete host:port via a
`server_bind` that skips the unsupported queries.

## Threading & process model

Single process, single engine thread. The KUDA context is process-wide and
not thread-safe (see the kuda README); the HTTP server serializes every
engine step under a global lock. Host-master torch operands transfer
synchronously per op; on KUDA devices the weights, KV cache and rope
tables stay resident in device memory across steps (device-only
storages).