# kllm — ported q4o inference engine on KUDA

`projects/kllm` is the q4o engine (renamed to `kllm`) ported to EwokOS
with a **KUDA** compute
backend.  The original host-side engine core (GGUF reader, tokenizer,
quantization, weight store, tensor cache, expert pool, sampler, CPU reference
backend) and its public `Backend` seam are kept; the CUDA-runtime backend is
replaced by a KUDA driver-API backend (`src/backend/kuda_backend.cpp`) and an
offline-compiled sm_87 cubin (`kllm_ops.cubin`).

A dense transformer path (`src/dense.cpp`, `include/kllm/dense.hpp`) was added
on top of the shared engine components.  It supports:

- **llama / mistral**: RMSNorm, GQA, interleaved RoPE, optional llama3
  `rope_freqs`, SwiGLU FFN, tied or untied head, optional q/k norms.
- **qwen2 / qwen3**: NeoX RoPE, per-head q/k RMSNorm, SwiGLU FFN, tied head,
  ChatML prompt template.
- **gemma4** (`gemma-4-E4B-it`): per-layer token embedding (PLE: Q5_K host row
  read/dequant, BF16→F32 `per_layer_model_proj`, per-layer `inp_gate`/`proj`
  F32 GEMV, `per_layer_proj_norm` scaled by 1/√2, layer output scale),
  shared KV across 42 layers (24 producer layers, last 18 reuse layers 22/23),
  sliding-window attention (512, alternating 5 SWA + 1 full pattern, head dim
  256/512), attention scale 1.0, GELU-tanh FFN, post-attention/post-FFW/PLE
  norms fused with residual add, final logit softcap 30, embedding scale
  √n_embd, raw UTF-8 BPE tokenizer with U+2581 space escaping and byte
  fallback, and the Gemma-4 turn prompt template.

The original Qwen4-specific path (hyper-connections, MoE, QSA indexer,
DeltaNet, PLE) remains in the tree and compiles; its legacy backend operations
are not implemented by the dense-scoped KUDA backend.

## Layout

| Path | Content |
| --- | --- |
| `include/kllm/` | original engine headers (namespaces renamed to `kllm`) + `dense.hpp` |
| `src/*.cpp` | original engine core (gguf, tokenizer, quant, weight_store, engine, attention, moe, ple, ...) + `dense.cpp` |
| `src/backend/cpu_backend.cpp` | CPU reference backend (also extended with the dense ops) |
| `src/backend/kuda_backend.cpp` | KUDA driver-API backend (`kuda.h`): buffers, copies, launches, packed IMMA GEMV, F32 GEMV, RoPE/NeoX, GQA, RMSNorm, fused residual norms, silu/gelu mul, add, scale, argmax |
| `src/backend/kuda/kllm_kernels.cu` | kllm-specific device kernels |
| `src/backend/kuda/kllm_ops_all.cu` | cubin aggregation TU: kllm kernels + KUDA packed IMMA Q4_K/Q6_K GEMV ops + gelu_mul, rms_add, rms_add_scale_norm, gemv |
| `tools/kllm_cli.cpp` | `kllm` CLI (architecture-selected chat template) |
| `scripts/build_cubins.sh` | builds `kllm_ops.cubin` for Orin Nano (sm_87): prefers the in-house `projects/kudacc/bin/kudacc`, falls back to nvcc (`USE_NVCC=1`) |
| `src/backend/kuda/kllm_ops.tensor.kernels` | kudacc coverage ledger for `kllm_ops_all.cu` (`KUDACC_TENSOR=1 KUDACC_DIV_SHFL=1`; registers the unused `q4k_gemvc8r2` pointer-model decline) |
| `scripts/host_kuda_stub.cpp` | links the host CPU-reference `kllm` |

## Build

```bash
make -C projects/kllm ARCH=aarch64 HW=orin.nano     # direct: libkllm.a + rootfs/bin/kllm + rootfs/models/kllm_ops.cubin
make projs                                           # default project build now includes kllm
sh projects/kllm/scripts/build_cubins.sh           # regenerate kllm_ops.cubin (kudacc, or USE_NVCC=1 nvcc)
sh projects/kllm/scripts/verify_kudacc_cubin.sh    # kudacc build + kmeta/multi-kernel contract checks
make -C projects/kllm host HOST_CXX=clang++        # host CPU-reference binary (macOS/Linux)
```

`build_cubins.sh` now compiles the same aggregation TU with the in-house
`kudacc` device compiler when `projects/kudacc/bin/kudacc` exists (override
`KUDACC=<path>`, or set `USE_NVCC=1` to keep the nvcc flow).  The emitted
`kllm_ops.cubin` contains 91 sm_87 kernels; `q4k_gemvc8r2` is a registered
`decline:pointer_model` in `kllm_ops.tensor.kernels`, and the generated cubin
passes `verify_multi` / `verify_kmeta`.  Under the `KUDACC` define the
aggregation TU omits the legacy qwen4 struct-by-value kernels
(`kllm_weighted_sum`, `kllm_iq4xs_gemv_warp`, `kllm_iq_gemv_subwarp`) and the
unused `kllm_matvec_*` helpers; `kuda_backend.cpp` treats those three lookups
as optional and raises only if a legacy qwen4 path calls one, so the dense
llama/qwen/gemma decode path is unaffected.  The kudacc parser extensions used
by this TU cover `__restrict__` in parameter declarators, named/functional
casts, `constexpr` scalar constants, anonymous `namespace` blocks, struct
array fields, and `__fadd_rn`/`__fsub_rn`/`__fmul_rn`/bitcast lowerings.
The resulting `kllm_ops.cubin` passes `verify_multi` (all 91 kernels) and
`verify_kmeta` (15 rules); `q4k_gemvr` and `attention_decode_gqa3_hd64` are
byte-identical to the board-verified `projects/kuda/cubin/ops.orin.cubin`, and
the host sm_87 warp emulator reproduces reference results for
`kllm_add_inplace`, `kllm_scale_inplace`, `kllm_silu_mul`, `kllm_rmsnorm`,
`kllm_argmax`, `argmax_f32`, `kllm_gemv_q4k`, `kllm_gemv_q6k`, `kllm_rope`,
`kllm_rope_neox`, `rms_rope_qk`, `add_rmsnorm_rows`, `rms_add`,
`kllm_gqa_decode`, and the packed IMMA kernels `q4k_gemvr`, `q4k_gemv3r`,
`q6k_gemvr`, `q6k_gemv3r`, `q4q6k_gemv3r`, and the fused
add+RMSNorm+QKV+RoPE / add+RMSNorm+FFN kernels `q4k_gemv3r_rope_an`,
`q4q6k_gemv3r_rope_an`, `q4k_ffn_an` (against repacked Q4_K/Q6_K test blocks;
`q4q6k_gemv3r` was checked across its q4/q6 CTA split with outputs 768.000061 /
768.000061 / -8192; non-uniform Q4_K/Q6_K blocks match the CPU reference dot
products: -3.660156 vs packed -3.660154, 57.445312 vs packed 57.445320; the
fused kernels reproduce 694.101562 / 694.101562 and 694.101562 / -7403.750000
for add+norm+RoPE QKV, and 117.619034 for `q4k_ffn_an`).
Against the nvcc sm_87 cubin the kudacc cubin shrinks the hot dense-path
kernels substantially in code size/instructions (e.g. `q4k_gemvr` 11.6 KB/724
vs 18.8 KB/1176 instrs, `q6k_gemvr` 32.3 KB vs 34.9 KB,
`attention_decode_gqa3_hd64` 13.2 KB/828 vs 31.6 KB/1976,
`kllm_gqa_decode` 6.2 KB/389 vs 12.9 KB/808,
`kllm_rmsnorm` 3.1 KB/194 vs 5.2 KB/328), with the same fused decode path
selected by `kuda_backend.cpp`.

End-to-end host-emulator check (local validation harness, not part of the
device build): a host build of `kllm` linked to a KUDA driver-API runtime
backed by the sm_87 warp emulator loaded the kudacc `kllm_ops.cubin` and ran
Llama-3.2-1B Q4_K_M (`Count`, greedy, 16 tokens).  The 16 generated tokens
`ing the number of times a word appears in a text can be a useful task` match
the CPU reference token for token (2 prompt-token prefill 42.7 s, 16-token
decode 443.7 s on the emulator; the 8-token run matched as well).
Instrumented lane-step totals for the 2+1-token run (4.03e9) are dominated by
`q4k_ffn_an` 41% / `q6k_gemvr` 31% / `q4k_gemvr` 16%, matching the expected
memory-bound dense decode profile.

The cubin embeds the kllm kernels, KUDA's packed-layout IMMA Q4_K/Q6_K GEMV
kernels (`q4k_gemv.cu`, `q6k_gemv.cu`, `q46k_gemv.cu`), the fused
add+norm/GEMV kernels (`gemv_an.cu`: `qkv_an`, `ffn_an`), device argmax
(`argmax_f32`), the GQA attention kernels (`attention_decode_gqa.cu`), and the
gemma4 helper kernels (`gelu_mul`, `rms_add`, `rms_add_scale_norm`, `gemv`,
`rms_rope_qk`, `gemv_f32_gelu`).  At upload time `DenseEngine` repacks
Q4_K/Q6_K matrices into the packed 16-row-group layout and `matvec_packed`
launches `q4k_gemvr`/`q6k_gemvr` with a block size that keeps the block count a
multiple of the SM count.  On Orin the dense llama/qwen decode loop uses the
fused path: residual add + RMSNorm + packed QKV (+ RoPE where applicable) in
one launch, packed gate/up + SiLU + residual norm in one launch, fused per-head
Q/K/V norm + RoPE (`rms_rope_qk`/`rms_rope_qkv`), device argmax, and the GQA
attention kernels (`attention_decode_gqa3`/`gqa3_hd64` for hd<=128 and
`attention_decode_gqa` block-per-head for hd 256/512).  Gemma4 additionally
fuses its GELU FFN with the post-attention residual RMSNorm
(`gemma_ffn_an_2560`), fuses the post-FFN residual RMSNorm into the PLE GELU
gate (`gemma_ple_gate_2560`), uses native BF16 GEMV for
`per_layer_model_proj`, and dequantises the per-token Q5_K PLE row on device
(`kllm_q5k_row_fast`) with a host row cache.  On EwokOS, shards over 2 GiB bypass the 4 GiB-capped file
`mmap` emulation: tensors are streamed with chunked `pread` and large packed
matrices are repacked+uploaded in 4096-row tiles, so the host staging
footprint stays small (Gemma4's 1.8 GiB PLE table is read one 7392-byte row per
token directly from the file).

## Running on Orin Nano

Models on the board: Llama-3.2-1B-Instruct Q4_K_M (`/nvme/models/llama.gguf`),
Qwen3-4B-Instruct-2507 Q4_K_M (`/nvme/models/qwen.gguf`), Gemma-4-E4B-It Q4_K_M
(`/nvme/models/gemma-4-E4B-it-Q4_K_M.gguf`).  The cubin is copied next to the
binary or passed with `--cubin`.

```text
/mnt/kudacc/<slot>/00llm /nvme/models/llama.gguf \
    -p "Count from 1 to 30." -n 64 --temp 0 --ignore-eos \
    --cubin /mnt/kudacc/<slot>/00n.cubin

/mnt/kudacc/<slot>/00llm /nvme/models/qwen.gguf \
    -p "Count from 1 to 30." -n 64 --temp 0 --ignore-eos \
    --cubin /mnt/kudacc/<slot>/00n.cubin

/mnt/kudacc/<slot>/00llm /nvme/models/gemma-4-E4B-it-Q4_K_M.gguf \
    -p "Count from 1 to 30." -n 64 --temp 0 --ignore-eos \
    --cubin /mnt/kudacc/<slot>/00n.cubin

/mnt/kudacc/<slot>/00llm /nvme/models/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf \
    --raw -p Count -n 8 --temp 0 --ignore-eos --quiet \
    --ctx 8192 --cache-mb 4096 --kv-pool-blocks 4096 \
    --pack /nvme/models/qwen4-experts-v2.pack \
    --cubin /mnt/kudacc/<slot>/00n.cubin
```

The Qwen4-35B-A3B (qwen4exp) model is split across two files in
`/nvme/models`: the main `Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf`
and the PLE shard `ngram-Qwen4-35B-A3B-ngram-Q8_0.gguf` (passed with
`--ple-shard` or `KLLM_PLE_SHARD`; a sibling shard is found automatically).
**4 GiB expert pool + 4096 KV blocks** is verified stable on the 8 GiB Orin
Nano once the loader publishes only UEFI-usable RAM (the earlier 4 GiB
`kuMemAlloc` failure was the top-tail reclaim corruption, not a true memory
shortage); `--pack` points at the contiguous expert pack
`qwen4-experts-v2.pack` (one NVMe read per expert; optional but ~35% faster
decode). Greedy output matches the host CPU
baseline token for token (`ing the number of distinct values in a` for
`Count`, 8 tokens).  Reaching 3 GiB required fixing three kernel/board memory
limits: compaction returned evacuated source pages to the LIFO free-list head
(so windows larger than 64 pages could never finish) and retargeted PTEs one
page at a time (fixed by holding window pages and batching the page-table
walk); the Orin BSP mapped the whole address span instead of the UEFI usable
ranges minus firmware carveouts, letting CPU speculation touch the firewalled
`0xbe000000` carveout and allocating the mis-reported top carveout at
`0x267400000` (which caused SNOC `Carveout Uncorrectable Error` faults).

Options: `--prompt/-p`, `--tokens/-n`, `--ctx`, `--temp`, `--top-k`, `--top-p`,
`--seed`, `--system`, `--raw` (no chat template), `--ignore-eos`, `--quiet`,
`--show-tokens`, `--backend kuda|cpu`, `--cubin PATH`.  Greedy (`--temp 0`)
uses the device argmax kernel so only 4 bytes come back per token; sampling
copies the logits to the host (Gemma4 applies the 30.0 logit softcap there).
Default `--ctx` is 2048 (works for all three; `--ctx 512` also tested).

## Measured performance (Orin Nano / GA10B, 2026-12-23)

Prompt `Count`, `--raw -n 64 --temp 0 --ignore-eos --quiet`, NVMe models
(`/nvme/models/{llama,qwen,gemma-4-E4B-it-Q4_K_M}.gguf`), final fused cubin
(`kllm_ops.cubin`).  Decode rate is `64 / decode_ms`; load time is the
`ready in` line.

| Model | Device weights / tensors | Load | Prefill | Decode | Effective weight BW |
| --- | --- | ---: | ---: | ---: | ---: |
| **Llama-3.2-1B Q4_K_M** | 0.745 GiB / 146 | 4.6 s | 2 tok in 36.0 ms (55.5 tok/s) | 64 tok in 649 ms (**98.6 tok/s**, 10.14 ms/tok) | 78.9 GB/s |
| **Qwen3-4B-Instruct-2507 Q4_K_M** | 2.320 GiB / 398 | 9.3 s | 1 tok in 54.2 ms (18.5 tok/s) | 64 tok in 1928 ms (**33.2 tok/s**, 30.12 ms/tok) | 82.7 GB/s |
| **Gemma-4-E4B-It Q4_K_M** | 2.784 GiB / 622 | 11.2 s | 2 tok in 103.9 ms (19.2 tok/s) | 64 tok in 2342 ms (**27.3 tok/s**, 36.60 ms/tok) | 81.7 GB/s |

Effective weight BW is active packed weight bytes (the device-uploaded bytes)
divided by decode time; the board theoretical HBM roofline is 102.4 GB/s and
the measured single large GEMV ceiling is ~97 GB/s.  The remaining 15-20 %
gap to the roofline is in small-matrix QKV kernels (per-block activation
quantisation-table setup), non-weight attention/norm work and per-launch
fixed cost; the three models are at 79-84 GB/s effective (77-82 % of the
theoretical roofline) while LLM reference `projects/llm` on the same board
reports 92-95 tok/s (Llama), 28-31 tok/s (Qwen3-4B) and 20.6-22.4 tok/s
(Gemma-4) for the final4 cubin.
An interleaved same-boot A/B against the preceding kllm build measured
Llama 654.0 -> 649.6 ms, Qwen 1928.7 -> 1927.9 ms and Gemma 2386.3 -> 2341.3 ms
(64 tokens): the gains come from 384-thread/16-block geometry for the fused
`qkv_an`/`ffn_an` kernels, `__launch_bounds__(256,3)` on the mixed Q4/Q6
`q4q6k_gemv3r` kernel, and Gemma's fused post-attention RMSNorm FFN
(`gemma_ffn_an_2560`) and post-FFN RMSNorm PLE gate (`gemma_ple_gate_2560`)
kernels; output tokens match the baseline for all three models.

Verified outputs: greedy output for raw `Count` matches the previous kllm
baseline token for token on all three models (Llama
`"ing the number of times a word appears..."`, Qwen
`" the number of ways to select 3 distinct numbers..."`, Gemma
`"CountCount..."`); token IDs for all three prompt templates match the
reference `tok_ids` tool token for token.  Chat-prompt greedy prefixes also
match the reference `llm --gen` output (Llama `"Here we go:\n\n1, 2, ..."`,
Qwen `"1, 2, ..., 10, ..."`, Gemma `"Here is the count from 1 to 30:...`").

Historical progression on GA10B: the original engine matvec kernels
(`matvec_rows_w`, one warp per row, byte-wise dequant) reached ~3.6 GB/s
(~29 ms/token decode); coalesced warp-per-row GEMV reached ~35.9 ms/token;
packed IMMA upload reached 12 ms/token; the 2026-12-20 baseline was
82.9 / 26.8 / 18.8 tok/s (Llama/Qwen3/Gemma4); the fused Orin decode path
reaches 99.0 / 33.6 / 27.1 tok/s.

## Qwen4-35B performance (Orin Nano / GA10B, 2026-12-21)

`--raw -p Count -n 8 --temp 0 --ignore-eos --quiet --ctx 8192
--cache-mb 1536 --kv-pool-blocks 8192`, fresh boot:

| Build | Prefill (1 prompt token) | Decode (7 decode forwards) | Notes |
| --- | ---: | ---: | --- |
| initial qwen4 port (1 GiB pool, 4 GiB-capped sdfsd readahead) | 6.9 s (0.14 tok/s) | 13.3 s / 7 = 1.90 s/tok (0.52 tok/s) | output matches host |
| final (1.5 GiB pool, shared device staging, pipelined MoE, sdfsd random-read bypass) | 2.75 s (0.36 tok/s) | 3.71 s / 7 = 0.53 s/tok (~1.9 tok/s) | ~3.6x decode, ~2.5x prefill |
| largest verified pool (3 GiB pool, kernel carveout + compaction fixes) | 13.16 s (0.08 tok/s) | 3.76 s / 7 = 0.537 s/tok (1.86 tok/s) | output matches host; prefill pays one-time compaction |
| optimized Qwen4 path (4 GiB pool, 4096 KV blocks, expert pack, default prefetch 4) | 9.65 s (0.10 tok/s) | 1.60 s / 7 = 0.229 s/tok (**4.37 tok/s**) | ~2.3x decode vs pre-pass; `ing the number of distinct values in a` |
| same-address CPU/GPU expert pool (4 GiB shared arena, direct NVMe DMA into pool) | 5.83 s (0.17 tok/s) | 1.27 s / 7 = 0.181 s/tok (**5.53 tok/s**) | same output; no per-token expert HtoD staging |
| operator path pass (two-row IQ4_XS, cooperative Q5_K scales, coalesced DeltaNet update) | 6.29 s (0.16 tok/s) | 1.07 s / 7 = 0.153 s/tok (**6.52 tok/s**) | same output; GPU compute waits cut further |

### 2026-12-21 performance pass (Orin Nano, 4 GiB pool + 4096 KV blocks)

Prompt `Count`, `-n 8 --temp 0 --ignore-eos --quiet --ctx 8192`, fresh boot:

- **Sub-warp IQ GEMV** (`kllm_iq_gemv_subwarp` in the cubin, used for both
  `matvec_device()` and `matvec_group()`): lanes cooperatively decode one row
  in G-lane sub-warps (G = next power of two covering the super-blocks instead
  of one scalar thread per row). With `--prefetch 4`, decode went from
  3.44 s/7 (2.03 tok/s) to 2.60 s/7 (2.69 tok/s); gather stalls fell from
  2.43 s to 1.72 s.
- **Contiguous expert pack** (`qwen4-experts-v2.pack` via `--pack` or
  `KLLM_PACK`): one read per expert instead of three ragged tensor reads;
  with the NVMe driver queuing multi-chunk reads in one batch (`nvme_read`
  uses the streaming path whenever a request exceeds one `max_xfer` command),
  decode reached 1.90 s/7 (3.69 tok/s) with `--profile`, pbusy falling from
  1.57 s to ~0.79 s.
- **DeltaNet step kernel**: q/k staged in shared memory, scale/decay computed
  once per head block, decay folded into the k-dot pass, and vectorized state
  rows — `prof dn` GPU wait dropped from 0.384 s to 0.329 s over the run.
- **EwokOS default prefetch depth 4**: the BSP serialises NVMe commands behind
  one lock, so a small worker pool hides the VFS/ext3 round trip without
  lock contention (depth 8 regressed to 1.97 s/7).
- **Concurrent expert pread + DMA zero-copy staging**: EwokOS libc `pread`
  now uses `vfs_pread()` (explicit offset, no global seek/read lock), the pack
  shard opens parallel read descriptors, and Prefetcher workers read expert
  slots into per-worker `dma_alloc_cached` buffers through the VFS
  `dev_read_dma()` / `sdfsd` `read_phys` path (NVMe fills the buffer
  directly, bypassing the shm bounce copy). NVMe BSP coalesces concurrent
  normal and physical DMA reads into one SQ batch (`nvme_read_batch`).
  Decode profile: `pbusy` dropped from 0.82 s to ~0.62 s, `gather` 1.07→0.96 s.
- **Operator path**: new warp-per-row `kllm_iq4xs_gemv_warp` for resident
  IQ4_XS projections (`prof dn` 0.329→0.280 s), and a device PLE path
  (`kllm_ple_gated_value` + `kllm_ple_conv_add`) replacing the host
  sync/copy round trips (`decode delta ple` 0.112→0.018 s).
- Final non-profile decode: **7 tokens in 1601.7 ms (4.37 tok/s, 228.8
  ms/token)**; profile delta gather 0.96 s, pbusy 0.62 s, `prof dn` 0.28 s.

### Same-address CPU/GPU expert pool (Orin Nano)

The expert pool now lives in memory the CPU and GPU address at the same
virtual address, so a loaded expert is read in place instead of being copied
host-to-device on every MoE step:

- Pool layer arenas are quantized to the GA10B 64 MiB slot granularity
  (64 slots total = 4 GiB; 16 layers at 64 MiB, 24 at 128 MiB). Each 64 MiB
  chunk is claimed with `SYS_ALLOC_PHY_CONTIG`, mapped as a GPU slot through
  `ga10b_dev_map()` (VAs 16–20 GiB), and mapped on the CPU at that same VA
  with `SYS_MEM_MAP_NOCACHE`. Consecutive chunks form each layer's contiguous
  arena; `KudaBackend::is_device_addressable()` recognizes the shared range.
- The Prefetcher writes directly into the shared arena. `libewoksys` extends
  the DMA registry with `dma_register_external()` so `vfs_pread_dma()` /
  `sdfsd` NVMe reads fill the pool physical pages directly (no staging copy);
  a 64 MiB boundary crossing falls back to the per-worker DMA stage.
- Coherence: CPU writes use the NOCACHE alias; the GPU mapping starts clean
  after a one-time L2 flush/invalidate, and a pool eviction marks shared
  storage dirty so `ga10b_dev_sync_to_gpu()` runs before the next MoE stage.
  The 8-token run had 0 evictions; a 32-token run had 15 evictions and still
  produced coherent output at 5.94 tok/s (168.3 ms/token).
- Final non-profile decode: **7 tokens in 1266.3 ms (5.53 tok/s, 180.9
  ms/token)** (vs 1601.7 ms / 4.37 tok/s before the shared pool), output
  unchanged (`ing the number of distinct values in a`); prefill 5.83–6.37 s.
  Profile delta gather 0.62 s (was 0.96 s), pbusy 0.54 s (was 0.62 s).
  Prefetch depth stays 4 (depth 8 measured 1315 ms/7; depth 16 ran out of host
  memory from extra worker stages).

### Operator path pass (Orin Nano)

After the shared expert pool removed per-token expert HtoD copies, the
remaining GPU compute waits were the resident quantized GEMVs and the DeltaNet
recurrence.  These changes cut them while keeping greedy output unchanged
(`ing the number of distinct values in a`):

- **IQ4_XS resident GEMV**: the 136-byte block header is loaded as one aligned
  64-bit `uint2`, the 8 quant bytes as one `uint2`, and activations as
  `float4`; the 16-entry codebook lives in warp lanes 0..15 and each weight
  lookup is a `__shfl_sync`.  Two rows per warp reuse the activation loads;
  each row keeps the original lane-to-weight mapping, accumulation order and
  shuffle reduction, so results are unchanged.  `prof dn` decode delta fell
  from ~0.176 s to ~0.137 s across the 7 decode tokens.
- **Q5_K GEMV**: the eight 6-bit scale/min pairs were recomputed in every lane
  (the SASS inner loop was ~150 instructions/block).  `kllm_q5k_gemv_fast`
  computes `d*s` and `dmin*m` once per group in lanes 0..7 and broadcasts them
  through a 64-byte per-warp shared buffer; the same arithmetic expression is
  retained.  Head phase fell from ~0.099 s to ~0.074 s over 7 tokens and
  `prof dn` dropped further to ~0.123 s.
- **DeltaNet recurrence**: the state layout is now `[h][i * d_state + j]`
  instead of `[h][j * d_state + i]`, making all 128 threads of a head read and
  write contiguous rows; the first pass is read-only and recomputes the decayed
  value on the update pass, removing one full state write/read pair.  The CPU
  reference in `cpu_backend.cpp` mirrors the layout.
- **Rejected/neutral experiments**: pre-cooperative two-row Q5_K/Q8_0, aligned
  scale loads in Q8_0, four-row IQ4_XS (register/code-size regression), and
  fused hyper-connection combine+RMSNorm (no gain) were reverted.
- Final non-profile decode: **7 tokens in 1073.5 ms (6.52 tok/s, 153.4
  ms/token)**, down from 1266.3 ms (5.53 tok/s) after the shared pool and
  1601.7 ms (4.37 tok/s) before the shared-pool pass.  Profile delta after the
  pass: `mix 0.088 s, dn 0.123 s, head phase 0.074 s, gather 0.637 s`.
  A 32-token run (15 evictions) decoded 31 tokens in 4293.0 ms (7.22 tok/s,
  138.5 ms/token) with the same continuation text as before the pass.

The largest single win was in EwokOS `sdfsd`: its global 8 MiB sequential
readahead window refilled 8 MiB for each ~300 KiB random expert read, capping
expert I/O at ~80 MiB/s.  Requests >= 128 KiB now bypass the window for one
direct streaming read, lifting prefetch throughput to ~550 MiB/s and cutting
prefill from 6.8 s to 2.8 s.  Device-side MoE now overlaps NVMe expert reads
with GPU work, and all MoE layers share one device staging buffer.

## EwokOS system gaps filled for the port

The engine is C++17 with exceptions, STL containers and POSIX file I/O; EwokOS
only builds C++14 `-fno-exceptions` with EWOK_STL and no `.init_array`.  The
following gaps were closed in the system tree:

- **EWOK_STL new headers**: `<stdexcept>`, `<chrono>` (steady/system clock on
  `clock_gettime`; its `duration::operator+/-` no longer recursed on
  same-period operands), `<thread>` (pthread wrapper + `this_thread`),
  `<condition_variable>`, `<filesystem>` (path/file_size/exists/directory_iterator),
  `<system_error>`.
- **EwokOS `sdfsd`**: random reads >= 128 KiB bypass the shared 8 MiB readahead
  window (see Qwen4 performance above); the board initramfs was repacked with
  this `sdfsd` (built with the kernel's legacy 504-byte `sys_info_t` ABI).
- **EWOK_STL header fixes**: `pair::operator<` is now lexicographic (was
  first-only, collapsing `map<pair<...>,...>` keys); `pair` gets forwarding/move
  constructors; `unordered_map` grows buckets dynamically (was fixed 32, making
  128k-token vocabulary insertion quadratic); `map::emplace`/`lower_bound`,
  `unordered_map::count`, `vector::assign(const T*)`/range insert,
  `string::stoi/stol/stoul/stoll/stoull/stof/stod` and non-const `data()`,
  `random_device`/`uniform_real_distribution`, `<cmath>` float overloads
  (`fabs/sqrt/exp/log/pow/round/log1p/log1pf/fmaf`), `<cstdlib>` export of
  `strtoll/strtoull/strtof`, generic `std::getline`.
- **EWOK_STL I/O fixes**: `openmode` is a bitmask again (`in=1, out=2, app=4,
  ate=8, binary=16, trunc_=32`; previously `binary=4` collided with `trunc_`
  and truncated every binary `ifstream`); `fstream` gained `std::string`
  constructors and a short-read loop in `xsgetn`; `ios_base::in/out/...`
  aliases for portable `std::ios::binary`.
- **C++ runtime**: `src/cxx_runtime.cpp` now provides the Itanium ABI
  exception shims used when a TU is built with `-fexceptions` (`__cxa_throw`
  prints the exception's `what()` and aborts, `__gxx_personality_v0`,
  `_Unwind_Resume`, typeinfo vtables, `__cxa_throw_bad_array_new_length`,
  `__assert_func`).
- **libc**: file-backed `mmap()` emulation (heap block + `pread`, used to map
  the 807 MB Llama shard), `madvise()`/`MADV_*` aliases, `mman.h` declarations.
  kllm itself avoids mapping shards > 2 GiB and streams tensors instead.

In `kllm` itself: unbuffered GGUF/tokenizer header reads were replaced with
buffered readers (VFS reads are ~1 MB syscalls), the tokenizer byte table is
lazily initialised (namespace-scope constructors are not run on EwokOS) and
supports `llama-bpe`/`llama3` digit grouping, qwen pre-tokenization, and the
Gemma-4 raw UTF-8 BPE (U+2581 spaces, newline-run tokens, `<0xXX>` byte
fallback, token types 3/4 treated as atomic specials).  `DenseEngine` skips the
output head on prompt tokens and uses device argmax for greedy decoding.
