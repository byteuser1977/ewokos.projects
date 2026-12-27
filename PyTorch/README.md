# PyTorch — a torch-compatible inference subset on KUDA

Hand-written PyTorch-compatible layer for EwokOS (no upstream PyTorch
vendored), following the `projects/kuda` / `projects/llm` precedent:
a clearly promised subset, everything else fails honestly. Compute is a
portable C core (**libtorch.a**) with per-op dispatch to KUDA kernels;
the Python surface is a static `_torch` CPython extension plus a
pure-Python `torch` package. `projects/vLLM` builds its vLLM-compatible
serving engine on top of this subset.

## Promise surface

- **Tensor**: float32 + int64, up to 8 dims, shape/strides/views,
  refcounted shared storage. `tensor/zeros/ones/empty/full/arange/randn/
  frombuffer/cat`, `reshape/view/transpose/t/permute/flatten/select`,
  slicing (`t[1]`, `t[:, 1:]`, negative indices), `clone/detach/
  contiguous/copy_/fill_/zero_`, `item/tolist/size/numel`.
- **Ops**: broadcast `+ - * /` and comparisons (tensor masks),
  `matmul/mm/@/dot` (2D, matvec, batched broadcast), `sum/mean/max/min/
  argmax` (whole-tensor or per-dim, keepdim), `exp/log/sqrt/abs/neg/
  tanh/sigmoid/relu/gelu/silu`, `softmax`, `layer_norm`, `rms_norm`,
  `linear`.
- **nn**: `Module/Linear/ReLU/GELU/SiLU/LayerNorm/RMSNorm/Sequential/
  Flatten`, `state_dict/load_state_dict`, `to/cpu/cuda/eval/train`,
  `torch.nn.functional` mirrors the free functions.
- **Devices**: `"cpu"` and `"kuda"`; `"cuda"` is an alias for kuda.
  `torch.cuda.is_available()` reports the KUDA backend.
- **Device-only storage**: `torch._kuda_alloc/_kuda_upload_at/_kuda_free/
  _kuda_memset/_kuda_download_rows` + `torch.from_device` build tensors
  whose bytes live only in KUDA device memory (`data=NULL` + device
  pointer) — the vLLM/SGLang loader uses them for device-resident weights,
  KV caches and rope tables, so model size is bounded by device memory
  rather than the process heap.
- **Quantized weights**: `torch.q4_k` / `torch.q6_k` weights-only dtypes —
  raw ggml Q4_K/Q6_K super-blocks wrapped via `frombuffer(raw, dtype=...)`,
  opaque to elementwise ops; `linear` consumes them (KUDA
  `q4k_gemv`/`q6k_gemv`), `t.dequantize()` expands them to fp32.
- **Persistence**: `torch.save/torch.load` round-trip tensors and
  `state_dict`s (see deviations).

## Deviations from upstream PyTorch

| Area | Upstream | This subset |
|---|---|---|
| autograd | full tape | none: `requires_grad` is a settable flag, `backward()` raises `RuntimeError`, `grad` is `None`, `no_grad()` is a no-op |
| dtype | many | float32 + int64 compute, plus weights-only q4_k/q6_k blobs (linear + dequantize only); no dtype inference (`tensor([1,2])` is float32); int64 supports creation/item/tolist/comparison, no arithmetic |
| device | CUDA/... | `"cpu"`/`"kuda"` (`"cuda"` aliases kuda); tensors default to a host master copy (`.to(device)` retags + clones); opt-in device-only storages keep bytes resident in KUDA device memory (`from_device`, used by the vLLM/SGLang loader) |
| save/load | pickle zip | **npz subset** (uncompressed zip of `.npy`, `<f4`/`<i8`, C order, no numpy needed); upstream pickle files are NOT readable |
| RNG | MT19937/Philox | xorshift64* + Box-Muller; `manual_seed` reproducible within this subset only |
| threads | threadpool | single-threaded; `set_num_threads()` accepted and ignored, `get_num_threads()` is 1 |
| gelu | erf or tanh | always the tanh approximation (matches the KUDA kernel) |
| max/min with dim | (values, indices) | values only |
| empty() | uninitialized | zero-filled |
| Linear init | kaiming-uniform | `randn * in_features**-0.5` (no uniform RNG) |
| indexing | full advanced indexing | int/slice/tuple of them, positive slice steps only |
| nn.Module | hooks/buffers/... | parameters + submodules only, no hooks, no distinct buffers |

## KUDA dispatch

On `device="kuda"` each covered op runs as upload → kernel → download
(synchronous, host master copy). Tensors with device-only storages skip
the weight upload/download and launch against the resident device
buffers; host-facing paths (`contiguous`, element access) materialize on
demand. Covered ops map to the built-in
`kuda_sim_module_ops` kernels:

| torch op | KUDA kernel |
|---|---|
| add / mul (same shape) | `vec_add` / `vec_mul` |
| matmul 2D×2D | `gemm` |
| matmul 2D×1D | `gemv` |
| linear (1D/2D input) | `gemv` / `gemm` (+bias) |
| linear (q4_k/q6_k weight) | `q4k_gemv` / `q6k_gemv` |
| softmax (last dim) | `softmax` |
| layer_norm | `layernorm` |
| rms_norm | `rmsnorm` |
| gelu / silu | `gelu` / `silu` (in-place kernels) |
| argmax (whole tensor) | `argmax_f32` |

**CPU fallback** (explicit transfer, numerically identical, documented
here): broadcast shapes, sub/div/comparisons, batched (>2D) matmul,
>2D linear, all reductions except whole-tensor argmax, exp/log/sqrt/
abs/neg/tanh/sigmoid/relu, per-dim softmax on non-last dims, cat and all
shape ops. int64 arithmetic is rejected, not silently cast.

Backend selection: device name containing `"sim"` →
`kuModuleLoadData(&kuda_sim_module_ops)` (the CPU sim, always available
on virt); real BSPs → `kuModuleLoad($TORCH_KUDA_IMAGE)` with default
`/apps/kuda/cubin/ops.cubin`. No new `.cu` kernels are introduced; the
sim descriptor already covers every dispatched op. libkuda.a only carries
a weak empty descriptor, so libtorch.a compiles the ops C twins
(`-x c -DKUDA_SIM`) to provide the strong 68-kernel table on virt.

## Layout

| Path | Content |
|---|---|
| `include/torch.h` | public C API (tensor/storage/dtype/device/ops) |
| `libs/torch` | libtorch.a: `tensor.c` (lifecycle/views), `cpu_ops.c` (portable ops), `kuda_dev.c` (ctx/module/memory), `dispatch.c` (op→kernel table) |
| `module/torchmodule.c` | `_torch` CPython extension (static builtin) |
| `torch/` | pure-Python package: `__init__.py`, `functional.py`, `nn.py`, `_io.py` (npz) |
| `tests/test_torch.c` | 109-assertion known-value C selftest incl. CPU↔KUDA + quantized-linear equivalence + device-only storage checks |
| `scripts/run_host_selftest.sh` | host selftest through the KUDA CPU sim |
| `examples/mlp.py` | fixed-weight MLP + LayerNorm vs hand-computed reference |
| `../data/test/pytorch/` | guest Python test suite (`test_torch.py`, 23 tests) + `run_all.py` |

## Build & run

```bash
# host C selftest (clang + KUDA CPU sim, no SDK needed)
bash projects/PyTorch/scripts/run_host_selftest.sh

# guest build: PyTorch stages libtorch.a/torch.h + installs the torch
# package, then drives the python port's torch-ext target to link _torch
# as a dlopen'd .so into lib-dynload.  Python itself builds unchanged.
make -C porting.qemu/system ARCH=aarch64 HW=virt projs PyTorch Python
make -C porting.qemu/system ARCH=aarch64 HW=virt sd

# in the guest
python3 /data/test/python/run_all.py            # CPython port suite
python3 /data/test/pytorch/run_all.py           # torch subset suite
python3 /lib/python3.12/site-packages/torch/examples/mlp.py
```

`projects/Makefile` orders `PyTorch: Python`; kuda is auto-built by
`PyTorch/Makefile` when `libkuda.a` is not staged. Note: the python
Makefile has no header dependency tracking — after `torch.h` changes
remove `projects/python/3.12/<arch>/dynobj/port/torchmodule.o` (and after
kuda header changes rebuild kuda) manually.

## Threading & process model

The KUDA context is process-wide and not thread-safe (see kuda README);
use this torch subset from a single thread. Host-master operands transfer
synchronously per op — correctness first; device-only storages (the
vLLM/SGLang loader path) keep weights/KV resident in device memory across
ops.