# kuda — CUDA driver-API style GPU compute library

In-house GPU compute driver API library **libkuda** (named independently
of NVIDIA's CUDA trademark). Types, enums and function signatures follow
NVIDIA's driver API (`cu*` style, `_v2` aliases), so CUDA driver-API
sources compile against it largely unchanged.

## M0 scope

Implemented: init / device / context, **module load** in the formats the
back end supports (cubin / fatbin / kfatbin, plus the RV64+RVV `.rvk` PIC
image, `rvk_image` v5), function query, memory management, kernel launch,
streams and events, occupancy,
and **CUDA-compatible graphs** (`kuGraph*` build/instantiate/launch plus
`kuStreamBeginCapture`/`EndCapture` stream capture); the cubin loader,
QMD builder and API dispatch are fully functional without a GPU.

Not implemented: PTX JIT (compile offline with the in-house `kudacc` or
`nvcc -cubin`), arrays/textures, graphics interop, unified memory, IPC.

Hardware paths: every shipped BSP fills the graph callbacks — no
`NOT_SUPPORTED` degradation on any of them. The Orin Nano KUDA BSP
(`hardwares/nvidia/orin.nano/system/libs/kuda`) does it over the `ga10b`
driver: instantiation pre-builds QMD templates per node and a graph exec
replays the batch with one doorbell. The Adreno 690 BSP
(`hardwares/qcom/8gen3`), the SpacemiT K3 RVV BSP
(`hardwares/spacemit/k3/system/libs/kuda`) and the A210 TORQ BSP
(`hardwares/zhihe/a210/system/libs/kuda`) replay the ordered launches
through their own regular launch dispatch (driver batching included on
Adreno), so one `kuGraphLaunch` runs the whole batch in order. See wiki
chapter 32 (`docs/wiki/32-kuda-graph.md`) for the full graph walkthrough.

The K3 BSP also loads **kudacc-compiled CUDA modules**: `.rvk` / `.kfatbin`
RV64+RVV PIC images (ABI v5 `hw_caps` probes IME2 at load time and falls
back to plain RVV on older BSPs), executed on the 8× A100 cores with
FDT-discovered TCM and an IME2 weight tile cache; `k3_rvk_check` verifies
the operator set on board and `projects/llm` runs GGUF inference on the
same images. See the
[K3 Quickstart](../../hardwares/spacemit/k3/docs/QUICKSTART.md).

Deviations from NVIDIA: the current context is process-wide (not
per-thread) and the library is not thread-safe.

| Directory | Content |
|---|---|
| `libs/kuda` | The library (`include/kuda.h` + src + ops) |
| `cubin` | Sample cubin / fatbin / kfatbin files (ops, vectorAdd, sm_87) |
| `tests` | Host conformance suites (`tests/host/test_m0_conformance.c`, `test_graph.c`) |
| `scripts` | `run_host_tests.sh` (host suites), `build_cubins.sh` (offline nvcc compilation of sample kernels) |

## Build

```bash
make ARCH=aarch64 HW=virt   # defaults to aarch64/virt, see projects/make.inc
make clean
```

With `HW=8gen3` only `libs` is built. Library and headers are staged into
the shared SDK tree.

## Consumers

`projects/llm`'s inference engine dispatches compute through KUDA to the
GA10B GPU (orin.nano via gpud), the Adreno 690 (8gen3) and the SpacemiT
K3 A100 RVV cores (`.rvk`/`.kfatbin` compiled modules). Background and
handover details: `projects/llm/docs/handover.md`.

## Host conformance tests

Run the 46-API M0 contract suite plus the graph suite (185 assertions:
explicit build, cycle refusal, parameter snapshots, stream capture
fork/join, invalidate/destroy paths, numeric replay) against the host CPU
simulation backend (`backend_sim` + `bsp_default`) with no EwokOS
cross-toolchain needed:

```bash
sh scripts/run_host_tests.sh
# Same suites rebuilt with ASan + UBSan (catches teardown use-after-free
# that a plain functional run cannot see):
KUDA_SANITIZE=1 sh scripts/run_host_tests.sh
# Optional JSON receipt output:
sh scripts/run_host_tests.sh --json /tmp/kuda_m0_receipt.json
```

The runner loads the sample images through the weak-symbol default
loader, so all **46 APIs pass** (`0 FAIL`, `0 UNSUPPORTED`, `0 NOT_RUN`)
including `kuModuleLoad` of cubin / fatbin / kfatbin fixtures
(`--module`, `--fatbin`, `--kfatbin` are forwarded to the M0 binary).
Current status: M0 46 PASS, graph suite 185 PASS, both clean under
`KUDA_SANITIZE=1`; the same suites are board-verified on 8gen3.

## Host Vulkan 1.1 compute backend (`-DKUDA_VK`)

On Linux and macOS hosts, compiling `libs/kuda/src/*.c` with `-DKUDA_VK`
and `-I../vulkan/include` (the in-tree `projects/vulkan/include` Khronos
header root providing `<vulkan/vulkan.h>` and `vk_video/*.h`) activates
`backend_vk` (`libs/kuda/src/backend_vk.c`), a vendor-neutral Vulkan 1.1
compute backend that consumes `KVK1` (`.kvk`) and `.kfatbin`
(`KFATBIN_ARCH_VK = 1000`) modules emitted by `kudacc --target vulkan`:

- Builds against `-I../vulkan/include` (in-tree `projects/vulkan/include`,
  or any Khronos header root passed via `-I` / `KUDA_VK_INCLUDE`) with
  `VK_NO_PROTOTYPES` and loads the system Vulkan runtime (`libvulkan.so.1`
  / `libvulkan.1.dylib`) via `dlopen` (`-ldl` on Linux), falling back
  automatically to `backend_sim` when no Vulkan 1.1 compute device is
  present.
- Pre-records `kuGraph*` DAGs (with compute memory barriers) into reusable
  `VkCommandBuffer`s replayed in a single `vkQueueSubmit`, transparently
  re-recording when `kuGraphKernelNodeSetParams` mutates node arguments.
- Environment controls: `KUDA_VK_INCLUDE` (override Vulkan header directory
  for `scripts/run_vk_tests.sh`; defaults to `../vulkan/include`),
  `KUDA_VK_DEVICE` (device index, name substring, or `vendor:device` hex
  ID), `KUDA_VK_LIB` (loader path override), `KUDA_VK_CACHE_DIR`
  (persistent `VkPipelineCache` directory), and `KUDA_VK_DISABLE=1` (force
  CPU simulation fallback).

```bash
sh scripts/run_vk_tests.sh
KUDA_SANITIZE=1 sh scripts/run_vk_tests.sh
# Standalone tree without sibling ../vulkan/include:
KUDA_VK_INCLUDE=/path/to/vulkan/include sh scripts/run_vk_tests.sh
```
