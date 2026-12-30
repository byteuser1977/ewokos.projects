# kudacc — in-house nvcc-compatible device compiler for KUDA

`kudacc` compiles the KUDA CUDA subset (the `extern "C"` C-style kernels in
`projects/kuda/libs/kuda/ops/*.cu`) to per-platform device binaries **without
any NVIDIA toolchain**. One CUDA source produces an NVIDIA `sm_87` cubin
(Orin Nano / GA10B), a Qualcomm Adreno 690 `ops.q8b` image (8gen3) **and** an
RV64+RVV `.rvk` PIC image (SpacemiT K3 A100 cores, or generic RVV 1.0),
unified by the KUDA `kfatbin` container that `libkuda` selects from at load
time by backend arch.

It replaces the OrbStack `nvcc` flow and the hand-written `kernel_spec[]` tables
in `hardwares/qcom/8gen3/system/libs/kuda/tools/generate.c` with a real frontend
+ metadata-driven backends.  For NVIDIA Blackwell GB10 (`dgx.spark`) the same
in-tree frontend + `nvcompiler` pipeline targets `sm_121a` natively through
`kudacc-nv --arch sm_121a` with no host CUDA toolchain: Blackwell cubin
metadata (`.nv.compat`, sm_121a `.note.nv.tkinfo`/e_flags), `LDC`/`LDCU`
constant loads, uniform-GPR shared-window addressing (`S2UR`/`UMOV`/`ULEA` +
`LEA`), split `BRA` offsets, `WARPSYNC`/`BAR` control sequencing, and the
`m16n8k64.u4/s4` IMMA lowering to two `m16n8k32.u8/s8` operations are all
emitted by the in-tree backend.

## Pipeline

```
.cu ── host cc -E -nostdinc (include/ stub headers)
    ── kfe        CUDA C parser (fork of opencl clc) → AST
    ── codegen    GLSL ES 3.10 compute per kernel + kmeta sidecar   (GPU path)
    ── kudacc-nv  pglcompiler FE + nvcompiler   → sm_87/sm_121a SASS → cubin
    ── kudacc-qc  pglcompiler FE + adrenocompiler → ir3/a6xx → Adreno image
    ── kudacc-v3d pglcompiler FE + v3dcompiler  → QPU → v3d image
    ── kudacc-vk  GLSL 450 rewrite + glslc      → Vulkan 1.1 SPIR-V → kvk image
    ── codegen    freestanding RV64/RVV C99 per kernel + rvmeta sidecar (RV path)
    ── kudacc-rv  RISC-V cross cc + ld.lld → zero-relocation PIC → .rvk image
    ── kudacc --target dgx.spark  kudacc-nv --arch sm_121a → sm_121a cubin
    ── kfatbin pack {sm_87 entry, adreno entry, v3d entry, rvk entry, vk entry}
libkuda: kfatbin probe/select by backend arch → existing module_load_image paths
```

The GPU backends are **separate executables** spawned by the driver (mirrors
nvcc's `cicc`/`ptxas` phase design): `nvcompiler` and `adrenocompiler` both
implement the `pglc_*` contract symbols and cannot link into one binary.

The GPU intermediate is GLSL ES 3.10 + a binary metadata sidecar (`src/kmeta.h`):
the backends never re-parse CUDA. They compile the embedded GLSL through the
shared `pglcompiler` frontend, reflect scalar uniforms (`p<ordinal>`) to dword
offsets, remap SSBO bindings, and pack the per-target artifact.

The RV path does not go through GLSL: `src/codegen/rv_*.c` lowers the same AST
straight to freestanding RV64/RVV C99 (SPMD lowering, shared-memory tiling,
reductions, quantized-dot passes, and a SpacemiT IME2 target hook), and
`kudacc-rv` compiles that TU with a RISC-V cross-compiler, links it with
`ld.lld` into a zero-relocation PIC image (`.text` + `.rodata` at VA 0), then
parses the ELF symbol table in-process to fill each kernel's entry offset
(`rvk_image` v5 ABI; `hw_caps` lets the image probe IME2 at load time and
fall back to plain RVV on older BSPs).

## Build & test

Host clang/gcc only (no OrbStack/VM). Not part of the EwokOS target image.

```sh
make            # bin/kudacc + bin/kudacc-{nv,qc,v3d,rv,amdgpu,vk}
make test       # host suites: test_kfe / test_scope / test_codegen / test_pack / test_contract / test_rv_contract
make check-ops  # compile scripts/ops_all.cu for all four targets + validate artifacts
make check-passes  # RV optimization pass-hit / soundness CI assertions
make check-rv   # RV end-to-end: ops + 57 custom CUDA kernels under QEMU (VLEN 1024 & 256)
make check-vk   # Vulkan 1.1 SPIR-V end-to-end: compile ops_all.cu with glslc + validate KVK1/kfatbin
```

`make check-ops` runs the whole device-compilation pipeline on the real ops TU
(58 kernels) and validates each artifact against its loader contract:

- `bin/verify_kmeta` decides the kmeta **semantic contract** (rules C01–C15,
  `src/kmeta_contract.c`) on the sidecar; the same checker gates the producer
  (`kudacc_glsl_sidecar`) and all three GPU backends fail-closed. See wiki
  §31.10 for the rule enumeration and the preservation argument.
- `bin/verify_rvmeta` decides the RV **semantic contract** (rules R01–R12,
  `src/rvmeta_contract.c`) on the rvmeta sidecar and its embedded C TU; the
  same checker gates `kudacc_rv_sidecar` and `kudacc-rv` fail-closed.
- `bin/verify_multi` parses the cubin with the **real** `projects/kuda`
  `cubin_parse` and checks every kernel's text/reg/exit/param-window fit.
- `bin/verify_q8b` validates the Adreno image against the exact structural contract
  of the qcom8gen3 module loader (`kuda/src/image.c q8b_module_parse`).
- `bin/verify_v3d` mirrors the raspi5 loader's structural validation and
  cross-checks the V3D subset policy against the sidecar.
- `bin/verify_vk` validates a `KVK1` image (or `kfatbin` carrying a
  `KFATBIN_KIND_VK` entry) through the freestanding `libkuda` parser
  (`projects/kuda/libs/kuda/src/vk_kuda_image.{h,c}`), checking parameter and
  push-constant layouts (<= 128 B Vulkan 1.1 minimum), unique kernel names, and
  every embedded SPIR-V header magic; `make check-vk` also enforces the
  fail-closed `ops_all.vk.kernels` coverage ledger and `--target vulkan --caps`
  contract (`tests/test_vk_coverage.sh`).

Numerical on-device parity is hardware-gated (no Adreno model in QEMU; the
q8b board has no host ssh route, the GA10B path runs via `projects/llm` on
Orin Nano). `check-ops` proves the compilation pipeline + loader contracts.

The RV side is **not** hardware-gated for numerics: `make check-rv` compiles
the real ops TU plus 57 custom CUDA kernels (`tests/test_rv_custom.cu`) and
runs `bin/verify_rv` under `qemu-riscv64` at both VLEN=1024 (A100 profile)
and VLEN=256 (X100 profile), including a `--strict-fp32` build and a generic
`riscv64` build; `tests/check_rv_passes.py` asserts the optimization passes
actually fire. On the K3 board, `k3_rvk_check`
(`hardwares/spacemit/k3/system/libs/kuda/test/k3_rvk_check.c`) re-verifies the
same images on the 8× A100 cores with per-operator error checks and
microbenchmarks (`K3_RVK_CHECK_ALL_PASSED`), and `projects/llm` loads
`.rvk`/`.kfatbin` modules for GGUF inference — see the
[K3 Quickstart](../../hardwares/spacemit/k3/docs/QUICKSTART.md).

### Where things land — host tool, not the device rootfs

`kudacc` is built and run **on the host** (macOS/Linux). It is a host tool
like the other `Makefile.host` flows, deliberately kept **out of**
`projects/Makefile`'s `DIRS`: it never enters the ARCH/HW target menu, the
cross-compiled build-all, or the device rootfs / SDK staging tree
(`system/build_<ARCH>/<HW>/`). **There is no `kudacc` command to look for in
the rootfs.**

- **The commands build into `projects/kudacc/bin/`**: `kudacc` (driver),
  `kudacc-nv`, `kudacc-qc`, `kudacc-rv`, plus the `test_*` / `verify_*` /
  `ops_coverage` helpers. That whole `bin/` directory is **gitignored** —
  local build output, not committed. The driver locates its backends *next
  to itself* (`exe_dir(argv[0])`), so `kudacc`, `kudacc-nv`, `kudacc-qc`,
  `kudacc-rv` must stay together in `bin/`.
- **Build and invoke from the host:**

  ```sh
  make -C projects kudacc        # or: make -C projects/kudacc
  projects/kudacc/bin/kudacc --target all -o ops.kfatbin ops.cu
  ```

- **The compiled GPU images are data, not rootfs executables.** They go to
  the `-o` path (default: `<input-base>.kfatbin` in the current directory).
  `-keep` also leaves the `.i/.kmeta/.glsl/.cubin/.q8b` intermediates in the
  current directory; without it they live in a private `/tmp/kudacc.XXXXXX`
  that is removed on exit. `make check-ops` writes its artifacts to
  `projects/kudacc/bin/ops-check/`; `build_kfatbin.sh` regenerates the
  shipping `projects/kuda/cubin/ops.kfatbin`.
- **On the device**, `libkuda`'s `kfatbin_select` picks the entry matching
  the active backend arch from that image and feeds the existing
  `module_load_image` path. The image is consumed as data at load time.

## Usage

```sh
# default: both targets → ops.kfatbin
bin/kudacc -o ops.kfatbin projects/kuda/scripts/ops_all.cu

# single target
bin/kudacc --target orin.nano  -cubin -o ops.cubin ops.cu   # sm_87 cubin
KUDACC_TENSOR=1 KUDACC_DIV_SHFL=1 bin/kudacc --target dgx.spark \
    -cubin -O3 --use_fast_math --expect projects/kuda/scripts/ops_all.dgx.tensor.kernels \
    -o ops.dgx.cubin projects/kuda/scripts/ops_all.cu         # native sm_121a cubin
bin/kudacc --target qcom8gen3        -o ops.q8b   ops.cu   # Adreno image
bin/kudacc --target spacemit.k3      -o ops_rv.kfatbin ops.cu  # K3 A100 (VLEN=1024 + IME2)
bin/kudacc --target riscv64 --rvk    -o ops.rvk   ops.cu   # portable RV64+RVV PIC image

# inspect intermediates (.i/.kmeta/.glsl/.cubin/.q8b kept in CWD)
bin/kudacc --target all -keep -v -o ops.kfatbin ops.cu
```

`projects/kuda/scripts/build_kfatbin.sh` wraps the default flow to regenerate
`projects/kuda/cubin/ops.kfatbin`.

### CLI matrix vs nvcc

| Flag | Status |
| --- | --- |
| `-o`, `-I`, `-D`, `-U`, `-E` | supported |
| `-std=c++11/14/17` | supported (preprocessor language mode) |
| `-arch=sm_87`, `-gencode arch=compute_87,code=sm_87` | supported (native sm_87 backend) |
| `-arch=sm_121a`, `--target dgx.spark` | native sm_121a cubin (`kudacc-nv --arch sm_121a`, no host `nvcc`); uses the tensor kernel config + `ops_all.dgx.tensor.kernels` ledger |
| `-cubin`, `-fatbin`, `--kfatbin` (default) | supported output modes |
| `--target qcom8gen3\|orin.nano\|dgx.spark\|riscv64\|spacemit.k3\|all` | kudacc extension (default `all`; `all` adds the RV entry when `kudacc-rv` is built) |
| `--rvk`, `--rv-march=<isa>`, `--strict-fp32`, `--trace-passes` | RV-path extensions (single-arch `.rvk` output, ISA override, strict IEEE-754 FP32 libm, per-kernel pass-hit trace) |
| `-O0..3` | accepted; M1 optimization pipeline is fixed |
| `-Xcompiler`, `-Xptxas`, `-Xcicc`, `-ccbin`, `--threads` | forwarded / warn-and-ignore |
| `-lineinfo`, `-G`, `-w`, `--expt-relaxed-constexpr`, … | warn-and-ignore (benign) |
| unknown `-…` | warn-and-ignore |
| `-c`, `-dc`, `-rdc=true`, `-shared`, `-lib`, `-ptx` | **declined** (host phase / no PTX stage in M1) |
| `-use_fast_math` | accepted for `--target dgx.spark` (native math pipeline is fixed) |
| `--fmad=false`, `-ftz=true`, `-prec-div=false` | **declined** (semantics-changing) |
| other `-arch`/`-gencode` | **declined** (supported targets: sm_87, sm_121a) |

`-fatbin` keeps the NVIDIA-fatbin meaning for sm_87-only builds; `--kfatbin`
is the explicit multi-arch container mode (also the default).

## gridDim / blockDim

Codegen emits `gridDim` as `u_gdimx/y/z` uniforms and `blockDim` as
`gl_WorkGroupSize`. Both backends rewrite the `u_gdim` loads to
`load_num_workgroups`, which each backend reads from the dispatch grid the
launcher already fills:

- **nv**: the QMD grid fields (`c[0][0x0c]`).
- **qc**: the ir3 `IR3_DP_CS(num_work_groups_x)` driver param, filled per
  dispatch by the g2dd daemon (`adreno_3d.c`).

`blockDim` (`gl_WorkGroupSize`) is constant-folded from the baked `local_size`,
so it needs no runtime wiring. This uses the *existing* grid fields on both
targets — no Adreno record-format bump or launch-path change is required, and
`generate.c` v1 images keep loading unchanged.

## Milestones

- **M1 (this pass)** — device compilation of the entire in-tree ops subset
  end-to-end on both platforms (33 kernels, 0 TU failures). `extern "C"`
  C-style CUDA: no templates/WMMA/double/dynamic parallelism (declined with
  file:line diagnostics; `ops/gpu/*` tiled/wmma kernels skipped with a warning).
- **M2** — host compilation + `<<<grid,block,smem,stream>>>` lowering to
  `kuLaunchKernel`, generated registration ctor embedding the kfatbin,
  cudart-style stubs mapping onto the driver API.
- **M3** — templates/limited overloads, fp16 arithmetic, `-ptx` emission,
  WMMA/HMMA, additional archs (v3d via the same GLSL stage), multi-arch
  `-gencode` kfatbin entries.

"100% nvcc" is a staged target, not M1: the CLI and phase model are nvcc-shaped
from day one so coverage can grow without rework.

## Source layout

```
src/driver.c          nvcc-compatible CLI + phase orchestration
src/kfe/              CUDA frontend (fork of opencl clc): lex/parse/types/builtins
src/codegen/glsl.c    GLSL ES 3.10 emission + kmeta sidecar (GPU path)
src/codegen/rv_*.c    RV64/RVV C99 emission + analysis + SPMD/shared-mem/
                      reduction/quant-dot passes (RV path)
src/codegen/targets/spacemit_ime2.c   SpacemiT IME2 target lowering
src/kmeta.h           shared kernel-metadata sidecar format
src/kmeta_contract.c  kmeta semantic contract: rule table C01–C15 + checker
src/rvmeta_contract.c rvmeta semantic contract: rule table R01–R12 + checker
src/kfatbin_pack.c    kudacc-side kfatbin packer
backends/nv/main.c    kmeta → sm_87 multi-kernel cubin
backends/qc/main.c    kmeta → Adreno 690 image
backends/vk/main.c    kmeta → Vulkan 1.1 SPIR-V KVK1 image (+ --caps/--report)
backends/rv/main.c    rvmeta → RV64+RVV zero-relocation PIC .rvk image
include/              freestanding stub headers (stdint/math/float/…)
include/rv/           RV runtime + SpacemiT IME2 intrinsics headers
tests/                host suites + artifact verifiers (verify_multi/verify_q8b/
                      verify_v3d/verify_kmeta/verify_rvmeta/verify_rv) +
                      test_contract / test_rv_contract mutation suites +
                      check_rv_passes.py + test_rv_custom.cu
```
