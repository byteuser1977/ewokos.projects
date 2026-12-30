# kudacc - host-built nvcc-compatible device compiler (not part of the
# EwokOS target image; host clang/gcc only, like the other Makefile.host
# flows).  `make` builds bin/kudacc + bin/kudacc-nv + bin/kudacc-qc +
# bin/kudacc-v3d; `make test` runs the host suites.  The driver spawns the
# backends from its own directory.

CC       ?= cc
CFLAGS   ?= -std=c99 -O2 -Wall
KUDA_SRC  = ../kuda/libs/kuda/src
CPPFLAGS  = -D_GNU_SOURCE -Isrc -Isrc/kfe -I$(KUDA_SRC)

# nv backend: shared pglcompiler frontend + GA10B nvcompiler, built with the
# nvcompiler host-oracle recipe (same archives its tests/host flow uses).
HOST_CC  ?= clang
HOST_CXX ?= clang++
ROOT      = $(abspath ../..)
NVCOMP    = $(ROOT)/hardwares/nvidia/orin.nano/system/libs/nvcompiler
FE        = $(ROOT)/projects/opengl/libs/gles/pglcompiler
NVOUT     = $(CURDIR)/bin/nv-host
NVINC     = -I$(FE)/include -I$(FE)/mesa/include -I$(FE)/mesa/src \
 -I$(FE)/mesa/src/compiler -I$(FE)/mesa/src/compiler/glsl \
 -I$(FE)/mesa/src/compiler/nir -I$(FE)/mesa/src/mesa \
 -I$(FE)/mesa/src/mesa/main -I$(FE)/mesa/src/util \
 -I$(NVCOMP) -I$(NVCOMP)/port \
 -I$(ROOT)/hardwares/nvidia/orin.nano/system/libs/ga10b/include \
 -I$(NVCOMP)/tests/host/host_inc \
 -I$(ROOT)/system/gui/libs/g2dclient/include \
 -I$(ROOT)/system/basic/libc/libewoksys/ewoksys/include
NVFLAGS   = $(NVINC) -include $(NVCOMP)/tests/host/host_config.h \
 -O2 -DNDEBUG -D_GNU_SOURCE -w -MMD -MP

KFE_SRC  = src/kfe/kfe_lex.c src/kfe/kfe_parse.c src/kfe/kfe_types.c \
           src/kfe/kfe_builtins.c
GEN_SRC  = src/codegen/glsl.c \
           src/codegen/rv_analysis.c src/codegen/rv_emit_base.c \
           src/codegen/rv_pass_sm.c src/codegen/rv_pass_spmd.c \
           src/codegen/rv_pass_red.c src/codegen/rv_pass_qdot.c \
           src/codegen/rv_driver.c src/codegen/targets/spacemit_ime2.c
PACK_SRC = src/kfatbin_pack.c
# semantic-contract checker: linked into the producer (kudacc), every GPU
# backend consumer, and the contract test/verify tools (C99 + C++17 clean).
CONTRACT_SRC = src/kmeta_contract.c
# RV counterpart (R01..R12): linked into the producer (rv_driver.c is part of
# GEN_SRC), the kudacc-rv consumer, and the RV contract test/verify tools.
RVCONTRACT_SRC = src/rvmeta_contract.c

# qc backend: shared pglcompiler frontend + Adreno A690 adrenocompiler, built
# with the Adreno kuda host-oracle recipe (hardwares/qcom/8gen3/system/libs/kuda/
# tools/Makefile.host): the same archives + host_config.h/host_support.c its
# generate.c flow uses.  Emits one Adreno image (q8b_kuda_header + records + a6xx
# adreno_prog_blob_t payloads) driven by the kmeta sidecar.
QCOMP   = $(ROOT)/hardwares/qcom/8gen3/system/libs
QBE     = $(QCOMP)/adrenocompiler
QADRENO = $(QCOMP)/adreno
QKUDA   = $(QCOMP)/kuda
QCOUT   = $(CURDIR)/bin/qc-host
QCINC   = -I$(FE)/include -I$(FE)/mesa/include -I$(FE)/mesa/src \
 -I$(FE)/mesa/src/compiler -I$(FE)/mesa/src/compiler/glsl \
 -I$(FE)/mesa/src/compiler/nir -I$(FE)/mesa/src/mesa \
 -I$(FE)/mesa/src/mesa/main -I$(FE)/mesa/src/util \
 -I$(QBE) -I$(QBE)/mesa/src -I$(QBE)/mesa/src/freedreno \
 -I$(QBE)/mesa/src/freedreno/ir3 -I$(QBE)/mesa/src/freedreno/common \
 -I$(QBE)/mesa/src/freedreno/isa -I$(QBE)/mesa/src/freedreno/registers/gen \
 -I$(QBE)/mesa/src/freedreno/registers/adreno -I$(QBE)/mesa/src/compiler/isaspec \
 -I$(QADRENO)/include -I$(QKUDA)/include \
 -I$(ROOT)/system/basic/libc/libewoksys/ewoksys/include
QCFLAGS = $(QCINC) -include $(QADRENO)/shaders/host_config.h \
 -O2 -DNDEBUG -D_GNU_SOURCE -w -MMD -MP

# v3d backend: shared pglcompiler frontend + VideoCore VII v3dcompiler, built
# with the raspi5 kuda host shims (hardwares/raspi5/system/libs/kuda/tools:
# host_config.h/host_support.c/host_inc, mirroring the adreno ones).  Emits one
# v3d image (v3d_kuda_header + records + compute-only g2d_pgl_program_blob_t
# payloads) driven by the kmeta sidecar.
V3DCOMP = $(ROOT)/hardwares/raspi5/system/libs/v3dcompiler
V3DKUDA = $(ROOT)/hardwares/raspi5/system/libs/kuda
V3DOUT  = $(CURDIR)/bin/v3d-host
V3DINC  = -I$(V3DCOMP)/port -I$(V3DCOMP) \
 -I$(FE)/include -I$(FE)/mesa/include -I$(FE)/mesa/src \
 -I$(V3DCOMP)/mesa/src -I$(V3DCOMP)/mesa/src/broadcom \
 -I$(FE)/mesa/src/compiler -I$(FE)/mesa/src/compiler/glsl \
 -I$(FE)/mesa/src/compiler/nir -I$(FE)/mesa/src/mesa \
 -I$(FE)/mesa/src/mesa/main -I$(FE)/mesa/src/util \
 -I$(V3DKUDA)/include -I$(V3DKUDA)/tools/host_inc \
 -I$(ROOT)/system/gui/libs/g2dclient/include \
 -I$(ROOT)/system/basic/libc/libewoksys/ewoksys/include
V3DFLAGS = $(V3DINC) -include $(V3DKUDA)/tools/host_config.h \
 -O2 -DNDEBUG -D_GNU_SOURCE -w -MMD -MP

# m4 backend: shared pglcompiler frontend + vendored GravityLinux Apple9
# engine (hardwares/apple/m4/system/libs/agxcompiler: engine + m4_pglc glue +
# m4_blob launch synthesis, port/host_config.h host oracle).  Emits one m4k
# image (m4_kuda_header + records + main/launch AGX blobs) driven by the
# kmeta sidecar.  Reuses the raspi5 kuda host shims (host_support.c/host_inc).
M4COMP  = $(ROOT)/hardwares/apple/m4/system/libs/agxcompiler
M4KUDA  = $(ROOT)/hardwares/apple/m4/system/libs/kuda
M4OUT   = $(CURDIR)/bin/m4-host
M4INC   = -I$(M4COMP)/port -I$(M4COMP)/stub -I$(M4COMP) \
 -I$(M4COMP)/src/asahi/compiler -I$(M4COMP)/src/asahi/compiler/gen \
 -I$(M4COMP)/src/asahi/isa -I$(M4COMP)/src \
 -I$(FE)/include -I$(FE)/mesa/include -I$(FE)/mesa/src \
 -I$(FE)/mesa/src/compiler -I$(FE)/mesa/src/compiler/glsl \
 -I$(FE)/mesa/src/compiler/nir -I$(FE)/mesa/src/mesa \
 -I$(FE)/mesa/src/mesa/main -I$(FE)/mesa/src/util \
 -I$(M4KUDA)/include \
 -I$(V3DKUDA)/tools/host_inc \
 -I$(ROOT)/system/gui/libs/g2dclient/include \
 -I$(ROOT)/system/basic/libc/libewoksys/ewoksys/include
M4FLAGS = $(M4INC) -include $(M4COMP)/port/host_config.h \
 -O2 -DNDEBUG -D_GNU_SOURCE -w -MMD -MP

.PHONY: all rv vk test test-coverage test-kcaps test-vk-coverage check-ops check-rv check-vk check-passes clean

all: bin/kudacc bin/kudacc-nv bin/kudacc-qc bin/kudacc-rv bin/kudacc-v3d bin/kudacc-amdgpu bin/kudacc-vk bin/kudacc-m4

bin/kudacc-amdgpu: backends/amdgpu/kudacc_amdgpu.py
	@mkdir -p bin
	cp backends/amdgpu/kudacc_amdgpu.py $@
	chmod +x bin/kudacc-amdgpu

rv: bin/kudacc bin/kudacc-rv

vk: bin/kudacc bin/kudacc-vk

bin/kudacc: src/driver.c $(KFE_SRC) $(GEN_SRC) $(PACK_SRC) src/kcaps.c $(CONTRACT_SRC) $(RVCONTRACT_SRC) \
            src/kfe/kfe.h src/codegen/glsl.h src/codegen/rv_c.h \
            src/codegen/rv_target.h src/codegen/rv_analysis.h src/codegen/rv_c_internal.h \
            src/kmeta.h src/kmeta_contract.h src/rvmeta_contract.h src/kfatbin_pack.h src/kcaps.h $(KUDA_SRC)/rvk_image.h
	mkdir -p bin
	$(CC) $(CFLAGS) $(CPPFLAGS) -o $@ src/driver.c $(KFE_SRC) $(GEN_SRC) $(PACK_SRC) src/kcaps.c $(CONTRACT_SRC) $(RVCONTRACT_SRC)

bin/kudacc-vk: backends/vk/main.c src/kmeta.h src/kcaps.h src/kcaps.c \
               src/kmeta_contract.h $(CONTRACT_SRC) $(KUDA_SRC)/vk_kuda_image.h
	mkdir -p bin
	$(CC) $(CFLAGS) $(CPPFLAGS) -o $@ backends/vk/main.c src/kcaps.c $(CONTRACT_SRC)

bin/kudacc-rv: backends/rv/main.c src/codegen/rv_c.h src/rvmeta_contract.h \
               $(RVCONTRACT_SRC) $(KUDA_SRC)/rvk_image.h
	mkdir -p bin
	$(CC) $(CFLAGS) $(CPPFLAGS) -o $@ backends/rv/main.c $(RVCONTRACT_SRC)

bin/kudacc-nv: backends/nv/main.c src/kmeta.h src/kcaps.h src/kcaps.c \
               src/kmeta_contract.h $(CONTRACT_SRC) $(NVCOMP)/nv_meta.h \
               $(NVCOMP)/nv_backend.c $(NVCOMP)/nv_sass.c \
               $(NVCOMP)/nv_hw_profile.h $(NVCOMP)/nv_cubin.c $(NVCOMP)/nv_tex.c
	mkdir -p bin
	$(MAKE) -C $(NVCOMP) -f tests/host/Makefile.host compiler OUT=$(NVOUT)
	$(HOST_CC) $(NVFLAGS) -std=gnu11 -c $(NVCOMP)/tests/host/host_support.c \
	    -o $(NVOUT)/host_support.o
	$(HOST_CXX) $(NVFLAGS) -std=gnu++17 -Isrc backends/nv/main.c src/kcaps.c $(CONTRACT_SRC) \
	    $(NVOUT)/host_support.o \
	    $(NVOUT)/libbackend.a $(NVOUT)/libfrontend.a $(NVOUT)/libbackend.a \
	    -pthread -lm -o $@

bin/kudacc-qc: backends/qc/main.c src/kmeta.h src/kcaps.h src/kcaps.c \
               src/kmeta_contract.h $(CONTRACT_SRC) $(QKUDA)/include/q8b_kuda_image.h
	mkdir -p bin
	$(MAKE) -C $(FE) -f Makefile -f $(QADRENO)/shaders/host_deps.mk \
	 HOST_SHADER_DIR=$(QADRENO)/shaders ARCH=aarch64 HW=qcom8gen3 PGL_G3D=yes \
	 PGL_G3D_COMPILER_DIR=$(QBE) OBJDIR=$(QCOUT)/frontend BUILD_DIR=$(QCOUT) \
	 LIB=$(QCOUT)/libfrontend.a EWOKOS_GLUE_C= \
	 CC=$(HOST_CC) CXX=$(HOST_CXX) AR=ar \
	 CFLAGS='$(QCFLAGS) -std=gnu11' CXXFLAGS='$(QCFLAGS) -std=gnu++17'
	$(MAKE) -C $(QBE) -f Makefile -f $(QADRENO)/shaders/host_deps.mk \
	 HOST_SHADER_DIR=$(QADRENO)/shaders ARCH=aarch64 HW=qcom8gen3 PGLC_FE_DIR=$(FE) \
	 OBJDIR=$(QCOUT)/backend LIB=$(QCOUT)/libbackend.a \
	 CC=$(HOST_CC) CXX=$(HOST_CXX) AR=ar \
	 CFLAGS='$(QCFLAGS) -std=gnu11' CXXFLAGS='$(QCFLAGS) -std=gnu++17'
	$(HOST_CC) $(QCFLAGS) -std=gnu11 -c $(QADRENO)/shaders/host_support.c \
	 -o $(QCOUT)/host_support.o
	$(HOST_CXX) $(QCFLAGS) -std=gnu++17 -Isrc backends/qc/main.c src/kcaps.c $(CONTRACT_SRC) \
	 $(QCOUT)/host_support.o \
	 $(QCOUT)/libbackend.a $(QCOUT)/libfrontend.a $(QCOUT)/libbackend.a \
	 -pthread -lm -o $@

bin/kudacc-v3d: backends/v3d/main.c src/kmeta.h src/kmeta_contract.h $(CONTRACT_SRC) \
                $(V3DKUDA)/include/v3d_kuda_image.h \
               $(V3DCOMP)/v3d_backend.c $(V3DCOMP)/v3d_pglc.cpp $(V3DCOMP)/v3d_blob.c
	mkdir -p bin
	$(MAKE) -C $(FE) -f Makefile -f $(V3DKUDA)/tools/host_deps.mk \
	 HOST_SHADER_DIR=$(V3DKUDA)/tools ARCH=aarch64 HW=raspi5 PGL_G3D=yes \
	 PGL_G3D_COMPILER_DIR=$(V3DCOMP) OBJDIR=$(V3DOUT)/frontend BUILD_DIR=$(V3DOUT) \
	 LIB=$(V3DOUT)/libfrontend.a EWOKOS_GLUE_C= \
	 CC=$(HOST_CC) CXX=$(HOST_CXX) AR=ar \
	 CFLAGS='$(V3DFLAGS) -std=gnu11' CXXFLAGS='$(V3DFLAGS) -std=gnu++17'
	$(MAKE) -C $(V3DCOMP) -f Makefile -f $(V3DKUDA)/tools/host_deps.mk \
	 HOST_SHADER_DIR=$(V3DKUDA)/tools ARCH=aarch64 HW=raspi5 PGLC_FE_DIR=$(FE) \
	 OBJDIR=$(V3DOUT)/backend LIB=$(V3DOUT)/libbackend.a \
	 CC=$(HOST_CC) CXX=$(HOST_CXX) AR=ar \
	 CFLAGS='$(V3DFLAGS) -std=gnu11' CXXFLAGS='$(V3DFLAGS) -std=gnu++17'
	$(HOST_CC) $(V3DFLAGS) -std=gnu11 -c $(V3DKUDA)/tools/host_support.c \
	 -o $(V3DOUT)/host_support.o
	$(HOST_CXX) $(V3DFLAGS) -std=gnu++17 -Isrc backends/v3d/main.c $(CONTRACT_SRC) \
	 $(V3DOUT)/host_support.o \
	 $(V3DOUT)/libbackend.a $(V3DOUT)/libfrontend.a $(V3DOUT)/libbackend.a \
	 -pthread -lm -o $@

bin/kudacc-m4: backends/m4/main.c src/kmeta.h src/kmeta_contract.h $(CONTRACT_SRC) \
               $(M4KUDA)/include/m4_kuda_image.h \
               $(M4COMP)/m4_pglc.c $(M4COMP)/m4_blob.c
	mkdir -p bin
	$(MAKE) -C $(FE) -f Makefile -f $(M4COMP)/port/host_deps.mk \
	 HOST_SHADER_DIR=$(M4COMP)/port ARCH=aarch64 HW=raspi5 PGL_G3D=yes \
	 PGL_G3D_COMPILER_DIR=$(M4COMP) OBJDIR=$(M4OUT)/frontend BUILD_DIR=$(M4OUT) \
	 LIB=$(M4OUT)/libfrontend.a EWOKOS_GLUE_C= \
	 CC=$(HOST_CC) CXX=$(HOST_CXX) AR=ar \
	 CFLAGS='$(M4FLAGS) -std=gnu11' CXXFLAGS='$(M4FLAGS) -std=gnu++17'
	$(MAKE) -C $(M4COMP) -f Makefile -f port/host_deps.mk \
	 HOST_SHADER_DIR=$(M4COMP)/port ARCH=aarch64 HW=raspi5 PGLC_FE_DIR=$(FE) \
	 OBJDIR=$(M4OUT)/backend LIB=$(M4OUT)/libbackend.a \
	 CC=$(HOST_CC) CXX=$(HOST_CXX) AR=ar \
	 CFLAGS='$(M4FLAGS) -std=gnu11'
	$(HOST_CC) $(M4FLAGS) -std=gnu11 -c $(V3DKUDA)/tools/host_support.c \
	 -o $(M4OUT)/host_support.o
	$(HOST_CXX) $(M4FLAGS) -std=gnu++17 -Isrc backends/m4/main.c $(CONTRACT_SRC) \
	 $(M4OUT)/host_support.o \
	 $(M4OUT)/libbackend.a $(M4OUT)/libfrontend.a $(M4OUT)/libbackend.a \
	 -pthread -lm -o $@

bin/test_kfe: tests/test_kfe.c $(KFE_SRC)
	mkdir -p bin
	$(CC) $(CFLAGS) $(CPPFLAGS) -o $@ tests/test_kfe.c $(KFE_SRC)

bin/test_scope: tests/test_scope.c $(KFE_SRC)
	mkdir -p bin
	$(CC) $(CFLAGS) $(CPPFLAGS) -o $@ tests/test_scope.c $(KFE_SRC)

bin/test_codegen: tests/test_codegen.c $(KFE_SRC) $(GEN_SRC) $(CONTRACT_SRC) $(RVCONTRACT_SRC)
	mkdir -p bin
	$(CC) $(CFLAGS) $(CPPFLAGS) -o $@ tests/test_codegen.c $(KFE_SRC) $(GEN_SRC) $(CONTRACT_SRC) $(RVCONTRACT_SRC)

bin/test_pack: tests/test_pack.c $(PACK_SRC) $(KUDA_SRC)/kfatbin.c $(KUDA_SRC)/fatbin.c \
               $(KUDA_SRC)/vk_kuda_image.c $(KUDA_SRC)/vk_kuda_image.h
	mkdir -p bin
	$(CC) $(CFLAGS) $(CPPFLAGS) -o $@ tests/test_pack.c $(PACK_SRC) \
	    $(KUDA_SRC)/kfatbin.c $(KUDA_SRC)/fatbin.c $(KUDA_SRC)/vk_kuda_image.c

# semantic-contract suite: every rule C01..C15 passes on real codegen output
# and is proven live by a targeted counterexample (mutation testing).
bin/test_contract: tests/test_contract.c $(KFE_SRC) $(GEN_SRC) $(CONTRACT_SRC) $(RVCONTRACT_SRC) \
                   src/kmeta_contract.h
	mkdir -p bin
	$(CC) $(CFLAGS) $(CPPFLAGS) -o $@ tests/test_contract.c $(KFE_SRC) $(GEN_SRC) $(CONTRACT_SRC) $(RVCONTRACT_SRC)

# RV semantic-contract suite: every rule R01..R12 passes on real rv_c output
# and is proven live by a targeted counterexample (mutation testing).
bin/test_rv_contract: tests/test_rv_contract.c $(KFE_SRC) $(GEN_SRC) $(CONTRACT_SRC) \
                      $(RVCONTRACT_SRC) src/rvmeta_contract.h
	mkdir -p bin
	$(CC) $(CFLAGS) $(CPPFLAGS) -o $@ tests/test_rv_contract.c $(KFE_SRC) $(GEN_SRC) $(CONTRACT_SRC) $(RVCONTRACT_SRC)

# standalone contract checker for a .kmeta artifact (used by check-ops)
bin/verify_kmeta: tests/verify_kmeta.c $(CONTRACT_SRC) src/kmeta_contract.h
	mkdir -p bin
	$(CC) $(CFLAGS) $(CPPFLAGS) -o $@ tests/verify_kmeta.c $(CONTRACT_SRC)

# standalone contract checker for an .rvmeta artifact (used by check-ops)
bin/verify_rvmeta: tests/verify_rvmeta.c $(RVCONTRACT_SRC) src/rvmeta_contract.h
	mkdir -p bin
	$(CC) $(CFLAGS) $(CPPFLAGS) -o $@ tests/verify_rvmeta.c $(RVCONTRACT_SRC)

bin/ops_coverage: tests/ops_coverage.c $(KFE_SRC) $(GEN_SRC) $(CONTRACT_SRC) $(RVCONTRACT_SRC)
	mkdir -p bin
	$(CC) $(CFLAGS) $(CPPFLAGS) -o $@ tests/ops_coverage.c $(KFE_SRC) $(GEN_SRC) $(CONTRACT_SRC) $(RVCONTRACT_SRC)

# Host artifact verifiers: parse a kudacc cubin with the real kuda cubin_parse
# (verify_multi) / validate an Adreno image against the qcom8gen3 loader contract
# (verify_q8b).  Both cross-check kernel names against the kmeta sidecar.
bin/verify_multi: tests/verify_multi.c $(KUDA_SRC)/cubin.c src/kmeta.h src/kcaps.c
	mkdir -p bin
	$(CC) $(CFLAGS) $(CPPFLAGS) -o $@ tests/verify_multi.c $(KUDA_SRC)/cubin.c src/kcaps.c

bin/verify_q8b: tests/verify_q8b.c src/kmeta.h \
		$(QKUDA)/include/q8b_kuda_image.h $(QADRENO)/include/adreno/adreno_prog.h
	mkdir -p bin
	$(CC) $(CFLAGS) -Isrc -I$(QKUDA)/include -I$(QADRENO)/include \
	 -o $@ tests/verify_q8b.c

bin/verify_v3d: tests/verify_v3d.c src/kmeta.h $(V3DKUDA)/include/v3d_kuda_image.h
	mkdir -p bin
	$(CC) $(CFLAGS) -Isrc -I$(V3DKUDA)/include -I$(V3DKUDA)/tools/host_inc \
	 -I$(ROOT)/system/gui/libs/g2dclient/include \
	 -I$(ROOT)/system/basic/libc/libewoksys/ewoksys/include \
	 -o $@ tests/verify_v3d.c

bin/verify_vk: tests/verify_vk.c src/kmeta.h $(KUDA_SRC)/vk_kuda_image.h \
               $(KUDA_SRC)/vk_kuda_image.c $(KUDA_SRC)/kfatbin.c $(KUDA_SRC)/kfatbin.h
	mkdir -p bin
	$(CC) $(CFLAGS) $(CPPFLAGS) -o $@ tests/verify_vk.c $(KUDA_SRC)/kfatbin.c \
	    $(KUDA_SRC)/vk_kuda_image.c

VK_OPS_ALL    = ../kuda/scripts/ops_all.cu
VK_OPS_EXPECT = ../kuda/scripts/ops_all.vk.kernels
test-vk-coverage: vk
	./tests/test_vk_coverage.sh

check-vk: vk bin/verify_vk bin/verify_kmeta test-vk-coverage
	mkdir -p bin/vk-check
	cd bin/vk-check && $(CURDIR)/bin/kudacc --target vulkan -keep \
	    --expect $(CURDIR)/$(VK_OPS_EXPECT) -o ops_vk.kfatbin $(CURDIR)/$(VK_OPS_ALL)
	./bin/verify_kmeta bin/vk-check/ops_all.vk.kmeta
	./bin/verify_vk bin/vk-check/ops_all.kvk bin/vk-check/ops_all.vk.kmeta
	./bin/verify_vk bin/vk-check/ops_vk.kfatbin bin/vk-check/ops_all.vk.kmeta
	./tests/test_vk_macro.sh bin/vk-check
	./tests/test_vk_backend.sh

RV_CC    ?= riscv64-unknown-linux-gnu-gcc
RV_MARCH ?= rv64gcv_zfh_zvfh_zba_zbb_zbs_zicbop_zicond
QEMU_RV      ?= qemu-riscv64
QEMU_CPU     ?= rva23s64,vlen=1024,zfh=true,zvfh=true
QEMU_CPU_256 ?= rva23s64,vlen=256,zfh=true,zvfh=true

bin/verify_rv: tests/verify_rv.c $(KUDA_SRC)/kfatbin.c $(KUDA_SRC)/kfatbin.h $(KUDA_SRC)/rvk_image.h
	mkdir -p bin
	$(RV_CC) -std=c99 -O2 -Wall -D_GNU_SOURCE -static -march=$(RV_MARCH) -mabi=lp64d \
	 -I$(KUDA_SRC) -o $@ tests/verify_rv.c $(KUDA_SRC)/kfatbin.c -lm

# CI Pass-Hit & ABI-Contract Assertions (prevents silent fallback regressions)
check-passes: rv
	python3 tests/check_rv_passes.py

# End-to-end RISC-V compilation + QEMU VLEN=1024 (A100) & VLEN=256 (X100) verification
check-rv: rv bin/verify_rv check-passes
	mkdir -p bin/rv-check
	./bin/kudacc --target spacemit.k3 -v -o bin/rv-check/ops_rv.kfatbin $(OPS_ALL)
	$(QEMU_RV) -cpu $(QEMU_CPU) ./bin/verify_rv bin/rv-check/ops_rv.kfatbin
	$(QEMU_RV) -cpu $(QEMU_CPU_256) ./bin/verify_rv bin/rv-check/ops_rv.kfatbin
	./bin/kudacc --target spacemit.k3 -v -o bin/rv-check/custom_rv.kfatbin tests/test_rv_custom.cu
	$(QEMU_RV) -cpu $(QEMU_CPU) ./bin/verify_rv bin/rv-check/custom_rv.kfatbin
	$(QEMU_RV) -cpu $(QEMU_CPU_256) ./bin/verify_rv bin/rv-check/custom_rv.kfatbin
	./bin/kudacc --target spacemit.k3 --strict-fp32 -v -o bin/rv-check/custom_strict_rv.kfatbin tests/test_rv_custom.cu
	$(QEMU_RV) -cpu $(QEMU_CPU) ./bin/verify_rv bin/rv-check/custom_strict_rv.kfatbin
	./bin/kudacc --target riscv64 -v -o bin/rv-check/custom_generic_rv.kfatbin tests/test_rv_custom.cu
	$(QEMU_RV) -cpu $(QEMU_CPU_256) ./bin/verify_rv bin/rv-check/custom_generic_rv.kfatbin

# End-to-end: compile the real ops TU for BOTH targets and validate each
# artifact (numerical on-device parity is hardware-gated; this proves the
# device-compilation pipeline + loader contracts for all in-subset kernels).
OPS_ALL = $(ROOT)/projects/kuda/scripts/ops_all.cu
OPS_EXPECT = $(ROOT)/projects/kuda/scripts/ops_all.kernels
# Positive and negative cases for the fail-closed coverage gate: a gate that
# only ever passes proves nothing, so the negative cases tamper with the
# ledger and require a non-zero exit with no container published.
test-coverage: all
	./tests/test_coverage.sh

# The capability declaration is the single source the frontend, codegen and
# the consistency tests consume: its ABI fields must agree with kmeta.
test-kcaps: all
	./tests/test_kcaps.sh

NVHOST = $(NVCOMP)/tests/host
bin/test_nv_null: tests/test_nv_null.c $(KUDA_SRC)/cubin.c $(KUDA_SRC)/cubin.h \
                  $(NVCOMP)/nv_meta.h $(NVHOST)/nv_emu.c $(NVHOST)/nv_emu.h $(NVHOST)/nv_ref_math.h
	mkdir -p bin
	$(CC) $(CFLAGS) $(CPPFLAGS) -I$(NVCOMP) -I$(NVHOST) -ffp-contract=off \
	 -o $@ tests/test_nv_null.c $(KUDA_SRC)/cubin.c $(NVHOST)/nv_emu.c -lm

.PHONY: test-nv-null
test-nv-null: bin/kudacc bin/kudacc-nv bin/test_nv_null
	./bin/kudacc -cubin -o bin/test_nv_null.cubin tests/test_nv_null.cu
	./bin/test_nv_null bin/test_nv_null.cubin

check-ops: all bin/verify_multi bin/verify_q8b bin/verify_v3d bin/verify_kmeta bin/verify_rvmeta test-coverage test-kcaps test-nv-null
	mkdir -p bin/ops-check
	cd bin/ops-check && $(CURDIR)/bin/kudacc --target all -keep \
	 --expect $(OPS_EXPECT) -o ops.kfatbin $(OPS_ALL)
	./bin/verify_kmeta bin/ops-check/ops_all.nv.kmeta
	./bin/verify_kmeta bin/ops-check/ops_all.qc.kmeta
	./bin/verify_kmeta bin/ops-check/ops_all.v3d.kmeta
	./bin/verify_rvmeta bin/ops-check/ops_all.rvmeta
	./bin/verify_multi bin/ops-check/ops_all.cubin bin/ops-check/ops_all.nv.kmeta \
	 bin/ops-check/ops_all.nvreport
	./bin/verify_q8b bin/ops-check/ops_all.q8b bin/ops-check/ops_all.qc.kmeta
	./bin/verify_v3d bin/ops-check/ops_all.v3d bin/ops-check/ops_all.v3d.kmeta

test: bin/test_kfe bin/test_scope bin/test_codegen bin/test_pack bin/test_contract bin/test_rv_contract
	./bin/test_kfe
	./bin/test_scope
	./bin/test_codegen
	./bin/test_pack
	./bin/test_contract
	./bin/test_rv_contract

clean:
	rm -rf bin