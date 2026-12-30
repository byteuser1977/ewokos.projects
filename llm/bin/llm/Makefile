PROJS_ROOT_DIR=../../..
include $(PROJS_ROOT_DIR)/make.inc

BUILD_DIR = $(EWOKOS_SYS_DIR)/build_$(ARCH)/$(HW)

CFLAGS += -I $(BUILD_DIR)/include -I$(PROJS_ROOT_DIR)/llm/include -I$(PROJS_ROOT_DIR)/kuda/libs/kuda/ops
LDFLAGS += -L $(BUILD_DIR)/lib

TASK = llm
TASK_OBJS = $(ARCH)/$(TASK).o $(ARCH)/llm_server.o
TASK_DIR = $(BUILD_DIR)/rootfs/bin
KUDA_LIB = $(BUILD_DIR)/lib/libkuda.a
LLM_LIB = $(BUILD_DIR)/lib/libllm.a
TOK_LIB = $(BUILD_DIR)/lib/libllmtok.a
GGUF_LIB = $(BUILD_DIR)/lib/libllmgguf.a

ifeq ($(HW),orin.nano)
GPU_LIBS = -lkudabsp -lga10br -lbsp
KUDA_BSP_LIB = $(BUILD_DIR)/lib/libkudabsp.a
endif
ifeq ($(HW),8gen3)
GPU_LIBS = -lkudabsp -lg2dclient -u kuda_backend_bsp -u kuda_sim_module_ops
KUDA_BSP_LIB = $(BUILD_DIR)/lib/libkudabsp.a
endif
ifeq ($(HW),k3)
GPU_LIBS = -lkudabsp -lk3ai
KUDA_BSP_LIB = $(BUILD_DIR)/lib/libkudabsp.a
endif
ifeq ($(HW),raspi5)
GPU_LIBS = -lkudabsp -lg2dclient
KUDA_BSP_LIB = $(BUILD_DIR)/lib/libkudabsp.a
endif
ifeq ($(HW),m4)
GPU_LIBS = -lkudabsp -lg2dclient
KUDA_BSP_LIB = $(BUILD_DIR)/lib/libkudabsp.a
endif

ifneq ($(BOARD_LLM_GPU_LIBS),)
GPU_LIBS = $(BOARD_LLM_GPU_LIBS)
KUDA_BSP_LIB = $(BUILD_DIR)/lib/libkudabsp.a
endif
ifeq ($(HW),strix.halo)
GPU_LIBS = -lkudabsp -lbsp
KUDA_BSP_LIB = $(BUILD_DIR)/lib/libkudabsp.a
endif
ifeq ($(HW),dgx.spark)
GPU_LIBS = -lkudabsp -lbsp
KUDA_BSP_LIB = $(BUILD_DIR)/lib/libkudabsp.a
endif

all: $(TASK)

# Always rebuild llm's own libs first: qwen/llama stage differently-named
# archives into the same shared tree, but libllm depends on libllmtok and
# libllmgguf being current.
.PHONY: llm_libs
llm_libs:
	$(MAKE) -C $(PROJS_ROOT_DIR)/llm/libs HW=$(HW) ARCH=$(ARCH)

ifeq ($(HW),8gen3)
.PHONY: $(KUDA_LIB)
$(KUDA_LIB):
	$(MAKE) -C $(EWOKOS_ROOT_DIR)/hardwares/qcom/8gen3/system/libs/kuda HW=$(HW) ARCH=$(ARCH)
endif
ifeq ($(HW),orin.nano)
.PHONY: $(KUDA_LIB) $(KUDA_BSP_LIB)
$(KUDA_LIB) $(KUDA_BSP_LIB):
	$(MAKE) -C $(EWOKOS_ROOT_DIR)/hardwares/nvidia/orin.nano/system/libs/kuda HW=$(HW) ARCH=$(ARCH)
endif
ifeq ($(HW),k3)
K3_KUDA_DIR ?= $(EWOKOS_ROOT_DIR)/hardwares/spacemit/k3/system/libs/kuda
.PHONY: $(KUDA_LIB) $(KUDA_BSP_LIB)
$(KUDA_LIB) $(KUDA_BSP_LIB):
	$(MAKE) -C $(K3_KUDA_DIR) ewokos=$(EWOKOS_ROOT_DIR) HW=$(HW) ARCH=$(ARCH)
endif
ifeq ($(HW),raspi5)
.PHONY: $(KUDA_LIB) $(KUDA_BSP_LIB)
$(KUDA_LIB) $(KUDA_BSP_LIB):
	$(MAKE) -C $(EWOKOS_ROOT_DIR)/hardwares/raspi5/system/libs/kuda HW=$(HW) ARCH=$(ARCH)
endif
ifeq ($(HW),m4)
.PHONY: $(KUDA_LIB) $(KUDA_BSP_LIB)
$(KUDA_LIB) $(KUDA_BSP_LIB):
	$(MAKE) -C $(EWOKOS_ROOT_DIR)/hardwares/apple/m4/system/libs/kuda HW=$(HW) ARCH=$(ARCH)
endif

ifneq ($(BOARD_KUDA_LIB_DIR),)
.PHONY: $(KUDA_LIB) $(KUDA_BSP_LIB)
$(KUDA_LIB) $(KUDA_BSP_LIB):
	$(MAKE) -C $(BOARD_KUDA_LIB_DIR) HW=$(HW) ARCH=$(ARCH)
endif
ifeq ($(HW),strix.halo)
.PHONY: $(KUDA_LIB) $(KUDA_BSP_LIB)
$(KUDA_LIB) $(KUDA_BSP_LIB):
	$(MAKE) -C $(EWOKOS_ROOT_DIR)/hardwares/amd/strix.halo/system/libs/kuda HW=$(HW) ARCH=$(ARCH)
endif
ifeq ($(HW),dgx.spark)
.PHONY: $(KUDA_LIB) $(KUDA_BSP_LIB)
$(KUDA_LIB) $(KUDA_BSP_LIB):
	$(MAKE) -C $(EWOKOS_ROOT_DIR)/hardwares/nvidia/dgx.spark/system/libs/kuda HW=$(HW) ARCH=$(ARCH)
endif

$(TASK): $(TASK_OBJS) $(KUDA_LIB) $(KUDA_BSP_LIB) llm_libs $(SDK_DIR)/lib/libewoksys.a
	mkdir -p $(TASK_DIR)
	$(LD) -z norelro -Ttext=100 $(TASK_OBJS) -u kuda_backend_bsp -u kuda_sim_module_ops --start-group $(GPU_LIBS) $(KUDA_LIB) $(LLM_LIB) $(TOK_LIB) $(GGUF_LIB) --end-group -o $(TASK_DIR)/$(TASK) $(LDFLAGS) -lsocket -ltinyjson -lopenlibm $(EWOK_LIBC)

$(ARCH)/$(TASK).o: $(TASK).c
	@mkdir -p $(ARCH)
	$(CC) $(CFLAGS) -c $< -o $@

$(ARCH)/llm_server.o: ../llm_server/llm_server.c
	@mkdir -p $(ARCH)
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -rf $(ALL_ARCH_DIRS)
	rm -f *.o

.PHONY: all clean