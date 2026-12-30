# Shared build rules for clitools utilities.
#
# Usage in tools/<name>/Makefile:
#   TASK = tail
#   include ../../tool.mk
#
# Optional variables (set before the include):
#   TASK         output binary name (default: directory basename)
#   TOOL_SRCS    C source files (default: $(TASK).c)
#   TOOL_OBJS    object list (default: $(ARCH)/<basename>.o for each TOOL_SRCS)
#   TOOL_SUBDIR  install directory under rootfs (default: bin; use sbin for daemons)
#   EXTRA_LIBS   extra archives/libraries placed before EWOK_LIBC
#   EXTRA_CFLAGS extra flags appended to CFLAGS
#   EXTRA_DEPS   extra prerequisites (e.g. staged SDK archives)
#
# Output: $(SDK_DIR)/rootfs/$(TOOL_SUBDIR)/$(TASK)
# Linking uses only the system SDK staged into $(SDK_DIR) by the system build:
#   make -C porting.qemu/system ARCH=aarch64 x -j8
#   make -C projects/clitools ARCH=aarch64 HW=virt

CLITOOLS_DIR := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
PROJS_ROOT_DIR := $(abspath $(CLITOOLS_DIR)/..)
include $(PROJS_ROOT_DIR)/make.inc
# make.rule clears .DEFAULT_GOAL (dep-file hijack guard); restore ours.
.DEFAULT_GOAL := all

TASK ?= $(notdir $(CURDIR))
TOOL_SRCS ?= $(TASK).c
TOOL_OBJS ?= $(patsubst %.c,$(ARCH)/%.o,$(TOOL_SRCS))
TOOL_SUBDIR ?= bin
DEST_DIR = $(SDK_DIR)/rootfs/$(TOOL_SUBDIR)

CFLAGS += -I $(CLITOOLS_DIR)/include $(EXTRA_CFLAGS)

all: $(TASK)

$(TASK): $(TOOL_OBJS) $(SDK_DIR)/lib/libewoksys.a $(EXTRA_DEPS)
	mkdir -p $(DEST_DIR)
	$(LD) -Ttext=100 $(TOOL_OBJS) -o $(DEST_DIR)/$(TASK) $(LDFLAGS) \
		$(EXTRA_LIBS) $(EWOK_LIBC)

clean:
	rm -f $(TOOL_OBJS)
	rm -f $(DEST_DIR)/$(TASK)

.PHONY: all clean
