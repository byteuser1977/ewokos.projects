# clitools: Linux-compatible command-line utilities for EwokOS.
#
# Layout:
#   tool.mk      shared build rules for one tool (installs into rootfs bin/sbin)
#   tools/       one subdirectory per utility (tools/<name>/Makefile)
#
# Build everything:
#   make -C projects/clitools ARCH=aarch64 HW=virt
# Or from the EwokOS tree after a system build:
#   make -C projects clitools ARCH=aarch64 HW=virt
DIRS = tools

.DEFAULT_GOAL := all

all: $(DIRS)

$(DIRS):
	@$(MAKE) -C $@

.PHONY: all clean test $(DIRS)

clean:
	@for dir in $(DIRS); do \
		$(MAKE) -C $$dir clean; \
	done

# Host-side comprehensive test suite (builds tools natively; EwokOS-only
# sysinfo/VFS tools use tests/shims). Requires Python 3 and a host C compiler.
test:
	python3 tests/run_tests.py
