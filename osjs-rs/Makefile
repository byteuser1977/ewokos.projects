# OS.js Rust desktop for EwokOS.
#
# Targets:
#   make test            host unit/integration tests (cargo test --workspace)
#   make ewokos          cross-compile /bin/osjs-session for EwokOS AArch64
#   make install-rootfs  install binary, config, packages and optional session takeover
#   make check-collisions verify overlay does not collide with base rootfs
#   make clean / distclean

PROJECT_NAME := osjs-rs
PROJS_ROOT_DIR ?= ..

ifeq ($(origin PROJS_MODE),undefined)
ifneq ($(wildcard $(PROJS_ROOT_DIR)/make.inc),)
PROJS_MODE := 1
else
PROJS_MODE := 0
endif
endif

OSJS_STRICT ?= 0
CARGO ?= cargo

ifeq ($(PROJS_MODE),1)
include $(PROJS_ROOT_DIR)/make.inc
OSJS_TAKEOVER_INIT ?= 0
.DEFAULT_GOAL := all
EWOKOS_DIR := $(abspath $(EWOKOS_ROOT_DIR))
EWOKOS_SDK := $(abspath $(SDK_DIR))
ifneq ($(strip $(MACHINE_MAKE_INC)),)
HW_SYS_BUILD_DIR := $(dir $(MACHINE_MAKE_INC))build_$(ARCH)
else
HW_SYS_BUILD_DIR := $(EWOKOS_DIR)/system/build_$(ARCH)/$(HW)
endif
TARGET_DIR ?= $(HW_SYS_BUILD_DIR)
else
EWOKOS_DIR ?= ../..
EWOKOS_SDK ?= $(EWOKOS_DIR)/system/build_aarch64/virt
TARGET_DIR ?= $(EWOKOS_DIR)/system/build_aarch64/virt
OSJS_TAKEOVER_INIT ?= 1
endif

EWOK_OUT ?= build/ewokos/aarch64
BIN := $(EWOK_OUT)/osjs-session

.PHONY: all help test check-collisions ewokos install-rootfs clean distclean

help:
	@echo "$(PROJECT_NAME) targets (PROJS_MODE=$(PROJS_MODE)):"
	@echo "  make test            cargo test --workspace (host)"
	@echo "  make ewokos          build $(BIN) (needs aarch64 toolchain + nshdesk SDK)"
	@echo "  make install-rootfs  install into TARGET_DIR=$(TARGET_DIR) (OSJS_TAKEOVER_INIT=$(OSJS_TAKEOVER_INIT))"
	@echo "  make check-collisions"
	@echo "  make clean / distclean"

ifeq ($(PROJS_MODE),1)
all:
	@skip_reason=""; \
	if [ "$(ARCH)" != "aarch64" ]; then \
		skip_reason="requires ARCH=aarch64 (current ARCH=$(ARCH))"; \
	elif ! command -v $(CARGO) >/dev/null 2>&1 || ! command -v rustc >/dev/null 2>&1; then \
		skip_reason="Rust toolchain (cargo/rustc) not found on PATH"; \
	elif [ ! -d "$$(rustc --print sysroot)/lib/rustlib/aarch64-unknown-linux-musl" ]; then \
		skip_reason="Rust target aarch64-unknown-linux-musl not installed"; \
	elif [ ! -f "$(EWOKOS_SDK)/lib/libdesk.a" ] || [ ! -f "$(EWOKOS_SDK)/lib/libdui.a" ]; then \
		skip_reason="nshdesk libdesk.a/libdui.a not staged in $(EWOKOS_SDK)/lib"; \
	fi; \
	if [ -n "$$skip_reason" ]; then \
		if [ "$(OSJS_STRICT)" = "1" ]; then \
			echo "[$(PROJECT_NAME)] ERROR: $$skip_reason" >&2; exit 1; \
		fi; \
		echo "[$(PROJECT_NAME)] skipping: $$skip_reason"; \
	else \
		$(MAKE) ewokos && $(MAKE) install-rootfs; \
	fi
else
all: test
endif

test:
	$(CARGO) test --workspace

ewokos:
	EWOKOS_DIR="$(EWOKOS_DIR)" EWOKOS_SDK="$(EWOKOS_SDK)" BOARD_BSP_LIBS="$(BOARD_BSP_LIBS)" \
	sh scripts/build-osjs-native.sh

install-rootfs: $(BIN)
	mkdir -p "$(TARGET_DIR)/bin" "$(TARGET_DIR)/etc/osjs/themes" "$(TARGET_DIR)/usr/share/osjs"
	cp "$(BIN)" "$(TARGET_DIR)/bin/osjs-session"
	chmod 755 "$(TARGET_DIR)/bin/osjs-session"
	cp etc/osjs.json "$(TARGET_DIR)/etc/osjs.json"
	cp etc/osjs/themes/standard.json "$(TARGET_DIR)/etc/osjs/themes/standard.json"
	cp -R usr/share/osjs/. "$(TARGET_DIR)/usr/share/osjs/"
	@if [ "$(OSJS_TAKEOVER_INIT)" = "1" ]; then \
		cp etc/init0.rd "$(TARGET_DIR)/etc/init0.rd"; \
		cp etc/display.json "$(TARGET_DIR)/etc/display.json"; \
		echo "[$(PROJECT_NAME)] installed OS.js session as /etc/init0.rd"; \
	else \
		echo "[$(PROJECT_NAME)] installed overlay without touching /etc/init0.rd (set OSJS_TAKEOVER_INIT=1 to take over)"; \
	fi
	@echo "[$(PROJECT_NAME)] installed into $(TARGET_DIR)"

$(BIN):
	$(MAKE) ewokos

check-collisions:
	@if [ -e "$(EWOKOS_DIR)/rootfs/bin/osjs-session" ]; then \
		echo "ERROR: base rootfs already contains /bin/osjs-session" >&2; exit 1; \
	fi
	@echo "[$(PROJECT_NAME)] no /bin/osjs-session collision in base rootfs"

clean:
	rm -rf build

distclean: clean
	rm -rf target
