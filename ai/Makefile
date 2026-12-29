PROJS_ROOT_DIR = ..
include $(PROJS_ROOT_DIR)/make.inc
.DEFAULT_GOAL := all

LIBAI = target/aarch64-unknown-none/release/libai.a
TARGET_BIN = $(SDK_DIR)/rootfs/bin/ai
TINYHTTP_DIR = $(PROJS_ROOT_DIR)/browser/libs/ewebview/libtinyhttpsc
CARGO_TARGET_FLAG = --target-dir $(CURDIR)/target

all: $(TARGET_BIN)

$(ARCH)/shim.o: shim.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -I $(SDK_DIR)/include -c $< -o $@

$(LIBAI): FORCE
	cd $(CURDIR) && cargo build --release --locked $(CARGO_TARGET_FLAG) --target aarch64-unknown-none -p ai-ewokos

tinyhttpsc:
	$(MAKE) -C $(TINYHTTP_DIR) OS_TYPE=ewokos ARCH=$(ARCH) HW=$(HW)

# _start lives in libewoksys.a(cmain.o) and references main; keep libai.a in the
# same --start-group as EWOK_LIBC so single-pass archive scanning finds it.
# --allow-multiple-definition resolves compiler_builtins vs libgcc memcpy/memset.
$(TARGET_BIN): $(ARCH)/shim.o $(LIBAI) tinyhttpsc
	@mkdir -p $(dir $@)
	$(LD) -Ttext=100 --allow-multiple-definition -o $(TARGET_BIN) \
		--start-group $(ARCH)/shim.o $(LIBAI) \
		-L $(SDK_DIR)/lib -ltinyhttpsc -lsocket $(EWOK_LIBC) --end-group

host:
	cargo build --release --locked $(CARGO_TARGET_FLAG) -p ai-linux

test:
	cargo test --locked $(CARGO_TARGET_FLAG) -p ai-core -p ai-linux

TEST_HOME ?= /tmp/ewok-ai-test-home

test-env:
	@test -f .local/deepseek_test_api_key || { echo "missing .local/deepseek_test_api_key (local test key not provisioned)" >&2; exit 1; }
	@umask 077; mkdir -p "$(TEST_HOME)/.ai" && cp .local/deepseek_test_api_key "$(TEST_HOME)/.ai/key" && chmod 700 "$(TEST_HOME)/.ai" && chmod 600 "$(TEST_HOME)/.ai/key"
	@test "$$(stat -c '%a' "$(TEST_HOME)/.ai/key")" = "600" || { echo "failed to enforce 0600 on test API key" >&2; exit 1; }
	@echo "Test env ready: HOME=$(TEST_HOME)"

clean:
	cargo clean $(CARGO_TARGET_FLAG)
	rm -f $(ARCH)/shim.o $(TARGET_BIN)

.PHONY: all tinyhttpsc host test test-env clean FORCE
