# EWUI toolkit + EWUI Kit library: builds libewuikit.a and stages the public
# <ewui/*.h> headers into the shared SDK tree (system/build_$(ARCH)/$(HW)).
PROJS_ROOT_DIR = ../../..
include $(PROJS_ROOT_DIR)/make.inc
# make.rule clears .DEFAULT_GOAL (dep-file hijack guard); restore ours.
.DEFAULT_GOAL := all

# Compile against this library's own headers first, never a stale staged copy.
CXXFLAGS := -Iinclude $(CXXFLAGS)

OBJS = $(patsubst src/%.cc,$(ARCH)/src/%.o,$(wildcard src/*.cc))
LIB = $(SDK_DIR)/lib/libewuikit.a
HEADERS = $(wildcard include/ewui/*.h)

all: $(LIB)

$(LIB): $(OBJS) $(HEADERS)
	mkdir -p $(SDK_DIR)/lib $(SDK_DIR)/include/ewui
	rm -f $(LIB)
	$(AR) rcs $(LIB) $(OBJS)
	cp include/ewui/*.h $(SDK_DIR)/include/ewui/

$(ARCH)/src/%.o: src/%.cc $(HEADERS)
	mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -c $< -o $@

clean:
	rm -rf $(ALL_ARCH_DIRS)
	rm -f $(LIB)
	rm -rf $(SDK_DIR)/include/ewui

# Optional host-side Tailwind resolver test (no cross toolchain needed).
HOSTCXX ?= c++
.PHONY: all clean test-style
test-style: $(ARCH)/test-style
	$(ARCH)/test-style

$(ARCH)/test-style: tests/style.cc src/Style.cc include/ewui/Style.h
	mkdir -p $(@D)
	$(HOSTCXX) -std=c++14 -Iinclude tests/style.cc src/Style.cc -o $@
