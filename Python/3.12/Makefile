SYS_DIR = ../../../system
# Default ARCH/HW exactly like projects/make.inc so a bare `make` here works
# without a machine env (same idiom as projects/git).
ifeq ($(ARCH),)
ARCH=aarch64
endif
ifeq ($(HW),)
HW=virt
endif
include $(SYS_DIR)/platform/$(ARCH)/make.rule

BUILD_DIR = $(SYS_DIR)/build_$(ARCH)/$(HW)
TARGET_DIR = $(BUILD_DIR)/rootfs
UPSTREAM = upstream
PORT = port/ewokos
GEN = $(ARCH)/gen
HOST = host

# Runtime layout: the interpreter command lives in /bin and its stdlib in
# /lib/python3.12, which getpath.c finds relative to the executable
# (/bin/../lib/python3.12/os.py landmark).
PREFIX = /
VERSION = 3.12

# Host tools: _freeze_module is built with the host compiler from the same
# upstream C sources (it must marshal with the TARGET 3.12 bytecode format,
# so an external python3.13 cannot replace it); deepfreeze.py only unmarshals
# via Tools/build/umarshal.py and runs on any host python >= 3.10.
HOSTCC ?= cc
HOSTPYTHON ?= $(shell command -v python3.13 || command -v python3.12 || command -v python3.11 || command -v python3)

# --- source lists (mirror Makefile.pre.in) ---------------------------------
# bytecodes.c is the cases-generator input included by ceval.c via
# generated_cases.c.h, not a translation unit of its own.  dynload_shlib.c is
# filtered out here because the host tool adds it explicitly below; the
# TARGET build adds it back (EwokOS libdl provides dlopen/dlsym).  The stub
# stays out of both: it defines the same _PyImport_DynLoadFiletab symbol.
PYTHON_SRCS = $(filter-out $(addprefix $(UPSTREAM)/Python/, bytecodes.c frozen.c \
	dynload_shlib.c dynload_stub.c dynload_win.c dynload_hpux.c emscripten_signal.c), \
	$(wildcard $(UPSTREAM)/Python/*.c))
OBJECT_SRCS = $(wildcard $(UPSTREAM)/Objects/*.c)
PARSER_SRCS = $(addprefix $(UPSTREAM)/Parser/, token.c pegen.c pegen_errors.c \
	action_helpers.c parser.c string_parser.c peg_api.c myreadline.c tokenizer.c)
MODULE_CORE_SRCS = $(addprefix $(UPSTREAM)/Modules/, main.c gcmodule.c getbuildinfo.c)
IO_SRCS = $(filter-out $(UPSTREAM)/Modules/_io/winconsoleio.c, \
	$(wildcard $(UPSTREAM)/Modules/_io/*.c))
CJK_SRCS = $(wildcard $(UPSTREAM)/Modules/cjkcodecs/*.c)
EXPAT_SRCS = $(addprefix $(UPSTREAM)/Modules/expat/, xmlparse.c xmlrole.c xmltok.c xcs.c)
BLAKE2_SRCS = $(addprefix $(UPSTREAM)/Modules/_blake2/, blake2module.c blake2b_impl.c blake2s_impl.c)
# HACL* verified implementations backing the builtin md5/sha1/sha2/sha3.
HACL_SRCS = $(addprefix $(UPSTREAM)/Modules/_hacl/, \
	Hacl_Hash_MD5.c Hacl_Hash_SHA1.c Hacl_Hash_SHA2.c Hacl_Hash_SHA3.c)

# _json/_csv/array/binascii/_bisect/_heapq/_statistics are NOT in EXT_SRCS:
# they are built as runtime-loaded .so extensions (DYN_EXT_SRCS below) to
# exercise the real libdl import chain with genuine stdlib code.
EXT_SRCS = $(addprefix $(UPSTREAM)/Modules/, \
	_abc.c _asynciomodule.c _codecsmodule.c \
	_collectionsmodule.c _contextvarsmodule.c _datetimemodule.c \
	_elementtree.c _functoolsmodule.c _localemodule.c \
	_lsprof.c rotatingtree.c md5module.c sha1module.c sha2module.c sha3module.c \
	_opcode.c _operator.c _pickle.c _posixsubprocess.c \
	_queuemodule.c _randommodule.c socketmodule.c _stat.c \
	_struct.c symtablemodule.c _threadmodule.c _tracemalloc.c _typingmodule.c \
	_weakref.c _zoneinfo.c atexitmodule.c cmathmodule.c \
	errnomodule.c faulthandler.c fcntlmodule.c grpmodule.c itertoolsmodule.c \
	mathmodule.c mmapmodule.c posixmodule.c pwdmodule.c pyexpat.c resource.c \
	selectmodule.c signalmodule.c termios.c timemodule.c unicodedata.c zlibmodule.c) \
	$(UPSTREAM)/Modules/_sre/sre.c $(IO_SRCS) $(CJK_SRCS) $(EXPAT_SRCS) $(BLAKE2_SRCS) $(HACL_SRCS)

# Stdlib extensions shipped as ET_DYN objects in lib-dynload.  All are pure C
# against the public API with no external library deps (binascii falls back
# to its own crc32: USE_ZLIB_CRC32 is not defined in this port's pyconfig.h).
# The .so basename MUST equal the module name (dynload_shlib derives the
# PyInit_ symbol and the finder matches filenames), so map name -> source
# explicitly: several upstream files carry a "module" suffix.
DYN_EXT_PAIRS = _json:_json.c _csv:_csv.c array:arraymodule.c \
	binascii:binascii.c _bisect:_bisectmodule.c _heapq:_heapqmodule.c \
	_statistics:_statisticsmodule.c
DYN_EXT_NAMES = $(foreach p,$(DYN_EXT_PAIRS),$(word 1,$(subst :, ,$(p))))
DYN_EXT_SRCS = $(addprefix $(UPSTREAM)/Modules/, \
	$(foreach p,$(DYN_EXT_PAIRS),$(word 2,$(subst :, ,$(p)))))

CORE_SRCS = $(PYTHON_SRCS) $(OBJECT_SRCS) $(PARSER_SRCS) $(MODULE_CORE_SRCS)
# Programs/python.c is replaced by port/ewokos/main.c, which publishes the
# CPython API export table to libdl before calling Py_BytesMain.
TARGET_SRCS = $(CORE_SRCS) $(EXT_SRCS) \
	$(UPSTREAM)/Modules/getpath.c $(UPSTREAM)/Python/frozen.c \
	$(UPSTREAM)/Python/dynload_shlib.c
TARGET_OBJS = $(patsubst $(UPSTREAM)/%.c,$(ARCH)/obj/%.o,$(TARGET_SRCS)) \
	$(ARCH)/obj/port/config.o $(GEN)/deepfreeze.o \
	$(ARCH)/obj/port/main.o $(ARCH)/obj/port/pyexport.o \
	$(ARCH)/obj/port/mathexport.o $(ARCH)/obj/port/cppabi_anchor.o \
	$(ARCH)/obj/port/cppshim.o

# Host _freeze_module: core only, dynload_shlib (host has dlopen), noop getpath.
# pylifecycle/pythonrun reference init/fini hooks of a few extension modules
# (upstream links them via MODOBJS), so they are compiled into the host tool.
HOST_EXT_SRCS = $(addprefix $(UPSTREAM)/Modules/, \
	signalmodule.c atexitmodule.c faulthandler.c timemodule.c posixmodule.c)
HOST_CORE_SRCS = $(filter-out $(UPSTREAM)/Python/dynload_stub.c,$(PYTHON_SRCS)) \
	$(UPSTREAM)/Python/dynload_shlib.c $(OBJECT_SRCS) $(PARSER_SRCS) \
	$(MODULE_CORE_SRCS) $(HOST_EXT_SRCS) $(UPSTREAM)/Modules/getpath_noop.c \
	$(UPSTREAM)/Programs/_freeze_module.c
HOST_OBJS = $(patsubst $(UPSTREAM)/%.c,$(HOST)/obj/%.o,$(HOST_CORE_SRCS)) \
	$(HOST)/obj/port/config.o

# --- target flags ----------------------------------------------------------
# C11 (stdatomic) instead of the platform default C99.
# SOABI tags the extension .so filenames (".cpython-312-aarch64-ewokos.so");
# dynload_shlib.c bakes it into _PyImport_DynLoadFiletab, and the demo
# extensions below are installed under the same tag.
SOABI_TAG = cpython-$(subst .,,$(VERSION))-$(ARCH)-ewokos
PY_CFLAGS = $(filter-out -std=c99,$(CFLAGS)) -std=c11 \
	-DPy_BUILD_CORE -DPy_BUILD_CORE_BUILTIN -DNDEBUG \
	-D_PYTHONFRAMEWORK='""' \
	-DSOABI='"$(SOABI_TAG)"' -DPYTHON_ABI_STRING='"$(VERSION)"' \
	-fno-strict-aliasing \
	-include $(PORT)/preinclude.h \
	-I$(PORT) -I$(UPSTREAM)/Include -I$(UPSTREAM)/Include/internal \
	-I$(UPSTREAM)/Modules -I$(UPSTREAM)/Modules/_io -I$(UPSTREAM)/Modules/expat \
	-I$(UPSTREAM)/Modules/_hacl/include \
	-I$(BUILD_DIR)/include

# matching nm for the export-table generator (same idiom as libs/dl)
NM = $(patsubst %-ar,%-nm,$(AR))

# libgcc.a lives in the gcc driver's private dir, which bare ld does not
# search; take the full path from the driver instead of a -lgcc flag.
LIBGCC_A := $(shell $(CC) -print-file-name=libgcc.a)
# Some bare-metal toolchains (e.g. gcc-aarch64-embedded 15.3) omit libgcc_eh.a;
# keep the link valid by dropping it when the compiler cannot resolve a file.
LIBGCC_EH_A := $(shell p=$$($(CC) -print-file-name=libgcc_eh.a); case "$$p" in /*) [ -f "$$p" ] && printf '%s' "$$p";; esac)
LIBGCC_DIR := $(dir $(LIBGCC_A))

GETPATH_DEFS = -DPYTHONPATH='""' -DPREFIX='"$(PREFIX)"' \
	-DEXEC_PREFIX='"$(PREFIX)"' -DVERSION='"$(VERSION)"' -DVPATH='""' \
	-DPLATLIBDIR='"lib"' -DPYTHONFRAMEWORK='""'

# Python builds ONLY the plain interpreter + stdlib extensions: it carries no
# torch/vllm conditionals and never reads their staged artifacts.  The _torch
# and _vllm CPython extensions are driven the other way round -- projects/
# PyTorch and projects/vLLM stage their libs and then invoke the explicit
# `torch-ext` / `vllm-ext` targets below (see their Makefiles).  Pin the
# default goal so no object rule hijacks a bare `make`.
.DEFAULT_GOAL := all

TASK = $(TARGET_DIR)/bin/python$(VERSION)
STDLIB = $(TARGET_DIR)/lib/python$(VERSION)

# --- CPython API + C++ ABI export table for dlopen'd extensions -------------
# A static ET_EXEC has no .dynsym, so libdl cannot resolve an extension's
# undefined Py* references against this binary unless we publish them (see
# system/basic/libs/dl/include/dl/dl.h).  port/main.c registers the table
# with dl_host_publish_table() before Py_BytesMain.
#
# Two-stage harvest: the C++ runtime lives in archives (-lsupc++ -lgcc),
# whose members only exist once linked, so nm'ing the objects alone cannot
# see them.  Stage 1 links a probe image with a STUB table plus the cppabi
# anchor and --whole-archive -lsupc++; stage 2 nm's that probe into the real
# table and relinks.  No dependency cycle: the probe uses the stub, never
# pyexport.o.  The fixed point holds because the real table only references
# symbols the probe already contains, so the final link extracts exactly the
# same archive members - every exported name is provably present.
PYEXPORT_SRC = $(ARCH)/gen/pyexport.c
PYEXPORT_STUB_SRC = $(ARCH)/gen/pyexport_stub.c
PYEXPORT_STUB_OBJ = $(ARCH)/obj/port/pyexport_stub.o
PYEXPORT_DEPS = $(filter-out $(ARCH)/obj/port/pyexport.o,$(TARGET_OBJS))
PROBE = $(ARCH)/gen/python.probe

# The interpreter's link line, shared by the probe and the final image.
# -ldl before the group: its generated libc export table holds strong
# references that make ld extract the archive members an extension may call
# (same link order as bin/dltest).  The C++ runtime follows the group:
# --whole-archive publishes the entire libsupc++ surface (the __cxa_/
# typeinfo machinery a C++ extension binds to), the anchor's _Unwind_/
# __register_frame references pull the libgcc members, and libgcc's emutls
# member stays out because libewoksys already defines __emutls_get_address.
PY_LINK_LIBS = -L$(BUILD_DIR)/lib -L$(LIBGCC_DIR) -ldl \
	--start-group -lewoksys -lc -lgloss -lz -lopenlibm -lsocket --end-group \
	--whole-archive -lsupc++ --no-whole-archive --start-group $(LIBGCC_A) $(LIBGCC_EH_A) --end-group

# .eh_frame bounds for the interpreter link (rules further down). Defined here
# because make expands a rule's prerequisite list when it reads the rule, and
# both the probe and the final image list these objects.
EH_FRAME_BEGIN_OBJ = $(ARCH)/obj/port/eh_frame_begin.o
EH_FRAME_END_OBJ = $(ARCH)/obj/port/eh_frame_end.o

$(PYEXPORT_STUB_SRC):
	@mkdir -p $(dir $@)
	printf '/* stub table for the export-harvest probe link */\n#include <stdint.h>\n#include <dl/dl.h>\nconst dl_symbol_t __python_dl_abi[] = { { "__pyexport_stub", 0 } };\nconst uint32_t __python_dl_abi_count = 1;\n' > $@

$(PYEXPORT_STUB_OBJ): $(PYEXPORT_STUB_SRC)
	@mkdir -p $(dir $@)
	$(CC) $(PY_CFLAGS) -c -o $@ $<

$(PROBE): $(PYEXPORT_DEPS) $(PYEXPORT_STUB_OBJ) $(BUILD_DIR)/lib/libdl.a $(EH_FRAME_BEGIN_OBJ) $(EH_FRAME_END_OBJ)
	@mkdir -p $(dir $@)
	$(LD) -Ttext=100 $(EH_FRAME_BEGIN_OBJ) $(PYEXPORT_DEPS) $(PYEXPORT_STUB_OBJ) -o $@ $(PY_LINK_LIBS) $(EH_FRAME_END_OBJ)

$(PYEXPORT_SRC): $(PORT)/gen_pyexport.sh $(PROBE)
	@mkdir -p $(dir $@)
	sh $(PORT)/gen_pyexport.sh $(NM) $@ $(PROBE)

$(ARCH)/obj/port/pyexport.o: $(PYEXPORT_SRC)
	@mkdir -p $(dir $@)
	$(CC) $(PY_CFLAGS) -c -o $@ $<

# --- runtime-loaded extensions for the /data/test/python dynload suite ------
# Real ET_DYN objects loaded at runtime, installed into lib-dynload under the
# SOABI tag.  Extensions must NOT see Py_BUILD_CORE: they are plugins against
# the public API, not part of the interpreter build.  -fPIC keeps the larger
# stdlib objects' jump tables and data references position-independent.
EXT_CFLAGS = $(filter-out -DPy_BUILD_CORE -DPy_BUILD_CORE_BUILTIN,$(PY_CFLAGS)) -fPIC
DEMO_SOS = $(STDLIB)/lib-dynload/_ewokdemo.$(SOABI_TAG).so \
	$(STDLIB)/lib-dynload/_ewoklegacy.$(SOABI_TAG).so

$(ARCH)/obj/port/_ewokdemo.o: $(PORT)/_ewokdemo.c
	@mkdir -p $(dir $@)
	$(CC) $(EXT_CFLAGS) -c -o $@ $<

$(ARCH)/obj/port/_ewoklegacy.o: $(PORT)/_ewoklegacy.c
	@mkdir -p $(dir $@)
	$(CC) $(EXT_CFLAGS) -c -o $@ $<

# $(CC), not $(LD): the driver picks the right emulation, and -Ttext must
# not be given to a shared object (see EWOK_SO_FLAGS in make.rule).
$(DEMO_SOS): $(STDLIB)/lib-dynload/%.$(SOABI_TAG).so: $(ARCH)/obj/port/%.o
	@mkdir -p $(dir $@)
	$(CC) $(EWOK_SO_FLAGS) -Wl,-soname,$(notdir $@) $< -o $@

# --- C++ demo extension: the toolchain-exemption channel --------------------
# make.rule globally forces -nostdinc++ -fno-rtti -fno-exceptions for the
# EWOK_STL projects; a C++ extension against the real libstdc++ filters those
# three out HERE, project-locally, and compiles with $(CXX).  The .so links
# ONLY the PIC libstdc++: its __cxa_*/_Unwind_*/operator-new references stay
# undefined and resolve against the host's shared runtime (the export table
# above), so there is one unwinder and one set of type_info across the dlopen
# boundary.
CXX_EXT_CFLAGS = $(filter-out -nostdinc++ -fno-rtti -fno-exceptions -fno-use-cxa-atexit -std=c++14,$(CXXFLAGS)) \
	-std=c++17 -fexceptions -frtti
# The toolchain's libstdc++ AND newlib headers must outrank the EWOK_STL
# shadows staged in $(BUILD_DIR)/include: -I paths are searched before the
# driver's built-in dirs (and -isystem after -I), so spell the toolchain dirs
# out as plain -I ahead of everything, and drop $(BUILD_DIR)/include from
# this TU's path entirely.  libstdc++ internals expect newlib's <stdio.h>/
# <stdlib.h> underneath, not the EwokOS libc ones.
CXX_TC_CXXINC := $(shell $(CXX) -print-file-name=include/c++/$(shell $(CXX) -dumpversion))
# -std=c11 and the three pointer/conversion -Wno-* suppressions are C-only;
# cc1plus warns about each of them, so drop them for this TU.
CXX_EXT_PYFLAGS = $(filter-out -DPy_BUILD_CORE -DPy_BUILD_CORE_BUILTIN -include $(PORT)/preinclude.h -I$(BUILD_DIR)/include \
	-std=c11 -Wno-incompatible-pointer-types -Wno-int-conversion -Wno-implicit-function-declaration,$(PY_CFLAGS)) \
	-fPIC \
	-I$(CXX_TC_CXXINC) -I$(CXX_TC_CXXINC)/$(ARCH)-none-elf \
	-I$(shell $(CXX) -print-file-name=include) \
	-I$(shell $(CXX) -print-sysroot)/include \
	-I$(UPSTREAM)/Include -I$(PORT)

$(ARCH)/obj/port/_ewokcpp.o: $(PORT)/_ewokcpp.cc
	@mkdir -p $(dir $@)
	$(CXX) $(CXX_EXT_CFLAGS) $(CXX_EXT_PYFLAGS) -c -o $@ $<

CPP_SOS = $(STDLIB)/lib-dynload/_ewokcpp.$(SOABI_TAG).so

# g++ driver, -nostdlib: no crt, no host libc - every libc symbol resolves
# against the host's export tables at load time, exactly like the C demos.
# The PIC libstdc++ (port/ewokos/build_pic_stdcpp.sh, supc++ members stripped)
# is linked BY EXPLICIT PATH, never via -lstdc++: a -L search would silently
# fall back to the toolchain's non-PIC archive whenever the staged one is
# missing, and ld then rejects the .so with "relocation R_AARCH64_ADR_PREL_PG_HI21
# ... can not be used when making a shared object".  prebuilt/ sits outside
# $(BUILD_DIR)/lib (recreated by a full system rebuild) and outside $(ARCH)
# (removed by clean), so the archive survives both.
# --eh-frame-hdr: the bare-metal ELF emulation does NOT default it on (the
# Linux one does), and without it there is no .eh_frame_hdr / PT_GNU_EH_FRAME
# for libdl to find - the .so would load but every throw would terminate.
PIC_STDCXX = $(PORT)/prebuilt/libstdc++.a

# The C++ demo is opt-in via its staged archive: a plain interpreter
# build must never require the one-off GCC-source PIC libstdc++ build (the
# interpreter itself links the toolchain's non-PIC libsupc++, which is fine
# for a static ET_EXEC).  With the archive staged the demo joins `all`;
# without it `all` skips the demo and only an explicit .so request hits the
# provisioning recipe below.
ifneq ($(wildcard $(PIC_STDCXX)),)
CPP_TARGETS = $(CPP_SOS)
else
$(info Python: $(PIC_STDCXX) not staged - skipping the _ewokcpp C++ demo (optional, see $(PORT)/build_pic_stdcpp.sh))
endif

$(PIC_STDCXX):
	@echo "ERROR: $@ is missing. It is a one-off host build, not a make product:" >&2
	@echo "  git clone --depth 1 --branch releases/gcc-13.3.0 --single-branch https://github.com/gcc-mirror/gcc.git .tmp/gcc133" >&2
	@echo "  sh $(PORT)/build_pic_stdcpp.sh .tmp/gcc133" >&2
	@exit 1

# -nostdlib also drops crtendS.o, whose .eh_frame input section is the zero
# length word that terminates the chain. libgcc's last_fde() has no section
# size to bound its walk, so an unterminated .eh_frame makes
# classify_object_over_fdes() read a bogus length out of .gcc_except_table and
# fault far outside the mapped span on the first throw. This object supplies
# the terminator and MUST stay the last input on the link line.
$(EH_FRAME_END_OBJ): $(PORT)/eh_frame_end.S
	@mkdir -p $(dir $@)
	$(CC) -c -o $@ $<

# The interpreter itself needs both bounds. It carries the shared C++ runtime
# (__cxa_throw, the personality, _Unwind_*), whose FDEs live in the host's own
# .eh_frame - and libgcc only searches tables passed to __register_frame().
# Without registering them the first unwind step (the frame of __cxa_throw)
# finds no FDE, _Unwind_RaiseException returns _URC_END_OF_STACK and libstdc++
# terminates the process: a throw kills python with no diagnostic at all.
# eh_frame_begin.o must be the FIRST input and eh_frame_end.o the LAST, since
# ld merges .eh_frame in link order and the archives in PY_LINK_LIBS contribute
# FDEs of their own after every object.
$(EH_FRAME_BEGIN_OBJ): $(PORT)/eh_frame_begin.S
	@mkdir -p $(dir $@)
	$(CC) -c -o $@ $<

$(CPP_SOS): $(ARCH)/obj/port/_ewokcpp.o $(PIC_STDCXX) $(EH_FRAME_END_OBJ)
	@mkdir -p $(dir $@)
	$(CXX) $(EWOK_SO_FLAGS) -Wl,-soname,$(notdir $@) -Wl,--eh-frame-hdr $< $(PIC_STDCXX) $(EH_FRAME_END_OBJ) -o $@

# Genuine stdlib extensions as .so: same upstream sources that used to be
# builtin, compiled PIC into a separate dynobj tree (the obj/ pattern rule
# above builds the builtin variants with Py_BUILD_CORE).
DYN_EXT_OBJS = $(patsubst $(UPSTREAM)/%.c,$(ARCH)/dynobj/%.o,$(DYN_EXT_SRCS))
STDLIB_SOS = $(foreach p,$(DYN_EXT_PAIRS),\
	$(STDLIB)/lib-dynload/$(word 1,$(subst :, ,$(p))).$(SOABI_TAG).so)

$(ARCH)/dynobj/%.o: $(UPSTREAM)/%.c
	@mkdir -p $(dir $@)
	$(CC) $(EXT_CFLAGS) -c -o $@ $<

# One explicit rule per module: the .so basename is the module name, the
# prerequisite object keeps the upstream source basename.
$(foreach p,$(DYN_EXT_PAIRS),\
	$(eval $(STDLIB)/lib-dynload/$(word 1,$(subst :, ,$(p))).$(SOABI_TAG).so: \
		$(ARCH)/dynobj/Modules/$(patsubst %.c,%.o,$(word 2,$(subst :, ,$(p)))) ; \
		@mkdir -p $$(dir $$@) ; \
		$(CC) $(EWOK_SO_FLAGS) -Wl,-soname,$$(notdir $$@) $$< -o $$@))

# --- _torch/_vllm extensions, driven by projects/PyTorch and projects/vLLM --
# NOT part of `all`: Python never depends on those projects.  PyTorch/vLLM
# invoke `make torch-ext` / `make vllm-ext` here AFTER staging their archives
# (aggregate ordering: PyTorch/vLLM come after Python), installing the .so's
# into the stdlib's lib-dynload -- the same channel as the stdlib extensions;
# the pure-Python torch/vllm packages do `import _torch` / `import _vllm`.
# Both bind the public CPython API (EXT_CFLAGS, no Py_BUILD_CORE); libtorch/
# libkuda/libllmgguf/libllmtok are already PIC (make.rule's global -fPIC).
# Only those archives are linked into the .so's - libc/libm/Py* references
# stay undefined and resolve against the host export tables at load time,
# exactly like the stdlib extensions.  libtorch's sim kernels call libm
# (cos/expf/sinf/tanhf/...), published via mathexport.c.  Pure C with no C++
# exceptions, so no .eh_frame registration is needed: without --eh-frame-hdr
# there is no PT_GNU_EH_FRAME and libdl skips it (nothing ever unwinds).
# gguf.h/tok.h are staged into $(BUILD_DIR)/include by the llm libs, already
# on EXT_CFLAGS' include path; torch.h comes from the PyTorch source tree.
# No header dep tracking (no .d inclusion in this Makefile): after torch.h/
# gguf.h/tok.h changes remove the matching $(ARCH)/dynobj/port/*.o manually.
TORCH_SO = $(STDLIB)/lib-dynload/_torch.$(SOABI_TAG).so
VLLM_SO = $(STDLIB)/lib-dynload/_vllm.$(SOABI_TAG).so

# A staged libkudabsp.a (machine KUDA BSP backend + its GPU driver objects)
# switches _torch from the portable CPU-sim runtime to real hardware dispatch.
# Capability probe on the staged archive, never a board name: the machine's
# build stages it, BSP-less builds (virt) simply don't.  -lkudabsp must lead
# the group: its strong kuda_backend_bsp / kuda_sim_module_ops definitions
# then satisfy the -u pulls before libtorch's sim_kernels.o (the virt ops
# table) is ever extracted, so the two descriptors never collide.  The BSP's
# libc/ewoksys references (shm*, klog, syscall3_raw, ...) resolve against the
# host's generated EWOK_LIBC export table exactly like the rest of the .so.
# -lg2dclient serves the g2dd-transport backend variant (backend_g2d): its
# g2d_cl_* / g2d_shm_* calls link statically into the .so and resolve their
# own ewoksys imports the same way; the direct-hardware variant leaves the
# archive members unused.
KUDA_BSP_LIB = $(BUILD_DIR)/lib/libkudabsp.a
ifneq ($(wildcard $(KUDA_BSP_LIB)),)
TORCH_BSP_LIBS = -u kuda_backend_bsp -u kuda_sim_module_ops -lkudabsp -lg2dclient
endif

$(ARCH)/dynobj/port/torchmodule.o: ../../PyTorch/module/torchmodule.c
	@mkdir -p $(dir $@)
	$(CC) $(EXT_CFLAGS) -I../../PyTorch/include -c -o $@ $<

$(TORCH_SO): $(ARCH)/dynobj/port/torchmodule.o $(BUILD_DIR)/lib/libtorch.a $(BUILD_DIR)/lib/libkuda.a $(wildcard $(KUDA_BSP_LIB))
	@mkdir -p $(dir $@)
	$(CC) $(EWOK_SO_FLAGS) -Wl,-soname,$(notdir $@) $< -o $@ \
		-L$(BUILD_DIR)/lib -Wl,--start-group $(TORCH_BSP_LIBS) -ltorch -lkuda -Wl,--end-group

$(ARCH)/dynobj/port/vllmmodule.o: ../../vLLM/module/vllmmodule.c
	@mkdir -p $(dir $@)
	$(CC) $(EXT_CFLAGS) -c -o $@ $<

$(VLLM_SO): $(ARCH)/dynobj/port/vllmmodule.o $(BUILD_DIR)/lib/libllmgguf.a $(BUILD_DIR)/lib/libllmtok.a
	@mkdir -p $(dir $@)
	$(CC) $(EWOK_SO_FLAGS) -Wl,-soname,$(notdir $@) $< -o $@ \
		-L$(BUILD_DIR)/lib -Wl,--start-group -lllmgguf -lllmtok -Wl,--end-group

.PHONY: all clean install-lib torch-ext vllm-ext
torch-ext: $(TORCH_SO)
vllm-ext: $(VLLM_SO)
all: $(TASK) install-lib $(DEMO_SOS) $(STDLIB_SOS) $(CPP_TARGETS)

$(TASK): $(TARGET_OBJS) $(BUILD_DIR)/lib/libdl.a $(EH_FRAME_BEGIN_OBJ) $(EH_FRAME_END_OBJ)
	@mkdir -p $(dir $@)
	$(LD) -Ttext=100 $(EH_FRAME_BEGIN_OBJ) $(TARGET_OBJS) -o $@ $(PY_LINK_LIBS) $(EH_FRAME_END_OBJ)

$(ARCH)/obj/%.o: $(UPSTREAM)/%.c
	@mkdir -p $(dir $@)
	$(CC) $(PY_CFLAGS) -c -o $@ $<

$(ARCH)/obj/port/%.o: $(PORT)/%.c
	@mkdir -p $(dir $@)
	$(CC) $(PY_CFLAGS) -c -o $@ $<

$(ARCH)/obj/Modules/getpath.o: $(UPSTREAM)/Modules/getpath.c $(UPSTREAM)/Python/frozen_modules/getpath.h
	@mkdir -p $(dir $@)
	$(CC) $(PY_CFLAGS) $(GETPATH_DEFS) -c -o $@ $<

$(GEN)/deepfreeze.o: $(GEN)/deepfreeze.c
	@mkdir -p $(dir $@)
	$(CC) $(PY_CFLAGS) -c -o $@ $<

# --- host _freeze_module ---------------------------------------------------
# One native configure run supplies the host pyconfig.h; only its pyconfig.h
# is used, the generated Makefile is ignored (we compile the core ourselves).
$(HOST)/pyconfig.h:
	@mkdir -p $(HOST)
	cd $(HOST) && ../$(UPSTREAM)/configure --without-ensurepip > configure.log 2>&1 || \
		{ tail -30 configure.log; exit 1; }

HOST_CFLAGS = -std=c11 -O1 -w -DHAVE_CONFIG_H \
	-DPy_BUILD_CORE -DPy_BUILD_CORE_BUILTIN -DEWOKOS_FREEZE_HOST \
	-DSOABI='"cpython-312-host"' -DPYTHON_ABI_STRING='"3.12"' \
	-I$(HOST) -I$(UPSTREAM)/Include -I$(UPSTREAM)/Include/internal

$(HOST)/obj/%.o: $(UPSTREAM)/%.c $(HOST)/pyconfig.h
	@mkdir -p $(dir $@)
	$(HOSTCC) $(HOST_CFLAGS) -c -o $@ $<

$(HOST)/obj/port/config.o: $(PORT)/config.c $(HOST)/pyconfig.h
	@mkdir -p $(dir $@)
	$(HOSTCC) $(HOST_CFLAGS) -c -o $@ $<

# Python/asm_trampoline.S is built for the HOST tool only, and only when the
# host configure run enabled the perf trampoline. Upstream configure gates it
# to the x86_64-linux-gnu / aarch64-linux-gnu triplets: on those hosts
# PY_HAVE_PERF_TRAMPOLINE is defined in $(HOST)/pyconfig.h and
# perf_trampoline.c references the _Py_trampoline_func_start/end bounds, so
# the object is required (upstream's PERF_TRAMPOLINE_OBJ). Everywhere else
# (macOS hosts, and the target's port pyconfig.h) the macro is undef and the
# .S must NOT be assembled: .note.GNU-stack is an ELF-only marker and the
# macOS assembler rejects its @progbits flags. pyconfig.h does not exist when
# make parses this file, so the choice is made in the recipe; the empty
# object keeps HOST_OBJS identical on every host.
# Keeping upstream pristine means the fix belongs here, not in the .S file.
HOST_TRAMPOLINE_OBJ = $(HOST)/obj/Python/asm_trampoline.o

$(HOST_TRAMPOLINE_OBJ): $(UPSTREAM)/Python/asm_trampoline.S $(HOST)/pyconfig.h
	@mkdir -p $(dir $@)
	if grep -q '^#define PY_HAVE_PERF_TRAMPOLINE' $(HOST)/pyconfig.h; then \
		$(HOSTCC) -c -o $@ $<; \
	else \
		$(HOSTCC) -x c -c -o $@ /dev/null; \
	fi

$(HOST)/_freeze_module: $(HOST_OBJS) $(HOST_TRAMPOLINE_OBJ)
	$(HOSTCC) $(HOST_OBJS) $(HOST_TRAMPOLINE_OBJ) -o $@ -lm

# --- frozen modules --------------------------------------------------------
# name:source pairs (mirror FROZEN_FILES_IN + getpath in Makefile.pre.in).
FROZEN_PAIRS = \
	importlib._bootstrap:Lib/importlib/_bootstrap.py \
	importlib._bootstrap_external:Lib/importlib/_bootstrap_external.py \
	zipimport:Lib/zipimport.py \
	abc:Lib/abc.py \
	codecs:Lib/codecs.py \
	io:Lib/io.py \
	_collections_abc:Lib/_collections_abc.py \
	_sitebuiltins:Lib/_sitebuiltins.py \
	genericpath:Lib/genericpath.py \
	ntpath:Lib/ntpath.py \
	posixpath:Lib/posixpath.py \
	os:Lib/os.py \
	site:Lib/site.py \
	stat:Lib/stat.py \
	importlib.util:Lib/importlib/util.py \
	importlib.machinery:Lib/importlib/machinery.py \
	runpy:Lib/runpy.py \
	__hello__:Lib/__hello__.py \
	__phello__:Lib/__phello__/__init__.py \
	__phello__.ham:Lib/__phello__/ham/__init__.py \
	__phello__.ham.eggs:Lib/__phello__/ham/eggs.py \
	__phello__.spam:Lib/__phello__/spam.py \
	frozen_only:Tools/freeze/flag.py \
	getpath:Modules/getpath.py

FROZEN_HEADERS = $(foreach p,$(FROZEN_PAIRS),$(UPSTREAM)/Python/frozen_modules/$(word 1,$(subst :, ,$(p))).h)

# frozen.c #includes every generated frozen header; after a clean there are
# no .d files yet, so the dependency must be explicit (parallel-make race).
$(ARCH)/obj/Python/frozen.o: $(FROZEN_HEADERS)

# getpath.c includes "../Python/frozen_modules/getpath.h" relative to itself,
# so the headers are generated in-tree (kept out of git via info/exclude).
$(UPSTREAM)/Python/frozen_modules/%.h: $(HOST)/_freeze_module
	@mkdir -p $(dir $@)
	@for p in $(FROZEN_PAIRS); do \
		if [ "$${p%%:*}" = "$*" ]; then \
			$(HOST)/_freeze_module "$*" "$(UPSTREAM)/$${p#*:}" "$@" || exit 1; \
			break; \
		fi; \
	done

$(GEN)/deepfreeze.c: $(FROZEN_HEADERS) $(UPSTREAM)/Tools/build/deepfreeze.py
	@mkdir -p $(GEN)
	PYTHONPATH=$(UPSTREAM)/Tools/build $(HOSTPYTHON) $(UPSTREAM)/Tools/build/deepfreeze.py \
		$(foreach p,$(filter-out getpath:%,$(FROZEN_PAIRS)),\
			$(UPSTREAM)/Python/frozen_modules/$(word 1,$(subst :, ,$(p))).h:$(word 1,$(subst :, ,$(p)))) \
		-o $@

# --- stdlib install --------------------------------------------------------
install-lib: $(TASK)
	mkdir -p $(STDLIB)
	rsync -a --exclude test --exclude tests --exclude idlelib --exclude tkinter \
		--exclude turtledemo --exclude ensurepip --exclude __pycache__ \
		$(UPSTREAM)/Lib/ $(STDLIB)/
	mkdir -p $(STDLIB)/lib-dynload $(STDLIB)/site-packages
	# The sd image packer copies files only, so empty dirs vanish; the
	# getpath lib-dynload landmark needs a file to survive into the guest.
	printf 'Runtime-loaded extension modules (.so) live here: the _ewokdemo/_ewoklegacy test pair, the stdlib extensions _json, _csv, array, binascii, _bisect, _heapq and _statistics, the C++ demo _ewokcpp (when the PIC libstdc++ is staged), plus _torch/_vllm staged here by projects/PyTorch and projects/vLLM.\n' \
		> $(STDLIB)/lib-dynload/README.txt
	printf 'Site packages directory.\n' > $(STDLIB)/site-packages/README.txt
	# sysconfig._init_posix imports _sysconfigdata_<abiflags>_<platform>_<multiarch>;
	# there is no configure run in this port, so install a minimal honest table.
	# The name encodes ABIFLAGS="" (pyconfig.h), sys.platform="unknown"
	# (getplatform.c's default, PLATFORM undefined) and no MULTIARCH.
	printf '# Minimal sysconfig table for the EwokOS port (no configure run).\nbuild_time_vars = {\n    "ABIFLAGS": "",\n    "MULTIARCH": "",\n    "SOABI": "$(SOABI_TAG)",\n    "EXT_SUFFIX": ".$(SOABI_TAG).so",\n    "VERSION": "$(VERSION)",\n    "py_version_short": "$(VERSION)",\n    "py_version_nodot": "$(subst .,,$(VERSION))",\n    "prefix": "/",\n    "exec_prefix": "/",\n    "LIBDEST": "/lib/python$(VERSION)",\n    "BINLIBDEST": "/lib/python$(VERSION)/lib-dynload",\n}\n' \
		> $(STDLIB)/_sysconfigdata__unknown_.py
	cp $(TASK) $(TARGET_DIR)/bin/python3
	cp $(TASK) $(TARGET_DIR)/bin/python

clean:
	rm -rf $(ARCH) $(HOST)
	rm -f $(FROZEN_HEADERS)
	rm -f $(TASK) $(TARGET_DIR)/bin/python3 $(TARGET_DIR)/bin/python
	rm -rf $(TARGET_DIR)/lib/python$(VERSION)
	rm -rf $(TARGET_DIR)/apps/python

# drop the runtime-loaded stdlib .so files explicitly (they sit inside the
# stdlib tree removed above, but list them for clarity after partial builds)