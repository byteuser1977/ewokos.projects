
EWOKOS_ROOT_DIR := $(abspath ..)

# Bare `make` / `make all` on a tty opens the ARCH -> HW -> projects menu
# chain (tools/projmenu.sh) and forwards the choice to the machine's
# `make projs <dirs>` entry so capability flags stay exported.  Explicit
# project goals, non-tty stdin, make -n and PROJS_NOSEL=1 keep the legacy
# build-all behavior (ARCH/HW then come from projects/make.inc defaults
# or the caller's command line).
PROJ_MENU_GOALS = $(filter-out all,$(MAKECMDGOALS))
PROJ_DRYRUN = $(findstring n,$(firstword $(MAKEFLAGS)))

DIRS = sdl2 \
	minivmac \
	macemu \
	nesemu \
	opengl \
	opencl \
	vulkan \
	imgui \
	3dapps \
	games \
	apps \
	xwm \
	ereader \
	video \
	camera \
	browser \
	git \
	kllm \
	lighttpd \
	bash \
	nx11 \
	re3 \
	Python \
	PyTorch \
	vLLM \
	SGLang \
	ai \
	ewuikit \
	clitools \
	nshdesk \
	osjs-rs \
	towerbuilder

# qt needs the Qt tree that projects/qt/build.sh produces; if it is missing for
# the current ARCH/HW, qt's Makefile now runs build.sh automatically and then
# carries on, so no manual build.sh step is required.

all:
	@if [ -z "$(PROJ_MENU_GOALS)" ] && [ -z "$(PROJS_NOSEL)" ] && [ -z "$(PROJ_DRYRUN)" ] && [ -t 0 ]; then \
		sel=$$(bash $(EWOKOS_ROOT_DIR)/tools/projmenu.sh $(EWOKOS_ROOT_DIR) $(if $(ARCH),ARCH=$(ARCH)) $(if $(HW),HW=$(HW))); rc=$$?; \
		if [ $$rc -eq 3 ]; then \
			echo "make: cancelled."; exit 0; \
		elif [ $$rc -ne 0 ]; then \
			exit $$rc; \
		fi; \
		eval "$$sel"; \
		echo "projs: ARCH=$$ARCH HW=$$HW -> $$MACHINE"; \
		$(MAKE) -C "$$MACHINE" ARCH=$$ARCH HW=$$HW projs $$PROJS; \
	else \
		$(MAKE) $(DIRS); \
	fi

# opencl's Phase-2 GPU front-end compiles kernels through the pglcompiler that
# opengl stages into build_$(ARCH)/$(HW); the CPU-only Phase-1 build does not
# need it, but order opencl after opengl anyway so the parallel machine build
# always finds pglcompiler staged before opencl links (same idiom as blender).
opencl: opengl

# vulkan's GPU front-end compiles SPIR-V->GLSL through the pglcompiler that
# opengl stages into build_$(ARCH)/$(HW); the software-device build does not need
# it, but order vulkan after opengl anyway so the parallel machine build always
# finds pglcompiler staged before vulkan links (same idiom as opencl).
vulkan: opengl

# imgui (moved here from opengl/libs/imgui) builds TWO archives -- libimgui_gles.a
# (GLES2 backend) and libimgui_vk.a (Vulkan backend) -- and stages its headers into
# build_$(ARCH)/$(HW)/include/imgui.  It compiles straight from the sibling Khronos
# SOURCE headers (opengl/libs/gles/include, vulkan/include), so it needs no upstream
# project to be BUILT and carries NO prerequisites of its own.  opengl and vulkan
# are pure library projects and do NOT depend on imgui either: the demo apps that
# link its archives live in 3dapps.

# 3dapps holds the GLES2 demos (3dapps/opengl: 3ddemo, imgui_demo, teapot, ...)
# and the Vulkan demos (3dapps/vulkan: vkteapot, vkmatrix, ...).  They compile
# against the headers and link libEGL/libGLESv2/libglcommon (opengl), libvulkan
# (vulkan) and libimgui_gles.a/libimgui_vk.a (imgui), all staged into
# build_$(ARCH)/$(HW), so order 3dapps after all three: the parallel machine build
# then finds every archive staged before any app links it.
3dapps: opengl vulkan imgui

# towerbuilder (moved out of 3dapps/vulkan to projects/towerbuilder, installed
# into rootfs/apps/towerbuilder) links libvulkan.a and libimgui_vk.a, so order
# it after both library projects like 3dapps.
towerbuilder: vulkan imgui

# osjs-rs is an independent OS.js-style Rust desktop session that runs on
# nshdesk's deskd/libdesk/libdui stack; it reuses nshdesk's staged SDK.
osjs-rs: nshdesk

# apps (moved here from system/xwin/apps) holds the small desktop apps
# calculator, SndPlayer, calendar and clock.  Like games, they link only the
# libx/graph/widget and codec archives the system build stages into
# build_$(ARCH)/$(HW) before projs runs, so apps carries no prerequisites of
# its own and still installs into rootfs/apps/<name> (launcher paths unchanged).

# xwm (moved here from system/xwin/xwm) holds the optional window-manager
# variants mac9 and macosx; opencde (the default) and misa stay in the system
# tree.  Like apps, each WM links only the libx/graph/widget and
# codec archives the system build stages into build_$(ARCH)/$(HW) before projs
# runs, so xwm carries no prerequisites of its own and still installs the
# binary into rootfs/sbin/x/xwm/<name> and its pack into usr/x/xwm/<name>
# (xserverd resolves the x.json "xwm" key and setup enumerates that dir, so
# the chooser is unchanged).

# sdl2 (moved here from system/xwin/libs/SDL2) stages libSDL2 + the
# image/mixer/gfx/ttf companions into build_$(ARCH)/$(HW).  It compiles against
# the libx headers the system build staged before projs runs, so it carries no
# prerequisites of its own; everything that LINKS its archives must come after
# it: video's mp4player.  opengl does NOT depend on sdl2: its libs/demos were
# ported onto libEGL + libx and link no SDL2 archive.
video: sdl2

# re3 (see projects/re3/Makefile) compiles its librw gl3 backend against the
# EGL/GLES2 headers and links libglcommon/libEGL/libGLESv2 that opengl stages
# into build_$(ARCH)/$(HW).  Without this edge the parallel machine build starts
# re3 before opengl has staged those, and it dies with "EGL/egl.h: No such file".
# Same idiom as opencl/vulkan.
re3: opengl

# Python builds ONLY the plain interpreter + stdlib extensions and carries NO
# prerequisites -- it never reads torch/vllm artifacts.  The dependency runs
# the other way: PyTorch stages libtorch.a and vLLM stages libllmgguf.a/
# libllmtok.a, then each invokes Python's explicit torch-ext/vllm-ext target
# (see their Makefiles) to link _torch/_vllm as dlopen'd .so's into the
# stdlib's lib-dynload.  Order them AFTER Python so the parallel machine build
# installs into the finished stdlib tree (install-lib's rsync never deletes
# lib-dynload).  vLLM also needs libtorch.a from PyTorch (same idiom as
# re3: opengl).
PyTorch: Python
vLLM: Python
vLLM: PyTorch

# SGLang is a pure-Python package with NO C module of its own: it imports
# the vllm package (model executor, loaders, tokenizer, sampler), so it
# installs after vLLM has staged its package + _torch/_vllm extensions
# into the finished stdlib tree (same ownership-direction idiom as above).
SGLang: Python
SGLang: vLLM

# lighttpd links only system SDK archives (libwolfssl/libsocket/libz/libewoksys)
# that the system build stages before projs runs, and its Makefile rebuilds the
# wolfssl/socket libs on demand; it needs no ordering edge against other projects.

# ewuikit's WebView component links the shared ewebview engine built by browser.
ewuikit: browser

# kudacc is a HOST tool -- the in-house nvcc-compatible CUDA device compiler
# (host clang/gcc; see projects/kudacc/Makefile, "not part of the EwokOS target
# image").  It is deliberately kept OUT of DIRS so it never appears in the
# ARCH/HW selection menu (list_dirs), the cross-compiled build-all, or the
# target clean loop.  Build it explicitly with `make -C projects kudacc`
# (equivalently `make -C projects/kudacc`); `make -C projects/kudacc test`
# runs the host suites.
kudacc:
	@$(MAKE) -C kudacc


# nshdesk (git submodule of purefactory/ewokos-desktop, with nested third_party/nsh)
# provides a pure-EwokOS AArch64 native desktop stack (deskd compositor, audiod,
# xdeskd, /bin/nsh TSX runtime, libdesk.a/libdui.a, and apps).  It links only
# system SDK archives staged before projs runs, so it carries no ordering edge
# against other projects.  It skips gracefully if the submodule is uninitialized,
# on non-aarch64 targets, or on hosts without Rust >= 1.97 + aarch64-unknown-linux-musl.

# Paths of all git submodules registered in projects/.gitmodules (both the
# DIRS entries that are submodules themselves, e.g. nshdesk, and nested ones
# inside a project dir, e.g. bash/upstream, git/upstream, lighttpd/upstream,
# Python/3.12/upstream, browser/libs/ewebview).
SUBMODULES := $(shell git -C $(EWOKOS_ROOT_DIR)/projects config -f .gitmodules --get-regexp '^submodule\..*\.path$$' 2>/dev/null | awk '{print $$2}')

$(DIRS):
	@for sm in $(SUBMODULES); do \
		case "$$sm" in "$@"|"$@/"*) ;; *) continue;; esac; \
		if [ ! -d "$$sm" ] || [ -z "$$(ls -A "$$sm" 2>/dev/null | grep -vx '\.git')" ]; then \
			echo "[$@] initializing empty submodule $$sm: git submodule update --init --recursive --depth 1 $$sm"; \
			if ! git -C "$(EWOKOS_ROOT_DIR)/projects" submodule update --init --recursive --depth 1 "$$sm"; then \
				sha=$$(git -C "$(EWOKOS_ROOT_DIR)/projects" ls-files --stage "$$sm" | awk '{print $$2}'); \
				echo "[$$sm] submodule update failed, checking out recorded $$sha directly"; \
				git -C "$$sm" checkout -f "$$sha" || exit $$?; \
			fi; \
		fi; \
	done; \
	if [ -f "$@/Makefile" ]; then \
		$(MAKE) -C $@; \
	else \
		echo "[$@] skipping: $@/Makefile not found (run: git submodule update --init --recursive $@)"; \
	fi

# One-line canonical buildable-project list, consumed by the interactive
# selector in system/platform/make.inc's projs recipe (tools/projsel.sh).
# Sourced from DIRS so commented-out entries (saver, nx11) and non-project
# dirs (usr, data, qt) never show up in the menu.
list_dirs:
	@echo $(DIRS)

# One-line dependency list for the same selector (projsel.sh -D), so picking a
# project in the menu also selects what it needs: "name:dep,dep name:dep ..."
# for every DIRS project with DIRS prerequisites.  Read back from make's own
# rule database (-p) rather than a second hand-kept table, so the ordering
# edges above are the only place a dependency is ever declared.  -q on
# list_dirs keeps it a pure query: that recipe has no $(MAKE), nothing runs.
list_deps:
	@$(MAKE) -pq --no-print-directory list_dirs 2>/dev/null | awk -v dirs="$(DIRS)" ' \
		BEGIN { n = split(dirs, d, " "); for (i = 1; i <= n; i++) isdir[d[i]] = 1 } \
		/^[^#\t ]/ && $$1 ~ /:$$/ { \
			name = substr($$1, 1, length($$1) - 1); \
			if (!(name in isdir)) next; \
			out = ""; \
			for (i = 2; i <= NF; i++) \
				if ($$i in isdir) out = out (out == "" ? "" : ",") $$i; \
			if (out != "") { printf "%s%s:%s", sep, name, out; sep = " " } \
		} \
		END { print "" }'

.PHONY: all clean list_dirs list_deps kudacc $(DIRS)

clean:	
	@for dir in $(DIRS); do \
		if [ -f "$$dir/Makefile" ]; then \
			$(MAKE) -C $$dir clean; \
		fi; \
	done
