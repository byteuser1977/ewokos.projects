PROJS_ROOT_DIR=..
include $(PROJS_ROOT_DIR)/make.inc

BUILD_DIR = $(EWOKOS_SYS_DIR)/build_$(ARCH)/$(HW)

# towerbuilder is C++ (Dear ImGui is C++).  <vulkan/vulkan.h> is installed into
# the shared build include dir by libs/vulkan, and the Dear ImGui headers land
# under include/imgui (installed by projects/imgui).
CXXFLAGS += -I $(BUILD_DIR)/include -I $(BUILD_DIR)/include/imgui -D__ewokos__ -fno-threadsafe-statics
LDFLAGS += -L $(BUILD_DIR)/lib

TASK = towerbuilder
TASK_OBJS = $(ARCH)/towerbuilder.$(HW).o
TASK_DIR = $(BUILD_DIR)/rootfs/apps/$(TASK)
VULKAN_LIB = $(BUILD_DIR)/lib/libvulkan.a
IMGUI_VK_LIB = $(BUILD_DIR)/lib/libimgui_vk.a

VK_GPU_HWS := raspi5 raspix 8gen3 orin.nano strix.halo dgx.spark m4
VK_GPU_LIBS :=
ifeq ($(PGL_G3D),yes)
ifneq ($(filter $(HW),$(VK_GPU_HWS)),)
VK_GPU_LIBS := -lg2dclient -lewokstl
endif
endif

all: $(TASK)

# towerbuilder presents through an EwokOS xwin surface (like vkteapot): the app
# owns the libx window and registers a present callback.  The ImGui Vulkan
# overlay (libimgui_vk.a) must precede libvulkan.a in the link order; on the
# PGL_G3D GPU targets the g2dclient/ewokstl libs are pulled in, elsewhere the
# whole scene is software-rasterised.
$(TASK): $(TASK_OBJS) $(IMGUI_VK_LIB) $(VULKAN_LIB) \
         $(SDK_DIR)/lib/libewoksys.a $(SDK_DIR)/lib/libx.a \
         $(SDK_DIR)/lib/libgraph.a $(SDK_DIR)/lib/libfont.a \
         $(SDK_DIR)/lib/libopenlibm.a
	mkdir -p $(TASK_DIR)
	$(LD) -Ttext=100 $(TASK_OBJS) $(IMGUI_VK_LIB) $(VULKAN_LIB) -o $(TASK_DIR)/$(TASK) $(LDFLAGS) $(EWOK_LIB_X) $(EWOK_LIB_GRAPH) -lopenlibm $(VK_GPU_LIBS) $(EWOK_LIBC) -lcxx
	cp -r res $(TASK_DIR)

$(ARCH)/towerbuilder.$(HW).o: towerbuilder.cpp towerbuilder_spirv.h
	@mkdir -p $(ARCH)
	$(CXX) $(CXXFLAGS) -c $< -o $@

# Regenerate the embedded SPIR-V after editing shaders/ (host-only; needs
# glslangValidator + python3, see shaders/gen_spirv.sh).
spirv:
	./shaders/gen_spirv.sh

clean:
	rm -rf $(ALL_ARCH_DIRS)
	rm -f *.o

.PHONY: all clean spirv