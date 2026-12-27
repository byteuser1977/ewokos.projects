#!/bin/sh
# Build and run the KUDA host Vulkan 1.1 runtime backend conformance, graph,
# fallback, and quantized packed_ops suites.
#
# Environment variables:
#   KUDA_VK_INCLUDE=...   Vulkan header root (default: ../vulkan/include)
#   KUDA_SANITIZE=1       build with -fsanitize=address,undefined
#   KUDA_VK_DEVICE=...    select Vulkan physical device by index, name, or PCI ID
#   KUDA_VK_LIB=...       override Vulkan loader library path
#   KUDA_VK_REQUIRE_GPU=1 fail instead of skipping when no Vulkan 1.1 GPU exists
set -eu

cd "$(dirname "$0")/.."
ROOT=$(pwd)
KUDACC_DIR="$ROOT/../kudacc"
VK_HDR_DIR=${KUDA_VK_INCLUDE:-"$ROOT/../vulkan/include"}
BUILD=${BUILD_DIR:-/tmp/kuda-vk-host-tests}
CC=${CC:-cc}
REQUIRE_GPU=${KUDA_VK_REQUIRE_GPU:-0}

for arg in "$@"; do
    case "$arg" in
        --require-gpu) REQUIRE_GPU=1 ;;
        *)
            echo "Usage: $0 [--require-gpu]" >&2
            exit 2
            ;;
    esac
done

case "$(uname)" in
    Linux) DL_LIBS="-ldl" ;;
    *)     DL_LIBS="" ;;
esac

VK_INC_ARGS=""
if [ -f "$VK_HDR_DIR/vulkan/vulkan.h" ]; then
    VK_INC_ARGS="-I$VK_HDR_DIR"
elif [ -n "${KUDA_VK_INCLUDE:-}" ]; then
    echo "ERROR: $KUDA_VK_INCLUDE/vulkan/vulkan.h not found (KUDA_VK_INCLUDE)" >&2
    exit 1
elif [ -n "${VULKAN_SDK:-}" ] && [ -f "$VULKAN_SDK/include/vulkan/vulkan.h" ]; then
    VK_INC_ARGS="-I$VULKAN_SDK/include"
elif [ -f "/opt/homebrew/include/vulkan/vulkan.h" ]; then
    VK_INC_ARGS="-I/opt/homebrew/include"
elif [ -f "/usr/local/include/vulkan/vulkan.h" ]; then
    VK_INC_ARGS="-I/usr/local/include"
fi

CFLAGS="-std=c11 -D_POSIX_C_SOURCE=200809L -DKUDA_VK -O2 -Wall -Wextra -Werror -Iinclude -Ilibs/kuda/include -Ilibs/kuda/src"
LDFLAGS=""
if [ "${KUDA_SANITIZE:-0}" = "1" ]; then
    SAN="-fsanitize=address,undefined -fno-omit-frame-pointer -g"
    CFLAGS="$CFLAGS $SAN"
    LDFLAGS="$LDFLAGS $SAN"
fi

mkdir -p "$BUILD/obj"

UNITS="api backend_sim backend_vk bsp_default cubin fatbin graph kfatbin launch mem module occupancy qmd stream vk_kuda_image"
OBJS=""
for unit in $UNITS; do
    obj="$BUILD/obj/$unit.o"
    if [ -n "$VK_INC_ARGS" ]; then
        $CC $CFLAGS "$VK_INC_ARGS" -c "libs/kuda/src/$unit.c" -o "$obj"
    else
        $CC $CFLAGS -c "libs/kuda/src/$unit.c" -o "$obj"
    fi
    OBJS="$OBJS $obj"
done

if [ -n "$VK_INC_ARGS" ]; then
    $CC $CFLAGS "$VK_INC_ARGS" tests/host/test_vk_backend.c $OBJS $LDFLAGS -lm $DL_LIBS \
        -o "$BUILD/test_vk_backend"
    $CC $CFLAGS "$VK_INC_ARGS" -Itests tests/packed_ops.c $OBJS $LDFLAGS -lm $DL_LIBS \
        -o "$BUILD/packed_ops_vk"
else
    $CC $CFLAGS tests/host/test_vk_backend.c $OBJS $LDFLAGS -lm $DL_LIBS \
        -o "$BUILD/test_vk_backend"
    $CC $CFLAGS -Itests tests/packed_ops.c $OBJS $LDFLAGS -lm $DL_LIBS \
        -o "$BUILD/packed_ops_vk"
fi

# 1. Always verify zero-device / disabled-loader fallback to CPU simulation.
KUDA_VK_DISABLE=1 "$BUILD/test_vk_backend" --expect-sim
KUDA_VK_DEVICE="__kuda_vk_nonexistent_device__" "$BUILD/test_vk_backend" --expect-sim

# 2. Probe for an active Vulkan 1.1 compute device.
if ! GPU_NAME=$("$BUILD/test_vk_backend" --probe 2>/dev/null); then
    if [ "$REQUIRE_GPU" = "1" ]; then
        echo "ERROR: no Vulkan 1.1 compute device found (--require-gpu set)" >&2
        exit 1
    fi
    echo "SKIP real-GPU Vulkan tests (no Vulkan 1.1 compute device; fallback verified)"
    exit 0
fi

# 3. Ensure kudacc + glslc are available to compile test and operator modules.
if ! command -v glslc >/dev/null 2>&1; then
    if [ "$REQUIRE_GPU" = "1" ]; then
        echo "ERROR: glslc not found in PATH (--require-gpu set)" >&2
        exit 1
    fi
    echo "SKIP real-GPU Vulkan tests (glslc not in PATH; GPU '$GPU_NAME' detected)"
    exit 0
fi

if [ ! -x "$KUDACC_DIR/bin/kudacc" ] || [ ! -x "$KUDACC_DIR/bin/kudacc-vk" ]; then
    make -C "$KUDACC_DIR" bin/kudacc bin/kudacc-vk >/dev/null
fi

(
    cd "$BUILD"
    "$KUDACC_DIR/bin/kudacc" --target vulkan -keep \
        "$ROOT/tests/host/vk_test_kernels.cu" \
        -o "$BUILD/vk_test_kernels.kfatbin" >/dev/null
    "$KUDACC_DIR/bin/kudacc-vk" \
        "$BUILD/vk_test_kernels.vk.kmeta" \
        -o "$BUILD/vk_test_kernels.kvk" >/dev/null
)

"$BUILD/test_vk_backend" \
    --kfatbin "$BUILD/vk_test_kernels.kfatbin" \
    --kvk "$BUILD/vk_test_kernels.kvk"

"$KUDACC_DIR/bin/kudacc" --target vulkan \
    --expect "$ROOT/scripts/ops_all.vk.kernels" \
    -I"$ROOT/libs/kuda/ops" \
    "$ROOT/scripts/ops_all.cu" \
    -o "$BUILD/ops_vk.kfatbin" >/dev/null

"$BUILD/packed_ops_vk" "$BUILD/ops_vk.kfatbin"
