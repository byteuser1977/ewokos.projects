#!/bin/sh
# Build /bin/osjs-session for EwokOS AArch64.
# Pipeline mirrors projects/nshdesk/scripts/build-nsh-native.sh:
#   1. cargo build aarch64-unknown-linux-musl staticlib (panic=abort)
#   2. redefine musl ABI symbols to __musl_*
#   3. compile main_entry.c, musl_shim.c, osjs_bridge.c
#   4. link with ewok_rust.ld against libdesk.a/libdui.a and SDK libs
#   5. audit `svc` instructions and strip
set -eu

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [ -n "${EWOKOS_DIR:-}" ]; then
    EWOKOS_DIR="$EWOKOS_DIR"
elif [ -d "$ROOT/../../system/basic" ] || [ -d "$ROOT/../../kernel" ]; then
    EWOKOS_DIR="$(cd "$ROOT/../.." && pwd)"
else
    EWOKOS_DIR="$ROOT/../ewokos"
fi
EWOK_SDK="${EWOKOS_SDK:-$EWOKOS_DIR/system/build_aarch64/virt}"
if [ -z "${EWOK_TC:-}" ]; then
    CC_PATH="$(command -v aarch64-none-elf-gcc 2>/dev/null || true)"
    if [ -n "$CC_PATH" ]; then
        EWOK_TC="$(dirname "$CC_PATH")"
    fi
fi
if [ -z "${EWOK_TC:-}" ] || [ ! -x "$EWOK_TC/aarch64-none-elf-gcc" ]; then
    echo "error: aarch64-none-elf-gcc not found. Add toolchain bin/ to PATH or set EWOK_TC=..." >&2
    exit 1
fi
if [ ! -d "$EWOK_SDK/include" ]; then
    echo "error: EwokOS SDK not found at $EWOK_SDK. Set EWOKOS_SDK=..." >&2
    exit 1
fi
if [ ! -f "$EWOK_SDK/lib/libdesk.a" ] || [ ! -f "$EWOK_SDK/lib/libdui.a" ]; then
    echo "error: libdesk.a/libdui.a missing in $EWOK_SDK/lib. Build nshdesk first (make projs nshdesk)." >&2
    exit 1
fi

EWOK_SDK="$(cd "$EWOK_SDK" && pwd)"
EWOK_TC="$(cd "$EWOK_TC" && pwd)"
EWOK_TC_ROOT="$(cd "$EWOK_TC/.." && pwd)"

EWOK_CC="$EWOK_TC/aarch64-none-elf-gcc"
EWOK_AR="$EWOK_TC/aarch64-none-elf-ar"
EWOK_LD="$EWOK_TC/aarch64-none-elf-ld"
EWOK_OBJCOPY="$EWOK_TC/aarch64-none-elf-objcopy"
EWOK_OBJDUMP="$EWOK_TC/aarch64-none-elf-objdump"
EWOK_STRIP="$EWOK_TC/aarch64-none-elf-strip"

GCC_INC="$("$EWOK_CC" -print-file-name=include)"
NEWLIB_INC="$EWOK_TC_ROOT/aarch64-none-elf/include"
LIBGCC="$("$EWOK_CC" -print-libgcc-file-name)"
ABI_DIR="$ROOT/platform/ewokos"
COMPAT_H="$ABI_DIR/ewok_compat.h"

OUT_DIR="${EWOK_OUT:-$ROOT/build/ewokos/aarch64}"
BOARD_BSP_LIBS="${BOARD_BSP_LIBS:--lbsp -larch_virt}"
OBJ_DIR="$OUT_DIR/obj/osjs-rs"
mkdir -p "$OBJ_DIR"

echo "[osjs-rs] cargo build --release --target aarch64-unknown-linux-musl -p osjs-session --lib"
CC_aarch64_unknown_linux_musl="$EWOK_CC" \
AR_aarch64_unknown_linux_musl="$EWOK_AR" \
CFLAGS_aarch64_unknown_linux_musl="-march=armv8-a -I$EWOK_SDK/include -D__ewokos__=1 -mno-outline-atomics -include $COMPAT_H" \
BINDGEN_EXTRA_CLANG_ARGS="--target=aarch64-unknown-linux-musl -I$EWOK_SDK/include -isystem $GCC_INC -isystem $NEWLIB_INC -D__ewokos__=1" \
RUSTFLAGS="-C linker-flavor=ld.lld -C link-arg=--unresolved-symbols=ignore-all -C link-arg=--allow-shlib-undefined -C target-feature=-crt-static -C panic=abort -C relocation-model=pic --cfg rustix_use_libc" \
cargo build --release --target aarch64-unknown-linux-musl -p osjs-session --lib

RUST_LIB="$ROOT/target/aarch64-unknown-linux-musl/release/libosjs_session.a"
if [ ! -f "$RUST_LIB" ]; then
    echo "error: staticlib not found: $RUST_LIB" >&2
    exit 1
fi

echo "[osjs-rs] redefining musl ABI symbols"
"$EWOK_OBJCOPY" --strip-debug \
    --redefine-syms="$ABI_DIR/musl_redefine.syms" \
    "$RUST_LIB" \
    "$OUT_DIR/libosjs_session_ewok.a"

echo "[osjs-rs] compiling platform/ewokos/*.c"
for f in main_entry musl_shim osjs_bridge; do
    "$EWOK_CC" \
        -march=armv8-a -Wall -Wextra -fPIC \
        -fno-builtin-memcpy -fno-builtin-memmove -fno-builtin-memset \
        -Wno-unused-parameter -mno-outline-atomics -std=gnu11 \
        -D__ewokos__=1 -DARCH_BOOST -O3 \
        -I"$EWOK_SDK/include" \
        -I"$EWOK_SDK/include/desk" \
        -I"$EWOK_SDK/include/dui" \
        -I"$ROOT/../nshdesk/libs/protocol/include" \
        -I"$ROOT/../nshdesk/libs/protocol/include/desk" \
        -I"$ROOT/../nshdesk/libs/libdesk/include" \
        -I"$ROOT/../nshdesk/libs/libdui/include" \
        -c "$ABI_DIR/$f.c" \
        -o "$OBJ_DIR/$f.o"
done

echo "[osjs-rs] linking $OUT_DIR/osjs-session"
"$EWOK_LD" -T "$ABI_DIR/ewok_rust.ld" --gc-sections \
    "$OBJ_DIR/main_entry.o" \
    "$OBJ_DIR/musl_shim.o" \
    "$OBJ_DIR/osjs_bridge.o" \
    "$OUT_DIR/libosjs_session_ewok.a" \
    "$EWOK_SDK/lib/libdesk.a" \
    "$EWOK_SDK/lib/libdui.a" \
    -L"$EWOK_SDK/lib" \
    -lwolfssl -lsocket -ldisplayman -ldisplay -lgraph -lfont -lfreetype -liconbuf \
    -lg2dclient -lpng -ljpeg -lgif -ltga -lsvg -lz -lopenlibm -lkeyb -lmouse \
    $BOARD_BSP_LIBS -ltinyjson \
    --start-group -lewoksys -lc -lgloss -lopenlibm "$LIBGCC" --end-group \
    -o "$OUT_DIR/osjs-session.unstripped"

sh "$ROOT/scripts/check-svc.sh" "$OUT_DIR/osjs-session.unstripped" "$EWOK_OBJDUMP"
cp "$OUT_DIR/osjs-session.unstripped" "$OUT_DIR/osjs-session"
"$EWOK_STRIP" --strip-all "$OUT_DIR/osjs-session"
ls -lh "$OUT_DIR/osjs-session"
