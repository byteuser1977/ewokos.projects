#!/bin/sh
# Audit that the linked ELF only contains EwokOS's native syscall svc sites.
set -eu
ELF="${1:?usage: check-svc.sh <elf> [objdump]}"
OBJDUMP="${2:-aarch64-none-elf-objdump}"
if [ ! -f "$ELF" ]; then
    echo "error: $ELF not found" >&2
    exit 1
fi
COUNT="$("$OBJDUMP" -d "$ELF" | grep -cE '\bsvc\b' || true)"
echo "[osjs-rs] total svc instructions: $COUNT (expected <= 8; EwokOS syscall0..3 only)"
if [ "$COUNT" -gt 8 ]; then
    echo "ERROR: unexpected Linux svc instructions detected in $ELF" >&2
    "$OBJDUMP" -d "$ELF" | grep -B2 -E '\bsvc\b' | head -n 30 >&2
    exit 1
fi
