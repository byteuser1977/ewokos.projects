#!/bin/sh
# Compile kllm_ops.cubin for Orin Nano (sm_87).
# Prefers the in-house kudacc CUDA device compiler when built; otherwise falls
# back to NVIDIA nvcc (directly or through OrbStack on macOS).
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
src="$here/src/backend/kuda/kllm_ops_all.cu"
out="$here/kllm_ops.cubin"
expect="$here/src/backend/kuda/kllm_ops.tensor.kernels"
kudacc="${KUDACC:-$here/../kudacc/bin/kudacc}"

if [ "${USE_NVCC:-0}" != "1" ] && [ -x "$kudacc" ]; then
    tmp=$(mktemp -d "${TMPDIR:-/tmp}/kllm-cubin.XXXXXX")
    trap 'rm -rf "$tmp"' EXIT INT TERM
    (cd "$tmp" && KUDACC_TENSOR=1 KUDACC_DIV_SHFL=1 "$kudacc" -cubin \
        --target orin.nano --expect "$expect" \
        -I "$here/include" -I "$here/../kudacc/include" \
        -I "$here/../kuda/libs/kuda/ops" \
        -o "$out" "$src")
    echo "wrote $out (kudacc)"
    exit 0
fi

nvcc=${NVCC:-nvcc}
if [ ! -x "$nvcc" ]; then
    echo "build_cubins: nvcc not found at $nvcc (set NVCC=... or build projects/kudacc)" >&2
    exit 1
fi
if [ "$(uname -s)" = "Darwin" ] && [ -x /usr/local/bin/orb ]; then
    orb -m "${ORB_MACHINE:-debian}" bash -lc \
        "'$nvcc' -arch=sm_87 -cubin -I '$here/include' -o '$out' '$src'"
else
    "$nvcc" -arch=sm_87 -cubin -I "$here/include" -I "$here/../kuda/libs/kuda/ops" -o "$out" "$src"
fi
echo "wrote $out (nvcc)"
