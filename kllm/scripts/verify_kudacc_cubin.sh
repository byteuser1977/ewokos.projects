#!/bin/sh
# Build kllm_ops_all.cu with kudacc and validate the sm_87 cubin, sidecar
# metadata contract and kernel coverage ledger in a temporary directory.
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
proj="$here/../.."
kudacc="${KUDACC:-$proj/kudacc/bin/kudacc}"
src="$here/../src/backend/kuda/kllm_ops_all.cu"
expect="$here/../src/backend/kuda/kllm_ops.tensor.kernels"

if [ ! -x "$kudacc" ]; then
    echo "verify_kudacc_cubin: kudacc not found at $kudacc (run make -C projects/kudacc)" >&2
    exit 1
fi
tmp=$(mktemp -d "${TMPDIR:-/tmp}/kllm-verify.XXXXXX")
trap 'rm -rf "$tmp"' EXIT INT TERM
(
    cd "$tmp"
    KUDACC_TENSOR=1 KUDACC_DIV_SHFL=1 "$kudacc" --target orin.nano -keep \
        --expect "$expect" \
        -I "$proj/kllm/include" -I "$proj/kudacc/include" \
        -I "$proj/kuda/libs/kuda/ops" \
        -o kllm_ops.kfatbin "$src"
)
bin=$(dirname "$kudacc")
"$bin/verify_kmeta" "$tmp/kllm_ops_all.nv.kmeta"
"$bin/verify_multi" "$tmp/kllm_ops_all.cubin" \
    "$tmp/kllm_ops_all.nv.kmeta" "$tmp/kllm_ops_all.nvreport"
