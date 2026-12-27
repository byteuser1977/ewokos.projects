#!/bin/sh
# test_vk_backend.sh - host verification for kudacc-vk subgroup reduction
# lowering (subgroupAdd / subgroupMax / subgroupMin across ShuffleDown &
# ShuffleXor, plus immutable const-flag block_reduce) and deterministic
# bounded-parallel glslc compilation (KUDACC_VK_JOBS).
#
# Runs standalone after `make vk` (only needs glslc + python3).
# Usage: tests/test_vk_backend.sh   (from projects/kudacc)
set -eu

here=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
kudacc="$here/bin/kudacc"
vk="$here/bin/kudacc-vk"
ops="$here/../kuda/scripts/ops_all.cu"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

pass=0; fail=0
ok()  { echo "  ok:   $1"; pass=$((pass+1)); }
bad() { echo "  FAIL: $1"; fail=$((fail+1)); }

echo "== kudacc-vk parallel compilation & determinism =="
(cd "$work" && "$kudacc" --target vulkan -keep --expect "$here/../kuda/scripts/ops_all.vk.kernels" -o ops_default.kfatbin "$ops" >ops.log 2>&1)
KUDACC_VK_JOBS=1 "$vk" "$work/ops_all.vk.kmeta" -o "$work/ops_j1.kvk"
KUDACC_VK_JOBS=4 "$vk" "$work/ops_all.vk.kmeta" -o "$work/ops_j4.kvk"
"$vk" "$work/ops_all.vk.kmeta" -o "$work/ops_jauto.kvk"

if cmp -s "$work/ops_j1.kvk" "$work/ops_j4.kvk" && cmp -s "$work/ops_j1.kvk" "$work/ops_jauto.kvk"; then
    ok "KUDACC_VK_JOBS=1, 4, and auto produce byte-for-byte identical .kvk"
else
    bad "parallel .kvk output diverged from KUDACC_VK_JOBS=1"
fi

# Opt-out flags must disable all subgroup arithmetic rewrites
KUDACC_VK_NO_SUBGROUP_ADD=1 "$vk" "$work/ops_all.vk.kmeta" -o "$work/ops_noadd.kvk"
KUDACC_VK_NO_SUBGROUP_ARITH=1 "$vk" "$work/ops_all.vk.kmeta" -o "$work/ops_noarith.kvk"
if cmp -s "$work/ops_noadd.kvk" "$work/ops_noarith.kvk"; then
    ok "KUDACC_VK_NO_SUBGROUP_ADD and KUDACC_VK_NO_SUBGROUP_ARITH agree"
else
    bad "opt-out flags produced different images"
fi

# Fail-closed parallel error path (missing glslc) must exit non-zero and leave no output
rm -f "$work/fail.kvk"
if KUDACC_GLSLC="/nonexistent/glslc_missing" KUDACC_VK_JOBS=4 \
   "$vk" "$work/ops_all.vk.kmeta" -o "$work/fail.kvk" >"$work/fail.log" 2>&1; then
    bad "missing glslc should have failed"
else
    if [ ! -f "$work/fail.kvk" ] && grep -q "not found" "$work/fail.log"; then
        ok "parallel missing-glslc path fails closed with no output"
    else
        bad "missing-glslc failure diagnostic/cleanup wrong"; tail -3 "$work/fail.log"
    fi
fi

echo "== kudacc-vk synthetic positive & soundness-guard kernels =="
cat > "$work/red_tests.cu" <<'CU'
extern "C" __global__ void k_shfl_down_max(const float *a, float *out, int n)
{
    int i = threadIdx.x;
    float v = (i < n) ? a[i] : -1e30f;
    for (int s = 16; s > 0; s >>= 1)
        v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, s));
    if ((i & 31) == 0) out[i >> 5] = v;
}

extern "C" __global__ void k_shfl_down_min(const float *a, float *out, int n)
{
    int i = threadIdx.x;
    float v = (i < n) ? a[i] : 1e30f;
    for (int s = 16; s > 0; s >>= 1)
        v = fminf(v, __shfl_down_sync(0xffffffffu, v, s));
    if ((i & 31) == 0) out[i >> 5] = v;
}

extern "C" __global__ void k_shfl_xor_add(const float *a, float *out, int n)
{
    int i = threadIdx.x;
    float v = (i < n) ? a[i] : 0.0f;
    for (int s = 16; s > 0; s >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, s);
    out[i] = v;
}

extern "C" __global__ void k_shfl_xor_min(const float *a, float *out, int n)
{
    int i = threadIdx.x;
    float v = (i < n) ? a[i] : 1e30f;
    for (int s = 16; s > 0; s >>= 1)
        v = fminf(v, __shfl_xor_sync(0xffffffffu, v, s));
    out[i] = v;
}

extern "C" __global__ void k_const_flag_min(const float *a, float *out, int n)
{
    int i = threadIdx.x;
    float v = (i < n) ? a[i] : 1e30f;
    int is_min = 1;
    for (int s = 16; s != 0; s >>= 1) {
        float o = __shfl_down_sync(0xffffffffu, v, s);
        v = is_min ? fminf(v, o) : (v + o);
    }
    if ((i & 31) == 0) out[i >> 5] = v;
}

/* Negative soundness guard 1: runtime uniform flag must NOT be rewritten */
extern "C" __global__ void k_neg_runtime_flag(const float *a, float *out, int n, int is_max)
{
    int i = threadIdx.x;
    float v = (i < n) ? a[i] : 0.0f;
    for (int s = 16; s != 0; s >>= 1) {
        float o = __shfl_down_sync(0xffffffffu, v, s);
        v = is_max ? fmaxf(v, o) : (v + o);
    }
    if ((i & 31) == 0) out[i >> 5] = v;
}

/* Negative soundness guard 2: mutated flag must NOT be treated as constant */
extern "C" __global__ void k_neg_mutated_flag(const float *a, float *out, int n)
{
    int i = threadIdx.x;
    float v = (i < n) ? a[i] : 0.0f;
    int is_max = 1;
    if (i == 0) is_max = 0;
    for (int s = 16; s != 0; s >>= 1) {
        float o = __shfl_down_sync(0xffffffffu, v, s);
        v = is_max ? fmaxf(v, o) : (v + o);
    }
    if ((i & 31) == 0) out[i >> 5] = v;
}

/* Negative soundness guard 3: sub-warp (width 16) loop must NOT become subgroupAdd */
extern "C" __global__ void k_neg_subwarp_8(const float *a, float *out, int n)
{
    int i = threadIdx.x;
    float v = (i < n) ? a[i] : 0.0f;
    for (int s = 8; s > 0; s >>= 1)
        v += __shfl_down_sync(0xffffffffu, v, s);
    if ((i & 15) == 0) out[i >> 4] = v;
}
CU
(cd "$work" && "$kudacc" --target vulkan -keep -o red_tests.kfatbin "$work/red_tests.cu" >red.log 2>&1)

python3 - "$work/ops_jauto.kvk" "$work/ops_noarith.kvk" "$work/red_tests.kvk" <<'PY'
import struct, sys

# SPIR-V opcodes (Khronos SPIR-V 1.3 GroupNonUniform)
OP_FADD = 350
OP_FMIN = 355
OP_FMAX = 358

def inspect_kvk(path):
    data = open(path, 'rb').read()
    magic, ver, hbytes, kc, tot = struct.unpack_from('<5I', data, 0)
    assert magic == 0x314B564B and ver == 1, f"bad KVK1 header in {path}"
    rec_sz = 1096
    pbase = hbytes + kc * rec_sz
    out = {}
    for i in range(kc):
        off = hbytes + i * rec_sz
        name = data[off:off+128].split(b'\0', 1)[0].decode()
        spv_off, spv_len = struct.unpack_from('<2I', data, off + 144)
        words = struct.unpack_from(f'<{spv_len//4}I', data, pbase + spv_off)
        assert words[0] == 0x07230203, f"bad SPIR-V magic in {name}"
        c = {OP_FADD: 0, OP_FMIN: 0, OP_FMAX: 0}
        pos = 5
        while pos < len(words):
            w = words[pos]
            wc, op = w >> 16, w & 0xffff
            if wc == 0: break
            if op in c: c[op] += 1
            pos += wc
        out[name] = (c[OP_FADD], c[OP_FMIN], c[OP_FMAX])
    return out

fail = 0
def ck(cond, label):
    global fail
    if cond: print("  ok:   " + label)
    else:    print("  FAIL: " + label); fail += 1

ops = inspect_kvk(sys.argv[1])
noa = inspect_kvk(sys.argv[2])
red = inspect_kvk(sys.argv[3])

ck(all(v == (0, 0, 0) for v in noa.values()),
   "ops_all.cu with KUDACC_VK_NO_SUBGROUP_ARITH=1 emits 0 subgroup arith ops")
for k in ('softmax', 'attention_decode', 'attention_decode_gqa_rows'):
    ck(ops[k] == (1, 0, 1), f"ops_all.cu {k}: FAdd=1, FMax=1 (got {ops[k]})")
ck(ops['attention_decode_gqa2'] == (4, 0, 2),
   f"ops_all.cu attention_decode_gqa2: ShuffleXor + cooperative gqa_body -> FAdd=4 FMax=2 (got {ops['attention_decode_gqa2']})")
ck(ops['route_topk'] == (0, 0, 1),
   f"ops_all.cu route_topk: ShuffleDown max -> FMax=1 (got {ops['route_topk']})")
for k in ('attention_decode_gqa3', 'argmax_f32_v2', 'argmax_q6k_embed'):
    ck(ops[k] == (0, 0, 0), f"ops_all.cu {k}: sub-warp/pair untouched (got {ops[k]})")

ck(red['k_shfl_down_max'] == (0, 0, 1), f"synthetic shfl_down_max -> FMax=1 (got {red['k_shfl_down_max']})")
ck(red['k_shfl_down_min'] == (0, 1, 0), f"synthetic shfl_down_min -> FMin=1 (got {red['k_shfl_down_min']})")
ck(red['k_shfl_xor_add']  == (1, 0, 0), f"synthetic shfl_xor_add -> FAdd=1 (got {red['k_shfl_xor_add']})")
ck(red['k_shfl_xor_min']  == (0, 1, 0), f"synthetic shfl_xor_min -> FMin=1 (got {red['k_shfl_xor_min']})")
ck(red['k_const_flag_min'] == (0, 1, 0), f"synthetic const_flag_min -> FMin=1 (got {red['k_const_flag_min']})")
ck(red['k_neg_runtime_flag'] == (0, 0, 0), f"guard: runtime flag NOT rewritten (got {red['k_neg_runtime_flag']})")
ck(red['k_neg_mutated_flag'] == (0, 0, 0), f"guard: mutated flag NOT rewritten (got {red['k_neg_mutated_flag']})")
ck(red['k_neg_subwarp_8']    == (0, 0, 0), f"guard: sub-warp width 16 NOT rewritten (got {red['k_neg_subwarp_8']})")

sys.exit(1 if fail else 0)
PY

echo "== kudacc-vk backend suite: $pass shell checks passed, $fail failed =="
[ "$fail" = 0 ]
