#!/bin/sh
# test_vk_coverage.sh - positive/negative coverage-gate tests and --caps
# contract checks for the portable Vulkan 1.1 SPIR-V target (kudacc-vk).
#
# Runs standalone with `make vk` (no NVIDIA/Adreno/RISC-V toolchains needed).
# Usage: tests/test_vk_coverage.sh   (from projects/kudacc, after `make vk`)
set -eu

here=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
kudacc="$here/bin/kudacc"
src="$here/../kuda/scripts/ops_all.cu"
ledger="$here/../kuda/scripts/ops_all.vk.kernels"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

pass=0; fail=0
ok()   { echo "  ok:   $1"; pass=$((pass+1)); }
bad()  { echo "  FAIL: $1"; fail=$((fail+1)); }

# run_vk <cu> <expect-ledger|NONE> <want-exit> <label> [needle]
run_vk() {
    cu=$1; el=$2; want=$3; label=$4; needle=${5:-}
    out="$work/out.kfatbin"
    rm -f "$out"
    if [ "$el" = "NONE" ]; then
        if "$kudacc" --target vulkan -o "$out" "$cu" >"$work/log" 2>&1; then
            got=0
        else
            got=1
        fi
    else
        if "$kudacc" --target vulkan --expect "$el" -o "$out" "$cu" >"$work/log" 2>&1; then
            got=0
        else
            got=1
        fi
    fi
    if [ "$got" != "$want" ]; then
        bad "$label (exit $got, wanted $want)"; tail -3 "$work/log"; return
    fi
    if [ "$want" = 0 ] && [ ! -f "$out" ]; then
        bad "$label (no container published)"; return
    fi
    if [ "$want" = 1 ] && [ -f "$out" ]; then
        bad "$label (container published despite failure)"; return
    fi
    if [ -n "$needle" ] && ! grep -q "$needle" "$work/log"; then
        bad "$label (diagnostic missing '$needle')"; tail -3 "$work/log"; return
    fi
    ok "$label"
}

tamper() {
    python3 - "$1" "$2" "$3" "$4" <<'PY'
import sys
led, k, st, out = sys.argv[1:5]
lines = open(led).read().split('\n')
hit = 0
for i, l in enumerate(lines):
    f = l.split()
    if len(f) == 3 and f[0] == k:
        lines[i] = f'{k:32} {st:26} {st}'; hit += 1
if hit != 1:
    sys.exit(f"tamper: expected exactly one entry for {k}, found {hit}")
open(out, 'w').write('\n'.join(lines))
PY
}

echo "== vulkan coverage gate: ops_all.cu =="
run_vk "$src" "$ledger" 0 \
    "registered ops_all.vk.kernels compiles vulkan target" \
    "coverage vulkan:"

tamper "$ledger" q4k_gemv3r_rope_an emit "$work/ops_promote.kernels"
run_vk "$src" "$work/ops_promote.kernels" 1 \
    "real ledger: decline promoted to emit fails closed" \
    "q4k_gemv3r_rope_an"

run_vk "$src" NONE 1 \
    "real TU: strict default without --expect fails closed" \
    "declined by codegen"

echo "== vulkan coverage gate: tamper matrix =="
cat > "$work/mini.cu" <<'CU'
extern "C" __global__ void k_ok(const float *a, float *b, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) b[i] = a[i] + 1.0f;
}
extern "C" __global__ void k_fp64(const float *a, float *b, int n)
{
    int i = threadIdx.x;
    double s = 0.0;
    for (int j = 0; j < n; j++) s += (double)a[j];
    b[i] = (float)s;
}
extern "C" __global__ void k_decl(const unsigned int *a, unsigned int *b, int n)
{
    int i = threadIdx.x;
    __syncwarp(0xffffu);
    if (i < n) b[i] = a[i];
}
CU
cat > "$work/mini.kernels" <<'LED'
# synthetic vulkan ledger
k_ok                             emit                       emit
k_fp64                           diverge:fp64               diverge:fp64
k_decl                           decline:warp_sync          decline:warp_sync
LED

run_vk "$work/mini.cu" "$work/mini.kernels" 0 \
    "synthetic mirrored ledger passes" \
    "coverage vulkan: 1 emitted, 1 divergent (not supported), 1 registered declines"

tamper "$work/mini.kernels" k_ok decline:warp_sync "$work/m_demote.kernels"
run_vk "$work/mini.cu" "$work/m_demote.kernels" 1 \
    "emitted kernel marked decline fails" "ledger stale"

tamper "$work/mini.kernels" k_decl decline:ssbo_abi "$work/m_reason.kernels"
run_vk "$work/mini.cu" "$work/m_reason.kernels" 1 \
    "wrong decline feature fails" "ledger says"

tamper "$work/mini.kernels" k_decl diverge:fp64 "$work/m_diverge.kernels"
run_vk "$work/mini.cu" "$work/m_diverge.kernels" 1 \
    "diverge on non-emitted kernel fails" "declined by codegen"

grep -v '^k_ok ' "$work/mini.kernels" > "$work/m_unreg.kernels"
run_vk "$work/mini.cu" "$work/m_unreg.kernels" 1 \
    "unregistered kernel fails" "not registered"

cp "$work/mini.kernels" "$work/m_ghost.kernels"
echo "no_such_kernel                   emit                       emit" \
    >> "$work/m_ghost.kernels"
run_vk "$work/mini.cu" "$work/m_ghost.kernels" 1 \
    "ghost ledger entry fails" "not a __global__"

echo "== vulkan declared narrowing, features & per-target ownership =="
cat > "$work/clean.cu" <<'CU'
extern "C" __global__ void plain(const float *x, float *y, int n)
{
    int i = threadIdx.x;
    if (i < n) y[i] = x[i] * 2.0f;
}
CU
if "$kudacc" --target vulkan -o "$work/clean.kfatbin" "$work/clean.cu" \
    >"$work/clog" 2>&1 && ! grep -q "narrowed" "$work/clog"; then
    ok "clean 32-bit kernel compiles without --expect and declares no narrowing"
else
    bad "clean 32-bit kernel failed or declared spurious narrowing"; tail -3 "$work/clog"
fi

cat > "$work/narrow.cu" <<'CU'
extern "C" __global__ void narrow_k(const float *x, float *y, int cols, int row)
{
    const float *xr = x + (size_t)row * cols;
    double s = (double)xr[threadIdx.x];
    y[threadIdx.x] = (float)s;
}
CU
if "$kudacc" --target vulkan -o "$work/narrow.kfatbin" "$work/narrow.cu" \
    >"$work/nlog" 2>&1 && grep -q "narrowed int64" "$work/nlog" &&
   grep -q "narrowed.*fp64" "$work/nlog"; then
    ok "vulkan compiles size_t/double and declares int64+fp64 narrowing"
else
    bad "vulkan must declare int64+fp64 narrowing"; tail -3 "$work/nlog"
fi

cat > "$work/feats.cu" <<'CU'
extern "C" __global__ void fence_atom(const int *x, int *h, int *q, int n)
{
    int t = threadIdx.x;
    if (t < n) {
        atomicAdd(&h[x[t]], 1);
        __threadfence();
        q[t] = h[t];
    }
}
CU
run_vk "$work/feats.cu" NONE 0 \
    "integer atomicAdd + __threadfence emit cleanly on vulkan"

cat > "$work/prmt_dp4a.cu" <<'CU'
extern "C" __global__ void prmt_dp4a_k(const unsigned int *a, const int *b,
                                       int *out, unsigned int *uout, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        unsigned int p = __byte_perm(a[i], a[i] ^ 0x80402010u, 0x9420u);
        int s = __dp4a((int)p, b[i], 7);
        s = __dp4a(p, b[i], s);
        s = __dp4a(b[i], p, s);
        char4 c4 = make_char4(1, -2, 3, -4);
        uchar4 u4 = make_uchar4(5, 6, 7, 8);
        s = __dp4a(c4, u4, s);
        out[i] = s;
        uout[i] = __dp4a(p, a[i], 3u);
    }
}
CU
run_vk "$work/prmt_dp4a.cu" NONE 0 \
    "__byte_perm + __dp4a (ss/uu/su/us/char4/uchar4) emit cleanly on vulkan"

cat > "$work/imma_only.cu" <<'CU'
extern "C" __global__ void imma_only(unsigned int *out)
{
    unsigned int d0, d1, d2, d3;
    asm volatile("mma.sync.aligned.m16n8k64.row.col.s32.u4.s4.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(0u), "r"(0u), "r"(0u), "r"(0u), "r"(0u), "r"(0u), "r"(0u));
    out[threadIdx.x] = d0 + d1 + d2 + d3;
}
CU
run_vk "$work/imma_only.cu" NONE 1 \
    "mma.sync without __byte_perm declines cleanly as inline_ptx on vulkan" \
    "mma.sync not lowerable"

cat > "$work/div.cu" <<'CU'
extern "C" __global__ void div_shfl(const float *a, float *c, int n)
{
    int i = threadIdx.x;
    float v = a[i];
    if (i < n) { v += __shfl_down_sync(0xffffffffu, v, 1); }
    c[i] = v;
}
CU
run_vk "$work/div.cu" NONE 1 \
    "divergent shuffle declines by default on vulkan" \
    "shuffle in divergent flow"
if KUDACC_DIV_SHFL=1 "$kudacc" --target vulkan -o "$work/div1.kfatbin" \
    "$work/div.cu" >"$work/dlog1" 2>&1 &&
   grep -q "lane-divergent flow" "$work/dlog1"; then
    ok "KUDACC_DIV_SHFL=1 enables divergent shuffle on vulkan with declaration"
else
    bad "KUDACC_DIV_SHFL=1 failed on vulkan"; tail -3 "$work/dlog1"
fi

mkdir -p "$work/own"
(cd "$work/own" && "$kudacc" --target vulkan -keep -o clean.kfatbin "$work/clean.cu" >log 2>&1)
if [ -f "$work/own/clean.vk.kmeta" ] && [ -f "$work/own/clean.vkreport" ] &&
   [ -f "$work/own/clean.kvk" ] &&
   [ ! -f "$work/own/clean.nv.kmeta" ] && [ ! -f "$work/own/clean.qc.kmeta" ]; then
    ok "vulkan build owns only .vk.kmeta / .vkreport / .kvk intermediates"
else
    bad "vulkan intermediate ownership mismatch"; ls "$work/own"
fi

echo "== vulkan --caps contract =="
"$kudacc" --target vulkan --caps > "$work/vk_caps.json" 2>/dev/null
python3 - "$here" "$work/vk_caps.json" "$work/own/plain.glsl" <<'PY'
import json, os, re, subprocess, sys
here, caps_path, glsl_path = sys.argv[1:4]
lines = [l for l in open(caps_path) if l.strip()]
fail = 0
def ck(cond, label):
    global fail
    if cond: print("  ok:   " + label)
    else:    print("  FAIL: " + label); fail += 1

ck(len(lines) == 1, "kudacc --target vulkan --caps emits one JSON object")
o = json.loads(lines[0])
hdr = open(here + '/src/kmeta.h').read()
def const(name):
    m = re.search(r'#define\s+' + name + r'\s+(0x[0-9a-fA-F]+|\d+)u?', hdr)
    return int(m.group(1), 0)

ck(o['kcaps_version'] == 1, "vulkan: kcaps_version == 1")
ck(o['target'] == 'vulkan' and o['arch'] == 'spirv1.3' and
   o['backend'] == 'kudacc-vk' and o['container'] == 'kvk',
   "vulkan: identity fields match spirv1.3/kvk")
ck('hardware_profile' not in o, "vulkan: no NVIDIA hardware_profile leakage")
ck(o['layout']['pointer_bytes'] == 8 and
   o['layout']['param_base'] == const('KMETA_PARAM_BASE') and
   o['layout']['max_params'] == const('KMETA_MAX_PARAMS') and
   o['layout']['max_ssbo'] == const('KMETA_MAX_SSBO') and
   o['layout']['cb0_bytes'] == 0,
   "vulkan: layout ABI matches kmeta.h")
ck(o['resources']['warp_lanes'] == 32 and o['resources']['subgroup_lanes'] == 0,
   "vulkan: warp_lanes=32, subgroup_lanes=0 (device-dependent)")
feats = o['features']
ck(len(feats) >= 18 and
   all(set(s) == {'hw', 'compiler', 'runtime', 'tested'} for s in feats.values()),
   "vulkan: feature table carries full four-dimensional vocabulary")
for name, s in feats.items():
    if s['compiler'] and not s['hw']:
        ck(False, f"vulkan: {name} claims compiler without hw")
    if s['tested'] and not (s['compiler'] and s['runtime']):
        ck(False, f"vulkan: {name} claims tested without compiler+runtime")
for name in ('atomics', 'threadfence', 'warp_shuffle'):
    s = feats[name]
    ck(s['hw'] == 1 and s['compiler'] == 1 and s['tested'] == 0,
       f"vulkan: {name} declared compiler-emitted, untested without device CI")
ck(feats['divergent_shuffle']['compiler'] == 0,
   "vulkan: divergent_shuffle.compiler == 0 by default")
env1 = dict(os.environ)
env1['KUDACC_DIV_SHFL'] = '1'
o1 = json.loads(subprocess.check_output(
    [here + '/bin/kudacc', '--target', 'vulkan', '--caps'],
    env=env1, text=True))
ck(o1['features']['divergent_shuffle']['compiler'] == 1,
   "vulkan: KUDACC_DIV_SHFL=1 flips divergent_shuffle.compiler to 1")
prof = o['language']['glsl_profile']
ver = re.sub(r'^#version ', '', open(glsl_path).readline().strip())
ck(prof == '320 es' and ver == prof,
   f"vulkan: glsl_profile ({prof}) matches emitted #version ({ver})")
proc = subprocess.run([here + '/bin/kudacc', '--target', 'vulkan', '--hardware-profile'],
                      capture_output=True, text=True)
ck(proc.returncode != 0 and not proc.stdout,
   "vulkan: --hardware-profile rejected cleanly")
sys.exit(1 if fail else 0)
PY

echo "== vulkan coverage & kcaps suite: $pass shell checks passed, $fail failed =="
[ "$fail" = 0 ]
