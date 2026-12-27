#!/bin/sh
# test_vk_macro.sh - regression checks for -DKUDACC_VK macro isolation and
# warp-shuffle / shared-memory path selection on --target vulkan.
#
# Verifies:
#   1. `kudacc --target vulkan -E` defines KUDACC_VK and KUDACC_PORTABLE
#      (without KUDACC_QC or KUDACC_RV), while other targets do not define
#      KUDACC_VK.
#   2. Negative control: `--target raspi5 -E` still selects the V3D scalar
#      fallbacks (no __shfl_down_sync in gemv, rmsnorm, q8_0_gemv, or
#      gqa_body).
#   3. Positive control: the compiled Vulkan KVK1 image and kept GLSL shaders
#      for ops_all.cu emit warp-shuffle / shared-memory bodies for gemv,
#      rmsnorm, q8_0_gemv, attention_decode_gqa, and attention_decode_gqa_sc.
#
# Usage: tests/test_vk_macro.sh [vk-check-dir]   (from projects/kudacc)
set -eu

here=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
vkdir="${1:-$here/bin/vk-check}"
opsdir="$here/../kuda/libs/kuda/ops"

tmp=$(mktemp -d /tmp/test_vk_macro.XXXXXX)
trap 'rm -rf "$tmp"' EXIT

cat > "$tmp/probe.cu" <<'EOF'
#ifdef KUDACC_VK
TAG_VK_ON
#else
TAG_VK_OFF
#endif
#ifdef KUDACC_PORTABLE
TAG_PORTABLE_ON
#else
TAG_PORTABLE_OFF
#endif
#ifdef KUDACC_QC
TAG_QC_ON
#else
TAG_QC_OFF
#endif
#ifdef KUDACC_RV
TAG_RV_ON
#else
TAG_RV_OFF
#endif
EOF

python3 - "$here" "$vkdir" "$opsdir" "$tmp" <<'PY'
import os, re, subprocess, sys

here, vkdir, opsdir, tmp = sys.argv[1:5]
kudacc = os.path.join(here, "bin", "kudacc")
verify_vk = os.path.join(here, "bin", "verify_vk")
probe = os.path.join(tmp, "probe.cu")

fail = 0
def ck(cond, label):
    global fail
    if cond:
        print("  ok:   " + label)
    else:
        print("  FAIL: " + label)
        fail += 1

def pp(target, path, extra=()):
    cmd = [kudacc, "--target", target, "-E", *extra, path]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        ck(False, f"{target} -E {os.path.basename(path)} failed: {p.stderr.strip()}")
        return ""
    return p.stdout

# 1. Target macro isolation matrix
matrix = [
    ("vulkan",      {"TAG_VK_ON",  "TAG_PORTABLE_ON", "TAG_QC_OFF", "TAG_RV_OFF"}),
    ("raspi5",      {"TAG_VK_OFF", "TAG_PORTABLE_ON", "TAG_QC_OFF", "TAG_RV_OFF"}),
    ("orin.nano",   {"TAG_VK_OFF", "TAG_PORTABLE_ON", "TAG_QC_OFF", "TAG_RV_OFF"}),
    ("qcom8gen3",   {"TAG_VK_OFF", "TAG_PORTABLE_ON", "TAG_QC_ON",  "TAG_RV_OFF"}),
    ("riscv64",     {"TAG_VK_OFF", "TAG_PORTABLE_ON", "TAG_QC_OFF", "TAG_RV_ON"}),
    ("spacemit.k3", {"TAG_VK_OFF", "TAG_PORTABLE_ON", "TAG_QC_OFF", "TAG_RV_ON"}),
]
for tgt, want in matrix:
    out = pp(tgt, probe)
    tokens = set(re.findall(r"TAG_[A-Z_]+", out))
    ck(tokens == want, f"macro matrix --target {tgt}: {sorted(tokens)}")

# 2. Negative control: raspi5 (V3D) keeps scalar portable fallbacks
for cu, must_have, must_not in [
    ("gemv.cu",      "v3d_grid_stride", "__shfl_down_sync"),
    ("rmsnorm.cu",   "v3d_grid_stride", "rms_block_sum"),
    ("q8_0_gemv.cu", "q8_0_row_dot",    "__shfl_down_sync"),
    ("q6k_gemv.cu",  "q6k_row_dot",     "q6k_vk_gemv_body"),
    ("q4k_gemv.cu",  "q4k_row_dot",     "q4k_gemv3p"),
]:
    out = pp("raspi5", os.path.join(opsdir, cu), ("-I" + opsdir,))
    ck(must_have in out and must_not not in out,
       f"raspi5 negative control {cu}: keeps {must_have}, avoids {must_not}")

# For attention_decode_gqa.cu, extract gqa_body() and check V3D still uses scalar loop
gqa_pp_v3d = pp("raspi5", os.path.join(opsdir, "attention_decode_gqa.cu"), ("-I" + opsdir,))
m_v3d = re.search(r"static void gqa_body\([^)]*\)\s*\{(.*?)\n\}", gqa_pp_v3d, re.S)
ck(m_v3d is not None and "gqa_head_scalar" in m_v3d.group(1) and "gqa_block_per_head" not in m_v3d.group(1),
   "raspi5 negative control attention_decode_gqa.cu: gqa_body keeps scalar loop")

# 3. Positive control: compiled Vulkan KVK1 metadata + kept GLSL shaders
kvk = os.path.join(vkdir, "ops_all.kvk")
kmeta = os.path.join(vkdir, "ops_all.vk.kmeta")
p = subprocess.run([verify_vk, kvk, kmeta], capture_output=True, text=True)
ck(p.returncode == 0, "verify_vk exits 0 on ops_all.kvk")

meta = {}
pat = re.compile(r"^\s+(\S+)\s+ssbo=(\d+)\s+scalars=\s*(\d+)\s+pc=\s*(\d+)B\s+local=(\S+)\s+smem=\s*(\d+)B\s+shfl=(\d+)\s+spv=\s*(\d+)B")
for line in p.stdout.splitlines():
    m = pat.match(line)
    if m:
        meta[m.group(1)] = {
            "smem": int(m.group(6)),
            "shfl": int(m.group(7)),
            "spv":  int(m.group(8)),
        }

expected_vk = [
    # (kernel, need_shfl, min_smem, glsl_tokens)
    ("gemv",                    1,     0, ["subgroupShuffleDown", "vec4"]),
    ("rmsnorm",                 1,   128, ["subgroupShuffleDown", "shared float"]),
    ("q8_0_gemv",               1,     0, ["subgroupShuffleDown"]),
    ("attention_decode_gqa",    1, 12000, ["subgroupShuffleDown", "shared float"]),
    ("attention_decode_gqa_sc", 1, 12000, ["subgroupShuffleDown", "shared float"]),
    # Regression guard for already-working and newly unlocked shuffle kernels
    ("q4k_gemv",                1,     0, ["subgroupShuffleDown", "uvec4"]),
    ("q4k_gemv3p",              1,     0, ["subgroupShuffleDown", "uvec4"]),
    ("q6k_gemv",                1,     0, ["subgroupShuffleDown"]),
    ("q6k_gemvw",               1,     0, ["subgroupShuffleDown"]),
    ("q5k_gemv",                1,     0, ["subgroupShuffleDown"]),
]

for name, need_shfl, min_smem, glsl_toks in expected_vk:
    rec = meta.get(name)
    ck(rec is not None, f"vk image contains {name}")
    if not rec:
        continue
    ck(rec["shfl"] == need_shfl and rec["smem"] >= min_smem,
       f"vk metadata {name}: shfl={rec['shfl']} (want {need_shfl}), smem={rec['smem']}B (>= {min_smem}B)")
    gpath = os.path.join(vkdir, name + ".glsl")
    if os.path.exists(gpath):
        gsrc = open(gpath).read()
        for tok in glsl_toks:
            ck(tok in gsrc, f"vk glsl {name}.glsl contains '{tok}'")
    else:
        ck(False, f"vk glsl {name}.glsl present in {vkdir}")

# Also verify q8_0_row uses element-parallel K-thread body (not 32-iter block loop)
q8row_glsl = os.path.join(vkdir, "q8_0_row.glsl")
if os.path.exists(q8row_glsl):
    gsrc = open(q8row_glsl).read()
    ck("for (" not in gsrc, "vk glsl q8_0_row.glsl uses K-thread element-parallel body")
else:
    ck(False, "vk glsl q8_0_row.glsl present")

if fail:
    print(f"test_vk_macro: {fail} FAILURE(S)")
    sys.exit(1)
print("test_vk_macro: ALL PASSED")
PY
