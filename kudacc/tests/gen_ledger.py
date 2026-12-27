#!/usr/bin/env python3
"""gen_ledger.py - build an expected-kernel ledger from stage evidence.

The ledger must never be hand-written: it is derived from what the pipeline
actually did, so it cannot silently drift from the compiler.

Usage:
  gen_ledger.py <workdir> <targets: nv|nv,qc> <out.kernels> [--mirror] [--header line ...]

<workdir> must contain a -keep run of kudacc on the TU: ops_all.<t>.i,
ops_all.<t>.kmeta, ops_all.<t>report and err.log (driver stderr).  Run kudacc
with the SAME macro environment the ledger is meant to describe.  Each GPU
target preprocesses its own TU (KUDACC_QC gates the cooperative bodies), so
the kernel universe is the union of the targets' TUs and a kernel gated out
of one target is registered decline:preprocess for it.
"""
import re
import struct
import sys

NAME_MAX = 128
# kmeta_kernel: name[128] + local_size[3] + shared + glsl_offset + glsl_bytes
# + 9 uint16 + pointer_ordinals[KMETA_MAX_SSBO] + params[32]*10 uint16.
# The struct's largest member is uint32, so the compiler pads the tail to a
# 4-byte boundary; the raw field sum is not the stride.
def record_size(max_ssbo):
    raw = 128 + 12 + 4 + 4 + 4 + 18 + 2 * max_ssbo + 32 * 20
    return (raw + 3) & ~3


def scan_kernels(src):
    names = []
    for m in re.finditer(r'__global__', src):
        t = src[m.end():m.end() + 400]
        t = re.sub(r'__launch_bounds__\s*\([^)]*\)', '', t)
        t = re.sub(r'__attribute__\s*\(\([^)]*\)\)', '', t)
        mm = re.match(r'\s*(?:void\s+)?([A-Za-z_]\w*)\s*\(', t)
        if mm:
            names.append(mm.group(1))
    return names


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    work, targets, out = sys.argv[1], sys.argv[2].split(','), sys.argv[3]
    rest = sys.argv[4:]
    mirror = '--mirror' in rest
    hdr = [rest[i + 1] for i, a in enumerate(rest) if a == '--header']

    src_names = {}
    names = []
    for t in targets:
        s = scan_kernels(open(work + '/ops_all.%s.i' % t).read())
        src_names[t] = set(s)
        for nm in s:
            if nm not in names:
                names.append(nm)

    # codegen declines are per target too: the prmt gate is target-specific, so
    # the same kernel can decline for warp_shuffle on nv and inline_ptx on qc.
    # Keying by name alone let the last target's reason overwrite the first's.
    tag_name = {'nv': 'orin.nano', 'qc': 'qcom8gen3', 'v3d': 'raspi5', 'vk': 'vulkan'}
    cg = {}
    for line in open(work + '/err.log'):
        m = re.search(r': (\S+): decline (\w+): (\S+): ', line)
        if m:
            cg[(m.group(1), m.group(3))] = m.group(2)

    # kernels the frontend dropped are attributed by review, not guessed
    kfe = {'tiled_gemm': 'aggregate_ptr', 'tf32rate_gemm': 'aggregate_ptr',
           'wmma_gemm': 'dynamic_shared'}
    # emitted but measured numerically divergent for a declared reason.
    # '*' applies to every target; a target key overrides it.  route_topk is
    # bit-exact on nv, which carries double natively, but still diverges on qc
    # and vk, where the declared fp64 narrowing applies.
    diverge = {'route_topk': {'qc': 'fp64', 'vk': 'fp64'},
               'idx_scores': {'*': 'fp64'},
               'q4k_gemv3r_rope_an': {'*': 'fp_residual'},
               'q4k_gemv3r_rope_an_2560': {'*': 'fp_residual'},
               'q4q6k_gemv3r_rope_an': {'*': 'fp_residual'},
               'q4q6k_gemv3r_rope_an_2560': {'*': 'fp_residual'}}

    max_ssbo = int(re.search(r'#define\s+KMETA_MAX_SSBO\s+(\d+)',
                   open(__file__.rsplit('/', 2)[0] + '/src/kmeta.h').read()
                   ).group(1))
    rs = record_size(max_ssbo)

    per = {}
    for t in targets:
        sc = open(work + '/ops_all.%s.kmeta' % t, 'rb').read()
        kc = struct.unpack_from('<I', sc, 12)[0]
        side = {sc[32 + i * rs:32 + i * rs + NAME_MAX].split(b'\0')[0].decode()
                for i in range(kc)}
        rep = {}
        for line in open(work + '/ops_all.%sreport' % t):
            f = line.split(None, 3)
            rep[f[1]] = (f[0], f[2] if f[0] == 'decline' else None)
        per[t] = (side, rep)
        # a stale record_size misaligns every name after the first; fail loudly
        # instead of reporting the kernels as unattributed
        drift = [n for n in side if not n or n not in rep]
        if drift:
            sys.exit('%s: kmeta record layout drift (rs=%d): %s'
                     % (t, rs, drift[:4]))

    lines = ['# ' + h for h in hdr] + ['']
    cnt = {t: [0, 0, 0] for t in targets}
    for nm in names:
        cols = []
        for t in targets:
            side, rep = per[t]
            if nm not in src_names[t]:
                # macro-gated out of this target's own preprocessed TU
                st = 'decline:preprocess'
            elif nm in side:
                r = rep.get(nm)
                st = 'emit' if r and r[0] == 'emit' else 'decline:' + r[1]
                dv = diverge.get(nm)
                if st == 'emit' and dv:
                    feat = dv.get(t, dv.get('*'))
                    if feat:
                        st = 'diverge:' + feat
            elif (tag_name.get(t, t), nm) in cg:
                st = 'decline:' + cg[(tag_name.get(t, t), nm)]
            elif nm in kfe:
                st = 'decline:' + kfe[nm]
            else:
                sys.exit('unattributed kernel: ' + nm)
            cols.append(st)
            cnt[t][0 if st == 'emit' else
                   (1 if st.startswith('diverge') else 2)] += 1
        if mirror:
            # the manifest always has both target columns; a single-target
            # run mirrors its result into the other column
            cols = [cols[0], cols[0]]
        lines.append('%-32s ' % nm + ' '.join(
            '%-26s' % c if i < len(cols) - 1 else c
            for i, c in enumerate(cols)))
    open(out, 'w').write('\n'.join(lines) + '\n')
    print('%s: %d kernels %s' % (out, len(names),
          {t: dict(zip(('emit', 'diverge', 'decline'), cnt[t])) for t in targets}))


if __name__ == '__main__':
    main()