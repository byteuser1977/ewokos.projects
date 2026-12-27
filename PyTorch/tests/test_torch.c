/*
 * test_torch.c - known-value selftest for the torch subset C core.
 * Runs on the host against the KUDA CPU sim backend (scripts/
 * run_host_selftest.sh) and on EwokOS against whichever backend is present.
 * Every KUDA-dispatched op is also compared against the CPU path.
 */
#include "torch_internal.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#ifndef M_E
#define M_E 2.71828182845904523536
#endif

static int passed, failed;

#define CHECK(cond) do { \
    if (cond) { passed++; } \
    else { failed++; printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); } \
} while (0)

static int closef(float a, float b, float tol)
{
    float d = fabsf(a - b);
    return d <= tol || d <= tol * fabsf(b);
}

static float get(const torch_tensor *t, int64_t i)
{
    return ((const float *)torch_tensor_data(t))[i];
}

static torch_tensor *mkf(int ndim, const int64_t *shape, const float *vals,
                         torch_device dev)
{
    torch_tensor *t = torch_tensor_new(TORCH_F32, dev, ndim, shape);
    if (!t) {
        printf("alloc failed: %s\n", torch_last_error());
        exit(2);
    }
    int64_t n = torch_tensor_numel(t);
    memcpy(torch_tensor_data(t), vals, (size_t)n * 4);
    return t;
}

static void test_tensor_basics(void)
{
    int64_t shape[2] = {2, 3};
    float vals[6] = {1, 2, 3, 4, 5, 6};
    torch_tensor *t = mkf(2, shape, vals, TORCH_CPU);
    CHECK(torch_tensor_numel(t) == 6);
    CHECK(torch_tensor_is_contiguous(t));
    CHECK(get(t, 4) == 5.0f);

    torch_tensor *tr = torch_transpose(t, 0, 1);
    CHECK(tr && tr->shape[0] == 3 && tr->shape[1] == 2);
    CHECK(!torch_tensor_is_contiguous(tr));
    int64_t idx[2] = {2, 1};
    CHECK(torch_get_elem(tr, torch_tensor_flat_offset(tr, idx)) == 6.0);

    torch_tensor *rs = torch_reshape(t, 1, (int64_t[]){6});
    CHECK(rs && get(rs, 3) == 4.0f);
    torch_tensor *rs2 = torch_reshape(t, 2, (int64_t[]){3, -1});
    CHECK(rs2 && rs2->shape[1] == 2);

    torch_tensor *sel = torch_select(t, 0, 1);
    CHECK(sel && sel->ndim == 1 && get(sel, 0) == 4.0f);
    torch_tensor *sl = torch_slice(t, 1, 1, 3, 1);
    CHECK(sl && sl->shape[1] == 2 && get(sl, 0) == 2.0f);

    torch_tensor *fl = torch_flatten(t, 0, 1);
    CHECK(fl && fl->ndim == 1 && torch_tensor_numel(fl) == 6);

    torch_tensor *c = torch_tensor_clone(t);
    CHECK(c && get(c, 5) == 6.0f);
    torch_fill_(c, 7.0);
    CHECK(get(c, 0) == 7.0f && get(t, 0) == 1.0f);

    torch_tensor_release(t);
    torch_tensor_release(tr);
    torch_tensor_release(rs);
    torch_tensor_release(rs2);
    torch_tensor_release(sel);
    torch_tensor_release(sl);
    torch_tensor_release(fl);
    torch_tensor_release(c);
}

static void test_broadcast(void)
{
    float a[6] = {1, 2, 3, 4, 5, 6};
    float b[3] = {10, 20, 30};
    torch_tensor *ta = mkf(2, (int64_t[]){2, 3}, a, TORCH_CPU);
    torch_tensor *tb = mkf(1, (int64_t[]){3}, b, TORCH_CPU);
    torch_tensor *s = torch_add(ta, tb);
    CHECK(s && s->shape[0] == 2 && s->shape[1] == 3);
    CHECK(get(s, 0) == 11.0f && get(s, 5) == 36.0f);
    torch_tensor *m = torch_mul(ta, tb);
    CHECK(m && get(m, 3) == 40.0f);
    torch_tensor *sc = torch_scalar(TORCH_F32, TORCH_CPU, 2.0);
    torch_tensor *ms = torch_mul(ta, sc);
    CHECK(ms && get(ms, 2) == 6.0f);
    torch_tensor *d = torch_div(ta, sc);
    CHECK(d && closef(get(d, 0), 0.5f, 1e-6f));
    torch_tensor *sb = torch_sub(ta, tb);
    CHECK(sb && get(sb, 0) == -9.0f);
    torch_tensor *eq = torch_eq(ta, ta);
    CHECK(eq && get(eq, 0) == 1.0f);
    torch_tensor_release(ta);
    torch_tensor_release(tb);
    torch_tensor_release(s);
    torch_tensor_release(m);
    torch_tensor_release(sc);
    torch_tensor_release(ms);
    torch_tensor_release(d);
    torch_tensor_release(sb);
    torch_tensor_release(eq);
}

static void test_matmul(void)
{
    /* [2,3] @ [3,2] = [[58,64],[139,154]] */
    float A[6] = {1, 2, 3, 4, 5, 6};
    float B[6] = {7, 8, 9, 10, 11, 12};
    torch_tensor *ta = mkf(2, (int64_t[]){2, 3}, A, TORCH_CPU);
    torch_tensor *tb = mkf(2, (int64_t[]){3, 2}, B, TORCH_CPU);
    torch_tensor *c = torch_matmul(ta, tb);
    CHECK(c && c->shape[0] == 2 && c->shape[1] == 2);
    CHECK(get(c, 0) == 58.0f && get(c, 1) == 64.0f);
    CHECK(get(c, 2) == 139.0f && get(c, 3) == 154.0f);

    /* matvec: [2,3] @ [3] = [14, 32] */
    float v[3] = {1, 2, 3};
    torch_tensor *tv = mkf(1, (int64_t[]){3}, v, TORCH_CPU);
    torch_tensor *mv = torch_matmul(ta, tv);
    CHECK(mv && mv->ndim == 1 && get(mv, 0) == 14.0f && get(mv, 1) == 32.0f);

    /* dot */
    torch_tensor *dot = torch_dot(tv, tv);
    CHECK(dot && dot->ndim == 0 && get(dot, 0) == 14.0f);

    /* batched: [2,2,3] @ [3,2] broadcasts */
    float Ab[12] = {1, 2, 3, 4, 5, 6, 1, 0, 0, 0, 1, 0};
    torch_tensor *tab = mkf(3, (int64_t[]){2, 2, 3}, Ab, TORCH_CPU);
    torch_tensor *cb = torch_matmul(tab, tb);
    CHECK(cb && cb->ndim == 3 && cb->shape[0] == 2);
    CHECK(get(cb, 0) == 58.0f && get(cb, 4) == 7.0f);

    torch_tensor_release(ta);
    torch_tensor_release(tb);
    torch_tensor_release(c);
    torch_tensor_release(tv);
    torch_tensor_release(mv);
    torch_tensor_release(dot);
    torch_tensor_release(tab);
    torch_tensor_release(cb);
}

static void test_linear_softmax_norms(void)
{
    /* x[2,3] @ W[2,3]^T + b: W=[[1,0,0],[0,1,0]], b=[1,-1] */
    float X[6] = {1, 2, 3, 4, 5, 6};
    float W[6] = {1, 0, 0, 0, 1, 0};
    float Bb[2] = {1, -1};
    torch_tensor *x = mkf(2, (int64_t[]){2, 3}, X, TORCH_CPU);
    torch_tensor *w = mkf(2, (int64_t[]){2, 3}, W, TORCH_CPU);
    torch_tensor *b = mkf(1, (int64_t[]){2}, Bb, TORCH_CPU);
    torch_tensor *y = torch_linear(x, w, b);
    CHECK(y && y->shape[0] == 2 && y->shape[1] == 2);
    CHECK(get(y, 0) == 2.0f && get(y, 1) == 1.0f);
    CHECK(get(y, 2) == 5.0f && get(y, 3) == 4.0f);

    /* softmax rows sum to 1 */
    float L[6] = {1, 2, 3, 1, 1, 1};
    torch_tensor *lg = mkf(2, (int64_t[]){2, 3}, L, TORCH_CPU);
    torch_tensor *sm = torch_softmax(lg, -1);
    CHECK(sm);
    float r0 = get(sm, 0) + get(sm, 1) + get(sm, 2);
    float r1 = get(sm, 3) + get(sm, 4) + get(sm, 5);
    CHECK(closef(r0, 1.0f, 1e-5f) && closef(r1, 1.0f, 1e-5f));
    CHECK(closef(get(sm, 3), 1.0f / 3, 1e-5f));
    CHECK(get(sm, 2) > get(sm, 1) && get(sm, 1) > get(sm, 0));

    /* layer_norm with gamma=1 beta=0: zero mean, unit (biased) variance */
    float g3[3] = {1, 1, 1}, b3[3] = {0, 0, 0};
    torch_tensor *g = mkf(1, (int64_t[]){3}, g3, TORCH_CPU);
    torch_tensor *bb = mkf(1, (int64_t[]){3}, b3, TORCH_CPU);
    torch_tensor *ln = torch_layer_norm(lg, 3, g, bb, 1e-5);
    CHECK(ln);
    double mean = (get(ln, 0) + get(ln, 1) + get(ln, 2)) / 3.0;
    CHECK(fabs(mean) < 1e-5);
    double var = 0;
    for (int i = 0; i < 3; i++) {
        double d = get(ln, i) - mean;
        var += d * d;
    }
    CHECK(closef((float)(var / 3.0), 1.0f, 1e-4f));

    /* rms_norm: x / sqrt(mean(x^2)) */
    float R[4] = {1, 2, 3, 4};
    float g4[4] = {1, 1, 1, 1};
    torch_tensor *rt = mkf(1, (int64_t[]){4}, R, TORCH_CPU);
    torch_tensor *g4t = mkf(1, (int64_t[]){4}, g4, TORCH_CPU);
    torch_tensor *rn = torch_rms_norm(rt, g4t, 0.0);
    CHECK(rn);
    float ms = sqrtf((1 + 4 + 9 + 16) / 4.0f);
    CHECK(closef(get(rn, 0), 1.0f / ms, 1e-5f));
    CHECK(closef(get(rn, 3), 4.0f / ms, 1e-5f));

    torch_tensor_release(x);
    torch_tensor_release(w);
    torch_tensor_release(b);
    torch_tensor_release(y);
    torch_tensor_release(lg);
    torch_tensor_release(sm);
    torch_tensor_release(g);
    torch_tensor_release(bb);
    torch_tensor_release(ln);
    torch_tensor_release(rt);
    torch_tensor_release(g4t);
    torch_tensor_release(rn);
}

static void test_reductions_cat(void)
{
    float V[6] = {1, 5, 3, 4, 2, 6};
    torch_tensor *t = mkf(2, (int64_t[]){2, 3}, V, TORCH_CPU);
    torch_tensor *s = torch_sum(t, -1, 0);
    CHECK(s && s->ndim == 0 && get(s, 0) == 21.0f);
    torch_tensor *m = torch_mean(t, 1, 0);
    CHECK(m && m->ndim == 1 && get(m, 0) == 3.0f && get(m, 1) == 4.0f);
    torch_tensor *mx = torch_max(t, 0, 0);
    CHECK(mx && get(mx, 0) == 4.0f && get(mx, 1) == 5.0f && get(mx, 2) == 6.0f);
    torch_tensor *mn = torch_min(t, -1, 0);
    CHECK(mn && get(mn, 0) == 1.0f);
    torch_tensor *am = torch_argmax(t, -1, 0);
    CHECK(am && am->dtype == TORCH_I64);
    CHECK(((int64_t *)torch_tensor_data(am))[0] == 5);
    torch_tensor *am1 = torch_argmax(t, 1, 0);
    CHECK(am1 && ((int64_t *)torch_tensor_data(am1))[0] == 1);
    CHECK(((int64_t *)torch_tensor_data(am1))[1] == 2);

    /* ties keep the lowest index */
    float T[3] = {2, 2, 1};
    torch_tensor *tt = mkf(1, (int64_t[]){3}, T, TORCH_CPU);
    torch_tensor *tam = torch_argmax(tt, -1, 0);
    CHECK(tam && ((int64_t *)torch_tensor_data(tam))[0] == 0);

    /* cat along dim 0 and 1 */
    float C1[2] = {1, 2}, C2[2] = {3, 4};
    torch_tensor *c1 = mkf(1, (int64_t[]){2}, C1, TORCH_CPU);
    torch_tensor *c2 = mkf(1, (int64_t[]){2}, C2, TORCH_CPU);
    torch_tensor *arr[2] = {c1, c2};
    torch_tensor *cc = torch_cat(arr, 2, 0);
    CHECK(cc && torch_tensor_numel(cc) == 4 && get(cc, 3) == 4.0f);
    torch_tensor *r1 = torch_reshape(c1, 2, (int64_t[]){1, 2});
    torch_tensor *r2 = torch_reshape(c2, 2, (int64_t[]){1, 2});
    torch_tensor *arr2[2] = {r1, r2};
    torch_tensor *cc2 = torch_cat(arr2, 2, 0);
    CHECK(cc2 && cc2->shape[0] == 2 && get(cc2, 2) == 3.0f);

    torch_tensor_release(t);
    torch_tensor_release(s);
    torch_tensor_release(m);
    torch_tensor_release(mx);
    torch_tensor_release(mn);
    torch_tensor_release(am);
    torch_tensor_release(am1);
    torch_tensor_release(tt);
    torch_tensor_release(tam);
    torch_tensor_release(c1);
    torch_tensor_release(c2);
    torch_tensor_release(cc);
    torch_tensor_release(r1);
    torch_tensor_release(r2);
    torch_tensor_release(cc2);
}

static void test_unary_rng(void)
{
    float V[4] = {-1, 0, 1, 2};
    torch_tensor *t = mkf(1, (int64_t[]){4}, V, TORCH_CPU);
    torch_tensor *r = torch_relu(t);
    CHECK(r && get(r, 0) == 0.0f && get(r, 3) == 2.0f);
    torch_tensor *e = torch_exp(t);
    CHECK(e && closef(get(e, 2), (float)M_E, 1e-5f));
    torch_tensor *a = torch_abs(t);
    CHECK(a && get(a, 0) == 1.0f);
    torch_tensor *sg = torch_sigmoid(t);
    CHECK(sg && closef(get(sg, 1), 0.5f, 1e-6f));
    torch_tensor *si = torch_silu(t);
    CHECK(si && closef(get(si, 1), 0.0f, 1e-6f));
    torch_tensor *ge = torch_gelu(t);
    CHECK(ge && closef(get(ge, 1), 0.0f, 1e-6f) && get(ge, 3) > 1.9f);

    torch_manual_seed(42);
    torch_tensor *n1 = torch_randn(TORCH_CPU, 1, (int64_t[]){8});
    torch_manual_seed(42);
    torch_tensor *n2 = torch_randn(TORCH_CPU, 1, (int64_t[]){8});
    CHECK(n1 && n2 && memcmp(torch_tensor_data(n1), torch_tensor_data(n2), 32) == 0);

    torch_tensor_release(t);
    torch_tensor_release(r);
    torch_tensor_release(e);
    torch_tensor_release(a);
    torch_tensor_release(sg);
    torch_tensor_release(si);
    torch_tensor_release(ge);
    torch_tensor_release(n1);
    torch_tensor_release(n2);
}

/* --- CPU vs KUDA equivalence -------------------------------------------- */

static void cmp_tensors(const torch_tensor *cpu, const torch_tensor *kuda,
                        float tol, const char *what)
{
    if (!cpu || !kuda) {
        failed++;
        printf("FAIL %s: NULL result (%s)\n", what, torch_last_error());
        return;
    }
    int64_t n = torch_tensor_numel(cpu);
    if (n != torch_tensor_numel(kuda)) {
        failed++;
        printf("FAIL %s: numel mismatch\n", what);
        return;
    }
    const float *a = torch_tensor_data(cpu);
    const float *b = torch_tensor_data(kuda);
    for (int64_t i = 0; i < n; i++) {
        if (!closef(a[i], b[i], tol)) {
            failed++;
            printf("FAIL %s: elem %lld cpu=%f kuda=%f\n", what,
                   (long long)i, a[i], b[i]);
            return;
        }
    }
    passed++;
}

static torch_tensor *to_kuda(const torch_tensor *t)
{
    torch_tensor *k = torch_tensor_clone(t);
    if (k)
        k->device = TORCH_KUDA;
    return k;
}

static void test_kuda_equivalence(void)
{
    if (!torch_kuda_available()) {
        printf("kuda unavailable, skipping equivalence: %s\n",
               torch_last_error());
        return;
    }
    printf("kuda device: %s\n", torch_kuda_device_name());

    float A[6] = {1, 2, 3, 4, 5, 6};
    float B[6] = {7, 8, 9, 10, 11, 12};
    float V[3] = {1, 2, 3};
    torch_tensor *a = mkf(2, (int64_t[]){2, 3}, A, TORCH_CPU);
    torch_tensor *b = mkf(2, (int64_t[]){3, 2}, B, TORCH_CPU);
    torch_tensor *v = mkf(1, (int64_t[]){3}, V, TORCH_CPU);
    torch_tensor *ka = to_kuda(a), *kb = to_kuda(b), *kv = to_kuda(v);

    cmp_tensors(torch_add(a, a), torch_add(ka, ka), 1e-5f, "kuda add");
    cmp_tensors(torch_mul(a, a), torch_mul(ka, ka), 1e-5f, "kuda mul");
    cmp_tensors(torch_matmul(a, b), torch_matmul(ka, kb), 1e-4f, "kuda gemm");
    cmp_tensors(torch_matmul(a, v), torch_matmul(ka, kv), 1e-4f, "kuda gemv");

    float W[6] = {1, 0, 0, 0, 1, 0};
    float Bb[2] = {1, -1};
    torch_tensor *w = mkf(2, (int64_t[]){2, 3}, W, TORCH_CPU);
    torch_tensor *bb = mkf(1, (int64_t[]){2}, Bb, TORCH_CPU);
    torch_tensor *kw = to_kuda(w), *kbb = to_kuda(bb);
    cmp_tensors(torch_linear(a, w, bb), torch_linear(ka, kw, kbb), 1e-4f,
                "kuda linear 2D");
    cmp_tensors(torch_linear(v, w, bb), torch_linear(kv, kw, kbb), 1e-4f,
                "kuda linear 1D");

    float L[6] = {1, 2, 3, 1, 1, 1};
    torch_tensor *lg = mkf(2, (int64_t[]){2, 3}, L, TORCH_CPU);
    torch_tensor *klg = to_kuda(lg);
    cmp_tensors(torch_softmax(lg, -1), torch_softmax(klg, -1), 1e-5f,
                "kuda softmax");
    cmp_tensors(torch_gelu(lg), torch_gelu(klg), 1e-5f, "kuda gelu");
    cmp_tensors(torch_silu(lg), torch_silu(klg), 1e-5f, "kuda silu");

    float g3[3] = {1, 1, 1}, b3[3] = {0, 0, 0};
    torch_tensor *g = mkf(1, (int64_t[]){3}, g3, TORCH_CPU);
    torch_tensor *b3t = mkf(1, (int64_t[]){3}, b3, TORCH_CPU);
    torch_tensor *kg = to_kuda(g), *kb3 = to_kuda(b3t);
    cmp_tensors(torch_layer_norm(lg, 3, g, b3t, 1e-5),
                torch_layer_norm(klg, 3, kg, kb3, 1e-5), 1e-4f,
                "kuda layernorm");
    cmp_tensors(torch_rms_norm(lg, g, 1e-5), torch_rms_norm(klg, kg, 1e-5),
                1e-4f, "kuda rmsnorm");

    torch_tensor *amc = torch_argmax(lg, -1, 0);
    torch_tensor *amk = torch_argmax(klg, -1, 0);
    CHECK(amc && amk &&
          ((int64_t *)torch_tensor_data(amc))[0] ==
          ((int64_t *)torch_tensor_data(amk))[0]);

    /* non-contiguous input still dispatches correctly (contiguous copy) */
    torch_tensor *tr = torch_transpose(lg, 0, 1);
    torch_tensor *ktr = to_kuda(tr);
    cmp_tensors(torch_softmax(tr, -1), torch_softmax(ktr, -1), 1e-5f,
                "kuda softmax view");

    torch_tensor_release(a);
    torch_tensor_release(b);
    torch_tensor_release(v);
    torch_tensor_release(ka);
    torch_tensor_release(kb);
    torch_tensor_release(kv);
    torch_tensor_release(w);
    torch_tensor_release(bb);
    torch_tensor_release(kw);
    torch_tensor_release(kbb);
    torch_tensor_release(lg);
    torch_tensor_release(klg);
    torch_tensor_release(g);
    torch_tensor_release(b3t);
    torch_tensor_release(kg);
    torch_tensor_release(kb3);
    torch_tensor_release(amc);
    torch_tensor_release(amk);
    torch_tensor_release(tr);
    torch_tensor_release(ktr);
}

/* --- weights-only Q4_K / Q6_K ------------------------------------------- */

/* Build a [N,K] quantized weight from deterministic raw super-blocks.  The
 * block bytes are arbitrary but valid; correctness is checked against the
 * dequantized fp32 expansion of the very same blocks. */
static torch_tensor *mkquant(torch_dtype dt, int N, int K, torch_device dev,
                             unsigned seed)
{
    int64_t n = (int64_t)N * K;
    size_t nb = torch_quant_nbytes(dt, n);
    size_t blk = dt == TORCH_Q4_K ? 144 : 210;
    uint8_t *buf = malloc(nb);
    if (!buf) {
        printf("alloc failed (quant)\n");
        exit(2);
    }
    int blocks = (int)(n / 256);
    for (int b = 0; b < blocks; b++) {
        uint8_t *p = buf + (size_t)b * blk;
        for (size_t i = 0; i < blk; i++)
            p[i] = (uint8_t)((seed + b * 7 + i * 3) & 0xFF);
        if (dt == TORCH_Q4_K) {
            p[0] = 0x00; p[1] = 0x38;   /* d = 0.5 (f16) */
            p[2] = 0x00; p[3] = 0x34;   /* dmin = 0.25 */
        } else {
            p[208] = 0x00; p[209] = 0x38; /* d = 0.5 */
        }
    }
    int64_t shape[2] = { N, K };
    return torch_from_blob(dt, dev, 2, shape, buf, nb, free, NULL);
}

static void test_quantized(void)
{
    const int N = 3, K = 256, M = 2;
    float X[512];
    for (int i = 0; i < M * K; i++)
        X[i] = (float)((i % 7) - 3) * 0.1f;
    torch_tensor *x = mkf(2, (int64_t[]){M, K}, X, TORCH_CPU);
    float Bb[3] = { 0.5f, -0.25f, 1.0f };
    torch_tensor *bias = mkf(1, (int64_t[]){N}, Bb, TORCH_CPU);

    torch_dtype dts[2] = { TORCH_Q4_K, TORCH_Q6_K };
    for (int t = 0; t < 2; t++) {
        torch_dtype dt = dts[t];
        torch_tensor *wq = mkquant(dt, N, K, TORCH_CPU, 11 + t);
        torch_tensor *wf = torch_dequantize(wq, TORCH_CPU);
        CHECK(wf && wf->dtype == TORCH_F32 &&
              wf->shape[0] == N && wf->shape[1] == K);

        /* CPU fallback (dequantize + fp32 linear) matches the expansion */
        torch_tensor *ref = torch_linear(x, wf, bias);
        torch_tensor *qcpu = torch_linear(x, wq, bias);
        CHECK(qcpu && qcpu->device == TORCH_CPU);
        cmp_tensors(ref, qcpu, 1e-4f, dt == TORCH_Q4_K ? "q4k cpu" : "q6k cpu");

        /* elementwise / reduction ops reject the opaque weight */
        CHECK(torch_add(wq, wq) == NULL);
        CHECK(torch_sum(wq, -1, 0) == NULL);

        if (torch_kuda_available()) {
            torch_tensor *kx = to_kuda(x);
            torch_tensor *kwq = torch_tensor_to(wq, TORCH_KUDA);
            torch_tensor *kb = to_kuda(bias);
            torch_tensor *qk = torch_linear(kx, kwq, kb);
            cmp_tensors(ref, qk, 1e-3f,
                        dt == TORCH_Q4_K ? "q4k kuda" : "q6k kuda");
            /* 1-D input (single token) also dispatches */
            torch_tensor *x1 = mkf(1, (int64_t[]){K}, X, TORCH_CPU);
            torch_tensor *kx1 = to_kuda(x1);
            torch_tensor *ref1 = torch_linear(x1, wf, bias);
            torch_tensor *qk1 = torch_linear(kx1, kwq, kb);
            cmp_tensors(ref1, qk1, 1e-3f,
                        dt == TORCH_Q4_K ? "q4k kuda 1d" : "q6k kuda 1d");
            torch_tensor_release(kx);
            torch_tensor_release(kwq);
            torch_tensor_release(kb);
            torch_tensor_release(qk);
            torch_tensor_release(x1);
            torch_tensor_release(kx1);
            torch_tensor_release(ref1);
            torch_tensor_release(qk1);
        }
        torch_tensor_release(wq);
        torch_tensor_release(wf);
        torch_tensor_release(ref);
        torch_tensor_release(qcpu);
    }
    torch_tensor_release(x);
    torch_tensor_release(bias);
}

static void test_kuda_launch_geometry(void)
{
    if (!torch_kuda_available())
        return;

    const char *kname = NULL;
    int gx = 0, bx = 0;

    /* multi-row rmsnorm / softmax / layernorm use block-per-row geometry */
    const int rows = 5, cols = 16;
    float X[5 * 16], G[16], B[16];
    for (int i = 0; i < rows * cols; i++)
        X[i] = (float)((i % 11) - 5) * 0.25f;
    for (int i = 0; i < cols; i++) {
        G[i] = 0.5f + 0.05f * (float)i;
        B[i] = -0.2f + 0.02f * (float)i;
    }
    torch_tensor *x = mkf(2, (int64_t[]){rows, cols}, X, TORCH_CPU);
    torch_tensor *g = mkf(1, (int64_t[]){cols}, G, TORCH_CPU);
    torch_tensor *b = mkf(1, (int64_t[]){cols}, B, TORCH_CPU);
    torch_tensor *kx = to_kuda(x), *kg = to_kuda(g), *kb = to_kuda(b);

    torch_tensor *rn_c = torch_rms_norm(x, g, 1e-5);
    torch_tensor *rn_k = torch_rms_norm(kx, kg, 1e-5);
    torch_kuda_last_launch(&kname, &gx, &bx);
    CHECK(kname && strcmp(kname, "rmsnorm") == 0 && gx == rows && bx == 64);
    cmp_tensors(rn_c, rn_k, 1e-4f, "kuda rmsnorm multi-row");

    torch_tensor *sm_c = torch_softmax(x, -1);
    torch_tensor *sm_k = torch_softmax(kx, -1);
    torch_kuda_last_launch(&kname, &gx, &bx);
    CHECK(kname && strcmp(kname, "softmax") == 0 && gx == rows && bx == 128);
    cmp_tensors(sm_c, sm_k, 1e-5f, "kuda softmax multi-row");

    torch_tensor *ln_c = torch_layer_norm(x, cols, g, b, 1e-5);
    torch_tensor *ln_k = torch_layer_norm(kx, cols, kg, kb, 1e-5);
    torch_kuda_last_launch(&kname, &gx, &bx);
    CHECK(kname && strcmp(kname, "layernorm") == 0 && gx == rows && bx == 128);
    cmp_tensors(ln_c, ln_k, 1e-4f, "kuda layernorm multi-row");

    /* 2-D single-token decode [1, K] routes to warp-per-row gemv, not gemm */
    const int N = 10, K = 16;
    float W[10 * 16], X1[16], B10[10];
    for (int i = 0; i < N * K; i++)
        W[i] = (float)((i % 9) - 4) * 0.1f;
    for (int i = 0; i < K; i++)
        X1[i] = 0.2f * (float)(i + 1);
    for (int i = 0; i < N; i++)
        B10[i] = 0.1f * (float)i;
    torch_tensor *x1 = mkf(2, (int64_t[]){1, K}, X1, TORCH_CPU);
    torch_tensor *w = mkf(2, (int64_t[]){N, K}, W, TORCH_CPU);
    torch_tensor *b10 = mkf(1, (int64_t[]){N}, B10, TORCH_CPU);
    torch_tensor *kx1 = to_kuda(x1), *kw = to_kuda(w), *kb10 = to_kuda(b10);

    torch_tensor *lin_c = torch_linear(x1, w, b10);
    torch_tensor *lin_k = torch_linear(kx1, kw, kb10);
    torch_kuda_last_launch(&kname, &gx, &bx);
    CHECK(kname && strcmp(kname, "gemv") == 0 && gx == (N + 3) / 4 && bx == 128);
    CHECK(lin_k && lin_k->ndim == 2 && lin_k->shape[0] == 1 && lin_k->shape[1] == N);
    cmp_tensors(lin_c, lin_k, 1e-4f, "kuda linear 2D [1,K] gemv");

    /* quantized Q4_K / Q6_K linear uses warp-per-row geometry */
    float XQ[2 * 256];
    for (int i = 0; i < 2 * 256; i++)
        XQ[i] = (float)((i % 5) - 2) * 0.05f;
    torch_tensor *xq = mkf(2, (int64_t[]){2, 256}, XQ, TORCH_CPU);
    torch_tensor *kxq = to_kuda(xq);
    torch_tensor *wq4 = mkquant(TORCH_Q4_K, N, 256, TORCH_KUDA, 21);
    torch_tensor *wq6 = mkquant(TORCH_Q6_K, N, 256, TORCH_KUDA, 22);
    torch_tensor *yq4 = torch_linear(kxq, wq4, NULL);
    torch_kuda_last_launch(&kname, &gx, &bx);
    CHECK(yq4 && kname && strcmp(kname, "q4k_gemv") == 0 &&
          gx == (N + 3) / 4 && bx == 128);
    torch_tensor *yq6 = torch_linear(kxq, wq6, NULL);
    torch_kuda_last_launch(&kname, &gx, &bx);
    CHECK(yq6 && kname && strcmp(kname, "q6k_gemv") == 0 &&
          gx == (N + 3) / 4 && bx == 128);

    torch_tensor_release(x); torch_tensor_release(g); torch_tensor_release(b);
    torch_tensor_release(kx); torch_tensor_release(kg); torch_tensor_release(kb);
    torch_tensor_release(rn_c); torch_tensor_release(rn_k);
    torch_tensor_release(sm_c); torch_tensor_release(sm_k);
    torch_tensor_release(ln_c); torch_tensor_release(ln_k);
    torch_tensor_release(x1); torch_tensor_release(w); torch_tensor_release(b10);
    torch_tensor_release(kx1); torch_tensor_release(kw); torch_tensor_release(kb10);
    torch_tensor_release(lin_c); torch_tensor_release(lin_k);
    torch_tensor_release(xq); torch_tensor_release(kxq);
    torch_tensor_release(wq4); torch_tensor_release(wq6);
    torch_tensor_release(yq4); torch_tensor_release(yq6);
}

static void test_kuda_weight_cache(void)
{
    if (!torch_kuda_available())
        return;

    torch_kuda_cache_clear();
    const char *cenv = getenv("TORCH_KUDA_CACHE");
    int expect_cache = !(cenv && cenv[0] == '0' && cenv[1] == '\0');
    unsigned long long h0, m0, e0, n0, h1, m1, e1, n1;
    torch_kuda_cache_stats(&h0, &m0, &e0, &n0);
    CHECK(n0 == 0);

    float W[6] = {1, 2, 3, 4, 5, 6};
    float B[2] = {0.5f, -0.5f};
    float X1[3] = {1, 1, 1}, X2[3] = {2, -1, 0.5f};
    torch_tensor *w = mkf(2, (int64_t[]){2, 3}, W, TORCH_KUDA);
    torch_tensor *b = mkf(1, (int64_t[]){2}, B, TORCH_KUDA);
    torch_tensor *x1 = mkf(2, (int64_t[]){1, 3}, X1, TORCH_KUDA);
    torch_tensor *x2 = mkf(2, (int64_t[]){1, 3}, X2, TORCH_KUDA);

    /* first launch caches w and b (2 misses); second hits both */
    torch_tensor *y1 = torch_linear(x1, w, b);
    torch_kuda_cache_stats(&h1, &m1, &e1, &n1);
    if (expect_cache)
        CHECK(y1 && m1 == m0 + 2 && h1 == h0 && n1 == 2);
    else
        CHECK(y1 && n1 == 0);

    torch_tensor *y2 = torch_linear(x2, w, b);
    unsigned long long h2, m2, e2, n2;
    torch_kuda_cache_stats(&h2, &m2, &e2, &n2);
    if (expect_cache)
        CHECK(y2 && h2 == h1 + 2 && m2 == m1 && n2 == 2);
    else
        CHECK(y2 && n2 == 0);

    /* in-place fill_ invalidates the cached device copy */
    CHECK(torch_fill_(w, 2.0) == 0);
    unsigned long long n_after_fill;
    torch_kuda_cache_stats(NULL, NULL, NULL, &n_after_fill);
    CHECK(n_after_fill == (expect_cache ? 1ULL : 0ULL)); /* b still cached, w invalidated */
    torch_tensor *y3 = torch_linear(x1, w, b);
    CHECK(y3 && closef(get(y3, 0), 6.5f, 1e-4f) && closef(get(y3, 1), 5.5f, 1e-4f));

    /* in-place copy_ also invalidates */
    float W2[6] = {1, 0, 0, 0, 0, 1};
    torch_tensor *wsrc = mkf(2, (int64_t[]){2, 3}, W2, TORCH_CPU);
    CHECK(torch_copy_(w, wsrc) == 0);
    torch_tensor *y4 = torch_linear(x2, w, b);
    CHECK(y4 && closef(get(y4, 0), 2.5f, 1e-4f) && closef(get(y4, 1), 0.0f, 1e-4f));

    /* quantized weights from_blob ARE cached (opaque & immutable) */
    float XQ[256];
    for (int i = 0; i < 256; i++)
        XQ[i] = 0.1f;
    torch_tensor *xq = mkf(1, (int64_t[]){256}, XQ, TORCH_KUDA);
    torch_tensor *wq = mkquant(TORCH_Q4_K, 3, 256, TORCH_KUDA, 31);
    unsigned long long hq0, mq0, hq1, mq1, hq2, mq2;
    torch_kuda_cache_stats(&hq0, &mq0, NULL, NULL);
    torch_tensor *yq1 = torch_linear(xq, wq, NULL);
    torch_kuda_cache_stats(&hq1, &mq1, NULL, NULL);
    torch_tensor *yq2 = torch_linear(xq, wq, NULL);
    torch_kuda_cache_stats(&hq2, &mq2, NULL, NULL);
    if (expect_cache)
        CHECK(yq1 && yq2 && mq1 == mq0 + 1 && hq2 == hq1 + 1 && mq2 == mq1);
    else
        CHECK(yq1 && yq2 && hq2 == hq0 && mq2 == mq0);

    /* external F32 from_blob is NOT cached (immune to external host writes) */
    float *ext = malloc(6 * sizeof(float));
    CHECK(ext != NULL);
    for (int i = 0; i < 6; i++)
        ext[i] = 1.0f;
    torch_tensor *wext = torch_from_blob(TORCH_F32, TORCH_KUDA, 2,
                                         (int64_t[]){2, 3}, ext, 24, free, NULL);
    unsigned long long ne0, ne1;
    torch_kuda_cache_stats(NULL, NULL, NULL, &ne0);
    torch_tensor *ye1 = torch_linear(x1, wext, NULL);
    torch_kuda_cache_stats(NULL, NULL, NULL, &ne1);
    CHECK(ye1 && closef(get(ye1, 0), 3.0f, 1e-4f) && ne1 == ne0);
    for (int i = 0; i < 6; i++)
        ext[i] = 3.0f;
    torch_tensor *ye2 = torch_linear(x1, wext, NULL);
    CHECK(ye2 && closef(get(ye2, 0), 9.0f, 1e-4f));

    torch_tensor_release(w);
    torch_tensor_release(b);
    torch_tensor_release(x1);
    torch_tensor_release(x2);
    torch_tensor_release(y1);
    torch_tensor_release(y2);
    torch_tensor_release(y3);
    torch_tensor_release(wsrc);
    torch_tensor_release(y4);
    torch_tensor_release(xq);
    torch_tensor_release(wq);
    torch_tensor_release(yq1);
    torch_tensor_release(yq2);
    torch_tensor_release(wext);
    torch_tensor_release(ye1);
    torch_tensor_release(ye2);

    /* releasing every owning storage leaves zero cached device entries */
    unsigned long long n_end;
    torch_kuda_cache_stats(NULL, NULL, NULL, &n_end);
    CHECK(n_end == 0);
}

int main(void)
{
    test_tensor_basics();
    test_broadcast();
    test_matmul();
    test_linear_softmax_norms();
    test_reductions_cat();
    test_unary_rng();
    test_kuda_equivalence();
    test_quantized();
    test_kuda_launch_geometry();
    test_kuda_weight_cache();
    printf("torch selftest: %d passed, %d failed\n", passed, failed);
    return failed ? 1 : 0;
}