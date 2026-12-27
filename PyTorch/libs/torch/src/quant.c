/*
 * quant.c - weights-only Q4_K / Q6_K support for the torch subset.
 *
 * Storage is the raw ggml super-block layout (256 weights per block:
 * 144 bytes for Q4_K, 210 for Q6_K), row-major [N, K].  The dequantize
 * twins below mirror projects/llm/libs/gguf/src/dequant.c so libtorch
 * stays self-contained (no libllmgguf dependency); the KUDA q4k_gemv /
 * q6k_gemv kernels read the very same blocks on the accelerated path.
 */
#include "torch.h"
#include <stdlib.h>
#include <string.h>

#define QK_K 256
#define Q4_K_BYTES 144
#define Q6_K_BYTES 210

static void deq_q4_k(const uint8_t *b, float *y);
static void deq_q6_k(const uint8_t *b, float *y);

int torch_dtype_is_quant(torch_dtype dt)
{
    return dt == TORCH_Q4_K || dt == TORCH_Q6_K;
}

size_t torch_quant_nbytes(torch_dtype dt, int64_t n)
{
    size_t blk = dt == TORCH_Q4_K ? Q4_K_BYTES : Q6_K_BYTES;
    return (size_t)(n / QK_K) * blk;
}

void torch_quant_dequantize_row(torch_dtype dt, const uint8_t *raw,
                                float *out, int64_t cols)
{
    size_t ts = dt == TORCH_Q4_K ? Q4_K_BYTES : Q6_K_BYTES;
    int64_t nb = cols / QK_K;
    if (dt == TORCH_Q4_K)
        for (int64_t i = 0; i < nb; i++)
            deq_q4_k(raw + (size_t)i * ts, out + (size_t)i * QK_K);
    else
        for (int64_t i = 0; i < nb; i++)
            deq_q6_k(raw + (size_t)i * ts, out + (size_t)i * QK_K);
}

static float h2f(uint16_t h)
{
    uint32_t sign = (uint32_t)(h >> 15) & 1;
    uint32_t exp = (h >> 10) & 0x1f;
    uint32_t man = h & 0x3ff;
    uint32_t out;
    if (exp == 0) {
        if (man == 0) {
            out = sign << 31;
        } else {
            exp = 127 - 15 + 1;
            while ((man & 0x400) == 0) {
                man <<= 1;
                exp--;
            }
            man &= 0x3ff;
            out = (sign << 31) | (exp << 23) | (man << 13);
        }
    } else if (exp == 31) {
        out = (sign << 31) | 0x7f800000u | (man << 13);
    } else {
        out = (sign << 31) | ((exp - 15 + 127) << 23) | (man << 13);
    }
    float f;
    memcpy(&f, &out, 4);
    return f;
}

static uint16_t rd16(const uint8_t *p)
{
    return (uint16_t)(p[0] | (p[1] << 8));
}

/* Q4_K: f16 d + f16 dmin + 12 packed 6-bit scale/min bytes + 128 nibbles. */
static void deq_q4_k(const uint8_t *b, float *y)
{
    float d = h2f(rd16(b));
    float min = h2f(rd16(b + 2));
    const uint8_t *sc = b + 4;
    const uint8_t *q = b + 16;
    for (int j = 0; j < 8; j++) {
        uint32_t s, m;
        if (j < 4) {
            s = sc[j] & 63;
            m = sc[j + 4] & 63;
        } else {
            s = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4);
            m = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4);
        }
        float ds = d * (float)s;
        float mm = min * (float)m;
        for (int l = 0; l < 32; l++) {
            uint8_t byte = q[(j / 2) * 32 + l];
            uint32_t v = (j & 1) ? (byte >> 4) : (byte & 0xF);
            y[j * 32 + l] = ds * (float)v - mm;
        }
    }
}

/* Q6_K: 128 low nibbles + 64 high 2-bit pairs + 16 int8 scales + f16 d. */
static void deq_q6_k(const uint8_t *b, float *y)
{
    const uint8_t *ql = b;
    const uint8_t *qh = b + 128;
    const int8_t *sc = (const int8_t *)(b + 192);
    float d = h2f(rd16(b + 208));
    for (int n = 0; n < 256; n += 128) {
        for (int l = 0; l < 32; l++) {
            int is = l / 16;
            int q1 = (int)((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            int q2 = (int)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            int q3 = (int)((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            int q4 = (int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            y[l]      = d * (float)sc[is]     * (float)q1;
            y[l + 32] = d * (float)sc[is + 2] * (float)q2;
            y[l + 64] = d * (float)sc[is + 4] * (float)q3;
            y[l + 96] = d * (float)sc[is + 6] * (float)q4;
        }
        y += 128;
        ql += 64;
        qh += 32;
        sc += 8;
    }
}

torch_tensor *torch_dequantize(const torch_tensor *t, torch_device dev)
{
    if (!t || !torch_dtype_is_quant(t->dtype)) {
        torch_set_error("dequantize: expects a Q4_K / Q6_K tensor");
        return NULL;
    }
    if (!torch_tensor_is_contiguous(t) || t->offset != 0) {
        torch_set_error("dequantize: quantized tensor must be contiguous");
        return NULL;
    }
    int64_t n = torch_tensor_numel(t);
    if (n % QK_K != 0) {
        torch_set_error("dequantize: numel %% 256 != 0");
        return NULL;
    }
    torch_tensor *out = torch_tensor_new(TORCH_F32, dev, t->ndim, t->shape);
    if (!out)
        return NULL;
    size_t ts = t->dtype == TORCH_Q4_K ? Q4_K_BYTES : Q6_K_BYTES;
    int64_t nb = n / QK_K;
    /* device-only weight: pull the raw blocks back to a temporary host
     * buffer first (CPU fallback / sim path; the KUDA path never lands here). */
    uint8_t *tmp = NULL;
    const uint8_t *src = torch_tensor_data(t);
    if (!src) {
        size_t raw_n = (size_t)nb * ts;
        tmp = malloc(raw_n ? raw_n : 1);
        if (!tmp) {
            torch_tensor_release(out);
            torch_set_error("out of memory (dequantize device download)");
            return NULL;
        }
        if (torch_kuda_download(tmp, t->storage->dptr, raw_n) != 0) {
            free(tmp);
            torch_tensor_release(out);
            return NULL;
        }
        src = tmp;
    }
    float *dst = torch_tensor_data(out);
    if (t->dtype == TORCH_Q4_K)
        for (int64_t i = 0; i < nb; i++)
            deq_q4_k(src + (size_t)i * ts, dst + (size_t)i * QK_K);
    else
        for (int64_t i = 0; i < nb; i++)
            deq_q6_k(src + (size_t)i * ts, dst + (size_t)i * QK_K);
    free(tmp);
    return out;
}