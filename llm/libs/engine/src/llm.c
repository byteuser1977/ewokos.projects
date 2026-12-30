/*
 * llm.c - generic GGUF dense-transformer inference engine on libkuda.
 * Lineage of qwen_llm / llama_llm, unified: every dimension is read from
 * GGUF metadata and an architecture table selects the graph variant:
 *
 *   arch      rope        extras
 *   llama     interleaved llama3 freq scaling when rope_freqs.weight exists
 *   mistral   interleaved sliding window caps the KV cache
 *   qwen2     neox        q/k/v bias
 *   qwen3     neox        per-head Q/K RMSNorm
 *   gemma     neox        (1+w) norms, embd*sqrt(E), final logit softcap
 *   gemma2    neox        gemma + post norms + attention logit softcap
 *   phi3      neox        fused attn_qkv and ffn gate_up projections
 *   qwen35    neox        hybrid: gated delta net (linear attention) layers
 *                         and gated full attention with partial rotary
 *                         every 4th layer; own graph (q35_forward)
 *   qwen4exp  neox        Qwen4 MoE (q4o port): wide hyper-connection residual
 *                         (hc streams x E), hybrid QSA full attention + gated
 *                         delta net, MoE FFN; own graph (q4e_forward).
 *                         hc mixers, delta net, QSA attention (lightning
 *                         indexer block selection past the identity regime),
 *                         output head and the MoE mixture (stage 3
 *                         correctness path: host dequant -> F32 GEMV per
 *                         selected expert; stage 9 perf path: i-quant
 *                         experts upload quantized, the iq*_gemv family
 *                         dequantizes on the fly); PLE n-gram gather + gated
 *                         value + dilated conv (stage 6, table loaded from
 *                         the external ngram shard).
 *
 * Decode graph per token:
 *   emb row [*sqrt(E)] -> [rmsnorm -> q/k/v gemv [+bias] [-> QK-norm]
 *   -> rope(pos) -> attention_decode_gqa[_sc](plen=pos+1) -> o gemv
 *   [-> post norm] -> residual -> rmsnorm -> gate/up gemv -> silu -> mul
 *   -> down gemv [-> post norm] -> residual] x L -> rmsnorm
 *   -> lm_head gemv (output.weight or tied token_embd) -> [final softcap].
 *
 * Quantized weights stay in ggml Q4_K/Q6_K blocks on device; GEMV
 * dequantizes on the fly (q4e i-quant experts likewise via the iq*_gemv
 * family).
 * fp32 KV cache [L, ctx, n_head_kv, head_dim].
 */
#include <llm.h>
#include <kuda.h>
#ifdef LLM_HOST
#include <kuda_sim.h>
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <inttypes.h>
#include <time.h>
#include <unistd.h>
#include <pthread.h>

static unsigned long llm_advisory_n;
/* measured, not estimated: host->device weight streaming volume and the
 * number of GEMV launches it took (the driver runs them synchronously, so
 * this count is the dominant per-token cost). */
static unsigned long long llm_stream_bytes_n;
static unsigned long llm_stream_launch_n;
static unsigned long llm_launch_n;
/* QC fused decode kernels are opt-in (LLM_QC_AN=1) and regime-gated: they
 * cut the launch count ~30% but collapse workgroup parallelism (FFN 1280
 * -> 64 groups), which costs ~8% tg under the batched driver that already
 * amortizes launch round trips.  They win ~33% only when every launch pays
 * a full round trip (KUDA_Q8B_SYNC=1 or KUDA_Q8B_BATCH=0), so the gate
 * below declines them under the batched driver: no reachable configuration
 * may run slower than the unfused path. */
static int qc_an_on;

unsigned long long llm_stream_bytes(void) { return llm_stream_bytes_n; }
unsigned long llm_stream_launches(void) { return llm_stream_launch_n; }
unsigned long llm_launches(void) { return llm_launch_n; }

/* The serial console is synchronous at 115200 baud: one ~130-char line costs
 * ~11 ms, and a per-launch line both drags the run and floods the log cache
 * past the diagnostic lines.  Report the first few, then every 1024th. */
static void llm_advisory(const char *file, int line, const char *call,
                         const char *s)
{
    unsigned long n = ++llm_advisory_n;
    if (n <= 8 || (n % 1024) == 0)
        printf("llm: %s:%d: %s -> %s (advisory #%lu, continuing)\n",
               file, line, call, s ? s : "?", n);
}

unsigned long llm_launch_advisories(void)
{
    return llm_advisory_n;
}

#define CHECK(call) do { \
    CUresult _r = (call); \
    if (_r != KUDA_SUCCESS) { \
        const char *_s = NULL; \
        kuGetErrorString(_r, &_s); \
        if (_r == KUDA_ERROR_LAUNCH_FAILED) { \
            /* GA10B semaphore-sync false timeout: the kernel/CE blit retires \
             * correctly (gemvfirst bad=0/64) but the semaphore release is not \
             * observed within the poll window. Treat as advisory; numeric \
             * selftests / output validate correctness. */ \
            llm_advisory(__FILE__, __LINE__, #call, _s); \
        } else { \
            printf("llm: %s:%d: %s -> %s\n", __FILE__, __LINE__, #call, \
                   _s ? _s : "?"); \
            exit(1); \
        } \
    } \
} while (0)

/* ---------------- architecture dispatch ---------------- */

enum { ROPE_PAIR = 0, ROPE_NEOX = 1 };

typedef struct {
    const char *arch;
    int rope;
    int qk_norm;
    int qkv_bias;
    int fused_qkv;
    int fused_gate_up;
    int norm_plus_one;
    int embd_scale;
    int post_norms;
    int softcaps;          /* read final/attn logit softcap KVs */
    int chat;
    const char *eos_marks[4];   /* end-token strings resolved via the vocab */
} arch_def;

static const arch_def archs[] = {
    { "llama",   ROPE_PAIR, 0, 0, 0, 0, 0, 0, 0, 0, TOK_CHAT_LLAMA3,
      { "<|eot_id|>", "<|end_of_text|>", NULL } },
    { "mistral", ROPE_PAIR, 0, 0, 0, 0, 0, 0, 0, 0, TOK_CHAT_MISTRAL,
      { "</s>", NULL, NULL } },
    { "qwen2",   ROPE_NEOX, 0, 1, 0, 0, 0, 0, 0, 0, TOK_CHAT_CHATML,
      { "<|im_end|>", "<|endoftext|>", NULL } },
    { "qwen3",   ROPE_NEOX, 1, 0, 0, 0, 0, 0, 0, 0, TOK_CHAT_CHATML,
      { "<|im_end|>", "<|endoftext|>", NULL } },
    { "gemma",   ROPE_NEOX, 0, 0, 0, 0, 1, 1, 0, 1, TOK_CHAT_GEMMA,
      { "<eos>", "<end_of_turn>", NULL } },
    { "gemma2",  ROPE_NEOX, 0, 0, 0, 0, 1, 1, 1, 1, TOK_CHAT_GEMMA,
      { "<eos>", "<end_of_turn>", NULL } },
    { "gemma4",  ROPE_NEOX, 1, 0, 0, 0, 0, 1, 0, 1, TOK_CHAT_GEMMA4,
      { "<eos>", "<turn|>", "<|tool_response>", NULL } },
    { "phi3",    ROPE_NEOX, 0, 0, 1, 1, 0, 0, 0, 0, TOK_CHAT_PHI3,
      { "<|end|>", "<|endoftext|>", NULL } },
    { "qwen35",  ROPE_NEOX, 1, 0, 0, 0, 0, 0, 0, 0, TOK_CHAT_CHATML,
      { "<|im_end|>", "<|endoftext|>", NULL } },
    { "qwen4exp", ROPE_NEOX, 1, 0, 0, 0, 0, 0, 0, 0, TOK_CHAT_CHATML,
      { "<|im_end|>", "<|endoftext|>", NULL } },
};

/* ---------------- engine state ---------------- */

typedef struct {
    const gguf_tensor_info *ti;
    CUdeviceptr ptr;
    int row0;        /* first row inside a fused tensor (reference path) */
    uint8_t *host;   /* lazy host copy for the double reference */
} weight;

struct llm_engine {
    gguf_context *gguf;
    const arch_def *ad;
    llm_cfg cfg;
    int ctx_max;
    float att_scale;
    float final_softcap, attn_softcap;
    int sliding_window;
    int has_rope_freqs;
    int chat_style;
    tok *tok;
    int32_t eos_ids[8];
    int n_eos;
};

static struct llm_engine E;
static int e_loaded;

static gguf_context *gguf;
static llm_cfg *cfg;
static const arch_def *ad;

static int ctx_max;
static float att_scale;

static weight w_emb, w_out_norm, w_output, w_rope_freqs;
static weight *w_attn_norm, *w_q, *w_k, *w_v, *w_o, *w_qkv,
              *w_qb, *w_kb, *w_vb, *w_q_norm, *w_k_norm,
              *w_ffn_norm, *w_gate, *w_up, *w_down, *w_gate_up,
              *w_attn_post_norm, *w_ffn_post_norm;
static weight w_ple_emb, w_ple_proj, w_ple_norm;
static weight *w_inp_gate, *w_proj, *w_ple_post_norm, *w_layer_scale;
typedef struct {
    int swa, hd, kv_source, ff;
    float rope_base;
} g4_layer;
static g4_layer g4_layers[64];
static int g4_ple, g4_producer;
static CUdeviceptr g4ple, g4u, d_ple_scale, d_ones4;
static CUdeviceptr d_emb_src, d_ple_src;
static uint8_t *g4_ple_raw;
static int q4_packed, q6_packed;
/* Q6_K 212-byte padded layout (4-byte-aligned blocks for the word-load
 * gemv); only when the padded kernels are present and the 3360-byte
 * grouped layout is not in use.  LLM_Q6PAD=0 forces the native layout. */
static int q6_pad;

/* Qwen3.5: gated delta net layers, with gated full attention on every
 * full_attention_interval-th layer.  A delta layer keeps a recurrent state
 * (the last conv_k-1 conv inputs and an S x S matrix per value head) instead
 * of KV; only full attention layers get KV slots. */
#define Q35_MAX_LAYERS 64
static int q35_rec[Q35_MAX_LAYERS];   /* gated delta net layer */
static int q35_slot[Q35_MAX_LAYERS];  /* KV slot (attention) or state slot */
static int q35_n_attn, q35_n_rec, q35_nextn;
static int q35_conv_k, q35_S, q35_hk, q35_hv, q35_rot;
static weight *w_ssm_qkv, *w_ssm_z, *w_ssm_conv, *w_ssm_dt, *w_ssm_a,
              *w_ssm_alpha, *w_ssm_beta, *w_ssm_norm, *w_ssm_out;
static weight *w_qg;   /* device alias: the gate rows of attn_q */
static CUdeviceptr q35_conv, q35_ssm;   /* recurrent state, all delta layers */
static CUdeviceptr bc35, bz35, bal35, bbe35, bo35, bqg35;   /* T-row scratch */
/* A verifying step of up to Q35_VERIFY_T tokens also keeps the state after
 * each of its first T-1 tokens, so that the tokens past an accepted prefix
 * can be taken back (q35_keep) */
#define Q35_VERIFY_T 4
static CUdeviceptr q35_conv_snap, q35_ssm_snap;
static int q35_last_T;   /* tokens of the last snapshotting step, 0: none */
/* MTP (multi-token prediction) block: a full attention layer at index
 * n_layers with its own KV slot.  At position p it reads the trunk's final
 * hidden row of p-1 and the token at p, and predicts the token at p+1.  With
 * q35_mtp_on every trunk step also runs it over the same positions
 * ("catch-up"), so its KV covers the sequence when drafting starts. */
static int q35_mtp;           /* MTP block bound */
static int q35_mtp_on;        /* catch-up runs with every trunk step */
static int q35_mtp_user;      /* llm_mtp(): catch-up outside generation */
static weight w_eh_proj, w_enorm, w_hnorm, w_shnorm, w_mtp_head, w_draft_head;
static int32_t *q35_draft_ids;   /* token id of each draft head row */
static int q35_n_draft;
static CUdeviceptr q35_hrows;    /* trunk final hidden rows of the last step */
static CUdeviceptr q35_hprev;    /* hidden row of the last kept position */
static CUdeviceptr q35_hin, q35_cat;   /* MTP input rows: h and [e; h] */
static int q35_mtp_cov;          /* MTP KV holds positions [0, cov) */
static int q35_last_pos0;        /* first position of the last snapshotting step */
/* Prompt reuse (Tandem's agent checkpoints): the delta layers' state exists
 * for one position only, so resuming a prompt needs a copy of it taken
 * where the next prompt will diverge.  A checkpoint holds the state of every
 * delta layer after pos tokens and, with MTP, the hidden row of pos-1. */
typedef struct {
    int pos;         /* tokens the state covers; 0: unused */
    int mtp_cov;     /* MTP KV (and the hidden row) good for [0, mtp_cov) */
    unsigned seq;    /* creation order, for eviction */
    CUdeviceptr conv, ssm, h;
} q35_ckpt;
#define Q35_CKPT_MAX 16
static q35_ckpt q35_ck[Q35_CKPT_MAX];
static int q35_n_ck;             /* LLM_CKPT (default 4) */
static unsigned q35_ck_seq;
static int q35_live;             /* the live state is exact at this position; -1 no */
static int q35_ck_div, q35_ck_end;   /* checkpoints this prefill takes; -1 none */

/* Qwen4-exp ("qwen4exp", the q4o engine): the residual is hc parallel streams
 * of n_embd (hyper-connections); a mixer collapses them for each block and a
 * combine folds the block back into every stream.  Layers are gated delta net
 * (ssm_conv1d.weight present) or QSA full attention, every layer's FFN is a
 * mixture of experts.  The delta-net dims and recurrent state reuse the q35
 * slots (q35_S/hk/hv/conv_k/rot, q35_conv/q35_ssm, q35_n_rec/n_attn): the
 * kernels and the state layout are identical.  The dense skeleton (hc mixers
 * + delta net + QSA attention + output head) and the MoE mixture run: the
 * mixture has the stage-3 correctness path (router top-k, per-token expert
 * reads dequantized to F32 rows, shared expert) and the stage-9 perf path
 * (i-quant experts upload QUANTIZED and dequantize inside the iq*_gemv
 * family, no F32 expansion; LLM_Q4E_IQ_GEMV_OFF=1 forces the correctness
 * path); the QSA
 * lightning indexer (stage 4) pools raw keys into block keys, scores them
 * and attends over the selected cells; the PLE n-gram path (stage 6)
 * gathers table rows, mixes a gated value into the residual and carries a
 * dilated conv window. */
#define Q4E_MAX_LAYERS 64
#define Q4E_MAX_HC 16
#define Q4E_MAX_HEADS 64     /* PLE n-gram heads */
#define Q4E_MAX_NGRAM 8
static int q4e_hc, q4e_lo;           /* hyper-connection streams / low rank */
static int q4e_rec[Q4E_MAX_LAYERS];  /* gated delta net layer */
static int q4e_slot[Q4E_MAX_LAYERS]; /* KV slot (attention) or state slot */
static int q4e_idx_dim, q4e_idx_heads, q4e_idx_topk;
static int q4e_kpool[Q4E_MAX_LAYERS];   /* compress_ratios, 0: no indexer */
static int q4e_n_expert, q4e_n_used, q4e_nextn;
static int q4e_ff_sh;                /* shared expert FF (tensor dims) */
/* PLE (stage 6): config read, per-layer weights resident; the table
 * per_layer_token_embd.weight is bound from the main GGUF when present,
 * else loaded from an external "ngram-" shard (gguf_ple). */
static int q4e_ple_dim, q4e_ple_ngram, q4e_ple_hpn, q4e_ple_conv, q4e_ple_eos;
static int q4e_ple_nheads;
static int q4e_ple_layer[Q4E_MAX_LAYERS];
static uint64_t q4e_ple_mult[Q4E_MAX_NGRAM];
static uint64_t q4e_ple_hoff[Q4E_MAX_HEADS], q4e_ple_hvocab[Q4E_MAX_HEADS];
/* routed experts: NOT uploaded.  Per layer and per gate/up/down the 3-D
 * tensor plus the byte size of one expert slice; expert e's bytes start at
 * e*nbytes inside the tensor (q4o tensor_index.cpp make_range).  The MoE
 * correctness path reads them per token through gguf_tensor_read. */
typedef struct {
    const gguf_tensor_info *ti;
    uint64_t nbytes;                 /* bytes of one expert */
} q4e_expert_range;
static q4e_expert_range q4e_exps[Q4E_MAX_LAYERS][3];  /* gate, up, down */
/* per-layer hc mixers, MoE router / shared expert, QSA indexer, PLE */
static weight *w_hc_attn_norm, *w_hc_attn_down, *w_hc_attn_up,
              *w_hc_ffn_norm, *w_hc_ffn_down, *w_hc_ffn_up,
              *w_router, *w_shexp_gate, *w_shexp_up, *w_shexp_down,
              *w_shexp_ginp, *w_idx_q, *w_idx_k, *w_idx_qn, *w_idx_kn,
              *w_ple_key, *w_ple_value, *w_ple_nk, *w_ple_nq, *w_ple_nc,
              *w_ple_conv;
static weight w_ohc_norm, w_ohc_down, w_ohc_up;   /* output head mixer */
/* wide-residual scratch: device planes plus the host mirrors the hc ops run
 * on (host C twins of q4o cpu_backend hc_lo_post / hc_mix / hc_combine) */
static CUdeviceptr q4e_res, q4e_xn, q4e_dlo, q4e_act, q4e_gate;
static float *q4e_hres, *q4e_hxn, *q4e_hgate, *q4e_hcur, *q4e_hblk,
             *q4e_hlo, *q4e_hact;
/* MoE correctness-path scratch (stage 3): q4e_mw stages one expert's gate+up
 * F32 rows (the down rows reuse its front), q4e_mo the gate/up projection
 * outputs, q4e_mh the silu_mul vector, q4e_md one down output, q4e_ml the
 * router logits.  Host mirrors: q4e_hraw the raw expert slice read from the
 * GGUF, q4e_hf its dequantized F32 rows, q4e_ho/q4e_hh the projection
 * vectors, q4e_hd the k down outputs, q4e_hmoe the mixture, q4e_hlog the
 * router logits. */
static CUdeviceptr q4e_mw, q4e_mo, q4e_mh, q4e_md, q4e_ml;
static float *q4e_hf, *q4e_ho, *q4e_hh, *q4e_hd, *q4e_hmoe, *q4e_hlog;
/* stage-9 device router (q4o route_topk_device): q4e_rids/q4e_rw receive the
 * k selected expert ids + k renormalized weights from the route_topk kernel,
 * so decode reads back 2*k*4 bytes instead of n_expert logits.  0 until the
 * kernel is present; LLM_Q4E_DEV_ROUTE_OFF=1 forces the host selection.
 * q4e_dev_route_calls counts device selections (selftest hook). */
static CUdeviceptr q4e_rids, q4e_rw;
static uint64_t q4e_dev_route_calls;
static uint8_t *q4e_hraw;
/* stage-9 perf path: q4e_mq stages one expert's QUANTIZED [gate][up][down]
 * slot for the on-the-fly dequant GEMV (the iq*_gemv family, see iq_gemvs
 * below); each kernel's codebook is uploaded as a kernel param.  Both 0
 * when no i-quant kernel/expert pair is present (the host-dequant -> F32
 * GEMV correctness path stays the fallback, LLM_Q4E_IQ_GEMV_OFF=1 forces
 * it). */
static CUdeviceptr q4e_mq;
/* stage-9 group GEMV (q4o matvec_group / forward_stage): q4e_mqg stages ALL
 * selected experts' quantized [gate][up][down] slots contiguously (one
 * HtoD), q4e_mog/q4e_mhg/q4e_mdg the count*rows gate+up / silu_mul hidden /
 * down planes, d_woff/d_xoff the uploaded byte-offset arrays (w_off[m] into
 * q4e_mqg, x_off[m] into the x plane).  Host mirrors: q4e_hrawg the gathered
 * slots, q4e_hog/q4e_hhg the projection vectors.  All 0 when no group
 * kernel is present; the per-expert iq*_gemv path stays the fallback
 * (LLM_Q4E_IQ_GROUP_OFF=1 forces it).  q4e_grp_calls counts group dispatch
 * pairs (selftest hook). */
static CUdeviceptr q4e_mqg, q4e_mog, q4e_mhg, q4e_mdg, d_woff, d_xoff;
static uint8_t *q4e_hrawg;
static float *q4e_hog, *q4e_hhg;
static uint64_t q4e_grp_calls;
/* QSA lightning indexer (stage 4, q4o attention.cpp): per-QSA-layer raw-key
 * ring (2*kpool rows of idx_dim, slot = pos % (2*kpool)) and pooled-block
 * cache (mean of the raw keys -> index_k_norm -> rope at the block's first
 * position), host F32 like the hc ops.  Past the identity regime the chosen
 * cells' K/V rows are gathered into q4e_gK/q4e_gV in selection order so the
 * existing GQA kernel attends over the compact cell list unchanged.
 * LLM_Q4E_IDX_OFF forces the dense identity path (A/B knob, the q4o
 * Q4O_NEWEST_BLOCK_OFF precedent). */
#define Q4E_RECENCY_BLOCKS 8   /* q4o attention.cpp kRecencyBlocks */
static float *q4e_iring[Q4E_MAX_LAYERS], *q4e_ipool[Q4E_MAX_LAYERS];
static CUdeviceptr q4e_ik, q4e_iq, q4e_gK, q4e_gV;
static float *q4e_hik, *q4e_hiq, *q4e_hscore;
static int *q4e_hcells;
static int q4e_cells_max;      /* upper bound on the selected cell count */
/* stage-9 device indexer (q4o idx_pool / idx_scores): the block pooling and
 * the per-block scoring run on the device, the host keeps the small
 * selection (top blocks + tail + recency) reading back n_pool scores.
 * q4e_iraw stages the completing block's kpool raw rows (the host ring stays
 * authoritative), q4e_dipool[l] mirrors the pooled-block cache on device
 * (q4e_dipool_n[l] leading blocks valid; a host-pooled block shrinks it, the
 * device path repairs the prefix from the host mirror), q4e_dkn/q4e_dqn the
 * resident F32 norm weights, q4e_iqn the normed+roped query, q4e_dscore the
 * scores.  LLM_Q4E_IDX_DEV_OFF=1 forces the host pooling/scoring (A/B knob,
 * the DEV_ROUTE_OFF precedent); q4e_idx_dev_calls counts device dispatches
 * (selftest hook). */
#define Q4E_IDX_MAX_Q 2048     /* idx_scores IH*D ceiling (kernel shared cap) */
static CUdeviceptr q4e_iraw, q4e_iqn, q4e_dscore;
static CUdeviceptr q4e_dipool[Q4E_MAX_LAYERS], q4e_dkn[Q4E_MAX_LAYERS],
                   q4e_dqn[Q4E_MAX_LAYERS];
static int q4e_dipool_n[Q4E_MAX_LAYERS];
static uint64_t q4e_idx_dev_calls;
/* PLE n-gram state (stage 6, q4o ple.cpp / engine.cpp): the table shard
 * (gguf_ple == gguf when the main file carries the table), the per-token
 * history ple_hist and the ONE dilated conv window shared by every PLE
 * layer (q4o's single PleState): [HCD][(conv_kernel-1)*ngram_size] columns,
 * oldest first.  Host scratch mirrors PleLayer::forward: gathered rows,
 * key/value GEMV outputs, kn/qn, gated/normed streams, conv weights/out.
 * LLM_Q4E_PLE_OFF forces the no-PLE path (A/B knob, the IDX_OFF precedent). */
static gguf_context *gguf_ple;
static char llm_model_path[1024];
static int32_t q4e_ple_hist[Q4E_MAX_NGRAM];
static uint32_t q4e_ple_ctx[Q4E_MAX_NGRAM], q4e_ple_rowidx[Q4E_MAX_HEADS];
static float *q4e_ple_convst;   /* [HCD][hist] conv window, all PLE layers */
static float *q4e_ple_embf, *q4e_ple_kh, *q4e_ple_vh, *q4e_ple_kn,
             *q4e_ple_qn, *q4e_ple_g, *q4e_ple_n, *q4e_ple_cw, *q4e_ple_co;
static uint8_t *q4e_ple_raw;    /* one table row, read per head */
static CUdeviceptr q4e_ple_dx, q4e_ple_kd, q4e_ple_vd;

/* ---------------- config ---------------- */

static int is_q4e(void);

static int cfg_read(void)
{
    char key[96];
    uint64_t v;
    float f;
#define KEY(suf) (snprintf(key, sizeof(key), "%s.%s", ad->arch, suf), key)
#define CFG_U(suf, field, def) do { \
        if (gguf_u64(gguf, KEY(suf), &v)) cfg->field = (int)v; \
        else if ((def) >= 0) cfg->field = (def); \
        else { printf("llm: missing %s\n", key); return 0; } \
    } while (0)
    CFG_U("block_count", n_layers, -1);
    CFG_U("embedding_length", n_embd, -1);
    /* qwen4exp has no feed_forward_length: n_ff comes from the 3-D
     * ffn_gate_exps tensor dims (q4e_config) */
    if (!is_q4e()) {
        if (gguf_u64(gguf, KEY("feed_forward_length"), &v)) {
            cfg->n_ff = (int)v;
        } else {
            const gguf_kv *ffa = gguf_kv_find(gguf, KEY("feed_forward_length"));
            int max_ff = 0;
            if (ffa && ffa->type == GGUF_TYPE_ARRAY && ffa->v.arr.count > 0) {
                for (uint64_t i = 0; i < ffa->v.arr.count; i++) {
                    int fv = 0;
                    if (ffa->v.arr.elem_type == GGUF_TYPE_UINT32)
                        fv = (int)((const uint32_t *)ffa->v.arr.data)[i];
                    else if (ffa->v.arr.elem_type == GGUF_TYPE_INT32)
                        fv = ((const int32_t *)ffa->v.arr.data)[i];
                    else if (ffa->v.arr.elem_type == GGUF_TYPE_UINT64)
                        fv = (int)((const uint64_t *)ffa->v.arr.data)[i];
                    if (fv > max_ff)
                        max_ff = fv;
                }
            }
            if (max_ff > 0)
                cfg->n_ff = max_ff;
            else {
                printf("llm: missing %s\n", key);
                return 0;
            }
        }
    }
    CFG_U("attention.head_count", n_head, -1);
    CFG_U("attention.head_count_kv", n_head_kv, cfg->n_head);
    CFG_U("attention.key_length", head_dim, cfg->n_embd / cfg->n_head);
    CFG_U("context_length", ctx_len, -1);
#undef CFG_U
    if (gguf_u64(gguf, KEY("attention.value_length"), &v) &&
        (int)v != cfg->head_dim) {
        printf("llm: value_length != key_length unsupported\n");
        return 0;
    }
    cfg->rope_theta = 10000.0f;
    if (gguf_f32(gguf, KEY("rope.freq_base"), &f))
        cfg->rope_theta = f;
    cfg->rms_eps = 1e-6f;
    if (gguf_f32(gguf, KEY("attention.layer_norm_rms_epsilon"), &f))
        cfg->rms_eps = f;
    const gguf_kv *toks = gguf_kv_find(gguf, "tokenizer.ggml.tokens");
    cfg->n_vocab = toks && toks->type == GGUF_TYPE_ARRAY ?
                  (int)toks->v.arr.count : 0;
    if (cfg->n_vocab == 0) {
        const gguf_tensor_info *ti = gguf_tensor_find(gguf, "token_embd.weight");
        if (ti && ti->n_dims == 2)
            cfg->n_vocab = (int)ti->dims[1];
    }
    E.final_softcap = E.attn_softcap = 0;
    if (ad->softcaps) {
        if (gguf_f32(gguf, KEY("final_logit_softcapping"), &f))
            E.final_softcap = f;
        if (gguf_f32(gguf, KEY("attn_logit_softcapping"), &f))
            E.attn_softcap = f;
    }
    E.sliding_window = 0;
    if (gguf_u64(gguf, KEY("attention.sliding_window"), &v) && v > 0)
        E.sliding_window = (int)v;
    /* Gemma-2 scales attention by 1/sqrt(query_pre_attn_scalar), not hd */
    float qpas = 0;
    if (!gguf_f32(gguf, KEY("attention.query_pre_attn_scalar"), &f) &&
        !gguf_f32(gguf, KEY("query_pre_attn_scalar"), &f))
        f = 0;
    qpas = f;
    att_scale = 1.0f / sqrtf(qpas > 0 ? qpas : (float)cfg->head_dim);
    const char *rsc = gguf_str(gguf, KEY("rope.scaling.type"));
    E.has_rope_freqs = gguf_tensor_find(gguf, "rope_freqs.weight") != NULL;
    if (rsc && strcmp(rsc, "none") != 0 && !E.has_rope_freqs) {
        printf("llm: rope scaling '%s' unsupported (need rope_freqs.weight)\n",
               rsc);
        return 0;
    }
    if (cfg->n_layers <= 0 || cfg->n_embd <= 0 || cfg->n_head_kv <= 0 ||
        cfg->n_head % cfg->n_head_kv != 0 || cfg->n_vocab <= 0 ||
        cfg->n_embd % 256 != 0 ||
        (!is_q4e() && cfg->n_ff % 256 != 0) ||
        (cfg->n_head * cfg->head_dim) % 256 != 0) {
        printf("llm: unsupported config (dims must be multiples of 256 "
               "for quantized GEMV)\n");
        return 0;
    }
    return 1;
#undef KEY
}

static int is_g4(void)
{
    return strcmp(ad->arch, "gemma4") == 0;
}

static int is_q35(void)
{
    return strcmp(ad->arch, "qwen35") == 0;
}

static int q35_config(void)
{
    if (!is_q35())
        return 1;
    uint64_t v;
#define Q35_U(key, dst) do { \
        if (!gguf_u64(gguf, "qwen35." key, &v)) { \
            printf("llm: missing qwen35.%s\n", key); \
            return 0; \
        } \
        dst = (int)v; \
    } while (0)
    Q35_U("ssm.conv_kernel", q35_conv_k);
    Q35_U("ssm.state_size", q35_S);
    Q35_U("ssm.group_count", q35_hk);
    Q35_U("ssm.time_step_rank", q35_hv);
    int inner;
    Q35_U("ssm.inner_size", inner);
#undef Q35_U
    q35_nextn = gguf_u64(gguf, "qwen35.nextn_predict_layers", &v) ? (int)v : 0;
    q35_rot = gguf_u64(gguf, "qwen35.rope.dimension_count", &v) ?
              (int)v : cfg->head_dim;
    /* the MTP blocks follow the trunk; they are not trunk layers */
    cfg->n_layers -= q35_nextn;
    int L = cfg->n_layers;
    if (L <= 0 || L > Q35_MAX_LAYERS || q35_nextn < 0 ||
        q35_conv_k < 2 || q35_conv_k > 8 || q35_S <= 0 || q35_hk <= 0 ||
        q35_hv % q35_hk != 0 || inner != q35_hv * q35_S ||
        inner % 256 != 0 || q35_rot <= 0 || q35_rot > cfg->head_dim ||
        q35_rot % 2 != 0) {
        printf("llm: unsupported qwen35 config\n");
        return 0;
    }
    const gguf_kv *rl = gguf_kv_find(gguf, "qwen35.attention.recurrent_layers");
    const uint8_t *rb = rl && rl->type == GGUF_TYPE_ARRAY &&
                        rl->v.arr.elem_type == GGUF_TYPE_BOOL &&
                        rl->v.arr.count >= (uint64_t)L ?
                        (const uint8_t *)rl->v.arr.data : NULL;
    int interval = gguf_u64(gguf, "qwen35.full_attention_interval", &v) ?
                   (int)v : 4;
    if (!rb && interval <= 0)
        return 0;
    q35_n_attn = q35_n_rec = 0;
    for (int l = 0; l < L; l++) {
        q35_rec[l] = rb ? rb[l] != 0 : (l + 1) % interval != 0;
        q35_slot[l] = q35_rec[l] ? q35_n_rec++ : q35_n_attn++;
    }
    if (q35_n_attn == 0)
        return 0;
    /* the MTP blocks: full attention, KV slots after the trunk's */
    if (L + q35_nextn > Q35_MAX_LAYERS)
        return 0;
    for (int m = 0; m < q35_nextn; m++) {
        q35_rec[L + m] = 0;
        q35_slot[L + m] = q35_n_attn + m;
    }
    q35_mtp = 0;
    return 1;
}

/* per-layer weight arrays: the trunk plus, on qwen35, its MTP blocks */
static int layer_count_all(void)
{
    return cfg->n_layers + (is_q35() ? q35_nextn : 0);
}

static int is_q4e(void)
{
    return strcmp(ad->arch, "qwen4exp") == 0;
}

/* read a GGUF scalar array into uint64s; 0 when the key is absent, -1 on error */
static int q4e_arr(const char *key, uint64_t *out, int max, int *n)
{
    const gguf_kv *kv = gguf_kv_find(gguf, key);
    if (!kv || kv->type != GGUF_TYPE_ARRAY)
        return 0;
    uint64_t cnt = kv->v.arr.count;
    if (cnt > (uint64_t)max) {
        printf("llm: %s: %llu entries > %d\n", key,
               (unsigned long long)cnt, max);
        return -1;
    }
    const uint8_t *p = (const uint8_t *)kv->v.arr.data;
    for (uint64_t i = 0; i < cnt; i++) {
        switch (kv->v.arr.elem_type) {
        case GGUF_TYPE_UINT8:   out[i] = p[i]; break;
        case GGUF_TYPE_INT8:    out[i] = (uint64_t)(int64_t)((const int8_t *)p)[i]; break;
        case GGUF_TYPE_UINT16:  out[i] = ((const uint16_t *)p)[i]; break;
        case GGUF_TYPE_INT16:   out[i] = (uint64_t)(int64_t)((const int16_t *)p)[i]; break;
        case GGUF_TYPE_UINT32:  out[i] = ((const uint32_t *)p)[i]; break;
        case GGUF_TYPE_INT32:   out[i] = (uint64_t)(int64_t)((const int32_t *)p)[i]; break;
        case GGUF_TYPE_UINT64:  out[i] = ((const uint64_t *)p)[i]; break;
        case GGUF_TYPE_INT64:   out[i] = (uint64_t)((const int64_t *)p)[i]; break;
        case GGUF_TYPE_FLOAT32: out[i] = (uint64_t)((const float *)p)[i]; break;
        default:
            printf("llm: %s: bad array element type %u\n", key,
                   kv->v.arr.elem_type);
            return -1;
        }
    }
    *n = (int)cnt;
    return 1;
}

/* expert tensors are dequantized to F32 rows on the host (the stage-3
 * correctness path): every type ggml_dequantize supports is allowed */
static int q4e_expert_type(uint32_t t)
{
    switch (t) {
    case GGML_TYPE_F32: case GGML_TYPE_F16: case GGML_TYPE_BF16:
    case GGML_TYPE_Q4_0: case GGML_TYPE_Q8_0:
    case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K:
    case GGML_TYPE_IQ4_NL: case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ2_XS:
    case GGML_TYPE_IQ2_S: case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ3_S:
    case GGML_TYPE_IQ1_S: case GGML_TYPE_IQ1_M: case GGML_TYPE_IQ4_XS:
        return 1;
    default:
        return 0;
    }
}

/* qwen4exp config (q4o HcConfig / AttnConfig / DeltaNetConfig / PleConfig /
 * TensorIndex from_meta).  The delta-net dims land in the shared q35 slots:
 * the kernels, the state layout and the reset are the same. */
static int q4e_config(void)
{
    if (!is_q4e())
        return 1;
    uint64_t v;
    char name[96];
#define Q4E_U(key, dst) do { \
        if (!gguf_u64(gguf, "qwen4exp." key, &v)) { \
            printf("llm: missing qwen4exp.%s\n", key); \
            return 0; \
        } \
        dst = (int)v; \
    } while (0)
    Q4E_U("hyper_connection.count", q4e_hc);
    Q4E_U("hyper_connection.low_rank", q4e_lo);
    Q4E_U("ssm.conv_kernel", q35_conv_k);
    Q4E_U("ssm.state_size", q35_S);
    Q4E_U("ssm.group_count", q35_hk);
    Q4E_U("ssm.time_step_rank", q35_hv);
    int inner;
    Q4E_U("ssm.inner_size", inner);
    Q4E_U("attention.indexer.key_length", q4e_idx_dim);
    Q4E_U("attention.indexer.head_count", q4e_idx_heads);
    Q4E_U("attention.indexer.top_k", q4e_idx_topk);
    Q4E_U("expert_count", q4e_n_expert);
    Q4E_U("expert_used_count", q4e_n_used);
    q4e_nextn = gguf_u64(gguf, "qwen4exp.nextn_predict_layers", &v) ?
                (int)v : 0;
    q35_rot = gguf_u64(gguf, "qwen4exp.rope.dimension_count", &v) ?
              (int)v : cfg->head_dim;
    /* the MTP (nextn) blocks follow the trunk; stage 1 does not run them */
    cfg->n_layers -= q4e_nextn;
    int L = cfg->n_layers;
    if (L <= 0 || L > Q4E_MAX_LAYERS || q4e_nextn < 0 ||
        q4e_hc < 2 || q4e_hc > Q4E_MAX_HC || q4e_lo <= 0 ||
        (q4e_hc * cfg->n_embd) % 256 != 0 ||
        q35_conv_k < 2 || q35_conv_k > 8 || q35_S <= 0 || q35_hk <= 0 ||
        q35_hv % q35_hk != 0 || inner != q35_hv * q35_S ||
        inner % 256 != 0 || q35_rot <= 0 || q35_rot > cfg->head_dim ||
        q35_rot % 2 != 0 || q4e_idx_dim <= 0 || q4e_idx_heads <= 0 ||
        q4e_idx_topk <= 0 || q4e_n_expert <= 0 || q4e_n_used <= 0 ||
        q4e_n_used > 16 || q4e_n_used > q4e_n_expert) {
        printf("llm: unsupported qwen4exp config\n");
        return 0;
    }
    if (q4e_nextn > 0)
        printf("llm: qwen4exp nextn blocks present but not run (stage 1)\n");
    /* per-layer kpool (attention.compress_ratios); 0: no indexer */
    int ncr = 0;
    uint64_t cr[Q4E_MAX_LAYERS];
    if (q4e_arr("qwen4exp.attention.compress_ratios", cr, Q4E_MAX_LAYERS,
                &ncr) != 1) {
        printf("llm: missing/bad qwen4exp.attention.compress_ratios\n");
        return 0;
    }
    if (ncr < L) {
        printf("llm: compress_ratios has %d < %d entries\n", ncr, L);
        return 0;
    }
    /* layer kind: ssm_conv1d.weight present -> delta net, else QSA attention
     * (q4o engine.cpp layer detection) */
    q35_n_attn = q35_n_rec = 0;
    for (int l = 0; l < L; l++) {
        snprintf(name, sizeof(name), "blk.%d.ssm_conv1d.weight", l);
        q4e_rec[l] = gguf_tensor_find(gguf, name) != NULL;
        q4e_slot[l] = q4e_rec[l] ? q35_n_rec++ : q35_n_attn++;
        q4e_kpool[l] = (int)cr[l];
        if (!q4e_rec[l] && q4e_kpool[l] < 2) {
            printf("llm: blk.%d QSA layer needs compress_ratios >= 2\n", l);
            return 0;
        }
    }
    q35_nextn = 0;   /* no MTP catch-up on qwen4exp (stage 1) */
    q35_mtp = 0;
    /* n_ff from the routed expert tensor dims, not metadata: gate/up are
     * [E, FF, n_expert], down [FF, E, n_expert].  The correctness path
     * dequantizes to F32 rows before the GEMV, so FF need not be %256;
     * quantized rows must still be whole blocks (dims[0] % block_size). */
    cfg->n_ff = 0;
    memset(q4e_exps, 0, sizeof(q4e_exps));
    for (int l = 0; l < L; l++) {
        static const char *const suf[3] = {
            "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"
        };
        for (int g = 0; g < 3; g++) {
            snprintf(name, sizeof(name), "blk.%d.%s", l, suf[g]);
            const gguf_tensor_info *ti = gguf_tensor_find(gguf, name);
            if (!ti || ti->n_dims != 3 ||
                (int)ti->dims[2] != q4e_n_expert) {
                printf("llm: missing/malformed %s\n", name);
                return 0;
            }
            int K = g == 2 ? cfg->n_ff : cfg->n_embd;
            int N = g == 2 ? cfg->n_embd : cfg->n_ff;
            if (g == 0 && cfg->n_ff == 0) {
                cfg->n_ff = (int)ti->dims[1];
                K = cfg->n_embd;
                N = cfg->n_ff;
            }
            if (cfg->n_ff <= 0 || (int)ti->dims[0] != K ||
                (int)ti->dims[1] != N) {
                printf("llm: bad expert dims %s\n", name);
                return 0;
            }
            uint64_t nb = gguf_tensor_nbytes(ti);
            if (nb % (uint64_t)q4e_n_expert != 0) {
                printf("llm: expert tensor %s not divisible by E\n", name);
                return 0;
            }
            uint32_t bs = ggml_block_size(ti->type);
            if (!q4e_expert_type(ti->type) || bs == 0 ||
                ti->dims[0] % bs != 0) {
                printf("llm: unsupported expert type/rows %s (%s)\n", name,
                       ggml_type_name(ti->type));
                return 0;
            }
            q4e_exps[l][g].ti = ti;
            q4e_exps[l][g].nbytes = nb / (uint64_t)q4e_n_expert;
        }
    }
    if (cfg->n_ff <= 0) {
        printf("llm: qwen4exp has no routed experts\n");
        return 0;
    }
    /* PLE (optional as a group; the gather itself is stage 6) */
    q4e_ple_ngram = 0;
    memset(q4e_ple_layer, 0, sizeof(q4e_ple_layer));
    if (gguf_u64(gguf, "qwen4exp.ple.ngram_size", &v)) {
        q4e_ple_ngram = (int)v;
        Q4E_U("embedding_length_per_layer_input", q4e_ple_dim);
        Q4E_U("ple.heads_per_ngram", q4e_ple_hpn);
        Q4E_U("ple.conv_kernel", q4e_ple_conv);
        Q4E_U("ple.eos_token_id", q4e_ple_eos);
        q4e_ple_nheads = (q4e_ple_ngram - 1) * q4e_ple_hpn;
        int nm = 0, no = 0, nv2 = 0, nl = 0;
        uint64_t pl[Q4E_MAX_LAYERS];
        if (q4e_ple_ngram < 2 || q4e_ple_ngram > Q4E_MAX_NGRAM ||
            q4e_ple_hpn <= 0 || q4e_ple_conv < 2 || q4e_ple_dim <= 0 ||
            q4e_ple_nheads > Q4E_MAX_HEADS ||
            q4e_ple_dim * q4e_ple_nheads != cfg->n_embd ||
            q4e_arr("qwen4exp.ple.layer_multipliers", q4e_ple_mult,
                    Q4E_MAX_NGRAM, &nm) != 1 || nm != q4e_ple_ngram ||
            q4e_arr("qwen4exp.ple.head_offsets", q4e_ple_hoff,
                    Q4E_MAX_HEADS, &no) != 1 || no != q4e_ple_nheads ||
            q4e_arr("qwen4exp.ple.head_vocab_sizes", q4e_ple_hvocab,
                    Q4E_MAX_HEADS, &nv2) != 1 || nv2 != q4e_ple_nheads ||
            q4e_arr("qwen4exp.ple.layers", pl, Q4E_MAX_LAYERS, &nl) != 1 ||
            nl == 0) {
            printf("llm: bad qwen4exp PLE config\n");
            return 0;
        }
        for (int i = 0; i < nl; i++) {
            if (pl[i] >= (uint64_t)L) {
                printf("llm: ple.layers entry out of range\n");
                return 0;
            }
            q4e_ple_layer[pl[i]] = 1;
        }
    }
#undef Q4E_U
    return 1;
}

/* forward declarations for quantized GEMV availability checked at upload */
static CUfunction f_q8_0_gemv, f_q5k_gemv, f_q8_0_row, f_q5k_row,
                  f_q4_0_gemv, f_q4_1_gemv;
static int packed_gemv;

/* The GGUF type stays available for host reads. Upload and device consumers
 * use the resident type, including slices and a tied embedding/output head. */
static uint32_t device_weight_type(const gguf_tensor_info *ti)
{
    uint32_t type = ti->type;
    if (type == GGML_TYPE_BF16)
        return GGML_TYPE_F32;
    if (is_q4e() && type != GGML_TYPE_Q4_K && type != GGML_TYPE_Q6_K &&
        q4e_expert_type(type))
        return GGML_TYPE_F32;
    /* Q4_0/Q4_1 stay packed only when their GEMV kernel is present. */
    if (type == GGML_TYPE_Q4_0 && !f_q4_0_gemv)
        return GGML_TYPE_F32;
    if (type == GGML_TYPE_Q4_1 && !f_q4_1_gemv)
        return GGML_TYPE_F32;
    if (type != GGML_TYPE_Q8_0 && type != GGML_TYPE_Q5_K)
        return type;
    /* Gemma4 PLE has its own Q5_K row consumer, independent of GEMV. */
    if (type == GGML_TYPE_Q5_K && is_g4() && ti == w_ple_emb.ti)
        return type;
    if (!packed_gemv || ti->n_dims != 2 ||
        ti->dims[0] % ggml_block_size(type) != 0 ||
        strstr(ti->name, "_norm.weight") || strstr(ti->name, ".bias") ||
        ti == w_rope_freqs.ti)
        return GGML_TYPE_F32;
    CUfunction gemv = type == GGML_TYPE_Q8_0 ? f_q8_0_gemv : f_q5k_gemv;
    CUfunction row = type == GGML_TYPE_Q8_0 ? f_q8_0_row : f_q5k_row;
    return gemv && (ti != w_emb.ti || row) ? type : GGML_TYPE_F32;}

static int g4_config(void)
{
    if (!is_g4())
        return 1;
    uint64_t v;
    float f;
    g4_ple = 0;
    if (gguf_u64(gguf, "gemma4.embedding_length_per_layer_input", &v))
        g4_ple = (int)v;
    int shared = 0;
    if (gguf_u64(gguf, "gemma4.attention.shared_kv_layers", &v))
        shared = (int)v;
    g4_producer = cfg->n_layers - shared;
    int swa_hd = cfg->head_dim / 2;
    if (gguf_u64(gguf, "gemma4.attention.key_length_swa", &v))
        swa_hd = (int)v;
    float swa_base = 10000.0f;
    if (gguf_f32(gguf, "gemma4.rope.freq_base_swa", &f))
        swa_base = f;
    const gguf_kv *pat = gguf_kv_find(gguf, "gemma4.attention.sliding_window_pattern");
    const uint8_t *pb = pat && pat->type == GGUF_TYPE_ARRAY &&
                        pat->v.arr.elem_type == GGUF_TYPE_BOOL &&
                        pat->v.arr.count == (uint64_t)cfg->n_layers ?
                        (const uint8_t *)pat->v.arr.data : NULL;
    if (g4_ple <= 0 || g4_producer < 2 || swa_hd <= 0)
        return 0;
    const gguf_kv *ffa = gguf_kv_find(gguf, "gemma4.feed_forward_length");
    for (int l = 0; l < cfg->n_layers; l++) {
        int swa = pb ? pb[l] != 0 : (l % 6) != 5;
        g4_layers[l].swa = swa;
        g4_layers[l].hd = swa ? swa_hd : cfg->head_dim;
        g4_layers[l].rope_base = swa ? swa_base : cfg->rope_theta;
        g4_layers[l].kv_source = l < g4_producer ? l :
                                 swa ? g4_producer - 2 : g4_producer - 1;
        g4_layers[l].ff = cfg->n_ff;
        if (ffa && ffa->type == GGUF_TYPE_ARRAY && (uint64_t)l < ffa->v.arr.count) {
            if (ffa->v.arr.elem_type == GGUF_TYPE_UINT32)
                g4_layers[l].ff = (int)((const uint32_t *)ffa->v.arr.data)[l];
            else if (ffa->v.arr.elem_type == GGUF_TYPE_INT32)
                g4_layers[l].ff = ((const int32_t *)ffa->v.arr.data)[l];
            else if (ffa->v.arr.elem_type == GGUF_TYPE_UINT64)
                g4_layers[l].ff = (int)((const uint64_t *)ffa->v.arr.data)[l];
        }
        if (g4_layers[l].kv_source < 0 ||
            g4_layers[l].kv_source >= g4_producer)
            return 0;
    }
    return 1;
}

/* ---------------- weight binding ---------------- */

static int weight_bind(weight *w, const char *name, int optional)
{
    w->ti = gguf_tensor_find(gguf, name);
    w->host = NULL;
    w->row0 = 0;
    w->ptr = 0;
    if (!w->ti) {
        if (!optional)
            printf("llm: missing tensor %s\n", name);
        return optional;
    }
    uint32_t t = w->ti->type;
    int ok = is_q4e() ? q4e_expert_type(t) :
             (t == GGML_TYPE_F32 || t == GGML_TYPE_BF16 || t == GGML_TYPE_Q8_0 ||
              t == GGML_TYPE_Q4_0 || t == GGML_TYPE_Q4_1 ||
              t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K || t == GGML_TYPE_Q6_K);
    if (!ok) {
        printf("llm: tensor %s: unsupported type %s\n", name, ggml_type_name(t));
        return 0;
    }
    return 1;
}

static size_t row_bytes(const weight *w, int K)
{
    uint32_t type = device_weight_type(w->ti);
    if (q6_pad && type == GGML_TYPE_Q6_K)
        return (size_t)(K / 256) * 212;
    return (size_t)(K / ggml_block_size(type)) * ggml_type_size(type);
}

/* ---- host-resident weights ----
 * A 35B checkpoint's non-expert weights expand to ~10.7 GiB of F32, which no
 * 8 GB board can hold next to a multi-GiB expert pool.  LLM_HOST_WEIGHT_MB
 * names an F32-image size threshold: tensors above it keep their native bytes
 * in host RAM and are dequantized into a bounded device scratch per GEMV.
 * The arithmetic is the same F32 GEMV, so results are bit-identical to the
 * fully resident path. */
#define W_HOST_MAX 1024
static const gguf_tensor_info *w_host_ti[W_HOST_MAX];
static uint8_t *w_host_buf[W_HOST_MAX];
static int w_host_n;
static uint64_t w_host_thresh;
static uint64_t w_host_bytes;
/* token_embd is gathered one row per token: caching the whole table would
 * pin ~1 GiB of host RAM for a 248k vocab, so its rows are read from the
 * file instead (a few KiB per token). */
static int w_emb_disk;

static int w_host_find(const gguf_tensor_info *ti)
{
    for (int i = 0; i < w_host_n; i++)
        if (w_host_ti[i] == ti)
            return i;
    return -1;
}

static void w_host_init(void)
{
    for (int i = 0; i < w_host_n; i++)
        free(w_host_buf[i]);
    w_host_n = 0;
    w_host_bytes = 0;
    w_emb_disk = 0;
    const char *e = getenv("LLM_HOST_WEIGHT_MB");
    w_host_thresh = e ? (uint64_t)(atof(e) * (double)(1u << 20)) : 0;
}

/* only GEMV-consumed matrices may stream: norms, biases and the conv kernels
 * are handed to kernels straight from their device pointer */
static int w_host_eligible(const gguf_tensor_info *ti)
{
    if (ti->n_dims < 2)
        return 0;
    if (strstr(ti->name, "norm") || strstr(ti->name, ".bias") ||
        strstr(ti->name, "conv1d") || strstr(ti->name, "rope_freqs") ||
        strstr(ti->name, "ssm_a"))
        return 0;
    return 1;
}

static int weights_bind4(void);
static int weights_bind35(void);
static int weights_bind4e(void);
static int q35_mtp_bind(void);

static int weights_bind(void)
{
    if (is_g4())
        return weights_bind4();
    if (is_q35())
        return weights_bind35();
    if (is_q4e())
        return weights_bind4e();
    char name[64];
    if (!weight_bind(&w_emb, "token_embd.weight", 0) ||
        !weight_bind(&w_out_norm, "output_norm.weight", 0))
        return 0;
    weight_bind(&w_output, "output.weight", 1);
    if (E.has_rope_freqs && !weight_bind(&w_rope_freqs, "rope_freqs.weight", 0))
        return 0;
    int L = cfg->n_layers;
#define ALLOC(arr) arr = calloc((size_t)L, sizeof(weight))
    ALLOC(w_attn_norm); ALLOC(w_q); ALLOC(w_k); ALLOC(w_v); ALLOC(w_o);
    ALLOC(w_qkv); ALLOC(w_qb); ALLOC(w_kb); ALLOC(w_vb);
    ALLOC(w_q_norm); ALLOC(w_k_norm);
    ALLOC(w_ffn_norm); ALLOC(w_gate); ALLOC(w_up); ALLOC(w_down);
    ALLOC(w_gate_up); ALLOC(w_attn_post_norm); ALLOC(w_ffn_post_norm);
    /* gemma4-only slots stay unbound (ti NULL) on other architectures, but
     * weights_upload walks every slot: allocate so the walk stays valid. */
    ALLOC(w_inp_gate); ALLOC(w_proj); ALLOC(w_ple_post_norm); ALLOC(w_layer_scale);
#undef ALLOC
    for (int l = 0; l < L; l++) {
#define BIND(arr, suf, opt) do { \
        snprintf(name, sizeof(name), "blk.%d.%s", l, suf); \
        if (!weight_bind(&arr[l], name, opt)) return 0; \
    } while (0)
        BIND(w_attn_norm, "attn_norm.weight", 0);
        if (ad->fused_qkv) {
            BIND(w_qkv, "attn_qkv.weight", 0);
            /* q/k/v are row slices of the fused tensor */
            w_q[l].ti = w_k[l].ti = w_v[l].ti = w_qkv[l].ti;
        } else {
            BIND(w_q, "attn_q.weight", 0);
            BIND(w_k, "attn_k.weight", 0);
            BIND(w_v, "attn_v.weight", 0);
        }
        BIND(w_o, "attn_output.weight", 0);
        if (ad->qkv_bias) {
            BIND(w_qb, "attn_q.bias", 0);
            BIND(w_kb, "attn_k.bias", 0);
            BIND(w_vb, "attn_v.bias", 0);
        }
        if (ad->qk_norm) {
            BIND(w_q_norm, "attn_q_norm.weight", 0);
            BIND(w_k_norm, "attn_k_norm.weight", 0);
        }
        BIND(w_ffn_norm, "ffn_norm.weight", 0);
        if (ad->fused_gate_up) {
            BIND(w_gate_up, "ffn_up.weight", 0);
            w_gate[l].ti = w_up[l].ti = w_gate_up[l].ti;
        } else {
            BIND(w_gate, "ffn_gate.weight", 0);
            BIND(w_up, "ffn_up.weight", 0);
        }
        BIND(w_down, "ffn_down.weight", 0);
        if (ad->post_norms) {
            BIND(w_attn_post_norm, "attn_post_norm.weight", 0);
            BIND(w_ffn_post_norm, "ffn_post_norm.weight", 0);
        }
#undef BIND
    }
    /* fused slice row offsets (device ptrs set after upload) */
    int QD = cfg->n_head * cfg->head_dim, KD = cfg->n_head_kv * cfg->head_dim;
    for (int l = 0; l < L; l++) {
        if (ad->fused_qkv) {
            w_k[l].row0 = QD;
            w_v[l].row0 = QD + KD;
        }
        if (ad->fused_gate_up)
            w_up[l].row0 = cfg->n_ff;
    }
    return 1;
}

static int weights_bind4(void)
{
    char name[64];
    if (!weight_bind(&w_emb, "token_embd.weight", 0) ||
        !weight_bind(&w_out_norm, "output_norm.weight", 0) ||
        !weight_bind(&w_ple_emb, "per_layer_token_embd.weight", 0) ||
        !weight_bind(&w_ple_proj, "per_layer_model_proj.weight", 0) ||
        !weight_bind(&w_ple_norm, "per_layer_proj_norm.weight", 0))
        return 0;
    weight_bind(&w_output, "output.weight", 1);
    if (!weight_bind(&w_rope_freqs, "rope_freqs.weight", 0))
        return 0;
    int L = cfg->n_layers;
    const gguf_tensor_info *ple = w_ple_emb.ti;
    if (ple->type != GGML_TYPE_Q5_K || ple->n_dims != 2 ||
        ple->dims[0] != (uint64_t)L * g4_ple || ple->dims[0] % 256 ||
        ple->dims[1] != (uint64_t)cfg->n_vocab) {
        printf("llm: invalid PLE tensor %s, expected Q5_K [%d, %d]\n",
               ple->name, L * g4_ple, cfg->n_vocab);
        return 0;
    }
#define ALLOC(arr) arr = calloc((size_t)L, sizeof(weight))
    ALLOC(w_attn_norm); ALLOC(w_q); ALLOC(w_k); ALLOC(w_v); ALLOC(w_o);
    ALLOC(w_qkv); ALLOC(w_qb); ALLOC(w_kb); ALLOC(w_vb);
    ALLOC(w_q_norm); ALLOC(w_k_norm);
    ALLOC(w_ffn_norm); ALLOC(w_gate); ALLOC(w_up); ALLOC(w_down);
    ALLOC(w_gate_up); ALLOC(w_attn_post_norm); ALLOC(w_ffn_post_norm);
    ALLOC(w_inp_gate); ALLOC(w_proj); ALLOC(w_ple_post_norm); ALLOC(w_layer_scale);
#undef ALLOC
    if (!w_attn_norm || !w_q || !w_k || !w_v || !w_o || !w_qkv ||
        !w_qb || !w_kb || !w_vb || !w_q_norm || !w_k_norm ||
        !w_ffn_norm || !w_gate || !w_up || !w_down || !w_gate_up ||
        !w_attn_post_norm || !w_ffn_post_norm || !w_inp_gate || !w_proj ||
        !w_ple_post_norm || !w_layer_scale)
        return 0;
    for (int l = 0; l < L; l++) {
#define BIND(arr, suf, opt) do { \
        snprintf(name, sizeof(name), "blk.%d.%s", l, suf); \
        if (!weight_bind(&arr[l], name, opt)) return 0; \
    } while (0)
        BIND(w_attn_norm, "attn_norm.weight", 0);
        BIND(w_q, "attn_q.weight", 0);
        BIND(w_q_norm, "attn_q_norm.weight", 0);
        BIND(w_o, "attn_output.weight", 0);
        if (l < g4_producer) {
            BIND(w_k, "attn_k.weight", 0);
            BIND(w_k_norm, "attn_k_norm.weight", 0);
            BIND(w_v, "attn_v.weight", 0);
        }
        BIND(w_attn_post_norm, "post_attention_norm.weight", 0);
        BIND(w_ffn_norm, "ffn_norm.weight", 0);
        BIND(w_gate, "ffn_gate.weight", 0);
        BIND(w_up, "ffn_up.weight", 0);
        BIND(w_down, "ffn_down.weight", 0);
        BIND(w_ffn_post_norm, "post_ffw_norm.weight", 0);
        BIND(w_inp_gate, "inp_gate.weight", 0);
        BIND(w_proj, "proj.weight", 0);
        BIND(w_ple_post_norm, "post_norm.weight", 0);
        BIND(w_layer_scale, "layer_output_scale.weight", 0);
#undef BIND
    }
    return 1;
}

/* Qwen3.5 trunk.  Its "post_attention_norm" is the pre-FFN norm (ffn_norm
 * here); the converter already folded the +1 of the zero-centred norms. */
static int weights_bind35(void)
{
    char name[64];
    if (!weight_bind(&w_emb, "token_embd.weight", 0) ||
        !weight_bind(&w_out_norm, "output_norm.weight", 0))
        return 0;
    weight_bind(&w_output, "output.weight", 1);
    int L = cfg->n_layers, LA = layer_count_all();
#define ALLOC(arr) arr = calloc((size_t)LA, sizeof(weight))
    ALLOC(w_attn_norm); ALLOC(w_q); ALLOC(w_k); ALLOC(w_v); ALLOC(w_o);
    ALLOC(w_qkv); ALLOC(w_qb); ALLOC(w_kb); ALLOC(w_vb);
    ALLOC(w_q_norm); ALLOC(w_k_norm);
    ALLOC(w_ffn_norm); ALLOC(w_gate); ALLOC(w_up); ALLOC(w_down);
    ALLOC(w_gate_up); ALLOC(w_attn_post_norm); ALLOC(w_ffn_post_norm);
    ALLOC(w_inp_gate); ALLOC(w_proj); ALLOC(w_ple_post_norm); ALLOC(w_layer_scale);
    ALLOC(w_ssm_qkv); ALLOC(w_ssm_z); ALLOC(w_ssm_conv); ALLOC(w_ssm_dt);
    ALLOC(w_ssm_a); ALLOC(w_ssm_alpha); ALLOC(w_ssm_beta); ALLOC(w_ssm_norm);
    ALLOC(w_ssm_out); ALLOC(w_qg);
#undef ALLOC
    if (!w_attn_norm || !w_q || !w_k || !w_v || !w_o || !w_qkv ||
        !w_qb || !w_kb || !w_vb || !w_q_norm || !w_k_norm ||
        !w_ffn_norm || !w_gate || !w_up || !w_down || !w_gate_up ||
        !w_attn_post_norm || !w_ffn_post_norm || !w_inp_gate || !w_proj ||
        !w_ple_post_norm || !w_layer_scale || !w_ssm_qkv || !w_ssm_z ||
        !w_ssm_conv || !w_ssm_dt || !w_ssm_a || !w_ssm_alpha ||
        !w_ssm_beta || !w_ssm_norm || !w_ssm_out || !w_qg)
        return 0;
    for (int l = 0; l < L; l++) {
#define BIND(arr, suf, opt) do { \
        snprintf(name, sizeof(name), "blk.%d.%s", l, suf); \
        if (!weight_bind(&arr[l], name, opt)) return 0; \
    } while (0)
        BIND(w_attn_norm, "attn_norm.weight", 0);
        if (q35_rec[l]) {
            BIND(w_ssm_qkv, "attn_qkv.weight", 0);
            BIND(w_ssm_z, "attn_gate.weight", 0);
            BIND(w_ssm_conv, "ssm_conv1d.weight", 0);
            BIND(w_ssm_dt, "ssm_dt.bias", 0);
            BIND(w_ssm_a, "ssm_a", 0);
            BIND(w_ssm_alpha, "ssm_alpha.weight", 0);
            BIND(w_ssm_beta, "ssm_beta.weight", 0);
            BIND(w_ssm_norm, "ssm_norm.weight", 0);
            BIND(w_ssm_out, "ssm_out.weight", 0);
            /* read as raw F32 by the conv and the delta rule */
            if (w_ssm_conv[l].ti->type != GGML_TYPE_F32 ||
                w_ssm_dt[l].ti->type != GGML_TYPE_F32 ||
                w_ssm_a[l].ti->type != GGML_TYPE_F32) {
                printf("llm: blk.%d ssm conv/dt/a must be F32\n", l);
                return 0;
            }
        } else {
            BIND(w_q, "attn_q.weight", 0);
            BIND(w_k, "attn_k.weight", 0);
            BIND(w_v, "attn_v.weight", 0);
            BIND(w_o, "attn_output.weight", 0);
            BIND(w_q_norm, "attn_q_norm.weight", 0);
            BIND(w_k_norm, "attn_k_norm.weight", 0);
        }
        BIND(w_ffn_norm, "post_attention_norm.weight", 0);
        BIND(w_gate, "ffn_gate.weight", 0);
        BIND(w_up, "ffn_up.weight", 0);
        BIND(w_down, "ffn_down.weight", 0);
#undef BIND
    }
    return q35_mtp_bind();
}

/* The first MTP block (blk.n_layers): a Qwen3.5 full attention layer plus
 * nextn.{eh_proj, enorm, hnorm, shared_head_norm}; the token embedding and
 * the LM head are the trunk's unless nextn.shared_head_head is present.  A
 * trimmed draft head (Tandem's tools/tandem/make_draft_head.py) adds
 * nextn.draft_head rows and their token ids, nextn.draft_ids.  Without the
 * block the trunk still loads; drafting by MTP is then unavailable. */
static int q35_mtp_bind(void)
{
    char name[96];
    int l = cfg->n_layers;
    q35_mtp = 0;
    if (q35_nextn < 1)
        return 1;
#define NX(suf) (snprintf(name, sizeof(name), "blk.%d.%s", l, suf), name)
    if (!gguf_tensor_find(gguf, NX("attn_norm.weight")) ||
        !gguf_tensor_find(gguf, NX("nextn.eh_proj.weight"))) {
        printf("llm: qwen35 MTP block absent, MTP drafting unavailable\n");
        return 1;
    }
    if (gguf_tensor_find(gguf, NX("nextn.embed_tokens.weight"))) {
        printf("llm: MTP with its own embed_tokens unsupported, MTP off\n");
        return 1;
    }
    if (!weight_bind(&w_attn_norm[l], NX("attn_norm.weight"), 0) ||
        !weight_bind(&w_q[l], NX("attn_q.weight"), 0) ||
        !weight_bind(&w_k[l], NX("attn_k.weight"), 0) ||
        !weight_bind(&w_v[l], NX("attn_v.weight"), 0) ||
        !weight_bind(&w_o[l], NX("attn_output.weight"), 0) ||
        !weight_bind(&w_q_norm[l], NX("attn_q_norm.weight"), 0) ||
        !weight_bind(&w_k_norm[l], NX("attn_k_norm.weight"), 0) ||
        !weight_bind(&w_ffn_norm[l], NX("post_attention_norm.weight"), 0) ||
        !weight_bind(&w_gate[l], NX("ffn_gate.weight"), 0) ||
        !weight_bind(&w_up[l], NX("ffn_up.weight"), 0) ||
        !weight_bind(&w_down[l], NX("ffn_down.weight"), 0) ||
        !weight_bind(&w_eh_proj, NX("nextn.eh_proj.weight"), 0) ||
        !weight_bind(&w_enorm, NX("nextn.enorm.weight"), 0) ||
        !weight_bind(&w_hnorm, NX("nextn.hnorm.weight"), 0))
        return 0;
    weight_bind(&w_shnorm, NX("nextn.shared_head_norm.weight"), 1);
    weight_bind(&w_mtp_head, NX("nextn.shared_head_head.weight"), 1);
    const gguf_tensor_info *ids = gguf_tensor_find(gguf, NX("nextn.draft_ids.weight"));
    if (ids && weight_bind(&w_draft_head, NX("nextn.draft_head.weight"), 1) &&
        w_draft_head.ti) {
        int n = (int)ids->dims[0];
        if (ids->type != GGML_TYPE_I32 || ids->n_dims != 1 ||
            (int)w_draft_head.ti->dims[1] != n ||
            (int)w_draft_head.ti->dims[0] != cfg->n_embd) {
            printf("llm: malformed MTP draft head\n");
            return 0;
        }
        q35_draft_ids = malloc((size_t)n * sizeof(int32_t));
        if (!q35_draft_ids ||
            gguf_tensor_read(gguf, ids, 0, q35_draft_ids, (uint64_t)n * 4))
            return 0;
        for (int i = 0; i < n; i++)
            if (q35_draft_ids[i] < 0 || q35_draft_ids[i] >= cfg->n_vocab)
                return 0;
        q35_n_draft = n;
    }
#undef NX
    if ((int)w_eh_proj.ti->dims[0] != 2 * cfg->n_embd) {
        printf("llm: MTP eh_proj must read 2*n_embd\n");
        return 0;
    }
    q35_mtp = 1;
    printf("llm: qwen35 MTP block%s\n", q35_n_draft ?
           " with a trimmed draft head" : "");
    return 1;
}

/* shape check of a bound tensor (dims in ggml ne order) */
static int q4e_shape(const weight *w, int nd, uint64_t d0, uint64_t d1)
{
    if (!w->ti) {
        printf("llm: bad shape ?\n");
        return 0;
    }
    /* a (K,1) row vector may be stored as a plain (K,) tensor: same bytes */
    if (nd == 2 && d1 == 1 && w->ti->n_dims == 1 && w->ti->dims[0] == d0)
        return 1;
    if (w->ti->n_dims != (uint32_t)nd || w->ti->dims[0] != d0 ||
        (nd > 1 && w->ti->dims[1] != d1)) {
        printf("llm: bad shape %s\n", w->ti->name);
        return 0;
    }
    return 1;
}

/* the external PLE table shard (stage 6): real models keep
 * per_layer_token_embd.weight in a separate GGUF (the q2 model's second
 * shard is ngram-Qwen4-35B-A3B-ngram-Q8_0.gguf).  LLM_PLE_SHARD names it
 * explicitly; otherwise the "ngram-" sibling of the main GGUF is tried.
 * The rows are read per token through gguf_tensor_read, like the routed
 * experts: the table is NOT uploaded. */
static int q4e_ple_shard_open(void)
{
    char cand[1280];
    const char *slash = strrchr(llm_model_path, '/');
    if (slash)
        snprintf(cand, sizeof(cand), "%.*s/ngram-%s",
                 (int)(slash - llm_model_path), llm_model_path, slash + 1);
    else
        snprintf(cand, sizeof(cand), "ngram-%s", llm_model_path);
    const char *paths[2] = { getenv("LLM_PLE_SHARD"), cand };
    for (int i = 0; i < 2; i++) {
        if (!paths[i] || !paths[i][0])
            continue;
        gguf_context *g = gguf_open(paths[i]);
        if (!g)
            continue;
        const gguf_tensor_info *ti =
            gguf_tensor_find(g, "per_layer_token_embd.weight");
        uint32_t bs = ti ? ggml_block_size(ti->type) : 0;
        uint64_t need = 0;
        for (int h = 0; h < q4e_ple_nheads; h++)
            if (q4e_ple_hoff[h] + q4e_ple_hvocab[h] > need)
                need = q4e_ple_hoff[h] + q4e_ple_hvocab[h];
        if (!ti || ti->n_dims != 2 ||
            ti->dims[0] != (uint64_t)q4e_ple_dim ||
            !q4e_expert_type(ti->type) || bs == 0 ||
            (uint64_t)q4e_ple_dim % bs != 0 || ti->dims[1] < need) {
            printf("llm: bad PLE shard %s (need %llu rows x %d)\n",
                   paths[i], (unsigned long long)need, q4e_ple_dim);
            gguf_close(g);
            return 0;
        }
        gguf_ple = g;
        w_ple_emb.ti = ti;
        w_ple_emb.host = NULL;
        w_ple_emb.row0 = 0;
        w_ple_emb.ptr = 0;
        printf("llm: qwen4exp PLE table %llu rows x %d (%s) from %s\n",
               (unsigned long long)ti->dims[1], q4e_ple_dim,
               ggml_type_name(ti->type), paths[i]);
        return 1;
    }
    printf("llm: qwen4exp PLE table missing: set LLM_PLE_SHARD or place "
           "ngram-<model>.gguf beside the model\n");
    return 0;
}

static void q4e_ple_shard_close(void)
{
    if (gguf_ple && gguf_ple != gguf)
        gguf_close(gguf_ple);
    gguf_ple = NULL;
}

/* qwen4exp resident weights.  The 3-D routed expert tensors are recorded in
 * q4e_exps (q4e_config) but NOT bound for upload: the MoE correctness path
 * reads each selected expert's byte range from the GGUF per token (the
 * expert pool is a later stage).  The PLE table (per_layer_token_embd.weight)
 * sits in a separate shard in real models: bound when the main GGUF carries
 * it, else loaded from the external ngram shard (q4e_ple_shard_open).  The
 * fused delta-net
 * projections (attn_qkv_gate = [qkv; z], ssm_beta_alpha = [beta; alpha]) and
 * the gated attn_q use shared tensor_info + row0 shadow slices, like phi3. */
static int weights_bind4e(void)
{
    char name[96];
    int E_ = cfg->n_embd, hc = q4e_hc, lo = q4e_lo, HCD = hc * E_;
    int C = (2 * q35_hk + q35_hv) * q35_S, VD = q35_hv * q35_S;
    int QD = cfg->n_head * cfg->head_dim, KD = cfg->n_head_kv * cfg->head_dim;
    if (!weight_bind(&w_emb, "token_embd.weight", 0) ||
        !weight_bind(&w_output, "output.weight", 0) ||
        !weight_bind(&w_ohc_norm, "output_hc_norm.weight", 0) ||
        !weight_bind(&w_ohc_down, "output_hc_down.weight", 0) ||
        !weight_bind(&w_ohc_up, "output_hc_up.weight", 0))
        return 0;
    if (!q4e_shape(&w_ohc_norm, 1, HCD, 0) ||
        !q4e_shape(&w_ohc_down, 2, HCD, lo) ||
        !q4e_shape(&w_ohc_up, 2, lo, HCD) ||
        w_ohc_norm.ti->type != GGML_TYPE_F32) {
        printf("llm: bad output_hc mixer\n");
        return 0;
    }
    if (weight_bind(&w_ple_emb, "per_layer_token_embd.weight", 1) &&
        w_ple_emb.ti) {
        /* row width must be the PLE head dim; the row count is the sum of
         * the per-head vocab sizes (external shard in real models) */
        if (q4e_ple_ngram && (w_ple_emb.ti->n_dims != 2 ||
            w_ple_emb.ti->dims[0] != (uint64_t)q4e_ple_dim)) {
            printf("llm: bad shape per_layer_token_embd.weight\n");
            return 0;
        }
        gguf_ple = gguf;
    } else if (q4e_ple_ngram) {
        if (!q4e_ple_shard_open())
            return 0;
    }
    int L = cfg->n_layers;
#define ALLOC(arr) arr = calloc((size_t)L, sizeof(weight))
    ALLOC(w_attn_norm); ALLOC(w_q); ALLOC(w_k); ALLOC(w_v); ALLOC(w_o);
    ALLOC(w_qkv); ALLOC(w_qb); ALLOC(w_kb); ALLOC(w_vb);
    ALLOC(w_q_norm); ALLOC(w_k_norm);
    ALLOC(w_ffn_norm); ALLOC(w_gate); ALLOC(w_up); ALLOC(w_down);
    ALLOC(w_gate_up); ALLOC(w_attn_post_norm); ALLOC(w_ffn_post_norm);
    ALLOC(w_inp_gate); ALLOC(w_proj); ALLOC(w_ple_post_norm); ALLOC(w_layer_scale);
    ALLOC(w_ssm_qkv); ALLOC(w_ssm_z); ALLOC(w_ssm_conv); ALLOC(w_ssm_dt);
    ALLOC(w_ssm_a); ALLOC(w_ssm_alpha); ALLOC(w_ssm_beta); ALLOC(w_ssm_norm);
    ALLOC(w_ssm_out); ALLOC(w_qg);
    ALLOC(w_hc_attn_norm); ALLOC(w_hc_attn_down); ALLOC(w_hc_attn_up);
    ALLOC(w_hc_ffn_norm); ALLOC(w_hc_ffn_down); ALLOC(w_hc_ffn_up);
    ALLOC(w_router); ALLOC(w_shexp_gate); ALLOC(w_shexp_up); ALLOC(w_shexp_down);
    ALLOC(w_shexp_ginp); ALLOC(w_idx_q); ALLOC(w_idx_k); ALLOC(w_idx_qn);
    ALLOC(w_idx_kn); ALLOC(w_ple_key); ALLOC(w_ple_value); ALLOC(w_ple_nk);
    ALLOC(w_ple_nq); ALLOC(w_ple_nc); ALLOC(w_ple_conv);
#undef ALLOC
    if (!w_attn_norm || !w_q || !w_k || !w_v || !w_o || !w_qkv ||
        !w_qb || !w_kb || !w_vb || !w_q_norm || !w_k_norm ||
        !w_ffn_norm || !w_gate || !w_up || !w_down || !w_gate_up ||
        !w_attn_post_norm || !w_ffn_post_norm || !w_inp_gate || !w_proj ||
        !w_ple_post_norm || !w_layer_scale || !w_ssm_qkv || !w_ssm_z ||
        !w_ssm_conv || !w_ssm_dt || !w_ssm_a || !w_ssm_alpha ||
        !w_ssm_beta || !w_ssm_norm || !w_ssm_out || !w_qg ||
        !w_hc_attn_norm || !w_hc_attn_down || !w_hc_attn_up ||
        !w_hc_ffn_norm || !w_hc_ffn_down || !w_hc_ffn_up ||
        !w_router || !w_shexp_gate || !w_shexp_up || !w_shexp_down ||
        !w_shexp_ginp || !w_idx_q || !w_idx_k || !w_idx_qn || !w_idx_kn ||
        !w_ple_key || !w_ple_value || !w_ple_nk || !w_ple_nq || !w_ple_nc ||
        !w_ple_conv)
        return 0;
    q4e_ff_sh = 0;
    for (int l = 0; l < L; l++) {
#define BIND(arr, suf, opt) do { \
        snprintf(name, sizeof(name), "blk.%d.%s", l, suf); \
        if (!weight_bind(&arr[l], name, opt)) return 0; \
    } while (0)
#define SHAPE(arr, nd, d0, d1) do { \
        if (!q4e_shape(&arr[l], nd, d0, d1)) return 0; \
    } while (0)
        /* hyper-connection mixers: norm per stream, down_inject carries the
         * hc scatter weights in its last hc rows */
        BIND(w_hc_attn_norm, "hc_attn_norm.weight", 0);
        BIND(w_hc_attn_down, "hc_attn_down_inject.weight", 0);
        BIND(w_hc_attn_up, "hc_attn_up.weight", 0);
        BIND(w_hc_ffn_norm, "hc_ffn_norm.weight", 0);
        BIND(w_hc_ffn_down, "hc_ffn_down_inject.weight", 0);
        BIND(w_hc_ffn_up, "hc_ffn_up.weight", 0);
        SHAPE(w_hc_attn_norm, 1, HCD, 0);
        SHAPE(w_hc_attn_down, 2, HCD, lo + hc);
        SHAPE(w_hc_attn_up, 2, lo, HCD);
        SHAPE(w_hc_ffn_norm, 1, HCD, 0);
        SHAPE(w_hc_ffn_down, 2, HCD, lo + hc);
        SHAPE(w_hc_ffn_up, 2, lo, HCD);
        if (w_hc_attn_norm[l].ti->type != GGML_TYPE_F32 ||
            w_hc_ffn_norm[l].ti->type != GGML_TYPE_F32) {
            printf("llm: blk.%d hc norms must be F32\n", l);
            return 0;
        }
        if (q4e_rec[l]) {
            BIND(w_ssm_qkv, "attn_qkv_gate.weight", 0);
            SHAPE(w_ssm_qkv, 2, E_, C + VD);
            w_ssm_z[l].ti = w_ssm_qkv[l].ti;
            w_ssm_z[l].row0 = C;
            BIND(w_ssm_beta, "ssm_beta_alpha.weight", 0);
            SHAPE(w_ssm_beta, 2, E_, 2 * q35_hv);
            w_ssm_alpha[l].ti = w_ssm_beta[l].ti;
            w_ssm_alpha[l].row0 = q35_hv;
            BIND(w_ssm_conv, "ssm_conv1d.weight", 0);
            BIND(w_ssm_dt, "ssm_dt.bias", 0);
            BIND(w_ssm_a, "ssm_a", 0);
            BIND(w_ssm_norm, "ssm_norm.weight", 0);
            BIND(w_ssm_out, "ssm_out.weight", 0);
            SHAPE(w_ssm_conv, 2, q35_conv_k, C);
            SHAPE(w_ssm_dt, 1, q35_hv, 0);
            SHAPE(w_ssm_a, 1, q35_hv, 0);
            SHAPE(w_ssm_norm, 1, q35_S, 0);
            SHAPE(w_ssm_out, 2, VD, E_);
            /* read as raw F32 by the conv and the delta rule */
            if (w_ssm_conv[l].ti->type != GGML_TYPE_F32 ||
                w_ssm_dt[l].ti->type != GGML_TYPE_F32 ||
                w_ssm_a[l].ti->type != GGML_TYPE_F32 ||
                w_ssm_norm[l].ti->type != GGML_TYPE_F32) {
                printf("llm: blk.%d ssm conv/dt/a/norm must be F32\n", l);
                return 0;
            }
        } else {
            /* QSA: attn_q holds [q_h; gate_h] per head, regrouped at upload
             * exactly like qwen35; the indexer projections are resident but
             * their selection compute is a later stage */
            BIND(w_q, "attn_q.weight", 0);
            BIND(w_k, "attn_k.weight", 0);
            BIND(w_v, "attn_v.weight", 0);
            BIND(w_o, "attn_output.weight", 0);
            BIND(w_q_norm, "attn_q_norm.weight", 0);
            BIND(w_k_norm, "attn_k_norm.weight", 0);
            SHAPE(w_q, 2, E_, 2 * QD);
            SHAPE(w_k, 2, E_, KD);
            SHAPE(w_v, 2, E_, KD);
            SHAPE(w_o, 2, QD, E_);
            SHAPE(w_q_norm, 1, cfg->head_dim, 0);
            SHAPE(w_k_norm, 1, cfg->head_dim, 0);
            BIND(w_idx_q, "indexer.q_proj.weight", 0);
            BIND(w_idx_k, "indexer.k_proj.weight", 0);
            BIND(w_idx_qn, "indexer.q_norm.weight", 0);
            BIND(w_idx_kn, "indexer.k_norm.weight", 0);
            SHAPE(w_idx_q, 2, E_, q4e_idx_dim * q4e_idx_heads);
            SHAPE(w_idx_k, 2, E_, q4e_idx_dim);
            SHAPE(w_idx_qn, 1, q4e_idx_dim, 0);
            SHAPE(w_idx_kn, 1, q4e_idx_dim, 0);
            /* the indexer norms are read as raw F32 by the host pooling /
             * scoring path (q4e_idx_attend) */
            if (w_idx_qn[l].ti->type != GGML_TYPE_F32 ||
                w_idx_kn[l].ti->type != GGML_TYPE_F32) {
                printf("llm: blk.%d indexer q/k norms must be F32\n", l);
                return 0;
            }
        }
        /* MoE: router (F32) and shared expert resident; routed experts are
         * recorded in q4e_exps, read per token by the correctness path */
        BIND(w_router, "ffn_gate_inp.weight", 0);
        SHAPE(w_router, 2, E_, q4e_n_expert);
        if (w_router[l].ti->type != GGML_TYPE_F32) {
            printf("llm: blk.%d ffn_gate_inp must be F32\n", l);
            return 0;
        }
        BIND(w_shexp_gate, "ffn_gate_shexp.weight", 0);
        BIND(w_shexp_up, "ffn_up_shexp.weight", 0);
        BIND(w_shexp_down, "ffn_down_shexp.weight", 0);
        BIND(w_shexp_ginp, "ffn_gate_inp_shexp.weight", 0);
        if (q4e_ff_sh == 0)
            q4e_ff_sh = (int)w_shexp_gate[l].ti->dims[1];
        SHAPE(w_shexp_gate, 2, E_, q4e_ff_sh);
        SHAPE(w_shexp_up, 2, E_, q4e_ff_sh);
        SHAPE(w_shexp_down, 2, q4e_ff_sh, E_);
        SHAPE(w_shexp_ginp, 2, E_, 1);
        /* PLE per-layer weights: key/value GEMV resident, the norms read as
         * raw F32 by the host gate/conv path (q4o PleLayer) */
        if (q4e_ple_layer[l]) {
            BIND(w_ple_key, "ple_key.weight", 0);
            BIND(w_ple_value, "ple_value.weight", 0);
            BIND(w_ple_nk, "ple_norm_key.weight", 0);
            BIND(w_ple_nq, "ple_norm_query.weight", 0);
            BIND(w_ple_nc, "ple_norm_conv.weight", 0);
            BIND(w_ple_conv, "ple_conv1d.weight", 0);
            SHAPE(w_ple_key, 2, E_, HCD);
            SHAPE(w_ple_value, 2, E_, E_);
            SHAPE(w_ple_nk, 1, HCD, 0);
            SHAPE(w_ple_nq, 1, HCD, 0);
            SHAPE(w_ple_nc, 1, HCD, 0);
            SHAPE(w_ple_conv, 2, q4e_ple_conv, HCD);
            if (w_ple_nk[l].ti->type != GGML_TYPE_F32 ||
                w_ple_nq[l].ti->type != GGML_TYPE_F32 ||
                w_ple_nc[l].ti->type != GGML_TYPE_F32) {
                printf("llm: blk.%d PLE norms must be F32\n", l);
                return 0;
            }
        }
#undef SHAPE
#undef BIND
    }
    /* routed expert bytes recorded but not uploaded: expert e's gate/up/down
     * slice sits at q4e_exps[l][g].ti->offset + e * nbytes in the data section
     * (q4o tensor_index.cpp make_range); the MoE path gathers through it */
    uint64_t exb = 0;
    for (int l = 0; l < L; l++)
        for (int g = 0; g < 3; g++)
            exb += q4e_exps[l][g].nbytes * (uint64_t)q4e_n_expert;
    printf("llm: qwen4exp %d layers (%d QSA / %d delta), hc %d lo %d, "
           "%d experts top-%d, %.1f MiB routed experts read per token\n",
           L, q35_n_attn, q35_n_rec, q4e_hc, q4e_lo,
           q4e_n_expert, q4e_n_used, (double)exb / (1024.0 * 1024.0));
    return 1;
}

/* the weights of layer l, for the per-tensor upload walk; NULL arrays and
 * the qwen35 ones on other architectures are skipped */
static int layer_weights(int l, weight **arr)
{
    int n = 0;
#define PUSH(a) do { if (a) arr[n++] = &(a)[l]; } while (0)
    PUSH(w_attn_norm); PUSH(w_qkv); PUSH(w_q); PUSH(w_k); PUSH(w_v);
    PUSH(w_o); PUSH(w_qb); PUSH(w_kb); PUSH(w_vb); PUSH(w_q_norm);
    PUSH(w_k_norm); PUSH(w_ffn_norm); PUSH(w_gate_up); PUSH(w_gate);
    PUSH(w_up); PUSH(w_down); PUSH(w_attn_post_norm); PUSH(w_ffn_post_norm);
    PUSH(w_inp_gate); PUSH(w_proj); PUSH(w_ple_post_norm);
    PUSH(w_layer_scale); PUSH(w_ssm_qkv); PUSH(w_ssm_z); PUSH(w_ssm_conv);
    PUSH(w_ssm_dt); PUSH(w_ssm_a); PUSH(w_ssm_alpha); PUSH(w_ssm_beta);
    PUSH(w_ssm_norm); PUSH(w_ssm_out);
    PUSH(w_hc_attn_norm); PUSH(w_hc_attn_down); PUSH(w_hc_attn_up);
    PUSH(w_hc_ffn_norm); PUSH(w_hc_ffn_down); PUSH(w_hc_ffn_up);
    PUSH(w_router); PUSH(w_shexp_gate); PUSH(w_shexp_up); PUSH(w_shexp_down);
    PUSH(w_shexp_ginp); PUSH(w_idx_q); PUSH(w_idx_k); PUSH(w_idx_qn);
    PUSH(w_idx_kn); PUSH(w_ple_key); PUSH(w_ple_value); PUSH(w_ple_nk);
    PUSH(w_ple_nq); PUSH(w_ple_nc); PUSH(w_ple_conv);
#undef PUSH
    return n;
}

/* attn_q of a qwen35 / qwen4exp full attention layer holds [q_h; gate_h] per
 * head; upload regroups the rows as [q_0..q_{H-1}; gate_0..gate_{H-1}] so q
 * and the gate are two contiguous row ranges (w_q and its w_qg alias) */
static int q35_is_qgate(const gguf_tensor_info *ti)
{
    if (is_q35()) {
        for (int l = 0; l < layer_count_all(); l++)
            if (!q35_rec[l] && w_q[l].ti == ti)
                return 1;
    }
    if (is_q4e()) {
        for (int l = 0; l < cfg->n_layers; l++)
            if (!q4e_rec[l] && w_q[l].ti == ti)
                return 1;
    }
    return 0;
}

static int q35_regroup_qgate(uint8_t *buf, const gguf_tensor_info *ti)
{
    int hd = cfg->head_dim, QD = cfg->n_head * hd;
    if ((int)ti->dims[1] != 2 * QD)
        return 0;
    size_t rb = (size_t)ti->dims[0] / ggml_block_size(ti->type) *
                ggml_type_size(ti->type);
    uint8_t *tmp = malloc(rb * 2 * QD);
    if (!tmp)
        return 0;
    for (int r = 0; r < 2 * QD; r++) {
        int g = r >= QD, rr = r - g * QD;
        int src = (rr / hd) * 2 * hd + g * hd + rr % hd;
        memcpy(tmp + (size_t)r * rb, buf + (size_t)src * rb, rb);
    }
    memcpy(buf, tmp, rb * 2 * QD);
    free(tmp);
    return 1;
}

static int is_norm_weight(const char *name)
{
    return strstr(name, "_norm.weight") != NULL;
}

static void q4k_repack(uint8_t *dst, const uint8_t *src, int N, int K)
{
    int nb = K / 256;
    for (int rg = 0; rg < (N + 15) / 16; rg++) {
        for (int b = 0; b < nb; b++) {
            uint8_t *G = dst + ((size_t)rg * nb + b) * 2304;
            for (int g = 0; g < 16; g++) {
                int r = rg * 16 + g;
                if (r >= N)
                    r = N - 1;
                const uint8_t *s = src + ((size_t)r * nb + b) * 144;
                *(uint64_t *)(G + g * 16) = *(const uint64_t *)s;
                *(uint64_t *)(G + g * 16 + 8) = *(const uint64_t *)(s + 8);
            }
            for (int p = 0; p < 4; p++)
                for (int half = 0; half < 2; half++)
                    for (int g = 0; g < 8; g++)
                        for (int t = 0; t < 4; t++) {
                            int r = rg * 16 + half * 8 + g;
                            if (r >= N)
                                r = N - 1;
                            int lane = g * 4 + t;
                            *(uint64_t *)(G + 256 + p * 512 + half * 256 + lane * 8) =
                                *(const uint64_t *)(src + ((size_t)r * nb + b) * 144 +
                                                    16 + p * 32 + t * 8);
                        }
        }
    }
}

static uint64_t q6k_read64(const uint8_t *s)
{
    return (uint64_t)*(const uint16_t *)s |
           ((uint64_t)*(const uint16_t *)(s + 2) << 16) |
           ((uint64_t)*(const uint16_t *)(s + 4) << 32) |
           ((uint64_t)*(const uint16_t *)(s + 6) << 48);
}

static void q6k_repack(uint8_t *dst, const uint8_t *src, int N, int K)
{
    int nb = K / 256;
    for (int rg = 0; rg < (N + 15) / 16; rg++) {
        for (int b = 0; b < nb; b++) {
            uint8_t *G = dst + ((size_t)rg * nb + b) * 3360;
            for (int g = 0; g < 16; g++) {
                int r = rg * 16 + g;
                if (r >= N)
                    r = N - 1;
                const uint8_t *s = src + ((size_t)r * nb + b) * 210;
                *(uint64_t *)(G + g * 16) = q6k_read64(s + 192);
                *(uint64_t *)(G + g * 16 + 8) = q6k_read64(s + 200);
                *(uint16_t *)(G + 256 + g * 2) = *(const uint16_t *)(s + 208);
            }
            for (int nh = 0; nh < 2; nh++)
                for (int part = 0; part < 2; part++)
                    for (int half = 0; half < 2; half++)
                        for (int g = 0; g < 8; g++)
                            for (int t = 0; t < 4; t++) {
                                int r = rg * 16 + half * 8 + g;
                                if (r >= N)
                                    r = N - 1;
                                int lane = g * 4 + t;
                                const uint8_t *s = src + ((size_t)r * nb + b) * 210 +
                                                   nh * 64 + part * 32 + t * 8;
                                *(uint64_t *)(G + 288 + (nh * 2 + part) * 512 +
                                              half * 256 + lane * 8) = q6k_read64(s);
                            }
            for (int nh = 0; nh < 2; nh++)
                for (int half = 0; half < 2; half++)
                    for (int g = 0; g < 8; g++)
                        for (int t = 0; t < 4; t++) {
                            int r = rg * 16 + half * 8 + g;
                            if (r >= N)
                                r = N - 1;
                            int lane = g * 4 + t;
                            const uint8_t *s = src + ((size_t)r * nb + b) * 210 +
                                               128 + nh * 32 + t * 8;
                            *(uint64_t *)(G + 2336 + nh * 512 + half * 256 +
                                          lane * 8) = q6k_read64(s);
                        }
        }
    }
}

/* 210 -> 212 bytes per Q6_K block: append 2 zero pad bytes so every block
 * is 4-byte aligned on the (64-byte aligned) device allocation and the
 * word-load kernel q6k_gemvw can read ql/qh/scales/d as whole words */
static void q6k_repack_pad(uint8_t *dst, const uint8_t *src, size_t nblk)
{
    for (size_t b = 0; b < nblk; b++) {
        memcpy(dst + b * 212, src + b * 210, 210);
        dst[b * 212 + 210] = 0;
        dst[b * 212 + 211] = 0;
    }
}

static size_t weight_row_offset(const weight *w, int rows, int K)
{
    if (q4_packed && w->ti->type == GGML_TYPE_Q4_K)
        return (size_t)(rows / 16) * (K / 256) * 2304;
    if (q6_packed && w->ti->type == GGML_TYPE_Q6_K)
        return (size_t)(rows / 16) * (K / 256) * 3360;
    return (size_t)rows * row_bytes(w, K);
}

/* 0 = device-resident, 1 = host-cached native bytes, 2 = embd rows from file */
static int w_host_kind(const gguf_tensor_info *ti)
{
    if (!w_host_thresh || !w_host_eligible(ti) ||
        gguf_n_elements(ti) * 4 <= w_host_thresh)
        return 0;
    if (ti == w_emb.ti && w_output.ti)
        return 2;
    return ti == w_ple_emb.ti ? 0 : 1;
}

static CUfunction f_k3_prepack;

static void k3_prepack_one(const weight *w, int N, int K)
{
    if (!f_k3_prepack || !w || !w->ti || !w->ptr || N <= 0 || K <= 0)
        return;
    int t = (int)w->ti->type;
    if (t != GGML_TYPE_Q4_0 && t != GGML_TYPE_Q4_1 && t != GGML_TYPE_Q4_K &&
        t != GGML_TYPE_Q5_K && t != GGML_TYPE_Q6_K && t != GGML_TYPE_Q8_0)
        return;
    CUdeviceptr ptr = w->ptr;
    void *p[4] = { &ptr, &N, &K, &t };
    kuLaunchKernel(f_k3_prepack, 1, 1, 1, 1, 1, 1, 0, NULL, p, NULL);
}

static void k3_prepack_ti(const weight *w)
{
    if (!w || !w->ti || w->ti->n_dims < 2)
        return;
    k3_prepack_one(w, (int)w->ti->dims[1], (int)w->ti->dims[0]);
}

static void k3_prepack_all(void)
{
    if (!f_k3_prepack)
        return;
    int E_ = cfg->n_embd;
    int QD = cfg->n_head * cfg->head_dim;
    for (int l = 0; l < layer_count_all(); l++) {
        if (is_q35() && q35_rec[l]) {
            k3_prepack_ti(&w_ssm_qkv[l]);
            k3_prepack_ti(&w_ssm_z[l]);
            k3_prepack_ti(&w_ssm_alpha[l]);
            k3_prepack_ti(&w_ssm_beta[l]);
            k3_prepack_ti(&w_ssm_out[l]);
        } else {
            if (ad->fused_qkv && w_qkv) {
                k3_prepack_ti(&w_qkv[l]);
            } else {
                if (is_q35() && w_qg) {
                    k3_prepack_one(&w_q[l], QD, E_);
                    k3_prepack_one(&w_qg[l], QD, E_);
                } else {
                    k3_prepack_ti(&w_q[l]);
                }
                k3_prepack_ti(&w_k[l]);
                k3_prepack_ti(&w_v[l]);
            }
            k3_prepack_ti(&w_o[l]);
        }
        if (ad->fused_gate_up && w_gate_up) {
            k3_prepack_ti(&w_gate_up[l]);
        } else {
            k3_prepack_ti(&w_gate[l]);
            k3_prepack_ti(&w_up[l]);
        }
        k3_prepack_ti(&w_down[l]);
        if (w_inp_gate) k3_prepack_ti(&w_inp_gate[l]);
        if (w_proj)     k3_prepack_ti(&w_proj[l]);
    }
    k3_prepack_ti(&w_ple_proj);
    const weight *head = w_output.ti ? &w_output : &w_emb;
    k3_prepack_ti(head);
}

static int llm_verbose_on(void)
{
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("LLM_VERBOSE");
        v = e && atoi(e) != 0;
    }
    return v;
}

static size_t g4_upload_q4_emb(void)
{
    const gguf_tensor_info *ti = w_emb.ti;
    int K = cfg->n_embd, N = cfg->n_vocab;
    if (ti->n_dims != 2 || ti->dims[0] != (uint64_t)K || K % 256 ||
        ti->dims[1] != (uint64_t)N) {
        printf("llm: invalid embedding tensor %s\n", ti->name);
        return 0;
    }
    /* Claim the contiguous device run before host staging fragments it. */
    size_t rb = row_bytes(&w_emb, K);
    size_t bytes = ((size_t)N + 15) / 16 * 16 * rb;
    if (llm_verbose_on())
        printf("llm: load %s %.1f MiB\n", ti->name, (double)bytes / 1048576.0);
    CUdeviceptr p;
    CUresult rc = kuMemAlloc(&p, bytes);
    if (rc != KUDA_SUCCESS) {
        printf("llm: device alloc failed %s, rc=%d\n", ti->name, rc);
        return 0;
    }
    enum { TILE = 4096 };  /* Complete 16-row groups except at the very end. */
    uint8_t *buf = malloc(2 * TILE * rb);
    if (!buf) {
        printf("llm: oom repacking %s\n", ti->name);
        CHECK(kuMemFree(p));
        return 0;
    }
    uint8_t *packed = buf + TILE * rb;
    for (int row = 0; row < N; ) {
        int nr = N - row < TILE ? N - row : TILE;
        size_t off = (size_t)row * rb;
        if (gguf_tensor_read(gguf, ti, off, buf, nr * rb)) {
            printf("llm: read failed %s row %d\n", ti->name, row);
            free(buf);
            CHECK(kuMemFree(p));
            return 0;
        }
        q4k_repack(packed, buf, nr, K);
        CHECK(kuMemcpyHtoD(p + off, packed, (nr + 15) / 16 * 16 * rb));
        row += nr;
    }
    free(buf);
    w_emb.ptr = p;
    if (llm_verbose_on())
        printf("llm: dev ok %s\n", ti->name);
    return bytes;
}

static double now_ms(void);

static uint8_t *stage_reserve(uint8_t **buf, size_t *cap, size_t need)
{
    if (need <= *cap)
        return *buf;
    free(*buf);
    *buf = malloc(need);
    if (!*buf) {
        *cap = 0;
        return NULL;
    }
    *cap = need;
    return *buf;
}

static int weights_upload(void)
{
    double ph_read = 0, ph_repack = 0, ph_h2d = 0, ph_tmp, ph_tile = 0,
           ph_deq = 0, ph_alloc = 0, ph_copy = 0, ph_malloc = 0,
           ph_bf16 = 0, ph_w0 = now_ms();
    uint64_t total = 0, q8_bytes = 0, q5_bytes = 0;
    uint8_t *stg[2] = { NULL, NULL };
    size_t stg_cap[2] = { 0, 0 };
    int n_up = 0;
    int tiled_emb = is_g4() && q4_packed && w_emb.ti->type == GGML_TYPE_Q4_K &&
                    !w_host_kind(w_emb.ti);
    if (tiled_emb) {
        ph_tmp = now_ms();
        total = g4_upload_q4_emb();
        ph_tile += now_ms() - ph_tmp;
        if (!total)
            return 0;
        n_up++;
    }
    /* Every device buffer is a separate physically-contiguous run.  Once the
     * host cache has grown to several GiB it fragments the GPU-physical
     * region, and the next small run falls into the kernel's page-move
     * compaction, which holds the kernel lock and freezes the whole board.
     * So take all device allocations first, then grow the host cache. */
    for (int pass = 0; pass < 2; pass++) {
    for (uint64_t i = 0; i < gguf->n_tensors; i++) {
        const gguf_tensor_info *ti = &gguf->tensors[i];
        if (tiled_emb && ti == w_emb.ti)
            continue;
        if ((w_host_kind(ti) != 0) != (pass != 0))
            continue;
        /* Only the selected PLE rows are needed, not the full vocabulary. */
        if (ti == w_ple_emb.ti && (is_g4() || (is_q4e() && q4e_ple_ngram)))
            continue;
        /* upload only bound primary tensors */
        weight *primaries[] = { &w_emb, &w_out_norm, &w_output, &w_rope_freqs,
                                &w_ple_emb, &w_ple_proj, &w_ple_norm,
                                &w_eh_proj, &w_enorm, &w_hnorm, &w_shnorm,
                                &w_mtp_head, &w_draft_head,
                                &w_ohc_norm, &w_ohc_down, &w_ohc_up };
        int bound = 0;
        for (size_t k = 0; k < sizeof(primaries) / sizeof(primaries[0]); k++)
            if (primaries[k]->ti == ti)
                bound = 1;
        for (int l = 0; l < layer_count_all() && !bound; l++) {
            weight *arr[64];
            int na = layer_weights(l, arr);
            for (int k = 0; k < na; k++)
                if (arr[k]->ti == ti &&
                    !(ad->fused_qkv && (arr[k] == &w_k[l] || arr[k] == &w_v[l])) &&
                    !(ad->fused_gate_up && arr[k] == &w_up[l]))
                    bound = 1;
        }
        if (!bound)
            continue;
        uint64_t nb = gguf_tensor_nbytes(ti);
        if (w_host_kind(ti) == 2) {
            w_emb_disk = 1;
            printf("llm: embd rows streamed from file (%.1f MiB table)\n",
                   (double)nb / 1048576.0);
            continue;
        }
        if (llm_verbose_on() && nb >= (1u << 20))
            printf("llm: load %s %.1f MiB\n", ti->name,
                   (double)nb / 1048576.0);
        int hk = w_host_kind(ti);
        int cur = 0;
        ph_tmp = now_ms();
        uint8_t *buf = hk == 1 ? malloc((size_t)nb)
                               : stage_reserve(&stg[0], &stg_cap[0], (size_t)nb);
        ph_malloc += now_ms() - ph_tmp;
        if (!buf) {
            printf("llm: oom hosting %s (%" PRIu64 " B)\n", ti->name, nb);
            return 0;
        }
        ph_tmp = now_ms();
        int ph_rr = gguf_tensor_read(gguf, ti, 0, buf, nb);
        ph_read += now_ms() - ph_tmp;
        if (ph_rr) {
            printf("llm: read failed %s\n", ti->name);
            if (hk == 1)
                free(buf);
            return 0;
        }
        if (llm_verbose_on() && nb >= (1u << 20))
            printf("llm: read ok %s\n", ti->name);
        if (q35_is_qgate(ti) && !q35_regroup_qgate(buf, ti)) {
            printf("llm: cannot regroup %s\n", ti->name);
            if (hk == 1)
                free(buf);
            return 0;
        }
        if (hk == 1) {
            if (w_host_n >= W_HOST_MAX) {
                printf("llm: host weight table full at %s\n", ti->name);
                free(buf);
                return 0;
            }
            w_host_ti[w_host_n] = ti;
            w_host_buf[w_host_n] = buf;
            w_host_n++;
            w_host_bytes += nb;
            if (llm_verbose_on() && nb >= (1u << 20))
                printf("llm: host ok %s\n", ti->name);
            continue;
        }
        /* Gemma norms carry (weight - 1); fold the +1 at upload time */
        if (ad->norm_plus_one && ti->type == GGML_TYPE_F32 &&
            is_norm_weight(ti->name)) {
            float *fp = (float *)buf;
            for (uint64_t k = 0; k < nb / 4; k++)
                fp[k] += 1.0f;
        }
        if (is_g4() && strcmp(ti->name, "per_layer_proj_norm.weight") == 0) {
            float *fp = (float *)buf;
            for (uint64_t k = 0; k < nb / 4; k++)
                fp[k] *= 0.7071067811865475244f;
        }
        ph_tmp = now_ms();
        if (ti->type == GGML_TYPE_BF16) {
            size_t nf = (size_t)nb / 2;
            uint16_t *src = (uint16_t *)buf;
            int nxt = cur ^ 1;
            uint32_t *dst = (uint32_t *)stage_reserve(&stg[nxt], &stg_cap[nxt],
                                                       (size_t)nb * 2);
            if (!dst) {
                printf("llm: oom converting %s to F32\n", ti->name);
                return 0;
            }
            for (size_t k = 0; k < nf; k++)
                dst[k] = (uint32_t)src[k] << 16;
            cur = nxt;
            buf = (uint8_t *)dst;
            nb *= 2;
        }
        ph_bf16 += now_ms() - ph_tmp;
        uint32_t device_type = device_weight_type(ti);
        ph_tmp = now_ms();
        if (device_type == GGML_TYPE_F32 && ti->type != GGML_TYPE_F32 &&
            ti->type != GGML_TYPE_BF16) {
            uint64_t nf = nb / ggml_type_size(ti->type) *
                          ggml_block_size(ti->type);
            int nxt = cur ^ 1;
            float *dst = (float *)stage_reserve(&stg[nxt], &stg_cap[nxt],
                                                (size_t)nf * 4);
            if (!dst || ggml_dequantize(ti->type, buf, dst, nf)) {
                printf("llm: oom/dequant %s\n", ti->name);
                return 0;
            }
            cur = nxt;
            buf = (uint8_t *)dst;
            nb = nf * 4;
        }
        ph_deq += now_ms() - ph_tmp;
        /* LLM_Q4F=1: shrink the gemma4 F32 PLE/gate tensors to Q4_K on
         * upload; =2 also re-quantizes the Q6_K down/v tensors.  Real-model
         * runs only; the double reference reads the original file, so
         * selftest must keep the knob off. */
        const char *q4f = getenv("LLM_Q4F");
        int q4f_lvl = q4f ? atoi(q4f) : 0;
        int shrink = 0;
        if (q4f_lvl >= 1 && is_g4() &&
            (ti->type == GGML_TYPE_F32 || ti->type == GGML_TYPE_BF16) &&
            (strcmp(ti->name, "per_layer_model_proj.weight") == 0 ||
             strstr(ti->name, ".inp_gate.weight") != NULL ||
             strstr(ti->name, ".proj.weight") != NULL))
            shrink = 1;
        if (q4f_lvl >= 2 && is_g4() && ti->type == GGML_TYPE_Q6_K)
            shrink = 1;
        if (shrink) {
            int64_t nf;
            const float *xf;
            float *fbuf = NULL;
            if (ti->type == GGML_TYPE_Q6_K) {
                nf = (int64_t)(nb / 210) * 256;
                fbuf = malloc((size_t)nf * 4);
                if (!fbuf || ggml_dequantize(GGML_TYPE_Q6_K, buf, fbuf,
                                             (uint64_t)nf)) {
                    printf("llm: oom/dequant %s\n", ti->name);
                    free(fbuf);
                    return 0;
                }
                xf = fbuf;
            } else {
                nf = (int64_t)(nb / 4);
                xf = (const float *)buf;
            }
            size_t qnb = (size_t)(nf / 256) * 144;
            int nxt = cur ^ 1;
            uint8_t *q = stage_reserve(&stg[nxt], &stg_cap[nxt], qnb);
            if (!q) {
                printf("llm: oom quantizing %s\n", ti->name);
                free(fbuf);
                return 0;
            }
            ggml_quantize_q4_K(xf, q, nf);
            free(fbuf);
            cur = nxt;
            buf = q;
            nb = qnb;
            ((gguf_tensor_info *)ti)->type = GGML_TYPE_Q4_K;
            printf("llm: q4f %s -> Q4_K (%" PRIu64 " B)\n", ti->name, nb);
        }
        int is_q4 = q4_packed && ti->type == GGML_TYPE_Q4_K;
        int is_q6 = q6_packed && ti->type == GGML_TYPE_Q6_K;
        ph_tmp = now_ms();
        if (is_q4 || is_q6) {
            int N = (int)ti->dims[1], K = (int)ti->dims[0];
            size_t pnb = (size_t)((N + 15) / 16) * (K / 256) *
                         (is_q4 ? 2304 : 3360);
            int nxt = cur ^ 1;
            uint8_t *packed = stage_reserve(&stg[nxt], &stg_cap[nxt], pnb);
            if (!packed) {
                printf("llm: oom repacking %s\n", ti->name);
                return 0;
            }
            if (is_q4)
                q4k_repack(packed, buf, N, K);
            else
                q6k_repack(packed, buf, N, K);
            cur = nxt;
            buf = packed;
            nb = pnb;
        }
        if (q6_pad && ti->type == GGML_TYPE_Q6_K && ti->n_dims >= 2) {
            size_t nblk = (size_t)ti->dims[1] * ((size_t)ti->dims[0] / 256);
            size_t pnb = nblk * 212;
            int nxt = cur ^ 1;
            uint8_t *pad = stage_reserve(&stg[nxt], &stg_cap[nxt], pnb);
            if (!pad) {
                printf("llm: oom padding %s\n", ti->name);
                return 0;
            }
            q6k_repack_pad(pad, buf, nblk);
            cur = nxt;
            buf = pad;
            nb = pnb;
        }
        ph_repack += now_ms() - ph_tmp;
        ph_tmp = now_ms();
        CUdeviceptr p;
        CUresult alloc_rc = kuMemAlloc(&p, (size_t)nb);
        if (alloc_rc != KUDA_SUCCESS) {
            printf("llm: device alloc failed %s (%" PRIu64 " B), rc=%d\n",
                   ti->name, nb, alloc_rc);
            return 0;
        }
        ph_alloc += now_ms() - ph_tmp;
        ph_tmp = now_ms();
        CHECK(kuMemcpyHtoD(p, buf, (size_t)nb));
        ph_copy += now_ms() - ph_tmp;
        if (nb >= (1u << 20))
            if (llm_verbose_on())
        printf("llm: dev ok %s\n", ti->name);
        ph_h2d += now_ms() - ph_tmp;
        total += nb;
        if (device_type == GGML_TYPE_Q8_0)
            q8_bytes += nb;
        if (device_type == GGML_TYPE_Q5_K)
            q5_bytes += nb;
        n_up++;
        for (size_t k = 0; k < sizeof(primaries) / sizeof(primaries[0]); k++)
            if (primaries[k]->ti == ti)
                primaries[k]->ptr = p;
        for (int l = 0; l < layer_count_all(); l++) {
            weight *arr[64];
            int na = layer_weights(l, arr);
            for (int k = 0; k < na; k++)
                if (arr[k]->ti == ti)
                    arr[k]->ptr = p;
        }
    }
    }
    free(stg[0]);
    free(stg[1]);
    /* fused slices: offset the device pointers by whole rows */
    int E_ = cfg->n_embd, QD = cfg->n_head * cfg->head_dim,
        KD = cfg->n_head_kv * cfg->head_dim;
    for (int l = 0; l < layer_count_all(); l++) {
        if (is_q35() && !q35_rec[l] && w_q[l].ti) {
            w_qg[l] = w_q[l];
            if (w_q[l].ptr)
                w_qg[l].ptr = w_q[l].ptr + weight_row_offset(&w_q[l], QD, E_);
            else
                w_qg[l].row0 += QD;
        }
        if (is_q4e()) {
            if (q4e_rec[l]) {
                /* attn_qkv_gate = [qkv; z], ssm_beta_alpha = [beta; alpha] */
                int C = (2 * q35_hk + q35_hv) * q35_S;
                if (w_ssm_qkv[l].ptr)
                    w_ssm_z[l].ptr = w_ssm_qkv[l].ptr +
                                     weight_row_offset(&w_ssm_qkv[l], C, E_);
                if (w_ssm_beta[l].ptr)
                    w_ssm_alpha[l].ptr = w_ssm_beta[l].ptr +
                                         weight_row_offset(&w_ssm_beta[l],
                                                           q35_hv, E_);
            } else if (w_q[l].ti) {
                w_qg[l] = w_q[l];
                if (w_q[l].ptr)
                    w_qg[l].ptr = w_q[l].ptr +
                                  weight_row_offset(&w_q[l], QD, E_);
                else
                    w_qg[l].row0 += QD;
            }
        }
        if (ad->fused_qkv) {
            if (w_qkv[l].ptr) {
                w_q[l].ptr = w_qkv[l].ptr;
                w_k[l].ptr = w_qkv[l].ptr + weight_row_offset(&w_qkv[l], QD, E_);
                w_v[l].ptr = w_qkv[l].ptr +
                             weight_row_offset(&w_qkv[l], QD + KD, E_);
            }
        }
        if (ad->fused_gate_up) {
            if (w_gate_up[l].ptr) {
                w_gate[l].ptr = w_gate_up[l].ptr;
                w_up[l].ptr = w_gate_up[l].ptr +
                              weight_row_offset(&w_gate_up[l], cfg->n_ff, E_);
            }
        }
    }
    if (getenv("LLM_PHASE"))
        fprintf(stderr, "PHASE wupload total=%.0f read=%.0f repack=%.0f h2d=%.0f tile=%.0f deq=%.0f alloc=%.0f copy=%.0f malloc=%.0f bf16=%.0f other=%.0f\n",
                now_ms() - ph_w0, ph_read, ph_repack, ph_h2d, ph_tile,
                ph_deq, ph_alloc, ph_copy, ph_malloc, ph_bf16,
                (now_ms() - ph_w0) - ph_read - ph_repack - (ph_copy + 52) - ph_tile - ph_deq - ph_alloc - ph_malloc - ph_bf16);
    printf("llm: %d tensors, %.2f GiB on device\n",
           n_up, (double)total / (1024.0 * 1024.0 * 1024.0));
    if (w_host_n)
        printf("llm: %d tensors, %.2f GiB host-resident (streamed)\n",
               w_host_n, (double)w_host_bytes / (1024.0 * 1024.0 * 1024.0));
    if (q8_bytes || q5_bytes)
        printf("llm: packed weights Q8_0=%" PRIu64 " B, Q5_K=%" PRIu64 " B\n",
               q8_bytes, q5_bytes);
    k3_prepack_all();
    return 1;
}

/* ---------------- device state + launch wrappers ---------------- */

static CUstream stream;
static CUcontext ctx_handle;
static CUmodule mod_handle;
static CUfunction f_rms, f_gemv, f_silu, f_add, f_mul, f_rope, f_rope_plain,
                  f_gqa, f_gqa_sc,
                  f_q4k_gemv, f_q6k_gemv, f_q4k_row, f_q6k_row,
                  f_q6k_gemvw, f_q6k_roww,
                  f_gelu, f_scale;
/* qwen35 kernels (required for that architecture only) */
static CUfunction f_ssm_conv, f_gdn, f_rope_part, f_sigmoid_mul;
/* two-token step kernels (two x columns / one row per workgroup); NULL with a
 * cubin that lacks them */
static CUfunction f_q4k_gemv2, f_q6k_gemv2, f_q4k_gemv3x2, f_add_rms_rows,
                  f_gqa_rows, f_gqa_prefill_rows,
                  f_q4k_gemvc3, f_q4k_gemvc3s1, f_q6k_gemvc3,
                  f_q4_0_gemv, f_q4_0_gemv2, f_q4_0_gemvc3, f_q4_0_gemv3,
                  f_q4_0_gemv3x2, f_q4_0_row,
                  f_q4_1_gemv, f_q4_1_gemv2, f_q4_1_gemvc3,
                  f_q4_0_gemm, f_q4_1_gemm, f_q4k_gemm, f_q5k_gemm,
                  f_q6k_gemm, f_q8_0_gemm,
                  f_q4k_gemv2r, f_q4k_gemvc3r, f_q4k_gemvc6r,
                  f_q4k_gemvc7r, f_q4k_gemvc8r,
                  f_q6k_gemv2r, f_q6k_gemvc3r, f_q6k_gemvc6r,
                  f_q6k_gemvc7r, f_q6k_gemvc8r, f_q4k_gemvc8r2;

/* fused decode-step kernels; NULL with an older cubin (plain ops are used) */
static int gqa3_warp_cap = 19;
static int gqa3_hd64_warp_cap;
/* split-attention trio (attention_gqa_scores/softmax/out): default on for
 * the batched AGX driver, opt-in elsewhere via LLM_GQA_SPLIT=1 (V3D pays a
 * sync round trip per launch, so three launches can lose there) */
static int gqa_split_on;
/* split softmax: parallel exp precompute + ascending-p serial sum, keeps
 * the fused softmax FP result bit-identical (LLM_GQA_SM_SPLIT=0 opts out) */
static int gqa_sm_split_on;
/* split-K GEMV / split rmsnorm: same no-smem parallelization as the gqa
 * trio, default on for the batched AGX driver, LLM_GEMV_SPLIT / LLM_RMS_SPLIT
 * opt-in elsewhere (the chunked sums change FP association: ids-verified) */
static int gemv_split_on, rms_split_on;
static int sk_part_cap, rms_scratch_rows, rms_c_max;
static CUfunction f_add_rms, f_silu_mul, f_rope_qk, f_q4k_gemv3, f_q6k_gemv3,
                  f_q4k_gemv3p,
                  f_gqa2, f_gqa2w, f_q4k_gemvr, f_q4k_gemv3r, f_q4k_rowr,
                  f_q6k_gemvr, f_q6k_gemv3r, f_q6k_rowr, f_q4q6k_gemv3r,
                  f_q4q6k_gemv3r_rope, f_q4k_gemv3r_rope, f_argmax, f_gqa3, f_gqa3_hd64,
                  f_gqa_sp, f_gqa_sm, f_gqa_ov,
                  f_gqa_sm_max, f_gqa_sm_exp, f_gqa_sm_sum, f_gqa_sm_apply,
                  f_q4k_sk, f_q6k_sk, f_sk_red,
                  f_rms_ss, f_rms_inv, f_rms_apply,
                  f_route, f_idx_pool, f_idx_scores,
                  f_qkv_an, f_qkv46_an, f_ffn_an,
                  f_qkv_an_2560, f_qkv46_an_2560, f_ffn_an_2560,
                  f_qk_rope_qc_an, f_qk_qc_an, f_q6k_an_qc_an, f_ffn46_qc_an,
                  f_gelu_mul, f_rms_add, f_rms_add_scale, f_q4k_r8s1,
                  f_gqa4_rows, f_rms_add_scale_norm, f_gelu_mul_rows,
                  f_rms_rope_qk, f_rms_rope_qkv, f_f32_gelu;
/* i-quant expert GEMV family (q4e MoE stage 9); f NULL with a cubin that
 * lacks the kernel.  grid/dgrid: the uploaded codebook bytes passed as a
 * kernel param (never device globals, so no loader relocation); ksigns
 * marks the variants taking the extra ksigns_iq2xs param; bs/ts: weights
 * and bytes per block (IQ4_NL blocks are 32 weights, the rest 256).
 * gname/gf: the group entry (q4o matvec_group, one dispatch for all
 * selected experts); NULL until the type's group kernel is ported. */
typedef struct {
    uint32_t type;
    const char *kname;
    CUfunction f;
    const uint8_t *(*grid)(void);
    uint32_t grid_bytes;
    CUdeviceptr dgrid;
    int ksigns;
    uint32_t bs, ts;
    const char *gname;
    CUfunction gf;
} iq_gemv_desc;
static iq_gemv_desc iq_gemvs[] = {
    { GGML_TYPE_IQ2_XXS, "iq2xxs_gemv", NULL, ggml_iq2xxs_grid,   2048, 0, 1, 256,  66, NULL, NULL },
    { GGML_TYPE_IQ2_XS,  "iq2xs_gemv",  NULL, ggml_iq2xs_grid,    4096, 0, 1, 256,  74, NULL, NULL },
    { GGML_TYPE_IQ2_S,   "iq2s_gemv",   NULL, ggml_iq2s_grid,     8192, 0, 0, 256,  82, "iq2s_gemv_group", NULL },
    { GGML_TYPE_IQ3_XXS, "iq3xxs_gemv", NULL, ggml_iq3xxs_grid,   1024, 0, 1, 256,  98, NULL, NULL },
    { GGML_TYPE_IQ3_S,   "iq3s_gemv",   NULL, ggml_iq3s_grid,     2048, 0, 0, 256, 110, NULL, NULL },
    { GGML_TYPE_IQ1_S,   "iq1s_gemv",   NULL, ggml_iq1s_grid,    16384, 0, 0, 256,  50, NULL, NULL },
    { GGML_TYPE_IQ1_M,   "iq1m_gemv",   NULL, ggml_iq1s_grid,    16384, 0, 0, 256,  56, NULL, NULL },
    { GGML_TYPE_IQ4_XS,  "iq4xs_gemv",  NULL, ggml_kvalues_iq4nl,   16, 0, 0, 256, 136, NULL, NULL },
    { GGML_TYPE_IQ4_NL,  "iq4nl_gemv",  NULL, ggml_kvalues_iq4nl,   16, 0, 0,  32,  18, NULL, NULL },
};
#define N_IQ_GEMV ((int)(sizeof(iq_gemvs) / sizeof(iq_gemvs[0])))
/* shared auxiliary tables: ksigns_iq2xs (IQ2_XXS/IQ2_XS/IQ3_XXS) and
 * kvalues_iq4nl (IQ4_XS/IQ4_NL, also uploaded as their grid param) */
static CUdeviceptr d_ksigns, d_iq4nl;
/* greedy decode on device: argmax over dlogits, 4-byte read-back */
static int gpu_greedy, greedy_tok;
/* V3D subset argmax (no shared memory): argmax_f32_parts runs 1024 threads
 * that each write a (value bits, index) pair; the host reduces the pairs.
 * f_argmax aliases it when the image carries no classic argmax_f32. */
#define ARGMAX_PARTS 1024
static CUfunction f_argmax_parts;
static int argmax_parts;
/* 256 measured best for the multi-x prefill path (78 ms vs 80 at 128 and
 * 83 at 512, same-boot A/B); single-column/decode launches use 512: Gemma's
 * N=10240 gate/up fused GEMV gains ~4% decode while Llama/Qwen stay flat. */
static int gemv_warp_cap = 512;
static int gemv_mx_warp_cap = 256;
static int q4_small_block = 512;
/* device workgroup ceiling: launch1d clamps block to this so the warps==128
 * -> 512-thread heuristic stays valid on backends capped at 256 (V3D CSD). */
static int launch_block_max = 1024;
static CUdeviceptr dK, dV;   /* [L, ctx_max, n_head_kv, hd] each */
static CUdeviceptr dx, dxn, dq, dqkv, dao, dao2, dx2, dxn2,
                   dgate, d_up, dgu, dhid, dff, dxa, dxb, dlogits, d_greedy,
                   d_greedy2, d_gqa_scratch, d_sk_part, d_rms_part;
static CUdeviceptr d_ff_ones, d_escale, d_rope_cs, d_zeros;
/* batch scratch (verification only) */
static CUdeviceptr bx, bxn, bq, bqkv, bao, bx2, bxn2, bg, bu, bgu, bh, bf, bl,
                   bxm;

static CUdeviceptr allocf(size_t nfloats)
{
    CUdeviceptr p;
    CHECK(kuMemAlloc(&p, nfloats * sizeof(float)));
    return p;
}

static CUdeviceptr upload_const(float val, int n)
{
    float *h = malloc((size_t)n * 4);
    for (int i = 0; i < n; i++)
        h[i] = val;
    CUdeviceptr p = allocf((size_t)n);
    CHECK(kuMemcpyHtoD(p, h, (size_t)n * 4));
    free(h);
    return p;
}

/* --prof: wall time per kernel class (each launch is waited for) */
enum { P_RMS, P_ELT, P_ROPE, P_GQA, P_F32, P_Q4K, P_Q6K, P_Q8, P_Q5K, P_IQ,
       P_HEAD, P_EMB, P_D2H, P_ARG, P_SMP, P_N };
static const char *const prof_name[P_N] = { "rmsnorm", "add/mul/silu", "rope",
    "attention", "gemv f32", "gemv q4k", "gemv q6k", "gemv q8_0", "gemv q5k",
    "gemv iq", "lm_head",
    "emb row", "logits d2h", "argmax", "emit" };
static int prof_on, prof_cat;
static double prof_ms[P_N], prof_bytes[P_N];
static long prof_cnt[P_N];

void llm_set_prof(int on)
{
    prof_on = on;
    memset(prof_ms, 0, sizeof(prof_ms));
    memset(prof_bytes, 0, sizeof(prof_bytes));
    memset(prof_cnt, 0, sizeof(prof_cnt));
}

/* benchmarking: keep generating to max_tokens through end tokens */
static int ignore_eos;

void llm_set_ignore_eos(int on)
{
    ignore_eos = on;
}

static double now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static void prof_report(void)
{
    double tot = 0;
    for (int i = 0; i < P_N; i++)
        tot += prof_ms[i];
    printf("profile (%.1f ms in kernels):\n", tot);
    for (int i = 0; i < P_N; i++) {
        if (!prof_cnt[i])
            continue;
        printf("  %-13s %7ld calls %9.1f ms %5.1f%% %7.2f us/call",
               prof_name[i], prof_cnt[i], prof_ms[i],
               100.0 * prof_ms[i] / tot, 1e3 * prof_ms[i] / (double)prof_cnt[i]);
        if (prof_bytes[i] > 0)
            printf(" %6.2f GB/s", prof_bytes[i] / prof_ms[i] * 1e-6);
        printf("\n");
    }
}

static void launch1d(CUfunction f, int n, int block, void **p)
{
    if (block > launch_block_max)
        block = launch_block_max;
    llm_launch_n++;
    if (llm_launch_n == 1) {
        const char *qon = getenv("LLM_QC_AN");
        qc_an_on = qon && strcmp(qon, "0") != 0;
        if (qc_an_on) {
            /* mirror backend.c q8b_ctx_create: the batched driver already
             * amortizes launch round trips, so fusion's parallelism cost
             * outweighs its launch-count win there (-8% tg measured).  Only
             * engage when every launch pays its own round trip. */
            const char *ksync = getenv("KUDA_Q8B_SYNC");
            const char *kbatch = getenv("KUDA_Q8B_BATCH");
            int dsync = ksync && *ksync && *ksync != '0';
            int dbatch = !dsync && !(kbatch && *kbatch == '0');
            if (dbatch) {
                qc_an_on = 0;
                printf("llm: qc an declined: batched driver amortizes launches\n");
            }
        }
    }
    static int launch_trace = -1;
    if (launch_trace < 0) {
        const char *e = getenv("LLM_TRACE");
        launch_trace = e && *e && e[0] != '0';
    }
    if (launch_trace && llm_launch_n <= 20)
        printf("llm: launch #%lu cat=%s n=%d block=%d\n", llm_launch_n,
               prof_cat < P_N ? prof_name[prof_cat] : "?", n, block);
    /* the launch trace goes to a slow serial console; timing it charged ~10 ms
     * to each of the first 20 launches and made their categories look dominant */
    double t0 = prof_on ? now_ms() : 0;
    CHECK(kuLaunchKernel(f, (n + block - 1) / block, 1, 1,
                         block, 1, 1, 0, stream, p, NULL));
    if (prof_on) {
        /* launches are queued: wait for this one so its time lands here */
        CHECK(kuStreamSynchronize(stream));
        prof_ms[prof_cat] += now_ms() - t0;
        prof_cnt[prof_cat]++;
    }
}

/* generic device argmax: classic argmax_f32 returns the index in out[0];
 * the V3D parts variant writes ARGMAX_PARTS (value bits, index) pairs per
 * row, reduced here with the same NaN/tie rules (NaN never wins, ties keep
 * the lowest index, all-NaN is 0) */
static int greedy_row_ints(void)
{
    return argmax_parts ? 2 * ARGMAX_PARTS : 1;
}

static size_t greedy_row_bytes(void)
{
    return (size_t)greedy_row_ints() * sizeof(int);
}

static void launch_argmax(CUdeviceptr x, int n, CUdeviceptr out_row)
{
    void *pa[3] = { &x, &n, &out_row };
    prof_cat = P_ARG;
    launch1d(f_argmax, 1024, 1024, pa);
}

static int argmax_row(const int *row)
{
    if (!argmax_parts)
        return row[0];
    float bv = -3.402823466e38f;
    int bi = 0x7fffffff;
    for (int t = 0; t < ARGMAX_PARTS; t++) {
        union { int i; float f; } cvt;
        cvt.i = row[2 * t];
        float v = cvt.f;
        int idx = row[2 * t + 1];
        if (v > bv || (v == bv && idx < bi)) {
            bv = v;
            bi = idx;
        }
    }
    return bi == 0x7fffffff ? 0 : bi;
}

static int argmax_read_row(CUdeviceptr row_dev)
{
    if (!argmax_parts) {
        int id = 0;
        CHECK(kuMemcpyDtoH(&id, row_dev, sizeof(int)));
        return id;
    }
    int buf[2 * ARGMAX_PARTS];
    CHECK(kuMemcpyDtoH(buf, row_dev, sizeof(buf)));
    return argmax_row(buf);
}

static void argmax_read_rows(CUdeviceptr rows_dev, int T, int *out)
{
    if (!argmax_parts) {
        CHECK(kuMemcpyDtoH(out, rows_dev, (size_t)T * sizeof(int)));
        return;
    }
    for (int t = 0; t < T; t++)
        out[t] = argmax_read_row(rows_dev + (size_t)t * greedy_row_bytes());
}

static void launch2d(CUfunction f, int nx, int ny, int block, void **p)
{
    if (block > launch_block_max)
        block = launch_block_max;
    llm_launch_n++;
    double t0 = prof_on ? now_ms() : 0;
    CHECK(kuLaunchKernel(f, nx, ny, 1, block, 1, 1, 0, stream, p, NULL));
    if (prof_on) {
        CHECK(kuStreamSynchronize(stream));
        prof_ms[prof_cat] += now_ms() - t0;
        prof_cnt[prof_cat]++;
    }
}

static void k_rms_eps(CUdeviceptr x, CUdeviceptr g, CUdeviceptr y,
                      int rows, int cols, float eps)
{
    prof_cat = P_RMS;
    if (rms_split_on && cols >= 256 && rows <= rms_scratch_rows &&
        (cols + 31) / 32 <= rms_c_max) {
        /* chunked sum-of-squares -> per-row inv -> parallel apply; the
         * one-thread-per-row body serializes every load on decode rows */
        int C = (cols + 31) / 32;
        CUdeviceptr inv = d_rms_part + (size_t)rms_scratch_rows * rms_c_max;
        void *ps[5] = { &x, &d_rms_part, &rows, &cols, &C };
        launch1d(f_rms_ss, rows * C, 128, ps);
        void *pi[6] = { &d_rms_part, &inv, &rows, &cols, &C, &eps };
        launch1d(f_rms_inv, rows, 64, pi);
        void *pa[6] = { &x, &g, &inv, &y, &rows, &cols };
        launch1d(f_rms_apply, rows * cols, 256, pa);
        return;
    }
    void *p[6] = { &x, &g, &y, &rows, &cols, &eps };
    launch1d(f_rms, rows * 64, 64, p);
}

static void k_rms(CUdeviceptr x, CUdeviceptr g, CUdeviceptr y,
                  int rows, int cols)
{
    k_rms_eps(x, g, y, rows, cols, cfg->rms_eps);
}

static void k_add(CUdeviceptr a, CUdeviceptr b, CUdeviceptr c, int n)
{
    void *p[4] = { &a, &b, &c, &n };
    prof_cat = P_ELT;
    launch1d(f_add, n, 128, p);
}

static void k_mul(CUdeviceptr a, CUdeviceptr b, CUdeviceptr c, int n)
{
    void *p[4] = { &a, &b, &c, &n };
    prof_cat = P_ELT;
    launch1d(f_mul, n, 128, p);
}

static void k_silu(CUdeviceptr x, int n)
{
    void *p[2] = { &x, &n };
    prof_cat = P_ELT;
    launch1d(f_silu, n, 128, p);
}

static void k_gelu(CUdeviceptr x, int n)
{
    void *p[2] = { &x, &n };
    prof_cat = P_ELT;
    launch1d(f_gelu, n, 128, p);
}

static void k_scale(CUdeviceptr x, CUdeviceptr scale, int n);

static void k_gelu_mul(CUdeviceptr g, CUdeviceptr u, CUdeviceptr h, int n)
{
    if (!f_gelu_mul) {
        k_gelu(g, n);
        k_mul(g, u, h, n);
        return;
    }
    void *p[4] = { &g, &u, &h, &n };
    prof_cat = P_ELT;
    launch1d(f_gelu_mul, n, 128, p);
}

/* y[t*cols+c] = gelu(a[t*cols+c]) * b[t*bstride+c], one launch for T rows */
static void k_gelu_mul_rows(CUdeviceptr a, CUdeviceptr b, CUdeviceptr y,
                            int rows, int cols, int bstride)
{
    if (!f_gelu_mul_rows) {
        for (int t = 0; t < rows; t++)
            k_gelu_mul(a + (size_t)t * cols * 4, b + (size_t)t * bstride * 4,
                       y + (size_t)t * cols * 4, cols);
        return;
    }
    void *p[6] = { &a, &b, &y, &rows, &cols, &bstride };
    prof_cat = P_ELT;
    launch1d(f_gelu_mul_rows, rows * cols, 128, p);
}

/* y = residual + rmsnorm(x) * gain, T rows sharing the gain row */
static CUdeviceptr rms_add_scratch;
static size_t rms_add_scratch_sz;

static void k_rms_add(CUdeviceptr x, CUdeviceptr g, CUdeviceptr r,
                      CUdeviceptr y, int rows, int cols)
{
    if (!f_rms_add) {
        if (r == y || r == x) {
            /* in-place residual: rmsnorm into y would clobber r before the
             * add reads it (layer-end scale passes r == y), so stage the
             * norm in scratch first */
            size_t need = (size_t)rows * cols * 4;
            if (rms_add_scratch_sz < need) {
                if (rms_add_scratch)
                    CHECK(kuMemFree(rms_add_scratch));
                CHECK(kuMemAlloc(&rms_add_scratch, need));
                rms_add_scratch_sz = need;
            }
            k_rms(x, g, rms_add_scratch, rows, cols);
            k_add(r, rms_add_scratch, y, rows * cols);
        } else {
            k_rms(x, g, y, rows, cols);
            k_add(r, y, y, rows * cols);
        }
        return;
    }
    float eps = cfg->rms_eps;
    void *p[7] = { &x, &g, &r, &y, &rows, &cols, &eps };
    prof_cat = P_RMS;
    int blk = (cols & 3) == 0 ? 512 : 64;
    launch1d(f_rms_add, rows * blk, blk, p);
}

/* y = (residual + rmsnorm(x) * gain) * scale[0] */
static void k_rms_add_scale(CUdeviceptr x, CUdeviceptr g, CUdeviceptr r,
                            CUdeviceptr s, CUdeviceptr y, int rows, int cols)
{
    if (!f_rms_add_scale) {
        k_rms_add(x, g, r, y, rows, cols);
        k_scale(y, s, rows * cols);
        return;
    }
    float eps = cfg->rms_eps;
    void *p[8] = { &x, &g, &r, &s, &y, &rows, &cols, &eps };
    prof_cat = P_RMS;
    launch1d(f_rms_add_scale, rows * 64, 64, p);
}

/* y = (residual + rmsnorm(x) * gain) * scale[0]; y2 = rmsnorm(y) * gain2 */
static void k_rms_add_scale_norm(CUdeviceptr x, CUdeviceptr g, CUdeviceptr r,
                                 CUdeviceptr s, CUdeviceptr y,
                                 CUdeviceptr g2, CUdeviceptr y2,
                                 int rows, int cols)
{
    if (!f_rms_add_scale_norm) {
        k_rms_add_scale(x, g, r, s, y, rows, cols);
        k_rms(y, g2, y2, rows, cols);
        return;
    }
    float eps = cfg->rms_eps;
    void *p[10] = { &x, &g, &r, &s, &y, &g2, &y2, &rows, &cols, &eps };
    prof_cat = P_RMS;
    int blk = (cols & 3) == 0 ? 512 : 64;
    launch1d(f_rms_add_scale_norm, rows * blk, blk, p);
}

static void k_scale(CUdeviceptr x, CUdeviceptr scale, int n)
{
#ifdef LLM_HOST
    float *xp = (float *)(uintptr_t)x;
    float s = *(const float *)(uintptr_t)scale;
    for (int i = 0; i < n; i++)
        xp[i] *= s;
#else
    void *p[3] = { &x, &scale, &n };
    prof_cat = P_ELT;
    launch1d(f_scale, n, 128, p);
#endif
}

static void k_rope(CUdeviceptr x, int rows, int heads, int pos0)
{
    int cols = cfg->head_dim;
    float base = cfg->rope_theta;
    prof_cat = P_ROPE;
    if (ad->rope == ROPE_PAIR) {
        /* interleaved pairs; llama3 scaling divides pair j by ff[j]
         * (all-ones buffer when the model has no rope_freqs tensor) */
        CUdeviceptr ff = E.has_rope_freqs ? w_rope_freqs.ptr : d_ff_ones;
        if (getenv("LLM_DBG")) {
            static int rope_dbg = 0;
            if (!rope_dbg) {
                rope_dbg = 1;
                float ffh[8];
                kuMemcpyDtoH(ffh, ff, 8 * 4);
                printf("DBG rope PAIR hasfreq=%d cols=%d base=%g ff[0..3]=%g %g %g %g\n",
                       E.has_rope_freqs, cols, base, ffh[0], ffh[1], ffh[2], ffh[3]);
            }
        }
        void *p[7] = { &x, &rows, &cols, &heads, &pos0, &base, &ff };
        launch1d(f_rope, rows * (cols / 2), 64, p);
    } else if (E.has_rope_freqs) {
        CUdeviceptr ff = w_rope_freqs.ptr;
        if (getenv("LLM_DBG")) {
            static int rope_dbg = 0;
            if (!rope_dbg) {
                rope_dbg = 1;
                float ffh[8];
                kuMemcpyDtoH(ffh, ff, 8 * 4);
                printf("DBG rope cols=%d base=%g ff[0..3]=%g %g %g %g\n",
                       cols, base, ffh[0], ffh[1], ffh[2], ffh[3]);
            }
        }
        void *p[7] = { &x, &rows, &cols, &heads, &pos0, &base, &ff };
        launch1d(f_rope, rows * (cols / 2), 64, p);
    } else {
        void *p[6] = { &x, &rows, &cols, &heads, &pos0, &base };
        launch1d(f_rope, rows * (cols / 2), 64, p);
    }
}

static void k_rope4(CUdeviceptr x, int rows, int heads, int pos0,
                    int cols, float base, CUdeviceptr ff)
{
    prof_cat = P_ROPE;
    if (ff) {
        void *p[7] = { &x, &rows, &cols, &heads, &pos0, &base, &ff };
        launch1d(f_rope, rows * (cols / 2), 64, p);
    } else {
        void *p[6] = { &x, &rows, &cols, &heads, &pos0, &base };
        launch1d(f_rope_plain, rows * (cols / 2), 64, p);
    }
}

/* qwen35: causal conv + SiLU over T tokens, state = last conv_k-1 inputs */
static void k_ssm_conv(CUdeviceptr x, CUdeviceptr state, CUdeviceptr w,
                       CUdeviceptr y, CUdeviceptr snap, int T, int C, int K)
{
    void *p[8] = { &x, &state, &w, &y, &snap, &T, &C, &K };
    prof_cat = P_ELT;
    launch1d(f_ssm_conv, C, 128, p);
}

/* qwen35: gated delta rule over T tokens, one thread per state column */
static void k_gdn(CUdeviceptr qkv, CUdeviceptr alpha, CUdeviceptr beta,
                  CUdeviceptr dt, CUdeviceptr a, CUdeviceptr state,
                  CUdeviceptr out, CUdeviceptr snap, int T)
{
    int Hk = q35_hk, Hv = q35_hv, S = q35_S;
    float eps = cfg->rms_eps;
    void *p[13] = { &qkv, &alpha, &beta, &dt, &a, &state, &out, &snap,
                    &T, &Hk, &Hv, &S, &eps };
    prof_cat = P_GQA;
    launch1d(f_gdn, Hv * S, 128, p);
}

/* qwen35: NeoX rope on the first q35_rot dims of each head row */
static void k_rope_part(CUdeviceptr x, int rows, int heads, int pos0)
{
    int cols = cfg->head_dim, rot = q35_rot;
    float base = cfg->rope_theta;
    void *p[7] = { &x, &rows, &cols, &heads, &pos0, &base, &rot };
    prof_cat = P_ROPE;
    launch1d(f_rope_part, rows * (rot / 2), 64, p);
}

static void k_sigmoid_mul(CUdeviceptr x, CUdeviceptr g, CUdeviceptr y, int n)
{
    void *p[4] = { &x, &g, &y, &n };
    prof_cat = P_ELT;
    launch1d(f_sigmoid_mul, n, 128, p);
}

static void k_gqa4(CUdeviceptr q, CUdeviceptr Kc, CUdeviceptr Vc,
                   CUdeviceptr out, int hd, int plen)
{
    int heads = cfg->n_head, kv = cfg->n_head_kv;
    float scale = 1.0f;
    void *p[10] = { &q, &Kc, &Vc, &out, &heads, &kv, &hd, &plen,
                    &ctx_max, &scale };
    prof_cat = P_GQA;
    static int g42w = -1;
    if (g42w < 0) { const char *e = getenv("LLM_G4_GQA2W"); g42w = e && e[0] == '1'; }
    if (g42w && f_gqa2w && (hd == 256 || hd == 512)) {
        launch1d(f_gqa2w, heads * 512, 512, p);
        return;
    }
    int block = hd == 256 ? 768 : 512;
    launch1d(f_gqa, heads * block, block, p);
}

static size_t g4_kv_offset(int l)
{
    size_t off = 0;
    for (int i = 0; i < l; i++)
        off += (size_t)ctx_max * cfg->n_head_kv * g4_layers[i].hd;
    return off;
}

static void k_gqa(CUdeviceptr q, CUdeviceptr Kc, CUdeviceptr Vc,
                  CUdeviceptr out, int plen)
{
    int heads = cfg->n_head, kv = cfg->n_head_kv, hd = cfg->head_dim;
    float scale = att_scale;
    prof_cat = P_GQA;
    if (E.attn_softcap > 0) {
        float cap = E.attn_softcap;
        void *p[11] = { &q, &Kc, &Vc, &out, &heads, &kv, &hd, &plen,
                        &ctx_max, &scale, &cap };
        launch1d(f_gqa_sc, heads * 256, 256, p);
    } else {
        void *p[10] = { &q, &Kc, &Vc, &out, &heads, &kv, &hd, &plen,
                        &ctx_max, &scale };
        int G = kv > 0 && heads % kv == 0 ? heads / kv : 0;
        if (f_gqa3_hd64 && G == 4 && hd == 64) {
            launch1d(f_gqa3_hd64, kv * gqa3_hd64_warp_cap * 32,
                     gqa3_hd64_warp_cap * 32, p);
        } else if (f_gqa3 && (G == 1 || G == 2 || G == 4) && hd <= 128 &&
            (hd & 3) == 0) {
            /* block-per-KV-head: each K/V row is fetched once for its whole
             * query group.  Warps are bounded by the kernel's merge scratch
             * (GQA3_SMEM floats in attention_decode_gqa.cu). */
            int w = (10240 - 3) / (G * (hd + 3));
            int wcap = gqa3_warp_cap;
            if (hd <= 64 && wcap > 16)
                wcap = 16;
            if (w > wcap)
                w = wcap;
            launch1d(f_gqa3, kv * w * 32, w * 32, p);
        } else if (f_gqa2 && hd <= 128 && (hd & 3) == 0) {
            /* The online kernel holds a single float4 per lane. */
            launch1d(f_gqa2, heads * 256, 256, p);
        } else if (gqa_split_on && plen <= ctx_max) {
            /* Apple9/V3D-class subsets: the scalar base body runs one thread
             * per head and re-reads K/V G times.  The split trio keeps the
             * same FP order (bit-identical logits) with one thread per
             * (head,pos) / head / (head,dim); the extra launches ride free
             * inside a batched driver Work. */
            void *ps[8] = { &q, &Kc, &d_gqa_scratch, &heads, &kv, &hd,
                            &plen, &scale };
            launch1d(f_gqa_sp, heads * plen, 256, ps);
            if (gqa_sm_split_on) {
                /* the fused softmax pays 2*plen serial expf per head; split
                 * it into parallel exp precompute + ascending-p sum (same
                 * FP order, bit-identical weights).  exps/weights reuse the
                 * scores scratch in place (one thread per element); maxv and
                 * sums sit past the [heads, ctx_max] scores region. */
                CUdeviceptr maxv = d_gqa_scratch +
                                   (size_t)heads * ctx_max * 4;
                CUdeviceptr sums = maxv + (size_t)heads * 4;
                void *pmx[4] = { &d_gqa_scratch, &maxv, &heads, &plen };
                launch1d(f_gqa_sm_max, heads, 64, pmx);
                void *pex[5] = { &d_gqa_scratch, &maxv, &d_gqa_scratch,
                                 &heads, &plen };
                launch1d(f_gqa_sm_exp, heads * plen, 256, pex);
                void *psm[4] = { &d_gqa_scratch, &sums, &heads, &plen };
                launch1d(f_gqa_sm_sum, heads, 64, psm);
                void *pap[5] = { &d_gqa_scratch, &sums, &d_gqa_scratch,
                                 &heads, &plen };
                launch1d(f_gqa_sm_apply, heads * plen, 256, pap);
            } else {
                void *pm[3] = { &d_gqa_scratch, &heads, &plen };
                launch1d(f_gqa_sm, heads, 64, pm);
            }
            void *po[7] = { &d_gqa_scratch, &Vc, &out, &heads, &kv, &hd,
                            &plen };
            launch1d(f_gqa_ov, heads * hd, 256, po);
        } else {
            /* A full block lets Orin vectorize short hd=256 queries. */
            launch1d(f_gqa, heads * 256, 256, p);
        }
    }
}

/* host-resident weight GEMV: dequantize a row chunk into a scratch slot,
 * upload it, and run the same F32 kernel the resident path uses.
 * Slots rotate so a slot is only reused after a sync: one sync per RING
 * chunks instead of one per chunk (each sync is a driver round trip). */
#define W_STREAM_RING_MAX 8
static CUdeviceptr w_stream_dev[W_STREAM_RING_MAX];
static float *w_stream_host;
static size_t w_stream_floats;
static int w_stream_ring = 2;
static size_t w_stream_slot_mb = 64;
static int w_stream_next;
static int w_stream_live;

static int w_stream_init(void)
{
    if (w_stream_dev[0])
        return 1;
    const char *e = getenv("LLM_STREAM_RING");
    if (e) {
        int r = atoi(e);
        if (r >= 1 && r <= W_STREAM_RING_MAX)
            w_stream_ring = r;
    }
    e = getenv("LLM_STREAM_MB");
    if (e) {
        int mb = atoi(e);
        if (mb >= 4 && mb <= 256)
            w_stream_slot_mb = (size_t)mb;
    }
    /* launches run synchronously on this driver, so the per-token launch
     * count dominates: a bigger slot means fewer, larger row chunks.  Row
     * partitioning does not change f_gemv's per-row arithmetic. */
    size_t nf = (w_stream_slot_mb << 20) / 4;
    w_stream_host = malloc(nf * 4);
    if (!w_stream_host)
        return 0;
    for (int i = 0; i < w_stream_ring; i++) {
        if (kuMemAlloc(&w_stream_dev[i], nf * 4) != KUDA_SUCCESS) {
            for (int j = 0; j < i; j++) {
                kuMemFree(w_stream_dev[j]);
                w_stream_dev[j] = 0;
            }
            free(w_stream_host);
            w_stream_host = NULL;
            return 0;
        }
    }
    w_stream_floats = nf;
    w_stream_next = 0;
    w_stream_live = 0;
    return 1;
}

static void w_gemv_host(int hi, int row0, CUdeviceptr x, CUdeviceptr y,
                        int N, int K)
{
    const gguf_tensor_info *ti = w_host_ti[hi];
    uint32_t ts = ggml_type_size(ti->type), bs = ggml_block_size(ti->type);
    size_t rb = (size_t)(K / bs) * ts;
    const uint8_t *base = w_host_buf[hi];
    if (!w_stream_init() || (size_t)K > w_stream_floats) {
        printf("llm: weight stream scratch unavailable (K=%d)\n", K);
        exit(1);
    }
    int chunk = (int)(w_stream_floats / (size_t)K);
    prof_cat = P_F32;
    /* diagnostic: a stall here (dequant / HtoD) looks identical to a stalled
     * launch from the outside, so name the tensor and the row cursor. */
    static unsigned long wsh_n;
    unsigned long wn = ++wsh_n;
    if (wn <= 16 || (wn % 64) == 0)
        printf("llm: stream %s N=%d K=%d chunk=%d call=%lu at_launch=%lu\n",
               ti->name, N, K, chunk, wn, llm_launch_n);
    for (int row = 0; row < N; row += chunk) {
        int nr = N - row < chunk ? N - row : chunk;
        if (w_stream_live == w_stream_ring) {
            CHECK(kuStreamSynchronize(stream));
            w_stream_live = 0;
        }
        CUdeviceptr wp = w_stream_dev[w_stream_next];
        const uint8_t *src = base + (size_t)(row0 + row) * rb;
        if (ggml_dequantize(ti->type, src, w_stream_host, (uint64_t)nr * K)) {
            printf("llm: stream dequant failed %s\n", ti->name);
            exit(1);
        }
        CHECK(kuMemcpyHtoD(wp, w_stream_host, (size_t)nr * K * 4));
        llm_stream_bytes_n += (unsigned long long)nr * K * 4;
        llm_stream_launch_n++;
        CUdeviceptr nb = 0, yr = y + (size_t)row * 4;
        void *p[6] = { &wp, &x, &nb, &yr, &nr, &K };
        launch1d(f_gemv, nr * 32, 64, p);
        w_stream_next = (w_stream_next + 1) % w_stream_ring;
        w_stream_live++;
    }
}

/* type-dispatched weight GEMV: y[N] = W[N,K] * x[K] */
static void w_gemv(const weight *w, CUdeviceptr x, CUdeviceptr y, int N, int K)
{
    int hi = w_host_find(w->ti);
    if (hi >= 0) {
        if (prof_on)
            prof_bytes[P_F32] += (double)gguf_tensor_nbytes(w->ti);
        w_gemv_host(hi, w->row0, x, y, N, K);
        return;
    }
    CUdeviceptr wp = w->ptr;
    uint32_t type = device_weight_type(w->ti);
    prof_cat = w == &w_emb || w == &w_output ? P_HEAD :
               type == GGML_TYPE_F32 ? P_F32 :
               type == GGML_TYPE_Q8_0 ? P_Q8 :
               type == GGML_TYPE_Q5_K ? P_Q5K :
               (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q4_0 ||
                type == GGML_TYPE_Q4_1) ? P_Q4K : P_Q6K;
    if (prof_on)
        prof_bytes[prof_cat] += (double)N * row_bytes(w, K);
    if (type == GGML_TYPE_F32) {
        CUdeviceptr nb = 0;
        void *p[6] = { &wp, &x, &nb, &y, &N, &K };
        int warps = N > 384 ? 384 : N;
        launch1d(f_gemv, warps * 32, 128, p);
    } else if (type == GGML_TYPE_Q4_0 && f_q4_0_gemv) {
        void *p[5] = { &wp, &x, &y, &N, &K };
        int warps = (N + 15) / 16;
        if (warps > gemv_warp_cap)
            warps = gemv_warp_cap;
        launch1d(f_q4_0_gemv, warps * 32, 256, p);
    } else if (type == GGML_TYPE_Q4_1 && f_q4_1_gemv) {
        void *p[5] = { &wp, &x, &y, &N, &K };
        int warps = (N + 15) / 16;
        if (warps > gemv_warp_cap)
            warps = gemv_warp_cap;
        launch1d(f_q4_1_gemv, warps * 32, 256, p);
    } else if (type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q5_K) {
        void *p[5] = { &wp, &x, &y, &N, &K };
        launch1d(type == GGML_TYPE_Q8_0 ? f_q8_0_gemv : f_q5k_gemv,
                 N * 32, 128, p);
    } else {
        /* Keep large vocabulary launches within the Q4_K kernel's tested row range. */
        int chunk = w->ti->type == GGML_TYPE_Q4_K && N > 65536 ? 65536 : N;
        for (int row = 0; row < N; row += chunk) {
            int nr = N - row < chunk ? N - row : chunk;
            CUdeviceptr wr = wp + weight_row_offset(w, row, K);
            CUdeviceptr yr = y + (size_t)row * 4;
            void *p[5] = { &wr, &x, &yr, &nr, &K };
            /* R8S1 wins on large-N short-K Q4_K rows (gemma gate/up/q, head
             * chunks); long-K down and small N keep the R4S2 baseline */
            CUfunction f = w->ti->type == GGML_TYPE_Q4_K ?
                     (q4_packed ? f_q4k_gemvr :
                      (K <= 2560 && nr >= 4096 && f_q4k_r8s1 ?
                       f_q4k_r8s1 : f_q4k_gemv)) :
                     (q6_packed ? f_q6k_gemvr :
                      q6_pad ? f_q6k_gemvw : f_q6k_gemv);
            /* split-K: the no-shuffle scalar row bodies are latency-bound
             * (~1 GB/s) at decode-sized N; fan out over K chunks into
             * partials + a serial reduce (ids-verified association).  The
             * q6k twin needs the 212-byte padded layout (q6k_gemvw). */
            CUfunction fsk = f == f_q6k_gemvw ? f_q6k_sk :
                             (f == f_q4k_gemv || f == f_q4k_r8s1) ?
                             f_q4k_sk : NULL;
            if (gemv_split_on && fsk && (K % 256) == 0) {
                int nb = K / 256, S = 1;
                while (S < 8 && S * 2 <= nb && nr * S * 2 <= sk_part_cap)
                    S *= 2;
                if (S > 1) {
                    void *ps[6] = { &wr, &x, &d_sk_part, &nr, &K, &S };
                    launch1d(fsk, nr * S, 256, ps);
                    void *pr[4] = { &d_sk_part, &yr, &nr, &S };
                    launch1d(f_sk_red, nr, 256, pr);
                    continue;
                }
            }
            /* The portable build compiles one row per warp, the mma build
             * sixteen; q4k_gemv3/q6k_gemv3 exist only in the mma build. */
            int rpw = (!f_q4k_gemv3 && !f_q6k_gemv3 &&
                       (f == f_q4k_gemv || f == f_q6k_gemv)) ? 1 : 16;
            int warps = (nr + rpw - 1) / rpw;
            if (warps > gemv_warp_cap)
                warps = gemv_warp_cap;
            /* Orin: 512 maximises resident warps (one block per SM).  The
             * padded q6_K path keeps its own sizing. */
            int block = q6_pad ? (warps == 128 ? 512 : 256) : 512;
            if (f == f_q4k_gemvr && nr == 2048 && K <= 2048)
                block = q4_small_block;
            if (f == f_q6k_gemvr && !q6_pad &&
                w->ti->type == GGML_TYPE_Q6_K &&
                (((uintptr_t)x | (uintptr_t)wr) & 15) == 0) {
                int groups = (nr + 15) / 16;
                if (groups >= 144 && groups <= 256) {
                    int ks = 2, gpb = 8;
                    int nb = (groups + gpb - 1) / gpb;
                    int gx = (nb + ks - 1) / ks;
                    launch2d(f, gx, ks, 512, p);
                    continue;
                }
            }
            launch1d(f, warps * 32, block, p);
        }
    }
}

/* up to three consecutive same-type quantized weights against one x share a
 * launch (and its digit tables): q/k/v, gate/up */
static int w_gemv_n(const weight *const *w, const CUdeviceptr *y, const int *N,
                    int n, CUdeviceptr x, int K, int rope_pos)
{
    if (!prof_on && n == 3 && f_q4q6k_gemv3r && q4_packed && q6_packed &&
        w[0]->ptr && w[1]->ptr && w[2]->ptr &&
        w[0]->ti->type == GGML_TYPE_Q4_K && w[1]->ti->type == GGML_TYPE_Q4_K &&
        w[2]->ti->type == GGML_TYPE_Q6_K) {
        int g4 = (N[0] + 15) / 16 + (N[1] + 15) / 16;
        int warps = ((g4 + 7) & ~7) + (N[2] + 15) / 16;
        if (warps <= 192) {
            CUdeviceptr W[3] = { w[0]->ptr, w[1]->ptr, w[2]->ptr };
            CUdeviceptr Y[3] = { y[0], y[1], y[2] };
            int NN[3] = { N[0], N[1], N[2] };
            if (rope_pos >= 0 && f_q4q6k_gemv3r_rope && d_rope_cs &&
                !ad->qkv_bias && !ad->qk_norm) {
                CUdeviceptr cs = d_rope_cs +
                                 (size_t)rope_pos * cfg->head_dim * 4;
                int hd = cfg->head_dim;
                void *p[13] = { &W[0], &Y[0], &NN[0], &W[1], &Y[1], &NN[1],
                                &W[2], &Y[2], &NN[2], &x, &K, &cs, &hd };
                launch1d(f_q4q6k_gemv3r_rope, warps * 32, 256, p);
                return 1;
            }
            void *p[11] = { &W[0], &Y[0], &NN[0], &W[1], &Y[1], &NN[1],
                            &W[2], &Y[2], &NN[2], &x, &K };
            launch1d(f_q4q6k_gemv3r, warps * 32, 256, p);
            return 0;
        }
    }
    int i = 0;
    while (i < n) {
        int t = w[i]->ti->type, j = i + 1;
        int fuse_rope = rope_pos >= 0 && n == 3 && i == 0 && t == GGML_TYPE_Q4_K &&
                        q4_packed && f_q4k_gemv3r_rope && d_rope_cs &&
                        w[0]->ptr && w[1]->ptr && w[2]->ptr &&
                        !ad->qkv_bias && !ad->qk_norm;
        int portable3 = t == GGML_TYPE_Q4_K && f_q4k_gemv3p;
        if (portable3) {
            const char *e3 = getenv("KUDA_GEMV3");
            if (e3 && *e3 && atoi(e3) == 0)
                portable3 = 0;
        }
        CUfunction f3 = t == GGML_TYPE_Q4_K ?
                        (portable3 ? f_q4k_gemv3p :
                         q4_packed ? f_q4k_gemv3r : f_q4k_gemv3) :
                        t == GGML_TYPE_Q6_K ?
                        (q6_packed ? f_q6k_gemv3r :
                         q6_pad ? NULL : f_q6k_gemv3) :
                        t == GGML_TYPE_Q4_0 ? f_q4_0_gemv3 : NULL;
        if (!w[i]->ptr)
            f3 = NULL;
        while (f3 && j < n && j - i < 3 && (int)w[j]->ti->type == t && w[j]->ptr)
            j++;
        if (fuse_rope && j == n) {
            CUdeviceptr W[3] = { w[0]->ptr, w[1]->ptr, w[2]->ptr };
            CUdeviceptr Y[3] = { y[0], y[1], y[2] };
            int NN[3] = { N[0], N[1], N[2] };
            CUdeviceptr cs = d_rope_cs + (size_t)rope_pos * cfg->head_dim * 4;
            int hd = cfg->head_dim;
            void *p[13] = { &W[0], &Y[0], &NN[0], &W[1], &Y[1], &NN[1],
                            &W[2], &Y[2], &NN[2], &x, &K, &cs, &hd };
            int warps = (NN[0] + 15) / 16 + (NN[1] + 15) / 16 +
                        (NN[2] + 15) / 16;
            if (warps > 192)
                warps = 128;
            launch1d(f_q4k_gemv3r_rope, warps * 32, 256, p);
            return 1;
        }
        if (j - i < 2) {
            w_gemv(w[i], x, y[i], N[i], K);
            i++;
            continue;
        }
        CUdeviceptr W[3] = { 0, 0, 0 }, Y[3] = { 0, 0, 0 };
        int NN[3] = { 0, 0, 0 }, warps = 0;
        prof_cat = (t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q4_0 ||
                    t == GGML_TYPE_Q4_1) ? P_Q4K : P_Q6K;
        for (int m = i; m < j; m++) {
            W[m - i] = w[m]->ptr;
            Y[m - i] = y[m];
            NN[m - i] = N[m];
            warps += portable3 ? N[m] : (N[m] + 15) / 16;
            if (prof_on)
                prof_bytes[prof_cat] += (double)gguf_tensor_nbytes(w[m]->ti);
        }
        /* Q/K/V and Q/K need 192/160 groups: one warp each avoids a second
         * half-empty wave.  Larger launches keep the 16-block table amortization. */
        if (!portable3) {
            if (gemv_warp_cap > 192) {
                if (warps > gemv_warp_cap)
                    warps = gemv_warp_cap;
            } else if (warps > 192) {
                warps = 128;
            }
        }
        void *p[11] = { &W[0], &Y[0], &NN[0], &W[1], &Y[1], &NN[1],
                        &W[2], &Y[2], &NN[2], &x, &K };
        int block = portable3 ? 256 : (warps == 128 ? 512 : 256);
        if (portable3) {
            /* The portable fused body is one row per warp.  Keep more than
             * the generic 512-warp cap so a 3-matrix QKV or 2-matrix gate/up
             * launch still fills all 40 CUs instead of serialising rows. */
            int cap3 = 3072;
            const char *e = getenv("KUDA_GEMV3_WARPS");
            if (e && *e) {
                int v = atoi(e);
                if (v >= 32 && v <= 4096) cap3 = v;
            }
            if (warps > cap3) warps = cap3;
        }
        const char *gb = getenv("KUDA_GEMV_BLOCK");
        if (gb && *gb) {
            int v = atoi(gb);
            if (v >= 64 && v <= 1024 && (v & 31) == 0)
                block = v;
        }
        launch1d(f3, warps * 32, block, p);
        i = j;
    }
    return 0;
}

/* s = a + b;  y = rmsnorm(s) * g   (one row) */
static void k_add_rms(CUdeviceptr a, CUdeviceptr b, CUdeviceptr s_,
                      CUdeviceptr g, CUdeviceptr y, int cols)
{
    /* Apple9's fused add_rmsnorm is a serial thread-0 reduction (~400us on a
     * decode row, 8x/token = the whole kernel-sum-vs-token gap).  When the
     * split rmsnorm is available, materialize the residual with the parallel
     * vec_add and run the chunked split norm: identical s=a+b values, the
     * ids-verified chunked sum-of-squares (see rmsnorm.cu).  Extra launches
     * ride free inside a batched Work.  LLM_ADD_RMS_SPLIT=0 keeps the fused
     * kernel for A/B. */
    static int ars_on = -1;
    if (ars_on < 0) {
        const char *e = getenv("LLM_ADD_RMS_SPLIT");
        ars_on = e ? e[0] == '1' : 1;
    }
    if (!f_add_rms ||
        (ars_on && rms_split_on && cols >= 256 &&
         (cols + 31) / 32 <= rms_c_max)) {
        k_add(a, b, s_, cols);
        k_rms(s_, g, y, 1, cols);
        return;
    }
    float eps = cfg->rms_eps;
    void *p[7] = { &a, &b, &s_, &g, &y, &cols, &eps };
    prof_cat = P_RMS;
    launch1d(f_add_rms, 256, 256, p);
}

/* the residual add + norm can ride in the GEMV launch that consumes it */
static int an_ok(CUdeviceptr a, CUdeviceptr b, CUdeviceptr s_, CUdeviceptr g,
                 int K, int kmax)
{
    return !prof_on && K <= kmax && (K & 255) == 0 &&
           ((a | b | s_ | g) & 15) == 0;
}

/* q/k/v launch of layer l that takes the add + norm, NULL when it has none.
 * qk_norm models run the fused GEMV without rope (cs = NULL) and keep their
 * separate per-head norm + rope_qk launches afterwards. */
static CUfunction qkv_an_func(int l, int *warps)
{
    if (ad->fused_qkv || ad->qkv_bias ||
        w_q[l].ti->type != GGML_TYPE_Q4_K ||
        w_k[l].ti->type != GGML_TYPE_Q4_K)
        return NULL;
    /* portable Adreno form: standard weight layout, 256-thread workgroups
     * of 64 Q4 rows split statically by blockIdx.  The 8-SSBO blob cap keeps
     * v in a companion q6k_gemv_an launch (norm rebuilt from the stored
     * residual sum).  rope runs in the kernel only when it needs no extra
     * inputs: the rope_freqs scaling pointer would be a 9th SSBO and qk_norm
     * must run before rope, so those models take the rope-less q4k_qk_an
     * and keep the regular rope_qk launch afterwards. */
    if (qc_an_on && !q4_packed && !q6_packed && !q6_pad &&
        f_q6k_an_qc_an && f_q4k_gemv3 &&
        w_v[l].ti->type == GGML_TYPE_Q6_K &&
        cfg->n_embd <= 2048 && cfg->head_dim <= 64 &&
        (64 % cfg->head_dim) == 0) {
        int gq = (cfg->n_head * cfg->head_dim + 63) / 64;
        int gk = (cfg->n_head_kv * cfg->head_dim + 63) / 64;
        if (!ad->qk_norm && !E.has_rope_freqs && f_qk_rope_qc_an) {
            *warps = (gq + gk) * 8;
            return f_qk_rope_qc_an;
        }
        if (f_qk_qc_an) {
            *warps = (gq + gk) * 8;
            return f_qk_qc_an;
        }
    }
    if (!q4_packed)
        return NULL;
    if (!ad->qk_norm && !d_rope_cs)
        return NULL;
    int big = cfg->n_embd > 2048;
    CUfunction fq4 = big ? f_qkv_an_2560 : f_qkv_an;
    CUfunction fq46 = big ? f_qkv46_an_2560 : f_qkv46_an;
    int gq = (cfg->n_head * cfg->head_dim + 15) / 16;
    int gk = (cfg->n_head_kv * cfg->head_dim + 15) / 16;
    if (w_v[l].ti->type == GGML_TYPE_Q4_K) {
        *warps = gq + 2 * gk > 192 ? 192 : gq + 2 * gk;
        return fq4;
    }
    if (w_v[l].ti->type != GGML_TYPE_Q6_K || !q6_packed)
        return NULL;
    /* the mixed kernel splits blocks statically between Q/K and V: it needs
     * all warps resident (grid-stride covers the Q/K part within its blocks) */
    *warps = ((gq + gk + 7) & ~7) + gk;
    return fq46;
}

/* h = silu(g) * u */
static void k_silu_mul(CUdeviceptr g, CUdeviceptr u, CUdeviceptr h, int n)
{
    if (!f_silu_mul) {
        k_silu(g, n);
        k_mul(g, u, h, n);
        return;
    }
    void *p[4] = { &g, &u, &h, &n };
    prof_cat = P_ELT;
    launch1d(f_silu_mul, n, 128, p);
}

/* rope of the query rows and the key rows of one position */
static int k_rms_rope_qk(CUdeviceptr xq, CUdeviceptr gq, int rq, int hq,
                         CUdeviceptr xk, CUdeviceptr gk, int rk, int hk,
                         int cols, int pos0, float base, CUdeviceptr ff,
                         int neox)
{
    if (!f_rms_rope_qk)
        return 0;
    float eps = cfg->rms_eps;
    void *p[14] = { &xq, &gq, &rq, &hq, &xk, &gk, &rk, &hk,
                    &cols, &pos0, &base, &ff, &neox, &eps };
    prof_cat = P_ROPE;
    int blk = (cols / 2) >= 256 ? 256 : ((cols / 2) >= 128 ? 128 : 64);
    launch1d(f_rms_rope_qk, (rq + rk) * blk, blk, p);
    return 1;
}

static void k_rope_qk(CUdeviceptr q, CUdeviceptr k, int pos0)
{
    int hq = cfg->n_head, hk = cfg->n_head_kv;
    if (!f_rope_qk) {
        k_rope(q, hq, hq, pos0);
        k_rope(k, hk, hk, pos0);
        return;
    }
    int cols = cfg->head_dim, neox = ad->rope != ROPE_PAIR;
    float base = cfg->rope_theta;
    CUdeviceptr ff = E.has_rope_freqs ? w_rope_freqs.ptr : 0;
    void *p[11] = { &q, &hq, &hq, &k, &hk, &hk, &cols, &pos0, &base, &ff,
                    &neox };
    prof_cat = P_ROPE;
    launch1d(f_rope_qk, (hq + hk) * (cols / 2), 64, p);
}

/* embedding row lookup: y[K] = emb[tok, :] */
static void emb_row(int tok, CUdeviceptr y)
{
    int K = cfg->n_embd;
    uint32_t type = device_weight_type(w_emb.ti);
    int hi = w_host_find(w_emb.ti);
    if (w_emb_disk) {
        uint32_t ts = ggml_type_size(w_emb.ti->type);
        uint32_t bs = ggml_block_size(w_emb.ti->type);
        size_t rb = (size_t)(K / bs) * ts;
        uint8_t *raw = malloc(rb);
        float *f = malloc((size_t)K * 4);
        if (!raw || !f ||
            gguf_tensor_read(gguf, w_emb.ti, (uint64_t)tok * rb, raw, rb) ||
            ggml_dequantize(w_emb.ti->type, raw, f, (uint64_t)K)) {
            printf("llm: embd disk row %d failed\n", tok);
            exit(1);
        }
        prof_cat = P_EMB;
        CHECK(kuMemcpyHtoD(y, f, (size_t)K * 4));
        free(raw);
        free(f);
    } else if (hi >= 0) {
        uint32_t ts = ggml_type_size(w_emb.ti->type);
        uint32_t bs = ggml_block_size(w_emb.ti->type);
        const uint8_t *src = w_host_buf[hi] +
                             (size_t)tok * (K / bs) * ts;
        float *f = malloc((size_t)K * 4);
        if (!f || ggml_dequantize(w_emb.ti->type, src, f, (uint64_t)K)) {
            printf("llm: emb row dequant failed\n");
            exit(1);
        }
        prof_cat = P_EMB;
        CHECK(kuMemcpyHtoD(y, f, (size_t)K * 4));
        free(f);
    } else if (type == GGML_TYPE_F32) {
        CHECK(kuMemcpyDtoD(y, w_emb.ptr + (CUdeviceptr)tok * K * 4,
                           (size_t)K * 4));
    } else if (type == GGML_TYPE_Q4_0 && f_q4_0_row) {
        void *p[4] = { &w_emb.ptr, &y, &tok, &K };
        prof_cat = P_EMB;
        launch1d(f_q4_0_row, K / 32, 32, p);
    } else if (type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q5_K) {
        void *p[4] = { &w_emb.ptr, &y, &tok, &K };
        prof_cat = P_EMB;
        if (type == GGML_TYPE_Q8_0)
            launch1d(f_q8_0_row, K, 64, p);
        else
            launch1d(f_q5k_row, K / 256, 64, p);
    } else if (d_emb_src && !q4_packed && !q6_packed) {
        int rb = (K / 256) * (w_emb.ti->type == GGML_TYPE_Q4_K ? 144 :
                              q6_pad ? 212 : 210);
        CHECK(kuMemcpyDtoD(d_emb_src, w_emb.ptr + (size_t)tok * rb,
                           (size_t)rb));
        int row = 0;
        void *p[4] = { &d_emb_src, &y, &row, &K };
        prof_cat = P_EMB;
        /* q4k_row decodes with 64 lanes per block; q6k_row is still serial */
        if (w_emb.ti->type == GGML_TYPE_Q4_K)
            launch1d(f_q4k_row, (K / 256) * 64, 64, p);
        else
            launch1d(q6_pad ? f_q6k_roww : f_q6k_row, K / 256, 64, p);
    } else {
        void *p[4] = { &w_emb.ptr, &y, &tok, &K };
        prof_cat = P_EMB;
        if (w_emb.ti->type == GGML_TYPE_Q4_K)
            launch1d(q4_packed ? f_q4k_rowr : f_q4k_row, K / 256, 64, p);
        else if (q6_packed)
            launch1d(f_q6k_rowr, K, 64, p);
        else
            launch1d(q6_pad ? f_q6k_roww : f_q6k_row, K / 256, 64, p);
    }
}

static size_t kv_layer_stride(void)
{
    return (size_t)ctx_max * cfg->n_head_kv * cfg->head_dim;
}

static void post_final_softcap(float *logits)
{
    if (getenv("LLM_LOGITS_DBG")) {
        int n = cfg->n_vocab, am = 0;
        double sum = 0;
        for (int i = 0; i < n; i++) {
            sum += logits[i];
            if (logits[i] > logits[am])
                am = i;
        }
        printf("llm: logits argmax=%d max=%.6f sum=%.6f l0=%.6f l1=%.6f l2=%.6f\n",
               am, logits[am], sum, logits[0], logits[1], logits[2]);
    }
    if (E.final_softcap <= 0)
        return;
    float cap = E.final_softcap;
    for (int i = 0; i < cfg->n_vocab; i++)
        logits[i] = cap * tanhf(logits[i] / cap);
}

/* ---------------- incremental decode ---------------- */

/* logits == NULL: only the KV cache is wanted (a prompt token that is not the
 * last one), the output projection and the read-back are skipped */
static void step4(int tok, int pos, float *logits);
static void step35(int tok, int pos, float *logits);
static void step4e(int tok, int pos, float *logits);

static void dbg_nan(const char *tag, CUdeviceptr p, int n) {
    if (!getenv("LLM_DBG")) return;
    float *h = malloc((size_t)n * 4);
    if (!h) return;
    kuMemcpyDtoH(h, p, (size_t)n * 4);
    int nnan = 0, ninf = 0; double mx = 0;
    for (int i = 0; i < n; i++) {
        if (isnan(h[i])) nnan++;
        else if (isinf(h[i])) ninf++;
        else if (fabs(h[i]) > mx) mx = fabs(h[i]);
    }
    printf("DBG chk %-10s n=%d nan=%d inf=%d absmax=%.4g [0]=%.4g\n",
           tag, n, nnan, ninf, mx, h[0]);
    free(h);
}

static void step(int tok, int pos, float *logits)
{
    if (is_g4()) {
        step4(tok, pos, logits);
        return;
    }
    if (is_q35()) {
        step35(tok, pos, logits);
        return;
    }
    if (is_q4e()) {
        step4e(tok, pos, logits);
        return;
    }
    int E_ = cfg->n_embd, FF = cfg->n_ff;
    int QD = cfg->n_head * cfg->head_dim, KD = cfg->n_head_kv * cfg->head_dim;
    emb_row(tok, dx);
    dbg_nan("emb", dx, E_);
    if (ad->embd_scale)
        k_mul(dx, d_escale, dx, E_);
    CUdeviceptr xs = dx;
    int rope_done = 0, an_warps = 0;
    float eps = cfg->rms_eps;
    /* add + norm left to the next layer's q/k/v launch */
    CUfunction an_f = NULL;
    CUdeviceptr an_a = 0, an_b = 0, an_s = 0, an_g = 0;
    /* each residual add is fused with the norm that consumes its sum: the
     * FFN norm inside the layer, the next layer's (or the output) norm at
     * its end.  Only the first attention norm stands alone. */
    k_rms(xs, w_attn_norm[0].ptr, dxn, 1, E_);
    dbg_nan("gamma0", w_attn_norm[0].ptr, E_);
    dbg_nan("rms0", dxn, E_);
    for (int l = 0; l < cfg->n_layers; l++) {
        CUdeviceptr dk = dK + ((size_t)l * kv_layer_stride() +
                               (size_t)pos * KD) * 4;
        CUdeviceptr dv = dV + ((size_t)l * kv_layer_stride() +
                               (size_t)pos * KD) * 4;
        if (ad->fused_qkv) {
            w_gemv(&w_qkv[l], dxn, dqkv, QD + 2 * KD, E_);
            if (ad->qkv_bias) {
                k_add(dqkv, w_qb[l].ptr, dqkv, QD);
                k_add(dqkv + (size_t)QD * 4, w_kb[l].ptr,
                      dqkv + (size_t)QD * 4, KD);
                k_add(dqkv + (size_t)(QD + KD) * 4, w_vb[l].ptr,
                      dqkv + (size_t)(QD + KD) * 4, KD);
            }
            CHECK(kuMemcpyDtoD(dk, dqkv + (size_t)QD * 4, (size_t)KD * 4));
            CHECK(kuMemcpyDtoD(dv, dqkv + (size_t)(QD + KD) * 4,
                               (size_t)KD * 4));
            CHECK(kuMemcpyDtoD(dq, dqkv, (size_t)QD * 4));
        } else if (an_f) {
            CUdeviceptr W[3] = { w_q[l].ptr, w_k[l].ptr, w_v[l].ptr };
            CUdeviceptr Y[3] = { dq, dk, dv };
            int NN[3] = { QD, KD, KD }, hd = cfg->head_dim;
            prof_cat = P_Q4K;
            if (an_f == f_qk_rope_qc_an) {
                /* portable Adreno form: rope is computed in the kernel
                 * (rope_qk FP order), one 256-thread workgroup per 64 Q4
                 * rows, an_warps*32 = workgroups*256.  v follows as a
                 * q6k_gemv_an launch rebuilding the same normalized x from
                 * the residual sum an_s the qk launch stores. */
                int neox = ad->rope != ROPE_PAIR;
                float theta = cfg->rope_theta;
                void *p[16] = { &W[0], &Y[0], &NN[0], &W[1], &Y[1], &NN[1],
                                &an_a, &an_b, &an_s, &an_g, &E_, &eps,
                                &pos, &theta, &neox, &hd };
                launch1d(an_f, an_warps * 32, 256, p);
                CUdeviceptr wv = w_v[l].ptr;
                void *pv[7] = { &wv, &Y[2], &NN[2], &an_s, &an_g, &E_,
                                &eps };
                launch1d(f_q6k_an_qc_an, ((NN[2] + 15) / 16) * 256, 256, pv);
                rope_done = 1;
            } else if (an_f == f_qk_qc_an) {
                /* rope-less form (rope_freqs / qk_norm models): same fused
                 * add+norm+q/k and v companion, the regular rope_qk (with
                 * the freqs table or after the per-head norm) runs below */
                void *p[12] = { &W[0], &Y[0], &NN[0], &W[1], &Y[1], &NN[1],
                                &an_a, &an_b, &an_s, &an_g, &E_, &eps };
                launch1d(an_f, an_warps * 32, 256, p);
                CUdeviceptr wv = w_v[l].ptr;
                void *pv[7] = { &wv, &Y[2], &NN[2], &an_s, &an_g, &E_,
                                &eps };
                launch1d(f_q6k_an_qc_an, ((NN[2] + 15) / 16) * 256, 256, pv);
                rope_done = 0;
            } else {
                /* qk_norm: rope must follow the per-head norm, so the fused
                 * launch skips it (cs = NULL) and rope_qk runs afterwards */
                CUdeviceptr cs = ad->qk_norm ? 0 :
                                 d_rope_cs + (size_t)pos * hd * 4;
                void *p[17] = { &W[0], &Y[0], &NN[0], &W[1], &Y[1], &NN[1],
                                &W[2], &Y[2], &NN[2], &an_a, &an_b, &an_s,
                                &an_g, &E_, &eps, &cs, &hd };
                launch1d(an_f, an_warps * 32, 256, p);
                rope_done = !ad->qk_norm;
            }
            an_f = NULL;
        } else {
            /* k/v are produced straight into their KV-cache slot */
            const weight *wq[3] = { &w_q[l], &w_k[l], &w_v[l] };
            CUdeviceptr yq[3] = { dq, dk, dv };
            int nq[3] = { QD, KD, KD };
            rope_done = w_gemv_n(wq, yq, nq, 3, dxn, E_, pos);
            if (ad->qkv_bias) {
                k_add(dq, w_qb[l].ptr, dq, QD);
                k_add(dk, w_kb[l].ptr, dk, KD);
                k_add(dv, w_vb[l].ptr, dv, KD);
            }
        }
        if (ad->qk_norm && !rope_done && w_q_norm[l].ptr && w_k_norm[l].ptr &&
            k_rms_rope_qk(dq, w_q_norm[l].ptr, cfg->n_head, cfg->n_head,
                          dk, w_k_norm[l].ptr, cfg->n_head_kv,
                          cfg->n_head_kv, cfg->head_dim, pos,
                          cfg->rope_theta,
                          E.has_rope_freqs ? w_rope_freqs.ptr : 0,
                          ad->rope != ROPE_PAIR)) {
            rope_done = 1;
        } else {
            if (ad->qk_norm) {
                k_rms(dq, w_q_norm[l].ptr, dq, cfg->n_head, cfg->head_dim);
                k_rms(dk, w_k_norm[l].ptr, dk, cfg->n_head_kv, cfg->head_dim);
            }
            if (!rope_done)
                k_rope_qk(dq, dk, pos);
        }
        if (l == 0) { dbg_nan("qkv", dq, QD); dbg_nan("rope", dq, QD); }
        k_gqa(dq, dK + (size_t)l * kv_layer_stride() * 4,
              dV + (size_t)l * kv_layer_stride() * 4, dao, pos + 1);
        if (l == 0) dbg_nan("gqa", dao, QD);
        w_gemv(&w_o[l], dao, dao2, E_, QD);
        if (l == 0) dbg_nan("o_proj", dao2, E_);
        if (ad->post_norms)
            k_rms(dao2, w_attn_post_norm[l].ptr, dao2, 1, E_);
        int ffg = (FF + 15) / 16;
        CUfunction ffn_an = E_ <= 2048 ? f_ffn_an : f_ffn_an_2560;
        if (qc_an_on && !ad->fused_gate_up && f_ffn46_qc_an &&
            !q4_packed && !q6_packed && !q6_pad && f_q4k_r8s1 && E_ <= 2048 &&
            FF >= 4096 && ffg >= 8 && w_gate[l].ptr && w_up[l].ptr &&
            w_gate[l].ti->type == GGML_TYPE_Q4_K &&
            w_up[l].ti->type == GGML_TYPE_Q6_K &&
            an_ok(xs, dao2, dx2, w_ffn_norm[l].ptr, E_, 2048)) {
            /* portable Adreno form: add + norm, Q4_K gate (r8s1 FP order)
             * + Q6_K up and silu*mul in one launch; the gate condition
             * mirrors w_gemv's r8s1 pick so the fallback would run the
             * same per-lane arithmetic */
            CUdeviceptr wg = w_gate[l].ptr, wu = w_up[l].ptr;
            CUdeviceptr gn = w_ffn_norm[l].ptr;
            void *p[10] = { &wg, &wu, &dhid, &FF, &xs, &dao2, &dx2, &gn,
                            &E_, &eps };
            prof_cat = P_Q4K;
            launch1d(f_ffn46_qc_an, ((FF + 63) / 64) * 256, 256, p);
        } else if (!ad->fused_gate_up && ffn_an && q4_packed && ffg >= 8 &&
            w_gate[l].ptr && w_up[l].ptr &&
            w_gate[l].ti->type == GGML_TYPE_Q4_K &&
            w_up[l].ti->type == GGML_TYPE_Q4_K &&
            an_ok(xs, dao2, dx2, w_ffn_norm[l].ptr, E_,
                  E_ <= 2048 ? 2048 : 2560)) {
            /* add + norm, gate/up and silu*mul in one launch */
            CUdeviceptr wg = w_gate[l].ptr, wu = w_up[l].ptr;
            CUdeviceptr gn = w_ffn_norm[l].ptr;
            int warps = ffg > 192 ? 192 : ffg;
            int fblk = warps == 128 ? 512 : 256;
            if (ffg >= 576 && ffg <= 1024) { warps = 160; fblk = 320; }
            void *p[10] = { &wg, &wu, &dhid, &FF, &xs, &dao2, &dx2, &gn,
                            &E_, &eps };
            prof_cat = P_Q4K;
            launch1d(ffn_an, warps * 32, fblk, p);
        } else {
            k_add_rms(xs, dao2, dx2, w_ffn_norm[l].ptr, dxn2, E_);
            if (l == 0) dbg_nan("ffn_norm", dxn2, E_);
            if (ad->fused_gate_up) {
                w_gemv(&w_gate_up[l], dxn2, dgu, 2 * FF, E_);
                k_silu_mul(dgu, dgu + (size_t)FF * 4, dhid, FF);
            } else {
                const weight *wg[2] = { &w_gate[l], &w_up[l] };
                CUdeviceptr yg[2] = { dgate, d_up };
                int ng[2] = { FF, FF };
                w_gemv_n(wg, yg, ng, 2, dxn2, E_, -1);
                if (l == 0) dbg_nan("gate", dgate, FF);
                k_silu_mul(dgate, d_up, dhid, FF);
            }
            if (l == 0) dbg_nan("silu_mul", dhid, FF);
        }
        w_gemv(&w_down[l], dhid, dff, E_, FF);
        if (l == 0) dbg_nan("down", dff, E_);
        if (ad->post_norms)
            k_rms(dff, w_ffn_post_norm[l].ptr, dff, 1, E_);
        CUdeviceptr xo = (l & 1) ? dxb : dxa;
        const weight *nn = l + 1 < cfg->n_layers ? &w_attn_norm[l + 1]
                                                 : &w_out_norm;
        if (l + 1 < cfg->n_layers && w_q[l + 1].ptr && w_k[l + 1].ptr &&
            w_v[l + 1].ptr &&
            an_ok(dx2, dff, xo, nn->ptr, E_, E_ <= 2048 ? 2048 : 2560) &&
            (an_f = qkv_an_func(l + 1, &an_warps)) != NULL) {
            an_a = dx2;
            an_b = dff;
            an_s = xo;
            an_g = nn->ptr;
        } else {
            k_add_rms(dx2, dff, xo, nn->ptr, dxn, E_);
        }
        xs = xo;
    }
    if (!logits)
        return;
    const weight *head = w_output.ti ? &w_output : &w_emb;
    if (getenv("LLM_DBG")) {
        static int hid_step = 0;
        int E = cfg->n_embd;
        float *h = malloc((size_t)E * 4);
        if (h) {
            kuCtxSynchronize();
            usleep(2000);
            kuMemcpyDtoH(h, dxn, (size_t)E * 4);
            double nrm = 0; int nnan = 0, ninf = 0;
            for (int i = 0; i < E; i++) {
                if (isnan(h[i])) nnan++;
                else if (isinf(h[i])) ninf++;
                else nrm += (double)h[i] * h[i];
            }
            printf("DBG hid step=%d E=%d dxn[0..3]=%.4g %.4g %.4g %.4g norm=%.5g nan=%d inf=%d\n",
                   hid_step++, E, h[0], h[1], h[2], h[3], sqrt(nrm), nnan, ninf);
            free(h);
        }
    }
    w_gemv(head, dxn, dlogits, cfg->n_vocab, E_);
    if (getenv("LLM_DBG")) {
        static int dbg_step = 0;
        int nv = cfg->n_vocab;
        float *lg = malloc((size_t)nv * 4);
        if (lg) {
            int topi[5];
            kuMemcpyDtoH(lg, dlogits, (size_t)nv * 4);
            float mx = -1e30f, mn = 1e30f; int mi = 0;
            double sum = 0;
            for (int i = 0; i < nv; i++) {
                if (lg[i] > mx) { mx = lg[i]; mi = i; }
                if (lg[i] < mn) mn = lg[i];
                sum += lg[i];
            }
            printf("DBG step=%d top0=%d max=%g min=%g mean=%g\n",
                   dbg_step, mi, mx, mn, sum / nv);
            if (dbg_step == 0) {
                for (int k = 0; k < 5; k++) {
                    int bi = -1; float bv = -1e30f;
                    for (int i = 0; i < nv; i++) {
                        int used = 0;
                        for (int j = 0; j < k; j++) if (topi[j] == i) used = 1;
                        if (!used && lg[i] > bv) { bv = lg[i]; bi = i; }
                    }
                    topi[k] = bi;
                    printf("DBG top%d tok=%d logit=%g\n", k, bi, bv);
                }
            }
            dbg_step++;
            free(lg);
        }
    }
    if (gpu_greedy) {
        /* the optional final softcap is cap*tanh(logit/cap): monotone, so the
         * device argmax over the raw logits picks the same token */
        int nv = cfg->n_vocab;
        launch_argmax(dlogits, nv, d_greedy);
        greedy_tok = argmax_read_row(d_greedy);
        return;
    }
    /* the read-back collects the queued launches itself: one round trip */
    double t0 = prof_on ? now_ms() : 0;
    CHECK(kuMemcpyDtoH(logits, dlogits, (size_t)cfg->n_vocab * 4));
    if (prof_on) {
        prof_ms[P_D2H] += now_ms() - t0;
        prof_cnt[P_D2H]++;
    }
    post_final_softcap(logits);
}

/* ---------------- batch recompute (verification) ---------------- */

/* T x columns against one weight read: x holds T*K floats, y T*N.  Falls back
 * to T single-column launches when the cubin lacks the T-column kernel or the
 * weight is F32. */
static void w_gemvN(const weight *w, CUdeviceptr x, CUdeviceptr y, int N, int K,
                    int T)
{
    if (T == 1) {
        w_gemv(w, x, y, N, K);
        return;
    }
    if (!w->ptr) {
        for (int t = 0; t < T; t++)
            w_gemv(w, x + (size_t)t * K * 4, y + (size_t)t * N * 4, N, K);
        return;
    }
    CUfunction f = NULL;
    int is4 = w->ti->type == GGML_TYPE_Q4_K;
    int is5 = w->ti->type == GGML_TYPE_Q5_K;
    int is6 = w->ti->type == GGML_TYPE_Q6_K;
    int is8 = w->ti->type == GGML_TYPE_Q8_0;
    int is40 = w->ti->type == GGML_TYPE_Q4_0;
    int is41 = w->ti->type == GGML_TYPE_Q4_1;
    /* multi-x kernels share one weight read across T x-columns; LLM_MX=0
     * forces the per-column fallback */
    static int mx = -1;
    if (mx < 0) {
        const char *e = getenv("LLM_MX");
        mx = e ? atoi(e) : 1;
    }
    if (mx && T >= 2) {
        CUfunction fg = NULL;
        if (is40)      fg = f_q4_0_gemm;
        else if (is41) fg = f_q4_1_gemm;
        else if (is4)  fg = f_q4k_gemm;
        else if (is5)  fg = f_q5k_gemm;
        else if (is6)  fg = q6_pad ? NULL : f_q6k_gemm;
        else if (is8)  fg = f_q8_0_gemm;
        if (fg) {
            CUdeviceptr wp = w->ptr;
            prof_cat = w == &w_emb || w == &w_output ? P_HEAD :
                       (is4 || is40 || is41) ? P_Q4K : P_Q6K;
            if (prof_on)
                prof_bytes[prof_cat] += (double)gguf_tensor_nbytes(w->ti);
            int warps = (N + 15) / 16;
            int wcap = T > 1 ? gemv_mx_warp_cap : gemv_warp_cap;
            if (warps > wcap)
                warps = wcap;
            void *p[6] = { &wp, &x, &y, &T, &N, &K };
            launch1d(fg, warps * 32, 256, p);
            return;
        }
    }
    if (mx) {
        if (T == 2) {
            if (is4)
                f = q4_packed && f_q4k_gemv2r ? f_q4k_gemv2r : f_q4k_gemv2;
            else if (is6)
                f = q6_pad ? NULL :
                    q6_packed && f_q6k_gemv2r ? f_q6k_gemv2r : f_q6k_gemv2;
            else if (is40)
                f = f_q4_0_gemv2;
            else if (is41)
                f = f_q4_1_gemv2;
        } else if (T == 3) {
            if (is4)
                f = q4_packed && f_q4k_gemvc3r ? f_q4k_gemvc3r :
                    (N >= 8192 && K <= 2560 && f_q4k_gemvc3s1 ?
                     f_q4k_gemvc3s1 : f_q4k_gemvc3);
            else if (is6)
                f = q6_pad ? NULL :
                    q6_packed && f_q6k_gemvc3r ? f_q6k_gemvc3r : f_q6k_gemvc3;
            else if (is40)
                f = f_q4_0_gemvc3;
            else if (is41)
                f = f_q4_1_gemvc3;
        } else if (T == 6 || T == 7 || T == 8) {
            if (is4) {
                f = T == 6 ? f_q4k_gemvc6r :
                    T == 7 ? f_q4k_gemvc7r : f_q4k_gemvc8r;
                /* LLM_Q4K_I16=1: int16-activation 2-tok/IMMA prefill kernel
                 * (halved BT/registers, 24 warps/SM on sm_87).  Quantizes x
                 * to ~2^-15 of the super-block max, so it is opt-in only:
                 * outside the 1e-5 batch==incr parity contract. */
                static int i16 = -1;
                if (i16 < 0) {
                    const char *e = getenv("LLM_Q4K_I16");
                    i16 = e && atoi(e) > 0;   /* opt-in only: >0 enables */
                }
                if (T == 8 && i16 && f_q4k_gemvc8r2)
                    f = f_q4k_gemvc8r2;
            } else if (is6)
                f = q6_pad ? NULL :
                    T == 6 ? f_q6k_gemvc6r :
                    T == 7 ? f_q6k_gemvc7r : f_q6k_gemvc8r;
        }
    }
    if (!f) {
        for (int t = 0; t < T; t++)
            w_gemv(w, x + (size_t)t * K * 4, y + (size_t)t * N * 4, N, K);
        return;
    }
    CUdeviceptr wp = w->ptr;
    prof_cat = w == &w_emb || w == &w_output ? P_HEAD :
               w->ti->type == GGML_TYPE_Q4_K ? P_Q4K : P_Q6K;
    if (prof_on)
        prof_bytes[prof_cat] += (double)gguf_tensor_nbytes(w->ti);
    int warps = (N + 15) / 16;
    int wcap = T > 1 ? gemv_mx_warp_cap : gemv_warp_cap;
    if (warps > wcap)
        warps = wcap;
    void *p[5] = { &wp, &x, &y, &N, &K };
    /* Q6_K multi-x kernels approach or exceed the 64K register file with 512
     * threads; keep them at 256.  Q4_K may use the larger block. */
    int block = (warps == 128 && T <= 3 &&
                 w->ti->type != GGML_TYPE_Q6_K) ? 512 : 256;
    launch1d(f, warps * 32, block, p);
}
static void w_gemv2(const weight *w, CUdeviceptr x, CUdeviceptr y, int N, int K)
{
    w_gemvN(w, x, y, N, K, 2);
}

/* q/k/v of two tokens: consecutive Q4_K weights share one launch (the
 * signature of the single column gemv3; x holds 2*K floats and each y 2*N).
 * Only these small launches gain from sharing: gate/up and Q6_K weights are
 * faster one two-column launch each. */
static void w_gemv2_qkv(const weight *const *w, const CUdeviceptr *y,
                        const int *N, CUdeviceptr x, int K)
{
    int i = 0;
    while (i < 3) {
        int j = i + 1;
        CUfunction f3x2 = NULL;
        if (f_q4k_gemv3x2 && w[i]->ti->type == GGML_TYPE_Q4_K)
            f3x2 = f_q4k_gemv3x2;
        else if (f_q4_0_gemv3x2 && w[i]->ti->type == GGML_TYPE_Q4_0)
            f3x2 = f_q4_0_gemv3x2;
        if (f3x2)
            while (j < 3 && w[j]->ti->type == w[i]->ti->type)
                j++;
        if (j - i < 2) {
            w_gemv2(w[i], x, y[i], N[i], K);
            i++;
            continue;
        }
        CUdeviceptr W[3] = { 0, 0, 0 }, Y[3] = { 0, 0, 0 };
        int NN[3] = { 0, 0, 0 }, warps = 0;
        prof_cat = P_Q4K;
        for (int m = i; m < j; m++) {
            W[m - i] = w[m]->ptr;
            Y[m - i] = y[m];
            NN[m - i] = N[m];
            warps += (N[m] + 15) / 16;
            if (prof_on)
                prof_bytes[prof_cat] += (double)gguf_tensor_nbytes(w[m]->ti);
        }
        void *p[11] = { &W[0], &Y[0], &NN[0], &W[1], &Y[1], &NN[1],
                        &W[2], &Y[2], &NN[2], &x, &K };
        launch1d(f3x2, warps * 32, 256, p);
        i = j;
    }
}

/* rope of the query and key rows of T consecutive positions from pos0 */
static void k_rope_qk_rows(CUdeviceptr q, CUdeviceptr k, int T, int pos0)
{
    int hq = cfg->n_head, hk = cfg->n_head_kv;
    int rq = T * hq, rk = T * hk;
    if (!f_rope_qk) {
        k_rope(q, rq, hq, pos0);
        k_rope(k, rk, hk, pos0);
        return;
    }
    int cols = cfg->head_dim, neox = ad->rope != ROPE_PAIR;
    float base = cfg->rope_theta;
    CUdeviceptr ff = E.has_rope_freqs ? w_rope_freqs.ptr : 0;
    void *p[11] = { &q, &rq, &hq, &k, &rk, &hk, &cols, &pos0, &base, &ff,
                    &neox };
    prof_cat = P_ROPE;
    launch1d(f_rope_qk, (rq + rk) * (cols / 2), 64, p);
}

/* attention of T consecutive query rows: row t sees the KV rows up to
 * pos0 + t, all of them already in the cache */
static void k_gqa_rows(CUdeviceptr q, CUdeviceptr Kc, CUdeviceptr Vc,
                       CUdeviceptr out, int T, int pos0)
{
    int heads = cfg->n_head, kv = cfg->n_head_kv, hd = cfg->head_dim;
    /* Multi-row causal attention is opt-in. Existing decode kernels may
     * only handle one row. The prefill ABI uses plen = pos0 + 1 and
     * grid.x / heads consecutive rows, each seeing one more KV entry. */
    CUfunction rows = T > 1 ? f_gqa_prefill_rows : f_gqa_rows;
    if (!rows || E.attn_softcap > 0 || pos0 + T > 2048) {
        size_t QD = (size_t)heads * hd;
        for (int t = 0; t < T; t++)
            k_gqa(q + t * QD * 4, Kc, Vc, out + t * QD * 4, pos0 + t + 1);
        return;
    }
    int plen = pos0 + 1;
    float scale = att_scale;
    void *p[10] = { &q, &Kc, &Vc, &out, &heads, &kv, &hd, &plen,
                    &ctx_max, &scale };
    prof_cat = P_GQA;
    /* one 64-lane workgroup per (row, head) */
    launch1d(rows, T * heads * 64, 64, p);
}

/* s = a + b;  y = rmsnorm(s) * g   for T rows sharing the gain row.
 * s must not alias a or b: the fused kernel reads them again for y. */
static void k_add_rms_rows(CUdeviceptr a, CUdeviceptr b, CUdeviceptr s_,
                           CUdeviceptr g, CUdeviceptr y, int T, int cols)
{
    if (!f_add_rms_rows) {
        k_add(a, b, s_, T * cols);
        k_rms(s_, g, y, T, cols);
        return;
    }
    float eps = cfg->rms_eps;
    void *p[7] = { &a, &b, &s_, &g, &y, &cols, &eps };
    prof_cat = P_RMS;
    launch1d(f_add_rms_rows, T * 256, 256, p);
}

/* T embedding rows: copy all quantized rows into contiguous scratch first
 * (the D2D syncs then only wait on real prior work), decode in one launch */
static void emb_rows4(const int *toks, int T, CUdeviceptr y)
{
    int K = cfg->n_embd;
    int rb = (K / 256) * (w_emb.ti->type == GGML_TYPE_Q4_K ? 144 :
                          q6_pad ? 212 : 210);
    for (int t = 0; t < T; t++)
        CHECK(kuMemcpyDtoD(d_emb_src + (size_t)t * rb,
                           w_emb.ptr + (size_t)toks[t] * rb, (size_t)rb));
    int row = 0, nk = T * K;
    void *p[4] = { &d_emb_src, &y, &row, &nk };
    prof_cat = P_EMB;
    if (w_emb.ti->type == GGML_TYPE_Q4_K)
        launch1d(f_q4k_row, (T * K / 256) * 64, 64, p);
    else
        launch1d(q6_pad ? f_q6k_roww : f_q6k_row, T * K / 256, 64, p);
    k_mul(y, d_escale, y, T * K);
}

static void g4_ple_prepare(const int *toks, CUdeviceptr x, int T)
{
    int L = cfg->n_layers, P = g4_ple, LP = L * P, E_ = cfg->n_embd;
    size_t rb = row_bytes(&w_ple_emb, LP);
    for (int t = 0; t < T; t++) {
        uint8_t *src = g4_ple_raw + (size_t)t * rb;
        if (gguf_tensor_read(gguf, w_ple_emb.ti, (uint64_t)toks[t] * rb, src, rb)) {
            printf("llm: gemma4 PLE row %d read failed\n", toks[t]);
            exit(1);
        }
#ifdef LLM_HOST
        CUdeviceptr dst = g4ple + (size_t)t * LP * 4;
        if (ggml_dequantize(GGML_TYPE_Q5_K, src, (float *)(uintptr_t)dst, LP) != 0)
            exit(1);
        k_mul(dst, d_ple_scale, dst, LP);
#endif
    }
#ifndef LLM_HOST
    CHECK(kuMemcpyHtoD(d_ple_src, g4_ple_raw, (size_t)T * rb));
    int row = 0, nk = T * LP;
    void *p[4] = { &d_ple_src, &g4ple, &row, &nk };
    prof_cat = P_EMB;
    launch1d(f_q5k_row, (T * LP / 256) * 64, 64, p);
    k_mul(g4ple, d_ple_scale, g4ple, T * LP);
#endif
    w_gemvN(&w_ple_proj, x, g4u, LP, E_, T);
    /* all T*L rows share the gain and eps; g4u/g4ple are [t][l][P] contiguous */
    k_rms_eps(g4u, w_ple_norm.ptr, g4u, T * L, P, cfg->rms_eps * E_);
    k_add(g4u, g4ple, g4u, T * LP);
}

/* g4 decode: fuse two same-type, same-x quantized GEMVs (k+v, gate+up) into
 * one 3-column launch; the third column is null (N2 == 0 keeps its group
 * count at 0, so that branch is never taken).  Falls back to two launches
 * when the types differ, the 3-column kernel is absent, or T > 1. */
static void w_gemv2_fused(const weight *wa, const weight *wb, CUdeviceptr x,
                          CUdeviceptr ya, CUdeviceptr yb, int N, int K, int T)
{
    if (T == 1 && N > 0 && wa->ti->type == wb->ti->type &&
        (wa->ti->type == GGML_TYPE_Q4_K || wa->ti->type == GGML_TYPE_Q6_K)) {
        int q4 = wa->ti->type == GGML_TYPE_Q4_K;
        int packed = q4 ? q4_packed : q6_packed;
        CUfunction f = q4 ? f_q4k_gemv3r : f_q6k_gemv3r;
        if (packed && f) {
            CUdeviceptr wpa = wa->ptr, wpb = wb->ptr, wnull = 0, ynull = 0;
            int n0 = N, n1 = N, n2 = 0;
            void *p[11] = { &wpa, &ya, &n0, &wpb, &yb, &n1,
                            &wnull, &ynull, &n2, &x, &K };
            prof_cat = q4 ? P_Q4K : P_Q6K;
            if (prof_on)
                prof_bytes[prof_cat] += 2.0 * (double)gguf_tensor_nbytes(wa->ti);
            int warps = (2 * N + 15) / 16;
            if (warps > gemv_warp_cap)
                warps = gemv_warp_cap;
            launch1d(f, warps * 32, 256, p);
            return;
        }
    }
    w_gemvN(wa, x, ya, N, K, T);
    w_gemvN(wb, x, yb, N, K, T);
}

/* g4 decode: fuse three same-type, same-x quantized GEMVs (q+k+v) into one
 * 3-column launch.  Falls back to separate launches when the types differ,
 * the 3-column kernel is absent, or T > 1. */
static void w_gemv3_fused(const weight *wa, const weight *wb,
                          const weight *wc, CUdeviceptr x,
                          CUdeviceptr ya, CUdeviceptr yb, CUdeviceptr yc,
                          int na, int nb, int K, int T)
{
    if (T == 1 && na > 0 && nb > 0 &&
        wa->ti->type == wb->ti->type && wa->ti->type == wc->ti->type &&
        (wa->ti->type == GGML_TYPE_Q4_K || wa->ti->type == GGML_TYPE_Q6_K)) {
        int q4 = wa->ti->type == GGML_TYPE_Q4_K;
        int packed = q4 ? q4_packed : q6_packed;
        CUfunction f = q4 ? f_q4k_gemv3r : f_q6k_gemv3r;
        if (packed && f) {
            CUdeviceptr wpa = wa->ptr, wpb = wb->ptr, wpc = wc->ptr;
            int n0 = na, n1 = nb, n2 = nb;
            void *p[11] = { &wpa, &ya, &n0, &wpb, &yb, &n1,
                            &wpc, &yc, &n2, &x, &K };
            prof_cat = q4 ? P_Q4K : P_Q6K;
            if (prof_on)
                prof_bytes[prof_cat] += (double)(gguf_tensor_nbytes(wa->ti) +
                                                 gguf_tensor_nbytes(wb->ti) +
                                                 gguf_tensor_nbytes(wc->ti));
            int warps = (na + 15) / 16 + 2 * ((nb + 15) / 16);
            if (warps > gemv_warp_cap)
                warps = gemv_warp_cap;
            launch1d(f, warps * 32, 256, p);
            return;
        }
    }
    w_gemvN(wa, x, ya, na, K, T);
    w_gemvN(wb, x, yb, nb, K, T);
    w_gemvN(wc, x, yc, nb, K, T);
}

static void g4_forward_device(const int *toks, int T, int pos0, int *out,
                              float *logitsN)
{
    int E_ = cfg->n_embd, FF = cfg->n_ff, L = cfg->n_layers, P = g4_ple;
    int nv = cfg->n_vocab, nh = cfg->n_head, nkv = cfg->n_head_kv;
    if (d_emb_src)
        emb_rows4(toks, T, bx);
    else
        for (int t = 0; t < T; t++) {
            emb_row(toks[t], bx + (size_t)t * E_ * 4);
            CUdeviceptr r = bx + (size_t)t * E_ * 4;
            k_mul(r, d_escale, r, E_);
        }
    g4_ple_prepare(toks, bx, T);
    CUdeviceptr xs = bx;
    k_rms(xs, w_attn_norm[0].ptr, bxn, T, E_);
    for (int l = 0; l < L; l++) {
        int hd = g4_layers[l].hd, QD = nh * hd, KD = nkv * hd;
        CUdeviceptr ff = g4_layers[l].swa ? 0 : w_rope_freqs.ptr;
        int g4_fr = f_rms_rope_qk && T == 1 && w_q_norm[l].ptr;
        if (l < g4_producer) {
            CUdeviceptr bk = dK + (g4_kv_offset(l) + (size_t)pos0 * KD) * 4;
            CUdeviceptr bv = dV + (g4_kv_offset(l) + (size_t)pos0 * KD) * 4;
            w_gemv3_fused(&w_q[l], &w_k[l], &w_v[l], bxn, bq, bk, bv,
                          QD, KD, E_, T);
            if (g4_fr && w_k_norm[l].ptr && f_rms_rope_qkv) {
                float eps = cfg->rms_eps;
                int neox = 1;
                void *p[14] = { &bq, &w_q_norm[l].ptr, &bk, &w_k_norm[l].ptr,
                                &bv, &d_ones4, &nh, &nkv, &hd, &pos0,
                                &g4_layers[l].rope_base, &ff, &neox, &eps };
                int blk = hd / 2 >= 256 ? 256 : hd / 2 >= 128 ? 128 : 64;
                prof_cat = P_ROPE;
                launch1d(f_rms_rope_qkv, (nh + 2 * nkv) * blk, blk, p);
            } else {
                if (!g4_fr || !k_rms_rope_qk(bq, w_q_norm[l].ptr, nh, nh, 0, 0, 0, 0,
                                             hd, pos0, g4_layers[l].rope_base, ff, 1)) {
                    k_rms(bq, w_q_norm[l].ptr, bq, T * nh, hd);
                    k_rope4(bq, T * nh, nh, pos0, hd, g4_layers[l].rope_base, ff);
                }
                if (!g4_fr || !w_k_norm[l].ptr ||
                    !k_rms_rope_qk(bk, w_k_norm[l].ptr, nkv, nkv, 0, 0, 0, 0,
                                             hd, pos0, g4_layers[l].rope_base, ff, 1)) {
                    k_rms(bk, w_k_norm[l].ptr, bk, T * nkv, hd);
                    k_rope4(bk, T * nkv, nkv, pos0, hd, g4_layers[l].rope_base, ff);
                }
                k_rms(bv, d_ones4, bv, T * nkv, hd);
            }
        } else {
            w_gemvN(&w_q[l], bxn, bq, QD, E_, T);
            if (!g4_fr || !k_rms_rope_qk(bq, w_q_norm[l].ptr, nh, nh,
                                         0, 0, 0, 0, hd, pos0,
                                         g4_layers[l].rope_base, ff, 1)) {
                k_rms(bq, w_q_norm[l].ptr, bq, T * nh, hd);
                k_rope4(bq, T * nh, nh, pos0, hd, g4_layers[l].rope_base, ff);
            }
        }
        int src = g4_layers[l].kv_source;
        if (f_gqa4_rows && T > 1 && pos0 + T <= 2048) {
            /* one launch for all T rows; the kernel clips each row's KV
             * range by the sliding window itself */
            CUdeviceptr kc = dK + g4_kv_offset(src) * 4;
            CUdeviceptr vc = dV + g4_kv_offset(src) * 4;
            int win = g4_layers[l].swa ? E.sliding_window : 0;
            float scale = 1.0f;
            void *p[11] = { &bq, &kc, &vc, &bao, &nh, &nkv, &hd, &pos0,
                            &ctx_max, &scale, &win };
            prof_cat = P_GQA;
            launch1d(f_gqa4_rows, T * nh * 64, 64, p);
        } else {
            for (int t = 0; t < T; t++) {
                int pos = pos0 + t;
                int start = g4_layers[l].swa && E.sliding_window > 0 &&
                            pos >= E.sliding_window ? pos - E.sliding_window + 1 : 0;
                CUdeviceptr kc = dK + (g4_kv_offset(src) + (size_t)start * KD) * 4;
                CUdeviceptr vc = dV + (g4_kv_offset(src) + (size_t)start * KD) * 4;
                k_gqa4(bq + (size_t)t * QD * 4, kc, vc,
                       bao + (size_t)t * QD * 4, hd, pos - start + 1);
            }
        }
        w_gemvN(&w_o[l], bao, bx2, E_, QD, T);
        int FFl = g4_layers[l].ff > 0 ? g4_layers[l].ff : FF;
        int g4_an = f_ffn_an_2560 && q4_packed && T == 1 &&
                    an_ok(bx2, d_zeros, bxn2, w_ffn_norm[l].ptr, E_, 2560) &&
                    w_gate[l].ptr && w_up[l].ptr &&
                    w_gate[l].ti->type == GGML_TYPE_Q4_K &&
                    w_up[l].ti->type == GGML_TYPE_Q4_K &&
                    cfg->n_embd <= 2560;
        if (g4_an) {
            k_rms_add(bx2, w_attn_post_norm[l].ptr, xs, bx2, T, E_);
            CUdeviceptr wg = w_gate[l].ptr, wu = w_up[l].ptr;
            float eps = -cfg->rms_eps;  /* negative selects GELU in q4k_ffn_an */
            void *p[10] = { &wg, &wu, &bh, &FFl, &bx2, &d_zeros, &bxn2,
                            &w_ffn_norm[l].ptr, &E_, &eps };
            prof_cat = P_Q4K;
            int ffg = (FFl + 15) / 16;
            int warps = ffg > 192 ? 192 : ffg;
            int fblk = warps == 128 ? 512 : 256;
            if (ffg >= 576 && ffg <= 1024) { warps = 160; fblk = 320; }
            launch1d(f_ffn_an_2560, warps * 32, fblk, p);
        } else {
            k_rms_add(bx2, w_attn_post_norm[l].ptr, xs, bx2, T, E_);
            k_rms(bx2, w_ffn_norm[l].ptr, bxn2, T, E_);
            w_gemv2_fused(&w_gate[l], &w_up[l], bxn2, bg, bu, FFl, E_, T);
            k_gelu_mul(bg, bu, bh, T * FFl);
        }
        w_gemvN(&w_down[l], bh, bf, E_, FFl, T);
        CUdeviceptr xo = xs == bx ? bxm : bx;
        k_rms_add(bf, w_ffn_post_norm[l].ptr, bx2, xo, T, E_);
        if (T == 1 && f_f32_gelu && w_inp_gate[l].ptr &&
            device_weight_type(w_inp_gate[l].ti) == GGML_TYPE_F32) {
            CUdeviceptr wp = w_inp_gate[l].ptr, xx = xo, yy = bg,
                        gg = g4u + (size_t)l * P * 4;
            void *p[6] = { &wp, &xx, &yy, &gg, &P, &E_ };
            prof_cat = P_F32;
            int warps = P > 384 ? 384 : P;
            launch1d(f_f32_gelu, warps * 32, 128, p);
        } else {
            w_gemvN(&w_inp_gate[l], xo, bg, P, E_, T);
            k_gelu_mul_rows(bg, g4u + (size_t)l * P * 4, bg, T, P, L * P);
        }
        w_gemvN(&w_proj[l], bg, bxn, E_, P, T);
        /* the layer-end scale also produces the next layer's input norm
         * (out_norm after the last layer), saving one launch per layer */
        const weight *nn = l + 1 < L ? &w_attn_norm[l + 1] : &w_out_norm;
        k_rms_add_scale_norm(bxn, w_ple_post_norm[l].ptr, xo,
                             w_layer_scale[l].ptr, xo, nn->ptr, bxn, T, E_);
        xs = xo;
    }
    if (!out && !logitsN)
        return;
    const weight *head = w_output.ti ? &w_output : &w_emb;
    w_gemvN(head, bxn, bl, nv, E_, T);
    if (logitsN) {
        CHECK(kuMemcpyDtoH(logitsN, bl, (size_t)T * nv * 4));
        for (int t = 0; t < T; t++)
            post_final_softcap(logitsN + (size_t)t * nv);
        return;
    }
    for (int t = 0; t < T; t++)
        launch_argmax(bl + (size_t)t * nv * 4, nv,
                      d_greedy2 + (size_t)t * greedy_row_bytes());
    argmax_read_rows(d_greedy2, T, out);
}

static void step4(int tok, int pos, float *logits)
{
    int greedy = gpu_greedy && logits != NULL;
    g4_forward_device(&tok, 1, pos, greedy ? &greedy_tok : NULL,
                      greedy ? NULL : logits);
}

static void step4T(const int *toks, int T, int pos0, int *out, float *logitsN)
{
    g4_forward_device(toks, T, pos0, out, logitsN);
}

static void forward_batch4(const int *toks, int T, int pos0, float *logits)
{
    /* chunked multi-token steps share one weight read across up to 3 prompt
     * tokens; the last token stays single so logits keeps its one-row
     * contract and the greedy/sampling path is unchanged */
    int t = 0;
    while (t + 1 < T) {
        int n = T - 1 - t < 3 ? T - 1 - t : 3;
        step4T(toks + t, n, pos0 + t, NULL, NULL);
        t += n;
    }
    step4(toks[t], pos0 + t, logits);
}

/* ---------------- qwen35 graph ---------------- */

static size_t q35_conv_floats(void)   /* conv state of one delta layer */
{
    return (size_t)(2 * q35_hk + q35_hv) * q35_S * (q35_conv_k - 1);
}

static size_t q35_ssm_floats(void)    /* delta-rule state of one layer */
{
    return (size_t)q35_hv * q35_S * q35_S;
}

/* position 0 starts a sequence: zero the recurrent state of every layer */
static void q35_reset(void)
{
    CHECK(kuMemsetD32(q35_conv, 0, q35_n_rec * q35_conv_floats()));
    CHECK(kuMemsetD32(q35_ssm, 0, q35_n_rec * q35_ssm_floats()));
}

/* After a snapshotting step of q35_last_T tokens, keep the recurrent state
 * after its first n tokens: the state the delta layers would hold had only
 * those n run.  KV past them is stale and the next step overwrites it. */
static int q35_keep(int n)
{
    int T = q35_last_T;
    if (n < 1 || n > T)
        return -1;
    q35_last_T = 0;
    if (q35_mtp_cov > q35_last_pos0 + n)
        q35_mtp_cov = q35_last_pos0 + n;
    if (n == T)
        return 0;
    /* the MTP block's next input is the hidden row of the last kept token */
    if (q35_mtp && q35_mtp_on)
        CHECK(kuMemcpyDtoD(q35_hprev,
                           q35_hrows + (size_t)(n - 1) * cfg->n_embd * 4,
                           (size_t)cfg->n_embd * 4));
    size_t cf = q35_conv_floats(), sf = q35_ssm_floats();
    for (int r = 0; r < q35_n_rec; r++) {
        size_t cs = ((size_t)r * (Q35_VERIFY_T - 1) + (size_t)(n - 1)) * cf;
        size_t ss = ((size_t)r * (Q35_VERIFY_T - 1) + (size_t)(n - 1)) * sf;
        CHECK(kuMemcpyDtoD(q35_conv + (size_t)r * cf * 4,
                           q35_conv_snap + cs * 4, cf * 4));
        CHECK(kuMemcpyDtoD(q35_ssm + (size_t)r * sf * 4,
                           q35_ssm_snap + ss * 4, sf * 4));
    }
    return 0;
}

/* forget every checkpoint and the live state: a low-level hook has run */
static void q35_ckpt_clear(void)
{
    for (int i = 0; i < q35_n_ck; i++)
        q35_ck[i].pos = 0;
    q35_live = -1;
}

/* Checkpoint the state now held, that after pos tokens.  A checkpoint at pos
 * that survived q35_resume shares the current prefix, so it already holds
 * this state; it is kept (its MTP part brought up to date) rather than
 * copied again.  When all are in use the oldest goes. */
static void q35_ckpt_save(int pos)
{
    size_t cf = (size_t)q35_n_rec * q35_conv_floats();
    size_t sf = (size_t)q35_n_rec * q35_ssm_floats();
    size_t hb = (size_t)cfg->n_embd * 4;
    int cov = q35_mtp_cov < pos ? q35_mtp_cov : pos;
    q35_ckpt *c = NULL;
    for (int i = 0; i < q35_n_ck; i++)
        if (q35_ck[i].pos == pos) {
            c = &q35_ck[i];
            if (q35_mtp && cov > c->mtp_cov) {
                CHECK(kuMemcpyDtoD(c->h, q35_hprev, hb));
                c->mtp_cov = cov;
            }
            c->seq = ++q35_ck_seq;
            return;
        }
    for (int i = 0; i < q35_n_ck && !c; i++)
        if (!q35_ck[i].pos)
            c = &q35_ck[i];
    for (int i = 0; i < q35_n_ck; i++)
        if (!c || (c->pos && q35_ck[i].seq < c->seq))
            c = &q35_ck[i];
    if (!c)
        return;
    CHECK(kuMemcpyDtoD(c->conv, q35_conv, cf * 4));
    CHECK(kuMemcpyDtoD(c->ssm, q35_ssm, sf * 4));
    c->mtp_cov = 0;
    if (q35_mtp) {
        CHECK(kuMemcpyDtoD(c->h, q35_hprev, hb));
        c->mtp_cov = cov;
    }
    c->pos = pos;
    c->seq = ++q35_ck_seq;
}

static void q35_ckpt_restore(const q35_ckpt *c)
{
    size_t cf = (size_t)q35_n_rec * q35_conv_floats();
    size_t sf = (size_t)q35_n_rec * q35_ssm_floats();
    CHECK(kuMemcpyDtoD(q35_conv, c->conv, cf * 4));
    CHECK(kuMemcpyDtoD(q35_ssm, c->ssm, sf * 4));
    if (q35_mtp)
        CHECK(kuMemcpyDtoD(q35_hprev, c->h, (size_t)cfg->n_embd * 4));
    q35_mtp_cov = c->mtp_cov;
    q35_last_T = 0;
}

static int argmax(const float *x, int n);

/* Layer l (a trunk layer, or the MTP block at n_layers) over the T residual
 * rows in bx, positions pos0..pos0+T-1:
 *   delta layer:  qkv = W_qkv x -> conv + silu -> delta rule (alpha, beta)
 *                 -> rmsnorm per value head * silu(W_z x) -> W_out
 *   attention:    q, gate = W_q x (regrouped at upload) -> q/k rmsnorm ->
 *                 partial rope -> attention -> * sigmoid(gate) -> W_o
 *   then:         residual -> rmsnorm -> SwiGLU FFN -> residual */
static void q35_layer(int l, int T, int pos0, int snap)
{
    int E_ = cfg->n_embd, FF = cfg->n_ff;
    int nh = cfg->n_head, nkv = cfg->n_head_kv, hd = cfg->head_dim;
    int QD = nh * hd, KD = nkv * hd;
    int S = q35_S, Hv = q35_hv, K = q35_conv_k;
    int C = (2 * q35_hk + Hv) * S, VD = Hv * S;
    k_rms(bx, w_attn_norm[l].ptr, bxn, T, E_);
    if (q35_rec[l]) {
        int r = q35_slot[l];
        CUdeviceptr cst = q35_conv + (size_t)r * q35_conv_floats() * 4;
        CUdeviceptr sst = q35_ssm + (size_t)r * q35_ssm_floats() * 4;
        CUdeviceptr csn = 0, ssn = 0;
        if (snap) {
            csn = q35_conv_snap + (size_t)r * (Q35_VERIFY_T - 1) *
                                  q35_conv_floats() * 4;
            ssn = q35_ssm_snap + (size_t)r * (Q35_VERIFY_T - 1) *
                                 q35_ssm_floats() * 4;
        }
        if (T == 1) {
            const weight *ws[2] = { &w_ssm_qkv[l], &w_ssm_z[l] };
            CUdeviceptr ys[2] = { bc35, bz35 };
            int ns[2] = { C, VD };
            w_gemv_n(ws, ys, ns, 2, bxn, E_, -1);
        } else {
            w_gemvN(&w_ssm_qkv[l], bxn, bc35, C, E_, T);
            w_gemvN(&w_ssm_z[l], bxn, bz35, VD, E_, T);
        }
        w_gemvN(&w_ssm_alpha[l], bxn, bal35, Hv, E_, T);
        w_gemvN(&w_ssm_beta[l], bxn, bbe35, Hv, E_, T);
        k_ssm_conv(bc35, cst, w_ssm_conv[l].ptr, bc35, csn, T, C, K);
        k_gdn(bc35, bal35, bbe35, w_ssm_dt[l].ptr, w_ssm_a[l].ptr, sst,
              bo35, ssn, T);
        k_rms(bo35, w_ssm_norm[l].ptr, bo35, T * Hv, S);
        k_silu_mul(bz35, bo35, bo35, T * VD);
        w_gemvN(&w_ssm_out[l], bo35, bx2, E_, VD, T);
    } else {
        CUdeviceptr Kc = dK + (size_t)q35_slot[l] * kv_layer_stride() * 4;
        CUdeviceptr Vc = dV + (size_t)q35_slot[l] * kv_layer_stride() * 4;
        CUdeviceptr kt = Kc + (size_t)pos0 * KD * 4;
        CUdeviceptr vt = Vc + (size_t)pos0 * KD * 4;
        w_gemvN(&w_q[l], bxn, bq, QD, E_, T);
        w_gemvN(&w_qg[l], bxn, bqg35, QD, E_, T);
        w_gemvN(&w_k[l], bxn, kt, KD, E_, T);
        w_gemvN(&w_v[l], bxn, vt, KD, E_, T);
        k_rms(bq, w_q_norm[l].ptr, bq, T * nh, hd);
        k_rms(kt, w_k_norm[l].ptr, kt, T * nkv, hd);
        k_rope_part(bq, T * nh, nh, pos0);
        k_rope_part(kt, T * nkv, nkv, pos0);
        for (int t = 0; t < T; t++)
            k_gqa(bq + (size_t)t * QD * 4, Kc, Vc,
                  bao + (size_t)t * QD * 4, pos0 + t + 1);
        k_sigmoid_mul(bao, bqg35, bao, T * QD);
        w_gemvN(&w_o[l], bao, bx2, E_, QD, T);
    }
    k_add(bx, bx2, bx, T * E_);
    k_rms(bx, w_ffn_norm[l].ptr, bxn, T, E_);
    w_gemvN(&w_gate[l], bxn, bg, FF, E_, T);
    w_gemvN(&w_up[l], bxn, bu, FF, E_, T);
    k_silu_mul(bg, bu, bh, T * FF);
    w_gemvN(&w_down[l], bh, bf, E_, FF, T);
    k_add(bx, bf, bx, T * E_);
}

/* index of the largest of n floats on the device */
static int q35_argmax(CUdeviceptr x, int n)
{
    int id = 0;
    if (f_argmax) {
        launch_argmax(x, n, d_greedy2);
        return argmax_read_row(d_greedy2);
    }
    float *h = malloc((size_t)n * 4);
    CHECK(kuMemcpyDtoH(h, x, (size_t)n * 4));
    id = argmax(h, n);
    free(h);
    return id;
}

/* The MTP block over T rows: token toks[t] at position pos0+t paired with
 * hidden row t of hin (the trunk's final hidden row of position pos0+t-1):
 *   eh_proj([enorm(emb(tok)); hnorm(h)]) -> full attention layer
 *   -> shared_head_norm
 * Writes the block's KV at pos0..pos0+T-1 and leaves its own final hidden
 * rows in bxn (the h of the next chained draft). */
static void q35_mtp_block(const int *toks, CUdeviceptr hin, int T, int pos0)
{
    int E_ = cfg->n_embd;
    for (int t = 0; t < T; t++)
        emb_row(toks[t], bx + (size_t)t * E_ * 4);
    k_rms(bx, w_enorm.ptr, bxn, T, E_);
    k_rms(hin, w_hnorm.ptr, bx2, T, E_);
    for (int t = 0; t < T; t++) {
        CHECK(kuMemcpyDtoD(q35_cat + (size_t)t * 2 * E_ * 4,
                           bxn + (size_t)t * E_ * 4, (size_t)E_ * 4));
        CHECK(kuMemcpyDtoD(q35_cat + ((size_t)t * 2 + 1) * E_ * 4,
                           bx2 + (size_t)t * E_ * 4, (size_t)E_ * 4));
    }
    w_gemvN(&w_eh_proj, q35_cat, bx, E_, 2 * E_, T);
    q35_layer(cfg->n_layers, T, pos0, 0);
    k_rms(bx, (w_shnorm.ti ? &w_shnorm : &w_out_norm)->ptr, bxn, T, E_);
}

/* T tokens at positions pos0..pos0+T-1 through the trunk.  Delta layers
 * carry their recurrent state across the T tokens in order, so it has to
 * hold the state after pos0 tokens on entry (position 0 resets it); full
 * attention layers write KV at pos0..pos0+T-1.  out receives the device
 * argmax of each column, logitsN its logits (T rows); with neither only the
 * trunk runs.  snap (T <= Q35_VERIFY_T) also keeps the recurrent state after
 * each of the first T-1 tokens, for q35_keep.  With q35_mtp_on the MTP block
 * then runs over the same positions. */
static void q35_forward(const int *toks, int T, int pos0, int *out,
                        float *logitsN, int snap)
{
    int E_ = cfg->n_embd, nv = cfg->n_vocab;
    int mtp = q35_mtp && q35_mtp_on;
    if (pos0 == 0) {
        q35_reset();
        if (q35_mtp)   /* nothing precedes position 0: a zero hidden row */
            CHECK(kuMemsetD32(q35_hprev, 0, (size_t)E_));
        q35_mtp_cov = 0;
    }
    snap = snap && T > 1;
    if (snap && T > Q35_VERIFY_T) {
        printf("llm: qwen35 verify step of %d tokens > %d\n", T, Q35_VERIFY_T);
        exit(1);
    }
    q35_last_T = snap ? T : 0;
    q35_last_pos0 = pos0;
    for (int t = 0; t < T; t++)
        emb_row(toks[t], bx + (size_t)t * E_ * 4);
    for (int l = 0; l < cfg->n_layers; l++)
        q35_layer(l, T, pos0, snap);
    /* without catch-up the MTP block's KV stops where this step starts */
    if (!mtp && q35_mtp_cov > pos0)
        q35_mtp_cov = pos0;
    if (!out && !logitsN && !mtp)
        return;
    k_rms(bx, w_out_norm.ptr, bxn, T, E_);
    if (out || logitsN) {
        const weight *head = w_output.ti ? &w_output : &w_emb;
        w_gemvN(head, bxn, bl, nv, E_, T);
        if (logitsN) {
            CHECK(kuMemcpyDtoH(logitsN, bl, (size_t)T * nv * 4));
        } else {
            for (int t = 0; t < T; t++)
                launch_argmax(bl + (size_t)t * nv * 4, nv,
                              d_greedy2 + (size_t)t * greedy_row_bytes());
            argmax_read_rows(d_greedy2, T, out);
        }
    }
    if (mtp) {
        /* catch-up: MTP row t pairs token pos0+t with the trunk hidden row
         * of pos0+t-1, so its KV covers every position the trunk ran */
        CHECK(kuMemcpyDtoD(q35_hrows, bxn, (size_t)T * E_ * 4));
        CHECK(kuMemcpyDtoD(q35_hin, q35_hprev, (size_t)E_ * 4));
        if (T > 1)
            CHECK(kuMemcpyDtoD(q35_hin + (size_t)E_ * 4, q35_hrows,
                               (size_t)(T - 1) * E_ * 4));
        CHECK(kuMemcpyDtoD(q35_hprev, q35_hrows + (size_t)(T - 1) * E_ * 4,
                           (size_t)E_ * 4));
        q35_mtp_block(toks, q35_hin, T, pos0);
        if (q35_mtp_cov == pos0)
            q35_mtp_cov = pos0 + T;
    }
}

/* the MTP input row of the first token at pos: the trunk hidden row of
 * pos-1, zeros at position 0 */
static void q35_mtp_input(int pos)
{
    size_t nb = (size_t)cfg->n_embd * 4;
    if (pos == 0)
        CHECK(kuMemsetD32(q35_hin, 0, (size_t)cfg->n_embd));
    else
        CHECK(kuMemcpyDtoD(q35_hin, q35_hprev, nb));
}

/* The MTP block's guess at the token after position pos, from its final
 * hidden row in bxn: over the trimmed draft head when there is one, else
 * over the whole vocabulary. */
static int q35_mtp_pick(void)
{
    int E_ = cfg->n_embd;
    if (q35_n_draft) {
        w_gemv(&w_draft_head, bxn, bl, q35_n_draft, E_);
        return q35_draft_ids[q35_argmax(bl, q35_n_draft)];
    }
    const weight *head = w_mtp_head.ti ? &w_mtp_head :
                         w_output.ti ? &w_output : &w_emb;
    w_gemv(head, bxn, bl, cfg->n_vocab, E_);
    return q35_argmax(bl, cfg->n_vocab);
}

int llm_draft_mtp(void *user, const int *hist, int n, int *toks, int max_toks)
{
    (void)user;
    if (!e_loaded || !is_q35() || !q35_mtp || !q35_mtp_on || n < 1)
        return 0;
    /* hist[n-1] sits at position n-1, not yet run by the trunk, which has
     * left the hidden row of n-2 in q35_hprev */
    int E_ = cfg->n_embd, pos = n - 1, m = 0, tok = hist[n - 1];
    q35_mtp_input(pos);
    while (m < max_toks && pos + m < ctx_max) {
        q35_mtp_block(&tok, q35_hin, 1, pos + m);
        tok = q35_mtp_pick();
        toks[m++] = tok;
        /* the next draft chains on the block's own hidden row */
        CHECK(kuMemcpyDtoD(q35_hin, bxn, (size_t)E_ * 4));
    }
    return m;
}

static void step35(int tok, int pos, float *logits)
{
    int greedy = gpu_greedy && logits != NULL;
    q35_forward(&tok, 1, pos, greedy ? &greedy_tok : NULL,
                greedy ? NULL : logits, 0);
}

/* T tokens from position 0, logits of the last one */
static void forward_batch35(const int *toks, int T, float *logits)
{
    if (T > 1)
        q35_forward(toks, T - 1, 0, NULL, NULL, 0);
    q35_forward(toks + T - 1, 1, T - 1, NULL, logits, 0);
}

/* ---------------- qwen4exp (q4o) wide-residual graph ----------------
 * The residual is hc streams of E on the device (q4e_res); each half-layer
 * runs a hyper-connection mixer (grouped rmsnorm -> down_inject GEMV ->
 * silu(lo/hc) with the inject tail scaled by 1/hc -> up GEMV ->
 * cur = sum_c xn_c * sigmoid(gate_c) / hc), the block, then the combine
 * res_c += block * 2 * sigmoid(inj_c).  The elementwise hc ops are host C
 * twins of q4o cpu_backend.cpp (hc_lo_post / hc_mix / hc_combine); the
 * projections and the block run on the existing kernels.  The FFN block is
 * the MoE mixture (q4e_moe, stage-3 correctness path below).  The QSA
 * attention runs the lightning indexer (q4e_idx_attend, stage 4): dense
 * over every cached position in the identity regime (n_pool <= top_k/kpool,
 * bit-identical to stage 1), over the selected cells past it.
 * The PLE n-gram path (q4e_ple_forward, stage 6) runs over the residual
 * before the hc_attn mix on the ple.layers. */

static float q4e_sigmoid(float v)
{
    return 1.0f / (1.0f + expf(-v));
}

/* lo[0..n_lo) -> act = silu(lo*scale); the n_tail inject weights scale in
 * place (cpu_backend hc_lo_post) */
static void q4e_hc_lo_post(float *lo, float *act, int n_lo, int n_tail,
                           float scale)
{
    for (int j = 0; j < n_lo; j++) {
        float v = lo[j] * scale;
        act[j] = v / (1.0f + expf(-v));
    }
    for (int j = 0; j < n_tail; j++)
        lo[n_lo + j] *= scale;
}

/* out[i] = scale * sum_c xn[c*E+i] * sigmoid(gate[c*E+i]) (hc_mix) */
static void q4e_hc_mix(const float *xn, const float *gate, float *out,
                       int hc, int E_, float scale)
{
    for (int i = 0; i < E_; i++) {
        float acc = 0.0f;
        for (int c = 0; c < hc; c++) {
            size_t o = (size_t)c * E_ + i;
            acc += xn[o] * q4e_sigmoid(gate[o]);
        }
        out[i] = acc * scale;
    }
}

/* res[c*E+i] += block[i] * 2 * sigmoid(inject[c]) (hc_combine) */
static void q4e_hc_combine(float *res, const float *block, const float *inject,
                           int hc, int E_)
{
    for (int c = 0; c < hc; c++) {
        float w = 2.0f * q4e_sigmoid(inject[c]);
        float *r = res + (size_t)c * E_;
        for (int i = 0; i < E_; i++)
            r[i] += block[i] * w;
    }
}

/* one mixer over q4e_res: writes the mixed stream to bx and, when the mixer
 * has an inject tail, the hc scatter weights to inj (host floats) */
static void q4e_mix(weight *wn, weight *wd, weight *wu, int has_inj,
                    float *inj)
{
    int E_ = cfg->n_embd, hc = q4e_hc, lo = q4e_lo;
    int nrows = lo + (has_inj ? hc : 0);
    float inv_hc = 1.0f / (float)hc;
    /* grouped rmsnorm: one gamma row per stream */
    for (int c = 0; c < hc; c++)
        k_rms(q4e_res + (size_t)c * E_ * 4,
              wn->ptr + (size_t)c * E_ * 4,
              q4e_xn + (size_t)c * E_ * 4, 1, E_);
    w_gemv(wd, q4e_xn, q4e_dlo, nrows, hc * E_);
    CHECK(kuMemcpyDtoH(q4e_hlo, q4e_dlo, (size_t)nrows * 4));
    q4e_hc_lo_post(q4e_hlo, q4e_hact, lo, has_inj ? hc : 0, inv_hc);
    if (inj)
        memcpy(inj, q4e_hlo + lo, (size_t)hc * 4);
    CHECK(kuMemcpyHtoD(q4e_act, q4e_hact, (size_t)lo * 4));
    w_gemv(wu, q4e_act, q4e_gate, hc * E_, lo);
    CHECK(kuMemcpyDtoH(q4e_hxn, q4e_xn, (size_t)hc * E_ * 4));
    CHECK(kuMemcpyDtoH(q4e_hgate, q4e_gate, (size_t)hc * E_ * 4));
    q4e_hc_mix(q4e_hxn, q4e_hgate, q4e_hcur, hc, E_, inv_hc);
    CHECK(kuMemcpyHtoD(bx, q4e_hcur, (size_t)E_ * 4));
}

/* fold the block output in bx2 back into every residual stream */
static void q4e_combine(const float *inj)
{
    int E_ = cfg->n_embd, hc = q4e_hc;
    CHECK(kuMemcpyDtoH(q4e_hblk, bx2, (size_t)E_ * 4));
    CHECK(kuMemcpyDtoH(q4e_hres, q4e_res, (size_t)hc * E_ * 4));
    q4e_hc_combine(q4e_hres, q4e_hblk, inj, hc, E_);
    CHECK(kuMemcpyHtoD(q4e_res, q4e_hres, (size_t)hc * E_ * 4));
}

/* ---- MoE mixture (stage-3 correctness path, q4o moe.cpp) ----
 * Router F32 GEMV -> route_topk (softmax -> top-k -> renorm), then per
 * selected expert: read its gate/up/down byte ranges from the GGUF through
 * the recorded q4e_exps ranges, dequantize to F32 rows on the host, upload
 * and run the plain F32 GEMV (gate+up share one staging buffer and one
 * launch, like forward_stage).  silu_mul / weighted_sum / gated_add are
 * host C twins of cpu_backend.cpp with the same FP operation order.  Slow
 * by design (~3*E*FF F32 traffic per expert per token): this defines the
 * target for the perf kernels (stage 9) and the expert pool (stage 7). */

#define Q4E_MAX_USED 16
/* smallest positive F16, the clamp llama.cpp applies to the weight sum */
#define Q4E_WSUM_FLOOR 6.103515625e-5f

typedef struct {
    int n;
    int ids[Q4E_MAX_USED];
    float weights[Q4E_MAX_USED];
} q4e_sel;

/* softmax over the expert logits -> top-k (strict >, so the lowest index
 * wins ties) -> renorm with the weight-sum floor (q4o moe.cpp route_topk;
 * probs are float, their sum double, exactly as the source) */
static void q4e_route_topk(const float *logits, int n_expert, int k,
                           q4e_sel *sel)
{
    float *probs = malloc((size_t)n_expert * 4);
    uint8_t *taken = calloc((size_t)n_expert, 1);
    if (!probs || !taken) {
        printf("llm: oom route_topk\n");
        exit(1);
    }
    float max = logits[0];
    for (int i = 1; i < n_expert; i++)
        if (logits[i] > max)
            max = logits[i];
    double sum = 0.0;
    for (int i = 0; i < n_expert; i++) {
        probs[i] = expf(logits[i] - max);
        sum += probs[i];
    }
    float inv = 1.0f / (float)sum;
    for (int i = 0; i < n_expert; i++)
        probs[i] *= inv;
    sel->n = k;
    for (int j = 0; j < k; j++) {
        int best = n_expert;
        for (int i = 0; i < n_expert; i++) {
            if (taken[i])
                continue;
            if (best == n_expert || probs[i] > probs[best])
                best = i;
        }
        taken[best] = 1;
        sel->ids[j] = best;
        sel->weights[j] = probs[best];
    }
    float wsum = 0.0f;
    for (int j = 0; j < k; j++)
        wsum += sel->weights[j];
    if (wsum < Q4E_WSUM_FLOOR)
        wsum = Q4E_WSUM_FLOOR;
    for (int j = 0; j < k; j++)
        sel->weights[j] /= wsum;
    free(probs);
    free(taken);
}

/* selftest hook: the router selection without a loaded model */
void llm_q4e_route_topk(const float *logits, int n_expert, int k,
                        int *ids, float *weights)
{
    q4e_sel sel;
    if (k < 1 || k > Q4E_MAX_USED || n_expert < k) {
        printf("llm: bad route_topk args (n_expert %d k %d)\n", n_expert, k);
        return;
    }
    q4e_route_topk(logits, n_expert, k, &sel);
    for (int j = 0; j < k; j++) {
        ids[j] = sel.ids[j];
        weights[j] = sel.weights[j];
    }
}

/* stage-9 device router (q4o route_topk_device): softmax + top-k + renorm ON
 * THE DEVICE.  The router logits already live in q4e_ml (the ffn_gate_inp
 * GEMV); the route_topk kernel emits only the k ids + k renormalized weights,
 * read back here as 2*k*4 bytes instead of n_expert logits.  The selection is
 * bit-exact to the host q4e_route_topk (same FP order, same tie-break).
 * Returns 1 when the device path ran, 0 to fall back to host selection
 * (kernel absent, outside the 256-expert/16-k range, or
 * LLM_Q4E_DEV_ROUTE_OFF=1). */
static int q4e_dev_route(int ne, int k, q4e_sel *sel)
{
    if (!f_route || !q4e_rids || !q4e_rw ||
        ne < 1 || ne > 256 || k < 1 || k > Q4E_MAX_USED || k > ne ||
        getenv("LLM_Q4E_DEV_ROUTE_OFF"))
        return 0;
    void *p[5] = { &q4e_ml, &ne, &k, &q4e_rids, &q4e_rw };
    prof_cat = P_ARG;
    launch1d(f_route, 32, 32, p);
    int hids[Q4E_MAX_USED];
    float hw[Q4E_MAX_USED];
    CHECK(kuMemcpyDtoH(hids, q4e_rids, (size_t)k * 4));
    CHECK(kuMemcpyDtoH(hw, q4e_rw, (size_t)k * 4));
    sel->n = k;
    for (int j = 0; j < k; j++) {
        sel->ids[j] = hids[j];
        sel->weights[j] = hw[j];
    }
    q4e_dev_route_calls++;
    return 1;
}

int llm_q4e_dev_route_enabled(void)
{
    if (!is_q4e() || getenv("LLM_Q4E_DEV_ROUTE_OFF"))
        return 0;
    return f_route && q4e_rids && q4e_rw &&
           q4e_n_expert >= 1 && q4e_n_expert <= 256 &&
           q4e_n_used >= 1 && q4e_n_used <= Q4E_MAX_USED;
}

uint64_t llm_q4e_dev_route_calls(void)
{
    return q4e_dev_route_calls;
}

/* one expert's gate/up/down slice -> F32 rows (nelem elements).  When cached
 * is non-NULL it points at the quantized bytes already staged by the expert
 * pool (or the prefetch scratch), so the GGUF read is skipped; otherwise the
 * bytes live in the GGUF at ti->offset + e*nbytes (the q4e_exps ranges) and
 * are read into q4e_hraw.  F32 rows copy straight, every other type goes
 * through ggml_dequantize (i-quants included).  The dequant is identical
 * either way, so a pool hit and a cold read yield bit-identical rows.
 * Returns 0 on a read/dequant error. */
static int q4e_expert_part(const q4e_expert_range *r, int e,
                           const uint8_t *cached, float *dst, uint64_t nelem)
{
    const uint8_t *src = cached;
    if (!src) {
        if (gguf_tensor_read(gguf, r->ti, (uint64_t)e * r->nbytes,
                             q4e_hraw, r->nbytes)) {
            printf("llm: expert read failed %s e%d\n", r->ti->name, e);
            return 0;
        }
        src = q4e_hraw;
    }
    if (r->ti->type == GGML_TYPE_F32) {
        memcpy(dst, src, (size_t)nelem * 4);
        return 1;
    }
    if (ggml_dequantize(r->ti->type, src, dst, nelem)) {
        printf("llm: expert dequant failed %s (%s)\n", r->ti->name,
               ggml_type_name(r->ti->type));
        return 0;
    }
    return 1;
}

/* plain F32 GEMV over a staging buffer (no bound weight): y[N] = W[N,K]*x */
static void q4e_f32_gemv(CUdeviceptr w, CUdeviceptr x, CUdeviceptr y,
                         int N, int K)
{
    CUdeviceptr nb = 0;
    void *p[6] = { &w, &x, &nb, &y, &N, &K };
    prof_cat = P_F32;
    launch1d(f_gemv, N * 32, 64, p);
}

/* ---- stage-9 i-quant expert GEMV (quantized upload, on-the-fly dequant) ----
 * The F32 correctness path expands every selected expert to F32 rows on the
 * host and uploads them (~12x the quantized bytes).  When the layer's three
 * expert tensors share an i-quant type whose GEMV kernel is present, the
 * QUANTIZED slot goes up instead and the kernel dequantizes per block inside
 * the dot product (q4k_gemv precedent).  The sim twins are bit-identical to
 * the F32 path; LLM_Q4E_IQ_GEMV_OFF=1 forces the F32 path (A/B knob, IDX_OFF
 * precedent).  Returns the kernel descriptor, NULL for the F32 path. */
static iq_gemv_desc *q4e_iq_layer(int l)
{
    if (!q4e_exps[l][0].ti || !q4e_exps[l][1].ti || !q4e_exps[l][2].ti)
        return NULL;
    uint32_t t = q4e_exps[l][0].ti->type;
    if (q4e_exps[l][1].ti->type != t || q4e_exps[l][2].ti->type != t)
        return NULL;
    for (int i = 0; i < N_IQ_GEMV; i++)
        if (iq_gemvs[i].type == t && iq_gemvs[i].f &&
            cfg->n_embd % iq_gemvs[i].bs == 0 &&
            cfg->n_ff % iq_gemvs[i].bs == 0)
            return &iq_gemvs[i];
    return NULL;
}

int llm_q4e_iq_gemv_enabled(void)
{
    if (!q4e_mq || !is_q4e() || getenv("LLM_Q4E_IQ_GEMV_OFF"))
        return 0;
    for (int l = 0; l < cfg->n_layers; l++)
        if (q4e_iq_layer(l))
            return 1;
    return 0;
}

/* group-eligible layer: the single-expert iq path plus a present group
 * kernel and staging buffers.  LLM_Q4E_IQ_GROUP_OFF=1 forces per-expert
 * launches (A/B knob, the IQ_GEMV_OFF precedent); LLM_Q4E_IQ_GEMV_OFF=1
 * forces the F32 correctness path. */
static iq_gemv_desc *q4e_iq_group_layer(int l)
{
    if (!q4e_mqg || getenv("LLM_Q4E_IQ_GROUP_OFF") ||
        getenv("LLM_Q4E_IQ_GEMV_OFF"))
        return NULL;
    iq_gemv_desc *d = q4e_iq_layer(l);
    return d && d->gf ? d : NULL;
}

int llm_q4e_iq_group_enabled(void)
{
    if (!q4e_mq || !is_q4e())
        return 0;
    for (int l = 0; l < cfg->n_layers; l++)
        if (q4e_iq_group_layer(l))
            return 1;
    return 0;
}

uint64_t llm_q4e_iq_group_calls(void)
{
    return q4e_grp_calls;
}

/* y[N] = W[N,K] * x[K], W quantized i-quant rows on the device; the
 * codebook (and ksigns where the variant needs it) are kernel params */
static void q4e_iq_gemv(iq_gemv_desc *d, CUdeviceptr w, CUdeviceptr x,
                        CUdeviceptr y, int N, int K)
{
    int warps = N;                     /* one warp per row, grid-stride */
    if (warps > gemv_warp_cap)
        warps = gemv_warp_cap;
    prof_cat = P_IQ;
    if (prof_on)
        prof_bytes[P_IQ] += (double)N * (K / d->bs) * d->ts;
    if (d->ksigns) {
        void *p[7] = { &w, &x, &y, &N, &K, &d->dgrid, &d_ksigns };
        launch1d(d->f, warps * 32, 256, p);
    } else {
        void *p[6] = { &w, &x, &y, &N, &K, &d->dgrid };
        launch1d(d->f, warps * 32, 256, p);
    }
}

/* group GEMV (q4o matvec_group): count [N,K] matrices at byte offsets
 * w_off[m] in one uploaded buffer, member m reads x + x_off[m] bytes, y
 * receives count*N rows -- ONE launch (grid = count*N warps, capped).
 * The kernel's per-row FP order is the single-expert kernel's, so group ==
 * per-expert BIT-EXACT (the encapsulation gate). */
static void q4e_iq_gemv_group(iq_gemv_desc *d, CUdeviceptr w,
                              const uint32_t *w_off, CUdeviceptr x,
                              const uint32_t *x_off, CUdeviceptr y,
                              int N, int K, int count)
{
    CHECK(kuMemcpyHtoD(d_woff, w_off, (size_t)count * 4));
    CHECK(kuMemcpyHtoD(d_xoff, x_off, (size_t)count * 4));
    int warps = count * N;               /* one warp per row of every member */
    if (warps > gemv_warp_cap)
        warps = gemv_warp_cap;
    prof_cat = P_IQ;
    if (prof_on)
        prof_bytes[P_IQ] += (double)count * N * (K / d->bs) * d->ts;
    void *p[9] = { &w, &d_woff, &x, &d_xoff, &y, &N, &K, &count, &d->dgrid };
    launch1d(d->gf, warps * 32, 256, p);
}

/* the whole selected set over the QUANTIZED group buffer in two dispatches
 * (q4o forward_stage): q4e_mqg holds n contiguous [gate][up][down] slots;
 * gate+up is one group (member m = expert m's [gate;up] as a [2FF,E] matrix
 * reading the shared bx), then the host silu_mul (same FP order as
 * q4e_moe_expert_iq), then down is a second group whose members each read
 * their own hidden slice.  Down outputs land in q4e_hd[stage0..stage0+n)
 * in STAGING order; the caller's reduce_order maps routing position ->
 * staging slot, so the canonical weighted sum is unchanged. */
static void q4e_moe_group_iq(int l, iq_gemv_desc *d, int n, int stage0)
{
    int E_ = cfg->n_embd, FF = cfg->n_ff;
    uint64_t gnb = q4e_exps[l][0].nbytes, unb = q4e_exps[l][1].nbytes,
             dnb = q4e_exps[l][2].nbytes;
    uint64_t slotb = gnb + unb + dnb;
    uint32_t w_off[Q4E_MAX_USED], x_off[Q4E_MAX_USED];
    for (int i = 0; i < n; i++) {
        w_off[i] = (uint32_t)((uint64_t)i * slotb);
        x_off[i] = 0;
    }
    q4e_iq_gemv_group(d, q4e_mqg, w_off, bx, x_off, q4e_mog, 2 * FF, E_, n);
    CHECK(kuMemcpyDtoH(q4e_hog, q4e_mog, (size_t)n * 2 * FF * 4));
    for (int s = 0; s < n; s++) {
        const float *ho = q4e_hog + (size_t)s * 2 * FF;
        float *hh = q4e_hhg + (size_t)s * FF;
        for (int j = 0; j < FF; j++) {
            float v = ho[j];
            hh[j] = v / (1.0f + expf(-v)) * ho[FF + j];
        }
    }
    CHECK(kuMemcpyHtoD(q4e_mhg, q4e_hhg, (size_t)n * FF * 4));
    for (int i = 0; i < n; i++) {
        w_off[i] = (uint32_t)((uint64_t)i * slotb + gnb + unb);
        x_off[i] = (uint32_t)((uint64_t)i * FF * 4);
    }
    q4e_iq_gemv_group(d, q4e_mqg, w_off, q4e_mhg, x_off, q4e_mdg, E_, FF, n);
    CHECK(kuMemcpyDtoH(q4e_hd + (size_t)stage0 * E_, q4e_mdg,
                       (size_t)n * E_ * 4));
    q4e_grp_calls++;
}

/* ---- expert hot-cache pool + threaded prefetch (q4o expert_pool.cpp /
 * prefetch.cpp / engine.cpp gather_begin/gather_end) ----
 * Routed experts are NOT uploaded; the correctness path reads each selected
 * expert's gate/up/down from the GGUF per token.  The pool keeps hot experts
 * resident in host RAM (quantized bytes, dequant still happens at compute) so
 * the real multi-GiB expert set is feasible.  One fixed-slot LRU arena per
 * layer (every expert of a layer is the same size, so slots never fragment).
 * A pthread prefetch queue reads cold experts off the GGUF asynchronously;
 * each worker owns its own FILE* so concurrent reads never share the main
 * gguf->fp.  The pool LRU is touched by the MAIN thread only: workers fill
 * slot bytes, the main thread commits.
 *
 * TRANSPARENCY INVARIANT (q4o expert_pool.hpp): the pool is a cache and MUST
 * be invisible to the computed result.  Experts are staged resident-first so
 * the device can start while cold ones load, but the MoE weighted sum always
 * accumulates in canonical ROUTING order through reduce_order[] (routing
 * position -> staged slot), exactly like q4o Gather.reduce_order.  Pool ON
 * and pool OFF therefore produce BIT-IDENTICAL logits. */
#define Q4E_POOL_ALIGN 4096
#define Q4E_GHOST_MAX 4096
#define Q4E_PF_MAX_BG 256
#define Q4E_PF_MAX_THREADS 8

typedef struct {
    int expert;          /* -1: free slot */
    int ready;           /* bytes committed (evictable only when ready) */
    int pins;
    int speculative;     /* pre-warm nobody asked for yet */
    int used;            /* a speculative entry that was actually acquired */
    float hot;
    uint64_t hot_tick;
} q4e_pool_entry;

typedef struct {
    uint8_t *arena;
    uint64_t slot_bytes;
    int n_slots, reserve, n_used;
    q4e_pool_entry *ent;
    float *spec;         /* last router distribution, n_expert */
    uint64_t hits, misses;
} q4e_pool_layer;

static q4e_pool_layer q4e_pool[Q4E_MAX_LAYERS];
static int q4e_pool_on;
static double q4e_pool_evict_margin = 8.0;
static int q4e_pool_prewarm = 2;
static double q4e_pool_reserve_frac = 0.10;
static double q4e_pool_hot_weight = 1.0, q4e_pool_spec_weight = 4.0;
static double q4e_pool_half_life = 32.0, q4e_pool_decay = 1.0;
static double q4e_pool_min_prob = 0.01;
static uint64_t q4e_pool_tick;
static uint8_t *q4e_pool_scratch;      /* rejected experts gather here */
static uint64_t q4e_pool_scratch_slot;
static struct { uint32_t key; float hot; uint64_t tick; int valid; }
    q4e_ghost[Q4E_GHOST_MAX];
static int q4e_ghost_next;
static struct {
    uint64_t hits, misses, inserts, evictions, rejected;
    uint64_t prewarm_inserts, prewarm_hits, prewarm_wasted;
} q4e_pstats;

static uint32_t q4e_pool_key(int l, int e)
{
    return ((uint32_t)l << 16) | (uint32_t)e;
}

static void q4e_ghost_add(uint32_t key, float hot, uint64_t tick)
{
    for (int i = 0; i < Q4E_GHOST_MAX; i++)
        if (q4e_ghost[i].valid && q4e_ghost[i].key == key)
            q4e_ghost[i].valid = 0;
    q4e_ghost[q4e_ghost_next].key = key;
    q4e_ghost[q4e_ghost_next].hot = hot;
    q4e_ghost[q4e_ghost_next].tick = tick;
    q4e_ghost[q4e_ghost_next].valid = 1;
    q4e_ghost_next = (q4e_ghost_next + 1) % Q4E_GHOST_MAX;
}

static int q4e_ghost_get(uint32_t key, float *hot, uint64_t *tick)
{
    for (int i = 0; i < Q4E_GHOST_MAX; i++)
        if (q4e_ghost[i].valid && q4e_ghost[i].key == key) {
            *hot = q4e_ghost[i].hot;
            *tick = q4e_ghost[i].tick;
            return 1;
        }
    return 0;
}

static float q4e_hot_of(float hot, uint64_t at_tick)
{
    if (hot <= 0.0f)
        return 0.0f;
    double d = pow(q4e_pool_decay, (double)(q4e_pool_tick - at_tick));
    return (float)((double)hot * d);
}

static float q4e_score_entry(const q4e_pool_entry *e, int l, int expert)
{
    float spec = q4e_pool[l].spec ? q4e_pool[l].spec[expert] : 0.0f;
    return (float)q4e_pool_hot_weight * q4e_hot_of(e->hot, e->hot_tick) +
           (float)q4e_pool_spec_weight * spec;
}

static float q4e_newcomer_score(int l, int expert)
{
    float spec = q4e_pool[l].spec ? q4e_pool[l].spec[expert] : 0.0f;
    float hot = 0.0f;
    uint64_t tick = 0;
    if (q4e_ghost_get(q4e_pool_key(l, expert), &hot, &tick))
        hot = q4e_hot_of(hot, tick);
    return (float)q4e_pool_hot_weight * hot +
           (float)q4e_pool_spec_weight * spec;
}

static int q4e_pool_find(int l, int expert)
{
    q4e_pool_layer *L = &q4e_pool[l];
    for (int s = 0; s < L->n_slots; s++)
        if (L->ent[s].expert == expert)
            return s;
    return -1;
}

static int q4e_pool_free_slot(int l)
{
    q4e_pool_layer *L = &q4e_pool[l];
    for (int s = 0; s < L->n_slots; s++)
        if (L->ent[s].expert < 0)
            return s;
    return -1;
}

/* evict_for: take a free slot (leaving `floor` free for pre-warm), else swap
 * out the coldest evictable entry, but only when the newcomer's score beats
 * it by evict_margin.  Returns the slot index or -1 (refused). */
static int q4e_evict_for(int l, float wanted, int floor)
{
    q4e_pool_layer *L = &q4e_pool[l];
    for (;;) {
        int n_free = L->n_slots - L->n_used;
        if (n_free >= 1 && n_free - 1 >= floor) {
            int s = q4e_pool_free_slot(l);
            if (s >= 0)
                return s;
        }
        int victim = -1;
        float coldest = 0.0f;
        for (int s = 0; s < L->n_slots; s++) {
            q4e_pool_entry *e = &L->ent[s];
            if (e->expert < 0 || e->pins != 0 || !e->ready)
                continue;
            float sc = q4e_score_entry(e, l, e->expert);
            if (victim < 0 || sc < coldest) {
                victim = s;
                coldest = sc;
            }
        }
        if (victim < 0)
            return -1;
        if ((double)wanted < q4e_pool_evict_margin * (double)coldest)
            return -1;
        q4e_pool_entry *v = &L->ent[victim];
        q4e_ghost_add(q4e_pool_key(l, v->expert), v->hot, v->hot_tick);
        if (v->speculative && !v->used)
            q4e_pstats.prewarm_wasted++;
        v->expert = -1; v->ready = 0; v->pins = 0;
        v->speculative = 0; v->used = 0; v->hot = 0.0f;
        L->n_used--;
        q4e_pstats.evictions++;
    }
}

static void *q4e_pool_insert(int l, int expert, int allow_evict)
{
    q4e_pool_layer *L = &q4e_pool[l];
    if (!L->arena)
        return NULL;
    int s = q4e_pool_find(l, expert);
    if (s >= 0)
        return L->ent[s].ready ? NULL : L->arena + (uint64_t)s * L->slot_bytes;
    if (L->n_slots == 0)
        return NULL;
    int floor = allow_evict ? L->reserve : 0;
    int idx = -1;
    int n_free = L->n_slots - L->n_used;
    if (n_free >= 1 && n_free - 1 >= floor)
        idx = q4e_pool_free_slot(l);
    if (idx < 0 && allow_evict)
        idx = q4e_evict_for(l, q4e_newcomer_score(l, expert), L->reserve);
    if (idx < 0) {
        if (allow_evict)
            q4e_pstats.rejected++;
        return NULL;
    }
    q4e_pool_entry *e = &L->ent[idx];
    e->expert = expert; e->ready = 0; e->pins = 0;
    e->speculative = !allow_evict; e->used = 0;
    e->hot = 0.0f; e->hot_tick = q4e_pool_tick;
    float gh; uint64_t gt;
    if (q4e_ghost_get(q4e_pool_key(l, expert), &gh, &gt)) {
        e->hot = gh; e->hot_tick = gt;
    }
    L->n_used++;
    q4e_pstats.inserts++;
    if (!allow_evict)
        q4e_pstats.prewarm_inserts++;
    return L->arena + (uint64_t)idx * L->slot_bytes;
}

static const void *q4e_pool_acquire(int l, int expert)
{
    q4e_pool_layer *L = &q4e_pool[l];
    int s = q4e_pool_find(l, expert);
    if (s < 0 || !L->ent[s].ready) {
        q4e_pstats.misses++; L->misses++;
        return NULL;
    }
    q4e_pool_entry *e = &L->ent[s];
    e->pins++;
    q4e_pstats.hits++; L->hits++;
    if (e->speculative && !e->used) {
        e->used = 1;
        q4e_pstats.prewarm_hits++;
    }
    return L->arena + (uint64_t)s * L->slot_bytes;
}

/* pin a just-committed slot without re-counting a hit (gather_end) */
static const void *q4e_pool_pin(int l, int expert)
{
    q4e_pool_layer *L = &q4e_pool[l];
    int s = q4e_pool_find(l, expert);
    if (s < 0 || !L->ent[s].ready)
        return NULL;
    L->ent[s].pins++;
    return L->arena + (uint64_t)s * L->slot_bytes;
}

static void q4e_pool_release(int l, int expert)
{
    int s = q4e_pool_find(l, expert);
    if (s >= 0 && q4e_pool[l].ent[s].pins > 0)
        q4e_pool[l].ent[s].pins--;
}

static void q4e_pool_commit(int l, int expert)
{
    int s = q4e_pool_find(l, expert);
    if (s >= 0)
        q4e_pool[l].ent[s].ready = 1;
}

static void q4e_pool_discard(int l, int expert)
{
    q4e_pool_layer *L = &q4e_pool[l];
    int s = q4e_pool_find(l, expert);
    if (s >= 0 && !L->ent[s].ready) {
        L->ent[s].expert = -1;
        L->n_used--;
    }
}

static int q4e_pool_contains(int l, int expert)
{
    return q4e_pool_find(l, expert) >= 0;
}

static void q4e_pool_observe(int l, const int *ids, const float *w, int n)
{
    q4e_pool_layer *L = &q4e_pool[l];
    for (int i = 0; i < n; i++) {
        int s = q4e_pool_find(l, ids[i]);
        if (s < 0)
            continue;
        q4e_pool_entry *e = &L->ent[s];
        e->hot = q4e_hot_of(e->hot, e->hot_tick) + (float)n * w[i];
        e->hot_tick = q4e_pool_tick;
    }
}

/* runner-ups worth pre-warming, best first (q4o speculate) */
static int q4e_pool_speculate(int l, const float *probs, int ne,
                              const int *chosen, int nchosen, int *out)
{
    q4e_pool_layer *L = &q4e_pool[l];
    if (L->spec)
        for (int i = 0; i < ne; i++)
            L->spec[i] = probs[i];
    if (!L->arena || q4e_pool_prewarm == 0)
        return 0;
    float *cp = malloc((size_t)ne * sizeof(float));
    int *ci = malloc((size_t)ne * sizeof(int));
    if (!cp || !ci) {
        free(cp); free(ci);
        return 0;
    }
    int n = 0;
    for (int i = 0; i < ne; i++) {
        if (probs[i] < q4e_pool_min_prob)
            continue;
        if (q4e_pool_contains(l, i))
            continue;
        int taken = 0;
        for (int j = 0; j < nchosen; j++)
            if (chosen[j] == i)
                taken = 1;
        if (taken)
            continue;
        cp[n] = probs[i]; ci[n] = i; n++;
    }
    /* insertion sort: probability desc, tie -> lower index */
    for (int i = 1; i < n; i++) {
        float p = cp[i]; int id = ci[i], j = i - 1;
        while (j >= 0 && (cp[j] < p || (cp[j] == p && ci[j] > id))) {
            cp[j + 1] = cp[j]; ci[j + 1] = ci[j]; j--;
        }
        cp[j + 1] = p; ci[j + 1] = id;
    }
    if (n > q4e_pool_prewarm)
        n = q4e_pool_prewarm;
    for (int i = 0; i < n; i++)
        out[i] = ci[i];
    free(cp); free(ci);
    return n;
}

/* ---- threaded prefetch (q4o prefetch.cpp) ---- */
typedef struct q4e_pf_bg {
    int layer, expert, done, ok, active;
} q4e_pf_bg;

typedef struct q4e_pf_job {
    uint64_t off[3], nb[3];
    uint8_t *dst[3];
    int nparts, background;
    q4e_pf_bg *bg;
    struct q4e_pf_job *next;
} q4e_pf_job;

static q4e_pf_bg q4e_pf_bgrec[Q4E_PF_MAX_BG];
static pthread_mutex_t q4e_pf_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t q4e_pf_work = PTHREAD_COND_INITIALIZER;
static pthread_cond_t q4e_pf_idle = PTHREAD_COND_INITIALIZER;
static q4e_pf_job *q4e_pf_fg_head, *q4e_pf_fg_tail;
static q4e_pf_job *q4e_pf_bg_head, *q4e_pf_bg_tail;
static int q4e_pf_inflight, q4e_pf_bg_inflight;
static int q4e_pf_stop, q4e_pf_error, q4e_pf_running, q4e_pf_nthreads;
static pthread_t q4e_pf_threads[Q4E_PF_MAX_THREADS];

static void *q4e_pf_worker(void *arg)
{
    (void)arg;
    /* own FILE*: worker reads never touch the main gguf->fp, so concurrent
     * workers and main-thread PLE/ref reads are race-free */
    FILE *fp = fopen(llm_model_path, "rb");
    for (;;) {
        pthread_mutex_lock(&q4e_pf_mu);
        while (!q4e_pf_stop && !q4e_pf_fg_head && !q4e_pf_bg_head)
            pthread_cond_wait(&q4e_pf_work, &q4e_pf_mu);
        if (!q4e_pf_fg_head && !q4e_pf_bg_head) {
            pthread_mutex_unlock(&q4e_pf_mu);
            break;
        }
        q4e_pf_job *job;
        if (q4e_pf_fg_head) {
            job = q4e_pf_fg_head;
            q4e_pf_fg_head = job->next;
            if (!q4e_pf_fg_head) q4e_pf_fg_tail = NULL;
        } else {
            job = q4e_pf_bg_head;
            q4e_pf_bg_head = job->next;
            if (!q4e_pf_bg_head) q4e_pf_bg_tail = NULL;
        }
        int background = job->background;
        pthread_mutex_unlock(&q4e_pf_mu);

        int ok = fp != NULL;
        for (int p = 0; ok && p < job->nparts; p++) {
            struct timespec pt0, pt1;
            clock_gettime(CLOCK_MONOTONIC, &pt0);
            if (fseeko(fp, (off_t)job->off[p], SEEK_SET) ||
                fread(job->dst[p], 1, (size_t)job->nb[p], fp) !=
                    (size_t)job->nb[p])
                ok = 0;
            clock_gettime(CLOCK_MONOTONIC, &pt1);
            gguf_read_account(job->nb[p],
                              (unsigned long long)(pt1.tv_sec - pt0.tv_sec) *
                                  1000000000ull +
                              (unsigned long long)(pt1.tv_nsec - pt0.tv_nsec));
        }
        pthread_mutex_lock(&q4e_pf_mu);
        if (job->bg) {
            job->bg->ok = ok;
            job->bg->done = 1;
        } else if (!ok) {
            q4e_pf_error = 1;
        }
        if (background) q4e_pf_bg_inflight--; else q4e_pf_inflight--;
        if (q4e_pf_inflight == 0 && q4e_pf_bg_inflight == 0)
            pthread_cond_broadcast(&q4e_pf_idle);
        pthread_mutex_unlock(&q4e_pf_mu);
        free(job);
    }
    if (fp)
        fclose(fp);
    return NULL;
}

static void q4e_pf_push(q4e_pf_job *job, int background)
{
    if (q4e_pf_nthreads == 0) {
        /* synchronous prefetch: EwokOS routes VFS reads through a per-process
         * IPC slot, so a worker thread's fread races the main thread's and
         * wedges the mount.  Run the job inline on gguf->fp instead. */
        int ok = gguf != NULL && gguf->fp != NULL;
        for (int p = 0; ok && p < job->nparts; p++) {
            struct timespec pt0, pt1;
            clock_gettime(CLOCK_MONOTONIC, &pt0);
            if (fseeko(gguf->fp, (off_t)job->off[p], SEEK_SET) ||
                fread(job->dst[p], 1, (size_t)job->nb[p], gguf->fp) !=
                    (size_t)job->nb[p])
                ok = 0;
            clock_gettime(CLOCK_MONOTONIC, &pt1);
            gguf_read_account(job->nb[p],
                              (unsigned long long)(pt1.tv_sec - pt0.tv_sec) *
                                  1000000000ull +
                              (unsigned long long)(pt1.tv_nsec - pt0.tv_nsec));
        }
        if (job->bg) {
            job->bg->ok = ok;
            job->bg->done = 1;
        }
        else if (!ok) {
            q4e_pf_error = 1;
        }
        free(job);
        return;
    }
    pthread_mutex_lock(&q4e_pf_mu);
    job->next = NULL;
    if (background) {
        if (q4e_pf_bg_tail) q4e_pf_bg_tail->next = job;
        else q4e_pf_bg_head = job;
        q4e_pf_bg_tail = job;
        q4e_pf_bg_inflight++;
    } else {
        if (q4e_pf_fg_tail) q4e_pf_fg_tail->next = job;
        else q4e_pf_fg_head = job;
        q4e_pf_fg_tail = job;
        q4e_pf_inflight++;
    }
    pthread_cond_signal(&q4e_pf_work);
    pthread_mutex_unlock(&q4e_pf_mu);
}

static q4e_pf_job *q4e_pf_job_expert(int l, int e, uint8_t *dst, q4e_pf_bg *bg)
{
    q4e_pf_job *job = calloc(1, sizeof(*job));
    if (!job)
        return NULL;
    uint64_t doff = 0;
    for (int g = 0; g < 3; g++) {
        const q4e_expert_range *r = &q4e_exps[l][g];
        job->off[g] = gguf->data_offset + r->ti->offset + (uint64_t)e * r->nbytes;
        job->nb[g] = r->nbytes;
        job->dst[g] = dst + doff;
        doff += r->nbytes;
    }
    job->nparts = 3;
    job->background = bg != NULL;
    job->bg = bg;
    return job;
}

static void q4e_pf_submit(int l, int e, uint8_t *dst)
{
    q4e_pf_job *job = q4e_pf_job_expert(l, e, dst, NULL);
    if (!job) {
        pthread_mutex_lock(&q4e_pf_mu);
        q4e_pf_error = 1;
        pthread_mutex_unlock(&q4e_pf_mu);
        return;
    }
    q4e_pf_push(job, 0);
}

static int q4e_pf_submit_bg(int l, int e, uint8_t *dst)
{
    q4e_pf_bg *rec = NULL;
    pthread_mutex_lock(&q4e_pf_mu);
    for (int i = 0; i < Q4E_PF_MAX_BG; i++)
        if (!q4e_pf_bgrec[i].active) { rec = &q4e_pf_bgrec[i]; break; }
    if (rec) {
        rec->layer = l; rec->expert = e;
        rec->done = 0; rec->ok = 0; rec->active = 1;
    }
    pthread_mutex_unlock(&q4e_pf_mu);
    if (!rec)
        return 0;
    q4e_pf_job *job = q4e_pf_job_expert(l, e, dst, rec);
    if (!job) {
        pthread_mutex_lock(&q4e_pf_mu);
        rec->active = 0;
        pthread_mutex_unlock(&q4e_pf_mu);
        return 0;
    }
    q4e_pf_push(job, 1);
    return 1;
}

static int q4e_pf_wait_idle(void)
{
    pthread_mutex_lock(&q4e_pf_mu);
    while (q4e_pf_inflight > 0)
        pthread_cond_wait(&q4e_pf_idle, &q4e_pf_mu);
    int err = q4e_pf_error;
    q4e_pf_error = 0;
    pthread_mutex_unlock(&q4e_pf_mu);
    return err;
}

static void q4e_pf_wait_all(void)
{
    pthread_mutex_lock(&q4e_pf_mu);
    while (q4e_pf_inflight > 0 || q4e_pf_bg_inflight > 0)
        pthread_cond_wait(&q4e_pf_idle, &q4e_pf_mu);
    q4e_pf_error = 0;
    pthread_mutex_unlock(&q4e_pf_mu);
}

/* main thread commits/discards finished pre-warms (workers only fill bytes) */
static void q4e_pf_reap(void)
{
    int layer[Q4E_PF_MAX_BG], expert[Q4E_PF_MAX_BG], ok[Q4E_PF_MAX_BG];
    int n = 0;
    pthread_mutex_lock(&q4e_pf_mu);
    for (int i = 0; i < Q4E_PF_MAX_BG; i++) {
        q4e_pf_bg *r = &q4e_pf_bgrec[i];
        if (r->active && r->done) {
            layer[n] = r->layer; expert[n] = r->expert; ok[n] = r->ok;
            r->active = 0;
            n++;
        }
    }
    pthread_mutex_unlock(&q4e_pf_mu);
    for (int i = 0; i < n; i++) {
        if (ok[i]) q4e_pool_commit(layer[i], expert[i]);
        else q4e_pool_discard(layer[i], expert[i]);
    }
}

static void q4e_pf_destroy(void)
{
    if (q4e_pf_running) {
        q4e_pf_wait_all();
        pthread_mutex_lock(&q4e_pf_mu);
        q4e_pf_stop = 1;
        pthread_cond_broadcast(&q4e_pf_work);
        pthread_mutex_unlock(&q4e_pf_mu);
        for (int i = 0; i < q4e_pf_nthreads; i++)
            pthread_join(q4e_pf_threads[i], NULL);
        q4e_pf_nthreads = 0;
        q4e_pf_running = 0;
    }
    q4e_pf_fg_head = q4e_pf_fg_tail = NULL;
    q4e_pf_bg_head = q4e_pf_bg_tail = NULL;
    q4e_pf_inflight = q4e_pf_bg_inflight = 0;
    q4e_pf_stop = q4e_pf_error = 0;
    for (int i = 0; i < Q4E_PF_MAX_BG; i++)
        q4e_pf_bgrec[i].active = 0;
}

static int q4e_pf_init(void)
{
    const char *t = getenv("LLM_EXPERT_PF_THREADS");
#ifdef LLM_HOST
    int nt = t ? atoi(t) : 2;
#else
    /* EwokOS routes VFS reads through the process-wide path, so worker
     * threads doing their own fopen/fread/fclose race the main thread and
     * make close ownership ambiguous; default to the synchronous inline
     * prefetch on gguf->fp.  LLM_EXPERT_PF_THREADS can still opt in. */
    int nt = t ? atoi(t) : 0;
#endif
    if (nt < 0) nt = 0;
    if (nt > Q4E_PF_MAX_THREADS) nt = Q4E_PF_MAX_THREADS;
    q4e_pf_nthreads = nt;
    q4e_pf_stop = 0;
    for (int i = 0; i < nt; i++) {
        if (pthread_create(&q4e_pf_threads[i], NULL, q4e_pf_worker, NULL)) {
            q4e_pf_nthreads = i;
            /* mark running so destroy() stops and joins the threads that
             * were already created instead of leaking them */
            q4e_pf_running = 1;
            q4e_pf_destroy();
            return 0;
        }
    }
    q4e_pf_running = 1;
    return 1;
}

/* ---- pool lifecycle ---- */
static void q4e_pool_destroy(void)
{
    q4e_pf_destroy();
    for (int l = 0; l < Q4E_MAX_LAYERS; l++) {
        free(q4e_pool[l].arena);
        free(q4e_pool[l].ent);
        free(q4e_pool[l].spec);
        memset(&q4e_pool[l], 0, sizeof(q4e_pool_layer));
    }
    free(q4e_pool_scratch);
    q4e_pool_scratch = NULL;
    q4e_pool_scratch_slot = 0;
    q4e_pool_on = 0;
}

/* (re)configure the pool: mb == 0 disables caching (the per-token read path).
 * Callable at runtime so the selftest can A/B pool sizes on one loaded model. */
void llm_q4e_pool_set(int mb, double evict_margin, int prewarm_depth)
{
    q4e_pool_destroy();
    memset(q4e_ghost, 0, sizeof(q4e_ghost));
    q4e_ghost_next = 0;
    memset(&q4e_pstats, 0, sizeof(q4e_pstats));
    q4e_pool_tick = 0;
    if (evict_margin >= 1.0)
        q4e_pool_evict_margin = evict_margin;
    q4e_pool_prewarm = prewarm_depth < 0 ? 0 : prewarm_depth;
    if (q4e_pool_prewarm > Q4E_MAX_USED * 8)
        q4e_pool_prewarm = Q4E_MAX_USED * 8;
    q4e_pool_decay = pow(0.5, 1.0 / q4e_pool_half_life);
    if (!is_q4e() || mb <= 0 || !gguf)
        return;
    uint64_t pool_bytes = (uint64_t)mb << 20;
    uint64_t want[Q4E_MAX_LAYERS], slotb[Q4E_MAX_LAYERS], sum = 0, maxslot = 0;
    int nl = cfg->n_layers;
    for (int l = 0; l < nl; l++) {
        uint64_t raw = q4e_exps[l][0].nbytes + q4e_exps[l][1].nbytes +
                       q4e_exps[l][2].nbytes;
        slotb[l] = (raw + Q4E_POOL_ALIGN - 1) / Q4E_POOL_ALIGN * Q4E_POOL_ALIGN;
        want[l] = (uint64_t)q4e_n_expert * raw;
        sum += want[l];
        if (slotb[l] > maxslot)
            maxslot = slotb[l];
    }
    if (sum == 0 || maxslot == 0)
        return;
    int any = 0;
    for (int l = 0; l < nl; l++) {
        if (want[l] == 0 || slotb[l] == 0)
            continue;
        uint64_t lb = (uint64_t)((double)pool_bytes * (double)want[l] /
                                 (double)sum);
        int ns = (int)(lb / slotb[l]);
        if (ns <= 0)
            continue;
        q4e_pool_layer *L = &q4e_pool[l];
        L->arena = malloc((size_t)ns * slotb[l]);
        L->ent = calloc((size_t)ns, sizeof(q4e_pool_entry));
        L->spec = calloc((size_t)q4e_n_expert, sizeof(float));
        if (!L->arena || !L->ent || !L->spec) {
            printf("llm: oom expert pool (layer %d)\n", l);
            q4e_pool_destroy();
            return;
        }
        L->slot_bytes = slotb[l];
        L->n_slots = ns;
        L->n_used = 0;
        L->reserve = q4e_pool_prewarm == 0 ? 0 :
                     (int)((double)ns * q4e_pool_reserve_frac);
        if (L->reserve >= ns)
            L->reserve = ns - 1;
        for (int s = 0; s < ns; s++)
            L->ent[s].expert = -1;
        any = 1;
    }
    if (!any)
        return;
    q4e_pool_scratch_slot = maxslot;
    q4e_pool_scratch = malloc((size_t)Q4E_MAX_USED * maxslot);
    if (!q4e_pool_scratch) {
        printf("llm: oom expert pool scratch\n");
        q4e_pool_destroy();
        return;
    }
    if (!q4e_pf_init()) {
        printf("llm: expert pool prefetch threads failed; pool off\n");
        q4e_pool_destroy();
        return;
    }
    q4e_pool_on = 1;
}

static void q4e_pool_init_env(void)
{
    const char *mb = getenv("LLM_EXPERT_POOL_MB");
    const char *em = getenv("LLM_EXPERT_EVICT_MARGIN");
    const char *pw = getenv("LLM_EXPERT_PREWARM");
    const char *rf = getenv("LLM_EXPERT_RESERVE");
    if (rf)
        q4e_pool_reserve_frac = atof(rf);
    llm_q4e_pool_set(mb ? atoi(mb) : 0, em ? atof(em) : 8.0,
                     pw ? atoi(pw) : 2);
    if (q4e_pool_on) {
        uint64_t bytes = 0;
        int slots = 0;
        for (int l = 0; l < cfg->n_layers; l++) {
            bytes += (uint64_t)q4e_pool[l].n_slots * q4e_pool[l].slot_bytes;
            slots += q4e_pool[l].n_slots;
        }
        printf("llm: expert pool %.2f GiB, %d slots of %d experts\n",
               (double)bytes / (1024.0 * 1024.0 * 1024.0), slots,
               cfg->n_layers * q4e_n_expert);
    }
}

void llm_q4e_pool_clear(void)
{
    if (!q4e_pool_on)
        return;
    q4e_pf_wait_all();
    q4e_pf_reap();
    for (int l = 0; l < Q4E_MAX_LAYERS; l++) {
        q4e_pool_layer *L = &q4e_pool[l];
        for (int s = 0; s < L->n_slots; s++) {
            L->ent[s].expert = -1; L->ent[s].ready = 0; L->ent[s].pins = 0;
            L->ent[s].speculative = 0; L->ent[s].used = 0; L->ent[s].hot = 0.0f;
        }
        L->n_used = 0;
    }
}

void llm_q4e_pool_reset_stats(void)
{
    memset(&q4e_pstats, 0, sizeof(q4e_pstats));
    for (int l = 0; l < Q4E_MAX_LAYERS; l++) {
        q4e_pool[l].hits = 0;
        q4e_pool[l].misses = 0;
    }
}

int llm_q4e_pool_enabled(void)
{
    return q4e_pool_on;
}

void llm_q4e_pool_stats(uint64_t *hits, uint64_t *misses, uint64_t *evictions,
                        uint64_t *rejected, uint64_t *inserts,
                        uint64_t *prewarm_hits, uint64_t *bytes_used,
                        uint64_t *bytes_cap)
{
    uint64_t bu = 0, bc = 0;
    for (int l = 0; l < Q4E_MAX_LAYERS; l++) {
        q4e_pool_layer *L = &q4e_pool[l];
        bu += (uint64_t)L->n_used * L->slot_bytes;
        bc += (uint64_t)L->n_slots * L->slot_bytes;
    }
    if (hits) *hits = q4e_pstats.hits;
    if (misses) *misses = q4e_pstats.misses;
    if (evictions) *evictions = q4e_pstats.evictions;
    if (rejected) *rejected = q4e_pstats.rejected;
    if (inserts) *inserts = q4e_pstats.inserts;
    if (prewarm_hits) *prewarm_hits = q4e_pstats.prewarm_hits;
    if (bytes_used) *bytes_used = bu;
    if (bytes_cap) *bytes_cap = bc;
}

/* ---- two-phase staging (q4o engine.cpp gather_begin / gather_end) ---- */
typedef struct {
    int layer, n, n_ready;
    int ids[Q4E_MAX_USED];            /* staging order (resident first) */
    float weights[Q4E_MAX_USED];
    const uint8_t *slots[Q4E_MAX_USED];
    int loading[Q4E_MAX_USED];        /* cold miss submitted to prefetch */
    int pooled[Q4E_MAX_USED];         /* slot lives in the pool (vs scratch) */
    int pinned[Q4E_MAX_USED];
    int reduce_order[Q4E_MAX_USED];   /* routing position -> staging index */
} q4e_gather;

static int q4e_gather_begin(int l, const q4e_sel *sel, q4e_gather *g,
                            const float *probs_in)
{
    int ne = q4e_n_expert, k = sel->n;
    g->layer = l; g->n = k; g->n_ready = 0;
    q4e_pf_reap();
    /* router distribution for observe + speculate.  probs_in (device-route
     * path) is a precomputed selection-only distribution -- the full softmax
     * never leaves the device, so the pool heuristics see the k renormalized
     * weights at the selected ids and 0 elsewhere (results stay bit-identical;
     * the pool is a transparent cache).  NULL (host-route path) recomputes the
     * full softmax from the read-back logits exactly as before. */
    const float *probs = probs_in;
    float *probs_buf = NULL;
    if (!probs) {
        probs_buf = malloc((size_t)ne * sizeof(float));
        if (!probs_buf) {
            printf("llm: oom pool probs\n");
            return 0;
        }
        float max = q4e_hlog[0];
        for (int i = 1; i < ne; i++)
            if (q4e_hlog[i] > max) max = q4e_hlog[i];
        double sum = 0.0;
        for (int i = 0; i < ne; i++) {
            probs_buf[i] = expf(q4e_hlog[i] - max);
            sum += probs_buf[i];
        }
        float inv = 1.0f / (float)sum;
        for (int i = 0; i < ne; i++)
            probs_buf[i] *= inv;
        probs = probs_buf;
    }
    q4e_pool_observe(l, sel->ids, sel->weights, k);
    int prewarm[Q4E_MAX_USED * 8];
    int npw = q4e_pool_speculate(l, probs, ne, sel->ids, k, prewarm);
    free(probs_buf);

    const uint8_t *slot_r[Q4E_MAX_USED];
    int hit[Q4E_MAX_USED], loading[Q4E_MAX_USED];
    int pooled[Q4E_MAX_USED], pinned[Q4E_MAX_USED];
    for (int i = 0; i < k; i++) {
        slot_r[i] = NULL; hit[i] = 0; loading[i] = 0;
        pooled[i] = 0; pinned[i] = 0;
        const void *p = q4e_pool_acquire(l, sel->ids[i]);
        if (p) {
            slot_r[i] = p; pinned[i] = 1; pooled[i] = 1; hit[i] = 1;
        }
    }
    for (int i = 0; i < k; i++) {
        if (hit[i])
            continue;
        int id = sel->ids[i];
        if (q4e_pool_contains(l, id)) {
            /* a speculative read is in flight: let it land, then acquire */
            q4e_pf_wait_all();
            q4e_pf_reap();
            const void *p = q4e_pool_acquire(l, id);
            if (p) {
                slot_r[i] = p; pinned[i] = 1; pooled[i] = 1; hit[i] = 1;
                continue;
            }
        }
        uint8_t *dst = q4e_pool_insert(l, id, 1);
        if (dst) {
            q4e_pf_submit(l, id, dst);
            loading[i] = 1; pooled[i] = 1; slot_r[i] = dst;
        } else {
            dst = q4e_pool_scratch + (uint64_t)i * q4e_pool_scratch_slot;
            q4e_pf_submit(l, id, dst);
            loading[i] = 1; pooled[i] = 0; slot_r[i] = dst;
        }
    }
    /* pre-warm queued behind the foreground reads */
    for (int i = 0; i < npw; i++) {
        uint8_t *dst = q4e_pool_insert(l, prewarm[i], 0);
        if (dst && !q4e_pf_submit_bg(l, prewarm[i], dst))
            q4e_pool_discard(l, prewarm[i]);
    }
    /* resident-first staging; reduce_order maps routing position -> slot */
    const uint8_t *slots[Q4E_MAX_USED];
    int pins[Q4E_MAX_USED];
    int at = 0;
    for (int pass = 0; pass < 2; pass++) {
        for (int i = 0; i < k; i++) {
            if (hit[i] != (pass == 0))
                continue;
            g->ids[at] = sel->ids[i];
            g->weights[at] = sel->weights[i];
            g->loading[at] = loading[i];
            g->pooled[at] = pooled[i];
            slots[at] = slot_r[i];
            pins[at] = pinned[i];
            g->reduce_order[i] = at;
            if (hit[i])
                g->n_ready++;
            at++;
        }
    }
    g->n = at;
    for (int i = 0; i < at; i++) {
        g->slots[i] = slots[i];
        g->pinned[i] = pins[i];
    }
    return 1;
}

static int q4e_gather_end(q4e_gather *g)
{
    if (q4e_pf_wait_idle()) {
        printf("llm: expert prefetch read failed (layer %d)\n", g->layer);
        return 0;
    }
    for (int s = 0; s < g->n; s++) {
        if (!g->loading[s] || !g->pooled[s])
            continue;
        q4e_pool_commit(g->layer, g->ids[s]);
        const void *p = q4e_pool_pin(g->layer, g->ids[s]);
        if (p) {
            g->slots[s] = p;
            g->pinned[s] = 1;
        }
    }
    return 1;
}

static void q4e_gather_release(q4e_gather *g)
{
    for (int s = 0; s < g->n; s++)
        if (g->pinned[s] && g->pooled[s])
            q4e_pool_release(g->layer, g->ids[s]);
}

/* one expert's gate/up -> silu_mul -> down over the QUANTIZED slot: the
 * [gate][up][down] bytes upload as-is (one HtoD), gate+up are contiguous
 * rows of one [2FF, E] i-quant matrix, down starts at gnb+unb.  The kernel
 * dequantizes on the fly; no F32 expansion anywhere. */
static int q4e_moe_expert_iq(int l, int e, const uint8_t *slot, int stage)
{
    iq_gemv_desc *d = q4e_iq_layer(l);
    int E_ = cfg->n_embd, FF = cfg->n_ff;
    uint64_t gnb = q4e_exps[l][0].nbytes, unb = q4e_exps[l][1].nbytes,
             dnb = q4e_exps[l][2].nbytes;
    const uint8_t *raw = slot;
    if (!raw) {
        /* pool OFF: gather the three GGUF slices into the pool slot layout */
        if (gguf_tensor_read(gguf, q4e_exps[l][0].ti, (uint64_t)e * gnb,
                             q4e_hraw, gnb) ||
            gguf_tensor_read(gguf, q4e_exps[l][1].ti, (uint64_t)e * unb,
                             q4e_hraw + gnb, unb) ||
            gguf_tensor_read(gguf, q4e_exps[l][2].ti, (uint64_t)e * dnb,
                             q4e_hraw + gnb + unb, dnb)) {
            printf("llm: expert read failed e%d (layer %d)\n", e, l);
            return 0;
        }
        raw = q4e_hraw;
    }
    CHECK(kuMemcpyHtoD(q4e_mq, raw, (size_t)(gnb + unb + dnb)));
    q4e_iq_gemv(d, q4e_mq, bx, q4e_mo, 2 * FF, E_);
    CHECK(kuMemcpyDtoH(q4e_ho, q4e_mo, (size_t)2 * FF * 4));
    for (int j = 0; j < FF; j++) {
        float v = q4e_ho[j];
        q4e_hh[j] = v / (1.0f + expf(-v)) * q4e_ho[FF + j];
    }
    CHECK(kuMemcpyHtoD(q4e_mh, q4e_hh, (size_t)FF * 4));
    q4e_iq_gemv(d, q4e_mq + gnb + unb, q4e_mh, q4e_md, E_, FF);
    CHECK(kuMemcpyDtoH(q4e_hd + (size_t)stage * E_, q4e_md, (size_t)E_ * 4));
    return 1;
}

/* one expert's gate/up -> silu_mul -> down, down output stored at staging
 * slot `stage`.  slot points at the cached quantized [gate][up][down] bytes,
 * or is NULL for the pool-OFF synchronous GGUF read path. */
static int q4e_moe_expert(int l, int e, const uint8_t *slot, int stage)
{
    int E_ = cfg->n_embd, FF = cfg->n_ff;
    if (q4e_mq && q4e_iq_layer(l) && !getenv("LLM_Q4E_IQ_GEMV_OFF"))
        return q4e_moe_expert_iq(l, e, slot, stage);
    uint64_t gnb = q4e_exps[l][0].nbytes, unb = q4e_exps[l][1].nbytes;
    const uint8_t *gsrc = slot;
    const uint8_t *usrc = slot ? slot + gnb : NULL;
    const uint8_t *dsrc = slot ? slot + gnb + unb : NULL;
    if (!q4e_expert_part(&q4e_exps[l][0], e, gsrc, q4e_hf,
                         (uint64_t)FF * E_) ||
        !q4e_expert_part(&q4e_exps[l][1], e, usrc,
                         q4e_hf + (size_t)FF * E_, (uint64_t)FF * E_))
        return 0;
    CHECK(kuMemcpyHtoD(q4e_mw, q4e_hf, (size_t)2 * FF * E_ * 4));
    q4e_f32_gemv(q4e_mw, bx, q4e_mo, 2 * FF, E_);
    CHECK(kuMemcpyDtoH(q4e_ho, q4e_mo, (size_t)2 * FF * 4));
    for (int j = 0; j < FF; j++) {
        float v = q4e_ho[j];
        q4e_hh[j] = v / (1.0f + expf(-v)) * q4e_ho[FF + j];
    }
    if (!q4e_expert_part(&q4e_exps[l][2], e, dsrc, q4e_hf,
                         (uint64_t)E_ * FF))
        return 0;
    CHECK(kuMemcpyHtoD(q4e_mw, q4e_hf, (size_t)E_ * FF * 4));
    CHECK(kuMemcpyHtoD(q4e_mh, q4e_hh, (size_t)FF * 4));
    q4e_f32_gemv(q4e_mw, q4e_mh, q4e_md, E_, FF);
    CHECK(kuMemcpyDtoH(q4e_hd + (size_t)stage * E_, q4e_md, (size_t)E_ * 4));
    return 1;
}

/* the FFN mixture over cur (bx on device): router top-k, the selected
 * experts' gate/up -> silu_mul -> down, the weighted sum and the shared
 * expert.  The result lands in bx2 for q4e_combine.  0 on a GGUF error.
 * With the pool on, experts are staged resident-first (device starts while
 * cold ones load) but the weighted sum stays in canonical ROUTING order via
 * reduce_order, so pool ON == OFF bit-identical. */
static int q4e_moe(int l)
{
    int E_ = cfg->n_embd, FSH = q4e_ff_sh;
    int ne = q4e_n_expert, k = q4e_n_used;
    q4e_sel sel;
    int reduce_order[Q4E_MAX_USED];
    /* router logits = ffn_gate_inp (F32, resident) . cur, left ON THE DEVICE.
     * The device router (route_topk) selects + renormalizes on device and we
     * read back only the k ids + k weights; the host softmax/top-k is the
     * fallback (kernel absent / out of range / LLM_Q4E_DEV_ROUTE_OFF=1). */
    w_gemv(&w_router[l], bx, q4e_ml, ne, E_);
    const float *pool_probs = NULL;
    if (q4e_dev_route(ne, k, &sel)) {
        /* the full softmax never leaves the device; give the pool heuristics
         * a selection-only distribution (weights at the chosen ids, 0 else)
         * so observe/speculate still run without an n_expert-logit readback.
         * Results are unchanged -- the pool is a transparent cache. */
        if (q4e_pool_on) {
            memset(q4e_hlog, 0, (size_t)ne * 4);
            for (int j = 0; j < k; j++)
                q4e_hlog[sel.ids[j]] = sel.weights[j];
            pool_probs = q4e_hlog;
        }
    } else {
        CHECK(kuMemcpyDtoH(q4e_hlog, q4e_ml, (size_t)ne * 4));
        q4e_route_topk(q4e_hlog, ne, k, &sel);
    }
    iq_gemv_desc *gd = q4e_iq_group_layer(l);
    uint64_t slotb = q4e_exps[l][0].nbytes + q4e_exps[l][1].nbytes +
                     q4e_exps[l][2].nbytes;
    if (q4e_pool_on) {
        q4e_gather g;
        if (!q4e_gather_begin(l, &sel, &g, pool_probs))
            return 0;
        if (gd) {
            /* one group dispatch needs every slot resident: wait out the
             * cold reads first, then stage all slots into one buffer and
             * one HtoD.  The per-expert path keeps the phase-A overlap
             * (LLM_Q4E_IQ_GROUP_OFF=1 restores it). */
            if (!q4e_gather_end(&g)) {
                q4e_gather_release(&g);
                return 0;
            }
            for (int s = 0; s < g.n; s++)
                memcpy(q4e_hrawg + (size_t)s * slotb, g.slots[s],
                       (size_t)slotb);
            CHECK(kuMemcpyHtoD(q4e_mqg, q4e_hrawg, (size_t)g.n * slotb));
            q4e_moe_group_iq(l, gd, g.n, 0);
        } else {
            /* phase A: resident experts, while the cold ones load */
            for (int s = 0; s < g.n_ready; s++) {
                if (!q4e_moe_expert(l, g.ids[s], g.slots[s], s)) {
                    q4e_gather_release(&g);
                    return 0;
                }
            }
            if (!q4e_gather_end(&g)) {
                q4e_gather_release(&g);
                return 0;
            }
            /* phase B: the cold experts, now resident */
            for (int s = g.n_ready; s < g.n; s++) {
                if (!q4e_moe_expert(l, g.ids[s], g.slots[s], s)) {
                    q4e_gather_release(&g);
                    return 0;
                }
            }
        }
        for (int i = 0; i < k; i++)
            reduce_order[i] = g.reduce_order[i];
        q4e_gather_release(&g);
    } else if (gd) {
        /* pool OFF: gather the selected experts' three GGUF slices into one
         * contiguous staging buffer (the pool slot layout), one HtoD, one
         * group dispatch pair; staging order == routing order here */
        for (int i = 0; i < k; i++) {
            reduce_order[i] = i;
            int e = sel.ids[i];
            uint8_t *dst = q4e_hrawg + (size_t)i * slotb;
            uint64_t gnb = q4e_exps[l][0].nbytes,
                     unb = q4e_exps[l][1].nbytes,
                     dnb = q4e_exps[l][2].nbytes;
            if (gguf_tensor_read(gguf, q4e_exps[l][0].ti, (uint64_t)e * gnb,
                                 dst, gnb) ||
                gguf_tensor_read(gguf, q4e_exps[l][1].ti, (uint64_t)e * unb,
                                 dst + gnb, unb) ||
                gguf_tensor_read(gguf, q4e_exps[l][2].ti, (uint64_t)e * dnb,
                                 dst + gnb + unb, dnb)) {
                printf("llm: expert read failed e%d (layer %d)\n", e, l);
                return 0;
            }
        }
        CHECK(kuMemcpyHtoD(q4e_mqg, q4e_hrawg, (size_t)k * slotb));
        q4e_moe_group_iq(l, gd, k, 0);
    } else {
        for (int i = 0; i < k; i++) {
            reduce_order[i] = i;
            if (!q4e_moe_expert(l, sel.ids[i], NULL, i))
                return 0;
        }
    }
    /* weighted_sum in canonical ROUTING order (encapsulation invariant):
     * out[c] = sum_i w[i] * d[reduce_order[i]*E+c] */
    for (int c = 0; c < E_; c++) {
        float acc = 0.0f;
        for (int i = 0; i < k; i++)
            acc += sel.weights[i] *
                   q4e_hd[(size_t)reduce_order[i] * E_ + c];
        q4e_hmoe[c] = acc;
    }
    /* shared expert (resident weights): gate/up -> silu_mul -> down, gated
     * by sigmoid(ffn_gate_inp_shexp . cur) (forward_reduce / gated_add) */
    w_gemv(&w_shexp_gate[l], bx, q4e_mo, FSH, E_);
    w_gemv(&w_shexp_up[l], bx, q4e_mo + (size_t)FSH * 4, FSH, E_);
    CHECK(kuMemcpyDtoH(q4e_ho, q4e_mo, (size_t)2 * FSH * 4));
    for (int j = 0; j < FSH; j++) {
        float v = q4e_ho[j];
        q4e_hh[j] = v / (1.0f + expf(-v)) * q4e_ho[FSH + j];
    }
    CHECK(kuMemcpyHtoD(q4e_mh, q4e_hh, (size_t)FSH * 4));
    w_gemv(&w_shexp_down[l], q4e_mh, q4e_md, E_, FSH);
    CHECK(kuMemcpyDtoH(q4e_ho, q4e_md, (size_t)E_ * 4));
    w_gemv(&w_shexp_ginp[l], bx, q4e_ml, 1, E_);
    CHECK(kuMemcpyDtoH(q4e_hlog, q4e_ml, 4));
    float g = 1.0f / (1.0f + expf(-q4e_hlog[0]));
    for (int c = 0; c < E_; c++)
        q4e_hmoe[c] += g * q4e_ho[c];
    CHECK(kuMemcpyHtoD(bx2, q4e_hmoe, (size_t)E_ * 4));
    return 1;
}

/* ---- QSA lightning indexer (stage 4, q4o attention.cpp host path) ----
 * The indexer key is stored RAW (no norm, no rope on the key itself).  When
 * a block accumulates kpool cells its pooled key is the mean of the raw
 * keys -> index_k_norm grouped RMSnorm -> rope at the block's FIRST member
 * position.  The query passes index_q_norm then rope at the token position;
 * score[p] = sum_h relu(q_h . pooled_p) * w with w = 1/sqrt(idx_dim)
 * pre-scaled.  Selection: the top n_top = min(n_pool, top_k/kpool) blocks
 * by score (ties -> lower index), the incomplete tail newest-first, and the
 * Q4E_RECENCY_BLOCKS newest blocks forced.  Host C float twins of q4o
 * ops.cpp rms_norm / rope_neox with the same FP operation order. */

static uint8_t *weight_host(weight *w);   /* double-reference host cache */

/* rms_norm (q4o ops.cpp): double sum of squares, float inv, x*inv*w */
static void q4e_idx_rms(const float *x, const float *w, float *y, int n,
                        float eps)
{
    double sum = 0.0;
    for (int i = 0; i < n; i++)
        sum += (double)x[i] * x[i];
    float inv = 1.0f / sqrtf((float)(sum / n) + eps);
    for (int i = 0; i < n; i++)
        y[i] = x[i] * inv * w[i];
}

/* partial NeoX rope (rope_neox with n_rot = rot): theta accumulates by
 * theta_scale exactly like the source; pairs (j, j + rot/2) */
static void q4e_idx_rope(float *x, int heads, int cols, int rot,
                         float base, int pos)
{
    int half = rot / 2;
    float theta_scale = powf(base, -2.0f / (float)rot);
    float theta = 1.0f;
    for (int j = 0; j < half; j++) {
        float c = cosf(theta * (float)pos), s = sinf(theta * (float)pos);
        for (int h = 0; h < heads; h++) {
            float *v = x + (size_t)h * cols;
            float x0 = v[j], x1 = v[j + half];
            v[j] = x0 * c - x1 * s;
            v[j + half] = x0 * s + x1 * c;
        }
        theta *= theta_scale;
    }
}

/* pool one block: mean of its kpool RAW keys -> index_k_norm -> rope at the
 * block's first position (attention.cpp pooling / idx_pool + idx_pool_rope) */
static void q4e_idx_pool(const float *raw, const float *kn, float *out,
                         int D, int kpool, int rot, float base, float eps,
                         int pos)
{
    for (int i = 0; i < D; i++) {
        float m = 0.0f;
        for (int j = 0; j < kpool; j++)
            m += raw[(size_t)j * D + i];
        out[i] = m / (float)kpool;
    }
    q4e_idx_rms(out, kn, out, D, eps);
    q4e_idx_rope(out, 1, D, rot, base, pos);
}

/* index_q_norm per head + rope at pos, then score every pooled block:
 * score[p] = sum_h relu(q_h . pooled_p) * w, w pre-scaled 1/sqrt(D).
 * qraw is the projected query (IH*D rows), qout receives the normed+roped
 * rows (may alias qraw).  This is the host FP order the idx_scores device
 * kernel matches bit-exactly. */
static void q4e_idx_score(const float *qraw, const float *qn, float *qout,
                          const float *pooled, float *scores,
                          int D, int IH, int rot, float base, float eps,
                          int pos, int n_pool)
{
    for (int h = 0; h < IH; h++)
        q4e_idx_rms(qraw + (size_t)h * D, qn, qout + (size_t)h * D, D, eps);
    q4e_idx_rope(qout, IH, D, rot, base, pos);
    float w_idx = 1.0f / sqrtf((float)D);
    for (int p = 0; p < n_pool; p++) {
        float acc = 0.0f;
        for (int h = 0; h < IH; h++) {
            const float *qh = qout + (size_t)h * D;
            const float *kp = pooled + (size_t)p * D;
            float dot = 0.0f;
            for (int i = 0; i < D; i++)
                dot += kp[i] * qh[i];
            acc += (dot > 0.0f ? dot : 0.0f) * w_idx;
        }
        scores[p] = acc;
    }
}

/* selection (attention.cpp): top n_top blocks by score (partial_sort by
 * score desc / index asc == repeated max with strict >, lowest index wins
 * ties), then the incomplete tail newest-first, then the newest
 * Q4E_RECENCY_BLOCKS blocks not already chosen.  cells receives the
 * expanded cell list in selection order; n_sel its length. */
static void q4e_idx_select(const float *scores, int n_pool, int kpool,
                           int top_k, int n_cells, int *cells, int *n_sel)
{
    int n_top = n_pool < top_k / kpool ? n_pool : top_k / kpool;
    uint8_t *taken = calloc((size_t)n_pool + 1, 1);
    if (!taken) {
        printf("llm: oom idx select\n");
        exit(1);
    }
    int n = 0;
    for (int i = 0; i < n_top; i++) {
        int best = -1;
        for (int p = 0; p < n_pool; p++) {
            if (taken[p])
                continue;
            if (best < 0 || scores[p] > scores[best])
                best = p;
        }
        taken[best] = 1;
        for (int j = 0; j < kpool; j++)
            cells[n++] = best * kpool + j;
    }
    int n_tail = n_cells % kpool;
    for (int j = 0; j < n_tail; j++)
        cells[n++] = n_cells - 1 - j;
    /* the tail only covers a block that has not filled yet: the newest
     * blocks always go in, an instruction at the end of a long prompt
     * spans several of them (kRecencyBlocks) */
    int keep = n_pool < Q4E_RECENCY_BLOCKS ? n_pool : Q4E_RECENCY_BLOCKS;
    for (int b = 0; b < keep; b++) {
        int blk = n_pool - 1 - b, chosen = 0;
        for (int i = 0; i < n_top && !chosen; i++)
            chosen = cells[i * kpool] == blk * kpool;
        if (!chosen)
            for (int j = 0; j < kpool; j++)
                cells[n++] = blk * kpool + j;
    }
    *n_sel = n;
    free(taken);
}

/* selftest hooks: the indexer selection and block pooling without a model */
void llm_q4e_idx_select(const float *scores, int n_pool, int kpool,
                        int top_k, int n_cells, int *cells, int *n_sel)
{
    if (kpool < 2 || n_pool < 0 || top_k < 1 ||
        n_cells < n_pool * kpool || n_cells >= (n_pool + 1) * kpool) {
        printf("llm: bad idx_select args (n_pool %d kpool %d top_k %d "
               "n_cells %d)\n", n_pool, kpool, top_k, n_cells);
        *n_sel = 0;
        return;
    }
    q4e_idx_select(scores, n_pool, kpool, top_k, n_cells, cells, n_sel);
}

void llm_q4e_idx_pool(const float *raw, const float *kn, float *out,
                      int idx_dim, int kpool, int pos, int rot,
                      float base, float eps)
{
    q4e_idx_pool(raw, kn, out, idx_dim, kpool, rot, base, eps, pos);
}

void llm_q4e_idx_scores(const float *q, const float *qn, float *qout,
                        const float *pooled, float *scores,
                        int idx_dim, int idx_heads, int pos, int n_pool,
                        int rot, float base, float eps)
{
    q4e_idx_score(q, qn, qout, pooled, scores, idx_dim, idx_heads, rot,
                  base, eps, pos, n_pool);
}

/* stage-9 device indexer: kernels present, scratch allocated, query within
 * the idx_scores IH*D cap, and the A/B knob clear */
static int q4e_idx_dev_ready(int l)
{
    return f_idx_pool && f_idx_scores && q4e_iraw && q4e_iqn && q4e_dscore &&
           q4e_dipool[l] && q4e_dkn[l] && q4e_dqn[l] &&
           q4e_idx_dim * q4e_idx_heads <= Q4E_IDX_MAX_Q &&
           !getenv("LLM_Q4E_IDX_DEV_OFF");
}

int llm_q4e_idx_dev_enabled(void)
{
    if (!is_q4e() || getenv("LLM_Q4E_IDX_DEV_OFF"))
        return 0;
    return f_idx_pool && f_idx_scores && q4e_iraw && q4e_iqn && q4e_dscore &&
           q4e_idx_dim * q4e_idx_heads <= Q4E_IDX_MAX_Q;
}

uint64_t llm_q4e_idx_dev_calls(void)
{
    return q4e_idx_dev_calls;
}

/* the indexer + cell-list GQA of one QSA layer at pos: the current token's
 * K/V row is already written, normed and roped in Kc/Vc.  Identity regime
 * (n_pool <= top_k/kpool): every cell is selected in ascending order, so
 * the dense k_gqa over pos+1 positions stays bit-identical to stage 1.
 * Past it: pool / score on the device when the idx_pool / idx_scores
 * kernels are present (stage 9, the host mirror stays complete so the
 * LLM_Q4E_IDX_DEV_OFF fallback can engage at any token), select on the
 * host, gather the chosen cells' K/V rows into the staging buffers in
 * selection order and run the same GQA over the compact list (n_sel > 2048
 * or hd > 128 fall to the kernel's legacy scalar path, the gemma
 * precedent).  Writes bao. */
static void q4e_idx_attend(int l, int pos, CUdeviceptr Kc, CUdeviceptr Vc)
{
    int E_ = cfg->n_embd, D = q4e_idx_dim, IH = q4e_idx_heads;
    int kpool = q4e_kpool[l], KD = cfg->n_head_kv * cfg->head_dim;
    int n_cells = pos + 1, n_pool = n_cells / kpool;
    int dev = q4e_idx_dev_ready(l);
    if (getenv("LLM_Q4E_IDX_OFF")) {
        /* A/B knob: the dense identity path, no indexer at all */
        k_gqa(bq, Kc, Vc, bao, pos + 1);
        return;
    }
    /* raw indexer key: projected and stored RAW into the ring */
    w_gemv(&w_idx_k[l], bx, q4e_ik, D, E_);
    CHECK(kuMemcpyDtoH(q4e_hik, q4e_ik, (size_t)D * 4));
    float *ring = q4e_iring[l];
    memcpy(ring + (size_t)(pos % (2 * kpool)) * D, q4e_hik, (size_t)D * 4);
    if (n_cells % kpool == 0) {
        /* this token completes block n_pool-1: pool its kpool raw keys */
        int p = n_pool - 1;
        const float *raw = ring + (size_t)((p * kpool) % (2 * kpool)) * D;
        if (dev) {
            /* device pooling (idx_pool): stage the block's raw rows, repair
             * the device pooled prefix if host pooling ran meanwhile, pool
             * block p and read it back so the host mirror stays complete */
            CHECK(kuMemcpyHtoD(q4e_iraw, raw, (size_t)kpool * D * 4));
            if (q4e_dipool_n[l] < p)
                CHECK(kuMemcpyHtoD(q4e_dipool[l] +
                                   (size_t)q4e_dipool_n[l] * D * 4,
                                   q4e_ipool[l] + (size_t)q4e_dipool_n[l] * D,
                                   (size_t)(p - q4e_dipool_n[l]) * D * 4));
            int rot = q35_rot, one = 1;
            float base = cfg->rope_theta, eps = cfg->rms_eps;
            void *pa[10] = { &q4e_iraw, &q4e_dkn[l], &q4e_dipool[l],
                             &D, &kpool, &rot, &p, &one, &base, &eps };
            prof_cat = P_ELT;
            launch1d(f_idx_pool, 1, 1, pa);
            CHECK(kuMemcpyDtoH(q4e_ipool[l] + (size_t)p * D,
                               q4e_dipool[l] + (size_t)p * D, (size_t)D * 4));
            q4e_dipool_n[l] = p + 1;
            q4e_idx_dev_calls++;
        } else {
            q4e_idx_pool(raw, (const float *)weight_host(&w_idx_kn[l]),
                         q4e_ipool[l] + (size_t)p * D, D, kpool, q35_rot,
                         cfg->rope_theta, cfg->rms_eps, p * kpool);
            if (q4e_dipool_n[l] > p)
                q4e_dipool_n[l] = p;   /* device block p is now stale */
        }
    }
    if (n_pool <= q4e_idx_topk / kpool) {
        /* identity: all cells ascending, the dense path unchanged */
        k_gqa(bq, Kc, Vc, bao, pos + 1);
        return;
    }
    /* indexer query: per-head index_q_norm then rope at this position, then
     * score every pooled block.  The device path (idx_scores) reads back
     * only the n_pool scores; selection stays host (small). */
    w_gemv(&w_idx_q[l], bx, q4e_iq, D * IH, E_);
    if (dev) {
        if (q4e_dipool_n[l] < n_pool) {
            CHECK(kuMemcpyHtoD(q4e_dipool[l] + (size_t)q4e_dipool_n[l] * D * 4,
                               q4e_ipool[l] + (size_t)q4e_dipool_n[l] * D,
                               (size_t)(n_pool - q4e_dipool_n[l]) * D * 4));
            q4e_dipool_n[l] = n_pool;
        }
        int rot = q35_rot;
        float base = cfg->rope_theta, eps = cfg->rms_eps;
        float w = 1.0f / sqrtf((float)D);
        void *pa[13] = { &q4e_iq, &q4e_dqn[l], &q4e_iqn, &q4e_dipool[l],
                         &q4e_dscore, &D, &IH, &rot, &pos, &n_pool,
                         &base, &eps, &w };
        prof_cat = P_GQA;
        launch1d(f_idx_scores, 32, 32, pa);
        CHECK(kuMemcpyDtoH(q4e_hscore, q4e_dscore, (size_t)n_pool * 4));
        q4e_idx_dev_calls++;
    } else {
        CHECK(kuMemcpyDtoH(q4e_hiq, q4e_iq, (size_t)D * IH * 4));
        q4e_idx_score(q4e_hiq, (const float *)weight_host(&w_idx_qn[l]),
                      q4e_hiq, q4e_ipool[l], q4e_hscore, D, IH, q35_rot,
                      cfg->rope_theta, cfg->rms_eps, pos, n_pool);
    }
    int n_sel = 0;
    q4e_idx_select(q4e_hscore, n_pool, kpool, q4e_idx_topk, n_cells,
                   q4e_hcells, &n_sel);
    /* gather the selected cells' K/V rows in selection order: the GQA
     * kernel reads them as one compact cache of n_sel positions */
    for (int i = 0; i < n_sel; i++) {
        size_t off = (size_t)q4e_hcells[i] * KD * 4;
        CHECK(kuMemcpyDtoD(q4e_gK + (size_t)i * KD * 4, Kc + off,
                           (size_t)KD * 4));
        CHECK(kuMemcpyDtoD(q4e_gV + (size_t)i * KD * 4, Vc + off,
                           (size_t)KD * 4));
    }
    k_gqa(bq, q4e_gK, q4e_gV, bao, n_sel);
}

/* ---- PLE n-gram path (stage 6, q4o ple.cpp) ----
 * ple_context: ctx[0] is the token itself, ctx[s] the token s positions
 * back; an EOS in the window or a missing predecessor (-1) cuts the context
 * and reads as EOS from there on (the token's own EOS does not cut).
 * ple_rows: per n-gram length n = 2..ngram_size the uint64 multiply/xor mix
 * (wrapping exactly like the source) picks heads_per_ngram rows:
 * row = mixed % head_vocab[h] + head_offsets[h], bigram heads first. */

static void q4e_ple_context(int ngram, int eos, const int32_t *hist,
                            uint32_t *ctx)
{
    ctx[0] = (uint32_t)hist[0];
    int cut = 0;
    for (int s = 1; s < ngram; s++) {
        int32_t t = cut ? -1 : hist[s];
        cut = cut || t < 0 || (uint32_t)t == (uint32_t)eos;
        ctx[s] = cut ? (uint32_t)eos : (uint32_t)t;
    }
}

static void q4e_ple_rows(int ngram, int hpn, const uint64_t *mult,
                         const uint64_t *hoff, const uint64_t *hvoc,
                         const uint32_t *ctx, uint32_t *rows)
{
    for (int n = 2; n <= ngram; n++) {
        uint64_t mixed = (uint64_t)ctx[0] * mult[0];
        for (int j = 1; j < n; j++)
            mixed ^= (uint64_t)ctx[j] * mult[j];
        int base = (n - 2) * hpn;
        for (int g = 0; g < hpn; g++) {
            int h = base + g;
            rows[h] = (uint32_t)(mixed % hvoc[h] + hoff[h]);
        }
    }
}

/* dilated depthwise conv + SiLU over the shared window (PleLayer::forward):
 * out[c] = silu(sum_k w[c*K+k] * x_c(t - (K-1-k)*dil)), the newest input is
 * normed[c]; the window then shifts one column left and appends normed[c].
 * win is [chans][(K-1)*dil], oldest column first. */
static void q4e_ple_conv_step(const float *cw, const float *normed,
                              float *win, int chans, int K, int dil,
                              float *out)
{
    int hist = (K - 1) * dil;
    for (int c = 0; c < chans; c++) {
        const float *w = cw + (size_t)c * K;
        const float *wn = win + (size_t)c * hist;
        float sum = 0.0f;
        for (int k = 0; k < K; k++) {
            int j = hist - (K - 1 - k) * dil;
            sum += w[k] * (j == hist ? normed[c] : wn[j]);
        }
        out[c] = sum / (1.0f + expf(-sum));
    }
    for (int c = 0; c < chans; c++) {
        float *wn = win + (size_t)c * hist;
        for (int j = 0; j + 1 < hist; j++)
            wn[j] = wn[j + 1];
        wn[hist - 1] = normed[c];
    }
}

/* selftest hooks: the n-gram context / row hash and the dilated conv
 * without a loaded model */
void llm_q4e_ple_context(int ngram, int eos, const int32_t *hist,
                         uint32_t *ctx)
{
    if (ngram < 2 || ngram > Q4E_MAX_NGRAM) {
        printf("llm: bad ple_context ngram %d\n", ngram);
        return;
    }
    q4e_ple_context(ngram, eos, hist, ctx);
}

void llm_q4e_ple_rows(int ngram, int hpn, const uint64_t *mult,
                      const uint64_t *hoff, const uint64_t *hvoc,
                      const uint32_t *ctx, uint32_t *rows)
{
    if (ngram < 2 || ngram > Q4E_MAX_NGRAM || hpn < 1 ||
        (ngram - 1) * hpn > Q4E_MAX_HEADS) {
        printf("llm: bad ple_rows args (ngram %d hpn %d)\n", ngram, hpn);
        return;
    }
    q4e_ple_rows(ngram, hpn, mult, hoff, hvoc, ctx, rows);
}

void llm_q4e_ple_conv(const float *cw, const float *normed, float *win,
                      int chans, int K, int dil, float *out)
{
    if (chans < 1 || K < 2 || dil < 1) {
        printf("llm: bad ple_conv args (chans %d K %d dil %d)\n",
               chans, K, dil);
        return;
    }
    q4e_ple_conv_step(cw, normed, win, chans, K, dil, out);
}

/* position 0 starts a sequence: zero the shared conv window, forget the
 * token history (q4o Engine::reset) */
static void q4e_ple_reset(void)
{
    if (!q4e_ple_ngram)
        return;
    size_t hist = (size_t)(q4e_ple_conv - 1) * q4e_ple_ngram;
    memset(q4e_ple_convst, 0, (size_t)q4e_hc * cfg->n_embd * hist * 4);
    for (int s = 0; s < q4e_ple_ngram; s++)
        q4e_ple_hist[s] = -1;
}

/* the conv kernel rows (K x HCD) as F32: resident file bytes, dequantized
 * per call when quantized (q4o dequantizes once at construction; this is
 * the correctness path) */
static int q4e_ple_convw(int l, float *dst)
{
    const uint8_t *b = weight_host(&w_ple_conv[l]);
    uint64_t n = (uint64_t)q4e_ple_conv * q4e_hc * cfg->n_embd;
    if (w_ple_conv[l].ti->type == GGML_TYPE_F32) {
        memcpy(dst, b, (size_t)n * 4);
        return 1;
    }
    if (ggml_dequantize(w_ple_conv[l].ti->type, b, dst, n)) {
        printf("llm: PLE conv dequant failed blk.%d (%s)\n", l,
               ggml_type_name(w_ple_conv[l].ti->type));
        return 0;
    }
    return 1;
}

/* one PLE layer over the host residual mirror q4e_hres (q4o
 * PleLayer::forward): gather the n-gram rows from the table (main GGUF or
 * external shard), dequantize, key/value GEMV on the resident weights,
 * per-stream gate g = sigmoid(sign(s)*sqrt(max(|s|,1e-6))) with
 * s = dot(kn,qn)/sqrt(E), then hidden += value*g + SiLU(dilated conv(norm(
 * value*g))).  The conv window is shared by every PLE layer (q4o's single
 * PleState).  Host C float twins of q4o ops.cpp with the same FP order.
 * 0 on a GGUF read / dequant error. */
static int q4e_ple_forward(int l)
{
    int E_ = cfg->n_embd, hc = q4e_hc, HCD = hc * E_;
    int hd = q4e_ple_dim, nh = q4e_ple_nheads;
    int K = q4e_ple_conv, dil = q4e_ple_ngram;
    uint32_t bs = ggml_block_size(w_ple_emb.ti->type);
    uint32_t tsz = ggml_type_size(w_ple_emb.ti->type);
    uint64_t rb = (uint64_t)hd / bs * tsz;
    q4e_ple_context(q4e_ple_ngram, q4e_ple_eos, q4e_ple_hist, q4e_ple_ctx);
    q4e_ple_rows(q4e_ple_ngram, q4e_ple_hpn, q4e_ple_mult, q4e_ple_hoff,
                 q4e_ple_hvocab, q4e_ple_ctx, q4e_ple_rowidx);
    /* one row per head, gathered straight from the table and dequantized
     * into the n_heads * head_dim = E input vector */
    for (int h = 0; h < nh; h++) {
        if (gguf_tensor_read(gguf_ple, w_ple_emb.ti,
                             (uint64_t)q4e_ple_rowidx[h] * rb,
                             q4e_ple_raw, rb)) {
            printf("llm: PLE row read failed (%u)\n", q4e_ple_rowidx[h]);
            return 0;
        }
        float *dst = q4e_ple_embf + (size_t)h * hd;
        if (w_ple_emb.ti->type == GGML_TYPE_F32) {
            memcpy(dst, q4e_ple_raw, (size_t)hd * 4);
        } else if (ggml_dequantize(w_ple_emb.ti->type, q4e_ple_raw, dst, hd)) {
            printf("llm: PLE row dequant failed (%s)\n",
                   ggml_type_name(w_ple_emb.ti->type));
            return 0;
        }
    }
    CHECK(kuMemcpyHtoD(q4e_ple_dx, q4e_ple_embf, (size_t)E_ * 4));
    w_gemv(&w_ple_key[l], q4e_ple_dx, q4e_ple_kd, HCD, E_);
    w_gemv(&w_ple_value[l], q4e_ple_dx, q4e_ple_vd, E_, E_);
    CHECK(kuMemcpyDtoH(q4e_ple_kh, q4e_ple_kd, (size_t)HCD * 4));
    CHECK(kuMemcpyDtoH(q4e_ple_vh, q4e_ple_vd, (size_t)E_ * 4));
    /* per-stream rmsnorm of the key and of the residual (the query) */
    const float *nk = (const float *)weight_host(&w_ple_nk[l]);
    const float *nq = (const float *)weight_host(&w_ple_nq[l]);
    const float *nc = (const float *)weight_host(&w_ple_nc[l]);
    for (int c = 0; c < hc; c++) {
        size_t o = (size_t)c * E_;
        q4e_idx_rms(q4e_ple_kh + o, nk + o, q4e_ple_kn + o, E_,
                    cfg->rms_eps);
        q4e_idx_rms(q4e_hres + o, nq + o, q4e_ple_qn + o, E_,
                    cfg->rms_eps);
    }
    /* the per-stream gate: double dot, float scale / magnitude / sigmoid */
    float inv_sqrt = 1.0f / sqrtf((float)E_);
    for (int c = 0; c < hc; c++) {
        double acc = 0.0;
        for (int i = 0; i < E_; i++)
            acc += (double)q4e_ple_kn[(size_t)c * E_ + i] *
                   q4e_ple_qn[(size_t)c * E_ + i];
        float sc = (float)acc * inv_sqrt;
        float mag = sqrtf(fabsf(sc) > 1e-6f ? fabsf(sc) : 1e-6f);
        float g = q4e_sigmoid(sc < 0.0f ? -mag : (sc > 0.0f ? mag : 0.0f));
        for (int i = 0; i < E_; i++)
            q4e_ple_g[(size_t)c * E_ + i] = q4e_ple_vh[i] * g;
    }
    for (int c = 0; c < hc; c++) {
        size_t o = (size_t)c * E_;
        q4e_idx_rms(q4e_ple_g + o, nc + o, q4e_ple_n + o, E_,
                    cfg->rms_eps);
    }
    if (!q4e_ple_convw(l, q4e_ple_cw))
        return 0;
    q4e_ple_conv_step(q4e_ple_cw, q4e_ple_n, q4e_ple_convst, HCD, K, dil,
                      q4e_ple_co);
    for (int i = 0; i < HCD; i++)
        q4e_hres[i] += q4e_ple_g[i] + q4e_ple_co[i];
    return 1;
}

/* layer l at position pos over the wide residual in q4e_res:
 *   hc_attn mix -> (delta net | QSA attention) -> combine
 *   hc_ffn mix  -> MoE mixture -> combine */
static void q4e_layer(int l, int pos)
{
    int E_ = cfg->n_embd;
    int nh = cfg->n_head, nkv = cfg->n_head_kv, hd = cfg->head_dim;
    int QD = nh * hd, KD = nkv * hd;
    int S = q35_S, Hv = q35_hv, K = q35_conv_k;
    int C = (2 * q35_hk + Hv) * S, VD = Hv * S;
    float inj[Q4E_MAX_HC];
    /* PLE over the residual before the hc_attn mix (q4o engine.cpp): the
     * wide stream comes back to the host, the n-gram path updates it in
     * place, and it goes straight up again */
    if (q4e_ple_ngram && q4e_ple_layer[l] && !getenv("LLM_Q4E_PLE_OFF")) {
        int HCD = q4e_hc * E_;
        CHECK(kuMemcpyDtoH(q4e_hres, q4e_res, (size_t)HCD * 4));
        if (!q4e_ple_forward(l))
            exit(1);
        CHECK(kuMemcpyHtoD(q4e_res, q4e_hres, (size_t)HCD * 4));
    }
    q4e_mix(&w_hc_attn_norm[l], &w_hc_attn_down[l], &w_hc_attn_up[l], 1, inj);
    if (q4e_rec[l]) {
        /* gated delta net, the q35 kernels on the fused qkvz / beta-alpha
         * row slices; z (the gate) is not convolved */
        int r = q4e_slot[l];
        CUdeviceptr cst = q35_conv + (size_t)r * q35_conv_floats() * 4;
        CUdeviceptr sst = q35_ssm + (size_t)r * q35_ssm_floats() * 4;
        w_gemv(&w_ssm_qkv[l], bx, bc35, C, E_);
        w_gemv(&w_ssm_z[l], bx, bz35, VD, E_);
        w_gemv(&w_ssm_beta[l], bx, bbe35, Hv, E_);
        w_gemv(&w_ssm_alpha[l], bx, bal35, Hv, E_);
        k_ssm_conv(bc35, cst, w_ssm_conv[l].ptr, bc35, 0, 1, C, K);
        k_gdn(bc35, bal35, bbe35, w_ssm_dt[l].ptr, w_ssm_a[l].ptr, sst,
              bo35, 0, 1);
        k_rms(bo35, w_ssm_norm[l].ptr, bo35, Hv, S);
        k_silu_mul(bz35, bo35, bo35, VD);
        w_gemv(&w_ssm_out[l], bo35, bx2, E_, VD);
    } else {
        /* QSA full attention: q/gate regrouped at upload, q/k rmsnorm,
         * partial NeoX rope, the lightning indexer's cell-list GQA (dense
         * in its identity regime), output gate sigmoid, o projection */
        CUdeviceptr Kc = dK + (size_t)q4e_slot[l] * kv_layer_stride() * 4;
        CUdeviceptr Vc = dV + (size_t)q4e_slot[l] * kv_layer_stride() * 4;
        CUdeviceptr kt = Kc + (size_t)pos * KD * 4;
        CUdeviceptr vt = Vc + (size_t)pos * KD * 4;
        w_gemv(&w_q[l], bx, bq, QD, E_);
        w_gemv(&w_qg[l], bx, bqg35, QD, E_);
        w_gemv(&w_k[l], bx, kt, KD, E_);
        w_gemv(&w_v[l], bx, vt, KD, E_);
        k_rms(bq, w_q_norm[l].ptr, bq, nh, hd);
        k_rms(kt, w_k_norm[l].ptr, kt, nkv, hd);
        k_rope_part(bq, nh, nh, pos);
        k_rope_part(kt, nkv, nkv, pos);
        q4e_idx_attend(l, pos, Kc, Vc);
        k_sigmoid_mul(bao, bqg35, bao, QD);
        w_gemv(&w_o[l], bao, bx2, E_, QD);
    }
    q4e_combine(inj);
    q4e_mix(&w_hc_ffn_norm[l], &w_hc_ffn_down[l], &w_hc_ffn_up[l], 1, inj);
    /* MoE mixture: router top-k over ffn_gate_inp, the routed experts
     * (q4e_exps ranges, read per token) and the shared expert */
    if (!q4e_moe(l))
        exit(1);
    q4e_combine(inj);
}

/* T tokens at positions pos0..pos0+T-1, one at a time (the delta layers
 * carry their recurrent state across tokens; position 0 resets it).  out
 * receives the argmax of each token's logits, logitsN the T logits rows. */
static void q4e_forward(const int *toks, int T, int pos0, int *out,
                        float *logitsN)
{
    int E_ = cfg->n_embd, nv = cfg->n_vocab, hc = q4e_hc;
    if (pos0 == 0) {
        q35_reset();
        q4e_ple_reset();
        llm_q4e_pool_clear();
    }
    for (int t = 0; t < T; t++) {
        emb_row(toks[t], bx);
        for (int c = 0; c < hc; c++)
            CHECK(kuMemcpyDtoD(q4e_res + (size_t)c * E_ * 4, bx,
                               (size_t)E_ * 4));
        /* the n-gram history advances once per token, before the layers */
        if (q4e_ple_ngram) {
            for (int s = q4e_ple_ngram - 1; s > 0; s--)
                q4e_ple_hist[s] = q4e_ple_hist[s - 1];
            q4e_ple_hist[0] = toks[t];
        }
        for (int l = 0; l < cfg->n_layers; l++)
            q4e_layer(l, pos0 + t);
        if (out || logitsN) {
            /* output head: the output_hc mixer (no inject) then the LM head */
            q4e_mix(&w_ohc_norm, &w_ohc_down, &w_ohc_up, 0, NULL);
            const weight *head = w_output.ti ? &w_output : &w_emb;
            w_gemv(head, bx, bl + (size_t)t * nv * 4, nv, E_);
        }
        if (q4e_pool_on)
            q4e_pool_tick++;   /* hotness clock, once per decoded token */
    }
    /* drain pre-warm so the next step / double ref starts with no workers
     * in flight (the bytes stay cached for the next token's hits) */
    if (q4e_pool_on) {
        q4e_pf_wait_all();
        q4e_pf_reap();
    }
    if (logitsN)
        CHECK(kuMemcpyDtoH(logitsN, bl, (size_t)T * nv * 4));
    if (out)
        for (int t = 0; t < T; t++)
            out[t] = q35_argmax(bl + (size_t)t * nv * 4, nv);
}

static void step4e(int tok, int pos, float *logits)
{
    int greedy = gpu_greedy && logits != NULL;
    q4e_forward(&tok, 1, pos, greedy ? &greedy_tok : NULL,
                greedy ? NULL : logits);
}

/* T tokens from position 0, logits of the last one */
static void forward_batch4e(const int *toks, int T, float *logits)
{
    if (T > 1)
        q4e_forward(toks, T - 1, 0, NULL, NULL);
    q4e_forward(toks + T - 1, 1, T - 1, NULL, logits);
}

/* T tokens through one weight read.  KV lands at pos0..pos0+T-1; the device
 * argmax of each column's logits goes to out[0..T-1].  The graph follows
 * step(): each residual add rides with the norm that consumes it. */
static void stepT(const int *toks, int T, int pos0, int *out, float *logitsN,
                 int want_head)
{
    if (is_g4()) {
        step4T(toks, T, pos0, out, logitsN);
        return;
    }
    if (is_q35()) {
        /* a verifying step (want_head): keep the states q35_keep may roll
         * back to; a prefill chunk needs no snapshots and may exceed
         * Q35_VERIFY_T tokens */
        q35_forward(toks, T, pos0, out, logitsN, want_head);
        return;
    }
    if (is_q4e()) {
        /* per-token graph: a multi-token step is bit-identical to single
         * steps; no rollback snapshots yet (spec decode stays off) */
        q4e_forward(toks, T, pos0, out, logitsN);
        return;
    }
    int E_ = cfg->n_embd, FF = cfg->n_ff;
    int QD = cfg->n_head * cfg->head_dim, KD = cfg->n_head_kv * cfg->head_dim;
    for (int t = 0; t < T; t++)
        emb_row(toks[t], bx + (size_t)t * E_ * 4);
    if (ad->embd_scale) {
        /* d_escale holds one row: scaling T*E_ at once would read past it */
        for (int t = 0; t < T; t++) {
            CUdeviceptr r = bx + (size_t)t * E_ * 4;
            k_mul(r, d_escale, r, E_);
        }
    }
    k_rms(bx, w_attn_norm[0].ptr, bxn, T, E_);
    for (int l = 0; l < cfg->n_layers; l++) {
        CUdeviceptr bk = dK + ((size_t)l * kv_layer_stride() +
                               (size_t)pos0 * KD) * 4;
        CUdeviceptr bv = dV + ((size_t)l * kv_layer_stride() +
                               (size_t)pos0 * KD) * 4;
        if (ad->fused_qkv) {
            /* one packed weight: each column holds its q, k, v in a row */
            w_gemvN(&w_qkv[l], bxn, bqkv, QD + 2 * KD, E_, T);
            int R = QD + 2 * KD;
            for (int t = 0; t < T; t++) {
                CUdeviceptr src = bqkv + (size_t)t * R * 4;
                CHECK(kuMemcpyDtoD(bq + (size_t)t * QD * 4, src,
                                   (size_t)QD * 4));
                CHECK(kuMemcpyDtoD(bk + (size_t)t * KD * 4,
                                   src + (size_t)QD * 4, (size_t)KD * 4));
                CHECK(kuMemcpyDtoD(bv + (size_t)t * KD * 4,
                                   src + (size_t)(QD + KD) * 4,
                                   (size_t)KD * 4));
            }
        } else {
            /* k/v are produced straight into their two KV-cache slots */
            const weight *wq[3] = { &w_q[l], &w_k[l], &w_v[l] };
            CUdeviceptr yq[3] = { bq, bk, bv };
            int nq[3] = { QD, KD, KD };
            if (T == 2)
                w_gemv2_qkv(wq, yq, nq, bxn, E_);
            else
                for (int t = 0; t < 3; t++)
                    w_gemvN(wq[t], bxn, yq[t], nq[t], E_, T);
        }
        if (ad->qkv_bias) {
            for (int t = 0; t < T; t++) {
                k_add(bq + (size_t)t * QD * 4, w_qb[l].ptr,
                      bq + (size_t)t * QD * 4, QD);
                k_add(bk + (size_t)t * KD * 4, w_kb[l].ptr,
                      bk + (size_t)t * KD * 4, KD);
                k_add(bv + (size_t)t * KD * 4, w_vb[l].ptr,
                      bv + (size_t)t * KD * 4, KD);
            }
        }
        if (ad->qk_norm) {
            k_rms(bq, w_q_norm[l].ptr, bq, T * cfg->n_head, cfg->head_dim);
            k_rms(bk, w_k_norm[l].ptr, bk, T * cfg->n_head_kv, cfg->head_dim);
        }
        k_rope_qk_rows(bq, bk, T, pos0);
        k_gqa_rows(bq, dK + (size_t)l * kv_layer_stride() * 4,
                   dV + (size_t)l * kv_layer_stride() * 4, bao, T, pos0);
    w_gemvN(&w_o[l], bao, bx2, E_, QD, T);
        if (ad->post_norms)
            k_rms(bx2, w_attn_post_norm[l].ptr, bx2, T, E_);
        k_add_rms_rows(bx, bx2, bxm, w_ffn_norm[l].ptr, bxn2, T, E_);
        if (ad->fused_gate_up) {
            w_gemvN(&w_gate_up[l], bxn2, bgu, 2 * FF, E_, T);
            for (int t = 0; t < T; t++) {
                CUdeviceptr gx = bgu + (size_t)t * 2 * FF * 4;
                k_silu_mul(gx, gx + (size_t)FF * 4,
                           bh + (size_t)t * FF * 4, FF);
            }
        } else {
            w_gemvN(&w_gate[l], bxn2, bg, FF, E_, T);
            w_gemvN(&w_up[l], bxn2, bu, FF, E_, T);
            k_silu_mul(bg, bu, bh, T * FF);
        }
    w_gemvN(&w_down[l], bh, bf, E_, FF, T);
        if (ad->post_norms)
            k_rms(bf, w_ffn_post_norm[l].ptr, bf, T, E_);
        const weight *nn = l + 1 < cfg->n_layers ? &w_attn_norm[l + 1]
                                                 : &w_out_norm;
        k_add_rms_rows(bxm, bf, bx, nn->ptr, bxn, T, E_);
    }
    /* a prefill batch that is not the prompt's last token only fills the KV
     * cache: the output projection and the read-back are skipped, exactly as
     * step(tok, pos, NULL) does for a single token */
    if (!want_head)
        return;
    const weight *head = w_output.ti ? &w_output : &w_emb;
    w_gemvN(head, bxn, bl, cfg->n_vocab, E_, T);
    int nv = cfg->n_vocab;
    if (logitsN) {
        CHECK(kuMemcpyDtoH(logitsN, bl, (size_t)T * nv * 4));
        for (int t = 0; t < T; t++)
            post_final_softcap(logitsN + (size_t)t * nv);
        return;
    }
    for (int t = 0; t < T; t++)
        launch_argmax(bl + (size_t)t * nv * 4, nv,
                      d_greedy2 + (size_t)t * greedy_row_bytes());
    argmax_read_rows(d_greedy2, T, out);
}
static void step2(int tokA, int tokB, int pos0, int *out, float *logits2)
{
    int toks[2] = { tokA, tokB };
    stepT(toks, 2, pos0, out, logits2, 1);
}

/* Prompt-lookup draft: the token that followed the longest earlier copy of
 * the current suffix.  A multi-token step costs more than a single step, so a
 * proposal has to be right often enough to pay; the source reviews its record
 * every 8 proposals and asks for a longer match when too few were right.
 * The number of drafts is capped by the match length (best - 1): a weak
 * two-token match proposes one draft (the cheaper two-token verify), a longer
 * match proposes more.  This keeps the cost of a likely-wrong draft low. */
int llm_draft_lookup(void *user, const int *hist, int n, int *toks, int max_toks)
{
    llm_lookup *s = user;
    if (s->min_len < 2)
        s->min_len = 2;
    if (s->at > 0 && s->at < n) {
        s->tries++;
        s->hits += hist[s->at] == s->tok;
        if (s->tries >= 8) {
            if (s->hits * 3 < s->tries && s->min_len < LLM_LOOKUP_MAX)
                s->min_len++;
            s->tries = s->hits = 0;
        }
    }
    s->at = 0;
    int best = 0, at = -1;
    for (int i = n - 2; i >= s->min_len - 1; i--) {
        int len = 0;
        while (len < LLM_LOOKUP_MAX && len <= i &&
               hist[i - len] == hist[n - 1 - len])
            len++;
        if (len > best) {
            best = len;
            at = i + 1;
            if (len == LLM_LOOKUP_MAX)
                break;
        }
    }
    if (best < s->min_len)
        return 0;
    int cap = best - 1;
    if (cap > max_toks)
        cap = max_toks;
    int m = 0;
    while (m < cap && at + m < n)
        toks[m] = hist[at + m], m++;
    s->at = n;
    s->tok = toks[0];
    return m;
}

static void forward_batch(const int *toks, int T, float *logits)
{
    if (is_g4()) {
        forward_batch4(toks, T, 0, logits);
        return;
    }
    if (is_q35()) {
        forward_batch35(toks, T, logits);
        return;
    }
    if (is_q4e()) {
        forward_batch4e(toks, T, logits);
        return;
    }
    int E_ = cfg->n_embd, FF = cfg->n_ff;
    int QD = cfg->n_head * cfg->head_dim, KD = cfg->n_head_kv * cfg->head_dim;
    for (int t = 0; t < T; t++) {
        emb_row(toks[t], bx + (size_t)t * E_ * 4);
        if (ad->embd_scale)
            k_mul(bx + (size_t)t * E_ * 4, d_escale, bx + (size_t)t * E_ * 4, E_);
    }
    for (int l = 0; l < cfg->n_layers; l++) {
        k_rms(bx, w_attn_norm[l].ptr, bxn, T, E_);
        CUdeviceptr bk = dK + (size_t)l * kv_layer_stride() * 4;
        CUdeviceptr bv = dV + (size_t)l * kv_layer_stride() * 4;
        for (int t = 0; t < T; t++) {
            CUdeviceptr off = (size_t)t * E_ * 4;
            if (ad->fused_qkv) {
                w_gemv(&w_qkv[l], bxn + off, bqkv, QD + 2 * KD, E_);
                CHECK(kuMemcpyDtoD(bq + (size_t)t * QD * 4, bqkv,
                                   (size_t)QD * 4));
                CHECK(kuMemcpyDtoD(bk + (size_t)t * KD * 4,
                                   bqkv + (size_t)QD * 4, (size_t)KD * 4));
                CHECK(kuMemcpyDtoD(bv + (size_t)t * KD * 4,
                                   bqkv + (size_t)(QD + KD) * 4,
                                   (size_t)KD * 4));
            } else {
                w_gemv(&w_q[l], bxn + off, bq + (size_t)t * QD * 4, QD, E_);
                w_gemv(&w_k[l], bxn + off, bk + (size_t)t * KD * 4, KD, E_);
                w_gemv(&w_v[l], bxn + off, bv + (size_t)t * KD * 4, KD, E_);
            }
            if (ad->qkv_bias) {
                k_add(bq + (size_t)t * QD * 4, w_qb[l].ptr,
                      bq + (size_t)t * QD * 4, QD);
                k_add(bk + (size_t)t * KD * 4, w_kb[l].ptr,
                      bk + (size_t)t * KD * 4, KD);
                k_add(bv + (size_t)t * KD * 4, w_vb[l].ptr,
                      bv + (size_t)t * KD * 4, KD);
            }
        }
        if (ad->qk_norm) {
            k_rms(bq, w_q_norm[l].ptr, bq, T * cfg->n_head, cfg->head_dim);
            k_rms(bk, w_k_norm[l].ptr, bk, T * cfg->n_head_kv, cfg->head_dim);
        }
        k_rope(bq, T * cfg->n_head, cfg->n_head, 0);
        k_rope(bk, T * cfg->n_head_kv, cfg->n_head_kv, 0);
        for (int t = 0; t < T; t++) {
            k_gqa(bq + (size_t)t * QD * 4,
                  dK + (size_t)l * kv_layer_stride() * 4,
                  dV + (size_t)l * kv_layer_stride() * 4,
                  bao + (size_t)t * QD * 4, t + 1);
            w_gemv(&w_o[l], bao + (size_t)t * QD * 4,
                   bx2 + (size_t)t * E_ * 4, E_, QD);
        }
        if (ad->post_norms)
            k_rms(bx2, w_attn_post_norm[l].ptr, bx2, T, E_);
        k_add(bx, bx2, bx, T * E_);
        k_rms(bx, w_ffn_norm[l].ptr, bxn2, T, E_);
        for (int t = 0; t < T; t++) {
            CUdeviceptr ix = (size_t)t * E_ * 4, fx = (size_t)t * FF * 4;
            if (ad->fused_gate_up) {
                w_gemv(&w_gate_up[l], bxn2 + ix, bgu + (size_t)t * 2 * FF * 4,
                       2 * FF, E_);
            } else {
                w_gemv(&w_gate[l], bxn2 + ix, bg + fx, FF, E_);
                w_gemv(&w_up[l], bxn2 + ix, bu + fx, FF, E_);
            }
        }
        if (ad->fused_gate_up) {
            for (int t = 0; t < T; t++) {
                CUdeviceptr gx = bgu + (size_t)t * 2 * FF * 4;
                k_silu(gx, FF);
                k_mul(gx, gx + (size_t)FF * 4, bh + (size_t)t * FF * 4, FF);
            }
        } else {
            k_silu(bg, T * FF);
            k_mul(bg, bu, bh, T * FF);
        }
        for (int t = 0; t < T; t++) {
            CUdeviceptr ix = (size_t)t * E_ * 4, fx = (size_t)t * FF * 4;
            w_gemv(&w_down[l], bh + fx, bf + ix, E_, FF);
        }
        if (ad->post_norms)
            k_rms(bf, w_ffn_post_norm[l].ptr, bf, T, E_);
        k_add(bx, bf, bx, T * E_);
    }
    k_rms(bx, w_out_norm.ptr, bxn, T, E_);
    const weight *head = w_output.ti ? &w_output : &w_emb;
    for (int t = 0; t < T; t++)
        w_gemv(head, bxn + (size_t)t * E_ * 4,
               bl + (size_t)t * cfg->n_vocab * 4, cfg->n_vocab, E_);
    CHECK(kuMemcpyDtoH(logits, bl + (size_t)(T - 1) * cfg->n_vocab * 4,
                       (size_t)cfg->n_vocab * 4));
    post_final_softcap(logits);
}

/* ---------------- double-precision reference ----------------
 * Quantized weights are dequantized block-by-block from a lazy host cache;
 * accumulation is double.  All architecture flags mirror the device graph. */

static uint8_t *weight_host(weight *w)
{
    if (!w->host) {
        uint64_t nb = gguf_tensor_nbytes(w->ti);
        w->host = malloc((size_t)nb);
        if (!w->host || gguf_tensor_read(gguf, w->ti, 0, w->host, nb)) {
            printf("llm ref: cannot host %s\n", w->ti->name);
            exit(1);
        }
    }
    return w->host;
}

static void ref_w_gemv(weight *w, const double *x, double *y, int N, int K)
{
    const uint8_t *bytes = weight_host(w);
    uint32_t ts = ggml_type_size(w->ti->type);
    uint32_t bs = ggml_block_size(w->ti->type);
    int nb = K / (int)bs;
    float blk[256];
    for (int i = 0; i < N; i++) {
        double acc = 0;
        const uint8_t *row = bytes + (size_t)(i + w->row0) * nb * ts;
        for (int b = 0; b < nb; b++) {
            if (w->ti->type == GGML_TYPE_F32) {
                const float *f = (const float *)(row + (size_t)b * ts);
                for (uint32_t l = 0; l < bs; l++)
                    acc += (double)f[l] * x[b * bs + l];
            } else {
                ggml_dequantize(w->ti->type, row + (size_t)b * ts, blk, bs);
                for (uint32_t l = 0; l < bs; l++)
                    acc += (double)blk[l] * x[b * bs + l];
            }
        }
        y[i] = acc;
    }
}

static void ref_bias(weight *w, double *y, int N)
{
    const float *b = (const float *)weight_host(w);
    for (int i = 0; i < N; i++)
        y[i] += b[i];
}

static void ref_emb_row(int tok, double *y)
{
    int K = cfg->n_embd;
    const uint8_t *bytes = weight_host(&w_emb);
    uint32_t ts = ggml_type_size(w_emb.ti->type);
    uint32_t bs = ggml_block_size(w_emb.ti->type);
    int nb = K / (int)bs;
    const uint8_t *row = bytes + (size_t)tok * nb * ts;
    float blk[256];
    for (int b = 0; b < nb; b++) {
        if (w_emb.ti->type == GGML_TYPE_F32)
            memcpy(blk, row + (size_t)b * ts, (size_t)bs * 4);
        else
            ggml_dequantize(w_emb.ti->type, row + (size_t)b * ts, blk, bs);
        for (uint32_t l = 0; l < bs; l++)
            y[b * bs + l] = blk[l];
    }
    if (ad->embd_scale) {
        double s = sqrt((double)K);
        for (int j = 0; j < K; j++)
            y[j] *= s;
    }
}

static void ref_rms_eps(const double *x, weight *g, double *y,
                        int rows, int cols, double eps)
{
    const float *gamma = (const float *)weight_host(g);
    for (int r = 0; r < rows; r++) {
        double ss = 0;
        for (int j = 0; j < cols; j++)
            ss += x[r * cols + j] * x[r * cols + j];
        double inv = 1.0 / sqrt(ss / cols + eps);
        for (int j = 0; j < cols; j++) {
            double gm = gamma[j] + (ad->norm_plus_one ? 1.0 : 0.0);
            y[r * cols + j] = gm * x[r * cols + j] * inv;
        }
    }
}

static void ref_rms(const double *x, weight *g, double *y, int rows, int cols)
{
    ref_rms_eps(x, g, y, rows, cols, cfg->rms_eps);
}

static void ref_rope(double *x, int rows, int heads, int pos0)
{
    int cols = cfg->head_dim, half = cols / 2;
    const float *ff = E.has_rope_freqs ?
                      (const float *)weight_host(&w_rope_freqs) : NULL;
    for (int r = 0; r < rows; r++) {
        int pos = pos0 + r / heads;
        for (int j = 0; j < half; j++) {
            double freq = pow((double)cfg->rope_theta, -(double)(2 * j) / cols);
            if (ff)
                freq /= (double)ff[j];
            double ang = pos * freq;
            double c = cos(ang), s = sin(ang);
            int i0 = ad->rope == ROPE_PAIR ? 2 * j : j;
            int i1 = ad->rope == ROPE_PAIR ? 2 * j + 1 : j + half;
            double x0 = x[r * cols + i0], x1 = x[r * cols + i1];
            x[r * cols + i0] = x0 * c - x1 * s;
            x[r * cols + i1] = x0 * s + x1 * c;
        }
    }
}

static void ref_gqa(const double *q, const double *Kc, const double *Vc,
                    double *out, int plen)
{
    int hd = cfg->head_dim, kv = cfg->n_head_kv;
    double cap = E.attn_softcap;
    for (int h = 0; h < cfg->n_head; h++) {
        int kvh = h * kv / cfg->n_head;
        const double *qh = q + h * hd;
        double *scores = malloc((size_t)plen * sizeof(double));
        double m = -1e300, sum = 0;
        for (int p = 0; p < plen; p++) {
            const double *kp = Kc + ((size_t)p * kv + kvh) * hd;
            double s = 0;
            for (int d = 0; d < hd; d++)
                s += kp[d] * qh[d];
            s *= (double)att_scale;
            if (cap > 0)
                s = cap * tanh(s / cap);
            scores[p] = s;
            if (s > m)
                m = s;
        }
        for (int p = 0; p < plen; p++) {
            scores[p] = exp(scores[p] - m);
            sum += scores[p];
        }
        for (int d = 0; d < hd; d++) {
            double acc = 0;
            for (int p = 0; p < plen; p++)
                acc += scores[p] / sum * Vc[((size_t)p * kv + kvh) * hd + d];
            out[h * hd + d] = acc;
        }
        free(scores);
    }
}

static void ref_rms_one(const double *x, double *y, int rows, int cols)
{
    for (int r = 0; r < rows; r++) {
        double ss = 0;
        for (int j = 0; j < cols; j++)
            ss += x[r * cols + j] * x[r * cols + j];
        double inv = 1.0 / sqrt(ss / cols + (double)cfg->rms_eps);
        for (int j = 0; j < cols; j++)
            y[r * cols + j] = x[r * cols + j] * inv;
    }
}

static void ref_rope4(double *x, int rows, int heads, int pos0, int cols,
                      float base, const float *ff)
{
    int half = cols / 2;
    for (int r = 0; r < rows; r++) {
        int pos = pos0 + r / heads;
        for (int j = 0; j < half; j++) {
            double freq = pow((double)base, -(double)(2 * j) / cols);
            if (ff)
                freq /= ff[j];
            double ang = (float)pos * freq;
            double c = cos(ang), s = sin(ang);
            int row = r * cols;
            int i0 = row + j, i1 = row + j + half;
            double x0 = x[i0], x1 = x[i1];
            x[i0] = x0 * c - x1 * s;
            x[i1] = x0 * s + x1 * c;
        }
    }
}

static void ref_gqa4(const double *q, const double *Kc, const double *Vc,
                     double *out, int plen, int heads, int kv, int hd)
{
    for (int h = 0; h < heads; h++) {
        int kvh = h * kv / heads;
        const double *qh = q + h * hd;
        double *scores = malloc((size_t)plen * sizeof(double));
        double m = -1e300, sum = 0.0;
        for (int p = 0; p < plen; p++) {
            const double *kp = Kc + ((size_t)p * kv + kvh) * hd;
            double s = 0.0;
            for (int d = 0; d < hd; d++)
                s += kp[d] * qh[d];
            scores[p] = s;
            if (s > m)
                m = s;
        }
        for (int p = 0; p < plen; p++) {
            scores[p] = exp(scores[p] - m);
            sum += scores[p];
        }
        for (int d = 0; d < hd; d++) {
            double acc = 0.0;
            for (int p = 0; p < plen; p++)
                acc += scores[p] / sum * Vc[((size_t)p * kv + kvh) * hd + d];
            out[h * hd + d] = acc;
        }
        free(scores);
    }
}

static size_t g4_ref_kv_offset(int l, int T)
{
    size_t off = 0;
    for (int i = 0; i < l; i++)
        off += (size_t)T * cfg->n_head_kv * g4_layers[i].hd;
    return off;
}

static void ref_forward4(const int *toks, int T, double *logits)
{
    int E_ = cfg->n_embd, FF = cfg->n_ff, L = cfg->n_layers, P = g4_ple;
    int LP = L * P, nh = cfg->n_head, nkv = cfg->n_head_kv;
    int maxqd = nh * cfg->head_dim, maxkd = nkv * cfg->head_dim;
    double *rx = malloc((size_t)T * E_ * 8);
    double *rn = malloc((size_t)T * E_ * 8);
    double *rq = malloc((size_t)T * maxqd * 8);
    double *ra = malloc((size_t)T * maxqd * 8);
    double *rg = malloc((size_t)T * FF * 8);
    double *rh = malloc((size_t)T * FF * 8);
    double *rK = calloc((size_t)g4_producer * T * maxkd, sizeof(double));
    double *rV = calloc((size_t)g4_producer * T * maxkd, sizeof(double));
    double *ple = malloc((size_t)T * LP * 8);
    double *u = malloc((size_t)T * LP * 8);
    float *pf = malloc((size_t)LP * 4);
    if (!rx || !rn || !rq || !ra || !rg || !rh || !rK || !rV || !ple || !u || !pf)
        exit(1);
    for (int t = 0; t < T; t++) {
        ref_emb_row(toks[t], rx + (size_t)t * E_);
        const uint8_t *bytes = weight_host(&w_ple_emb);
        int nb = LP / 256;
        const uint8_t *row = bytes + (size_t)toks[t] * nb * 176;
        if (ggml_dequantize(GGML_TYPE_Q5_K, row, pf, LP) != 0)
            exit(1);
        for (int i = 0; i < LP; i++)
            ple[(size_t)t * LP + i] = pf[i] * sqrt((double)g4_ple / 2.0);
        ref_w_gemv(&w_ple_proj, rx + (size_t)t * E_, u + (size_t)t * LP, LP, E_);
        for (int l = 0; l < L; l++) {
            size_t off = (size_t)t * LP + l * P;
            ref_rms_eps(u + off, &w_ple_norm, u + off, 1, P,
                        (double)cfg->rms_eps * E_);
            for (int j = 0; j < P; j++)
                u[off + j] = u[off + j] * 0.7071067811865475244 + ple[off + j];
        }
    }
    for (int l = 0; l < L; l++) {
        int hd = g4_layers[l].hd, QD = nh * hd, KD = nkv * hd;
        ref_rms(rx, &w_attn_norm[l], rn, T, E_);
        for (int t = 0; t < T; t++) {
            double *x = rx + (size_t)t * E_;
            double *q = rq + (size_t)t * QD;
            double *a = ra + (size_t)t * QD;
            double *g = rg + (size_t)t * FF;
            double *h = rh + (size_t)t * FF;
            ref_w_gemv(&w_q[l], rn + (size_t)t * E_, q, QD, E_);
            ref_rms(q, &w_q_norm[l], q, nh, hd);
            if (l < g4_producer) {
                double *rk = rK + g4_ref_kv_offset(l, T) + (size_t)t * KD;
                double *rv = rV + g4_ref_kv_offset(l, T) + (size_t)t * KD;
                ref_w_gemv(&w_k[l], rn + (size_t)t * E_, rk, KD, E_);
                ref_w_gemv(&w_v[l], rn + (size_t)t * E_, rv, KD, E_);
                ref_rms(rk, &w_k_norm[l], rk, nkv, hd);
                ref_rms_one(rv, rv, nkv, hd);
                const float *ff = g4_layers[l].swa ? NULL :
                                  (const float *)weight_host(&w_rope_freqs);
                ref_rope4(rk, nkv, nkv, t, hd, g4_layers[l].rope_base, ff);
            }
            const float *ff = g4_layers[l].swa ? NULL :
                              (const float *)weight_host(&w_rope_freqs);
            ref_rope4(q, nh, nh, t, hd, g4_layers[l].rope_base, ff);
            int src = g4_layers[l].kv_source;
            int start = g4_layers[l].swa && E.sliding_window > 0 &&
                        t >= E.sliding_window ? t - E.sliding_window + 1 : 0;
            const double *kc = rK + g4_ref_kv_offset(src, T) + (size_t)start * KD;
            const double *vc = rV + g4_ref_kv_offset(src, T) + (size_t)start * KD;
            ref_gqa4(q, kc, vc, a, t - start + 1, nh, nkv, hd);
            ref_w_gemv(&w_o[l], a, rn + (size_t)t * E_, E_, QD);
            ref_rms(rn + (size_t)t * E_, &w_attn_post_norm[l],
                    rn + (size_t)t * E_, 1, E_);
            for (int j = 0; j < E_; j++)
                x[j] += rn[(size_t)t * E_ + j];
            ref_rms(x, &w_ffn_norm[l], rn + (size_t)t * E_, 1, E_);
            ref_w_gemv(&w_gate[l], rn + (size_t)t * E_, g, FF, E_);
            ref_w_gemv(&w_up[l], rn + (size_t)t * E_, h, FF, E_);
            for (int j = 0; j < FF; j++) {
                double v = g[j];
                g[j] = 0.5 * v * (1.0 + tanh(0.7978845608 * (v + 0.044715 * v * v * v))) * h[j];
            }
            ref_w_gemv(&w_down[l], g, rn + (size_t)t * E_, E_, FF);
            ref_rms(rn + (size_t)t * E_, &w_ffn_post_norm[l],
                    rn + (size_t)t * E_, 1, E_);
            for (int j = 0; j < E_; j++)
                x[j] += rn[(size_t)t * E_ + j];
            ref_w_gemv(&w_inp_gate[l], x, rn + (size_t)t * E_, P, E_);
            for (int j = 0; j < P; j++) {
                double v = rn[(size_t)t * E_ + j];
                rn[(size_t)t * E_ + j] = 0.5 * v *
                    (1.0 + tanh(0.7978845608 * (v + 0.044715 * v * v * v))) *
                    u[(size_t)t * LP + l * P + j];
            }
            ref_w_gemv(&w_proj[l], rn + (size_t)t * E_, g, E_, P);
            ref_rms(g, &w_ple_post_norm[l], g, 1, E_);
            const float *ls = (const float *)weight_host(&w_layer_scale[l]);
            for (int j = 0; j < E_; j++)
                x[j] = (x[j] + g[j]) * ls[0];
        }
    }
    ref_rms(rx, &w_out_norm, rn, T, E_);
    weight *head = w_output.ti ? &w_output : &w_emb;
    ref_w_gemv(head, rn + (size_t)(T - 1) * E_, logits, cfg->n_vocab, E_);
    if (E.final_softcap > 0) {
        float cap = E.final_softcap;
        for (int i = 0; i < cfg->n_vocab; i++)
            logits[i] = cap * tanh(logits[i] / cap);
    }
    free(rx); free(rn); free(rq); free(ra); free(rg); free(rh);
    free(rK); free(rV); free(ple); free(u); free(pf);
}

/* NeoX rope on the first q35_rot dims of each head row */
static void ref_rope_part(double *x, int rows, int heads, int pos0)
{
    int cols = cfg->head_dim, half = q35_rot / 2;
    for (int r = 0; r < rows; r++) {
        int pos = pos0 + r / heads;
        double *p = x + (size_t)r * cols;
        for (int j = 0; j < half; j++) {
            double freq = pow((double)cfg->rope_theta,
                              -(double)(2 * j) / q35_rot);
            double ang = pos * freq;
            double c = cos(ang), s = sin(ang);
            double x0 = p[j], x1 = p[j + half];
            p[j] = x0 * c - x1 * s;
            p[j + half] = x0 * s + x1 * c;
        }
    }
}

/* qwen35 in double, after llama.cpp's graph (models/qwen35.cpp).  attn_q is
 * read in its file layout, one [q_h; gate_h] pair of row blocks per head,
 * not the regrouped device one.  Layer l (a trunk layer or the MTP block)
 * on the T residual rows rx of positions 0..T-1, one token at a time. */
static void ref35_layer(int l, double *rx, int T)
{
    int E_ = cfg->n_embd, FF = cfg->n_ff;
    int nh = cfg->n_head, nkv = cfg->n_head_kv, hd = cfg->head_dim;
    int QD = nh * hd, KD = nkv * hd;
    int S = q35_S, Hk = q35_hk, Hv = q35_hv, K = q35_conv_k;
    int C = (2 * Hk + Hv) * S, VD = Hv * S;
    double eps = cfg->rms_eps;
    double *rn = malloc((size_t)T * E_ * 8), *ry = malloc((size_t)E_ * 8);
    double *rg = malloc((size_t)FF * 8), *rh = malloc((size_t)FF * 8);
    ref_rms(rx, &w_attn_norm[l], rn, T, E_);
    if (q35_rec[l]) {
        const float *cw = (const float *)weight_host(&w_ssm_conv[l]);
        const float *dt = (const float *)weight_host(&w_ssm_dt[l]);
        const float *a = (const float *)weight_host(&w_ssm_a[l]);
        double *qkv = malloc((size_t)C * 8), *cv = malloc((size_t)C * 8);
        double *z = malloc((size_t)VD * 8), *o = malloc((size_t)VD * 8);
        double *al = malloc((size_t)Hv * 8), *be = malloc((size_t)Hv * 8);
        double *cst = calloc((size_t)C * (K - 1), 8);
        double *sst = calloc((size_t)VD * S, 8);
        for (int t = 0; t < T; t++) {
            const double *xt = rn + (size_t)t * E_;
            ref_w_gemv(&w_ssm_qkv[l], xt, qkv, C, E_);
            ref_w_gemv(&w_ssm_z[l], xt, z, VD, E_);
            ref_w_gemv(&w_ssm_alpha[l], xt, al, Hv, E_);
            ref_w_gemv(&w_ssm_beta[l], xt, be, Hv, E_);
            /* conv over the last K inputs (weight [C][K]), then shift the
             * new input into the window */
            for (int c = 0; c < C; c++) {
                double *st = cst + (size_t)c * (K - 1);
                double s = qkv[c] * cw[c * K + K - 1];
                for (int k = 0; k < K - 1; k++)
                    s += st[k] * cw[c * K + k];
                for (int k = 0; k + 1 < K - 1; k++)
                    st[k] = st[k + 1];
                st[K - 2] = qkv[c];
                cv[c] = s / (1.0 + exp(-s));
            }
            /* l2-normalize each key-head row of q and of k */
            for (int hh = 0; hh < 2 * Hk; hh++) {
                double *v = cv + (size_t)hh * S, ss = 0;
                for (int i = 0; i < S; i++)
                    ss += v[i] * v[i];
                double inv = 1.0 / sqrt(ss + eps);
                for (int i = 0; i < S; i++)
                    v[i] *= inv;
            }
            /* gated delta rule; value head h reads key head h % Hk */
            for (int h = 0; h < Hv; h++) {
                const double *qh = cv + (size_t)(h % Hk) * S;
                const double *kh = cv + (size_t)(Hk + h % Hk) * S;
                const double *vh = cv + (size_t)(2 * Hk + h) * S;
                double x = al[h] + dt[h];
                double g = (x > 20.0 ? x : log(1.0 + exp(x))) * a[h];
                double decay = exp(g), b = 1.0 / (1.0 + exp(-be[h]));
                double *Sm = sst + (size_t)h * S * S;   /* [j*S+i] = S[i][j] */
                for (int j = 0; j < S; j++) {
                    double *col = Sm + (size_t)j * S, sk = 0;
                    for (int i = 0; i < S; i++) {
                        col[i] *= decay;
                        sk += col[i] * kh[i];
                    }
                    double d = b * (vh[j] - sk), acc = 0;
                    for (int i = 0; i < S; i++) {
                        col[i] += kh[i] * d;
                        acc += col[i] * qh[i];
                    }
                    o[h * S + j] = acc / sqrt((double)S);
                }
            }
            ref_rms(o, &w_ssm_norm[l], o, Hv, S);
            for (int i = 0; i < VD; i++)
                o[i] *= z[i] / (1.0 + exp(-z[i]));
            ref_w_gemv(&w_ssm_out[l], o, ry, E_, VD);
            for (int j = 0; j < E_; j++)
                rx[(size_t)t * E_ + j] += ry[j];
        }
        free(qkv); free(cv); free(z); free(o); free(al); free(be);
        free(cst); free(sst);
    } else {
        double *qg = malloc((size_t)2 * QD * 8), *q = malloc((size_t)QD * 8);
        double *ra = malloc((size_t)QD * 8);
        double *rK = malloc((size_t)T * KD * 8), *rV = malloc((size_t)T * KD * 8);
        for (int t = 0; t < T; t++) {
            const double *xt = rn + (size_t)t * E_;
            double *kt = rK + (size_t)t * KD, *vt = rV + (size_t)t * KD;
            ref_w_gemv(&w_q[l], xt, qg, 2 * QD, E_);
            ref_w_gemv(&w_k[l], xt, kt, KD, E_);
            ref_w_gemv(&w_v[l], xt, vt, KD, E_);
            for (int h = 0; h < nh; h++)
                memcpy(q + (size_t)h * hd, qg + (size_t)h * 2 * hd,
                       (size_t)hd * 8);
            ref_rms(q, &w_q_norm[l], q, nh, hd);
            ref_rms(kt, &w_k_norm[l], kt, nkv, hd);
            ref_rope_part(q, nh, nh, t);
            ref_rope_part(kt, nkv, nkv, t);
            ref_gqa(q, rK, rV, ra, t + 1);
            for (int h = 0; h < nh; h++)
                for (int d = 0; d < hd; d++) {
                    double gt = qg[(size_t)h * 2 * hd + hd + d];
                    ra[h * hd + d] /= 1.0 + exp(-gt);
                }
            ref_w_gemv(&w_o[l], ra, ry, E_, QD);
            for (int j = 0; j < E_; j++)
                rx[(size_t)t * E_ + j] += ry[j];
        }
        free(qg); free(q); free(ra); free(rK); free(rV);
    }
    ref_rms(rx, &w_ffn_norm[l], rn, T, E_);
    for (int t = 0; t < T; t++) {
        ref_w_gemv(&w_gate[l], rn + (size_t)t * E_, rg, FF, E_);
        ref_w_gemv(&w_up[l], rn + (size_t)t * E_, rh, FF, E_);
        for (int j = 0; j < FF; j++)
            rg[j] = rg[j] / (1.0 + exp(-rg[j])) * rh[j];
        ref_w_gemv(&w_down[l], rg, ry, E_, FF);
        for (int j = 0; j < E_; j++)
            rx[(size_t)t * E_ + j] += ry[j];
    }
    free(rn); free(ry); free(rg); free(rh);
}

/* the trunk over T tokens; logits (last position) and/or hout (the final
 * hidden rows of all T positions, after output_norm) */
static void ref_forward35(const int *toks, int T, double *logits, double *hout)
{
    int E_ = cfg->n_embd;
    double *rx = malloc((size_t)T * E_ * 8), *rn = malloc((size_t)T * E_ * 8);
    for (int t = 0; t < T; t++)
        ref_emb_row(toks[t], rx + (size_t)t * E_);
    for (int l = 0; l < cfg->n_layers; l++)
        ref35_layer(l, rx, T);
    ref_rms(rx, &w_out_norm, rn, T, E_);
    if (hout)
        memcpy(hout, rn, (size_t)T * E_ * 8);
    if (logits) {
        weight *head = w_output.ti ? &w_output : &w_emb;
        ref_w_gemv(head, rn + (size_t)(T - 1) * E_, logits, cfg->n_vocab, E_);
    }
    free(rx); free(rn);
}

/* the MTP block's logits at position T-1: token T-1 with the trunk hidden
 * row of T-2 (zeros at position 0), its attention over positions 0..T-1 */
static void ref_mtp35(const int *toks, int T, double *logits)
{
    int E_ = cfg->n_embd;
    double *h = malloc((size_t)T * E_ * 8), *rx = malloc((size_t)T * E_ * 8);
    double *e = malloc((size_t)E_ * 8), *cat = malloc((size_t)2 * E_ * 8);
    ref_forward35(toks, T, NULL, h);
    for (int t = 0; t < T; t++) {
        ref_emb_row(toks[t], e);
        ref_rms(e, &w_enorm, cat, 1, E_);
        if (t > 0)
            ref_rms(h + (size_t)(t - 1) * E_, &w_hnorm, cat + E_, 1, E_);
        else
            memset(cat + E_, 0, (size_t)E_ * 8);
        ref_w_gemv(&w_eh_proj, cat, rx + (size_t)t * E_, E_, 2 * E_);
    }
    ref35_layer(cfg->n_layers, rx, T);
    ref_rms(rx + (size_t)(T - 1) * E_, w_shnorm.ti ? &w_shnorm : &w_out_norm,
            e, 1, E_);
    weight *head = w_mtp_head.ti ? &w_mtp_head :
                   w_output.ti ? &w_output : &w_emb;
    ref_w_gemv(head, e, logits, cfg->n_vocab, E_);
    free(h); free(rx); free(e); free(cat);
}

/* qwen4exp in double: the wide-residual twin of q4e_forward, after q4o's
 * cpu_backend semantics (hc_lo_post / hc_mix / hc_combine, deltanet_conv /
 * deltanet_step, gated GQA, route_topk / weighted_sum / gated_add for the
 * MoE, the attention.cpp lightning indexer: raw-key ring, block pooling,
 * relu scoring, selection and cell-list GQA).  The fused delta-net slices
 * are read through their row0 offsets in the original file layout; attn_q
 * stays interleaved [q_h; gate_h] per head like the q35 reference.  The
 * routed experts are read from the GGUF per expert through the q4e_exps
 * ranges, like the device correctness path. */
static void ref4e_mix(weight *wn, weight *wd, weight *wu, const double *res,
                      double *cur, double *inj, int has_inj)
{
    int E_ = cfg->n_embd, hc = q4e_hc, lo = q4e_lo;
    int nrows = lo + (has_inj ? hc : 0);
    double inv_hc = 1.0 / hc;
    double *xn = malloc((size_t)hc * E_ * 8), *l = malloc((size_t)nrows * 8);
    double *act = malloc((size_t)lo * 8), *gate = malloc((size_t)hc * E_ * 8);
    if (!xn || !l || !act || !gate)
        exit(1);
    const float *gamma = (const float *)weight_host(wn);
    for (int c = 0; c < hc; c++) {
        const double *x = res + (size_t)c * E_;
        double ss = 0;
        for (int j = 0; j < E_; j++)
            ss += x[j] * x[j];
        double inv = 1.0 / sqrt(ss / E_ + (double)cfg->rms_eps);
        for (int j = 0; j < E_; j++)
            xn[(size_t)c * E_ + j] = x[j] * inv * gamma[(size_t)c * E_ + j];
    }
    ref_w_gemv(wd, xn, l, nrows, hc * E_);
    for (int j = 0; j < lo; j++) {
        double v = l[j] * inv_hc;
        act[j] = v / (1.0 + exp(-v));
    }
    if (inj)
        for (int c = 0; c < hc; c++)
            inj[c] = l[lo + c] * inv_hc;
    ref_w_gemv(wu, act, gate, hc * E_, lo);
    for (int i = 0; i < E_; i++) {
        double acc = 0;
        for (int c = 0; c < hc; c++) {
            size_t o = (size_t)c * E_ + i;
            acc += xn[o] / (1.0 + exp(-gate[o]));
        }
        cur[i] = acc * inv_hc;
    }
    free(xn); free(l); free(act); free(gate);
}

/* route_topk in double (the q4e_route_topk algorithm, double throughout) */
static void ref4e_route_topk(const double *logits, int n_expert, int k,
                             int *ids, double *weights)
{
    double *probs = malloc((size_t)n_expert * 8);
    uint8_t *taken = calloc((size_t)n_expert, 1);
    if (!probs || !taken)
        exit(1);
    double max = logits[0];
    for (int i = 1; i < n_expert; i++)
        if (logits[i] > max)
            max = logits[i];
    double sum = 0.0;
    for (int i = 0; i < n_expert; i++) {
        probs[i] = exp(logits[i] - max);
        sum += probs[i];
    }
    double inv = 1.0 / sum;
    for (int i = 0; i < n_expert; i++)
        probs[i] *= inv;
    for (int j = 0; j < k; j++) {
        int best = n_expert;
        for (int i = 0; i < n_expert; i++) {
            if (taken[i])
                continue;
            if (best == n_expert || probs[i] > probs[best])
                best = i;
        }
        taken[best] = 1;
        ids[j] = best;
        weights[j] = probs[best];
    }
    double wsum = 0.0;
    for (int j = 0; j < k; j++)
        wsum += weights[j];
    if (wsum < 6.103515625e-5)
        wsum = 6.103515625e-5;
    for (int j = 0; j < k; j++)
        weights[j] /= wsum;
    free(probs);
    free(taken);
}

/* one expert's slice GEMV in double: read its byte range from the GGUF and
 * dequantize block by block like ref_w_gemv (F32 rows read directly) */
static void ref4e_expert_gemv(const q4e_expert_range *r, int e,
                              const double *x, double *y, int N, int K)
{
    uint8_t *bytes = malloc((size_t)r->nbytes);
    if (!bytes || gguf_tensor_read(gguf, r->ti, (uint64_t)e * r->nbytes,
                                   bytes, r->nbytes)) {
        printf("llm ref: cannot read expert %s e%d\n", r->ti->name, e);
        exit(1);
    }
    uint32_t ts = ggml_type_size(r->ti->type);
    uint32_t bs = ggml_block_size(r->ti->type);
    int nb = K / (int)bs;
    float blk[256];
    for (int i = 0; i < N; i++) {
        double acc = 0;
        const uint8_t *row = bytes + (size_t)i * nb * ts;
        for (int b = 0; b < nb; b++) {
            if (r->ti->type == GGML_TYPE_F32) {
                const float *f = (const float *)(row + (size_t)b * ts);
                for (uint32_t l = 0; l < bs; l++)
                    acc += (double)f[l] * x[b * bs + l];
            } else {
                ggml_dequantize(r->ti->type, row + (size_t)b * ts, blk, bs);
                for (uint32_t l = 0; l < bs; l++)
                    acc += (double)blk[l] * x[b * bs + l];
            }
        }
        y[i] = acc;
    }
    free(bytes);
}

/* the MoE mixture in double (q4o moe.cpp forward_stage / forward_reduce):
 * router top-k, per-expert gate/up -> silu_mul -> down, weighted_sum in
 * selection order, then the shared expert gated by sigmoid(gate_inp_shexp) */
static void ref4e_moe(int l, const double *cur, double *moe)
{
    int E_ = cfg->n_embd, FF = cfg->n_ff, FSH = q4e_ff_sh;
    int FFM = FF > FSH ? FF : FSH;
    int ne = q4e_n_expert, k = q4e_n_used;
    double *logits = malloc((size_t)ne * 8);
    double *g = malloc((size_t)FFM * 8), *u = malloc((size_t)FFM * 8);
    double *h = malloc((size_t)FFM * 8), *d = malloc((size_t)k * E_ * 8);
    double *sout = malloc((size_t)E_ * 8);
    int ids[Q4E_MAX_USED];
    double w[Q4E_MAX_USED];
    if (!logits || !g || !u || !h || !d || !sout)
        exit(1);
    ref_w_gemv(&w_router[l], cur, logits, ne, E_);
    ref4e_route_topk(logits, ne, k, ids, w);
    for (int i = 0; i < k; i++) {
        ref4e_expert_gemv(&q4e_exps[l][0], ids[i], cur, g, FF, E_);
        ref4e_expert_gemv(&q4e_exps[l][1], ids[i], cur, u, FF, E_);
        for (int j = 0; j < FF; j++)
            h[j] = g[j] / (1.0 + exp(-g[j])) * u[j];
        ref4e_expert_gemv(&q4e_exps[l][2], ids[i], h,
                          d + (size_t)i * E_, E_, FF);
    }
    /* weighted_sum: out[c] = sum_s w[s] * d[s*E+c] */
    for (int c = 0; c < E_; c++) {
        double acc = 0;
        for (int s = 0; s < k; s++)
            acc += w[s] * d[(size_t)s * E_ + c];
        moe[c] = acc;
    }
    ref_w_gemv(&w_shexp_gate[l], cur, g, FSH, E_);
    ref_w_gemv(&w_shexp_up[l], cur, u, FSH, E_);
    for (int j = 0; j < FSH; j++)
        h[j] = g[j] / (1.0 + exp(-g[j])) * u[j];
    ref_w_gemv(&w_shexp_down[l], h, sout, E_, FSH);
    double dot;
    ref_w_gemv(&w_shexp_ginp[l], cur, &dot, 1, E_);
    double gs = 1.0 / (1.0 + exp(-dot));
    for (int c = 0; c < E_; c++)
        moe[c] += gs * sout[c];
    free(logits); free(g); free(u); free(h); free(d); free(sout);
}

/* GQA over a cell list in double: the ref_gqa arithmetic with positions
 * read through cells[] in selection order (the QSA indexer's cell-list
 * attention; q4o attention.cpp host GQA) */
static void ref_gqa_cells(const double *q, const double *Kc, const double *Vc,
                          const int *cells, int n_sel, double *out)
{
    int hd = cfg->head_dim, kv = cfg->n_head_kv;
    for (int h = 0; h < cfg->n_head; h++) {
        int kvh = h * kv / cfg->n_head;
        const double *qh = q + h * hd;
        double *scores = malloc((size_t)n_sel * sizeof(double));
        if (!scores)
            exit(1);
        double m = -1e300, sum = 0;
        for (int i = 0; i < n_sel; i++) {
            const double *kp = Kc + ((size_t)cells[i] * kv + kvh) * hd;
            double s = 0;
            for (int d = 0; d < hd; d++)
                s += kp[d] * qh[d];
            s *= (double)att_scale;
            scores[i] = s;
            if (s > m)
                m = s;
        }
        for (int i = 0; i < n_sel; i++) {
            scores[i] = exp(scores[i] - m);
            sum += scores[i];
        }
        for (int d = 0; d < hd; d++) {
            double acc = 0;
            for (int i = 0; i < n_sel; i++)
                acc += scores[i] / sum *
                       Vc[((size_t)cells[i] * kv + kvh) * hd + d];
            out[h * hd + d] = acc;
        }
        free(scores);
    }
}

/* partial NeoX rope in double (the ref_rope_part arithmetic on idx_dim
 * rows: the indexer query / pooled key, q4o rope_neox) */
static void ref4e_idx_rope(double *x, int heads, int cols, int pos)
{
    int half = q35_rot / 2;
    for (int j = 0; j < half; j++) {
        double freq = pow((double)cfg->rope_theta,
                          -(double)(2 * j) / q35_rot);
        double ang = pos * freq;
        double c = cos(ang), s = sin(ang);
        for (int h = 0; h < heads; h++) {
            double *v = x + (size_t)h * cols;
            double x0 = v[j], x1 = v[j + half];
            v[j] = x0 * c - x1 * s;
            v[j + half] = x0 * s + x1 * c;
        }
    }
}

/* the PLE n-gram path in double (the q4e_ple_forward host path, q4o
 * ple.cpp): gather + dequant the n-gram rows from the table shard,
 * key/value GEMV, per-stream rmsnorm / gate / dilated conv over the shared
 * window pconv, all accumulation double.  phist is the token history. */
static void ref4e_ple(int l, double *res, double *pconv, const int32_t *phist)
{
    int E_ = cfg->n_embd, hc = q4e_hc, HCD = hc * E_;
    int hd = q4e_ple_dim, nh = q4e_ple_nheads;
    int K = q4e_ple_conv, dil = q4e_ple_ngram, hist = (K - 1) * dil;
    double eps = cfg->rms_eps;
    uint32_t ctx[Q4E_MAX_NGRAM], rows[Q4E_MAX_HEADS];
    q4e_ple_context(q4e_ple_ngram, q4e_ple_eos, phist, ctx);
    q4e_ple_rows(q4e_ple_ngram, q4e_ple_hpn, q4e_ple_mult, q4e_ple_hoff,
                 q4e_ple_hvocab, ctx, rows);
    double *emb = malloc((size_t)E_ * 8), *key = malloc((size_t)HCD * 8);
    double *val = malloc((size_t)E_ * 8), *gated = malloc((size_t)HCD * 8);
    double *normed = malloc((size_t)HCD * 8), *co = malloc((size_t)HCD * 8);
    float *cw = malloc((size_t)K * HCD * 4);
    uint32_t bs = ggml_block_size(w_ple_emb.ti->type);
    uint32_t tsz = ggml_type_size(w_ple_emb.ti->type);
    uint64_t rb = (uint64_t)hd / bs * tsz;
    uint8_t *raw = malloc((size_t)rb);
    if (!emb || !key || !val || !gated || !normed || !co || !cw || !raw)
        exit(1);
    /* gather: dequantize block by block like ref_emb_row */
    int nb = hd / (int)bs;
    float blk[256];
    for (int h = 0; h < nh; h++) {
        if (gguf_tensor_read(gguf_ple, w_ple_emb.ti,
                             (uint64_t)rows[h] * rb, raw, rb)) {
            printf("llm ref: PLE row read failed (%u)\n", rows[h]);
            exit(1);
        }
        for (int b = 0; b < nb; b++) {
            if (w_ple_emb.ti->type == GGML_TYPE_F32)
                memcpy(blk, raw + (size_t)b * tsz, (size_t)bs * 4);
            else
                ggml_dequantize(w_ple_emb.ti->type, raw + (size_t)b * tsz,
                                blk, bs);
            for (uint32_t j = 0; j < bs; j++)
                emb[(size_t)h * hd + b * bs + j] = blk[j];
        }
    }
    ref_w_gemv(&w_ple_key[l], emb, key, HCD, E_);
    ref_w_gemv(&w_ple_value[l], emb, val, E_, E_);
    const float *nk = (const float *)weight_host(&w_ple_nk[l]);
    const float *nq = (const float *)weight_host(&w_ple_nq[l]);
    const float *nc = (const float *)weight_host(&w_ple_nc[l]);
    double inv_sqrt = 1.0 / sqrt((double)E_);
    for (int c = 0; c < hc; c++) {
        size_t o = (size_t)c * E_;
        double ss = 0, sq = 0;
        for (int i = 0; i < E_; i++) {
            ss += key[o + i] * key[o + i];
            sq += res[o + i] * res[o + i];
        }
        double ik = 1.0 / sqrt(ss / E_ + eps);
        double iq = 1.0 / sqrt(sq / E_ + eps);
        double acc = 0;
        for (int i = 0; i < E_; i++)
            acc += (key[o + i] * ik * nk[o + i]) *
                   (res[o + i] * iq * nq[o + i]);
        double sc = acc * inv_sqrt;
        double mag = sqrt(fabs(sc) > 1e-6 ? fabs(sc) : 1e-6);
        double g = 1.0 / (1.0 + exp(-(sc < 0 ? -mag : (sc > 0 ? mag : 0))));
        for (int i = 0; i < E_; i++)
            gated[o + i] = val[i] * g;
    }
    for (int c = 0; c < hc; c++) {
        size_t o = (size_t)c * E_;
        double ss = 0;
        for (int i = 0; i < E_; i++)
            ss += gated[o + i] * gated[o + i];
        double inv = 1.0 / sqrt(ss / E_ + eps);
        for (int i = 0; i < E_; i++)
            normed[o + i] = gated[o + i] * inv * nc[o + i];
    }
    if (!q4e_ple_convw(l, cw))
        exit(1);
    for (int c = 0; c < HCD; c++) {
        const float *w = cw + (size_t)c * K;
        const double *wn = pconv + (size_t)c * hist;
        double sum = 0;
        for (int k = 0; k < K; k++) {
            int j = hist - (K - 1 - k) * dil;
            sum += w[k] * (j == hist ? normed[c] : wn[j]);
        }
        co[c] = sum / (1.0 + exp(-sum));
    }
    for (int i = 0; i < HCD; i++)
        res[i] += gated[i] + co[i];
    for (int c = 0; c < HCD; c++) {
        double *wn = pconv + (size_t)c * hist;
        for (int j = 0; j + 1 < hist; j++)
            wn[j] = wn[j + 1];
        wn[hist - 1] = normed[c];
    }
    free(emb); free(key); free(val); free(gated); free(normed); free(co);
    free(cw); free(raw);
}

/* one layer at position pos over the hc-stream residual res; rK/rV hold
 * [n_attn][T][KD] attention caches, cst/sst the layer's delta-net state,
 * iring/ipool the QSA indexer's raw-key ring / pooled-block cache (NULL on
 * delta layers), pconv/phist the shared PLE conv window / token history */
static void ref4e_layer(int l, double *res, double *rK, double *rV,
                        double *cst, double *sst, double *iring, double *ipool,
                        double *pconv, const int32_t *phist, int pos, int T)
{
    int E_ = cfg->n_embd, hc = q4e_hc;
    int nh = cfg->n_head, nkv = cfg->n_head_kv, hd = cfg->head_dim;
    int QD = nh * hd, KD = nkv * hd;
    int S = q35_S, Hk = q35_hk, Hv = q35_hv, K = q35_conv_k;
    int C = (2 * Hk + Hv) * S, VD = Hv * S;
    double eps = cfg->rms_eps;
    double *cur = malloc((size_t)E_ * 8), *blk = malloc((size_t)E_ * 8);
    double inj[Q4E_MAX_HC];
    if (!cur || !blk)
        exit(1);
    /* PLE over the residual before the hc_attn mix (the host path) */
    if (q4e_ple_ngram && q4e_ple_layer[l] && !getenv("LLM_Q4E_PLE_OFF"))
        ref4e_ple(l, res, pconv, phist);
    ref4e_mix(&w_hc_attn_norm[l], &w_hc_attn_down[l], &w_hc_attn_up[l],
              res, cur, inj, 1);
    if (q4e_rec[l]) {
        const float *cw = (const float *)weight_host(&w_ssm_conv[l]);
        const float *dt = (const float *)weight_host(&w_ssm_dt[l]);
        const float *a = (const float *)weight_host(&w_ssm_a[l]);
        double *qkv = malloc((size_t)C * 8), *cv = malloc((size_t)C * 8);
        double *z = malloc((size_t)VD * 8), *o = malloc((size_t)VD * 8);
        double *al = malloc((size_t)Hv * 8), *be = malloc((size_t)Hv * 8);
        if (!qkv || !cv || !z || !o || !al || !be)
            exit(1);
        ref_w_gemv(&w_ssm_qkv[l], cur, qkv, C, E_);
        ref_w_gemv(&w_ssm_z[l], cur, z, VD, E_);
        ref_w_gemv(&w_ssm_beta[l], cur, be, Hv, E_);
        ref_w_gemv(&w_ssm_alpha[l], cur, al, Hv, E_);
        /* conv over the last K inputs, then shift the window */
        for (int c = 0; c < C; c++) {
            double *st = cst + (size_t)c * (K - 1);
            double s = qkv[c] * cw[c * K + K - 1];
            for (int k = 0; k < K - 1; k++)
                s += st[k] * cw[c * K + k];
            for (int k = 0; k + 1 < K - 1; k++)
                st[k] = st[k + 1];
            st[K - 2] = qkv[c];
            cv[c] = s / (1.0 + exp(-s));
        }
        /* l2-normalize each key-head row of q and of k */
        for (int hh = 0; hh < 2 * Hk; hh++) {
            double *v = cv + (size_t)hh * S, ss = 0;
            for (int i = 0; i < S; i++)
                ss += v[i] * v[i];
            double inv = 1.0 / sqrt(ss + eps);
            for (int i = 0; i < S; i++)
                v[i] *= inv;
        }
        /* gated delta rule; value head h reads key head h % Hk */
        for (int h = 0; h < Hv; h++) {
            const double *qh = cv + (size_t)(h % Hk) * S;
            const double *kh = cv + (size_t)(Hk + h % Hk) * S;
            const double *vh = cv + (size_t)(2 * Hk + h) * S;
            double x = al[h] + dt[h];
            double g = (x > 20.0 ? x : log(1.0 + exp(x))) * a[h];
            double decay = exp(g), b = 1.0 / (1.0 + exp(-be[h]));
            double *Sm = sst + (size_t)h * S * S;   /* [j*S+i] = S[i][j] */
            for (int j = 0; j < S; j++) {
                double *col = Sm + (size_t)j * S, sk = 0;
                for (int i = 0; i < S; i++) {
                    col[i] *= decay;
                    sk += col[i] * kh[i];
                }
                double d = b * (vh[j] - sk), acc = 0;
                for (int i = 0; i < S; i++) {
                    col[i] += kh[i] * d;
                    acc += col[i] * qh[i];
                }
                o[h * S + j] = acc / sqrt((double)S);
            }
        }
        ref_rms(o, &w_ssm_norm[l], o, Hv, S);
        for (int i = 0; i < VD; i++)
            o[i] *= z[i] / (1.0 + exp(-z[i]));
        ref_w_gemv(&w_ssm_out[l], o, blk, E_, VD);
        free(qkv); free(cv); free(z); free(o); free(al); free(be);
    } else {
        double *qg = malloc((size_t)2 * QD * 8), *q = malloc((size_t)QD * 8);
        double *ra = malloc((size_t)QD * 8);
        if (!qg || !q || !ra)
            exit(1);
        size_t kvoff = (size_t)q4e_slot[l] * T * KD;
        double *kt = rK + kvoff + (size_t)pos * KD;
        double *vt = rV + kvoff + (size_t)pos * KD;
        ref_w_gemv(&w_q[l], cur, qg, 2 * QD, E_);
        ref_w_gemv(&w_k[l], cur, kt, KD, E_);
        ref_w_gemv(&w_v[l], cur, vt, KD, E_);
        for (int h = 0; h < nh; h++)
            memcpy(q + (size_t)h * hd, qg + (size_t)h * 2 * hd,
                   (size_t)hd * 8);
        ref_rms(q, &w_q_norm[l], q, nh, hd);
        ref_rms(kt, &w_k_norm[l], kt, nkv, hd);
        ref_rope_part(q, nh, nh, pos);
        ref_rope_part(kt, nkv, nkv, pos);
        /* lightning indexer in double (the q4e_idx_attend host path):
         * raw-key ring, block pooling at the block's first position,
         * relu scores, selection; scores are computed in double but
         * compared as float, the precision the host path selects on */
        int kpool = q4e_kpool[l], D = q4e_idx_dim, IH = q4e_idx_heads;
        int n_cells = pos + 1, n_pool = n_cells / kpool;
        double *kraw = malloc((size_t)D * 8);
        double *qidx = malloc((size_t)D * IH * 8);
        if (!kraw || !qidx)
            exit(1);
        ref_w_gemv(&w_idx_k[l], cur, kraw, D, E_);
        memcpy(iring + (size_t)(pos % (2 * kpool)) * D, kraw,
               (size_t)D * 8);
        if (n_cells % kpool == 0) {
            int p = n_pool - 1;
            const double *raw = iring +
                                (size_t)((p * kpool) % (2 * kpool)) * D;
            double *mean = ipool + (size_t)p * D;
            for (int i = 0; i < D; i++) {
                double m = 0;
                for (int j = 0; j < kpool; j++)
                    m += raw[(size_t)j * D + i];
                mean[i] = m / kpool;
            }
            ref_rms(mean, &w_idx_kn[l], mean, 1, D);
            ref4e_idx_rope(mean, 1, D, p * kpool);
        }
        if (getenv("LLM_Q4E_IDX_OFF") ||
            n_pool <= q4e_idx_topk / kpool) {
            /* identity: full causal attention, every cell ascending */
            ref_gqa(q, rK + kvoff, rV + kvoff, ra, pos + 1);
        } else {
            ref_w_gemv(&w_idx_q[l], cur, qidx, D * IH, E_);
            for (int h = 0; h < IH; h++)
                ref_rms(qidx + (size_t)h * D, &w_idx_qn[l],
                        qidx + (size_t)h * D, 1, D);
            ref4e_idx_rope(qidx, IH, D, pos);
            double w_idx = 1.0 / sqrt((double)D);
            float *fs = malloc((size_t)n_pool * 4);
            int *cells = malloc((size_t)(q4e_idx_topk + kpool - 1 +
                                         Q4E_RECENCY_BLOCKS * kpool) *
                                sizeof(int));
            if (!fs || !cells)
                exit(1);
            for (int p = 0; p < n_pool; p++) {
                const double *kp = ipool + (size_t)p * D;
                double acc = 0;
                for (int h = 0; h < IH; h++) {
                    const double *qh = qidx + (size_t)h * D;
                    double dot = 0;
                    for (int i = 0; i < D; i++)
                        dot += kp[i] * qh[i];
                    acc += (dot > 0 ? dot : 0) * w_idx;
                }
                fs[p] = (float)acc;
            }
            int n_sel = 0;
            q4e_idx_select(fs, n_pool, kpool, q4e_idx_topk, n_cells,
                           cells, &n_sel);
            ref_gqa_cells(q, rK + kvoff, rV + kvoff, cells, n_sel, ra);
            free(fs); free(cells);
        }
        free(kraw); free(qidx);
        for (int h = 0; h < nh; h++)
            for (int d = 0; d < hd; d++) {
                double gt = qg[(size_t)h * 2 * hd + hd + d];
                ra[h * hd + d] /= 1.0 + exp(-gt);
            }
        ref_w_gemv(&w_o[l], ra, blk, E_, QD);
        free(qg); free(q); free(ra);
    }
    for (int c = 0; c < hc; c++) {
        double w = 2.0 / (1.0 + exp(-inj[c]));
        for (int i = 0; i < E_; i++)
            res[(size_t)c * E_ + i] += blk[i] * w;
    }
    ref4e_mix(&w_hc_ffn_norm[l], &w_hc_ffn_down[l], &w_hc_ffn_up[l],
              res, cur, inj, 1);
    /* MoE mixture: router top-k, routed experts, shared expert */
    ref4e_moe(l, cur, blk);
    for (int c = 0; c < hc; c++) {
        double w = 2.0 / (1.0 + exp(-inj[c]));
        for (int i = 0; i < E_; i++)
            res[(size_t)c * E_ + i] += blk[i] * w;
    }
    free(cur); free(blk);
}

/* the qwen4exp trunk over T tokens from position 0; logits of the last one */
static void ref_forward4e(const int *toks, int T, double *logits)
{
    int E_ = cfg->n_embd, hc = q4e_hc;
    int KD = cfg->n_head_kv * cfg->head_dim;
    size_t cf = q35_conv_floats(), sf = q35_ssm_floats();
    double *res = malloc((size_t)hc * E_ * 8);
    double *cur = malloc((size_t)E_ * 8);
    double *rK = calloc((size_t)q35_n_attn * T * KD, 8);
    double *rV = calloc((size_t)q35_n_attn * T * KD, 8);
    double *cst = calloc((size_t)q35_n_rec * cf + 1, 8);
    double *sst = calloc((size_t)q35_n_rec * sf + 1, 8);
    /* indexer caches: per-QSA-layer raw-key ring (2*kpool rows) and
     * pooled-block cache, packed at per-layer offsets (kpool varies) */
    size_t roff[Q4E_MAX_LAYERS], poff[Q4E_MAX_LAYERS];
    size_t rsz = 0, psz = 0;
    for (int l = 0; l < cfg->n_layers; l++) {
        if (q4e_rec[l])
            continue;
        roff[l] = rsz;
        rsz += (size_t)2 * q4e_kpool[l] * q4e_idx_dim;
        poff[l] = psz;
        psz += (size_t)(T / q4e_kpool[l] + 1) * q4e_idx_dim;
    }
    double *ri = calloc(rsz + 1, 8), *rp = calloc(psz + 1, 8);
    /* the shared PLE conv window and the token history (q4o PleState /
     * ple_hist_), reset at position 0 like the device path */
    size_t ph = (size_t)(q4e_ple_conv - 1) * q4e_ple_ngram;
    double *pconv = q4e_ple_ngram ?
                    calloc((size_t)hc * E_ * ph + 1, 8) : NULL;
    int32_t phist[Q4E_MAX_NGRAM];
    for (int s = 0; s < Q4E_MAX_NGRAM; s++)
        phist[s] = -1;
    if (!res || !cur || !rK || !rV || !cst || !sst || !ri || !rp ||
        (q4e_ple_ngram && !pconv))
        exit(1);
    for (int t = 0; t < T; t++) {
        ref_emb_row(toks[t], res);
        for (int c = 1; c < hc; c++)
            memcpy(res + (size_t)c * E_, res, (size_t)E_ * 8);
        if (q4e_ple_ngram) {
            for (int s = q4e_ple_ngram - 1; s > 0; s--)
                phist[s] = phist[s - 1];
            phist[0] = toks[t];
        }
        for (int l = 0; l < cfg->n_layers; l++) {
            double *lc = q4e_rec[l] ? cst + (size_t)q4e_slot[l] * cf : NULL;
            double *ls = q4e_rec[l] ? sst + (size_t)q4e_slot[l] * sf : NULL;
            double *lr = q4e_rec[l] ? NULL : ri + roff[l];
            double *lp = q4e_rec[l] ? NULL : rp + poff[l];
            ref4e_layer(l, res, rK, rV, lc, ls, lr, lp, pconv, phist, t, T);
        }
    }
    ref4e_mix(&w_ohc_norm, &w_ohc_down, &w_ohc_up, res, cur, NULL, 0);
    weight *head = w_output.ti ? &w_output : &w_emb;
    ref_w_gemv(head, cur, logits, cfg->n_vocab, E_);
    free(res); free(cur); free(rK); free(rV); free(cst); free(sst);
    free(ri); free(rp); free(pconv);
}

static void ref_forward(const int *toks, int T, double *logits)
{
    if (is_g4()) {
        ref_forward4(toks, T, logits);
        return;
    }
    if (is_q35()) {
        ref_forward35(toks, T, logits, NULL);
        return;
    }
    if (is_q4e()) {
        ref_forward4e(toks, T, logits);
        return;
    }
    int E_ = cfg->n_embd, FF = cfg->n_ff;
    int QD = cfg->n_head * cfg->head_dim, KD = cfg->n_head_kv * cfg->head_dim;
    int L = cfg->n_layers;
    double *rx = malloc((size_t)T * E_ * 8);
    double *rn = malloc((size_t)T * E_ * 8);
    double *rq = malloc((size_t)T * QD * 8);
    double *rk = malloc((size_t)T * KD * 8);
    double *rv = malloc((size_t)T * KD * 8);
    double *ra = malloc((size_t)T * QD * 8);
    double *rg = malloc((size_t)T * FF * 8);
    double *rh = malloc((size_t)T * FF * 8);
    double *rK = malloc((size_t)L * T * KD * 8);
    double *rV = malloc((size_t)L * T * KD * 8);
    for (int t = 0; t < T; t++)
        ref_emb_row(toks[t], rx + (size_t)t * E_);
    for (int l = 0; l < L; l++) {
        ref_rms(rx, &w_attn_norm[l], rn, T, E_);
        for (int t = 0; t < T; t++) {
            ref_w_gemv(&w_q[l], rn + (size_t)t * E_, rq + (size_t)t * QD, QD, E_);
            ref_w_gemv(&w_k[l], rn + (size_t)t * E_, rk + (size_t)t * KD, KD, E_);
            ref_w_gemv(&w_v[l], rn + (size_t)t * E_, rv + (size_t)t * KD, KD, E_);
            if (ad->qkv_bias) {
                ref_bias(&w_qb[l], rq + (size_t)t * QD, QD);
                ref_bias(&w_kb[l], rk + (size_t)t * KD, KD);
                ref_bias(&w_vb[l], rv + (size_t)t * KD, KD);
            }
        }
        if (ad->qk_norm) {
            ref_rms(rq, &w_q_norm[l], rq, T * cfg->n_head, cfg->head_dim);
            ref_rms(rk, &w_k_norm[l], rk, T * cfg->n_head_kv, cfg->head_dim);
        }
        ref_rope(rq, T * cfg->n_head, cfg->n_head, 0);
        ref_rope(rk, T * cfg->n_head_kv, cfg->n_head_kv, 0);
        memcpy(rK + (size_t)l * T * KD, rk, (size_t)T * KD * 8);
        memcpy(rV + (size_t)l * T * KD, rv, (size_t)T * KD * 8);
        for (int t = 0; t < T; t++) {
            ref_gqa(rq + (size_t)t * QD, rK + (size_t)l * T * KD,
                    rV + (size_t)l * T * KD, ra + (size_t)t * QD, t + 1);
            ref_w_gemv(&w_o[l], ra + (size_t)t * QD, rn + (size_t)t * E_, E_, QD);
            if (ad->post_norms)
                ref_rms(rn + (size_t)t * E_, &w_attn_post_norm[l],
                        rn + (size_t)t * E_, 1, E_);
            for (int j = 0; j < E_; j++)
                rx[(size_t)t * E_ + j] += rn[(size_t)t * E_ + j];
        }
        ref_rms(rx, &w_ffn_norm[l], rn, T, E_);
        for (int t = 0; t < T; t++) {
            ref_w_gemv(&w_gate[l], rn + (size_t)t * E_, rg + (size_t)t * FF, FF, E_);
            ref_w_gemv(&w_up[l], rn + (size_t)t * E_, rh + (size_t)t * FF, FF, E_);
            for (int j = 0; j < FF; j++) {
                double g = rg[(size_t)t * FF + j];
                rg[(size_t)t * FF + j] = g / (1.0 + exp(-g)) * rh[(size_t)t * FF + j];
            }
            ref_w_gemv(&w_down[l], rg + (size_t)t * FF, rn + (size_t)t * E_, E_, FF);
            if (ad->post_norms)
                ref_rms(rn + (size_t)t * E_, &w_ffn_post_norm[l],
                        rn + (size_t)t * E_, 1, E_);
            for (int j = 0; j < E_; j++)
                rx[(size_t)t * E_ + j] += rn[(size_t)t * E_ + j];
        }
    }
    ref_rms(rx, &w_out_norm, rn, T, E_);
    weight *head = w_output.ti ? &w_output : &w_emb;
    ref_w_gemv(head, rn + (size_t)(T - 1) * E_, logits, cfg->n_vocab, E_);
    if (E.final_softcap > 0) {
        double cap = E.final_softcap;
        for (int i = 0; i < cfg->n_vocab; i++)
            logits[i] = cap * tanh(logits[i] / cap);
    }
    free(rx); free(rn); free(rq); free(rk); free(rv); free(ra);
    free(rg); free(rh); free(rK); free(rV);
}

/* ---------------- device alloc / free ---------------- */

static int kv_alloc(int with_batch, int T)
{
    /* qwen35 / qwen4exp: KV slots for the full attention layers only */
    size_t kvn = (size_t)((is_q35() || is_q4e()) ?
                          q35_n_attn + q35_mtp : cfg->n_layers) *
                 kv_layer_stride();
    dK = allocf(kvn);
    dV = allocf(kvn);
    CHECK(kuMemsetD32(dK, 0, kvn));
    CHECK(kuMemsetD32(dV, 0, kvn));
    int E_ = cfg->n_embd, FF = cfg->n_ff;
    int QD = cfg->n_head * cfg->head_dim, KD = cfg->n_head_kv * cfg->head_dim;
    dx = allocf(E_); dxn = allocf(E_); dq = allocf(QD);
    dqkv = allocf(QD + 2 * KD);
    dao = allocf(QD); dao2 = allocf(E_); dx2 = allocf(E_);
    dxn2 = allocf(E_); dgate = allocf(FF); d_up = allocf(FF);
    dgu = allocf(2 * FF); dhid = allocf(FF);
    dff = allocf(E_); dxa = allocf(E_); dxb = allocf(E_);
    dlogits = allocf(cfg->n_vocab);
    CHECK(kuMemAlloc(&d_greedy, greedy_row_bytes()));
    CHECK(kuMemAlloc(&d_greedy2, (size_t)(T > 8 ? T : 8) * greedy_row_bytes()));
    /* split-attention scores/weights scratch: [heads, ctx_max] floats,
     * written by attention_gqa_scores and consumed in-place by softmax/out;
     * plus [heads] maxv + [heads] sums for the split softmax */
    CHECK(kuMemAlloc(&d_gqa_scratch,
                     ((size_t)cfg->n_head * ctx_max + 2 * cfg->n_head) *
                     sizeof(float)));
    /* split-K GEMV partials: [max rows, 8 chunks] floats; split rmsnorm
     * scratch: [rows, C] chunk sums followed by [rows] inv at a fixed
     * offset (rows_max * C_max) so both fit one allocation */
    {
        int maxN = FF > (int)cfg->n_vocab ? FF : (int)cfg->n_vocab;
        if (maxN < E_)
            maxN = E_;
        sk_part_cap = maxN * 8;
        CHECK(kuMemAlloc(&d_sk_part, (size_t)sk_part_cap * sizeof(float)));
        rms_scratch_rows = T > 8 ? T : 8;
        rms_c_max = (E_ + 31) / 32;
        CHECK(kuMemAlloc(&d_rms_part,
                         (size_t)rms_scratch_rows * (rms_c_max + 1) *
                         sizeof(float)));
    }
    d_ff_ones = upload_const(1.0f, cfg->head_dim / 2);
    if (is_g4()) {
        d_zeros = allocf((size_t)E_);
        CHECK(kuMemsetD32(d_zeros, 0, (size_t)E_));
    }
    /* scale rows tiled so a flat T-row mul stays in bounds */
    d_escale = upload_const(sqrtf((float)E_), (T > 8 ? T : 8) * E_);
    /* row-lookup scratch: T contiguous rows so a T-token step copies all
     * rows first and decodes them in one launch; the huge embd/PLE
     * segments would otherwise pay a multi-ms attach per launch */
    if (!q4_packed && !q6_packed) {
        size_t rb = 0;
        if (w_emb.ti->type == GGML_TYPE_Q4_K)
            rb = (size_t)(E_ / 256) * 144;
        else if (w_emb.ti->type == GGML_TYPE_Q6_K)
            rb = (size_t)(E_ / 256) * (q6_pad ? 212 : 210);
        if (rb)
            CHECK(kuMemAlloc(&d_emb_src, (rb * (size_t)(T > 8 ? T : 8) + 15) & ~(size_t)15));
    }
    if (is_g4()) {
        size_t bytes = row_bytes(&w_ple_emb, cfg->n_layers * g4_ple) * (T > 8 ? T : 8);
        g4_ple_raw = malloc(bytes);
        if (!g4_ple_raw) {
            printf("llm: oom gemma4 PLE scratch\n");
            return 0;
        }
#ifndef LLM_HOST
        CHECK(kuMemAlloc(&d_ple_src, bytes));
#endif
    }
    if (ad->rope == ROPE_PAIR && f_q4q6k_gemv3r_rope && q4_packed && q6_packed &&
        !ad->fused_qkv && !ad->qkv_bias && !ad->qk_norm) {
        int hd = cfg->head_dim, n = ctx_max * hd;
        const float *ff = E.has_rope_freqs ?
                          (const float *)weight_host(&w_rope_freqs) : NULL;
        float *h = malloc((size_t)n * 4);
        for (int pos = 0; pos < ctx_max; pos++) {
            for (int j = 0; j < hd / 2; j++) {
                float freq = powf(cfg->rope_theta, -(float)(2 * j) / hd);
                if (ff)
                    freq /= ff[j];
                float ang = (float)pos * freq;
                h[pos * hd + 2 * j] = cosf(ang);
                h[pos * hd + 2 * j + 1] = sinf(ang);
            }
        }
        d_rope_cs = allocf(n);
        CHECK(kuMemcpyHtoD(d_rope_cs, h, (size_t)n * 4));
        free(h);
    }
    if (with_batch) {
        bx = allocf((size_t)T * E_); bxn = allocf((size_t)T * E_);
        bq = allocf((size_t)T * QD);
        /* two-token verification writes T packed q/k/v rows at once */
        bqkv = allocf((size_t)T * (QD + 2 * KD));
        bao = allocf((size_t)T * QD);
        bx2 = allocf((size_t)T * E_); bxn2 = allocf((size_t)T * E_);
        bg = allocf((size_t)T * FF); bu = allocf((size_t)T * FF);
        bgu = allocf((size_t)T * 2 * FF);
        bh = allocf((size_t)T * FF); bf = allocf((size_t)T * E_);
        bl = allocf((size_t)(T > 16 ? 16 : T) * cfg->n_vocab);
        bxm = allocf((size_t)T * E_);
    }
    if (is_g4()) {
        int LP = cfg->n_layers * g4_ple;
        int g4_T = T > 8 ? T : 8;
        g4ple = allocf((size_t)g4_T * LP);
        g4u = allocf((size_t)g4_T * LP);
        d_ple_scale = upload_const(sqrtf((float)g4_ple / 2.0f), g4_T * LP);
        d_ones4 = upload_const(1.0f, cfg->n_head_kv * cfg->head_dim);
    }
    if (is_q35() || is_q4e()) {
        /* q35_forward / q4e_forward run on the batch scratch: T-row buffers */
        if (!with_batch)
            return 0;
        int C = (2 * q35_hk + q35_hv) * q35_S, VD = q35_hv * q35_S;
        q35_conv = allocf((size_t)q35_n_rec * q35_conv_floats() + 1);
        q35_ssm = allocf((size_t)q35_n_rec * q35_ssm_floats() + 1);
        bc35 = allocf((size_t)T * C);
        bz35 = allocf((size_t)T * VD);
        bal35 = allocf((size_t)T * q35_hv);
        bbe35 = allocf((size_t)T * q35_hv);
        bo35 = allocf((size_t)T * VD);
        bqg35 = allocf((size_t)T * QD);
        q35_conv_snap = allocf((size_t)q35_n_rec * (Q35_VERIFY_T - 1) *
                               q35_conv_floats() + 1);
        q35_ssm_snap = allocf((size_t)q35_n_rec * (Q35_VERIFY_T - 1) *
                              q35_ssm_floats() + 1);
        q35_last_T = 0;
        if (is_q35() && q35_mtp) {
            q35_hrows = allocf((size_t)T * E_);
            q35_hprev = allocf((size_t)E_);
            q35_hin = allocf((size_t)T * E_);
            q35_cat = allocf((size_t)T * 2 * E_);
            CHECK(kuMemsetD32(q35_hprev, 0, (size_t)E_));
        }
        /* prompt-reuse checkpoints: LLM_CKPT of them (0 keeps only the
         * live state); qwen4exp has no checkpoint resume yet (stage 1) */
        if (is_q35()) {
            const char *cn = getenv("LLM_CKPT");
            q35_n_ck = cn ? atoi(cn) : 4;
            if (q35_n_ck < 0)
                q35_n_ck = 0;
            if (q35_n_ck > Q35_CKPT_MAX)
                q35_n_ck = Q35_CKPT_MAX;
            for (int i = 0; i < q35_n_ck; i++) {
                q35_ck[i].pos = 0;
                q35_ck[i].conv = allocf((size_t)q35_n_rec * q35_conv_floats() + 1);
                q35_ck[i].ssm = allocf((size_t)q35_n_rec * q35_ssm_floats() + 1);
                q35_ck[i].h = q35_mtp ? allocf((size_t)E_) : 0;
            }
        }
        q35_live = -1;
        q35_mtp_cov = 0;
    }
    if (is_q4e()) {
        /* wide residual planes + the host mirrors the hc ops run on */
        int HCD = q4e_hc * E_;
        q4e_res = allocf((size_t)HCD);
        q4e_xn = allocf((size_t)HCD);
        q4e_dlo = allocf((size_t)q4e_lo + q4e_hc);
        q4e_act = allocf((size_t)q4e_lo);
        q4e_gate = allocf((size_t)HCD);
        q4e_hres = malloc((size_t)HCD * 4);
        q4e_hxn = malloc((size_t)HCD * 4);
        q4e_hgate = malloc((size_t)HCD * 4);
        q4e_hcur = malloc((size_t)E_ * 4);
        q4e_hblk = malloc((size_t)E_ * 4);
        q4e_hlo = malloc((size_t)(q4e_lo + q4e_hc) * 4);
        q4e_hact = malloc((size_t)q4e_lo * 4);
        if (!q4e_hres || !q4e_hxn || !q4e_hgate || !q4e_hcur || !q4e_hblk ||
            !q4e_hlo || !q4e_hact) {
            printf("llm: oom qwen4exp scratch\n");
            return 0;
        }
        /* MoE correctness-path scratch: one expert's gate+up F32 rows (the
         * down rows reuse the front), the projection vectors sized for the
         * larger of routed / shared FF, and the host gather buffers */
        int FFM = cfg->n_ff > q4e_ff_sh ? cfg->n_ff : q4e_ff_sh;
        int MO = 2 * FFM > E_ ? 2 * FFM : E_;
        q4e_mw = allocf((size_t)2 * E_ * cfg->n_ff);
        q4e_mo = allocf((size_t)2 * FFM);
        q4e_mh = allocf((size_t)FFM);
        q4e_md = allocf((size_t)E_);
        q4e_ml = allocf((size_t)q4e_n_expert);
        /* device-router outputs: k ids + k renormalized weights (tiny) */
        CHECK(kuMemAlloc(&q4e_rids, (size_t)q4e_n_used * 4));
        q4e_rw = allocf((size_t)q4e_n_used);
        q4e_hf = malloc((size_t)2 * E_ * cfg->n_ff * 4);
        q4e_ho = malloc((size_t)MO * 4);
        q4e_hh = malloc((size_t)FFM * 4);
        q4e_hd = malloc((size_t)q4e_n_used * E_ * 4);
        q4e_hmoe = malloc((size_t)E_ * 4);
        q4e_hlog = malloc((size_t)q4e_n_expert * 4);
        /* q4e_hraw holds a whole [gate][up][down] expert slot: the stage-9
         * quantized path gathers the three GGUF slices into the pool layout
         * before the single HtoD (the F32 path still reads one part at a
         * time into its front) */
        uint64_t raw = 0;
        int any_iq = 0;
        for (int l = 0; l < cfg->n_layers; l++) {
            uint64_t slotb = q4e_exps[l][0].nbytes + q4e_exps[l][1].nbytes +
                             q4e_exps[l][2].nbytes;
            if (slotb > raw)
                raw = slotb;
            if (q4e_iq_layer(l))
                any_iq = 1;
        }
        q4e_hraw = malloc((size_t)raw);
        if (!q4e_hf || !q4e_ho || !q4e_hh || !q4e_hd || !q4e_hmoe ||
            !q4e_hlog || !q4e_hraw) {
            printf("llm: oom qwen4exp MoE scratch\n");
            return 0;
        }
        /* stage-9 i-quant GEMV: quantized expert staging + uploaded
         * codebooks (only when a kernel and matching i-quant experts are
         * both present; grids are kernel params, not device globals) */
        if (any_iq) {
            CHECK(kuMemAlloc(&q4e_mq, (size_t)raw));
            int need_ks = 0, need_nl = 0;
            for (int i = 0; i < N_IQ_GEMV; i++) {
                iq_gemv_desc *d = &iq_gemvs[i];
                if (!d->f)
                    continue;
                CHECK(kuMemAlloc(&d->dgrid, d->grid_bytes));
                CHECK(kuMemcpyHtoD(d->dgrid, d->grid(), d->grid_bytes));
                if (d->ksigns)
                    need_ks = 1;
                if (d->type == GGML_TYPE_IQ4_XS ||
                    d->type == GGML_TYPE_IQ4_NL)
                    need_nl = 1;
            }
            if (need_ks) {
                CHECK(kuMemAlloc(&d_ksigns, 128));
                CHECK(kuMemcpyHtoD(d_ksigns, ggml_ksigns_iq2xs(), 128));
            }
            if (need_nl) {
                CHECK(kuMemAlloc(&d_iq4nl, 16));
                CHECK(kuMemcpyHtoD(d_iq4nl, ggml_kvalues_iq4nl(), 16));
            }
            /* group GEMV staging (q4o matvec_group): all k selected
             * experts' quantized slots in ONE device buffer plus the
             * count*rows activation planes and the offset arrays */
            int any_group = 0;
            for (int i = 0; i < N_IQ_GEMV; i++)
                if (iq_gemvs[i].gf)
                    any_group = 1;
            if (any_group) {
                size_t kg = (size_t)q4e_n_used;
                CHECK(kuMemAlloc(&q4e_mqg, kg * (size_t)raw));
                q4e_mog = allocf(kg * 2 * FFM);
                q4e_mhg = allocf(kg * FFM);
                q4e_mdg = allocf(kg * E_);
                CHECK(kuMemAlloc(&d_woff, Q4E_MAX_USED * 4));
                CHECK(kuMemAlloc(&d_xoff, Q4E_MAX_USED * 4));
                q4e_hrawg = malloc(kg * (size_t)raw);
                q4e_hog = malloc(kg * 2 * FFM * 4);
                q4e_hhg = malloc(kg * FFM * 4);
                if (!q4e_hrawg || !q4e_hog || !q4e_hhg) {
                    printf("llm: oom qwen4exp group GEMV scratch\n");
                    return 0;
                }
            }
        }
        /* lightning-indexer state (stage 4): per-QSA-layer raw-key ring
         * (2*kpool rows) and pooled-block cache, the projection outputs and
         * the cell-list gather buffers.  n_sel <= top_k + kpool - 1 +
         * Q4E_RECENCY_BLOCKS*kpool (top blocks + tail + forced recency). */
        int kpm = 0;
        for (int l = 0; l < cfg->n_layers; l++)
            if (!q4e_rec[l] && q4e_kpool[l] > kpm)
                kpm = q4e_kpool[l];
        q4e_cells_max = q4e_idx_topk + kpm - 1 + Q4E_RECENCY_BLOCKS * kpm;
        for (int l = 0; l < cfg->n_layers; l++) {
            if (q4e_rec[l])
                continue;
            int kp = q4e_kpool[l];
            q4e_iring[l] = malloc((size_t)2 * kp * q4e_idx_dim * 4);
            q4e_ipool[l] = calloc((size_t)(ctx_max / kp + 1) * q4e_idx_dim, 4);
            if (!q4e_iring[l] || !q4e_ipool[l]) {
                printf("llm: oom qwen4exp indexer state\n");
                return 0;
            }
        }
        q4e_ik = allocf((size_t)q4e_idx_dim);
        q4e_iq = allocf((size_t)q4e_idx_dim * q4e_idx_heads);
        q4e_gK = allocf((size_t)q4e_cells_max * KD);
        q4e_gV = allocf((size_t)q4e_cells_max * KD);
        q4e_hik = malloc((size_t)q4e_idx_dim * 4);
        q4e_hiq = malloc((size_t)q4e_idx_dim * q4e_idx_heads * 4);
        q4e_hscore = malloc((size_t)(ctx_max / 2 + 1) * 4);
        q4e_hcells = malloc((size_t)q4e_cells_max * sizeof(int));
        if (!q4e_hik || !q4e_hiq || !q4e_hscore || !q4e_hcells) {
            printf("llm: oom qwen4exp indexer scratch\n");
            return 0;
        }
        /* stage-9 device indexer scratch (idx_pool / idx_scores): the raw
         * block staging row set, the normed+roped query, the score plane,
         * and per-QSA-layer the device pooled mirror + resident F32 norm
         * weights.  Absent kernels leave these 0: the host path runs. */
        if (f_idx_pool && f_idx_scores &&
            q4e_idx_dim * q4e_idx_heads <= Q4E_IDX_MAX_Q) {
            q4e_iraw = allocf((size_t)kpm * q4e_idx_dim);
            q4e_iqn = allocf((size_t)q4e_idx_dim * q4e_idx_heads);
            q4e_dscore = allocf((size_t)(ctx_max / 2 + 1));
            for (int l = 0; l < cfg->n_layers; l++) {
                if (q4e_rec[l])
                    continue;
                int kp = q4e_kpool[l];
                q4e_dipool[l] = allocf((size_t)(ctx_max / kp + 1) *
                                       q4e_idx_dim);
                q4e_dkn[l] = allocf((size_t)q4e_idx_dim);
                q4e_dqn[l] = allocf((size_t)q4e_idx_dim);
                CHECK(kuMemcpyHtoD(q4e_dkn[l], weight_host(&w_idx_kn[l]),
                                   (size_t)q4e_idx_dim * 4));
                CHECK(kuMemcpyHtoD(q4e_dqn[l], weight_host(&w_idx_qn[l]),
                                   (size_t)q4e_idx_dim * 4));
                q4e_dipool_n[l] = 0;
            }
        }
        /* PLE n-gram scratch (stage 6): the shared conv window and history,
         * the gathered rows / GEMV staging and the host gate/conv buffers */
        if (q4e_ple_ngram) {
            size_t hist = (size_t)(q4e_ple_conv - 1) * q4e_ple_ngram;
            uint32_t bs = ggml_block_size(w_ple_emb.ti->type);
            uint32_t tsz = ggml_type_size(w_ple_emb.ti->type);
            q4e_ple_dx = allocf((size_t)E_);
            q4e_ple_kd = allocf((size_t)HCD);
            q4e_ple_vd = allocf((size_t)E_);
            q4e_ple_convst = calloc((size_t)HCD * hist, 4);
            q4e_ple_embf = malloc((size_t)E_ * 4);
            q4e_ple_kh = malloc((size_t)HCD * 4);
            q4e_ple_vh = malloc((size_t)E_ * 4);
            q4e_ple_kn = malloc((size_t)HCD * 4);
            q4e_ple_qn = malloc((size_t)HCD * 4);
            q4e_ple_g = malloc((size_t)HCD * 4);
            q4e_ple_n = malloc((size_t)HCD * 4);
            q4e_ple_co = malloc((size_t)HCD * 4);
            q4e_ple_cw = malloc((size_t)q4e_ple_conv * HCD * 4);
            q4e_ple_raw = malloc((size_t)q4e_ple_dim / bs * tsz);
            if (!q4e_ple_convst || !q4e_ple_embf || !q4e_ple_kh ||
                !q4e_ple_vh || !q4e_ple_kn || !q4e_ple_qn || !q4e_ple_g ||
                !q4e_ple_n || !q4e_ple_co || !q4e_ple_cw || !q4e_ple_raw) {
                printf("llm: oom qwen4exp PLE scratch\n");
                return 0;
            }
            q4e_ple_reset();
        }
    }
    return 1;
}

static void dev_free(int with_batch)
{
    CUdeviceptr ps[] = { dK, dV, dx, dxn, dq, dqkv, dao, dao2, dx2, dxn2,
        dgate, d_up, dgu, dhid, dff, dxa, dxb, dlogits, d_ff_ones, d_escale };
    for (size_t i = 0; i < sizeof(ps) / sizeof(ps[0]); i++)
        CHECK(kuMemFree(ps[i]));
    if (d_rope_cs) {
        CHECK(kuMemFree(d_rope_cs));
        d_rope_cs = 0;
    }
    if (d_zeros) {
        CHECK(kuMemFree(d_zeros));
        d_zeros = 0;
    }
    if (rms_add_scratch) {
        CHECK(kuMemFree(rms_add_scratch));
        rms_add_scratch = 0;
        rms_add_scratch_sz = 0;
    }
    if (w_stream_dev[0]) {
        for (int i = 0; i < W_STREAM_RING_MAX; i++) {
            if (w_stream_dev[i]) {
                CHECK(kuMemFree(w_stream_dev[i]));
                w_stream_dev[i] = 0;
            }
        }
        w_stream_floats = 0;
        w_stream_next = 0;
        w_stream_live = 0;
        free(w_stream_host);
        w_stream_host = NULL;
    }
    if (d_emb_src) {
        CHECK(kuMemFree(d_emb_src));
        d_emb_src = 0;
    }
    free(g4_ple_raw);
    g4_ple_raw = NULL;
    if (d_ple_src) {
        CHECK(kuMemFree(d_ple_src));
        d_ple_src = 0;
    }
    if (is_q35() || is_q4e()) {
        CUdeviceptr qs[] = { q35_conv, q35_ssm, bc35, bz35, bal35, bbe35,
                             bo35, bqg35, q35_conv_snap, q35_ssm_snap };
        for (size_t i = 0; i < sizeof(qs) / sizeof(qs[0]); i++)
            CHECK(kuMemFree(qs[i]));
        q35_conv = q35_ssm = bc35 = bz35 = bal35 = bbe35 = bo35 = bqg35 = 0;
        q35_conv_snap = q35_ssm_snap = 0;
        if (q35_mtp) {
            CUdeviceptr ms[] = { q35_hrows, q35_hprev, q35_hin, q35_cat };
            for (size_t i = 0; i < sizeof(ms) / sizeof(ms[0]); i++)
                CHECK(kuMemFree(ms[i]));
            q35_hrows = q35_hprev = q35_hin = q35_cat = 0;
        }
        for (int i = 0; i < q35_n_ck; i++) {
            CHECK(kuMemFree(q35_ck[i].conv));
            CHECK(kuMemFree(q35_ck[i].ssm));
            if (q35_ck[i].h)
                CHECK(kuMemFree(q35_ck[i].h));
        }
        memset(q35_ck, 0, sizeof(q35_ck));
        q35_n_ck = 0;
        q35_live = -1;
    }
    if (is_q4e()) {
        CUdeviceptr es[] = { q4e_res, q4e_xn, q4e_dlo, q4e_act, q4e_gate,
                             q4e_mw, q4e_mo, q4e_mh, q4e_md, q4e_ml,
                             q4e_rids, q4e_rw,
                             q4e_ik, q4e_iq, q4e_gK, q4e_gV };
        for (size_t i = 0; i < sizeof(es) / sizeof(es[0]); i++)
            CHECK(kuMemFree(es[i]));
        q4e_res = q4e_xn = q4e_dlo = q4e_act = q4e_gate = 0;
        q4e_mw = q4e_mo = q4e_mh = q4e_md = q4e_ml = 0;
        q4e_rids = q4e_rw = 0;
        q4e_ik = q4e_iq = q4e_gK = q4e_gV = 0;
        if (q4e_mq) {
            CHECK(kuMemFree(q4e_mq));
            q4e_mq = 0;
            for (int i = 0; i < N_IQ_GEMV; i++) {
                if (iq_gemvs[i].dgrid) {
                    CHECK(kuMemFree(iq_gemvs[i].dgrid));
                    iq_gemvs[i].dgrid = 0;
                }
            }
            if (d_ksigns) {
                CHECK(kuMemFree(d_ksigns));
                d_ksigns = 0;
            }
            if (d_iq4nl) {
                CHECK(kuMemFree(d_iq4nl));
                d_iq4nl = 0;
            }
        }
        if (q4e_mqg) {
            CUdeviceptr gs[] = { q4e_mqg, q4e_mog, q4e_mhg, q4e_mdg,
                                 d_woff, d_xoff };
            for (size_t i = 0; i < sizeof(gs) / sizeof(gs[0]); i++)
                CHECK(kuMemFree(gs[i]));
            q4e_mqg = q4e_mog = q4e_mhg = q4e_mdg = d_woff = d_xoff = 0;
        }
        if (q4e_iraw) {
            CUdeviceptr is[] = { q4e_iraw, q4e_iqn, q4e_dscore };
            for (size_t i = 0; i < sizeof(is) / sizeof(is[0]); i++)
                CHECK(kuMemFree(is[i]));
            q4e_iraw = q4e_iqn = q4e_dscore = 0;
            for (int l = 0; l < Q4E_MAX_LAYERS; l++) {
                if (q4e_dipool[l]) {
                    CHECK(kuMemFree(q4e_dipool[l]));
                    CHECK(kuMemFree(q4e_dkn[l]));
                    CHECK(kuMemFree(q4e_dqn[l]));
                }
                q4e_dipool[l] = q4e_dkn[l] = q4e_dqn[l] = 0;
                q4e_dipool_n[l] = 0;
            }
        }
        if (q4e_ple_dx) {
            CHECK(kuMemFree(q4e_ple_dx));
            CHECK(kuMemFree(q4e_ple_kd));
            CHECK(kuMemFree(q4e_ple_vd));
            q4e_ple_dx = q4e_ple_kd = q4e_ple_vd = 0;
        }
    }
    if (with_batch) {
        CUdeviceptr bs[] = { bx, bxn, bq, bqkv, bao, bx2, bxn2, bg, bu,
            bgu, bh, bf, bl, bxm };
        for (size_t i = 0; i < sizeof(bs) / sizeof(bs[0]); i++)
            CHECK(kuMemFree(bs[i]));
    }
    if (is_g4()) {
        CHECK(kuMemFree(g4ple));
        CHECK(kuMemFree(g4u));
        CHECK(kuMemFree(d_ple_scale));
        CHECK(kuMemFree(d_ones4));
    }
}

static int kuda_setup(const char *cubin_path)
{
    double kt0 = now_ms(), ktc = 0, ktm = 0, ktf = 0;
    const char *cap = getenv("KUDA_GEMV_WARPS");
    if (cap && *cap) {
        int v = atoi(cap);
        if (v < 16 || v > 2048) {
            printf("llm: KUDA_GEMV_WARPS must be 16..2048\n");
            return 0;
        }
        gemv_warp_cap = v;
        gemv_mx_warp_cap = v;
        printf("llm: GEMV warp cap %d\n", v);
    }
    CHECK(kuInit(0));
    int ndev = 0;
    CHECK(kuDeviceGetCount(&ndev));
    if (ndev == 0) {
        printf("llm: no device\n");
        return 0;
    }
    CUdevice dev;
    CHECK(kuDeviceGet(&dev, 0));
    char name[128];
    CHECK(kuDeviceGetName(name, sizeof(name), dev));
    printf("llm: device 0: %s\n", name);
    {
        int max_block = 0;
        if (kuDeviceGetAttribute(&max_block, KU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
                                 dev) == KUDA_SUCCESS && max_block > 0)
            launch_block_max = max_block;
    }
    if (!cap || !*cap) {
        int warp_size = 0;
        if (kuDeviceGetAttribute(&warp_size, KU_DEVICE_ATTRIBUTE_WARP_SIZE, dev) == KUDA_SUCCESS &&
            warp_size == 64) {
            gemv_warp_cap = 1024;
            gemv_mx_warp_cap = 1024;
        }
    }
    CHECK(kuCtxCreate(&ctx_handle, 0, dev));
    CHECK(kuStreamCreate(&stream, KU_STREAM_DEFAULT));
    ktc = now_ms();
#ifdef LLM_HOST
    /* host selftest: a prebuilt cubin may predate kernels (the qwen35 /
     * qwen4exp delta-net ops).  LLM_SIM_OPS=1 loads the sim descriptor with
     * the current C twins instead of the binary image. */
    if (getenv("LLM_SIM_OPS"))
        CHECK(kuModuleLoadData(&mod_handle, &kuda_sim_module_ops));
    else
#endif
    CHECK(kuModuleLoad(&mod_handle, cubin_path));
    ktm = now_ms();
    CUmodule mod = mod_handle;
    CHECK(kuModuleGetFunction(&f_rms, mod, "rmsnorm"));
    CHECK(kuModuleGetFunction(&f_gemv, mod, "gemv"));
    CHECK(kuModuleGetFunction(&f_silu, mod, "silu"));
    CHECK(kuModuleGetFunction(&f_add, mod, "vec_add"));
    CHECK(kuModuleGetFunction(&f_mul, mod, "vec_mul"));
    const char *rope_name = ad->rope == ROPE_PAIR ? "rope_scaled" :
                            E.has_rope_freqs ? "rope_neox_scaled" : "rope_neox";
    CHECK(kuModuleGetFunction(&f_rope, mod, rope_name));
    CHECK(kuModuleGetFunction(&f_gqa, mod, "attention_decode_gqa"));
    if (E.attn_softcap > 0)
        CHECK(kuModuleGetFunction(&f_gqa_sc, mod, "attention_decode_gqa_sc"));
    if (is_q35() || is_q4e()) {
        static const struct { CUfunction *f; const char *name; } q35k[] = {
            { &f_ssm_conv, "ssm_conv_silu" }, { &f_gdn, "gdn_step" },
            { &f_rope_part, "rope_neox_part" },
            { &f_sigmoid_mul, "sigmoid_mul" },
        };
        for (unsigned i = 0; i < sizeof(q35k) / sizeof(q35k[0]); i++)
            if (kuModuleGetFunction(q35k[i].f, mod, q35k[i].name) !=
                KUDA_SUCCESS) {
                printf("llm: %s needs kernel %s, absent from %s\n",
                       ad->arch, q35k[i].name, cubin_path);
                return 0;
            }
    }
    static const struct { CUfunction *f; const char *name; } opt[] = {
        { &f_add_rms, "add_rmsnorm" }, { &f_silu_mul, "silu_mul" },
        { &f_rope_qk, "rope_qk" }, { &f_rope_plain, "rope_neox" },
        { &f_q4k_gemv3, "q4k_gemv3" },
        { &f_q4k_gemv3p, "q4k_gemv3p" },
        { &f_q6k_gemv3, "q6k_gemv3" }, { &f_gqa2, "attention_decode_gqa2" },
        { &f_gqa2w, "attention_decode_gqa2w" },
        { &f_q4k_gemvr, "q4k_gemvr" }, { &f_q4k_gemv3r, "q4k_gemv3r" },
        { &f_q4k_rowr, "q4k_rowr" }, { &f_q6k_gemvr, "q6k_gemvr" },
        { &f_q6k_gemv3r, "q6k_gemv3r" }, { &f_q6k_rowr, "q6k_rowr" },
        { &f_q6k_gemvw, "q6k_gemvw" }, { &f_q6k_roww, "q6k_roww" },
        { &f_q4q6k_gemv3r, "q4q6k_gemv3r" },
        { &f_q4q6k_gemv3r_rope, "q4q6k_gemv3r_rope" },
        { &f_q4k_gemv3r_rope, "q4k_gemv3r_rope" },
        { &f_argmax, "argmax_f32" },
        { &f_argmax_parts, "argmax_f32_parts" },
        { &f_route, "route_topk" },
        { &f_idx_pool, "idx_pool" }, { &f_idx_scores, "idx_scores" },
        { &f_q8_0_gemv, "q8_0_gemv" }, { &f_q5k_gemv, "q5k_gemv" },
        { &f_q8_0_row, "q8_0_row" },
        { &f_q5k_row, "q5k_row" }, { &f_gelu, "gelu" },
        { &f_scale, "scale_f32" },
        { &f_gelu_mul, "gelu_mul" }, { &f_rms_add, "rms_add" },
        { &f_rms_add_scale, "rms_add_scale" },
        { &f_q4k_r8s1, "q4k_gemvr8s1" },
        { &f_gqa4_rows, "attention_decode_gqa4_rows" },
        { &f_rms_add_scale_norm, "rms_add_scale_norm" },
        { &f_gelu_mul_rows, "gelu_mul_rows" },
        { &f_rms_rope_qk, "rms_rope_qk" },
        { &f_rms_rope_qkv, "rms_rope_qkv" },
        { &f_f32_gelu, "gemv_f32_gelu" },
        { &f_gqa3, "attention_decode_gqa3" },
        { &f_gqa3_hd64, "attention_decode_gqa3_hd64" },
        { &f_gqa_sp, "attention_gqa_scores" },
        { &f_gqa_sm, "attention_gqa_softmax" },
        { &f_gqa_ov, "attention_gqa_out" },
        { &f_gqa_sm_max, "attention_gqa_sm_max" },
        { &f_gqa_sm_exp, "attention_gqa_sm_exp" },
        { &f_gqa_sm_sum, "attention_gqa_sm_sum" },
        { &f_gqa_sm_apply, "attention_gqa_sm_apply" },
        { &f_q4k_sk, "q4k_gemv_sk" }, { &f_q6k_sk, "q6k_gemv_sk" },
        { &f_sk_red, "gemv_sk_red" },
        { &f_rms_ss, "rmsnorm_ss" }, { &f_rms_inv, "rmsnorm_inv" },
        { &f_rms_apply, "rmsnorm_apply" },

        { &f_qkv_an, "q4k_gemv3r_rope_an" },
        { &f_qkv46_an, "q4q6k_gemv3r_rope_an" },
        { &f_ffn_an, "q4k_ffn_an" },
        { &f_qkv_an_2560, "q4k_gemv3r_rope_an_2560" },
        { &f_qkv46_an_2560, "q4q6k_gemv3r_rope_an_2560" },
        { &f_ffn_an_2560, "q4k_ffn_an_2560" },
        { &f_qk_rope_qc_an, "q4k_qk_rope_an" },
        { &f_qk_qc_an, "q4k_qk_an" },
        { &f_q6k_an_qc_an, "q6k_gemv_an" },
        { &f_ffn46_qc_an, "q4q6k_ffn_an" },
        { &f_q4k_gemv2, "q4k_gemv2" }, { &f_q6k_gemv2, "q6k_gemv2" },
        { &f_q4k_gemv3x2, "q4k_gemv3x2" },
        { &f_q4k_gemvc3, "q4k_gemvc3" }, { &f_q4k_gemvc3s1, "q4k_gemvc3s1" },
        { &f_q4k_gemv2r, "q4k_gemv2r" }, { &f_q4k_gemvc3r, "q4k_gemvc3r" },
        { &f_q4k_gemvc8r, "q4k_gemvc8r" },
        { &f_q6k_gemv2r, "q6k_gemv2r" }, { &f_q6k_gemvc3r, "q6k_gemvc3r" },
        { &f_q6k_gemvc8r, "q6k_gemvc8r" },
        { &f_q4k_gemvc6r, "q4k_gemvc6r" }, { &f_q4k_gemvc7r, "q4k_gemvc7r" },
        { &f_q4k_gemvc8r, "q4k_gemvc8r" },
        { &f_q4k_gemvc8r2, "q4k_gemvc8r2" },
        { &f_q6k_gemvc6r, "q6k_gemvc6r" }, { &f_q6k_gemvc7r, "q6k_gemvc7r" },
        { &f_q6k_gemvc8r, "q6k_gemvc8r" },
        { &f_q6k_gemvc3, "q6k_gemvc3" },
        { &f_add_rms_rows, "add_rmsnorm_rows" },
        { &f_gqa_rows, "attention_decode_gqa_rows" },
        { &f_gqa_prefill_rows, "attention_prefill_gqa_rows" },
        { &f_q4_0_gemv, "q4_0_gemv" }, { &f_q4_0_gemv2, "q4_0_gemv2" },
        { &f_q4_0_gemvc3, "q4_0_gemvc3" }, { &f_q4_0_gemv3, "q4_0_gemv3" },
        { &f_q4_0_gemv3x2, "q4_0_gemv3x2" }, { &f_q4_0_row, "q4_0_row" },
        { &f_q4_1_gemv, "q4_1_gemv" }, { &f_q4_1_gemv2, "q4_1_gemv2" },
        { &f_q4_1_gemvc3, "q4_1_gemvc3" },
        { &f_q5k_gemv, "q5k_gemv" }, { &f_q8_0_gemv, "q8_0_gemv" },
        { &f_q4_0_gemm, "q4_0_gemm" }, { &f_q4_1_gemm, "q4_1_gemm" },
        { &f_q4k_gemm, "q4k_gemm" }, { &f_q5k_gemm, "q5k_gemm" },
        { &f_q6k_gemm, "q6k_gemm" }, { &f_q8_0_gemm, "q8_0_gemm" },
        { &f_k3_prepack, "k3_prepack" },
    };
    for (unsigned i = 0; i < sizeof(opt) / sizeof(opt[0]); i++)
        if (kuModuleGetFunction(opt[i].f, mod, opt[i].name) != KUDA_SUCCESS)
            *opt[i].f = NULL;
    {
        const char *e = getenv("LLM_GQA_SPLIT");
        gqa_split_on = f_gqa_sp && f_gqa_sm && f_gqa_ov &&
            (e ? e[0] == '1' : strstr(name, "AGX") != NULL);
        const char *esm = getenv("LLM_GQA_SM_SPLIT");
        gqa_sm_split_on = gqa_split_on && f_gqa_sm_max && f_gqa_sm_exp &&
            f_gqa_sm_sum && f_gqa_sm_apply &&
            (esm ? esm[0] == '1' : strstr(name, "AGX") != NULL);
        const char *eg = getenv("LLM_GEMV_SPLIT");
        gemv_split_on = f_q4k_sk && f_sk_red &&
            (eg ? eg[0] == '1' : strstr(name, "AGX") != NULL);
        const char *er = getenv("LLM_RMS_SPLIT");
        rms_split_on = f_rms_ss && f_rms_inv && f_rms_apply &&
            (er ? er[0] == '1' : strstr(name, "AGX") != NULL);
    }
    /* V3D subset image: classic argmax_f32 (shared memory) is omitted from
     * the image, so use the parts kernel with host-side reduction.  The M4
     * image carries a serial thread-0 argmax_f32 fallback; prefer the
     * parallel parts kernel there too (same NaN/tie rules, host reduction
     * is exact) unless LLM_ARGMAX_PARTS=0 opts out. */
    {
        const char *e = getenv("LLM_ARGMAX_PARTS");
        int parts_want = e ? e[0] == '1' : strstr(name, "AGX") != NULL;
        if (f_argmax_parts && (!f_argmax || parts_want)) {
            f_argmax = f_argmax_parts;
            argmax_parts = 1;
        }
    }
    q4_small_block = 512;
    if (f_q4k_gemvr) {
        int regs = 0;
        CHECK(kuFuncGetAttribute(&regs, KU_FUNC_ATTRIBUTE_NUM_REGS, f_q4k_gemvr));
        if (regs <= 64)
            q4_small_block = 256;
    }
    ktf = now_ms();
    gqa3_warp_cap = 19;
    if (f_gqa3) {
        int blocks = 0;
        for (; gqa3_warp_cap > 0; gqa3_warp_cap--) {
            CHECK(kuOccupancyMaxActiveBlocksPerMultiprocessor(
                &blocks, f_gqa3, gqa3_warp_cap * 32, 0));
            if (blocks > 0)
                break;
        }
        if (gqa3_warp_cap == 0) {
            printf("llm: GQA has no legal block size\n");
            return 0;
        }
    }
    gqa3_hd64_warp_cap = 24;
    if (f_gqa3_hd64) {
        int blocks = 0;
        for (; gqa3_hd64_warp_cap > 0; gqa3_hd64_warp_cap -= 4) {
            CHECK(kuOccupancyMaxActiveBlocksPerMultiprocessor(
                &blocks, f_gqa3_hd64, gqa3_hd64_warp_cap * 32, 0));
            if (blocks > 0)
                break;
        }
        if (gqa3_hd64_warp_cap == 0) {
            printf("llm: hd64 GQA has no legal block size\n");
            return 0;
        }
    }
    /* i-quant expert GEMV family: each absent kernel stays NULL and its
     * type falls back to the host-dequant -> F32 GEMV path; the group
     * entry (gname) likewise falls back to per-expert launches */
    for (int i = 0; i < N_IQ_GEMV; i++) {
        if (kuModuleGetFunction(&iq_gemvs[i].f, mod, iq_gemvs[i].kname) !=
            KUDA_SUCCESS)
            iq_gemvs[i].f = NULL;
        iq_gemvs[i].gf = NULL;
        if (iq_gemvs[i].gname &&
            kuModuleGetFunction(&iq_gemvs[i].gf, mod, iq_gemvs[i].gname) !=
            KUDA_SUCCESS)
            iq_gemvs[i].gf = NULL;
    }
    const char *pq = getenv("LLM_PACKED_GEMV");
    packed_gemv = !pq || strcmp(pq, "0") != 0;
    q4_packed = f_q4k_gemvr && f_q4k_gemv3r && f_q4k_rowr;
    q6_packed = f_q6k_gemvr && f_q6k_gemv3r && f_q6k_rowr;
    /* padded 212-byte Q6_K layout: word-load gemv, only without the grouped
     * layout (the two repacks are mutually exclusive); LLM_Q6PAD=0 disables */
    const char *q6p = getenv("LLM_Q6PAD");
    q6_pad = f_q6k_gemvw && f_q6k_roww && !q6_packed &&
             (!q6p || strcmp(q6p, "0") != 0);
    CHECK(kuModuleGetFunction(&f_q4k_gemv, mod, "q4k_gemv"));
    CHECK(kuModuleGetFunction(&f_q6k_gemv, mod, "q6k_gemv"));
    CHECK(kuModuleGetFunction(&f_q4k_row, mod, "q4k_row"));
    CHECK(kuModuleGetFunction(&f_q6k_row, mod, "q6k_row"));
    if (getenv("LLM_PHASE"))
        fprintf(stderr, "PHASE kuda ctx=%.0f modload=%.0f lookups=%.0f tail=%.0f total=%.0f\n",
                ktc - kt0, ktm - ktc, ktf - ktm, now_ms() - ktf, now_ms() - kt0);
    return 1;
}

/* ---------------- sampling ---------------- */

static uint64_t rng_state;

static double rng_next(void)
{
    uint64_t x = rng_state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    rng_state = x;
    return (double)(x * 0x2545F4914F6CDD1DULL >> 11) / 9007199254740992.0;
}

static int argmax(const float *x, int n)
{
    int best = 0;
    for (int i = 1; i < n; i++)
        if (x[i] > x[best])
            best = i;
    return best;
}

static int logit_index_worse(const float *logits, int a, int b)
{
    return logits[a] < logits[b] || (logits[a] == logits[b] && a > b);
}

static void logit_sift_down(int *idx, int root, int n, const float *logits)
{
    while (root < n / 2) {
        int child = root * 2 + 1;
        if (child + 1 < n && logit_index_worse(logits, idx[child + 1], idx[child]))
            child++;
        if (!logit_index_worse(logits, idx[child], idx[root]))
            break;
        int tmp = idx[root];
        idx[root] = idx[child];
        idx[child] = tmp;
        root = child;
    }
}

/* Target libc sorting is quadratic; token-ID ties preserve reproducible sampling. */
static void sort_logit_indices(int *idx, int n, const float *logits)
{
    for (int root = n / 2; root > 0; root--)
        logit_sift_down(idx, root - 1, n, logits);
    for (int end = n - 1; end > 0; end--) {
        int tmp = idx[0];
        idx[0] = idx[end];
        idx[end] = tmp;
        logit_sift_down(idx, 0, end, logits);
    }
}

static int sample_token(float *logits, int n, const llm_params *p)
{
    if (p->temperature <= 0)
        return argmax(logits, n);
    float T = p->temperature;
    for (int i = 0; i < n; i++)
        logits[i] /= T;
    int *idx = NULL;
    int m = n;
    int need_sort = (p->top_k > 0 && p->top_k < n) ||
                    (p->top_p > 0 && p->top_p < 1.0f);
    if (need_sort) {
        idx = malloc((size_t)n * sizeof(int));
        for (int i = 0; i < n; i++)
            idx[i] = i;
        sort_logit_indices(idx, n, logits);
        if (p->top_k > 0 && p->top_k < m)
            m = p->top_k;
        if (p->top_p > 0 && p->top_p < 1.0f) {
            float mx = logits[idx[0]];
            double sum = 0;
            for (int i = 0; i < m; i++)
                sum += exp((double)(logits[idx[i]] - mx));
            double acc = 0;
            int keep = m;
            for (int i = 0; i < m; i++) {
                acc += exp((double)(logits[idx[i]] - mx)) / sum;
                if (acc >= (double)p->top_p) {
                    keep = i + 1;
                    break;
                }
            }
            m = keep;
        }
    }
    float mx = logits[idx ? idx[0] : argmax(logits, n)];
    double sum = 0;
    for (int i = 0; i < m; i++)
        sum += exp((double)(logits[idx ? idx[i] : i] - mx));
    double r = rng_next() * sum, acc = 0;
    int pick = idx ? idx[m - 1] : m - 1;
    for (int i = 0; i < m; i++) {
        int id = idx ? idx[i] : i;
        acc += exp((double)(logits[id] - mx));
        if (acc >= r) {
            pick = id;
            break;
        }
    }
    free(idx);
    return pick;
}

/* ---------------- generation ---------------- */

static int is_eos(int32_t id)
{
    for (int i = 0; i < E.n_eos; i++)
        if (E.eos_ids[i] == id)
            return 1;
    return 0;
}

static void resolve_eos(void)
{
    E.n_eos = 0;
    int eos = tok_eos(E.tok);
    if (eos >= 0)
        E.eos_ids[E.n_eos++] = eos;
    /* specials match atomically in tok_encode, so a marker alone yields
     * exactly one id when it exists in the vocab */
    for (int k = 0; ad->eos_marks[k] && E.n_eos < 8; k++) {
        int32_t id;
        if (tok_encode(E.tok, ad->eos_marks[k], &id, 1) == 1 && !is_eos(id))
            E.eos_ids[E.n_eos++] = id;
    }
}

/* ---------------- prompt KV reuse ---------------- */

/* A chat or agent client resends the whole conversation every request, so a
 * prompt usually starts with the previous prompt and its output, whose KV is
 * still in the cache: prefill resumes after the longest common prefix rather
 * than at position 0.  Only positions holding the KV that a fresh prefill
 * would write bit for bit are kept: the prompt prefill's own and those of
 * single-token decode steps.  A speculative multi-token step rounds
 * differently and ends the kept prefix, as does Gemma 4's prefill past its
 * last full three-token chunk.  So a request's output never depends on the
 * requests before it.  LLM_KV_REUSE=0 turns the reuse off. */
static int *kv_ids;   /* token whose KV sits at each position */
static int kv_n;      /* positions [0, kv_n) are kept */
static int kv_cap;    /* prefill column count that wrote them */

/* how many leading prompt positions keep their KV; prefill starts there */
static int kv_reuse_len(const int32_t *ids, int n_ids, int cap)
{
    const char *s = getenv("LLM_KV_REUSE");
    if (!kv_ids || (s && atoi(s) == 0))
        return 0;
    /* a different column count moves the chunk boundaries the prefix was
     * written with, so none of it may be kept */
    if (kv_cap != cap)
        return 0;
    /* the last prompt token always runs: its step yields the logits */
    int lim = kv_n < n_ids - 1 ? kv_n : n_ids - 1;
    int n = 0;
    while (n < lim && kv_ids[n] == ids[n])
        n++;
    n -= n % cap;   /* resume where a fresh prefill starts a chunk */
    return n;
}

/* a low-level hook writes the caches itself: nothing kept is reusable */
static void caches_taken(void)
{
    kv_n = 0;
    if (is_q35())
        q35_ckpt_clear();
}

static void kv_keep(const int *toks, int n, int cap)
{
    if (!kv_ids || n <= 0) {
        kv_n = 0;
        return;
    }
    memcpy(kv_ids, toks, (size_t)n * sizeof(int));
    kv_n = n;
    kv_cap = cap;
}

/* Where a qwen35 prompt resumes, after Tandem's agent checkpoints.  lcp, the
 * common prefix with the tokens of the previous request (kv_ids), is where
 * consecutive agent prompts diverge.  The prompt resumes at the live state
 * (the previous request's last position, when its decode was exact and the
 * prompt contains everything it ran) or at the latest checkpoint within
 * lcp, short of the last prompt token; checkpoints past lcp no longer match
 * any prefix to come and are dropped.  This prefill then checkpoints lcp
 * (for the next agent step) and the state before its last token (for a
 * re-sent prompt), each when at least LLM_CKPT_MIN (default 32) tokens past
 * the one before.  Drafting by MTP also needs the MTP block's KV up to the
 * resume point.  The states are those a fresh prefill computes, so the
 * output is the same with or without the reuse. */
static int q35_resume(const int32_t *ids, int n_ids, int cap)
{
    const char *s = getenv("LLM_KV_REUSE"), *cm = getenv("LLM_CKPT_MIN");
    int on = kv_ids && !(s && atoi(s) == 0);
    /* A checkpoint holds what a fresh prefill computes only when that prefill
     * writes every position with the same single-column step; a multi-column
     * step rounds differently (selftest: pair==incr), so resume nothing. */
    if (cap != 1 || kv_cap != cap)
        return 0;
    int ck_min = cm && atoi(cm) > 0 ? atoi(cm) : 32;
    int lcp = 0;
    while (on && lcp < kv_n && lcp < n_ids && kv_ids[lcp] == ids[lcp])
        lcp++;
    int lim = lcp < n_ids - 1 ? lcp : n_ids - 1;
    int need_mtp = q35_mtp && q35_mtp_on;
    int best = 0;
    const q35_ckpt *from = NULL;
    if (on && q35_live > 0 && q35_live <= lim &&
        (!need_mtp || q35_mtp_cov >= q35_live))
        best = q35_live;
    for (int i = 0; i < q35_n_ck; i++) {
        q35_ckpt *c = &q35_ck[i];
        if (!c->pos)
            continue;
        if (!on || c->pos > lcp) {
            c->pos = 0;
            continue;
        }
        if (c->pos <= lim && c->pos > best &&
            (!need_mtp || c->mtp_cov >= c->pos)) {
            best = c->pos;
            from = c;
        }
    }
    if (from)
        q35_ckpt_restore(from);
    q35_live = -1;
    q35_ck_div = q35_ck_end = -1;
    if (on && q35_n_ck > 0) {
        if (lcp < n_ids - 1 && lcp >= best + ck_min)
            q35_ck_div = lcp;
        int base = q35_ck_div > best ? q35_ck_div : best;
        if (n_ids - 1 >= base + ck_min)
            q35_ck_end = n_ids - 1;
    }
    return best;
}

typedef struct {
    const char *text;
    size_t len, matched;
    size_t *fallback;
} stop_match;

static size_t stop_advance(const stop_match *stop, size_t matched, char byte)
{
    while (matched && stop->text[matched] != byte)
        matched = stop->fallback[matched - 1];
    return matched + (stop->text[matched] == byte);
}

static void stops_free(stop_match *stops, int count)
{
    for (int i = 0; i < count; i++)
        free(stops[i].fallback);
    free(stops);
}

static stop_match *stops_init(const llm_params *p)
{
    stop_match *stops = calloc((size_t)p->n_stop, sizeof(*stops));
    if (!stops)
        return NULL;
    for (int i = 0; i < p->n_stop; i++) {
        stop_match *stop = &stops[i];
        stop->text = p->stop[i];
        stop->len = strlen(stop->text);
        if (!stop->len)
            continue;
        /* KMP fallback lengths let overlaps reuse earlier comparisons. */
        stop->fallback = calloc(stop->len, sizeof(*stop->fallback));
        if (!stop->fallback) {
            stops_free(stops, p->n_stop);
            return NULL;
        }
        for (size_t j = 1; j < stop->len; j++)
            stop->fallback[j] = stop_advance(stop, stop->fallback[j - 1],
                                             stop->text[j]);
    }
    return stops;
}

static int generate_ids(const int32_t *ids, int n_ids, const llm_params *p,
                        llm_token_cb cb, void *user, llm_stats *st)
{
    double ph_g0 = now_ms(), ph_tokdec = 0.0, ph_cb = 0.0;

    memset(st, 0, sizeof(*st));
    st->prompt_tokens = n_ids;
    int max_new = p->max_tokens > 0 ? p->max_tokens : 64;
    if (n_ids <= 0 || n_ids + max_new > ctx_max) {
        printf("llm: prompt %d tokens + %d new > ctx %d\n",
               n_ids, max_new, ctx_max);
        return -1;
    }
    rng_state = p->seed ? p->seed : 0x9E3779B97F4A7C15ULL;
    gpu_greedy = p->temperature <= 0 && f_argmax != NULL &&
               !getenv("LLM_HOST_ARGMAX");
    float *logits = malloc((size_t)cfg->n_vocab * 4);
    if (!logits)
        return -1;
    stop_match *stops = NULL;
    for (int i = 0; i < p->n_stop; i++) {
        if (*p->stop[i]) {
            stops = stops_init(p);
            if (!stops) {
                free(logits);
                return -1;
            }
            break;
        }
    }
    int pos = 0;
    /* Prefill column count.  A multi-column step does not round like a
     * single-column one (selftest: pair==incr), so only positions a fresh
     * prefill would write with the same chunking may be kept. */
    const char *pb = getenv("LLM_PB");
    int max_cap4 = (f_q4k_gemm && f_q6k_gemm) ? 32 : 8;
    int cap4 = pb ? atoi(pb) : max_cap4;
    if (cap4 < 1) cap4 = 1;
    if (cap4 > max_cap4) cap4 = max_cap4;
    int max_cap = 8;
    if (f_q4k_gemm && f_q6k_gemm && cfg->n_embd > 512) {
        if (is_g4()) max_cap = 32;
        else         max_cap = 128;
    }
    int cap = max_cap;
    /* Unsupported eight-column kernels fall back to rereading each weight. */
    if (f_q4k_gemvc3 && f_q6k_gemvc3 &&
        !(f_q4k_gemvc8r && f_q6k_gemvc8r) &&
        !(f_q4k_gemm && f_q6k_gemm))
        cap = 3;
    if (pb) cap = atoi(pb);
    if (cap < 1) cap = 1;
    if (cap > max_cap) cap = max_cap;
    int cap_now = is_g4() ? cap4 : cap;
    /* speculative decode: a drafted next token is verified in the same weight
     * read as the token being emitted.  Greedy only - sampling needs the
     * logits.  Without the multi-column kernels the verify step costs as
     * much as its tokens run singly, so it is off; LLM_SPEC_FORCE=1 runs it
     * anyway (same output, no speedup: for checks on the host sim). */
    const char *sf = getenv("LLM_SPEC_FORCE");
    int spec_force = sf && atoi(sf) != 0;
    int spec_on = p->draft && gpu_greedy && !is_q4e() &&
                  ((f_q4k_gemv2 && f_q6k_gemv2) || spec_force);
    /* drafting by MTP needs the block's KV over every position the trunk
     * runs, the prompt included */
    q35_mtp_on = q35_mtp_user || (spec_on && p->draft == llm_draft_mtp &&
                                  is_q35() && q35_mtp);
    /* qwen4exp keeps its delta state for one position only and has no
     * checkpoints yet (stage 1): every prompt prefills from position 0 */
    int reuse = is_q35() ? q35_resume(ids, n_ids, cap_now)
                         : is_q4e() ? 0 : kv_reuse_len(ids, n_ids, cap_now);
    kv_n = 0;   /* the positions past the kept prefix are about to change */
    st->prompt_cached = reuse;
    double t0 = now_ms();
    if (is_g4()) {
        /* every prompt token except the last rides a multi-token step;
         * only the final token needs the single-column logits path */
        int i = reuse;
        while (i + 1 < n_ids) {
            int n = n_ids - 1 - i < cap4 ? n_ids - 1 - i : cap4;
            step4T(ids + i, n, i, NULL, NULL);
            i += n;
        }
        step4(ids[i], i, logits);
        pos = n_ids;
    } else if (cap == 1) {
        pos = reuse;
        for (int i = reuse; i < n_ids; i++) {
            /* qwen35: keep the state of the first i tokens where planned */
            if (is_q35() && (i == q35_ck_div || i == q35_ck_end))
                q35_ckpt_save(i);
            step(ids[i], pos++, i + 1 < n_ids ? NULL : logits);
        }
    } else {
        /* prefill position == token index */
        int i = reuse;
        while (i + 1 < n_ids) {
            int n = n_ids - 1 - i < cap ? n_ids - 1 - i : cap;
            stepT(ids + i, n, i, NULL, NULL, 0);
            i += n;
        }
        step(ids[i], i, logits);
        pos = n_ids;
    }
    st->prefill_ms = now_ms() - t0;
    /* positions [0, exact) hold the KV a fresh prefill writes */
    int exact = is_g4() ? (n_ids - 1) / cap4 * cap4
                        : (cap == 1 ? n_ids : (n_ids - 1) / cap * cap);
    /* LLM_SPEC_K drafts per step: 1 -> two-token verify, 2 -> three-token */
    const char *sk = getenv("LLM_SPEC_K");
    int spec_k = sk ? atoi(sk) : 1;
    if (spec_k < 1) spec_k = 1;
    if (spec_k > 2 || (!spec_force && (!f_q4k_gemvc3 || !f_q6k_gemvc3)))
        spec_k = 1;
    int *hist = malloc((size_t)(n_ids + max_new + 2) * sizeof(int));
    int nh = 0;
    if (hist)
        for (int i = 0; i < n_ids; i++)
            hist[nh++] = ids[i];
    else
        spec_on = 0;
    int pend[4], npend = 0;   /* tokens already verified, not yet emitted */

    /* Keep the bytes from sent onward pending for stop matching. */
    size_t out_cap = 4096, out_len = 0, sent = 0;
    char *out = malloc(out_cap);
    out[0] = 0;
    int first_piece = 1;
    st->finish = LLM_FINISH_LENGTH;
    double t_dec = 0;
    for (int t = 0; t < max_new; t++) {
        double ts0 = prof_on ? now_ms() : 0;
        int tok;
        if (npend > 0) {
            tok = pend[0];
            for (int i = 1; i < npend; i++)
                pend[i - 1] = pend[i];
            npend--;
        } else {
            tok = gpu_greedy ? greedy_tok
                             : sample_token(logits, cfg->n_vocab, p);
            if (gpu_greedy && (tok < 0 || tok >= cfg->n_vocab)) {
                /* the device argmax result is an external input: a kernel that
                 * never wrote it leaves the allocation's raw bytes (seen as -1
                 * on GA10B).  Recover the logits and sample on the host rather
                 * than feed a bogus id back into the embedding lookup. */
                CHECK(kuMemcpyDtoH(logits, dlogits, (size_t)cfg->n_vocab * 4));
                tok = sample_token(logits, cfg->n_vocab, p);
            }
        }
        if (hist)
            hist[nh++] = tok;
        if (p->out_ids && p->n_out_ids &&
            *p->n_out_ids < p->out_ids_cap)
            p->out_ids[(*p->n_out_ids)++] = tok;
        double ts1 = prof_on ? now_ms() : 0;
        if (!ignore_eos && is_eos(tok)) {
            st->finish = LLM_FINISH_STOP;
            break;
        }
        char piece[512];
        int32_t tid = tok;
        double ph_td0 = getenv("LLM_PHASE") ? now_ms() : 0.0;
        int pl = E.tok ? tok_decode(E.tok, &tid, 1, piece, sizeof(piece)) : 0;
        if (pl < 0)
            pl = 0;
        if (getenv("LLM_PHASE"))
            ph_tokdec += now_ms() - ph_td0;
        /* SPM completions start with an escaped leading space */
        char *emit = piece;
        if (first_piece && E.tok && tok_is_spm(E.tok) && pl > 0 && piece[0] == ' ') {
            emit++;
            pl--;
        }
        first_piece = 0;
        /* Buffer the visible part of each piece for the C-string callback. */
        size_t piece_len = stops && pl > 0 ? strlen(emit) : (size_t)pl;
        if (out_len + piece_len + 1 > out_cap) {
            while (out_len + piece_len + 1 > out_cap)
                out_cap *= 2;
            out = realloc(out, out_cap);
        }
        size_t piece_start = out_len;
        memcpy(out + out_len, emit, piece_len);
        out_len += piece_len;
        out[out_len] = 0;
        st->gen_tokens++;
        size_t safe = out_len;
        if (stops) {
            size_t holdback = 0;
            for (int i = 0; i < p->n_stop; i++) {
                stop_match *stop = &stops[i];
                if (!stop->len)
                    continue;
                size_t matched = stop->matched;
                for (size_t j = piece_start; j < out_len; j++) {
                    matched = stop_advance(stop, matched, out[j]);
                    if (matched == stop->len) {
                        size_t start = j + 1 - matched;
                        if (start < safe)
                            safe = start;
                        break;
                    }
                }
                stop->matched = matched;
                if (matched > holdback)
                    holdback = matched;
            }
            if (safe < out_len) {
                out_len = safe;
                out[out_len] = 0;
                st->finish = LLM_FINISH_STOP;
            } else {
                safe = out_len - holdback;
            }
            if (st->finish != LLM_FINISH_STOP && safe > sent) {
                /* Keep a UTF-8 character pending if the cutoff splits it. */
                size_t start = safe - 1;
                while (start > sent && ((unsigned char)out[start] & 0xc0) == 0x80)
                    start--;
                unsigned char lead = (unsigned char)out[start];
                size_t width = lead < 0xc0 ? 1 : lead < 0xe0 ? 2 :
                               lead < 0xf0 ? 3 : 4;
                if (safe - start < width)
                    safe = start;
            }
        }
        /* Keep cancellation points for pending text and decoded NULs. */
        if (cb && (out_len > sent || (pl > 0 && piece_len == 0))) {
            char save = out[safe];
            out[safe] = 0;
            double ph_cb0 = getenv("LLM_PHASE") ? now_ms() : 0.0;
            int ab = cb(out + sent, tok, user);
            if (getenv("LLM_PHASE"))
                ph_cb += now_ms() - ph_cb0;
            out[safe] = save;
            if (ab) {
                st->finish = LLM_FINISH_ABORT;
                break;
            }
        }
        sent = safe;
        if (st->finish == LLM_FINISH_STOP)
            break;
        if (t + 1 < max_new) {
            if (prof_on) {
                prof_ms[P_ARG] += ts1 - ts0;
                prof_cnt[P_ARG]++;
                prof_ms[P_SMP] += now_ms() - ts1;
                prof_cnt[P_SMP]++;
            }
            double ts = now_ms();
            if (npend > 0) {
                /* successors already verified by an earlier multi-token step */
                st->decode_steps++;
                continue;
            }
            int d[2], toks[3], r[3];
            int m = spec_on ? p->draft(p->draft_user, hist, nh, d, spec_k) : 0;
            if (m > spec_k) m = spec_k;
            if (m >= 1 && pos + m + 1 <= ctx_max) {
                toks[0] = tok;
                for (int i = 0; i < m; i++)
                    toks[i + 1] = d[i];
                st->spec_drafts += m;
                stepT(toks, m + 1, pos, r, NULL, 1);
                /* accept the longest correct prefix of drafts; r[j] is the
                 * bonus (all accepted) or the correction (first mismatch) */
                int j = 0;
                while (j < m && r[j] == d[j])
                    j++;
                st->spec_accepted += j;
                /* qwen35: the delta layers ran all m+1 tokens; take their
                 * state back to the j+1 that stand */
                if (is_q35())
                    q35_keep(j + 1);
                for (int i = 0; i < j; i++)
                    pend[npend++] = d[i];
                pend[npend++] = r[j];
                /* KV of columns 0..j is correct; later slots are stale and
                 * the next step overwrites them */
                pos += j + 1;
            } else {
                /* a single-token step writes what a prefill would (never
                 * true on Gemma 4, whose exact prefix ends in the prompt) */
                /* a single-token step writes what a prefill would only when
                 * the prefill itself is single-column (never true on Gemma 4,
                 * whose exact prefix ends in the prompt) */
                if (!is_g4() && cap == 1 && exact == pos)
                    exact++;
                step(tok, pos++, logits);
            }
            t_dec += now_ms() - ts;
            st->decode_steps++;
        }
    }
    /* KV positions [0, pos) belong to hist, except that drafts accepted but
     * not yet emitted when generation stopped lie past nh */
    if (hist) {
        int keep = exact < pos ? exact : pos;
        kv_keep(hist, keep < nh ? keep : nh, cap_now);
    }
    /* qwen35: the state the generation leaves is that of the first pos
     * tokens, as a fresh prefill computes it only when every step was a
     * single-token one */
    if (is_q35())
        q35_live = hist && exact == pos && pos <= nh ? pos : -1;
    free(hist);
    if (st->finish != LLM_FINISH_ABORT && cb && out_len > sent) {
        double ph_cb0 = getenv("LLM_PHASE") ? now_ms() : 0.0;
        int abf = cb(out + sent, -1, user);
        if (getenv("LLM_PHASE"))
            ph_cb += now_ms() - ph_cb0;
        if (abf)
            st->finish = LLM_FINISH_ABORT;
    }
    st->decode_ms = t_dec;
    free(out);
    free(logits);
    if (stops)
        stops_free(stops, p->n_stop);
    q35_mtp_on = q35_mtp_user;
    if (prof_on)
        prof_report();
    if (getenv("LLM_PHASE")) {
        double ph_g1 = now_ms();
        fprintf(stderr, "PHASE gen total=%.1f prefill=%.1f decode=%.1f tokdec=%.1f cb=%.1f other=%.1f\n",
               ph_g1 - ph_g0, st->prefill_ms, st->decode_ms, ph_tokdec,
               ph_cb, (ph_g1 - ph_g0) - st->prefill_ms - st->decode_ms -
                      ph_tokdec - ph_cb);
    }
    return 0;
}

/* ---------------- public API ---------------- */

const llm_cfg *llm_config(const llm_engine *e)
{
    (void)e;
    return &E.cfg;
}

const char *llm_arch(const llm_engine *e)
{
    (void)e;
    return ad ? ad->arch : "?";
}

const char *llm_name(const llm_engine *e)
{
    (void)e;
    const char *n = gguf ? gguf_str(gguf, "general.name") : NULL;
    return n ? n : "?";
}

int llm_ctx(const llm_engine *e)
{
    (void)e;
    return ctx_max;
}

int llm_chat_style(const llm_engine *e)
{
    (void)e;
    return E.chat_style;
}

tok *llm_tokenizer(llm_engine *e)
{
    (void)e;
    if (!E.tok && gguf) {
        double ph_t = now_ms();
        E.tok = tok_load(gguf);
        if (E.tok)
            resolve_eos();
        if (getenv("LLM_PHASE"))
            fprintf(stderr, "PHASE tok_load=%.0f\n", now_ms() - ph_t);
    }
    return E.tok;
}

static int chat_style_detect(void)
{
    if (strcmp(ad->arch, "llama") == 0) {
        /* Llama-3 header format vs Llama-2/TinyLlama ChatML */
        const gguf_kv *kt = gguf_kv_find(gguf, "tokenizer.ggml.tokens");
        if (kt && kt->type == GGUF_TYPE_ARRAY) {
            char **toks = (char **)kt->v.arr.data;
            for (uint64_t i = 0; i < kt->v.arr.count; i++)
                if (strcmp(toks[i], "<|start_header_id|>") == 0)
                    return TOK_CHAT_LLAMA3;
        }
        return TOK_CHAT_CHATML;
    }
    return ad->chat;
}

/* Compare the multi-x kernel against the known-good single-column kernel on
 * the same weights and x, per column.  Diagnostic only (LLM_MXCHECK=1). */
static void mx_check(void)
{
    const weight *w = NULL;
    int N = 0, K = cfg->n_embd;
    for (int l = 0; l < cfg->n_layers && !w; l++)
        if (w_q[l].ti && w_q[l].ti->type == GGML_TYPE_Q4_K) {
            w = &w_q[l];
            N = cfg->n_head * cfg->head_dim;
        }
    if (!w || !f_q4k_gemvc3r || !f_q4k_gemvr) {
        printf("mxcheck: unavailable (w=%p c3r=%p gemvr=%p)\n",
               (void *)w, (void *)f_q4k_gemvc3r, (void *)f_q4k_gemvr);
        return;
    }
    const int T = 3;
    size_t nx = (size_t)T * K, ny = (size_t)T * N;
    float *hx = malloc(nx * 4), *ha = malloc(ny * 4), *hb = malloc(ny * 4);
    CUdeviceptr dx = allocf(nx), ya = allocf(ny), yb = allocf(ny);
    if (!hx || !ha || !hb || !dx || !ya || !yb) {
        printf("mxcheck: alloc failed\n");
        return;
    }
    for (size_t i = 0; i < nx; i++)
        hx[i] = 0.5f * sinf(0.013f * (float)i) + 0.25f * cosf(0.0071f * (float)i);
    CHECK(kuMemcpyHtoD(dx, hx, nx * 4));
    CUdeviceptr wp = w->ptr;
    int warps = (N + 15) / 16;
    if (warps > gemv_warp_cap)
        warps = gemv_warp_cap;
    int block = warps == 128 ? 512 : 256;
    void *p[5] = { &wp, &dx, &ya, &N, &K };
    prof_cat = P_Q4K;
    launch1d(f_q4k_gemvc3r, warps * 32, block, p);
    for (int c = 0; c < T; c++) {
        CUdeviceptr xc = dx + (size_t)c * K * 4;
        CUdeviceptr yc = yb + (size_t)c * N * 4;
        void *q[5] = { &wp, &xc, &yc, &N, &K };
        launch1d(f_q4k_gemvr, warps * 32, block, q);
    }
    CHECK(kuMemcpyDtoH(ha, ya, ny * 4));
    CHECK(kuMemcpyDtoH(hb, yb, ny * 4));
    for (int c = 0; c < T; c++) {
        double worst = 0.0, ref = 0.0;
        int wi = -1, nz = 0;
        for (int i = 0; i < N; i++) {
            double a = ha[(size_t)c * N + i], b = hb[(size_t)c * N + i];
            double d = a > b ? a - b : b - a;
            if (d > worst) { worst = d; wi = i; }
            if (a != 0.0f) nz++;
            if (b > ref) ref = b;
            if (-b > ref) ref = -b;
        }
        printf("mxcheck: col %d  N=%d K=%d  maxdiff=%.6g (row %d)  "
               "rel=%.3g  nonzero=%d  refmax=%.6g\n",
               c, N, K, worst, wi, ref > 0 ? worst / ref : 0.0, nz, ref);
    }
    if (f_q4k_gemvc8r) {
        const int T8 = 8;
        size_t nx8 = (size_t)T8 * K, ny8 = (size_t)T8 * N;
        float *h8 = malloc(ny8 * 4);
        float *hx8 = malloc(nx8 * 4);
        CUdeviceptr x8 = allocf(nx8), y8 = allocf(ny8);
        if (h8 && hx8 && x8 && y8) {
            for (size_t i = 0; i < nx8; i++)
                hx8[i] = 0.5f * sinf(0.013f * (float)i) + 0.25f * cosf(0.0071f * (float)i);
            CHECK(kuMemcpyHtoD(x8, hx8, nx8 * 4));
            float *hr8 = malloc(ny8 * 4);
            CUdeviceptr yr8 = allocf(ny8);
            void *p8[5] = { &wp, &x8, &y8, &N, &K };
            launch1d(f_q4k_gemvc8r, warps * 32, 256, p8);
            for (int c = 0; c < T8; c++) {
                CUdeviceptr xc = x8 + (size_t)c * K * 4;
                CUdeviceptr yc = yr8 + (size_t)c * N * 4;
                void *q8[5] = { &wp, &xc, &yc, &N, &K };
                launch1d(f_q4k_gemvr, warps * 32, block, q8);
            }
            CHECK(kuMemcpyDtoH(h8, y8, ny8 * 4));
            if (hr8 && yr8)
                CHECK(kuMemcpyDtoH(hr8, yr8, ny8 * 4));
            for (int c = 0; c < T8; c++) {
                double worst = 0.0;
                int wi = -1;
                for (int i = 0; i < N; i++) {
                    double a = h8[(size_t)c * N + i];
                    double b = hr8 ? hr8[(size_t)c * N + i] : 0.0;
                    double d = a > b ? a - b : b - a;
                    if (d > worst) { worst = d; wi = i; }
                }
                printf("mxcheck: T=8 col %d  maxdiff=%.6g (row %d)\n", c, worst, wi);
            }
            if (hr8) free(hr8);
            if (yr8) kuMemFree(yr8);
        }
        if (h8) free(h8);
        if (hx8) free(hx8);
        if (x8) kuMemFree(x8);
        if (y8) kuMemFree(y8);
    }
    /* the same check on a Q6_K weight (packed), against f_q6k_gemvr */
    if (f_q6k_gemvc3r && f_q6k_gemvr) {
        const weight *w6 = NULL;
        int N6 = 0, K6 = cfg->n_embd;
        for (int l = 0; l < cfg->n_layers && !w6; l++)
            if (w_down[l].ti && w_down[l].ti->type == GGML_TYPE_Q6_K) {
                w6 = &w_down[l];
                N6 = cfg->n_embd;
                K6 = cfg->n_ff;
            }
        if (w6) {
            size_t nx6 = (size_t)3 * K6, ny6 = (size_t)3 * N6;
            float *h6 = malloc(ny6 * 4), *hr6 = malloc(ny6 * 4);
            float *hx6 = malloc(nx6 * 4);
            CUdeviceptr x6 = allocf(nx6), y6 = allocf(ny6), yr6 = allocf(ny6);
            if (h6 && hr6 && hx6 && x6 && y6 && yr6) {
                for (size_t i = 0; i < nx6; i++)
                    hx6[i] = 0.5f * sinf(0.013f * (float)i) +
                             0.25f * cosf(0.0071f * (float)i);
                CHECK(kuMemcpyHtoD(x6, hx6, nx6 * 4));
                CUdeviceptr wp6 = w6->ptr;
                int w6w = (N6 + 15) / 16;
                if (w6w > gemv_warp_cap) w6w = gemv_warp_cap;
                int b6 = w6w == 128 ? 512 : 256;
                void *p6[5] = { &wp6, &x6, &y6, &N6, &K6 };
                launch1d(f_q6k_gemvc3r, w6w * 32, b6, p6);
                for (int c = 0; c < 3; c++) {
                    CUdeviceptr xc = x6 + (size_t)c * K6 * 4;
                    CUdeviceptr yc = yr6 + (size_t)c * N6 * 4;
                    void *q6[5] = { &wp6, &xc, &yc, &N6, &K6 };
                    launch1d(f_q6k_gemvr, w6w * 32, b6, q6);
                }
                CHECK(kuMemcpyDtoH(h6, y6, ny6 * 4));
                CHECK(kuMemcpyDtoH(hr6, yr6, ny6 * 4));
                for (int c = 0; c < 3; c++) {
                    double worst = 0.0;
                    int wi = -1;
                    for (int i = 0; i < N6; i++) {
                        double a = h6[(size_t)c * N6 + i];
                        double b = hr6[(size_t)c * N6 + i];
                        double d = a > b ? a - b : b - a;
                        if (d > worst) { worst = d; wi = i; }
                    }
                    printf("mxcheck: Q6K T=3 col %d  N=%d K=%d  maxdiff=%.6g (row %d)\n",
                           c, N6, K6, worst, wi);
                }
            }
            if (h6) free(h6);
            if (hr6) free(hr6);
            if (hx6) free(hx6);
            if (x6) kuMemFree(x6);
            if (y6) kuMemFree(y6);
            if (yr6) kuMemFree(yr6);
        } else {
            printf("mxcheck: no Q6_K weight found\n");
        }
    }
    /* the same template at T=1 against the same reference: isolates a defect
     * in t4_runT's structure from one in the multi-column loop */
    free(hx); free(ha); free(hb);
    kuMemFree(dx); kuMemFree(ya); kuMemFree(yb);
}

llm_engine *llm_load(const char *gguf_path, const char *cubin_path, int ctx)
{
    double ph_t0 = now_ms();
    if (e_loaded) {
        printf("llm: one model per process (call llm_free first)\n");
        return NULL;
    }
    memset(&E, 0, sizeof(E));
    gpu_greedy = 0;
    greedy_tok = 0;
    argmax_parts = 0;
    snprintf(llm_model_path, sizeof(llm_model_path), "%s", gguf_path);
    gguf = gguf_open(gguf_path);
    if (!gguf) {
        printf("llm: cannot parse GGUF: %s\n", gguf_path);
        return NULL;
    }
    E.gguf = gguf;
    if (getenv("LLM_DBG"))
        printf("DBG gguf data_offset=%llu n_tensors=%llu\n",
               (unsigned long long)gguf->data_offset,
               (unsigned long long)gguf->n_tensors);
    const char *arch = gguf_str(gguf, "general.architecture");
    ad = NULL;
    if (arch)
        for (size_t i = 0; i < sizeof(archs) / sizeof(archs[0]); i++)
            if (strcmp(arch, archs[i].arch) == 0)
                ad = &archs[i];
    if (!ad) {
        printf("llm: unsupported architecture '%s'\n", arch ? arch : "?");
        gguf_close(gguf);
        gguf = NULL;
        return NULL;
    }
    E.ad = ad;
    cfg = &E.cfg;
    if (!cfg_read() || !g4_config() || !q35_config() || !q4e_config() ||
        !weights_bind()) {
        q4e_ple_shard_close();
        gguf_close(gguf);
        gguf = NULL;
        return NULL;
    }
    E.chat_style = chat_style_detect();
    ctx_max = ctx > 0 ? ctx : cfg->ctx_len;
    if (ctx_max > cfg->ctx_len)
        ctx_max = cfg->ctx_len;
    if (ctx <= 0 && ctx_max > 2048)
        ctx_max = 2048;   /* fp32 KV default cap; explicit ctx overrides */
    if (!is_g4() && E.sliding_window > 0 && ctx_max > E.sliding_window)
        ctx_max = E.sliding_window;
    E.ctx_max = ctx_max;
    E.att_scale = att_scale;
    printf("llm: %s | arch %s | %d layers | embd %d | heads %d/%d hd %d | "
           "vocab %d | ctx %d\n",
           llm_name(NULL), ad->arch, cfg->n_layers, cfg->n_embd,
           cfg->n_head, cfg->n_head_kv, cfg->head_dim, cfg->n_vocab, ctx_max);
    double ph_cfg = now_ms();
    if (!kuda_setup(cubin_path)) {
        q4e_ple_shard_close();
        gguf_close(gguf);
        gguf = NULL;
        return NULL;
    }
#ifndef LLM_HOST
    if (is_g4() && (!f_q5k_row || !f_gelu || !f_scale || !f_rope_plain)) {
        printf("llm: gemma4 requires q5k_row, gelu, scale_f32 and rope_neox kernels\n");
        gguf_close(gguf);
        gguf = NULL;
        return NULL;
    }
#endif
    double ph_cubin = now_ms();
    w_host_init();
    if (w_host_thresh && !w_stream_init()) {
        printf("llm: oom weight stream scratch\n");
        gguf_close(gguf);
        gguf = NULL;
        return NULL;
    }
    int alloc_T = 8;
    if (f_q4k_gemm && f_q6k_gemm) {
        if (is_g4()) alloc_T = 32;
        else         alloc_T = 128;
    }
    int ph_kv_ok = kv_alloc(1, alloc_T);
    double ph_kv = now_ms();
    int ph_w_ok = ph_kv_ok ? weights_upload() : 0;
    double ph_w = now_ms();
    if (!ph_kv_ok || !ph_w_ok) {
        q4e_ple_shard_close();
        gguf_close(gguf);
        gguf = NULL;
        return NULL;
    }
    /* expert hot-cache pool (LLM_EXPERT_POOL_MB; 0 = off): sized only after
     * every device run is claimed, so its multi-GiB host arena cannot
     * fragment the GPU-physical region under a later contiguous request */
    if (is_q4e())
        q4e_pool_init_env();
    if (getenv("LLM_MXCHECK"))
        mx_check();
    kv_ids = malloc((size_t)ctx_max * sizeof(int));   /* NULL: no reuse */
    kv_n = 0;
    kv_cap = 0;
    e_loaded = 1;
    if (getenv("LLM_PHASE"))
        fprintf(stderr, "PHASE load cfg=%.0f cubin=%.0f kv=%.0f weights=%.0f total=%.0f\n",
               ph_cfg - ph_t0, ph_cubin - ph_cfg, ph_kv - ph_cubin,
               ph_w - ph_kv, now_ms() - ph_t0);
    return &E;
}

void llm_free(llm_engine *e)
{
    (void)e;
    if (!e_loaded)
        return;
    double ph_f0 = now_ms();
    q4e_pool_destroy();   /* join prefetch workers, free pool arenas */
    dev_free(1);
    CHECK(kuStreamDestroy(stream));
    CHECK(kuModuleUnload(mod_handle));
    CHECK(kuCtxDestroy(ctx_handle));
    double ph_fgpu = now_ms();
#define FREEW(arr) do { \
        if (arr) { \
            for (int l = 0; l < layer_count_all(); l++) \
                free(arr[l].host); \
            free(arr); \
            arr = NULL; \
        } \
    } while (0)
    FREEW(w_attn_norm); FREEW(w_q); FREEW(w_k); FREEW(w_v); FREEW(w_o);
    FREEW(w_qkv); FREEW(w_qb); FREEW(w_kb); FREEW(w_vb);
    FREEW(w_q_norm); FREEW(w_k_norm);
    FREEW(w_ffn_norm); FREEW(w_gate); FREEW(w_up); FREEW(w_down);
    FREEW(w_gate_up); FREEW(w_attn_post_norm); FREEW(w_ffn_post_norm);
    FREEW(w_inp_gate); FREEW(w_proj); FREEW(w_ple_post_norm); FREEW(w_layer_scale);
    FREEW(w_ssm_qkv); FREEW(w_ssm_z); FREEW(w_ssm_conv); FREEW(w_ssm_dt);
    FREEW(w_ssm_a); FREEW(w_ssm_alpha); FREEW(w_ssm_beta); FREEW(w_ssm_norm);
    FREEW(w_ssm_out);
    FREEW(w_hc_attn_norm); FREEW(w_hc_attn_down); FREEW(w_hc_attn_up);
    FREEW(w_hc_ffn_norm); FREEW(w_hc_ffn_down); FREEW(w_hc_ffn_up);
    FREEW(w_router); FREEW(w_shexp_gate); FREEW(w_shexp_up); FREEW(w_shexp_down);
    FREEW(w_shexp_ginp); FREEW(w_idx_q); FREEW(w_idx_k); FREEW(w_idx_qn);
    FREEW(w_idx_kn); FREEW(w_ple_key); FREEW(w_ple_value); FREEW(w_ple_nk);
    FREEW(w_ple_nq); FREEW(w_ple_nc); FREEW(w_ple_conv);
#undef FREEW
    free(w_qg);   /* aliases of w_q: their host copies are w_q's */
    w_qg = NULL;
    free(w_emb.host); free(w_out_norm.host);
    free(w_output.host); free(w_rope_freqs.host);
    free(w_ple_emb.host); free(w_ple_proj.host); free(w_ple_norm.host);
    w_emb.host = w_out_norm.host = w_output.host = w_rope_freqs.host = NULL;
    w_ple_emb.host = w_ple_proj.host = w_ple_norm.host = NULL;
    free(w_ohc_norm.host); free(w_ohc_down.host); free(w_ohc_up.host);
    memset(&w_ohc_norm, 0, sizeof(weight));
    memset(&w_ohc_down, 0, sizeof(weight));
    memset(&w_ohc_up, 0, sizeof(weight));
    free(q4e_hres); free(q4e_hxn); free(q4e_hgate); free(q4e_hcur);
    free(q4e_hblk); free(q4e_hlo); free(q4e_hact);
    q4e_hres = q4e_hxn = q4e_hgate = q4e_hcur = NULL;
    q4e_hblk = q4e_hlo = q4e_hact = NULL;
    free(q4e_hf); free(q4e_ho); free(q4e_hh); free(q4e_hd);
    free(q4e_hmoe); free(q4e_hlog); free(q4e_hraw);
    q4e_hf = q4e_ho = q4e_hh = q4e_hd = NULL;
    q4e_hmoe = q4e_hlog = NULL;
    q4e_hraw = NULL;
    free(q4e_hrawg); free(q4e_hog); free(q4e_hhg);
    q4e_hrawg = NULL;
    q4e_hog = q4e_hhg = NULL;
    q4e_grp_calls = 0;
    q4e_dev_route_calls = 0;
    q4e_idx_dev_calls = 0;
    for (int l = 0; l < Q4E_MAX_LAYERS; l++) {
        free(q4e_iring[l]); free(q4e_ipool[l]);
        q4e_iring[l] = q4e_ipool[l] = NULL;
    }
    free(q4e_hik); free(q4e_hiq); free(q4e_hscore); free(q4e_hcells);
    q4e_hik = q4e_hiq = q4e_hscore = NULL;
    q4e_hcells = NULL;
    free(q4e_ple_convst); free(q4e_ple_embf); free(q4e_ple_kh);
    free(q4e_ple_vh); free(q4e_ple_kn); free(q4e_ple_qn);
    free(q4e_ple_g); free(q4e_ple_n); free(q4e_ple_co);
    free(q4e_ple_cw); free(q4e_ple_raw);
    q4e_ple_convst = q4e_ple_embf = q4e_ple_kh = q4e_ple_vh = NULL;
    q4e_ple_kn = q4e_ple_qn = q4e_ple_g = q4e_ple_n = NULL;
    q4e_ple_co = q4e_ple_cw = NULL;
    q4e_ple_raw = NULL;
    q4e_ple_shard_close();
    memset(&w_ple_emb, 0, sizeof(weight));
    weight *mtpw[] = { &w_eh_proj, &w_enorm, &w_hnorm, &w_shnorm,
                       &w_mtp_head, &w_draft_head };
    for (size_t i = 0; i < sizeof(mtpw) / sizeof(mtpw[0]); i++) {
        free(mtpw[i]->host);
        memset(mtpw[i], 0, sizeof(weight));
    }
    free(q35_draft_ids);
    q35_draft_ids = NULL;
    q35_n_draft = q35_mtp = q35_mtp_on = q35_mtp_user = 0;
    double ph_fh1 = now_ms();
    if (E.tok)
        tok_free(E.tok);
    double ph_fh2 = now_ms();
    gguf_close(gguf);
    double ph_fh3 = now_ms();
    gguf = NULL;
    free(kv_ids);
    kv_ids = NULL;
    kv_n = 0;
    kv_cap = 0;
    memset(&E, 0, sizeof(E));
    e_loaded = 0;
    if (getenv("LLM_PHASE"))
        fprintf(stderr, "PHASE free gpu=%.0f weights=%.0f tok=%.0f gguf=%.0f rest=%.0f host=%.0f\n",
               ph_fgpu - ph_f0, ph_fh1 - ph_fgpu, ph_fh2 - ph_fh1,
               ph_fh3 - ph_fh2, now_ms() - ph_fh3,
               ph_fh3 - ph_fgpu);
}

int llm_chat(llm_engine *e, const tok_msg *msgs, int n,
             const llm_params *p, llm_token_cb cb, void *user, llm_stats *st)
{
    (void)e;
    double ph_h0 = now_ms();
    tok *t = llm_tokenizer(NULL);
    if (!t) {
        printf("llm: no tokenizer metadata in GGUF\n");
        return -1;
    }
    static char text[65536];
    if (tok_chat(t, E.chat_style, msgs, n, 1, text, sizeof(text)) < 0) {
        printf("llm: chat render overflow\n");
        return -1;
    }
    static int32_t ids[65536];
    int n_ids = tok_encode(t, text, ids, 65536);
    if (n_ids <= 0) {
        printf("llm: encode failed\n");
        return -1;
    }
    /* ChatML / Phi-3 templates carry no literal BOS */
    int bos = tok_bos(t);
    if (bos >= 0 && (E.chat_style == TOK_CHAT_CHATML ||
                     E.chat_style == TOK_CHAT_PHI3)) {
        if (n_ids >= 65536)
            return -1;
        memmove(ids + 1, ids, (size_t)n_ids * 4);
        ids[0] = bos;
        n_ids++;
    }
    double ph_h1 = now_ms();
    int ph_rc = generate_ids(ids, n_ids, p, cb, user, st);
    if (getenv("LLM_PHASE"))
        fprintf(stderr, "PHASE chat_prep=%.1f chat_total=%.1f\n",
               ph_h1 - ph_h0, now_ms() - ph_h0);
    return ph_rc;
}

int llm_complete(llm_engine *e, const char *prompt, int add_bos,
                 const llm_params *p, llm_token_cb cb, void *user, llm_stats *st)
{
    (void)e;
    tok *t = llm_tokenizer(NULL);
    if (!t) {
        printf("llm: no tokenizer metadata in GGUF\n");
        return -1;
    }
    static int32_t ids[65536];
    int n_ids = tok_encode(t, prompt, ids + 1, 65535);
    if (n_ids < 0) {
        printf("llm: encode failed\n");
        return -1;
    }
    int bos = tok_bos(t);
    if (add_bos && bos >= 0) {
        ids[0] = bos;
        n_ids++;
        return generate_ids(ids, n_ids, p, cb, user, st);
    }
    return generate_ids(ids + 1, n_ids, p, cb, user, st);
}

int llm_step(llm_engine *e, int tok, int pos, float *logits)
{
    (void)e;
    if (pos < 0 || pos >= ctx_max)
        return -1;
    caches_taken();   /* the caller now owns the cache contents */
    step(tok, pos, logits);
    return 0;
}

int llm_generate_ids(llm_engine *e, const int *ids, int n_ids,
                     const llm_params *p, llm_stats *st)
{
    (void)e;
    return generate_ids((const int32_t *)ids, n_ids, p, NULL, NULL, st);
}

int llm_pair(llm_engine *e, int tokA, int tokB, int pos0, float *logits2)
{
    (void)e;
    if (pos0 < 0 || pos0 + 1 >= ctx_max)
        return -1;
    caches_taken();
    step2(tokA, tokB, pos0, NULL, logits2);
    return 0;
}

int llm_triple(llm_engine *e, int tokA, int tokB, int tokC, int pos0,
               float *logits3)
{
    (void)e;
    if (pos0 < 0 || pos0 + 2 >= ctx_max)
        return -1;
    int toks[3] = { tokA, tokB, tokC };
    caches_taken();
    stepT(toks, 3, pos0, NULL, logits3, 1);
    return 0;
}

int llm_keep(llm_engine *e, int n)
{
    (void)e;
    if (!is_q35())
        return 0;
    return q35_keep(n);
}

int llm_has_mtp(const llm_engine *e)
{
    (void)e;
    return e_loaded && is_q35() && q35_mtp ? (q35_n_draft ? 2 : 1) : 0;
}

int llm_has_device_argmax(void)
{
    return e_loaded && f_argmax != NULL && !getenv("LLM_HOST_ARGMAX");
}

int llm_mtp(llm_engine *e, int on)
{
    (void)e;
    if (!e_loaded || !is_q35() || !q35_mtp)
        return -1;
    q35_mtp_user = q35_mtp_on = on != 0;
    return 0;
}

int llm_mtp_logits(llm_engine *e, int tok, int pos, float *logits)
{
    (void)e;
    if (!e_loaded || !is_q35() || !q35_mtp || !q35_mtp_on ||
        pos < 0 || pos >= ctx_max)
        return -1;
    int E_ = cfg->n_embd;
    caches_taken();   /* writes the MTP block's KV at pos */
    q35_mtp_input(pos);
    q35_mtp_block(&tok, q35_hin, 1, pos);
    const weight *head = w_mtp_head.ti ? &w_mtp_head :
                         w_output.ti ? &w_output : &w_emb;
    w_gemv(head, bxn, bl, cfg->n_vocab, E_);
    CHECK(kuMemcpyDtoH(logits, bl, (size_t)cfg->n_vocab * 4));
    return 0;
}

int llm_batch(llm_engine *e, const int *toks, int T, float *logits)
{
    (void)e;
    if (T <= 0 || T > 8)   /* batch scratch sized for 8 positions */
        return -1;
    caches_taken();
    forward_batch(toks, T, logits);
    return 0;
}

int llm_ref_forward(llm_engine *e, const int *toks, int T, double *logits)
{
    (void)e;
    ref_forward(toks, T, logits);
    return 0;
}

int llm_ref_mtp(llm_engine *e, const int *toks, int T, double *logits)
{
    (void)e;
    if (!e_loaded || !is_q35() || !q35_mtp || T < 1)
        return -1;
    ref_mtp35(toks, T, logits);
    return 0;
}
