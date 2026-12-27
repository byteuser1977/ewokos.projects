#ifndef LLM_H
#define LLM_H

#include <stdint.h>
#include <gguf.h>
#include <tok.h>

/* Generic GGUF dense-transformer inference engine on the libkuda driver API.
 * All dimensions come from GGUF metadata; an architecture table dispatches
 * the graph variants (rope layout, QK-norm, QKV bias, fused projections,
 * Gemma norm/embedding conventions, softcapping, chat template, end tokens).
 * Supported architectures: llama, mistral, qwen2, qwen3, gemma, gemma2, phi3,
 * gemma4, qwen35 (hybrid: gated delta net layers carry a recurrent state),
 * qwen4exp (Qwen4 MoE: wide hyper-connection residual; MoE mixture runs the
 * stage-3 correctness path — host dequant -> F32 GEMV per selected expert;
 * QSA indexer selection and the PLE n-gram gather / gated value / dilated
 * conv run; the PLE table loads from the external ngram shard).
 * Quantized weights stay in ggml Q4_K/Q6_K blocks on device (on-the-fly
 * dequantizing GEMV); F32 tensors use the plain GEMV. */

typedef struct llm_engine llm_engine;

typedef struct {
	int n_layers, n_embd, n_ff, n_head, n_head_kv, head_dim, n_vocab;
	int ctx_len;
	float rope_theta, rms_eps;
} llm_cfg;

/* ctx <= 0: default KV cap 2048 (clamped to the model context length and
 * sliding window when present).  NULL on any error (message on stdout).
 * qwen4exp with PLE: per_layer_token_embd.weight is read from the main GGUF
 * when present, else from an external shard — LLM_PLE_SHARD names it, else
 * the "ngram-" sibling of the model file is tried. */
llm_engine *llm_load(const char *gguf_path, const char *cubin_path, int ctx);
void llm_free(llm_engine *e);

const llm_cfg *llm_config(const llm_engine *e);
const char *llm_arch(const llm_engine *e);
const char *llm_name(const llm_engine *e);
int llm_ctx(const llm_engine *e);
int llm_chat_style(const llm_engine *e);
tok *llm_tokenizer(llm_engine *e);   /* lazy load, NULL if no metadata */
void llm_set_prof(int on);
/* launches whose completion semaphore was not observed (advisory, kept going) */
unsigned long llm_launch_advisories(void);
/* measured host->device weight-stream volume and GEMV launch count */
unsigned long long llm_stream_bytes(void);
unsigned long llm_stream_launches(void);
/* total kernel launches issued; the driver runs them synchronously */
unsigned long llm_launches(void);
void llm_set_ignore_eos(int on);   /* benchmarking: run to max_tokens */

typedef struct {
	float temperature;   /* <= 0: greedy argmax */
	float top_p;         /* <= 0 or >= 1: disabled */
	int top_k;           /* <= 0: disabled */
	uint64_t seed;       /* 0: fixed default seed */
	int max_tokens;
	const char *const *stop;   /* stop strings (NULL when n_stop == 0) */
	int n_stop;
    /* ids-only sink: skips the tokenizer, collects generated ids */
    int *out_ids; int *n_out_ids; int out_ids_cap;
    /* speculative greedy decode: draft() writes up to max_toks tokens that
     * follow hist[n-1] (prompt + output so far) and returns how many (0 for
     * none).  They are verified in the same weight read as the token before
     * them, so the output never depends on the draft - only the speed does.
     * Off without the multi-column kernels unless LLM_SPEC_FORCE=1. */
    int (*draft)(void *user, const int *hist, int n, int *toks, int max_toks);
    void *draft_user;
} llm_params;

enum {
	LLM_FINISH_LENGTH = 0,   /* hit max_tokens */
	LLM_FINISH_STOP = 1,     /* EOS token or stop string */
	LLM_FINISH_ABORT = 2     /* callback requested abort */
};

/* Ready-made draft source: prompt lookup.  draft_user is a zeroed
 * llm_lookup, kept for one generation. */
#define LLM_LOOKUP_MAX 8
typedef struct {
	int min_len;         /* shortest suffix match that may propose */
	int at, tok;         /* last proposal: history index and token */
	int tries, hits;     /* record of the proposals since the last review */
} llm_lookup;
int llm_draft_lookup(void *user, const int *hist, int n, int *toks, int max_toks);

/* Ready-made draft source for qwen35 models with an MTP block: the block
 * proposes the next tokens itself, each chained on its own hidden state,
 * over the trimmed draft head when the GGUF has one (Tandem's
 * make_draft_head.py).  draft_user is unused.  llm_has_mtp: 0 no MTP block,
 * 1 MTP over the full vocabulary, 2 with a trimmed draft head. */
int llm_draft_mtp(void *user, const int *hist, int n, int *toks, int max_toks);
int llm_has_mtp(const llm_engine *e);
/* nonzero when greedy decode runs its argmax on the device (a device argmax
 * kernel is loaded and LLM_HOST_ARGMAX is unset) */
int llm_has_device_argmax(void);

typedef struct {
	int prompt_tokens, gen_tokens;
	int decode_steps;        /* forward passes timed in decode_ms */
	double prefill_ms, decode_ms;
	int finish;
	int spec_drafts, spec_accepted;   /* two-token steps tried / kept */
	int prompt_cached;   /* prompt tokens whose KV was kept, not prefilled */
} llm_stats;

/* Delivers decoded text that may span tokens or be empty. The id identifies
 * the token that triggered delivery, or is -1 for a flush after the generation
 * loop. Return nonzero to abort. */
typedef int (*llm_token_cb)(const char *piece, int32_t id, void *user);

/* Prompt KV reuse: a chat or agent client resends the whole conversation
 * every request, so a prompt usually starts with the previous request's
 * prompt and output.  Generation keeps the KV of that common prefix and
 * prefills only the rest (llm_stats.prompt_cached).  Only KV that a fresh
 * prefill would reproduce bit for bit is kept, so the output never depends on
 * earlier requests.  LLM_KV_REUSE=0 turns it off; llm_step, llm_pair,
 * llm_triple and llm_batch drop the kept prefix.
 * qwen35 keeps its recurrent state for one position only, so it resumes at
 * checkpoints (after Tandem's agent checkpoints): each request copies the
 * state where its prompt diverges from the previous one and before its last
 * token, and the next request resumes at the latest one within its common
 * prefix, or at the state the previous request ended with when it continues
 * all of it.  LLM_CKPT (default 4) checkpoints are kept, LLM_CKPT_MIN
 * (default 32) tokens apart at least. */

/* Multi-turn chat: render with the model template, prefill, sample.
 * Returns 0 on success, -1 on error. */
int llm_chat(llm_engine *e, const tok_msg *msgs, int n,
	     const llm_params *p, llm_token_cb cb, void *user, llm_stats *st);

/* Raw completion: encode the prompt as-is; prepend BOS when add_bos and the
 * tokenizer policy allows it. */
int llm_complete(llm_engine *e, const char *prompt, int add_bos,
		 const llm_params *p, llm_token_cb cb, void *user, llm_stats *st);

/* Low-level hooks for verification: one decode step / batch recompute,
 * logits written to a caller buffer of n_vocab floats.  qwen35 keeps one
 * recurrent state rather than per-position KV: a step at pos continues from
 * the state the steps before it left, so steps must come in position order
 * (pos 0 starts over). */
int llm_step(llm_engine *e, int tok, int pos, float *logits);
/* two tokens in one weight read; logits2 holds two n_vocab rows */
int llm_pair(llm_engine *e, int tokA, int tokB, int pos0, float *logits2);
/* three tokens in one weight read; logits3 holds three n_vocab rows */
int llm_triple(llm_engine *e, int tokA, int tokB, int tokC, int pos0,
               float *logits3);
/* After llm_pair / llm_triple, keep the state after their first n tokens,
 * as if only those had run (the rest were rejected drafts).  No-op (0) on
 * architectures without recurrent state; -1 when n is out of range. */
int llm_keep(llm_engine *e, int n);

/* Token-id driven generation: the decode loop of llm_complete without the
 * tokenizer.  The generated ids come back through p->out_ids. */
int llm_generate_ids(llm_engine *e, const int *ids, int n_ids,
                     const llm_params *p, llm_stats *st);

int llm_batch(llm_engine *e, const int *toks, int T, float *logits);
/* Double-precision reference forward (dequantizes from host-cached bytes). */
int llm_ref_forward(llm_engine *e, const int *toks, int T, double *logits);

/* qwen4exp router selection (q4o moe.cpp route_topk): softmax over the
 * expert logits -> top-k (lowest index wins ties) -> renorm with the
 * llama.cpp weight-sum floor.  Verification hook for the selftest; ids and
 * weights receive k entries (1 <= k <= 16, n_expert >= k). */
void llm_q4e_route_topk(const float *logits, int n_expert, int k,
                        int *ids, float *weights);

/* qwen4exp stage-9 device router (q4o route_topk_device): 1 when the
 * softmax + top-k + renorm run ON THE DEVICE (route_topk kernel present,
 * n_expert<=256, k<=16) so decode reads back only the k ids + k weights
 * instead of n_expert logits.  The selection is bit-exact to the host
 * llm_q4e_route_topk.  LLM_Q4E_DEV_ROUTE_OFF=1 forces host selection.
 * llm_q4e_dev_route_calls counts device selections since load (selftest
 * hook: proves the device path actually ran). */
int llm_q4e_dev_route_enabled(void);
uint64_t llm_q4e_dev_route_calls(void);

/* qwen4exp stage-9 i-quant expert GEMV: 1 when the quantized-upload path
 * (iq2s_gemv, on-the-fly dequant) is active for the loaded model.  The
 * LLM_Q4E_IQ_GEMV_OFF=1 environment knob forces the host-dequant -> F32
 * GEMV correctness path; both produce bit-identical logits in the sim. */
int llm_q4e_iq_gemv_enabled(void);

/* qwen4exp stage-9 group i-quant GEMV (q4o matvec_group): 1 when the
 * single-dispatch expert group path is active for the loaded model (all
 * selected experts' gate+up in one launch, down in a second, instead of
 * one launch pair per expert).  LLM_Q4E_IQ_GROUP_OFF=1 forces per-expert
 * launches; group == per-expert bit-identical (the encapsulation gate),
 * and the canonical routing-order weighted sum is unchanged.
 * llm_q4e_iq_group_calls counts group dispatch pairs since load (selftest
 * hook: proves the fused path actually ran). */
int llm_q4e_iq_group_enabled(void);
uint64_t llm_q4e_iq_group_calls(void);

/* qwen4exp expert hot-cache pool (q4o expert_pool.cpp / prefetch.cpp).
 * llm_q4e_pool_set (re)configures the host-RAM LRU expert pool at runtime:
 * mb is the total pool size in MiB (0 disables caching -> the per-token GGUF
 * read path), evict_margin the score ratio a newcomer must beat the coldest
 * resident by to evict it (>= 1), prewarm_depth the speculative runner-ups
 * offered per layer.  The pool is a cache: ON and OFF produce bit-identical
 * logits (the MoE weighted sum stays in canonical routing order).
 * llm_q4e_pool_clear drops all resident entries (cold start); reset_stats
 * zeroes the counters; enabled reports whether caching is active; stats
 * returns the hit/miss/eviction/rejected counters and byte occupancy (any
 * out pointer may be NULL). */
void llm_q4e_pool_set(int mb, double evict_margin, int prewarm_depth);
void llm_q4e_pool_clear(void);
void llm_q4e_pool_reset_stats(void);
int llm_q4e_pool_enabled(void);
void llm_q4e_pool_stats(uint64_t *hits, uint64_t *misses, uint64_t *evictions,
                        uint64_t *rejected, uint64_t *inserts,
                        uint64_t *prewarm_hits, uint64_t *bytes_used,
                        uint64_t *bytes_cap);

/* qwen4exp QSA lightning indexer (q4o attention.cpp): block selection and
 * pooling, verification hooks for the selftest (no model needed).
 * llm_q4e_idx_select: top min(n_pool, top_k/kpool) blocks by score (ties ->
 * lower index), the incomplete tail newest-first, then the 8 newest blocks
 * forced; cells receives the expanded cell list in selection order, n_sel
 * its length (n_cells = n_pool*kpool + tail, tail < kpool).
 * llm_q4e_idx_pool: mean of kpool RAW key rows -> k-norm RMSnorm -> partial
 * NeoX rope (rot dims, freq base) at pos; out is one idx_dim row. */
void llm_q4e_idx_select(const float *scores, int n_pool, int kpool,
                        int top_k, int n_cells, int *cells, int *n_sel);
void llm_q4e_idx_pool(const float *raw, const float *kn, float *out,
                      int idx_dim, int kpool, int pos, int rot,
                      float base, float eps);
/* llm_q4e_idx_scores: per-head index_q_norm + partial NeoX rope at pos on
 * the projected query q[idx_heads*idx_dim] (normed+roped rows to qout, may
 * alias q), then score[p] = sum_h relu(q_h.pooled_p)/sqrt(idx_dim) over
 * n_pool pooled rows.  The host FP order the idx_scores kernel matches. */
void llm_q4e_idx_scores(const float *q, const float *qn, float *qout,
                        const float *pooled, float *scores,
                        int idx_dim, int idx_heads, int pos, int n_pool,
                        int rot, float base, float eps);

/* qwen4exp stage-9 device indexer (q4o idx_pool / idx_scores): 1 when the
 * block pooling and per-block scoring run ON THE DEVICE (kernels present,
 * idx_dim*idx_heads <= 2048) so a decode step reads back only n_pool scores
 * instead of running the context-growing scoring on the host.  Pooled keys
 * and scores are bit-exact to the host path; the selection (top blocks +
 * tail + 8 recency) stays host.  LLM_Q4E_IDX_DEV_OFF=1 forces the host
 * pooling/scoring.  llm_q4e_idx_dev_calls counts device dispatches since
 * load (selftest hook: proves the device path actually ran). */
int llm_q4e_idx_dev_enabled(void);
uint64_t llm_q4e_idx_dev_calls(void);

/* qwen4exp PLE n-gram path (q4o ple.cpp), verification hooks for the
 * selftest (no model needed).
 * llm_q4e_ple_context: ctx[0] is the token itself, ctx[s] the token s
 * positions back (-1: missing); an EOS or a missing predecessor cuts the
 * context and reads as EOS from there on.
 * llm_q4e_ple_rows: per n-gram length n = 2..ngram the uint64 multiply/xor
 * mix picks heads_per_ngram table rows (mixed % hvoc[h] + hoff[h]).
 * llm_q4e_ple_conv: dilated depthwise conv + SiLU, out[c] =
 * silu(sum_k cw[c*K+k] * x_c(t-(K-1-k)*dil)); win is [chans][(K-1)*dil]
 * oldest-first and shifts one column, appending normed[c]. */
void llm_q4e_ple_context(int ngram, int eos, const int32_t *hist,
                         uint32_t *ctx);
void llm_q4e_ple_rows(int ngram, int hpn, const uint64_t *mult,
                      const uint64_t *hoff, const uint64_t *hvoc,
                      const uint32_t *ctx, uint32_t *rows);
void llm_q4e_ple_conv(const float *cw, const float *normed, float *win,
                      int chans, int K, int dil, float *out);

/* MTP verification hooks (qwen35 with an MTP block; -1 otherwise).
 * llm_mtp(e, 1): every following trunk step also runs the MTP block over
 * its positions, as generation does when drafting by MTP.  llm_mtp_logits:
 * the block at pos with token tok, after trunk steps through pos-1;
 * full-vocabulary logits.  llm_ref_mtp: the same at position T-1 of toks,
 * in double precision. */
int llm_mtp(llm_engine *e, int on);
int llm_mtp_logits(llm_engine *e, int tok, int pos, float *logits);
int llm_ref_mtp(llm_engine *e, const int *toks, int T, double *logits);

#endif