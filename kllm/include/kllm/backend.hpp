#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>

#include "kllm/gguf.hpp"

namespace kllm {

enum class DeviceKind { Cpu, Kuda, Cuda, Metal, Vulkan };

// ggml-exact mode: the device matvecs reproduce llama.cpp's ggml-cuda kernels
// (mmvq / mmvf) instead of kllm's own dequantise-then-F32-dot kernels. Every
// backend reads the same three-state switch so a test can pin one mode for a
// whole process without re-execing:
//
//   -1  follow the environment / the backend's own default
//    0  force kllm's own kernels (the Metal/CPU decode contract)
//    1  force the ggml port
//
// The slot is a function-local static, so the inline functions below share one
// instance across every translation unit.
inline int& ggml_exact_override_slot() {
  static int mode = -1;
  return mode;
}
inline void set_ggml_exact_override(int mode) { ggml_exact_override_slot() = mode; }
inline int ggml_exact_override() { return ggml_exact_override_slot(); }
// Restores the environment/default behaviour. Meant for tests that flip the
// switch and have to hand the process back unchanged.
struct GgmlExactOverride {
  explicit GgmlExactOverride(int mode) : prev(ggml_exact_override()) {
    set_ggml_exact_override(mode);
  }
  ~GgmlExactOverride() { set_ggml_exact_override(prev); }
  GgmlExactOverride(const GgmlExactOverride&) = delete;
  GgmlExactOverride& operator=(const GgmlExactOverride&) = delete;
  int prev;
};

// Device memory owned by a backend.
class Buffer {
 public:
  virtual ~Buffer() = default;
  virtual void* data() = 0;
  virtual const void* data() const = 0;
  virtual size_t size() const = 0;
};

class ExecutionGraph {
 public:
  virtual ~ExecutionGraph() = default;
  virtual void replay() = 0;
};

class Completion {
 public:
  virtual ~Completion() = default;
  virtual bool ready() const = 0;
  virtual void wait() = 0;
};

// The compute seam. Everything device-specific lives behind this interface so
// the engine core stays portable: the CUDA implementation sits in
// src/backend/cuda, and a Metal one can be added under src/backend/metal
// without touching the callers.
class Backend {
 public:
  virtual ~Backend() = default;

  virtual const char* name() const = 0;
  virtual DeviceKind kind() const = 0;
  // One line for logs, e.g. "cuda sm_121 x 48 SMs".
  virtual std::string describe() const = 0;

  // Creates the backend's compute pipelines before inference starts, so latency
  // on the first prompt is the model's work rather than driver compilation.
  virtual void warmup_pipelines() {}

  virtual std::unique_ptr<Buffer> alloc(size_t bytes) = 0;
  // True when the backend can back an expert layer arena with memory that the
  // CPU and device address at the same virtual address. alloc_shared() then
  // returns a host-visible pointer that is also a device pointer.
  virtual bool supports_shared_pool() const { return false; }
  virtual void* alloc_shared(size_t bytes) { (void)bytes; return nullptr; }
  virtual void free_shared(void* p, size_t bytes) { (void)p; (void)bytes; }
  // One-time cache handoff after the shared pool is mapped, before device reads.
  virtual void finish_shared_pool() {}
  // Make CPU writes into the shared pool visible to the device after a slot is
  // recycled. No-op when the device mapping bypasses its cache coherently.
  virtual void sync_shared_writes() {}
  // Optional backend-owned scratch range for staging host weight slots on the
  // device. Returns nullptr when the caller should keep a per-layer buffer.
  virtual void* staging_scratch(size_t bytes) { (void)bytes; return nullptr; }
  // Bytes this backend has handed out and still holds, and what the device
  // reports as free/total. On a unified-memory part the two overlap with host
  // RSS, so a caller has to read both to see the whole picture.
  virtual uint64_t allocated_bytes() const = 0;
  virtual void memory_info(uint64_t* free_bytes, uint64_t* total_bytes) const = 0;
  // dst and src are raw device pointers, which lets callers address sub-ranges
  // of one allocation.
  virtual void copy_to_device(void* dst, const void* src, size_t bytes) = 0;
  // Write host-visible device memory directly, without retiring queued GPU
  // work. The caller must ensure no pending command touches the destination.
  virtual void copy_host_visible(void* dst, const void* src, size_t bytes) {
    copy_to_device(dst, src, bytes);
  }
  virtual void copy_to_host(void* dst, const void* src, size_t bytes) = 0;
  void copy_to_device(Buffer& dst, const void* src, size_t bytes) {
    if (bytes > dst.size()) throw std::out_of_range("copy larger than the buffer");
    copy_to_device(dst.data(), src, bytes);
  }
  void copy_to_host(void* dst, const Buffer& src, size_t bytes) {
    if (bytes > src.size()) throw std::out_of_range("copy larger than the buffer");
    copy_to_host(dst, src.data(), bytes);
  }
  virtual void synchronize() = 0;
  virtual bool has_execution_graph() const { return false; }
  virtual uint64_t graph_capture_serial() const { return 0; }
  virtual std::unique_ptr<ExecutionGraph> capture_graph(const std::function<void()>& enqueue) {
    (void)enqueue;
    throw std::runtime_error("this backend cannot capture an execution graph");
  }
  // Names the next synchronize() in diagnostics; backtraces are unreliable at -O2.
  virtual void set_sync_tag(const char*) {}

  // Hands the queued work to the device without waiting for it, so the host can
  // go on to something that does not depend on the result. The next
  // synchronize() still waits for all of it.
  virtual void submit() { synchronize(); }
  virtual std::unique_ptr<Completion> submit_completion() {
    synchronize();
    return nullptr;
  }

  // True when matvec() runs a kernel for this type on the device.
  virtual bool has_matvec(GGMLType type) const = 0;
  // Optional weight-layout hook: a backend may repack uploaded matrices into
  // its own tiled layout. weight_storage_bytes() sizes the device buffer,
  // prepare_weight() runs once on the uploaded bytes, and unpack_weight_row()
  // exposes one logical row for host-side lookups (token embeddings).
  virtual bool repacks_weights() const { return false; }
  virtual size_t weight_storage_bytes(GGMLType type, uint64_t rows, uint64_t cols,
                                      size_t logical_bytes) const {
    (void)type; (void)rows; (void)cols;
    return logical_bytes;
  }
  virtual void prepare_weight(void* data, GGMLType type, uint64_t rows, uint64_t cols,
                              size_t logical_bytes) {
    (void)data; (void)type; (void)rows; (void)cols; (void)logical_bytes;
  }
  virtual bool unpack_weight_row(GGMLType type, const void* packed, uint32_t row,
                                 float* out, uint32_t k) const {
    (void)type; (void)packed; (void)row; (void)out; (void)k;
    return false;
  }
  // Packed weight layout: backends that repack Q4_K/Q6_K matrices on upload
  // (the KUDA IMMA kernels) return true here and expose matvec_packed(), which
  // receives the packed bytes for the same logical rows x cols shape.
  virtual bool packed_weight(GGMLType type) const { (void)type; return false; }
  virtual void matvec_packed(GGMLType type, const void* w, const void* x, void* y,
                             uint64_t rows, uint64_t cols) {
    (void)type; (void)w; (void)x; (void)y; (void)rows; (void)cols;
    throw std::runtime_error("matvec_packed is not implemented on this backend");
  }

  // y[rows] = W * x with W a rows x cols quantized matrix. w and y are device
  // pointers, which lets callers address sub-ranges of one allocation; x is a
  // host vector.
  virtual void matvec(GGMLType type, const void* w, const float* x, void* y,
                      uint64_t rows, uint64_t cols) = 0;
  void matvec(GGMLType type, const Buffer& w, const float* x, Buffer& y,
              uint64_t rows, uint64_t cols) {
    matvec(type, w.data(), x, y.data(), rows, cols);
  }
  // y[t][rows] = W * xs[t] for every t in [0, n), so a matrix that several
  // tokens need is read once instead of n times. `xs` is a host block of
  // n * cols floats and `y` a device block of n * rows floats.
  virtual void matvec_batch(GGMLType type, const void* w, const float* xs, void* y,
                            uint64_t rows, uint64_t cols, uint32_t n) = 0;
  // Same contract as matvec_batch(), but leaves the dispatch in the open command
  // buffer instead of committing and waiting around it. A caller that issues
  // many in a row then pays one round trip for the chain rather than two per
  // call, which is what makes a per-expert loop affordable. y is only readable
  // after the caller synchronises.
  virtual void matvec_batch_queued(GGMLType type, const void* w, const float* xs, void* y,
                                   uint64_t rows, uint64_t cols, uint32_t n) {
    matvec_batch(type, w, xs, y, rows, cols, n);
  }
  // matvec_batch_queued() with xs already on the device. Passing a device buffer
  // as the host xs of matvec_batch() would memcpy it into staging on the CPU,
  // which reads whatever the queued kernels have not written yet.
  virtual void matvec_batch_device_queued(GGMLType type, const void* w, const void* xs, void* y,
                                          uint64_t rows, uint64_t cols, uint32_t n) {
    matvec_batch(type, w, static_cast<const float*>(xs), y, rows, cols, n);
  }
  void matvec_batch(GGMLType type, const Buffer& w, const float* xs, Buffer& y,
                    uint64_t rows, uint64_t cols, uint32_t n) {
    matvec_batch(type, w.data(), xs, y.data(), rows, cols, n);
  }
  // Batched dense prefill path (device-resident activations).
  virtual bool has_prefill_batch() const { return false; }
  virtual bool prefill_packed_weights() const { return false; }
  virtual bool prefill_gemm(GGMLType type, const void* w, const void* x, void* y,
                            uint64_t rows, uint64_t cols, uint32_t n_tokens) {
    (void)type; (void)w; (void)x; (void)y; (void)rows; (void)cols; (void)n_tokens;
    return false;
  }
  virtual bool prefill_silu_mul_pack(const float* g, const float* u,
                                     void* out_key, uint64_t n, uint64_t cols,
                                     uint32_t n_tokens, uint64_t out_rows,
                                     GGMLType down_type) {
    (void)g; (void)u; (void)out_key; (void)n; (void)cols; (void)n_tokens;
    (void)out_rows; (void)down_type;
    return false;
  }
  virtual bool prefill_add_rms_norm_pack_wh(float* dst, const float* add,
                                            const float* gamma, float* y,
                                            uint64_t rows, uint64_t n,
                                            float eps, const void* pack_key) {
    (void)dst; (void)add; (void)gamma; (void)y; (void)rows; (void)n;
    (void)eps; (void)pack_key;
    return false;
  }
  virtual bool prefill_qkv_gemm(const void* wq, const void* wk, GGMLType tv,
                                const void* wv, const void* x, void* yq,
                                void* yk, void* yv, uint64_t q_rows,
                                uint64_t kv_rows, uint64_t cols,
                                uint32_t n_tokens) {
    (void)wq; (void)wk; (void)tv; (void)wv; (void)x; (void)yq; (void)yk;
    (void)yv; (void)q_rows; (void)kv_rows; (void)cols; (void)n_tokens;
    return false;
  }
  virtual bool prefill_rope_kv(float* q, const float* kt, const float* vt,
                               void* kcache, void* vcache, const float* ropecs,
                               uint32_t n_tokens, uint32_t pos0, uint32_t heads,
                               uint32_t kv_heads, uint32_t hd, float base,
                               const float* ff, bool kv_half) {
    (void)q; (void)kt; (void)vt; (void)kcache; (void)vcache; (void)ropecs;
    (void)n_tokens; (void)pos0; (void)heads; (void)kv_heads; (void)hd;
    (void)base; (void)ff; (void)kv_half;
    return false;
  }
  virtual bool prefill_attention(const float* q, const void* kcache, const void* vcache,
                                 float* out, uint32_t n_tokens, uint32_t heads,
                                 uint32_t kv_heads, uint32_t hd, uint32_t pos0,
                                 float scale, bool kv_half) {
    (void)q; (void)kcache; (void)vcache; (void)out; (void)n_tokens; (void)heads;
    (void)kv_heads; (void)hd; (void)pos0; (void)scale; (void)kv_half;
    return false;
  }
  virtual bool prefill_attention_rope_quant(const float* q, const float* kt,
                                            const float* vt, void* kcache,
                                            void* vcache, float* out,
                                            const float* ropecs, uint32_t n_tokens,
                                            uint32_t pos0, uint32_t heads,
                                            uint32_t kv_heads, uint32_t hd,
                                            float scale, bool kv_half) {
    (void)q; (void)kt; (void)vt; (void)kcache; (void)vcache; (void)out;
    (void)ropecs; (void)n_tokens; (void)pos0; (void)heads; (void)kv_heads;
    (void)hd; (void)scale; (void)kv_half;
    return false;
  }
  virtual bool copy_device_f32(void* dst, const void* src, uint64_t n) {
    (void)dst; (void)src; (void)n;
    return false;
  }

  virtual bool embed_rows_q6k16(const void* w, const int* tok_dev, void* out,
                                uint32_t n, uint32_t k) {
    (void)w; (void)tok_dev; (void)out; (void)n; (void)k;
    return false;
  }
  // out[i] = silu(a[i]) * b[i] on device pointers.
  virtual void silu_mul(const float* a, const float* b, float* out, uint64_t n) = 0;
  // dst[i] += src[i] on device pointers (dense transformer residual add).
  virtual void add_inplace(float* dst, const float* src, uint64_t n) = 0;
  // Fused query/key RoPE for one decode token; returns false to fall back.
  virtual bool rope_qk_fused(float* q, uint32_t rows_q, float* k, uint32_t rows_k,
                             uint32_t cols, uint32_t pos, float base,
                             const float* ff, bool neox) {
    (void)q; (void)rows_q; (void)k; (void)rows_k; (void)cols; (void)pos;
    (void)base; (void)ff; (void)neox;
    return false;
  }
  // dst += add followed by y = rmsnorm(dst) * gamma (one row of n values).
  virtual void add_rms_norm(float* dst, const float* add, const float* gamma,
                            float* y, uint64_t n, float eps) {
    add_inplace(dst, add, n);
    rms_norm_grouped(dst, gamma, y, 1, static_cast<uint32_t>(n), eps, 1);
  }
  // Same for `rows` contiguous rows sharing gamma: dst[r] += add[r],
  // y[r] = rmsnorm(dst[r]) * gamma.
  virtual void add_rms_norm_rows(float* dst, const float* add,
                                 const float* gamma, float* y,
                                 uint64_t rows, uint64_t n, float eps) {
    for (uint64_t r = 0; r < rows; ++r)
      add_rms_norm(dst + r * n, add + r * n, gamma, y + r * n, n, eps);
  }
  // Batched FFN gate/up projection with SwiGLU epilogue:
  // h[t,row] = silu(Wg[row] . x[t]) * (Wu[row] . x[t]).  Returns false to fall
  // back to two prefill_gemm() calls plus silu_mul().
  virtual bool prefill_gate_up_silu(GGMLType type, const void* wg, const void* wu,
                                    const void* x, void* h, uint64_t rows,
                                    uint64_t cols, uint32_t n_tokens) {
    (void)type; (void)wg; (void)wu; (void)x; (void)h; (void)rows; (void)cols;
    (void)n_tokens;
    return false;
  }
  // Optional fused multi-matrix GEMV: y[i] = W[i] * x for up to 3 matrices of
  // the same quant type sharing x.  Returns false when not handled; the caller
  // then issues individual matvec_device() calls.
  virtual bool matvec_fused3(GGMLType type,
                             const void* w0, void* y0, uint64_t n0,
                             const void* w1, void* y1, uint64_t n1,
                             const void* w2, void* y2, uint64_t n2,
                             const void* x, uint64_t cols) {
    (void)type; (void)w0; (void)y0; (void)n0; (void)w1; (void)y1; (void)n1;
    (void)w2; (void)y2; (void)n2; (void)x; (void)cols;
    return false;
  }
  virtual bool matvec_fused3_ro(GGMLType type,
                                const void* w0, void* y0, uint64_t n0,
                                const void* w1, void* y1, uint64_t n1,
                                const void* w2, void* y2, uint64_t n2,
                                const void* x, uint64_t cols) {
    return matvec_fused3(type, w0, y0, n0, w1, y1, n1, w2, y2, n2, x, cols);
  }
  // Packed quantized Q/K/V GEMV in one launch when the backend has a
  // mixed-type kernel (e.g. Q4_K Q/K + Q6_K V). Returns false to fall back.
  virtual bool matvec_qkv_packed(const void* wq, void* yq, uint64_t nq,
                                 const void* wk, void* yk, uint64_t nk,
                                 const void* wv, void* yv, uint64_t nv,
                                 GGMLType tq, GGMLType tk, GGMLType tv,
                                 const void* x, uint64_t cols) {
    (void)wq; (void)yq; (void)nq; (void)wk; (void)yk; (void)nk;
    (void)wv; (void)yv; (void)nv; (void)tq; (void)tk; (void)tv;
    (void)x; (void)cols;
    return false;
  }
  // h[r] = silu(gate[r]) * up[r] for two same-type matrices sharing x;
  // returns false to fall back to separate matvecs + silu_mul.
  virtual bool matvec_gate_2phase(const void* wg, const void* wu, void* gatef, void* h,
                                  uint64_t rows, const void* x, uint64_t cols) {
    (void)wg; (void)wu; (void)gatef; (void)h; (void)rows; (void)x; (void)cols;
    return false;
  }
  virtual bool matvec_gate_seq(const void* wg, const void* wu, void* h, uint64_t rows,
                               const void* x, uint64_t cols) {
    (void)wg; (void)wu; (void)h; (void)rows; (void)x; (void)cols;
    return false;
  }
  virtual bool matvec_gate_seq_norm(const void* wg, const void* wu, void* h, uint64_t rows,
                                    const void* x, const void* gamma, uint64_t cols,
                                    float eps) {
    (void)wg; (void)wu; (void)h; (void)rows; (void)x; (void)gamma; (void)cols; (void)eps;
    return false;
  }
  virtual bool matvec_norm_gate(const void* w, void* y, uint64_t rows, const void* x,
                                const void* gamma, void* xn_out, uint64_t cols, float eps) {
    (void)w; (void)y; (void)rows; (void)x; (void)gamma; (void)xn_out; (void)cols; (void)eps;
    return false;
  }
  virtual bool matvec_gate_up_silu(const void* wu, const void* gate, void* h, uint64_t rows,
                                   const void* x, uint64_t cols) {
    (void)wu; (void)gate; (void)h; (void)rows; (void)x; (void)cols;
    return false;
  }
  virtual bool matvec_gate_silu(GGMLType type, const void* wg, const void* wu,
                                void* h, uint64_t rows, const void* x,
                                uint64_t cols) {
    (void)type; (void)wg; (void)wu; (void)h; (void)rows; (void)x; (void)cols;
    return false;
  }
  // True when the backend has the fused residual-norm + GEMV kernels used
  // by the dense decode path (residual add in o/down epilogues, RMSNorm
  // folded into the qkv and gate/up launches).
  virtual bool dense_norm_fusion() const { return false; }
  virtual bool matvec_add_residual(GGMLType type, const void* w, const void* x,
                                   void* res, uint64_t rows, uint64_t cols) {
    (void)type; (void)w; (void)x; (void)res; (void)rows; (void)cols;
    return false;
  }
  virtual bool matvec_qkv_norm(GGMLType type,
                               const void* w0, void* y0, uint64_t n0,
                               const void* w1, void* y1, uint64_t n1,
                               const void* w2, void* y2, uint64_t n2,
                               const void* x, const void* gamma, void* xn_out,
                               uint64_t cols, float eps) {
    (void)type; (void)w0; (void)y0; (void)n0; (void)w1; (void)y1; (void)n1;
    (void)w2; (void)y2; (void)n2; (void)x; (void)gamma; (void)xn_out;
    (void)cols; (void)eps;
    return false;
  }
  virtual bool matvec_gate_down_fused(const void* wg, const void* wu,
                                      const void* wd, bool down_q6,
                                      void* h, void* x, const void* gamma,
                                      uint64_t cols, uint64_t rows, float eps) {
    (void)wg; (void)wu; (void)wd; (void)down_q6; (void)h; (void)x;
    (void)gamma; (void)cols; (void)rows; (void)eps;
    return false;
  }
  virtual bool matvec_gate_silu_norm(GGMLType type, const void* wg, const void* wu,
                                     void* h, uint64_t rows, const void* x,
                                     const void* gamma, uint64_t cols, float eps) {
    (void)type; (void)wg; (void)wu; (void)h; (void)rows; (void)x;
    (void)gamma; (void)cols; (void)eps;
    return false;
  }
  virtual bool dense_qkv_rope_fusion() const { return false; }
  // Fused packed-weight decode helpers (Orin GA10B IMMA path).
  virtual bool dense_gemv_fusion() const { return false; }
  virtual bool set_rope_table(const float* cs, uint64_t n) {
    (void)cs; (void)n;
    return false;
  }
  // s = res + add; x = rmsnorm(s) * gamma; then packed QKV GEMV into
  // yq/yk/yv (and optional interleaved RoPE at pos using the rope table).
  virtual bool matvec_qkv_add_norm(
      const void* wq, void* yq, uint64_t nq,
      const void* wk, void* yk, uint64_t nk,
      const void* wv, void* yv, uint64_t nv,
      GGMLType tq, GGMLType tk, GGMLType tv,
      const float* res, const float* add, float* s, const float* gamma,
      uint64_t cols, float eps, uint32_t pos, uint32_t head_dim, bool rope) {
    (void)wq; (void)yq; (void)nq; (void)wk; (void)yk; (void)nk;
    (void)wv; (void)yv; (void)nv; (void)tq; (void)tk; (void)tv;
    (void)res; (void)add; (void)s; (void)gamma; (void)cols; (void)eps;
    (void)pos; (void)head_dim; (void)rope;
    return false;
  }
  // s = res + add; x = rmsnorm(s) * gamma; then packed Q4_K gate/up with
  // h = silu(gate) * up (or gelu_tanh(gate) * up when gelu is set).
  virtual bool matvec_ffn_add_norm_silu(
      const void* wg, const void* wu, float* h, uint64_t rows,
      const float* res, const float* add, float* s, const float* gamma,
      uint64_t cols, float eps, bool gelu) {
    (void)wg; (void)wu; (void)h; (void)rows; (void)res; (void)add;
    (void)s; (void)gamma; (void)cols; (void)eps; (void)gelu;
    return false;
  }
  // Gemma4 fused tail ops: post-attention rms_add in front of the FFN kernel
  // and post-FFN rms_add in front of the PLE gate GEMV. Return false to let
  // the caller use the separate kernels.
  virtual bool matvec_gemma_ffn_pre_norm(
      const void* wg, const void* wu, float* h, uint64_t rows,
      const float* oproj, const float* xres, const float* post_gamma,
      float* out_res, const float* ffn_gamma, uint64_t cols, float eps,
      bool gelu) {
    (void)wg; (void)wu; (void)h; (void)rows; (void)oproj; (void)xres;
    (void)post_gamma; (void)out_res; (void)ffn_gamma; (void)cols; (void)eps;
    (void)gelu;
    return false;
  }
  virtual bool matvec_gemma_ple_gate(
      const void* w, const float* down, const float* ffn_post,
      const float* proj_new, float* x_res, const float* ple_u, float* out,
      uint64_t rows, uint64_t cols, float eps) {
    (void)w; (void)down; (void)ffn_post; (void)proj_new; (void)x_res;
    (void)ple_u; (void)out; (void)rows; (void)cols; (void)eps;
    return false;
  }
  // Per-head RMSNorm + RoPE for q/k and optional V norm in one launch.
  virtual bool rms_rope_qkv_fused(float* q, const float* gq,
                                  float* k, const float* gk,
                                  float* v, const float* gv,
                                  uint32_t heads_q, uint32_t heads_k,
                                  uint32_t cols, uint32_t pos, float base,
                                  const float* ff, bool neox, float eps) {
    (void)q; (void)gq; (void)k; (void)gk; (void)v; (void)gv;
    (void)heads_q; (void)heads_k; (void)cols; (void)pos; (void)base;
    (void)ff; (void)neox; (void)eps;
    return false;
  }
  // Dequantize one Q5_K row of a [K, N] tensor to out[0..k).
  virtual bool row_dequant_q5k(const void* w, uint32_t row, float* out,
                               uint32_t k) {
    (void)w; (void)row; (void)out; (void)k;
    return false;
  }
  // y[i] = gelu_tanh(W[i] . x) * g[i] for an F32 row-major matrix.
  virtual bool matvec_f32_gelu(const void* w, const void* x, float* y,
                               const float* g, uint64_t rows, uint64_t cols) {
    (void)w; (void)x; (void)y; (void)g; (void)rows; (void)cols;
    return false;
  }
  // Per-head RMSNorm + RoPE for q/k rows in one launch.
  virtual bool rms_rope_qk_fused(float* q, uint32_t rows_q, uint32_t heads_q,
                                 const float* gq,
                                 float* k, uint32_t rows_k, uint32_t heads_k,
                                 const float* gk,
                                 uint32_t cols, uint32_t pos, float base,
                                 const float* ff, bool neox, float eps) {
    (void)q; (void)rows_q; (void)heads_q; (void)gq;
    (void)k; (void)rows_k; (void)heads_k; (void)gk;
    (void)cols; (void)pos; (void)base; (void)ff; (void)neox; (void)eps;
    return false;
  }
  // s = a + b; y = rmsnorm(s) * gamma, with s distinct from y and allowed
  // to alias a or b.
  virtual bool add_rms_norm_to(const float* a, const float* b, float* s,
                               const float* gamma, float* y,
                               uint64_t n, float eps) {
    (void)a; (void)b; (void)s; (void)gamma; (void)y; (void)n; (void)eps;
    return false;
  }
  // GPU virtual address for a device buffer pointer (0 when unavailable).
  virtual uint64_t device_address(const void* p) const { (void)p; return 0; }
  // Called once after the dense engine has preloaded all weights.
  virtual void post_preload() {}
  virtual void set_persist_output(const void* out_norm, const void* out_head,
                                  void* logits, void* xn, void* proj,
                                  void* gate, void* up, void* down,
                                  const void* ropecs, void* argmax_buf,
                                  uint32_t n_vocab) {
    (void)out_norm; (void)out_head; (void)logits; (void)xn; (void)proj;
    (void)gate; (void)up; (void)down; (void)ropecs; (void)argmax_buf;
    (void)n_vocab;
  }
  virtual bool persist_outputs_logits() const { return false; }

  // Optional persistent full-layer decode: the device table holds per-layer
  // GPU addresses; returns false to fall back to the per-op decode path.
  virtual bool llama_persist_supported() const { return false; }
  virtual bool llama_persist_step(const void* desc, uint32_t pos, float eps,
                                  float rope_base, uint32_t gen0) {
    (void)desc; (void)pos; (void)eps; (void)rope_base; (void)gen0;
    return false;
  }
  virtual bool matvec_qkv_norm_rope(GGMLType type,
                                    const void* w0, void* y0, uint64_t n0,
                                    const void* w1, void* y1, uint64_t n1,
                                    const void* w2, void* y2, uint64_t n2,
                                    const void* x, const void* gamma, void* xn_out,
                                    uint64_t cols, float eps, uint32_t pos,
                                    float base, const float* ff, uint32_t hd) {
    (void)type; (void)w0; (void)y0; (void)n0; (void)w1; (void)y1; (void)n1;
    (void)w2; (void)y2; (void)n2; (void)x; (void)gamma; (void)xn_out;
    (void)cols; (void)eps; (void)pos; (void)base; (void)ff; (void)hd;
    return false;
  }
  // In-place rotary embedding in ggml interleaved pair order over `rows` rows
  // of `cols` values at absolute position `pos`.  `ff`, when non-null, is a
  // device pointer to the per-frequency scaling factors (rope_freqs.weight):
  // theta = pos * base^(-2j/cols) / ff[j].
  virtual void rope_pairs(float* x, uint32_t rows, uint32_t cols, uint32_t pos, float base,
                          const float* ff) = 0;
  // NeoX split-half rotary embedding over the first n_rot values of each
  // `cols`-wide row (qwen3 / gemma4).  Pair j and j + n_rot/2 rotate by
  // theta = pos * base^(-2j/n_rot) / ff[j].
  virtual void rope_neox(float* x, uint32_t rows, uint32_t cols, uint32_t n_rot, uint32_t pos,
                         float base, const float* ff) {
    (void)x; (void)rows; (void)cols; (void)n_rot; (void)pos; (void)base; (void)ff;
    throw std::runtime_error("rope_neox is not implemented on this backend");
  }
  // out[i] = gelu_tanh(a[i]) * b[i] (gemma dense FFN / PLE gating).
  virtual void gelu_mul(const float* a, const float* b, float* out, uint64_t n) {
    (void)a; (void)b; (void)out; (void)n;
    throw std::runtime_error("gelu_mul is not implemented on this backend");
  }
  // x[i] *= scale.
  virtual void scale_inplace(float* x, float scale, uint64_t n) {
    (void)x; (void)scale; (void)n;
    throw std::runtime_error("scale_inplace is not implemented on this backend");
  }
  // y = residual + rmsnorm(x) * gamma (single row of n values; gemma4 post
  // attention/ffw norms).  Alias-safe like rms_add.cu.
  virtual void rms_add(const float* x, const float* gamma, const float* residual, float* y,
                       uint64_t n, float eps) {
    (void)x; (void)gamma; (void)residual; (void)y; (void)n; (void)eps;
    throw std::runtime_error("rms_add is not implemented on this backend");
  }
  // y = (residual + rmsnorm(x) * gamma) * (*scale); y2 = rmsnorm(y) * gamma2.
  virtual void rms_add_scale_norm(const float* x, const float* gamma, const float* residual,
                                  const float* scale, float* y, const float* gamma2, float* y2,
                                  uint64_t n, float eps) {
    (void)x; (void)gamma; (void)residual; (void)scale; (void)y; (void)gamma2; (void)y2;
    (void)n; (void)eps;
    throw std::runtime_error("rms_add_scale_norm is not implemented on this backend");
  }
  virtual bool attn_o_res_q4(const void* wo, const float* q, const void* k_cache,
                             const void* v_cache, float* attn, uint32_t heads,
                             uint32_t kv_heads, uint32_t head_dim, uint32_t plen,
                             float scale, float* x, uint64_t rows, uint64_t cols) {
    (void)wo; (void)q; (void)k_cache; (void)v_cache; (void)attn; (void)heads;
    (void)kv_heads; (void)head_dim; (void)plen; (void)scale; (void)x;
    (void)rows; (void)cols;
    return false;
  }
  // Single-query grouped-query attention over an F32 KV cache laid out
  // [n_kv][n_head_kv][head_dim].  q/out are [n_head][head_dim].
  virtual void gqa_decode(const float* q, const float* k_cache, const float* v_cache,
                          uint32_t n_kv, uint32_t n_head, uint32_t n_head_kv, uint32_t head_dim,
                          float scale, float* out) = 0;
  // out[i] += sigmoid(gate[0]) * x[i], with gate a device pointer to one logit.
  // Lets a gate that was computed on the device scale a vector without a round
  // trip. One dispatch covers a window of n_tokens: out and x are
  // [n_tokens][n] and gate is [n_tokens].
  virtual void gated_add(float* out, const float* x, const float* gate, uint64_t n,
                         uint32_t n_tokens) = 0;
  // out[c] = sum over s of w[s] * d[s * n + c], with d and out device pointers
  // and w a host array of n_slots weights. Keeps a whole mixture of experts on
  // the device instead of copying every expert's output back.
  //
  // `order`, when non-null, is a host array of n_slots layout indices: reduction
  // step s accumulates layout slot order[s] instead of s. The caller uses this to
  // sum in a canonical (routing) order regardless of the resident-first staging
  // order, so pool eviction cannot change the FP accumulation order — the cache
  // transparency invariant. Null means identity (layout order).
  virtual void weighted_sum(const float* d, const float* w, uint32_t n_slots, uint64_t n,
                            float* out, const uint32_t* order = nullptr) = 0;

  // The calls below let a caller queue a whole chain of device steps and
  // synchronise once, instead of paying a round trip per op. Every pointer is a
  // device pointer unless noted.
  virtual void copy_to_device_async(void* dst, const void* src, size_t bytes) = 0;
  virtual void copy_to_host_async(void* dst, const void* src, size_t bytes) = 0;
  // Device-to-device copy. Backends whose device memory is host memory get this
  // for free; a GPU backend has to override it with a real blit or the copy
  // silently turns into a host round trip.
  virtual void blit_device(void* dst, const void* src, size_t bytes) {
    copy_to_device(dst, src, bytes);
  }
  // Same contract as matvec(), but x already lives on the device.
  virtual void matvec_device(GGMLType type, const void* w, const void* x, void* y,
                             uint64_t rows, uint64_t cols) = 0;
  // `count` matrices of one shape in a single dispatch: w_off[i] and x_off[i]
  // are byte offsets from w and x to matrix i, and y receives count*rows floats
  // with matrix i at [i*rows, (i+1)*rows). A backend that cannot address them
  // all through one binding falls back to count matvec_device() calls, which is
  // why the offsets are relative to a caller-chosen base rather than absolute.
  //
  // ENCAPSULATION INVARIANT: the fused dispatch MUST produce bitwise-identical
  // rows to the per-member matvec_device() fallback, for every shape, count and
  // quant type. The caller switches between the two based on buffer layout (the
  // expert pool's `groupable` test), which is a cache-management detail that has
  // to stay invisible to the math. Any "optimization" that changes the floating
  // point summation order between the fused and per-member paths — a dual
  // accumulator, a different super-block stride, a tg_sum vs simd_sum reduction
  // — is FORBIDDEN: it makes eviction change the FFN result and flips near-tie
  // greedy tokens across pool tiers. Verify with bench_group_equiv (bitwise A/B)
  // after touching either path. See the matvec_group_w walk in kernels.metal.
  virtual void matvec_group(GGMLType type, const void* w, const uint32_t* w_off, const void* x,
                            const uint32_t* x_off, uint32_t count, void* y, uint64_t rows,
                            uint64_t cols) {
    for (uint32_t i = 0; i < count; ++i) {
      matvec_device(type, static_cast<const uint8_t*>(w) + w_off[i],
                    static_cast<const uint8_t*>(x) + x_off[i],
                    static_cast<uint8_t*>(y) + static_cast<size_t>(i) * rows * sizeof(float),
                    rows, cols);
    }
  }
  // True when the backend can run the router's top-k on the device, which is
  // what lets a whole token become one command buffer with no logits read-back.
  virtual bool has_device_route() const { return false; }
  // One launch per layer for a DeltaNet prompt window: the convolution and
  // recurrence stay sequential over tokens inside each block, but the state
  // stays in registers for the whole window. Returns false when the backend
  // cannot run the fused form, and the caller replays its per-token kernels.
  virtual bool deltanet_conv_step_batch(const float* qkvz, uint32_t qkvz_stride, uint32_t n_qkv,
                                        const float* kern, float* conv_state, uint32_t channels,
                                        uint32_t conv_k, const float* ba, uint32_t ba_stride,
                                        const float* dt_bias, const float* a, const float* norm,
                                        float* ssm_state, float* conv_out, float* normed,
                                        uint32_t out_stride, uint32_t nk, uint32_t nv,
                                        uint32_t S, float eps, float eps_over_n,
                                        float inv_sqrt_n, uint32_t n_tokens) {
    (void)qkvz; (void)qkvz_stride; (void)n_qkv; (void)kern; (void)conv_state; (void)channels;
    (void)conv_k; (void)ba; (void)ba_stride; (void)dt_bias; (void)a; (void)norm; (void)ssm_state;
    (void)conv_out; (void)normed; (void)out_stride; (void)nk; (void)nv; (void)S; (void)eps;
    (void)eps_over_n; (void)inv_sqrt_n; (void)n_tokens;
    return false;
  }

  // Same kernel as attn_norm_rope over a whole prompt window: blockIdx.y picks
  // the token, each row's arithmetic is unchanged, and positions advance by one
  // per token. Returns false when the shape is unsupported.
  virtual bool attn_norm_rope_batch(const float* src, const float* w, float* dst, float* gate,
                                    uint32_t n_head, uint32_t head_dim, uint32_t pair_stride,
                                    bool want_gate, float eps, uint32_t n_rot, float freq_base,
                                    float pos, uint32_t n_tokens, uint32_t src_token_stride,
                                    uint32_t dst_token_stride, uint32_t gate_token_stride) {
    (void)src; (void)w; (void)dst; (void)gate; (void)n_head; (void)head_dim; (void)pair_stride;
    (void)want_gate; (void)eps; (void)n_rot; (void)freq_base; (void)pos; (void)n_tokens;
    (void)src_token_stride; (void)dst_token_stride; (void)gate_token_stride;
    return false;
  }

  // Batched router top-k for the 256-expert, top-8 shape: runs on the same
  // warp layout and arithmetic as route_topk_fused, writing ids and normalized
  // weights for n_tokens rows.
  virtual bool has_route_topk_batch() const { return false; }
  virtual bool route_topk_256_k8_batch(const float* logits_dev, uint32_t n_tokens,
                                       uint32_t* ids_host, float* weights_host) {
    (void)logits_dev; (void)n_tokens; (void)ids_host; (void)weights_host;
    return false;
  }

  // Device-side softmax and top-k over `n_expert` logits, writing the selected
  // experts' arena offsets and their normalised weights. `table` holds one
  // offset per expert, `table_base` indexes this layer's first entry, and
  // w_off receives 3*k offsets: gate rows, up rows, then down rows. The ids are
  // left implicit in the offsets, so a caller that needs them reads the offsets
  // back. Weights match route_topk() to the last bit, which is why the kernel
  // reduces the same way the host does. One dispatch covers a window of
  // n_tokens: logits is [n_tokens][n_expert], w_off [n_tokens][3*k] and weights
  // [n_tokens][k].
  virtual void route_topk_device(const float* logits, const uint32_t* table, uint32_t table_base,
                                 uint32_t n_expert, uint32_t k, uint32_t gate_bytes,
                                 uint32_t down_delta, uint32_t* w_off, float* weights,
                                 uint32_t n_tokens) {
    throw std::runtime_error("route_topk_device is not implemented on this backend");
  }
  // Same contract as matvec_group(), except w_off is read from the device at run
  // time instead of being baked in at encode time, so a kernel that has just
  // chosen the experts can feed it. x_off stays on the host because its pattern
  // does not depend on the routing.
  virtual void matvec_group_woff(GGMLType type, const void* w, const uint32_t* dev_w_off,
                                 const void* x, const uint32_t* x_off, uint32_t count, void* y,
                                 uint64_t rows, uint64_t cols) {
    throw std::runtime_error("matvec_group_woff is not implemented on this backend");
  }
  // Group matvec where each unique member serves a list of token entries:
  // woff[count], eoff[count+1] prefix into xoff/yoff[entries] (offsets in
  // floats from x and y respectively). Returns false when unsupported.
  virtual bool matvec_group_multi(GGMLType type, const void* w, const void* woff,
                                  const void* eoff, const void* x, const void* xoff,
                                  const void* yoff, void* y, uint64_t x_bytes,
                                  uint64_t y_bytes, uint64_t rows, uint64_t cols,
                                  uint32_t count, uint32_t entries) {
    (void)type; (void)w; (void)woff; (void)eoff; (void)x; (void)xoff; (void)yoff;
    (void)y; (void)x_bytes; (void)y_bytes; (void)rows; (void)cols; (void)count;
    (void)entries;
    return false;
  }
  // Fused routed/shared gate and up matvec followed by silu(gate)*up, writing
  // h[member*rows + row]. w_off holds the gate offsets for members 0..count-1
  // followed by the up offsets. Returns false when the backend wants the
  // separate group matvec and silu_mul.
  virtual bool matvec_gate_up_silu(GGMLType type, const void* w, const uint32_t* dev_w_off,
                                   const void* x, uint32_t count, void* h, uint64_t rows,
                                   uint64_t cols) {
    (void) type; (void) w; (void) dev_w_off; (void) x; (void) count; (void) h; (void) rows;
    (void) cols;
    return false;
  }
  // Hyper-connection mixer chain shortcuts: when a backend can fold the
  // elementwise tail into the projection kernel it returns true. The generic
  // path below is the two-call sequence.
  virtual bool hc_down_post(GGMLType type, const void* w, const float* x, float* lo,
                            uint64_t rows, uint64_t cols, uint32_t n_lo, float scale) {
    (void) type; (void) w; (void) x; (void) lo; (void) rows; (void) cols; (void) n_lo; (void) scale;
    return false;
  }
  virtual bool hc_up_mix(GGMLType type, const void* w, const void* lo, const float* xn, float* out,
                         uint64_t rows, uint64_t cols, uint32_t hc, uint32_t n_embd, float scale) {
    (void) type; (void) w; (void) lo; (void) xn; (void) out; (void) rows; (void) cols; (void) hc;
    (void) n_embd; (void) scale;
    return false;
  }
  virtual bool hc_up_mix_batch(GGMLType type, const void* w, const float* act, const float* xn,
                               float* out, uint32_t hc, uint32_t n_embd, uint32_t n_lo,
                               uint32_t n_tokens, float scale) {
    (void) type; (void) w; (void) act; (void) xn; (void) out; (void) hc; (void) n_embd;
    (void) n_lo; (void) n_tokens; (void) scale;
    return false;
  }
  // Optional second execution stream for independent work inside one decode
  // step: aux_fork() queues subsequent backend work on the second stream,
  // which waits for what the main stream has queued so far; aux_return()
  // switches back and records the branch's completion event; aux_join() makes
  // the main stream wait for that event. Backends without a second stream
  // return false and callers keep the sequential order.
  virtual bool aux_fork() { return false; }
  virtual void aux_return() {}
  virtual void aux_join() {}
  // The matvec_batch*() calls that follow belong to one MoE window: the mixture
  // of a window of n_tokens, which llama.cpp builds as a single MUL_MAT_ID node
  // rather than one MUL_MAT per (expert, token). The window -- not the group --
  // is what decides which kernel ggml runs, so a backend that reproduces that
  // choice needs its size; the caller splits the window into one group per
  // expert, with as many columns as that expert has tokens. n_tokens == 0 ends
  // the window. Backends without a window path ignore it.
  virtual void set_moe_window(uint32_t n_tokens) { (void) n_tokens; }
  // Same contract as weighted_sum(), except the weights already live on the
  // device rather than being staged from the host. One dispatch covers a window
  // of n_tokens: d is [n_tokens][n_slots][n], dev_w [n_tokens][n_slots] and
  // out [n_tokens][n].
  virtual void weighted_sum_device(const float* d, const float* dev_w, uint32_t n_slots,
                                   uint64_t n, float* out, uint32_t n_tokens) {
    throw std::runtime_error("weighted_sum_device is not implemented on this backend");
  }
  // Batched mixture tail: folds routed slots and adds the gated shared output
  // in one dispatch. Returns false to fall back to the two-dispatch path.
  virtual bool moe_finalize_batch(const float* d, const float* dev_w, uint32_t n_slots, uint64_t n,
                                  const float* sout, const float* sdot, float* out,
                                  uint32_t n_tokens) {
    (void) d; (void) dev_w; (void) n_slots; (void) n; (void) sout; (void) sdot; (void) out;
    (void) n_tokens;
    return false;
  }
  // Batched hyper-connection combine + RMS norm over a token window.
  virtual bool hc_combine_norm_batch(float* res, const float* block, const float* inject,
                                     uint32_t hc, uint32_t n_embd, uint32_t n_tokens,
                                     const float* gamma, uint32_t gamma_groups, float eps,
                                     float* xn, uint32_t inj_stride) {
    (void) res; (void) block; (void) inject; (void) hc; (void) n_embd; (void) n_tokens;
    (void) gamma; (void) gamma_groups; (void) eps; (void) xn; (void) inj_stride;
    return false;
  }
  // Fused single-token mixture tail that also computes the shared-expert
  // 1 x n gate dot from dot_x and dot_w internally. Returns false to fall back
  // to computing the dot with a matvec followed by moe_finalize().
  virtual bool moe_finalize_dot(const float* d, const float* dev_w, uint32_t n_slots, uint64_t n,
                                const float* sout, float* out, const float* dot_x,
                                const float* dot_w, float* sdot_scratch) {
    (void) d; (void) dev_w; (void) n_slots; (void) n; (void) sout; (void) out; (void) dot_x;
    (void) dot_w; (void) sdot_scratch;
    return false;
  }
  // Single-token mixture tail: the routed expert fold followed by the shared
  // expert gate add. Returns false when the backend wants the two dispatches.
  virtual bool moe_finalize(const float* d, const float* dev_w, uint32_t n_slots, uint64_t n,
                            const float* sout, const float* sdot, float* out) {
    (void) d; (void) dev_w; (void) n_slots; (void) n; (void) sout; (void) sdot; (void) out;
    return false;
  }
  // One projection of a MoE window as the single MUL_MAT_ID node llama.cpp builds
  // for it, which is what ggml sends to mul_mat_vec_q_moe when the window is
  // 2..8 tokens wide and the weight type has no few-row decoder -- this model's
  // IQ1_M gate/up and IQ2_XS down. Running it per (token, expert) as an n == 1
  // matvec is a different reduction and lands somewhere else, so a window has to
  // take this or nothing.
  //
  // `w_off` holds one byte offset per member, member m = slot * n_tokens + token,
  // from `w` to that member's expert matrix; the backend recovers ggml's
  // [n_used][n_tokens] ids and the byte distance between consecutive experts
  // (nb02) from the offsets themselves, so every token keeps its own selection
  // and a window is never turned into a union. src1 is
  // [cols][src1_channels][n_tokens] -- gate/up pass 1, because llama.cpp
  // reshapes their input to [ne00][1][n_tokens] and every slot reads its token's
  // own row, and down passes n_used, because every slot reads its own slice --
  // and dst is member-major [n_used * n_tokens][rows]. All pointers are device
  // pointers. Returns false when this backend has no kernel for the shape, and
  // the caller keeps its per-member path.
  virtual bool moe_window_mul_mat_id(GGMLType type, const void* w, const int64_t* w_off,
                                     const void* x, uint32_t src1_channels, void* y,
                                     uint64_t rows, uint64_t cols, uint32_t n_used,
                                     uint32_t n_tokens) {
    (void)type;
    (void)w;
    (void)w_off;
    (void)x;
    (void)src1_channels;
    (void)y;
    (void)rows;
    (void)cols;
    (void)n_used;
    (void)n_tokens;
    return false;
  }
  // True when moe_window_mul_mat_id() can run a window at all, so a caller can
  // skip gathering for one before it does.
  virtual bool has_moe_window() const { return false; }
  // Same contract as moe_window_mul_mat_id(), plus src0's expert count. A window
  // wider than MMVQ_MAX_BATCH_SIZE (8) leaves mul_mat_vec_q_moe behind: ggml
  // sends the node to mul_mat_q when the weight type has an instantiation for
  // it and to the sorted per-expert fallback when it does not, and both read
  // ne02 -- the J_best search and the tile count depend on it. A backend with no
  // wide window keeps the narrow one.
  virtual bool moe_window_mul_mat_id_ex(GGMLType type, const void* w, const int64_t* w_off,
                                        const void* x, uint32_t src1_channels, void* y,
                                        uint64_t rows, uint64_t cols, uint32_t n_used,
                                        uint32_t n_tokens, uint32_t n_expert) {
    (void) n_expert;
    return moe_window_mul_mat_id(type, w, w_off, x, src1_channels, y, rows, cols, n_used, n_tokens);
  }
  // Same contract as moe_window_mul_mat_id_ex(), plus the routing id of every
  // member (member m = slot * n_tokens + token). Backends whose kernel groups
  // members by expert (the sorted fallback) need the ids; the default ignores
  // them and keeps the offset-only entry point.
  virtual bool moe_window_mul_mat_id_sel(GGMLType type, const void* w, const int64_t* w_off,
                                         const uint32_t* ids, const void* x,
                                         uint32_t src1_channels, void* y, uint64_t rows,
                                         uint64_t cols, uint32_t n_used, uint32_t n_tokens,
                                         uint32_t n_expert) {
    (void) ids;
    return moe_window_mul_mat_id_ex(type, w, w_off, x, src1_channels, y, rows, cols, n_used,
                                    n_tokens, n_expert);
  }
  // Same contract as matvec_device(), but one threadgroup covers rows_per_tg
  // rows, so a lane loads its slice of x once and spends it on all of them. A
  // backend with no such kernel falls back to matvec_device().
  virtual void matvec_rows(GGMLType type, const void* w, const void* x, void* y, uint64_t rows,
                           uint64_t cols, uint32_t rows_per_tg) {
    matvec_device(type, w, x, y, rows, cols);
  }
  // Same contract as matvec_rows(), but a lane takes a whole 32-element
  // sub-block instead of 8 of them, so the super-block header is decoded once
  // per 32 elements rather than once per 8. Only worth it for the K-quants,
  // whose header costs about as much as the elements it scales. A backend with
  // no such kernel falls back to matvec_rows().
  virtual void matvec_rows_wide(GGMLType type, const void* w, const void* x, void* y,
                                uint64_t rows, uint64_t cols, uint32_t rows_per_tg) {
    matvec_rows(type, w, x, y, rows, cols, rows_per_tg);
  }
  // y[g] = rms_norm(x[g]) * gamma[g] for each of `groups` runs of n values.
  // Groups are [0, groups) of n floats each. Group g normalises against
  // gamma + (g % gamma_groups) * n, so a window of tokens can share one set of
  // per-stream weights; a single caller's gamma_groups is just groups.
  virtual void rms_norm_grouped(const float* x, const float* gamma, float* y, uint32_t groups,
                                uint32_t n, float eps, uint32_t gamma_groups) = 0;
  virtual bool ple_gate(const float* scores, float* gates, uint32_t groups) {
    (void) scores; (void) gates; (void) groups;
    return false;
  }
  virtual bool has_ple_device() const { return false; }
  virtual void ple_gated_value(const float* key, const float* query, const float* value,
                               float* gated, uint32_t groups, uint32_t n) {
    (void) key; (void) query; (void) value; (void) gated; (void) groups; (void) n;
    throw std::runtime_error("device PLE gating is not implemented on this backend");
  }
  // Window form: key/query/gated are [n_tokens][groups][n] and value is
  // [n_tokens][n]. GGML's sum_rows picks its reduction block from the total row
  // count, so a window does not reduce like n_tokens separate single tokens.
  virtual void ple_gated_value_batch(const float* key, const float* query, const float* value,
                                     float* gated, uint32_t groups, uint32_t n,
                                     uint32_t n_tokens) {
    for (uint32_t t = 0; t < n_tokens; ++t) {
      ple_gated_value(key + static_cast<size_t>(t) * groups * n,
                      query + static_cast<size_t>(t) * groups * n,
                      value + static_cast<size_t>(t) * n,
                      gated + static_cast<size_t>(t) * groups * n, groups, n);
    }
  }
  virtual void ple_conv_add(float* hidden, const float* gated, const float* normalized,
                            const float* weights, float* history, uint32_t channels,
                            uint32_t dilation, uint32_t n_tokens) {
    (void) hidden; (void) gated; (void) normalized; (void) weights; (void) history;
    (void) channels; (void) dilation; (void) n_tokens;
    throw std::runtime_error("device PLE convolution is not implemented on this backend");
  }
  // Gathers n_heads IQ4_NL rows (one per head, head_dim values each) from a
  // table split across up to six device chunks into a contiguous float vector.
  virtual bool ple_gather_iq4nl(const void* const* tables, uint32_t n_tables,
                                uint64_t chunk_bytes, const uint32_t* rows,
                                uint32_t n_heads, uint32_t head_dim, float* emb) {
    (void)tables; (void)n_tables; (void)chunk_bytes; (void)rows; (void)n_heads;
    (void)head_dim; (void)emb;
    return false;
  }
  // lo is [n_tokens][n_lo + n_tail] and out is [n_tokens][n_lo]: token t's
  // activation is out[t * n_lo + j] = silu(lo[t * (n_lo + n_tail) + j] * scale)
  // for j < n_lo, and its injection vector lo[t * (n_lo + n_tail) + n_lo + j] is
  // scaled in place for j < n_tail. `out` may alias `lo` when n_tokens is 1;
  // a batched caller passes a separate plane so the next projection reads the
  // activation as a contiguous [n_tokens][n_lo].
  virtual void hc_lo_post(float* lo, float* out, uint32_t n_lo, uint32_t n_tail, float scale,
                          uint32_t n_tokens) = 0;
  // out[t * n_embd + i] = scale * sum over c of xn[t * hc * n_embd + c * n_embd + i]
  //                       * sigmoid(gate[t * hc * n_embd + c * n_embd + i]).
  virtual void hc_mix(const float* xn, const float* gate, float* out, uint32_t hc,
                      uint32_t n_embd, float scale, uint32_t n_tokens, bool fused = true) = 0;
  // res[(t * hc + c) * n_embd + i] += block[t * n_embd + i] * 2 * sigmoid(inject[t * inj_stride + c])
  // for every stream c. Keeping the residual on the device lets a block, this
  // combine and the next mixer share one wait instead of three. inj_stride is hc
  // for a single token; a window's inject weights sit n_lo + hc apart because
  // they share the low-rank projection output.
  virtual void hc_combine(float* res, const float* block, const float* inject, uint32_t hc,
                          uint32_t n_embd, uint32_t n_tokens, uint32_t inj_stride) = 0;

  // hc_combine + rms_norm_grouped on the updated residual, writing normalized
  // streams for the next mixer. Returns false when the backend has no fused path.
  virtual bool hc_combine_norm(float* res, const float* block, const float* inject, uint32_t hc,
                               uint32_t n_embd, const float* gamma, uint32_t gamma_groups,
                               float eps, float* xn, uint32_t inj_stride) {
    (void)res; (void)block; (void)inject; (void)hc; (void)n_embd; (void)gamma;
    (void)gamma_groups; (void)eps; (void)xn; (void)inj_stride;
    return false;
  }
  // Depthwise causal convolution over the cached window, advancing it in place:
  // out[c] = silu(sum over j < ksize-1 of kernel[c][j] * window[c][j]
  //               + kernel[c][ksize-1] * x[c]), then window shifts down one
  // column and x[c] becomes the newest.
  virtual void deltanet_conv(const float* x, const float* kernel, float* window, float* out,
                             uint32_t channels, uint32_t ksize) = 0;
  // Fused DeltaNet qkvz projection and depthwise convolution: rows below
  // channels go through the conv epilogue into conv_out (and advance window),
  // rows above are written to qkvz. Returns false to use the two dispatches.
  virtual bool deltanet_qkvz_conv(GGMLType type, const void* w, const void* x, float* qkvz,
                                  float* conv_out, const float* kernel, float* window,
                                  uint64_t rows, uint64_t cols, uint32_t channels,
                                  uint32_t ksize) {
    (void) type; (void) w; (void) x; (void) qkvz; (void) conv_out; (void) kernel; (void) window;
    (void) rows; (void) cols; (void) channels; (void) ksize;
    return false;
  }
  // One token of the gated delta rule. q/k/v come out of the convolution, z is
  // the qkvz tail, and ssm is advanced in place.
  virtual void deltanet_step(const float* conv_out, const float* z, const float* ba,
                             const float* dt_bias, const float* a, const float* norm,
                             float* ssm, float* out, uint32_t n_k_heads, uint32_t n_v_heads,
                             uint32_t d_state, float eps) = 0;
  // Zeroes a device range.
  virtual void fill_zero(void* p, size_t bytes) = 0;

  // Grouped-query attention over a gathered set of cached cells, with the
  // softmax and the weighted sum done on the device, so a whole layer costs one
  // flush instead of n_head * n_sel host loops. `q` is n_head * head_dim and
  // `out` receives the same shape; `cells[i]` indexes a cache of n_head_kv rows
  // of head_dim, and head h reads row cells[i] * n_head_kv + h / group. A
  // non-null `gate` multiplies the result by sigmoid(gate[i]), which is the
  // output gate this model carries in the second half of its q projection. The
  // caches must already be device addressable, which is what register_host()
  // is for. A backend without the kernels reports false and the caller keeps
  // its host loop.
  virtual bool has_gqa_attention() const { return false; }
  // `kv_q8`/`kv_q4` say the caches hold Q8_0/Q4_0 blocks rather than floats. The
  // default path cannot read those, so a backend that does not implement the
  // quantised kernels leaves them false and the caller keeps its host loop.
  virtual void gqa_attention(const float* q, const void* k_cache, const void* v_cache,
                             const uint32_t* cells, uint32_t n_sel, uint32_t n_head,
                             uint32_t n_head_kv, uint32_t head_dim, float scale,
                             const float* gate, float* out, bool kv_q8 = false,
                             bool kv_q4 = false, bool kv_f16 = false) {
    (void)kv_q8;
    (void)kv_q4;
    (void)kv_f16;
    (void)q;
    (void)k_cache;
    (void)v_cache;
    (void)cells;
    (void)n_sel;
    (void)n_head;
    (void)n_head_kv;
    (void)head_dim;
    (void)scale;
    (void)gate;
    (void)out;
  }

  // The same attention over a whole window of queries, which is what the
  // reference's prompt ubatch runs: q/out are [n_queries][n_head][head_dim],
  // `cells` holds the per-query selections back to back (n_cells of them, host
  // or device) and `cell_off` their n_queries+1 host-side offsets.
  // `n_kv_cells` is the cell count of the cache and
  // `n_sel_query` the per-query selection bound the reference passes as
  // ggml_flash_attn_ext's n_kv_max. A backend that cannot do the batched shape
  // reports false and the caller keeps the per-query loop.
  virtual bool has_gqa_attention_batch() const { return false; }
  virtual void gqa_attention_batch(const float* q, const void* k_cache, const void* v_cache,
                                   const uint32_t* cells, const uint32_t* cell_off,
                                   uint32_t n_cells, uint32_t n_queries, uint32_t n_kv_cells,
                                   uint32_t n_sel_query, uint32_t n_head, uint32_t n_head_kv,
                                   uint32_t head_dim, float scale, const float* gate, float* out,
                                   bool kv_q8 = false, bool kv_q4 = false, bool kv_f16 = false) {
    (void)q;
    (void)k_cache;
    (void)v_cache;
    (void)cells;
    (void)cell_off;
    (void)n_cells;
    (void)n_queries;
    (void)n_kv_cells;
    (void)n_sel_query;
    (void)n_head;
    (void)n_head_kv;
    (void)head_dim;
    (void)scale;
    (void)gate;
    (void)out;
    (void)kv_q8;
    (void)kv_q4;
    (void)kv_f16;
  }

  // The reference's flash-attention path with llama.cpp a274a39's real tensor
  // shapes: llama_kv_cache::get_n_kv pads the used cell count up to a multiple
  // of 256, so the kernel reads n_kv dense columns and the QSA selection becomes
  // an F16 [n_kv][n_queries] mask that keeps 0.0 on a live cell and -INF
  // everywhere else.  q/out are [n_queries][n_head][head_dim], `cells` holds
  // the per-query selections back to back and `cell_off` their n_queries+1
  // offsets (host side).  `n_kv` is the padded mask width, `n_cells_read` the
  // number of cache rows that hold real data (everything past it is zero-filled
  // and masked out).  A backend without the kernels reports false and the
  // caller keeps its current path.
  virtual bool has_gqa_attention_dense() const { return false; }
  // F16 views are time-major with zero-filled padding; the public F32 cache is retained.
  virtual bool has_gqa_attention_dense_f16() const { return false; }
  virtual void gqa_attention_dense(const float* q, const void* k_cache, const void* v_cache,
                                   const uint32_t* cells, const uint32_t* cell_off,
                                   uint32_t n_queries, uint32_t n_kv, uint32_t n_cells_read,
                                   uint32_t n_head, uint32_t n_head_kv, uint32_t head_dim,
                                   float scale, const float* gate, float* out, bool kv_f16,
                                   uint32_t n_kv_max = 0) {
    (void)kv_f16;
    (void)n_kv_max;
    (void)q;
    (void)k_cache;
    (void)v_cache;
    (void)cells;
    (void)cell_off;
    (void)n_queries;
    (void)n_kv;
    (void)n_cells_read;
    (void)n_head;
    (void)n_head_kv;
    (void)head_dim;
    (void)scale;
    (void)gate;
    (void)out;
  }

  // llama.cpp a274a39's non-flash-attention QSA path: build_attn_mha's else
  // branch, which -fa off takes.  kq = mul_mat(K, Q) over the padded n_kv rows,
  // soft_max with the selection mask, then mul_mat(V, P) -- all three with F32
  // caches and one query, which is the -ub 1 shape.  `cells` holds the live
  // cells in ascending order and `n_kv` is llama_kv_cache::get_n_kv, the padded
  // mask width (max(256, GGML_PAD(n_cells, 256))), which is what fixes the
  // reduction topology.  A non-null `gate` multiplies the result by
  // sigmoid(gate[i]) exactly like gqa_attention does.  A backend without the
  // kernels reports false and the caller keeps its flash-attention path.
  virtual bool has_attn_nofa() const { return false; }
  virtual void attn_nofa(const float* q, const void* k_cache, const void* v_cache,
                         const uint32_t* cells, uint32_t n_live, uint32_t n_kv,
                         uint32_t n_head, uint32_t n_head_kv, uint32_t head_dim, float scale,
                         const float* gate, float* out) {
    (void)q;
    (void)k_cache;
    (void)v_cache;
    (void)cells;
    (void)n_live;
    (void)n_kv;
    (void)n_head;
    (void)n_head_kv;
    (void)head_dim;
    (void)scale;
    (void)gate;
    (void)out;
  }

  // Index of the maximum value over n device-resident floats (first on ties).
  virtual uint32_t argmax_device(const float* x, uint32_t n) {
    (void)x; (void)n;
    throw std::runtime_error("argmax_device is not implemented on this backend");
  }
  virtual bool matvec_q6k_i16(const void* w, const void* x, void* y, uint64_t rows,
                              uint64_t cols) {
    (void)w; (void)x; (void)y; (void)rows; (void)cols;
    return false;
  }
  virtual bool matvec_q6k_i16_norm(const void* w, const void* x, const void* gamma,
                                   float eps, void* y, uint64_t rows, uint64_t cols) {
    (void)w; (void)x; (void)gamma; (void)eps; (void)y; (void)rows; (void)cols;
    return false;
  }
  virtual bool head_argmax_next(const void* head_w, const void* x, const void* gamma,
                                float eps, uint64_t rows, uint64_t cols,
                                const void* emb_w, float* x_next, int* tok_out,
                                uint32_t emb_k) {
    (void)head_w; (void)x; (void)gamma; (void)eps; (void)rows; (void)cols;
    (void)emb_w; (void)x_next; (void)tok_out; (void)emb_k;
    return false;
  }
  virtual bool has_head_pack16() const { return false; }
  virtual bool embed_row_q6k16(const void* w, uint32_t row, float* out, uint32_t k) {
    (void)w; (void)row; (void)out; (void)k;
    return false;
  }
  virtual bool embed_row_q6k16_dev(const void* w, const int* row_dev, float* out,
                                   uint32_t k) {
    (void)w; (void)row_dev; (void)out; (void)k;
    return false;
  }
  virtual bool bw_probe(const void* w, uint64_t bytes, void* out) {
    (void)w; (void)bytes; (void)out;
    return false;
  }
  virtual bool nvfp4_decode_layer(
      const void* wq, const void* wk, const void* wv, const void* wo,
      const void* wg, const void* wu, const void* wd,
      const float* attn_gamma, const float* ffn_gamma,
      const float* next_attn_gamma, float* x, float* kc, float* vc,
      uint32_t n_embd, uint32_t n_ff, uint32_t q_dim, uint32_t kv_dim,
      uint32_t n_head, uint32_t n_head_kv, uint32_t head_dim,
      uint32_t pos, float eps, bool first, bool last) {
    (void)wq; (void)wk; (void)wv; (void)wo; (void)wg; (void)wu; (void)wd;
    (void)attn_gamma; (void)ffn_gamma; (void)next_attn_gamma;
    (void)x; (void)kc; (void)vc;
    (void)n_embd; (void)n_ff; (void)q_dim; (void)kv_dim;
    (void)n_head; (void)n_head_kv; (void)head_dim;
    (void)pos; (void)eps; (void)first; (void)last;
    return false;
  }
  virtual bool argmax_to_device(const float* x, uint32_t n, int* out) {
    (void)x; (void)n; (void)out;
    return false;
  }

  // Page-locks a host range so kernels can address it directly. Weights that are
  // read once per token then go straight from the host buffer into the kernel
  // instead of being staged on the device first; is_device_addressable() tells a
  // caller whether a given pointer is already usable as a device pointer.
  virtual void register_host(void* p, size_t bytes) = 0;
  // The largest range register_host() can wrap in one device allocation, or 0
  // when there is no limit. A caller that wants a long mapping addressable has
  // to split it into windows of this size.
  virtual uint64_t max_host_window() const { return 0; }
  virtual void unregister_host(void* p) = 0;
  virtual bool is_device_addressable(const void* p) const = 0;

  // Quantises one row of `width` floats into the Q8_0 blocks a KvRows row holds,
  // so a device attention layer can fill a quantised cache without a host round
  // trip. The bytes must match KvRows::store(), or the host path and the device
  // path would read different values out of the same cache.
  virtual void kv_quant_row(const float* src, void* dst, uint32_t width) {
    (void)src;
    (void)dst;
    (void)width;
    throw std::runtime_error("this backend cannot quantise a KV row on the device");
  }
  virtual bool has_kv_quant_row() const { return false; }
  // The Q4_0 counterpart: 18-byte blocks, same byte-compatibility contract with
  // KvRows::store()'s Q4_0 path.
  virtual void kv_quant_row_q4(const float* src, void* dst, uint32_t width) {
    (void)src;
    (void)dst;
    (void)width;
    throw std::runtime_error("this backend cannot quantise a Q4 KV row on the device");
  }
  virtual bool has_kv_quant_row_q4() const { return false; }
  // The F16 counterpart: plain half rows, same byte-compatibility contract.
  virtual void kv_quant_row_f16(const float* src, void* dst, uint32_t width) {
    (void)src;
    (void)dst;
    (void)width;
    throw std::runtime_error("this backend cannot quantise an F16 KV row on the device");
  }
  virtual bool has_kv_quant_row_f16() const { return false; }

  // The lightning indexer's scores, one per pooled block: the sum over heads of
  // relu(q . k_pooled) scaled by `scale`. A layer whose context is long enough
  // that the selection is no longer the identity needs these on the device, or
  // it has to read the whole cache back and score it on the host.
  virtual bool has_idx_scores() const { return false; }
  virtual bool has_idx_scores(uint32_t dim, uint32_t heads, uint32_t queries) const {
    (void)dim;
    (void)heads;
    (void)queries;
    return has_idx_scores();
  }
  virtual void idx_scores_device(const float* q, const void* pooled, uint32_t n_pool,
                                uint32_t idx_dim, uint32_t idx_h, float scale, float* out) {
    (void)q;
    (void)pooled;
    (void)n_pool;
    (void)idx_dim;
    (void)idx_h;
    (void)scale;
    (void)out;
    throw std::runtime_error("this backend cannot score the indexer on the device");
  }

  // Exact indexer selection, queued with all pointers on the device. Requires
  // kpool > 0, n_pool == n_cells / kpool and n_top <= n_pool. Scores must not
  // contain NaNs (the host partial_sort comparator is not a strict weak order
  // for NaNs). Sort blocks by descending score, then ascending block id; expand
  // each selected block in ascending cell order, append the incomplete tail
  // newest-first, then the newest min(recent_blocks, n_pool) completed blocks
  // newest-first, skipping selected blocks. Write exactly
  // n_top*kpool + n_cells%kpool + min(recent_blocks,n_pool)*kpool uint32_t values,
  // padding only the unused suffix with UINT32_MAX. Capacity must fit uint32_t.
  // No device-to-host count or score read-back is needed. Metal GQA accepts this
  // device-addressable cells array and its full capacity as n_sel; its existing
  // host-cells path remains supported. Other backends need not support padding.
  virtual bool has_idx_select() const { return false; }
  virtual void idx_select_device(const float* scores, uint32_t n_pool, uint32_t n_top,
                                 uint32_t kpool, uint32_t n_cells, uint32_t recent_blocks,
                                 uint32_t* cells) {
    throw std::runtime_error("idx_select_device is not implemented on this backend");
  }

  // The device-side preparation an attention layer needs before its GQA can run:
  // a per-head RMSNorm whose source rows may carry an interleaved output gate,
  // a NeoX rope over the first n_rot elements of each head, and the indexer's
  // block pooling. A backend without them keeps the layer's host read-back.
  virtual bool has_attn_prep() const { return false; }
  virtual void attn_head_norm(const float* src, const float* w, float* dst, float* gate,
                              uint32_t n_head, uint32_t head_dim, uint32_t pair_stride,
                              bool want_gate, float eps) {
    (void)src; (void)w; (void)dst; (void)gate; (void)n_head; (void)head_dim;
    (void)pair_stride; (void)want_gate; (void)eps;
  }
  virtual void attn_rope(float* x, uint32_t n_head, uint32_t head_dim, uint32_t n_rot,
                         float freq_base, float pos) {
    (void)x; (void)n_head; (void)head_dim; (void)n_rot; (void)freq_base; (void)pos;
  }
  // Fused per-head norm + rope. Returns false when the backend wants the two
  // calls above instead.
  virtual bool attn_norm_rope(const float* src, const float* w, float* dst, float* gate,
                              uint32_t n_head, uint32_t head_dim, uint32_t pair_stride,
                              bool want_gate, float eps, uint32_t n_rot, float freq_base, float pos,
                              uint32_t n_tokens) {
    (void)src; (void)w; (void)dst; (void)gate; (void)n_head; (void)head_dim;
    (void)pair_stride; (void)want_gate; (void)eps; (void)n_rot; (void)freq_base; (void)pos;
    (void)n_tokens;
    return false;
  }
  // The mean of one block's kpool raw indexer keys, RMSNormed and rotated to
  // the block's first position. `raw` points at the block's own kpool rows;
  // `block` only indexes the pooled output row.
  virtual void idx_pool(const float* raw, const float* w, float* pooled, uint32_t idx_dim,
                        uint32_t kpool, uint32_t n_rot, uint32_t block, float eps,
                        float freq_base, float pos) {
    (void)raw; (void)w; (void)pooled; (void)idx_dim; (void)kpool; (void)n_rot; (void)block;
    (void)eps; (void)freq_base; (void)pos;
  }

  // How many times the backend had to wait for the device, and how long those
  // waits took. A backend that runs each op to completion reports one wait per
  // op; one that queues ops reports only the waits a caller actually forced.
  virtual void sync_stats(uint64_t* count, double* seconds) const {
    *count = 0;
    *seconds = 0.0;
  }

  // How the wait time above splits between handing the buffer to the device
  // and blocking on it, which decides whether deferring the wait can hide it.
  virtual void sync_split(double* commit, double* wait) const {
    *commit = 0.0;
    *wait = 0.0;
  }

  // The device-side execution time the backend has accumulated. Comparing it
  // with the waits above separates real compute from round-trip overhead.
  virtual double gpu_seconds() const { return 0.0; }
  // gpu_seconds() is folded in by a completion handler that runs after
  // synchronize() has already returned, so a caller timing a window must wait
  // for those handlers or it can read a stale (even zero) delta.
  virtual void sync_accounting() {}

  // Device time per kernel, one line each, for a backend that was asked to give
  // every dispatch its own command buffer. Empty otherwise.
  virtual std::string kernel_profile(double per_call) const { return std::string(); }
  virtual bool embed_row_q6k(const void* w, uint32_t row, float* out, uint32_t k) {
    (void)w; (void)row; (void)out; (void)k;
    return false;
  }
  virtual bool embed_row_q6k_dev(const void* w, const int* row_dev, float* out, uint32_t k) {
    (void)w; (void)row_dev; (void)out; (void)k;
    return false;
  }
  virtual bool embed_row_nvfp4(const void* w, uint32_t row, float* out, uint32_t k) {
    (void)w; (void)row; (void)out; (void)k;
    return false;
  }
  virtual bool embed_row_nvfp4_dev(const void* w, const int* row_dev, float* out,
                                   uint32_t k) {
    (void)w; (void)row_dev; (void)out; (void)k;
    return false;
  }
  virtual bool supports_embed_type(GGMLType t) const { (void)t; return false; }
  virtual bool supports_device_embed() const { return false; }
  // Requests fp16 storage for the KV cache layouts that the engine allocates.
  // Returns true when the backend has matching qkv/attention kernels.
  virtual bool set_kv_fp16(bool enable) { (void)enable; return false; }
  virtual void set_rope_lut(const void* tab, uint32_t n_ctx, uint32_t hd) {
    (void)tab; (void)n_ctx; (void)hd;
  }
  virtual bool kv_fp16_enabled() const { return false; }
  virtual bool llama_fused_supported() const { return false; }
  virtual bool llama_fused_qkv_attn(
      const void* wq, void* q, uint64_t nq,
      const void* wk, void* kc, uint64_t nk,
      const void* wv, void* vc, uint64_t nv, bool v_q6,
      const float* x, const float* gamma, float* attn,
      uint32_t pos, uint32_t heads, uint32_t kv_heads, uint32_t hd,
      uint64_t cols, float eps, float base, const float* ff) {
    (void)wq; (void)q; (void)nq; (void)wk; (void)kc; (void)nk;
    (void)wv; (void)vc; (void)nv; (void)v_q6; (void)x; (void)gamma;
    (void)attn; (void)pos; (void)heads; (void)kv_heads; (void)hd;
    (void)cols; (void)eps; (void)base; (void)ff;
    return false;
  }
  virtual bool llama_fused_back(
      const void* wo, uint64_t no, const float* attn, float* x,
      const float* ffn_gamma,
      const void* wg, const void* wu, uint64_t nff, float* h,
      const void* wd, uint64_t nd, bool down_q6,
      uint64_t k, uint64_t kdown, float eps) {
    (void)wo; (void)no; (void)attn; (void)x; (void)ffn_gamma;
    (void)wg; (void)wu; (void)nff; (void)h; (void)wd; (void)nd;
    (void)down_q6; (void)k; (void)kdown; (void)eps;
    return false;
  }
  virtual bool llama_qkv_norm_rope_v(
      const void* wq, void* q, const void* wk, void* kc,
      const void* wv, void* vc, bool v_q6,
      const float* x, const float* gamma,
      float eps, uint32_t pos, float base, const float* ff) {
    (void)wq; (void)q; (void)wk; (void)kc; (void)wv; (void)vc; (void)v_q6;
    (void)x; (void)gamma; (void)eps; (void)pos; (void)base; (void)ff;
    return false;
  }
  virtual bool llama_fused_o_gate(
      const void* wo, const float* attn, float* x,
      const float* ffn_gamma, const void* wg, const void* wu,
      float* h, float eps) {
    (void)wo; (void)attn; (void)x; (void)ffn_gamma;
    (void)wg; (void)wu; (void)h; (void)eps;
    return false;
  }
  virtual bool qkv_rope_from_xn(
      const void* w0, void* y0, uint64_t n0,
      const void* w1, void* y1, uint64_t n1,
      const void* w2, void* y2, uint64_t n2,
      const float* xn, uint64_t k, uint32_t pos, float base,
      const float* ff, uint32_t hd) {
    (void)w0; (void)y0; (void)n0; (void)w1; (void)y1; (void)n1;
    (void)w2; (void)y2; (void)n2; (void)xn; (void)k; (void)pos;
    (void)base; (void)ff; (void)hd;
    return false;
  }
  virtual bool gate_silu_from_xn(const void* wg, const void* wu, float* h,
                                 uint64_t n, const float* xn, uint64_t k) {
    (void)wg; (void)wu; (void)h; (void)n; (void)xn; (void)k;
    return false;
  }
};

std::unique_ptr<Backend> make_cpu_backend();
std::unique_ptr<Backend> make_musa_backend();

// KUDA backend (EwokOS libkuda -> GA10B on orin.nano).  `cubin` is the path
// to kllm_ops.cubin compiled for sm_87.  Null when KUDA is unavailable or the
// module fails to load.
std::unique_ptr<Backend> make_kuda_backend(const char* cubin = nullptr);
bool kuda_available();

}  // namespace kllm
