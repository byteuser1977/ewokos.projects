// KUDA backend for kllm: binds the device kernels compiled into kllm_ops.cubin
// to the portable Backend interface through libkuda (Orin Nano / GA10B).
#include <kuda.h>
#if defined(__ewokos__)
#include <ewoksys/sys.h>
#include <ewoksys/syscall.h>
#include <ewoksys/dma.h>
#if defined(__aarch64__) && !defined(KLLM_NO_SHARED_POOL)
extern "C" {
#include <ga10b/ga10b_dev.h>
}
#define KLLM_SHARED_POOL 1
#else
#define KLLM_SHARED_POOL 0
#endif
#else
#define KLLM_SHARED_POOL 0
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "kllm/backend.hpp"
#include "kllm/iquant_tables.hpp"
#include "kllm/quant.hpp"


namespace kllm {

namespace {

const char* kerr(CUresult r) {
  const char* s = "unknown";
  kuGetErrorString(r, &s);
  return s ? s : "unknown";
}

void check(CUresult r, const char* what) {
  if (r != KUDA_SUCCESS) {
    throw std::runtime_error(std::string(what) + ": " + kerr(r));
  }
}

// Device pointers are GPU VAs from the GA10B daemon (below 16 GiB), which can
// numerically overlap EwokOS user virtual addresses. Tag every pointer handed
// out by KudaBuffer::data() with bit 62 so host and device pointers stay
// distinguishable; dp() strips it before any CUDA call.  Bit 63 is reserved
// for the GB10 /dev/gpu encoded-buffer tag and must be preserved.
constexpr uintptr_t kDeviceTag = uintptr_t(1) << 62;
void* tag_dev(CUdeviceptr p) {
  return reinterpret_cast<void*>(static_cast<uintptr_t>(p) | kDeviceTag);
}
bool is_tagged(const void* p) {
  return (reinterpret_cast<uintptr_t>(p) & kDeviceTag) != 0;
}
CUdeviceptr dp(const void* p) {
  return static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(p) & ~kDeviceTag);
}
void* hp(CUdeviceptr p) { return reinterpret_cast<void*>(static_cast<uintptr_t>(p)); }

struct KllmWeightedHost { float w[16]; int slot[16]; };

struct KllmGroupOffs { uint32_t w_off[32]; uint32_t x_off[32]; };

struct SharedPiece {
  uint64_t va = 0;
  uint64_t phy = 0;
  uint32_t bytes = 0;
};
struct SharedRange {
  uint8_t* base = nullptr;
  size_t bytes = 0;
  std::vector<SharedPiece> pieces;
};

struct AllocRegistry {
  mutable std::mutex mu;
  std::vector<std::pair<uintptr_t, size_t>> ranges;
  void add(const void* p, size_t n) {
    if (!p || n == 0) return;
    std::lock_guard<std::mutex> lock(mu);
    ranges.emplace_back(reinterpret_cast<uintptr_t>(p), n);
  }
  void del(const void* p) {
    if (!p) return;
    std::lock_guard<std::mutex> lock(mu);
    for (size_t i = 0; i < ranges.size(); ++i) {
      if (ranges[i].first == reinterpret_cast<uintptr_t>(p)) {
        ranges[i] = ranges.back();
        ranges.pop_back();
        return;
      }
    }
  }
  bool contains(const void* p) const {
    if (!p) return false;
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    std::lock_guard<std::mutex> lock(mu);
    for (const auto& r : ranges) {
      if (a >= r.first && a < r.first + r.second) return true;
    }
    return false;
  }
};

class KudaBuffer : public Buffer {
 public:
  KudaBuffer(size_t bytes, std::shared_ptr<std::atomic<uint64_t>> live,
             std::shared_ptr<AllocRegistry> regs)
      : size_(bytes), live_(std::move(live)), regs_(std::move(regs)) {
    if (bytes != 0) {
      check(kuMemAlloc(&ptr_, bytes), "kuMemAlloc");
      regs_->add(hp(ptr_), bytes);
    }
    live_->fetch_add(size_);
  }
  ~KudaBuffer() override {
    if (ptr_) {
      regs_->del(hp(ptr_));
      kuMemFree(ptr_);
    }
    live_->fetch_sub(size_);
  }
  void* data() override { return tag_dev(ptr_); }
  const void* data() const override { return tag_dev(ptr_); }
  size_t size() const override { return size_; }

 private:
  CUdeviceptr ptr_ = 0;
  size_t size_ = 0;
  std::shared_ptr<std::atomic<uint64_t>> live_;
  std::shared_ptr<AllocRegistry> regs_;
};

class KudaBackend : public Backend {
 public:
  explicit KudaBackend(const char* cubin) {
#if defined(__x86_64__)
    setenv("GART_FRAG", "5", 0);
#endif
    check(kuInit(0), "kuInit");
    check(kuDeviceGet(&dev_, 0), "kuDeviceGet");
    check(kuCtxCreate(&ctx_, 0, dev_), "kuCtxCreate");
    const char* path = cubin ? cubin : "/models/kllm_ops.cubin";
    check(kuModuleLoad(&mod_, path), "kuModuleLoad");
    int major = 0, minor = 0;
    kuDeviceComputeCapability(&major, &minor, dev_);
    cc_ = major * 10 + minor;
    kuDeviceGetAttribute(&sms_, KU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev_);
    amd_ = (cc_ == 115);
#if defined(KLLM_SHARED_OPS) && KLLM_SHARED_OPS
    /* Apple9 m4 loads the shared ops_all scalar image (ops.m4), the same
     * binding path as Strix Halo.  amd_ here selects that shared-ops path:
     * the AMD-specific fused kernels are all LOOKUP_OPT and decline gracefully
     * when absent, and the m4 kuda runtime normalizes every launch's grid/block
     * to the compiled workgroup shape, so the wave64-tuned launches are safe. */
    amd_ = true;
#endif
    norm_fusion_ = amd_;
    pack16_ = std::getenv("KLLM_PACK16") != nullptr;
    if (const char* fb = std::getenv("KLLM_FUSED_BLOCK")) {
      int v = std::atoi(fb);
      if (v >= 32 && v <= 1024 && (v & 31) == 0) fused_block_ = v;
    }


#define LOOKUP(name, field)                                                              \
  do {                                                                                   \
    const CUresult r_ = kuModuleGetFunction(&field##_, mod_, name);                      \
    if (r_ != KUDA_SUCCESS) {                                                            \
      kuModuleUnload(mod_);                                                             \
      kuCtxDestroy(ctx_);                                                                \
      throw std::runtime_error(std::string("missing kernel ") + name + ": " + kerr(r_)); \
    }                                                                                    \
  } while (0)
#define LOOKUP_OPT(name, field)                                                          \
  do {                                                                                   \
    if (kuModuleGetFunction(&field##_, mod_, name) != KUDA_SUCCESS)                      \
      field##_ = nullptr;                                                                \
  } while (0)
    if (!amd_) {
      LOOKUP("kllm_gemv_q4k", gemv_q4k);
      LOOKUP("kllm_gemv_q6k", gemv_q6k);
      LOOKUP("q4k_gemvr", q4k_gemvr);
      LOOKUP("q6k_gemvr", q6k_gemvr);
      LOOKUP("q4k_gemv3r", q4k_gemv3r);
      LOOKUP("q6k_gemv3r", q6k_gemv3r);
      LOOKUP("q4q6k_gemv3r", q4q6k_gemv3r);
      LOOKUP_OPT("q4k_gemv3r_rope_an", qkv_an);
      LOOKUP_OPT("q4k_gemv3r_rope_an_2560", qkv_an_2560);
      LOOKUP_OPT("q4q6k_gemv3r_rope_an", qkv46_an);
      LOOKUP_OPT("q4q6k_gemv3r_rope_an_2560", qkv46_an_2560);
      LOOKUP_OPT("q4k_ffn_an", ffn_an);
      LOOKUP_OPT("q4k_ffn_an_2560", ffn_an_2560);
      LOOKUP_OPT("gemma_ffn_an_2560", gemma_ffn_an);
      LOOKUP_OPT("gemma_ple_gate_2560", gemma_ple_gate);
      LOOKUP_OPT("rms_rope_qk", rms_rope_qk);
      LOOKUP_OPT("rms_rope_qkv", rms_rope_qkv);
      LOOKUP_OPT("gemv_f32_gelu", gemv_f32_gelu);
      LOOKUP_OPT("attention_decode_gqa", gqa_opt);
      LOOKUP_OPT("attention_decode_gqa2", gqa2_opt);
      LOOKUP_OPT("attention_decode_gqa3", gqa3_opt);
      LOOKUP_OPT("attention_decode_gqa3_hd64", gqa3_hd64_opt);
      LOOKUP_OPT("kllm_q5k_row_fast", q5k_row_fast);
      LOOKUP_OPT("argmax_f32", argmax_f32);
      LOOKUP_OPT("argmax_f32_v2", argmax_v2);
      LOOKUP("rope_qk", rope_qk);
      LOOKUP("q6k_rowr", q6k_rowr);
      LOOKUP("add_rmsnorm", add_rms_norm);
      LOOKUP("add_rmsnorm_rows", add_rmsnorm_rows);
      LOOKUP("kllm_add_inplace", add);
      LOOKUP("kllm_silu_mul", silu);
      LOOKUP("kllm_rmsnorm", rmsnorm);
      LOOKUP("kllm_rope", rope);
      LOOKUP("kllm_rope_neox", rope_neox);
      LOOKUP("kllm_scale_inplace", scale);
      LOOKUP("kllm_gqa_decode", gqa);
      LOOKUP("kllm_argmax", argmax);
      LOOKUP("gelu_mul", gelu);
      LOOKUP("rms_add", rms_add);
      LOOKUP("rms_add_scale_norm", rms_add_scale_norm);
      LOOKUP("gemv", gemv_f32);
      LOOKUP("kllm_gemv_bf16", gemv_bf16);
      LOOKUP_OPT("nvfp4_gemv", nvfp4_gemv);
      LOOKUP_OPT("nvfp4_gemv3", nvfp4_gemv3);
      LOOKUP_OPT("nvfp4_gemv_shx", nvfp4_gemv_shx);
      LOOKUP_OPT("nvfp4_gemv3_shx", nvfp4_gemv3_shx);
      LOOKUP_OPT("nvfp4_gate_silu_shx", nvfp4_gate_silu);
      LOOKUP_OPT("nvfp4_embed_row", nvfp4_embed_row);
      LOOKUP_OPT("nvfp4_embed_row_dev", nvfp4_embed_row_dev);
      LOOKUP_OPT("nvfp4_gemv_rp", nvfp4_gemv_rp);
      LOOKUP_OPT("nvfp4_gemv3_rp", nvfp4_gemv3_rp);
      LOOKUP_OPT("nvfp4_gate_silu_rp", nvfp4_gate_silu_rp);
      LOOKUP_OPT("nvfp4_embed_row_rp", nvfp4_embed_row_rp);
      LOOKUP_OPT("nvfp4_embed_row_dev_rp", nvfp4_embed_row_dev_rp);
      LOOKUP_OPT("nvfp4_repack", nvfp4_repack);
      LOOKUP_OPT("nvfp4_gemv_r4s4", nvfp4_gemv_r4s4);
      LOOKUP_OPT("nvfp4_gemv_r2s2", nvfp4_gemv_r2s2);
      LOOKUP_OPT("nvfp4_gate_silu", nvfp4_gate_silu_base);
      LOOKUP_OPT("nvfp4_gemv_flat4", nvfp4_gemv_flat4);
      LOOKUP_OPT("nvfp4_gemv_r4s8", nvfp4_gemv_r4s8);
      LOOKUP_OPT("nvfp4_gemv_r8s4", nvfp4_gemv_r8s4);
      LOOKUP_OPT("nvfp4_qkv_norm_rope", nvfp4_qkv_norm_rope);
      LOOKUP_OPT("nvfp4_qkv_rope", nvfp4_qkv_rope);
      LOOKUP_OPT("nvfp4_gemv_add_res_ss", nvfp4_gemv_add_res_ss);
      LOOKUP_OPT("nvfp4_gate_silu_norm", nvfp4_gate_silu_norm_k);
      LOOKUP_OPT("nvfp4_gemv_r4s4_rp", nvfp4_gemv_r4s4_rp);
      LOOKUP_OPT("nvfp4_gemv_flat4_rp", nvfp4_gemv_flat4_rp);
      LOOKUP_OPT("nvfp4_gate_silu_rp2", nvfp4_gate_silu_rp2);
      LOOKUP_OPT("nvfp4_qkv_rope_rp", nvfp4_qkv_rope_rp);
      LOOKUP_OPT("nvfp4_gemv_dbg", nvfp4_gemv_dbg);
      LOOKUP_OPT("nvfp4_gemv_dbgx", nvfp4_gemv_dbgx);
      LOOKUP_OPT("nvfp4_gemv_dbgn", nvfp4_gemv_dbgn);
      LOOKUP_OPT("nvfp4_gemv_sx", nvfp4_gemv_sx);
      LOOKUP_OPT("nvfp4_gemv_r16s4", nvfp4_gemv_r16s4);
      LOOKUP_OPT("nvfp4_gemv_r4s4b", nvfp4_gemv_r4s4b);
      LOOKUP_OPT("nvfp4_gemv_r8s4b", nvfp4_gemv_r8s4b);
      LOOKUP_OPT("nvfp4_gemv_flat4_b", nvfp4_gemv_flat4_b);
      LOOKUP_OPT("nvfp4_qkv_rope_b", nvfp4_qkv_rope_b);
      LOOKUP_OPT("nvfp4_gemm_bt", nvfp4_gemm_bt);
      LOOKUP_OPT("nvfp4_quant_rows", nvfp4_quant_rows);
      LOOKUP_OPT("nvfp4_gemm_omma", nvfp4_gemm_omma);
      LOOKUP_OPT("nvfp4_repack_omma", nvfp4_repack_omma);
      LOOKUP_OPT("nvfp4_gemm_omma3", nvfp4_gemm_omma3);
      LOOKUP_OPT("nvfp4_ffn_gate_up_silu", nvfp4_ffn_gate_up_silu);
      LOOKUP_OPT("nvfp4_add_rmsnorm_quant", nvfp4_add_rmsnorm_quant);
      LOOKUP_OPT("nvfp4_silu_mul_quant", nvfp4_silu_mul_quant);
      LOOKUP_OPT("nvfp4_prefill_attn_q", nvfp4_prefill_attn_q);
      LOOKUP_OPT("nvfp4_prefill_rope_kv", nvfp4_prefill_rope_kv);
      LOOKUP_OPT("nvfp4_prefill_attn", nvfp4_prefill_attn);
      LOOKUP_OPT("nvfp4_copy_f32", nvfp4_copy_f32);
      LOOKUP_OPT("bw_read", bw_read);
      LOOKUP_OPT("nvfp4_decode_ffn_q", nvfp4_decode_ffn_q);
      LOOKUP_OPT("nvfp4_decode_down_q", nvfp4_decode_down_q);
      LOOKUP_OPT("nvfp4_dec_addnorm_q", nvfp4_dec_addnorm_q);
      LOOKUP_OPT("nvfp4_dec_norm_q", nvfp4_dec_norm_q);
      LOOKUP_OPT("nvfp4_decode_qkv_omma", nvfp4_decode_qkv_omma);
      nvfp4_rp_ = nvfp4_gemv_r4s4_rp_ && nvfp4_gemv_flat4_rp_ &&
                  nvfp4_gate_silu_rp2_ && nvfp4_qkv_rope_rp_ &&
                  nvfp4_gemv3_rp_ && nvfp4_embed_row_rp_ &&
                  nvfp4_embed_row_dev_rp_ && nvfp4_repack_ &&
                  std::getenv("KLLM_NVFP4_RP") != nullptr;
      LOOKUP("kllm_gated_add", gated_add);
      LOOKUP_OPT("kllm_weighted_sum", weighted_sum);
      LOOKUP("kllm_hc_lo_post", hc_lo_post);
      LOOKUP("kllm_hc_mix", hc_mix);
      LOOKUP("kllm_hc_combine", hc_combine);
      LOOKUP("kllm_q8_down_post", q8_down_post);
      LOOKUP("kllm_hc_up_mix_q8", hc_up_mix_q8);
      LOOKUP("kllm_deltanet_step", deltanet_step);
      LOOKUP("q4k_gemv", q4k_gemv);
      LOOKUP("q6k_gemv", q6k_gemv);
      LOOKUP("q5k_gemv", q5k_gemv);
      LOOKUP("kllm_q5k_gemv_fast", q5k_gemv_fast);
      LOOKUP("q8_0_gemv", q8_0_gemv);
      LOOKUP("iq1s_gemv", iq1s_gemv);
      LOOKUP("iq1m_gemv", iq1m_gemv);
      LOOKUP("iq2s_gemv", iq2s_gemv);
      LOOKUP("iq2xs_gemv", iq2xs_gemv);
      LOOKUP("iq2xxs_gemv", iq2xxs_gemv);
      LOOKUP("iq3s_gemv", iq3s_gemv);
      LOOKUP("iq3xxs_gemv", iq3xxs_gemv);
      LOOKUP("iq4xs_gemv", iq4xs_gemv);
      LOOKUP("ssm_conv_silu", ssm_conv);
      LOOKUP_OPT("kllm_iq_gemv_subwarp", iq_subwarp);
      LOOKUP_OPT("kllm_iq4xs_gemv_warp", iq4xs_warp);
      LOOKUP("kllm_iq4xs_gemv_warp2", iq4xs_warp2);
      LOOKUP("kllm_ple_gated_value", ple_gated);
      LOOKUP("kllm_ple_conv_add", ple_conv);
      gqa3_warp_cap_ = 0;
      if (gqa3_opt_) {
        for (int w = 19; w > 0; --w) {
          int blocks = 0;
          if (kuOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, gqa3_opt_, w * 32, 0) ==
                  KUDA_SUCCESS && blocks > 0) {
            gqa3_warp_cap_ = w;
            break;
          }
        }
      }
      gqa3_hd64_warp_cap_ = 0;
      if (gqa3_hd64_opt_) {
        for (int w = 24; w > 0; w -= 4) {
          int blocks = 0;
          if (kuOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, gqa3_hd64_opt_, w * 32, 0) ==
                  KUDA_SUCCESS && blocks > 0) {
            gqa3_hd64_warp_cap_ = w;
            break;
          }
        }
      }
    } else {
      /* Strix Halo (gfx1151) uses the shared ops_all.gfx1151 image. */
      LOOKUP("q4k_gemv", gemv_q4k);
      LOOKUP("q6k_gemv", gemv_q6k);
      q4k_gemv_ = gemv_q4k_;
      q6k_gemv_ = gemv_q6k_;
      LOOKUP("vec_add", add);
      LOOKUP("silu_mul", silu);
      LOOKUP("rmsnorm", rmsnorm);
      LOOKUP("rope_freqs", rope);
      LOOKUP("rope_neox_freqs", rope_neox);
      LOOKUP("rope_qk", rope_qk);
      LOOKUP_OPT("attention_decode_gqa2", gqa2);
      LOOKUP_OPT("attention_decode_gqa_h64", gqa_h64);
      LOOKUP_OPT("attention_decode_gqa_h64_2p", gqa_h64_2p);
      LOOKUP_OPT("attention_decode_gqa_h64_32", gqa_h64_32);
      LOOKUP_OPT("attn_o_fuse", attn_o_fuse);
      LOOKUP_OPT("q4k_gate_down", gate_down_fuse);
      LOOKUP_OPT("scale_f32", scale);
      LOOKUP("attention_decode_gqa", gqa);
      LOOKUP("argmax_f32", argmax);
      LOOKUP_OPT("argmax_f32_v2", argmax_v2);
      LOOKUP("gelu_mul", gelu);
      LOOKUP("rms_add", rms_add);
      /* Optional: the fused kernel needs 8 package resources (7 buffers + the
       * params UBO), over the Apple9 m4 7-resource / 256-byte dynamic launch
       * slot, so it is absent from ops.m4.  rms_add_scale_norm() below falls
       * back to rms_add + scale_f32 + rmsnorm when it is missing. */
      LOOKUP_OPT("rms_add_scale_norm", rms_add_scale_norm);
      LOOKUP("gemv", gemv_f32);
      LOOKUP_OPT("q4k_gemv3p", q4k_gemv3p);
      LOOKUP_OPT("q4k_gate_silu", q4k_gate_silu);
      LOOKUP_OPT("q4k_gemv_res", q4k_gemv_res);
      LOOKUP_OPT("q4k_gemv_res_wide", q4k_gemv_res_wide);
      LOOKUP_OPT("q4k_gemv_res2", q4k_gemv_res2);
      LOOKUP_OPT("q6k_gemv_res", q6k_gemv_res);
      LOOKUP_OPT("q6k_gemv_v2", q6k_gemv_v2);
      LOOKUP_OPT("q6k_gemv_v2_k2", q6k_gemv_v2_k2);
      LOOKUP_OPT("q6k_gemv_v2_nox", q6k_gemv_v2_nox);
      LOOKUP_OPT("q6k_gemv_v2_ld", q6k_gemv_v2_ld);
      LOOKUP_OPT("q6k_gemv_v2_opt", q6k_gemv_v2_opt);
      LOOKUP_OPT("q6k_gemv_v2_w32", q6k_gemv_v2_w32);
      LOOKUP_OPT("q6k_gemv_res_opt", q6k_gemv_res_opt);
      LOOKUP_OPT("q6k_gemv_res_w32", q6k_gemv_res_w32);
      LOOKUP_OPT("q6k_gemv_res_hw", q6k_gemv_res_hw);
      LOOKUP_OPT("q6k_gemv_v2_r2", q6k_gemv_v2_r2);
      LOOKUP_OPT("q6k_gemv_v2_shx", q6k_gemv_v2_shx);
      LOOKUP_OPT("q6k_gemv_v2_shx64", q6k_gemv_v2_shx64);
      LOOKUP_OPT("q6k_gemv_v2_i16", q6k_gemv_v2_i16);
      LOOKUP_OPT("q6k_gemv_v2_i1664", q6k_gemv_v2_i1664);
      LOOKUP_OPT("q6k_gemv_v2_i16_w32", q6k_gemv_v2_i16_w32);
      LOOKUP_OPT("q6k_gemv_v2_i16_w32_sx", q6k_gemv_v2_i16_w32_sx);
      LOOKUP_OPT("q6k_gemv_v2_i16_w32_sx_u2", q6k_gemv_v2_i16_w32_sx_u2);
      LOOKUP_OPT("q6k_gemv_v2_i16_w32_sx_u2_norm", q6k_gemv_v2_i16_w32_sx_u2_norm);
      LOOKUP_OPT("q6k_gemv_v2_i16_w32_sx_u2_norm_arg", q6k_gemv_v2_i16_w32_sx_u2_norm_arg);
      LOOKUP_OPT("argmax_q6k_embed", argmax_q6k_embed);
      LOOKUP_OPT("q6k_gemv_v2_i16_w32_sx_u4", q6k_gemv_v2_i16_w32_sx_u4);
      LOOKUP_OPT("q6k_gemv_v2_i16_w32_sx_u2_v64", q6k_gemv_v2_i16_w32_sx_u2_v64);
      LOOKUP_OPT("q6k_gemv_v2_i16_w32_sx_u2_v80", q6k_gemv_v2_i16_w32_sx_u2_v80);
      LOOKUP_OPT("q6k_gemv_v2_i16_w32_u2", q6k_gemv_v2_i16_w32_u2);
      LOOKUP_OPT("q6k_gemv_v2_i16_w32_u4", q6k_gemv_v2_i16_w32_u4);
      LOOKUP_OPT("q6k_gemv_res_w32_u2", q6k_gemv_res_w32_u2);
      LOOKUP_OPT("bw_read", bw_read);
      LOOKUP_OPT("llama_forward", llama_forward);
      LOOKUP_OPT("q4k_gemv3p_norm", q4k_gemv3p_norm);
      LOOKUP_OPT("q4k_gate_silu_norm", q4k_gate_silu_norm);
      LOOKUP_OPT("q4k_gate_silu_norm_wide", q4k_gate_silu_norm_wide);
      LOOKUP_OPT("q4k_gemv_norm", q4k_gemv_norm);
      LOOKUP_OPT("q4k_gemv_silu", q4k_gemv_silu);
      LOOKUP_OPT("q4k_gemv_silu_g", q4k_gemv_silu_g);
      LOOKUP_OPT("q4k_gate_seq_norm", q4k_gate_seq_norm);
      LOOKUP_OPT("q4k_gate_seq", q4k_gate_seq);
      LOOKUP_OPT("q4k_gate_2phase", q4k_gate_2phase);
      LOOKUP_OPT("q4k_qkv_norm_rope", q4k_qkv_norm_rope);
      LOOKUP("add_rmsnorm", add_rms_norm);
      LOOKUP("add_rmsnorm_rows", add_rmsnorm_rows);
      LOOKUP_OPT("q5k_gemv", q5k_gemv_fast);
      LOOKUP_OPT("q5k_gemv", q5k_gemv);
      LOOKUP_OPT("q8_0_gemv", q8_0_gemv);
      LOOKUP_OPT("q6k_row", q6k_row);
      LOOKUP_OPT("q6k_row16", q6k_row16);
      LOOKUP_OPT("q6k_row_dev16", q6k_row_dev16);
      LOOKUP_OPT("q6k_row_dev16p", q6k_row_dev16p);
      LOOKUP_OPT("q4k_gemm_bt2", q4k_gemm_bt2);
      LOOKUP_OPT("q4k_gemm_bt", q4k_gemm_bt);
      LOOKUP_OPT("q4k_gemm_bt16", q4k_gemm_bt16);
      LOOKUP_OPT("q4k_gemm_bt20", q4k_gemm_bt20);
      LOOKUP_OPT("q4k_gemm_bt20f", q4k_gemm_bt20f);
      LOOKUP_OPT("q4k_gate_up4_bt20f", q4k_gate_up4_bt20f);
      LOOKUP_OPT("q4k_gate_up_bt20", q4k_gate_up_bt20);
      LOOKUP_OPT("q4k_gemm_r4t13", q4k_gemm_r4t13);
      LOOKUP_OPT("q4k_gemm_r4t15", q4k_gemm_r4t15);
      LOOKUP_OPT("q4k_gemm_r4t17", q4k_gemm_r4t17);
      LOOKUP_OPT("q4k_gate_up4t13", q4k_gate_up4t13);
      LOOKUP_OPT("q4k_gate_up4t15", q4k_gate_up4t15);
      LOOKUP_OPT("q4k_gate_up4t17", q4k_gate_up4t17);
      LOOKUP_OPT("q6k_gemm_bt2", q6k_gemm_bt2);
      LOOKUP_OPT("q6k_gemm_bt", q6k_gemm_bt);
      LOOKUP_OPT("q6k_gemm_bt16", q6k_gemm_bt16);
      LOOKUP_OPT("q6k_gemm_bt20", q6k_gemm_bt20);
      LOOKUP_OPT("q6k_gemm_bt20f", q6k_gemm_bt20f);
      LOOKUP_OPT("q6k_gemm_bt39f", q6k_gemm_bt39f);
      LOOKUP_OPT("prefill_rope_q", prefill_rope_q);
      LOOKUP_OPT("prefill_rope_kv", prefill_rope_kv);
      LOOKUP_OPT("attention_prefill_gqa_h64", attention_prefill_gqa_h64);
      LOOKUP_OPT("prefill_copy_f32", prefill_copy_f32);
      LOOKUP_OPT("prefill_pack_q4k_x", prefill_pack_q4k_x);
      LOOKUP_OPT("prefill_pack_q6k_x", prefill_pack_q6k_x);
      LOOKUP_OPT("prefill_pack_wmma_x", prefill_pack_wmma_x);
      LOOKUP_OPT("q4k_gemm_wmma", q4k_gemm_wmma);
      LOOKUP_OPT("rmsadd_pack_wh", rmsadd_pack_wh);
      LOOKUP_OPT("silu_mul_pack", silu_mul_pack);
      LOOKUP_OPT("q4k_gemm_wmma_k4", q4k_gemm_wmma_k4);
      LOOKUP_OPT("q4k_qkv_wmma", q4k_qkv_wmma);
      LOOKUP_OPT("q4k_qkv_wmma_k4", q4k_qkv_wmma_k4);
      LOOKUP_OPT("q6k_row_batch16", q6k_row_batch16);
      LOOKUP_OPT("q4k_gemv16", q4k_gemv16);
      LOOKUP_OPT("q6k_gemv16", q6k_gemv16);
      LOOKUP_OPT("q4k_qkv_norm_rope16", q4k_qkv_norm_rope16);
      LOOKUP_OPT("q4k_qkv_norm_rope_cs", q4k_qkv_norm_rope_cs);
      LOOKUP_OPT("q4k_qkv_q6v_norm_rope", q4k_qkv_q6v_norm_rope);
      LOOKUP_OPT("rope_prep", rope_prep);
      LOOKUP_OPT("q4k_gate_silu_norm16", q4k_gate_silu_norm16);
      LOOKUP_OPT("q4k_gemv_res16", q4k_gemv_res16);
      LOOKUP_OPT("q6k_gemv_res16", q6k_gemv_res16);
      LOOKUP_OPT("q4k_gemv_res_shx", q4k_gemv_res_shx);
      LOOKUP_OPT("q6k_gemv_res_shx", q6k_gemv_res_shx);
      LOOKUP_OPT("q6k_row_dev", q6k_row_dev);
      LOOKUP_OPT("llama_qkv_attn", llama_qkv_attn);
      LOOKUP_OPT("llama_back", llama_back);
      LOOKUP_OPT("llama_qkv_v", llama_qkv_v);
      LOOKUP_OPT("llama_o_gate", llama_o_gate);
      LOOKUP_OPT("q4k_qkv_rope_x", q4k_qkv_rope_x);
      LOOKUP_OPT("q4k_gate_silu_x", q4k_gate_silu_x);
    }
#undef LOOKUP_OPT
#undef LOOKUP
    iq_tables_ = alloc(sizeof(iq::kGridBlob));
    copy_host_visible(iq_tables_->data(), iq::kGridBlob, sizeof(iq::kGridBlob));
  }

  ~KudaBackend() override {
    kuCtxSynchronize();
#if KLLM_SHARED_POOL
    std::vector<SharedRange> leftover;
    {
      std::lock_guard<std::mutex> lock(shared_mu_);
      leftover.swap(shared_);
      shared_lo_ = 0;
      shared_hi_ = 0;
    }
    for (SharedRange& rec : leftover) {
      for (const SharedPiece& pc : rec.pieces) {
        dma_unregister_external((ewokos_addr_t)pc.va);
        syscall2(SYS_MEM_UNMAP, (ewokos_addr_t)pc.va, (ewokos_addr_t)pc.bytes);
        syscall1(SYS_FREE_PHY_CONTIG, (ewokos_addr_t)pc.phy);
      }
    }
#endif
    if (mod_) kuModuleUnload(mod_);
    if (ctx_) kuCtxDestroy(ctx_);
  }

  const char* name() const override { return "kuda"; }
  DeviceKind kind() const override { return DeviceKind::Kuda; }
  std::string describe() const override {
    return "kuda sm_" + std::to_string(cc_) + " x " + std::to_string(sms_) + " SMs";
  }

  std::unique_ptr<Buffer> alloc(size_t bytes) override {
    return std::unique_ptr<Buffer>(new KudaBuffer(bytes, live_, regs_));
  }
  bool supports_shared_pool() const override {
#if KLLM_SHARED_POOL
    return !amd_;
#else
    return false;
#endif
  }
  void* alloc_shared(size_t bytes) override {
#if KLLM_SHARED_POOL
    constexpr size_t kChunk = 64ull << 20;
    if (bytes == 0 || bytes % kChunk != 0) return nullptr;
    SharedRange rec;
    rec.bytes = bytes;
    auto cleanup = [&rec]() {
      for (const SharedPiece& pc : rec.pieces) {
        dma_unregister_external((ewokos_addr_t)pc.va);
        syscall2(SYS_MEM_UNMAP, (ewokos_addr_t)pc.va, (ewokos_addr_t)pc.bytes);
        syscall1(SYS_FREE_PHY_CONTIG, (ewokos_addr_t)pc.phy);
      }
      rec.pieces.clear();
    };
    for (size_t off = 0; off < bytes; off += kChunk) {
      ewokos_addr_t phy = syscall3(SYS_ALLOC_PHY_CONTIG, (ewokos_addr_t)kChunk, 0, 0);
      if (phy == 0) {
        cleanup();
        return nullptr;
      }
      uint64_t va = ga10b_dev_map((uint64_t)phy, (uint32_t)kChunk);
      if (va == 0) {
        syscall1(SYS_FREE_PHY_CONTIG, phy);
        cleanup();
        return nullptr;
      }
      if (off == 0) {
        rec.base = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(va));
      } else if (va != static_cast<uint64_t>(reinterpret_cast<uintptr_t>(rec.base + off))) {
        cleanup();
        return nullptr;
      }
      rec.pieces.push_back(SharedPiece{va, (uint64_t)phy, (uint32_t)kChunk});
      if (syscall3(SYS_MEM_MAP_NOCACHE, (ewokos_addr_t)va, phy,
                   (ewokos_addr_t)kChunk) != (ewokos_addr_t)va) {
        cleanup();
        return nullptr;
      }
      if (phy + kChunk <= 0x100000000ULL)
        dma_register_external((ewokos_addr_t)va, phy, (uint32_t)kChunk);
    }
    void* base = rec.base;
    {
      std::lock_guard<std::mutex> lock(shared_mu_);
      uint64_t lo = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(base));
      uint64_t hi = lo + bytes;
      if (shared_lo_ == 0 || lo < shared_lo_) shared_lo_ = lo;
      if (shared_hi_ == 0 || hi > shared_hi_) shared_hi_ = hi;
      shared_.push_back(std::move(rec));
    }
    return base;
#else
    (void)bytes;
    return nullptr;
#endif
  }
  void free_shared(void* p, size_t bytes) override {
#if KLLM_SHARED_POOL
    SharedRange rec;
    {
      std::lock_guard<std::mutex> lock(shared_mu_);
      for (size_t i = 0; i < shared_.size(); ++i) {
        if (shared_[i].base == p && shared_[i].bytes == bytes) {
          rec = std::move(shared_[i]);
          shared_[i] = shared_.back();
          shared_.pop_back();
          break;
        }
      }
      if (shared_.empty()) {
        shared_lo_ = 0;
        shared_hi_ = 0;
      }
    }
    for (const SharedPiece& pc : rec.pieces) {
      dma_unregister_external((ewokos_addr_t)pc.va);
      syscall2(SYS_MEM_UNMAP, (ewokos_addr_t)pc.va, (ewokos_addr_t)pc.bytes);
      syscall1(SYS_FREE_PHY_CONTIG, (ewokos_addr_t)pc.phy);
    }
#else
    (void)p;
    (void)bytes;
#endif
  }
  void finish_shared_pool() override {
#if KLLM_SHARED_POOL
    size_t layers = 0;
    uint64_t total = 0;
    {
      std::lock_guard<std::mutex> lock(shared_mu_);
      layers = shared_.size();
      for (const SharedRange& rec : shared_) total += rec.bytes;
    }
    std::fprintf(stderr, "kllm: shared pool %zu layers %.2f GiB\n", layers,
                 static_cast<double>(total) / 1073741824.0);
    ga10b_dev_sync_to_cpu();
    ga10b_dev_sync_to_gpu();
#endif
  }
  void sync_shared_writes() override {
#if KLLM_SHARED_POOL
    ga10b_dev_sync_to_gpu();
#endif
  }
  void* staging_scratch(size_t bytes) override {
    if (bytes == 0) return nullptr;
    if (!stage_ || stage_->size() < bytes) stage_ = alloc(bytes);
    return stage_->data();
  }
  uint64_t allocated_bytes() const override { return live_->load(); }
  void memory_info(uint64_t* free_bytes, uint64_t* total_bytes) const override {
    size_t f = 0, t = 0;
    if (kuMemGetInfo(&f, &t) != KUDA_SUCCESS) {
      *free_bytes = 0;
      *total_bytes = 0;
      return;
    }
    *free_bytes = f;
    *total_bytes = t;
  }

  void copy_to_device(void* dst, const void* src, size_t bytes) override {
    if (bytes) check(kuMemcpyHtoD(dp(dst), src, bytes), "kuMemcpyHtoD");
  }
  void copy_to_host(void* dst, const void* src, size_t bytes) override {
    if (bytes) check(kuMemcpyDtoH(dst, dp(src), bytes), "kuMemcpyDtoH");
  }
  void copy_to_device_async(void* dst, const void* src, size_t bytes) override {
    if (bytes) check(kuMemcpyHtoD(dp(dst), src, bytes), "kuMemcpyHtoD async");
  }
  void copy_to_host_async(void* dst, const void* src, size_t bytes) override {
    if (bytes) check(kuMemcpyDtoH(dst, dp(src), bytes), "kuMemcpyDtoH async");
  }
  void blit_device(void* dst, const void* src, size_t bytes) override {
    if (bytes == 0) return;
    const bool dd = is_tagged(dst), sd = is_tagged(src);
    if (dd && sd) {
      check(kuMemcpyDtoD(dp(dst), dp(src), bytes), "kuMemcpyDtoD");
    } else if (dd && !sd) {
      check(kuMemcpyHtoD(dp(dst), src, bytes), "kuMemcpyHtoD blit");
    } else if (!dd && sd) {
      check(kuMemcpyDtoH(dst, dp(src), bytes), "kuMemcpyDtoH blit");
    } else {
      std::memcpy(dst, src, bytes);
    }
  }
  void synchronize() override { check(kuCtxSynchronize(), "kuCtxSynchronize"); }

  bool unpack_weight_row(GGMLType type, const void* packed, uint32_t row,
                         float* out, uint32_t k) const override {
    if (!packed || !out || k == 0 || !is_tagged(packed)) return false;
    const BlockInfo bi = block_info(type);
    if (k % bi.block_size != 0) return false;
    const size_t rb = static_cast<size_t>(k / bi.block_size) * bi.type_size;
    std::vector<uint8_t> buf(rb);
    CUdeviceptr src = dp(packed) + static_cast<CUdeviceptr>(row) * rb;
    if (kuMemcpyDtoH(buf.data(), src, rb) != KUDA_SUCCESS) return false;
    if (type == GGMLType::NVFP4 && nvfp4_rp_) {
      static const int kVal[16] = {0, 1, 2, 3, 4, 6, 8, 12,
                                   0, -1, -2, -3, -4, -6, -8, -12};
      const uint32_t nb = k / 64;
      for (uint32_t i = 0; i < k; ++i) {
        uint32_t b = i >> 6, pos = i & 63, s = pos >> 4, j = pos & 15;
        uint8_t qb = buf[nb * 4 + b * 32 + s * 8 + (j & 7)];
        int nib = (j & 8) ? (int)(qb >> 4) : (int)(qb & 15);
        uint8_t u = buf[b * 4 + s];
        float sc = 0.0f;
        if (u != 0 && u != 0x7f) {
          int exp = (u >> 3) & 0x0f, man = u & 0x07;
          if (exp == 0) {
            sc = (float)man * (1.0f / 1024.0f);
          } else {
            uint32_t bits = ((uint32_t)(exp + 119) << 23) |
                            ((uint32_t)man << 20);
            std::memcpy(&sc, &bits, sizeof(sc));
          }
        }
        out[i] = (float)kVal[nib] * sc;
      }
      return true;
    }
    dequantize(type, buf.data(), out, k);
    return true;
  }

  bool has_matvec(GGMLType type) const override {
    if (type == GGMLType::NVFP4) return nvfp4_gemv_ != nullptr;
    switch (type) {
      case GGMLType::F32:
      case GGMLType::BF16:
      case GGMLType::Q8_0:
      case GGMLType::Q4_K:
      case GGMLType::Q5_K:
      case GGMLType::Q6_K:
      case GGMLType::IQ1_S:
      case GGMLType::IQ1_M:
      case GGMLType::IQ2_S:
      case GGMLType::IQ2_XS:
      case GGMLType::IQ2_XXS:
      case GGMLType::IQ3_S:
      case GGMLType::IQ3_XXS:
      case GGMLType::IQ4_XS:
        return true;
      default:
        return false;
    }
  }

  void matvec(GGMLType type, const void* w, const float* x, void* y, uint64_t rows,
              uint64_t cols) override {
    const size_t bytes = static_cast<size_t>(cols) * sizeof(float);
    if (!xbuf_ || xbuf_->size() < bytes) xbuf_ = alloc(bytes);
    copy_to_device(xbuf_->data(), x, bytes);
    matvec_device(type, w, xbuf_->data(), y, rows, cols);
    synchronize();
  }

  void matvec_batch(GGMLType type, const void* w, const float* xs, void* y, uint64_t rows,
                    uint64_t cols, uint32_t n) override {
    if (n == 0) return;
    for (uint32_t t = 0; t < n; ++t) {
      const float* xt = xs + static_cast<size_t>(t) * cols;
      void* yt = static_cast<float*>(y) + static_cast<size_t>(t) * rows;
      matvec(type, w, xt, yt, rows, cols);
    }
  }

  void matvec_device(GGMLType type, const void* w, const void* x, void* y, uint64_t rows,
                     uint64_t cols) override {
    if (rows == 0 || cols == 0) return;
    CUdeviceptr wd = dp(w), xd = dp(x), yd = dp(y);
    int rows_i = static_cast<int>(rows), cols_i = static_cast<int>(cols);
    if (type == GGMLType::F32) {
      CUdeviceptr bias = 0;
      void* params[] = {&wd, &xd, &bias, &yd, &rows_i, &cols_i};
      uint64_t warps = rows < 512 ? rows : 512;
      if (warps == 0) warps = 1;
      const unsigned grid = static_cast<unsigned>((warps + 7) / 8);
      check(kuLaunchKernel(gemv_f32_, grid, 1, 1, 256, 1, 1, 0, nullptr, params, nullptr),
            "kuLaunchKernel gemv f32");
      return;
    }
    if (type == GGMLType::BF16) {
      if (!gemv_bf16_) throw std::runtime_error("kuda backend: no BF16 matvec on this target");
      void* params[] = {&wd, &xd, &yd, &rows_i, &cols_i};
      uint64_t warps = rows < 512 ? rows : 512;
      if (warps == 0) warps = 1;
      const unsigned grid = static_cast<unsigned>((warps + 7) / 8);
      check(kuLaunchKernel(gemv_bf16_, grid, 1, 1, 256, 1, 1, 0, nullptr, params, nullptr),
            "kuLaunchKernel gemv bf16");
      return;
    }
    if (type == GGMLType::Q4_K || type == GGMLType::Q6_K) {
      if (amd_ && pack16_) {
        CUfunction f = type == GGMLType::Q4_K ? q4k_gemv16_ : q6k_gemv16_;
        if (!f) throw std::runtime_error("kuda backend: missing gemv16 kernel");
        void* params[] = {&wd, &xd, &yd, &rows_i, &cols_i};
        const uint64_t ng = (rows + 15u) / 16u;
        const uint64_t max_blocks = static_cast<uint64_t>(sms_ > 0 ? sms_ : 40) * 2u;
        unsigned grid = static_cast<unsigned>(ng < max_blocks ? ng : max_blocks);
        if (grid == 0) grid = 1;
        check(kuLaunchKernel(f, grid, 1, 1, 512, 1, 1, 0, nullptr, params, nullptr),
              "kuLaunchKernel gemv16");
        return;
      }
      if (amd_ && type == GGMLType::Q6_K && rows >= 1024 &&
          (std::getenv("KLLM_Q6NOX") || std::getenv("KLLM_Q6LD"))) {
        CUfunction fp = std::getenv("KLLM_Q6LD") ? q6k_gemv_v2_ld_ : q6k_gemv_v2_nox_;
        if (fp) {
          void* params[] = {&wd, &xd, &yd, &rows_i, &cols_i};
          const uint64_t max_blocks = static_cast<uint64_t>(sms_ > 0 ? sms_ : 40) * 11u;
          uint64_t warps = rows;
          if (warps > max_blocks * 2u) warps = max_blocks * 2u;
          if (warps == 0) warps = 1;
          const unsigned grid = static_cast<unsigned>((warps + 1u) / 2u);
          check(kuLaunchKernel(fp, grid, 1, 1, 64, 1, 1, 0, nullptr, params, nullptr),
                "kuLaunchKernel q6probe");
          return;
        }
      }
      if (amd_ && type == GGMLType::Q6_K && rows >= 1024 && cols <= 2048 &&
          std::getenv("KLLM_Q6SHX64") && q6k_gemv_v2_shx64_) {
        void* params[] = {&wd, &xd, &yd, &rows_i, &cols_i};
        const uint64_t max_blocks = static_cast<uint64_t>(sms_ > 0 ? sms_ : 40) * 8u;
        uint64_t nb = (rows + 3u) / 4u;
        if (nb > max_blocks) nb = max_blocks;
        if (nb == 0) nb = 1;
        check(kuLaunchKernel(q6k_gemv_v2_shx64_, static_cast<unsigned>(nb), 1, 1, 128,
                             1, 1, 0, nullptr, params, nullptr),
              "kuLaunchKernel q6k_gemv_v2_shx64");
        return;
      }
      if (amd_ && type == GGMLType::Q6_K && rows >= 1024 && cols <= 2048 &&
          std::getenv("KLLM_Q6SHX") && q6k_gemv_v2_shx_) {
        void* params[] = {&wd, &xd, &yd, &rows_i, &cols_i};
        const uint64_t max_blocks = static_cast<uint64_t>(sms_ > 0 ? sms_ : 40) * 7u;
        uint64_t nb = (rows + 3u) / 4u;
        if (nb > max_blocks) nb = max_blocks;
        if (nb == 0) nb = 1;
        check(kuLaunchKernel(q6k_gemv_v2_shx_, static_cast<unsigned>(nb), 1, 1, 128,
                             1, 1, 0, nullptr, params, nullptr),
              "kuLaunchKernel q6k_gemv_v2_shx");
        return;
      }
      if (amd_ && type == GGMLType::Q6_K && rows >= 1024 &&
          std::getenv("KLLM_Q6R2") && q6k_gemv_v2_r2_) {
        void* params[] = {&wd, &xd, &yd, &rows_i, &cols_i};
        const uint64_t max_blocks = static_cast<uint64_t>(sms_ > 0 ? sms_ : 40) * 11u;
        uint64_t warps = rows;
        if (warps > max_blocks * 2u) warps = max_blocks * 2u;
        if (warps == 0) warps = 1;
        const unsigned grid = static_cast<unsigned>((warps + 1u) / 2u);
        check(kuLaunchKernel(q6k_gemv_v2_r2_, grid, 1, 1, 64, 1, 1, 0, nullptr,
                             params, nullptr),
              "kuLaunchKernel q6k_gemv_v2_r2");
        return;
      }
      if (amd_ && type == GGMLType::Q6_K && rows <= 512 && cols >= 512 &&
          (cols % 512u) == 0 && q6k_gemv_v2_k2_ && !std::getenv("KLLM_NO_VK2")) {
        void* params[] = {&wd, &xd, &yd, &rows_i, &cols_i};
        check(kuLaunchKernel(q6k_gemv_v2_k2_, static_cast<unsigned>(rows), 1, 1, 64,
                             1, 1, 0, nullptr, params, nullptr),
              "kuLaunchKernel q6k_gemv_v2_k2");
        return;
      }
      CUfunction f = type == GGMLType::Q4_K
                         ? q4k_gemv_
                         : (q6k_gemv_v2_ ? q6k_gemv_v2_ : q6k_gemv_);
      if (amd_ && type == GGMLType::Q6_K && std::getenv("KLLM_Q6OPT") &&
          q6k_gemv_v2_w32_)
        f = q6k_gemv_v2_w32_;
      void* params[] = {&wd, &xd, &yd, &rows_i, &cols_i};
      uint64_t warps = amd_ ? rows : ((rows + 15) / 16);
      unsigned blk = 512u;
      unsigned grid = 0;
      if (amd_) {
        uint64_t wpb = 4u;
        if (type == GGMLType::Q4_K) {
          blk = 128u;
          wpb = 4u;
          uint64_t bps = 7u;
          if (const char* g = std::getenv("KLLM_Q4M_CFG")) {
            if (g[0] == 'A') { blk = 64u; wpb = 2u; bps = 13u; }
            else if (g[0] == 'B') { blk = 64u; wpb = 2u; bps = 14u; }
            else if (g[0] == 'C') { blk = 64u; wpb = 2u; bps = 12u; }
            else if (g[0] == 'D') { blk = 128u; wpb = 4u; bps = 8u; }
          }
          const uint64_t max_blocks = static_cast<uint64_t>(sms_ > 0 ? sms_ : 40) * bps;
          const uint64_t max_warps = max_blocks * wpb;
          if (warps > max_warps) warps = max_warps;
        } else {
          blk = 64u;
          wpb = 2u;
          uint64_t bps = 11u;
          if (const char* g = std::getenv("KLLM_Q6M_CFG")) {
            if (g[0] == 'A') bps = 12u;
            else if (g[0] == 'B') bps = 13u;
            else if (g[0] == 'C') bps = 14u;
            else if (g[0] == 'E') { blk = 128u; wpb = 4u; bps = 6u; }
            else if (g[0] == 'F') bps = 16u;
            else if (g[0] == 'G') bps = 15u;
          }
          const uint64_t max_blocks = static_cast<uint64_t>(sms_ > 0 ? sms_ : 40) * bps;
          const uint64_t max_warps = max_blocks * wpb;
          if (warps > max_warps) warps = max_warps;
        }
        if (warps == 0) warps = 1;
        grid = static_cast<unsigned>((warps + wpb - 1u) / wpb);
      } else {
        if (warps > 512) warps = 512;
        if (warps == 0) warps = 1;
        grid = static_cast<unsigned>((warps + 15) / 16);
      }
      check(kuLaunchKernel(f, grid, 1, 1, blk, 1, 1, 0, nullptr, params, nullptr),
            "kuLaunchKernel raw q4k/q6k");
      return;
    }
    if (type == GGMLType::NVFP4) {
      if (!nvfp4_gemv_) throw std::runtime_error("kuda backend: no NVFP4 matvec on this target");
      const bool ok4 = (cols % 256u) == 0 && cols <= 65536u && (rows & 3u) == 0 &&
                       rows > 0 && rows <= 65535u * 4u;
      float wscale = 1.0f;
      void* params[] = {&wd, &xd, &yd, &rows_i, &cols_i, &wscale};
      CUfunction f4 = nvfp4_gemv_r4s4b_ ? nvfp4_gemv_r4s4b_ : nvfp4_gemv_r4s4_;
      if (ok4 && f4) {
        const unsigned grid = static_cast<unsigned>(rows / 4u);
        unsigned blk = 128u;
        if (rows <= 2048u && cols >= 2048u) blk = 256u;
        check(kuLaunchKernel(f4, grid, 1, 1, blk, 1, 1, 0, nullptr, params,
                             nullptr),
              "kuLaunchKernel nvfp4 r4s4");
        return;
      }
      CUfunction f = nvfp4_gemv_;
      uint64_t warps = rows;
      if (warps == 0) warps = 1;
      unsigned blk = 256u;
      const unsigned wpb = blk >> 5;
      unsigned grid = static_cast<unsigned>((warps + wpb - 1u) / wpb);
      check(kuLaunchKernel(f, grid, 1, 1, blk, 1, 1, 0, nullptr, params, nullptr),
            "kuLaunchKernel nvfp4");
      return;
    }
    if (type == GGMLType::Q5_K || type == GGMLType::Q8_0) {
      CUfunction f = type == GGMLType::Q5_K ? q5k_gemv_fast_ : q8_0_gemv_;
      void* params[] = {&wd, &xd, &yd, &rows_i, &cols_i};
      const uint64_t threads = rows * 32;
      const unsigned grid = static_cast<unsigned>((threads + 127) / 128);
      check(kuLaunchKernel(f, grid, 1, 1, 128, 1, 1, 0, nullptr, params, nullptr),
            "kuLaunchKernel q5k/q8_0");
      return;
    }
    int qcode = 0;
    uint32_t grid_off = 0;
    bool with_ksigns = false;
    if (!iq_params(type, qcode, grid_off, with_ksigns)) {
      throw std::runtime_error("kuda backend has no matvec for this weight type");
    }
    KllmGroupOffs offs{};
    launch_iq_gemv(qcode, grid_off, with_ksigns, w, x, y, rows, cols, 1, offs);
  }

  void matvec_group(GGMLType type, const void* w, const uint32_t* w_off, const void* x,
                    const uint32_t* x_off, uint32_t count, void* y, uint64_t rows,
                    uint64_t cols) override {
    int qcode = 0;
    uint32_t grid_off = 0;
    bool with_ksigns = false;
    if (!iq_params(type, qcode, grid_off, with_ksigns) || count == 0 || count > 32) {
      Backend::matvec_group(type, w, w_off, x, x_off, count, y, rows, cols);
      return;
    }
    KllmGroupOffs offs{};
    for (uint32_t i = 0; i < count; ++i) {
      offs.w_off[i] = w_off[i];
      offs.x_off[i] = x_off[i];
    }
    launch_iq_gemv(qcode, grid_off, with_ksigns, w, x, y, rows, cols, count, offs);
  }

  bool packed_weight(GGMLType type) const override {
    return !amd_ && (type == GGMLType::Q4_K || type == GGMLType::Q6_K);
  }

  void matvec_packed(GGMLType type, const void* w, const void* x, void* y, uint64_t rows,
                     uint64_t cols) override {
    if (rows == 0 || cols == 0) return;
    if (amd_) {
      if (!pack16_ || (type != GGMLType::Q4_K && type != GGMLType::Q6_K)) {
        throw std::runtime_error("kuda backend: packed matvec needs Q4_K or Q6_K");
      }
      CUdeviceptr wd = dp(w), xd = dp(x), yd = dp(y);
      int rows_i = static_cast<int>(rows), cols_i = static_cast<int>(cols);
      CUfunction f = type == GGMLType::Q4_K ? q4k_gemv16_ : q6k_gemv16_;
      if (!f) throw std::runtime_error("kuda backend: missing gemv16 kernel");
      void* params[] = {&wd, &xd, &yd, &rows_i, &cols_i};
      if (type == GGMLType::Q6_K && rows >= 1024 &&
          std::getenv("KLLM_PACK16_I16") && q6k_gemv_v2_i16_) {
        const uint64_t ng = (rows / 16u) + ((rows % 16u) ? 1u : 0u);
        CUfunction fi = q6k_gemv_v2_i16_;
        uint64_t bps = 3u;
        if (std::getenv("KLLM_PACK16_I1664") && q6k_gemv_v2_i1664_) {
          fi = q6k_gemv_v2_i1664_;
          bps = 4u;
        }
        if (std::getenv("KLLM_PACK16_I16W") && q6k_gemv_v2_i16_w32_) {
          fi = q6k_gemv_v2_i16_w32_;
          bps = 4u;
        }
        const uint64_t max_blocks = static_cast<uint64_t>(sms_ > 0 ? sms_ : 40) * bps;
        unsigned grid = static_cast<unsigned>(ng < max_blocks ? ng : max_blocks);
        if (grid == 0) grid = 1;
        check(kuLaunchKernel(fi, grid, 1, 1, 256, 1, 1, 0, nullptr,
                             params, nullptr),
              "kuLaunchKernel q6k_gemv_v2_i16");
        return;
      }
      const uint64_t ng = (rows + 15u) / 16u;
      const uint64_t max_blocks = static_cast<uint64_t>(sms_ > 0 ? sms_ : 40) * 2u;
      unsigned grid = static_cast<unsigned>(ng < max_blocks ? ng : max_blocks);
      if (grid == 0) grid = 1;
      check(kuLaunchKernel(f, grid, 1, 1, 512, 1, 1, 0, nullptr, params, nullptr),
            "kuLaunchKernel packed gemv16");
      return;
    }
    if (type != GGMLType::Q4_K && type != GGMLType::Q6_K) {
      throw std::runtime_error("kuda backend: packed matvec needs Q4_K or Q6_K");
    }
    CUfunction f = (type == GGMLType::Q4_K) ? q4k_gemvr_ : q6k_gemvr_;
    CUdeviceptr wd = dp(w), xd = dp(x), yd = dp(y);
    int rows_i = static_cast<int>(rows), cols_i = static_cast<int>(cols);
    void* params[] = {&wd, &xd, &yd, &rows_i, &cols_i};
    /* One warp owns a 16-row group; cap active warps at 512.  Choose the
       block size that makes the block count a multiple of the SM count so
       medium matrices (e.g. 2560-row projections) stay in full waves. */
    const int groups = static_cast<int>((rows + 15) / 16);
    const int sms = sms_ > 0 ? sms_ : 8;
    int warps = groups < 512 ? groups : 512;
    if (warps < 1) warps = 1;
    unsigned blk = 512;
    for (int w = 16; w >= 1; --w) {
      const int g = (warps + w - 1) / w;
      if (g % sms == 0) {
        blk = static_cast<unsigned>(w * 32);
        break;
      }
    }
    const unsigned grid = static_cast<unsigned>((warps * 32 + blk - 1) / blk);
    check(kuLaunchKernel(f, grid, 1, 1, blk, 1, 1, 0, nullptr, params, nullptr),
          "kuLaunchKernel packed gemv");
  }

  void matvec_batch_device_queued(GGMLType type, const void* w, const void* xs, void* y,
                                  uint64_t rows, uint64_t cols, uint32_t n) override {
    for (uint32_t t = 0; t < n; ++t) {
      matvec_device(type, w,
                    static_cast<const uint8_t*>(xs) +
                        static_cast<size_t>(t) * cols * sizeof(float),
                    static_cast<uint8_t*>(y) + static_cast<size_t>(t) * rows * sizeof(float),
                    rows, cols);
    }
  }
  void matvec_batch_queued(GGMLType type, const void* w, const float* xs, void* y, uint64_t rows,
                           uint64_t cols, uint32_t n) override {
    const size_t bytes = static_cast<size_t>(n) * cols * sizeof(float);
    if (!xbuf_ || xbuf_->size() < bytes) xbuf_ = alloc(bytes);
    copy_to_device(xbuf_->data(), xs, bytes);
    matvec_batch_device_queued(type, w, xbuf_->data(), y, rows, cols, n);
  }

  void silu_mul(const float* a, const float* b, float* out, uint64_t n) override {
    if (n == 0) return;
    CUdeviceptr ad = dp(a), bd = dp(b), od = dp(out);
    int ni = static_cast<int>(n);
    void* params[] = {&ad, &bd, &od, &ni};
    const unsigned grid = amd_
        ? static_cast<unsigned>((n + 255) / 256)
        : static_cast<unsigned>(std::min<uint64_t>((n + 255) / 256, 1024));
    check(kuLaunchKernel(silu_, grid, 1, 1, 256, 1, 1, 0, nullptr, params, nullptr),
          "kuLaunchKernel silu_mul");
  }

  void add_inplace(float* dst, const float* src, uint64_t n) override {
    if (n == 0) return;
    CUdeviceptr dd = dp(dst), sd = dp(src);
    int ni = static_cast<int>(n);
    const unsigned grid =
        static_cast<unsigned>(std::min<uint64_t>((n + 255) / 256, 1024));
    if (amd_) {
      void* params[] = {&dd, &sd, &dd, &ni};
      check(kuLaunchKernel(add_, grid, 1, 1, 256, 1, 1, 0, nullptr, params, nullptr),
            "kuLaunchKernel add_inplace");
      return;
    }
    void* params[] = {&dd, &sd, &ni};
    check(kuLaunchKernel(add_, grid, 1, 1, 256, 1, 1, 0, nullptr, params, nullptr),
          "kuLaunchKernel add_inplace");
  }

  void add_rms_norm(float* dst, const float* add, const float* gamma, float* y,
                    uint64_t n, float eps) override {
    if (!add_rms_norm_ || (n & 3u) != 0) {
      Backend::add_rms_norm(dst, add, gamma, y, n, eps);
      return;
    }
    CUdeviceptr ad = dp(dst), bd = dp(add), sd = dp(dst), gd = dp(gamma), yd = dp(y);
    int ni = static_cast<int>(n);
    float eps_f = eps;
    void* params[] = {&ad, &bd, &sd, &gd, &yd, &ni, &eps_f};
    check(kuLaunchKernel(add_rms_norm_, 1, 1, 1, 256, 1, 1, 0, nullptr, params, nullptr),
          "kuLaunchKernel add_rmsnorm");
  }
  bool prefill_silu_mul_pack(const float* g, const float* u, void* out_key,
                             uint64_t n, uint64_t cols, uint32_t n_tokens,
                             uint64_t out_rows, GGMLType down_type) override {
    (void)out_rows;
    if (!amd_ && down_type == GGMLType::NVFP4 && nvfp4_silu_mul_quant_ &&
        !std::getenv("KLLM_GEMM_BT") && g && u && out_key && n_tokens > 0 &&
        cols > 0 && (cols % 256u) == 0 &&
        n == static_cast<uint64_t>(n_tokens) * cols) {
      const size_t nb = static_cast<size_t>(cols / 64u);
      const size_t qbytes = static_cast<size_t>(n_tokens) * nb * 40u;
      if (!prefill_xq_ || prefill_xq_->size() < qbytes + 64u)
      prefill_xq_ = alloc(qbytes + 64u);
      if (!prefill_xq_) return false;
      CUdeviceptr gd = dp(g), ud = dp(u), od = dp(out_key);
      CUdeviceptr qd = dp(prefill_xq_->data());
      int Ki = static_cast<int>(cols);
      void* p[] = {&gd, &ud, &od, &qd, &Ki};
      check(kuLaunchKernel(nvfp4_silu_mul_quant_, n_tokens, 1, 1, 256, 1, 1,
                           0, nullptr, p, nullptr),
            "kuLaunchKernel nvfp4_silu_mul_quant");
      prefill_xq_src_ = out_key;
      prefill_xq_cols_ = cols;
      prefill_xq_T_ = n_tokens;
      prefill_nv4_ = true;
      return true;
    }
    if (!amd_ || !silu_mul_pack_ || !g || !u || !out_key || n_tokens == 0 ||
        cols == 0 || (cols % 256u) != 0 || n != static_cast<uint64_t>(n_tokens) * cols)
      return false;
    if (down_type == GGMLType::Q4_K) {
      if (!prefill_pack_wmma_x_ || !(q4k_gemm_wmma_ || q4k_gemm_wmma_k4_) ||
          n_tokens > 48u || out_rows < 1024u)
        return false;
      void* wh = prefill_w_scratch(static_cast<size_t>(48u) * cols * 2u);
      if (!wh) return false;
      CUdeviceptr gd = dp(g), ud = dp(u), wd = dp(wh);
      int T = static_cast<int>(n_tokens), tp = 48;
      int K = static_cast<int>(cols), mode = 0;
      void* p[] = {&gd, &ud, &wd, &T, &tp, &K, &mode};
      check(kuLaunchKernel(silu_mul_pack_, 48u,
                           static_cast<unsigned>(cols / 256u), 1, 256, 1, 1,
                           0, nullptr, p, nullptr),
            "kuLaunchKernel silu_mul_pack wh");
      pack_w_ = wd;
      pack_wh_src_ = out_key;
      pack_wh_T_ = n_tokens;
      pack_wh_K_ = static_cast<uint32_t>(cols);
      return true;
    }
    if (down_type == GGMLType::Q6_K) {
      if (!prefill_pack_q6k_x_) return false;
      uint32_t tpad = ((n_tokens + 19u) / 20u) * 20u;
      void* xh = prefill_pack_scratch(static_cast<size_t>(tpad) * cols * 2u);
      if (!xh) return false;
      CUdeviceptr gd = dp(g), ud = dp(u), xd = dp(xh);
      int T = static_cast<int>(n_tokens), tp = static_cast<int>(tpad);
      int K = static_cast<int>(cols), mode = 1;
      void* p[] = {&gd, &ud, &xd, &T, &tp, &K, &mode};
      check(kuLaunchKernel(silu_mul_pack_, tpad,
                           static_cast<unsigned>(cols / 256u), 1, 256, 1, 1,
                           0, nullptr, p, nullptr),
            "kuLaunchKernel silu_mul_pack q6k");
      pack_src_ = out_key;
      pack_T_ = n_tokens;
      pack_K_ = cols;
      pack_kind_ = 2;
      pack_wh_src_ = nullptr;
      return true;
    }
    return false;
  }

  bool prefill_add_rms_norm_pack_wh(float* dst, const float* add,
                                    const float* gamma, float* y,
                                    uint64_t rows, uint64_t n, float eps,
                                    const void* pack_key) override {
    if (!amd_ && prefill_nv4_ && nvfp4_add_rmsnorm_quant_ &&
        !std::getenv("KLLM_GEMM_BT")  && dst && add && gamma && y && rows > 0 &&
        n > 0 && (n % 256u) == 0) {
      const size_t nb = static_cast<size_t>(n / 64u);
      const size_t qbytes = static_cast<size_t>(rows) * nb * 40u;
      if (!prefill_xq_ || prefill_xq_->size() < qbytes + 64u)
      prefill_xq_ = alloc(qbytes + 64u);
      if (!prefill_xq_) return false;
      CUdeviceptr ad = dp(dst), bd = dp(add), dd = dp(dst), gd = dp(gamma);
      CUdeviceptr yd = dp(y), qd = dp(prefill_xq_->data());
      int ni = static_cast<int>(n);
      float eps_f = eps;
      void* p[] = {&ad, &bd, &dd, &gd, &yd, &qd, &ni, &eps_f};
      check(kuLaunchKernel(nvfp4_add_rmsnorm_quant_, rows, 1, 1, 256, 1, 1, 0,
                           nullptr, p, nullptr),
            "kuLaunchKernel nvfp4_add_rmsnorm_quant");
      prefill_xq_src_ = pack_key ? pack_key : static_cast<const void*>(y);
      prefill_xq_cols_ = n;
      prefill_xq_T_ = static_cast<uint32_t>(rows);
      return true;
    }
    if (!amd_ || !rmsadd_pack_wh_ || !prefill_pack_wmma_x_ || rows == 0 ||
        rows > 48u || n == 0 || (n % 2048u) != 0)
      return false;
    void* wh = prefill_w_scratch(static_cast<size_t>(48u) * n * 2u);
    if (!wh) return false;
    CUdeviceptr ad = dp(dst), bd = dp(add), gd = dp(gamma);
    CUdeviceptr sd = dp(dst), yd = dp(y), wd = dp(wh);
    int ni = static_cast<int>(n), Ti = static_cast<int>(rows);
    float eps_f = eps;
    void* params[] = {&ad, &bd, &gd, &sd, &yd, &wd, &ni, &eps_f, &Ti};
    check(kuLaunchKernel(rmsadd_pack_wh_, 48u, 1, 1, 256, 1, 1, 0, nullptr,
                         params, nullptr),
          "kuLaunchKernel rmsadd_pack_wh");
    pack_w_ = wd;
    pack_wh_src_ = pack_key;
    pack_wh_T_ = static_cast<uint32_t>(rows);
    pack_wh_K_ = static_cast<uint32_t>(n);
    return true;
  }

  void add_rms_norm_rows(float* dst, const float* add, const float* gamma,
                         float* y, uint64_t rows, uint64_t n, float eps) override {
    if (!add_rmsnorm_rows_ || rows == 0 || n == 0 || (n & 3u) != 0) {
      Backend::add_rms_norm_rows(dst, add, gamma, y, rows, n, eps);
      return;
    }
    CUdeviceptr ad = dp(dst), bd = dp(add), sd = dp(dst), gd = dp(gamma), yd = dp(y);
    int ni = static_cast<int>(n);
    float eps_f = eps;
    void* params[] = {&ad, &bd, &sd, &gd, &yd, &ni, &eps_f};
    check(kuLaunchKernel(add_rmsnorm_rows_, static_cast<unsigned>(rows), 1, 1,
                         256, 1, 1, 0, nullptr, params, nullptr),
          "kuLaunchKernel add_rmsnorm_rows");
  }

  bool matvec_fused3(GGMLType type,
                     const void* w0, void* y0, uint64_t n0,
                     const void* w1, void* y1, uint64_t n1,
                     const void* w2, void* y2, uint64_t n2,
                     const void* x, uint64_t cols) override {
    if (std::getenv("KLLM_NO_FUSED3")) return false;
    if (!amd_ && type == GGMLType::NVFP4 && nvfp4_gemv3_ &&
        w0 && w1 && y0 && y1 && n0 > 0 && n1 > 0 &&
        cols >= 256 && (cols % 256) == 0) {
      CUdeviceptr W[3] = {dp(w0), dp(w1), (w2 && y2 && n2) ? dp(w2) : 0};
      CUdeviceptr Y[3] = {dp(y0), dp(y1), (w2 && y2 && n2) ? dp(y2) : 0};
      int NN[3] = {static_cast<int>(n0), static_cast<int>(n1),
                   (w2 && y2 && n2) ? static_cast<int>(n2) : 0};
      CUdeviceptr xd = dp(x);
      int ki = static_cast<int>(cols);
      void* params[] = {&W[0], &W[1], &W[2], &Y[0], &Y[1], &Y[2],
                        &NN[0], &NN[1], &NN[2], &xd, &ki};
      const int maxN = NN[0] > NN[1] ? NN[0] : NN[1] > NN[2] ? NN[1] : NN[2];
      const char* kenv = std::getenv("KLLM_NVFP4_KERNEL");
      const int ntot = NN[0] + NN[1] + NN[2];
      const bool force_old = kenv && (std::strcmp(kenv, "base") == 0 ||
                                      std::strcmp(kenv, "gemv3") == 0);
      CUfunction flatf = nvfp4_rp_ ? nvfp4_gemv_flat4_rp_
                         : (nvfp4_gemv_flat4_b_ ? nvfp4_gemv_flat4_b_ : nvfp4_gemv_flat4_);
      const bool okflat = flatf && !force_old &&
                          (cols % 256u) == 0 && cols <= 65536u &&
                          (n0 % 4u) == 0 && (n1 % 4u) == 0 && (n2 % 4u) == 0 &&
                          ntot > 0 && (ntot % 4) == 0 &&
                          (uint64_t)ntot / 4u <= 0x7fffffffu;
      if (okflat) {
        void* fp[] = {&W[0], &Y[0], &NN[0], &W[1], &Y[1], &NN[1],
                      &W[2], &Y[2], &NN[2], &xd, &ki};
        const unsigned grid = static_cast<unsigned>(ntot / 4);
        check(kuLaunchKernel(flatf, grid, 1, 1, 128, 1, 1, 0,
                             nullptr, fp, nullptr),
              "kuLaunchKernel nvfp4_gemv_flat4");
        return true;
      }
      uint64_t warps = static_cast<uint64_t>(maxN);
      if (warps == 0) warps = 1;
      bool use_shx = kenv && std::strcmp(kenv, "shx") == 0 &&
                     nvfp4_gemv3_shx_ != nullptr && cols <= 2048u;
      CUfunction f = nvfp4_rp_ ? nvfp4_gemv3_rp_
                               : (use_shx ? nvfp4_gemv3_shx_ : nvfp4_gemv3_);
      unsigned blk = 256u;
      if (const char* e = std::getenv("KLLM_NVFP4_BLOCK")) {
        int v = std::atoi(e);
        if (v >= 32 && v <= 1024 && (v & 31) == 0) blk = static_cast<unsigned>(v);
      }
      const unsigned wpb = blk >> 5;
      unsigned grid = static_cast<unsigned>((warps + wpb - 1u) / wpb);
      if (const char* e = std::getenv("KLLM_NVFP4_GRID")) {
        int g = std::atoi(e);
        if (g > 0) grid = static_cast<unsigned>(g);
      }
      check(kuLaunchKernel(f, grid, 1, 1, blk, 1, 1, 0, nullptr,
                           params, nullptr),
            "kuLaunchKernel nvfp4_gemv3");
      return true;
    }
    if (!amd_ && (type == GGMLType::Q4_K || type == GGMLType::Q6_K) &&
        w0 && w1 && n0 > 0 && n1 > 0 && cols >= 256 && (cols % 256) == 0) {
      CUfunction f = type == GGMLType::Q4_K ? q4k_gemv3r_ : q6k_gemv3r_;
      if (!f) return false;
      CUdeviceptr W[3] = {dp(w0), dp(w1), (w2 && y2 && n2) ? dp(w2) : 0};
      CUdeviceptr Y[3] = {dp(y0), dp(y1), (w2 && y2 && n2) ? dp(y2) : 0};
      int NN[3] = {static_cast<int>(n0), static_cast<int>(n1),
                   (w2 && y2 && n2) ? static_cast<int>(n2) : 0};
      CUdeviceptr xd = dp(x);
      int ki = static_cast<int>(cols);
      void* params[] = {&W[0], &Y[0], &NN[0], &W[1], &Y[1], &NN[1],
                        &W[2], &Y[2], &NN[2], &xd, &ki};
      uint64_t warps = (n0 + 15) / 16 + (n1 + 15) / 16 +
                       ((NN[2] + 15) / 16);
      if (warps > 512) warps = 512;
      if (warps == 0) warps = 1;
      const unsigned blk = (warps == 128) ? 512u : 256u;
      const unsigned grid = static_cast<unsigned>((warps * 32u + blk - 1u) / blk);
      check(kuLaunchKernel(f, grid, 1, 1, blk, 1, 1, 0, nullptr, params, nullptr),
            "kuLaunchKernel packed gemv3r");
      return true;
    }
    CUfunction f = q4k_gemv3p_;
    if (!amd_ || !f || type != GGMLType::Q4_K || !w0 || !w1 || n0 == 0 || n1 == 0)
      return false;
    CUdeviceptr W[3] = {dp(w0), dp(w1), w2 ? dp(w2) : 0};
    CUdeviceptr Y[3] = {dp(y0), dp(y1), y2 ? dp(y2) : 0};
    int NN[3] = {static_cast<int>(n0), static_cast<int>(n1), static_cast<int>(n2)};
    CUdeviceptr xd = dp(x);
    int ki = static_cast<int>(cols);
    void* params[] = {&W[0], &Y[0], &NN[0], &W[1], &Y[1], &NN[1],
                      &W[2], &Y[2], &NN[2], &xd, &ki};
    uint64_t total = n0 + n1 + n2;
    if (total > static_cast<uint64_t>(fused_warp_cap_)) total = static_cast<uint64_t>(fused_warp_cap_);
    if (total == 0) total = 1;
    const unsigned fblk = static_cast<unsigned>(fused_block_);
    const unsigned grid = static_cast<unsigned>((total * 32u + fblk - 1u) / fblk);
    check(kuLaunchKernel(f, grid, 1, 1, fblk, 1, 1, 0, nullptr, params, nullptr),
          "kuLaunchKernel q4k_gemv3p");
    return true;
  }

  bool matvec_qkv_packed(const void* wq, void* yq, uint64_t nq,
                         const void* wk, void* yk, uint64_t nk,
                         const void* wv, void* yv, uint64_t nv,
                         GGMLType tq, GGMLType tk, GGMLType tv,
                         const void* x, uint64_t cols) override {
    if (amd_ || !wq || !wk || !wv || !yq || !yk || !yv ||
        nq == 0 || nk == 0 || nv == 0 || cols < 256 || (cols % 256) != 0)
      return false;
    auto packed_t = [](GGMLType t) {
      return t == GGMLType::Q4_K || t == GGMLType::Q6_K;
    };
    if (!packed_t(tq) || !packed_t(tk) || !packed_t(tv))
      return false;
    CUdeviceptr W[3] = {dp(wq), dp(wk), dp(wv)};
    CUdeviceptr Y[3] = {dp(yq), dp(yk), dp(yv)};
    int NN[3] = {static_cast<int>(nq), static_cast<int>(nk),
                 static_cast<int>(nv)};
    CUdeviceptr xd = dp(x);
    int ki = static_cast<int>(cols);
    void* params[] = {&W[0], &Y[0], &NN[0], &W[1], &Y[1], &NN[1],
                      &W[2], &Y[2], &NN[2], &xd, &ki};
    if (tq == GGMLType::Q4_K && tk == GGMLType::Q4_K &&
        tv == GGMLType::Q6_K && q4q6k_gemv3r_) {
      int g4 = static_cast<int>((nq + 15) / 16 + (nk + 15) / 16);
      int warps = ((g4 + 7) & ~7) + static_cast<int>((nv + 15) / 16);
      if (warps > 512) warps = 512;
      const unsigned blk = 256u;
      const unsigned grid = static_cast<unsigned>((warps * 32u + blk - 1u) / blk);
      check(kuLaunchKernel(q4q6k_gemv3r_, grid, 1, 1, blk, 1, 1, 0, nullptr,
                           params, nullptr),
            "kuLaunchKernel q4q6k_gemv3r");
      return true;
    }
    if (tq == tk && tk == tv) {
      CUfunction f = tq == GGMLType::Q4_K ? q4k_gemv3r_ : q6k_gemv3r_;
      if (!f) return false;
      uint64_t warps = (nq + 15) / 16 + (nk + 15) / 16 + (nv + 15) / 16;
      if (warps > 512) warps = 512;
      if (warps == 0) warps = 1;
      const unsigned blk = (warps == 128) ? 512u : 256u;
      const unsigned grid = static_cast<unsigned>((warps * 32u + blk - 1u) / blk);
      check(kuLaunchKernel(f, grid, 1, 1, blk, 1, 1, 0, nullptr, params, nullptr),
            "kuLaunchKernel packed qkv gemv3r");
      return true;
    }
    return false;
  }

  bool dense_norm_fusion() const override {
    if (!norm_fusion_ || !amd_) return false;
    if (pack16_) return q4k_gemv_res16_ && q6k_gemv_res16_ && q4k_gate_silu_norm16_;
    return q4k_gemv_res_ && q6k_gemv_res_ && q4k_gemv3p_norm_ && q4k_gate_silu_norm_;
  }

  bool matvec_add_residual(GGMLType type, const void* w, const void* x,
                           void* res, uint64_t rows, uint64_t cols) override {
    if (!amd_ && type == GGMLType::NVFP4 && !nvfp4_rp_ &&
        nvfp4_gemv_add_res_ss_ &&
        w && x && res && rows > 0 && cols >= 256 && (cols % 256u) == 0 &&
        (rows & 3u) == 0 && rows <= 65536u * 4u && cols <= 65536u) {
      const size_t np = static_cast<size_t>(rows / 4u);
      CUdeviceptr sd = nv4_ss(np);
      if (!sd) return false;
      CUdeviceptr wd = dp(w), xd = dp(x), yd = dp(res);
      int rows_i = static_cast<int>(rows), cols_i = static_cast<int>(cols);
      void* params[] = {&wd, &xd, &yd, &sd, &rows_i, &cols_i};
      unsigned blk = 128u;
      if (rows <= 2048u && cols >= 2048u) blk = 256u;
      check(kuLaunchKernel(nvfp4_gemv_add_res_ss_, static_cast<unsigned>(np),
                           1, 1, blk, 1, 1, 0, nullptr, params, nullptr),
            "kuLaunchKernel nvfp4_gemv_add_res_ss");
      return true;
    }
    if (!amd_ || !w || !x || !res || rows == 0 || cols == 0)
      return false;
    CUfunction f = nullptr;
    const bool wide4 = ((cols / 256u) % 4u) == 0;
    if (pack16_) {
      if (type == GGMLType::Q4_K && q4k_gemv_res16_) f = q4k_gemv_res16_;
      else if (type == GGMLType::Q6_K && q6k_gemv_res16_) f = q6k_gemv_res16_;
    } else if (type == GGMLType::Q4_K && wide4 && q4k_gemv_res_wide_) {
      f = q4k_gemv_res_wide_;
    }
    if (!f) {
      if (type == GGMLType::Q4_K && q4k_gemv_res_) f = q4k_gemv_res_;
      else if (type == GGMLType::Q6_K)
        f = q6k_gemv_res_w32_ ? q6k_gemv_res_w32_ : q6k_gemv_res_;
    }
    if (!f) return false;
    CUdeviceptr wd = dp(w), xd = dp(x), rd = dp(res);
    int rows_i = static_cast<int>(rows), cols_i = static_cast<int>(cols);
    void* params[] = {&wd, &xd, &rd, &rows_i, &cols_i};
    unsigned blk = 64u;
    uint64_t blocks_per_sm = 16u;
    if (pack16_) { blk = 128u; blocks_per_sm = (type == GGMLType::Q4_K) ? 7u : 5u; }
    const uint64_t wpb = blk / 32u;
    const uint64_t max_blocks = static_cast<uint64_t>(sms_ > 0 ? sms_ : 40) * blocks_per_sm;
    const uint64_t max_warps = max_blocks * wpb;
    uint64_t warps = rows < max_warps ? rows : max_warps;
    if (rows > max_warps && (rows & 1u) == 0 && rows / 2u <= max_warps)
      warps = rows / 2u;
    if (warps == 0) warps = 1;
    const unsigned grid = static_cast<unsigned>((warps + wpb - 1u) / wpb);
    check(kuLaunchKernel(f, grid, 1, 1, blk, 1, 1, 0, nullptr, params, nullptr),
          "kuLaunchKernel q4k/q6k gemv res");
    return true;
  }

  bool matvec_qkv_norm(GGMLType type,
                       const void* w0, void* y0, uint64_t n0,
                       const void* w1, void* y1, uint64_t n1,
                       const void* w2, void* y2, uint64_t n2,
                       const void* x, const void* gamma, void* xn_out,
                       uint64_t cols, float eps) override {
    if (!amd_ || !q4k_gemv3p_norm_ || type != GGMLType::Q4_K ||
        !w0 || !w1 || !y0 || !y1 || !x || !gamma || n0 == 0 || n1 == 0 ||
        cols == 0 || cols > 2048 || (cols & 3u) != 0)
      return false;
    if (w2 && n2 > 0 && !y2)
      return false;
    CUdeviceptr W[3] = {dp(w0), dp(w1), w2 ? dp(w2) : 0};
    CUdeviceptr Y[3] = {dp(y0), dp(y1), (w2 && y2) ? dp(y2) : 0};
    int NN[3] = {static_cast<int>(n0), static_cast<int>(n1),
                 (w2 && y2) ? static_cast<int>(n2) : 0};
    CUdeviceptr xd = dp(x), gd = dp(gamma), xnd = xn_out ? dp(xn_out) : 0;
    int ki = static_cast<int>(cols);
    float eps_f = eps;
    void* params[] = {&W[0], &Y[0], &NN[0], &W[1], &Y[1], &NN[1],
                      &W[2], &Y[2], &NN[2], &xd, &gd, &xnd, &ki, &eps_f};
    uint64_t total = static_cast<uint64_t>(NN[0]) + NN[1] + NN[2];
    unsigned fblk = static_cast<unsigned>(fused_block_);
    unsigned grid;
    if (const char* g = std::getenv("KLLM_QKV3P_GEOM")) {
      (void)g;
      const uint64_t row_total = static_cast<uint64_t>(NN[0]) + NN[1] + NN[2];
      uint64_t warps = (row_total <= 2560u) ? 1280u : 1024u;
      if (warps > row_total) warps = row_total;
      if (warps == 0) warps = 1;
      fblk = 64u;
      grid = static_cast<unsigned>((warps + 1u) / 2u);
    } else {
      if (total > static_cast<uint64_t>(fused_warp_cap_))
        total = static_cast<uint64_t>(fused_warp_cap_);
      if (total == 0) total = 1;
      grid = static_cast<unsigned>((total * 32u + fblk - 1u) / fblk);
    }
    check(kuLaunchKernel(q4k_gemv3p_norm_, grid, 1, 1, fblk, 1, 1, 0, nullptr,
                         params, nullptr),
          "kuLaunchKernel q4k_gemv3p_norm");
    return true;
  }

  bool dense_gemv_fusion() const override {
    return !amd_ && qkv_an_ && qkv_an_2560_ && qkv46_an_ && qkv46_an_2560_ &&
           ffn_an_ && ffn_an_2560_ && rms_rope_qk_;
  }

  bool set_rope_table(const float* cs, uint64_t n) override {
    if (amd_ || !cs || n == 0) return false;
    rope_cs_ = alloc(n * sizeof(float));
    if (!rope_cs_) return false;
    copy_to_device(rope_cs_->data(), cs, n * sizeof(float));
    return true;
  }

  bool matvec_qkv_add_norm(
      const void* wq, void* yq, uint64_t nq,
      const void* wk, void* yk, uint64_t nk,
      const void* wv, void* yv, uint64_t nv,
      GGMLType tq, GGMLType tk, GGMLType tv,
      const float* res, const float* add, float* s, const float* gamma,
      uint64_t cols, float eps, uint32_t pos, uint32_t head_dim, bool rope) override {
    if (amd_ || !wq || !wk || !wv || !yq || !yk || !yv || !res || !add || !s || !gamma)
      return false;
    if (tq != GGMLType::Q4_K || tk != GGMLType::Q4_K ||
        (tv != GGMLType::Q4_K && tv != GGMLType::Q6_K))
      return false;
    if (nq == 0 || nk == 0 || nv == 0 || cols == 0 || cols > 2560 || (cols & 255u) != 0)
      return false;
    auto a16 = [](const void* p) {
      return (reinterpret_cast<uintptr_t>(p) & 15u) == 0;
    };
    if (!a16(res) || !a16(add) || !a16(s) || !a16(gamma) || !a16(yq) || !a16(yk) ||
        !a16(yv))
      return false;
    const bool v4 = tv == GGMLType::Q4_K;
    CUfunction f = v4 ? (cols > 2048 ? qkv_an_2560_ : qkv_an_)
                      : (cols > 2048 ? qkv46_an_2560_ : qkv46_an_);
    if (!f) return false;
    CUdeviceptr csd = 0;
    int hd_i = static_cast<int>(head_dim);
    if (rope) {
      if (!rope_cs_ || head_dim == 0 || (head_dim & 1u) != 0) return false;
      const uint64_t off = static_cast<uint64_t>(pos) * head_dim;
      if (off + head_dim > rope_cs_->size() / sizeof(float)) return false;
      csd = dp(rope_cs_->data()) + off * sizeof(float);
    }
    CUdeviceptr W[3] = {dp(wq), dp(wk), dp(wv)};
    CUdeviceptr Y[3] = {dp(yq), dp(yk), dp(yv)};
    int NN[3] = {static_cast<int>(nq), static_cast<int>(nk), static_cast<int>(nv)};
    CUdeviceptr resd = dp(res), addd = dp(add), sd = dp(s), gammad = dp(gamma);
    int ki = static_cast<int>(cols);
    float eps_f = eps;
    void* params[] = {&W[0], &Y[0], &NN[0], &W[1], &Y[1], &NN[1],
                      &W[2], &Y[2], &NN[2], &resd, &addd, &sd, &gammad,
                      &ki, &eps_f, &csd, &hd_i};
    int warps = 0;
    if (v4) {
      const int g = (NN[0] + 15) / 16 + (NN[1] + 15) / 16 + (NN[2] + 15) / 16;
      warps = g > 192 ? 192 : g;
    } else {
      const int g4 = (NN[0] + 15) / 16 + (NN[1] + 15) / 16;
      const int g2 = (NN[2] + 15) / 16;
      warps = ((g4 + 7) & ~7) + g2;
    }
    if (warps <= 0 || warps > 512) return false;
    unsigned blk = 256u;
    if (v4 && warps == 192) blk = 384u;
    const unsigned grid = static_cast<unsigned>((warps * 32 + blk - 1u) / blk);
    check(kuLaunchKernel(f, grid, 1, 1, blk, 1, 1, 0, nullptr, params, nullptr),
          "kuLaunchKernel qkv_an");
    return true;
  }

  bool matvec_ffn_add_norm_silu(
      const void* wg, const void* wu, float* h, uint64_t rows,
      const float* res, const float* add, float* s, const float* gamma,
      uint64_t cols, float eps, bool gelu) override {
    if (amd_ || !wg || !wu || !h || !res || !add || !s || !gamma)
      return false;
    if (rows == 0 || cols == 0 || cols > 2560 || (cols & 255u) != 0)
      return false;
    auto a16 = [](const void* p) {
      return (reinterpret_cast<uintptr_t>(p) & 15u) == 0;
    };
    if (!a16(wg) || !a16(wu) || !a16(h) || !a16(res) || !a16(add) || !a16(s) ||
        !a16(gamma))
      return false;
    CUfunction f = cols > 2048 ? ffn_an_2560_ : ffn_an_;
    if (!f) return false;
    CUdeviceptr wgd = dp(wg), wud = dp(wu), hd = dp(h);
    CUdeviceptr resd = dp(res), addd = dp(add), sd = dp(s), gammad = dp(gamma);
    int ni = static_cast<int>(rows), ki = static_cast<int>(cols);
    float eps_f = gelu ? (eps > 0 ? -eps : eps) : eps;
    void* params[] = {&wgd, &wud, &hd, &ni, &resd, &addd, &sd, &gammad,
                      &ki, &eps_f};
    const int ffg = (ni + 15) / 16;
    int warps = ffg > 192 ? 192 : ffg;
    int fblk = warps == 128 ? 512 : 256;
    if (warps == 192) fblk = 384;
    if (ffg >= 576 && ffg <= 1024) {
      warps = 160;
      fblk = 320;
    }
    if (warps <= 0) return false;
    const unsigned grid = static_cast<unsigned>((warps * 32 + fblk - 1) / fblk);
    check(kuLaunchKernel(f, grid, 1, 1, static_cast<unsigned>(fblk), 1, 1, 0,
                         nullptr, params, nullptr),
          "kuLaunchKernel ffn_an");
    return true;
  }

  bool matvec_gemma_ffn_pre_norm(
      const void* wg, const void* wu, float* h, uint64_t rows,
      const float* oproj, const float* xres, const float* post_gamma,
      float* out_res, const float* ffn_gamma, uint64_t cols, float eps,
      bool gelu) override {
    if (amd_ || !gemma_ffn_an_ || !wg || !wu || !h || !oproj || !xres ||
        !post_gamma || !out_res || !ffn_gamma)
      return false;
    if (rows == 0 || cols != 2560) return false;
    auto a16 = [](const void* p) {
      return (reinterpret_cast<uintptr_t>(p) & 15u) == 0;
    };
    if (!a16(wg) || !a16(wu) || !a16(h) || !a16(oproj) || !a16(xres) ||
        !a16(post_gamma) || !a16(out_res) || !a16(ffn_gamma))
      return false;
    CUdeviceptr wgd = dp(wg), wud = dp(wu), hd = dp(h);
    CUdeviceptr opd = dp(oproj), xrd = dp(xres), pgd = dp(post_gamma);
    CUdeviceptr ord = dp(out_res), fgd = dp(ffn_gamma);
    int ni = static_cast<int>(rows), ki = 2560;
    float eps_f = gelu ? (eps > 0 ? -eps : eps) : eps;
    void* params[] = {&wgd, &wud, &hd, &ni, &opd, &xrd, &pgd, &ord,
                      &fgd, &ki, &eps_f};
    const int ffg = (ni + 15) / 16;
    int warps = ffg > 192 ? 192 : ffg;
    int fblk = warps == 128 ? 512 : 256;
    if (warps == 192) fblk = 384;
    if (ffg >= 576 && ffg <= 1024) {
      warps = 160;
      fblk = 320;
    }
    if (warps <= 0) return false;
    const unsigned grid = static_cast<unsigned>((warps * 32 + fblk - 1) / fblk);
    check(kuLaunchKernel(gemma_ffn_an_, grid, 1, 1, static_cast<unsigned>(fblk),
                         1, 1, 0, nullptr, params, nullptr),
          "kuLaunchKernel gemma ffn an");
    return true;
  }

  bool matvec_gemma_ple_gate(
      const void* w, const float* down, const float* ffn_post,
      const float* proj_new, float* x_res, const float* ple_u, float* out,
      uint64_t rows, uint64_t cols, float eps) override {
    if (amd_ || !gemma_ple_gate_ || !w || !down || !ffn_post || !proj_new ||
        !x_res || !ple_u || !out)
      return false;
    if (rows != 256 || cols != 2560) return false;
    CUdeviceptr wd = dp(w), dd = dp(down), fpd = dp(ffn_post), pnd = dp(proj_new);
    CUdeviceptr xd = dp(x_res), pud = dp(ple_u), yd = dp(out);
    int ni = static_cast<int>(rows), ki = static_cast<int>(cols);
    float eps_f = eps;
    void* params[] = {&wd, &dd, &fpd, &pnd, &xd, &pud, &yd, &ni, &ki, &eps_f};
    check(kuLaunchKernel(gemma_ple_gate_, 16, 1, 1, 512, 1, 1, 0, nullptr,
                         params, nullptr),
          "kuLaunchKernel gemma ple gate");
    return true;
  }

  bool rms_rope_qk_fused(float* q, uint32_t rows_q, uint32_t heads_q,
                         const float* gq,
                         float* k, uint32_t rows_k, uint32_t heads_k,
                         const float* gk,
                         uint32_t cols, uint32_t pos, float base,
                         const float* ff, bool neox, float eps) override {
    if (amd_ || !rms_rope_qk_ || cols == 0 || (cols & 1u) != 0)
      return false;
    if (rows_q && (!q || !gq)) return false;
    if (rows_k && (!k || !gk)) return false;
    if (rows_q + rows_k == 0) return false;
    CUdeviceptr qd = dp(q), kd = dp(k), gqd = dp(gq), gkd = dp(gk), ffd = dp(ff);
    int rq = static_cast<int>(rows_q), hq = static_cast<int>(heads_q);
    int rk = static_cast<int>(rows_k), hk = static_cast<int>(heads_k);
    int cols_i = static_cast<int>(cols), pos_i = static_cast<int>(pos);
    float base_f = base, eps_f = eps;
    int neox_i = neox ? 1 : 0;
    void* params[] = {&qd, &gqd, &rq, &hq, &kd, &gkd, &rk, &hk,
                      &cols_i, &pos_i, &base_f, &ffd, &neox_i, &eps_f};
    const uint64_t half = cols / 2u;
    const unsigned blk = half >= 256 ? 256u : (half >= 128 ? 128u : 64u);
    check(kuLaunchKernel(rms_rope_qk_, static_cast<unsigned>(rows_q + rows_k),
                         1, 1, blk, 1, 1, 0, nullptr, params, nullptr),
          "kuLaunchKernel rms_rope_qk");
    return true;
  }

  bool rms_rope_qkv_fused(float* q, const float* gq,
                          float* k, const float* gk,
                          float* v, const float* gv,
                          uint32_t heads_q, uint32_t heads_k,
                          uint32_t cols, uint32_t pos, float base,
                          const float* ff, bool neox, float eps) override {
    if (amd_ || !rms_rope_qkv_ || cols == 0 || (cols & 1u) != 0 ||
        heads_q == 0 || heads_k == 0)
      return false;
    if (!q || !gq || !k || !gk || !v || !gv) return false;
    CUdeviceptr qd = dp(q), gqd = dp(gq), kd = dp(k), gkd = dp(gk);
    CUdeviceptr vd = dp(v), gvd = dp(gv), ffd = dp(ff);
    int hq = static_cast<int>(heads_q), hk = static_cast<int>(heads_k);
    int cols_i = static_cast<int>(cols), pos_i = static_cast<int>(pos);
    float base_f = base, eps_f = eps;
    int neox_i = neox ? 1 : 0;
    void* params[] = {&qd, &gqd, &kd, &gkd, &vd, &gvd, &hq, &hk,
                      &cols_i, &pos_i, &base_f, &ffd, &neox_i, &eps_f};
    const uint64_t half = cols / 2u;
    const unsigned blk = half >= 256 ? 256u : (half >= 128 ? 128u : 64u);
    check(kuLaunchKernel(rms_rope_qkv_, static_cast<unsigned>(heads_q + 2u * heads_k),
                         1, 1, blk, 1, 1, 0, nullptr, params, nullptr),
          "kuLaunchKernel rms_rope_qkv");
    return true;
  }

  bool matvec_f32_gelu(const void* w, const void* x, float* y,
                       const float* g, uint64_t rows, uint64_t cols) override {
    if (amd_ || !gemv_f32_gelu_ || !w || !x || !y || !g || rows == 0 || cols == 0)
      return false;
    CUdeviceptr wd = dp(w), xd = dp(x), yd = dp(y), gd = dp(g);
    int ni = static_cast<int>(rows), ki = static_cast<int>(cols);
    void* params[] = {&wd, &xd, &yd, &gd, &ni, &ki};
    uint64_t warps = rows < 384 ? rows : 384;
    if (warps == 0) warps = 1;
    const unsigned grid = static_cast<unsigned>((warps * 32 + 127) / 128);
    check(kuLaunchKernel(gemv_f32_gelu_, grid, 1, 1, 128, 1, 1, 0, nullptr, params,
                         nullptr),
          "kuLaunchKernel gemv_f32_gelu");
    return true;
  }

  bool row_dequant_q5k(const void* w, uint32_t row, float* out,
                       uint32_t k) override {
    if (amd_ || !q5k_row_fast_ || !w || !out || k == 0 || (k & 255u) != 0)
      return false;
    CUdeviceptr wd = dp(w), yd = dp(out);
    int row_i = static_cast<int>(row), k_i = static_cast<int>(k);
    void* params[] = {&wd, &yd, &row_i, &k_i};
    const unsigned grid = (static_cast<unsigned>(k) + 127u) / 128u;
    check(kuLaunchKernel(q5k_row_fast_, grid, 1, 1, 128, 1, 1, 0, nullptr,
                         params, nullptr),
          "kuLaunchKernel q5k_row_fast");
    return true;
  }

  bool add_rms_norm_to(const float* a, const float* b, float* s,
                       const float* gamma, float* y,
                       uint64_t n, float eps) override {
    if (amd_ || !add_rms_norm_ || !a || !b || !s || !gamma || !y || n == 0 ||
        (n & 3u) != 0)
      return false;
    CUdeviceptr ad = dp(a), bd = dp(b), sd = dp(s), gd = dp(gamma), yd = dp(y);
    int ni = static_cast<int>(n);
    float eps_f = eps;
    void* params[] = {&ad, &bd, &sd, &gd, &yd, &ni, &eps_f};
    check(kuLaunchKernel(add_rms_norm_, 1, 1, 1, 256, 1, 1, 0, nullptr, params, nullptr),
          "kuLaunchKernel add_rmsnorm sep");
    return true;
  }

  bool dense_qkv_rope_fusion() const override {
    return norm_fusion_ && amd_ &&
           (pack16_ ? (q4k_qkv_norm_rope16_ != nullptr)
                    : (q4k_qkv_norm_rope_ != nullptr));
  }

  bool set_kv_fp16(bool enable) override {
    kv_half_ = enable && amd_ && !pack16_ && q4k_qkv_norm_rope_ &&
               q4k_qkv_q6v_norm_rope_ && gqa_h64_;
    return kv_half_;
  }

  bool kv_fp16_enabled() const override { return kv_half_; }

  void set_rope_lut(const void* tab, uint32_t n_ctx, uint32_t hd) override {
    rope_lut_ = (tab && hd > 0 && hd <= 128u) ? dp(tab) : 0;
    rope_lut_nctx_ = static_cast<int>(n_ctx);
    rope_lut_hd_ = static_cast<int>(hd);
  }

  bool llama_persist_supported() const override {
    return false;
  }

  bool embed_row_q6k(const void* w, uint32_t row, float* out, uint32_t k) override {
    if (!w || !out || k == 0)
      return false;
    CUdeviceptr wd = dp(w), yd = dp(out);
    int row_i = static_cast<int>(row), k_i = static_cast<int>(k);
    void* params[] = {&wd, &yd, &row_i, &k_i};
    if (amd_) {
      CUfunction f = pack16_ ? q6k_row16_ : q6k_row_;
      if (!f) return false;
      const unsigned nb = (k + 255u) / 256u;
      const unsigned grid = (nb + 31u) / 32u;
      if (grid == 0) return false;
      check(kuLaunchKernel(f, grid, 1, 1, 32, 1, 1, 0, nullptr, params, nullptr),
            "kuLaunchKernel q6k_row");
      return true;
    }
    if (!q6k_rowr_) return false;
    const unsigned grid = (k + 127u) / 128u;
    check(kuLaunchKernel(q6k_rowr_, grid, 1, 1, 128, 1, 1, 0, nullptr, params, nullptr),
          "kuLaunchKernel q6k_rowr");
    return true;
  }

  bool embed_row_q6k_dev(const void* w, const int* row_dev, float* out,
                         uint32_t k) override {
    if (!amd_ || !w || !row_dev || !out || k == 0) return false;
    CUfunction f = pack16_ ? q6k_row_dev16_ : q6k_row_dev_;
    if (!f) return false;
    CUdeviceptr wd = dp(w), rd = dp(row_dev), yd = dp(out);
    int k_i = static_cast<int>(k);
    void* params[] = {&wd, &rd, &yd, &k_i};
    const unsigned nb = (k + 255u) / 256u;
    const unsigned grid = (nb + 31u) / 32u;
    if (grid == 0) return false;
    check(kuLaunchKernel(f, grid, 1, 1, 32, 1, 1, 0, nullptr, params, nullptr),
          "kuLaunchKernel q6k_row_dev");
    return true;
  }

  bool embed_row_nvfp4(const void* w, uint32_t row, float* out, uint32_t k) override {
    CUfunction f = nvfp4_rp_ ? nvfp4_embed_row_rp_ : nvfp4_embed_row_;
    if (!f || !w || !out || k == 0 || (k & 255u) != 0) return false;
    CUdeviceptr wd = dp(w), yd = dp(out);
    int row_i = static_cast<int>(row), k_i = static_cast<int>(k);
    void* params[] = {&wd, &yd, &row_i, &k_i};
    const unsigned grid = (k + 255u) / 256u;
    if (grid == 0) return false;
    check(kuLaunchKernel(f, grid, 1, 1, 256, 1, 1, 0, nullptr,
                         params, nullptr),
          "kuLaunchKernel nvfp4_embed_row");
    return true;
  }

  bool embed_row_nvfp4_dev(const void* w, const int* row_dev, float* out,
                           uint32_t k) override {
    CUfunction f = nvfp4_rp_ ? nvfp4_embed_row_dev_rp_ : nvfp4_embed_row_dev_;
    if (!f || !w || !row_dev || !out || k == 0 ||
        (k & 255u) != 0)
      return false;
    CUdeviceptr wd = dp(w), rd = dp(row_dev), yd = dp(out);
    int k_i = static_cast<int>(k);
    void* params[] = {&wd, &yd, &rd, &k_i};
    const unsigned grid = (k + 255u) / 256u;
    if (grid == 0) return false;
    check(kuLaunchKernel(f, grid, 1, 1, 256, 1, 1, 0, nullptr,
                         params, nullptr),
          "kuLaunchKernel nvfp4_embed_row_dev");
    return true;
  }

  bool repacks_weights() const override { return nvfp4_rp_; }

  void prepare_weight(void* data, GGMLType type, uint64_t rows, uint64_t cols,
                      size_t logical_bytes) override {
    (void)logical_bytes;
    if (!nvfp4_rp_ || type != GGMLType::NVFP4 || !nvfp4_repack_ || !data)
      return;
    if (rows == 0 || cols == 0 || cols > 8192 || (cols & 255u) != 0)
      return;
    CUdeviceptr wd = dp(data);
    int ni = static_cast<int>(rows), ki = static_cast<int>(cols);
    void* params[] = {&wd, &ni, &ki};
    check(kuLaunchKernel(nvfp4_repack_, static_cast<unsigned>(rows), 1, 1, 256,
                         1, 1, 0, nullptr, params, nullptr),
          "kuLaunchKernel nvfp4_repack");
  }

  bool supports_embed_type(GGMLType t) const override {
    if (t == GGMLType::NVFP4)
      return nvfp4_rp_ ? (nvfp4_embed_row_rp_ != nullptr &&
                          nvfp4_embed_row_dev_rp_ != nullptr)
                       : (nvfp4_embed_row_ != nullptr &&
                          nvfp4_embed_row_dev_ != nullptr);
    if (t == GGMLType::Q6_K)
      return amd_ && (pack16_ ? q6k_row_dev16_ != nullptr : q6k_row_dev_ != nullptr);
    return false;
  }

  bool supports_device_embed() const override {
    if (!amd_) return supports_embed_type(GGMLType::NVFP4) &&
                         argmax_ != nullptr && !std::getenv("KLLM_NO_NVFP4_EMBED");
    return (pack16_ ? q6k_row_dev16_ != nullptr : q6k_row_dev_ != nullptr) &&
           argmax_ != nullptr;
  }

  bool llama_fused_supported() const override {
    return amd_ && std::getenv("KLLM_FUSED_LLAMA") && llama_qkv_attn_ &&
           llama_back_ && llama_o_gate_ && llama_forward_;
  }

  bool qkv_rope_from_xn(
      const void* w0, void* y0, uint64_t n0,
      const void* w1, void* y1, uint64_t n1,
      const void* w2, void* y2, uint64_t n2,
      const float* xn, uint64_t k, uint32_t pos, float base,
      const float* ff, uint32_t hd) override {
    if (!amd_ || !q4k_qkv_rope_x_ || !w0 || !w1 || !y0 || !y1 || !xn)
      return false;
    const int n2i = static_cast<int>(n2);
    if (w2 && n2i > 0 && (!y2 || (n2i & 1))) return false;
    if (!w2 && n2i != 0) return false;
    CUdeviceptr W[3] = {dp(w0), dp(w1), w2 ? dp(w2) : 0};
    CUdeviceptr Y[3] = {dp(y0), dp(y1), (w2 && y2) ? dp(y2) : 0};
    int NN[3] = {static_cast<int>(n0), static_cast<int>(n1),
                 (w2 && y2) ? n2i : 0};
    CUdeviceptr XN = dp(xn), Ff = dp(ff);
    int Ki = static_cast<int>(k), Pos = static_cast<int>(pos);
    float Base = base;
    int Hd = static_cast<int>(hd);
    void* params[] = {&W[0], &Y[0], &NN[0], &W[1], &Y[1], &NN[1],
                      &W[2], &Y[2], &NN[2], &XN, &Ki, &Pos, &Base,
                      &Ff, &Hd};
    uint64_t p2 = 0, vrows = 0;
    if (NN[2] > 0) p2 = (static_cast<uint64_t>(NN[2]) + 1) / 2;
    else if (NN[2] < 0) vrows = static_cast<uint64_t>(-NN[2]);
    const uint64_t total = (static_cast<uint64_t>(NN[0]) + 1) / 2 +
                           (static_cast<uint64_t>(NN[1]) + 1) / 2 + p2 + vrows;
    if (total == 0) return false;
    unsigned fblk = 256u, grid;
    if (total == 1280u || total == 1536u) {
      fblk = 128u;
      grid = (total == 1280u) ? 160u : 192u;
    } else {
      const uint64_t need_grid = (total + 7u) / 8u;
      const uint64_t max_grid = static_cast<uint64_t>(sms_ > 0 ? sms_ : 40) * 4u;
      grid = static_cast<unsigned>(need_grid < max_grid ? need_grid : max_grid);
    }
    check(kuLaunchKernel(q4k_qkv_rope_x_, grid, 1, 1, fblk, 1, 1, 0, nullptr,
                         params, nullptr),
          "kuLaunchKernel q4k_qkv_rope_x");
    return true;
  }

  bool gate_silu_from_xn(const void* wg, const void* wu, float* h,
                         uint64_t n, const float* xn, uint64_t k) override {
    if (!amd_ || !q4k_gate_silu_x_ || !wg || !wu || !h || !xn || n == 0 || k == 0)
      return false;
    CUdeviceptr Wg = dp(wg), Wu = dp(wu), Hh = dp(h), Xd = dp(xn);
    int ni = static_cast<int>(n), ki = static_cast<int>(k);
    void* params[] = {&Wg, &Wu, &Hh, &ni, &Xd, &ki};
    const unsigned fblk = 256u;
    const uint64_t need_grid = (n + 7u) / 8u;
    const uint64_t max_grid = static_cast<uint64_t>(sms_ > 0 ? sms_ : 40) * 4u;
    const unsigned grid = static_cast<unsigned>(need_grid < max_grid ? need_grid : max_grid);
    check(kuLaunchKernel(q4k_gate_silu_x_, grid, 1, 1, fblk, 1, 1, 0, nullptr,
                         params, nullptr),
          "kuLaunchKernel q4k_gate_silu_x");
    return true;
  }

  bool llama_fused_o_gate(
      const void* wo, const float* attn, float* x,
      const float* ffn_gamma, const void* wg, const void* wu,
      float* h, float eps) override {
    if (!llama_fused_supported() || !wo || !attn || !x || !ffn_gamma ||
        !wg || !wu || !h)
      return false;
    if (!bar_buf_) {
      bar_buf_ = alloc(16384 * sizeof(uint32_t));
      std::vector<uint32_t> z(16384, 0);
      copy_host_visible(bar_buf_->data(), z.data(), z.size() * sizeof(uint32_t));
      bar_seq_ = 0;
    }
    unsigned grid = static_cast<unsigned>((sms_ > 0 ? sms_ : 40) * 3);
    unsigned oblk = 256u;
    if (const char* oc = std::getenv("KLLM_OG_CFG")) {
      if (oc[0] == 'A') { grid = static_cast<unsigned>(sms_ > 0 ? sms_ : 40); oblk = 1024u; }
      else if (oc[0] == 'B') { grid = static_cast<unsigned>((sms_ > 0 ? sms_ : 40) * 2); oblk = 512u; }
      else if (oc[0] == 'D') { grid = static_cast<unsigned>((sms_ > 0 ? sms_ : 40) * 4); oblk = 256u; }
      else if (oc[0] == 'E') { grid = static_cast<unsigned>((sms_ > 0 ? sms_ : 40) * 7); oblk = 128u; }
    }
    if (grid > 250u) return false;
    CUdeviceptr Wo = dp(wo), Ad = dp(attn), Xd = dp(x), Gd = dp(ffn_gamma);
    CUdeviceptr Wg = dp(wg), Wu = dp(wu), Hh = dp(h);
    CUdeviceptr Bd = dp(bar_buf_->data());
    float Eps = eps;
    int Gen = std::getenv("KLLM_OG_NOBAR") ? 0 : static_cast<int>(++bar_seq_);
    void* params[] = {&Wo, &Ad, &Xd, &Gd, &Wg, &Wu, &Hh, &Eps, &Bd, &Gen};
    check(kuLaunchKernel(llama_o_gate_, grid, 1, 1, oblk, 1, 1, 0, nullptr,
                         params, nullptr),
          "kuLaunchKernel llama_o_gate");
    return true;
  }

  bool llama_qkv_norm_rope_v(
      const void* wq, void* q, const void* wk, void* kc,
      const void* wv, void* vc, bool v_q6,
      const float* x, const float* gamma,
      float eps, uint32_t pos, float base, const float* ff) override {
    if (!amd_ || !llama_qkv_v_) return false;
    CUdeviceptr Wq = dp(wq), Qd = dp(q), Wk = dp(wk), Kc = dp(kc);
    CUdeviceptr Wv = dp(wv), Vc = dp(vc), Xd = dp(x), Gd = dp(gamma);
    CUdeviceptr Ff = dp(ff);
    int Vq6 = v_q6 ? 1 : 0;
    float Eps = eps;
    int Pos = static_cast<int>(pos);
    float Base = base;
    void* params[] = {&Wq, &Qd, &Wk, &Kc, &Wv, &Vc, &Vq6,
                      &Xd, &Gd, &Eps, &Pos, &Base, &Ff};
    check(kuLaunchKernel(llama_qkv_v_, 200, 1, 1, 128, 1, 1, 0, nullptr,
                         params, nullptr),
          "kuLaunchKernel llama_qkv_v");
    return true;
  }

  bool llama_fused_qkv_attn(
      const void* wq, void* q, uint64_t nq,
      const void* wk, void* kc, uint64_t nk,
      const void* wv, void* vc, uint64_t nv, bool v_q6,
      const float* x, const float* gamma, float* attn,
      uint32_t pos, uint32_t heads, uint32_t kv_heads, uint32_t hd,
      uint64_t cols, float eps, float base, const float* ff) override {
    (void)nq; (void)nk; (void)nv; (void)heads; (void)kv_heads; (void)hd; (void)cols;
    if (!llama_fused_supported() || !wq || !wk || !wv || !q || !kc || !vc)
      return false;
    if (!bar_buf_) {
      bar_buf_ = alloc(8192 * sizeof(uint32_t));
      std::vector<uint32_t> z(8192, 0);
      copy_host_visible(bar_buf_->data(), z.data(), z.size() * sizeof(uint32_t));
      bar_seq_ = 0;
    }
    const unsigned grid = static_cast<unsigned>((sms_ > 0 ? sms_ : 40) * 2);
    if (grid > 250u) return false;
    CUdeviceptr Wq = dp(wq), Qd = dp(q), Wk = dp(wk), Kc = dp(kc);
    CUdeviceptr Wv = dp(wv), Vc = dp(vc), Xd = dp(x), Gd = dp(gamma);
    CUdeviceptr Ad = dp(attn), Ff = dp(ff);
    CUdeviceptr Bd = dp(bar_buf_->data());
    int Vq6 = v_q6 ? 1 : 0;
    int Pos = static_cast<int>(pos);
    float Eps = eps, Base = base;
    uint32_t gen = ++bar_seq_;
    int Gen = static_cast<int>(gen);
    void* params[] = {&Wq, &Qd, &Wk, &Kc, &Wv, &Vc, &Vq6,
                      &Xd, &Gd, &Ad, &Eps, &Pos, &Base, &Ff, &Bd, &Gen};
    check(kuLaunchKernel(llama_qkv_attn_, grid, 1, 1, 512, 1, 1, 0, nullptr,
                         params, nullptr),
          "kuLaunchKernel llama_qkv_attn");
    return true;
  }


  bool llama_fused_back(
      const void* wo, uint64_t no, const float* attn, float* x,
      const float* ffn_gamma,
      const void* wg, const void* wu, uint64_t nff, float* h,
      const void* wd, uint64_t nd, bool down_q6,
      uint64_t k, uint64_t kdown, float eps) override {
    (void)no; (void)nff; (void)nd; (void)k; (void)kdown;
    if ((!llama_fused_supported() && !std::getenv("KLLM_FUSED_BACK")) ||
        !wo || !wg || !wu || !wd)
      return false;
    if (!bar_buf_) {
      bar_buf_ = alloc(8192 * sizeof(uint32_t));
      std::vector<uint32_t> z(8192, 0);
      copy_host_visible(bar_buf_->data(), z.data(), z.size() * sizeof(uint32_t));
      bar_seq_ = 0;
    }
    const unsigned grid = static_cast<unsigned>((sms_ > 0 ? sms_ : 40) * 2);
    if (grid > 250u) return false;
    CUdeviceptr Wo = dp(wo), Ad = dp(attn), Xd = dp(x), Gd = dp(ffn_gamma);
    CUdeviceptr Wg = dp(wg), Wu = dp(wu), Hh = dp(h), Wd = dp(wd);
    CUdeviceptr Bd = dp(bar_buf_->data());
    int Down6 = down_q6 ? 1 : 0;
    float Eps = eps;
    uint32_t gen = bar_seq_ + 1;
    bar_seq_ += 2;
    int Gen = static_cast<int>(gen);
    void* params[] = {&Wo, &Ad, &Xd, &Gd, &Wg, &Wu, &Hh,
                      &Wd, &Down6, &Eps, &Bd, &Gen};
    check(kuLaunchKernel(llama_back_, grid, 1, 1, 512, 1, 1, 0, nullptr,
                         params, nullptr),
          "kuLaunchKernel llama_back");
    return true;
  }

  bool llama_persist_step(const void* desc, uint32_t pos, float eps,
                          float rope_base, uint32_t gen0) override {
    if (!amd_ || !llama_forward_) return false;
    CUdeviceptr dd = dp(desc);
    int pos_i = static_cast<int>(pos);
    float eps_f = eps;
    float base_f = rope_base;
    int gen_i = static_cast<int>(gen0);
    void* params[] = {&dd, &pos_i, &eps_f, &base_f, &gen_i};
    check(kuLaunchKernel(llama_forward_, 40, 1, 1, 512, 1, 1, 0, nullptr, params,
                         nullptr),
          "kuLaunchKernel llama_forward");
    return true;
  }

  bool matvec_qkv_norm_rope(GGMLType type,
                            const void* w0, void* y0, uint64_t n0,
                            const void* w1, void* y1, uint64_t n1,
                            const void* w2, void* y2, uint64_t n2,
                            const void* x, const void* gamma, void* xn_out,
                            uint64_t cols, float eps, uint32_t pos,
                            float base, const float* ff, uint32_t hd) override {
    if (!amd_ && type == GGMLType::NVFP4 && !kv_half_ && w0 && w1 && w2 &&
        y0 && y1 && y2 && x && !ff && n0 > 0 && n1 > 0 && n2 > 0 &&
        (n0 % 4u) == 0 && (n1 % 4u) == 0 && (n2 % 4u) == 0 &&
        cols >= 256 && (cols % 256u) == 0 && cols <= 65536u &&
        hd > 0 && (hd & 3u) == 0) {
      CUdeviceptr W[3] = {dp(w0), dp(w1), dp(w2)};
      CUdeviceptr Y[3] = {dp(y0), dp(y1), dp(y2)};
      int NN[3] = {static_cast<int>(n0), static_cast<int>(n1),
                   static_cast<int>(n2)};
      CUdeviceptr xd = dp(x);
      int ki = static_cast<int>(cols), pos_i = static_cast<int>(pos);
      int hd_i = static_cast<int>(hd);
      const int64_t tot = (int64_t)n0 + (int64_t)n1 + (int64_t)n2;
      const unsigned grid = static_cast<unsigned>(tot / 4);
      CUfunction qro = nvfp4_rp_ ? nvfp4_qkv_rope_rp_
                     : (nvfp4_qkv_rope_b_ ? nvfp4_qkv_rope_b_ : nvfp4_qkv_rope_);
      if (!gamma && qro && rope_lut_ &&
          rope_lut_hd_ == hd_i && pos_i < rope_lut_nctx_) {
        CUdeviceptr rd = rope_lut_;
        void* params[] = {&W[0], &Y[0], &NN[0], &W[1], &Y[1], &NN[1],
                          &W[2], &Y[2], &NN[2], &xd, &rd, &pos_i, &hd_i, &ki};
        check(kuLaunchKernel(qro, grid, 1, 1, 128, 1, 1, 0,
                             nullptr, params, nullptr),
              "kuLaunchKernel nvfp4_qkv_rope");
        return true;
      }
      if (gamma && !nvfp4_rp_ && nvfp4_qkv_norm_rope_) {
        const size_t np = static_cast<size_t>(cols / 4u);
        CUdeviceptr sd = nv4_ss(np);
        if (sd) {
          CUdeviceptr gd = dp(gamma);
          float eps_f = eps, base_f = base;
          void* params[] = {&W[0], &Y[0], &NN[0], &W[1], &Y[1], &NN[1],
                            &W[2], &Y[2], &NN[2], &xd, &gd, &eps_f,
                            &pos_i, &base_f, &hd_i, &ki, &sd};
          check(kuLaunchKernel(nvfp4_qkv_norm_rope_, grid, 1, 1, 128, 1, 1, 0,
                               nullptr, params, nullptr),
                "kuLaunchKernel nvfp4_qkv_norm_rope");
          return true;
        }
      }
    }
    const int n2i = static_cast<int>(n2);
    CUfunction qf;
    if (pack16_) qf = q4k_qkv_norm_rope16_;
    else if (n2i < 0) qf = q4k_qkv_q6v_norm_rope_;
    else qf = q4k_qkv_norm_rope_;
    if (!amd_ || !qf || type != GGMLType::Q4_K ||
        !w0 || !w1 || !y0 || !y1 || !x || !gamma || n0 == 0 || n1 == 0 ||
        cols == 0 || cols > 2048 || (cols & 3u) != 0 || (n0 & 1u) || (n1 & 1u))
      return false;
    if (w2 && n2i > 0 && (!y2 || (n2i & 1)))
      return false;
    if (n2i < 0 && (!w2 || !y2 || ((-n2i) & 1)))
      return false;
    CUdeviceptr W[3] = {dp(w0), dp(w1), w2 ? dp(w2) : 0};
    CUdeviceptr Y[3] = {dp(y0), dp(y1), (w2 && y2) ? dp(y2) : 0};
    int NN[3] = {static_cast<int>(n0), static_cast<int>(n1),
                 (w2 && y2) ? n2i : 0};
    CUdeviceptr xd = dp(x), gd = dp(gamma), xnd = xn_out ? dp(xn_out) : 0;
    CUdeviceptr ffd = dp(ff);
    int ki = static_cast<int>(cols);
    float eps_f = eps;
    int pos_i = static_cast<int>(pos);
    float base_f = base;
    int hd_i = static_cast<int>(hd);
    int kh = kv_half_ ? 1 : 0;
    CUdeviceptr rd = (rope_lut_ && rope_lut_hd_ == hd_i &&
                      pos_i < rope_lut_nctx_) ? rope_lut_ : 0;
    CUdeviceptr csd = 0;
    bool use_cs = false;
    if (!kv_half_ && std::getenv("KLLM_ROPE_CS") && q4k_qkv_norm_rope_cs_ && rope_prep_ &&
        hd <= 128u) {
      if (!ropecs_buf_) ropecs_buf_ = alloc(128u * sizeof(float));
      if (ropecs_buf_) {
        csd = dp(ropecs_buf_->data());
        if (rope_cs_pos_ != pos_i || rope_cs_ff_ != ff) {
          void* pp[] = {&ffd, &csd, &pos_i, &base_f, &hd_i};
          check(kuLaunchKernel(rope_prep_, 1, 1, 1, 32, 1, 1, 0, nullptr,
                               pp, nullptr),
                "kuLaunchKernel rope_prep");
          rope_cs_pos_ = pos_i;
          rope_cs_ff_ = ff;
        }
        use_cs = true;
      }
    }
    void* params19[] = {&W[0], &Y[0], &NN[0], &W[1], &Y[1], &NN[1],
                        &W[2], &Y[2], &NN[2], &xd, &gd, &xnd, &ki, &eps_f,
                        &pos_i, &base_f, &ffd, &hd_i, &kh, &rd};
    void* params18[] = {&W[0], &Y[0], &NN[0], &W[1], &Y[1], &NN[1],
                        &W[2], &Y[2], &NN[2], &xd, &gd, &xnd, &ki, &eps_f,
                        &pos_i, &base_f, &ffd, &hd_i};
    void* params_cs[] = {&W[0], &Y[0], &NN[0], &W[1], &Y[1], &NN[1],
                         &W[2], &Y[2], &NN[2], &xd, &gd, &xnd, &ki, &eps_f,
                         &pos_i, &base_f, &ffd, &hd_i, &csd};
    const uint64_t p2 = NN[2] > 0 ? (static_cast<uint64_t>(NN[2]) + 1) / 2 : 0;
    const uint64_t total = (static_cast<uint64_t>(NN[0]) + 1) / 2 +
                           (static_cast<uint64_t>(NN[1]) + 1) / 2 + p2;
    if (total == 0) return false;
    unsigned fblk = 256u;
    const uint64_t need_grid = (total + 7u) / 8u;
    const uint64_t max_grid = static_cast<uint64_t>(sms_ > 0 ? sms_ : 40) * 3u;
    unsigned grid = static_cast<unsigned>(need_grid < max_grid ? need_grid : max_grid);
    if (const char* qc = std::getenv("KLLM_QKV_CFG")) {
      if (qc[0] == '1') { fblk = 128u; grid = (total <= 1280u) ? 160u : 192u; }
      else if (qc[0] == '2') { fblk = 128u; grid = 200u; }
      else if (qc[0] == '3') { fblk = 128u; grid = 280u; }
      else if (qc[0] == '5') { fblk = 256u; grid = 80u; }
      else if (qc[0] == '6') { fblk = 256u; grid = (total <= 1280u) ? 160u : 192u; }
      else if (qc[0] == '7') { fblk = 256u; grid = 160u; }
      else if (qc[0] == '8') {
        fblk = 256u;
        grid = (total <= 1280u || NN[2] > 0) ? 160u : 120u;
      } else if (qc[0] == '9') {
        if (NN[2] < 0) { fblk = 128u; grid = 280u; }
        else { fblk = 256u; grid = (total <= 1280u) ? 160u : 160u; }
      } else if (qc[0] == 'A') {
        if (NN[2] < 0) { fblk = 128u; grid = 240u; }
        else { fblk = 256u; grid = 160u; }
      } else if (qc[0] == 'B') {
        if (NN[2] < 0) { fblk = 128u; grid = 200u; }
        else { fblk = 256u; grid = 160u; }
      } else if (qc[0] == 'C') {
        fblk = 256u; grid = 120u;
      } else if (qc[0] == 'D') {
        fblk = 256u; grid = 100u;
      } else if (qc[0] == 'E') {
        fblk = 256u;
        grid = static_cast<unsigned>((total / 2u + 7u) / 8u);
        if (grid == 0) grid = 1;
      } else if (qc[0] == 'F') {
        fblk = 128u; grid = 240u;
      }
    }
    CUfunction qlaunch = (use_cs && !pack16_) ? q4k_qkv_norm_rope_cs_ : qf;
    void** plist = (use_cs && !pack16_) ? params_cs
                    : (pack16_ ? params18 : params19);
    check(kuLaunchKernel(qlaunch, grid, 1, 1, fblk, 1, 1, 0, nullptr,
                         plist, nullptr),
          "kuLaunchKernel q4k_qkv_norm_rope");
    return true;
  }

  bool matvec_gate_2phase(const void* wg, const void* wu, void* gatef,
                            void* h, uint64_t rows, const void* x,
                            uint64_t cols) override {
    if (!amd_ || !q4k_gate_2phase_ || !wg || !wu || !gatef || !h || !x ||
        rows == 0 || cols == 0 || cols > 2048 || (cols & 3u) != 0)
      return false;
    CUdeviceptr wgd = dp(wg), wud = dp(wu), gfd = dp(gatef), hd = dp(h), xd = dp(x);
    int rows_i = static_cast<int>(rows), cols_i = static_cast<int>(cols);
    void* params[] = {&wgd, &wud, &gfd, &hd, &rows_i, &xd, &cols_i};
    const uint64_t max_warps = static_cast<uint64_t>(sms_ > 0 ? sms_ : 40) * 28u;
    uint64_t warps = rows < max_warps ? rows : max_warps;
    if (warps == 0) warps = 1;
    const unsigned grid = static_cast<unsigned>((warps + 3u) / 4u);
    check(kuLaunchKernel(q4k_gate_2phase_, grid, 1, 1, 128, 1, 1, 0, nullptr,
                         params, nullptr),
          "kuLaunchKernel q4k_gate_2phase");
    return true;
  }

  bool matvec_gate_seq(const void* wg, const void* wu, void* h, uint64_t rows,
                         const void* x, uint64_t cols) override {
    if (!amd_ || !q4k_gate_seq_ || !wg || !wu || !h || !x || rows == 0 ||
        cols == 0 || cols > 2048 || (cols & 3u) != 0)
      return false;
    CUdeviceptr wgd = dp(wg), wud = dp(wu), hd = dp(h), xd = dp(x);
    int rows_i = static_cast<int>(rows), cols_i = static_cast<int>(cols);
    void* params[] = {&wgd, &wud, &hd, &rows_i, &xd, &cols_i};
    unsigned blk = 128u;
    uint64_t bps = 7u;
    if (const char* g = std::getenv("KLLM_Q4M_CFG")) {
      if (g[0] == 'A') { blk = 64u; bps = 13u; }
      else if (g[0] == 'B') { blk = 64u; bps = 14u; }
      else if (g[0] == 'C') { blk = 64u; bps = 12u; }
      else if (g[0] == 'D') { blk = 128u; bps = 8u; }
    }
    const uint64_t wpb = blk / 32u;
    const uint64_t max_blocks = static_cast<uint64_t>(sms_ > 0 ? sms_ : 40) * bps;
    uint64_t warps = rows < max_blocks * wpb ? rows : max_blocks * wpb;
    if (warps == 0) warps = 1;
    const unsigned grid = static_cast<unsigned>((warps + wpb - 1u) / wpb);
    check(kuLaunchKernel(q4k_gate_seq_, grid, 1, 1, blk, 1, 1, 0, nullptr,
                         params, nullptr),
          "kuLaunchKernel q4k_gate_seq");
    return true;
  }

  bool matvec_gate_seq_norm(const void* wg, const void* wu, void* h,
                             uint64_t rows, const void* x, const void* gamma,
                             uint64_t cols, float eps) override {
    if (!amd_ || !q4k_gate_seq_norm_ || !wg || !wu || !h || !x || !gamma ||
        rows == 0 || cols == 0 || cols > 2048 || (cols & 3u) != 0)
      return false;
    CUdeviceptr wgd = dp(wg), wud = dp(wu), hd = dp(h), xd = dp(x), gd = dp(gamma);
    int rows_i = static_cast<int>(rows), cols_i = static_cast<int>(cols);
    float eps_f = eps;
    void* params[] = {&wgd, &wud, &hd, &rows_i, &xd, &gd, &cols_i, &eps_f};
    const uint64_t max_warps = static_cast<uint64_t>(sms_ > 0 ? sms_ : 40) * 28u;
    uint64_t warps = rows < max_warps ? rows : max_warps;
    if (warps == 0) warps = 1;
    const unsigned grid = static_cast<unsigned>((warps + 3u) / 4u);
    check(kuLaunchKernel(q4k_gate_seq_norm_, grid, 1, 1, 128, 1, 1, 0, nullptr,
                         params, nullptr),
          "kuLaunchKernel q4k_gate_seq_norm");
    return true;
  }

  bool matvec_norm_gate(const void* w, void* y, uint64_t rows, const void* x,
                        const void* gamma, void* xn_out, uint64_t cols,
                        float eps) override {
    if (!amd_ || !q4k_gemv_norm_ || !w || !y || !x || !gamma || rows == 0 ||
        cols == 0 || cols > 2048 || (cols & 3u) != 0)
      return false;
    CUdeviceptr wd = dp(w), yd = dp(y), xd = dp(x), gd = dp(gamma);
    CUdeviceptr xnd = xn_out ? dp(xn_out) : 0;
    int rows_i = static_cast<int>(rows), cols_i = static_cast<int>(cols);
    float eps_f = eps;
    void* params[] = {&wd, &yd, &rows_i, &xd, &gd, &xnd, &cols_i, &eps_f};
    unsigned blk = 128u;
    uint64_t bps = 7u;
    if (const char* g = std::getenv("KLLM_Q4M_CFG")) {
      if (g[0] == 'A') { blk = 64u; bps = 13u; }
      else if (g[0] == 'B') { blk = 64u; bps = 14u; }
      else if (g[0] == 'C') { blk = 64u; bps = 12u; }
      else if (g[0] == 'D') { blk = 128u; bps = 8u; }
    }
    const uint64_t wpb = blk / 32u;
    const uint64_t max_blocks = static_cast<uint64_t>(sms_ > 0 ? sms_ : 40) * bps;
    uint64_t warps = rows < max_blocks * wpb ? rows : max_blocks * wpb;
    if (warps == 0) warps = 1;
    const unsigned grid = static_cast<unsigned>((warps + wpb - 1u) / wpb);
    check(kuLaunchKernel(q4k_gemv_norm_, grid, 1, 1, blk, 1, 1, 0, nullptr,
                         params, nullptr),
          "kuLaunchKernel q4k_gemv_norm");
    return true;
  }

  bool matvec_gate_up_silu(const void* wu, const void* gate, void* h, uint64_t rows,
                           const void* x, uint64_t cols) override {
    CUfunction f = q4k_gemv_silu_g_ ? q4k_gemv_silu_g_ : q4k_gemv_silu_;
    if (!amd_ || !f || !wu || !gate || !h || !x || rows == 0 ||
        cols == 0 || cols > 2048 || (cols & 3u) != 0)
      return false;
    CUdeviceptr wd = dp(wu), gd = dp(gate), hd = dp(h), xd = dp(x);
    int rows_i = static_cast<int>(rows), cols_i = static_cast<int>(cols);
    void* params[] = {&wd, &gd, &hd, &rows_i, &xd, &cols_i};
    unsigned blk = 128u;
    uint64_t bps = 7u;
    if (const char* g = std::getenv("KLLM_Q4M_CFG")) {
      if (g[0] == 'A') { blk = 64u; bps = 13u; }
      else if (g[0] == 'B') { blk = 64u; bps = 14u; }
      else if (g[0] == 'C') { blk = 64u; bps = 12u; }
      else if (g[0] == 'D') { blk = 128u; bps = 8u; }
    }
    const uint64_t wpb = blk / 32u;
    const uint64_t max_blocks = static_cast<uint64_t>(sms_ > 0 ? sms_ : 40) * bps;
    uint64_t warps = rows < max_blocks * wpb ? rows : max_blocks * wpb;
    if (warps == 0) warps = 1;
    const unsigned grid = static_cast<unsigned>((warps + wpb - 1u) / wpb);
    check(kuLaunchKernel(f, grid, 1, 1, blk, 1, 1, 0, nullptr,
                         params, nullptr),
          "kuLaunchKernel q4k_gemv_silu");
    return true;
  }

  bool matvec_gate_down_fused(const void* wg, const void* wu,
                              const void* wd, bool down_q6,
                              void* h, void* x, const void* gamma,
                              uint64_t cols, uint64_t rows, float eps) override {
    if (!amd_ || !gate_down_fuse_ || !wg || !wu || !wd || !h || !x ||
        !gamma || cols == 0 || rows == 0 || cols > 2048 ||
        (cols % 256u) != 0 || (rows % 256u) != 0)
      return false;
    if (!bar_buf_) {
      bar_buf_ = alloc(16384 * sizeof(uint32_t));
      if (!bar_buf_) return false;
      std::vector<uint32_t> z(16384, 0);
      copy_host_visible(bar_buf_->data(), z.data(), z.size() * sizeof(uint32_t));
      bar_seq_ = 0;
    }
    unsigned grid = static_cast<unsigned>(sms_ > 0 ? sms_ : 40) * 4u;
    if (grid * 32u > 16384u) return false;
    CUdeviceptr wgd = dp(wg), wud = dp(wu), wdd = dp(wd);
    CUdeviceptr hd = dp(h), xd = dp(x), gd = dp(gamma);
    CUdeviceptr bd = dp(bar_buf_->data());
    int d6 = down_q6 ? 1 : 0;
    int ei = static_cast<int>(cols), nff = static_cast<int>(rows);
    float eps_f = eps;
    int gen = static_cast<int>(++bar_seq_);
    void* params[] = {&wgd, &wud, &wdd, &d6, &hd, &xd, &gd, &ei, &nff,
                      &eps_f, &bd, &gen};
    check(kuLaunchKernel(gate_down_fuse_, grid, 1, 1, 256, 1, 1, 0, nullptr,
                         params, nullptr),
          "kuLaunchKernel q4k_gate_down");
    return true;
  }

  bool matvec_gate_silu_norm(GGMLType type, const void* wg, const void* wu,
                             void* h, uint64_t rows, const void* x,
                             const void* gamma, uint64_t cols, float eps) override {
    if (!amd_ && type == GGMLType::NVFP4 && !nvfp4_rp_ &&
        nvfp4_gate_silu_norm_k_ &&
        wg && wu && h && x && gamma && rows > 0 && cols >= 256 &&
        (cols % 256u) == 0 && (rows & 3u) == 0 && rows <= 65536u * 4u &&
        cols <= 65536u) {
      const size_t np = static_cast<size_t>(cols / 4u);
      CUdeviceptr sd = nv4_ss(np);
      if (!sd) return false;
      CUdeviceptr wgd = dp(wg), wud = dp(wu), hd = dp(h), xd = dp(x);
      CUdeviceptr gd = dp(gamma);
      int rows_i = static_cast<int>(rows), cols_i = static_cast<int>(cols);
      float eps_f = eps;
      void* params[] = {&wgd, &wud, &hd, &rows_i, &xd, &gd, &eps_f, &sd,
                        &cols_i};
      check(kuLaunchKernel(nvfp4_gate_silu_norm_k_,
                           static_cast<unsigned>(rows / 4u), 1, 1, 128, 1, 1,
                           0, nullptr, params, nullptr),
            "kuLaunchKernel nvfp4_gate_silu_norm");
      return true;
    }
    CUfunction gf = pack16_ ? q4k_gate_silu_norm16_ : q4k_gate_silu_norm_;
    if (!pack16_ && q4k_gate_silu_norm_wide_ &&
        (((cols / 256u) % 4u) == 0))
      gf = q4k_gate_silu_norm_wide_;
    if (!amd_ || !gf || type != GGMLType::Q4_K ||
        !wg || !wu || !h || !x || !gamma || rows == 0 || cols == 0 ||
        cols > 2048 || (cols & 3u) != 0)
      return false;
    CUdeviceptr wgd = dp(wg), wud = dp(wu), hd = dp(h), xd = dp(x), gd = dp(gamma);
    int rows_i = static_cast<int>(rows), cols_i = static_cast<int>(cols);
    float eps_f = eps;
    void* params[] = {&wgd, &wud, &hd, &rows_i, &xd, &gd, &cols_i, &eps_f};
    const unsigned fblk = 128u;
    const uint64_t wpb = fblk / 32u;
    const uint64_t need_grid = (rows + wpb - 1u) / wpb;
    const uint64_t max_grid = static_cast<uint64_t>(sms_ > 0 ? sms_ : 40) * 5u;
    const unsigned grid = static_cast<unsigned>(need_grid < max_grid ? need_grid : max_grid);
    check(kuLaunchKernel(gf, grid, 1, 1, fblk, 1, 1, 0, nullptr,
                         params, nullptr),
          "kuLaunchKernel q4k_gate_silu_norm");
    return true;
  }

  static bool kenv_r4_gate_default() { return false; }

  CUdeviceptr nv4_ss(size_t n) {
    const size_t bytes = n * sizeof(float);
    if (!nv4_ss_ || nv4_ss_->size() < bytes) nv4_ss_ = alloc(bytes);
    return nv4_ss_ ? dp(nv4_ss_->data()) : 0;
  }

  bool matvec_gate_silu(GGMLType type, const void* wg, const void* wu,
                        void* h, uint64_t rows, const void* x,
                        uint64_t cols) override {
    const char* nv_k = std::getenv("KLLM_NVFP4_KERNEL");
    CUfunction gf = nullptr;
    if (!amd_ && type == GGMLType::NVFP4 &&
        !std::getenv("KLLM_NO_NVFP4_GATE_SILU") &&
        wg && wu && h && x && rows > 0 && cols > 0 && (cols % 256u) == 0 &&
        (rows & 3u) == 0 && cols <= 65536u) {
      if (nvfp4_rp_ && nvfp4_gate_silu_rp2_)
        gf = nvfp4_gate_silu_rp2_;
      else if (nvfp4_rp_ && nvfp4_gate_silu_rp_)
        gf = nvfp4_gate_silu_rp_;
      else if (nvfp4_gate_silu_base_)
        gf = nvfp4_gate_silu_base_;
      else if (nvfp4_gate_silu_ && cols <= 2048 && nv_k &&
               std::strcmp(nv_k, "shx") == 0)
        gf = nvfp4_gate_silu_;
    }
    if (gf) {
      CUdeviceptr wgd = dp(wg), wud = dp(wu), hd = dp(h), xd = dp(x);
      int rows_i = static_cast<int>(rows), cols_i = static_cast<int>(cols);
      void* params[] = {&wgd, &wud, &hd, &rows_i, &xd, &cols_i};
      const unsigned grid = static_cast<unsigned>(rows / 4u);
      check(kuLaunchKernel(gf, grid, 1, 1, 128, 1, 1, 0, nullptr,
                           params, nullptr),
            "kuLaunchKernel nvfp4_gate_silu");
      return true;
    }
    if (!amd_ || pack16_ || !q4k_gate_silu_ || type != GGMLType::Q4_K ||
        !wg || !wu || !h || !x || rows == 0 || cols == 0)
      return false;
    CUdeviceptr wgd = dp(wg), wud = dp(wu), hd = dp(h), xd = dp(x);
    int rows_i = static_cast<int>(rows), cols_i = static_cast<int>(cols);
    void* params[] = {&wgd, &wud, &hd, &rows_i, &xd, &cols_i};
    uint64_t warps = rows < static_cast<uint64_t>(fused_warp_cap_) ? rows
                                                                   : static_cast<uint64_t>(fused_warp_cap_);
    if (warps == 0) warps = 1;
    const unsigned fblk = static_cast<unsigned>(fused_block_);
    const unsigned grid = static_cast<unsigned>((warps * 32u + fblk - 1u) / fblk);
    check(kuLaunchKernel(q4k_gate_silu_, grid, 1, 1, fblk, 1, 1, 0, nullptr,
                         params, nullptr),
          "kuLaunchKernel q4k_gate_silu");
    return true;
  }

  bool rope_qk_fused(float* q, uint32_t rows_q, float* k, uint32_t rows_k,
                     uint32_t cols, uint32_t pos, float base,
                     const float* ff, bool neox) override {
    if (!rope_qk_)
      return false;
    CUdeviceptr qd = dp(q), kd = dp(k), ffd = dp(ff);
    int rq = static_cast<int>(rows_q), rk = static_cast<int>(rows_k);
    int hq = rq, hk = rk;
    int cols_i = static_cast<int>(cols), pos_i = static_cast<int>(pos);
    float base_f = base;
    int neox_i = neox ? 1 : 0;
    void* params[] = {&qd, &rq, &hq, &kd, &rk, &hk, &cols_i, &pos_i,
                      &base_f, &ffd, &neox_i};
    const uint64_t total = (static_cast<uint64_t>(rows_q) + rows_k) * (cols / 2u);
    const unsigned grid = static_cast<unsigned>((total + 63u) / 64u);
    check(kuLaunchKernel(rope_qk_, grid, 1, 1, 64, 1, 1, 0, nullptr, params, nullptr),
          "kuLaunchKernel rope_qk");
    return true;
  }

  void rope_pairs(float* x, uint32_t rows, uint32_t cols, uint32_t pos, float base,
                  const float* ff) override {
    if (rows == 0 || cols < 2) return;
    CUdeviceptr xd = dp(x), ffd = dp(ff);
    int rows_i = static_cast<int>(rows), cols_i = static_cast<int>(cols);
    int pos_i = static_cast<int>(pos);
    float base_f = base;
    const uint64_t total = static_cast<uint64_t>(rows) * (cols / 2);
    const unsigned grid = static_cast<unsigned>((total + 127) / 128);
    void* params[] = {&xd, &rows_i, &cols_i, &pos_i, &base_f, &ffd};
    check(kuLaunchKernel(rope_, grid, 1, 1, 128, 1, 1, 0, nullptr, params, nullptr),
          "kuLaunchKernel rope");
  }

  void rope_neox(float* x, uint32_t rows, uint32_t cols, uint32_t n_rot, uint32_t pos, float base,
                 const float* ff) override {
    if (rows == 0 || n_rot < 2) return;
    CUdeviceptr xd = dp(x), ffd = dp(ff);
    int rows_i = static_cast<int>(rows), cols_i = static_cast<int>(cols);
    int nrot_i = static_cast<int>(n_rot), pos_i = static_cast<int>(pos);
    float base_f = base;
    const uint64_t total = static_cast<uint64_t>(rows) * (n_rot / 2);
    const unsigned grid = static_cast<unsigned>((total + 127) / 128);
    void* params[] = {&xd, &rows_i, &cols_i, &nrot_i, &pos_i, &base_f, &ffd};
    check(kuLaunchKernel(rope_neox_, grid, 1, 1, 128, 1, 1, 0, nullptr, params, nullptr),
          "kuLaunchKernel rope_neox");
  }

  void gelu_mul(const float* a, const float* b, float* out, uint64_t n) override {
    if (n == 0) return;
    CUdeviceptr ad = dp(a), bd = dp(b), od = dp(out);
    int ni = static_cast<int>(n);
    void* params[] = {&ad, &bd, &od, &ni};
    const unsigned grid = static_cast<unsigned>((n + 127) / 128);
    check(kuLaunchKernel(gelu_, grid, 1, 1, 128, 1, 1, 0, nullptr, params, nullptr),
          "kuLaunchKernel gelu_mul");
  }

  void scale_inplace(float* x, float scale, uint64_t n) override {
    if (n == 0) return;
    CUdeviceptr xd = dp(x);
    int ni = static_cast<int>(n);
    float sf = scale;
    if (amd_) {
      if (!scale_) throw std::runtime_error("kllm: scale_f32 kernel unavailable");
      if (!scalarbuf_) scalarbuf_ = alloc(sizeof(float));
      copy_to_device(scalarbuf_->data(), &sf, sizeof(float));
      CUdeviceptr sp = dp(scalarbuf_->data());
      void* params[] = {&xd, &sp, &ni};
      const unsigned grid = static_cast<unsigned>((n + 255) / 256);
      check(kuLaunchKernel(scale_, grid, 1, 1, 256, 1, 1, 0, nullptr, params, nullptr),
            "kuLaunchKernel scale_inplace");
      return;
    }
    void* params[] = {&xd, &sf, &ni};
    const unsigned grid = static_cast<unsigned>(std::min<uint64_t>((n + 255) / 256, 1024));
    check(kuLaunchKernel(scale_, grid, 1, 1, 256, 1, 1, 0, nullptr, params, nullptr),
          "kuLaunchKernel scale_inplace");
  }

  void rms_add(const float* x, const float* gamma, const float* residual, float* y, uint64_t n,
               float eps) override {
    if (n == 0) return;
    CUdeviceptr xd = dp(x), gd = dp(gamma), rd = dp(residual), yd = dp(y);
    int rows_i = 1, cols_i = static_cast<int>(n);
    float eps_f = eps;
    void* params[] = {&xd, &gd, &rd, &yd, &rows_i, &cols_i, &eps_f};
    check(kuLaunchKernel(rms_add_, 1, 1, 1, 512, 1, 1, 0, nullptr, params, nullptr),
          "kuLaunchKernel rms_add");
  }

  void rms_add_scale_norm(const float* x, const float* gamma, const float* residual,
                          const float* scale, float* y, const float* gamma2, float* y2,
                          uint64_t n, float eps) override {
    if (n == 0) return;
    CUdeviceptr xd = dp(x), gd = dp(gamma), rd = dp(residual), sd = dp(scale);
    CUdeviceptr yd = dp(y), g2d = dp(gamma2), y2d = dp(y2);
    int rows_i = 1, cols_i = static_cast<int>(n);
    float eps_f = eps;
    if (rms_add_scale_norm_) {
      void* params[] = {&xd, &gd, &rd, &sd, &yd, &g2d, &y2d, &rows_i, &cols_i, &eps_f};
      check(kuLaunchKernel(rms_add_scale_norm_, 1, 1, 1, 512, 1, 1, 0, nullptr, params, nullptr),
            "kuLaunchKernel rms_add_scale_norm");
      return;
    }
    /* Fallback for targets whose dynamic launch slot cannot hold the fused
     * kernel's 8 resources (Apple9 m4: 7-resource / 256-byte limit).  Compose
     * from rms_add + scale_f32 + rmsnorm, each <= 7 resources and present in
     * ops.m4:  y = (residual + gamma*rmsnorm(x)) * scale[0];  y2 = rmsnorm(y)*gamma2.
     * Alias-safe: rms_add reads all of x before writing y (y may alias r/x);
     * scale_f32 is elementwise in-place; rmsnorm reads all of y before writing
     * y2 (y2 may alias x/y).  scale[0] stays on device via scale_f32. */
    if (!rms_add_ || !scale_ || !rmsnorm_)
      throw std::runtime_error("kllm: rms_add_scale_norm fallback kernels unavailable");
    void* p_add[] = {&xd, &gd, &rd, &yd, &rows_i, &cols_i, &eps_f};
    check(kuLaunchKernel(rms_add_, 1, 1, 1, 512, 1, 1, 0, nullptr, p_add, nullptr),
          "kuLaunchKernel rms_add (rms_add_scale_norm fallback)");
    void* p_scale[] = {&yd, &sd, &cols_i};
    const unsigned sgrid = static_cast<unsigned>((n + 255) / 256);
    check(kuLaunchKernel(scale_, sgrid, 1, 1, 256, 1, 1, 0, nullptr, p_scale, nullptr),
          "kuLaunchKernel scale_f32 (rms_add_scale_norm fallback)");
    void* p_norm[] = {&yd, &g2d, &y2d, &rows_i, &cols_i, &eps_f};
    check(kuLaunchKernel(rmsnorm_, 1, 1, 1, 256, 1, 1, 0, nullptr, p_norm, nullptr),
          "kuLaunchKernel rmsnorm (rms_add_scale_norm fallback)");
  }

  bool attn_o_res_q4(const void* wo, const float* q, const void* k_cache,
                     const void* v_cache, float* attn, uint32_t heads,
                     uint32_t kv_heads, uint32_t head_dim, uint32_t plen,
                     float scale, float* x, uint64_t rows, uint64_t cols) override {
    if (!amd_ || !attn_o_fuse_ || !wo || !q || !k_cache || !v_cache || !attn ||
        !x || rows == 0 || cols == 0 || head_dim != 64 || heads > 32 ||
        cols > 2048 || (cols & 3u) != 0)
      return false;
    if (!bar_buf_) {
      bar_buf_ = alloc(16384 * sizeof(uint32_t));
      if (!bar_buf_) return false;
      std::vector<uint32_t> z(16384, 0);
      copy_host_visible(bar_buf_->data(), z.data(), z.size() * sizeof(uint32_t));
      bar_seq_ = 0;
    }
    const uint64_t max_blocks = static_cast<uint64_t>(sms_ > 0 ? sms_ : 40);
    if (max_blocks * 32u > 16384u) return false;
    unsigned grid = static_cast<unsigned>(max_blocks);
    unsigned aoblk = 1024u;
    if (const char* ab = std::getenv("KLLM_AOF_BLK")) {
      int v = std::atoi(ab);
      if (v >= 128 && v <= 1024 && (v % 32) == 0) aoblk = static_cast<unsigned>(v);
    }
    CUdeviceptr wd = dp(wo), qd = dp(q), kd = dp(k_cache), vd = dp(v_cache);
    CUdeviceptr ad = dp(attn), xd = dp(x), bd = dp(bar_buf_->data());
    int heads_i = static_cast<int>(heads), kv_i = static_cast<int>(kv_heads);
    int plen_i = static_cast<int>(plen);
    float scale_f = scale;
    int kh = kv_half_ ? 1 : 0;
    int rows_i = static_cast<int>(rows), cols_i = static_cast<int>(cols);
    int gen = static_cast<int>(++bar_seq_);
    void* params[] = {&qd, &kd, &vd, &ad, &heads_i, &kv_i, &plen_i, &scale_f,
                      &kh, &wd, &xd, &rows_i, &cols_i, &bd, &gen};
    check(kuLaunchKernel(attn_o_fuse_, grid, 1, 1, aoblk, 1, 1, 0, nullptr,
                         params, nullptr),
          "kuLaunchKernel attn_o_fuse");
    return true;
  }

  void gqa_decode(const float* q, const float* k_cache, const float* v_cache, uint32_t n_kv,
                  uint32_t n_head, uint32_t n_head_kv, uint32_t head_dim, float scale,
                  float* out) override {
    if (n_kv == 0 || n_head == 0) return;
    CUdeviceptr qd = dp(q), kd = dp(k_cache), vd = dp(v_cache), od = dp(out);
    int nkv = static_cast<int>(n_kv), nh = static_cast<int>(n_head);
    int nkv_h = static_cast<int>(n_head_kv), hd = static_cast<int>(head_dim);
    int maxpos = 0;
    float sc = scale;
    if (n_kv > 2048) throw std::runtime_error("gqa_decode: n_kv exceeds 2048");
    if (amd_) {
      int kh = kv_half_ ? 1 : 0;
      void* params[] = {&qd, &kd, &vd, &od, &nh, &nkv_h, &hd, &nkv, &maxpos, &sc};
      void* params_h64[] = {&qd, &kd, &vd, &od, &nh, &nkv_h, &hd, &nkv, &maxpos, &sc, &kh};
      if (kv_half_ && !(gqa_h64_ && head_dim == 64 && n_head <= 32))
        throw std::runtime_error("gqa_decode: fp16 KV needs h64 attention kernel");
      if (gqa_h64_32_ && head_dim == 64 && n_head <= 32) {
        check(kuLaunchKernel(gqa_h64_32_, n_head, 1, 1, 1024, 1, 1, 0, nullptr, params_h64, nullptr),
              "kuLaunchKernel gqa_decode h64 32");
      } else if (std::getenv("KLLM_ATTN2P") && gqa_h64_2p_ && head_dim == 64 && n_head <= 32) {
        check(kuLaunchKernel(gqa_h64_2p_, n_head, 1, 1, 1024, 1, 1, 0, nullptr, params_h64, nullptr),
              "kuLaunchKernel gqa_decode h64 2p");
      } else if (gqa_h64_ && head_dim == 64 && n_head <= 32) {
        check(kuLaunchKernel(gqa_h64_, n_head, 1, 1, 1024, 1, 1, 0, nullptr, params_h64, nullptr),
              "kuLaunchKernel gqa_decode h64");
      } else if (gqa2_ && head_dim <= 128 && (head_dim & 3u) == 0) {
        check(kuLaunchKernel(gqa2_, n_head, 1, 1, 256, 1, 1, 0, nullptr, params, nullptr),
              "kuLaunchKernel gqa_decode");
      } else {
        check(kuLaunchKernel(gqa_, n_head, 1, 1, 128, 1, 1, 0, nullptr, params, nullptr),
              "kuLaunchKernel gqa_decode");
      }
      return;
    }
    void* p9[] = {&qd, &kd, &vd, &od, &nkv, &nh, &nkv_h, &hd, &sc};
    int heads_i = nh, kv_i = nkv_h, hd_i = hd, plen_i = nkv, maxpos_i = 0;
    float scale_f = sc;
    void* p10[] = {&qd, &kd, &vd, &od, &heads_i, &kv_i, &hd_i, &plen_i,
                   &maxpos_i, &scale_f};
    const int G = (nkv_h > 0 && (nh % nkv_h) == 0) ? (nh / nkv_h) : 0;
    const char* ak = std::getenv("KLLM_ATTN_KERNEL");
    if (ak && std::strcmp(ak, "kllm") == 0 && gqa_) {
      check(kuLaunchKernel(gqa_, n_head, 1, 1, 128, 1, 1, 0, nullptr, p9, nullptr),
            "kuLaunchKernel gqa_decode forced");
      return;
    }
    if (ak && std::strcmp(ak, "gqa2") == 0 && gqa2_opt_) {
      check(kuLaunchKernel(gqa2_opt_, n_head, 1, 1, 256, 1, 1, 0, nullptr, p10, nullptr),
            "kuLaunchKernel gqa2 forced");
      return;
    }
    if (gqa3_hd64_opt_ && G == 4 && hd == 64 && gqa3_hd64_warp_cap_ > 0 &&
        !(ak && std::strcmp(ak, "gqa3") == 0)) {
      check(kuLaunchKernel(gqa3_hd64_opt_, nkv_h, 1, 1,
                           static_cast<unsigned>(gqa3_hd64_warp_cap_ * 32), 1, 1, 0,
                           nullptr, p10, nullptr),
            "kuLaunchKernel gqa3_hd64");
      return;
    }
    if (gqa3_opt_ && (G == 1 || G == 2 || G == 4) && hd <= 128 && (hd & 3) == 0 &&
        gqa3_warp_cap_ > 0) {
      int w = (10240 - 3) / (G * (hd + 3));
      if (hd <= 64 && w > 16) w = 16;
      if (w > gqa3_warp_cap_) w = gqa3_warp_cap_;
      if (w > 0) {
        check(kuLaunchKernel(gqa3_opt_, nkv_h, 1, 1, static_cast<unsigned>(w * 32), 1, 1,
                             0, nullptr, p10, nullptr),
              "kuLaunchKernel gqa3");
        return;
      }
    }
    if (gqa_opt_ && hd > 128 && hd <= 512) {
      unsigned blk = hd == 256 ? 768u : 512u;
      if ((blk % hd) == 0) {
        check(kuLaunchKernel(gqa_opt_, n_head, 1, 1, blk, 1, 1, 0, nullptr, p10, nullptr),
              "kuLaunchKernel gqa_opt");
        return;
      }
    }
    if (gqa2_opt_ && hd <= 128 && (hd & 3) == 0) {
      check(kuLaunchKernel(gqa2_opt_, n_head, 1, 1, 256, 1, 1, 0, nullptr, p10, nullptr),
            "kuLaunchKernel gqa2");
      return;
    }
    check(kuLaunchKernel(gqa_, n_head, 1, 1, 128, 1, 1, 0, nullptr, p9, nullptr),
          "kuLaunchKernel gqa_decode");
  }

  void rms_norm_grouped(const float* x, const float* gamma, float* y, uint32_t groups, uint32_t n,
                        float eps, uint32_t gamma_groups) override {
    if (groups == 0 || n == 0) return;
    CUdeviceptr xd = dp(x), gd = dp(gamma), yd = dp(y);
    int ni = static_cast<int>(n), gg = static_cast<int>(gamma_groups);
    float eps_f = eps;
    if (amd_) {
      unsigned rblk = 256u;
      if (const char* e = std::getenv("KLLM_RMS_BLK")) {
        int v = std::atoi(e);
        if (v >= 64 && v <= 1024 && (v & 31) == 0) rblk = static_cast<unsigned>(v);
      }
      if (gamma_groups == 1) {
        int rows_i = static_cast<int>(groups);
        void* params[] = {&xd, &gd, &yd, &rows_i, &ni, &eps_f};
        check(kuLaunchKernel(rmsnorm_, groups, 1, 1, rblk, 1, 1, 0, nullptr, params, nullptr),
              "kuLaunchKernel rmsnorm");
        return;
      }
      for (uint32_t r = 0; r < groups; ++r) {
        CUdeviceptr xr = xd + static_cast<uint64_t>(r) * n * 4u;
        CUdeviceptr gr = gd + static_cast<uint64_t>(r % gamma_groups) * n * 4u;
        CUdeviceptr yr = yd + static_cast<uint64_t>(r) * n * 4u;
        int rows_i = 1;
        void* params[] = {&xr, &gr, &yr, &rows_i, &ni, &eps_f};
        check(kuLaunchKernel(rmsnorm_, 1, 1, 1, rblk, 1, 1, 0, nullptr, params, nullptr),
              "kuLaunchKernel rmsnorm");
      }
      return;
    }
    void* params[] = {&xd, &gd, &yd, &ni, &eps_f, &gg};
    check(kuLaunchKernel(rmsnorm_, groups, 1, 1, 256, 1, 1, 0, nullptr, params, nullptr),
          "kuLaunchKernel rmsnorm");
  }

  uint32_t argmax_device(const float* x, uint32_t n) override {
    CUdeviceptr xd = dp(x), od;
    if (!argbuf_) argbuf_ = alloc(sizeof(int));
    od = dp(argbuf_->data());
    int ni = static_cast<int>(n);
    void* params[] = {&xd, &ni, &od};
    if (amd_ && argmax_v2_) {
      check(kuLaunchKernel(argmax_v2_, 1, 1, 1, 1024, 1, 1, 0, nullptr, params, nullptr),
            "kuLaunchKernel argmax_f32_v2");
    } else if (!amd_ && argmax_f32_) {
      check(kuLaunchKernel(argmax_f32_, 1, 1, 1, 1024, 1, 1, 0, nullptr, params, nullptr),
            "kuLaunchKernel argmax_f32");
    } else {
      check(kuLaunchKernel(argmax_, 1, 1, 1, amd_ ? 1024 : 256, 1, 1, 0, nullptr, params,
                           nullptr),
            "kuLaunchKernel argmax");
    }
    int idx = 0;
    check(kuMemcpyDtoH(&idx, od, sizeof(idx)), "kuMemcpyDtoH argmax");
    return static_cast<uint32_t>(idx);
  }

  bool matvec_q6k_i16(const void* w, const void* x, void* y, uint64_t rows,
                       uint64_t cols) override {
    if (!amd_ || !q6k_gemv_v2_i16_w32_ || !w || !x || !y || rows == 0 ||
        cols == 0 || (cols % 256u) != 0 || (rows % 16u) != 0)
      return false;
    CUdeviceptr wd = dp(w), xd = dp(x), yd = dp(y);
    int rows_i = static_cast<int>(rows), cols_i = static_cast<int>(cols);
    void* params[] = {&wd, &xd, &yd, &rows_i, &cols_i};
    unsigned blk = 256u;
    uint64_t bps = 4u;
    if (const char* e = std::getenv("KLLM_HEAD_CFG")) {
      if (e[0] == 'B') { blk = 128u; bps = 8u; }
      else if (e[0] == 'C') { blk = 128u; bps = 9u; }
      else if (e[0] == 'D') { blk = 128u; bps = 10u; }
      else if (e[0] == 'E') { blk = 256u; bps = 5u; }
      else if (e[0] == 'F') { blk = 128u; bps = 5u; }
      else if (e[0] == 'G') { blk = 256u; bps = 2u; }
      else if (e[0] == 'H') { blk = 128u; bps = 4u; }
    }
    const uint64_t ng = rows / 16u;
    const uint64_t max_blocks = static_cast<uint64_t>(sms_ > 0 ? sms_ : 40) * bps;
    unsigned grid = static_cast<unsigned>(ng < max_blocks ? ng : max_blocks);
    if (grid == 0) grid = 1;
    CUfunction hf = q6k_gemv_v2_i16_w32_sx_u2_ ? q6k_gemv_v2_i16_w32_sx_u2_
                                                : q6k_gemv_v2_i16_w32_;
    check(kuLaunchKernel(hf, grid, 1, 1, blk, 1, 1, 0, nullptr,
                         params, nullptr),
          "kuLaunchKernel q6k_gemv_v2_i16_w32");
    return true;
  }

  bool matvec_q6k_i16_norm(const void* w, const void* x, const void* gamma,
                           float eps, void* y, uint64_t rows, uint64_t cols) override {
    if (!amd_ || !q6k_gemv_v2_i16_w32_sx_u2_norm_ || !w || !x || !gamma || !y ||
        rows == 0 || cols == 0 || cols > 2048 || (cols % 256u) != 0 ||
        (rows % 16u) != 0)
      return false;
    CUdeviceptr wd = dp(w), xd = dp(x), gd = dp(gamma), yd = dp(y);
    int rows_i = static_cast<int>(rows), cols_i = static_cast<int>(cols);
    float eps_f = eps;
    void* params[] = {&wd, &xd, &yd, &rows_i, &cols_i, &gd, &eps_f};
    unsigned blk = 256u;
    uint64_t bps = 4u;
    if (const char* e = std::getenv("KLLM_HEAD_CFG")) {
      if (e[0] == 'B') { blk = 128u; bps = 8u; }
      else if (e[0] == 'C') { blk = 128u; bps = 9u; }
      else if (e[0] == 'D') { blk = 128u; bps = 10u; }
      else if (e[0] == 'E') { blk = 256u; bps = 5u; }
      else if (e[0] == 'F') { blk = 128u; bps = 5u; }
      else if (e[0] == 'G') { blk = 256u; bps = 2u; }
      else if (e[0] == 'H') { blk = 128u; bps = 4u; }
    }
    const uint64_t ng = rows / 16u;
    const uint64_t max_blocks = static_cast<uint64_t>(sms_ > 0 ? sms_ : 40) * bps;
    unsigned grid = static_cast<unsigned>(ng < max_blocks ? ng : max_blocks);
    if (grid == 0) grid = 1;
    check(kuLaunchKernel(q6k_gemv_v2_i16_w32_sx_u2_norm_, grid, 1, 1, blk, 1, 1, 0, nullptr,
                         params, nullptr),
          "kuLaunchKernel q6k_gemv_v2_i16_w32_sx_u2_norm");
    return true;
  }

  bool head_argmax_next(const void* head_w, const void* x, const void* gamma,
                        float eps, uint64_t rows, uint64_t cols,
                        const void* emb_w, float* x_next, int* tok_out,
                        uint32_t emb_k) override {
    if (!amd_ || !q6k_gemv_v2_i16_w32_sx_u2_norm_arg_ || !argmax_q6k_embed_ ||
        !head_w || !x || !gamma || !emb_w || !x_next || !tok_out ||
        rows == 0 || cols == 0 || cols > 2048 || (cols % 256u) != 0 ||
        (rows % 16u) != 0 || emb_k == 0 || (emb_k % 256u) != 0)
      return false;
    if (!argmax_scr_) {
      argmax_scr_ = alloc(4096);
      if (!argmax_scr_) return false;
    }
    unsigned blk = 256u;
    uint64_t bps = 4u;
    if (const char* e = std::getenv("KLLM_HEAD_CFG")) {
      if (e[0] == 'B') { blk = 128u; bps = 8u; }
      else if (e[0] == 'C') { blk = 128u; bps = 9u; }
      else if (e[0] == 'D') { blk = 128u; bps = 10u; }
      else if (e[0] == 'E') { blk = 256u; bps = 5u; }
      else if (e[0] == 'F') { blk = 128u; bps = 5u; }
      else if (e[0] == 'G') { blk = 256u; bps = 2u; }
      else if (e[0] == 'H') { blk = 128u; bps = 4u; }
    }
    const uint64_t ng = rows / 16u;
    const uint64_t max_blocks = static_cast<uint64_t>(sms_ > 0 ? sms_ : 40) * bps;
    unsigned grid = static_cast<unsigned>(ng < max_blocks ? ng : max_blocks);
    if (grid == 0 || grid > 256u) return false;
    CUdeviceptr wd = dp(head_w), xd = dp(x), gd = dp(gamma);
    CUdeviceptr pv = dp(argmax_scr_->data());
    CUdeviceptr pi = pv + 256u * sizeof(float);
    int rows_i = static_cast<int>(rows), cols_i = static_cast<int>(cols);
    float eps_f = eps;
    void* p[] = {&wd, &xd, &rows_i, &cols_i, &gd, &eps_f, &pv, &pi};
    check(kuLaunchKernel(q6k_gemv_v2_i16_w32_sx_u2_norm_arg_, grid, 1, 1, blk, 1, 1,
                         0, nullptr, p, nullptr),
          "kuLaunchKernel q6k_gemv_v2_i16_w32_sx_u2_norm_arg");
    CUdeviceptr ewd = dp(emb_w), xnd = dp(x_next), td = dp(tok_out);
    int gi = static_cast<int>(grid), ki = static_cast<int>(emb_k);
    void* q[] = {&pv, &pi, &gi, &ewd, &xnd, &ki, &td};
    check(kuLaunchKernel(argmax_q6k_embed_, emb_k / 256u, 1, 1, 256, 1, 1, 0, nullptr,
                         q, nullptr),
          "kuLaunchKernel argmax_q6k_embed");
    return true;
  }

  void* prefill_pack_scratch(size_t bytes) {
    if (bytes == 0) return nullptr;
    if (!prefill_xh_ || prefill_xh_->size() < bytes) prefill_xh_ = alloc(bytes);
    return prefill_xh_->data();
  }
  void* prefill_w_scratch(size_t bytes) {
    if (bytes == 0) return nullptr;
    if (!prefill_wh_ || prefill_wh_->size() < bytes) prefill_wh_ = alloc(bytes);
    return prefill_wh_->data();
  }
  bool prefill_pack_x(const void* xkey, CUdeviceptr xd, uint32_t n_tokens,
                      uint32_t cols, int kind, CUdeviceptr& out) {
    const uint32_t tpad = ((n_tokens + 19u) / 20u) * 20u;
    void* xh = prefill_pack_scratch(static_cast<size_t>(tpad) * cols * 2u);
    if (!xh) return false;
    out = dp(xh);
    if (pack_src_ == xkey && pack_T_ == n_tokens && pack_K_ == cols &&
        pack_kind_ == kind)
      return true;
    CUfunction fn = (kind == 1) ? prefill_pack_q4k_x_ : prefill_pack_q6k_x_;
    if (!fn) return false;
    CUdeviceptr xorig = xd;
    int T = static_cast<int>(n_tokens), Tpad = static_cast<int>(tpad);
    int K = static_cast<int>(cols);
    void* pc[] = {&xorig, &out, &T, &Tpad, &K};
    unsigned gx = (kind == 1) ? tpad : n_tokens;
    check(kuLaunchKernel(fn, gx, static_cast<unsigned>(cols / 256u), 1,
                         32, 1, 1, 0, nullptr, pc, nullptr),
          "kuLaunchKernel prefill_pack_x");
    pack_src_ = xkey;
    pack_T_ = n_tokens;
    pack_K_ = cols;
    pack_kind_ = kind;
    pack_wh_src_ = nullptr;
    return true;
  }

  bool prefill_pack_wh(const void* xkey, CUdeviceptr xd, uint32_t n_tokens,
                       uint32_t cols, CUdeviceptr& outw) {
    if (!prefill_pack_wmma_x_ || n_tokens > 48u) return false;
    void* wh = prefill_w_scratch(static_cast<size_t>(48u) * cols * 2u);
    if (!wh) return false;
    outw = dp(wh);
    if (pack_wh_src_ == xkey && pack_wh_T_ == n_tokens && pack_wh_K_ == cols) {
      pack_w_ = outw;
      return true;
    }
    CUdeviceptr xorig = xd;
    int T = static_cast<int>(n_tokens), K = static_cast<int>(cols);
    void* pw[] = {&xorig, &outw, &T, &K};
    check(kuLaunchKernel(prefill_pack_wmma_x_, 48u,
                         static_cast<unsigned>(cols / 256u), 1, 32, 1, 1, 0,
                         nullptr, pw, nullptr),
          "kuLaunchKernel prefill_pack_wmma_x");
    pack_w_ = outw;
    pack_wh_src_ = xkey;
    pack_wh_T_ = n_tokens;
    pack_wh_K_ = cols;
    return true;
  }

  CUfunction q4k_tail_fn(uint32_t tail, bool fused) const {
    switch (tail) {
      case 10: return fused ? q4k_gate_up4t10_ : q4k_gemm_r4t10_;
      case 11: return fused ? q4k_gate_up4t11_ : q4k_gemm_r4t11_;
      case 12: return fused ? q4k_gate_up4t12_ : q4k_gemm_r4t12_;
      case 13: return fused ? q4k_gate_up4t13_ : q4k_gemm_r4t13_;
      case 14: return fused ? q4k_gate_up4t14_ : q4k_gemm_r4t14_;
      case 15: return fused ? q4k_gate_up4t15_ : q4k_gemm_r4t15_;
      case 16: return fused ? q4k_gate_up4t16_ : q4k_gemm_r4t16_;
      case 17: return fused ? q4k_gate_up4t17_ : q4k_gemm_r4t17_;
      case 18: return fused ? q4k_gate_up4t18_ : q4k_gemm_r4t18_;
      case 19: return fused ? q4k_gate_up4t19_ : q4k_gemm_r4t19_;
      default: return nullptr;
    }
  }

  bool omma_weight(const void* w, uint64_t rows, uint64_t cols, int warps,
                   CUdeviceptr* out) {
    for (auto& e : nv4_packs_)
      if (e.src == w && e.rows == rows && e.cols == cols &&
          e.warps == warps) {
        *out = dp(e.buf->data());
        return true;
      }
    if (!nvfp4_repack_omma_ || !w || rows == 0 || cols == 0 ||
        (rows % 16u) != 0 || (cols % 64u) != 0)
      return false;
    const size_t bytes = static_cast<size_t>(rows) * (cols / 64u) * 36u;
    std::unique_ptr<Buffer> b = alloc(bytes);
    if (!b) return false;
    CUdeviceptr wd = dp(w), pd = dp(b->data());
    int ni = static_cast<int>(rows), ki = static_cast<int>(cols);
    int si = warps;
    void* pp[] = {&wd, &pd, &ni, &ki, &si};
    const unsigned gx = static_cast<unsigned>(((rows / 16u) + 3u) / 4u);
    const unsigned gy = static_cast<unsigned>(cols / 64u);
    check(kuLaunchKernel(nvfp4_repack_omma_, gx, gy, 1, 128, 1, 1, 0,
                         nullptr, pp, nullptr),
          "kuLaunchKernel nvfp4_repack_omma");
    nv4_packs_.push_back({w, rows, cols, warps, std::move(b)});
    *out = pd;
    return true;
  }

  bool omma_ensure_xq(const void* x, uint64_t cols, uint32_t n_tokens,
                      CUdeviceptr* qout) {
    if (!nvfp4_quant_rows_ || !x || cols == 0 || (cols % 64u) != 0 ||
        n_tokens == 0 || !qout)
      return false;
    const size_t nb = static_cast<size_t>(cols / 64u);
    const size_t qbytes = static_cast<size_t>(n_tokens) * nb * 40u;
    if (!prefill_xq_ || prefill_xq_->size() < qbytes + 64u)
      prefill_xq_ = alloc(qbytes + 64u);
    if (!prefill_xq_) return false;
    CUdeviceptr xd = dp(x), qd = dp(prefill_xq_->data());
    int Ti = static_cast<int>(n_tokens), Ki = static_cast<int>(cols);
    if (prefill_xq_src_ != x || prefill_xq_cols_ != cols ||
        prefill_xq_T_ != n_tokens || std::getenv("KLLM_FORCE_QUANT")) {
      void* qp[] = {&xd, &qd, &Ti, &Ki};
      unsigned nby = static_cast<unsigned>((nb + 7u) / 8u);
      check(kuLaunchKernel(nvfp4_quant_rows_, static_cast<unsigned>(n_tokens),
                           nby, 1, 32, 1, 1, 0, nullptr, qp, nullptr),
            "kuLaunchKernel nvfp4_quant_rows");
      prefill_xq_src_ = x;
      prefill_xq_cols_ = cols;
      prefill_xq_T_ = n_tokens;
    }
    *qout = qd;
    return true;
  }

  bool has_prefill_batch() const override {
    if (!amd_)
      return nvfp4_gemm_bt_ && nvfp4_prefill_rope_kv_ &&
             nvfp4_prefill_attn_ && add_rmsnorm_rows_ && nvfp4_copy_f32_;
    return amd_ && q4k_gemm_bt20f_ && q6k_gemm_bt20f_ && prefill_rope_q_ &&
           prefill_rope_kv_ && attention_prefill_gqa_h64_ &&
           q6k_row_batch16_ && prefill_pack_q4k_x_ && prefill_pack_q6k_x_;
  }

  bool prefill_gemm(GGMLType type, const void* w, const void* x, void* y,
                    uint64_t rows, uint64_t cols, uint32_t n_tokens) override {
    if (!amd_ && type == GGMLType::NVFP4 && nvfp4_gemm_omma_ &&
        nvfp4_quant_rows_ && w && x && y && rows > 0 && cols > 0 &&
        n_tokens > 0 && (rows % 16u) == 0 && (cols % 512u) == 0 &&
        cols <= 65536u && rows <= 65535u * 16u &&
        std::getenv("KLLM_GEMM_BT") == nullptr) {
      CUdeviceptr qd = 0;
      if (!omma_ensure_xq(x, cols, n_tokens, &qd)) return false;
      int Ti = static_cast<int>(n_tokens);
      int Ki = static_cast<int>(cols);
      int Ni = static_cast<int>(rows);
      CUdeviceptr wd = 0, yd = dp(y);
      if (!omma_weight(w, rows, cols, 8, &wd)) return false;
      void* gp[] = {&wd, &yd, &Ni, &qd, &Ki, &Ti};
      const unsigned gy = static_cast<unsigned>((n_tokens + 7u) / 8u);
      check(kuLaunchKernel(nvfp4_gemm_omma_, static_cast<unsigned>(rows / 16u),
                           gy, 1, 256, 1, 1, 0, nullptr, gp, nullptr),
            "kuLaunchKernel nvfp4_gemm_omma");
      prefill_nv4_ = true;
      return true;
    }
    if (!amd_ && type == GGMLType::NVFP4 && nvfp4_gemm_bt_ && w && x && y &&
        rows > 0 && cols > 0 && n_tokens > 0 && (cols % 256u) == 0 &&
        cols <= 65536u && (rows & 3u) == 0 && rows <= 65535u * 4u) {
      CUdeviceptr wd = dp(w), xd = dp(x), yd = dp(y);
      int rows_i = static_cast<int>(rows), cols_i = static_cast<int>(cols);
      int ti = static_cast<int>(n_tokens);
      void* params[] = {&wd, &xd, &yd, &rows_i, &cols_i, &ti};
      const unsigned gy = static_cast<unsigned>((n_tokens + 7u) / 8u);
      check(kuLaunchKernel(nvfp4_gemm_bt_, static_cast<unsigned>(rows / 4u),
                           gy, 1, 128, 1, 1, 0, nullptr, params, nullptr),
            "kuLaunchKernel nvfp4_gemm_bt");
      return true;
    }
    if (!amd_ || !w || !x || !y || rows == 0 || cols == 0 || n_tokens == 0 ||
        (cols % 256u) != 0)
      return false;
    CUdeviceptr wd = dp(w), xd = dp(x), yd = dp(y);
    int rows_i = static_cast<int>(rows), cols_i = static_cast<int>(cols);
    int Tvalid = static_cast<int>(n_tokens);
    const uint32_t tpad = ((n_tokens + 19u) / 20u) * 20u;
    if (type == GGMLType::Q4_K) {
      CUfunction ffull = q4k_gemm_bt20f_;
      if (!ffull || (rows % 16u) != 0) return false;
      if (q4k_gemm_wmma_ && n_tokens <= 48u && rows >= 1024u &&
          (rows % 16u) == 0 && (cols % 256u) == 0) {
        CUdeviceptr wf = 0;
        if (!prefill_pack_wh(x, xd, n_tokens, static_cast<uint32_t>(cols), wf))
          return false;
        void* pw[] = {&wd, &wf, &yd, &rows_i, &cols_i, &Tvalid};
        if (q4k_gemm_wmma_k4_ && rows <= 2048u) {
          check(kuLaunchKernel(q4k_gemm_wmma_k4_,
                               static_cast<unsigned>(rows / 16u), 1, 1, 128, 1,
                               1, 0, nullptr, pw, nullptr),
                "kuLaunchKernel q4k_gemm_wmma_k4");
        } else {
          check(kuLaunchKernel(q4k_gemm_wmma_,
                               static_cast<unsigned>(rows / 16u), 1, 1, 32, 1,
                               1, 0, nullptr, pw, nullptr),
                "kuLaunchKernel q4k_gemm_wmma");
        }
        return true;
      }
      CUdeviceptr xpack = xd;
      if (!prefill_pack_x(x, xd, n_tokens, static_cast<uint32_t>(cols), 1,
                          xpack))
        return false;
      const uint32_t full = n_tokens / 20u;
      const uint32_t tail = n_tokens - full * 20u;
      const unsigned gyf = static_cast<unsigned>((rows + 15u) / 16u);
      CUfunction ftail = q4k_tail_fn(tail, false);
      if (ftail) {
        if (full > 0u) {
          CUdeviceptr xf = xpack, yf = yd;
          void* pf[] = {&wd, &xf, &yf, &rows_i, &cols_i, &Tvalid};
          check(kuLaunchKernel(ffull, full, gyf, 1, 128, 1, 1, 0, nullptr, pf,
                               nullptr),
                "kuLaunchKernel prefill_gemm full");
        }
        CUdeviceptr xt =
            xpack + static_cast<uint64_t>(full * 20u) * 512u;
        CUdeviceptr yt =
            yd + static_cast<uint64_t>(full) * 20u * rows * 4u;
        void* pt[] = {&wd, &xt, &yt, &rows_i, &cols_i, &Tvalid};
        check(kuLaunchKernel(ftail, 1, gyf, 1, 128, 1, 1, 0, nullptr, pt,
                             nullptr),
              "kuLaunchKernel prefill_gemm tail exact");
        return true;
      }
      CUdeviceptr xf = xpack, yf = yd;
      void* pf[] = {&wd, &xf, &yf, &rows_i, &cols_i, &Tvalid};
      check(kuLaunchKernel(ffull, tpad / 20u, gyf, 1, 128, 1, 1, 0, nullptr,
                           pf, nullptr),
            "kuLaunchKernel prefill_gemm padded");
      return true;
    }
    if (type == GGMLType::Q6_K) {
      CUfunction ffull = q6k_gemm_bt20f_;
      if (!ffull || (rows % 8u) != 0) return false;
      CUdeviceptr xpack = xd;
      if (!prefill_pack_x(x, xd, n_tokens, static_cast<uint32_t>(cols), 2,
                          xpack))
        return false;
      const unsigned gy8 = static_cast<unsigned>((rows + 7u) / 8u);
      CUdeviceptr xf = xpack, yf = yd;
      void* pf[] = {&wd, &xf, &yf, &rows_i, &cols_i, &Tvalid};
      CUfunction fk = ffull;
      unsigned gxk = tpad / 20u;
      if (q6k_gemm_bt39f_ && n_tokens <= 39u) {
        fk = q6k_gemm_bt39f_;
        gxk = 1u;
      }
      check(kuLaunchKernel(fk, gxk, gy8, 1, 128, 1, 1, 0, nullptr, pf,
                           nullptr),
            "kuLaunchKernel prefill_gemm q6k padded");
      return true;
    }
    return false;
  }

  bool prefill_qkv_gemm(const void* wq, const void* wk, GGMLType tv,
                        const void* wv, const void* x, void* yq, void* yk,
                        void* yv, uint64_t q_rows, uint64_t kv_rows,
                        uint64_t cols, uint32_t n_tokens) override {
    if (!amd_ && tv == GGMLType::NVFP4 && nvfp4_gemm_omma3_ &&
        !std::getenv("KLLM_GEMM_BT") && wq && wk && wv && x && yq && yk && yv &&
        n_tokens > 0 && (cols % 512u) == 0 && (q_rows % 16u) == 0 &&
        (kv_rows % 16u) == 0 && q_rows + 2u * kv_rows <= 65535u * 16u) {
      CUdeviceptr qd = 0;
      if (!omma_ensure_xq(x, cols, n_tokens, &qd)) return false;
      CUdeviceptr wqd = 0, wkd = 0, wvd = 0;
      if (!omma_weight(wq, q_rows, cols, 8, &wqd) ||
          !omma_weight(wk, kv_rows, cols, 8, &wkd) ||
          !omma_weight(wv, kv_rows, cols, 8, &wvd))
        return false;
      CUdeviceptr yqd = dp(yq), ykd = dp(yk), yvd = dp(yv);
      int Nq = static_cast<int>(q_rows), Nk = static_cast<int>(kv_rows);
      int Ki = static_cast<int>(cols), Ti = static_cast<int>(n_tokens);
      void* gp[] = {&wqd, &yqd, &Nq, &wkd, &ykd, &Nk,
                    &wvd, &yvd, &Nk, &qd, &Ki, &Ti};
      const unsigned gx = static_cast<unsigned>((q_rows + 2u * kv_rows) / 16u);
      const unsigned gy = static_cast<unsigned>((n_tokens + 7u) / 8u);
      check(kuLaunchKernel(nvfp4_gemm_omma3_, gx, gy, 1, 256, 1, 1, 0,
                           nullptr, gp, nullptr),
            "kuLaunchKernel nvfp4_gemm_omma3");
      prefill_nv4_ = true;
      return true;
    }
    if (!amd_ || (!q4k_qkv_wmma_ && !q4k_qkv_wmma_k4_) || !wq || !wk || !wv ||
        !x || !yq || !yk || !yv)
      return false;
    if (n_tokens == 0 || n_tokens > 48u || (cols % 256u) != 0 ||
        (q_rows % 16u) != 0 || (kv_rows % 16u) != 0 || (cols % 256u) != 0)
      return false;
    if (tv != GGMLType::Q4_K && tv != GGMLType::Q6_K) return false;
    CUdeviceptr xd = dp(x);
    CUdeviceptr wh = 0;
    if (!q4k_gemm_wmma_ ||
        !prefill_pack_wh(x, xd, n_tokens, static_cast<uint32_t>(cols), wh))
      return false;
    CUdeviceptr wqd = dp(wq), wkd = dp(wk);
    CUdeviceptr yqd = dp(yq), ykd = dp(yk);
    CUdeviceptr wvd = 0, yvd = 0;
    const bool v_q4 = (tv == GGMLType::Q4_K);
    if (v_q4) {
      wvd = dp(wv);
      yvd = dp(yv);
    }
    int Nq = static_cast<int>(q_rows), Nk = static_cast<int>(kv_rows);
    int K = static_cast<int>(cols), T = static_cast<int>(n_tokens);
    int q_tiles = static_cast<int>(q_rows / 16u);
    int kv_tiles = static_cast<int>(kv_rows / 16u);
    int k_start = q_tiles;
    int v_start = v_q4 ? (q_tiles + kv_tiles) : 0;
    unsigned gx = static_cast<unsigned>(q_tiles + kv_tiles +
                                        (v_q4 ? kv_tiles : 0));
    void* pq[] = {&wqd, &wkd, &wvd, &wh, &yqd, &ykd, &yvd,
                  &Nq, &Nk, &K, &T, &k_start, &v_start};
    if (q4k_qkv_wmma_k4_) {
      check(kuLaunchKernel(q4k_qkv_wmma_k4_, gx, 1, 1, 128, 1, 1, 0, nullptr,
                           pq, nullptr),
            "kuLaunchKernel q4k_qkv_wmma_k4");
    } else {
      check(kuLaunchKernel(q4k_qkv_wmma_, gx, 1, 1, 32, 1, 1, 0, nullptr, pq,
                           nullptr),
            "kuLaunchKernel q4k_qkv_wmma");
    }
    if (!v_q4)
      return prefill_gemm(GGMLType::Q6_K, wv, x, yv, kv_rows, cols, n_tokens);
    return true;
  }

  bool prefill_gate_up_silu(GGMLType type, const void* wg, const void* wu,
                            const void* x, void* h, uint64_t rows,
                            uint64_t cols, uint32_t n_tokens) override {
    if (!amd_ && type == GGMLType::NVFP4 && nvfp4_ffn_gate_up_silu_ &&
        !std::getenv("KLLM_GEMM_BT")  && wg && wu && x && h && rows > 0 &&
        cols > 0 && n_tokens > 0 && (rows % 16u) == 0 && (cols % 256u) == 0 &&
        rows <= 65535u * 16u) {
      CUdeviceptr qd = 0;
      if (!omma_ensure_xq(x, cols, n_tokens, &qd)) return false;
      CUdeviceptr wgd = 0, wud = 0, yd = dp(h);
      if (!omma_weight(wg, rows, cols, 4, &wgd) ||
          !omma_weight(wu, rows, cols, 4, &wud))
        return false;
      int Ni = static_cast<int>(rows), Ki = static_cast<int>(cols);
      int Ti = static_cast<int>(n_tokens);
      void* gp[] = {&wgd, &wud, &qd, &yd, &Ni, &Ki, &Ti};
      const unsigned gx = static_cast<unsigned>(rows / 16u);
      const unsigned gy = static_cast<unsigned>((n_tokens + 7u) / 8u);
      check(kuLaunchKernel(nvfp4_ffn_gate_up_silu_, gx, gy, 1, 128, 1, 1, 0,
                           nullptr, gp, nullptr),
            "kuLaunchKernel nvfp4_ffn_gate_up_silu");
      prefill_nv4_ = true;
      return true;
    }
    if (!amd_ || type != GGMLType::Q4_K) return false;
    return false;
    CUdeviceptr wgd = dp(wg), wud = dp(wu), xd = dp(x), yd = dp(h);
    int rows_i = static_cast<int>(rows), cols_i = static_cast<int>(cols);
    int Tvalid = static_cast<int>(n_tokens);
    const uint32_t full = n_tokens / 20u;
    const uint32_t tail = n_tokens - full * 20u;
    const uint32_t tpad = ((n_tokens + 19u) / 20u) * 20u;
    const unsigned gy8 = static_cast<unsigned>((rows + 7u) / 8u);
    CUdeviceptr xpack = xd;
    if (!prefill_pack_x(x, xd, n_tokens, static_cast<uint32_t>(cols), 1, xpack))
      return false;
    CUfunction ftail = q4k_tail_fn(tail, true);
    if (ftail) {
      if (full > 0u) {
        CUdeviceptr xf = xpack;
        void* pf[] = {&wgd, &wud, &xf, &yd, &rows_i, &cols_i, &Tvalid};
        check(kuLaunchKernel(q4k_gate_up4_bt20f_, full, gy8, 1, 128, 1, 1, 0,
                             nullptr, pf, nullptr),
              "kuLaunchKernel prefill_gate_up full");
      }
      CUdeviceptr xt = xpack + static_cast<uint64_t>(full * 20u) * 512u;
      CUdeviceptr yt = yd + static_cast<uint64_t>(full) * 20u * rows * 4u;
      void* pt[] = {&wgd, &wud, &xt, &yt, &rows_i, &cols_i, &Tvalid};
      check(kuLaunchKernel(ftail, 1, gy8, 1, 128, 1, 1, 0, nullptr, pt,
                           nullptr),
            "kuLaunchKernel prefill_gate_up tail exact");
      return true;
    }
    CUdeviceptr xf = xpack;
    void* pf[] = {&wgd, &wud, &xf, &yd, &rows_i, &cols_i, &Tvalid};
    check(kuLaunchKernel(q4k_gate_up4_bt20f_, tpad / 20u, gy8, 1, 128, 1, 1, 0,
                         nullptr, pf, nullptr),
          "kuLaunchKernel prefill_gate_up padded");
    return true;
  }

  bool prefill_rope_kv(float* q, const float* kt, const float* vt,
                       void* kcache, void* vcache, const float* ropecs,
                       uint32_t n_tokens, uint32_t pos0, uint32_t heads,
                       uint32_t kv_heads, uint32_t hd, float base,
                       const float* ff, bool kv_half) override {
    (void)base;
    if (!amd_ && nvfp4_prefill_rope_kv_) {
      if (!q || !kt || !vt || !kcache || !vcache || !ropecs || hd != 64u ||
          heads == 0 || kv_heads == 0 || n_tokens == 0 || kv_half || ff)
        return false;
      CUdeviceptr qd = dp(q), ktd = dp(kt), vtd = dp(vt);
      CUdeviceptr kcd = dp(kcache), vcd = dp(vcache), rd = dp(ropecs);
      int ti = static_cast<int>(n_tokens), pi = static_cast<int>(pos0);
      int hi = static_cast<int>(heads), kvi = static_cast<int>(kv_heads);
      int hdi = static_cast<int>(hd);
      void* p[] = {&qd, &ktd, &vtd, &kcd, &vcd, &rd, &ti, &pi, &hi, &kvi, &hdi};
      check(kuLaunchKernel(nvfp4_prefill_rope_kv_, n_tokens, 1, 1, 128, 1, 1,
                           0, nullptr, p, nullptr),
            "kuLaunchKernel nvfp4_prefill_rope_kv");
      return true;
    }
    if (!amd_ || !q || !kt || !vt || !kcache || !vcache || hd != 64u ||
        heads == 0 || kv_heads == 0 || n_tokens == 0)
      return false;
    CUdeviceptr qd = dp(q), kd = dp(kt), vd = dp(vt);
    CUdeviceptr kcd = dp(kcache), vcd = dp(vcache);
    CUdeviceptr rd = dp(ropecs), ffd = dp(ff);
    int T = static_cast<int>(n_tokens), pos = static_cast<int>(pos0);
    int h = static_cast<int>(heads), kvh = static_cast<int>(kv_heads);
    int hd_i = static_cast<int>(hd), kh = kv_half ? 1 : 0;
    float bf = base;
    void* pq[] = {&qd, &rd, &T, &pos, &h, &hd_i, &bf, &ffd};
    check(kuLaunchKernel(prefill_rope_q_, static_cast<unsigned>((heads + 3u) / 4u),
                         n_tokens, 1, 128, 1, 1, 0, nullptr, pq, nullptr),
          "kuLaunchKernel prefill_rope_q");
    void* pkv[] = {&kd, &vd, &kcd, &vcd, &rd, &T, &pos, &kvh, &hd_i, &bf, &ffd, &kh};
    check(kuLaunchKernel(prefill_rope_kv_,
                         static_cast<unsigned>((kv_heads + 3u) / 4u),
                         n_tokens, 1, 128, 1, 1, 0, nullptr, pkv, nullptr),
          "kuLaunchKernel prefill_rope_kv");
    return true;
  }

  bool prefill_attention(const float* q, const void* kcache, const void* vcache,
                         float* out, uint32_t n_tokens, uint32_t heads,
                         uint32_t kv_heads, uint32_t hd, uint32_t pos0,
                         float scale, bool kv_half) override {
    if (!amd_ && nvfp4_prefill_attn_) {
      if (!q || !kcache || !vcache || !out || n_tokens == 0 || heads == 0 ||
          kv_heads == 0 || hd != 64u || kv_half || heads != kv_heads * 4u)
        return false;
      CUdeviceptr qd = dp(q), kcd = dp(kcache), vcd = dp(vcache), od = dp(out);
      int ti = static_cast<int>(n_tokens), pi = static_cast<int>(pos0);
      int hi = static_cast<int>(heads), kvi = static_cast<int>(kv_heads);
      int hdi = static_cast<int>(hd);
      float sc = scale;
      void* p[] = {&qd, &kcd, &vcd, &od, &ti, &pi, &hi, &kvi, &hdi, &sc};
      check(kuLaunchKernel(nvfp4_prefill_attn_, kv_heads, n_tokens, 1, 128, 1,
                           1, 0, nullptr, p, nullptr),
            "kuLaunchKernel nvfp4_prefill_attn");
      return true;
    }
    if (!amd_ || !q || !kcache || !vcache || !out || n_tokens == 0 ||
        heads == 0 || kv_heads == 0 || hd != 64u)
      return false;
    CUdeviceptr qd = dp(q), kd = dp(kcache), vd = dp(vcache), od = dp(out);
    int T = static_cast<int>(n_tokens), h = static_cast<int>(heads);
    int kvh = static_cast<int>(kv_heads), hd_i = static_cast<int>(hd);
    int pos = static_cast<int>(pos0), kh = kv_half ? 1 : 0;
    float sc = scale;
    void* p[] = {&qd, &kd, &vd, &od, &T, &h, &kvh, &hd_i, &pos, &sc, &kh};
    check(kuLaunchKernel(attention_prefill_gqa_h64_, heads, n_tokens, 1, 32, 1, 1,
                         0, nullptr, p, nullptr),
          "kuLaunchKernel attention_prefill_gqa_h64");
    return true;
  }

  bool prefill_attention_rope_quant(const float* q, const float* kt,
                                    const float* vt, void* kcache, void* vcache,
                                    float* out, const float* ropecs,
                                    uint32_t n_tokens, uint32_t pos0,
                                    uint32_t heads, uint32_t kv_heads,
                                    uint32_t hd, float scale, bool kv_half) override {
    if (amd_ || !nvfp4_prefill_attn_q_ || !prefill_nv4_ ||
        !q || !kt || !vt || !kcache || !vcache || !out || !ropecs ||
        n_tokens == 0 || heads == 0 || kv_heads == 0 || hd != 64u || kv_half ||
        heads != kv_heads * 4u)
      return false;
    const size_t qbytes = static_cast<size_t>(n_tokens) *
                          static_cast<size_t>(heads) * 40u;
    if (!prefill_xq_ || prefill_xq_->size() < qbytes + 64u)
      prefill_xq_ = alloc(qbytes + 64u);
    if (!prefill_xq_) return false;
    CUdeviceptr qd = dp(q), ktd = dp(kt), vtd = dp(vt);
    CUdeviceptr kcd = dp(kcache), vcd = dp(vcache), od = dp(out);
    CUdeviceptr qout = dp(prefill_xq_->data()), rcd = dp(ropecs);
    int ti = static_cast<int>(n_tokens), pi = static_cast<int>(pos0);
    int hi = static_cast<int>(heads), kvi = static_cast<int>(kv_heads);
    int hdi = static_cast<int>(hd);
    float sc = scale;
    void* p[] = {&qd, &ktd, &vtd, &kcd, &vcd, &od, &qout, &rcd,
                 &ti, &pi, &hi, &kvi, &hdi, &sc};
    check(kuLaunchKernel(nvfp4_prefill_attn_q_, kv_heads, n_tokens, 1, 128, 1,
                         1, 0, nullptr, p, nullptr),
          "kuLaunchKernel nvfp4_prefill_attn_q");
    prefill_xq_src_ = out;
    prefill_xq_cols_ = static_cast<uint64_t>(heads) * 64u;
    prefill_xq_T_ = n_tokens;
    return true;
  }

  bool copy_device_f32(void* dst, const void* src, uint64_t n) override {
    pack_src_ = nullptr;
    pack_wh_src_ = nullptr;
    if (!amd_ && nvfp4_copy_f32_) {
      if (!dst || !src || n == 0) return false;
      CUdeviceptr d = dp(dst), s = dp(src);
      int ni = static_cast<int>(n);
      unsigned grid = static_cast<unsigned>((n + 255u) / 256u);
      if (grid > 1024u) grid = 1024u;
      void* p[] = {&d, &s, &ni};
      check(kuLaunchKernel(nvfp4_copy_f32_, grid, 1, 1, 256, 1, 1, 0, nullptr,
                           p, nullptr),
            "kuLaunchKernel nvfp4_copy_f32");
      return true;
    }
    if (!amd_ || !dst || !src || n == 0 || !prefill_copy_f32_) return false;
    CUdeviceptr d = dp(dst), s = dp(src);
    int ni = static_cast<int>(n);
    unsigned grid = static_cast<unsigned>((n + 255u) / 256u);
    void* p[] = {&d, &s, &ni};
    check(kuLaunchKernel(prefill_copy_f32_, grid, 1, 1, 256, 1, 1, 0, nullptr, p, nullptr),
          "kuLaunchKernel prefill_copy_f32");
    return true;
  }

  bool embed_rows_q6k16(const void* w, const int* tok_dev, void* out,
                        uint32_t n, uint32_t k) override {
    pack_src_ = nullptr;
    pack_wh_src_ = nullptr;
    if (!amd_ || !w || !tok_dev || !out || n == 0 || k == 0 || !q6k_row_batch16_)
      return false;
    CUdeviceptr wd = dp(w), td = dp(tok_dev), yd = dp(out);
    int ni = static_cast<int>(n), ki = static_cast<int>(k);
    void* p[] = {&wd, &td, &yd, &ni, &ki};
    unsigned nb = (k + 255u) / 256u;
    check(kuLaunchKernel(q6k_row_batch16_, nb, n, 1, 256, 1, 1, 0, nullptr, p,
                         nullptr),
          "kuLaunchKernel q6k_row_batch16");
    return true;
  }

  bool has_head_pack16() const override {
    return amd_ && q6k_gemv_v2_i16_w32_ != nullptr;
  }

  bool embed_row_q6k16(const void* w, uint32_t row, float* out,
                       uint32_t k) override {
    if (!amd_ || !w || !out || k == 0 || !q6k_row16_) return false;
    CUdeviceptr wd = dp(w), yd = dp(out);
    int row_i = static_cast<int>(row), k_i = static_cast<int>(k);
    void* params[] = {&wd, &yd, &row_i, &k_i};
    const unsigned nb = (k + 255u) / 256u;
    const unsigned grid = (nb + 31u) / 32u;
    if (grid == 0) return false;
    check(kuLaunchKernel(q6k_row16_, grid, 1, 1, 32, 1, 1, 0, nullptr, params,
                         nullptr),
          "kuLaunchKernel q6k_row16");
    return true;
  }

  bool embed_row_q6k16_dev(const void* w, const int* row_dev, float* out,
                           uint32_t k) override {
    if (!amd_ || !w || !row_dev || !out || k == 0 || !q6k_row_dev16_)
      return false;
    CUdeviceptr wd = dp(w), rd = dp(row_dev), yd = dp(out);
    int k_i = static_cast<int>(k);
    void* params[] = {&wd, &rd, &yd, &k_i};
    const unsigned nb = (k + 255u) / 256u;
    if (q6k_row_dev16p_) {
      if (nb == 0) return false;
      check(kuLaunchKernel(q6k_row_dev16p_, nb, 1, 1, 256, 1, 1, 0, nullptr,
                           params, nullptr),
            "kuLaunchKernel q6k_row_dev16p");
      return true;
    }
    const unsigned grid = (nb + 31u) / 32u;
    if (grid == 0) return false;
    check(kuLaunchKernel(q6k_row_dev16_, grid, 1, 1, 32, 1, 1, 0, nullptr,
                         params, nullptr),
          "kuLaunchKernel q6k_row_dev16");
    return true;
  }

  bool nvfp4_decode_layer(
      const void* wq, const void* wk, const void* wv, const void* wo,
      const void* wg, const void* wu, const void* wd,
      const float* attn_gamma, const float* ffn_gamma,
      const float* next_attn_gamma, float* x, float* kc, float* vc,
      uint32_t n_embd, uint32_t n_ff, uint32_t q_dim, uint32_t kv_dim,
      uint32_t n_head, uint32_t n_head_kv, uint32_t head_dim,
      uint32_t pos, float eps, bool first, bool last) override {
    if (amd_ || !nvfp4_decode_ffn_q_ || !nvfp4_decode_down_q_ ||
        !nvfp4_dec_addnorm_q_ || !nvfp4_dec_norm_q_ ||
        !nvfp4_decode_qkv_omma_ || !nvfp4_gemv_r4s4b_ ||
        !rope_lut_ || rope_lut_hd_ != 64 ||
        static_cast<int>(pos) >= rope_lut_nctx_)
      return false;
    if (!wq || !wk || !wv || !wo || !wg || !wu || !wd || !x || !kc || !vc ||
        !attn_gamma || !ffn_gamma || (!last && !next_attn_gamma))
      return false;
    if (n_embd != 2048u || n_ff != 8192u || q_dim != 2048u || kv_dim != 512u ||
        n_head != 32u || n_head_kv != 8u || head_dim != 64u)
      return false;
    if (!nv4_layer_ws_) {
      nv4_layer_ws_ = alloc(static_cast<size_t>(32768u) * sizeof(float));
      if (!nv4_layer_ws_) return false;
    }
    CUdeviceptr pwg = 0, pwu = 0, pwd = 0, pwq = 0, pwk = 0, pwv = 0;
    if (!omma_weight(wq, 2048u, 2048u, 8, &pwq) ||
        !omma_weight(wk, 512u, 2048u, 8, &pwk) ||
        !omma_weight(wv, 512u, 2048u, 8, &pwv) ||
        !omma_weight(wg, 8192u, 2048u, 4, &pwg) ||
        !omma_weight(wu, 8192u, 2048u, 4, &pwu) ||
        !omma_weight(wd, 2048u, 8192u, 8, &pwd))
      return false;
    float* wsf = static_cast<float*>(nv4_layer_ws_->data());
    float* qgate_f = wsf + 4096;
    float* qh_f = wsf + 4608;
    float* q_f = wsf + 10240;
    float* attn_f = wsf + 12288;
    float* proj_f = wsf + 30720;

    CUdeviceptr xd = dp(x), qgd = dp(qgate_f), qhd = dp(qh_f);
    float eps_f = eps;
    if (first) {
      CUdeviceptr ad = dp(attn_gamma);
      void* p[] = {&xd, &ad, &qgd, &eps_f};
      check(kuLaunchKernel(nvfp4_dec_norm_q_, 1u, 1, 1, 512, 1, 1, 0,
                           nullptr, p, nullptr),
            "kuLaunchKernel nvfp4_dec_norm_q");
    }

    CUdeviceptr wo_d = dp(wo);
    CUdeviceptr q_d = dp(q_f);
    CUdeviceptr krow_d = dp(kc) + (size_t)pos * 512u * sizeof(float);
    CUdeviceptr vrow_d = dp(vc) + (size_t)pos * 512u * sizeof(float);
    CUdeviceptr rod = rope_lut_;
    int pos_i = static_cast<int>(pos);
    {
      void* p[] = {&pwq, &pwk, &pwv, &qgd, &q_d, &krow_d, &vrow_d,
                   &rod, &pos_i};
      check(kuLaunchKernel(nvfp4_decode_qkv_omma_, 192u, 1, 1, 128, 1, 1, 0,
                           nullptr, p, nullptr),
            "kuLaunchKernel nvfp4_decode_qkv_omma");
    }
    gqa_decode(q_f, kc, vc, pos + 1u, 32u, 8u, 64u, 0.125f, attn_f);
    {
      CUdeviceptr ad = dp(attn_f), yd = dp(proj_f);
      int ni = 2048, ki = 2048;
      float ws_f = 1.0f;
      void* p[] = {&wo_d, &ad, &yd, &ni, &ki, &ws_f};
      check(kuLaunchKernel(nvfp4_gemv_r4s4b_, 512u, 1, 1, 256, 1, 1, 0,
                           nullptr, p, nullptr),
            "kuLaunchKernel nvfp4_gemv_r4s4b o");
    }
    {
      CUdeviceptr pd = dp(proj_f);
      CUdeviceptr gd = dp(ffn_gamma);
      int clear_n = 128;
      void* p[] = {&xd, &pd, &xd, &gd, &qgd, &eps_f, &qhd, &clear_n};
      check(kuLaunchKernel(nvfp4_dec_addnorm_q_, 1u, 1, 1, 512, 1, 1, 0,
                           nullptr, p, nullptr),
            "kuLaunchKernel nvfp4_dec_addnorm_q");
    }
    {
      int ffn_tiles = 2;
      void* p[] = {&pwg, &pwu, &qgd, &qhd, &ffn_tiles};
      check(kuLaunchKernel(nvfp4_decode_ffn_q_, 256u, 1, 1, 128, 1, 1, 0,
                           nullptr, p, nullptr),
            "kuLaunchKernel nvfp4_decode_ffn_q");
    }
    {
      void* p[] = {&pwd, &qhd, &xd, &xd};
      check(kuLaunchKernel(nvfp4_decode_down_q_, 128u, 1, 1, 512, 1, 1, 0,
                           nullptr, p, nullptr),
            "kuLaunchKernel nvfp4_decode_down_q");
    }
    if (!last) {
      CUdeviceptr ad = dp(next_attn_gamma);
      void* p[] = {&xd, &ad, &qgd, &eps_f};
      check(kuLaunchKernel(nvfp4_dec_norm_q_, 1u, 1, 1, 512, 1, 1, 0,
                           nullptr, p, nullptr),
            "kuLaunchKernel nvfp4_dec_norm_q next");
    }
    return true;
  }

  bool bw_probe(const void* w, uint64_t bytes, void* out) override {
    if (!bw_read_ || !w || !out || bytes < 16) return false;
    CUdeviceptr wd = dp(w), od = dp(out);
    long n4 = static_cast<long>(bytes / 16u);
    void* params[] = {&wd, &n4, &od};
    unsigned grid = static_cast<unsigned>((sms_ > 0 ? sms_ : 40) * 8u);
    if (const char* e = std::getenv("KLLM_BW_GRID")) {
      int g = std::atoi(e);
      if (g > 0) grid = static_cast<unsigned>(g);
    }
    check(kuLaunchKernel(bw_read_, grid, 1, 1, 256, 1, 1, 0, nullptr, params,
                         nullptr),
          "kuLaunchKernel bw_read");
    return true;
  }

  bool argmax_to_device(const float* x, uint32_t n, int* out) override {
    if (!x || !out || n == 0 || !argmax_) return false;
    CUdeviceptr xd = dp(x), od = dp(out);
    int ni = static_cast<int>(n);
    void* params[] = {&xd, &ni, &od};
    CUfunction af = (amd_ && argmax_v2_) ? argmax_v2_
                    : (argmax_f32_ ? argmax_f32_ : argmax_);
    const unsigned athr = (amd_ || argmax_f32_) ? 1024u : 256u;
    check(kuLaunchKernel(af, 1, 1, 1, athr, 1, 1, 0, nullptr, params,
                         nullptr),
          "kuLaunchKernel argmax_to_device");
    return true;
  }

  void fill_zero(void* p, size_t bytes) override {
    if (bytes) check(kuMemsetD8(dp(p), 0, bytes), "kuMemsetD8");
  }

  // Legacy engine ops (hyper-connection / DeltaNet / mixture of experts) are
  // not part of the dense llama path this backend implements.
  void gated_add(float* out, const float* x, const float* gate, uint64_t n,
                 uint32_t n_tokens) override {
    if (n == 0 || n_tokens == 0) return;
    CUdeviceptr od = dp(out), xd = dp(x), gd = dp(gate);
    int ni = static_cast<int>(n), nt = static_cast<int>(n_tokens);
    void* params[] = {&od, &xd, &gd, &ni, &nt};
    const uint64_t total = n * n_tokens;
    const unsigned grid = static_cast<unsigned>(std::min<uint64_t>((total + 255) / 256, 4096));
    check(kuLaunchKernel(gated_add_, grid, 1, 1, 256, 1, 1, 0, nullptr, params, nullptr),
          "kuLaunchKernel gated_add");
  }

  void weighted_sum(const float* d, const float* w, uint32_t n_slots, uint64_t n, float* out,
                    const uint32_t* order = nullptr) override {
    if (n == 0 || n_slots == 0) return;
    if (!weighted_sum_) throw std::runtime_error("weighted_sum: legacy kernel not in cubin");
    if (n_slots > 16) throw std::runtime_error("weighted_sum: too many slots");
    KllmWeightedHost ww{};
    for (uint32_t s = 0; s < n_slots; ++s) {
      const uint32_t slot = order ? order[s] : s;
      ww.slot[s] = static_cast<int>(slot);
      ww.w[s] = w[slot];
    }
    CUdeviceptr dd = dp(d), od = dp(out);
    int ni = static_cast<int>(n), ns = static_cast<int>(n_slots);
    void* params[] = {&dd, &od, &ni, &ns, &ww};
    const unsigned grid = static_cast<unsigned>(std::min<uint64_t>((n + 255) / 256, 1024));
    check(kuLaunchKernel(weighted_sum_, grid, 1, 1, 256, 1, 1, 0, nullptr, params, nullptr),
          "kuLaunchKernel weighted_sum");
  }

  void hc_lo_post(float* lo, float* out, uint32_t n_lo, uint32_t n_tail, float scale,
                  uint32_t n_tokens) override {
    if (n_tokens == 0) return;
    CUdeviceptr ld = dp(lo), od = dp(out);
    int nl = static_cast<int>(n_lo), nt = static_cast<int>(n_tail);
    int ntk = static_cast<int>(n_tokens);
    float sc = scale;
    void* params[] = {&ld, &od, &nl, &nt, &sc, &ntk};
    const uint64_t total = static_cast<uint64_t>(n_tokens) * (n_lo + n_tail);
    const unsigned grid = static_cast<unsigned>(std::min<uint64_t>((total + 255) / 256, 1024));
    check(kuLaunchKernel(hc_lo_post_, grid, 1, 1, 256, 1, 1, 0, nullptr, params, nullptr),
          "kuLaunchKernel hc_lo_post");
  }

  void hc_mix(const float* xn, const float* gate, float* out, uint32_t hc, uint32_t n_embd,
              float scale, uint32_t n_tokens, bool fused = true) override {
    (void)fused;
    if (n_tokens == 0 || n_embd == 0) return;
    CUdeviceptr xd = dp(xn), gd = dp(gate), od = dp(out);
    int hci = static_cast<int>(hc), ni = static_cast<int>(n_embd);
    int ntk = static_cast<int>(n_tokens);
    float sc = scale;
    void* params[] = {&xd, &gd, &od, &hci, &ni, &sc, &ntk};
    const uint64_t total = static_cast<uint64_t>(n_tokens) * n_embd;
    const unsigned grid = static_cast<unsigned>(std::min<uint64_t>((total + 255) / 256, 1024));
    check(kuLaunchKernel(hc_mix_, grid, 1, 1, 256, 1, 1, 0, nullptr, params, nullptr),
          "kuLaunchKernel hc_mix");
  }

  void hc_combine(float* res, const float* block, const float* inject, uint32_t hc,
                  uint32_t n_embd, uint32_t n_tokens, uint32_t inj_stride) override {
    if (n_tokens == 0 || n_embd == 0) return;
    CUdeviceptr rd = dp(res), bd = dp(block), id = dp(inject);
    int hci = static_cast<int>(hc), ni = static_cast<int>(n_embd);
    int ntk = static_cast<int>(n_tokens), is = static_cast<int>(inj_stride);
    void* params[] = {&rd, &bd, &id, &hci, &ni, &ntk, &is};
    const uint64_t total = static_cast<uint64_t>(n_tokens) * hc * n_embd;
    const unsigned grid = static_cast<unsigned>(std::min<uint64_t>((total + 255) / 256, 1024));
    check(kuLaunchKernel(hc_combine_, grid, 1, 1, 256, 1, 1, 0, nullptr, params, nullptr),
          "kuLaunchKernel hc_combine");
  }

  bool hc_down_post(GGMLType type, const void* w, const float* x, float* lo,
                    uint64_t rows, uint64_t cols, uint32_t n_lo, float scale) override {
    if (type != GGMLType::Q8_0 || rows == 0 || cols == 0 || (cols % 32) != 0 ||
        rows > 65535)
      return false;
    CUdeviceptr wd = dp(w), xd = dp(x), ld = dp(lo);
    int ni = static_cast<int>(rows), ki = static_cast<int>(cols);
    int nl = static_cast<int>(n_lo);
    float sc = scale;
    void* params[] = {&wd, &xd, &ld, &ni, &ki, &nl, &sc};
    const unsigned grid = static_cast<unsigned>((rows * 32 + 127) / 128);
    check(kuLaunchKernel(q8_down_post_, grid, 1, 1, 128, 1, 1, 0, nullptr, params, nullptr),
          "kuLaunchKernel q8_down_post");
    return true;
  }

  bool hc_up_mix(GGMLType type, const void* w, const void* lo, const float* xn, float* out,
                 uint64_t rows, uint64_t cols, uint32_t hc, uint32_t n_embd, float scale) override {
    if (type != GGMLType::Q8_0 || hc != 4 || n_embd == 0 || cols == 0 || (cols % 32) != 0 ||
        rows != static_cast<uint64_t>(hc) * n_embd)
      return false;
    CUdeviceptr wd = dp(w), xd = dp(lo), nd = dp(xn), od = dp(out);
    int ni = static_cast<int>(n_embd), ki = static_cast<int>(cols);
    float sc = scale;
    void* params[] = {&wd, &xd, &nd, &od, &ni, &ki, &sc};
    const unsigned grid = static_cast<unsigned>((n_embd + 3) / 4);
    check(kuLaunchKernel(hc_up_mix_q8_, grid, 1, 1, 128, 1, 1, 0, nullptr, params, nullptr),
          "kuLaunchKernel hc_up_mix_q8");
    return true;
  }

  void deltanet_conv(const float* x, const float* kernel, float* window, float* out,
                     uint32_t channels, uint32_t ksize) override {
    if (channels == 0) return;
    CUdeviceptr xd = dp(x), wd = dp(kernel), sd = dp(window), yd = dp(out), snap = 0;
    int ti = 1, ci = static_cast<int>(channels), ki = static_cast<int>(ksize);
    void* params[] = {&xd, &sd, &wd, &yd, &snap, &ti, &ci, &ki};
    const unsigned grid = (channels + 255) / 256;
    check(kuLaunchKernel(ssm_conv_, grid, 1, 1, 256, 1, 1, 0, nullptr, params, nullptr),
          "kuLaunchKernel ssm_conv_silu");
  }

  void deltanet_step(const float* conv_out, const float* z, const float* ba,
                     const float* dt_bias, const float* a, const float* norm, float* ssm,
                     float* out, uint32_t nk, uint32_t nv, uint32_t S, float eps) override {
    if (nv == 0 || S == 0) return;
    if (S > 512) throw std::runtime_error("deltanet_step: state size exceeds 512");
    CUdeviceptr cd = dp(conv_out), zd = dp(z), bad = dp(ba), did = dp(dt_bias);
    CUdeviceptr ad = dp(a), nd = dp(norm), sd = dp(ssm), od = dp(out);
    int nki = static_cast<int>(nk), nvi = static_cast<int>(nv), si = static_cast<int>(S);
    float eps_f = eps;
    void* params[] = {&cd, &zd, &bad, &did, &ad, &nd, &sd, &od,
                      &nki, &nvi, &si, &eps_f};
    check(kuLaunchKernel(deltanet_step_, nv, 1, 1, S, 1, 1, 0, nullptr, params, nullptr),
          "kuLaunchKernel kllm_deltanet_step");
  }

  bool iq_params(GGMLType type, int& qcode, uint32_t& grid_off, bool& ksigns) const {
    qcode = static_cast<int>(type);
    ksigns = false;
    switch (type) {
      case GGMLType::IQ1_S:
      case GGMLType::IQ1_M: grid_off = iq::kGridIq1s_grid; return true;
      case GGMLType::IQ2_S: grid_off = iq::kGridIq2s_grid; return true;
      case GGMLType::IQ2_XS: grid_off = iq::kGridIq2xs_grid; ksigns = true; return true;
      case GGMLType::IQ2_XXS: grid_off = iq::kGridIq2xxs_grid; ksigns = true; return true;
      case GGMLType::IQ3_S: grid_off = iq::kGridIq3s_grid; return true;
      case GGMLType::IQ3_XXS: grid_off = iq::kGridIq3xxs_grid; ksigns = true; return true;
      case GGMLType::IQ4_XS: grid_off = iq::kGridKvalues_iq4nl; return true;
      default: return false;
    }
  }

  void launch_iq_gemv(int qcode, uint32_t grid_off, bool with_ksigns, const void* w,
                      const void* x, void* y, uint64_t rows, uint64_t cols, uint32_t count,
                      const KllmGroupOffs& offs) {
    if (rows == 0 || cols == 0 || count == 0) return;
    const int nb = static_cast<int>(cols / 256);
    if (nb <= 0) throw std::runtime_error("kuda IQ gemv: cols must be a multiple of 256");
    int G = 1;
    while (G < nb && G < 32) G <<= 1;
    CUdeviceptr wd = dp(w), xd = dp(x), yd = dp(y);
    CUdeviceptr table = dp(iq_tables_->data());
    CUdeviceptr aux = table + grid_off;
    CUdeviceptr ksigns = table + iq::kGridKsigns_iq2xs;
    int rows_i = static_cast<int>(rows), cols_i = static_cast<int>(cols);
    int count_i = static_cast<int>(count), qtype_i = qcode;
    KllmGroupOffs o = offs;
    if (qcode == static_cast<int>(GGMLType::IQ4_XS)) {
      if (count == 1) {
        const unsigned grid = static_cast<unsigned>((rows + 15) / 16);
        void* params[] = {&wd, &xd, &yd, &rows_i, &cols_i, &aux};
        check(kuLaunchKernel(iq4xs_warp2_, grid, 1, 1, 256, 1, 1, 0, nullptr,
                             params, nullptr),
              "kuLaunchKernel iq4xs gemv warp2");
        return;
      }
      if (!iq4xs_warp_) throw std::runtime_error("kuda IQ4_XS group: legacy kernel not in cubin");
      const unsigned grid =
          static_cast<unsigned>((rows * count + 7) / 8);
      void* params[] = {&wd, &xd, &yd, &rows_i, &cols_i, &count_i, &aux, &o};
      check(kuLaunchKernel(iq4xs_warp_, grid, 1, 1, 256, 1, 1, 0, nullptr, params,
                           nullptr),
            "kuLaunchKernel iq4xs gemv warp");
      return;
    }
    if (!iq_subwarp_) throw std::runtime_error("kuda IQ group: legacy kernel not in cubin");
    const uint64_t threads = rows * static_cast<uint64_t>(count) * static_cast<uint64_t>(G);
    const unsigned grid = static_cast<unsigned>((threads + 255) / 256);
    if (with_ksigns) {
      void* params[] = {&wd, &xd, &yd, &rows_i, &cols_i, &count_i,
                        &qtype_i, &aux, &ksigns, &o};
      check(kuLaunchKernel(iq_subwarp_, grid, 1, 1, 256, 1, 1, 0, nullptr, params, nullptr),
            "kuLaunchKernel iq gemv subwarp");
    } else {
      CUdeviceptr no_ksigns = 0;
      void* params[] = {&wd, &xd, &yd, &rows_i, &cols_i, &count_i,
                        &qtype_i, &aux, &no_ksigns, &o};
      check(kuLaunchKernel(iq_subwarp_, grid, 1, 1, 256, 1, 1, 0, nullptr, params, nullptr),
            "kuLaunchKernel iq gemv subwarp");
    }
  }

  bool has_ple_device() const override { return true; }

  void ple_gated_value(const float* key, const float* query, const float* value,
                       float* gated, uint32_t groups, uint32_t n) override {
    if (groups == 0 || n == 0) return;
    CUdeviceptr kd = dp(key), qd = dp(query), vd = dp(value), gd = dp(gated);
    int groups_i = static_cast<int>(groups), n_i = static_cast<int>(n);
    void* params[] = {&kd, &qd, &vd, &gd, &groups_i, &n_i};
    check(kuLaunchKernel(ple_gated_, groups, 1, 1, 512, 1, 1, 0, nullptr, params,
                         nullptr),
          "kuLaunchKernel ple_gated_value");
  }

  void ple_conv_add(float* hidden, const float* gated, const float* normalized,
                    const float* weights, float* history, uint32_t channels,
                    uint32_t dilation, uint32_t n_tokens) override {
    if (channels == 0 || dilation == 0 || n_tokens == 0) return;
    CUdeviceptr hd = dp(hidden), gd = dp(gated), nd = dp(normalized);
    CUdeviceptr wd = dp(weights), sd = dp(history);
    int channels_i = static_cast<int>(channels), dilation_i = static_cast<int>(dilation);
    int tokens_i = static_cast<int>(n_tokens);
    const unsigned grid = static_cast<unsigned>((channels + 255) / 256);
    void* params[] = {&hd, &gd, &nd, &wd, &sd,
                      &channels_i, &dilation_i, &tokens_i};
    check(kuLaunchKernel(ple_conv_, grid, 1, 1, 256, 1, 1, 0, nullptr, params,
                         nullptr),
          "kuLaunchKernel ple_conv_add");
  }

  void register_host(void*, size_t) override {}
  void unregister_host(void*) override {}
  bool is_device_addressable(const void* p) const override {
    if (is_tagged(p)) return true;
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    const uint64_t lo = shared_lo_.load(std::memory_order_acquire);
    const uint64_t hi = shared_hi_.load(std::memory_order_acquire);
    return lo != 0 && a >= lo && a < hi;
  }

 private:
  CUdevice dev_ = 0;
  CUcontext ctx_ = nullptr;
  CUmodule mod_ = nullptr;
  int cc_ = 0;
  int sms_ = 0;
  bool amd_ = false;
  bool norm_fusion_ = false;
  int raw_warp_cap_ = 2048;
  int raw_block_ = 512;
  int fused_warp_cap_ = 3072;
  int fused_block_ = 256;
  bool pack16_ = false;
  bool kv_half_ = false;
  CUdeviceptr rope_lut_ = 0;
  int rope_lut_nctx_ = 0;
  int rope_lut_hd_ = 0;
  std::unique_ptr<Buffer> nv4_layer_ws_;
  std::shared_ptr<std::atomic<uint64_t>> live_ = std::make_shared<std::atomic<uint64_t>>(0);
  std::shared_ptr<AllocRegistry> regs_ = std::make_shared<AllocRegistry>();
  mutable std::mutex shared_mu_;
  std::vector<SharedRange> shared_;
  std::atomic<uint64_t> shared_lo_{0};
  std::atomic<uint64_t> shared_hi_{0};
  std::unique_ptr<Buffer> xbuf_;
  std::unique_ptr<Buffer> argbuf_;
  std::unique_ptr<Buffer> iq_tables_;
  std::unique_ptr<Buffer> scalarbuf_;
  std::unique_ptr<Buffer> stage_;
  std::unique_ptr<Buffer> prefill_xh_;
  std::unique_ptr<Buffer> prefill_wh_;
  std::unique_ptr<Buffer> prefill_xq_;
  const void* prefill_xq_src_ = nullptr;
  uint64_t prefill_xq_cols_ = 0;
  uint32_t prefill_xq_T_ = 0;
  bool prefill_nv4_ = false;
  struct Nv4Pack { const void* src; uint64_t rows; uint64_t cols; int warps;
                   std::unique_ptr<Buffer> buf; };
  std::vector<Nv4Pack> nv4_packs_;
  const void* pack_src_ = nullptr;
  const void* pack_wh_src_ = nullptr;
  uint32_t pack_wh_T_ = 0, pack_wh_K_ = 0;
  uint32_t pack_T_ = 0, pack_K_ = 0;
  int pack_kind_ = 0;
  CUfunction gemv_q4k_ = nullptr, gemv_q6k_ = nullptr;
  CUfunction q4k_gemvr_ = nullptr, q6k_gemvr_ = nullptr;
  CUfunction q4k_gemv3r_ = nullptr, q6k_gemv3r_ = nullptr;
  CUfunction q4q6k_gemv3r_ = nullptr, q6k_rowr_ = nullptr;
  CUfunction qkv_an_ = nullptr, qkv_an_2560_ = nullptr;
  CUfunction gemma_ffn_an_ = nullptr, gemma_ple_gate_ = nullptr;
  CUfunction qkv46_an_ = nullptr, qkv46_an_2560_ = nullptr;
  CUfunction ffn_an_ = nullptr, ffn_an_2560_ = nullptr;
  CUfunction rms_rope_qk_ = nullptr, argmax_f32_ = nullptr;
  CUfunction argmax_v2_ = nullptr;
  CUfunction q6k_row_dev_ = nullptr;
  CUfunction q6k_row16_ = nullptr, q6k_row_dev16_ = nullptr;
  CUfunction q6k_row_dev16p_ = nullptr;
  CUfunction q4k_gemm_bt_ = nullptr, q6k_gemm_bt_ = nullptr;
  CUfunction q4k_gemm_bt2_ = nullptr, q4k_gemm_bt16_ = nullptr;
  CUfunction q4k_gemm_bt20_ = nullptr, q4k_gemm_bt20f_ = nullptr;
  CUfunction q4k_gate_up_bt20_ = nullptr;
  CUfunction q4k_gate_up4_bt20f_ = nullptr;
  CUfunction q4k_gemm_r4t10_ = nullptr;
  CUfunction q4k_gemm_r4t11_ = nullptr;
  CUfunction q4k_gemm_r4t12_ = nullptr;
  CUfunction q4k_gemm_r4t13_ = nullptr;
  CUfunction q4k_gemm_r4t14_ = nullptr;
  CUfunction q4k_gemm_r4t15_ = nullptr;
  CUfunction q4k_gemm_r4t16_ = nullptr;
  CUfunction q4k_gemm_r4t17_ = nullptr;
  CUfunction q4k_gemm_r4t18_ = nullptr;
  CUfunction q4k_gemm_r4t19_ = nullptr;
  CUfunction q4k_gate_up4t10_ = nullptr;
  CUfunction q4k_gate_up4t11_ = nullptr;
  CUfunction q4k_gate_up4t12_ = nullptr;
  CUfunction q4k_gate_up4t13_ = nullptr;
  CUfunction q4k_gate_up4t14_ = nullptr;
  CUfunction q4k_gate_up4t15_ = nullptr;
  CUfunction q4k_gate_up4t16_ = nullptr;
  CUfunction q4k_gate_up4t17_ = nullptr;
  CUfunction q4k_gate_up4t18_ = nullptr;
  CUfunction q4k_gate_up4t19_ = nullptr;
  CUfunction q6k_gemm_bt2_ = nullptr, q6k_gemm_bt16_ = nullptr;
  CUfunction q6k_gemm_bt20_ = nullptr, q6k_gemm_bt20f_ = nullptr;
  CUfunction prefill_rope_q_ = nullptr, prefill_rope_kv_ = nullptr;
  CUfunction attention_prefill_gqa_h64_ = nullptr;
  CUfunction prefill_copy_f32_ = nullptr;
  CUfunction q6k_gemm_bt39f_ = nullptr;
  CUfunction prefill_pack_q4k_x_ = nullptr;
  CUfunction prefill_pack_q6k_x_ = nullptr;
  CUfunction prefill_pack_wmma_x_ = nullptr;
  CUfunction q4k_gemm_wmma_ = nullptr;
  CUfunction rmsadd_pack_wh_ = nullptr;
  CUfunction silu_mul_pack_ = nullptr;
  CUfunction q4k_gemm_wmma_k4_ = nullptr;
  CUfunction q4k_qkv_wmma_ = nullptr;
  CUfunction q4k_qkv_wmma_k4_ = nullptr;
  CUdeviceptr pack_w_ = 0;
  CUfunction q6k_row_batch16_ = nullptr;
  CUfunction q4k_gemv16_ = nullptr, q6k_gemv16_ = nullptr;
  CUfunction q6k_gemv_v2_k2_ = nullptr;
  CUfunction q6k_gemv_v2_r2_ = nullptr;
  CUfunction q6k_gemv_v2_shx_ = nullptr;
  CUfunction q6k_gemv_v2_shx64_ = nullptr;
  CUfunction q6k_gemv_v2_i16_ = nullptr;
  CUfunction q6k_gemv_v2_nox_ = nullptr, q6k_gemv_v2_ld_ = nullptr;
  CUfunction q6k_gemv_v2_opt_ = nullptr, q6k_gemv_res_opt_ = nullptr;
  CUfunction q6k_gemv_v2_w32_ = nullptr;
  CUfunction q6k_gemv_res_w32_ = nullptr;
  CUfunction q6k_gemv_res_hw_ = nullptr;
  CUfunction q6k_gemv_v2_i1664_ = nullptr;
  CUfunction q6k_gemv_v2_i16_w32_ = nullptr;
  CUfunction q6k_gemv_v2_i16_w32_sx_ = nullptr;
  CUfunction q6k_gemv_v2_i16_w32_sx_u2_ = nullptr;
  CUfunction q6k_gemv_v2_i16_w32_sx_u2_norm_ = nullptr;
  CUfunction q6k_gemv_v2_i16_w32_sx_u2_norm_arg_ = nullptr;
  CUfunction argmax_q6k_embed_ = nullptr;
  std::unique_ptr<Buffer> argmax_scr_;
  CUfunction q6k_gemv_v2_i16_w32_sx_u4_ = nullptr;
  CUfunction q6k_gemv_v2_i16_w32_sx_u2_v64_ = nullptr;
  CUfunction q6k_gemv_v2_i16_w32_sx_u2_v80_ = nullptr;
  CUfunction q6k_gemv_v2_i16_w32_u2_ = nullptr;
  CUfunction q6k_gemv_v2_i16_w32_u4_ = nullptr;
  CUfunction q6k_gemv_res_w32_u2_ = nullptr;
  CUfunction bw_read_ = nullptr;
  CUfunction nvfp4_decode_ffn_q_ = nullptr;
  CUfunction nvfp4_decode_down_q_ = nullptr;
  CUfunction nvfp4_dec_addnorm_q_ = nullptr;
  CUfunction nvfp4_dec_norm_q_ = nullptr;
  CUfunction nvfp4_decode_qkv_omma_ = nullptr;
  CUfunction q4k_qkv_norm_rope16_ = nullptr, q4k_gate_silu_norm16_ = nullptr;
  CUfunction q4k_qkv_norm_rope_cs_ = nullptr, rope_prep_ = nullptr;
  CUfunction q4k_qkv_q6v_norm_rope_ = nullptr;
  std::unique_ptr<Buffer> ropecs_buf_;
  int rope_cs_pos_ = -1;
  const void* rope_cs_ff_ = nullptr;
  CUfunction q4k_gemv_res16_ = nullptr, q6k_gemv_res16_ = nullptr;
  CUfunction q4k_gemv_norm_ = nullptr, q4k_gemv_silu_ = nullptr;
  CUfunction q4k_gemv_silu_g_ = nullptr;
  CUfunction q4k_gate_seq_norm_ = nullptr;
  CUfunction q4k_gate_seq_ = nullptr;
  CUfunction q4k_gate_2phase_ = nullptr;
  CUfunction q4k_gemv_res_shx_ = nullptr, q6k_gemv_res_shx_ = nullptr;
  CUfunction rms_rope_qkv_ = nullptr, gemv_f32_gelu_ = nullptr;
  CUfunction gqa_opt_ = nullptr, gqa2_opt_ = nullptr;
  CUfunction gqa3_opt_ = nullptr, gqa3_hd64_opt_ = nullptr;
  CUfunction q5k_row_fast_ = nullptr;
  int gqa3_warp_cap_ = 0, gqa3_hd64_warp_cap_ = 0;
  std::unique_ptr<Buffer> rope_cs_;
  CUfunction add_ = nullptr, silu_ = nullptr, rmsnorm_ = nullptr, rope_ = nullptr;
  CUfunction gqa_ = nullptr, argmax_ = nullptr;
  CUfunction rope_neox_ = nullptr, scale_ = nullptr, gelu_ = nullptr;
  CUfunction rms_add_ = nullptr, rms_add_scale_norm_ = nullptr, gemv_f32_ = nullptr;
  CUfunction gemv_bf16_ = nullptr, gated_add_ = nullptr, weighted_sum_ = nullptr;
  CUfunction hc_lo_post_ = nullptr, hc_mix_ = nullptr, hc_combine_ = nullptr;
  CUfunction q8_down_post_ = nullptr, hc_up_mix_q8_ = nullptr;
  CUfunction deltanet_step_ = nullptr, ssm_conv_ = nullptr;
  CUfunction q4k_gemv_ = nullptr, q6k_gemv_ = nullptr;
  CUfunction q4k_gemv3p_ = nullptr, add_rms_norm_ = nullptr;
  CUfunction add_rmsnorm_rows_ = nullptr;
  CUfunction q4k_gate_silu_ = nullptr;
  CUfunction q4k_gemv_res_ = nullptr, q6k_gemv_res_ = nullptr;
  CUfunction q4k_gemv_res_wide_ = nullptr;
  CUfunction q4k_gemv_res2_ = nullptr;
  CUfunction q4k_gemv3p_norm_ = nullptr, q4k_gate_silu_norm_ = nullptr;
  CUfunction q4k_gate_silu_norm_wide_ = nullptr;
  CUfunction q4k_qkv_norm_rope_ = nullptr;
  CUfunction q6k_gemv_v2_ = nullptr;
  CUfunction llama_forward_ = nullptr;
  CUfunction q6k_row_ = nullptr;
  CUfunction llama_qkv_attn_ = nullptr;
  CUfunction llama_back_ = nullptr;
  CUfunction llama_qkv_v_ = nullptr;
  CUfunction llama_o_gate_ = nullptr;
  CUfunction q4k_qkv_rope_x_ = nullptr;
  CUfunction q4k_gate_silu_x_ = nullptr;
  std::unique_ptr<Buffer> bar_buf_;
  uint32_t bar_seq_ = 0;
  CUfunction rope_qk_ = nullptr, gqa2_ = nullptr;
  CUfunction gqa_h64_ = nullptr;
  CUfunction gqa_h64_2p_ = nullptr;
  CUfunction gqa_h64_32_ = nullptr;
  CUfunction attn_o_fuse_ = nullptr;
  CUfunction gate_down_fuse_ = nullptr;
  CUfunction q5k_gemv_ = nullptr, q8_0_gemv_ = nullptr;
  CUfunction nvfp4_gemv_ = nullptr;
  CUfunction nvfp4_gemv3_ = nullptr;
  CUfunction nvfp4_gemv_shx_ = nullptr;
  CUfunction nvfp4_gemv3_shx_ = nullptr;
  CUfunction nvfp4_gate_silu_ = nullptr;
  CUfunction nvfp4_embed_row_ = nullptr;
  CUfunction nvfp4_embed_row_dev_ = nullptr;
  CUfunction nvfp4_gemv_rp_ = nullptr;
  CUfunction nvfp4_gemv3_rp_ = nullptr;
  CUfunction nvfp4_gate_silu_rp_ = nullptr;
  CUfunction nvfp4_embed_row_rp_ = nullptr;
  CUfunction nvfp4_embed_row_dev_rp_ = nullptr;
  CUfunction nvfp4_repack_ = nullptr;
  CUfunction nvfp4_gemv_r4s4_ = nullptr;
  CUfunction nvfp4_gemv_r2s2_ = nullptr;
  CUfunction nvfp4_gate_silu_base_ = nullptr;
  CUfunction nvfp4_gemv_flat4_ = nullptr;
  CUfunction nvfp4_gemv_r4s8_ = nullptr;
  CUfunction nvfp4_gemv_r8s4_ = nullptr;
  CUfunction nvfp4_qkv_norm_rope_ = nullptr;
  CUfunction nvfp4_qkv_rope_ = nullptr;
  CUfunction nvfp4_gemv_r4s4_rp_ = nullptr;
  CUfunction nvfp4_gemv_flat4_rp_ = nullptr;
  CUfunction nvfp4_gate_silu_rp2_ = nullptr;
  CUfunction nvfp4_qkv_rope_rp_ = nullptr;
  CUfunction nvfp4_gemv_dbg_ = nullptr;
  CUfunction nvfp4_gemv_dbgx_ = nullptr;
  CUfunction nvfp4_gemv_dbgn_ = nullptr;
  CUfunction nvfp4_gemv_sx_ = nullptr;
  CUfunction nvfp4_gemv_r16s4_ = nullptr;
  CUfunction nvfp4_gemv_r4s4b_ = nullptr;
  CUfunction nvfp4_gemv_r8s4b_ = nullptr;
  CUfunction nvfp4_gemv_flat4_b_ = nullptr;
  CUfunction nvfp4_qkv_rope_b_ = nullptr;
  CUfunction nvfp4_gemm_bt_ = nullptr;
  CUfunction nvfp4_quant_rows_ = nullptr;
  CUfunction nvfp4_gemm_omma_ = nullptr;
  CUfunction nvfp4_repack_omma_ = nullptr;
  CUfunction nvfp4_gemm_omma3_ = nullptr;
  CUfunction nvfp4_ffn_gate_up_silu_ = nullptr;
  CUfunction nvfp4_add_rmsnorm_quant_ = nullptr;
  CUfunction nvfp4_silu_mul_quant_ = nullptr;
  CUfunction nvfp4_prefill_attn_q_ = nullptr;
  CUfunction nvfp4_prefill_rope_kv_ = nullptr;
  CUfunction nvfp4_prefill_attn_ = nullptr;
  CUfunction nvfp4_copy_f32_ = nullptr;
  CUfunction nvfp4_gemv_add_res_ss_ = nullptr;
  CUfunction nvfp4_gate_silu_norm_k_ = nullptr;
  std::unique_ptr<Buffer> nv4_ss_;
  bool nvfp4_rp_ = false;
  CUfunction q5k_gemv_fast_ = nullptr;
  CUfunction iq1s_gemv_ = nullptr, iq1m_gemv_ = nullptr, iq2s_gemv_ = nullptr;
  CUfunction iq2xs_gemv_ = nullptr, iq2xxs_gemv_ = nullptr;
  CUfunction iq3s_gemv_ = nullptr, iq3xxs_gemv_ = nullptr, iq4xs_gemv_ = nullptr;
  CUfunction iq_subwarp_ = nullptr;
  CUfunction iq4xs_warp_ = nullptr;
  CUfunction iq4xs_warp2_ = nullptr;
  CUfunction ple_gated_ = nullptr;
  CUfunction ple_conv_ = nullptr;
};

}  // namespace

std::unique_ptr<Backend> make_kuda_backend(const char* cubin) {
  try {
    return std::unique_ptr<Backend>(new KudaBackend(cubin));
  } catch (const std::exception& e) {
    std::fprintf(stderr, "kllm: kuda backend unavailable: %s\n", e.what());
    return nullptr;
  }
}

bool kuda_available() { return make_kuda_backend(nullptr) != nullptr; }

}  // namespace kllm
