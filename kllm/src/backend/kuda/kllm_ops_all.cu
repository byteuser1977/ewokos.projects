// Aggregation TU for kllm_ops.cubin: the kllm-specific kernels plus KUDA's
// packed-layout IMMA Q4_K/Q6_K GEMV operators (same single-source kernels
// projects/llm runs on the GA10B, compiled here without KUDACC_* macros so
// the nvcc tensor-core path is selected), the gemma4 helper ops, and the
// raw-layout quantized GEMV / DeltaNet kernels the qwen4exp engine needs.
#include "kllm_kernels.cu"
#include "../../../../kuda/libs/kuda/ops/nvfp4_gemv.cu"
#include "../../../../kuda/libs/kuda/ops/q4k_gemv.cu"
#include "../../../../kuda/libs/kuda/ops/q6k_gemv.cu"
#include "../../../../kuda/libs/kuda/ops/q46k_gemv.cu"
#include "../../../../kuda/libs/kuda/ops/gemv_an.cu"
#include "kllm_gemma.cu"
#include "../../../../kuda/libs/kuda/ops/q6k_row.cu"
#include "../../../../kuda/libs/kuda/ops/rope_qk.cu"
#include "../../../../kuda/libs/kuda/ops/add_rmsnorm.cu"
#include "../../../../kuda/libs/kuda/ops/rms_rope_qk.cu"
#include "../../../../kuda/libs/kuda/ops/attention_decode_gqa.cu"
#include "../../../../kuda/libs/kuda/ops/argmax_f32.cu"
#include "../../../../kuda/libs/kuda/ops/gelu_mul.cu"
#include "../../../../kuda/libs/kuda/ops/rms_add.cu"
#include "../../../../kuda/libs/kuda/ops/rms_add_scale_norm.cu"
#include "../../../../kuda/libs/kuda/ops/gemv.cu"
#include "../../../../kuda/libs/kuda/ops/q5k_gemv.cu"
#include "../../../../kuda/libs/kuda/ops/q8_0_gemv.cu"
#include "../../../../kuda/libs/kuda/ops/iq1s_gemv.cu"
#include "../../../../kuda/libs/kuda/ops/iq1m_gemv.cu"
#include "../../../../kuda/libs/kuda/ops/iq2s_gemv.cu"
#include "../../../../kuda/libs/kuda/ops/iq2xs_gemv.cu"
#include "../../../../kuda/libs/kuda/ops/iq2xxs_gemv.cu"
#include "../../../../kuda/libs/kuda/ops/iq3s_gemv.cu"
#include "../../../../kuda/libs/kuda/ops/iq3xxs_gemv.cu"
#include "../../../../kuda/libs/kuda/ops/iq4xs_gemv.cu"
#include "../../../../kuda/libs/kuda/ops/ssm_conv.cu"

#include "kllm_group_gemv.cu"
#include "../../../../kuda/libs/kuda/ops/nvfp4_decode_omma.cu"

