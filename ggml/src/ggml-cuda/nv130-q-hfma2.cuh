#pragma once

#include "common.cuh"

// GP100 (NV130, sm_60) subnormal HFMA2 GEMM/MMID for Q8_0/Q4_0/Q4_K/Q5_K/Q6_K/IQ4_XS/IQ4_NL.
static constexpr __host__ __device__ bool ggml_cuda_is_q_hfma2_type(ggml_type type) {
    return type == GGML_TYPE_Q8_0   || type == GGML_TYPE_Q4_0   ||
           type == GGML_TYPE_Q4_K   || type == GGML_TYPE_Q5_K   || type == GGML_TYPE_Q6_K ||
           type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_IQ4_NL;
}

bool ggml_cuda_mul_mat_q_hfma2(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const ggml_tensor * gate = nullptr,
        ggml_glu_op glu_op = GGML_GLU_OP_SWIGLU, float glu_limit = 0.0f);

bool ggml_cuda_mul_mat_id_q_hfma2(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_tensor * gate = nullptr,
        ggml_glu_op glu_op = GGML_GLU_OP_SWIGLU, float glu_limit = 0.0f);

bool ggml_cuda_mul_mat_f16_pair(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w_a, const ggml_tensor * w_b, const ggml_tensor * src1,
        ggml_tensor * dst_a, ggml_tensor * dst_b);
