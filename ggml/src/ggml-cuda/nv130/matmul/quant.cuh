#pragma once

#include "common.cuh"

// GP100 (NV130, sm_60) subnormal HFMA2 GEMM/MMID for Q8_0/Q4_0/Q4_K/Q5_K/Q6_K/IQ4_XS/IQ4_NL/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S/IQ1_S/IQ1_M/Q2_0.
static constexpr __host__ __device__ bool ggml_cuda_is_q_hfma2_type(ggml_type type) {
    return type == GGML_TYPE_Q8_0    || type == GGML_TYPE_Q4_0    ||
           type == GGML_TYPE_Q4_K    || type == GGML_TYPE_Q5_K    || type == GGML_TYPE_Q6_K ||
           type == GGML_TYPE_IQ4_XS  || type == GGML_TYPE_IQ4_NL  ||
           type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_IQ2_XS  ||
           type == GGML_TYPE_IQ2_S   || type == GGML_TYPE_IQ3_XXS ||
           type == GGML_TYPE_IQ3_S   || type == GGML_TYPE_IQ1_S   ||
           type == GGML_TYPE_IQ1_M   || type == GGML_TYPE_Q2_0;
}

static inline bool nv_opt_iq1_regy() {
    static const bool enabled = []() {
        const char * e = getenv("NV_OPT_IQ1_REGY");
        return !(e && e[0] == '0');
    }();
    return enabled;
}

static inline bool nv_opt_iq2x_regy() {
    static const bool enabled = []() {
        const char * e = getenv("NV_OPT_IQ2X_REGY");
        return !(e && e[0] == '0');
    }();
    return enabled;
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

bool ggml_cuda_mul_mat_q8_multi(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * mm0, const ggml_tensor * mm1, const ggml_tensor * mm2);

bool ggml_cuda_mul_mat_f16_regy_sm60(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

bool ggml_cuda_try_iq4_q8_smem_sm60(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const void * vy_q8_1, float * dst,
        int64_t ne00, int64_t ne01, int64_t ncols_dst,
        int64_t nb01_bytes, int64_t y_stride_b32, int64_t d_stride_col);
