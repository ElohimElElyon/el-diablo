#pragma once

#include "common.cuh"

// GP100 (NV130, sm_60) native HFMA2 NVFP4 / MXFP4 matrix multiplication.
// Returns true if handled, false to fall back to generic MMVQ/MMQ/cuBLAS.
bool ggml_cuda_mul_mat_fp4(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
    const ggml_tensor * weight_scale = nullptr,
    const ggml_tensor * gate = nullptr, const ggml_tensor * gate_scale = nullptr,
    ggml_glu_op glu_op = GGML_GLU_OP_SWIGLU, float glu_limit = 0.0f);

bool ggml_cuda_mul_mat_id_fp4(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
    const ggml_tensor * weight_scale = nullptr,
    const ggml_tensor * gate = nullptr, const ggml_tensor * gate_scale = nullptr,
    ggml_glu_op glu_op = GGML_GLU_OP_SWIGLU, float glu_limit = 0.0f);

bool ggml_cuda_mul_mat_fp4_pair(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0_a, const ggml_tensor * src0_b, const ggml_tensor * src1,
    ggml_tensor * dst_a, ggml_tensor * dst_b,
    const ggml_tensor * scale_a = nullptr, const ggml_tensor * scale_b = nullptr);

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
static inline cublasGemmAlgo_t nv130_select_hgemm_algo(int M, int N, int K) {
    if ((M & 63) != 0 || (K & 63) != 0 || N < 32) {
        return CUBLAS_GEMM_DEFAULT;
    }
    if (K <= 256 && M >= 2048 && N >= 512) {
        return CUBLAS_GEMM_ALGO2;
    }
    if (N < 256) {
        return (M >= 16384 && N < 128) ? CUBLAS_GEMM_DEFAULT : CUBLAS_GEMM_ALGO5;
    }
    if (N < 512) {
        return (M >= 4096) ? CUBLAS_GEMM_ALGO6 : CUBLAS_GEMM_ALGO5;
    }
    if (N > 1024) {
        if (M < 1024) return CUBLAS_GEMM_ALGO5;
        if (M < 2048) return CUBLAS_GEMM_DEFAULT;
        if (M <= 2048) return CUBLAS_GEMM_ALGO5;
        if (M >= 16384) return CUBLAS_GEMM_ALGO6;
        return CUBLAS_GEMM_ALGO3;
    }
    if (N > 512) {
        if (M >= 10240) return CUBLAS_GEMM_ALGO3;
        if (M >= 8192)  return CUBLAS_GEMM_ALGO2;
        if (M < 2048)   return CUBLAS_GEMM_ALGO5;
        return CUBLAS_GEMM_ALGO6;
    }
    // N == 512
    if (M >= 4608 && M <= 5632) {
        return CUBLAS_GEMM_ALGO2;
    }
    if (M > 5632 && M <= 6656) {
        return CUBLAS_GEMM_ALGO3;
    }
    if (M > 2048) {
        return CUBLAS_GEMM_ALGO6;
    }
    return CUBLAS_GEMM_ALGO5;
}
#endif

void ggml_cuda_nv130_f16_glu_to_f32(
    const half * d_f16, const half * g_f16, float * dst_f32,
    int M, int N, int ldd, ggml_glu_op glu_op, float glu_limit, cudaStream_t stream, int ldf16 = 0);

bool ggml_cuda_mul_mat_cublas_glu(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * up, const ggml_tensor * gate, ggml_tensor * glu);
