#pragma once

#include "common.cuh"

// NV130 (sm_60) native HFMA2 FP8 E4M3 GEMM (2 <= N <= 128) and
// NV130/NV168 (sm_60/sm_75) scaled FP8 -> F16 cuBLAS HGEMM (N > 128).
bool ggml_cuda_mul_mat_fp8_nv(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor *         src0,
        const ggml_tensor *         src1,
        ggml_tensor *               dst,
        const ggml_tensor *         weight_scale = nullptr);
