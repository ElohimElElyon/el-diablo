#pragma once

#include "nv130/common.cuh"

// NV130 (sm_60) native HFMA2 FP8 E4M3 GEMM (2 <= N <= 128) and
// NV130/NV168 (sm_60/sm_75) scaled FP8 -> F16 cuBLAS HGEMM (N > 128).
bool ggml_cuda_mul_mat_fp8_nv(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor *         src0,
        const ggml_tensor *         src1,
        ggml_tensor *               dst,
        const ggml_tensor *         weight_scale = nullptr);

// Returns true when weight_scale is a 2D/3D 128x128 block scale for F8_E4M3 weights.
bool ggml_cuda_fp8_is_block128(
        const ggml_tensor * w,
        const ggml_tensor * s,
        bool                is_mmid);

// NV130 (sm_60) native HFMA2 FP8 E4M3 block128 MUL_MAT and MUL_MAT_ID.
bool ggml_cuda_mul_mat_fp8_block128_nv(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor *         src0,
        const ggml_tensor *         src1,
        ggml_tensor *               dst,
        const ggml_tensor *         weight_scale,
        const ggml_tensor *         gate        = nullptr,
        const ggml_tensor *         gate_scale  = nullptr,
        ggml_glu_op                 glu_op      = GGML_GLU_OP_SWIGLU,
        float                       glu_limit   = 0.0f);

bool ggml_cuda_mul_mat_id_fp8_block128_nv(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor *         src0,
        const ggml_tensor *         src1,
        const ggml_tensor *         ids,
        ggml_tensor *               dst,
        const ggml_tensor *         weight_scale,
        const ggml_tensor *         gate        = nullptr,
        const ggml_tensor *         gate_scale  = nullptr,
        ggml_glu_op                 glu_op      = GGML_GLU_OP_SWIGLU,
        float                       glu_limit   = 0.0f);
