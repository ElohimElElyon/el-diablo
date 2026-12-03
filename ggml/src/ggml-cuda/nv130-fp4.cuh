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
