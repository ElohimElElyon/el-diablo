#pragma once

#include "nv130/common.cuh"

// GP100 (NV130, sm_60) native HFMA2 GEMV/GEMM + fused GLU for GGML_TYPE_FQ4_256
// (Muse-Glimmer-1.5 fractional_q4 gs=256: w = (q + o) * d, 4.125 bpw).
bool ggml_cuda_mul_mat_fq4(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst,
        const ggml_tensor * gate = nullptr,
        ggml_glu_op glu_op = GGML_GLU_OP_SWIGLU,
        float glu_limit = 0.0f);

// Fused multi-projection N=1 GEMV for 2..4 sibling FQ4_256 matrices sharing src1 (e.g. Muse Q+K+V+gate).
bool ggml_cuda_mul_mat_fq4_multi(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * n0,
        ggml_tensor * n1,
        ggml_tensor * n2 = nullptr,
        ggml_tensor * n3 = nullptr);
