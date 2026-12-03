#pragma once

#include "common.cuh"

// NV130 (sm_60): Fused RMSNorm + Mul + NVFP4 activation even/odd pack.
// Writes both standard F32 mul output (for any non-NVFP4 consumers) and
// pre-packed NVFP4 activation scratch (consumed by following nv130-fp4 MUL_MAT).
bool ggml_cuda_try_rms_norm_fused_fp4_pack(ggml_backend_cuda_context & ctx,
                                           const ggml_cgraph *         cgraph,
                                           int                         i);
