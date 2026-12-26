#pragma once

#include "nv130/common.cuh"

bool ggml_cuda_fattn_gemm_can_use(int device, const ggml_tensor * dst);
void ggml_cuda_flash_attn_ext_gemm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_try_fattn_vec_f16_gqa_sm60(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_try_fattn_staged_pinned_sm60(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        void (*dispatch)(ggml_backend_cuda_context &, ggml_tensor *));
