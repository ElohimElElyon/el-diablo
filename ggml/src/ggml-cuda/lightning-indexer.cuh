#include "common-context.cuh"

void ggml_cuda_lightning_indexer(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_lightning_indexer_supported(int device, const ggml_tensor * dst);
bool ggml_cuda_lightning_indexer_fused_f16(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * q,
        const ggml_tensor * k_src,
        const ggml_tensor * idxs,
        const ggml_tensor * mask,
        float w_val,
        ggml_tensor * dst);
