#include "common-context.cuh"

void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_op_top_k_sel_idx_blk4(ggml_backend_cuda_context & ctx, ggml_tensor * top_k, ggml_tensor * sel);
