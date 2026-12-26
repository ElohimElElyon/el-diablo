#pragma once

#include "nv130/common.cuh"

bool nv130_try_top_k_radix(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, cudaStream_t stream);
