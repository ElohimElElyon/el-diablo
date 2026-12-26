#include "common-context.cuh"
#include "moe-weighted-reduction.cuh"
#include "convert.cuh"

// T: type of the experts and of dst (float or nv_bfloat16), the sum is F32
template <typename T>
static __global__ void moe_weighted_reduction(const T *     __restrict__ experts,
                                              const float * __restrict__ expert_scale,
                                              const float * __restrict__ weights,
                                              T *           __restrict__ dst,
                                              const int64_t n_embd,
                                              const int     n_expert_used) {
    const int64_t token = blockIdx.x;
    const int64_t col   = (int64_t) blockIdx.y * blockDim.x + threadIdx.x;
    if (col >= n_embd) {
        return;
    }

    const uint64_t first_row   = (uint64_t) token * n_expert_used;
    const float    first_scale = expert_scale != nullptr ? expert_scale[first_row] : 1.0f;
    float          sum         = (ggml_cuda_cast<float>(experts[first_row * n_embd + col]) * first_scale) * weights[first_row];

    for (int expert = 1; expert < n_expert_used; ++expert) {
        const uint64_t row   = first_row + expert;
        const float   scale = expert_scale != nullptr ? expert_scale[row] : 1.0f;
        sum += (ggml_cuda_cast<float>(experts[row * n_embd + col]) * scale) * weights[row];
    }
    dst[token * n_embd + col] = ggml_cuda_cast<T>(sum);
}

static __global__ void moe_weighted_reduction_f4(const float4 * __restrict__ experts,
                                                 const float  * __restrict__ expert_scale,
                                                 const float  * __restrict__ weights,
                                                 float4       * __restrict__ dst,
                                                 const int64_t n_embd4,
                                                 const int     n_expert_used) {
    const int64_t token = blockIdx.x;
    const int64_t col4  = (int64_t) blockIdx.y * blockDim.x + threadIdx.x;

    __shared__ float sw[32];
    const uint64_t first_row = (uint64_t) token * n_expert_used;
    if (threadIdx.x < n_expert_used) {
        const float sc = expert_scale != nullptr ? __ldg(&expert_scale[first_row + threadIdx.x]) : 1.0f;
        sw[threadIdx.x] = sc * __ldg(&weights[first_row + threadIdx.x]);
    }
    __syncthreads();

    if (col4 >= n_embd4) {
        return;
    }

    const float4 * exp_ptr = experts + first_row * n_embd4 + col4;
    const float    w0      = sw[0];
    const float4   v0      = __ldg(exp_ptr);
    float4 sum = make_float4(v0.x * w0, v0.y * w0, v0.z * w0, v0.w * w0);

    for (int expert = 1; expert < n_expert_used; ++expert) {
        const float  we = sw[expert];
        const float4 ve = __ldg(exp_ptr + (int64_t) expert * n_embd4);
        sum.x = fmaf(ve.x, we, sum.x);
        sum.y = fmaf(ve.y, we, sum.y);
        sum.z = fmaf(ve.z, we, sum.z);
        sum.w = fmaf(ve.w, we, sum.w);
    }
    dst[token * n_embd4 + col4] = sum;
}

template <typename T>
static void launch_moe_weighted_reduction(const T *     experts,
                                          const float * expert_scale,
                                          const float * weights,
                                          T *           dst,
                                          int64_t       n_embd,
                                          int64_t       n_tokens,
                                          int           n_expert_used,
                                          cudaStream_t  stream) {
    constexpr int threads = 256;
    if constexpr (std::is_same_v<T, float>) {
        if ((n_embd & 3) == 0 && n_expert_used > 0 && n_expert_used <= 32 &&
            (((uintptr_t) experts | (uintptr_t) dst) & 15) == 0) {
            const int64_t n_embd4 = n_embd >> 2;
            const dim3 blocks(n_tokens, (n_embd4 + threads - 1) / threads, 1);
            moe_weighted_reduction_f4
                <<<blocks, threads, 0, stream>>>(
                    reinterpret_cast<const float4 *>(experts), expert_scale, weights,
                    reinterpret_cast<float4 *>(dst), n_embd4, n_expert_used);
            return;
        }
    }
    const dim3 blocks(n_tokens, (n_embd + threads - 1) / threads, 1);
    moe_weighted_reduction<T>
        <<<blocks, threads, 0, stream>>>(experts, expert_scale, weights, dst, n_embd, n_expert_used);
}

void ggml_cuda_op_moe_weighted_reduction(ggml_backend_cuda_context & ctx,
                                         const ggml_tensor *         experts,
                                         const ggml_tensor *         expert_scale,
                                         const ggml_tensor *         weights,
                                         ggml_tensor *               dst) {
    GGML_ASSERT(experts->type == GGML_TYPE_F32 || experts->type == GGML_TYPE_BF16);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(expert_scale == nullptr || expert_scale->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == experts->type);
    GGML_ASSERT(ggml_is_contiguous(experts));
    GGML_ASSERT(ggml_is_contiguous(weights));
    GGML_ASSERT(expert_scale == nullptr || ggml_is_contiguous(expert_scale));
    GGML_ASSERT(ggml_is_contiguous(dst));

    const int64_t n_embd        = experts->ne[0];
    const int64_t n_expert_used = experts->ne[1];
    const int64_t n_tokens      = experts->ne[2] * experts->ne[3];
    cudaStream_t  stream        = ctx.stream();

    const float * expert_scale_d = expert_scale ? (const float *) expert_scale->data : nullptr;
    if (experts->type == GGML_TYPE_BF16) {
        launch_moe_weighted_reduction((const nv_bfloat16 *) experts->data, expert_scale_d, (const float *) weights->data,
                                      (nv_bfloat16 *) dst->data, n_embd, n_tokens, (int) n_expert_used, stream);
    } else {
        launch_moe_weighted_reduction((const float *) experts->data, expert_scale_d, (const float *) weights->data,
                                      (float *) dst->data, n_embd, n_tokens, (int) n_expert_used, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}
