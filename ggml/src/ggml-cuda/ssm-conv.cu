#include "common-context.cuh"
#include "common-launch.cuh"
#include "convert.cuh"
#include "ssm-conv.cuh"
#include "unary.cuh"

// T: the type of the input and the result, the weights and the bias are F32
template <typename T, bool apply_silu, size_t split_d_inner, size_t d_conv>
static __global__ void ssm_conv(const T * src0_ptr, const float * src1_ptr,
                                const float * bias_ptr,
                                const int src0_nb0, const int src0_nb1, const int src0_nb2, const int src1_nb1,
                                T * dst_ptr, const int dst_nb0, const int dst_nb1, const int dst_nb2,
                                const int64_t n_t) {
    ggml_cuda_pdl_lc();
    const T     * GGML_CUDA_RESTRICT src0 = src0_ptr;
    const float * GGML_CUDA_RESTRICT src1 = src1_ptr;
    const float * GGML_CUDA_RESTRICT bias = bias_ptr;
    T           * GGML_CUDA_RESTRICT dst  = dst_ptr;
    GGML_UNUSED(src0_nb0);
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;

    const T *     x_block = (const T *) ((const char *) src0 + bidx * src0_nb2 + bidy * split_d_inner * src0_nb1);
    const float * w_block = (const float *) ((const char *) src1 + bidy * split_d_inner * src1_nb1);
    T *           y_block = (T *) ((char *) dst + bidx * dst_nb2 + bidy * split_d_inner * dst_nb0);

    const int stride_x = src0_nb1 / sizeof(T);
    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(T);

    float x[d_conv] = { 0.0f };
    float w[d_conv] = { 0.0f };

    ggml_cuda_pdl_sync();
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }

    float b = bias != nullptr ? bias[bidy * split_d_inner + tid] : 0.0f;

    for (int64_t i = 0; i < n_t; i++) {
        float sumf = 0.0f;

        if (i == 0) {
            for (size_t j = 0; j < d_conv; j++) {
                x[j] = ggml_cuda_cast<float>(x_block[tid * stride_x + j]);
            }
        } else {
            x[(i - 1) % d_conv] = ggml_cuda_cast<float>(x_block[tid * stride_x + i + d_conv - 1]);
        }

#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += x[(i + j) % d_conv] * w[j];
        }
        sumf += b;
        y_block[i * stride_y + tid] = ggml_cuda_cast<T>(apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf);
    }
}

template <typename T, bool apply_silu, size_t split_d_inner, size_t d_conv, int64_t split_n_t>
static __global__ void ssm_conv_long_token(const T * __restrict__ src0, const float * __restrict__ src1,
                                           const float * __restrict__ bias,
                                           const int src0_nb0, const int src0_nb1, const int src0_nb2,
                                           const int src1_nb1, T * __restrict__ dst, const int dst_nb0,
                                           const int dst_nb1, const int dst_nb2, const int64_t n_t) {
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;
    const int bidz = blockIdx.z;

    const T *     x_block = (const T *) ((const char *) src0 + bidx * src0_nb2 + bidy * split_d_inner * src0_nb1 +
                                         bidz * split_n_t * src0_nb0);
    const float * w_block = (const float *) ((const char *) src1 + bidy * split_d_inner * src1_nb1);
    T *           y_block =
        (T *) ((char *) dst + bidx * dst_nb2 + bidz * split_n_t * dst_nb1 + bidy * split_d_inner * dst_nb0);

    const int stride_x = src0_nb1 / sizeof(T);
    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(T);

    const int64_t local_n_t = min(split_n_t, n_t - bidz * split_n_t);
    const int     n_cols    = d_conv - 1 + split_n_t;

    extern __shared__ float smem[];

    constexpr int load_cols   = d_conv - 1 + split_n_t;
    constexpr int total_elems = split_d_inner * load_cols;
    int row = tid / load_cols;
    int col = tid % load_cols;
#pragma unroll
    for (int idx = 0; idx < total_elems; idx += split_d_inner) {
        if (row < (int)split_d_inner) {
            smem[row * n_cols + col] = ggml_cuda_cast<float>(x_block[row * stride_x + col]);
        }

        col += split_d_inner;
        row += col / load_cols;
        col  = col % load_cols;
        if ((size_t) idx >= total_elems - tid - split_d_inner) {
            break;
        }
    }
    __syncthreads();

    // Load weights into registers (done once, small)
    float w[d_conv] = { 0.0f };
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }

    float b = bias != nullptr ? bias[bidy * split_d_inner + tid] : 0.0f;

    // Compute from shared memory
    for (int64_t i = 0; i < local_n_t; i++) {
        float sumf = 0.0f;
#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += smem[tid * n_cols + i + j] * w[j];
        }
        sumf += b;
        y_block[i * stride_y + tid] = ggml_cuda_cast<T>(apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf);
    }
}

// the arithmetic of ssm_conv<T, true, ...>, column k of [window | x] is read from where it is stored
// the window is rounded to T as the copy of the state to T does
static constexpr int64_t conv_state_seg = 64;

template <typename T, size_t split_d_inner, size_t d_conv>
static __global__ void ssm_conv_state(const ggml_cuda_ssm_conv_state<T> args, const float * w_ptr, const int src1_nb1,
                                      T * dst, const int dst_nb1, const int dst_nb2, const int64_t n_t) {
    ggml_cuda_pdl_lc();
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;

    const int64_t t_begin = (int64_t) blockIdx.z * conv_state_seg;
    const int64_t t_end   = min(n_t, t_begin + conv_state_seg);
    if (t_begin >= n_t) {
        return;
    }

    const int64_t c = (int64_t) bidy * split_d_inner + tid;

    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(T);

    const float * w_block = w_ptr + bidy * split_d_inner * stride_w;
    T *           y_block = (T *) ((char *) dst + bidx * dst_nb2) + bidy * split_d_inner;
    const float * s_seq   = args.state + bidx * args.state_ss + c * args.state_sc;
    const T *     x_seq   = args.x + bidx * args.x_ss + c;

    float x[d_conv] = { 0.0f };
    float w[d_conv] = { 0.0f };

    ggml_cuda_pdl_sync();
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }

    // only tile 0 reads window columns, and reads them before writing the state store
    float win[d_conv - 1];
    if (t_begin == 0) {
#pragma unroll
        for (size_t j = 0; j < d_conv - 1; j++) {
            const int64_t jc = args.cols ? args.cols[bidx * args.cols_ss + j] : j;
            win[j] = ggml_cuda_cast<float>(ggml_cuda_cast<T>(s_seq[jc * args.state_sj]));
        }
    }

    const auto col = [&](const int64_t k) -> float {
        return k < (int64_t) d_conv - 1 ? win[k] : ggml_cuda_cast<float>(x_seq[(k - ((int64_t) d_conv - 1)) * args.x_st]);
    };

    const float b = 0.0f;

    for (int64_t i = t_begin; i < t_end; i++) {
        float sumf = 0.0f;

        if (i == t_begin) {
            for (size_t j = 0; j < d_conv; j++) {
                x[(i + j) % d_conv] = col(i + j);
            }
        } else {
            x[(i - 1) % d_conv] = col(i + d_conv - 1);
        }

#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += x[(i + j) % d_conv] * w[j];
        }
        sumf += b;
        y_block[i * stride_y + tid] = ggml_cuda_cast<T>(ggml_cuda_op_silu_single(sumf));
    }

    if (t_begin > 0) {
        return;
    }
    float *       store = args.store + bidx * args.store_ss + c * args.store_sc;
    const int64_t first = (int64_t) d_conv - 1 + n_t - args.n_dst;
    for (int64_t k = 0; k < args.n_dst; k++) {
        store[k * args.store_sj] = col(first + k);
    }
}

template <typename T>
void ggml_cuda_op_ssm_conv_state(ggml_backend_cuda_context & ctx, const ggml_cuda_ssm_conv_state<T> & args, const ggml_tensor * conv_w, ggml_tensor * silu_dst) {
    const int64_t nc  = conv_w->ne[0];
    const int64_t nr  = silu_dst->ne[0];
    const int64_t n_t = silu_dst->ne[1];
    const int64_t n_s = silu_dst->ne[2];

    const int threads = 128;

    GGML_ASSERT(nc == 4 && nr % threads == 0);
    GGML_ASSERT(args.n_dst >= 1 && args.n_dst <= nc - 1 + n_t);
    GGML_ASSERT(n_t <= conv_state_seg || args.n_dst <= n_t);
    GGML_ASSERT(conv_w->type == GGML_TYPE_F32 && conv_w->nb[0] == sizeof(float));
    GGML_ASSERT(silu_dst->nb[0] == sizeof(T));

    const dim3 blocks(n_s, nr / threads, (n_t + conv_state_seg - 1) / conv_state_seg);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks, threads, 0, ctx.stream());
    ggml_cuda_kernel_launch(ssm_conv_state<T, threads, 4>, launch_params, args, (const float *) conv_w->data, (int) conv_w->nb[1],
                            (T *) silu_dst->data, (int) silu_dst->nb[1], (int) silu_dst->nb[2], n_t);
}

static inline bool nv_opt_ssm_conv_shfl() { return nv_opt_global(); }

template <bool apply_silu>
static __device__ __forceinline__ float ssm_conv_act_sm60(float x) {
    if constexpr (apply_silu) {
        float e, r;
        asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(x * -1.4426950408889634f));
        asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.0f + e));
        return x * r;
    }
    return x;
}

template <bool apply_silu>
static __global__ void __launch_bounds__(256, 2)
ssm_conv_shfl_f4_sm60(const float * __restrict__ src0_ptr, const float * __restrict__ src1_ptr,
                      const float * __restrict__ bias_ptr,
                      const int src0_nb1, const int src0_nb2, const int src1_nb1,
                      float * __restrict__ dst_ptr, const int dst_nb1, const int dst_nb2,
                      const int64_t n_t) {
#if NV130
    constexpr int C_TILE = 32;
    constexpr int T_TILE = 128;
    constexpr int WARPS  = 8;
    constexpr int CPW    = C_TILE / WARPS;

    __shared__ float tile[T_TILE][C_TILE + 1];

    const int     lane    = threadIdx.x;
    const int     warp    = threadIdx.y;
    const int     bidx    = blockIdx.x;
    const int     c0      = blockIdx.y * C_TILE;
    const int64_t tc0     = (int64_t) blockIdx.z * T_TILE;
    const int64_t t_off   = lane * 4;
    const int     valid_t = (int) min((int64_t) T_TILE, n_t - tc0);
    if (valid_t <= 0) {
        return;
    }

    const int64_t stride_x = src0_nb1 / (int) sizeof(float);
    const int64_t stride_w = src1_nb1 / (int) sizeof(float);
    const int64_t stride_y = dst_nb1  / (int) sizeof(float);

    const float * x_seq = (const float *) ((const char *) src0_ptr + (int64_t) bidx * src0_nb2);
    float *       y_seq = (float *)       ((char *)       dst_ptr  + (int64_t) bidx * dst_nb2);

    float  w0[CPW], w1[CPW], w2[CPW], w3[CPW], bv[CPW];
    float  h_raw[CPW];
    float4 xv[CPW];

#pragma unroll
    for (int k = 0; k < CPW; ++k) {
        const int     c  = c0 + warp + k * WARPS;
        const float * wp = src1_ptr + (int64_t) c * stride_w;
        w0[k] = __ldg(wp + 0);
        w1[k] = __ldg(wp + 1);
        w2[k] = __ldg(wp + 2);
        w3[k] = __ldg(wp + 3);
        bv[k] = bias_ptr != nullptr ? __ldg(bias_ptr + c) : 0.0f;

        const float * xp0 = x_seq + (int64_t) c * stride_x + tc0;
        h_raw[k] = (lane < 3) ? __ldg(xp0 + lane) : 0.0f;

        const float * xp = xp0 + 3 + t_off;
        if (t_off + 3 < valid_t) {
            if (((uintptr_t) xp & 15) == 0) {
                xv[k] = *reinterpret_cast<const float4 *>(xp);
            } else {
                xv[k] = make_float4(__ldg(xp + 0), __ldg(xp + 1), __ldg(xp + 2), __ldg(xp + 3));
            }
        } else {
            xv[k].x = (t_off + 0 < valid_t) ? __ldg(xp + 0) : 0.0f;
            xv[k].y = (t_off + 1 < valid_t) ? __ldg(xp + 1) : 0.0f;
            xv[k].z = (t_off + 2 < valid_t) ? __ldg(xp + 2) : 0.0f;
            xv[k].w = (t_off + 3 < valid_t) ? __ldg(xp + 3) : 0.0f;
        }
    }

#pragma unroll
    for (int k = 0; k < CPW; ++k) {
        const int    lc   = warp + k * WARPS;
        const float  h_m3 = __shfl_sync(0xffffffffu, h_raw[k], 0);
        const float  h_m2 = __shfl_sync(0xffffffffu, h_raw[k], 1);
        const float  h_m1 = __shfl_sync(0xffffffffu, h_raw[k], 2);
        const float4 x    = xv[k];

        float p_m3 = __shfl_up_sync(0xffffffffu, x.y, 1);
        float p_m2 = __shfl_up_sync(0xffffffffu, x.z, 1);
        float p_m1 = __shfl_up_sync(0xffffffffu, x.w, 1);
        if (lane == 0) {
            p_m3 = h_m3;
            p_m2 = h_m2;
            p_m1 = h_m1;
        }

        tile[t_off + 0][lc] = ssm_conv_act_sm60<apply_silu>(fmaf(p_m3, w0[k], fmaf(p_m2, w1[k], fmaf(p_m1, w2[k], fmaf(x.x, w3[k], bv[k])))));
        tile[t_off + 1][lc] = ssm_conv_act_sm60<apply_silu>(fmaf(p_m2, w0[k], fmaf(p_m1, w1[k], fmaf(x.x,  w2[k], fmaf(x.y, w3[k], bv[k])))));
        tile[t_off + 2][lc] = ssm_conv_act_sm60<apply_silu>(fmaf(p_m1, w0[k], fmaf(x.x,  w1[k], fmaf(x.y,  w2[k], fmaf(x.z, w3[k], bv[k])))));
        tile[t_off + 3][lc] = ssm_conv_act_sm60<apply_silu>(fmaf(x.x,  w0[k], fmaf(x.y,  w1[k], fmaf(x.z,  w2[k], fmaf(x.w, w3[k], bv[k])))));
    }
    __syncthreads();

    for (int t = warp; t < valid_t; t += WARPS) {
        y_seq[(tc0 + t) * stride_y + c0 + lane] = tile[t][lane];
    }
#else
    GGML_UNUSED_VARS(src0_ptr, src1_ptr, bias_ptr, src0_nb1, src0_nb2, src1_nb1, dst_ptr, dst_nb1, dst_nb2, n_t);
    NO_DEVICE_CODE;
#endif
}

template void ggml_cuda_op_ssm_conv_state<float>(ggml_backend_cuda_context &, const ggml_cuda_ssm_conv_state<float> &, const ggml_tensor *, ggml_tensor *);
template void ggml_cuda_op_ssm_conv_state<nv_bfloat16>(ggml_backend_cuda_context &, const ggml_cuda_ssm_conv_state<nv_bfloat16> &, const ggml_tensor *, ggml_tensor *);

template <typename T, bool apply_silu>
static void ssm_conv_cuda(const T * src0, const float * src1, const float * bias, const int src0_nb0, const int src0_nb1,
                          const int src0_nb2, const int src1_nb1, T * dst, const int dst_nb0, const int dst_nb1,
                          const int dst_nb2, const int64_t nc, const int64_t nr, const int64_t n_t,
                          const int64_t n_s, const int cc, cudaStream_t stream) {
    const int threads = 128;
    GGML_ASSERT(nr % threads == 0);

    if constexpr (std::is_same_v<T, float>) {
        if (nv_is_130(cc) && nv_opt_ssm_conv_shfl() && nc == 4 && n_t > 32 && dst_nb0 == (int) sizeof(float)) {
            const dim3 blocks(n_s, (nr + 31) / 32, (n_t + 127) / 128);
            const dim3 block_dims(32, 8, 1);
            ssm_conv_shfl_f4_sm60<apply_silu><<<blocks, block_dims, 0, stream>>>(
                src0, src1, bias, src0_nb1, src0_nb2, src1_nb1, dst, dst_nb1, dst_nb2, n_t);
            return;
        }
    }

    auto launch_kernel = [&](auto NC) {
        constexpr int kNC = decltype(NC)::value;
        if (n_t <= 32) {
            const dim3 blocks(n_s, (nr + threads - 1) / threads, 1);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks, threads, 0, stream);
            ggml_cuda_kernel_launch(ssm_conv<T, apply_silu, threads, kNC>, launch_params, src0, src1, bias, src0_nb0, src0_nb1,
                                                                        src0_nb2, src1_nb1, dst, dst_nb0, dst_nb1, dst_nb2, n_t);
        } else {
            const int64_t split_n_t = 32;
            dim3          blocks(n_s, (nr + threads - 1) / threads, (n_t + split_n_t - 1) / split_n_t);
            const size_t  smem_size = threads * (kNC - 1 + split_n_t) * sizeof(float);
            ssm_conv_long_token<T, apply_silu, threads, kNC, split_n_t><<<blocks, threads, smem_size, stream>>>(
                src0, src1, bias, src0_nb0, src0_nb1, src0_nb2, src1_nb1, dst, dst_nb0, dst_nb1, dst_nb2, n_t);
        }
    };

    switch (nc) {
        case 2:  launch_kernel(std::integral_constant<int, 2 >{}); break;
        case 3:  launch_kernel(std::integral_constant<int, 3 >{}); break;
        case 4:  launch_kernel(std::integral_constant<int, 4 >{}); break;
        case 5:  launch_kernel(std::integral_constant<int, 5 >{}); break;
        case 7:  launch_kernel(std::integral_constant<int, 7 >{}); break;
        case 9:  launch_kernel(std::integral_constant<int, 9 >{}); break;
        case 15: launch_kernel(std::integral_constant<int, 15>{}); break;
        default: GGML_ABORT("Only support kernel sizes 2, 3, 4, 5, 7, 9, 15 right now.");
    }
}

void ggml_cuda_op_ssm_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * bias_add_node, ggml_tensor * silu_dst) {
    const struct ggml_tensor * src0 = dst->src[0];  // conv_x
    const struct ggml_tensor * src1 = dst->src[1];  // conv1d.weight
    const bool fuse_bias = bias_add_node != nullptr;
    const bool fuse_silu = silu_dst != nullptr;

    // bias always comes with silu.
    GGML_ASSERT(!fuse_bias || fuse_silu);

    // The bias (when fused) is the non-conv operand of the ADD node.
    const struct ggml_tensor * bias = fuse_bias ? (bias_add_node->src[0] == dst ? bias_add_node->src[1] : bias_add_node->src[0]) : nullptr;

    // When fusing, write to silu_dst (the node downstream references).
    const struct ggml_tensor * out = fuse_silu ? silu_dst : dst;

    const int64_t nc  = src1->ne[0];                // d_conv
    const int64_t nr  = src0->ne[1];                // d_inner
    const int64_t n_t = out->ne[1];                 // tokens per sequence
    const int64_t n_s = out->ne[2];                 // number of sequences in the batch

    GGML_ASSERT(out->ne[0] == nr);
    GGML_ASSERT(src0->nb[0] == ggml_element_size(src0));
    GGML_ASSERT(src1->nb[0] == sizeof(float));
    GGML_ASSERT(src0->nb[1] == src0->ne[0] * ggml_element_size(src0));

    const float * src1_d = (const float *) src1->data;
    const float * bias_d = fuse_bias ? (const float *) bias->data : nullptr;
    cudaStream_t  stream = ctx.stream();

    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(out->type == src0->type);
    if (fuse_bias) {
        GGML_ASSERT(bias->type == GGML_TYPE_F32);
        GGML_ASSERT(ggml_is_contiguous(bias));
        GGML_ASSERT(ggml_nelements(bias) == nr);
    }

    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    auto launch = [&](auto type_tag) {
        using T = decltype(type_tag);
        const T * src0_d = (const T *) src0->data;
        T *       dst_d  = (T *) out->data;
        if (fuse_silu) {
            ssm_conv_cuda<T, true>(src0_d, src1_d, bias_d, src0->nb[0], src0->nb[1], src0->nb[2], src1->nb[1], dst_d, out->nb[0], out->nb[1],
                                   out->nb[2], nc, nr, n_t, n_s, cc, stream);
        } else {
            ssm_conv_cuda<T, false>(src0_d, src1_d, bias_d, src0->nb[0], src0->nb[1], src0->nb[2], src1->nb[1], dst_d, out->nb[0], out->nb[1],
                                    out->nb[2], nc, nr, n_t, n_s, cc, stream);
        }
    };

    switch (src0->type) {
        case GGML_TYPE_F32:  launch(float{});       break;
        case GGML_TYPE_BF16: launch(nv_bfloat16{}); break;
        default: GGML_ABORT("unsupported type %s", ggml_type_name(src0->type));
    }
}
