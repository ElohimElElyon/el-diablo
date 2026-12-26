#pragma once

// NV130 (sm_60) specialized F16 / BF16 / FP8 / F32 multi-row and split-K MMVF kernels.
// Included by mmvf.cu inside launch_mul_mat_vec_f_cuda<T, type_acc, ncols_dst>.

template <typename T, bool has_fusion, bool has_scale = false>
static __global__ void __launch_bounds__(64, 1) mul_mat_vec_f_mr4_sm60(
        const T * __restrict__ x_ptr, const float * __restrict__ y_ptr,
        const ggml_cuda_mm_fusion_args_device fusion, float * __restrict__ dst_ptr,
        const int ncols, const int nrows, const int stride_row,
        const uint3 channel_ratio, const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const uint3 sample_ratio, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst) {
#if NV130 && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const int row0 = (blockIdx.x * 2 + threadIdx.y) * 4;
    if (row0 >= nrows) {
        return;
    }
    const int tid = threadIdx.x;
    const int channel_dst = blockIdx.y;
    const int channel_x   = fastdiv((uint32_t) channel_dst, channel_ratio);
    const int channel_y   = channel_dst;
    const int sample_dst  = blockIdx.z;
    const int sample_x    = fastdiv((uint32_t) sample_dst, sample_ratio);
    const int sample_y    = sample_dst;

    const T     * x   = x_ptr   + int64_t(sample_x)  *stride_sample_x   + int64_t(channel_x)  *stride_channel_x   + int64_t(row0)*stride_row;
    const float * y   = y_ptr   + int64_t(sample_y)  *stride_sample_y   + int64_t(channel_y)  *stride_channel_y;
    float       * dst = dst_ptr + int64_t(sample_dst)*stride_sample_dst + int64_t(channel_dst)*stride_channel_dst;

    bool use_gate = false, use_bias = false, use_gate_bias = false, use_scale = false, use_gate_scale = false;
    ggml_glu_op glu_op = ggml_glu_op::GGML_GLU_OP_SWIGLU;
    float glu_limit = 0.0f;
    const T     * gate_x     = nullptr;
    const float * x_bias     = nullptr;
    const float * gate_bias  = nullptr;
    const float * x_scale    = nullptr;
    const float * gate_scale = nullptr;

    if constexpr (has_fusion) {
        use_gate       = fusion.gate != nullptr;
        use_bias       = fusion.x_bias != nullptr;
        use_gate_bias  = fusion.gate_bias != nullptr && use_gate;
        use_scale      = fusion.x_scale != nullptr;
        use_gate_scale = fusion.gate_scale != nullptr && use_gate;
        glu_op         = fusion.glu_op;
        glu_limit      = fusion.glu_limit;
        if (use_gate)       gate_x     = static_cast<const T *>(fusion.gate) + int64_t(sample_x)*stride_sample_x + int64_t(channel_x)*stride_channel_x + int64_t(row0)*stride_row;
        if (use_bias)       x_bias     = static_cast<const float *>(fusion.x_bias) + int64_t(sample_dst)*stride_sample_dst + int64_t(channel_dst)*stride_channel_dst;
        if (use_gate_bias)  gate_bias  = static_cast<const float *>(fusion.gate_bias) + int64_t(sample_dst)*stride_sample_dst + int64_t(channel_dst)*stride_channel_dst;
        if (use_scale)      x_scale    = static_cast<const float *>(fusion.x_scale);
        if (use_gate_scale) gate_scale = static_cast<const float *>(fusion.gate_scale);
    }

    half2 sumh2[4]      = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
    half2 sumh2_gate[4] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};

    if constexpr (std::is_same_v<T, ggml_fp8_e4m3_t>) {
        const int ncols16 = ncols >> 4;
        const float4 * y4 = (const float4 *) y;
        for (int col16 = tid; col16 < ncols16; col16 += 32) {
            const float4 f0 = y4[col16 * 4 + 0];
            const float4 f1 = y4[col16 * 4 + 1];
            const float4 f2 = y4[col16 * 4 + 2];
            const float4 f3 = y4[col16 * 4 + 3];
            const half2 hy0 = __float22half2_rn(make_float2(f0.x, f0.z));
            const half2 hy1 = __float22half2_rn(make_float2(f0.y, f0.w));
            const half2 hy2 = __float22half2_rn(make_float2(f1.x, f1.z));
            const half2 hy3 = __float22half2_rn(make_float2(f1.y, f1.w));
            const half2 hy4 = __float22half2_rn(make_float2(f2.x, f2.z));
            const half2 hy5 = __float22half2_rn(make_float2(f2.y, f2.w));
            const half2 hy6 = __float22half2_rn(make_float2(f3.x, f3.z));
            const half2 hy7 = __float22half2_rn(make_float2(f3.y, f3.w));
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const uint4 uw = *reinterpret_cast<const uint4 *>(x + int64_t(r) * stride_row + (col16 << 4));
                half2 hx0, hx1, hx2, hx3, hx4, hx5, hx6, hx7;
                no_fp8_e4m3x4_to_half2x2_eo_raw_finite(uw.x, hx0, hx1);
                no_fp8_e4m3x4_to_half2x2_eo_raw_finite(uw.y, hx2, hx3);
                no_fp8_e4m3x4_to_half2x2_eo_raw_finite(uw.z, hx4, hx5);
                no_fp8_e4m3x4_to_half2x2_eo_raw_finite(uw.w, hx6, hx7);
                sumh2[r] = __hfma2(hx0, hy0, sumh2[r]);
                sumh2[r] = __hfma2(hx1, hy1, sumh2[r]);
                sumh2[r] = __hfma2(hx2, hy2, sumh2[r]);
                sumh2[r] = __hfma2(hx3, hy3, sumh2[r]);
                sumh2[r] = __hfma2(hx4, hy4, sumh2[r]);
                sumh2[r] = __hfma2(hx5, hy5, sumh2[r]);
                sumh2[r] = __hfma2(hx6, hy6, sumh2[r]);
                sumh2[r] = __hfma2(hx7, hy7, sumh2[r]);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        const uint4 ug = *reinterpret_cast<const uint4 *>(gate_x + int64_t(r) * stride_row + (col16 << 4));
                        half2 hg0, hg1, hg2, hg3, hg4, hg5, hg6, hg7;
                        no_fp8_e4m3x4_to_half2x2_eo_raw_finite(ug.x, hg0, hg1);
                        no_fp8_e4m3x4_to_half2x2_eo_raw_finite(ug.y, hg2, hg3);
                        no_fp8_e4m3x4_to_half2x2_eo_raw_finite(ug.z, hg4, hg5);
                        no_fp8_e4m3x4_to_half2x2_eo_raw_finite(ug.w, hg6, hg7);
                        sumh2_gate[r] = __hfma2(hg0, hy0, sumh2_gate[r]);
                        sumh2_gate[r] = __hfma2(hg1, hy1, sumh2_gate[r]);
                        sumh2_gate[r] = __hfma2(hg2, hy2, sumh2_gate[r]);
                        sumh2_gate[r] = __hfma2(hg3, hy3, sumh2_gate[r]);
                        sumh2_gate[r] = __hfma2(hg4, hy4, sumh2_gate[r]);
                        sumh2_gate[r] = __hfma2(hg5, hy5, sumh2_gate[r]);
                        sumh2_gate[r] = __hfma2(hg6, hy6, sumh2_gate[r]);
                        sumh2_gate[r] = __hfma2(hg7, hy7, sumh2_gate[r]);
                    }
                }
            }
        }
    } else if constexpr (std::is_same_v<T, half>) {
        const int ncols8 = ncols >> 3;
        const float4 * y4 = (const float4 *) y;
        for (int col8 = tid; col8 < ncols8; col8 += 32) {
            const float4 f0 = y4[col8 * 2 + 0];
            const float4 f1 = y4[col8 * 2 + 1];
            const half2 hy0 = __float22half2_rn(make_float2(f0.x, f0.y));
            const half2 hy1 = __float22half2_rn(make_float2(f0.z, f0.w));
            const half2 hy2 = __float22half2_rn(make_float2(f1.x, f1.y));
            const half2 hy3 = __float22half2_rn(make_float2(f1.z, f1.w));
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const uint4 uw = *reinterpret_cast<const uint4 *>(x + int64_t(r) * stride_row + (col8 << 3));
                sumh2[r] = __hfma2(*reinterpret_cast<const half2 *>(&uw.x), hy0, sumh2[r]);
                sumh2[r] = __hfma2(*reinterpret_cast<const half2 *>(&uw.y), hy1, sumh2[r]);
                sumh2[r] = __hfma2(*reinterpret_cast<const half2 *>(&uw.z), hy2, sumh2[r]);
                sumh2[r] = __hfma2(*reinterpret_cast<const half2 *>(&uw.w), hy3, sumh2[r]);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        const uint4 ug = *reinterpret_cast<const uint4 *>(gate_x + int64_t(r) * stride_row + (col8 << 3));
                        sumh2_gate[r] = __hfma2(*reinterpret_cast<const half2 *>(&ug.x), hy0, sumh2_gate[r]);
                        sumh2_gate[r] = __hfma2(*reinterpret_cast<const half2 *>(&ug.y), hy1, sumh2_gate[r]);
                        sumh2_gate[r] = __hfma2(*reinterpret_cast<const half2 *>(&ug.z), hy2, sumh2_gate[r]);
                        sumh2_gate[r] = __hfma2(*reinterpret_cast<const half2 *>(&ug.w), hy3, sumh2_gate[r]);
                    }
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < 4; ++r) {
        float val = std::is_same_v<T, ggml_fp8_e4m3_t>
            ? no_fp8_reduce_h2_raw(sumh2[r])
            : (__low2float(sumh2[r]) + __high2float(sumh2[r]));
        val = warp_reduce_sum<32>(val);
        float gval = 0.0f;
        if constexpr (has_fusion) {
            if (use_gate) {
                gval = std::is_same_v<T, ggml_fp8_e4m3_t>
                    ? no_fp8_reduce_h2_raw(sumh2_gate[r])
                    : (__low2float(sumh2_gate[r]) + __high2float(sumh2_gate[r]));
                gval = warp_reduce_sum<32>(gval);
            }
        }
        if (tid == 0) {
            if constexpr (!has_fusion && has_scale) {
                val *= __ldg(static_cast<const float *>(fusion.x_scale));
            }
            if constexpr (has_fusion) {
                if (use_scale) val *= x_scale[0];
                if (use_bias)  val += x_bias[row0 + r];
                if (use_gate) {
                    if (use_gate_scale) gval *= gate_scale[0];
                    if (use_gate_bias)  gval += gate_bias[row0 + r];
                    switch (glu_op) {
                        case GGML_GLU_OP_SWIGLU:       val *= ggml_cuda_op_silu_single(gval); break;
                        case GGML_GLU_OP_GEGLU:        val *= ggml_cuda_op_gelu_single(gval); break;
                        case GGML_GLU_OP_SWIGLU_OAI:   val  = ggml_cuda_op_swiglu_oai_single(gval, val); break;
                        case GGML_GLU_OP_SWIGLU_CLAMP: val  = ggml_cuda_op_swiglu_clamp_single(gval, val, glu_limit); break;
                        default: break;
                    }
                }
            }
            dst[row0 + r] = val;
        }
    }
#else
    GGML_UNUSED_VARS(x_ptr, y_ptr, fusion, dst_ptr, ncols, nrows, stride_row,
        channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst);
#endif
}

template <int MR, int KSPLIT, bool has_scale>
static __global__ void __launch_bounds__(32 * KSPLIT, 2) mul_mat_vec_f_fp8_ksplit_sm60(
        const ggml_fp8_e4m3_t * __restrict__ x_ptr, const float * __restrict__ y_ptr,
        const ggml_cuda_mm_fusion_args_device fusion, float * __restrict__ dst_ptr,
        const int ncols, const int nrows, const int stride_row,
        const uint3 channel_ratio, const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const uint3 sample_ratio, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst) {
#if NV130 && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const int row0 = blockIdx.x * MR;
    if (row0 >= nrows) {
        return;
    }
    const int tid = threadIdx.x;
    const int w   = threadIdx.y;
    const int channel_dst = blockIdx.y;
    const int channel_x   = fastdiv((uint32_t) channel_dst, channel_ratio);
    const int channel_y   = channel_dst;
    const int sample_dst  = blockIdx.z;
    const int sample_x    = fastdiv((uint32_t) sample_dst, sample_ratio);
    const int sample_y    = sample_dst;

    const ggml_fp8_e4m3_t * x = x_ptr + int64_t(sample_x)*stride_sample_x + int64_t(channel_x)*stride_channel_x + int64_t(row0)*stride_row;
    const float           * y = y_ptr + int64_t(sample_y)*stride_sample_y + int64_t(channel_y)*stride_channel_y;
    float                 * dst = dst_ptr + int64_t(sample_dst)*stride_sample_dst + int64_t(channel_dst)*stride_channel_dst;

    const int ncols16 = ncols >> 4;
    const float4 * y4 = (const float4 *) y;
    half2 sumh2[MR];
#pragma unroll
    for (int r = 0; r < MR; ++r) {
        sumh2[r] = make_half2(0.0f, 0.0f);
    }
    for (int col16 = w * 32 + tid; col16 < ncols16; col16 += KSPLIT * 32) {
        const float4 f0 = __ldg(&y4[col16 * 4 + 0]);
        const float4 f1 = __ldg(&y4[col16 * 4 + 1]);
        const float4 f2 = __ldg(&y4[col16 * 4 + 2]);
        const float4 f3 = __ldg(&y4[col16 * 4 + 3]);
        const half2 hy0 = __float22half2_rn(make_float2(f0.x, f0.z));
        const half2 hy1 = __float22half2_rn(make_float2(f0.y, f0.w));
        const half2 hy2 = __float22half2_rn(make_float2(f1.x, f1.z));
        const half2 hy3 = __float22half2_rn(make_float2(f1.y, f1.w));
        const half2 hy4 = __float22half2_rn(make_float2(f2.x, f2.z));
        const half2 hy5 = __float22half2_rn(make_float2(f2.y, f2.w));
        const half2 hy6 = __float22half2_rn(make_float2(f3.x, f3.z));
        const half2 hy7 = __float22half2_rn(make_float2(f3.y, f3.w));
#pragma unroll
        for (int r = 0; r < MR; ++r) {
            const uint4 uw = __ldg(reinterpret_cast<const uint4 *>(x + int64_t(r) * stride_row + (col16 << 4)));
            half2 hx0, hx1, hx2, hx3, hx4, hx5, hx6, hx7;
            no_fp8_e4m3x4_to_half2x2_eo_raw_finite(uw.x, hx0, hx1);
            no_fp8_e4m3x4_to_half2x2_eo_raw_finite(uw.y, hx2, hx3);
            no_fp8_e4m3x4_to_half2x2_eo_raw_finite(uw.z, hx4, hx5);
            no_fp8_e4m3x4_to_half2x2_eo_raw_finite(uw.w, hx6, hx7);
            sumh2[r] = __hfma2(hx0, hy0, sumh2[r]);
            sumh2[r] = __hfma2(hx1, hy1, sumh2[r]);
            sumh2[r] = __hfma2(hx2, hy2, sumh2[r]);
            sumh2[r] = __hfma2(hx3, hy3, sumh2[r]);
            sumh2[r] = __hfma2(hx4, hy4, sumh2[r]);
            sumh2[r] = __hfma2(hx5, hy5, sumh2[r]);
            sumh2[r] = __hfma2(hx6, hy6, sumh2[r]);
            sumh2[r] = __hfma2(hx7, hy7, sumh2[r]);
        }
    }
    __shared__ float sm[MR][KSPLIT];
#pragma unroll
    for (int r = 0; r < MR; ++r) {
        const float v = warp_reduce_sum<32>(no_fp8_reduce_h2_raw(sumh2[r]));
        if (tid == 0) {
            sm[r][w] = v;
        }
    }
    __syncthreads();
    if (w == 0 && tid < MR) {
        float acc = 0.0f;
#pragma unroll
        for (int k = 0; k < KSPLIT; ++k) {
            acc += sm[tid][k];
        }
        if constexpr (has_scale) {
            acc *= __ldg(static_cast<const float *>(fusion.x_scale));
        }
        dst[row0 + tid] = acc;
    }
#else
    GGML_UNUSED_VARS(x_ptr, y_ptr, fusion, dst_ptr, ncols, nrows, stride_row,
        channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst);
#endif
}

template <int MR, int NWARPS, bool has_scale>
static __global__ void __launch_bounds__(32 * NWARPS, 1) mul_mat_vec_f_fp8_mr_sm60(
        const ggml_fp8_e4m3_t * __restrict__ x_ptr, const float * __restrict__ y_ptr,
        const ggml_cuda_mm_fusion_args_device fusion, float * __restrict__ dst_ptr,
        const int ncols, const int nrows, const int stride_row,
        const uint3 channel_ratio, const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const uint3 sample_ratio, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        half * __restrict__ peer_out = nullptr) {
#if NV130 && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const int row0 = (blockIdx.x * NWARPS + threadIdx.y) * MR;
    if (row0 >= nrows) {
        return;
    }
    const int tid = threadIdx.x;
    const int channel_dst = blockIdx.y;
    const int channel_x   = fastdiv((uint32_t) channel_dst, channel_ratio);
    const int channel_y   = channel_dst;
    const int sample_dst  = blockIdx.z;
    const int sample_x    = fastdiv((uint32_t) sample_dst, sample_ratio);
    const int sample_y    = sample_dst;

    const ggml_fp8_e4m3_t * x = x_ptr + int64_t(sample_x)*stride_sample_x + int64_t(channel_x)*stride_channel_x + int64_t(row0)*stride_row;
    const float           * y = y_ptr + int64_t(sample_y)*stride_sample_y + int64_t(channel_y)*stride_channel_y;
    float                 * dst = dst_ptr + int64_t(sample_dst)*stride_sample_dst + int64_t(channel_dst)*stride_channel_dst;

    const int ncols16 = ncols >> 4;
    const float4 * y4 = (const float4 *) y;
    half2 sumh2[MR];
#pragma unroll
    for (int r = 0; r < MR; ++r) {
        sumh2[r] = make_half2(0.0f, 0.0f);
    }
    for (int col16 = tid; col16 < ncols16; col16 += 32) {
        const float4 f0 = __ldg(&y4[col16 * 4 + 0]);
        const float4 f1 = __ldg(&y4[col16 * 4 + 1]);
        const float4 f2 = __ldg(&y4[col16 * 4 + 2]);
        const float4 f3 = __ldg(&y4[col16 * 4 + 3]);
        const half2 hy0 = __float22half2_rn(make_float2(f0.x, f0.z));
        const half2 hy1 = __float22half2_rn(make_float2(f0.y, f0.w));
        const half2 hy2 = __float22half2_rn(make_float2(f1.x, f1.z));
        const half2 hy3 = __float22half2_rn(make_float2(f1.y, f1.w));
        const half2 hy4 = __float22half2_rn(make_float2(f2.x, f2.z));
        const half2 hy5 = __float22half2_rn(make_float2(f2.y, f2.w));
        const half2 hy6 = __float22half2_rn(make_float2(f3.x, f3.z));
        const half2 hy7 = __float22half2_rn(make_float2(f3.y, f3.w));
#pragma unroll
        for (int r = 0; r < MR; ++r) {
            const uint4 uw = __ldg(reinterpret_cast<const uint4 *>(x + int64_t(r) * stride_row + (col16 << 4)));
            half2 hx0, hx1, hx2, hx3, hx4, hx5, hx6, hx7;
            no_fp8_e4m3x4_to_half2x2_eo_raw_finite(uw.x, hx0, hx1);
            no_fp8_e4m3x4_to_half2x2_eo_raw_finite(uw.y, hx2, hx3);
            no_fp8_e4m3x4_to_half2x2_eo_raw_finite(uw.z, hx4, hx5);
            no_fp8_e4m3x4_to_half2x2_eo_raw_finite(uw.w, hx6, hx7);
            sumh2[r] = __hfma2(hx0, hy0, sumh2[r]);
            sumh2[r] = __hfma2(hx1, hy1, sumh2[r]);
            sumh2[r] = __hfma2(hx2, hy2, sumh2[r]);
            sumh2[r] = __hfma2(hx3, hy3, sumh2[r]);
            sumh2[r] = __hfma2(hx4, hy4, sumh2[r]);
            sumh2[r] = __hfma2(hx5, hy5, sumh2[r]);
            sumh2[r] = __hfma2(hx6, hy6, sumh2[r]);
            sumh2[r] = __hfma2(hx7, hy7, sumh2[r]);
        }
    }
    __shared__ float s_row[16];
#pragma unroll
    for (int r = 0; r < MR; ++r) {
        float val = warp_reduce_sum<32>(no_fp8_reduce_h2_raw(sumh2[r]));
        if (tid == 0) {
            if constexpr (has_scale) {
                val *= __ldg(static_cast<const float *>(fusion.x_scale));
            }
            dst[row0 + r] = val;
            if constexpr (MR == 8 && NWARPS == 2) {
                if (peer_out != nullptr) {
                    s_row[threadIdx.y * 8 + r] = val;
                }
            }
        }
    }
    if constexpr (MR == 8 && NWARPS == 2) {
        if (peer_out != nullptr) {
            __syncthreads();
            if (threadIdx.y == 0 && tid < 4) {
                const int b = tid * 4;
                reinterpret_cast<uint2 *>(peer_out)[blockIdx.x * 4 + tid] =
                    nv130_ar_pack_f16_u2(s_row[b + 0], s_row[b + 1], s_row[b + 2], s_row[b + 3]);
            }
        }
    }
#else
    GGML_UNUSED_VARS(x_ptr, y_ptr, fusion, dst_ptr, ncols, nrows, stride_row,
        channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, peer_out);
#endif
}

template <int ncols_dst>
static __global__ void __launch_bounds__(256, 2) mul_mat_vec_bf16_row_sm60(
        const nv_bfloat16 * __restrict__ x_ptr, const float * __restrict__ y_ptr,
        float * __restrict__ dst_ptr,
        const int ncols, const int nrows,
        const int stride_row, const int stride_col_y, const int stride_col_dst,
        const uint3 channel_ratio, const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const uint3 sample_ratio, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst) {
#if NV130 && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const int row = blockIdx.x;
    if (row >= nrows) {
        return;
    }
    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    const int channel_dst = blockIdx.y;
    const int channel_x   = fastdiv((uint32_t) channel_dst, channel_ratio);
    const int sample_dst  = blockIdx.z;
    const int sample_x    = fastdiv((uint32_t) sample_dst, sample_ratio);

    const nv_bfloat16 * x   = x_ptr   + int64_t(sample_x)  *stride_sample_x   + int64_t(channel_x)  *stride_channel_x   + int64_t(row)*stride_row;
    const float       * y   = y_ptr   + int64_t(sample_dst)*stride_sample_y   + int64_t(channel_dst)*stride_channel_y;
    float             * dst = dst_ptr + int64_t(sample_dst)*stride_sample_dst + int64_t(channel_dst)*stride_channel_dst;

    float sum[ncols_dst];
#pragma unroll
    for (int c = 0; c < ncols_dst; ++c) sum[c] = 0.0f;

    const int ncols8 = ncols >> 3;
    for (int col8 = tid; col8 < ncols8; col8 += 256) {
        const uint4 uw = __ldg(reinterpret_cast<const uint4 *>(x + (col8 << 3)));
        const float2 w0 = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162 *>(&uw.x));
        const float2 w1 = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162 *>(&uw.y));
        const float2 w2 = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162 *>(&uw.z));
        const float2 w3 = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162 *>(&uw.w));
#pragma unroll
        for (int c = 0; c < ncols_dst; ++c) {
            const float4 * yc = reinterpret_cast<const float4 *>(y + int64_t(c) * stride_col_y);
            const float4 f0 = __ldg(&yc[col8 * 2 + 0]);
            const float4 f1 = __ldg(&yc[col8 * 2 + 1]);
            sum[c] = fmaf(w0.x, f0.x, sum[c]);
            sum[c] = fmaf(w0.y, f0.y, sum[c]);
            sum[c] = fmaf(w1.x, f0.z, sum[c]);
            sum[c] = fmaf(w1.y, f0.w, sum[c]);
            sum[c] = fmaf(w2.x, f1.x, sum[c]);
            sum[c] = fmaf(w2.y, f1.y, sum[c]);
            sum[c] = fmaf(w3.x, f1.z, sum[c]);
            sum[c] = fmaf(w3.y, f1.w, sum[c]);
        }
    }

    __shared__ float s_red[8][ncols_dst];
#pragma unroll
    for (int c = 0; c < ncols_dst; ++c) {
        float v = warp_reduce_sum<32>(sum[c]);
        if (lane_id == 0) s_red[warp_id][c] = v;
    }
    __syncthreads();
    if (tid < ncols_dst) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_red[w][tid];
        dst[int64_t(tid) * stride_col_dst + row] = tot;
    }
#else
    GGML_UNUSED_VARS(x_ptr, y_ptr, dst_ptr, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
        channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst);
#endif
}

template <int ncols_dst>
static __global__ void __launch_bounds__(128, 4) mul_mat_vec_f_row_nc_sm60(
        const half * __restrict__ x_ptr, const float * __restrict__ y_ptr,
        float * __restrict__ dst_ptr,
        const int ncols, const int nrows,
        const int stride_row, const int stride_col_y, const int stride_col_dst,
        const uint3 channel_ratio, const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const uint3 sample_ratio, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst) {
#if NV130 && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const int row = blockIdx.x;
    if (row >= nrows) {
        return;
    }
    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    const int channel_dst = blockIdx.y;
    const int channel_x   = fastdiv((uint32_t) channel_dst, channel_ratio);
    const int channel_y   = channel_dst;
    const int sample_dst  = blockIdx.z;
    const int sample_x    = fastdiv((uint32_t) sample_dst, sample_ratio);
    const int sample_y    = sample_dst;

    const half  * x   = x_ptr   + int64_t(sample_x)  *stride_sample_x   + int64_t(channel_x)  *stride_channel_x   + int64_t(row)*stride_row;
    const float * y   = y_ptr   + int64_t(sample_y)  *stride_sample_y   + int64_t(channel_y)  *stride_channel_y;
    float       * dst = dst_ptr + int64_t(sample_dst)*stride_sample_dst + int64_t(channel_dst)*stride_channel_dst;

    half2 sumh2[ncols_dst];
#pragma unroll
    for (int c = 0; c < ncols_dst; ++c) {
        sumh2[c] = make_half2(0.0f, 0.0f);
    }

    const int ncols8 = ncols >> 3;
    for (int col8 = tid; col8 < ncols8; col8 += 128) {
        const uint4 uw = __ldg(reinterpret_cast<const uint4 *>(x + (col8 << 3)));
        const half2 w0 = *reinterpret_cast<const half2 *>(&uw.x);
        const half2 w1 = *reinterpret_cast<const half2 *>(&uw.y);
        const half2 w2 = *reinterpret_cast<const half2 *>(&uw.z);
        const half2 w3 = *reinterpret_cast<const half2 *>(&uw.w);
#pragma unroll
        for (int c = 0; c < ncols_dst; ++c) {
            const float4 * yc = reinterpret_cast<const float4 *>(y + int64_t(c) * stride_col_y);
            const float4 f0 = __ldg(&yc[col8 * 2 + 0]);
            const float4 f1 = __ldg(&yc[col8 * 2 + 1]);
            sumh2[c] = __hfma2(w0, __float22half2_rn(make_float2(f0.x, f0.y)), sumh2[c]);
            sumh2[c] = __hfma2(w1, __float22half2_rn(make_float2(f0.z, f0.w)), sumh2[c]);
            sumh2[c] = __hfma2(w2, __float22half2_rn(make_float2(f1.x, f1.y)), sumh2[c]);
            sumh2[c] = __hfma2(w3, __float22half2_rn(make_float2(f1.z, f1.w)), sumh2[c]);
        }
    }

    __shared__ float s_red[4][ncols_dst];
#pragma unroll
    for (int c = 0; c < ncols_dst; ++c) {
        float v = __low2float(sumh2[c]) + __high2float(sumh2[c]);
        v = warp_reduce_sum<32>(v);
        if (lane_id == 0) {
            s_red[warp_id][c] = v;
        }
    }
    __syncthreads();
    if (tid < ncols_dst) {
        dst[int64_t(tid) * stride_col_dst + row] = s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid];
    }
#else
    GGML_UNUSED_VARS(x_ptr, y_ptr, dst_ptr, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
        channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst);
#endif
}

template <int ncols_dst>
static __global__ void __launch_bounds__(64, 1) mul_mat_vec_f_mr_nc_sm60(
        const half * __restrict__ x_ptr, const float * __restrict__ y_ptr,
        float * __restrict__ dst_ptr,
        const int ncols, const int nrows,
        const int stride_row, const int stride_col_y, const int stride_col_dst,
        const uint3 channel_ratio, const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const uint3 sample_ratio, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst) {
#if NV130 && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    constexpr int MR = (ncols_dst <= 4) ? 4 : 2;
    const int row0 = (blockIdx.x * 2 + threadIdx.y) * MR;
    if (row0 >= nrows) {
        return;
    }
    const int tid = threadIdx.x;
    const int channel_dst = blockIdx.y;
    const int channel_x   = fastdiv((uint32_t) channel_dst, channel_ratio);
    const int channel_y   = channel_dst;
    const int sample_dst  = blockIdx.z;
    const int sample_x    = fastdiv((uint32_t) sample_dst, sample_ratio);
    const int sample_y    = sample_dst;

    const half  * x   = x_ptr   + int64_t(sample_x)  *stride_sample_x   + int64_t(channel_x)  *stride_channel_x   + int64_t(row0)*stride_row;
    const float * y   = y_ptr   + int64_t(sample_y)  *stride_sample_y   + int64_t(channel_y)  *stride_channel_y;
    float       * dst = dst_ptr + int64_t(sample_dst)*stride_sample_dst + int64_t(channel_dst)*stride_channel_dst;

    half2 sumh2[MR][ncols_dst];
#pragma unroll
    for (int r = 0; r < MR; ++r) {
#pragma unroll
        for (int c = 0; c < ncols_dst; ++c) {
            sumh2[r][c] = make_half2(0.0f, 0.0f);
        }
    }

    const int ncols8 = ncols >> 3;
    for (int col8 = tid; col8 < ncols8; col8 += 32) {
        half2 hy0[ncols_dst], hy1[ncols_dst], hy2[ncols_dst], hy3[ncols_dst];
#pragma unroll
        for (int c = 0; c < ncols_dst; ++c) {
            const float4 * yc = reinterpret_cast<const float4 *>(y + int64_t(c) * stride_col_y);
            const float4 f0 = yc[col8 * 2 + 0];
            const float4 f1 = yc[col8 * 2 + 1];
            hy0[c] = __float22half2_rn(make_float2(f0.x, f0.y));
            hy1[c] = __float22half2_rn(make_float2(f0.z, f0.w));
            hy2[c] = __float22half2_rn(make_float2(f1.x, f1.y));
            hy3[c] = __float22half2_rn(make_float2(f1.z, f1.w));
        }
#pragma unroll
        for (int r = 0; r < MR; ++r) {
            if (row0 + r < nrows) {
                // Reuse each 16B weight load across all ncols_dst columns to stay HBM-bound on sm_60.
                const uint4 uw = *reinterpret_cast<const uint4 *>(x + int64_t(r) * stride_row + (col8 << 3));
                const half2 w0 = *reinterpret_cast<const half2 *>(&uw.x);
                const half2 w1 = *reinterpret_cast<const half2 *>(&uw.y);
                const half2 w2 = *reinterpret_cast<const half2 *>(&uw.z);
                const half2 w3 = *reinterpret_cast<const half2 *>(&uw.w);
#pragma unroll
                for (int c = 0; c < ncols_dst; ++c) {
                    sumh2[r][c] = __hfma2(w0, hy0[c], sumh2[r][c]);
                    sumh2[r][c] = __hfma2(w1, hy1[c], sumh2[r][c]);
                    sumh2[r][c] = __hfma2(w2, hy2[c], sumh2[r][c]);
                    sumh2[r][c] = __hfma2(w3, hy3[c], sumh2[r][c]);
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < MR; ++r) {
        if (row0 + r < nrows) {
#pragma unroll
            for (int c = 0; c < ncols_dst; ++c) {
                float val = __low2float(sumh2[r][c]) + __high2float(sumh2[r][c]);
                val = warp_reduce_sum<32>(val);
                if (tid == 0) {
                    dst[int64_t(c) * stride_col_dst + row0 + r] = val;
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(x_ptr, y_ptr, dst_ptr, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
        channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst);
#endif
}

// NV130 (GP100) F32 small-N GEMV (N=1..8): 1 row/CTA, 128 threads (4 warps cooperating on K), float4 LDG.128.
template <int ncols_dst>
static __global__ void __launch_bounds__(128, 8) mul_mat_vec_f32_nc_sm60(
        const float * __restrict__ x_ptr, const float * __restrict__ y_ptr, float * __restrict__ dst_ptr,
        const int ncols, const int nrows,
        const int stride_row, const int stride_col_y, const int stride_col_dst,
        const uint3 channel_ratio, const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const uint3 sample_ratio, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst) {
#if NV130 && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const int row = blockIdx.x;
    if (row >= nrows) {
        return;
    }
    const int tid     = threadIdx.x;
    const int lane_id = tid & 31;
    const int warp_id = tid >> 5;
    const int channel_dst = blockIdx.y;
    const int channel_x   = fastdiv((uint32_t) channel_dst, channel_ratio);
    const int channel_y   = channel_dst;
    const int sample_dst  = blockIdx.z;
    const int sample_x    = fastdiv((uint32_t) sample_dst, sample_ratio);
    const int sample_y    = sample_dst;

    const float4 * x4  = reinterpret_cast<const float4 *>(x_ptr + int64_t(sample_x)*stride_sample_x + int64_t(channel_x)*stride_channel_x + int64_t(row)*stride_row);
    const float4 * y4  = reinterpret_cast<const float4 *>(y_ptr + int64_t(sample_y)*stride_sample_y + int64_t(channel_y)*stride_channel_y);
    float        * dst = dst_ptr + int64_t(sample_dst)*stride_sample_dst + int64_t(channel_dst)*stride_channel_dst;

    const int ncols4    = ncols >> 2;
    const int stride_y4 = stride_col_y >> 2;

    float sum[ncols_dst];
#pragma unroll
    for (int c = 0; c < ncols_dst; ++c) {
        sum[c] = 0.0f;
    }

    for (int col4 = tid; col4 < ncols4; col4 += 128) {
        const float4 w4 = __ldg(x4 + col4);
#pragma unroll
        for (int c = 0; c < ncols_dst; ++c) {
            const float4 v4 = __ldg(y4 + int64_t(c) * stride_y4 + col4);
            sum[c] = fmaf(w4.x, v4.x, sum[c]);
            sum[c] = fmaf(w4.y, v4.y, sum[c]);
            sum[c] = fmaf(w4.z, v4.z, sum[c]);
            sum[c] = fmaf(w4.w, v4.w, sum[c]);
        }
    }

    __shared__ float s_sum[4][ncols_dst];
#pragma unroll
    for (int c = 0; c < ncols_dst; ++c) {
        const float wv = warp_reduce_sum<32>(sum[c]);
        if (lane_id == 0) {
            s_sum[warp_id][c] = wv;
        }
    }
    __syncthreads();

    if (tid < ncols_dst) {
        dst[int64_t(tid) * stride_col_dst + row] = s_sum[0][tid] + s_sum[1][tid] + s_sum[2][tid] + s_sum[3][tid];
    }
#else
    GGML_UNUSED_VARS(x_ptr, y_ptr, dst_ptr, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
        channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst);
#endif
}

// Single-launch split-K F16 GEMV for small-M dense MUL_MAT on NV130.
// All M<=4 rows share each block's Y load; last retiring CTA reduces WS -> D.
template <int ncols_dst>
static __global__ void __launch_bounds__(64, 4) mul_mat_vec_f16_splitk_sm60(
        const half * __restrict__ x_ptr, const float * __restrict__ y_ptr,
        float * __restrict__ dst_ptr, float * __restrict__ ws_ptr, int * __restrict__ retire_ptr,
        const int ncols, const int nrows, const int stride_row, const int stride_col_y, const int stride_col_dst) {
#if NV130 && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    constexpr int SPLIT_K = 20;
    constexpr int NW = 2;
    const int sk  = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lid = tid & 31;
    const int K8  = ncols >> 3;
    const int c0  = (K8 * sk) / SPLIT_K;
    const int c1  = (K8 * (sk + 1)) / SPLIT_K;
    const int ldy4 = stride_col_y >> 2;
    const float4 * y4 = reinterpret_cast<const float4 *>(y_ptr);

    half2 sumh2[4][ncols_dst];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            sumh2[r][j] = make_half2(0.0f, 0.0f);
        }
    }

    for (int c = c0 + tid; c < c1; c += 64) {
        half2 hy0[ncols_dst], hy1[ncols_dst], hy2[ncols_dst], hy3[ncols_dst];
        #pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            const int64_t yoff = int64_t(j) * ldy4 + 2 * c;
            const float4 f0 = __ldg(y4 + yoff + 0);
            const float4 f1 = __ldg(y4 + yoff + 1);
            hy0[j] = __float22half2_rn(make_float2(f0.x, f0.y));
            hy1[j] = __float22half2_rn(make_float2(f0.z, f0.w));
            hy2[j] = __float22half2_rn(make_float2(f1.x, f1.y));
            hy3[j] = __float22half2_rn(make_float2(f1.z, f1.w));
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (r >= nrows) break;
            const uint4 w = __ldg(reinterpret_cast<const uint4 *>(x_ptr + int64_t(r) * stride_row) + c);
            const half2 * wh = reinterpret_cast<const half2 *>(&w);
            #pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                sumh2[r][j] = __hfma2(wh[0], hy0[j], sumh2[r][j]);
                sumh2[r][j] = __hfma2(wh[1], hy1[j], sumh2[r][j]);
                sumh2[r][j] = __hfma2(wh[2], hy2[j], sumh2[r][j]);
                sumh2[r][j] = __hfma2(wh[3], hy3[j], sumh2[r][j]);
            }
        }
    }

    __shared__ float s[NW][4][ncols_dst];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        if (r >= nrows) break;
        #pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            float v = __low2float(sumh2[r][j]) + __high2float(sumh2[r][j]);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                v += __shfl_xor_sync(0xffffffffu, v, o);
            }
            if (lid == 0) s[wid][r][j] = v;
        }
    }
    __syncthreads();
    if (tid < nrows * ncols_dst) {
        const int r = tid % nrows;
        const int j = tid / nrows;
        ws_ptr[(int64_t(j) * nrows + r) * SPLIT_K + sk] = s[0][r][j] + s[1][r][j];
    }
    __syncthreads();
    __shared__ int is_last;
    if (tid == 0) {
        __threadfence();
        const int old = atomicAdd(retire_ptr, 1);
        is_last = (old == SPLIT_K - 1);
    }
    __syncthreads();
    if (is_last) {
        if (tid < nrows * ncols_dst) {
            const int r = tid % nrows;
            const int j = tid / nrows;
            const float * p = ws_ptr + (int64_t(j) * nrows + r) * SPLIT_K;
            float sum = 0.0f;
            #pragma unroll
            for (int si = 0; si < SPLIT_K; ++si) sum += p[si];
            dst_ptr[int64_t(j) * stride_col_dst + r] = sum;
        }
        if (tid == 0) *retire_ptr = 0;
    }
#else
    GGML_UNUSED_VARS(x_ptr, y_ptr, dst_ptr, ws_ptr, retire_ptr, ncols, nrows, stride_row, stride_col_y, stride_col_dst);
#endif
}
