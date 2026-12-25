#include "ggml.h"
#include "common.cuh"
#include "unary.cuh"
#include "mmvf.cuh"
#include "mmf.cuh"
#include "convert.cuh"

static __device__ __forceinline__ float2 mmvf_load_fp8x2(const ggml_fp8_e4m3_t * x, const int col2) {
#if NV130 || NV134 || NV168
    return no_fp8_e4m3x2_to_float2(*reinterpret_cast<const uint16_t *>(x + 2*col2));
#elif defined(FP8_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return ggml_cuda_cast<float2>(reinterpret_cast<const __nv_fp8x2_e4m3 *>(x)[col2]);
#else
    return make_float2(ggml_cuda_cast<float>(x[2*col2]), ggml_cuda_cast<float>(x[2*col2 + 1]));
#endif
}

template <typename T, typename type_acc, int ncols_dst, int block_size, bool has_fusion = false, bool is_multi_token_id = false,
    typename T_y = float>
static __global__ void mul_mat_vec_f(
        const T * x_ptr, const T_y * y_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion, float * dst_ptr,
        const int ncols2, const uint3 nchannels_y, const int stride_row, const int stride_col_y2, const int stride_col_dst,
        const uint3 channel_ratio, const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const uint3 sample_ratio, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride) {
    static_assert(std::is_same_v<T_y, float> || (std::is_same_v<T_y, nv_bfloat16> &&
        (std::is_same_v<T, nv_bfloat16> || std::is_same_v<T, ggml_fp8_e4m3_t>)), "a BF16 src1 needs BF16 or FP8 weights");
    using T_y2 = std::conditional_t<std::is_same_v<T_y, nv_bfloat16>, nv_bfloat162, float2>; // a pair of src1 values

    const T       * GGML_CUDA_RESTRICT x   = x_ptr;
    const T_y     * GGML_CUDA_RESTRICT y   = y_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    float         * GGML_CUDA_RESTRICT dst = dst_ptr;
    const int row         = blockIdx.x;
    // for MUL_MAT_ID - blockIdx.y = n_expert_used, blockIdx.z = ncols_dst (tokens)
    const int channel_dst = blockIdx.y;
    const int tid         = threadIdx.x;

    int token_idx;
    int channel_x;
    int channel_y;
    int sample_dst;

    ggml_cuda_pdl_sync();
    if constexpr (is_multi_token_id) {
        // Multi-token MUL_MAT_ID path, adding these in the normal path causes a perf regression for n_tokens=1 case
        token_idx  = blockIdx.z;
        channel_x  = ids[channel_dst + token_idx * ids_stride];
        channel_y  = fastmodulo(channel_dst, nchannels_y);
        sample_dst = 0;
    } else {
        token_idx  = ids ? blockIdx.z                                          : 0;
        channel_x  = ids ? ids[blockIdx.y + token_idx * ids_stride]            : fastdiv((uint32_t) channel_dst, channel_ratio);
        channel_y  = ids ? fastmodulo(blockIdx.y, nchannels_y)                 : channel_dst;
        sample_dst = ids ? 0                                                   : blockIdx.z;
    }

    const int sample_x    = fastdiv((uint32_t) sample_dst, sample_ratio);
    const int sample_y    = sample_dst;

    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();

    x   += int64_t(sample_x)  *stride_sample_x   + int64_t(channel_x)  *stride_channel_x   + int64_t(row)*stride_row;
    y   += int64_t(sample_y)  *stride_sample_y   + int64_t(channel_y)  *stride_channel_y;
    dst += int64_t(sample_dst)*stride_sample_dst + int64_t(channel_dst)*stride_channel_dst;
    if constexpr (is_multi_token_id) {
        y   += token_idx*stride_col_y2*2;
        dst += token_idx*stride_col_dst;
    }

    bool use_gate = false;
    bool use_bias = false;
    bool use_gate_bias = false;
    bool use_scale = false;
    bool use_gate_scale = false;
    ggml_glu_op glu_op = ggml_glu_op::GGML_GLU_OP_SWIGLU;
    float glu_limit = 0.0f;
    const T * gate_x = nullptr;
    const float * x_bias = nullptr;
    const float * gate_bias = nullptr;
    const float * x_scale = nullptr;
    const float * gate_scale = nullptr;

    if constexpr (has_fusion) {
        use_gate = fusion.gate != nullptr;
        use_bias = fusion.x_bias != nullptr;
        use_gate_bias = fusion.gate_bias != nullptr;
        if constexpr (std::is_same_v<T, ggml_fp8_e4m3_t>) {
            use_scale = fusion.x_scale != nullptr;
            use_gate_scale = fusion.gate_scale != nullptr && use_gate;
        }
        glu_op = fusion.glu_op;
        glu_limit = fusion.glu_limit;

        if (use_gate) {
            gate_x = static_cast<const T *>(fusion.gate);
        }
        if (use_bias) {
            x_bias = static_cast<const float *>(fusion.x_bias);
        }
        if (use_gate_bias) {
            gate_bias = static_cast<const float *>(fusion.gate_bias);
            use_gate_bias = use_gate;
        } else {
            use_gate_bias = false;
        }
        if (use_scale) {
            x_scale = static_cast<const float *>(fusion.x_scale);
        }
        if (use_gate_scale) {
            gate_scale = static_cast<const float *>(fusion.gate_scale);
        }
    }

    if (use_gate) {
        gate_x += int64_t(sample_x)  *stride_sample_x   + int64_t(channel_x)  *stride_channel_x   + int64_t(row)*stride_row;
    }

    if constexpr (has_fusion) {
        const int channel_bias = ids ? channel_x : channel_dst;
        if (use_bias) {
            x_bias += int64_t(sample_dst)*stride_sample_dst + int64_t(channel_bias)*stride_channel_dst;
        }
        if (use_gate_bias) {
            gate_bias += int64_t(sample_dst)*stride_sample_dst + int64_t(channel_bias)*stride_channel_dst;
        }
    }

    extern __shared__ char data_mmv[];
    float * buf_iw = (float *) data_mmv;
    [[maybe_unused]] float * buf_iw_gate = nullptr;
    if constexpr (has_fusion) {
        buf_iw_gate = (float *) (data_mmv + warp_size*sizeof(float));
    }

    if (block_size > warp_size) {
        if (tid < warp_size) {
            buf_iw[tid] = 0.0f;
            if constexpr (has_fusion) {
                if (use_gate) {
                    buf_iw_gate[tid] = 0.0f;
                }
            }
        }
        __syncthreads();
    }

    float sumf[ncols_dst] = {0.0f};
    float sumf_gate[ncols_dst];
    if constexpr (has_fusion) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            sumf_gate[j] = 0.0f;
        }
    }

    if (channel_x >= 0) {
        if constexpr (std::is_same_v<T, float>) {
            const float2 * y2 = (const float2 *) y;
            const float2 * x2 = (const float2 *) x;
            [[maybe_unused]] const float2 * gate_x2 = nullptr;
            if constexpr (has_fusion) {
                if (use_gate) {
                    gate_x2 = (const float2 *) gate_x;
                }
            }

            for (int col2 = tid; col2 < ncols2; col2 += block_size) {
                const float2 tmpx = x2[col2];
                float2 tmpx_gate = make_float2(0.0f, 0.0f);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmpx_gate = gate_x2[col2];
                    }
                }

#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    const float2 tmpy = y2[j*stride_col_y2 + col2];
                    ggml_cuda_mad(sumf[j], tmpx.x, tmpy.x);
                    ggml_cuda_mad(sumf[j], tmpx.y, tmpy.y);

                    if constexpr (has_fusion) {
                        if (use_gate) {
                            ggml_cuda_mad(sumf_gate[j], tmpx_gate.x, tmpy.x);
                            ggml_cuda_mad(sumf_gate[j], tmpx_gate.y, tmpy.y);
                        }
                    }
                }
            }
        } else if constexpr (std::is_same_v<T, half>) {
            const float2 * y2 = (const float2 *) y;
            const half2 * x2 = (const half2 *) x;
            [[maybe_unused]] const half2 * gate_x2 = nullptr;
            if constexpr (has_fusion) {
                if (use_gate) {
                    gate_x2 = (const half2 *) gate_x;
                }
            }

            if (std::is_same_v<type_acc, float>) {
                for (int col2 = tid; col2 < ncols2; col2 += block_size) {
                    const float2 tmpx = __half22float2(x2[col2]);
                    float2 tmpx_gate = make_float2(0.0f, 0.0f);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmpx_gate = __half22float2(gate_x2[col2]);
                        }
                    }
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        const float2 tmpy = y2[j*stride_col_y2 + col2];
                        ggml_cuda_mad(sumf[j], tmpx.x, tmpy.x);
                        ggml_cuda_mad(sumf[j], tmpx.y, tmpy.y);

                        if constexpr (has_fusion) {
                            if (use_gate) {
                                ggml_cuda_mad(sumf_gate[j], tmpx_gate.x, tmpy.x);
                                ggml_cuda_mad(sumf_gate[j], tmpx_gate.y, tmpy.y);
                            }
                        }
                    }
                }
            } else {
#ifdef FP16_AVAILABLE
                half2 sumh2[ncols_dst] = {{0.0f, 0.0f}};
                half2 sumh2_gate[ncols_dst] = {{0.0f, 0.0f}};

                for (int col2 = tid; col2 < ncols2; col2 += block_size) {
                    const half2 tmpx = x2[col2];
                    half2 tmpx_gate = make_half2(0.0f, 0.0f);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmpx_gate = gate_x2[col2];
                        }
                    }
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        const float2 tmpy = y2[j*stride_col_y2 + col2];
                        sumh2[j] += tmpx * make_half2(tmpy.x, tmpy.y);

                        if constexpr (has_fusion) {
                            if (use_gate) {
                                sumh2_gate[j] += tmpx_gate * make_half2(tmpy.x, tmpy.y);
                            }
                        }
                    }
                }

#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    sumf[j] = __low2float(sumh2[j]) + __high2float(sumh2[j]);
                }

                if constexpr (has_fusion) {
                    if (use_gate) {
#pragma unroll
                        for (int j = 0; j < ncols_dst; ++j) {
                            sumf_gate[j] = __low2float(sumh2_gate[j]) + __high2float(sumh2_gate[j]);
                        }
                    }
                }
#else
                NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
            }
        } else if constexpr (std::is_same_v<T, nv_bfloat16>) {
            const T_y2 * y2 = (const T_y2 *) y;
//TODO: add support for ggml_cuda_mad for hip_bfloat162
#if defined(GGML_USE_HIP)
            const int * x2 = (const int *) x;
            const int * gate_x2 = nullptr;
            if constexpr (has_fusion) {
                if (use_gate) {
                    gate_x2 = (const int *) gate_x;
                }
            }
            for (int col2 = tid; col2 < ncols2; col2 += block_size) {
                const int tmpx = x2[col2];
                int tmpx_gate = 0;
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmpx_gate = gate_x2[col2];
                    }
                }
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    const float2 tmpy = ggml_cuda_cast<float2>(y2[j*stride_col_y2 + col2]);
                    const float tmpx0 = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&tmpx)[0]);
                    const float tmpx1 = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&tmpx)[1]);
                    ggml_cuda_mad(sumf[j], tmpx0, tmpy.x);
                    ggml_cuda_mad(sumf[j], tmpx1, tmpy.y);

                    if constexpr (has_fusion) {
                        if (use_gate) {
                            const float tmpx0_gate = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&tmpx_gate)[0]);
                            const float tmpx1_gate = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&tmpx_gate)[1]);
                            ggml_cuda_mad(sumf_gate[j], tmpx0_gate, tmpy.x);
                            ggml_cuda_mad(sumf_gate[j], tmpx1_gate, tmpy.y);
                        }
                    }
                }
            }
#else
        const nv_bfloat162 * x2 = (const nv_bfloat162 *) x;
        [[maybe_unused]] const nv_bfloat162 * gate_x2 = nullptr;
        if constexpr (has_fusion) {
            if (use_gate) {
                gate_x2 = (const nv_bfloat162 *) gate_x;
            }
        }
        for (int col2 = tid; col2 < ncols2; col2 += block_size) {
#if NV130 || NV134 || NV168
            const float2 tmpx = no_bf16x2_to_float2(*reinterpret_cast<const uint32_t *>(&x2[col2]));
            float2 tmpx_gate = {};
            if constexpr (has_fusion) {
                if (use_gate) {
                    tmpx_gate = no_bf16x2_to_float2(*reinterpret_cast<const uint32_t *>(&gate_x2[col2]));
                }
            }
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                const float2 tmpy = ggml_cuda_cast<float2>(y2[j*stride_col_y2 + col2]);
                ggml_cuda_mad(sumf[j], tmpx, tmpy);

                if constexpr (has_fusion) {
                    if (use_gate) {
                        ggml_cuda_mad(sumf_gate[j], tmpx_gate, tmpy);
                    }
                }
            }
#else
            const nv_bfloat162 tmpx = x2[col2];
            [[maybe_unused]] nv_bfloat162 tmpx_gate;
            if constexpr (has_fusion) {
                if (use_gate) {
                    tmpx_gate = gate_x2[col2];
                }
            }
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                const float2 tmpy = ggml_cuda_cast<float2>(y2[j*stride_col_y2 + col2]);
                ggml_cuda_mad(sumf[j], tmpx.x, tmpy.x);
                ggml_cuda_mad(sumf[j], tmpx.y, tmpy.y);

                if constexpr (has_fusion) {
                    if (use_gate) {
                        ggml_cuda_mad(sumf_gate[j], tmpx_gate.x, tmpy.x);
                        ggml_cuda_mad(sumf_gate[j], tmpx_gate.y, tmpy.y);
                    }
                }
            }
#endif
        }
#endif
    } else if constexpr (std::is_same_v<T, ggml_fp8_e4m3_t>) {
        const T_y2 * y2 = (const T_y2 *) y;
#if NV130 || NV134 || NV168
        const bool can_vec4 = (ncols2 & 1) == 0 && (((uintptr_t) x & 3) == 0) &&
                              (!use_gate || (((uintptr_t) gate_x & 3) == 0));
        if (can_vec4) {
            const int ncols4 = ncols2 >> 1;
            const uint32_t * x4 = (const uint32_t *) x;
            const uint32_t * gx4 = use_gate ? (const uint32_t *) gate_x : nullptr;
#if NV130 || NV168
            if constexpr (std::is_same_v<type_acc, half>) {
                half2 sumh2[ncols_dst]      = {{0.0f, 0.0f}};
                half2 sumh2_gate[ncols_dst] = {{0.0f, 0.0f}};
                for (int col4 = tid; col4 < ncols4; col4 += block_size) {
                    half2 hx0, hx1;
                    no_fp8_e4m3x4_to_half2x2_raw(x4[col4], hx0, hx1);
                    half2 hg0 = {0.0f, 0.0f}, hg1 = {0.0f, 0.0f};
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            no_fp8_e4m3x4_to_half2x2_raw(gx4[col4], hg0, hg1);
                        }
                    }
                    const int c2 = col4 << 1;
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        const half2 hy0 = __float22half2_rn(ggml_cuda_cast<float2>(y2[j*stride_col_y2 + c2 + 0]));
                        const half2 hy1 = __float22half2_rn(ggml_cuda_cast<float2>(y2[j*stride_col_y2 + c2 + 1]));
                        sumh2[j] = __hfma2(hx0, hy0, sumh2[j]);
                        sumh2[j] = __hfma2(hx1, hy1, sumh2[j]);
                        if constexpr (has_fusion) {
                            if (use_gate) {
                                sumh2_gate[j] = __hfma2(hg0, hy0, sumh2_gate[j]);
                                sumh2_gate[j] = __hfma2(hg1, hy1, sumh2_gate[j]);
                            }
                        }
                    }
                }
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    sumf[j] = no_fp8_reduce_h2_raw(sumh2[j]);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            sumf_gate[j] = no_fp8_reduce_h2_raw(sumh2_gate[j]);
                        }
                    }
                }
            } else
#endif
            {
                for (int col4 = tid; col4 < ncols4; col4 += block_size) {
                    half2 hx0, hx1;
                    no_fp8_e4m3x4_to_half2x2_raw(x4[col4], hx0, hx1);
                    const float2 fx0 = __half22float2(hx0);
                    const float2 fx1 = __half22float2(hx1);
                    float2 fg0 = {}, fg1 = {};
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            half2 hg0, hg1;
                            no_fp8_e4m3x4_to_half2x2_raw(gx4[col4], hg0, hg1);
                            fg0 = __half22float2(hg0);
                            fg1 = __half22float2(hg1);
                        }
                    }
                    const int c2 = col4 << 1;
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        const float2 fy0 = ggml_cuda_cast<float2>(y2[j*stride_col_y2 + c2 + 0]);
                        const float2 fy1 = ggml_cuda_cast<float2>(y2[j*stride_col_y2 + c2 + 1]);
                        ggml_cuda_mad(sumf[j], fx0, fy0);
                        ggml_cuda_mad(sumf[j], fx1, fy1);
                        if constexpr (has_fusion) {
                            if (use_gate) {
                                ggml_cuda_mad(sumf_gate[j], fg0, fy0);
                                ggml_cuda_mad(sumf_gate[j], fg1, fy1);
                            }
                        }
                    }
                }
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    sumf[j] *= 256.0f;
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            sumf_gate[j] *= 256.0f;
                        }
                    }
                }
            }
        } else
#endif
        for (int col2 = tid; col2 < ncols2; col2 += block_size) {
            const float2 tmpx = mmvf_load_fp8x2(x, col2);
            float2 tmpx_gate = {};
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmpx_gate = mmvf_load_fp8x2(gate_x, col2);
                    }
                }
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    const float2 tmpy = ggml_cuda_cast<float2>(y2[j*stride_col_y2 + col2]);
                    ggml_cuda_mad(sumf[j], tmpx, tmpy);

                    if constexpr (has_fusion) {
                        if (use_gate) {
                            ggml_cuda_mad(sumf_gate[j], tmpx_gate, tmpy);
                        }
                    }
                }
            }
        } else {
            static_assert(std::is_same_v<T, void>, "unsupported type");
        }
    }

    ggml_cuda_pdl_lc();
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        sumf[j] = warp_reduce_sum<warp_size, (block_size > warp_size || ncols_dst == 1)>(sumf[j]);

        if constexpr (has_fusion) {
            if (use_gate) {
                sumf_gate[j] = warp_reduce_sum<warp_size, (block_size > warp_size || ncols_dst == 1)>(sumf_gate[j]);
            }
        }

        if (block_size > warp_size) {
            // one write per warp
            if (tid % warp_size == 0) {
                buf_iw[tid/warp_size] = sumf[j];
                if constexpr (has_fusion) {
                    if (use_gate) {
                        buf_iw_gate[tid/warp_size] = sumf_gate[j];
                    }
                }
            }
            __syncthreads();
            if (tid < warp_size) {
                sumf[j] = buf_iw[tid];
                sumf[j] = warp_reduce_sum<warp_size, ncols_dst == 1>(sumf[j]);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        sumf_gate[j] = buf_iw_gate[tid];
                        sumf_gate[j] = warp_reduce_sum<warp_size, ncols_dst == 1>(sumf_gate[j]);
                    }
                }
            }

            if (j < ncols_dst) {
                __syncthreads();
            }
        }
    }

    if (tid >= ncols_dst) {
        return;
    }

    float value = sumf[tid];

    if constexpr (has_fusion) {
        if (ids && channel_x < 0) {
            dst[tid*stride_col_dst + row] = 0.0f;
            return;
        }
        if (use_scale) {
            value *= x_scale[ids ? channel_x : 0];
        }
        if (use_bias) {
            value += x_bias[tid*stride_col_dst + row];
        }

        if (use_gate) {
            float gate_value = sumf_gate[tid];
            if (use_gate_scale) {
                gate_value *= gate_scale[ids ? channel_x : 0];
            }
            if (use_gate_bias) {
                gate_value += gate_bias[tid*stride_col_dst + row];
            }
            switch (glu_op) {
                case GGML_GLU_OP_SWIGLU:
                    value *= ggml_cuda_op_silu_single(gate_value);
                    break;
                case GGML_GLU_OP_GEGLU:
                    value *= ggml_cuda_op_gelu_single(gate_value);
                    break;
                case GGML_GLU_OP_SWIGLU_OAI: {
                    value = ggml_cuda_op_swiglu_oai_single(gate_value, value);
                    break;
                }
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    value = ggml_cuda_op_swiglu_clamp_single(gate_value, value, glu_limit);
                    break;
                default:
                    break;
            }
        }
    }

    dst[tid*stride_col_dst + row] = value;

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, use_scale, use_gate_scale, glu_op, glu_limit, gate_x, x_bias, gate_bias,
            x_scale, gate_scale, sumf_gate);
    }
    if constexpr (!std::is_same_v<T, ggml_fp8_e4m3_t>) {
        GGML_UNUSED_VARS(use_scale, use_gate_scale, x_scale, gate_scale);
    }
}

template<typename T, typename type_acc, int ncols_dst, int block_size, bool is_multi_token_id = false, typename T_y = float>
static void mul_mat_vec_f_switch_fusion(
        const T * x, const T_y * y, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int64_t ncols, const uint3 nchannels_y,
        const int64_t stride_row, const int64_t stride_col_y, const int64_t stride_col_dst,
        const uint3 channel_ratio, const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const uint3 sample_ratio, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const dim3 & block_dims, const dim3 & block_nums, const int nbytes_shared, const int ids_stride, const cudaStream_t stream) {

    const ggml_cuda_kernel_launch_params launch_params = {block_nums, block_dims, nbytes_shared, stream};

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
        fusion.x_scale != nullptr || fusion.gate_scale != nullptr;
    if constexpr (ncols_dst == 1) {
        if (has_fusion) {
            ggml_cuda_kernel_launch(mul_mat_vec_f<T, type_acc, ncols_dst, block_size, true, is_multi_token_id, T_y>, launch_params,
                x, y, ids, fusion, dst, ncols, nchannels_y, stride_row, stride_col_y, stride_col_dst,
                channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
            return;
       }
    }

    GGML_ASSERT(!has_fusion && "fusion only supported for ncols_dst=1");

    ggml_cuda_kernel_launch(mul_mat_vec_f<T, type_acc, ncols_dst, block_size, false, is_multi_token_id, T_y>, launch_params,
        x, y, ids, fusion, dst, ncols, nchannels_y, stride_row, stride_col_y, stride_col_dst,
        channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);

}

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
                const half2 h0 = __float22half2_rn(make_float2(s_row[b + 0], s_row[b + 1]));
                const half2 h1 = __float22half2_rn(make_float2(s_row[b + 2], s_row[b + 3]));
                uint2 u;
                memcpy(&u.x, &h0, sizeof(uint32_t));
                memcpy(&u.y, &h1, sizeof(uint32_t));
                reinterpret_cast<uint2 *>(peer_out)[blockIdx.x * 4 + tid] = u;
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

template <typename T, typename type_acc, int ncols_dst, bool is_multi_token_id = false, typename T_y = float>
void launch_mul_mat_vec_f_cuda(
        const T * x, const T_y * y, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int64_t ncols, const int64_t nrows,
        const int64_t stride_row, const int64_t stride_col_y, const int64_t stride_col_dst,
        const int64_t nchannels_x, const int64_t nchannels_y, const int64_t nchannels_dst,
        const int64_t stride_channel_x, const int64_t stride_channel_y, const int64_t stride_channel_dst, const int64_t nsamples_x,
        const int64_t nsamples_dst, const int64_t stride_sample_x, const int64_t stride_sample_y, const int64_t stride_sample_dst,
        const int64_t nsamples_or_ntokens, const int64_t ids_stride, cudaStream_t stream,
        half * ar_peer = nullptr, bool * ar_pushed = nullptr) {
    GGML_ASSERT(ncols        % 2 == 0);
    GGML_ASSERT(stride_row   % 2 == 0);
    GGML_ASSERT(stride_col_y % 2 == 0);
    GGML_ASSERT(ids || nchannels_dst % nchannels_x == 0);
    GGML_ASSERT(       nsamples_dst  % nsamples_x  == 0);
    const uint3 nchannels_y_fd   = ids ? init_fastdiv_values(nchannels_y) : make_uint3(0, 0, 0);
    const uint3 channel_ratio_fd = ids ? make_uint3(0, 0, 0) : init_fastdiv_values(nchannels_dst / nchannels_x);
    const uint3 sample_ratio_fd  = init_fastdiv_values(nsamples_dst  / nsamples_x);

    const int device = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[device].cc;
    const int warp_size = ggml_cuda_info().devices[device].warp_size;

    if constexpr ((std::is_same_v<T, ggml_fp8_e4m3_t> || std::is_same_v<T, half>) &&
                  std::is_same_v<type_acc, half> &&
                  std::is_same_v<T_y, float> && ncols_dst == 1 && !is_multi_token_id) {
        constexpr int elem_align = std::is_same_v<T, ggml_fp8_e4m3_t> ? 16 : 8;
        constexpr int k_min      = std::is_same_v<T, ggml_fp8_e4m3_t> ? 512 : 256;
        const bool opt_ok = std::is_same_v<T, ggml_fp8_e4m3_t> ? nv_opt_fp8() : nv_opt_global();
        if (opt_ok && nv_is_130(cc) && ids == nullptr &&
            ncols >= k_min && (ncols % elem_align == 0) && (stride_row % elem_align == 0) &&
            (((uintptr_t) x & 15) == 0) && (((uintptr_t) y & 15) == 0) &&
            (!fusion.gate || (((uintptr_t) fusion.gate & 15) == 0)) &&
            (stride_channel_x % elem_align == 0) && (stride_sample_x % elem_align == 0) &&
            (stride_channel_y % 4 == 0) && (stride_sample_y % 4 == 0)) {
            const bool mr4_gate_or_bias = fusion.gate != nullptr || fusion.x_bias != nullptr ||
                                          fusion.gate_bias != nullptr || fusion.gate_scale != nullptr;
            const bool mr4_scale_only = !mr4_gate_or_bias && fusion.x_scale != nullptr;
            const bool mr4_fusion = mr4_gate_or_bias || mr4_scale_only;
            if constexpr (std::is_same_v<T, half>) {
                if (!mr4_fusion && nrows >= 16 && nrows < 896 && ncols >= 1024) {
                    const dim3 grid_row((unsigned int) nrows, (unsigned int) nchannels_dst, (unsigned int) nsamples_or_ntokens);
                    mul_mat_vec_f_row_nc_sm60<1><<<grid_row, 128, 0, stream>>>(
                        x, y, dst, (int) ncols, (int) nrows,
                        (int) stride_row, (int) stride_col_y, (int) stride_col_dst,
                        channel_ratio_fd, (int) stride_channel_x, (int) stride_channel_y, (int) stride_channel_dst,
                        sample_ratio_fd, (int) stride_sample_x, (int) stride_sample_y, (int) stride_sample_dst);
                    return;
                }
            }
            if (nrows >= 128 && (nrows % 4 == 0)) {
                if constexpr (std::is_same_v<T, ggml_fp8_e4m3_t>) {
                    if (!mr4_gate_or_bias && nrows <= 1024) {
                        const dim3 grid_k4((unsigned int) (nrows / 4), (unsigned int) nchannels_dst, (unsigned int) nsamples_or_ntokens);
                        const dim3 block_k4(32, 4, 1);
                        if (mr4_scale_only) {
                            mul_mat_vec_f_fp8_ksplit_sm60<4, 4, true><<<grid_k4, block_k4, 0, stream>>>(
                                x, y, fusion, dst, (int) ncols, (int) nrows, (int) stride_row,
                                channel_ratio_fd, (int) stride_channel_x, (int) stride_channel_y, (int) stride_channel_dst,
                                sample_ratio_fd, (int) stride_sample_x, (int) stride_sample_y, (int) stride_sample_dst);
                        } else {
                            mul_mat_vec_f_fp8_ksplit_sm60<4, 4, false><<<grid_k4, block_k4, 0, stream>>>(
                                x, y, fusion, dst, (int) ncols, (int) nrows, (int) stride_row,
                                channel_ratio_fd, (int) stride_channel_x, (int) stride_channel_y, (int) stride_channel_dst,
                                sample_ratio_fd, (int) stride_sample_x, (int) stride_sample_y, (int) stride_sample_dst);
                        }
                        return;
                    }
                    if (!mr4_gate_or_bias && nrows >= 4096 && (nrows % 8 == 0)) {
                        const dim3 grid_mr8((unsigned int) ((nrows + 15) / 16), (unsigned int) nchannels_dst, (unsigned int) nsamples_or_ntokens);
                        const dim3 block_mr8(32, 2, 1);
                        half * peer_use = nullptr;
                        if (ar_peer != nullptr && ar_pushed != nullptr &&
                                (nrows & 15) == 0 &&
                                nchannels_dst == 1 && nsamples_or_ntokens == 1 &&
                                (((uintptr_t) ar_peer) & 7) == 0) {
                            peer_use = ar_peer;
                            *ar_pushed = true;
                        }
                        if (mr4_scale_only) {
                            mul_mat_vec_f_fp8_mr_sm60<8, 2, true><<<grid_mr8, block_mr8, 0, stream>>>(
                                x, y, fusion, dst, (int) ncols, (int) nrows, (int) stride_row,
                                channel_ratio_fd, (int) stride_channel_x, (int) stride_channel_y, (int) stride_channel_dst,
                                sample_ratio_fd, (int) stride_sample_x, (int) stride_sample_y, (int) stride_sample_dst, peer_use);
                        } else {
                            mul_mat_vec_f_fp8_mr_sm60<8, 2, false><<<grid_mr8, block_mr8, 0, stream>>>(
                                x, y, fusion, dst, (int) ncols, (int) nrows, (int) stride_row,
                                channel_ratio_fd, (int) stride_channel_x, (int) stride_channel_y, (int) stride_channel_dst,
                                sample_ratio_fd, (int) stride_sample_x, (int) stride_sample_y, (int) stride_sample_dst, peer_use);
                        }
                        return;
                    }
                }
                const dim3 grid_mr4((unsigned int) ((nrows + 7) / 8), (unsigned int) nchannels_dst, (unsigned int) nsamples_or_ntokens);
                const dim3 block_mr4(32, 2, 1);
                if (mr4_gate_or_bias) {
                    mul_mat_vec_f_mr4_sm60<T, true, false><<<grid_mr4, block_mr4, 0, stream>>>(
                        x, y, fusion, dst, (int) ncols, (int) nrows, (int) stride_row,
                        channel_ratio_fd, (int) stride_channel_x, (int) stride_channel_y, (int) stride_channel_dst,
                        sample_ratio_fd, (int) stride_sample_x, (int) stride_sample_y, (int) stride_sample_dst);
                } else if (mr4_scale_only) {
                    mul_mat_vec_f_mr4_sm60<T, false, true><<<grid_mr4, block_mr4, 0, stream>>>(
                        x, y, fusion, dst, (int) ncols, (int) nrows, (int) stride_row,
                        channel_ratio_fd, (int) stride_channel_x, (int) stride_channel_y, (int) stride_channel_dst,
                        sample_ratio_fd, (int) stride_sample_x, (int) stride_sample_y, (int) stride_sample_dst);
                } else {
                    mul_mat_vec_f_mr4_sm60<T, false, false><<<grid_mr4, block_mr4, 0, stream>>>(
                        x, y, fusion, dst, (int) ncols, (int) nrows, (int) stride_row,
                        channel_ratio_fd, (int) stride_channel_x, (int) stride_channel_y, (int) stride_channel_dst,
                        sample_ratio_fd, (int) stride_sample_x, (int) stride_sample_y, (int) stride_sample_dst);
                }
                return;
            }
        }
    }

    if constexpr (std::is_same_v<T, nv_bfloat16> && std::is_same_v<T_y, float> &&
                  ncols_dst >= 1 && ncols_dst <= 8 && !is_multi_token_id) {
        const bool has_any_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr ||
                                    fusion.gate_bias != nullptr || fusion.x_scale != nullptr ||
                                    fusion.gate_scale != nullptr;
        if (nv_opt_global() && nv_is_130(cc) && ids == nullptr && !has_any_fusion &&
            nrows >= 1 && nrows <= 16 && ncols >= 2048 && (ncols % 8 == 0) && (stride_row % 8 == 0) &&
            (((uintptr_t) x & 15) == 0) && (((uintptr_t) y & 15) == 0) &&
            (stride_col_y % 4 == 0) &&
            (stride_channel_x % 8 == 0) && (stride_sample_x % 8 == 0) &&
            (stride_channel_y % 4 == 0) && (stride_sample_y % 4 == 0)) {
            const dim3 grid_row((unsigned int) nrows, (unsigned int) nchannels_dst, (unsigned int) nsamples_or_ntokens);
            mul_mat_vec_bf16_row_sm60<ncols_dst><<<grid_row, 256, 0, stream>>>(
                x, y, dst, (int) ncols, (int) nrows,
                (int) stride_row, (int) stride_col_y, (int) stride_col_dst,
                channel_ratio_fd, (int) stride_channel_x, (int) stride_channel_y, (int) stride_channel_dst,
                sample_ratio_fd, (int) stride_sample_x, (int) stride_sample_y, (int) stride_sample_dst);
            return;
        }
    }

    if constexpr (std::is_same_v<T, half> && std::is_same_v<type_acc, half> &&
                  std::is_same_v<T_y, float> && ncols_dst >= 2 && ncols_dst <= 8 && !is_multi_token_id) {
        const bool has_any_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr ||
                                    fusion.gate_bias != nullptr || fusion.x_scale != nullptr ||
                                    fusion.gate_scale != nullptr;
        if (nv_opt_global() && nv_is_130(cc) && ids == nullptr && !has_any_fusion &&
            nrows >= 16 && (ncols % 8 == 0) && (stride_row % 8 == 0) &&
            (((uintptr_t) x & 15) == 0) && (((uintptr_t) y & 15) == 0) &&
            (stride_col_y % 4 == 0) &&
            (stride_channel_x % 8 == 0) && (stride_sample_x % 8 == 0) &&
            (stride_channel_y % 4 == 0) && (stride_sample_y % 4 == 0)) {
            if (nrows < 896 && ncols >= 1024) {
                const dim3 grid_row((unsigned int) nrows, (unsigned int) nchannels_dst, (unsigned int) nsamples_or_ntokens);
                mul_mat_vec_f_row_nc_sm60<ncols_dst><<<grid_row, 128, 0, stream>>>(
                    x, y, dst, (int) ncols, (int) nrows,
                    (int) stride_row, (int) stride_col_y, (int) stride_col_dst,
                    channel_ratio_fd, (int) stride_channel_x, (int) stride_channel_y, (int) stride_channel_dst,
                    sample_ratio_fd, (int) stride_sample_x, (int) stride_sample_y, (int) stride_sample_dst);
                return;
            }
            constexpr int MR = (ncols_dst <= 4) ? 4 : 2;
            const dim3 grid_mr((unsigned int) ((nrows + 2 * MR - 1) / (2 * MR)), (unsigned int) nchannels_dst, (unsigned int) nsamples_or_ntokens);
            const dim3 block_mr(32, 2, 1);
            mul_mat_vec_f_mr_nc_sm60<ncols_dst><<<grid_mr, block_mr, 0, stream>>>(
                x, y, dst, (int) ncols, (int) nrows,
                (int) stride_row, (int) stride_col_y, (int) stride_col_dst,
                channel_ratio_fd, (int) stride_channel_x, (int) stride_channel_y, (int) stride_channel_dst,
                sample_ratio_fd, (int) stride_sample_x, (int) stride_sample_y, (int) stride_sample_dst);
            return;
        }
    }

    if constexpr (std::is_same_v<T, float> && std::is_same_v<type_acc, float> &&
                  std::is_same_v<T_y, float> && ncols_dst >= 1 && ncols_dst <= 8 && !is_multi_token_id) {
        const bool has_any_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr ||
                                    fusion.gate_bias != nullptr || fusion.x_scale != nullptr ||
                                    fusion.gate_scale != nullptr;
        if (nv_opt_global() && nv_is_130(cc) && ids == nullptr && !has_any_fusion &&
            (ncols % 4 == 0) && (stride_row % 4 == 0) &&
            (((uintptr_t) x & 15) == 0) && (((uintptr_t) y & 15) == 0) &&
            (stride_col_y % 4 == 0) &&
            (stride_channel_x % 4 == 0) && (stride_sample_x % 4 == 0) &&
            (stride_channel_y % 4 == 0) && (stride_sample_y % 4 == 0)) {
            const dim3 grid_f32((unsigned int) nrows, (unsigned int) nchannels_dst, (unsigned int) nsamples_or_ntokens);
            mul_mat_vec_f32_nc_sm60<ncols_dst><<<grid_f32, 128, 0, stream>>>(
                x, y, dst, (int) ncols, (int) nrows,
                (int) stride_row, (int) stride_col_y, (int) stride_col_dst,
                channel_ratio_fd, (int) stride_channel_x, (int) stride_channel_y, (int) stride_channel_dst,
                sample_ratio_fd, (int) stride_sample_x, (int) stride_sample_y, (int) stride_sample_dst);
            return;
        }
    }

    int64_t block_size_best = warp_size;
    int64_t niter_best      = (ncols + 2*warp_size - 1) / (2*warp_size);
    int64_t max_block_size  = 256;
    if(ggml_cuda_info().devices[device].cc > GGML_CUDA_CC_OFFSET_AMD && ggml_cuda_info().devices[device].cc < GGML_CUDA_CC_RDNA1) {
        max_block_size = 128;
    }
    for (int64_t block_size = 2*warp_size; block_size <= max_block_size; block_size += warp_size) {
        const int64_t niter = (ncols + 2*block_size - 1) / (2*block_size);
        if (niter < niter_best) {
            niter_best      = niter;
            block_size_best = block_size;
        }
    }

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr;

    const int nbytes_shared = warp_size*sizeof(float) + (has_fusion ? warp_size*sizeof(float) : 0);
    const dim3 block_nums(nrows, nchannels_dst, nsamples_or_ntokens);
    const dim3 block_dims(block_size_best, 1, 1);
    switch (block_size_best) {
        case   32: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 32, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case   64: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 64, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case   96: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 96, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case  128: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 128, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case  160: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 160, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case  192: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 192, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case  224: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 224, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case  256: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 256, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        default:
            GGML_ABORT("fatal error");
    }
}

template <typename T, typename type_acc, typename T_y>
static void mul_mat_vec_f_cuda_switch_ncols_dst(
        const T * x, const T_y * y, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int64_t ncols, const int64_t nrows, const int64_t ncols_dst,
        const int64_t stride_row, const int64_t stride_col_y, const int64_t stride_col_dst,
        const int64_t nchannels_x, const int64_t nchannels_y, const int64_t nchannels_dst,
        const int64_t stride_channel_x, const int64_t stride_channel_y, const int64_t stride_channel_dst, const int64_t nsamples_x,
        const int64_t nsamples_dst, const int64_t stride_sample_x, const int64_t stride_sample_y, const int64_t stride_sample_dst,
        const int64_t ids_stride, cudaStream_t stream,
        half * ar_peer = nullptr, bool * ar_pushed = nullptr) {

    const bool has_ids = ids != nullptr;

    if (has_ids && ncols_dst > 1) {
        // Multi-token MUL_MAT_ID path only - single-token goes through regular path below
        constexpr int c_ncols_dst = 1;
        launch_mul_mat_vec_f_cuda<T, type_acc, c_ncols_dst, true>
            (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
             nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
             stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
             ncols_dst, ids_stride, stream);
        return;
    }

    if (has_ids) {
        // Single-token MUL_MAT_ID path
        constexpr int c_ncols_dst = 1;
        launch_mul_mat_vec_f_cuda<T, type_acc, c_ncols_dst>
            (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
             nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
             stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
             ncols_dst, ids_stride, stream);
        return;
    }

    switch (ncols_dst) {
        case 1:
            launch_mul_mat_vec_f_cuda<T, type_acc, 1>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream, ar_peer, ar_pushed);
            break;
        case 2:
            launch_mul_mat_vec_f_cuda<T, type_acc, 2>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 3:
            launch_mul_mat_vec_f_cuda<T, type_acc, 3>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 4:
            launch_mul_mat_vec_f_cuda<T, type_acc, 4>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 5:
            launch_mul_mat_vec_f_cuda<T, type_acc, 5>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 6:
            launch_mul_mat_vec_f_cuda<T, type_acc, 6>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 7:
            launch_mul_mat_vec_f_cuda<T, type_acc, 7>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 8:
            launch_mul_mat_vec_f_cuda<T, type_acc, 8>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

template<typename T, typename T_y>
static void mul_mat_vec_f_cuda(
        const T * x, const T_y * y, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int64_t ncols, const int64_t nrows, const int64_t ncols_dst,
        const int64_t stride_row, const int64_t stride_col_y, const int stride_col_dst,
        const int64_t nchannels_x, const int64_t nchannels_y, const int64_t nchannels_dst,
        const int64_t stride_channel_x, const int64_t stride_channel_y, const int64_t stride_channel_dst, const int64_t nsamples_x,
        const int64_t nsamples_dst, const int64_t stride_sample_x, const int64_t stride_sample_y, const int64_t stride_sample_dst,
        const int64_t ids_stride, enum ggml_prec prec, cudaStream_t stream,
        half * ar_peer = nullptr, bool * ar_pushed = nullptr) {

    if constexpr(std::is_same_v<T, half> || std::is_same_v<T, ggml_fp8_e4m3_t>) {
        if (prec == GGML_PREC_UNDEFINED) {
            mul_mat_vec_f_cuda_switch_ncols_dst<T, half>
                (x, y, ids, fusion, dst, ncols, nrows, ncols_dst, stride_row, stride_col_y, stride_col_dst,
                nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, ar_peer, ar_pushed);
            return;
        }
    }
    mul_mat_vec_f_cuda_switch_ncols_dst<T, float>
        (x, y, ids, fusion, dst, ncols, nrows, ncols_dst, stride_row, stride_col_y, stride_col_dst,
        nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
        stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, ar_peer, ar_pushed);
}

void ggml_cuda_mul_mat_vec_f(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
    const ggml_cuda_mm_fusion_args_host * fusion) {
    // a BF16 src1 only for BF16 and FP8 weights
    GGML_ASSERT(        src1->type == GGML_TYPE_F32 ||
                       (src1->type == GGML_TYPE_BF16 && (src0->type == GGML_TYPE_BF16 || src0->type == GGML_TYPE_F8_E4M3)));
    GGML_ASSERT(!ids ||  ids->type == GGML_TYPE_I32);
    GGML_ASSERT(         dst->type == GGML_TYPE_F32);

    GGML_TENSOR_BINARY_OP_LOCALS;

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(!ids || ne12 <= MMVF_MAX_BATCH_SIZE);
    GGML_ASSERT(ne13 == ne3);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(src0->type != GGML_TYPE_F8_E4M3 || (uintptr_t) src0->data % alignof(uint16_t) == 0);

    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    // the fused GLU path gets the GLU node as dst, which carries no matmul precision, so it accumulates in F32
    // (FP8 E4M3 on NV130/NV168 uses HFMA2 accumulation when NV_OPT_FP8 != 0)
    const bool allow_fp16_acc = fast_fp16_available(cc) &&
                                (!(fusion && fusion->gate) || ((src0->type == GGML_TYPE_F8_E4M3 && nv_is_130(cc) && nv_opt_fp8()) || (src0->type == GGML_TYPE_F16 && nv_is_130(cc) && nv_opt_global()))) &&
                                (src0->type != GGML_TYPE_F8_E4M3 || (nv_is_130(cc) && nv_opt_fp8()));
    const enum ggml_prec prec = allow_fp16_acc ? ggml_prec_get_acc(dst) : GGML_PREC_F32;

    const float   * src1_d =       (const float   *) src1->data;
    const int32_t *  ids_d = ids ? (const int32_t *)  ids->data : nullptr;
    float         *  dst_d =       (float         *)  dst->data;

    ggml_cuda_mm_fusion_args_device fusion_local{};

    if (fusion) {
        GGML_ASSERT( !ids || dst->ne[2] == 1);
        GGML_ASSERT(  ids || dst->ne[1] == 1);
        GGML_ASSERT((fusion->x_scale == nullptr && fusion->gate_scale == nullptr) || src0->type == GGML_TYPE_F8_E4M3);
        if (fusion->x_bias) {
            GGML_ASSERT(fusion->x_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->x_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->x_bias->ne[1] == src0->ne[2]);
            fusion_local.x_bias = fusion->x_bias->data;
        }
        if (fusion->gate) {
            GGML_ASSERT(fusion->gate->type == src0->type && ggml_are_same_stride(fusion->gate, src0));
            GGML_ASSERT(src0->type != GGML_TYPE_F8_E4M3 || (uintptr_t) fusion->gate->data % alignof(uint16_t) == 0);
            fusion_local.gate = fusion->gate->data;
        }
        if (fusion->gate_bias) {
            GGML_ASSERT(fusion->gate_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->gate_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->gate_bias->ne[1] == src0->ne[2]);
            fusion_local.gate_bias = fusion->gate_bias->data;
        }
        if (fusion->x_scale) {
            GGML_ASSERT(fusion->x_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->x_scale));
            GGML_ASSERT(ggml_nelements(fusion->x_scale) == (ids ? src0->ne[2] : 1));
            fusion_local.x_scale = fusion->x_scale->data;
        }
        if (fusion->gate_scale) {
            GGML_ASSERT(fusion->gate_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->gate_scale));
            GGML_ASSERT(ggml_nelements(fusion->gate_scale) == (ids ? src0->ne[2] : 1));
            fusion_local.gate_scale = fusion->gate_scale->data;
        }
        fusion_local.glu_op = fusion->glu_op;
        fusion_local.glu_limit = fusion->glu_limit;
    }

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s11 = src1->nb[1] / ts_src1;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s12 = src1->nb[2] / ts_src1;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s13 = src1->nb[3] / ts_src1;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    // For MUL_MAT_ID the memory layout is different than for MUL_MAT:
    const int64_t ncols_dst          = ids ? ne2  : ne1;
    const int64_t nchannels_y        = ids ? ne11 : ne12;
    const int64_t nchannels_dst      = ids ? ne1  : ne2;
    const int64_t stride_col_dst     = ids ? s2   : s1;
    const int64_t stride_col_y       = ids ? s12  : s11;
    const int64_t stride_channel_dst = ids ? s1   : s2;
    const int64_t stride_channel_y   = ids ? s11  : s12;

    const int64_t ids_stride = ids ? ids->nb[1] / ggml_type_size(ids->type) : 0;

    const bool no_fusion = fusion == nullptr || (fusion->gate == nullptr && fusion->x_bias == nullptr &&
            fusion->gate_bias == nullptr && fusion->x_scale == nullptr && fusion->gate_scale == nullptr);
    if (src0->type == GGML_TYPE_F16 && src1->type == GGML_TYPE_F32 && ids == nullptr &&
            prec == GGML_PREC_UNDEFINED && nv_is_130(cc) && no_fusion &&
            ne00 >= 4096 && ne00 <= 0x7fffffffLL && ne01 >= 1 && ne01 <= 4 &&
            ncols_dst >= 2 && ncols_dst <= 8 &&
            ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1 && ne2 == 1 && ne3 == 1 &&
            (ne00 % 8) == 0 && (s01 % 8) == 0 && (s11 % 4) == 0 &&
            s01 <= 0x7fffffffLL && s11 <= 0x7fffffffLL && s1 <= 0x7fffffffLL &&
            (((uintptr_t) src0->data & 15) == 0) && (((uintptr_t) src1_d & 15) == 0) &&
            ctx.mmvf_splitk_ws != nullptr && ctx.mmvf_splitk_retire != nullptr &&
            ctx.curr_stream_no >= 0 && ctx.curr_stream_no < GGML_CUDA_MAX_STREAMS) {
        ctx.shexp_pre.valid = false;
        float * ws = ctx.mmvf_splitk_ws + (size_t) ctx.curr_stream_no * ggml_backend_cuda_context::MMVF_SPLITK_WS_FLOATS;
        int * retire = ctx.mmvf_splitk_retire + ctx.curr_stream_no;
        const int K = (int) ne00;
        const int M = (int) ne01;
        const int sr = (int) s01;
        const int sy = (int) s11;
        const int sd = (int) s1;
        switch (ncols_dst) {
            case 2: mul_mat_vec_f16_splitk_sm60<2><<<20, 64, 0, ctx.stream()>>>((const half *) src0->data, src1_d, dst_d, ws, retire, K, M, sr, sy, sd); return;
            case 3: mul_mat_vec_f16_splitk_sm60<3><<<20, 64, 0, ctx.stream()>>>((const half *) src0->data, src1_d, dst_d, ws, retire, K, M, sr, sy, sd); return;
            case 4: mul_mat_vec_f16_splitk_sm60<4><<<20, 64, 0, ctx.stream()>>>((const half *) src0->data, src1_d, dst_d, ws, retire, K, M, sr, sy, sd); return;
            case 5: mul_mat_vec_f16_splitk_sm60<5><<<20, 64, 0, ctx.stream()>>>((const half *) src0->data, src1_d, dst_d, ws, retire, K, M, sr, sy, sd); return;
            case 6: mul_mat_vec_f16_splitk_sm60<6><<<20, 64, 0, ctx.stream()>>>((const half *) src0->data, src1_d, dst_d, ws, retire, K, M, sr, sy, sd); return;
            case 7: mul_mat_vec_f16_splitk_sm60<7><<<20, 64, 0, ctx.stream()>>>((const half *) src0->data, src1_d, dst_d, ws, retire, K, M, sr, sy, sd); return;
            case 8: mul_mat_vec_f16_splitk_sm60<8><<<20, 64, 0, ctx.stream()>>>((const half *) src0->data, src1_d, dst_d, ws, retire, K, M, sr, sy, sd); return;
            default: break;
        }
    }

    switch (src0->type) {
        case GGML_TYPE_F32: {
            const float * src0_d = (const float *) src0->data;
            mul_mat_vec_f_cuda(src0_d, src1_d, ids_d, fusion_local, dst_d, ne00, ne01, ncols_dst, s01, stride_col_y, stride_col_dst,
                ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
                ne03,              ne3,           s03, s13,              s3,                 ids_stride, prec, ctx.stream());
        } break;
        case GGML_TYPE_F16: {
            const half * src0_d = (const half *) src0->data;
            mul_mat_vec_f_cuda(src0_d, src1_d, ids_d, fusion_local, dst_d, ne00, ne01, ncols_dst, s01, stride_col_y, stride_col_dst,
                ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
                ne03,              ne3,           s03, s13,              s3,                 ids_stride, prec, ctx.stream());
        } break;
        case GGML_TYPE_BF16: {
            const nv_bfloat16 * src0_d = (const nv_bfloat16 *) src0->data;
            if (src1->type == GGML_TYPE_BF16) {
                mul_mat_vec_f_cuda(src0_d, (const nv_bfloat16 *) src1->data, ids_d, fusion_local, dst_d, ne00, ne01, ncols_dst, s01,
                    stride_col_y, stride_col_dst, ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
                    ne03,              ne3,           s03, s13,              s3,                 ids_stride, prec, ctx.stream());
                break;
            }
            mul_mat_vec_f_cuda(src0_d, src1_d, ids_d, fusion_local, dst_d, ne00, ne01, ncols_dst, s01, stride_col_y, stride_col_dst,
                ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
                ne03,              ne3,           s03, s13,              s3,                 ids_stride, prec, ctx.stream());
        } break;
        case GGML_TYPE_F8_E4M3: {
            const ggml_fp8_e4m3_t * src0_d = (const ggml_fp8_e4m3_t *) src0->data;
            if (src1->type == GGML_TYPE_BF16) {
                mul_mat_vec_f_cuda(src0_d, (const nv_bfloat16 *) src1->data, ids_d, fusion_local, dst_d, ne00, ne01, ncols_dst, s01,
                    stride_col_y, stride_col_dst, ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
                    ne03, ne3, s03, s13, s3, ids_stride, prec, ctx.stream());
                break;
            }
            half * ar_peer = nullptr;
            bool * ar_pushed = nullptr;
            if (ncols_dst == 1 && nchannels_dst == 1 && ne3 == 1 && ids_d == nullptr &&
                    ctx.ar_push.peer != nullptr && !ctx.ar_push.pushed &&
                    ctx.ar_push.node == dst && ctx.ar_push.ne == ne01) {
                ar_peer   = ctx.ar_push.peer;
                ar_pushed = &ctx.ar_push.pushed;
            }
            mul_mat_vec_f_cuda(src0_d, src1_d, ids_d, fusion_local, dst_d, ne00, ne01, ncols_dst, s01, stride_col_y, stride_col_dst,
                ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
                ne03, ne3, s03, s13, s3, ids_stride, prec, ctx.stream(), ar_peer, ar_pushed);
        } break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(src0->type));
    }
}

void ggml_cuda_op_mul_mat_vec_f(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream) {

    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);

    const int64_t ne00 = src0->ne[0];
    const int64_t ne10 = src1->ne[0];
    const int64_t ne0  =  dst->ne[0];
    const int64_t row_diff = row_high - row_low;

    const int id = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[id].cc;
    const enum ggml_prec prec = fast_fp16_available(cc) ? ggml_prec_get_acc(dst) : GGML_PREC_F32;

    // ggml_cuda_op provides single, contiguous matrices
    const int64_t stride_row         = ne00;
    const int64_t stride_col_y       = ne10;
    const int64_t stride_col_dst     = id == ctx.device ? ne0 : row_diff; // main device has larger memory buffer
    const int64_t nchannels_x        = 1;
    const int64_t nchannels_y        = 1;
    const int64_t nchannels_dst      = 1;
    const int64_t stride_channel_x   = 0;
    const int64_t stride_channel_y   = 0;
    const int64_t stride_channel_dst = 0;
    const int64_t nsamples_x         = 1;
    const int64_t nsamples_dst       = 1;
    const int64_t stride_sample_x    = 0;
    const int64_t stride_sample_y    = 0;
    const int64_t stride_sample_dst  = 0;

    ggml_cuda_mm_fusion_args_device empty{};
    switch (src0->type) {
        case GGML_TYPE_F32: {
            const float * src0_d = (const float *) src0_dd_i;
            mul_mat_vec_f_cuda(src0_d, src1_ddf_i, nullptr, empty, dst_dd_i, ne00, row_diff, src1_ncols, stride_row, stride_col_y, stride_col_dst,
                nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, 0, prec, stream);
        } break;
        case GGML_TYPE_F16: {
            const half * src0_d = (const half *) src0_dd_i;
            mul_mat_vec_f_cuda(src0_d, src1_ddf_i, nullptr, empty, dst_dd_i, ne00, row_diff, src1_ncols, stride_row, stride_col_y, stride_col_dst,
                nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, 0, prec, stream);
        } break;
        case GGML_TYPE_BF16: {
            const nv_bfloat16 * src0_d = (const nv_bfloat16 *) src0_dd_i;
            mul_mat_vec_f_cuda(src0_d, src1_ddf_i, nullptr, empty, dst_dd_i, ne00, row_diff, src1_ncols, stride_row, stride_col_y, stride_col_dst,
                nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, 0, prec, stream);
        } break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(src0->type));
    }

    GGML_UNUSED_VARS(ctx, src1, dst, src1_ddq_i, src1_ncols, src1_padded_row_size);
}

bool ggml_cuda_should_use_mmvf(const ggml_tensor * src0, ggml_type type_src1, int cc, int warp_size, int64_t ne11, bool mul_mat_id, bool has_tensor_cores) {
    const ggml_type type_src0 = src0->type;
    const int64_t * src0_ne = src0->ne;
    const size_t * src0_nb = src0->nb;

    if (src0_ne[0] % 2 != 0) {
        return false;
    }

    const size_t ts = ggml_type_size(type_src0);
    if (src0_nb[0] != ts) {
        return false;
    }

    if (!ggml_cuda_is_aligned(src0, 2*ts)) {
        return false;
    }

    // MMVF reads a BF16 src1 only for BF16 and FP8 weights
    if (type_src1 == GGML_TYPE_BF16 && type_src0 != GGML_TYPE_BF16 && type_src0 != GGML_TYPE_F8_E4M3) {
        return false;
    }

    if (mul_mat_id) {
        // FP8 experts on all GPUs, F32/F16/BF16 experts on AMD, and BF16 experts with a BF16 src1, which MMF can not read
        // (with an F32 src1 NVIDIA takes MMF where it supports the experts, otherwise the sorted fallback)
        switch (type_src0) {
            case GGML_TYPE_F32:
            case GGML_TYPE_F16:
            case GGML_TYPE_BF16:
                return ne11 <= MMVF_MAX_BATCH_SIZE && (GGML_CUDA_CC_IS_AMD(cc) || type_src1 == GGML_TYPE_BF16);
            case GGML_TYPE_F8_E4M3:
                return ne11 <= MMVF_MAX_BATCH_SIZE;
            default:
                return false;
        }
    }

    switch (type_src0) {
        case GGML_TYPE_F32:
            if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
                if (ampere_mma_available(cc)) {
                    return ne11 <= 3;
                }
                if (cc >= GGML_CUDA_CC_TURING) {
                    return ne11 <= 4;
                }
                if (nv_opt_global() && nv_is_130(cc) && src0_ne[1] <= 1024) {
                    return ne11 <= MMVF_MAX_BATCH_SIZE;
                }
                return ne11 <= 3;
            } else if (GGML_CUDA_CC_IS_AMD(cc)) {
                if (fp32_mma_hardware_available(cc)) {
                    return ne11 <= 3;
                }
                return ne11 <= MMVF_MAX_BATCH_SIZE;
            }
            return ne11 <= MMVF_MAX_BATCH_SIZE;
        case GGML_TYPE_F16:
            if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
                const bool src0_small = (src0_ne[1] <= 512 || src0_ne[2]*src0_ne[3] == 1);
                // MMF needs full row tiles, for other row counts MMVF still beats cuBLAS at small batch size
                if (src0_small && !ggml_cuda_should_use_mmf(type_src0, cc, warp_size, src0_ne, src0_nb, ne11, /*mul_mat_id =*/ false, has_tensor_cores)) {
                    return ne11 <= MMVF_MAX_BATCH_SIZE;
                }
                if (ampere_mma_available(cc)) {
                    return src0_small && ne11 == 1;
                }
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    return src0_small && ne11 <= 4;
                }
                if (fp16_mma_hardware_available(cc, has_tensor_cores)) {
                    return src0_small && ne11 <= 3;
                }
                return ne11 <= MMVF_MAX_BATCH_SIZE;
            } else if (GGML_CUDA_CC_IS_AMD(cc)) {
                if (GGML_CUDA_CC_IS_RDNA(cc) && !ggml_cuda_should_use_mmf(type_src0, cc, warp_size, src0_ne, src0_nb, ne11, /*mul_mat_id =*/ false, has_tensor_cores)) {
                    return ne11 <= MMVF_MAX_BATCH_SIZE;
                }
                if (fp16_mma_hardware_available(cc, has_tensor_cores)) {
                    if (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
                        return ne11 <= 3;
                    }
                    if (GGML_CUDA_CC_IS_RDNA4(cc)) {
                        return ne11 <= 5;
                    }
                    return ne11 <= 2;
                }
                return ne11 <= MMVF_MAX_BATCH_SIZE;
            }
            return ne11 <= MMVF_MAX_BATCH_SIZE;
        case GGML_TYPE_BF16:
            if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
                const bool src0_small = (src0_ne[1] <= 512 || src0_ne[2]*src0_ne[3] == 1);
                // MMF needs full row tiles, for other row counts MMVF still beats cuBLAS at small batch size
                if (src0_small && !ggml_cuda_should_use_mmf(type_src0, cc, warp_size, src0_ne, src0_nb, ne11, /*mul_mat_id =*/ false, has_tensor_cores)) {
                    return ne11 <= MMVF_MAX_BATCH_SIZE;
                }
                // MMF tiles 32 rows per block, so a matrix of few rows leaves most SMs idle while MMVF runs a block
                // per row: with a long enough K, MMVF wins for the small batches of speculative decoding as long as
                // its work (rows x batch) stays small relative to the SM count, with a budget that grows with K
                if (src0_small && src0_ne[0] >= 1024) {
                    const bool    blackwell = cc >= GGML_CUDA_CC_BLACKWELL;
                    const int     nsm       = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
                    const int64_t max_ncols = blackwell ? MMVF_MAX_BATCH_SIZE : 5;
                    const int64_t max_k     = blackwell ? 6144 : 4096;
                    if (ne11 <= max_ncols && src0_ne[1]*ne11*256 <= nsm*std::min(src0_ne[0], max_k)) {
                        return true;
                    }
                }
                if (ampere_mma_available(cc)) {
                    return src0_small && ne11 == 1;
                }
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    return src0_small && ne11 <= 4;
                }
                if (bf16_mma_hardware_available(cc)) {
                    return src0_small && ne11 <= 3;
                }
                return ne11 <= MMVF_MAX_BATCH_SIZE;
            } else if (GGML_CUDA_CC_IS_AMD(cc)) {
                if (GGML_CUDA_CC_IS_RDNA(cc) && !ggml_cuda_should_use_mmf(type_src0, cc, warp_size, src0_ne, src0_nb, ne11, /*mul_mat_id =*/ false, has_tensor_cores)) {
                    return ne11 <= MMVF_MAX_BATCH_SIZE;
                }
                if (bf16_mma_hardware_available(cc)) {
                    return ne11 <= 3;
                }
                return ne11 <= MMVF_MAX_BATCH_SIZE;
            }
            return ne11 <= MMVF_MAX_BATCH_SIZE;
        case GGML_TYPE_F8_E4M3:
            return ne11 <= MMVF_MAX_BATCH_SIZE;
        default:
            return false;
    }
}
