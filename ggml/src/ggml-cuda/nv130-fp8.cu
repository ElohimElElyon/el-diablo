#include "nv130-fp8.cuh"
#include "convert.cuh"
#include "no_fp8.cuh"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

// ============================================================================
// Scaled FP8 E4M3 -> F16 conversion & F16 -> F32 epilogue (NV130 || NV168)
// Zero HMUL2/HFMA2 emitted on NV134 (sm_61).
// ============================================================================

static __global__ void fp8_cvt_scaled_cont_vec4(
        const uint32_t * __restrict__ x, uint2 * __restrict__ y,
        const float * __restrict__ d_scale, int64_t k4) {
#if NV130 || NV168
    const int64_t i = (int64_t) blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= k4) return;
    half2 s_in;
    float s_out;
    no_fp8_split_scale(*d_scale, s_in, s_out);
    half2 h0, h1;
    no_fp8_e4m3x4_to_half2x2_raw(x[i], h0, h1);
    h0 = __hmul2(h0, s_in);
    h1 = __hmul2(h1, s_in);
    y[i] = make_uint2(*reinterpret_cast<const uint32_t *>(&h0), *reinterpret_cast<const uint32_t *>(&h1));
#else
    GGML_UNUSED_VARS(x, y, d_scale, k4);
#endif
}

static __global__ void fp8_cvt_scaled_nc(
        const uint8_t * __restrict__ x, half * __restrict__ y,
        const float * __restrict__ d_scale,
        int64_t ne00, int64_t ne01, int64_t ne02, int64_t ne03,
        int64_t s01, int64_t s02, int64_t s03) {
#if NV130 || NV168
    const int64_t i00 = (int64_t) blockDim.x * blockIdx.x + threadIdx.x;
    if (i00 >= ne00) return;
    half2 s_in;
    float s_out;
    no_fp8_split_scale(*d_scale, s_in, s_out);
    const half s_in_h = __low2half(s_in);
    const int64_t ne0203 = ne02 * ne03;
    for (int64_t i01 = blockIdx.y; i01 < ne01; i01 += gridDim.y) {
        for (int64_t i0203 = blockIdx.z; i0203 < ne0203; i0203 += gridDim.z) {
            const int64_t i02 = i0203 % ne02;
            const int64_t i03 = i0203 / ne02;
            const uint8_t b = x[i03 * s03 + i02 * s02 + i01 * s01 + i00];
            const half h = __low2half(no_fp8_e4m3x2_to_half2_raw((uint32_t) b));
            y[(i0203 * ne01 + i01) * ne00 + i00] = __hmul(h, s_in_h);
        }
    }
#else
    GGML_UNUSED_VARS(x, y, d_scale, ne00, ne01, ne02, ne03, s01, s02, s03);
#endif
}

static __global__ void fp8_epilogue_f16_to_f32_scaled_vec4(
        const uint2 * __restrict__ src, float4 * __restrict__ dst,
        const float * __restrict__ d_scale, int64_t n4) {
#if NV130 || NV168
    const int64_t i = (int64_t) blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n4) return;
    half2 s_in;
    float s_out;
    no_fp8_split_scale(*d_scale, s_in, s_out);
    const uint2 u = src[i];
    const float2 f0 = __half22float2(*reinterpret_cast<const half2 *>(&u.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const half2 *>(&u.y));
    dst[i] = make_float4(f0.x * s_out, f0.y * s_out, f1.x * s_out, f1.y * s_out);
#else
    GGML_UNUSED_VARS(src, dst, d_scale, n4);
#endif
}

static __global__ void fp8_epilogue_f16_to_f32_scaled(
        const half * __restrict__ src, float * __restrict__ dst,
        const float * __restrict__ d_scale, int64_t n) {
#if NV130 || NV168
    const int64_t i = (int64_t) blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    half2 s_in;
    float s_out;
    no_fp8_split_scale(*d_scale, s_in, s_out);
    dst[i] = __half2float(src[i]) * s_out;
#else
    GGML_UNUSED_VARS(src, dst, d_scale, n);
#endif
}

// ============================================================================
// NV130 (sm_60) Warp-Shuffle HFMA2 FP8 E4M3 GEMM for 2 <= N <= 8
// Uses zero-PRMT even/odd unpack (eo_raw_finite) paired with even/odd Y loads.
// ============================================================================

template <int BN, bool SPLIT_K = false>
__launch_bounds__(128, 4)
static __global__ void fp8_gemm_shfl_sm60(
        const uint8_t * __restrict__ W_ptr, const float * __restrict__ Y_ptr, float * __restrict__ D_ptr,
        const float * __restrict__ d_scale,
        int M, int N, int K, int nb01, int nb11_f, int ldc,
        int64_t stride_w, int64_t stride_y, int64_t stride_d,
        int split_k) {
#if NV130
    const int warp_id     = threadIdx.x >> 5;
    const int lane_id     = threadIdx.x & 31;
    const int row_in_warp = lane_id >> 2; // 0..7
    const int k_lane      = lane_id & 3;  // 0..3
    const int row         = blockIdx.x * 32 + warp_id * 8 + row_in_warp;
    const int sk          = SPLIT_K ? (blockIdx.z % split_k) : 0;
    const int batch       = SPLIT_K ? (blockIdx.z / split_k) : blockIdx.z;

    const uint8_t * W = W_ptr + batch * stride_w;
    const float   * Y = Y_ptr + batch * stride_y;
    float         * D = D_ptr + batch * stride_d;

    const int total_k64 = K >> 6;
    const int c0 = SPLIT_K ? ((total_k64 * sk) / split_k) : 0;
    const int c1 = SPLIT_K ? ((total_k64 * (sk + 1)) / split_k) : total_k64;

    float acc[BN] = {0.0f};
    for (int c = c0; c < c1; ++c) {
        const int k_base = (c << 6) + (k_lane << 4);
        half2 w0, w1, w2, w3, w4, w5, w6, w7;
        if (row < M) {
            const uint4 u = *reinterpret_cast<const uint4 *>(W + int64_t(row) * nb01 + k_base);
            no_fp8_e4m3x4_to_half2x2_eo_raw_finite(u.x, w0, w1);
            no_fp8_e4m3x4_to_half2x2_eo_raw_finite(u.y, w2, w3);
            no_fp8_e4m3x4_to_half2x2_eo_raw_finite(u.z, w4, w5);
            no_fp8_e4m3x4_to_half2x2_eo_raw_finite(u.w, w6, w7);
        }
#pragma unroll
        for (int n_blk = 0; n_blk < BN; n_blk += 8) {
            const int col_load = n_blk + row_in_warp;
            half2 y_h[8];
            if (col_load < N) {
                const float4 f0 = *reinterpret_cast<const float4 *>(Y + int64_t(col_load) * nb11_f + k_base + 0);
                const float4 f1 = *reinterpret_cast<const float4 *>(Y + int64_t(col_load) * nb11_f + k_base + 4);
                const float4 f2 = *reinterpret_cast<const float4 *>(Y + int64_t(col_load) * nb11_f + k_base + 8);
                const float4 f3 = *reinterpret_cast<const float4 *>(Y + int64_t(col_load) * nb11_f + k_base + 12);
                y_h[0] = __float22half2_rn(make_float2(f0.x, f0.z));
                y_h[1] = __float22half2_rn(make_float2(f0.y, f0.w));
                y_h[2] = __float22half2_rn(make_float2(f1.x, f1.z));
                y_h[3] = __float22half2_rn(make_float2(f1.y, f1.w));
                y_h[4] = __float22half2_rn(make_float2(f2.x, f2.z));
                y_h[5] = __float22half2_rn(make_float2(f2.y, f2.w));
                y_h[6] = __float22half2_rn(make_float2(f3.x, f3.z));
                y_h[7] = __float22half2_rn(make_float2(f3.y, f3.w));
            }
            const int lim = (BN - n_blk < 8) ? (BN - n_blk) : 8;
#pragma unroll
            for (int j = 0; j < lim; ++j) {
                const int src_lane = (j << 2) | k_lane;
                half2 ha = make_half2(0.0f, 0.0f);
#pragma unroll
                for (int kk = 0; kk < 8; ++kk) {
                    const uint32_t y_raw = __shfl_sync(0xffffffffu, *reinterpret_cast<const uint32_t *>(&y_h[kk]), src_lane);
                    const half2 yk = *reinterpret_cast<const half2 *>(&y_raw);
                    const half2 wk = (kk == 0) ? w0 : (kk == 1) ? w1 : (kk == 2) ? w2 : (kk == 3) ? w3 :
                                     (kk == 4) ? w4 : (kk == 5) ? w5 : (kk == 6) ? w6 : w7;
                    ha = __hfma2(wk, yk, ha);
                }
                acc[n_blk + j] += __low2float(ha) + __high2float(ha);
            }
        }
    }

    const float scale_full = (d_scale ? __ldg(d_scale) : 1.0f) * 256.0f;
#pragma unroll
    for (int ni = 0; ni < BN; ++ni) {
        acc[ni] += __shfl_xor_sync(0xffffffffu, acc[ni], 1);
        acc[ni] += __shfl_xor_sync(0xffffffffu, acc[ni], 2);
        if (k_lane == 0 && row < M && ni < N) {
            const float val = acc[ni] * scale_full;
            if constexpr (SPLIT_K) {
                if (c0 < c1) {
                    atomicAdd(&D[int64_t(ni) * ldc + row], val);
                }
            } else {
                D[int64_t(ni) * ldc + row] = val;
            }
        }
    }
#else
    GGML_UNUSED_VARS(W_ptr, Y_ptr, D_ptr, d_scale, M, N, K, nb01, nb11_f, ldc, stride_w, stride_y, stride_d, split_k);
#endif
}

// ============================================================================
// NV130 (sm_60) Shared-Memory Tiled 64xBN HFMA2 FP8 E4M3 GEMM for 9 <= N <= 128
// ============================================================================

template <int BN, bool SPLIT_K = false>
__launch_bounds__(128, 4)
static __global__ void fp8_gemm_hfma2_sm60(
        const uint8_t * __restrict__ W_ptr, const float * __restrict__ Y_ptr, float * __restrict__ D_ptr,
        const float * __restrict__ d_scale,
        int M, int N, int K, int nb01, int nb11_f, int ldc,
        int64_t stride_w, int64_t stride_y, int64_t stride_d,
        int split_k) {
#if NV130
    constexpr int BM = 64;
    constexpr int BK = 32;
    const int tid = threadIdx.x;
    const int block_m = blockIdx.x * BM;
    const int block_n = blockIdx.y * BN;
    const int sk      = SPLIT_K ? (blockIdx.z % split_k) : 0;
    const int batch   = SPLIT_K ? (blockIdx.z / split_k) : blockIdx.z;

    const uint8_t * W = W_ptr + batch * stride_w;
    const float   * Y = Y_ptr + batch * stride_y;
    float         * D = D_ptr + batch * stride_d;

    __shared__ half2 sW[BM][17];
    __shared__ half2 sY[BN][17];

    constexpr int TM = (BN == 16) ? 2 : 4;
    constexpr int TN = 4;
    float f_acc[TM][TN] = {{0.0f}};

    const int w_row = tid >> 1;
    const int w_half = tid & 1;
    const int tm = (BN == 16) ? ((tid & 31) * 2) : ((tid & 15) * 4);
    const int tn = (BN == 16) ? ((tid >> 5) * 4) : ((tid >> 4) * 4);

    const int total_chunks = K >> 5;
    const int c0 = SPLIT_K ? ((total_chunks * sk) / split_k) : 0;
    const int c1 = SPLIT_K ? ((total_chunks * (sk + 1)) / split_k) : total_chunks;

    for (int k0 = c0 << 5; k0 < (c1 << 5); k0 += BK) {
        if (block_m + w_row < M) {
            const uint4 u = *reinterpret_cast<const uint4 *>(W + int64_t(block_m + w_row) * nb01 + k0 + w_half * 16);
            half2 h0, h1, h2, h3, h4, h5, h6, h7;
            no_fp8_e4m3x4_to_half2x2_eo_raw_finite(u.x, h0, h1);
            no_fp8_e4m3x4_to_half2x2_eo_raw_finite(u.y, h2, h3);
            no_fp8_e4m3x4_to_half2x2_eo_raw_finite(u.z, h4, h5);
            no_fp8_e4m3x4_to_half2x2_eo_raw_finite(u.w, h6, h7);
            const int base_k = w_half * 8;
            sW[w_row][base_k + 0] = h0; sW[w_row][base_k + 1] = h1;
            sW[w_row][base_k + 2] = h2; sW[w_row][base_k + 3] = h3;
            sW[w_row][base_k + 4] = h4; sW[w_row][base_k + 5] = h5;
            sW[w_row][base_k + 6] = h6; sW[w_row][base_k + 7] = h7;
        } else {
            const int base_k = w_half * 8;
            const half2 z = make_half2(0.0f, 0.0f);
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) sW[w_row][base_k + kk] = z;
        }

        if constexpr (BN == 16) {
            const int y_n = tid >> 3;
            const int y_k = (tid & 7) * 4;
            if (block_n + y_n < N) {
                const float4 fv = *reinterpret_cast<const float4 *>(Y + int64_t(block_n + y_n) * nb11_f + k0 + y_k);
                sY[y_n][y_k / 2 + 0] = __float22half2_rn(make_float2(fv.x, fv.z));
                sY[y_n][y_k / 2 + 1] = __float22half2_rn(make_float2(fv.y, fv.w));
            } else {
                const half2 z = make_half2(0.0f, 0.0f);
                sY[y_n][y_k / 2 + 0] = z;
                sY[y_n][y_k / 2 + 1] = z;
            }
        } else {
#pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int idx = tid + pass * 128;
                const int y_n = idx >> 3;
                const int y_k = (idx & 7) * 4;
                if (block_n + y_n < N) {
                    const float4 fv = *reinterpret_cast<const float4 *>(Y + int64_t(block_n + y_n) * nb11_f + k0 + y_k);
                    sY[y_n][y_k / 2 + 0] = __float22half2_rn(make_float2(fv.x, fv.z));
                    sY[y_n][y_k / 2 + 1] = __float22half2_rn(make_float2(fv.y, fv.w));
                } else {
                    const half2 z = make_half2(0.0f, 0.0f);
                    sY[y_n][y_k / 2 + 0] = z;
                    sY[y_n][y_k / 2 + 1] = z;
                }
            }
        }
        __syncthreads();

        half2 h_acc[TM][TN] = {{make_half2(0.0f, 0.0f)}};
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            half2 w_reg[TM];
#pragma unroll
            for (int mi = 0; mi < TM; ++mi) w_reg[mi] = sW[tm + mi][kk];
#pragma unroll
            for (int ni = 0; ni < TN; ++ni) {
                const half2 y_reg = sY[tn + ni][kk];
#pragma unroll
                for (int mi = 0; mi < TM; ++mi) {
                    h_acc[mi][ni] = __hfma2(w_reg[mi], y_reg, h_acc[mi][ni]);
                }
            }
        }
#pragma unroll
        for (int mi = 0; mi < TM; ++mi) {
#pragma unroll
            for (int ni = 0; ni < TN; ++ni) {
                f_acc[mi][ni] += __low2float(h_acc[mi][ni]) + __high2float(h_acc[mi][ni]);
            }
        }
        __syncthreads();
    }

    const float scale_full = (d_scale ? __ldg(d_scale) : 1.0f) * 256.0f;
#pragma unroll
    for (int ni = 0; ni < TN; ++ni) {
        const int gn = block_n + tn + ni;
        if (gn < N) {
#pragma unroll
            for (int mi = 0; mi < TM; ++mi) {
                const int gm = block_m + tm + mi;
                if (gm < M) {
                    const float val = f_acc[mi][ni] * scale_full;
                    if constexpr (SPLIT_K) {
                        if (c0 < c1) {
                            atomicAdd(&D[int64_t(gn) * ldc + gm], val);
                        }
                    } else {
                        D[int64_t(gn) * ldc + gm] = val;
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(W_ptr, Y_ptr, D_ptr, d_scale, M, N, K, nb01, nb11_f, ldc, stride_w, stride_y, stride_d, split_k);
#endif
}

bool ggml_cuda_mul_mat_fp8_nv(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor *         src0,
        const ggml_tensor *         src1,
        ggml_tensor *               dst,
        const ggml_tensor *         weight_scale) {
    if (!nv_opt_fp8()) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!nv_has_fast_fp16(cc) || ggml_cuda_info().devices[ctx.device].prefer_fp32_acc) {
        return false;
    }
    if (src0->type != GGML_TYPE_F8_E4M3 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst)) {
        return false;
    }
    if (ggml_prec_get_acc(dst) == GGML_PREC_F32) {
        return false;
    }
    if (weight_scale && (weight_scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(weight_scale) || ggml_nelements(weight_scale) != 1)) {
        return false;
    }
    const char * env_c = std::getenv("GGML_CUDA_CUBLAS_COMPUTE_TYPE");
    if (env_c != nullptr && (std::strcmp(env_c, "f32") == 0 || std::strcmp(env_c, "F32") == 0 ||
                             std::strcmp(env_c, "bf16") == 0 || std::strcmp(env_c, "BF16") == 0)) {
        return false;
    }

    GGML_TENSOR_BINARY_OP_LOCALS
    if (ne11 < 2) {
        return false;
    }
    cudaStream_t stream = ctx.stream();
    const float * d_scale = weight_scale ? (const float *) weight_scale->data : nullptr;
    const int64_t ldc = nb1 / sizeof(float);
    const int64_t r2 = ne12 / ne02;
    const int64_t r3 = ne13 / ne03;

    const bool is_src0_cont_2 = ggml_is_contiguous_2(src0);
    const bool is_src1_cont_2 = ggml_is_contiguous_2(src1);

    // Path A: NV130 native HFMA2 GEMM for 2 <= N <= 128 (both scaled and unscaled).
    if (nv_is_130(cc) && ne11 <= 128 &&
        (ne00 % 32 == 0) && ((uintptr_t) src0->data % 16 == 0) && (nb01 % 16 == 0) &&
        (nb02 % 16 == 0) && (nb03 % 16 == 0) &&
        ((uintptr_t) src1->data % 16 == 0) && (nb11 % 16 == 0) &&
        (nb12 % 16 == 0) && (nb13 % 16 == 0) &&
        ((ne12 == 1 && ne13 == 1) || (r2 == 1 && r3 == 1 && is_src0_cont_2 && is_src1_cont_2))) {
        const int64_t stride_w = (ne02 == 1) ? nb03 : nb02;
        const int64_t stride_y = (ne12 == 1) ? (nb13 / sizeof(float)) : (nb12 / sizeof(float));
        const int64_t stride_d = (ne12 == 1) ? (nb3  / sizeof(float)) : (nb2  / sizeof(float));
        const int64_t n_batch  = ne12 * ne13;

        if (ne11 <= 8 && (ne00 % 64 == 0)) {
            const int64_t m_tiles_s  = (ne01 + 31) / 32;
            const int64_t xy_tiles_s = m_tiles_s * n_batch;
            const int k_chunks_s     = (int) (ne00 / 64);
            const int splitk_target_s = 168;
            int split_k_s = 1;
            if (xy_tiles_s < splitk_target_s && k_chunks_s >= 4 && n_batch * splitk_target_s <= 65535) {
                const int max_sk  = std::max(1, k_chunks_s / 2);
                const int want_sk = (int) ((splitk_target_s + xy_tiles_s - 1) / xy_tiles_s);
                split_k_s = std::min(max_sk, want_sk);
                if (split_k_s < 2) split_k_s = 1;
            }
            const dim3 grid_s((unsigned int) m_tiles_s, 1, (unsigned int) (n_batch * split_k_s));
            if (split_k_s > 1) {
                CUDA_CHECK(cudaMemsetAsync(dst->data, 0, ggml_nbytes(dst), stream));
            }
            auto launch_shfl = [&](auto bn_tag) {
                constexpr int BN_S = decltype(bn_tag)::value;
                if (split_k_s > 1) {
                    fp8_gemm_shfl_sm60<BN_S, true><<<grid_s, 128, 0, stream>>>(
                        (const uint8_t *) src0->data, (const float *) src1->data, (float *) dst->data,
                        d_scale, (int) ne01, (int) ne11, (int) ne00, (int) nb01, (int) (nb11 / sizeof(float)), (int) ldc,
                        stride_w, stride_y, stride_d, split_k_s);
                } else {
                    fp8_gemm_shfl_sm60<BN_S, false><<<grid_s, 128, 0, stream>>>(
                        (const uint8_t *) src0->data, (const float *) src1->data, (float *) dst->data,
                        d_scale, (int) ne01, (int) ne11, (int) ne00, (int) nb01, (int) (nb11 / sizeof(float)), (int) ldc,
                        stride_w, stride_y, stride_d, 1);
                }
            };
            if (ne11 <= 4) {
                launch_shfl(std::integral_constant<int, 4>{});
            } else {
                launch_shfl(std::integral_constant<int, 8>{});
            }
            return true;
        }

        const int64_t bn       = (ne11 <= 16) ? 16 : 32;
        const int64_t m_tiles  = (ne01 + 63) / 64;
        const int64_t n_tiles  = (ne11 + bn - 1) / bn;
        const int64_t xy_tiles = m_tiles * n_tiles * n_batch;
        const int k_chunks     = (int) (ne00 / 32);
        const int splitk_target = (ne11 <= 32) ? 168 : 112;
        int split_k = 1;
        if (xy_tiles < splitk_target && k_chunks >= 8 && n_batch * splitk_target <= 65535) {
            const int max_sk  = std::max(1, k_chunks / 4);
            const int want_sk = (int) ((splitk_target + xy_tiles - 1) / xy_tiles);
            split_k = std::min(max_sk, want_sk);
            if (split_k < 2) split_k = 1;
        }
        const dim3 grid((unsigned int) m_tiles, (unsigned int) n_tiles, (unsigned int) (n_batch * split_k));
        if (split_k > 1) {
            CUDA_CHECK(cudaMemsetAsync(dst->data, 0, ggml_nbytes(dst), stream));
        }
        if (ne11 <= 16) {
            if (split_k > 1) {
                fp8_gemm_hfma2_sm60<16, true><<<grid, 128, 0, stream>>>(
                    (const uint8_t *) src0->data, (const float *) src1->data, (float *) dst->data,
                    d_scale, (int) ne01, (int) ne11, (int) ne00, (int) nb01, (int) (nb11 / sizeof(float)), (int) ldc,
                    stride_w, stride_y, stride_d, split_k);
            } else {
                fp8_gemm_hfma2_sm60<16, false><<<grid, 128, 0, stream>>>(
                    (const uint8_t *) src0->data, (const float *) src1->data, (float *) dst->data,
                    d_scale, (int) ne01, (int) ne11, (int) ne00, (int) nb01, (int) (nb11 / sizeof(float)), (int) ldc,
                    stride_w, stride_y, stride_d, 1);
            }
        } else {
            if (split_k > 1) {
                fp8_gemm_hfma2_sm60<32, true><<<grid, 128, 0, stream>>>(
                    (const uint8_t *) src0->data, (const float *) src1->data, (float *) dst->data,
                    d_scale, (int) ne01, (int) ne11, (int) ne00, (int) nb01, (int) (nb11 / sizeof(float)), (int) ldc,
                    stride_w, stride_y, stride_d, split_k);
            } else {
                fp8_gemm_hfma2_sm60<32, false><<<grid, 128, 0, stream>>>(
                    (const uint8_t *) src0->data, (const float *) src1->data, (float *) dst->data,
                    d_scale, (int) ne01, (int) ne11, (int) ne00, (int) nb01, (int) (nb11 / sizeof(float)), (int) ldc,
                    stride_w, stride_y, stride_d, 1);
            }
        }
        return true;
    }

    // Path B: Scaled FP8 -> F16 cuBLAS HGEMM for N > 128 (NV130 || NV168).
    // Unscaled FP8 falls through to upstream ggml_cuda_mul_mat_cublas.
    if (!weight_scale) {
        return false;
    }

    const int64_t ne_src0 = ggml_nelements(src0);
    const int64_t ne_src1 = ggml_nelements(src1);
    const int64_t ne_dst  = ggml_nelements(dst);
    cublasHandle_t cublas_h = ctx.cublas_handle();

    ggml_cuda_pool_alloc<half> src0_f16(ctx.pool(), ne_src0);
    ggml_cuda_pool_alloc<half> src1_f16(ctx.pool(), ne_src1);
    ggml_cuda_pool_alloc<half> dst_f16(ctx.pool(), ne_dst);

    int64_t s01 = nb01 / sizeof(uint8_t);
    int64_t s02 = nb02 / sizeof(uint8_t);
    int64_t s03 = nb03 / sizeof(uint8_t);
    bool is_src0_cont_2_cublas = is_src0_cont_2;
    if (ggml_is_contiguously_allocated(src0) && (ne_src0 % 4 == 0) && ((uintptr_t) src0->data % 4 == 0) && ((uintptr_t) src0_f16.ptr % 8 == 0)) {
        const int64_t k4 = ne_src0 / 4;
        fp8_cvt_scaled_cont_vec4<<<(k4 + 255) / 256, 256, 0, stream>>>((const uint32_t *) src0->data, (uint2 *) src0_f16.ptr, d_scale, k4);
    } else {
        const dim3 nb((ne00 + 255) / 256, (int) std::min(ne01, (int64_t) 65535), (int) std::min(ne02 * ne03, (int64_t) 65535));
        fp8_cvt_scaled_nc<<<nb, 256, 0, stream>>>((const uint8_t *) src0->data, src0_f16.ptr, d_scale, ne00, ne01, ne02, ne03, s01, s02, s03);
        s01 = ne00;
        s02 = ne01 * s01;
        s03 = ne02 * s02;
        is_src0_cont_2_cublas = true;
    }

    int64_t s11 = nb11 / sizeof(float);
    int64_t s12 = nb12 / sizeof(float);
    int64_t s13 = nb13 / sizeof(float);
    bool is_src1_cont_2_cublas = is_src1_cont_2;
    if (ggml_is_contiguously_allocated(src1)) {
        ggml_get_to_fp16_cuda(GGML_TYPE_F32)(src1->data, src1_f16.ptr, ne_src1, stream);
    } else {
        ggml_get_to_fp16_nc_cuda(GGML_TYPE_F32)(src1->data, src1_f16.ptr, ne10, ne11, ne12, ne13, s11, s12, s13, stream);
        s11 = ne10;
        s12 = ne11 * s11;
        s13 = ne12 * s12;
        is_src1_cont_2_cublas = true;
    }

    const half alpha = 1.0;
    const half beta  = 0.0;
    // NV168 (TU116, no Tensor Cores) needs CUBLAS_COMPUTE_16F_PEDANTIC to hit native FP16 HGEMM.
    const cublasComputeType_t compute_type = nv_is_168(cc) ? CUBLAS_COMPUTE_16F_PEDANTIC : CUBLAS_COMPUTE_16F;
    const cublasGemmAlgo_t    algo         = nv_is_168(cc) ? CUBLAS_GEMM_DEFAULT : CUBLAS_GEMM_DEFAULT_TENSOR_OP;

    if (ne12 == 1 && ne13 == 1) {
        CUBLAS_CHECK(cublasGemmEx(
            cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
            ne01, ne11, ne10,
            &alpha, src0_f16.ptr, CUDA_R_16F, s01,
                    src1_f16.ptr, CUDA_R_16F, s11,
            &beta,  dst_f16.ptr,  CUDA_R_16F, ldc,
            compute_type, algo));
    } else if (r2 == 1 && r3 == 1 && is_src0_cont_2_cublas && is_src1_cont_2_cublas) {
        const int64_t sma = ne02 == 1 ? s03 : s02;
        const int64_t smb = ne12 == 1 ? s13 : s12;
        CUBLAS_CHECK(cublasGemmStridedBatchedEx(
            cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
            ne01, ne11, ne10,
            &alpha, src0_f16.ptr, CUDA_R_16F, s01, sma,
                    src1_f16.ptr, CUDA_R_16F, s11, smb,
            &beta,  dst_f16.ptr,  CUDA_R_16F, ldc, ne1 * ldc,
            ne12 * ne13,
            compute_type, algo));
    } else {
        return false;
    }

    if ((ne_dst % 4 == 0) && ((uintptr_t) dst_f16.ptr % 8 == 0) && ((uintptr_t) dst->data % 16 == 0)) {
        const int64_t n4 = ne_dst / 4;
        fp8_epilogue_f16_to_f32_scaled_vec4<<<(n4 + 255) / 256, 256, 0, stream>>>((const uint2 *) dst_f16.ptr, (float4 *) dst->data, d_scale, n4);
    } else {
        fp8_epilogue_f16_to_f32_scaled<<<(ne_dst + 255) / 256, 256, 0, stream>>>(dst_f16.ptr, (float *) dst->data, d_scale, ne_dst);
    }
    return true;
}

#else

bool ggml_cuda_mul_mat_fp8_nv(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor *         src0,
        const ggml_tensor *         src1,
        ggml_tensor *               dst,
        const ggml_tensor *         weight_scale) {
    GGML_UNUSED_VARS(ctx, src0, src1, dst, weight_scale);
    return false;
}

#endif
