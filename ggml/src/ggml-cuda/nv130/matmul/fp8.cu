#include "nv130/matmul/fp8.cuh"
#include "convert.cuh"
#include "mmid.cuh"
#include "nv130/emu/no_fp8.cuh"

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

// Pre-pack F32 Y [K, N, n_batch] -> even/odd half2 Yh [K/2, N, n_batch] for fp8_gemm_r1k8_sm60.
static __global__ void fp8_pack_y_eo_sm60(
        const float * __restrict__ Y,
        half2       * __restrict__ Yh,
        int K, int N, int n_batch, int nb11_f, int64_t stride_y) {
#if NV130
    const int64_t n16   = K >> 4;
    const int64_t total = (int64_t) n_batch * N * n16;
    const int64_t idx   = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const int64_t b  = idx / ((int64_t) N * n16);
    const int64_t r  = idx - b * ((int64_t) N * n16);
    const int     j  = (int) (r / n16);
    const int     s  = (int) (r - (int64_t) j * n16);
    const float4 * yp = reinterpret_cast<const float4 *>(Y + b * stride_y + (int64_t) j * nb11_f + (s << 4));
    const float4 f0 = yp[0];
    const float4 f1 = yp[1];
    const float4 f2 = yp[2];
    const float4 f3 = yp[3];
    half2 * out = Yh + (b * N + j) * (K >> 1) + (s << 3);
    out[0] = __float22half2_rn(make_float2(f0.x, f0.z));
    out[1] = __float22half2_rn(make_float2(f0.y, f0.w));
    out[2] = __float22half2_rn(make_float2(f1.x, f1.z));
    out[3] = __float22half2_rn(make_float2(f1.y, f1.w));
    out[4] = __float22half2_rn(make_float2(f2.x, f2.z));
    out[5] = __float22half2_rn(make_float2(f2.y, f2.w));
    out[6] = __float22half2_rn(make_float2(f3.x, f3.z));
    out[7] = __float22half2_rn(make_float2(f3.y, f3.w));
#else
    GGML_UNUSED_VARS(Y, Yh, K, N, n_batch, nb11_f, stride_y);
#endif
}

// High-BW NV130 FP8 GEMM for 2 <= N <= 6: R1 x K8 coalesced 256B row loads, pre-packed half2 Y,
// per-superblock FP32 flush (overflow-safe), zero SMEM, zero barriers.
template <int BN, bool SPLIT_K = false, bool PUSH_PEER = false>
__launch_bounds__(128, 4)
static __global__ void fp8_gemm_r1k8_sm60(
        const uint8_t * __restrict__ W_ptr, const half2 * __restrict__ Yh_ptr, float * __restrict__ D_ptr,
        const float * __restrict__ d_scale,
        int M, int N, int K, int nb01, int ldc,
        int64_t stride_w, int64_t stride_d,
        int split_k,
        half * __restrict__ peer_out = nullptr) {
#if NV130
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int lm   = lane >> 3;
    const int lk   = lane & 7;
    const int row  = (blockIdx.x * 4 + wid) * 4 + lm;
    const int sk    = SPLIT_K ? (blockIdx.z % split_k) : 0;
    const int batch = SPLIT_K ? (blockIdx.z / split_k) : blockIdx.z;

    if (row >= M) {
        return;
    }

    const uint8_t * W  = W_ptr + batch * stride_w + (int64_t) row * nb01;
    const half2   * Yh = Yh_ptr + (int64_t) batch * N * (K >> 1);
    float         * D  = D_ptr + batch * stride_d;

    const int K2   = K >> 1;
    const int n_sb = K >> 8;
    const int s0   = SPLIT_K ? ((n_sb * sk) / split_k) : 0;
    const int s1   = SPLIT_K ? ((n_sb * (sk + 1)) / split_k) : n_sb;

    float facc[BN] = {0.0f};
    for (int sb = s0; sb < s1; ++sb) {
        const int k2_sb = sb << 7;
        const uint4 * qp = reinterpret_cast<const uint4 *>(W + (sb << 8)) + (lk << 1);
        const uint4 q0 = __ldcs(qp + 0);
        const uint4 q1 = __ldcs(qp + 1);
        half2 w[16];
        no_fp8_e4m3x4_to_half2x2_eo_raw_finite(q0.x, w[0],  w[1]);
        no_fp8_e4m3x4_to_half2x2_eo_raw_finite(q0.y, w[2],  w[3]);
        no_fp8_e4m3x4_to_half2x2_eo_raw_finite(q0.z, w[4],  w[5]);
        no_fp8_e4m3x4_to_half2x2_eo_raw_finite(q0.w, w[6],  w[7]);
        no_fp8_e4m3x4_to_half2x2_eo_raw_finite(q1.x, w[8],  w[9]);
        no_fp8_e4m3x4_to_half2x2_eo_raw_finite(q1.y, w[10], w[11]);
        no_fp8_e4m3x4_to_half2x2_eo_raw_finite(q1.z, w[12], w[13]);
        no_fp8_e4m3x4_to_half2x2_eo_raw_finite(q1.w, w[14], w[15]);

        #pragma unroll
        for (int j = 0; j < BN; ++j) {
            const uint4 x_sh = (j < N)
                ? __ldg(reinterpret_cast<const uint4 *>(Yh + (int64_t) j * K2 + k2_sb) + lane)
                : make_uint4(0u, 0u, 0u, 0u);
            half2 ha = make_half2(0.0f, 0.0f);
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                const int gk  = (lk << 4) + k;
                const int sl  = gk >> 2;
                const int cmp = gk & 3;
                const uint32_t xr = (cmp == 0) ? x_sh.x : ((cmp == 1) ? x_sh.y : ((cmp == 2) ? x_sh.z : x_sh.w));
                const uint32_t sh = __shfl_sync(0xffffffffu, xr, sl);
                ha = __hfma2(w[k], *reinterpret_cast<const half2 *>(&sh), ha);
            }
            facc[j] += __low2float(ha) + __high2float(ha);
        }
    }

    const float scale_full = (d_scale ? __ldg(d_scale) : 1.0f) * 256.0f;
    float out_v[PUSH_PEER ? BN : 1];
    #pragma unroll
    for (int j = 0; j < BN; ++j) {
        float v = facc[j];
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        if (lk == 0 && j < N) {
            const float val = v * scale_full;
            if constexpr (SPLIT_K) {
                if (s0 < s1) {
                    atomicAdd(&D[(int64_t) j * ldc + row], val);
                }
            } else {
                D[(int64_t) j * ldc + row] = val;
                if constexpr (PUSH_PEER) {
                    out_v[j] = val;
                }
            }
        }
    }
    if constexpr (!SPLIT_K && PUSH_PEER) {
        // Host guard enforces M % 16 == 0, n_batch == 1, ldc == M when PUSH_PEER is true.
        __shared__ float s_peer[BN][16];
        if (lk == 0) {
            #pragma unroll
            for (int j = 0; j < BN; ++j) {
                if (j < N) {
                    s_peer[j][wid * 4 + lm] = out_v[j];
                }
            }
        }
        __syncthreads();
        const int total_q = N * 4;
        if (threadIdx.x < total_q) {
            const int j = threadIdx.x >> 2;
            const int q = threadIdx.x & 3;
            const float * sp = s_peer[j] + (q << 2);
            reinterpret_cast<uint2 *>(peer_out + (int64_t) j * ldc + (int64_t) blockIdx.x * 16)[q] =
                nv130_ar_pack_f16_u2(sp[0], sp[1], sp[2], sp[3]);
        }
    }
#else
    GGML_UNUSED_VARS(W_ptr, Yh_ptr, D_ptr, d_scale, M, N, K, nb01, ldc, stride_w, stride_d, split_k, peer_out);
#endif
}

// High-BW NV130 FP8 GEMM for 5 <= N <= 8: R1 x K8 coalesced 256B row loads + SMEM sYh[BN][128]
// (avoids L1/TEX thrash and replaces 16 __shfl_sync/col with 4 conflict-free LDS.128 broadcasts).
template <int BN, bool SPLIT_K = false>
__launch_bounds__(128, 4)
static __global__ void fp8_gemm_r1k8_sy_sm60(
        const uint8_t * __restrict__ W_ptr, const half2 * __restrict__ Yh_ptr, float * __restrict__ D_ptr,
        const float * __restrict__ d_scale,
        int M, int N, int K, int nb01, int ldc,
        int64_t stride_w, int64_t stride_d,
        int split_k) {
#if NV130
    const int wid   = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int lm    = lane >> 3;
    const int lk    = lane & 7;
    const int row   = (blockIdx.x * 4 + wid) * 4 + lm;
    const int sk    = SPLIT_K ? (blockIdx.z % split_k) : 0;
    const int batch = SPLIT_K ? (blockIdx.z / split_k) : blockIdx.z;

    const uint8_t * W  = W_ptr + batch * stride_w + (int64_t) min(row, M - 1) * nb01;
    const half2   * Yh = Yh_ptr + (int64_t) batch * N * (K >> 1);
    float         * D  = D_ptr + batch * stride_d;

    const int K2   = K >> 1;
    const int n_sb = K >> 8;
    const int s0   = SPLIT_K ? ((n_sb * sk) / split_k) : 0;
    const int s1   = SPLIT_K ? ((n_sb * (sk + 1)) / split_k) : n_sb;

    __shared__ uint4 sYh[BN][4][8]; // transposed by (c, lk) -> 0 bank conflicts on LDS.128

    float facc[BN] = {0.0f};
    for (int sb = s0; sb < s1; ++sb) {
        const int k2_sb = sb << 7;
        for (int idx = threadIdx.x; idx < BN * 32; idx += 128) {
            const int j = idx >> 5;
            const int p = idx & 31;
            sYh[j][p & 3][p >> 2] = (j < N)
                ? __ldg(reinterpret_cast<const uint4 *>(Yh + (int64_t) j * K2 + k2_sb) + p)
                : make_uint4(0u, 0u, 0u, 0u);
        }
        uint4 q0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 q1 = make_uint4(0u, 0u, 0u, 0u);
        if (row < M) {
            const uint4 * qp = reinterpret_cast<const uint4 *>(W + (sb << 8)) + (lk << 1);
            q0 = __ldcs(qp + 0);
            q1 = __ldcs(qp + 1);
        }
        __syncthreads();

        if (row < M) {
            half2 w0[8];
            no_fp8_e4m3x4_to_half2x2_eo_raw_finite(q0.x, w0[0], w0[1]);
            no_fp8_e4m3x4_to_half2x2_eo_raw_finite(q0.y, w0[2], w0[3]);
            no_fp8_e4m3x4_to_half2x2_eo_raw_finite(q0.z, w0[4], w0[5]);
            no_fp8_e4m3x4_to_half2x2_eo_raw_finite(q0.w, w0[6], w0[7]);
            half2 w1[8];
            no_fp8_e4m3x4_to_half2x2_eo_raw_finite(q1.x, w1[0], w1[1]);
            no_fp8_e4m3x4_to_half2x2_eo_raw_finite(q1.y, w1[2], w1[3]);
            no_fp8_e4m3x4_to_half2x2_eo_raw_finite(q1.z, w1[4], w1[5]);
            no_fp8_e4m3x4_to_half2x2_eo_raw_finite(q1.w, w1[6], w1[7]);

            #pragma unroll
            for (int j = 0; j < BN; ++j) {
                const uint4 y0 = sYh[j][0][lk];
                const uint4 y1 = sYh[j][1][lk];
                const uint4 y2 = sYh[j][2][lk];
                const uint4 y3 = sYh[j][3][lk];
                half2 ha = __hmul2(w0[0], *reinterpret_cast<const half2 *>(&y0.x));
                ha = __hfma2(w0[1], *reinterpret_cast<const half2 *>(&y0.y), ha);
                ha = __hfma2(w0[2], *reinterpret_cast<const half2 *>(&y0.z), ha);
                ha = __hfma2(w0[3], *reinterpret_cast<const half2 *>(&y0.w), ha);
                ha = __hfma2(w0[4], *reinterpret_cast<const half2 *>(&y1.x), ha);
                ha = __hfma2(w0[5], *reinterpret_cast<const half2 *>(&y1.y), ha);
                ha = __hfma2(w0[6], *reinterpret_cast<const half2 *>(&y1.z), ha);
                ha = __hfma2(w0[7], *reinterpret_cast<const half2 *>(&y1.w), ha);
                ha = __hfma2(w1[0], *reinterpret_cast<const half2 *>(&y2.x), ha);
                ha = __hfma2(w1[1], *reinterpret_cast<const half2 *>(&y2.y), ha);
                ha = __hfma2(w1[2], *reinterpret_cast<const half2 *>(&y2.z), ha);
                ha = __hfma2(w1[3], *reinterpret_cast<const half2 *>(&y2.w), ha);
                ha = __hfma2(w1[4], *reinterpret_cast<const half2 *>(&y3.x), ha);
                ha = __hfma2(w1[5], *reinterpret_cast<const half2 *>(&y3.y), ha);
                ha = __hfma2(w1[6], *reinterpret_cast<const half2 *>(&y3.z), ha);
                ha = __hfma2(w1[7], *reinterpret_cast<const half2 *>(&y3.w), ha);
                facc[j] += __low2float(ha) + __high2float(ha);
            }
        }
        __syncthreads();
    }

    if (row >= M) {
        return;
    }
    const float scale_full = (d_scale ? __ldg(d_scale) : 1.0f) * 256.0f;
    #pragma unroll
    for (int j = 0; j < BN; ++j) {
        float v = facc[j];
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        if (lk == 0 && j < N) {
            const float val = v * scale_full;
            if constexpr (SPLIT_K) {
                if (s0 < s1) {
                    atomicAdd(&D[(int64_t) j * ldc + row], val);
                }
            } else {
                D[(int64_t) j * ldc + row] = val;
            }
        }
    }
#else
    GGML_UNUSED_VARS(W_ptr, Yh_ptr, D_ptr, d_scale, M, N, K, nb01, ldc, stride_w, stride_d, split_k);
#endif
}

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

// ============================================================================
// NV130 (sm_60) Reg-Y + .H0_H0/.H1_H1 + Stream-K FP8 E4M3 GEMM
// Shared by per-tensor (K_CHUNK=128/256/512) and block128 (K_CHUNK=128).
// Stores pure E4M3 * 2^-8 in sW (exact, overflow-free, 0 scale mul in dequant)
// and applies (w_scale * Yd * 256.0f) in FP32 at each K_CHUNK flush.
// ============================================================================

static inline bool nv_opt_fp8_regy() {
    static const bool v = nv_opt_fp8() && nv_env_enabled("NV_OPT_FP8_REGY");
    return v;
}
static inline int nv_opt_fp8_regy_min_n() {
    static const int v = []() {
        const char * e = std::getenv("NV_OPT_FP8_REGY_MIN_N");
        return (e && e[0]) ? std::max<int>(2, std::atoi(e)) : 33;
    }();
    return v;
}
static inline int nv_opt_fp8_regy_max_n() {
    static const int v = []() {
        const char * e = std::getenv("NV_OPT_FP8_REGY_MAX_N");
        return (e && e[0]) ? std::max<int>(0, std::atoi(e)) : 1024;
    }();
    return v;
}
static inline int nv_opt_fp8_regy_sk_min_tiles() {
    static const int v = []() {
        const char * e = std::getenv("NV_OPT_FP8_REGY_SK_MIN_TILES");
        return (e && e[0]) ? std::max<int>(0, std::atoi(e)) : 224;
    }();
    return v;
}
static inline bool nv_opt_fp8_regy_ypackc() {
    static const bool v = nv_env_enabled("NV_OPT_YPACKC") && nv_env_enabled("NV_OPT_FP8_REGY_YPACKC");
    return v;
}
static inline int nv_opt_fp8_regy_kc_mode() {
    static const int v = []() {
        const char * e = std::getenv("NV_OPT_FP8_REGY_KC");
        return (e && e[0]) ? std::atoi(e) : 0; // 0=auto(512/256/128), 128/256/512 forced
    }();
    return v;
}
static inline int nv_opt_fp8_regy_force_sk() {
    static const int v = []() {
        const char * e = std::getenv("NV_OPT_FP8_REGY_FORCE_SK");
        return (e && e[0]) ? std::atoi(e) : -1; // -1=auto, 0=2D, 1=SK
    }();
    return v;
}

#if NV130
static __device__ __forceinline__ void fp8_hfma2_h0h1(
        uint32_t & c0, uint32_t & c1, uint32_t w_m2, uint32_t y_n2) {
    asm("{\n\t"
        ".reg .b16 h0, h1;\n\t"
        ".reg .b32 y00, y11;\n\t"
        "mov.b32 {h0, h1}, %3;\n\t"
        "mov.b32 y00, {h0, h0};\n\t"
        "mov.b32 y11, {h1, h1};\n\t"
        "fma.rn.f16x2 %0, %2, y00, %0;\n\t"
        "fma.rn.f16x2 %1, %2, y11, %1;\n\t"
        "}"
        : "+r"(c0), "+r"(c1)
        : "r"(w_m2), "r"(y_n2));
}

static __device__ __forceinline__ float fp8_apply_glu(float g, float u, ggml_glu_op glu_op) {
    if (glu_op == GGML_GLU_OP_SWIGLU) {
        return (g / (1.0f + expf(-g))) * u;
    }
    if (glu_op == GGML_GLU_OP_GEGLU) {
        const float k = 0.7978845608f * (g + 0.044715f * g * g * g);
        return 0.5f * g * (1.0f + tanhf(k)) * u;
    }
    if (glu_op == GGML_GLU_OP_REGLU) {
        return (g > 0.0f ? g : 0.0f) * u;
    }
    return (g / (1.0f + expf(-g))) * u;
}
#endif

// Natural-order K pack matching q4k_pack_y_regy_sm60 (sc = max(amax*0.25, 1e-30->1.0))
// so Y_PACK_FMT_REGY_KC256/512 cache entries are byte-exact compatible with nv130-q-hfma2.
// For K_CHUNK == 128: 1 warp per (n, kc) chunk (4 chunks per 128-thread block, zero SMEM).
template <int K_CHUNK>
static __global__ void fp8_pack_y_regy_sm60(
        const float * __restrict__ Y,
        half        * __restrict__ Yh,
        float       * __restrict__ Yd,
        int N, int K, int64_t lds) {
#if NV130
    const int n_chunks = K / K_CHUNK;
    if constexpr (K_CHUNK == 128) {
        const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
        const int lane    = threadIdx.x & 31;
        const int total   = N * n_chunks;
        if (warp_id >= total) return;
        const int n  = warp_id / n_chunks;
        const int kc = warp_id - n * n_chunks;
        const float * src = Y  + (int64_t) n * lds + (kc << 7);
        half        * dst = Yh + (int64_t) n * K   + (kc << 7);
        const float4 f = __ldg(reinterpret_cast<const float4 *>(src) + lane);
        float amax = fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w)));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        }
        const float sc = (amax > 1e-30f) ? (amax * 0.25f) : 1.0f;
        const float inv = 1.0f / sc;
        if (lane == 0) {
            Yd[warp_id] = sc;
        }
        half2 h[2] = {
            __float22half2_rn(make_float2(f.x * inv, f.y * inv)),
            __float22half2_rn(make_float2(f.z * inv, f.w * inv))
        };
        reinterpret_cast<uint2 *>(dst)[lane] = *reinterpret_cast<const uint2 *>(h);
    } else {
        const int cid = blockIdx.x;
        const int n   = cid / n_chunks;
        const int kc  = cid - n * n_chunks;
        if (n >= N) return;
        const int tid = threadIdx.x;
        const float * src = Y  + (int64_t) n * lds + kc * K_CHUNK;
        half        * dst = Yh + (int64_t) n * K   + kc * K_CHUNK;

        float4 v4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float2 v2 = make_float2(0.0f, 0.0f);
        float amax = 0.0f;
        if constexpr (K_CHUNK == 512) {
            v4 = __ldg(reinterpret_cast<const float4 *>(src) + tid);
            amax = fmaxf(fmaxf(fabsf(v4.x), fabsf(v4.y)), fmaxf(fabsf(v4.z), fabsf(v4.w)));
        } else {
            v2 = __ldg(reinterpret_cast<const float2 *>(src) + tid);
            amax = fmaxf(fabsf(v2.x), fabsf(v2.y));
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        }
        __shared__ float sm[4];
        if ((tid & 31) == 0) sm[tid >> 5] = amax;
        __syncthreads();
        if (tid < 4) {
            float v = sm[tid];
            v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
            v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
            if (tid == 0) sm[0] = (v > 1e-30f) ? (v * 0.25f) : 1.0f;
        }
        __syncthreads();
        const float sc  = sm[0];
        const float inv = 1.0f / sc;
        if (tid == 0) Yd[cid] = sc;
        if constexpr (K_CHUNK == 512) {
            half2 h[2] = {
                __float22half2_rn(make_float2(v4.x * inv, v4.y * inv)),
                __float22half2_rn(make_float2(v4.z * inv, v4.w * inv))
            };
            reinterpret_cast<uint2 *>(dst)[tid] = *reinterpret_cast<const uint2 *>(h);
        } else {
            const half2 h = __float22half2_rn(make_float2(v2.x * inv, v2.y * inv));
            reinterpret_cast<half2 *>(dst)[tid] = h;
        }
    }
#else
    GGML_UNUSED_VARS(Y, Yh, Yd, N, K, lds);
#endif
}

static __global__ void fp8_f32_glu_inplace_sm60(
        const float * __restrict__ gate,
        float       * __restrict__ dst,
        int M, int N, int64_t ldc, ggml_glu_op glu_op) {
#if NV130
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t) M * N;
    if (idx >= total) return;
    const int64_t col = idx / M;
    const int64_t row = idx - col * M;
    dst[col * ldc + row] = fp8_apply_glu(gate[col * M + row], dst[col * ldc + row], glu_op);
#else
    GGML_UNUSED_VARS(gate, dst, M, N, ldc, glu_op);
#endif
}

template <bool BLOCK128, bool FUSE_GATE, int BM, int BN, int THR, int BK, int DB, int K_CHUNK, bool STREAM_K, int MIN_CTAS>
__launch_bounds__(THR, MIN_CTAS)
static __global__ void fp8_gemm_regy_sm60(
        const uint8_t * __restrict__ W,
        const char    * __restrict__ S_base,
        const float   * __restrict__ d_scale,
        const half    * __restrict__ Yh,
        const float   * __restrict__ Yd,
        float         * __restrict__ D,
        const float   * __restrict__ gate_tmp,
        int M, int N, int K,
        int64_t nb01, int64_t s_nb0, int64_t s_nb1, int64_t ldc,
        int n_ctas, ggml_glu_op glu_op) {
#if NV130
    constexpr int NB = DB ? 2 : 1, TPC = K_CHUNK / BK;
    constexpr int NW = THR >> 5, WARP_N = BN / NW, TN = WARP_N / 4, TN2 = TN / 2;
    constexpr int PAIRS = WARP_N / 2, K_GRPS = 32 / PAIRS, K_PER_LANE = BK / K_GRPS;
    constexpr int SW_STRIDE = BM + 8, W_ITERS = (THR == 128) ? 1 : (BK / 8);

    __shared__ alignas(16) half sW[NB][BK][SW_STRIDE];
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, lm = lane & 7, ln = lane >> 3;
    const int tm_base = lm * 8, tn_base = wid * WARP_N + ln * TN;
    const int w_r = (THR == 128) ? (tid >> 1) : tid, w_h = (THR == 128) ? (tid & 1) : 0;
    const int y_pair = lane & (PAIRS - 1), y_kgrp = lane / PAIRS;
    const int y_col0 = wid * WARP_N + y_pair * 2, y_k0 = y_kgrp * K_PER_LANE;

    const int tiles_m = (M + BM - 1) / BM, tiles_n = (N + BN - 1) / BN;
    const int n_chunks = K / K_CHUNK;
    const int n_kt = K / BK;
    const int work_per_tile = STREAM_K ? n_kt : n_chunks;
    const int total_work = tiles_m * tiles_n * work_per_tile;
    const float pt_scale = BLOCK128 ? 256.0f : ((d_scale ? __ldg(d_scale) : 1.0f) * 256.0f);

    int w_start, w_end;
    if constexpr (STREAM_K) {
        w_start = (int) (((int64_t) total_work * (int) blockIdx.x) / n_ctas);
        w_end   = (int) (((int64_t) total_work * ((int) blockIdx.x + 1)) / n_ctas);
    } else {
        constexpr int GROUP_M = 8;
        const int linear = (int) blockIdx.y * (int) gridDim.x + (int) blockIdx.x;
        const int num_in_grp = GROUP_M * (int) gridDim.y;
        const int grp_id = linear / num_in_grp, first_m = grp_id * GROUP_M;
        const int grp_sz = min((int) gridDim.x - first_m, GROUP_M), rem = linear % num_in_grp;
        const int tile_id = (rem / grp_sz) * tiles_m + (first_m + (rem % grp_sz));
        w_start = tile_id * n_chunks;
        w_end   = w_start + n_chunks;
    }

    int cur_w = w_start;
    while (cur_w < w_end) {
        const int tile_id  = cur_w / work_per_tile;
        const int kc_start = cur_w - tile_id * work_per_tile;
        const int kc_end   = min(w_end, (tile_id + 1) * work_per_tile) - tile_id * work_per_tile;
        const bool is_full = (!STREAM_K) || (kc_start == 0 && kc_end == n_kt);
        const int blk_m = (tile_id % tiles_m) * BM, blk_n = (tile_id / tiles_m) * BN;

        const uint8_t * W_ptr = (blk_m + w_r < M) ? (W + (int64_t) (blk_m + w_r) * nb01) : nullptr;
        const char    * S_row = BLOCK128 ? (S_base + (int64_t) (blk_m >> 7) * s_nb1) : nullptr;
        const half    * Yp0   = (blk_n + y_col0 + 0 < N) ? (Yh + (int64_t) (blk_n + y_col0 + 0) * K + y_k0) : nullptr;
        const half    * Yp1   = (blk_n + y_col0 + 1 < N) ? (Yh + (int64_t) (blk_n + y_col0 + 1) * K + y_k0) : nullptr;

        uint32_t h_acc[4][TN];
        float    f_acc[8][TN];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            #pragma unroll
            for (int j = 0; j < TN; ++j) h_acc[i][j] = 0u;
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            #pragma unroll
            for (int j = 0; j < TN; ++j) f_acc[i][j] = 0.0f;
        }

        uint2 w_q[W_ITERS];
        uint32_t y_reg[K_PER_LANE];

        auto load_w = [&](int kt) {
            #pragma unroll
            for (int w = 0; w < W_ITERS; ++w) {
                const int k0 = kt * BK + ((THR == 128) ? (w_h * 8) : (w * 8));
                w_q[w] = W_ptr ? __ldg(reinterpret_cast<const uint2 *>(W_ptr + k0)) : make_uint2(0u, 0u);
            }
        };
        auto store_w = [&](int st) {
            #pragma unroll
            for (int w = 0; w < W_ITERS; ++w) {
                const int k_off = (THR == 128) ? (w_h * 8) : (w * 8);
                const uint32_t q[2] = {w_q[w].x, w_q[w].y};
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    half2 h0, h1;
                    no_fp8_e4m3x4_to_half2x2_eo_raw(q[i], h0, h1);
                    const half * p0 = reinterpret_cast<const half *>(&h0);
                    const half * p1 = reinterpret_cast<const half *>(&h1);
                    sW[st][k_off + i * 4 + 0][w_r] = p0[0];
                    sW[st][k_off + i * 4 + 1][w_r] = p1[0];
                    sW[st][k_off + i * 4 + 2][w_r] = p0[1];
                    sW[st][k_off + i * 4 + 3][w_r] = p1[1];
                }
            }
        };
        auto load_y = [&](int kt) {
            const int koff = kt * BK;
            if constexpr (K_PER_LANE == 8) {
                const uint4 r0 = Yp0 ? __ldg(reinterpret_cast<const uint4 *>(Yp0 + koff)) : make_uint4(0u, 0u, 0u, 0u);
                const uint4 r1 = Yp1 ? __ldg(reinterpret_cast<const uint4 *>(Yp1 + koff)) : make_uint4(0u, 0u, 0u, 0u);
                const uint32_t a[4] = {r0.x, r0.y, r0.z, r0.w};
                const uint32_t b[4] = {r1.x, r1.y, r1.z, r1.w};
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    y_reg[t * 2 + 0] = __byte_perm(a[t], b[t], 0x5410u);
                    y_reg[t * 2 + 1] = __byte_perm(a[t], b[t], 0x7632u);
                }
            } else if constexpr (K_PER_LANE == 4) {
                const uint2 r0 = Yp0 ? __ldg(reinterpret_cast<const uint2 *>(Yp0 + koff)) : make_uint2(0u, 0u);
                const uint2 r1 = Yp1 ? __ldg(reinterpret_cast<const uint2 *>(Yp1 + koff)) : make_uint2(0u, 0u);
                y_reg[0] = __byte_perm(r0.x, r1.x, 0x5410u);
                y_reg[1] = __byte_perm(r0.x, r1.x, 0x7632u);
                y_reg[2] = __byte_perm(r0.y, r1.y, 0x5410u);
                y_reg[3] = __byte_perm(r0.y, r1.y, 0x7632u);
            } else {
                const uint32_t r0 = Yp0 ? __ldg(reinterpret_cast<const uint32_t *>(Yp0 + koff)) : 0u;
                const uint32_t r1 = Yp1 ? __ldg(reinterpret_cast<const uint32_t *>(Yp1 + koff)) : 0u;
                y_reg[0] = __byte_perm(r0, r1, 0x5410u);
                y_reg[1] = __byte_perm(r0, r1, 0x7632u);
            }
        };
        auto comp = [&](int st) {
            uint4 wr[2];
            wr[0] = *reinterpret_cast<const uint4 *>(&sW[st][0][tm_base]);
            #pragma unroll
            for (int k = 0; k < BK; ++k) {
                const int sc = k & 1, sn = sc ^ 1;
                if (k + 1 < BK) wr[sn] = *reinterpret_cast<const uint4 *>(&sW[st][k + 1][tm_base]);
                const uint32_t wv[4] = {wr[sc].x, wr[sc].y, wr[sc].z, wr[sc].w};
                const uint32_t y_src = y_reg[k & (K_PER_LANE - 1)];
                const int kg = k / K_PER_LANE;
                #pragma unroll
                for (int p = 0; p < TN2; ++p) {
                    const uint32_t yp = __shfl_sync(0xffffffffu, y_src, kg * PAIRS + ln * TN2 + p);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        fp8_hfma2_h0h1(h_acc[i][p * 2 + 0], h_acc[i][p * 2 + 1], wv[i], yp);
                    }
                }
            }
        };
        auto flush_chunk = [&](int kc) {
            const float w_sc = BLOCK128 ? (__ldg((const float *) (S_row + (int64_t) kc * s_nb0)) * 256.0f) : pt_scale;
            #pragma unroll
            for (int j = 0; j < TN; ++j) {
                const int col = blk_n + tn_base + j;
                const float sc = (col < N) ? (__ldg(&Yd[(int64_t) col * n_chunks + kc]) * w_sc) : 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 f2 = __half22float2(*reinterpret_cast<const half2 *>(&h_acc[i][j]));
                    f_acc[i * 2 + 0][j] += f2.x * sc;
                    f_acc[i * 2 + 1][j] += f2.y * sc;
                    h_acc[i][j] = 0u;
                }
            }
        };

        if constexpr (STREAM_K) {
            const int kt_start = kc_start, kt_end = kc_end;
            load_w(kt_start);
            store_w(0);
            load_y(kt_start);
            __syncthreads();
            for (int kt = kt_start; kt < kt_end; ++kt) {
                const int st  = (DB == 1) ? ((kt - kt_start) & 1) : 0;
                const int nst = (DB == 1) ? (st ^ 1) : 0;
                if (kt + 1 < kt_end) load_w(kt + 1);
                comp(st);
                if ((kt & (TPC - 1)) == (TPC - 1) || kt + 1 == kt_end) {
                    flush_chunk(kt / TPC);
                }
                if (kt + 1 < kt_end) {
                    if constexpr (DB == 0) __syncthreads();
                    store_w(nst);
                    load_y(kt + 1);
                    __syncthreads();
                }
            }
        } else {
            for (int kc = kc_start; kc < kc_end; ++kc) {
                const int kt0 = kc * TPC;
                if constexpr (DB == 1) {
                    load_w(kt0);
                    store_w(0);
                    load_y(kt0);
                    __syncthreads();
                    for (int ti = 0; ti < TPC; ++ti) {
                        const int st = ti & 1, nst = st ^ 1;
                        if (ti + 1 < TPC) load_w(kt0 + ti + 1);
                        comp(st);
                        if (ti + 1 < TPC) {
                            store_w(nst);
                            load_y(kt0 + ti + 1);
                            __syncthreads();
                        }
                    }
                } else {
                    for (int ti = 0; ti < TPC; ++ti) {
                        load_w(kt0 + ti);
                        store_w(0);
                        load_y(kt0 + ti);
                        __syncthreads();
                        comp(0);
                        if (ti + 1 < TPC) __syncthreads();
                    }
                }
                flush_chunk(kc);
                if (kc + 1 < kc_end) __syncthreads();
            }
        }

        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int col = blk_n + tn_base + j;
            if (col < N) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int row = blk_m + tm_base + i;
                    if (row < M) {
                        float val = f_acc[i][j];
                        if constexpr (FUSE_GATE) {
                            val = fp8_apply_glu(gate_tmp[(int64_t) col * M + row], val, glu_op);
                        }
                        if (is_full) D[(int64_t) col * ldc + row] = val;
                        else atomicAdd(&D[(int64_t) col * ldc + row], val);
                    }
                }
            }
        }
        cur_w = (tile_id + 1) * work_per_tile;
        if (cur_w < w_end) __syncthreads();
    }
#else
    GGML_UNUSED_VARS(W, S_base, d_scale, Yh, Yd, D, gate_tmp, M, N, K, nb01, s_nb0, s_nb1, ldc, n_ctas, glu_op);
#endif
}

static void fp8_regy_get_or_pack_y(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src1, int N, int K, int64_t lds, int kc_size,
        cudaStream_t stream,
        ggml_cuda_pool_alloc<half>  & yh_buf,
        ggml_cuda_pool_alloc<float> & yd_buf,
        const half  * & yh_ptr,
        const float * & yd_ptr) {
    const int n_chunks = K / kc_size;
    const bool cacheable = (kc_size == 256 || kc_size == 512) && nv_opt_fp8_regy_ypackc();
    const ggml_backend_cuda_context::y_pack_fmt yp_fmt = (kc_size == 512)
        ? ggml_backend_cuda_context::Y_PACK_FMT_REGY_KC512
        : ggml_backend_cuda_context::Y_PACK_FMT_REGY_KC256;
    const size_t yh_bytes = (size_t) N * K * sizeof(half);
    const size_t yd_bytes = (size_t) N * n_chunks * sizeof(float);
    yh_ptr = nullptr;
    yd_ptr = nullptr;
    bool need_pack = true;
    if (cacheable) {
        const void   * c_yh  = nullptr;
        const float2 * c_yds = nullptr;
        if (ctx.y_pack_cache_find(src1->data, yp_fmt, K, N, N, src1->nb[1], 0, c_yh, c_yds)) {
            yh_ptr    = reinterpret_cast<const half *>(c_yh);
            yd_ptr    = reinterpret_cast<const float *>(c_yds);
            need_pack = false;
        } else {
            int slot = -1;
            void   * r_yh  = nullptr;
            float2 * r_yds = nullptr;
            if (ctx.y_pack_cache_reserve(src1, src1->data, yp_fmt, K, N, N, src1->nb[1], 0, yh_bytes, yd_bytes, slot, r_yh, r_yds)) {
                yh_ptr = reinterpret_cast<const half *>(r_yh);
                yd_ptr = reinterpret_cast<const float *>(r_yds);
            }
        }
    }
    if (!need_pack) return;
    half  * p_yh = nullptr;
    float * p_yd = nullptr;
    if (yh_ptr != nullptr) {
        p_yh = const_cast<half *>(yh_ptr);
        p_yd = const_cast<float *>(yd_ptr);
    } else {
        yh_buf.alloc((size_t) N * K);
        yd_buf.alloc((size_t) N * n_chunks);
        p_yh   = yh_buf.ptr;
        p_yd   = yd_buf.ptr;
        yh_ptr = p_yh;
        yd_ptr = p_yd;
    }
    if (kc_size == 128) {
        fp8_pack_y_regy_sm60<128><<<(unsigned int) ((N * n_chunks + 3) / 4), 128, 0, stream>>>(
            (const float *) src1->data, p_yh, p_yd, N, K, lds);
    } else if (kc_size == 256) {
        fp8_pack_y_regy_sm60<256><<<(unsigned int) (N * n_chunks), 128, 0, stream>>>(
            (const float *) src1->data, p_yh, p_yd, N, K, lds);
    } else {
        fp8_pack_y_regy_sm60<512><<<(unsigned int) (N * n_chunks), 128, 0, stream>>>(
            (const float *) src1->data, p_yh, p_yd, N, K, lds);
    }
}

template <bool BLOCK128>
static bool fp8_try_dense_regy_sm60(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const ggml_tensor * weight_scale,
        const ggml_tensor * gate, const ggml_tensor * gate_scale,
        ggml_glu_op glu_op) {
    const int M = (int) src0->ne[1], N = (int) src1->ne[1], K = (int) src0->ne[0];
    if ((K % 128) != 0) return false;
    int kc_size = 128;
    if constexpr (!BLOCK128) {
        const int force_kc = nv_opt_fp8_regy_kc_mode();
        if (force_kc == 512 && (K % 512) == 0)      kc_size = 512;
        else if (force_kc == 256 && (K % 256) == 0) kc_size = 256;
        else if (force_kc == 128)                   kc_size = 128;
        else if ((K % 512) == 0)                    kc_size = 512;
        else if ((K % 256) == 0)                    kc_size = 256;
        else                                        kc_size = 128;
    }

    cudaStream_t stream = ctx.stream();
    const int64_t lds = src1->nb[1] / sizeof(float);
    const int64_t ldc = dst->nb[1]  / sizeof(float);
    const int tiles_m = (M + 63) / 64;
    const int tiles_64x128 = tiles_m * ((N + 127) / 128);
    const int force_sk = nv_opt_fp8_regy_force_sk();
    const bool use_sk_small = (N <= 64) && ((force_sk == 1) || (force_sk < 0 && tiles_m < 168));
    const bool use_sk_128   = (N > 64)  && ((force_sk == 1) || (force_sk < 0 && ((N <= 256) || (tiles_64x128 < nv_opt_fp8_regy_sk_min_tiles()))));

    ggml_cuda_pool_alloc<half>  yh_buf(ctx.pool());
    ggml_cuda_pool_alloc<float> yd_buf(ctx.pool());
    const half  * yh_ptr = nullptr;
    const float * yd_ptr = nullptr;
    fp8_regy_get_or_pack_y(ctx, src1, N, K, lds, kc_size, stream, yh_buf, yd_buf, yh_ptr, yd_ptr);

    auto launch_one = [&](const ggml_tensor * wt, const ggml_tensor * sc_t,
                          float * dp, int64_t out_ldc, const float * gtmp, bool fuse_g) {
        const uint8_t * wp = (const uint8_t *) wt->data;
        const char    * sp = BLOCK128 ? (const char *) sc_t->data : nullptr;
        const float   * pt = BLOCK128 ? nullptr : (sc_t ? (const float *) sc_t->data : nullptr);
        const int64_t sb0  = BLOCK128 ? sc_t->nb[0] : 0;
        const int64_t sb1  = BLOCK128 ? sc_t->nb[1] : 0;
        auto run_kc = [&](auto kc_tag) {
            constexpr int KC = decltype(kc_tag)::value;
            if (N <= 16) {
                if (use_sk_small) {
                    CUDA_CHECK(cudaMemsetAsync(dp, 0, (size_t) N * out_ldc * sizeof(float), stream));
                    fp8_gemm_regy_sm60<BLOCK128, false, 64, 16, 64, 16, 1, KC, true, 6><<<336, 64, 0, stream>>>(
                        wp, sp, pt, yh_ptr, yd_ptr, dp, nullptr, M, N, K, wt->nb[1], sb0, sb1, out_ldc, 336, glu_op);
                } else {
                    const dim3 g((unsigned int) tiles_m, 1);
                    if constexpr (BLOCK128) {
                        if (fuse_g) {
                            fp8_gemm_regy_sm60<true, true,  64, 16, 64, 16, 1, KC, false, 6><<<g, 64, 0, stream>>>(wp, sp, pt, yh_ptr, yd_ptr, dp, gtmp, M, N, K, wt->nb[1], sb0, sb1, out_ldc, 336, glu_op);
                        } else {
                            fp8_gemm_regy_sm60<true, false, 64, 16, 64, 16, 1, KC, false, 6><<<g, 64, 0, stream>>>(wp, sp, pt, yh_ptr, yd_ptr, dp, nullptr, M, N, K, wt->nb[1], sb0, sb1, out_ldc, 336, glu_op);
                        }
                    } else {
                        fp8_gemm_regy_sm60<false, false, 64, 16, 64, 16, 1, KC, false, 6><<<g, 64, 0, stream>>>(wp, sp, pt, yh_ptr, yd_ptr, dp, nullptr, M, N, K, wt->nb[1], sb0, sb1, out_ldc, 336, glu_op);
                    }
                }
            } else if (N <= 32) {
                if (use_sk_small) {
                    CUDA_CHECK(cudaMemsetAsync(dp, 0, (size_t) N * out_ldc * sizeof(float), stream));
                    fp8_gemm_regy_sm60<BLOCK128, false, 64, 32, 64, 16, 1, KC, true, 6><<<336, 64, 0, stream>>>(
                        wp, sp, pt, yh_ptr, yd_ptr, dp, nullptr, M, N, K, wt->nb[1], sb0, sb1, out_ldc, 336, glu_op);
                } else {
                    const dim3 g((unsigned int) tiles_m, 1);
                    if constexpr (BLOCK128) {
                        if (fuse_g) {
                            fp8_gemm_regy_sm60<true, true,  64, 32, 64, 16, 1, KC, false, 6><<<g, 64, 0, stream>>>(wp, sp, pt, yh_ptr, yd_ptr, dp, gtmp, M, N, K, wt->nb[1], sb0, sb1, out_ldc, 336, glu_op);
                        } else {
                            fp8_gemm_regy_sm60<true, false, 64, 32, 64, 16, 1, KC, false, 6><<<g, 64, 0, stream>>>(wp, sp, pt, yh_ptr, yd_ptr, dp, nullptr, M, N, K, wt->nb[1], sb0, sb1, out_ldc, 336, glu_op);
                        }
                    } else {
                        fp8_gemm_regy_sm60<false, false, 64, 32, 64, 16, 1, KC, false, 6><<<g, 64, 0, stream>>>(wp, sp, pt, yh_ptr, yd_ptr, dp, nullptr, M, N, K, wt->nb[1], sb0, sb1, out_ldc, 336, glu_op);
                    }
                }
            } else if (N <= 64) {
                if (use_sk_small) {
                    CUDA_CHECK(cudaMemsetAsync(dp, 0, (size_t) N * out_ldc * sizeof(float), stream));
                    fp8_gemm_regy_sm60<BLOCK128, false, 64, 64, 64, 16, 1, KC, true, 6><<<336, 64, 0, stream>>>(
                        wp, sp, pt, yh_ptr, yd_ptr, dp, nullptr, M, N, K, wt->nb[1], sb0, sb1, out_ldc, 336, glu_op);
                } else {
                    const dim3 g((unsigned int) tiles_m, 1);
                    if constexpr (BLOCK128) {
                        if (fuse_g) {
                            fp8_gemm_regy_sm60<true, true,  64, 64, 64, 16, 1, KC, false, 6><<<g, 64, 0, stream>>>(wp, sp, pt, yh_ptr, yd_ptr, dp, gtmp, M, N, K, wt->nb[1], sb0, sb1, out_ldc, 336, glu_op);
                        } else {
                            fp8_gemm_regy_sm60<true, false, 64, 64, 64, 16, 1, KC, false, 6><<<g, 64, 0, stream>>>(wp, sp, pt, yh_ptr, yd_ptr, dp, nullptr, M, N, K, wt->nb[1], sb0, sb1, out_ldc, 336, glu_op);
                        }
                    } else {
                        fp8_gemm_regy_sm60<false, false, 64, 64, 64, 16, 1, KC, false, 6><<<g, 64, 0, stream>>>(wp, sp, pt, yh_ptr, yd_ptr, dp, nullptr, M, N, K, wt->nb[1], sb0, sb1, out_ldc, 336, glu_op);
                    }
                }
            } else if (use_sk_128) {
                CUDA_CHECK(cudaMemsetAsync(dp, 0, (size_t) N * out_ldc * sizeof(float), stream));
                fp8_gemm_regy_sm60<BLOCK128, false, 64, 128, 128, 16, 1, KC, true, 3><<<168, 128, 0, stream>>>(
                    wp, sp, pt, yh_ptr, yd_ptr, dp, nullptr, M, N, K, wt->nb[1], sb0, sb1, out_ldc, 168, glu_op);
            } else {
                const dim3 g((unsigned int) tiles_m, (unsigned int) ((N + 127) / 128));
                if constexpr (BLOCK128) {
                    if (fuse_g) {
                        fp8_gemm_regy_sm60<true, true,  64, 128, 128, 16, 1, KC, false, 3><<<g, 128, 0, stream>>>(wp, sp, pt, yh_ptr, yd_ptr, dp, gtmp, M, N, K, wt->nb[1], sb0, sb1, out_ldc, 168, glu_op);
                    } else {
                        fp8_gemm_regy_sm60<true, false, 64, 128, 128, 16, 1, KC, false, 3><<<g, 128, 0, stream>>>(wp, sp, pt, yh_ptr, yd_ptr, dp, nullptr, M, N, K, wt->nb[1], sb0, sb1, out_ldc, 168, glu_op);
                    }
                } else {
                    fp8_gemm_regy_sm60<false, false, 64, 128, 128, 16, 1, KC, false, 3><<<g, 128, 0, stream>>>(wp, sp, pt, yh_ptr, yd_ptr, dp, nullptr, M, N, K, wt->nb[1], sb0, sb1, out_ldc, 168, glu_op);
                }
            }
        };
        if constexpr (BLOCK128) {
            run_kc(std::integral_constant<int, 128>{});
        } else {
            if (kc_size == 512)      run_kc(std::integral_constant<int, 512>{});
            else if (kc_size == 256) run_kc(std::integral_constant<int, 256>{});
            else                     run_kc(std::integral_constant<int, 128>{});
        }
    };

    if (gate != nullptr) {
        ggml_cuda_pool_alloc<float> gate_tmp(ctx.pool(), (size_t) M * N);
        launch_one(gate, gate_scale, gate_tmp.ptr, M, nullptr, false);
        if ((N <= 64 && !use_sk_small) || (N > 64 && !use_sk_128)) {
            launch_one(src0, weight_scale, (float *) dst->data, ldc, gate_tmp.ptr, true);
        } else {
            launch_one(src0, weight_scale, (float *) dst->data, ldc, nullptr, false);
            fp8_f32_glu_inplace_sm60<<<(unsigned int) (((int64_t) M * N + 255) / 256), 256, 0, stream>>>(
                gate_tmp.ptr, (float *) dst->data, M, N, ldc, glu_op);
        }
    } else {
        launch_one(src0, weight_scale, (float *) dst->data, ldc, nullptr, false);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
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

    // Path A0: NV130 Reg-Y + .H0_H0/.H1_H1 + Stream-K GEMM for N >= min_n && N <= max_n.
    // Skip small-M (e.g. attn_k/v M=512) at N <= 128 where 336-CTA Stream-K over-splits tiles.
    if (nv_is_130(cc) && nv_opt_fp8_regy() &&
        ne12 == 1 && ne13 == 1 && ne02 == 1 && ne03 == 1 &&
        ne11 >= nv_opt_fp8_regy_min_n() && ne11 <= nv_opt_fp8_regy_max_n() &&
        (ne01 >= 1024 || ne11 >= 256) &&
        (ne00 % 128 == 0) &&
        ((uintptr_t) src0->data % 8 == 0) && (nb01 % 8 == 0) &&
        ((uintptr_t) src1->data % 16 == 0) && (nb11 % 16 == 0)) {
        if (fp8_try_dense_regy_sm60<false>(ctx, src0, src1, dst, weight_scale, nullptr, nullptr, GGML_GLU_OP_SWIGLU)) {
            return true;
        }
    }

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

        static const bool opt_fp8_r1k8 = nv_env_enabled("NV_OPT_FP8_R1K8");
        static const int opt_fp8_r1k8_max_n = []() {
            const char * s = std::getenv("NV_OPT_FP8_R1K8_MAX_N");
            return s ? std::atoi(s) : 8;
        }();
        if (opt_fp8_r1k8 && ne11 >= 2 && ne11 <= opt_fp8_r1k8_max_n && ne11 <= 8 && (ne00 % 256 == 0)) {
            const int64_t total_y16 = n_batch * ne11 * (ne00 >> 4);
            ggml_cuda_pool_alloc<half2> yh_buf(ctx.pool(), (size_t) total_y16 * 8);
            fp8_pack_y_eo_sm60<<<(unsigned int) ((total_y16 + 127) / 128), 128, 0, stream>>>(
                (const float *) src1->data, yh_buf.ptr, (int) ne00, (int) ne11, (int) n_batch,
                (int) (nb11 / sizeof(float)), stride_y);

            const int64_t m_tiles_r  = (ne01 + 15) / 16;
            const int64_t xy_tiles_r = m_tiles_r * n_batch;
            const int n_sb_r         = (int) (ne00 >> 8);
            const int splitk_target_r = 168;
            int split_k_r = 1;
            if (xy_tiles_r < splitk_target_r && n_sb_r >= 4 && n_batch * splitk_target_r <= 65535) {
                const int max_sk  = std::max(1, n_sb_r / 2);
                const int want_sk = (int) ((splitk_target_r + xy_tiles_r - 1) / xy_tiles_r);
                split_k_r = std::min(max_sk, want_sk);
                if (split_k_r < 2) split_k_r = 1;
            }
            const dim3 grid_r((unsigned int) m_tiles_r, 1, (unsigned int) (n_batch * split_k_r));
            if (split_k_r > 1) {
                CUDA_CHECK(cudaMemsetAsync(dst->data, 0, ggml_nbytes(dst), stream));
            }
            half * r1k8_ar_peer = nullptr;
            if (split_k_r == 1 && n_batch == 1 && ne11 <= 3 && (ne01 % 16) == 0 && ldc == ne01 &&
                    ctx.ar_push.peer != nullptr && !ctx.ar_push.pushed &&
                    ctx.ar_push.node == dst && ctx.ar_push.ne == int64_t(ne01) * ne11 &&
                    (((uintptr_t) ctx.ar_push.peer) & 7) == 0) {
                r1k8_ar_peer = ctx.ar_push.peer;
                ctx.ar_push.pushed = true;
            }
            auto launch_r1k8 = [&](auto bn_tag) {
                constexpr int BN_R = decltype(bn_tag)::value;
                if (split_k_r > 1) {
                    fp8_gemm_r1k8_sm60<BN_R, true, false><<<grid_r, 128, 0, stream>>>(
                        (const uint8_t *) src0->data, yh_buf.ptr, (float *) dst->data,
                        d_scale, (int) ne01, (int) ne11, (int) ne00, (int) nb01, (int) ldc,
                        stride_w, stride_d, split_k_r);
                } else if (r1k8_ar_peer != nullptr) {
                    fp8_gemm_r1k8_sm60<BN_R, false, true><<<grid_r, 128, 0, stream>>>(
                        (const uint8_t *) src0->data, yh_buf.ptr, (float *) dst->data,
                        d_scale, (int) ne01, (int) ne11, (int) ne00, (int) nb01, (int) ldc,
                        stride_w, stride_d, 1, r1k8_ar_peer);
                } else {
                    fp8_gemm_r1k8_sm60<BN_R, false, false><<<grid_r, 128, 0, stream>>>(
                        (const uint8_t *) src0->data, yh_buf.ptr, (float *) dst->data,
                        d_scale, (int) ne01, (int) ne11, (int) ne00, (int) nb01, (int) ldc,
                        stride_w, stride_d, 1);
                }
            };
            auto launch_r1k8_sy = [&](auto bn_tag) {
                constexpr int BN_R = decltype(bn_tag)::value;
                if (split_k_r > 1) {
                    fp8_gemm_r1k8_sy_sm60<BN_R, true><<<grid_r, 128, 0, stream>>>(
                        (const uint8_t *) src0->data, yh_buf.ptr, (float *) dst->data,
                        d_scale, (int) ne01, (int) ne11, (int) ne00, (int) nb01, (int) ldc,
                        stride_w, stride_d, split_k_r);
                } else {
                    fp8_gemm_r1k8_sy_sm60<BN_R, false><<<grid_r, 128, 0, stream>>>(
                        (const uint8_t *) src0->data, yh_buf.ptr, (float *) dst->data,
                        d_scale, (int) ne01, (int) ne11, (int) ne00, (int) nb01, (int) ldc,
                        stride_w, stride_d, 1);
                }
            };
            if (ne11 == 2)      launch_r1k8(std::integral_constant<int, 2>{});
            else if (ne11 == 3) launch_r1k8(std::integral_constant<int, 3>{});
            else if (ne11 == 4) launch_r1k8(std::integral_constant<int, 4>{});
            else if (ne11 == 5) launch_r1k8_sy(std::integral_constant<int, 5>{});
            else if (ne11 == 6) launch_r1k8_sy(std::integral_constant<int, 6>{});
            else if (ne11 == 7) launch_r1k8_sy(std::integral_constant<int, 7>{});
            else                launch_r1k8_sy(std::integral_constant<int, 8>{});
            return true;
        }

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
            static const bool opt_fp8_b56 = nv_env_enabled("NV_OPT_FP8_B56");
            if (ne11 <= 4) {
                launch_shfl(std::integral_constant<int, 4>{});
            } else if (opt_fp8_b56 && ne11 == 5) {
                launch_shfl(std::integral_constant<int, 5>{});
            } else if (opt_fp8_b56 && ne11 == 6) {
                launch_shfl(std::integral_constant<int, 6>{});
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

// ============================================================================
// NV130 (sm_60) HFMA2 FP8 E4M3 block128 (128x128 scale) MUL_MAT & MUL_MAT_ID
// 128 threads/CTA (4 warps, 2 rows/warp, 16 lanes/row). Each lane loads 8 FP8
// weights + 8 FP32 activations per K=128 block (1 exact 128B cacheline/row).
// ============================================================================

bool ggml_cuda_fp8_is_block128(
        const ggml_tensor * w,
        const ggml_tensor * s,
        bool                is_mmid) {
    if (!s || w->type != GGML_TYPE_F8_E4M3) {
        return false;
    }
    const int64_t kb = (w->ne[0] + 127) / 128;
    const int64_t nb = (w->ne[1] + 127) / 128;
    if (kb <= 1 && nb <= 1) {
        return false;
    }
    if (is_mmid) {
        return s->ne[0] == kb && s->ne[1] == nb && s->ne[2] == w->ne[2] && s->ne[3] == 1;
    }
    return s->ne[0] == kb && s->ne[1] == nb && s->ne[2] == 1 && s->ne[3] == 1;
}

#if !NV130
static __device__ __forceinline__ float fp8_apply_glu(float g, float u, ggml_glu_op glu_op) {
    GGML_UNUSED_VARS(g, u, glu_op);
    return 0.0f;
}
#endif

template <bool IS_MMID, bool HAS_GATE = false>
__launch_bounds__(128, 4)
static __global__ void fp8_block128_gemv_sm60(
        const uint8_t * __restrict__ W_base,
        const uint8_t * __restrict__ G_base,
        const float   * __restrict__ X_base,
        const int32_t * __restrict__ ids_base,
        const char    * __restrict__ S_base,
        const char    * __restrict__ SG_base,
        float         * __restrict__ D_base,
        int M, int K,
        int64_t nb01, int64_t nb02, int64_t nb03,
        int64_t g_nb01, int64_t g_nb02,
        int64_t nb11_f, int64_t nb12_f, int64_t nb13_f,
        int64_t ids_nb0, int64_t ids_nb1,
        int64_t s_nb0, int64_t s_nb1, int64_t s_nb2,
        int64_t sg_nb0, int64_t sg_nb1, int64_t sg_nb2,
        int64_t d_nb1_f, int64_t d_nb2_f, int64_t d_nb3_f,
        int n_x1, int ne12, int r2, int r3,
        ggml_glu_op glu_op) {
#if NV130
    const int warp_id     = threadIdx.x >> 5;
    const int lane_id     = threadIdx.x & 31;
    const int row_in_warp = lane_id >> 3; // 0..3 (4 rows/warp = 16 rows/CTA)
    const int k_lane      = lane_id & 7;  // 0..7 (16 elems/lane -> 128 elems/block, LDG.128)
    const int row         = blockIdx.x * 16 + warp_id * 4 + row_in_warp;
    if (row >= M) {
        return;
    }

    const int i1 = blockIdx.y;
    const int b  = blockIdx.z;

    const uint8_t * W;
    const uint8_t * G = nullptr;
    const float   * X;
    const char    * S;
    const char    * SG = nullptr;
    float         * D;

    if constexpr (IS_MMID) {
        const int32_t expert = *(const int32_t *) ((const char *) ids_base + i1 * ids_nb0 + b * ids_nb1);
        D = D_base + (int64_t) i1 * d_nb1_f + (int64_t) b * d_nb2_f;
        if (expert < 0) {
            if (k_lane == 0) {
                D[row] = 0.0f;
            }
            return;
        }
        W = W_base + (int64_t) row * nb01 + (int64_t) expert * nb02;
        X = X_base + (int64_t) (i1 % n_x1) * nb11_f + (int64_t) b * nb12_f;
        S = S_base + (int64_t) (row >> 7) * s_nb1 + (int64_t) expert * s_nb2;
        if constexpr (HAS_GATE) {
            G  = G_base  + (int64_t) row * g_nb01 + (int64_t) expert * g_nb02;
            SG = SG_base + (int64_t) (row >> 7) * sg_nb1 + (int64_t) expert * sg_nb2;
        }
    } else {
        const int i2 = b % ne12;
        const int i3 = b / ne12;
        W = W_base + (int64_t) row * nb01 + (int64_t) (i2 / r2) * nb02 + (int64_t) (i3 / r3) * nb03;
        X = X_base + (int64_t) i1 * nb11_f + (int64_t) i2 * nb12_f + (int64_t) i3 * nb13_f;
        S = S_base + (int64_t) (row >> 7) * s_nb1;
        D = D_base + (int64_t) i1 * d_nb1_f + (int64_t) i2 * d_nb2_f + (int64_t) i3 * d_nb3_f;
        if constexpr (HAS_GATE) {
            G  = G_base  + (int64_t) row * g_nb01 + (int64_t) (i2 / r2) * g_nb02 + (int64_t) (i3 / r3) * nb03;
            SG = SG_base + (int64_t) (row >> 7) * sg_nb1;
        }
    }

    float acc_u = 0.0f;
    float acc_g = 0.0f;
    const int k_full = K & ~127;
    const bool vec_ok = (((uintptr_t) W & 15u) == 0u) && (((uintptr_t) X & 15u) == 0u) &&
                        (!HAS_GATE || (((uintptr_t) G & 15u) == 0u));

    if (vec_ok) {
        #pragma unroll 1
        for (int k0 = 0; k0 < k_full; k0 += 128) {
            const int idx = k0 + (k_lane << 4);
            // Pack 16 floats into 8 even/odd half2s once (halves live register pressure vs 16 floats).
            half2 xe0, xo0, xe1, xo1, xe2, xo2, xe3, xo3;
            {
                const float4 f0 = *reinterpret_cast<const float4 *>(X + idx);
                const float4 f1 = *reinterpret_cast<const float4 *>(X + idx + 4);
                const float4 f2 = *reinterpret_cast<const float4 *>(X + idx + 8);
                const float4 f3 = *reinterpret_cast<const float4 *>(X + idx + 12);
                xe0 = __floats2half2_rn(f0.x, f0.z); xo0 = __floats2half2_rn(f0.y, f0.w);
                xe1 = __floats2half2_rn(f1.x, f1.z); xo1 = __floats2half2_rn(f1.y, f1.w);
                xe2 = __floats2half2_rn(f2.x, f2.z); xo2 = __floats2half2_rn(f2.y, f2.w);
                xe3 = __floats2half2_rn(f3.x, f3.z); xo3 = __floats2half2_rn(f3.y, f3.w);
            }
            {
                const uint4 w16 = *reinterpret_cast<const uint4 *>(W + idx);
                half2 we, wo;
                no_fp8_e4m3x4_to_half2x2_eo_raw_finite(w16.x, we, wo);
                half2 h = __hmul2(we, xe0);
                h = __hfma2(wo, xo0, h);
                no_fp8_e4m3x4_to_half2x2_eo_raw_finite(w16.y, we, wo);
                h = __hfma2(we, xe1, h);
                h = __hfma2(wo, xo1, h);
                no_fp8_e4m3x4_to_half2x2_eo_raw_finite(w16.z, we, wo);
                h = __hfma2(we, xe2, h);
                h = __hfma2(wo, xo2, h);
                no_fp8_e4m3x4_to_half2x2_eo_raw_finite(w16.w, we, wo);
                h = __hfma2(we, xe3, h);
                h = __hfma2(wo, xo3, h);
                acc_u += no_fp8_reduce_h2_raw(h) * (*(const float *) (S + (int64_t) (k0 >> 7) * s_nb0));
            }
            if constexpr (HAS_GATE) {
                const uint4 g16 = *reinterpret_cast<const uint4 *>(G + idx);
                half2 ge, go;
                no_fp8_e4m3x4_to_half2x2_eo_raw_finite(g16.x, ge, go);
                half2 h = __hmul2(ge, xe0);
                h = __hfma2(go, xo0, h);
                no_fp8_e4m3x4_to_half2x2_eo_raw_finite(g16.y, ge, go);
                h = __hfma2(ge, xe1, h);
                h = __hfma2(go, xo1, h);
                no_fp8_e4m3x4_to_half2x2_eo_raw_finite(g16.z, ge, go);
                h = __hfma2(ge, xe2, h);
                h = __hfma2(go, xo2, h);
                no_fp8_e4m3x4_to_half2x2_eo_raw_finite(g16.w, ge, go);
                h = __hfma2(ge, xe3, h);
                h = __hfma2(go, xo3, h);
                acc_g += no_fp8_reduce_h2_raw(h) * (*(const float *) (SG + (int64_t) (k0 >> 7) * sg_nb0));
            }
        }
    } else {
        for (int k0 = 0; k0 < k_full; k0 += 128) {
            const float sc = *(const float *) (S + (int64_t) (k0 >> 7) * s_nb0);
            float bu = 0.0f, bg = 0.0f;
            for (int kk = k_lane; kk < 128; kk += 8) {
                const float xv = X[k0 + kk];
                bu += no_fp8_e4m3_to_float(W[k0 + kk]) * xv;
                if constexpr (HAS_GATE) {
                    bg += no_fp8_e4m3_to_float(G[k0 + kk]) * xv;
                }
            }
            acc_u += bu * sc;
            if constexpr (HAS_GATE) {
                acc_g += bg * (*(const float *) (SG + (int64_t) (k0 >> 7) * sg_nb0));
            }
        }
    }

    if (k_full < K) {
        const float sc = *(const float *) (S + (int64_t) (k_full >> 7) * s_nb0);
        float tu = 0.0f, tg = 0.0f;
        for (int k = k_full + k_lane; k < K; k += 8) {
            const float xv = X[k];
            tu += no_fp8_e4m3_to_float(W[k]) * xv;
            if constexpr (HAS_GATE) {
                tg += no_fp8_e4m3_to_float(G[k]) * xv;
            }
        }
        acc_u += tu * sc;
        if constexpr (HAS_GATE) {
            acc_g += tg * (*(const float *) (SG + (int64_t) (k_full >> 7) * sg_nb0));
        }
    }

    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        acc_u += __shfl_xor_sync(0xFFFFFFFFu, acc_u, off, 8);
        if constexpr (HAS_GATE) {
            acc_g += __shfl_xor_sync(0xFFFFFFFFu, acc_g, off, 8);
        }
    }

    if (k_lane == 0) {
        D[row] = HAS_GATE ? fp8_apply_glu(acc_g, acc_u, glu_op) : acc_u;
    }
#else
    GGML_UNUSED_VARS(W_base, G_base, X_base, ids_base, S_base, SG_base, D_base, M, K,
        nb01, nb02, nb03, g_nb01, g_nb02, nb11_f, nb12_f, nb13_f, ids_nb0, ids_nb1,
        s_nb0, s_nb1, s_nb2, sg_nb0, sg_nb1, sg_nb2, d_nb1_f, d_nb2_f, d_nb3_f,
        n_x1, ne12, r2, r3, glu_op);
#endif
}

// NV130 (sm_60) Expert-Grouped Tiled HFMA2 FP8 E4M3 block128 MUL_MAT_ID (BN=16 unfused, BN=8 fused gate+up+GLU).
template <int BN, bool HAS_GATE>
__launch_bounds__(128, 4)
static __global__ void fp8_block128_mmid_tiled_sm60(
        const uint8_t * __restrict__ W_base,
        const uint8_t * __restrict__ G_base,
        const float   * __restrict__ X_base,
        const int32_t * __restrict__ ids_dst,
        const ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        const char    * __restrict__ S_base,
        const char    * __restrict__ SG_base,
        float         * __restrict__ D_base,
        int M, int K, int n_experts, int n_expert_used, int n_x1,
        int64_t nb01, int64_t nb02,
        int64_t g_nb01, int64_t g_nb02,
        int64_t nb11_f, int64_t nb12_f,
        int64_t s_nb0, int64_t s_nb1, int64_t s_nb2,
        int64_t sg_nb0, int64_t sg_nb1, int64_t sg_nb2,
        int64_t d_nb1_f, int64_t d_nb2_f,
        ggml_glu_op glu_op) {
#if NV130
    const ggml_cuda_mm_id_tile_spec ts = tile_spec[blockIdx.y];
    const int col_low = ts.col_low;
    const int nt      = ts.col_high - col_low;
    if (nt <= 0) return;
    const int expert = ts.expert;
    if (expert < 0 || expert >= n_experts) return;

    const int tid         = threadIdx.x;
    const int warp_id     = tid >> 5;
    const int lane_id     = tid & 31;
    const int row_in_warp = lane_id >> 3; // 0..3
    const int k_lane      = lane_id & 7;  // 0..7
    const int row         = blockIdx.x * 16 + warp_id * 4 + row_in_warp;

    __shared__ half2 sX[BN][64];
    __shared__ int   s_tok[BN];
    __shared__ int   s_slot[BN];

    if (tid < BN) {
        if (tid < nt) {
            const int dst_idx = ids_dst[col_low + tid];
            const int tok     = dst_idx / n_expert_used;
            s_tok[tid]  = tok;
            s_slot[tid] = dst_idx - tok * n_expert_used;
        } else {
            s_tok[tid]  = 0;
            s_slot[tid] = 0;
        }
    }
    __syncthreads();

    const uint8_t * W  = (row < M) ? (W_base + (int64_t) row * nb01 + (int64_t) expert * nb02) : nullptr;
    const char    * S  = (row < M) ? (S_base + (int64_t) (row >> 7) * s_nb1 + (int64_t) expert * s_nb2) : nullptr;
    const uint8_t * G  = (HAS_GATE && row < M) ? (G_base  + (int64_t) row * g_nb01 + (int64_t) expert * g_nb02) : nullptr;
    const char    * SG = (HAS_GATE && row < M) ? (SG_base + (int64_t) (row >> 7) * sg_nb1 + (int64_t) expert * sg_nb2) : nullptr;

    float acc_u[BN];
    float acc_g[HAS_GATE ? BN : 1];
    #pragma unroll
    for (int c = 0; c < BN; ++c) {
        acc_u[c] = 0.0f;
        if constexpr (HAS_GATE) acc_g[c] = 0.0f;
    }

    constexpr int tpc = 128 / BN; // 8 for BN=16, 16 for BN=8
    const int load_c = tid / tpc;
    const int load_p = tid % tpc;
    const float * X_load = (load_c < nt)
        ? (X_base + (int64_t) (s_slot[load_c] % n_x1) * nb11_f + (int64_t) s_tok[load_c] * nb12_f)
        : nullptr;

    for (int k0 = 0; k0 < K; k0 += 128) {
        if (X_load) {
            if constexpr (BN == 16) {
                const int xoff = k0 + (load_p << 4);
                const int sp   = load_p << 3;
                const float4 v0 = *reinterpret_cast<const float4 *>(X_load + xoff);
                const float4 v1 = *reinterpret_cast<const float4 *>(X_load + xoff + 4);
                const float4 v2 = *reinterpret_cast<const float4 *>(X_load + xoff + 8);
                const float4 v3 = *reinterpret_cast<const float4 *>(X_load + xoff + 12);
                sX[load_c][sp + 0] = __floats2half2_rn(v0.x, v0.z);
                sX[load_c][sp + 1] = __floats2half2_rn(v0.y, v0.w);
                sX[load_c][sp + 2] = __floats2half2_rn(v1.x, v1.z);
                sX[load_c][sp + 3] = __floats2half2_rn(v1.y, v1.w);
                sX[load_c][sp + 4] = __floats2half2_rn(v2.x, v2.z);
                sX[load_c][sp + 5] = __floats2half2_rn(v2.y, v2.w);
                sX[load_c][sp + 6] = __floats2half2_rn(v3.x, v3.z);
                sX[load_c][sp + 7] = __floats2half2_rn(v3.y, v3.w);
            } else {
                const int xoff = k0 + (load_p << 3);
                const int sp   = load_p << 2;
                const float4 v0 = *reinterpret_cast<const float4 *>(X_load + xoff);
                const float4 v1 = *reinterpret_cast<const float4 *>(X_load + xoff + 4);
                sX[load_c][sp + 0] = __floats2half2_rn(v0.x, v0.z);
                sX[load_c][sp + 1] = __floats2half2_rn(v0.y, v0.w);
                sX[load_c][sp + 2] = __floats2half2_rn(v1.x, v1.z);
                sX[load_c][sp + 3] = __floats2half2_rn(v1.y, v1.w);
            }
        }
        __syncthreads();

        if (W) {
            const int sp = k_lane << 3;
            {
                const uint4 w16 = *reinterpret_cast<const uint4 *>(W + k0 + (k_lane << 4));
                half2 we0, wo0, we1, wo1, we2, wo2, we3, wo3;
                no_fp8_e4m3x4_to_half2x2_eo_raw_finite(w16.x, we0, wo0);
                no_fp8_e4m3x4_to_half2x2_eo_raw_finite(w16.y, we1, wo1);
                no_fp8_e4m3x4_to_half2x2_eo_raw_finite(w16.z, we2, wo2);
                no_fp8_e4m3x4_to_half2x2_eo_raw_finite(w16.w, we3, wo3);
                const float sc = *(const float *) (S + (int64_t) (k0 >> 7) * s_nb0);
                #pragma unroll
                for (int c = 0; c < BN; ++c) {
                    if (c < nt) {
                        half2 h = __hmul2(we0, sX[c][sp + 0]);
                        h = __hfma2(wo0, sX[c][sp + 1], h);
                        h = __hfma2(we1, sX[c][sp + 2], h);
                        h = __hfma2(wo1, sX[c][sp + 3], h);
                        h = __hfma2(we2, sX[c][sp + 4], h);
                        h = __hfma2(wo2, sX[c][sp + 5], h);
                        h = __hfma2(we3, sX[c][sp + 6], h);
                        h = __hfma2(wo3, sX[c][sp + 7], h);
                        acc_u[c] += no_fp8_reduce_h2_raw(h) * sc;
                    }
                }
            }
            if constexpr (HAS_GATE) {
                const uint4 g16 = *reinterpret_cast<const uint4 *>(G + k0 + (k_lane << 4));
                half2 ge0, go0, ge1, go1, ge2, go2, ge3, go3;
                no_fp8_e4m3x4_to_half2x2_eo_raw_finite(g16.x, ge0, go0);
                no_fp8_e4m3x4_to_half2x2_eo_raw_finite(g16.y, ge1, go1);
                no_fp8_e4m3x4_to_half2x2_eo_raw_finite(g16.z, ge2, go2);
                no_fp8_e4m3x4_to_half2x2_eo_raw_finite(g16.w, ge3, go3);
                const float scg = *(const float *) (SG + (int64_t) (k0 >> 7) * sg_nb0);
                #pragma unroll
                for (int c = 0; c < BN; ++c) {
                    if (c < nt) {
                        half2 h = __hmul2(ge0, sX[c][sp + 0]);
                        h = __hfma2(go0, sX[c][sp + 1], h);
                        h = __hfma2(ge1, sX[c][sp + 2], h);
                        h = __hfma2(go1, sX[c][sp + 3], h);
                        h = __hfma2(ge2, sX[c][sp + 4], h);
                        h = __hfma2(go2, sX[c][sp + 5], h);
                        h = __hfma2(ge3, sX[c][sp + 6], h);
                        h = __hfma2(go3, sX[c][sp + 7], h);
                        acc_g[c] += no_fp8_reduce_h2_raw(h) * scg;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (W) {
        #pragma unroll
        for (int c = 0; c < BN; ++c) {
            if (c < nt) {
                float vu = acc_u[c];
                float vg = HAS_GATE ? acc_g[c] : 0.0f;
                #pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
                    vu += __shfl_xor_sync(0xFFFFFFFFu, vu, off, 8);
                    if constexpr (HAS_GATE) {
                        vg += __shfl_xor_sync(0xFFFFFFFFu, vg, off, 8);
                    }
                }
                if (k_lane == 0) {
                    const float out_v = HAS_GATE ? fp8_apply_glu(vg, vu, glu_op) : vu;
                    D_base[(int64_t) s_slot[c] * d_nb1_f + (int64_t) s_tok[c] * d_nb2_f + row] = out_v;
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(W_base, G_base, X_base, ids_dst, tile_spec, S_base, SG_base, D_base,
        M, K, n_experts, n_expert_used, n_x1, nb01, nb02, g_nb01, g_nb02, nb11_f, nb12_f,
        s_nb0, s_nb1, s_nb2, sg_nb0, sg_nb1, sg_nb2, d_nb1_f, d_nb2_f, glu_op);
#endif
}

// NV130 (sm_60) Cooperative-SMEM Small-N (2 <= N <= 8) HFMA2 FP8 E4M3 block128 GEMM (+ optional fused GLU).
template <int BN, bool HAS_GATE>
__launch_bounds__(128, HAS_GATE ? 4 : 6)
static __global__ void fp8_block128_gemm_small_n_sm60(
        const uint8_t * __restrict__ W_base,
        const uint8_t * __restrict__ G_base,
        const float   * __restrict__ X_base,
        const char    * __restrict__ S_base,
        const char    * __restrict__ SG_base,
        float         * __restrict__ D_base,
        int M, int N, int K,
        int64_t nb01, int64_t g_nb01, int64_t nb11_f,
        int64_t s_nb0, int64_t s_nb1, int64_t sg_nb0, int64_t sg_nb1,
        int64_t d_nb1_f, ggml_glu_op glu_op) {
#if NV130
    const int tid         = threadIdx.x;
    const int warp_id     = tid >> 5;
    const int lane_id     = tid & 31;
    const int row_in_warp = lane_id >> 3; // 0..3 (16 rows/CTA)
    const int k_lane      = lane_id & 7;  // 0..7 (16 elems/lane -> 128 elems/chunk)
    const int row         = blockIdx.x * 16 + warp_id * 4 + row_in_warp;

    __shared__ half2 sX[BN][64];
    __shared__ float sXd[BN];

    float acc_u[BN];
    float acc_g[HAS_GATE ? BN : 1];
    #pragma unroll
    for (int c = 0; c < BN; ++c) {
        acc_u[c] = 0.0f;
        if constexpr (HAS_GATE) acc_g[c] = 0.0f;
    }

    const uint8_t * W  = (row < M) ? (W_base + (int64_t) row * nb01) : nullptr;
    const char    * S  = (row < M) ? (S_base + (int64_t) (row >> 7) * s_nb1) : nullptr;
    const uint8_t * G  = (HAS_GATE && row < M) ? (G_base  + (int64_t) row * g_nb01) : nullptr;
    const char    * SG = (HAS_GATE && row < M) ? (SG_base + (int64_t) (row >> 7) * sg_nb1) : nullptr;

    const int lc = tid >> 4; // 0..7 (16 threads per column -> 8 floats/thread)
    const int lp = tid & 15; // 0..15
    const int k_full = K & ~127;

    #pragma unroll 1
    for (int k0 = 0; k0 < k_full; k0 += 128) {
        if (lc < N) {
            const float * Xp = X_base + (int64_t) lc * nb11_f + k0 + lp * 8;
            const float4 f0 = __ldg(reinterpret_cast<const float4 *>(Xp));
            const float4 f1 = __ldg(reinterpret_cast<const float4 *>(Xp + 4));
            float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w)));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w))));
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off, 16));
            }
            const float inv_x = (amax > 0.0f) ? (16.0f / amax) : 0.0f;
            if (lp == 0) {
                sXd[lc] = amax * 16.0f;
            }
            const int base = lp * 4;
            sX[lc][base + 0] = __floats2half2_rn(f0.x * inv_x, f0.z * inv_x);
            sX[lc][base + 1] = __floats2half2_rn(f0.y * inv_x, f0.w * inv_x);
            sX[lc][base + 2] = __floats2half2_rn(f1.x * inv_x, f1.z * inv_x);
            sX[lc][base + 3] = __floats2half2_rn(f1.y * inv_x, f1.w * inv_x);
        }
        __syncthreads();

        if (row < M) {
            const int idx = k0 + (k_lane << 4);
            const int xb  = k_lane << 3;
            {
                const uint4 w16 = __ldg(reinterpret_cast<const uint4 *>(W + idx));
                const float sc_w = *(const float *) (S + (int64_t) (k0 >> 7) * s_nb0);
                half2 we0, wo0, we1, wo1, we2, wo2, we3, wo3;
                no_fp8_e4m3x4_to_half2x2_eo_raw_finite(w16.x, we0, wo0);
                no_fp8_e4m3x4_to_half2x2_eo_raw_finite(w16.y, we1, wo1);
                no_fp8_e4m3x4_to_half2x2_eo_raw_finite(w16.z, we2, wo2);
                no_fp8_e4m3x4_to_half2x2_eo_raw_finite(w16.w, we3, wo3);
                #pragma unroll
                for (int c = 0; c < BN; ++c) {
                    if (c < N) {
                        half2 h = __hmul2(we0, sX[c][xb + 0]);
                        h = __hfma2(wo0, sX[c][xb + 1], h);
                        h = __hfma2(we1, sX[c][xb + 2], h);
                        h = __hfma2(wo1, sX[c][xb + 3], h);
                        h = __hfma2(we2, sX[c][xb + 4], h);
                        h = __hfma2(wo2, sX[c][xb + 5], h);
                        h = __hfma2(we3, sX[c][xb + 6], h);
                        h = __hfma2(wo3, sX[c][xb + 7], h);
                        acc_u[c] += (__low2float(h) + __high2float(h)) * (sc_w * sXd[c]);
                    }
                }
            }
            if constexpr (HAS_GATE) {
                const uint4 g16 = __ldg(reinterpret_cast<const uint4 *>(G + idx));
                const float sc_g = *(const float *) (SG + (int64_t) (k0 >> 7) * sg_nb0);
                half2 ge0, go0, ge1, go1, ge2, go2, ge3, go3;
                no_fp8_e4m3x4_to_half2x2_eo_raw_finite(g16.x, ge0, go0);
                no_fp8_e4m3x4_to_half2x2_eo_raw_finite(g16.y, ge1, go1);
                no_fp8_e4m3x4_to_half2x2_eo_raw_finite(g16.z, ge2, go2);
                no_fp8_e4m3x4_to_half2x2_eo_raw_finite(g16.w, ge3, go3);
                #pragma unroll
                for (int c = 0; c < BN; ++c) {
                    if (c < N) {
                        half2 h = __hmul2(ge0, sX[c][xb + 0]);
                        h = __hfma2(go0, sX[c][xb + 1], h);
                        h = __hfma2(ge1, sX[c][xb + 2], h);
                        h = __hfma2(go1, sX[c][xb + 3], h);
                        h = __hfma2(ge2, sX[c][xb + 4], h);
                        h = __hfma2(go2, sX[c][xb + 5], h);
                        h = __hfma2(ge3, sX[c][xb + 6], h);
                        h = __hfma2(go3, sX[c][xb + 7], h);
                        acc_g[c] += (__low2float(h) + __high2float(h)) * (sc_g * sXd[c]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (k_full < K && row < M) {
        const float sc_w = *(const float *) (S + (int64_t) (k_full >> 7) * s_nb0);
        const float sc_g = HAS_GATE ? (*(const float *) (SG + (int64_t) (k_full >> 7) * sg_nb0)) : 0.0f;
        for (int k = k_full + k_lane; k < K; k += 8) {
            const float wv = no_fp8_e4m3_to_float(W[k]) * sc_w;
            const float gv = HAS_GATE ? (no_fp8_e4m3_to_float(G[k]) * sc_g) : 0.0f;
            #pragma unroll
            for (int c = 0; c < BN; ++c) {
                if (c < N) {
                    const float xv = X_base[(int64_t) c * nb11_f + k];
                    acc_u[c] += wv * xv;
                    if constexpr (HAS_GATE) acc_g[c] += gv * xv;
                }
            }
        }
    }

    if (row < M) {
        #pragma unroll
        for (int c = 0; c < BN; ++c) {
            if (c < N) {
                #pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
                    acc_u[c] += __shfl_xor_sync(0xFFFFFFFFu, acc_u[c], off, 8);
                    if constexpr (HAS_GATE) {
                        acc_g[c] += __shfl_xor_sync(0xFFFFFFFFu, acc_g[c], off, 8);
                    }
                }
                if (k_lane == 0) {
                    D_base[(int64_t) c * d_nb1_f + row] = HAS_GATE ? fp8_apply_glu(acc_g[c], acc_u[c], glu_op) : acc_u[c];
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(W_base, G_base, X_base, S_base, SG_base, D_base, M, N, K,
        nb01, g_nb01, nb11_f, s_nb0, s_nb1, sg_nb0, sg_nb1, d_nb1_f, glu_op);
#endif
}

// Pack X [N, K] FP32 -> per-128-K normalized even/odd half2 ([-16, 16]) + float scale (amax * 16.0f).
__launch_bounds__(128, 8)
static __global__ void fp8_block128_pack_y128_sm60(
        const float * __restrict__ X_base,
        half2       * __restrict__ Yh_base,
        float       * __restrict__ Yd_base,
        int N, int n_k128, int64_t nb11_f) {
#if NV130
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane    = threadIdx.x & 31;
    const int total   = N * n_k128;
    if (warp_id >= total) return;

    const int n  = warp_id / n_k128;
    const int kc = warp_id - n * n_k128;
    const float4 f = __ldg(reinterpret_cast<const float4 *>(X_base + (int64_t) n * nb11_f + (kc << 7) + (lane << 2)));

    float amax = fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    const float inv_y = (amax > 0.0f) ? (16.0f / amax) : 0.0f;
    if (lane == 0) {
        Yd_base[warp_id] = amax * 16.0f;
    }
    const half2 ye = __floats2half2_rn(f.x * inv_y, f.z * inv_y);
    const half2 yo = __floats2half2_rn(f.y * inv_y, f.w * inv_y);
    half2 * out = Yh_base + (int64_t) warp_id * 64 + (lane << 1);
    out[0] = ye;
    out[1] = yo;
#else
    GGML_UNUSED_VARS(X_base, Yh_base, Yd_base, N, n_k128, nb11_f);
#endif
}

// NV130 (sm_60) DualSMEM Tiled HFMA2 FP8 E4M3 block128 GEMM (BM=64, BN=16/32/64, BK=16 x 8 = 128).
// Because BM=64 divides 128, all 64 rows x 128 K-elements share one scalar weight block scale w_d.
template <int BN, bool EPILOGUE_GLU>
__launch_bounds__(128, (BN == 64) ? 3 : 4)
static __global__ void fp8_block128_gemm_tiled_sm60(
        const uint8_t * __restrict__ W_base,
        const char    * __restrict__ S_base,
        const uint4   * __restrict__ Yh_u4,
        const float   * __restrict__ Yd_base,
        float         * __restrict__ D_base,
        const float   * __restrict__ gate_tmp,
        int M, int N, int K,
        int64_t nb01, int64_t s_nb0, int64_t s_nb1, int64_t d_nb1_f,
        ggml_glu_op glu_op) {
#if NV130
    constexpr int BM = 64;
    constexpr int GROUP_M = 8;
    const int tid = threadIdx.x;
    const int linear = blockIdx.y * gridDim.x + blockIdx.x;
    const int num_in_group = GROUP_M * gridDim.y;
    const int group_id = linear / num_in_group;
    const int first_m = group_id * GROUP_M;
    const int group_size_m = min((int) gridDim.x - first_m, GROUP_M);
    const int rem = linear % num_in_group;
    const int block_m = (first_m + (rem % group_size_m)) * BM;
    const int block_n = (rem / group_size_m) * BN;

    __shared__ half2 sW[BM][9];
    __shared__ half2 sY[BN][9];
    __shared__ float sYd[BN];

    constexpr int TM = (BN == 16) ? 2 : 4;
    constexpr int TN = (BN == 64) ? 8 : 4;
    float f_acc[TM][TN];
    #pragma unroll
    for (int mi = 0; mi < TM; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < TN; ++ni) {
            f_acc[mi][ni] = 0.0f;
        }
    }

    const int w_row = tid >> 1; // 0..63
    const int w_h   = tid & 1;  // 0..1 (8 FP8 bytes = 4 half2s per thread)
    const int tm = (BN == 16) ? ((tid & 31) * 2) : ((tid & 15) * 4);
    const int tn = (BN == 16) ? ((tid >> 5) * 4) : ((tid >> 4) * TN);

    const int n_k128 = K >> 7;
    const char * S_row = S_base + (int64_t) (block_m >> 7) * s_nb1;
    const bool w_valid = (block_m + w_row) < M;
    const uint8_t * W_row = w_valid ? (W_base + (int64_t) (block_m + w_row) * nb01) : nullptr;
    const bool y_valid = (w_row < BN) && ((block_n + w_row) < N);

    #pragma unroll 1
    for (int kc = 0; kc < n_k128; ++kc) {
        if (tid < BN) {
            sYd[tid] = (block_n + tid < N) ? __ldg(&Yd_base[(int64_t) (block_n + tid) * n_k128 + kc]) : 0.0f;
        }
        const float w_d = *(const float *) (S_row + (int64_t) kc * s_nb0);

        half2 h_acc[TM][TN];
        #pragma unroll
        for (int mi = 0; mi < TM; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < TN; ++ni) {
                h_acc[mi][ni] = make_half2(0.0f, 0.0f);
            }
        }

        const int k_base = kc << 7;
        const int64_t y_blk_base = ((int64_t) (block_n + w_row) * n_k128 + kc) * 16;

        #pragma unroll 1
        for (int sub = 0; sub < 8; ++sub) {
            if (w_valid) {
                const uint2 w8 = __ldg(reinterpret_cast<const uint2 *>(W_row + k_base + (sub << 4) + (w_h << 3)));
                half2 we0, wo0, we1, wo1;
                no_fp8_e4m3x4_to_half2x2_eo_raw_finite(w8.x, we0, wo0);
                no_fp8_e4m3x4_to_half2x2_eo_raw_finite(w8.y, we1, wo1);
                sW[w_row][w_h * 4 + 0] = we0;
                sW[w_row][w_h * 4 + 1] = wo0;
                sW[w_row][w_h * 4 + 2] = we1;
                sW[w_row][w_h * 4 + 3] = wo1;
            } else {
                const half2 z = make_half2(0.0f, 0.0f);
                sW[w_row][w_h * 4 + 0] = z;
                sW[w_row][w_h * 4 + 1] = z;
                sW[w_row][w_h * 4 + 2] = z;
                sW[w_row][w_h * 4 + 3] = z;
            }

            if (w_row < BN) {
                if (y_valid) {
                    const uint4 u = __ldg(&Yh_u4[y_blk_base + sub * 2 + w_h]);
                    sY[w_row][w_h * 4 + 0] = *reinterpret_cast<const half2 *>(&u.x);
                    sY[w_row][w_h * 4 + 1] = *reinterpret_cast<const half2 *>(&u.y);
                    sY[w_row][w_h * 4 + 2] = *reinterpret_cast<const half2 *>(&u.z);
                    sY[w_row][w_h * 4 + 3] = *reinterpret_cast<const half2 *>(&u.w);
                } else {
                    const half2 z = make_half2(0.0f, 0.0f);
                    sY[w_row][w_h * 4 + 0] = z;
                    sY[w_row][w_h * 4 + 1] = z;
                    sY[w_row][w_h * 4 + 2] = z;
                    sY[w_row][w_h * 4 + 3] = z;
                }
            }
            __syncthreads();

            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                half2 w_reg[TM];
                #pragma unroll
                for (int mi = 0; mi < TM; ++mi) {
                    w_reg[mi] = sW[tm + mi][kk];
                }
                #pragma unroll
                for (int ni = 0; ni < TN; ++ni) {
                    const half2 y_reg = sY[tn + ni][kk];
                    #pragma unroll
                    for (int mi = 0; mi < TM; ++mi) {
                        h_acc[mi][ni] = __hfma2(w_reg[mi], y_reg, h_acc[mi][ni]);
                    }
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (int ni = 0; ni < TN; ++ni) {
            const float sc = w_d * sYd[tn + ni];
            #pragma unroll
            for (int mi = 0; mi < TM; ++mi) {
                f_acc[mi][ni] += (__low2float(h_acc[mi][ni]) + __high2float(h_acc[mi][ni])) * sc;
            }
        }
    }

    #pragma unroll
    for (int ni = 0; ni < TN; ++ni) {
        const int gn = block_n + tn + ni;
        if (gn < N) {
            #pragma unroll
            for (int mi = 0; mi < TM; ++mi) {
                const int gm = block_m + tm + mi;
                if (gm < M) {
                    float val = f_acc[mi][ni];
                    if constexpr (EPILOGUE_GLU) {
                        val = fp8_apply_glu(gate_tmp[(int64_t) gn * M + gm], val, glu_op);
                    }
                    D_base[(int64_t) gn * d_nb1_f + gm] = val;
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(W_base, S_base, Yh_u4, Yd_base, D_base, gate_tmp, M, N, K,
        nb01, s_nb0, s_nb1, d_nb1_f, glu_op);
#endif
}

bool ggml_cuda_mul_mat_fp8_block128_nv(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor *         src0,
        const ggml_tensor *         src1,
        ggml_tensor *               dst,
        const ggml_tensor *         weight_scale,
        const ggml_tensor *         gate,
        const ggml_tensor *         gate_scale,
        ggml_glu_op                 glu_op,
        float                       glu_limit) {
    GGML_UNUSED(glu_limit);
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!nv_is_130(cc) || src0->type != GGML_TYPE_F8_E4M3 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_cuda_fp8_is_block128(src0, weight_scale, false)) {
        return false;
    }

    const bool has_gate = gate != nullptr;
    if (has_gate) {
        if (gate->type != GGML_TYPE_F8_E4M3 || !ggml_are_same_shape(gate, src0) || !ggml_are_same_stride(gate, src0) ||
            !ggml_cuda_fp8_is_block128(gate, gate_scale, false)) {
            return false;
        }
        if (glu_op != GGML_GLU_OP_SWIGLU && glu_op != GGML_GLU_OP_GEGLU && glu_op != GGML_GLU_OP_REGLU) {
            return false;
        }
    }

    const int64_t M = src0->ne[1];
    const int64_t K = src0->ne[0];
    const int64_t N = src1->ne[1];
    const int64_t n_batch = src1->ne[2] * src1->ne[3];
    if (N > 65535 || n_batch > 65535) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    const bool x_aligned16 = (((uintptr_t) src1->data & 15u) == 0u) && ((src1->nb[1] & 15u) == 0u);
    const bool w_aligned16 = (((uintptr_t) src0->data & 15u) == 0u) && ((src0->nb[1] & 15u) == 0u) &&
                             (!has_gate || ((((uintptr_t) gate->data & 15u) == 0u) && ((gate->nb[1] & 15u) == 0u)));
    const bool w_aligned8  = (((uintptr_t) src0->data & 7u) == 0u) && ((src0->nb[1] & 7u) == 0u) &&
                             (!has_gate || ((((uintptr_t) gate->data & 7u) == 0u) && ((gate->nb[1] & 7u) == 0u)));

    // 1. Small-N (2 <= N <= 8) cooperative-SMEM HFMA2 GEMM (reads W once across all N columns).
    if (n_batch == 1 && N >= 2 && N <= 8 && x_aligned16 && w_aligned16) {
        const dim3 grid((unsigned int) ((M + 15) / 16));
        auto launch_sn = [&](auto bn_tag, auto gate_tag) {
            constexpr int  BN = decltype(bn_tag)::value;
            constexpr bool GT = decltype(gate_tag)::value;
            fp8_block128_gemm_small_n_sm60<BN, GT><<<grid, 128, 0, stream>>>(
                (const uint8_t *) src0->data, GT ? (const uint8_t *) gate->data : nullptr,
                (const float *) src1->data,
                (const char *) weight_scale->data, GT ? (const char *) gate_scale->data : nullptr,
                (float *) dst->data,
                (int) M, (int) N, (int) K,
                src0->nb[1], GT ? gate->nb[1] : 0, src1->nb[1] / sizeof(float),
                weight_scale->nb[0], weight_scale->nb[1],
                GT ? gate_scale->nb[0] : 0, GT ? gate_scale->nb[1] : 0,
                dst->nb[1] / sizeof(float), glu_op);
        };
        if (has_gate) {
            if      (N <= 2) launch_sn(std::integral_constant<int, 2>{}, std::true_type{});
            else if (N <= 4) launch_sn(std::integral_constant<int, 4>{}, std::true_type{});
            else             launch_sn(std::integral_constant<int, 8>{}, std::true_type{});
        } else {
            if      (N <= 2) launch_sn(std::integral_constant<int, 2>{}, std::false_type{});
            else if (N <= 4) launch_sn(std::integral_constant<int, 4>{}, std::false_type{});
            else             launch_sn(std::integral_constant<int, 8>{}, std::false_type{});
        }
        return true;
    }

    // 2. Prefill (N >= 9): Reg-Y + .H0_H0/.H1_H1 + Stream-K (K_CHUNK = 128, exact block128 flush).
    if (nv_opt_fp8_regy() && n_batch == 1 && N >= 9 && (K % 128) == 0 && x_aligned16 && w_aligned8) {
        if (fp8_try_dense_regy_sm60<true>(ctx, src0, src1, dst, weight_scale, gate, gate_scale, glu_op)) {
            return true;
        }
    }

    // 2b. Legacy DualSMEM fallback (when NV_OPT_FP8_REGY=0).
    if (n_batch == 1 && N >= 9 && (K % 128) == 0 && x_aligned16 && w_aligned8) {
        const int n_k128 = (int) (K >> 7);
        const int64_t total_blk = N * n_k128;
        ggml_cuda_pool_alloc<half2> yh_buf(ctx.pool(), (size_t) total_blk * 64);
        ggml_cuda_pool_alloc<float> yd_buf(ctx.pool(), (size_t) total_blk);
        const int pack_blocks = (int) ((total_blk + 3) / 4);
        fp8_block128_pack_y128_sm60<<<pack_blocks, 128, 0, stream>>>(
            (const float *) src1->data, yh_buf.ptr, yd_buf.ptr, (int) N, n_k128, src1->nb[1] / sizeof(float));

        const int64_t bn = (N <= 16) ? 16 : ((N <= 48) ? 32 : 64);
        const dim3 grid((unsigned int) ((M + 63) / 64), (unsigned int) ((N + bn - 1) / bn));
        auto launch_tiled = [&](auto bn_tag, auto glu_tag,
                                const uint8_t * w_p, const ggml_tensor * sc_t,
                                float * out_p, const float * g_tmp_p, int64_t ldc_out) {
            constexpr int  BN_T = decltype(bn_tag)::value;
            constexpr bool GLU  = decltype(glu_tag)::value;
            fp8_block128_gemm_tiled_sm60<BN_T, GLU><<<grid, 128, 0, stream>>>(
                w_p, (const char *) sc_t->data,
                reinterpret_cast<const uint4 *>(yh_buf.ptr), yd_buf.ptr,
                out_p, g_tmp_p, (int) M, (int) N, (int) K,
                src0->nb[1], sc_t->nb[0], sc_t->nb[1], ldc_out, glu_op);
        };
        if (has_gate) {
            ggml_cuda_pool_alloc<float> gate_tmp(ctx.pool(), (size_t) M * N);
            auto run_fused = [&](auto bn_tag) {
                launch_tiled(bn_tag, std::false_type{}, (const uint8_t *) gate->data, gate_scale, gate_tmp.ptr, nullptr, M);
                launch_tiled(bn_tag, std::true_type{},  (const uint8_t *) src0->data, weight_scale, (float *) dst->data, gate_tmp.ptr, dst->nb[1] / sizeof(float));
            };
            if      (bn == 16) run_fused(std::integral_constant<int, 16>{});
            else if (bn == 32) run_fused(std::integral_constant<int, 32>{});
            else               run_fused(std::integral_constant<int, 64>{});
        } else {
            if      (bn == 16) launch_tiled(std::integral_constant<int, 16>{}, std::false_type{}, (const uint8_t *) src0->data, weight_scale, (float *) dst->data, nullptr, dst->nb[1] / sizeof(float));
            else if (bn == 32) launch_tiled(std::integral_constant<int, 32>{}, std::false_type{}, (const uint8_t *) src0->data, weight_scale, (float *) dst->data, nullptr, dst->nb[1] / sizeof(float));
            else               launch_tiled(std::integral_constant<int, 64>{}, std::false_type{}, (const uint8_t *) src0->data, weight_scale, (float *) dst->data, nullptr, dst->nb[1] / sizeof(float));
        }
        return true;
    }

    // 3. N == 1 (decode) and unaligned/batched fallback.
    const dim3 grid((unsigned int) ((M + 15) / 16), (unsigned int) N, (unsigned int) n_batch);
    if (has_gate) {
        fp8_block128_gemv_sm60<false, true><<<grid, 128, 0, stream>>>(
            (const uint8_t *) src0->data, (const uint8_t *) gate->data, (const float *) src1->data, nullptr,
            (const char *) weight_scale->data, (const char *) gate_scale->data, (float *) dst->data,
            (int) M, (int) K,
            src0->nb[1], src0->nb[2], src0->nb[3],
            gate->nb[1], gate->nb[2],
            src1->nb[1] / sizeof(float), src1->nb[2] / sizeof(float), src1->nb[3] / sizeof(float),
            0, 0,
            weight_scale->nb[0], weight_scale->nb[1], weight_scale->nb[2],
            gate_scale->nb[0], gate_scale->nb[1], gate_scale->nb[2],
            dst->nb[1] / sizeof(float), dst->nb[2] / sizeof(float), dst->nb[3] / sizeof(float),
            (int) N, (int) src1->ne[2],
            (int) (src1->ne[2] / src0->ne[2]), (int) (src1->ne[3] / src0->ne[3]),
            glu_op);
    } else {
        fp8_block128_gemv_sm60<false, false><<<grid, 128, 0, stream>>>(
            (const uint8_t *) src0->data, nullptr, (const float *) src1->data, nullptr,
            (const char *) weight_scale->data, nullptr, (float *) dst->data,
            (int) M, (int) K,
            src0->nb[1], src0->nb[2], src0->nb[3],
            0, 0,
            src1->nb[1] / sizeof(float), src1->nb[2] / sizeof(float), src1->nb[3] / sizeof(float),
            0, 0,
            weight_scale->nb[0], weight_scale->nb[1], weight_scale->nb[2],
            0, 0, 0,
            dst->nb[1] / sizeof(float), dst->nb[2] / sizeof(float), dst->nb[3] / sizeof(float),
            (int) N, (int) src1->ne[2],
            (int) (src1->ne[2] / src0->ne[2]), (int) (src1->ne[3] / src0->ne[3]),
            GGML_GLU_OP_SWIGLU);
    }
    return true;
}

bool ggml_cuda_mul_mat_id_fp8_block128_nv(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor *         src0,
        const ggml_tensor *         src1,
        const ggml_tensor *         ids,
        ggml_tensor *               dst,
        const ggml_tensor *         weight_scale,
        const ggml_tensor *         gate,
        const ggml_tensor *         gate_scale,
        ggml_glu_op                 glu_op,
        float                       glu_limit) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!nv_is_130(cc) || src0->type != GGML_TYPE_F8_E4M3 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_cuda_fp8_is_block128(src0, weight_scale, true)) {
        return false;
    }
    const bool has_gate = gate != nullptr;
    if (has_gate) {
        if (!ggml_cuda_fp8_is_block128(gate, gate_scale, true) || glu_limit != 0.0f) {
            return false;
        }
        if (glu_op != GGML_GLU_OP_SWIGLU && glu_op != GGML_GLU_OP_GEGLU && glu_op != GGML_GLU_OP_REGLU) {
            return false;
        }
    }

    const int64_t n_ids = ids->ne[0];
    const int64_t n_tok = ids->ne[1];
    cudaStream_t stream = ctx.stream();

    // Expert-grouped tiled path for prefill / multi-token batches (K % 128 == 0).
    if (n_tok >= 4 && (src0->ne[0] % 128 == 0) &&
        ((uintptr_t) src0->data % 16 == 0) && (src0->nb[1] % 16 == 0) && (src0->nb[2] % 16 == 0) &&
        ((uintptr_t) src1->data % 16 == 0) && (src1->nb[1] % 16 == 0) && (src1->nb[2] % 16 == 0) &&
        (!has_gate || (((uintptr_t) gate->data % 16 == 0) && (gate->nb[1] % 16 == 0) && (gate->nb[2] % 16 == 0)))) {
        const int bn = has_gate ? 8 : 16;
        const int64_t n_experts   = src0->ne[2];
        const int64_t ne_get_rows = n_tok * n_ids;
        const int64_t ntj         = n_experts + (ne_get_rows + bn - 1) / bn;
        if (ntj <= 65535) {
            ggml_cuda_pool_alloc<int32_t>                  ids_src1(ctx.pool(), (size_t) ne_get_rows);
            ggml_cuda_pool_alloc<int32_t>                  ids_dst(ctx.pool(),  (size_t) (ne_get_rows + bn));
            ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tile_spec(ctx.pool(), (size_t) ntj);
            CUDA_CHECK(cudaMemsetAsync(tile_spec.get(), 0, (size_t) ntj * sizeof(ggml_cuda_mm_id_tile_spec), stream));

            const int si1 = (int) (ids->nb[1] / sizeof(int32_t));
            ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data, ids_src1.get(), ids_dst.get(), tile_spec.get(),
                (int) n_experts, (int) n_tok, (int) n_ids, (int) src1->ne[1], bn, si1, /*sis1=*/1, /*write_inverse=*/false,
                (float *) dst->data, (int) src0->ne[1], (int64_t) (dst->nb[1] / sizeof(float)), (int64_t) (dst->nb[2] / sizeof(float)), stream);

            const dim3 grid((unsigned int) ((src0->ne[1] + 15) / 16), (unsigned int) ntj, 1);
            if (has_gate) {
                fp8_block128_mmid_tiled_sm60<8, true><<<grid, 128, 0, stream>>>(
                    (const uint8_t *) src0->data, (const uint8_t *) gate->data, (const float *) src1->data,
                    ids_dst.get(), tile_spec.get(),
                    (const char *) weight_scale->data, (const char *) gate_scale->data, (float *) dst->data,
                    (int) src0->ne[1], (int) src0->ne[0], (int) n_experts, (int) n_ids, (int) src1->ne[1],
                    src0->nb[1], src0->nb[2], gate->nb[1], gate->nb[2],
                    src1->nb[1] / sizeof(float), src1->nb[2] / sizeof(float),
                    weight_scale->nb[0], weight_scale->nb[1], weight_scale->nb[2],
                    gate_scale->nb[0], gate_scale->nb[1], gate_scale->nb[2],
                    dst->nb[1] / sizeof(float), dst->nb[2] / sizeof(float), glu_op);
            } else {
                fp8_block128_mmid_tiled_sm60<16, false><<<grid, 128, 0, stream>>>(
                    (const uint8_t *) src0->data, nullptr, (const float *) src1->data,
                    ids_dst.get(), tile_spec.get(),
                    (const char *) weight_scale->data, nullptr, (float *) dst->data,
                    (int) src0->ne[1], (int) src0->ne[0], (int) n_experts, (int) n_ids, (int) src1->ne[1],
                    src0->nb[1], src0->nb[2], 0, 0,
                    src1->nb[1] / sizeof(float), src1->nb[2] / sizeof(float),
                    weight_scale->nb[0], weight_scale->nb[1], weight_scale->nb[2],
                    0, 0, 0,
                    dst->nb[1] / sizeof(float), dst->nb[2] / sizeof(float), glu_op);
            }
            return true;
        }
    }

    if (n_ids > 65535 || n_tok > 65535) {
        return false;
    }
    const dim3 grid((unsigned int) ((src0->ne[1] + 15) / 16), (unsigned int) n_ids, (unsigned int) n_tok);
    if (has_gate) {
        fp8_block128_gemv_sm60<true, true><<<grid, 128, 0, stream>>>(
            (const uint8_t *) src0->data, (const uint8_t *) gate->data, (const float *) src1->data, (const int32_t *) ids->data,
            (const char *) weight_scale->data, (const char *) gate_scale->data, (float *) dst->data,
            (int) src0->ne[1], (int) src0->ne[0],
            src0->nb[1], src0->nb[2], src0->nb[3], gate->nb[1], gate->nb[2],
            src1->nb[1] / sizeof(float), src1->nb[2] / sizeof(float), src1->nb[3] / sizeof(float),
            ids->nb[0], ids->nb[1],
            weight_scale->nb[0], weight_scale->nb[1], weight_scale->nb[2],
            gate_scale->nb[0], gate_scale->nb[1], gate_scale->nb[2],
            dst->nb[1] / sizeof(float), dst->nb[2] / sizeof(float), dst->nb[3] / sizeof(float),
            (int) src1->ne[1], 1, 1, 1, glu_op);
    } else {
        fp8_block128_gemv_sm60<true, false><<<grid, 128, 0, stream>>>(
            (const uint8_t *) src0->data, nullptr, (const float *) src1->data, (const int32_t *) ids->data,
            (const char *) weight_scale->data, nullptr, (float *) dst->data,
            (int) src0->ne[1], (int) src0->ne[0],
            src0->nb[1], src0->nb[2], src0->nb[3], 0, 0,
            src1->nb[1] / sizeof(float), src1->nb[2] / sizeof(float), src1->nb[3] / sizeof(float),
            ids->nb[0], ids->nb[1],
            weight_scale->nb[0], weight_scale->nb[1], weight_scale->nb[2],
            0, 0, 0,
            dst->nb[1] / sizeof(float), dst->nb[2] / sizeof(float), dst->nb[3] / sizeof(float),
            (int) src1->ne[1], 1, 1, 1, glu_op);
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

bool ggml_cuda_fp8_is_block128(const ggml_tensor * w, const ggml_tensor * s, bool is_mmid) {
    GGML_UNUSED_VARS(w, s, is_mmid);
    return false;
}

bool ggml_cuda_mul_mat_fp8_block128_nv(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        ggml_tensor * dst, const ggml_tensor * weight_scale,
        const ggml_tensor * gate, const ggml_tensor * gate_scale, ggml_glu_op glu_op, float glu_limit) {
    GGML_UNUSED_VARS(ctx, src0, src1, dst, weight_scale, gate, gate_scale, glu_op, glu_limit);
    return false;
}

bool ggml_cuda_mul_mat_id_fp8_block128_nv(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * ids, ggml_tensor * dst, const ggml_tensor * weight_scale,
        const ggml_tensor * gate, const ggml_tensor * gate_scale, ggml_glu_op glu_op, float glu_limit) {
    GGML_UNUSED_VARS(ctx, src0, src1, ids, dst, weight_scale, gate, gate_scale, glu_op, glu_limit);
    return false;
}

#endif
