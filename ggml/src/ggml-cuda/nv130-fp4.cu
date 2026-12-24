#include "nv130-fp4.cuh"
#include "nv130-autotune.cuh"
#include "nv-pad.cuh"
#include "convert.cuh"
#include "mmid.cuh"
#include "unary.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

// Helper: apply GLU op on (val, gate_val)
static __device__ __forceinline__ float fp4_apply_glu(float val, float gate_val, ggml_glu_op op, float limit) {
    switch (op) {
        case GGML_GLU_OP_SWIGLU:       return val * ggml_cuda_op_silu_single(gate_val);
        case GGML_GLU_OP_GEGLU:        return val * ggml_cuda_op_gelu_single(gate_val);
        case GGML_GLU_OP_SWIGLU_OAI:   return ggml_cuda_op_swiglu_oai_single(gate_val, val);
        case GGML_GLU_OP_SWIGLU_CLAMP: return ggml_cuda_op_swiglu_clamp_single(gate_val, val, limit);
        default:                       return val * gate_val;
    }
}

template <bool FAST_SWIGLU>
static __device__ __forceinline__ float fp4_apply_glu_t(float val, float gate_val, ggml_glu_op op, float limit) {
    if constexpr (FAST_SWIGLU) {
        return val * ggml_cuda_op_silu_single(gate_val);
    } else {
        return fp4_apply_glu(val, gate_val, op, limit);
    }
}

static __device__ __forceinline__ void fp4_unpack16_eo(uint32_t u0, uint32_t u1, half2 w[8]) {
    no_fp4_e2m1x8_to_half2x4_eo_raw(u0, w[0], w[1], w[2], w[3]);
    no_fp4_e2m1x8_to_half2x4_eo_raw(u1, w[4], w[5], w[6], w[7]);
}

static __device__ __forceinline__ void fp4_unpack16_eo_exact(uint32_t u0, uint32_t u1, half2 w[8]) {
    no_fp4_e2m1x8_to_half2x4_eo_raw(u0, w[0], w[1], w[2], w[3]);
    no_fp4_e2m1x8_to_half2x4_eo_raw(u1, w[4], w[5], w[6], w[7]);
    const half2 s = make_half2(16384.0f, 16384.0f);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        w[k] = __hmul2(w[k], s);
    }
}

static __device__ __forceinline__ float fp4_safe_ws_f16(float ws) {
    return (ws > 0.0f) ? fminf(fmaxf(ws, 1.0f / 256.0f), 256.0f) : 1.0f;
}

static __device__ __forceinline__ float fp4_dot16_w_y(const half2 w[8], const half2 y[8]) {
    half2 ha0 = __hfma2(w[0], y[0], make_half2(0.0f, 0.0f));
    half2 ha1 = __hfma2(w[1], y[1], make_half2(0.0f, 0.0f));
    ha0 = __hfma2(w[2], y[2], ha0);
    ha1 = __hfma2(w[3], y[3], ha1);
    ha0 = __hfma2(w[4], y[4], ha0);
    ha1 = __hfma2(w[5], y[5], ha1);
    ha0 = __hfma2(w[6], y[6], ha0);
    ha1 = __hfma2(w[7], y[7], ha1);
    const half2 sum_h2 = __hadd2(ha0, ha1);
    return __low2float(sum_h2) + __high2float(sum_h2);
}

static __device__ __forceinline__ float fp4_dot16_eo(uint32_t u0, uint32_t u1, const half2 yh[8]) {
    half2 w[8];
    fp4_unpack16_eo(u0, u1, w);
    return fp4_dot16_w_y(w, yh);
}

static __device__ __forceinline__ float warp_reduce_sum2(float v0, float v1, int lane) {
    float s = ((lane & 1) ? v1 : v0) + __shfl_xor_sync(0xffffffffu, (lane & 1) ? v0 : v1, 1);
    s += __shfl_xor_sync(0xffffffffu, s, 2);
    s += __shfl_xor_sync(0xffffffffu, s, 4);
    s += __shfl_xor_sync(0xffffffffu, s, 8);
    s += __shfl_xor_sync(0xffffffffu, s, 16);
    return s;
}

static __device__ __forceinline__ float warp_reduce_sum4(float v0, float v1, float v2, float v3, int lane) {
    const float s0 = ((lane & 1) ? v1 : v0) + __shfl_xor_sync(0xffffffffu, (lane & 1) ? v0 : v1, 1);
    const float s1 = ((lane & 1) ? v3 : v2) + __shfl_xor_sync(0xffffffffu, (lane & 1) ? v2 : v3, 1);
    float s = ((lane & 2) ? s1 : s0) + __shfl_xor_sync(0xffffffffu, (lane & 2) ? s0 : s1, 2);
    s += __shfl_xor_sync(0xffffffffu, s, 4);
    s += __shfl_xor_sync(0xffffffffu, s, 8);
    s += __shfl_xor_sync(0xffffffffu, s, 16);
    return s;
}

template <int BN>
static __device__ __forceinline__ void fp4_dot16_multi_sy(
        const half2 w[8],
        const uint4 sYa[BN][32],
        const uint4 sYb[BN][32],
        const float2 sYd[BN][32],
        bool hi_sub,
        float dw,
        int lane,
        float (&acc_row)[BN]) {
    uint4 ya[BN];
    #pragma unroll
    for (int j = 0; j < BN; ++j) {
        ya[j] = sYa[j][lane];
    }
    half2 ha[BN];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const half2 wk = w[k];
        #pragma unroll
        for (int j = 0; j < BN; ++j) {
            const half2 ykj = reinterpret_cast<const half2 *>(&ya[j])[k];
            ha[j] = (k == 0) ? __hmul2(wk, ykj) : __hfma2(wk, ykj, ha[j]);
        }
    }
    uint4 yb[BN];
    #pragma unroll
    for (int j = 0; j < BN; ++j) {
        yb[j] = sYb[j][lane];
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const half2 wk = w[k + 4];
        #pragma unroll
        for (int j = 0; j < BN; ++j) {
            const half2 ykj = reinterpret_cast<const half2 *>(&yb[j])[k];
            ha[j] = __hfma2(wk, ykj, ha[j]);
        }
    }
    #pragma unroll
    for (int j = 0; j < BN; ++j) {
        const float dy = hi_sub ? sYd[j][lane].y : sYd[j][lane].x;
        acc_row[j] += (__low2float(ha[j]) + __high2float(ha[j])) * (dw * dy);
    }
}

static __device__ __forceinline__ uint32_t mxfp4_load_u32_b1(const uint8_t * p) {
    return static_cast<uint32_t>(p[0])
         | (static_cast<uint32_t>(p[1]) << 8)
         | (static_cast<uint32_t>(p[2]) << 16)
         | (static_cast<uint32_t>(p[3]) << 24);
}

template <bool X_PADDED = false>
static __device__ __forceinline__ void mxfp4_unpack32_eo(
        const uint8_t * row_ptr, int b32, half2 w0[8], half2 w1[8], float & dw) {
    if constexpr (X_PADDED) {
        const super_mxfp4_x4 * sup = reinterpret_cast<const super_mxfp4_x4 *>(row_ptr) + (b32 >> 2);
        const int sub = b32 & 3;
        dw = no_fp4_e8m0_to_float(__ldg(&sup->e[sub]));
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t u = __ldg(&sup->qs[sub][k]);
            no_fp4_e2m1x8_to_half2x4_eo_raw(u, w0[k * 2 + 0], w0[k * 2 + 1], w1[k * 2 + 0], w1[k * 2 + 1]);
        }
    } else {
        const block_mxfp4 * blk = reinterpret_cast<const block_mxfp4 *>(row_ptr) + b32;
        dw = no_fp4_e8m0_to_float(blk->e);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t u = mxfp4_load_u32_b1(blk->qs + k * 4);
            no_fp4_e2m1x8_to_half2x4_eo_raw(u, w0[k * 2 + 0], w0[k * 2 + 1], w1[k * 2 + 0], w1[k * 2 + 1]);
        }
    }
}

// ---------------------------------------------------------------------------
// One-time Activation Pre-Pack: F32 [K, ne11, ne12] -> (uint4 y_q, float y_d)
// ---------------------------------------------------------------------------
template <bool IS_MXFP4>
__launch_bounds__(128, 8)
static __global__ void fp4_pack_y_eo_sm60(
        const float * __restrict__ Y,
        uint4       * __restrict__ y_q,
        float       * __restrict__ y_d,
        int n_sub, int ne11, int ne12, int nb11_f, int nb12_f) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t) ne11 * ne12 * n_sub;
    if (idx >= total) return;

    const int64_t vec_idx = idx / n_sub;
    const int sub = (int) (idx % n_sub);
    const int c1  = (int) (vec_idx % ne11);
    const int c2  = (int) (vec_idx / ne11);
    const float * yp = Y + int64_t(c1) * nb11_f + int64_t(c2) * nb12_f + (sub << 4);

    const float4 f0 = *reinterpret_cast<const float4 *>(yp + 0);
    const float4 f1 = *reinterpret_cast<const float4 *>(yp + 4);
    const float4 f2 = *reinterpret_cast<const float4 *>(yp + 8);
    const float4 f3 = *reinterpret_cast<const float4 *>(yp + 12);

    float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w)));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w))));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f2.z), fabsf(f2.w))));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f3.x), fabsf(f3.y)), fmaxf(fabsf(f3.z), fabsf(f3.w))));

    const float inv_y = (amax > 0.0f) ? (8192.0f / amax) : 0.0f;
    half2 yh[8];
    yh[0] = __float22half2_rn(make_float2(f0.x * inv_y, f0.z * inv_y));
    yh[1] = __float22half2_rn(make_float2(f0.y * inv_y, f0.w * inv_y));
    if constexpr (IS_MXFP4) {
        yh[2] = __float22half2_rn(make_float2(f1.x * inv_y, f1.z * inv_y));
        yh[3] = __float22half2_rn(make_float2(f1.y * inv_y, f1.w * inv_y));
        yh[4] = __float22half2_rn(make_float2(f2.x * inv_y, f2.z * inv_y));
        yh[5] = __float22half2_rn(make_float2(f2.y * inv_y, f2.w * inv_y));
    } else {
        yh[2] = __float22half2_rn(make_float2(f2.x * inv_y, f2.z * inv_y));
        yh[3] = __float22half2_rn(make_float2(f2.y * inv_y, f2.w * inv_y));
        yh[4] = __float22half2_rn(make_float2(f1.x * inv_y, f1.z * inv_y));
        yh[5] = __float22half2_rn(make_float2(f1.y * inv_y, f1.w * inv_y));
    }
    yh[6] = __float22half2_rn(make_float2(f3.x * inv_y, f3.z * inv_y));
    yh[7] = __float22half2_rn(make_float2(f3.y * inv_y, f3.w * inv_y));

    const uint4 * src4 = reinterpret_cast<const uint4 *>(yh);
    y_q[idx * 2 + 0] = src4[0];
    y_q[idx * 2 + 1] = src4[1];
    y_d[idx] = amax * 2.0f;
}

// Clamp global weight scale into [1/128, 1/4] so ue4m3 (0.0156..448) * ws_f16 stays normal FP16.
static __device__ __forceinline__ float fp4_safe_ws_f16_sm(float ws) {
    return (ws > 0.0f) ? fminf(fmaxf(ws, 1.0f / 128.0f), 1.0f / 4.0f) : (1.0f / 4.0f);
}

// Branchless 2x UE4M3 unpack from d_pair (perm_sel = 0x4140 for bytes [1:0], 0x4342 for bytes [3:2])
// -> half2(ue4m3_0 * ws_f16, ue4m3_1 * ws_f16). Exact for all 0x00..0xFF including 0x7F/0xFF NaN -> 0 and subnormals.
static __device__ __forceinline__ half2 fp4_ue4m3x2_to_h2_sel(uint32_t dp, uint32_t perm_sel, half2 ws_256_h2) {
    const uint32_t p  = __byte_perm(dp, 0u, perm_sel);
    uint32_t       h2 = (p << 7) & 0x3F803F80u;
    const uint32_t c  = (h2 + 0x00800080u) & 0x40004000u;
    h2 -= c - (c >> 7);
    return __hmul2(*reinterpret_cast<const half2 *>(&h2), ws_256_h2);
}

// 4-register half2 dot over 16 E2M1 weights against 8 pre-packed half2 activations (no H2F/HADD2).
static __device__ __forceinline__ half2 fp4_dot16_eo_h2(uint32_t u0, uint32_t u1, const half2 yh[8]) {
    half2 w[4];
    no_fp4_e2m1x8_to_half2x4_eo_raw(u0, w[0], w[1], w[2], w[3]);
    half2 t = __hmul2(w[0], yh[0]);
    t = __hfma2(w[1], yh[1], t);
    t = __hfma2(w[2], yh[2], t);
    t = __hfma2(w[3], yh[3], t);
    no_fp4_e2m1x8_to_half2x4_eo_raw(u1, w[0], w[1], w[2], w[3]);
    t = __hfma2(w[0], yh[4], t);
    t = __hfma2(w[1], yh[5], t);
    t = __hfma2(w[2], yh[6], t);
    return __hfma2(w[3], yh[7], t);
}

// 8-lane warp-shuffle + coalesced half2 store for 16-row GLU epilogue pack (matches fp4_pack_y_eo_sm60<false>).
static __device__ __forceinline__ void fp4_pack_glu16_warp_sm60(
        const float * s16, int lane_id, uint4 * out_yq, float * out_yd, int64_t out_idx) {
    const int k  = lane_id & 7;
    const int g2 = ((k & 2) << 1) | ((k & 4) >> 1);
    const int i0 = (g2 << 1) | (k & 1);
    const float v0 = s16[i0];
    const float v1 = s16[i0 + 2];
    float amax = fmaxf(fabsf(v0), fabsf(v1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    if (lane_id < 8) {
        const float inv_y = (amax > 0.0f) ? (8192.0f / amax) : 0.0f;
        const half2 hk = __float22half2_rn(make_float2(v0 * inv_y, v1 * inv_y));
        reinterpret_cast<half2 *>(out_yq + out_idx * 2)[k] = hk;
        if (lane_id == 0) {
            out_yd[out_idx] = amax * 2.0f;
        }
    }
}

// ---------------------------------------------------------------------------
// Path 1 (N == 1): Coalesced GEMV reading pre-packed Y
// ---------------------------------------------------------------------------
template <bool X_PADDED, bool HAS_GATE, bool FP16_ACC = false>
__launch_bounds__(128, 6)
static __global__ void fp4_gemv_hfma2_sm60(
        const uint8_t * __restrict__ W_ptr,
        const uint8_t * __restrict__ G_ptr,
        const uint4   * __restrict__ y_q,
        const float   * __restrict__ y_d,
        float         * __restrict__ D_ptr,
        const float   * __restrict__ w_scale_ptr,
        const float   * __restrict__ g_scale_ptr,
        int M, int K, int nb01,
        ggml_glu_op glu_op, float glu_limit) {
#if NV130
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    constexpr int ROWS_PER_WARP = (X_PADDED && HAS_GATE) ? 2 : 4;
    const int row0 = (blockIdx.x * 4 + warp_id) * ROWS_PER_WARP;
    if (row0 >= M) return;

    const float ws = w_scale_ptr ? __ldg(w_scale_ptr) : 1.0f;
    const float gs = (HAS_GATE && g_scale_ptr) ? __ldg(g_scale_ptr) : 1.0f;

    if constexpr (X_PADDED && FP16_ACC) {
        const int      sup_lane  = lane_id >> 3;
        const int      k_grp     = lane_id & 7;
        const int      n_sup     = K >> 8;
        const uint32_t perm_sel  = (k_grp & 1) ? 0x4342u : 0x4140u;
        const float    ws_f16    = fp4_safe_ws_f16_sm(ws);
        const float    ws_rem    = (ws / ws_f16) * 4.0f;
        const float    gs_f16    = HAS_GATE ? fp4_safe_ws_f16_sm(gs) : 1.0f;
        const float    gs_rem    = HAS_GATE ? ((gs / gs_f16) * 4.0f) : 1.0f;
        const half2    ws_256_h2 = __float2half2_rn(ws_f16 * 256.0f);
        const half2    gs_256_h2 = __float2half2_rn(gs_f16 * 256.0f);
        const uint32_t u_nb01    = (uint32_t) nb01;
        const uint8_t * w_sup0   = W_ptr + int64_t(row0) * nb01 + sup_lane * sizeof(super_nvfp4_x4);
        const int64_t   g_diff   = HAS_GATE ? (G_ptr - W_ptr) : 0;

        half2 acc_h[ROWS_PER_WARP];
        half2 acc_gh[ROWS_PER_WARP];
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            acc_h[r]  = make_half2(0.0f, 0.0f);
            acc_gh[r] = make_half2(0.0f, 0.0f);
        }

        for (int sup_idx = sup_lane; sup_idx < n_sup; sup_idx += 4) {
            const int sub0 = (sup_idx << 4) + (k_grp << 1);
            half2 yh0[8], yh1[8];
            uint4 * y0_u4 = reinterpret_cast<uint4 *>(yh0);
            uint4 * y1_u4 = reinterpret_cast<uint4 *>(yh1);
            y0_u4[0] = __ldg(&y_q[sub0 * 2 + 0]);
            y0_u4[1] = __ldg(&y_q[sub0 * 2 + 1]);
            y1_u4[0] = __ldg(&y_q[sub0 * 2 + 2]);
            y1_u4[1] = __ldg(&y_q[sub0 * 2 + 3]);
            const float2 dy01 = __ldg(reinterpret_cast<const float2 *>(y_d + sub0));
            const half2  dy_h2 = __float22half2_rn(make_float2(dy01.x * 0.25f, dy01.y * 0.25f));
            const half2  dy0   = __low2half2(dy_h2);
            const half2  dy1   = __high2half2(dy_h2);

            if constexpr (!HAS_GATE && ROWS_PER_WARP == 4) {
                if (row0 + 4 <= M) {
                    uint4    q4_arr[4];
                    uint32_t dp_arr[4];
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const super_nvfp4_x4 * sup = reinterpret_cast<const super_nvfp4_x4 *>(w_sup0 + uint32_t(r) * u_nb01);
                        q4_arr[r] = __ldg(reinterpret_cast<const uint4 *>(sup->qs) + k_grp);
                        dp_arr[r] = __ldg(&sup->d[k_grp >> 1]);
                    }
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const half2 dw01 = fp4_ue4m3x2_to_h2_sel(dp_arr[r], perm_sel, ws_256_h2);
                        const half2 t0 = fp4_dot16_eo_h2(q4_arr[r].x, q4_arr[r].y, yh0);
                        const half2 t1 = fp4_dot16_eo_h2(q4_arr[r].z, q4_arr[r].w, yh1);
                        acc_h[r] = __hfma2(__hmul2(t0, __low2half2(dw01)),  dy0, acc_h[r]);
                        acc_h[r] = __hfma2(__hmul2(t1, __high2half2(dw01)), dy1, acc_h[r]);
                    }
                } else {
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        if (row0 + r < M) {
                            const super_nvfp4_x4 * sup = reinterpret_cast<const super_nvfp4_x4 *>(w_sup0 + uint32_t(r) * u_nb01);
                            const uint4 q4 = __ldg(reinterpret_cast<const uint4 *>(sup->qs) + k_grp);
                            const uint32_t d_pair = __ldg(&sup->d[k_grp >> 1]);
                            const half2 dw01 = fp4_ue4m3x2_to_h2_sel(d_pair, perm_sel, ws_256_h2);
                            const half2 t0 = fp4_dot16_eo_h2(q4.x, q4.y, yh0);
                            const half2 t1 = fp4_dot16_eo_h2(q4.z, q4.w, yh1);
                            acc_h[r] = __hfma2(__hmul2(t0, __low2half2(dw01)),  dy0, acc_h[r]);
                            acc_h[r] = __hfma2(__hmul2(t1, __high2half2(dw01)), dy1, acc_h[r]);
                        }
                    }
                }
            } else {
                #pragma unroll
                for (int r = 0; r < ROWS_PER_WARP; ++r) {
                    if (row0 + r < M) {
                        const uint8_t * pA = w_sup0 + uint32_t(r) * u_nb01;
                        const super_nvfp4_x4 * sup = reinterpret_cast<const super_nvfp4_x4 *>(pA);
                        const uint4 q4 = __ldg(reinterpret_cast<const uint4 *>(sup->qs) + k_grp);
                        const uint32_t d_pair = __ldg(&sup->d[k_grp >> 1]);
                        const half2 dw01 = fp4_ue4m3x2_to_h2_sel(d_pair, perm_sel, ws_256_h2);
                        const half2 t0 = fp4_dot16_eo_h2(q4.x, q4.y, yh0);
                        const half2 t1 = fp4_dot16_eo_h2(q4.z, q4.w, yh1);
                        acc_h[r] = __hfma2(__hmul2(t0, __low2half2(dw01)),  dy0, acc_h[r]);
                        acc_h[r] = __hfma2(__hmul2(t1, __high2half2(dw01)), dy1, acc_h[r]);
                        if constexpr (HAS_GATE) {
                            const super_nvfp4_x4 * gsup = reinterpret_cast<const super_nvfp4_x4 *>(pA + g_diff);
                            const uint4 gq4 = __ldg(reinterpret_cast<const uint4 *>(gsup->qs) + k_grp);
                            const uint32_t gd_pair = __ldg(&gsup->d[k_grp >> 1]);
                            const half2 dg01 = fp4_ue4m3x2_to_h2_sel(gd_pair, perm_sel, gs_256_h2);
                            const half2 gt0 = fp4_dot16_eo_h2(gq4.x, gq4.y, yh0);
                            const half2 gt1 = fp4_dot16_eo_h2(gq4.z, gq4.w, yh1);
                            acc_gh[r] = __hfma2(__hmul2(gt0, __low2half2(dg01)),  dy0, acc_gh[r]);
                            acc_gh[r] = __hfma2(__hmul2(gt1, __high2half2(dg01)), dy1, acc_gh[r]);
                        }
                    }
                }
            }
            w_sup0 += 4 * sizeof(super_nvfp4_x4);
        }

        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            float v = warp_reduce_sum<32>(__low2float(acc_h[r]) + __high2float(acc_h[r]));
            float gv = 0.0f;
            if constexpr (HAS_GATE) {
                gv = warp_reduce_sum<32>(__low2float(acc_gh[r]) + __high2float(acc_gh[r]));
            }
            if (lane_id == 0 && row0 + r < M) {
                float val = v * ws_rem;
                if constexpr (HAS_GATE) {
                    val = fp4_apply_glu(val, gv * gs_rem, glu_op, glu_limit);
                }
                D_ptr[row0 + r] = val;
            }
        }
        return;
    }

    float acc[ROWS_PER_WARP]   = {0.0f};
    float acc_g[ROWS_PER_WARP] = {0.0f};

    if constexpr (X_PADDED) {
        const int      sup_lane = lane_id >> 3; // 0..3
        const int      k_grp    = lane_id & 7;  // 0..7 (each reads 16 bytes = 2 sub-blocks)
        const int      n_sup    = K >> 8;
        const uint32_t perm_sel = (k_grp & 1) ? 0x4342u : 0x4140u;
        const half2    c256_h2  = make_half2(256.0f, 256.0f);
        const uint32_t u_nb01   = (uint32_t) nb01;
        const uint8_t * w_sup0  = W_ptr + int64_t(row0) * nb01 + sup_lane * sizeof(super_nvfp4_x4);
        const int64_t   g_diff  = HAS_GATE ? (G_ptr - W_ptr) : 0;

        for (int sup_idx = sup_lane; sup_idx < n_sup; sup_idx += 4) {
            const int sub0 = (sup_idx << 4) + (k_grp << 1);
            half2 yh0[8], yh1[8];
            uint4 * y0_u4 = reinterpret_cast<uint4 *>(yh0);
            uint4 * y1_u4 = reinterpret_cast<uint4 *>(yh1);
            y0_u4[0] = __ldg(&y_q[sub0 * 2 + 0]);
            y0_u4[1] = __ldg(&y_q[sub0 * 2 + 1]);
            y1_u4[0] = __ldg(&y_q[sub0 * 2 + 2]);
            y1_u4[1] = __ldg(&y_q[sub0 * 2 + 3]);
            const float2 dy01 = __ldg(reinterpret_cast<const float2 *>(y_d + sub0));

            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                if (row0 + r < M) {
                    const uint8_t * pA = w_sup0 + uint32_t(r) * u_nb01;
                    const super_nvfp4_x4 * sup = reinterpret_cast<const super_nvfp4_x4 *>(pA);
                    const uint4 q4 = __ldg(reinterpret_cast<const uint4 *>(sup->qs) + k_grp);
                    const uint32_t d_pair = __ldg(&sup->d[k_grp >> 1]);
                    const half2 dw01 = fp4_ue4m3x2_to_h2_sel(d_pair, perm_sel, c256_h2);
                    const half2 t0 = fp4_dot16_eo_h2(q4.x, q4.y, yh0);
                    const half2 t1 = fp4_dot16_eo_h2(q4.z, q4.w, yh1);
                    acc[r] += (__low2float(t0) + __high2float(t0)) * (__low2float(dw01) * dy01.x)
                            + (__low2float(t1) + __high2float(t1)) * (__high2float(dw01) * dy01.y);
                    if constexpr (HAS_GATE) {
                        const super_nvfp4_x4 * gsup = reinterpret_cast<const super_nvfp4_x4 *>(pA + g_diff);
                        const uint4 gq4 = __ldg(reinterpret_cast<const uint4 *>(gsup->qs) + k_grp);
                        const uint32_t gd_pair = __ldg(&gsup->d[k_grp >> 1]);
                        const half2 dg01 = fp4_ue4m3x2_to_h2_sel(gd_pair, perm_sel, c256_h2);
                        const half2 gt0 = fp4_dot16_eo_h2(gq4.x, gq4.y, yh0);
                        const half2 gt1 = fp4_dot16_eo_h2(gq4.z, gq4.w, yh1);
                        acc_g[r] += (__low2float(gt0) + __high2float(gt0)) * (__low2float(dg01) * dy01.x)
                                  + (__low2float(gt1) + __high2float(gt1)) * (__high2float(dg01) * dy01.y);
                    }
                }
            }
            w_sup0 += 4 * sizeof(super_nvfp4_x4);
        }
    } else {
        const int n_sub = K >> 4;
        for (int sub_idx = lane_id; sub_idx < n_sub; sub_idx += 32) {
            half2 yh[8];
            uint4 * y_u4 = reinterpret_cast<uint4 *>(yh);
            y_u4[0] = __ldg(&y_q[sub_idx * 2 + 0]);
            y_u4[1] = __ldg(&y_q[sub_idx * 2 + 1]);
            const float dy = __ldg(&y_d[sub_idx]);

            const int blk_idx = sub_idx >> 2;
            const int sub_in_blk = sub_idx & 3;

            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                const int row = row0 + r;
                if (row < M) {
                    const block_nvfp4 * blk = reinterpret_cast<const block_nvfp4 *>(W_ptr + int64_t(row) * nb01) + blk_idx;
                    const float dw = no_fp4_ue4m3_to_float(__ldg(&blk->d[sub_in_blk]));
                    const uint32_t u0 = __ldg(reinterpret_cast<const uint32_t *>(blk->qs + sub_in_blk * 8 + 0));
                    const uint32_t u1 = __ldg(reinterpret_cast<const uint32_t *>(blk->qs + sub_in_blk * 8 + 4));
                    acc[r] += fp4_dot16_eo(u0, u1, yh) * (dw * dy);
                    if constexpr (HAS_GATE) {
                        const block_nvfp4 * gblk = reinterpret_cast<const block_nvfp4 *>(G_ptr + int64_t(row) * nb01) + blk_idx;
                        const float dg = no_fp4_ue4m3_to_float(__ldg(&gblk->d[sub_in_blk]));
                        const uint32_t gu0 = __ldg(reinterpret_cast<const uint32_t *>(gblk->qs + sub_in_blk * 8 + 0));
                        const uint32_t gu1 = __ldg(reinterpret_cast<const uint32_t *>(gblk->qs + sub_in_blk * 8 + 4));
                        acc_g[r] += fp4_dot16_eo(gu0, gu1, yh) * (dg * dy);
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        acc[r] = warp_reduce_sum<32>(acc[r]);
        if constexpr (HAS_GATE) {
            acc_g[r] = warp_reduce_sum<32>(acc_g[r]);
        }
        if (lane_id == 0 && row0 + r < M) {
            float val = acc[r] * ws;
            if constexpr (HAS_GATE) {
                val = fp4_apply_glu(val, acc_g[r] * gs, glu_op, glu_limit);
            }
            D_ptr[row0 + r] = val;
        }
    }
#else
    GGML_UNUSED_VARS(W_ptr, G_ptr, y_q, y_d, D_ptr, w_scale_ptr, g_scale_ptr, M, K, nb01, glu_op, glu_limit);
#endif
}

// Fused N=1 X_PADDED HAS_GATE NVFP4 GEMV + NVFP4 y_eo epilogue pack (16 rows/CTA = 1 sub-block).
// Eliminates the standalone fp4_pack_y_eo_sm60 launch between ffn_gate+up and ffn_down on NV130.
__launch_bounds__(256, 2)
static __global__ void fp4_gemv_gate_pack_hfma2_sm60(
        const uint8_t * __restrict__ W_ptr,
        const uint8_t * __restrict__ G_ptr,
        const uint4   * __restrict__ y_q,
        const float   * __restrict__ y_d,
        float         * __restrict__ D_ptr,
        uint4         * __restrict__ out_yq,
        float         * __restrict__ out_yd,
        const float   * __restrict__ w_scale_ptr,
        const float   * __restrict__ g_scale_ptr,
        int M, int K, int nb01,
        ggml_glu_op glu_op, float glu_limit) {
#if NV130
    const int warp_id = threadIdx.x >> 5; // 0..7 (8 warps * 2 rows = 16 rows/CTA)
    const int lane_id = threadIdx.x & 31;
    const int row0    = blockIdx.x * 16 + warp_id * 2;
    if (blockIdx.x * 16 >= M) return;

    const float ws        = w_scale_ptr ? __ldg(w_scale_ptr) : 1.0f;
    const float ws_f16    = fp4_safe_ws_f16_sm(ws);
    const float ws_rem    = (ws / ws_f16) * 4.0f;
    const float gs        = g_scale_ptr ? __ldg(g_scale_ptr) : 1.0f;
    const float gs_f16    = fp4_safe_ws_f16_sm(gs);
    const float gs_rem    = (gs / gs_f16) * 4.0f;
    const half2 ws_256_h2 = __float2half2_rn(ws_f16 * 256.0f);
    const half2 gs_256_h2 = __float2half2_rn(gs_f16 * 256.0f);

    half2 acc_h[2]  = {make_half2(0.0f, 0.0f), make_half2(0.0f, 0.0f)};
    half2 acc_gh[2] = {make_half2(0.0f, 0.0f), make_half2(0.0f, 0.0f)};

    const int      sup_lane = lane_id >> 3;
    const int      k_grp    = lane_id & 7;
    const int      n_sup    = K >> 8;
    const uint32_t perm_sel = (k_grp & 1) ? 0x4342u : 0x4140u;
    const uint32_t u_nb01   = (uint32_t) nb01;
    const uint8_t * w_sup0  = W_ptr + int64_t(row0) * nb01 + sup_lane * sizeof(super_nvfp4_x4);
    const int64_t   g_diff  = G_ptr - W_ptr;

    for (int sup_idx = sup_lane; sup_idx < n_sup; sup_idx += 4) {
        const int sub0 = (sup_idx << 4) + (k_grp << 1);
        half2 yh0[8], yh1[8];
        uint4 * y0_u4 = reinterpret_cast<uint4 *>(yh0);
        uint4 * y1_u4 = reinterpret_cast<uint4 *>(yh1);
        y0_u4[0] = __ldg(&y_q[sub0 * 2 + 0]);
        y0_u4[1] = __ldg(&y_q[sub0 * 2 + 1]);
        y1_u4[0] = __ldg(&y_q[sub0 * 2 + 2]);
        y1_u4[1] = __ldg(&y_q[sub0 * 2 + 3]);
        const float2 dy01  = __ldg(reinterpret_cast<const float2 *>(y_d + sub0));
        const half2  dy_h2 = __float22half2_rn(make_float2(dy01.x * 0.25f, dy01.y * 0.25f));
        const half2  dy0   = __low2half2(dy_h2);
        const half2  dy1   = __high2half2(dy_h2);

        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const uint8_t * pA = w_sup0 + uint32_t(r) * u_nb01;
            const super_nvfp4_x4 * sup = reinterpret_cast<const super_nvfp4_x4 *>(pA);
            const super_nvfp4_x4 * gsup = reinterpret_cast<const super_nvfp4_x4 *>(pA + g_diff);
            const uint4 q4 = __ldg(reinterpret_cast<const uint4 *>(sup->qs) + k_grp);
            const uint32_t d_pair = __ldg(&sup->d[k_grp >> 1]);
            const uint4 gq4 = __ldg(reinterpret_cast<const uint4 *>(gsup->qs) + k_grp);
            const uint32_t gd_pair = __ldg(&gsup->d[k_grp >> 1]);

            const half2 dw01 = fp4_ue4m3x2_to_h2_sel(d_pair, perm_sel, ws_256_h2);
            const half2 dg01 = fp4_ue4m3x2_to_h2_sel(gd_pair, perm_sel, gs_256_h2);
            const half2 t0   = fp4_dot16_eo_h2(q4.x, q4.y, yh0);
            const half2 t1   = fp4_dot16_eo_h2(q4.z, q4.w, yh1);
            const half2 gt0  = fp4_dot16_eo_h2(gq4.x, gq4.y, yh0);
            const half2 gt1  = fp4_dot16_eo_h2(gq4.z, gq4.w, yh1);
            acc_h[r]  = __hfma2(__hmul2(t0,  __low2half2(dw01)),  dy0, acc_h[r]);
            acc_h[r]  = __hfma2(__hmul2(t1,  __high2half2(dw01)), dy1, acc_h[r]);
            acc_gh[r] = __hfma2(__hmul2(gt0, __low2half2(dg01)),  dy0, acc_gh[r]);
            acc_gh[r] = __hfma2(__hmul2(gt1, __high2half2(dg01)), dy1, acc_gh[r]);
        }
        w_sup0 += 4 * sizeof(super_nvfp4_x4);
    }

    __shared__ float s_out[16];
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        const float v  = warp_reduce_sum<32>(__low2float(acc_h[r])  + __high2float(acc_h[r]));
        const float gv = warp_reduce_sum<32>(__low2float(acc_gh[r]) + __high2float(acc_gh[r]));
        if (lane_id == 0) {
            const float val = fp4_apply_glu(v * ws_rem, gv * gs_rem, glu_op, glu_limit);
            D_ptr[row0 + r] = val;
            s_out[warp_id * 2 + r] = val;
        }
    }
    __syncthreads();

    if (warp_id == 0) {
        fp4_pack_glu16_warp_sm60(s_out, lane_id, out_yq, out_yd, blockIdx.x);
    }
#else
    GGML_UNUSED_VARS(W_ptr, G_ptr, y_q, y_d, D_ptr, out_yq, out_yd, w_scale_ptr, g_scale_ptr, M, K, nb01, glu_op, glu_limit);
#endif
}

struct fp4_glu_pack_cache_entry {
    uint4 * yq = nullptr;
    float * yd = nullptr;
    const ggml_tensor * node = nullptr;
    const void        * data = nullptr;
    size_t max_sub = 0;
};
static fp4_glu_pack_cache_entry s_fp4_glu_cache[GGML_CUDA_MAX_DEVICES];

static fp4_glu_pack_cache_entry & fp4_get_glu_cache(int device, size_t need_sub) {
    auto & c = s_fp4_glu_cache[device];
    if (need_sub > c.max_sub) {
        if (c.yq) CUDA_CHECK(cudaFree(c.yq));
        if (c.yd) CUDA_CHECK(cudaFree(c.yd));
        size_t cap = std::max<size_t>(need_sub, 2048);
        CUDA_CHECK(cudaMalloc(&c.yq, cap * 2 * sizeof(uint4)));
        CUDA_CHECK(cudaMalloc(&c.yd, cap * sizeof(float)));
        c.max_sub = cap;
    }
    return c;
}

// Self-resetting Split-K=2 NVFP4 GEMV on NV130 for severely under-filled grids (grid_x <= 224 on 56 SMs).
__launch_bounds__(128, 6)
static __global__ void fp4_gemv_splitk2_hfma2_sm60(
        const uint8_t * __restrict__ W_ptr,
        const uint4   * __restrict__ y_q,
        const float   * __restrict__ y_d,
        float         * __restrict__ D_ptr,
        float         * __restrict__ partial_ptr,
        unsigned int  * __restrict__ flags_ptr,
        const float   * __restrict__ w_scale_ptr,
        int M, int K, int nb01) {
#if NV130
    const int warp_id     = threadIdx.x >> 5;
    const int lane_id     = threadIdx.x & 31;
    const int global_warp = blockIdx.x * 4 + warp_id;
    const int row0        = global_warp * 4;
    if (row0 >= M) return;

    const int      sup_lane = lane_id >> 3;
    const int      k_grp    = lane_id & 7;
    const int      n_sup    = K >> 8;
    const int      sk       = blockIdx.y;
    const uint32_t perm_sel = (k_grp & 1) ? 0x4342u : 0x4140u;
    const uint32_t u_nb01   = (uint32_t) nb01;
    const uint8_t * w_sup0  = W_ptr + int64_t(row0) * nb01 + (sk * 4 + sup_lane) * sizeof(super_nvfp4_x4);
    const half2    c256_h2  = make_half2(256.0f, 256.0f);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int sup_idx = sk * 4 + sup_lane; sup_idx < n_sup; sup_idx += 8) {
        const int sub0 = (sup_idx << 4) + (k_grp << 1);
        half2 yh0[8], yh1[8];
        uint4 * y0_u4 = reinterpret_cast<uint4 *>(yh0);
        uint4 * y1_u4 = reinterpret_cast<uint4 *>(yh1);
        y0_u4[0] = __ldg(&y_q[sub0 * 2 + 0]);
        y0_u4[1] = __ldg(&y_q[sub0 * 2 + 1]);
        y1_u4[0] = __ldg(&y_q[sub0 * 2 + 2]);
        y1_u4[1] = __ldg(&y_q[sub0 * 2 + 3]);
        const float2 dy01 = __ldg(reinterpret_cast<const float2 *>(y_d + sub0));

        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (row0 + r < M) {
                const super_nvfp4_x4 * sup = reinterpret_cast<const super_nvfp4_x4 *>(w_sup0 + uint32_t(r) * u_nb01);
                const uint4 q4 = __ldg(reinterpret_cast<const uint4 *>(sup->qs) + k_grp);
                const uint32_t d_pair = __ldg(&sup->d[k_grp >> 1]);
                const half2 dw01 = fp4_ue4m3x2_to_h2_sel(d_pair, perm_sel, c256_h2);
                const half2 t0   = fp4_dot16_eo_h2(q4.x, q4.y, yh0);
                const half2 t1   = fp4_dot16_eo_h2(q4.z, q4.w, yh1);
                acc[r] += (__low2float(t0) + __high2float(t0)) * (__low2float(dw01)  * dy01.x)
                        + (__low2float(t1) + __high2float(t1)) * (__high2float(dw01) * dy01.y);
            }
        }
        w_sup0 += 8 * sizeof(super_nvfp4_x4);
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) acc[r] = warp_reduce_sum<32>(acc[r]);

    if (lane_id == 0) {
        float * my_p = partial_ptr + int64_t(sk) * M + row0;
        #pragma unroll
        for (int r = 0; r < 4; ++r) if (row0 + r < M) my_p[r] = acc[r];
        __threadfence();
        if (atomicInc(&flags_ptr[global_warp], 1u) == 1u) {
            const float ws = w_scale_ptr ? __ldg(w_scale_ptr) : 1.0f;
            const float * oth = partial_ptr + int64_t(1 - sk) * M + row0;
            #pragma unroll
            for (int r = 0; r < 4; ++r) if (row0 + r < M) D_ptr[row0 + r] = (acc[r] + __ldcg(&oth[r])) * ws;
        }
    }
#else
    GGML_UNUSED_VARS(W_ptr, y_q, y_d, D_ptr, partial_ptr, flags_ptr, w_scale_ptr, M, K, nb01);
#endif
}

static unsigned int * fp4_get_splitk_flags(int device, int n_warps, cudaStream_t stream) {
    static unsigned int * s_flags[GGML_CUDA_MAX_DEVICES] = {};
    static int            s_cap  [GGML_CUDA_MAX_DEVICES] = {};
    if (n_warps > s_cap[device]) {
        if (s_flags[device]) CUDA_CHECK(cudaFree(s_flags[device]));
        int cap = std::max(n_warps, 2048);
        CUDA_CHECK(cudaMalloc(&s_flags[device], (size_t) cap * sizeof(unsigned int)));
        CUDA_CHECK(cudaMemsetAsync(s_flags[device], 0, (size_t) cap * sizeof(unsigned int), stream));
        s_cap[device] = cap;
    }
    return s_flags[device];
}

// ---------------------------------------------------------------------------
// Path 2 (N = 2..8): SMEM-Staged Y + Plain Global 128B Weight Stream HFMA2 GEMM
// ---------------------------------------------------------------------------
template <int BN, bool X_PADDED, bool HAS_GATE, bool SPLIT_K>
__launch_bounds__(128, (BN <= 4) ? 6 : 3)
static __global__ void fp4_gemm_smem_y_sm60(
        const uint8_t * __restrict__ W_ptr,
        const uint8_t * __restrict__ G_ptr,
        const uint4   * __restrict__ y_q,
        const float   * __restrict__ y_d,
        float         * __restrict__ D_ptr,
        const float   * __restrict__ w_scale_ptr,
        const float   * __restrict__ g_scale_ptr,
        int M, int N, int K, int nb01, int ldc,
        ggml_glu_op glu_op, float glu_limit, int split_k) {
#if NV130
    constexpr int ROWS_PER_WARP = (HAS_GATE || BN == 8) ? 2 : 4;
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int row0    = (blockIdx.x * 4 + warp_id) * ROWS_PER_WARP;

    const int sk          = SPLIT_K ? blockIdx.z : 0;
    const int n_sub       = K >> 4;
    const int n_sup       = K >> 8;
    const int total_steps = (n_sub + 63) >> 6;
    const int s0          = SPLIT_K ? ((total_steps * sk) / split_k) : 0;
    const int s1          = SPLIT_K ? ((total_steps * (sk + 1)) / split_k) : total_steps;

    __shared__ uint4  sY0a[BN][32];
    __shared__ uint4  sY0b[BN][32];
    __shared__ uint4  sY1a[BN][32];
    __shared__ uint4  sY1b[BN][32];
    __shared__ float2 sYd[BN][32];

    float acc[ROWS_PER_WARP][BN]   = {{0.0f}};
    float acc_g[ROWS_PER_WARP][BN] = {{0.0f}};

    for (int step = s0; step < s1; ++step) {
        for (int idx = threadIdx.x; idx < BN * 32; idx += 128) {
            const int j      = idx >> 5;
            const int p      = idx & 31;
            const int g_sub0 = (step << 6) + (p << 1);
            if (j < N && g_sub0 < n_sub) {
                const int64_t y_idx = int64_t(j) * n_sub + g_sub0;
                sY0a[j][p] = __ldg(&y_q[y_idx * 2 + 0]);
                sY0b[j][p] = __ldg(&y_q[y_idx * 2 + 1]);
                sY1a[j][p] = __ldg(&y_q[(y_idx + 1) * 2 + 0]);
                sY1b[j][p] = __ldg(&y_q[(y_idx + 1) * 2 + 1]);
                sYd[j][p]  = __ldg(reinterpret_cast<const float2 *>(&y_d[y_idx]));
            } else {
                const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
                sY0a[j][p] = z4;
                sY0b[j][p] = z4;
                sY1a[j][p] = z4;
                sY1b[j][p] = z4;
                sYd[j][p]  = make_float2(0.0f, 0.0f);
            }
        }
        __syncthreads();

        const int sup_lane = lane_id >> 3;
        const int k_grp    = lane_id & 7;
        const int sup_idx  = (step << 2) + sup_lane;
        const int g_sub0   = (step << 6) + (lane_id << 1);

        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            const int row = row0 + r;
            if (row < M && (X_PADDED ? (sup_idx < n_sup) : (g_sub0 < n_sub))) {
                uint32_t u0 = 0, u1 = 0, u2 = 0, u3 = 0;
                float dw0 = 0.0f, dw1 = 0.0f;
                if constexpr (X_PADDED) {
                    const super_nvfp4_x4 * sup = reinterpret_cast<const super_nvfp4_x4 *>(W_ptr + int64_t(row) * nb01) + sup_idx;
                    const uint4 q4 = __ldg(reinterpret_cast<const uint4 *>(sup->qs) + k_grp);
                    u0 = q4.x; u1 = q4.y; u2 = q4.z; u3 = q4.w;
                    const uint32_t d_pair = __ldg(&sup->d[k_grp >> 1]);
                    const uint32_t d16 = (k_grp & 1) ? (d_pair >> 16) : d_pair;
                    dw0 = no_fp4_ue4m3_to_float(d16 & 0xFFu);
                    dw1 = no_fp4_ue4m3_to_float((d16 >> 8) & 0xFFu);
                } else {
                    const block_nvfp4 * blk = reinterpret_cast<const block_nvfp4 *>(W_ptr + int64_t(row) * nb01) + (g_sub0 >> 2);
                    const int sub_in_blk = g_sub0 & 2;
                    dw0 = no_fp4_ue4m3_to_float(__ldg(&blk->d[sub_in_blk + 0]));
                    dw1 = no_fp4_ue4m3_to_float(__ldg(&blk->d[sub_in_blk + 1]));
                    u0  = __ldg(reinterpret_cast<const uint32_t *>(blk->qs + (sub_in_blk + 0) * 8 + 0));
                    u1  = __ldg(reinterpret_cast<const uint32_t *>(blk->qs + (sub_in_blk + 0) * 8 + 4));
                    u2  = __ldg(reinterpret_cast<const uint32_t *>(blk->qs + (sub_in_blk + 1) * 8 + 0));
                    u3  = __ldg(reinterpret_cast<const uint32_t *>(blk->qs + (sub_in_blk + 1) * 8 + 4));
                }
                half2 w_eo[8];
                fp4_unpack16_eo(u0, u1, w_eo);
                fp4_dot16_multi_sy<BN>(w_eo, sY0a, sY0b, sYd, false, dw0, lane_id, acc[r]);
                fp4_unpack16_eo(u2, u3, w_eo);
                fp4_dot16_multi_sy<BN>(w_eo, sY1a, sY1b, sYd, true,  dw1, lane_id, acc[r]);

                if constexpr (HAS_GATE) {
                    uint32_t gu0 = 0, gu1 = 0, gu2 = 0, gu3 = 0;
                    float dg0 = 0.0f, dg1 = 0.0f;
                    if constexpr (X_PADDED) {
                        const super_nvfp4_x4 * gsup = reinterpret_cast<const super_nvfp4_x4 *>(G_ptr + int64_t(row) * nb01) + sup_idx;
                        const uint4 gq4 = __ldg(reinterpret_cast<const uint4 *>(gsup->qs) + k_grp);
                        gu0 = gq4.x; gu1 = gq4.y; gu2 = gq4.z; gu3 = gq4.w;
                        const uint32_t gd_pair = __ldg(&gsup->d[k_grp >> 1]);
                        const uint32_t gd16 = (k_grp & 1) ? (gd_pair >> 16) : gd_pair;
                        dg0 = no_fp4_ue4m3_to_float(gd16 & 0xFFu);
                        dg1 = no_fp4_ue4m3_to_float((gd16 >> 8) & 0xFFu);
                    } else {
                        const block_nvfp4 * gblk = reinterpret_cast<const block_nvfp4 *>(G_ptr + int64_t(row) * nb01) + (g_sub0 >> 2);
                        const int sub_in_blk = g_sub0 & 2;
                        dg0 = no_fp4_ue4m3_to_float(__ldg(&gblk->d[sub_in_blk + 0]));
                        dg1 = no_fp4_ue4m3_to_float(__ldg(&gblk->d[sub_in_blk + 1]));
                        gu0 = __ldg(reinterpret_cast<const uint32_t *>(gblk->qs + (sub_in_blk + 0) * 8 + 0));
                        gu1 = __ldg(reinterpret_cast<const uint32_t *>(gblk->qs + (sub_in_blk + 0) * 8 + 4));
                        gu2 = __ldg(reinterpret_cast<const uint32_t *>(gblk->qs + (sub_in_blk + 1) * 8 + 0));
                        gu3 = __ldg(reinterpret_cast<const uint32_t *>(gblk->qs + (sub_in_blk + 1) * 8 + 4));
                    }
                    fp4_unpack16_eo(gu0, gu1, w_eo);
                    fp4_dot16_multi_sy<BN>(w_eo, sY0a, sY0b, sYd, false, dg0, lane_id, acc_g[r]);
                    fp4_unpack16_eo(gu2, gu3, w_eo);
                    fp4_dot16_multi_sy<BN>(w_eo, sY1a, sY1b, sYd, true,  dg1, lane_id, acc_g[r]);
                }
            }
        }
        __syncthreads();
    }

    const float ws = w_scale_ptr ? __ldg(w_scale_ptr) : 1.0f;
    const float gs = (HAS_GATE && g_scale_ptr) ? __ldg(g_scale_ptr) : 1.0f;

    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        if constexpr (BN == 2) {
            const float v  = warp_reduce_sum2(acc[r][0], acc[r][1], lane_id);
            const float gv = HAS_GATE ? warp_reduce_sum2(acc_g[r][0], acc_g[r][1], lane_id) : 0.0f;
            if (lane_id < 2 && row0 + r < M && lane_id < N) {
                float val = v * ws;
                if constexpr (HAS_GATE) val = fp4_apply_glu(val, gv * gs, glu_op, glu_limit);
                if constexpr (SPLIT_K) {
                    if (s0 < s1) atomicAdd(&D_ptr[int64_t(lane_id) * ldc + row0 + r], val);
                } else {
                    D_ptr[int64_t(lane_id) * ldc + row0 + r] = val;
                }
            }
        } else {
            #pragma unroll
            for (int jb = 0; jb < BN; jb += 4) {
                const float v  = warp_reduce_sum4(acc[r][jb + 0], acc[r][jb + 1], acc[r][jb + 2], acc[r][jb + 3], lane_id);
                const float gv = HAS_GATE ? warp_reduce_sum4(acc_g[r][jb + 0], acc_g[r][jb + 1], acc_g[r][jb + 2], acc_g[r][jb + 3], lane_id) : 0.0f;
                const int j = jb + lane_id;
                if (lane_id < 4 && row0 + r < M && j < N) {
                    float val = v * ws;
                    if constexpr (HAS_GATE) val = fp4_apply_glu(val, gv * gs, glu_op, glu_limit);
                    if constexpr (SPLIT_K) {
                        if (s0 < s1) atomicAdd(&D_ptr[int64_t(j) * ldc + row0 + r], val);
                    } else {
                        D_ptr[int64_t(j) * ldc + row0 + r] = val;
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(W_ptr, G_ptr, y_q, y_d, D_ptr, w_scale_ptr, g_scale_ptr, M, N, K, nb01, ldc, glu_op, glu_limit, split_k);
#endif
}

// ---------------------------------------------------------------------------
// Path 2-fast (N = 2..8, X_PADDED, allow_fp16_acc):
// 8-warp (256-thr) paired-row SMEM Y reuse + half2 post-dot scale accumulation.
// Zero-XMAD incremental row/Y pointers, branchless SWAR 2xUE4M3->half2 scale unpack,
// conflict-free SMEM Y store, aliased s_glu_out, 8-lane warp-shuffle PACK_GLU,
// and optional fire-and-forget RED.E.ADD.F32 Split-K.
// ---------------------------------------------------------------------------
template <int BN, int RPW, bool HAS_GATE, int PF_MODE, bool PACK_GLU = false, bool SPLIT_K = false, bool NO_YD = false, bool FAST_SWIGLU = false>
__launch_bounds__(256, (BN <= 4 || (!HAS_GATE && BN <= 5) || (HAS_GATE && RPW == 1 && BN <= 5)) ? 4 : 2)
static __global__ void fp4_gemm_pair_h2_sm60(
        const uint8_t * __restrict__ W_ptr,
        const uint8_t * __restrict__ G_ptr,
        const uint4   * __restrict__ y_q,
        const float   * __restrict__ y_d,
        float         * __restrict__ D_ptr,
        uint4         * __restrict__ out_yq,
        float         * __restrict__ out_yd,
        const float   * __restrict__ w_scale_ptr,
        const float   * __restrict__ g_scale_ptr,
        int M, int N, int K, int nb01, int ldc,
        ggml_glu_op glu_op, float glu_limit, int split_k = 1) {
#if NV130
    static_assert(!PACK_GLU || (8 * RPW == 16 && BN <= 8 && !SPLIT_K), "PACK_GLU requires 16 rows/CTA, BN <= 8, !SPLIT_K");
    constexpr bool SINGLE_SB    = (BN > 8);
    constexpr bool DB_Y         = (NO_YD && !SINGLE_SB && BN <= 4);
    constexpr int BLOCK_THREADS = 256;
    constexpr int Y_ITERS       = SINGLE_SB
        ? ((BN * 32 + BLOCK_THREADS - 1) / BLOCK_THREADS)
        : ((BN * 64 + BLOCK_THREADS - 1) / BLOCK_THREADS);
    constexpr int PAIRS         = HAS_GATE ? RPW : (RPW / 2);

    const int warp_id     = threadIdx.x >> 5;
    const int lane_id     = threadIdx.x & 31;
    const int row0        = (blockIdx.x * 8 + warp_id) * RPW;
    const int sk          = SPLIT_K ? blockIdx.z : 0;
    const int n_sub       = K >> 4;
    const int n_sup       = K >> 8;
    const int total_steps = (n_sub + 63) >> 6;
    const int s0          = SPLIT_K ? ((total_steps * sk) / split_k) : 0;
    const int s1          = SPLIT_K ? ((total_steps * (sk + 1)) / split_k) : total_steps;

    // Unified sY[buf][ab][sb][j][p]: ab=0 -> Ya, ab=1 -> Yb (fixed +0x1000 offset for BN=4).
    __shared__ uint4 sY[DB_Y ? 2 : 1][2][SINGLE_SB ? 1 : 2][BN][32];
    __shared__ half2 sYd[NO_YD ? 1 : (SINGLE_SB ? 1 : 2)][NO_YD ? 1 : BN][NO_YD ? 1 : 32];

    half2 acc[RPW][BN];
    half2 acc_g[RPW][BN];
    #pragma unroll
    for (int r = 0; r < RPW; ++r) {
        #pragma unroll
        for (int j = 0; j < BN; ++j) {
            acc[r][j]   = make_half2(0.0f, 0.0f);
            acc_g[r][j] = make_half2(0.0f, 0.0f);
        }
    }

    const float ws_0      = w_scale_ptr ? __ldg(w_scale_ptr) : 1.0f;
    const float ws_f16_0  = fp4_safe_ws_f16_sm(ws_0);
    const float gs_0      = (HAS_GATE && g_scale_ptr) ? __ldg(g_scale_ptr) : 1.0f;
    const float gs_f16_0  = HAS_GATE ? fp4_safe_ws_f16_sm(gs_0) : ws_f16_0;
    const half2 wsg_256   = __floats2half2_rn(ws_f16_0 * 256.0f, gs_f16_0 * 256.0f);

    const int      sup_lane = lane_id >> 3;
    const int      k_grp    = lane_id & 7;
    const uint32_t perm_sel = (k_grp & 1) ? 0x4342u : 0x4140u;

    const uint32_t  u_nb01 = (uint32_t) nb01;
    const uint8_t * w_sup0 = W_ptr + int64_t(row0) * nb01 + ((s0 << 2) + sup_lane) * sizeof(super_nvfp4_x4);
    const int64_t   g_diff = HAS_GATE ? (G_ptr - W_ptr) : 0;

    int y_idx_it[Y_ITERS];
    #pragma unroll
    for (int it = 0; it < Y_ITERS; ++it) {
        const int idx = threadIdx.x + it * BLOCK_THREADS;
        if constexpr (SINGLE_SB) {
            const int j   = idx >> 5;
            const int p   = idx & 31;
            const int s64 = p << 1;
            y_idx_it[it]  = j * n_sub + (s0 << 6) + s64;
        } else {
            const int j   = idx >> 6;
            const int sb  = (idx >> 5) & 1;
            const int p   = idx & 31;
            const int s64 = (p << 1) | sb;
            y_idx_it[it]  = j * n_sub + (s0 << 6) + s64;
        }
    }

    auto load_y_full = [&](int buf, int st_step) {
        const int step_sub0 = st_step << 6;
        #pragma unroll
        for (int it = 0; it < Y_ITERS; ++it) {
            const int idx = threadIdx.x + it * BLOCK_THREADS;
            if (((BN * 64) % BLOCK_THREADS == 0) || idx < BN * 64) {
                const int j     = idx >> 6;
                const int sb    = (idx >> 5) & 1;
                const int p     = idx & 31;
                const int s64   = (p << 1) | sb;
                const int y_idx = y_idx_it[it];
                if (j < N && (step_sub0 + s64) < n_sub) {
                    sY[buf][0][sb][j][p] = __ldg(&y_q[y_idx * 2 + 0]);
                    sY[buf][1][sb][j][p] = __ldg(&y_q[y_idx * 2 + 1]);
                    if constexpr (!NO_YD) {
                        sYd[sb][j][p] = __float2half2_rn(__ldg(&y_d[y_idx]) * 0.25f);
                    }
                } else {
                    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
                    sY[buf][0][sb][j][p] = z4;
                    sY[buf][1][sb][j][p] = z4;
                    if constexpr (!NO_YD) {
                        sYd[sb][j][p] = make_half2(0.0f, 0.0f);
                    }
                }
                y_idx_it[it] = y_idx + 64;
            }
        }
    };

    auto load_pair_at = [&](int p_idx, bool valid_sup, const uint8_t * base_w,
                            uint4 & qA, uint32_t & dpA, uint4 & qB, uint32_t & dpB) {
        const int rA_off = HAS_GATE ? p_idx : (p_idx * 2);
        const int rB_off = HAS_GATE ? p_idx : (p_idx * 2 + 1);
        if (valid_sup && (row0 + rA_off) < M) {
            const uint8_t * pA = base_w + uint32_t(rA_off) * u_nb01;
            const super_nvfp4_x4 * supA = reinterpret_cast<const super_nvfp4_x4 *>(pA);
            qA  = __ldg(reinterpret_cast<const uint4 *>(supA->qs) + k_grp);
            dpA = __ldg(&supA->d[k_grp >> 1]);
            if (HAS_GATE || (row0 + rB_off) < M) {
                const uint8_t * pB = HAS_GATE ? (pA + g_diff) : (pA + u_nb01);
                const super_nvfp4_x4 * supB = reinterpret_cast<const super_nvfp4_x4 *>(pB);
                qB  = __ldg(reinterpret_cast<const uint4 *>(supB->qs) + k_grp);
                dpB = __ldg(&supB->d[k_grp >> 1]);
            }
        }
    };

    uint4    qA_cur, qB_cur;
    uint32_t dpA_cur, dpB_cur;
    if constexpr (DB_Y) {
        if (s0 < s1) {
            load_y_full(0, s0);
            if constexpr (PF_MODE >= 1) {
                load_pair_at(0, ((s0 << 2) + sup_lane) < n_sup, w_sup0, qA_cur, dpA_cur, qB_cur, dpB_cur);
            }
            __syncthreads();
        }
    }

    for (int step = s0; step < s1; ++step) {
        const int buf = DB_Y ? ((step - s0) & 1) : 0;
        const int nbuf = DB_Y ? (buf ^ 1) : 0;
        const int step_sub0 = step << 6;
        auto load_y_single_sb = [&](int sb_off) {
            #pragma unroll
            for (int it = 0; it < Y_ITERS; ++it) {
                const int idx = threadIdx.x + it * BLOCK_THREADS;
                if (((BN * 32) % BLOCK_THREADS == 0) || idx < BN * 32) {
                    const int j     = idx >> 5;
                    const int p     = idx & 31;
                    const int s64   = (p << 1) | sb_off;
                    const int y_idx = y_idx_it[it] + sb_off;
                    if (j < N && (step_sub0 + s64) < n_sub) {
                        sY[0][0][0][j][p] = __ldg(&y_q[y_idx * 2 + 0]);
                        sY[0][1][0][j][p] = __ldg(&y_q[y_idx * 2 + 1]);
                        if constexpr (!NO_YD) {
                            sYd[0][j][p] = __float2half2_rn(__ldg(&y_d[y_idx]) * 0.25f);
                        }
                    } else {
                        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
                        sY[0][0][0][j][p] = z4;
                        sY[0][1][0][j][p] = z4;
                        if constexpr (!NO_YD) {
                            sYd[0][j][p] = make_half2(0.0f, 0.0f);
                        }
                    }
                    if (sb_off == 1) {
                        y_idx_it[it] += 64;
                    }
                }
            }
        };

        const int  sup_idx   = (step << 2) + sup_lane;
        const bool sup_valid = (sup_idx < n_sup);

        if constexpr (!DB_Y) {
            if constexpr (SINGLE_SB) {
                load_y_single_sb(0);
            } else {
                load_y_full(0, step);
            }
            if constexpr (PF_MODE >= 1) {
                load_pair_at(0, sup_valid, w_sup0, qA_cur, dpA_cur, qB_cur, dpB_cur);
            }
            __syncthreads();
        }

        auto dot_sub_pair = [&](uint32_t uA0, uint32_t uA1, uint32_t uB0, uint32_t uB1,
                                half2 dwA, half2 dwB, int sb, half2 (&aA)[BN], half2 (&aB)[BN]) {
            half2 haA[BN], haB[BN];
            {
                half2 wA[4], wB[4];
                no_fp4_e2m1x8_to_half2x4_eo_raw(uA0, wA[0], wA[1], wA[2], wA[3]);
                no_fp4_e2m1x8_to_half2x4_eo_raw(uB0, wB[0], wB[1], wB[2], wB[3]);
                #pragma unroll
                for (int j = 0; j < BN; ++j) {
                    const uint4 yv = sY[buf][0][sb][j][lane_id];
                    const half2 * yh = reinterpret_cast<const half2 *>(&yv);
                    half2 tA = __hmul2(wA[0], yh[0]);
                    half2 tB = __hmul2(wB[0], yh[0]);
                    tA = __hfma2(wA[1], yh[1], tA); tB = __hfma2(wB[1], yh[1], tB);
                    tA = __hfma2(wA[2], yh[2], tA); tB = __hfma2(wB[2], yh[2], tB);
                    haA[j] = __hfma2(wA[3], yh[3], tA);
                    haB[j] = __hfma2(wB[3], yh[3], tB);
                }
            }
            {
                half2 wA[4], wB[4];
                no_fp4_e2m1x8_to_half2x4_eo_raw(uA1, wA[0], wA[1], wA[2], wA[3]);
                no_fp4_e2m1x8_to_half2x4_eo_raw(uB1, wB[0], wB[1], wB[2], wB[3]);
                #pragma unroll
                for (int j = 0; j < BN; ++j) {
                    const uint4 yv = sY[buf][1][sb][j][lane_id];
                    const half2 * yh = reinterpret_cast<const half2 *>(&yv);
                    half2 tA = haA[j], tB = haB[j];
                    tA = __hfma2(wA[0], yh[0], tA); tB = __hfma2(wB[0], yh[0], tB);
                    tA = __hfma2(wA[1], yh[1], tA); tB = __hfma2(wB[1], yh[1], tB);
                    tA = __hfma2(wA[2], yh[2], tA); tB = __hfma2(wB[2], yh[2], tB);
                    tA = __hfma2(wA[3], yh[3], tA); tB = __hfma2(wB[3], yh[3], tB);
                    if constexpr (NO_YD) {
                        aA[j] = __hfma2(tA, dwA, aA[j]);
                        aB[j] = __hfma2(tB, dwB, aB[j]);
                    } else {
                        const half2 dy = sYd[sb][j][lane_id];
                        aA[j] = __hfma2(__hmul2(tA, dwA), dy, aA[j]);
                        aB[j] = __hfma2(__hmul2(tB, dwB), dy, aB[j]);
                    }
                }
            }
        };

        if constexpr (SINGLE_SB) {
            static_assert(PAIRS == 1, "SINGLE_SB expects PAIRS == 1");
            if constexpr (PF_MODE == 0) {
                load_pair_at(0, sup_valid, w_sup0, qA_cur, dpA_cur, qB_cur, dpB_cur);
            }
            const bool active = sup_valid && (row0 < M);
            half2 dwA0 = make_half2(0.0f, 0.0f), dwA1 = make_half2(0.0f, 0.0f);
            half2 dwB0 = make_half2(0.0f, 0.0f), dwB1 = make_half2(0.0f, 0.0f);
            if (active) {
                const half2 dwA01 = fp4_ue4m3x2_to_h2_sel(dpA_cur, perm_sel, __low2half2(wsg_256));
                const half2 dwB01 = (HAS_GATE || (row0 + 1) < M)
                    ? fp4_ue4m3x2_to_h2_sel(dpB_cur, perm_sel, __high2half2(wsg_256))
                    : make_half2(0.0f, 0.0f);
                dwA0 = __low2half2(dwA01);
                dwA1 = __high2half2(dwA01);
                dwB0 = __low2half2(dwB01);
                dwB1 = __high2half2(dwB01);
                if constexpr (HAS_GATE) {
                    dot_sub_pair(qA_cur.x, qA_cur.y, qB_cur.x, qB_cur.y, dwA0, dwB0, 0, acc[0], acc_g[0]);
                } else {
                    dot_sub_pair(qA_cur.x, qA_cur.y, qB_cur.x, qB_cur.y, dwA0, dwB0, 0, acc[0], acc[1]);
                }
            }
            __syncthreads();
            load_y_single_sb(1);
            __syncthreads();
            if (active) {
                if constexpr (HAS_GATE) {
                    dot_sub_pair(qA_cur.z, qA_cur.w, qB_cur.z, qB_cur.w, dwA1, dwB1, 0, acc[0], acc_g[0]);
                } else {
                    dot_sub_pair(qA_cur.z, qA_cur.w, qB_cur.z, qB_cur.w, dwA1, dwB1, 0, acc[0], acc[1]);
                }
            }
        } else {
            if constexpr (DB_Y) {
                if (step + 1 < s1) {
                    load_y_full(nbuf, step + 1);
                }
            }
            #pragma unroll
            for (int p = 0; p < PAIRS; ++p) {
                if constexpr (PF_MODE == 0) {
                    load_pair_at(p, sup_valid, w_sup0, qA_cur, dpA_cur, qB_cur, dpB_cur);
                }
                const int rA_off = HAS_GATE ? p : (p * 2);
                const int rB_off = HAS_GATE ? p : (p * 2 + 1);
                if (sup_valid && (row0 + rA_off) < M) {
                    const half2 dwA01 = fp4_ue4m3x2_to_h2_sel(dpA_cur, perm_sel, __low2half2(wsg_256));
                    const half2 dwB01 = (HAS_GATE || (row0 + rB_off) < M)
                        ? fp4_ue4m3x2_to_h2_sel(dpB_cur, perm_sel, __high2half2(wsg_256))
                        : make_half2(0.0f, 0.0f);
                    const half2 dwA0 = __low2half2(dwA01);
                    const half2 dwA1 = __high2half2(dwA01);
                    const half2 dwB0 = __low2half2(dwB01);
                    const half2 dwB1 = __high2half2(dwB01);

                    if constexpr (HAS_GATE) {
                        dot_sub_pair(qA_cur.x, qA_cur.y, qB_cur.x, qB_cur.y, dwA0, dwB0, 0, acc[p], acc_g[p]);
                        dot_sub_pair(qA_cur.z, qA_cur.w, qB_cur.z, qB_cur.w, dwA1, dwB1, 1, acc[p], acc_g[p]);
                    } else {
                        dot_sub_pair(qA_cur.x, qA_cur.y, qB_cur.x, qB_cur.y, dwA0, dwB0, 0, acc[p * 2], acc[p * 2 + 1]);
                        dot_sub_pair(qA_cur.z, qA_cur.w, qB_cur.z, qB_cur.w, dwA1, dwB1, 1, acc[p * 2], acc[p * 2 + 1]);
                    }
                }
                if constexpr (PF_MODE == 1) {
                    if (p + 1 < PAIRS) {
                        load_pair_at(p + 1, sup_valid, w_sup0, qA_cur, dpA_cur, qB_cur, dpB_cur);
                    } else if constexpr (DB_Y) {
                        if (step + 1 < s1) {
                            load_pair_at(0, (((step + 1) << 2) + sup_lane) < n_sup,
                                         w_sup0 + 4 * sizeof(super_nvfp4_x4), qA_cur, dpA_cur, qB_cur, dpB_cur);
                        }
                    }
                }
            }
        }
        w_sup0 += 4 * sizeof(super_nvfp4_x4);
        if constexpr (DB_Y && !PACK_GLU) {
            if (step + 1 < s1) __syncthreads();
        } else {
            __syncthreads();
        }
    }

    const float ws_ep     = w_scale_ptr ? __ldg(w_scale_ptr) : 1.0f;
    const float ws_rem    = (ws_ep / fp4_safe_ws_f16_sm(ws_ep)) * 4.0f;
    const float gs_ep     = (HAS_GATE && g_scale_ptr) ? __ldg(g_scale_ptr) : 1.0f;
    const float gs_rem    = HAS_GATE ? ((gs_ep / fp4_safe_ws_f16_sm(gs_ep)) * 4.0f) : 1.0f;

    auto hsum = [](half2 h) { return __low2float(h) + __high2float(h); };
    float (*s_glu_out)[16] = reinterpret_cast<float (*)[16]>(sY);
    #pragma unroll
    for (int r = 0; r < RPW; ++r) {
        if constexpr (BN == 2) {
            const float v  = warp_reduce_sum2(hsum(acc[r][0]), hsum(acc[r][1]), lane_id);
            const float gv = HAS_GATE ? warp_reduce_sum2(hsum(acc_g[r][0]), hsum(acc_g[r][1]), lane_id) : 0.0f;
            if (lane_id < 2 && row0 + r < M && lane_id < N) {
                const float yd_j = NO_YD ? (__ldg(&y_d[int64_t(lane_id) * n_sub]) * 0.25f) : 1.0f;
                float val = v * ws_rem * yd_j;
                if constexpr (HAS_GATE) val = fp4_apply_glu_t<FAST_SWIGLU>(val, gv * gs_rem * yd_j, glu_op, glu_limit);
                if constexpr (SPLIT_K) {
                    if (s0 < s1) atomicAdd(&D_ptr[int64_t(lane_id) * ldc + row0 + r], val);
                } else {
                    D_ptr[int64_t(lane_id) * ldc + row0 + r] = val;
                    if constexpr (PACK_GLU) {
                        s_glu_out[lane_id][warp_id * RPW + r] = val;
                    }
                }
            }
        } else {
            #pragma unroll
            for (int jb = 0; jb < BN; jb += 4) {
                const float v = warp_reduce_sum4(
                    hsum(acc[r][jb]),
                    (jb + 1 < BN) ? hsum(acc[r][jb + 1]) : 0.0f,
                    (jb + 2 < BN) ? hsum(acc[r][jb + 2]) : 0.0f,
                    (jb + 3 < BN) ? hsum(acc[r][jb + 3]) : 0.0f, lane_id);
                const float gv = HAS_GATE ? warp_reduce_sum4(
                    hsum(acc_g[r][jb]),
                    (jb + 1 < BN) ? hsum(acc_g[r][jb + 1]) : 0.0f,
                    (jb + 2 < BN) ? hsum(acc_g[r][jb + 2]) : 0.0f,
                    (jb + 3 < BN) ? hsum(acc_g[r][jb + 3]) : 0.0f, lane_id) : 0.0f;
                const int j = jb + lane_id;
                if (lane_id < 4 && row0 + r < M && j < N) {
                    const float yd_j = NO_YD ? (__ldg(&y_d[int64_t(j) * n_sub]) * 0.25f) : 1.0f;
                    float val = v * ws_rem * yd_j;
                    if constexpr (HAS_GATE) val = fp4_apply_glu_t<FAST_SWIGLU>(val, gv * gs_rem * yd_j, glu_op, glu_limit);
                    if constexpr (SPLIT_K) {
                        if (s0 < s1) atomicAdd(&D_ptr[int64_t(j) * ldc + row0 + r], val);
                    } else {
                        D_ptr[int64_t(j) * ldc + row0 + r] = val;
                        if constexpr (PACK_GLU) {
                            s_glu_out[j][warp_id * RPW + r] = val;
                        }
                    }
                }
            }
        }
    }
    if constexpr (PACK_GLU) {
        __syncthreads();
        if (warp_id < N) {
            const int64_t out_idx = int64_t(warp_id) * (M >> 4) + blockIdx.x;
            fp4_pack_glu16_warp_sm60(s_glu_out[warp_id], lane_id, out_yq, out_yd, out_idx);
        }
    }
#else
    GGML_UNUSED_VARS(W_ptr, G_ptr, y_q, y_d, D_ptr, out_yq, out_yd, w_scale_ptr, g_scale_ptr, M, N, K, nb01, ldc, glu_op, glu_limit, split_k);
#endif
}

// ---------------------------------------------------------------------------
// Path 2-sy (5 <= N <= 8, X_PADDED, allow_fp16_acc, K % 256 == 0):
// 128-thr (4 warps x 4 rows/warp) R1xK8 coalesced 1 super_nvfp4_x4/step kernel.
// Eliminates the 256-thr occ=2 cliff (BN>=6 or GT=1 BN>=5) using 2.9-4.6 KB SMEM
// (XOR-swizzled LDS.128, 0 bank conflicts on both STS.128 and LDS.128; DB_Y cuts BAR.SYNC 2->1).
//   - HAS_GATE=true,  MPAIR=1: 16 rows/CTA, MIN_BLK=6 (BN<=6) / 5 (BN>=7), optional PACK_GLU
//   - HAS_GATE=false, MPAIR=2: 32 rows/CTA, MIN_BLK=5 (2x Y register reuse, <=96 reg)
// ---------------------------------------------------------------------------
template <int BN, bool HAS_GATE, int MPAIR, bool PACK_GLU = false, bool NO_YD = false, bool FAST_SWIGLU = false>
__launch_bounds__(128, 5)
static __global__ void fp4_gemm_r1k8_sy_sm60(
        const uint8_t * __restrict__ W_ptr,
        const uint8_t * __restrict__ G_ptr,
        const uint4   * __restrict__ y_q,
        const float   * __restrict__ y_d,
        float         * __restrict__ D_ptr,
        uint4         * __restrict__ out_yq,
        float         * __restrict__ out_yd,
        const float   * __restrict__ w_scale_ptr,
        const float   * __restrict__ g_scale_ptr,
        int M, int N, int K, int nb01, int ldc,
        ggml_glu_op glu_op, float glu_limit) {
#if NV130
    static_assert(BN <= 8, "fp4_gemm_r1k8_sy_sm60 requires BN <= 8 (BN*16 <= 128)");
    static_assert(!PACK_GLU || (HAS_GATE && MPAIR == 1 && BN <= 8), "PACK_GLU requires HAS_GATE, MPAIR==1, BN<=8");
    constexpr bool DB_Y = NO_YD;

    const uint32_t tid_u = threadIdx.x;
    const int wid  = (int) (tid_u >> 5);
    const int lane = (int) (tid_u & 31u);
    const int lm   = lane >> 3;
    const int lk   = lane & 7;
    const int row0 = ((blockIdx.x * 4 + wid) * 4 + lm) * MPAIR;

    const int n_sub = K >> 4;
    const int n_sup = K >> 8;
    const uint32_t perm_sel = (lk & 1) ? 0x4342u : 0x4140u;

    // Pack ws_256 and sb_256 into 1 half2 (-1 reg); defer ws_rem/gs_rem to epilogue (-2 regs).
    const float ws_init   = w_scale_ptr ? __ldg(w_scale_ptr) : 1.0f;
    const float ws_f16    = fp4_safe_ws_f16_sm(ws_init);
    const float gs_f16    = HAS_GATE ? fp4_safe_ws_f16_sm(g_scale_ptr ? __ldg(g_scale_ptr) : 1.0f) : ws_f16;
    const half2 wsg_256   = __floats2half2_rn(ws_f16 * 256.0f, gs_f16 * 256.0f);
    const half2 ws_256_h2 = __low2half2(wsg_256);
    const half2 sb_256_h2 = __high2half2(wsg_256);

    // Double-buffered sY when NO_YD (8 KB at BN=8 -> 5*8=40 KB <= 64 KB, 0 occupancy loss).
    __shared__ uint4 sYa[DB_Y ? 2 : 1][BN][16];
    __shared__ uint4 sYb[DB_Y ? 2 : 1][BN][16];
    __shared__ half2 sYd[NO_YD ? 1 : BN][NO_YD ? 1 : 16];

    half2 acc[MPAIR][BN];
    half2 gc[BN];
    #pragma unroll
    for (int r = 0; r < MPAIR; ++r) {
        #pragma unroll
        for (int j = 0; j < BN; ++j) {
            acc[r][j] = make_half2(0.0f, 0.0f);
        }
    }
    #pragma unroll
    for (int j = 0; j < BN; ++j) {
        gc[j] = make_half2(0.0f, 0.0f);
    }

    // XOR swizzle for 0 bank conflicts on both STS.128 (store) and LDS.U.128 (load):
    //   store: t16 = 2*l8 + sub -> col = (sub << 3) | (l8 ^ (sub << 2))
    //   load:  sub=0 -> col0 = lk, sub=1 -> col1 = 8 | (lk ^ 4)
    const uint32_t y_j     = tid_u >> 4;
    const uint32_t y_t16   = tid_u & 15u;
    const uint32_t y_swz   = ((y_t16 & 1u) << 3) | ((y_t16 >> 1) ^ ((y_t16 & 1u) << 2));
    const bool     y_act   = (BN == 8) || (tid_u < (uint32_t) (BN * 16));
    const bool     y_in    = y_act && ((int) y_j < N);
    const uint4  * p_y     = y_in ? (y_q + (int64_t(y_j) * n_sub + (int) y_t16) * 2) : nullptr;
    const float  * p_yd    = (!NO_YD && y_in) ? (y_d + int64_t(y_j) * n_sub + (int) y_t16) : nullptr;

    const int col0 = lk;
    const int col1 = 8 | (lk ^ 4);

    const bool row0_valid = (row0 < M);
    const bool row1_valid = (MPAIR == 2) && ((row0 + 1) < M);
    const int row_clamped0 = min(row0, M - 1);
    const super_nvfp4_x4 * p_w0 = reinterpret_cast<const super_nvfp4_x4 *>(W_ptr + int64_t(row_clamped0) * nb01);
    const super_nvfp4_x4 * p_w1 = (MPAIR == 2)
        ? reinterpret_cast<const super_nvfp4_x4 *>(W_ptr + int64_t(min(row0 + 1, M - 1)) * nb01)
        : nullptr;
    const super_nvfp4_x4 * p_g0 = HAS_GATE
        ? reinterpret_cast<const super_nvfp4_x4 *>(G_ptr + int64_t(row_clamped0) * nb01)
        : nullptr;

    auto load_w_step = [&](const super_nvfp4_x4 * w0, const super_nvfp4_x4 * w1, const super_nvfp4_x4 * g0,
                           uint4 & qA_o, uint32_t & dpA_o, uint4 & qB_o, uint32_t & dpB_o) {
        if (row0_valid) {
            qA_o  = __ldcs(reinterpret_cast<const uint4 *>(w0->qs) + lk);
            dpA_o = __ldcs(&w0->d[lk >> 1]);
            if constexpr (HAS_GATE) {
                qB_o  = __ldcs(reinterpret_cast<const uint4 *>(g0->qs) + lk);
                dpB_o = __ldcs(&g0->d[lk >> 1]);
            } else if constexpr (MPAIR == 2) {
                if (row1_valid) {
                    qB_o  = __ldcs(reinterpret_cast<const uint4 *>(w1->qs) + lk);
                    dpB_o = __ldcs(&w1->d[lk >> 1]);
                }
            }
        }
    };

    auto do_half = [&](int buf, uint32_t u0, uint32_t u1, uint32_t v0, uint32_t v1, half2 dw0, half2 dwb0, int col) {
        half2 wa[4], wb[4];
        no_fp4_e2m1x8_to_half2x4_eo_raw(u0, wa[0], wa[1], wa[2], wa[3]);
        no_fp4_e2m1x8_to_half2x4_eo_raw(u1, wb[0], wb[1], wb[2], wb[3]);
        half2 va[4], vb[4];
        if constexpr (HAS_GATE || MPAIR == 2) {
            no_fp4_e2m1x8_to_half2x4_eo_raw(v0, va[0], va[1], va[2], va[3]);
            no_fp4_e2m1x8_to_half2x4_eo_raw(v1, vb[0], vb[1], vb[2], vb[3]);
        }
        #pragma unroll
        for (int j = 0; j < BN; ++j) {
            const uint4 ya = sYa[buf][j][col];
            const uint4 yb = sYb[buf][j][col];
            const half2 * ha = reinterpret_cast<const half2 *>(&ya);
            const half2 * hb = reinterpret_cast<const half2 *>(&yb);
            half2 tA = __hmul2(wa[0], ha[0]);
            tA = __hfma2(wa[1], ha[1], tA); tA = __hfma2(wa[2], ha[2], tA); tA = __hfma2(wa[3], ha[3], tA);
            tA = __hfma2(wb[0], hb[0], tA); tA = __hfma2(wb[1], hb[1], tA); tA = __hfma2(wb[2], hb[2], tA); tA = __hfma2(wb[3], hb[3], tA);
            if constexpr (NO_YD) {
                acc[0][j] = __hfma2(tA, dw0, acc[0][j]);
            } else {
                const half2 dy = sYd[j][col];
                acc[0][j] = __hfma2(__hmul2(tA, dw0), dy, acc[0][j]);
            }
            if constexpr (HAS_GATE || MPAIR == 2) {
                half2 tB = __hmul2(va[0], ha[0]);
                tB = __hfma2(va[1], ha[1], tB); tB = __hfma2(va[2], ha[2], tB); tB = __hfma2(va[3], ha[3], tB);
                tB = __hfma2(vb[0], hb[0], tB); tB = __hfma2(vb[1], hb[1], tB); tB = __hfma2(vb[2], hb[2], tB); tB = __hfma2(vb[3], hb[3], tB);
                if constexpr (NO_YD) {
                    if constexpr (HAS_GATE) gc[j]     = __hfma2(tB, dwb0, gc[j]);
                    else                    acc[1][j] = __hfma2(tB, dwb0, acc[1][j]);
                } else {
                    const half2 dy = sYd[j][col];
                    if constexpr (HAS_GATE) gc[j]     = __hfma2(__hmul2(tB, dwb0), dy, gc[j]);
                    else                    acc[1][j] = __hfma2(__hmul2(tB, dwb0), dy, acc[1][j]);
                }
            }
        }
    };

    if constexpr (DB_Y) {
        if (n_sup > 0) {
            // Prologue: issue Y[0] and W[0] global loads in parallel before STS.128.
            uint4 ya_pf = make_uint4(0u, 0u, 0u, 0u);
            uint4 yb_pf = make_uint4(0u, 0u, 0u, 0u);
            if (y_in) {
                ya_pf = __ldg(&p_y[0]);
                yb_pf = __ldg(&p_y[1]);
            }
            uint4 qA, qB;
            uint32_t dpA, dpB;
            load_w_step(p_w0, p_w1, p_g0, qA, dpA, qB, dpB);
            if (y_act) {
                sYa[0][y_j][y_swz] = ya_pf;
                sYb[0][y_j][y_swz] = yb_pf;
            }
            __syncthreads();

            for (int sup = 0; sup < n_sup; ++sup) {
                const int cur = sup & 1;
                const int nxt = cur ^ 1;
                half2 dwA = make_half2(0.0f, 0.0f);
                half2 dwB = make_half2(0.0f, 0.0f);
                if (row0_valid) {
                    dwA = fp4_ue4m3x2_to_h2_sel(dpA, perm_sel, ws_256_h2);
                    if constexpr (HAS_GATE) {
                        dwB = fp4_ue4m3x2_to_h2_sel(dpB, perm_sel, sb_256_h2);
                    } else if constexpr (MPAIR == 2) {
                        if (row1_valid) dwB = fp4_ue4m3x2_to_h2_sel(dpB, perm_sel, sb_256_h2);
                    }
                    do_half(cur, qA.x, qA.y, qB.x, qB.y, __low2half2(dwA), __low2half2(dwB), col0);
                }

                // Overlap next tile's Y + W global loads with sub-block 1 compute (~200 insts).
                uint4 ya_n = make_uint4(0u, 0u, 0u, 0u);
                uint4 yb_n = make_uint4(0u, 0u, 0u, 0u);
                uint4 qA_n, qB_n;
                uint32_t dpA_n, dpB_n;
                if (sup + 1 < n_sup) {
                    if (y_in) {
                        p_y += 32;
                        ya_n = __ldg(&p_y[0]);
                        yb_n = __ldg(&p_y[1]);
                    }
                    ++p_w0;
                    if constexpr (HAS_GATE) ++p_g0;
                    if constexpr (MPAIR == 2) ++p_w1;
                    load_w_step(p_w0, p_w1, p_g0, qA_n, dpA_n, qB_n, dpB_n);
                }

                if (row0_valid) {
                    do_half(cur, qA.z, qA.w, qB.z, qB.w, __high2half2(dwA), __high2half2(dwB), col1);
                }

                if (sup + 1 < n_sup) {
                    if (y_act) {
                        sYa[nxt][y_j][y_swz] = ya_n;
                        sYb[nxt][y_j][y_swz] = yb_n;
                    }
                    qA = qA_n; dpA = dpA_n;
                    if constexpr (HAS_GATE || MPAIR == 2) {
                        qB = qB_n; dpB = dpB_n;
                    }
                    __syncthreads();
                }
            }
        }
        // PACK_GLU aliases s_glu_out over sYa[0]: ensure all warps finish reading sYa[0] first.
        if constexpr (PACK_GLU) {
            __syncthreads();
        }
    } else {
        for (int sup = 0; sup < n_sup; ++sup) {
            uint4 ya_pf = make_uint4(0u, 0u, 0u, 0u);
            uint4 yb_pf = make_uint4(0u, 0u, 0u, 0u);
            half2 yd_pf = make_half2(0.0f, 0.0f);
            if (y_in) {
                ya_pf = __ldg(&p_y[0]);
                yb_pf = __ldg(&p_y[1]);
                yd_pf = __float2half2_rn(__ldg(p_yd) * 0.25f);
                p_y  += 32;
                p_yd += 16;
            }
            uint4 qA, qB;
            uint32_t dpA, dpB;
            load_w_step(p_w0, p_w1, p_g0, qA, dpA, qB, dpB);
            ++p_w0;
            if constexpr (HAS_GATE) ++p_g0;
            if constexpr (MPAIR == 2) ++p_w1;
            if (y_act) {
                sYa[0][y_j][y_swz] = ya_pf;
                sYb[0][y_j][y_swz] = yb_pf;
                sYd[y_j][y_swz]    = yd_pf;
            }
            __syncthreads();

            if (row0_valid) {
                const half2 dwA = fp4_ue4m3x2_to_h2_sel(dpA, perm_sel, ws_256_h2);
                half2 dwB = make_half2(0.0f, 0.0f);
                if constexpr (HAS_GATE) {
                    dwB = fp4_ue4m3x2_to_h2_sel(dpB, perm_sel, sb_256_h2);
                } else if constexpr (MPAIR == 2) {
                    if (row1_valid) dwB = fp4_ue4m3x2_to_h2_sel(dpB, perm_sel, sb_256_h2);
                }
                do_half(0, qA.x, qA.y, qB.x, qB.y, __low2half2(dwA), __low2half2(dwB), col0);
                do_half(0, qA.z, qA.w, qB.z, qB.w, __high2half2(dwA), __high2half2(dwB), col1);
            }
            __syncthreads();
        }
    }

    // Epilogue: reload global scale remainders here (-2 live regs across K-loop),
    // run all SHFL reductions first, then a single lk==0 store loop with running dst pointer.
    float (*s_glu_out)[16] = reinterpret_cast<float (*)[16]>(sYa[0]);
    if (row0_valid) {
        const float ws_ep  = w_scale_ptr ? __ldg(w_scale_ptr) : 1.0f;
        const float ws_rem = (ws_ep / fp4_safe_ws_f16_sm(ws_ep)) * 4.0f;
        const float gs_ep  = (HAS_GATE && g_scale_ptr) ? __ldg(g_scale_ptr) : 1.0f;
        const float gs_rem = HAS_GATE ? ((gs_ep / fp4_safe_ws_f16_sm(gs_ep)) * 4.0f) : 1.0f;

        #pragma unroll
        for (int r = 0; r < MPAIR; ++r) {
            if (MPAIR == 2 && r == 1 && !row1_valid) continue;
            float v_red[BN];
            float g_red[BN];
            #pragma unroll
            for (int j = 0; j < BN; ++j) {
                float v = __low2float(acc[r][j]) + __high2float(acc[r][j]);
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                v += __shfl_xor_sync(0xffffffffu, v, 2);
                v += __shfl_xor_sync(0xffffffffu, v, 1);
                v_red[j] = v;
                if constexpr (HAS_GATE) {
                    float g = __low2float(gc[j]) + __high2float(gc[j]);
                    g += __shfl_xor_sync(0xffffffffu, g, 4);
                    g += __shfl_xor_sync(0xffffffffu, g, 2);
                    g += __shfl_xor_sync(0xffffffffu, g, 1);
                    g_red[j] = g;
                }
            }
            if (lk == 0) {
                float * dst_p = D_ptr + (row0 + r);
                const float * yd_p = y_d;
                #pragma unroll
                for (int j = 0; j < BN; ++j) {
                    if (j < N) {
                        const float yd_j = NO_YD ? (__ldg(yd_p) * 0.25f) : 1.0f;
                        float val = v_red[j] * ws_rem * yd_j;
                        if constexpr (HAS_GATE) {
                            val = fp4_apply_glu_t<FAST_SWIGLU>(val, g_red[j] * gs_rem * yd_j, glu_op, glu_limit);
                        }
                        *dst_p = val;
                        if constexpr (PACK_GLU) {
                            s_glu_out[j][wid * 4 + lm] = val;
                        }
                    }
                    dst_p += ldc;
                    yd_p  += n_sub;
                }
            }
        }
    }
    if constexpr (PACK_GLU) {
        __syncthreads();
        const int64_t m_blocks = M >> 4;
        if (wid < N) {
            fp4_pack_glu16_warp_sm60(s_glu_out[wid], lane, out_yq, out_yd, int64_t(wid) * m_blocks + blockIdx.x);
        }
        if (wid + 4 < N) {
            fp4_pack_glu16_warp_sm60(s_glu_out[wid + 4], lane, out_yq, out_yd, int64_t(wid + 4) * m_blocks + blockIdx.x);
        }
    }
#else
    GGML_UNUSED_VARS(W_ptr, G_ptr, y_q, y_d, D_ptr, out_yq, out_yd, w_scale_ptr, g_scale_ptr, M, N, K, nb01, ldc, glu_op, glu_limit);
#endif
}

// ---------------------------------------------------------------------------
// Path 3 (N > 8): On-the-fly SMEM-Tiled HFMA2 GEMM (BM=64, BN=16/32, BK=32)
// ---------------------------------------------------------------------------
template <int BN, bool X_PADDED, bool SPLIT_K, bool EPILOGUE_GLU, bool IS_MXFP4 = false>
__launch_bounds__(128, 4)
static __global__ void fp4_gemm_hfma2_sm60(
        const uint8_t * __restrict__ W_ptr,
        const uint4   * __restrict__ y_q,
        const float   * __restrict__ y_d,
        float         * __restrict__ D_ptr,
        const float   * __restrict__ w_scale_ptr,
        const float   * __restrict__ gate_tmp,
        int M, int N, int K, int nb01, int ldc,
        ggml_glu_op glu_op, float glu_limit, int split_k) {
#if NV130
    constexpr int BM = 64;
    const int tid     = threadIdx.x;
    constexpr int GROUP_M = 8;
    const int linear = blockIdx.y * gridDim.x + blockIdx.x;
    const int num_in_group = GROUP_M * gridDim.y;
    const int group_id = linear / num_in_group;
    const int first_m = group_id * GROUP_M;
    const int group_size_m = min(gridDim.x - first_m, GROUP_M);
    const int rem = linear % num_in_group;
    const int block_m = (first_m + (rem % group_size_m)) * BM;
    const int block_n = (rem / group_size_m) * BN;
    const int sk      = SPLIT_K ? blockIdx.z : 0;

    __shared__ half2 sW[BM][17];
    __shared__ alignas(16) half2 sY[BN][20];
    __shared__ float sWd[BM][2];
    __shared__ float sYd[BN][2];

    constexpr int TM = (BN == 16) ? 2 : 4;
    constexpr int TN = 4;
    float f_acc[TM][TN] = {{0.0f}};

    const int w_row = tid >> 1; // 0..63
    const int w_sub = tid & 1;  // 0..1
    const int tm = (BN == 16) ? ((tid & 31) * 2) : ((tid & 15) * 4);
    const int tn = (BN == 16) ? ((tid >> 5) * 4) : ((tid >> 4) * 4);

    const int n_sub = K >> 4;
    const int total_chunks = K >> 5;
    const int c0 = SPLIT_K ? ((total_chunks * sk) / split_k) : 0;
    const int c1 = SPLIT_K ? ((total_chunks * (sk + 1)) / split_k) : total_chunks;

    for (int sub_base = c0 * 2; sub_base < c1 * 2; sub_base += 2) {
        const int g_sub = sub_base + w_sub;
        const int blk_idx = g_sub >> 2;
        const int sub_in_blk = g_sub & 3;
        if (block_m + w_row < M) {
            if constexpr (IS_MXFP4) {
                const int b32 = sub_base >> 1;
                const uint8_t * row_ptr = W_ptr + int64_t(block_m + w_row) * nb01;
                uint32_t u0, u1;
                float dw;
                if constexpr (X_PADDED) {
                    const super_mxfp4_x4 * sup = reinterpret_cast<const super_mxfp4_x4 *>(row_ptr) + (b32 >> 2);
                    const int sb = b32 & 3;
                    u0 = __ldg(&sup->qs[sb][w_sub * 2 + 0]);
                    u1 = __ldg(&sup->qs[sb][w_sub * 2 + 1]);
                    dw = no_fp4_e8m0_to_float(__ldg(&sup->e[sb]));
                } else {
                    const block_mxfp4 * blk = reinterpret_cast<const block_mxfp4 *>(row_ptr) + b32;
                    u0 = mxfp4_load_u32_b1(blk->qs + w_sub * 8 + 0);
                    u1 = mxfp4_load_u32_b1(blk->qs + w_sub * 8 + 4);
                    dw = no_fp4_e8m0_to_float(blk->e);
                }
                half2 le0, lo0, he0, ho0, le1, lo1, he1, ho1;
                no_fp4_e2m1x8_to_half2x4_eo_raw(u0, le0, lo0, he0, ho0);
                no_fp4_e2m1x8_to_half2x4_eo_raw(u1, le1, lo1, he1, ho1);
                sW[w_row][0 + w_sub * 4 + 0] = le0;
                sW[w_row][0 + w_sub * 4 + 1] = lo0;
                sW[w_row][0 + w_sub * 4 + 2] = le1;
                sW[w_row][0 + w_sub * 4 + 3] = lo1;
                sW[w_row][8 + w_sub * 4 + 0] = he0;
                sW[w_row][8 + w_sub * 4 + 1] = ho0;
                sW[w_row][8 + w_sub * 4 + 2] = he1;
                sW[w_row][8 + w_sub * 4 + 3] = ho1;
                sWd[w_row][w_sub] = dw;
            } else {
                uint32_t u0 = 0, u1 = 0;
                float dw = 0.0f;
                if constexpr (X_PADDED) {
                    const super_nvfp4_x4 * sup = reinterpret_cast<const super_nvfp4_x4 *>(W_ptr + int64_t(block_m + w_row) * nb01) + (blk_idx >> 2);
                    const int sb = blk_idx & 3;
                    const uint2 q2 = __ldg(reinterpret_cast<const uint2 *>(sup->qs[sb]) + sub_in_blk);
                    u0 = q2.x; u1 = q2.y;
                    dw = no_fp4_ue4m3_to_float((__ldg(&sup->d[sb]) >> (sub_in_blk * 8)) & 0xFFu);
                } else {
                    const block_nvfp4 * blk = reinterpret_cast<const block_nvfp4 *>(W_ptr + int64_t(block_m + w_row) * nb01) + blk_idx;
                    dw = no_fp4_ue4m3_to_float(__ldg(&blk->d[sub_in_blk]));
                    u0 = __ldg(reinterpret_cast<const uint32_t *>(blk->qs + sub_in_blk * 8 + 0));
                    u1 = __ldg(reinterpret_cast<const uint32_t *>(blk->qs + sub_in_blk * 8 + 4));
                }
                fp4_unpack16_eo(u0, u1, &sW[w_row][w_sub * 8]);
                sWd[w_row][w_sub] = dw;
            }
        } else {
            const half2 z = make_half2(0.0f, 0.0f);
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) sW[w_row][w_sub * 8 + kk] = z;
            sWd[w_row][w_sub] = 0.0f;
        }

        if (tid < BN * 2) {
            const int y_n   = tid >> 1;
            const int y_sub = tid & 1;
            if (block_n + y_n < N) {
                const int64_t y_idx = int64_t(block_n + y_n) * n_sub + (sub_base + y_sub);
                uint4 * sy_u4 = reinterpret_cast<uint4 *>(&sY[y_n][y_sub * 8]);
                sy_u4[0] = __ldg(&y_q[y_idx * 2 + 0]);
                sy_u4[1] = __ldg(&y_q[y_idx * 2 + 1]);
                sYd[y_n][y_sub] = __ldg(&y_d[y_idx]);
            } else {
                const half2 z = make_half2(0.0f, 0.0f);
                #pragma unroll
                for (int kk = 0; kk < 8; ++kk) sY[y_n][y_sub * 8 + kk] = z;
                sYd[y_n][y_sub] = 0.0f;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            half2 h_acc[TM][TN] = {{make_half2(0.0f, 0.0f)}};
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                half2 w_reg[TM];
                #pragma unroll
                for (int mi = 0; mi < TM; ++mi) w_reg[mi] = sW[tm + mi][sub * 8 + kk];
                #pragma unroll
                for (int ni = 0; ni < TN; ++ni) {
                    const half2 y_reg = sY[tn + ni][sub * 8 + kk];
                    #pragma unroll
                    for (int mi = 0; mi < TM; ++mi) {
                        h_acc[mi][ni] = __hfma2(w_reg[mi], y_reg, h_acc[mi][ni]);
                    }
                }
            }
            #pragma unroll
            for (int mi = 0; mi < TM; ++mi) {
                const float dw_s = sWd[tm + mi][sub];
                #pragma unroll
                for (int ni = 0; ni < TN; ++ni) {
                    f_acc[mi][ni] += (__low2float(h_acc[mi][ni]) + __high2float(h_acc[mi][ni])) * (dw_s * sYd[tn + ni][sub]);
                }
            }
        }
        __syncthreads();
    }

    const float ws = w_scale_ptr ? __ldg(w_scale_ptr) : 1.0f;
    #pragma unroll
    for (int ni = 0; ni < TN; ++ni) {
        const int gn = block_n + tn + ni;
        if (gn < N) {
            #pragma unroll
            for (int mi = 0; mi < TM; ++mi) {
                const int gm = block_m + tm + mi;
                if (gm < M) {
                    float val = f_acc[mi][ni] * ws;
                    if constexpr (EPILOGUE_GLU) {
                        val = fp4_apply_glu(val, gate_tmp[int64_t(gn) * M + gm], glu_op, glu_limit);
                    }
                    if constexpr (SPLIT_K) {
                        if (c0 < c1) {
                            atomicAdd(&D_ptr[int64_t(gn) * ldc + gm], val);
                        }
                    } else {
                        D_ptr[int64_t(gn) * ldc + gm] = val;
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(W_ptr, y_q, y_d, D_ptr, w_scale_ptr, gate_tmp, M, N, K, nb01, ldc, glu_op, glu_limit, split_k);
#endif
}

// ---------------------------------------------------------------------------
// Path 3a (N = 17..64): Pure HFMA2 Register-Tiled GEMM (BM=64, BN=32, BK=32)
// ---------------------------------------------------------------------------
template <bool X_PADDED, bool EPILOGUE_GLU>
__launch_bounds__(128, 4)
static __global__ void fp4_gemm_hfma2_64x32_sm60(
        const uint8_t * __restrict__ W_ptr,
        const uint4   * __restrict__ y_q,
        const float   * __restrict__ y_d,
        float         * __restrict__ D_ptr,
        const float   * __restrict__ w_scale_ptr,
        const float   * __restrict__ gate_tmp,
        int M, int N, int K, int nb01, int ldc,
        ggml_glu_op glu_op, float glu_limit) {
#if NV130
    constexpr int BM = 64, BN = 32;
    const int tid     = threadIdx.x;
    constexpr int GROUP_M = 8;
    const int linear = blockIdx.y * gridDim.x + blockIdx.x;
    const int num_in_group = GROUP_M * gridDim.y;
    const int group_id = linear / num_in_group;
    const int first_m = group_id * GROUP_M;
    const int group_size_m = min(gridDim.x - first_m, GROUP_M);
    const int rem = linear % num_in_group;
    const int block_m = (first_m + (rem % group_size_m)) * BM;
    const int block_n = (rem / group_size_m) * BN;

    __shared__ half2 sW[BM][17];
    __shared__ half2 sY[BN][17];

    half2 acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            acc[i][j] = make_half2(0.0f, 0.0f);

    const float ws     = w_scale_ptr ? __ldg(w_scale_ptr) : 1.0f;
    const float ws_f16 = fp4_safe_ws_f16(ws);
    const float ws_rem = ws / ws_f16;

    const int tm = (tid & 15) * 4;
    const int tn = (tid >> 4) * 4;
    const int n_sub = K >> 4;

    const int w_row = tid >> 1;
    const int w_sub = tid & 1;
    const bool w_valid = (block_m + w_row < M);
    const uint8_t * W_row_base = W_ptr + int64_t(block_m + w_row) * nb01;

    const int y_n   = tid >> 1;
    const int y_sub = tid & 1;
    const bool y_valid = (tid < 64) && (block_n + y_n < N);
    const int64_t y_row_base = int64_t(block_n + y_n) * n_sub;

    auto load_w_raw = [&](int g_sub, uint32_t & u0, uint32_t & u1, uint32_t & d_raw) {
        if (w_valid) {
            const int blk_idx = g_sub >> 2;
            const int sub_in_blk = g_sub & 3;
            if constexpr (X_PADDED) {
                const super_nvfp4_x4 * sup = reinterpret_cast<const super_nvfp4_x4 *>(W_row_base) + (blk_idx >> 2);
                const int sb = blk_idx & 3;
                const uint2 q2 = __ldg(reinterpret_cast<const uint2 *>(sup->qs[sb]) + sub_in_blk);
                u0 = q2.x; u1 = q2.y;
                d_raw = (__ldg(&sup->d[sb]) >> (sub_in_blk * 8)) & 0xFFu;
            } else {
                const block_nvfp4 * blk = reinterpret_cast<const block_nvfp4 *>(W_row_base) + blk_idx;
                d_raw = __ldg(&blk->d[sub_in_blk]);
                u0 = __ldg(reinterpret_cast<const uint32_t *>(blk->qs + sub_in_blk * 8 + 0));
                u1 = __ldg(reinterpret_cast<const uint32_t *>(blk->qs + sub_in_blk * 8 + 4));
            }
        }
    };

    uint32_t wu0 = 0, wu1 = 0, wd_raw = 0;
    uint4 yq0 = make_uint4(0, 0, 0, 0), yq1 = make_uint4(0, 0, 0, 0);
    float yd_val = 0.0f;
    if (n_sub > 0) {
        load_w_raw(w_sub, wu0, wu1, wd_raw);
        if (y_valid) {
            const int64_t y_idx = y_row_base + y_sub;
            yq0 = __ldg(&y_q[y_idx * 2 + 0]);
            yq1 = __ldg(&y_q[y_idx * 2 + 1]);
            yd_val = __ldg(&y_d[y_idx]);
        }
    }

    for (int sub_base = 0; sub_base < n_sub; sub_base += 2) {
        if (w_valid) {
            half2 tmp[8];
            fp4_unpack16_eo_exact(wu0, wu1, tmp);
            const half2 d2 = __float2half2_rn(no_fp4_ue4m3_to_float(wd_raw) * ws_f16);
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                sW[w_row][w_sub * 8 + kk] = __hmul2(tmp[kk], d2);
            }
        } else {
            const half2 z = make_half2(0.0f, 0.0f);
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) sW[w_row][w_sub * 8 + kk] = z;
        }

        if (tid < 64) {
            if (y_valid) {
                const half2 dy = __float2half2_rn(yd_val * (1.0f / 16384.0f));
                sY[y_n][y_sub * 8 + 0] = __hmul2(*reinterpret_cast<const half2 *>(&yq0.x), dy);
                sY[y_n][y_sub * 8 + 1] = __hmul2(*reinterpret_cast<const half2 *>(&yq0.y), dy);
                sY[y_n][y_sub * 8 + 2] = __hmul2(*reinterpret_cast<const half2 *>(&yq0.z), dy);
                sY[y_n][y_sub * 8 + 3] = __hmul2(*reinterpret_cast<const half2 *>(&yq0.w), dy);
                sY[y_n][y_sub * 8 + 4] = __hmul2(*reinterpret_cast<const half2 *>(&yq1.x), dy);
                sY[y_n][y_sub * 8 + 5] = __hmul2(*reinterpret_cast<const half2 *>(&yq1.y), dy);
                sY[y_n][y_sub * 8 + 6] = __hmul2(*reinterpret_cast<const half2 *>(&yq1.z), dy);
                sY[y_n][y_sub * 8 + 7] = __hmul2(*reinterpret_cast<const half2 *>(&yq1.w), dy);
            } else {
                const half2 z = make_half2(0.0f, 0.0f);
                #pragma unroll
                for (int kk = 0; kk < 8; ++kk) sY[y_n][y_sub * 8 + kk] = z;
            }
        }
        __syncthreads();

        if (sub_base + 2 < n_sub) {
            load_w_raw(sub_base + 2 + w_sub, wu0, wu1, wd_raw);
            if (y_valid) {
                const int64_t y_idx1 = y_row_base + sub_base + 2 + y_sub;
                yq0 = __ldg(&y_q[y_idx1 * 2 + 0]);
                yq1 = __ldg(&y_q[y_idx1 * 2 + 1]);
                yd_val = __ldg(&y_d[y_idx1]);
            }
        }

        #pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            const half2 w0 = sW[tm + 0][kk];
            const half2 w1 = sW[tm + 1][kk];
            const half2 w2 = sW[tm + 2][kk];
            const half2 w3 = sW[tm + 3][kk];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const half2 x = sY[tn + j][kk];
                acc[0][j] = __hfma2(w0, x, acc[0][j]);
                acc[1][j] = __hfma2(w1, x, acc[1][j]);
                acc[2][j] = __hfma2(w2, x, acc[2][j]);
                acc[3][j] = __hfma2(w3, x, acc[3][j]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const int gn = block_n + tn + ni;
        if (gn < N) {
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int gm = block_m + tm + mi;
                if (gm < M) {
                    float val = (__low2float(acc[mi][ni]) + __high2float(acc[mi][ni])) * ws_rem;
                    if constexpr (EPILOGUE_GLU) {
                        val = fp4_apply_glu(val, gate_tmp[int64_t(gn) * M + gm], glu_op, glu_limit);
                    }
                    D_ptr[int64_t(gn) * ldc + gm] = val;
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(W_ptr, y_q, y_d, D_ptr, w_scale_ptr, gate_tmp, M, N, K, nb01, ldc, glu_op, glu_limit);
#endif
}

// ---------------------------------------------------------------------------
// Path 3b (N = 65..256): Pure HFMA2 Register-Tiled GEMM (BM=64, BN=64, BK=32)
// ---------------------------------------------------------------------------
template <bool X_PADDED, bool EPILOGUE_GLU>
__launch_bounds__(256, 2)
static __global__ void fp4_gemm_hfma2_64x64_sm60(
        const uint8_t * __restrict__ W_ptr,
        const uint4   * __restrict__ y_q,
        const float   * __restrict__ y_d,
        float         * __restrict__ D_ptr,
        const float   * __restrict__ w_scale_ptr,
        const float   * __restrict__ gate_tmp,
        int M, int N, int K, int nb01, int ldc,
        ggml_glu_op glu_op, float glu_limit) {
#if NV130
    constexpr int BM = 64, BN = 64;
    const int tid     = threadIdx.x;
    constexpr int GROUP_M = 8;
    const int linear = blockIdx.y * gridDim.x + blockIdx.x;
    const int num_in_group = GROUP_M * gridDim.y;
    const int group_id = linear / num_in_group;
    const int first_m = group_id * GROUP_M;
    const int group_size_m = min(gridDim.x - first_m, GROUP_M);
    const int rem = linear % num_in_group;
    const int block_m = (first_m + (rem % group_size_m)) * BM;
    const int block_n = (rem / group_size_m) * BN;

    __shared__ half2 sW[BM][17];
    __shared__ half2 sY[BN][17];

    half2 acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            acc[i][j] = make_half2(0.0f, 0.0f);

    const float ws     = w_scale_ptr ? __ldg(w_scale_ptr) : 1.0f;
    const float ws_f16 = fp4_safe_ws_f16(ws);
    const float ws_rem = ws / ws_f16;

    const int tm = (tid & 15) * 4;
    const int tn = (tid >> 4) * 4;
    const int n_sub = K >> 4;

    for (int sub_base = 0; sub_base < n_sub; sub_base += 2) {
        if (tid < 128) {
            const int w_row = tid >> 1;
            const int w_sub = tid & 1;
            const int g_sub = sub_base + w_sub;
            const int blk_idx = g_sub >> 2;
            const int sub_in_blk = g_sub & 3;
            if (block_m + w_row < M) {
                uint32_t u0 = 0, u1 = 0;
                float dw = 0.0f;
                if constexpr (X_PADDED) {
                    const super_nvfp4_x4 * sup = reinterpret_cast<const super_nvfp4_x4 *>(W_ptr + int64_t(block_m + w_row) * nb01) + (blk_idx >> 2);
                    const int sb = blk_idx & 3;
                    const uint2 q2 = __ldg(reinterpret_cast<const uint2 *>(sup->qs[sb]) + sub_in_blk);
                    u0 = q2.x; u1 = q2.y;
                    dw = no_fp4_ue4m3_to_float((__ldg(&sup->d[sb]) >> (sub_in_blk * 8)) & 0xFFu);
                } else {
                    const block_nvfp4 * blk = reinterpret_cast<const block_nvfp4 *>(W_ptr + int64_t(block_m + w_row) * nb01) + blk_idx;
                    dw = no_fp4_ue4m3_to_float(__ldg(&blk->d[sub_in_blk]));
                    u0 = __ldg(reinterpret_cast<const uint32_t *>(blk->qs + sub_in_blk * 8 + 0));
                    u1 = __ldg(reinterpret_cast<const uint32_t *>(blk->qs + sub_in_blk * 8 + 4));
                }
                half2 tmp[8];
                fp4_unpack16_eo_exact(u0, u1, tmp);
                const half2 d2 = __float2half2_rn(dw * ws_f16);
                #pragma unroll
                for (int kk = 0; kk < 8; ++kk) {
                    sW[w_row][w_sub * 8 + kk] = __hmul2(tmp[kk], d2);
                }
            } else {
                const half2 z = make_half2(0.0f, 0.0f);
                #pragma unroll
                for (int kk = 0; kk < 8; ++kk) sW[w_row][w_sub * 8 + kk] = z;
            }
        } else {
            const int yt    = tid - 128;
            const int y_n   = yt >> 1;
            const int y_sub = yt & 1;
            const int g_sub = sub_base + y_sub;
            if (block_n + y_n < N) {
                const int64_t y_idx = int64_t(block_n + y_n) * n_sub + g_sub;
                const uint4 q0 = __ldg(&y_q[y_idx * 2 + 0]);
                const uint4 q1 = __ldg(&y_q[y_idx * 2 + 1]);
                const half2 dy = __float2half2_rn(__ldg(&y_d[y_idx]) * (1.0f / 16384.0f));
                sY[y_n][y_sub * 8 + 0] = __hmul2(*reinterpret_cast<const half2 *>(&q0.x), dy);
                sY[y_n][y_sub * 8 + 1] = __hmul2(*reinterpret_cast<const half2 *>(&q0.y), dy);
                sY[y_n][y_sub * 8 + 2] = __hmul2(*reinterpret_cast<const half2 *>(&q0.z), dy);
                sY[y_n][y_sub * 8 + 3] = __hmul2(*reinterpret_cast<const half2 *>(&q0.w), dy);
                sY[y_n][y_sub * 8 + 4] = __hmul2(*reinterpret_cast<const half2 *>(&q1.x), dy);
                sY[y_n][y_sub * 8 + 5] = __hmul2(*reinterpret_cast<const half2 *>(&q1.y), dy);
                sY[y_n][y_sub * 8 + 6] = __hmul2(*reinterpret_cast<const half2 *>(&q1.z), dy);
                sY[y_n][y_sub * 8 + 7] = __hmul2(*reinterpret_cast<const half2 *>(&q1.w), dy);
            } else {
                const half2 z = make_half2(0.0f, 0.0f);
                #pragma unroll
                for (int kk = 0; kk < 8; ++kk) sY[y_n][y_sub * 8 + kk] = z;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            const half2 w0 = sW[tm + 0][kk];
            const half2 w1 = sW[tm + 1][kk];
            const half2 w2 = sW[tm + 2][kk];
            const half2 w3 = sW[tm + 3][kk];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const half2 x = sY[tn + j][kk];
                acc[0][j] = __hfma2(w0, x, acc[0][j]);
                acc[1][j] = __hfma2(w1, x, acc[1][j]);
                acc[2][j] = __hfma2(w2, x, acc[2][j]);
                acc[3][j] = __hfma2(w3, x, acc[3][j]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const int gn = block_n + tn + ni;
        if (gn < N) {
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int gm = block_m + tm + mi;
                if (gm < M) {
                    float val = (__low2float(acc[mi][ni]) + __high2float(acc[mi][ni])) * ws_rem;
                    if constexpr (EPILOGUE_GLU) {
                        val = fp4_apply_glu(val, gate_tmp[int64_t(gn) * M + gm], glu_op, glu_limit);
                    }
                    D_ptr[int64_t(gn) * ldc + gm] = val;
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(W_ptr, y_q, y_d, D_ptr, w_scale_ptr, gate_tmp, M, N, K, nb01, ldc, glu_op, glu_limit);
#endif
}

// ---------------------------------------------------------------------------
// Path 4 (N > 256): Chunked NVFP4->FP16 + cublasGemmEx (CUDA_R_16F)
// ---------------------------------------------------------------------------
static inline void nv130_cublas_hgemm(
        cublasHandle_t handle, int M, int N, int K,
        const half * alpha, const half * A, const half * B,
        const half * beta, half * C) {
    const cublasGemmAlgo_t algo = nv130_select_hgemm_algo(M, N, K);
    cublasStatus_t st = cublasGemmEx(
        handle, CUBLAS_OP_T, CUBLAS_OP_N,
        M, N, K,
        alpha, A, CUDA_R_16F, K, B, CUDA_R_16F, K,
        beta,  C, CUDA_R_16F, M,
        CUDA_R_16F, algo);
    if (st != CUBLAS_STATUS_SUCCESS && algo != CUBLAS_GEMM_DEFAULT) {
        CUBLAS_CHECK(cublasGemmEx(
            handle, CUBLAS_OP_T, CUBLAS_OP_N,
            M, N, K,
            alpha, A, CUDA_R_16F, K, B, CUDA_R_16F, K,
            beta,  C, CUDA_R_16F, M,
            CUDA_R_16F, CUBLAS_GEMM_DEFAULT));
    } else {
        CUBLAS_CHECK(st);
    }
}

// ---------------------------------------------------------------------------
// Exp/16-17 sm_60 NVFP4 Reg-Y + .H0_H0/.H1_H1 (0 PRMT) + Stream-K GEMM (N=9..256)
// ---------------------------------------------------------------------------
#if NV130
static __device__ __forceinline__ void fp4_hfma2_h0h1(uint32_t &c0, uint32_t &c1, uint32_t w_m2, uint32_t y_n2) {
    asm("{\n\t"
        ".reg .b16 h0, h1;\n\t"
        ".reg .b32 y00, y11;\n\t"
        "mov.b32 {h0, h1}, %3;\n\t"
        "mov.b32 y00, {h0, h0};\n\t"
        "mov.b32 y11, {h1, h1};\n\t"
        "fma.rn.f16x2 %0, %2, y00, %0;\n\t"
        "fma.rn.f16x2 %1, %2, y11, %1;\n\t"
        "}"
        : "+r"(c0), "+r"(c1) : "r"(w_m2), "r"(y_n2));
}
#endif

template <int K_CHUNK>
static __global__ void fp4_pack_y_regy_sm60(
        const float * __restrict__ Y, half * __restrict__ Yh, float * __restrict__ Yd,
        int N, int K, int lds) {
#if NV130
    const int n_chunks = K / K_CHUNK;
    const int cid = blockIdx.x;
    const int col = cid / n_chunks;
    const int kc  = cid - col * n_chunks;
    if (col >= N) return;
    const int tid = threadIdx.x;
    const float * src = Y + int64_t(col) * lds + kc * K_CHUNK;
    half * dst = Yh + int64_t(col) * K + kc * K_CHUNK;

    float amax = 0.0f;
    for (int i = tid; i < K_CHUNK; i += 128) amax = fmaxf(amax, fabsf(src[i]));
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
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
    const float sc = sm[0];
    const float inv = 1.0f / sc;
    if (tid == 0) Yd[col * n_chunks + kc] = sc;
    for (int i = tid; i < K_CHUNK; i += 128) dst[i] = __float2half(src[i] * inv);
#else
    GGML_UNUSED_VARS(Y, Yh, Yd, N, K, lds);
#endif
}

static __global__ void fp4_f32_glu_inplace_sm60(
        const float * __restrict__ gate, float * __restrict__ dst,
        int M, int N, int ldc, ggml_glu_op glu_op, float glu_limit) {
#if NV130
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = M * N;
    if (idx >= total) return;
    const int col = idx / M;
    const int row = idx - col * M;
    const float g = gate[int64_t(col) * M + row];
    const float u = dst[int64_t(col) * ldc + row];
    dst[int64_t(col) * ldc + row] = fp4_apply_glu(u, g, glu_op, glu_limit);
#else
    GGML_UNUSED_VARS(gate, dst, M, N, ldc, glu_op, glu_limit);
#endif
}

template <bool X_PADDED, bool FUSE_GATE, int BM, int BN, int THR, int BK, int DB, int K_CHUNK, bool STREAM_K, int MIN_CTAS>
__launch_bounds__(THR, MIN_CTAS)
static __global__ void fp4_gemm_regy_sm60(
        const uint8_t * __restrict__ W,
        const half    * __restrict__ Yh,
        const float   * __restrict__ Yd,
        float         * __restrict__ D,
        const float   * __restrict__ w_scale_ptr,
        const float   * __restrict__ gate_tmp,
        int M, int N, int K, int nb01, int ldc, int n_ctas,
        ggml_glu_op glu_op, float glu_limit) {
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

    const float ws     = w_scale_ptr ? __ldg(w_scale_ptr) : 1.0f;
    const float ws_f16 = fp4_safe_ws_f16_sm(ws);
    const float ws_rem = ws / ws_f16;

    const int tiles_m = (M + BM - 1) / BM, tiles_n = (N + BN - 1) / BN;
    const int n_chunks = K / K_CHUNK, total_work = tiles_m * tiles_n * n_chunks;

    int w_start, w_end;
    if constexpr (STREAM_K) {
        w_start = (total_work * (int)blockIdx.x) / n_ctas;
        w_end   = (total_work * ((int)blockIdx.x + 1)) / n_ctas;
    } else {
        constexpr int GROUP_M = 8;
        const int linear = blockIdx.y * gridDim.x + blockIdx.x;
        const int num_in_grp = GROUP_M * gridDim.y;
        const int grp_id = linear / num_in_grp, first_m = grp_id * GROUP_M;
        const int grp_sz = min((int)gridDim.x - first_m, GROUP_M), rem = linear % num_in_grp;
        const int tile_id = (rem / grp_sz) * tiles_m + (first_m + (rem % grp_sz));
        w_start = tile_id * n_chunks; w_end = w_start + n_chunks;
    }

    int cur_w = w_start;
    while (cur_w < w_end) {
        const int tile_id = cur_w / n_chunks;
        const int kc_start = cur_w - tile_id * n_chunks;
        const int kc_end = min(w_end, (tile_id + 1) * n_chunks) - tile_id * n_chunks;
        const bool is_full = (!STREAM_K) || (kc_start == 0 && kc_end == n_chunks);
        const int blk_m = (tile_id % tiles_m) * BM, blk_n = (tile_id / tiles_m) * BN;

        const uint8_t * W_ptr = (blk_m + w_r < M) ? (W + int64_t(blk_m + w_r) * nb01) : nullptr;
        const half * Yp0 = (blk_n + y_col0 + 0 < N) ? (Yh + int64_t(blk_n + y_col0 + 0) * K + y_k0) : nullptr;
        const half * Yp1 = (blk_n + y_col0 + 1 < N) ? (Yh + int64_t(blk_n + y_col0 + 1) * K + y_k0) : nullptr;

        uint32_t h_acc[4][TN]; float f_acc[8][TN];
        #pragma unroll
        for (int i = 0; i < 4; ++i) for (int j = 0; j < TN; ++j) h_acc[i][j] = 0u;
        #pragma unroll
        for (int i = 0; i < 8; ++i) for (int j = 0; j < TN; ++j) f_acc[i][j] = 0.0f;

        uint2 w_q[W_ITERS]; float w_d[W_ITERS]; int w_k[W_ITERS];
        uint32_t y_reg[K_PER_LANE];

        auto load_w = [&](int kt) {
            #pragma unroll
            for (int w = 0; w < W_ITERS; ++w) {
                const int k0 = kt * BK + ((THR == 128) ? (w_h * 8) : (w * 8));
                w_k[w] = k0;
                if (!W_ptr) { w_q[w] = make_uint2(0, 0); w_d[w] = 0.0f; continue; }
                const int g_sub = k0 >> 4;
                const int blk_idx = g_sub >> 2, sub_in_blk = g_sub & 3;
                if constexpr (X_PADDED) {
                    const super_nvfp4_x4 * sup = reinterpret_cast<const super_nvfp4_x4 *>(W_ptr) + (blk_idx >> 2);
                    const int sb = blk_idx & 3;
                    w_q[w] = __ldg(reinterpret_cast<const uint2 *>(sup->qs[sb]) + sub_in_blk);
                    w_d[w] = no_fp4_ue4m3_to_float(uint8_t((__ldg(&sup->d[sb]) >> (sub_in_blk * 8)) & 0xFFu)) * ws_f16;
                } else {
                    const block_nvfp4 * blk = reinterpret_cast<const block_nvfp4 *>(W_ptr) + blk_idx;
                    w_q[w].x = __ldg(reinterpret_cast<const uint32_t *>(blk->qs + sub_in_blk * 8 + 0));
                    w_q[w].y = __ldg(reinterpret_cast<const uint32_t *>(blk->qs + sub_in_blk * 8 + 4));
                    w_d[w] = no_fp4_ue4m3_to_float(__ldg(&blk->d[sub_in_blk])) * ws_f16;
                }
            }
        };
        auto store_w = [&](int st) {
            const uint32_t k16384 = 0x74007400u;
            #pragma unroll
            for (int w = 0; w < W_ITERS; ++w) {
                const int k_off = (THR == 128) ? (w_h * 8) : (w * 8);
                const uint32_t q[2] = {w_q[w].x, w_q[w].y};
                const half2 sc_d = __float2half2_rn(w_d[w]);
                const bool is_hi8 = (w_k[w] & 8) != 0;
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    half2 le, lo, he, ho; no_fp4_e2m1x8_to_half2x4_eo_raw(q[i], le, lo, he, ho);
                    half2 h0 = __hmul2(__hmul2(is_hi8 ? he : le, *reinterpret_cast<const half2 *>(&k16384)), sc_d);
                    half2 h1 = __hmul2(__hmul2(is_hi8 ? ho : lo, *reinterpret_cast<const half2 *>(&k16384)), sc_d);
                    const half * p0 = reinterpret_cast<const half *>(&h0);
                    const half * p1 = reinterpret_cast<const half *>(&h1);
                    sW[st][k_off + i*4 + 0][w_r] = p0[0]; sW[st][k_off + i*4 + 1][w_r] = p1[0];
                    sW[st][k_off + i*4 + 2][w_r] = p0[1]; sW[st][k_off + i*4 + 3][w_r] = p1[1];
                }
            }
        };
        auto load_y = [&](int kt) {
            const int koff = kt * BK;
            if constexpr (K_PER_LANE == 8) {
                uint4 r0 = Yp0 ? __ldg(reinterpret_cast<const uint4 *>(Yp0 + koff)) : make_uint4(0,0,0,0);
                uint4 r1 = Yp1 ? __ldg(reinterpret_cast<const uint4 *>(Yp1 + koff)) : make_uint4(0,0,0,0);
                const uint32_t a[4] = {r0.x, r0.y, r0.z, r0.w}, b[4] = {r1.x, r1.y, r1.z, r1.w};
                #pragma unroll
                for (int t = 0; t < 4; ++t) { y_reg[t*2+0]=__byte_perm(a[t],b[t],0x5410); y_reg[t*2+1]=__byte_perm(a[t],b[t],0x7632); }
            } else if constexpr (K_PER_LANE == 4) {
                uint2 r0 = Yp0 ? __ldg(reinterpret_cast<const uint2 *>(Yp0 + koff)) : make_uint2(0,0);
                uint2 r1 = Yp1 ? __ldg(reinterpret_cast<const uint2 *>(Yp1 + koff)) : make_uint2(0,0);
                y_reg[0]=__byte_perm(r0.x,r1.x,0x5410); y_reg[1]=__byte_perm(r0.x,r1.x,0x7632);
                y_reg[2]=__byte_perm(r0.y,r1.y,0x5410); y_reg[3]=__byte_perm(r0.y,r1.y,0x7632);
            } else {
                uint32_t r0 = Yp0 ? __ldg(reinterpret_cast<const uint32_t *>(Yp0 + koff)) : 0u;
                uint32_t r1 = Yp1 ? __ldg(reinterpret_cast<const uint32_t *>(Yp1 + koff)) : 0u;
                y_reg[0]=__byte_perm(r0,r1,0x5410); y_reg[1]=__byte_perm(r0,r1,0x7632);
            }
        };
        auto comp = [&](int st) {
            uint4 wr[2]; wr[0] = *reinterpret_cast<const uint4 *>(&sW[st][0][tm_base]);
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
                    for (int i = 0; i < 4; ++i) fp4_hfma2_h0h1(h_acc[i][p*2+0], h_acc[i][p*2+1], wv[i], yp);
                }
            }
        };

        for (int kc = kc_start; kc < kc_end; ++kc) {
            const int kt0 = kc * TPC;
            if constexpr (DB == 1) {
                load_w(kt0); store_w(0); load_y(kt0); __syncthreads();
                for (int ti = 0; ti < TPC; ++ti) {
                    const int st = ti & 1, nst = st ^ 1;
                    if (ti + 1 < TPC) load_w(kt0 + ti + 1);
                    comp(st);
                    if (ti + 1 < TPC) { store_w(nst); load_y(kt0 + ti + 1); __syncthreads(); }
                }
            } else {
                for (int ti = 0; ti < TPC; ++ti) {
                    load_w(kt0 + ti); store_w(0); load_y(kt0 + ti); __syncthreads();
                    comp(0);
                    if (ti + 1 < TPC) __syncthreads();
                }
            }
            #pragma unroll
            for (int j = 0; j < TN; ++j) {
                const int col = blk_n + tn_base + j;
                const float sc = (col < N) ? (__ldg(&Yd[col * n_chunks + kc]) * ws_rem) : 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 f2 = __half22float2(*reinterpret_cast<const half2 *>(&h_acc[i][j]));
                    f_acc[i*2+0][j] += f2.x * sc; f_acc[i*2+1][j] += f2.y * sc; h_acc[i][j] = 0u;
                }
            }
            if (kc + 1 < kc_end) __syncthreads();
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
                            val = fp4_apply_glu(val, gate_tmp[int64_t(col) * M + row], glu_op, glu_limit);
                        }
                        if (is_full) D[int64_t(col) * ldc + row] = val;
                        else atomicAdd(&D[int64_t(col) * ldc + row], val);
                    }
                }
            }
        }
        cur_w = (tile_id + 1) * n_chunks;
    }
#else
    GGML_UNUSED_VARS(W, Yh, Yd, D, w_scale_ptr, gate_tmp, M, N, K, nb01, ldc, n_ctas, glu_op, glu_limit);
#endif
}

__launch_bounds__(256)
static __global__ void fp4_f32_to_f16_sm60(
        const float * __restrict__ src,
        half2       * __restrict__ dst,
        int N_chunk, int K, int lds) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int k2 = K >> 1;
    const int total = N_chunk * k2;
    if (idx >= total) return;
    const int n = idx / k2;
    const int c = idx % k2;
    const float2 v = *reinterpret_cast<const float2 *>(src + int64_t(n) * lds + c * 2);
    dst[idx] = __float22half2_rn(v);
}

__launch_bounds__(256)
static __global__ void fp4_f32_to_f16_vec4_sm60(
        const float * __restrict__ src,
        uint2       * __restrict__ dst,
        int K4, int lds) {
    const int c4 = blockIdx.x * blockDim.x + threadIdx.x;
    if (c4 >= K4) return;
    const int n = blockIdx.y;
    const float4 v = reinterpret_cast<const float4 *>(src + int64_t(n) * lds)[c4];
    const half2 h0 = __float22half2_rn(make_float2(v.x, v.y));
    const half2 h1 = __float22half2_rn(make_float2(v.z, v.w));
    uint2 out;
    out.x = *reinterpret_cast<const uint32_t *>(&h0);
    out.y = *reinterpret_cast<const uint32_t *>(&h1);
    dst[int64_t(n) * K4 + c4] = out;
}

template <bool X_PADDED>
__launch_bounds__(256)
static __global__ void nvfp4_to_fp16_sm60(
        const uint8_t * __restrict__ W_ptr,
        half2         * __restrict__ W_f16,
        const float   * __restrict__ w_scale_ptr,
        int M_chunk, int K, int nb01) {
    __shared__ uint4 smem_out[8][64];
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int warp_base = (blockIdx.x * 8 + warp_id) * 32;
    const int idx = warp_base + lane_id;
    const int n_sub = K >> 4;
    const int total_subs = M_chunk * n_sub;
    if (warp_base >= total_subs) return;

    if (idx < total_subs) {
        const int m = idx / n_sub;
        const int g_sub = idx - m * n_sub;
        const int blk_idx = g_sub >> 2;
        const int sub_in_blk = g_sub & 3;
        const float ws_f16 = fp4_safe_ws_f16(w_scale_ptr ? __ldg(w_scale_ptr) : 1.0f);
        uint32_t u0 = 0, u1 = 0;
        float dw = 0.0f;
        if constexpr (X_PADDED) {
            const super_nvfp4_x4 * sup = reinterpret_cast<const super_nvfp4_x4 *>(W_ptr + int64_t(m) * nb01) + (blk_idx >> 2);
            const int sb = blk_idx & 3;
            const uint2 q2 = __ldg(reinterpret_cast<const uint2 *>(sup->qs[sb]) + sub_in_blk);
            u0 = q2.x; u1 = q2.y;
            dw = no_fp4_ue4m3_to_float((__ldg(&sup->d[sb]) >> (sub_in_blk * 8)) & 0xFFu);
        } else {
            const block_nvfp4 * blk = reinterpret_cast<const block_nvfp4 *>(W_ptr + int64_t(m) * nb01) + blk_idx;
            dw = no_fp4_ue4m3_to_float(__ldg(&blk->d[sub_in_blk]));
            u0 = __ldg(reinterpret_cast<const uint32_t *>(blk->qs + sub_in_blk * 8 + 0));
            u1 = __ldg(reinterpret_cast<const uint32_t *>(blk->qs + sub_in_blk * 8 + 4));
        }
        half2 lo01, lo23, hi01, hi23;
        no_fp4_e2m1x8_to_half2x4(u0, lo01, lo23, hi01, hi23);
        half2 lo45, lo67, hi45, hi67;
        no_fp4_e2m1x8_to_half2x4(u1, lo45, lo67, hi45, hi67);
        const half2 d2 = __float2half2_rn(dw * ws_f16);
        const half2 o0 = __hmul2(lo01, d2);
        const half2 o1 = __hmul2(lo23, d2);
        const half2 o2 = __hmul2(lo45, d2);
        const half2 o3 = __hmul2(lo67, d2);
        const half2 o4 = __hmul2(hi01, d2);
        const half2 o5 = __hmul2(hi23, d2);
        const half2 o6 = __hmul2(hi45, d2);
        const half2 o7 = __hmul2(hi67, d2);
        uint4 v0, v1;
        v0.x = *reinterpret_cast<const uint32_t *>(&o0);
        v0.y = *reinterpret_cast<const uint32_t *>(&o1);
        v0.z = *reinterpret_cast<const uint32_t *>(&o2);
        v0.w = *reinterpret_cast<const uint32_t *>(&o3);
        v1.x = *reinterpret_cast<const uint32_t *>(&o4);
        v1.y = *reinterpret_cast<const uint32_t *>(&o5);
        v1.z = *reinterpret_cast<const uint32_t *>(&o6);
        v1.w = *reinterpret_cast<const uint32_t *>(&o7);
        smem_out[warp_id][lane_id * 2 + 0] = v0;
        smem_out[warp_id][lane_id * 2 + 1] = v1;
    }
    __syncwarp();
    uint4 * dst_u4 = reinterpret_cast<uint4 *>(W_f16) + int64_t(warp_base) * 2;
    if (warp_base + 32 <= total_subs) {
        dst_u4[lane_id]      = smem_out[warp_id][lane_id];
        dst_u4[lane_id + 32] = smem_out[warp_id][lane_id + 32];
    } else {
        const int valid_u4 = (total_subs - warp_base) * 2;
        if (lane_id < valid_u4)      dst_u4[lane_id]      = smem_out[warp_id][lane_id];
        if (lane_id + 32 < valid_u4) dst_u4[lane_id + 32] = smem_out[warp_id][lane_id + 32];
    }
}

__launch_bounds__(256)
static __global__ void fp4_f16_to_f32_scale_sm60(
        const half  * __restrict__ D_f16,
        float       * __restrict__ D_f32,
        const float * __restrict__ w_scale_ptr,
        int M_chunk, int N_chunk, int ldd) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = M_chunk * N_chunk;
    if (idx >= total) return;
    const int m = idx % M_chunk;
    const int n = idx / M_chunk;
    const float ws = w_scale_ptr ? __ldg(w_scale_ptr) : 1.0f;
    const float ws_rem = ws / fp4_safe_ws_f16(ws);
    D_f32[int64_t(n) * ldd + m] = __half2float(D_f16[idx]) * ws_rem;
}

__launch_bounds__(256)
static __global__ void fp4_f16_to_f32_scale_vec4_sm60(
        const half  * __restrict__ D_f16,
        float       * __restrict__ D_f32,
        const float * __restrict__ w_scale_ptr,
        int M_chunk, int ldd) {
    const int m4 = blockIdx.x * blockDim.x + threadIdx.x;
    if (m4 >= (M_chunk >> 2)) return;
    const int n = blockIdx.y;
    const float ws = w_scale_ptr ? __ldg(w_scale_ptr) : 1.0f;
    const float ws_rem = ws / fp4_safe_ws_f16(ws);
    const uint2 d2 = reinterpret_cast<const uint2 *>(D_f16 + int64_t(n) * M_chunk)[m4];
    const float2 f0 = __half22float2(*reinterpret_cast<const half2 *>(&d2.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const half2 *>(&d2.y));
    reinterpret_cast<float4 *>(D_f32 + int64_t(n) * ldd)[m4] =
        make_float4(f0.x * ws_rem, f0.y * ws_rem, f1.x * ws_rem, f1.y * ws_rem);
}

__launch_bounds__(256)
static __global__ void fp4_f16_glu_to_f32_sm60(
        const half  * __restrict__ D_f16,
        const half  * __restrict__ G_f16,
        float       * __restrict__ D_f32,
        const float * __restrict__ w_scale_ptr,
        const float * __restrict__ g_scale_ptr,
        int M_chunk, int N_chunk, int ldd,
        ggml_glu_op glu_op, float glu_limit) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = M_chunk * N_chunk;
    if (idx >= total) return;
    const int m = idx % M_chunk;
    const int n = idx / M_chunk;
    const float ws = w_scale_ptr ? __ldg(w_scale_ptr) : 1.0f;
    const float gs = g_scale_ptr ? __ldg(g_scale_ptr) : 1.0f;
    const float x = __half2float(D_f16[idx]) * (ws / fp4_safe_ws_f16(ws));
    const float g = __half2float(G_f16[idx]) * (gs / fp4_safe_ws_f16(gs));
    D_f32[int64_t(n) * ldd + m] = fp4_apply_glu(x, g, glu_op, glu_limit);
}

__launch_bounds__(256)
static __global__ void fp4_f16_glu_to_f32_vec4_sm60(
        const half  * __restrict__ D_f16,
        const half  * __restrict__ G_f16,
        float       * __restrict__ D_f32,
        const float * __restrict__ w_scale_ptr,
        const float * __restrict__ g_scale_ptr,
        int M_chunk, int ldd,
        ggml_glu_op glu_op, float glu_limit) {
    const int m4 = blockIdx.x * blockDim.x + threadIdx.x;
    if (m4 >= (M_chunk >> 2)) return;
    const int n = blockIdx.y;
    const float ws = w_scale_ptr ? __ldg(w_scale_ptr) : 1.0f;
    const float gs = g_scale_ptr ? __ldg(g_scale_ptr) : 1.0f;
    const float ws_rem = ws / fp4_safe_ws_f16(ws);
    const float gs_rem = gs / fp4_safe_ws_f16(gs);
    const uint2 d2 = reinterpret_cast<const uint2 *>(D_f16 + int64_t(n) * M_chunk)[m4];
    const uint2 g2 = reinterpret_cast<const uint2 *>(G_f16 + int64_t(n) * M_chunk)[m4];
    const float2 fx0 = __half22float2(*reinterpret_cast<const half2 *>(&d2.x));
    const float2 fx1 = __half22float2(*reinterpret_cast<const half2 *>(&d2.y));
    const float2 fg0 = __half22float2(*reinterpret_cast<const half2 *>(&g2.x));
    const float2 fg1 = __half22float2(*reinterpret_cast<const half2 *>(&g2.y));
    reinterpret_cast<float4 *>(D_f32 + int64_t(n) * ldd)[m4] = make_float4(
        fp4_apply_glu(fx0.x * ws_rem, fg0.x * gs_rem, glu_op, glu_limit),
        fp4_apply_glu(fx0.y * ws_rem, fg0.y * gs_rem, glu_op, glu_limit),
        fp4_apply_glu(fx1.x * ws_rem, fg1.x * gs_rem, glu_op, glu_limit),
        fp4_apply_glu(fx1.y * ws_rem, fg1.y * gs_rem, glu_op, glu_limit));
}

void ggml_cuda_nv130_f16_glu_to_f32(
        const half * d_f16, const half * g_f16, float * dst_f32,
        int M, int N, int ldd, ggml_glu_op glu_op, float glu_limit, cudaStream_t stream) {
    const bool vec4_out = ((M & 3) == 0) && ((ldd & 3) == 0) &&
                          ((reinterpret_cast<uintptr_t>(dst_f32) & 15) == 0);
    if (vec4_out) {
        dim3 grid_o((unsigned int) (((M >> 2) + 255) / 256), (unsigned int) N);
        fp4_f16_glu_to_f32_vec4_sm60<<<grid_o, 256, 0, stream>>>(
            d_f16, g_f16, dst_f32, nullptr, nullptr, M, ldd, glu_op, glu_limit);
    } else {
        const int total_out = M * N;
        fp4_f16_glu_to_f32_sm60<<<(unsigned int) ((total_out + 255) / 256), 256, 0, stream>>>(
            d_f16, g_f16, dst_f32, nullptr, nullptr, M, N, ldd, glu_op, glu_limit);
    }
}

// ---------------------------------------------------------------------------
// MXFP4 Path 1 (N == 1) & Path 2 (N = 2..8): Barrier-Free __ldg-Cached Y
// ---------------------------------------------------------------------------
template <bool X_PADDED, bool HAS_GATE>
__launch_bounds__(128, 6)
static __global__ void mxfp4_gemv_hfma2_sm60(
        const uint8_t * __restrict__ W_ptr,
        const uint8_t * __restrict__ G_ptr,
        const uint4   * __restrict__ y_q,
        const float   * __restrict__ y_d,
        float         * __restrict__ D_ptr,
        int M, int K, int nb01,
        ggml_glu_op glu_op, float glu_limit) {
#if NV130
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    constexpr int ROWS_PER_WARP = HAS_GATE ? 2 : 4;
    const int row0 = (blockIdx.x * 4 + warp_id) * ROWS_PER_WARP;
    if (row0 >= M) return;

    float acc[ROWS_PER_WARP]   = {0.0f};
    float acc_g[ROWS_PER_WARP] = {0.0f};
    const int n_b32 = K >> 5;

    for (int b32 = lane_id; b32 < n_b32; b32 += 32) {
        const int sub0 = b32 << 1;
        half2 yh0[8], yh1[8];
        uint4 * y0_u4 = reinterpret_cast<uint4 *>(yh0);
        uint4 * y1_u4 = reinterpret_cast<uint4 *>(yh1);
        y0_u4[0] = __ldg(&y_q[sub0 * 2 + 0]);
        y0_u4[1] = __ldg(&y_q[sub0 * 2 + 1]);
        y1_u4[0] = __ldg(&y_q[sub0 * 2 + 2]);
        y1_u4[1] = __ldg(&y_q[sub0 * 2 + 3]);
        const float2 dy01 = __ldg(reinterpret_cast<const float2 *>(y_d + sub0));

        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            const int row = row0 + r;
            if (row < M) {
                half2 w0[8], w1[8];
                float dw;
                mxfp4_unpack32_eo<X_PADDED>(W_ptr + int64_t(row) * nb01, b32, w0, w1, dw);
                acc[r] += (fp4_dot16_w_y(w0, yh0) * dy01.x + fp4_dot16_w_y(w1, yh1) * dy01.y) * dw;
                if constexpr (HAS_GATE) {
                    float dg;
                    mxfp4_unpack32_eo<X_PADDED>(G_ptr + int64_t(row) * nb01, b32, w0, w1, dg);
                    acc_g[r] += (fp4_dot16_w_y(w0, yh0) * dy01.x + fp4_dot16_w_y(w1, yh1) * dy01.y) * dg;
                }
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        acc[r] = warp_reduce_sum<32>(acc[r]);
        if constexpr (HAS_GATE) acc_g[r] = warp_reduce_sum<32>(acc_g[r]);
        if (lane_id == 0 && row0 + r < M) {
            float val = acc[r];
            if constexpr (HAS_GATE) val = fp4_apply_glu(val, acc_g[r], glu_op, glu_limit);
            D_ptr[row0 + r] = val;
        }
    }
#else
    GGML_UNUSED_VARS(W_ptr, G_ptr, y_q, y_d, D_ptr, M, K, nb01, glu_op, glu_limit);
#endif
}

template <int BN, bool X_PADDED, bool HAS_GATE, bool SPLIT_K>
__launch_bounds__(128, (BN == 8) ? 2 : 4)
static __global__ void mxfp4_gemm_vec_sm60(
        const uint8_t * __restrict__ W_ptr,
        const uint8_t * __restrict__ G_ptr,
        const uint4   * __restrict__ y_q,
        const float   * __restrict__ y_d,
        float         * __restrict__ D_ptr,
        int M, int N, int K, int nb01, int ldc,
        ggml_glu_op glu_op, float glu_limit, int split_k) {
#if NV130
    constexpr int ROWS_PER_WARP = (HAS_GATE && BN == 8) ? 1 : ((HAS_GATE || BN == 8) ? 2 : 4);
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int row0    = (blockIdx.x * 4 + warp_id) * ROWS_PER_WARP;
    if (row0 >= M) return;

    const int sk    = SPLIT_K ? blockIdx.z : 0;
    const int n_b32 = K >> 5;
    const int n_sub = K >> 4;
    const int total_steps = (n_b32 + 31) >> 5;
    const int s0 = SPLIT_K ? ((total_steps * sk) / split_k) : 0;
    const int s1 = SPLIT_K ? ((total_steps * (sk + 1)) / split_k) : total_steps;

    float acc[ROWS_PER_WARP][BN]   = {{0.0f}};
    float acc_g[ROWS_PER_WARP][BN] = {{0.0f}};

    for (int step = s0; step < s1; ++step) {
        const int g_b32 = (step << 5) + lane_id;
        if (g_b32 >= n_b32) break;

        half2 yh0[BN][8], yh1[BN][8];
        float2 dy01[BN];
        #pragma unroll
        for (int j = 0; j < BN; ++j) {
            if (j < N) {
                const int64_t sub0 = int64_t(j) * n_sub + (g_b32 << 1);
                uint4 * y0_u4 = reinterpret_cast<uint4 *>(yh0[j]);
                uint4 * y1_u4 = reinterpret_cast<uint4 *>(yh1[j]);
                y0_u4[0] = __ldg(&y_q[sub0 * 2 + 0]);
                y0_u4[1] = __ldg(&y_q[sub0 * 2 + 1]);
                y1_u4[0] = __ldg(&y_q[sub0 * 2 + 2]);
                y1_u4[1] = __ldg(&y_q[sub0 * 2 + 3]);
                dy01[j] = __ldg(reinterpret_cast<const float2 *>(y_d + sub0));
            }
        }

        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            const int row = row0 + r;
            if (row < M) {
                half2 w0[8], w1[8];
                float dw;
                mxfp4_unpack32_eo<X_PADDED>(W_ptr + int64_t(row) * nb01, g_b32, w0, w1, dw);
                #pragma unroll
                for (int j = 0; j < BN; ++j) {
                    if (j < N) {
                        acc[r][j] += (fp4_dot16_w_y(w0, yh0[j]) * dy01[j].x + fp4_dot16_w_y(w1, yh1[j]) * dy01[j].y) * dw;
                    }
                }
                if constexpr (HAS_GATE) {
                    float dg;
                    mxfp4_unpack32_eo<X_PADDED>(G_ptr + int64_t(row) * nb01, g_b32, w0, w1, dg);
                    #pragma unroll
                    for (int j = 0; j < BN; ++j) {
                        if (j < N) {
                            acc_g[r][j] += (fp4_dot16_w_y(w0, yh0[j]) * dy01[j].x + fp4_dot16_w_y(w1, yh1[j]) * dy01[j].y) * dg;
                        }
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        #pragma unroll
        for (int j = 0; j < BN; ++j) {
            float v  = warp_reduce_sum<32>(acc[r][j]);
            float gv = HAS_GATE ? warp_reduce_sum<32>(acc_g[r][j]) : 0.0f;
            if (lane_id == 0 && row0 + r < M && j < N) {
                float val = v;
                if constexpr (HAS_GATE) val = fp4_apply_glu(val, gv, glu_op, glu_limit);
                if constexpr (SPLIT_K) {
                    if (s0 < s1) atomicAdd(&D_ptr[int64_t(j) * ldc + row0 + r], val);
                } else {
                    D_ptr[int64_t(j) * ldc + row0 + r] = val;
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(W_ptr, G_ptr, y_q, y_d, D_ptr, M, N, K, nb01, ldc, glu_op, glu_limit, split_k);
#endif
}

bool ggml_cuda_mul_mat_fp4(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const ggml_tensor * weight_scale,
        const ggml_tensor * gate, const ggml_tensor * gate_scale,
        ggml_glu_op glu_op, float glu_limit) {
    if (!nv_opt_fp4()) {
        return false;
    }

    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!nv_is_130(cc)) {
        return false;
    }

    const bool is_mxfp4 = (src0->type == GGML_TYPE_MXFP4);
    if ((src0->type != GGML_TYPE_NVFP4 && !is_mxfp4) ||
            src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }

    GGML_TENSOR_BINARY_OP_LOCALS;
    const int k_align = is_mxfp4 ? 32 : 64;
    if (ne00 % k_align != 0 || nb00 != ggml_type_size(src0->type) || nb10 != sizeof(float) ||
            nb0 != sizeof(float) || !ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) ||
            !ggml_is_contiguous(dst) || ne02 != 1 || ne03 != 1 || ne12 != 1 || ne13 != 1) {
        return false;
    }
    if (!ggml_cuda_is_aligned(src1, 16) || (nb11 % 16) != 0 || (nb12 % 16) != 0) {
        return false;
    }
    if (!is_mxfp4 && (!ggml_cuda_is_aligned(src0, 4) || (nb01 % 4) != 0)) {
        return false;
    }

    static const bool fp4_opt = []() {
        const char * e = getenv("GGML_FP4_OPT");
        return e == nullptr || e[0] != '0';
    }();
    static const int64_t max_tiled_n = []() {
        const char * e = getenv("GGML_FP4_TILED_MAX_N");
        return (e && e[0]) ? std::max<int64_t>(0, atol(e)) : 2048;
    }();
    const bool allow_fp16_acc = fp4_opt && !is_mxfp4 &&
                                !ggml_cuda_info().devices[ctx.device].prefer_fp32_acc &&
                                ggml_prec_get_acc(dst) != GGML_PREC_F32;
    if (!allow_fp16_acc && ne11 > max_tiled_n) {
        return false;
    }

    const bool has_gate = gate != nullptr;
    if (has_gate) {
        static const bool fuse_glu_enabled = []() {
            const char * e = getenv("GGML_CUDA_FP4_FUSE_GLU");
            return e == nullptr || e[0] != '0';
        }();
        if (!fuse_glu_enabled) {
            return false;
        }
        if (gate->type != src0->type || !ggml_are_same_shape(gate, src0) || !ggml_are_same_stride(gate, src0)) {
            return false;
        }
        if (!is_mxfp4 && !ggml_cuda_is_aligned(gate, 4)) {
            return false;
        }
    }

    cudaStream_t stream = ctx.stream();
    bool x_padded = false;
    const void * w_ptr = ggml_cuda_get_padded_weight(src0, stream, &x_padded);
    const void * g_ptr = nullptr;
    if (has_gate) {
        bool g_padded = false;
        g_ptr = ggml_cuda_get_padded_weight(gate, stream, &g_padded);
        if (g_padded != x_padded) {
            return false;
        }
    }
    const int pad_k_align = is_mxfp4 ? 128 : 256;
    if (x_padded && (ne00 % pad_k_align != 0)) {
        return false;
    }

    const float * w_scale_ptr = weight_scale ? (const float *) weight_scale->data : nullptr;
    const float * g_scale_ptr = (has_gate && gate_scale) ? (const float *) gate_scale->data : nullptr;

    static const int64_t regy_max_n = []() {
        const char * e = getenv("NV_OPT_REGY_MAX_N");
        return (e && e[0]) ? std::max<int64_t>(0, atol(e)) : 256;
    }();
    static const int64_t regy_min_n = []() {
        const char * e = getenv("NV_OPT_REGY_MIN_N");
        return (e && e[0]) ? std::max<int64_t>(1, atol(e)) : 16;
    }();
    static const int regy_force_ch = []() {
        const char * e = getenv("NV_OPT_REGY_FORCE_CH");
        return (e && e[0]) ? atoi(e) : -1;
    }();
    static const int regy_sk_min_tiles = []() {
        const char * e = getenv("NV_OPT_REGY_SK_MIN_TILES");
        return (e && e[0]) ? std::max<int>(0, atoi(e)) : 224;
    }();
    static const bool regy_ypackc = nv_env_enabled("NV_OPT_YPACKC") && nv_env_enabled("NV_OPT_REGY_YPACKC");

    static thread_local int tl_force_fp4_path = -1;
    if (tl_force_fp4_path == -1 && regy_force_ch >= 0 && allow_fp16_acc && !is_mxfp4 && (ne00 % 256 == 0)) {
        tl_force_fp4_path = (regy_force_ch == 0) ? 0 : ((regy_force_ch == 1) ? 2 : 1);
        const bool ok = ggml_cuda_mul_mat_fp4(ctx, src0, src1, dst, weight_scale, gate, gate_scale, glu_op, glu_limit);
        tl_force_fp4_path = -1;
        return ok;
    }
    if (tl_force_fp4_path == -1 && nv130_autotune::enabled() && allow_fp16_acc && !is_mxfp4 &&
            ne11 >= regy_min_n && ne11 <= std::max<int64_t>(512, regy_max_n) && (ne00 % 256 == 0) && ctx.cublas_handle() != nullptr) {
        const nv130_autotune::Key key{4, (int) src0->type, (int) ne01, (int) ne11, (int) ne00,
                                      (has_gate ? 1 : 0) | (x_padded ? 2 : 0)};
        const int def_ch = (ne11 > 256) ? 1 : ((ne11 >= 65) ? 0 : 2);
        int best_ch = def_ch;
        if (!nv130_autotune::Cache::instance().lookup(key, best_ch)) {
            ggml_cuda_pool_alloc<float> scratch(ctx.pool(), ggml_nelements(dst));
            ggml_tensor dst_tmp = *dst;
            dst_tmp.data = scratch.get();
            best_ch = nv130_autotune::select_or_tune(key, 3, def_ch, stream, [&](int c) {
                if (c == 0 && ne11 > regy_max_n) return false;
                if (c == 2 && ne11 > 256) return false;
                tl_force_fp4_path = c;
                const bool ok = ggml_cuda_mul_mat_fp4(ctx, src0, src1, &dst_tmp, weight_scale, gate, gate_scale, glu_op, glu_limit);
                tl_force_fp4_path = -1;
                return ok;
            });
        }
        tl_force_fp4_path = best_ch;
        const bool ok = ggml_cuda_mul_mat_fp4(ctx, src0, src1, dst, weight_scale, gate, gate_scale, glu_op, glu_limit);
        tl_force_fp4_path = -1;
        return ok;
    }

    // Path 4 (N > regy_max_n, NVFP4): Chunked NVFP4->FP16 + cublasGemmEx (CUDA_R_16F)
    if (allow_fp16_acc && ((tl_force_fp4_path == 1) || (tl_force_fp4_path == -1 && ne11 > regy_max_n)) &&
            ctx.cublas_handle() != nullptr && (ne00 % 2 == 0)) {
        const int M = (int) ne01;
        const int N = (int) ne11;
        const int K = (int) ne00;
        const int ldd = (int) (nb1 / sizeof(float));
        const int lds = (int) (nb11 / sizeof(float));
        const int N_chunk = 2048;
        const int nc_max  = std::min(N, N_chunk);
        // Adaptive balanced M_chunk: with explicit sm_60 ALGO2/3/6, M=5120 hits 16.0 TF and
        // M=6144 hits 14.8 TF in a single chunk (96 MiB budget for N<=1024, 128 MiB for N>1024).
        const size_t bytes_per_m = ((size_t) K + (size_t) (has_gate ? 2 : 1) * nc_max) * sizeof(half);
        const size_t chunk_budget = (nc_max <= 1024) ? (96ULL * 1024 * 1024) : (160ULL * 1024 * 1024);
        int max_m_raw = std::max<int>(128, (int) (chunk_budget / std::max<size_t>(1, bytes_per_m)));
        const int max_m = std::max<int>(128, max_m_raw & ~127);
        const int n_mchunks = (M + max_m - 1) / max_m;
        const int M_chunk = std::min(M, ((M + n_mchunks - 1) / n_mchunks + 127) & ~127);
        const int mc_max  = std::min(M, M_chunk);

        // 1-slot lazy x_f16 cache for single-N-chunk sibling ops (e.g. wqkv+wqkv_gate, wq+wk+wv).
        const size_t x_f16_bytes = (size_t) nc_max * K * sizeof(half);
        const bool can_cache_x = (N <= N_chunk) && (ctx.curr_stream_no == 0) &&
                                 (x_f16_bytes <= ggml_backend_cuda_context::FP4_X_F16_CACHE_MAX_BYTES);
        bool x_cache_hit = false;
        half * x_f16_ptr = nullptr;
        ggml_cuda_pool_alloc<half> x_f16_pool(ctx.pool());
        if (can_cache_x) {
            if (ctx.fp4_x_f16_buf != nullptr &&
                ctx.fp4_x_f16_src_data == src1->data &&
                ctx.fp4_x_f16_nc == N && ctx.fp4_x_f16_k == K && ctx.fp4_x_f16_lds == lds) {
                x_cache_hit = true;
                x_f16_ptr = ctx.fp4_x_f16_buf;
            } else {
                if (x_f16_bytes > ctx.fp4_x_f16_cap_bytes) {
                    if (ctx.fp4_x_f16_buf != nullptr) {
                        CUDA_CHECK(cudaFree(ctx.fp4_x_f16_buf));
                        ctx.fp4_x_f16_buf = nullptr;
                        ctx.fp4_x_f16_cap_bytes = 0;
                    }
                    CUDA_CHECK(cudaMalloc(&ctx.fp4_x_f16_buf, x_f16_bytes));
                    ctx.fp4_x_f16_cap_bytes = x_f16_bytes;
                }
                x_f16_ptr = ctx.fp4_x_f16_buf;
                ctx.fp4_x_f16_src_data   = src1->data;
                ctx.fp4_x_f16_src_nbytes = ggml_nbytes(src1);
                ctx.fp4_x_f16_nc         = N;
                ctx.fp4_x_f16_k          = K;
                ctx.fp4_x_f16_lds        = lds;
            }
        } else {
            x_f16_pool.alloc((size_t) nc_max * K);
            x_f16_ptr = x_f16_pool.ptr;
        }

        ggml_cuda_pool_alloc<half> w_f16(ctx.pool(), (size_t) mc_max * K);
        ggml_cuda_pool_alloc<half> d_f16(ctx.pool(), (size_t) mc_max * nc_max);
        ggml_cuda_pool_alloc<half> g_f16(ctx.pool());
        if (has_gate) {
            g_f16.alloc((size_t) mc_max * nc_max);
        }

        auto launch_deq = [&](const void * src_w, const float * sc_ptr, int m0, int mc) {
            const int total_subs = mc * (K >> 4);
            if (x_padded) {
                nvfp4_to_fp16_sm60<true><<<(unsigned int) ((total_subs + 255) / 256), 256, 0, stream>>>(
                    (const uint8_t *) src_w + int64_t(m0) * nb01,
                    reinterpret_cast<half2 *>(w_f16.ptr), sc_ptr, mc, K, (int) nb01);
            } else {
                nvfp4_to_fp16_sm60<false><<<(unsigned int) ((total_subs + 255) / 256), 256, 0, stream>>>(
                    (const uint8_t *) src_w + int64_t(m0) * nb01,
                    reinterpret_cast<half2 *>(w_f16.ptr), sc_ptr, mc, K, (int) nb01);
            }
        };

        const half h_alpha = __float2half(1.0f);
        const half h_beta  = __float2half(0.0f);
        cublasHandle_t handle = ctx.cublas_handle();
        CUBLAS_CHECK(cublasSetStream(handle, stream));

        for (int n0 = 0; n0 < N; n0 += N_chunk) {
            const int nc = std::min(N_chunk, N - n0);
            if (!x_cache_hit) {
                const float * src_n = (const float *) src1->data + int64_t(n0) * lds;
                if ((K & 3) == 0 && (lds & 3) == 0 && ((reinterpret_cast<uintptr_t>(src_n) & 15) == 0)) {
                    const int K4 = K >> 2;
                    dim3 grid_x((unsigned int) ((K4 + 255) / 256), (unsigned int) nc);
                    fp4_f32_to_f16_vec4_sm60<<<grid_x, 256, 0, stream>>>(
                        src_n, reinterpret_cast<uint2 *>(x_f16_ptr), K4, lds);
                } else {
                    const int total_x2 = nc * (K >> 1);
                    fp4_f32_to_f16_sm60<<<(unsigned int) ((total_x2 + 255) / 256), 256, 0, stream>>>(
                        src_n, reinterpret_cast<half2 *>(x_f16_ptr), nc, K, lds);
                }
            }

            for (int m0 = 0; m0 < M; m0 += M_chunk) {
                const int mc = std::min(M_chunk, M - m0);
                launch_deq(w_ptr, w_scale_ptr, m0, mc);
                nv130_cublas_hgemm(handle, mc, nc, K, &h_alpha, w_f16.ptr, x_f16_ptr, &h_beta, d_f16.ptr);

                const int total_out = mc * nc;
                float * dst_ptr = (float *) dst->data + int64_t(n0) * ldd + m0;
                const bool vec4_out = ((mc & 3) == 0) && ((ldd & 3) == 0) &&
                                      ((reinterpret_cast<uintptr_t>(dst_ptr) & 15) == 0);
                if (has_gate) {
                    launch_deq(g_ptr, g_scale_ptr, m0, mc);
                    nv130_cublas_hgemm(handle, mc, nc, K, &h_alpha, w_f16.ptr, x_f16_ptr, &h_beta, g_f16.ptr);
                    if (vec4_out) {
                        dim3 grid_o((unsigned int) (((mc >> 2) + 255) / 256), (unsigned int) nc);
                        fp4_f16_glu_to_f32_vec4_sm60<<<grid_o, 256, 0, stream>>>(
                            d_f16.ptr, g_f16.ptr, dst_ptr, w_scale_ptr, g_scale_ptr, mc, ldd, glu_op, glu_limit);
                    } else {
                        fp4_f16_glu_to_f32_sm60<<<(unsigned int) ((total_out + 255) / 256), 256, 0, stream>>>(
                            d_f16.ptr, g_f16.ptr, dst_ptr, w_scale_ptr, g_scale_ptr, mc, nc, ldd, glu_op, glu_limit);
                    }
                } else {
                    if (vec4_out) {
                        dim3 grid_o((unsigned int) (((mc >> 2) + 255) / 256), (unsigned int) nc);
                        fp4_f16_to_f32_scale_vec4_sm60<<<grid_o, 256, 0, stream>>>(
                            d_f16.ptr, dst_ptr, w_scale_ptr, mc, ldd);
                    } else {
                        fp4_f16_to_f32_scale_sm60<<<(unsigned int) ((total_out + 255) / 256), 256, 0, stream>>>(
                            d_f16.ptr, dst_ptr, w_scale_ptr, mc, nc, ldd);
                    }
                }
            }
        }
        CUDA_CHECK(cudaGetLastError());
        return true;
    }

    // Path 3-NEW (NVFP4): Exp/16-17 Reg-Y + .H0_H0/.H1_H1 + Stream-K / 2D data-parallel
    const bool fp4_regy_glu_small = has_gate && ne01 <= 4096 && ne11 >= std::max<int64_t>(16, regy_min_n) && ne11 <= 17;
    if (allow_fp16_acc && !is_mxfp4 &&
            ((tl_force_fp4_path == 0 && ne11 >= 16 && ne11 <= std::max<int64_t>(2048, regy_max_n)) ||
             (tl_force_fp4_path == -1 && (fp4_regy_glu_small || (ne11 >= std::max<int64_t>(65, regy_min_n) && ne11 <= regy_max_n)))) &&
            (ne00 % 256 == 0)) {
        const int M = (int) ne01, N = (int) ne11, K = (int) ne00;
        const int lds = (int) (nb11 / sizeof(float));
        const int ldc = (int) (nb1 / sizeof(float));
        const bool kc512 = (K % 512 == 0);
        const int n_chunks = kc512 ? (K / 512) : (K / 256);
        const bool use_sk_small = (N <= 64) && (((M + 63) / 64) < 168);
        const int tiles_64x128 = ((M + 63) / 64) * ((N + 127) / 128);
        const bool use_sk_128  = (N <= 256) || (tiles_64x128 < regy_sk_min_tiles);

        const ggml_backend_cuda_context::y_pack_fmt yp_fmt = kc512
            ? ggml_backend_cuda_context::Y_PACK_FMT_FP4_REGY_512
            : ggml_backend_cuda_context::Y_PACK_FMT_FP4_REGY_256;
        const size_t yh_bytes = (size_t) N * K * sizeof(half);
        const size_t yd_bytes = (size_t) N * n_chunks * sizeof(float);
        ggml_cuda_pool_alloc<half>  yh_buf(ctx.pool());
        ggml_cuda_pool_alloc<float> yd_buf(ctx.pool());
        const half  * yh_ptr = nullptr;
        const float * yd_ptr = nullptr;
        bool need_pack = true;
        if (regy_ypackc) {
            const void   * c_yh  = nullptr;
            const float2 * c_yds = nullptr;
            if (ctx.y_pack_cache_find(src1->data, yp_fmt, K, N, N, nb11, 0, c_yh, c_yds)) {
                yh_ptr    = reinterpret_cast<const half *>(c_yh);
                yd_ptr    = reinterpret_cast<const float *>(c_yds);
                need_pack = false;
            } else {
                int slot = -1;
                void   * r_yh  = nullptr;
                float2 * r_yds = nullptr;
                if (ctx.y_pack_cache_reserve(src1, src1->data, yp_fmt, K, N, N, nb11, 0, yh_bytes, yd_bytes, slot, r_yh, r_yds)) {
                    yh_ptr = reinterpret_cast<const half *>(r_yh);
                    yd_ptr = reinterpret_cast<const float *>(r_yds);
                }
            }
        }
        if (need_pack) {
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
            if (kc512) {
                fp4_pack_y_regy_sm60<512><<<(unsigned int) (N * n_chunks), 128, 0, stream>>>(
                    (const float *) src1->data, p_yh, p_yd, N, K, lds);
            } else {
                fp4_pack_y_regy_sm60<256><<<(unsigned int) (N * n_chunks), 128, 0, stream>>>(
                    (const float *) src1->data, p_yh, p_yd, N, K, lds);
            }
        }

        auto launch_one = [&](const void * wp, const float * sp, float * dp, int out_ldc, const float * gtmp, bool fuse_g) {
            auto run_k = [&](auto pad_tag, auto kc_tag) {
                constexpr bool PAD = decltype(pad_tag)::value;
                constexpr int  KC  = decltype(kc_tag)::value;
                if (N <= 16) {
                    if (use_sk_small) {
                        CUDA_CHECK(cudaMemsetAsync(dp, 0, (size_t) N * out_ldc * sizeof(float), stream));
                        fp4_gemm_regy_sm60<PAD, false, 64, 16, 64, 32, 0, KC, true, 6><<<336, 64, 0, stream>>>((const uint8_t *)wp, yh_ptr, yd_ptr, dp, sp, nullptr, M, N, K, (int)nb01, out_ldc, 336, glu_op, glu_limit);
                    } else {
                        dim3 g((unsigned int) ((M + 63) / 64), 1);
                        if (fuse_g) fp4_gemm_regy_sm60<PAD, true,  64, 16, 64, 32, 0, KC, false, 6><<<g, 64, 0, stream>>>((const uint8_t *)wp, yh_ptr, yd_ptr, dp, sp, gtmp, M, N, K, (int)nb01, out_ldc, 336, glu_op, glu_limit);
                        else        fp4_gemm_regy_sm60<PAD, false, 64, 16, 64, 32, 0, KC, false, 6><<<g, 64, 0, stream>>>((const uint8_t *)wp, yh_ptr, yd_ptr, dp, sp, nullptr, M, N, K, (int)nb01, out_ldc, 336, glu_op, glu_limit);
                    }
                } else if (N <= 32) {
                    if (use_sk_small) {
                        CUDA_CHECK(cudaMemsetAsync(dp, 0, (size_t) N * out_ldc * sizeof(float), stream));
                        fp4_gemm_regy_sm60<PAD, false, 64, 32, 64, 16, 1, KC, true, 6><<<336, 64, 0, stream>>>((const uint8_t *)wp, yh_ptr, yd_ptr, dp, sp, nullptr, M, N, K, (int)nb01, out_ldc, 336, glu_op, glu_limit);
                    } else {
                        dim3 g((unsigned int) ((M + 63) / 64), 1);
                        if (fuse_g) fp4_gemm_regy_sm60<PAD, true,  64, 32, 64, 16, 1, KC, false, 6><<<g, 64, 0, stream>>>((const uint8_t *)wp, yh_ptr, yd_ptr, dp, sp, gtmp, M, N, K, (int)nb01, out_ldc, 336, glu_op, glu_limit);
                        else        fp4_gemm_regy_sm60<PAD, false, 64, 32, 64, 16, 1, KC, false, 6><<<g, 64, 0, stream>>>((const uint8_t *)wp, yh_ptr, yd_ptr, dp, sp, nullptr, M, N, K, (int)nb01, out_ldc, 336, glu_op, glu_limit);
                    }
                } else if (N <= 64) {
                    if (use_sk_small) {
                        CUDA_CHECK(cudaMemsetAsync(dp, 0, (size_t) N * out_ldc * sizeof(float), stream));
                        fp4_gemm_regy_sm60<PAD, false, 64, 64, 64, 16, 1, KC, true, 6><<<336, 64, 0, stream>>>((const uint8_t *)wp, yh_ptr, yd_ptr, dp, sp, nullptr, M, N, K, (int)nb01, out_ldc, 336, glu_op, glu_limit);
                    } else {
                        dim3 g((unsigned int) ((M + 63) / 64), 1);
                        if (fuse_g) fp4_gemm_regy_sm60<PAD, true,  64, 64, 64, 16, 1, KC, false, 6><<<g, 64, 0, stream>>>((const uint8_t *)wp, yh_ptr, yd_ptr, dp, sp, gtmp, M, N, K, (int)nb01, out_ldc, 336, glu_op, glu_limit);
                        else        fp4_gemm_regy_sm60<PAD, false, 64, 64, 64, 16, 1, KC, false, 6><<<g, 64, 0, stream>>>((const uint8_t *)wp, yh_ptr, yd_ptr, dp, sp, nullptr, M, N, K, (int)nb01, out_ldc, 336, glu_op, glu_limit);
                    }
                } else if (use_sk_128) {
                    CUDA_CHECK(cudaMemsetAsync(dp, 0, (size_t) N * out_ldc * sizeof(float), stream));
                    fp4_gemm_regy_sm60<PAD, false, 64, 128, 128, 16, 1, KC, true, 3><<<168, 128, 0, stream>>>((const uint8_t *)wp, yh_ptr, yd_ptr, dp, sp, nullptr, M, N, K, (int)nb01, out_ldc, 168, glu_op, glu_limit);
                } else {
                    dim3 g((unsigned int) ((M + 63) / 64), (unsigned int) ((N + 127) / 128));
                    if (fuse_g) fp4_gemm_regy_sm60<PAD, true,  64, 128, 128, 16, 1, KC, false, 3><<<g, 128, 0, stream>>>((const uint8_t *)wp, yh_ptr, yd_ptr, dp, sp, gtmp, M, N, K, (int)nb01, out_ldc, 168, glu_op, glu_limit);
                    else        fp4_gemm_regy_sm60<PAD, false, 64, 128, 128, 16, 1, KC, false, 3><<<g, 128, 0, stream>>>((const uint8_t *)wp, yh_ptr, yd_ptr, dp, sp, nullptr, M, N, K, (int)nb01, out_ldc, 168, glu_op, glu_limit);
                }
            };
            if (x_padded) {
                if (kc512) run_k(std::true_type{},  std::integral_constant<int, 512>{});
                else       run_k(std::true_type{},  std::integral_constant<int, 256>{});
            } else {
                if (kc512) run_k(std::false_type{}, std::integral_constant<int, 512>{});
                else       run_k(std::false_type{}, std::integral_constant<int, 256>{});
            }
        };

        if (has_gate) {
            ggml_cuda_pool_alloc<float> gate_tmp(ctx.pool(), (size_t) M * N);
            launch_one(g_ptr, g_scale_ptr, gate_tmp.ptr, M, nullptr, false);
            if ((N <= 64 && !use_sk_small) || (N > 64 && !use_sk_128)) {
                launch_one(w_ptr, w_scale_ptr, (float *) dst->data, ldc, gate_tmp.ptr, true);
            } else {
                launch_one(w_ptr, w_scale_ptr, (float *) dst->data, ldc, nullptr, false);
                fp4_f32_glu_inplace_sm60<<<(unsigned int) ((M * N + 255) / 256), 256, 0, stream>>>(
                    gate_tmp.ptr, (float *) dst->data, M, N, ldc, glu_op, glu_limit);
            }
        } else {
            launch_one(w_ptr, w_scale_ptr, (float *) dst->data, ldc, nullptr, false);
        }
        CUDA_CHECK(cudaGetLastError());
        return true;
    }

    const int n_sub = (int) (ne00 >> 4);
    const int64_t total_sub = (int64_t) ne11 * n_sub;
    ggml_cuda_pool_alloc<uint4> y_q_buf(ctx.pool());
    ggml_cuda_pool_alloc<float> y_d_buf(ctx.pool());
    const uint4 * y_q_ptr = nullptr;
    const float * y_d_ptr = nullptr;
    auto & glu_cache = s_fp4_glu_cache[ctx.device];
    static const bool opt_b58 = nv_env_enabled("NV_OPT_FP4_B58");
    const bool use_glu_cache = !is_mxfp4 && ne11 <= (opt_b58 ? 8 : 4) && ctx.curr_stream_no == 0 &&
                               glu_cache.yq != nullptr &&
                               glu_cache.node == src1 && glu_cache.data == src1->data &&
                               (size_t) total_sub <= glu_cache.max_sub;
    const bool use_fused_pack = !use_glu_cache && !is_mxfp4 && ctx.curr_stream_no == 0 &&
                                ctx.fp4_yq_scratch != nullptr &&
                                ctx.fp4_packed_node != nullptr &&
                                (ctx.fp4_packed_node == src1 || src1->view_src == ctx.fp4_packed_node) &&
                                ctx.fp4_packed_data == src1->data &&
                                ctx.fp4_packed_node->ne[0] == src1->ne[0] &&
                                ggml_nelements(ctx.fp4_packed_node) == ggml_nelements(src1) &&
                                (!ctx.fp4_packed_col_scaled || (allow_fp16_acc && x_padded && ne11 >= 2 && ne11 <= 8)) &&
                                (size_t) total_sub <= ggml_backend_cuda_context::FP4_SCRATCH_MAX_SUB;
    const bool use_no_yd = use_fused_pack && ctx.fp4_packed_col_scaled;
    if (use_glu_cache) {
        y_q_ptr = glu_cache.yq;
        y_d_ptr = glu_cache.yd;
        glu_cache.node = nullptr;
        glu_cache.data = nullptr;
    } else if (use_fused_pack) {
        y_q_ptr = ctx.fp4_yq_scratch;
        y_d_ptr = ctx.fp4_yd_scratch;
        glu_cache.node = nullptr;
        glu_cache.data = nullptr;
    } else {
        glu_cache.node = nullptr;
        glu_cache.data = nullptr;
        y_q_buf.alloc((size_t) total_sub * 2);
        y_d_buf.alloc((size_t) total_sub);
        if (is_mxfp4) {
            fp4_pack_y_eo_sm60<true><<<(unsigned int) ((total_sub + 127) / 128), 128, 0, stream>>>(
                (const float *) src1->data, y_q_buf.ptr, y_d_buf.ptr, n_sub, (int) ne11, 1, (int) (nb11 / sizeof(float)), 0);
        } else {
            fp4_pack_y_eo_sm60<false><<<(unsigned int) ((total_sub + 127) / 128), 128, 0, stream>>>(
                (const float *) src1->data, y_q_buf.ptr, y_d_buf.ptr, n_sub, (int) ne11, 1, (int) (nb11 / sizeof(float)), 0);
        }
        y_q_ptr = y_q_buf.ptr;
        y_d_ptr = y_d_buf.ptr;
    }

    // Path 1: N == 1 GEMV
    if (ne11 == 1) {
        if (is_mxfp4) {
            const int rows_per_cta = has_gate ? 8 : 16;
            const dim3 grid((unsigned int) ((ne01 + rows_per_cta - 1) / rows_per_cta), 1, 1);
            auto launch_mx_gemv = [&](auto pad_tag, auto gate_tag) {
                constexpr bool PAD = decltype(pad_tag)::value;
                constexpr bool GT  = decltype(gate_tag)::value;
                mxfp4_gemv_hfma2_sm60<PAD, GT><<<grid, 128, 0, stream>>>(
                    (const uint8_t *) w_ptr, GT ? (const uint8_t *) g_ptr : nullptr,
                    y_q_ptr, y_d_ptr, (float *) dst->data,
                    (int) ne01, (int) ne00, (int) nb01, glu_op, glu_limit);
            };
            if (x_padded) {
                if (has_gate) launch_mx_gemv(std::true_type{}, std::true_type{});
                else          launch_mx_gemv(std::true_type{}, std::false_type{});
            } else {
                if (has_gate) launch_mx_gemv(std::false_type{}, std::true_type{});
                else          launch_mx_gemv(std::false_type{}, std::false_type{});
            }
            return true;
        }
        if (allow_fp16_acc && x_padded && has_gate && ctx.curr_stream_no == 0 && (ne01 % 16) == 0 && ne01 <= 32768) {
            const size_t out_sub = (size_t) (ne01 >> 4);
            auto & gc = fp4_get_glu_cache(ctx.device, out_sub);
            fp4_gemv_gate_pack_hfma2_sm60<<<(unsigned int) out_sub, 256, 0, stream>>>(
                (const uint8_t *) w_ptr, (const uint8_t *) g_ptr,
                y_q_ptr, y_d_ptr, (float *) dst->data, gc.yq, gc.yd,
                w_scale_ptr, g_scale_ptr, (int) ne01, (int) ne00, (int) nb01, glu_op, glu_limit);
            gc.node = dst;
            gc.data = dst->data;
            return true;
        }
        const int rows_per_cta = (x_padded && has_gate) ? 8 : 16;
        const int grid_x = (int) ((ne01 + rows_per_cta - 1) / rows_per_cta);
        const dim3 grid((unsigned int) grid_x, 1, 1);
        auto launch_gemv = [&](auto pad_tag, auto gate_tag, auto h2_tag) {
            constexpr bool PAD = decltype(pad_tag)::value;
            constexpr bool GT  = decltype(gate_tag)::value;
            constexpr bool H2A = decltype(h2_tag)::value;
            fp4_gemv_hfma2_sm60<PAD, GT, H2A><<<grid, 128, 0, stream>>>(
                (const uint8_t *) w_ptr, GT ? (const uint8_t *) g_ptr : nullptr,
                y_q_ptr, y_d_ptr, (float *) dst->data,
                w_scale_ptr, g_scale_ptr, (int) ne01, (int) ne00, (int) nb01, glu_op, glu_limit);
        };
        if (x_padded) {
            if (allow_fp16_acc) {
                if (has_gate) launch_gemv(std::true_type{}, std::true_type{},  std::true_type{});
                else          launch_gemv(std::true_type{}, std::false_type{}, std::true_type{});
            } else {
                if (has_gate) launch_gemv(std::true_type{}, std::true_type{},  std::false_type{});
                else          launch_gemv(std::true_type{}, std::false_type{}, std::false_type{});
            }
        } else {
            if (has_gate) launch_gemv(std::false_type{}, std::true_type{},  std::false_type{});
            else          launch_gemv(std::false_type{}, std::false_type{}, std::false_type{});
        }
        return true;
    }

    // Path 2: N = 2..8
    if (ne11 <= 8) {
        if (is_mxfp4) {
            const int rows_per_cta = (has_gate && ne11 > 4) ? 4 : ((has_gate || ne11 > 4) ? 8 : 16);
            const int64_t m_tiles = (ne01 + rows_per_cta - 1) / rows_per_cta;
            const int k_steps = (int) (((ne00 >> 5) + 31) >> 5);
            int split_k = 1;
            if (!has_gate && m_tiles < 112 && k_steps >= 4) {
                split_k = std::min(std::max(1, k_steps / 2), (int) ((112 + m_tiles - 1) / m_tiles));
                if (split_k < 2) split_k = 1;
            }
            if (split_k > 1) CUDA_CHECK(cudaMemsetAsync(dst->data, 0, ggml_nbytes(dst), stream));
            const dim3 grid((unsigned int) m_tiles, 1, (unsigned int) split_k);
            auto launch_mx = [&](auto bn_tag, auto pad_tag, auto gate_tag, auto sk_tag) {
                constexpr int  BN_S = decltype(bn_tag)::value;
                constexpr bool PAD  = decltype(pad_tag)::value;
                constexpr bool GT   = decltype(gate_tag)::value;
                constexpr bool SK   = decltype(sk_tag)::value;
                mxfp4_gemm_vec_sm60<BN_S, PAD, GT, SK><<<grid, 128, 0, stream>>>(
                    (const uint8_t *) w_ptr, GT ? (const uint8_t *) g_ptr : nullptr,
                    y_q_ptr, y_d_ptr, (float *) dst->data,
                    (int) ne01, (int) ne11, (int) ne00, (int) nb01, (int) (nb1 / sizeof(float)),
                    glu_op, glu_limit, split_k);
            };
            auto dispatch_mx = [&](auto pad_tag, auto gate_tag, auto sk_tag) {
                if (ne11 <= 2)      launch_mx(std::integral_constant<int, 2>{}, pad_tag, gate_tag, sk_tag);
                else if (ne11 <= 4) launch_mx(std::integral_constant<int, 4>{}, pad_tag, gate_tag, sk_tag);
                else                launch_mx(std::integral_constant<int, 8>{}, pad_tag, gate_tag, sk_tag);
            };
            if (x_padded) {
                if (has_gate)         dispatch_mx(std::true_type{}, std::true_type{},  std::false_type{});
                else if (split_k > 1) dispatch_mx(std::true_type{}, std::false_type{}, std::true_type{});
                else                  dispatch_mx(std::true_type{}, std::false_type{}, std::false_type{});
            } else {
                if (has_gate)         dispatch_mx(std::false_type{}, std::true_type{},  std::false_type{});
                else if (split_k > 1) dispatch_mx(std::false_type{}, std::false_type{}, std::true_type{});
                else                  dispatch_mx(std::false_type{}, std::false_type{}, std::false_type{});
            }
            return true;
        }
        const int k_steps = (int) (((ne00 >> 4) + 63) >> 6);
        if (allow_fp16_acc && x_padded) {
            static const bool opt_r1k8_sy = nv_env_enabled("NV_OPT_FP4_R1K8_SY");
            // N<=5 stays on pair_h2 (faster on 27B pp4/pp5); N=6..8 switches to 128-thr r1k8_sy (occ=4/6, STACK:0).
            const bool use_r1k8_sy = opt_r1k8_sy && ne11 >= 6 && ne11 <= 8 && (ne00 & 255) == 0 && ne00 >= 256;
            if (use_r1k8_sy) {
                const bool pack_glu = has_gate && ctx.curr_stream_no == 0 && (ne01 % 16) == 0 && ne01 <= 32768;
                uint4 * out_yq = nullptr;
                float * out_yd = nullptr;
                if (pack_glu) {
                    const size_t out_sub = (size_t) (ne01 >> 4) * (size_t) ne11;
                    auto & gc = fp4_get_glu_cache(ctx.device, out_sub);
                    out_yq = gc.yq;
                    out_yd = gc.yd;
                    gc.node = dst;
                    gc.data = dst->data;
                }
                const int sy_rows_per_cta = has_gate ? 16 : 32;
                const dim3 grid_sy((unsigned int) ((ne01 + sy_rows_per_cta - 1) / sy_rows_per_cta), 1, 1);
                auto launch_sy = [&](auto bn_tag, auto gate_tag, auto mpair_tag, auto pack_tag) {
                    constexpr int  BN_S  = decltype(bn_tag)::value;
                    constexpr bool GT    = decltype(gate_tag)::value;
                    constexpr int  MP    = decltype(mpair_tag)::value;
                    constexpr bool PG    = decltype(pack_tag)::value;
                    const bool fast_sw = GT && (glu_op == GGML_GLU_OP_SWIGLU);
                    if (use_no_yd) {
                        if constexpr (GT) {
                            if (fast_sw) {
                                fp4_gemm_r1k8_sy_sm60<BN_S, GT, MP, PG, true, true><<<grid_sy, 128, 0, stream>>>(
                                    (const uint8_t *) w_ptr, (const uint8_t *) g_ptr,
                                    y_q_ptr, y_d_ptr, (float *) dst->data, out_yq, out_yd,
                                    w_scale_ptr, g_scale_ptr, (int) ne01, (int) ne11, (int) ne00,
                                    (int) nb01, (int) (nb1 / sizeof(float)), glu_op, glu_limit);
                                return;
                            }
                        }
                        fp4_gemm_r1k8_sy_sm60<BN_S, GT, MP, PG, true, false><<<grid_sy, 128, 0, stream>>>(
                            (const uint8_t *) w_ptr, GT ? (const uint8_t *) g_ptr : nullptr,
                            y_q_ptr, y_d_ptr, (float *) dst->data, out_yq, out_yd,
                            w_scale_ptr, g_scale_ptr, (int) ne01, (int) ne11, (int) ne00,
                            (int) nb01, (int) (nb1 / sizeof(float)), glu_op, glu_limit);
                    } else {
                        if constexpr (GT) {
                            if (fast_sw) {
                                fp4_gemm_r1k8_sy_sm60<BN_S, GT, MP, PG, false, true><<<grid_sy, 128, 0, stream>>>(
                                    (const uint8_t *) w_ptr, (const uint8_t *) g_ptr,
                                    y_q_ptr, y_d_ptr, (float *) dst->data, out_yq, out_yd,
                                    w_scale_ptr, g_scale_ptr, (int) ne01, (int) ne11, (int) ne00,
                                    (int) nb01, (int) (nb1 / sizeof(float)), glu_op, glu_limit);
                                return;
                            }
                        }
                        fp4_gemm_r1k8_sy_sm60<BN_S, GT, MP, PG, false, false><<<grid_sy, 128, 0, stream>>>(
                            (const uint8_t *) w_ptr, GT ? (const uint8_t *) g_ptr : nullptr,
                            y_q_ptr, y_d_ptr, (float *) dst->data, out_yq, out_yd,
                            w_scale_ptr, g_scale_ptr, (int) ne01, (int) ne11, (int) ne00,
                            (int) nb01, (int) (nb1 / sizeof(float)), glu_op, glu_limit);
                    }
                };
                if (has_gate) {
                    if (pack_glu) {
                        if (ne11 == 5)      launch_sy(std::integral_constant<int, 5>{}, std::true_type{}, std::integral_constant<int, 1>{}, std::true_type{});
                        else if (ne11 == 6) launch_sy(std::integral_constant<int, 6>{}, std::true_type{}, std::integral_constant<int, 1>{}, std::true_type{});
                        else if (ne11 == 7) launch_sy(std::integral_constant<int, 7>{}, std::true_type{}, std::integral_constant<int, 1>{}, std::true_type{});
                        else                launch_sy(std::integral_constant<int, 8>{}, std::true_type{}, std::integral_constant<int, 1>{}, std::true_type{});
                    } else {
                        if (ne11 == 5)      launch_sy(std::integral_constant<int, 5>{}, std::true_type{}, std::integral_constant<int, 1>{}, std::false_type{});
                        else if (ne11 == 6) launch_sy(std::integral_constant<int, 6>{}, std::true_type{}, std::integral_constant<int, 1>{}, std::false_type{});
                        else if (ne11 == 7) launch_sy(std::integral_constant<int, 7>{}, std::true_type{}, std::integral_constant<int, 1>{}, std::false_type{});
                        else                launch_sy(std::integral_constant<int, 8>{}, std::true_type{}, std::integral_constant<int, 1>{}, std::false_type{});
                    }
                } else {
                    if (ne11 == 5)      launch_sy(std::integral_constant<int, 5>{}, std::false_type{}, std::integral_constant<int, 2>{}, std::false_type{});
                    else if (ne11 == 6) launch_sy(std::integral_constant<int, 6>{}, std::false_type{}, std::integral_constant<int, 2>{}, std::false_type{});
                    else if (ne11 == 7) launch_sy(std::integral_constant<int, 7>{}, std::false_type{}, std::integral_constant<int, 2>{}, std::false_type{});
                    else                launch_sy(std::integral_constant<int, 8>{}, std::false_type{}, std::integral_constant<int, 2>{}, std::false_type{});
                }
                return true;
            }
            static const bool opt_rpw4_all = nv_env_enabled("NV_OPT_FP4_RPW4_ALL");
            static const bool opt_gate_r1 = nv_env_enabled("NV_OPT_FP4_GATE_R1");
            // RPW=1 keeps occ=4 (REG:64, STACK:0) at N=5 where RPW=2 drops to occ=2 (REG:96-110).
            const bool use_gate_r1 = has_gate && opt_gate_r1 && ne11 == 5;
            const int h2_rpw = use_gate_r1 ? 1 : ((!has_gate && ne11 <= 4 && (ne01 > 8192 || (opt_rpw4_all && ne01 >= 3072))) ? 4 : 2);
            const int h2_rows_per_cta = 8 * h2_rpw;
            const int64_t h2_m_tiles = (ne01 + h2_rows_per_cta - 1) / h2_rows_per_cta;
            int h2_split_k = 1;
            if (!use_no_yd && !has_gate && ne11 <= 4 && h2_rpw == 2 && h2_m_tiles < 56 && k_steps >= 4) {
                h2_split_k = std::min(std::max(1, k_steps / 2), (int) ((224 + h2_m_tiles - 1) / h2_m_tiles));
                if (h2_split_k < 2) h2_split_k = 1;
            }
            if (h2_split_k > 1) {
                CUDA_CHECK(cudaMemsetAsync(dst->data, 0, ggml_nbytes(dst), stream));
            }
            const dim3 grid_h2((unsigned int) h2_m_tiles, 1, (unsigned int) h2_split_k);
            const bool pack_glu = has_gate && !use_gate_r1 && (h2_split_k == 1) && ne11 <= (opt_b58 ? 8 : 4) && ctx.curr_stream_no == 0 && (ne01 % 16) == 0 && ne01 <= 32768;
            uint4 * out_yq = nullptr;
            float * out_yd = nullptr;
            if (pack_glu) {
                const size_t out_sub = (size_t) (ne01 >> 4) * (size_t) ne11;
                auto & gc = fp4_get_glu_cache(ctx.device, out_sub);
                out_yq = gc.yq;
                out_yd = gc.yd;
                gc.node = dst;
                gc.data = dst->data;
            }
            auto launch_h2 = [&](auto bn_tag, auto rpw_tag, auto gate_tag, auto pf_tag, auto pack_tag, auto sk_tag) {
                constexpr int  BN_H = decltype(bn_tag)::value;
                constexpr int  RPW  = decltype(rpw_tag)::value;
                constexpr bool GT   = decltype(gate_tag)::value;
                constexpr int  PF   = decltype(pf_tag)::value;
                constexpr bool PG   = decltype(pack_tag)::value;
                constexpr bool SK   = decltype(sk_tag)::value;
                const bool fast_sw = GT && (glu_op == GGML_GLU_OP_SWIGLU);
                if constexpr (!SK) {
                    if (use_no_yd) {
                        if constexpr (GT) {
                            if (fast_sw) {
                                fp4_gemm_pair_h2_sm60<BN_H, RPW, GT, PF, PG, false, true, true><<<grid_h2, 256, 0, stream>>>(
                                    (const uint8_t *) w_ptr, (const uint8_t *) g_ptr,
                                    y_q_ptr, y_d_ptr, (float *) dst->data, out_yq, out_yd,
                                    w_scale_ptr, g_scale_ptr, (int) ne01, (int) ne11, (int) ne00,
                                    (int) nb01, (int) (nb1 / sizeof(float)), glu_op, glu_limit, h2_split_k);
                                return;
                            }
                        }
                        fp4_gemm_pair_h2_sm60<BN_H, RPW, GT, PF, PG, false, true, false><<<grid_h2, 256, 0, stream>>>(
                            (const uint8_t *) w_ptr, GT ? (const uint8_t *) g_ptr : nullptr,
                            y_q_ptr, y_d_ptr, (float *) dst->data, out_yq, out_yd,
                            w_scale_ptr, g_scale_ptr, (int) ne01, (int) ne11, (int) ne00,
                            (int) nb01, (int) (nb1 / sizeof(float)), glu_op, glu_limit, h2_split_k);
                        return;
                    }
                }
                if constexpr (GT) {
                    if (fast_sw) {
                        fp4_gemm_pair_h2_sm60<BN_H, RPW, GT, PF, PG, SK, false, true><<<grid_h2, 256, 0, stream>>>(
                            (const uint8_t *) w_ptr, (const uint8_t *) g_ptr,
                            y_q_ptr, y_d_ptr, (float *) dst->data, out_yq, out_yd,
                            w_scale_ptr, g_scale_ptr, (int) ne01, (int) ne11, (int) ne00,
                            (int) nb01, (int) (nb1 / sizeof(float)), glu_op, glu_limit, h2_split_k);
                        return;
                    }
                }
                fp4_gemm_pair_h2_sm60<BN_H, RPW, GT, PF, PG, SK, false, false><<<grid_h2, 256, 0, stream>>>(
                    (const uint8_t *) w_ptr, GT ? (const uint8_t *) g_ptr : nullptr,
                    y_q_ptr, y_d_ptr, (float *) dst->data, out_yq, out_yd,
                    w_scale_ptr, g_scale_ptr, (int) ne01, (int) ne11, (int) ne00,
                    (int) nb01, (int) (nb1 / sizeof(float)), glu_op, glu_limit, h2_split_k);
            };
            if (has_gate) {
                if (use_gate_r1) {
                    launch_h2(std::integral_constant<int, 5>{}, std::integral_constant<int, 1>{}, std::true_type{}, std::integral_constant<int, 1>{}, std::false_type{}, std::false_type{});
                } else if (pack_glu) {
                    if (ne11 <= 2)      launch_h2(std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{}, std::true_type{}, std::integral_constant<int, 1>{}, std::true_type{}, std::false_type{});
                    else if (ne11 == 3) launch_h2(std::integral_constant<int, 3>{}, std::integral_constant<int, 2>{}, std::true_type{}, std::integral_constant<int, 1>{}, std::true_type{}, std::false_type{});
                    else if (ne11 == 4) launch_h2(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{}, std::true_type{}, std::integral_constant<int, 1>{}, std::true_type{}, std::false_type{});
                    else if (ne11 == 5) launch_h2(std::integral_constant<int, 5>{}, std::integral_constant<int, 2>{}, std::true_type{}, std::integral_constant<int, 0>{}, std::true_type{}, std::false_type{});
                    else if (ne11 == 6) launch_h2(std::integral_constant<int, 6>{}, std::integral_constant<int, 2>{}, std::true_type{}, std::integral_constant<int, 0>{}, std::true_type{}, std::false_type{});
                    else                launch_h2(std::integral_constant<int, 8>{}, std::integral_constant<int, 2>{}, std::true_type{}, std::integral_constant<int, 0>{}, std::true_type{}, std::false_type{});
                } else {
                    if (ne11 <= 2)      launch_h2(std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{}, std::true_type{}, std::integral_constant<int, 1>{}, std::false_type{}, std::false_type{});
                    else if (ne11 == 3) launch_h2(std::integral_constant<int, 3>{}, std::integral_constant<int, 2>{}, std::true_type{}, std::integral_constant<int, 1>{}, std::false_type{}, std::false_type{});
                    else if (ne11 == 4) launch_h2(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{}, std::true_type{}, std::integral_constant<int, 1>{}, std::false_type{}, std::false_type{});
                    else if (ne11 == 5) launch_h2(std::integral_constant<int, 5>{}, std::integral_constant<int, 2>{}, std::true_type{}, std::integral_constant<int, 0>{}, std::false_type{}, std::false_type{});
                    else if (ne11 == 6) launch_h2(std::integral_constant<int, 6>{}, std::integral_constant<int, 2>{}, std::true_type{}, std::integral_constant<int, 0>{}, std::false_type{}, std::false_type{});
                    else                launch_h2(std::integral_constant<int, 8>{}, std::integral_constant<int, 2>{}, std::true_type{}, std::integral_constant<int, 0>{}, std::false_type{}, std::false_type{});
                }
            } else if (h2_rpw == 4) {
                if (ne11 <= 2)      launch_h2(std::integral_constant<int, 2>{}, std::integral_constant<int, 4>{}, std::false_type{}, std::integral_constant<int, 1>{}, std::false_type{}, std::false_type{});
                else if (ne11 == 3) launch_h2(std::integral_constant<int, 3>{}, std::integral_constant<int, 4>{}, std::false_type{}, std::integral_constant<int, 1>{}, std::false_type{}, std::false_type{});
                else                launch_h2(std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{}, std::false_type{}, std::integral_constant<int, 1>{}, std::false_type{}, std::false_type{});
            } else {
                auto disp_r2 = [&](auto sk_tag) {
                    if (ne11 <= 2)      launch_h2(std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{}, std::false_type{}, std::integral_constant<int, 1>{}, std::false_type{}, sk_tag);
                    else if (ne11 == 3) launch_h2(std::integral_constant<int, 3>{}, std::integral_constant<int, 2>{}, std::false_type{}, std::integral_constant<int, 1>{}, std::false_type{}, sk_tag);
                    else if (ne11 == 4) launch_h2(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{}, std::false_type{}, std::integral_constant<int, 1>{}, std::false_type{}, sk_tag);
                    else if (ne11 == 5) launch_h2(std::integral_constant<int, 5>{}, std::integral_constant<int, 2>{}, std::false_type{}, std::integral_constant<int, 1>{}, std::false_type{}, sk_tag);
                    else if (ne11 == 6) launch_h2(std::integral_constant<int, 6>{}, std::integral_constant<int, 2>{}, std::false_type{}, std::integral_constant<int, 1>{}, std::false_type{}, sk_tag);
                    else                launch_h2(std::integral_constant<int, 8>{}, std::integral_constant<int, 2>{}, std::false_type{}, std::integral_constant<int, 1>{}, std::false_type{}, sk_tag);
                };
                if (h2_split_k > 1) disp_r2(std::true_type{});
                else                disp_r2(std::false_type{});
            }
            return true;
        }
        const int rows_per_cta = (has_gate || ne11 > 4) ? 8 : 16;
        const int64_t m_tiles = (ne01 + rows_per_cta - 1) / rows_per_cta;
        int split_k = 1;
        if (!has_gate && m_tiles < 112 && k_steps >= 4) {
            const int max_sk = std::max(1, k_steps / 2);
            const int want_sk = (int) ((112 + m_tiles - 1) / m_tiles);
            split_k = std::min(max_sk, want_sk);
            if (split_k < 2) split_k = 1;
        }
        if (split_k > 1) {
            CUDA_CHECK(cudaMemsetAsync(dst->data, 0, ggml_nbytes(dst), stream));
        }
        const dim3 grid((unsigned int) m_tiles, 1, (unsigned int) split_k);
        auto launch_coal = [&](auto bn_tag, auto pad_tag, auto gate_tag, auto sk_tag) {
            constexpr int  BN_S = decltype(bn_tag)::value;
            constexpr bool PAD  = decltype(pad_tag)::value;
            constexpr bool GT   = decltype(gate_tag)::value;
            constexpr bool SK   = decltype(sk_tag)::value;
            fp4_gemm_smem_y_sm60<BN_S, PAD, GT, SK><<<grid, 128, 0, stream>>>(
                (const uint8_t *) w_ptr, GT ? (const uint8_t *) g_ptr : nullptr,
                y_q_ptr, y_d_ptr, (float *) dst->data,
                w_scale_ptr, g_scale_ptr, (int) ne01, (int) ne11, (int) ne00,
                (int) nb01, (int) (nb1 / sizeof(float)), glu_op, glu_limit, split_k);
        };
        auto dispatch = [&](auto pad_tag, auto gate_tag, auto sk_tag) {
            if (ne11 <= 2)      launch_coal(std::integral_constant<int, 2>{}, pad_tag, gate_tag, sk_tag);
            else if (ne11 <= 4) launch_coal(std::integral_constant<int, 4>{}, pad_tag, gate_tag, sk_tag);
            else                launch_coal(std::integral_constant<int, 8>{}, pad_tag, gate_tag, sk_tag);
        };
        if (x_padded) {
            if (has_gate)      dispatch(std::true_type{}, std::true_type{}, std::false_type{});
            else if (split_k > 1) dispatch(std::true_type{}, std::false_type{}, std::true_type{});
            else               dispatch(std::true_type{}, std::false_type{}, std::false_type{});
        } else {
            if (has_gate)      dispatch(std::false_type{}, std::true_type{}, std::false_type{});
            else if (split_k > 1) dispatch(std::false_type{}, std::false_type{}, std::true_type{});
            else               dispatch(std::false_type{}, std::false_type{}, std::false_type{});
        }
        return true;
    }

    // Path 2b: NVFP4 N = 9..16 single-stage SMEM Y + fused pair HFMA2 (eliminates N=8->9 cliff)
    if (!is_mxfp4 && allow_fp16_acc && x_padded && ne11 > 8 && ne11 <= 16) {
        const int h2_rpw = has_gate ? 1 : 2;
        const int h2_rows_per_cta = 8 * h2_rpw;
        const int64_t h2_m_tiles = (ne01 + h2_rows_per_cta - 1) / h2_rows_per_cta;
        const dim3 grid_h2((unsigned int) h2_m_tiles, 1, 1);
        auto launch_h2_wide = [&](auto bn_tag, auto rpw_tag, auto gate_tag) {
            constexpr int  BN_H = decltype(bn_tag)::value;
            constexpr int  RPW  = decltype(rpw_tag)::value;
            constexpr bool GT   = decltype(gate_tag)::value;
            fp4_gemm_pair_h2_sm60<BN_H, RPW, GT, 1, false, false><<<grid_h2, 256, 0, stream>>>(
                (const uint8_t *) w_ptr, GT ? (const uint8_t *) g_ptr : nullptr,
                y_q_ptr, y_d_ptr, (float *) dst->data, nullptr, nullptr,
                w_scale_ptr, g_scale_ptr, (int) ne01, (int) ne11, (int) ne00,
                (int) nb01, (int) (nb1 / sizeof(float)), glu_op, glu_limit, 1);
        };
        if (has_gate) {
            if (ne11 <= 12) launch_h2_wide(std::integral_constant<int, 12>{}, std::integral_constant<int, 1>{}, std::true_type{});
            else            launch_h2_wide(std::integral_constant<int, 16>{}, std::integral_constant<int, 1>{}, std::true_type{});
        } else {
            if (ne11 <= 12) launch_h2_wide(std::integral_constant<int, 12>{}, std::integral_constant<int, 2>{}, std::false_type{});
            else            launch_h2_wide(std::integral_constant<int, 16>{}, std::integral_constant<int, 2>{}, std::false_type{});
        }
        CUDA_CHECK(cudaGetLastError());
        return true;
    }

    // Path 3a/3b: N = 17..64 (64x32) & N = 65..256 (64x64) Pure HFMA2 Register-Tiled GEMM
    if (allow_fp16_acc && ne11 > 16 && ne11 <= 256) {
        if (ne11 <= 64) {
            const dim3 grid32((unsigned int) ((ne01 + 63) / 64), (unsigned int) ((ne11 + 31) / 32));
            if (has_gate) {
                ggml_cuda_pool_alloc<float> gate_tmp(ctx.pool(), (size_t) ne01 * ne11);
                if (x_padded) {
                    fp4_gemm_hfma2_64x32_sm60<true, false><<<grid32, 128, 0, stream>>>(
                        (const uint8_t *) g_ptr, y_q_ptr, y_d_ptr, gate_tmp.ptr,
                        g_scale_ptr, nullptr, (int) ne01, (int) ne11, (int) ne00,
                        (int) nb01, (int) ne01, glu_op, glu_limit);
                    fp4_gemm_hfma2_64x32_sm60<true, true><<<grid32, 128, 0, stream>>>(
                        (const uint8_t *) w_ptr, y_q_ptr, y_d_ptr, (float *) dst->data,
                        w_scale_ptr, gate_tmp.ptr, (int) ne01, (int) ne11, (int) ne00,
                        (int) nb01, (int) (nb1 / sizeof(float)), glu_op, glu_limit);
                } else {
                    fp4_gemm_hfma2_64x32_sm60<false, false><<<grid32, 128, 0, stream>>>(
                        (const uint8_t *) g_ptr, y_q_ptr, y_d_ptr, gate_tmp.ptr,
                        g_scale_ptr, nullptr, (int) ne01, (int) ne11, (int) ne00,
                        (int) nb01, (int) ne01, glu_op, glu_limit);
                    fp4_gemm_hfma2_64x32_sm60<false, true><<<grid32, 128, 0, stream>>>(
                        (const uint8_t *) w_ptr, y_q_ptr, y_d_ptr, (float *) dst->data,
                        w_scale_ptr, gate_tmp.ptr, (int) ne01, (int) ne11, (int) ne00,
                        (int) nb01, (int) (nb1 / sizeof(float)), glu_op, glu_limit);
                }
            } else {
                if (x_padded) {
                    fp4_gemm_hfma2_64x32_sm60<true, false><<<grid32, 128, 0, stream>>>(
                        (const uint8_t *) w_ptr, y_q_ptr, y_d_ptr, (float *) dst->data,
                        w_scale_ptr, nullptr, (int) ne01, (int) ne11, (int) ne00,
                        (int) nb01, (int) (nb1 / sizeof(float)), glu_op, glu_limit);
                } else {
                    fp4_gemm_hfma2_64x32_sm60<false, false><<<grid32, 128, 0, stream>>>(
                        (const uint8_t *) w_ptr, y_q_ptr, y_d_ptr, (float *) dst->data,
                        w_scale_ptr, nullptr, (int) ne01, (int) ne11, (int) ne00,
                        (int) nb01, (int) (nb1 / sizeof(float)), glu_op, glu_limit);
                }
            }
            CUDA_CHECK(cudaGetLastError());
            return true;
        }
        const dim3 grid64((unsigned int) ((ne01 + 63) / 64), (unsigned int) ((ne11 + 63) / 64));
        if (has_gate) {
            ggml_cuda_pool_alloc<float> gate_tmp(ctx.pool(), (size_t) ne01 * ne11);
            if (x_padded) {
                fp4_gemm_hfma2_64x64_sm60<true, false><<<grid64, 256, 0, stream>>>(
                    (const uint8_t *) g_ptr, y_q_ptr, y_d_ptr, gate_tmp.ptr,
                    g_scale_ptr, nullptr, (int) ne01, (int) ne11, (int) ne00,
                    (int) nb01, (int) ne01, glu_op, glu_limit);
                fp4_gemm_hfma2_64x64_sm60<true, true><<<grid64, 256, 0, stream>>>(
                    (const uint8_t *) w_ptr, y_q_ptr, y_d_ptr, (float *) dst->data,
                    w_scale_ptr, gate_tmp.ptr, (int) ne01, (int) ne11, (int) ne00,
                    (int) nb01, (int) (nb1 / sizeof(float)), glu_op, glu_limit);
            } else {
                fp4_gemm_hfma2_64x64_sm60<false, false><<<grid64, 256, 0, stream>>>(
                    (const uint8_t *) g_ptr, y_q_ptr, y_d_ptr, gate_tmp.ptr,
                    g_scale_ptr, nullptr, (int) ne01, (int) ne11, (int) ne00,
                    (int) nb01, (int) ne01, glu_op, glu_limit);
                fp4_gemm_hfma2_64x64_sm60<false, true><<<grid64, 256, 0, stream>>>(
                    (const uint8_t *) w_ptr, y_q_ptr, y_d_ptr, (float *) dst->data,
                    w_scale_ptr, gate_tmp.ptr, (int) ne01, (int) ne11, (int) ne00,
                    (int) nb01, (int) (nb1 / sizeof(float)), glu_op, glu_limit);
            }
        } else {
            if (x_padded) {
                fp4_gemm_hfma2_64x64_sm60<true, false><<<grid64, 256, 0, stream>>>(
                    (const uint8_t *) w_ptr, y_q_ptr, y_d_ptr, (float *) dst->data,
                    w_scale_ptr, nullptr, (int) ne01, (int) ne11, (int) ne00,
                    (int) nb01, (int) (nb1 / sizeof(float)), glu_op, glu_limit);
            } else {
                fp4_gemm_hfma2_64x64_sm60<false, false><<<grid64, 256, 0, stream>>>(
                    (const uint8_t *) w_ptr, y_q_ptr, y_d_ptr, (float *) dst->data,
                    w_scale_ptr, nullptr, (int) ne01, (int) ne11, (int) ne00,
                    (int) nb01, (int) (nb1 / sizeof(float)), glu_op, glu_limit);
            }
        }
        CUDA_CHECK(cudaGetLastError());
        return true;
    }

    // Path 3: N > 8 SMEM-Tiled HFMA2 GEMM (BM=64, BN=16/32, BK=32)
    const int64_t bn       = (ne11 <= 16) ? 16 : 32;
    const int64_t m_tiles  = (ne01 + 63) / 64;
    const int64_t n_tiles  = (ne11 + bn - 1) / bn;
    const int64_t xy_tiles = m_tiles * n_tiles;
    const int k_chunks     = (int) (ne00 / 32);
    const int splitk_target = (ne11 <= 32) ? 168 : 112;
    int split_k = 1;
    if (!has_gate && xy_tiles < splitk_target && k_chunks >= 8) {
        const int max_sk = std::max(1, k_chunks / 4);
        const int want_sk = (int) ((splitk_target + xy_tiles - 1) / xy_tiles);
        split_k = std::min(max_sk, want_sk);
        if (split_k < 2) split_k = 1;
    }

    const dim3 grid((unsigned int) m_tiles, (unsigned int) n_tiles, (unsigned int) split_k);
    auto launch_tiled = [&](auto bn_tag, auto pad_tag, auto sk_tag, auto glu_tag,
                            const uint8_t * mat_ptr, float * out_ptr, const float * sc_ptr,
                            const float * g_tmp_ptr, int ldc_out) {
        constexpr int  BN_T = decltype(bn_tag)::value;
        constexpr bool PAD  = decltype(pad_tag)::value;
        constexpr bool SK   = decltype(sk_tag)::value;
        constexpr bool GLU  = decltype(glu_tag)::value;
        if (is_mxfp4) {
            fp4_gemm_hfma2_sm60<BN_T, PAD, SK, GLU, true><<<grid, 128, 0, stream>>>(
                mat_ptr, y_q_ptr, y_d_ptr, out_ptr,
                sc_ptr, g_tmp_ptr, (int) ne01, (int) ne11, (int) ne00,
                (int) nb01, ldc_out, glu_op, glu_limit, split_k);
        } else {
            fp4_gemm_hfma2_sm60<BN_T, PAD, SK, GLU, false><<<grid, 128, 0, stream>>>(
                mat_ptr, y_q_ptr, y_d_ptr, out_ptr,
                sc_ptr, g_tmp_ptr, (int) ne01, (int) ne11, (int) ne00,
                (int) nb01, ldc_out, glu_op, glu_limit, split_k);
        }
    };

    if (has_gate) {
        ggml_cuda_pool_alloc<float> gate_tmp(ctx.pool(), (size_t) ne01 * ne11);
        auto run_fused = [&](auto bn_tag, auto pad_tag) {
            launch_tiled(bn_tag, pad_tag, std::false_type{}, std::false_type{},
                         (const uint8_t *) g_ptr, gate_tmp.ptr, g_scale_ptr, nullptr, (int) ne01);
            launch_tiled(bn_tag, pad_tag, std::false_type{}, std::true_type{},
                         (const uint8_t *) w_ptr, (float *) dst->data, w_scale_ptr, gate_tmp.ptr, (int) (nb1 / sizeof(float)));
        };
        if (x_padded) {
            if (bn == 16) run_fused(std::integral_constant<int, 16>{}, std::true_type{});
            else          run_fused(std::integral_constant<int, 32>{}, std::true_type{});
        } else {
            if (bn == 16) run_fused(std::integral_constant<int, 16>{}, std::false_type{});
            else          run_fused(std::integral_constant<int, 32>{}, std::false_type{});
        }
        return true;
    }

    if (split_k > 1) {
        CUDA_CHECK(cudaMemsetAsync(dst->data, 0, ggml_nbytes(dst), stream));
    }
    auto run_plain = [&](auto bn_tag, auto pad_tag, auto sk_tag) {
        launch_tiled(bn_tag, pad_tag, sk_tag, std::false_type{},
                     (const uint8_t *) w_ptr, (float *) dst->data, w_scale_ptr, nullptr, (int) (nb1 / sizeof(float)));
    };
    if (x_padded) {
        if (bn == 16) {
            if (split_k > 1) run_plain(std::integral_constant<int, 16>{}, std::true_type{}, std::true_type{});
            else             run_plain(std::integral_constant<int, 16>{}, std::true_type{}, std::false_type{});
        } else {
            if (split_k > 1) run_plain(std::integral_constant<int, 32>{}, std::true_type{}, std::true_type{});
            else             run_plain(std::integral_constant<int, 32>{}, std::true_type{}, std::false_type{});
        }
    } else {
        if (bn == 16) {
            if (split_k > 1) run_plain(std::integral_constant<int, 16>{}, std::false_type{}, std::true_type{});
            else             run_plain(std::integral_constant<int, 16>{}, std::false_type{}, std::false_type{});
        } else {
            if (split_k > 1) run_plain(std::integral_constant<int, 32>{}, std::false_type{}, std::true_type{});
            else             run_plain(std::integral_constant<int, 32>{}, std::false_type{}, std::false_type{});
        }
    }
    return true;
}


// ---------------------------------------------------------------------------
// MoE MUL_MAT_ID (NVFP4 / MXFP4)
// ---------------------------------------------------------------------------
template <bool IS_MXFP4, bool X_PADDED, bool HAS_GATE>
__launch_bounds__(128, 6)
static __global__ void fp4_mul_mat_id_sm60(
        const uint8_t * __restrict__ W_ptr,
        const uint8_t * __restrict__ G_ptr,
        const uint4   * __restrict__ y_q,
        const float   * __restrict__ y_d,
        const int32_t * __restrict__ ids_ptr,
        float         * __restrict__ D_ptr,
        const float   * __restrict__ w_scale_ptr,
        const float   * __restrict__ g_scale_ptr,
        int M, int K, int n_experts, int ne11,
        int64_t nb01, int64_t nb02,
        int64_t s1, int64_t s2, int64_t ids_stride,
        ggml_glu_op glu_op, float glu_limit) {
#if NV130
    constexpr int ROWS_PER_WARP = HAS_GATE ? 2 : 4;
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int row0    = (blockIdx.x * 4 + warp_id) * ROWS_PER_WARP;
    if (row0 >= M) return;

    const int slot = (int) blockIdx.y;
    const int tok  = (int) blockIdx.z;
    const int32_t expert_id = ids_ptr[slot + tok * ids_stride];

    float * dst_base = D_ptr + int64_t(tok) * s2 + int64_t(slot) * s1;
    if (expert_id < 0) {
        if (lane_id == 0) {
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                if (row0 + r < M) dst_base[row0 + r] = 0.0f;
            }
        }
        return;
    }
    if (expert_id >= n_experts) return;

    const uint8_t * W_exp = W_ptr + int64_t(expert_id) * nb02;
    const uint8_t * G_exp = HAS_GATE ? (G_ptr + int64_t(expert_id) * nb02) : nullptr;
    const int n_sub   = K >> 4;
    const int vec_idx = tok * ne11 + (ne11 == 1 ? 0 : (slot % ne11));
    const uint4 * y_q_vec = y_q + int64_t(vec_idx) * n_sub * 2;
    const float * y_d_vec = y_d + int64_t(vec_idx) * n_sub;

    float acc[ROWS_PER_WARP]   = {0.0f};
    float acc_g[ROWS_PER_WARP] = {0.0f};

    if constexpr (IS_MXFP4) {
        const int n_b32 = K >> 5;
        for (int b32 = lane_id; b32 < n_b32; b32 += 32) {
            const int sub0 = b32 << 1;
            half2 yh0[8], yh1[8];
            uint4 * y0_u4 = reinterpret_cast<uint4 *>(yh0);
            uint4 * y1_u4 = reinterpret_cast<uint4 *>(yh1);
            y0_u4[0] = __ldg(&y_q_vec[sub0 * 2 + 0]);
            y0_u4[1] = __ldg(&y_q_vec[sub0 * 2 + 1]);
            y1_u4[0] = __ldg(&y_q_vec[sub0 * 2 + 2]);
            y1_u4[1] = __ldg(&y_q_vec[sub0 * 2 + 3]);
            const float2 dy01 = __ldg(reinterpret_cast<const float2 *>(y_d_vec + sub0));

            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                const int row = row0 + r;
                if (row < M) {
                    half2 w0[8], w1[8];
                    float dw;
                    mxfp4_unpack32_eo<X_PADDED>(W_exp + int64_t(row) * nb01, b32, w0, w1, dw);
                    acc[r] += (fp4_dot16_w_y(w0, yh0) * dy01.x + fp4_dot16_w_y(w1, yh1) * dy01.y) * dw;
                    if constexpr (HAS_GATE) {
                        float dg;
                        mxfp4_unpack32_eo<X_PADDED>(G_exp + int64_t(row) * nb01, b32, w0, w1, dg);
                        acc_g[r] += (fp4_dot16_w_y(w0, yh0) * dy01.x + fp4_dot16_w_y(w1, yh1) * dy01.y) * dg;
                    }
                }
            }
        }
    } else {
        for (int sub_idx = lane_id; sub_idx < n_sub; sub_idx += 32) {
            half2 yh[8];
            uint4 * y_u4 = reinterpret_cast<uint4 *>(yh);
            y_u4[0] = __ldg(&y_q_vec[sub_idx * 2 + 0]);
            y_u4[1] = __ldg(&y_q_vec[sub_idx * 2 + 1]);
            const float dy = __ldg(&y_d_vec[sub_idx]);

            const int sup_idx    = sub_idx >> 4;
            const int sub_in_sup = sub_idx & 15;
            const int blk_idx    = sub_idx >> 2;
            const int sub_in_blk = sub_idx & 3;

            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                const int row = row0 + r;
                if (row < M) {
                    uint32_t u0, u1;
                    float dw;
                    if constexpr (X_PADDED) {
                        const super_nvfp4_x4 * sup = reinterpret_cast<const super_nvfp4_x4 *>(W_exp + int64_t(row) * nb01) + sup_idx;
                        const uint2 q2 = __ldg(reinterpret_cast<const uint2 *>(sup->qs) + sub_in_sup);
                        u0 = q2.x; u1 = q2.y;
                        const uint32_t d4 = __ldg(&sup->d[sub_in_sup >> 2]);
                        dw = no_fp4_ue4m3_to_float((d4 >> ((sub_in_sup & 3) * 8)) & 0xFFu);
                    } else {
                        const block_nvfp4 * blk = reinterpret_cast<const block_nvfp4 *>(W_exp + int64_t(row) * nb01) + blk_idx;
                        dw = no_fp4_ue4m3_to_float(__ldg(&blk->d[sub_in_blk]));
                        u0 = __ldg(reinterpret_cast<const uint32_t *>(blk->qs + sub_in_blk * 8 + 0));
                        u1 = __ldg(reinterpret_cast<const uint32_t *>(blk->qs + sub_in_blk * 8 + 4));
                    }
                    acc[r] += fp4_dot16_eo(u0, u1, yh) * (dw * dy);

                    if constexpr (HAS_GATE) {
                        uint32_t gu0, gu1;
                        float dg;
                        if constexpr (X_PADDED) {
                            const super_nvfp4_x4 * gsup = reinterpret_cast<const super_nvfp4_x4 *>(G_exp + int64_t(row) * nb01) + sup_idx;
                            const uint2 gq2 = __ldg(reinterpret_cast<const uint2 *>(gsup->qs) + sub_in_sup);
                            gu0 = gq2.x; gu1 = gq2.y;
                            const uint32_t gd4 = __ldg(&gsup->d[sub_in_sup >> 2]);
                            dg = no_fp4_ue4m3_to_float((gd4 >> ((sub_in_sup & 3) * 8)) & 0xFFu);
                        } else {
                            const block_nvfp4 * gblk = reinterpret_cast<const block_nvfp4 *>(G_exp + int64_t(row) * nb01) + blk_idx;
                            dg = no_fp4_ue4m3_to_float(__ldg(&gblk->d[sub_in_blk]));
                            gu0 = __ldg(reinterpret_cast<const uint32_t *>(gblk->qs + sub_in_blk * 8 + 0));
                            gu1 = __ldg(reinterpret_cast<const uint32_t *>(gblk->qs + sub_in_blk * 8 + 4));
                        }
                        acc_g[r] += fp4_dot16_eo(gu0, gu1, yh) * (dg * dy);
                    }
                }
            }
        }
    }

    const float ws = w_scale_ptr ? __ldg(&w_scale_ptr[expert_id]) : 1.0f;
    const float gs = (HAS_GATE && g_scale_ptr) ? __ldg(&g_scale_ptr[expert_id]) : 1.0f;

    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        acc[r] = warp_reduce_sum<32>(acc[r]);
        if constexpr (HAS_GATE) acc_g[r] = warp_reduce_sum<32>(acc_g[r]);
        if (lane_id == 0 && row0 + r < M) {
            float val = acc[r] * ws;
            if constexpr (HAS_GATE) val = fp4_apply_glu(val, acc_g[r] * gs, glu_op, glu_limit);
            dst_base[row0 + r] = val;
        }
    }
#else
    GGML_UNUSED_VARS(W_ptr, G_ptr, y_q, y_d, ids_ptr, D_ptr, w_scale_ptr, g_scale_ptr,
                     M, K, n_experts, ne11, nb01, nb02, s1, s2, ids_stride, glu_op, glu_limit);
#endif
}

// Expert-grouped SMEM-tiled HFMA2 MUL_MAT_ID kernel for NVFP4 on NV130 (sm_60).
// Covers MoE prefill (n_tokens > 8, n_eff >= 2) with fused gate+up+GLU and L2-aware CTA cap.
template <int BN, bool X_PADDED, bool HAS_GATE>
__launch_bounds__(128, 4)
static __global__ void fp4_hfma2_tiled_mmid_sm60(
        const uint8_t * __restrict__ W_ptr,
        const uint8_t * __restrict__ G_ptr,
        const uint4   * __restrict__ y_q,
        const float   * __restrict__ y_d,
        const int32_t * __restrict__ ids_dst,
        const ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        float * __restrict__ D_ptr,
        const float * __restrict__ w_scale_ptr,
        const float * __restrict__ g_scale_ptr,
        int M, int K, int n_experts, int n_expert_used, int ne11,
        int64_t nb01, int64_t nb02,
        int64_t s1, int64_t s2,
        ggml_glu_op glu_op, float glu_limit) {
#if NV130
    constexpr int BM_OUT = HAS_GATE ? 32 : 64;
    const ggml_cuda_mm_id_tile_spec ts = tile_spec[blockIdx.y];
    const int col_low     = ts.col_low;
    const int n_cols_tile = ts.col_high - col_low;
    if (n_cols_tile <= 0) return;
    const int expert_id = ts.expert;
    if (expert_id < 0 || expert_id >= n_experts) return;

    const int tid     = threadIdx.x;
    const int block_m = blockIdx.x * BM_OUT;
    if (block_m >= M) return;

    __shared__ half2 sW[64][17];
    __shared__ half2 sY[BN][17];
    __shared__ int   s_dst_idx[BN];
    __shared__ int   s_y_vec[BN];

    if (tid < BN) {
        if (tid < n_cols_tile) {
            const int dst_idx = ids_dst[col_low + tid];
            s_dst_idx[tid] = dst_idx;
            const int tok  = dst_idx / n_expert_used;
            const int slot = dst_idx - tok * n_expert_used;
            s_y_vec[tid] = tok * ne11 + (ne11 == 1 ? 0 : (slot % ne11));
        } else {
            s_dst_idx[tid] = -1;
            s_y_vec[tid]   = -1;
        }
    }
    __syncthreads();

    const uint8_t * W_exp = W_ptr + int64_t(expert_id) * nb02;
    const uint8_t * G_exp = HAS_GATE ? (G_ptr + int64_t(expert_id) * nb02) : nullptr;
    const float ws     = w_scale_ptr ? __ldg(&w_scale_ptr[expert_id]) : 1.0f;
    const float ws_f16 = fp4_safe_ws_f16(ws);
    const float ws_rem = ws / ws_f16;
    const float gs     = (HAS_GATE && g_scale_ptr) ? __ldg(&g_scale_ptr[expert_id]) : 1.0f;
    const float gs_f16 = HAS_GATE ? fp4_safe_ws_f16(gs) : 1.0f;
    const float gs_rem = HAS_GATE ? (gs / gs_f16) : 1.0f;

    constexpr int TM = HAS_GATE ? ((BN == 16) ? 1 : 2) : ((BN == 16) ? 2 : 4);
    constexpr int TN = 4;
    float f_acc[TM][TN]   = {{0.0f}};
    float f_acc_g[TM][TN] = {{0.0f}};
    half2 h_acc[TM][TN];
    half2 h_acc_g[TM][TN];
    #pragma unroll
    for (int mi = 0; mi < TM; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < TN; ++ni) {
            h_acc[mi][ni]   = make_half2(0.0f, 0.0f);
            h_acc_g[mi][ni] = make_half2(0.0f, 0.0f);
        }
    }

    const int w_row = tid >> 1; // 0..63
    const int w_sub = tid & 1;  // 0..1
    const int y_n   = tid >> 1;
    const int y_sub = tid & 1;
    const int my_y_vec = (tid < BN * 2) ? s_y_vec[y_n] : -1;
    const int tm = (BN == 16) ? ((tid & 31) * TM) : ((tid & 15) * TM);
    const int tn = (BN == 16) ? ((tid >> 5) * 4)  : ((tid >> 4) * 4);
    const int n_sub = K >> 4;
    const int n_b32 = K >> 5;

    const int r_local = HAS_GATE ? (w_row & 31) : w_row;
    const bool is_g = HAS_GATE && (w_row >= 32);
    const bool w_valid = (block_m + r_local < M);
    const uint8_t * W_row_base = (is_g ? G_exp : W_exp) + int64_t(block_m + r_local) * nb01;
    const float s_f16 = is_g ? gs_f16 : ws_f16;
    const int64_t y_row_base = (my_y_vec >= 0) ? (int64_t(my_y_vec) * n_sub) : 0;

    auto load_w_raw = [&](int g_sub, uint32_t & u0, uint32_t & u1, uint32_t & d_raw) {
        if (w_valid) {
            const int blk_idx = g_sub >> 2;
            const int sub_in_blk = g_sub & 3;
            if constexpr (X_PADDED) {
                const super_nvfp4_x4 * sup = reinterpret_cast<const super_nvfp4_x4 *>(W_row_base) + (blk_idx >> 2);
                const int sb = blk_idx & 3;
                const uint2 q2 = __ldg(reinterpret_cast<const uint2 *>(sup->qs[sb]) + sub_in_blk);
                u0 = q2.x; u1 = q2.y;
                d_raw = (__ldg(&sup->d[sb]) >> (sub_in_blk * 8)) & 0xFFu;
            } else {
                const block_nvfp4 * blk = reinterpret_cast<const block_nvfp4 *>(W_row_base) + blk_idx;
                d_raw = __ldg(&blk->d[sub_in_blk]);
                u0 = __ldg(reinterpret_cast<const uint32_t *>(blk->qs + sub_in_blk * 8 + 0));
                u1 = __ldg(reinterpret_cast<const uint32_t *>(blk->qs + sub_in_blk * 8 + 4));
            }
        }
    };

    uint32_t wu0 = 0, wu1 = 0, wd_raw = 0;
    uint4 yq0 = make_uint4(0, 0, 0, 0), yq1 = make_uint4(0, 0, 0, 0);
    float yd_val = 0.0f;
    if (n_b32 > 0) {
        load_w_raw(w_sub, wu0, wu1, wd_raw);
        if (my_y_vec >= 0) {
            const int64_t y_idx = y_row_base + y_sub;
            yq0 = __ldg(&y_q[y_idx * 2 + 0]);
            yq1 = __ldg(&y_q[y_idx * 2 + 1]);
            yd_val = __ldg(&y_d[y_idx]);
        }
    }

    constexpr int FLUSH_B32 = 8;
    for (int b32 = 0; b32 < n_b32; ++b32) {
        if (w_valid) {
            half2 tmp[8];
            fp4_unpack16_eo_exact(wu0, wu1, tmp);
            const half2 d2 = __float2half2_rn(no_fp4_ue4m3_to_float(wd_raw) * s_f16);
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                sW[w_row][w_sub * 8 + kk] = __hmul2(tmp[kk], d2);
            }
        } else {
            const half2 z = make_half2(0.0f, 0.0f);
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) sW[w_row][w_sub * 8 + kk] = z;
        }

        if (tid < BN * 2) {
            if (my_y_vec >= 0) {
                const half2 dy = __float2half2_rn(yd_val * (1.0f / 16384.0f));
                sY[y_n][y_sub * 8 + 0] = __hmul2(*reinterpret_cast<const half2 *>(&yq0.x), dy);
                sY[y_n][y_sub * 8 + 1] = __hmul2(*reinterpret_cast<const half2 *>(&yq0.y), dy);
                sY[y_n][y_sub * 8 + 2] = __hmul2(*reinterpret_cast<const half2 *>(&yq0.z), dy);
                sY[y_n][y_sub * 8 + 3] = __hmul2(*reinterpret_cast<const half2 *>(&yq0.w), dy);
                sY[y_n][y_sub * 8 + 4] = __hmul2(*reinterpret_cast<const half2 *>(&yq1.x), dy);
                sY[y_n][y_sub * 8 + 5] = __hmul2(*reinterpret_cast<const half2 *>(&yq1.y), dy);
                sY[y_n][y_sub * 8 + 6] = __hmul2(*reinterpret_cast<const half2 *>(&yq1.z), dy);
                sY[y_n][y_sub * 8 + 7] = __hmul2(*reinterpret_cast<const half2 *>(&yq1.w), dy);
            } else {
                const half2 z = make_half2(0.0f, 0.0f);
                #pragma unroll
                for (int kk = 0; kk < 8; ++kk) sY[y_n][y_sub * 8 + kk] = z;
            }
        }
        __syncthreads();

        if (b32 + 1 < n_b32) {
            load_w_raw(((b32 + 1) << 1) + w_sub, wu0, wu1, wd_raw);
            if (my_y_vec >= 0) {
                const int64_t y_idx1 = y_row_base + ((b32 + 1) << 1) + y_sub;
                yq0 = __ldg(&y_q[y_idx1 * 2 + 0]);
                yq1 = __ldg(&y_q[y_idx1 * 2 + 1]);
                yd_val = __ldg(&y_d[y_idx1]);
            }
        }

        #pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            half2 w_reg[TM];
            half2 g_reg[TM];
            #pragma unroll
            for (int mi = 0; mi < TM; ++mi) {
                w_reg[mi] = sW[tm + mi][kk];
                if constexpr (HAS_GATE) g_reg[mi] = sW[32 + tm + mi][kk];
            }
            #pragma unroll
            for (int ni = 0; ni < TN; ++ni) {
                const half2 y_reg = sY[tn + ni][kk];
                #pragma unroll
                for (int mi = 0; mi < TM; ++mi) {
                    h_acc[mi][ni] = __hfma2(w_reg[mi], y_reg, h_acc[mi][ni]);
                    if constexpr (HAS_GATE) h_acc_g[mi][ni] = __hfma2(g_reg[mi], y_reg, h_acc_g[mi][ni]);
                }
            }
        }

        if (((b32 + 1) & (FLUSH_B32 - 1)) == 0) {
            #pragma unroll
            for (int mi = 0; mi < TM; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < TN; ++ni) {
                    f_acc[mi][ni] += __low2float(h_acc[mi][ni]) + __high2float(h_acc[mi][ni]);
                    h_acc[mi][ni] = make_half2(0.0f, 0.0f);
                    if constexpr (HAS_GATE) {
                        f_acc_g[mi][ni] += __low2float(h_acc_g[mi][ni]) + __high2float(h_acc_g[mi][ni]);
                        h_acc_g[mi][ni] = make_half2(0.0f, 0.0f);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (n_b32 & (FLUSH_B32 - 1)) {
        #pragma unroll
        for (int mi = 0; mi < TM; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < TN; ++ni) {
                f_acc[mi][ni] += __low2float(h_acc[mi][ni]) + __high2float(h_acc[mi][ni]);
                if constexpr (HAS_GATE) {
                    f_acc_g[mi][ni] += __low2float(h_acc_g[mi][ni]) + __high2float(h_acc_g[mi][ni]);
                }
            }
        }
    }

    #pragma unroll
    for (int ni = 0; ni < TN; ++ni) {
        const int col_in_tile = tn + ni;
        if (col_in_tile < n_cols_tile) {
            const int dst_idx = s_dst_idx[col_in_tile];
            if (dst_idx >= 0) {
                const int tok  = dst_idx / n_expert_used;
                const int slot = dst_idx - tok * n_expert_used;
                float * dst_col = D_ptr + int64_t(tok) * s2 + int64_t(slot) * s1;
                #pragma unroll
                for (int mi = 0; mi < TM; ++mi) {
                    const int gm = block_m + tm + mi;
                    if (gm < M) {
                        float val = f_acc[mi][ni] * ws_rem;
                        if constexpr (HAS_GATE) {
                            val = fp4_apply_glu(val, f_acc_g[mi][ni] * gs_rem, glu_op, glu_limit);
                        }
                        dst_col[gm] = val;
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(W_ptr, G_ptr, y_q, y_d, ids_dst, tile_spec, D_ptr, w_scale_ptr, g_scale_ptr,
                     M, K, n_experts, n_expert_used, ne11, nb01, nb02, s1, s2, glu_op, glu_limit);
#endif
}

bool ggml_cuda_mul_mat_id_fp4(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_tensor * weight_scale,
        const ggml_tensor * gate, const ggml_tensor * gate_scale,
        ggml_glu_op glu_op, float glu_limit) {
    if (!nv_opt_fp4()) return false;

    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!nv_is_130(cc)) return false;

    const bool is_mxfp4 = (src0->type == GGML_TYPE_MXFP4);
    if ((src0->type != GGML_TYPE_NVFP4 && !is_mxfp4) ||
            src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            !ids || ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(int32_t)) {
        return false;
    }

    GGML_TENSOR_BINARY_OP_LOCALS;
    const int k_align = is_mxfp4 ? 32 : 64;
    if (ne00 % k_align != 0 || nb00 != ggml_type_size(src0->type) || nb10 != sizeof(float) ||
            nb0 != sizeof(float) || ne03 != 1 || ne13 != 1 || dst->ne[3] != 1) {
        return false;
    }
    if (!ggml_cuda_is_aligned(src1, 16) || (nb11 % 16) != 0 || (nb12 % 16) != 0) {
        return false;
    }
    if (!is_mxfp4 && (!ggml_cuda_is_aligned(src0, 4) || (nb01 % 4) != 0 || (nb02 % 4) != 0)) {
        return false;
    }

    const int64_t n_expert_used = ids->ne[0];
    const int64_t n_tokens      = dst->ne[2];
    if (n_expert_used <= 0 || n_tokens <= 0 || ne02 <= 0) return false;

    const int64_t n_eff = (n_tokens * n_expert_used + ne02 - 1) / ne02;
    const bool use_tiled = !is_mxfp4 && n_tokens > 8 && n_eff >= 2 &&
                           n_tokens < (1 << 22) && n_expert_used < (1 << 10);

    static const int64_t max_mmid_n = []() {
        const char * e = getenv("GGML_FP4_MMID_MAX_N");
        return (e && e[0]) ? std::max<int64_t>(0, atol(e)) : 64;
    }();
    if (!use_tiled && n_tokens > max_mmid_n) return false;

    const bool has_gate = gate != nullptr;
    if (has_gate) {
        static const bool fuse_glu_enabled = []() {
            const char * e = getenv("GGML_CUDA_FP4_FUSE_GLU");
            return e == nullptr || e[0] != '0';
        }();
        if (!fuse_glu_enabled) return false;
        if (gate->type != src0->type || !ggml_are_same_shape(gate, src0) || !ggml_are_same_stride(gate, src0)) {
            return false;
        }
        if (!is_mxfp4 && !ggml_cuda_is_aligned(gate, 4)) return false;
    }

    cudaStream_t stream = ctx.stream();
    bool x_padded = false;
    const void * w_ptr = ggml_cuda_get_padded_weight(src0, stream, &x_padded);
    const void * g_ptr = nullptr;
    if (has_gate) {
        bool g_padded = false;
        g_ptr = ggml_cuda_get_padded_weight(gate, stream, &g_padded);
        if (g_padded != x_padded) return false;
    }
    const int pad_k_align = is_mxfp4 ? 128 : 256;
    if (x_padded && (ne00 % pad_k_align != 0)) return false;

    const int n_sub = (int) (ne00 >> 4);
    const int64_t total_sub = (int64_t) ne11 * ne12 * n_sub;
    ggml_cuda_pool_alloc<uint4> y_q_buf(ctx.pool());
    ggml_cuda_pool_alloc<float> y_d_buf(ctx.pool());
    const uint4 * y_q_ptr = nullptr;
    const float * y_d_ptr = nullptr;
    const bool use_fused_pack = !is_mxfp4 && ctx.curr_stream_no == 0 &&
                                ctx.fp4_yq_scratch != nullptr &&
                                ctx.fp4_packed_node != nullptr &&
                                !ctx.fp4_packed_col_scaled &&
                                (ctx.fp4_packed_node == src1 || src1->view_src == ctx.fp4_packed_node) &&
                                ctx.fp4_packed_data == src1->data &&
                                ggml_is_contiguous(src1) &&
                                ctx.fp4_packed_node->ne[0] == src1->ne[0] &&
                                ggml_nelements(ctx.fp4_packed_node) == ggml_nelements(src1) &&
                                (size_t) total_sub <= ggml_backend_cuda_context::FP4_SCRATCH_MAX_SUB;
    if (use_fused_pack) {
        y_q_ptr = ctx.fp4_yq_scratch;
        y_d_ptr = ctx.fp4_yd_scratch;
    } else {
        y_q_buf.alloc((size_t) total_sub * 2);
        y_d_buf.alloc((size_t) total_sub);
        if (is_mxfp4) {
            fp4_pack_y_eo_sm60<true><<<(unsigned int) ((total_sub + 127) / 128), 128, 0, stream>>>(
                (const float *) src1->data, y_q_buf.ptr, y_d_buf.ptr, n_sub, (int) ne11, (int) ne12,
                (int) (nb11 / sizeof(float)), (int) (nb12 / sizeof(float)));
        } else {
            fp4_pack_y_eo_sm60<false><<<(unsigned int) ((total_sub + 127) / 128), 128, 0, stream>>>(
                (const float *) src1->data, y_q_buf.ptr, y_d_buf.ptr, n_sub, (int) ne11, (int) ne12,
                (int) (nb11 / sizeof(float)), (int) (nb12 / sizeof(float)));
        }
        y_q_ptr = y_q_buf.ptr;
        y_d_ptr = y_d_buf.ptr;
    }

    const float * w_scale_ptr = weight_scale ? (const float *) weight_scale->data : nullptr;
    const float * g_scale_ptr = (has_gate && gate_scale) ? (const float *) gate_scale->data : nullptr;

    const int64_t s1 = dst->nb[1] / sizeof(float);
    const int64_t s2 = dst->nb[2] / sizeof(float);

    if (use_tiled) {
        const int     bn          = (n_eff <= 16) ? 16 : 32;
        const int     bm_out      = has_gate ? 32 : 64;
        const int64_t ne_get_rows = n_tokens * n_expert_used;
        const int64_t ntj         = (ne_get_rows + bn - 1) / bn + ne02;
        const int64_t m_tiles     = (ne01 + bm_out - 1) / bm_out;
        if (m_tiles <= 65535 && ntj <= 65535) {
            ggml_cuda_pool_alloc<int32_t>                  ids_src1(ctx.pool(), (size_t) ne_get_rows);
            ggml_cuda_pool_alloc<int32_t>                  ids_dst(ctx.pool(),  (size_t) (ne_get_rows + bn));
            ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tile_spec(ctx.pool(), (size_t) ntj);
            CUDA_CHECK(cudaMemsetAsync(tile_spec.get(), 0, (size_t) ntj * sizeof(ggml_cuda_mm_id_tile_spec), stream));

            const int si1 = (int) (ids->nb[1] / sizeof(int32_t));
            ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data, ids_src1.get(), ids_dst.get(), tile_spec.get(),
                (int) ne02, (int) n_tokens, (int) n_expert_used, (int) ne11, bn, si1, /*sis1=*/1, /*write_inverse=*/false,
                (float *) dst->data, (int) ne0, (int) s1, (int) s2, stream);

            const dim3 grid_t((unsigned int) m_tiles, (unsigned int) ntj, 1);
            const size_t base_smem = (bn == 16) ? 5568u : 6784u;
            const size_t dyn_smem  = 16384u - base_smem;

            auto launch_tiled = [&](auto bn_tag, auto pad_tag, auto gate_tag) {
                constexpr int  BN_T = decltype(bn_tag)::value;
                constexpr bool PAD  = decltype(pad_tag)::value;
                constexpr bool GT   = decltype(gate_tag)::value;
                fp4_hfma2_tiled_mmid_sm60<BN_T, PAD, GT><<<grid_t, 128, dyn_smem, stream>>>(
                    (const uint8_t *) w_ptr, GT ? (const uint8_t *) g_ptr : nullptr,
                    y_q_ptr, y_d_ptr, ids_dst.get(), tile_spec.get(), (float *) dst->data,
                    w_scale_ptr, g_scale_ptr,
                    (int) ne01, (int) ne00, (int) ne02, (int) n_expert_used, (int) ne11,
                    (int64_t) nb01, (int64_t) nb02, s1, s2, glu_op, glu_limit);
            };
            auto run_bn = [&](auto pad_tag, auto gate_tag) {
                if (bn == 16) launch_tiled(std::integral_constant<int, 16>{}, pad_tag, gate_tag);
                else          launch_tiled(std::integral_constant<int, 32>{}, pad_tag, gate_tag);
            };
            if (x_padded) {
                if (has_gate) run_bn(std::true_type{}, std::true_type{});
                else          run_bn(std::true_type{}, std::false_type{});
            } else {
                if (has_gate) run_bn(std::false_type{}, std::true_type{});
                else          run_bn(std::false_type{}, std::false_type{});
            }
            return true;
        }
        if (n_tokens > max_mmid_n) return false;
    }

    const int rows_per_cta = (has_gate ? 2 : 4) * 4;
    const dim3 grid((unsigned int) ((ne01 + rows_per_cta - 1) / rows_per_cta),
                    (unsigned int) dst->ne[1],
                    (unsigned int) n_tokens);
    const int64_t ids_stride = ids->nb[1] / sizeof(int32_t);

    auto launch_mmid = [&](auto mx_tag, auto pad_tag, auto gate_tag) {
        constexpr bool MX  = decltype(mx_tag)::value;
        constexpr bool PAD = decltype(pad_tag)::value;
        constexpr bool GT  = decltype(gate_tag)::value;
        fp4_mul_mat_id_sm60<MX, PAD, GT><<<grid, 128, 0, stream>>>(
            (const uint8_t *) w_ptr, GT ? (const uint8_t *) g_ptr : nullptr,
            y_q_ptr, y_d_ptr, (const int32_t *) ids->data, (float *) dst->data,
            w_scale_ptr, g_scale_ptr,
            (int) ne01, (int) ne00, (int) ne02, (int) ne11,
            (int64_t) nb01, (int64_t) nb02, s1, s2, ids_stride, glu_op, glu_limit);
    };
    auto dispatch_pad_gate = [&](auto mx_tag) {
        if (x_padded) {
            if (has_gate) launch_mmid(mx_tag, std::true_type{}, std::true_type{});
            else          launch_mmid(mx_tag, std::true_type{}, std::false_type{});
        } else {
            if (has_gate) launch_mmid(mx_tag, std::false_type{}, std::true_type{});
            else          launch_mmid(mx_tag, std::false_type{}, std::false_type{});
        }
    };
    if (is_mxfp4) dispatch_pad_gate(std::true_type{});
    else          dispatch_pad_gate(std::false_type{});
    return true;
}

template <bool X_PADDED>
__launch_bounds__(128, 6)
static __global__ void fp4_gemv_pair_hfma2_sm60(
        const uint8_t * __restrict__ W_a, const uint8_t * __restrict__ W_b,
        const uint4   * __restrict__ y_q, const float   * __restrict__ y_d,
        float         * __restrict__ D_a, float         * __restrict__ D_b,
        const float   * __restrict__ sa,  const float   * __restrict__ sb,
        int M_a, int M_b, int tiles_a, int K, int nb01_a, int nb01_b) {
#if NV130
    const bool is_b  = (int) blockIdx.x >= tiles_a;
    const int  cta_x = is_b ? ((int) blockIdx.x - tiles_a) : (int) blockIdx.x;
    const uint8_t * W_ptr = is_b ? W_b : W_a;
    float         * D_ptr = is_b ? D_b : D_a;
    const float   * s_ptr = is_b ? sb  : sa;
    const int       M     = is_b ? M_b : M_a;
    const int       nb01  = is_b ? nb01_b : nb01_a;

    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int row0    = (cta_x * 4 + warp_id) * 4;
    if (row0 >= M) return;

    float acc[4] = {0.0f};
    if constexpr (X_PADDED) {
        const int sup_lane = lane_id >> 3;
        const int k_grp    = lane_id & 7;
        const int n_sup    = K >> 8;
        for (int sup_idx = sup_lane; sup_idx < n_sup; sup_idx += 4) {
            const int sub0 = (sup_idx << 4) + (k_grp << 1);
            half2 yh0[8], yh1[8];
            uint4 * y0_u4 = reinterpret_cast<uint4 *>(yh0);
            uint4 * y1_u4 = reinterpret_cast<uint4 *>(yh1);
            y0_u4[0] = __ldg(&y_q[sub0 * 2 + 0]);
            y0_u4[1] = __ldg(&y_q[sub0 * 2 + 1]);
            y1_u4[0] = __ldg(&y_q[sub0 * 2 + 2]);
            y1_u4[1] = __ldg(&y_q[sub0 * 2 + 3]);
            const float2 dy01 = __ldg(reinterpret_cast<const float2 *>(y_d + sub0));
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int row = row0 + r;
                if (row < M) {
                    const super_nvfp4_x4 * sup = reinterpret_cast<const super_nvfp4_x4 *>(W_ptr + int64_t(row) * nb01) + sup_idx;
                    const uint4 q4 = __ldg(reinterpret_cast<const uint4 *>(sup->qs) + k_grp);
                    const uint32_t d_pair = __ldg(&sup->d[k_grp >> 1]);
                    const uint32_t d16 = (k_grp & 1) ? (d_pair >> 16) : d_pair;
                    const float dw0 = no_fp4_ue4m3_to_float(d16 & 0xFFu);
                    const float dw1 = no_fp4_ue4m3_to_float((d16 >> 8) & 0xFFu);
                    acc[r] += fp4_dot16_eo(q4.x, q4.y, yh0) * (dw0 * dy01.x)
                            + fp4_dot16_eo(q4.z, q4.w, yh1) * (dw1 * dy01.y);
                }
            }
        }
    } else {
        const int n_sub = K >> 4;
        for (int sub_idx = lane_id; sub_idx < n_sub; sub_idx += 32) {
            half2 yh[8];
            uint4 * y_u4 = reinterpret_cast<uint4 *>(yh);
            y_u4[0] = __ldg(&y_q[sub_idx * 2 + 0]);
            y_u4[1] = __ldg(&y_q[sub_idx * 2 + 1]);
            const float dy = __ldg(&y_d[sub_idx]);
            const int blk_idx = sub_idx >> 2;
            const int sub_in_blk = sub_idx & 3;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int row = row0 + r;
                if (row < M) {
                    const block_nvfp4 * blk = reinterpret_cast<const block_nvfp4 *>(W_ptr + int64_t(row) * nb01) + blk_idx;
                    const float dw = no_fp4_ue4m3_to_float(__ldg(&blk->d[sub_in_blk]));
                    const uint32_t u0 = __ldg(reinterpret_cast<const uint32_t *>(blk->qs + sub_in_blk * 8 + 0));
                    const uint32_t u1 = __ldg(reinterpret_cast<const uint32_t *>(blk->qs + sub_in_blk * 8 + 4));
                    acc[r] += fp4_dot16_eo(u0, u1, yh) * (dw * dy);
                }
            }
        }
    }
    const float ws = s_ptr ? __ldg(s_ptr) : 1.0f;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        acc[r] = warp_reduce_sum<32>(acc[r]);
        if (lane_id == 0 && row0 + r < M) D_ptr[row0 + r] = acc[r] * ws;
    }
#else
    GGML_UNUSED_VARS(W_a, W_b, y_q, y_d, D_a, D_b, sa, sb, M_a, M_b, tiles_a, K, nb01_a, nb01_b);
#endif
}

template <int BN, bool X_PADDED>
__launch_bounds__(128, (BN <= 4) ? 6 : 3)
static __global__ void fp4_gemm_pair_smem_y_sm60(
        const uint8_t * __restrict__ W_a, const uint8_t * __restrict__ W_b,
        const uint4   * __restrict__ y_q, const float   * __restrict__ y_d,
        float         * __restrict__ D_a, float         * __restrict__ D_b,
        const float   * __restrict__ sa,  const float   * __restrict__ sb,
        int M_a, int M_b, int tiles_a, int N, int K,
        int nb01_a, int nb01_b, int ldc_a, int ldc_b) {
#if NV130
    constexpr int ROWS_PER_WARP = (BN == 8) ? 2 : 4;
    const bool is_b  = (int) blockIdx.x >= tiles_a;
    const int  cta_x = is_b ? ((int) blockIdx.x - tiles_a) : (int) blockIdx.x;
    const uint8_t * W_ptr = is_b ? W_b : W_a;
    float         * D_ptr = is_b ? D_b : D_a;
    const float   * s_ptr = is_b ? sb  : sa;
    const int       M     = is_b ? M_b : M_a;
    const int       nb01  = is_b ? nb01_b : nb01_a;
    const int       ldc   = is_b ? ldc_b  : ldc_a;

    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int row0    = (cta_x * 4 + warp_id) * ROWS_PER_WARP;
    const int n_sub   = K >> 4;
    const int n_sup   = K >> 8;
    const int total_steps = (n_sub + 63) >> 6;

    __shared__ uint4  sY0a[BN][32], sY0b[BN][32], sY1a[BN][32], sY1b[BN][32];
    __shared__ float2 sYd[BN][32];
    float acc[ROWS_PER_WARP][BN] = {{0.0f}};

    for (int step = 0; step < total_steps; ++step) {
        for (int idx = threadIdx.x; idx < BN * 32; idx += 128) {
            const int j      = idx >> 5;
            const int p      = idx & 31;
            const int g_sub0 = (step << 6) + (p << 1);
            if (j < N && g_sub0 < n_sub) {
                const int64_t y_idx = int64_t(j) * n_sub + g_sub0;
                sY0a[j][p] = __ldg(&y_q[y_idx * 2 + 0]);
                sY0b[j][p] = __ldg(&y_q[y_idx * 2 + 1]);
                sY1a[j][p] = __ldg(&y_q[(y_idx + 1) * 2 + 0]);
                sY1b[j][p] = __ldg(&y_q[(y_idx + 1) * 2 + 1]);
                sYd[j][p]  = __ldg(reinterpret_cast<const float2 *>(&y_d[y_idx]));
            } else {
                const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
                sY0a[j][p] = z4; sY0b[j][p] = z4; sY1a[j][p] = z4; sY1b[j][p] = z4;
                sYd[j][p]  = make_float2(0.0f, 0.0f);
            }
        }
        __syncthreads();
        const int sup_lane = lane_id >> 3;
        const int k_grp    = lane_id & 7;
        const int sup_idx  = (step << 2) + sup_lane;
        const int g_sub0   = (step << 6) + (lane_id << 1);
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            const int row = row0 + r;
            if (row < M && (X_PADDED ? (sup_idx < n_sup) : (g_sub0 < n_sub))) {
                uint32_t u0 = 0, u1 = 0, u2 = 0, u3 = 0;
                float dw0 = 0.0f, dw1 = 0.0f;
                if constexpr (X_PADDED) {
                    const super_nvfp4_x4 * sup = reinterpret_cast<const super_nvfp4_x4 *>(W_ptr + int64_t(row) * nb01) + sup_idx;
                    const uint4 q4 = __ldg(reinterpret_cast<const uint4 *>(sup->qs) + k_grp);
                    u0 = q4.x; u1 = q4.y; u2 = q4.z; u3 = q4.w;
                    const uint32_t d_pair = __ldg(&sup->d[k_grp >> 1]);
                    const uint32_t d16 = (k_grp & 1) ? (d_pair >> 16) : d_pair;
                    dw0 = no_fp4_ue4m3_to_float(d16 & 0xFFu);
                    dw1 = no_fp4_ue4m3_to_float((d16 >> 8) & 0xFFu);
                } else {
                    const block_nvfp4 * blk = reinterpret_cast<const block_nvfp4 *>(W_ptr + int64_t(row) * nb01) + (g_sub0 >> 2);
                    const int sub_in_blk = g_sub0 & 2;
                    dw0 = no_fp4_ue4m3_to_float(__ldg(&blk->d[sub_in_blk + 0]));
                    dw1 = no_fp4_ue4m3_to_float(__ldg(&blk->d[sub_in_blk + 1]));
                    u0  = __ldg(reinterpret_cast<const uint32_t *>(blk->qs + (sub_in_blk + 0) * 8 + 0));
                    u1  = __ldg(reinterpret_cast<const uint32_t *>(blk->qs + (sub_in_blk + 0) * 8 + 4));
                    u2  = __ldg(reinterpret_cast<const uint32_t *>(blk->qs + (sub_in_blk + 1) * 8 + 0));
                    u3  = __ldg(reinterpret_cast<const uint32_t *>(blk->qs + (sub_in_blk + 1) * 8 + 4));
                }
                half2 w_eo[8];
                fp4_unpack16_eo(u0, u1, w_eo);
                fp4_dot16_multi_sy<BN>(w_eo, sY0a, sY0b, sYd, false, dw0, lane_id, acc[r]);
                fp4_unpack16_eo(u2, u3, w_eo);
                fp4_dot16_multi_sy<BN>(w_eo, sY1a, sY1b, sYd, true,  dw1, lane_id, acc[r]);
            }
        }
        __syncthreads();
    }
    const float ws = s_ptr ? __ldg(s_ptr) : 1.0f;
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        if constexpr (BN == 2) {
            const float v = warp_reduce_sum2(acc[r][0], acc[r][1], lane_id);
            if (lane_id < 2 && row0 + r < M && lane_id < N) D_ptr[int64_t(lane_id) * ldc + row0 + r] = v * ws;
        } else {
            #pragma unroll
            for (int jb = 0; jb < BN; jb += 4) {
                const float v = warp_reduce_sum4(acc[r][jb + 0], acc[r][jb + 1], acc[r][jb + 2], acc[r][jb + 3], lane_id);
                const int j = jb + lane_id;
                if (lane_id < 4 && row0 + r < M && j < N) D_ptr[int64_t(j) * ldc + row0 + r] = v * ws;
            }
        }
    }
#else
    GGML_UNUSED_VARS(W_a, W_b, y_q, y_d, D_a, D_b, sa, sb, M_a, M_b, tiles_a, N, K, nb01_a, nb01_b, ldc_a, ldc_b);
#endif
}

bool ggml_cuda_mul_mat_fp4_pair(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0_a, const ggml_tensor * src0_b, const ggml_tensor * src1,
        ggml_tensor * dst_a, ggml_tensor * dst_b,
        const ggml_tensor * scale_a, const ggml_tensor * scale_b) {
    if (!nv_opt_fp4()) return false;
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!nv_is_130(cc)) return false;

    if (src0_a->type != GGML_TYPE_NVFP4 || src0_b->type != GGML_TYPE_NVFP4 ||
            src1->type != GGML_TYPE_F32 || dst_a->type != GGML_TYPE_F32 || dst_b->type != GGML_TYPE_F32) {
        return false;
    }
    if (src0_a->ne[0] != src0_b->ne[0] || src0_a->ne[0] != src1->ne[0] ||
            src0_a->ne[0] % 64 != 0 || src1->ne[1] > 8 ||
            src0_a->ne[2] != 1 || src0_a->ne[3] != 1 || src0_b->ne[2] != 1 || src0_b->ne[3] != 1 ||
            src1->ne[2] != 1 || src1->ne[3] != 1 ||
            !ggml_is_contiguous(src0_a) || !ggml_is_contiguous(src0_b) || !ggml_is_contiguous(src1) ||
            !ggml_is_contiguous(dst_a) || !ggml_is_contiguous(dst_b)) {
        return false;
    }
    if (!ggml_cuda_is_aligned(src1, 16) || (src1->nb[1] % 16) != 0 ||
            !ggml_cuda_is_aligned(src0_a, 4) || (src0_a->nb[1] % 4) != 0 ||
            !ggml_cuda_is_aligned(src0_b, 4) || (src0_b->nb[1] % 4) != 0) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    bool pad_a = false, pad_b = false;
    const void * wa_ptr = ggml_cuda_get_padded_weight(src0_a, stream, &pad_a);
    const void * wb_ptr = ggml_cuda_get_padded_weight(src0_b, stream, &pad_b);
    if (pad_a != pad_b || (pad_a && (src0_a->ne[0] % 256 != 0))) {
        return false;
    }

    const int n_sub = (int) (src0_a->ne[0] >> 4);
    const int64_t total_sub = (int64_t) src1->ne[1] * n_sub;
    ggml_cuda_pool_alloc<uint4> y_q_buf(ctx.pool());
    ggml_cuda_pool_alloc<float> y_d_buf(ctx.pool());
    const uint4 * y_q_ptr = nullptr;
    const float * y_d_ptr = nullptr;
    const bool use_fused_pack = ctx.curr_stream_no == 0 &&
                                ctx.fp4_yq_scratch != nullptr &&
                                !ctx.fp4_packed_col_scaled &&
                                ctx.fp4_packed_node == src1 && ctx.fp4_packed_data == src1->data &&
                                (size_t) total_sub <= ggml_backend_cuda_context::FP4_SCRATCH_MAX_SUB;
    if (use_fused_pack) {
        y_q_ptr = ctx.fp4_yq_scratch;
        y_d_ptr = ctx.fp4_yd_scratch;
    } else {
        y_q_buf.alloc((size_t) total_sub * 2);
        y_d_buf.alloc((size_t) total_sub);
        fp4_pack_y_eo_sm60<false><<<(unsigned int) ((total_sub + 127) / 128), 128, 0, stream>>>(
            (const float *) src1->data, y_q_buf.ptr, y_d_buf.ptr, n_sub, (int) src1->ne[1], 1, (int) (src1->nb[1] / sizeof(float)), 0);
        y_q_ptr = y_q_buf.ptr;
        y_d_ptr = y_d_buf.ptr;
    }

    const float * sa_ptr = scale_a ? (const float *) scale_a->data : nullptr;
    const float * sb_ptr = scale_b ? (const float *) scale_b->data : nullptr;
    const int M_a = (int) src0_a->ne[1], M_b = (int) src0_b->ne[1];
    const int N   = (int) src1->ne[1],   K   = (int) src0_a->ne[0];

    if (N == 1) {
        const int tiles_a = (M_a + 15) / 16;
        const int tiles_b = (M_b + 15) / 16;
        if (pad_a) fp4_gemv_pair_hfma2_sm60<true><<<tiles_a + tiles_b, 128, 0, stream>>>(
            (const uint8_t *) wa_ptr, (const uint8_t *) wb_ptr, y_q_ptr, y_d_ptr,
            (float *) dst_a->data, (float *) dst_b->data, sa_ptr, sb_ptr,
            M_a, M_b, tiles_a, K, (int) src0_a->nb[1], (int) src0_b->nb[1]);
        else       fp4_gemv_pair_hfma2_sm60<false><<<tiles_a + tiles_b, 128, 0, stream>>>(
            (const uint8_t *) wa_ptr, (const uint8_t *) wb_ptr, y_q_ptr, y_d_ptr,
            (float *) dst_a->data, (float *) dst_b->data, sa_ptr, sb_ptr,
            M_a, M_b, tiles_a, K, (int) src0_a->nb[1], (int) src0_b->nb[1]);
        return true;
    }

    const int rows_per_cta = (N > 4) ? 8 : 16;
    const int tiles_a = (M_a + rows_per_cta - 1) / rows_per_cta;
    const int tiles_b = (M_b + rows_per_cta - 1) / rows_per_cta;
    auto launch_pair = [&](auto bn_tag, auto pad_tag) {
        constexpr int  BN_S = decltype(bn_tag)::value;
        constexpr bool PAD  = decltype(pad_tag)::value;
        fp4_gemm_pair_smem_y_sm60<BN_S, PAD><<<tiles_a + tiles_b, 128, 0, stream>>>(
            (const uint8_t *) wa_ptr, (const uint8_t *) wb_ptr, y_q_ptr, y_d_ptr,
            (float *) dst_a->data, (float *) dst_b->data, sa_ptr, sb_ptr,
            M_a, M_b, tiles_a, N, K, (int) src0_a->nb[1], (int) src0_b->nb[1],
            (int) (dst_a->nb[1] / sizeof(float)), (int) (dst_b->nb[1] / sizeof(float)));
    };
    if (pad_a) {
        if (N <= 2)      launch_pair(std::integral_constant<int, 2>{}, std::true_type{});
        else if (N <= 4) launch_pair(std::integral_constant<int, 4>{}, std::true_type{});
        else             launch_pair(std::integral_constant<int, 8>{}, std::true_type{});
    } else {
        if (N <= 2)      launch_pair(std::integral_constant<int, 2>{}, std::false_type{});
        else if (N <= 4) launch_pair(std::integral_constant<int, 4>{}, std::false_type{});
        else             launch_pair(std::integral_constant<int, 8>{}, std::false_type{});
    }
    return true;
}

#else

bool ggml_cuda_mul_mat_fp4(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const ggml_tensor * weight_scale,
        const ggml_tensor * gate, const ggml_tensor * gate_scale,
        ggml_glu_op glu_op, float glu_limit) {
    GGML_UNUSED_VARS(ctx, src0, src1, dst, weight_scale, gate, gate_scale, glu_op, glu_limit);
    return false;
}

bool ggml_cuda_mul_mat_id_fp4(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_tensor * weight_scale,
        const ggml_tensor * gate, const ggml_tensor * gate_scale,
        ggml_glu_op glu_op, float glu_limit) {
    GGML_UNUSED_VARS(ctx, src0, src1, ids, dst, weight_scale, gate, gate_scale, glu_op, glu_limit);
    return false;
}

#endif
