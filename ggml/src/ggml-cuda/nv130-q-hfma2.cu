#include "nv130-q-hfma2.cuh"
#include "nv130-autotune.cuh"
#include "nv-pad.cuh"
#include "no_int_hfma2.cuh"
#include "mmid.cuh"
#include "unary.cuh"
#include "quantize.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

#if NV130
static __device__ __forceinline__ float q_hfma2_apply_glu(float val, float gate_val, ggml_glu_op op, float limit) {
    switch (op) {
        case GGML_GLU_OP_SWIGLU:       return val * ggml_cuda_op_silu_single(gate_val);
        case GGML_GLU_OP_GEGLU:        return val * ggml_cuda_op_gelu_single(gate_val);
        case GGML_GLU_OP_SWIGLU_OAI:   return ggml_cuda_op_swiglu_oai_single(gate_val, val);
        case GGML_GLU_OP_SWIGLU_CLAMP: return ggml_cuda_op_swiglu_clamp_single(gate_val, val, limit);
        default:                       return val * gate_val;
    }
}

template <bool FAST_SWIGLU>
static __device__ __forceinline__ float q_hfma2_apply_glu_t(float val, float gate_val, ggml_glu_op op, float limit) {
    if constexpr (FAST_SWIGLU) {
        return val * ggml_cuda_op_silu_single(gate_val);
    } else {
        return q_hfma2_apply_glu(val, gate_val, op, limit);
    }
}

static __device__ __forceinline__ uint32_t q_hfma2_load_u32_b2(const void * p) {
    const uint16_t * p16 = reinterpret_cast<const uint16_t *>(p);
    return static_cast<uint32_t>(__ldg(&p16[0])) | (static_cast<uint32_t>(__ldg(&p16[1])) << 16);
}

static __device__ __forceinline__ void q_hfma2_decode_k4_sc_min(
        const uint8_t * scales, int is, float & sc0, float & m0, float & sc1, float & m1) {
    const auto decode = [&](int j, float & sc, float & m) {
        if (j < 4) {
            sc = (float) (scales[j] & 63);
            m  = (float) (scales[j + 4] & 63);
        } else {
            sc = (float) ((scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4));
            m  = (float) ((scales[j + 4] >>  4) | ((scales[j - 0] >> 6) << 4));
        }
    };
    decode(is + 0, sc0, m0);
    decode(is + 1, sc1, m1);
}

static __device__ __forceinline__ int q_hfma2_iq_apply_signs4(uint32_t grid, uint32_t s4) {
    const uint32_t m8 = (s4 * 0x00204081u) & 0x01010101u;
    const uint32_t mask = (m8 << 8) - m8;
    return (int) ((grid ^ mask) + m8);
}

static __device__ __forceinline__ int q_hfma2_iq_vmad_pre_y(int grid, no_dp4a_odd yv, int sumi) {
    return no_dp4a_gemv(no_dp4a_unpack_odd(grid), yv, sumi);
}
#endif

// ---------------------------------------------------------------------------
// One-time Activation Pre-Pack: F32 [K, ne11, ne12] -> FP16 even/odd uint4 y_q
// ---------------------------------------------------------------------------
__launch_bounds__(128, 8)
static __global__ void q_hfma2_pack_y32_sm60(
        const float * __restrict__ Y,
        uint4       * __restrict__ y_q,
        int n_b32, int ne11, int ne12, int nb11_f, int nb12_f) {
#if NV130
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t) ne11 * ne12 * n_b32;
    if (idx >= total) return;

    const int64_t vec_idx = idx / n_b32;
    const int b32 = (int) (idx % n_b32);
    const int c1  = (int) (vec_idx % ne11);
    const int c2  = (int) (vec_idx / ne11);
    const float * yp = Y + int64_t(c1) * nb11_f + int64_t(c2) * nb12_f + (b32 << 5);

    half2 yh[16];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float4 fv = *reinterpret_cast<const float4 *>(yp + i * 4);
        yh[i * 2 + 0] = __float22half2_rn(make_float2(fv.x, fv.z));
        yh[i * 2 + 1] = __float22half2_rn(make_float2(fv.y, fv.w));
    }

    const uint4 * src4 = reinterpret_cast<const uint4 *>(yh);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        y_q[idx * 4 + k] = src4[k];
    }
#else
    GGML_UNUSED_VARS(Y, y_q, n_b32, ne11, ne12, nb11_f, nb12_f);
#endif
}

// ---------------------------------------------------------------------------
// Path 2 (N = 2..8): Cooperative SMEM Y Pack + Hoisted yh + HFMA2 Vec Kernel
// ---------------------------------------------------------------------------
template <ggml_type TYPE, int BN, bool X_PADDED, bool HAS_GATE, bool SPLIT_K>
__launch_bounds__(128, ((BN == 8 || (BN == 4 && HAS_GATE)) && TYPE != GGML_TYPE_Q8_0) ? 3 : 4)
static __global__ void q_hfma2_vec_sm60(
        const uint8_t * __restrict__ W_ptr,
        const uint8_t * __restrict__ G_ptr,
        const float   * __restrict__ Y_ptr,
        float         * __restrict__ D_ptr,
        int M, int N, int K, int nb01, int nb11_f, int ldc,
        ggml_glu_op glu_op, float glu_limit, int split_k) {
#if NV130
    constexpr int ROWS_PER_WARP = (HAS_GATE && BN == 8) ? 1 : ((HAS_GATE || BN == 8) ? 2 : 4);
    if (blockIdx.x * 4 * ROWS_PER_WARP >= M) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int row0    = (blockIdx.x * 4 + warp_id) * ROWS_PER_WARP;

    const int sk    = SPLIT_K ? blockIdx.z : 0;
    const int n_b32 = K >> 5;
    constexpr int STEP_B32 = (TYPE == GGML_TYPE_Q8_0) ? 16 : 32;
    const int total_steps = (TYPE == GGML_TYPE_Q8_0) ? ((n_b32 + 15) >> 4)
                          : (TYPE == GGML_TYPE_Q4_0) ? ((n_b32 + 31) >> 5)
                                                     : (((K >> 8) + 3) >> 2);
    const int s0 = SPLIT_K ? ((total_steps * sk) / split_k) : 0;
    const int s1 = SPLIT_K ? ((total_steps * (sk + 1)) / split_k) : total_steps;

    __shared__ alignas(16) uint4  sY_q[BN][STEP_B32 * 4];
    __shared__ alignas(16) float4 sY_ds[BN][STEP_B32];

    float acc[ROWS_PER_WARP][BN]   = {{0.0f}};
    float acc_g[ROWS_PER_WARP][BN] = {{0.0f}};

    auto pack_step_y = [&](int step) {
        const int base_b32 = step * STEP_B32;
        const int quad_base = threadIdx.x & 28;
        for (int idx = threadIdx.x; idx < BN * STEP_B32 * 4; idx += 128) {
            const int sub_t    = idx & 3;
            const int b32_slot = idx >> 2;
            const int j        = b32_slot / STEP_B32;
            const int s        = b32_slot & (STEP_B32 - 1);
            const int g_b32    = base_b32 + s;

            float4 f0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 f1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (j < N && g_b32 < n_b32) {
                const float * yp = Y_ptr + int64_t(j) * nb11_f + (g_b32 << 5) + (sub_t << 3);
                f0 = *reinterpret_cast<const float4 *>(yp + 0);
                f1 = *reinterpret_cast<const float4 *>(yp + 4);
            }

            float amax = fmaxf(
                fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w))),
                fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w))));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));

            const float s8  = (f0.x + f0.y + f0.z + f0.w) + (f1.x + f1.y + f1.z + f1.w);
            const float s16 = s8 + __shfl_xor_sync(0xffffffff, s8, 1);
            const float sum_y0 = __shfl_sync(0xffffffff, s16, quad_base + 0);
            const float sum_y1 = __shfl_sync(0xffffffff, s16, quad_base + 2);

            const float inv_y = (amax > 0.0f) ? (32768.0f / amax) : 0.0f;
            half2 h4[4];
            h4[0] = __float22half2_rn(make_float2(f0.x * inv_y, f0.z * inv_y));
            h4[1] = __float22half2_rn(make_float2(f0.y * inv_y, f0.w * inv_y));
            h4[2] = __float22half2_rn(make_float2(f1.x * inv_y, f1.z * inv_y));
            h4[3] = __float22half2_rn(make_float2(f1.y * inv_y, f1.w * inv_y));

            sY_q[j][s * 4 + sub_t] = *reinterpret_cast<const uint4 *>(h4);
            if (sub_t == 0) {
                sY_ds[j][s] = make_float4(amax * 8.0f, sum_y0 + sum_y1, sum_y0, sum_y1);
            }
        }
        __syncthreads();
    };

    if constexpr (TYPE == GGML_TYPE_Q8_0) {
        const int b_in_warp = lane_id >> 1;
        const int half16    = lane_id & 1;

        for (int step = s0; step < s1; ++step) {
            pack_step_y(step);
            const int g_b32 = (step << 4) + b_in_warp;
            if (g_b32 < n_b32) {
                half2 yh[BN][8];
                float y_scale[BN];
                float y_sum16[BN];
                #pragma unroll
                for (int j = 0; j < BN; ++j) {
                    if (j < N) {
                        uint4 * y_u4 = reinterpret_cast<uint4 *>(yh[j]);
                        y_u4[0] = sY_q[j][b_in_warp * 4 + half16 * 2 + 0];
                        y_u4[1] = sY_q[j][b_in_warp * 4 + half16 * 2 + 1];
                        const float4 yds = sY_ds[j][b_in_warp];
                        y_scale[j] = yds.x * 16.0f;
                        y_sum16[j] = 128.0f * (half16 ? yds.w : yds.z);
                    }
                }

                auto eval_row = [&](const uint8_t * mat_ptr, int row, float dst_acc[BN]) {
                    uint32_t q4[4];
                    float dw;
                    if constexpr (X_PADDED) {
                        const super_q8_0_x4 * sup = reinterpret_cast<const super_q8_0_x4 *>(mat_ptr + int64_t(row) * nb01) + (g_b32 >> 2);
                        const int sub = g_b32 & 3;
                        const uint2 * qp2 = reinterpret_cast<const uint2 *>(sup->qs + sub * 32 + half16 * 16);
                        const uint2 a = __ldg(&qp2[0]);
                        const uint2 b = __ldg(&qp2[1]);
                        q4[0] = a.x; q4[1] = a.y; q4[2] = b.x; q4[3] = b.y;
                        dw = __half2float(__ldg(&sup->d[sub]));
                    } else {
                        const block_q8_0 * blk = reinterpret_cast<const block_q8_0 *>(mat_ptr + int64_t(row) * nb01) + g_b32;
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) q4[k] = q_hfma2_load_u32_b2(blk->qs + half16 * 16 + k * 4);
                        dw = __half2float(__ldg(&blk->d));
                    }
                    half2 w[8];
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) no_int8x4_to_half2x2_sub_raw(q4[k], w[k * 2 + 0], w[k * 2 + 1]);

                    #pragma unroll
                    for (int j = 0; j < BN; ++j) {
                        if (j < N) {
                            dst_acc[j] += dw * (no_hfma2_dot16(w, yh[j]) * y_scale[j] - y_sum16[j]);
                        }
                    }
                };

                #pragma unroll
                for (int r = 0; r < ROWS_PER_WARP; ++r) {
                    const int row = row0 + r;
                    if (row < M) {
                        eval_row(W_ptr, row, acc[r]);
                        if constexpr (HAS_GATE) eval_row(G_ptr, row, acc_g[r]);
                    }
                }
            }
            __syncthreads();
        }
    } else if constexpr (TYPE == GGML_TYPE_Q4_0) {
        for (int step = s0; step < s1; ++step) {
            pack_step_y(step);
            const int g_b32 = (step << 5) + lane_id;
            if (g_b32 < n_b32) {
                auto load_row_w = [&](const uint8_t * mat_ptr, int row, half2 w[16], float & dw) {
                    uint32_t q4[4];
                    if constexpr (X_PADDED) {
                        const super_q4_0_x4 * sup = reinterpret_cast<const super_q4_0_x4 *>(mat_ptr + int64_t(row) * nb01) + (g_b32 >> 2);
                        const int sub = g_b32 & 3;
                        const uint2 * qp2 = reinterpret_cast<const uint2 *>(sup->qs + sub * 16);
                        const uint2 a = __ldg(&qp2[0]);
                        const uint2 b = __ldg(&qp2[1]);
                        q4[0] = a.x; q4[1] = a.y; q4[2] = b.x; q4[3] = b.y;
                        dw = __half2float(__ldg(&sup->d[sub]));
                    } else {
                        const block_q4_0 * blk = reinterpret_cast<const block_q4_0 *>(mat_ptr + int64_t(row) * nb01) + g_b32;
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) q4[k] = q_hfma2_load_u32_b2(blk->qs + k * 4);
                        dw = __half2float(__ldg(&blk->d));
                    }
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) no_int4x8_to_half2x4_sub_raw(q4[k], w[k * 2 + 0], w[k * 2 + 1], w[8 + k * 2 + 0], w[8 + k * 2 + 1]);
                };

                if constexpr (BN <= 4) {
                    half2 yh[BN][16];
                    float y_scale[BN];
                    float y_sum8[BN];
                    #pragma unroll
                    for (int j = 0; j < BN; ++j) {
                        if (j < N) {
                            uint4 * y_u4 = reinterpret_cast<uint4 *>(yh[j]);
                            #pragma unroll
                            for (int k = 0; k < 4; ++k) y_u4[k] = sY_q[j][lane_id * 4 + k];
                            const float4 yds = sY_ds[j][lane_id];
                            y_scale[j] = yds.x;
                            y_sum8[j]  = 8.0f * yds.y;
                        }
                    }
                    #pragma unroll
                    for (int r = 0; r < ROWS_PER_WARP; ++r) {
                        const int row = row0 + r;
                        if (row < M) {
                            half2 w[16];
                            float dw;
                            load_row_w(W_ptr, row, w, dw);
                            #pragma unroll
                            for (int j = 0; j < BN; ++j) {
                                if (j < N) acc[r][j] += dw * (no_hfma2_dot32(w, yh[j]) * y_scale[j] - y_sum8[j]);
                            }
                            if constexpr (HAS_GATE) {
                                load_row_w(G_ptr, row, w, dw);
                                #pragma unroll
                                for (int j = 0; j < BN; ++j) {
                                    if (j < N) acc_g[r][j] += dw * (no_hfma2_dot32(w, yh[j]) * y_scale[j] - y_sum8[j]);
                                }
                            }
                        }
                    }
                } else {
                    if constexpr (HAS_GATE) {
                        const int row = row0;
                        if (row < M) {
                            half2 w[16], wg[16];
                            float dw, dg;
                            load_row_w(W_ptr, row, w, dw);
                            load_row_w(G_ptr, row, wg, dg);
                            #pragma unroll
                            for (int j = 0; j < BN; ++j) {
                                if (j < N) {
                                    half2 yh[16];
                                    uint4 * y_u4 = reinterpret_cast<uint4 *>(yh);
                                    #pragma unroll
                                    for (int k = 0; k < 4; ++k) y_u4[k] = sY_q[j][lane_id * 4 + k];
                                    const float4 yds = sY_ds[j][lane_id];
                                    const float sy8 = 8.0f * yds.y;
                                    acc[0][j]   += dw * (no_hfma2_dot32(w, yh)  * yds.x - sy8);
                                    acc_g[0][j] += dg * (no_hfma2_dot32(wg, yh) * yds.x - sy8);
                                }
                            }
                        }
                    } else {
                        half2 w0[16], w1[16];
                        float dw0 = 0.0f, dw1 = 0.0f;
                        const bool v0 = (row0 + 0 < M);
                        const bool v1 = (row0 + 1 < M);
                        if (v0) load_row_w(W_ptr, row0 + 0, w0, dw0);
                        if (v1) load_row_w(W_ptr, row0 + 1, w1, dw1);
                        #pragma unroll
                        for (int j = 0; j < BN; ++j) {
                            if (j < N) {
                                half2 yh[16];
                                uint4 * y_u4 = reinterpret_cast<uint4 *>(yh);
                                #pragma unroll
                                for (int k = 0; k < 4; ++k) y_u4[k] = sY_q[j][lane_id * 4 + k];
                                const float4 yds = sY_ds[j][lane_id];
                                const float sy8 = 8.0f * yds.y;
                                if (v0) acc[0][j] += dw0 * (no_hfma2_dot32(w0, yh) * yds.x - sy8);
                                if (v1) acc[1][j] += dw1 * (no_hfma2_dot32(w1, yh) * yds.x - sy8);
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }
    } else if constexpr (TYPE == GGML_TYPE_Q4_K || TYPE == GGML_TYPE_Q5_K) {
        const int n_sb       = K >> 8;
        const int sb_in_warp = lane_id >> 3;
        const int l8         = lane_id & 7;
        const int il         = l8 >> 1;
        const int half16     = l8 & 1;

        for (int step = s0; step < s1; ++step) {
            pack_step_y(step);
            const int g_sb = (step << 2) + sb_in_warp;
            if (g_sb < n_sb) {
                const int s_b32_0 = (sb_in_warp << 3) + (il << 1) + 0;
                const int s_b32_1 = s_b32_0 + 1;

                auto load_row_w = [&](const uint8_t * mat_ptr, int row,
                                      half2 w0[8], half2 w1[8], float & d0, float & d1, float & dm0, float & dm1) {
                    float dall, dmin, sc0, m0, sc1, m1;
                    if constexpr (TYPE == GGML_TYPE_Q4_K) {
                        const block_q4_K * blk = reinterpret_cast<const block_q4_K *>(mat_ptr + int64_t(row) * nb01) + g_sb;
                        const float2 dmf = __half22float2(__ldg(&blk->dm));
                        dall = dmf.x; dmin = dmf.y;
                        q_hfma2_decode_k4_sc_min(blk->scales, il * 2, sc0, m0, sc1, m1);
                        const uint32_t * qp = reinterpret_cast<const uint32_t *>(blk->qs + l8 * 16);
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            no_int4x8_to_half2x4_sub_raw(__ldg(&qp[k]), w0[k * 2 + 0], w0[k * 2 + 1], w1[k * 2 + 0], w1[k * 2 + 1]);
                        }
                    } else {
                        const block_q5_K * blk = reinterpret_cast<const block_q5_K *>(mat_ptr + int64_t(row) * nb01) + g_sb;
                        const float2 dmf = __half22float2(__ldg(&blk->dm));
                        dall = dmf.x; dmin = dmf.y;
                        q_hfma2_decode_k4_sc_min(blk->scales, il * 2, sc0, m0, sc1, m1);
                        const uint32_t * qlp = reinterpret_cast<const uint32_t *>(blk->qs + l8 * 16);
                        const uint32_t * qhp = reinterpret_cast<const uint32_t *>(blk->qh + half16 * 16);
                        const int h_shift = il * 2;
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            no_uint5x8_q5k_to_half2x4_sub_raw(__ldg(&qlp[k]), __ldg(&qhp[k]) >> h_shift,
                                                              w0[k * 2 + 0], w0[k * 2 + 1], w1[k * 2 + 0], w1[k * 2 + 1]);
                        }
                    }
                    d0  = dall * sc0 * (TYPE == GGML_TYPE_Q5_K ? 2.0f : 1.0f);
                    d1  = dall * sc1 * (TYPE == GGML_TYPE_Q5_K ? 2.0f : 1.0f);
                    dm0 = dmin * m0;
                    dm1 = dmin * m1;
                };

                if constexpr (BN <= 4) {
                    half2 yh0[BN][8], yh1[BN][8];
                    float yx0[BN], yx1[BN], sy0[BN], sy1[BN];
                    #pragma unroll
                    for (int j = 0; j < BN; ++j) {
                        if (j < N) {
                            uint4 * y0_u4 = reinterpret_cast<uint4 *>(yh0[j]);
                            uint4 * y1_u4 = reinterpret_cast<uint4 *>(yh1[j]);
                            y0_u4[0] = sY_q[j][s_b32_0 * 4 + half16 * 2 + 0];
                            y0_u4[1] = sY_q[j][s_b32_0 * 4 + half16 * 2 + 1];
                            y1_u4[0] = sY_q[j][s_b32_1 * 4 + half16 * 2 + 0];
                            y1_u4[1] = sY_q[j][s_b32_1 * 4 + half16 * 2 + 1];
                            const float4 yds0 = sY_ds[j][s_b32_0];
                            const float4 yds1 = sY_ds[j][s_b32_1];
                            yx0[j] = yds0.x; yx1[j] = yds1.x;
                            sy0[j] = half16 ? yds0.w : yds0.z;
                            sy1[j] = half16 ? yds1.w : yds1.z;
                        }
                    }
                    #pragma unroll
                    for (int r = 0; r < ROWS_PER_WARP; ++r) {
                        const int row = row0 + r;
                        if (row < M) {
                            half2 w0[8], w1[8];
                            float d0, d1, dm0, dm1;
                            load_row_w(W_ptr, row, w0, w1, d0, d1, dm0, dm1);
                            #pragma unroll
                            for (int j = 0; j < BN; ++j) {
                                if (j < N) {
                                    acc[r][j] += (d0 * no_hfma2_dot16(w0, yh0[j]) * yx0[j] - dm0 * sy0[j])
                                               + (d1 * no_hfma2_dot16(w1, yh1[j]) * yx1[j] - dm1 * sy1[j]);
                                }
                            }
                            if constexpr (HAS_GATE) {
                                load_row_w(G_ptr, row, w0, w1, d0, d1, dm0, dm1);
                                #pragma unroll
                                for (int j = 0; j < BN; ++j) {
                                    if (j < N) {
                                        acc_g[r][j] += (d0 * no_hfma2_dot16(w0, yh0[j]) * yx0[j] - dm0 * sy0[j])
                                                     + (d1 * no_hfma2_dot16(w1, yh1[j]) * yx1[j] - dm1 * sy1[j]);
                                    }
                                }
                            }
                        }
                    }
                } else {
                    if constexpr (HAS_GATE) {
                        const int row = row0;
                        if (row < M) {
                            half2 w0[8], w1[8], wg0[8], wg1[8];
                            float d0, d1, dm0, dm1, dg0, dg1, dmg0, dmg1;
                            load_row_w(W_ptr, row, w0, w1, d0, d1, dm0, dm1);
                            load_row_w(G_ptr, row, wg0, wg1, dg0, dg1, dmg0, dmg1);
                            #pragma unroll
                            for (int j = 0; j < BN; ++j) {
                                if (j < N) {
                                    half2 yh0[8], yh1[8];
                                    uint4 * y0_u4 = reinterpret_cast<uint4 *>(yh0);
                                    uint4 * y1_u4 = reinterpret_cast<uint4 *>(yh1);
                                    y0_u4[0] = sY_q[j][s_b32_0 * 4 + half16 * 2 + 0];
                                    y0_u4[1] = sY_q[j][s_b32_0 * 4 + half16 * 2 + 1];
                                    y1_u4[0] = sY_q[j][s_b32_1 * 4 + half16 * 2 + 0];
                                    y1_u4[1] = sY_q[j][s_b32_1 * 4 + half16 * 2 + 1];
                                    const float4 yds0 = sY_ds[j][s_b32_0];
                                    const float4 yds1 = sY_ds[j][s_b32_1];
                                    const float sy0 = half16 ? yds0.w : yds0.z;
                                    const float sy1 = half16 ? yds1.w : yds1.z;
                                    const float dot0 = no_hfma2_dot16(w0, yh0) * yds0.x;
                                    const float dot1 = no_hfma2_dot16(w1, yh1) * yds1.x;
                                    acc[0][j]   += (d0  * dot0 - dm0  * sy0) + (d1  * dot1 - dm1  * sy1);
                                    acc_g[0][j] += (dg0 * no_hfma2_dot16(wg0, yh0) * yds0.x - dmg0 * sy0)
                                                 + (dg1 * no_hfma2_dot16(wg1, yh1) * yds1.x - dmg1 * sy1);
                                }
                            }
                        }
                    } else {
                        half2 w0_a[8], w1_a[8], w0_b[8], w1_b[8];
                        float d0_a = 0.0f, d1_a = 0.0f, dm0_a = 0.0f, dm1_a = 0.0f;
                        float d0_b = 0.0f, d1_b = 0.0f, dm0_b = 0.0f, dm1_b = 0.0f;
                        const bool v0 = (row0 + 0 < M);
                        const bool v1 = (row0 + 1 < M);
                        if (v0) load_row_w(W_ptr, row0 + 0, w0_a, w1_a, d0_a, d1_a, dm0_a, dm1_a);
                        if (v1) load_row_w(W_ptr, row0 + 1, w0_b, w1_b, d0_b, d1_b, dm0_b, dm1_b);
                        #pragma unroll
                        for (int j = 0; j < BN; ++j) {
                            if (j < N) {
                                half2 yh0[8], yh1[8];
                                uint4 * y0_u4 = reinterpret_cast<uint4 *>(yh0);
                                uint4 * y1_u4 = reinterpret_cast<uint4 *>(yh1);
                                y0_u4[0] = sY_q[j][s_b32_0 * 4 + half16 * 2 + 0];
                                y0_u4[1] = sY_q[j][s_b32_0 * 4 + half16 * 2 + 1];
                                y1_u4[0] = sY_q[j][s_b32_1 * 4 + half16 * 2 + 0];
                                y1_u4[1] = sY_q[j][s_b32_1 * 4 + half16 * 2 + 1];
                                const float4 yds0 = sY_ds[j][s_b32_0];
                                const float4 yds1 = sY_ds[j][s_b32_1];
                                const float sy0 = half16 ? yds0.w : yds0.z;
                                const float sy1 = half16 ? yds1.w : yds1.z;
                                if (v0) acc[0][j] += (d0_a * no_hfma2_dot16(w0_a, yh0) * yds0.x - dm0_a * sy0)
                                                   + (d1_a * no_hfma2_dot16(w1_a, yh1) * yds1.x - dm1_a * sy1);
                                if (v1) acc[1][j] += (d0_b * no_hfma2_dot16(w0_b, yh0) * yds0.x - dm0_b * sy0)
                                                   + (d1_b * no_hfma2_dot16(w1_b, yh1) * yds1.x - dm1_b * sy1);
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }
    } else if constexpr (TYPE == GGML_TYPE_Q6_K) {
        const int n_sb       = K >> 8;
        const int sb_in_warp = lane_id >> 3;
        const int l8         = lane_id & 7;
        const int ip         = l8 >> 2;
        const int b_pair     = (l8 >> 1) & 1;
        const int half16     = l8 & 1;

        for (int step = s0; step < s1; ++step) {
            pack_step_y(step);
            const int g_sb = (step << 2) + sb_in_warp;
            if (g_sb < n_sb) {
                const int s_b32_0 = (sb_in_warp << 3) + (ip << 2) + b_pair;
                const int s_b32_1 = s_b32_0 + 2;

                auto load_row_w = [&](const uint8_t * mat_ptr, int row,
                                      half2 w0[8], half2 w1[8], float & sc0, float & sc1) {
                    uint32_t ql[4], qh[4];
                    float d;
                    const int8_t * scales;
                    if constexpr (X_PADDED) {
                        const int g_blk = row * n_sb + g_sb;
                        const super_q6_K_x4 * sup = reinterpret_cast<const super_q6_K_x4 *>(mat_ptr) + (g_blk >> 2);
                        const int sub = g_blk & 3;
                        d = __half2float(__ldg(&sup->d[sub]));
                        scales = sup->scales[sub];
                        const uint32_t * qlp = reinterpret_cast<const uint32_t *>(sup->ql[sub] + l8 * 16);
                        const uint32_t * qhp = reinterpret_cast<const uint32_t *>(sup->qh[sub] + 32 * ip + half16 * 16);
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            ql[k] = __ldg(&qlp[k]);
                            qh[k] = __ldg(&qhp[k]);
                        }
                    } else {
                        const block_q6_K * blk = reinterpret_cast<const block_q6_K *>(mat_ptr + int64_t(row) * nb01) + g_sb;
                        d = __half2float(__ldg(&blk->d));
                        scales = blk->scales;
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            ql[k] = q_hfma2_load_u32_b2(blk->ql + l8 * 16 + k * 4);
                            qh[k] = q_hfma2_load_u32_b2(blk->qh + 32 * ip + half16 * 16 + k * 4);
                        }
                    }
                    const int qh_s0 = 2 * b_pair;
                    const int qh_s1 = 2 * b_pair + 4;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const uint32_t q6_0 = (ql[k] & 0x0F0F0F0Fu) | (((qh[k] >> qh_s0) << 4) & 0x30303030u);
                        const uint32_t q6_1 = ((ql[k] >> 4) & 0x0F0F0F0Fu) | (((qh[k] >> qh_s1) << 4) & 0x30303030u);
                        no_uint6x4_to_half2x2_sub_raw(q6_0, w0[k * 2 + 0], w0[k * 2 + 1]);
                        no_uint6x4_to_half2x2_sub_raw(q6_1, w1[k * 2 + 0], w1[k * 2 + 1]);
                    }
                    sc0 = d * (float) scales[2 * (4 * ip + b_pair + 0) + half16];
                    sc1 = d * (float) scales[2 * (4 * ip + b_pair + 2) + half16];
                };

                if constexpr (BN <= 4) {
                    half2 yh0[BN][8], yh1[BN][8];
                    float yx0[BN], yx1[BN], sy0[BN], sy1[BN];
                    #pragma unroll
                    for (int j = 0; j < BN; ++j) {
                        if (j < N) {
                            uint4 * y0_u4 = reinterpret_cast<uint4 *>(yh0[j]);
                            uint4 * y1_u4 = reinterpret_cast<uint4 *>(yh1[j]);
                            y0_u4[0] = sY_q[j][s_b32_0 * 4 + half16 * 2 + 0];
                            y0_u4[1] = sY_q[j][s_b32_0 * 4 + half16 * 2 + 1];
                            y1_u4[0] = sY_q[j][s_b32_1 * 4 + half16 * 2 + 0];
                            y1_u4[1] = sY_q[j][s_b32_1 * 4 + half16 * 2 + 1];
                            const float4 yds0 = sY_ds[j][s_b32_0];
                            const float4 yds1 = sY_ds[j][s_b32_1];
                            yx0[j] = yds0.x * 4.0f;
                            yx1[j] = yds1.x * 4.0f;
                            sy0[j] = 32.0f * (half16 ? yds0.w : yds0.z);
                            sy1[j] = 32.0f * (half16 ? yds1.w : yds1.z);
                        }
                    }
                    #pragma unroll
                    for (int r = 0; r < ROWS_PER_WARP; ++r) {
                        const int row = row0 + r;
                        if (row < M) {
                            half2 w0[8], w1[8];
                            float sc0, sc1;
                            load_row_w(W_ptr, row, w0, w1, sc0, sc1);
                            #pragma unroll
                            for (int j = 0; j < BN; ++j) {
                                if (j < N) {
                                    acc[r][j] += sc0 * (no_hfma2_dot16(w0, yh0[j]) * yx0[j] - sy0[j])
                                               + sc1 * (no_hfma2_dot16(w1, yh1[j]) * yx1[j] - sy1[j]);
                                }
                            }
                            if constexpr (HAS_GATE) {
                                load_row_w(G_ptr, row, w0, w1, sc0, sc1);
                                #pragma unroll
                                for (int j = 0; j < BN; ++j) {
                                    if (j < N) {
                                        acc_g[r][j] += sc0 * (no_hfma2_dot16(w0, yh0[j]) * yx0[j] - sy0[j])
                                                     + sc1 * (no_hfma2_dot16(w1, yh1[j]) * yx1[j] - sy1[j]);
                                    }
                                }
                            }
                        }
                    }
                } else {
                    if constexpr (HAS_GATE) {
                        const int row = row0;
                        if (row < M) {
                            half2 w0[8], w1[8], wg0[8], wg1[8];
                            float sc0, sc1, sg0, sg1;
                            load_row_w(W_ptr, row, w0, w1, sc0, sc1);
                            load_row_w(G_ptr, row, wg0, wg1, sg0, sg1);
                            #pragma unroll
                            for (int j = 0; j < BN; ++j) {
                                if (j < N) {
                                    half2 yh0[8], yh1[8];
                                    uint4 * y0_u4 = reinterpret_cast<uint4 *>(yh0);
                                    uint4 * y1_u4 = reinterpret_cast<uint4 *>(yh1);
                                    y0_u4[0] = sY_q[j][s_b32_0 * 4 + half16 * 2 + 0];
                                    y0_u4[1] = sY_q[j][s_b32_0 * 4 + half16 * 2 + 1];
                                    y1_u4[0] = sY_q[j][s_b32_1 * 4 + half16 * 2 + 0];
                                    y1_u4[1] = sY_q[j][s_b32_1 * 4 + half16 * 2 + 1];
                                    const float4 yds0 = sY_ds[j][s_b32_0];
                                    const float4 yds1 = sY_ds[j][s_b32_1];
                                    const float sy0 = 32.0f * (half16 ? yds0.w : yds0.z);
                                    const float sy1 = 32.0f * (half16 ? yds1.w : yds1.z);
                                    acc[0][j]   += sc0 * (no_hfma2_dot16(w0,  yh0) * (yds0.x * 4.0f) - sy0)
                                                 + sc1 * (no_hfma2_dot16(w1,  yh1) * (yds1.x * 4.0f) - sy1);
                                    acc_g[0][j] += sg0 * (no_hfma2_dot16(wg0, yh0) * (yds0.x * 4.0f) - sy0)
                                                 + sg1 * (no_hfma2_dot16(wg1, yh1) * (yds1.x * 4.0f) - sy1);
                                }
                            }
                        }
                    } else {
                        half2 w0_a[8], w1_a[8], w0_b[8], w1_b[8];
                        float sc0_a = 0.0f, sc1_a = 0.0f, sc0_b = 0.0f, sc1_b = 0.0f;
                        const bool v0 = (row0 + 0 < M);
                        const bool v1 = (row0 + 1 < M);
                        if (v0) load_row_w(W_ptr, row0 + 0, w0_a, w1_a, sc0_a, sc1_a);
                        if (v1) load_row_w(W_ptr, row0 + 1, w0_b, w1_b, sc0_b, sc1_b);
                        #pragma unroll
                        for (int j = 0; j < BN; ++j) {
                            if (j < N) {
                                half2 yh0[8], yh1[8];
                                uint4 * y0_u4 = reinterpret_cast<uint4 *>(yh0);
                                uint4 * y1_u4 = reinterpret_cast<uint4 *>(yh1);
                                y0_u4[0] = sY_q[j][s_b32_0 * 4 + half16 * 2 + 0];
                                y0_u4[1] = sY_q[j][s_b32_0 * 4 + half16 * 2 + 1];
                                y1_u4[0] = sY_q[j][s_b32_1 * 4 + half16 * 2 + 0];
                                y1_u4[1] = sY_q[j][s_b32_1 * 4 + half16 * 2 + 1];
                                const float4 yds0 = sY_ds[j][s_b32_0];
                                const float4 yds1 = sY_ds[j][s_b32_1];
                                const float sy0 = 32.0f * (half16 ? yds0.w : yds0.z);
                                const float sy1 = 32.0f * (half16 ? yds1.w : yds1.z);
                                if (v0) acc[0][j] += sc0_a * (no_hfma2_dot16(w0_a, yh0) * (yds0.x * 4.0f) - sy0)
                                                   + sc1_a * (no_hfma2_dot16(w1_a, yh1) * (yds1.x * 4.0f) - sy1);
                                if (v1) acc[1][j] += sc0_b * (no_hfma2_dot16(w0_b, yh0) * (yds0.x * 4.0f) - sy0)
                                                   + sc1_b * (no_hfma2_dot16(w1_b, yh1) * (yds1.x * 4.0f) - sy1);
                            }
                        }
                    }
                }
            }
            __syncthreads();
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
                if constexpr (HAS_GATE) {
                    val = q_hfma2_apply_glu(val, gv, glu_op, glu_limit);
                }
                if constexpr (SPLIT_K) {
                    if (s0 < s1) atomicAdd(&D_ptr[int64_t(j) * ldc + row0 + r], val);
                } else {
                    D_ptr[int64_t(j) * ldc + row0 + r] = val;
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(W_ptr, G_ptr, Y_ptr, D_ptr, M, N, K, nb01, nb11_f, ldc, glu_op, glu_limit, split_k);
#endif
}

// ---------------------------------------------------------------------------
// Path 3 (N > 8): SMEM-Tiled HFMA2 GEMM (BM=64, BN=16/32, BK=32)
// Weights are pre-dequantized to FP16 on GMEM->SMEM load via exact 1024-bias
// unpacking so the inner K-loop runs pure HFMA2 across multiple blocks.
// ---------------------------------------------------------------------------
#if NV130
static __device__ __forceinline__ half2 q_hfma2_u16_bias1024_to_h2(uint32_t bits, half2 neg_bias) {
    const uint32_t r = bits | 0x64006400u;
    return __hadd2(*reinterpret_cast<const half2 *>(&r), neg_bias);
}

static __device__ __forceinline__ uint2 q_hfma2_iq4nl_lut_u32(uint32_t q4) {
    constexpr uint32_t t0 = 0x3F2D1801u; // kvalues_iq4nl[0..3]   + 128
    constexpr uint32_t t1 = 0x766A5D4Fu; // kvalues_iq4nl[4..7]   + 128
    constexpr uint32_t t2 = 0xA6998D81u; // kvalues_iq4nl[8..11]  + 128
    constexpr uint32_t t3 = 0xF1D9C5B5u; // kvalues_iq4nl[12..15] + 128
    const uint32_t sel  = 0x32103210u | ((q4 & 0x88888888u) >> 1);
    const uint32_t lo0  = __byte_perm(t0, t1, q4);
    const uint32_t hi0  = __byte_perm(t2, t3, q4);
    const uint32_t tmp0 = __byte_perm(lo0, hi0, sel);
    const uint32_t q4h  = q4 >> 16;
    const uint32_t lo1  = __byte_perm(t0, t1, q4h);
    const uint32_t hi1  = __byte_perm(t2, t3, q4h);
    const uint32_t tmp1 = __byte_perm(lo1, hi1, sel >> 16);
    return make_uint2(__byte_perm(tmp0, tmp1, 0x6420u), __byte_perm(tmp0, tmp1, 0x7531u));
}

template <ggml_type TYPE, bool X_PADDED, typename SWRow = half2 *>
static __device__ __forceinline__ void q_hfma2_load_tile_w(
        const uint8_t * __restrict__ mat_ptr, int row, int nb01, int n_sb, int b32, int w_h,
        SWRow sW_row,
        const uint32_t * __restrict__ s_lut = nullptr,
        const uint8_t  * __restrict__ s_ksgn = nullptr) {
    const uint8_t * __restrict__ row_ptr = mat_ptr + int64_t(row) * nb01;
    if constexpr (TYPE == GGML_TYPE_Q8_0) {
        uint32_t q4[4];
        half dh;
        if constexpr (X_PADDED) {
            const super_q8_0_x4 * sup = reinterpret_cast<const super_q8_0_x4 *>(row_ptr) + (b32 >> 2);
            const int sub = b32 & 3;
            const uint2 * qp2 = reinterpret_cast<const uint2 *>(sup->qs + sub * 32 + w_h * 16);
            const uint2 a = __ldg(&qp2[0]);
            const uint2 b = __ldg(&qp2[1]);
            q4[0] = a.x; q4[1] = a.y; q4[2] = b.x; q4[3] = b.y;
            dh = __ldg(&sup->d[sub]);
        } else {
            const block_q8_0 * blk = reinterpret_cast<const block_q8_0 *>(row_ptr) + b32;
            dh = __ldg(&blk->d);
            #pragma unroll
            for (int k = 0; k < 4; ++k) q4[k] = q_hfma2_load_u32_b2(blk->qs + w_h * 16 + k * 4);
        }
        const half2 h_dw    = __half2half2(dh);
        const half2 h_m1152 = make_half2(-1152.0f, -1152.0f);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t u = q4[k] ^ 0x80808080u;
            const half2 ev = q_hfma2_u16_bias1024_to_h2( u       & 0x00FF00FFu, h_m1152);
            const half2 od = q_hfma2_u16_bias1024_to_h2((u >> 8) & 0x00FF00FFu, h_m1152);
            sW_row[w_h * 8 + k * 2 + 0] = __hmul2(ev, h_dw);
            sW_row[w_h * 8 + k * 2 + 1] = __hmul2(od, h_dw);
        }
    } else if constexpr (TYPE == GGML_TYPE_Q4_0) {
        uint32_t q4[2];
        half dh;
        if constexpr (X_PADDED) {
            const super_q4_0_x4 * sup = reinterpret_cast<const super_q4_0_x4 *>(row_ptr) + (b32 >> 2);
            const int sub = b32 & 3;
            const uint2 a = __ldg(reinterpret_cast<const uint2 *>(sup->qs + sub * 16 + w_h * 8));
            q4[0] = a.x; q4[1] = a.y;
            dh = __ldg(&sup->d[sub]);
        } else {
            const block_q4_0 * blk = reinterpret_cast<const block_q4_0 *>(row_ptr) + b32;
            dh = __ldg(&blk->d);
            q4[0] = q_hfma2_load_u32_b2(blk->qs + w_h * 8 + 0);
            q4[1] = q_hfma2_load_u32_b2(blk->qs + w_h * 8 + 4);
        }
        const half2 h_dw    = __half2half2(dh);
        const half2 h_m1032 = make_half2(-1032.0f, -1032.0f);
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            const uint32_t u = q4[k];
            const half2 le = q_hfma2_u16_bias1024_to_h2( u        & 0x000F000Fu, h_m1032);
            const half2 lo = q_hfma2_u16_bias1024_to_h2((u >> 8)  & 0x000F000Fu, h_m1032);
            const half2 he = q_hfma2_u16_bias1024_to_h2((u >> 4)  & 0x000F000Fu, h_m1032);
            const half2 ho = q_hfma2_u16_bias1024_to_h2((u >> 12) & 0x000F000Fu, h_m1032);
            sW_row[0 + w_h * 4 + k * 2 + 0] = __hmul2(le, h_dw);
            sW_row[0 + w_h * 4 + k * 2 + 1] = __hmul2(lo, h_dw);
            sW_row[8 + w_h * 4 + k * 2 + 0] = __hmul2(he, h_dw);
            sW_row[8 + w_h * 4 + k * 2 + 1] = __hmul2(ho, h_dw);
        }
    } else if constexpr (TYPE == GGML_TYPE_Q4_K || TYPE == GGML_TYPE_Q5_K) {
        const int sb      = b32 >> 3;
        const int b_in_sb = b32 & 7;
        const int il      = b_in_sb >> 1;
        const int is_hi   = b_in_sb & 1;
        const int j       = b_in_sb;
        const half2 h_m1024 = make_half2(-1024.0f, -1024.0f);

        auto decode_one = [&](const uint8_t * scales, half2 dm, half2 & h_d, half2 & h_m) {
            float sc, mn;
            if (j < 4) {
                sc = (float) (__ldg(&scales[j]) & 63);
                mn = (float) (__ldg(&scales[j + 4]) & 63);
            } else {
                sc = (float) ((__ldg(&scales[j + 4]) & 0xF) | ((__ldg(&scales[j - 4]) >> 6) << 4));
                mn = (float) ((__ldg(&scales[j + 4]) >>  4) | ((__ldg(&scales[j - 0]) >> 6) << 4));
            }
            const float2 dmf = __half22float2(dm);
            h_d = __float2half2_rn(dmf.x * sc);
            h_m = __float2half2_rn(-dmf.y * mn);
        };

        if constexpr (TYPE == GGML_TYPE_Q4_K) {
            const block_q4_K * blk = reinterpret_cast<const block_q4_K *>(row_ptr) + sb;
            half2 h_d, h_m;
            decode_one(blk->scales, __ldg(&blk->dm), h_d, h_m);
            const uint32_t * qp = reinterpret_cast<const uint32_t *>(blk->qs + 32 * il + w_h * 16);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t q  = __ldg(&qp[k]);
                const uint32_t qs = is_hi ? (q >> 4) : q;
                const half2 a = q_hfma2_u16_bias1024_to_h2( qs       & 0x000F000Fu, h_m1024);
                const half2 b = q_hfma2_u16_bias1024_to_h2((qs >> 8) & 0x000F000Fu, h_m1024);
                sW_row[w_h * 8 + k * 2 + 0] = __hfma2(a, h_d, h_m);
                sW_row[w_h * 8 + k * 2 + 1] = __hfma2(b, h_d, h_m);
            }
        } else {
            const block_q5_K * blk = reinterpret_cast<const block_q5_K *>(row_ptr) + sb;
            half2 h_d, h_m;
            decode_one(blk->scales, __ldg(&blk->dm), h_d, h_m);
            const uint32_t * qlp = reinterpret_cast<const uint32_t *>(blk->qs + 32 * il + w_h * 16);
            const uint32_t * qhp = reinterpret_cast<const uint32_t *>(blk->qh + w_h * 16);
            const int h_shift = il * 2;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t ql = __ldg(&qlp[k]);
                const uint32_t h  = __ldg(&qhp[k]) >> h_shift;
                uint32_t ba, bb;
                if (is_hi) {
                    ba = ((ql >> 4)  & 0x000F000Fu) | ((h << 3) & 0x00100010u);
                    bb = ((ql >> 12) & 0x000F000Fu) | ((h >> 5) & 0x00100010u);
                } else {
                    ba = ( ql        & 0x000F000Fu) | ((h << 4) & 0x00100010u);
                    bb = ((ql >> 8)  & 0x000F000Fu) | ((h >> 4) & 0x00100010u);
                }
                const half2 a = q_hfma2_u16_bias1024_to_h2(ba, h_m1024);
                const half2 b = q_hfma2_u16_bias1024_to_h2(bb, h_m1024);
                sW_row[w_h * 8 + k * 2 + 0] = __hfma2(a, h_d, h_m);
                sW_row[w_h * 8 + k * 2 + 1] = __hfma2(b, h_d, h_m);
            }
        }
    } else if constexpr (TYPE == GGML_TYPE_Q6_K) {
        const int sb       = b32 >> 3;
        const int b_in_sb  = b32 & 7;
        const int ip       = b_in_sb >> 2;
        const int b_pair   = b_in_sb & 1;
        const int is_hi    = (b_in_sb >> 1) & 1;
        const int nib_sh   = is_hi * 4;
        const int qh_sh    = 2 * b_pair + is_hi * 4;

        uint32_t ql[4], qh[4];
        float d;
        const int8_t * scales;
        if constexpr (X_PADDED) {
            const int g_blk = row * n_sb + sb;
            const super_q6_K_x4 * sup = reinterpret_cast<const super_q6_K_x4 *>(mat_ptr) + (g_blk >> 2);
            const int sub = g_blk & 3;
            d = __half2float(__ldg(&sup->d[sub]));
            scales = sup->scales[sub];
            const uint32_t * qlp = reinterpret_cast<const uint32_t *>(sup->ql[sub] + 64 * ip + 32 * b_pair + w_h * 16);
            const uint32_t * qhp = reinterpret_cast<const uint32_t *>(sup->qh[sub] + 32 * ip + w_h * 16);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                ql[k] = __ldg(&qlp[k]);
                qh[k] = __ldg(&qhp[k]);
            }
        } else {
            const block_q6_K * blk = reinterpret_cast<const block_q6_K *>(row_ptr) + sb;
            d = __half2float(__ldg(&blk->d));
            scales = blk->scales;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                ql[k] = q_hfma2_load_u32_b2(blk->ql + 64 * ip + 32 * b_pair + w_h * 16 + k * 4);
                qh[k] = q_hfma2_load_u32_b2(blk->qh + 32 * ip + w_h * 16 + k * 4);
            }
        }
        const half2 h_sc    = __float2half2_rn(d * (float) __ldg(&scales[2 * b_in_sb + w_h]));
        const half2 h_m1056 = make_half2(-1056.0f, -1056.0f);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t q6 = ((ql[k] >> nib_sh) & 0x0F0F0F0Fu) | (((qh[k] >> qh_sh) << 4) & 0x30303030u);
            const half2 ev = q_hfma2_u16_bias1024_to_h2( q6       & 0x003F003Fu, h_m1056);
            const half2 od = q_hfma2_u16_bias1024_to_h2((q6 >> 8) & 0x003F003Fu, h_m1056);
            sW_row[w_h * 8 + k * 2 + 0] = __hmul2(ev, h_sc);
            sW_row[w_h * 8 + k * 2 + 1] = __hmul2(od, h_sc);
        }
    } else if constexpr (TYPE == GGML_TYPE_IQ4_NL || TYPE == GGML_TYPE_IQ4_XS) {
        uint32_t q4[2];
        half2 h_dw;
        if constexpr (TYPE == GGML_TYPE_IQ4_NL) {
            const block_iq4_nl * blk = reinterpret_cast<const block_iq4_nl *>(row_ptr) + b32;
            h_dw  = __half2half2(__ldg(&blk->d));
            q4[0] = q_hfma2_load_u32_b2(blk->qs + w_h * 8 + 0);
            q4[1] = q_hfma2_load_u32_b2(blk->qs + w_h * 8 + 4);
        } else {
            const int sb = b32 >> 3;
            const int ib = b32 & 7;
            const block_iq4_xs * blk = reinterpret_cast<const block_iq4_xs *>(row_ptr) + sb;
            const int sc = (((__ldg(&blk->scales_l[ib >> 1]) >> (4 * (ib & 1))) & 0xF) |
                            (((__ldg(&blk->scales_h) >> (2 * ib)) & 3) << 4)) - 32;
            h_dw = __float2half2_rn(__half2float(__ldg(&blk->d)) * (float) sc);
            const uint32_t * qp = reinterpret_cast<const uint32_t *>(blk->qs + 16 * ib + w_h * 8);
            q4[0] = __ldg(&qp[0]);
            q4[1] = __ldg(&qp[1]);
        }
        const half2 h_m1152 = make_half2(-1152.0f, -1152.0f);
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            const uint2 v  = q_hfma2_iq4nl_lut_u32(q4[k]);
            const half2 le = q_hfma2_u16_bias1024_to_h2( v.x       & 0x00FF00FFu, h_m1152);
            const half2 lo = q_hfma2_u16_bias1024_to_h2((v.x >> 8) & 0x00FF00FFu, h_m1152);
            const half2 he = q_hfma2_u16_bias1024_to_h2( v.y       & 0x00FF00FFu, h_m1152);
            const half2 ho = q_hfma2_u16_bias1024_to_h2((v.y >> 8) & 0x00FF00FFu, h_m1152);
            sW_row[0 + w_h * 4 + k * 2 + 0] = __hmul2(le, h_dw);
            sW_row[0 + w_h * 4 + k * 2 + 1] = __hmul2(lo, h_dw);
            sW_row[8 + w_h * 4 + k * 2 + 0] = __hmul2(he, h_dw);
            sW_row[8 + w_h * 4 + k * 2 + 1] = __hmul2(ho, h_dw);
        }
    } else if constexpr (TYPE == GGML_TYPE_Q2_0) {
        const int ib       = b32 >> 1;
        const int iqs_half = b32 & 1;
        const block_q2_0 * blk = reinterpret_cast<const block_q2_0 *>(row_ptr) + ib;
        const half2 h_dw    = __half2half2(__ldg(&blk->d));
        const half2 h_m1025 = make_half2(-1025.0f, -1025.0f);
        const uint32_t q    = q_hfma2_load_u32_b2(blk->qs + iqs_half * 8 + w_h * 4);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t b = (q >> (k * 8)) & 0xFFu;
            const uint32_t ev_bits = (b & 3u) | (((b >> 4) & 3u) << 16);
            const uint32_t od_bits = ((b >> 2) & 3u) | (((b >> 6) & 3u) << 16);
            const half2 ev = q_hfma2_u16_bias1024_to_h2(ev_bits, h_m1025);
            const half2 od = q_hfma2_u16_bias1024_to_h2(od_bits, h_m1025);
            sW_row[w_h * 8 + k * 2 + 0] = __hmul2(ev, h_dw);
            sW_row[w_h * 8 + k * 2 + 1] = __hmul2(od, h_dw);
        }
    } else if constexpr (TYPE == GGML_TYPE_IQ2_S) {
        const int sb = b32 >> 3;
        const int ib = b32 & 7;
        const block_iq2_s * blk = reinterpret_cast<const block_iq2_s *>(row_ptr) + sb;
        const float d = __half2float(__ldg(&blk->d)) * (0.5f + (float) ((__ldg(&blk->scales[ib]) >> (4 * w_h)) & 0xF)) * 0.25f;
        const half2 h_dw    = __float2half2_rn(d);
        const half2 h_m1152 = make_half2(-1152.0f, -1152.0f);
        const int qh = __ldg(&blk->qh[ib]);
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int il = w_h * 2 + t;
            const uint8_t qbyte = __ldg(&blk->qs[4 * ib + il]);
            const uint8_t sbyte = __ldg(&blk->qs[QK_K / 8 + 4 * ib + il]);
            const uint64_t g64  = iq2s_grid[qbyte | ((qh << (8 - 2 * il)) & 0x300)];
            const int signs0 = __vcmpne4(((sbyte & 0x03) << 7) | ((sbyte & 0x0C) << 21), 0);
            const int signs1 = __vcmpne4(((sbyte & 0x30) << 3) | ((sbyte & 0xC0) << 17), 0);
            const uint32_t u0 = static_cast<uint32_t>(__vsub4(static_cast<int>(static_cast<uint32_t>(g64)) ^ signs0, signs0)) ^ 0x80808080u;
            const uint32_t u1 = static_cast<uint32_t>(__vsub4(static_cast<int>(static_cast<uint32_t>(g64 >> 32)) ^ signs1, signs1)) ^ 0x80808080u;
            sW_row[w_h * 8 + (t * 2 + 0) * 2 + 0] = __hmul2(q_hfma2_u16_bias1024_to_h2( u0       & 0x00FF00FFu, h_m1152), h_dw);
            sW_row[w_h * 8 + (t * 2 + 0) * 2 + 1] = __hmul2(q_hfma2_u16_bias1024_to_h2((u0 >> 8) & 0x00FF00FFu, h_m1152), h_dw);
            sW_row[w_h * 8 + (t * 2 + 1) * 2 + 0] = __hmul2(q_hfma2_u16_bias1024_to_h2( u1       & 0x00FF00FFu, h_m1152), h_dw);
            sW_row[w_h * 8 + (t * 2 + 1) * 2 + 1] = __hmul2(q_hfma2_u16_bias1024_to_h2((u1 >> 8) & 0x00FF00FFu, h_m1152), h_dw);
        }
    } else if constexpr (TYPE == GGML_TYPE_IQ3_XXS) {
        const int sb = b32 >> 3;
        const int ib = b32 & 7;
        const block_iq3_xxs * blk = reinterpret_cast<const block_iq3_xxs *>(row_ptr) + sb;
        const uint32_t aux32 = q_hfma2_load_u32_b2(blk->qs + QK_K / 4 + 4 * ib);
        const float d = __half2float(__ldg(&blk->d)) * (0.5f + (float) (aux32 >> 28)) * 0.5f;
        const half2 h_dw    = __float2half2_rn(d);
        const half2 h_m1152 = make_half2(-1152.0f, -1152.0f);
        const uint32_t * lut = s_lut  ? s_lut  : iq3xxs_grid;
        const uint8_t  * ks  = s_ksgn ? s_ksgn : ksigns_iq2xs;
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int il = w_h * 2 + t;
            const uint32_t g0 = lut[__ldg(&blk->qs[8 * ib + 2 * il + 0])];
            const uint32_t g1 = lut[__ldg(&blk->qs[8 * ib + 2 * il + 1])];
            const uint8_t sbyte = ks[(aux32 >> (7 * il)) & 127];
            const int signs0 = __vcmpne4(((sbyte & 0x03) << 7) | ((sbyte & 0x0C) << 21), 0);
            const int signs1 = __vcmpne4(((sbyte & 0x30) << 3) | ((sbyte & 0xC0) << 17), 0);
            const uint32_t u0 = static_cast<uint32_t>(__vsub4(static_cast<int>(g0) ^ signs0, signs0)) ^ 0x80808080u;
            const uint32_t u1 = static_cast<uint32_t>(__vsub4(static_cast<int>(g1) ^ signs1, signs1)) ^ 0x80808080u;
            sW_row[w_h * 8 + (t * 2 + 0) * 2 + 0] = __hmul2(q_hfma2_u16_bias1024_to_h2( u0       & 0x00FF00FFu, h_m1152), h_dw);
            sW_row[w_h * 8 + (t * 2 + 0) * 2 + 1] = __hmul2(q_hfma2_u16_bias1024_to_h2((u0 >> 8) & 0x00FF00FFu, h_m1152), h_dw);
            sW_row[w_h * 8 + (t * 2 + 1) * 2 + 0] = __hmul2(q_hfma2_u16_bias1024_to_h2( u1       & 0x00FF00FFu, h_m1152), h_dw);
            sW_row[w_h * 8 + (t * 2 + 1) * 2 + 1] = __hmul2(q_hfma2_u16_bias1024_to_h2((u1 >> 8) & 0x00FF00FFu, h_m1152), h_dw);
        }
    } else if constexpr (TYPE == GGML_TYPE_IQ3_S) {
        const int sb = b32 >> 3;
        const int ib = b32 & 7;
        const block_iq3_s * blk = reinterpret_cast<const block_iq3_s *>(row_ptr) + sb;
        const int ls = 1 + 2 * ((__ldg(&blk->scales[ib >> 1]) >> (4 * (ib & 1))) & 0xF);
        const float d = __half2float(__ldg(&blk->d)) * (float) ls;
        const half2 h_dw    = __float2half2_rn(d);
        const half2 h_m1152 = make_half2(-1152.0f, -1152.0f);
        const int qh = __ldg(&blk->qh[ib]);
        const uint32_t * lut = s_lut ? s_lut : iq3s_grid;
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int il = w_h * 2 + t;
            const uint32_t g0 = lut[__ldg(&blk->qs[8 * ib + 2 * il + 0]) | ((qh << (8 - 2 * il)) & 256)];
            const uint32_t g1 = lut[__ldg(&blk->qs[8 * ib + 2 * il + 1]) | ((qh << (7 - 2 * il)) & 256)];
            const uint8_t sbyte = __ldg(&blk->signs[4 * ib + il]);
            const int signs0 = __vcmpne4(((sbyte & 0x03) << 7) | ((sbyte & 0x0C) << 21), 0);
            const int signs1 = __vcmpne4(((sbyte & 0x30) << 3) | ((sbyte & 0xC0) << 17), 0);
            const uint32_t u0 = static_cast<uint32_t>(__vsub4(static_cast<int>(g0) ^ signs0, signs0)) ^ 0x80808080u;
            const uint32_t u1 = static_cast<uint32_t>(__vsub4(static_cast<int>(g1) ^ signs1, signs1)) ^ 0x80808080u;
            sW_row[w_h * 8 + (t * 2 + 0) * 2 + 0] = __hmul2(q_hfma2_u16_bias1024_to_h2( u0       & 0x00FF00FFu, h_m1152), h_dw);
            sW_row[w_h * 8 + (t * 2 + 0) * 2 + 1] = __hmul2(q_hfma2_u16_bias1024_to_h2((u0 >> 8) & 0x00FF00FFu, h_m1152), h_dw);
            sW_row[w_h * 8 + (t * 2 + 1) * 2 + 0] = __hmul2(q_hfma2_u16_bias1024_to_h2( u1       & 0x00FF00FFu, h_m1152), h_dw);
            sW_row[w_h * 8 + (t * 2 + 1) * 2 + 1] = __hmul2(q_hfma2_u16_bias1024_to_h2((u1 >> 8) & 0x00FF00FFu, h_m1152), h_dw);
        }
    } else if constexpr (TYPE == GGML_TYPE_IQ1_S) {
        const int sb = b32 >> 3;
        const int ib = b32 & 7;
        const block_iq1_s * blk = reinterpret_cast<const block_iq1_s *>(row_ptr) + sb;
        const uint16_t qh = __ldg(&blk->qh[ib]);
        const float d     = __half2float(__ldg(&blk->d)) * (float) (2 * ((qh >> 12) & 7) + 1);
        const float delta = (qh & 0x8000) ? (-1.0f - IQ1S_DELTA) : (-1.0f + IQ1S_DELTA);
        const half2 h_m1024 = make_half2(-1024.0f, -1024.0f);
        const half2 h_dw    = __float2half2_rn(d);
        const half2 h_off   = __float2half2_rn(d * delta);
        const uint32_t * lut = s_lut ? s_lut : iq1s_grid_gpu;
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int il = w_h * 2 + t;
            const uint32_t q_lo = __ldg(&blk->qs[4 * ib + il]);
            const uint32_t g    = lut[q_lo | (((qh >> (3 * il)) & 7) << 8)];
            const uint32_t u0   =  g       & 0x0F0F0F0Fu;
            const uint32_t u1   = (g >> 4) & 0x0F0F0F0Fu;
            sW_row[w_h * 8 + (t * 2 + 0) * 2 + 0] = __hfma2(q_hfma2_u16_bias1024_to_h2( u0       & 0x00FF00FFu, h_m1024), h_dw, h_off);
            sW_row[w_h * 8 + (t * 2 + 0) * 2 + 1] = __hfma2(q_hfma2_u16_bias1024_to_h2((u0 >> 8) & 0x00FF00FFu, h_m1024), h_dw, h_off);
            sW_row[w_h * 8 + (t * 2 + 1) * 2 + 0] = __hfma2(q_hfma2_u16_bias1024_to_h2( u1       & 0x00FF00FFu, h_m1024), h_dw, h_off);
            sW_row[w_h * 8 + (t * 2 + 1) * 2 + 1] = __hfma2(q_hfma2_u16_bias1024_to_h2((u1 >> 8) & 0x00FF00FFu, h_m1024), h_dw, h_off);
        }
    } else if constexpr (TYPE == GGML_TYPE_IQ1_M) {
        const int sb = b32 >> 3;
        const int ib = b32 & 7;
        const block_iq1_m * blk = reinterpret_cast<const block_iq1_m *>(row_ptr) + sb;
        const uint16_t * sc = reinterpret_cast<const uint16_t *>(blk->scales);
        const uint16_t sc0 = __ldg(&sc[0]);
        const uint16_t sc1 = __ldg(&sc[1]);
        const uint16_t sc2 = __ldg(&sc[2]);
        const uint16_t sc3 = __ldg(&sc[3]);
        iq1m_scale_t scale;
        scale.u16 = (sc0 >> 12) | ((sc1 >> 8) & 0x00f0) | ((sc2 >> 4) & 0x0f00) | (sc3 & 0xf000);
        const int ib16 = 2 * ib + w_h;
        const uint16_t sc_w = __ldg(&sc[ib16 >> 2]);
        const float d = __half2float(scale.f16) * (float) (2 * ((sc_w >> (3 * (ib16 & 3))) & 0x7) + 1);
        const half2 h_m1024 = make_half2(-1024.0f, -1024.0f);
        const half2 h_dw    = __float2half2_rn(d);
        const uint32_t qhb  = __ldg(&blk->qh[ib16]);
        const uint32_t * lut = s_lut ? s_lut : iq1s_grid_gpu;
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int il  = w_h * 2 + t;
            const int sh  = 4 * t;
            const float delta = (qhb & (0x08u << sh)) ? (-1.0f - IQ1M_DELTA) : (-1.0f + IQ1M_DELTA);
            const half2 h_off = __float2half2_rn(d * delta);
            const uint32_t q_lo = __ldg(&blk->qs[4 * ib + il]);
            const uint32_t g    = lut[q_lo | (((qhb >> sh) & 7u) << 8)];
            const uint32_t u0   =  g       & 0x0F0F0F0Fu;
            const uint32_t u1   = (g >> 4) & 0x0F0F0F0Fu;
            sW_row[w_h * 8 + (t * 2 + 0) * 2 + 0] = __hfma2(q_hfma2_u16_bias1024_to_h2( u0       & 0x00FF00FFu, h_m1024), h_dw, h_off);
            sW_row[w_h * 8 + (t * 2 + 0) * 2 + 1] = __hfma2(q_hfma2_u16_bias1024_to_h2((u0 >> 8) & 0x00FF00FFu, h_m1024), h_dw, h_off);
            sW_row[w_h * 8 + (t * 2 + 1) * 2 + 0] = __hfma2(q_hfma2_u16_bias1024_to_h2( u1       & 0x00FF00FFu, h_m1024), h_dw, h_off);
            sW_row[w_h * 8 + (t * 2 + 1) * 2 + 1] = __hfma2(q_hfma2_u16_bias1024_to_h2((u1 >> 8) & 0x00FF00FFu, h_m1024), h_dw, h_off);
        }
    } else if constexpr (TYPE == GGML_TYPE_IQ2_XXS) {
        const int sb = b32 >> 3;
        const int ib = b32 & 7;
        const block_iq2_xxs * blk = reinterpret_cast<const block_iq2_xxs *>(row_ptr) + sb;
        const uint16_t * q2 = blk->qs + 4 * ib;
        const uint32_t aux32 = q_hfma2_load_u32_b2(q2 + 2);
        const uint16_t qs_w  = __ldg(&q2[w_h]);
        const float d = __half2float(__ldg(&blk->d)) * (0.5f + (float) (aux32 >> 28)) * 0.25f;
        const half2 h_dw    = __float2half2_rn(d);
        const half2 h_m1152 = make_half2(-1152.0f, -1152.0f);
        const uint64_t * lut = s_lut  ? reinterpret_cast<const uint64_t *>(s_lut) : iq2xxs_grid;
        const uint8_t  * ks  = s_ksgn ? s_ksgn : ksigns_iq2xs;
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int il = w_h * 2 + t;
            const uint64_t g64  = lut[(qs_w >> (8 * t)) & 0xFFu];
            const uint8_t sbyte = ks[(aux32 >> (7 * il)) & 127u];
            const int signs0 = __vcmpne4(((sbyte & 0x03) << 7) | ((sbyte & 0x0C) << 21), 0);
            const int signs1 = __vcmpne4(((sbyte & 0x30) << 3) | ((sbyte & 0xC0) << 17), 0);
            const uint32_t u0 = static_cast<uint32_t>(__vsub4(static_cast<int>(static_cast<uint32_t>(g64)) ^ signs0, signs0)) ^ 0x80808080u;
            const uint32_t u1 = static_cast<uint32_t>(__vsub4(static_cast<int>(static_cast<uint32_t>(g64 >> 32)) ^ signs1, signs1)) ^ 0x80808080u;
            sW_row[w_h * 8 + (t * 2 + 0) * 2 + 0] = __hmul2(q_hfma2_u16_bias1024_to_h2( u0       & 0x00FF00FFu, h_m1152), h_dw);
            sW_row[w_h * 8 + (t * 2 + 0) * 2 + 1] = __hmul2(q_hfma2_u16_bias1024_to_h2((u0 >> 8) & 0x00FF00FFu, h_m1152), h_dw);
            sW_row[w_h * 8 + (t * 2 + 1) * 2 + 0] = __hmul2(q_hfma2_u16_bias1024_to_h2( u1       & 0x00FF00FFu, h_m1152), h_dw);
            sW_row[w_h * 8 + (t * 2 + 1) * 2 + 1] = __hmul2(q_hfma2_u16_bias1024_to_h2((u1 >> 8) & 0x00FF00FFu, h_m1152), h_dw);
        }
    } else if constexpr (TYPE == GGML_TYPE_IQ2_XS) {
        const int sb = b32 >> 3;
        const int ib = b32 & 7;
        const block_iq2_xs * blk = reinterpret_cast<const block_iq2_xs *>(row_ptr) + sb;
        const uint32_t q32 = q_hfma2_load_u32_b2(blk->qs + 4 * ib + w_h * 2);
        const uint8_t  sc8 = __ldg(&blk->scales[ib]);
        const float d = __half2float(__ldg(&blk->d)) * (0.5f + (float) ((sc8 >> (4 * w_h)) & 0xF)) * 0.25f;
        const half2 h_dw    = __float2half2_rn(d);
        const half2 h_m1152 = make_half2(-1152.0f, -1152.0f);
        const uint64_t * lut = s_lut  ? reinterpret_cast<const uint64_t *>(s_lut) : iq2xs_grid;
        const uint8_t  * ks  = s_ksgn ? s_ksgn : ksigns_iq2xs;
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            const uint32_t qw   = (q32 >> (16 * t)) & 0xFFFFu;
            const uint64_t g64  = lut[qw & 511u];
            const uint8_t sbyte = ks[qw >> 9];
            const int signs0 = __vcmpne4(((sbyte & 0x03) << 7) | ((sbyte & 0x0C) << 21), 0);
            const int signs1 = __vcmpne4(((sbyte & 0x30) << 3) | ((sbyte & 0xC0) << 17), 0);
            const uint32_t u0 = static_cast<uint32_t>(__vsub4(static_cast<int>(static_cast<uint32_t>(g64)) ^ signs0, signs0)) ^ 0x80808080u;
            const uint32_t u1 = static_cast<uint32_t>(__vsub4(static_cast<int>(static_cast<uint32_t>(g64 >> 32)) ^ signs1, signs1)) ^ 0x80808080u;
            sW_row[w_h * 8 + (t * 2 + 0) * 2 + 0] = __hmul2(q_hfma2_u16_bias1024_to_h2( u0       & 0x00FF00FFu, h_m1152), h_dw);
            sW_row[w_h * 8 + (t * 2 + 0) * 2 + 1] = __hmul2(q_hfma2_u16_bias1024_to_h2((u0 >> 8) & 0x00FF00FFu, h_m1152), h_dw);
            sW_row[w_h * 8 + (t * 2 + 1) * 2 + 0] = __hmul2(q_hfma2_u16_bias1024_to_h2( u1       & 0x00FF00FFu, h_m1152), h_dw);
            sW_row[w_h * 8 + (t * 2 + 1) * 2 + 1] = __hmul2(q_hfma2_u16_bias1024_to_h2((u1 >> 8) & 0x00FF00FFu, h_m1152), h_dw);
        }
    }
}
#endif

template <ggml_type TYPE, int BN, bool X_PADDED, bool SPLIT_K, bool EPILOGUE_GLU>
__launch_bounds__(128, (BN == 64) ? 3 : 4)
static __global__ void q_hfma2_tiled_sm60(
        const uint8_t * __restrict__ W_ptr,
        const uint4   * __restrict__ y_q,
        float         * __restrict__ D_ptr,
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

    constexpr int TM = (BN == 16) ? 2 : 4;
    constexpr int TN = (BN == 64) ? 8 : 4;
    float f_acc[TM][TN] = {{0.0f}};
    half2 h_acc[TM][TN];
    #pragma unroll
    for (int mi = 0; mi < TM; ++mi)
        #pragma unroll
        for (int ni = 0; ni < TN; ++ni)
            h_acc[mi][ni] = make_half2(0.0f, 0.0f);

    const int w_row = tid >> 1; // 0..63
    const int w_h   = tid & 1;  // 0..1
    const int y_row = tid >> 2; // 0..31
    const int y_k4  = tid & 3;  // 0..3
    const int tm = (BN == 16) ? ((tid & 31) * 2) : ((tid & 15) * 4);
    const int tn = (BN == 16) ? ((tid >> 5) * 4) : ((tid >> 4) * TN);

    const int n_b32 = K >> 5;
    const int c0 = SPLIT_K ? ((n_b32 * sk) / split_k) : 0;
    const int c1 = SPLIT_K ? ((n_b32 * (sk + 1)) / split_k) : n_b32;

    // Flush FP16 partial sums to FP32 every 8 b32 blocks (256 K-elems) to prevent drift/overflow.
    constexpr int FLUSH_B32 = 8;
    for (int b32 = c0; b32 < c1; ++b32) {
        if (block_m + w_row < M) {
            q_hfma2_load_tile_w<TYPE, X_PADDED>(W_ptr, block_m + w_row, nb01, K >> 8, b32, w_h, sW[w_row]);
        } else {
            const half2 z = make_half2(0.0f, 0.0f);
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) sW[w_row][w_h * 8 + kk] = z;
        }

        #pragma unroll
        for (int yr_off = 0; yr_off < BN; yr_off += 32) {
            const int yr = yr_off + y_row;
            if (yr < BN) {
                uint4 * sy_u4 = reinterpret_cast<uint4 *>(&sY[yr][0]);
                if (block_n + yr < N) {
                    const int64_t y_idx = int64_t(block_n + yr) * n_b32 + b32;
                    sy_u4[y_k4] = __ldg(&y_q[y_idx * 4 + y_k4]);
                } else {
                    sy_u4[y_k4] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
        __syncthreads();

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

        if (((b32 - c0 + 1) & (FLUSH_B32 - 1)) == 0) {
            #pragma unroll
            for (int mi = 0; mi < TM; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < TN; ++ni) {
                    f_acc[mi][ni] += __low2float(h_acc[mi][ni]) + __high2float(h_acc[mi][ni]);
                    h_acc[mi][ni] = make_half2(0.0f, 0.0f);
                }
            }
        }
        __syncthreads();
    }

    if ((c1 - c0) & (FLUSH_B32 - 1)) {
        #pragma unroll
        for (int mi = 0; mi < TM; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < TN; ++ni) {
                f_acc[mi][ni] += __low2float(h_acc[mi][ni]) + __high2float(h_acc[mi][ni]);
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
                        val = q_hfma2_apply_glu(val, gate_tmp[int64_t(gn) * M + gm], glu_op, glu_limit);
                    }
                    if constexpr (SPLIT_K) {
                        if (c0 < c1) atomicAdd(&D_ptr[int64_t(gn) * ldc + gm], val);
                    } else {
                        D_ptr[int64_t(gn) * ldc + gm] = val;
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(W_ptr, y_q, D_ptr, gate_tmp, M, N, K, nb01, ldc, glu_op, glu_limit, split_k);
#endif
}

template <ggml_type TYPE, bool CAN_PAD>
static bool q_hfma2_dispatch_type(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const ggml_tensor * gate, ggml_glu_op glu_op, float glu_limit,
        const void * w_ptr, const void * g_ptr, bool x_padded) {
    GGML_TENSOR_BINARY_OP_LOCALS;
    cudaStream_t stream = ctx.stream();
    const bool has_gate = gate != nullptr;

    const int n_b32 = (int) (ne00 >> 5);

    if constexpr (TYPE != GGML_TYPE_IQ4_XS  && TYPE != GGML_TYPE_IQ4_NL &&
                  TYPE != GGML_TYPE_IQ2_XXS && TYPE != GGML_TYPE_IQ2_XS &&
                  TYPE != GGML_TYPE_IQ2_S   && TYPE != GGML_TYPE_IQ3_XXS &&
                  TYPE != GGML_TYPE_IQ3_S   && TYPE != GGML_TYPE_IQ1_S &&
                  TYPE != GGML_TYPE_IQ1_M   && TYPE != GGML_TYPE_Q2_0) {
    if (ne11 <= 8) {
        const int rows_per_cta = (has_gate && ne11 > 4) ? 4 : ((has_gate || ne11 > 4) ? 8 : 16);
        const int64_t m_tiles = (ne01 + rows_per_cta - 1) / rows_per_cta;
        const int k_steps = (TYPE == GGML_TYPE_Q8_0) ? ((n_b32 + 15) >> 4)
                          : (TYPE == GGML_TYPE_Q4_0) ? ((n_b32 + 31) >> 5)
                                                     : (((int) (ne00 >> 8) + 3) >> 2);
        int split_k = 1;
        if (!has_gate && m_tiles < 112 && k_steps >= 4) {
            split_k = std::min(std::max(1, k_steps / 2), (int) ((112 + m_tiles - 1) / m_tiles));
            if (split_k < 2) split_k = 1;
        }
        if (split_k > 1) CUDA_CHECK(cudaMemsetAsync(dst->data, 0, ggml_nbytes(dst), stream));
        const dim3 grid((unsigned int) m_tiles, 1, (unsigned int) split_k);
        auto launch = [&](auto bn_tag, auto pad_tag, auto gate_tag, auto sk_tag) {
            constexpr int  BN_S = decltype(bn_tag)::value;
            constexpr bool PAD  = CAN_PAD && decltype(pad_tag)::value;
            constexpr bool GT   = decltype(gate_tag)::value;
            constexpr bool SK   = decltype(sk_tag)::value;
            q_hfma2_vec_sm60<TYPE, BN_S, PAD, GT, SK><<<grid, 128, 0, stream>>>(
                (const uint8_t *) w_ptr, GT ? (const uint8_t *) g_ptr : nullptr,
                (const float *) src1->data, (float *) dst->data,
                (int) ne01, (int) ne11, (int) ne00, (int) nb01, (int) (nb11 / sizeof(float)), (int) (nb1 / sizeof(float)),
                glu_op, glu_limit, split_k);
        };
        auto dispatch = [&](auto pad_tag, auto gate_tag, auto sk_tag) {
            if (ne11 == 1)      launch(std::integral_constant<int, 1>{}, pad_tag, gate_tag, sk_tag);
            else if (ne11 <= 2) launch(std::integral_constant<int, 2>{}, pad_tag, gate_tag, sk_tag);
            else if (ne11 <= 4) launch(std::integral_constant<int, 4>{}, pad_tag, gate_tag, sk_tag);
            else                launch(std::integral_constant<int, 8>{}, pad_tag, gate_tag, sk_tag);
        };
        if (CAN_PAD && x_padded) {
            if (has_gate)         dispatch(std::true_type{}, std::true_type{},  std::false_type{});
            else if (split_k > 1) dispatch(std::true_type{}, std::false_type{}, std::true_type{});
            else                  dispatch(std::true_type{}, std::false_type{}, std::false_type{});
        } else {
            if (has_gate)         dispatch(std::false_type{}, std::true_type{},  std::false_type{});
            else if (split_k > 1) dispatch(std::false_type{}, std::false_type{}, std::true_type{});
            else                  dispatch(std::false_type{}, std::false_type{}, std::false_type{});
        }
        return true;
    }
    }

    const int64_t total_b32 = (int64_t) ne11 * n_b32;
    ggml_cuda_pool_alloc<uint4>  y_q_buf(ctx.pool(), (size_t) total_b32 * 4);
    q_hfma2_pack_y32_sm60<<<(unsigned int) ((total_b32 + 127) / 128), 128, 0, stream>>>(
        (const float *) src1->data, y_q_buf.ptr, n_b32, (int) ne11, 1, (int) (nb11 / sizeof(float)), 0);

    constexpr bool ALLOW_BN64 = (TYPE == GGML_TYPE_Q8_0 || TYPE == GGML_TYPE_Q4_0 ||
                                 TYPE == GGML_TYPE_Q4_K || TYPE == GGML_TYPE_Q5_K ||
                                 TYPE == GGML_TYPE_Q6_K);
    const int64_t bn       = (ne11 <= 16) ? 16 : ((ALLOW_BN64 && ne11 >= 49) ? 64 : 32);
    const int64_t m_tiles  = (ne01 + 63) / 64;
    const int64_t n_tiles  = (ne11 + bn - 1) / bn;
    const int64_t xy_tiles = m_tiles * n_tiles;
    const int splitk_target = (ne11 <= 32) ? 168 : 112;
    int split_k = 1;
    if (!has_gate && xy_tiles < splitk_target && n_b32 >= 8) {
        split_k = std::min(std::max(1, n_b32 / 4), (int) ((splitk_target + xy_tiles - 1) / xy_tiles));
        if (split_k < 2) split_k = 1;
    }
    const dim3 grid((unsigned int) m_tiles, (unsigned int) n_tiles, (unsigned int) split_k);
    auto launch_tiled = [&](auto bn_tag, auto pad_tag, auto sk_tag, auto glu_tag,
                            const uint8_t * mat_ptr, float * out_ptr, const float * g_tmp_ptr, int ldc_out) {
        constexpr int  BN_T = decltype(bn_tag)::value;
        constexpr bool PAD  = CAN_PAD && decltype(pad_tag)::value;
        constexpr bool SK   = decltype(sk_tag)::value;
        constexpr bool GLU  = decltype(glu_tag)::value;
        q_hfma2_tiled_sm60<TYPE, BN_T, PAD, SK, GLU><<<grid, 128, 0, stream>>>(
            mat_ptr, y_q_buf.ptr, out_ptr, g_tmp_ptr,
            (int) ne01, (int) ne11, (int) ne00, (int) nb01, ldc_out, glu_op, glu_limit, split_k);
    };
    if (has_gate) {
        ggml_cuda_pool_alloc<float> gate_tmp(ctx.pool(), (size_t) ne01 * ne11);
        auto run_fused = [&](auto bn_tag, auto pad_tag) {
            launch_tiled(bn_tag, pad_tag, std::false_type{}, std::false_type{}, (const uint8_t *) g_ptr, gate_tmp.ptr, nullptr, (int) ne01);
            launch_tiled(bn_tag, pad_tag, std::false_type{}, std::true_type{},  (const uint8_t *) w_ptr, (float *) dst->data, gate_tmp.ptr, (int) (nb1 / sizeof(float)));
        };
        auto dispatch_fused = [&](auto pad_tag) {
            if (bn == 16) {
                run_fused(std::integral_constant<int, 16>{}, pad_tag);
            } else if constexpr (ALLOW_BN64) {
                if (bn == 64) run_fused(std::integral_constant<int, 64>{}, pad_tag);
                else          run_fused(std::integral_constant<int, 32>{}, pad_tag);
            } else {
                run_fused(std::integral_constant<int, 32>{}, pad_tag);
            }
        };
        if (CAN_PAD && x_padded) dispatch_fused(std::true_type{});
        else                     dispatch_fused(std::false_type{});
        return true;
    }
    if (split_k > 1) CUDA_CHECK(cudaMemsetAsync(dst->data, 0, ggml_nbytes(dst), stream));
    auto run_plain = [&](auto bn_tag, auto pad_tag, auto sk_tag) {
        launch_tiled(bn_tag, pad_tag, sk_tag, std::false_type{}, (const uint8_t *) w_ptr, (float *) dst->data, nullptr, (int) (nb1 / sizeof(float)));
    };
    auto dispatch_plain = [&](auto pad_tag, auto sk_tag) {
        if (bn == 16) {
            run_plain(std::integral_constant<int, 16>{}, pad_tag, sk_tag);
        } else if constexpr (ALLOW_BN64) {
            if (bn == 64) run_plain(std::integral_constant<int, 64>{}, pad_tag, sk_tag);
            else          run_plain(std::integral_constant<int, 32>{}, pad_tag, sk_tag);
        } else {
            run_plain(std::integral_constant<int, 32>{}, pad_tag, sk_tag);
        }
    };
    if (CAN_PAD && x_padded) {
        if (split_k > 1) dispatch_plain(std::true_type{},  std::true_type{});
        else             dispatch_plain(std::true_type{},  std::false_type{});
    } else {
        if (split_k > 1) dispatch_plain(std::false_type{}, std::true_type{});
        else             dispatch_plain(std::false_type{}, std::false_type{});
    }
    return true;
}

// ---------------------------------------------------------------------------
// Dedicated N=1 Q6_K HFMA2 GEMV (MUL_MAT_ID & dense MUL_MAT, padded super_q6_K_x4)
// 16 lanes per Q6_K superblock (2 superblocks = 512 elems per warp iter).
// Per-16-elem register-local FP16 subnormal HFMA2 dot; zero SMEM, zero barriers.
// ---------------------------------------------------------------------------
#if NV130
static __device__ __forceinline__ float u2f_nocvt(uint32_t v) {
    return __uint_as_float(v | 0x4B000000u) - 8388608.0f;
}

static __device__ __forceinline__ float s2f_nocvt(int v) {
    return __int_as_float(0x4B400000 + v) - 12582912.0f;
}
#endif

// Pack Y [n_y_rows, K] FP32 -> 16-element blocks (2x uint4 half2 + float2(amax16, sum16))
// shared by Q5_K and Q6_K N=1 HFMA2 GEMV on sm_60.
__launch_bounds__(128, 8)
static __global__ void q_pack_y16_sm60(
        const float * __restrict__ Y_ptr,
        uint4       * __restrict__ Yh_ptr,
        float2      * __restrict__ Yds_ptr,
        int n_y_rows, int n_b16, int ne11, int64_t nb11_f, int64_t nb12_f) {
#if NV130
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_y_rows * n_b16) return;

    const int row = idx / n_b16;
    const int b16 = idx - row * n_b16;
    const int tok = row / ne11;
    const int y_slot = row - tok * ne11;
    const float * yp = Y_ptr + int64_t(y_slot) * nb11_f + int64_t(tok) * nb12_f + (int64_t(b16) << 4);

    const float4 f0 = __ldg(reinterpret_cast<const float4 *>(yp +  0));
    const float4 f1 = __ldg(reinterpret_cast<const float4 *>(yp +  4));
    const float4 f2 = __ldg(reinterpret_cast<const float4 *>(yp +  8));
    const float4 f3 = __ldg(reinterpret_cast<const float4 *>(yp + 12));

    const float amax0 = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w)));
    const float amax1 = fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w)));
    const float amax2 = fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f2.z), fabsf(f2.w)));
    const float amax3 = fmaxf(fmaxf(fabsf(f3.x), fabsf(f3.y)), fmaxf(fabsf(f3.z), fabsf(f3.w)));
    const float amax16 = fmaxf(fmaxf(amax0, amax1), fmaxf(amax2, amax3));
    const float inv = (amax16 > 1e-30f) ? __fdividef(32768.0f, amax16) : 0.0f;
    const float sum16 = ((f0.x + f0.y) + (f0.z + f0.w)) + ((f1.x + f1.y) + (f1.z + f1.w))
                      + ((f2.x + f2.y) + (f2.z + f2.w)) + ((f3.x + f3.y) + (f3.z + f3.w));

    uint4 u0, u1;
    half2 * h0 = reinterpret_cast<half2 *>(&u0);
    h0[0] = __float22half2_rn(make_float2(f0.x * inv, f0.z * inv));
    h0[1] = __float22half2_rn(make_float2(f0.y * inv, f0.w * inv));
    h0[2] = __float22half2_rn(make_float2(f1.x * inv, f1.z * inv));
    h0[3] = __float22half2_rn(make_float2(f1.y * inv, f1.w * inv));

    half2 * h1 = reinterpret_cast<half2 *>(&u1);
    h1[0] = __float22half2_rn(make_float2(f2.x * inv, f2.z * inv));
    h1[1] = __float22half2_rn(make_float2(f2.y * inv, f2.w * inv));
    h1[2] = __float22half2_rn(make_float2(f3.x * inv, f3.z * inv));
    h1[3] = __float22half2_rn(make_float2(f3.y * inv, f3.w * inv));

    Yh_ptr[int64_t(idx) * 2 + 0] = u0;
    Yh_ptr[int64_t(idx) * 2 + 1] = u1;
    Yds_ptr[idx] = make_float2(amax16, sum16);
#else
    GGML_UNUSED_VARS(Y_ptr, Yh_ptr, Yds_ptr, n_y_rows, n_b16, ne11, nb11_f, nb12_f);
#endif
}

// Fetch cached y16 (Yh, Yds) for src1, or allocate + launch q_pack_y16_sm60 on miss.
static void q_get_or_pack_y16_sm60(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src1,
        int n_y_rows, int n_b16, int ne11, int64_t nb11, int64_t nb12,
        ggml_cuda_pool_alloc<uint4> & yh_alloc,
        ggml_cuda_pool_alloc<float2> & yds_alloc,
        const uint4 * & yh_out,
        const float2 * & yds_out) {
    const int64_t ne10   = int64_t(n_b16) << 4;
    const size_t yh_sz   = size_t(n_y_rows) * n_b16 * 2 * sizeof(uint4);
    const size_t yds_sz  = size_t(n_y_rows) * n_b16 * sizeof(float2);
    const void * cached_yh = nullptr;
    if (ctx.y_pack_cache_find(src1->data, ggml_backend_cuda_context::Y_PACK_FMT_Y16,
            ne10, n_y_rows, ne11, nb11, nb12, cached_yh, yds_out)) {
        yh_out = reinterpret_cast<const uint4 *>(cached_yh);
        return;
    }

    int slot_idx = -1;
    void * dst_yh = nullptr;
    float2 * dst_yds = nullptr;
    if (ctx.y_pack_cache_reserve(src1, src1->data, ggml_backend_cuda_context::Y_PACK_FMT_Y16,
            ne10, n_y_rows, ne11, nb11, nb12, yh_sz, yds_sz, slot_idx, dst_yh, dst_yds)) {
        yh_out  = reinterpret_cast<const uint4 *>(dst_yh);
        yds_out = dst_yds;
    } else {
        yh_alloc.alloc(size_t(n_y_rows) * n_b16 * 2);
        yds_alloc.alloc(size_t(n_y_rows) * n_b16);
        dst_yh  = yh_alloc.get();
        dst_yds = yds_alloc.get();
        yh_out  = yh_alloc.get();
        yds_out = yds_alloc.get();
    }
    const int pack_total = n_y_rows * n_b16;
    q_pack_y16_sm60<<<(pack_total + 127) / 128, 128, 0, ctx.stream()>>>(
        (const float *) src1->data, reinterpret_cast<uint4 *>(dst_yh), dst_yds,
        n_y_rows, n_b16, ne11, nb11 / sizeof(float), nb12 / sizeof(float));
}

template <int ROWS_PER_WARP, bool HAS_GATE>
#if NV130
__launch_bounds__(64, 12)
#else
__launch_bounds__(64, 12)
#endif
static __global__ void q6k_gemv_n1_hfma2_sm60(
        const uint8_t * __restrict__ W_ptr,
        const uint8_t * __restrict__ G_ptr,
        const uint4   * __restrict__ Yh_ptr,
        const float2  * __restrict__ Yds_ptr,
        const int32_t * __restrict__ ids_ptr,
        float         * __restrict__ D_ptr,
        int M, int n_sb, int n_experts, int ne11,
        int64_t nb02, int64_t s1, int64_t s2, int64_t ids_s1,
        ggml_glu_op glu_op, float glu_limit) {
#if NV130
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int row0    = (blockIdx.x * 2 + warp_id) * ROWS_PER_WARP;
    if (row0 >= M) return;

    const int slot = blockIdx.y;
    const int tok  = blockIdx.z;
    float * D_exp = D_ptr + int64_t(slot) * s1 + int64_t(tok) * s2;
    int expert_id = 0;
    if (ids_ptr != nullptr) {
        expert_id = ids_ptr[slot + int64_t(tok) * ids_s1];
        if (expert_id < 0 || expert_id >= n_experts) {
            if (lane_id == 0) {
                #pragma unroll
                for (int r = 0; r < ROWS_PER_WARP; ++r) {
                    if (row0 + r < M) D_exp[row0 + r] = 0.0f;
                }
            }
            return;
        }
    }

    const int y_slot = (ids_ptr == nullptr || ne11 == 1)
        ? 0
        : (slot < ne11 ? slot : (slot % ne11));
    const int y_row = tok * ne11 + y_slot;
    const super_q6_K_x4 * W_exp = reinterpret_cast<const super_q6_K_x4 *>(W_ptr + int64_t(expert_id) * nb02);
    const super_q6_K_x4 * G_exp = HAS_GATE
        ? reinterpret_cast<const super_q6_K_x4 *>(G_ptr + int64_t(expert_id) * nb02)
        : nullptr;
    const int n_b16 = n_sb << 4;
    const uint4  * Yh_exp  = Yh_ptr  + int64_t(y_row) * n_b16 * 2;
    const float2 * Yds_exp = Yds_ptr + int64_t(y_row) * n_b16;

    const int sb_in_warp  = lane_id >> 3;
    const int t8          = lane_id & 7;
    const int ip          = t8 >> 2;
    const int b_pair      = (t8 >> 1) & 1;
    const int half16      = t8 & 1;
    const int ql_byte_off = t8 << 4;
    const int qh_byte_off = (ip << 5) | (half16 << 4);
    const int qh_shift    = b_pair << 1;
    const int sc_u2_off   = ip << 3;
    const int sc_byte     = (b_pair << 1) | half16;

    int row_blk0[ROWS_PER_WARP];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        row_blk0[r] = min(row0 + r, M - 1) * n_sb;
    }

    float acc[ROWS_PER_WARP]   = {0.0f};
    float acc_g[ROWS_PER_WARP] = {0.0f};

    for (int sb = sb_in_warp; sb < n_sb; sb += 4) {
        const int b16_0 = (sb << 4) + (ip << 3) + (b_pair << 1) + half16;
        const int b16_1 = b16_0 + 4;

        const uint4  y0_u0 = __ldg(&Yh_exp[b16_0 * 2 + 0]);
        const uint4  y0_u1 = __ldg(&Yh_exp[b16_0 * 2 + 1]);
        const float2 ds0   = __ldg(&Yds_exp[b16_0]);

        const uint4  y1_u0 = __ldg(&Yh_exp[b16_1 * 2 + 0]);
        const uint4  y1_u1 = __ldg(&Yh_exp[b16_1 * 2 + 1]);
        const float2 ds1   = __ldg(&Yds_exp[b16_1]);

        const half2 * yh0_0 = reinterpret_cast<const half2 *>(&y0_u0);
        const half2 * yh0_1 = reinterpret_cast<const half2 *>(&y0_u1);
        const half2 * yh1_0 = reinterpret_cast<const half2 *>(&y1_u0);
        const half2 * yh1_1 = reinterpret_cast<const half2 *>(&y1_u1);

        uint4  w_ql4[ROWS_PER_WARP], w_qh4[ROWS_PER_WARP];
        uint2  w_sc2[ROWS_PER_WARP];
        half   w_d[ROWS_PER_WARP];
        uint4  g_ql4[ROWS_PER_WARP], g_qh4[ROWS_PER_WARP];
        uint2  g_sc2[ROWS_PER_WARP];
        half   g_d[ROWS_PER_WARP];

        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            const int g_blk = row_blk0[r] + sb;
            const super_q6_K_x4 * sup = W_exp + (g_blk >> 2);
            const int sub = g_blk & 3;
            // super_q6_K_x4 is 840B (8 mod 16), so ql/qh are 8-byte aligned (uint2).
            const uint2 * ql2p = reinterpret_cast<const uint2 *>(sup->ql[sub] + ql_byte_off);
            const uint2 * qh2p = reinterpret_cast<const uint2 *>(sup->qh[sub] + qh_byte_off);
            const uint2 ql_a = __ldg(&ql2p[0]);
            const uint2 ql_b = __ldg(&ql2p[1]);
            const uint2 qh_a = __ldg(&qh2p[0]);
            const uint2 qh_b = __ldg(&qh2p[1]);
            w_ql4[r] = make_uint4(ql_a.x, ql_a.y, ql_b.x, ql_b.y);
            w_qh4[r] = make_uint4(qh_a.x, qh_a.y, qh_b.x, qh_b.y);
            w_sc2[r] = __ldg(reinterpret_cast<const uint2 *>(sup->scales[sub] + sc_u2_off));
            w_d[r]   = __ldg(&sup->d[sub]);
            if constexpr (HAS_GATE) {
                const super_q6_K_x4 * gsup = G_exp + (g_blk >> 2);
                const uint2 * gql2p = reinterpret_cast<const uint2 *>(gsup->ql[sub] + ql_byte_off);
                const uint2 * gqh2p = reinterpret_cast<const uint2 *>(gsup->qh[sub] + qh_byte_off);
                const uint2 gql_a = __ldg(&gql2p[0]);
                const uint2 gql_b = __ldg(&gql2p[1]);
                const uint2 gqh_a = __ldg(&gqh2p[0]);
                const uint2 gqh_b = __ldg(&gqh2p[1]);
                g_ql4[r] = make_uint4(gql_a.x, gql_a.y, gql_b.x, gql_b.y);
                g_qh4[r] = make_uint4(gqh_a.x, gqh_a.y, gqh_b.x, gqh_b.y);
                g_sc2[r] = __ldg(reinterpret_cast<const uint2 *>(gsup->scales[sub] + sc_u2_off));
                g_d[r]   = __ldg(&gsup->d[sub]);
            }
        }

        auto eval_loaded = [&](uint4 ql4, uint4 qh4, uint2 sc2, half d_h, float & dst_acc) {
            const float d   = __half2float(d_h);
            const float sc0 = s2f_nocvt((int)(int8_t)(sc2.x >> (sc_byte << 3)));
            const float sc1 = s2f_nocvt((int)(int8_t)(sc2.y >> (sc_byte << 3)));

            auto unpack_dot = [&](uint32_t ql, uint32_t qh,
                                  half2 y0_ev, half2 y0_od, half2 y1_ev, half2 y1_od,
                                  half2 & h0, half2 & h1, bool first) {
                const uint32_t h = qh >> qh_shift;
                const uint32_t r0_ev = ((ql << 4) & 0x00F000F0u) | ((h << 8) & 0x03000300u);
                const uint32_t r0_od = ((ql >> 4) & 0x00F000F0u) | ( h       & 0x03000300u);
                const uint32_t r1_ev = ( ql       & 0x00F000F0u) | ((h << 4) & 0x03000300u);
                const uint32_t r1_od = ((ql >> 8) & 0x00F000F0u) | ((h >> 4) & 0x03000300u);
                const half2 w0_ev = *reinterpret_cast<const half2 *>(&r0_ev);
                const half2 w0_od = *reinterpret_cast<const half2 *>(&r0_od);
                const half2 w1_ev = *reinterpret_cast<const half2 *>(&r1_ev);
                const half2 w1_od = *reinterpret_cast<const half2 *>(&r1_od);
                if (first) {
                    h0 = __hmul2(w0_ev, y0_ev);
                    h1 = __hmul2(w1_ev, y1_ev);
                } else {
                    h0 = __hfma2(w0_ev, y0_ev, h0);
                    h1 = __hfma2(w1_ev, y1_ev, h1);
                }
                h0 = __hfma2(w0_od, y0_od, h0);
                h1 = __hfma2(w1_od, y1_od, h1);
            };

            half2 h0, h1;
            unpack_dot(ql4.x, qh4.x, yh0_0[0], yh0_0[1], yh1_0[0], yh1_0[1], h0, h1, true);
            unpack_dot(ql4.y, qh4.y, yh0_0[2], yh0_0[3], yh1_0[2], yh1_0[3], h0, h1, false);
            unpack_dot(ql4.z, qh4.z, yh0_1[0], yh0_1[1], yh1_1[0], yh1_1[1], h0, h1, false);
            unpack_dot(ql4.w, qh4.w, yh0_1[2], yh0_1[3], yh1_1[2], yh1_1[3], h0, h1, false);

            const float2 dd = __half22float2(__hadd2(__lows2half2(h0, h1), __highs2half2(h0, h1)));
            dst_acc += d * 32.0f * (sc0 * (ds0.x * dd.x - ds0.y) + sc1 * (ds1.x * dd.y - ds1.y));
        };

        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            eval_loaded(w_ql4[r], w_qh4[r], w_sc2[r], w_d[r], acc[r]);
            if constexpr (HAS_GATE) {
                eval_loaded(g_ql4[r], g_qh4[r], g_sc2[r], g_d[r], acc_g[r]);
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        const float v  = warp_reduce_sum<32>(acc[r]);
        const float gv = HAS_GATE ? warp_reduce_sum<32>(acc_g[r]) : 0.0f;
        if (lane_id == 0 && row0 + r < M) {
            D_exp[row0 + r] = HAS_GATE ? q_hfma2_apply_glu(v, gv, glu_op, glu_limit) : v;
        }
    }
#else
    GGML_UNUSED_VARS(W_ptr, G_ptr, Yh_ptr, Yds_ptr, ids_ptr, D_ptr,
                     M, n_sb, n_experts, ne11, nb02, s1, s2, ids_s1, glu_op, glu_limit);
#endif
}

// Specialized n_sb in {1, 2, 4} (ne00 in {256, 512, 1024}): 8*N_SB lanes/row -> 100% active lanes, in-CTA SMEM Y-pack (zero pack launch).
template <int N_SB, bool HAS_GATE>
__launch_bounds__(64, 16)
static __global__ void q6k_gemv_sb1_hfma2_sm60(
        const uint8_t * __restrict__ W_ptr,
        const uint8_t * __restrict__ G_ptr,
        const float   * __restrict__ Y_ptr,
        const int32_t * __restrict__ ids_ptr,
        float         * __restrict__ D_ptr,
        int M, int n_experts, int ne11,
        int64_t nb02, int64_t nb11_f, int64_t nb12_f,
        int64_t s1, int64_t s2, int64_t ids_s1,
        ggml_glu_op glu_op, float glu_limit) {
#if NV130
    constexpr int LANES_PER_ROW = 8 * N_SB;
    constexpr int ROWS_PER_CTA  = 64 / LANES_PER_ROW;
    const int sub_warp = threadIdx.x / LANES_PER_ROW;
    const int t_row    = threadIdx.x & (LANES_PER_ROW - 1);
    const int sb       = t_row >> 3;
    const int t8       = t_row & 7;
    const int row      = blockIdx.x * ROWS_PER_CTA + sub_warp;

    const int slot = blockIdx.y;
    const int tok  = blockIdx.z;
    float * D_exp = D_ptr + int64_t(slot) * s1 + int64_t(tok) * s2;
    int expert_id = 0;
    if (ids_ptr != nullptr) {
        expert_id = ids_ptr[slot + int64_t(tok) * ids_s1];
        if (expert_id < 0 || expert_id >= n_experts) {
            if (t_row == 0 && row < M) D_exp[row] = 0.0f;
            return;
        }
    }

    const int y_slot = (ne11 == 1) ? 0 : (slot < ne11 ? slot : (slot % ne11));
    __shared__ uint4  sYh[32 * N_SB];
    __shared__ float2 sYds[16 * N_SB];
    if (threadIdx.x < 16 * N_SB) {
        const float * yp = Y_ptr + int64_t(y_slot) * nb11_f + int64_t(tok) * nb12_f + (int64_t(threadIdx.x) << 4);
        const float4 f0 = __ldg(reinterpret_cast<const float4 *>(yp +  0));
        const float4 f1 = __ldg(reinterpret_cast<const float4 *>(yp +  4));
        const float4 f2 = __ldg(reinterpret_cast<const float4 *>(yp +  8));
        const float4 f3 = __ldg(reinterpret_cast<const float4 *>(yp + 12));
        const float amax0 = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w)));
        const float amax1 = fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w)));
        const float amax2 = fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f2.z), fabsf(f2.w)));
        const float amax3 = fmaxf(fmaxf(fabsf(f3.x), fabsf(f3.y)), fmaxf(fabsf(f3.z), fabsf(f3.w)));
        const float amax16 = fmaxf(fmaxf(amax0, amax1), fmaxf(amax2, amax3));
        const float inv = (amax16 > 1e-30f) ? __fdividef(32768.0f, amax16) : 0.0f;
        const float sum16 = ((f0.x + f0.y) + (f0.z + f0.w)) + ((f1.x + f1.y) + (f1.z + f1.w))
                          + ((f2.x + f2.y) + (f2.z + f2.w)) + ((f3.x + f3.y) + (f3.z + f3.w));
        uint4 u0, u1;
        half2 * h0 = reinterpret_cast<half2 *>(&u0);
        h0[0] = __float22half2_rn(make_float2(f0.x * inv, f0.z * inv));
        h0[1] = __float22half2_rn(make_float2(f0.y * inv, f0.w * inv));
        h0[2] = __float22half2_rn(make_float2(f1.x * inv, f1.z * inv));
        h0[3] = __float22half2_rn(make_float2(f1.y * inv, f1.w * inv));
        half2 * h1 = reinterpret_cast<half2 *>(&u1);
        h1[0] = __float22half2_rn(make_float2(f2.x * inv, f2.z * inv));
        h1[1] = __float22half2_rn(make_float2(f2.y * inv, f2.w * inv));
        h1[2] = __float22half2_rn(make_float2(f3.x * inv, f3.z * inv));
        h1[3] = __float22half2_rn(make_float2(f3.y * inv, f3.w * inv));
        sYh[threadIdx.x * 2 + 0] = u0;
        sYh[threadIdx.x * 2 + 1] = u1;
        sYds[threadIdx.x] = make_float2(amax16, sum16);
    }
    __syncthreads();
    if (row >= M) return;

    const int ip          = t8 >> 2;
    const int b_pair      = (t8 >> 1) & 1;
    const int half16      = t8 & 1;
    const int ql_byte_off = t8 << 4;
    const int qh_byte_off = (ip << 5) | (half16 << 4);
    const int qh_shift    = b_pair << 1;
    const int sc_u2_off   = ip << 3;
    const int sc_byte     = (b_pair << 1) | half16;

    const int b16_0 = (sb << 4) + (ip << 3) + (b_pair << 1) + half16;
    const int b16_1 = b16_0 + 4;

    const uint4  y0_u0 = sYh[b16_0 * 2 + 0];
    const uint4  y0_u1 = sYh[b16_0 * 2 + 1];
    const float2 ds0   = sYds[b16_0];
    const uint4  y1_u0 = sYh[b16_1 * 2 + 0];
    const uint4  y1_u1 = sYh[b16_1 * 2 + 1];
    const float2 ds1   = sYds[b16_1];

    const half2 * yh0_0 = reinterpret_cast<const half2 *>(&y0_u0);
    const half2 * yh0_1 = reinterpret_cast<const half2 *>(&y0_u1);
    const half2 * yh1_0 = reinterpret_cast<const half2 *>(&y1_u0);
    const half2 * yh1_1 = reinterpret_cast<const half2 *>(&y1_u1);

    auto eval_sup = [&](const super_q6_K_x4 * base) -> float {
        const int g_blk = row * N_SB + sb;
        const super_q6_K_x4 * sup = base + (g_blk >> 2);
        const int sub = g_blk & 3;
        const uint2 * ql2p = reinterpret_cast<const uint2 *>(sup->ql[sub] + ql_byte_off);
        const uint2 * qh2p = reinterpret_cast<const uint2 *>(sup->qh[sub] + qh_byte_off);
        const uint2 ql_a = __ldg(&ql2p[0]);
        const uint2 ql_b = __ldg(&ql2p[1]);
        const uint2 qh_a = __ldg(&qh2p[0]);
        const uint2 qh_b = __ldg(&qh2p[1]);
        const uint2 sc2  = __ldg(reinterpret_cast<const uint2 *>(sup->scales[sub] + sc_u2_off));
        const float d    = __half2float(__ldg(&sup->d[sub]));
        const float sc0  = s2f_nocvt((int)(int8_t)(sc2.x >> (sc_byte << 3)));
        const float sc1  = s2f_nocvt((int)(int8_t)(sc2.y >> (sc_byte << 3)));

        auto unpack_dot = [&](uint32_t ql, uint32_t qh,
                              half2 y0_ev, half2 y0_od, half2 y1_ev, half2 y1_od,
                              half2 & h0, half2 & h1, bool first) {
            const uint32_t h = qh >> qh_shift;
            const uint32_t r0_ev = ((ql << 4) & 0x00F000F0u) | ((h << 8) & 0x03000300u);
            const uint32_t r0_od = ((ql >> 4) & 0x00F000F0u) | ( h       & 0x03000300u);
            const uint32_t r1_ev = ( ql       & 0x00F000F0u) | ((h << 4) & 0x03000300u);
            const uint32_t r1_od = ((ql >> 8) & 0x00F000F0u) | ((h >> 4) & 0x03000300u);
            const half2 w0_ev = *reinterpret_cast<const half2 *>(&r0_ev);
            const half2 w0_od = *reinterpret_cast<const half2 *>(&r0_od);
            const half2 w1_ev = *reinterpret_cast<const half2 *>(&r1_ev);
            const half2 w1_od = *reinterpret_cast<const half2 *>(&r1_od);
            if (first) {
                h0 = __hmul2(w0_ev, y0_ev);
                h1 = __hmul2(w1_ev, y1_ev);
            } else {
                h0 = __hfma2(w0_ev, y0_ev, h0);
                h1 = __hfma2(w1_ev, y1_ev, h1);
            }
            h0 = __hfma2(w0_od, y0_od, h0);
            h1 = __hfma2(w1_od, y1_od, h1);
        };

        half2 h0, h1;
        unpack_dot(ql_a.x, qh_a.x, yh0_0[0], yh0_0[1], yh1_0[0], yh1_0[1], h0, h1, true);
        unpack_dot(ql_a.y, qh_a.y, yh0_0[2], yh0_0[3], yh1_0[2], yh1_0[3], h0, h1, false);
        unpack_dot(ql_b.x, qh_b.x, yh0_1[0], yh0_1[1], yh1_1[0], yh1_1[1], h0, h1, false);
        unpack_dot(ql_b.y, qh_b.y, yh0_1[2], yh0_1[3], yh1_1[2], yh1_1[3], h0, h1, false);

        const float2 dd = __half22float2(__hadd2(__lows2half2(h0, h1), __highs2half2(h0, h1)));
        return d * 32.0f * (sc0 * (ds0.x * dd.x - ds0.y) + sc1 * (ds1.x * dd.y - ds1.y));
    };

    const super_q6_K_x4 * W_exp = reinterpret_cast<const super_q6_K_x4 *>(W_ptr + int64_t(expert_id) * nb02);
    const float v = warp_reduce_sum<LANES_PER_ROW>(eval_sup(W_exp));
    float gv = 0.0f;
    if constexpr (HAS_GATE) {
        const super_q6_K_x4 * G_exp = reinterpret_cast<const super_q6_K_x4 *>(G_ptr + int64_t(expert_id) * nb02);
        gv = warp_reduce_sum<LANES_PER_ROW>(eval_sup(G_exp));
    }
    if (t_row == 0) {
        D_exp[row] = HAS_GATE ? q_hfma2_apply_glu(v, gv, glu_op, glu_limit) : v;
    }
#else
    GGML_UNUSED_VARS(W_ptr, G_ptr, Y_ptr, ids_ptr, D_ptr,
                     M, n_experts, ne11, nb02, nb11_f, nb12_f, s1, s2, ids_s1, glu_op, glu_limit);
#endif
}

// Specialized n_sb == 1, !HAS_GATE, 2 rows/sub-warp (ILP=2, shared super_q6_K_x4, half CTAs/Y-packs).
__launch_bounds__(64, 16)
static __global__ void q6k_gemv_sb1_r2_hfma2_sm60(
        const uint8_t * __restrict__ W_ptr,
        const float   * __restrict__ Y_ptr,
        const int32_t * __restrict__ ids_ptr,
        float         * __restrict__ D_ptr,
        int M, int n_experts, int ne11,
        int64_t nb02, int64_t nb11_f, int64_t nb12_f,
        int64_t s1, int64_t s2, int64_t ids_s1) {
#if NV130
    const int sub_warp = threadIdx.x >> 3;
    const int t8       = threadIdx.x & 7;
    const int row0     = blockIdx.x * 16 + sub_warp * 2;

    const int slot = blockIdx.y;
    const int tok  = blockIdx.z;
    float * D_exp = D_ptr + int64_t(slot) * s1 + int64_t(tok) * s2;
    int expert_id = 0;
    if (ids_ptr != nullptr) {
        expert_id = ids_ptr[slot + int64_t(tok) * ids_s1];
        if (expert_id < 0 || expert_id >= n_experts) {
            if (t8 == 0) {
                if (row0 < M)     D_exp[row0]     = 0.0f;
                if (row0 + 1 < M) D_exp[row0 + 1] = 0.0f;
            }
            return;
        }
    }

    const int y_slot = (ne11 == 1) ? 0 : (slot < ne11 ? slot : (slot % ne11));
    __shared__ uint4  sYh[32];
    __shared__ float2 sYds[16];
    if (threadIdx.x < 16) {
        const float * yp = Y_ptr + int64_t(y_slot) * nb11_f + int64_t(tok) * nb12_f + (int64_t(threadIdx.x) << 4);
        const float4 f0 = __ldg(reinterpret_cast<const float4 *>(yp +  0));
        const float4 f1 = __ldg(reinterpret_cast<const float4 *>(yp +  4));
        const float4 f2 = __ldg(reinterpret_cast<const float4 *>(yp +  8));
        const float4 f3 = __ldg(reinterpret_cast<const float4 *>(yp + 12));
        const float amax0 = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w)));
        const float amax1 = fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w)));
        const float amax2 = fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f2.z), fabsf(f2.w)));
        const float amax3 = fmaxf(fmaxf(fabsf(f3.x), fabsf(f3.y)), fmaxf(fabsf(f3.z), fabsf(f3.w)));
        const float amax16 = fmaxf(fmaxf(amax0, amax1), fmaxf(amax2, amax3));
        const float num = (threadIdx.x & 4) ? 2048.0f : 32768.0f;
        const float inv = (amax16 > 1e-30f) ? __fdividef(num, amax16) : 0.0f;
        const float sum16 = ((f0.x + f0.y) + (f0.z + f0.w)) + ((f1.x + f1.y) + (f1.z + f1.w))
                          + ((f2.x + f2.y) + (f2.z + f2.w)) + ((f3.x + f3.y) + (f3.z + f3.w));
        uint4 u0, u1;
        half2 * h0 = reinterpret_cast<half2 *>(&u0);
        h0[0] = __float22half2_rn(make_float2(f0.x * inv, f0.z * inv));
        h0[1] = __float22half2_rn(make_float2(f0.y * inv, f0.w * inv));
        h0[2] = __float22half2_rn(make_float2(f1.x * inv, f1.z * inv));
        h0[3] = __float22half2_rn(make_float2(f1.y * inv, f1.w * inv));
        half2 * h1 = reinterpret_cast<half2 *>(&u1);
        h1[0] = __float22half2_rn(make_float2(f2.x * inv, f2.z * inv));
        h1[1] = __float22half2_rn(make_float2(f2.y * inv, f2.w * inv));
        h1[2] = __float22half2_rn(make_float2(f3.x * inv, f3.z * inv));
        h1[3] = __float22half2_rn(make_float2(f3.y * inv, f3.w * inv));
        sYh[threadIdx.x * 2 + 0] = u0;
        sYh[threadIdx.x * 2 + 1] = u1;
        sYds[threadIdx.x] = make_float2(amax16 * 512.0f, sum16 * 32.0f);
    }
    __syncthreads();
    if (row0 >= M) return;

    const int ip          = t8 >> 2;
    const int b_pair      = (t8 >> 1) & 1;
    const int half16      = t8 & 1;
    const int ql_byte_off = t8 << 4;
    const int qh_byte_off = (ip << 5) | (half16 << 4);
    const int qh_shift    = b_pair << 1;
    const int sc_u2_off   = ip << 3;
    const int sc_byte     = (b_pair << 1) | half16;

    const int b16_0 = (ip << 3) + (b_pair << 1) + half16;
    const int b16_1 = b16_0 + 4;
    const uint4  y0_u0 = sYh[b16_0 * 2 + 0];
    const uint4  y0_u1 = sYh[b16_0 * 2 + 1];
    const float2 ds0   = sYds[b16_0];
    const uint4  y1_u0 = sYh[b16_1 * 2 + 0];
    const uint4  y1_u1 = sYh[b16_1 * 2 + 1];
    const float2 ds1   = sYds[b16_1];

    const half2 * yh0_0 = reinterpret_cast<const half2 *>(&y0_u0);
    const half2 * yh0_1 = reinterpret_cast<const half2 *>(&y0_u1);
    const half2 * yh1_0 = reinterpret_cast<const half2 *>(&y1_u0);
    const half2 * yh1_1 = reinterpret_cast<const half2 *>(&y1_u1);

    const super_q6_K_x4 * W_exp = reinterpret_cast<const super_q6_K_x4 *>(W_ptr + int64_t(expert_id) * nb02);
    const super_q6_K_x4 * sup   = W_exp + (row0 >> 2);
    const int sub0 = row0 & 2;
    const int sub1 = (row0 + 1 < M) ? (sub0 | 1) : sub0;

    const uint2 * ql0p = reinterpret_cast<const uint2 *>(sup->ql[sub0] + ql_byte_off);
    const uint2 * qh0p = reinterpret_cast<const uint2 *>(sup->qh[sub0] + qh_byte_off);
    const uint2 * ql1p = reinterpret_cast<const uint2 *>(sup->ql[sub1] + ql_byte_off);
    const uint2 * qh1p = reinterpret_cast<const uint2 *>(sup->qh[sub1] + qh_byte_off);
    const uint2 ql0_a = __ldg(&ql0p[0]), ql0_b = __ldg(&ql0p[1]);
    const uint2 qh0_a = __ldg(&qh0p[0]), qh0_b = __ldg(&qh0p[1]);
    const uint2 sc0_2 = __ldg(reinterpret_cast<const uint2 *>(sup->scales[sub0] + sc_u2_off));
    const float d0    = __half2float(__ldg(&sup->d[sub0]));

    const uint2 ql1_a = __ldg(&ql1p[0]), ql1_b = __ldg(&ql1p[1]);
    const uint2 qh1_a = __ldg(&qh1p[0]), qh1_b = __ldg(&qh1p[1]);
    const uint2 sc1_2 = __ldg(reinterpret_cast<const uint2 *>(sup->scales[sub1] + sc_u2_off));
    const float d1    = __half2float(__ldg(&sup->d[sub1]));

    const int sh_e = 4 - qh_shift;
    const int sh_o = 4 + qh_shift;
    half2 h0a, h1a, h0b, h1b;
    auto unpack_dot = [&](uint32_t ql, uint32_t qh,
                          half2 y0_ev, half2 y0_od, half2 y1_ev, half2 y1_od,
                          half2 & h0, half2 & h1, bool first) {
        const uint32_t t  = ql >> 8;
        const uint32_t he = qh << sh_e;
        const uint32_t ho = qh >> sh_o;
        const uint32_t r0_ev = no_lop3_or_and(he, 0x00300030u, ql & 0x000F000Fu);
        const uint32_t r0_od = no_lop3_or_and(ho, 0x00300030u, t  & 0x000F000Fu);
        const uint32_t r1_ev = no_lop3_or_and(he, 0x03000300u, ql & 0x00F000F0u);
        const uint32_t r1_od = no_lop3_or_and(ho, 0x03000300u, t  & 0x00F000F0u);
        const half2 w0_ev = *reinterpret_cast<const half2 *>(&r0_ev);
        const half2 w0_od = *reinterpret_cast<const half2 *>(&r0_od);
        const half2 w1_ev = *reinterpret_cast<const half2 *>(&r1_ev);
        const half2 w1_od = *reinterpret_cast<const half2 *>(&r1_od);
        if (first) {
            h0 = __hmul2(w0_ev, y0_ev);
            h1 = __hmul2(w1_ev, y1_ev);
        } else {
            h0 = __hfma2(w0_ev, y0_ev, h0);
            h1 = __hfma2(w1_ev, y1_ev, h1);
        }
        h0 = __hfma2(w0_od, y0_od, h0);
        h1 = __hfma2(w1_od, y1_od, h1);
    };
    unpack_dot(ql0_a.x, qh0_a.x, yh0_0[0], yh0_0[1], yh1_0[0], yh1_0[1], h0a, h1a, true);
    unpack_dot(ql1_a.x, qh1_a.x, yh0_0[0], yh0_0[1], yh1_0[0], yh1_0[1], h0b, h1b, true);
    unpack_dot(ql0_a.y, qh0_a.y, yh0_0[2], yh0_0[3], yh1_0[2], yh1_0[3], h0a, h1a, false);
    unpack_dot(ql1_a.y, qh1_a.y, yh0_0[2], yh0_0[3], yh1_0[2], yh1_0[3], h0b, h1b, false);
    unpack_dot(ql0_b.x, qh0_b.x, yh0_1[0], yh0_1[1], yh1_1[0], yh1_1[1], h0a, h1a, false);
    unpack_dot(ql1_b.x, qh1_b.x, yh0_1[0], yh0_1[1], yh1_1[0], yh1_1[1], h0b, h1b, false);
    unpack_dot(ql0_b.y, qh0_b.y, yh0_1[2], yh0_1[3], yh1_1[2], yh1_1[3], h0a, h1a, false);
    unpack_dot(ql1_b.y, qh1_b.y, yh0_1[2], yh0_1[3], yh1_1[2], yh1_1[3], h0b, h1b, false);

    const float2 dda = __half22float2(__hadd2(__lows2half2(h0a, h1a), __highs2half2(h0a, h1a)));
    const float2 ddb = __half22float2(__hadd2(__lows2half2(h0b, h1b), __highs2half2(h0b, h1b)));
    const float sc0a = s2f_nocvt((int)(int8_t)(sc0_2.x >> (sc_byte << 3)));
    const float sc1a = s2f_nocvt((int)(int8_t)(sc0_2.y >> (sc_byte << 3)));
    const float sc0b = s2f_nocvt((int)(int8_t)(sc1_2.x >> (sc_byte << 3)));
    const float sc1b = s2f_nocvt((int)(int8_t)(sc1_2.y >> (sc_byte << 3)));
    const float v0 = warp_reduce_sum<8>(d0 * (sc0a * (ds0.x * dda.x - ds0.y) + sc1a * (ds1.x * dda.y - ds1.y)));
    const float v1 = warp_reduce_sum<8>(d1 * (sc0b * (ds0.x * ddb.x - ds0.y) + sc1b * (ds1.x * ddb.y - ds1.y)));
    if (t8 == 0) {
        D_exp[row0] = v0;
        if (row0 + 1 < M) D_exp[row0 + 1] = v1;
    }
#else
    GGML_UNUSED_VARS(W_ptr, Y_ptr, ids_ptr, D_ptr,
                     M, n_experts, ne11, nb02, nb11_f, nb12_f, s1, s2, ids_s1);
#endif
}

template <int BN, bool HAS_GATE, bool FAST_SWIGLU = false>
__launch_bounds__(128, 4)
static __global__ void q6k_gemm_small_n_hfma2_sm60(
        const uint8_t * __restrict__ W_ptr,
        const uint8_t * __restrict__ G_ptr,
        const uint4   * __restrict__ Yh_ptr,
        const float2  * __restrict__ Yds_ptr,
        float         * __restrict__ D_ptr,
        int M, int n_sb, int64_t s1,
        ggml_glu_op glu_op, float glu_limit) {
#if NV130
    constexpr int  ROWS     = HAS_GATE ? 1 : 2;
    constexpr bool TWO_PASS = (BN >= 5);
    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int row0    = (blockIdx.x * 4 + warp_id) * ROWS;

    const super_q6_K_x4 * W_exp = reinterpret_cast<const super_q6_K_x4 *>(W_ptr);
    const super_q6_K_x4 * G_exp = HAS_GATE ? reinterpret_cast<const super_q6_K_x4 *>(G_ptr) : nullptr;
    const int n_b16   = n_sb << 4;
    const int yh_str  = n_b16 * 2;
    const int yds_str = n_b16;

    const int sb_in_warp  = lane_id >> 3;
    const int t8          = lane_id & 7;
    const int ip          = t8 >> 2;
    const int b_pair      = (t8 >> 1) & 1;
    const int half16      = t8 & 1;
    const int ql_byte_off = t8 << 4;
    const int qh_byte_off = (ip << 5) | (half16 << 4);
    const int qh_shift    = b_pair << 1;
    const int sc_u2_off   = ip << 3;
    const int sc_byte     = (b_pair << 1) | half16;
    const int sc_shift    = sc_byte << 3;

    // For BN>=5 drop sYds from SMEM (BN=8: 16384B -> 4 CTA/SM) and read tiny Yds via __ldg.
    __shared__ uint4  sYh[BN][128];
    __shared__ float2 sYds[TWO_PASS ? 1 : BN][TWO_PASS ? 1 : 64];

    const super_q6_K_x4 * sup_w[TWO_PASS ? ROWS : 1];
    const super_q6_K_x4 * sup_g[TWO_PASS ? ROWS : 1];
    int sub_r[TWO_PASS ? ROWS : 1];
    int row_blk0[TWO_PASS ? 1 : ROWS];
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        if constexpr (TWO_PASS) {
            const int g_blk0 = min(row0 + r, M - 1) * n_sb + sb_in_warp;
            sup_w[r] = W_exp + (g_blk0 >> 2);
            sup_g[r] = HAS_GATE ? (G_exp + (g_blk0 >> 2)) : nullptr;
            sub_r[r] = g_blk0 & 3;
        } else {
            row_blk0[r] = min(row0 + r, M - 1) * n_sb;
        }
    }

    float acc[ROWS][BN]   = {};
    float acc_g[ROWS][BN] = {};

    const int b16_loc0 = (sb_in_warp << 4) + (ip << 3) + (b_pair << 1) + half16;
    const int b16_loc1 = b16_loc0 + 4;
    const int y0_u4    = b16_loc0 << 1;
    const int y1_u4    = b16_loc1 << 1;

    const uint4  * yh_col  = Yh_ptr + tid;
    const float2 * yds_col = Yds_ptr + b16_loc0;

    for (int sb0 = 0; sb0 < n_sb; sb0 += 4) {
        const int b16_base = sb0 << 4;
        const int b16_rem  = min(64, n_b16 - b16_base);
        if constexpr (TWO_PASS) {
            if (tid < b16_rem * 2) {
                #pragma unroll
                for (int c = 0; c < BN; ++c) {
                    sYh[c][tid] = __ldg(&yh_col[c * yh_str]);
                }
            }
        } else {
            #pragma unroll
            for (int c = 0; c < BN; ++c) {
                if (tid < b16_rem * 2) {
                    sYh[c][tid] = __ldg(&Yh_ptr[int64_t(c) * yh_str + b16_base * 2 + tid]);
                }
                if (tid < b16_rem) {
                    sYds[c][tid] = __ldg(&Yds_ptr[int64_t(c) * yds_str + b16_base + tid]);
                }
            }
        }
        __syncthreads();

        const int sb = sb0 + sb_in_warp;
        if (sb < n_sb && row0 < M) {
            if constexpr (TWO_PASS) {
                auto eval_row_2p = [&](const super_q6_K_x4 * sup, int sub, float * dst_acc) {
                    const uint2 * ql2p = reinterpret_cast<const uint2 *>(sup->ql[sub] + ql_byte_off);
                    const uint2 * qh2p = reinterpret_cast<const uint2 *>(sup->qh[sub] + qh_byte_off);
                    const uint2 ql_a = __ldg(&ql2p[0]);
                    const uint2 ql_b = __ldg(&ql2p[1]);
                    const uint2 qh_a = __ldg(&qh2p[0]);
                    const uint2 qh_b = __ldg(&qh2p[1]);
                    const uint2 sc2  = __ldg(reinterpret_cast<const uint2 *>(sup->scales[sub] + sc_u2_off));
                    const float d32  = __half2float(__ldg(&sup->d[sub])) * 32.0f;

                    const uint32_t qls[4] = {ql_a.x, ql_a.y, ql_b.x, ql_b.y};
                    const uint32_t qhs[4] = {qh_a.x, qh_a.y, qh_b.x, qh_b.y};

                    // Two-pass column-outer loop: <=8 w-regs + 8 y-regs live (BN=5..8 REG<=128, STACK:0, 4 CTA/SM).
                    {
                        const float d0 = d32 * s2f_nocvt((int)(int8_t)(sc2.x >> sc_shift));
                        half2 w_ev[4], w_od[4];
                        #pragma unroll
                        for (int w = 0; w < 4; ++w) {
                            const uint32_t ql = qls[w];
                            const uint32_t h  = qhs[w] >> qh_shift;
                            const uint32_t r_ev = ((ql << 4) & 0x00F000F0u) | ((h << 8) & 0x03000300u);
                            const uint32_t r_od = ((ql >> 4) & 0x00F000F0u) | ( h       & 0x03000300u);
                            w_ev[w] = *reinterpret_cast<const half2 *>(&r_ev);
                            w_od[w] = *reinterpret_cast<const half2 *>(&r_od);
                        }
                        #pragma unroll
                        for (int c = 0; c < BN; ++c) {
                            const uint4 ya = sYh[c][y0_u4];
                            const uint4 yb = sYh[c][y0_u4 + 1];
                            half2 h0 = __hfma2(w_od[0], *reinterpret_cast<const half2 *>(&ya.y),
                                       __hmul2(w_ev[0], *reinterpret_cast<const half2 *>(&ya.x)));
                            h0       = __hfma2(w_od[1], *reinterpret_cast<const half2 *>(&ya.w),
                                       __hfma2(w_ev[1], *reinterpret_cast<const half2 *>(&ya.z), h0));
                            h0       = __hfma2(w_od[2], *reinterpret_cast<const half2 *>(&yb.y),
                                       __hfma2(w_ev[2], *reinterpret_cast<const half2 *>(&yb.x), h0));
                            h0       = __hfma2(w_od[3], *reinterpret_cast<const half2 *>(&yb.w),
                                       __hfma2(w_ev[3], *reinterpret_cast<const half2 *>(&yb.z), h0));
                            const float2 ds0 = __ldg(&yds_col[c * yds_str]);
                            const float  dd0 = __half2float(__hadd(__low2half(h0), __high2half(h0)));
                            dst_acc[c] = fmaf(d0, fmaf(ds0.x, dd0, -ds0.y), dst_acc[c]);
                            asm volatile("" : "+f"(dst_acc[c]));
                        }
                    }
                    {
                        const float d1 = d32 * s2f_nocvt((int)(int8_t)(sc2.y >> sc_shift));
                        half2 w_ev[4], w_od[4];
                        #pragma unroll
                        for (int w = 0; w < 4; ++w) {
                            const uint32_t ql = qls[w];
                            const uint32_t h  = qhs[w] >> qh_shift;
                            const uint32_t r_ev = ( ql       & 0x00F000F0u) | ((h << 4) & 0x03000300u);
                            const uint32_t r_od = ((ql >> 8) & 0x00F000F0u) | ((h >> 4) & 0x03000300u);
                            w_ev[w] = *reinterpret_cast<const half2 *>(&r_ev);
                            w_od[w] = *reinterpret_cast<const half2 *>(&r_od);
                        }
                        #pragma unroll
                        for (int c = 0; c < BN; ++c) {
                            const uint4 ya = sYh[c][y1_u4];
                            const uint4 yb = sYh[c][y1_u4 + 1];
                            half2 h1 = __hfma2(w_od[0], *reinterpret_cast<const half2 *>(&ya.y),
                                       __hmul2(w_ev[0], *reinterpret_cast<const half2 *>(&ya.x)));
                            h1       = __hfma2(w_od[1], *reinterpret_cast<const half2 *>(&ya.w),
                                       __hfma2(w_ev[1], *reinterpret_cast<const half2 *>(&ya.z), h1));
                            h1       = __hfma2(w_od[2], *reinterpret_cast<const half2 *>(&yb.y),
                                       __hfma2(w_ev[2], *reinterpret_cast<const half2 *>(&yb.x), h1));
                            h1       = __hfma2(w_od[3], *reinterpret_cast<const half2 *>(&yb.w),
                                       __hfma2(w_ev[3], *reinterpret_cast<const half2 *>(&yb.z), h1));
                            const float2 ds1 = __ldg(&yds_col[c * yds_str + 4]);
                            const float  dd1 = __half2float(__hadd(__low2half(h1), __high2half(h1)));
                            dst_acc[c] = fmaf(d1, fmaf(ds1.x, dd1, -ds1.y), dst_acc[c]);
                            asm volatile("" : "+f"(dst_acc[c]));
                        }
                    }
                };
                #pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    asm volatile("" ::: "memory");
                    eval_row_2p(sup_w[r], sub_r[r], acc[r]);
                    if constexpr (HAS_GATE) {
                        asm volatile("" ::: "memory");
                        eval_row_2p(sup_g[r], sub_r[r], acc_g[r]);
                    }
                }
            } else {
                auto eval_row = [&](const super_q6_K_x4 * base, int g_blk, float * dst_acc) {
                    const super_q6_K_x4 * sup = base + (g_blk >> 2);
                    const int sub = g_blk & 3;
                    const uint2 * ql2p = reinterpret_cast<const uint2 *>(sup->ql[sub] + ql_byte_off);
                    const uint2 * qh2p = reinterpret_cast<const uint2 *>(sup->qh[sub] + qh_byte_off);
                    const uint2 ql_a = __ldg(&ql2p[0]);
                    const uint2 ql_b = __ldg(&ql2p[1]);
                    const uint2 qh_a = __ldg(&qh2p[0]);
                    const uint2 qh_b = __ldg(&qh2p[1]);
                    const uint2 sc2  = __ldg(reinterpret_cast<const uint2 *>(sup->scales[sub] + sc_u2_off));
                    const float d    = __half2float(__ldg(&sup->d[sub]));
                    const float sc0  = s2f_nocvt((int)(int8_t)(sc2.x >> sc_shift));
                    const float sc1  = s2f_nocvt((int)(int8_t)(sc2.y >> sc_shift));

                    half2 h0[BN], h1[BN];
                    const uint32_t qls[4] = {ql_a.x, ql_a.y, ql_b.x, ql_b.y};
                    const uint32_t qhs[4] = {qh_a.x, qh_a.y, qh_b.x, qh_b.y};
                    #pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        const uint32_t ql = qls[w];
                        const uint32_t h  = qhs[w] >> qh_shift;
                        const uint32_t r0_ev = ((ql << 4) & 0x00F000F0u) | ((h << 8) & 0x03000300u);
                        const uint32_t r0_od = ((ql >> 4) & 0x00F000F0u) | ( h       & 0x03000300u);
                        const uint32_t r1_ev = ( ql       & 0x00F000F0u) | ((h << 4) & 0x03000300u);
                        const uint32_t r1_od = ((ql >> 8) & 0x00F000F0u) | ((h >> 4) & 0x03000300u);
                        const half2 w0_ev = *reinterpret_cast<const half2 *>(&r0_ev);
                        const half2 w0_od = *reinterpret_cast<const half2 *>(&r0_od);
                        const half2 w1_ev = *reinterpret_cast<const half2 *>(&r1_ev);
                        const half2 w1_od = *reinterpret_cast<const half2 *>(&r1_od);
                        #pragma unroll
                        for (int c = 0; c < BN; ++c) {
                            const uint2 * sy2 = reinterpret_cast<const uint2 *>(sYh[c]);
                            const uint2 y0 = sy2[b16_loc0 * 4 + w];
                            const uint2 y1 = sy2[b16_loc1 * 4 + w];
                            const half2 y0_ev = *reinterpret_cast<const half2 *>(&y0.x);
                            const half2 y0_od = *reinterpret_cast<const half2 *>(&y0.y);
                            const half2 y1_ev = *reinterpret_cast<const half2 *>(&y1.x);
                            const half2 y1_od = *reinterpret_cast<const half2 *>(&y1.y);
                            if (w == 0) {
                                h0[c] = __hfma2(w0_od, y0_od, __hmul2(w0_ev, y0_ev));
                                h1[c] = __hfma2(w1_od, y1_od, __hmul2(w1_ev, y1_ev));
                            } else {
                                h0[c] = __hfma2(w0_od, y0_od, __hfma2(w0_ev, y0_ev, h0[c]));
                                h1[c] = __hfma2(w1_od, y1_od, __hfma2(w1_ev, y1_ev, h1[c]));
                            }
                        }
                    }
                    #pragma unroll
                    for (int c = 0; c < BN; ++c) {
                        const float2 ds0 = sYds[c][b16_loc0];
                        const float2 ds1 = sYds[c][b16_loc1];
                        const float2 dd  = __half22float2(__hadd2(__lows2half2(h0[c], h1[c]), __highs2half2(h0[c], h1[c])));
                        dst_acc[c] += d * 32.0f * (sc0 * (ds0.x * dd.x - ds0.y) + sc1 * (ds1.x * dd.y - ds1.y));
                    }
                };

                #pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    eval_row(W_exp, row_blk0[r] + sb, acc[r]);
                    if constexpr (HAS_GATE) {
                        eval_row(G_exp, row_blk0[r] + sb, acc_g[r]);
                    }
                }
            }
        }
        if constexpr (TWO_PASS) {
            #pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                sup_w[r] += 1;
                if constexpr (HAS_GATE) {
                    sup_g[r] += 1;
                }
            }
            yh_col  += 128;
            yds_col += 64;
            asm volatile("" : "+l"(yh_col), "+l"(yds_col));
        }
        __syncthreads();
    }

    if (row0 >= M) return;
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        if (row0 + r < M) {
            #pragma unroll
            for (int c = 0; c < BN; ++c) {
                const float v  = warp_reduce_sum<32>(acc[r][c]);
                const float gv = HAS_GATE ? warp_reduce_sum<32>(acc_g[r][c]) : 0.0f;
                if (lane_id == 0) {
                    D_ptr[int64_t(c) * s1 + row0 + r] = HAS_GATE ? q_hfma2_apply_glu_t<FAST_SWIGLU>(v, gv, glu_op, glu_limit) : v;
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(W_ptr, G_ptr, Yh_ptr, Yds_ptr, D_ptr, M, n_sb, s1, glu_op, glu_limit);
#endif
}

template <int BN, int ROWS, int WARPS, int SB_TILE, int MIN_B>
__launch_bounds__(WARPS * 32, MIN_B)
static __global__ void q6k_gemm_small_n_wide_hfma2_sm60(
        const uint8_t * __restrict__ W_ptr,
        const uint4   * __restrict__ Yh_ptr,
        const float2  * __restrict__ Yds_ptr,
        float         * __restrict__ D_ptr,
        int M, int n_sb, int64_t s1) {
#if NV130
    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int row0    = (blockIdx.x * WARPS + warp_id) * ROWS;

    const super_q6_K_x4 * W_exp = reinterpret_cast<const super_q6_K_x4 *>(W_ptr);
    const int n_b16       = n_sb << 4;
    const int64_t yh_str  = int64_t(n_b16) * 2;
    const int64_t yds_str = int64_t(n_b16);

    const int sb_in_warp  = lane_id >> 3;
    const int t8          = lane_id & 7;
    const int ip          = t8 >> 2;
    const int b_pair      = (t8 >> 1) & 1;
    const int half16      = t8 & 1;
    const int ql_byte_off = t8 << 4;
    const int qh_byte_off = (ip << 5) | (half16 << 4);
    const int qh_shift    = b_pair << 1;
    const int sc_u2_off   = ip << 3;
    const int sc_byte     = (b_pair << 1) | half16;

    constexpr int NTHR   = WARPS * 32;
    constexpr int U4_TOT = SB_TILE * 32;
    constexpr int F2_TOT = SB_TILE * 16;
    __shared__ uint4  sYh[BN][U4_TOT];
    __shared__ float2 sYds[BN][F2_TOT];

    int row_blk0[ROWS];
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        row_blk0[r] = min(row0 + r, M - 1) * n_sb;
    }

    float acc[ROWS][BN] = {};
    const int b16_loc0 = (sb_in_warp << 4) + (ip << 3) + (b_pair << 1) + half16;
    const int b16_loc1 = b16_loc0 + 4;

    for (int sb0 = 0; sb0 < n_sb; sb0 += SB_TILE) {
        const int b16_base = sb0 << 4;
        const int b16_rem  = min(F2_TOT, n_b16 - b16_base);
        #pragma unroll
        for (int c = 0; c < BN; ++c) {
            #pragma unroll
            for (int off = 0; off < U4_TOT; off += NTHR) {
                if (tid + off < b16_rem * 2) {
                    sYh[c][tid + off] = __ldg(&Yh_ptr[c * yh_str + b16_base * 2 + tid + off]);
                }
            }
            #pragma unroll
            for (int off = 0; off < F2_TOT; off += NTHR) {
                if (tid + off < b16_rem) {
                    sYds[c][tid + off] = __ldg(&Yds_ptr[c * yds_str + b16_base + tid + off]);
                }
            }
        }
        __syncthreads();

        for (int sbi = 0; sbi < SB_TILE; sbi += 4) {
            const int sb = sb0 + sbi + sb_in_warp;
            if (sb < n_sb && row0 < M) {
                const int l0 = b16_loc0 + (sbi << 4);
                const int l1 = b16_loc1 + (sbi << 4);
                #pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    const int g_blk = row_blk0[r] + sb;
                    const super_q6_K_x4 * sup = W_exp + (g_blk >> 2);
                    const int sub = g_blk & 3;
                    const uint2 * ql2p = reinterpret_cast<const uint2 *>(sup->ql[sub] + ql_byte_off);
                    const uint2 * qh2p = reinterpret_cast<const uint2 *>(sup->qh[sub] + qh_byte_off);
                    const uint2 ql_a = __ldg(&ql2p[0]);
                    const uint2 ql_b = __ldg(&ql2p[1]);
                    const uint2 qh_a = __ldg(&qh2p[0]);
                    const uint2 qh_b = __ldg(&qh2p[1]);
                    const uint2 sc2  = __ldg(reinterpret_cast<const uint2 *>(sup->scales[sub] + sc_u2_off));
                    const float d    = __half2float(__ldg(&sup->d[sub]));
                    const float sc0  = s2f_nocvt((int)(int8_t)(sc2.x >> (sc_byte << 3)));
                    const float sc1  = s2f_nocvt((int)(int8_t)(sc2.y >> (sc_byte << 3)));

                    half2 h0[BN], h1[BN];
                    const uint32_t qls[4] = {ql_a.x, ql_a.y, ql_b.x, ql_b.y};
                    const uint32_t qhs[4] = {qh_a.x, qh_a.y, qh_b.x, qh_b.y};
                    #pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        const uint32_t ql = qls[w];
                        const uint32_t h  = qhs[w] >> qh_shift;
                        const uint32_t r0_ev = ((ql << 4) & 0x00F000F0u) | ((h << 8) & 0x03000300u);
                        const uint32_t r0_od = ((ql >> 4) & 0x00F000F0u) | ( h       & 0x03000300u);
                        const uint32_t r1_ev = ( ql       & 0x00F000F0u) | ((h << 4) & 0x03000300u);
                        const uint32_t r1_od = ((ql >> 8) & 0x00F000F0u) | ((h >> 4) & 0x03000300u);
                        const half2 w0_ev = *reinterpret_cast<const half2 *>(&r0_ev);
                        const half2 w0_od = *reinterpret_cast<const half2 *>(&r0_od);
                        const half2 w1_ev = *reinterpret_cast<const half2 *>(&r1_ev);
                        const half2 w1_od = *reinterpret_cast<const half2 *>(&r1_od);
                        #pragma unroll
                        for (int c = 0; c < BN; ++c) {
                            const uint2 * sy2 = reinterpret_cast<const uint2 *>(sYh[c]);
                            const uint2 y0 = sy2[l0 * 4 + w];
                            const uint2 y1 = sy2[l1 * 4 + w];
                            const half2 y0_ev = *reinterpret_cast<const half2 *>(&y0.x);
                            const half2 y0_od = *reinterpret_cast<const half2 *>(&y0.y);
                            const half2 y1_ev = *reinterpret_cast<const half2 *>(&y1.x);
                            const half2 y1_od = *reinterpret_cast<const half2 *>(&y1.y);
                            if (w == 0) {
                                h0[c] = __hfma2(w0_od, y0_od, __hmul2(w0_ev, y0_ev));
                                h1[c] = __hfma2(w1_od, y1_od, __hmul2(w1_ev, y1_ev));
                            } else {
                                h0[c] = __hfma2(w0_od, y0_od, __hfma2(w0_ev, y0_ev, h0[c]));
                                h1[c] = __hfma2(w1_od, y1_od, __hfma2(w1_ev, y1_ev, h1[c]));
                            }
                        }
                    }
                    #pragma unroll
                    for (int c = 0; c < BN; ++c) {
                        const float2 ds0 = sYds[c][l0];
                        const float2 ds1 = sYds[c][l1];
                        const float2 dd  = __half22float2(__hadd2(__lows2half2(h0[c], h1[c]), __highs2half2(h0[c], h1[c])));
                        acc[r][c] += d * 32.0f * (sc0 * (ds0.x * dd.x - ds0.y) + sc1 * (ds1.x * dd.y - ds1.y));
                    }
                }
            }
        }
        __syncthreads();
    }

    if (row0 >= M) return;
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        if (row0 + r < M) {
            #pragma unroll
            for (int c = 0; c < BN; ++c) {
                const float v = warp_reduce_sum<32>(acc[r][c]);
                if (lane_id == 0) {
                    D_ptr[int64_t(c) * s1 + row0 + r] = v;
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(W_ptr, Yh_ptr, Yds_ptr, D_ptr, M, n_sb, s1);
#endif
}

static bool q6k_try_gemm_small_n_sm60(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const ggml_tensor * gate, ggml_glu_op glu_op, float glu_limit) {
    if (!nv_opt_q6_hfma2() || src0->type != GGML_TYPE_Q6_K) {
        return false;
    }
    const bool has_gate = gate != nullptr;
    GGML_TENSOR_BINARY_OP_LOCALS;
    if (ne11 < 2 || ne11 > 8 || !ggml_is_contiguous(src0)) {
        return false;
    }
    const bool q6_pad_ok = (ne00 % 256 == 0) && ((((ne00 >> 8) * ne01) & 3) == 0);
    if (!q6_pad_ok || ne01 <= 0) {
        return false;
    }
    if (has_gate) {
        if (gate->type != GGML_TYPE_Q6_K || !ggml_are_same_shape(gate, src0) ||
                !ggml_are_same_stride(gate, src0) || !ggml_is_contiguous(gate)) {
            return false;
        }
    }

    cudaStream_t stream = ctx.stream();
    bool x_padded = false;
    const void * w_ptr = ggml_cuda_get_padded_weight(src0, stream, &x_padded);
    if (!x_padded) return false;
    const void * g_ptr = nullptr;
    if (has_gate) {
        bool g_padded = false;
        g_ptr = ggml_cuda_get_padded_weight(gate, stream, &g_padded);
        if (!g_padded) return false;
    }

    const int bn     = (int) ne11;
    const int rows   = has_gate ? 1 : 2;
    const int64_t m_blocks = (ne01 + 4 * rows - 1) / (4 * rows);
    if (m_blocks <= 0 || m_blocks > 65535) return false;

    const int n_sb       = (int) (ne00 >> 8);
    const int n_b16      = n_sb << 4;
    const int64_t s1     = dst->nb[1] / sizeof(float);

    ggml_cuda_pool_alloc<uint4>  yh_alloc(ctx.pool());
    ggml_cuda_pool_alloc<float2> yds_alloc(ctx.pool());
    const uint4  * yh_ptr  = nullptr;
    const float2 * yds_ptr = nullptr;
    q_get_or_pack_y16_sm60(ctx, src1, bn, n_b16, bn, nb11, 0, yh_alloc, yds_alloc, yh_ptr, yds_ptr);

    // Wide SMEM-amortized tiles for large-M BN=2..4 (!HAS_GATE): halves sYh loads & barriers.
    if (!has_gate && ne01 >= 1792 && (bn == 2 || bn == 3 || bn == 4)) {
        const int64_t m_b16 = (ne01 + 15) / 16;
        if (m_b16 <= 65535) {
            const dim3 grid16((unsigned int) m_b16, 1, 1);
            if (bn == 2) {
                if ((n_sb & 7) == 0) {
                    q6k_gemm_small_n_wide_hfma2_sm60<2, 4, 4, 8, 4><<<grid16, 128, 0, stream>>>(
                        (const uint8_t *) w_ptr, yh_ptr, yds_ptr, (float *) dst->data, (int) ne01, n_sb, s1);
                } else {
                    q6k_gemm_small_n_wide_hfma2_sm60<2, 4, 4, 4, 4><<<grid16, 128, 0, stream>>>(
                        (const uint8_t *) w_ptr, yh_ptr, yds_ptr, (float *) dst->data, (int) ne01, n_sb, s1);
                }
                return true;
            }
            if (bn == 3) {
                if ((n_sb & 7) == 0) {
                    q6k_gemm_small_n_wide_hfma2_sm60<3, 4, 4, 8, 4><<<grid16, 128, 0, stream>>>(
                        (const uint8_t *) w_ptr, yh_ptr, yds_ptr, (float *) dst->data, (int) ne01, n_sb, s1);
                } else {
                    q6k_gemm_small_n_wide_hfma2_sm60<3, 4, 4, 4, 4><<<grid16, 128, 0, stream>>>(
                        (const uint8_t *) w_ptr, yh_ptr, yds_ptr, (float *) dst->data, (int) ne01, n_sb, s1);
                }
                return true;
            }
            if (bn == 4 && (n_sb & 7) == 0) {
                q6k_gemm_small_n_wide_hfma2_sm60<4, 2, 8, 8, 2><<<grid16, 256, 0, stream>>>(
                    (const uint8_t *) w_ptr, yh_ptr, yds_ptr, (float *) dst->data, (int) ne01, n_sb, s1);
                return true;
            }
        }
    }

    const dim3 grid((unsigned int) m_blocks, 1, 1);
    auto launch = [&](auto bn_tag) {
        constexpr int BN = decltype(bn_tag)::value;
        if (has_gate) {
            if (glu_op == GGML_GLU_OP_SWIGLU) {
                q6k_gemm_small_n_hfma2_sm60<BN, true, true><<<grid, 128, 0, stream>>>(
                    (const uint8_t *) w_ptr, (const uint8_t *) g_ptr, yh_ptr, yds_ptr,
                    (float *) dst->data, (int) ne01, n_sb, s1, glu_op, glu_limit);
            } else {
                q6k_gemm_small_n_hfma2_sm60<BN, true, false><<<grid, 128, 0, stream>>>(
                    (const uint8_t *) w_ptr, (const uint8_t *) g_ptr, yh_ptr, yds_ptr,
                    (float *) dst->data, (int) ne01, n_sb, s1, glu_op, glu_limit);
            }
        } else {
            q6k_gemm_small_n_hfma2_sm60<BN, false, false><<<grid, 128, 0, stream>>>(
                (const uint8_t *) w_ptr, nullptr, yh_ptr, yds_ptr,
                (float *) dst->data, (int) ne01, n_sb, s1, glu_op, glu_limit);
        }
    };
    switch (bn) {
        case 2: launch(std::integral_constant<int, 2>{}); break;
        case 3: launch(std::integral_constant<int, 3>{}); break;
        case 4: launch(std::integral_constant<int, 4>{}); break;
        case 5: launch(std::integral_constant<int, 5>{}); break;
        case 6: launch(std::integral_constant<int, 6>{}); break;
        case 7: launch(std::integral_constant<int, 7>{}); break;
        case 8: launch(std::integral_constant<int, 8>{}); break;
        default: return false;
    }
    return true;
}

static bool q6k_try_gemv_n1_sm60(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_tensor * gate, ggml_glu_op glu_op, float glu_limit) {
    if (!nv_opt_q6_hfma2() || src0->type != GGML_TYPE_Q6_K) {
        return false;
    }
    const bool has_gate = gate != nullptr;
    GGML_TENSOR_BINARY_OP_LOCALS;
    if (!ggml_is_contiguous(src0)) {
        return false;
    }
    const bool q6_pad_ok = (ne00 % 256 == 0) && ((((ne00 >> 8) * ne01) & 3) == 0);
    if (!q6_pad_ok || ne01 <= 0) {
        return false;
    }
    if (has_gate) {
        if (gate->type != GGML_TYPE_Q6_K || !ggml_are_same_shape(gate, src0) ||
                !ggml_are_same_stride(gate, src0) || !ggml_is_contiguous(gate)) {
            return false;
        }
    }

    const int64_t n_slots  = ids ? ids->ne[0] : 1;
    const int64_t n_tok    = ids ? dst->ne[2] : 1;
    constexpr int rows_per_cta = 4; // 2 warps/CTA * 2 rows/warp
    const int64_t m_blocks = (ne01 + rows_per_cta - 1) / rows_per_cta;
    if (m_blocks <= 0 || m_blocks > 65535 || n_slots <= 0 || n_slots > 65535 || n_tok <= 0 || n_tok > 65535) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    bool x_padded = false;
    const void * w_ptr = ggml_cuda_get_padded_weight(src0, stream, &x_padded);
    if (!x_padded) {
        return false;
    }
    const void * g_ptr = nullptr;
    if (has_gate) {
        bool g_padded = false;
        g_ptr = ggml_cuda_get_padded_weight(gate, stream, &g_padded);
        if (!g_padded) {
            return false;
        }
    }

    const int n_sb       = (int) (ne00 >> 8);
    const int n_b16      = n_sb << 4;
    const int n_y_rows   = (int) (n_tok * ne11);
    const int64_t nb11_f = nb11 / sizeof(float);
    const int64_t nb12_f = nb12 / sizeof(float);
    const int64_t s1     = dst->nb[1] / sizeof(float);
    const int64_t s2     = dst->nb[2] / sizeof(float);
    const int64_t ids_s1 = ids ? (ids->nb[1] / sizeof(int32_t)) : 0;

    static const bool enable_sb_small = []() {
        const char * e = getenv("GGML_Q_HFMA2_SB_SMALL");
        return !(e && e[0] == '0');
    }();
    const bool can_sb_small = (n_sb == 1) || (enable_sb_small && (n_sb == 2 || n_sb == 4));
    auto run_q6_ch = [&](int ch, float * out_ptr) -> bool {
        if (ch == 0) {
            if (!can_sb_small) return false;
            auto launch_q6_sb = [&](auto nsb_tag) {
                constexpr int NSB = decltype(nsb_tag)::value;
                constexpr int RPC = 8 / NSB;
                const int64_t m_blocks_sb = (ne01 + RPC - 1) / RPC;
                const dim3 grid_sb((unsigned int) m_blocks_sb, (unsigned int) n_slots, (unsigned int) n_tok);
                if (has_gate) {
                    q6k_gemv_sb1_hfma2_sm60<NSB, true><<<grid_sb, 64, 0, stream>>>(
                        (const uint8_t *) w_ptr, (const uint8_t *) g_ptr,
                        (const float *) src1->data, ids ? (const int32_t *) ids->data : nullptr,
                        out_ptr, (int) ne01, (int) ne02, (int) ne11,
                        (int64_t) nb02, nb11_f, nb12_f, s1, s2, ids_s1, glu_op, glu_limit);
                } else {
                    q6k_gemv_sb1_hfma2_sm60<NSB, false><<<grid_sb, 64, 0, stream>>>(
                        (const uint8_t *) w_ptr, nullptr,
                        (const float *) src1->data, ids ? (const int32_t *) ids->data : nullptr,
                        out_ptr, (int) ne01, (int) ne02, (int) ne11,
                        (int64_t) nb02, nb11_f, nb12_f, s1, s2, ids_s1, glu_op, glu_limit);
                }
            };
            if (n_sb == 1 && !has_gate && ne01 >= 16) {
                const int64_t m_blocks_r2 = (ne01 + 15) / 16;
                if (m_blocks_r2 * n_slots * n_tok >= 56) {
                    const dim3 grid_r2((unsigned int) m_blocks_r2, (unsigned int) n_slots, (unsigned int) n_tok);
                    q6k_gemv_sb1_r2_hfma2_sm60<<<grid_r2, 64, 0, stream>>>(
                        (const uint8_t *) w_ptr,
                        (const float *) src1->data, ids ? (const int32_t *) ids->data : nullptr,
                        out_ptr, (int) ne01, (int) ne02, (int) ne11,
                        (int64_t) nb02, nb11_f, nb12_f, s1, s2, ids_s1);
                    return true;
                }
            }
            if (n_sb == 1)      launch_q6_sb(std::integral_constant<int, 1>{});
            else if (n_sb == 2) launch_q6_sb(std::integral_constant<int, 2>{});
            else                launch_q6_sb(std::integral_constant<int, 4>{});
            return true;
        }
        ggml_cuda_pool_alloc<uint4>  yh_alloc(ctx.pool());
        ggml_cuda_pool_alloc<float2> yds_alloc(ctx.pool());
        const uint4  * yh_ptr  = nullptr;
        const float2 * yds_ptr = nullptr;
        q_get_or_pack_y16_sm60(ctx, src1, n_y_rows, n_b16, (int) ne11, nb11, nb12, yh_alloc, yds_alloc, yh_ptr, yds_ptr);

        const dim3 grid((unsigned int) m_blocks, (unsigned int) n_slots, (unsigned int) n_tok);
        if (has_gate) {
            q6k_gemv_n1_hfma2_sm60<2, true><<<grid, 64, 0, stream>>>(
                (const uint8_t *) w_ptr, (const uint8_t *) g_ptr,
                yh_ptr, yds_ptr, ids ? (const int32_t *) ids->data : nullptr,
                out_ptr, (int) ne01, n_sb, (int) ne02, (int) ne11,
                (int64_t) nb02, s1, s2, ids_s1, glu_op, glu_limit);
        } else {
            q6k_gemv_n1_hfma2_sm60<2, false><<<grid, 64, 0, stream>>>(
                (const uint8_t *) w_ptr, nullptr,
                yh_ptr, yds_ptr, ids ? (const int32_t *) ids->data : nullptr,
                out_ptr, (int) ne01, n_sb, (int) ne02, (int) ne11,
                (int64_t) nb02, s1, s2, ids_s1, glu_op, glu_limit);
        }
        return true;
    };

    const int def_ch = can_sb_small ? 0 : 1;
    int best_ch = def_ch;
    if (nv130_autotune::enabled() && can_sb_small) {
        const nv130_autotune::Key key{5, (int) src0->type, (int) ne01, (int) n_tok, (int) ne00,
                                      (has_gate ? 1 : 0) | ((int) n_slots << 1)};
        if (!nv130_autotune::Cache::instance().lookup(key, best_ch)) {
            ggml_cuda_pool_alloc<float> scratch(ctx.pool(), ggml_nelements(dst));
            best_ch = nv130_autotune::select_or_tune(key, 2, def_ch, stream, [&](int c) {
                return run_q6_ch(c, scratch.get());
            });
        }
    }
    return run_q6_ch(best_ch, (float *) dst->data);
}

#if NV130
template <bool FAST = true>
static __device__ __forceinline__ void qk_decode_hdr_sm60(
        uint4 hdr, int il, float & d, float & dmin, float & sc0, float & m0, float & sc1, float & m1) {
    const float2 dmf = __half22float2(*reinterpret_cast<const half2 *>(&hdr.x));
    d    = dmf.x;
    dmin = dmf.y;

    if constexpr (FAST) {
        const uint32_t s_lo  = hdr.y;
        const uint32_t m_lo  = hdr.z;
        const uint32_t sm_hi = hdr.w;
        uint32_t s_p, m_p;
        if (il < 2) {
            s_p = s_lo & 0x3F3F3F3Fu;
            m_p = m_lo & 0x3F3F3F3Fu;
        } else {
            s_p = no_lop3_or_and(s_lo >> 2, 0x30303030u, sm_hi & 0x0F0F0F0Fu);
            m_p = no_lop3_or_and(m_lo >> 2, 0x30303030u, (sm_hi >> 4) & 0x0F0F0F0Fu);
        }
        const int sh = (il & 1) << 4;
        const uint32_t sp = s_p >> sh;
        const uint32_t mp = m_p >> sh;
        sc0 = (float) (sp & 0xFFu);
        sc1 = (float) ((sp >> 8) & 0xFFu);
        m0  = (float) (mp & 0xFFu);
        m1  = (float) ((mp >> 8) & 0xFFu);
    } else {
        const int sh16 = (il & 1) << 4;
        const uint32_t sy = hdr.y >> sh16;
        const uint32_t sz = hdr.z >> sh16;
        const uint32_t sw = hdr.w >> sh16;
        const uint32_t hi = -static_cast<uint32_t>(il >> 1);
        const uint32_t lo = ~hi;
        sc0 = u2f_nocvt((lo & ( sy       & 63u)) | (hi & (( sw        & 0xFu) | ((sy >>  2) & 0x30u))));
        sc1 = u2f_nocvt((lo & ((sy >> 8) & 63u)) | (hi & (((sw >>  8) & 0xFu) | ((sy >> 10) & 0x30u))));
        m0  = u2f_nocvt((lo & ( sz       & 63u)) | (hi & (((sw >>  4) & 0xFu) | ((sz >>  2) & 0x30u))));
        m1  = u2f_nocvt((lo & ((sz >> 8) & 63u)) | (hi & (((sw >> 12) & 0xFu) | ((sz >> 10) & 0x30u))));
    }
}
#endif

// Specialized n_sb == 1 (ne00 == 256, e.g. TP-sharded MoE down_proj): 8 lanes/row -> 8 rows/CTA, 100% active lanes, in-CTA SMEM Y-pack (zero pack launch).
template <int N_SB, bool HAS_GATE, bool IS_Q4_K = false>
__launch_bounds__(64, 16)
static __global__ void q5k_gemv_sb1_hfma2_sm60(
        const uint8_t * __restrict__ W_ptr,
        const uint8_t * __restrict__ G_ptr,
        const float   * __restrict__ Y_ptr,
        const int32_t * __restrict__ ids_ptr,
        float         * __restrict__ D_ptr,
        int M, int stride_blk, int n_experts, int ne11,
        int64_t nb02, int64_t nb11_f, int64_t nb12_f,
        int64_t s1, int64_t s2, int64_t ids_s1,
        ggml_glu_op glu_op, float glu_limit) {
#if NV130
    constexpr int LANES_PER_ROW = 8 * N_SB;
    constexpr int ROWS_PER_CTA  = 64 / LANES_PER_ROW;
    const int sub_warp = threadIdx.x / LANES_PER_ROW;
    const int t_row    = threadIdx.x & (LANES_PER_ROW - 1);
    const int sb       = t_row >> 3;
    const int t8       = t_row & 7;
    const int row      = blockIdx.x * ROWS_PER_CTA + sub_warp;

    const int slot = blockIdx.y;
    const int tok  = blockIdx.z;
    float * D_exp = D_ptr + int64_t(slot) * s1 + int64_t(tok) * s2;
    int expert_id = 0;
    if (ids_ptr != nullptr) {
        expert_id = ids_ptr[slot + int64_t(tok) * ids_s1];
        if (expert_id < 0 || expert_id >= n_experts) {
            if (t_row == 0 && row < M) D_exp[row] = 0.0f;
            return;
        }
    }

    const int y_slot = (ne11 == 1) ? 0 : (slot < ne11 ? slot : (slot % ne11));
    __shared__ uint4  sYh[32 * N_SB];
    __shared__ float2 sYds[16 * N_SB];
    if (threadIdx.x < 16 * N_SB) {
        const float * yp = Y_ptr + int64_t(y_slot) * nb11_f + int64_t(tok) * nb12_f + (int64_t(threadIdx.x) << 4);
        const float4 f0 = __ldg(reinterpret_cast<const float4 *>(yp +  0));
        const float4 f1 = __ldg(reinterpret_cast<const float4 *>(yp +  4));
        const float4 f2 = __ldg(reinterpret_cast<const float4 *>(yp +  8));
        const float4 f3 = __ldg(reinterpret_cast<const float4 *>(yp + 12));
        const float amax0 = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w)));
        const float amax1 = fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w)));
        const float amax2 = fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f2.z), fabsf(f2.w)));
        const float amax3 = fmaxf(fmaxf(fabsf(f3.x), fabsf(f3.y)), fmaxf(fabsf(f3.z), fabsf(f3.w)));
        const float amax16 = fmaxf(fmaxf(amax0, amax1), fmaxf(amax2, amax3));
        const float inv = (amax16 > 1e-30f) ? __fdividef(32768.0f, amax16) : 0.0f;
        const float sum16 = ((f0.x + f0.y) + (f0.z + f0.w)) + ((f1.x + f1.y) + (f1.z + f1.w))
                          + ((f2.x + f2.y) + (f2.z + f2.w)) + ((f3.x + f3.y) + (f3.z + f3.w));
        uint4 u0, u1;
        half2 * h0 = reinterpret_cast<half2 *>(&u0);
        h0[0] = __float22half2_rn(make_float2(f0.x * inv, f0.z * inv));
        h0[1] = __float22half2_rn(make_float2(f0.y * inv, f0.w * inv));
        h0[2] = __float22half2_rn(make_float2(f1.x * inv, f1.z * inv));
        h0[3] = __float22half2_rn(make_float2(f1.y * inv, f1.w * inv));
        half2 * h1 = reinterpret_cast<half2 *>(&u1);
        h1[0] = __float22half2_rn(make_float2(f2.x * inv, f2.z * inv));
        h1[1] = __float22half2_rn(make_float2(f2.y * inv, f2.w * inv));
        h1[2] = __float22half2_rn(make_float2(f3.x * inv, f3.z * inv));
        h1[3] = __float22half2_rn(make_float2(f3.y * inv, f3.w * inv));
        sYh[threadIdx.x * 2 + 0] = u0;
        sYh[threadIdx.x * 2 + 1] = u1;
        sYds[threadIdx.x] = make_float2(amax16, sum16);
    }
    __syncthreads();
    if (row >= M) return;

    const int il          = t8 >> 1;
    const int half16      = t8 & 1;
    const int qs_byte_off = t8 << 4;
    const int qh_byte_off = half16 << 4;
    const int h_shift     = il << 1;

    const int b16_0 = (sb << 4) + (il << 2) + half16;
    const int b16_1 = b16_0 + 2;

    const uint4  y0_u0 = sYh[b16_0 * 2 + 0];
    const uint4  y0_u1 = sYh[b16_0 * 2 + 1];
    const float2 ds0   = sYds[b16_0];
    const uint4  y1_u0 = sYh[b16_1 * 2 + 0];
    const uint4  y1_u1 = sYh[b16_1 * 2 + 1];
    const float2 ds1   = sYds[b16_1];

    const half2 * yh0_0 = reinterpret_cast<const half2 *>(&y0_u0);
    const half2 * yh0_1 = reinterpret_cast<const half2 *>(&y0_u1);
    const half2 * yh1_0 = reinterpret_cast<const half2 *>(&y1_u0);
    const half2 * yh1_1 = reinterpret_cast<const half2 *>(&y1_u1);

    using blk_t = std::conditional_t<IS_Q4_K, block_q4_K, block_q5_K>;
    constexpr float y_scale = IS_Q4_K ? 8.0f : 16.0f;

    auto eval_blk = [&](const blk_t * blk) -> float {
        const uint4 hdr = __ldg(reinterpret_cast<const uint4 *>(blk));
        const uint4 qs4 = __ldg(reinterpret_cast<const uint4 *>(blk->qs + qs_byte_off));
        uint4 qh4 = {};
        if constexpr (!IS_Q4_K) {
            qh4 = __ldg(reinterpret_cast<const uint4 *>(blk->qh + qh_byte_off));
        }

        float d, dmin, sc0, m0, sc1, m1;
        qk_decode_hdr_sm60(hdr, il, d, dmin, sc0, m0, sc1, m1);

        auto unpack4 = [&](uint32_t qs_u, uint32_t qh_u, half2 & le, half2 & lo, half2 & he, half2 & ho) {
            if constexpr (IS_Q4_K) {
                no_int4x8_to_half2x4_sub_raw(qs_u, le, lo, he, ho);
            } else {
                no_uint5x8_q5k_to_half2x4_sub_raw(qs_u, qh_u >> h_shift, le, lo, he, ho);
            }
        };

        half2 le, lo, he, ho;
        unpack4(qs4.x, qh4.x, le, lo, he, ho);
        half2 h0 = __hfma2(lo, yh0_0[1], __hmul2(le, yh0_0[0]));
        half2 h1 = __hfma2(ho, yh1_0[1], __hmul2(he, yh1_0[0]));

        unpack4(qs4.y, qh4.y, le, lo, he, ho);
        h0 = __hfma2(le, yh0_0[2], h0);
        h1 = __hfma2(he, yh1_0[2], h1);
        h0 = __hfma2(lo, yh0_0[3], h0);
        h1 = __hfma2(ho, yh1_0[3], h1);

        unpack4(qs4.z, qh4.z, le, lo, he, ho);
        h0 = __hfma2(le, yh0_1[0], h0);
        h1 = __hfma2(he, yh1_1[0], h1);
        h0 = __hfma2(lo, yh0_1[1], h0);
        h1 = __hfma2(ho, yh1_1[1], h1);

        unpack4(qs4.w, qh4.w, le, lo, he, ho);
        h0 = __hfma2(le, yh0_1[2], h0);
        h1 = __hfma2(he, yh1_1[2], h1);
        h0 = __hfma2(lo, yh0_1[3], h0);
        h1 = __hfma2(ho, yh1_1[3], h1);

        const float2 dd = __half22float2(__hadd2(__lows2half2(h0, h1), __highs2half2(h0, h1)));
        return d * y_scale * (sc0 * ds0.x * dd.x + sc1 * ds1.x * dd.y) - dmin * (m0 * ds0.y + m1 * ds1.y);
    };

    const blk_t * W_blk = reinterpret_cast<const blk_t *>(W_ptr + int64_t(expert_id) * nb02) + int64_t(row) * stride_blk + sb;
    const float v = warp_reduce_sum<LANES_PER_ROW>(eval_blk(W_blk));
    float gv = 0.0f;
    if constexpr (HAS_GATE) {
        const blk_t * G_blk = reinterpret_cast<const blk_t *>(G_ptr + int64_t(expert_id) * nb02) + int64_t(row) * stride_blk + sb;
        gv = warp_reduce_sum<LANES_PER_ROW>(eval_blk(G_blk));
    }
    if (t_row == 0) {
        D_exp[row] = HAS_GATE ? q_hfma2_apply_glu(v, gv, glu_op, glu_limit) : v;
    }
#else
    GGML_UNUSED_VARS(W_ptr, G_ptr, Y_ptr, ids_ptr, D_ptr,
                     M, stride_blk, n_experts, ne11, nb02, nb11_f, nb12_f, s1, s2, ids_s1, glu_op, glu_limit);
#endif
}

// Higher-MLP n_sb == 1 Q5_K GEMV (128 thr, 16 sub-warps x 4 rows = 64 rows/CTA) on NV130:
// amortizes in-CTA Y-pack + barrier 8x and pipelines 2 rows in flight for HBM2 latency hiding.
__launch_bounds__(128)
static __global__ void q5k_gemv_sb1_r4_hfma2_sm60(
        const uint8_t * __restrict__ W_ptr,
        const float   * __restrict__ Y_ptr,
        const int32_t * __restrict__ ids_ptr,
        float         * __restrict__ D_ptr,
        int M, int stride_blk, int n_experts, int ne11,
        int64_t nb02, int64_t nb11_f, int64_t nb12_f,
        int64_t s1, int64_t s2, int64_t ids_s1) {
#if NV130
    constexpr int RPSW = 4;
    const int sub_warp = threadIdx.x >> 3;
    const int t8       = threadIdx.x & 7;
    const int row0     = blockIdx.x * 64 + sub_warp * RPSW;

    const int slot = blockIdx.y;
    const int tok  = blockIdx.z;
    float * D_exp = D_ptr + int64_t(slot) * s1 + int64_t(tok) * s2;
    int expert_id = 0;
    if (ids_ptr != nullptr) {
        expert_id = ids_ptr[slot + int64_t(tok) * ids_s1];
        if (expert_id < 0 || expert_id >= n_experts) {
            if (t8 == 0) {
                #pragma unroll
                for (int r = 0; r < RPSW; ++r) {
                    if (row0 + r < M) D_exp[row0 + r] = 0.0f;
                }
            }
            return;
        }
    }

    const int y_slot = (ne11 == 1) ? 0 : (slot < ne11 ? slot : (slot % ne11));
    __shared__ uint4  sYh[32];
    __shared__ float2 sYds[16];
    if (threadIdx.x < 16) {
        const float * yp = Y_ptr + int64_t(y_slot) * nb11_f + int64_t(tok) * nb12_f + (int64_t(threadIdx.x) << 4);
        const float4 f0 = __ldg(reinterpret_cast<const float4 *>(yp +  0));
        const float4 f1 = __ldg(reinterpret_cast<const float4 *>(yp +  4));
        const float4 f2 = __ldg(reinterpret_cast<const float4 *>(yp +  8));
        const float4 f3 = __ldg(reinterpret_cast<const float4 *>(yp + 12));
        const float amax0 = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w)));
        const float amax1 = fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w)));
        const float amax2 = fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f2.z), fabsf(f2.w)));
        const float amax3 = fmaxf(fmaxf(fabsf(f3.x), fabsf(f3.y)), fmaxf(fabsf(f3.z), fabsf(f3.w)));
        const float amax16 = fmaxf(fmaxf(amax0, amax1), fmaxf(amax2, amax3));
        const float num = (threadIdx.x & 2) ? 2048.0f : 32768.0f;
        const float inv = (amax16 > 1e-30f) ? __fdividef(num, amax16) : 0.0f;
        const float sum16 = ((f0.x + f0.y) + (f0.z + f0.w)) + ((f1.x + f1.y) + (f1.z + f1.w))
                          + ((f2.x + f2.y) + (f2.z + f2.w)) + ((f3.x + f3.y) + (f3.z + f3.w));
        uint4 u0, u1;
        half2 * h0 = reinterpret_cast<half2 *>(&u0);
        h0[0] = __float22half2_rn(make_float2(f0.x * inv, f0.z * inv));
        h0[1] = __float22half2_rn(make_float2(f0.y * inv, f0.w * inv));
        h0[2] = __float22half2_rn(make_float2(f1.x * inv, f1.z * inv));
        h0[3] = __float22half2_rn(make_float2(f1.y * inv, f1.w * inv));
        half2 * h1 = reinterpret_cast<half2 *>(&u1);
        h1[0] = __float22half2_rn(make_float2(f2.x * inv, f2.z * inv));
        h1[1] = __float22half2_rn(make_float2(f2.y * inv, f2.w * inv));
        h1[2] = __float22half2_rn(make_float2(f3.x * inv, f3.z * inv));
        h1[3] = __float22half2_rn(make_float2(f3.y * inv, f3.w * inv));
        sYh[threadIdx.x * 2 + 0] = u0;
        sYh[threadIdx.x * 2 + 1] = u1;
        sYds[threadIdx.x] = make_float2(amax16 * 512.0f, sum16);
    }
    __syncthreads();
    if (row0 >= M) return;

    const int il          = t8 >> 1;
    const int half16      = t8 & 1;
    const int qs_byte_off = t8 << 4;
    const int qh_byte_off = half16 << 4;
    const int h_shift     = il << 1;

    const int b16_0 = (il << 2) + half16;
    const int b16_1 = b16_0 + 2;

    const uint4  y0_u0 = sYh[b16_0 * 2 + 0];
    const uint4  y0_u1 = sYh[b16_0 * 2 + 1];
    const float2 ds0   = sYds[b16_0];
    const uint4  y1_u0 = sYh[b16_1 * 2 + 0];
    const uint4  y1_u1 = sYh[b16_1 * 2 + 1];
    const float2 ds1   = sYds[b16_1];

    const half2 * yh0_0 = reinterpret_cast<const half2 *>(&y0_u0);
    const half2 * yh0_1 = reinterpret_cast<const half2 *>(&y0_u1);
    const half2 * yh1_0 = reinterpret_cast<const half2 *>(&y1_u0);
    const half2 * yh1_1 = reinterpret_cast<const half2 *>(&y1_u1);

    const block_q5_K * W_exp = reinterpret_cast<const block_q5_K *>(W_ptr + int64_t(expert_id) * nb02);
    const block_q5_K * b0 = W_exp + int64_t(min(row0, M - 1)) * stride_blk;
    uint4 h_c = __ldg(reinterpret_cast<const uint4 *>(b0));
    uint4 q_c = __ldg(reinterpret_cast<const uint4 *>(b0->qs + qs_byte_off));
    uint4 g_c = __ldg(reinterpret_cast<const uint4 *>(b0->qh + qh_byte_off));

    #pragma unroll
    for (int r = 0; r < RPSW; ++r) {
        uint4 h_n, q_n, g_n;
        if (r + 1 < RPSW) {
            const block_q5_K * bn = W_exp + int64_t(min(row0 + r + 1, M - 1)) * stride_blk;
            h_n = __ldg(reinterpret_cast<const uint4 *>(bn));
            q_n = __ldg(reinterpret_cast<const uint4 *>(bn->qs + qs_byte_off));
            g_n = __ldg(reinterpret_cast<const uint4 *>(bn->qh + qh_byte_off));
        }

        float d, dmin, sc0, m0, sc1, m1;
        qk_decode_hdr_sm60(h_c, il, d, dmin, sc0, m0, sc1, m1);

        half2 le, lo, he, ho;
        no_uint5x8_q5k_to_half2x4_sub_v1_raw(q_c.x, g_c.x >> h_shift, le, lo, he, ho);
        half2 h0 = __hfma2(lo, yh0_0[1], __hmul2(le, yh0_0[0]));
        half2 h1 = __hfma2(ho, yh1_0[1], __hmul2(he, yh1_0[0]));

        no_uint5x8_q5k_to_half2x4_sub_v1_raw(q_c.y, g_c.y >> h_shift, le, lo, he, ho);
        h0 = __hfma2(le, yh0_0[2], h0);
        h1 = __hfma2(he, yh1_0[2], h1);
        h0 = __hfma2(lo, yh0_0[3], h0);
        h1 = __hfma2(ho, yh1_0[3], h1);

        no_uint5x8_q5k_to_half2x4_sub_v1_raw(q_c.z, g_c.z >> h_shift, le, lo, he, ho);
        h0 = __hfma2(le, yh0_1[0], h0);
        h1 = __hfma2(he, yh1_1[0], h1);
        h0 = __hfma2(lo, yh0_1[1], h0);
        h1 = __hfma2(ho, yh1_1[1], h1);

        no_uint5x8_q5k_to_half2x4_sub_v1_raw(q_c.w, g_c.w >> h_shift, le, lo, he, ho);
        h0 = __hfma2(le, yh0_1[2], h0);
        h1 = __hfma2(he, yh1_1[2], h1);
        h0 = __hfma2(lo, yh0_1[3], h0);
        h1 = __hfma2(ho, yh1_1[3], h1);

        const float2 dd = __half22float2(__hadd2(__lows2half2(h0, h1), __highs2half2(h0, h1)));
        const float v = warp_reduce_sum<8>(d * (sc0 * ds0.x * dd.x + sc1 * ds1.x * dd.y) - dmin * (m0 * ds0.y + m1 * ds1.y));
        if (t8 == 0 && row0 + r < M) {
            D_exp[row0 + r] = v;
        }
        h_c = h_n; q_c = q_n; g_c = g_n;
    }
#else
    GGML_UNUSED_VARS(W_ptr, Y_ptr, ids_ptr, D_ptr,
                     M, stride_blk, n_experts, ne11, nb02, nb11_f, nb12_f, s1, s2, ids_s1);
#endif
}

// Lean N=1 Q4_K/Q5_K HFMA2 GEMV on NV130: pre-packed Y16, 8 lanes/sb, 128-bit LDGs, fuses gate+up+GLU.
template <int ROWS_PER_WARP, bool HAS_GATE, bool IS_Q4_K = false>
__launch_bounds__(64, 12)
static __global__ void q5k_gemv_n1_hfma2_sm60(
        const uint8_t * __restrict__ W_ptr,
        const uint8_t * __restrict__ G_ptr,
        const uint4   * __restrict__ Yh_ptr,
        const float2  * __restrict__ Yds_ptr,
        const int32_t * __restrict__ ids_ptr,
        float         * __restrict__ D_ptr,
        int M, int n_sb, int stride_blk, int n_experts, int ne11,
        int64_t nb02, int64_t s1, int64_t s2, int64_t ids_s1,
        ggml_glu_op glu_op, float glu_limit) {
#if NV130
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int row0    = (blockIdx.x * 2 + warp_id) * ROWS_PER_WARP;
    if (row0 >= M) return;

    const int slot = blockIdx.y;
    const int tok  = blockIdx.z;
    float * D_exp = D_ptr + int64_t(slot) * s1 + int64_t(tok) * s2;
    int expert_id = 0;
    if (ids_ptr != nullptr) {
        expert_id = ids_ptr[slot + int64_t(tok) * ids_s1];
        if (expert_id < 0 || expert_id >= n_experts) {
            if (lane_id == 0) {
                #pragma unroll
                for (int r = 0; r < ROWS_PER_WARP; ++r) {
                    if (row0 + r < M) D_exp[row0 + r] = 0.0f;
                }
            }
            return;
        }
    }

    const int y_slot = (ne11 == 1)
        ? 0
        : (slot < ne11 ? slot : (slot % ne11));
    const int y_row = tok * ne11 + y_slot;
    const int n_b16 = n_sb << 4;

    using blk_t = std::conditional_t<IS_Q4_K, block_q4_K, block_q5_K>;

    const blk_t * W_exp = reinterpret_cast<const blk_t *>(W_ptr + int64_t(expert_id) * nb02);
    const uintptr_t g_diff = HAS_GATE
        ? (reinterpret_cast<uintptr_t>(G_ptr + int64_t(expert_id) * nb02) - reinterpret_cast<uintptr_t>(W_exp))
        : 0;

    const int sb_in_warp  = lane_id >> 3;
    const int t8          = lane_id & 7;
    const int il          = t8 >> 1;
    const int half16      = t8 & 1;
    const int qs_byte_off = t8 << 4;
    const int qh_byte_off = half16 << 4;
    const int h_shift     = il << 1;

    const int b16_0 = (sb_in_warp << 4) + (il << 2) + half16;
    const uint4  * Yh_p  = Yh_ptr  + (int64_t(y_row) * n_b16 + b16_0) * 2;
    const float2 * Yds_p = Yds_ptr +  int64_t(y_row) * n_b16 + b16_0;

    const blk_t * w_ptr_r[ROWS_PER_WARP];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        w_ptr_r[r] = W_exp + int64_t(min(row0 + r, M - 1)) * stride_blk + sb_in_warp;
    }

    float acc[ROWS_PER_WARP]   = {0.0f};
    float acc_g[ROWS_PER_WARP] = {0.0f};

    for (int sb = sb_in_warp; sb < n_sb; sb += 4) {
        const uint4  y0_u0 = __ldg(Yh_p + 0);
        const uint4  y0_u1 = __ldg(Yh_p + 1);
        const float2 ds0   = __ldg(Yds_p + 0);

        const uint4  y1_u0 = __ldg(Yh_p + 4);
        const uint4  y1_u1 = __ldg(Yh_p + 5);
        const float2 ds1   = __ldg(Yds_p + 2);

        Yh_p  += 128;
        Yds_p += 64;

        const half2 * yh0_0 = reinterpret_cast<const half2 *>(&y0_u0);
        const half2 * yh0_1 = reinterpret_cast<const half2 *>(&y0_u1);
        const half2 * yh1_0 = reinterpret_cast<const half2 *>(&y1_u0);
        const half2 * yh1_1 = reinterpret_cast<const half2 *>(&y1_u1);

        uint4 w_hdr[ROWS_PER_WARP], w_qs4[ROWS_PER_WARP], w_qh4[ROWS_PER_WARP];
        uint4 g_hdr[ROWS_PER_WARP], g_qs4[ROWS_PER_WARP], g_qh4[ROWS_PER_WARP];

        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            const blk_t * blk = w_ptr_r[r];
            w_hdr[r] = __ldg(reinterpret_cast<const uint4 *>(blk));
            w_qs4[r] = __ldg(reinterpret_cast<const uint4 *>(blk->qs + qs_byte_off));
            if constexpr (!IS_Q4_K) {
                w_qh4[r] = __ldg(reinterpret_cast<const uint4 *>(blk->qh + qh_byte_off));
            }
            if constexpr (HAS_GATE) {
                const blk_t * gblk = reinterpret_cast<const blk_t *>(reinterpret_cast<uintptr_t>(blk) + g_diff);
                g_hdr[r] = __ldg(reinterpret_cast<const uint4 *>(gblk));
                g_qs4[r] = __ldg(reinterpret_cast<const uint4 *>(gblk->qs + qs_byte_off));
                if constexpr (!IS_Q4_K) {
                    g_qh4[r] = __ldg(reinterpret_cast<const uint4 *>(gblk->qh + qh_byte_off));
                }
            }
            w_ptr_r[r] = blk + 4;
        }

        auto unpack4 = [&](uint32_t qs_u, uint32_t qh_u, half2 & le, half2 & lo, half2 & he, half2 & ho) {
            if constexpr (IS_Q4_K) {
                no_int4x8_to_half2x4_sub_v1_raw(qs_u, le, lo, he, ho);
            } else {
                no_uint5x8_q5k_to_half2x4_sub_v1_raw(qs_u, qh_u >> h_shift, le, lo, he, ho);
            }
        };

        auto eval_loaded = [&](uint4 hdr, uint4 qs4, uint4 qh4, float & dst_acc) {
            float d, dmin, sc0, m0, sc1, m1;
            qk_decode_hdr_sm60(hdr, il, d, dmin, sc0, m0, sc1, m1);

            half2 le, lo, he, ho;
            unpack4(qs4.x, qh4.x, le, lo, he, ho);
            half2 h0 = __hfma2(lo, yh0_0[1], __hmul2(le, yh0_0[0]));
            half2 h1 = __hfma2(ho, yh1_0[1], __hmul2(he, yh1_0[0]));

            unpack4(qs4.y, qh4.y, le, lo, he, ho);
            h0 = __hfma2(le, yh0_0[2], h0);
            h1 = __hfma2(he, yh1_0[2], h1);
            h0 = __hfma2(lo, yh0_0[3], h0);
            h1 = __hfma2(ho, yh1_0[3], h1);

            unpack4(qs4.z, qh4.z, le, lo, he, ho);
            h0 = __hfma2(le, yh0_1[0], h0);
            h1 = __hfma2(he, yh1_1[0], h1);
            h0 = __hfma2(lo, yh0_1[1], h0);
            h1 = __hfma2(ho, yh1_1[1], h1);

            unpack4(qs4.w, qh4.w, le, lo, he, ho);
            h0 = __hfma2(le, yh0_1[2], h0);
            h1 = __hfma2(he, yh1_1[2], h1);
            h0 = __hfma2(lo, yh0_1[3], h0);
            h1 = __hfma2(ho, yh1_1[3], h1);

            const float2 dd = __half22float2(__hadd2(__lows2half2(h0, h1), __highs2half2(h0, h1)));
            // sub_v1 scales: le/lo at 2^-24 (x512 with Y*32768), he/ho at 2^-20 (x32 with Y*32768).
            dst_acc += d * (sc0 * ds0.x * (dd.x * 512.0f) + sc1 * ds1.x * (dd.y * 32.0f)) - dmin * (m0 * ds0.y + m1 * ds1.y);
        };

        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            eval_loaded(w_hdr[r], w_qs4[r], w_qh4[r], acc[r]);
            if constexpr (HAS_GATE) {
                eval_loaded(g_hdr[r], g_qs4[r], g_qh4[r], acc_g[r]);
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        const float v  = warp_reduce_sum<32>(acc[r]);
        const float gv = HAS_GATE ? warp_reduce_sum<32>(acc_g[r]) : 0.0f;
        if (lane_id == 0 && row0 + r < M) {
            D_exp[row0 + r] = HAS_GATE ? q_hfma2_apply_glu(v, gv, glu_op, glu_limit) : v;
        }
    }
#else
    GGML_UNUSED_VARS(W_ptr, G_ptr, Yh_ptr, Yds_ptr, ids_ptr, D_ptr,
                     M, n_sb, stride_blk, n_experts, ne11, nb02, s1, s2, ids_s1, glu_op, glu_limit);
#endif
}

template <int BN, bool HAS_GATE, bool IS_Q4_K, bool FAST_SWIGLU = false>
__launch_bounds__(128, BN >= 5 ? 3 : 4)
static __global__ void q5k_gemm_small_n_hfma2_sm60(
        const uint8_t * __restrict__ W_ptr,
        const uint8_t * __restrict__ G_ptr,
        const uint4   * __restrict__ Yh_ptr,
        const float2  * __restrict__ Yds_ptr,
        float         * __restrict__ D_ptr,
        int M, int n_sb, int stride_blk, int64_t s1,
        ggml_glu_op glu_op, float glu_limit) {
#if NV130
    constexpr int ROWS = HAS_GATE ? 1 : 2;
    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int row0    = (blockIdx.x * 4 + warp_id) * ROWS;

    using blk_t = std::conditional_t<IS_Q4_K, block_q4_K, block_q5_K>;
    constexpr bool  USE_V1  = (BN <= 6);
    constexpr float y_scale = IS_Q4_K ? 8.0f : 16.0f;

    const blk_t * W_exp = reinterpret_cast<const blk_t *>(W_ptr);
    const uintptr_t g_diff = HAS_GATE
        ? (reinterpret_cast<uintptr_t>(G_ptr) - reinterpret_cast<uintptr_t>(W_exp))
        : 0;

    const int n_b16       = n_sb << 4;
    const int64_t yh_str  = int64_t(n_b16) * 2;
    const int64_t yds_str = int64_t(n_b16);

    const int sb_in_warp  = lane_id >> 3;
    const int t8          = lane_id & 7;
    const int il          = t8 >> 1;
    const int half16      = t8 & 1;
    const int qs_byte_off = t8 << 4;
    const int qh_byte_off = half16 << 4;
    const int h_shift     = il << 1;

    __shared__ uint4  sYh[BN][128];
    __shared__ float2 sYds[BN][64];

    const blk_t * w_ptr_r[ROWS];
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        w_ptr_r[r] = W_exp + int64_t(min(row0 + r, M - 1)) * stride_blk + sb_in_warp;
    }

    float acc[ROWS][BN]   = {};
    float acc_g[ROWS][BN] = {};

    const int b16_loc0 = (sb_in_warp << 4) + (il << 2) + half16;
    const int b16_loc1 = b16_loc0 + 2;

    for (int sb0 = 0; sb0 < n_sb; sb0 += 4) {
        const int b16_base = sb0 << 4;
        const int b16_rem  = min(64, n_b16 - b16_base);
        #pragma unroll
        for (int c = 0; c < BN; ++c) {
            if (tid < b16_rem * 2) {
                sYh[c][tid] = __ldg(&Yh_ptr[c * yh_str + b16_base * 2 + tid]);
            }
            if (tid < b16_rem) {
                sYds[c][tid] = __ldg(&Yds_ptr[c * yds_str + b16_base + tid]);
            }
        }
        __syncthreads();

        const int sb = sb0 + sb_in_warp;
        if (sb < n_sb && row0 < M) {
            auto eval_blk = [&](const blk_t * blk, float * dst_acc) {
                const uint4 hdr = __ldg(reinterpret_cast<const uint4 *>(blk));
                const uint4 qs4 = __ldg(reinterpret_cast<const uint4 *>(blk->qs + qs_byte_off));
                uint4 qh4 = {};
                if constexpr (!IS_Q4_K) {
                    qh4 = __ldg(reinterpret_cast<const uint4 *>(blk->qh + qh_byte_off));
                }
                float d, dmin, sc0, m0, sc1, m1;
                qk_decode_hdr_sm60<USE_V1>(hdr, il, d, dmin, sc0, m0, sc1, m1);

                half2 h0[BN], h1[BN];
                const uint32_t qss[4] = {qs4.x, qs4.y, qs4.z, qs4.w};
                const uint32_t qhs[4] = {qh4.x, qh4.y, qh4.z, qh4.w};
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    half2 le, lo, he, ho;
                    if constexpr (IS_Q4_K) {
                        if constexpr (USE_V1) no_int4x8_to_half2x4_sub_v1_raw(qss[w], le, lo, he, ho);
                        else                  no_int4x8_to_half2x4_sub_raw(qss[w], le, lo, he, ho);
                    } else {
                        if constexpr (USE_V1) no_uint5x8_q5k_to_half2x4_sub_v1_raw(qss[w], qhs[w] >> h_shift, le, lo, he, ho);
                        else                  no_uint5x8_q5k_to_half2x4_sub_raw(qss[w], qhs[w] >> h_shift, le, lo, he, ho);
                    }
                    #pragma unroll
                    for (int c = 0; c < BN; ++c) {
                        const uint2 * sy2 = reinterpret_cast<const uint2 *>(sYh[c]);
                        const uint2 y0 = sy2[b16_loc0 * 4 + w];
                        const uint2 y1 = sy2[b16_loc1 * 4 + w];
                        const half2 y0_ev = *reinterpret_cast<const half2 *>(&y0.x);
                        const half2 y0_od = *reinterpret_cast<const half2 *>(&y0.y);
                        const half2 y1_ev = *reinterpret_cast<const half2 *>(&y1.x);
                        const half2 y1_od = *reinterpret_cast<const half2 *>(&y1.y);
                        if (w == 0) {
                            h0[c] = __hfma2(lo, y0_od, __hmul2(le, y0_ev));
                            h1[c] = __hfma2(ho, y1_od, __hmul2(he, y1_ev));
                        } else {
                            h0[c] = __hfma2(lo, y0_od, __hfma2(le, y0_ev, h0[c]));
                            h1[c] = __hfma2(ho, y1_od, __hfma2(he, y1_ev, h1[c]));
                        }
                    }
                }
                #pragma unroll
                for (int c = 0; c < BN; ++c) {
                    const float2 ds0 = sYds[c][b16_loc0];
                    const float2 ds1 = sYds[c][b16_loc1];
                    const float2 dd  = __half22float2(__hadd2(__lows2half2(h0[c], h1[c]), __highs2half2(h0[c], h1[c])));
                    if constexpr (USE_V1) {
                        dst_acc[c] += d * (sc0 * ds0.x * (dd.x * 512.0f) + sc1 * ds1.x * (dd.y * 32.0f)) - dmin * (m0 * ds0.y + m1 * ds1.y);
                    } else {
                        dst_acc[c] += d * y_scale * (sc0 * ds0.x * dd.x + sc1 * ds1.x * dd.y) - dmin * (m0 * ds0.y + m1 * ds1.y);
                    }
                }
            };

            #pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                const blk_t * blk = w_ptr_r[r];
                eval_blk(blk, acc[r]);
                if constexpr (HAS_GATE) {
                    eval_blk(reinterpret_cast<const blk_t *>(reinterpret_cast<uintptr_t>(blk) + g_diff), acc_g[r]);
                }
                w_ptr_r[r] = blk + 4;
            }
        }
        __syncthreads();
    }

    if (row0 >= M) return;
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        if (row0 + r < M) {
            #pragma unroll
            for (int c = 0; c < BN; ++c) {
                const float v  = warp_reduce_sum<32>(acc[r][c]);
                const float gv = HAS_GATE ? warp_reduce_sum<32>(acc_g[r][c]) : 0.0f;
                if (lane_id == 0) {
                    D_ptr[int64_t(c) * s1 + row0 + r] = HAS_GATE ? q_hfma2_apply_glu_t<FAST_SWIGLU>(v, gv, glu_op, glu_limit) : v;
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(W_ptr, G_ptr, Yh_ptr, Yds_ptr, D_ptr, M, n_sb, stride_blk, s1, glu_op, glu_limit);
#endif
}

static bool qk_try_gemm_small_n_sm60(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const ggml_tensor * gate, ggml_glu_op glu_op, float glu_limit) {
    const bool is_q4k = (src0->type == GGML_TYPE_Q4_K);
    const bool is_q5k = (src0->type == GGML_TYPE_Q5_K);
    if (!nv_opt_qk_hfma2() || (!is_q4k && !is_q5k)) {
        return false;
    }
    const bool has_gate = gate != nullptr;
    GGML_TENSOR_BINARY_OP_LOCALS;
    const size_t blk_sz = is_q4k ? sizeof(block_q4_K) : sizeof(block_q5_K);
    if (ne11 < 2 || ne11 > 8 || ne00 <= 0 || (ne00 % 256) != 0 || ne01 <= 0) {
        return false;
    }
    if (!ggml_cuda_is_aligned(src0, 16) || (nb01 % blk_sz) != 0) {
        return false;
    }
    if (has_gate) {
        if (gate->type != src0->type || !ggml_are_same_shape(gate, src0) ||
                !ggml_are_same_stride(gate, src0) || !ggml_cuda_is_aligned(gate, 16)) {
            return false;
        }
    }

    const int bn = (int) ne11;
    const int rows = has_gate ? 1 : 2;
    const int64_t m_blocks = (ne01 + 4 * rows - 1) / (4 * rows);
    if (m_blocks <= 0 || m_blocks > 65535) return false;

    cudaStream_t stream  = ctx.stream();
    const int n_sb       = (int) (ne00 >> 8);
    const int n_b16      = n_sb << 4;
    const int stride_blk = (int) (nb01 / blk_sz);
    const int64_t s1     = dst->nb[1] / sizeof(float);

    ggml_cuda_pool_alloc<uint4>  yh_alloc(ctx.pool());
    ggml_cuda_pool_alloc<float2> yds_alloc(ctx.pool());
    const uint4  * yh_ptr  = nullptr;
    const float2 * yds_ptr = nullptr;
    q_get_or_pack_y16_sm60(ctx, src1, bn, n_b16, bn, nb11, 0, yh_alloc, yds_alloc, yh_ptr, yds_ptr);

    const dim3 grid((unsigned int) m_blocks, 1, 1);
    auto launch_bn = [&](auto bn_tag, auto q4k_tag) {
        constexpr int  BN      = decltype(bn_tag)::value;
        constexpr bool IS_Q4_K = decltype(q4k_tag)::value;
        if (has_gate) {
            if (glu_op == GGML_GLU_OP_SWIGLU) {
                q5k_gemm_small_n_hfma2_sm60<BN, true, IS_Q4_K, true><<<grid, 128, 0, stream>>>(
                    (const uint8_t *) src0->data, (const uint8_t *) gate->data, yh_ptr, yds_ptr,
                    (float *) dst->data, (int) ne01, n_sb, stride_blk, s1, glu_op, glu_limit);
            } else {
                q5k_gemm_small_n_hfma2_sm60<BN, true, IS_Q4_K, false><<<grid, 128, 0, stream>>>(
                    (const uint8_t *) src0->data, (const uint8_t *) gate->data, yh_ptr, yds_ptr,
                    (float *) dst->data, (int) ne01, n_sb, stride_blk, s1, glu_op, glu_limit);
            }
        } else {
            q5k_gemm_small_n_hfma2_sm60<BN, false, IS_Q4_K, false><<<grid, 128, 0, stream>>>(
                (const uint8_t *) src0->data, nullptr, yh_ptr, yds_ptr,
                (float *) dst->data, (int) ne01, n_sb, stride_blk, s1, glu_op, glu_limit);
        }
    };
    auto dispatch_bn = [&](auto q4k_tag) {
        switch (bn) {
            case 2: launch_bn(std::integral_constant<int, 2>{}, q4k_tag); break;
            case 3: launch_bn(std::integral_constant<int, 3>{}, q4k_tag); break;
            case 4: launch_bn(std::integral_constant<int, 4>{}, q4k_tag); break;
            case 5: launch_bn(std::integral_constant<int, 5>{}, q4k_tag); break;
            case 6: launch_bn(std::integral_constant<int, 6>{}, q4k_tag); break;
            case 7: launch_bn(std::integral_constant<int, 7>{}, q4k_tag); break;
            case 8: launch_bn(std::integral_constant<int, 8>{}, q4k_tag); break;
            default: break;
        }
    };
    if (is_q4k) dispatch_bn(std::true_type{});
    else        dispatch_bn(std::false_type{});
    return true;
}

static bool qk_try_gemv_n1_sm60(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_tensor * gate, ggml_glu_op glu_op, float glu_limit) {
    const bool is_q4k = (src0->type == GGML_TYPE_Q4_K);
    const bool is_q5k = (src0->type == GGML_TYPE_Q5_K);
    if (!nv_opt_qk_hfma2() || (!is_q4k && !is_q5k)) {
        return false;
    }
    const bool has_gate = gate != nullptr;
    GGML_TENSOR_BINARY_OP_LOCALS;
    const size_t blk_sz = is_q4k ? sizeof(block_q4_K) : sizeof(block_q5_K);
    if (ne00 <= 0 || (ne00 % 256) != 0 || ne01 <= 0) {
        return false;
    }
    if (!ggml_cuda_is_aligned(src0, 16) || (nb01 % blk_sz) != 0 || (nb02 % 16) != 0) {
        return false;
    }
    if (has_gate) {
        if (gate->type != src0->type || !ggml_are_same_shape(gate, src0) ||
                !ggml_are_same_stride(gate, src0) || !ggml_cuda_is_aligned(gate, 16)) {
            return false;
        }
    }

    const int n_sb         = (int) (ne00 >> 8);
    const int64_t n_slots  = ids ? ids->ne[0] : ne11;
    const int64_t n_tok    = ids ? dst->ne[2] : ne12;
    static const bool enable_sb_small = []() {
        const char * e = getenv("GGML_Q_HFMA2_SB_SMALL");
        return !(e && e[0] == '0');
    }();
    const bool can_sb_small = (n_sb == 1) || (enable_sb_small && (n_sb == 2 || n_sb == 4));
    const int n_b16      = n_sb << 4;
    const int n_y_rows   = (int) (n_tok * ne11);
    const int stride_blk = (int) (nb01 / blk_sz);
    const int64_t nb11_f = nb11 / sizeof(float);
    const int64_t nb12_f = nb12 / sizeof(float);
    const int64_t s1     = dst->nb[1] / sizeof(float);
    const int64_t s2     = dst->nb[2] / sizeof(float);
    const int64_t ids_s1 = ids ? (ids->nb[1] / sizeof(int32_t)) : 0;
    if (n_slots <= 0 || n_slots > 65535 || n_tok <= 0 || n_tok > 65535) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    auto run_choice = [&](int ch, float * out_ptr) -> bool {
        if (ch == 0) {
            if (!can_sb_small) return false;
            static const bool opt_sb1_r4 = nv_opt_global() && nv_env_enabled("NV_OPT_Q5K_SB1_R4");
            if (opt_sb1_r4 && n_sb == 1 && !has_gate && !is_q4k && ne01 >= 64) {
                const int64_t m_blocks_r4 = (ne01 + 63) / 64;
                if (m_blocks_r4 > 0 && m_blocks_r4 <= 65535 && m_blocks_r4 * n_slots * n_tok >= 56) {
                    const dim3 grid_r4((unsigned int) m_blocks_r4, (unsigned int) n_slots, (unsigned int) n_tok);
                    q5k_gemv_sb1_r4_hfma2_sm60<<<grid_r4, 128, 0, stream>>>(
                        (const uint8_t *) src0->data,
                        (const float *) src1->data, ids ? (const int32_t *) ids->data : nullptr,
                        out_ptr, (int) ne01, stride_blk, (int) ne02, (int) ne11,
                        (int64_t) nb02, nb11_f, nb12_f, s1, s2, ids_s1);
                    return true;
                }
            }
            const int rows_per_cta = 8 / n_sb;
            const int64_t m_blocks = (ne01 + rows_per_cta - 1) / rows_per_cta;
            if (m_blocks <= 0 || m_blocks > 65535) return false;
            const dim3 grid((unsigned int) m_blocks, (unsigned int) n_slots, (unsigned int) n_tok);
            auto launch_sb = [&](auto nsb_tag, auto is_q4k_tag) {
                constexpr int  NSB     = decltype(nsb_tag)::value;
                constexpr bool IS_Q4_K = decltype(is_q4k_tag)::value;
                if (has_gate) {
                    q5k_gemv_sb1_hfma2_sm60<NSB, true, IS_Q4_K><<<grid, 64, 0, stream>>>(
                        (const uint8_t *) src0->data, (const uint8_t *) gate->data,
                        (const float *) src1->data, ids ? (const int32_t *) ids->data : nullptr,
                        out_ptr, (int) ne01, stride_blk, (int) ne02, (int) ne11,
                        (int64_t) nb02, nb11_f, nb12_f, s1, s2, ids_s1, glu_op, glu_limit);
                } else {
                    q5k_gemv_sb1_hfma2_sm60<NSB, false, IS_Q4_K><<<grid, 64, 0, stream>>>(
                        (const uint8_t *) src0->data, nullptr,
                        (const float *) src1->data, ids ? (const int32_t *) ids->data : nullptr,
                        out_ptr, (int) ne01, stride_blk, (int) ne02, (int) ne11,
                        (int64_t) nb02, nb11_f, nb12_f, s1, s2, ids_s1, glu_op, glu_limit);
                }
            };
            auto dispatch_nsb = [&](auto is_q4k_tag) {
                if (n_sb == 1)      launch_sb(std::integral_constant<int, 1>{}, is_q4k_tag);
                else if (n_sb == 2) launch_sb(std::integral_constant<int, 2>{}, is_q4k_tag);
                else                launch_sb(std::integral_constant<int, 4>{}, is_q4k_tag);
            };
            if (is_q4k) dispatch_nsb(std::integral_constant<bool, true>{});
            else        dispatch_nsb(std::integral_constant<bool, false>{});
            return true;
        }
        const int rpw = (ch == 1) ? 4 : 2;
        if (has_gate && rpw == 4) return false;
        const int64_t m_blocks = (ne01 + 2 * rpw - 1) / (2 * rpw);
        if (m_blocks <= 0 || m_blocks > 65535) return false;
        const dim3 grid((unsigned int) m_blocks, (unsigned int) n_slots, (unsigned int) n_tok);
        ggml_cuda_pool_alloc<uint4>  yh_alloc(ctx.pool());
        ggml_cuda_pool_alloc<float2> yds_alloc(ctx.pool());
        const uint4  * yh_ptr  = nullptr;
        const float2 * yds_ptr = nullptr;
        q_get_or_pack_y16_sm60(ctx, src1, n_y_rows, n_b16, (int) ne11, nb11, nb12, yh_alloc, yds_alloc, yh_ptr, yds_ptr);
        auto launch_gemv = [&](auto is_q4k_tag) {
            constexpr bool IS_Q4_K = decltype(is_q4k_tag)::value;
            if (has_gate) {
                q5k_gemv_n1_hfma2_sm60<2, true, IS_Q4_K><<<grid, 64, 0, stream>>>(
                    (const uint8_t *) src0->data, (const uint8_t *) gate->data,
                    yh_ptr, yds_ptr, ids ? (const int32_t *) ids->data : nullptr,
                    out_ptr, (int) ne01, n_sb, stride_blk, (int) ne02, (int) ne11,
                    (int64_t) nb02, s1, s2, ids_s1, glu_op, glu_limit);
            } else if (rpw == 4) {
                q5k_gemv_n1_hfma2_sm60<4, false, IS_Q4_K><<<grid, 64, 0, stream>>>(
                    (const uint8_t *) src0->data, nullptr,
                    yh_ptr, yds_ptr, ids ? (const int32_t *) ids->data : nullptr,
                    out_ptr, (int) ne01, n_sb, stride_blk, (int) ne02, (int) ne11,
                    (int64_t) nb02, s1, s2, ids_s1, glu_op, glu_limit);
            } else {
                q5k_gemv_n1_hfma2_sm60<2, false, IS_Q4_K><<<grid, 64, 0, stream>>>(
                    (const uint8_t *) src0->data, nullptr,
                    yh_ptr, yds_ptr, ids ? (const int32_t *) ids->data : nullptr,
                    out_ptr, (int) ne01, n_sb, stride_blk, (int) ne02, (int) ne11,
                    (int64_t) nb02, s1, s2, ids_s1, glu_op, glu_limit);
            }
        };
        if (is_q4k) launch_gemv(std::integral_constant<bool, true>{});
        else        launch_gemv(std::integral_constant<bool, false>{});
        return true;
    };

    const int def_ch = can_sb_small ? 0 : ((!has_gate && ne01 >= 1024) ? 1 : 2);
    int best_ch = def_ch;
    if (nv130_autotune::enabled()) {
        const nv130_autotune::Key key{3, (int) src0->type, (int) ne01, (int) n_tok, (int) ne00,
                                      (has_gate ? 1 : 0) | ((int) n_slots << 1)};
        if (!nv130_autotune::Cache::instance().lookup(key, best_ch)) {
            ggml_cuda_pool_alloc<float> scratch(ctx.pool(), ggml_nelements(dst));
            best_ch = nv130_autotune::select_or_tune(key, 3, def_ch, stream, [&](int c) {
                return run_choice(c, scratch.get());
            });
        }
    }
    return run_choice(best_ch, (float *) dst->data);
}

// ---------------------------------------------------------------------------
// Dedicated N=1..8 IQ4_XS / IQ4_NL Subnormal-HFMA2 GEMV (MUL_MAT_ID & MUL_MAT)
// Uses q_hfma2_iq4nl_lut_u32 (+128 biased u8 -> subnormal FP16 * 2^-22).
// ---------------------------------------------------------------------------
#if NV130
template <bool IS_IQ4_XS>
static __device__ __forceinline__ float iq4_eval_b32_sm60(
        const uint8_t * __restrict__ row_ptr, int b32,
        const half2 * yh0_0, const half2 * yh0_1, const float2 ds0,
        const half2 * yh1_0, const half2 * yh1_1, const float2 ds1) {
    uint32_t q0, q1, q2, q3;
    float dl;
    if constexpr (IS_IQ4_XS) {
        const int sb = b32 >> 3;
        const int ib = b32 & 7;
        const block_iq4_xs * blk = reinterpret_cast<const block_iq4_xs *>(row_ptr) + sb;
        // block_iq4_xs is 136 B (8-byte aligned); coalesce header + qs into 3x LDG.64 vs 7 scalar/u32 loads.
        const uint2 hdr = __ldg(reinterpret_cast<const uint2 *>(blk));
        const uint16_t d_bits = (uint16_t) (hdr.x & 0xFFFFu);
        const uint32_t sh     = hdr.x >> 16;
        const uint32_t sl_b   = (hdr.y >> (8 * (ib >> 1))) & 0xFFu;
        const int sc = (((sl_b >> (4 * (ib & 1))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4)) - 32;
        dl = __half2float(*reinterpret_cast<const half *>(&d_bits)) * (float) sc;
        const uint2 * qp = reinterpret_cast<const uint2 *>(blk->qs + 16 * ib);
        const uint2 a = __ldg(&qp[0]);
        const uint2 b = __ldg(&qp[1]);
        q0 = a.x;
        q1 = a.y;
        q2 = b.x;
        q3 = b.y;
    } else {
        const block_iq4_nl * blk = reinterpret_cast<const block_iq4_nl *>(row_ptr) + b32;
        dl = __half2float(__ldg(&blk->d));
        q0 = q_hfma2_load_u32_b2(blk->qs +  0);
        q1 = q_hfma2_load_u32_b2(blk->qs +  4);
        q2 = q_hfma2_load_u32_b2(blk->qs +  8);
        q3 = q_hfma2_load_u32_b2(blk->qs + 12);
    }

    constexpr uint32_t M_Q8 = 0x03FC03FCu;
    auto dot_u32 = [&](uint32_t q, half2 y0_ev, half2 y0_od, half2 y1_ev, half2 y1_od,
                       half2 & h0, half2 & h1, bool first) {
        const uint2 v = q_hfma2_iq4nl_lut_u32(q);
        const uint32_t r0_ev = (v.x << 2) & M_Q8;
        const uint32_t r0_od = (v.x >> 6) & M_Q8;
        const uint32_t r1_ev = (v.y << 2) & M_Q8;
        const uint32_t r1_od = (v.y >> 6) & M_Q8;
        const half2 w0_ev = *reinterpret_cast<const half2 *>(&r0_ev);
        const half2 w0_od = *reinterpret_cast<const half2 *>(&r0_od);
        const half2 w1_ev = *reinterpret_cast<const half2 *>(&r1_ev);
        const half2 w1_od = *reinterpret_cast<const half2 *>(&r1_od);
        if (first) {
            h0 = __hmul2(w0_ev, y0_ev);
            h1 = __hmul2(w1_ev, y1_ev);
        } else {
            h0 = __hfma2(w0_ev, y0_ev, h0);
            h1 = __hfma2(w1_ev, y1_ev, h1);
        }
        h0 = __hfma2(w0_od, y0_od, h0);
        h1 = __hfma2(w1_od, y1_od, h1);
    };

    half2 h0, h1;
    dot_u32(q0, yh0_0[0], yh0_0[1], yh1_0[0], yh1_0[1], h0, h1, true);
    dot_u32(q1, yh0_0[2], yh0_0[3], yh1_0[2], yh1_0[3], h0, h1, false);
    dot_u32(q2, yh0_1[0], yh0_1[1], yh1_1[0], yh1_1[1], h0, h1, false);
    dot_u32(q3, yh0_1[2], yh0_1[3], yh1_1[2], yh1_1[3], h0, h1, false);

    const float2 dd = __half22float2(__hadd2(__lows2half2(h0, h1), __highs2half2(h0, h1)));
    return (dl * 128.0f) * ((ds0.x * dd.x - ds0.y) + (ds1.x * dd.y - ds1.y));
}
#endif

template <int ROWS_PER_WARP, bool HAS_GATE, bool IS_IQ4_XS>
__launch_bounds__(64, HAS_GATE ? 10 : 12)
static __global__ void iq4_gemv_warp_hfma2_sm60(
        const uint8_t * __restrict__ W_ptr,
        const uint8_t * __restrict__ G_ptr,
        const uint4   * __restrict__ Yh_ptr,
        const float2  * __restrict__ Yds_ptr,
        const int32_t * __restrict__ ids_ptr,
        float         * __restrict__ D_ptr,
        int M, int n_b32, int n_experts, int ne11,
        int64_t nb01, int64_t nb02, int64_t s1, int64_t s2, int64_t ids_s1,
        ggml_glu_op glu_op, float glu_limit) {
#if NV130
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int row0    = (blockIdx.x * 2 + warp_id) * ROWS_PER_WARP;
    if (row0 >= M) return;

    const int slot = blockIdx.y;
    const int tok  = blockIdx.z;
    float * D_exp = D_ptr + int64_t(slot) * s1 + int64_t(tok) * s2;
    int expert_id = 0;
    if (ids_ptr != nullptr) {
        expert_id = ids_ptr[slot + int64_t(tok) * ids_s1];
        if (expert_id < 0 || expert_id >= n_experts) {
            if (lane_id == 0) {
                #pragma unroll
                for (int r = 0; r < ROWS_PER_WARP; ++r) {
                    if (row0 + r < M) D_exp[row0 + r] = 0.0f;
                }
            }
            return;
        }
    }

    const int y_slot = (ne11 == 1) ? 0 : (slot < ne11 ? slot : (slot % ne11));
    const int y_row  = tok * ne11 + y_slot;
    const int n_b16  = n_b32 << 1;
    const uint4  * Yh_exp  = Yh_ptr  + int64_t(y_row) * n_b16 * 2;
    const float2 * Yds_exp = Yds_ptr + int64_t(y_row) * n_b16;

    const uint8_t * W_exp = W_ptr + int64_t(expert_id) * nb02;
    const uint8_t * G_exp = HAS_GATE ? (G_ptr + int64_t(expert_id) * nb02) : nullptr;

    float acc[ROWS_PER_WARP]   = {0.0f};
    float acc_g[ROWS_PER_WARP] = {0.0f};

    for (int b32 = lane_id; b32 < n_b32; b32 += 32) {
        const int b16_0 = b32 << 1;
        const uint4  y0_u0 = __ldg(&Yh_exp[(b16_0 + 0) * 2 + 0]);
        const uint4  y0_u1 = __ldg(&Yh_exp[(b16_0 + 0) * 2 + 1]);
        const float2 ds0   = __ldg(&Yds_exp[b16_0 + 0]);
        const uint4  y1_u0 = __ldg(&Yh_exp[(b16_0 + 1) * 2 + 0]);
        const uint4  y1_u1 = __ldg(&Yh_exp[(b16_0 + 1) * 2 + 1]);
        const float2 ds1   = __ldg(&Yds_exp[b16_0 + 1]);

        const half2 * yh0_0 = reinterpret_cast<const half2 *>(&y0_u0);
        const half2 * yh0_1 = reinterpret_cast<const half2 *>(&y0_u1);
        const half2 * yh1_0 = reinterpret_cast<const half2 *>(&y1_u0);
        const half2 * yh1_1 = reinterpret_cast<const half2 *>(&y1_u1);

        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            const int rr = min(row0 + r, M - 1);
            acc[r] += iq4_eval_b32_sm60<IS_IQ4_XS>(W_exp + int64_t(rr) * nb01, b32, yh0_0, yh0_1, ds0, yh1_0, yh1_1, ds1);
            if constexpr (HAS_GATE) {
                acc_g[r] += iq4_eval_b32_sm60<IS_IQ4_XS>(G_exp + int64_t(rr) * nb01, b32, yh0_0, yh0_1, ds0, yh1_0, yh1_1, ds1);
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        const float v  = warp_reduce_sum<32>(acc[r]);
        const float gv = HAS_GATE ? warp_reduce_sum<32>(acc_g[r]) : 0.0f;
        if (lane_id == 0 && row0 + r < M) {
            D_exp[row0 + r] = HAS_GATE ? q_hfma2_apply_glu(v, gv, glu_op, glu_limit) : v;
        }
    }
#else
    GGML_UNUSED_VARS(W_ptr, G_ptr, Yh_ptr, Yds_ptr, ids_ptr, D_ptr,
                     M, n_b32, n_experts, ne11, nb01, nb02, s1, s2, ids_s1, glu_op, glu_limit);
#endif
}

static bool iq4_try_gemv_sm60(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_tensor * gate, ggml_glu_op glu_op, float glu_limit) {
    if (!nv_opt_qk_hfma2() || src0->type != GGML_TYPE_IQ4_XS || gate == nullptr) {
        return false;
    }
    GGML_TENSOR_BINARY_OP_LOCALS;
    if (ne00 <= 0 || (ne00 % 256) != 0 || ne01 <= 0) {
        return false;
    }
    if (!ggml_cuda_is_aligned(src0, 4) || (nb01 % sizeof(block_iq4_xs)) != 0 || (nb02 % 4) != 0) {
        return false;
    }
    if (gate->type != src0->type || !ggml_are_same_shape(gate, src0) ||
            !ggml_are_same_stride(gate, src0) || !ggml_cuda_is_aligned(gate, 4)) {
        return false;
    }

    const int n_b32        = (int) (ne00 >> 5);
    const int64_t n_slots  = ids ? ids->ne[0] : ne11;
    const int64_t n_tok    = ids ? dst->ne[2] : ne12;
    const int64_t m_blocks = (ne01 + 3) / 4;
    if (m_blocks <= 0 || m_blocks > 65535 || n_slots <= 0 || n_slots > 65535 || n_tok <= 0 || n_tok > 65535) {
        return false;
    }

    cudaStream_t stream  = ctx.stream();
    const dim3 grid((unsigned int) m_blocks, (unsigned int) n_slots, (unsigned int) n_tok);
    const int n_b16      = n_b32 << 1;
    const int n_y_rows   = (int) (n_tok * ne11);
    const int64_t s1     = dst->nb[1] / sizeof(float);
    const int64_t s2     = dst->nb[2] / sizeof(float);
    const int64_t ids_s1 = ids ? (ids->nb[1] / sizeof(int32_t)) : 0;

    ggml_cuda_pool_alloc<uint4>  yh_alloc(ctx.pool());
    ggml_cuda_pool_alloc<float2> yds_alloc(ctx.pool());
    const uint4  * yh_ptr  = nullptr;
    const float2 * yds_ptr = nullptr;
    q_get_or_pack_y16_sm60(ctx, src1, n_y_rows, n_b16, (int) ne11, nb11, nb12, yh_alloc, yds_alloc, yh_ptr, yds_ptr);

    iq4_gemv_warp_hfma2_sm60<2, true, true><<<grid, 64, 0, stream>>>(
        (const uint8_t *) src0->data, (const uint8_t *) gate->data,
        yh_ptr, yds_ptr, ids ? (const int32_t *) ids->data : nullptr,
        (float *) dst->data,
        (int) ne01, n_b32, (int) ne02, (int) ne11,
        (int64_t) nb01, (int64_t) nb02, s1, s2, ids_s1, glu_op, glu_limit);
    return true;
}

#if NV130
template <ggml_type TYPE>
static __device__ __forceinline__ float iq_dot_block_sm60(
        const uint8_t * row_ptr, int kbx, int sub,
        const no_dp4a_odd * yv, float dy,
        const uint64_t * s_iq2s, const uint32_t * s_iq3x, const uint32_t * s_iq3s) {
    if constexpr (TYPE == GGML_TYPE_IQ2_S) {
        const block_iq2_s * blk = reinterpret_cast<const block_iq2_s *>(row_ptr) + kbx;
        const uint32_t qs32 = q_hfma2_load_u32_b2(blk->qs + 4 * sub);
        const uint32_t sg32 = q_hfma2_load_u32_b2(blk->qs + QK_K / 8 + 4 * sub);
        const int qh = __ldg(&blk->qh[sub]);
        const int sc = __ldg(&blk->scales[sub]);
        const int ls0 = sc & 0x0F;
        const int ls1 = sc >> 4;
        int sumi0 = 0;
        int sumi1 = 0;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx = ((qs32 >> (8 * l)) & 0xFFu) |
                                 ((uint32_t(qh) << (8 - 2 * l)) & 0x300u);
            const uint64_t g64 = s_iq2s[idx];
            const uint32_t sb8 = (sg32 >> (8 * l)) & 0xFFu;
            const int gl = q_hfma2_iq_apply_signs4((uint32_t) g64, sb8 & 0x0Fu);
            const int gh = q_hfma2_iq_apply_signs4((uint32_t) (g64 >> 32), sb8 >> 4);
            if (l < 2) {
                sumi0 = q_hfma2_iq_vmad_pre_y(gl, yv[2 * l + 0], sumi0);
                sumi0 = q_hfma2_iq_vmad_pre_y(gh, yv[2 * l + 1], sumi0);
            } else {
                sumi1 = q_hfma2_iq_vmad_pre_y(gl, yv[2 * l + 0], sumi1);
                sumi1 = q_hfma2_iq_vmad_pre_y(gh, yv[2 * l + 1], sumi1);
            }
        }
        const int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
        return (__half2float(__ldg(&blk->d)) * dy) * (float) sumi;
    } else if constexpr (TYPE == GGML_TYPE_IQ3_XXS) {
        const block_iq3_xxs * blk = reinterpret_cast<const block_iq3_xxs *>(row_ptr) + kbx;
        const uint32_t q0 = q_hfma2_load_u32_b2(blk->qs + 8 * sub);
        const uint32_t q1 = q_hfma2_load_u32_b2(blk->qs + 8 * sub + 4);
        const uint32_t aux32 = q_hfma2_load_u32_b2(blk->qs + QK_K / 4 + 4 * sub);
        int sumi = 0;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t qp = (k < 2) ? (q0 >> (16 * k)) : (q1 >> (16 * (k - 2)));
            const uint32_t g0 = s_iq3x[qp & 0xFFu];
            const uint32_t g1 = s_iq3x[(qp >> 8) & 0xFFu];
            const uint32_t s7 = (aux32 >> (7 * k)) & 0x7Fu;
            const uint32_t sb8 = s7 | ((__popc(s7) & 1u) << 7);
            sumi = q_hfma2_iq_vmad_pre_y(q_hfma2_iq_apply_signs4(g0, sb8 & 0x0Fu), yv[2 * k + 0], sumi);
            sumi = q_hfma2_iq_vmad_pre_y(q_hfma2_iq_apply_signs4(g1, sb8 >> 4), yv[2 * k + 1], sumi);
        }
        const int ls = aux32 >> 28;
        sumi = (ls * sumi + sumi / 2) / 2;
        return (__half2float(__ldg(&blk->d)) * dy) * (float) sumi;
    } else {
        const block_iq3_s * blk = reinterpret_cast<const block_iq3_s *>(row_ptr) + kbx;
        const uint32_t q0 = q_hfma2_load_u32_b2(blk->qs + 8 * sub);
        const uint32_t q1 = q_hfma2_load_u32_b2(blk->qs + 8 * sub + 4);
        const int qh = __ldg(&blk->qh[sub]);
        const uint32_t sg32 = q_hfma2_load_u32_b2(blk->signs + 4 * sub);
        const int sc = 1 + 2 * ((__ldg(&blk->scales[sub >> 1]) >> (4 * (sub & 1))) & 0x0F);
        int sumi = 0;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t qp = (k < 2) ? (q0 >> (16 * k)) : (q1 >> (16 * (k - 2)));
            const uint32_t idx0 = (qp & 0xFFu) | ((uint32_t(qh) << (8 - 2 * k)) & 0x100u);
            const uint32_t idx1 = ((qp >> 8) & 0xFFu) | ((uint32_t(qh) << (7 - 2 * k)) & 0x100u);
            const uint32_t g0 = s_iq3s[idx0];
            const uint32_t g1 = s_iq3s[idx1];
            const uint32_t sb8 = (sg32 >> (8 * k)) & 0xFFu;
            sumi = q_hfma2_iq_vmad_pre_y(q_hfma2_iq_apply_signs4(g0, sb8 & 0x0Fu), yv[2 * k + 0], sumi);
            sumi = q_hfma2_iq_vmad_pre_y(q_hfma2_iq_apply_signs4(g1, sb8 >> 4), yv[2 * k + 1], sumi);
        }
        sumi *= sc;
        return (__half2float(__ldg(&blk->d)) * dy) * (float) sumi;
    }
}

// Cooperative copy of the IQ codebook into SMEM using 16-byte vector loads.
template <ggml_type TYPE>
static __device__ __forceinline__ void iq_prepare_lut_sm60(
        int tid, int tpb,
        uint64_t * s_iq2s, uint32_t * s_iq3x, uint32_t * s_iq3s) {
    if constexpr (TYPE == GGML_TYPE_IQ2_S) {
        const uint4 * src = reinterpret_cast<const uint4 *>(iq2s_grid);
        uint4 * dst = reinterpret_cast<uint4 *>(s_iq2s);
        for (int i = tid; i < 512; i += tpb) dst[i] = src[i];
    } else if constexpr (TYPE == GGML_TYPE_IQ3_XXS) {
        const uint4 * src = reinterpret_cast<const uint4 *>(iq3xxs_grid);
        uint4 * dst = reinterpret_cast<uint4 *>(s_iq3x);
        for (int i = tid; i < 64; i += tpb) dst[i] = src[i];
    } else {
        const uint4 * src = reinterpret_cast<const uint4 *>(iq3s_grid);
        uint4 * dst = reinterpret_cast<uint4 *>(s_iq3s);
        for (int i = tid; i < 128; i += tpb) dst[i] = src[i];
    }
    __syncthreads();
}
#endif

// Fused gate+up+GLU GEMV for IQ2_S/IQ3_XXS/IQ3_S small batches on NV130.
// N=1: 2 gate/up warp-pairs per CTA. N>1: one warp per token computes both.
// Each warp uses 8 lanes per 256-weight superblock, matching the IQ VDR layout (QI=16).
template <ggml_type TYPE, bool TOK_SHARED>
__launch_bounds__(TOK_SHARED ? 256 : 128, TOK_SHARED ? 2 : 6)
static __global__ void iq_gemv_glu_hfma2_sm60(
        const uint8_t * __restrict__ W_ptr,
        const uint8_t * __restrict__ G_ptr,
        const block_q8_1 * __restrict__ Y_ptr,
        const int32_t * __restrict__ ids_ptr,
        float * __restrict__ D_ptr,
        int M, int n_sb, int n_experts, int ne11,
        int64_t nb01, int64_t nb02, int64_t y_row_stride,
        int64_t s1, int64_t s2, int64_t ids_s1,
        ggml_glu_op glu_op, float glu_limit) {
#if NV130
    constexpr int RPB = 2;
    constexpr int CPA = 2;
    __shared__ alignas(16) uint64_t s_iq2s[(TYPE == GGML_TYPE_IQ2_S) ? 1024 : 1];
    __shared__ alignas(16) uint32_t s_iq3x[(TYPE == GGML_TYPE_IQ3_XXS) ? 256 : 1];
    __shared__ alignas(16) uint32_t s_iq3s[(TYPE == GGML_TYPE_IQ3_S) ? 512 : 1];
    __shared__ float s_gate[CPA][RPB];

    const int tid  = threadIdx.y * blockDim.x + threadIdx.x;
    const int tpb  = blockDim.x * blockDim.y;
    const int warp = TOK_SHARED ? threadIdx.y : (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int is_up = warp & 1;
    const int pair  = TOK_SHARED ? 0 : (warp >> 1);
    const int tok   = TOK_SHARED ? warp : 0;
    const int row0  = (blockIdx.x * (TOK_SHARED ? 1 : CPA) + pair) * RPB;
    const int slot  = blockIdx.y;

    iq_prepare_lut_sm60<TYPE>(tid, tpb, s_iq2s, s_iq3x, s_iq3s);

    const int32_t id = ids_ptr[slot + int64_t(tok) * ids_s1];
    const bool valid = (id >= 0 && id < n_experts);
    if (!valid && lane == 0 && (TOK_SHARED || is_up)) {
        float * D_exp = D_ptr + int64_t(slot) * s1 + int64_t(tok) * s2;
        #pragma unroll
        for (int r = 0; r < RPB; ++r) {
            if (row0 + r < M) D_exp[row0 + r] = 0.0f;
        }
    }

    const int sub = lane & 7;
    if constexpr (TOK_SHARED) {
        float gate_acc[RPB] = {0.0f, 0.0f};
        float up_acc[RPB]   = {0.0f, 0.0f};
        if (valid && row0 < M) {
            const int y_slot = (ne11 == 1) ? 0 : (slot < ne11 ? slot : (slot % ne11));
            const int64_t y_row = int64_t(tok) * ne11 + y_slot;
            const block_q8_1 * y_base = Y_ptr + y_row * y_row_stride;
            const uint8_t * gate_exp = G_ptr + int64_t(id) * nb02;
            const uint8_t * up_exp   = W_ptr + int64_t(id) * nb02;
            for (int kbx = lane >> 3; kbx < n_sb; kbx += 4) {
                const block_q8_1 * yk = y_base + int64_t(kbx) * 8 + sub;
                const int * yq = reinterpret_cast<const int *>(yk->qs);
                no_dp4a_odd yv[8];
                #pragma unroll
                for (int k = 0; k < 8; ++k) yv[k] = no_dp4a_unpack_odd(__ldg(&yq[k]));
                const float dy = __low2float(__ldg(&yk->ds));
                #pragma unroll
                for (int r = 0; r < RPB; ++r) {
                    const int row = row0 + r;
                    if (row >= M) break;
                    const int64_t row_off = int64_t(row) * nb01;
                    gate_acc[r] += iq_dot_block_sm60<TYPE>(gate_exp + row_off, kbx, sub, yv, dy, s_iq2s, s_iq3x, s_iq3s);
                    up_acc[r]   += iq_dot_block_sm60<TYPE>(up_exp   + row_off, kbx, sub, yv, dy, s_iq2s, s_iq3x, s_iq3s);
                }
            }
        }
        if (valid) {
            float * D_exp = D_ptr + int64_t(slot) * s1 + int64_t(tok) * s2;
            #pragma unroll
            for (int r = 0; r < RPB; ++r) {
                gate_acc[r] = warp_reduce_sum<32>(gate_acc[r]);
                up_acc[r]   = warp_reduce_sum<32>(up_acc[r]);
                if (lane == 0 && row0 + r < M) {
                    D_exp[row0 + r] = q_hfma2_apply_glu(up_acc[r], gate_acc[r], glu_op, glu_limit);
                }
            }
        }
    } else {
        float tmp[RPB] = {0.0f, 0.0f};
        if (valid && row0 < M) {
            const int y_slot = (ne11 == 1) ? 0 : (slot < ne11 ? slot : (slot % ne11));
            const int64_t y_row = int64_t(tok) * ne11 + y_slot;
            const block_q8_1 * y_base = Y_ptr + y_row * y_row_stride;
            const uint8_t * mat_exp = (is_up ? W_ptr : G_ptr) + int64_t(id) * nb02;
            for (int kbx = lane >> 3; kbx < n_sb; kbx += 4) {
                const block_q8_1 * yk = y_base + int64_t(kbx) * 8 + sub;
                const int * yq = reinterpret_cast<const int *>(yk->qs);
                no_dp4a_odd yv[8];
                #pragma unroll
                for (int k = 0; k < 8; ++k) yv[k] = no_dp4a_unpack_odd(__ldg(&yq[k]));
                const float dy = __low2float(__ldg(&yk->ds));
                #pragma unroll
                for (int r = 0; r < RPB; ++r) {
                    const int row = row0 + r;
                    if (row >= M) break;
                    tmp[r] += iq_dot_block_sm60<TYPE>(mat_exp + int64_t(row) * nb01, kbx, sub, yv, dy, s_iq2s, s_iq3x, s_iq3s);
                }
            }
        }
        if (valid) {
            #pragma unroll
            for (int r = 0; r < RPB; ++r) {
                tmp[r] = warp_reduce_sum<32>(tmp[r]);
                if (!is_up && lane == 0) s_gate[pair][r] = tmp[r];
            }
        }
        __syncthreads();
        if (valid && is_up && lane == 0) {
            float * D_exp = D_ptr + int64_t(slot) * s1 + int64_t(tok) * s2;
            #pragma unroll
            for (int r = 0; r < RPB; ++r) {
                if (row0 + r < M) {
                    D_exp[row0 + r] = q_hfma2_apply_glu(tmp[r], s_gate[pair][r], glu_op, glu_limit);
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(W_ptr, G_ptr, Y_ptr, ids_ptr, D_ptr, M, n_sb, n_experts, ne11,
                     nb01, nb02, y_row_stride, s1, s2, ids_s1, glu_op, glu_limit);
#endif
}

// Independent-warp variant: NW warps per token, each warp computes both gate and up
// for RPB rows. Avoids gate/up pairing and the end-of-kernel barrier.
template <ggml_type TYPE, int RPB, int NW, int MAXT>
__launch_bounds__(MAXT)
static __global__ void iq_gemv_glu_indep_hfma2_sm60(
        const uint8_t * __restrict__ W_ptr,
        const uint8_t * __restrict__ G_ptr,
        const block_q8_1 * __restrict__ Y_ptr,
        const int32_t * __restrict__ ids_ptr,
        float * __restrict__ D_ptr,
        int M, int n_sb, int n_experts, int ne11,
        int64_t nb01, int64_t nb02, int64_t y_row_stride,
        int64_t s1, int64_t s2, int64_t ids_s1,
        ggml_glu_op glu_op, float glu_limit) {
#if NV130
    __shared__ alignas(16) uint64_t s_iq2s[(TYPE == GGML_TYPE_IQ2_S) ? 1024 : 1];
    __shared__ alignas(16) uint32_t s_iq3x[(TYPE == GGML_TYPE_IQ3_XXS) ? 256 : 1];
    __shared__ alignas(16) uint32_t s_iq3s[(TYPE == GGML_TYPE_IQ3_S) ? 512 : 1];

    const int tid  = threadIdx.y * blockDim.x + threadIdx.x;
    const int tpb  = blockDim.x * blockDim.y;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.y;
    const int tok  = warp / NW;
    const int wsub = warp - tok * NW;
    const int row0 = (blockIdx.x * NW + wsub) * RPB;
    const int slot = blockIdx.y;

    iq_prepare_lut_sm60<TYPE>(tid, tpb, s_iq2s, s_iq3x, s_iq3s);

    const int32_t id = ids_ptr[slot + int64_t(tok) * ids_s1];
    const bool valid = (id >= 0 && id < n_experts);
    if (!valid && lane == 0) {
        float * D_exp = D_ptr + int64_t(slot) * s1 + int64_t(tok) * s2;
        #pragma unroll
        for (int r = 0; r < RPB; ++r) {
            if (row0 + r < M) D_exp[row0 + r] = 0.0f;
        }
    }

    const int sub = lane & 7;
    float gate_acc[RPB] = {0.0f, 0.0f};
    float up_acc[RPB]   = {0.0f, 0.0f};
    if (valid && row0 < M) {
        const int y_slot = (ne11 == 1) ? 0 : (slot < ne11 ? slot : (slot % ne11));
        const int64_t y_row = int64_t(tok) * ne11 + y_slot;
        const block_q8_1 * y_base = Y_ptr + y_row * y_row_stride;
        const uint8_t * gate_exp = G_ptr + int64_t(id) * nb02;
        const uint8_t * up_exp   = W_ptr + int64_t(id) * nb02;
        const int n_iter = (n_sb + 3) >> 2;
        for (int it = 0; it < n_iter; ++it) {
            const int kbx = (lane >> 3) + 4 * it;
            const bool act = kbx < n_sb;
            if (!act) continue;
            const int kv = act ? kbx : 0;
            const block_q8_1 * yk = y_base + int64_t(kv) * 8 + sub;
            const int * yq = reinterpret_cast<const int *>(yk->qs);
            no_dp4a_odd yv[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) yv[k] = no_dp4a_unpack_odd(__ldg(&yq[k]));
            const float dy = __low2float(__ldg(&yk->ds));
            #pragma unroll
            for (int r = 0; r < RPB; ++r) {
                const int row = row0 + r;
                if (row >= M) break;
                const int64_t row_off = int64_t(row) * nb01;
                const float g = iq_dot_block_sm60<TYPE>(gate_exp + row_off, kv, sub, yv, dy, s_iq2s, s_iq3x, s_iq3s);
                const float u = iq_dot_block_sm60<TYPE>(up_exp   + row_off, kv, sub, yv, dy, s_iq2s, s_iq3x, s_iq3s);
                if (act) { gate_acc[r] += g; up_acc[r] += u; }
            }
        }
    }
    if (valid) {
        float * D_exp = D_ptr + int64_t(slot) * s1 + int64_t(tok) * s2;
        #pragma unroll
        for (int r = 0; r < RPB; ++r) {
            gate_acc[r] = warp_reduce_sum<32>(gate_acc[r]);
            up_acc[r]   = warp_reduce_sum<32>(up_acc[r]);
            if (lane == 0 && row0 + r < M) {
                D_exp[row0 + r] = q_hfma2_apply_glu(up_acc[r], gate_acc[r], glu_op, glu_limit);
            }
        }
    }
#else
    GGML_UNUSED_VARS(W_ptr, G_ptr, Y_ptr, ids_ptr, D_ptr, M, n_sb, n_experts, ne11,
                     nb01, nb02, y_row_stride, s1, s2, ids_s1, glu_op, glu_limit);
#endif
}

#if !defined(__CUDA_ARCH__) || NV130
// Pre-shifted FP16 subnormal uint2 codebooks (grid * 2^-20 in bits [9..4]) for IQ2_S/IQ3_XXS/IQ3_S.
static __device__ const __align__(16) uint2 iq2s_p0_sm60[1024] = {
    {0x00800080u,0x00800080u}, {0x008002b0u,0x00800080u}, {0x00800190u,0x00800190u}, {0x00800080u,0x008002b0u}, {0x008002b0u,0x008002b0u}, {0x01900190u,0x00800080u}, {0x01900080u,0x00800190u}, {0x019002b0u,0x00800190u},
    {0x01900190u,0x008002b0u}, {0x02b00080u,0x00800080u}, {0x02b002b0u,0x00800080u}, {0x02b00190u,0x00800190u}, {0x02b00080u,0x008002b0u}, {0x00800190u,0x01900080u}, {0x00800080u,0x01900190u}, {0x008002b0u,0x01900190u},
    {0x00800190u,0x019002b0u}, {0x01900080u,0x01900080u}, {0x019002b0u,0x01900080u}, {0x01900190u,0x01900190u}, {0x01900080u,0x019002b0u}, {0x02b00190u,0x01900080u}, {0x02b00080u,0x01900190u}, {0x02b002b0u,0x01900190u},
    {0x02b00190u,0x019002b0u}, {0x00800080u,0x02b00080u}, {0x008002b0u,0x02b00080u}, {0x00800190u,0x02b00190u}, {0x00800080u,0x02b002b0u}, {0x01900190u,0x02b00080u}, {0x01900080u,0x02b00190u}, {0x02b00080u,0x02b00080u},
    {0x02b00190u,0x02b00190u}, {0x02b002b0u,0x02b002b0u}, {0x00800190u,0x00800080u}, {0x00800080u,0x00800190u}, {0x008002b0u,0x00800190u}, {0x00800190u,0x008002b0u}, {0x01900080u,0x00800080u}, {0x019002b0u,0x00800080u},
    {0x01900190u,0x00800190u}, {0x01900080u,0x008002b0u}, {0x02b00190u,0x00800080u}, {0x02b00080u,0x00800190u}, {0x00800080u,0x01900080u}, {0x008002b0u,0x01900080u}, {0x00800190u,0x01900190u}, {0x00800080u,0x019002b0u},
    {0x01900190u,0x01900080u}, {0x01900080u,0x01900190u}, {0x019002b0u,0x01900190u}, {0x01900190u,0x019002b0u}, {0x02b00080u,0x01900080u}, {0x02b00190u,0x01900190u}, {0x02b00080u,0x019002b0u}, {0x00800190u,0x02b00080u},
    {0x00800080u,0x02b00190u}, {0x01900080u,0x02b00080u}, {0x019002b0u,0x02b00080u}, {0x01900190u,0x02b00190u}, {0x02b00190u,0x02b00080u}, {0x02b00080u,0x02b00190u}, {0x00800080u,0x00800080u}, {0x008002b0u,0x00800080u},
    {0x00800190u,0x00800190u}, {0x00800080u,0x008002b0u}, {0x01900190u,0x00800080u}, {0x01900080u,0x00800190u}, {0x02b00080u,0x00800080u}, {0x02b002b0u,0x008002b0u}, {0x00800190u,0x01900080u}, {0x00800080u,0x01900190u},
    {0x008002b0u,0x01900190u}, {0x00800190u,0x019002b0u}, {0x01900080u,0x01900080u}, {0x01900190u,0x01900190u}, {0x00800080u,0x02b00080u}, {0x00800190u,0x02b00190u}, {0x008002b0u,0x02b002b0u}, {0x01900080u,0x02b00190u},
    {0x02b002b0u,0x02b00080u}, {0x00800190u,0x00800080u}, {0x00800080u,0x00800190u}, {0x008002b0u,0x00800190u}, {0x00800190u,0x008002b0u}, {0x01900080u,0x00800080u}, {0x019002b0u,0x00800080u}, {0x01900190u,0x00800190u},
    {0x01900080u,0x008002b0u}, {0x02b00190u,0x00800080u}, {0x02b00080u,0x00800190u}, {0x02b002b0u,0x00800190u}, {0x02b00190u,0x008002b0u}, {0x00800080u,0x01900080u}, {0x008002b0u,0x01900080u}, {0x00800190u,0x01900190u},
    {0x00800080u,0x019002b0u}, {0x008002b0u,0x019002b0u}, {0x01900190u,0x01900080u}, {0x01900080u,0x01900190u}, {0x019002b0u,0x01900190u}, {0x01900190u,0x019002b0u}, {0x02b00080u,0x01900080u}, {0x02b002b0u,0x01900080u},
    {0x02b00190u,0x01900190u}, {0x00800190u,0x02b00080u}, {0x00800080u,0x02b00190u}, {0x008002b0u,0x02b00190u}, {0x00800190u,0x02b002b0u}, {0x01900080u,0x02b00080u}, {0x01900190u,0x02b00190u}, {0x01900080u,0x02b002b0u},
    {0x02b00190u,0x02b00080u}, {0x02b00080u,0x02b00190u}, {0x00800080u,0x00800080u}, {0x008002b0u,0x00800080u}, {0x00800190u,0x00800190u}, {0x00800080u,0x008002b0u}, {0x008002b0u,0x008002b0u}, {0x01900190u,0x00800080u},
    {0x01900080u,0x00800190u}, {0x019002b0u,0x00800190u}, {0x01900190u,0x008002b0u}, {0x02b00080u,0x00800080u}, {0x02b00190u,0x00800190u}, {0x02b00080u,0x008002b0u}, {0x00800190u,0x01900080u}, {0x00800080u,0x01900190u},
    {0x008002b0u,0x01900190u}, {0x00800190u,0x019002b0u}, {0x01900080u,0x01900080u}, {0x019002b0u,0x01900080u}, {0x01900190u,0x01900190u}, {0x01900080u,0x019002b0u}, {0x02b00190u,0x01900080u}, {0x02b00080u,0x01900190u},
    {0x00800080u,0x02b00080u}, {0x008002b0u,0x02b00080u}, {0x00800190u,0x02b00190u}, {0x00800080u,0x02b002b0u}, {0x01900190u,0x02b00080u}, {0x01900080u,0x02b00190u}, {0x02b00080u,0x02b00080u}, {0x00800190u,0x00800080u},
    {0x00800080u,0x00800190u}, {0x008002b0u,0x00800190u}, {0x00800190u,0x008002b0u}, {0x01900080u,0x00800080u}, {0x01900190u,0x00800190u}, {0x00800080u,0x01900080u}, {0x00800190u,0x01900190u}, {0x00800080u,0x019002b0u},
    {0x01900190u,0x01900080u}, {0x01900080u,0x01900190u}, {0x02b00080u,0x01900080u}, {0x00800190u,0x02b00080u}, {0x00800080u,0x02b00190u}, {0x01900080u,0x02b00080u}, {0x00800080u,0x00800080u}, {0x008002b0u,0x00800080u},
    {0x00800190u,0x00800190u}, {0x00800080u,0x008002b0u}, {0x01900190u,0x00800080u}, {0x01900080u,0x00800190u}, {0x019002b0u,0x00800190u}, {0x01900190u,0x008002b0u}, {0x02b00080u,0x00800080u}, {0x02b00190u,0x00800190u},
    {0x02b002b0u,0x008002b0u}, {0x00800190u,0x01900080u}, {0x00800080u,0x01900190u}, {0x008002b0u,0x01900190u}, {0x00800190u,0x019002b0u}, {0x01900080u,0x01900080u}, {0x019002b0u,0x01900080u}, {0x01900190u,0x01900190u},
    {0x01900080u,0x019002b0u}, {0x02b00190u,0x01900080u}, {0x02b00080u,0x01900190u}, {0x00800080u,0x02b00080u}, {0x00800190u,0x02b00190u}, {0x01900080u,0x02b00190u}, {0x02b002b0u,0x02b002b0u}, {0x00800190u,0x00800080u},
    {0x00800080u,0x00800190u}, {0x01900080u,0x00800080u}, {0x019002b0u,0x00800080u}, {0x01900190u,0x00800190u}, {0x01900080u,0x008002b0u}, {0x02b00190u,0x00800080u}, {0x00800080u,0x01900080u}, {0x00800190u,0x01900190u},
    {0x00800080u,0x019002b0u}, {0x01900190u,0x01900080u}, {0x01900080u,0x01900190u}, {0x02b00080u,0x01900080u}, {0x00800190u,0x02b00080u}, {0x01900080u,0x02b00080u}, {0x00800080u,0x00800080u}, {0x01900190u,0x00800080u},
    {0x01900080u,0x00800190u}, {0x02b002b0u,0x00800080u}, {0x02b00080u,0x008002b0u}, {0x02b002b0u,0x008002b0u}, {0x01900080u,0x01900080u}, {0x01900190u,0x02b002b0u}, {0x00800190u,0x00800080u}, {0x00800080u,0x00800190u},
    {0x008002b0u,0x00800190u}, {0x00800190u,0x008002b0u}, {0x01900080u,0x00800080u}, {0x019002b0u,0x00800080u}, {0x01900190u,0x00800190u}, {0x01900080u,0x008002b0u}, {0x02b00190u,0x00800080u}, {0x02b00080u,0x00800190u},
    {0x02b002b0u,0x00800190u}, {0x00800080u,0x01900080u}, {0x008002b0u,0x01900080u}, {0x00800190u,0x01900190u}, {0x00800080u,0x019002b0u}, {0x01900190u,0x01900080u}, {0x01900080u,0x01900190u}, {0x019002b0u,0x01900190u},
    {0x01900190u,0x019002b0u}, {0x02b00080u,0x01900080u}, {0x02b002b0u,0x01900080u}, {0x02b00190u,0x01900190u}, {0x02b00080u,0x019002b0u}, {0x00800190u,0x02b00080u}, {0x00800080u,0x02b00190u}, {0x008002b0u,0x02b00190u},
    {0x01900080u,0x02b00080u}, {0x01900190u,0x02b00190u}, {0x01900080u,0x02b002b0u}, {0x02b00190u,0x02b00080u}, {0x02b00080u,0x02b00190u}, {0x00800080u,0x00800080u}, {0x008002b0u,0x00800080u}, {0x00800190u,0x00800190u},
    {0x00800080u,0x008002b0u}, {0x008002b0u,0x008002b0u}, {0x01900190u,0x00800080u}, {0x01900080u,0x00800190u}, {0x019002b0u,0x00800190u}, {0x01900190u,0x008002b0u}, {0x02b00080u,0x00800080u}, {0x02b002b0u,0x00800080u},
    {0x02b00190u,0x00800190u}, {0x02b00080u,0x008002b0u}, {0x00800190u,0x01900080u}, {0x00800080u,0x01900190u}, {0x008002b0u,0x01900190u}, {0x00800190u,0x019002b0u}, {0x01900080u,0x01900080u}, {0x019002b0u,0x01900080u},
    {0x01900190u,0x01900190u}, {0x01900080u,0x019002b0u}, {0x02b00190u,0x01900080u}, {0x02b00080u,0x01900190u}, {0x00800080u,0x02b00080u}, {0x008002b0u,0x02b00080u}, {0x00800190u,0x02b00190u}, {0x00800080u,0x02b002b0u},
    {0x01900190u,0x02b00080u}, {0x01900080u,0x02b00190u}, {0x00800190u,0x00800080u}, {0x00800080u,0x00800190u}, {0x00800190u,0x008002b0u}, {0x01900080u,0x00800080u}, {0x01900190u,0x00800190u}, {0x02b00190u,0x00800080u},
    {0x02b00080u,0x00800190u}, {0x00800080u,0x01900080u}, {0x00800190u,0x01900190u}, {0x01900190u,0x01900080u}, {0x01900080u,0x01900190u}, {0x00800190u,0x02b00080u}, {0x00800080u,0x02b00190u}, {0x01900080u,0x02b00080u},
    {0x00800080u,0x00800080u}, {0x008002b0u,0x00800080u}, {0x00800190u,0x00800190u}, {0x00800080u,0x008002b0u}, {0x01900190u,0x00800080u}, {0x01900080u,0x00800190u}, {0x019002b0u,0x00800190u}, {0x01900190u,0x008002b0u},
    {0x02b00080u,0x00800080u}, {0x02b00190u,0x00800190u}, {0x02b00080u,0x008002b0u}, {0x00800190u,0x01900080u}, {0x00800080u,0x01900190u}, {0x008002b0u,0x01900190u}, {0x00800190u,0x019002b0u}, {0x01900080u,0x01900080u},
    {0x019002b0u,0x01900080u}, {0x01900190u,0x01900190u}, {0x01900080u,0x019002b0u}, {0x02b00190u,0x01900080u}, {0x02b00080u,0x01900190u}, {0x00800080u,0x02b00080u}, {0x008002b0u,0x02b00080u}, {0x00800190u,0x02b00190u},
    {0x00800080u,0x02b002b0u}, {0x01900190u,0x02b00080u}, {0x01900080u,0x02b00190u}, {0x02b00080u,0x02b00080u}, {0x00800190u,0x00800080u}, {0x00800080u,0x00800190u}, {0x008002b0u,0x00800190u}, {0x00800190u,0x008002b0u},
    {0x01900080u,0x00800080u}, {0x019002b0u,0x00800080u}, {0x01900190u,0x00800190u}, {0x01900080u,0x008002b0u}, {0x02b00190u,0x00800080u}, {0x02b00080u,0x00800190u}, {0x00800080u,0x01900080u}, {0x008002b0u,0x01900080u},
    {0x00800190u,0x01900190u}, {0x00800080u,0x019002b0u}, {0x01900190u,0x01900080u}, {0x01900080u,0x01900190u}, {0x02b00080u,0x01900080u}, {0x00800190u,0x02b00080u}, {0x00800080u,0x02b00190u}, {0x01900080u,0x02b00080u},
    {0x00800080u,0x00800080u}, {0x00800190u,0x00800190u}, {0x00800080u,0x008002b0u}, {0x01900190u,0x00800080u}, {0x01900080u,0x00800190u}, {0x02b00080u,0x00800080u}, {0x00800190u,0x01900080u}, {0x00800080u,0x01900190u},
    {0x01900080u,0x01900080u}, {0x00800080u,0x02b00080u}, {0x02b002b0u,0x02b002b0u}, {0x00800190u,0x00800080u}, {0x00800080u,0x00800190u}, {0x008002b0u,0x00800190u}, {0x00800190u,0x008002b0u}, {0x01900080u,0x00800080u},
    {0x01900190u,0x00800190u}, {0x01900080u,0x008002b0u}, {0x02b00190u,0x00800080u}, {0x00800080u,0x01900080u}, {0x008002b0u,0x01900080u}, {0x00800190u,0x01900190u}, {0x00800080u,0x019002b0u}, {0x01900190u,0x01900080u},
    {0x01900080u,0x01900190u}, {0x02b00080u,0x01900080u}, {0x00800190u,0x02b00080u}, {0x00800080u,0x02b00190u}, {0x00800080u,0x00800080u}, {0x008002b0u,0x00800080u}, {0x00800190u,0x00800190u}, {0x00800080u,0x008002b0u},
    {0x01900190u,0x00800080u}, {0x01900080u,0x00800190u}, {0x02b00080u,0x00800080u}, {0x00800190u,0x01900080u}, {0x00800080u,0x01900190u}, {0x01900080u,0x01900080u}, {0x02b00190u,0x019002b0u}, {0x02b002b0u,0x02b00080u},
    {0x00800080u,0x00800190u}, {0x01900080u,0x00800080u}, {0x00800080u,0x01900080u}, {0x019002b0u,0x01900190u}, {0x00800080u,0x00800080u}, {0x008002b0u,0x00800080u}, {0x00800190u,0x00800190u}, {0x00800080u,0x008002b0u},
    {0x01900190u,0x00800080u}, {0x01900080u,0x00800190u}, {0x019002b0u,0x00800190u}, {0x01900190u,0x008002b0u}, {0x02b00080u,0x00800080u}, {0x02b00190u,0x00800190u}, {0x02b002b0u,0x008002b0u}, {0x00800190u,0x01900080u},
    {0x00800080u,0x01900190u}, {0x01900080u,0x01900080u}, {0x019002b0u,0x01900080u}, {0x01900190u,0x01900190u}, {0x02b00080u,0x01900190u}, {0x00800080u,0x02b00080u}, {0x008002b0u,0x02b002b0u}, {0x01900080u,0x02b00190u},
    {0x02b002b0u,0x02b002b0u}, {0x00800190u,0x00800080u}, {0x00800080u,0x00800190u}, {0x01900080u,0x00800080u}, {0x019002b0u,0x00800080u}, {0x01900190u,0x00800190u}, {0x02b00190u,0x00800080u}, {0x00800080u,0x01900080u},
    {0x008002b0u,0x01900080u}, {0x00800190u,0x01900190u}, {0x01900190u,0x01900080u}, {0x01900080u,0x01900190u}, {0x02b00080u,0x01900080u}, {0x00800190u,0x02b00080u}, {0x00800080u,0x02b00190u}, {0x01900080u,0x02b00080u},
    {0x00800080u,0x00800080u}, {0x008002b0u,0x008002b0u}, {0x02b002b0u,0x00800080u}, {0x02b00080u,0x008002b0u}, {0x02b002b0u,0x008002b0u}, {0x00800080u,0x01900190u}, {0x01900080u,0x01900080u}, {0x00800080u,0x02b002b0u},
    {0x008002b0u,0x02b002b0u}, {0x02b00080u,0x02b002b0u}, {0x00800190u,0x00800080u}, {0x00800080u,0x00800190u}, {0x008002b0u,0x00800190u}, {0x00800190u,0x008002b0u}, {0x01900080u,0x00800080u}, {0x01900190u,0x00800190u},
    {0x01900080u,0x008002b0u}, {0x02b00190u,0x00800080u}, {0x02b00080u,0x00800190u}, {0x00800080u,0x01900080u}, {0x008002b0u,0x01900080u}, {0x00800190u,0x01900190u}, {0x00800080u,0x019002b0u}, {0x01900190u,0x01900080u},
    {0x01900080u,0x01900190u}, {0x02b00080u,0x01900080u}, {0x00800190u,0x02b00080u}, {0x00800080u,0x02b00190u}, {0x01900080u,0x02b00080u}, {0x00800080u,0x00800080u}, {0x00800190u,0x00800190u}, {0x00800080u,0x008002b0u},
    {0x01900190u,0x00800080u}, {0x01900080u,0x00800190u}, {0x02b00080u,0x00800080u}, {0x00800190u,0x01900080u}, {0x00800080u,0x01900190u}, {0x01900080u,0x01900080u}, {0x02b002b0u,0x01900190u}, {0x00800080u,0x02b00080u},
    {0x00800190u,0x00800080u}, {0x00800080u,0x00800190u}, {0x01900080u,0x00800080u}, {0x00800080u,0x01900080u}, {0x01900190u,0x019002b0u}, {0x00800080u,0x00800080u}, {0x00800190u,0x00800190u}, {0x01900190u,0x00800080u},
    {0x01900080u,0x00800190u}, {0x00800190u,0x01900080u}, {0x00800080u,0x01900190u}, {0x01900080u,0x01900080u}, {0x008002b0u,0x02b002b0u}, {0x02b002b0u,0x02b002b0u}, {0x00800190u,0x00800080u}, {0x00800080u,0x00800190u},
    {0x01900080u,0x00800080u}, {0x01900190u,0x02b00190u}, {0x008002b0u,0x008002b0u}, {0x02b002b0u,0x00800080u}, {0x02b00080u,0x01900190u}, {0x00800080u,0x02b002b0u}, {0x008002b0u,0x02b002b0u}, {0x00800190u,0x00800080u},
    {0x00800080u,0x00800190u}, {0x008002b0u,0x00800190u}, {0x00800190u,0x008002b0u}, {0x01900080u,0x00800080u}, {0x019002b0u,0x00800080u}, {0x01900190u,0x00800190u}, {0x01900080u,0x008002b0u}, {0x019002b0u,0x008002b0u},
    {0x02b00190u,0x00800080u}, {0x02b00080u,0x00800190u}, {0x02b002b0u,0x00800190u}, {0x00800080u,0x01900080u}, {0x008002b0u,0x01900080u}, {0x00800190u,0x01900190u}, {0x00800080u,0x019002b0u}, {0x008002b0u,0x019002b0u},
    {0x01900190u,0x01900080u}, {0x01900080u,0x01900190u}, {0x019002b0u,0x01900190u}, {0x01900190u,0x019002b0u}, {0x02b00080u,0x01900080u}, {0x02b002b0u,0x01900080u}, {0x02b00190u,0x01900190u}, {0x00800190u,0x02b00080u},
    {0x00800080u,0x02b00190u}, {0x01900080u,0x02b00080u}, {0x01900190u,0x02b00190u}, {0x01900080u,0x02b002b0u}, {0x02b00190u,0x02b00080u}, {0x02b00080u,0x02b00190u}, {0x00800080u,0x00800080u}, {0x008002b0u,0x00800080u},
    {0x00800190u,0x00800190u}, {0x00800080u,0x008002b0u}, {0x01900190u,0x00800080u}, {0x01900080u,0x00800190u}, {0x019002b0u,0x00800190u}, {0x01900190u,0x008002b0u}, {0x02b00080u,0x00800080u}, {0x02b002b0u,0x00800080u},
    {0x02b00190u,0x00800190u}, {0x00800190u,0x01900080u}, {0x00800080u,0x01900190u}, {0x008002b0u,0x01900190u}, {0x00800190u,0x019002b0u}, {0x01900080u,0x01900080u}, {0x019002b0u,0x01900080u}, {0x01900190u,0x01900190u},
    {0x01900080u,0x019002b0u}, {0x02b00190u,0x01900080u}, {0x02b00080u,0x01900190u}, {0x00800080u,0x02b00080u}, {0x008002b0u,0x02b00080u}, {0x00800190u,0x02b00190u}, {0x00800080u,0x02b002b0u}, {0x01900190u,0x02b00080u},
    {0x01900080u,0x02b00190u}, {0x02b00080u,0x02b00080u}, {0x00800190u,0x00800080u}, {0x00800080u,0x00800190u}, {0x01900080u,0x00800080u}, {0x019002b0u,0x00800080u}, {0x01900190u,0x00800190u}, {0x01900080u,0x008002b0u},
    {0x02b00080u,0x00800190u}, {0x00800080u,0x01900080u}, {0x00800190u,0x01900190u}, {0x00800080u,0x019002b0u}, {0x01900190u,0x01900080u}, {0x01900080u,0x01900190u}, {0x02b00080u,0x01900080u}, {0x00800190u,0x02b00080u},
    {0x00800080u,0x02b00190u}, {0x00800080u,0x00800080u}, {0x008002b0u,0x00800080u}, {0x00800190u,0x00800190u}, {0x00800080u,0x008002b0u}, {0x008002b0u,0x008002b0u}, {0x01900190u,0x00800080u}, {0x01900080u,0x00800190u},
    {0x019002b0u,0x00800190u}, {0x01900190u,0x008002b0u}, {0x02b00080u,0x00800080u}, {0x02b002b0u,0x00800080u}, {0x02b00190u,0x00800190u}, {0x02b00080u,0x008002b0u}, {0x00800190u,0x01900080u}, {0x00800080u,0x01900190u},
    {0x008002b0u,0x01900190u}, {0x00800190u,0x019002b0u}, {0x01900080u,0x01900080u}, {0x019002b0u,0x01900080u}, {0x01900190u,0x01900190u}, {0x01900080u,0x019002b0u}, {0x02b00190u,0x01900080u}, {0x02b00080u,0x01900190u},
    {0x00800080u,0x02b00080u}, {0x008002b0u,0x02b00080u}, {0x00800190u,0x02b00190u}, {0x00800080u,0x02b002b0u}, {0x01900190u,0x02b00080u}, {0x01900080u,0x02b00190u}, {0x02b00080u,0x02b00080u}, {0x00800190u,0x00800080u},
    {0x00800080u,0x00800190u}, {0x008002b0u,0x00800190u}, {0x00800190u,0x008002b0u}, {0x01900080u,0x00800080u}, {0x019002b0u,0x00800080u}, {0x01900190u,0x00800190u}, {0x01900080u,0x008002b0u}, {0x02b00190u,0x00800080u},
    {0x02b00080u,0x00800190u}, {0x00800080u,0x01900080u}, {0x008002b0u,0x01900080u}, {0x00800190u,0x01900190u}, {0x00800080u,0x019002b0u}, {0x01900190u,0x01900080u}, {0x01900080u,0x01900190u}, {0x02b00080u,0x01900080u},
    {0x02b002b0u,0x019002b0u}, {0x00800190u,0x02b00080u}, {0x00800080u,0x02b00190u}, {0x01900080u,0x02b00080u}, {0x00800080u,0x00800080u}, {0x008002b0u,0x00800080u}, {0x00800190u,0x00800190u}, {0x00800080u,0x008002b0u},
    {0x01900190u,0x00800080u}, {0x01900080u,0x00800190u}, {0x02b00080u,0x00800080u}, {0x00800190u,0x01900080u}, {0x00800080u,0x01900190u}, {0x01900080u,0x01900080u}, {0x00800080u,0x02b00080u}, {0x02b00190u,0x02b00190u},
    {0x00800190u,0x00800080u}, {0x00800080u,0x00800190u}, {0x00800190u,0x008002b0u}, {0x01900080u,0x00800080u}, {0x019002b0u,0x00800080u}, {0x01900190u,0x00800190u}, {0x01900080u,0x008002b0u}, {0x02b00190u,0x00800080u},
    {0x02b00080u,0x00800190u}, {0x00800080u,0x01900080u}, {0x008002b0u,0x01900080u}, {0x00800190u,0x01900190u}, {0x00800080u,0x019002b0u}, {0x01900190u,0x01900080u}, {0x01900080u,0x01900190u}, {0x02b00080u,0x01900080u},
    {0x00800080u,0x02b00190u}, {0x01900080u,0x02b00080u}, {0x00800080u,0x00800080u}, {0x008002b0u,0x00800080u}, {0x00800190u,0x00800190u}, {0x00800080u,0x008002b0u}, {0x01900190u,0x00800080u}, {0x01900080u,0x00800190u},
    {0x02b00080u,0x00800080u}, {0x00800190u,0x01900080u}, {0x00800080u,0x01900190u}, {0x01900080u,0x01900080u}, {0x00800080u,0x02b00080u}, {0x019002b0u,0x02b00190u}, {0x00800190u,0x00800080u}, {0x00800080u,0x00800190u},
    {0x01900080u,0x00800080u}, {0x00800080u,0x01900080u}, {0x00800080u,0x00800080u}, {0x008002b0u,0x00800080u}, {0x00800190u,0x00800190u}, {0x00800080u,0x008002b0u}, {0x01900190u,0x00800080u}, {0x01900080u,0x00800190u},
    {0x019002b0u,0x00800190u}, {0x01900190u,0x008002b0u}, {0x02b00080u,0x00800080u}, {0x02b002b0u,0x00800080u}, {0x02b00190u,0x00800190u}, {0x02b00080u,0x008002b0u}, {0x00800190u,0x01900080u}, {0x00800080u,0x01900190u},
    {0x008002b0u,0x01900190u}, {0x00800190u,0x019002b0u}, {0x01900080u,0x01900080u}, {0x019002b0u,0x01900080u}, {0x01900190u,0x01900190u}, {0x01900080u,0x019002b0u}, {0x02b00190u,0x01900080u}, {0x02b00080u,0x01900190u},
    {0x00800080u,0x02b00080u}, {0x008002b0u,0x02b00080u}, {0x00800190u,0x02b00190u}, {0x00800080u,0x02b002b0u}, {0x01900190u,0x02b00080u}, {0x01900080u,0x02b00190u}, {0x00800190u,0x00800080u}, {0x00800080u,0x00800190u},
    {0x008002b0u,0x00800190u}, {0x00800190u,0x008002b0u}, {0x01900080u,0x00800080u}, {0x019002b0u,0x00800080u}, {0x01900190u,0x00800190u}, {0x01900080u,0x008002b0u}, {0x02b00190u,0x00800080u}, {0x02b00080u,0x00800190u},
    {0x00800080u,0x01900080u}, {0x008002b0u,0x01900080u}, {0x00800190u,0x01900190u}, {0x00800080u,0x019002b0u}, {0x01900190u,0x01900080u}, {0x01900080u,0x01900190u}, {0x02b00080u,0x01900080u}, {0x00800190u,0x02b00080u},
    {0x00800080u,0x02b00190u}, {0x01900080u,0x02b00080u}, {0x00800080u,0x00800080u}, {0x00800190u,0x00800190u}, {0x00800080u,0x008002b0u}, {0x01900190u,0x00800080u}, {0x01900080u,0x00800190u}, {0x02b00080u,0x00800080u},
    {0x00800190u,0x01900080u}, {0x00800080u,0x01900190u}, {0x01900080u,0x01900080u}, {0x02b00190u,0x019002b0u}, {0x00800080u,0x02b00080u}, {0x00800190u,0x00800080u}, {0x00800080u,0x00800190u}, {0x008002b0u,0x00800190u},
    {0x00800190u,0x008002b0u}, {0x01900080u,0x00800080u}, {0x019002b0u,0x00800080u}, {0x01900190u,0x00800190u}, {0x01900080u,0x008002b0u}, {0x02b00190u,0x00800080u}, {0x02b00080u,0x00800190u}, {0x00800080u,0x01900080u},
    {0x008002b0u,0x01900080u}, {0x00800190u,0x01900190u}, {0x00800080u,0x019002b0u}, {0x01900190u,0x01900080u}, {0x01900080u,0x01900190u}, {0x02b00080u,0x01900080u}, {0x00800190u,0x02b00080u}, {0x00800080u,0x02b00190u},
    {0x01900080u,0x02b00080u}, {0x00800080u,0x00800080u}, {0x008002b0u,0x00800080u}, {0x00800190u,0x00800190u}, {0x00800080u,0x008002b0u}, {0x01900190u,0x00800080u}, {0x01900080u,0x00800190u}, {0x02b00080u,0x00800080u},
    {0x00800190u,0x01900080u}, {0x00800080u,0x01900190u}, {0x01900080u,0x01900080u}, {0x00800080u,0x02b00080u}, {0x00800190u,0x00800080u}, {0x00800080u,0x00800190u}, {0x01900080u,0x00800080u}, {0x02b002b0u,0x00800190u},
    {0x00800080u,0x01900080u}, {0x00800080u,0x00800080u}, {0x008002b0u,0x00800080u}, {0x00800190u,0x00800190u}, {0x00800080u,0x008002b0u}, {0x01900190u,0x00800080u}, {0x01900080u,0x00800190u}, {0x02b00080u,0x00800080u},
    {0x00800190u,0x01900080u}, {0x00800080u,0x01900190u}, {0x01900080u,0x01900080u}, {0x019002b0u,0x019002b0u}, {0x00800080u,0x02b00080u}, {0x00800190u,0x00800080u}, {0x00800080u,0x00800190u}, {0x01900080u,0x00800080u},
    {0x00800080u,0x01900080u}, {0x00800080u,0x00800080u}, {0x01900190u,0x008002b0u}, {0x00800190u,0x02b00190u}, {0x02b00080u,0x02b002b0u}, {0x00800190u,0x00800080u}, {0x00800080u,0x00800190u}, {0x008002b0u,0x00800190u},
    {0x01900080u,0x00800080u}, {0x019002b0u,0x00800080u}, {0x01900190u,0x00800190u}, {0x01900080u,0x008002b0u}, {0x02b00190u,0x00800080u}, {0x02b00080u,0x00800190u}, {0x00800080u,0x01900080u}, {0x00800190u,0x01900190u},
    {0x00800080u,0x019002b0u}, {0x01900190u,0x01900080u}, {0x01900080u,0x01900190u}, {0x02b00080u,0x01900080u}, {0x00800080u,0x02b00190u}, {0x01900080u,0x02b00080u}, {0x00800080u,0x00800080u}, {0x008002b0u,0x00800080u},
    {0x00800190u,0x00800190u}, {0x00800080u,0x008002b0u}, {0x01900190u,0x00800080u}, {0x01900080u,0x00800190u}, {0x02b00080u,0x00800080u}, {0x00800190u,0x01900080u}, {0x00800080u,0x01900190u}, {0x01900080u,0x01900080u},
    {0x00800080u,0x02b00080u}, {0x01900190u,0x02b002b0u}, {0x00800080u,0x00800190u}, {0x01900080u,0x00800080u}, {0x00800080u,0x01900080u}, {0x019002b0u,0x01900190u}, {0x02b00190u,0x02b00080u}, {0x00800080u,0x00800080u},
    {0x00800190u,0x00800190u}, {0x00800080u,0x008002b0u}, {0x01900190u,0x00800080u}, {0x01900080u,0x00800190u}, {0x02b00080u,0x00800080u}, {0x00800190u,0x01900080u}, {0x00800080u,0x01900190u}, {0x01900080u,0x01900080u},
    {0x00800080u,0x02b00080u}, {0x00800190u,0x00800080u}, {0x00800080u,0x00800190u}, {0x01900080u,0x00800080u}, {0x00800080u,0x01900080u}, {0x008002b0u,0x019002b0u}, {0x02b00080u,0x019002b0u}, {0x019002b0u,0x02b00080u},
    {0x00800080u,0x00800080u}, {0x01900080u,0x02b00190u}, {0x00800190u,0x00800080u}, {0x00800080u,0x00800190u}, {0x01900080u,0x00800080u}, {0x02b00190u,0x01900190u}, {0x01900080u,0x02b002b0u}, {0x00800080u,0x00800080u},
    {0x02b002b0u,0x008002b0u}, {0x008002b0u,0x01900080u}, {0x02b00190u,0x02b00080u}, {0x00800080u,0x00800080u}, {0x008002b0u,0x00800080u}, {0x00800190u,0x00800190u}, {0x00800080u,0x008002b0u}, {0x01900190u,0x00800080u},
    {0x01900080u,0x00800190u}, {0x01900190u,0x008002b0u}, {0x02b00080u,0x00800080u}, {0x02b00190u,0x00800190u}, {0x00800190u,0x01900080u}, {0x00800080u,0x01900190u}, {0x01900080u,0x01900080u}, {0x019002b0u,0x01900080u},
    {0x01900190u,0x01900190u}, {0x01900080u,0x019002b0u}, {0x02b00190u,0x01900080u}, {0x00800080u,0x02b00080u}, {0x00800190u,0x02b00190u}, {0x01900190u,0x02b00080u}, {0x01900080u,0x02b00190u}, {0x00800190u,0x00800080u},
    {0x00800080u,0x00800190u}, {0x00800190u,0x008002b0u}, {0x01900080u,0x00800080u}, {0x019002b0u,0x00800080u}, {0x01900190u,0x00800190u}, {0x01900080u,0x008002b0u}, {0x02b00190u,0x00800080u}, {0x02b00080u,0x00800190u},
    {0x00800080u,0x01900080u}, {0x008002b0u,0x01900080u}, {0x00800190u,0x01900190u}, {0x00800080u,0x019002b0u}, {0x01900190u,0x01900080u}, {0x01900080u,0x01900190u}, {0x00800190u,0x02b00080u}, {0x00800080u,0x02b00190u},
    {0x01900080u,0x02b00080u}, {0x02b00190u,0x02b002b0u}, {0x00800080u,0x00800080u}, {0x00800190u,0x00800190u}, {0x008002b0u,0x008002b0u}, {0x01900190u,0x00800080u}, {0x01900080u,0x00800190u}, {0x00800190u,0x01900080u},
    {0x00800080u,0x01900190u}, {0x01900080u,0x01900080u}, {0x00800190u,0x00800080u}, {0x00800080u,0x00800190u}, {0x008002b0u,0x00800190u}, {0x00800190u,0x008002b0u}, {0x01900080u,0x00800080u}, {0x019002b0u,0x00800080u},
    {0x01900190u,0x00800190u}, {0x01900080u,0x008002b0u}, {0x02b00190u,0x00800080u}, {0x00800080u,0x01900080u}, {0x008002b0u,0x01900080u}, {0x00800190u,0x01900190u}, {0x00800080u,0x019002b0u}, {0x01900190u,0x01900080u},
    {0x01900080u,0x01900190u}, {0x02b00080u,0x01900080u}, {0x00800190u,0x02b00080u}, {0x00800080u,0x02b00190u}, {0x01900080u,0x02b00080u}, {0x00800080u,0x00800080u}, {0x008002b0u,0x00800080u}, {0x00800190u,0x00800190u},
    {0x00800080u,0x008002b0u}, {0x01900190u,0x00800080u}, {0x01900080u,0x00800190u}, {0x02b00080u,0x00800080u}, {0x00800190u,0x01900080u}, {0x00800080u,0x01900190u}, {0x01900080u,0x01900080u}, {0x00800080u,0x02b00080u},
    {0x008002b0u,0x02b002b0u}, {0x00800190u,0x00800080u}, {0x00800080u,0x00800190u}, {0x01900080u,0x00800080u}, {0x02b00190u,0x008002b0u}, {0x00800080u,0x01900080u}, {0x00800080u,0x00800080u}, {0x00800190u,0x00800190u},
    {0x01900190u,0x00800080u}, {0x01900080u,0x00800190u}, {0x00800190u,0x01900080u}, {0x00800080u,0x01900190u}, {0x01900080u,0x01900080u}, {0x02b002b0u,0x02b00080u}, {0x00800190u,0x00800080u}, {0x00800080u,0x00800190u},
    {0x00800080u,0x01900080u}, {0x02b00190u,0x01900190u}, {0x02b002b0u,0x00800080u}, {0x01900080u,0x019002b0u}, {0x019002b0u,0x019002b0u}, {0x008002b0u,0x02b00080u}, {0x02b002b0u,0x02b00080u}, {0x00800190u,0x00800080u},
    {0x00800080u,0x00800190u}, {0x00800190u,0x008002b0u}, {0x01900080u,0x00800080u}, {0x019002b0u,0x00800080u}, {0x01900190u,0x00800190u}, {0x01900080u,0x008002b0u}, {0x02b00080u,0x00800190u}, {0x00800080u,0x01900080u},
    {0x008002b0u,0x01900080u}, {0x00800190u,0x01900190u}, {0x00800080u,0x019002b0u}, {0x01900190u,0x01900080u}, {0x01900080u,0x01900190u}, {0x02b00080u,0x01900080u}, {0x00800190u,0x02b00080u}, {0x00800080u,0x02b00190u},
    {0x01900080u,0x02b00080u}, {0x00800080u,0x00800080u}, {0x00800190u,0x00800190u}, {0x01900190u,0x00800080u}, {0x01900080u,0x00800190u}, {0x00800190u,0x01900080u}, {0x00800080u,0x01900190u}, {0x01900080u,0x01900080u},
    {0x019002b0u,0x019002b0u}, {0x00800190u,0x00800080u}, {0x00800080u,0x00800190u}, {0x01900080u,0x00800080u}, {0x00800080u,0x01900080u}, {0x02b002b0u,0x02b00190u}, {0x00800080u,0x00800080u}, {0x008002b0u,0x00800080u},
    {0x00800190u,0x00800190u}, {0x00800080u,0x008002b0u}, {0x01900190u,0x00800080u}, {0x01900080u,0x00800190u}, {0x02b00080u,0x00800080u}, {0x00800190u,0x01900080u}, {0x00800080u,0x01900190u}, {0x01900080u,0x01900080u},
    {0x00800080u,0x02b00080u}, {0x019002b0u,0x02b00190u}, {0x00800190u,0x00800080u}, {0x00800080u,0x00800190u}, {0x01900080u,0x00800080u}, {0x00800080u,0x01900080u}, {0x01900080u,0x02b002b0u}, {0x02b00190u,0x02b00080u},
    {0x00800080u,0x00800080u}, {0x008002b0u,0x01900190u}, {0x02b00080u,0x01900190u}, {0x00800190u,0x00800080u}, {0x00800080u,0x00800190u}, {0x01900080u,0x00800080u}, {0x02b002b0u,0x00800190u}, {0x00800080u,0x01900080u},
    {0x02b00190u,0x02b002b0u}, {0x00800080u,0x00800080u}, {0x00800190u,0x019002b0u}, {0x019002b0u,0x01900080u}, {0x01900080u,0x02b00080u}, {0x00800080u,0x00800080u}, {0x00800190u,0x00800190u}, {0x008002b0u,0x008002b0u},
    {0x01900080u,0x00800190u}, {0x02b002b0u,0x00800080u}, {0x02b002b0u,0x008002b0u}, {0x00800190u,0x01900080u}, {0x00800080u,0x01900190u}, {0x01900080u,0x01900080u}, {0x02b002b0u,0x02b00080u}, {0x02b002b0u,0x02b002b0u},
    {0x00800080u,0x01900080u}, {0x02b00190u,0x01900190u}, {0x008002b0u,0x00800080u}, {0x008002b0u,0x008002b0u}, {0x02b002b0u,0x00800080u}, {0x02b00080u,0x008002b0u}, {0x02b002b0u,0x008002b0u}, {0x008002b0u,0x02b00080u},
    {0x00800080u,0x02b002b0u}, {0x008002b0u,0x02b002b0u}, {0x02b00080u,0x02b002b0u}, {0x00800190u,0x00800080u}, {0x00800080u,0x00800190u}, {0x01900080u,0x00800080u}, {0x00800080u,0x01900080u}, {0x00800190u,0x02b002b0u},
    {0x02b00080u,0x02b00190u}, {0x00800080u,0x00800080u}, {0x01900190u,0x008002b0u}, {0x01900190u,0x01900080u}, {0x008002b0u,0x008002b0u}, {0x02b00080u,0x008002b0u}, {0x02b002b0u,0x02b00080u}, {0x01900080u,0x01900190u},
    {0x008002b0u,0x02b00190u}, {0x00800080u,0x008002b0u}, {0x008002b0u,0x008002b0u}, {0x02b00080u,0x00800080u}, {0x02b002b0u,0x00800080u}, {0x02b00080u,0x008002b0u}, {0x00800080u,0x02b002b0u}, {0x02b002b0u,0x02b002b0u},
};
static __device__ const __align__(16) uint2 iq2s_p1_sm60[1024] = {
    {0x00800080u,0x00800080u}, {0x00800080u,0x00800080u}, {0x00800080u,0x00800080u}, {0x00800080u,0x00800080u}, {0x00800080u,0x00800080u}, {0x00800080u,0x00800080u}, {0x00800080u,0x00800080u}, {0x00800080u,0x00800080u},
    {0x00800080u,0x00800080u}, {0x00800080u,0x00800080u}, {0x00800080u,0x00800080u}, {0x00800080u,0x00800080u}, {0x00800080u,0x00800080u}, {0x00800080u,0x00800080u}, {0x00800080u,0x00800080u}, {0x00800080u,0x00800080u},
    {0x00800080u,0x00800080u}, {0x00800080u,0x00800080u}, {0x00800080u,0x00800080u}, {0x00800080u,0x00800080u}, {0x00800080u,0x00800080u}, {0x00800080u,0x00800080u}, {0x00800080u,0x00800080u}, {0x00800080u,0x00800080u},
    {0x00800080u,0x00800080u}, {0x00800080u,0x00800080u}, {0x00800080u,0x00800080u}, {0x00800080u,0x00800080u}, {0x00800080u,0x00800080u}, {0x00800080u,0x00800080u}, {0x00800080u,0x00800080u}, {0x00800080u,0x00800080u},
    {0x00800080u,0x00800080u}, {0x00800080u,0x00800080u}, {0x00800190u,0x00800080u}, {0x00800190u,0x00800080u}, {0x00800190u,0x00800080u}, {0x00800190u,0x00800080u}, {0x00800190u,0x00800080u}, {0x00800190u,0x00800080u},
    {0x00800190u,0x00800080u}, {0x00800190u,0x00800080u}, {0x00800190u,0x00800080u}, {0x00800190u,0x00800080u}, {0x00800190u,0x00800080u}, {0x00800190u,0x00800080u}, {0x00800190u,0x00800080u}, {0x00800190u,0x00800080u},
    {0x00800190u,0x00800080u}, {0x00800190u,0x00800080u}, {0x00800190u,0x00800080u}, {0x00800190u,0x00800080u}, {0x00800190u,0x00800080u}, {0x00800190u,0x00800080u}, {0x00800190u,0x00800080u}, {0x00800190u,0x00800080u},
    {0x00800190u,0x00800080u}, {0x00800190u,0x00800080u}, {0x00800190u,0x00800080u}, {0x00800190u,0x00800080u}, {0x00800190u,0x00800080u}, {0x00800190u,0x00800080u}, {0x008002b0u,0x00800080u}, {0x008002b0u,0x00800080u},
    {0x008002b0u,0x00800080u}, {0x008002b0u,0x00800080u}, {0x008002b0u,0x00800080u}, {0x008002b0u,0x00800080u}, {0x008002b0u,0x00800080u}, {0x008002b0u,0x00800080u}, {0x008002b0u,0x00800080u}, {0x008002b0u,0x00800080u},
    {0x008002b0u,0x00800080u}, {0x008002b0u,0x00800080u}, {0x008002b0u,0x00800080u}, {0x008002b0u,0x00800080u}, {0x008002b0u,0x00800080u}, {0x008002b0u,0x00800080u}, {0x008002b0u,0x00800080u}, {0x008002b0u,0x00800080u},
    {0x008002b0u,0x00800080u}, {0x00800080u,0x00800190u}, {0x00800080u,0x00800190u}, {0x00800080u,0x00800190u}, {0x00800080u,0x00800190u}, {0x00800080u,0x00800190u}, {0x00800080u,0x00800190u}, {0x00800080u,0x00800190u},
    {0x00800080u,0x00800190u}, {0x00800080u,0x00800190u}, {0x00800080u,0x00800190u}, {0x00800080u,0x00800190u}, {0x00800080u,0x00800190u}, {0x00800080u,0x00800190u}, {0x00800080u,0x00800190u}, {0x00800080u,0x00800190u},
    {0x00800080u,0x00800190u}, {0x00800080u,0x00800190u}, {0x00800080u,0x00800190u}, {0x00800080u,0x00800190u}, {0x00800080u,0x00800190u}, {0x00800080u,0x00800190u}, {0x00800080u,0x00800190u}, {0x00800080u,0x00800190u},
    {0x00800080u,0x00800190u}, {0x00800080u,0x00800190u}, {0x00800080u,0x00800190u}, {0x00800080u,0x00800190u}, {0x00800080u,0x00800190u}, {0x00800080u,0x00800190u}, {0x00800080u,0x00800190u}, {0x00800080u,0x00800190u},
    {0x00800080u,0x00800190u}, {0x00800080u,0x00800190u}, {0x00800190u,0x00800190u}, {0x00800190u,0x00800190u}, {0x00800190u,0x00800190u}, {0x00800190u,0x00800190u}, {0x00800190u,0x00800190u}, {0x00800190u,0x00800190u},
    {0x00800190u,0x00800190u}, {0x00800190u,0x00800190u}, {0x00800190u,0x00800190u}, {0x00800190u,0x00800190u}, {0x00800190u,0x00800190u}, {0x00800190u,0x00800190u}, {0x00800190u,0x00800190u}, {0x00800190u,0x00800190u},
    {0x00800190u,0x00800190u}, {0x00800190u,0x00800190u}, {0x00800190u,0x00800190u}, {0x00800190u,0x00800190u}, {0x00800190u,0x00800190u}, {0x00800190u,0x00800190u}, {0x00800190u,0x00800190u}, {0x00800190u,0x00800190u},
    {0x00800190u,0x00800190u}, {0x00800190u,0x00800190u}, {0x00800190u,0x00800190u}, {0x00800190u,0x00800190u}, {0x00800190u,0x00800190u}, {0x00800190u,0x00800190u}, {0x00800190u,0x00800190u}, {0x008002b0u,0x00800190u},
    {0x008002b0u,0x00800190u}, {0x008002b0u,0x00800190u}, {0x008002b0u,0x00800190u}, {0x008002b0u,0x00800190u}, {0x008002b0u,0x00800190u}, {0x008002b0u,0x00800190u}, {0x008002b0u,0x00800190u}, {0x008002b0u,0x00800190u},
    {0x008002b0u,0x00800190u}, {0x008002b0u,0x00800190u}, {0x008002b0u,0x00800190u}, {0x008002b0u,0x00800190u}, {0x008002b0u,0x00800190u}, {0x008002b0u,0x00800190u}, {0x00800080u,0x008002b0u}, {0x00800080u,0x008002b0u},
    {0x00800080u,0x008002b0u}, {0x00800080u,0x008002b0u}, {0x00800080u,0x008002b0u}, {0x00800080u,0x008002b0u}, {0x00800080u,0x008002b0u}, {0x00800080u,0x008002b0u}, {0x00800080u,0x008002b0u}, {0x00800080u,0x008002b0u},
    {0x00800080u,0x008002b0u}, {0x00800080u,0x008002b0u}, {0x00800080u,0x008002b0u}, {0x00800080u,0x008002b0u}, {0x00800080u,0x008002b0u}, {0x00800080u,0x008002b0u}, {0x00800080u,0x008002b0u}, {0x00800080u,0x008002b0u},
    {0x00800080u,0x008002b0u}, {0x00800080u,0x008002b0u}, {0x00800080u,0x008002b0u}, {0x00800080u,0x008002b0u}, {0x00800080u,0x008002b0u}, {0x00800080u,0x008002b0u}, {0x00800080u,0x008002b0u}, {0x00800190u,0x008002b0u},
    {0x00800190u,0x008002b0u}, {0x00800190u,0x008002b0u}, {0x00800190u,0x008002b0u}, {0x00800190u,0x008002b0u}, {0x00800190u,0x008002b0u}, {0x00800190u,0x008002b0u}, {0x00800190u,0x008002b0u}, {0x00800190u,0x008002b0u},
    {0x00800190u,0x008002b0u}, {0x00800190u,0x008002b0u}, {0x00800190u,0x008002b0u}, {0x00800190u,0x008002b0u}, {0x00800190u,0x008002b0u}, {0x00800190u,0x008002b0u}, {0x008002b0u,0x008002b0u}, {0x008002b0u,0x008002b0u},
    {0x008002b0u,0x008002b0u}, {0x008002b0u,0x008002b0u}, {0x008002b0u,0x008002b0u}, {0x008002b0u,0x008002b0u}, {0x008002b0u,0x008002b0u}, {0x008002b0u,0x008002b0u}, {0x01900080u,0x00800080u}, {0x01900080u,0x00800080u},
    {0x01900080u,0x00800080u}, {0x01900080u,0x00800080u}, {0x01900080u,0x00800080u}, {0x01900080u,0x00800080u}, {0x01900080u,0x00800080u}, {0x01900080u,0x00800080u}, {0x01900080u,0x00800080u}, {0x01900080u,0x00800080u},
    {0x01900080u,0x00800080u}, {0x01900080u,0x00800080u}, {0x01900080u,0x00800080u}, {0x01900080u,0x00800080u}, {0x01900080u,0x00800080u}, {0x01900080u,0x00800080u}, {0x01900080u,0x00800080u}, {0x01900080u,0x00800080u},
    {0x01900080u,0x00800080u}, {0x01900080u,0x00800080u}, {0x01900080u,0x00800080u}, {0x01900080u,0x00800080u}, {0x01900080u,0x00800080u}, {0x01900080u,0x00800080u}, {0x01900080u,0x00800080u}, {0x01900080u,0x00800080u},
    {0x01900080u,0x00800080u}, {0x01900080u,0x00800080u}, {0x01900080u,0x00800080u}, {0x01900080u,0x00800080u}, {0x01900080u,0x00800080u}, {0x01900190u,0x00800080u}, {0x01900190u,0x00800080u}, {0x01900190u,0x00800080u},
    {0x01900190u,0x00800080u}, {0x01900190u,0x00800080u}, {0x01900190u,0x00800080u}, {0x01900190u,0x00800080u}, {0x01900190u,0x00800080u}, {0x01900190u,0x00800080u}, {0x01900190u,0x00800080u}, {0x01900190u,0x00800080u},
    {0x01900190u,0x00800080u}, {0x01900190u,0x00800080u}, {0x01900190u,0x00800080u}, {0x01900190u,0x00800080u}, {0x01900190u,0x00800080u}, {0x01900190u,0x00800080u}, {0x01900190u,0x00800080u}, {0x01900190u,0x00800080u},
    {0x01900190u,0x00800080u}, {0x01900190u,0x00800080u}, {0x01900190u,0x00800080u}, {0x01900190u,0x00800080u}, {0x01900190u,0x00800080u}, {0x01900190u,0x00800080u}, {0x01900190u,0x00800080u}, {0x01900190u,0x00800080u},
    {0x01900190u,0x00800080u}, {0x01900190u,0x00800080u}, {0x019002b0u,0x00800080u}, {0x019002b0u,0x00800080u}, {0x019002b0u,0x00800080u}, {0x019002b0u,0x00800080u}, {0x019002b0u,0x00800080u}, {0x019002b0u,0x00800080u},
    {0x019002b0u,0x00800080u}, {0x019002b0u,0x00800080u}, {0x019002b0u,0x00800080u}, {0x019002b0u,0x00800080u}, {0x019002b0u,0x00800080u}, {0x019002b0u,0x00800080u}, {0x019002b0u,0x00800080u}, {0x019002b0u,0x00800080u},
    {0x01900080u,0x00800190u}, {0x01900080u,0x00800190u}, {0x01900080u,0x00800190u}, {0x01900080u,0x00800190u}, {0x01900080u,0x00800190u}, {0x01900080u,0x00800190u}, {0x01900080u,0x00800190u}, {0x01900080u,0x00800190u},
    {0x01900080u,0x00800190u}, {0x01900080u,0x00800190u}, {0x01900080u,0x00800190u}, {0x01900080u,0x00800190u}, {0x01900080u,0x00800190u}, {0x01900080u,0x00800190u}, {0x01900080u,0x00800190u}, {0x01900080u,0x00800190u},
    {0x01900080u,0x00800190u}, {0x01900080u,0x00800190u}, {0x01900080u,0x00800190u}, {0x01900080u,0x00800190u}, {0x01900080u,0x00800190u}, {0x01900080u,0x00800190u}, {0x01900080u,0x00800190u}, {0x01900080u,0x00800190u},
    {0x01900080u,0x00800190u}, {0x01900080u,0x00800190u}, {0x01900080u,0x00800190u}, {0x01900080u,0x00800190u}, {0x01900190u,0x00800190u}, {0x01900190u,0x00800190u}, {0x01900190u,0x00800190u}, {0x01900190u,0x00800190u},
    {0x01900190u,0x00800190u}, {0x01900190u,0x00800190u}, {0x01900190u,0x00800190u}, {0x01900190u,0x00800190u}, {0x01900190u,0x00800190u}, {0x01900190u,0x00800190u}, {0x01900190u,0x00800190u}, {0x01900190u,0x00800190u},
    {0x01900190u,0x00800190u}, {0x01900190u,0x00800190u}, {0x01900190u,0x00800190u}, {0x01900190u,0x00800190u}, {0x01900190u,0x00800190u}, {0x01900190u,0x00800190u}, {0x01900190u,0x00800190u}, {0x01900190u,0x00800190u},
    {0x019002b0u,0x00800190u}, {0x019002b0u,0x00800190u}, {0x019002b0u,0x00800190u}, {0x019002b0u,0x00800190u}, {0x019002b0u,0x00800190u}, {0x019002b0u,0x00800190u}, {0x019002b0u,0x00800190u}, {0x019002b0u,0x00800190u},
    {0x019002b0u,0x00800190u}, {0x019002b0u,0x00800190u}, {0x019002b0u,0x00800190u}, {0x01900080u,0x008002b0u}, {0x01900080u,0x008002b0u}, {0x01900080u,0x008002b0u}, {0x01900080u,0x008002b0u}, {0x01900080u,0x008002b0u},
    {0x01900080u,0x008002b0u}, {0x01900080u,0x008002b0u}, {0x01900080u,0x008002b0u}, {0x01900080u,0x008002b0u}, {0x01900080u,0x008002b0u}, {0x01900080u,0x008002b0u}, {0x01900080u,0x008002b0u}, {0x01900080u,0x008002b0u},
    {0x01900080u,0x008002b0u}, {0x01900080u,0x008002b0u}, {0x01900080u,0x008002b0u}, {0x01900080u,0x008002b0u}, {0x01900190u,0x008002b0u}, {0x01900190u,0x008002b0u}, {0x01900190u,0x008002b0u}, {0x01900190u,0x008002b0u},
    {0x01900190u,0x008002b0u}, {0x01900190u,0x008002b0u}, {0x01900190u,0x008002b0u}, {0x01900190u,0x008002b0u}, {0x01900190u,0x008002b0u}, {0x01900190u,0x008002b0u}, {0x01900190u,0x008002b0u}, {0x01900190u,0x008002b0u},
    {0x019002b0u,0x008002b0u}, {0x019002b0u,0x008002b0u}, {0x019002b0u,0x008002b0u}, {0x019002b0u,0x008002b0u}, {0x02b00080u,0x00800080u}, {0x02b00080u,0x00800080u}, {0x02b00080u,0x00800080u}, {0x02b00080u,0x00800080u},
    {0x02b00080u,0x00800080u}, {0x02b00080u,0x00800080u}, {0x02b00080u,0x00800080u}, {0x02b00080u,0x00800080u}, {0x02b00080u,0x00800080u}, {0x02b00080u,0x00800080u}, {0x02b00080u,0x00800080u}, {0x02b00080u,0x00800080u},
    {0x02b00080u,0x00800080u}, {0x02b00080u,0x00800080u}, {0x02b00080u,0x00800080u}, {0x02b00080u,0x00800080u}, {0x02b00080u,0x00800080u}, {0x02b00080u,0x00800080u}, {0x02b00080u,0x00800080u}, {0x02b00080u,0x00800080u},
    {0x02b00080u,0x00800080u}, {0x02b00190u,0x00800080u}, {0x02b00190u,0x00800080u}, {0x02b00190u,0x00800080u}, {0x02b00190u,0x00800080u}, {0x02b00190u,0x00800080u}, {0x02b00190u,0x00800080u}, {0x02b00190u,0x00800080u},
    {0x02b00190u,0x00800080u}, {0x02b00190u,0x00800080u}, {0x02b00190u,0x00800080u}, {0x02b00190u,0x00800080u}, {0x02b00190u,0x00800080u}, {0x02b00190u,0x00800080u}, {0x02b00190u,0x00800080u}, {0x02b00190u,0x00800080u},
    {0x02b002b0u,0x00800080u}, {0x02b002b0u,0x00800080u}, {0x02b002b0u,0x00800080u}, {0x02b002b0u,0x00800080u}, {0x02b002b0u,0x00800080u}, {0x02b002b0u,0x00800080u}, {0x02b002b0u,0x00800080u}, {0x02b002b0u,0x00800080u},
    {0x02b002b0u,0x00800080u}, {0x02b002b0u,0x00800080u}, {0x02b00080u,0x00800190u}, {0x02b00080u,0x00800190u}, {0x02b00080u,0x00800190u}, {0x02b00080u,0x00800190u}, {0x02b00080u,0x00800190u}, {0x02b00080u,0x00800190u},
    {0x02b00080u,0x00800190u}, {0x02b00080u,0x00800190u}, {0x02b00080u,0x00800190u}, {0x02b00080u,0x00800190u}, {0x02b00080u,0x00800190u}, {0x02b00080u,0x00800190u}, {0x02b00080u,0x00800190u}, {0x02b00080u,0x00800190u},
    {0x02b00080u,0x00800190u}, {0x02b00080u,0x00800190u}, {0x02b00080u,0x00800190u}, {0x02b00080u,0x00800190u}, {0x02b00080u,0x00800190u}, {0x02b00190u,0x00800190u}, {0x02b00190u,0x00800190u}, {0x02b00190u,0x00800190u},
    {0x02b00190u,0x00800190u}, {0x02b00190u,0x00800190u}, {0x02b00190u,0x00800190u}, {0x02b00190u,0x00800190u}, {0x02b00190u,0x00800190u}, {0x02b00190u,0x00800190u}, {0x02b00190u,0x00800190u}, {0x02b00190u,0x00800190u},
    {0x02b002b0u,0x00800190u}, {0x02b002b0u,0x00800190u}, {0x02b002b0u,0x00800190u}, {0x02b002b0u,0x00800190u}, {0x02b002b0u,0x00800190u}, {0x02b00080u,0x008002b0u}, {0x02b00080u,0x008002b0u}, {0x02b00080u,0x008002b0u},
    {0x02b00080u,0x008002b0u}, {0x02b00080u,0x008002b0u}, {0x02b00080u,0x008002b0u}, {0x02b00080u,0x008002b0u}, {0x02b00080u,0x008002b0u}, {0x02b00080u,0x008002b0u}, {0x02b00190u,0x008002b0u}, {0x02b00190u,0x008002b0u},
    {0x02b00190u,0x008002b0u}, {0x02b00190u,0x008002b0u}, {0x02b002b0u,0x008002b0u}, {0x02b002b0u,0x008002b0u}, {0x02b002b0u,0x008002b0u}, {0x02b002b0u,0x008002b0u}, {0x02b002b0u,0x008002b0u}, {0x00800080u,0x01900080u},
    {0x00800080u,0x01900080u}, {0x00800080u,0x01900080u}, {0x00800080u,0x01900080u}, {0x00800080u,0x01900080u}, {0x00800080u,0x01900080u}, {0x00800080u,0x01900080u}, {0x00800080u,0x01900080u}, {0x00800080u,0x01900080u},
    {0x00800080u,0x01900080u}, {0x00800080u,0x01900080u}, {0x00800080u,0x01900080u}, {0x00800080u,0x01900080u}, {0x00800080u,0x01900080u}, {0x00800080u,0x01900080u}, {0x00800080u,0x01900080u}, {0x00800080u,0x01900080u},
    {0x00800080u,0x01900080u}, {0x00800080u,0x01900080u}, {0x00800080u,0x01900080u}, {0x00800080u,0x01900080u}, {0x00800080u,0x01900080u}, {0x00800080u,0x01900080u}, {0x00800080u,0x01900080u}, {0x00800080u,0x01900080u},
    {0x00800080u,0x01900080u}, {0x00800080u,0x01900080u}, {0x00800080u,0x01900080u}, {0x00800080u,0x01900080u}, {0x00800080u,0x01900080u}, {0x00800080u,0x01900080u}, {0x00800190u,0x01900080u}, {0x00800190u,0x01900080u},
    {0x00800190u,0x01900080u}, {0x00800190u,0x01900080u}, {0x00800190u,0x01900080u}, {0x00800190u,0x01900080u}, {0x00800190u,0x01900080u}, {0x00800190u,0x01900080u}, {0x00800190u,0x01900080u}, {0x00800190u,0x01900080u},
    {0x00800190u,0x01900080u}, {0x00800190u,0x01900080u}, {0x00800190u,0x01900080u}, {0x00800190u,0x01900080u}, {0x00800190u,0x01900080u}, {0x00800190u,0x01900080u}, {0x00800190u,0x01900080u}, {0x00800190u,0x01900080u},
    {0x00800190u,0x01900080u}, {0x00800190u,0x01900080u}, {0x00800190u,0x01900080u}, {0x00800190u,0x01900080u}, {0x00800190u,0x01900080u}, {0x00800190u,0x01900080u}, {0x00800190u,0x01900080u}, {0x00800190u,0x01900080u},
    {0x00800190u,0x01900080u}, {0x00800190u,0x01900080u}, {0x008002b0u,0x01900080u}, {0x008002b0u,0x01900080u}, {0x008002b0u,0x01900080u}, {0x008002b0u,0x01900080u}, {0x008002b0u,0x01900080u}, {0x008002b0u,0x01900080u},
    {0x008002b0u,0x01900080u}, {0x008002b0u,0x01900080u}, {0x008002b0u,0x01900080u}, {0x008002b0u,0x01900080u}, {0x008002b0u,0x01900080u}, {0x008002b0u,0x01900080u}, {0x008002b0u,0x01900080u}, {0x008002b0u,0x01900080u},
    {0x008002b0u,0x01900080u}, {0x00800080u,0x01900190u}, {0x00800080u,0x01900190u}, {0x00800080u,0x01900190u}, {0x00800080u,0x01900190u}, {0x00800080u,0x01900190u}, {0x00800080u,0x01900190u}, {0x00800080u,0x01900190u},
    {0x00800080u,0x01900190u}, {0x00800080u,0x01900190u}, {0x00800080u,0x01900190u}, {0x00800080u,0x01900190u}, {0x00800080u,0x01900190u}, {0x00800080u,0x01900190u}, {0x00800080u,0x01900190u}, {0x00800080u,0x01900190u},
    {0x00800080u,0x01900190u}, {0x00800080u,0x01900190u}, {0x00800080u,0x01900190u}, {0x00800080u,0x01900190u}, {0x00800080u,0x01900190u}, {0x00800080u,0x01900190u}, {0x00800080u,0x01900190u}, {0x00800080u,0x01900190u},
    {0x00800080u,0x01900190u}, {0x00800080u,0x01900190u}, {0x00800080u,0x01900190u}, {0x00800080u,0x01900190u}, {0x00800080u,0x01900190u}, {0x00800080u,0x01900190u}, {0x00800080u,0x01900190u}, {0x00800190u,0x01900190u},
    {0x00800190u,0x01900190u}, {0x00800190u,0x01900190u}, {0x00800190u,0x01900190u}, {0x00800190u,0x01900190u}, {0x00800190u,0x01900190u}, {0x00800190u,0x01900190u}, {0x00800190u,0x01900190u}, {0x00800190u,0x01900190u},
    {0x00800190u,0x01900190u}, {0x00800190u,0x01900190u}, {0x00800190u,0x01900190u}, {0x00800190u,0x01900190u}, {0x00800190u,0x01900190u}, {0x00800190u,0x01900190u}, {0x00800190u,0x01900190u}, {0x00800190u,0x01900190u},
    {0x00800190u,0x01900190u}, {0x00800190u,0x01900190u}, {0x00800190u,0x01900190u}, {0x00800190u,0x01900190u}, {0x008002b0u,0x01900190u}, {0x008002b0u,0x01900190u}, {0x008002b0u,0x01900190u}, {0x008002b0u,0x01900190u},
    {0x008002b0u,0x01900190u}, {0x008002b0u,0x01900190u}, {0x008002b0u,0x01900190u}, {0x008002b0u,0x01900190u}, {0x008002b0u,0x01900190u}, {0x008002b0u,0x01900190u}, {0x008002b0u,0x01900190u}, {0x008002b0u,0x01900190u},
    {0x00800080u,0x019002b0u}, {0x00800080u,0x019002b0u}, {0x00800080u,0x019002b0u}, {0x00800080u,0x019002b0u}, {0x00800080u,0x019002b0u}, {0x00800080u,0x019002b0u}, {0x00800080u,0x019002b0u}, {0x00800080u,0x019002b0u},
    {0x00800080u,0x019002b0u}, {0x00800080u,0x019002b0u}, {0x00800080u,0x019002b0u}, {0x00800080u,0x019002b0u}, {0x00800080u,0x019002b0u}, {0x00800080u,0x019002b0u}, {0x00800080u,0x019002b0u}, {0x00800080u,0x019002b0u},
    {0x00800080u,0x019002b0u}, {0x00800080u,0x019002b0u}, {0x00800190u,0x019002b0u}, {0x00800190u,0x019002b0u}, {0x00800190u,0x019002b0u}, {0x00800190u,0x019002b0u}, {0x00800190u,0x019002b0u}, {0x00800190u,0x019002b0u},
    {0x00800190u,0x019002b0u}, {0x00800190u,0x019002b0u}, {0x00800190u,0x019002b0u}, {0x00800190u,0x019002b0u}, {0x00800190u,0x019002b0u}, {0x00800190u,0x019002b0u}, {0x008002b0u,0x019002b0u}, {0x008002b0u,0x019002b0u},
    {0x008002b0u,0x019002b0u}, {0x008002b0u,0x019002b0u}, {0x01900080u,0x01900080u}, {0x01900080u,0x01900080u}, {0x01900080u,0x01900080u}, {0x01900080u,0x01900080u}, {0x01900080u,0x01900080u}, {0x01900080u,0x01900080u},
    {0x01900080u,0x01900080u}, {0x01900080u,0x01900080u}, {0x01900080u,0x01900080u}, {0x01900080u,0x01900080u}, {0x01900080u,0x01900080u}, {0x01900080u,0x01900080u}, {0x01900080u,0x01900080u}, {0x01900080u,0x01900080u},
    {0x01900080u,0x01900080u}, {0x01900080u,0x01900080u}, {0x01900080u,0x01900080u}, {0x01900080u,0x01900080u}, {0x01900080u,0x01900080u}, {0x01900080u,0x01900080u}, {0x01900080u,0x01900080u}, {0x01900080u,0x01900080u},
    {0x01900080u,0x01900080u}, {0x01900080u,0x01900080u}, {0x01900080u,0x01900080u}, {0x01900080u,0x01900080u}, {0x01900080u,0x01900080u}, {0x01900080u,0x01900080u}, {0x01900190u,0x01900080u}, {0x01900190u,0x01900080u},
    {0x01900190u,0x01900080u}, {0x01900190u,0x01900080u}, {0x01900190u,0x01900080u}, {0x01900190u,0x01900080u}, {0x01900190u,0x01900080u}, {0x01900190u,0x01900080u}, {0x01900190u,0x01900080u}, {0x01900190u,0x01900080u},
    {0x01900190u,0x01900080u}, {0x01900190u,0x01900080u}, {0x01900190u,0x01900080u}, {0x01900190u,0x01900080u}, {0x01900190u,0x01900080u}, {0x01900190u,0x01900080u}, {0x01900190u,0x01900080u}, {0x01900190u,0x01900080u},
    {0x01900190u,0x01900080u}, {0x01900190u,0x01900080u}, {0x019002b0u,0x01900080u}, {0x019002b0u,0x01900080u}, {0x019002b0u,0x01900080u}, {0x019002b0u,0x01900080u}, {0x019002b0u,0x01900080u}, {0x019002b0u,0x01900080u},
    {0x019002b0u,0x01900080u}, {0x019002b0u,0x01900080u}, {0x019002b0u,0x01900080u}, {0x019002b0u,0x01900080u}, {0x019002b0u,0x01900080u}, {0x01900080u,0x01900190u}, {0x01900080u,0x01900190u}, {0x01900080u,0x01900190u},
    {0x01900080u,0x01900190u}, {0x01900080u,0x01900190u}, {0x01900080u,0x01900190u}, {0x01900080u,0x01900190u}, {0x01900080u,0x01900190u}, {0x01900080u,0x01900190u}, {0x01900080u,0x01900190u}, {0x01900080u,0x01900190u},
    {0x01900080u,0x01900190u}, {0x01900080u,0x01900190u}, {0x01900080u,0x01900190u}, {0x01900080u,0x01900190u}, {0x01900080u,0x01900190u}, {0x01900080u,0x01900190u}, {0x01900080u,0x01900190u}, {0x01900080u,0x01900190u},
    {0x01900080u,0x01900190u}, {0x01900190u,0x01900190u}, {0x01900190u,0x01900190u}, {0x01900190u,0x01900190u}, {0x01900190u,0x01900190u}, {0x01900190u,0x01900190u}, {0x01900190u,0x01900190u}, {0x01900190u,0x01900190u},
    {0x01900190u,0x01900190u}, {0x01900190u,0x01900190u}, {0x01900190u,0x01900190u}, {0x01900190u,0x01900190u}, {0x019002b0u,0x01900190u}, {0x019002b0u,0x01900190u}, {0x019002b0u,0x01900190u}, {0x019002b0u,0x01900190u},
    {0x019002b0u,0x01900190u}, {0x01900080u,0x019002b0u}, {0x01900080u,0x019002b0u}, {0x01900080u,0x019002b0u}, {0x01900080u,0x019002b0u}, {0x01900080u,0x019002b0u}, {0x01900080u,0x019002b0u}, {0x01900080u,0x019002b0u},
    {0x01900080u,0x019002b0u}, {0x01900080u,0x019002b0u}, {0x01900080u,0x019002b0u}, {0x01900080u,0x019002b0u}, {0x01900080u,0x019002b0u}, {0x01900190u,0x019002b0u}, {0x01900190u,0x019002b0u}, {0x01900190u,0x019002b0u},
    {0x01900190u,0x019002b0u}, {0x019002b0u,0x019002b0u}, {0x019002b0u,0x019002b0u}, {0x019002b0u,0x019002b0u}, {0x019002b0u,0x019002b0u}, {0x02b00080u,0x01900080u}, {0x02b00080u,0x01900080u}, {0x02b00080u,0x01900080u},
    {0x02b00080u,0x01900080u}, {0x02b00080u,0x01900080u}, {0x02b00080u,0x01900080u}, {0x02b00080u,0x01900080u}, {0x02b00080u,0x01900080u}, {0x02b00080u,0x01900080u}, {0x02b00080u,0x01900080u}, {0x02b00080u,0x01900080u},
    {0x02b00080u,0x01900080u}, {0x02b00080u,0x01900080u}, {0x02b00080u,0x01900080u}, {0x02b00080u,0x01900080u}, {0x02b00080u,0x01900080u}, {0x02b00080u,0x01900080u}, {0x02b00190u,0x01900080u}, {0x02b00190u,0x01900080u},
    {0x02b00190u,0x01900080u}, {0x02b00190u,0x01900080u}, {0x02b00190u,0x01900080u}, {0x02b00190u,0x01900080u}, {0x02b00190u,0x01900080u}, {0x02b00190u,0x01900080u}, {0x02b00190u,0x01900080u}, {0x02b00190u,0x01900080u},
    {0x02b00190u,0x01900080u}, {0x02b00190u,0x01900080u}, {0x02b002b0u,0x01900080u}, {0x02b002b0u,0x01900080u}, {0x02b002b0u,0x01900080u}, {0x02b002b0u,0x01900080u}, {0x02b002b0u,0x01900080u}, {0x02b00080u,0x01900190u},
    {0x02b00080u,0x01900190u}, {0x02b00080u,0x01900190u}, {0x02b00080u,0x01900190u}, {0x02b00080u,0x01900190u}, {0x02b00080u,0x01900190u}, {0x02b00080u,0x01900190u}, {0x02b00080u,0x01900190u}, {0x02b00080u,0x01900190u},
    {0x02b00080u,0x01900190u}, {0x02b00190u,0x01900190u}, {0x02b00190u,0x01900190u}, {0x02b00190u,0x01900190u}, {0x02b00190u,0x01900190u}, {0x02b00190u,0x01900190u}, {0x02b00190u,0x01900190u}, {0x02b00190u,0x01900190u},
    {0x02b002b0u,0x01900190u}, {0x02b002b0u,0x01900190u}, {0x02b00080u,0x019002b0u}, {0x02b00080u,0x019002b0u}, {0x02b00080u,0x019002b0u}, {0x02b00080u,0x019002b0u}, {0x02b00080u,0x019002b0u}, {0x02b00190u,0x019002b0u},
    {0x02b00190u,0x019002b0u}, {0x02b002b0u,0x019002b0u}, {0x02b002b0u,0x019002b0u}, {0x00800080u,0x02b00080u}, {0x00800080u,0x02b00080u}, {0x00800080u,0x02b00080u}, {0x00800080u,0x02b00080u}, {0x00800080u,0x02b00080u},
    {0x00800080u,0x02b00080u}, {0x00800080u,0x02b00080u}, {0x00800080u,0x02b00080u}, {0x00800080u,0x02b00080u}, {0x00800080u,0x02b00080u}, {0x00800080u,0x02b00080u}, {0x00800080u,0x02b00080u}, {0x00800080u,0x02b00080u},
    {0x00800080u,0x02b00080u}, {0x00800080u,0x02b00080u}, {0x00800080u,0x02b00080u}, {0x00800080u,0x02b00080u}, {0x00800080u,0x02b00080u}, {0x00800080u,0x02b00080u}, {0x00800080u,0x02b00080u}, {0x00800190u,0x02b00080u},
    {0x00800190u,0x02b00080u}, {0x00800190u,0x02b00080u}, {0x00800190u,0x02b00080u}, {0x00800190u,0x02b00080u}, {0x00800190u,0x02b00080u}, {0x00800190u,0x02b00080u}, {0x00800190u,0x02b00080u}, {0x00800190u,0x02b00080u},
    {0x00800190u,0x02b00080u}, {0x00800190u,0x02b00080u}, {0x00800190u,0x02b00080u}, {0x00800190u,0x02b00080u}, {0x00800190u,0x02b00080u}, {0x00800190u,0x02b00080u}, {0x00800190u,0x02b00080u}, {0x00800190u,0x02b00080u},
    {0x00800190u,0x02b00080u}, {0x00800190u,0x02b00080u}, {0x008002b0u,0x02b00080u}, {0x008002b0u,0x02b00080u}, {0x008002b0u,0x02b00080u}, {0x008002b0u,0x02b00080u}, {0x008002b0u,0x02b00080u}, {0x008002b0u,0x02b00080u},
    {0x008002b0u,0x02b00080u}, {0x008002b0u,0x02b00080u}, {0x00800080u,0x02b00190u}, {0x00800080u,0x02b00190u}, {0x00800080u,0x02b00190u}, {0x00800080u,0x02b00190u}, {0x00800080u,0x02b00190u}, {0x00800080u,0x02b00190u},
    {0x00800080u,0x02b00190u}, {0x00800080u,0x02b00190u}, {0x00800080u,0x02b00190u}, {0x00800080u,0x02b00190u}, {0x00800080u,0x02b00190u}, {0x00800080u,0x02b00190u}, {0x00800080u,0x02b00190u}, {0x00800080u,0x02b00190u},
    {0x00800080u,0x02b00190u}, {0x00800080u,0x02b00190u}, {0x00800080u,0x02b00190u}, {0x00800080u,0x02b00190u}, {0x00800080u,0x02b00190u}, {0x00800190u,0x02b00190u}, {0x00800190u,0x02b00190u}, {0x00800190u,0x02b00190u},
    {0x00800190u,0x02b00190u}, {0x00800190u,0x02b00190u}, {0x00800190u,0x02b00190u}, {0x00800190u,0x02b00190u}, {0x00800190u,0x02b00190u}, {0x00800190u,0x02b00190u}, {0x00800190u,0x02b00190u}, {0x00800190u,0x02b00190u},
    {0x00800190u,0x02b00190u}, {0x008002b0u,0x02b00190u}, {0x008002b0u,0x02b00190u}, {0x008002b0u,0x02b00190u}, {0x008002b0u,0x02b00190u}, {0x008002b0u,0x02b00190u}, {0x00800080u,0x02b002b0u}, {0x00800080u,0x02b002b0u},
    {0x00800080u,0x02b002b0u}, {0x00800080u,0x02b002b0u}, {0x00800080u,0x02b002b0u}, {0x00800080u,0x02b002b0u}, {0x00800080u,0x02b002b0u}, {0x00800080u,0x02b002b0u}, {0x00800190u,0x02b002b0u}, {0x00800190u,0x02b002b0u},
    {0x00800190u,0x02b002b0u}, {0x00800190u,0x02b002b0u}, {0x008002b0u,0x02b002b0u}, {0x008002b0u,0x02b002b0u}, {0x008002b0u,0x02b002b0u}, {0x008002b0u,0x02b002b0u}, {0x008002b0u,0x02b002b0u}, {0x01900080u,0x02b00080u},
    {0x01900080u,0x02b00080u}, {0x01900080u,0x02b00080u}, {0x01900080u,0x02b00080u}, {0x01900080u,0x02b00080u}, {0x01900080u,0x02b00080u}, {0x01900080u,0x02b00080u}, {0x01900080u,0x02b00080u}, {0x01900080u,0x02b00080u},
    {0x01900080u,0x02b00080u}, {0x01900080u,0x02b00080u}, {0x01900080u,0x02b00080u}, {0x01900080u,0x02b00080u}, {0x01900080u,0x02b00080u}, {0x01900080u,0x02b00080u}, {0x01900080u,0x02b00080u}, {0x01900080u,0x02b00080u},
    {0x01900080u,0x02b00080u}, {0x01900190u,0x02b00080u}, {0x01900190u,0x02b00080u}, {0x01900190u,0x02b00080u}, {0x01900190u,0x02b00080u}, {0x01900190u,0x02b00080u}, {0x01900190u,0x02b00080u}, {0x01900190u,0x02b00080u},
    {0x01900190u,0x02b00080u}, {0x019002b0u,0x02b00080u}, {0x019002b0u,0x02b00080u}, {0x019002b0u,0x02b00080u}, {0x019002b0u,0x02b00080u}, {0x019002b0u,0x02b00080u}, {0x01900080u,0x02b00190u}, {0x01900080u,0x02b00190u},
    {0x01900080u,0x02b00190u}, {0x01900080u,0x02b00190u}, {0x01900080u,0x02b00190u}, {0x01900080u,0x02b00190u}, {0x01900080u,0x02b00190u}, {0x01900080u,0x02b00190u}, {0x01900080u,0x02b00190u}, {0x01900080u,0x02b00190u},
    {0x01900080u,0x02b00190u}, {0x01900080u,0x02b00190u}, {0x01900190u,0x02b00190u}, {0x01900190u,0x02b00190u}, {0x01900190u,0x02b00190u}, {0x01900190u,0x02b00190u}, {0x01900190u,0x02b00190u}, {0x01900190u,0x02b00190u},
    {0x019002b0u,0x02b00190u}, {0x019002b0u,0x02b00190u}, {0x019002b0u,0x02b00190u}, {0x01900080u,0x02b002b0u}, {0x01900080u,0x02b002b0u}, {0x01900080u,0x02b002b0u}, {0x01900080u,0x02b002b0u}, {0x01900080u,0x02b002b0u},
    {0x01900080u,0x02b002b0u}, {0x01900190u,0x02b002b0u}, {0x01900190u,0x02b002b0u}, {0x01900190u,0x02b002b0u}, {0x019002b0u,0x02b002b0u}, {0x02b00080u,0x02b00080u}, {0x02b00080u,0x02b00080u}, {0x02b00080u,0x02b00080u},
    {0x02b00080u,0x02b00080u}, {0x02b00080u,0x02b00080u}, {0x02b00080u,0x02b00080u}, {0x02b00080u,0x02b00080u}, {0x02b00080u,0x02b00080u}, {0x02b00080u,0x02b00080u}, {0x02b00080u,0x02b00080u}, {0x02b00080u,0x02b00080u},
    {0x02b00190u,0x02b00080u}, {0x02b00190u,0x02b00080u}, {0x02b002b0u,0x02b00080u}, {0x02b002b0u,0x02b00080u}, {0x02b002b0u,0x02b00080u}, {0x02b002b0u,0x02b00080u}, {0x02b002b0u,0x02b00080u}, {0x02b002b0u,0x02b00080u},
    {0x02b002b0u,0x02b00080u}, {0x02b002b0u,0x02b00080u}, {0x02b002b0u,0x02b00080u}, {0x02b00080u,0x02b00190u}, {0x02b00080u,0x02b00190u}, {0x02b00080u,0x02b00190u}, {0x02b00080u,0x02b00190u}, {0x02b00080u,0x02b00190u},
    {0x02b00080u,0x02b00190u}, {0x02b00190u,0x02b00190u}, {0x02b00190u,0x02b00190u}, {0x02b002b0u,0x02b00190u}, {0x02b00080u,0x02b002b0u}, {0x02b00080u,0x02b002b0u}, {0x02b00080u,0x02b002b0u}, {0x02b00190u,0x02b002b0u},
    {0x02b00190u,0x02b002b0u}, {0x02b002b0u,0x02b002b0u}, {0x02b002b0u,0x02b002b0u}, {0x02b002b0u,0x02b002b0u}, {0x02b002b0u,0x02b002b0u}, {0x02b002b0u,0x02b002b0u}, {0x02b002b0u,0x02b002b0u}, {0x02b002b0u,0x02b002b0u},
};
static __device__ const __align__(16) uint2 iq3xxs_p_sm60[256] = {
    {0x00400040u,0x00400040u}, {0x00400140u,0x00400040u}, {0x00400240u,0x00400040u}, {0x004000c0u,0x004000c0u}, {0x004001c0u,0x004000c0u}, {0x004003e0u,0x004000c0u}, {0x00400040u,0x00400140u}, {0x00400140u,0x00400140u},
    {0x004000c0u,0x004001c0u}, {0x00400140u,0x00400240u}, {0x004001c0u,0x004003e0u}, {0x004002c0u,0x004003e0u}, {0x00c000c0u,0x00400040u}, {0x00c001c0u,0x00400040u}, {0x00c00040u,0x004000c0u}, {0x00c00140u,0x004000c0u},
    {0x00c000c0u,0x00400140u}, {0x00c002c0u,0x00400140u}, {0x00c00040u,0x004001c0u}, {0x00c00140u,0x004001c0u}, {0x00c000c0u,0x00400240u}, {0x00c00240u,0x004002c0u}, {0x00c00040u,0x004003e0u}, {0x01400040u,0x00400040u},
    {0x01400140u,0x00400040u}, {0x01400240u,0x00400040u}, {0x014000c0u,0x004000c0u}, {0x01400040u,0x00400140u}, {0x01400140u,0x00400140u}, {0x014000c0u,0x004001c0u}, {0x014001c0u,0x004001c0u}, {0x014003e0u,0x004001c0u},
    {0x014000c0u,0x004002c0u}, {0x014003e0u,0x004002c0u}, {0x014002c0u,0x004003e0u}, {0x01c000c0u,0x00400040u}, {0x01c003e0u,0x00400040u}, {0x01c00040u,0x004000c0u}, {0x01c00140u,0x004000c0u}, {0x01c002c0u,0x00400140u},
    {0x01c00040u,0x004003e0u}, {0x024001c0u,0x004000c0u}, {0x024003e0u,0x004001c0u}, {0x02400240u,0x00400240u}, {0x024003e0u,0x004002c0u}, {0x024001c0u,0x004003e0u}, {0x024002c0u,0x004003e0u}, {0x02c000c0u,0x00400040u},
    {0x02c003e0u,0x00400040u}, {0x02c00140u,0x004001c0u}, {0x02c00140u,0x004002c0u}, {0x034002c0u,0x004001c0u}, {0x03400240u,0x00400340u}, {0x03e00040u,0x004000c0u}, {0x03e00240u,0x004000c0u}, {0x03e00340u,0x004000c0u},
    {0x03e001c0u,0x00400240u}, {0x03e000c0u,0x00400340u}, {0x004000c0u,0x00c00040u}, {0x004001c0u,0x00c00040u}, {0x00400040u,0x00c000c0u}, {0x00400140u,0x00c000c0u}, {0x004000c0u,0x00c00140u}, {0x004001c0u,0x00c00140u},
    {0x00400040u,0x00c001c0u}, {0x00400140u,0x00c001c0u}, {0x00400240u,0x00c001c0u}, {0x004003e0u,0x00c00240u}, {0x00400040u,0x00c002c0u}, {0x00c00040u,0x00c00040u}, {0x00c00140u,0x00c00040u}, {0x00c000c0u,0x00c000c0u},
    {0x00c00040u,0x00c00140u}, {0x00c00140u,0x00c00140u}, {0x014000c0u,0x00c00040u}, {0x014001c0u,0x00c00040u}, {0x01400040u,0x00c000c0u}, {0x01400140u,0x00c000c0u}, {0x014000c0u,0x00c00140u}, {0x01400040u,0x00c001c0u},
    {0x01400140u,0x00c003e0u}, {0x01c00040u,0x00c00040u}, {0x01c00140u,0x00c00040u}, {0x01c00040u,0x00c00140u}, {0x01c000c0u,0x00c001c0u}, {0x01c00340u,0x00c00240u}, {0x01c00340u,0x00c00340u}, {0x024000c0u,0x00c00040u},
    {0x024002c0u,0x00c00040u}, {0x02400040u,0x00c002c0u}, {0x02c00040u,0x00c00140u}, {0x02c00240u,0x00c00140u}, {0x02c00340u,0x00c00240u}, {0x02c000c0u,0x00c003e0u}, {0x034002c0u,0x00c00040u}, {0x03e00140u,0x00c00140u},
    {0x03e00040u,0x00c00240u}, {0x00400040u,0x01400040u}, {0x00400140u,0x01400040u}, {0x004000c0u,0x014000c0u}, {0x004001c0u,0x014000c0u}, {0x00400040u,0x01400140u}, {0x00400140u,0x01400140u}, {0x00400340u,0x01400140u},
    {0x004000c0u,0x014001c0u}, {0x00400140u,0x01400240u}, {0x00c000c0u,0x01400040u}, {0x00c001c0u,0x01400040u}, {0x00c002c0u,0x01400040u}, {0x00c00040u,0x014000c0u}, {0x00c00140u,0x014000c0u}, {0x00c000c0u,0x01400140u},
    {0x00c00040u,0x014001c0u}, {0x00c001c0u,0x01400340u}, {0x00c003e0u,0x01400340u}, {0x00c00040u,0x014003e0u}, {0x01400040u,0x01400040u}, {0x01400140u,0x01400040u}, {0x014000c0u,0x014000c0u}, {0x014003e0u,0x014000c0u},
    {0x01400040u,0x01400140u}, {0x01400140u,0x01400140u}, {0x014003e0u,0x014001c0u}, {0x01400040u,0x01400240u}, {0x014002c0u,0x014002c0u}, {0x01c000c0u,0x01400040u}, {0x01c00040u,0x014000c0u}, {0x01c00240u,0x014000c0u},
    {0x01c00040u,0x014003e0u}, {0x01c00240u,0x014003e0u}, {0x024002c0u,0x014001c0u}, {0x024001c0u,0x014002c0u}, {0x02c001c0u,0x01400040u}, {0x02c003e0u,0x01400140u}, {0x02c000c0u,0x01400240u}, {0x02c00240u,0x014003e0u},
    {0x03e000c0u,0x01400040u}, {0x03e001c0u,0x01400040u}, {0x03e00340u,0x014000c0u}, {0x03e002c0u,0x01400240u}, {0x004000c0u,0x01c00040u}, {0x00400040u,0x01c000c0u}, {0x00400140u,0x01c000c0u}, {0x004000c0u,0x01c00140u},
    {0x004001c0u,0x01c00140u}, {0x00400040u,0x01c002c0u}, {0x004002c0u,0x01c00340u}, {0x00400140u,0x01c003e0u}, {0x00c00040u,0x01c00040u}, {0x00c00140u,0x01c00040u}, {0x00c00040u,0x01c00140u}, {0x00c000c0u,0x01c001c0u},
    {0x00c00240u,0x01c00240u}, {0x00c00340u,0x01c00240u}, {0x014000c0u,0x01c00040u}, {0x014001c0u,0x01c00040u}, {0x01400040u,0x01c000c0u}, {0x014002c0u,0x01c00140u}, {0x01400140u,0x01c002c0u}, {0x01400140u,0x01c003e0u},
    {0x01c000c0u,0x01c000c0u}, {0x01c001c0u,0x01c001c0u}, {0x02400040u,0x01c001c0u}, {0x024003e0u,0x01c00240u}, {0x02400140u,0x01c003e0u}, {0x02c00040u,0x01c00040u}, {0x02c00340u,0x01c00040u}, {0x02c00140u,0x01c00140u},
    {0x02c002c0u,0x01c002c0u}, {0x03400240u,0x01c000c0u}, {0x03400340u,0x01c001c0u}, {0x034001c0u,0x01c00340u}, {0x03e001c0u,0x01c001c0u}, {0x03e00040u,0x01c00340u}, {0x00400240u,0x02400040u}, {0x004003e0u,0x024000c0u},
    {0x004002c0u,0x024001c0u}, {0x004003e0u,0x024001c0u}, {0x004001c0u,0x024002c0u}, {0x004003e0u,0x024002c0u}, {0x00c00240u,0x024003e0u}, {0x01400040u,0x02400140u}, {0x014003e0u,0x024001c0u}, {0x01400040u,0x02400240u},
    {0x01400040u,0x02400340u}, {0x01400340u,0x02400340u}, {0x01c003e0u,0x02400040u}, {0x01c002c0u,0x02400240u}, {0x02400240u,0x02400040u}, {0x024000c0u,0x024002c0u}, {0x02400240u,0x02400340u}, {0x02c002c0u,0x02400140u},
    {0x02c001c0u,0x02400240u}, {0x02c00040u,0x024003e0u}, {0x03e002c0u,0x02400040u}, {0x03e00040u,0x024000c0u}, {0x03e00140u,0x024000c0u}, {0x03e00040u,0x024001c0u}, {0x00400140u,0x02c000c0u}, {0x004000c0u,0x02c00240u},
    {0x00400040u,0x02c003e0u}, {0x00c00040u,0x02c00040u}, {0x00c00340u,0x02c00040u}, {0x00c00340u,0x02c00140u}, {0x00c002c0u,0x02c002c0u}, {0x01400240u,0x02c000c0u}, {0x01400140u,0x02c001c0u}, {0x01400140u,0x02c003e0u},
    {0x01c00140u,0x02c00040u}, {0x01c001c0u,0x02c002c0u}, {0x02400040u,0x02c000c0u}, {0x024001c0u,0x02c00140u}, {0x024003e0u,0x02c00140u}, {0x02400140u,0x02c003e0u}, {0x02c00140u,0x02c00040u}, {0x02c000c0u,0x02c001c0u},
    {0x03400040u,0x02c002c0u}, {0x03e00240u,0x02c00140u}, {0x03e00140u,0x02c00240u}, {0x00400240u,0x03400140u}, {0x00400240u,0x03400240u}, {0x00400340u,0x03400240u}, {0x00400240u,0x03400340u}, {0x00c000c0u,0x03400140u},
    {0x00c000c0u,0x03400340u}, {0x014003e0u,0x034000c0u}, {0x01400240u,0x03400340u}, {0x01c00040u,0x034001c0u}, {0x01c00340u,0x034001c0u}, {0x02400240u,0x03400240u}, {0x02c002c0u,0x03400040u}, {0x02c00140u,0x034002c0u},
    {0x034001c0u,0x034001c0u}, {0x03e001c0u,0x03400040u}, {0x03e000c0u,0x03400140u}, {0x004001c0u,0x03e00040u}, {0x004002c0u,0x03e00040u}, {0x004003e0u,0x03e00040u}, {0x00400040u,0x03e000c0u}, {0x00400140u,0x03e001c0u},
    {0x00400140u,0x03e002c0u}, {0x00c00340u,0x03e00140u}, {0x00c00040u,0x03e00240u}, {0x01400140u,0x03e000c0u}, {0x014002c0u,0x03e00240u}, {0x01400140u,0x03e002c0u}, {0x01c00040u,0x03e00040u}, {0x01c002c0u,0x03e000c0u},
    {0x01c001c0u,0x03e001c0u}, {0x01c00040u,0x03e00340u}, {0x024000c0u,0x03e00140u}, {0x024000c0u,0x03e00240u}, {0x02c00040u,0x03e00040u}, {0x02c00140u,0x03e00040u}, {0x02c00240u,0x03e00140u}, {0x03400040u,0x03e001c0u},
};
static __device__ const __align__(16) uint2 iq3s_p_sm60[512] = {
    {0x00100010u,0x00100010u}, {0x00100030u,0x00100010u}, {0x00100050u,0x00100010u}, {0x001000b0u,0x00100010u}, {0x001000f0u,0x00100010u}, {0x00100010u,0x00100030u}, {0x00100030u,0x00100030u}, {0x00100050u,0x00100030u},
    {0x00100090u,0x00100030u}, {0x001000d0u,0x00100030u}, {0x00100010u,0x00100050u}, {0x00100030u,0x00100050u}, {0x001000b0u,0x00100050u}, {0x00100070u,0x00100070u}, {0x00100010u,0x00100090u}, {0x00100050u,0x00100090u},
    {0x001000b0u,0x00100090u}, {0x001000f0u,0x00100090u}, {0x00100030u,0x001000b0u}, {0x00100070u,0x001000b0u}, {0x00100010u,0x001000d0u}, {0x00100050u,0x001000d0u}, {0x00100030u,0x001000f0u}, {0x00100090u,0x001000f0u},
    {0x001000f0u,0x001000f0u}, {0x00300010u,0x00100010u}, {0x00300030u,0x00100010u}, {0x00300050u,0x00100010u}, {0x00300090u,0x00100010u}, {0x00300010u,0x00100030u}, {0x00300030u,0x00100030u}, {0x003000b0u,0x00100030u},
    {0x00300010u,0x00100050u}, {0x00300070u,0x00100050u}, {0x003000f0u,0x00100050u}, {0x00300030u,0x00100070u}, {0x003000b0u,0x00100070u}, {0x00300090u,0x00100090u}, {0x00300030u,0x001000d0u}, {0x003000b0u,0x001000d0u},
    {0x00300050u,0x001000f0u}, {0x00500010u,0x00100010u}, {0x00500030u,0x00100010u}, {0x005000b0u,0x00100010u}, {0x005000f0u,0x00100010u}, {0x00500010u,0x00100030u}, {0x00500070u,0x00100030u}, {0x005000d0u,0x00100030u},
    {0x00500030u,0x00100050u}, {0x005000b0u,0x00100050u}, {0x00500010u,0x00100070u}, {0x00500090u,0x00100070u}, {0x00500050u,0x00100090u}, {0x005000b0u,0x00100090u}, {0x005000f0u,0x00100090u}, {0x00500030u,0x001000b0u},
    {0x00500070u,0x001000b0u}, {0x00500010u,0x001000f0u}, {0x00500070u,0x001000f0u}, {0x00700070u,0x00100010u}, {0x00700030u,0x00100030u}, {0x007000b0u,0x00100030u}, {0x00700010u,0x00100050u}, {0x00700050u,0x00100050u},
    {0x00700030u,0x00100070u}, {0x00700070u,0x00100070u}, {0x007000d0u,0x00100070u}, {0x00700090u,0x00100090u}, {0x00700010u,0x001000b0u}, {0x00700050u,0x001000b0u}, {0x007000f0u,0x001000d0u}, {0x00700030u,0x001000f0u},
    {0x007000b0u,0x001000f0u}, {0x00900010u,0x00100010u}, {0x00900070u,0x00100030u}, {0x009000f0u,0x00100030u}, {0x00900030u,0x00100050u}, {0x00900090u,0x00100050u}, {0x00900050u,0x00100070u}, {0x00900010u,0x00100090u},
    {0x00900070u,0x00100090u}, {0x00900030u,0x001000b0u}, {0x00900010u,0x001000f0u}, {0x00b00050u,0x00100010u}, {0x00b00090u,0x00100010u}, {0x00b00010u,0x00100050u}, {0x00b00050u,0x00100050u}, {0x00b000d0u,0x00100050u},
    {0x00b00070u,0x00100070u}, {0x00b00030u,0x00100090u}, {0x00b000b0u,0x00100090u}, {0x00b000f0u,0x00100090u}, {0x00b000d0u,0x001000d0u}, {0x00b00070u,0x001000f0u}, {0x00d000d0u,0x00100010u}, {0x00d00030u,0x00100030u},
    {0x00d00070u,0x00100030u}, {0x00d00030u,0x00100070u}, {0x00d00050u,0x001000b0u}, {0x00d00030u,0x001000f0u}, {0x00f00010u,0x00100010u}, {0x00f00050u,0x00100010u}, {0x00f00090u,0x00100010u}, {0x00f00010u,0x00100050u},
    {0x00f00050u,0x00100050u}, {0x00f000d0u,0x00100050u}, {0x00f00070u,0x00100070u}, {0x00f00010u,0x001000b0u}, {0x00f00090u,0x001000b0u}, {0x00100010u,0x00300010u}, {0x00100030u,0x00300010u}, {0x00100050u,0x00300010u},
    {0x00100090u,0x00300010u}, {0x00100010u,0x00300030u}, {0x00100030u,0x00300030u}, {0x00100070u,0x00300030u}, {0x001000b0u,0x00300030u}, {0x001000f0u,0x00300030u}, {0x00100010u,0x00300050u}, {0x00100050u,0x00300050u},
    {0x00100030u,0x00300070u}, {0x00100090u,0x00300070u}, {0x001000d0u,0x00300070u}, {0x00100090u,0x003000b0u}, {0x001000d0u,0x003000b0u}, {0x00100030u,0x003000d0u}, {0x00100050u,0x003000f0u}, {0x00300010u,0x00300010u},
    {0x00300030u,0x00300010u}, {0x00300070u,0x00300010u}, {0x003000d0u,0x00300010u}, {0x00300010u,0x00300030u}, {0x00300090u,0x00300030u}, {0x00300030u,0x00300050u}, {0x00300010u,0x00300070u}, {0x00300070u,0x00300070u},
    {0x00300030u,0x00300090u}, {0x00300010u,0x003000b0u}, {0x00300050u,0x003000b0u}, {0x00300010u,0x003000f0u}, {0x003000d0u,0x003000f0u}, {0x00500010u,0x00300010u}, {0x00500050u,0x00300030u}, {0x005000b0u,0x00300030u},
    {0x005000f0u,0x00300030u}, {0x00500010u,0x00300050u}, {0x00500090u,0x00300050u}, {0x00500050u,0x00300070u}, {0x00500010u,0x00300090u}, {0x00500070u,0x00300090u}, {0x005000b0u,0x003000b0u}, {0x00500010u,0x003000d0u},
    {0x00500050u,0x003000f0u}, {0x00700030u,0x00300010u}, {0x00700090u,0x00300010u}, {0x007000f0u,0x00300010u}, {0x00700010u,0x00300030u}, {0x00700070u,0x00300030u}, {0x00700030u,0x00300050u}, {0x007000f0u,0x00300050u},
    {0x00700010u,0x00300070u}, {0x00700090u,0x00300070u}, {0x00700030u,0x00300090u}, {0x00700050u,0x003000d0u}, {0x00700010u,0x003000f0u}, {0x00900070u,0x00300010u}, {0x009000b0u,0x00300010u}, {0x00900050u,0x00300030u},
    {0x00900090u,0x00300030u}, {0x00900030u,0x00300070u}, {0x00900070u,0x00300070u}, {0x00900050u,0x00300090u}, {0x009000d0u,0x00300090u}, {0x00900010u,0x003000b0u}, {0x00900090u,0x003000b0u}, {0x00b00030u,0x00300010u},
    {0x00b00010u,0x00300030u}, {0x00b00070u,0x00300030u}, {0x00b00030u,0x00300050u}, {0x00b00010u,0x00300070u}, {0x00b00050u,0x00300070u}, {0x00b00030u,0x003000b0u}, {0x00d00010u,0x00300050u}, {0x00d00090u,0x00300050u},
    {0x00d000f0u,0x00300050u}, {0x00d00090u,0x00300090u}, {0x00d000d0u,0x00300090u}, {0x00f00030u,0x00300010u}, {0x00f00070u,0x00300010u}, {0x00f00010u,0x00300030u}, {0x00f00050u,0x00300030u}, {0x00f00030u,0x00300050u},
    {0x00f000b0u,0x00300070u}, {0x00f00030u,0x00300090u}, {0x00f00050u,0x003000d0u}, {0x00f00010u,0x003000f0u}, {0x00100010u,0x00500010u}, {0x00100030u,0x00500010u}, {0x00100070u,0x00500010u}, {0x001000b0u,0x00500010u},
    {0x001000f0u,0x00500010u}, {0x00100010u,0x00500030u}, {0x00100050u,0x00500030u}, {0x00100090u,0x00500030u}, {0x001000d0u,0x00500030u}, {0x00100030u,0x00500050u}, {0x00100070u,0x00500050u}, {0x001000f0u,0x00500050u},
    {0x00100010u,0x00500070u}, {0x00100050u,0x00500070u}, {0x00100030u,0x00500090u}, {0x00100070u,0x00500090u}, {0x001000b0u,0x00500090u}, {0x00100010u,0x005000b0u}, {0x00100050u,0x005000b0u}, {0x001000f0u,0x005000d0u},
    {0x00100010u,0x005000f0u}, {0x00100070u,0x005000f0u}, {0x001000b0u,0x005000f0u}, {0x00300010u,0x00500010u}, {0x00300050u,0x00500010u}, {0x00300010u,0x00500030u}, {0x00300070u,0x00500030u}, {0x003000f0u,0x00500030u},
    {0x00300050u,0x00500050u}, {0x003000b0u,0x00500050u}, {0x00300030u,0x00500070u}, {0x00300090u,0x00500070u}, {0x00300050u,0x00500090u}, {0x00300030u,0x005000b0u}, {0x00500030u,0x00500010u}, {0x00500090u,0x00500010u},
    {0x005000f0u,0x00500010u}, {0x00500030u,0x00500050u}, {0x00500070u,0x00500050u}, {0x00500010u,0x00500070u}, {0x005000f0u,0x00500070u}, {0x00500030u,0x00500090u}, {0x00500070u,0x005000b0u}, {0x005000f0u,0x005000b0u},
    {0x00500030u,0x005000f0u}, {0x00500090u,0x005000f0u}, {0x00700010u,0x00500010u}, {0x00700050u,0x00500010u}, {0x007000b0u,0x00500010u}, {0x00700030u,0x00500030u}, {0x00700050u,0x00500050u}, {0x00700090u,0x00500050u},
    {0x00700030u,0x00500070u}, {0x00700070u,0x00500070u}, {0x00700050u,0x00500090u}, {0x00700010u,0x005000b0u}, {0x007000d0u,0x005000d0u}, {0x00900030u,0x00500010u}, {0x009000f0u,0x00500010u}, {0x00900010u,0x00500050u},
    {0x00900070u,0x00500050u}, {0x00900050u,0x00500070u}, {0x009000b0u,0x00500070u}, {0x00900030u,0x00500090u}, {0x00900050u,0x005000f0u}, {0x009000b0u,0x005000f0u}, {0x00b00090u,0x00500010u}, {0x00b00030u,0x00500030u},
    {0x00b00050u,0x00500050u}, {0x00b000f0u,0x00500070u}, {0x00b00010u,0x00500090u}, {0x00b00070u,0x005000b0u}, {0x00b00010u,0x005000f0u}, {0x00d00010u,0x00500010u}, {0x00d00050u,0x00500010u}, {0x00d000f0u,0x00500010u},
    {0x00d00030u,0x00500050u}, {0x00d000b0u,0x005000b0u}, {0x00d00030u,0x005000d0u}, {0x00f000b0u,0x00500010u}, {0x00f00030u,0x00500030u}, {0x00f000d0u,0x00500050u}, {0x00f00010u,0x00500070u}, {0x00f00070u,0x00500090u},
    {0x00f00010u,0x005000b0u}, {0x00100050u,0x00700010u}, {0x00100030u,0x00700030u}, {0x00100070u,0x00700030u}, {0x001000b0u,0x00700030u}, {0x001000f0u,0x00700030u}, {0x00100050u,0x00700050u}, {0x00100030u,0x00700070u},
    {0x00100070u,0x00700070u}, {0x001000b0u,0x00700070u}, {0x00100050u,0x00700090u}, {0x00100090u,0x00700090u}, {0x001000f0u,0x00700090u}, {0x00100030u,0x007000b0u}, {0x00100070u,0x007000d0u}, {0x00100030u,0x007000f0u},
    {0x00300030u,0x00700010u}, {0x00300070u,0x00700010u}, {0x003000b0u,0x00700010u}, {0x00300090u,0x00700030u}, {0x00300030u,0x00700050u}, {0x00300070u,0x00700050u}, {0x00300010u,0x00700090u}, {0x00300010u,0x007000d0u},
    {0x00300050u,0x007000f0u}, {0x003000d0u,0x007000f0u}, {0x00500010u,0x00700010u}, {0x00500050u,0x00700030u}, {0x00500010u,0x00700050u}, {0x00500050u,0x00700070u}, {0x00500090u,0x00700070u}, {0x00500010u,0x007000b0u},
    {0x00700030u,0x00700010u}, {0x00700010u,0x00700030u}, {0x00700090u,0x00700030u}, {0x00700030u,0x00700050u}, {0x00700070u,0x00700050u}, {0x007000f0u,0x00700050u}, {0x00700010u,0x00700070u}, {0x00700030u,0x00700090u},
    {0x00700070u,0x00700090u}, {0x007000f0u,0x00700090u}, {0x007000b0u,0x007000b0u}, {0x00700070u,0x007000f0u}, {0x00900070u,0x00700010u}, {0x00900030u,0x00700030u}, {0x009000d0u,0x00700030u}, {0x00900050u,0x00700050u},
    {0x00900030u,0x00700070u}, {0x00900050u,0x007000b0u}, {0x00900010u,0x007000d0u}, {0x00900090u,0x007000d0u}, {0x00b00030u,0x00700010u}, {0x00b00010u,0x00700030u}, {0x00b00050u,0x00700030u}, {0x00b000b0u,0x00700050u},
    {0x00b00050u,0x00700070u}, {0x00b00090u,0x00700090u}, {0x00b000d0u,0x007000b0u}, {0x00b00070u,0x007000f0u}, {0x00d000d0u,0x00700030u}, {0x00d00030u,0x00700090u}, {0x00f00030u,0x00700010u}, {0x00f00070u,0x00700010u},
    {0x00f00010u,0x00700050u}, {0x00f00050u,0x00700050u}, {0x00f000b0u,0x00700070u}, {0x00100010u,0x00900010u}, {0x00100090u,0x00900010u}, {0x00100050u,0x00900030u}, {0x00100010u,0x00900050u}, {0x00100090u,0x00900050u},
    {0x001000f0u,0x00900050u}, {0x00100050u,0x00900070u}, {0x00100030u,0x00900090u}, {0x00100010u,0x009000b0u}, {0x00100010u,0x009000f0u}, {0x00300050u,0x00900010u}, {0x003000f0u,0x00900010u}, {0x00300030u,0x00900030u},
    {0x00300070u,0x00900030u}, {0x00300050u,0x00900050u}, {0x00300010u,0x00900070u}, {0x003000b0u,0x00900070u}, {0x00300070u,0x00900090u}, {0x00300030u,0x009000b0u}, {0x003000b0u,0x009000b0u}, {0x00500030u,0x00900010u},
    {0x00500070u,0x00900010u}, {0x00500010u,0x00900030u}, {0x005000b0u,0x00900030u}, {0x00500030u,0x00900050u}, {0x00500070u,0x00900070u}, {0x00500010u,0x00900090u}, {0x005000f0u,0x009000b0u}, {0x00500050u,0x009000d0u},
    {0x00500010u,0x009000f0u}, {0x00700090u,0x00900010u}, {0x00700030u,0x00900030u}, {0x00700070u,0x00900030u}, {0x00700010u,0x00900050u}, {0x00700050u,0x00900050u}, {0x00700030u,0x00900070u}, {0x007000b0u,0x00900070u},
    {0x00900010u,0x00900010u}, {0x00900050u,0x00900010u}, {0x00900090u,0x00900050u}, {0x009000f0u,0x00900070u}, {0x00900010u,0x00900090u}, {0x00900030u,0x009000f0u}, {0x00b000b0u,0x00900010u}, {0x00b000f0u,0x00900010u},
    {0x00b00030u,0x00900050u}, {0x00b00050u,0x009000d0u}, {0x00d00070u,0x00900030u}, {0x00d00090u,0x00900070u}, {0x00d00010u,0x009000d0u}, {0x00f00010u,0x00900030u}, {0x00f000b0u,0x00900030u}, {0x00f00010u,0x00900070u},
    {0x00f00070u,0x00900090u}, {0x00f00030u,0x009000b0u}, {0x00100050u,0x00b00010u}, {0x00100010u,0x00b00030u}, {0x00100090u,0x00b00030u}, {0x00100050u,0x00b00050u}, {0x00100010u,0x00b00090u}, {0x00100090u,0x00b00090u},
    {0x001000f0u,0x00b00090u}, {0x00100050u,0x00b000b0u}, {0x001000d0u,0x00b000d0u}, {0x00100090u,0x00b000f0u}, {0x00300030u,0x00b00010u}, {0x00300070u,0x00b00010u}, {0x003000b0u,0x00b00010u}, {0x00300050u,0x00b00030u},
    {0x00300030u,0x00b00050u}, {0x00300050u,0x00b00070u}, {0x00300050u,0x00b000f0u}, {0x00500010u,0x00b00010u}, {0x00500030u,0x00b00030u}, {0x00500070u,0x00b00050u}, {0x00500010u,0x00b00070u}, {0x005000d0u,0x00b00070u},
    {0x00500070u,0x00b000b0u}, {0x00700050u,0x00b00010u}, {0x007000f0u,0x00b00010u}, {0x00700010u,0x00b00030u}, {0x007000f0u,0x00b00050u}, {0x00700090u,0x00b00090u}, {0x00700030u,0x00b000b0u}, {0x007000b0u,0x00b000d0u},
    {0x00700070u,0x00b000f0u}, {0x00900030u,0x00b00010u}, {0x00900090u,0x00b00010u}, {0x00900010u,0x00b00050u}, {0x00900050u,0x00b00070u}, {0x009000d0u,0x00b00090u}, {0x00b00050u,0x00b00030u}, {0x00b000d0u,0x00b00050u},
    {0x00b00030u,0x00b000b0u}, {0x00b00070u,0x00b000b0u}, {0x00d00050u,0x00b00090u}, {0x00f00050u,0x00b00010u}, {0x00f00090u,0x00b00010u}, {0x00f00050u,0x00b00050u}, {0x00100030u,0x00d00030u}, {0x00100070u,0x00d00030u},
    {0x001000b0u,0x00d00030u}, {0x00100030u,0x00d00070u}, {0x00100070u,0x00d00070u}, {0x00100010u,0x00d000d0u}, {0x00300010u,0x00d00010u}, {0x00300010u,0x00d00050u}, {0x003000f0u,0x00d00050u}, {0x00300090u,0x00d000d0u},
    {0x00500050u,0x00d00030u}, {0x00500090u,0x00d00070u}, {0x00500050u,0x00d00090u}, {0x005000b0u,0x00d000b0u}, {0x00500050u,0x00d000d0u}, {0x00500010u,0x00d000f0u}, {0x00700010u,0x00d00010u}, {0x00700090u,0x00d00030u},
    {0x00700030u,0x00d00050u}, {0x00700010u,0x00d00090u}, {0x009000b0u,0x00d00050u}, {0x00900070u,0x00d00090u}, {0x00900050u,0x00d000d0u}, {0x00b00010u,0x00d00010u}, {0x00b00070u,0x00d00010u}, {0x00b00090u,0x00d00070u},
    {0x00b00010u,0x00d000d0u}, {0x00d000b0u,0x00d00010u}, {0x00d00010u,0x00d00090u}, {0x00f00030u,0x00d00030u}, {0x00f00070u,0x00d00030u}, {0x00100010u,0x00f00010u}, {0x00100090u,0x00f00010u}, {0x001000f0u,0x00f00010u},
    {0x00100010u,0x00f00050u}, {0x00100050u,0x00f00050u}, {0x001000d0u,0x00f00070u}, {0x00100010u,0x00f00090u}, {0x00100090u,0x00f000b0u}, {0x00100050u,0x00f000d0u}, {0x00300050u,0x00f00010u}, {0x00300030u,0x00f00030u},
    {0x00300090u,0x00f00050u}, {0x00300070u,0x00f00090u}, {0x003000b0u,0x00f00090u}, {0x00500030u,0x00f00010u}, {0x00500090u,0x00f00010u}, {0x00500010u,0x00f00030u}, {0x005000d0u,0x00f00030u}, {0x00500030u,0x00f00050u},
    {0x00500010u,0x00f00070u}, {0x00500030u,0x00f000b0u}, {0x00700050u,0x00f00010u}, {0x00700050u,0x00f00070u}, {0x007000b0u,0x00f00070u}, {0x00700070u,0x00f000b0u}, {0x00900030u,0x00f00010u}, {0x009000b0u,0x00f00010u},
    {0x00900070u,0x00f00030u}, {0x00900010u,0x00f00050u}, {0x00900010u,0x00f000b0u}, {0x00b00050u,0x00f00050u}, {0x00b00050u,0x00f00090u}, {0x00d00050u,0x00f00010u}, {0x00d00030u,0x00f00070u}, {0x00f00010u,0x00f00010u},
};

#endif

struct mmid_small_bucket_sm60 {
    int32_t  expert_id;
    uint8_t  n_toks;
    uint8_t  tok[2];
    uint16_t dst[2];
};

// O(n_slots) per-lane parallel coalescer for small-N MUL_MAT_ID (n_slots <= 64, MAX_BN=2).
// Even-rank occurrences open a bucket and write directly in one coalesced pass.
__launch_bounds__(32, 1)
static __global__ void mmid_small_coalesce_sm60(
        const int32_t * __restrict__ ids_ptr,
        mmid_small_bucket_sm60 * __restrict__ buckets,
        int32_t * __restrict__ n_buckets_out,
        int n_experts, int n_used, int n_tok, int64_t ids_s1) {
#if NV130
    __shared__ int32_t s_id[64];
    __shared__ uint8_t s_tok[64];
    const int lane = threadIdx.x;
    const int n_slots = n_used * n_tok;

    int32_t my_id[2] = { -2, -2 };
    uint8_t my_tok[2] = { 0, 0 };
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int i = lane + p * 32;
        if (i < n_slots) {
            int t = 0, r = i;
            while (r >= n_used) { r -= n_used; ++t; }
            const int32_t id = ids_ptr[r + int64_t(t) * ids_s1];
            my_id[p] = (id >= 0 && id < n_experts) ? id : -1;
            my_tok[p] = (uint8_t) t;
        }
        s_id[i] = my_id[p];
        s_tok[i] = my_tok[p];
    }
    __syncwarp();

    bool is_lead[2] = { false, false };
    int  partner[2] = { -1, -1 };
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int i = lane + p * 32;
        const int32_t id = my_id[p];
        if (id >= -1) {
            int rank = 0;
            for (int j = 0; j < i; ++j) {
                rank += (s_id[j] == id);
            }
            if ((rank & 1) == 0) {
                is_lead[p] = true;
                for (int j = i + 1; j < n_slots; ++j) {
                    if (s_id[j] == id) { partner[p] = j; break; }
                }
            }
        }
    }

    const uint32_t lm0 = __ballot_sync(0xffffffffu, is_lead[0]);
    const uint32_t lm1 = __ballot_sync(0xffffffffu, is_lead[1]);
    const int n0 = __popc(lm0);
    const int n1 = __popc(lm1);
    const uint32_t pre = (lane == 0) ? 0u : ((1u << lane) - 1u);

    if (is_lead[0]) {
        const int bk = __popc(lm0 & pre);
        mmid_small_bucket_sm60 out;
        out.expert_id = my_id[0];
        out.tok[0] = my_tok[0];
        out.dst[0] = (uint16_t) lane;
        if (partner[0] >= 0) {
            out.tok[1] = s_tok[partner[0]];
            out.dst[1] = (uint16_t) partner[0];
            out.n_toks = 2;
        } else {
            out.tok[1] = 0;
            out.dst[1] = 0;
            out.n_toks = 1;
        }
        buckets[bk] = out;
    }
    if (is_lead[1]) {
        const int bk = n0 + __popc(lm1 & pre);
        mmid_small_bucket_sm60 out;
        out.expert_id = my_id[1];
        out.tok[0] = my_tok[1];
        out.dst[0] = (uint16_t) (lane + 32);
        if (partner[1] >= 0) {
            out.tok[1] = s_tok[partner[1]];
            out.dst[1] = (uint16_t) partner[1];
            out.n_toks = 2;
        } else {
            out.tok[1] = 0;
            out.dst[1] = 0;
            out.n_toks = 1;
        }
        buckets[bk] = out;
    }
    if (lane == 0) *n_buckets_out = n0 + n1;
#else
    GGML_UNUSED_VARS(ids_ptr, buckets, n_buckets_out, n_experts, n_used, n_tok, ids_s1);
#endif
}

// Pure-ALU sign application for 4-bit nibble packed via u = w16 | (w16 << 14):
//   j=0: shifts (15,14); j=1: (11,10); j=2: (7,6); j=3: (3,2).
// Replaces s_sgn[16] (128 B SMEM + 32 bank-conflicted LDS.U.64/iter).
static __device__ __forceinline__ uint32_t iq_apply_sign_lop3_sm60(uint32_t g, uint32_t u, int shift) {
    uint32_t out;
    asm("lop3.b32 %0, %1, %2, 0x80008000, 0xf8;" : "=r"(out) : "r"(g), "r"(u << shift));
    return out;
}

template <ggml_type TYPE, bool USE_DEDUP, bool FAST_SWIGLU = false>
__launch_bounds__(128, (TYPE == GGML_TYPE_IQ2_S) ? 4 : (USE_DEDUP ? 4 : 6))
static __global__ void iq_gemv_glu_sp2_hfma2_sm60(
        const uint8_t * __restrict__ W_ptr,
        const uint8_t * __restrict__ G_ptr,
        const uint4   * __restrict__ Yh_ptr,
        const float2  * __restrict__ Yds_ptr,
        const int32_t * __restrict__ ids_ptr,
        const mmid_small_bucket_sm60 * __restrict__ buckets,
        const int32_t * __restrict__ n_buckets_ptr,
        float         * __restrict__ D_ptr,
        int M, int n_sb, int n_experts, int n_used, int ne11,
        int64_t nb01, int64_t nb02, int n_b16,
        int64_t s1, int64_t s2, int64_t ids_s1,
        ggml_glu_op glu_op, float glu_limit) {
#if NV130
    constexpr int LUT_N = (TYPE == GGML_TYPE_IQ2_S) ? 1024 : ((TYPE == GGML_TYPE_IQ3_XXS) ? 256 : 512);
    constexpr size_t BLK_SZ = (TYPE == GGML_TYPE_IQ2_S) ? sizeof(block_iq2_s)
                            : ((TYPE == GGML_TYPE_IQ3_XXS) ? sizeof(block_iq3_xxs) : sizeof(block_iq3_s));
    const int bid = blockIdx.y;
    int32_t exp_id;
    uint8_t n_toks;
    uint8_t toks[2];
    uint16_t dsts[2];
    if constexpr (USE_DEDUP) {
        if (bid >= *n_buckets_ptr) return;
        const mmid_small_bucket_sm60 bk = buckets[bid];
        exp_id = bk.expert_id;
        n_toks = bk.n_toks;
        toks[0] = bk.tok[0]; toks[1] = bk.tok[1];
        dsts[0] = bk.dst[0]; dsts[1] = bk.dst[1];
    } else {
        const int tok = bid / n_used;
        const int slot = bid - tok * n_used;
        const int32_t id = ids_ptr[slot + int64_t(tok) * ids_s1];
        exp_id = (id >= 0 && id < n_experts) ? id : -1;
        n_toks = 1;
        toks[0] = (uint8_t) tok; toks[1] = 0;
        dsts[0] = (uint16_t) bid; dsts[1] = 0;
    }

    const uint32_t tid_u = threadIdx.x;
    const int tid    = (int) tid_u;
    const int hw     = tid >> 4;
    const int lane16 = tid & 15;
    const int row_step = gridDim.x * 16;

    if (exp_id < 0) {
        if (lane16 == 0) {
            const int tok0 = toks[0];
            const int slot0 = dsts[0] - tok0 * n_used;
            float * D0 = D_ptr + int64_t(slot0) * s1 + int64_t(tok0) * s2;
            float * D1 = nullptr;
            if (n_toks > 1) {
                const int tok1 = toks[1];
                const int slot1 = dsts[1] - tok1 * n_used;
                D1 = D_ptr + int64_t(slot1) * s1 + int64_t(tok1) * s2;
            }
            for (int row_base = (blockIdx.x * 8 + hw) * 2; row_base < M; row_base += row_step) {
                if (row_base + 0 < M) D0[row_base + 0] = 0.0f;
                if (row_base + 1 < M) D0[row_base + 1] = 0.0f;
                if (D1 != nullptr) {
                    if (row_base + 0 < M) D1[row_base + 0] = 0.0f;
                    if (row_base + 1 < M) D1[row_base + 1] = 0.0f;
                }
            }
        }
        return;
    }

    // Exact 16384 B SMEM for IQ2_S (4 CTA/SM = 65536 B!) via uint4 s_grid[1024] (1x LDS.U.128 vs 2x LDS.U.64).
    // IQ3_S = 4096 B, IQ3_XXS = 2048 B; s_sgn[16] eliminated completely via lop3.b32.
    __shared__ alignas(16) uint4 s_grid[(TYPE == GGML_TYPE_IQ2_S) ? 1024 : (LUT_N / 2)];
    uint2 * const s_p0 = reinterpret_cast<uint2 *>(s_grid);

    if constexpr (TYPE == GGML_TYPE_IQ2_S) {
        const uint4 * src0 = reinterpret_cast<const uint4 *>(iq2s_p0_sm60);
        const uint4 * src1 = reinterpret_cast<const uint4 *>(iq2s_p1_sm60);
        #pragma unroll
        for (uint32_t k = 0; k < 4; ++k) {
            const uint32_t idx = tid_u + k * 128u;
            const uint4 a = __ldg(&src0[idx]);
            const uint4 b = __ldg(&src1[idx]);
            s_grid[idx * 2u + 0u] = make_uint4(a.x, a.y, b.x, b.y);
            s_grid[idx * 2u + 1u] = make_uint4(a.z, a.w, b.z, b.w);
        }
    } else if constexpr (TYPE == GGML_TYPE_IQ3_S) {
        const uint4 * src = reinterpret_cast<const uint4 *>(iq3s_p_sm60);
        s_grid[tid_u]        = __ldg(&src[tid_u]);
        s_grid[tid_u + 128u] = __ldg(&src[tid_u + 128u]);
    } else {
        const uint4 * src = reinterpret_cast<const uint4 *>(iq3xxs_p_sm60);
        s_grid[tid_u] = __ldg(&src[tid_u]);
    }
    __syncthreads();

    const int sub    = lane16 & 7;
    const int sb_off = lane16 >> 3;
    const uint8_t * ge = G_ptr + int64_t(exp_id) * nb02;
    const uint8_t * ue = W_ptr + int64_t(exp_id) * nb02;

    auto run_bn = [&](auto bn_tag) {
        constexpr int B = decltype(bn_tag)::value;
        const uint4  * yh_base[(TYPE == GGML_TYPE_IQ2_S) ? B : 1];
        const float2 * yd_base[(TYPE == GGML_TYPE_IQ2_S) ? B : 1];
        if constexpr (TYPE == GGML_TYPE_IQ2_S) {
            #pragma unroll
            for (int j = 0; j < B; ++j) {
                const int y_row = (ne11 == 1) ? int(toks[j]) : int(dsts[j]);
                const int y_b0_init = sb_off * 16 + sub * 2;
                yh_base[j] = Yh_ptr  + int64_t(y_row) * n_b16 * 2 + y_b0_init * 2;
                yd_base[j] = Yds_ptr + int64_t(y_row) * n_b16     + y_b0_init;
            }
        }

        for (int row_base = (blockIdx.x * 8 + hw) * 2; row_base < M; row_base += row_step) {
            float ga[2][B] = {}, ua[2][B] = {};

            if constexpr (TYPE == GGML_TYPE_IQ2_S) {
                const int r0 = row_base;
                const int r1 = min(row_base + 1, M - 1);
                // 4 running block pointers (vs 28 LICM-exploded field pointers -> -48 regs).
                const uint8_t * p_blk[4] = {
                    ge + int64_t(r0) * nb01 + int64_t(sb_off) * BLK_SZ,
                    ge + int64_t(r1) * nb01 + int64_t(sb_off) * BLK_SZ,
                    ue + int64_t(r0) * nb01 + int64_t(sb_off) * BLK_SZ,
                    ue + int64_t(r1) * nb01 + int64_t(sb_off) * BLK_SZ,
                };
                const uint4  * p_yh[B];
                const float2 * p_yd[B];
                #pragma unroll
                for (int j = 0; j < B; ++j) {
                    p_yh[j] = yh_base[j];
                    p_yd[j] = yd_base[j];
                }
                struct iq2s_raw {
                    uint32_t qs0, qs1, sg0, sg1;
                    uint32_t qh, sc;
                    half     d_h;
                };
                auto load_blk = [&](const uint8_t * pb) -> iq2s_raw {
                    iq2s_raw r;
                    const uint8_t * pq = pb + sub * 4;
                    const uint8_t * ps = pb + sub;
                    r.d_h = __ldg(reinterpret_cast<const half *>(pb));
                    r.qs0 = (uint32_t) __ldg(reinterpret_cast<const uint16_t *>(pq + 2));
                    r.qs1 = (uint32_t) __ldg(reinterpret_cast<const uint16_t *>(pq + 4));
                    r.sg0 = (uint32_t) __ldg(reinterpret_cast<const uint16_t *>(pq + 34));
                    r.sg1 = (uint32_t) __ldg(reinterpret_cast<const uint16_t *>(pq + 36));
                    r.qh  = (uint32_t) __ldg(ps + 66);
                    r.sc  = (uint32_t) __ldg(ps + 74);
                    return r;
                };
                auto comp_blk = [&](const iq2s_raw & raw, const half2 y0[B][8], const half2 y1[B][8],
                                    const float d0[B], const float d1[B], float acc_r[B]) {
                    const float d  = __half2float(raw.d_h);
                    const float s0 = d * fmaf(float(raw.sc & 0x0Fu), 8.0f, 4.0f);
                    const float s1 = d * fmaf(float(raw.sc >> 4),    8.0f, 4.0f);
                    const uint32_t u0 = raw.sg0 | (raw.sg0 << 14);
                    const uint32_t u1 = raw.sg1 | (raw.sg1 << 14);
                    const uint32_t idx0 = ( raw.qs0       & 0xFFu) | ((raw.qh << 8) & 0x300u);
                    const uint32_t idx1 = ((raw.qs0 >> 8) & 0xFFu) | ((raw.qh << 6) & 0x300u);
                    const uint32_t idx2 = ( raw.qs1       & 0xFFu) | ((raw.qh << 4) & 0x300u);
                    const uint32_t idx3 = ((raw.qs1 >> 8) & 0xFFu) | ((raw.qh << 2) & 0x300u);
                    const uint4 g0 = s_grid[idx0];
                    const uint4 g1 = s_grid[idx1];
                    const uint4 g2 = s_grid[idx2];
                    const uint4 g3 = s_grid[idx3];

                    half2 h0[B], h1[B];
                    #pragma unroll
                    for (int j = 0; j < B; ++j) {
                        h0[j] = make_half2(0.0f, 0.0f);
                        h1[j] = make_half2(0.0f, 0.0f);
                    }
                    auto step_l = [&](const uint4 & g, uint32_t u, int sh0, int sh1, int sh2, int sh3,
                                      bool second_half, int off) {
                        const uint32_t r0e = iq_apply_sign_lop3_sm60(g.x, u, sh0);
                        const uint32_t r0o = iq_apply_sign_lop3_sm60(g.y, u, sh1);
                        const uint32_t r1e = iq_apply_sign_lop3_sm60(g.z, u, sh2);
                        const uint32_t r1o = iq_apply_sign_lop3_sm60(g.w, u, sh3);
                        const half2 w0e = *reinterpret_cast<const half2 *>(&r0e);
                        const half2 w0o = *reinterpret_cast<const half2 *>(&r0o);
                        const half2 w1e = *reinterpret_cast<const half2 *>(&r1e);
                        const half2 w1o = *reinterpret_cast<const half2 *>(&r1o);
                        #pragma unroll
                        for (int j = 0; j < B; ++j) {
                            const half2 * y = second_half ? y1[j] : y0[j];
                            half2 & ha      = second_half ? h1[j] : h0[j];
                            ha = __hfma2(w0e, y[off + 0], ha);
                            ha = __hfma2(w0o, y[off + 1], ha);
                            ha = __hfma2(w1e, y[off + 2], ha);
                            ha = __hfma2(w1o, y[off + 3], ha);
                        }
                    };
                    step_l(g0, u0, 15, 14, 11, 10, false, 0);
                    step_l(g1, u0,  7,  6,  3,  2, false, 4);
                    step_l(g2, u1, 15, 14, 11, 10, true,  0);
                    step_l(g3, u1,  7,  6,  3,  2, true,  4);
                    #pragma unroll
                    for (int j = 0; j < B; ++j) {
                        const float2 dd = __half22float2(__hadd2(__lows2half2(h0[j], h1[j]), __highs2half2(h0[j], h1[j])));
                        acc_r[j] += (s0 * d0[j]) * dd.x + (s1 * d1[j]) * dd.y;
                    }
                };

                for (int kbx = sb_off; kbx < n_sb; kbx += 2) {
                    // Issue Y loads + Block 0/1 loads together, then pipeline Block b+1 behind Block b compute.
                    half2 y0[B][8], y1[B][8];
                    float d0[B], d1[B];
                    #pragma unroll
                    for (int j = 0; j < B; ++j) {
                        *reinterpret_cast<uint4 *>(&y0[j][0]) = __ldg(&p_yh[j][0]);
                        *reinterpret_cast<uint4 *>(&y0[j][4]) = __ldg(&p_yh[j][1]);
                        *reinterpret_cast<uint4 *>(&y1[j][0]) = __ldg(&p_yh[j][2]);
                        *reinterpret_cast<uint4 *>(&y1[j][4]) = __ldg(&p_yh[j][3]);
                        d0[j] = __ldg(&p_yd[j][0]).x;
                        d1[j] = __ldg(&p_yd[j][1]).x;
                        p_yh[j] += 64;
                        p_yd[j] += 32;
                    }
                    const iq2s_raw b0 = load_blk(p_blk[0]);
                    const iq2s_raw b1 = load_blk(p_blk[1]);
                    comp_blk(b0, y0, y1, d0, d1, ga[0]);
                    const iq2s_raw b2 = load_blk(p_blk[2]);
                    comp_blk(b1, y0, y1, d0, d1, ga[1]);
                    const iq2s_raw b3 = load_blk(p_blk[3]);
                    comp_blk(b2, y0, y1, d0, d1, ua[0]);
                    comp_blk(b3, y0, y1, d0, d1, ua[1]);
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) p_blk[b] += 2 * BLK_SZ;
                }
            } else {
                // Lean low-reg path for IQ3_S / IQ3_XXS: stays <=80 reg (6 CTA/SM -> 1 wave at pp8, STACK:0)
                // while gaining lop3.b32 sign-mask (-128 B SMEM, -32 LDS.U.64) and __ldg on d/qh/scales.
                for (int kbx = sb_off; kbx < n_sb; kbx += 2) {
                    const int y_b0 = kbx * 16 + sub * 2;
                    half2 y0[B][8], y1[B][8];
                    float d0[B], d1[B];
                    #pragma unroll
                    for (int j = 0; j < B; ++j) {
                        const int y_row = (ne11 == 1) ? int(toks[j]) : int(dsts[j]);
                        const uint4  * Yh_t = Yh_ptr  + int64_t(y_row) * n_b16 * 2;
                        const float2 * Ds_t = Yds_ptr + int64_t(y_row) * n_b16;
                        *reinterpret_cast<uint4 *>(&y0[j][0]) = __ldg(&Yh_t[y_b0 * 2 + 0]);
                        *reinterpret_cast<uint4 *>(&y0[j][4]) = __ldg(&Yh_t[y_b0 * 2 + 1]);
                        *reinterpret_cast<uint4 *>(&y1[j][0]) = __ldg(&Yh_t[y_b0 * 2 + 2]);
                        *reinterpret_cast<uint4 *>(&y1[j][4]) = __ldg(&Yh_t[y_b0 * 2 + 3]);
                        d0[j] = __ldg(&Ds_t[y_b0 + 0]).x;
                        d1[j] = __ldg(&Ds_t[y_b0 + 1]).x;
                    }
                    auto apply_iq3 = [&](const uint8_t * base, float acc[2][B]) {
                        #pragma unroll
                        for (int r = 0; r < 2; ++r) {
                            const int row = row_base + r;
                            if (row >= M) break;
                            const uint8_t * rp = base + int64_t(row) * nb01;
                            uint32_t q0, q1, sg_aux;
                            uint32_t qh = 0u;
                            float sc_d;
                            if constexpr (TYPE == GGML_TYPE_IQ3_XXS) {
                                const block_iq3_xxs * blk = reinterpret_cast<const block_iq3_xxs *>(rp) + kbx;
                                q0 = q_hfma2_load_u32_b2(blk->qs + 8 * sub);
                                q1 = q_hfma2_load_u32_b2(blk->qs + 8 * sub + 4);
                                sg_aux = q_hfma2_load_u32_b2(blk->qs + QK_K / 4 + 4 * sub);
                                sc_d = __half2float(__ldg(&blk->d)) * fmaf(float(sg_aux >> 28), 16.0f, 8.0f);
                            } else {
                                const block_iq3_s * blk = reinterpret_cast<const block_iq3_s *>(rp) + kbx;
                                q0 = q_hfma2_load_u32_b2(blk->qs + 8 * sub);
                                q1 = q_hfma2_load_u32_b2(blk->qs + 8 * sub + 4);
                                qh = (uint32_t) __ldg(&blk->qh[sub]);
                                sg_aux = q_hfma2_load_u32_b2(blk->signs + 4 * sub);
                                const int sc = 1 + 2 * ((__ldg(&blk->scales[sub >> 1]) >> (4 * (sub & 1))) & 0x0F);
                                sc_d = __half2float(__ldg(&blk->d)) * (32.0f * float(sc));
                            }
                            half2 h0[B], h1[B];
                            #pragma unroll
                            for (int j = 0; j < B; ++j) {
                                h0[j] = make_half2(0.0f, 0.0f);
                                h1[j] = make_half2(0.0f, 0.0f);
                            }
                            const uint32_t sg_u0 = (TYPE == GGML_TYPE_IQ3_S) ? ((sg_aux & 0xFFFFu) | ((sg_aux & 0xFFFFu) << 14)) : 0u;
                            const uint32_t sg_u1 = (TYPE == GGML_TYPE_IQ3_S) ? ((sg_aux >> 16) | ((sg_aux >> 16) << 14)) : 0u;
                            #pragma unroll
                            for (int k = 0; k < 4; ++k) {
                                const uint32_t qp = (k < 2) ? (q0 >> (16 * k)) : (q1 >> (16 * (k - 2)));
                                uint32_t i0, i1, u;
                                int sh0, sh1, sh2, sh3;
                                if constexpr (TYPE == GGML_TYPE_IQ3_XXS) {
                                    i0 = qp & 0xFFu;
                                    i1 = (qp >> 8) & 0xFFu;
                                    const uint32_t s7  = (sg_aux >> (7 * k)) & 0x7Fu;
                                    const uint32_t sb8 = s7 | ((__popc(s7) & 1u) << 7);
                                    u = sb8 | (sb8 << 14);
                                    sh0 = 15; sh1 = 14; sh2 = 11; sh3 = 10;
                                } else {
                                    i0 = (qp & 0xFFu) | ((qh << (8 - 2 * k)) & 0x100u);
                                    i1 = ((qp >> 8) & 0xFFu) | ((qh << (7 - 2 * k)) & 0x100u);
                                    u  = (k < 2) ? sg_u0 : sg_u1;
                                    const int kh = k & 1;
                                    sh0 = kh ? 7 : 15; sh1 = kh ? 6 : 14;
                                    sh2 = kh ? 3 : 11; sh3 = kh ? 2 : 10;
                                }
                                const uint2 p0 = s_p0[i0];
                                const uint2 p1 = s_p0[i1];
                                const uint32_t r0e = iq_apply_sign_lop3_sm60(p0.x, u, sh0);
                                const uint32_t r0o = iq_apply_sign_lop3_sm60(p0.y, u, sh1);
                                const uint32_t r1e = iq_apply_sign_lop3_sm60(p1.x, u, sh2);
                                const uint32_t r1o = iq_apply_sign_lop3_sm60(p1.y, u, sh3);
                                const half2 w0e = *reinterpret_cast<const half2 *>(&r0e);
                                const half2 w0o = *reinterpret_cast<const half2 *>(&r0o);
                                const half2 w1e = *reinterpret_cast<const half2 *>(&r1e);
                                const half2 w1o = *reinterpret_cast<const half2 *>(&r1o);
                                const int off = (k & 1) * 4;
                                #pragma unroll
                                for (int j = 0; j < B; ++j) {
                                    const half2 * y = (k < 2) ? y0[j] : y1[j];
                                    half2 & ha      = (k < 2) ? h0[j] : h1[j];
                                    ha = __hfma2(w0e, y[off + 0], ha);
                                    ha = __hfma2(w0o, y[off + 1], ha);
                                    ha = __hfma2(w1e, y[off + 2], ha);
                                    ha = __hfma2(w1o, y[off + 3], ha);
                                }
                            }
                            #pragma unroll
                            for (int j = 0; j < B; ++j) {
                                const float2 dd = __half22float2(__hadd2(__lows2half2(h0[j], h1[j]), __highs2half2(h0[j], h1[j])));
                                acc[r][j] += sc_d * (d0[j] * dd.x + d1[j] * dd.y);
                            }
                        }
                    };
                    apply_iq3(ge, ga);
                    apply_iq3(ue, ua);
                }
            }

            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                #pragma unroll
                for (int j = 0; j < B; ++j) {
                    const float gv = warp_reduce_sum<16>(ga[r][j]);
                    const float uv = warp_reduce_sum<16>(ua[r][j]);
                    if (lane16 == 0 && row_base + r < M) {
                        const int tok = toks[j];
                        const int slot = dsts[j] - tok * n_used;
                        if constexpr (FAST_SWIGLU) {
                            D_ptr[int64_t(slot) * s1 + int64_t(tok) * s2 + row_base + r] =
                                uv * ggml_cuda_op_silu_single(gv);
                        } else {
                            D_ptr[int64_t(slot) * s1 + int64_t(tok) * s2 + row_base + r] =
                                q_hfma2_apply_glu(uv, gv, glu_op, glu_limit);
                        }
                    }
                }
            }
        }
    };

    if constexpr (USE_DEDUP) {
        if (n_toks == 1) run_bn(std::integral_constant<int, 1>{});
        else             run_bn(std::integral_constant<int, 2>{});
    } else {
        run_bn(std::integral_constant<int, 1>{});
    }
#else
    GGML_UNUSED_VARS(W_ptr, G_ptr, Yh_ptr, Yds_ptr, ids_ptr, buckets, n_buckets_ptr,
                     D_ptr, M, n_sb, n_experts, n_used, ne11, nb01, nb02, n_b16,
                     s1, s2, ids_s1, glu_op, glu_limit);
#endif
}

static bool iq_try_gemv_glu_sp2_sm60(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_tensor * gate, ggml_glu_op glu_op, float glu_limit) {
    static const bool opt_sp2   = nv_env_enabled("NV_OPT_IQ_GLU_SP2");
    static const bool opt_dedup = []() {
        const char * e = std::getenv("NV_OPT_MMID_DEDUP");
        return e != nullptr && std::strcmp(e, "1") == 0;
    }();
    if (!opt_sp2 || gate == nullptr || ids == nullptr) return false;
    const ggml_type type = src0->type;
    if (type != GGML_TYPE_IQ2_S && type != GGML_TYPE_IQ3_XXS && type != GGML_TYPE_IQ3_S) return false;

    GGML_TENSOR_BINARY_OP_LOCALS;
    const size_t blk_sz = (type == GGML_TYPE_IQ2_S) ? sizeof(block_iq2_s)
                        : (type == GGML_TYPE_IQ3_XXS) ? sizeof(block_iq3_xxs)
                        : sizeof(block_iq3_s);
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 ||
            ids->nb[0] != sizeof(int32_t) || ne00 <= 0 || (ne00 % 256) != 0 || ne01 <= 0 ||
            ne10 != ne00 || nb00 != blk_sz || nb10 != sizeof(float) || nb0 != sizeof(float) ||
            ne03 != 1 || ne13 != 1 || dst->ne[3] != 1) {
        return false;
    }
    if (!ggml_cuda_is_aligned(src0, 2) || (nb01 % blk_sz) != 0 || (nb02 % 2) != 0) return false;
    if (gate->type != type || !ggml_are_same_shape(gate, src0) ||
            !ggml_are_same_stride(gate, src0) || !ggml_cuda_is_aligned(gate, 2)) {
        return false;
    }

    const int64_t n_used   = ids->ne[0];
    const int64_t n_tok    = dst->ne[2];
    const int64_t n_slots  = n_used * n_tok;
    const int64_t m_blocks = (ne01 + 15) / 16;
    if (m_blocks <= 0 || m_blocks > 65535 || n_slots <= 0 || n_slots > 65535 || n_tok <= 0 || n_tok > 8) {
        return false;
    }
    if (ne12 != n_tok || (ne11 != 1 && ne11 != n_used)) return false;

    const int n_sb  = (int) (ne00 >> 8);
    const int n_b16 = n_sb << 4;
    const int64_t s1     = dst->nb[1] / (int64_t) sizeof(float);
    const int64_t s2     = dst->nb[2] / (int64_t) sizeof(float);
    const int64_t ids_s1 = ids->nb[1] / (int64_t) sizeof(int32_t);
    cudaStream_t stream  = ctx.stream();

    ggml_cuda_pool_alloc<uint4>  yh_alloc(ctx.pool());
    ggml_cuda_pool_alloc<float2> yds_alloc(ctx.pool());
    const uint4  * yh_ptr  = nullptr;
    const float2 * yds_ptr = nullptr;
    q_get_or_pack_y16_sm60(ctx, src1, (int) (ne11 * n_tok), n_b16, (int) ne11, nb11, nb12, yh_alloc, yds_alloc, yh_ptr, yds_ptr);

    const bool use_dedup = opt_dedup && n_tok >= 2 && n_tok <= 5 && n_slots <= 64;
    ggml_cuda_pool_alloc<mmid_small_bucket_sm60> bk_alloc(ctx.pool());
    ggml_cuda_pool_alloc<int32_t>                nb_alloc(ctx.pool());
    if (use_dedup) {
        bk_alloc.alloc(64);
        nb_alloc.alloc(1);
        mmid_small_coalesce_sm60<<<1, 32, 0, stream>>>(
            (const int32_t *) ids->data, bk_alloc.get(), nb_alloc.get(),
            (int) ne02, (int) n_used, (int) n_tok, ids_s1);
    }

    // Keep gx=20 for small n_slots (<40) so pp2/pp3 stay full-wave; clamp to 4 for n_slots>=40
    // (160 CTAs at n_slots=40 fits 1 wave at 3 CTA/SM, cutting 16 KB IQ2_S LUT copies 5x).
    const int64_t gx_base = (!use_dedup && n_slots >= 40 && m_blocks >= 4)
        ? std::min<int64_t>(m_blocks, 4)
        : m_blocks;
    const dim3 grid((unsigned int) gx_base, (unsigned int) n_slots, 1);
    auto launch = [&](auto type_tag) {
        constexpr ggml_type T = decltype(type_tag)::value;
        if (use_dedup) {
            iq_gemv_glu_sp2_hfma2_sm60<T, true><<<grid, 128, 0, stream>>>(
                (const uint8_t *) src0->data, (const uint8_t *) gate->data,
                yh_ptr, yds_ptr, (const int32_t *) ids->data, bk_alloc.get(), nb_alloc.get(),
                (float *) dst->data, (int) ne01, n_sb, (int) ne02, (int) n_used, (int) ne11,
                (int64_t) nb01, (int64_t) nb02, n_b16, s1, s2, ids_s1, glu_op, glu_limit);
        } else if (glu_op == GGML_GLU_OP_SWIGLU) {
            iq_gemv_glu_sp2_hfma2_sm60<T, false, true><<<grid, 128, 0, stream>>>(
                (const uint8_t *) src0->data, (const uint8_t *) gate->data,
                yh_ptr, yds_ptr, (const int32_t *) ids->data, nullptr, nullptr,
                (float *) dst->data, (int) ne01, n_sb, (int) ne02, (int) n_used, (int) ne11,
                (int64_t) nb01, (int64_t) nb02, n_b16, s1, s2, ids_s1, glu_op, glu_limit);
        } else {
            iq_gemv_glu_sp2_hfma2_sm60<T, false, false><<<grid, 128, 0, stream>>>(
                (const uint8_t *) src0->data, (const uint8_t *) gate->data,
                yh_ptr, yds_ptr, (const int32_t *) ids->data, nullptr, nullptr,
                (float *) dst->data, (int) ne01, n_sb, (int) ne02, (int) n_used, (int) ne11,
                (int64_t) nb01, (int64_t) nb02, n_b16, s1, s2, ids_s1, glu_op, glu_limit);
        }
    };
    switch (type) {
        case GGML_TYPE_IQ2_S:   launch(std::integral_constant<ggml_type, GGML_TYPE_IQ2_S>{});   return true;
        case GGML_TYPE_IQ3_XXS: launch(std::integral_constant<ggml_type, GGML_TYPE_IQ3_XXS>{}); return true;
        case GGML_TYPE_IQ3_S:   launch(std::integral_constant<ggml_type, GGML_TYPE_IQ3_S>{});   return true;
        default:                return false;
    }
}

static bool iq_try_gemv_glu_sm60(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_tensor * gate, ggml_glu_op glu_op, float glu_limit) {
    const ggml_type type = src0->type;
    if (gate == nullptr || ids == nullptr ||
            (type != GGML_TYPE_IQ2_S && type != GGML_TYPE_IQ3_XXS && type != GGML_TYPE_IQ3_S)) {
        return false;
    }
    GGML_TENSOR_BINARY_OP_LOCALS;
    const size_t blk_sz = (type == GGML_TYPE_IQ2_S) ? sizeof(block_iq2_s)
                        : (type == GGML_TYPE_IQ3_XXS) ? sizeof(block_iq3_xxs)
                        : sizeof(block_iq3_s);
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 ||
            ids->nb[0] != sizeof(int32_t) || ne00 <= 0 || (ne00 % 256) != 0 || ne01 <= 0 ||
            ne10 != ne00 || nb00 != blk_sz || nb10 != sizeof(float) || nb0 != sizeof(float) ||
            ne03 != 1 || ne13 != 1 || dst->ne[3] != 1) {
        return false;
    }
    if (!ggml_cuda_is_aligned(src0, 2) || (nb01 % blk_sz) != 0 || (nb02 % 2) != 0) {
        return false;
    }
    if (gate->type != type || !ggml_are_same_shape(gate, src0) ||
            !ggml_are_same_stride(gate, src0) || !ggml_cuda_is_aligned(gate, 2)) {
        return false;
    }

    const int64_t n_slots  = ids->ne[0];
    const int64_t n_tok    = dst->ne[2];
    const int64_t m_blocks = (n_tok == 1) ? (ne01 + 3) / 4 : (ne01 + 1) / 2;
    if (m_blocks <= 0 || m_blocks > 65535 || n_slots <= 0 || n_slots > 65535 ||
            n_tok <= 0 || n_tok > 65535) {
        return false;
    }

    const int n_sb = (int) (ne00 >> 8);
    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    const size_t  nbytes_q8_1 = (size_t) (ne13 * ne12 * ne11 * ne10_padded) * sizeof(block_q8_1) / QK8_1;
    const int64_t y_row_stride = ne10_padded / QK8_1;
    cudaStream_t stream = ctx.stream();

    ggml_cuda_pool_alloc<char> src1_q8_1_pool(ctx.pool());
    char * src1_q8_1_ptr = nullptr;
    {
        const int64_t n_rows = ne11 * ne12 * ne13;
        const bool can_cache = ctx.q8_1_cache_buf != nullptr && ctx.curr_stream_no == 0 &&
                               ggml_is_contiguous(src1) && nbytes_q8_1 <= ctx.Q8_1_CACHE_SLOT_BYTES;
        bool cache_hit = false;
        if (can_cache) {
            int lru = 0;
            for (int s = 0; s < ctx.Q8_1_CACHE_SLOTS; ++s) {
                auto & slot = ctx.q8_1_cache[s];
                if (slot.src_data == src1->data && slot.src_type == src1->type &&
                        slot.ne10 == ne10 && slot.n_rows == n_rows) {
                    slot.tick = ++ctx.q8_1_cache_tick;
                    src1_q8_1_ptr = ctx.q8_1_cache_buf + (size_t) s * ctx.Q8_1_CACHE_SLOT_BYTES;
                    cache_hit = true;
                    break;
                }
                if (slot.src_data == nullptr ||
                        (ctx.q8_1_cache[lru].src_data != nullptr && slot.tick < ctx.q8_1_cache[lru].tick)) {
                    lru = s;
                }
            }
            if (!cache_hit) {
                src1_q8_1_ptr = ctx.q8_1_cache_buf + (size_t) lru * ctx.Q8_1_CACHE_SLOT_BYTES;
                auto & slot = ctx.q8_1_cache[lru];
                slot.src_data   = src1->data;
                slot.src_nbytes = ggml_nbytes(src1);
                slot.src_type   = src1->type;
                slot.ne10       = ne10;
                slot.n_rows     = n_rows;
                slot.tick       = ++ctx.q8_1_cache_tick;
            }
        } else {
            src1_q8_1_pool.alloc(nbytes_q8_1);
            src1_q8_1_ptr = src1_q8_1_pool.get();
        }
        if (!cache_hit) {
            const int64_t ts_src1 = (int64_t) sizeof(float);
            const int64_t s11 = nb11 / ts_src1;
            const int64_t s12 = nb12 / ts_src1;
            const int64_t s13 = nb13 / ts_src1;
            quantize_row_q8_1_cuda(src1->data, src1->type, src1_q8_1_ptr, ne10,
                    s11, s12, s13, ne10_padded, ne11, ne12, ne13, stream);
        }
    }

    const int64_t s1     = dst->nb[1] / (int64_t) sizeof(float);
    const int64_t s2     = dst->nb[2] / (int64_t) sizeof(float);
    const int64_t ids_s1 = ids->nb[1] / (int64_t) sizeof(int32_t);
    const dim3 grid((unsigned int) m_blocks, (unsigned int) n_slots, 1);

    auto launch = [&](auto type_tag) {
        constexpr ggml_type T = decltype(type_tag)::value;
        auto run_indep = [&](auto n_tag) {
            constexpr int NT = decltype(n_tag)::value;
            constexpr int NW = (NT <= 4) ? 4 : 2;
            constexpr int RPB = 2;
            constexpr int MAXT = NT * NW * 32;
            const dim3 g((unsigned int) ((ne01 + RPB * NW - 1) / (RPB * NW)), (unsigned int) n_slots, 1);
            const dim3 b(32, (unsigned int) (NT * NW), 1);
            iq_gemv_glu_indep_hfma2_sm60<T, RPB, NW, MAXT><<<g, b, 0, stream>>>(
                (const uint8_t *) src0->data, (const uint8_t *) gate->data,
                (const block_q8_1 *) src1_q8_1_ptr, (const int32_t *) ids->data,
                (float *) dst->data,
                (int) ne01, n_sb, (int) ne02, (int) ne11,
                (int64_t) nb01, (int64_t) nb02, y_row_stride, s1, s2, ids_s1, glu_op, glu_limit);
        };
        // IQ2_S is faster with independent gate+up warps on M=256/384 splits;
        // IQ3_XXS/IQ3_S stay on the paired-warp kernel (measured faster there).
        if constexpr (T == GGML_TYPE_IQ2_S) {
            if (n_tok >= 1 && n_tok <= 8) {
                switch (n_tok) {
                    case 1: run_indep(std::integral_constant<int, 1>{}); return;
                    case 2: run_indep(std::integral_constant<int, 2>{}); return;
                    case 3: run_indep(std::integral_constant<int, 3>{}); return;
                    case 4: run_indep(std::integral_constant<int, 4>{}); return;
                    case 5: run_indep(std::integral_constant<int, 5>{}); return;
                    case 6: run_indep(std::integral_constant<int, 6>{}); return;
                    case 7: run_indep(std::integral_constant<int, 7>{}); return;
                    case 8: run_indep(std::integral_constant<int, 8>{}); return;
                    default: break;
                }
            }
        }
        auto run = [&](auto shared_tag) {
            constexpr bool TS = decltype(shared_tag)::value;
            const dim3 block = TS ? dim3(32, (unsigned int) n_tok, 1) : dim3(128, 1, 1);
            iq_gemv_glu_hfma2_sm60<T, TS><<<grid, block, 0, stream>>>(
                (const uint8_t *) src0->data, (const uint8_t *) gate->data,
                (const block_q8_1 *) src1_q8_1_ptr, (const int32_t *) ids->data,
                (float *) dst->data,
                (int) ne01, n_sb, (int) ne02, (int) ne11,
                (int64_t) nb01, (int64_t) nb02, y_row_stride, s1, s2, ids_s1, glu_op, glu_limit);
        };
        if (n_tok == 1) run(std::false_type{});
        else            run(std::true_type{});
    };
    switch (type) {
        case GGML_TYPE_IQ2_S:   launch(std::integral_constant<ggml_type, GGML_TYPE_IQ2_S>{});   return true;
        case GGML_TYPE_IQ3_XXS: launch(std::integral_constant<ggml_type, GGML_TYPE_IQ3_XXS>{}); return true;
        case GGML_TYPE_IQ3_S:   launch(std::integral_constant<ggml_type, GGML_TYPE_IQ3_S>{});   return true;
        default:                return false;
    }
}

#if NV130
static __device__ __forceinline__ uint2 q_hfma2_iq4nl_lut_s8_u32(uint32_t q4) {
    constexpr uint32_t t0 = 0xBFAD9881u; // kvalues_iq4nl[0..3]   as int8 bytes
    constexpr uint32_t t1 = 0xF6EADDCFu; // kvalues_iq4nl[4..7]   as int8 bytes
    constexpr uint32_t t2 = 0x26190D01u; // kvalues_iq4nl[8..11]  as int8 bytes
    constexpr uint32_t t3 = 0x71594535u; // kvalues_iq4nl[12..15] as int8 bytes
    const uint32_t sel  = 0x32103210u | ((q4 & 0x88888888u) >> 1);
    const uint32_t lo0  = __byte_perm(t0, t1, q4);
    const uint32_t hi0  = __byte_perm(t2, t3, q4);
    const uint32_t tmp0 = __byte_perm(lo0, hi0, sel);
    const uint32_t q4h  = q4 >> 16;
    const uint32_t lo1  = __byte_perm(t0, t1, q4h);
    const uint32_t hi1  = __byte_perm(t2, t3, q4h);
    const uint32_t tmp1 = __byte_perm(lo1, hi1, sel >> 16);
    return make_uint2(__byte_perm(tmp0, tmp1, 0x6420u), __byte_perm(tmp0, tmp1, 0x7531u));
}
#endif

// Small-K (320) MUL_MAT_ID sub-warp GEMV for IQ4_NL/Q2_0 on NV130.
// 4 lanes per row, 4 warps/CTA -> 32 rows/CTA; Y is preloaded once per CTA.
template <ggml_type TYPE, int NB>
__launch_bounds__(128, 8)
static __global__ void iq_smallk_mmid_sm60(
        const uint8_t * __restrict__ W_ptr,
        const block_q8_1 * __restrict__ Y_ptr,
        const int32_t * __restrict__ ids_ptr,
        float * __restrict__ D_ptr,
        int M, int n_experts, int ne11,
        int64_t nb01, int64_t nb02, int64_t y_row_stride,
        int64_t s1, int64_t s2, int64_t ids_s1) {
#if NV130
    __shared__ int   s_y[NB][8];
    __shared__ int   s_yh[NB][8];
    __shared__ float s_dy[NB];

    const int tid  = threadIdx.x;
    const int slot = blockIdx.y;
    const int tok  = blockIdx.z;
    const int row  = blockIdx.x * 32 + (tid >> 2);
    const int sub  = tid & 3;
    const int32_t id = ids_ptr[slot + int64_t(tok) * ids_s1];
    float * D_exp = D_ptr + int64_t(slot) * s1 + int64_t(tok) * s2;

    if (id < 0 || id >= n_experts) {
        if (row < M && sub == 0) D_exp[row] = 0.0f;
        return;
    }

    const int y_slot = (ne11 == 1) ? 0 : (slot < ne11 ? slot : (slot % ne11));
    const block_q8_1 * y_base = Y_ptr + (int64_t(tok) * ne11 + y_slot) * y_row_stride;
    for (int i = tid; i < NB * 8; i += 128) {
        const int b = i >> 3;
        const int k = i & 7;
        const block_q8_1 * yb = y_base + b;
        const int v = __ldg(reinterpret_cast<const int *>(yb->qs) + k);
        s_y[b][k]  = v;
        s_yh[b][k] = no_dp4a_unpack_odd(v).hi;
        if (k == 0) s_dy[b] = __low2float(__ldg(&yb->ds));
    }
    __syncthreads();

    if (row >= M) return;
    const uint8_t * row_ptr = W_ptr + int64_t(id) * nb02 + int64_t(row) * nb01;
    float acc = 0.0f;
    if constexpr (TYPE == GGML_TYPE_IQ4_NL) {
        const block_iq4_nl * W_row = reinterpret_cast<const block_iq4_nl *>(row_ptr);
        #pragma unroll
        for (int it = 0; it < NB; ++it) {
            const int w_idx = it * 4 + sub;
            const int b = w_idx >> 2;
            const int j = w_idx & 3;
            const block_iq4_nl * blk = W_row + b;
            const uint32_t q4 = q_hfma2_load_u32_b2(blk->qs + 4 * j);
            const uint2 lut = q_hfma2_iq4nl_lut_s8_u32(q4);
            int s = q_hfma2_iq_vmad_pre_y((int) lut.x, no_dp4a_odd{ s_y[b][j], s_yh[b][j] }, 0);
            s = q_hfma2_iq_vmad_pre_y((int) lut.y, no_dp4a_odd{ s_y[b][j + 4], s_yh[b][j + 4] }, s);
            acc += (__half2float(__ldg(&blk->d)) * s_dy[b]) * (float) s;
        }
    } else {
        const block_q2_0 * W_row = reinterpret_cast<const block_q2_0 *>(row_ptr);
        #pragma unroll
        for (int it = 0; it < NB; ++it) {
            const int w_idx = it * 4 + sub;
            const int b = w_idx >> 3;
            const int iqs = (w_idx >> 2) & 1;
            const int j = w_idx & 3;
            const block_q2_0 * blk = W_row + b;
            const int16_t * qs = reinterpret_cast<const int16_t *>(blk->qs) + iqs * 4;
            const int q = qs[j];
            const int qe = __byte_perm(0x020100FF, 0x020100FF, q >> 0);
            const int qo = __byte_perm(0x020100FF, 0x020100FF, q >> 2);
            const int qx = __byte_perm(qe, qo, 0x5140);
            const int qy = __byte_perm(qe, qo, 0x7362);
            const int yb = b * 2 + iqs;
            int s = q_hfma2_iq_vmad_pre_y(qx, no_dp4a_odd{ s_y[yb][j * 2 + 0], s_yh[yb][j * 2 + 0] }, 0);
            s = q_hfma2_iq_vmad_pre_y(qy, no_dp4a_odd{ s_y[yb][j * 2 + 1], s_yh[yb][j * 2 + 1] }, s);
            acc += (__half2float(__ldg(&blk->d)) * s_dy[yb]) * (float) s;
        }
    }
    acc += __shfl_xor_sync(0xffffffffu, acc, 2, 4);
    acc += __shfl_xor_sync(0xffffffffu, acc, 1, 4);
    if (sub == 0) D_exp[row] = acc;
#else
    GGML_UNUSED_VARS(W_ptr, Y_ptr, ids_ptr, D_ptr, M, n_experts, ne11,
                     nb01, nb02, y_row_stride, s1, s2, ids_s1);
#endif
}

// Coalesced LDG.128 SMEM-staged subnormal HFMA2 small-K MUL_MAT_ID for IQ4_NL & Q2_0 on NV130.
// Packs FP32 Y directly into SMEM (no quantize_q8_1 launch), 64 rows/CTA, 2 lanes/row.
template <ggml_type TYPE, int NB, bool IS_N1>
__launch_bounds__(128, 4)
static __global__ void iq_smallk_hfma2_mmid_sm60(
        const uint8_t * __restrict__ W_ptr,
        const float   * __restrict__ Y_ptr,
        const int32_t * __restrict__ ids_ptr,
        float         * __restrict__ D_ptr,
        int M, int n_experts, int ne11,
        int64_t nb02, int s1, int s2, int ids_s1) {
#if NV130
    constexpr int R_CTA     = 64;
    constexpr int THR       = 128;
    constexpr int NB_W      = (TYPE == GGML_TYPE_IQ4_NL) ? NB : (NB / 2);
    constexpr int ROW_BYTES = NB_W * 18;
    constexpr int TILE_U4   = (R_CTA * ROW_BYTES) / 16;
    constexpr int U4_PT     = (TILE_U4 + THR - 1) / THR;

    __shared__ alignas(16) uint4 s_w[TILE_U4];
    __shared__ alignas(16) half2 s_yh[NB][16];
    __shared__ float s_yd[NB];
    __shared__ float s_ys[NB];

    const int tid  = threadIdx.x;
    const int slot = blockIdx.y;
    const int tok  = IS_N1 ? 0 : (int) blockIdx.z;
    const int row0 = blockIdx.x * R_CTA;

    const int32_t id = IS_N1 ? ids_ptr[slot] : ids_ptr[slot + int64_t(tok) * ids_s1];
    if ((unsigned) id >= (unsigned) n_experts) {
        const int r_loc = tid >> 1;
        const int sub   = tid & 1;
        const int row   = row0 + r_loc;
        if (row < M && sub == 0) {
            D_ptr[int64_t(slot) * s1 + int64_t(tok) * s2 + row] = 0.0f;
        }
        return;
    }

    const uint8_t * W_exp = W_ptr + int64_t(id) * nb02;
    const uint4 * w0 = reinterpret_cast<const uint4 *>(W_exp + int64_t(row0) * ROW_BYTES);
    uint4 pf[U4_PT];
    #pragma unroll
    for (int k = 0; k < U4_PT; ++k) {
        const int i = tid + k * THR;
        if (i < TILE_U4) pf[k] = __ldg(w0 + i);
    }

    const int y_slot = (ne11 == 1) ? 0 : slot;
    const float * y_base = Y_ptr + (int64_t(tok) * ne11 + y_slot) * (NB * 32);
    for (int i = tid; i < NB * 8; i += THR) {
        const int b = i >> 3;
        const int g = i & 7;
        const float4 f = __ldg(reinterpret_cast<const float4 *>(y_base) + i);
        float amax = fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w)));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        float ysum = (f.x + f.y) + (f.z + f.w);
        ysum += __shfl_xor_sync(0xffffffffu, ysum, 1);
        ysum += __shfl_xor_sync(0xffffffffu, ysum, 2);
        ysum += __shfl_xor_sync(0xffffffffu, ysum, 4);
        const float inv = (amax > 0.0f) ? __fdividef(2048.0f, amax) : 0.0f;
        s_yh[b][g * 2 + 0] = __float22half2_rn(make_float2(f.x * inv, f.z * inv));
        s_yh[b][g * 2 + 1] = __float22half2_rn(make_float2(f.y * inv, f.w * inv));
        if (g == 0) {
            s_yd[b] = amax * 8192.0f;
            s_ys[b] = (TYPE == GGML_TYPE_IQ4_NL ? -128.0f : -1.0f) * ysum;
        }
    }
    #pragma unroll
    for (int k = 0; k < U4_PT; ++k) {
        const int i = tid + k * THR;
        if (i < TILE_U4) s_w[i] = pf[k];
    }
    __syncthreads();

    const int r_loc = tid >> 1;
    const int sub   = tid & 1;
    const int row   = row0 + r_loc;
    if (row >= M) return;

    const uint8_t * row_bytes = reinterpret_cast<const uint8_t *>(s_w) + r_loc * ROW_BYTES;
    float acc = 0.0f;
    if constexpr (TYPE == GGML_TYPE_IQ4_NL) {
        #pragma unroll
        for (int b = sub; b < NB; b += 2) {
            const block_iq4_nl * blk = reinterpret_cast<const block_iq4_nl *>(row_bytes + b * 18);
            const float d = __half2float(blk->d);
            const uint16_t * p16 = reinterpret_cast<const uint16_t *>(blk->qs);
            half2 ha = make_half2(0.0f, 0.0f);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t q4 = uint32_t(p16[2 * j]) | (uint32_t(p16[2 * j + 1]) << 16);
                const uint2 u = q_hfma2_iq4nl_lut_u32(q4);
                const uint32_t le_u = u.x & 0x00FF00FFu;
                const uint32_t lo_u = (u.x >> 8) & 0x00FF00FFu;
                const uint32_t he_u = u.y & 0x00FF00FFu;
                const uint32_t ho_u = (u.y >> 8) & 0x00FF00FFu;
                ha = __hfma2(*reinterpret_cast<const half2 *>(&le_u), s_yh[b][j * 2 + 0], ha);
                ha = __hfma2(*reinterpret_cast<const half2 *>(&lo_u), s_yh[b][j * 2 + 1], ha);
                ha = __hfma2(*reinterpret_cast<const half2 *>(&he_u), s_yh[b][8 + j * 2 + 0], ha);
                ha = __hfma2(*reinterpret_cast<const half2 *>(&ho_u), s_yh[b][8 + j * 2 + 1], ha);
            }
            const float2 f2 = __half22float2(ha);
            acc += ((f2.x + f2.y) * s_yd[b] + s_ys[b]) * d;
        }
    } else {
        #pragma unroll
        for (int b64 = 0; b64 < NB_W; ++b64) {
            const block_q2_0 * blk = reinterpret_cast<const block_q2_0 *>(row_bytes + b64 * 18);
            const float d = __half2float(blk->d);
            const uint16_t * p16 = reinterpret_cast<const uint16_t *>(blk->qs) + sub * 4;
            const int yb = b64 * 2 + sub;
            half2 ha = make_half2(0.0f, 0.0f);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t q  = p16[j];
                const uint32_t qe = __byte_perm(0x03020100u, 0x03020100u, q);
                const uint32_t qo = __byte_perm(0x03020100u, 0x03020100u, q >> 2);
                const uint32_t ev02 = __byte_perm(qe, 0u, 0x4140u);
                const uint32_t od13 = __byte_perm(qo, 0u, 0x4140u);
                const uint32_t ev46 = __byte_perm(qe, 0u, 0x4342u);
                const uint32_t od57 = __byte_perm(qo, 0u, 0x4342u);
                ha = __hfma2(*reinterpret_cast<const half2 *>(&ev02), s_yh[yb][j * 4 + 0], ha);
                ha = __hfma2(*reinterpret_cast<const half2 *>(&od13), s_yh[yb][j * 4 + 1], ha);
                ha = __hfma2(*reinterpret_cast<const half2 *>(&ev46), s_yh[yb][j * 4 + 2], ha);
                ha = __hfma2(*reinterpret_cast<const half2 *>(&od57), s_yh[yb][j * 4 + 3], ha);
            }
            const float2 f2 = __half22float2(ha);
            acc += ((f2.x + f2.y) * s_yd[yb] + s_ys[yb]) * d;
        }
    }
    acc += __shfl_xor_sync(0xffffffffu, acc, 1, 2);
    if (sub == 0) {
        D_ptr[int64_t(slot) * s1 + int64_t(tok) * s2 + row] = acc;
    }
#else
    GGML_UNUSED_VARS(W_ptr, Y_ptr, ids_ptr, D_ptr, M, n_experts, ne11, nb02, s1, s2, ids_s1);
#endif
}

static bool iq_smallk_try_mmid_sm60(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst) {
    const ggml_type type = src0->type;
    if (!ids || (type != GGML_TYPE_IQ4_NL && type != GGML_TYPE_Q2_0)) return false;
    GGML_TENSOR_BINARY_OP_LOCALS;
    const size_t blk_sz = (type == GGML_TYPE_IQ4_NL) ? sizeof(block_iq4_nl) : sizeof(block_q2_0);
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 ||
            ids->nb[0] != sizeof(int32_t) || (ids->nb[1] % sizeof(int32_t)) != 0 ||
            (ne00 != 256 && ne00 != 320 && ne00 != 384) || ne01 <= 0 || ne10 != ne00 || nb00 != blk_sz ||
            nb10 != sizeof(float) || nb0 != sizeof(float) ||
            ne03 != 1 || ne13 != 1 || dst->ne[3] != 1) {
        return false;
    }
    if (!ggml_cuda_is_aligned(src0, 2) || (nb01 % 2) != 0 || (nb02 % 2) != 0) return false;
    const int64_t n_slots = ids->ne[0];
    const int64_t n_tok   = dst->ne[2];
    if (n_slots <= 0 || n_slots > 65535 || n_tok <= 0 || n_tok > 8) {
        return false;
    }

    // Fast path: coalesced LDG.128 SMEM-staged subnormal HFMA2 (zero quantize_q8_1 launch).
    // Individual rows are NB_W*18 bytes (not 16B-aligned), but each 64-row CTA tile is 64*NB_W*18 (always 128B-aligned).
    const int64_t row_bytes_expected = (type == GGML_TYPE_IQ4_NL ? (ne00 / 32) : (ne00 / 64)) * 18;
    const bool can_hfma2 = (ne01 % 64 == 0) &&
            ((int64_t) nb01 == row_bytes_expected) &&
            ((reinterpret_cast<uintptr_t>(src0->data) % 16) == 0) && ((nb02 % 16) == 0) &&
            ggml_is_contiguous(src1) && ggml_cuda_is_aligned(src1, 16) &&
            (ne11 == 1 || ne11 >= n_slots) &&
            (ne01 / 64) <= 65535 &&
            (n_tok <= 4);
    if (can_hfma2) {
        cudaStream_t stream  = ctx.stream();
        const int64_t s1     = dst->nb[1] / (int64_t) sizeof(float);
        const int64_t s2     = dst->nb[2] / (int64_t) sizeof(float);
        const int64_t ids_s1 = ids->nb[1] / (int64_t) sizeof(int32_t);
        const dim3 grid((unsigned int) (ne01 / 64), (unsigned int) n_slots, (unsigned int) n_tok);
        auto launch_h = [&](auto type_tag, auto nb_tag, auto n1_tag) {
            constexpr ggml_type T  = decltype(type_tag)::value;
            constexpr int       NB = decltype(nb_tag)::value;
            constexpr bool      N1 = decltype(n1_tag)::value;
            iq_smallk_hfma2_mmid_sm60<T, NB, N1><<<grid, 128, 0, stream>>>(
                (const uint8_t *) src0->data, (const float *) src1->data,
                (const int32_t *) ids->data, (float *) dst->data,
                (int) ne01, (int) ne02, (int) ne11,
                (int64_t) nb02, (int) s1, (int) s2, (int) ids_s1);
        };
        auto launch_h_nb = [&](auto type_tag, auto n1_tag) {
            if (ne00 == 256)      launch_h(type_tag, std::integral_constant<int, 8>{},  n1_tag);
            else if (ne00 == 320) launch_h(type_tag, std::integral_constant<int, 10>{}, n1_tag);
            else                  launch_h(type_tag, std::integral_constant<int, 12>{}, n1_tag);
        };
        auto launch_h_type = [&](auto n1_tag) {
            if (type == GGML_TYPE_IQ4_NL) launch_h_nb(std::integral_constant<ggml_type, GGML_TYPE_IQ4_NL>{}, n1_tag);
            else                          launch_h_nb(std::integral_constant<ggml_type, GGML_TYPE_Q2_0>{},   n1_tag);
        };
        if (n_tok == 1) launch_h_type(std::integral_constant<bool, true>{});
        else            launch_h_type(std::integral_constant<bool, false>{});
        return true;
    }

    if (type == GGML_TYPE_IQ4_NL && n_tok == 1) return false;
    const int64_t m_blocks = (ne01 + 31) / 32;
    if (m_blocks <= 0 || m_blocks > 65535) {
        return false;
    }

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    const size_t  nbytes_q8_1 = (size_t) (ne13 * ne12 * ne11 * ne10_padded) * sizeof(block_q8_1) / QK8_1;
    const int64_t y_row_stride = ne10_padded / QK8_1;
    cudaStream_t stream = ctx.stream();

    ggml_cuda_pool_alloc<char> src1_q8_1_pool(ctx.pool());
    char * src1_q8_1_ptr = nullptr;
    {
        const int64_t n_rows = ne11 * ne12 * ne13;
        const bool can_cache = ctx.q8_1_cache_buf != nullptr && ctx.curr_stream_no == 0 &&
                               ggml_is_contiguous(src1) && nbytes_q8_1 <= ctx.Q8_1_CACHE_SLOT_BYTES;
        bool cache_hit = false;
        if (can_cache) {
            int lru = 0;
            for (int s = 0; s < ctx.Q8_1_CACHE_SLOTS; ++s) {
                auto & slot = ctx.q8_1_cache[s];
                if (slot.src_data == src1->data && slot.src_type == src1->type &&
                        slot.ne10 == ne10 && slot.n_rows == n_rows) {
                    slot.tick = ++ctx.q8_1_cache_tick;
                    src1_q8_1_ptr = ctx.q8_1_cache_buf + (size_t) s * ctx.Q8_1_CACHE_SLOT_BYTES;
                    cache_hit = true;
                    break;
                }
                if (slot.src_data == nullptr ||
                        (ctx.q8_1_cache[lru].src_data != nullptr && slot.tick < ctx.q8_1_cache[lru].tick)) {
                    lru = s;
                }
            }
            if (!cache_hit) {
                src1_q8_1_ptr = ctx.q8_1_cache_buf + (size_t) lru * ctx.Q8_1_CACHE_SLOT_BYTES;
                auto & slot = ctx.q8_1_cache[lru];
                slot.src_data   = src1->data;
                slot.src_nbytes = ggml_nbytes(src1);
                slot.src_type   = src1->type;
                slot.ne10       = ne10;
                slot.n_rows     = n_rows;
                slot.tick       = ++ctx.q8_1_cache_tick;
            }
        } else {
            src1_q8_1_pool.alloc(nbytes_q8_1);
            src1_q8_1_ptr = src1_q8_1_pool.get();
        }
        if (!cache_hit) {
            const int64_t ts_src1 = (int64_t) sizeof(float);
            const int64_t s11 = nb11 / ts_src1;
            const int64_t s12 = nb12 / ts_src1;
            const int64_t s13 = nb13 / ts_src1;
            quantize_row_q8_1_cuda(src1->data, src1->type, src1_q8_1_ptr, ne10,
                    s11, s12, s13, ne10_padded, ne11, ne12, ne13, stream);
        }
    }

    const int64_t s1     = dst->nb[1] / (int64_t) sizeof(float);
    const int64_t s2     = dst->nb[2] / (int64_t) sizeof(float);
    const int64_t ids_s1 = ids->nb[1] / (int64_t) sizeof(int32_t);
    const dim3 grid((unsigned int) m_blocks, (unsigned int) n_slots, (unsigned int) n_tok);
    auto launch = [&](auto type_tag, auto nb_tag) {
        constexpr ggml_type T = decltype(type_tag)::value;
        constexpr int NB = decltype(nb_tag)::value;
        iq_smallk_mmid_sm60<T, NB><<<grid, 128, 0, stream>>>(
            (const uint8_t *) src0->data, (const block_q8_1 *) src1_q8_1_ptr,
            (const int32_t *) ids->data, (float *) dst->data,
            (int) ne01, (int) ne02, (int) ne11,
            (int64_t) nb01, (int64_t) nb02, y_row_stride, s1, s2, ids_s1);
    };
    auto launch_nb = [&](auto type_tag) {
        if (ne00 == 256)      launch(type_tag, std::integral_constant<int, 8>{});
        else if (ne00 == 320) launch(type_tag, std::integral_constant<int, 10>{});
        else                  launch(type_tag, std::integral_constant<int, 12>{});
    };
    if (type == GGML_TYPE_IQ4_NL) launch_nb(std::integral_constant<ggml_type, GGML_TYPE_IQ4_NL>{});
    else                          launch_nb(std::integral_constant<ggml_type, GGML_TYPE_Q2_0>{});
    return true;
}

// Pack Y [N, K] FP32 -> per-16-half-block even/odd scaled half2 [-2048, 2048] + float2(amax*2048, -128*ysum16)
// for zero-PRMT/zero-HADD2 subnormal INT8 HFMA2 dot products on sm_60.
__launch_bounds__(128, 8)
static __global__ void q8_0_pack_y_h2_sm60(
        const float  * __restrict__ Y_ptr,
        half2        * __restrict__ Yh_ptr,
        float2       * __restrict__ Yds_ptr,
        int N, int n_b32, int nb11_f) {
#if NV130
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane_id = threadIdx.x & 31;
    const int total_b = N * n_b32;
    if (warp_id >= total_b) return;

    const int j      = warp_id / n_b32;
    const int b32    = warp_id - j * n_b32;
    const int half16 = lane_id >> 4; // 0 or 1
    const int l16    = lane_id & 15; // 0..15
    const float v    = Y_ptr[int64_t(j) * nb11_f + (b32 << 5) + lane_id];

    float amax = fabsf(v);
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));

    float ysum = v;
    ysum += __shfl_xor_sync(0xffffffffu, ysum, 1);
    ysum += __shfl_xor_sync(0xffffffffu, ysum, 2);
    ysum += __shfl_xor_sync(0xffffffffu, ysum, 4);
    ysum += __shfl_xor_sync(0xffffffffu, ysum, 8);

    const float inv_y = (amax > 0.0f) ? (2048.0f / amax) : 0.0f;
    const float vs    = v * inv_y;
    const float vs_p2 = __shfl_down_sync(0xffffffffu, vs, 2);
    const int64_t out_h2_base = int64_t(warp_id) * 16 + half16 * 8 + (l16 >> 2) * 2;
    if ((l16 & 3) == 0) {
        Yh_ptr[out_h2_base + 0] = __float22half2_rn(make_float2(vs, vs_p2));
    } else if ((l16 & 3) == 1) {
        Yh_ptr[out_h2_base + 1] = __float22half2_rn(make_float2(vs, vs_p2));
    }
    if (l16 == 0) {
        Yds_ptr[int64_t(warp_id) * 2 + half16] = make_float2(amax * 2048.0f, -128.0f * ysum);
    }
#else
    GGML_UNUSED_VARS(Y_ptr, Yh_ptr, Yds_ptr, N, n_b32, nb11_f);
#endif
}

// Lean small-N (BN=1..4) Q8_0 subnormal HFMA2 GEMM (+ optional fused GLU) on NV130.
// Single HFMA2 chain (when BN*(1+HAS_GATE)>=4), __hadd reduction, hoisted d next to qs,
// and FAST_SWIGLU template (shrinks epilogue 4.4 KB -> <0.8 KB, drops REG 92/112 -> <=80 = 6 CTA/SM).
template <int BN, bool X_PADDED, bool HAS_GATE, int RPW_OVR = 0, int WARPS = 4, bool FAST_SWIGLU = false>
__launch_bounds__(WARPS * 32, (WARPS == 1) ? 16 : ((WARPS == 2) ? ((BN <= 2 && !HAS_GATE) ? 12 : 8) : 6))
static __global__ void q8_0_gemm_hfma2_small_n_sm60(
        const uint8_t * __restrict__ W_ptr,
        const uint8_t * __restrict__ G_ptr,
        const half2   * __restrict__ Yh_ptr,
        const float2  * __restrict__ Yds_ptr,
        float         * __restrict__ D_ptr,
        int M, int K, int nb01, int ldc,
        ggml_glu_op glu_op, float glu_limit,
        half * __restrict__ peer_out = nullptr) {
#if NV130
    constexpr int RPW = (RPW_OVR > 0) ? RPW_OVR : (HAS_GATE ? 1 : 2);
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int row0    = (blockIdx.x * WARPS + warp_id) * RPW;
    if (row0 >= M) return;

    const int n_b32     = K >> 5;
    const int b_in_w    = lane_id >> 1; // 0..15
    const int half16    = lane_id & 1;  // 0..1 (16 weights/lane)
    const int K2        = K >> 1;
    const int n_b16     = K >> 4;
    const int sub       = b_in_w & 3;
    const int sup_q_off = sub * 32 + half16 * 16;

    float acc[RPW][BN];
    float acc_g[RPW][BN];
    #pragma unroll
    for (int r = 0; r < RPW; ++r) {
        #pragma unroll
        for (int j = 0; j < BN; ++j) {
            acc[r][j] = 0.0f;
            if constexpr (HAS_GATE) acc_g[r][j] = 0.0f;
        }
    }

    // Hoist loop-invariant row pointers (clamped to M-1, zero XMAD and zero row<M branch in K-loop).
    const super_q8_0_x4 * w_sup[X_PADDED ? RPW : 1];
    const super_q8_0_x4 * g_sup[(X_PADDED && HAS_GATE) ? RPW : 1];
    const block_q8_0    * w_blk[X_PADDED ? 1 : RPW];
    const block_q8_0    * g_blk[(!X_PADDED && HAS_GATE) ? RPW : 1];
    #pragma unroll
    for (int r = 0; r < RPW; ++r) {
        const int rr = min(row0 + r, M - 1);
        if constexpr (X_PADDED) {
            w_sup[r] = reinterpret_cast<const super_q8_0_x4 *>(W_ptr + int64_t(rr) * nb01) + (b_in_w >> 2);
            if constexpr (HAS_GATE) {
                g_sup[r] = reinterpret_cast<const super_q8_0_x4 *>(G_ptr + int64_t(rr) * nb01) + (b_in_w >> 2);
            }
        } else {
            w_blk[r] = reinterpret_cast<const block_q8_0 *>(W_ptr + int64_t(rr) * nb01) + b_in_w;
            if constexpr (HAS_GATE) {
                g_blk[r] = reinterpret_cast<const block_q8_0 *>(G_ptr + int64_t(rr) * nb01) + b_in_w;
            }
        }
    }

    auto accum_q4 = [&](const uint32_t q4[4], float dw, const half2 yh[BN][8], const float2 yds[BN], float out_acc[BN]) {
        half2 w[8];
        no_int8x4_to_half2x2_sub_raw(q4[0], w[0], w[1]);
        no_int8x4_to_half2x2_sub_raw(q4[1], w[2], w[3]);
        no_int8x4_to_half2x2_sub_raw(q4[2], w[4], w[5]);
        no_int8x4_to_half2x2_sub_raw(q4[3], w[6], w[7]);

        if constexpr (BN >= 3 || (BN >= 2 && HAS_GATE)) {
            // Single HFMA2 chain per token: BN*(1+HAS_GATE) >= 4 independent chains cover latency (-8 regs, -8 HADD2).
            #pragma unroll
            for (int j = 0; j < BN; ++j) {
                half2 ha = __hmul2(w[0], yh[j][0]);
                ha = __hfma2(w[1], yh[j][1], ha);
                ha = __hfma2(w[2], yh[j][2], ha);
                ha = __hfma2(w[3], yh[j][3], ha);
                ha = __hfma2(w[4], yh[j][4], ha);
                ha = __hfma2(w[5], yh[j][5], ha);
                ha = __hfma2(w[6], yh[j][6], ha);
                ha = __hfma2(w[7], yh[j][7], ha);
                const float dot = __half2float(__hadd(__low2half(ha), __high2half(ha)));
                out_acc[j] = fmaf(fmaf(dot, yds[j].x, yds[j].y), dw, out_acc[j]);
            }
        } else {
            #pragma unroll
            for (int j = 0; j < BN; ++j) {
                half2 ha0 = __hmul2(w[0], yh[j][0]);
                half2 ha1 = __hmul2(w[1], yh[j][1]);
                ha0 = __hfma2(w[2], yh[j][2], ha0);
                ha1 = __hfma2(w[3], yh[j][3], ha1);
                ha0 = __hfma2(w[4], yh[j][4], ha0);
                ha1 = __hfma2(w[5], yh[j][5], ha1);
                ha0 = __hfma2(w[6], yh[j][6], ha0);
                ha1 = __hfma2(w[7], yh[j][7], ha1);
                const half2 hs = __hadd2(ha0, ha1);
                const float dot = __half2float(__hadd(__low2half(hs), __high2half(hs)));
                out_acc[j] = fmaf(fmaf(dot, yds[j].x, yds[j].y), dw, out_acc[j]);
            }
        }
    };

    const half2  * yh_p  = Yh_ptr  + (b_in_w << 4) + (half16 << 3);
    const float2 * yds_p = Yds_ptr + (b_in_w << 1) + half16;

    for (int b0 = 0; b0 < n_b32; b0 += 16) {
        if (b0 + b_in_w < n_b32) {
            half2 yh[BN][8];
            float2 yds[BN];
            #pragma unroll
            for (int j = 0; j < BN; ++j) {
                uint4 * dst = reinterpret_cast<uint4 *>(yh[j]);
                const uint4 * src = reinterpret_cast<const uint4 *>(yh_p + int64_t(j) * K2);
                dst[0] = __ldg(&src[0]);
                dst[1] = __ldg(&src[1]);
                yds[j] = __ldg(&yds_p[int64_t(j) * n_b16]);
            }

            #pragma unroll
            for (int r = 0; r < RPW; ++r) {
                uint32_t q4[4];
                half dh;
                if constexpr (X_PADDED) {
                    const uint2 * qp2 = reinterpret_cast<const uint2 *>(w_sup[r]->qs + sup_q_off);
                    dh = __ldcs(&w_sup[r]->d[sub]);
                    const uint2 a = __ldcs(&qp2[0]);
                    const uint2 b = __ldcs(&qp2[1]);
                    q4[0] = a.x; q4[1] = a.y; q4[2] = b.x; q4[3] = b.y;
                } else {
                    dh = __ldcs(&w_blk[r]->d);
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) q4[k] = q_hfma2_load_u32_b2(w_blk[r]->qs + half16 * 16 + k * 4);
                }
                accum_q4(q4, __half2float(dh), yh, yds, acc[r]);
                if constexpr (HAS_GATE) {
                    if constexpr (X_PADDED) {
                        const uint2 * qp2 = reinterpret_cast<const uint2 *>(g_sup[r]->qs + sup_q_off);
                        dh = __ldcs(&g_sup[r]->d[sub]);
                        const uint2 a = __ldcs(&qp2[0]);
                        const uint2 b = __ldcs(&qp2[1]);
                        q4[0] = a.x; q4[1] = a.y; q4[2] = b.x; q4[3] = b.y;
                    } else {
                        dh = __ldcs(&g_blk[r]->d);
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) q4[k] = q_hfma2_load_u32_b2(g_blk[r]->qs + half16 * 16 + k * 4);
                    }
                    accum_q4(q4, __half2float(dh), yh, yds, acc_g[r]);
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < RPW; ++r) {
            if constexpr (X_PADDED) {
                w_sup[r] += 4;
                if constexpr (HAS_GATE) g_sup[r] += 4;
            } else {
                w_blk[r] += 16;
                if constexpr (HAS_GATE) g_blk[r] += 16;
            }
        }
        yh_p  += 256;
        yds_p += 32;
    }

    // Compact epilogue: reduce all BN outputs first, then single lane_id==0 store loop (0.7 KB vs 4.4 KB).
    #pragma unroll
    for (int r = 0; r < RPW; ++r) {
        #pragma unroll
        for (int j = 0; j < BN; ++j) {
            acc[r][j] = warp_reduce_sum<32>(acc[r][j]);
            if constexpr (HAS_GATE) {
                acc_g[r][j] = warp_reduce_sum<32>(acc_g[r][j]);
            }
        }
        if (lane_id == 0 && row0 + r < M) {
            float * dst_p = D_ptr + (row0 + r);
            #pragma unroll
            for (int j = 0; j < BN; ++j) {
                *dst_p = HAS_GATE ? q_hfma2_apply_glu_t<FAST_SWIGLU>(acc[r][j], acc_g[r][j], glu_op, glu_limit) : acc[r][j];
                dst_p += ldc;
            }
        }
    }
    if constexpr (!HAS_GATE && (RPW == 4 || (RPW == 2 && WARPS == 4))) {
        if (peer_out != nullptr) {
            constexpr int R_CTA = WARPS * RPW;
            constexpr int U2_PER_COL = R_CTA >> 2;
            __shared__ float s_row[BN][R_CTA];
            if (lane_id == 0) {
                #pragma unroll
                for (int j = 0; j < BN; ++j) {
                    #pragma unroll
                    for (int r = 0; r < RPW; ++r) {
                        s_row[j][warp_id * RPW + r] = acc[r][j];
                    }
                }
            }
            __syncthreads();
            if (threadIdx.x < BN * U2_PER_COL) {
                const int j = threadIdx.x / U2_PER_COL;
                const int k = threadIdx.x - j * U2_PER_COL;
                const int b = k * 4;
                const half2 h0 = __float22half2_rn(make_float2(s_row[j][b + 0], s_row[j][b + 1]));
                const half2 h1 = __float22half2_rn(make_float2(s_row[j][b + 2], s_row[j][b + 3]));
                uint2 u;
                memcpy(&u.x, &h0, sizeof(uint32_t));
                memcpy(&u.y, &h1, sizeof(uint32_t));
                reinterpret_cast<uint2 *>(peer_out + int64_t(j) * ldc)[blockIdx.x * U2_PER_COL + k] = u;
            }
        }
    }
#else
    GGML_UNUSED_VARS(W_ptr, G_ptr, Yh_ptr, Yds_ptr, D_ptr, M, K, nb01, ldc, glu_op, glu_limit, peer_out);
#endif
}

static inline bool nv_opt_q8_shflx() {
    static const bool v = nv_opt_global() && nv_env_enabled("NV_OPT_Q8_SHFLX");
    return v;
}

// Warp-SHFL X Q8_0 GEMV/small-N (N=4..8, K%256==0, zero SMEM, zero __syncthreads).
// Uses existing q8_0_pack_y_h2_sm60 layout (ev/od half2 + per-16 float2 yds).
// Keeps q_hfma2_vec_sm60 and q8_0_gemm_hfma2_small_n_sm60 intact.
template <int BN, int R_ROWS, bool X_PADDED>
static __global__ void q8_0_shflx_k8_sm60(
        const uint8_t * __restrict__ W_ptr,
        const half2   * __restrict__ Yh_ptr,
        const float2  * __restrict__ Yds_ptr,
        float         * __restrict__ D_ptr,
        int M, int K, int nb01, int ldc) {
#if NV130
    constexpr int K_LANES       = 8;
    constexpr int ROWS_PER_GRP  = 32 / K_LANES; // 4
    constexpr int ROWS_PER_WARP = ROWS_PER_GRP * R_ROWS;

    const int lane   = threadIdx.x & 31;
    const int warp   = threadIdx.x >> 5;
    const int lane_k = lane & 7;
    const int r_in_w = lane >> 3;
    const int row0   = (blockIdx.x * 4 + warp) * ROWS_PER_WARP + r_in_w * R_ROWS;

    const int n_b32 = K >> 5;
    const int n_b16 = K >> 4;
    const int K2    = K >> 1;

    float acc[R_ROWS][BN];
    #pragma unroll
    for (int r = 0; r < R_ROWS; ++r) {
        #pragma unroll
        for (int j = 0; j < BN; ++j) {
            acc[r][j] = 0.0f;
        }
    }

    const uint8_t * W_rows[R_ROWS];
    #pragma unroll
    for (int r = 0; r < R_ROWS; ++r) {
        W_rows[r] = W_ptr + int64_t(min(row0 + r, M - 1)) * nb01;
    }

    const int src_base = lane_k << 2;
    const int y0_lane  = lane_k << 1;
    const int y1_lane  = y0_lane | 1;

    for (int b0 = 0; b0 < n_b32; b0 += K_LANES) {
        uint4  yv[BN];
        float2 yds_my[BN];
        #pragma unroll
        for (int j = 0; j < BN; ++j) {
            yv[j] = __ldg(reinterpret_cast<const uint4 *>(Yh_ptr + int64_t(j) * K2 + (b0 << 4)) + lane);
            if (lane < 16) {
                yds_my[j] = __ldg(&Yds_ptr[int64_t(j) * n_b16 + (b0 << 1) + lane]);
            }
        }

        const int g_b32 = b0 + lane_k;
        #pragma unroll
        for (int r = 0; r < R_ROWS; ++r) {
            uint2 qa, qb, qc, qd;
            float dw;
            if constexpr (X_PADDED) {
                const super_q8_0_x4 * sup = reinterpret_cast<const super_q8_0_x4 *>(W_rows[r]) + (g_b32 >> 2);
                const int sub = g_b32 & 3;
                const uint2 * qp = reinterpret_cast<const uint2 *>(sup->qs + sub * 32);
                qa = __ldcs(&qp[0]);
                qb = __ldcs(&qp[1]);
                qc = __ldcs(&qp[2]);
                qd = __ldcs(&qp[3]);
                dw = __half2float(__ldcs(&sup->d[sub]));
            } else {
                const block_q8_0 * blk = reinterpret_cast<const block_q8_0 *>(W_rows[r]) + g_b32;
                qa.x = q_hfma2_load_u32_b2(blk->qs +  0); qa.y = q_hfma2_load_u32_b2(blk->qs +  4);
                qb.x = q_hfma2_load_u32_b2(blk->qs +  8); qb.y = q_hfma2_load_u32_b2(blk->qs + 12);
                qc.x = q_hfma2_load_u32_b2(blk->qs + 16); qc.y = q_hfma2_load_u32_b2(blk->qs + 20);
                qd.x = q_hfma2_load_u32_b2(blk->qs + 24); qd.y = q_hfma2_load_u32_b2(blk->qs + 28);
                dw = __half2float(__ldcs(&blk->d));
            }

            half2 w[16];
            no_int8x4_to_half2x2_sub_raw(qa.x, w[ 0], w[ 1]);
            no_int8x4_to_half2x2_sub_raw(qa.y, w[ 2], w[ 3]);
            no_int8x4_to_half2x2_sub_raw(qb.x, w[ 4], w[ 5]);
            no_int8x4_to_half2x2_sub_raw(qb.y, w[ 6], w[ 7]);
            no_int8x4_to_half2x2_sub_raw(qc.x, w[ 8], w[ 9]);
            no_int8x4_to_half2x2_sub_raw(qc.y, w[10], w[11]);
            no_int8x4_to_half2x2_sub_raw(qd.x, w[12], w[13]);
            no_int8x4_to_half2x2_sub_raw(qd.y, w[14], w[15]);

            #pragma unroll
            for (int j = 0; j < BN; ++j) {
                half2 ha0 = make_half2(0.0f, 0.0f), ha1 = make_half2(0.0f, 0.0f);
                half2 hb0 = make_half2(0.0f, 0.0f), hb1 = make_half2(0.0f, 0.0f);
                {
                    const int s0 = src_base + 0;
                    const uint32_t ux = __shfl_sync(0xffffffffu, yv[j].x, s0);
                    const uint32_t uy = __shfl_sync(0xffffffffu, yv[j].y, s0);
                    const uint32_t uz = __shfl_sync(0xffffffffu, yv[j].z, s0);
                    const uint32_t uw = __shfl_sync(0xffffffffu, yv[j].w, s0);
                    ha0 = __hfma2(w[0], *reinterpret_cast<const half2 *>(&ux), ha0);
                    ha1 = __hfma2(w[1], *reinterpret_cast<const half2 *>(&uy), ha1);
                    ha0 = __hfma2(w[2], *reinterpret_cast<const half2 *>(&uz), ha0);
                    ha1 = __hfma2(w[3], *reinterpret_cast<const half2 *>(&uw), ha1);
                }
                {
                    const int s1 = src_base + 1;
                    const uint32_t ux = __shfl_sync(0xffffffffu, yv[j].x, s1);
                    const uint32_t uy = __shfl_sync(0xffffffffu, yv[j].y, s1);
                    const uint32_t uz = __shfl_sync(0xffffffffu, yv[j].z, s1);
                    const uint32_t uw = __shfl_sync(0xffffffffu, yv[j].w, s1);
                    ha0 = __hfma2(w[4], *reinterpret_cast<const half2 *>(&ux), ha0);
                    ha1 = __hfma2(w[5], *reinterpret_cast<const half2 *>(&uy), ha1);
                    ha0 = __hfma2(w[6], *reinterpret_cast<const half2 *>(&uz), ha0);
                    ha1 = __hfma2(w[7], *reinterpret_cast<const half2 *>(&uw), ha1);
                }
                {
                    const int s2 = src_base + 2;
                    const uint32_t ux = __shfl_sync(0xffffffffu, yv[j].x, s2);
                    const uint32_t uy = __shfl_sync(0xffffffffu, yv[j].y, s2);
                    const uint32_t uz = __shfl_sync(0xffffffffu, yv[j].z, s2);
                    const uint32_t uw = __shfl_sync(0xffffffffu, yv[j].w, s2);
                    hb0 = __hfma2(w[ 8], *reinterpret_cast<const half2 *>(&ux), hb0);
                    hb1 = __hfma2(w[ 9], *reinterpret_cast<const half2 *>(&uy), hb1);
                    hb0 = __hfma2(w[10], *reinterpret_cast<const half2 *>(&uz), hb0);
                    hb1 = __hfma2(w[11], *reinterpret_cast<const half2 *>(&uw), hb1);
                }
                {
                    const int s3 = src_base + 3;
                    const uint32_t ux = __shfl_sync(0xffffffffu, yv[j].x, s3);
                    const uint32_t uy = __shfl_sync(0xffffffffu, yv[j].y, s3);
                    const uint32_t uz = __shfl_sync(0xffffffffu, yv[j].z, s3);
                    const uint32_t uw = __shfl_sync(0xffffffffu, yv[j].w, s3);
                    hb0 = __hfma2(w[12], *reinterpret_cast<const half2 *>(&ux), hb0);
                    hb1 = __hfma2(w[13], *reinterpret_cast<const half2 *>(&uy), hb1);
                    hb0 = __hfma2(w[14], *reinterpret_cast<const half2 *>(&uz), hb0);
                    hb1 = __hfma2(w[15], *reinterpret_cast<const half2 *>(&uw), hb1);
                }
                const float2 fa = __half22float2(__hadd2(ha0, ha1));
                const float2 fb = __half22float2(__hadd2(hb0, hb1));
                const float s0x = __shfl_sync(0xffffffffu, yds_my[j].x, y0_lane);
                const float s0y = __shfl_sync(0xffffffffu, yds_my[j].y, y0_lane);
                const float s1x = __shfl_sync(0xffffffffu, yds_my[j].x, y1_lane);
                const float s1y = __shfl_sync(0xffffffffu, yds_my[j].y, y1_lane);
                acc[r][j] += ((fa.x + fa.y) * s0x + s0y + (fb.x + fb.y) * s1x + s1y) * dw;
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < R_ROWS; ++r) {
        const int row = row0 + r;
        if (row < M) {
            #pragma unroll
            for (int j = 0; j < BN; ++j) {
                float v = acc[r][j];
                v += __shfl_xor_sync(0xffffffffu, v, 4, 8);
                v += __shfl_xor_sync(0xffffffffu, v, 2, 8);
                v += __shfl_xor_sync(0xffffffffu, v, 1, 8);
                if (lane_k == 0) D_ptr[int64_t(j) * ldc + row] = v;
            }
        }
    }
#else
    GGML_UNUSED_VARS(W_ptr, Yh_ptr, Yds_ptr, D_ptr, M, K, nb01, ldc);
    NO_DEVICE_CODE;
#endif
}

static bool q8_0_try_gemm_small_n_sm60(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const ggml_tensor * gate, ggml_glu_op glu_op, float glu_limit) {
    GGML_TENSOR_BINARY_OP_LOCALS;
    const bool has_gate = (gate != nullptr);
    const int64_t min_m = (ne11 == 1 && !has_gate) ? 1024 : 256;
    // N=4 wins on large M (6144+ at any K>=256) or long K (4096+ at K>=8192); avoids M=4096,K=2048 regression.
    const bool use_shflx = nv_opt_q8_shflx() && !has_gate && (ne00 % 256) == 0 &&
                           ((ne11 >= 5 && ne11 <= 8 && ne01 >= 2048) ||
                            (ne11 == 4 && (ne01 >= 6144 || (ne01 >= 4096 && ne00 >= 8192))));
    const bool small_m_req = (!use_shflx && !has_gate && ne11 >= 1 && ne11 <= 4 && ne01 >= 1 && ne01 < min_m && (ne00 % 32) == 0);
    if (!use_shflx && !small_m_req && (ne11 < 1 || ne11 > 4 || ne01 < min_m || (ne00 % 32) != 0)) {
        return false;
    }
    if (has_gate) {
        if (gate->type != src0->type || !ggml_are_same_shape(gate, src0) || !ggml_are_same_stride(gate, src0)) {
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
    if (use_shflx && !x_padded && ne11 == 5) {
        return false;
    }
    const int M      = (int) ne01;
    const int N      = (int) ne11;
    const int K      = (int) ne00;
    const int n_b32  = K >> 5;
    const int nb11_f = (int) (nb11 / sizeof(float));
    const int ldc    = (int) (nb1  / sizeof(float));

    ggml_cuda_pool_alloc<half2>  yh_buf(ctx.pool());
    ggml_cuda_pool_alloc<float2> yds_buf(ctx.pool());
    const half2  * yh_ptr  = nullptr;
    const float2 * yds_ptr = nullptr;
    const void * cached_yh = nullptr;
    if (ctx.y_pack_cache_find(src1->data, ggml_backend_cuda_context::Y_PACK_FMT_Q8_0_H2,
            K, N, N, nb11, 0, cached_yh, yds_ptr)) {
        yh_ptr = reinterpret_cast<const half2 *>(cached_yh);
    } else {
        if (small_m_req) {
            return false;
        }
        const size_t yh_sz  = (size_t) N * (K >> 1) * sizeof(half2);
        const size_t yds_sz = (size_t) N * (K >> 4) * sizeof(float2);
        int slot_idx = -1;
        void * dst_yh = nullptr;
        float2 * dst_yds = nullptr;
        if (ctx.y_pack_cache_reserve(src1, src1->data, ggml_backend_cuda_context::Y_PACK_FMT_Q8_0_H2,
                K, N, N, nb11, 0, yh_sz, yds_sz, slot_idx, dst_yh, dst_yds)) {
            yh_ptr  = reinterpret_cast<const half2 *>(dst_yh);
            yds_ptr = dst_yds;
        } else {
            yh_buf.alloc((size_t) N * (K >> 1));
            yds_buf.alloc((size_t) N * (K >> 4));
            dst_yh  = yh_buf.get();
            dst_yds = yds_buf.get();
            yh_ptr  = yh_buf.get();
            yds_ptr = yds_buf.get();
        }
        const int pack_blocks = (N * n_b32 + 3) / 4;
        q8_0_pack_y_h2_sm60<<<pack_blocks, 128, 0, stream>>>(
            (const float *) src1->data, reinterpret_cast<half2 *>(dst_yh), dst_yds, N, n_b32, nb11_f);
    }

    if (use_shflx) {
        auto launch_sx = [&](auto bn_tag, auto pad_tag) {
            constexpr int  BN  = decltype(bn_tag)::value;
            constexpr bool PAD = decltype(pad_tag)::value;
            constexpr int  RPW = PAD ? 2 : 1;
            const int rows_per_cta = 4 * 4 * RPW;
            const int gx = (M + rows_per_cta - 1) / rows_per_cta;
            q8_0_shflx_k8_sm60<BN, RPW, PAD><<<gx, 128, 0, stream>>>(
                PAD ? (const uint8_t *) w_ptr : (const uint8_t *) src0->data,
                yh_ptr, yds_ptr, (float *) dst->data, M, K, (int) nb01, ldc);
        };
        auto disp_sx = [&](auto pad_tag) {
            if (N == 4) {
                const int rows_per_cta = 16;
                const int gx = (M + rows_per_cta - 1) / rows_per_cta;
                q8_0_shflx_k8_sm60<4, 1, decltype(pad_tag)::value><<<gx, 128, 0, stream>>>(
                    decltype(pad_tag)::value ? (const uint8_t *) w_ptr : (const uint8_t *) src0->data,
                    yh_ptr, yds_ptr, (float *) dst->data, M, K, (int) nb01, ldc);
            }
            else if (N == 5) launch_sx(std::integral_constant<int, 5>{}, pad_tag);
            else if (N == 6) launch_sx(std::integral_constant<int, 6>{}, pad_tag);
            else if (N == 7) launch_sx(std::integral_constant<int, 7>{}, pad_tag);
            else             launch_sx(std::integral_constant<int, 8>{}, pad_tag);
        };
        if (x_padded) disp_sx(std::true_type{});
        else          disp_sx(std::false_type{});
        return true;
    }

    if (small_m_req) {
        auto launch_sm = [&](auto bn_tag, auto pad_tag) {
            constexpr int  BN  = decltype(bn_tag)::value;
            constexpr bool PAD = decltype(pad_tag)::value;
            q8_0_gemm_hfma2_small_n_sm60<BN, PAD, false, 1, 1><<<M, 32, 0, stream>>>(
                PAD ? (const uint8_t *) w_ptr : (const uint8_t *) src0->data,
                nullptr, yh_ptr, yds_ptr, (float *) dst->data, M, K, (int) nb01, ldc, glu_op, glu_limit);
        };
        auto disp_sm = [&](auto pad_tag) {
            if      (N == 1) launch_sm(std::integral_constant<int, 1>{}, pad_tag);
            else if (N == 2) launch_sm(std::integral_constant<int, 2>{}, pad_tag);
            else if (N == 3) launch_sm(std::integral_constant<int, 3>{}, pad_tag);
            else             launch_sm(std::integral_constant<int, 4>{}, pad_tag);
        };
        if (x_padded) disp_sm(std::true_type{});
        else          disp_sm(std::false_type{});
        return true;
    }

    // Large-M padded Q8_0 (!HAS_GATE): amortize Yh/Yds loads over 4 rows/warp (M>=2048).
    if (x_padded && !has_gate) {
        half * ar_peer = nullptr;
        const int ar_align = (N == 1 && M >= 6144) ? 16 : 8;
        if (N >= 1 && N <= 3 && M >= 2048 && ldc == M && (M % ar_align) == 0 &&
                ctx.ar_push.peer != nullptr && !ctx.ar_push.pushed &&
                ctx.ar_push.node == dst && ctx.ar_push.ne == int64_t(M) * N &&
                (((uintptr_t) ctx.ar_push.peer) & 7) == 0) {
            ar_peer = ctx.ar_push.peer;
            ctx.ar_push.pushed = true;
        }
        if (N == 1 && M >= 6144) {
            const int gx = (M + 15) / 16;
            q8_0_gemm_hfma2_small_n_sm60<1, true, false, 4, 4><<<gx, 128, 0, stream>>>(
                (const uint8_t *) w_ptr, nullptr, yh_ptr, yds_ptr, (float *) dst->data, M, K, (int) nb01, ldc, glu_op, glu_limit, ar_peer);
            return true;
        }
        if (N == 1 && M >= 2048) {
            const int gx = (M + 7) / 8;
            q8_0_gemm_hfma2_small_n_sm60<1, true, false, 4, 2><<<gx, 64, 0, stream>>>(
                (const uint8_t *) w_ptr, nullptr, yh_ptr, yds_ptr, (float *) dst->data, M, K, (int) nb01, ldc, glu_op, glu_limit, ar_peer);
            return true;
        }
        if (N == 2 && M >= 2048) {
            const int gx = (M + 7) / 8;
            q8_0_gemm_hfma2_small_n_sm60<2, true, false, 4, 2><<<gx, 64, 0, stream>>>(
                (const uint8_t *) w_ptr, nullptr, yh_ptr, yds_ptr, (float *) dst->data, M, K, (int) nb01, ldc, glu_op, glu_limit, ar_peer);
            return true;
        }
        if (N == 3 && M >= 2048) {
            const int gx = (M + 7) / 8;
            q8_0_gemm_hfma2_small_n_sm60<3, true, false, 4, 2><<<gx, 64, 0, stream>>>(
                (const uint8_t *) w_ptr, nullptr, yh_ptr, yds_ptr, (float *) dst->data, M, K, (int) nb01, ldc, glu_op, glu_limit, ar_peer);
            return true;
        }
        if (N == 3 && M >= 128 && M < 1024) {
            q8_0_gemm_hfma2_small_n_sm60<3, true, false, 1, 1><<<M, 32, 0, stream>>>(
                (const uint8_t *) w_ptr, nullptr, yh_ptr, yds_ptr, (float *) dst->data, M, K, (int) nb01, ldc, glu_op, glu_limit);
            return true;
        }
    }

    half * ar_peer_gen = nullptr;
    if (!has_gate && ldc == M && (M & 7) == 0 &&
            ctx.ar_push.peer != nullptr && !ctx.ar_push.pushed &&
            ctx.ar_push.node == dst && ctx.ar_push.ne == int64_t(M) * N &&
            (((uintptr_t) ctx.ar_push.peer) & 7) == 0) {
        ar_peer_gen = ctx.ar_push.peer;
        ctx.ar_push.pushed = true;
    }

    const int rows_per_cta = has_gate ? 4 : 8;
    const int grid_x = (M + rows_per_cta - 1) / rows_per_cta;
    auto launch = [&](auto bn_tag, auto pad_tag, auto gate_tag) {
        constexpr int  BN  = decltype(bn_tag)::value;
        constexpr bool PAD = decltype(pad_tag)::value;
        constexpr bool GT  = decltype(gate_tag)::value;
        if constexpr (GT) {
            if (glu_op == GGML_GLU_OP_SWIGLU) {
                q8_0_gemm_hfma2_small_n_sm60<BN, PAD, true, 0, 4, true><<<grid_x, 128, 0, stream>>>(
                    PAD ? (const uint8_t *) w_ptr : (const uint8_t *) src0->data,
                    PAD ? (const uint8_t *) g_ptr : (const uint8_t *) gate->data,
                    yh_ptr, yds_ptr, (float *) dst->data, M, K, (int) nb01, ldc, glu_op, glu_limit);
                return;
            }
        }
        q8_0_gemm_hfma2_small_n_sm60<BN, PAD, GT, 0, 4, false><<<grid_x, 128, 0, stream>>>(
            PAD ? (const uint8_t *) w_ptr : (const uint8_t *) src0->data,
            GT ? (PAD ? (const uint8_t *) g_ptr : (const uint8_t *) gate->data) : nullptr,
            yh_ptr, yds_ptr, (float *) dst->data, M, K, (int) nb01, ldc, glu_op, glu_limit,
            GT ? nullptr : ar_peer_gen);
    };
    auto dispatch_bn = [&](auto pad_tag, auto gate_tag) {
        if      (N == 1) launch(std::integral_constant<int, 1>{}, pad_tag, gate_tag);
        else if (N == 2) launch(std::integral_constant<int, 2>{}, pad_tag, gate_tag);
        else if (N == 3) launch(std::integral_constant<int, 3>{}, pad_tag, gate_tag);
        else             launch(std::integral_constant<int, 4>{}, pad_tag, gate_tag);
    };
    if (x_padded) {
        if (has_gate) dispatch_bn(std::true_type{},  std::true_type{});
        else          dispatch_bn(std::true_type{},  std::false_type{});
    } else {
        if (has_gate) dispatch_bn(std::false_type{}, std::true_type{});
        else          dispatch_bn(std::false_type{}, std::false_type{});
    }
    return true;
}

template <int BN, int RPW, int WARPS, int NM>
__launch_bounds__(WARPS * 32, (WARPS == 2) ? ((BN <= 2) ? 12 : (BN == 3 ? 8 : 6)) : 6)
static __global__ void q8_0_gemm_multi_hfma2_sm60(
        const uint8_t * __restrict__ W0, float * __restrict__ D0, int M0, int nb01_0, int ldc0, int g0,
        const uint8_t * __restrict__ W1, float * __restrict__ D1, int M1, int nb01_1, int ldc1, int g1,
        const uint8_t * __restrict__ W2, float * __restrict__ D2, int M2, int nb01_2, int ldc2,
        const half2 * __restrict__ Yh_ptr, const float2 * __restrict__ Yds_ptr, int K) {
#if NV130
    const int bx = blockIdx.x;
    const uint8_t * W_cur = W0;
    float * D_cur = D0;
    int M_cur = M0, nb01_cur = nb01_0, ldc_cur = ldc0, local_bx = bx;
    if (bx >= g0) {
        if constexpr (NM == 3) {
            if (bx >= g1) {
                W_cur = W2; D_cur = D2; M_cur = M2; nb01_cur = nb01_2; ldc_cur = ldc2; local_bx = bx - g1;
            } else {
                W_cur = W1; D_cur = D1; M_cur = M1; nb01_cur = nb01_1; ldc_cur = ldc1; local_bx = bx - g0;
            }
        } else {
            W_cur = W1; D_cur = D1; M_cur = M1; nb01_cur = nb01_1; ldc_cur = ldc1; local_bx = bx - g0;
        }
    }

    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int row0    = (local_bx * WARPS + warp_id) * RPW;
    if (row0 >= M_cur) return;

    const int n_b32     = K >> 5;
    const int b_in_w    = lane_id >> 1;
    const int half16    = lane_id & 1;
    const int K2        = K >> 1;
    const int n_b16     = K >> 4;
    const int sub       = b_in_w & 3;
    const int sup_q_off = sub * 32 + half16 * 16;

    float acc[RPW][BN];
    #pragma unroll
    for (int r = 0; r < RPW; ++r) {
        #pragma unroll
        for (int j = 0; j < BN; ++j) acc[r][j] = 0.0f;
    }

    const super_q8_0_x4 * w_sup[RPW];
    #pragma unroll
    for (int r = 0; r < RPW; ++r) {
        const int rr = min(row0 + r, M_cur - 1);
        w_sup[r] = reinterpret_cast<const super_q8_0_x4 *>(W_cur + int64_t(rr) * nb01_cur) + (b_in_w >> 2);
    }

    const half2  * yh_p  = Yh_ptr  + (b_in_w << 4) + (half16 << 3);
    const float2 * yds_p = Yds_ptr + (b_in_w << 1) + half16;

    for (int b0 = 0; b0 < n_b32; b0 += 16) {
        if (b0 + b_in_w < n_b32) {
            half2 yh[BN][8];
            float2 yds[BN];
            #pragma unroll
            for (int j = 0; j < BN; ++j) {
                uint4 * dst_u = reinterpret_cast<uint4 *>(yh[j]);
                const uint4 * src_u = reinterpret_cast<const uint4 *>(yh_p + int64_t(j) * K2);
                dst_u[0] = __ldg(&src_u[0]);
                dst_u[1] = __ldg(&src_u[1]);
                yds[j] = __ldg(&yds_p[int64_t(j) * n_b16]);
            }
            #pragma unroll
            for (int r = 0; r < RPW; ++r) {
                const uint2 * qp2 = reinterpret_cast<const uint2 *>(w_sup[r]->qs + sup_q_off);
                const float dw = __half2float(__ldcs(&w_sup[r]->d[sub]));
                const uint2 a = __ldcs(&qp2[0]), b = __ldcs(&qp2[1]);
                half2 w[8];
                no_int8x4_to_half2x2_sub_raw(a.x, w[0], w[1]);
                no_int8x4_to_half2x2_sub_raw(a.y, w[2], w[3]);
                no_int8x4_to_half2x2_sub_raw(b.x, w[4], w[5]);
                no_int8x4_to_half2x2_sub_raw(b.y, w[6], w[7]);
                if constexpr (BN >= 3) {
                    #pragma unroll
                    for (int j = 0; j < BN; ++j) {
                        half2 ha = __hmul2(w[0], yh[j][0]);
                        ha = __hfma2(w[1], yh[j][1], ha);
                        ha = __hfma2(w[2], yh[j][2], ha);
                        ha = __hfma2(w[3], yh[j][3], ha);
                        ha = __hfma2(w[4], yh[j][4], ha);
                        ha = __hfma2(w[5], yh[j][5], ha);
                        ha = __hfma2(w[6], yh[j][6], ha);
                        ha = __hfma2(w[7], yh[j][7], ha);
                        const float dot = __half2float(__hadd(__low2half(ha), __high2half(ha)));
                        acc[r][j] = fmaf(fmaf(dot, yds[j].x, yds[j].y), dw, acc[r][j]);
                    }
                } else {
                    #pragma unroll
                    for (int j = 0; j < BN; ++j) {
                        half2 ha0 = __hmul2(w[0], yh[j][0]), ha1 = __hmul2(w[1], yh[j][1]);
                        ha0 = __hfma2(w[2], yh[j][2], ha0);
                        ha1 = __hfma2(w[3], yh[j][3], ha1);
                        ha0 = __hfma2(w[4], yh[j][4], ha0);
                        ha1 = __hfma2(w[5], yh[j][5], ha1);
                        ha0 = __hfma2(w[6], yh[j][6], ha0);
                        ha1 = __hfma2(w[7], yh[j][7], ha1);
                        const half2 hs = __hadd2(ha0, ha1);
                        const float dot = __half2float(__hadd(__low2half(hs), __high2half(hs)));
                        acc[r][j] = fmaf(fmaf(dot, yds[j].x, yds[j].y), dw, acc[r][j]);
                    }
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < RPW; ++r) w_sup[r] += 4;
        yh_p  += 256;
        yds_p += 32;
    }

    #pragma unroll
    for (int r = 0; r < RPW; ++r) {
        #pragma unroll
        for (int j = 0; j < BN; ++j) acc[r][j] = warp_reduce_sum<32>(acc[r][j]);
        if (lane_id == 0 && row0 + r < M_cur) {
            float * p = D_cur + (row0 + r);
            #pragma unroll
            for (int j = 0; j < BN; ++j) {
                *p = acc[r][j];
                p += ldc_cur;
            }
        }
    }
#else
    GGML_UNUSED_VARS(W0, D0, M0, nb01_0, ldc0, g0, W1, D1, M1, nb01_1, ldc1, g1, W2, D2, M2, nb01_2, ldc2, Yh_ptr, Yds_ptr, K);
#endif
}

bool ggml_cuda_mul_mat_q8_multi(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * mm0, const ggml_tensor * mm1, const ggml_tensor * mm2) {
    if (!nv_opt_q() || !nv_is_130(ggml_cuda_info().devices[ctx.device].cc) ||
            mm0 == nullptr || mm1 == nullptr) {
        return false;
    }
    const ggml_tensor * mms[3] = { mm0, mm1, mm2 };
    const int nm = (mm2 != nullptr) ? 3 : 2;
    const ggml_tensor * src1 = mm0->src[1];
    if (src1 == nullptr || src1->type != GGML_TYPE_F32 ||
            src1->ne[2] != 1 || src1->ne[3] != 1 || !ggml_is_contiguous(src1)) {
        return false;
    }
    const int64_t K = src1->ne[0];
    const int64_t N = src1->ne[1];
    if (N < 1 || N > 4 || (K % 128) != 0 || mm0->src[0]->ne[1] < 1024) {
        return false;
    }

    auto tensors_overlap = [](const ggml_tensor * a, const ggml_tensor * b) {
        const uintptr_t a0 = (uintptr_t) a->data;
        const uintptr_t b0 = (uintptr_t) b->data;
        const uintptr_t a1 = a0 + ggml_nbytes(a);
        const uintptr_t b1 = b0 + ggml_nbytes(b);
        return a0 < b1 && b0 < a1;
    };
    cudaStream_t stream = ctx.stream();
    const void * w_ptrs[3] = { nullptr, nullptr, nullptr };
    for (int m = 0; m < nm; ++m) {
        const ggml_tensor * mm = mms[m];
        if (mm->op != GGML_OP_MUL_MAT || mm->type != GGML_TYPE_F32 || mm->src[1] != src1) {
            return false;
        }
        const ggml_tensor * w = mm->src[0];
        if (w == nullptr || w->type != GGML_TYPE_Q8_0 || w->ne[0] != K || w->ne[1] <= 0 ||
                w->ne[2] != 1 || w->ne[3] != 1 || mm->ne[2] != 1 || mm->ne[3] != 1 ||
                !ggml_is_contiguous(w) || !ggml_is_contiguous(mm) || ggml_get_src_scale(mm, 0) != nullptr) {
            return false;
        }
        if (tensors_overlap(mm, src1)) {
            return false;
        }
        for (int p = 0; p < m; ++p) {
            if (tensors_overlap(mm, mms[p])) {
                return false;
            }
        }
        bool x_padded = false;
        w_ptrs[m] = ggml_cuda_get_padded_weight(w, stream, &x_padded);
        if (!x_padded) {
            return false;
        }
    }

    const int n_b32  = (int) (K >> 5);
    const int nb11_f = (int) (src1->nb[1] / sizeof(float));
    ggml_cuda_pool_alloc<half2>  yh_buf(ctx.pool());
    ggml_cuda_pool_alloc<float2> yds_buf(ctx.pool());
    const half2  * yh_ptr  = nullptr;
    const float2 * yds_ptr = nullptr;
    const void   * cached_yh = nullptr;
    if (ctx.y_pack_cache_find(src1->data, ggml_backend_cuda_context::Y_PACK_FMT_Q8_0_H2,
            K, N, N, src1->nb[1], 0, cached_yh, yds_ptr)) {
        yh_ptr = reinterpret_cast<const half2 *>(cached_yh);
    } else {
        const size_t yh_sz  = (size_t) N * (size_t) (K >> 1) * sizeof(half2);
        const size_t yds_sz = (size_t) N * (size_t) (K >> 4) * sizeof(float2);
        int slot_idx = -1;
        void * dst_yh = nullptr;
        float2 * dst_yds = nullptr;
        if (ctx.y_pack_cache_reserve(src1, src1->data, ggml_backend_cuda_context::Y_PACK_FMT_Q8_0_H2,
                K, N, N, src1->nb[1], 0, yh_sz, yds_sz, slot_idx, dst_yh, dst_yds)) {
            yh_ptr  = reinterpret_cast<const half2 *>(dst_yh);
            yds_ptr = dst_yds;
        } else {
            yh_buf.alloc((size_t) N * (size_t) (K >> 1));
            yds_buf.alloc((size_t) N * (size_t) (K >> 4));
            dst_yh  = yh_buf.get();
            dst_yds = yds_buf.get();
            yh_ptr  = yh_buf.get();
            yds_ptr = yds_buf.get();
        }
        const int pack_blocks = ((int) N * n_b32 + 3) / 4;
        q8_0_pack_y_h2_sm60<<<pack_blocks, 128, 0, stream>>>(
            (const float *) src1->data, reinterpret_cast<half2 *>(dst_yh), dst_yds, (int) N, n_b32, nb11_f);
    }

    const int M0     = (int) mm0->src[0]->ne[1];
    const int nb01_0 = (int) mm0->src[0]->nb[1];
    const int ldc0   = (int) (mm0->nb[1] / sizeof(float));
    const int M1     = (int) mm1->src[0]->ne[1];
    const int nb01_1 = (int) mm1->src[0]->nb[1];
    const int ldc1   = (int) (mm1->nb[1] / sizeof(float));
    const int M2     = mm2 ? (int) mm2->src[0]->ne[1] : 0;
    const int nb01_2 = mm2 ? (int) mm2->src[0]->nb[1] : 0;
    const int ldc2   = mm2 ? (int) (mm2->nb[1] / sizeof(float)) : 0;

    auto launch_cfg = [&](auto bn_tag, auto rpw_tag, auto warps_tag, auto nm_tag) {
        constexpr int BN    = decltype(bn_tag)::value;
        constexpr int RPW   = decltype(rpw_tag)::value;
        constexpr int WARPS = decltype(warps_tag)::value;
        constexpr int NM    = decltype(nm_tag)::value;
        constexpr int RPC   = RPW * WARPS;
        const int c0 = (M0 + RPC - 1) / RPC;
        const int c1 = (M1 + RPC - 1) / RPC;
        const int c2 = (NM == 3) ? ((M2 + RPC - 1) / RPC) : 0;
        const int g0 = c0;
        const int g1 = c0 + c1;
        const int gx = c0 + c1 + c2;
        q8_0_gemm_multi_hfma2_sm60<BN, RPW, WARPS, NM><<<gx, WARPS * 32, 0, stream>>>(
            (const uint8_t *) w_ptrs[0], (float *) mm0->data, M0, nb01_0, ldc0, g0,
            (const uint8_t *) w_ptrs[1], (float *) mm1->data, M1, nb01_1, ldc1, g1,
            (const uint8_t *) w_ptrs[2], mm2 ? (float *) mm2->data : nullptr, M2, nb01_2, ldc2,
            yh_ptr, yds_ptr, (int) K);
    };
    auto disp_nm = [&](auto bn_tag, auto rpw_tag, auto warps_tag) {
        if (nm == 3) launch_cfg(bn_tag, rpw_tag, warps_tag, std::integral_constant<int, 3>{});
        else         launch_cfg(bn_tag, rpw_tag, warps_tag, std::integral_constant<int, 2>{});
    };

    if (N == 1) {
        if (M0 >= 6144) disp_nm(std::integral_constant<int, 1>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{});
        else            disp_nm(std::integral_constant<int, 1>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{});
    } else if (N == 2) {
        disp_nm(std::integral_constant<int, 2>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{});
    } else if (N == 3) {
        disp_nm(std::integral_constant<int, 3>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{});
    } else {
        disp_nm(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{});
    }
    return true;
}

// Fused sibling small-M F16/BF16 GEMV pair (e.g. GDN ssm_alpha + ssm_beta) on NV130:
// halves launches and doubles CTA wave fill on 56 SMs with 128-bit vectorized loads.
template <int BN, bool IS_BF16>
__launch_bounds__(256, 4)
static __global__ void f16_gemv_pair_sm60(
        const uint4 * __restrict__ W_a,
        const uint4 * __restrict__ W_b,
        const float4 * __restrict__ Y,
        float * __restrict__ D_a,
        float * __restrict__ D_b,
        int M_a, int M_b, int K8, int stride_wa8, int stride_wb8, int stride_y4, int ldc_a, int ldc_b) {
#if NV130
    const int gid   = blockIdx.x;
    const bool is_b = (gid >= M_a);
    const int row   = is_b ? (gid - M_a) : gid;
    if (is_b && row >= M_b) return;

    const uint4 * w_row = is_b ? (W_b + int64_t(row) * stride_wb8) : (W_a + int64_t(row) * stride_wa8);
    float acc[BN];
    #pragma unroll
    for (int j = 0; j < BN; ++j) acc[j] = 0.0f;

    auto decode2 = [](uint32_t u) -> float2 {
        if constexpr (IS_BF16) {
            return make_float2(__uint_as_float(u << 16), __uint_as_float(u & 0xFFFF0000u));
        } else {
            return __half22float2(*reinterpret_cast<const half2 *>(&u));
        }
    };

    for (int k8 = threadIdx.x; k8 < K8; k8 += 256) {
        const uint4 w4 = __ldg(&w_row[k8]);
        const float2 wf0 = decode2(w4.x);
        const float2 wf1 = decode2(w4.y);
        const float2 wf2 = decode2(w4.z);
        const float2 wf3 = decode2(w4.w);

        #pragma unroll
        for (int j = 0; j < BN; ++j) {
            const float4 y0 = __ldg(&Y[int64_t(j) * stride_y4 + k8 * 2 + 0]);
            const float4 y1 = __ldg(&Y[int64_t(j) * stride_y4 + k8 * 2 + 1]);
            acc[j] = fmaf(wf0.x, y0.x, acc[j]);
            acc[j] = fmaf(wf0.y, y0.y, acc[j]);
            acc[j] = fmaf(wf1.x, y0.z, acc[j]);
            acc[j] = fmaf(wf1.y, y0.w, acc[j]);
            acc[j] = fmaf(wf2.x, y1.x, acc[j]);
            acc[j] = fmaf(wf2.y, y1.y, acc[j]);
            acc[j] = fmaf(wf3.x, y1.z, acc[j]);
            acc[j] = fmaf(wf3.y, y1.w, acc[j]);
        }
    }

    __shared__ float smem[8][BN];
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    #pragma unroll
    for (int j = 0; j < BN; ++j) {
        acc[j] = warp_reduce_sum<32>(acc[j]);
        if (lane_id == 0) smem[warp_id][j] = acc[j];
    }
    __syncthreads();

    if (warp_id == 0 && lane_id < 8) {
        #pragma unroll
        for (int j = 0; j < BN; ++j) {
            float v = smem[lane_id][j];
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (lane_id == 0) {
                if (is_b) D_b[int64_t(j) * ldc_b + row] = v;
                else      D_a[int64_t(j) * ldc_a + row] = v;
            }
        }
    }
#else
    GGML_UNUSED_VARS(W_a, W_b, Y, D_a, D_b, M_a, M_b, K8, stride_wa8, stride_wb8, stride_y4, ldc_a, ldc_b);
#endif
}

bool ggml_cuda_mul_mat_f16_pair(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w_a, const ggml_tensor * w_b, const ggml_tensor * src1,
        ggml_tensor * dst_a, ggml_tensor * dst_b) {
    if (!nv_opt_q() || !nv_is_130(ggml_cuda_info().devices[ctx.device].cc)) {
        return false;
    }
    const bool is_bf16 = (w_a->type == GGML_TYPE_BF16);
    if ((w_a->type != GGML_TYPE_F16 && !is_bf16) || w_b->type != w_a->type ||
            src1->type != GGML_TYPE_F32 || dst_a->type != GGML_TYPE_F32 || dst_b->type != GGML_TYPE_F32) {
        return false;
    }
    if (w_a->ne[0] != w_b->ne[0] || w_a->ne[0] != src1->ne[0] ||
            w_a->ne[2] != 1 || w_a->ne[3] != 1 || w_b->ne[2] != 1 || w_b->ne[3] != 1 ||
            src1->ne[2] != 1 || src1->ne[3] != 1) {
        return false;
    }
    const int K   = (int) w_a->ne[0];
    const int M_a = (int) w_a->ne[1];
    const int M_b = (int) w_b->ne[1];
    const int N   = (int) src1->ne[1];
    if (N < 1 || N > 4 || M_a > 128 || M_b > 128 || (K % 8) != 0) {
        return false;
    }
    if (!ggml_is_contiguous(w_a) || !ggml_is_contiguous(w_b) || !ggml_is_contiguous(src1) ||
            !ggml_is_contiguous(dst_a) || !ggml_is_contiguous(dst_b) ||
            !ggml_cuda_is_aligned(w_a, 16) || !ggml_cuda_is_aligned(w_b, 16) || !ggml_cuda_is_aligned(src1, 16) ||
            (w_a->nb[1] % 16) != 0 || (w_b->nb[1] % 16) != 0 || (src1->nb[1] % 16) != 0) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    const int K8         = K >> 3;
    const int stride_wa8 = (int) (w_a->nb[1] / 16);
    const int stride_wb8 = (int) (w_b->nb[1] / 16);
    const int stride_y4  = (int) (src1->nb[1] / 16);
    const int ldc_a      = (int) (dst_a->nb[1] / sizeof(float));
    const int ldc_b      = (int) (dst_b->nb[1] / sizeof(float));
    const int grid_x     = M_a + M_b;

    auto launch = [&](auto bn_tag) {
        constexpr int BN = decltype(bn_tag)::value;
        if (is_bf16) {
            f16_gemv_pair_sm60<BN, true><<<grid_x, 256, 0, stream>>>(
                (const uint4 *) w_a->data, (const uint4 *) w_b->data, (const float4 *) src1->data,
                (float *) dst_a->data, (float *) dst_b->data,
                M_a, M_b, K8, stride_wa8, stride_wb8, stride_y4, ldc_a, ldc_b);
        } else {
            f16_gemv_pair_sm60<BN, false><<<grid_x, 256, 0, stream>>>(
                (const uint4 *) w_a->data, (const uint4 *) w_b->data, (const float4 *) src1->data,
                (float *) dst_a->data, (float *) dst_b->data,
                M_a, M_b, K8, stride_wa8, stride_wb8, stride_y4, ldc_a, ldc_b);
        }
    };
    if      (N == 1) launch(std::integral_constant<int, 1>{});
    else if (N == 2) launch(std::integral_constant<int, 2>{});
    else if (N == 3) launch(std::integral_constant<int, 3>{});
    else             launch(std::integral_constant<int, 4>{});
    return true;
}

// ---------------------------------------------------------------------------
// Exp/16-17 sm_60 Q4_K Reg-Y + .H0_H0/.H1_H1 (0 PRMT) + Stream-K (Dense & MoE)
// ---------------------------------------------------------------------------
#if NV130
static __device__ __forceinline__ void q4k_hfma2_h0h1(uint32_t &c0, uint32_t &c1, uint32_t w_m2, uint32_t y_n2) {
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

static __device__ __forceinline__ void q4k_get_sc_m(int j, const uint8_t * sc, uint8_t & d, uint8_t & m) {
    if (j < 4) {
        d = __ldg(&sc[j]) & 63;
        m = __ldg(&sc[j + 4]) & 63;
    } else {
        d = (__ldg(&sc[j + 4]) & 0x0F) | ((__ldg(&sc[j - 4]) >> 6) << 4);
        m = (__ldg(&sc[j + 4]) >> 4)   | ((__ldg(&sc[j])     >> 6) << 4);
    }
}
#endif

template <int K_CHUNK>
static __global__ void q4k_pack_y_regy_sm60(
        const float * __restrict__ Y, half * __restrict__ Yh, float * __restrict__ Yd,
        int ne11, int ne12, int K, int s11, int s12) {
#if NV130
    const int n_chunks = (K + K_CHUNK - 1) / K_CHUNK;
    const int cid = blockIdx.x;
    const int vec = cid / n_chunks;
    const int kc  = cid - vec * n_chunks;
    if (vec >= ne11 * ne12) return;
    const int i12 = vec / ne11;
    const int i11 = vec - i12 * ne11;
    const int tid = threadIdx.x;
    const int kc_len = min(K_CHUNK, K - kc * K_CHUNK);
    const float * src = Y + int64_t(i12) * s12 + int64_t(i11) * s11 + kc * K_CHUNK;
    half * dst = Yh + int64_t(vec) * K + kc * K_CHUNK;

    const bool vec4_ok = (K_CHUNK == 512) && (kc_len == 512) && ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) && ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u);
    float4 v4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float amax = 0.0f;
    if (vec4_ok) {
        v4 = reinterpret_cast<const float4 *>(src)[tid];
        amax = fmaxf(fmaxf(fabsf(v4.x), fabsf(v4.y)), fmaxf(fabsf(v4.z), fabsf(v4.w)));
    } else {
        for (int i = tid; i < kc_len; i += 128) amax = fmaxf(amax, fabsf(src[i]));
    }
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
    if (tid == 0) Yd[vec * n_chunks + kc] = sc;
    if (vec4_ok) {
        half2 h[2] = { __float22half2_rn(make_float2(v4.x * inv, v4.y * inv)),
                       __float22half2_rn(make_float2(v4.z * inv, v4.w * inv)) };
        reinterpret_cast<uint2 *>(dst)[tid] = *reinterpret_cast<const uint2 *>(h);
    } else {
        for (int i = tid; i < kc_len; i += 128) dst[i] = __float2half(src[i] * inv);
    }
#else
    GGML_UNUSED_VARS(Y, Yh, Yd, ne11, ne12, K, s11, s12);
#endif
}

static __global__ void q4k_f32_glu_inplace_sm60(
        const float * __restrict__ gate, float * __restrict__ dst,
        int M, int N, int ldc, ggml_glu_op glu_op, float glu_limit) {
#if NV130
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = M * N;
    if (idx >= total) return;
    const int col = idx / M;
    const int row = idx - col * M;
    dst[int64_t(col) * ldc + row] = q_hfma2_apply_glu(dst[int64_t(col) * ldc + row], gate[int64_t(col) * M + row], glu_op, glu_limit);
#else
    GGML_UNUSED_VARS(gate, dst, M, N, ldc, glu_op, glu_limit);
#endif
}

template <bool FUSE_GATE, int BM, int BN, int THR, int BK, int DB, int K_CHUNK, bool STREAM_K, int MIN_CTAS>
__launch_bounds__(THR, MIN_CTAS)
static __global__ void q4k_gemm_regy_sm60(
        const uint8_t * __restrict__ W,
        const half    * __restrict__ Yh,
        const float   * __restrict__ Yd,
        float         * __restrict__ D,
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

    const int tiles_m = (M + BM - 1) / BM, tiles_n = (N + BN - 1) / BN;
    const int n_chunks = K / K_CHUNK;
    const int n_kt = K / BK;
    const int total_work = STREAM_K ? (tiles_m * tiles_n * n_kt) : (tiles_m * tiles_n * n_chunks);

    int w_start, w_end;
    if constexpr (STREAM_K) {
        w_start = (int)(((int64_t)total_work * (int)blockIdx.x) / n_ctas);
        w_end   = (int)(((int64_t)total_work * ((int)blockIdx.x + 1)) / n_ctas);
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
        const int work_per_tile = STREAM_K ? n_kt : n_chunks;
        const int tile_id = cur_w / work_per_tile;
        const int kc_start = cur_w - tile_id * work_per_tile;
        const int kc_end = min(w_end, (tile_id + 1) * work_per_tile) - tile_id * work_per_tile;
        const bool is_full = (!STREAM_K) || (kc_start == 0 && kc_end == n_kt);
        const int blk_m = (tile_id % tiles_m) * BM, blk_n = (tile_id / tiles_m) * BN;

        const uint8_t * W_ptr = (blk_m + w_r < M) ? (W + int64_t(blk_m + w_r) * nb01) : nullptr;
        const half * Yp0 = (blk_n + y_col0 + 0 < N) ? (Yh + int64_t(blk_n + y_col0 + 0) * K + y_k0) : nullptr;
        const half * Yp1 = (blk_n + y_col0 + 1 < N) ? (Yh + int64_t(blk_n + y_col0 + 1) * K + y_k0) : nullptr;

        uint32_t h_acc[4][TN]; float f_acc[8][TN];
        #pragma unroll
        for (int i = 0; i < 4; ++i) for (int j = 0; j < TN; ++j) h_acc[i][j] = 0u;
        #pragma unroll
        for (int i = 0; i < 8; ++i) for (int j = 0; j < TN; ++j) f_acc[i][j] = 0.0f;

        uint2 w_q[W_ITERS]; float w_d[W_ITERS], w_m[W_ITERS]; int w_k[W_ITERS];
        uint32_t y_reg[K_PER_LANE];

        auto load_w = [&](int kt) {
            #pragma unroll
            for (int w = 0; w < W_ITERS; ++w) {
                const int k0 = kt * BK + ((THR == 128) ? (w_h * 8) : (w * 8));
                w_k[w] = k0;
                if (!W_ptr) { w_q[w] = make_uint2(0, 0); w_d[w] = 0.0f; w_m[w] = 0.0f; continue; }
                const block_q4_K * bp = reinterpret_cast<const block_q4_K *>(W_ptr) + (k0 >> 8);
                const int in_s = k0 & 255, chunk = in_s >> 6, is_hi = (in_s >> 5) & 1, l0 = in_s & 31;
                w_q[w] = __ldg(reinterpret_cast<const uint2 *>(&bp->qs[chunk * 32 + l0]));
                const half2 dm = __ldg(&bp->dm);
                uint8_t sc, mv; q4k_get_sc_m(chunk * 2 + is_hi, bp->scales, sc, mv);
                w_d[w] = __low2float(dm) * float(sc);
                w_m[w] = -__high2float(dm) * float(mv);
            }
        };
        auto store_w = [&](int st) {
            const uint32_t k32768 = 0x78007800u;
            #pragma unroll
            for (int w = 0; w < W_ITERS; ++w) {
                const int k_off = (THR == 128) ? (w_h * 8) : (w * 8);
                const bool is_hi = (w_k[w] & 32) != 0;
                const uint32_t q[2] = {w_q[w].x, w_q[w].y};
                const half2 sc_a = __float2half2_rn(8.0f * w_d[w]), sc_b = __float2half2_rn(w_m[w]);
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    half2 h0, h1;
                    if (!is_hi) no_int4x4_lo_to_half2x2_sub_raw(q[i], h0, h1);
                    else        no_int4x4_hi_to_half2x2_sub_raw(q[i], h0, h1);
                    h0 = __hfma2(__hmul2(h0, *reinterpret_cast<const half2 *>(&k32768)), sc_a, sc_b);
                    h1 = __hfma2(__hmul2(h1, *reinterpret_cast<const half2 *>(&k32768)), sc_a, sc_b);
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
                    for (int i = 0; i < 4; ++i) q4k_hfma2_h0h1(h_acc[i][p*2+0], h_acc[i][p*2+1], wv[i], yp);
                }
            }
        };

        if constexpr (STREAM_K) {
            const int kt_start = kc_start, kt_end = kc_end;
            load_w(kt_start); store_w(0); load_y(kt_start); __syncthreads();
            for (int kt = kt_start; kt < kt_end; ++kt) {
                const int st = (DB == 1) ? ((kt - kt_start) & 1) : 0;
                const int nst = (DB == 1) ? (st ^ 1) : 0;
                if (kt + 1 < kt_end) load_w(kt + 1);
                comp(st);
                if ((kt & (TPC - 1)) == (TPC - 1) || kt + 1 == kt_end) {
                    const int kc = kt / TPC;
                    #pragma unroll
                    for (int j = 0; j < TN; ++j) {
                        const int col = blk_n + tn_base + j;
                        const float sc = (col < N) ? __ldg(&Yd[col * n_chunks + kc]) : 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float2 f2 = __half22float2(*reinterpret_cast<const half2 *>(&h_acc[i][j]));
                            f_acc[i*2+0][j] += f2.x * sc; f_acc[i*2+1][j] += f2.y * sc; h_acc[i][j] = 0u;
                        }
                    }
                }
                if (kt + 1 < kt_end) {
                    if constexpr (DB == 0) __syncthreads();
                    store_w(nst); load_y(kt + 1); __syncthreads();
                }
            }
        } else {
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
                    const float sc = (col < N) ? __ldg(&Yd[col * n_chunks + kc]) : 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float2 f2 = __half22float2(*reinterpret_cast<const half2 *>(&h_acc[i][j]));
                        f_acc[i*2+0][j] += f2.x * sc; f_acc[i*2+1][j] += f2.y * sc; h_acc[i][j] = 0u;
                    }
                }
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
                            val = q_hfma2_apply_glu(val, gate_tmp[int64_t(col) * M + row], glu_op, glu_limit);
                        }
                        if (is_full) D[int64_t(col) * ldc + row] = val;
                        else atomicAdd(&D[int64_t(col) * ldc + row], val);
                    }
                }
            }
        }
        cur_w = (tile_id + 1) * work_per_tile;
        if (cur_w < w_end) __syncthreads();
    }
#else
    GGML_UNUSED_VARS(W, Yh, Yd, D, gate_tmp, M, N, K, nb01, ldc, n_ctas, glu_op, glu_limit);
#endif
}

static inline int nv_opt_regy_max_n() {
    static const int v = []() {
        const char * e = getenv("NV_OPT_REGY_MAX_N");
        return (e && e[0]) ? std::max<int>(0, atoi(e)) : 256;
    }();
    return v;
}
static inline int nv_opt_regy_min_n() {
    static const int v = []() {
        const char * e = getenv("NV_OPT_REGY_MIN_N");
        return (e && e[0]) ? std::max<int>(1, atoi(e)) : 16;
    }();
    return v;
}
static inline int nv_opt_regy_force_ch() {
    static const int v = []() {
        const char * e = getenv("NV_OPT_REGY_FORCE_CH");
        return (e && e[0]) ? atoi(e) : -1;
    }();
    return v;
}
static inline int nv_opt_regy_sk_min_tiles() {
    static const int v = []() {
        const char * e = getenv("NV_OPT_REGY_SK_MIN_TILES");
        return (e && e[0]) ? std::max<int>(0, atoi(e)) : 224;
    }();
    return v;
}
static inline bool nv_opt_regy_ypackc() {
    static const bool v = nv_env_enabled("NV_OPT_YPACKC") && nv_env_enabled("NV_OPT_REGY_YPACKC");
    return v;
}

static inline void q_regy_get_or_pack_y(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src1, int N, int K, int lds, bool kc512,
        cudaStream_t stream,
        ggml_cuda_pool_alloc<half>  & yh_buf,
        ggml_cuda_pool_alloc<float> & yd_buf,
        const half  * & yh_ptr,
        const float * & yd_ptr) {
    const int n_chunks = kc512 ? ((K + 511) / 512) : ((K + 255) / 256);
    const ggml_backend_cuda_context::y_pack_fmt yp_fmt = kc512
        ? ggml_backend_cuda_context::Y_PACK_FMT_REGY_KC512
        : ggml_backend_cuda_context::Y_PACK_FMT_REGY_KC256;
    const size_t yh_bytes = (size_t) N * K * sizeof(half);
    const size_t yd_bytes = (size_t) N * n_chunks * sizeof(float);
    yh_ptr = nullptr;
    yd_ptr = nullptr;
    bool need_pack = true;
    if (nv_opt_regy_ypackc()) {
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
    if (kc512) q4k_pack_y_regy_sm60<512><<<(unsigned int)(N * n_chunks), 128, 0, stream>>>((const float *)src1->data, p_yh, p_yd, N, 1, K, lds, 0);
    else       q4k_pack_y_regy_sm60<256><<<(unsigned int)(N * n_chunks), 128, 0, stream>>>((const float *)src1->data, p_yh, p_yd, N, 1, K, lds, 0);
}

static bool q4k_try_dense_regy_sm60(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const ggml_tensor * gate, ggml_glu_op glu_op, float glu_limit,
        const void * w_ptr, const void * g_ptr) {
    const int M = (int) src0->ne[1], N = (int) src1->ne[1], K = (int) src0->ne[0];
    const int min_regy_n = (nv_opt_regy_force_ch() == 0) ? 16 : (nv130_autotune::enabled() ? nv_opt_regy_min_n() : std::max<int>(65, nv_opt_regy_min_n()));
    if (N < min_regy_n || N > nv_opt_regy_max_n() || (K % 256) != 0) return false;
    cudaStream_t stream = ctx.stream();
    const int lds = (int) (src1->nb[1] / sizeof(float));
    const int ldc = (int) (dst->nb[1] / sizeof(float));
    const bool kc512 = (K % 512 == 0);
    const int tiles_64x128 = ((M + 63) / 64) * ((N + 127) / 128);
    const bool use_sk_128  = (N <= 256) || (tiles_64x128 < nv_opt_regy_sk_min_tiles());

    ggml_cuda_pool_alloc<half>  yh_buf(ctx.pool());
    ggml_cuda_pool_alloc<float> yd_buf(ctx.pool());
    const half  * yh_ptr = nullptr;
    const float * yd_ptr = nullptr;
    q_regy_get_or_pack_y(ctx, src1, N, K, lds, kc512, stream, yh_buf, yd_buf, yh_ptr, yd_ptr);

    auto launch_one = [&](const void * wp, float * dp, int out_ldc, const float * gtmp, bool fuse_g) {
        auto run_k = [&](auto kc_tag) {
            constexpr int KC = decltype(kc_tag)::value;
            if (N <= 16) {
                dim3 g((unsigned int)((M + 63) / 64), 1);
                if (fuse_g) q4k_gemm_regy_sm60<true,  64, 16, 64, 16, 1, KC, false, 6><<<g, 64, 0, stream>>>((const uint8_t *)wp, yh_ptr, yd_ptr, dp, gtmp, M, N, K, (int)src0->nb[1], out_ldc, 336, glu_op, glu_limit);
                else        q4k_gemm_regy_sm60<false, 64, 16, 64, 16, 1, KC, false, 6><<<g, 64, 0, stream>>>((const uint8_t *)wp, yh_ptr, yd_ptr, dp, nullptr, M, N, K, (int)src0->nb[1], out_ldc, 336, glu_op, glu_limit);
            } else if (N <= 32) {
                dim3 g((unsigned int)((M + 63) / 64), 1);
                if (fuse_g) q4k_gemm_regy_sm60<true,  64, 32, 64, 16, 1, KC, false, 6><<<g, 64, 0, stream>>>((const uint8_t *)wp, yh_ptr, yd_ptr, dp, gtmp, M, N, K, (int)src0->nb[1], out_ldc, 336, glu_op, glu_limit);
                else        q4k_gemm_regy_sm60<false, 64, 32, 64, 16, 1, KC, false, 6><<<g, 64, 0, stream>>>((const uint8_t *)wp, yh_ptr, yd_ptr, dp, nullptr, M, N, K, (int)src0->nb[1], out_ldc, 336, glu_op, glu_limit);
            } else if (N <= 64) {
                dim3 g((unsigned int)((M + 63) / 64), 1);
                if (fuse_g) q4k_gemm_regy_sm60<true,  64, 64, 64, 16, 1, KC, false, 6><<<g, 64, 0, stream>>>((const uint8_t *)wp, yh_ptr, yd_ptr, dp, gtmp, M, N, K, (int)src0->nb[1], out_ldc, 336, glu_op, glu_limit);
                else        q4k_gemm_regy_sm60<false, 64, 64, 64, 16, 1, KC, false, 6><<<g, 64, 0, stream>>>((const uint8_t *)wp, yh_ptr, yd_ptr, dp, nullptr, M, N, K, (int)src0->nb[1], out_ldc, 336, glu_op, glu_limit);
            } else if (use_sk_128) {
                CUDA_CHECK(cudaMemsetAsync(dp, 0, (size_t)N * out_ldc * sizeof(float), stream));
                q4k_gemm_regy_sm60<false, 64, 128, 128, 16, 1, KC, true, 3><<<168, 128, 0, stream>>>((const uint8_t *)wp, yh_ptr, yd_ptr, dp, nullptr, M, N, K, (int)src0->nb[1], out_ldc, 168, glu_op, glu_limit);
            } else {
                dim3 g((unsigned int)((M + 63) / 64), (unsigned int)((N + 127) / 128));
                if (fuse_g) q4k_gemm_regy_sm60<true,  64, 128, 128, 16, 1, KC, false, 3><<<g, 128, 0, stream>>>((const uint8_t *)wp, yh_ptr, yd_ptr, dp, gtmp, M, N, K, (int)src0->nb[1], out_ldc, 168, glu_op, glu_limit);
                else        q4k_gemm_regy_sm60<false, 64, 128, 128, 16, 1, KC, false, 3><<<g, 128, 0, stream>>>((const uint8_t *)wp, yh_ptr, yd_ptr, dp, nullptr, M, N, K, (int)src0->nb[1], out_ldc, 168, glu_op, glu_limit);
            }
        };
        if (kc512) run_k(std::integral_constant<int, 512>{});
        else       run_k(std::integral_constant<int, 256>{});
    };

    if (gate != nullptr) {
        ggml_cuda_pool_alloc<float> gate_tmp(ctx.pool(), (size_t) M * N);
        launch_one(g_ptr, gate_tmp.ptr, M, nullptr, false);
        if (N <= 64 || !use_sk_128) {
            launch_one(w_ptr, (float *) dst->data, ldc, gate_tmp.ptr, true);
        } else {
            launch_one(w_ptr, (float *) dst->data, ldc, nullptr, false);
            q4k_f32_glu_inplace_sm60<<<(unsigned int)((M * N + 255) / 256), 256, 0, stream>>>(
                gate_tmp.ptr, (float *) dst->data, M, N, ldc, glu_op, glu_limit);
        }
    } else {
        launch_one(w_ptr, (float *) dst->data, ldc, nullptr, false);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// ---------------------------------------------------------------------------
// Exp/17 sm_60 Q8_0 Dense Reg-Y + .H0_H0/.H1_H1 (0 PRMT) + Stream-K (N=16..256)
// ---------------------------------------------------------------------------
template <bool X_PADDED, bool FUSE_GATE, int BM, int BN, int THR, int BK, int DB, int K_CHUNK, bool STREAM_K, int MIN_CTAS>
__launch_bounds__(THR, MIN_CTAS)
static __global__ void q8_0_gemm_regy_sm60(
        const uint8_t * __restrict__ W,
        const half    * __restrict__ Yh,
        const float   * __restrict__ Yd,
        float         * __restrict__ D,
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

    const int tiles_m = (M + BM - 1) / BM, tiles_n = (N + BN - 1) / BN;
    const int n_chunks = K / K_CHUNK;
    const int n_kt = K / BK;
    const int total_work = STREAM_K ? (tiles_m * tiles_n * n_kt) : (tiles_m * tiles_n * n_chunks);

    int w_start, w_end;
    if constexpr (STREAM_K) {
        w_start = (int)(((int64_t)total_work * (int)blockIdx.x) / n_ctas);
        w_end   = (int)(((int64_t)total_work * ((int)blockIdx.x + 1)) / n_ctas);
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
        const int work_per_tile = STREAM_K ? n_kt : n_chunks;
        const int tile_id = cur_w / work_per_tile;
        const int kc_start = cur_w - tile_id * work_per_tile;
        const int kc_end = min(w_end, (tile_id + 1) * work_per_tile) - tile_id * work_per_tile;
        const bool is_full = (!STREAM_K) || (kc_start == 0 && kc_end == n_kt);
        const int blk_m = (tile_id % tiles_m) * BM, blk_n = (tile_id / tiles_m) * BN;

        const uint8_t * W_ptr = (blk_m + w_r < M) ? (W + int64_t(blk_m + w_r) * nb01) : nullptr;
        const half * Yp0 = (blk_n + y_col0 + 0 < N) ? (Yh + int64_t(blk_n + y_col0 + 0) * K + y_k0) : nullptr;
        const half * Yp1 = (blk_n + y_col0 + 1 < N) ? (Yh + int64_t(blk_n + y_col0 + 1) * K + y_k0) : nullptr;

        uint32_t h_acc[4][TN]; float f_acc[8][TN];
        #pragma unroll
        for (int i = 0; i < 4; ++i) for (int j = 0; j < TN; ++j) h_acc[i][j] = 0u;
        #pragma unroll
        for (int i = 0; i < 8; ++i) for (int j = 0; j < TN; ++j) f_acc[i][j] = 0.0f;

        uint2 w_q[W_ITERS]; half w_dh[W_ITERS];
        uint32_t y_reg[K_PER_LANE];

        auto load_w = [&](int kt) {
            #pragma unroll
            for (int w = 0; w < W_ITERS; ++w) {
                const int k0 = kt * BK + ((THR == 128) ? (w_h * 8) : (w * 8));
                if (!W_ptr) { w_q[w] = make_uint2(0, 0); w_dh[w] = __float2half(0.0f); continue; }
                const int b32 = k0 >> 5, off = k0 & 31;
                if constexpr (X_PADDED) {
                    const super_q8_0_x4 * sup = reinterpret_cast<const super_q8_0_x4 *>(W_ptr) + (b32 >> 2);
                    const int sub = b32 & 3;
                    w_q[w] = __ldg(reinterpret_cast<const uint2 *>(sup->qs + sub * 32 + off));
                    w_dh[w] = __ldg(&sup->d[sub]);
                } else {
                    const block_q8_0 * blk = reinterpret_cast<const block_q8_0 *>(W_ptr) + b32;
                    w_dh[w] = __ldg(&blk->d);
                    w_q[w].x = q_hfma2_load_u32_b2(blk->qs + off + 0);
                    w_q[w].y = q_hfma2_load_u32_b2(blk->qs + off + 4);
                }
            }
        };
        auto store_w = [&](int st) {
            const half2 h_m1152 = make_half2(-1152.0f, -1152.0f);
            #pragma unroll
            for (int w = 0; w < W_ITERS; ++w) {
                const int k_off = (THR == 128) ? (w_h * 8) : (w * 8);
                const uint32_t q[2] = {w_q[w].x, w_q[w].y};
                const half2 h_dw = __half2half2(w_dh[w]);
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const uint32_t u = q[i] ^ 0x80808080u;
                    const half2 ev = __hmul2(q_hfma2_u16_bias1024_to_h2( u       & 0x00FF00FFu, h_m1152), h_dw);
                    const half2 od = __hmul2(q_hfma2_u16_bias1024_to_h2((u >> 8) & 0x00FF00FFu, h_m1152), h_dw);
                    const half * p0 = reinterpret_cast<const half *>(&ev);
                    const half * p1 = reinterpret_cast<const half *>(&od);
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
                    for (int i = 0; i < 4; ++i) q4k_hfma2_h0h1(h_acc[i][p*2+0], h_acc[i][p*2+1], wv[i], yp);
                }
            }
        };

        if constexpr (STREAM_K) {
            const int kt_start = kc_start, kt_end = kc_end;
            load_w(kt_start); store_w(0); load_y(kt_start); __syncthreads();
            for (int kt = kt_start; kt < kt_end; ++kt) {
                const int st = (DB == 1) ? ((kt - kt_start) & 1) : 0;
                const int nst = (DB == 1) ? (st ^ 1) : 0;
                if (kt + 1 < kt_end) load_w(kt + 1);
                comp(st);
                if ((kt & (TPC - 1)) == (TPC - 1) || kt + 1 == kt_end) {
                    const int kc = kt / TPC;
                    #pragma unroll
                    for (int j = 0; j < TN; ++j) {
                        const int col = blk_n + tn_base + j;
                        const float sc = (col < N) ? __ldg(&Yd[col * n_chunks + kc]) : 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float2 f2 = __half22float2(*reinterpret_cast<const half2 *>(&h_acc[i][j]));
                            f_acc[i*2+0][j] += f2.x * sc; f_acc[i*2+1][j] += f2.y * sc; h_acc[i][j] = 0u;
                        }
                    }
                }
                if (kt + 1 < kt_end) {
                    if constexpr (DB == 0) __syncthreads();
                    store_w(nst); load_y(kt + 1); __syncthreads();
                }
            }
        } else {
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
                    const float sc = (col < N) ? __ldg(&Yd[col * n_chunks + kc]) : 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float2 f2 = __half22float2(*reinterpret_cast<const half2 *>(&h_acc[i][j]));
                        f_acc[i*2+0][j] += f2.x * sc; f_acc[i*2+1][j] += f2.y * sc; h_acc[i][j] = 0u;
                    }
                }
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
                            val = q_hfma2_apply_glu(val, gate_tmp[int64_t(col) * M + row], glu_op, glu_limit);
                        }
                        if (is_full) D[int64_t(col) * ldc + row] = val;
                        else atomicAdd(&D[int64_t(col) * ldc + row], val);
                    }
                }
            }
        }
        cur_w = (tile_id + 1) * work_per_tile;
        if (cur_w < w_end) __syncthreads();
    }
#else
    GGML_UNUSED_VARS(W, Yh, Yd, D, gate_tmp, M, N, K, nb01, ldc, n_ctas, glu_op, glu_limit);
#endif
}

static bool q8_0_try_dense_regy_sm60(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const ggml_tensor * gate, ggml_glu_op glu_op, float glu_limit,
        const void * w_ptr, const void * g_ptr, bool x_padded) {
    const int M = (int) src0->ne[1], N = (int) src1->ne[1], K = (int) src0->ne[0];
    const bool q8_glu_small = (gate != nullptr && M <= 6144 && N >= nv_opt_regy_min_n() && N <= 64);
    const int min_regy_n = (nv_opt_regy_force_ch() == 0 || q8_glu_small) ? 16 : (nv130_autotune::enabled() ? nv_opt_regy_min_n() : std::max<int>(65, nv_opt_regy_min_n()));
    const int max_regy_n = (gate == nullptr && M <= 320 && K >= 2048) ? std::max<int>(512, nv_opt_regy_max_n()) : nv_opt_regy_max_n();
    if (N < min_regy_n || N > max_regy_n || (K % 256) != 0) return false;
    cudaStream_t stream = ctx.stream();
    const int lds = (int) (src1->nb[1] / sizeof(float));
    const int ldc = (int) (dst->nb[1] / sizeof(float));
    const bool kc512 = (K % 512 == 0);
    const bool use_sk_small = (N <= 64) && (((M + 63) / 64) < 168);
    const int tiles_64x128 = ((M + 63) / 64) * ((N + 127) / 128);
    const bool use_sk_128  = (N <= 256) || (tiles_64x128 < nv_opt_regy_sk_min_tiles());

    ggml_cuda_pool_alloc<half>  yh_buf(ctx.pool());
    ggml_cuda_pool_alloc<float> yd_buf(ctx.pool());
    const half  * yh_ptr = nullptr;
    const float * yd_ptr = nullptr;
    q_regy_get_or_pack_y(ctx, src1, N, K, lds, kc512, stream, yh_buf, yd_buf, yh_ptr, yd_ptr);

    auto launch_one = [&](const void * wp, float * dp, int out_ldc, const float * gtmp, bool fuse_g) {
        auto run_k = [&](auto pad_tag, auto kc_tag) {
            constexpr bool PAD = decltype(pad_tag)::value;
            constexpr int  KC  = decltype(kc_tag)::value;
            if (N <= 16) {
                if (use_sk_small) {
                    CUDA_CHECK(cudaMemsetAsync(dp, 0, (size_t)N * out_ldc * sizeof(float), stream));
                    q8_0_gemm_regy_sm60<PAD, false, 64, 16, 64, 16, 1, KC, true, 6><<<336, 64, 0, stream>>>((const uint8_t *)wp, yh_ptr, yd_ptr, dp, nullptr, M, N, K, (int)src0->nb[1], out_ldc, 336, glu_op, glu_limit);
                } else {
                    dim3 g((unsigned int)((M + 63) / 64), 1);
                    if (fuse_g) q8_0_gemm_regy_sm60<PAD, true,  64, 16, 64, 16, 1, KC, false, 6><<<g, 64, 0, stream>>>((const uint8_t *)wp, yh_ptr, yd_ptr, dp, gtmp, M, N, K, (int)src0->nb[1], out_ldc, 336, glu_op, glu_limit);
                    else        q8_0_gemm_regy_sm60<PAD, false, 64, 16, 64, 16, 1, KC, false, 6><<<g, 64, 0, stream>>>((const uint8_t *)wp, yh_ptr, yd_ptr, dp, nullptr, M, N, K, (int)src0->nb[1], out_ldc, 336, glu_op, glu_limit);
                }
            } else if (N <= 32) {
                if (use_sk_small) {
                    CUDA_CHECK(cudaMemsetAsync(dp, 0, (size_t)N * out_ldc * sizeof(float), stream));
                    q8_0_gemm_regy_sm60<PAD, false, 64, 32, 64, 16, 1, KC, true, 6><<<336, 64, 0, stream>>>((const uint8_t *)wp, yh_ptr, yd_ptr, dp, nullptr, M, N, K, (int)src0->nb[1], out_ldc, 336, glu_op, glu_limit);
                } else {
                    dim3 g((unsigned int)((M + 63) / 64), 1);
                    if (fuse_g) q8_0_gemm_regy_sm60<PAD, true,  64, 32, 64, 16, 1, KC, false, 6><<<g, 64, 0, stream>>>((const uint8_t *)wp, yh_ptr, yd_ptr, dp, gtmp, M, N, K, (int)src0->nb[1], out_ldc, 336, glu_op, glu_limit);
                    else        q8_0_gemm_regy_sm60<PAD, false, 64, 32, 64, 16, 1, KC, false, 6><<<g, 64, 0, stream>>>((const uint8_t *)wp, yh_ptr, yd_ptr, dp, nullptr, M, N, K, (int)src0->nb[1], out_ldc, 336, glu_op, glu_limit);
                }
            } else if (N <= 64) {
                if (use_sk_small) {
                    CUDA_CHECK(cudaMemsetAsync(dp, 0, (size_t)N * out_ldc * sizeof(float), stream));
                    q8_0_gemm_regy_sm60<PAD, false, 64, 64, 64, 16, 1, KC, true, 6><<<336, 64, 0, stream>>>((const uint8_t *)wp, yh_ptr, yd_ptr, dp, nullptr, M, N, K, (int)src0->nb[1], out_ldc, 336, glu_op, glu_limit);
                } else {
                    dim3 g((unsigned int)((M + 63) / 64), 1);
                    if (fuse_g) q8_0_gemm_regy_sm60<PAD, true,  64, 64, 64, 16, 1, KC, false, 6><<<g, 64, 0, stream>>>((const uint8_t *)wp, yh_ptr, yd_ptr, dp, gtmp, M, N, K, (int)src0->nb[1], out_ldc, 336, glu_op, glu_limit);
                    else        q8_0_gemm_regy_sm60<PAD, false, 64, 64, 64, 16, 1, KC, false, 6><<<g, 64, 0, stream>>>((const uint8_t *)wp, yh_ptr, yd_ptr, dp, nullptr, M, N, K, (int)src0->nb[1], out_ldc, 336, glu_op, glu_limit);
                }
            } else if (use_sk_128) {
                CUDA_CHECK(cudaMemsetAsync(dp, 0, (size_t)N * out_ldc * sizeof(float), stream));
                q8_0_gemm_regy_sm60<PAD, false, 64, 128, 128, 16, 1, KC, true, 3><<<168, 128, 0, stream>>>((const uint8_t *)wp, yh_ptr, yd_ptr, dp, nullptr, M, N, K, (int)src0->nb[1], out_ldc, 168, glu_op, glu_limit);
            } else {
                dim3 g((unsigned int)((M + 63) / 64), (unsigned int)((N + 127) / 128));
                if (fuse_g) q8_0_gemm_regy_sm60<PAD, true,  64, 128, 128, 16, 1, KC, false, 3><<<g, 128, 0, stream>>>((const uint8_t *)wp, yh_ptr, yd_ptr, dp, gtmp, M, N, K, (int)src0->nb[1], out_ldc, 168, glu_op, glu_limit);
                else        q8_0_gemm_regy_sm60<PAD, false, 64, 128, 128, 16, 1, KC, false, 3><<<g, 128, 0, stream>>>((const uint8_t *)wp, yh_ptr, yd_ptr, dp, nullptr, M, N, K, (int)src0->nb[1], out_ldc, 168, glu_op, glu_limit);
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

    if (gate != nullptr) {
        ggml_cuda_pool_alloc<float> gate_tmp(ctx.pool(), (size_t) M * N);
        launch_one(g_ptr, gate_tmp.ptr, M, nullptr, false);
        if ((N <= 64 && !use_sk_small) || (N > 64 && !use_sk_128)) {
            launch_one(w_ptr, (float *) dst->data, ldc, gate_tmp.ptr, true);
        } else {
            launch_one(w_ptr, (float *) dst->data, ldc, nullptr, false);
            q4k_f32_glu_inplace_sm60<<<(unsigned int)((M * N + 255) / 256), 256, 0, stream>>>(
                gate_tmp.ptr, (float *) dst->data, M, N, ldc, glu_op, glu_limit);
        }
    } else {
        launch_one(w_ptr, (float *) dst->data, ldc, nullptr, false);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

template <ggml_type TYPE, bool CAN_PAD>
static bool q_try_dense_regy_all_sm60(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const ggml_tensor * gate, ggml_glu_op glu_op, float glu_limit,
        const void * w_ptr, const void * g_ptr, bool x_padded);

bool ggml_cuda_mul_mat_q_hfma2(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const ggml_tensor * gate, ggml_glu_op glu_op, float glu_limit) {
    if (!nv_opt_q()) {
        return false;
    }
    if ((src0->type == GGML_TYPE_IQ1_S || src0->type == GGML_TYPE_IQ1_M) && !nv_opt_iq1_regy()) {
        return false;
    }
    if ((src0->type == GGML_TYPE_IQ2_XXS || src0->type == GGML_TYPE_IQ2_XS) && !nv_opt_iq2x_regy()) {
        return false;
    }

    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!nv_is_130(cc)) {
        return false;
    }

    if (!ggml_cuda_is_q_hfma2_type(src0->type) || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }

    GGML_TENSOR_BINARY_OP_LOCALS;
    const bool is_k = (src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K ||
                       src0->type == GGML_TYPE_Q6_K || src0->type == GGML_TYPE_IQ4_XS ||
                       src0->type == GGML_TYPE_IQ2_XXS || src0->type == GGML_TYPE_IQ2_XS ||
                       src0->type == GGML_TYPE_IQ2_S || src0->type == GGML_TYPE_IQ3_XXS ||
                       src0->type == GGML_TYPE_IQ3_S || src0->type == GGML_TYPE_IQ1_S ||
                       src0->type == GGML_TYPE_IQ1_M);
    const int k_align = is_k ? 256 : (src0->type == GGML_TYPE_Q2_0 ? 64 : 32);
    if ((ne00 % k_align) != 0 || nb00 != ggml_type_size(src0->type) || nb10 != sizeof(float) ||
            nb0 != sizeof(float) || !ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) ||
            !ggml_is_contiguous(dst) || ne02 != 1 || ne03 != 1 || ne12 != 1 || ne13 != 1) {
        return false;
    }
    if (!ggml_cuda_is_aligned(src1, 16) || (nb11 % 16) != 0 || (nb12 % 16) != 0) {
        return false;
    }
    if ((src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K || src0->type == GGML_TYPE_IQ4_XS) &&
            (!ggml_cuda_is_aligned(src0, 4) || (nb01 % 4) != 0)) {
        return false;
    }

    if (ne11 == 1 && src0->type == GGML_TYPE_Q6_K) {
        if (q6k_try_gemv_n1_sm60(ctx, src0, src1, nullptr, dst, gate, glu_op, glu_limit)) {
            return true;
        }
    }
    if (ne11 >= 2 && ne11 <= 8 && src0->type == GGML_TYPE_Q6_K) {
        if (q6k_try_gemm_small_n_sm60(ctx, src0, src1, dst, gate, glu_op, glu_limit)) {
            return true;
        }
    }
    if (ne11 == 1 && (src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K)) {
        if (qk_try_gemv_n1_sm60(ctx, src0, src1, nullptr, dst, gate, glu_op, glu_limit)) {
            return true;
        }
    }
    if (ne11 >= 2 && ne11 <= 8 && (src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K)) {
        if (qk_try_gemm_small_n_sm60(ctx, src0, src1, dst, gate, glu_op, glu_limit)) {
            return true;
        }
    }
    if (src0->type == GGML_TYPE_Q8_0 && ne11 >= 1 && ne11 <= 8) {
        if (q8_0_try_gemm_small_n_sm60(ctx, src0, src1, dst, gate, glu_op, glu_limit)) {
            return true;
        }
    }

    static const int64_t env_min_n = []() {
        const char * e = getenv("GGML_Q_HFMA2_MIN_N");
        return (e && e[0]) ? std::max<int64_t>(1, atol(e)) : -1;
    }();
    static const int64_t env_max_n = []() {
        const char * e = getenv("GGML_Q_HFMA2_TILED_MAX_N");
        return (e && e[0]) ? std::max<int64_t>(0, atol(e)) : -1;
    }();
    const bool q4_small_n = (src0->type == GGML_TYPE_Q4_0 && (ne11 >= 2 || gate != nullptr) && ne11 <= 8);
    const int64_t default_min_n = q4_small_n ? 1 : nv_thresh::q_hfma2_min_batch;
    const bool q8_thin_m = (src0->type == GGML_TYPE_Q8_0 && gate == nullptr && ne01 <= 320 && ne00 >= 2048 && (ne00 % 256) == 0);
    const int64_t default_max_n = q8_thin_m
        ? std::max<int64_t>(512, nv_opt_regy_max_n())
        : (((ne00 % 256) == 0)
            ? nv_opt_regy_max_n()
            : ((src0->type == GGML_TYPE_Q6_K) ? nv_thresh::q_hfma2_q6k_max : nv_thresh::q_hfma2_max_batch));
    const bool tiled_only = (src0->type == GGML_TYPE_IQ4_XS  || src0->type == GGML_TYPE_IQ4_NL ||
                             src0->type == GGML_TYPE_IQ2_XXS || src0->type == GGML_TYPE_IQ2_XS ||
                             src0->type == GGML_TYPE_IQ2_S   || src0->type == GGML_TYPE_IQ3_XXS ||
                             src0->type == GGML_TYPE_IQ3_S   || src0->type == GGML_TYPE_IQ1_S ||
                             src0->type == GGML_TYPE_IQ1_M   || src0->type == GGML_TYPE_Q2_0);
    const int64_t min_n = tiled_only
        ? std::max<int64_t>(9, (env_min_n >= 0) ? env_min_n : default_min_n)
        : ((env_min_n >= 0) ? env_min_n : default_min_n);
    const int64_t max_tiled_n = (env_max_n >= 0) ? env_max_n : default_max_n;
    if (ne11 < min_n || ne11 > max_tiled_n) {
        return false;
    }

    const bool has_gate = gate != nullptr;
    if (has_gate) {
        if (gate->type != src0->type || !ggml_are_same_shape(gate, src0) || !ggml_are_same_stride(gate, src0)) {
            return false;
        }
        if ((src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K || src0->type == GGML_TYPE_IQ4_XS) &&
                !ggml_cuda_is_aligned(gate, 4)) {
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
        if (g_padded != x_padded) return false;
    }
    const int pad_k_align = is_k ? 1024 : 128;
    const bool q6_k2_ok = (src0->type == GGML_TYPE_Q6_K) && (ne00 % 256 == 0) && ((((ne00 >> 8) * ne01) & 3) == 0);
    if (x_padded && (ne00 % pad_k_align != 0) && !q6_k2_ok) {
        return false;
    }

    auto run_dense_choice = [&](int ch, ggml_tensor * out_dst) -> bool {
        switch (src0->type) {
            case GGML_TYPE_Q8_0:
                if (ch == 0) return q8_0_try_dense_regy_sm60(ctx, src0, src1, out_dst, gate, glu_op, glu_limit, w_ptr, g_ptr, x_padded);
                return q_hfma2_dispatch_type<GGML_TYPE_Q8_0,   true >(ctx, src0, src1, out_dst, gate, glu_op, glu_limit, w_ptr, g_ptr, x_padded);
            case GGML_TYPE_Q4_0:
                if (ch == 0) return q_try_dense_regy_all_sm60<GGML_TYPE_Q4_0,   true >(ctx, src0, src1, out_dst, gate, glu_op, glu_limit, w_ptr, g_ptr, x_padded);
                return q_hfma2_dispatch_type<GGML_TYPE_Q4_0,   true >(ctx, src0, src1, out_dst, gate, glu_op, glu_limit, w_ptr, g_ptr, x_padded);
            case GGML_TYPE_Q4_K:
                if (ch == 0) return q4k_try_dense_regy_sm60(ctx, src0, src1, out_dst, gate, glu_op, glu_limit, w_ptr, g_ptr);
                return q_hfma2_dispatch_type<GGML_TYPE_Q4_K,   false>(ctx, src0, src1, out_dst, gate, glu_op, glu_limit, w_ptr, g_ptr, false);
            case GGML_TYPE_Q5_K:
                if (ch == 0) return q_try_dense_regy_all_sm60<GGML_TYPE_Q5_K,   false>(ctx, src0, src1, out_dst, gate, glu_op, glu_limit, w_ptr, g_ptr, false);
                return q_hfma2_dispatch_type<GGML_TYPE_Q5_K,   false>(ctx, src0, src1, out_dst, gate, glu_op, glu_limit, w_ptr, g_ptr, false);
            case GGML_TYPE_Q6_K:
                if (ch == 0) return q_try_dense_regy_all_sm60<GGML_TYPE_Q6_K,   true >(ctx, src0, src1, out_dst, gate, glu_op, glu_limit, w_ptr, g_ptr, x_padded);
                return q_hfma2_dispatch_type<GGML_TYPE_Q6_K,   true >(ctx, src0, src1, out_dst, gate, glu_op, glu_limit, w_ptr, g_ptr, x_padded);
            case GGML_TYPE_IQ4_XS:
                if (ch == 0) return q_try_dense_regy_all_sm60<GGML_TYPE_IQ4_XS,  false>(ctx, src0, src1, out_dst, gate, glu_op, glu_limit, w_ptr, g_ptr, false);
                return q_hfma2_dispatch_type<GGML_TYPE_IQ4_XS,  false>(ctx, src0, src1, out_dst, gate, glu_op, glu_limit, w_ptr, g_ptr, false);
            case GGML_TYPE_IQ4_NL:
                if (ch == 0) return q_try_dense_regy_all_sm60<GGML_TYPE_IQ4_NL,  false>(ctx, src0, src1, out_dst, gate, glu_op, glu_limit, w_ptr, g_ptr, false);
                return q_hfma2_dispatch_type<GGML_TYPE_IQ4_NL,  false>(ctx, src0, src1, out_dst, gate, glu_op, glu_limit, w_ptr, g_ptr, false);
            case GGML_TYPE_IQ2_S:
                if (ch == 0) return q_try_dense_regy_all_sm60<GGML_TYPE_IQ2_S,   false>(ctx, src0, src1, out_dst, gate, glu_op, glu_limit, w_ptr, g_ptr, false);
                return q_hfma2_dispatch_type<GGML_TYPE_IQ2_S,   false>(ctx, src0, src1, out_dst, gate, glu_op, glu_limit, w_ptr, g_ptr, false);
            case GGML_TYPE_IQ3_XXS:
                if (ch == 0) return q_try_dense_regy_all_sm60<GGML_TYPE_IQ3_XXS, false>(ctx, src0, src1, out_dst, gate, glu_op, glu_limit, w_ptr, g_ptr, false);
                return q_hfma2_dispatch_type<GGML_TYPE_IQ3_XXS, false>(ctx, src0, src1, out_dst, gate, glu_op, glu_limit, w_ptr, g_ptr, false);
            case GGML_TYPE_IQ3_S:
                if (ch == 0) return q_try_dense_regy_all_sm60<GGML_TYPE_IQ3_S,   false>(ctx, src0, src1, out_dst, gate, glu_op, glu_limit, w_ptr, g_ptr, false);
                return q_hfma2_dispatch_type<GGML_TYPE_IQ3_S,   false>(ctx, src0, src1, out_dst, gate, glu_op, glu_limit, w_ptr, g_ptr, false);
            case GGML_TYPE_IQ1_S:
                if (ch == 0) return q_try_dense_regy_all_sm60<GGML_TYPE_IQ1_S,   false>(ctx, src0, src1, out_dst, gate, glu_op, glu_limit, w_ptr, g_ptr, false);
                return q_hfma2_dispatch_type<GGML_TYPE_IQ1_S,   false>(ctx, src0, src1, out_dst, gate, glu_op, glu_limit, w_ptr, g_ptr, false);
            case GGML_TYPE_IQ1_M:
                if (ch == 0) return q_try_dense_regy_all_sm60<GGML_TYPE_IQ1_M,   false>(ctx, src0, src1, out_dst, gate, glu_op, glu_limit, w_ptr, g_ptr, false);
                return q_hfma2_dispatch_type<GGML_TYPE_IQ1_M,   false>(ctx, src0, src1, out_dst, gate, glu_op, glu_limit, w_ptr, g_ptr, false);
            case GGML_TYPE_IQ2_XXS:
                if (ch == 0) return q_try_dense_regy_all_sm60<GGML_TYPE_IQ2_XXS, false>(ctx, src0, src1, out_dst, gate, glu_op, glu_limit, w_ptr, g_ptr, false);
                return q_hfma2_dispatch_type<GGML_TYPE_IQ2_XXS, false>(ctx, src0, src1, out_dst, gate, glu_op, glu_limit, w_ptr, g_ptr, false);
            case GGML_TYPE_IQ2_XS:
                if (ch == 0) return q_try_dense_regy_all_sm60<GGML_TYPE_IQ2_XS,  false>(ctx, src0, src1, out_dst, gate, glu_op, glu_limit, w_ptr, g_ptr, false);
                return q_hfma2_dispatch_type<GGML_TYPE_IQ2_XS,  false>(ctx, src0, src1, out_dst, gate, glu_op, glu_limit, w_ptr, g_ptr, false);
            case GGML_TYPE_Q2_0:
                if (ch == 0) return q_try_dense_regy_all_sm60<GGML_TYPE_Q2_0,    false>(ctx, src0, src1, out_dst, gate, glu_op, glu_limit, w_ptr, g_ptr, false);
                return q_hfma2_dispatch_type<GGML_TYPE_Q2_0,    false>(ctx, src0, src1, out_dst, gate, glu_op, glu_limit, w_ptr, g_ptr, false);
            default:
                return false;
        }
    };

    const int force_ch = nv_opt_regy_force_ch();
    if (force_ch == 2) {
        return false;
    }
    if (force_ch == 0 || force_ch == 1) {
        return run_dense_choice(force_ch, dst);
    }

    if (nv130_autotune::enabled() && ne11 >= 16 && ne11 <= nv_opt_regy_max_n() && (ne00 % 256) == 0) {
        const nv130_autotune::Key key{1, (int) src0->type, (int) ne01, (int) ne11, (int) ne00,
                                      (has_gate ? 1 : 0) | (x_padded ? 2 : 0)};
        const bool q8_glu_win = (src0->type == GGML_TYPE_Q8_0 && has_gate && ne01 <= 6144 && ne11 >= nv_opt_regy_min_n() && ne11 <= 64);
        const int def_ch = (ne11 >= 65 || q8_glu_win) ? 0 : 1;
        int best_ch = def_ch;
        if (!nv130_autotune::Cache::instance().lookup(key, best_ch)) {
            ggml_cuda_pool_alloc<float> scratch(ctx.pool(), ggml_nelements(dst));
            ggml_tensor dst_tmp = *dst;
            dst_tmp.data = scratch.get();
            best_ch = nv130_autotune::select_or_tune(key, 2, def_ch, stream, [&](int c) {
                return run_dense_choice(c, &dst_tmp);
            });
        }
        if (run_dense_choice(best_ch, dst)) return true;
        return run_dense_choice(1 - best_ch, dst);
    }

    if (run_dense_choice(0, dst)) return true;
    return run_dense_choice(1, dst);
}


// Thin-M F16 Dense Reg-Y + Fine-Grained BK=16 Stream-K (168 CTAs, 0 spills)
// Eliminates cuBLAS under-utilization (<24 CTAs on 56 SMs) + F32->F16/F16->F32 convert on hc_down/router.
template <int BM, int BN, int THR, int BK, int K_CHUNK, int MIN_CTAS>
__launch_bounds__(THR, MIN_CTAS)
static __global__ void f16_gemm_regy_fine_sk_sm60(
        const half  * __restrict__ W,
        const half  * __restrict__ Yh,
        const float * __restrict__ Yd,
        float       * __restrict__ D,
        int M, int N, int K, int stride_w_h, int ldc, int n_ctas) {
#if NV130
    constexpr int TPC = K_CHUNK / BK;
    constexpr int NW = THR >> 5, WARP_N = BN / NW, TN = WARP_N / 4, TN2 = TN / 2;
    constexpr int PAIRS = WARP_N / 2, K_GRPS = 32 / PAIRS, K_PER_LANE = BK / K_GRPS;
    constexpr int SW_STRIDE = BM + 8;

    __shared__ alignas(16) half sW[2][BK][SW_STRIDE];
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, lm = lane & 7, ln = lane >> 3;
    const int tm_base = lm * 8, tn_base = wid * WARP_N + ln * TN;
    const int w_r = tid >> 1, w_h = tid & 1;
    const int y_pair = lane & (PAIRS - 1), y_kgrp = lane / PAIRS;
    const int y_col0 = wid * WARP_N + y_pair * 2, y_k0 = y_kgrp * K_PER_LANE;

    const int tiles_m = (M + BM - 1) / BM, tiles_n = (N + BN - 1) / BN;
    const int n_kt = K / BK, n_chunks = (K + K_CHUNK - 1) / K_CHUNK;
    const int total_work = tiles_m * tiles_n * n_kt;
    const int w_start = (int)(((int64_t)total_work * blockIdx.x) / n_ctas);
    const int w_end   = (int)(((int64_t)total_work * (blockIdx.x + 1)) / n_ctas);

    int cur_w = w_start;
    while (cur_w < w_end) {
        const int tile_id = cur_w / n_kt;
        const int kt_start = cur_w - tile_id * n_kt;
        const int kt_end = min(w_end, (tile_id + 1) * n_kt) - tile_id * n_kt;
        const bool is_full = (kt_start == 0 && kt_end == n_kt);
        const int blk_m = (tile_id % tiles_m) * BM, blk_n = (tile_id / tiles_m) * BN;

        const uint4 * Wp = (blk_m + w_r < M) ? reinterpret_cast<const uint4 *>(W + int64_t(blk_m + w_r) * stride_w_h) : nullptr;
        const half * Yp0 = (blk_n + y_col0 + 0 < N) ? (Yh + int64_t(blk_n + y_col0 + 0) * K + y_k0) : nullptr;
        const half * Yp1 = (blk_n + y_col0 + 1 < N) ? (Yh + int64_t(blk_n + y_col0 + 1) * K + y_k0) : nullptr;

        uint32_t h_acc[4][TN]; float f_acc[8][TN];
        #pragma unroll
        for (int i = 0; i < 4; ++i) for (int j = 0; j < TN; ++j) h_acc[i][j] = 0u;
        #pragma unroll
        for (int i = 0; i < 8; ++i) for (int j = 0; j < TN; ++j) f_acc[i][j] = 0.0f;

        uint4 w_q; uint32_t y_reg[K_PER_LANE]; uint4 yr0_pf, yr1_pf;
        auto load_w = [&](int kt) { w_q = Wp ? __ldg(Wp + kt * 2 + w_h) : make_uint4(0u, 0u, 0u, 0u); };
        auto store_w = [&](int st) {
            const half * hp = reinterpret_cast<const half *>(&w_q);
            const int k_off = w_h * 8;
            #pragma unroll
            for (int i = 0; i < 8; ++i) sW[st][k_off + i][w_r] = hp[i];
        };
        auto pf_y = [&](int kt) {
            const int koff = kt * BK;
            yr0_pf = Yp0 ? __ldg(reinterpret_cast<const uint4 *>(Yp0 + koff)) : make_uint4(0, 0, 0, 0);
            yr1_pf = Yp1 ? __ldg(reinterpret_cast<const uint4 *>(Yp1 + koff)) : make_uint4(0, 0, 0, 0);
        };
        auto commit_y = [&]() {
            const uint32_t a[4] = {yr0_pf.x, yr0_pf.y, yr0_pf.z, yr0_pf.w};
            const uint32_t b[4] = {yr1_pf.x, yr1_pf.y, yr1_pf.z, yr1_pf.w};
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                y_reg[t*2+0] = __byte_perm(a[t], b[t], 0x5410);
                y_reg[t*2+1] = __byte_perm(a[t], b[t], 0x7632);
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
                    for (int i = 0; i < 4; ++i) q4k_hfma2_h0h1(h_acc[i][p*2+0], h_acc[i][p*2+1], wv[i], yp);
                }
            }
        };

        load_w(kt_start); pf_y(kt_start); store_w(0); commit_y(); __syncthreads();
        for (int kt = kt_start; kt < kt_end; ++kt) {
            const int st = (kt - kt_start) & 1, nst = st ^ 1;
            if (kt + 1 < kt_end) { load_w(kt + 1); pf_y(kt + 1); }
            comp(st);
            if ((kt & (TPC - 1)) == (TPC - 1) || kt + 1 == kt_end) {
                const int kc = kt / TPC;
                #pragma unroll
                for (int j = 0; j < TN; ++j) {
                    const int col = blk_n + tn_base + j;
                    const float sc = (col < N) ? __ldg(&Yd[col * n_chunks + kc]) : 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float2 f2 = __half22float2(*reinterpret_cast<const half2 *>(&h_acc[i][j]));
                        f_acc[i*2+0][j] += f2.x * sc; f_acc[i*2+1][j] += f2.y * sc; h_acc[i][j] = 0u;
                    }
                }
            }
            if (kt + 1 < kt_end) { store_w(nst); commit_y(); __syncthreads(); }
        }
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int col = blk_n + tn_base + j;
            if (col < N) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int row = blk_m + tm_base + i;
                    if (row < M) {
                        if (is_full) D[int64_t(col) * ldc + row] = f_acc[i][j];
                        else atomicAdd(&D[int64_t(col) * ldc + row], f_acc[i][j]);
                    }
                }
            }
        }
        cur_w = (tile_id + 1) * n_kt;
        if (cur_w < w_end) __syncthreads();
    }
#else
    GGML_UNUSED_VARS(W, Yh, Yd, D, M, N, K, stride_w_h, ldc, n_ctas);
#endif
}

// Generalized FP16 Dense Reg-Y + .H0_H0/.H1_H1 GEMM (supports K_CHUNK 256/512, Stream-K & 2D grid).
// Keeps weights in exact F16 in SMEM (4.5 KB), normalizes Y per K_CHUNK in FP16, flushes to FP32.
template <int BM, int BN, int THR, int BK, int K_CHUNK, bool STREAM_K, int MIN_CTAS>
__launch_bounds__(THR, MIN_CTAS)
static __global__ void f16_gemm_regy_sm60(
        const half  * __restrict__ W,
        const half  * __restrict__ Yh,
        const float * __restrict__ Yd,
        float       * __restrict__ D,
        int M, int N, int K, int stride_w_h, int ldc, int n_ctas) {
#if NV130
    static_assert(BM == 64 && (THR == 64 || THR == 128) && (BK == 16 || BK == 32), "unsupported tiling");
    static_assert(K_CHUNK % BK == 0, "K_CHUNK must be multiple of BK");
    constexpr int TPC = K_CHUNK / BK;
    constexpr int NW = THR >> 5, WARP_N = BN / NW, TN = WARP_N / 4, TN2 = TN / 2;
    constexpr int PAIRS = WARP_N / 2, K_GRPS = 32 / PAIRS, K_PER_LANE = BK / K_GRPS;
    constexpr int SW_STRIDE = BM + 8;
    constexpr int W_ITERS = (THR == 128) ? 1 : (BK / 8);

    __shared__ alignas(16) half sW[2][BK][SW_STRIDE];
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, lm = lane & 7, ln = lane >> 3;
    const int tm_base = lm * 8, tn_base = wid * WARP_N + ln * TN;
    const int w_r = (THR == 128) ? (tid >> 1) : tid;
    const int w_h = (THR == 128) ? (tid & 1) : 0;
    const int y_pair = lane & (PAIRS - 1), y_kgrp = lane / PAIRS;
    const int y_col0 = wid * WARP_N + y_pair * 2, y_k0 = y_kgrp * K_PER_LANE;

    const int tiles_m = (M + BM - 1) / BM, tiles_n = (N + BN - 1) / BN;
    const int n_kt = K / BK, n_chunks = (K + K_CHUNK - 1) / K_CHUNK;

    int w_start, w_end;
    if constexpr (STREAM_K) {
        const int64_t total_work = int64_t(tiles_m) * tiles_n * n_kt;
        w_start = (int)((total_work * blockIdx.x) / n_ctas);
        w_end   = (int)((total_work * (blockIdx.x + 1)) / n_ctas);
    } else {
        constexpr int GROUP_M = 8;
        const int linear = (int)blockIdx.y * (int)gridDim.x + (int)blockIdx.x;
        const int num_in_grp = GROUP_M * (int)gridDim.y;
        const int grp_id = linear / num_in_grp, first_m = grp_id * GROUP_M;
        const int grp_sz = min((int)gridDim.x - first_m, GROUP_M), rem = linear % num_in_grp;
        const int tile_id = (rem / grp_sz) * tiles_m + (first_m + (rem % grp_sz));
        w_start = tile_id * n_kt;
        w_end   = w_start + n_kt;
    }

    int cur_w = w_start;
    while (cur_w < w_end) {
        const int tile_id  = cur_w / n_kt;
        const int kt_start = cur_w - tile_id * n_kt;
        const int kt_end   = min(w_end, (tile_id + 1) * n_kt) - tile_id * n_kt;
        const bool is_full = (!STREAM_K) || (kt_start == 0 && kt_end == n_kt);
        const int blk_m = (tile_id % tiles_m) * BM, blk_n = (tile_id / tiles_m) * BN;

        const uint4 * Wp = (blk_m + w_r < M) ? reinterpret_cast<const uint4 *>(W + int64_t(blk_m + w_r) * stride_w_h) : nullptr;
        const half * Yp0 = (blk_n + y_col0 + 0 < N) ? (Yh + int64_t(blk_n + y_col0 + 0) * K + y_k0) : nullptr;
        const half * Yp1 = (blk_n + y_col0 + 1 < N) ? (Yh + int64_t(blk_n + y_col0 + 1) * K + y_k0) : nullptr;

        uint32_t h_acc[4][TN]; float f_acc[8][TN];
        #pragma unroll
        for (int i = 0; i < 4; ++i) for (int j = 0; j < TN; ++j) h_acc[i][j] = 0u;
        #pragma unroll
        for (int i = 0; i < 8; ++i) for (int j = 0; j < TN; ++j) f_acc[i][j] = 0.0f;

        uint4 w_q[W_ITERS];
        uint32_t y_reg[K_PER_LANE];
        uint4 yr0_pf, yr1_pf;
        uint2 yr0_pf2, yr1_pf2;

        auto load_w = [&](int kt) {
            if constexpr (THR == 128) {
                w_q[0] = Wp ? __ldg(Wp + kt * (BK / 8) + w_h) : make_uint4(0u, 0u, 0u, 0u);
            } else {
                #pragma unroll
                for (int w = 0; w < W_ITERS; ++w) {
                    w_q[w] = Wp ? __ldg(Wp + kt * (BK / 8) + w) : make_uint4(0u, 0u, 0u, 0u);
                }
            }
        };
        auto store_w = [&](int st) {
            #pragma unroll
            for (int w = 0; w < W_ITERS; ++w) {
                const half * hp = reinterpret_cast<const half *>(&w_q[w]);
                const int k_off = (THR == 128) ? (w_h * 8) : (w * 8);
                #pragma unroll
                for (int i = 0; i < 8; ++i) sW[st][k_off + i][w_r] = hp[i];
            }
        };
        auto pf_y = [&](int kt) {
            const int koff = kt * BK;
            if constexpr (K_PER_LANE == 8) {
                yr0_pf = Yp0 ? __ldg(reinterpret_cast<const uint4 *>(Yp0 + koff)) : make_uint4(0, 0, 0, 0);
                yr1_pf = Yp1 ? __ldg(reinterpret_cast<const uint4 *>(Yp1 + koff)) : make_uint4(0, 0, 0, 0);
            } else {
                yr0_pf2 = Yp0 ? __ldg(reinterpret_cast<const uint2 *>(Yp0 + koff)) : make_uint2(0, 0);
                yr1_pf2 = Yp1 ? __ldg(reinterpret_cast<const uint2 *>(Yp1 + koff)) : make_uint2(0, 0);
            }
        };
        auto commit_y = [&]() {
            if constexpr (K_PER_LANE == 8) {
                const uint32_t a[4] = {yr0_pf.x, yr0_pf.y, yr0_pf.z, yr0_pf.w};
                const uint32_t b[4] = {yr1_pf.x, yr1_pf.y, yr1_pf.z, yr1_pf.w};
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    y_reg[t*2+0] = __byte_perm(a[t], b[t], 0x5410);
                    y_reg[t*2+1] = __byte_perm(a[t], b[t], 0x7632);
                }
            } else {
                y_reg[0] = __byte_perm(yr0_pf2.x, yr1_pf2.x, 0x5410);
                y_reg[1] = __byte_perm(yr0_pf2.x, yr1_pf2.x, 0x7632);
                y_reg[2] = __byte_perm(yr0_pf2.y, yr1_pf2.y, 0x5410);
                y_reg[3] = __byte_perm(yr0_pf2.y, yr1_pf2.y, 0x7632);
            }
        };
        auto load_y_direct = [&](int kt) {
            const int koff = kt * BK;
            if constexpr (K_PER_LANE == 8) {
                const uint4 r0 = Yp0 ? __ldg(reinterpret_cast<const uint4 *>(Yp0 + koff)) : make_uint4(0, 0, 0, 0);
                const uint4 r1 = Yp1 ? __ldg(reinterpret_cast<const uint4 *>(Yp1 + koff)) : make_uint4(0, 0, 0, 0);
                const uint32_t a[4] = {r0.x, r0.y, r0.z, r0.w};
                const uint32_t b[4] = {r1.x, r1.y, r1.z, r1.w};
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    y_reg[t*2+0] = __byte_perm(a[t], b[t], 0x5410);
                    y_reg[t*2+1] = __byte_perm(a[t], b[t], 0x7632);
                }
            } else {
                const uint2 r0 = Yp0 ? __ldg(reinterpret_cast<const uint2 *>(Yp0 + koff)) : make_uint2(0, 0);
                const uint2 r1 = Yp1 ? __ldg(reinterpret_cast<const uint2 *>(Yp1 + koff)) : make_uint2(0, 0);
                y_reg[0] = __byte_perm(r0.x, r1.x, 0x5410);
                y_reg[1] = __byte_perm(r0.x, r1.x, 0x7632);
                y_reg[2] = __byte_perm(r0.y, r1.y, 0x5410);
                y_reg[3] = __byte_perm(r0.y, r1.y, 0x7632);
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
                    for (int i = 0; i < 4; ++i) q4k_hfma2_h0h1(h_acc[i][p*2+0], h_acc[i][p*2+1], wv[i], yp);
                }
            }
        };

        constexpr bool NO_Y_PF = (STREAM_K && W_ITERS == 2 && K_PER_LANE == 8);
        load_w(kt_start);
        if constexpr (!NO_Y_PF) { pf_y(kt_start); }
        store_w(0);
        if constexpr (NO_Y_PF) { load_y_direct(kt_start); } else { commit_y(); }
        __syncthreads();
        for (int kt = kt_start; kt < kt_end; ++kt) {
            const int st = (kt - kt_start) & 1, nst = st ^ 1;
            if constexpr (NO_Y_PF) {
                if (kt + 1 < kt_end) load_w(kt + 1);
                comp(st);
            } else {
                if (kt + 1 < kt_end) { load_w(kt + 1); pf_y(kt + 1); }
                comp(st);
            }
            if ((kt & (TPC - 1)) == (TPC - 1) || kt + 1 == kt_end) {
                const int kc = kt / TPC;
                #pragma unroll
                for (int j = 0; j < TN; ++j) {
                    const int col = blk_n + tn_base + j;
                    const float sc = (col < N) ? __ldg(&Yd[int64_t(col) * n_chunks + kc]) : 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float2 f2 = __half22float2(*reinterpret_cast<const half2 *>(&h_acc[i][j]));
                        f_acc[i*2+0][j] += f2.x * sc; f_acc[i*2+1][j] += f2.y * sc; h_acc[i][j] = 0u;
                    }
                }
            }
            if (kt + 1 < kt_end) {
                store_w(nst);
                if constexpr (NO_Y_PF) { load_y_direct(kt + 1); } else { commit_y(); }
                __syncthreads();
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
                        if constexpr (!STREAM_K) {
                            D[int64_t(col) * ldc + row] = f_acc[i][j];
                        } else {
                            if (is_full) D[int64_t(col) * ldc + row] = f_acc[i][j];
                            else atomicAdd(&D[int64_t(col) * ldc + row], f_acc[i][j]);
                        }
                    }
                }
            }
        }
        cur_w = (tile_id + 1) * n_kt;
        if constexpr (STREAM_K) {
            if (cur_w < w_end) __syncthreads();
        }
    }
#else
    GGML_UNUSED_VARS(W, Yh, Yd, D, M, N, K, stride_w_h, ldc, n_ctas);
#endif
}

static inline int f16_regy_env_int(const char * name, int def) {
    const char * s = std::getenv(name);
    return (s && s[0]) ? std::atoi(s) : def;
}

template <bool IS_BF16>
static __device__ __forceinline__ void wh_sm_load_w4(
        const uint16_t * __restrict__ W, int m, int k, int stride_w, float2 & f0, float2 & f1) {
#if NV130
    const uint2 w2 = __ldg(reinterpret_cast<const uint2 *>(W + int64_t(m) * stride_w + k));
    if constexpr (IS_BF16) {
        f0.x = __uint_as_float(w2.x << 16);
        f0.y = __uint_as_float(w2.x & 0xFFFF0000u);
        f1.x = __uint_as_float(w2.y << 16);
        f1.y = __uint_as_float(w2.y & 0xFFFF0000u);
    } else {
        const half2 * h2 = reinterpret_cast<const half2 *>(&w2);
        f0 = __half22float2(h2[0]);
        f1 = __half22float2(h2[1]);
    }
#else
    GGML_UNUSED_VARS(W, m, k, stride_w, f0, f1);
#endif
}

// Thin-M F16/BF16 x F32 -> F32 GEMM for NV130 (e.g. hc_inject M=4, ssm_alpha/beta M=24,
// ffn_gate_inp_shexp M=1). Reads F32 src1 directly (bypasses cuBLAS F32->F16/BF16->F16
// converts and split-K atomics), reuses L2-resident weights across TN cols, FP32 acc.
template <bool IS_BF16, int MAX_M, int TN, int K_TILE>
__launch_bounds__(256, 4)
static __global__ void small_m_gemm_wh_sm60(
        const uint16_t * __restrict__ W,
        const float    * __restrict__ X,
        float          * __restrict__ D,
        int M, int N, int K, int stride_w, int ldx, int ldc) {
#if NV130
    static_assert(MAX_M <= 4 || (K_TILE == 512 && TN == 4), "unsupported tiling");

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int col0 = blockIdx.x * TN;

    if constexpr (MAX_M <= 4) {
        // 0-SMEM K-loop: each thread streams float4 from TN columns and reuses W[0..M-1].
        __shared__ float s_red[8][MAX_M][TN];
        float acc[MAX_M][TN];
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            #pragma unroll
            for (int j = 0; j < TN; ++j) acc[m][j] = 0.0f;
        }

        const int k_vec = K >> 2;
        for (int kv = tid; kv < k_vec; kv += 256) {
            const int k = kv << 2;
            float4 xv[TN];
            #pragma unroll
            for (int j = 0; j < TN; ++j) {
                xv[j] = (col0 + j < N)
                    ? __ldg(reinterpret_cast<const float4 *>(X + int64_t(col0 + j) * ldx + k))
                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < M) {
                    float2 f0, f1;
                    wh_sm_load_w4<IS_BF16>(W, m, k, stride_w, f0, f1);
                    #pragma unroll
                    for (int j = 0; j < TN; ++j) {
                        acc[m][j] = fmaf(f0.x, xv[j].x, acc[m][j]);
                        acc[m][j] = fmaf(f0.y, xv[j].y, acc[m][j]);
                        acc[m][j] = fmaf(f1.x, xv[j].z, acc[m][j]);
                        acc[m][j] = fmaf(f1.y, xv[j].w, acc[m][j]);
                    }
                }
            }
        }

        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                #pragma unroll
                for (int j = 0; j < TN; ++j) {
                    const float v = warp_reduce_sum<32>(acc[m][j]);
                    if (lane == 0) s_red[wid][m][j] = v;
                }
            }
        }
        __syncthreads();
        if (wid == 0) {
            const int idx = lane;
            const int m = idx / TN;
            const int j = idx - m * TN;
            if (m < M && col0 + j < N) {
                float sum = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) sum += s_red[w][m][j];
                D[int64_t(col0 + j) * ldc + m] = sum;
            }
        }
    } else {
        // 5 <= M <= 64: stage K_TILE=512 floats x TN=4 cols into SMEM (8 KB),
        // warp wid computes rows m = wid, wid+8, ... reusing s_x via LDS.128.
        __shared__ alignas(16) float s_x[TN][K_TILE];
        const int col_ld = tid >> 6;         // 0..3
        const int kv_ld  = (tid & 63) << 2;  // 0..252 (float4)
        const bool ld_ok = (col0 + col_ld < N);
        const int rows_per_warp = MAX_M / 8;

        for (int m_base = 0; m_base < M; m_base += MAX_M) {
            float acc[rows_per_warp][TN];
            #pragma unroll
            for (int r = 0; r < rows_per_warp; ++r) {
                #pragma unroll
                for (int j = 0; j < TN; ++j) acc[r][j] = 0.0f;
            }

            for (int k0 = 0; k0 < K; k0 += K_TILE) {
                #pragma unroll
                for (int s = 0; s < 2; ++s) {
                    const int kl = s * 256 + kv_ld;
                    const int k_ld = k0 + kl;
                    const float4 xv = (ld_ok && k_ld < K)
                        ? __ldg(reinterpret_cast<const float4 *>(X + int64_t(col0 + col_ld) * ldx + k_ld))
                        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    *reinterpret_cast<float4 *>(&s_x[col_ld][kl]) = xv;
                }
                __syncthreads();

                const int k_end = min(K_TILE, K - k0);
                // 32 lanes * 4 floats = 128 floats -> 4 unrolled steps per K_TILE=512.
                #pragma unroll
                for (int kk = 0; kk < K_TILE; kk += 128) {
                    const int kl = kk + (lane << 2);
                    if (kl < k_end) {
                        const int k = k0 + kl;
                        float4 sx[TN];
                        #pragma unroll
                        for (int j = 0; j < TN; ++j) {
                            sx[j] = *reinterpret_cast<const float4 *>(&s_x[j][kl]);
                        }
                        #pragma unroll
                        for (int r = 0; r < rows_per_warp; ++r) {
                            const int m = m_base + wid + r * 8;
                            if (m < M) {
                                float2 f0, f1;
                                wh_sm_load_w4<IS_BF16>(W, m, k, stride_w, f0, f1);
                                #pragma unroll
                                for (int j = 0; j < TN; ++j) {
                                    acc[r][j] = fmaf(f0.x, sx[j].x, acc[r][j]);
                                    acc[r][j] = fmaf(f0.y, sx[j].y, acc[r][j]);
                                    acc[r][j] = fmaf(f1.x, sx[j].z, acc[r][j]);
                                    acc[r][j] = fmaf(f1.y, sx[j].w, acc[r][j]);
                                }
                            }
                        }
                    }
                }
                __syncthreads();
            }

            #pragma unroll
            for (int r = 0; r < rows_per_warp; ++r) {
                const int m = m_base + wid + r * 8;
                if (m < M) {
                    #pragma unroll
                    for (int j = 0; j < TN; ++j) {
                        const float v = warp_reduce_sum<32>(acc[r][j]);
                        if (lane == 0 && col0 + j < N) {
                            D[int64_t(col0 + j) * ldc + m] = v;
                        }
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(W, X, D, M, N, K, stride_w, ldx, ldc);
#endif
}

bool ggml_cuda_mul_mat_f16_regy_sm60(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    if (!nv_opt_q() || !nv_is_130(ggml_cuda_info().devices[ctx.device].cc)) return false;
    const bool is_bf16 = (src0->type == GGML_TYPE_BF16);
    if ((src0->type != GGML_TYPE_F16 && !is_bf16) || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return false;
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) return false;
    const int K = (int) src0->ne[0], M = (int) src0->ne[1], N = (int) src1->ne[1];
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) return false;
    if (!ggml_cuda_is_aligned(src0, 16) || (src0->nb[1] % 16) != 0) return false;

    static const bool opt_small_m = nv_env_enabled("NV_OPT_SMALL_M");
    if (opt_small_m && M >= 1 && M <= 64 && N >= 9 && K >= 256 && (K % 4) == 0 &&
            ggml_cuda_is_aligned(src1, 16) && (src1->nb[1] % 16) == 0) {
        cudaStream_t stream = ctx.stream();
        const int stride_w = (int) (src0->nb[1] / sizeof(uint16_t));
        const int ldx = (int) (src1->nb[1] / sizeof(float));
        const int ldc = (int) (dst->nb[1] / sizeof(float));
        if (M <= 4 && N < 32) {
            if (is_bf16) {
                small_m_gemm_wh_sm60<true, 4, 1, 512><<<N, 256, 0, stream>>>(
                    (const uint16_t *) src0->data, (const float *) src1->data, (float *) dst->data,
                    M, N, K, stride_w, ldx, ldc);
            } else {
                small_m_gemm_wh_sm60<false, 4, 1, 512><<<N, 256, 0, stream>>>(
                    (const uint16_t *) src0->data, (const float *) src1->data, (float *) dst->data,
                    M, N, K, stride_w, ldx, ldc);
            }
        } else {
            constexpr int TN = 4;
            const int n_cta = (N + TN - 1) / TN;
            if (M <= 4) {
                if (is_bf16) {
                    small_m_gemm_wh_sm60<true, 4, TN, 512><<<n_cta, 256, 0, stream>>>(
                        (const uint16_t *) src0->data, (const float *) src1->data, (float *) dst->data,
                        M, N, K, stride_w, ldx, ldc);
                } else {
                    small_m_gemm_wh_sm60<false, 4, TN, 512><<<n_cta, 256, 0, stream>>>(
                        (const uint16_t *) src0->data, (const float *) src1->data, (float *) dst->data,
                        M, N, K, stride_w, ldx, ldc);
                }
            } else {
                if (is_bf16) {
                    small_m_gemm_wh_sm60<true, 24, TN, 512><<<n_cta, 256, 0, stream>>>(
                        (const uint16_t *) src0->data, (const float *) src1->data, (float *) dst->data,
                        M, N, K, stride_w, ldx, ldc);
                } else {
                    small_m_gemm_wh_sm60<false, 24, TN, 512><<<n_cta, 256, 0, stream>>>(
                        (const uint16_t *) src0->data, (const float *) src1->data, (float *) dst->data,
                        M, N, K, stride_w, ldx, ldc);
                }
            }
        }
        CUDA_CHECK(cudaGetLastError());
        return true;
    }

    if (is_bf16) return false;
    if (ggml_prec_get_acc(dst) == GGML_PREC_F32) return false;
    static const bool opt_f16_regy = nv_env_enabled("NV_OPT_F16_REGY");
    if (!opt_f16_regy) return false;

    // Keep existing thin-M BK=16 Stream-K fast path intact (hc_down / router).
    if (M >= 128 && M <= 384 && N >= 256 && N <= 512 && K >= 4096 && (K % 512) == 0) {
        cudaStream_t stream = ctx.stream();
        const int stride_w_h = (int) (src0->nb[1] / sizeof(half));
        const int lds = (int) (src1->nb[1] / sizeof(float));
        const int ldc = (int) (dst->nb[1] / sizeof(float));
        ggml_cuda_pool_alloc<half>  yh_buf(ctx.pool());
        ggml_cuda_pool_alloc<float> yd_buf(ctx.pool());
        const half  * yh_ptr = nullptr;
        const float * yd_ptr = nullptr;
        q_regy_get_or_pack_y(ctx, src1, N, K, lds, /*kc512=*/true, stream, yh_buf, yd_buf, yh_ptr, yd_ptr);
        CUDA_CHECK(cudaMemsetAsync(dst->data, 0, (size_t) N * ldc * sizeof(float), stream));
        f16_gemm_regy_fine_sk_sm60<64, 128, 128, 16, 512, 3><<<168, 128, 0, stream>>>(
            (const half *) src0->data, yh_ptr, yd_ptr, (float *) dst->data,
            M, N, K, stride_w_h, ldc, 168);
        CUDA_CHECK(cudaGetLastError());
        return true;
    }

    static const int min_m        = f16_regy_env_int("NV_OPT_F16_REGY_MIN_M", 65);
    static const int min_n        = f16_regy_env_int("NV_OPT_F16_REGY_MIN_N", 9);
    static const int max_n_env    = f16_regy_env_int("NV_OPT_F16_REGY_MAX_N", 0);
    static const int sk_min_tiles = f16_regy_env_int("NV_OPT_F16_REGY_SK_MIN_TILES", 224);
    static const int force_sk     = f16_regy_env_int("NV_OPT_F16_REGY_FORCE_SK", -1);
    static const int force_kc     = f16_regy_env_int("NV_OPT_F16_REGY_KC", 0);

    const int max_n = (max_n_env > 0) ? max_n_env : ((M < 1024 || K < 512) ? 255 : 128);
    if (M < min_m || N < min_n || N > max_n || (K % 16) != 0) return false;
    // Guard against FP16 accumulator overflow on extreme K/values is handled by K_CHUNK flush;
    // skip unsupported very small K.
    if (K < 64) return false;

    const bool kc512 = (force_kc == 512) ? true : ((force_kc == 256) ? false : ((K % 512) == 0 || (K % 256) != 0));

    cudaStream_t stream = ctx.stream();
    const int stride_w_h = (int) (src0->nb[1] / sizeof(half));
    const int lds = (int) (src1->nb[1] / sizeof(float));
    const int ldc = (int) (dst->nb[1] / sizeof(float));

    ggml_cuda_pool_alloc<half>  yh_buf(ctx.pool());
    ggml_cuda_pool_alloc<float> yd_buf(ctx.pool());
    const half  * yh_ptr = nullptr;
    const float * yd_ptr = nullptr;
    q_regy_get_or_pack_y(ctx, src1, N, K, lds, kc512, stream, yh_buf, yd_buf, yh_ptr, yd_ptr);

    const int tiles_m = (M + 63) / 64;
    auto launch_cfg = [&](auto bm_tag, auto bn_tag, auto thr_tag, auto min_ctas_tag, int sk_ctas, bool use_sk) {
        constexpr int BM = decltype(bm_tag)::value;
        constexpr int BN = decltype(bn_tag)::value;
        constexpr int THR = decltype(thr_tag)::value;
        constexpr int MIN_CTAS = decltype(min_ctas_tag)::value;
        const dim3 grid2d((unsigned int)((M + BM - 1) / BM), (unsigned int)((N + BN - 1) / BN));
        if (use_sk) {
            CUDA_CHECK(cudaMemsetAsync(dst->data, 0, (size_t) N * ldc * sizeof(float), stream));
            if (kc512) {
                f16_gemm_regy_sm60<BM, BN, THR, 16, 512, true, MIN_CTAS><<<sk_ctas, THR, 0, stream>>>(
                    (const half *) src0->data, yh_ptr, yd_ptr, (float *) dst->data,
                    M, N, K, stride_w_h, ldc, sk_ctas);
            } else {
                f16_gemm_regy_sm60<BM, BN, THR, 16, 256, true, MIN_CTAS><<<sk_ctas, THR, 0, stream>>>(
                    (const half *) src0->data, yh_ptr, yd_ptr, (float *) dst->data,
                    M, N, K, stride_w_h, ldc, sk_ctas);
            }
        } else {
            if (kc512) {
                f16_gemm_regy_sm60<BM, BN, THR, 16, 512, false, MIN_CTAS><<<grid2d, THR, 0, stream>>>(
                    (const half *) src0->data, yh_ptr, yd_ptr, (float *) dst->data,
                    M, N, K, stride_w_h, ldc, 0);
            } else {
                f16_gemm_regy_sm60<BM, BN, THR, 16, 256, false, MIN_CTAS><<<grid2d, THR, 0, stream>>>(
                    (const half *) src0->data, yh_ptr, yd_ptr, (float *) dst->data,
                    M, N, K, stride_w_h, ldc, 0);
            }
        }
    };

    if (N <= 32) {
        const bool use_sk = (force_sk == 1) ? true : ((force_sk == 0) ? false : (tiles_m < 168 && K >= 512));
        launch_cfg(std::integral_constant<int,64>{}, std::integral_constant<int,32>{},
                   std::integral_constant<int,64>{}, std::integral_constant<int,6>{}, 336, use_sk);
    } else if (N <= 64) {
        const bool use_sk = (force_sk == 1) ? true : ((force_sk == 0) ? false : (tiles_m < 168 && K >= 512));
        launch_cfg(std::integral_constant<int,64>{}, std::integral_constant<int,64>{},
                   std::integral_constant<int,64>{}, std::integral_constant<int,6>{}, 336, use_sk);
    } else if (N <= 256) {
        const int tiles_128 = tiles_m * ((N + 127) / 128);
        const bool use_sk = (force_sk == 1) ? true : ((force_sk == 0) ? false : (tiles_128 < sk_min_tiles && K >= 512));
        launch_cfg(std::integral_constant<int,64>{}, std::integral_constant<int,128>{},
                   std::integral_constant<int,128>{}, std::integral_constant<int,3>{}, 168, use_sk);
    } else {
        const int tiles_128 = tiles_m * ((N + 127) / 128);
        const bool use_sk = (force_sk == 1) ? true : ((force_sk == 0) ? false : (tiles_128 < sk_min_tiles && K >= 512));
        launch_cfg(std::integral_constant<int,64>{}, std::integral_constant<int,128>{},
                   std::integral_constant<int,128>{}, std::integral_constant<int,3>{}, 168, use_sk);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// ---------------------------------------------------------------------------
// MoE MUL_MAT_ID: Expert-Grouped SMEM-Tiled HFMA2 (Q8_0 / Q4_0 / Q4_K / Q5_K / Q6_K / IQ*)
// Uses mm_ids_helper (tile_spec + ids_dst) to group tokens per expert (BN=16/32)
// and fuses [gate, up] -> GLU in a single pass sharing sY when HAS_GATE=true.
// Double-buffers sW/sY (1 barrier/b32) and caches Q4_K/Q5_K/IQ4_XS super-block headers
// and packed qs/qh words in registers across b32 steps within each 256-elem super-block.
// ---------------------------------------------------------------------------
#if NV130
template <ggml_type TYPE, bool X_PADDED>
struct q_hfma2_sb_cache {
    uint4    hdr;
    float    d_sb, m_sb;
    uint32_t sc0, sc1, sc2;
    uint4    qs_v;
    uint4    qh_v;
    half     d_raw;
    int8_t   q6_sc_raw;
    uint16_t iq4_sh;
    uint32_t iq4_sl;
    uint2    iq4_q2;
    uint32_t iq_aux;
    uint32_t iq_q32;
    uint16_t iq_s16;
    uint8_t  iq_qh8;
    uint8_t  iq_sc8;

    __device__ __forceinline__ void prefetch_w(
            const uint8_t * __restrict__ mat_ptr, int row, int nb01, int n_sb, int b32, int w_h) {
        if constexpr (TYPE == GGML_TYPE_Q4_K) {
            const uint8_t * __restrict__ row_ptr = mat_ptr + int64_t(row) * nb01;
            const int sb      = b32 >> 3;
            const int b_in_sb = b32 & 7;
            const int il      = b_in_sb >> 1;
            const block_q4_K * blk = reinterpret_cast<const block_q4_K *>(row_ptr) + sb;
            if (b_in_sb == 0) {
                hdr = __ldg(reinterpret_cast<const uint4 *>(blk));
            }
            if ((b_in_sb & 1) == 0) {
                qs_v = __ldg(reinterpret_cast<const uint4 *>(blk->qs + 32 * il + w_h * 16));
            }
        } else if constexpr (TYPE == GGML_TYPE_Q5_K) {
            const uint8_t * __restrict__ row_ptr = mat_ptr + int64_t(row) * nb01;
            const int sb      = b32 >> 3;
            const int b_in_sb = b32 & 7;
            const int il      = b_in_sb >> 1;
            const block_q5_K * blk = reinterpret_cast<const block_q5_K *>(row_ptr) + sb;
            if (b_in_sb == 0) {
                hdr  = __ldg(reinterpret_cast<const uint4 *>(blk));
                qh_v = __ldg(reinterpret_cast<const uint4 *>(blk->qh + w_h * 16));
            }
            if ((b_in_sb & 1) == 0) {
                qs_v = __ldg(reinterpret_cast<const uint4 *>(blk->qs + 32 * il + w_h * 16));
            }
        } else if constexpr (TYPE == GGML_TYPE_Q2_0) {
            const uint8_t * __restrict__ row_ptr = mat_ptr + int64_t(row) * nb01;
            const int ib       = b32 >> 1;
            const int iqs_half = b32 & 1;
            const block_q2_0 * blk = reinterpret_cast<const block_q2_0 *>(row_ptr) + ib;
            if (iqs_half == 0) {
                d_raw = __ldg(&blk->d);
            }
            iq_q32 = q_hfma2_load_u32_b2(blk->qs + iqs_half * 8 + w_h * 4);
        } else if constexpr (TYPE == GGML_TYPE_IQ4_XS) {
            const uint8_t * __restrict__ row_ptr = mat_ptr + int64_t(row) * nb01;
            const int sb = b32 >> 3;
            const int ib = b32 & 7;
            const block_iq4_xs * blk = reinterpret_cast<const block_iq4_xs *>(row_ptr) + sb;
            if (ib == 0) {
                d_raw  = __ldg(&blk->d);
                iq4_sh = __ldg(&blk->scales_h);
                iq4_sl = __ldg(reinterpret_cast<const uint32_t *>(blk->scales_l));
            }
            iq4_q2 = __ldg(reinterpret_cast<const uint2 *>(blk->qs + 16 * ib + w_h * 8));
        } else if constexpr (TYPE == GGML_TYPE_IQ4_NL) {
            const uint8_t * __restrict__ row_ptr = mat_ptr + int64_t(row) * nb01;
            const block_iq4_nl * blk = reinterpret_cast<const block_iq4_nl *>(row_ptr) + b32;
            d_raw    = __ldg(&blk->d);
            iq4_q2.x = q_hfma2_load_u32_b2(blk->qs + w_h * 8 + 0);
            iq4_q2.y = q_hfma2_load_u32_b2(blk->qs + w_h * 8 + 4);
        } else if constexpr (TYPE == GGML_TYPE_IQ3_S) {
            const uint8_t * __restrict__ row_ptr = mat_ptr + int64_t(row) * nb01;
            const int sb = b32 >> 3;
            const int ib = b32 & 7;
            const block_iq3_s * blk = reinterpret_cast<const block_iq3_s *>(row_ptr) + sb;
            if (ib == 0) {
                d_raw  = __ldg(&blk->d);
                iq4_sl = q_hfma2_load_u32_b2(blk->scales);
            }
            iq_qh8 = __ldg(&blk->qh[ib]);
            iq_q32 = q_hfma2_load_u32_b2(blk->qs + 8 * ib + w_h * 4);
            iq_s16 = __ldg(reinterpret_cast<const uint16_t *>(blk->signs + 4 * ib + w_h * 2));
        } else if constexpr (TYPE == GGML_TYPE_IQ3_XXS) {
            const uint8_t * __restrict__ row_ptr = mat_ptr + int64_t(row) * nb01;
            const int sb = b32 >> 3;
            const int ib = b32 & 7;
            const block_iq3_xxs * blk = reinterpret_cast<const block_iq3_xxs *>(row_ptr) + sb;
            if (ib == 0) {
                d_raw = __ldg(&blk->d);
            }
            iq_aux = q_hfma2_load_u32_b2(blk->qs + QK_K / 4 + 4 * ib);
            iq_q32 = q_hfma2_load_u32_b2(blk->qs + 8 * ib + w_h * 4);
        } else if constexpr (TYPE == GGML_TYPE_IQ2_S) {
            const uint8_t * __restrict__ row_ptr = mat_ptr + int64_t(row) * nb01;
            const int sb = b32 >> 3;
            const int ib = b32 & 7;
            const block_iq2_s * blk = reinterpret_cast<const block_iq2_s *>(row_ptr) + sb;
            if (ib == 0) {
                d_raw = __ldg(&blk->d);
            }
            iq_sc8 = __ldg(&blk->scales[ib]);
            iq_qh8 = __ldg(&blk->qh[ib]);
            iq_q32 = (uint32_t) __ldg(reinterpret_cast<const uint16_t *>(blk->qs + 4 * ib + w_h * 2));
            iq_s16 = __ldg(reinterpret_cast<const uint16_t *>(blk->qs + QK_K / 8 + 4 * ib + w_h * 2));
        } else if constexpr (TYPE == GGML_TYPE_IQ1_S) {
            const uint8_t * __restrict__ row_ptr = mat_ptr + int64_t(row) * nb01;
            const int sb = b32 >> 3;
            const int ib = b32 & 7;
            const block_iq1_s * blk = reinterpret_cast<const block_iq1_s *>(row_ptr) + sb;
            if (ib == 0) {
                d_raw = __ldg(&blk->d);
            }
            iq_s16 = __ldg(&blk->qh[ib]);
            iq_q32 = (uint32_t) __ldg(reinterpret_cast<const uint16_t *>(blk->qs + 4 * ib + w_h * 2));
        } else if constexpr (TYPE == GGML_TYPE_IQ1_M) {
            const uint8_t * __restrict__ row_ptr = mat_ptr + int64_t(row) * nb01;
            const int sb = b32 >> 3;
            const int ib = b32 & 7;
            const block_iq1_m * blk = reinterpret_cast<const block_iq1_m *>(row_ptr) + sb;
            if (ib == 0) {
                // Single 8-byte aligned LDG.E.CI.64; unpack deferred to dequant_to_smem (no SB5 stall).
                iq4_q2 = __ldg(reinterpret_cast<const uint2 *>(blk->scales));
            }
            iq_qh8 = __ldg(&blk->qh[2 * ib + w_h]);
            iq_q32 = (uint32_t) __ldg(reinterpret_cast<const uint16_t *>(blk->qs + 4 * ib + w_h * 2));
        } else if constexpr (TYPE == GGML_TYPE_IQ2_XXS) {
            const uint8_t * __restrict__ row_ptr = mat_ptr + int64_t(row) * nb01;
            const int sb = b32 >> 3;
            const int ib = b32 & 7;
            const block_iq2_xxs * blk = reinterpret_cast<const block_iq2_xxs *>(row_ptr) + sb;
            if (ib == 0) {
                d_raw = __ldg(&blk->d);
            }
            const uint16_t * q2 = blk->qs + 4 * ib;
            iq_aux = q_hfma2_load_u32_b2(q2 + 2);
            iq_q32 = (uint32_t) __ldg(&q2[w_h]);
        } else if constexpr (TYPE == GGML_TYPE_IQ2_XS) {
            const uint8_t * __restrict__ row_ptr = mat_ptr + int64_t(row) * nb01;
            const int sb = b32 >> 3;
            const int ib = b32 & 7;
            const block_iq2_xs * blk = reinterpret_cast<const block_iq2_xs *>(row_ptr) + sb;
            if (ib == 0) {
                d_raw = __ldg(&blk->d);
            }
            iq_sc8 = __ldg(&blk->scales[ib]);
            iq_q32 = q_hfma2_load_u32_b2(blk->qs + 4 * ib + w_h * 2);
        } else if constexpr (TYPE == GGML_TYPE_Q6_K && X_PADDED) {
            const int sb      = b32 >> 3;
            const int b_in_sb = b32 & 7;
            const int ip      = b_in_sb >> 2;
            const int b_pair  = b_in_sb & 1;
            const int g_blk   = row * n_sb + sb;
            const super_q6_K_x4 * sup = reinterpret_cast<const super_q6_K_x4 *>(mat_ptr) + (g_blk >> 2);
            const int sub = g_blk & 3;
            if (b_in_sb == 0) {
                d_raw = __ldg(&sup->d[sub]);
            }
            if ((b_in_sb & 3) == 0) {
                const uint2 * qhp2 = reinterpret_cast<const uint2 *>(sup->qh[sub] + 32 * ip + w_h * 16);
                const uint2 ha = __ldg(&qhp2[0]);
                const uint2 hb = __ldg(&qhp2[1]);
                qh_v = make_uint4(ha.x, ha.y, hb.x, hb.y);
            }
            const uint2 * qlp2 = reinterpret_cast<const uint2 *>(sup->ql[sub] + 64 * ip + 32 * b_pair + w_h * 16);
            const uint2 la = __ldg(&qlp2[0]);
            const uint2 lb = __ldg(&qlp2[1]);
            qs_v      = make_uint4(la.x, la.y, lb.x, lb.y);
            q6_sc_raw = __ldg(&sup->scales[sub][2 * b_in_sb + w_h]);
        }
    }

    template <typename SWRow = half2 *>
    __device__ __forceinline__ void dequant_to_smem(
            const uint8_t * __restrict__ mat_ptr, int row, int nb01, int n_sb, int b32, int w_h,
            SWRow sW_row,
            const uint32_t * __restrict__ s_lut = nullptr,
            const uint8_t  * __restrict__ s_ksgn = nullptr) {
        if constexpr (TYPE == GGML_TYPE_Q4_K || TYPE == GGML_TYPE_Q5_K) {
            const int b_in_sb = b32 & 7;
            const int il      = b_in_sb >> 1;
            const int is_hi   = b_in_sb & 1;
            if (b_in_sb == 0) {
                half2 dm;
                memcpy(&dm, &hdr.x, sizeof(half2));
                const float2 dmf = __half22float2(dm);
                d_sb = dmf.x;
                m_sb = -dmf.y;
                sc0  = hdr.y;
                sc1  = hdr.z;
                sc2  = hdr.w;
            }
            uint32_t sc_u, mn_u;
            if (b_in_sb < 4) {
                const int sh = b_in_sb << 3;
                sc_u = (sc0 >> sh) & 63u;
                mn_u = (sc1 >> sh) & 63u;
            } else {
                const int sh = (b_in_sb - 4) << 3;
                const uint32_t b_hi = (sc2 >> sh) & 0xFFu;
                sc_u = (b_hi & 0xFu) | (((sc0 >> (sh + 6)) & 3u) << 4);
                mn_u = (b_hi >> 4)   | (((sc1 >> (sh + 6)) & 3u) << 4);
            }
            const half2 h_d     = __float2half2_rn(d_sb * (float) sc_u);
            const half2 h_m     = __float2half2_rn(m_sb * (float) mn_u);
            const half2 h_m1024 = make_half2(-1024.0f, -1024.0f);

            const uint32_t q_arr[4] = { qs_v.x, qs_v.y, qs_v.z, qs_v.w };
            if constexpr (TYPE == GGML_TYPE_Q4_K) {
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const uint32_t qs = is_hi ? (q_arr[k] >> 4) : q_arr[k];
                    const half2 a = q_hfma2_u16_bias1024_to_h2( qs       & 0x000F000Fu, h_m1024);
                    const half2 b = q_hfma2_u16_bias1024_to_h2((qs >> 8) & 0x000F000Fu, h_m1024);
                    sW_row[w_h * 8 + k * 2 + 0] = __hfma2(a, h_d, h_m);
                    sW_row[w_h * 8 + k * 2 + 1] = __hfma2(b, h_d, h_m);
                }
            } else {
                const uint32_t h_arr[4] = { qh_v.x, qh_v.y, qh_v.z, qh_v.w };
                const int h_shift = il * 2;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const uint32_t ql = q_arr[k];
                    const uint32_t h  = h_arr[k] >> h_shift;
                    uint32_t ba, bb;
                    if (is_hi) {
                        ba = ((ql >> 4)  & 0x000F000Fu) | ((h << 3) & 0x00100010u);
                        bb = ((ql >> 12) & 0x000F000Fu) | ((h >> 5) & 0x00100010u);
                    } else {
                        ba = ( ql        & 0x000F000Fu) | ((h << 4) & 0x00100010u);
                        bb = ((ql >> 8)  & 0x000F000Fu) | ((h >> 4) & 0x00100010u);
                    }
                    const half2 a = q_hfma2_u16_bias1024_to_h2(ba, h_m1024);
                    const half2 b = q_hfma2_u16_bias1024_to_h2(bb, h_m1024);
                    sW_row[w_h * 8 + k * 2 + 0] = __hfma2(a, h_d, h_m);
                    sW_row[w_h * 8 + k * 2 + 1] = __hfma2(b, h_d, h_m);
                }
            }
        } else if constexpr (TYPE == GGML_TYPE_Q2_0) {
            const half2 h_dw    = __half2half2(d_raw);
            const half2 h_m1025 = make_half2(-1025.0f, -1025.0f);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t b = (iq_q32 >> (k * 8)) & 0xFFu;
                const uint32_t ev_bits = (b & 3u) | (((b >> 4) & 3u) << 16);
                const uint32_t od_bits = ((b >> 2) & 3u) | (((b >> 6) & 3u) << 16);
                const half2 ev = q_hfma2_u16_bias1024_to_h2(ev_bits, h_m1025);
                const half2 od = q_hfma2_u16_bias1024_to_h2(od_bits, h_m1025);
                sW_row[w_h * 8 + k * 2 + 0] = __hmul2(ev, h_dw);
                sW_row[w_h * 8 + k * 2 + 1] = __hmul2(od, h_dw);
            }
        } else if constexpr (TYPE == GGML_TYPE_IQ4_XS || TYPE == GGML_TYPE_IQ4_NL) {
            half2 h_dw;
            if constexpr (TYPE == GGML_TYPE_IQ4_NL) {
                h_dw = __half2half2(d_raw);
            } else {
                const int ib = b32 & 7;
                if (ib == 0) {
                    d_sb = __half2float(d_raw);
                }
                const int sc = (int) ((((iq4_sl >> (4 * ib)) & 0xFu) | (((iq4_sh >> (2 * ib)) & 3u) << 4))) - 32;
                h_dw = __float2half2_rn(d_sb * (float) sc);
            }
            const half2 h_m1152 = make_half2(-1152.0f, -1152.0f);
            const uint32_t q4[2] = { iq4_q2.x, iq4_q2.y };
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                const uint2 v  = q_hfma2_iq4nl_lut_u32(q4[k]);
                const half2 le = q_hfma2_u16_bias1024_to_h2( v.x       & 0x00FF00FFu, h_m1152);
                const half2 lo = q_hfma2_u16_bias1024_to_h2((v.x >> 8) & 0x00FF00FFu, h_m1152);
                const half2 he = q_hfma2_u16_bias1024_to_h2( v.y       & 0x00FF00FFu, h_m1152);
                const half2 ho = q_hfma2_u16_bias1024_to_h2((v.y >> 8) & 0x00FF00FFu, h_m1152);
                sW_row[0 + w_h * 4 + k * 2 + 0] = __hmul2(le, h_dw);
                sW_row[0 + w_h * 4 + k * 2 + 1] = __hmul2(lo, h_dw);
                sW_row[8 + w_h * 4 + k * 2 + 0] = __hmul2(he, h_dw);
                sW_row[8 + w_h * 4 + k * 2 + 1] = __hmul2(ho, h_dw);
            }
        } else if constexpr (TYPE == GGML_TYPE_IQ3_S) {
            const int ib = b32 & 7;
            if (ib == 0) {
                d_sb = __half2float(d_raw);
            }
            const int ls = 1 + 2 * (int) ((iq4_sl >> (4 * ib)) & 0xFu);
            const half2 h_dw    = __float2half2_rn(d_sb * (float) ls);
            const half2 h_m1152 = make_half2(-1152.0f, -1152.0f);
            const int qh = (int) iq_qh8;
            // Direct __shared__ LDS.U.32 (eliminates generic 64-bit LD.E + null-check + MEMBAR.CTA).
            const uint32_t * lut = s_lut;
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                const int il = w_h * 2 + t;
                const uint32_t q0 = (iq_q32 >> (16 * t)) & 0xFFu;
                const uint32_t q1 = (iq_q32 >> (16 * t + 8)) & 0xFFu;
                const uint32_t g0 = lut[q0 | ((qh << (8 - 2 * il)) & 256)];
                const uint32_t g1 = lut[q1 | ((qh << (7 - 2 * il)) & 256)];
                const uint8_t sbyte = (uint8_t) ((iq_s16 >> (8 * t)) & 0xFFu);
                const int signs0 = __vcmpne4(((sbyte & 0x03) << 7) | ((sbyte & 0x0C) << 21), 0);
                const int signs1 = __vcmpne4(((sbyte & 0x30) << 3) | ((sbyte & 0xC0) << 17), 0);
                const uint32_t u0 = static_cast<uint32_t>(__vsub4(static_cast<int>(g0) ^ signs0, signs0)) ^ 0x80808080u;
                const uint32_t u1 = static_cast<uint32_t>(__vsub4(static_cast<int>(g1) ^ signs1, signs1)) ^ 0x80808080u;
                sW_row[w_h * 8 + (t * 2 + 0) * 2 + 0] = __hmul2(q_hfma2_u16_bias1024_to_h2( u0       & 0x00FF00FFu, h_m1152), h_dw);
                sW_row[w_h * 8 + (t * 2 + 0) * 2 + 1] = __hmul2(q_hfma2_u16_bias1024_to_h2((u0 >> 8) & 0x00FF00FFu, h_m1152), h_dw);
                sW_row[w_h * 8 + (t * 2 + 1) * 2 + 0] = __hmul2(q_hfma2_u16_bias1024_to_h2( u1       & 0x00FF00FFu, h_m1152), h_dw);
                sW_row[w_h * 8 + (t * 2 + 1) * 2 + 1] = __hmul2(q_hfma2_u16_bias1024_to_h2((u1 >> 8) & 0x00FF00FFu, h_m1152), h_dw);
            }
        } else if constexpr (TYPE == GGML_TYPE_IQ3_XXS) {
            const int ib = b32 & 7;
            if (ib == 0) {
                d_sb = __half2float(d_raw);
            }
            const float d = d_sb * (0.5f + (float) (iq_aux >> 28)) * 0.5f;
            const half2 h_dw    = __float2half2_rn(d);
            const half2 h_m1152 = make_half2(-1152.0f, -1152.0f);
            const uint32_t * lut = s_lut;
            const uint8_t  * ks  = s_ksgn;
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                const int il = w_h * 2 + t;
                const uint32_t g0 = lut[(iq_q32 >> (16 * t)) & 0xFFu];
                const uint32_t g1 = lut[(iq_q32 >> (16 * t + 8)) & 0xFFu];
                const uint8_t sbyte = ks[(iq_aux >> (7 * il)) & 127];
                const int signs0 = __vcmpne4(((sbyte & 0x03) << 7) | ((sbyte & 0x0C) << 21), 0);
                const int signs1 = __vcmpne4(((sbyte & 0x30) << 3) | ((sbyte & 0xC0) << 17), 0);
                const uint32_t u0 = static_cast<uint32_t>(__vsub4(static_cast<int>(g0) ^ signs0, signs0)) ^ 0x80808080u;
                const uint32_t u1 = static_cast<uint32_t>(__vsub4(static_cast<int>(g1) ^ signs1, signs1)) ^ 0x80808080u;
                sW_row[w_h * 8 + (t * 2 + 0) * 2 + 0] = __hmul2(q_hfma2_u16_bias1024_to_h2( u0       & 0x00FF00FFu, h_m1152), h_dw);
                sW_row[w_h * 8 + (t * 2 + 0) * 2 + 1] = __hmul2(q_hfma2_u16_bias1024_to_h2((u0 >> 8) & 0x00FF00FFu, h_m1152), h_dw);
                sW_row[w_h * 8 + (t * 2 + 1) * 2 + 0] = __hmul2(q_hfma2_u16_bias1024_to_h2( u1       & 0x00FF00FFu, h_m1152), h_dw);
                sW_row[w_h * 8 + (t * 2 + 1) * 2 + 1] = __hmul2(q_hfma2_u16_bias1024_to_h2((u1 >> 8) & 0x00FF00FFu, h_m1152), h_dw);
            }
        } else if constexpr (TYPE == GGML_TYPE_IQ2_S) {
            const int ib = b32 & 7;
            if (ib == 0) {
                d_sb = __half2float(d_raw);
            }
            const float d = d_sb * (0.5f + (float) ((iq_sc8 >> (4 * w_h)) & 0xF)) * 0.25f;
            const half2 h_dw    = __float2half2_rn(d);
            const half2 h_m1152 = make_half2(-1152.0f, -1152.0f);
            const int qh = (int) iq_qh8;
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                const int il = w_h * 2 + t;
                const uint8_t qbyte = (uint8_t) ((iq_q32 >> (8 * t)) & 0xFFu);
                const uint8_t sbyte = (uint8_t) ((iq_s16 >> (8 * t)) & 0xFFu);
                const uint64_t g64  = iq2s_grid[qbyte | ((qh << (8 - 2 * il)) & 0x300)];
                const int signs0 = __vcmpne4(((sbyte & 0x03) << 7) | ((sbyte & 0x0C) << 21), 0);
                const int signs1 = __vcmpne4(((sbyte & 0x30) << 3) | ((sbyte & 0xC0) << 17), 0);
                const uint32_t u0 = static_cast<uint32_t>(__vsub4(static_cast<int>(static_cast<uint32_t>(g64)) ^ signs0, signs0)) ^ 0x80808080u;
                const uint32_t u1 = static_cast<uint32_t>(__vsub4(static_cast<int>(static_cast<uint32_t>(g64 >> 32)) ^ signs1, signs1)) ^ 0x80808080u;
                sW_row[w_h * 8 + (t * 2 + 0) * 2 + 0] = __hmul2(q_hfma2_u16_bias1024_to_h2( u0       & 0x00FF00FFu, h_m1152), h_dw);
                sW_row[w_h * 8 + (t * 2 + 0) * 2 + 1] = __hmul2(q_hfma2_u16_bias1024_to_h2((u0 >> 8) & 0x00FF00FFu, h_m1152), h_dw);
                sW_row[w_h * 8 + (t * 2 + 1) * 2 + 0] = __hmul2(q_hfma2_u16_bias1024_to_h2( u1       & 0x00FF00FFu, h_m1152), h_dw);
                sW_row[w_h * 8 + (t * 2 + 1) * 2 + 1] = __hmul2(q_hfma2_u16_bias1024_to_h2((u1 >> 8) & 0x00FF00FFu, h_m1152), h_dw);
            }
        } else if constexpr (TYPE == GGML_TYPE_IQ1_S) {
            const int ib = b32 & 7;
            if (ib == 0) {
                d_sb = __half2float(d_raw);
            }
            const uint16_t qh = iq_s16;
            const float d     = d_sb * (float) (2 * ((qh >> 12) & 7) + 1);
            const float delta = (qh & 0x8000) ? (-1.0f - IQ1S_DELTA) : (-1.0f + IQ1S_DELTA);
            const half2 h_m1024 = make_half2(-1024.0f, -1024.0f);
            const half2 h_dw    = __float2half2_rn(d);
            const half2 h_off   = __float2half2_rn(d * delta);
            const uint32_t * lut = s_lut;
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                const int il = w_h * 2 + t;
                const uint32_t q_lo = (iq_q32 >> (8 * t)) & 0xFFu;
                const uint32_t g    = lut[q_lo | (((qh >> (3 * il)) & 7) << 8)];
                const uint32_t u0   =  g       & 0x0F0F0F0Fu;
                const uint32_t u1   = (g >> 4) & 0x0F0F0F0Fu;
                sW_row[w_h * 8 + (t * 2 + 0) * 2 + 0] = __hfma2(q_hfma2_u16_bias1024_to_h2( u0       & 0x00FF00FFu, h_m1024), h_dw, h_off);
                sW_row[w_h * 8 + (t * 2 + 0) * 2 + 1] = __hfma2(q_hfma2_u16_bias1024_to_h2((u0 >> 8) & 0x00FF00FFu, h_m1024), h_dw, h_off);
                sW_row[w_h * 8 + (t * 2 + 1) * 2 + 0] = __hfma2(q_hfma2_u16_bias1024_to_h2( u1       & 0x00FF00FFu, h_m1024), h_dw, h_off);
                sW_row[w_h * 8 + (t * 2 + 1) * 2 + 1] = __hfma2(q_hfma2_u16_bias1024_to_h2((u1 >> 8) & 0x00FF00FFu, h_m1024), h_dw, h_off);
            }
        } else if constexpr (TYPE == GGML_TYPE_IQ1_M) {
            const int ib = b32 & 7;
            if (ib == 0) {
                iq1m_scale_t scale;
                scale.u16 = (uint16_t)(((iq4_q2.x >> 12) & 0x000Fu) |
                                       ((iq4_q2.x >> 24) & 0x00F0u) |
                                       ((iq4_q2.y >>  4) & 0x0F00u) |
                                       ((iq4_q2.y >> 16) & 0xF000u));
                d_sb = __half2float(scale.f16);
            }
            const uint32_t sc_word = (ib & 4) ? iq4_q2.y : iq4_q2.x;
            const uint32_t sc16    = (ib & 2) ? (sc_word >> 16) : sc_word;
            const int ib16 = 2 * ib + w_h;
            const float d = d_sb * (float) (2 * ((sc16 >> (3 * (ib16 & 3))) & 0x7u) + 1);
            const half2 h_m1024 = make_half2(-1024.0f, -1024.0f);
            const half2 h_dw    = __float2half2_rn(d);
            const uint32_t qhb  = (uint32_t) iq_qh8;
            const uint32_t * lut = s_lut;
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                const int sh = 4 * t;
                const float delta = (qhb & (0x08u << sh)) ? (-1.0f - IQ1M_DELTA) : (-1.0f + IQ1M_DELTA);
                const half2 h_off = __float2half2_rn(d * delta);
                const uint32_t q_lo = (iq_q32 >> (8 * t)) & 0xFFu;
                const uint32_t g    = lut[q_lo | (((qhb >> sh) & 7u) << 8)];
                const uint32_t u0   =  g       & 0x0F0F0F0Fu;
                const uint32_t u1   = (g >> 4) & 0x0F0F0F0Fu;
                sW_row[w_h * 8 + (t * 2 + 0) * 2 + 0] = __hfma2(q_hfma2_u16_bias1024_to_h2( u0       & 0x00FF00FFu, h_m1024), h_dw, h_off);
                sW_row[w_h * 8 + (t * 2 + 0) * 2 + 1] = __hfma2(q_hfma2_u16_bias1024_to_h2((u0 >> 8) & 0x00FF00FFu, h_m1024), h_dw, h_off);
                sW_row[w_h * 8 + (t * 2 + 1) * 2 + 0] = __hfma2(q_hfma2_u16_bias1024_to_h2( u1       & 0x00FF00FFu, h_m1024), h_dw, h_off);
                sW_row[w_h * 8 + (t * 2 + 1) * 2 + 1] = __hfma2(q_hfma2_u16_bias1024_to_h2((u1 >> 8) & 0x00FF00FFu, h_m1024), h_dw, h_off);
            }
        } else if constexpr (TYPE == GGML_TYPE_IQ2_XXS) {
            const int ib = b32 & 7;
            if (ib == 0) {
                d_sb = __half2float(d_raw);
            }
            const float d = d_sb * (0.5f + (float) (iq_aux >> 28)) * 0.25f;
            const half2 h_dw    = __float2half2_rn(d);
            const half2 h_m1152 = make_half2(-1152.0f, -1152.0f);
            const uint64_t * lut = reinterpret_cast<const uint64_t *>(s_lut);
            const uint8_t  * ks  = s_ksgn;
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                const int il = w_h * 2 + t;
                const uint64_t g64  = lut[(iq_q32 >> (8 * t)) & 0xFFu];
                const uint8_t sbyte = ks[(iq_aux >> (7 * il)) & 127u];
                const int signs0 = __vcmpne4(((sbyte & 0x03) << 7) | ((sbyte & 0x0C) << 21), 0);
                const int signs1 = __vcmpne4(((sbyte & 0x30) << 3) | ((sbyte & 0xC0) << 17), 0);
                const uint32_t u0 = static_cast<uint32_t>(__vsub4(static_cast<int>(static_cast<uint32_t>(g64)) ^ signs0, signs0)) ^ 0x80808080u;
                const uint32_t u1 = static_cast<uint32_t>(__vsub4(static_cast<int>(static_cast<uint32_t>(g64 >> 32)) ^ signs1, signs1)) ^ 0x80808080u;
                sW_row[w_h * 8 + (t * 2 + 0) * 2 + 0] = __hmul2(q_hfma2_u16_bias1024_to_h2( u0       & 0x00FF00FFu, h_m1152), h_dw);
                sW_row[w_h * 8 + (t * 2 + 0) * 2 + 1] = __hmul2(q_hfma2_u16_bias1024_to_h2((u0 >> 8) & 0x00FF00FFu, h_m1152), h_dw);
                sW_row[w_h * 8 + (t * 2 + 1) * 2 + 0] = __hmul2(q_hfma2_u16_bias1024_to_h2( u1       & 0x00FF00FFu, h_m1152), h_dw);
                sW_row[w_h * 8 + (t * 2 + 1) * 2 + 1] = __hmul2(q_hfma2_u16_bias1024_to_h2((u1 >> 8) & 0x00FF00FFu, h_m1152), h_dw);
            }
        } else if constexpr (TYPE == GGML_TYPE_IQ2_XS) {
            const int ib = b32 & 7;
            if (ib == 0) {
                d_sb = __half2float(d_raw);
            }
            const float d = d_sb * (0.5f + (float) ((iq_sc8 >> (4 * w_h)) & 0xF)) * 0.25f;
            const half2 h_dw    = __float2half2_rn(d);
            const half2 h_m1152 = make_half2(-1152.0f, -1152.0f);
            const uint64_t * lut = reinterpret_cast<const uint64_t *>(s_lut);
            const uint8_t  * ks  = s_ksgn;
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                const uint32_t qw   = (iq_q32 >> (16 * t)) & 0xFFFFu;
                const uint64_t g64  = lut[qw & 511u];
                const uint8_t sbyte = ks[qw >> 9];
                const int signs0 = __vcmpne4(((sbyte & 0x03) << 7) | ((sbyte & 0x0C) << 21), 0);
                const int signs1 = __vcmpne4(((sbyte & 0x30) << 3) | ((sbyte & 0xC0) << 17), 0);
                const uint32_t u0 = static_cast<uint32_t>(__vsub4(static_cast<int>(static_cast<uint32_t>(g64)) ^ signs0, signs0)) ^ 0x80808080u;
                const uint32_t u1 = static_cast<uint32_t>(__vsub4(static_cast<int>(static_cast<uint32_t>(g64 >> 32)) ^ signs1, signs1)) ^ 0x80808080u;
                sW_row[w_h * 8 + (t * 2 + 0) * 2 + 0] = __hmul2(q_hfma2_u16_bias1024_to_h2( u0       & 0x00FF00FFu, h_m1152), h_dw);
                sW_row[w_h * 8 + (t * 2 + 0) * 2 + 1] = __hmul2(q_hfma2_u16_bias1024_to_h2((u0 >> 8) & 0x00FF00FFu, h_m1152), h_dw);
                sW_row[w_h * 8 + (t * 2 + 1) * 2 + 0] = __hmul2(q_hfma2_u16_bias1024_to_h2( u1       & 0x00FF00FFu, h_m1152), h_dw);
                sW_row[w_h * 8 + (t * 2 + 1) * 2 + 1] = __hmul2(q_hfma2_u16_bias1024_to_h2((u1 >> 8) & 0x00FF00FFu, h_m1152), h_dw);
            }
        } else if constexpr (TYPE == GGML_TYPE_Q6_K && X_PADDED) {
            const int b_in_sb = b32 & 7;
            const int b_pair  = b_in_sb & 1;
            const int is_hi   = (b_in_sb >> 1) & 1;
            const int nib_sh  = is_hi * 4;
            const int qh_sh   = 2 * b_pair + is_hi * 4;
            if (b_in_sb == 0) {
                d_sb = __half2float(d_raw);
            }
            const half2 h_sc    = __float2half2_rn(d_sb * (float) q6_sc_raw);
            const half2 h_m1056 = make_half2(-1056.0f, -1056.0f);
            const uint32_t ql[4] = { qs_v.x, qs_v.y, qs_v.z, qs_v.w };
            const uint32_t qh[4] = { qh_v.x, qh_v.y, qh_v.z, qh_v.w };
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t q6 = ((ql[k] >> nib_sh) & 0x0F0F0F0Fu) | (((qh[k] >> qh_sh) << 4) & 0x30303030u);
                const half2 ev = q_hfma2_u16_bias1024_to_h2( q6       & 0x003F003Fu, h_m1056);
                const half2 od = q_hfma2_u16_bias1024_to_h2((q6 >> 8) & 0x003F003Fu, h_m1056);
                sW_row[w_h * 8 + k * 2 + 0] = __hmul2(ev, h_sc);
                sW_row[w_h * 8 + k * 2 + 1] = __hmul2(od, h_sc);
            }
        } else {
            q_hfma2_load_tile_w<TYPE, X_PADDED>(mat_ptr, row, nb01, n_sb, b32, w_h, sW_row, s_lut, s_ksgn);
        }
    }
};

struct q_regy_sw_row_sm60 {
    half (*sW_st)[72];
    int w_r;
    struct Elem {
        half (*sW_st)[72];
        int w_r;
        int idx;
        __device__ __forceinline__ void operator=(half2 v) const {
            const int p   = idx >> 1;
            const int odd = idx & 1;
            const half * hp = reinterpret_cast<const half *>(&v);
            sW_st[p * 4 + odd + 0][w_r] = hp[0];
            sW_st[p * 4 + odd + 2][w_r] = hp[1];
        }
    };
    __device__ __forceinline__ Elem operator[](int idx) const {
        return Elem{sW_st, w_r, idx};
    }
};
#endif

// ---------------------------------------------------------------------------
// Exp/17 sm_60 Unified Dense Reg-Y + .H0_H0/.H1_H1 (0 PRMT) + Stream-K (N=65..256)
// Covers all remaining 9 quant formats: Q4_0, Q5_K, Q6_K, IQ4_NL, IQ4_XS, IQ3_XXS, IQ3_S, IQ2_S, Q2_0
// ---------------------------------------------------------------------------
template <ggml_type TYPE, bool X_PADDED, int K_CHUNK, bool STREAM_K, bool FUSE_GATE>
__launch_bounds__(128, (TYPE == GGML_TYPE_Q5_K) ? 2 : 3)
static __global__ void q_dense_regy_all_sm60(
        const uint8_t * __restrict__ W,
        const half    * __restrict__ Yh,
        const float   * __restrict__ Yd,
        float         * __restrict__ D,
        const float   * __restrict__ gate_tmp,
        int M, int N, int K, int nb01, int ldc, int n_ctas,
        ggml_glu_op glu_op, float glu_limit) {
#if NV130
    constexpr int BM = 64, BN = 128, THR = 128, BK = 32;
    constexpr int TPC = K_CHUNK / BK;
    constexpr int NW = THR >> 5, WARP_N = BN / NW, TN = WARP_N / 4, TN2 = TN / 2;
    constexpr int PAIRS = WARP_N / 2, K_GRPS = 32 / PAIRS, K_PER_LANE = BK / K_GRPS;
    constexpr int SW_STRIDE = BM + 8;

    __shared__ alignas(16) half sW[2][BK][SW_STRIDE];
    __shared__ alignas(16) uint32_t s_iq_lut[(TYPE == GGML_TYPE_IQ1_S || TYPE == GGML_TYPE_IQ1_M) ? 2048 : ((TYPE == GGML_TYPE_IQ2_XS) ? 1024 : ((TYPE == GGML_TYPE_IQ3_S || TYPE == GGML_TYPE_IQ2_XXS) ? 512 : ((TYPE == GGML_TYPE_IQ3_XXS) ? 256 : 1)))];
    __shared__ uint8_t s_iq_ksgn[(TYPE == GGML_TYPE_IQ3_XXS || TYPE == GGML_TYPE_IQ2_XXS || TYPE == GGML_TYPE_IQ2_XS) ? 128 : 1];

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, lm = lane & 7, ln = lane >> 3;
    const uint32_t * s_lut  = nullptr;
    const uint8_t  * s_ksgn = nullptr;
    if constexpr (TYPE == GGML_TYPE_IQ1_S || TYPE == GGML_TYPE_IQ1_M) {
        #pragma unroll
        for (int i = tid; i < 512; i += 128) {
            reinterpret_cast<uint4 *>(s_iq_lut)[i] = __ldg(&reinterpret_cast<const uint4 *>(iq1s_grid_gpu)[i]);
        }
        s_lut = s_iq_lut;
        __syncthreads();
    } else if constexpr (TYPE == GGML_TYPE_IQ2_XS) {
        #pragma unroll
        for (int i = tid; i < 256; i += 128) {
            reinterpret_cast<uint4 *>(s_iq_lut)[i] = __ldg(&reinterpret_cast<const uint4 *>(iq2xs_grid)[i]);
        }
        s_iq_ksgn[tid] = __ldg(&ksigns_iq2xs[tid]);
        s_lut  = s_iq_lut;
        s_ksgn = s_iq_ksgn;
        __syncthreads();
    } else if constexpr (TYPE == GGML_TYPE_IQ2_XXS) {
        reinterpret_cast<uint4 *>(s_iq_lut)[tid] = __ldg(&reinterpret_cast<const uint4 *>(iq2xxs_grid)[tid]);
        s_iq_ksgn[tid] = __ldg(&ksigns_iq2xs[tid]);
        s_lut  = s_iq_lut;
        s_ksgn = s_iq_ksgn;
        __syncthreads();
    } else if constexpr (TYPE == GGML_TYPE_IQ3_S) {
        reinterpret_cast<uint4 *>(s_iq_lut)[tid] = __ldg(&reinterpret_cast<const uint4 *>(iq3s_grid)[tid]);
        s_lut = s_iq_lut;
        __syncthreads();
    } else if constexpr (TYPE == GGML_TYPE_IQ3_XXS) {
        if (tid < 64) {
            reinterpret_cast<uint4 *>(s_iq_lut)[tid] = __ldg(&reinterpret_cast<const uint4 *>(iq3xxs_grid)[tid]);
        }
        s_iq_ksgn[tid] = __ldg(&ksigns_iq2xs[tid]);
        s_lut  = s_iq_lut;
        s_ksgn = s_iq_ksgn;
        __syncthreads();
    }

    const int tm_base = lm * 8, tn_base = wid * WARP_N + ln * TN;
    const int w_r = tid >> 1, w_h = tid & 1;
    const int y_pair = lane & (PAIRS - 1), y_kgrp = lane / PAIRS;
    const int y_col0 = wid * WARP_N + y_pair * 2, y_k0 = y_kgrp * K_PER_LANE;

    const int tiles_m = (M + BM - 1) / BM, tiles_n = (N + BN - 1) / BN;
    const int n_chunks = K / K_CHUNK, n_sb = K >> 8;
    const int total_work = tiles_m * tiles_n * n_chunks;
    int w_start, w_end;
    if constexpr (STREAM_K) {
        w_start = (int)(((int64_t)total_work * (int)blockIdx.x) / n_ctas);
        w_end   = (int)(((int64_t)total_work * ((int)blockIdx.x + 1)) / n_ctas);
    } else {
        constexpr int GROUP_M = 8;
        const int linear = blockIdx.y * gridDim.x + blockIdx.x;
        const int num_in_grp = GROUP_M * gridDim.y;
        const int grp_id = linear / num_in_grp, first_m = grp_id * GROUP_M;
        const int grp_sz = min((int)gridDim.x - first_m, GROUP_M), rem = linear % num_in_grp;
        const int tile_id = (rem / grp_sz) * tiles_m + (first_m + (rem % grp_sz));
        w_start = tile_id * n_chunks;
        w_end   = w_start + n_chunks;
    }

    int cur_w = w_start;
    while (cur_w < w_end) {
        const int tile_id  = cur_w / n_chunks;
        const int kc_start = cur_w - tile_id * n_chunks;
        const int kc_end   = min(w_end, (tile_id + 1) * n_chunks) - tile_id * n_chunks;
        const bool is_full = (!STREAM_K) || (kc_start == 0 && kc_end == n_chunks);
        const int blk_m = (tile_id % tiles_m) * BM, blk_n = (tile_id / tiles_m) * BN;

        const bool w_valid = (blk_m + w_r < M);
        const half * Yp0 = (blk_n + y_col0 + 0 < N) ? (Yh + int64_t(blk_n + y_col0 + 0) * K + y_k0) : nullptr;
        const half * Yp1 = (blk_n + y_col0 + 1 < N) ? (Yh + int64_t(blk_n + y_col0 + 1) * K + y_k0) : nullptr;

        uint32_t h_acc[4][TN]; float f_acc[8][TN];
        #pragma unroll
        for (int i = 0; i < 4; ++i) for (int j = 0; j < TN; ++j) h_acc[i][j] = 0u;
        #pragma unroll
        for (int i = 0; i < 8; ++i) for (int j = 0; j < TN; ++j) f_acc[i][j] = 0.0f;

        q_hfma2_sb_cache<TYPE, X_PADDED> w_cache;
        uint32_t y_reg[K_PER_LANE];

        auto load_y = [&](int kt) {
            const int koff = kt * BK;
            uint4 r0a = Yp0 ? __ldg(reinterpret_cast<const uint4 *>(Yp0 + koff + 0)) : make_uint4(0,0,0,0);
            uint4 r0b = Yp0 ? __ldg(reinterpret_cast<const uint4 *>(Yp0 + koff + 8)) : make_uint4(0,0,0,0);
            uint4 r1a = Yp1 ? __ldg(reinterpret_cast<const uint4 *>(Yp1 + koff + 0)) : make_uint4(0,0,0,0);
            uint4 r1b = Yp1 ? __ldg(reinterpret_cast<const uint4 *>(Yp1 + koff + 8)) : make_uint4(0,0,0,0);
            const uint32_t a[8] = {r0a.x, r0a.y, r0a.z, r0a.w, r0b.x, r0b.y, r0b.z, r0b.w};
            const uint32_t b[8] = {r1a.x, r1a.y, r1a.z, r1a.w, r1b.x, r1b.y, r1b.z, r1b.w};
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                y_reg[t*2+0] = __byte_perm(a[t], b[t], 0x5410);
                y_reg[t*2+1] = __byte_perm(a[t], b[t], 0x7632);
            }
        };
        auto store_w = [&](int st, int kt) {
            if (w_valid) {
                w_cache.dequant_to_smem(W, blk_m + w_r, nb01, n_sb, kt, w_h, q_regy_sw_row_sm60{sW[st], w_r}, s_lut, s_ksgn);
            } else {
                const half z = __float2half(0.0f);
                #pragma unroll
                for (int k = 0; k < 16; ++k) sW[st][w_h * 16 + k][w_r] = z;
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
                    for (int i = 0; i < 4; ++i) q4k_hfma2_h0h1(h_acc[i][p*2+0], h_acc[i][p*2+1], wv[i], yp);
                }
            }
        };

        for (int kc = kc_start; kc < kc_end; ++kc) {
            const int kt0 = kc * TPC;
            if (w_valid) w_cache.prefetch_w(W, blk_m + w_r, nb01, n_sb, kt0, w_h);
            store_w(0, kt0);
            load_y(kt0);
            __syncthreads();
            for (int ti = 0; ti < TPC; ++ti) {
                const int st = ti & 1, nst = st ^ 1;
                if (ti + 1 < TPC && w_valid) w_cache.prefetch_w(W, blk_m + w_r, nb01, n_sb, kt0 + ti + 1, w_h);
                comp(st);
                if (ti + 1 < TPC) {
                    store_w(nst, kt0 + ti + 1);
                    load_y(kt0 + ti + 1);
                    __syncthreads();
                }
            }
            #pragma unroll
            for (int j = 0; j < TN; ++j) {
                const int col = blk_n + tn_base + j;
                const float sc = (col < N) ? __ldg(&Yd[col * n_chunks + kc]) : 0.0f;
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
                            val = q_hfma2_apply_glu(val, gate_tmp[int64_t(col) * M + row], glu_op, glu_limit);
                        }
                        if (is_full) D[int64_t(col) * ldc + row] = val;
                        else atomicAdd(&D[int64_t(col) * ldc + row], val);
                    }
                }
            }
        }
        cur_w = (tile_id + 1) * n_chunks;
        if constexpr (STREAM_K) {
            if (cur_w < w_end) __syncthreads();
        }
    }
#else
    GGML_UNUSED_VARS(W, Yh, Yd, D, gate_tmp, M, N, K, nb01, ldc, n_ctas, glu_op, glu_limit);
#endif
}

template <ggml_type TYPE, bool CAN_PAD>
static bool q_try_dense_regy_all_sm60(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const ggml_tensor * gate, ggml_glu_op glu_op, float glu_limit,
        const void * w_ptr, const void * g_ptr, bool x_padded) {
    const int M = (int) src0->ne[1], N = (int) src1->ne[1], K = (int) src0->ne[0];
    const int min_regy_n = (nv_opt_regy_force_ch() == 0) ? 16 : (nv130_autotune::enabled() ? nv_opt_regy_min_n() : std::max<int>(65, nv_opt_regy_min_n()));
    if (N < min_regy_n || N > nv_opt_regy_max_n() || (K % 256) != 0) return false;
    cudaStream_t stream = ctx.stream();
    const int lds = (int) (src1->nb[1] / sizeof(float));
    const int ldc = (int) (dst->nb[1] / sizeof(float));
    const bool kc512 = (K % 512 == 0);
    const int tiles_64x128 = ((M + 63) / 64) * ((N + 127) / 128);
    const bool use_sk_128  = (N <= 256) || (tiles_64x128 < nv_opt_regy_sk_min_tiles());

    ggml_cuda_pool_alloc<half>  yh_buf(ctx.pool());
    ggml_cuda_pool_alloc<float> yd_buf(ctx.pool());
    const half  * yh_ptr = nullptr;
    const float * yd_ptr = nullptr;
    q_regy_get_or_pack_y(ctx, src1, N, K, lds, kc512, stream, yh_buf, yd_buf, yh_ptr, yd_ptr);

    auto launch_one = [&](const void * wp, float * dp, int out_ldc, const float * gtmp, bool fuse_g) {
        auto run_k = [&](auto pad_tag, auto kc_tag) {
            constexpr bool PAD = CAN_PAD && decltype(pad_tag)::value;
            constexpr int  KC  = decltype(kc_tag)::value;
            if (use_sk_128) {
                CUDA_CHECK(cudaMemsetAsync(dp, 0, (size_t)N * out_ldc * sizeof(float), stream));
                q_dense_regy_all_sm60<TYPE, PAD, KC, true, false><<<168, 128, 0, stream>>>(
                    (const uint8_t *)wp, yh_ptr, yd_ptr, dp, nullptr, M, N, K, (int)src0->nb[1], out_ldc, 168, glu_op, glu_limit);
            } else {
                dim3 g((unsigned int)((M + 63) / 64), (unsigned int)((N + 127) / 128));
                if (fuse_g) {
                    q_dense_regy_all_sm60<TYPE, PAD, KC, false, true><<<g, 128, 0, stream>>>(
                        (const uint8_t *)wp, yh_ptr, yd_ptr, dp, gtmp, M, N, K, (int)src0->nb[1], out_ldc, 168, glu_op, glu_limit);
                } else {
                    q_dense_regy_all_sm60<TYPE, PAD, KC, false, false><<<g, 128, 0, stream>>>(
                        (const uint8_t *)wp, yh_ptr, yd_ptr, dp, nullptr, M, N, K, (int)src0->nb[1], out_ldc, 168, glu_op, glu_limit);
                }
            }
        };
        if constexpr (CAN_PAD) {
            if (x_padded) {
                if (kc512) run_k(std::true_type{},  std::integral_constant<int, 512>{});
                else       run_k(std::true_type{},  std::integral_constant<int, 256>{});
                return;
            }
        }
        if (kc512) run_k(std::false_type{}, std::integral_constant<int, 512>{});
        else       run_k(std::false_type{}, std::integral_constant<int, 256>{});
    };

    if (gate != nullptr) {
        ggml_cuda_pool_alloc<float> gate_tmp(ctx.pool(), (size_t) M * N);
        launch_one(g_ptr, gate_tmp.ptr, M, nullptr, false);
        if (!use_sk_128) {
            launch_one(w_ptr, (float *) dst->data, ldc, gate_tmp.ptr, true);
        } else {
            launch_one(w_ptr, (float *) dst->data, ldc, nullptr, false);
            q4k_f32_glu_inplace_sm60<<<(unsigned int)((M * N + 255) / 256), 256, 0, stream>>>(
                gate_tmp.ptr, (float *) dst->data, M, N, ldc, glu_op, glu_limit);
        }
    } else {
        launch_one(w_ptr, (float *) dst->data, ldc, nullptr, false);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

template <ggml_type TYPE, int BN, bool X_PADDED, bool HAS_GATE, bool FAST_SWIGLU = false>
__launch_bounds__(128, 4)
static __global__ void q_hfma2_tiled_mmid_sm60(
        const uint8_t * __restrict__ W_ptr,
        const uint8_t * __restrict__ G_ptr,
        const uint4   * __restrict__ y_q,
        const int32_t * __restrict__ ids_dst,
        const ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        float         * __restrict__ D_ptr,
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

    __shared__ half2   sW[2][64][17];
    __shared__ alignas(16) half2 sY[2][BN][20];
    __shared__ int64_t s_dst_off[BN];
    __shared__ int     s_y_vec[BN];

    extern __shared__ uint32_t smem_dyn[];
    const uint32_t * s_lut  = nullptr;
    const uint8_t  * s_ksgn = nullptr;
    if constexpr (TYPE == GGML_TYPE_IQ1_S || TYPE == GGML_TYPE_IQ1_M) {
        #pragma unroll
        for (int i = tid; i < 512; i += 128) {
            reinterpret_cast<uint4 *>(smem_dyn)[i] = __ldg(&reinterpret_cast<const uint4 *>(iq1s_grid_gpu)[i]);
        }
        s_lut = smem_dyn;
    } else if constexpr (TYPE == GGML_TYPE_IQ2_XS) {
        #pragma unroll
        for (int i = tid; i < 256; i += 128) {
            reinterpret_cast<uint4 *>(smem_dyn)[i] = __ldg(&reinterpret_cast<const uint4 *>(iq2xs_grid)[i]);
        }
        uint8_t * ks_dst = reinterpret_cast<uint8_t *>(smem_dyn + 1024);
        ks_dst[tid] = __ldg(&ksigns_iq2xs[tid]);
        s_lut  = smem_dyn;
        s_ksgn = ks_dst;
    } else if constexpr (TYPE == GGML_TYPE_IQ2_XXS) {
        reinterpret_cast<uint4 *>(smem_dyn)[tid] = __ldg(&reinterpret_cast<const uint4 *>(iq2xxs_grid)[tid]);
        uint8_t * ks_dst = reinterpret_cast<uint8_t *>(smem_dyn + 512);
        ks_dst[tid] = __ldg(&ksigns_iq2xs[tid]);
        s_lut  = smem_dyn;
        s_ksgn = ks_dst;
    } else if constexpr (TYPE == GGML_TYPE_IQ3_S) {
        reinterpret_cast<uint4 *>(smem_dyn)[tid] = __ldg(&reinterpret_cast<const uint4 *>(iq3s_grid)[tid]);
        s_lut = smem_dyn;
    } else if constexpr (TYPE == GGML_TYPE_IQ3_XXS) {
        if (tid < 64) {
            reinterpret_cast<uint4 *>(smem_dyn)[tid] = __ldg(&reinterpret_cast<const uint4 *>(iq3xxs_grid)[tid]);
        }
        uint8_t * ks_dst = reinterpret_cast<uint8_t *>(smem_dyn + 256);
        ks_dst[tid] = __ldg(&ksigns_iq2xs[tid]);
        s_lut  = smem_dyn;
        s_ksgn = ks_dst;
    }

    if (tid < BN) {
        if (tid < n_cols_tile) {
            const int dst_idx = ids_dst[col_low + tid];
            const int tok  = dst_idx / n_expert_used;
            const int slot = dst_idx - tok * n_expert_used;
            s_dst_off[tid] = int64_t(tok) * s2 + int64_t(slot) * s1;
            s_y_vec[tid]   = tok * ne11 + (ne11 == 1 ? 0 : (slot % ne11));
        } else {
            s_dst_off[tid] = -1;
            s_y_vec[tid]   = -1;
        }
    }
    __syncthreads();

    const int y_row = tid >> 2;
    const int y_k4  = tid & 3;
    const int my_y_vec = (tid < BN * 4) ? s_y_vec[y_row] : -1;

    const uint8_t * W_exp = W_ptr + int64_t(expert_id) * nb02;
    const uint8_t * G_exp = HAS_GATE ? (G_ptr + int64_t(expert_id) * nb02) : nullptr;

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
    const int w_h   = tid & 1;  // 0..1
    const int tm = (BN == 16) ? ((tid & 31) * TM) : ((tid & 15) * TM);
    const int tn = (BN == 16) ? ((tid >> 5) * 4)  : ((tid >> 4) * 4);
    const int n_b32 = K >> 5;
    const int n_sb  = K >> 8;
    const int r_local = HAS_GATE ? (w_row & 31) : w_row;
    const uint8_t * mat_base = (HAS_GATE && w_row >= 32) ? G_exp : W_exp;
    const bool w_valid = (block_m + r_local < M);
    const int64_t y_row_base = (my_y_vec >= 0) ? (int64_t(my_y_vec) * n_b32) : 0;

    q_hfma2_sb_cache<TYPE, X_PADDED> w_cache;

    if (n_b32 > 0) {
        uint4 y_pre = make_uint4(0u, 0u, 0u, 0u);
        if (tid < BN * 4 && my_y_vec >= 0) {
            y_pre = __ldg(&y_q[y_row_base * 4 + y_k4]);
        }
        if (w_valid) {
            w_cache.prefetch_w(mat_base, block_m + r_local, nb01, n_sb, 0, w_h);
            w_cache.dequant_to_smem(mat_base, block_m + r_local, nb01, n_sb, 0, w_h, sW[0][w_row], s_lut, s_ksgn);
        } else {
            const half2 z = make_half2(0.0f, 0.0f);
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) sW[0][w_row][w_h * 8 + kk] = z;
        }
        if (tid < BN * 4) {
            reinterpret_cast<uint4 *>(&sY[0][y_row][0])[y_k4] = y_pre;
        }
        __syncthreads();
    }

    constexpr int FLUSH_B32 = 8;
    for (int b32 = 0; b32 < n_b32; ++b32) {
        const int cur  = b32 & 1;
        const int next = cur ^ 1;
        const int nb32 = b32 + 1;

        // Issue next tile's global loads BEFORE the 256-HFMA2 compute loop so HBM2/L2 latency is hidden.
        uint4 y_next = make_uint4(0u, 0u, 0u, 0u);
        if (nb32 < n_b32) {
            if (tid < BN * 4 && my_y_vec >= 0) {
                y_next = __ldg(&y_q[(y_row_base + nb32) * 4 + y_k4]);
            }
            if (w_valid) {
                w_cache.prefetch_w(mat_base, block_m + r_local, nb01, n_sb, nb32, w_h);
            }
        }

        // Compute HFMA2 using LDS.128 broadcast reads on sY (4 half2 per load, zero bank conflicts).
        // Skip dead-column warps (tn is warp-uniform for BN=16 -> zero warp divergence!).
        if (tn < n_cols_tile) {
            #pragma unroll
            for (int kk4 = 0; kk4 < 4; ++kk4) {
                half2 y_v[TN][4];
                #pragma unroll
                for (int ni = 0; ni < TN; ++ni) {
                    const uint4 y_u4 = reinterpret_cast<const uint4 *>(&sY[cur][tn + ni][0])[kk4];
                    memcpy(y_v[ni], &y_u4, sizeof(y_v[ni]));
                }
                #pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    const int kk = kk4 * 4 + sub;
                    half2 w_reg[TM];
                    half2 g_reg[TM];
                    #pragma unroll
                    for (int mi = 0; mi < TM; ++mi) {
                        w_reg[mi] = sW[cur][tm + mi][kk];
                        if constexpr (HAS_GATE) g_reg[mi] = sW[cur][32 + tm + mi][kk];
                    }
                    #pragma unroll
                    for (int ni = 0; ni < TN; ++ni) {
                        const half2 y_reg = y_v[ni][sub];
                        #pragma unroll
                        for (int mi = 0; mi < TM; ++mi) {
                            h_acc[mi][ni] = __hfma2(w_reg[mi], y_reg, h_acc[mi][ni]);
                            if constexpr (HAS_GATE) h_acc_g[mi][ni] = __hfma2(g_reg[mi], y_reg, h_acc_g[mi][ni]);
                        }
                    }
                }
            }

            if ((nb32 & (FLUSH_B32 - 1)) == 0) {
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
        }

        if (nb32 < n_b32) {
            if (w_valid) {
                w_cache.dequant_to_smem(mat_base, block_m + r_local, nb01, n_sb, nb32, w_h, sW[next][w_row], s_lut, s_ksgn);
            } else {
                const half2 z = make_half2(0.0f, 0.0f);
                #pragma unroll
                for (int kk = 0; kk < 8; ++kk) sW[next][w_row][w_h * 8 + kk] = z;
            }
            if (tid < BN * 4) {
                reinterpret_cast<uint4 *>(&sY[next][y_row][0])[y_k4] = y_next;
            }
            __syncthreads();
        }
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
            const int64_t dst_off = s_dst_off[col_in_tile];
            if (dst_off >= 0) {
                float * dst_col = D_ptr + dst_off;
                #pragma unroll
                for (int mi = 0; mi < TM; ++mi) {
                    const int gm = block_m + tm + mi;
                    if (gm < M) {
                        float val = f_acc[mi][ni];
                        if constexpr (HAS_GATE) {
                            val = q_hfma2_apply_glu_t<FAST_SWIGLU>(val, f_acc_g[mi][ni], glu_op, glu_limit);
                        }
                        dst_col[gm] = val;
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(W_ptr, G_ptr, y_q, ids_dst, tile_spec, D_ptr,
                     M, K, n_experts, n_expert_used, ne11, nb01, nb02, s1, s2, glu_op, glu_limit);
#endif
}

struct q_regy_sw_row_eo_sm60 {
    half (*sW_st)[72];
    int w_r_pair; // (w_r & ~1)
    int is_odd_r; // (w_r & 1), equals ((tid >> 1) & 1) -> partner is tid ^ 2
    struct Elem {
        half (*sW_st)[72];
        int w_r_pair;
        int is_odd_r;
        int idx;
        __device__ __forceinline__ void operator=(half2 v) const {
            const uint32_t u_self = *reinterpret_cast<const uint32_t *>(&v);
            const uint32_t u_part = __shfl_xor_sync(0xffffffffu, u_self, 2);
            const uint32_t packed = is_odd_r
                ? __byte_perm(u_part, u_self, 0x7632)
                : __byte_perm(u_self, u_part, 0x5410);
            *reinterpret_cast<uint32_t *>(&sW_st[idx * 2 + is_odd_r][w_r_pair]) = packed;
        }
    };
    __device__ __forceinline__ Elem operator[](int idx) const {
        return Elem{sW_st, w_r_pair, is_odd_r, idx};
    }
};

// MoE Reg-Y BN=64 HFMA2 GEMM (64x64, THR=128, BK=32, STS.32+LDS.128 on sW, Reg-Y via SHFL, .H0_H0/.H1_H1)
// Fuses gate+up via warp-lane split (lm 0..3 = W, lm 4..7 = G, single shfl_xor(4) at epilogue = zero extra acc regs).
template <ggml_type TYPE, bool X_PADDED, bool HAS_GATE, bool FAST_SWIGLU = false>
__launch_bounds__(128, (TYPE == GGML_TYPE_IQ1_S || TYPE == GGML_TYPE_IQ1_M) ? 3 : 4)
static __global__ void q_mmid_regy64_sm60(
        const uint8_t * __restrict__ W_ptr,
        const uint8_t * __restrict__ G_ptr,
        const uint4   * __restrict__ y_q,
        const int32_t * __restrict__ ids_dst,
        const ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        float         * __restrict__ D_ptr,
        int M, int K, int n_experts, uint3 n_exp_fd, int ne11, uint3 ne11_fd,
        int64_t nb01, int64_t nb02,
        int64_t s1, int64_t s2,
        ggml_glu_op glu_op, float glu_limit) {
#if NV130
    constexpr int BM = 64, BN = 64, BK = 32, THR = 128;
    constexpr int BM_OUT = HAS_GATE ? 32 : 64;
    constexpr int WARP_N = 16, TN = 4, TN2 = 2, PAIRS = 8, K_PER_LANE = 8;
    constexpr int SW_STRIDE = BM + 8;

    const ggml_cuda_mm_id_tile_spec ts = tile_spec[blockIdx.y];
    const int col_low     = ts.col_low;
    const int n_cols_tile = ts.col_high - col_low;
    if (n_cols_tile <= 0) return;
    const int expert_id = ts.expert;
    if (expert_id < 0 || expert_id >= n_experts) return;

    const int tid  = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int lm   = lane & 7, ln = lane >> 3;
    const int block_m = blockIdx.x * BM_OUT;
    if (block_m >= M) return;

    __shared__ alignas(16) half    sW[2][BK][SW_STRIDE];
    __shared__             int64_t s_dst_off[BN];
    __shared__             int     s_y_vec[BN];

    extern __shared__ uint32_t smem_dyn[];
    const uint32_t * s_lut  = nullptr;
    const uint8_t  * s_ksgn = nullptr;
    if constexpr (TYPE == GGML_TYPE_IQ1_S || TYPE == GGML_TYPE_IQ1_M) {
        for (int i = tid; i < 512; i += THR) {
            reinterpret_cast<uint4 *>(smem_dyn)[i] = __ldg(&reinterpret_cast<const uint4 *>(iq1s_grid_gpu)[i]);
        }
        s_lut = smem_dyn;
    } else if constexpr (TYPE == GGML_TYPE_IQ2_XS) {
        for (int i = tid; i < 256; i += THR) {
            reinterpret_cast<uint4 *>(smem_dyn)[i] = __ldg(&reinterpret_cast<const uint4 *>(iq2xs_grid)[i]);
        }
        uint8_t * ks_dst = reinterpret_cast<uint8_t *>(smem_dyn + 1024);
        if (tid < 128) ks_dst[tid] = __ldg(&ksigns_iq2xs[tid]);
        s_lut  = smem_dyn;
        s_ksgn = ks_dst;
    } else if constexpr (TYPE == GGML_TYPE_IQ2_XXS) {
        if (tid < 128) reinterpret_cast<uint4 *>(smem_dyn)[tid] = __ldg(&reinterpret_cast<const uint4 *>(iq2xxs_grid)[tid]);
        uint8_t * ks_dst = reinterpret_cast<uint8_t *>(smem_dyn + 512);
        if (tid < 128) ks_dst[tid] = __ldg(&ksigns_iq2xs[tid]);
        s_lut  = smem_dyn;
        s_ksgn = ks_dst;
    } else if constexpr (TYPE == GGML_TYPE_IQ3_S) {
        if (tid < 128) reinterpret_cast<uint4 *>(smem_dyn)[tid] = __ldg(&reinterpret_cast<const uint4 *>(iq3s_grid)[tid]);
        s_lut = smem_dyn;
    } else if constexpr (TYPE == GGML_TYPE_IQ3_XXS) {
        if (tid < 64) {
            reinterpret_cast<uint4 *>(smem_dyn)[tid] = __ldg(&reinterpret_cast<const uint4 *>(iq3xxs_grid)[tid]);
        }
        uint8_t * ks_dst = reinterpret_cast<uint8_t *>(smem_dyn + 256);
        if (tid < 128) ks_dst[tid] = __ldg(&ksigns_iq2xs[tid]);
        s_lut  = smem_dyn;
        s_ksgn = ks_dst;
    }

    if (tid < BN) {
        if (tid < n_cols_tile) {
            const int dst_idx = ids_dst[col_low + tid];
            if (dst_idx >= 0) {
                const uint2 dm = fast_div_modulo((uint32_t) dst_idx, n_exp_fd);
                const uint32_t tok  = dm.x;
                const uint32_t slot = dm.y;
                const uint32_t y_sl = (ne11 == 1) ? 0u : fast_div_modulo(slot, ne11_fd).y;
                s_dst_off[tid] = int64_t(tok) * s2 + int64_t(slot) * s1;
                s_y_vec[tid]   = (int) (tok * (uint32_t) ne11 + y_sl);
            } else {
                s_dst_off[tid] = -1;
                s_y_vec[tid]   = -1;
            }
        } else {
            s_dst_off[tid] = -1;
            s_y_vec[tid]   = -1;
        }
    }
    __syncthreads();

    const int tm_base = lm * 8;
    const int tn_base = wid * WARP_N + ln * TN;
    const int w_r = tid >> 1, w_h = tid & 1;
    const int y_pair = lane & (PAIRS - 1), y_kgrp = lane / PAIRS; // y_kgrp in 0..3
    const int y_col0 = wid * WARP_N + y_pair * 2;

    const int n_b32 = K >> 5;
    const int n_sb  = K >> 8;
    const int yv0 = s_y_vec[y_col0 + 0];
    const int yv1 = s_y_vec[y_col0 + 1];
    const int64_t y_base0 = (yv0 >= 0) ? (int64_t(yv0) * n_b32) : -1;
    const int64_t y_base1 = (yv1 >= 0) ? (int64_t(yv1) * n_b32) : -1;

    const uint8_t * W_exp = W_ptr + int64_t(expert_id) * nb02;
    const uint8_t * G_exp = HAS_GATE ? (G_ptr + int64_t(expert_id) * nb02) : nullptr;
    const int r_local = HAS_GATE ? (w_r & 31) : w_r;
    const uint8_t * mat_base = (HAS_GATE && w_r >= 32) ? G_exp : W_exp;
    const bool full_m  = (block_m + BM_OUT <= M);
    const bool w_valid = (block_m + r_local < M);

    uint32_t h_acc[4][TN];
    float    f_acc[8][TN];
    #pragma unroll
    for (int i = 0; i < 4; ++i) for (int j = 0; j < TN; ++j) h_acc[i][j] = 0u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) for (int j = 0; j < TN; ++j) f_acc[i][j] = 0.0f;

    q_hfma2_sb_cache<TYPE, X_PADDED> w_cache;
    uint32_t y_reg[K_PER_LANE];
    uint4 yr0_pf = make_uint4(0u, 0u, 0u, 0u), yr1_pf = make_uint4(0u, 0u, 0u, 0u);

    auto pf_y = [&](int b32) {
        yr0_pf = (y_base0 >= 0) ? __ldg(&y_q[(y_base0 + b32) * 4 + y_kgrp]) : make_uint4(0u, 0u, 0u, 0u);
        yr1_pf = (y_base1 >= 0) ? __ldg(&y_q[(y_base1 + b32) * 4 + y_kgrp]) : make_uint4(0u, 0u, 0u, 0u);
    };
    auto commit_y = [&]() {
        const uint32_t a[4] = {yr0_pf.x, yr0_pf.y, yr0_pf.z, yr0_pf.w};
        const uint32_t b[4] = {yr1_pf.x, yr1_pf.y, yr1_pf.z, yr1_pf.w};
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            y_reg[t * 2 + 0] = __byte_perm(a[t], b[t], 0x5410);
            y_reg[t * 2 + 1] = __byte_perm(a[t], b[t], 0x7632);
        }
    };
    auto store_w = [&](int st, int b32) {
        if (full_m) {
            w_cache.dequant_to_smem(mat_base, block_m + r_local, nb01, n_sb, b32, w_h,
                q_regy_sw_row_eo_sm60{sW[st], w_r & ~1, w_r & 1}, s_lut, s_ksgn);
        } else if (w_valid) {
            struct ScalarDst {
                half (*sW_st)[72]; int w_r;
                struct E { half (*sW_st)[72]; int w_r, idx;
                    __device__ __forceinline__ void operator=(half2 v) const {
                        const half * hp = reinterpret_cast<const half *>(&v);
                        sW_st[idx * 2 + 0][w_r] = hp[0];
                        sW_st[idx * 2 + 1][w_r] = hp[1];
                    }
                };
                __device__ __forceinline__ E operator[](int idx) const { return E{sW_st, w_r, idx}; }
            };
            w_cache.dequant_to_smem(mat_base, block_m + r_local, nb01, n_sb, b32, w_h, ScalarDst{sW[st], w_r}, s_lut, s_ksgn);
        } else {
            const half z = __float2half(0.0f);
            #pragma unroll
            for (int k = 0; k < 16; ++k) sW[st][w_h * 16 + k][w_r] = z;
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
                for (int i = 0; i < 4; ++i) q4k_hfma2_h0h1(h_acc[i][p * 2 + 0], h_acc[i][p * 2 + 1], wv[i], yp);
            }
        }
    };

    if (n_b32 > 0) {
        if (w_valid) w_cache.prefetch_w(mat_base, block_m + r_local, nb01, n_sb, 0, w_h);
        pf_y(0);
        store_w(0, 0);
        commit_y();
        __syncthreads();
    }

    constexpr int FLUSH_B32 = 8;
    for (int b32 = 0; b32 < n_b32; ++b32) {
        const int st = b32 & 1, nst = st ^ 1, nb32 = b32 + 1;
        if (nb32 < n_b32) {
            if (w_valid) w_cache.prefetch_w(mat_base, block_m + r_local, nb01, n_sb, nb32, w_h);
            pf_y(nb32);
        }
        if (wid * WARP_N < n_cols_tile) {
            comp(st);
            if ((nb32 & (FLUSH_B32 - 1)) == 0 || nb32 == n_b32) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    #pragma unroll
                    for (int j = 0; j < TN; ++j) {
                        const half2 h = *reinterpret_cast<const half2 *>(&h_acc[i][j]);
                        f_acc[i * 2 + 0][j] += __low2float(h);
                        f_acc[i * 2 + 1][j] += __high2float(h);
                        h_acc[i][j] = 0u;
                    }
                }
            }
        }
        if (nb32 < n_b32) {
            store_w(nst, nb32);
            commit_y();
            __syncthreads();
        }
    }

    int64_t dst_off[TN];
    #pragma unroll
    for (int j = 0; j < TN; ++j) {
        const int col = tn_base + j;
        dst_off[j] = (col < n_cols_tile) ? s_dst_off[col] : -1;
    }

    if constexpr (HAS_GATE) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = block_m + (lm & 3) * 8 + i;
            #pragma unroll
            for (int j = 0; j < TN; ++j) {
                const float g_val = __shfl_xor_sync(0xffffffffu, f_acc[i][j], 4);
                if (lm < 4 && row < M && dst_off[j] >= 0) {
                    D_ptr[dst_off[j] + row] = q_hfma2_apply_glu_t<FAST_SWIGLU>(f_acc[i][j], g_val, glu_op, glu_limit);
                }
            }
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = block_m + tm_base + i;
            if (row >= M) break;
            #pragma unroll
            for (int j = 0; j < TN; ++j) {
                if (dst_off[j] >= 0) {
                    D_ptr[dst_off[j] + row] = f_acc[i][j];
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(W_ptr, G_ptr, y_q, ids_dst, tile_spec, D_ptr,
                     M, K, n_experts, n_exp_fd, ne11, ne11_fd, nb01, nb02, s1, s2, glu_op, glu_limit);
#endif
}

bool ggml_cuda_mul_mat_id_q_hfma2(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_tensor * gate, ggml_glu_op glu_op, float glu_limit) {
    if (!nv_opt_q()) return false;
    if ((src0->type == GGML_TYPE_IQ1_S || src0->type == GGML_TYPE_IQ1_M) && !nv_opt_iq1_regy()) return false;
    if ((src0->type == GGML_TYPE_IQ2_XXS || src0->type == GGML_TYPE_IQ2_XS) && !nv_opt_iq2x_regy()) return false;

    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!nv_is_130(cc)) return false;

    if (!ggml_cuda_is_q_hfma2_type(src0->type) ||
            src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            !ids || ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(int32_t)) {
        return false;
    }

    GGML_TENSOR_BINARY_OP_LOCALS;
    const bool is_k = (src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K ||
                       src0->type == GGML_TYPE_Q6_K || src0->type == GGML_TYPE_IQ4_XS ||
                       src0->type == GGML_TYPE_IQ2_XXS || src0->type == GGML_TYPE_IQ2_XS ||
                       src0->type == GGML_TYPE_IQ2_S || src0->type == GGML_TYPE_IQ3_XXS ||
                       src0->type == GGML_TYPE_IQ3_S || src0->type == GGML_TYPE_IQ1_S ||
                       src0->type == GGML_TYPE_IQ1_M);
    const int k_align = is_k ? 256 : (src0->type == GGML_TYPE_Q2_0 ? 64 : 32);
    if ((ne00 % k_align) != 0 || nb00 != ggml_type_size(src0->type) || nb10 != sizeof(float) ||
            nb0 != sizeof(float) || ne03 != 1 || ne13 != 1 || dst->ne[3] != 1) {
        return false;
    }
    if (!ggml_cuda_is_aligned(src1, 16) || (nb11 % 16) != 0 || (nb12 % 16) != 0) {
        return false;
    }
    if ((src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K) &&
            (!ggml_cuda_is_aligned(src0, 16) || (nb01 % 16) != 0 || (nb02 % 16) != 0)) {
        return false;
    }
    if (src0->type == GGML_TYPE_IQ4_XS &&
            (!ggml_cuda_is_aligned(src0, 8) || (nb01 % 8) != 0 || (nb02 % 8) != 0)) {
        return false;
    }

    static const int64_t env_min_neff = []() {
        const char * e = getenv("GGML_Q_HFMA2_MMID_MIN_NEFF");
        return (e && e[0]) ? std::max<int64_t>(1, atol(e)) : -1;
    }();
    static const int64_t env_max_n = []() {
        const char * e = getenv("GGML_Q_HFMA2_MMID_MAX_N");
        return (e && e[0]) ? std::max<int64_t>(0, atol(e)) : -1;
    }();

    const int64_t n_expert_used = ids->ne[0];
    const int64_t n_tokens      = dst->ne[2];
    if (n_expert_used <= 0 || n_tokens <= 0 || ne02 <= 0) return false;
    if (n_tokens >= (1 << 22) || n_expert_used >= (1 << 10)) return false;

    if (n_tokens >= 1 && n_tokens <= 8 && src0->type == GGML_TYPE_Q6_K) {
        if (q6k_try_gemv_n1_sm60(ctx, src0, src1, ids, dst, gate, glu_op, glu_limit)) {
            return true;
        }
    }
    if ((src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K) &&
            n_tokens >= 1 && n_tokens <= 8) {
        if (qk_try_gemv_n1_sm60(ctx, src0, src1, ids, dst, gate, glu_op, glu_limit)) {
            return true;
        }
    }
    if (src0->type == GGML_TYPE_IQ4_XS && gate != nullptr && n_tokens >= 1 && n_tokens <= 8) {
        if (iq4_try_gemv_sm60(ctx, src0, src1, ids, dst, gate, glu_op, glu_limit)) {
            return true;
        }
    }
    if ((src0->type == GGML_TYPE_IQ2_S || src0->type == GGML_TYPE_IQ3_XXS ||
         src0->type == GGML_TYPE_IQ3_S) && gate != nullptr && n_tokens >= 1 && n_tokens <= 8) {
        if (iq_try_gemv_glu_sp2_sm60(ctx, src0, src1, ids, dst, gate, glu_op, glu_limit)) {
            return true;
        }
        if (iq_try_gemv_glu_sm60(ctx, src0, src1, ids, dst, gate, glu_op, glu_limit)) {
            return true;
        }
    }
    if (gate == nullptr && n_tokens >= 1 && n_tokens <= 8 &&
            (src0->type == GGML_TYPE_IQ4_NL || src0->type == GGML_TYPE_Q2_0)) {
        if (iq_smallk_try_mmid_sm60(ctx, src0, src1, ids, dst)) {
            return true;
        }
    }

    if (n_tokens <= 8) return false;
    if (env_max_n >= 0 && n_tokens > env_max_n) return false;

    const int64_t n_eff    = (n_tokens * n_expert_used + ne02 - 1) / ne02;
    const int64_t min_neff = (env_min_neff >= 0) ? env_min_neff : 1;
    if (n_eff < min_neff) return false;

    const bool has_gate = gate != nullptr;
    if (has_gate) {
        if (gate->type != src0->type || !ggml_are_same_shape(gate, src0) || !ggml_are_same_stride(gate, src0)) {
            return false;
        }
        if ((src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K) &&
                (!ggml_cuda_is_aligned(gate, 16) || (gate->nb[1] % 16) != 0 || (gate->nb[2] % 16) != 0)) {
            return false;
        }
        if (src0->type == GGML_TYPE_IQ4_XS &&
                (!ggml_cuda_is_aligned(gate, 8) || (gate->nb[1] % 8) != 0 || (gate->nb[2] % 8) != 0)) {
            return false;
        }
    }

    static const bool env_cap4 = (getenv("GGML_Q_HFMA2_MMID_CAP4") != nullptr);
    const int     def_ch      = (n_eff >= 32 && ne00 > 256) ? 3 : ((n_eff < 16) ? (env_cap4 ? 2 : 0) : 1);
    const int     bm_out      = has_gate ? 32 : 64;
    const int64_t ne_get_rows = n_tokens * n_expert_used;
    const int64_t max_ntj     = (ne_get_rows + 15) / 16 + ne02;
    const int64_t m_tiles     = (ne01 + bm_out - 1) / bm_out;
    if (m_tiles > 65535 || max_ntj > 65535) return false;

    cudaStream_t stream = ctx.stream();
    bool x_padded = false;
    const void * w_ptr = ggml_cuda_get_padded_weight(src0, stream, &x_padded);
    const void * g_ptr = nullptr;
    if (has_gate) {
        bool g_padded = false;
        g_ptr = ggml_cuda_get_padded_weight(gate, stream, &g_padded);
        if (g_padded != x_padded) return false;
    }
    const int pad_k_align = is_k ? 1024 : 128;
    const bool q6_k2_ok = (src0->type == GGML_TYPE_Q6_K) && (ne00 % 256 == 0) && ((((ne00 >> 8) * ne01) & 3) == 0);
    if (x_padded && (ne00 % pad_k_align != 0) && !q6_k2_ok) return false;

    ggml_cuda_pool_alloc<int32_t>                  ids_src1(ctx.pool(), (size_t) ne_get_rows);
    ggml_cuda_pool_alloc<int32_t>                  ids_dst(ctx.pool(),  (size_t) (ne_get_rows + 64));
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tile_spec(ctx.pool(), (size_t) max_ntj);

    const int n_b32 = (int) (ne00 >> 5);
    const int64_t total_b32 = (int64_t) ne11 * ne12 * n_b32;
    ggml_cuda_pool_alloc<uint4>  y_q_buf(ctx.pool(), (size_t) total_b32 * 4);
    q_hfma2_pack_y32_sm60<<<(unsigned int) ((total_b32 + 127) / 128), 128, 0, stream>>>(
        (const float *) src1->data, y_q_buf.ptr, n_b32, (int) ne11, (int) ne12,
        (int) (nb11 / sizeof(float)), (int) (nb12 / sizeof(float)));

    const int si1 = (int) (ids->nb[1] / sizeof(int32_t));
    const int64_t s1 = dst->nb[1] / sizeof(float);
    const int64_t s2 = dst->nb[2] / sizeof(float);
    const size_t lut_smem = (src0->type == GGML_TYPE_IQ1_S || src0->type == GGML_TYPE_IQ1_M) ? 8192u
                          : ((src0->type == GGML_TYPE_IQ2_XS) ? 4224u
                          : ((src0->type == GGML_TYPE_IQ2_XXS) ? 2176u
                          : ((src0->type == GGML_TYPE_IQ3_S) ? 2048u
                          : ((src0->type == GGML_TYPE_IQ3_XXS) ? 1152u : 0u))));

    const uint3 n_exp_fd = init_fastdiv_values((uint32_t) n_expert_used);
    const uint3 ne11_fd  = init_fastdiv_values((uint32_t) ne11);

    auto run_mmid_ch = [&](int ch, float * out_ptr) -> bool {
        const int  bn_c   = (ch == 3) ? 64 : ((ch == 1) ? 32 : 16);
        const bool cap4_c = (ch == 2);
        const int64_t ntj_c = (ne_get_rows + bn_c - 1) / bn_c + ne02;
        CUDA_CHECK(cudaMemsetAsync(tile_spec.get(), 0, (size_t) ntj_c * sizeof(ggml_cuda_mm_id_tile_spec), stream));
        ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data, ids_src1.get(), ids_dst.get(), tile_spec.get(),
            (int) ne02, (int) n_tokens, (int) n_expert_used, (int) ne11, bn_c, si1, /*sis1=*/1, /*write_inverse=*/false,
            out_ptr, (int) ne0, (int) (nb1 / sizeof(float)), (int) (nb2 / sizeof(float)), stream);
        const dim3 grid_c((unsigned int) m_tiles, (unsigned int) ntj_c, 1);
        const size_t base_smem = (bn_c == 16) ? 11456u : 14208u;
        const size_t dyn_smem  = cap4_c ? std::max(lut_smem, 16384u - base_smem) : lut_smem;

        auto launch_type = [&](auto type_tag, bool can_pad) {
            constexpr ggml_type T = decltype(type_tag)::value;
            auto run = [&](auto bn_tag, auto pad_tag, auto gate_tag) {
                constexpr int  BN_T = decltype(bn_tag)::value;
                constexpr bool PAD  = decltype(pad_tag)::value;
                constexpr bool GT   = decltype(gate_tag)::value;
                if constexpr (GT) {
                    if (glu_op == GGML_GLU_OP_SWIGLU) {
                        q_hfma2_tiled_mmid_sm60<T, BN_T, PAD, GT, true><<<grid_c, 128, dyn_smem, stream>>>(
                            (const uint8_t *) w_ptr, (const uint8_t *) g_ptr,
                            y_q_buf.ptr, ids_dst.get(), tile_spec.get(), out_ptr,
                            (int) ne01, (int) ne00, (int) ne02, (int) n_expert_used, (int) ne11,
                            (int64_t) nb01, (int64_t) nb02, s1, s2, glu_op, glu_limit);
                        return;
                    }
                }
                q_hfma2_tiled_mmid_sm60<T, BN_T, PAD, GT, false><<<grid_c, 128, dyn_smem, stream>>>(
                    (const uint8_t *) w_ptr, GT ? (const uint8_t *) g_ptr : nullptr,
                    y_q_buf.ptr, ids_dst.get(), tile_spec.get(), out_ptr,
                    (int) ne01, (int) ne00, (int) ne02, (int) n_expert_used, (int) ne11,
                    (int64_t) nb01, (int64_t) nb02, s1, s2, glu_op, glu_limit);
            };
            auto run_regy64 = [&](auto pad_tag, auto gate_tag) {
                constexpr bool PAD = decltype(pad_tag)::value;
                constexpr bool GT  = decltype(gate_tag)::value;
                if constexpr (GT) {
                    if (glu_op == GGML_GLU_OP_SWIGLU) {
                        q_mmid_regy64_sm60<T, PAD, GT, true><<<grid_c, 128, lut_smem, stream>>>(
                            (const uint8_t *) w_ptr, (const uint8_t *) g_ptr,
                            y_q_buf.ptr, ids_dst.get(), tile_spec.get(), out_ptr,
                            (int) ne01, (int) ne00, (int) ne02, n_exp_fd, (int) ne11, ne11_fd,
                            (int64_t) nb01, (int64_t) nb02, s1, s2, glu_op, glu_limit);
                        return;
                    }
                }
                q_mmid_regy64_sm60<T, PAD, GT, false><<<grid_c, 128, lut_smem, stream>>>(
                    (const uint8_t *) w_ptr, GT ? (const uint8_t *) g_ptr : nullptr,
                    y_q_buf.ptr, ids_dst.get(), tile_spec.get(), out_ptr,
                    (int) ne01, (int) ne00, (int) ne02, n_exp_fd, (int) ne11, ne11_fd,
                    (int64_t) nb01, (int64_t) nb02, s1, s2, glu_op, glu_limit);
            };
            auto run_bn = [&](auto pad_tag, auto gate_tag) {
                if (bn_c == 64)      run_regy64(pad_tag, gate_tag);
                else if (bn_c == 16) run(std::integral_constant<int, 16>{}, pad_tag, gate_tag);
                else                 run(std::integral_constant<int, 32>{}, pad_tag, gate_tag);
            };
            if (can_pad && x_padded) {
                if (has_gate) run_bn(std::true_type{}, std::true_type{});
                else          run_bn(std::true_type{}, std::false_type{});
            } else {
                if (has_gate) run_bn(std::false_type{}, std::true_type{});
                else          run_bn(std::false_type{}, std::false_type{});
            }
        };

        switch (src0->type) {
            case GGML_TYPE_Q8_0:   launch_type(std::integral_constant<ggml_type, GGML_TYPE_Q8_0>{},   true);  return true;
            case GGML_TYPE_Q4_0:   launch_type(std::integral_constant<ggml_type, GGML_TYPE_Q4_0>{},   true);  return true;
            case GGML_TYPE_Q4_K:   launch_type(std::integral_constant<ggml_type, GGML_TYPE_Q4_K>{},   false); return true;
            case GGML_TYPE_Q5_K:   launch_type(std::integral_constant<ggml_type, GGML_TYPE_Q5_K>{},   false); return true;
            case GGML_TYPE_Q6_K:   launch_type(std::integral_constant<ggml_type, GGML_TYPE_Q6_K>{},   true);  return true;
            case GGML_TYPE_IQ4_XS:  launch_type(std::integral_constant<ggml_type, GGML_TYPE_IQ4_XS>{},  false); return true;
            case GGML_TYPE_IQ4_NL:  launch_type(std::integral_constant<ggml_type, GGML_TYPE_IQ4_NL>{},  false); return true;
            case GGML_TYPE_IQ2_S:   launch_type(std::integral_constant<ggml_type, GGML_TYPE_IQ2_S>{},   false); return true;
            case GGML_TYPE_IQ3_XXS: launch_type(std::integral_constant<ggml_type, GGML_TYPE_IQ3_XXS>{}, false); return true;
            case GGML_TYPE_IQ3_S:   launch_type(std::integral_constant<ggml_type, GGML_TYPE_IQ3_S>{},   false); return true;
            case GGML_TYPE_IQ1_S:   launch_type(std::integral_constant<ggml_type, GGML_TYPE_IQ1_S>{},   false); return true;
            case GGML_TYPE_IQ1_M:   launch_type(std::integral_constant<ggml_type, GGML_TYPE_IQ1_M>{},   false); return true;
            case GGML_TYPE_IQ2_XXS: launch_type(std::integral_constant<ggml_type, GGML_TYPE_IQ2_XXS>{}, false); return true;
            case GGML_TYPE_IQ2_XS:  launch_type(std::integral_constant<ggml_type, GGML_TYPE_IQ2_XS>{},  false); return true;
            case GGML_TYPE_Q2_0:    launch_type(std::integral_constant<ggml_type, GGML_TYPE_Q2_0>{},    false); return true;
            default:                return false;
        }
    };

    int best_ch = def_ch;
    if (nv130_autotune::enabled()) {
        const int tune_op = (n_eff >= 16) ? 6 : 2;
        const int n_cand  = (n_eff >= 16) ? 4 : 3;
        const nv130_autotune::Key key{tune_op, (int) src0->type, (int) ne01, (int) n_tokens, (int) ne00,
                                      (has_gate ? 1 : 0) | ((int) ne02 << 2)};
        if (!nv130_autotune::Cache::instance().lookup(key, best_ch)) {
            ggml_cuda_pool_alloc<float> scratch(ctx.pool(), ggml_nelements(dst));
            best_ch = nv130_autotune::select_or_tune(key, n_cand, def_ch, stream, [&](int c) {
                return run_mmid_ch(c, scratch.get());
            });
        }
    }
    return run_mmid_ch(best_ch, (float *) dst->data);
}

// ---------------------------------------------------------------------------
// Dense small-N (N=1..8) IQ4_NL / IQ4_XS q8_1-SMEM GEMV on NV130 (sm_60).
// Uses exact signed kvalues_iq4nl PRMT LUT + hoisted no_dp4a_gemm (3:1 pipe
// balanced) + cooperative SMEM staging of already-quantized block_q8_1.
// ---------------------------------------------------------------------------
template <bool IS_XS, int BN, int LPR, int THR, int MAX_B32>
__global__ void iq4_q8_smem_prmt_sm60(
        const uint8_t * __restrict__ W_ptr,
        const block_q8_1 * __restrict__ Y_ptr,
        float * __restrict__ D_ptr,
        int M, int n_b32, int64_t nb01, int64_t y_stride_b32, int64_t ldc) {
#if NV130
    static_assert(sizeof(block_q8_1) == 36, "unexpected block_q8_1 size");
    constexpr int R_CTA = THR / LPR;
    __shared__ alignas(16) int s_yq[BN][MAX_B32][8];
    __shared__ float s_yd[BN][MAX_B32];

    const int tid = threadIdx.x;
    for (int i = tid; i < BN * n_b32; i += THR) {
        const int t = i / n_b32;
        const int b = i - t * n_b32;
        const block_q8_1 * yb = Y_ptr + int64_t(t) * y_stride_b32 + b;
        const int * q = reinterpret_cast<const int *>(yb->qs);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            s_yq[t][b][k] = __ldg(&q[k]);
        }
        s_yd[t][b] = __low2float(__ldg(&yb->ds));
    }
    __syncthreads();

    const int grp = tid / LPR;
    const int sub = tid % LPR;
    const int row = blockIdx.x * R_CTA + grp;
    if (row >= M) {
        return;
    }

    float acc[BN];
    #pragma unroll
    for (int t = 0; t < BN; ++t) {
        acc[t] = 0.0f;
    }

    // Exact signed kvalues_iq4nl = {-127,-104,-83,-65,-49,-35,-22,-10, 1,13,25,38,53,69,89,113}
    constexpr uint32_t T0 = 0xBFAD9881u;
    constexpr uint32_t T1 = 0xF6EADDCFu;
    constexpr uint32_t T2 = 0x26190D01u;
    constexpr uint32_t T3 = 0x71594535u;

    const uint8_t * rp = W_ptr + int64_t(row) * nb01;
    for (int b32 = sub; b32 < n_b32; b32 += LPR) {
        float dl;
        uint32_t qw[4];
        if constexpr (IS_XS) {
            const int sb = b32 >> 3;
            const int ib = b32 & 7;
            const block_iq4_xs * blk = reinterpret_cast<const block_iq4_xs *>(rp) + sb;
            const uint2 hdr = __ldg(reinterpret_cast<const uint2 *>(blk));
            const uint16_t d_bits = (uint16_t) (hdr.x & 0xFFFFu);
            const uint32_t sh     = hdr.x >> 16;
            const uint32_t sl_b   = (hdr.y >> (8 * (ib >> 1))) & 0xFFu;
            const int sc = (((sl_b >> (4 * (ib & 1))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4)) - 32;
            dl = __half2float(*reinterpret_cast<const half *>(&d_bits)) * (float) sc;
            const uint2 * qp = reinterpret_cast<const uint2 *>(blk->qs + 16 * ib);
            const uint2 qa = __ldg(&qp[0]);
            const uint2 qb = __ldg(&qp[1]);
            qw[0] = qa.x; qw[1] = qa.y; qw[2] = qb.x; qw[3] = qb.y;
        } else {
            const block_iq4_nl * blk = reinterpret_cast<const block_iq4_nl *>(rp) + b32;
            dl = __half2float(__ldg(&blk->d));
            qw[0] = q_hfma2_load_u32_b2(blk->qs +  0);
            qw[1] = q_hfma2_load_u32_b2(blk->qs +  4);
            qw[2] = q_hfma2_load_u32_b2(blk->qs +  8);
            qw[3] = q_hfma2_load_u32_b2(blk->qs + 12);
        }

        no_dp4a_even w0e[2], w1e[2];
        no_dp4a_odd  w0o[2], w1o[2];
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            const uint32_t q_a = qw[2 * k];
            const uint32_t s_a = 0x32103210u | ((q_a & 0x88888888u) >> 1);
            const uint32_t ta0 = __byte_perm(__byte_perm(T0, T1, q_a),       __byte_perm(T2, T3, q_a),       s_a);
            const uint32_t ta1 = __byte_perm(__byte_perm(T0, T1, q_a >> 16), __byte_perm(T2, T3, q_a >> 16), s_a >> 16);
            w0e[k] = no_dp4a_unpack_even((int) __byte_perm(ta0, ta1, 0x6420u));
            w1e[k] = no_dp4a_unpack_even((int) __byte_perm(ta0, ta1, 0x7531u));

            const uint32_t q_b = qw[2 * k + 1];
            const uint32_t s_b = 0x32103210u | ((q_b & 0x88888888u) >> 1);
            const uint32_t tb0 = __byte_perm(__byte_perm(T0, T1, q_b),       __byte_perm(T2, T3, q_b),       s_b);
            const uint32_t tb1 = __byte_perm(__byte_perm(T0, T1, q_b >> 16), __byte_perm(T2, T3, q_b >> 16), s_b >> 16);
            w0o[k] = no_dp4a_unpack_odd((int) __byte_perm(tb0, tb1, 0x6420u));
            w1o[k] = no_dp4a_unpack_odd((int) __byte_perm(tb0, tb1, 0x7531u));
        }

        #pragma unroll
        for (int t = 0; t < BN; ++t) {
            const int4 y0 = *reinterpret_cast<const int4 *>(&s_yq[t][b32][0]);
            const int4 y1 = *reinterpret_cast<const int4 *>(&s_yq[t][b32][4]);
            int s = 0;
            s = no_dp4a_gemm(w0e[0], no_dp4a_unpack_even(y0.x), w0o[0], no_dp4a_unpack_odd(y0.y), s);
            s = no_dp4a_gemm(w0e[1], no_dp4a_unpack_even(y0.z), w0o[1], no_dp4a_unpack_odd(y0.w), s);
            s = no_dp4a_gemm(w1e[0], no_dp4a_unpack_even(y1.x), w1o[0], no_dp4a_unpack_odd(y1.y), s);
            s = no_dp4a_gemm(w1e[1], no_dp4a_unpack_even(y1.z), w1o[1], no_dp4a_unpack_odd(y1.w), s);
            acc[t] += (dl * s_yd[t][b32]) * (float) s;
        }
    }

    #pragma unroll
    for (int t = 0; t < BN; ++t) {
        float v = acc[t];
        #pragma unroll
        for (int off = LPR >> 1; off > 0; off >>= 1) {
            v += __shfl_xor_sync(0xffffffffu, v, off);
        }
        if (sub == 0) {
            D_ptr[int64_t(t) * ldc + row] = v;
        }
    }
#else
    GGML_UNUSED_VARS(W_ptr, Y_ptr, D_ptr, M, n_b32, nb01, y_stride_b32, ldc);
#endif
}

bool ggml_cuda_try_iq4_q8_smem_sm60(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const void * vy_q8_1, float * dst,
        int64_t ne00, int64_t ne01, int64_t ncols_dst,
        int64_t nb01_bytes, int64_t y_stride_b32, int64_t d_stride_col) {
    static const bool enabled = nv_env_enabled("NV_OPT_IQ4_SMALL_N");
    if (!enabled) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!nv_is_130(cc)) {
        return false;
    }
    if (ncols_dst < 1 || ncols_dst > 8 || ne01 < 64 || ne00 <= 0 || (ne00 % 32) != 0) {
        return false;
    }
    const int n_b32 = (int) (ne00 / 32);
    if (n_b32 > 80 || y_stride_b32 < n_b32) {
        return false;
    }
    const bool is_xs = (src0->type == GGML_TYPE_IQ4_XS);
    if (!is_xs && src0->type != GGML_TYPE_IQ4_NL) {
        return false;
    }
    if (is_xs) {
        if ((ne00 % 256) != 0 || ne01 < 1024) {
            return false;
        }
        if (((uintptr_t) src0->data & 7) != 0 || (nb01_bytes & 7) != 0) {
            return false;
        }
    } else {
        if (((uintptr_t) src0->data & 1) != 0 || (nb01_bytes & 1) != 0) {
            return false;
        }
    }

    const uint8_t * W = reinterpret_cast<const uint8_t *>(src0->data);
    const block_q8_1 * Y = reinterpret_cast<const block_q8_1 *>(vy_q8_1);
    const int M = (int) ne01;
    cudaStream_t stream = ctx.stream();

    auto launch_bn = [&](auto bn_tag) {
        constexpr int BN = decltype(bn_tag)::value;
        if (!is_xs && n_b32 <= 20) {
            constexpr int LPR = 8, THR = 128, R_CTA = THR / LPR;
            iq4_q8_smem_prmt_sm60<false, BN, LPR, THR, 20><<<(M + R_CTA - 1) / R_CTA, THR, 0, stream>>>(
                W, Y, dst, M, n_b32, nb01_bytes, y_stride_b32, d_stride_col);
        } else if (!is_xs) {
            constexpr int LPR = 16, THR = 256, R_CTA = THR / LPR;
            iq4_q8_smem_prmt_sm60<false, BN, LPR, THR, 80><<<(M + R_CTA - 1) / R_CTA, THR, 0, stream>>>(
                W, Y, dst, M, n_b32, nb01_bytes, y_stride_b32, d_stride_col);
        } else {
            constexpr int LPR = 16, THR = 256, R_CTA = THR / LPR;
            iq4_q8_smem_prmt_sm60<true, BN, LPR, THR, 80><<<(M + R_CTA - 1) / R_CTA, THR, 0, stream>>>(
                W, Y, dst, M, n_b32, nb01_bytes, y_stride_b32, d_stride_col);
        }
    };

    switch ((int) ncols_dst) {
        case 1: launch_bn(std::integral_constant<int, 1>{}); return true;
        case 2: launch_bn(std::integral_constant<int, 2>{}); return true;
        case 3: launch_bn(std::integral_constant<int, 3>{}); return true;
        case 4: launch_bn(std::integral_constant<int, 4>{}); return true;
        case 5: launch_bn(std::integral_constant<int, 5>{}); return true;
        case 6: launch_bn(std::integral_constant<int, 6>{}); return true;
        case 7: launch_bn(std::integral_constant<int, 7>{}); return true;
        case 8: launch_bn(std::integral_constant<int, 8>{}); return true;
        default: return false;
    }
}
#else

bool ggml_cuda_mul_mat_f16_pair(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, ggml_tensor *, ggml_tensor *) { return false; }

bool ggml_cuda_mul_mat_q8_multi(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *) { return false; }

bool ggml_cuda_mul_mat_f16_regy_sm60(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *) { return false; }

// ---------------------------------------------------------------------------
template <ggml_type TYPE, bool CAN_PAD>
static bool q_try_dense_regy_all_sm60(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const ggml_tensor * gate, ggml_glu_op glu_op, float glu_limit,
        const void * w_ptr, const void * g_ptr, bool x_padded);

bool ggml_cuda_mul_mat_q_hfma2(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const ggml_tensor * gate, ggml_glu_op glu_op, float glu_limit) {
    GGML_UNUSED_VARS(ctx, src0, src1, dst, gate, glu_op, glu_limit);
    return false;
}

bool ggml_cuda_mul_mat_id_q_hfma2(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_tensor * gate, ggml_glu_op glu_op, float glu_limit) {
    GGML_UNUSED_VARS(ctx, src0, src1, ids, dst, gate, glu_op, glu_limit);
    return false;
}

bool ggml_cuda_try_iq4_q8_smem_sm60(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const void * vy_q8_1, float * dst,
        int64_t ne00, int64_t ne01, int64_t ncols_dst,
        int64_t nb01_bytes, int64_t y_stride_b32, int64_t d_stride_col) {
    GGML_UNUSED_VARS(ctx, src0, vy_q8_1, dst, ne00, ne01, ncols_dst, nb01_bytes, y_stride_b32, d_stride_col);
    return false;
}

#endif
