#pragma once

#include "common-reduce.cuh"
#include "common-float.cuh"
#include "common-math.cuh"

#include "fattn-common.cuh"
#include "vecdotq.cuh"
#include "nv130/emu/no_fp4.cuh"

typedef float (*vec_dot_KQ_t)(
    const char * GGML_CUDA_RESTRICT K_c, const void * GGML_CUDA_RESTRICT Q_v, const int * GGML_CUDA_RESTRICT Q_q8 , const void * GGML_CUDA_RESTRICT Q_ds);

template <int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_f16(
    const char * GGML_CUDA_RESTRICT K_c, const void * GGML_CUDA_RESTRICT Q_v, const int * GGML_CUDA_RESTRICT Q_q8 , const void * GGML_CUDA_RESTRICT Q_ds_v) {

    const half2 * K_h2 = (const half2 *) K_c;
    GGML_UNUSED(Q_q8);
    GGML_UNUSED(Q_ds_v);

    constexpr int cpy_nb = ggml_cuda_get_max_cpy_bytes();
    constexpr int cpy_ne = cpy_nb / 4;

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < D/2; k_KQ_0 += nthreads*cpy_ne) {
        __align__(16) half2 tmp[cpy_ne];
        ggml_cuda_memcpy_1<sizeof(tmp)>(tmp, K_h2 + k_KQ_0 + (threadIdx.x % nthreads)*cpy_ne);
#pragma unroll
        for (int k_KQ_1 = 0; k_KQ_1 < cpy_ne; ++k_KQ_1) {
#ifdef V_DOT2_F32_F16_AVAILABLE
            ggml_cuda_mad(sum,                tmp[k_KQ_1] , ((const half2  *) Q_v)[k_KQ_0/nthreads + k_KQ_1]);
#else
            ggml_cuda_mad(sum, __half22float2(tmp[k_KQ_1]), ((const float2 *) Q_v)[k_KQ_0/nthreads + k_KQ_1]);
#endif // V_DOT2_F32_F16_AVAILABLE
        }
    }

    return sum;
}

template <int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_bf16(
    const char * GGML_CUDA_RESTRICT K_c, const void * GGML_CUDA_RESTRICT Q_v, const int * GGML_CUDA_RESTRICT Q_q8 , const void * GGML_CUDA_RESTRICT Q_ds_v) {

    const nv_bfloat162 * K_bf16 = (const nv_bfloat162 *) K_c;
    GGML_UNUSED(Q_q8);
    GGML_UNUSED(Q_ds_v);

    constexpr int cpy_nb = ggml_cuda_get_max_cpy_bytes();
    constexpr int cpy_ne = cpy_nb / 4;

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < D/2; k_KQ_0 += nthreads*cpy_ne) {
        __align__(16) nv_bfloat162 tmp[cpy_ne];
        ggml_cuda_memcpy_1<sizeof(tmp)>(tmp, K_bf16 + k_KQ_0 + (threadIdx.x % nthreads)*cpy_ne);
#pragma unroll
        for (int k_KQ_1 = 0; k_KQ_1 < cpy_ne; ++k_KQ_1) {
#ifdef V_DOT2_F32_F16_AVAILABLE
            // FIXME replace macros in vector FA kernel with templating and use FP32 for BF16
            ggml_cuda_mad(sum, ggml_cuda_cast<float2>(tmp[k_KQ_1]), __half22float2(((const half2 *) Q_v)[k_KQ_0/nthreads + k_KQ_1]));
#else
            ggml_cuda_mad(sum, ggml_cuda_cast<float2>(tmp[k_KQ_1]), ((const float2 *) Q_v)[k_KQ_0/nthreads + k_KQ_1]);
#endif // V_DOT2_F32_F16_AVAILABLE
        }
    }

    return sum;
}

template <int D, int nthreads, bool fast_fp16_hfma2 = false>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_f8_e4m3(
    const char * GGML_CUDA_RESTRICT K_c, const void * GGML_CUDA_RESTRICT Q_v, const int * GGML_CUDA_RESTRICT Q_q8, const void * GGML_CUDA_RESTRICT Q_ds_v) {

    const uint8_t * K_f8 = (const uint8_t *) K_c;
    GGML_UNUSED(Q_q8);
    GGML_UNUSED(Q_ds_v);

#if (NV130 || NV168) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if constexpr (fast_fp16_hfma2) {
        half2 acc0 = make_half2(0.0f, 0.0f);
        half2 acc1 = make_half2(0.0f, 0.0f);
        const half2 * qh2 = (const half2 *) Q_v;
        if constexpr (D % (nthreads * 16) == 0) {
#pragma unroll
            for (int k_KQ_0 = 0; k_KQ_0 < D; k_KQ_0 += nthreads * 16) {
                uint4 u4;
                ggml_cuda_memcpy_1<sizeof(uint4)>(&u4, K_f8 + k_KQ_0 + (threadIdx.x % nthreads) * 16);
                half2 e0, o0, e1, o1, e2, o2, e3, o3;
                no_fp8_e4m3x4_to_half2x2_eo_raw_finite(u4.x, e0, o0);
                no_fp8_e4m3x4_to_half2x2_eo_raw_finite(u4.y, e1, o1);
                no_fp8_e4m3x4_to_half2x2_eo_raw_finite(u4.z, e2, o2);
                no_fp8_e4m3x4_to_half2x2_eo_raw_finite(u4.w, e3, o3);
                const int q_off = k_KQ_0 / (2 * nthreads);
                acc0 = __hfma2(e0, qh2[q_off + 0], acc0);
                acc1 = __hfma2(o0, qh2[q_off + 1], acc1);
                acc0 = __hfma2(e1, qh2[q_off + 2], acc0);
                acc1 = __hfma2(o1, qh2[q_off + 3], acc1);
                acc0 = __hfma2(e2, qh2[q_off + 4], acc0);
                acc1 = __hfma2(o2, qh2[q_off + 5], acc1);
                acc0 = __hfma2(e3, qh2[q_off + 6], acc0);
                acc1 = __hfma2(o3, qh2[q_off + 7], acc1);
            }
        } else if constexpr (D % (nthreads * 8) == 0) {
#pragma unroll
            for (int k_KQ_0 = 0; k_KQ_0 < D; k_KQ_0 += nthreads * 8) {
                uint2 u2;
                ggml_cuda_memcpy_1<sizeof(uint2)>(&u2, K_f8 + k_KQ_0 + (threadIdx.x % nthreads) * 8);
                half2 h0, h1, h2, h3;
                no_fp8_e4m3x4_to_half2x2_raw(u2.x, h0, h1);
                no_fp8_e4m3x4_to_half2x2_raw(u2.y, h2, h3);
                const int q_off = k_KQ_0 / (2 * nthreads);
                acc0 = __hfma2(h0, qh2[q_off + 0], acc0);
                acc1 = __hfma2(h1, qh2[q_off + 1], acc1);
                acc0 = __hfma2(h2, qh2[q_off + 2], acc0);
                acc1 = __hfma2(h3, qh2[q_off + 3], acc1);
            }
        } else {
            static_assert(D % (nthreads * 4) == 0, "bad D");
#pragma unroll
            for (int k_KQ_0 = 0; k_KQ_0 < D; k_KQ_0 += nthreads * 4) {
                uint32_t u;
                ggml_cuda_memcpy_1<sizeof(uint32_t)>(&u, K_f8 + k_KQ_0 + (threadIdx.x % nthreads) * 4);
                half2 h0, h1;
                no_fp8_e4m3x4_to_half2x2_raw(u, h0, h1);
                const int q_off = k_KQ_0 / (2 * nthreads);
                acc0 = __hfma2(h0, qh2[q_off + 0], acc0);
                acc1 = __hfma2(h1, qh2[q_off + 1], acc1);
            }
        }
        const half2 s = __hadd2(acc0, acc1);
        return (__low2float(s) + __high2float(s)) * 4.0f;
    }
#endif

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < D; k_KQ_0 += nthreads*4) {
#if (NV130 || NV168) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        uint32_t u;
        ggml_cuda_memcpy_1<sizeof(u)>(&u, K_f8 + k_KQ_0 + (threadIdx.x % nthreads)*4);
        half2 h0, h1;
        no_fp8_e4m3x4_to_half2x2(u, h0, h1);
        const float2 f0 = __half22float2(h0);
        const float2 f1 = __half22float2(h1);
#ifdef V_DOT2_F32_F16_AVAILABLE
        const half * qh = (const half *) Q_v + k_KQ_0/nthreads;
        sum += f0.x * __half2float(qh[0]) + f0.y * __half2float(qh[1])
             + f1.x * __half2float(qh[2]) + f1.y * __half2float(qh[3]);
#else
        const float * qf = (const float *) Q_v + k_KQ_0/nthreads;
        sum += f0.x * qf[0] + f0.y * qf[1] + f1.x * qf[2] + f1.y * qf[3];
#endif // V_DOT2_F32_F16_AVAILABLE
#elif NV134 && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        // NV134 (sm_61) has 1:64 crippled FP16: use raw unpack + F32 multiply (zero __hmul2).
        uint32_t u;
        ggml_cuda_memcpy_1<sizeof(u)>(&u, K_f8 + k_KQ_0 + (threadIdx.x % nthreads)*4);
        half2 h0, h1;
        no_fp8_e4m3x4_to_half2x2_raw(u, h0, h1);
        const float2 f0 = __half22float2(h0);
        const float2 f1 = __half22float2(h1);
        const float * qf = (const float *) Q_v + k_KQ_0/nthreads;
        sum += f0.x * qf[0] + f0.y * qf[1] + f1.x * qf[2] + f1.y * qf[3];
#else
        uint8_t tmp[4];
        ggml_cuda_memcpy_1<sizeof(tmp)>(tmp, K_f8 + k_KQ_0 + (threadIdx.x % nthreads)*4);
#pragma unroll
        for (int k_KQ_1 = 0; k_KQ_1 < 4; ++k_KQ_1) {
            const float k = ggml_cuda_f8_e4m3_to_fp32(tmp[k_KQ_1]);
#ifdef V_DOT2_F32_F16_AVAILABLE
            sum += k * __half2float(((const half *) Q_v)[k_KQ_0/nthreads + k_KQ_1]);
#else
            sum += k * ((const float *) Q_v)[k_KQ_0/nthreads + k_KQ_1];
#endif // V_DOT2_F32_F16_AVAILABLE
        }
#endif
    }

#if NV134 && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    return sum * 256.0f;
#else
    return sum;
#endif
}

#if NV134 && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
template <int D, int nthreads, int ncols>
static __device__ __forceinline__ void vec_dot_fattn_vec_KQ_f8_e4m3_multi_f32(
    const char * GGML_CUDA_RESTRICT K_c, const float2 (&Q_reg)[ncols][(D/2)/nthreads], float (&sums)[ncols]) {
    static_assert(D % (nthreads * 16) == 0, "bad D");
    const uint8_t * K_f8 = (const uint8_t *) K_c;
#pragma unroll
    for (int j = 0; j < ncols; ++j) {
        sums[j] = 0.0f;
    }
#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < D; k_KQ_0 += nthreads * 16) {
        uint4 u4;
        ggml_cuda_memcpy_1<sizeof(uint4)>(&u4, K_f8 + k_KQ_0 + (threadIdx.x % nthreads) * 16);
        half2 h[8];
        no_fp8_e4m3x4_to_half2x2_eo_raw_finite(u4.x, h[0], h[1]);
        no_fp8_e4m3x4_to_half2x2_eo_raw_finite(u4.y, h[2], h[3]);
        no_fp8_e4m3x4_to_half2x2_eo_raw_finite(u4.z, h[4], h[5]);
        no_fp8_e4m3x4_to_half2x2_eo_raw_finite(u4.w, h[6], h[7]);
        float2 kf[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            kf[i] = __half22float2(h[i]);
        }
        const int q_off = k_KQ_0 / (2 * nthreads);
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
            float acc = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc += kf[i].x * Q_reg[j][q_off + i].x + kf[i].y * Q_reg[j][q_off + i].y;
            }
            sums[j] += acc;
        }
    }
}
#endif

template <int D, int nthreads, int ncols>
static __device__ __forceinline__ void vec_dot_fattn_vec_KQ_f8_e4m3_multi_hfma2(
    const char * GGML_CUDA_RESTRICT K_c, const half2 (&Q_reg)[ncols][(D/2)/nthreads], float (&sums)[ncols]) {
#if (NV130 || NV168) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const uint8_t * K_f8 = (const uint8_t *) K_c;
    half2 acc0[ncols], acc1[ncols];
#pragma unroll
    for (int j = 0; j < ncols; ++j) {
        acc0[j] = make_half2(0.0f, 0.0f);
        acc1[j] = make_half2(0.0f, 0.0f);
    }
    if constexpr (D % (nthreads * 16) == 0) {
#pragma unroll
        for (int k_KQ_0 = 0; k_KQ_0 < D; k_KQ_0 += nthreads * 16) {
            uint4 u4;
            ggml_cuda_memcpy_1<sizeof(uint4)>(&u4, K_f8 + k_KQ_0 + (threadIdx.x % nthreads) * 16);
            half2 e0, o0, e1, o1, e2, o2, e3, o3;
            no_fp8_e4m3x4_to_half2x2_eo_raw_finite(u4.x, e0, o0);
            no_fp8_e4m3x4_to_half2x2_eo_raw_finite(u4.y, e1, o1);
            no_fp8_e4m3x4_to_half2x2_eo_raw_finite(u4.z, e2, o2);
            no_fp8_e4m3x4_to_half2x2_eo_raw_finite(u4.w, e3, o3);
            const int q_off = k_KQ_0 / (2 * nthreads);
#pragma unroll
            for (int j = 0; j < ncols; ++j) {
                acc0[j] = __hfma2(e0, Q_reg[j][q_off + 0], acc0[j]);
                acc1[j] = __hfma2(o0, Q_reg[j][q_off + 1], acc1[j]);
                acc0[j] = __hfma2(e1, Q_reg[j][q_off + 2], acc0[j]);
                acc1[j] = __hfma2(o1, Q_reg[j][q_off + 3], acc1[j]);
                acc0[j] = __hfma2(e2, Q_reg[j][q_off + 4], acc0[j]);
                acc1[j] = __hfma2(o2, Q_reg[j][q_off + 5], acc1[j]);
                acc0[j] = __hfma2(e3, Q_reg[j][q_off + 6], acc0[j]);
                acc1[j] = __hfma2(o3, Q_reg[j][q_off + 7], acc1[j]);
            }
        }
    } else {
        static_assert(D % (nthreads * 8) == 0, "bad D");
#pragma unroll
        for (int k_KQ_0 = 0; k_KQ_0 < D; k_KQ_0 += nthreads * 8) {
            uint2 u2;
            ggml_cuda_memcpy_1<sizeof(uint2)>(&u2, K_f8 + k_KQ_0 + (threadIdx.x % nthreads) * 8);
            half2 h0, h1, h2, h3;
            no_fp8_e4m3x4_to_half2x2_raw(u2.x, h0, h1);
            no_fp8_e4m3x4_to_half2x2_raw(u2.y, h2, h3);
            const int q_off = k_KQ_0 / (2 * nthreads);
#pragma unroll
            for (int j = 0; j < ncols; ++j) {
                acc0[j] = __hfma2(h0, Q_reg[j][q_off + 0], acc0[j]);
                acc1[j] = __hfma2(h1, Q_reg[j][q_off + 1], acc1[j]);
                acc0[j] = __hfma2(h2, Q_reg[j][q_off + 2], acc0[j]);
                acc1[j] = __hfma2(h3, Q_reg[j][q_off + 3], acc1[j]);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < ncols; ++j) {
        const half2 s = __hadd2(acc0[j], acc1[j]);
        sums[j] = (__low2float(s) + __high2float(s)) * 4.0f;
    }
#else
    GGML_UNUSED_VARS(K_c, Q_reg, sums);
#endif
}

template<int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_q4_0(
    const char * GGML_CUDA_RESTRICT K_c, const void * GGML_CUDA_RESTRICT Q_v, const int * GGML_CUDA_RESTRICT Q_q8, const void * GGML_CUDA_RESTRICT Q_ds_v) {

    const block_q4_0 * K_q4_0 = (const block_q4_0 *) K_c;
    GGML_UNUSED(Q_v);

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < int(D/sizeof(int)); k_KQ_0 += nthreads) {
        const int k_KQ = k_KQ_0 + (nthreads == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads);

        const int ib    = k_KQ /  QI8_1;
        const int iqs4  = k_KQ %  QI4_0;
        const int shift = k_KQ & (QI8_1/2);

        int v;
        ggml_cuda_memcpy_1<sizeof(int), 2>(&v, K_q4_0[ib].qs + sizeof(int)*iqs4);
        v = (v >> shift) & 0x0F0F0F0F;
        const int u = Q_q8[k_KQ_0/nthreads];

        const int sumi = ggml_cuda_dp4a(v, u, 0);

        const float2 Q_ds = ((const float2 *) Q_ds_v)[k_KQ_0/nthreads];
        sum += __half2float(K_q4_0[ib].d) * (sumi*Q_ds.x - (8/QI8_1)*Q_ds.y);
    }

    return sum;
}

template<int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_q4_1(
    const char * GGML_CUDA_RESTRICT K_c, const void * GGML_CUDA_RESTRICT Q_v, const int * GGML_CUDA_RESTRICT Q_q8, const void * GGML_CUDA_RESTRICT Q_ds_v) {

    const block_q4_1 * K_q4_1 = (const block_q4_1 *) K_c;
    GGML_UNUSED(Q_v);

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < int(D/sizeof(int)); k_KQ_0 += nthreads) {
        const int k_KQ = k_KQ_0 + (nthreads == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads);

        const int ib    = k_KQ /  QI8_1;
        const int iqs4  = k_KQ %  QI4_1;
        const int shift = k_KQ & (QI8_1/2);

        int v;
        ggml_cuda_memcpy_1<sizeof(int)>(&v, K_q4_1[ib].qs + sizeof(int)*iqs4);
        v = (v >> shift) & 0x0F0F0F0F;
        const int u = Q_q8[k_KQ_0/nthreads];

        const int sumi = ggml_cuda_dp4a(v, u, 0);

        const float2 K_dm = __half22float2(K_q4_1[ib].dm);
        const float2 Q_ds = ((const float2 *) Q_ds_v)[k_KQ_0/nthreads];

        sum += K_dm.x*Q_ds.x*sumi + K_dm.y*Q_ds.y/QI8_1;
    }

    return sum;
}

template<int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_q5_0(
    const char * GGML_CUDA_RESTRICT K_c, const void * GGML_CUDA_RESTRICT Q_v, const int * GGML_CUDA_RESTRICT Q_q8, const void * GGML_CUDA_RESTRICT Q_ds_v) {

    const block_q5_0 * K_q5_0 = (const block_q5_0 *) K_c;
    GGML_UNUSED(Q_v);

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < int(D/sizeof(int)); k_KQ_0 += nthreads) {
        const int k_KQ = k_KQ_0 + (nthreads == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads);

        const int ib    = k_KQ /  QI8_1;
        const int iqs4  = k_KQ %  QI5_0;
        const int iqs8  = k_KQ %  QI8_1;
        const int shift = k_KQ & (QI8_1/2);

        int v;
        ggml_cuda_memcpy_1<sizeof(int), 2>(&v, K_q5_0[ib].qs + sizeof(int)*iqs4);
        v = (v >> shift) & 0x0F0F0F0F;

        {
            int vh;
            ggml_cuda_memcpy_1<sizeof(int), 2>(&vh, K_q5_0[ib].qh);
            vh >>= iqs8 * QI5_0;

            v |= (vh <<  4) & 0x00000010; // 0 ->  4
            v |= (vh << 11) & 0x00001000; // 1 -> 12
            v |= (vh << 18) & 0x00100000; // 2 -> 20
            v |= (vh << 25) & 0x10000000; // 3 -> 28
        }

        const int u = Q_q8[k_KQ_0/nthreads];

        const int sumi = ggml_cuda_dp4a(v, u, 0);

        const float2 Q_ds = ((const float2 *) Q_ds_v)[k_KQ_0/nthreads];

        sum += __half2float(K_q5_0[ib].d) * (sumi*Q_ds.x - (16/QI8_1)*Q_ds.y);
    }

    return sum;
}

template<int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_q5_1(
    const char * GGML_CUDA_RESTRICT K_c, const void * GGML_CUDA_RESTRICT Q_v, const int * GGML_CUDA_RESTRICT Q_q8, const void * GGML_CUDA_RESTRICT Q_ds_v) {

    const block_q5_1 * K_q5_1 = (const block_q5_1 *) K_c;
    GGML_UNUSED(Q_v);

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < int(D/sizeof(int)); k_KQ_0 += nthreads) {
        const int k_KQ = k_KQ_0 + (nthreads == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads);

        const int ib    = k_KQ /  QI8_1;
        const int iqs4  = k_KQ %  QI5_1;
        const int iqs8  = k_KQ %  QI8_1;
        const int shift = k_KQ & (QI8_1/2);

        int v;
        ggml_cuda_memcpy_1<sizeof(int)>(&v, K_q5_1[ib].qs + sizeof(int)*iqs4);
        v = (v >> shift) & 0x0F0F0F0F;

        {
            int vh;
            ggml_cuda_memcpy_1<sizeof(int)>(&vh, K_q5_1[ib].qh);
            vh >>= iqs8 * QI5_0;

            v |= (vh <<  4) & 0x00000010; // 0 ->  4
            v |= (vh << 11) & 0x00001000; // 1 -> 12
            v |= (vh << 18) & 0x00100000; // 2 -> 20
            v |= (vh << 25) & 0x10000000; // 3 -> 28
        }

        const int u = Q_q8[k_KQ_0/nthreads];

        const int sumi = ggml_cuda_dp4a(v, u, 0);

        const float2 K_dm = __half22float2(K_q5_1[ib].dm);
        const float2 Q_ds = ((const float2 *) Q_ds_v)[k_KQ_0/nthreads];

        sum += K_dm.x*Q_ds.x*sumi + K_dm.y*Q_ds.y/QI8_1;
    }

    return sum;
}

template <int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_q8_0(
    const char * GGML_CUDA_RESTRICT K_c, const void * GGML_CUDA_RESTRICT Q_v, const int * GGML_CUDA_RESTRICT Q_q8, const void * GGML_CUDA_RESTRICT Q_ds_v) {

    const block_q8_0 * K_q8_0 = (const block_q8_0 *) K_c;
    GGML_UNUSED(Q_v);

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < int(D/sizeof(int)); k_KQ_0 += nthreads) {
        const int k_KQ = k_KQ_0 + (nthreads == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads);

        const int ib  = k_KQ / QI8_0;
        const int iqs = k_KQ % QI8_0;

        int v;
        ggml_cuda_memcpy_1<sizeof(v), 2>(&v, K_q8_0[ib].qs + 4*iqs);

        const float2 * Q_ds = (const float2 *) Q_ds_v;
        const float Q_d = Q_ds[k_KQ_0/nthreads].x;

        sum += vec_dot_q8_0_q8_1_impl<float, 1>(&v, &Q_q8[k_KQ_0/nthreads], K_q8_0[ib].d, Q_d);
    }

    return sum;
}

template <typename Tds, int ni>
static __device__ __forceinline__ void quantize_q8_1_to_shared(
    const float * GGML_CUDA_RESTRICT x, const float scale, int * GGML_CUDA_RESTRICT yq32, void * GGML_CUDA_RESTRICT yds) {

    float vals[sizeof(int)] = {0.0f};
#pragma unroll
    for (int l = 0; l < int(sizeof(int)); ++l) {
        vals[l] = (ni == WARP_SIZE || threadIdx.x < ni) ? scale * x[4*threadIdx.x + l] : 0.0f;
    }

    float amax = fabsf(vals[0]);
    float sum  = vals[0];
#pragma unroll
    for (int l = 1; l < int(sizeof(int)); ++l) {
        amax = fmaxf(amax, fabsf(vals[l]));
        sum += vals[l];
    }
#pragma unroll
    for (int mask = QI8_1/2; mask > 0; mask >>= 1) {
        amax = fmaxf(amax, ggml_cuda_shfl_xor(amax, mask, 32));
        sum +=             ggml_cuda_shfl_xor(sum,  mask, 32);
    }

    const float d = amax / 127;
    int q32 = 0;
    int8_t * q8 = (int8_t *) &q32;

    if (d != 0.0f) {
#pragma unroll
        for (int l = 0; l < int(sizeof(int)); ++l) {
            q8[l] = roundf(vals[l] / d);
        }
    }

    yq32[threadIdx.x] = q32;
    if (threadIdx.x % QI8_1 == 0 && (ni == WARP_SIZE || threadIdx.x < ni)) {
        if (std::is_same<Tds, half2>::value) {
            ((half2  *) yds)[threadIdx.x/QI8_1] =  make_half2(d, sum);
        } else {
            ((float2 *) yds)[threadIdx.x/QI8_1] = make_float2(d, sum);
        }
    }
}

template <int D, int nthreads, int ncols>
static __device__ __forceinline__ void vec_dot_fattn_vec_KQ_nvfp4_multi_hfma2(
    const char * GGML_CUDA_RESTRICT K_c, const half2 (&Q_reg)[ncols][(D/2)/nthreads], float (&sums)[ncols]) {
#if (NV130 || NV168) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    static_assert(D % (nthreads * 16) == 0, "bad D");
    const block_nvfp4 * K_nvfp4 = (const block_nvfp4 *) K_c;
#pragma unroll
    for (int j = 0; j < ncols; ++j) {
        sums[j] = 0.0f;
    }
#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < D; k_KQ_0 += nthreads * 16) {
        const int k_KQ = k_KQ_0 + (threadIdx.x % nthreads) * 16;
        const int ib   = k_KQ / QK_NVFP4;
        const int sub  = (k_KQ / QK_NVFP4_SUB) & 3;

        uint2 u2;
        // block_nvfp4 is 36 bytes (4-byte aligned).
        ggml_cuda_memcpy_1<sizeof(uint2), 4>(&u2, K_nvfp4[ib].qs + sub * (QK_NVFP4_SUB / 2));

        half2 w0, w1, w2, w3, w4, w5, w6, w7;
        no_fp4_e2m1x8_to_half2x4_raw(u2.x, w0, w1, w4, w5);
        no_fp4_e2m1x8_to_half2x4_raw(u2.y, w2, w3, w6, w7);

        // Q_reg is pre-scaled by scale * 2^8; w_raw is * 2^-14 -> multiply sub-block sum by d * 2^6.
        const float d = no_fp4_ue4m3_to_float(K_nvfp4[ib].d[sub]) * 64.0f;
        const int q_off = k_KQ_0 / (2 * nthreads);
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
            half2 acc0 = __hfma2(w0, Q_reg[j][q_off + 0], make_half2(0.0f, 0.0f));
            half2 acc1 = __hfma2(w1, Q_reg[j][q_off + 1], make_half2(0.0f, 0.0f));
            acc0 = __hfma2(w2, Q_reg[j][q_off + 2], acc0);
            acc1 = __hfma2(w3, Q_reg[j][q_off + 3], acc1);
            acc0 = __hfma2(w4, Q_reg[j][q_off + 4], acc0);
            acc1 = __hfma2(w5, Q_reg[j][q_off + 5], acc1);
            acc0 = __hfma2(w6, Q_reg[j][q_off + 6], acc0);
            acc1 = __hfma2(w7, Q_reg[j][q_off + 7], acc1);
            const half2 s = __hadd2(acc0, acc1);
            sums[j] += (__low2float(s) + __high2float(s)) * d;
        }
    }
#else
    GGML_UNUSED_VARS(K_c, Q_reg, sums);
#endif
}

#if NV134 && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
template <int D, int nthreads, int ncols>
static __device__ __forceinline__ void vec_dot_fattn_vec_KQ_nvfp4_multi_f32(
    const char * GGML_CUDA_RESTRICT K_c, const float2 (&Q_reg)[ncols][(D/2)/nthreads], float (&sums)[ncols]) {
    static_assert(D % (nthreads * 16) == 0, "bad D");
    const block_nvfp4 * K_nvfp4 = (const block_nvfp4 *) K_c;
#pragma unroll
    for (int j = 0; j < ncols; ++j) {
        sums[j] = 0.0f;
    }
#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < D; k_KQ_0 += nthreads * 16) {
        const int k_KQ = k_KQ_0 + (threadIdx.x % nthreads) * 16;
        const int ib   = k_KQ / QK_NVFP4;
        const int sub  = (k_KQ / QK_NVFP4_SUB) & 3;

        uint2 u2;
        // block_nvfp4 is 36 bytes (4-byte aligned).
        ggml_cuda_memcpy_1<sizeof(uint2), 4>(&u2, K_nvfp4[ib].qs + sub * (QK_NVFP4_SUB / 2));

        half2 h[8];
        no_fp4_e2m1x8_to_half2x4_raw(u2.x, h[0], h[1], h[4], h[5]);
        no_fp4_e2m1x8_to_half2x4_raw(u2.y, h[2], h[3], h[6], h[7]);
        float2 kf[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            kf[i] = __half22float2(h[i]);
        }

        // w_raw is * 2^-14; fold 2^14 into the FP32 sub-block scale.
        const float d = no_fp4_ue4m3_to_float(K_nvfp4[ib].d[sub]) * 16384.0f;
        const int q_off = k_KQ_0 / (2 * nthreads);
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
            float acc = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc += kf[i].x * Q_reg[j][q_off + i].x + kf[i].y * Q_reg[j][q_off + i].y;
            }
            sums[j] += acc * d;
        }
    }
}
#endif

template <int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_nvfp4(
    const char * GGML_CUDA_RESTRICT K_c, const void * GGML_CUDA_RESTRICT Q_v, const int * GGML_CUDA_RESTRICT Q_q8, const void * GGML_CUDA_RESTRICT Q_ds_v) {
    const block_nvfp4 * K_nvfp4 = (const block_nvfp4 *) K_c;
    GGML_UNUSED(Q_q8);
    GGML_UNUSED(Q_ds_v);

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < D; k_KQ_0 += nthreads*4) {
        const int k_KQ  = k_KQ_0 + (nthreads == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads)*4;
        const int ib    = k_KQ / QK_NVFP4;
        const int inb   = k_KQ % QK_NVFP4;
        const int sub   = inb  / QK_NVFP4_SUB;
        const int ins   = inb  % QK_NVFP4_SUB;
        const int j0    = ins  % (QK_NVFP4_SUB / 2);
        const int shift = (ins / (QK_NVFP4_SUB / 2)) * 4;

        uint32_t q4;
        ggml_cuda_memcpy_1<sizeof(q4)>(&q4, K_nvfp4[ib].qs + sub*(QK_NVFP4_SUB / 2) + j0);
        q4 >>= shift;

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(FP16_AVAILABLE)
        // Register-only E2M1 unpack avoids per-nibble LDG.E.CI.U8 + I2F from kvalues_mxfp4.
        const uint32_t u_lo = ((q4 << 4) & 0x80808080u) | ((q4 << 1) & 0x0E0E0E0Eu);
        const uint32_t r01  = __byte_perm(u_lo, 0u, 0x1404u);
        const uint32_t r23  = __byte_perm(u_lo, 0u, 0x3424u);
        const float2 f01    = __half22float2(*reinterpret_cast<const half2 *>(&r01));
        const float2 f23    = __half22float2(*reinterpret_cast<const half2 *>(&r23));
        const float d       = no_fp4_ue4m3_to_float(K_nvfp4[ib].d[sub]) * 16384.0f;
        const float k0 = f01.x, k1 = f01.y, k2 = f23.x, k3 = f23.y;
#else
        const float d  = ggml_cuda_ue4m3_to_fp32(K_nvfp4[ib].d[sub]);
        const float k0 = kvalues_mxfp4[(q4 >>  0) & 0x0F];
        const float k1 = kvalues_mxfp4[(q4 >>  8) & 0x0F];
        const float k2 = kvalues_mxfp4[(q4 >> 16) & 0x0F];
        const float k3 = kvalues_mxfp4[(q4 >> 24) & 0x0F];
#endif

#ifdef V_DOT2_F32_F16_AVAILABLE
        const half * qh = (const half *) Q_v + k_KQ_0/nthreads;
        sum += d * (k0 * __half2float(qh[0]) + k1 * __half2float(qh[1]) +
                    k2 * __half2float(qh[2]) + k3 * __half2float(qh[3]));
#else
        const float * qf = (const float *) Q_v + k_KQ_0/nthreads;
        sum += d * (k0 * qf[0] + k1 * qf[1] + k2 * qf[2] + k3 * qf[3]);
#endif // V_DOT2_F32_F16_AVAILABLE
    }

    return sum;
}



template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_f16(const void * GGML_CUDA_RESTRICT vx, void * GGML_CUDA_RESTRICT dst, const int64_t i0) {
    if constexpr (std::is_same_v<T, half>) {
        ggml_cuda_memcpy_1<ne*sizeof(half)>(dst, (const half *) vx + i0);
    } else if constexpr (std::is_same_v<T, float>) {
        static_assert(ne % 2 == 0, "bad ne");
        __align__(16) half2 tmp[ne/2];
        ggml_cuda_memcpy_1<ne*sizeof(half)>(tmp, (const half *) vx + i0);
        float2 * dst_f2 = (float2 *) dst;
#pragma unroll
        for (int l = 0; l < ne/2; ++l) {
            dst_f2[l] = __half22float2(tmp[l]);
        }
    } else {
        static_assert(std::is_same_v<T, void>, "unsupported type");
    }
}

template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_bf16(const void * GGML_CUDA_RESTRICT vx, void * GGML_CUDA_RESTRICT dst, const int64_t i0) {
    static_assert(std::is_same_v<T, float>, "BF16 V dequantization only supports float output");
    static_assert(ne % 2 == 0, "bad ne");
    __align__(16) nv_bfloat162 tmp[ne/2];
    ggml_cuda_memcpy_1<ne*sizeof(nv_bfloat16)>(tmp, (const nv_bfloat16 *) vx + i0);
    float2 * dst_f2 = (float2 *) dst;
#pragma unroll
    for (int l = 0; l < ne/2; ++l) {
        dst_f2[l] = ggml_cuda_cast<float2>(tmp[l]);
    }
}

template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_f8_e4m3(const void * GGML_CUDA_RESTRICT vx, void * GGML_CUDA_RESTRICT dst, const int64_t i0) {
    static_assert(ne == 2 || ne == 4 || ne == 8, "bad ne");
    static_assert(std::is_same_v<T, half> || std::is_same_v<T, float>, "unsupported type");
#if (NV130 || NV168) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if constexpr (ne == 2) {
        uint16_t u16;
        ggml_cuda_memcpy_1<sizeof(u16)>(&u16, (const ggml_fp8_e4m3_t *) vx + i0);
        const half2 h = no_fp8_e4m3x2_to_half2(u16);
        if constexpr (std::is_same_v<T, half>) {
            ((half2 *) dst)[0] = h;
        } else {
            ((float2 *) dst)[0] = __half22float2(h);
        }
        return;
    } else if constexpr (ne == 4) {
        uint32_t u32;
        ggml_cuda_memcpy_1<sizeof(u32)>(&u32, (const ggml_fp8_e4m3_t *) vx + i0);
        half2 h0, h1;
        no_fp8_e4m3x4_to_half2x2(u32, h0, h1);
        if constexpr (std::is_same_v<T, half>) {
            ((half2 *) dst)[0] = h0;
            ((half2 *) dst)[1] = h1;
        } else {
            ((float2 *) dst)[0] = __half22float2(h0);
            ((float2 *) dst)[1] = __half22float2(h1);
        }
        return;
    } else {
        uint2 u2;
        ggml_cuda_memcpy_1<sizeof(uint2)>(&u2, (const ggml_fp8_e4m3_t *) vx + i0);
        half2 h0, h1, h2, h3;
        no_fp8_e4m3x4_to_half2x2(u2.x, h0, h1);
        no_fp8_e4m3x4_to_half2x2(u2.y, h2, h3);
        if constexpr (std::is_same_v<T, half>) {
            ((half2 *) dst)[0] = h0;
            ((half2 *) dst)[1] = h1;
            ((half2 *) dst)[2] = h2;
            ((half2 *) dst)[3] = h3;
        } else {
            ((float2 *) dst)[0] = __half22float2(h0);
            ((float2 *) dst)[1] = __half22float2(h1);
            ((float2 *) dst)[2] = __half22float2(h2);
            ((float2 *) dst)[3] = __half22float2(h3);
        }
        return;
    }
#elif NV134 && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    // NV134 (sm_61) has 1:64 crippled FP16: raw unpack + F32 scale (zero __hmul2).
    if constexpr (std::is_same_v<T, float>) {
        if constexpr (ne == 2) {
            uint16_t u16;
            ggml_cuda_memcpy_1<sizeof(u16)>(&u16, (const ggml_fp8_e4m3_t *) vx + i0);
            const float2 f = __half22float2(no_fp8_e4m3x2_to_half2_raw(u16));
            ((float2 *) dst)[0] = make_float2(f.x * 256.0f, f.y * 256.0f);
            return;
        } else if constexpr (ne == 4) {
            uint32_t u32;
            ggml_cuda_memcpy_1<sizeof(u32)>(&u32, (const ggml_fp8_e4m3_t *) vx + i0);
            half2 h0, h1;
            no_fp8_e4m3x4_to_half2x2_raw(u32, h0, h1);
            const float2 f0 = __half22float2(h0);
            const float2 f1 = __half22float2(h1);
            ((float2 *) dst)[0] = make_float2(f0.x * 256.0f, f0.y * 256.0f);
            ((float2 *) dst)[1] = make_float2(f1.x * 256.0f, f1.y * 256.0f);
            return;
        } else {
            uint2 u2;
            ggml_cuda_memcpy_1<sizeof(uint2)>(&u2, (const ggml_fp8_e4m3_t *) vx + i0);
            half2 h0, h1, h2, h3;
            no_fp8_e4m3x4_to_half2x2_raw(u2.x, h0, h1);
            no_fp8_e4m3x4_to_half2x2_raw(u2.y, h2, h3);
            const float2 f0 = __half22float2(h0);
            const float2 f1 = __half22float2(h1);
            const float2 f2 = __half22float2(h2);
            const float2 f3 = __half22float2(h3);
            ((float2 *) dst)[0] = make_float2(f0.x * 256.0f, f0.y * 256.0f);
            ((float2 *) dst)[1] = make_float2(f1.x * 256.0f, f1.y * 256.0f);
            ((float2 *) dst)[2] = make_float2(f2.x * 256.0f, f2.y * 256.0f);
            ((float2 *) dst)[3] = make_float2(f3.x * 256.0f, f3.y * 256.0f);
            return;
        }
    }
    ggml_fp8_e4m3_t tmp[ne];
    ggml_cuda_memcpy_1<sizeof(tmp)>(tmp, (const ggml_fp8_e4m3_t *) vx + i0);
#pragma unroll
    for (int l = 0; l < ne; ++l) {
        ((T *) dst)[l] = ggml_cuda_cast<T>(tmp[l]);
    }
#else
    ggml_fp8_e4m3_t tmp[ne];
    ggml_cuda_memcpy_1<sizeof(tmp)>(tmp, (const ggml_fp8_e4m3_t *) vx + i0);

#pragma unroll
    for (int l = 0; l < ne; ++l) {
        ((T *) dst)[l] = ggml_cuda_cast<T>(tmp[l]);
    }
#endif
}

template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_q4_1(const void * GGML_CUDA_RESTRICT vx, void * GGML_CUDA_RESTRICT dst, const int64_t i0) {
    const block_q4_1 * x = (const block_q4_1 *) vx;

    const int64_t ib    =  i0          /  QK4_1;
    const int     iqs   =  i0          % (QK4_1/2);
    const int     shift = (i0 % QK4_1) / (QK4_1/2);

    int q;
    static_assert(ne == 2 || ne == 4, "bad ne");
    ggml_cuda_memcpy_1<ne>(&q, x[ib].qs + iqs);
    q >>= 4*shift;
    q &= 0x0F0F0F0F;

    const int8_t * q8 = (const int8_t *) &q;

    if constexpr (std::is_same_v<T, half>) {
#ifdef FP16_AVAILABLE
        const half2 dm = x[ib].dm;
        const half2 d  = __half2half2( __low2half(dm));
        const half2 m  = __half2half2(__high2half(dm));

#pragma unroll
        for (int l0 = 0; l0 < ne; l0 += 2) {
            ((half2 *) dst)[l0/2] = d * make_half2(q8[l0 + 0], q8[l0 + 1]) + m;
        }
#else
        NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
    } else if constexpr (std::is_same_v<T, float>) {
        const float2 dm = __half22float2(x[ib].dm);

#pragma unroll
        for (int l = 0; l < ne; ++l) {
            ((float *) dst)[l] = dm.x * q8[l] + dm.y;
        }
    } else {
        static_assert(std::is_same_v<T, void>, "bad type");
    }
}

template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_q5_0(const void * GGML_CUDA_RESTRICT vx, void * GGML_CUDA_RESTRICT dst, const int64_t i0) {
    const block_q5_0 * x = (const block_q5_0 *) vx;

    const int64_t ib    =  i0          /  QK5_0;
    const int     idq   =  i0          %  QK5_0;
    const int     iqs   =  i0          % (QK5_0/2);
    const int     shift = (i0 % QK5_0) / (QK5_0/2);

    int q;
    static_assert(ne == 2 || ne == 4, "bad ne");
    ggml_cuda_memcpy_1<ne, 2>(&q, x[ib].qs + iqs);
    q >>= 4*shift;
    q &= 0x0F0F0F0F;

    {
        int qh;
        ggml_cuda_memcpy_1<ne, 2>(&qh, x[ib].qh);
#pragma unroll
        for (int l = 0; l < ne; ++l) {
            q |= ((qh >> (idq + l)) & 0x00000001) << (8*l + 4);
        }
    }

    q = __vsub4(q, 0x10101010);

    const int8_t * q8 = (const int8_t *) &q;

    if constexpr (std::is_same_v<T, half>) {
#ifdef FP16_AVAILABLE
        const half2 d = __half2half2(x[ib].d);

#pragma unroll
        for (int l0 = 0; l0 < ne; l0 += 2) {
            ((half2 *) dst)[l0/2] = d * make_half2(q8[l0 + 0], q8[l0 + 1]);
        }
#else
        NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
    } else if constexpr (std::is_same_v<T, float>) {
        const float d = x[ib].d;

#pragma unroll
        for (int l = 0; l < ne; ++l) {
            ((float *) dst)[l] = d * q8[l];
        }
    } else {
        static_assert(std::is_same_v<T, void>, "bad type");
    }
}

template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_q5_1(const void * GGML_CUDA_RESTRICT vx, void * GGML_CUDA_RESTRICT dst, const int64_t i0) {
    const block_q5_1 * x = (const block_q5_1 *) vx;

    const int64_t ib    =  i0          /  QK5_1;
    const int     idq   =  i0          %  QK5_1;
    const int     iqs   =  i0          % (QK5_1/2);
    const int     shift = (i0 % QK5_1) / (QK5_1/2);

    int q;
    static_assert(ne == 2 || ne == 4, "bad ne");
    ggml_cuda_memcpy_1<ne>(&q, x[ib].qs + iqs);
    q >>= 4*shift;
    q &= 0x0F0F0F0F;

    {
        int qh;
        ggml_cuda_memcpy_1<ne>(&qh, x[ib].qh);
#pragma unroll
        for (int l = 0; l < ne; ++l) {
            q |= ((qh >> (idq + l)) & 0x00000001) << (8*l + 4);
        }
    }

    const int8_t * q8 = (const int8_t *) &q;

    if constexpr (std::is_same_v<T, half>) {
#ifdef FP16_AVAILABLE
        const half2 dm = x[ib].dm;
        const half2 d  = __half2half2( __low2half(dm));
        const half2 m  = __half2half2(__high2half(dm));

#pragma unroll
        for (int l0 = 0; l0 < ne; l0 += 2) {
            ((half2 *) dst)[l0/2] = d * make_half2(q8[l0 + 0], q8[l0 + 1]) + m;
        }
#else
        NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
    } else if constexpr (std::is_same_v<T, float>) {
        const float2 dm = __half22float2(x[ib].dm);

#pragma unroll
        for (int l = 0; l < ne; ++l) {
            ((float *) dst)[l] = dm.x * q8[l] + dm.y;
        }
    } else {
        static_assert(std::is_same_v<T, void>, "bad type");
    }
}

template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_nvfp4(const void * GGML_CUDA_RESTRICT vx, void * GGML_CUDA_RESTRICT dst, const int64_t i0) {
    static_assert(ne == 2 || ne == 4 || ne == 8, "bad ne");
    static_assert(std::is_same_v<T, half> || std::is_same_v<T, float>, "unsupported type");
    const block_nvfp4 * x = (const block_nvfp4 *) vx;

    const int64_t ib    = i0 / QK_NVFP4;
    const int     inb   = i0 % QK_NVFP4;
    const int     sub   = inb / QK_NVFP4_SUB;
    const int     ins   = inb % QK_NVFP4_SUB;
    const int     j0    = ins % (QK_NVFP4_SUB / 2);
    const int     shift = (ins / (QK_NVFP4_SUB / 2)) * 4;

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(FP16_AVAILABLE)
    if constexpr (std::is_same_v<T, float> && (ne == 4 || ne == 8)) {
        // Register-only E2M1 unpack avoids per-nibble LDG.E.CI.U8 + I2F from kvalues_mxfp4.
        const float d = no_fp4_ue4m3_to_float(x[ib].d[sub]) * 16384.0f;
#pragma unroll
        for (int c = 0; c < ne / 4; ++c) {
            uint32_t q4;
            ggml_cuda_memcpy_1<sizeof(q4)>(&q4, x[ib].qs + sub * (QK_NVFP4_SUB / 2) + j0 + c * 4);
            q4 >>= shift;
            const uint32_t u_lo = ((q4 << 4) & 0x80808080u) | ((q4 << 1) & 0x0E0E0E0Eu);
            const uint32_t r01  = __byte_perm(u_lo, 0u, 0x1404u);
            const uint32_t r23  = __byte_perm(u_lo, 0u, 0x3424u);
            const float2 f01    = __half22float2(*reinterpret_cast<const half2 *>(&r01));
            const float2 f23    = __half22float2(*reinterpret_cast<const half2 *>(&r23));
            ((float2 *) dst)[c * 2 + 0] = make_float2(f01.x * d, f01.y * d);
            ((float2 *) dst)[c * 2 + 1] = make_float2(f23.x * d, f23.y * d);
        }
        return;
    }
#endif

    uint8_t qs[ne];
    ggml_cuda_memcpy_1<ne>(qs, x[ib].qs + sub * (QK_NVFP4_SUB / 2) + j0);
    const float d = ggml_cuda_ue4m3_to_fp32(x[ib].d[sub]);

    if constexpr (std::is_same_v<T, half>) {
#ifdef FP16_AVAILABLE
#pragma unroll
        for (int l = 0; l < ne; l += 2) {
            const float v0 = d * kvalues_mxfp4[(qs[l + 0] >> shift) & 0x0F];
            const float v1 = d * kvalues_mxfp4[(qs[l + 1] >> shift) & 0x0F];
            ((half2 *) dst)[l / 2] = make_half2(v0, v1);
        }
#else
        NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
    } else {
#pragma unroll
        for (int l = 0; l < ne; ++l) {
            ((float *) dst)[l] = d * kvalues_mxfp4[(qs[l] >> shift) & 0x0F];
        }
    }
}

template <ggml_type type_K, int D, int nthreads>
constexpr __device__ vec_dot_KQ_t get_vec_dot_KQ() {
    if constexpr (type_K == GGML_TYPE_F16) {
        return vec_dot_fattn_vec_KQ_f16<D, nthreads>;
    } else if constexpr (type_K == GGML_TYPE_Q4_0) {
        return vec_dot_fattn_vec_KQ_q4_0<D, nthreads>;
    } else if constexpr (type_K == GGML_TYPE_Q4_1) {
        return vec_dot_fattn_vec_KQ_q4_1<D, nthreads>;
    } else if constexpr (type_K == GGML_TYPE_Q5_0) {
        return vec_dot_fattn_vec_KQ_q5_0<D, nthreads>;
    } else if constexpr (type_K == GGML_TYPE_Q5_1) {
        return vec_dot_fattn_vec_KQ_q5_1<D, nthreads>;
    } else if constexpr (type_K == GGML_TYPE_Q8_0) {
        return vec_dot_fattn_vec_KQ_q8_0<D, nthreads>;
    } else if constexpr (type_K == GGML_TYPE_BF16) {
        return vec_dot_fattn_vec_KQ_bf16<D, nthreads>;
    } else if constexpr (type_K == GGML_TYPE_F8_E4M3) {
        return vec_dot_fattn_vec_KQ_f8_e4m3<D, nthreads, false>;
    } else if constexpr (type_K == GGML_TYPE_NVFP4) {
        return vec_dot_fattn_vec_KQ_nvfp4<D, nthreads>;
    } else {
        static_assert(type_K == -1, "bad type");
        return nullptr;
    }
}

template <ggml_type type_V, typename T, int ne>
constexpr __device__ dequantize_V_t get_dequantize_V() {
    if constexpr (type_V == GGML_TYPE_F16) {
        return dequantize_V_f16<T, ne>;
    } else if constexpr (type_V == GGML_TYPE_Q4_0) {
        return dequantize_V_q4_0<T, ne>;
    } else if constexpr (type_V == GGML_TYPE_Q4_1) {
        return dequantize_V_q4_1<T, ne>;
    } else if constexpr (type_V == GGML_TYPE_Q5_0) {
        return dequantize_V_q5_0<T, ne>;
    } else if constexpr (type_V == GGML_TYPE_Q5_1) {
        return dequantize_V_q5_1<T, ne>;
    } else if constexpr (type_V == GGML_TYPE_Q8_0) {
        return dequantize_V_q8_0<T, ne>;
    } else if constexpr (type_V == GGML_TYPE_BF16) {
        return dequantize_V_bf16<float, ne>;
    } else if constexpr (type_V == GGML_TYPE_F8_E4M3) {
        return dequantize_V_f8_e4m3<T, ne>;
    } else if constexpr (type_V == GGML_TYPE_NVFP4) {
        return dequantize_V_nvfp4<T, ne>;
    } else {
        static_assert(type_V == -1, "bad type");
        return nullptr;
    }
}
