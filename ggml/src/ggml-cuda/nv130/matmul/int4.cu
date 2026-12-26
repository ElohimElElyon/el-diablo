#include "nv130/matmul/int4.cuh"
#include "nv130/matmul/fp4.cuh"
#include "nv-arch.cuh"
#include "nv130/pad.cuh"
#include "nv130/emu/no_int.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

// ============================================================================
// NV130 (GP100, sm_60) Native HFMA2 Kernels for GGML_TYPE_FQ4_256 (v2)
// Block format (132 B / 256 weights = 4.125 bpw):
//   AoS   : block_fq4_256 { half d; half o; uint8_t qs[128]; }
//   Planar: [qs: M * (K/2) B, 16B-aligned per row] [do: M * (K/256) half2]
//   Dequant: w = (q + o) * d,  low nibble = even col, high nibble = odd col.
//
// Regimes verified via microbench sweeps on P100 (sm_60, STACK:0 LOCAL:0):
//   - N == 1        : Planar LDG.128 subnormal HFMA2 GEMV (mwpr 4w2r/4w4r,
//                     fused gate+up; ~445 GB/s on TP shapes).
//   - N in 2..4     : Planar paired-row subnormal HFMA2 GEMM (N=2: 8w4r ~355 GB/s;
//                     N=3..4: 4w4r ~206 GB/s; fused gate+up shares sY!).
//   - N in 5..128   : Reg-Y warp-shfl + .H0_H0/.H1_H1 PTX HFMA2 + Stream-K GEMM
//                     (scale/offset loaded ONCE per 256-block, FP32 flush every
//                     K=256, NMSE=5.5e-6; 3.7..11.2 TFLOPS!).
//   - N > 128       : Chunked fq4_planar_to_fp16_u32 (513 GB/s) + cuBLAS
//                     nv130_select_hgemm_algo (ALGO2/3/5/6, 12.2..15.5 TFLOPS)
//                     + vec4 FP16->FP32 / fused GLU epilogue.
//   - Non-planar    : AoS fallback paths (N=1 GEMV, N=2..8 small-N, tiled GEMM).
// ============================================================================

static __device__ __forceinline__ float fq4_apply_glu(float g, float u, ggml_glu_op op, float limit) {
    switch (op) {
        case GGML_GLU_OP_REGLU:
            return (g > 0.0f ? g : 0.0f) * u;
        case GGML_GLU_OP_GEGLU: {
            constexpr float SQRT_2_OVER_PI = 0.79788456080286535587989211986876f;
            constexpr float GELU_COEF_A    = 0.044715f;
            const float x = g;
            const float a = 0.5f * x * (1.0f + tanhf(SQRT_2_OVER_PI * x * (1.0f + GELU_COEF_A * x * x)));
            return a * u;
        }
        case GGML_GLU_OP_SWIGLU:
            return (g / (1.0f + expf(-g))) * u;
        case GGML_GLU_OP_SWIGLU_OAI: {
            const float gc = fminf(g, limit);
            const float uc = fmaxf(fminf(u, limit), -limit);
            return (gc / (1.0f + expf(-1.702f * gc))) * (uc + 1.0f);
        }
        case GGML_GLU_OP_GEGLU_ERF:
            return (0.5f * g * (1.0f + erff(g * 0.70710678118654752440f))) * u;
        case GGML_GLU_OP_GEGLU_QUICK:
            return (g / (1.0f + expf(-1.702f * g))) * u;
        default:
            return (g / (1.0f + expf(-g))) * u;
    }
}

static __device__ __forceinline__ void fq4_hfma2_h0h1(uint32_t & c0, uint32_t & c1, uint32_t w_m2, uint32_t y_n2) {
#if NV130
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
#else
    GGML_UNUSED_VARS(c0, c1, w_m2, y_n2);
#endif
}

// Fast PRMT + 1024-bias unpack of 8 uint4 nibbles -> 4 in-order FP16 half2 weights: w = (q + o) * d.
static __device__ __forceinline__ void fq4_unpack8_prmt_h2x4(
        uint32_t u, half2 d_h2, half2 o_h2,
        half2 & w01, half2 & w23, half2 & w45, half2 & w67) {
#if NV130
    const uint32_t lo  =  u       & 0x0F0F0F0Fu;
    const uint32_t hi  = (u >> 4) & 0x0F0F0F0Fu;
    const uint32_t t01 = __byte_perm(lo, hi, 0x5140u);
    const uint32_t t23 = __byte_perm(lo, hi, 0x7362u);
    constexpr uint32_t C64 = 0x64646464u;
    const uint32_t p01 = __byte_perm(t01, C64, 0x4140u);
    const uint32_t p23 = __byte_perm(t01, C64, 0x4342u);
    const uint32_t p45 = __byte_perm(t23, C64, 0x4140u);
    const uint32_t p67 = __byte_perm(t23, C64, 0x4342u);
    constexpr uint32_t NEG1024_U = 0xE400E400u; // half2(-1024.0f, -1024.0f)
    const half2 h_neg1024 = *reinterpret_cast<const half2 *>(&NEG1024_U);
    const half2 q01 = __hadd2(*reinterpret_cast<const half2 *>(&p01), h_neg1024);
    const half2 q23 = __hadd2(*reinterpret_cast<const half2 *>(&p23), h_neg1024);
    const half2 q45 = __hadd2(*reinterpret_cast<const half2 *>(&p45), h_neg1024);
    const half2 q67 = __hadd2(*reinterpret_cast<const half2 *>(&p67), h_neg1024);
    w01 = __hmul2(__hadd2(q01, o_h2), d_h2);
    w23 = __hmul2(__hadd2(q23, o_h2), d_h2);
    w45 = __hmul2(__hadd2(q45, o_h2), d_h2);
    w67 = __hmul2(__hadd2(q67, o_h2), d_h2);
#else
    GGML_UNUSED_VARS(u, d_h2, o_h2, w01, w23, w45, w67);
#endif
}

// Subnormal even/odd 32-weight dot product against pre-packed uint4[4] activations.
static __device__ __forceinline__ half2 fq4_dot32_eo(
        const uint4 & q4, const uint4 & y0, const uint4 & y1, const uint4 & y2, const uint4 & y3) {
#if NV130
    half2 le, lo, he, ho;
    no_int4x8_to_half2x4_sub_raw(q4.x, le, lo, he, ho);
    half2 acc = __hmul2(le, *reinterpret_cast<const half2 *>(&y0.x));
    acc = __hfma2(lo, *reinterpret_cast<const half2 *>(&y0.y), acc);
    acc = __hfma2(he, *reinterpret_cast<const half2 *>(&y0.z), acc);
    acc = __hfma2(ho, *reinterpret_cast<const half2 *>(&y0.w), acc);

    no_int4x8_to_half2x4_sub_raw(q4.y, le, lo, he, ho);
    acc = __hfma2(le, *reinterpret_cast<const half2 *>(&y1.x), acc);
    acc = __hfma2(lo, *reinterpret_cast<const half2 *>(&y1.y), acc);
    acc = __hfma2(he, *reinterpret_cast<const half2 *>(&y1.z), acc);
    acc = __hfma2(ho, *reinterpret_cast<const half2 *>(&y1.w), acc);

    no_int4x8_to_half2x4_sub_raw(q4.z, le, lo, he, ho);
    acc = __hfma2(le, *reinterpret_cast<const half2 *>(&y2.x), acc);
    acc = __hfma2(lo, *reinterpret_cast<const half2 *>(&y2.y), acc);
    acc = __hfma2(he, *reinterpret_cast<const half2 *>(&y2.z), acc);
    acc = __hfma2(ho, *reinterpret_cast<const half2 *>(&y2.w), acc);

    no_int4x8_to_half2x4_sub_raw(q4.w, le, lo, he, ho);
    acc = __hfma2(le, *reinterpret_cast<const half2 *>(&y3.x), acc);
    acc = __hfma2(lo, *reinterpret_cast<const half2 *>(&y3.y), acc);
    acc = __hfma2(he, *reinterpret_cast<const half2 *>(&y3.z), acc);
    acc = __hfma2(ho, *reinterpret_cast<const half2 *>(&y3.w), acc);
    return acc;
#else
    GGML_UNUSED_VARS(q4, y0, y1, y2, y3);
    return half2{};
#endif
}

// ============================================================================
// Pack & Conversion Helpers
// ============================================================================

// Helper 1: Pack FP32 X[N, K] -> even/odd subnormal yh + yds (amax*16, sum_x) for N=1..4.
__launch_bounds__(128, 8)
static __global__ void fq4_pack_y_eo_sm60(
        const float * __restrict__ x,
        uint4       * __restrict__ yh,
        float2      * __restrict__ yds,
        int N, int K, int nb11_f) {
#if NV130
    const int n_blk = K >> 8;
    const int tid_g = blockIdx.x * blockDim.x + threadIdx.x;
    const int grp_g = tid_g >> 5;
    if (grp_g >= N * n_blk) return;
    const int lane = tid_g & 31;
    const int n = grp_g / n_blk;
    const int g = grp_g - n * n_blk;
    const float * xp = x + (int64_t) n * nb11_f + (g << 8) + (lane << 3);

    const float4 f0 = *reinterpret_cast<const float4 *>(xp);
    const float4 f1 = *reinterpret_cast<const float4 *>(xp + 4);

    float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w)));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w))));
    float sum_x = (f0.x + f0.y + f0.z + f0.w) + (f1.x + f1.y + f1.z + f1.w);

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax  = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        sum_x +=            __shfl_xor_sync(0xffffffffu, sum_x, off);
    }
    const bool use_v1 = (N > 1);
    if (lane == 0) {
        yds[grp_g] = make_float2(amax * 16.0f, sum_x);
    }

    const float inv_lo = (amax > 1e-30f) ? ((use_v1 ? 32768.0f : 16384.0f) / amax) : 0.0f;
    const float inv_hi = (amax > 1e-30f) ? ((use_v1 ?  2048.0f : 16384.0f) / amax) : 0.0f;
    uint4 u;
    *reinterpret_cast<half2 *>(&u.x) = __float22half2_rn(make_float2(f0.x * inv_lo, f1.x * inv_lo));
    *reinterpret_cast<half2 *>(&u.y) = __float22half2_rn(make_float2(f0.z * inv_lo, f1.z * inv_lo));
    *reinterpret_cast<half2 *>(&u.z) = __float22half2_rn(make_float2(f0.y * inv_hi, f1.y * inv_hi));
    *reinterpret_cast<half2 *>(&u.w) = __float22half2_rn(make_float2(f0.w * inv_hi, f1.w * inv_hi));
    const int sub_lane = lane >> 2;
    const int wi       = lane & 3;
    yh[(int64_t) grp_g * 32 + wi * 8 + sub_lane] = u;
#else
    GGML_UNUSED_VARS(x, yh, yds, N, K, nb11_f);
#endif
}

// Helper 2: Pack FP32 X[N, K] per K_CHUNK=256 into normalized FP16 Yh[N, K] + Yd[N, K/256] for Reg-Y.
static __global__ void fq4_pack_y_regy_sm60(
        const float * __restrict__ Y,
        half        * __restrict__ Yh,
        float       * __restrict__ Yd,
        int N, int K, int lds) {
#if NV130
    const int n_chunks = K >> 8;
    const int cid = blockIdx.x;
    const int n = cid / n_chunks;
    const int kc = cid - n * n_chunks;
    if (n >= N) return;
    const int tid = threadIdx.x; // 64 threads -> 4 floats/thr = 256 floats
    const float * src = Y + (int64_t) n * lds + (kc << 8);
    half * dst = Yh + (int64_t) n * K + (kc << 8);
    const float4 v = *reinterpret_cast<const float4 *>(src + tid * 4);
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    __shared__ float sm[2];
    if ((tid & 31) == 0) sm[tid >> 5] = amax;
    __syncthreads();
    amax = fmaxf(sm[0], sm[1]);
    const float sc  = (amax > 1e-30f) ? (amax * (1.0f / 16.0f)) : 1.0f;
    const float inv = (amax > 1e-30f) ? (16.0f / amax) : 0.0f;
    if (tid == 0) Yd[n * n_chunks + kc] = sc;
    uint2 out;
    *reinterpret_cast<half2 *>(&out.x) = __float22half2_rn(make_float2(v.x * inv, v.y * inv));
    *reinterpret_cast<half2 *>(&out.y) = __float22half2_rn(make_float2(v.z * inv, v.w * inv));
    *reinterpret_cast<uint2 *>(dst + tid * 4) = out;
#else
    GGML_UNUSED_VARS(Y, Yh, Yd, N, K, lds);
#endif
}

// Helper 3b: Pack FP32 X[N, K] per K_CHUNK=256 into permuted subnormal-ready FP16 Yh[N, K]
// (matches no_int4x8_to_half2x4_sub_v1_raw lane order [0,4,2,6,1,5,3,7] per 8 elems)
// + Yds[N, K/256] = (sc=amax*512, sum_x).
static __global__ void fq4_pack_y_regy_sub_sm60(
        const float * __restrict__ Y,
        half        * __restrict__ Yh,
        float2      * __restrict__ Yds,
        int N, int K, int lds) {
#if NV130
    const int n_chunks = K >> 8;
    const int cid = blockIdx.x;
    const int n = cid / n_chunks;
    const int kc = cid - n * n_chunks;
    if (n >= N) return;
    const int tid = threadIdx.x; // 32 threads -> 8 floats/thr = 256 floats
    const float * src = Y + (int64_t) n * lds + (kc << 8) + (tid << 3);
    uint4 * dst = reinterpret_cast<uint4 *>(Yh + (int64_t) n * K + (kc << 8));
    const float4 f0 = *reinterpret_cast<const float4 *>(src);
    const float4 f1 = *reinterpret_cast<const float4 *>(src + 4);
    float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w)));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w))));
    float sum_x = (f0.x + f0.y + f0.z + f0.w) + (f1.x + f1.y + f1.z + f1.w);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax  = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        sum_x +=            __shfl_xor_sync(0xffffffffu, sum_x, off);
    }
    if (tid == 0) Yds[n * n_chunks + kc] = make_float2(amax * 512.0f, sum_x);
    const float inv_lo = (amax > 1e-30f) ? (32768.0f / amax) : 0.0f;
    const float inv_hi = (amax > 1e-30f) ? ( 2048.0f / amax) : 0.0f;
    uint4 u;
    *reinterpret_cast<half2 *>(&u.x) = __float22half2_rn(make_float2(f0.x * inv_lo, f1.x * inv_lo)); // q0, q4
    *reinterpret_cast<half2 *>(&u.y) = __float22half2_rn(make_float2(f0.z * inv_lo, f1.z * inv_lo)); // q2, q6
    *reinterpret_cast<half2 *>(&u.z) = __float22half2_rn(make_float2(f0.y * inv_hi, f1.y * inv_hi)); // q1, q5
    *reinterpret_cast<half2 *>(&u.w) = __float22half2_rn(make_float2(f0.w * inv_hi, f1.w * inv_hi)); // q3, q7
    dst[tid] = u;
#else
    GGML_UNUSED_VARS(Y, Yh, Yds, N, K, lds);
#endif
}

// Helper 3: Convert strided FP32 X[N, K] -> contiguous FP16 Y_f16[N, K] (2D vec4, zero div).
static __global__ void fq4_f32_to_f16_vec4_sm60(
        const float * __restrict__ src,
        uint2       * __restrict__ dst,
        int K4, int nb11_f) {
#if NV130
    const int c4 = blockIdx.x * blockDim.x + threadIdx.x;
    if (c4 >= K4) return;
    const int n = blockIdx.y;
    const float4 f = reinterpret_cast<const float4 *>(src + (int64_t) n * nb11_f)[c4];
    uint2 out;
    *reinterpret_cast<half2 *>(&out.x) = __float22half2_rn(make_float2(f.x, f.y));
    *reinterpret_cast<half2 *>(&out.y) = __float22half2_rn(make_float2(f.z, f.w));
    dst[(int64_t) n * K4 + c4] = out;
#else
    GGML_UNUSED_VARS(src, dst, K4, nb11_f);
#endif
}

static __global__ void fq4_f32_to_f16_sm60(
        const float * __restrict__ src,
        half        * __restrict__ dst,
        int N, int K, int nb11_f) {
#if NV130
    const int64_t k4 = K >> 2;
    const int64_t total = (int64_t) N * k4;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int64_t n = idx / k4;
    const int64_t c4 = idx - n * k4;
    const float4 f = *reinterpret_cast<const float4 *>(src + n * nb11_f + c4 * 4);
    uint2 out;
    *reinterpret_cast<half2 *>(&out.x) = __float22half2_rn(make_float2(f.x, f.y));
    *reinterpret_cast<half2 *>(&out.y) = __float22half2_rn(make_float2(f.z, f.w));
    reinterpret_cast<uint2 *>(dst)[idx] = out;
#else
    GGML_UNUSED_VARS(src, dst, N, K, nb11_f);
#endif
}

// Helper 4: Fast planar FQ4_256 -> FP16 dequantizer (~513 GB/s, 13 regs on sm_60).
__launch_bounds__(256, 4)
static __global__ void fq4_planar_to_fp16_u32_sm60(
        const uint8_t * __restrict__ W_qs,
        const half2   * __restrict__ W_do,
        uint4         * __restrict__ W_f16,
        int M, int K) {
#if NV130
    const int n_u32 = K >> 3;
    const int total = M * n_u32;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int m = idx / n_u32;
    const int c = idx - m * n_u32;
    const int b = c >> 5;
    const int n_blk = K >> 8;
    const uint32_t q = __ldg(reinterpret_cast<const uint32_t *>(W_qs) + idx);
    const half2 doh = __ldg(&W_do[(int64_t) m * n_blk + b]);
    half2 w0, w1, w2, w3;
    fq4_unpack8_prmt_h2x4(q, __low2half2(doh), __high2half2(doh), w0, w1, w2, w3);
    uint4 out;
    out.x = *reinterpret_cast<const uint32_t *>(&w0);
    out.y = *reinterpret_cast<const uint32_t *>(&w1);
    out.z = *reinterpret_cast<const uint32_t *>(&w2);
    out.w = *reinterpret_cast<const uint32_t *>(&w3);
    W_f16[idx] = out;
#else
    GGML_UNUSED_VARS(W_qs, W_do, W_f16, M, K);
#endif
}

// Helper 5: FP16 -> FP32 epilogue (vec4 fast path and generic strided path).
static __global__ void fq4_f16_to_f32_vec4_sm60(
        const half * __restrict__ src,
        float      * __restrict__ dst,
        int M, int ldd) {
#if NV130
    const int m4 = (blockIdx.x * blockDim.x + threadIdx.x) << 2;
    const int n  = blockIdx.y;
    if (m4 >= M) return;
    const uint2 h = *reinterpret_cast<const uint2 *>(src + (int64_t) n * M + m4);
    const float2 f0 = __half22float2(*reinterpret_cast<const half2 *>(&h.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const half2 *>(&h.y));
    *reinterpret_cast<float4 *>(dst + (int64_t) n * ldd + m4) = make_float4(f0.x, f0.y, f1.x, f1.y);
#else
    GGML_UNUSED_VARS(src, dst, M, ldd);
#endif
}

static __global__ void fq4_f16_to_f32_sm60(
        const half * __restrict__ src,
        float      * __restrict__ dst,
        int M, int N, int ldd) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N) return;
    const int n = idx / M;
    const int m = idx - n * M;
    dst[(int64_t) n * ldd + m] = __half2float(src[idx]);
}

// Helper 6: In-place GLU over FP32 gate/up buffers.
static __global__ void fq4_f32_glu_sm60(
        const float * __restrict__ gate,
        const float * __restrict__ up,
        float       * __restrict__ dst,
        int64_t total, ggml_glu_op glu_op, float glu_limit) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        dst[i] = fq4_apply_glu(gate[i], up[i], glu_op, glu_limit);
    }
}

static inline cublasGemmAlgo_t fq4_select_hgemm_algo(int M, int N, int K) {
    if ((M & 63) != 0 || (K & 63) != 0 || N < 32) {
        return CUBLAS_GEMM_DEFAULT;
    }
    if (N == 256 && M >= 6656) {
        return CUBLAS_GEMM_ALGO2;
    }
    return nv130_select_hgemm_algo(M, N, K);
}

static inline void fq4_cublas_hgemm(
        cublasHandle_t handle, int M, int N, int K,
        const half * alpha, const half * A, const half * B,
        const half * beta, half * C) {
    const cublasGemmAlgo_t algo = fq4_select_hgemm_algo(M, N, K);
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

// ============================================================================
// 1. N == 1 GEMV Kernels (Planar & AoS, single & fused gate+up)
// ============================================================================
template <int NWARPS, int RPW, bool HAS_GATE, bool PLANAR>
__launch_bounds__(NWARPS * 32)
static __global__ void fq4_gemv_n1_sm60(
        const uint8_t * __restrict__ W_qs,
        const half2   * __restrict__ W_do,
        const uint8_t * __restrict__ G_qs,
        const half2   * __restrict__ G_do,
        const uint4   * __restrict__ yh,
        const float2  * __restrict__ yds,
        float         * __restrict__ D,
        int M, int K, int nb01_bytes,
        ggml_glu_op glu_op, float glu_limit) {
#if NV130
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row0    = (blockIdx.x * NWARPS + warp_id) * RPW;
    if (row0 >= M) return;

    const int n_blk = K >> 8;
    const int blk_lane = lane >> 3;
    const int sub_lane = lane & 7;
    const float off_mask = (sub_lane == 0) ? 1.0f : 0.0f;

    float acc[RPW];
    float acc_g[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        acc[r]   = 0.0f;
        acc_g[r] = 0.0f;
    }

    if constexpr (PLANAR) {
        const int64_t row_qs_stride = K >> 1;
        const uint8_t * w_base  = W_qs + (int64_t) row0 * row_qs_stride + (sub_lane << 4);
        const half2   * d_base  = W_do + (int64_t) row0 * n_blk;
        const uint8_t * g_base  = HAS_GATE ? (G_qs + (int64_t) row0 * row_qs_stride + (sub_lane << 4)) : nullptr;
        const half2   * gd_base = HAS_GATE ? (G_do + (int64_t) row0 * n_blk) : nullptr;

        for (int b = blk_lane; b < n_blk; b += 4) {
            const uint4 y0 = __ldg(&yh[b * 32 + sub_lane + 0]);
            const uint4 y1 = __ldg(&yh[b * 32 + sub_lane + 8]);
            const uint4 y2 = __ldg(&yh[b * 32 + sub_lane + 16]);
            const uint4 y3 = __ldg(&yh[b * 32 + sub_lane + 24]);
            const float2 ds = __ldg(&yds[b]);
            const float ds_off = ds.y * off_mask;
            const int64_t b_off = (int64_t) b << 7;

#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                if (row0 + r < M) {
                    const uint4 q4 = __ldg(reinterpret_cast<const uint4 *>(w_base + (int64_t) r * row_qs_stride + b_off));
                    const float2 dof = __half22float2(__ldg(&d_base[(int64_t) r * n_blk + b]));
                    const half2 s = fq4_dot32_eo(q4, y0, y1, y2, y3);
                    const float2 sf = __half22float2(s);
                    acc[r] = fmaf(dof.x, fmaf(sf.x + sf.y, ds.x, dof.y * ds_off), acc[r]);
                    if constexpr (HAS_GATE) {
                        const uint4 gq4 = __ldg(reinterpret_cast<const uint4 *>(g_base + (int64_t) r * row_qs_stride + b_off));
                        const float2 gdof = __half22float2(__ldg(&gd_base[(int64_t) r * n_blk + b]));
                        const half2 gs = fq4_dot32_eo(gq4, y0, y1, y2, y3);
                        const float2 gsf = __half22float2(gs);
                        acc_g[r] = fmaf(gdof.x, fmaf(gsf.x + gsf.y, ds.x, gdof.y * ds_off), acc_g[r]);
                    }
                }
            }
        }
    } else {
        for (int b = blk_lane; b < n_blk; b += 4) {
            const uint4 y0 = __ldg(&yh[b * 32 + sub_lane + 0]);
            const uint4 y1 = __ldg(&yh[b * 32 + sub_lane + 8]);
            const uint4 y2 = __ldg(&yh[b * 32 + sub_lane + 16]);
            const uint4 y3 = __ldg(&yh[b * 32 + sub_lane + 24]);
            const float2 ds = __ldg(&yds[b]);
            const float ds_off = ds.y * off_mask;

#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                const int row = row0 + r;
                if (row < M) {
                    const block_fq4_256 * blk = reinterpret_cast<const block_fq4_256 *>(W_qs + (int64_t) row * nb01_bytes) + b;
                    const uint32_t * qp = reinterpret_cast<const uint32_t *>(blk->qs) + sub_lane * 4;
                    uint4 q4;
                    q4.x = __ldg(qp + 0); q4.y = __ldg(qp + 1);
                    q4.z = __ldg(qp + 2); q4.w = __ldg(qp + 3);
                    const float2 dof = __half22float2(__ldg(reinterpret_cast<const half2 *>(blk)));
                    const half2 s = fq4_dot32_eo(q4, y0, y1, y2, y3);
                    const float2 sf = __half22float2(s);
                    acc[r] = fmaf(dof.x, fmaf(sf.x + sf.y, ds.x, dof.y * ds_off), acc[r]);
                    if constexpr (HAS_GATE) {
                        const block_fq4_256 * gblk = reinterpret_cast<const block_fq4_256 *>(G_qs + (int64_t) row * nb01_bytes) + b;
                        const uint32_t * gqp = reinterpret_cast<const uint32_t *>(gblk->qs) + sub_lane * 4;
                        uint4 gq4;
                        gq4.x = __ldg(gqp + 0); gq4.y = __ldg(gqp + 1);
                        gq4.z = __ldg(gqp + 2); gq4.w = __ldg(gqp + 3);
                        const float2 gdof = __half22float2(__ldg(reinterpret_cast<const half2 *>(gblk)));
                        const half2 gs = fq4_dot32_eo(gq4, y0, y1, y2, y3);
                        const float2 gsf = __half22float2(gs);
                        acc_g[r] = fmaf(gdof.x, fmaf(gsf.x + gsf.y, ds.x, gdof.y * ds_off), acc_g[r]);
                    }
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        if (row0 + r < M) {
            float v = acc[r];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
            if constexpr (HAS_GATE) {
                float g = acc_g[r];
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) g += __shfl_xor_sync(0xffffffffu, g, off);
                if (lane == 0) D[row0 + r] = fq4_apply_glu(g, v, glu_op, glu_limit);
            } else {
                if (lane == 0) D[row0 + r] = v;
            }
        }
    }
#else
    GGML_UNUSED_VARS(W_qs, W_do, G_qs, G_do, yh, yds, D, M, K, nb01_bytes, glu_op, glu_limit);
#endif
}

template <int NWARPS, int RPW, bool HAS_GATE, bool CHECK_M = true, bool PUSH_PEER = false>
__launch_bounds__(NWARPS * 32)
static __global__ void fq4_gemv_n1_mwpr_sm60(
        const uint8_t * __restrict__ W_qs,
        const half2   * __restrict__ W_do,
        const uint8_t * __restrict__ G_qs,
        const half2   * __restrict__ G_do,
        const uint4   * __restrict__ yh,
        const float2  * __restrict__ yds,
        float         * __restrict__ D,
        int M, int K,
        ggml_glu_op glu_op, float glu_limit,
        half * __restrict__ peer_out = nullptr) {
#if NV130
    __shared__ float smem_u[NWARPS][RPW];
    __shared__ float smem_g[HAS_GATE ? NWARPS : 1][HAS_GATE ? RPW : 1];

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row0    = blockIdx.x * RPW;
    if (row0 >= M) return;

    const int n_blk = K >> 8;
    const uint32_t row_qs_stride = (uint32_t) (K >> 1);
    const int blk_lane = warp_id * 4 + (lane >> 3);
    const int sub_lane = lane & 7;
    const int blk_step = NWARPS * 4;
    const float off_mask = (sub_lane == 0) ? 1.0f : 0.0f;

    const uint8_t * w_base  = W_qs + (int64_t) row0 * row_qs_stride + (sub_lane << 4);
    const half2   * d_base  = W_do + (int64_t) row0 * n_blk;
    const uint8_t * g_base  = HAS_GATE ? (G_qs + (int64_t) row0 * row_qs_stride + (sub_lane << 4)) : nullptr;
    const half2   * gd_base = HAS_GATE ? (G_do + (int64_t) row0 * n_blk) : nullptr;

    float acc[RPW];
    float acc_g[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        acc[r]   = 0.0f;
        acc_g[r] = 0.0f;
    }

    for (int b = blk_lane; b < n_blk; b += blk_step) {
        const uint4 y0 = __ldg(&yh[b * 32 + sub_lane + 0]);
        const uint4 y1 = __ldg(&yh[b * 32 + sub_lane + 8]);
        const uint4 y2 = __ldg(&yh[b * 32 + sub_lane + 16]);
        const uint4 y3 = __ldg(&yh[b * 32 + sub_lane + 24]);
        const float2 ds = __ldg(&yds[b]);
        const float ds_off = ds.y * off_mask;
        const uint32_t b_off = (uint32_t) b << 7;

#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            if (!CHECK_M || (row0 + r < M)) {
                const uint4 q4 = __ldcs(reinterpret_cast<const uint4 *>(w_base + (uint32_t) r * row_qs_stride + b_off));
                const float2 dof = __half22float2(__ldcs(&d_base[r * n_blk + b]));
                const half2 s = fq4_dot32_eo(q4, y0, y1, y2, y3);
                const float2 sf = __half22float2(s);
                acc[r] = fmaf(dof.x, fmaf(sf.x + sf.y, ds.x, dof.y * ds_off), acc[r]);
                if constexpr (HAS_GATE) {
                    const uint4 gq4 = __ldcs(reinterpret_cast<const uint4 *>(g_base + (uint32_t) r * row_qs_stride + b_off));
                    const float2 gdof = __half22float2(__ldcs(&gd_base[r * n_blk + b]));
                    const half2 gs = fq4_dot32_eo(gq4, y0, y1, y2, y3);
                    const float2 gsf = __half22float2(gs);
                    acc_g[r] = fmaf(gdof.x, fmaf(gsf.x + gsf.y, ds.x, gdof.y * ds_off), acc_g[r]);
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        float v = acc[r];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if (lane == 0) smem_u[warp_id][r] = v;
        if constexpr (HAS_GATE) {
            float g = acc_g[r];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) g += __shfl_xor_sync(0xffffffffu, g, off);
            if (lane == 0) smem_g[warp_id][r] = g;
        }
    }
    __syncthreads();
    if (warp_id == 0) {
        if (lane < RPW && row0 + lane < M) {
            float v = 0.0f;
#pragma unroll
            for (int w = 0; w < NWARPS; ++w) v += smem_u[w][lane];
            if constexpr (HAS_GATE) {
                float g = 0.0f;
#pragma unroll
                for (int w = 0; w < NWARPS; ++w) g += smem_g[w][lane];
                D[row0 + lane] = fq4_apply_glu(g, v, glu_op, glu_limit);
            } else {
                D[row0 + lane] = v;
                if constexpr (PUSH_PEER && (RPW == 4 || RPW == 8)) {
                    smem_u[0][lane] = v;
                }
            }
        }
        if constexpr (!HAS_GATE && PUSH_PEER && (RPW == 4 || RPW == 8)) {
            __syncwarp();
            if (lane < (RPW >> 2)) {
                const float * sp = &smem_u[0][lane << 2];
                reinterpret_cast<uint2 *>(peer_out + row0)[lane] =
                    nv130_ar_pack_f16_u2(sp[0], sp[1], sp[2], sp[3]);
            }
        }
    }
#else
    GGML_UNUSED_VARS(W_qs, W_do, G_qs, G_do, yh, yds, D, M, K, glu_op, glu_limit, peer_out);
#endif
}

struct fq4_multi_desc {
    const uint8_t * W_qs[4];
    const half2   * W_do[4];
    float         * D[4];
    int             row_end[4];
    int             n_mats;
};

template <int NWARPS, int RPW>
__launch_bounds__(NWARPS * 32)
static __global__ void fq4_gemv_n1_multi_mwpr_sm60(
        fq4_multi_desc desc,
        const uint4   * __restrict__ yh,
        const float2  * __restrict__ yds,
        int K) {
#if NV130
    __shared__ float smem_u[NWARPS][RPW];

    const int g_row0 = blockIdx.x * RPW;
    const uint8_t * W_qs = desc.W_qs[0];
    const half2   * W_do = desc.W_do[0];
    float         * D    = desc.D[0];
    int row0 = g_row0;
    if (g_row0 >= desc.row_end[0]) {
        if (desc.n_mats > 2 && g_row0 >= desc.row_end[1]) {
            if (desc.n_mats > 3 && g_row0 >= desc.row_end[2]) {
                W_qs = desc.W_qs[3]; W_do = desc.W_do[3]; D = desc.D[3]; row0 = g_row0 - desc.row_end[2];
            } else {
                W_qs = desc.W_qs[2]; W_do = desc.W_do[2]; D = desc.D[2]; row0 = g_row0 - desc.row_end[1];
            }
        } else {
            W_qs = desc.W_qs[1]; W_do = desc.W_do[1]; D = desc.D[1]; row0 = g_row0 - desc.row_end[0];
        }
    }

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int n_blk   = K >> 8;
    const uint32_t row_qs_stride = (uint32_t) (K >> 1);
    const int blk_lane = warp_id * 4 + (lane >> 3);
    const int sub_lane = lane & 7;
    const int blk_step = NWARPS * 4;
    const float off_mask = (sub_lane == 0) ? 1.0f : 0.0f;

    const uint8_t * w_base = W_qs + (int64_t) row0 * row_qs_stride + (sub_lane << 4);
    const half2   * d_base = W_do + (int64_t) row0 * n_blk;

    float acc[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        acc[r] = 0.0f;
    }

    for (int b = blk_lane; b < n_blk; b += blk_step) {
        const uint4 y0 = __ldg(&yh[b * 32 + sub_lane + 0]);
        const uint4 y1 = __ldg(&yh[b * 32 + sub_lane + 8]);
        const uint4 y2 = __ldg(&yh[b * 32 + sub_lane + 16]);
        const uint4 y3 = __ldg(&yh[b * 32 + sub_lane + 24]);
        const float2 ds = __ldg(&yds[b]);
        const float ds_off = ds.y * off_mask;
        const uint32_t b_off = (uint32_t) b << 7;

#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const uint4 q4 = __ldcs(reinterpret_cast<const uint4 *>(w_base + (uint32_t) r * row_qs_stride + b_off));
            const float2 dof = __half22float2(__ldcs(&d_base[r * n_blk + b]));
            const half2 s = fq4_dot32_eo(q4, y0, y1, y2, y3);
            const float2 sf = __half22float2(s);
            acc[r] = fmaf(dof.x, fmaf(sf.x + sf.y, ds.x, dof.y * ds_off), acc[r]);
        }
    }

#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        float v = acc[r];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if (lane == 0) smem_u[warp_id][r] = v;
    }
    __syncthreads();
    if (warp_id == 0 && lane < RPW) {
        float v = 0.0f;
#pragma unroll
        for (int w = 0; w < NWARPS; ++w) v += smem_u[w][lane];
        D[row0 + lane] = v;
    }
#else
    GGML_UNUSED_VARS(desc, yh, yds, K);
#endif
}

// ============================================================================
// 2. Small-N Paired-Row Subnormal HFMA2 GEMM (N = 2..4 planar, single & fused gate+up)
//    Double-buffered 4-block sY with lean half2 offset folding (NMSE=1.8e-6).
//    - N=2 single: 8w4r pure half2 (~355 GB/s); fused gate+up: 8w2r (~375 GB/s 2xW)
//    - N=3..4 single: 16w4r db for large M (119 us down, 288 GB/s!),
//                     8w4r db for medium M, 4w1r MWPR for small M (<=256)
//    - N=3..4 fused gate+up: 8w2r db zero-branch fast path (252 us, 272 GB/s!)
// ============================================================================
template <int BN, int NWARPS, int RPW, bool HAS_GATE, int MIN_CTA, bool CHECK_M, bool CHECK_N, bool DB_Y = true, bool SPLIT_AB = false, bool PUSH_PEER = false>
__launch_bounds__(NWARPS * 32, MIN_CTA)
static __global__ void fq4_smalln_pair_db_sm60(
        const uint8_t * __restrict__ W_qs,
        const half2   * __restrict__ W_do,
        const uint8_t * __restrict__ G_qs,
        const half2   * __restrict__ G_do,
        const uint4   * __restrict__ yh,
        const float2  * __restrict__ yds,
        float         * __restrict__ D,
        int M, int N, int K, int nbd1_f,
        ggml_glu_op glu_op, float glu_limit,
        half * __restrict__ peer_out = nullptr) {
#if NV130
    static_assert(HAS_GATE || (RPW % 2 == 0), "RPW must be even when !HAS_GATE");
    constexpr int PAIRS = HAS_GATE ? RPW : (RPW / 2);
    constexpr int NST   = DB_Y ? 2 : 1;
    __shared__ uint4 sY[NST][BN][128];
    __shared__ half2 sDSx[NST][BN][4];
    __shared__ half2 sDSy[NST][BN][4];

    const int tid      = threadIdx.x;
    const int warp_id  = tid >> 5;
    const int lane     = tid & 31;
    const int blk_lane = lane >> 3;
    const int sub_lane = lane & 7;
    const bool is_s0   = (sub_lane == 0);

    const int row0  = (blockIdx.x * NWARPS + warp_id) * RPW;
    const int n_blk = K >> 8;
    const uint32_t row_qs_stride = (uint32_t) (K >> 1);

    half2 accA[PAIRS][BN];
    half2 accB[PAIRS][BN];
#pragma unroll
    for (int p = 0; p < PAIRS; ++p)
#pragma unroll
        for (int c = 0; c < BN; ++c) {
            accA[p][c] = make_half2(0.0f, 0.0f);
            accB[p][c] = make_half2(0.0f, 0.0f);
        }

    const uint8_t * Wp_base  = W_qs + (int64_t) row0 * row_qs_stride + (sub_lane << 4);
    const half2   * Dp_base  = W_do + (int64_t) row0 * n_blk;
    const int64_t   g_qdiff  = HAS_GATE ? (G_qs - W_qs) : (int64_t) row_qs_stride;
    const int64_t   g_ddiff  = HAS_GATE ? (G_do - W_do) : (int64_t) n_blk;

    // Load Y activations in 128-byte (32 uint4) tiles with zero-division indexing
    auto load_y = [&](int st, int b0) {
        const int nb_tile = min(4, n_blk - b0);
        const int n_u4 = nb_tile << 5;
        static_assert(NWARPS >= 4 && (NWARPS % 4) == 0, "NWARPS must be a multiple of 4");
        constexpr int C_STEP = (NWARPS * 32) / 128;
        const int r  = tid & 127;
        const int c0 = tid >> 7;
        if (r < n_u4) {
#pragma unroll
            for (int c = c0; c < BN; c += C_STEP) {
                sY[st][c][r] = (!CHECK_N || c < N) ? __ldg(&yh[(c * n_blk + b0) * 32 + r]) : make_uint4(0, 0, 0, 0);
            }
        }
        if (tid < BN * 4) {
            const int c = tid >> 2;
            const int lb = tid & 3;
            if ((!CHECK_N || c < N) && lb < nb_tile) {
                const float2 ds = __ldg(&yds[c * n_blk + b0 + lb]);
                sDSx[st][c][lb] = __float2half2_rn(ds.x);
                sDSy[st][c][lb] = __floats2half2_rn(ds.y, 0.0f);
            } else {
                sDSx[st][c][lb] = make_half2(0.0f, 0.0f);
                sDSy[st][c][lb] = make_half2(0.0f, 0.0f);
            }
        }
    };

    if constexpr (DB_Y) {
        load_y(0, 0);
        __syncthreads();
    }
    int st = 0;

    for (int b0 = 0; b0 < n_blk; b0 += 4) {
        const int nst = DB_Y ? (st ^ 1) : 0;
        if constexpr (DB_Y) {
            if (b0 + 4 < n_blk) load_y(nst, b0 + 4);
        } else {
            load_y(0, b0);
            __syncthreads();
        }
        const int b = b0 + blk_lane;
        if ((!CHECK_M || row0 < M) && b < n_blk) {
            const int y_off = blk_lane * 32 + sub_lane;
            const uint32_t b_off = (uint32_t) b << 7;
#pragma unroll
            for (int p = 0; p < PAIRS; ++p) {
                const int ra_off = HAS_GATE ? p : (2 * p);
                const int rb_off = HAS_GATE ? p : (2 * p + 1);
                const bool va = !CHECK_M || (row0 + ra_off < M);
                const bool vb = !CHECK_M || (row0 + rb_off < M);
                if constexpr (SPLIT_AB) {
                    const uint8_t * pa   = Wp_base + (uint32_t) ra_off * row_qs_stride + b_off;
                    const half2   * da_p = Dp_base + ra_off * n_blk + b;
                    {
                        const uint4 qa = va ? __ldg(reinterpret_cast<const uint4 *>(pa)) : make_uint4(0, 0, 0, 0);
                        const half2 dohA = va ? __ldg(da_p) : make_half2(0.0f, 0.0f);
                        half2 ha[BN];
#pragma unroll
                        for (int c = 0; c < BN; ++c) ha[c] = make_half2(0.0f, 0.0f);
                        const uint32_t qwa[4] = {qa.x, qa.y, qa.z, qa.w};
#pragma unroll
                        for (int wi = 0; wi < 4; ++wi) {
                            half2 lea, loa, hea, hoa;
                            no_int4x8_to_half2x4_sub_v1_raw(qwa[wi], lea, loa, hea, hoa);
#pragma unroll
                            for (int c = 0; c < BN; ++c) {
                                const uint4 y = sY[st][c][y_off + wi * 8];
                                ha[c] = __hfma2(lea, *reinterpret_cast<const half2 *>(&y.x), ha[c]);
                                ha[c] = __hfma2(loa, *reinterpret_cast<const half2 *>(&y.y), ha[c]);
                                ha[c] = __hfma2(hea, *reinterpret_cast<const half2 *>(&y.z), ha[c]);
                                ha[c] = __hfma2(hoa, *reinterpret_cast<const half2 *>(&y.w), ha[c]);
                            }
                        }
                        const half2 dA = __low2half2(dohA);
                        const half2 oA = __hmul2(dA, __high2half2(dohA));
                        const half2 k32 = __float2half2_rn(32.0f);
#pragma unroll
                        for (int c = 0; c < BN; ++c) {
                            half2 ta = __hfma2(__hmul2(__hmul2(ha[c], k32), dA), sDSx[st][c][blk_lane], accA[p][c]);
                            if (is_s0) ta = __hfma2(oA, sDSy[st][c][blk_lane], ta);
                            accA[p][c] = ta;
                        }
                    }
                    {
                        const uint4 qb = vb ? __ldg(reinterpret_cast<const uint4 *>(pa + g_qdiff)) : make_uint4(0, 0, 0, 0);
                        const half2 dohB = vb ? __ldg(da_p + g_ddiff) : make_half2(0.0f, 0.0f);
                        half2 hb[BN];
#pragma unroll
                        for (int c = 0; c < BN; ++c) hb[c] = make_half2(0.0f, 0.0f);
                        const uint32_t qwb[4] = {qb.x, qb.y, qb.z, qb.w};
#pragma unroll
                        for (int wi = 0; wi < 4; ++wi) {
                            half2 leb, lob, heb, hob;
                            no_int4x8_to_half2x4_sub_v1_raw(qwb[wi], leb, lob, heb, hob);
#pragma unroll
                            for (int c = 0; c < BN; ++c) {
                                const uint4 y = sY[st][c][y_off + wi * 8];
                                hb[c] = __hfma2(leb, *reinterpret_cast<const half2 *>(&y.x), hb[c]);
                                hb[c] = __hfma2(lob, *reinterpret_cast<const half2 *>(&y.y), hb[c]);
                                hb[c] = __hfma2(heb, *reinterpret_cast<const half2 *>(&y.z), hb[c]);
                                hb[c] = __hfma2(hob, *reinterpret_cast<const half2 *>(&y.w), hb[c]);
                            }
                        }
                        const half2 dB = __low2half2(dohB);
                        const half2 oB = __hmul2(dB, __high2half2(dohB));
                        const half2 k32 = __float2half2_rn(32.0f);
#pragma unroll
                        for (int c = 0; c < BN; ++c) {
                            half2 tb = __hfma2(__hmul2(__hmul2(hb[c], k32), dB), sDSx[st][c][blk_lane], accB[p][c]);
                            if (is_s0) tb = __hfma2(oB, sDSy[st][c][blk_lane], tb);
                            accB[p][c] = tb;
                        }
                    }
                } else {
                    const uint8_t * pa = Wp_base + (uint32_t) ra_off * row_qs_stride + b_off;
                    const half2   * da = Dp_base + ra_off * n_blk + b;
                    const uint4 qa = va ? __ldcs(reinterpret_cast<const uint4 *>(pa)) : make_uint4(0, 0, 0, 0);
                    const uint4 qb = vb ? __ldcs(reinterpret_cast<const uint4 *>(pa + g_qdiff)) : make_uint4(0, 0, 0, 0);
                    const half2 dohA = va ? __ldcs(da) : make_half2(0.0f, 0.0f);
                    const half2 dohB = vb ? __ldcs(da + g_ddiff) : make_half2(0.0f, 0.0f);

                    half2 ha[BN], hb[BN];
#pragma unroll
                    for (int c = 0; c < BN; ++c) {
                        ha[c] = make_half2(0.0f, 0.0f);
                        hb[c] = make_half2(0.0f, 0.0f);
                    }
                    const uint32_t qwa[4] = {qa.x, qa.y, qa.z, qa.w};
                    const uint32_t qwb[4] = {qb.x, qb.y, qb.z, qb.w};
#pragma unroll
                    for (int wi = 0; wi < 4; ++wi) {
                        half2 lea, loa, hea, hoa, leb, lob, heb, hob;
                        no_int4x8_to_half2x4_sub_v1_raw(qwa[wi], lea, loa, hea, hoa);
                        no_int4x8_to_half2x4_sub_v1_raw(qwb[wi], leb, lob, heb, hob);
#pragma unroll
                        for (int c = 0; c < BN; ++c) {
                            const uint4 y = sY[st][c][y_off + wi * 8];
                            const half2 y0 = *reinterpret_cast<const half2 *>(&y.x);
                            const half2 y1 = *reinterpret_cast<const half2 *>(&y.y);
                            const half2 y2 = *reinterpret_cast<const half2 *>(&y.z);
                            const half2 y3 = *reinterpret_cast<const half2 *>(&y.w);
                            ha[c] = __hfma2(lea, y0, ha[c]); hb[c] = __hfma2(leb, y0, hb[c]);
                            ha[c] = __hfma2(loa, y1, ha[c]); hb[c] = __hfma2(lob, y1, hb[c]);
                            ha[c] = __hfma2(hea, y2, ha[c]); hb[c] = __hfma2(heb, y2, hb[c]);
                            ha[c] = __hfma2(hoa, y3, ha[c]); hb[c] = __hfma2(hob, y3, hb[c]);
                        }
                    }
                    const half2 dA = __low2half2(dohA), dB = __low2half2(dohB);
                    const half2 oA = __hmul2(dA, __high2half2(dohA));
                    const half2 oB = __hmul2(dB, __high2half2(dohB));
                    const half2 k32 = __float2half2_rn(32.0f);
#pragma unroll
                    for (int c = 0; c < BN; ++c) {
                        const half2 dsx = sDSx[st][c][blk_lane];
                        half2 ta = __hfma2(__hmul2(__hmul2(ha[c], k32), dA), dsx, accA[p][c]);
                        half2 tb = __hfma2(__hmul2(__hmul2(hb[c], k32), dB), dsx, accB[p][c]);
                        if (is_s0) {
                            const half2 dsy = sDSy[st][c][blk_lane];
                            ta = __hfma2(oA, dsy, ta);
                            tb = __hfma2(oB, dsy, tb);
                        }
                        accA[p][c] = ta;
                        accB[p][c] = tb;
                    }
                }
            }
        }
        st = nst;
        __syncthreads();
    }

    constexpr int CTA_ROWS = NWARPS * RPW;
    float * s_peer = reinterpret_cast<float *>(sY);
    if (!CHECK_M || row0 < M) {
#pragma unroll
        for (int p = 0; p < PAIRS; ++p) {
            const int ra = HAS_GATE ? (row0 + p) : (row0 + 2 * p);
            const int rb = HAS_GATE ? (row0 + p) : (row0 + 2 * p + 1);
#pragma unroll
            for (int c = 0; c < BN; ++c) {
                if (!CHECK_N || c < N) {
                    const float2 fa = __half22float2(accA[p][c]);
                    const float2 fb = __half22float2(accB[p][c]);
                    float va = fa.x + fa.y;
                    float vb = fb.x + fb.y;
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        va += __shfl_xor_sync(0xffffffffu, va, off);
                        vb += __shfl_xor_sync(0xffffffffu, vb, off);
                    }
                    if (lane == 0) {
                        if constexpr (HAS_GATE) {
                            if (!CHECK_M || ra < M) {
                                D[(int64_t) c * nbd1_f + ra] = fq4_apply_glu(vb, va, glu_op, glu_limit);
                            }
                        } else {
                            if (!CHECK_M || ra < M) D[(int64_t) c * nbd1_f + ra] = va;
                            if (!CHECK_M || rb < M) D[(int64_t) c * nbd1_f + rb] = vb;
                            if constexpr (PUSH_PEER && !CHECK_M) {
                                s_peer[c * CTA_ROWS + warp_id * RPW + 2 * p + 0] = va;
                                s_peer[c * CTA_ROWS + warp_id * RPW + 2 * p + 1] = vb;
                            }
                        }
                    }
                }
            }
        }
    }
    if constexpr (!HAS_GATE && PUSH_PEER && !CHECK_M) {
        __syncthreads();
        constexpr int Q_PER_ROW = CTA_ROWS >> 2;
        const int total_q = N * Q_PER_ROW;
        for (int idx = tid; idx < total_q; idx += NWARPS * 32) {
            const int c = idx / Q_PER_ROW;
            const int q = idx & (Q_PER_ROW - 1);
            const float * sp = s_peer + c * CTA_ROWS + (q << 2);
            reinterpret_cast<uint2 *>(peer_out + (int64_t) c * nbd1_f + (int64_t) blockIdx.x * CTA_ROWS)[q] =
                nv130_ar_pack_f16_u2(sp[0], sp[1], sp[2], sp[3]);
        }
    }
#else
    GGML_UNUSED_VARS(W_qs, W_do, G_qs, G_do, yh, yds, D, M, N, K, nbd1_f, glu_op, glu_limit, peer_out);
#endif
}

template <int BN, int NWARPS, int RPW, int MIN_CTA, bool FAST_SWIGLU = false, bool CHECK_N = false, bool HAS_GATE = true, bool CHECK_M = false, bool PUSH_PEER = false>
__launch_bounds__(NWARPS * 32, MIN_CTA)
static __global__ void fq4_smalln_pair_bt2_sm60(
        const uint8_t * __restrict__ W_qs,
        const half2   * __restrict__ W_do,
        const uint8_t * __restrict__ G_qs,
        const half2   * __restrict__ G_do,
        const uint4   * __restrict__ yh,
        const float2  * __restrict__ yds,
        float         * __restrict__ D,
        int M, int N, int K, int nbd1_f,
        ggml_glu_op glu_op, float glu_limit,
        half * __restrict__ peer_out = nullptr) {
#if NV130
    static_assert(HAS_GATE || (RPW % 2 == 0), "RPW must be even when !HAS_GATE");
    constexpr int PAIRS = HAS_GATE ? RPW : (RPW / 2);
    constexpr bool USE_PG2 = (BN >= 5 && (PAIRS % 2 == 0));
    __shared__ uint4 sY[2][BN][64];
    __shared__ half2 sDSx[2][BN][2];
    __shared__ half2 sDSy[2][BN][2];

    const int tid      = threadIdx.x;
    const int warp_id  = tid >> 5;
    const int lane     = tid & 31;
    const int is_B     = lane >> 4;
    const int blk_lane = (lane >> 3) & 1;
    const int sub_lane = lane & 7;
    const bool is_s0   = (sub_lane == 0);

    const int row0  = (blockIdx.x * NWARPS + warp_id) * RPW;
    const int n_blk = K >> 8;
    const uint32_t row_qs_stride = (uint32_t) (K >> 1);

    half2 acc[PAIRS][BN];
#pragma unroll
    for (int p = 0; p < PAIRS; ++p)
#pragma unroll
        for (int c = 0; c < BN; ++c)
            acc[p][c] = make_half2(0.0f, 0.0f);

    // Caller guarantees M % RPW == 0 or (CHECK_M && M % RPW == 0 is not required, only M % 8 == 0 when USE_PG2).
    // When CHECK_M and row0 >= M, clamp base row to 0 (safe read, epilogue skips store).
    const int safe_row0 = (CHECK_M && row0 >= M) ? 0 : row0;
    const int64_t w_row0 = HAS_GATE ? (int64_t) safe_row0 : (int64_t) (safe_row0 + is_B);
    const uint8_t * Wp_base = ((HAS_GATE && is_B) ? G_qs : W_qs) + w_row0 * row_qs_stride + (sub_lane << 4);
    const half2   * Dp_base = ((HAS_GATE && is_B) ? G_do : W_do) + w_row0 * n_blk;
    const uint32_t pair_qs_stride = HAS_GATE ? row_qs_stride : (2u * row_qs_stride);
    const int pair_do_stride = HAS_GATE ? n_blk : (2 * n_blk);

    // Prefetch stage 0 with zero-division bitwise indexing (supports BN=2,4,8)
    constexpr int Y_ITERS = (BN + 3) / 4;
    {
        const int nb_tile = min(2, n_blk);
        const int n_u4 = nb_tile << 5;
        if constexpr (BN <= 4) {
            const int sh = (nb_tile == 2) ? 6 : 5;
            const int mask = (1 << sh) - 1;
            if (tid < BN * n_u4) {
                const int c = tid >> sh, rem = tid & mask;
                if constexpr (CHECK_N) {
                    sY[0][c][rem] = (c < N) ? __ldg(&yh[(c * n_blk) * 32 + rem]) : make_uint4(0, 0, 0, 0);
                } else {
                    sY[0][c][rem] = __ldg(&yh[(c * n_blk) * 32 + rem]);
                }
            }
        } else {
            const int yr  = tid & 63;
            const int yc0 = tid >> 6;
            if (yr < n_u4) {
#pragma unroll
                for (int yi = 0; yi < Y_ITERS; ++yi) {
                    const int c = yc0 + yi * 4;
                    if (c < BN) {
                        if constexpr (CHECK_N) {
                            sY[0][c][yr] = (c < N) ? __ldg(&yh[(c * n_blk) * 32 + yr]) : make_uint4(0, 0, 0, 0);
                        } else {
                            sY[0][c][yr] = __ldg(&yh[(c * n_blk) * 32 + yr]);
                        }
                    }
                }
            }
        }
        if (tid < BN * 2) {
            const int c = tid >> 1, lb = tid & 1;
            if (lb < nb_tile && (!CHECK_N || c < N)) {
                const float2 ds = __ldg(&yds[c * n_blk + lb]);
                sDSx[0][c][lb] = __float2half2_rn(ds.x);
                sDSy[0][c][lb] = __floats2half2_rn(ds.y, 0.0f);
            } else {
                sDSx[0][c][lb] = make_half2(0.0f, 0.0f);
                sDSy[0][c][lb] = make_half2(0.0f, 0.0f);
            }
        }
    }
    __syncthreads();

    int st = 0;

    const half2 k32 = __float2half2_rn(32.0f);
    for (int b0 = 0; b0 < n_blk; b0 += 2) {
        const int next_b0 = b0 + 2;
        const bool has_next = (next_b0 < n_blk);
        const int nst = st ^ 1;
        uint4 next_y_val[Y_ITERS];
        bool fetch_y = false;
        int next_c = 0, next_rem = 0;
        float2 next_ds_val = make_float2(0.0f, 0.0f);
        bool fetch_ds = false;
        int next_ds_c = 0, next_ds_lb = 0;

        if constexpr (USE_PG2) {
            // Write next tile straight to sY[nst] to avoid holding next_y_val regs alongside PG=2 pairs
            if (has_next) {
                const int next_nb = min(2, n_blk - next_b0);
                const int n_u4 = next_nb << 5;
                const int yr  = tid & 63;
                const int yc0 = tid >> 6;
                if (yr < n_u4) {
#pragma unroll
                    for (int yi = 0; yi < Y_ITERS; ++yi) {
                        const int c = yc0 + yi * 4;
                        if (c < BN) {
                            if constexpr (CHECK_N) {
                                sY[nst][c][yr] = (c < N) ? __ldg(&yh[(c * n_blk + next_b0) * 32 + yr]) : make_uint4(0, 0, 0, 0);
                            } else {
                                sY[nst][c][yr] = __ldg(&yh[(c * n_blk + next_b0) * 32 + yr]);
                            }
                        }
                    }
                }
                if (tid < BN * 2) {
                    const int c = tid >> 1, lb = tid & 1;
                    if (lb < next_nb && (!CHECK_N || c < N)) {
                        const float2 ds = __ldg(&yds[c * n_blk + next_b0 + lb]);
                        sDSx[nst][c][lb] = __float2half2_rn(ds.x);
                        sDSy[nst][c][lb] = __floats2half2_rn(ds.y, 0.0f);
                    } else {
                        sDSx[nst][c][lb] = make_half2(0.0f, 0.0f);
                        sDSy[nst][c][lb] = make_half2(0.0f, 0.0f);
                    }
                }
            }
        } else if (has_next) {
            const int next_nb = min(2, n_blk - next_b0);
            const int n_u4 = next_nb << 5;
            if constexpr (BN <= 4) {
                const int sh = (next_nb == 2) ? 6 : 5;
                const int mask = (1 << sh) - 1;
                if (tid < BN * n_u4) {
                    next_c = tid >> sh;
                    next_rem = tid & mask;
                    if constexpr (CHECK_N) {
                        next_y_val[0] = (next_c < N) ? __ldg(&yh[(next_c * n_blk + next_b0) * 32 + next_rem]) : make_uint4(0, 0, 0, 0);
                    } else {
                        next_y_val[0] = __ldg(&yh[(next_c * n_blk + next_b0) * 32 + next_rem]);
                    }
                    fetch_y = true;
                }
            } else {
                const int yr  = tid & 63;
                const int yc0 = tid >> 6;
                if (yr < n_u4) {
#pragma unroll
                    for (int yi = 0; yi < Y_ITERS; ++yi) {
                        const int c = yc0 + yi * 4;
                        if (c < BN) {
                            if constexpr (CHECK_N) {
                                next_y_val[yi] = (c < N) ? __ldg(&yh[(c * n_blk + next_b0) * 32 + yr]) : make_uint4(0, 0, 0, 0);
                            } else {
                                next_y_val[yi] = __ldg(&yh[(c * n_blk + next_b0) * 32 + yr]);
                            }
                        }
                    }
                    fetch_y = true;
                }
            }
            if (tid < BN * 2) {
                next_ds_c = tid >> 1;
                next_ds_lb = tid & 1;
                if (next_ds_lb < next_nb && (!CHECK_N || next_ds_c < N)) {
                    next_ds_val = __ldg(&yds[next_ds_c * n_blk + next_b0 + next_ds_lb]);
                    fetch_ds = true;
                }
            }
        }

        const int b = b0 + blk_lane;
        if (b < n_blk) {
            const int y_off = blk_lane * 32 + sub_lane;
            const uint32_t b_off = (uint32_t) b << 7;
            if constexpr (USE_PG2) {
                // PG=2 loop flip: each LDS.128 feeds 2 rows (halves SMEM traffic at REG<=126, STACK:0)
#pragma unroll
                for (int p0 = 0; p0 < PAIRS; p0 += 2) {
                    const uint4 q0 = __ldcs(reinterpret_cast<const uint4 *>(Wp_base + (uint32_t) (p0 + 0) * pair_qs_stride + b_off));
                    const uint4 q1 = __ldcs(reinterpret_cast<const uint4 *>(Wp_base + (uint32_t) (p0 + 1) * pair_qs_stride + b_off));
                    const half2 d0 = __ldcs(Dp_base + (p0 + 0) * pair_do_stride + b);
                    const half2 d1 = __ldcs(Dp_base + (p0 + 1) * pair_do_stride + b);
                    half2 h0[BN], h1[BN];
#pragma unroll
                    for (int c = 0; c < BN; ++c) {
                        h0[c] = make_half2(0.0f, 0.0f);
                        h1[c] = make_half2(0.0f, 0.0f);
                    }
                    const uint32_t w0[4] = {q0.x, q0.y, q0.z, q0.w};
                    const uint32_t w1[4] = {q1.x, q1.y, q1.z, q1.w};
#pragma unroll
                    for (int wi = 0; wi < 4; ++wi) {
                        half2 a0, a1, a2, a3, b0_, b1_, b2_, b3_;
                        no_int4x8_to_half2x4_sub_v1_raw(w0[wi], a0, a1, a2, a3);
                        no_int4x8_to_half2x4_sub_v1_raw(w1[wi], b0_, b1_, b2_, b3_);
#pragma unroll
                        for (int c = 0; c < BN; ++c) {
                            const uint4 y = sY[st][c][y_off + wi * 8];
                            const half2 yx = *reinterpret_cast<const half2 *>(&y.x);
                            const half2 yy = *reinterpret_cast<const half2 *>(&y.y);
                            const half2 yz = *reinterpret_cast<const half2 *>(&y.z);
                            const half2 yw = *reinterpret_cast<const half2 *>(&y.w);
                            h0[c] = __hfma2(a0, yx, h0[c]); h1[c] = __hfma2(b0_, yx, h1[c]);
                            h0[c] = __hfma2(a1, yy, h0[c]); h1[c] = __hfma2(b1_, yy, h1[c]);
                            h0[c] = __hfma2(a2, yz, h0[c]); h1[c] = __hfma2(b2_, yz, h1[c]);
                            h0[c] = __hfma2(a3, yw, h0[c]); h1[c] = __hfma2(b3_, yw, h1[c]);
                        }
                    }
                    const half2 dl0 = __low2half2(d0), d32_0 = __hmul2(dl0, k32), o0 = __hmul2(dl0, __high2half2(d0));
                    const half2 dl1 = __low2half2(d1), d32_1 = __hmul2(dl1, k32), o1 = __hmul2(dl1, __high2half2(d1));
#pragma unroll
                    for (int c = 0; c < BN; ++c) {
                        const half2 sx = sDSx[st][c][blk_lane];
                        const half2 sy = sDSy[st][c][blk_lane];
                        half2 t0 = __hfma2(__hmul2(h0[c], d32_0), sx, acc[p0 + 0][c]);
                        half2 t1 = __hfma2(__hmul2(h1[c], d32_1), sx, acc[p0 + 1][c]);
                        if (is_s0) {
                            t0 = __hfma2(o0, sy, t0);
                            t1 = __hfma2(o1, sy, t1);
                        }
                        acc[p0 + 0][c] = t0;
                        acc[p0 + 1][c] = t1;
                    }
                }
            } else {
#pragma unroll
                for (int p = 0; p < PAIRS; ++p) {
                    const uint4 q = __ldcs(reinterpret_cast<const uint4 *>(Wp_base + (uint32_t) p * pair_qs_stride + b_off));
                    const half2 doh = __ldcs(Dp_base + p * pair_do_stride + b);
                    half2 h[BN];
#pragma unroll
                    for (int c = 0; c < BN; ++c) h[c] = make_half2(0.0f, 0.0f);
                    const uint32_t qw[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
                    for (int wi = 0; wi < 4; ++wi) {
                        half2 le, lo, he, ho;
                        no_int4x8_to_half2x4_sub_v1_raw(qw[wi], le, lo, he, ho);
#pragma unroll
                        for (int c = 0; c < BN; ++c) {
                            const uint4 y = sY[st][c][y_off + wi * 8];
                            h[c] = __hfma2(le, *reinterpret_cast<const half2 *>(&y.x), h[c]);
                            h[c] = __hfma2(lo, *reinterpret_cast<const half2 *>(&y.y), h[c]);
                            h[c] = __hfma2(he, *reinterpret_cast<const half2 *>(&y.z), h[c]);
                            h[c] = __hfma2(ho, *reinterpret_cast<const half2 *>(&y.w), h[c]);
                        }
                    }
                    const half2 d = __low2half2(doh);
                    const half2 d32 = __hmul2(d, k32);
                    const half2 o = __hmul2(d, __high2half2(doh));
#pragma unroll
                    for (int c = 0; c < BN; ++c) {
                        half2 t = __hfma2(__hmul2(h[c], d32), sDSx[st][c][blk_lane], acc[p][c]);
                        if (is_s0) t = __hfma2(o, sDSy[st][c][blk_lane], t);
                        acc[p][c] = t;
                    }
                }
            }
        }

        // Write fetched next stage into SMEM after compute (non-PG2 path)
        if constexpr (!USE_PG2) {
            if (has_next) {
                if (fetch_y) {
                    if constexpr (BN <= 4) {
                        sY[nst][next_c][next_rem] = next_y_val[0];
                    } else {
                        const int yr  = tid & 63;
                        const int yc0 = tid >> 6;
#pragma unroll
                        for (int yi = 0; yi < Y_ITERS; ++yi) {
                            const int c = yc0 + yi * 4;
                            if (c < BN) sY[nst][c][yr] = next_y_val[yi];
                        }
                    }
                }
                if (tid < BN * 2) {
                    sDSx[nst][next_ds_c][next_ds_lb] = fetch_ds ? __float2half2_rn(next_ds_val.x) : make_half2(0.0f, 0.0f);
                    sDSy[nst][next_ds_c][next_ds_lb] = fetch_ds ? __floats2half2_rn(next_ds_val.y, 0.0f) : make_half2(0.0f, 0.0f);
                }
            }
        }
        st = nst;
        __syncthreads();
    }

    constexpr int CTA_ROWS = NWARPS * RPW;
    float * s_peer = reinterpret_cast<float *>(sY);
#pragma unroll
    for (int p = 0; p < PAIRS; ++p) {
        const int r = HAS_GATE ? (row0 + p) : (row0 + 2 * p + is_B);
#pragma unroll
        for (int c = 0; c < BN; ++c) {
            float v = __low2float(acc[p][c]) + __high2float(acc[p][c]);
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                v += __shfl_xor_sync(0xffffffffu, v, off);
            }
            if constexpr (HAS_GATE) {
                const float other = __shfl_xor_sync(0xffffffffu, v, 16);
                if (lane == 0 && (!CHECK_N || c < N) && (!CHECK_M || r < M)) {
                    // lane 0 has is_B=0 (Up=v), other has is_B=1 (Gate=other)
                    if constexpr (FAST_SWIGLU) {
                        D[(int64_t) c * nbd1_f + r] = (other / (1.0f + __expf(-other))) * v;
                    } else {
                        D[(int64_t) c * nbd1_f + r] = fq4_apply_glu(other, v, glu_op, glu_limit);
                    }
                }
            } else {
                if ((lane & 15) == 0 && (!CHECK_N || c < N) && (!CHECK_M || r < M)) {
                    D[(int64_t) c * nbd1_f + r] = v;
                    if constexpr (PUSH_PEER && !CHECK_M) {
                        s_peer[c * CTA_ROWS + warp_id * RPW + 2 * p + is_B] = v;
                    }
                }
            }
        }
    }
    if constexpr (!HAS_GATE && PUSH_PEER && !CHECK_M) {
        __syncthreads();
        constexpr int Q_PER_ROW = CTA_ROWS >> 2;
        const int total_q = N * Q_PER_ROW;
        for (int idx = tid; idx < total_q; idx += NWARPS * 32) {
            const int c = idx / Q_PER_ROW;
            const int q = idx & (Q_PER_ROW - 1);
            const float * sp = s_peer + c * CTA_ROWS + (q << 2);
            reinterpret_cast<uint2 *>(peer_out + (int64_t) c * nbd1_f + (int64_t) blockIdx.x * CTA_ROWS)[q] =
                nv130_ar_pack_f16_u2(sp[0], sp[1], sp[2], sp[3]);
        }
    }
#else
    GGML_UNUSED_VARS(W_qs, W_do, G_qs, G_do, yh, yds, D, M, N, K, nbd1_f, glu_op, glu_limit, peer_out);
#endif
}

template <int BN, int NWARPS, int RPW>
__launch_bounds__(NWARPS * 32)
static __global__ void fq4_smalln_mwpr_sm60(
        const uint8_t * __restrict__ W_qs,
        const half2   * __restrict__ W_do,
        const uint4   * __restrict__ yh,
        const float2  * __restrict__ yds,
        float         * __restrict__ D,
        int M, int N, int K, int nbd1_f) {
#if NV130
    __shared__ float smem[NWARPS][RPW][BN];

    const int warp_id  = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int blk_lane = warp_id * 4 + (lane >> 3);
    const int sub_lane = lane & 7;
    const int blk_step = NWARPS * 4;
    const bool is_s0   = (sub_lane == 0);

    const int row0  = blockIdx.x * RPW;
    if (row0 >= M) return;
    const int n_blk = K >> 8;
    const int64_t row_qs_stride = K >> 1;

    half2 acc[RPW][BN];
#pragma unroll
    for (int r = 0; r < RPW; ++r)
#pragma unroll
        for (int c = 0; c < BN; ++c)
            acc[r][c] = make_half2(0.0f, 0.0f);

    for (int b = blk_lane; b < n_blk; b += blk_step) {
        half2 dsx[BN], dsy[BN];
#pragma unroll
        for (int c = 0; c < BN; ++c) {
            if (c < N) {
                const float2 ds = __ldg(&yds[(int64_t) c * n_blk + b]);
                dsx[c] = __float2half2_rn(ds.x);
                dsy[c] = __floats2half2_rn(ds.y, 0.0f);
            } else {
                dsx[c] = make_half2(0.0f, 0.0f);
                dsy[c] = make_half2(0.0f, 0.0f);
            }
        }
        const int y_base = b * 32 + sub_lane;
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const int row = row0 + r;
            if (row < M) {
                const uint4 q4 = __ldg(reinterpret_cast<const uint4 *>(W_qs + (int64_t) row * row_qs_stride + ((int64_t) b << 7)) + sub_lane);
                const half2 doh = __ldg(&W_do[(int64_t) row * n_blk + b]);
                const half2 d_h = __low2half2(doh);
                const half2 o_h = __hmul2(d_h, __high2half2(doh));
                half2 h[BN];
#pragma unroll
                for (int c = 0; c < BN; ++c) h[c] = make_half2(0.0f, 0.0f);
                const uint32_t qw[4] = {q4.x, q4.y, q4.z, q4.w};
#pragma unroll
                for (int wi = 0; wi < 4; ++wi) {
                    half2 le, lo, he, ho;
                    no_int4x8_to_half2x4_sub_v1_raw(qw[wi], le, lo, he, ho);
#pragma unroll
                    for (int c = 0; c < BN; ++c) {
                        if (c < N) {
                            const uint4 y = __ldg(&yh[(int64_t) c * n_blk * 32 + y_base + wi * 8]);
                            h[c] = __hfma2(le, *reinterpret_cast<const half2 *>(&y.x), h[c]);
                            h[c] = __hfma2(lo, *reinterpret_cast<const half2 *>(&y.y), h[c]);
                            h[c] = __hfma2(he, *reinterpret_cast<const half2 *>(&y.z), h[c]);
                            h[c] = __hfma2(ho, *reinterpret_cast<const half2 *>(&y.w), h[c]);
                        }
                    }
                }
                const half2 k32 = __float2half2_rn(32.0f);
#pragma unroll
                for (int c = 0; c < BN; ++c) {
                    half2 t = __hfma2(__hmul2(__hmul2(h[c], k32), d_h), dsx[c], acc[r][c]);
                    if (is_s0) t = __hfma2(o_h, dsy[c], t);
                    acc[r][c] = t;
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < RPW; ++r) {
#pragma unroll
        for (int c = 0; c < BN; ++c) {
            const float2 f = __half22float2(acc[r][c]);
            float v = f.x + f.y;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
            if (lane == 0) smem[warp_id][r][c] = v;
        }
    }
    __syncthreads();
    if (warp_id == 0) {
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            if (row0 + r < M && lane < N) {
                float v = 0.0f;
#pragma unroll
                for (int w = 0; w < NWARPS; ++w) v += smem[w][r][lane];
                D[(int64_t) lane * nbd1_f + row0 + r] = v;
            }
        }
    }
#else
    GGML_UNUSED_VARS(W_qs, W_do, yh, yds, D, M, N, K, nbd1_f);
#endif
}

// ============================================================================
// 3. Reg-Y Warp-Shfl + .H0_H0/.H1_H1 PTX HFMA2 + Stream-K GEMM (N = 5..128 planar)
//    MODE_SUB=1 (N=5..64): zero-PRMT subnormal unpack + exact d*(h*sc + o*sum_x)
//                          at K=256 flush (+3.5..8.4% faster than PRMT!).
//    MODE_SUB=0 (N=65..128): PRMT-1024 unpack + Yd scale at K=256 flush (12.1 TF).
// ============================================================================
template <int BM, int BN, int THR, int BK, int DB, int K_CHUNK, bool STREAM_K, int MODE_SUB, int MIN_CTAS>
__launch_bounds__(THR, MIN_CTAS)
static __global__ void fq4_gemm_regy_sm60(
        const uint8_t * __restrict__ W_qs,
        const half2   * __restrict__ W_do,
        const half    * __restrict__ Yh,
        const float   * __restrict__ Yd,
        const float2  * __restrict__ Yds,
        float         * __restrict__ D,
        int M, int N, int K, int ldc, int n_ctas) {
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

    const int n_blk = K >> 8;
    const int64_t row_qs_stride = K >> 1;
    const int tiles_m = (M + BM - 1) / BM, tiles_n = (N + BN - 1) / BN;
    const int n_chunks = K / K_CHUNK, total_work = tiles_m * tiles_n * n_chunks;

    int w_start, w_end;
    if constexpr (STREAM_K) {
        w_start = (total_work * (int) blockIdx.x) / n_ctas;
        w_end   = (total_work * ((int) blockIdx.x + 1)) / n_ctas;
    } else {
        constexpr int GROUP_M = 8;
        const int linear = blockIdx.y * gridDim.x + blockIdx.x;
        const int num_in_grp = GROUP_M * gridDim.y;
        const int grp_id = linear / num_in_grp, first_m = grp_id * GROUP_M;
        const int grp_sz = min((int) gridDim.x - first_m, GROUP_M), rem = linear % num_in_grp;
        const int tile_id = (rem / grp_sz) * tiles_m + (first_m + (rem % grp_sz));
        w_start = tile_id * n_chunks;
        w_end   = w_start + n_chunks;
    }

    int cur_w = w_start;
    while (cur_w < w_end) {
        const int tile_id = cur_w / n_chunks;
        const int kc_start = cur_w - tile_id * n_chunks;
        const int kc_end = min(w_end, (tile_id + 1) * n_chunks) - tile_id * n_chunks;
        const bool is_full = (!STREAM_K) || (kc_start == 0 && kc_end == n_chunks);
        const int blk_m = (tile_id % tiles_m) * BM, blk_n = (tile_id / tiles_m) * BN;

        const int gm = blk_m + w_r;
        const uint8_t * Wp = (gm < M) ? (W_qs + (int64_t) gm * row_qs_stride) : nullptr;
        const half2   * Dp = (gm < M) ? (W_do + (int64_t) gm * n_blk) : nullptr;
        const half * Yp0 = (blk_n + y_col0 + 0 < N) ? (Yh + (int64_t) (blk_n + y_col0 + 0) * K + y_k0) : nullptr;
        const half * Yp1 = (blk_n + y_col0 + 1 < N) ? (Yh + (int64_t) (blk_n + y_col0 + 1) * K + y_k0) : nullptr;

        uint32_t h_acc[4][TN];
        float    f_acc[8][TN];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < TN; ++j) h_acc[i][j] = 0u;
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int j = 0; j < TN; ++j) f_acc[i][j] = 0.0f;

        uint32_t w_q[W_ITERS];
        half2 w_d_h2, w_o_h2;
        uint32_t y_reg[K_PER_LANE];

        auto load_w = [&](int kt) {
            if (!Wp) {
#pragma unroll
                for (int w = 0; w < W_ITERS; ++w) w_q[w] = 0u;
                return;
            }
            if constexpr (W_ITERS == 4) {
                const uint4 q4 = __ldg(reinterpret_cast<const uint4 *>(Wp + ((kt * BK) >> 1)));
                w_q[0] = q4.x; w_q[1] = q4.y; w_q[2] = q4.z; w_q[3] = q4.w;
            } else if constexpr (W_ITERS == 2) {
                const uint2 q2 = __ldg(reinterpret_cast<const uint2 *>(Wp + ((kt * BK) >> 1)));
                w_q[0] = q2.x; w_q[1] = q2.y;
            } else {
                const int k0 = kt * BK + w_h * 8;
                w_q[0] = __ldg(reinterpret_cast<const uint32_t *>(Wp + (k0 >> 1)));
            }
        };
        auto store_w = [&](int st) {
#pragma unroll
            for (int w = 0; w < W_ITERS; ++w) {
                const int k_off = (THR == 128) ? (w_h * 8) : (w * 8);
                if constexpr (MODE_SUB == 1) {
                    half2 le, lo, he, ho;
                    no_int4x8_to_half2x4_sub_v1_raw(w_q[w], le, lo, he, ho);
                    sW[st][k_off + 0][w_r] = __low2half(le);  sW[st][k_off + 1][w_r] = __high2half(le);
                    sW[st][k_off + 2][w_r] = __low2half(lo);  sW[st][k_off + 3][w_r] = __high2half(lo);
                    sW[st][k_off + 4][w_r] = __low2half(he);  sW[st][k_off + 5][w_r] = __high2half(he);
                    sW[st][k_off + 6][w_r] = __low2half(ho);  sW[st][k_off + 7][w_r] = __high2half(ho);
                } else {
                    half2 w0, w1, w2, w3;
                    fq4_unpack8_prmt_h2x4(w_q[w], w_d_h2, w_o_h2, w0, w1, w2, w3);
                    sW[st][k_off + 0][w_r] = __low2half(w0);  sW[st][k_off + 1][w_r] = __high2half(w0);
                    sW[st][k_off + 2][w_r] = __low2half(w1);  sW[st][k_off + 3][w_r] = __high2half(w1);
                    sW[st][k_off + 4][w_r] = __low2half(w2);  sW[st][k_off + 5][w_r] = __high2half(w2);
                    sW[st][k_off + 6][w_r] = __low2half(w3);  sW[st][k_off + 7][w_r] = __high2half(w3);
                }
            }
        };
        auto load_y = [&](int kt) {
            const int koff = kt * BK;
            if constexpr (K_PER_LANE == 8) {
                const uint4 r0 = Yp0 ? __ldg(reinterpret_cast<const uint4 *>(Yp0 + koff)) : make_uint4(0, 0, 0, 0);
                const uint4 r1 = Yp1 ? __ldg(reinterpret_cast<const uint4 *>(Yp1 + koff)) : make_uint4(0, 0, 0, 0);
                const uint32_t a[4] = {r0.x, r0.y, r0.z, r0.w}, b[4] = {r1.x, r1.y, r1.z, r1.w};
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    y_reg[t * 2 + 0] = __byte_perm(a[t], b[t], 0x5410u);
                    y_reg[t * 2 + 1] = __byte_perm(a[t], b[t], 0x7632u);
                }
            } else if constexpr (K_PER_LANE == 4) {
                const uint2 r0 = Yp0 ? __ldg(reinterpret_cast<const uint2 *>(Yp0 + koff)) : make_uint2(0, 0);
                const uint2 r1 = Yp1 ? __ldg(reinterpret_cast<const uint2 *>(Yp1 + koff)) : make_uint2(0, 0);
                y_reg[0] = __byte_perm(r0.x, r1.x, 0x5410u); y_reg[1] = __byte_perm(r0.x, r1.x, 0x7632u);
                y_reg[2] = __byte_perm(r0.y, r1.y, 0x5410u); y_reg[3] = __byte_perm(r0.y, r1.y, 0x7632u);
            } else {
                const uint32_t r0 = Yp0 ? __ldg(reinterpret_cast<const uint32_t *>(Yp0 + koff)) : 0u;
                const uint32_t r1 = Yp1 ? __ldg(reinterpret_cast<const uint32_t *>(Yp1 + koff)) : 0u;
                y_reg[0] = __byte_perm(r0, r1, 0x5410u); y_reg[1] = __byte_perm(r0, r1, 0x7632u);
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
                    for (int i = 0; i < 4; ++i) fq4_hfma2_h0h1(h_acc[i][p * 2 + 0], h_acc[i][p * 2 + 1], wv[i], yp);
                }
            }
        };

        for (int kc = kc_start; kc < kc_end; ++kc) {
            if constexpr (MODE_SUB == 0) {
                const half2 doh = Dp ? __ldg(&Dp[kc]) : make_half2(0.0f, 0.0f);
                w_d_h2 = __low2half2(doh);
                w_o_h2 = __high2half2(doh);
            }

            const int kt0 = kc * TPC;
            if constexpr (DB == 1) {
                load_w(kt0); store_w(0); load_y(kt0); __syncthreads();
                for (int ti = 0; ti < TPC; ++ti) {
                    const int st = ti & 1, nst = st ^ 1;
                    if constexpr (MODE_SUB == 1 && K_PER_LANE == 8) {
                        uint4 nr0 = make_uint4(0, 0, 0, 0), nr1 = make_uint4(0, 0, 0, 0);
                        if (ti + 1 < TPC) {
                            load_w(kt0 + ti + 1);
                            const int koff = (kt0 + ti + 1) * BK;
                            if (Yp0) nr0 = __ldg(reinterpret_cast<const uint4 *>(Yp0 + koff));
                            if (Yp1) nr1 = __ldg(reinterpret_cast<const uint4 *>(Yp1 + koff));
                        }
                        comp(st);
                        if (ti + 1 < TPC) {
                            store_w(nst);
                            const uint32_t a[4] = {nr0.x, nr0.y, nr0.z, nr0.w}, b[4] = {nr1.x, nr1.y, nr1.z, nr1.w};
#pragma unroll
                            for (int t = 0; t < 4; ++t) {
                                y_reg[t * 2 + 0] = __byte_perm(a[t], b[t], 0x5410u);
                                y_reg[t * 2 + 1] = __byte_perm(a[t], b[t], 0x7632u);
                            }
                            __syncthreads();
                        }
                    } else if constexpr (MODE_SUB == 1 && K_PER_LANE == 4) {
                        uint2 nr0 = make_uint2(0, 0), nr1 = make_uint2(0, 0);
                        if (ti + 1 < TPC) {
                            load_w(kt0 + ti + 1);
                            const int koff = (kt0 + ti + 1) * BK;
                            if (Yp0) nr0 = __ldg(reinterpret_cast<const uint2 *>(Yp0 + koff));
                            if (Yp1) nr1 = __ldg(reinterpret_cast<const uint2 *>(Yp1 + koff));
                        }
                        comp(st);
                        if (ti + 1 < TPC) {
                            store_w(nst);
                            y_reg[0] = __byte_perm(nr0.x, nr1.x, 0x5410u);
                            y_reg[1] = __byte_perm(nr0.x, nr1.x, 0x7632u);
                            y_reg[2] = __byte_perm(nr0.y, nr1.y, 0x5410u);
                            y_reg[3] = __byte_perm(nr0.y, nr1.y, 0x7632u);
                            __syncthreads();
                        }
                    } else {
                        if (ti + 1 < TPC) load_w(kt0 + ti + 1);
                        comp(st);
                        if (ti + 1 < TPC) { store_w(nst); load_y(kt0 + ti + 1); __syncthreads(); }
                    }
                }
            } else {
                for (int ti = 0; ti < TPC; ++ti) {
                    load_w(kt0 + ti); store_w(0); load_y(kt0 + ti); __syncthreads();
                    comp(0);
                    if (ti + 1 < TPC) __syncthreads();
                }
            }
            if constexpr (MODE_SUB == 1) {
                float d_r[8], o_r[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int row = blk_m + tm_base + i;
                    const float2 dof = (row < M) ? __half22float2(__ldg(&W_do[(int64_t) row * n_blk + kc])) : make_float2(0.0f, 0.0f);
                    d_r[i] = dof.x;
                    o_r[i] = dof.y;
                }
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    const int col = blk_n + tn_base + j;
                    const float2 ds = (col < N) ? __ldg(&Yds[col * n_chunks + kc]) : make_float2(0.0f, 0.0f);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float2 f2 = __half22float2(*reinterpret_cast<const half2 *>(&h_acc[i][j]));
                        f_acc[i * 2 + 0][j] = fmaf(d_r[i * 2 + 0], fmaf(f2.x, ds.x, o_r[i * 2 + 0] * ds.y), f_acc[i * 2 + 0][j]);
                        f_acc[i * 2 + 1][j] = fmaf(d_r[i * 2 + 1], fmaf(f2.y, ds.x, o_r[i * 2 + 1] * ds.y), f_acc[i * 2 + 1][j]);
                        h_acc[i][j] = 0u;
                    }
                }
            } else {
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    const int col = blk_n + tn_base + j;
                    const float sc = (col < N) ? __ldg(&Yd[col * n_chunks + kc]) : 0.0f;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float2 f2 = __half22float2(*reinterpret_cast<const half2 *>(&h_acc[i][j]));
                        f_acc[i * 2 + 0][j] += f2.x * sc;
                        f_acc[i * 2 + 1][j] += f2.y * sc;
                        h_acc[i][j] = 0u;
                    }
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
                        float * out = &D[(int64_t) col * ldc + row];
                        if (is_full) *out = f_acc[i][j];
                        else atomicAdd(out, f_acc[i][j]);
                    }
                }
            }
        }
        cur_w = (tile_id + 1) * n_chunks;
    }
#else
    GGML_UNUSED_VARS(W_qs, W_do, Yh, Yd, Yds, D, M, N, K, ldc, n_ctas);
#endif
}

// ============================================================================
// 4. Non-planar AoS Fallback Kernels (Small-N & Tiled HFMA2)
// ============================================================================
template <int BN, int NWARPS, int RPW>
__launch_bounds__(NWARPS * 32)
static __global__ void fq4_gemm_smalln_f16_aos_sm60(
        const uint8_t * __restrict__ W_qs,
        const half    * __restrict__ Y_f16,
        float         * __restrict__ D,
        int M, int N, int K, int nb01_bytes, int nbd1_f) {
#if NV130
    __shared__ uint4 sY[BN][32];

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int row0    = (blockIdx.x * NWARPS + warp_id) * RPW;
    const int col0    = blockIdx.y * BN;
    const int n_blk   = K >> 8;

    float acc[RPW][BN];
#pragma unroll
    for (int r = 0; r < RPW; ++r)
#pragma unroll
        for (int c = 0; c < BN; ++c)
            acc[r][c] = 0.0f;

    for (int b = 0; b < n_blk; ++b) {
        for (int idx = tid; idx < BN * 32; idx += NWARPS * 32) {
            const int c = idx >> 5;
            const int l = idx & 31;
            const int col = col0 + c;
            sY[c][l] = (col < N)
                ? __ldg(reinterpret_cast<const uint4 *>(Y_f16 + (int64_t) col * K + ((int64_t) b << 8)) + l)
                : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        if (row0 < M) {
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                const int row = row0 + r;
                if (row < M) {
                    const block_fq4_256 * blk = reinterpret_cast<const block_fq4_256 *>(W_qs + (int64_t) row * nb01_bytes) + b;
                    const uint32_t q = __ldg(reinterpret_cast<const uint32_t *>(blk->qs) + lane);
                    const half2 doh  = __ldg(reinterpret_cast<const half2 *>(blk));
                    half2 w0, w1, w2, w3;
                    fq4_unpack8_prmt_h2x4(q, __low2half2(doh), __high2half2(doh), w0, w1, w2, w3);

#pragma unroll
                    for (int c = 0; c < BN; ++c) {
                        const uint4 y = sY[c][lane];
                        half2 s = __hmul2(w0, *reinterpret_cast<const half2 *>(&y.x));
                        s = __hfma2(w1, *reinterpret_cast<const half2 *>(&y.y), s);
                        s = __hfma2(w2, *reinterpret_cast<const half2 *>(&y.z), s);
                        s = __hfma2(w3, *reinterpret_cast<const half2 *>(&y.w), s);
                        const float2 sf = __half22float2(s);
                        acc[r][c] += sf.x + sf.y;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (row0 < M) {
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            if (row0 + r < M) {
#pragma unroll
                for (int c = 0; c < BN; ++c) {
                    const int col = col0 + c;
                    if (col < N) {
                        float v = acc[r][c];
#pragma unroll
                        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
                        if (lane == 0) D[(int64_t) col * nbd1_f + row0 + r] = v;
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(W_qs, Y_f16, D, M, N, K, nb01_bytes, nbd1_f);
#endif
}

template <int BM, int BN, int BK, int TM, int TN, int MIN_CTA, int GROUP_M = 8>
__launch_bounds__((BM / TM) * (BN / TN), MIN_CTA)
static __global__ void fq4_gemm_hfma2_tiled_aos_sm60(
        const uint8_t * __restrict__ W_qs,
        const half    * __restrict__ Y_f16,
        float         * __restrict__ D,
        int M, int N, int K, int nb01_bytes, int nbd1_f) {
#if NV130
    constexpr int NT_M = BM / TM;
    constexpr int NT_N = BN / TN;
    constexpr int NTHR = NT_M * NT_N;

    __shared__ half sW[2][BK][BM + 8];
    __shared__ half sY[2][BK][BN + 8];

    const int n_tiles_m = (M + BM - 1) / BM;
    const int n_tiles_n = (N + BN - 1) / BN;
    const int bid = blockIdx.y * n_tiles_m + blockIdx.x;
    const int grp_sz = GROUP_M * n_tiles_n;
    const int grp_id = bid / grp_sz;
    const int first_m = grp_id * GROUP_M;
    const int grp_m = min(GROUP_M, n_tiles_m - first_m);
    const int in_grp = bid - grp_id * grp_sz;
    const int tile_m = first_m + (in_grp % grp_m);
    const int tile_n = in_grp / grp_m;

    const int m0 = tile_m * BM;
    const int n0 = tile_n * BN;

    const int tid = threadIdx.x;
    const int tm  = tid % NT_M;
    const int tn  = tid / NT_M;

    float acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j)
            acc[i][j] = 0.0f;

    constexpr int W_LOADS = BM * (BK / 8);
    constexpr int Y_LOADS = BN * (BK / 8);

    auto load_tile = [&](int st, int k_base) {
        const int b = k_base >> 8;
#pragma unroll
        for (int idx = tid; idx < W_LOADS; idx += NTHR) {
            const int lm = idx / (BK / 8);
            const int lk = (idx % (BK / 8)) * 8;
            const int gm = m0 + lm;
            half2 w0, w1, w2, w3;
            if (gm < M) {
                const block_fq4_256 * blk = reinterpret_cast<const block_fq4_256 *>(W_qs + (int64_t) gm * nb01_bytes) + b;
                const uint32_t q = __ldg(reinterpret_cast<const uint32_t *>(blk->qs + (((k_base + lk) & 255) >> 1)));
                const half2 doh  = __ldg(reinterpret_cast<const half2 *>(blk));
                fq4_unpack8_prmt_h2x4(q, __low2half2(doh), __high2half2(doh), w0, w1, w2, w3);
            } else {
                w0 = w1 = w2 = w3 = make_half2(0.0f, 0.0f);
            }
            sW[st][lk + 0][lm] = __low2half(w0);
            sW[st][lk + 1][lm] = __high2half(w0);
            sW[st][lk + 2][lm] = __low2half(w1);
            sW[st][lk + 3][lm] = __high2half(w1);
            sW[st][lk + 4][lm] = __low2half(w2);
            sW[st][lk + 5][lm] = __high2half(w2);
            sW[st][lk + 6][lm] = __low2half(w3);
            sW[st][lk + 7][lm] = __high2half(w3);
        }
#pragma unroll
        for (int idx = tid; idx < Y_LOADS; idx += NTHR) {
            const int ln = idx / (BK / 8);
            const int lk = (idx % (BK / 8)) * 8;
            const int gn = n0 + ln;
            uint4 yv = (gn < N) ? __ldg(reinterpret_cast<const uint4 *>(Y_f16 + (int64_t) gn * K + k_base + lk))
                                : make_uint4(0, 0, 0, 0);
            const half * yp = reinterpret_cast<const half *>(&yv);
#pragma unroll
            for (int u = 0; u < 8; ++u) sY[st][lk + u][ln] = yp[u];
        }
    };

    load_tile(0, 0);
    __syncthreads();

    int st = 0;
    half2 hacc[TM / 2][TN];
#pragma unroll
    for (int i = 0; i < TM / 2; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j)
            hacc[i][j] = make_half2(0.0f, 0.0f);

    for (int k_base = 0; k_base < K; k_base += BK) {
        const int next_st = st ^ 1;
        if (k_base + BK < K) load_tile(next_st, k_base + BK);

#pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            half2 wv[TM / 2];
            half2 yv[TN];
            if constexpr (TM == 8) {
                const uint4 wu = *reinterpret_cast<const uint4 *>(&sW[st][kk][tm * 8]);
                const half2 * wp = reinterpret_cast<const half2 *>(&wu);
                wv[0] = wp[0]; wv[1] = wp[1]; wv[2] = wp[2]; wv[3] = wp[3];
            } else {
                const uint2 wu = *reinterpret_cast<const uint2 *>(&sW[st][kk][tm * 4]);
                const half2 * wp = reinterpret_cast<const half2 *>(&wu);
                wv[0] = wp[0]; wv[1] = wp[1];
            }
            if constexpr (TN == 8) {
                const uint4 yu = *reinterpret_cast<const uint4 *>(&sY[st][kk][tn * 8]);
                const half2 * yh = reinterpret_cast<const half2 *>(&yu);
                yv[0] = __low2half2(yh[0]); yv[1] = __high2half2(yh[0]);
                yv[2] = __low2half2(yh[1]); yv[3] = __high2half2(yh[1]);
                yv[4] = __low2half2(yh[2]); yv[5] = __high2half2(yh[2]);
                yv[6] = __low2half2(yh[3]); yv[7] = __high2half2(yh[3]);
            } else {
                const uint2 yu = *reinterpret_cast<const uint2 *>(&sY[st][kk][tn * 4]);
                const half2 * yh = reinterpret_cast<const half2 *>(&yu);
                yv[0] = __low2half2(yh[0]); yv[1] = __high2half2(yh[0]);
                yv[2] = __low2half2(yh[1]); yv[3] = __high2half2(yh[1]);
            }
#pragma unroll
            for (int i = 0; i < TM / 2; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j)
                    hacc[i][j] = __hfma2(wv[i], yv[j], hacc[i][j]);
        }

        if (((k_base + BK) & 255) == 0 || k_base + BK >= K) {
#pragma unroll
            for (int i = 0; i < TM / 2; ++i) {
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    const float2 f = __half22float2(hacc[i][j]);
                    acc[i * 2 + 0][j] += f.x;
                    acc[i * 2 + 1][j] += f.y;
                    hacc[i][j] = make_half2(0.0f, 0.0f);
                }
            }
        }
        st = next_st;
        __syncthreads();
    }

#pragma unroll
    for (int j = 0; j < TN; ++j) {
        const int gn = n0 + tn * TN + j;
        if (gn < N) {
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                const int gm = m0 + tm * TM + i;
                if (gm < M) D[(int64_t) gn * nbd1_f + gm] = acc[i][j];
            }
        }
    }
#else
    GGML_UNUSED_VARS(W_qs, Y_f16, D, M, N, K, nb01_bytes, nbd1_f);
#endif
}

static void fq4_zero_dst_cols(float * D_ptr, int M, int N, int ldc, cudaStream_t stream) {
    if (ldc == M) {
        CUDA_CHECK(cudaMemsetAsync(D_ptr, 0, (size_t) N * M * sizeof(float), stream));
    } else {
        CUDA_CHECK(cudaMemset2DAsync(D_ptr, (size_t) ldc * sizeof(float), 0, (size_t) M * sizeof(float), (size_t) N, stream));
    }
}

static void fq4_launch_regy_single(
        const uint8_t * W_qs, const half2 * W_do,
        const half * Yh, const float * Yd, const float2 * Yds,
        float * D_ptr, int M, int N, int K, int ldc,
        cudaStream_t stream) {
    const int tiles_m = (M + 63) / 64;
    if (N <= 16) {
        const int n_ctas = 336;
        const int tiles_n = (N + 15) / 16;
        if (tiles_m * tiles_n < n_ctas) {
            fq4_zero_dst_cols(D_ptr, M, N, ldc, stream);
            fq4_gemm_regy_sm60<64, 16, 64, 32, 1, 256, true, 1, 6><<<n_ctas, 64, 0, stream>>>(
                W_qs, W_do, Yh, nullptr, Yds, D_ptr, M, N, K, ldc, n_ctas);
        } else {
            fq4_gemm_regy_sm60<64, 16, 64, 32, 1, 256, false, 1, 6><<<dim3(tiles_m, tiles_n), 64, 0, stream>>>(
                W_qs, W_do, Yh, nullptr, Yds, D_ptr, M, N, K, ldc, 0);
        }
        return;
    }
    if (N <= 32) {
        const int n_ctas = 336;
        const int tiles_n = (N + 31) / 32;
        if (tiles_m * tiles_n < n_ctas) {
            fq4_zero_dst_cols(D_ptr, M, N, ldc, stream);
            fq4_gemm_regy_sm60<64, 32, 64, 32, 1, 256, true, 1, 6><<<n_ctas, 64, 0, stream>>>(
                W_qs, W_do, Yh, nullptr, Yds, D_ptr, M, N, K, ldc, n_ctas);
        } else {
            fq4_gemm_regy_sm60<64, 32, 64, 32, 1, 256, false, 1, 6><<<dim3(tiles_m, tiles_n), 64, 0, stream>>>(
                W_qs, W_do, Yh, nullptr, Yds, D_ptr, M, N, K, ldc, 0);
        }
        return;
    }
    if (N <= 64) {
        const int n_ctas = 280;
        const int tiles_n = (N + 63) / 64;
        if (tiles_m * tiles_n < n_ctas) {
            fq4_zero_dst_cols(D_ptr, M, N, ldc, stream);
            fq4_gemm_regy_sm60<64, 64, 64, 16, 1, 256, true, 1, 6><<<n_ctas, 64, 0, stream>>>(
                W_qs, W_do, Yh, nullptr, Yds, D_ptr, M, N, K, ldc, n_ctas);
        } else {
            fq4_gemm_regy_sm60<64, 64, 64, 16, 1, 256, false, 1, 6><<<dim3(tiles_m, tiles_n), 64, 0, stream>>>(
                W_qs, W_do, Yh, nullptr, Yds, D_ptr, M, N, K, ldc, 0);
        }
        return;
    }
    // N in 65..128 (PRMT-1024 path: 12.1 TF vs 11.7 TF subnormal)
    const int n_ctas = 168;
    const int tiles_n = (N + 127) / 128;
    if (tiles_m * tiles_n < n_ctas) {
        fq4_zero_dst_cols(D_ptr, M, N, ldc, stream);
        fq4_gemm_regy_sm60<64, 128, 128, 16, 1, 256, true, 0, 3><<<n_ctas, 128, 0, stream>>>(
            W_qs, W_do, Yh, Yd, nullptr, D_ptr, M, N, K, ldc, n_ctas);
    } else {
        fq4_gemm_regy_sm60<64, 128, 128, 16, 1, 256, false, 0, 3><<<dim3(tiles_m, tiles_n), 128, 0, stream>>>(
            W_qs, W_do, Yh, Yd, nullptr, D_ptr, M, N, K, ldc, 0);
    }
}

static void fq4_launch_aos_single(
        const uint8_t * W_ptr, const half * Y_f16,
        float * D_ptr, int M, int N, int K, int nb01_bytes, int nbd1_f,
        cudaStream_t stream) {
    if (N <= 8) {
        constexpr int NWARPS = 4;
        constexpr int RPW = 2;
        dim3 grid((M + NWARPS * RPW - 1) / (NWARPS * RPW), 1);
        if (N <= 2)      fq4_gemm_smalln_f16_aos_sm60<2, NWARPS, RPW><<<grid, NWARPS * 32, 0, stream>>>(W_ptr, Y_f16, D_ptr, M, N, K, nb01_bytes, nbd1_f);
        else if (N <= 4) fq4_gemm_smalln_f16_aos_sm60<4, NWARPS, RPW><<<grid, NWARPS * 32, 0, stream>>>(W_ptr, Y_f16, D_ptr, M, N, K, nb01_bytes, nbd1_f);
        else             fq4_gemm_smalln_f16_aos_sm60<8, NWARPS, RPW><<<grid, NWARPS * 32, 0, stream>>>(W_ptr, Y_f16, D_ptr, M, N, K, nb01_bytes, nbd1_f);
        return;
    }
    if (N <= 32) {
        dim3 grid((M + 63) / 64, (N + 31) / 32);
        fq4_gemm_hfma2_tiled_aos_sm60<64, 32, 32, 4, 4, 1><<<grid, 128, 0, stream>>>(W_ptr, Y_f16, D_ptr, M, N, K, nb01_bytes, nbd1_f);
        return;
    }
    if (N <= 128) {
        dim3 grid((M + 63) / 64, (N + 63) / 64);
        fq4_gemm_hfma2_tiled_aos_sm60<64, 64, 16, 4, 8, 1><<<grid, 128, 0, stream>>>(W_ptr, Y_f16, D_ptr, M, N, K, nb01_bytes, nbd1_f);
        return;
    }
    dim3 grid((M + 127) / 128, (N + 127) / 128);
    fq4_gemm_hfma2_tiled_aos_sm60<128, 128, 16, 8, 8, 2><<<grid, 256, 0, stream>>>(W_ptr, Y_f16, D_ptr, M, N, K, nb01_bytes, nbd1_f);
}

static void fq4_emit_f32_glu(
        const float * g_ptr, const float * u_ptr, float * D_ptr,
        int64_t M, int64_t N, int nbd1_f,
        ggml_glu_op glu_op, float glu_limit, cudaStream_t stream) {
    if (nbd1_f == M) {
        const int64_t total = N * M;
        fq4_f32_glu_sm60<<<(unsigned int) ((total + 255) / 256), 256, 0, stream>>>(
            g_ptr, u_ptr, D_ptr, total, glu_op, glu_limit);
    } else {
        for (int64_t c = 0; c < N; ++c) {
            fq4_f32_glu_sm60<<<(unsigned int) ((M + 255) / 256), 256, 0, stream>>>(
                g_ptr + c * M, u_ptr + c * M, D_ptr + c * nbd1_f, M, glu_op, glu_limit);
        }
    }
}

// ============================================================================
// Host Dispatch Entrypoint
// ============================================================================
bool ggml_cuda_mul_mat_fq4(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst,
        const ggml_tensor * gate,
        ggml_glu_op glu_op,
        float glu_limit) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!nv_is_130(cc) || !nv_opt_fq4()) {
        return false;
    }
    if (src0->type != GGML_TYPE_FQ4_256 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return false;
    }
    const int64_t K = src0->ne[0];
    const int64_t M = src0->ne[1];
    const int64_t N = src1->ne[1];
    if (K <= 0 || M <= 0 || N <= 0 || (K % QK_FQ4_256) != 0) {
        return false;
    }
    if (src0->nb[0] != sizeof(block_fq4_256) || src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float)) {
        return false;
    }
    if (!ggml_cuda_is_aligned(src1, 16) || (src1->nb[1] % 16) != 0) {
        return false;
    }
    const bool has_gate = (gate != nullptr);
    if (has_gate) {
        if (gate->type != GGML_TYPE_FQ4_256 || !ggml_are_same_shape(gate, src0) || !ggml_are_same_stride(gate, src0)) {
            return false;
        }
    }

    cudaStream_t stream = ctx.stream();
    bool w_planar = false;
    const uint8_t * W_ptr = static_cast<const uint8_t *>(ggml_cuda_get_padded_weight(src0, stream, &w_planar));
    bool g_planar = false;
    const uint8_t * G_ptr = has_gate ? static_cast<const uint8_t *>(ggml_cuda_get_padded_weight(gate, stream, &g_planar)) : nullptr;
    if (has_gate && w_planar != g_planar) {
        return false;
    }

    const int64_t total_blocks = M * (K / QK_FQ4_256);
    const half2 * W_do = w_planar ? reinterpret_cast<const half2 *>(W_ptr + (size_t) total_blocks * 128) : nullptr;
    const half2 * G_do = (has_gate && g_planar) ? reinterpret_cast<const half2 *>(G_ptr + (size_t) total_blocks * 128) : nullptr;

    const float * X_ptr = static_cast<const float *>(src1->data);
    float       * D_ptr = static_cast<float *>(dst->data);
    const int nb01_bytes = (int) src0->nb[1];
    const int nb11_f     = (int) (src1->nb[1] / sizeof(float));
    const int nbd1_f     = (int) (dst->nb[1] / sizeof(float));

    // Path 1: N == 1 GEMV (subnormal even/odd pre-pack + LDG.128 + y_pack_cache)
    if (N == 1) {
        const int n_blk = (int) (K / QK_FQ4_256);
        const size_t yh_bytes  = (size_t) n_blk * 32 * sizeof(uint4);
        const size_t yds_bytes = (size_t) n_blk * sizeof(float2);
        ggml_cuda_pool_alloc<uint4>  yh_alloc(ctx.pool());
        ggml_cuda_pool_alloc<float2> yds_alloc(ctx.pool());
        const uint4  * yh_ptr  = nullptr;
        const float2 * yds_ptr = nullptr;
        bool need_pack = true;
        {
            const void   * c_yh  = nullptr;
            const float2 * c_yds = nullptr;
            if (ctx.y_pack_cache_find(src1->data, ggml_backend_cuda_context::Y_PACK_FMT_FQ4_EO,
                    K, 1, 1, src1->nb[1], 0, c_yh, c_yds)) {
                yh_ptr    = reinterpret_cast<const uint4 *>(c_yh);
                yds_ptr   = c_yds;
                need_pack = false;
            } else {
                int      slot  = -1;
                void   * r_yh  = nullptr;
                float2 * r_yds = nullptr;
                if (ctx.y_pack_cache_reserve(src1, src1->data, ggml_backend_cuda_context::Y_PACK_FMT_FQ4_EO,
                        K, 1, 1, src1->nb[1], 0, yh_bytes, yds_bytes, slot, r_yh, r_yds)) {
                    yh_ptr  = reinterpret_cast<const uint4 *>(r_yh);
                    yds_ptr = r_yds;
                }
            }
        }
        if (need_pack) {
            uint4  * p_yh  = nullptr;
            float2 * p_yds = nullptr;
            if (yh_ptr != nullptr) {
                p_yh  = const_cast<uint4 *>(yh_ptr);
                p_yds = const_cast<float2 *>(yds_ptr);
            } else {
                yh_alloc.alloc((size_t) n_blk * 32);
                yds_alloc.alloc((size_t) n_blk);
                p_yh    = yh_alloc.get();
                p_yds   = yds_alloc.get();
                yh_ptr  = p_yh;
                yds_ptr = p_yds;
            }
            const int pack_thr = n_blk * 32;
            fq4_pack_y_eo_sm60<<<(pack_thr + 127) / 128, 128, 0, stream>>>(
                X_ptr, p_yh, p_yds, 1, (int) K, nb11_f);
        }

        if (w_planar) {
            if (has_gate) {
                if (M % 2 == 0 && M <= 5120) {
                    fq4_gemv_n1_mwpr_sm60<4, 2, true, false><<<(int) (M / 2), 128, 0, stream>>>(
                        W_ptr, W_do, G_ptr, G_do, yh_ptr, yds_ptr, D_ptr, (int) M, (int) K, glu_op, glu_limit);
                } else if (M % 4 == 0) {
                    fq4_gemv_n1_mwpr_sm60<4, 4, true, false><<<(int) (M / 4), 128, 0, stream>>>(
                        W_ptr, W_do, G_ptr, G_do, yh_ptr, yds_ptr, D_ptr, (int) M, (int) K, glu_op, glu_limit);
                } else {
                    fq4_gemv_n1_mwpr_sm60<4, 2, true, true><<<(int) ((M + 1) / 2), 128, 0, stream>>>(
                        W_ptr, W_do, G_ptr, G_do, yh_ptr, yds_ptr, D_ptr, (int) M, (int) K, glu_op, glu_limit);
                }
            } else {
                auto try_claim_ar_n1 = [&](int64_t rpw) -> half * {
                    if ((M % rpw) == 0 &&
                            ctx.ar_push.peer != nullptr && !ctx.ar_push.pushed &&
                            ctx.ar_push.node == dst && ctx.ar_push.ne == int64_t(M) &&
                            (((uintptr_t) ctx.ar_push.peer) & 7) == 0) {
                        ctx.ar_push.pushed = true;
                        return ctx.ar_push.peer;
                    }
                    return nullptr;
                };
                if (M <= 512) {
                    fq4_gemv_n1_mwpr_sm60<4, 1, false, false><<<(int) M, 128, 0, stream>>>(
                        W_ptr, W_do, nullptr, nullptr, yh_ptr, yds_ptr, D_ptr, (int) M, (int) K, glu_op, glu_limit);
                } else if (M >= 2048 && (M % 8 == 0)) {
                    if (half * ar_peer = try_claim_ar_n1(8)) {
                        fq4_gemv_n1_mwpr_sm60<4, 8, false, false, true><<<(int) (M / 8), 128, 0, stream>>>(
                            W_ptr, W_do, nullptr, nullptr, yh_ptr, yds_ptr, D_ptr, (int) M, (int) K, glu_op, glu_limit, ar_peer);
                    } else {
                        fq4_gemv_n1_mwpr_sm60<4, 8, false, false, false><<<(int) (M / 8), 128, 0, stream>>>(
                            W_ptr, W_do, nullptr, nullptr, yh_ptr, yds_ptr, D_ptr, (int) M, (int) K, glu_op, glu_limit);
                    }
                } else if (M % 4 == 0) {
                    if (half * ar_peer = try_claim_ar_n1(4)) {
                        fq4_gemv_n1_mwpr_sm60<4, 4, false, false, true><<<(int) (M / 4), 128, 0, stream>>>(
                            W_ptr, W_do, nullptr, nullptr, yh_ptr, yds_ptr, D_ptr, (int) M, (int) K, glu_op, glu_limit, ar_peer);
                    } else {
                        fq4_gemv_n1_mwpr_sm60<4, 4, false, false, false><<<(int) (M / 4), 128, 0, stream>>>(
                            W_ptr, W_do, nullptr, nullptr, yh_ptr, yds_ptr, D_ptr, (int) M, (int) K, glu_op, glu_limit);
                    }
                } else {
                    fq4_gemv_n1_mwpr_sm60<4, 2, false, true><<<(int) ((M + 1) / 2), 128, 0, stream>>>(
                        W_ptr, W_do, nullptr, nullptr, yh_ptr, yds_ptr, D_ptr, (int) M, (int) K, glu_op, glu_limit);
                }
            }
        } else {
            constexpr int NWARPS = 4;
            constexpr int RPW    = 2;
            const int grid = (int) ((M + NWARPS * RPW - 1) / (NWARPS * RPW));
            if (has_gate) {
                fq4_gemv_n1_sm60<NWARPS, RPW, true, false><<<grid, NWARPS * 32, 0, stream>>>(
                    W_ptr, nullptr, G_ptr, nullptr, yh_ptr, yds_ptr, D_ptr, (int) M, (int) K, nb01_bytes, glu_op, glu_limit);
            } else {
                fq4_gemv_n1_sm60<NWARPS, RPW, false, false><<<grid, NWARPS * 32, 0, stream>>>(
                    W_ptr, nullptr, nullptr, nullptr, yh_ptr, yds_ptr, D_ptr, (int) M, (int) K, nb01_bytes, glu_op, glu_limit);
            }
        }
        return true;
    }

    // Path 2: N in 2..8 planar -> paired-row subnormal HFMA2 (bank-conflict-free yh layout + y_pack_cache)
    if (N <= 8 && w_planar) {
        const int n_blk = (int) (K / QK_FQ4_256);
        const size_t yh_bytes  = (size_t) N * n_blk * 32 * sizeof(uint4);
        const size_t yds_bytes = (size_t) N * n_blk * sizeof(float2);
        ggml_cuda_pool_alloc<uint4>  yh_alloc(ctx.pool());
        ggml_cuda_pool_alloc<float2> yds_alloc(ctx.pool());
        const uint4  * yh_ptr  = nullptr;
        const float2 * yds_ptr = nullptr;
        bool need_pack = true;
        {
            const void   * c_yh  = nullptr;
            const float2 * c_yds = nullptr;
            if (ctx.y_pack_cache_find(src1->data, ggml_backend_cuda_context::Y_PACK_FMT_FQ4_EO,
                    K, N, N, src1->nb[1], 0, c_yh, c_yds)) {
                yh_ptr    = reinterpret_cast<const uint4 *>(c_yh);
                yds_ptr   = c_yds;
                need_pack = false;
            } else {
                int      slot  = -1;
                void   * r_yh  = nullptr;
                float2 * r_yds = nullptr;
                if (ctx.y_pack_cache_reserve(src1, src1->data, ggml_backend_cuda_context::Y_PACK_FMT_FQ4_EO,
                        K, N, N, src1->nb[1], 0, yh_bytes, yds_bytes, slot, r_yh, r_yds)) {
                    yh_ptr  = reinterpret_cast<const uint4 *>(r_yh);
                    yds_ptr = r_yds;
                }
            }
        }
        if (need_pack) {
            uint4  * p_yh  = nullptr;
            float2 * p_yds = nullptr;
            if (yh_ptr != nullptr) {
                p_yh  = const_cast<uint4 *>(yh_ptr);
                p_yds = const_cast<float2 *>(yds_ptr);
            } else {
                yh_alloc.alloc((size_t) N * n_blk * 32);
                yds_alloc.alloc((size_t) N * n_blk);
                p_yh    = yh_alloc.get();
                p_yds   = yds_alloc.get();
                yh_ptr  = p_yh;
                yds_ptr = p_yds;
            }
            const int pack_thr = (int) N * n_blk * 32;
            fq4_pack_y_eo_sm60<<<(pack_thr + 127) / 128, 128, 0, stream>>>(
                X_ptr, p_yh, p_yds, (int) N, (int) K, nb11_f);
        }

        auto try_claim_ar = [&](int64_t cta_rows) -> half * {
            if (!has_gate && (M % cta_rows) == 0 && (int64_t) nbd1_f == M &&
                    ctx.ar_push.peer != nullptr && !ctx.ar_push.pushed &&
                    ctx.ar_push.node == dst && ctx.ar_push.ne == int64_t(M) * N &&
                    (((uintptr_t) ctx.ar_push.peer) & 7) == 0) {
                ctx.ar_push.pushed = true;
                return ctx.ar_push.peer;
            }
            return nullptr;
        };

        if (N <= 2) {
            if (has_gate) {
                if (N == 2 && (M % 32 == 0)) {
                    if (glu_op == GGML_GLU_OP_SWIGLU) {
                        fq4_smalln_pair_bt2_sm60<2, 8, 4, 2, true><<<(unsigned int) (M / 32), 256, 0, stream>>>(
                            W_ptr, W_do, G_ptr, G_do, yh_ptr, yds_ptr,
                            D_ptr, (int) M, (int) N, (int) K, nbd1_f, glu_op, glu_limit);
                    } else {
                        fq4_smalln_pair_bt2_sm60<2, 8, 4, 2, false><<<(unsigned int) (M / 32), 256, 0, stream>>>(
                            W_ptr, W_do, G_ptr, G_do, yh_ptr, yds_ptr,
                            D_ptr, (int) M, (int) N, (int) K, nbd1_f, glu_op, glu_limit);
                    }
                } else if (N == 2 && (M % 16 == 0)) {
                    fq4_smalln_pair_db_sm60<2, 8, 2, true, 3, false, false, true, true><<<(unsigned int) (M / 16), 256, 0, stream>>>(
                        W_ptr, W_do, G_ptr, G_do, yh_ptr, yds_ptr,
                        D_ptr, (int) M, (int) N, (int) K, nbd1_f, glu_op, glu_limit);
                } else {
                    fq4_smalln_pair_db_sm60<2, 8, 2, true, 3, true, true, true, true><<<(unsigned int) ((M + 15) / 16), 256, 0, stream>>>(
                        W_ptr, W_do, G_ptr, G_do, yh_ptr, yds_ptr,
                        D_ptr, (int) M, (int) N, (int) K, nbd1_f, glu_op, glu_limit);
                }
            } else if (M <= 512) {
                fq4_smalln_mwpr_sm60<2, 4, 1><<<(unsigned int) M, 128, 0, stream>>>(
                    W_ptr, W_do, yh_ptr, yds_ptr,
                    D_ptr, (int) M, (int) N, (int) K, nbd1_f);
            } else if (N == 2 && M <= 4096 && (M % 16 == 0)) {
                if (half * ar_peer = try_claim_ar(16)) {
                    fq4_smalln_pair_db_sm60<2, 4, 4, false, 6, false, false, true, true, true><<<(unsigned int) (M / 16), 128, 0, stream>>>(
                        W_ptr, W_do, nullptr, nullptr, yh_ptr, yds_ptr,
                        D_ptr, (int) M, (int) N, (int) K, nbd1_f, glu_op, glu_limit, ar_peer);
                } else {
                    fq4_smalln_pair_db_sm60<2, 4, 4, false, 6, false, false, true, true, false><<<(unsigned int) (M / 16), 128, 0, stream>>>(
                        W_ptr, W_do, nullptr, nullptr, yh_ptr, yds_ptr,
                        D_ptr, (int) M, (int) N, (int) K, nbd1_f, glu_op, glu_limit);
                }
            } else if (N == 2 && (M % 32 == 0)) {
                if (half * ar_peer = try_claim_ar(32)) {
                    fq4_smalln_pair_db_sm60<2, 8, 4, false, 3, false, false, true, true, true><<<(unsigned int) (M / 32), 256, 0, stream>>>(
                        W_ptr, W_do, nullptr, nullptr, yh_ptr, yds_ptr,
                        D_ptr, (int) M, (int) N, (int) K, nbd1_f, glu_op, glu_limit, ar_peer);
                } else {
                    fq4_smalln_pair_db_sm60<2, 8, 4, false, 3, false, false, true, true, false><<<(unsigned int) (M / 32), 256, 0, stream>>>(
                        W_ptr, W_do, nullptr, nullptr, yh_ptr, yds_ptr,
                        D_ptr, (int) M, (int) N, (int) K, nbd1_f, glu_op, glu_limit);
                }
            } else {
                dim3 grid((unsigned int) ((M + 31) / 32), 1);
                fq4_smalln_pair_db_sm60<2, 8, 4, false, 3, true, true, true, true><<<grid, 256, 0, stream>>>(
                    W_ptr, W_do, nullptr, nullptr, yh_ptr, yds_ptr,
                    D_ptr, (int) M, (int) N, (int) K, nbd1_f, glu_op, glu_limit);
            }
        } else if (N <= 4) {
            const bool exact_n4 = (N == 4);
            if (has_gate) {
                if (exact_n4 && (M % 32 == 0)) {
                    if (glu_op == GGML_GLU_OP_SWIGLU) {
                        fq4_smalln_pair_bt2_sm60<4, 8, 4, 2, true><<<(unsigned int) (M / 32), 256, 0, stream>>>(
                            W_ptr, W_do, G_ptr, G_do, yh_ptr, yds_ptr,
                            D_ptr, (int) M, (int) N, (int) K, nbd1_f, glu_op, glu_limit);
                    } else {
                        fq4_smalln_pair_bt2_sm60<4, 8, 4, 2, false><<<(unsigned int) (M / 32), 256, 0, stream>>>(
                            W_ptr, W_do, G_ptr, G_do, yh_ptr, yds_ptr,
                            D_ptr, (int) M, (int) N, (int) K, nbd1_f, glu_op, glu_limit);
                    }
                } else if (!exact_n4 && (M % 32 == 0)) {
                    if (glu_op == GGML_GLU_OP_SWIGLU) {
                        fq4_smalln_pair_bt2_sm60<4, 8, 4, 2, true, true><<<(unsigned int) (M / 32), 256, 0, stream>>>(
                            W_ptr, W_do, G_ptr, G_do, yh_ptr, yds_ptr,
                            D_ptr, (int) M, (int) N, (int) K, nbd1_f, glu_op, glu_limit);
                    } else {
                        fq4_smalln_pair_bt2_sm60<4, 8, 4, 2, false, true><<<(unsigned int) (M / 32), 256, 0, stream>>>(
                            W_ptr, W_do, G_ptr, G_do, yh_ptr, yds_ptr,
                            D_ptr, (int) M, (int) N, (int) K, nbd1_f, glu_op, glu_limit);
                    }
                } else if (exact_n4 && (M % 16 == 0)) {
                    fq4_smalln_pair_db_sm60<4, 8, 2, true, 2, false, false, true, false><<<(unsigned int) (M / 16), 256, 0, stream>>>(
                        W_ptr, W_do, G_ptr, G_do, yh_ptr, yds_ptr,
                        D_ptr, (int) M, (int) N, (int) K, nbd1_f, glu_op, glu_limit);
                } else {
                    fq4_smalln_pair_db_sm60<4, 8, 2, true, 2, true, true, true, false><<<(unsigned int) ((M + 15) / 16), 256, 0, stream>>>(
                        W_ptr, W_do, G_ptr, G_do, yh_ptr, yds_ptr,
                        D_ptr, (int) M, (int) N, (int) K, nbd1_f, glu_op, glu_limit);
                }
            } else if (M <= 512) {
                fq4_smalln_mwpr_sm60<4, 4, 1><<<(unsigned int) M, 128, 0, stream>>>(
                    W_ptr, W_do, yh_ptr, yds_ptr,
                    D_ptr, (int) M, (int) N, (int) K, nbd1_f);
            } else if (exact_n4 && M <= 4096 && (M % 16 == 0)) {
                if (half * ar_peer = try_claim_ar(16)) {
                    fq4_smalln_pair_db_sm60<4, 4, 4, false, 3, false, false, true, true, true><<<(unsigned int) (M / 16), 128, 0, stream>>>(
                        W_ptr, W_do, nullptr, nullptr, yh_ptr, yds_ptr,
                        D_ptr, (int) M, (int) N, (int) K, nbd1_f, glu_op, glu_limit, ar_peer);
                } else {
                    fq4_smalln_pair_db_sm60<4, 4, 4, false, 3, false, false, true, true, false><<<(unsigned int) (M / 16), 128, 0, stream>>>(
                        W_ptr, W_do, nullptr, nullptr, yh_ptr, yds_ptr,
                        D_ptr, (int) M, (int) N, (int) K, nbd1_f, glu_op, glu_limit);
                }
            } else if (exact_n4 && (M % 32 == 0)) {
                if (half * ar_peer = try_claim_ar(32)) {
                    fq4_smalln_pair_db_sm60<4, 8, 4, false, 2, false, false, true, true, true><<<(unsigned int) (M / 32), 256, 0, stream>>>(
                        W_ptr, W_do, nullptr, nullptr, yh_ptr, yds_ptr,
                        D_ptr, (int) M, (int) N, (int) K, nbd1_f, glu_op, glu_limit, ar_peer);
                } else {
                    fq4_smalln_pair_db_sm60<4, 8, 4, false, 2, false, false, true, true, false><<<(unsigned int) (M / 32), 256, 0, stream>>>(
                        W_ptr, W_do, nullptr, nullptr, yh_ptr, yds_ptr,
                        D_ptr, (int) M, (int) N, (int) K, nbd1_f, glu_op, glu_limit);
                }
            } else if (M % 32 == 0) {
                if (half * ar_peer = try_claim_ar(32)) {
                    fq4_smalln_pair_db_sm60<4, 8, 4, false, 2, false, true, true, true, true><<<(unsigned int) (M / 32), 256, 0, stream>>>(
                        W_ptr, W_do, nullptr, nullptr, yh_ptr, yds_ptr,
                        D_ptr, (int) M, (int) N, (int) K, nbd1_f, glu_op, glu_limit, ar_peer);
                } else {
                    fq4_smalln_pair_db_sm60<4, 8, 4, false, 2, false, true, true, true, false><<<(unsigned int) (M / 32), 256, 0, stream>>>(
                        W_ptr, W_do, nullptr, nullptr, yh_ptr, yds_ptr,
                        D_ptr, (int) M, (int) N, (int) K, nbd1_f, glu_op, glu_limit);
                }
            } else {
                fq4_smalln_pair_db_sm60<4, 8, 4, false, 2, true, true, true, true><<<(unsigned int) ((M + 31) / 32), 256, 0, stream>>>(
                    W_ptr, W_do, nullptr, nullptr, yh_ptr, yds_ptr,
                    D_ptr, (int) M, (int) N, (int) K, nbd1_f, glu_op, glu_limit);
            }
        } else if (N == 5) {
            // Exact BN=5 (10 KB sY, CHECK_N=false, PG=2 for even PAIRS) for DFlash2 n=4 verify
            if (has_gate) {
                if ((M >= 4096) && (M % 32 == 0) && (glu_op == GGML_GLU_OP_SWIGLU)) {
                    fq4_smalln_pair_bt2_sm60<5, 8, 4, 2, true, false, true><<<(unsigned int) (M / 32), 256, 0, stream>>>(
                        W_ptr, W_do, G_ptr, G_do, yh_ptr, yds_ptr,
                        D_ptr, (int) M, (int) N, (int) K, nbd1_f, glu_op, glu_limit);
                } else if (M % 16 == 0) {
                    if (glu_op == GGML_GLU_OP_SWIGLU) {
                        fq4_smalln_pair_bt2_sm60<5, 8, 2, 3, true><<<(unsigned int) (M / 16), 256, 0, stream>>>(
                            W_ptr, W_do, G_ptr, G_do, yh_ptr, yds_ptr,
                            D_ptr, (int) M, (int) N, (int) K, nbd1_f, glu_op, glu_limit);
                    } else {
                        fq4_smalln_pair_bt2_sm60<5, 8, 2, 3, false><<<(unsigned int) (M / 16), 256, 0, stream>>>(
                            W_ptr, W_do, G_ptr, G_do, yh_ptr, yds_ptr,
                            D_ptr, (int) M, (int) N, (int) K, nbd1_f, glu_op, glu_limit);
                    }
                } else {
                    fq4_smalln_pair_db_sm60<8, 8, 2, true, 2, true, true, false, false><<<(unsigned int) ((M + 15) / 16), 256, 0, stream>>>(
                        W_ptr, W_do, G_ptr, G_do, yh_ptr, yds_ptr,
                        D_ptr, (int) M, (int) N, (int) K, nbd1_f, glu_op, glu_limit);
                }
            } else if (M <= 512) {
                fq4_smalln_mwpr_sm60<5, 4, 1><<<(unsigned int) M, 128, 0, stream>>>(
                    W_ptr, W_do, yh_ptr, yds_ptr,
                    D_ptr, (int) M, (int) N, (int) K, nbd1_f);
            } else if (M <= 4096 && (M % 16 == 0)) {
                if (half * ar_peer = try_claim_ar(16)) {
                    fq4_smalln_pair_bt2_sm60<5, 8, 2, 3, false, false, false, false, true><<<(unsigned int) (M / 16), 256, 0, stream>>>(
                        W_ptr, W_do, nullptr, nullptr, yh_ptr, yds_ptr,
                        D_ptr, (int) M, (int) N, (int) K, nbd1_f, glu_op, glu_limit, ar_peer);
                } else {
                    fq4_smalln_pair_bt2_sm60<5, 8, 2, 3, false, false, false, false, false><<<(unsigned int) (M / 16), 256, 0, stream>>>(
                        W_ptr, W_do, nullptr, nullptr, yh_ptr, yds_ptr,
                        D_ptr, (int) M, (int) N, (int) K, nbd1_f, glu_op, glu_limit);
                }
            } else if ((M > 4096) && (M % 64 == 0)) {
                if (half * ar_peer = try_claim_ar(64)) {
                    fq4_smalln_pair_bt2_sm60<5, 8, 8, 2, false, false, false, false, true><<<(unsigned int) (M / 64), 256, 0, stream>>>(
                        W_ptr, W_do, nullptr, nullptr, yh_ptr, yds_ptr,
                        D_ptr, (int) M, (int) N, (int) K, nbd1_f, glu_op, glu_limit, ar_peer);
                } else {
                    fq4_smalln_pair_bt2_sm60<5, 8, 8, 2, false, false, false, false, false><<<(unsigned int) (M / 64), 256, 0, stream>>>(
                        W_ptr, W_do, nullptr, nullptr, yh_ptr, yds_ptr,
                        D_ptr, (int) M, (int) N, (int) K, nbd1_f, glu_op, glu_limit);
                }
            } else if ((M > 4096) && (M % 8 == 0)) {
                fq4_smalln_pair_bt2_sm60<5, 8, 8, 2, false, false, false, true><<<(unsigned int) ((M + 63) / 64), 256, 0, stream>>>(
                    W_ptr, W_do, nullptr, nullptr, yh_ptr, yds_ptr,
                    D_ptr, (int) M, (int) N, (int) K, nbd1_f, glu_op, glu_limit);
            } else if (M % 32 == 0) {
                if (half * ar_peer = try_claim_ar(32)) {
                    fq4_smalln_pair_bt2_sm60<5, 8, 4, 2, false, false, false, false, true><<<(unsigned int) (M / 32), 256, 0, stream>>>(
                        W_ptr, W_do, nullptr, nullptr, yh_ptr, yds_ptr,
                        D_ptr, (int) M, (int) N, (int) K, nbd1_f, glu_op, glu_limit, ar_peer);
                } else {
                    fq4_smalln_pair_bt2_sm60<5, 8, 4, 2, false, false, false, false, false><<<(unsigned int) (M / 32), 256, 0, stream>>>(
                        W_ptr, W_do, nullptr, nullptr, yh_ptr, yds_ptr,
                        D_ptr, (int) M, (int) N, (int) K, nbd1_f, glu_op, glu_limit);
                }
            } else {
                fq4_smalln_pair_db_sm60<8, 8, 4, false, 2, true, true, false, false><<<(unsigned int) ((M + 31) / 32), 256, 0, stream>>>(
                    W_ptr, W_do, nullptr, nullptr, yh_ptr, yds_ptr,
                    D_ptr, (int) M, (int) N, (int) K, nbd1_f, glu_op, glu_limit);
            }
        } else {
            // N in 6..8 -> double-buffered 16 KB sY BN=8 (PG=2 PAIRS=4 cuts sY load/LDS in half)
            const bool exact_n8 = (N == 8);
            if (has_gate) {
                if (exact_n8 && (M >= 4096) && (M % 32 == 0) && (glu_op == GGML_GLU_OP_SWIGLU)) {
                    fq4_smalln_pair_bt2_sm60<8, 8, 4, 2, true, false, true><<<(unsigned int) (M / 32), 256, 0, stream>>>(
                        W_ptr, W_do, G_ptr, G_do, yh_ptr, yds_ptr,
                        D_ptr, (int) M, (int) N, (int) K, nbd1_f, glu_op, glu_limit);
                } else if (!exact_n8 && (M >= 4096) && (M % 32 == 0) && (glu_op == GGML_GLU_OP_SWIGLU)) {
                    fq4_smalln_pair_bt2_sm60<8, 8, 4, 2, true, true, true><<<(unsigned int) (M / 32), 256, 0, stream>>>(
                        W_ptr, W_do, G_ptr, G_do, yh_ptr, yds_ptr,
                        D_ptr, (int) M, (int) N, (int) K, nbd1_f, glu_op, glu_limit);
                } else if (exact_n8 && (M % 16 == 0)) {
                    if (glu_op == GGML_GLU_OP_SWIGLU) {
                        fq4_smalln_pair_bt2_sm60<8, 8, 2, 2, true><<<(unsigned int) (M / 16), 256, 0, stream>>>(
                            W_ptr, W_do, G_ptr, G_do, yh_ptr, yds_ptr,
                            D_ptr, (int) M, (int) N, (int) K, nbd1_f, glu_op, glu_limit);
                    } else {
                        fq4_smalln_pair_bt2_sm60<8, 8, 2, 2, false><<<(unsigned int) (M / 16), 256, 0, stream>>>(
                            W_ptr, W_do, G_ptr, G_do, yh_ptr, yds_ptr,
                            D_ptr, (int) M, (int) N, (int) K, nbd1_f, glu_op, glu_limit);
                    }
                } else if (!exact_n8 && (M % 16 == 0)) {
                    if (glu_op == GGML_GLU_OP_SWIGLU) {
                        fq4_smalln_pair_bt2_sm60<8, 8, 2, 2, true, true><<<(unsigned int) (M / 16), 256, 0, stream>>>(
                            W_ptr, W_do, G_ptr, G_do, yh_ptr, yds_ptr,
                            D_ptr, (int) M, (int) N, (int) K, nbd1_f, glu_op, glu_limit);
                    } else {
                        fq4_smalln_pair_bt2_sm60<8, 8, 2, 2, false, true><<<(unsigned int) (M / 16), 256, 0, stream>>>(
                            W_ptr, W_do, G_ptr, G_do, yh_ptr, yds_ptr,
                            D_ptr, (int) M, (int) N, (int) K, nbd1_f, glu_op, glu_limit);
                    }
                } else {
                    fq4_smalln_pair_db_sm60<8, 8, 2, true, 2, true, true, false, false><<<(unsigned int) ((M + 15) / 16), 256, 0, stream>>>(
                        W_ptr, W_do, G_ptr, G_do, yh_ptr, yds_ptr,
                        D_ptr, (int) M, (int) N, (int) K, nbd1_f, glu_op, glu_limit);
                }
            } else if (M <= 512) {
                fq4_smalln_mwpr_sm60<8, 4, 1><<<(unsigned int) M, 128, 0, stream>>>(
                    W_ptr, W_do, yh_ptr, yds_ptr,
                    D_ptr, (int) M, (int) N, (int) K, nbd1_f);
            } else if (exact_n8 && M <= 4096 && (M % 16 == 0)) {
                if (half * ar_peer = try_claim_ar(16)) {
                    fq4_smalln_pair_bt2_sm60<8, 8, 2, 2, false, false, false, false, true><<<(unsigned int) (M / 16), 256, 0, stream>>>(
                        W_ptr, W_do, nullptr, nullptr, yh_ptr, yds_ptr,
                        D_ptr, (int) M, (int) N, (int) K, nbd1_f, glu_op, glu_limit, ar_peer);
                } else {
                    fq4_smalln_pair_bt2_sm60<8, 8, 2, 2, false, false, false, false, false><<<(unsigned int) (M / 16), 256, 0, stream>>>(
                        W_ptr, W_do, nullptr, nullptr, yh_ptr, yds_ptr,
                        D_ptr, (int) M, (int) N, (int) K, nbd1_f, glu_op, glu_limit);
                }
            } else if (exact_n8 && (M > 4096) && (M % 64 == 0)) {
                if (half * ar_peer = try_claim_ar(64)) {
                    fq4_smalln_pair_bt2_sm60<8, 8, 8, 2, false, false, false, false, true><<<(unsigned int) (M / 64), 256, 0, stream>>>(
                        W_ptr, W_do, nullptr, nullptr, yh_ptr, yds_ptr,
                        D_ptr, (int) M, (int) N, (int) K, nbd1_f, glu_op, glu_limit, ar_peer);
                } else {
                    fq4_smalln_pair_bt2_sm60<8, 8, 8, 2, false, false, false, false, false><<<(unsigned int) (M / 64), 256, 0, stream>>>(
                        W_ptr, W_do, nullptr, nullptr, yh_ptr, yds_ptr,
                        D_ptr, (int) M, (int) N, (int) K, nbd1_f, glu_op, glu_limit);
                }
            } else if (exact_n8 && (M > 4096) && (M % 8 == 0)) {
                fq4_smalln_pair_bt2_sm60<8, 8, 8, 2, false, false, false, true><<<(unsigned int) ((M + 63) / 64), 256, 0, stream>>>(
                    W_ptr, W_do, nullptr, nullptr, yh_ptr, yds_ptr,
                    D_ptr, (int) M, (int) N, (int) K, nbd1_f, glu_op, glu_limit);
            } else if (!exact_n8 && (M > 4096) && (M % 64 == 0)) {
                if (half * ar_peer = try_claim_ar(64)) {
                    fq4_smalln_pair_bt2_sm60<8, 8, 8, 2, false, true, false, false, true><<<(unsigned int) (M / 64), 256, 0, stream>>>(
                        W_ptr, W_do, nullptr, nullptr, yh_ptr, yds_ptr,
                        D_ptr, (int) M, (int) N, (int) K, nbd1_f, glu_op, glu_limit, ar_peer);
                } else {
                    fq4_smalln_pair_bt2_sm60<8, 8, 8, 2, false, true, false, false, false><<<(unsigned int) (M / 64), 256, 0, stream>>>(
                        W_ptr, W_do, nullptr, nullptr, yh_ptr, yds_ptr,
                        D_ptr, (int) M, (int) N, (int) K, nbd1_f, glu_op, glu_limit);
                }
            } else if (!exact_n8 && (M > 4096) && (M % 8 == 0)) {
                fq4_smalln_pair_bt2_sm60<8, 8, 8, 2, false, true, false, true><<<(unsigned int) ((M + 63) / 64), 256, 0, stream>>>(
                    W_ptr, W_do, nullptr, nullptr, yh_ptr, yds_ptr,
                    D_ptr, (int) M, (int) N, (int) K, nbd1_f, glu_op, glu_limit);
            } else if (exact_n8 && (M % 32 == 0)) {
                if (half * ar_peer = try_claim_ar(32)) {
                    fq4_smalln_pair_bt2_sm60<8, 8, 4, 2, false, false, false, false, true><<<(unsigned int) (M / 32), 256, 0, stream>>>(
                        W_ptr, W_do, nullptr, nullptr, yh_ptr, yds_ptr,
                        D_ptr, (int) M, (int) N, (int) K, nbd1_f, glu_op, glu_limit, ar_peer);
                } else {
                    fq4_smalln_pair_bt2_sm60<8, 8, 4, 2, false, false, false, false, false><<<(unsigned int) (M / 32), 256, 0, stream>>>(
                        W_ptr, W_do, nullptr, nullptr, yh_ptr, yds_ptr,
                        D_ptr, (int) M, (int) N, (int) K, nbd1_f, glu_op, glu_limit);
                }
            } else if (M % 32 == 0) {
                if (half * ar_peer = try_claim_ar(32)) {
                    fq4_smalln_pair_bt2_sm60<8, 8, 4, 2, false, true, false, false, true><<<(unsigned int) (M / 32), 256, 0, stream>>>(
                        W_ptr, W_do, nullptr, nullptr, yh_ptr, yds_ptr,
                        D_ptr, (int) M, (int) N, (int) K, nbd1_f, glu_op, glu_limit, ar_peer);
                } else {
                    fq4_smalln_pair_bt2_sm60<8, 8, 4, 2, false, true, false, false, false><<<(unsigned int) (M / 32), 256, 0, stream>>>(
                        W_ptr, W_do, nullptr, nullptr, yh_ptr, yds_ptr,
                        D_ptr, (int) M, (int) N, (int) K, nbd1_f, glu_op, glu_limit);
                }
            } else {
                fq4_smalln_pair_db_sm60<8, 8, 4, false, 2, true, true, false, false><<<(unsigned int) ((M + 31) / 32), 256, 0, stream>>>(
                    W_ptr, W_do, nullptr, nullptr, yh_ptr, yds_ptr,
                    D_ptr, (int) M, (int) N, (int) K, nbd1_f, glu_op, glu_limit);
            }
        }
        return true;
    }

    // Path 3: N in 9..128 planar -> Reg-Y warp-shfl + .H0_H0/.H1_H1 + Stream-K (+ y_pack_cache)
    if (N <= 128 && w_planar) {
        const int n_chunks = (int) (K >> 8);
        const bool use_sub = (N <= 64);
        const auto yp_fmt = use_sub
            ? ggml_backend_cuda_context::Y_PACK_FMT_FQ4_REGY_SUB
            : ggml_backend_cuda_context::Y_PACK_FMT_FQ4_REGY;
        const size_t yh_bytes = (size_t) N * K * sizeof(half);
        const size_t ys_bytes = (size_t) N * n_chunks * (use_sub ? sizeof(float2) : sizeof(float));
        ggml_cuda_pool_alloc<half>   yh_alloc(ctx.pool());
        ggml_cuda_pool_alloc<float>  yd_alloc(ctx.pool());
        ggml_cuda_pool_alloc<float2> yds_alloc(ctx.pool());
        const half   * yh_ptr  = nullptr;
        const float  * yd_ptr  = nullptr;
        const float2 * yds_ptr = nullptr;
        bool need_pack = true;
        {
            const void   * c_yh = nullptr;
            const float2 * c_ys = nullptr;
            if (ctx.y_pack_cache_find(src1->data, yp_fmt, K, N, N, src1->nb[1], 0, c_yh, c_ys)) {
                yh_ptr    = reinterpret_cast<const half *>(c_yh);
                yd_ptr    = use_sub ? nullptr : reinterpret_cast<const float *>(c_ys);
                yds_ptr   = use_sub ? c_ys : nullptr;
                need_pack = false;
            } else {
                int      slot = -1;
                void   * r_yh = nullptr;
                float2 * r_ys = nullptr;
                if (ctx.y_pack_cache_reserve(src1, src1->data, yp_fmt, K, N, N, src1->nb[1], 0, yh_bytes, ys_bytes, slot, r_yh, r_ys)) {
                    yh_ptr  = reinterpret_cast<const half *>(r_yh);
                    yd_ptr  = use_sub ? nullptr : reinterpret_cast<const float *>(r_ys);
                    yds_ptr = use_sub ? r_ys : nullptr;
                }
            }
        }
        if (need_pack) {
            half * p_yh = nullptr;
            if (yh_ptr != nullptr) {
                p_yh = const_cast<half *>(yh_ptr);
                if (use_sub) {
                    fq4_pack_y_regy_sub_sm60<<<(int) N * n_chunks, 32, 0, stream>>>(
                        X_ptr, p_yh, const_cast<float2 *>(yds_ptr), (int) N, (int) K, nb11_f);
                } else {
                    fq4_pack_y_regy_sm60<<<(int) N * n_chunks, 64, 0, stream>>>(
                        X_ptr, p_yh, const_cast<float *>(yd_ptr), (int) N, (int) K, nb11_f);
                }
            } else {
                yh_alloc.alloc((size_t) N * K);
                yh_ptr = yh_alloc.get();
                if (use_sub) {
                    yds_alloc.alloc((size_t) N * n_chunks);
                    yds_ptr = yds_alloc.get();
                    fq4_pack_y_regy_sub_sm60<<<(int) N * n_chunks, 32, 0, stream>>>(
                        X_ptr, yh_alloc.get(), yds_alloc.get(), (int) N, (int) K, nb11_f);
                } else {
                    yd_alloc.alloc((size_t) N * n_chunks);
                    yd_ptr = yd_alloc.get();
                    fq4_pack_y_regy_sm60<<<(int) N * n_chunks, 64, 0, stream>>>(
                        X_ptr, yh_alloc.get(), yd_alloc.get(), (int) N, (int) K, nb11_f);
                }
            }
        }

        if (!has_gate) {
            fq4_launch_regy_single(W_ptr, W_do, yh_ptr, yd_ptr, yds_ptr,
                D_ptr, (int) M, (int) N, (int) K, nbd1_f, stream);
        } else {
            ggml_cuda_pool_alloc<float> g_tmp(ctx.pool(), (size_t) N * M);
            ggml_cuda_pool_alloc<float> u_tmp(ctx.pool(), (size_t) N * M);
            fq4_launch_regy_single(G_ptr, G_do, yh_ptr, yd_ptr, yds_ptr,
                g_tmp.get(), (int) M, (int) N, (int) K, (int) M, stream);
            fq4_launch_regy_single(W_ptr, W_do, yh_ptr, yd_ptr, yds_ptr,
                u_tmp.get(), (int) M, (int) N, (int) K, (int) M, stream);
            fq4_emit_f32_glu(g_tmp.get(), u_tmp.get(), D_ptr, M, N, nbd1_f, glu_op, glu_limit, stream);
        }
        return true;
    }

    // Path 4: N > 128 planar -> Chunked FQ4->FP16 (513 GB/s) + cuBLAS HGEMM (ALGO2/3/5/6, 12..15.5 TF!)
    if (w_planar && ctx.cublas_handle() != nullptr && (K % 8 == 0)) {
        const int Mi = (int) M;
        const int Ni = (int) N;
        const int Ki = (int) K;
        const int N_chunk = 2048;
        const int nc_max  = std::min(Ni, N_chunk);
        const size_t bytes_per_m  = ((size_t) Ki + (size_t) (has_gate ? 2 : 1) * nc_max) * sizeof(half);
        const size_t chunk_budget = 160ULL * 1024 * 1024;
        const int max_m_raw = std::max<int>(128, (int) (chunk_budget / std::max<size_t>(1, bytes_per_m)));
        const int max_m     = std::max<int>(128, max_m_raw & ~127);
        const int n_mchunks = (Mi + max_m - 1) / max_m;
        const int M_chunk   = std::min(Mi, ((Mi + n_mchunks - 1) / n_mchunks + 127) & ~127);
        const int mc_max    = std::min(Mi, M_chunk);

        // Reuse ctx.fp4_x_f16_buf cache (safe 32 MiB cap for fq4; saves ~26 MiB x2 q/k/v casts).
        const size_t fq4_x_cache_max = 32ULL * 1024 * 1024;
        const size_t x_f16_bytes = (size_t) nc_max * Ki * sizeof(half);
        const bool can_cache_x = (Ni <= N_chunk) && (ctx.curr_stream_no == 0) &&
                                 (x_f16_bytes <= fq4_x_cache_max);
        bool x_cache_hit = false;
        half * x_f16_ptr = nullptr;
        ggml_cuda_pool_alloc<half> x_f16_pool(ctx.pool());
        if (can_cache_x) {
            if (ctx.fp4_x_f16_buf != nullptr &&
                ctx.fp4_x_f16_src_data == src1->data &&
                ctx.fp4_x_f16_nc == Ni && ctx.fp4_x_f16_k == Ki && ctx.fp4_x_f16_lds == nb11_f) {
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
                ctx.fp4_x_f16_nc         = Ni;
                ctx.fp4_x_f16_k          = Ki;
                ctx.fp4_x_f16_lds        = nb11_f;
            }
        } else {
            x_f16_pool.alloc((size_t) nc_max * Ki);
            x_f16_ptr = x_f16_pool.ptr;
        }

        ggml_cuda_pool_alloc<half> w_f16(ctx.pool(), (size_t) mc_max * Ki);
        ggml_cuda_pool_alloc<half> d_f16(ctx.pool(), (size_t) mc_max * nc_max);
        ggml_cuda_pool_alloc<half> g_f16(ctx.pool());
        if (has_gate) {
            g_f16.alloc((size_t) mc_max * nc_max);
        }

        const int64_t row_qs_stride = K >> 1;
        const int64_t row_do_stride = K >> 8;
        const half h_alpha = __float2half(1.0f);
        const half h_beta  = __float2half(0.0f);
        cublasHandle_t handle = ctx.cublas_handle();
        CUBLAS_CHECK(cublasSetStream(handle, stream));

        for (int n0 = 0; n0 < Ni; n0 += N_chunk) {
            const int nc = std::min(N_chunk, Ni - n0);
            if (!x_cache_hit) {
                const float * src_n = X_ptr + (int64_t) n0 * nb11_f;
                if ((Ki & 3) == 0 && (nb11_f & 3) == 0 && ((reinterpret_cast<uintptr_t>(src_n) & 15) == 0)) {
                    const int K4 = Ki >> 2;
                    dim3 grid_x((unsigned int) ((K4 + 255) / 256), (unsigned int) nc);
                    fq4_f32_to_f16_vec4_sm60<<<grid_x, 256, 0, stream>>>(
                        src_n, reinterpret_cast<uint2 *>(x_f16_ptr), K4, nb11_f);
                } else {
                    const int64_t total4 = (int64_t) nc * (Ki >> 2);
                    fq4_f32_to_f16_sm60<<<(unsigned int) ((total4 + 255) / 256), 256, 0, stream>>>(
                        src_n, x_f16_ptr, nc, Ki, nb11_f);
                }
            }
            for (int m0 = 0; m0 < Mi; m0 += M_chunk) {
                const int mc = std::min(M_chunk, Mi - m0);
                const int deq_thr = mc * (Ki >> 3);
                fq4_planar_to_fp16_u32_sm60<<<(unsigned int) ((deq_thr + 255) / 256), 256, 0, stream>>>(
                    W_ptr + (int64_t) m0 * row_qs_stride,
                    W_do  + (int64_t) m0 * row_do_stride,
                    reinterpret_cast<uint4 *>(w_f16.ptr), mc, Ki);
                fq4_cublas_hgemm(handle, mc, nc, Ki, &h_alpha, w_f16.ptr, x_f16_ptr, &h_beta, d_f16.ptr);

                float * dst_ptr = D_ptr + (int64_t) n0 * nbd1_f + m0;
                if (has_gate) {
                    fq4_planar_to_fp16_u32_sm60<<<(unsigned int) ((deq_thr + 255) / 256), 256, 0, stream>>>(
                        G_ptr + (int64_t) m0 * row_qs_stride,
                        G_do  + (int64_t) m0 * row_do_stride,
                        reinterpret_cast<uint4 *>(w_f16.ptr), mc, Ki);
                    fq4_cublas_hgemm(handle, mc, nc, Ki, &h_alpha, w_f16.ptr, x_f16_ptr, &h_beta, g_f16.ptr);
                    ggml_cuda_nv130_f16_glu_to_f32(d_f16.ptr, g_f16.ptr, dst_ptr, mc, nc, nbd1_f, glu_op, glu_limit, stream);
                } else {
                    const bool vec4_out = ((mc & 3) == 0) && ((nbd1_f & 3) == 0) &&
                                          ((reinterpret_cast<uintptr_t>(dst_ptr) & 15) == 0);
                    if (vec4_out) {
                        dim3 grid_o((unsigned int) (((mc >> 2) + 255) / 256), (unsigned int) nc);
                        fq4_f16_to_f32_vec4_sm60<<<grid_o, 256, 0, stream>>>(d_f16.ptr, dst_ptr, mc, nbd1_f);
                    } else {
                        const int total_out = mc * nc;
                        fq4_f16_to_f32_sm60<<<(unsigned int) ((total_out + 255) / 256), 256, 0, stream>>>(
                            d_f16.ptr, dst_ptr, mc, nc, nbd1_f);
                    }
                }
            }
        }
        CUDA_CHECK(cudaGetLastError());
        return true;
    }

    // Path 5: Non-planar AoS fallback -> cached Y_f16 + AoS HFMA2 kernels
    const bool can_cache_x = (src1->nb[1] == (size_t) K * sizeof(float));
    half * Y_f16 = nullptr;
    ggml_cuda_pool_alloc<half> y_tmp(ctx.pool());
    if (can_cache_x) {
        const size_t y_bytes = (size_t) N * K * sizeof(half);
        if (ctx.fp4_x_f16_buf != nullptr &&
            ctx.fp4_x_f16_src_data == src1->data &&
            ctx.fp4_x_f16_nc == (int) N &&
            ctx.fp4_x_f16_k == (int) K &&
            ctx.fp4_x_f16_lds == (int) K) {
            Y_f16 = ctx.fp4_x_f16_buf;
        } else {
            if (y_bytes > ctx.fp4_x_f16_cap_bytes) {
                if (ctx.fp4_x_f16_buf != nullptr) {
                    CUDA_CHECK(cudaFree(ctx.fp4_x_f16_buf));
                    ctx.fp4_x_f16_buf = nullptr;
                    ctx.fp4_x_f16_cap_bytes = 0;
                }
                CUDA_CHECK(cudaMalloc(&ctx.fp4_x_f16_buf, y_bytes));
                ctx.fp4_x_f16_cap_bytes = y_bytes;
            }
            Y_f16 = ctx.fp4_x_f16_buf;
            const int64_t total4 = N * (K >> 2);
            fq4_f32_to_f16_sm60<<<(unsigned int) ((total4 + 255) / 256), 256, 0, stream>>>(
                X_ptr, Y_f16, (int) N, (int) K, nb11_f);
            ctx.fp4_x_f16_src_data   = src1->data;
            ctx.fp4_x_f16_src_nbytes = ggml_nbytes(src1);
            ctx.fp4_x_f16_nc         = (int) N;
            ctx.fp4_x_f16_k          = (int) K;
            ctx.fp4_x_f16_lds        = (int) K;
        }
    } else {
        y_tmp.alloc((size_t) N * K);
        Y_f16 = y_tmp.get();
        const int64_t total4 = N * (K >> 2);
        fq4_f32_to_f16_sm60<<<(unsigned int) ((total4 + 255) / 256), 256, 0, stream>>>(
            X_ptr, Y_f16, (int) N, (int) K, nb11_f);
    }

    if (!has_gate) {
        fq4_launch_aos_single(W_ptr, Y_f16, D_ptr, (int) M, (int) N, (int) K, nb01_bytes, nbd1_f, stream);
    } else {
        ggml_cuda_pool_alloc<float> g_tmp(ctx.pool(), (size_t) N * M);
        ggml_cuda_pool_alloc<float> u_tmp(ctx.pool(), (size_t) N * M);
        fq4_launch_aos_single(G_ptr, Y_f16, g_tmp.get(), (int) M, (int) N, (int) K, nb01_bytes, (int) M, stream);
        fq4_launch_aos_single(W_ptr, Y_f16, u_tmp.get(), (int) M, (int) N, (int) K, nb01_bytes, (int) M, stream);
        fq4_emit_f32_glu(g_tmp.get(), u_tmp.get(), D_ptr, M, N, nbd1_f, glu_op, glu_limit, stream);
    }
    return true;
}

bool ggml_cuda_mul_mat_fq4_multi(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * n0,
        ggml_tensor * n1,
        ggml_tensor * n2,
        ggml_tensor * n3) {
    if (!nv_opt_fq4()) return false;
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!nv_is_130(cc)) return false;

    ggml_tensor * nodes[4] = { n0, n1, n2, n3 };
    int n_mats = 0;
    for (int k = 0; k < 4 && nodes[k] != nullptr; ++k) n_mats++;
    if (n_mats < 2) return false;

    const ggml_tensor * src1 = n0->src[1];
    if (src1->type != GGML_TYPE_F32 || src1->ne[1] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) return false;
    if (!ggml_is_contiguous(src1)) return false;
    const int64_t K = src1->ne[0];
    if (K <= 0 || (K % QK_FQ4_256) != 0) return false;

    fq4_multi_desc desc{};
    desc.n_mats = n_mats;
    int total_m = 0;
    cudaStream_t stream = ctx.stream();

    for (int k = 0; k < n_mats; ++k) {
        ggml_tensor * dst = nodes[k];
        if (dst->src[1] != src1 || dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst)) return false;
        if (ctx.ar_push.node == dst) return false;
        const ggml_tensor * src0 = dst->src[0];
        if (src0->type != GGML_TYPE_FQ4_256 || !ggml_is_contiguous(src0)) return false;
        if (src0->ne[0] != K || src0->ne[2] != 1 || src0->ne[3] != 1) return false;
        const int64_t M = src0->ne[1];
        if (M <= 0 || (M % 8) != 0) return false;
        if (dst->ne[0] != M || dst->ne[1] != 1 || dst->ne[2] != 1 || dst->ne[3] != 1) return false;
        bool w_planar = false;
        const uint8_t * W_qs = static_cast<const uint8_t *>(ggml_cuda_get_padded_weight(src0, stream, &w_planar));
        if (!w_planar) return false;
        const int64_t total_blocks = M * (K / QK_FQ4_256);
        const half2 * W_do = reinterpret_cast<const half2 *>(W_qs + (size_t) total_blocks * 128);
        desc.W_qs[k]    = W_qs;
        desc.W_do[k]    = W_do;
        desc.D[k]       = reinterpret_cast<float *>(dst->data);
        total_m        += (int) M;
        desc.row_end[k] = total_m;
    }

    const int n_blk = (int) (K / QK_FQ4_256);
    const size_t yh_bytes  = (size_t) n_blk * 32 * sizeof(uint4);
    const size_t yds_bytes = (size_t) n_blk * sizeof(float2);
    ggml_cuda_pool_alloc<uint4>  yh_alloc(ctx.pool());
    ggml_cuda_pool_alloc<float2> yds_alloc(ctx.pool());
    const uint4  * yh_ptr  = nullptr;
    const float2 * yds_ptr = nullptr;
    bool need_pack = true;
    {
        const void   * c_yh  = nullptr;
        const float2 * c_yds = nullptr;
        if (ctx.y_pack_cache_find(src1->data, ggml_backend_cuda_context::Y_PACK_FMT_FQ4_EO,
                K, 1, 1, src1->nb[1], 0, c_yh, c_yds)) {
            yh_ptr    = reinterpret_cast<const uint4 *>(c_yh);
            yds_ptr   = c_yds;
            need_pack = false;
        } else {
            int      slot  = -1;
            void   * r_yh  = nullptr;
            float2 * r_yds = nullptr;
            if (ctx.y_pack_cache_reserve(src1, src1->data, ggml_backend_cuda_context::Y_PACK_FMT_FQ4_EO,
                    K, 1, 1, src1->nb[1], 0, yh_bytes, yds_bytes, slot, r_yh, r_yds)) {
                yh_ptr  = reinterpret_cast<const uint4 *>(r_yh);
                yds_ptr = r_yds;
            }
        }
    }
    if (need_pack) {
        uint4  * p_yh  = nullptr;
        float2 * p_yds = nullptr;
        if (yh_ptr != nullptr) {
            p_yh  = const_cast<uint4 *>(yh_ptr);
            p_yds = const_cast<float2 *>(yds_ptr);
        } else {
            yh_alloc.alloc((size_t) n_blk * 32);
            yds_alloc.alloc((size_t) n_blk);
            p_yh    = yh_alloc.get();
            p_yds   = yds_alloc.get();
            yh_ptr  = p_yh;
            yds_ptr = p_yds;
        }
        const int nb11_f = (int) (src1->nb[1] / sizeof(float));
        const int pack_thr = n_blk * 32;
        fq4_pack_y_eo_sm60<<<(pack_thr + 127) / 128, 128, 0, stream>>>(
            reinterpret_cast<const float *>(src1->data), p_yh, p_yds, 1, (int) K, nb11_f);
    }

    fq4_gemv_n1_multi_mwpr_sm60<4, 8><<<total_m / 8, 128, 0, stream>>>(desc, yh_ptr, yds_ptr, (int) K);
    return true;
}

#else

bool ggml_cuda_mul_mat_fq4(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst,
        const ggml_tensor * gate,
        ggml_glu_op glu_op,
        float glu_limit) {
    GGML_UNUSED_VARS(ctx, src0, src1, dst, gate, glu_op, glu_limit);
    return false;
}

bool ggml_cuda_mul_mat_fq4_multi(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * n0,
        ggml_tensor * n1,
        ggml_tensor * n2,
        ggml_tensor * n3) {
    GGML_UNUSED_VARS(ctx, n0, n1, n2, n3);
    return false;
}

#endif
