// MIT
// Copyright (c) 2026 ElohimElElyon
//
// FP8 (E4M3FN / UE4M3) emulation & dual-FP16 (HFMA2) primitives for GPUs
// without native FP8 hardware (NV130 sm_60, NV134 sm_61 F32 paths, NV168 sm_75).
//
//   no_fp8_e4m3x2_to_half2_raw              : E4M3x2 -> half2 * 2^-8 (NaN-safe, branchless)
//   no_fp8_e4m3x4_to_half2x2_raw            : E4M3x4 -> 2x half2 * 2^-8 (NaN-safe, branchless)
//   no_fp8_e4m3x4_to_half2x2_raw_finite     : E4M3x4 -> 2x half2 * 2^-8 (finite inputs)
//   no_fp8_e4m3x4_to_half2x2_eo_raw         : zero-PRMT even/odd unpack -> 2x half2 * 2^-8 (NaN-safe)
//   no_fp8_e4m3x4_to_half2x2_eo_raw_finite  : zero-PRMT even/odd unpack -> 2x half2 * 2^-8 (finite)
//   no_fp8_e4m3x2_to_half2                  : exact E4M3x2 -> half2 (scaled by 256.0, NV134-safe)
//   no_fp8_e4m3x4_to_half2x2                : exact E4M3x4 -> 2x half2 (scaled by 256.0, NV134-safe)
//   no_fp8_e4m3_to_float                    : exact E4M3 -> float (no PRMT, NV134-safe)
//   no_fp8_e4m3x2_to_float2                 : exact E4M3x2 -> float2 (HMUL2 on sm_60/75, F32 on sm_61)
//   no_fp8_reduce_h2_raw                    : horizontal half2 -> float * 256.0 reduction
//   no_fp8_split_scale                      : branchless split (w_scale * 256.0f) -> 2^k half2 + float
//   no_fp8_ue4m3_to_float                   : NVFP4 unsigned E4M3 scale * 0.5 -> float
//   no_fp8_fp32_to_e4m3                     : branchless saturating RNE FP32 -> E4M3FN (zero FP64)
//   no_fp8_float2_to_e4m3x2                 : packed 2-lane FP32 -> E4M3FN

#pragma once

#include <cuda_fp16.h>
#include <stdint.h>

namespace no_fp8_detail {

__device__ __forceinline__ half2 e4m3_perm_to_half2_raw_finite(uint32_t p) {
    const uint32_t r = (p & 0x80008000u) | ((p >> 1) & 0x3F803F80u);
    return *reinterpret_cast<const half2 *>(&r);
}

// NaN-safe via bit-14 carry: m == 0x3F80 (E4M3 0x7F/0xFF) -> (m + 0x0080) sets bit 14 (0x4000),
// turning exponent 0x3F80 | 0x4000 = 0x7F80 (FP16 NaN). Zero carry between lanes.
__device__ __forceinline__ half2 e4m3_perm_to_half2_raw(uint32_t p) {
    const uint32_t m = (p >> 1) & 0x3F803F80u;
    const uint32_t nan_bit = (m + 0x00800080u) & 0x40004000u;
    const uint32_t r = (p & 0x80008000u) | m | nan_bit;
    return *reinterpret_cast<const half2 *>(&r);
}

__device__ __forceinline__ half2 scale256_h2() {
    constexpr uint32_t kScale256 = 0x5C005C00u; // half2(256.0, 256.0)
    return *reinterpret_cast<const half2 *>(&kScale256);
}

} // namespace no_fp8_detail

// ----------------------------------------------------------------------------
// FP8 E4M3FN (1-4-3, bias 7) -> half2 / float2
// ----------------------------------------------------------------------------

__device__ __forceinline__ half2 no_fp8_e4m3x2_to_half2_raw(uint32_t u16) {
    return no_fp8_detail::e4m3_perm_to_half2_raw(__byte_perm(u16, 0u, 0x1404u));
}

__device__ __forceinline__ void no_fp8_e4m3x4_to_half2x2_raw(uint32_t u32, half2 & lo, half2 & hi) {
    lo = no_fp8_detail::e4m3_perm_to_half2_raw(__byte_perm(u32, 0u, 0x1404u));
    hi = no_fp8_detail::e4m3_perm_to_half2_raw(__byte_perm(u32, 0u, 0x3424u));
}

__device__ __forceinline__ void no_fp8_e4m3x4_to_half2x2_raw_finite(uint32_t u32, half2 & lo, half2 & hi) {
    lo = no_fp8_detail::e4m3_perm_to_half2_raw_finite(__byte_perm(u32, 0u, 0x1404u));
    hi = no_fp8_detail::e4m3_perm_to_half2_raw_finite(__byte_perm(u32, 0u, 0x3424u));
}

// Zero-PRMT even/odd lane unpack for E4M3FNx4 -> two half2 * 2^-8:
//   u32  = [b3 : b2 : b1 : b0]
//   even = half2(b0, b2) * 2^-8
//   odd  = half2(b1, b3) * 2^-8
// Pure integer shift/mask (0 PRMT, 0 FP16 ops) for dual-issue overlap with HFMA2.
__device__ __forceinline__ void no_fp8_e4m3x4_to_half2x2_eo_raw_finite(uint32_t u32, half2 & even, half2 & odd) {
    const uint32_t ue = u32 << 8;
    const uint32_t re = (ue  & 0x80008000u) | ((ue  >> 1) & 0x3F803F80u);
    const uint32_t ro = (u32 & 0x80008000u) | ((u32 >> 1) & 0x3F803F80u);
    even = *reinterpret_cast<const half2 *>(&re);
    odd  = *reinterpret_cast<const half2 *>(&ro);
}

__device__ __forceinline__ void no_fp8_e4m3x4_to_half2x2_eo_raw(uint32_t u32, half2 & even, half2 & odd) {
    const uint32_t ue = u32 << 8;
    const uint32_t me = (ue  >> 1) & 0x3F803F80u;
    const uint32_t mo = (u32 >> 1) & 0x3F803F80u;
    const uint32_t re = (ue  & 0x80008000u) | me | ((me + 0x00800080u) & 0x40004000u);
    const uint32_t ro = (u32 & 0x80008000u) | mo | ((mo + 0x00800080u) & 0x40004000u);
    even = *reinterpret_cast<const half2 *>(&re);
    odd  = *reinterpret_cast<const half2 *>(&ro);
}

__device__ __forceinline__ half2 no_fp8_e4m3x2_to_half2(uint32_t u16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 610
    const float2 f = __half22float2(no_fp8_e4m3x2_to_half2_raw(u16));
    return __float22half2_rn(make_float2(f.x * 256.0f, f.y * 256.0f));
#else
    return __hmul2(no_fp8_e4m3x2_to_half2_raw(u16), no_fp8_detail::scale256_h2());
#endif
}

__device__ __forceinline__ void no_fp8_e4m3x4_to_half2x2(uint32_t u32, half2 & lo, half2 & hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 610
    lo = no_fp8_e4m3x2_to_half2(u32 & 0xFFFFu);
    hi = no_fp8_e4m3x2_to_half2(u32 >> 16);
#else
    no_fp8_e4m3x4_to_half2x2_raw(u32, lo, hi);
    const half2 s = no_fp8_detail::scale256_h2();
    lo = __hmul2(lo, s);
    hi = __hmul2(hi, s);
#endif
}

// Scalar E4M3 -> float (no PRMT; F32 FMUL safe on sm_61).
__device__ __forceinline__ float no_fp8_e4m3_to_float(uint8_t x) {
    const uint32_t u = static_cast<uint32_t>(x);
    const uint32_t m = (u & 0x7Fu) << 7;
    const uint32_t nan_bit = (m + 0x0080u) & 0x4000u;
    const uint16_t h_bits = static_cast<uint16_t>(((u & 0x80u) << 8) | m | nan_bit);
    return __half2float(*reinterpret_cast<const half *>(&h_bits)) * 256.0f;
}

// On sm_60/sm_75, scale in FP16 before F2F (1 HMUL2 replaces 2 FMUL). On sm_61, use F32 FMUL.
__device__ __forceinline__ float2 no_fp8_e4m3x2_to_float2(uint32_t u16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 610
    const float2 f = __half22float2(no_fp8_e4m3x2_to_half2_raw(u16));
    return make_float2(f.x * 256.0f, f.y * 256.0f);
#else
    return __half22float2(no_fp8_e4m3x2_to_half2(u16));
#endif
}

__device__ __forceinline__ float no_fp8_reduce_h2_raw(half2 acc_h2) {
    return (__low2float(acc_h2) + __high2float(acc_h2)) * 256.0f;
}

// Branchless, zero-FMUL split of (w_scale * 256.0f) into exact 2^k half2 + residual float.
__device__ __forceinline__ void no_fp8_split_scale(float w_scale, half2 & s_in_h2, float & s_out_f32) {
    const float sf = w_scale * 256.0f;
    const uint32_t u = __float_as_uint(sf);
    const uint32_t au = u & 0x7FFFFFFFu;
    const bool special = (au < 0x00800000u) || (au >= 0x7F800000u);
    int k = static_cast<int>(au >> 23) - 127;
    k = k < -4 ? -4 : (k > 13 ? 13 : k);
    const uint32_t h_bits = static_cast<uint32_t>(k + 15) << 10;
    const uint32_t h2_bits = special ? 0x3C003C00u : (h_bits | (h_bits << 16));
    s_in_h2 = *reinterpret_cast<const half2 *>(&h2_bits);
    const uint32_t out_u = special ? u : (u - (static_cast<uint32_t>(k) << 23));
    s_out_f32 = __uint_as_float(out_u);
}

// ----------------------------------------------------------------------------
// UE4M3 (NVFP4 unsigned scale: raw * 0.5f for 2x E2M1 table, 0x7F/0xFF -> 0.0f)
// ----------------------------------------------------------------------------

__device__ __forceinline__ float no_fp8_ue4m3_to_float(uint8_t x) {
    const uint32_t a = (x == 0x7Fu || x == 0xFFu) ? 0u : static_cast<uint32_t>(x & 0x7Fu);
    const uint16_t h_bits = static_cast<uint16_t>(a << 7);
    return __half2float(*reinterpret_cast<const half *>(&h_bits)) * 128.0f;
}

// ----------------------------------------------------------------------------
// Branchless Saturating RNE Encode: FP32 -> FP8 E4M3FN (zero FP64)
// ----------------------------------------------------------------------------

__device__ __forceinline__ uint8_t no_fp8_fp32_to_e4m3(float x) {
    const uint32_t u    = __float_as_uint(x);
    const uint32_t sign = (u >> 24) & 0x80u;
    const uint32_t au   = u & 0x7FFFFFFFu;
    const uint32_t norm = (au - 0x3BF80001u + ((au >> 20) & 1u)) >> 20;
    // 24576.0f = 1.5 * 2^14 aligns subnormal step 2^-9 into mantissa LSBs with RNE.
    const uint32_t sub  = __float_as_uint(__fadd_rn(__uint_as_float(au), 24576.0f)) & 0xFFu;
    uint32_t res = (au >= 0x3C800000u) ? norm : sub;
    res = (au >= 0x43D80000u) ? 0x7Eu : res;
    return static_cast<uint8_t>((au > 0x7F800000u) ? 0x7Fu : (sign | res));
}

__device__ __forceinline__ uint16_t no_fp8_float2_to_e4m3x2(float2 v) {
    const uint16_t lo = static_cast<uint16_t>(no_fp8_fp32_to_e4m3(v.x));
    const uint16_t hi = static_cast<uint16_t>(no_fp8_fp32_to_e4m3(v.y));
    return static_cast<uint16_t>(lo | (hi << 8));
}
