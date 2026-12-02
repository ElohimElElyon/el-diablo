// MIT
// Copyright (c) 2026 ElohimElElyon
//
// FP8 (E4M3FN / UE4M3) emulation & dual-FP16 (HFMA2) primitives for GPUs
// without native FP8 hardware (NV130 sm_60, NV134 sm_61 F32 paths, NV168 sm_75).
//
//   no_fp8_e4m3x2_to_half2_raw              : E4M3x2 -> half2 * 2^-8 (NaN-safe, branchless)
//   no_fp8_e4m3x4_to_half2x2_raw            : E4M3x4 -> 2x half2 * 2^-8 (NaN-safe, branchless)
//   no_fp8_e4m3x4_to_half2x2_raw_finite     : E4M3x4 -> 2x half2 * 2^-8 (finite inputs)
//   no_fp8_e4m3x4_to_half2x2_eo_raw_finite  : zero-PRMT even/odd unpack -> 2x half2 * 2^-8
//   no_fp8_e4m3x2_to_half2                  : exact E4M3x2 -> half2 (scaled by 256.0)
//   no_fp8_e4m3x4_to_half2x2                : exact E4M3x4 -> 2x half2 (scaled by 256.0)
//   no_fp8_e4m3_to_float                    : exact E4M3 -> float (F32 FMUL, NV134-safe)
//   no_fp8_e4m3x2_to_float2                 : exact E4M3x2 -> float2 (F32 FMUL, NV134-safe)
//   no_fp8_reduce_h2_raw                    : horizontal half2 -> float * 256.0 reduction
//   no_fp8_split_scale                      : split (w_scale * 256.0f) into exact 2^k half2 + float
//   no_fp8_ue4m3_to_float                   : NVFP4 unsigned E4M3 scale * 0.5 -> float
//   no_fp8_fp32_to_e4m3                     : saturating RNE FP32 -> E4M3FN (zero FP64)
//   no_fp8_float2_to_e4m3x2                 : packed 2-lane FP32 -> E4M3FN

#pragma once

#include <cuda_fp16.h>
#include <stdint.h>

namespace no_fp8_detail {

__device__ __forceinline__ half2 e4m3_perm_to_half2_raw_finite(uint32_t p) {
    const uint32_t r = (p & 0x80008000u) | ((p >> 1) & 0x3F803F80u);
    return *reinterpret_cast<const half2 *>(&r);
}

__device__ __forceinline__ half2 e4m3_perm_to_half2_raw(uint32_t p) {
    const uint32_t nan_carry = ((p & 0x7F007F00u) + 0x01000100u) & 0x80008000u;
    const uint32_t r = (p & 0x80008000u) | ((p >> 1) & 0x3F803F80u) | (nan_carry >> 1);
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

// Zero-PRMT even/odd lane unpack for finite E4M3FNx4 -> two half2 * 2^-8:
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

__device__ __forceinline__ half2 no_fp8_e4m3x2_to_half2(uint32_t u16) {
    return __hmul2(no_fp8_e4m3x2_to_half2_raw(u16), no_fp8_detail::scale256_h2());
}

__device__ __forceinline__ void no_fp8_e4m3x4_to_half2x2(uint32_t u32, half2 & lo, half2 & hi) {
    no_fp8_e4m3x4_to_half2x2_raw(u32, lo, hi);
    const half2 s = no_fp8_detail::scale256_h2();
    lo = __hmul2(lo, s);
    hi = __hmul2(hi, s);
}

// Scale in F32 (avoid HMUL2) so NV134 (sm_61, 1:64 FP16) runs at full F32 speed.
__device__ __forceinline__ float no_fp8_e4m3_to_float(uint8_t x) {
    return __low2float(no_fp8_e4m3x2_to_half2_raw(static_cast<uint32_t>(x))) * 256.0f;
}

__device__ __forceinline__ float2 no_fp8_e4m3x2_to_float2(uint32_t u16) {
    const float2 f = __half22float2(no_fp8_e4m3x2_to_half2_raw(u16));
    return make_float2(f.x * 256.0f, f.y * 256.0f);
}

__device__ __forceinline__ float no_fp8_reduce_h2_raw(half2 acc_h2) {
    return (__low2float(acc_h2) + __high2float(acc_h2)) * 256.0f;
}

__device__ __forceinline__ void no_fp8_split_scale(float w_scale, half2 & s_in_h2, float & s_out_f32) {
    const float sf = w_scale * 256.0f;
    const uint32_t u = __float_as_uint(sf);
    const uint32_t au = u & 0x7FFFFFFFu;
    if (au == 0u || au >= 0x7F800000u) {
        constexpr uint32_t kOneH2 = 0x3C003C00u; // half2(1.0, 1.0)
        s_in_h2 = *reinterpret_cast<const half2 *>(&kOneH2);
        s_out_f32 = sf;
        return;
    }
    int k = static_cast<int>(au >> 23) - 127;
    if (k < -4)  k = -4;
    if (k >  13) k =  13;
    const uint32_t h_bits = static_cast<uint32_t>(k + 15) << 10;
    const uint32_t h2_bits = h_bits | (h_bits << 16);
    s_in_h2 = *reinterpret_cast<const half2 *>(&h2_bits);
    const float inv_pow2 = __uint_as_float(static_cast<uint32_t>(127 - k) << 23);
    s_out_f32 = sf * inv_pow2;
}

// ----------------------------------------------------------------------------
// UE4M3 (NVFP4 unsigned scale: raw * 0.5f, 0x7F/0xFF -> 0.0f)
// ----------------------------------------------------------------------------

__device__ __forceinline__ float no_fp8_ue4m3_to_float(uint8_t x) {
    const uint32_t a = (x == 0x7Fu || x == 0xFFu) ? 0u : static_cast<uint32_t>(x & 0x7Fu);
    const uint16_t h_bits = static_cast<uint16_t>(a << 7);
    return __half2float(*reinterpret_cast<const half *>(&h_bits)) * 128.0f;
}

// ----------------------------------------------------------------------------
// Saturating RNE Encode: FP32 -> FP8 E4M3FN (zero FP64)
// ----------------------------------------------------------------------------

__device__ __forceinline__ uint8_t no_fp8_fp32_to_e4m3(float x) {
    const uint32_t u = __float_as_uint(x);
    const uint32_t sign = (u >> 24) & 0x80u;
    const uint32_t au = u & 0x7FFFFFFFu;
    if (au > 0x7F800000u) {
        return 0x7Fu;
    }
    if (au >= 0x43D80000u) {
        return static_cast<uint8_t>(sign | 0x7Eu);
    }
    if (au >= 0x3C800000u) {
        const uint32_t norm = (au - 0x3BF80001u + ((au >> 20) & 1u)) >> 20;
        return static_cast<uint8_t>(sign | norm);
    }
    const uint32_t sub = __float_as_uint(fmaf(__uint_as_float(au), 512.0f, 12582912.0f)) & 0xFFu;
    return static_cast<uint8_t>(sign | sub);
}

__device__ __forceinline__ uint16_t no_fp8_float2_to_e4m3x2(float2 v) {
    const uint16_t lo = static_cast<uint16_t>(no_fp8_fp32_to_e4m3(v.x));
    const uint16_t hi = static_cast<uint16_t>(no_fp8_fp32_to_e4m3(v.y));
    return static_cast<uint16_t>(lo | (hi << 8));
}
