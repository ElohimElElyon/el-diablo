// MIT
// Copyright (c) 2026 ElohimElElyon
//
// FP4 (E2M1) emulation & dual-FP16 (HFMA2) primitives for GPUs without
// native FP4 hardware (NV130 sm_60, NV168 sm_75).
//
//   no_fp4_e2m1x8_to_half2x4_eo_raw : zero-PRMT even/odd unpack -> 4x half2 * 2^-14
//   no_fp4_e2m1x8_to_half2x4_raw    : in-order unpack -> 4x half2 * 2^-14
//   no_fp4_e2m1x8_to_half2x4        : exact in-order 4x half2
//   no_fp4_ue4m3_to_float           : NVFP4 unsigned E4M3 scale -> float
//   no_fp4_e8m0_to_float            : MXFP4 E8M0 scale -> float

#pragma once

#include <cuda_fp16.h>
#include <stdint.h>

namespace no_fp4_detail {

__device__ __forceinline__ half2 scale16384_h2() {
    constexpr uint32_t kScale16384 = 0x74007400u; // half2(16384.0, 16384.0) = 2^14
    return *reinterpret_cast<const half2 *>(&kScale16384);
}

} // namespace no_fp4_detail

// ----------------------------------------------------------------------------
// FP4 E2M1 (1-2-1, bias 1) -> half2 * 2^-14 (100% bit-exact, zero LUT, zero branches)
//
// E2M1 nibble [s:e1:e0:m0] placed at FP16 [bit15 : bits11..9] produces:
//   - e=0, m=0 -> +-0.0
//   - e=0, m=1 -> +-0.5 * 2^-14 (FP16 subnormal, full speed on sm_60/sm_75 HFMA2)
//   - e>0      -> +-(1 + m/2) * 2^(e-1) * 2^-14
// Zero NaN/Inf, zero branches.
// ----------------------------------------------------------------------------

// Zero-PRMT even/odd lane unpack for E2M1x8 (u32 = [b3:b2:b1:b0], each byte = [hi:lo]):
//   lo_e = half2(b0_lo, b2_lo) * 2^-14
//   hi_e = half2(b0_hi, b2_hi) * 2^-14
//   lo_o = half2(b1_lo, b3_lo) * 2^-14
//   hi_o = half2(b1_hi, b3_hi) * 2^-14
__device__ __forceinline__ void no_fp4_e2m1x8_to_half2x4_eo_raw(
        uint32_t u, half2 & lo_e, half2 & lo_o, half2 & hi_e, half2 & hi_o) {
    constexpr uint32_t M_SIGN = 0x80008000u;
    constexpr uint32_t M_MAG  = 0x0E000E00u;
    const uint32_t r_le = ((u << 12) & M_SIGN) | ((u << 9) & M_MAG);
    const uint32_t r_he = ((u <<  8) & M_SIGN) | ((u << 5) & M_MAG);
    const uint32_t r_lo = ((u <<  4) & M_SIGN) | ((u << 1) & M_MAG);
    const uint32_t r_ho = ( u        & M_SIGN) | ((u >> 3) & M_MAG);
    lo_e = *reinterpret_cast<const half2 *>(&r_le);
    hi_e = *reinterpret_cast<const half2 *>(&r_he);
    lo_o = *reinterpret_cast<const half2 *>(&r_lo);
    hi_o = *reinterpret_cast<const half2 *>(&r_ho);
}

// In-order unpack for E2M1x8 -> lo01 = (b0_lo, b1_lo), lo23 = (b2_lo, b3_lo),
//                              hi01 = (b0_hi, b1_hi), hi23 = (b2_hi, b3_hi), all * 2^-14.
__device__ __forceinline__ void no_fp4_e2m1x8_to_half2x4_raw(
        uint32_t u, half2 & lo01, half2 & lo23, half2 & hi01, half2 & hi23) {
    constexpr uint32_t M_SIGN = 0x80008000u;
    constexpr uint32_t M_MAG  = 0x0E000E00u;
    const uint32_t p01 = __byte_perm(u, 0u, 0x4140u); // [0, b1, 0, b0]
    const uint32_t p23 = __byte_perm(u, 0u, 0x4342u); // [0, b3, 0, b2]
    const uint32_t r_l01 = ((p01 << 12) & M_SIGN) | ((p01 << 9) & M_MAG);
    const uint32_t r_h01 = ((p01 <<  8) & M_SIGN) | ((p01 << 5) & M_MAG);
    const uint32_t r_l23 = ((p23 << 12) & M_SIGN) | ((p23 << 9) & M_MAG);
    const uint32_t r_h23 = ((p23 <<  8) & M_SIGN) | ((p23 << 5) & M_MAG);
    lo01 = *reinterpret_cast<const half2 *>(&r_l01);
    hi01 = *reinterpret_cast<const half2 *>(&r_h01);
    lo23 = *reinterpret_cast<const half2 *>(&r_l23);
    hi23 = *reinterpret_cast<const half2 *>(&r_h23);
}

__device__ __forceinline__ void no_fp4_e2m1x8_to_half2x4(
        uint32_t u, half2 & lo01, half2 & lo23, half2 & hi01, half2 & hi23) {
    no_fp4_e2m1x8_to_half2x4_raw(u, lo01, lo23, hi01, hi23);
    const half2 s = no_fp4_detail::scale16384_h2();
    lo01 = __hmul2(lo01, s);
    lo23 = __hmul2(lo23, s);
    hi01 = __hmul2(hi01, s);
    hi23 = __hmul2(hi23, s);
}

// ----------------------------------------------------------------------------
// Block Scales for true E2M1:
//   NVFP4 UE4M3: 0x7F/0xFF -> 0.0f, else unsigned E4M3 (bias 7, subnormals exact)
//   MXFP4 E8M0 : e == 0 -> 2^-127, else 2^(e - 127)
// ----------------------------------------------------------------------------

__device__ __forceinline__ float no_fp4_ue4m3_to_float(uint8_t x) {
    const uint32_t a = (x == 0x7Fu || x == 0xFFu) ? 0u : static_cast<uint32_t>(x & 0x7Fu);
    const uint16_t h_bits = static_cast<uint16_t>(a << 7);
    return __half2float(*reinterpret_cast<const half *>(&h_bits)) * 256.0f;
}

__device__ __forceinline__ float no_fp4_e8m0_to_float(uint8_t e) {
    const uint32_t bits = (e == 0u) ? 0x00400000u : (static_cast<uint32_t>(e) << 23);
    return __uint_as_float(bits);
}
