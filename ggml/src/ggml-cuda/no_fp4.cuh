// MIT
// Copyright (c) 2026 ElohimElElyon
//
// FP4 (E2M1) emulation, dual-FP16 (HFMA2) and dp4a primitives for GPUs without
// native FP4 hardware (NV130 sm_60, NV134 sm_61, NV168 sm_75).
//
//   no_fp4_e2m1x8_to_half2x4_eo_raw    : 13-ALU zero-PRMT even/odd unpack -> 4x half2 * 2^-14
//   no_fp4_e2m1x8_to_half2x4_raw       : 11-ALU in-order unpack -> 4x half2 * 2^-14
//   no_fp4_e2m1x8_to_half2x4           : exact in-order 4x half2 (NV134-safe)
//   no_fp4_e2m1x4_to_s8x4_x2           : 6-ALU PRMT-LUT -> 4x int8 (2 * E2M1, zero FP16 ops)
//   no_fp4_dp4a_e2m1x8                 : sm_61/sm_75 dp4a dot of 8x E2M1 against 8x int8
//   no_fp4_ue4m3_to_float              : NVFP4 unsigned E4M3 scale -> float
//   no_fp4_ue4m3x4_to_half2x2_eo_raw   : 4-ALU packed 4x finite UE4M3 scales -> 2x half2 * 2^-8
//   no_fp4_e8m0_to_float               : MXFP4 E8M0 scale -> float (exact subnormal)
//   no_fp4_e8m0_to_float_ftz           : 1-SHL MXFP4 E8M0 scale -> float (FTZ fast path)
//
// Note for HFMA2 callers: pre-scale activations by 2^7..2^8 before __hfma2 with *_raw
// (* 2^-14) to prevent FP16 subnormal underflow on small activations.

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
// Pre-format all 4 high nibbles into u_hi and all 4 low nibbles into u_lo
// (each byte holds the exact FP16 high byte [s:0:0:0:e1:e0:m0:0]), then repack.
// ----------------------------------------------------------------------------

// 11-ALU PRMT even/odd lane unpack for E2M1x8 (u32 = [b3:b2:b1:b0], each byte = [hi:lo]):
//   lo_e = half2(b0_lo, b2_lo) * 2^-14,  lo_o = half2(b1_lo, b3_lo) * 2^-14
//   hi_e = half2(b0_hi, b2_hi) * 2^-14,  hi_o = half2(b1_hi, b3_hi) * 2^-14
__device__ __forceinline__ void no_fp4_e2m1x8_to_half2x4_eo_raw(
        uint32_t u, half2 & lo_e, half2 & lo_o, half2 & hi_e, half2 & hi_o) {
    const uint32_t u_hi = (u & 0x80808080u) | ((u >> 3) & 0x0E0E0E0Eu);
    const uint32_t u_lo = ((u << 4) & 0x80808080u) | ((u << 1) & 0x0E0E0E0Eu);
    const uint32_t r_le = __byte_perm(u_lo, 0u, 0x2404u);
    const uint32_t r_lo =  u_lo       & 0xFF00FF00u;
    const uint32_t r_he = __byte_perm(u_hi, 0u, 0x2404u);
    const uint32_t r_ho =  u_hi       & 0xFF00FF00u;
    lo_e = *reinterpret_cast<const half2 *>(&r_le);
    hi_e = *reinterpret_cast<const half2 *>(&r_he);
    lo_o = *reinterpret_cast<const half2 *>(&r_lo);
    hi_o = *reinterpret_cast<const half2 *>(&r_ho);
}

// 11-ALU in-order unpack for E2M1x8 -> lo01 = (b0_lo, b1_lo), lo23 = (b2_lo, b3_lo),
//                                      hi01 = (b0_hi, b1_hi), hi23 = (b2_hi, b3_hi), all * 2^-14.
__device__ __forceinline__ void no_fp4_e2m1x8_to_half2x4_raw(
        uint32_t u, half2 & lo01, half2 & lo23, half2 & hi01, half2 & hi23) {
    const uint32_t u_hi = (u & 0x80808080u) | ((u >> 3) & 0x0E0E0E0Eu);
    const uint32_t u_lo = ((u << 4) & 0x80808080u) | ((u << 1) & 0x0E0E0E0Eu);
    const uint32_t r_l01 = __byte_perm(u_lo, 0u, 0x1404u);
    const uint32_t r_l23 = __byte_perm(u_lo, 0u, 0x3424u);
    const uint32_t r_h01 = __byte_perm(u_hi, 0u, 0x1404u);
    const uint32_t r_h23 = __byte_perm(u_hi, 0u, 0x3424u);
    lo01 = *reinterpret_cast<const half2 *>(&r_l01);
    lo23 = *reinterpret_cast<const half2 *>(&r_l23);
    hi01 = *reinterpret_cast<const half2 *>(&r_h01);
    hi23 = *reinterpret_cast<const half2 *>(&r_h23);
}

__device__ __forceinline__ void no_fp4_e2m1x8_to_half2x4(
        uint32_t u, half2 & lo01, half2 & lo23, half2 & hi01, half2 & hi23) {
    no_fp4_e2m1x8_to_half2x4_raw(u, lo01, lo23, hi01, hi23);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 610
    const float2 f0 = __half22float2(lo01); lo01 = __float22half2_rn(make_float2(f0.x * 16384.0f, f0.y * 16384.0f));
    const float2 f1 = __half22float2(lo23); lo23 = __float22half2_rn(make_float2(f1.x * 16384.0f, f1.y * 16384.0f));
    const float2 f2 = __half22float2(hi01); hi01 = __float22half2_rn(make_float2(f2.x * 16384.0f, f2.y * 16384.0f));
    const float2 f3 = __half22float2(hi23); hi23 = __float22half2_rn(make_float2(f3.x * 16384.0f, f3.y * 16384.0f));
#else
    const half2 s = no_fp4_detail::scale16384_h2();
    lo01 = __hmul2(lo01, s);
    lo23 = __hmul2(lo23, s);
    hi01 = __hmul2(hi01, s);
    hi23 = __hmul2(hi23, s);
#endif
}

// ----------------------------------------------------------------------------
// PRMT-LUT + dp4a path for sm_61 (NV134) & sm_75 (NV168) (zero FP16 ops)
// Decodes 4 packed E2M1 nibbles (bits [15:0]) -> 4x signed int8 = 2 * E2M1:
//   {0, +-1, +-2, +-3, +-4, +-6, +-8, +-12}; -0 (0x8) maps cleanly to 0x00.
// ----------------------------------------------------------------------------

__device__ __forceinline__ int no_fp4_e2m1x4_to_s8x4_x2(uint32_t u16) {
    const uint32_t sel_m = u16 & 0x7777u;
    const uint32_t pos   = __byte_perm(0x03020100u, 0x0C080604u, sel_m);
    const uint32_t neg   = __byte_perm(0xFDFEFF00u, 0xF4F8FAFCu, sel_m);
    const uint32_t sel_s = (u16 >> 1) & 0x4444u;
    const uint32_t smask = __byte_perm(0x00000000u, 0xFFFFFFFFu, sel_s);
    return static_cast<int>((pos & ~smask) | (neg & smask));
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
__device__ __forceinline__ int no_fp4_dp4a_e2m1x8(uint32_t w_fp4x8, int a0_s8x4, int a1_s8x4, int acc = 0) {
    acc = __dp4a(no_fp4_e2m1x4_to_s8x4_x2(w_fp4x8),       a0_s8x4, acc);
    acc = __dp4a(no_fp4_e2m1x4_to_s8x4_x2(w_fp4x8 >> 16), a1_s8x4, acc);
    return acc;
}
#endif

// ----------------------------------------------------------------------------
// Block Scales for true E2M1:
//   NVFP4 UE4M3: 0x7F/0xFF -> 0.0f, else unsigned E4M3 (bias 7, subnormals exact)
//   MXFP4 E8M0 : e == 0 -> 2^-127 (exact) or 0.0f (FTZ), else 2^(e - 127)
// ----------------------------------------------------------------------------

__device__ __forceinline__ float no_fp4_ue4m3_to_float(uint8_t x) {
    const uint32_t a = (x == 0x7Fu || x == 0xFFu) ? 0u : static_cast<uint32_t>(x & 0x7Fu);
    const uint16_t h_bits = static_cast<uint16_t>(a << 7);
    return __half2float(*reinterpret_cast<const half *>(&h_bits)) * 256.0f;
}

// Unpack 4 packed finite UE4M3 scales [b3:b2:b1:b0] -> even/odd half2 * 2^-8 (4 ALU = 1.0 instr/scale).
__device__ __forceinline__ void no_fp4_ue4m3x4_to_half2x2_eo_raw(uint32_t d4, half2 & even, half2 & odd) {
    const uint32_t re = (d4 << 7) & 0x3F803F80u;
    const uint32_t ro = (d4 >> 1) & 0x3F803F80u;
    even = *reinterpret_cast<const half2 *>(&re);
    odd  = *reinterpret_cast<const half2 *>(&ro);
}

__device__ __forceinline__ float no_fp4_e8m0_to_float(uint8_t e) {
    const uint32_t bits = (e == 0u) ? 0x00400000u : (static_cast<uint32_t>(e) << 23);
    return __uint_as_float(bits);
}

// 1-instruction SHL variant for --use_fast_math / -ftz=true kernels (e == 0 -> 0.0f).
__device__ __forceinline__ float no_fp4_e8m0_to_float_ftz(uint8_t e) {
    return __uint_as_float(static_cast<uint32_t>(e) << 23);
}
