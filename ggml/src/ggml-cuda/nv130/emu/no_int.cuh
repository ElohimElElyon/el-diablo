#pragma once

#include <cuda_fp16.h>
#include <stdint.h>

// ----------------------------------------------------------------------------
// Subnormal-Mantissa Zero-HSUB2 INT4/INT8 -> half2 Primitives for sm_60 (GP100)
//
// Uses IEEE-754 FP16 subnormals (biased_exp == 0, bits 15..10 == 000000),
// which have ZERO implicit 1.0 bias (value = mantissa * 2^-24):
//   - INT4 (0..15)  at bits[9..6] (mask 0x03C003C0): value = q4 * 2^-18
//   - INT8 (u8=0..255) at bits[9..2] (mask 0x03FC03FC): value = u8 * 2^-22
//
// Zero PRMT, zero LOP3, zero HSUB2, zero I2F, full 11-bit FP16 mantissa.
// ----------------------------------------------------------------------------

// Unpack 8 unsigned 4-bit nibbles in uint32_t u ([b3:b2:b1:b0]) into 4 half2s:
//   le = half2(b0_lo, b2_lo) * 2^-18
//   lo = half2(b1_lo, b3_lo) * 2^-18
//   he = half2(b0_hi, b2_hi) * 2^-18
//   ho = half2(b1_hi, b3_hi) * 2^-18
__device__ __forceinline__ void no_int4x8_to_half2x4_sub_raw(
        uint32_t u, half2 & le, half2 & lo, half2 & he, half2 & ho) {
    constexpr uint32_t M_Q4 = 0x03C003C0u;
    const uint32_t r_le = (u << 6) & M_Q4;
    const uint32_t r_lo = (u >> 2) & M_Q4;
    const uint32_t r_he = (u << 2) & M_Q4;
    const uint32_t r_ho = (u >> 6) & M_Q4;
    le = *reinterpret_cast<const half2 *>(&r_le);
    lo = *reinterpret_cast<const half2 *>(&r_lo);
    he = *reinterpret_cast<const half2 *>(&r_he);
    ho = *reinterpret_cast<const half2 *>(&r_ho);
}

// 1-shift INT4x8 unpack into FP16 subnormals (0x000F000F: q*2^-24, 0x00F000F0: q*2^-20).
// Saves 3 half-rate shifts per uint32 on sm_60; consumer must pair with:
//   inv_lo = 32768/amax (for le/lo), inv_hi = 2048/amax (for he/ho), ds.x = 512*amax.
__device__ __forceinline__ void no_int4x8_to_half2x4_sub_v1_raw(
        uint32_t u, half2 & le, half2 & lo, half2 & he, half2 & ho) {
    constexpr uint32_t M0 = 0x000F000Fu;
    constexpr uint32_t M1 = 0x00F000F0u;
    const uint32_t t    = u >> 8;
    const uint32_t r_le = u & M0;
    const uint32_t r_he = u & M1;
    const uint32_t r_lo = t & M0;
    const uint32_t r_ho = t & M1;
    le = *reinterpret_cast<const half2 *>(&r_le);
    lo = *reinterpret_cast<const half2 *>(&r_lo);
    he = *reinterpret_cast<const half2 *>(&r_he);
    ho = *reinterpret_cast<const half2 *>(&r_ho);
}

// Unpack 4 signed int8s in uint32_t s8_4 ([q3:q2:q1:q0]) into 2 half2s:
//   ev = half2(u0, u2) * 2^-22  (where u_k = q_k + 128 in 0..255)
//   od = half2(u1, u3) * 2^-22
__device__ __forceinline__ void no_int8x4_to_half2x2_sub_raw(
        uint32_t s8_4, half2 & ev, half2 & od) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
    // Bit-exact 4-ALU LOP3 (0x6a = (A & B) ^ C): ((s8_4 << 2) & 0x03fc03fc) ^ 0x02000200
    uint32_t r_ev, r_od;
    asm("lop3.b32 %0, %1, 0x03fc03fc, 0x02000200, 0x6a;" : "=r"(r_ev) : "r"(s8_4 << 2));
    asm("lop3.b32 %0, %1, 0x03fc03fc, 0x02000200, 0x6a;" : "=r"(r_od) : "r"(s8_4 >> 6));
#else
    constexpr uint32_t M_Q8 = 0x03FC03FCu;
    const uint32_t u    = s8_4 ^ 0x80808080u;
    const uint32_t r_ev = (u << 2) & M_Q8;
    const uint32_t r_od = (u >> 6) & M_Q8;
#endif
    ev = *reinterpret_cast<const half2 *>(&r_ev);
    od = *reinterpret_cast<const half2 *>(&r_od);
}

// Single-nibble-half INT4 (0..15 at bits[9..6], value = q4 * 2^-18)
__device__ __forceinline__ void no_int4x4_lo_to_half2x2_sub_raw(
        uint32_t u, half2 & le, half2 & lo) {
    constexpr uint32_t M_Q4 = 0x03C003C0u;
    const uint32_t r_le = (u << 6) & M_Q4;
    const uint32_t r_lo = (u >> 2) & M_Q4;
    le = *reinterpret_cast<const half2 *>(&r_le);
    lo = *reinterpret_cast<const half2 *>(&r_lo);
}

__device__ __forceinline__ void no_int4x4_hi_to_half2x2_sub_raw(
        uint32_t u, half2 & he, half2 & ho) {
    constexpr uint32_t M_Q4 = 0x03C003C0u;
    const uint32_t r_he = (u << 2) & M_Q4;
    const uint32_t r_ho = (u >> 6) & M_Q4;
    he = *reinterpret_cast<const half2 *>(&r_he);
    ho = *reinterpret_cast<const half2 *>(&r_ho);
}

__device__ __forceinline__ uint32_t no_lop3_or_and(uint32_t a, uint32_t b, uint32_t c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); // (a & b) | c
    return r;
#else
    return (a & b) | c;
#endif
}

// UINT5 (Q5_K, 0..31 at bits[9..5], value = q5 * 2^-19)
// Given ql (4 bytes of qs) and h = qh_u32 >> (2 * il)
__device__ __forceinline__ void no_uint5x4_q5k_lo_to_half2x2_sub_raw(
        uint32_t ql, uint32_t h, half2 & le, half2 & lo) {
    constexpr uint32_t M_LO = 0x01E001E0u;
    constexpr uint32_t M_HI = 0x02000200u;
    const uint32_t r_le = no_lop3_or_and(h << 9, M_HI, (ql << 5) & M_LO);
    const uint32_t r_lo = no_lop3_or_and(h << 1, M_HI, (ql >> 3) & M_LO);
    le = *reinterpret_cast<const half2 *>(&r_le);
    lo = *reinterpret_cast<const half2 *>(&r_lo);
}

__device__ __forceinline__ void no_uint5x4_q5k_hi_to_half2x2_sub_raw(
        uint32_t ql, uint32_t h, half2 & he, half2 & ho) {
    constexpr uint32_t M_LO = 0x01E001E0u;
    constexpr uint32_t M_HI = 0x02000200u;
    const uint32_t r_he = no_lop3_or_and(h << 8, M_HI, (ql << 1) & M_LO);
    const uint32_t r_ho = no_lop3_or_and(h,      M_HI, (ql >> 7) & M_LO);
    he = *reinterpret_cast<const half2 *>(&r_he);
    ho = *reinterpret_cast<const half2 *>(&r_ho);
}

// 1-shift+LOP3 Q5_K unpack into split subnormal scales:
//   le/lo at 0x001F001F (q5 * 2^-24, pair with Y*32768/amax)
//   he/ho at 0x01F001F0 (q5 * 2^-20, pair with Y*2048/amax)
// Caller scales final dot by 512.0f (both yield q5*y/amax * 2^-9).
__device__ __forceinline__ void no_uint5x8_q5k_to_half2x4_sub_v1_raw(
        uint32_t ql, uint32_t h, half2 & le, half2 & lo, half2 & he, half2 & ho) {
    const uint32_t t    = ql >> 8;
    const uint32_t r_le = no_lop3_or_and(h << 4, 0x00100010u, ql & 0x000F000Fu);
    const uint32_t r_lo = no_lop3_or_and(h >> 4, 0x00100010u, t  & 0x000F000Fu);
    const uint32_t r_he = no_lop3_or_and(h << 7, 0x01000100u, ql & 0x00F000F0u);
    const uint32_t r_ho = no_lop3_or_and(h >> 1, 0x01000100u, t  & 0x00F000F0u);
    le = *reinterpret_cast<const half2 *>(&r_le);
    lo = *reinterpret_cast<const half2 *>(&r_lo);
    he = *reinterpret_cast<const half2 *>(&r_he);
    ho = *reinterpret_cast<const half2 *>(&r_ho);
}

__device__ __forceinline__ void no_uint5x8_q5k_to_half2x4_sub_raw(
        uint32_t ql, uint32_t h, half2 & le, half2 & lo, half2 & he, half2 & ho) {
    no_uint5x4_q5k_lo_to_half2x2_sub_raw(ql, h, le, lo);
    no_uint5x4_q5k_hi_to_half2x2_sub_raw(ql, h, he, ho);
}

// UINT6 (Q6_K, 0..63 at bits[9..4], value = q6 * 2^-20)
__device__ __forceinline__ void no_uint6x4_to_half2x2_sub_raw(
        uint32_t q6_4, half2 & ev, half2 & od) {
    constexpr uint32_t M_Q6 = 0x03F003F0u;
    const uint32_t r_ev = (q6_4 << 4) & M_Q6;
    const uint32_t r_od = (q6_4 >> 4) & M_Q6;
    ev = *reinterpret_cast<const half2 *>(&r_ev);
    od = *reinterpret_cast<const half2 *>(&r_od);
}

// 2-way unrolled half2 dot helpers
__device__ __forceinline__ float no_hfma2_dot16(const half2 w[8], const half2 y[8]) {
    half2 ha0 = __hfma2(w[0], y[0], make_half2(0.0f, 0.0f));
    half2 ha1 = __hfma2(w[1], y[1], make_half2(0.0f, 0.0f));
    ha0 = __hfma2(w[2], y[2], ha0);
    ha1 = __hfma2(w[3], y[3], ha1);
    ha0 = __hfma2(w[4], y[4], ha0);
    ha1 = __hfma2(w[5], y[5], ha1);
    ha0 = __hfma2(w[6], y[6], ha0);
    ha1 = __hfma2(w[7], y[7], ha1);
    const half2 s = __hadd2(ha0, ha1);
    return __low2float(s) + __high2float(s);
}

__device__ __forceinline__ float no_hfma2_dot32(const half2 w[16], const half2 y[16]) {
    half2 ha0 = __hfma2(w[0], y[0], make_half2(0.0f, 0.0f));
    half2 ha1 = __hfma2(w[1], y[1], make_half2(0.0f, 0.0f));
    #pragma unroll
    for (int i = 2; i < 16; i += 2) {
        ha0 = __hfma2(w[i + 0], y[i + 0], ha0);
        ha1 = __hfma2(w[i + 1], y[i + 1], ha1);
    }
    const half2 s = __hadd2(ha0, ha1);
    return __low2float(s) + __high2float(s);
}
