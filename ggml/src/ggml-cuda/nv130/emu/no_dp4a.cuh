// MIT
// Copyright (c) 2026 ElohimElElyon
//
// 8-bit dot-product primitives via PTX vmad + xmad + prmt for GP100 (sm_60)
// without native dp4a hardware:
//   no_dp4a_unpack      : pre-unpack int8x4 into no_dp4a_vec (unused lanes DCE)
//   no_dp4a_unpack_even : 2-reg unpack {lo, hi} for even word in 3:1 GEMM (saves live regs)
//   no_dp4a_unpack_odd  : 2-reg unpack {raw, hi} for odd word in 3:1 GEMM / GEMV
//   no_dp4a_gemv        : 1 PRMT/word (2x VMAD.S8 + 2x VMAD.S16) for GEMV / decode
//   no_dp4a_gemm        : 3:1 pipe-balanced (6x XMAD.S16 + 2x VMAD.S8) for GEMM
//   no_dp4a_sum4_u8     : 1-instruction VABSDIFF4 unsigned 4-byte sum
//   no_dp4a_sum4_s8_acc : 1-instruction VABSDIFF4.S8 biased signed 4-byte accumulate (+512 bias)
//   no_dp4a_sum8_s8     : signed 8-byte horizontal sum (2x VABSDIFF4 - 1024)
//   no_dp4a_sum16_s8    : signed 16-byte horizontal sum (4x VABSDIFF4 - 2048)

#pragma once

namespace no_dp4a_detail {

__device__ __forceinline__ int prmt_s16_lo(int x) {
    int r;
    asm("prmt.b32 %0, %1, 0, 0x9180;" : "=r"(r) : "r"(x));
    return r;
}

__device__ __forceinline__ int prmt_s16_hi(int x) {
    int r;
    asm("prmt.b32 %0, %1, 0, 0xB3A2;" : "=r"(r) : "r"(x));
    return r;
}

template <int B>
__device__ __forceinline__ int vmad_s8s8(int a, int b, int c) {
    static_assert(B == 0 || B == 1, "vmad_s8s8 supports byte lanes 0 and 1 only");
    int r;
    if constexpr (B == 0) asm("vmad.s32.s32.s32 %0, %1.b0, %2.b0, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    else                  asm("vmad.s32.s32.s32 %0, %1.b1, %2.b1, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

template <int H>
__device__ __forceinline__ int vmad_s16(int a, int b, int c) {
    static_assert(H == 0 || H == 1, "vmad_s16 supports halfword lanes 0 and 1 only");
    int r;
    if constexpr (H == 0) asm("vmad.s32.s32.s32 %0, %1.h0, %2.h0, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    else                  asm("vmad.s32.s32.s32 %0, %1.h1, %2.h1, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

template <int H>
__device__ __forceinline__ int xmad_s16(int a, int b, int c) {
    static_assert(H == 0 || H == 1, "xmad_s16 supports halfword lanes 0 and 1 only");
    int r;
    if constexpr (H == 0) {
        asm("{\n\t.reg .s16 a0, a1, b0, b1;\n\tmov.b32 {a0, a1}, %1;\n\tmov.b32 {b0, b1}, %2;\n\tmad.wide.s16 %0, a0, b0, %3;\n\t}"
            : "=r"(r) : "r"(a), "r"(b), "r"(c));
    } else {
        asm("{\n\t.reg .s16 a0, a1, b0, b1;\n\tmov.b32 {a0, a1}, %1;\n\tmov.b32 {b0, b1}, %2;\n\tmad.wide.s16 %0, a1, b1, %3;\n\t}"
            : "=r"(r) : "r"(a), "r"(b), "r"(c));
    }
    return r;
}

} // namespace no_dp4a_detail

// ----------------------------------------------------------------------------
// Pre-unpacked int8x4 operands
// ----------------------------------------------------------------------------

struct no_dp4a_vec  { int raw, lo, hi; };
struct no_dp4a_even { int lo, hi; };  // 2-reg even word for 3:1 GEMM
struct no_dp4a_odd  { int raw, hi; }; // 2-reg odd word for 3:1 GEMM / GEMV

__device__ __forceinline__ no_dp4a_vec no_dp4a_unpack(int x) {
    return { x, no_dp4a_detail::prmt_s16_lo(x), no_dp4a_detail::prmt_s16_hi(x) };
}

__device__ __forceinline__ no_dp4a_even no_dp4a_unpack_even(int x) {
    return { no_dp4a_detail::prmt_s16_lo(x), no_dp4a_detail::prmt_s16_hi(x) };
}

__device__ __forceinline__ no_dp4a_odd no_dp4a_unpack_odd(int x) {
    return { x, no_dp4a_detail::prmt_s16_hi(x) };
}

// ----------------------------------------------------------------------------
// GEMV path (lightweight 1 PRMT/word: 4-byte 1-word & 8-byte 2-word overloads)
// ----------------------------------------------------------------------------

__device__ __forceinline__ int no_dp4a_gemv(no_dp4a_vec a, no_dp4a_vec b, int c = 0) {
    c = no_dp4a_detail::vmad_s8s8<0>(a.raw, b.raw, c);
    c = no_dp4a_detail::vmad_s16<0>(a.hi, b.hi, c);
    c = no_dp4a_detail::vmad_s8s8<1>(a.raw, b.raw, c);
    c = no_dp4a_detail::vmad_s16<1>(a.hi, b.hi, c);
    return c;
}

__device__ __forceinline__ int no_dp4a_gemv(no_dp4a_odd a, no_dp4a_odd b, int c = 0) {
    c = no_dp4a_detail::vmad_s8s8<0>(a.raw, b.raw, c);
    c = no_dp4a_detail::vmad_s16<0>(a.hi, b.hi, c);
    c = no_dp4a_detail::vmad_s8s8<1>(a.raw, b.raw, c);
    c = no_dp4a_detail::vmad_s16<1>(a.hi, b.hi, c);
    return c;
}

__device__ __forceinline__ int no_dp4a_gemv(int a, no_dp4a_vec b, int c = 0) {
    return no_dp4a_gemv(no_dp4a_unpack(a), b, c);
}

__device__ __forceinline__ int no_dp4a_gemv(int a, int b, int c = 0) {
    return no_dp4a_gemv(no_dp4a_unpack(a), no_dp4a_unpack(b), c);
}

__device__ __forceinline__ int no_dp4a_gemv(int a0, no_dp4a_vec b0,
                                            int a1, no_dp4a_vec b1,
                                            int c = 0) {
    return no_dp4a_gemv(a1, b1, no_dp4a_gemv(a0, b0, c));
}

__device__ __forceinline__ int no_dp4a_gemv(int a0, int b0, int a1, int b1, int c = 0) {
    return no_dp4a_gemv(a1, b1, no_dp4a_gemv(a0, b0, c));
}

// ----------------------------------------------------------------------------
// GEMM path (3:1 pipe-balanced: 8-byte 2-word overloads)
// ----------------------------------------------------------------------------

__device__ __forceinline__ int no_dp4a_gemm(no_dp4a_even a0, no_dp4a_even b0,
                                            no_dp4a_odd  a1, no_dp4a_odd  b1,
                                            int c = 0) {
    c = no_dp4a_detail::xmad_s16<0>(a0.lo, b0.lo, c);
    c = no_dp4a_detail::xmad_s16<1>(a0.lo, b0.lo, c);
    c = no_dp4a_detail::vmad_s8s8<0>(a1.raw, b1.raw, c);
    c = no_dp4a_detail::xmad_s16<0>(a0.hi, b0.hi, c);
    c = no_dp4a_detail::xmad_s16<1>(a0.hi, b0.hi, c);
    c = no_dp4a_detail::vmad_s8s8<1>(a1.raw, b1.raw, c);
    c = no_dp4a_detail::xmad_s16<0>(a1.hi, b1.hi, c);
    c = no_dp4a_detail::xmad_s16<1>(a1.hi, b1.hi, c);
    return c;
}

__device__ __forceinline__ int no_dp4a_gemm(no_dp4a_vec a0, no_dp4a_vec b0,
                                            no_dp4a_vec a1, no_dp4a_vec b1,
                                            int c = 0) {
    return no_dp4a_gemm(no_dp4a_even{a0.lo, a0.hi}, no_dp4a_even{b0.lo, b0.hi},
                        no_dp4a_odd{a1.raw, a1.hi}, no_dp4a_odd{b1.raw, b1.hi}, c);
}

__device__ __forceinline__ int no_dp4a_gemm(int a0, no_dp4a_vec b0,
                                            int a1, no_dp4a_vec b1,
                                            int c = 0) {
    return no_dp4a_gemm(no_dp4a_unpack_even(a0), no_dp4a_even{b0.lo, b0.hi},
                        no_dp4a_unpack_odd(a1),  no_dp4a_odd{b1.raw, b1.hi}, c);
}

__device__ __forceinline__ int no_dp4a_gemm(int a0, int b0, int a1, int b1, int c = 0) {
    return no_dp4a_gemm(no_dp4a_unpack_even(a0), no_dp4a_unpack_even(b0),
                        no_dp4a_unpack_odd(a1),  no_dp4a_unpack_odd(b1), c);
}

// ----------------------------------------------------------------------------
// Horizontal byte sums via VABSDIFF4 (u8 4-byte, biased s8 acc, s8 8/16-byte)
// ----------------------------------------------------------------------------

__device__ __forceinline__ unsigned int no_dp4a_sum4_u8(unsigned int a, unsigned int c = 0) {
    unsigned int r, zero = 0u;
    asm("vabsdiff4.u32.u32.u32.add %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(zero), "r"(c));
    return r;
}

// Signed 4-byte biased sum in 2 instructions (LOP.XOR + VABSDIFF4.U32).
// Note: signed vabsdiff4.s32 is emulated in ~35 instructions on sm_60; unsigned + XOR 0x80808080 is native.
__device__ __forceinline__ unsigned int no_dp4a_sum4_s8_acc(int a, unsigned int c = 0) {
    return no_dp4a_sum4_u8(static_cast<unsigned int>(a) ^ 0x80808080u, c);
}

__device__ __forceinline__ int no_dp4a_sum8_s8(int a0, int a1, int c = 0) {
    unsigned int s = no_dp4a_sum4_s8_acc(a0, (unsigned int)c);
    s = no_dp4a_sum4_s8_acc(a1, s);
    return (int)(s - 1024u);
}

__device__ __forceinline__ int no_dp4a_sum16_s8(int a0, int a1, int a2, int a3, int c = 0) {
    unsigned int s = no_dp4a_sum4_s8_acc(a0, (unsigned int)c);
    s = no_dp4a_sum4_s8_acc(a1, s);
    s = no_dp4a_sum4_s8_acc(a2, s);
    s = no_dp4a_sum4_s8_acc(a3, s);
    return (int)(s - 2048u);
}
