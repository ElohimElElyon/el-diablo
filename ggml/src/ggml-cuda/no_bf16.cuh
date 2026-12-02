// MIT
// Copyright (c) 2026 ElohimElElyon
//
// BF16 emulation & FP16 conversion primitives for pre-Ampere CUDA architectures
// without native BF16 hardware (NV130 sm_60, NV134 sm_61, NV168 sm_75).
//
//   no_bf16x2_to_float2     : lossless bf16x2 -> float2 (LOP3 + SHL)
//   no_bf16x2_to_half2_safe : exact IEEE-754 half2 for [2^-14, 65280],
//                             clamps >65280 to 65280, flushes <2^-14 to +-0.0
//   no_bf16_convert_inplace : in-place BF16 -> FP16 buffer conversion (128-bit uint4)

#pragma once

#include <cuda_fp16.h>
#include <stdint.h>

// ----------------------------------------------------------------------------
// Track 1: Lossless F32
// ----------------------------------------------------------------------------

__device__ __forceinline__ float2 no_bf16x2_to_float2(uint32_t u) {
    return make_float2(__uint_as_float(u << 16), __uint_as_float(u & 0xFFFF0000u));
}

// ----------------------------------------------------------------------------
// Track 2: Dual-FP16 (lo -> lo, hi -> hi in-place)
// ----------------------------------------------------------------------------

__device__ __forceinline__ half2 no_bf16x2_to_half2_safe(uint32_t u) {
    const uint32_t mag  = u & 0x7FFF7FFFu;
    const uint32_t mc   = __vminu2(mag, 0x477F477Fu);
    const uint32_t t    = (mc | 0x80008000u) - 0x38803880u;
    const uint32_t s    = t & 0x80008000u;
    const uint32_t mask = s - (s >> 15);
    const uint32_t res  = ((((mc | 0x80008000u) - 0x38003800u) & mask) << 3) | (u & 0x80008000u);
    return *reinterpret_cast<const half2 *>(&res);
}

// ----------------------------------------------------------------------------
// In-place BF16 -> FP16 buffer conversion (128-bit uint4)
// ----------------------------------------------------------------------------

namespace no_bf16_detail {

template <int = 0>
__global__ void no_bf16_inplace_kernel(uint16_t * ptr, size_t head, size_t n_vec8, size_t tail) {
    const size_t tid = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t) gridDim.x * blockDim.x;

    if (tid < head) {
        const half h = __low2half(no_bf16x2_to_half2_safe((uint32_t) ptr[tid]));
        ptr[tid] = *reinterpret_cast<const uint16_t *>(&h);
    }

    uint4 * vptr = reinterpret_cast<uint4 *>(ptr + head);
    for (size_t i = tid; i < n_vec8; i += stride) {
        uint4 v = vptr[i];
        const half2 h0 = no_bf16x2_to_half2_safe(v.x);
        const half2 h1 = no_bf16x2_to_half2_safe(v.y);
        const half2 h2 = no_bf16x2_to_half2_safe(v.z);
        const half2 h3 = no_bf16x2_to_half2_safe(v.w);
        v.x = *reinterpret_cast<const uint32_t *>(&h0);
        v.y = *reinterpret_cast<const uint32_t *>(&h1);
        v.z = *reinterpret_cast<const uint32_t *>(&h2);
        v.w = *reinterpret_cast<const uint32_t *>(&h3);
        vptr[i] = v;
    }

    uint16_t * tptr = ptr + head + (n_vec8 << 3);
    if (tid < tail) {
        const half h = __low2half(no_bf16x2_to_half2_safe((uint32_t) tptr[tid]));
        tptr[tid] = *reinterpret_cast<const uint16_t *>(&h);
    }
}

} // namespace no_bf16_detail

#if defined(__CUDACC__)
inline void no_bf16_convert_inplace(void * ptr, size_t n_elems, cudaStream_t stream = 0) {
    if (n_elems == 0 || ptr == nullptr) {
        return;
    }
    uint16_t * p16 = static_cast<uint16_t *>(ptr);
    const uintptr_t addr = reinterpret_cast<uintptr_t>(p16);
    const size_t rem_bytes = (16u - (addr & 15u)) & 15u;
    const size_t head = n_elems < (rem_bytes >> 1) ? n_elems : (rem_bytes >> 1);
    const size_t body_elems = n_elems - head;
    const size_t n_vec8 = body_elems >> 3;
    const size_t tail = body_elems & 7u;

    constexpr unsigned int kBlock = 256;
    const size_t needed = n_vec8 > 0 ? ((n_vec8 + kBlock - 1) / kBlock) : 1;
    const unsigned int grid = static_cast<unsigned int>(needed < 4096 ? needed : 4096);
    no_bf16_detail::no_bf16_inplace_kernel<><<<grid, kBlock, 0, stream>>>(p16, head, n_vec8, tail);
}
#endif
