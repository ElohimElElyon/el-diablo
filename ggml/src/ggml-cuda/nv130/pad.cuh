#pragma once

#include "nv130/common.cuh"
#include <cstdint>
#include <cstring>

// ============================================================================
// Zero-VRAM super4 weight layouts (exact 4x block size, 0% extra VRAM).
// Eliminates unaligned 36B (NVFP4) / 17B (MXFP4) / 18B (Q4_0) / 34B (Q8_0) /
// 210B (Q6_K) loads by grouping 4 consecutive blocks into aligned superblocks.
// ============================================================================

struct alignas(16) super_nvfp4_x4 {
    uint32_t d[4];      // d[b] packs block_nvfp4[b].d[0..3]
    uint32_t qs[4][8];  // qs[b][0..7] = 32 bytes of block_nvfp4[b].qs[0..31]
};
static_assert(sizeof(super_nvfp4_x4) == 4 * sizeof(block_nvfp4), "super_nvfp4_x4 size mismatch");

struct alignas(4) super_mxfp4_x4 {
    uint8_t  e[4];      // e[b] = block_mxfp4[b].e
    uint32_t qs[4][4];  // qs[b][0..3] = 16 bytes of block_mxfp4[b].qs[0..15]
};
static_assert(sizeof(super_mxfp4_x4) == 4 * sizeof(block_mxfp4), "super_mxfp4_x4 size mismatch");

struct alignas(8) super_q4_0_x4 {
    ggml_half d[4];
    uint8_t   qs[64];
};
static_assert(sizeof(super_q4_0_x4) == 4 * sizeof(block_q4_0), "super_q4_0_x4 size mismatch");

struct alignas(8) super_q8_0_x4 {
    ggml_half d[4];
    int8_t    qs[128];
};
static_assert(sizeof(super_q8_0_x4) == 4 * sizeof(block_q8_0), "super_q8_0_x4 size mismatch");

struct alignas(8) super_q6_K_x4 {
    ggml_half d[4];
    int8_t    scales[4][16];
    uint8_t   ql[4][128];
    uint8_t   qh[4][64];
};
static_assert(sizeof(super_q6_K_x4) == 4 * sizeof(block_q6_K), "super_q6_K_x4 size mismatch");

inline bool ggml_cuda_is_super4_type(ggml_type type) {
    return type == GGML_TYPE_NVFP4 || type == GGML_TYPE_MXFP4
        || type == GGML_TYPE_Q4_0  || type == GGML_TYPE_Q8_0
        || type == GGML_TYPE_Q6_K  || type == GGML_TYPE_FQ4_256;
}

inline bool ggml_cuda_should_pad_tensor(const ggml_tensor * t) {
    if (t == nullptr || t->view_src != nullptr || !ggml_cuda_is_super4_type(t->type)) {
        return false;
    }
    if (!ggml_is_contiguous(t) || t->data == nullptr) {
        return false;
    }
    if (((uintptr_t) t->data & 15) != 0) {
        return false;
    }
    const int64_t bs = ggml_blck_size(t->type);
    if (t->type == GGML_TYPE_FQ4_256) {
        if (t->ne[0] <= 0 || (t->ne[0] % QK_FQ4_256) != 0 || t->ne[2] != 1 || t->ne[3] != 1) {
            return false;
        }
        if (t->name[0] != '\0') {
            if (std::strstr(t->name, "embd") != nullptr || std::strstr(t->name, "cache") != nullptr) {
                return false;
            }
        }
        return true;
    }
    const bool k_ok = (t->ne[0] % (4 * bs)) == 0 ||
        (t->type == GGML_TYPE_Q6_K && (t->ne[0] % bs) == 0 && (((t->ne[0] / bs) * t->ne[1]) % 4) == 0);
    if (t->ne[0] <= 0 || !k_ok) {
        return false;
    }
    if (t->name[0] != '\0') {
        if (std::strstr(t->name, "cache") != nullptr ||
                (t->type != GGML_TYPE_Q6_K && std::strstr(t->name, "embd") != nullptr)) {
            return false;
        }
    }
    return true;
}

// GPU in-place super4 repack / unrepack (implemented in nv-pad.cu).
void nv_pad_repack_super4_inplace(void * data, ggml_type type, int64_t n_super, cudaStream_t stream);
void nv_pad_unrepack_super4_inplace(void * data, ggml_type type, int64_t n_super, cudaStream_t stream);

// GPU in-place tensor-planar repack / unrepack for FQ4_256 (0% extra VRAM, 16B-aligned qs[M, K/2] + do[M, K/256]).
void nv_pad_repack_fq4_planar_inplace(void * data, int64_t n_blocks, cudaStream_t stream);
void nv_pad_unrepack_fq4_planar_inplace(void * data, int64_t n_blocks, cudaStream_t stream);

// Buffer-managed lazy in-place super4 weight accessor (implemented in ggml-cuda.cu).
const void * ggml_cuda_get_padded_weight(const ggml_tensor * t, cudaStream_t stream, bool * out_is_padded);
bool         ggml_cuda_is_padded_weight(const ggml_tensor * t);
void         ggml_cuda_ensure_unpadded(const ggml_tensor * t, cudaStream_t stream);
void         ggml_cuda_dequantize_super4_q8_0_f16(const void * src, half * dst, int64_t n_el, cudaStream_t stream);
