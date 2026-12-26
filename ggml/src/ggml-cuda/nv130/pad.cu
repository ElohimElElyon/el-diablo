#include "nv130/pad.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

static __device__ __forceinline__ uint32_t load_u32_unaligned(const uint8_t * p) {
    return static_cast<uint32_t>(p[0])
         | (static_cast<uint32_t>(p[1]) << 8)
         | (static_cast<uint32_t>(p[2]) << 16)
         | (static_cast<uint32_t>(p[3]) << 24);
}

static __device__ __forceinline__ void store_u32_unaligned(uint8_t * p, uint32_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

// Each thread repacks 1 superblock (4 consecutive blocks -> 1 super_*_x4) in-place.
// Disjoint address ranges per thread -> race-free, zero extra VRAM.

static __global__ void k_repack_nvfp4_x4_inplace(uint8_t * data, int64_t n_super) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_super) {
        return;
    }
    uint8_t * base = data + idx * sizeof(super_nvfp4_x4);
    super_nvfp4_x4 sup;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const uint8_t * blk = base + b * sizeof(block_nvfp4);
        sup.d[b] = load_u32_unaligned(blk);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            sup.qs[b][k] = load_u32_unaligned(blk + 4 + k * 4);
        }
    }
    *reinterpret_cast<super_nvfp4_x4 *>(base) = sup;
}

static __global__ void k_unrepack_nvfp4_x4_inplace(uint8_t * data, int64_t n_super) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_super) {
        return;
    }
    uint8_t * base = data + idx * sizeof(super_nvfp4_x4);
    const super_nvfp4_x4 sup = *reinterpret_cast<const super_nvfp4_x4 *>(base);
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        uint8_t * blk = base + b * sizeof(block_nvfp4);
        store_u32_unaligned(blk, sup.d[b]);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            store_u32_unaligned(blk + 4 + k * 4, sup.qs[b][k]);
        }
    }
}

static __global__ void k_repack_mxfp4_x4_inplace(uint8_t * data, int64_t n_super) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_super) {
        return;
    }
    uint8_t * base = data + idx * sizeof(super_mxfp4_x4);
    super_mxfp4_x4 sup;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const uint8_t * blk = base + b * sizeof(block_mxfp4);
        sup.e[b] = blk[0];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            sup.qs[b][k] = load_u32_unaligned(blk + 1 + k * 4);
        }
    }
    *reinterpret_cast<super_mxfp4_x4 *>(base) = sup;
}

static __global__ void k_unrepack_mxfp4_x4_inplace(uint8_t * data, int64_t n_super) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_super) {
        return;
    }
    uint8_t * base = data + idx * sizeof(super_mxfp4_x4);
    const super_mxfp4_x4 sup = *reinterpret_cast<const super_mxfp4_x4 *>(base);
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        uint8_t * blk = base + b * sizeof(block_mxfp4);
        blk[0] = sup.e[b];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            store_u32_unaligned(blk + 1 + k * 4, sup.qs[b][k]);
        }
    }
}

static __device__ __forceinline__ uint16_t load_u16_aligned2(const uint8_t * p) {
    return *reinterpret_cast<const uint16_t *>(p);
}

static __device__ __forceinline__ uint32_t load_u32_aligned2(const uint8_t * p) {
    const uint16_t * p16 = reinterpret_cast<const uint16_t *>(p);
    return static_cast<uint32_t>(p16[0]) | (static_cast<uint32_t>(p16[1]) << 16);
}

static __device__ __forceinline__ void store_u32_aligned2(uint8_t * p, uint32_t v) {
    uint16_t * p16 = reinterpret_cast<uint16_t *>(p);
    p16[0] = static_cast<uint16_t>(v & 0xFFFFu);
    p16[1] = static_cast<uint16_t>(v >> 16);
}

static __global__ void k_repack_q4_0_x4_inplace(uint8_t * data, int64_t n_super) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_super) {
        return;
    }
    uint8_t * base = data + idx * sizeof(super_q4_0_x4);
    uint16_t d[4];
    uint32_t qs[16];
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const uint8_t * blk = base + b * sizeof(block_q4_0);
        d[b] = load_u16_aligned2(blk);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            qs[b * 4 + k] = load_u32_aligned2(blk + 2 + k * 4);
        }
    }
    uint32_t * out32 = reinterpret_cast<uint32_t *>(base);
    out32[0] = static_cast<uint32_t>(d[0]) | (static_cast<uint32_t>(d[1]) << 16);
    out32[1] = static_cast<uint32_t>(d[2]) | (static_cast<uint32_t>(d[3]) << 16);
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        out32[2 + k] = qs[k];
    }
}

static __global__ void k_unrepack_q4_0_x4_inplace(uint8_t * data, int64_t n_super) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_super) {
        return;
    }
    uint8_t * base = data + idx * sizeof(super_q4_0_x4);
    const uint32_t * in32 = reinterpret_cast<const uint32_t *>(base);
    const uint32_t d01 = in32[0];
    const uint32_t d23 = in32[1];
    uint16_t d[4] = {
        static_cast<uint16_t>(d01 & 0xFFFFu), static_cast<uint16_t>(d01 >> 16),
        static_cast<uint16_t>(d23 & 0xFFFFu), static_cast<uint16_t>(d23 >> 16)
    };
    uint32_t qs[16];
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        qs[k] = in32[2 + k];
    }
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        uint8_t * blk = base + b * sizeof(block_q4_0);
        *reinterpret_cast<uint16_t *>(blk) = d[b];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            store_u32_aligned2(blk + 2 + k * 4, qs[b * 4 + k]);
        }
    }
}

// Warp-cooperative in-place repack for Q8_0 (136B/superblock) -> STACK: 0, coalesced BW.
static __global__ void k_repack_q8_0_x4_inplace(uint8_t * data, int64_t n_super) {
    constexpr int WARPS = 4;
    __shared__ alignas(8) uint8_t smem[WARPS][sizeof(super_q8_0_x4)];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t idx = (int64_t) blockIdx.x * WARPS + warp;
    if (idx >= n_super) {
        return;
    }
    uint8_t * base = data + idx * sizeof(super_q8_0_x4);
    uint32_t * s32 = reinterpret_cast<uint32_t *>(smem[warp]);
    uint32_t * g32 = reinterpret_cast<uint32_t *>(base);
    // 136 bytes = 34 uint32_t words.
    s32[lane] = g32[lane];
    if (lane < 2) {
        s32[32 + lane] = g32[32 + lane];
    }
    __syncwarp();

    const uint8_t * sb = smem[warp];
    if (lane < 2) {
        const uint16_t d0 = load_u16_aligned2(sb + (lane * 2 + 0) * sizeof(block_q8_0));
        const uint16_t d1 = load_u16_aligned2(sb + (lane * 2 + 1) * sizeof(block_q8_0));
        g32[lane] = static_cast<uint32_t>(d0) | (static_cast<uint32_t>(d1) << 16);
    }
    // 128 bytes of qs = 32 uint32_t words (8 per block, 1 per lane).
    const int b = lane >> 3;
    const int k = lane & 7;
    g32[2 + lane] = load_u32_aligned2(sb + b * sizeof(block_q8_0) + 2 + k * 4);
}

static __global__ void k_unrepack_q8_0_x4_inplace(uint8_t * data, int64_t n_super) {
    constexpr int WARPS = 4;
    __shared__ alignas(8) uint8_t smem[WARPS][sizeof(super_q8_0_x4)];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t idx = (int64_t) blockIdx.x * WARPS + warp;
    if (idx >= n_super) {
        return;
    }
    uint8_t * base = data + idx * sizeof(super_q8_0_x4);
    uint32_t * s32 = reinterpret_cast<uint32_t *>(smem[warp]);
    const uint32_t * g32 = reinterpret_cast<const uint32_t *>(base);
    s32[lane] = g32[lane];
    if (lane < 2) {
        s32[32 + lane] = g32[32 + lane];
    }
    __syncwarp();

    const super_q8_0_x4 * sup = reinterpret_cast<const super_q8_0_x4 *>(smem[warp]);
    if (lane < 4) {
        *reinterpret_cast<ggml_half *>(base + lane * sizeof(block_q8_0)) = sup->d[lane];
    }
    const int b = lane >> 3;
    const int k = lane & 7;
    const uint32_t v = reinterpret_cast<const uint32_t *>(sup->qs)[lane];
    store_u32_aligned2(base + b * sizeof(block_q8_0) + 2 + k * 4, v);
}

// Warp-cooperative in-place repack for Q6_K (840B/superblock) -> STACK: 0, coalesced BW.
static __global__ void k_repack_q6_K_x4_inplace(uint8_t * data, int64_t n_super) {
    constexpr int WARPS = 4;
    __shared__ alignas(8) uint8_t smem[WARPS][sizeof(super_q6_K_x4)];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t idx = (int64_t) blockIdx.x * WARPS + warp;
    if (idx >= n_super) {
        return;
    }
    uint8_t * base = data + idx * sizeof(super_q6_K_x4);
    uint32_t * s32 = reinterpret_cast<uint32_t *>(smem[warp]);
    uint32_t * g32 = reinterpret_cast<uint32_t *>(base);
    // 840 bytes = 210 uint32_t words.
    for (int w = lane; w < 210; w += 32) {
        s32[w] = g32[w];
    }
    __syncwarp();

    const uint8_t * sb = smem[warp];
    super_q6_K_x4 * dst = reinterpret_cast<super_q6_K_x4 *>(base);
    // d[4] (8B = 4 halfs)
    if (lane < 4) {
        dst->d[lane] = *reinterpret_cast<const ggml_half *>(sb + lane * sizeof(block_q6_K) + 208);
    }
    // scales[4][16] (64B = 16 uint32_t)
    if (lane < 16) {
        const int b = lane >> 2;
        const int k = lane & 3;
        reinterpret_cast<uint32_t *>(dst->scales)[lane] =
            load_u32_aligned2(sb + b * sizeof(block_q6_K) + 192 + k * 4);
    }
    // ql[4][128] (512B = 128 uint32_t)
    uint32_t * dst_ql = reinterpret_cast<uint32_t *>(dst->ql);
    for (int w = lane; w < 128; w += 32) {
        const int b = w >> 5;
        const int k = w & 31;
        dst_ql[w] = load_u32_aligned2(sb + b * sizeof(block_q6_K) + k * 4);
    }
    // qh[4][64] (256B = 64 uint32_t)
    uint32_t * dst_qh = reinterpret_cast<uint32_t *>(dst->qh);
    for (int w = lane; w < 64; w += 32) {
        const int b = w >> 4;
        const int k = w & 15;
        dst_qh[w] = load_u32_aligned2(sb + b * sizeof(block_q6_K) + 128 + k * 4);
    }
}

static __global__ void k_unrepack_q6_K_x4_inplace(uint8_t * data, int64_t n_super) {
    constexpr int WARPS = 4;
    __shared__ alignas(8) uint8_t smem[WARPS][sizeof(super_q6_K_x4)];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t idx = (int64_t) blockIdx.x * WARPS + warp;
    if (idx >= n_super) {
        return;
    }
    uint8_t * base = data + idx * sizeof(super_q6_K_x4);
    uint32_t * s32 = reinterpret_cast<uint32_t *>(smem[warp]);
    const uint32_t * g32 = reinterpret_cast<const uint32_t *>(base);
    for (int w = lane; w < 210; w += 32) {
        s32[w] = g32[w];
    }
    __syncwarp();

    const super_q6_K_x4 * sup = reinterpret_cast<const super_q6_K_x4 *>(smem[warp]);
    if (lane < 4) {
        *reinterpret_cast<ggml_half *>(base + lane * sizeof(block_q6_K) + 208) = sup->d[lane];
    }
    if (lane < 16) {
        const int b = lane >> 2;
        const int k = lane & 3;
        store_u32_aligned2(base + b * sizeof(block_q6_K) + 192 + k * 4,
            reinterpret_cast<const uint32_t *>(sup->scales)[lane]);
    }
    const uint32_t * src_ql = reinterpret_cast<const uint32_t *>(sup->ql);
    for (int w = lane; w < 128; w += 32) {
        const int b = w >> 5;
        const int k = w & 31;
        store_u32_aligned2(base + b * sizeof(block_q6_K) + k * 4, src_ql[w]);
    }
    const uint32_t * src_qh = reinterpret_cast<const uint32_t *>(sup->qh);
    for (int w = lane; w < 64; w += 32) {
        const int b = w >> 4;
        const int k = w & 15;
        store_u32_aligned2(base + b * sizeof(block_q6_K) + 128 + k * 4, src_qh[w]);
    }
}

void nv_pad_repack_super4_inplace(void * data, ggml_type type, int64_t n_super, cudaStream_t stream) {
    if (n_super <= 0 || data == nullptr) {
        return;
    }
    const unsigned int block = 256;
    const unsigned int grid  = static_cast<unsigned int>((n_super + block - 1) / block);
    if (type == GGML_TYPE_NVFP4) {
        k_repack_nvfp4_x4_inplace<<<grid, block, 0, stream>>>(static_cast<uint8_t *>(data), n_super);
    } else if (type == GGML_TYPE_MXFP4) {
        k_repack_mxfp4_x4_inplace<<<grid, block, 0, stream>>>(static_cast<uint8_t *>(data), n_super);
    } else if (type == GGML_TYPE_Q4_0) {
        k_repack_q4_0_x4_inplace<<<grid, block, 0, stream>>>(static_cast<uint8_t *>(data), n_super);
    } else if (type == GGML_TYPE_Q8_0) {
        const unsigned int wgrid = static_cast<unsigned int>((n_super + 3) / 4);
        k_repack_q8_0_x4_inplace<<<wgrid, 128, 0, stream>>>(static_cast<uint8_t *>(data), n_super);
    } else if (type == GGML_TYPE_Q6_K) {
        const unsigned int wgrid = static_cast<unsigned int>((n_super + 3) / 4);
        k_repack_q6_K_x4_inplace<<<wgrid, 128, 0, stream>>>(static_cast<uint8_t *>(data), n_super);
    }
    CUDA_CHECK(cudaGetLastError());
}

void nv_pad_unrepack_super4_inplace(void * data, ggml_type type, int64_t n_super, cudaStream_t stream) {
    if (n_super <= 0 || data == nullptr) {
        return;
    }
    const unsigned int block = 256;
    const unsigned int grid  = static_cast<unsigned int>((n_super + block - 1) / block);
    if (type == GGML_TYPE_NVFP4) {
        k_unrepack_nvfp4_x4_inplace<<<grid, block, 0, stream>>>(static_cast<uint8_t *>(data), n_super);
    } else if (type == GGML_TYPE_MXFP4) {
        k_unrepack_mxfp4_x4_inplace<<<grid, block, 0, stream>>>(static_cast<uint8_t *>(data), n_super);
    } else if (type == GGML_TYPE_Q4_0) {
        k_unrepack_q4_0_x4_inplace<<<grid, block, 0, stream>>>(static_cast<uint8_t *>(data), n_super);
    } else if (type == GGML_TYPE_Q8_0) {
        const unsigned int wgrid = static_cast<unsigned int>((n_super + 3) / 4);
        k_unrepack_q8_0_x4_inplace<<<wgrid, 128, 0, stream>>>(static_cast<uint8_t *>(data), n_super);
    } else if (type == GGML_TYPE_Q6_K) {
        const unsigned int wgrid = static_cast<unsigned int>((n_super + 3) / 4);
        k_unrepack_q6_K_x4_inplace<<<wgrid, 128, 0, stream>>>(static_cast<uint8_t *>(data), n_super);
    }
    CUDA_CHECK(cudaGetLastError());
}

// In-place tensor-planar repack for FQ4_256:
//   AoS:    n_blocks * block_fq4_256 { half d, half o, uint8_t qs[128] }  (132 B each)
//   Planar: [qs: n_blocks * 128 B (16B-aligned per block & per row!)] [do: n_blocks * 4 B (half2)]
// Uses a temporary GPU buffer for one-time load repack (freed immediately -> 0% persistent VRAM).
static __global__ void k_repack_fq4_to_planar(const block_fq4_256 * __restrict__ src, uint8_t * __restrict__ dst_qs, uint32_t * __restrict__ dst_do, int64_t n_blocks) {
    const int64_t b = (int64_t) blockIdx.x * blockDim.y + threadIdx.y;
    const int lane  = threadIdx.x; // 0..31 (each copies 4 B -> 128 B/warp)
    if (b >= n_blocks) return;
    const block_fq4_256 * sb = src + b;
    if (lane == 0) {
        dst_do[b] = *reinterpret_cast<const uint32_t *>(sb);
    }
    reinterpret_cast<uint32_t *>(dst_qs + b * 128)[lane] = reinterpret_cast<const uint32_t *>(sb->qs)[lane];
}

static __global__ void k_unrepack_fq4_from_planar(const uint8_t * __restrict__ src_qs, const uint32_t * __restrict__ src_do, block_fq4_256 * __restrict__ dst, int64_t n_blocks) {
    const int64_t b = (int64_t) blockIdx.x * blockDim.y + threadIdx.y;
    const int lane  = threadIdx.x;
    if (b >= n_blocks) return;
    block_fq4_256 * db = dst + b;
    if (lane == 0) {
        *reinterpret_cast<uint32_t *>(db) = src_do[b];
    }
    reinterpret_cast<uint32_t *>(db->qs)[lane] = reinterpret_cast<const uint32_t *>(src_qs + b * 128)[lane];
}

void nv_pad_repack_fq4_planar_inplace(void * data, int64_t n_blocks, cudaStream_t stream) {
    if (n_blocks <= 0 || data == nullptr) return;
    const size_t total_bytes = (size_t) n_blocks * sizeof(block_fq4_256);
    void * tmp = nullptr;
    CUDA_CHECK(cudaMalloc(&tmp, total_bytes));
    uint8_t  * dst_qs = static_cast<uint8_t *>(tmp);
    uint32_t * dst_do = reinterpret_cast<uint32_t *>(dst_qs + (size_t) n_blocks * 128);
    constexpr int WARPS = 4;
    const dim3 block(32, WARPS);
    const dim3 grid(static_cast<unsigned int>((n_blocks + WARPS - 1) / WARPS));
    k_repack_fq4_to_planar<<<grid, block, 0, stream>>>(static_cast<const block_fq4_256 *>(data), dst_qs, dst_do, n_blocks);
    CUDA_CHECK(cudaMemcpyAsync(data, tmp, total_bytes, cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaFree(tmp));
}

void nv_pad_unrepack_fq4_planar_inplace(void * data, int64_t n_blocks, cudaStream_t stream) {
    if (n_blocks <= 0 || data == nullptr) return;
    const size_t total_bytes = (size_t) n_blocks * sizeof(block_fq4_256);
    void * tmp = nullptr;
    CUDA_CHECK(cudaMalloc(&tmp, total_bytes));
    const uint8_t  * src_qs = static_cast<const uint8_t *>(data);
    const uint32_t * src_do = reinterpret_cast<const uint32_t *>(src_qs + (size_t) n_blocks * 128);
    constexpr int WARPS = 4;
    const dim3 block(32, WARPS);
    const dim3 grid(static_cast<unsigned int>((n_blocks + WARPS - 1) / WARPS));
    k_unrepack_fq4_from_planar<<<grid, block, 0, stream>>>(src_qs, src_do, static_cast<block_fq4_256 *>(tmp), n_blocks);
    CUDA_CHECK(cudaMemcpyAsync(data, tmp, total_bytes, cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaFree(tmp));
}

#else

void nv_pad_repack_super4_inplace(void * data, ggml_type type, int64_t n_super, cudaStream_t stream) {
    GGML_UNUSED_VARS(data, type, n_super, stream);
}

void nv_pad_unrepack_super4_inplace(void * data, ggml_type type, int64_t n_super, cudaStream_t stream) {
    GGML_UNUSED_VARS(data, type, n_super, stream);
}

void nv_pad_repack_fq4_planar_inplace(void * data, int64_t n_blocks, cudaStream_t stream) {
    GGML_UNUSED_VARS(data, n_blocks, stream);
}

void nv_pad_unrepack_fq4_planar_inplace(void * data, int64_t n_blocks, cudaStream_t stream) {
    GGML_UNUSED_VARS(data, n_blocks, stream);
}

#endif
