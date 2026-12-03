#include "nv-pad.cuh"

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
    }
    CUDA_CHECK(cudaGetLastError());
}

#else

void nv_pad_repack_super4_inplace(void * data, ggml_type type, int64_t n_super, cudaStream_t stream) {
    GGML_UNUSED_VARS(data, type, n_super, stream);
}

void nv_pad_unrepack_super4_inplace(void * data, ggml_type type, int64_t n_super, cudaStream_t stream) {
    GGML_UNUSED_VARS(data, type, n_super, stream);
}

#endif
