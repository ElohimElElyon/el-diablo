#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-fastdiv.cuh"
#include "concat.cuh"

#include <stdint.h>

// contiguous kernels
template <typename T, int dim>
static __global__ void __launch_bounds__(CUDA_CONCAT_BLOCK_SIZE) concat_cont(const T * x,
                                                                             const T * y,
                                                                             T *       dst,
                                                                             int64_t   ne00,
                                                                             int64_t   ne01,
                                                                             int64_t   ne02,
                                                                             int64_t   ne0,
                                                                             int64_t   ne1,
                                                                             int64_t   ne2,
                                                                             int64_t   ne3,
                                                                             size_t    stride_x,
                                                                             size_t    stride_y,
                                                                             size_t    stride_dst) {
    static_assert(dim >= 0 && dim <= 2, "dim must be in [0, 2]");

    const int64_t n = ne0 * ne1 * ne2;

    ggml_cuda_pdl_sync();
    for (int64_t i3 = blockIdx.y; i3 < ne3; i3 += gridDim.y) {
        const T * x_slice   = x + i3 * stride_x;
        const T * y_slice   = y + i3 * stride_y;
        T *       dst_slice = dst + i3 * stride_dst;

        for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) blockDim.x * gridDim.x) {
            if constexpr (dim == 0) {
                const int64_t row = i / ne0;
                const int64_t i0  = i - row * ne0;

                if (i0 < ne00) {
                    dst_slice[i] = x_slice[row * ne00 + i0];
                } else {
                    dst_slice[i] = y_slice[row * (ne0 - ne00) + (i0 - ne00)];
                }
            } else if constexpr (dim == 1) {
                const int64_t dst_plane  = ne0 * ne1;
                const int64_t src0_plane = ne0 * ne01;
                const int64_t src1_plane = dst_plane - src0_plane;
                const int64_t i2         = i / dst_plane;
                const int64_t i01        = i - i2 * dst_plane;

                if (i01 < src0_plane) {
                    dst_slice[i] = x_slice[i2 * src0_plane + i01];
                } else {
                    dst_slice[i] = y_slice[i2 * src1_plane + (i01 - src0_plane)];
                }
            } else {
                const int64_t src0_size = ne0 * ne1 * ne02;

                if (i < src0_size) {
                    dst_slice[i] = x_slice[i];
                } else {
                    dst_slice[i] = y_slice[i - src0_size];
                }
            }
        }
    }
}

template <typename T>
static void concat_cont_cuda(const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
                             int dim, cudaStream_t stream) {
    const T * x     = (const T *) src0->data;
    const T * y     = (const T *) src1->data;
    T *       dst_d = (T *) dst->data;

    const int64_t ne00 = ggml_row_size(src0->type, src0->ne[0]) / sizeof(T);
    const int64_t ne01 = src0->ne[1];
    const int64_t ne02 = src0->ne[2];
    const int64_t ne0  = ggml_row_size(dst->type, dst->ne[0]) / sizeof(T);
    const int64_t ne1  = dst->ne[1];
    const int64_t ne2  = dst->ne[2];
    const int64_t ne3  = dst->ne[3];

    const size_t stride_x   = src0->nb[3] / sizeof(T);
    const size_t stride_y   = src1->nb[3] / sizeof(T);
    const size_t stride_dst = dst->nb[3] / sizeof(T);
    const int64_t n         = ne0 * ne1 * ne2;
    const int64_t blocks_x  = (n + CUDA_CONCAT_BLOCK_SIZE - 1) / CUDA_CONCAT_BLOCK_SIZE;
    // Each block strides over additional slices when the outer extent exceeds the grid Y limit.
    const dim3 grid(static_cast<unsigned int>(std::min<int64_t>(blocks_x, INT32_MAX)),
                    static_cast<unsigned int>(std::min<int64_t>(ne3, 65535)));

    if (dim == 0) {
        const ggml_cuda_kernel_launch_params launch_params(grid, CUDA_CONCAT_BLOCK_SIZE, 0, stream);
        ggml_cuda_kernel_launch(concat_cont<T, 0>, launch_params, x, y, dst_d, ne00, ne01, ne02, ne0, ne1, ne2, ne3,
                                stride_x, stride_y, stride_dst);
        return;
    }
    if (dim == 1) {
        concat_cont<T, 1><<<grid, CUDA_CONCAT_BLOCK_SIZE, 0, stream>>>(x, y, dst_d, ne00, ne01, ne02, ne0, ne1, ne2, ne3,
                                                                     stride_x, stride_y, stride_dst);
        return;
    }
    concat_cont<T, 2><<<grid, CUDA_CONCAT_BLOCK_SIZE, 0, stream>>>(x, y, dst_d, ne00, ne01, ne02, ne0, ne1, ne2, ne3,
                                                                 stride_x, stride_y, stride_dst);
}

template <typename T, int dim>
static __device__ __forceinline__ void concat_non_cont_copy_elem(
        const char * __restrict__ src0,
        const char * __restrict__ src1,
              char * __restrict__ dst,
           int64_t   ne00,
           int64_t   ne01,
           int64_t   ne02,
           int64_t   ne03,
          uint64_t   nb00,
          uint64_t   nb01,
          uint64_t   nb02,
          uint64_t   nb03,
          uint64_t   nb10,
          uint64_t   nb11,
          uint64_t   nb12,
          uint64_t   nb13,
          uint64_t   nb0,
          uint64_t   nb1,
          uint64_t   nb2,
          uint64_t   nb3,
           int64_t   i0,
           int64_t   i1,
           int64_t   i2,
           int64_t   i3) {
    static_assert(dim >= 0 && dim <= 3, "dim must be in [0, 3]");

    bool is_src0 = false;
    if constexpr (dim == 0) {
        is_src0 = i0 < ne00;
    } else if constexpr (dim == 1) {
        is_src0 = i1 < ne01;
    } else if constexpr (dim == 2) {
        is_src0 = i2 < ne02;
    } else {
        is_src0 = i3 < ne03;
    }

    const T * x;
    if (is_src0) {
        x = (const T *) (src0 + i3*nb03 + i2*nb02 + i1*nb01 + i0*nb00);
    } else {
        if constexpr (dim == 0) {
            x = (const T *) (src1 + i3*nb13 + i2*nb12 + i1*nb11 + (i0 - ne00)*nb10);
        } else if constexpr (dim == 1) {
            x = (const T *) (src1 + i3*nb13 + i2*nb12 + (i1 - ne01)*nb11 + i0*nb10);
        } else if constexpr (dim == 2) {
            x = (const T *) (src1 + i3*nb13 + (i2 - ne02)*nb12 + i1*nb11 + i0*nb10);
        } else {
            x = (const T *) (src1 + (i3 - ne03)*nb13 + i2*nb12 + i1*nb11 + i0*nb10);
        }
    }

    T * y = (T *) (dst + i3*nb3 + i2*nb2 + i1*nb1 + i0*nb0);
    *y = *x;
}

// Flat 1D non-contiguous kernel for small dst->ne[0] (<= CUDA_CONCAT_BLOCK_SIZE / 2),
// avoiding mostly-idle thread blocks when rows are much shorter than the block size.
template <typename T, int dim>
static __global__ void __launch_bounds__(CUDA_CONCAT_BLOCK_SIZE)
    concat_non_cont_flat(
        const char * __restrict__ src0,
        const char * __restrict__ src1,
              char * __restrict__ dst,
           int64_t   ne00,
           int64_t   ne01,
           int64_t   ne02,
           int64_t   ne03,
          uint64_t   nb00,
          uint64_t   nb01,
          uint64_t   nb02,
          uint64_t   nb03,
          uint64_t   nb10,
          uint64_t   nb11,
          uint64_t   nb12,
          uint64_t   nb13,
          uint32_t   total,
             uint3   ne0_fd,
             uint3   ne1_fd,
             uint3   ne2_fd,
          uint64_t   nb0,
          uint64_t   nb1,
          uint64_t   nb2,
          uint64_t   nb3) {
    ggml_cuda_pdl_sync();
    for (uint32_t idx = (uint32_t) blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += (uint32_t) blockDim.x * gridDim.x) {
        const uint2 dm0 = fast_div_modulo(idx,   ne0_fd);
        const uint2 dm1 = fast_div_modulo(dm0.x, ne1_fd);
        const uint2 dm2 = fast_div_modulo(dm1.x, ne2_fd);

        concat_non_cont_copy_elem<T, dim>(
            src0, src1, dst,
            ne00, ne01, ne02, ne03,
            nb00, nb01, nb02, nb03,
            nb10, nb11, nb12, nb13,
            nb0, nb1, nb2, nb3,
            dm0.y, dm1.y, dm2.y, dm2.x);
    }
}

// non-contiguous kernel (hoists dim != 0 branch/base ptr out of inner i0 loop)
template <typename T, int dim>
static __global__ void __launch_bounds__(CUDA_CONCAT_BLOCK_SIZE)
    concat_non_cont(
        const char * __restrict__ src0,
        const char * __restrict__ src1,
              char * __restrict__ dst,
           int64_t   ne00,
           int64_t   ne01,
           int64_t   ne02,
           int64_t   ne03,
          uint64_t   nb00,
          uint64_t   nb01,
          uint64_t   nb02,
          uint64_t   nb03,
           int64_t /*ne10*/,
           int64_t /*ne11*/,
           int64_t /*ne12*/,
           int64_t /*ne13*/,
          uint64_t   nb10,
          uint64_t   nb11,
          uint64_t   nb12,
          uint64_t   nb13,
           int64_t   ne0,
           int64_t /*ne1*/,
           int64_t   ne2,
           int64_t   ne3,
          uint64_t   nb0,
          uint64_t   nb1,
          uint64_t   nb2,
          uint64_t   nb3) {
    const int64_t i1 = blockIdx.x;

    // gridDim.y and gridDim.z are capped at 65535, loop over the rest of ne2 and ne3
    for (int64_t i3 = blockIdx.z; i3 < ne3; i3 += gridDim.z) {
        for (int64_t i2 = blockIdx.y; i2 < ne2; i2 += gridDim.y) {
            if constexpr (dim != 0) {
                const bool is_src0 = (dim == 1) ? (i1 < ne01) : ((dim == 2) ? (i2 < ne02) : (i3 < ne03));
                const char * s_row;
                uint64_t s_nb0;
                if (is_src0) {
                    s_row = src0 + i3*nb03 + i2*nb02 + i1*nb01;
                    s_nb0 = nb00;
                } else {
                    const int64_t s1 = (dim == 1) ? (i1 - ne01) : i1;
                    const int64_t s2 = (dim == 2) ? (i2 - ne02) : i2;
                    const int64_t s3 = (dim == 3) ? (i3 - ne03) : i3;
                    s_row = src1 + s3*nb13 + s2*nb12 + s1*nb11;
                    s_nb0 = nb10;
                }
                char * d_row = dst + i3*nb3 + i2*nb2 + i1*nb1;
                if (s_nb0 == sizeof(T) && nb0 == sizeof(T)) {
                    const T * __restrict__ sx = reinterpret_cast<const T *>(s_row);
                          T * __restrict__ dy = reinterpret_cast<      T *>(d_row);
                    for (int64_t i0 = threadIdx.x; i0 < ne0; i0 += blockDim.x) {
                        dy[i0] = __ldg(&sx[i0]);
                    }
                } else {
                    for (int64_t i0 = threadIdx.x; i0 < ne0; i0 += blockDim.x) {
                        *(T *)(d_row + i0*nb0) = *(const T *)(s_row + i0*s_nb0);
                    }
                }
            } else {
                const char * s0_row = src0 + i3*nb03 + i2*nb02 + i1*nb01;
                const char * s1_row = src1 + i3*nb13 + i2*nb12 + i1*nb11;
                char       * d_row  = dst  + i3*nb3  + i2*nb2  + i1*nb1;
                if (nb00 == sizeof(T) && nb10 == sizeof(T) && nb0 == sizeof(T)) {
                    const T * __restrict__ sx0 = reinterpret_cast<const T *>(s0_row);
                    const T * __restrict__ sx1 = reinterpret_cast<const T *>(s1_row);
                          T * __restrict__ dy  = reinterpret_cast<      T *>(d_row);
                    for (int64_t i0 = threadIdx.x; i0 < ne0; i0 += blockDim.x) {
                        dy[i0] = (i0 < ne00) ? __ldg(&sx0[i0]) : __ldg(&sx1[i0 - ne00]);
                    }
                } else {
                    for (int64_t i0 = threadIdx.x; i0 < ne0; i0 += blockDim.x) {
                        concat_non_cont_copy_elem<T, dim>(
                            src0, src1, dst,
                            ne00, ne01, ne02, ne03,
                            nb00, nb01, nb02, nb03,
                            nb10, nb11, nb12, nb13,
                            nb0, nb1, nb2, nb3,
                            i0, i1, i2, i3);
                    }
                }
            }
        }
    }
}

// Coalesced 32x32 SMEM tiled transpose for dim==0 when src1 is transposed (nb11 == sizeof(float), nb10 > sizeof(float)).
// Eliminates 32-sector uncoalesced strided reads on GDN prefill concat([conv_state, qkv_T], dim=0).
static __global__ void __launch_bounds__(256)
    concat_dim0_trans_f32(
        const char * __restrict__ src0,
        const char * __restrict__ src1,
              char * __restrict__ dst,
           int64_t   ne00,
           int64_t   ne10,
           int64_t   ne1,
           int64_t   ne2,
          uint64_t   nb01,
          uint64_t   nb02,
          uint64_t   nb03,
          uint64_t   nb10,
          uint64_t   nb12,
          uint64_t   nb13,
          uint64_t   nb1,
          uint64_t   nb2,
          uint64_t   nb3) {
    __shared__ float tile[32][33];

    const int     tx     = threadIdx.x;
    const int     ty     = threadIdx.y;
    const int64_t t_base = (int64_t) blockIdx.x * 32;
    const int64_t c_base = (int64_t) blockIdx.y * 32;
    const int64_t i2     = (ne2 > 1) ? ((int64_t) blockIdx.z % ne2) : 0;
    const int64_t i3     = (ne2 > 1) ? ((int64_t) blockIdx.z / ne2) : (int64_t) blockIdx.z;

    if (blockIdx.x == 0 && ne00 > 0) {
        const char * s0_p = src0 + i3*nb03 + i2*nb02;
              char * d0_p = dst  + i3*nb3  + i2*nb2;
        for (int dy = ty; dy < 32; dy += 8) {
            const int64_t c = c_base + dy;
            if (c < ne1) {
                const float * s0_row = reinterpret_cast<const float *>(s0_p + c*nb01);
                      float * d0_row = reinterpret_cast<      float *>(d0_p + c*nb1);
                for (int64_t t = tx; t < ne00; t += 32) {
                    d0_row[t] = __ldg(&s0_row[t]);
                }
            }
        }
    }

    const int64_t c_in = c_base + tx;
    if (c_in < ne1) {
        const char * s1_col = src1 + i3*nb13 + i2*nb12 + c_in*sizeof(float);
        #pragma unroll
        for (int dt = ty; dt < 32; dt += 8) {
            const int64_t t_in = t_base + dt;
            if (t_in < ne10) {
                tile[dt][tx] = __ldg(reinterpret_cast<const float *>(s1_col + t_in*nb10));
            }
        }
    }
    __syncthreads();

    const int64_t t_out = t_base + tx;
    if (t_out < ne10) {
        const int64_t d_t = ne00 + t_out;
        char * d_p = dst + i3*nb3 + i2*nb2;
        #pragma unroll
        for (int dc = ty; dc < 32; dc += 8) {
            const int64_t c_out = c_base + dc;
            if (c_out < ne1) {
                reinterpret_cast<float *>(d_p + c_out*nb1)[d_t] = tile[tx][dc];
            }
        }
    }
}

template <typename T>
static void concat_cuda(const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, int dim, cudaStream_t stream) {
    if (dim != 3 && ggml_is_contiguous_to_3(src0) && ggml_is_contiguous_to_3(src1)) {
        concat_cont_cuda<T>(src0, src1, dst, dim, stream);
    } else if (dim == 3 && ggml_is_contiguous(src0) && ggml_is_contiguous(src1)) {
        const size_t size0 = ggml_nbytes(src0);
        const size_t size1 = ggml_nbytes(src1);

        CUDA_CHECK(cudaMemcpyAsync((char *) dst->data,         src0->data, size0, cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync((char *) dst->data + size0, src1->data, size1, cudaMemcpyDeviceToDevice, stream));
    } else {
        GGML_ASSERT(!ggml_is_quantized(src0->type));

        if constexpr (sizeof(T) == 4) {
            const int64_t ne23 = dst->ne[2] * dst->ne[3];
            if (dim == 0 && src1->ne[0] > 0 && dst->ne[1] > 0 && ne23 > 0 && ne23 <= 65535 &&
                src0->nb[0] == sizeof(uint32_t) && dst->nb[0] == sizeof(uint32_t) &&
                src1->nb[1] == sizeof(uint32_t) && src1->nb[0] > sizeof(uint32_t)) {
                const dim3 grid_t((unsigned int) ((src1->ne[0] + 31) / 32),
                                  (unsigned int) ((dst->ne[1]  + 31) / 32),
                                  (unsigned int) ne23);
                const dim3 block_t(32, 8, 1);
                concat_dim0_trans_f32<<<grid_t, block_t, 0, stream>>>(
                    (const char *) src0->data, (const char *) src1->data, (char *) dst->data,
                    src0->ne[0], src1->ne[0], dst->ne[1], dst->ne[2],
                    src0->nb[1], src0->nb[2], src0->nb[3],
                    src1->nb[0], src1->nb[2], src1->nb[3],
                    dst->nb[1],  dst->nb[2],  dst->nb[3]);
                return;
            }
            const bool can_f4 =
                src0->nb[0] == sizeof(uint32_t) && src1->nb[0] == sizeof(uint32_t) && dst->nb[0] == sizeof(uint32_t) &&
                (dst->ne[0] % 4) == 0 && (dim != 0 || (src0->ne[0] % 4) == 0) &&
                (((uintptr_t) src0->data | (uintptr_t) src1->data | (uintptr_t) dst->data) & 15) == 0 &&
                (((src0->ne[1] > 1 ? src0->nb[1] : 0) | (src0->ne[2] > 1 ? src0->nb[2] : 0) | (src0->ne[3] > 1 ? src0->nb[3] : 0) |
                  (src1->ne[1] > 1 ? src1->nb[1] : 0) | (src1->ne[2] > 1 ? src1->nb[2] : 0) | (src1->ne[3] > 1 ? src1->nb[3] : 0) |
                  (dst->ne[1]  > 1 ? dst->nb[1]  : 0) | (dst->ne[2]  > 1 ? dst->nb[2]  : 0) | (dst->ne[3]  > 1 ? dst->nb[3]  : 0)) & 15) == 0;
            if (can_f4) {
                const int64_t ne0_v  = dst->ne[0] >> 2;
                const int64_t ne00_v = (dim == 0) ? (src0->ne[0] >> 2) : src0->ne[0];
                const int64_t ne10_v = (dim == 0) ? (src1->ne[0] >> 2) : src1->ne[0];
                const int64_t total_v = ne0_v * dst->ne[1] * dst->ne[2] * dst->ne[3];
                const bool use_flat_v = ne0_v <= CUDA_CONCAT_BLOCK_SIZE / 2 && total_v > 0 && total_v <= INT32_MAX;
                auto launch_f4 = [&](auto dtag) {
                    if (use_flat_v) {
                        const uint3 ne0_fd = init_fastdiv_values((uint64_t) ne0_v);
                        const uint3 ne1_fd = init_fastdiv_values((uint64_t) dst->ne[1]);
                        const uint3 ne2_fd = init_fastdiv_values((uint64_t) dst->ne[2]);
                        const int flat_blocks = (int) std::min<int64_t>(
                            (total_v + CUDA_CONCAT_BLOCK_SIZE - 1) / CUDA_CONCAT_BLOCK_SIZE, 65535);
                        concat_non_cont_flat<float4, dtag><<<flat_blocks, CUDA_CONCAT_BLOCK_SIZE, 0, stream>>>(
                            (const char *) src0->data, (const char *) src1->data, (char *) dst->data,
                            ne00_v, src0->ne[1], src0->ne[2], src0->ne[3],
                            sizeof(float4), src0->nb[1], src0->nb[2], src0->nb[3],
                            sizeof(float4), src1->nb[1], src1->nb[2], src1->nb[3],
                            (uint32_t) total_v, ne0_fd, ne1_fd, ne2_fd,
                            sizeof(float4), dst->nb[1], dst->nb[2], dst->nb[3]);
                    } else {
                        dim3 grid_dim(dst->ne[1], std::min<int64_t>(dst->ne[2], 65535), std::min<int64_t>(dst->ne[3], 65535));
                        concat_non_cont<float4, dtag><<<grid_dim, CUDA_CONCAT_BLOCK_SIZE, 0, stream>>>(
                            (const char *) src0->data, (const char *) src1->data, (char *) dst->data,
                            ne00_v, src0->ne[1], src0->ne[2], src0->ne[3],
                            sizeof(float4), src0->nb[1], src0->nb[2], src0->nb[3],
                            ne10_v, src1->ne[1], src1->ne[2], src1->ne[3],
                            sizeof(float4), src1->nb[1], src1->nb[2], src1->nb[3],
                            ne0_v, dst->ne[1], dst->ne[2], dst->ne[3],
                            sizeof(float4), dst->nb[1], dst->nb[2], dst->nb[3]);
                    }
                };
                switch (dim) {
                    case 0: launch_f4(std::integral_constant<int, 0>{}); break;
                    case 1: launch_f4(std::integral_constant<int, 1>{}); break;
                    case 2: launch_f4(std::integral_constant<int, 2>{}); break;
                    case 3: launch_f4(std::integral_constant<int, 3>{}); break;
                    default: GGML_ABORT("Invalid dim: %d", dim);
                }
                return;
            }
        }

        const int64_t total_elems = ggml_nelements(dst);
        const bool use_flat = dst->ne[0] <= CUDA_CONCAT_BLOCK_SIZE / 2
            && total_elems > 0
            && total_elems <= INT32_MAX;

        auto launch_kernel = [&](auto dim) {
            if (use_flat) {
                const uint3 ne0_fd = init_fastdiv_values((uint64_t) dst->ne[0]);
                const uint3 ne1_fd = init_fastdiv_values((uint64_t) dst->ne[1]);
                const uint3 ne2_fd = init_fastdiv_values((uint64_t) dst->ne[2]);
                const int flat_blocks = (int) std::min<int64_t>(
                    (total_elems + CUDA_CONCAT_BLOCK_SIZE - 1) / CUDA_CONCAT_BLOCK_SIZE, 65535);
                concat_non_cont_flat<T, dim><<<flat_blocks, CUDA_CONCAT_BLOCK_SIZE, 0, stream>>>(
                    (const char *) src0->data, (const char *) src1->data, (char *) dst->data,
                    src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3],
                    src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3],
                    src1->nb[0], src1->nb[1], src1->nb[2], src1->nb[3],
                    (uint32_t) total_elems, ne0_fd, ne1_fd, ne2_fd,
                    dst->nb[0], dst->nb[1], dst->nb[2], dst->nb[3]);
            } else {
                dim3 grid_dim(dst->ne[1], std::min<int64_t>(dst->ne[2], 65535), std::min<int64_t>(dst->ne[3], 65535));
                concat_non_cont<T, dim><<<grid_dim, CUDA_CONCAT_BLOCK_SIZE, 0, stream>>>(
                    (const char *) src0->data, (const char *) src1->data, (char *) dst->data,
                    src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3],
                    src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3],
                    src1->ne[0], src1->ne[1], src1->ne[2], src1->ne[3],
                    src1->nb[0], src1->nb[1], src1->nb[2], src1->nb[3],
                    dst->ne[0], dst->ne[1], dst->ne[2], dst->ne[3],
                    dst->nb[0], dst->nb[1], dst->nb[2], dst->nb[3]);
            }
        };
        switch (dim) {
            case 0:
                launch_kernel(std::integral_constant<int, 0>{});
                break;
            case 1:
                launch_kernel(std::integral_constant<int, 1>{});
                break;
            case 2:
                launch_kernel(std::integral_constant<int, 2>{});
                break;
            case 3:
                launch_kernel(std::integral_constant<int, 3>{});
                break;
            default:
                GGML_ABORT("Invalid dim: %d", dim);
        }
    }
}

void ggml_cuda_op_concat(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    cudaStream_t stream = ctx.stream();

    const int32_t dim = ((int32_t *) dst->op_params)[0];

    GGML_ASSERT(src0->type == src1->type);
    GGML_ASSERT(dst->type  == src0->type);

    if (ggml_is_quantized(src0->type)) {
        if (dim == 3) {
            GGML_ASSERT(ggml_is_contiguous(src0));
            GGML_ASSERT(ggml_is_contiguous(src1));
        } else {
            GGML_ASSERT(ggml_is_contiguous_to_3(src0));
            GGML_ASSERT(ggml_is_contiguous_to_3(src1));
        }
        GGML_ASSERT(src0->ne[0] % ggml_blck_size(src0->type) == 0);
        GGML_ASSERT(src1->ne[0] % ggml_blck_size(src1->type) == 0);

        // if first 3 dimensions are contiguous and ne[0] is multiple of the block size we can concat both tensors as byte tensors
        concat_cuda<uint8_t>(src0, src1, dst, dim, stream);
    } else {
        GGML_ASSERT(ggml_blck_size(src0->type) == 1);

        switch (ggml_type_size(src0->type)) {
            case 1:
                concat_cuda<uint8_t>(src0, src1, dst, dim, stream);
                break;
            case 2:
                concat_cuda<uint16_t>(src0, src1, dst, dim, stream);
                break;
            case 4:
                concat_cuda<uint32_t>(src0, src1, dst, dim, stream);
                break;
            case 8:
                concat_cuda<uint64_t>(src0, src1, dst, dim, stream);
                break;
            default:
                GGML_ABORT("Unsupported type size: %zu", ggml_type_size(src0->type));
        }
    }
}
