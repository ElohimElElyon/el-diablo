#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "top-k-mask.cuh"
#include "convert.cuh"

#define CUDA_TOP_K_MASK_BLOCK_SIZE 512
#define CUDA_TOP_K_MASK_FILL_BLOCK 256
#define CUDA_TOP_K_MASK_FILL_UNROLL 2

// Multi-block -inf fill for decode (small nrows, large n_kv) so all SMs saturate memory bandwidth.
template <typename T>
static __global__ void top_k_mask_fill_kernel(
        T * dst, const int64_t n_kv, const int64_t ne1, const int64_t ne2,
        const int64_t sd1, const int64_t sd2, const int64_t sd3, const bool vec) {
    const int64_t ir = blockIdx.y;
    const int64_t i1 = ir % ne1;
    const int64_t i2 = (ir / ne1) % ne2;
    const int64_t i3 = ir / (ne1*ne2);

    T * dst_row = dst + i1*sd1 + i2*sd2 + i3*sd3;
    const T ninf = ggml_cuda_cast<T>(-INFINITY);

    if (vec) {
        constexpr int nv = sizeof(int4)/sizeof(T);
        T fill[nv];
#pragma unroll
        for (int j = 0; j < nv; ++j) {
            fill[j] = ninf;
        }
        const int4 fill4 = *(const int4 *) fill;
        const int64_t n_vec = n_kv / nv;
        const int64_t base = int64_t(blockIdx.x) * CUDA_TOP_K_MASK_FILL_BLOCK * CUDA_TOP_K_MASK_FILL_UNROLL + threadIdx.x;
#pragma unroll
        for (int u = 0; u < CUDA_TOP_K_MASK_FILL_UNROLL; ++u) {
            const int64_t idx = base + int64_t(u) * CUDA_TOP_K_MASK_FILL_BLOCK;
            if (idx < n_vec) {
                ((int4 *) dst_row)[idx] = fill4;
            }
        }
    } else {
        const int64_t base = int64_t(blockIdx.x) * CUDA_TOP_K_MASK_FILL_BLOCK * 8 + threadIdx.x;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int64_t idx = base + int64_t(u) * CUDA_TOP_K_MASK_FILL_BLOCK;
            if (idx < n_kv) {
                dst_row[idx] = ninf;
            }
        }
    }
}

template <typename T>
static __global__ void top_k_mask_scatter_kernel(
        const T * mask, const int32_t * top_k, const float * score, const int32_t * blocks, const int32_t * extra, T * dst,
        const int64_t n_kv, const int64_t ne1, const int64_t ne2,
        const int64_t m1, const int64_t m2, const int64_t m3,
        const int64_t n_top, const int64_t n_pick, const int64_t n_blk, const int64_t n_extra,
        const int64_t sm1, const int64_t sm2, const int64_t sm3,
        const int64_t sd1, const int64_t sd2, const int64_t sd3,
        const int64_t sk0, const int64_t sk1, const int64_t sk2, const int64_t sk3,
        const int64_t ss0, const int64_t ss1, const int64_t ss2, const int64_t ss3,
        const int64_t sb0, const int64_t sb1,
        const int64_t se0, const int64_t se1, const int64_t se2, const int64_t se3) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_top + n_extra) {
        return;
    }

    const int64_t ir = blockIdx.y;
    const int64_t i1 = ir % ne1;
    const int64_t i2 = (ir / ne1) % ne2;
    const int64_t i3 = ir / (ne1*ne2);

    const T       * mask_row  = mask  + (i1 % m1)*sm1 + (i2 % m2)*sm2 + (i3 % m3)*sm3;
    T             * dst_row   = dst   + i1*sd1 + i2*sd2 + i3*sd3;
    const int32_t * top_k_row = top_k + i1*sk1 + i2*sk2 + i3*sk3;

    if (i >= n_top) {
        const int32_t c = extra[(i - n_top)*se0 + i1*se1 + i2*se2 + i3*se3];
        if (c >= 0 && c < n_kv) {
            dst_row[c] = mask_row[c];
        }
        return;
    }

    const int32_t p = top_k_row[i*sk0];
    if (p < 0 || p >= n_pick) {
        return;
    }
    if (score && !(score[p*ss0 + i1*ss1 + i2*ss2 + i3*ss3] > -INFINITY)) {
        return;
    }
    if (!blocks) {
        if (p < n_kv) {
            dst_row[p] = mask_row[p];
        }
        return;
    }
    for (int64_t k = 0; k < n_blk; ++k) {
        const int32_t c = blocks[k*sb0 + p*sb1];
        if (c >= 0 && c < n_kv) {
            dst_row[c] = mask_row[c];
        }
    }
}

// one block per row: fill the row with -inf, then copy the mask cells of the live picks and the extra cells
template <typename T>
static __global__ void top_k_mask_kernel(
        const T * mask, const int32_t * top_k, const float * score, const int32_t * blocks, const int32_t * extra, T * dst,
        const int64_t n_kv, const int64_t ne1, const int64_t ne2,
        const int64_t m1, const int64_t m2, const int64_t m3,
        const int64_t n_top, const int64_t n_pick, const int64_t n_blk, const int64_t n_extra,
        const int64_t sm1, const int64_t sm2, const int64_t sm3,
        const int64_t sd1, const int64_t sd2, const int64_t sd3,
        const int64_t sk0, const int64_t sk1, const int64_t sk2, const int64_t sk3,
        const int64_t ss0, const int64_t ss1, const int64_t ss2, const int64_t ss3,
        const int64_t sb0, const int64_t sb1,
        const int64_t se0, const int64_t se1, const int64_t se2, const int64_t se3,
        const bool vec) {
    ggml_cuda_pdl_lc();

    const int64_t ir = blockIdx.x;
    const int64_t i1 = ir % ne1;
    const int64_t i2 = (ir / ne1) % ne2;
    const int64_t i3 = ir / (ne1*ne2);

    const T       * mask_row  = mask  + (i1 % m1)*sm1 + (i2 % m2)*sm2 + (i3 % m3)*sm3;
    T             * dst_row   = dst   + i1*sd1 + i2*sd2 + i3*sd3;
    const int32_t * top_k_row = top_k + i1*sk1 + i2*sk2 + i3*sk3;

    ggml_cuda_pdl_sync();

    const T ninf = ggml_cuda_cast<T>(-INFINITY);
    if (vec) {
        constexpr int nv = sizeof(int4)/sizeof(T);
        T fill[nv];
#pragma unroll
        for (int j = 0; j < nv; ++j) {
            fill[j] = ninf;
        }
        const int4 fill4 = *(const int4 *) fill;
        for (int64_t i = threadIdx.x; i < n_kv/nv; i += blockDim.x) {
            ((int4 *) dst_row)[i] = fill4;
        }
    } else {
        for (int64_t i = threadIdx.x; i < n_kv; i += blockDim.x) {
            dst_row[i] = ninf;
        }
    }

    __syncthreads();

    // one thread per pick or extra cell; cells kept twice get the same value
    for (int64_t i = threadIdx.x; i < n_top + n_extra; i += blockDim.x) {
        if (i >= n_top) {
            const int32_t c = extra[(i - n_top)*se0 + i1*se1 + i2*se2 + i3*se3];
            if (c >= 0 && c < n_kv) {
                dst_row[c] = mask_row[c];
            }
            continue;
        }

        const int32_t p = top_k_row[i*sk0];
        if (p < 0 || p >= n_pick) {
            continue;
        }
        if (score && !(score[p*ss0 + i1*ss1 + i2*ss2 + i3*ss3] > -INFINITY)) {
            continue;
        }
        if (!blocks) {
            if (p < n_kv) {
                dst_row[p] = mask_row[p];
            }
            continue;
        }
        for (int64_t k = 0; k < n_blk; ++k) {
            const int32_t c = blocks[k*sb0 + p*sb1];
            if (c >= 0 && c < n_kv) {
                dst_row[c] = mask_row[c];
            }
        }
    }
}

template <typename T>
static void top_k_mask_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * mask   = dst->src[0];
    const ggml_tensor * top_k  = dst->src[1];
    const ggml_tensor * score  = dst->src[2];
    const ggml_tensor * blocks = dst->src[3];
    const ggml_tensor * extra  = dst->src[4];

    const int64_t n_kv = mask->ne[0];

    GGML_ASSERT(dst->nb[0] == sizeof(T) && mask->nb[0] == sizeof(T));
    GGML_ASSERT(dst->nb[1] % sizeof(T) == 0 && mask->nb[1] % sizeof(T) == 0);

    // 16-byte stores need every dst row aligned
    const bool vec = (n_kv*sizeof(T)) % sizeof(int4) == 0 &&
        dst->nb[1] % sizeof(int4) == 0 && dst->nb[2] % sizeof(int4) == 0 && dst->nb[3] % sizeof(int4) == 0 &&
        (uintptr_t) dst->data % sizeof(int4) == 0;

    const int64_t n_pick = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;

    const size_t si = sizeof(int32_t);
    const size_t sf = sizeof(float);

    const int64_t nrows = ggml_nrows(dst);
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (nv_opt_fa() && (nv_is_130(cc) || nv_is_134(cc) || nv_is_168(cc)) && nrows > 0 && nrows < 32 && n_kv >= 16384) {
        constexpr int nv = sizeof(int4)/sizeof(T);
        const int64_t fill_items = vec ? (n_kv / nv) : n_kv;
        const int64_t fill_per_block = vec
            ? int64_t(CUDA_TOP_K_MASK_FILL_BLOCK) * CUDA_TOP_K_MASK_FILL_UNROLL
            : int64_t(CUDA_TOP_K_MASK_FILL_BLOCK) * 8;
        const dim3 fill_block(CUDA_TOP_K_MASK_FILL_BLOCK, 1, 1);
        const dim3 fill_grid((fill_items + fill_per_block - 1) / fill_per_block, nrows, 1);
        top_k_mask_fill_kernel<T><<<fill_grid, fill_block, 0, ctx.stream()>>>(
            (T *) dst->data, n_kv, dst->ne[1], dst->ne[2],
            dst->nb[1]/sizeof(T), dst->nb[2]/sizeof(T), dst->nb[3]/sizeof(T), vec);

        const int64_t n_top   = top_k->ne[0];
        const int64_t n_extra = extra ? extra->ne[0] : 0;
        const int64_t n_scatter = n_top + n_extra;
        if (n_scatter > 0) {
            const dim3 scatter_block(CUDA_TOP_K_MASK_FILL_BLOCK, 1, 1);
            const dim3 scatter_grid((n_scatter + CUDA_TOP_K_MASK_FILL_BLOCK - 1) / CUDA_TOP_K_MASK_FILL_BLOCK, nrows, 1);
            top_k_mask_scatter_kernel<T><<<scatter_grid, scatter_block, 0, ctx.stream()>>>(
                (const T *) mask->data, (const int32_t *) top_k->data,
                score  ? (const float   *) score->data  : nullptr,
                blocks ? (const int32_t *) blocks->data : nullptr,
                extra  ? (const int32_t *) extra->data  : nullptr,
                (T *) dst->data,
                n_kv, dst->ne[1], dst->ne[2],
                mask->ne[1], mask->ne[2], mask->ne[3],
                n_top, n_pick, blocks ? blocks->ne[0] : 1, n_extra,
                mask->nb[1]/sizeof(T), mask->nb[2]/sizeof(T), mask->nb[3]/sizeof(T),
                dst->nb[1]/sizeof(T),  dst->nb[2]/sizeof(T),  dst->nb[3]/sizeof(T),
                top_k->nb[0]/si, top_k->nb[1]/si, top_k->nb[2]/si, top_k->nb[3]/si,
                score  ? score->nb[0]/sf  : 0, score ? score->nb[1]/sf : 0, score ? score->nb[2]/sf : 0, score ? score->nb[3]/sf : 0,
                blocks ? blocks->nb[0]/si : 0, blocks ? blocks->nb[1]/si : 0,
                extra  ? extra->nb[0]/si  : 0, extra ? extra->nb[1]/si : 0, extra ? extra->nb[2]/si : 0, extra ? extra->nb[3]/si : 0);
        }
        return;
    }

    const dim3 block_dims(CUDA_TOP_K_MASK_BLOCK_SIZE, 1, 1);
    const dim3 grid_dims(nrows, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(top_k_mask_kernel<T>, launch_params,
            (const T *) mask->data, (const int32_t *) top_k->data,
            score  ? (const float   *) score->data  : nullptr,
            blocks ? (const int32_t *) blocks->data : nullptr,
            extra  ? (const int32_t *) extra->data  : nullptr,
            (T *) dst->data,
            n_kv, dst->ne[1], dst->ne[2],
            mask->ne[1], mask->ne[2], mask->ne[3],
            top_k->ne[0], n_pick, blocks ? blocks->ne[0] : 1, extra ? extra->ne[0] : 0,
            mask->nb[1]/sizeof(T), mask->nb[2]/sizeof(T), mask->nb[3]/sizeof(T),
            dst->nb[1]/sizeof(T),  dst->nb[2]/sizeof(T),  dst->nb[3]/sizeof(T),
            top_k->nb[0]/si, top_k->nb[1]/si, top_k->nb[2]/si, top_k->nb[3]/si,
            score  ? score->nb[0]/sf  : 0, score ? score->nb[1]/sf : 0, score ? score->nb[2]/sf : 0, score ? score->nb[3]/sf : 0,
            blocks ? blocks->nb[0]/si : 0, blocks ? blocks->nb[1]/si : 0,
            extra  ? extra->nb[0]/si  : 0, extra ? extra->nb[1]/si : 0, extra ? extra->nb[2]/si : 0, extra ? extra->nb[3]/si : 0,
            vec);
}

// I32 mode: compact valid selected KV row indices in KV_max layout:
//   rows at dst[list * n_sel .. list * n_sel + cnt - 1] (padded with 0 for to_fp16_rows safety),
//   count at dst[nrows * n_sel + list].
static __global__ void top_k_sel_idx_kernel(
        const int32_t * __restrict__ top_k,
        const float   * __restrict__ score,
        const int32_t * __restrict__ blocks,
        const int32_t * __restrict__ extra,
        int32_t       * __restrict__ dst,
        const int32_t n_kv, const int64_t n_sel, const int64_t nrows,
        const int64_t ne1, const int64_t ne2,
        const int64_t n_top, const int64_t n_pick, const int64_t n_blk, const int64_t n_extra,
        const int64_t sk0, const int64_t sk1, const int64_t sk2, const int64_t sk3,
        const int64_t ss0, const int64_t ss1, const int64_t ss2, const int64_t ss3,
        const int64_t sb0, const int64_t sb1,
        const int64_t se0, const int64_t se1, const int64_t se2, const int64_t se3) {
    const int64_t ir = blockIdx.x;
    const int64_t i1 = ir % ne1;
    const int64_t i2 = (ir / ne1) % ne2;
    const int64_t i3 = ir / (ne1*ne2);

    int32_t       * dst_row   = dst   + ir*n_sel;
    const int32_t * top_k_row = top_k + i1*sk1 + i2*sk2 + i3*sk3;

    __shared__ int cnt;
    if (threadIdx.x == 0) {
        cnt = 0;
    }
    __syncthreads();

    for (int64_t i = threadIdx.x; i < n_top + n_extra; i += blockDim.x) {
        if (i >= n_top) {
            const int32_t c = extra[(i - n_top)*se0 + i1*se1 + i2*se2 + i3*se3];
            if (c >= 0 && c < n_kv) {
                const int pos = atomicAdd(&cnt, 1);
                if (pos < n_sel) {
                    dst_row[pos] = c;
                }
            }
            continue;
        }
        const int32_t p = top_k_row[i*sk0];
        if (p < 0 || p >= n_pick) {
            continue;
        }
        if (score && !(score[p*ss0 + i1*ss1 + i2*ss2 + i3*ss3] > -INFINITY)) {
            continue;
        }
        if (!blocks) {
            if (p < n_kv) {
                const int pos = atomicAdd(&cnt, 1);
                if (pos < n_sel) {
                    dst_row[pos] = p;
                }
            }
            continue;
        }
        if (n_blk <= 8) {
            int vn = 0;
            for (int64_t k = 0; k < n_blk; ++k) {
                const int32_t c = blocks[k*sb0 + p*sb1];
                vn += (c >= 0 && c < n_kv);
            }
            if (vn > 0) {
                int pos = atomicAdd(&cnt, vn);
                for (int64_t k = 0; k < n_blk; ++k) {
                    const int32_t c = blocks[k*sb0 + p*sb1];
                    if (c >= 0 && c < n_kv) {
                        if (pos < n_sel) {
                            dst_row[pos] = c;
                        }
                        ++pos;
                    }
                }
            }
        } else {
            for (int64_t k = 0; k < n_blk; ++k) {
                const int32_t c = blocks[k*sb0 + p*sb1];
                if (c >= 0 && c < n_kv) {
                    const int pos = atomicAdd(&cnt, 1);
                    if (pos < n_sel) {
                        dst_row[pos] = c;
                    }
                }
            }
        }
    }
    __syncthreads();
    const int final_cnt = cnt < n_sel ? cnt : (int) n_sel;
    for (int64_t j = final_cnt + threadIdx.x; j < n_sel; j += blockDim.x) {
        dst_row[j] = 0;
    }
    if (threadIdx.x == 0) {
        dst[nrows*n_sel + ir] = final_cnt;
    }
}

// Warp-scan compaction for I32 mode: eliminates single-address shared atomicAdd contention
// and uses 128-bit int4 loads when n_blk == 4 contiguous (Qwen4 kpool=4).
template<int BS, bool BLK4_CONTIG>
static __global__ __launch_bounds__(BS) void top_k_sel_idx_wscan_kernel(
        const int32_t * __restrict__ top_k,
        const float   * __restrict__ score,
        const int32_t * __restrict__ blocks,
        const int32_t * __restrict__ extra,
        int32_t       * __restrict__ dst,
        const int32_t n_kv, const int64_t n_sel, const int64_t nrows,
        const int64_t ne1, const int64_t ne2,
        const int64_t n_top, const int64_t n_pick, const int64_t n_blk, const int64_t n_extra,
        const int64_t sk0, const int64_t sk1, const int64_t sk2, const int64_t sk3,
        const int64_t ss0, const int64_t ss1, const int64_t ss2, const int64_t ss3,
        const int64_t sb0, const int64_t sb1,
        const int64_t se0, const int64_t se1, const int64_t se2, const int64_t se3) {
    constexpr int NW = BS / 32;
    const int64_t ir = blockIdx.x;
    const int64_t i1 = ir % ne1;
    const int64_t i2 = (ir / ne1) % ne2;
    const int64_t i3 = ir / (ne1*ne2);

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    int32_t       * dst_row   = dst   + ir*n_sel;
    const int32_t * top_k_row = top_k + i1*sk1 + i2*sk2 + i3*sk3;
    const float   * score_row = score ? (score + i1*ss1 + i2*ss2 + i3*ss3) : nullptr;
    const int32_t * extra_row = extra ? (extra + i1*se1 + i2*se2 + i3*se3) : nullptr;

    __shared__ int s_warp[NW];

    const int64_t total = n_top + n_extra;
    int cur = 0;

    for (int64_t base = 0; base < total; base += BS) {
        const int64_t i = base + tid;
        int vn = 0;
        int32_t p = -1;
        int32_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;
        bool v0 = false, v1 = false, v2 = false, v3 = false;
        bool is_blk_gen = false;

        if (i < n_top) {
            p = top_k_row[i*sk0];
            if (p >= 0 && p < n_pick && (!score_row || score_row[p*ss0] > -INFINITY)) {
                if constexpr (BLK4_CONTIG) {
                    const int4 b = *reinterpret_cast<const int4 *>(blocks + p*sb1);
                    c0 = b.x; c1 = b.y; c2 = b.z; c3 = b.w;
                    v0 = (c0 >= 0 && c0 < n_kv);
                    v1 = (c1 >= 0 && c1 < n_kv);
                    v2 = (c2 >= 0 && c2 < n_kv);
                    v3 = (c3 >= 0 && c3 < n_kv);
                    vn = int(v0) + int(v1) + int(v2) + int(v3);
                } else if (!blocks) {
                    c0 = p;
                    v0 = (p < n_kv);
                    vn = int(v0);
                } else {
                    is_blk_gen = true;
                    for (int64_t k = 0; k < n_blk; ++k) {
                        const int32_t c = blocks[k*sb0 + p*sb1];
                        vn += (c >= 0 && c < n_kv);
                    }
                }
            }
        } else if (i < total) {
            c0 = extra_row[(i - n_top)*se0];
            v0 = (c0 >= 0 && c0 < n_kv);
            vn = int(v0);
        }

        int inc = vn;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int n = __shfl_up_sync(0xffffffffu, inc, off);
            if (lane >= off) {
                inc += n;
            }
        }
        if (lane == 31) {
            s_warp[warp] = inc;
        }
        __syncthreads();

        if (warp == 0) {
            int wv = (lane < NW) ? s_warp[lane] : 0;
            #pragma unroll
            for (int off = 1; off < NW; off <<= 1) {
                const int n = __shfl_up_sync(0xffffffffu, wv, off);
                if (lane >= off) {
                    wv += n;
                }
            }
            if (lane < NW) {
                s_warp[lane] = wv;
            }
        }
        __syncthreads();

        int pos = cur + (warp > 0 ? s_warp[warp - 1] : 0) + (inc - vn);
        if constexpr (BLK4_CONTIG) {
            if (v0) { if (pos < n_sel) dst_row[pos] = c0; ++pos; }
            if (v1) { if (pos < n_sel) dst_row[pos] = c1; ++pos; }
            if (v2) { if (pos < n_sel) dst_row[pos] = c2; ++pos; }
            if (v3) { if (pos < n_sel) dst_row[pos] = c3; }
        } else if (!is_blk_gen) {
            if (v0 && pos < n_sel) {
                dst_row[pos] = c0;
            }
        } else if (vn > 0) {
            for (int64_t k = 0; k < n_blk; ++k) {
                const int32_t c = blocks[k*sb0 + p*sb1];
                if (c >= 0 && c < n_kv) {
                    if (pos < n_sel) {
                        dst_row[pos] = c;
                    }
                    ++pos;
                }
            }
        }

        cur += s_warp[NW - 1];
        if (base + BS < total) {
            __syncthreads();
        }
    }

    const int final_cnt = cur < n_sel ? cur : (int) n_sel;
    for (int64_t j = final_cnt + tid; j < n_sel; j += BS) {
        dst_row[j] = 0;
    }
    if (tid == 0) {
        dst[nrows*n_sel + ir] = final_cnt;
    }
}

void ggml_cuda_op_top_k_mask(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    switch (dst->type) {
        case GGML_TYPE_F16:
            top_k_mask_cuda<half>(ctx, dst);
            break;
        case GGML_TYPE_F32:
            top_k_mask_cuda<float>(ctx, dst);
            break;
        case GGML_TYPE_I32: {
            const ggml_tensor * top_k  = dst->src[1];
            const ggml_tensor * score  = dst->src[2];
            const ggml_tensor * blocks = dst->src[3];
            const ggml_tensor * extra  = dst->src[4];
            const int32_t n_kv  = ggml_get_op_params_i32(dst, 0);
            const int64_t n_sel = dst->ne[0] - 1;
            const int64_t n_pick = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;
            const int64_t n_blk  = blocks ? blocks->ne[0] : 1;
            const int64_t n_extra = extra ? extra->ne[0] : 0;
            const size_t si = sizeof(int32_t);
            const size_t sf = sizeof(float);
            GGML_ASSERT(n_sel >= 0 && dst->nb[0] == si && ggml_is_contiguous(dst));
            const int64_t nrows = ggml_nrows(dst);
            const int64_t sk0 = top_k->nb[0]/si, sk1 = top_k->nb[1]/si, sk2 = top_k->nb[2]/si, sk3 = top_k->nb[3]/si;
            const int64_t ss0 = score  ? score->nb[0]/sf  : 0, ss1 = score  ? score->nb[1]/sf  : 0, ss2 = score  ? score->nb[2]/sf  : 0, ss3 = score  ? score->nb[3]/sf  : 0;
            const int64_t sb0 = blocks ? blocks->nb[0]/si : 0, sb1 = blocks ? blocks->nb[1]/si : 0;
            const int64_t se0 = extra  ? extra->nb[0]/si  : 0, se1 = extra  ? extra->nb[1]/si  : 0, se2 = extra  ? extra->nb[2]/si  : 0, se3 = extra  ? extra->nb[3]/si  : 0;
            const bool blk4_contig = blocks && n_blk == 4 && sb0 == 1 && (sb1 & 3) == 0 &&
                (((uintptr_t) blocks->data) & 15) == 0;
            if (blk4_contig) {
                if (top_k->ne[0] + n_extra > 512) {
                    top_k_sel_idx_wscan_kernel<1024, true><<<dim3(nrows, 1, 1), dim3(1024, 1, 1), 0, ctx.stream()>>>(
                        (const int32_t *) top_k->data,
                        score  ? (const float   *) score->data  : nullptr,
                        (const int32_t *) blocks->data,
                        extra  ? (const int32_t *) extra->data  : nullptr,
                        (int32_t *) dst->data,
                        n_kv, n_sel, nrows, dst->ne[1], dst->ne[2],
                        top_k->ne[0], n_pick, n_blk, n_extra,
                        sk0, sk1, sk2, sk3, ss0, ss1, ss2, ss3, sb0, sb1, se0, se1, se2, se3);
                } else {
                    top_k_sel_idx_wscan_kernel<512, true><<<dim3(nrows, 1, 1), dim3(512, 1, 1), 0, ctx.stream()>>>(
                        (const int32_t *) top_k->data,
                        score  ? (const float   *) score->data  : nullptr,
                        (const int32_t *) blocks->data,
                        extra  ? (const int32_t *) extra->data  : nullptr,
                        (int32_t *) dst->data,
                        n_kv, n_sel, nrows, dst->ne[1], dst->ne[2],
                        top_k->ne[0], n_pick, n_blk, n_extra,
                        sk0, sk1, sk2, sk3, ss0, ss1, ss2, ss3, sb0, sb1, se0, se1, se2, se3);
                }
            } else if (n_blk <= 8) {
                top_k_sel_idx_wscan_kernel<512, false><<<dim3(nrows, 1, 1), dim3(512, 1, 1), 0, ctx.stream()>>>(
                    (const int32_t *) top_k->data,
                    score  ? (const float   *) score->data  : nullptr,
                    blocks ? (const int32_t *) blocks->data : nullptr,
                    extra  ? (const int32_t *) extra->data  : nullptr,
                    (int32_t *) dst->data,
                    n_kv, n_sel, nrows, dst->ne[1], dst->ne[2],
                    top_k->ne[0], n_pick, n_blk, n_extra,
                    sk0, sk1, sk2, sk3, ss0, ss1, ss2, ss3, sb0, sb1, se0, se1, se2, se3);
            } else {
                top_k_sel_idx_kernel<<<dim3(nrows, 1, 1), dim3(128, 1, 1), 0, ctx.stream()>>>(
                    (const int32_t *) top_k->data,
                    score  ? (const float   *) score->data  : nullptr,
                    blocks ? (const int32_t *) blocks->data : nullptr,
                    extra  ? (const int32_t *) extra->data  : nullptr,
                    (int32_t *) dst->data,
                    n_kv, n_sel, nrows, dst->ne[1], dst->ne[2],
                    top_k->ne[0], n_pick, n_blk, n_extra,
                    sk0, sk1, sk2, sk3, ss0, ss1, ss2, ss3, sb0, sb1, se0, se1, se2, se3);
            }
        } break;
        default:
            GGML_ABORT("unsupported type");
    }
}

// one thread per list entry, blockIdx.x is the row: the cell of a live pick or an extra cell, else -1
// the picks are listed in pick order, as in the grouped kernel: the order of top_k is unspecified and the list order
// is the order of the attention sums
template <typename T>
static __global__ void top_k_rows_kernel(
        const int32_t * top_k, const float * score, const int32_t * blocks, const int32_t * extra, T * dst,
        const int64_t n_res, const int64_t ne1, const int64_t ne2, const int32_t n_kv,
        const int64_t n_top, const int64_t n_pick, const int64_t n_blk, const int64_t n_extra,
        const int64_t sd1, const int64_t sd2, const int64_t sd3,
        const int64_t sk0, const int64_t sk1, const int64_t sk2, const int64_t sk3,
        const int64_t ss0, const int64_t ss1, const int64_t ss2, const int64_t ss3,
        const int64_t sb0, const int64_t sb1,
        const int64_t se0, const int64_t se1, const int64_t se2, const int64_t se3) {
    ggml_cuda_pdl_lc();

    const int64_t ir = blockIdx.x;
    const int64_t i1 = ir % ne1;
    const int64_t i2 = (ir / ne1) % ne2;
    const int64_t i3 = ir / (ne1*ne2);

    T             * dst_row   = dst   + i1*sd1 + i2*sd2 + i3*sd3;
    const int32_t * top_k_row = top_k + i1*sk1 + i2*sk2 + i3*sk3;

    ggml_cuda_pdl_sync();

    // the picks of the row, to rank each pick among them
    extern __shared__ int32_t picks[];
    for (int64_t j = threadIdx.x; j < n_top; j += blockDim.x) {
        picks[j] = top_k_row[j*sk0];
    }
    __syncthreads();

    const int64_t e = int64_t(blockIdx.y)*blockDim.x + threadIdx.x;
    if (e < n_res) {
        int32_t c = -1;
        int64_t d = e;
        if (e < n_top*n_blk) {
            const int64_t k = e / n_blk;
            const int32_t p = picks[k];
            int64_t r = 0;
            for (int64_t j = 0; j < n_top; ++j) {
                r += picks[j] < p || (picks[j] == p && j < k);
            }
            d = r*n_blk + e % n_blk;
            bool live = p >= 0 && p < n_pick;
            if (live && score) {
                live = score[p*ss0 + i1*ss1 + i2*ss2 + i3*ss3] > -INFINITY;
            }
            if (live) {
                c = blocks ? blocks[(e % n_blk)*sb0 + p*sb1] : p;
            }
        } else if (e < n_top*n_blk + n_extra) {
            c = extra[(e - n_top*n_blk)*se0 + i1*se1 + i2*se2 + i3*se3];
        }
        if (c < 0 || c >= n_kv) {
            c = -1;
        }

        if constexpr (std::is_same_v<T, int32_t>) {
            dst_row[d] = c;
        } else {
            dst_row[d] = ggml_cuda_cast<T>(c >= 0 ? 0.0f : -INFINITY);
        }
    }
}

// one block per group of n_group rows: mark the rows in which each pick is live, then list the marked picks in pick order
// the rows past ne1 that complete the last group have no picks and no extra cells
template <typename T, int block_size>
static __global__ void top_k_rows_grouped_kernel(
        const int32_t * top_k, const float * score, const int32_t * blocks, const int32_t * extra, T * dst, uint32_t * rows_of_all,
        const int64_t n_res, const int64_t ne1, const int64_t n_grp1, const int64_t ne2, const int32_t n_kv, const int n_group,
        const int64_t n_top, const int64_t n_pick, const int64_t n_blk, const int64_t n_extra,
        const int64_t sd1, const int64_t sd2, const int64_t sd3,
        const int64_t sk0, const int64_t sk1, const int64_t sk2, const int64_t sk3,
        const int64_t ss0, const int64_t ss1, const int64_t ss2, const int64_t ss3,
        const int64_t sb0, const int64_t sb1,
        const int64_t se0, const int64_t se1, const int64_t se2, const int64_t se3) {
    ggml_cuda_pdl_lc();

    const int64_t ig = blockIdx.x;
    const int64_t g  = ig % n_grp1;
    const int64_t i2 = (ig / n_grp1) % ne2;
    const int64_t i3 = ig / (n_grp1*ne2);

    uint32_t * rows_of = rows_of_all + ig*n_pick;

    // the list stores the cell once, the mask stores each row's visibility of it
    auto emit = [&](const int64_t e, int32_t c, const uint32_t rows) {
        c = c >= 0 && c < n_kv ? c : -1;
        if constexpr (std::is_same_v<T, int32_t>) {
            dst[g*sd1 + i2*sd2 + i3*sd3 + e] = c;
        } else {
            for (int j = 0; j < n_group; ++j) {
                dst[(g*n_group + j)*sd1 + i2*sd2 + i3*sd3 + e] = ggml_cuda_cast<T>(c >= 0 && ((rows >> j) & 1) ? 0.0f : -INFINITY);
            }
        }
    };

    ggml_cuda_pdl_sync();

    for (int64_t p = threadIdx.x; p < n_pick; p += block_size) {
        rows_of[p] = 0;
    }
    __syncthreads();

    for (int64_t k = threadIdx.x; k < n_group*n_top; k += block_size) {
        const int     j  = k / n_top;
        const int64_t i1 = g*n_group + j;
        if (i1 >= ne1) {
            break;
        }
        const int32_t p  = top_k[(k % n_top)*sk0 + i1*sk1 + i2*sk2 + i3*sk3];
        if (p < 0 || p >= n_pick) {
            continue;
        }
        if (score && !(score[p*ss0 + i1*ss1 + i2*ss2 + i3*ss3] > -INFINITY)) {
            continue;
        }
        atomicOr(rows_of + p, 1u << j);
    }
    __syncthreads();

    // compact the marked picks: block-wide exclusive count per chunk of block_size picks
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int n_warps   = block_size / warp_size;
    __shared__ int warp_count[n_warps];
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;

    int64_t n_listed = 0;
    for (int64_t p0 = 0; p0 < n_pick; p0 += block_size) {
        const int64_t  p    = p0 + threadIdx.x;
        const uint32_t rows = p < n_pick ? rows_of[p] : 0;

        const ggml_cuda_thread_mask_t ballot = ggml_cuda_ballot(rows != 0);
        if (lane == 0) {
            warp_count[warp] = ggml_cuda_popc(ballot);
        }
        __syncthreads();
        int before = 0;
        int total  = 0;
        for (int w = 0; w < n_warps; ++w) {
            before += w < warp ? warp_count[w] : 0;
            total  += warp_count[w];
        }
        __syncthreads();

        if (rows != 0) {
            const int64_t e0 = (n_listed + before + ggml_cuda_popc(ballot & (((ggml_cuda_thread_mask_t) 1 << lane) - 1)))*n_blk;
            for (int64_t i = 0; i < n_blk; ++i) {
                emit(e0 + i, blocks ? blocks[i*sb0 + p*sb1] : (int32_t) p, rows);
            }
        }
        n_listed += total;
    }

    // each row's own extra cells, then the padding
    const int64_t e_extra = n_listed*n_blk;
    for (int64_t k = threadIdx.x; k < n_group*n_extra; k += block_size) {
        const int     j  = k / n_extra;
        const int64_t i1 = g*n_group + j;
        emit(e_extra + k, i1 < ne1 ? extra[(k % n_extra)*se0 + i1*se1 + i2*se2 + i3*se3] : -1, 1u << j);
    }
    for (int64_t e = e_extra + n_group*n_extra + threadIdx.x; e < n_res; e += block_size) {
        emit(e, -1, 0);
    }
}

template <typename T>
static void top_k_rows_grouped_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * top_k  = dst->src[0];
    const ggml_tensor * score  = dst->src[1];
    const ggml_tensor * blocks = dst->src[2];
    const ggml_tensor * extra  = dst->src[3];

    const int32_t n_kv    = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 0);
    const int     n_group = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 1);
    const int64_t n_res   = dst->ne[0];
    const int64_t n_pick  = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;
    const int64_t n_grp1  = (top_k->ne[1] + n_group - 1)/n_group;
    const int64_t n_groups = n_grp1*top_k->ne[2]*top_k->ne[3];

    GGML_ASSERT(dst->nb[0] == sizeof(T));
    GGML_ASSERT(n_groups <= INT_MAX);

    ggml_cuda_pool_alloc<uint32_t> rows_of(ctx.pool(), n_groups*n_pick);

    const size_t si = sizeof(int32_t);
    const size_t sf = sizeof(float);

    const dim3 block_dims(CUDA_TOP_K_MASK_BLOCK_SIZE, 1, 1);
    const dim3 grid_dims(n_groups, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(top_k_rows_grouped_kernel<T, CUDA_TOP_K_MASK_BLOCK_SIZE>, launch_params,
            (const int32_t *) top_k->data,
            score  ? (const float   *) score->data  : nullptr,
            blocks ? (const int32_t *) blocks->data : nullptr,
            extra  ? (const int32_t *) extra->data  : nullptr,
            (T *) dst->data, rows_of.get(),
            n_res, top_k->ne[1], n_grp1, top_k->ne[2], n_kv, n_group,
            top_k->ne[0], n_pick, blocks ? blocks->ne[0] : 1, extra ? extra->ne[0] : 0,
            dst->nb[1]/sizeof(T), dst->nb[2]/sizeof(T), dst->nb[3]/sizeof(T),
            top_k->nb[0]/si, top_k->nb[1]/si, top_k->nb[2]/si, top_k->nb[3]/si,
            score  ? score->nb[0]/sf  : 0, score ? score->nb[1]/sf : 0, score ? score->nb[2]/sf : 0, score ? score->nb[3]/sf : 0,
            blocks ? blocks->nb[0]/si : 0, blocks ? blocks->nb[1]/si : 0,
            extra  ? extra->nb[0]/si  : 0, extra ? extra->nb[1]/si : 0, extra ? extra->nb[2]/si : 0, extra ? extra->nb[3]/si : 0);
}

template <typename T>
static void top_k_rows_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * top_k  = dst->src[0];
    const ggml_tensor * score  = dst->src[1];
    const ggml_tensor * blocks = dst->src[2];
    const ggml_tensor * extra  = dst->src[3];

    if (ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 1) > 1) {
        top_k_rows_grouped_cuda<T>(ctx, dst);
        return;
    }

    const int32_t n_kv  = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 0);
    const int64_t n_res = dst->ne[0];

    GGML_ASSERT(dst->nb[0] == sizeof(T));

    const int64_t n_pick = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;

    const size_t si = sizeof(int32_t);
    const size_t sf = sizeof(float);

    const int block_size = 256;

    GGML_ASSERT((n_res + block_size - 1)/block_size <= 65535);
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims(ggml_nrows(dst), (n_res + block_size - 1)/block_size, 1);
    const size_t smem = top_k->ne[0]*sizeof(int32_t);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, smem, ctx.stream());

    ggml_cuda_kernel_launch(top_k_rows_kernel<T>, launch_params,
            (const int32_t *) top_k->data,
            score  ? (const float   *) score->data  : nullptr,
            blocks ? (const int32_t *) blocks->data : nullptr,
            extra  ? (const int32_t *) extra->data  : nullptr,
            (T *) dst->data,
            n_res, dst->ne[1], dst->ne[2], n_kv,
            top_k->ne[0], n_pick, blocks ? blocks->ne[0] : 1, extra ? extra->ne[0] : 0,
            dst->nb[1]/sizeof(T), dst->nb[2]/sizeof(T), dst->nb[3]/sizeof(T),
            top_k->nb[0]/si, top_k->nb[1]/si, top_k->nb[2]/si, top_k->nb[3]/si,
            score  ? score->nb[0]/sf  : 0, score ? score->nb[1]/sf : 0, score ? score->nb[2]/sf : 0, score ? score->nb[3]/sf : 0,
            blocks ? blocks->nb[0]/si : 0, blocks ? blocks->nb[1]/si : 0,
            extra  ? extra->nb[0]/si  : 0, extra ? extra->nb[1]/si : 0, extra ? extra->nb[2]/si : 0, extra ? extra->nb[3]/si : 0);
}

void ggml_cuda_op_top_k_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    switch (dst->type) {
        case GGML_TYPE_I32:
            top_k_rows_cuda<int32_t>(ctx, dst);
            break;
        case GGML_TYPE_F16:
            top_k_rows_cuda<half>(ctx, dst);
            break;
        case GGML_TYPE_F32:
            top_k_rows_cuda<float>(ctx, dst);
            break;
        default:
            GGML_ABORT("unsupported type");
    }
}
