#include "argsort.cuh"
#include "top-k.cuh"

// Adjusted implementation thresholds from #28547, can be overridden at build time
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
// not measured on HIP/MUSA, keep the old split
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 1024
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 512
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC

#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT
#    define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT 4096
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT

// bitonic up to this width while nrows fits in one wave of SMs, 0 disables
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 0
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 1024
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS

#ifdef GGML_CUDA_USE_CUB
#    include <cub/cub.cuh>
// DeviceTopK has a race condition before CCCL 3.4.3.
// https://github.com/NVIDIA/cccl/pull/10627
#    if (CCCL_MAJOR_VERSION > 3 || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION > 4) || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION == 4 && CCCL_PATCH_VERSION >= 3))
#        define CUB_TOP_K_AVAILABLE
#        include <cuda/iterator>
using namespace cub;
#    endif  // CCCL >= 3.4.3
#endif      // GGML_CUDA_USE_CUB

// max rows for the per-row DeviceTopK / CUB argsort path before switching to radix / bitonic
#ifndef GGML_CUDA_TOP_K_NROWS_THRESHOLD
#    ifdef CUB_TOP_K_AVAILABLE
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 2
#    else
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 1
#    endif
#endif // GGML_CUDA_TOP_K_NROWS_THRESHOLD

#ifdef CUB_TOP_K_AVAILABLE

static void top_k_cub(ggml_cuda_pool & pool,
                      const float *    src,
                      int *            dst,
                      const int        ncols,
                      const int        k,
                      cudaStream_t     stream) {
    auto requirements = cuda::execution::require(cuda::execution::determinism::not_guaranteed,
                                                 cuda::execution::output_ordering::unsorted);
    auto stream_env   = cuda::stream_ref{ stream };
    auto env          = cuda::std::execution::env{ stream_env, requirements };

    auto indexes_in = cuda::make_counting_iterator(0);

    size_t temp_storage_bytes = 0;
    CUDA_CHECK(DeviceTopK::MaxPairs(nullptr, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst, ncols, k,
                         env));

    ggml_cuda_pool_alloc<uint8_t> temp_storage_alloc(pool, temp_storage_bytes);
    void *                        d_temp_storage = temp_storage_alloc.get();

    CUDA_CHECK(DeviceTopK::MaxPairs(d_temp_storage, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst,
                         ncols, k, env));
}

#endif                            // CUB_TOP_K_AVAILABLE

static int next_power_of_2(int x) {
    int n = 1;
    while (n < x) {
        n *= 2;
    }
    return n;
}

static __device__ __forceinline__ uint32_t top_k_float_to_ordered(float value) {
    const uint32_t bits = __float_as_uint(value);
    const uint32_t mask = (uint32_t) (-(int32_t) (bits >> 31)) | 0x80000000U;
    return bits ^ mask;
}

// one state per cache line, so the gather atomics of different rows do not compete
struct alignas(128) top_k_radix_state {
    uint32_t prefix;
    uint32_t prefix_mask;
    int rank;
    int greater_count;
};

static __global__ void top_k_radix_init(top_k_radix_state * states, int nrows, int k) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < nrows) {
        states[row] = {0, 0, k, 0};
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_histogram(
        const float * __restrict__ src,
        const top_k_radix_state * __restrict__ states,
        int * __restrict__ block_histograms,
        int ncols,
        int block_cols,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int tid = threadIdx.x;
    const float * row_src = src + (size_t) row * ncols;
    const int64_t col_begin = (int64_t) row_block * block_cols;
    const int64_t col_end   = min(col_begin + block_cols, (int64_t) ncols);
    __shared__ int histogram[NBINS];

    histogram[tid] = 0;
    __syncthreads();

    const top_k_radix_state state = states[row];
    for (int64_t col = col_begin + tid; col < col_end; col += BLOCK_SIZE) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if ((key & state.prefix_mask) == state.prefix) {
            atomicAdd(&histogram[(key >> shift) & (NBINS - 1)], 1);
        }
    }
    __syncthreads();

    const size_t histogram_offset =
        ((size_t) row * blocks_per_row + row_block) * NBINS;
    block_histograms[histogram_offset + tid] = histogram[tid];
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_select(
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
#if NV130
    static_assert(BLOCK_SIZE == 256 && NBINS == 256, "parallel scan expects 256 bins/threads");
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int b = NBINS - 1 - tid;
    const size_t base = (size_t) row * blocks_per_row * NBINS + b;

    int count = 0;
    for (int row_block = 0; row_block < blocks_per_row; ++row_block) {
        count += __ldg(&block_histograms[base + (size_t) row_block * NBINS]);
    }

    int inc = count;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int n = __shfl_up_sync(0xffffffffu, inc, off);
        if (lane >= off) {
            inc += n;
        }
    }
    __shared__ int s_warp[8];
    if (lane == 31) {
        s_warp[warp] = inc;
    }
    __syncthreads();
    if (warp == 0 && lane < 8) {
        int v = s_warp[lane];
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const int n = __shfl_up_sync(0xffu, v, off);
            if (lane >= off) {
                v += n;
            }
        }
        s_warp[lane] = v;
    }
    __syncthreads();

    const int tot_inc  = inc + (warp > 0 ? s_warp[warp - 1] : 0);
    const int tot_prev = tot_inc - count;
    top_k_radix_state state = states[row];
    if (tot_prev < state.rank && (tot_inc >= state.rank || b == 0)) {
        state.rank -= tot_prev;
        state.prefix |= (uint32_t) b << shift;
        state.prefix_mask |= (uint32_t) (NBINS - 1) << shift;
        states[row] = state;
    }
#else
    __shared__ int histogram[NBINS];

    int count = 0;
    for (int row_block = 0; row_block < blocks_per_row; ++row_block) {
        const size_t offset = ((size_t) row * blocks_per_row + row_block) * NBINS;
        count += block_histograms[offset + tid];
    }
    histogram[tid] = count;
    __syncthreads();

    if (tid == 0) {
        top_k_radix_state state = states[row];
        int bin = NBINS - 1;
        while (bin > 0 && histogram[bin] < state.rank) {
            state.rank -= histogram[bin--];
        }
        state.prefix |= (uint32_t) bin << shift;
        state.prefix_mask |= (uint32_t) (NBINS - 1) << shift;
        states[row] = state;
    }
#endif
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_gather(
        const float * __restrict__ src,
        int * __restrict__ dst,
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        int ncols,
        int block_cols,
        int k,
        int blocks_per_row) {
    constexpr int NBINS     = 1 << RADIX_BITS;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = BLOCK_SIZE / warp_size;
    __shared__ int warp_ties[nwarps];

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;
    const float * row_src = src + (size_t) row * ncols;
    int * row_dst = dst + (size_t) row * k;
    top_k_radix_state * state = &states[row];
    const uint32_t threshold = state->prefix;
    const int rank = state->rank;

    // each warp reads a contiguous part of the contiguous range of the block
    const int     warp_cols  = block_cols / nwarps;
    const int64_t warp_begin = (int64_t) row_block * block_cols + warp * warp_cols;
    const int64_t warp_end   = min(warp_begin + warp_cols, (int64_t) ncols);

    int nties = 0;
    for (int64_t col = warp_begin + lane; col < warp_end; col += warp_size) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if (key > threshold) {
            const int pos = atomicAdd(&state->greater_count, 1);
            row_dst[pos] = col;
        } else if (key == threshold) {
            nties++;
        }
    }

    // the ties fill the last rank slots in column order, the lowest columns win.
    // the histograms of the last pass count the ties of each block in the bin of the threshold.
    const int * block_ties = block_histograms + (size_t) row * blocks_per_row * NBINS + (threshold & (NBINS - 1));
    int pos = 0;
    for (int b = lane; b < row_block; b += warp_size) {
        pos += block_ties[b * NBINS];
    }
    pos = warp_reduce_sum<warp_size>(pos);
    if (pos >= rank || block_ties[row_block * NBINS] == 0) {
        return; // the same result in all threads of the block
    }

    nties = warp_reduce_sum<warp_size>(nties);
    if (lane == 0) {
        warp_ties[warp] = nties;
    }
    __syncthreads();
    for (int w = 0; w < warp; ++w) {
        pos += warp_ties[w];
    }

    // pos is the same in all lanes of the warp, so the lanes leave the loop together
    const int pos_end = min(pos + nties, rank);
    for (int64_t tile = warp_begin; tile < warp_end && pos < pos_end; tile += warp_size) {
        const int64_t col    = tile + lane;
        const bool    is_tie = col < warp_end && top_k_float_to_ordered(row_src[col]) == threshold;

        const ggml_cuda_thread_mask_t ties = ggml_cuda_ballot(is_tie);
        const int tie_pos = pos + ggml_cuda_popc(ties & (((ggml_cuda_thread_mask_t) 1 << lane) - 1));
        if (is_tie && tie_pos < pos_end) {
            row_dst[k - rank + tie_pos] = col;
        }
        pos += ggml_cuda_popc(ties);
    }
}

static inline bool nv_opt_topk_1cta() {
    static const bool v = nv_opt_global() && nv_env_enabled("NV_OPT_TOPK_1CTA");
    return v;
}

// Register-cached single-CTA 12/10/10 radix top-k for ncols <= ITEMS_PER_THR * 1024 (covers 64k pooled indexer).
// One coalesced global load, zero global re-reads across passes/gather, exact tie-breaking in column order.
// Inline blk4-contiguous I32 sel_idx epilogue fused at the tail of 1-CTA top_k_radix_1row_reg12_sm60
// and top_k_m12_fin_sm60 (eliminates the standalone top_k_sel_idx_wscan_kernel launch).
template <int BS>
static __device__ __forceinline__ void top_k_sel_idx_epilogue_blk4_sm60(
        int           * row_dst,
        const float   * __restrict__ score_row,
        const int32_t * __restrict__ blocks,
        const int32_t * __restrict__ extra_row,
        int32_t       * __restrict__ sel_dst,
        int           * __restrict__ s_warp,
        const int row, const int nrows,
        const int32_t n_kv, const int n_sel, const int n_top, const int n_pick,
        const int n_extra, const int sb1, const bool has_score) {
#if NV130
    constexpr int NW = BS / 32;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    int32_t * dst_row = sel_dst + (int64_t) row * n_sel;
    const int total = n_top + n_extra;
    int cur = 0;

    for (int base = 0; base < total; base += BS) {
        const int i = base + tid;
        int vn = 0;
        int32_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;
        bool v0 = false, v1 = false, v2 = false, v3 = false;

        if (i < n_top) {
            const int32_t p = *(volatile const int *) &row_dst[i];
            if (p >= 0 && p < n_pick && (!has_score || __ldg(&score_row[p]) > -INFINITY)) {
                const int4 b = __ldg(reinterpret_cast<const int4 *>(blocks + (int64_t) p * sb1));
                c0 = b.x; c1 = b.y; c2 = b.z; c3 = b.w;
                v0 = (c0 >= 0 && c0 < n_kv);
                v1 = (c1 >= 0 && c1 < n_kv);
                v2 = (c2 >= 0 && c2 < n_kv);
                v3 = (c3 >= 0 && c3 < n_kv);
                vn = int(v0) + int(v1) + int(v2) + int(v3);
            }
        } else if (i < total) {
            c0 = __ldg(&extra_row[i - n_top]);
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
        if (v0) { if (pos < n_sel) dst_row[pos] = c0; ++pos; }
        if (v1) { if (pos < n_sel) dst_row[pos] = c1; ++pos; }
        if (v2) { if (pos < n_sel) dst_row[pos] = c2; ++pos; }
        if (v3) { if (pos < n_sel) dst_row[pos] = c3; }

        cur += s_warp[NW - 1];
        if (base + BS < total) {
            __syncthreads();
        }
    }

    const int final_cnt = cur < n_sel ? cur : n_sel;
    for (int j = final_cnt + tid; j < n_sel; j += BS) {
        dst_row[j] = 0;
    }
    if (tid == 0) {
        sel_dst[(int64_t) nrows * n_sel + row] = final_cnt;
    }
#else
    GGML_UNUSED_VARS(row_dst, score_row, blocks, extra_row, sel_dst, s_warp, row, nrows, n_kv, n_sel, n_top, n_pick, n_extra, sb1, has_score);
#endif
}

template<int ITEMS_PER_THR, bool FUSE_SEL = false>
static __global__ __launch_bounds__(1024, 1) void top_k_radix_1row_reg12_sm60(
        const float   * __restrict__ src,
        int           * __restrict__ dst,
        int ncols,
        int k,
        const int32_t * __restrict__ blocks    = nullptr,
        const int32_t * __restrict__ extra     = nullptr,
        int32_t       * __restrict__ sel_dst   = nullptr,
        int nrows = 1, int32_t n_kv = 0, int n_sel = 0, int n_pick = 0,
        int n_extra = 0, int sb1 = 4, int se1 = 0, int extra_ne1 = 1, bool has_score = false) {
#if NV130
    constexpr int BS       = 1024;
    constexpr int NWARPS   = BS / 32;
    constexpr int MAX_BINS = 4096;
    constexpr uint32_t NEG_INF_KEY = 0x007FFFFFu; // top_k_float_to_ordered(-INFINITY)
    constexpr int NEG_INF_BIN      = NEG_INF_KEY >> 20; // 7

    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const unsigned lane_lt = (1u << lane) - 1u;

    const float * row_src = src + (size_t) row * ncols;
    int         * row_dst = dst + (size_t) row * k;

    __shared__ int      s_hist[MAX_BINS];
    __shared__ int      s_warp[32];
    __shared__ int      s_wties[NWARPS];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_pmask;
    __shared__ int      s_rank;
    __shared__ int      s_gcnt;
    __shared__ int      s_done;

    if (tid == 0) {
        s_prefix  = 0u;
        s_pmask   = 0u;
        s_rank    = k;
        s_gcnt    = 0;
        s_done    = 0;
    }

    uint32_t keys[ITEMS_PER_THR];
    #pragma unroll
    for (int i = 0; i < ITEMS_PER_THR; ++i) {
        const int col = i * BS + tid;
        keys[i] = (col < ncols) ? top_k_float_to_ordered(__ldg(&row_src[col])) : 0u;
    }

    constexpr int SHIFTS[3] = { 20, 10, 0 };
    constexpr int BITS[3]   = { 12, 10, 10 };

    #pragma unroll
    for (int pass = 0; pass < 3; ++pass) {
        const int shift   = SHIFTS[pass];
        const int nbins   = 1 << BITS[pass];
        const uint32_t bmask = (uint32_t) (nbins - 1);

        if (pass == 0) {
            s_hist[tid]        = 0;
            s_hist[tid + 1024] = 0;
            s_hist[tid + 2048] = 0;
            s_hist[tid + 3072] = 0;
        } else {
            s_hist[tid] = 0;
        }
        __syncthreads();

        const uint32_t prefix = s_prefix;
        const uint32_t pmask  = s_pmask;
        const int      rank   = s_rank;

        if (pass == 0) {
            int neg_inf_cnt = 0;
            #pragma unroll
            for (int i = 0; i < ITEMS_PER_THR; ++i) {
                const int col = i * BS + tid;
                if (col < ncols) {
                    const uint32_t ky = keys[i];
                    if (ky == NEG_INF_KEY) {
                        ++neg_inf_cnt;
                    } else {
                        atomicAdd(&s_hist[(ky >> shift) & bmask], 1);
                    }
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                neg_inf_cnt += __shfl_down_sync(0xffffffffu, neg_inf_cnt, off);
            }
            if (lane == 0 && neg_inf_cnt > 0) {
                atomicAdd(&s_hist[NEG_INF_BIN], neg_inf_cnt);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < ITEMS_PER_THR; ++i) {
                const int col = i * BS + tid;
                if (col < ncols) {
                    const uint32_t ky = keys[i];
                    if ((ky & pmask) == prefix) {
                        atomicAdd(&s_hist[(ky >> shift) & bmask], 1);
                    }
                }
            }
        }
        __syncthreads();

        int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
        int sum_t = 0;
        if (pass == 0) {
            const int bh = (nbins - 1) - (tid * 4);
            c0 = s_hist[bh];
            c1 = s_hist[bh - 1];
            c2 = s_hist[bh - 2];
            c3 = s_hist[bh - 3];
            sum_t = c0 + c1 + c2 + c3;
        } else {
            c0 = s_hist[(nbins - 1) - tid];
            sum_t = c0;
        }

        int inc = sum_t;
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
            int wv = s_warp[lane];
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int n = __shfl_up_sync(0xffffffffu, wv, off);
                if (lane >= off) {
                    wv += n;
                }
            }
            s_warp[lane] = wv;
        }
        __syncthreads();

        const int tot_inc  = inc + (warp > 0 ? s_warp[warp - 1] : 0);
        const int tot_prev = tot_inc - sum_t;
        if (pass == 0) {
            const int bh = (nbins - 1) - (tid * 4);
            const int p0 = tot_prev, i0 = p0 + c0;
            const int p1 = i0,       i1 = p1 + c1;
            const int p2 = i1,       i2 = p2 + c2;
            const int p3 = i2,       i3 = tot_inc;
            int chosen = -1, ch_prev = 0, ch_inc = 0;
            if      (p0 < rank && i0 >= rank) { chosen = bh;     ch_prev = p0; ch_inc = i0; }
            else if (p1 < rank && i1 >= rank) { chosen = bh - 1; ch_prev = p1; ch_inc = i1; }
            else if (p2 < rank && i2 >= rank) { chosen = bh - 2; ch_prev = p2; ch_inc = i2; }
            else if (p3 < rank && (i3 >= rank || bh - 3 == 0)) { chosen = bh - 3; ch_prev = p3; ch_inc = i3; }
            if (chosen >= 0) {
                s_prefix = prefix | (uint32_t(chosen) << shift);
                s_pmask  = pmask  | (bmask << shift);
                s_rank   = rank - ch_prev;
                if (ch_inc == rank) {
                    s_done = 1;
                }
            }
        } else {
            const int b = (nbins - 1) - tid;
            if (tot_prev < rank && (tot_inc >= rank || b == 0)) {
                s_prefix = prefix | (uint32_t(b) << shift);
                s_pmask  = pmask  | (bmask << shift);
                s_rank   = rank - tot_prev;
                if (shift > 0 && tot_inc == rank) {
                    s_done = 1;
                }
            }
        }
        __syncthreads();

        if (s_done) {
            break;
        }
    }

    const uint32_t threshold = s_prefix;
    const int      rank      = s_rank;
    const int      done      = s_done;

    #pragma unroll
    for (int i = 0; i < ITEMS_PER_THR; ++i) {
        const int      col   = i * BS + tid;
        const bool     valid = col < ncols;
        const uint32_t ky    = keys[i];
        const bool     is_gt = valid && (done ? (ky >= threshold) : (ky > threshold));
        const unsigned gm    = __ballot_sync(0xffffffffu, is_gt);
        if (gm != 0u) {
            const int lead = __ffs(gm) - 1;
            int gb = 0;
            if (lane == lead) {
                gb = atomicAdd(&s_gcnt, __popc(gm));
            }
            gb = __shfl_sync(0xffffffffu, gb, lead);
            if (is_gt) {
                row_dst[gb + __popc(gm & lane_lt)] = col;
            }
        }
    }

    if (!done) {
        // Exact ascending column-order tie fill directly from registers.
        int cur_pos = 0;
        #pragma unroll
        for (int i = 0; i < ITEMS_PER_THR; ++i) {
            const int      col    = i * BS + tid;
            const bool     valid  = col < ncols;
            const bool     is_tie = valid && (keys[i] == threshold);
            const unsigned tm     = __ballot_sync(0xffffffffu, is_tie);
            if (lane == 0) {
                s_wties[warp] = __popc(tm);
            }
            __syncthreads();

            int w_excl = 0;
            int w_tot  = 0;
            #pragma unroll
            for (int w = 0; w < NWARPS; ++w) {
                const int c = s_wties[w];
                if (w < warp) {
                    w_excl += c;
                }
                w_tot += c;
            }
            const int t_pos = cur_pos + w_excl + __popc(tm & lane_lt);
            if (is_tie && t_pos < rank) {
                row_dst[k - rank + t_pos] = col;
            }
            cur_pos += w_tot;
            __syncthreads();

            if (cur_pos >= rank) {
                break;
            }
        }
    }

    if constexpr (FUSE_SEL) {
        __syncthreads();
        const int32_t * extra_row = extra ? (extra + (int64_t) (row % extra_ne1) * se1) : nullptr;
        top_k_sel_idx_epilogue_blk4_sm60<BS>(
            row_dst, row_src, blocks, extra_row, sel_dst, s_warp,
            row, nrows, n_kv, n_sel, k, n_pick, n_extra, sb1, has_score);
    }
#else
    GGML_UNUSED_VARS(src, dst, ncols, k, blocks, extra, sel_dst, nrows, n_kv, n_sel, n_pick, n_extra, sb1, se1, extra_ne1, has_score);
#endif
}

// 12-bit coarse histogram + candidate-buffer 1-CTA top_k for large ncols (>17408) when SMs are busy.
// One float4 histogram pass + one float4 filter pass + SMEM 10/10 radix on the tiny threshold bin
// (typically <500 elems out of 196k). Handles -inf folding, overflow fallback, and exact col-order ties.
static __global__ __launch_bounds__(1024, 1) void top_k_radix_1row_h12_cand_sm60(
        const float * __restrict__ src,
        int         * __restrict__ dst,
        int ncols,
        int k) {
#if NV130
    constexpr int BS          = 1024;
    constexpr int NWARPS      = BS / 32;
    constexpr int NBINS       = 4096;
    constexpr int CAP         = 2048;
    constexpr uint32_t NEG_INF_KEY = 0x007FFFFFu;
    constexpr int NEG_INF_BIN      = NEG_INF_KEY >> 20;

    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const unsigned lane_lt = (1u << lane) - 1u;

    const float * row_src = src + (size_t) row * ncols;
    int         * row_dst = dst + (size_t) row * k;

    __shared__ int      s_hist[NBINS];
    __shared__ int      s_warp[NWARPS];
    __shared__ uint32_t s_ck[CAP];
    __shared__ int      s_ci[CAP];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_pmask;
    __shared__ int      s_bth;
    __shared__ int      s_rank;
    __shared__ int      s_gcnt;
    __shared__ int      s_ccnt;
    __shared__ int      s_done;

    if (tid == 0) {
        s_gcnt = 0;
        s_ccnt = 0;
        s_done = 0;
    }
    s_hist[tid]        = 0;
    s_hist[tid + 1024] = 0;
    s_hist[tid + 2048] = 0;
    s_hist[tid + 3072] = 0;
    __syncthreads();

    const bool aligned4 = (((uintptr_t) row_src) & 15u) == 0u;
    const int  n4       = aligned4 ? (ncols >> 2) : 0;
    const int  tail0    = n4 << 2;
    const float4 * s4   = reinterpret_cast<const float4 *>(row_src);

    int ni = 0;
    for (int i = tid; i < n4; i += BS) {
        const float4 f = __ldg(&s4[i]);
        const uint32_t ks[4] = {
            top_k_float_to_ordered(f.x),
            top_k_float_to_ordered(f.y),
            top_k_float_to_ordered(f.z),
            top_k_float_to_ordered(f.w)
        };
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (ks[j] == NEG_INF_KEY) {
                ++ni;
            } else {
                atomicAdd(&s_hist[ks[j] >> 20], 1);
            }
        }
    }
    for (int col = tail0 + tid; col < ncols; col += BS) {
        const uint32_t ky = top_k_float_to_ordered(__ldg(&row_src[col]));
        if (ky == NEG_INF_KEY) {
            ++ni;
        } else {
            atomicAdd(&s_hist[ky >> 20], 1);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ni += __shfl_down_sync(0xffffffffu, ni, off);
    }
    if (lane == 0 && ni > 0) {
        atomicAdd(&s_hist[NEG_INF_BIN], ni);
    }
    __syncthreads();

    const int bh = (NBINS - 1) - tid * 4;
    const int c0 = s_hist[bh], c1 = s_hist[bh - 1], c2 = s_hist[bh - 2], c3 = s_hist[bh - 3];
    const int sum_t = c0 + c1 + c2 + c3;
    int inc = sum_t;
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
        int wv = s_warp[lane];
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int n = __shfl_up_sync(0xffffffffu, wv, off);
            if (lane >= off) {
                wv += n;
            }
        }
        s_warp[lane] = wv;
    }
    __syncthreads();

    const int ti = inc + (warp > 0 ? s_warp[warp - 1] : 0);
    const int tp = ti - sum_t;
    const int p0 = tp, i0 = p0 + c0;
    const int p1 = i0, i1 = p1 + c1;
    const int p2 = i1, i2 = p2 + c2;
    const int p3 = i2, i3 = ti;
    if      (p0 < k && i0 >= k) { s_bth = bh;     s_rank = k - p0; if (i0 == k) s_done = 1; }
    else if (p1 < k && i1 >= k) { s_bth = bh - 1; s_rank = k - p1; if (i1 == k) s_done = 1; }
    else if (p2 < k && i2 >= k) { s_bth = bh - 2; s_rank = k - p2; if (i2 == k) s_done = 1; }
    else if (p3 < k && (i3 >= k || bh - 3 == 0)) { s_bth = bh - 3; s_rank = k - p3; if (i3 == k) s_done = 1; }
    __syncthreads();

    const uint32_t b_th  = (uint32_t) s_bth;
    const int      exact = s_done;

    for (int i = tid; i < n4; i += BS) {
        const float4 f = __ldg(&s4[i]);
        const uint32_t ks[4] = {
            top_k_float_to_ordered(f.x),
            top_k_float_to_ordered(f.y),
            top_k_float_to_ordered(f.z),
            top_k_float_to_ordered(f.w)
        };
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t b = ks[j] >> 20;
            const bool is_gt = exact ? (b >= b_th) : (b > b_th);
            const unsigned gm = __ballot_sync(0xffffffffu, is_gt);
            if (gm != 0u) {
                const int lead = __ffs(gm) - 1;
                int gb = 0;
                if (lane == lead) {
                    gb = atomicAdd(&s_gcnt, __popc(gm));
                }
                gb = __shfl_sync(0xffffffffu, gb, lead);
                if (is_gt) {
                    row_dst[gb + __popc(gm & lane_lt)] = i * 4 + j;
                }
            }
            if (!exact) {
                const bool is_eq = (b == b_th);
                const unsigned em = __ballot_sync(0xffffffffu, is_eq);
                if (em != 0u) {
                    const int lead = __ffs(em) - 1;
                    int cb = 0;
                    if (lane == lead) {
                        cb = atomicAdd(&s_ccnt, __popc(em));
                    }
                    cb = __shfl_sync(0xffffffffu, cb, lead);
                    const int p = cb + __popc(em & lane_lt);
                    if (is_eq && p < CAP) {
                        s_ck[p] = ks[j];
                        s_ci[p] = i * 4 + j;
                    }
                }
            }
        }
    }
    for (int col = tail0 + tid; col < ncols; col += BS) {
        const uint32_t ky = top_k_float_to_ordered(__ldg(&row_src[col]));
        const uint32_t b  = ky >> 20;
        if (exact ? (b >= b_th) : (b > b_th)) {
            row_dst[atomicAdd(&s_gcnt, 1)] = col;
        } else if (!exact && b == b_th) {
            const int p = atomicAdd(&s_ccnt, 1);
            if (p < CAP) {
                s_ck[p] = ky;
                s_ci[p] = col;
            }
        }
    }
    __syncthreads();

    if (exact) {
        return;
    }

    const int ccnt = s_ccnt;
    if (tid == 0) {
        s_prefix = b_th << 20;
        s_pmask  = 0xFFFu << 20;
        s_done   = 0;
    }
    __syncthreads();

    const int use_cand = (ccnt <= CAP);
    constexpr int SHIFTS[2] = { 10, 0 };
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int shift = SHIFTS[pass];
        s_hist[tid] = 0;
        __syncthreads();

        const uint32_t pf = s_prefix;
        const uint32_t pm = s_pmask;
        const int      rk = s_rank;

        if (use_cand) {
            for (int i = tid; i < ccnt; i += BS) {
                const uint32_t ky = s_ck[i];
                if ((ky & pm) == pf) {
                    atomicAdd(&s_hist[(ky >> shift) & 1023u], 1);
                }
            }
        } else {
            for (int col = tid; col < ncols; col += BS) {
                const uint32_t ky = top_k_float_to_ordered(__ldg(&row_src[col]));
                if ((ky & pm) == pf) {
                    atomicAdd(&s_hist[(ky >> shift) & 1023u], 1);
                }
            }
        }
        __syncthreads();

        const int b   = 1023 - tid;
        const int cnt = s_hist[b];
        int in = cnt;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int n = __shfl_up_sync(0xffffffffu, in, off);
            if (lane >= off) {
                in += n;
            }
        }
        if (lane == 31) {
            s_warp[warp] = in;
        }
        __syncthreads();
        if (warp == 0) {
            int wv = s_warp[lane];
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int n = __shfl_up_sync(0xffffffffu, wv, off);
                if (lane >= off) {
                    wv += n;
                }
            }
            s_warp[lane] = wv;
        }
        __syncthreads();

        const int tot_i = in + (warp > 0 ? s_warp[warp - 1] : 0);
        const int tot_p = tot_i - cnt;
        if (tot_p < rk && (tot_i >= rk || b == 0)) {
            s_prefix = pf | (uint32_t(b) << shift);
            s_pmask  = pm | (1023u << shift);
            s_rank   = rk - tot_p;
            if (shift > 0 && tot_i == rk) {
                s_done = 1;
            }
        }
        __syncthreads();

        if (s_done) {
            break;
        }
    }

    const uint32_t th = s_prefix;
    const int      rk = s_rank;
    const int      dn = s_done;
    if (use_cand) {
        for (int i = tid; i < ccnt; i += BS) {
            const uint32_t ky = s_ck[i];
            const bool is_gt  = dn ? (ky >= th) : (ky > th);
            const unsigned gm = __ballot_sync(0xffffffffu, is_gt);
            if (gm != 0u) {
                const int lead = __ffs(gm) - 1;
                int gb = 0;
                if (lane == lead) {
                    gb = atomicAdd(&s_gcnt, __popc(gm));
                }
                gb = __shfl_sync(0xffffffffu, gb, lead);
                if (is_gt) {
                    row_dst[gb + __popc(gm & lane_lt)] = s_ci[i];
                }
            }
        }
        if (dn) {
            return;
        }
        if (tid == 0) {
            s_ccnt = 0;
        }
        __syncthreads();
        for (int i = tid; i < ccnt; i += BS) {
            if (s_ck[i] == th) {
                const int p = atomicAdd(&s_ccnt, 1);
                if (p < 1024) {
                    s_hist[p] = s_ci[i];
                }
            }
        }
        __syncthreads();
        const int n_ties = s_ccnt;
        if (n_ties <= 64) {
            for (int i = tid; i < n_ties; i += BS) {
                const int mc = s_hist[i];
                int lt = 0;
                for (int j = 0; j < n_ties; ++j) {
                    if (s_hist[j] < mc) {
                        ++lt;
                    }
                }
                if (lt < rk) {
                    row_dst[k - rk + lt] = mc;
                }
            }
            return;
        }
        __syncthreads();
    } else {
        const uint32_t b_prefix = b_th << 20;
        const uint32_t b_mask   = 0xFFFu << 20;
        for (int col = tid; col < ncols; col += BS) {
            const uint32_t ky = top_k_float_to_ordered(__ldg(&row_src[col]));
            const bool is_gt  = ((ky & b_mask) == b_prefix) && (dn ? (ky >= th) : (ky > th));
            const unsigned gm = __ballot_sync(0xffffffffu, is_gt);
            if (gm != 0u) {
                const int lead = __ffs(gm) - 1;
                int gb = 0;
                if (lane == lead) {
                    gb = atomicAdd(&s_gcnt, __popc(gm));
                }
                gb = __shfl_sync(0xffffffffu, gb, lead);
                if (is_gt) {
                    row_dst[gb + __popc(gm & lane_lt)] = col;
                }
            }
        }
        if (dn) {
            return;
        }
        __syncthreads();
    }

    int cur = 0;
    for (int base = 0; base < ncols && cur < rk; base += BS) {
        const int col     = base + tid;
        const bool is_tie = (col < ncols) && (top_k_float_to_ordered(__ldg(&row_src[col])) == th);
        const unsigned tm = __ballot_sync(0xffffffffu, is_tie);
        if (lane == 0) {
            s_warp[warp] = __popc(tm);
        }
        __syncthreads();
        int we = 0, wt = 0;
        #pragma unroll
        for (int w = 0; w < NWARPS; ++w) {
            const int c = s_warp[w];
            if (w < warp) {
                we += c;
            }
            wt += c;
        }
        const int tp_ = cur + we + __popc(tm & lane_lt);
        if (is_tie && tp_ < rk) {
            row_dst[k - rk + tp_] = col;
        }
        cur += wt;
        __syncthreads();
    }
#else
    GGML_UNUSED_VARS(src, dst, ncols, k);
#endif
}

// Multi-CTA 12-bit histogram + filter + candidate-buffer 10/10 finalize for low-nrows, huge-ncols (>17408).
// Uses all 56 SMs even for nrows=1..32 at 128k..768k ctx (3 launches + 1 zero vs 10 launches).
static constexpr int TOPK_M12_BINS     = 4096;
static constexpr int TOPK_M12_MAX_CAND = 4096;

static __global__ void top_k_m12_hist_sm60(
        const float * __restrict__ src,
        int         * __restrict__ hists,
        int ncols, int bpr) {
#if NV130
    constexpr int BS = 512;
    constexpr uint32_t NEG_INF_KEY = 0x007FFFFFu;
    constexpr int NEG_INF_BIN      = NEG_INF_KEY >> 20;

    const int row  = blockIdx.x / bpr;
    const int rb   = blockIdx.x - row * bpr;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const float * row_src = src + (size_t) row * ncols;

    __shared__ int s_hist[TOPK_M12_BINS];
    #pragma unroll
    for (int i = tid; i < TOPK_M12_BINS; i += BS) {
        s_hist[i] = 0;
    }
    __syncthreads();

    const bool aligned4 = (((uintptr_t) row_src) & 15u) == 0u;
    const int  total4   = aligned4 ? (ncols >> 2) : 0;
    const int  chunk4   = (total4 + bpr - 1) / bpr;
    const int  b4       = rb * chunk4;
    const int  e4       = min(b4 + chunk4, total4);
    const float4 * s4   = reinterpret_cast<const float4 *>(row_src);

    int ni = 0;
    for (int i = b4 + tid; i < e4; i += BS) {
        const float4 f = __ldg(&s4[i]);
        const uint32_t ks[4] = {
            top_k_float_to_ordered(f.x),
            top_k_float_to_ordered(f.y),
            top_k_float_to_ordered(f.z),
            top_k_float_to_ordered(f.w)
        };
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (ks[j] == NEG_INF_KEY) {
                ++ni;
            } else {
                atomicAdd(&s_hist[ks[j] >> 20], 1);
            }
        }
    }
    const int tail_n = ncols - (total4 << 2);
    if (tail_n > 0) {
        const int tail_chunk = (tail_n + bpr - 1) / bpr;
        const int tb = (total4 << 2) + rb * tail_chunk;
        const int te = min(tb + tail_chunk, ncols);
        for (int col = tb + tid; col < te; col += BS) {
            const uint32_t ky = top_k_float_to_ordered(__ldg(&row_src[col]));
            if (ky == NEG_INF_KEY) {
                ++ni;
            } else {
                atomicAdd(&s_hist[ky >> 20], 1);
            }
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ni += __shfl_down_sync(0xffffffffu, ni, off);
    }
    if (lane == 0 && ni > 0) {
        atomicAdd(&s_hist[NEG_INF_BIN], ni);
    }
    __syncthreads();

    int * g_hist = hists + (size_t) row * TOPK_M12_BINS;
    #pragma unroll
    for (int i = tid; i < TOPK_M12_BINS; i += BS) {
        const int v = s_hist[i];
        if (v != 0) {
            atomicAdd(&g_hist[i], v);
        }
    }
#else
    GGML_UNUSED_VARS(src, hists, ncols, bpr);
#endif
}

static __global__ void top_k_m12_gather_sm60(
        const float * __restrict__ src,
        const int   * __restrict__ hists,
        int         * __restrict__ dst,
        int         * __restrict__ cnts,
        uint32_t    * __restrict__ cand_k,
        int         * __restrict__ cand_i,
        int ncols, int k, int bpr) {
#if NV130
    constexpr int BS = 512;
    const int row  = blockIdx.x / bpr;
    const int rb   = blockIdx.x - row * bpr;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const unsigned lane_lt = (1u << lane) - 1u;
    const int * g_hist = hists + (size_t) row * TOPK_M12_BINS;

    __shared__ uint32_t s_bth;
    __shared__ int      s_rank;
    __shared__ int      s_warp[16];

    const int b0 = (TOPK_M12_BINS - 1) - tid * 8;
    int sum_t = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        sum_t += __ldg(&g_hist[b0 - j]);
    }
    int inc = sum_t;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int n = __shfl_up_sync(0xffffffffu, inc, off);
        if (lane >= off) {
            inc += n;
        }
    }
    if (lane == 31) {
        s_warp[tid >> 5] = inc;
    }
    __syncthreads();
    if (tid < 16) {
        int wv = s_warp[tid];
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            const int n = __shfl_up_sync(0xffffu, wv, off);
            if (tid >= off) {
                wv += n;
            }
        }
        s_warp[tid] = wv;
    }
    __syncthreads();

    const int ti = inc + ((tid >> 5) > 0 ? s_warp[(tid >> 5) - 1] : 0);
    const int tp = ti - sum_t;
    if (tp < k && (ti >= k || b0 - 7 == 0)) {
        int acc = tp;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int c = __ldg(&g_hist[b0 - j]);
            if (acc + c >= k || b0 - j == 0) {
                s_bth  = (uint32_t) (b0 - j);
                s_rank = k - acc;
                break;
            }
            acc += c;
        }
    }
    __syncthreads();

    const uint32_t b_th      = s_bth;
    const int      rk        = s_rank;
    const int      bh_cnt    = __ldg(&g_hist[b_th]);
    const bool     exact_bin = (bh_cnt == rk);
    const bool     ovf_bin   = (bh_cnt > TOPK_M12_MAX_CAND);
    int * row_cnt = cnts + (size_t) row * 4;
    if (rb == 0 && tid == 0) {
        row_cnt[2] = (int) b_th;
        row_cnt[3] = rk;
        if (!exact_bin && ovf_bin) {
            row_cnt[1] = bh_cnt;
        }
    }

    const float * row_src = src + (size_t) row * ncols;
    int         * row_dst = dst + (size_t) row * k;
    uint32_t    * ck      = cand_k + (size_t) row * TOPK_M12_MAX_CAND;
    int         * ci      = cand_i + (size_t) row * TOPK_M12_MAX_CAND;

    const bool aligned4 = (((uintptr_t) row_src) & 15u) == 0u;
    const int  total4   = aligned4 ? (ncols >> 2) : 0;
    const int  chunk4   = (total4 + bpr - 1) / bpr;
    const int  s4_b     = rb * chunk4;
    const int  s4_e     = min(s4_b + chunk4, total4);
    const float4 * s4   = reinterpret_cast<const float4 *>(row_src);

    for (int idx = s4_b + tid; idx < s4_e; idx += BS) {
        const float4 f = __ldg(&s4[idx]);
        const uint32_t ks[4] = {
            top_k_float_to_ordered(f.x),
            top_k_float_to_ordered(f.y),
            top_k_float_to_ordered(f.z),
            top_k_float_to_ordered(f.w)
        };
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t b  = ks[j] >> 20;
            const bool is_gt  = exact_bin ? (b >= b_th) : (b > b_th);
            const unsigned gm = __ballot_sync(0xffffffffu, is_gt);
            if (gm != 0u) {
                const int lead = __ffs(gm) - 1;
                int gb = 0;
                if (lane == lead) {
                    gb = atomicAdd(&row_cnt[0], __popc(gm));
                }
                gb = __shfl_sync(0xffffffffu, gb, lead);
                if (is_gt) {
                    row_dst[gb + __popc(gm & lane_lt)] = idx * 4 + j;
                }
            }
            if (!exact_bin && !ovf_bin) {
                const bool is_eq  = (b == b_th);
                const unsigned em = __ballot_sync(0xffffffffu, is_eq);
                if (em != 0u) {
                    const int lead = __ffs(em) - 1;
                    int cb = 0;
                    if (lane == lead) {
                        cb = atomicAdd(&row_cnt[1], __popc(em));
                    }
                    cb = __shfl_sync(0xffffffffu, cb, lead);
                    const int p = cb + __popc(em & lane_lt);
                    if (is_eq && p < TOPK_M12_MAX_CAND) {
                        ck[p] = ks[j];
                        ci[p] = idx * 4 + j;
                    }
                }
            }
        }
    }
    const int tail_n = ncols - (total4 << 2);
    if (tail_n > 0) {
        const int tail_chunk = (tail_n + bpr - 1) / bpr;
        const int tb = (total4 << 2) + rb * tail_chunk;
        const int te = min(tb + tail_chunk, ncols);
        for (int col = tb + tid; col < te; col += BS) {
            const uint32_t ky = top_k_float_to_ordered(__ldg(&row_src[col]));
            const uint32_t b  = ky >> 20;
            if (exact_bin ? (b >= b_th) : (b > b_th)) {
                row_dst[atomicAdd(&row_cnt[0], 1)] = col;
            } else if (!exact_bin && !ovf_bin && b == b_th) {
                const int p = atomicAdd(&row_cnt[1], 1);
                if (p < TOPK_M12_MAX_CAND) {
                    ck[p] = ky;
                    ci[p] = col;
                }
            }
        }
    }
    // Clear g_hist? No, next call zeros it.
#else
    GGML_UNUSED_VARS(src, hists, dst, cnts, cand_k, cand_i, ncols, k, bpr);
#endif
}

template <bool FUSE_SEL = false>
static __global__ void top_k_m12_fin_sm60(
        const float    * __restrict__ src,
        int            * __restrict__ dst,
        const int      * __restrict__ cnts,
        const uint32_t * __restrict__ cand_k,
        const int      * __restrict__ cand_i,
        int ncols, int k,
        const int32_t  * __restrict__ blocks    = nullptr,
        const int32_t  * __restrict__ extra     = nullptr,
        int32_t        * __restrict__ sel_dst   = nullptr,
        int nrows = 1, int32_t n_kv = 0, int n_sel = 0, int n_pick = 0,
        int n_extra = 0, int sb1 = 4, int se1 = 0, int extra_ne1 = 1, bool has_score = false) {
#if NV130
    constexpr int BS    = 512;
    constexpr int NBINS = 1024;
    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const unsigned lane_lt = (1u << lane) - 1u;

    const int g_base0 = cnts[(size_t) row * 4 + 0];
    const int ccnt    = cnts[(size_t) row * 4 + 1];
    const int b_th    = cnts[(size_t) row * 4 + 2];
    const int rk0     = cnts[(size_t) row * 4 + 3];

    int * row_dst = dst + (size_t) row * k;
    const float * row_src = src + (size_t) row * ncols;

    __shared__ int      s_hist[NBINS];
    __shared__ int      s_warp[16];
    __shared__ int      s_gcnt;
    __shared__ int      s_tcnt;
    __shared__ int      s_done;
    __shared__ int      s_rank;
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_pmask;

    auto finish_topk = [&]() {
        if (ccnt == 0) {
            return;
        }
        if (tid == 0) {
            s_prefix = (uint32_t) b_th << 20;
            s_pmask  = 0xFFFu << 20;
            s_rank   = rk0;
            s_gcnt   = g_base0;
            s_done   = 0;
            s_tcnt   = 0;
        }
        __syncthreads();

        const bool use_cand = (ccnt <= TOPK_M12_MAX_CAND);
        const uint32_t * ck = cand_k + (size_t) row * TOPK_M12_MAX_CAND;
        const int      * ci = cand_i + (size_t) row * TOPK_M12_MAX_CAND;

        constexpr int SHIFTS[2] = { 10, 0 };
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int shift = SHIFTS[pass];
            s_hist[tid]       = 0;
            s_hist[tid + 512] = 0;
            __syncthreads();

            const uint32_t pf = s_prefix;
            const uint32_t pm = s_pmask;
            const int      rk = s_rank;

            if (use_cand) {
                for (int i = tid; i < ccnt; i += BS) {
                    const uint32_t ky = ck[i];
                    if ((ky & pm) == pf) {
                        atomicAdd(&s_hist[(ky >> shift) & 1023u], 1);
                    }
                }
            } else {
                for (int col = tid; col < ncols; col += BS) {
                    const uint32_t ky = top_k_float_to_ordered(__ldg(&row_src[col]));
                    if ((ky & pm) == pf) {
                        atomicAdd(&s_hist[(ky >> shift) & 1023u], 1);
                    }
                }
            }
            __syncthreads();

            const int bh    = 1023 - tid * 2;
            const int c0    = s_hist[bh];
            const int c1    = s_hist[bh - 1];
            const int sum_t = c0 + c1;
            int inc = sum_t;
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
            if (warp == 0 && lane < 16) {
                int wv = s_warp[lane];
                #pragma unroll
                for (int off = 1; off < 16; off <<= 1) {
                    const int n = __shfl_up_sync(0xffffu, wv, off);
                    if (lane >= off) {
                        wv += n;
                    }
                }
                s_warp[lane] = wv;
            }
            __syncthreads();

            const int ti = inc + (warp > 0 ? s_warp[warp - 1] : 0);
            const int tp = ti - sum_t;
            const int p0 = tp, i0 = p0 + c0;
            const int p1 = i0, i1 = ti;
            if      (p0 < rk && i0 >= rk) { s_prefix = pf | (uint32_t(bh)     << shift); s_pmask = pm | (1023u << shift); s_rank = rk - p0; if (shift > 0 && i0 == rk) s_done = 1; }
            else if (p1 < rk && (i1 >= rk || bh - 1 == 0)) { s_prefix = pf | (uint32_t(bh - 1) << shift); s_pmask = pm | (1023u << shift); s_rank = rk - p1; if (shift > 0 && i1 == rk) s_done = 1; }
            __syncthreads();

            if (s_done) {
                break;
            }
        }

        const uint32_t th = s_prefix;
        const int      rk = s_rank;
        const int      dn = s_done;
        const uint32_t b_prefix = (uint32_t) b_th << 20;
        const uint32_t b_mask   = 0xFFFu << 20;
        if (use_cand) {
            for (int i = tid; i < ccnt; i += BS) {
                const uint32_t ky = ck[i];
                const bool is_gt  = dn ? (ky >= th) : (ky > th);
                const unsigned gm = __ballot_sync(0xffffffffu, is_gt);
                if (gm != 0u) {
                    const int lead = __ffs(gm) - 1;
                    int gb = 0;
                    if (lane == lead) {
                        gb = atomicAdd(&s_gcnt, __popc(gm));
                    }
                    gb = __shfl_sync(0xffffffffu, gb, lead);
                    if (is_gt) {
                        row_dst[gb + __popc(gm & lane_lt)] = ci[i];
                    }
                }
            }
            if (dn) {
                return;
            }
            __syncthreads();
            for (int i = tid; i < ccnt; i += BS) {
                if (ck[i] == th) {
                    const int p = atomicAdd(&s_tcnt, 1);
                    if (p < NBINS) {
                        s_hist[p] = ci[i];
                    }
                }
            }
            __syncthreads();
            const int n_ties = s_tcnt;
            if (n_ties <= 64) {
                for (int i = tid; i < n_ties; i += BS) {
                    const int mc = s_hist[i];
                    int lt = 0;
                    for (int j = 0; j < n_ties; ++j) {
                        if (s_hist[j] < mc) {
                            ++lt;
                        }
                    }
                    if (lt < rk) {
                        row_dst[k - rk + lt] = mc;
                    }
                }
                return;
            }
            __syncthreads();
        } else {
            for (int col = tid; col < ncols; col += BS) {
                const uint32_t ky = top_k_float_to_ordered(__ldg(&row_src[col]));
                const bool in_bin = (ky & b_mask) == b_prefix;
                const bool is_gt  = in_bin && (dn ? (ky >= th) : (ky > th));
                const unsigned gm = __ballot_sync(0xffffffffu, is_gt);
                if (gm != 0u) {
                    const int lead = __ffs(gm) - 1;
                    int gb = 0;
                    if (lane == lead) {
                        gb = atomicAdd(&s_gcnt, __popc(gm));
                    }
                    gb = __shfl_sync(0xffffffffu, gb, lead);
                    if (is_gt) {
                        row_dst[gb + __popc(gm & lane_lt)] = col;
                    }
                }
            }
            if (dn) {
                return;
            }
            __syncthreads();
        }

        int cur = 0;
        for (int base = 0; base < ncols && cur < rk; base += BS) {
            const int col     = base + tid;
            const bool is_tie = (col < ncols) && (top_k_float_to_ordered(__ldg(&row_src[col])) == th);
            const unsigned tm = __ballot_sync(0xffffffffu, is_tie);
            if (lane == 0) {
                s_warp[warp] = __popc(tm);
            }
            __syncthreads();
            int we = 0, wt = 0;
            #pragma unroll
            for (int w = 0; w < 16; ++w) {
                const int c = s_warp[w];
                if (w < warp) {
                    we += c;
                }
                wt += c;
            }
            const int tp_ = cur + we + __popc(tm & lane_lt);
            if (is_tie && tp_ < rk) {
                row_dst[k - rk + tp_] = col;
            }
            cur += wt;
            __syncthreads();
        }
    };

    finish_topk();

    if constexpr (FUSE_SEL) {
        __syncthreads();
        const int32_t * extra_row = extra ? (extra + (int64_t) (row % extra_ne1) * se1) : nullptr;
        top_k_sel_idx_epilogue_blk4_sm60<BS>(
            row_dst, row_src, blocks, extra_row, sel_dst, s_warp,
            row, nrows, n_kv, n_sel, k, n_pick, n_extra, sb1, has_score);
    }
#else
    GGML_UNUSED_VARS(src, dst, cnts, cand_k, cand_i, ncols, k, blocks, extra, sel_dst, nrows, n_kv, n_sel, n_pick, n_extra, sb1, se1, extra_ne1, has_score);
#endif
}

static void top_k_radix_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, cudaStream_t stream) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (nv_opt_topk_1cta() && nv_is_130(cc) && nrows > 0 && k > 0 && k <= ncols) {
        static const int reg12_max = []() {
            const char * e = std::getenv("NV_OPT_TOPK_REG12_MAX");
            return e ? std::atoi(e) : (9 * 1024);
        }();
        if (ncols <= reg12_max && nrows <= 56) {
            if (ncols <= 5 * 1024) {
                top_k_radix_1row_reg12_sm60<5><<<(int) nrows, 1024, 0, stream>>>(src, dst, ncols, k);
            } else if (ncols <= 9 * 1024) {
                top_k_radix_1row_reg12_sm60<9><<<(int) nrows, 1024, 0, stream>>>(src, dst, ncols, k);
            } else {
                top_k_radix_1row_reg12_sm60<17><<<(int) nrows, 1024, 0, stream>>>(src, dst, ncols, k);
            }
            return;
        }
        if (ncols > reg12_max) {
            // Use 1-CTA 12-bit candidate kernel when SMs are saturated (nrows >= 32 for <=64k, >= 56 for larger),
            // otherwise spread each row across SMs with 3-kernel multi-CTA 12-bit candidate path (<= 256k+!).
            if (nrows >= 56 || (nrows >= 32 && ncols <= 65536)) {
                top_k_radix_1row_h12_cand_sm60<<<(int) nrows, 1024, 0, stream>>>(src, dst, ncols, k);
                return;
            }
            const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
            const int bpr = std::max(1, std::min((nsm * 2) / (int) nrows, std::min(nsm, (ncols + 2047) / 2048)));
            const size_t hists_elems = (size_t) nrows * TOPK_M12_BINS;
            const size_t cnts_elems  = (size_t) nrows * 4;
            ggml_cuda_pool_alloc<int>      hc_alloc(pool, hists_elems + cnts_elems);
            ggml_cuda_pool_alloc<uint32_t> ck_alloc(pool, (size_t) nrows * TOPK_M12_MAX_CAND);
            ggml_cuda_pool_alloc<int>      ci_alloc(pool, (size_t) nrows * TOPK_M12_MAX_CAND);
            int * hists_ptr = hc_alloc.get();
            int * cnts_ptr  = hists_ptr + hists_elems;
            CUDA_CHECK(cudaMemsetAsync(hists_ptr, 0, (hists_elems + cnts_elems) * sizeof(int), stream));
            top_k_m12_hist_sm60<<<(int) nrows * bpr, 512, 0, stream>>>(src, hists_ptr, ncols, bpr);
            top_k_m12_gather_sm60<<<(int) nrows * bpr, 512, 0, stream>>>(
                src, hists_ptr, dst, cnts_ptr, ck_alloc.get(), ci_alloc.get(), ncols, k, bpr);
            top_k_m12_fin_sm60<false><<<(int) nrows, 512, 0, stream>>>(
                src, dst, cnts_ptr, ck_alloc.get(), ci_alloc.get(), ncols, k);
            return;
        }
    }

    constexpr int BLOCK_SIZE = 256;
    constexpr int RADIX_BITS = 8;
    constexpr int NBINS = 1 << RADIX_BITS;
    const int blocks_per_row = (int) std::min<int64_t>(((int64_t) ncols + 1023) / 1024, 64);
    // each block of a row reads a contiguous range of whole tiles
    const int block_cols = (int) (((int64_t) ncols + blocks_per_row * BLOCK_SIZE - 1) / (blocks_per_row * BLOCK_SIZE) * BLOCK_SIZE);

    // chunk the rows to bound the histogram memory to 64 MB
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) blocks_per_row * NBINS * sizeof(int), nrows);

    ggml_cuda_pool_alloc<top_k_radix_state> states_alloc(pool, chunk_nrows);
    ggml_cuda_pool_alloc<int> histograms_alloc(pool, (size_t) chunk_nrows * blocks_per_row * NBINS);
    top_k_radix_state * states = states_alloc.get();
    int * histograms = histograms_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        top_k_radix_init<<<(iter_nrows + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>(states, iter_nrows, k);

        const dim3 row_grid(blocks_per_row * iter_nrows);
        for (int shift = 32 - RADIX_BITS; shift >= 0; shift -= RADIX_BITS) {
            top_k_radix_histogram<BLOCK_SIZE, RADIX_BITS>
                <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                    src, states, histograms, ncols, block_cols, blocks_per_row, shift);
            top_k_radix_select<BLOCK_SIZE, RADIX_BITS>
                <<<iter_nrows, BLOCK_SIZE, 0, stream>>>(histograms, states, blocks_per_row, shift);
        }

        top_k_radix_gather<BLOCK_SIZE, RADIX_BITS>
            <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                src, dst, histograms, states, ncols, block_cols, k, blocks_per_row);

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

static void top_k_argsort_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, bool use_cub, cudaStream_t stream) {
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) ncols * sizeof(int), nrows);

    ggml_cuda_pool_alloc<int> tmp_alloc(pool, (size_t) ncols * chunk_nrows);
    int * tmp = tmp_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        if (use_cub) {
#ifdef GGML_CUDA_USE_CUB
            argsort_f32_i32_cuda_cub(pool, src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
#else
            GGML_ABORT("CUB is not available");
#endif // GGML_CUDA_USE_CUB
        } else {
            argsort_f32_i32_cuda_bitonic(src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
        }
        CUDA_CHECK(cudaMemcpy2DAsync(dst, k * sizeof(int), tmp, ncols * sizeof(int), k * sizeof(int), iter_nrows,
                                     cudaMemcpyDeviceToDevice, stream));

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0   = dst->src[0];
    const float *       src0_d = (const float *) src0->data;
    int *               dst_d  = (int *) dst->data;
    cudaStream_t        stream = ctx.stream();

    // are these asserts truly necessary?
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(src0));

    const int64_t    ncols = src0->ne[0];
    const int64_t    nrows = ggml_nrows(src0);
    const int64_t    k     = dst->ne[0];
    ggml_cuda_pool & pool  = ctx.pool();

    const int device = ggml_cuda_get_device();

#ifdef CUB_TOP_K_AVAILABLE
    // a single row always uses DeviceTopK if available
    const bool bitonic_short    = nrows > 1 && ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#else
    const bool bitonic_short    = ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#endif // CUB_TOP_K_AVAILABLE
    const bool bitonic_few_rows = nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD &&
                                  ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS &&
                                  nrows <= ggml_cuda_info().devices[device].nsm;

    if (bitonic_short || bitonic_few_rows) {
        // the padded row must fit in shared memory
        const int ncols_pad = next_power_of_2(ncols);
        if (ncols_pad * sizeof(int) <= ggml_cuda_info().devices[device].smpb) {
            top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, false, stream);
            return;
        }
    }

    if (nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD) {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
        return;
    }

#ifdef CUB_TOP_K_AVAILABLE
    // TODO: Assess perf of `DeviceBatchedTopK` for multi-row TopK & CCCL >= 3.5.0, re-running perf sweep of https://github.com/ggml-org/llama.cpp/pull/28713
    for (int64_t i = 0; i < nrows; i++) {
        top_k_cub(pool, src0_d + i * ncols, dst_d + i * k, ncols, k, stream);
    }
#elif defined(GGML_CUDA_USE_CUB)  // CUB_TOP_K_AVAILABLE
    if (ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT) {
        top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, true, stream);
    } else {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
    }
#else                             // GGML_CUDA_USE_CUB
    top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
#endif                            // CUB_TOP_K_AVAILABLE
}

bool ggml_cuda_op_top_k_sel_idx_blk4(ggml_backend_cuda_context & ctx, ggml_tensor * top_k, ggml_tensor * sel) {
    static const bool opt_en = nv_opt_global() && nv_env_enabled("NV_OPT_TOPK_SEL_EPI");
    if (!opt_en || !nv_opt_topk_1cta()) {
        return false;
    }
    const int device = ggml_cuda_get_device();
    const int cc     = ggml_cuda_info().devices[device].cc;
    if (!nv_is_130(cc)) {
        return false;
    }
    if (sel->type != GGML_TYPE_I32 || !ggml_is_contiguous(sel)) {
        return false;
    }
    const ggml_tensor * src0   = top_k->src[0];
    const ggml_tensor * score  = sel->src[2];
    const ggml_tensor * blocks = sel->src[3];
    const ggml_tensor * extra  = sel->src[4];
    if (src0 == nullptr || blocks == nullptr || sel->src[1] != top_k) {
        return false;
    }
    if (src0->type != GGML_TYPE_F32 || !ggml_is_contiguous(src0) ||
            top_k->type != GGML_TYPE_I32 || !ggml_is_contiguous(top_k)) {
        return false;
    }
    if (score != nullptr && score != src0) {
        return false;
    }
    if (top_k->ne[1] != sel->ne[1] || top_k->ne[2] != sel->ne[2] || top_k->ne[3] != sel->ne[3]) {
        return false;
    }
    if (top_k->data == sel->data) {
        return false;
    }
    const size_t si = sizeof(int32_t);
    const int64_t sb0 = blocks->nb[0] / si;
    const int64_t sb1 = blocks->nb[1] / si;
    if (blocks->ne[0] != 4 || sb0 != 1 || (sb1 & 3) != 0 || (((uintptr_t) blocks->data) & 15u) != 0) {
        return false;
    }
    int64_t n_extra = 0, se1 = 0, extra_ne1 = 1;
    if (extra != nullptr) {
        if (extra->type != GGML_TYPE_I32 || extra->nb[0] != si || extra->ne[2] != 1 || extra->ne[3] != 1) {
            return false;
        }
        if (sel->ne[2] != 1 || sel->ne[3] != 1) {
            return false;
        }
        n_extra   = extra->ne[0];
        se1       = extra->nb[1] / si;
        extra_ne1 = extra->ne[1];
    }

    const int64_t ncols  = src0->ne[0];
    const int64_t nrows  = ggml_nrows(src0);
    const int64_t k      = top_k->ne[0];
    const int32_t n_kv   = ggml_get_op_params_i32(sel, 0);
    const int64_t n_sel  = sel->ne[0] - 1;
    const int64_t n_pick = blocks->ne[1];
    if (nrows <= 0 || nrows > 31 || k <= 0 || k > ncols || n_sel < 0 || ncols > INT_MAX) {
        return false;
    }

    static const int reg12_max = []() {
        const char * e = std::getenv("NV_OPT_TOPK_REG12_MAX");
        return e ? std::atoi(e) : (9 * 1024);
    }();
    const float   * src_d    = (const float *) src0->data;
    int           * topk_d   = (int *) top_k->data;
    const int32_t * blocks_d = (const int32_t *) blocks->data;
    const int32_t * extra_d  = extra ? (const int32_t *) extra->data : nullptr;
    int32_t       * sel_d    = (int32_t *) sel->data;
    const bool      has_sc   = (score != nullptr);
    cudaStream_t    stream   = ctx.stream();

    if (ncols <= reg12_max) {
        if (ncols <= 5 * 1024) {
            top_k_radix_1row_reg12_sm60<5, true><<<(int) nrows, 1024, 0, stream>>>(
                src_d, topk_d, (int) ncols, (int) k,
                blocks_d, extra_d, sel_d, (int) nrows, n_kv, (int) n_sel, (int) n_pick,
                (int) n_extra, (int) sb1, (int) se1, (int) extra_ne1, has_sc);
        } else if (ncols <= 9 * 1024) {
            top_k_radix_1row_reg12_sm60<9, true><<<(int) nrows, 1024, 0, stream>>>(
                src_d, topk_d, (int) ncols, (int) k,
                blocks_d, extra_d, sel_d, (int) nrows, n_kv, (int) n_sel, (int) n_pick,
                (int) n_extra, (int) sb1, (int) se1, (int) extra_ne1, has_sc);
        } else {
            top_k_radix_1row_reg12_sm60<17, true><<<(int) nrows, 1024, 0, stream>>>(
                src_d, topk_d, (int) ncols, (int) k,
                blocks_d, extra_d, sel_d, (int) nrows, n_kv, (int) n_sel, (int) n_pick,
                (int) n_extra, (int) sb1, (int) se1, (int) extra_ne1, has_sc);
        }
        return true;
    }

    const int nsm = ggml_cuda_info().devices[device].nsm;
    const int bpr = std::max(1, std::min((nsm * 2) / (int) nrows, std::min(nsm, ((int) ncols + 2047) / 2048)));
    const size_t hists_elems = (size_t) nrows * TOPK_M12_BINS;
    const size_t cnts_elems  = (size_t) nrows * 4;
    ggml_cuda_pool & pool = ctx.pool();
    ggml_cuda_pool_alloc<int>      hc_alloc(pool, hists_elems + cnts_elems);
    ggml_cuda_pool_alloc<uint32_t> ck_alloc(pool, (size_t) nrows * TOPK_M12_MAX_CAND);
    ggml_cuda_pool_alloc<int>      ci_alloc(pool, (size_t) nrows * TOPK_M12_MAX_CAND);
    int * hists_ptr = hc_alloc.get();
    int * cnts_ptr  = hists_ptr + hists_elems;
    CUDA_CHECK(cudaMemsetAsync(hists_ptr, 0, (hists_elems + cnts_elems) * sizeof(int), stream));
    top_k_m12_hist_sm60<<<(int) nrows * bpr, 512, 0, stream>>>(src_d, hists_ptr, (int) ncols, bpr);
    top_k_m12_gather_sm60<<<(int) nrows * bpr, 512, 0, stream>>>(
        src_d, hists_ptr, topk_d, cnts_ptr, ck_alloc.get(), ci_alloc.get(), (int) ncols, (int) k, bpr);
    top_k_m12_fin_sm60<true><<<(int) nrows, 512, 0, stream>>>(
        src_d, topk_d, cnts_ptr, ck_alloc.get(), ci_alloc.get(), (int) ncols, (int) k,
        blocks_d, extra_d, sel_d, (int) nrows, n_kv, (int) n_sel, (int) n_pick,
        (int) n_extra, (int) sb1, (int) se1, (int) extra_ne1, has_sc);
    return true;
}
