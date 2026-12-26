#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-reduce.cuh"
#include "common-math.cuh"
#include "lightning-indexer.cuh"
#include "fattn-vec-quant.cuh"
#include "convert.cuh"
#include "mma.cuh"
#include "nv130/emu/no_fp8.cuh"

// tokens scored per block by the tile kernel
#define LIGHTNING_INDEXER_TILE_TOKENS 8

// heads whose queries the tile kernel stages per pass, MUSA arch 21 caps static shared memory
// at 28 KB and the queries of four heads do not fit there next to the key tile
#if defined(GGML_USE_MUSA) && defined(__MUSA_ARCH__) && __MUSA_ARCH__ < 220
#define LIGHTNING_INDEXER_TILE_HEADS_PER_PASS 2
#else
#define LIGHTNING_INDEXER_TILE_HEADS_PER_PASS 4
#endif


template <int WARPS_PER_BLOCK, int K_VECS_PER_BLOCK, int64_t N_EMBD, int64_t N_HEAD, ggml_type TYPE_K>
static __global__ void lightning_indexer_kernel_mma(
        const float * Q, const char * K, const float * W, const half * M, float * dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        int64_t nem3,
        bool is_range_mask = false
    ) {
    GGML_UNUSED_VARS(is_range_mask, n_stream, n_batch, nb2, nbk1, nbw2, nbm2);
    constexpr int MMA_DIM = 16;
    constexpr int WAVE_SIZE = ggml_cuda_get_physical_warp_size();
    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * WAVE_SIZE;
    constexpr int N_EMBD_PADDED = N_EMBD + 8;
    constexpr int K_VECS_PADDED = K_VECS_PER_BLOCK + 8;
    constexpr int HEAD_CHUNK    = MMA_DIM;
    constexpr int N_HEAD_CHUNKS = N_HEAD / HEAD_CHUNK;
    constexpr int N_KV_TILES    = K_VECS_PER_BLOCK / MMA_DIM;
    constexpr int N_EMBD_TILES  = N_EMBD / MMA_DIM;

    static_assert(N_HEAD           % MMA_DIM == 0, "N_HEAD must be a multiple of 16");
    static_assert(N_EMBD           % MMA_DIM == 0, "N_EMBD must be a multiple of 16");
    static_assert(K_VECS_PER_BLOCK % MMA_DIM == 0, "K_VECS_PER_BLOCK must be a multiple of 16");

#if defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
    using tile_qk = ggml_cuda_mma::tile<MMA_DIM, MMA_DIM, float, ggml_cuda_mma::DATA_LAYOUT_J_MAJOR>;
#else
    using tile_qk = ggml_cuda_mma::tile<MMA_DIM, MMA_DIM, float>;
#endif

    const int i_batch  = blockIdx.y;
    const int i_stream = blockIdx.z;
    const int i_warp   = threadIdx.y;
    const int i_lane   = threadIdx.x;
    const int tid      = i_warp * WAVE_SIZE + i_lane;

    const int start_kv = blockIdx.x * K_VECS_PER_BLOCK;

    const char  * q_base = (const char  *)                 Q + i_batch*nbq2 + i_stream*nbq3;
    const float * w_base = (const float *) ((const char *) W + i_batch*nbw1 + i_stream*nbw3);

    __shared__ float w_shared[N_HEAD];
    __shared__ half  q_shared[2][HEAD_CHUNK][N_EMBD_PADDED];
    __shared__ half  k_shared[K_VECS_PER_BLOCK][N_EMBD_PADDED];
    __shared__ float qk_chunk[HEAD_CHUNK][K_VECS_PADDED];
    __shared__ float score_shared[K_VECS_PER_BLOCK];

    for (int i = tid; i < N_HEAD; i += THREADS_PER_BLOCK) {
        w_shared[i] = w_base[i];
    }
    for (int i = tid; i < K_VECS_PER_BLOCK; i += THREADS_PER_BLOCK) {
        score_shared[i] = 0.0f;
    }

    constexpr int N_K_VEC = K_VECS_PER_BLOCK * (N_EMBD / 4);
    if constexpr (TYPE_K == GGML_TYPE_F16) {
        for (int i = tid; i < N_K_VEC; i += THREADS_PER_BLOCK) {
            const int i_k_vec = i / (N_EMBD / 4);
            const int i_embd4 = i % (N_EMBD / 4);
            const int i_kv    = start_kv + i_k_vec;
            if (i_kv < n_kv) {
                const int2 * k_ptr = (const int2 *) ((const char *) K + i_kv*nbk2 + i_stream*nbk3);
                *(int2 *) &k_shared[i_k_vec][i_embd4*4] = k_ptr[i_embd4];
            } else {
                *(int2 *) &k_shared[i_k_vec][i_embd4*4] = make_int2(0, 0);
            }
        }
    } else {
        constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, half, 4>();
        for (int i = tid; i < N_K_VEC; i += THREADS_PER_BLOCK) {
            const int i_k_vec = i / (N_EMBD / 4);
            const int i_embd4 = i % (N_EMBD / 4);
            const int i_kv    = start_kv + i_k_vec;
            if (i_kv < n_kv) {
                const void * k_ptr = (const void *) ((const char *) K + i_kv*nbk2 + i_stream*nbk3);
                dequantize_k(k_ptr, &k_shared[i_k_vec][i_embd4*4], i_embd4*4);
            } else {
                *(int2 *) &k_shared[i_k_vec][i_embd4*4] = make_int2(0, 0);
            }
        }
    }

    constexpr int N_Q_CHUNK_VEC = HEAD_CHUNK * (N_EMBD / 4);
    constexpr int N_Q_NEXT = (N_Q_CHUNK_VEC + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;

    for (int i = tid; i < N_Q_CHUNK_VEC; i += THREADS_PER_BLOCK) {
        const int i_head  = i / (N_EMBD / 4);
        const int i_embd4 = i % (N_EMBD / 4);
        const float4 q = *(const float4 *) (q_base + i_head*nbq1 + i_embd4*sizeof(float4));
        const half2 qh[2] = {make_half2(q.x, q.y), make_half2(q.z, q.w)};
        ggml_cuda_memcpy_1<sizeof(qh)>(&q_shared[0][i_head][i_embd4*4], qh);
    }

    __syncthreads();

    constexpr ggml_cuda_mma::data_layout input_layout = ggml_cuda_mma::get_input_data_layout();

    for (int hc = 0; hc < N_HEAD_CHUNKS; ++hc) {
        const int buf  = hc & 1;
        const int nbuf = (hc + 1) & 1;
        const bool has_next = (hc + 1) < N_HEAD_CHUNKS;

        float4 q_next[N_Q_NEXT];
        if (has_next) {
#pragma unroll
            for (int i = tid, j = 0; i < N_Q_CHUNK_VEC; i += THREADS_PER_BLOCK, ++j) {
                const int i_head  = (hc + 1) * HEAD_CHUNK + i / (N_EMBD / 4);
                const int i_embd4 =                         i % (N_EMBD / 4);
                q_next[j] = *(const float4 *) (q_base + i_head*nbq1 + i_embd4*sizeof(float4));
            }
        }

        for (int kt = i_warp; kt < N_KV_TILES; kt += WARPS_PER_BLOCK) {
            tile_qk Dqk;
#pragma unroll
            for (int et = 0; et < N_EMBD_TILES; ++et) {
                ggml_cuda_mma::tile<MMA_DIM, MMA_DIM/2, half2, input_layout> Aq;
                ggml_cuda_mma::tile<MMA_DIM, MMA_DIM/2, half2, input_layout> Bk;
                ggml_cuda_mma::load_generic(Aq, (const half2 *) &q_shared[buf][0][et*MMA_DIM], N_EMBD_PADDED/2);
                ggml_cuda_mma::load_generic(Bk, (const half2 *) &k_shared[kt*MMA_DIM][et*MMA_DIM], N_EMBD_PADDED/2);
                ggml_cuda_mma::mma(Dqk, Aq, Bk);
            }
#pragma unroll
            for (int l = 0; l < Dqk.ne; ++l) {
                const int head_local = Dqk.get_i(l);
                const int kv_local   = kt*MMA_DIM + Dqk.get_j(l);
                qk_chunk[head_local][kv_local] = Dqk.x[l];
            }
        }

        __syncthreads();

        if (has_next) {
#pragma unroll
            for (int i = tid, j = 0; i < N_Q_CHUNK_VEC; i += THREADS_PER_BLOCK, ++j) {
                const int i_head  = i / (N_EMBD / 4);
                const int i_embd4 = i % (N_EMBD / 4);
                const half2 qh[2] = {make_half2(q_next[j].x, q_next[j].y), make_half2(q_next[j].z, q_next[j].w)};
                ggml_cuda_memcpy_1<sizeof(qh)>(&q_shared[nbuf][i_head][i_embd4*4], qh);
            }
        }

        for (int kv = tid; kv < K_VECS_PER_BLOCK; kv += THREADS_PER_BLOCK) {
            float s = 0.0f;
#pragma unroll
            for (int h = 0; h < HEAD_CHUNK; ++h) {
                const float qk = qk_chunk[h][kv];
                s += (qk > 0.0f ? qk : 0.0f) * w_shared[hc*HEAD_CHUNK + h];
            }
            score_shared[kv] += s;
        }

        __syncthreads();
    }

    for (int i_kv_local = tid; i_kv_local < K_VECS_PER_BLOCK; i_kv_local += THREADS_PER_BLOCK) {
        const int i_kv = start_kv + i_kv_local;
        if (i_kv < n_kv) {
            const half  * m_base   = (const half *) ((const char *) M + i_batch*nbm1 + (i_stream%nem3)*nbm3);
            float       * dst_base = (float *) ((char *) dst + i_batch*nb1 + i_stream*nb3);
            dst_base[i_kv] = score_shared[i_kv_local] + __half2float(m_base[i_kv]);
        }
    }
}

// TODO there is one ugly assumption used in this kernel - that WARP_SIZE is equal to 32
// thanks to that one warp operating on float4 processes whole indexer K/Q vectors
// 32 * 4 = 128 (N_EMBD)

template <int WARPS_PER_BLOCK, int K_VECS_PER_BLOCK, int64_t N_EMBD, int64_t N_HEAD, ggml_type TYPE_K>
static __global__ void lightning_indexer_kernel_vec(
        const float * Q, const char * K, const float * W, const half * M, float * dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        int64_t nem3,
        bool is_range_mask = false
    ) {

    GGML_UNUSED_VARS(n_stream, n_batch, nb2, nbk1, nbw2, nbm2);
    constexpr int K_VECS_PER_WARP = K_VECS_PER_BLOCK / WARPS_PER_BLOCK;
    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * WARP_SIZE;

    const int i_batch  = blockIdx.y;
    const int i_stream = blockIdx.z;
    const int i_warp   = threadIdx.y;
    const int i_lane   = threadIdx.x;
    const int tid      = i_warp * WARP_SIZE + i_lane;

    // each warp processes K_VECS_PER_WARP K vectors
    const int start_kv_block = blockIdx.x * K_VECS_PER_BLOCK;
    const int start_kv = start_kv_block + i_warp * K_VECS_PER_WARP;

    const char  * q_base = (const char  *)                 Q + i_batch*nbq2 + i_stream*nbq3;
    const float * w_base = (const float *) ((const char *) W + i_batch*nbw1 + i_stream*nbw3);

    // phase 1 - load (and dequantize if needed) K to registers

    float4 k_reg_f[K_VECS_PER_WARP];

    if constexpr (TYPE_K == GGML_TYPE_F32) {
        // direct copy of float4
#pragma unroll
        for (int k = 0; k < K_VECS_PER_WARP; ++k) {
            int i_kv = start_kv + k;
            if (i_kv < n_kv) {
                const float4 * k_base = (const float4 *) ((const char *) K + i_kv*nbk2 + i_stream*nbk3);
                k_reg_f[k] = k_base[i_lane];
            } else {
                k_reg_f[k] = make_float4(0, 0, 0, 0);
            }
        }
    } else {
        // dequantize remaining types to float
        constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, float, 4>();
#pragma unroll
        for (int k = 0; k < K_VECS_PER_WARP; ++k) {
            int i_kv = start_kv + k;
            if (i_kv < n_kv) {
                const void * k_base = (const void *) ((const char *) K + i_kv*nbk2 + i_stream*nbk3);
                dequantize_k(k_base, &k_reg_f[k], i_lane * 4);
            } else {
                k_reg_f[k] = make_float4(0, 0, 0, 0);
            }
        }
    }

    float score_k[K_VECS_PER_WARP] = { 0.0f };

    // load weights and Q only for N_HEAD_INNER heads at once to reduce shared memory usage
    constexpr int N_HEAD_INNER = N_HEAD / 4;

    for (int i_head_0 = 0; i_head_0 < N_HEAD; i_head_0 += N_HEAD_INNER) {
        // phase 2 - load weights and Q to shared memory

        __shared__ float  w_shared[N_HEAD_INNER];
        __shared__ float4 q_shared_f[N_HEAD_INNER][N_EMBD / 4];

        if (tid < N_HEAD_INNER) {
            w_shared[tid] = w_base[i_head_0 + tid];
        }

        constexpr int n_q = N_HEAD_INNER * (N_EMBD / 4);
#pragma unroll
        for (int i_q = tid; i_q < n_q; i_q += THREADS_PER_BLOCK) {
            const int i_head_inner = i_q / (N_EMBD / 4);
            const int i_head = i_head_0 + i_head_inner;
            const int i_embd = i_q % (N_EMBD / 4);
            q_shared_f[i_head_inner][i_embd] = *(const float4 *) (q_base + i_head*nbq1 + i_embd*sizeof(float4));
        }

        __syncthreads();

        // phase 3 - calculate lightning indexer scores

        for (int i_head_inner = 0; i_head_inner < N_HEAD_INNER; ++i_head_inner) {
            const float w_val = w_shared[i_head_inner];
            float qk[K_VECS_PER_WARP] = { 0.0f };

            // dot product of floats
            const float4 q_vec = q_shared_f[i_head_inner][i_lane];

#pragma unroll
            for (int k = 0; k < K_VECS_PER_WARP; ++k) {
                ggml_cuda_mad(qk[k], q_vec.x, k_reg_f[k].x);
                ggml_cuda_mad(qk[k], q_vec.y, k_reg_f[k].y);
                ggml_cuda_mad(qk[k], q_vec.z, k_reg_f[k].z);
                ggml_cuda_mad(qk[k], q_vec.w, k_reg_f[k].w);
            }

#pragma unroll
            for (int k = 0; k < K_VECS_PER_WARP; ++k) {
                float sum = warp_reduce_sum<WARP_SIZE, true>(qk[k]);

                // ReLU, weight
                if (i_lane == 0) {
                    sum = (sum > 0.0f) ? sum : 0.0f;
                    score_k[k] += sum * w_val;
                }
            }
        }

        __syncthreads();
    }

    // phase 4 - store outputs to shared memory

    __shared__ float dst_shared[K_VECS_PER_BLOCK];

    if (i_lane == 0) {
#pragma unroll
        for (int k = 0; k < K_VECS_PER_WARP; ++k) {
            dst_shared[i_warp * K_VECS_PER_WARP + k] = score_k[k];
        }
    }

    __syncthreads();

    // phase 5 - write from shared memory to VRAM in coalesced manner

    if (tid < K_VECS_PER_BLOCK) {
        int i_kv = start_kv_block + tid;
        if (i_kv < n_kv) {
            float * dst_base = (float *) ((char *) dst + i_batch*nb1 + i_stream*nb3);
            if (is_range_mask) {
                const int32_t * mr = (const int32_t *) ((const char *) M + i_batch*nbm1 + (i_stream%nem3)*nbm3);
                dst_base[i_kv] = (i_kv >= __ldg(mr) && i_kv < __ldg(mr + 1)) ? dst_shared[tid] : -INFINITY;
            } else {
                const half * m_base = (const half *) ((const char *) M + i_batch*nbm1 + (i_stream%nem3)*nbm3);
                dst_base[i_kv] = dst_shared[tid] + __half2float(m_base[i_kv]);
            }
        }
    }
}

// Fused GET_ROWS(F16 or F8_E4M3 pooled K, pool_cells) + constant FILL(weights) + LIGHTNING_INDEXER(n_embd=128, n_head=4).
// Reads F16/FP8 rows directly once (shared across n_batch tokens for MTP verify), avoiding the F32
// materialization buffer and cutting barriers from 8 to 2 per token.
template <int WARPS_PER_BLOCK, int K_VECS_PER_BLOCK, bool IS_FP8>
static __global__ void lightning_indexer_kernel_vec_f16_indexed(
        const char    * __restrict__ Q,
        const char    * __restrict__ K_src,
        const int32_t * __restrict__ idxs,
        const char    * __restrict__ M,
        float         * __restrict__ dst,
        float w_val,
        int n_batch, int64_t n_kv,
        size_t nb1,
        size_t nbq1, size_t nbq2,
        size_t nbk1,
        size_t nbm1,
        bool is_range_mask) {
    constexpr int K_VECS_PER_WARP   = K_VECS_PER_BLOCK / WARPS_PER_BLOCK;
    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * WARP_SIZE;

    const int i_warp = threadIdx.y;
    const int i_lane = threadIdx.x;
    const int tid    = i_warp * WARP_SIZE + i_lane;

    const int64_t start_kv_block = int64_t(blockIdx.x) * K_VECS_PER_BLOCK;
    const int64_t start_kv       = start_kv_block + i_warp * K_VECS_PER_WARP;

    float4 k_reg_f[K_VECS_PER_WARP];
    #pragma unroll
    for (int k = 0; k < K_VECS_PER_WARP; ++k) {
        const int64_t i_kv = start_kv + k;
        if (i_kv < n_kv) {
            const int32_t row = __ldg(idxs + i_kv);
            if constexpr (IS_FP8) {
                const uint32_t * k_ptr = reinterpret_cast<const uint32_t *>(K_src + int64_t(row) * nbk1);
                const uint32_t u4 = __ldg(k_ptr + i_lane);
                half2 hlo, hhi;
                no_fp8_e4m3x4_to_half2x2_raw(u4, hlo, hhi);
                const float2 lo = __half22float2(hlo);
                const float2 hi = __half22float2(hhi);
                k_reg_f[k] = make_float4(lo.x, lo.y, hi.x, hi.y);
            } else {
                const uint2 * k_ptr = reinterpret_cast<const uint2 *>(K_src + int64_t(row) * nbk1);
                const uint2 h4 = __ldg(k_ptr + i_lane);
                const float2 lo = __half22float2(*reinterpret_cast<const half2 *>(&h4.x));
                const float2 hi = __half22float2(*reinterpret_cast<const half2 *>(&h4.y));
                k_reg_f[k] = make_float4(lo.x, lo.y, hi.x, hi.y);
            }
        } else {
            k_reg_f[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }

    __shared__ float4 q_shared_f[4][32];
    __shared__ float  dst_shared[K_VECS_PER_BLOCK];

    for (int i_batch = 0; i_batch < n_batch; ++i_batch) {
        const char * q_base = Q + int64_t(i_batch) * nbq2;
        if (tid < 128) {
            const int i_head = tid >> 5;
            const int i_embd = tid & 31;
            q_shared_f[i_head][i_embd] = __ldg(reinterpret_cast<const float4 *>(q_base + int64_t(i_head) * nbq1) + i_embd);
        }
        __syncthreads();

        float score_k[K_VECS_PER_WARP];
        #pragma unroll
        for (int k = 0; k < K_VECS_PER_WARP; ++k) {
            score_k[k] = 0.0f;
        }

        #pragma unroll
        for (int i_head = 0; i_head < 4; ++i_head) {
            const float4 q_vec = q_shared_f[i_head][i_lane];
            float qk[K_VECS_PER_WARP];
            #pragma unroll
            for (int k = 0; k < K_VECS_PER_WARP; ++k) {
                qk[k] = 0.0f;
                ggml_cuda_mad(qk[k], q_vec.x, k_reg_f[k].x);
                ggml_cuda_mad(qk[k], q_vec.y, k_reg_f[k].y);
                ggml_cuda_mad(qk[k], q_vec.z, k_reg_f[k].z);
                ggml_cuda_mad(qk[k], q_vec.w, k_reg_f[k].w);
            }
            #pragma unroll
            for (int k = 0; k < K_VECS_PER_WARP; ++k) {
                float sum = warp_reduce_sum<WARP_SIZE, true>(qk[k]);
                if (i_lane == 0) {
                    sum = (sum > 0.0f) ? sum : 0.0f;
                    score_k[k] += sum * w_val;
                }
            }
        }

        if (i_lane == 0) {
            #pragma unroll
            for (int k = 0; k < K_VECS_PER_WARP; ++k) {
                dst_shared[i_warp * K_VECS_PER_WARP + k] = score_k[k];
            }
        }
        __syncthreads();

        if (tid < K_VECS_PER_BLOCK) {
            const int64_t i_kv = start_kv_block + tid;
            if (i_kv < n_kv) {
                float * dst_base = reinterpret_cast<float *>(reinterpret_cast<char *>(dst) + int64_t(i_batch) * nb1);
                if (is_range_mask) {
                    const int32_t * mr = reinterpret_cast<const int32_t *>(M + int64_t(i_batch) * nbm1);
                    dst_base[i_kv] = (i_kv >= __ldg(mr) && i_kv < __ldg(mr + 1)) ? dst_shared[tid] : -INFINITY;
                } else {
                    const half * m_base = reinterpret_cast<const half *>(M + int64_t(i_batch) * nbm1);
                    dst_base[i_kv] = dst_shared[tid] + __half2float(__ldg(m_base + i_kv));
                }
            }
        }
        if (i_batch + 1 < n_batch) {
            __syncthreads();
        }
    }
    GGML_UNUSED(THREADS_PER_BLOCK);
}

// NV130 (sm_60) 16-lane half-warp HFMA2 indexed lightning indexer (F16 K, n_embd=128, n_head=4).
// Each 16-lane half-warp loads 1 full 256B K row per LDG.128 (uint4 = 4 half2/lane), keeps K in half2
// registers across batches, stages Q[4][128] in 1 KB SMEM while K loads are in flight, and uses a
// 7-SHFL 4-head segmented butterfly reduction (5.7x fewer SHFLs/key/warp vs 32-lane FP32 path).
template <int WARPS_PER_BLOCK, int K_PER_HW>
static __global__ void __launch_bounds__(WARPS_PER_BLOCK * 32)
lightning_indexer_kernel_vec_f16_indexed_hfma2_sm60(
        const char    * __restrict__ Q,
        const char    * __restrict__ K_src,
        const int32_t * __restrict__ idxs,
        const char    * __restrict__ M,
        float         * __restrict__ dst,
        float w_val,
        int n_batch, int64_t n_kv,
        size_t nb1,
        size_t nbq1, size_t nbq2,
        size_t nbk1,
        size_t nbm1,
        bool is_range_mask) {
#if NV130
    constexpr int HWARPS_PER_BLOCK = WARPS_PER_BLOCK * 2;
    constexpr int K_VECS_PER_BLOCK = HWARPS_PER_BLOCK * K_PER_HW;

    const int i_warp = threadIdx.y;
    const int i_lane = threadIdx.x;
    const int tid    = i_warp * 32 + i_lane;
    const int hw     = (i_warp << 1) | (i_lane >> 4);
    const int hl     = i_lane & 15;

    const int64_t start_kv_block = int64_t(blockIdx.x) * K_VECS_PER_BLOCK;
    const int64_t start_kv_hw    = start_kv_block + hw * K_PER_HW;

    int32_t r0_single = 0;
    int32_t r1_single = (int32_t) n_kv;
    const bool single_range = (n_batch == 1) && is_range_mask;
    if (single_range) {
        const int32_t * mr = reinterpret_cast<const int32_t *>(M);
        r0_single = __ldg(mr);
        r1_single = __ldg(mr + 1);
        if (start_kv_block >= r1_single || start_kv_block + K_VECS_PER_BLOCK <= r0_single) {
            if (tid < K_VECS_PER_BLOCK) {
                const int64_t i_kv = start_kv_block + tid;
                if (i_kv < n_kv) {
                    dst[i_kv] = -INFINITY;
                }
            }
            return;
        }
    }

    // Issue all K LDG.128 loads first so HBM2 latency overlaps Q->SMEM staging.
    uint4 k_u4[K_PER_HW];
    #pragma unroll
    for (int k = 0; k < K_PER_HW; ++k) {
        const int64_t i_kv = start_kv_hw + k;
        if (i_kv < n_kv && (!single_range || (i_kv >= r0_single && i_kv < r1_single))) {
            const int32_t row = __ldg(idxs + i_kv);
            const uint4 * kp = reinterpret_cast<const uint4 *>(K_src + int64_t(row) * nbk1);
            k_u4[k] = __ldg(kp + hl);
        } else {
            k_u4[k] = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    __shared__ alignas(16) uint4 q_sh[4][16];
    __shared__ float dst_shared[K_VECS_PER_BLOCK];

    for (int i_batch = 0; i_batch < n_batch; ++i_batch) {
        const char * q_base = Q + int64_t(i_batch) * nbq2;
        if (tid < 128) {
            const int i_head = tid >> 5;
            const int i_u2   = tid & 31;
            const float4 qf  = __ldg(reinterpret_cast<const float4 *>(q_base + int64_t(i_head) * nbq1) + i_u2);
            const half2  h0  = __float22half2_rn(make_float2(qf.x, qf.y));
            const half2  h1  = __float22half2_rn(make_float2(qf.z, qf.w));
            uint2 u2;
            u2.x = *reinterpret_cast<const uint32_t *>(&h0);
            u2.y = *reinterpret_cast<const uint32_t *>(&h1);
            reinterpret_cast<uint2 *>(q_sh[i_head])[i_u2] = u2;
        }
        __syncthreads();

        const uint4 q0 = q_sh[0][hl];
        const uint4 q1 = q_sh[1][hl];
        const uint4 q2 = q_sh[2][hl];
        const uint4 q3 = q_sh[3][hl];

        const half2 qh00 = *reinterpret_cast<const half2 *>(&q0.x), qh01 = *reinterpret_cast<const half2 *>(&q0.y),
                    qh02 = *reinterpret_cast<const half2 *>(&q0.z), qh03 = *reinterpret_cast<const half2 *>(&q0.w);
        const half2 qh10 = *reinterpret_cast<const half2 *>(&q1.x), qh11 = *reinterpret_cast<const half2 *>(&q1.y),
                    qh12 = *reinterpret_cast<const half2 *>(&q1.z), qh13 = *reinterpret_cast<const half2 *>(&q1.w);
        const half2 qh20 = *reinterpret_cast<const half2 *>(&q2.x), qh21 = *reinterpret_cast<const half2 *>(&q2.y),
                    qh22 = *reinterpret_cast<const half2 *>(&q2.z), qh23 = *reinterpret_cast<const half2 *>(&q2.w);
        const half2 qh30 = *reinterpret_cast<const half2 *>(&q3.x), qh31 = *reinterpret_cast<const half2 *>(&q3.y),
                    qh32 = *reinterpret_cast<const half2 *>(&q3.z), qh33 = *reinterpret_cast<const half2 *>(&q3.w);

        const bool odd = (hl & 1) != 0;
        const bool hi2 = (hl & 2) != 0;

        #pragma unroll
        for (int k = 0; k < K_PER_HW; ++k) {
            const half2 k0 = *reinterpret_cast<const half2 *>(&k_u4[k].x);
            const half2 k1 = *reinterpret_cast<const half2 *>(&k_u4[k].y);
            const half2 k2 = *reinterpret_cast<const half2 *>(&k_u4[k].z);
            const half2 k3 = *reinterpret_cast<const half2 *>(&k_u4[k].w);

            half2 a0 = __hmul2(qh00, k0); a0 = __hfma2(qh01, k1, a0); a0 = __hfma2(qh02, k2, a0); a0 = __hfma2(qh03, k3, a0);
            half2 a1 = __hmul2(qh10, k0); a1 = __hfma2(qh11, k1, a1); a1 = __hfma2(qh12, k2, a1); a1 = __hfma2(qh13, k3, a1);
            half2 a2 = __hmul2(qh20, k0); a2 = __hfma2(qh21, k1, a2); a2 = __hfma2(qh22, k2, a2); a2 = __hfma2(qh23, k3, a2);
            half2 a3 = __hmul2(qh30, k0); a3 = __hfma2(qh31, k1, a3); a3 = __hfma2(qh32, k2, a3); a3 = __hfma2(qh33, k3, a3);

            const float2 f0 = __half22float2(a0); const float s0 = f0.x + f0.y;
            const float2 f1 = __half22float2(a1); const float s1 = f1.x + f1.y;
            const float2 f2 = __half22float2(a2); const float s2 = f2.x + f2.y;
            const float2 f3 = __half22float2(a3); const float s3 = f3.x + f3.y;

            const float p01 = (odd ? s1 : s0) + __shfl_xor_sync(0xffffffffu, odd ? s0 : s1, 1);
            const float p23 = (odd ? s3 : s2) + __shfl_xor_sync(0xffffffffu, odd ? s2 : s3, 1);
            float qsum = (hi2 ? p23 : p01) + __shfl_xor_sync(0xffffffffu, hi2 ? p01 : p23, 2);
            qsum += __shfl_xor_sync(0xffffffffu, qsum, 4);
            qsum += __shfl_xor_sync(0xffffffffu, qsum, 8);
            qsum = fmaxf(qsum, 0.0f);
            qsum += __shfl_xor_sync(0xffffffffu, qsum, 1);
            qsum += __shfl_xor_sync(0xffffffffu, qsum, 2);

            if (hl == 0) {
                dst_shared[hw * K_PER_HW + k] = qsum * w_val;
            }
        }
        __syncthreads();

        if (tid < K_VECS_PER_BLOCK) {
            const int64_t i_kv = start_kv_block + tid;
            if (i_kv < n_kv) {
                float * dst_base = reinterpret_cast<float *>(reinterpret_cast<char *>(dst) + int64_t(i_batch) * nb1);
                if (is_range_mask) {
                    const int32_t * mr = reinterpret_cast<const int32_t *>(M + int64_t(i_batch) * nbm1);
                    const int32_t lo = single_range ? r0_single : __ldg(mr);
                    const int32_t hi = single_range ? r1_single : __ldg(mr + 1);
                    dst_base[i_kv] = (i_kv >= lo && i_kv < hi) ? dst_shared[tid] : -INFINITY;
                } else {
                    const half * m_base = reinterpret_cast<const half *>(M + int64_t(i_batch) * nbm1);
                    dst_base[i_kv] = dst_shared[tid] + __half2float(__ldg(m_base + i_kv));
                }
            }
        }
        if (i_batch + 1 < n_batch) {
            __syncthreads();
        }
    }
#else
    GGML_UNUSED_VARS(Q, K_src, idxs, M, dst, w_val, n_batch, n_kv, nb1, nbq1, nbq2, nbk1, nbm1, is_range_mask);
#endif
}

// one block scores a tile of K_VECS_PER_BLOCK keys against TOKENS_PER_BLOCK tokens: the keys are
// staged in half precision and the queries of every head in float, each thread owns KEYS_PER_THREAD
// keys for one token, a warp shares its token so the query reads are broadcasts, and every key
// element is widened once for all heads, so no dot product needs a cross thread reduction
template <int WARPS_PER_BLOCK, int K_VECS_PER_BLOCK, int64_t N_EMBD, int64_t N_HEAD, ggml_type TYPE_K>
static __global__ void lightning_indexer_kernel_tile(
        const float * Q, const char * K, const float * W, const half * M, float * dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        int64_t nem3,
        bool is_range_mask = false
    ) {

    GGML_UNUSED_VARS(n_stream, nb2, nbk1, nbw2, nbm2);
    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * WARP_SIZE;
    constexpr int TOKENS_PER_BLOCK  = LIGHTNING_INDEXER_TILE_TOKENS;
    constexpr int KEY_LANES         = THREADS_PER_BLOCK / TOKENS_PER_BLOCK;
    constexpr int KEYS_PER_THREAD   = K_VECS_PER_BLOCK / KEY_LANES;
    constexpr int N_EMBD_H2         = N_EMBD / 2;
    constexpr int HEADS_PER_PASS    = N_HEAD < LIGHTNING_INDEXER_TILE_HEADS_PER_PASS ? N_HEAD : LIGHTNING_INDEXER_TILE_HEADS_PER_PASS;

    static_assert(THREADS_PER_BLOCK % TOKENS_PER_BLOCK == 0, "threads must cover the token tile");
    static_assert(K_VECS_PER_BLOCK % KEY_LANES == 0, "key lanes must cover the key tile");
    static_assert(N_HEAD % HEADS_PER_PASS == 0, "head passes must cover the heads");

    const int tid         = threadIdx.y * WARP_SIZE + threadIdx.x;
    const int start_kv    = blockIdx.x * K_VECS_PER_BLOCK;
    const int start_batch = blockIdx.y * TOKENS_PER_BLOCK;
    const int i_stream    = blockIdx.z;

    // the row padding keeps the keys of consecutive threads in distinct banks
    __shared__ half2 k_shared[K_VECS_PER_BLOCK][N_EMBD_H2 + 1];
#if NV130
    // Keep Q in registers on GP100 (broadcast via __shfl_sync) and avoid q_shared:
    // drops SMEM 33.2KB -> 16.8KB (3 CTAs/SM), REG:40, 2x HFMA2.
#else
    __shared__ float2 q_shared[HEADS_PER_PASS][TOKENS_PER_BLOCK][N_EMBD_H2];
#endif
    __shared__ float w_shared[N_HEAD][TOKENS_PER_BLOCK];

    // phase 1 - stage the key tile four elements at a time, rows past n_kv are zero

#pragma unroll
    for (int i = tid; i < K_VECS_PER_BLOCK * (N_EMBD / 4); i += THREADS_PER_BLOCK) {
        const int r  = i / (N_EMBD / 4);
        const int c4 = i % (N_EMBD / 4);

        half2 lo = make_half2(0.0f, 0.0f);
        half2 hi = lo;
        if (start_kv + r < n_kv) {
            const char * k_row = K + (start_kv + r)*nbk2 + i_stream*nbk3;
            if constexpr (TYPE_K == GGML_TYPE_F16) {
                lo = ((const half2 *) k_row)[2*c4 + 0];
                hi = ((const half2 *) k_row)[2*c4 + 1];
            } else {
                float4 v;
                if constexpr (TYPE_K == GGML_TYPE_F32) {
                    v = ((const float4 *) k_row)[c4];
                } else {
                    constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, float, 4>();
                    dequantize_k(k_row, &v, c4 * 4);
                }
                lo = make_half2(v.x, v.y);
                hi = make_half2(v.z, v.w);
            }
        }

        k_shared[r][2*c4 + 0] = lo;
        k_shared[r][2*c4 + 1] = hi;
    }

    // phase 2 - stage the weights of every head, tokens past n_batch are zero

    if (tid < N_HEAD * TOKENS_PER_BLOCK) {
        const int h = tid / TOKENS_PER_BLOCK;
        const int r = tid % TOKENS_PER_BLOCK;
        w_shared[h][r] = start_batch + r < n_batch ?
            ((const float *) ((const char *) W + (start_batch + r)*nbw1 + i_stream*nbw3))[h] : 0.0f;
    }

    const int kl = tid % KEY_LANES;
    const int tl = tid / KEY_LANES;

    float qk[N_HEAD][KEYS_PER_THREAD] = { { 0.0f } };

#if NV130
    // Preload Q into half2 registers (2 half2/lane/head when KEY_LANES==32 && N_EMBD==128).
    // Fallback to shared-Q is avoided by static check below; here HEADS_PER_PASS==N_HEAD.
    if constexpr (KEY_LANES == 32 && N_EMBD == 128 && HEADS_PER_PASS == N_HEAD) {
        half2 q0_r[N_HEAD];
        half2 q1_r[N_HEAD];
#pragma unroll
        for (int h = 0; h < N_HEAD; ++h) {
            if (start_batch + tl < n_batch) {
                const float4 fv = *(const float4 *) ((const char *) Q + h*nbq1 + (start_batch + tl)*nbq2 + i_stream*nbq3 + kl*sizeof(float4));
                q0_r[h] = __float22half2_rn(make_float2(fv.x, fv.y));
                q1_r[h] = __float22half2_rn(make_float2(fv.z, fv.w));
            } else {
                q0_r[h] = __float2half2_rn(0.0f);
                q1_r[h] = __float2half2_rn(0.0f);
            }
        }
        __syncthreads();

#pragma unroll
        for (int c0 = 0; c0 < N_EMBD_H2; c0 += 16) {
            half2 qk_h2[N_HEAD][KEYS_PER_THREAD];
#pragma unroll
            for (int h = 0; h < N_HEAD; ++h) {
#pragma unroll
                for (int j = 0; j < KEYS_PER_THREAD; ++j) {
                    qk_h2[h][j] = __float2half2_rn(0.0f);
                }
            }
#pragma unroll
            for (int dc = 0; dc < 16; ++dc) {
                const int c        = c0 + dc;
                const int src_lane = c >> 1;
                const int is_hi    = c & 1;
                half2 k_val[KEYS_PER_THREAD];
#pragma unroll
                for (int j = 0; j < KEYS_PER_THREAD; ++j) {
                    k_val[j] = k_shared[kl + j*KEY_LANES][c];
                }
#pragma unroll
                for (int h = 0; h < N_HEAD; ++h) {
                    const half2 q_val = __shfl_sync(0xffffffffu, is_hi ? q1_r[h] : q0_r[h], src_lane);
#pragma unroll
                    for (int j = 0; j < KEYS_PER_THREAD; ++j) {
                        qk_h2[h][j] = __hfma2(k_val[j], q_val, qk_h2[h][j]);
                    }
                }
            }
#pragma unroll
            for (int h = 0; h < N_HEAD; ++h) {
#pragma unroll
                for (int j = 0; j < KEYS_PER_THREAD; ++j) {
                    const float2 qf = __half22float2(qk_h2[h][j]);
                    qk[h][j] += qf.x + qf.y;
                }
            }
        }
    } else
#endif
    {
#pragma unroll
    for (int h0 = 0; h0 < N_HEAD; h0 += HEADS_PER_PASS) {
        // the previous pass is fully consumed before its queries are replaced
        if (h0 > 0) {
            __syncthreads();
        }

        // phase 3 - stage the queries of the heads of this pass, tokens past n_batch are zero

#if !NV130
#pragma unroll
        for (int i = tid; i < HEADS_PER_PASS * TOKENS_PER_BLOCK * (N_EMBD / 4); i += THREADS_PER_BLOCK) {
            const int h  = i / (TOKENS_PER_BLOCK * (N_EMBD / 4));
            const int r  = i / (N_EMBD / 4) % TOKENS_PER_BLOCK;
            const int c4 = i % (N_EMBD / 4);

            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (start_batch + r < n_batch) {
                v = *(const float4 *) ((const char *) Q + (h0 + h)*nbq1 + (start_batch + r)*nbq2 + i_stream*nbq3 + c4*sizeof(float4));
            }

            q_shared[h][r][2*c4 + 0] = make_float2(v.x, v.y);
            q_shared[h][r][2*c4 + 1] = make_float2(v.z, v.w);
        }

        __syncthreads();

        // phase 4 - float products of the widened keys for the heads of this pass

#pragma unroll 8
        for (int c = 0; c < N_EMBD_H2; ++c) {
            float2 k_val[KEYS_PER_THREAD];
#pragma unroll
            for (int j = 0; j < KEYS_PER_THREAD; ++j) {
                k_val[j] = __half22float2(k_shared[kl + j*KEY_LANES][c]);
            }
#pragma unroll
            for (int h = 0; h < HEADS_PER_PASS; ++h) {
                const float2 q_val = q_shared[h][tl][c];
#pragma unroll
                for (int j = 0; j < KEYS_PER_THREAD; ++j) {
                    qk[h0 + h][j] = fmaf(k_val[j].x, q_val.x, qk[h0 + h][j]);
                    qk[h0 + h][j] = fmaf(k_val[j].y, q_val.y, qk[h0 + h][j]);
                }
            }
        }
#endif
    }
    }

    // phase 5 - ReLU, weight, add the mask and write, consecutive threads write consecutive keys

    float score[KEYS_PER_THREAD] = { 0.0f };

#pragma unroll
    for (int h = 0; h < N_HEAD; ++h) {
#pragma unroll
        for (int j = 0; j < KEYS_PER_THREAD; ++j) {
            score[j] += fmaxf(qk[h][j], 0.0f) * w_shared[h][tl];
        }
    }

    const int i_batch = start_batch + tl;
    if (i_batch >= n_batch) {
        return;
    }

    float * dst_base = (float *) ((char *) dst + i_batch*nb1 + i_stream*nb3);

    if (is_range_mask) {
        const int32_t * mr = (const int32_t *) ((const char *) M + i_batch*nbm1 + (i_stream%nem3)*nbm3);
        const int lo = __ldg(mr);
        const int hi = __ldg(mr + 1);
#pragma unroll
        for (int j = 0; j < KEYS_PER_THREAD; ++j) {
            const int i_kv = start_kv + kl + j*KEY_LANES;
            if (i_kv < n_kv) {
                dst_base[i_kv] = (i_kv >= lo && i_kv < hi) ? score[j] : -INFINITY;
            }
        }
    } else {
        const half * m_base = (const half *) ((const char *) M + i_batch*nbm1 + (i_stream%nem3)*nbm3);
#pragma unroll
        for (int j = 0; j < KEYS_PER_THREAD; ++j) {
            const int i_kv = start_kv + kl + j*KEY_LANES;
            if (i_kv < n_kv) {
                dst_base[i_kv] = score[j] + __half2float(m_base[i_kv]);
            }
        }
    }
}

// NV130 (sm_60) Resident-K Paired-Key .H0_H0/.H1_H1 tile kernel for N_EMBD=128, N_HEAD=4, n_batch>=32.
// 16x16 threads (256), 64 tokens x 64 keys per CTA (TPT=4, 4 keys/thread as 2 paired half2s).
// Resident k_smem[128][32] half2 (16 KB) + q_smem[64][4] uint4 (4 KB) = 20 KB SMEM (3 CTAs/SM, REG:80, STACK:0).
// Flushes half2 accumulators to FP32 every 32 dims (chunk32) to match FP32 test accuracy.
template <ggml_type TYPE_K, bool IS_RANGE_MASK>
static __global__ void __launch_bounds__(256, 3) lightning_indexer_kernel_tile_t64_sm60(
        const float * __restrict__ Q,
        const char  * __restrict__ K,
        const float * __restrict__ W,
        const half  * __restrict__ M,
        float       * __restrict__ dst,
        const int64_t n_stream,
        const int64_t n_batch,
        const int64_t n_kv,
        const size_t  nb1,  const size_t nb2,  const size_t nb3,
        const size_t  nbq1, const size_t nbq2, const size_t nbq3,
        const size_t  nbk1, const size_t nbk2, const size_t nbk3,
        const size_t  nbw1, const size_t nbw2, const size_t nbw3,
        const size_t  nbm1, const size_t nbm2, const size_t nbm3,
        const int64_t nem3) {
#if NV130
    constexpr int KL_N    = 16;
    constexpr int TL_N    = 16;
    constexpr int THREADS = 256;
    constexpr int TPT     = 4;
    constexpr int TOKENS  = TL_N * TPT;   // 64
    constexpr int K_PAIRS = 32;           // 64 keys as 32 pairs
    constexpr int K_VECS  = K_PAIRS * 2;  // 64
    constexpr int N_EMBD  = 128;
    constexpr int N_HEAD  = 4;
    constexpr int Q_CH_U4 = 4;            // 32 dims per Q chunk (4 x uint4 = 16 half2)

    const int tid         = threadIdx.x;
    const int start_kv    = blockIdx.x * K_VECS;
    const int start_batch = blockIdx.y * TOKENS;
    const int i_stream    = blockIdx.z;
    const int kl          = tid & 15;
    const int tl          = tid >> 4;

    __shared__ alignas(16) half2 k_smem[N_EMBD][K_PAIRS];
    __shared__ alignas(16) uint4 q_smem[TOKENS][Q_CH_U4];

    if constexpr (IS_RANGE_MASK) {
        uint32_t * s_vis = reinterpret_cast<uint32_t *>(q_smem);
        if (tid < TOKENS) {
            const int ib = start_batch + tid;
            bool vis = false;
            if (ib < n_batch) {
                const int32_t * mr = (const int32_t *) ((const char *) M + ib*nbm1 + (i_stream % nem3)*nbm3);
                const int lo = __ldg(mr);
                const int hi = __ldg(mr + 1);
                vis = (lo < hi) && (hi > start_kv) && (lo < start_kv + K_VECS);
            }
            const uint32_t wmask = __ballot_sync(0xffffffffu, vis);
            if ((tid & 31) == 0) {
                s_vis[tid >> 5] = wmask;
            }
        }
        __syncthreads();
        if ((s_vis[0] | s_vis[1]) == 0u) {
#pragma unroll
            for (int t = 0; t < TPT; ++t) {
                const int ib = start_batch + tl + t*TL_N;
                if (ib < n_batch) {
                    float * dst_base = (float *) ((char *) dst + ib*nb1 + i_stream*nb3);
                    const int ik0 = start_kv + kl * 4;
                    if (ik0 + 3 < n_kv && (((uintptr_t) (dst_base + ik0) & 15) == 0)) {
                        *reinterpret_cast<float4 *>(dst_base + ik0) = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
                    } else {
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            if (ik0 + j < n_kv) {
                                dst_base[ik0 + j] = -INFINITY;
                            }
                        }
                    }
                }
            }
            return;
        }
        __syncthreads();
    }

    // Stage FULL K tile ONCE into k_smem[128][32] with 2-row pairing (0 bank conflicts, 0 STS.16)
#pragma unroll
    for (int i = tid; i < K_PAIRS * 32; i += THREADS) {
        const int p  = i >> 5;
        const int d4 = i & 31;
        const int r0 = 2 * p;
        const int r1 = 2 * p + 1;

        if constexpr (TYPE_K == GGML_TYPE_F16) {
            half2 lo0 = __float2half2_rn(0.0f), hi0 = lo0;
            half2 lo1 = lo0, hi1 = lo0;
            if (start_kv + r0 < n_kv) {
                const half2 * k0 = (const half2 *) (K + (start_kv + r0)*nbk2 + i_stream*nbk3);
                lo0 = __ldg(k0 + 2*d4 + 0);
                hi0 = __ldg(k0 + 2*d4 + 1);
            }
            if (start_kv + r1 < n_kv) {
                const half2 * k1 = (const half2 *) (K + (start_kv + r1)*nbk2 + i_stream*nbk3);
                lo1 = __ldg(k1 + 2*d4 + 0);
                hi1 = __ldg(k1 + 2*d4 + 1);
            }
            k_smem[d4 * 4 + 0][p] = make_half2(__low2half(lo0),  __low2half(lo1));
            k_smem[d4 * 4 + 1][p] = make_half2(__high2half(lo0), __high2half(lo1));
            k_smem[d4 * 4 + 2][p] = make_half2(__low2half(hi0),  __low2half(hi1));
            k_smem[d4 * 4 + 3][p] = make_half2(__high2half(hi0), __high2half(hi1));
        } else {
            float4 v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 v1 = v0;
            if (start_kv + r0 < n_kv) {
                const char * k_row0 = K + (start_kv + r0)*nbk2 + i_stream*nbk3;
                if constexpr (TYPE_K == GGML_TYPE_F32) {
                    v0 = __ldg(((const float4 *) k_row0) + d4);
                } else {
                    constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, float, 4>();
                    dequantize_k(k_row0, &v0, d4 * 4);
                }
            }
            if (start_kv + r1 < n_kv) {
                const char * k_row1 = K + (start_kv + r1)*nbk2 + i_stream*nbk3;
                if constexpr (TYPE_K == GGML_TYPE_F32) {
                    v1 = __ldg(((const float4 *) k_row1) + d4);
                } else {
                    constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, float, 4>();
                    dequantize_k(k_row1, &v1, d4 * 4);
                }
            }
            k_smem[d4 * 4 + 0][p] = __float22half2_rn(make_float2(v0.x, v1.x));
            k_smem[d4 * 4 + 1][p] = __float22half2_rn(make_float2(v0.y, v1.y));
            k_smem[d4 * 4 + 2][p] = __float22half2_rn(make_float2(v0.z, v1.z));
            k_smem[d4 * 4 + 3][p] = __float22half2_rn(make_float2(v0.w, v1.w));
        }
    }

    float score[TPT][4];
#pragma unroll
    for (int t = 0; t < TPT; ++t) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            score[t][j] = 0.0f;
        }
    }

#pragma unroll 1
    for (int h = 0; h < N_HEAD; ++h) {
        float qk[TPT][4];
#pragma unroll
        for (int t = 0; t < TPT; ++t) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                qk[t][j] = 0.0f;
            }
        }

#pragma unroll 1
        for (int qch = 0; qch < 4; ++qch) {
            const int u0 = qch * Q_CH_U4;
            if (h > 0 || qch > 0) {
                __syncthreads();
            }
            // Stage 64 tokens x 32 dims of Q for head h (256 uint4s -> 1 per thread)
            {
                const int u = tid & 3;
                const int t = tid >> 2;
                uint4 val = make_uint4(0, 0, 0, 0);
                if (start_batch + t < n_batch) {
                    const float4 * qp = (const float4 *) ((const char *) Q + h*nbq1 + (start_batch + t)*nbq2 + i_stream*nbq3) + (u0 + u) * 2;
                    const float4 f0 = __ldg(qp + 0);
                    const float4 f1 = __ldg(qp + 1);
                    const half2 h0 = __float22half2_rn(make_float2(f0.x, f0.y));
                    const half2 h1 = __float22half2_rn(make_float2(f0.z, f0.w));
                    const half2 h2 = __float22half2_rn(make_float2(f1.x, f1.y));
                    const half2 h3 = __float22half2_rn(make_float2(f1.z, f1.w));
                    val = make_uint4(*reinterpret_cast<const uint32_t *>(&h0),
                                     *reinterpret_cast<const uint32_t *>(&h1),
                                     *reinterpret_cast<const uint32_t *>(&h2),
                                     *reinterpret_cast<const uint32_t *>(&h3));
                }
                q_smem[t][u] = val;
            }
            __syncthreads();

            half2 acc[TPT][2];
#pragma unroll
            for (int t = 0; t < TPT; ++t) {
                acc[t][0] = __float2half2_rn(0.0f);
                acc[t][1] = __float2half2_rn(0.0f);
            }

#pragma unroll
            for (int u = 0; u < Q_CH_U4; ++u) {
                uint4 qu[TPT];
#pragma unroll
                for (int t = 0; t < TPT; ++t) {
                    qu[t] = q_smem[tl + t*TL_N][u];
                }
#pragma unroll
                for (int dp = 0; dp < 4; ++dp) {
                    const int d0 = (u0 + u) * 8 + dp * 2;
                    const uint2 ve = reinterpret_cast<const uint2 *>(k_smem[d0 + 0])[kl];
                    const uint2 vo = reinterpret_cast<const uint2 *>(k_smem[d0 + 1])[kl];
                    const half2 ke0 = *reinterpret_cast<const half2 *>(&ve.x);
                    const half2 ke1 = *reinterpret_cast<const half2 *>(&ve.y);
                    const half2 ko0 = *reinterpret_cast<const half2 *>(&vo.x);
                    const half2 ko1 = *reinterpret_cast<const half2 *>(&vo.y);
#pragma unroll
                    for (int t = 0; t < TPT; ++t) {
                        const half2 qh  = reinterpret_cast<const half2 *>(&qu[t])[dp];
                        const half2 qlo = __low2half2(qh);
                        const half2 qhi = __high2half2(qh);
                        acc[t][0] = __hfma2(ke0, qlo, acc[t][0]);
                        acc[t][1] = __hfma2(ke1, qlo, acc[t][1]);
                        acc[t][0] = __hfma2(ko0, qhi, acc[t][0]);
                        acc[t][1] = __hfma2(ko1, qhi, acc[t][1]);
                    }
                }
            }

#pragma unroll
            for (int t = 0; t < TPT; ++t) {
                const float2 f0 = __half22float2(acc[t][0]);
                const float2 f1 = __half22float2(acc[t][1]);
                qk[t][0] += f0.x;
                qk[t][1] += f0.y;
                qk[t][2] += f1.x;
                qk[t][3] += f1.y;
            }
        }

#pragma unroll
        for (int t = 0; t < TPT; ++t) {
            const int ib = start_batch + tl + t*TL_N;
            const float wv = (ib < n_batch) ?
                __ldg(&((const float *) ((const char *) W + ib*nbw1 + i_stream*nbw3))[h]) : 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                score[t][j] += fmaxf(qk[t][j], 0.0f) * wv;
            }
        }
    }

#pragma unroll
    for (int t = 0; t < TPT; ++t) {
        const int ib = start_batch + tl + t*TL_N;
        if (ib < n_batch) {
            float * dst_base = (float *) ((char *) dst + ib*nb1 + i_stream*nb3);
            const int ik0 = start_kv + kl * 4;
            if constexpr (IS_RANGE_MASK) {
                const int32_t * mr = (const int32_t *) ((const char *) M + ib*nbm1 + (i_stream % nem3)*nbm3);
                const int lo = __ldg(mr);
                const int hi = __ldg(mr + 1);
                if (ik0 + 3 < n_kv && (((uintptr_t) (dst_base + ik0) & 15) == 0)) {
                    *reinterpret_cast<float4 *>(dst_base + ik0) = make_float4(
                        (ik0 + 0 >= lo && ik0 + 0 < hi) ? score[t][0] : -INFINITY,
                        (ik0 + 1 >= lo && ik0 + 1 < hi) ? score[t][1] : -INFINITY,
                        (ik0 + 2 >= lo && ik0 + 2 < hi) ? score[t][2] : -INFINITY,
                        (ik0 + 3 >= lo && ik0 + 3 < hi) ? score[t][3] : -INFINITY);
                } else {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int ik = ik0 + j;
                        if (ik < n_kv) {
                            dst_base[ik] = (ik >= lo && ik < hi) ? score[t][j] : -INFINITY;
                        }
                    }
                }
            } else {
                const half * m_base = (const half *) ((const char *) M + ib*nbm1 + (i_stream % nem3)*nbm3);
                if (ik0 + 3 < n_kv && (((uintptr_t) (dst_base + ik0) & 15) == 0) && (((uintptr_t) (m_base + ik0) & 7) == 0)) {
                    const uint2 m4 = __ldg(reinterpret_cast<const uint2 *>(m_base + ik0));
                    const float2 m01 = __half22float2(*reinterpret_cast<const half2 *>(&m4.x));
                    const float2 m23 = __half22float2(*reinterpret_cast<const half2 *>(&m4.y));
                    *reinterpret_cast<float4 *>(dst_base + ik0) = make_float4(
                        score[t][0] + m01.x, score[t][1] + m01.y, score[t][2] + m23.x, score[t][3] + m23.y);
                } else {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int ik = ik0 + j;
                        if (ik < n_kv) {
                            dst_base[ik] = score[t][j] + __half2float(m_base[ik]);
                        }
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(Q, K, W, M, dst, n_stream, n_batch, n_kv,
                     nb1, nb2, nb3, nbq1, nbq2, nbq3, nbk1, nbk2, nbk3,
                     nbw1, nbw2, nbw3, nbm1, nbm2, nbm3, nem3);
#endif
}

#define LIGHTNING_INDEXER_T64_CASE(K, type_K)                                  \
    if (K->type == (type_K)) {                                                 \
        if (is_range_mask) {                                                   \
            lightning_indexer_kernel_tile_t64_sm60<type_K, true>               \
                <<<grid, 256, 0, ctx.stream()>>>(                              \
                q_d, k_d, w_d, m_d, dst_d,                                     \
                n_stream, n_batch, n_kv,                                       \
                nb1, nb2, nb3,                                                 \
                nbq1, nbq2, nbq3,                                              \
                nbk1, nbk2, nbk3,                                              \
                nbw1, nbw2, nbw3,                                              \
                nbm1, nbm2, nbm3,                                              \
                nem3                                                           \
            );                                                                 \
        } else {                                                               \
            lightning_indexer_kernel_tile_t64_sm60<type_K, false>              \
                <<<grid, 256, 0, ctx.stream()>>>(                              \
                q_d, k_d, w_d, m_d, dst_d,                                     \
                n_stream, n_batch, n_kv,                                       \
                nb1, nb2, nb3,                                                 \
                nbq1, nbq2, nbq3,                                              \
                nbk1, nbk2, nbk3,                                              \
                nbw1, nbw2, nbw3,                                              \
                nbm1, nbm2, nbm3,                                              \
                nem3                                                           \
            );                                                                 \
        }                                                                      \
    } else

#define LIGHTNING_INDEXER_CASE(lightning_indexer_kernel, n_embd, n_head, K, type_K)         \
    if (K->type == (type_K)) {                                                              \
        lightning_indexer_kernel<WARPS_PER_BLOCK, K_VECS_PER_BLOCK, n_embd, n_head, type_K> \
            <<<grid, block, 0, ctx.stream()>>>(                                             \
            q_d, k_d, w_d, m_d, dst_d,                                                      \
            n_stream, n_batch, n_kv,                                                        \
            nb1, nb2, nb3,                                                                  \
            nbq1, nbq2, nbq3,                                                               \
            nbk1, nbk2, nbk3,                                                               \
            nbw1, nbw2, nbw3,                                                               \
            nbm1, nbm2, nbm3,                                                               \
            nem3, is_range_mask                                                             \
        );                                                                                  \
    } else

void ggml_cuda_lightning_indexer(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * w = dst->src[2]; // weights
    const ggml_tensor * m = dst->src[3]; // mask

    const bool is_range_mask = (m->type == GGML_TYPE_I32 && m->ne[0] == 2);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(  q->type == GGML_TYPE_F32);
    GGML_ASSERT(  w->type == GGML_TYPE_F32);
    GGML_ASSERT(  m->type == GGML_TYPE_F16 || is_range_mask);

    GGML_TENSOR_LOCALS(int64_t, neq,  q, ne)
    GGML_TENSOR_LOCALS(size_t,  nbq,  q, nb)
    GGML_TENSOR_LOCALS(int64_t, nek,  k, ne)
    GGML_TENSOR_LOCALS(size_t,  nbk,  k, nb)
    GGML_TENSOR_LOCALS(int64_t, new,  w, ne)
    GGML_TENSOR_LOCALS(size_t,  nbw,  w, nb)
    GGML_TENSOR_LOCALS(int64_t, nem,  m, ne)
    GGML_TENSOR_LOCALS(size_t,  nbm,  m, nb)
    GGML_TENSOR_LOCALS(int64_t, ne, dst, ne)
    GGML_TENSOR_LOCALS(size_t,  nb, dst, nb)

    // input tensor rows must be contiguous
    GGML_ASSERT(nbq0 == ggml_type_size(q->type));
    GGML_ASSERT(nbk0 == ggml_type_size(k->type));
    GGML_ASSERT(nbw0 == ggml_type_size(w->type));
    GGML_ASSERT(nbm0 == ggml_type_size(m->type));

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 == sizeof(float));
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    const int n_embd   = q->ne[0];
    const int n_head   = q->ne[1];
    const int n_batch  = q->ne[2];
    const int n_stream = q->ne[3];
    const int n_kv     = k->ne[2];

    const float *   q_d = (const float *)   q->data;
    const char  *   k_d = (const char  *)   k->data;
    const float *   w_d = (const float *)   w->data;
    const half  *   m_d = (const half  *)   m->data;
    float       * dst_d = (      float *) dst->data;

    const int  device = ggml_cuda_get_device();
    const int  cc     = ggml_cuda_info().devices[device].cc;
    const bool has_tc = ggml_cuda_info().devices[device].has_tensor_cores;

    if (n_embd == 128 && n_head == 64) {
        if ((turing_mma_available(cc, has_tc) || amd_mfma_available(cc) || amd_wmma_available(cc)) && k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_BF16) {
            constexpr int K_VECS_PER_BLOCK = 32;
            constexpr int WARPS_PER_BLOCK  = 4;

            dim3 block(ggml_cuda_info().devices[device].warp_size, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_F8_E4M3)
            GGML_ABORT("fatal error");
        } else {
            // use vector kernel
            constexpr int K_VECS_PER_WARP = 8;
            constexpr int WARPS_PER_BLOCK = 8;
            constexpr int K_VECS_PER_BLOCK = K_VECS_PER_WARP * WARPS_PER_BLOCK;

            dim3 block(32, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_F8_E4M3)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_BF16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_F32)
            GGML_ABORT("fatal error");
        }
    } else if (n_embd == 128 && n_head == 32) {
        if ((turing_mma_available(cc, has_tc) || amd_mfma_available(cc) || amd_wmma_available(cc)) && k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_BF16) {
            constexpr int K_VECS_PER_BLOCK = 32;
            constexpr int WARPS_PER_BLOCK  = 4;

            dim3 block(ggml_cuda_info().devices[device].warp_size, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_F8_E4M3)
            GGML_ABORT("fatal error");
        } else {
            // use vector kernel
            constexpr int K_VECS_PER_WARP = 8;
            constexpr int WARPS_PER_BLOCK = 8;
            constexpr int K_VECS_PER_BLOCK = K_VECS_PER_WARP * WARPS_PER_BLOCK;

            dim3 block(32, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_F8_E4M3)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_BF16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_F32)
            GGML_ABORT("fatal error");
        }
    } else if (n_embd == 128 && n_head == 16) {
        if ((turing_mma_available(cc, has_tc) || amd_mfma_available(cc) || amd_wmma_available(cc)) && k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_BF16) {
            constexpr int K_VECS_PER_BLOCK = 32;
            constexpr int WARPS_PER_BLOCK  = 4;

            dim3 block(ggml_cuda_info().devices[device].warp_size, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_F8_E4M3)
            GGML_ABORT("fatal error");
        } else {
            // use vector kernel
            constexpr int K_VECS_PER_WARP = 8;
            constexpr int WARPS_PER_BLOCK = 8;
            constexpr int K_VECS_PER_BLOCK = K_VECS_PER_WARP * WARPS_PER_BLOCK;

            dim3 block(32, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_F8_E4M3)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_BF16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_F32)
            GGML_ABORT("fatal error");
        }
    } else if (n_embd == 128 && n_head == 4 && n_batch >= LIGHTNING_INDEXER_TILE_TOKENS) {
        // too few heads for a wmma tile, the tile kernel shares the keys across the tokens
        if (nv_is_130(cc) && n_batch >= 32) {
            constexpr int K_VECS_PER_BLOCK = 64;
            constexpr int TOKENS_PER_BLOCK = 64;
            int num_kv_blocks    = (n_kv + K_VECS_PER_BLOCK - 1) / K_VECS_PER_BLOCK;
            int num_batch_blocks = (n_batch + TOKENS_PER_BLOCK - 1) / TOKENS_PER_BLOCK;
            dim3 grid(num_kv_blocks, num_batch_blocks, n_stream);

            LIGHTNING_INDEXER_T64_CASE(k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_T64_CASE(k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_T64_CASE(k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_T64_CASE(k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_T64_CASE(k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_T64_CASE(k, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_T64_CASE(k, GGML_TYPE_F8_E4M3)
            LIGHTNING_INDEXER_T64_CASE(k, GGML_TYPE_BF16)
            LIGHTNING_INDEXER_T64_CASE(k, GGML_TYPE_F32)
            GGML_ABORT("fatal error");
            return;
        }
        constexpr int WARPS_PER_BLOCK = 8;
        constexpr int K_VECS_PER_BLOCK = 64;

        dim3 block(32, WARPS_PER_BLOCK);
        int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
        int num_batch_blocks = (n_batch + LIGHTNING_INDEXER_TILE_TOKENS - 1) / LIGHTNING_INDEXER_TILE_TOKENS;
        dim3 grid(num_kv_blocks, num_batch_blocks, n_stream);

        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_F16)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q4_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q4_1)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q5_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q5_1)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q8_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_F8_E4M3)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_BF16)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_F32)
        GGML_ABORT("fatal error");
    } else if (n_embd == 128 && n_head == 4) {
        // a batch smaller than a token tile, use vector kernel
        constexpr int K_VECS_PER_WARP = 8;
        constexpr int WARPS_PER_BLOCK = 8;
        constexpr int K_VECS_PER_BLOCK = K_VECS_PER_WARP * WARPS_PER_BLOCK;

        dim3 block(32, WARPS_PER_BLOCK);
        int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
        dim3 grid(num_kv_blocks, n_batch, n_stream);

        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_F16)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q4_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q4_1)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q5_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q5_1)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q8_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_F8_E4M3)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_BF16)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_F32)
        GGML_ABORT("fatal error");
    } else {
        GGML_ABORT("fatal error");
    }
}

bool ggml_cuda_lightning_indexer_fused_f16(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * q,
        const ggml_tensor * k_src,
        const ggml_tensor * idxs,
        const ggml_tensor * mask,
        float w_val,
        ggml_tensor * dst) {
    const bool is_fp8        = k_src->type == GGML_TYPE_F8_E4M3;
    const bool is_range_mask = (mask->type == GGML_TYPE_I32 && mask->ne[0] == 2);
    if (q->type != GGML_TYPE_F32 || (k_src->type != GGML_TYPE_F16 && !is_fp8) ||
            idxs->type != GGML_TYPE_I32 || (mask->type != GGML_TYPE_F16 && !is_range_mask) ||
            dst->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t n_embd   = q->ne[0];
    const int64_t n_head   = q->ne[1];
    const int64_t n_batch  = q->ne[2];
    const int64_t n_stream = q->ne[3];
    const int64_t n_kv     = idxs->ne[0];
    if (n_embd != 128 || n_head != 4 || n_batch < 1 || n_batch >= LIGHTNING_INDEXER_TILE_TOKENS ||
            n_stream != 1 || n_kv <= 0) {
        return false;
    }
    if (k_src->ne[0] != 128 || k_src->ne[2] != 1 || k_src->ne[3] != 1 ||
            idxs->ne[1] != 1 || idxs->ne[2] != 1 || idxs->ne[3] != 1) {
        return false;
    }
    const size_t k_elem_sz  = is_fp8 ? 1 : sizeof(half);
    const size_t k_align_sz = is_fp8 ? 4 : 8;
    if (q->nb[0] != sizeof(float) || (q->nb[1] % 16) != 0 || (q->nb[2] % 16) != 0 ||
            ((uintptr_t) q->data % 16) != 0 ||
            k_src->nb[0] != k_elem_sz || (k_src->nb[1] % k_align_sz) != 0 || ((uintptr_t) k_src->data % k_align_sz) != 0 ||
            idxs->nb[0] != sizeof(int32_t) || mask->nb[0] != (is_range_mask ? sizeof(int32_t) : sizeof(half)) ||
            dst->nb[0] != sizeof(float) || dst->nb[0] > dst->nb[1]) {
        return false;
    }
    if (dst->ne[0] != n_kv || dst->ne[1] != n_batch || dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }

    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!is_fp8 && nv_opt_global() && nv_is_130(cc) &&
            (k_src->nb[1] % 16) == 0 && ((uintptr_t) k_src->data % 16) == 0) {
        constexpr int WARPS_PER_BLOCK  = 4;
        constexpr int K_PER_HW         = 4;
        constexpr int K_VECS_PER_BLOCK = WARPS_PER_BLOCK * 2 * K_PER_HW;
        const dim3 block(32, WARPS_PER_BLOCK);
        const dim3 grid((unsigned int) ((n_kv + K_VECS_PER_BLOCK - 1) / K_VECS_PER_BLOCK), 1, 1);
        lightning_indexer_kernel_vec_f16_indexed_hfma2_sm60<WARPS_PER_BLOCK, K_PER_HW><<<grid, block, 0, ctx.stream()>>>(
            (const char *) q->data, (const char *) k_src->data, (const int32_t *) idxs->data,
            (const char *) mask->data, (float *) dst->data, w_val, (int) n_batch, n_kv,
            dst->nb[1], q->nb[1], q->nb[2], k_src->nb[1], mask->nb[1], is_range_mask);
        return true;
    }

    constexpr int WARPS_PER_BLOCK  = 8;
    constexpr int K_VECS_PER_BLOCK = 32;
    const dim3 block(32, WARPS_PER_BLOCK);
    const dim3 grid((unsigned int) ((n_kv + K_VECS_PER_BLOCK - 1) / K_VECS_PER_BLOCK), 1, 1);
    if (is_fp8) {
        lightning_indexer_kernel_vec_f16_indexed<WARPS_PER_BLOCK, K_VECS_PER_BLOCK, true><<<grid, block, 0, ctx.stream()>>>(
            (const char *) q->data,
            (const char *) k_src->data,
            (const int32_t *) idxs->data,
            (const char *) mask->data,
            (float *) dst->data,
            w_val * 256.0f, // compensate 2^-8 factor in no_fp8_e4m3x4_to_half2x2_raw
            (int) n_batch, n_kv,
            dst->nb[1],
            q->nb[1], q->nb[2],
            k_src->nb[1],
            mask->nb[1],
            is_range_mask);
    } else {
        lightning_indexer_kernel_vec_f16_indexed<WARPS_PER_BLOCK, K_VECS_PER_BLOCK, false><<<grid, block, 0, ctx.stream()>>>(
            (const char *) q->data,
            (const char *) k_src->data,
            (const int32_t *) idxs->data,
            (const char *) mask->data,
            (float *) dst->data,
            w_val,
            (int) n_batch, n_kv,
            dst->nb[1],
            q->nb[1], q->nb[2],
            k_src->nb[1],
            mask->nb[1],
            is_range_mask);
    }
    return true;
}

bool ggml_cuda_lightning_indexer_supported(int device, const ggml_tensor * dst) {
    GGML_UNUSED(device);

    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * w = dst->src[2]; // weights
    const ggml_tensor * m = dst->src[3]; // mask

    GGML_TENSOR_LOCALS(int64_t, neq,  q, ne)
    GGML_TENSOR_LOCALS(size_t,  nbq,  q, nb)
    GGML_TENSOR_LOCALS(int64_t, nek,  k, ne)
    GGML_TENSOR_LOCALS(size_t,  nbk,  k, nb)
    GGML_TENSOR_LOCALS(int64_t, new,  w, ne)
    GGML_TENSOR_LOCALS(size_t,  nbw,  w, nb)
    GGML_TENSOR_LOCALS(int64_t, nem,  m, ne)
    GGML_TENSOR_LOCALS(size_t,  nbm,  m, nb)
    GGML_TENSOR_LOCALS(int64_t, ne, dst, ne)
    GGML_TENSOR_LOCALS(size_t,  nb, dst, nb)

    if (neq0 != 128) {
        return false;
    }

    if (neq1 != 64 && neq1 != 32 && neq1 != 16 && neq1 != 4) {
        return false;
    }

    if (m->type == GGML_TYPE_I32 && (nem0 != 2 || neq1 != 4)) {
        return false;
    }

    // alignment checks
    for (const ggml_tensor * t : {q, k}) {
        if (ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                return false;
            }
        }
    }

    switch(k->type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_BF16:
        case GGML_TYPE_F16:
        case GGML_TYPE_F8_E4M3:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q4_0:
            return true;
        default:
            return false;
    }
}
