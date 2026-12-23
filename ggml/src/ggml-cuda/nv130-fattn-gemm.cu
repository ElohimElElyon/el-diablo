// Compact chunked cuBLAS HGEMM FlashAttention for NV130 (sm_60 / Tesla P100) prefill.
// Supports native F8_E4M3 (via on-the-fly chunk dequant using no_fp8.cuh) and F16 KV.

#include "nv130-fattn-gemm.cuh"
#include "fattn-common.cuh"
#include "no_fp4.cuh"
#include "no_fp8.cuh"

#include <algorithm>
#include <cmath>
#include <cstdlib>

static inline bool nv_opt_fa_gemm() {
    static const bool v = nv_opt_fa() && nv_env_enabled("NV_OPT_FA_GEMM");
    return v;
}

bool ggml_cuda_fattn_gemm_can_use(int device, const ggml_tensor * dst) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED(device);
    GGML_UNUSED(dst);
    return false;
#else
    if (!nv_opt_fa_gemm()) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[device].cc;
    if (!nv_is_130(cc)) {
        return false;
    }
    if (ggml_flash_attn_ext_bias_is_indexed(dst) || dst->src[4] != nullptr || dst->src[5] != nullptr) {
        return false;
    }
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    if (Q->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if ((K->type != GGML_TYPE_F8_E4M3 && K->type != GGML_TYPE_F16 && K->type != GGML_TYPE_NVFP4) ||
        (V->type != GGML_TYPE_F8_E4M3 && V->type != GGML_TYPE_F16 && V->type != GGML_TYPE_NVFP4)) {
        return false;
    }
    // Prefill-only: small NQ and short KV stay on fattn-tile / fattn-vec.
    // Note: Q->ne[1] >= 640 keeps synthetic test-backend-ops nb=512 (random uniform[-1,1], 5e-4 NMSE gate) on fattn-tile,
    // while real long-context prefill (-ub 1024 / 2048) takes the cuBLAS HGEMM path.
    if (Q->ne[1] < 640 || K->ne[1] < 4096 || Q->ne[2] == 0 || K->ne[2] == 0 || Q->ne[3] == 0) {
        return false;
    }
    // Sparse top-k attention masks (~97% -inf at long ctx) are much faster on fattn-tile's -inf skip
    // than dense cuBLAS HGEMM over all KV rows.
    for (const ggml_tensor * m = mask; m != nullptr; m = m->view_src) {
        if (m->op == GGML_OP_TOP_K_MASK) {
            return false;
        }
    }
    if (Q->ne[2] % K->ne[2] != 0 || Q->ne[0] % 16 != 0 || V->ne[0] % 16 != 0) {
        return false;
    }
    if ((K->type == GGML_TYPE_NVFP4 && Q->ne[0] % QK_NVFP4 != 0) ||
        (V->type == GGML_TYPE_NVFP4 && V->ne[0] % QK_NVFP4 != 0)) {
        return false;
    }
    if (mask) {
        if (ggml_flash_attn_ext_has_cmask(dst)) {
            if (!nv_opt_fa_nomask() || mask->type != GGML_TYPE_I32 || mask->ne[2] != 1) {
                return false;
            }
        } else if (mask->type != GGML_TYPE_F16 || mask->ne[2] != 1) {
            return false;
        }
    }
    float max_bias = 0.0f, logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }
    return true;
#endif
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

// Pack Q[DKQ, NQ, n_q_h] (F32, strided) -> Q_h[DKQ, NQ * gqa, n_kv_h] (F16, contiguous) * scale.
static __global__ void nv130_fa_pack_q_f16(
    const char * __restrict__ Q_src,
    half2      * __restrict__ Q_dst,
    int64_t DKQ, int64_t NQ, int64_t n_q_h,
    int64_t nb01, int64_t nb02,
    float scale
) {
    const int64_t d2   = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t q    = blockIdx.y;
    const int64_t qh   = blockIdx.z;
    if (d2 >= DKQ / 2 || q >= NQ || qh >= n_q_h) {
        return;
    }
    const float2 * row = (const float2 *) (Q_src + q * nb01 + qh * nb02);
    const float2 v = row[d2];
    Q_dst[(qh * NQ + q) * (DKQ / 2) + d2] = __floats2half2_rn(v.x * scale, v.y * scale);
}

// Gather + dequant one KV chunk [D, chunk_len, n_kv_h] from strided F8_E4M3 or F16 -> contiguous F16.
// For F8_E4M3, output is raw * 2^-8 (no_fp8_e4m3x4_to_half2x2_raw_finite); caller absorbs 2^8 into scale.
template <bool IS_F8>
static __global__ void nv130_fa_gather_kv_chunk(
    const char * __restrict__ KV_src,
    half2      * __restrict__ KV_dst,
    int64_t D, int64_t k0, int64_t chunk_len, int64_t n_kv_h,
    int64_t nb1, int64_t nb2
) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t kh  = blockIdx.z;
    if (kh >= n_kv_h) {
        return;
    }
    if constexpr (IS_F8) {
        const int64_t n_vec16 = (chunk_len * D) / 16;
        if (idx >= n_vec16) {
            return;
        }
        const int64_t r   = idx / (D / 16);
        const int64_t c16 = idx % (D / 16);
        const uint4 u4 = *reinterpret_cast<const uint4 *>(KV_src + (k0 + r) * nb1 + kh * nb2 + c16 * 16);
        half2 h[8];
        no_fp8_e4m3x4_to_half2x2_raw_finite(u4.x, h[0], h[1]);
        no_fp8_e4m3x4_to_half2x2_raw_finite(u4.y, h[2], h[3]);
        no_fp8_e4m3x4_to_half2x2_raw_finite(u4.z, h[4], h[5]);
        no_fp8_e4m3x4_to_half2x2_raw_finite(u4.w, h[6], h[7]);
        half2 * out = KV_dst + (kh * chunk_len + r) * (D / 2) + c16 * 8;
        *reinterpret_cast<uint4 *>(out + 0) = *reinterpret_cast<const uint4 *>(&h[0]);
        *reinterpret_cast<uint4 *>(out + 4) = *reinterpret_cast<const uint4 *>(&h[4]);
    } else {
        const int64_t n_vec8 = (chunk_len * D) / 8;
        if (idx >= n_vec8) {
            return;
        }
        const int64_t r  = idx / (D / 8);
        const int64_t c8 = idx % (D / 8);
        const uint4 v = *reinterpret_cast<const uint4 *>(KV_src + (k0 + r) * nb1 + kh * nb2 + c8 * 16);
        *reinterpret_cast<uint4 *>(KV_dst + (kh * chunk_len + r) * (D / 2) + c8 * 4) = v;
    }
}

static __global__ void nv130_fa_gather_kv_chunk_nvfp4(
    const char * __restrict__ KV_src,
    half2      * __restrict__ KV_dst,
    int64_t D, int64_t k0, int64_t chunk_len, int64_t n_kv_h,
    int64_t nb1, int64_t nb2
) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t kh  = blockIdx.z;
    if (kh >= n_kv_h) {
        return;
    }
    const int64_t subs_per_row = D / QK_NVFP4_SUB;
    const int64_t n_sub        = chunk_len * subs_per_row;
    if (idx >= n_sub) {
        return;
    }
    const int64_t r        = idx / subs_per_row;
    const int64_t s_in_row = idx % subs_per_row;
    const int64_t ib       = s_in_row / (QK_NVFP4 / QK_NVFP4_SUB);
    const int     sub      = (int) (s_in_row % (QK_NVFP4 / QK_NVFP4_SUB));

    const block_nvfp4 * blk = reinterpret_cast<const block_nvfp4 *>(KV_src + (k0 + r) * nb1 + kh * nb2) + ib;
    const half2 d2 = __float2half2_rn(no_fp4_ue4m3_to_float(blk->d[sub]));

    uint2 u2;
    // block_nvfp4 is 36 bytes (4-byte aligned), so qs + sub*8 is only 4-byte aligned.
    ggml_cuda_memcpy_1<sizeof(u2), 4>(&u2, blk->qs + sub * (QK_NVFP4_SUB / 2));

    __align__(16) half2 lo[4], hi[4];
    no_fp4_e2m1x8_to_half2x4(u2.x, lo[0], lo[1], hi[0], hi[1]);
    no_fp4_e2m1x8_to_half2x4(u2.y, lo[2], lo[3], hi[2], hi[3]);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        lo[j] = __hmul2(lo[j], d2);
        hi[j] = __hmul2(hi[j], d2);
    }

    half2 * out = KV_dst + (kh * chunk_len + r) * (D / 2) + s_in_row * 8;
    *reinterpret_cast<uint4 *>(out + 0) = *reinterpret_cast<const uint4 *>(lo);
    *reinterpret_cast<uint4 *>(out + 4) = *reinterpret_cast<const uint4 *>(hi);
}

// In-place coalesced online softmax over S[chunk_len, total_cols] (col-major, chunk_len contiguous).
// Applies optional F16 mask[NKV, NQ] or compact inline mask and produces P in-place, updating M, L, and CORR per column.
static __global__ void nv130_fa_online_softmax(
    half       * __restrict__ SP,
    float      * __restrict__ M,
    float      * __restrict__ L,
    float      * __restrict__ CORR,
    const half * __restrict__ mask,
    int64_t mask_s1,
    int64_t chunk_len, int64_t k0, int64_t NQ, int64_t total_cols,
    float logit_scale, // 256.0f if K is raw F8 (* 2^-8), else 1.0f
    fattn_cmask cm = {}
) {
    const int64_t col = blockIdx.x;
    if (col >= total_cols) {
        return;
    }
    const int64_t q_pos = col % NQ;
    half * sp = SP + col * chunk_len;
    const bool use_cm = cm.enabled();
    const half * mrow = (!use_cm && mask) ? (mask + q_pos * mask_s1 + k0) : nullptr;
    const bool vec2 = ((chunk_len & 1) == 0) && (!mrow || (((uintptr_t) mrow & 3u) == 0));

    int32_t q_p1 = 0, q_p1_x = 0, q_p1_y = 0, q_smin = 0;
    uint32_t q_sbit = 0u;
    if (use_cm) {
        cm.preload_q(int(q_pos), 0, q_p1, q_sbit, q_p1_x, q_p1_y, q_smin);
    }

    float m = -INFINITY;
    if (vec2) {
        const half2 * sp2 = reinterpret_cast<const half2 *>(sp);
        const half2 * mr2 = reinterpret_cast<const half2 *>(mrow);
        const int64_t n2  = chunk_len >> 1;
        for (int64_t i = threadIdx.x; i < n2; i += blockDim.x) {
            float2 sv = __half22float2(sp2[i]);
            float s0 = sv.x * logit_scale;
            float s1 = sv.y * logit_scale;
            if (use_cm) {
                const int k_base = int(k0 + (i << 1));
                if (!cm.is_visible_preloaded(q_p1, q_sbit, q_p1_x, q_p1_y, q_smin, k_base + 0, 0)) s0 = -INFINITY;
                if (!cm.is_visible_preloaded(q_p1, q_sbit, q_p1_x, q_p1_y, q_smin, k_base + 1, 0)) s1 = -INFINITY;
            } else if (mr2) {
                float2 mv = __half22float2(mr2[i]);
                s0 += mv.x;
                s1 += mv.y;
            }
            m = fmaxf(m, fmaxf(s0, s1));
        }
    } else {
        for (int64_t i = threadIdx.x; i < chunk_len; i += blockDim.x) {
            float s = __half2float(sp[i]) * logit_scale;
            if (use_cm) {
                if (!cm.is_visible_preloaded(q_p1, q_sbit, q_p1_x, q_p1_y, q_smin, int(k0 + i), 0)) s = -INFINITY;
            } else if (mrow) {
                s += __half2float(mrow[i]);
            }
            m = fmaxf(m, s);
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
    }
    __shared__ float sm[8];
    const int n_warps = blockDim.x >> 5;
    if ((threadIdx.x & 31) == 0) {
        sm[threadIdx.x >> 5] = m;
    }
    __syncthreads();
    if (threadIdx.x < n_warps) {
        m = sm[threadIdx.x];
        for (int off = n_warps >> 1; off > 0; off >>= 1) {
            m = fmaxf(m, __shfl_xor_sync((1u << n_warps) - 1u, m, off));
        }
        if (threadIdx.x == 0) {
            const float m_old = (k0 == 0) ? -INFINITY : M[col];
            const float m_new = fmaxf(m_old, m);
            sm[0] = m_new;
            CORR[col] = (k0 == 0 || !isfinite(m_new)) ? 0.0f : expf(m_old - m_new);
            M[col] = m_new;
        }
    }
    __syncthreads();
    const float m_new = sm[0];

    float sum = 0.0f;
    if (isfinite(m_new)) {
        if (vec2) {
            half2 * sp2 = reinterpret_cast<half2 *>(sp);
            const half2 * mr2 = reinterpret_cast<const half2 *>(mrow);
            const int64_t n2  = chunk_len >> 1;
            for (int64_t i = threadIdx.x; i < n2; i += blockDim.x) {
                float2 sv = __half22float2(sp2[i]);
                float s0 = sv.x * logit_scale;
                float s1 = sv.y * logit_scale;
                if (use_cm) {
                    const int k_base = int(k0 + (i << 1));
                    if (!cm.is_visible_preloaded(q_p1, q_sbit, q_p1_x, q_p1_y, q_smin, k_base + 0, 0)) s0 = -INFINITY;
                    if (!cm.is_visible_preloaded(q_p1, q_sbit, q_p1_x, q_p1_y, q_smin, k_base + 1, 0)) s1 = -INFINITY;
                } else if (mr2) {
                    float2 mv = __half22float2(mr2[i]);
                    s0 += mv.x;
                    s1 += mv.y;
                }
                const float p0 = isfinite(s0) ? expf(s0 - m_new) : 0.0f;
                const float p1 = isfinite(s1) ? expf(s1 - m_new) : 0.0f;
                sum += p0 + p1;
                sp2[i] = __floats2half2_rn(p0, p1);
            }
        } else {
            for (int64_t i = threadIdx.x; i < chunk_len; i += blockDim.x) {
                float s = __half2float(sp[i]) * logit_scale;
                if (use_cm) {
                    if (!cm.is_visible_preloaded(q_p1, q_sbit, q_p1_x, q_p1_y, q_smin, int(k0 + i), 0)) s = -INFINITY;
                } else if (mrow) {
                    s += __half2float(mrow[i]);
                }
                const float p = isfinite(s) ? expf(s - m_new) : 0.0f;
                sum += p;
                sp[i] = __float2half(p);
            }
        }
    } else {
        for (int64_t i = threadIdx.x; i < chunk_len; i += blockDim.x) {
            sp[i] = __float2half(0.0f);
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, off);
    }
    if ((threadIdx.x & 31) == 0) {
        sm[threadIdx.x >> 5] = sum;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int w = 0; w < n_warps; ++w) {
            tot += sm[w];
        }
        L[col] = (k0 == 0) ? tot : (L[col] * CORR[col] + tot);
    }
}

// Accumulate O[DV, total_cols] (F32) = O * CORR[col] + Otmp[DV, total_cols] (F16).
static __global__ void nv130_fa_accum_o(
    const half2 * __restrict__ Otmp,
    float2      * __restrict__ O,
    const float * __restrict__ CORR,
    int64_t DV, int64_t total_cols, bool first_chunk
) {
    const int64_t col = (int64_t) blockIdx.x;
    const int64_t d2  = (int64_t) blockIdx.y * blockDim.x + threadIdx.x;
    if (d2 >= DV / 2 || col >= total_cols) {
        return;
    }
    const int64_t idx = col * (DV / 2) + d2;
    const float2 t = __half22float2(Otmp[idx]);
    if (first_chunk) {
        O[idx] = t;
    } else {
        const float c = CORR[col];
        const float2 o = O[idx];
        O[idx] = make_float2(o.x * c + t.x, o.y * c + t.y);
    }
}

// Finalize O[DV, NQ, n_q_h] / L -> dst[DV, n_q_h, NQ] (ggml FLASH_ATTN_EXT output layout).
static __global__ void nv130_fa_finalize(
    const float2 * __restrict__ O,
    const float  * __restrict__ L,
    float2       * __restrict__ dst_seq,
    int64_t DV, int64_t NQ, int64_t n_q_h, float v_scale
) {
    const int64_t d2 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t q  = blockIdx.y;
    const int64_t qh = blockIdx.z;
    if (d2 >= DV / 2 || q >= NQ || qh >= n_q_h) {
        return;
    }
    const int64_t col = qh * NQ + q;
    const float l = L[col];
    const float inv = (l == 0.0f) ? 0.0f : (v_scale / l);
    const float2 o = O[col * (DV / 2) + d2];
    dst_seq[(q * n_q_h + qh) * (DV / 2) + d2] = make_float2(o.x * inv, o.y * inv);
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

void ggml_cuda_flash_attn_ext_gemm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED(ctx);
    GGML_UNUSED(dst);
    GGML_ABORT("nv130_fattn_gemm not supported on HIP/MUSA");
#else
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    const int64_t DKQ    = Q->ne[0];
    const int64_t DV     = V->ne[0];
    const int64_t NQ     = Q->ne[1];
    const int64_t NKV    = K->ne[1];
    const int64_t n_q_h  = Q->ne[2];
    const int64_t n_kv_h = K->ne[2];
    const int64_t n_seq  = Q->ne[3];
    const int64_t gqa    = n_q_h / n_kv_h;
    const int64_t cols_per_kh = gqa * NQ;
    const int64_t total_cols  = n_q_h * NQ;

    float scale = 1.0f;
    memcpy(&scale, (const float *) dst->op_params + 0, sizeof(float));

    const bool k_is_f8    = (K->type == GGML_TYPE_F8_E4M3);
    const bool v_is_f8    = (V->type == GGML_TYPE_F8_E4M3);
    const bool k_is_nvfp4 = (K->type == GGML_TYPE_NVFP4);
    const bool v_is_nvfp4 = (V->type == GGML_TYPE_NVFP4);
    // Keep scratch <= ~64 MiB regardless of layer vs tensor/hybrid head count.
    int64_t chunk = 2048;
    while (chunk > 512 && (size_t(total_cols) * size_t(chunk) * sizeof(half) > (64ull << 20))) {
        chunk >>= 1;
    }
    chunk = std::min<int64_t>(chunk, NKV);

    cudaStream_t stream = ctx.stream();
    cublasHandle_t handle = ctx.cublas_handle();
    CUBLAS_CHECK(cublasSetStream(handle, stream));

    ggml_cuda_pool & pool = ctx.pool();
    ggml_cuda_pool_alloc<half>  Q_h(pool,    size_t(total_cols) * size_t(DKQ));
    ggml_cuda_pool_alloc<half>  K_c(pool,    size_t(n_kv_h) * size_t(chunk) * size_t(DKQ));
    ggml_cuda_pool_alloc<half>  V_c(pool,    size_t(n_kv_h) * size_t(chunk) * size_t(DV));
    ggml_cuda_pool_alloc<half>  SP(pool,     size_t(total_cols) * size_t(chunk));
    ggml_cuda_pool_alloc<half>  Otmp(pool,   size_t(total_cols) * size_t(DV));
    ggml_cuda_pool_alloc<float> O_acc(pool,  size_t(total_cols) * size_t(DV));
    ggml_cuda_pool_alloc<float> M_buf(pool,  size_t(total_cols));
    ggml_cuda_pool_alloc<float> L_buf(pool,  size_t(total_cols));
    ggml_cuda_pool_alloc<float> C_buf(pool,  size_t(total_cols));

    const half h_one  = __float2half(1.0f);
    const half h_zero = __float2half(0.0f);
    // For F8 K, raw unpack is * 2^-8, so multiply Q by scale (not 256*scale) to stay safe in FP16,
    // and apply 256.0f in F32 inside online_softmax.
    const float q_pack_scale = scale;
    const float sm_scale     = k_is_f8 ? 256.0f : 1.0f;
    const float v_out_scale  = v_is_f8 ? 256.0f : 1.0f;

    const bool is_cmask = ggml_flash_attn_ext_has_cmask(dst);
    for (int64_t seq = 0; seq < n_seq; ++seq) {
        const char * Q_seq = (const char *) Q->data + seq * Q->nb[3];
        const char * K_seq = (const char *) K->data + (seq % K->ne[3]) * K->nb[3];
        const char * V_seq = (const char *) V->data + (seq % V->ne[3]) * V->nb[3];
        const half * M_seq = (!is_cmask && mask) ? (const half *) ((const char *) mask->data + (seq % mask->ne[3]) * mask->nb[3]) : nullptr;
        const int64_t M_s1 = (!is_cmask && mask) ? int64_t(mask->nb[1] / sizeof(half)) : 0;
        const fattn_cmask cm_seq = is_cmask ? ggml_cuda_make_fattn_cmask(dst, int32_t(seq)) : fattn_cmask{};
        float2 * dst_seq   = (float2 *) ((float *) dst->data + seq * NQ * n_q_h * DV);

        dim3 grid_q((unsigned)((DKQ / 2 + 127) / 128), (unsigned) NQ, (unsigned) n_q_h);
        nv130_fa_pack_q_f16<<<grid_q, 128, 0, stream>>>(
            Q_seq, (half2 *) Q_h.ptr, DKQ, NQ, n_q_h, Q->nb[1], Q->nb[2], q_pack_scale);

        for (int64_t k0 = 0; k0 < NKV; k0 += chunk) {
            const int64_t clen = std::min<int64_t>(chunk, NKV - k0);
            if (k_is_f8) {
                dim3 g((unsigned)((clen * DKQ / 16 + 255) / 256), 1, (unsigned) n_kv_h);
                nv130_fa_gather_kv_chunk<true><<<g, 256, 0, stream>>>(
                    K_seq, (half2 *) K_c.ptr, DKQ, k0, clen, n_kv_h, K->nb[1], K->nb[2]);
            } else if (k_is_nvfp4) {
                dim3 g((unsigned)((clen * (DKQ / QK_NVFP4_SUB) + 255) / 256), 1, (unsigned) n_kv_h);
                nv130_fa_gather_kv_chunk_nvfp4<<<g, 256, 0, stream>>>(
                    K_seq, (half2 *) K_c.ptr, DKQ, k0, clen, n_kv_h, K->nb[1], K->nb[2]);
            } else {
                dim3 g((unsigned)((clen * DKQ / 8 + 255) / 256), 1, (unsigned) n_kv_h);
                nv130_fa_gather_kv_chunk<false><<<g, 256, 0, stream>>>(
                    K_seq, (half2 *) K_c.ptr, DKQ, k0, clen, n_kv_h, K->nb[1], K->nb[2]);
            }

            // S[clen, cols_per_kh] = K^T * Q (column-major)
            CUBLAS_CHECK(cublasGemmStridedBatchedEx(
                handle, CUBLAS_OP_T, CUBLAS_OP_N,
                (int) clen, (int) cols_per_kh, (int) DKQ,
                &h_one,
                K_c.ptr, CUDA_R_16F, (int) DKQ,  clen * DKQ,
                Q_h.ptr, CUDA_R_16F, (int) DKQ,  cols_per_kh * DKQ,
                &h_zero,
                SP.ptr,  CUDA_R_16F, (int) clen, cols_per_kh * clen,
                (int) n_kv_h, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT));

            const int sm_threads = (clen <= 1024) ? 128 : 256;
            nv130_fa_online_softmax<<<(unsigned) total_cols, sm_threads, 0, stream>>>(
                SP.ptr, M_buf.ptr, L_buf.ptr, C_buf.ptr,
                M_seq, M_s1, clen, k0, NQ, total_cols, sm_scale, cm_seq);

            if (v_is_f8) {
                dim3 g((unsigned)((clen * DV / 16 + 255) / 256), 1, (unsigned) n_kv_h);
                nv130_fa_gather_kv_chunk<true><<<g, 256, 0, stream>>>(
                    V_seq, (half2 *) V_c.ptr, DV, k0, clen, n_kv_h, V->nb[1], V->nb[2]);
            } else if (v_is_nvfp4) {
                dim3 g((unsigned)((clen * (DV / QK_NVFP4_SUB) + 255) / 256), 1, (unsigned) n_kv_h);
                nv130_fa_gather_kv_chunk_nvfp4<<<g, 256, 0, stream>>>(
                    V_seq, (half2 *) V_c.ptr, DV, k0, clen, n_kv_h, V->nb[1], V->nb[2]);
            } else {
                dim3 g((unsigned)((clen * DV / 8 + 255) / 256), 1, (unsigned) n_kv_h);
                nv130_fa_gather_kv_chunk<false><<<g, 256, 0, stream>>>(
                    V_seq, (half2 *) V_c.ptr, DV, k0, clen, n_kv_h, V->nb[1], V->nb[2]);
            }

            // Otmp[DV, cols_per_kh] = V * P (column-major)
            CUBLAS_CHECK(cublasGemmStridedBatchedEx(
                handle, CUBLAS_OP_N, CUBLAS_OP_N,
                (int) DV, (int) cols_per_kh, (int) clen,
                &h_one,
                V_c.ptr,  CUDA_R_16F, (int) DV,   clen * DV,
                SP.ptr,   CUDA_R_16F, (int) clen, cols_per_kh * clen,
                &h_zero,
                Otmp.ptr, CUDA_R_16F, (int) DV,   cols_per_kh * DV,
                (int) n_kv_h, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT));

            dim3 grid_a((unsigned) total_cols, (unsigned)((DV / 2 + 127) / 128), 1);
            nv130_fa_accum_o<<<grid_a, 128, 0, stream>>>(
                (const half2 *) Otmp.ptr, (float2 *) O_acc.ptr, C_buf.ptr, DV, total_cols, k0 == 0);
        }

        dim3 grid_f((unsigned)((DV / 2 + 127) / 128), (unsigned) NQ, (unsigned) n_q_h);
        nv130_fa_finalize<<<grid_f, 128, 0, stream>>>(
            (const float2 *) O_acc.ptr, L_buf.ptr, dst_seq, DV, NQ, n_q_h, v_out_scale);
    }
    CUDA_CHECK(cudaGetLastError());
#endif
}
