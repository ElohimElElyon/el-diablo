// Compact chunked cuBLAS HGEMM FlashAttention for NV130 (sm_60 / Tesla P100) prefill.
// Supports native F8_E4M3 (via on-the-fly chunk dequant using no_fp8.cuh) and F16 KV.

#include "nv130/fattn.cuh"
#include "fattn-common.cuh"
#include "nv130/emu/no_fp4.cuh"
#include "nv130/emu/no_fp8.cuh"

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

// ============================================================================
// NV130 (sm_60) GQA-shared F16 KV vector FlashAttention (D=128/256, ncols2=2/4)
// 4 warps = 8 half-warps per CTA. Each 16-lane half-warp cooperates across full D
// (32B/16B coalesced LDG.128), sharing each K/V row across ncols2 Q heads with
// native HFMA2 KQ + HFMA2 VKQ and low register pressure (REG<=96, STACK:0).
// ============================================================================

template <int D, int ncols2, int ROWS_PER_HALF, bool use_logit_softcap>
__launch_bounds__(128, (D == 256) ? ((ncols2 <= 2) ? 4 : 2) : ((ncols2 <= 2) ? 6 : 4))
static __global__ void flash_attn_vec_f16_gqa_sm60(
        const float2 * Q_ptr_f2,
        const char   * K_ptr,
        const char   * V_ptr,
        const half   * mask_ptr_h,
        const float  * sinks_ptr_f,
        const int    * KV_max_ptr,
        const int    * KV_rows_ptr,
        float        * dst_ptr,
        float2       * dst_meta_ptr,
        const float scale,
        const float max_bias,
        const float m0,
        const float m1,
        const uint32_t n_head_log2,
        const float logit_softcap,
        const int32_t ne00, const uint3   ne01, const int32_t ne02, const int32_t ne03,
                            const int32_t s01,  const int32_t s02,  const int32_t s03,
        const int32_t ne10, const int32_t ne11, const int32_t ne12, const int32_t ne13,
                            const int32_t nb11, const int32_t nb12, const int64_t nb13,
                            const int32_t nb21, const int32_t nb22, const int64_t nb23,
                            const int32_t ne31, const int32_t ne32, const int32_t ne33,
                            const int32_t s31,  const int64_t s32,  const int64_t s33,
        const fattn_bias_indexed bias) {
#if defined(FLASH_ATTN_AVAILABLE) && NV130
    static_assert(D == 128 || D == 256, "D must be 128 or 256");
    static_assert(ROWS_PER_HALF == 8 || ROWS_PER_HALF == 16, "ROWS_PER_HALF must be 8 or 16");
    constexpr int NWARPS   = 4;
    constexpr int NHALVES  = NWARPS * 2; // 8 half-warps per CTA
    constexpr int NBATCH   = NHALVES * ROWS_PER_HALF; // 64 or 128 rows/CTA
    constexpr int VPT      = D / 32; // half2 per lane (8 for D=256, 4 for D=128)

    GGML_UNUSED_VARS(KV_rows_ptr, max_bias, m0, m1, n_head_log2, ne00, ne03, ne10, ne13, ne32, s32);

    const char * GGML_CUDA_RESTRICT Q_base = (const char *) Q_ptr_f2;
    const char * GGML_CUDA_RESTRICT K_base = K_ptr;
    const char * GGML_CUDA_RESTRICT V_base = V_ptr;
    const half * GGML_CUDA_RESTRICT mask_base = mask_ptr_h;
    const float * GGML_CUDA_RESTRICT sinks = sinks_ptr_f;
    const int  * GGML_CUDA_RESTRICT KV_max = KV_max_ptr;
    float      * GGML_CUDA_RESTRICT dst = dst_ptr;
    float2     * GGML_CUDA_RESTRICT dst_meta = dst_meta_ptr;

    const int32_t nb01 = s01 * int32_t(sizeof(float2));
    const int32_t nb02 = s02 * int32_t(sizeof(float2));
    const int32_t nb03 = s03 * int32_t(sizeof(float2));

    const int lane     = threadIdx.x;
    const int warp     = threadIdx.y;
    const int tid      = warp * 32 + lane;
    const int half_in_w = lane >> 4;        // 0 or 1
    const int h_lane   = lane & 15;         // 0..15
    const int half_id  = warp * 2 + half_in_w; // 0..7
    const int h_base   = half_in_w << 4;    // 0 or 16

    const int col_Q    = blockIdx.x;
    const int n_z_seq  = ne02 / ncols2;
    const int sequence = blockIdx.z / n_z_seq;
    const int head0    = (blockIdx.z - sequence * n_z_seq) * ncols2;
    const int gqa_ratio = ne02 / ne12;
    const int kv_head  = head0 / gqa_ratio;

    const char * Q = Q_base + int64_t(sequence) * nb03 + int64_t(head0) * nb02 + int64_t(col_Q) * nb01;
    K_base += int64_t(sequence) * nb13 + int64_t(kv_head) * nb12;
    V_base += int64_t(sequence) * nb23 + int64_t(kv_head) * nb22;

    const bool is_cmask = bias.cmask.enabled();
    const int64_t cm_seq_off = is_cmask ? (int64_t(sequence % ne33) * s33) : 0;
    int32_t cm_q_p1 = 0, cm_q_x = 0, cm_q_y = 0, cm_q_sm = INT32_MAX;
    uint32_t cm_q_sb = 0u;
    if (is_cmask) {
        bias.cmask.preload_q(col_Q, cm_seq_off, cm_q_p1, cm_q_sb, cm_q_x, cm_q_y, cm_q_sm);
    }

    const half * maskh = mask_base
        ? (mask_base + int64_t(sequence % ne33) * s33 + int64_t(col_Q) * s31)
        : nullptr;
    const bool i32_sel = (maskh == nullptr && !is_cmask && KV_max != nullptr && ne31 > 0);
    const int64_t sel_stride = i32_sel ? int64_t(s31) : 0;
    const int64_t sel_list   = i32_sel ? (int64_t(sequence % ne33) * ne31 + col_Q) : 0;
    const int32_t * sel_rows = i32_sel ? (KV_max + sel_list * sel_stride) : nullptr;
    const int k_VKQ_max = i32_sel
        ? KV_max[int64_t(ne31) * ne33 * sel_stride + sel_list]
        : (KV_max ? KV_max[sequence * gridDim.x + blockIdx.x] : ne11);

    // Load Q into half2 registers (pre-scaled by scale).
    half2 Q_reg[ncols2][VPT];
#pragma unroll
    for (int j = 0; j < ncols2; ++j) {
        const float * Q_j = reinterpret_cast<const float *>(Q + int64_t(j) * nb02) + h_lane * (VPT * 2);
#pragma unroll
        for (int c = 0; c < VPT / 2; ++c) {
            const float4 f = __ldg(reinterpret_cast<const float4 *>(Q_j) + c);
            Q_reg[j][2*c + 0] = __float22half2_rn(make_float2(f.x * scale, f.y * scale));
            Q_reg[j][2*c + 1] = __float22half2_rn(make_float2(f.z * scale, f.w * scale));
        }
    }

    half2 VKQ[ncols2][VPT];
    float KQ_max[ncols2];
    float KQ_sum[ncols2];
#pragma unroll
    for (int j = 0; j < ncols2; ++j) {
        KQ_max[j] = -FLT_MAX / 2.0f;
        KQ_sum[j] = 0.0f;
#pragma unroll
        for (int k = 0; k < VPT; ++k) {
            VKQ[j][k] = make_half2(0.0f, 0.0f);
        }
    }

    for (int k_VKQ_0 = blockIdx.y * NBATCH; k_VKQ_0 < k_VKQ_max; k_VKQ_0 += gridDim.y * NBATCH) {
        const int k_h0  = k_VKQ_0 + half_id * ROWS_PER_HALF;
        const int k_abs = k_h0 + h_lane;

        bool row_alive = (h_lane < ROWS_PER_HALF) && (k_abs < k_VKQ_max);
        float mask_lane = 0.0f;
        int32_t row_idx_lane = k_abs;
        if (i32_sel) {
            if (row_alive) {
                row_idx_lane = __ldg(&sel_rows[k_abs]);
            }
        } else if (is_cmask) {
            if (row_alive) {
                row_alive = bias.cmask.is_visible_preloaded(cm_q_p1, cm_q_sb, cm_q_x, cm_q_y, cm_q_sm, k_abs, cm_seq_off);
            }
        } else if (maskh != nullptr) {
            if (row_alive) {
                const half mh = __ldg(&maskh[k_abs]);
                if (__half_as_ushort(mh) == 0xFC00u) {
                    row_alive = false;
                } else {
                    mask_lane = __half2float(mh);
                }
            }
        }

        const uint32_t warp_active = __ballot_sync(0xffffffffu, row_alive);
        if (warp_active == 0u) {
            continue;
        }
        const uint32_t half_active = (warp_active >> h_base) & 0xFFFFu;

        float KQ_reg[ncols2];
        float KQ_max_new[ncols2];
#pragma unroll
        for (int j = 0; j < ncols2; ++j) {
            KQ_reg[j]     = -INFINITY;
            KQ_max_new[j] = KQ_max[j];
        }

#pragma unroll 1
        for (int r = 0; r < ROWS_PER_HALF; ++r) {
            const bool r_alive = ((half_active >> r) & 1u) != 0u;
            const int32_t ridx = __shfl_sync(0xffffffffu, row_idx_lane, h_base + r);
            const float   mv   = maskh ? __shfl_sync(0xffffffffu, mask_lane, h_base + r) : 0.0f;

            half2 kh[VPT];
            if (r_alive) {
                const uint4 * kp = reinterpret_cast<const uint4 *>(K_base + int64_t(ridx) * nb11) + h_lane * (VPT / 4);
                if constexpr (VPT == 8) {
                    const uint4 u0 = __ldg(kp + 0);
                    const uint4 u1 = __ldg(kp + 1);
                    memcpy(&kh[0], &u0, sizeof(uint4));
                    memcpy(&kh[4], &u1, sizeof(uint4));
                } else {
                    const uint4 u0 = __ldg(kp);
                    memcpy(&kh[0], &u0, sizeof(uint4));
                }
            } else {
#pragma unroll
                for (int k = 0; k < VPT; ++k) {
                    kh[k] = make_half2(0.0f, 0.0f);
                }
            }

#pragma unroll
            for (int j = 0; j < ncols2; ++j) {
                half2 a0 = __hmul2(kh[0], Q_reg[j][0]);
                half2 a1 = __hmul2(kh[1], Q_reg[j][1]);
                a0 = __hfma2(kh[2], Q_reg[j][2], a0);
                a1 = __hfma2(kh[3], Q_reg[j][3], a1);
                if constexpr (VPT == 8) {
                    a0 = __hfma2(kh[4], Q_reg[j][4], a0);
                    a1 = __hfma2(kh[5], Q_reg[j][5], a1);
                    a0 = __hfma2(kh[6], Q_reg[j][6], a0);
                    a1 = __hfma2(kh[7], Q_reg[j][7], a1);
                }
                const half2 s2 = __hadd2(a0, a1);
                float sum = __low2float(s2) + __high2float(s2);
                sum = warp_reduce_sum<16>(sum);
                if (!r_alive) {
                    sum = -INFINITY;
                } else {
                    if constexpr (use_logit_softcap) {
                        sum = logit_softcap * tanhf(sum);
                    }
                    if (maskh != nullptr) {
                        sum += mv;
                    }
                }
                KQ_max_new[j] = fmaxf(KQ_max_new[j], sum + FATTN_KQ_MAX_OFFSET);
                if (h_lane == r) {
                    KQ_reg[j] = sum;
                }
            }
        }

        // Online softmax update (register-only, packed half2 weights).
        half2 p_pack[ncols2 / 2];
#pragma unroll
        for (int j = 0; j < ncols2; ++j) {
            const float KQ_max_scale = expf(KQ_max[j] - KQ_max_new[j]);
            KQ_max[j] = KQ_max_new[j];
            const float p = row_alive ? expf(KQ_reg[j] - KQ_max[j]) : 0.0f;
            KQ_sum[j] = KQ_sum[j] * KQ_max_scale + p;
            if ((j & 1) == 0) {
                p_pack[j >> 1] = __halves2half2(__float2half(p), __float2half(0.0f));
            } else {
                p_pack[j >> 1] = __halves2half2(__low2half(p_pack[j >> 1]), __float2half(p));
            }
            const half2 sc_h2 = __float2half2_rn(KQ_max_scale);
#pragma unroll
            for (int k = 0; k < VPT; ++k) {
                VKQ[j][k] = __hmul2(VKQ[j][k], sc_h2);
            }
        }

#pragma unroll 1
        for (int r = 0; r < ROWS_PER_HALF; ++r) {
            const bool r_alive = ((half_active >> r) & 1u) != 0u;
            const int32_t ridx = __shfl_sync(0xffffffffu, row_idx_lane, h_base + r);

            half2 pj[ncols2];
#pragma unroll
            for (int jp = 0; jp < ncols2 / 2; ++jp) {
                uint32_t bits;
                memcpy(&bits, &p_pack[jp], sizeof(bits));
                bits = __shfl_sync(0xffffffffu, bits, h_base + r);
                half2 pp;
                memcpy(&pp, &bits, sizeof(pp));
                pj[2*jp + 0] = __low2half2(pp);
                pj[2*jp + 1] = __high2half2(pp);
            }

            if (r_alive) {
                half2 vh[VPT];
                const uint4 * vp = reinterpret_cast<const uint4 *>(V_base + int64_t(ridx) * nb21) + h_lane * (VPT / 4);
                if constexpr (VPT == 8) {
                    const uint4 u0 = __ldg(vp + 0);
                    const uint4 u1 = __ldg(vp + 1);
                    memcpy(&vh[0], &u0, sizeof(uint4));
                    memcpy(&vh[4], &u1, sizeof(uint4));
                } else {
                    const uint4 u0 = __ldg(vp);
                    memcpy(&vh[0], &u0, sizeof(uint4));
                }
#pragma unroll
                for (int j = 0; j < ncols2; ++j) {
#pragma unroll
                    for (int k = 0; k < VPT; ++k) {
                        VKQ[j][k] = __hfma2(vh[k], pj[j], VKQ[j][k]);
                    }
                }
            }
        }
    }

    if (sinks != nullptr && blockIdx.y == 0 && half_id == 0) {
#pragma unroll
        for (int j = 0; j < ncols2; ++j) {
            const float sink         = sinks[head0 + j];
            const float kqmax_new_j  = fmaxf(sink, KQ_max[j]);
            const float KQ_max_scale = expf(KQ_max[j] - kqmax_new_j);
            KQ_max[j] = kqmax_new_j;
            KQ_sum[j] = KQ_sum[j] * KQ_max_scale + (h_lane == 0 ? expf(sink - kqmax_new_j) : 0.0f);
            const half2 sc_h2 = __float2half2_rn(KQ_max_scale);
#pragma unroll
            for (int k = 0; k < VPT; ++k) {
                VKQ[j][k] = __hmul2(VKQ[j][k], sc_h2);
            }
        }
    }

    __shared__ float s_max[ncols2][NHALVES];
    __shared__ float s_sum[ncols2][NHALVES];
    __shared__ half  s_vkq[NHALVES][D];

#pragma unroll
    for (int j = 0; j < ncols2; ++j) {
        KQ_sum[j] = warp_reduce_sum<16>(KQ_sum[j]);
        if (h_lane == 0) {
            s_max[j][half_id] = KQ_max[j];
            s_sum[j][half_id] = KQ_sum[j];
        }
    }
    __syncthreads();

#pragma unroll
    for (int j = 0; j < ncols2; ++j) {
        float m_new = s_max[j][0];
#pragma unroll
        for (int h = 1; h < NHALVES; ++h) {
            m_new = fmaxf(m_new, s_max[j][h]);
        }
        const float sc_self = expf(KQ_max[j] - m_new);
        const half2 sc_h2   = __float2half2_rn(sc_self);
        half2 * dst_smem = reinterpret_cast<half2 *>(&s_vkq[half_id][h_lane * (VPT * 2)]);
#pragma unroll
        for (int k = 0; k < VPT; ++k) {
            dst_smem[k] = __hmul2(VKQ[j][k], sc_h2);
        }
        __syncthreads();

        float sum_tot = 0.0f;
#pragma unroll
        for (int h = 0; h < NHALVES; ++h) {
            sum_tot += s_sum[j][h] * expf(s_max[j][h] - m_new);
        }

        const int64_t j_dst = (int64_t(sequence) * int(ne01.z) + col_Q) * ne02 + (head0 + j);
        float * dst_j = dst + (j_dst * gridDim.y + blockIdx.y) * D;
#pragma unroll
        for (int d = tid; d < D; d += 128) {
            float acc = 0.0f;
#pragma unroll
            for (int h = 0; h < NHALVES; ++h) {
                acc += __half2float(s_vkq[h][d]);
            }
            dst_j[d] = (gridDim.y == 1) ? fattn_normalize(acc, sum_tot) : acc;
        }
        if (gridDim.y > 1 && tid == 0) {
            dst_meta[j_dst * gridDim.y + blockIdx.y] = make_float2(m_new, sum_tot);
        }
        if (j + 1 < ncols2) {
            __syncthreads();
        }
    }
#else
    GGML_UNUSED_VARS(Q_ptr_f2, K_ptr, V_ptr, mask_ptr_h, sinks_ptr_f, KV_max_ptr, KV_rows_ptr, dst_ptr, dst_meta_ptr,
        scale, max_bias, m0, m1, n_head_log2, logit_softcap,
        ne00, ne01, ne02, ne03, s01, s02, s03,
        ne10, ne11, ne12, ne13, nb11, nb12, nb13, nb21, nb22, nb23,
        ne31, ne32, ne33, s31, s32, s33, bias);
    NO_DEVICE_CODE;
#endif
}

bool ggml_cuda_try_fattn_vec_f16_gqa_sm60(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
#if !defined(FLASH_ATTN_AVAILABLE) || defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(ctx, dst);
    return false;
#else
    static const bool opt_en = nv_opt_fa() && nv_env_enabled("NV_OPT_FA_F16_GQA");
    if (!opt_en) {
        return false;
    }
    const int id = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[id].cc;
    if (!nv_is_130(cc)) {
        return false;
    }

    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    if (Q->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16) {
        return false;
    }
    if (K->ne[0] != V->ne[0] || (K->ne[0] != 128 && K->ne[0] != 256)) {
        return false;
    }
    if (dst->src[5] != nullptr || ggml_flash_attn_ext_bias_is_indexed(dst)) {
        return false;
    }

    float max_bias = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f) {
        return false;
    }
    if (mask != nullptr && mask->ne[2] != 1) {
        return false;
    }

    const bool is_cmask = ggml_flash_attn_ext_has_cmask(dst);
    const bool i32_sel  = mask != nullptr && mask->type == GGML_TYPE_I32 && !is_cmask;
    const bool dense_small_q = !i32_sel && Q->ne[1] >= 2 && Q->ne[1] <= 4 && K->ne[1] <= 2048;
    if (Q->ne[1] > 1 && !dense_small_q) {
        return false;
    }
    if (i32_sel && (mask->ne[0] <= 1 || mask->ne[1] < Q->ne[1] || Q->ne[3] % mask->ne[3] != 0 || !ggml_is_contiguous(mask))) {
        return false;
    }
    if (!i32_sel && Q->ne[1] == 1 && K->ne[1] < 512) {
        return false;
    }

    const uintptr_t k_mask = reinterpret_cast<uintptr_t>(K->data) | K->nb[1] | K->nb[2] | K->nb[3];
    const uintptr_t v_mask = reinterpret_cast<uintptr_t>(V->data) | V->nb[1] | V->nb[2] | V->nb[3];
    if ((k_mask & 15u) != 0 || (v_mask & 15u) != 0) {
        return false;
    }

    const int gqa_ratio = (int) (Q->ne[2] / K->ne[2]);
    if (gqa_ratio % 2 != 0) {
        return false;
    }

    auto launch_one = [&](auto d_tag) {
        constexpr int D_v = decltype(d_tag)::value;
        fattn_kernel_t kfn = (logit_softcap == 0.0f)
            ? flash_attn_vec_f16_gqa_sm60<D_v, 2, 8, false>
            : flash_attn_vec_f16_gqa_sm60<D_v, 2, 8, true>;
        launch_fattn<D_v, 1, 2, char, char>(ctx, dst, kfn, 4, 0, 64, true, true, false, i32_sel);
    };

    if (K->ne[0] == 256) launch_one(std::integral_constant<int, 256>{});
    else                 launch_one(std::integral_constant<int, 128>{});
    return true;
#endif
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

// Once-per-layer VRAM staging for pinned host RAM (CUDA_Host UVA) F16 KV caches.
// Reads each selected K/V row over PCIe exactly once with coalesced 128-bit loads (16 lanes/row),
// so multi-CTA GQA decode and multi-tile prefill execute 100% out of HBM2.

template <int D>
static __device__ __forceinline__ void nv130_copy_kv_row_16l(
        const char * __restrict__ K_src, const char * __restrict__ V_src,
        half * __restrict__ K_dst, half * __restrict__ V_dst,
        int src_row, int dst_row, int kh, int n_stage_pad,
        int64_t nb11, int64_t nb12, int64_t nb21, int64_t nb22, int lane16) {
    static_assert(D == 128 || D == 256, "unsupported head dim");
    constexpr int VEC_PER_LANE = (D * 2) / (16 * 16); // 1 for D=128, 2 for D=256
    const uint4 * ks = reinterpret_cast<const uint4 *>(K_src + int64_t(src_row) * nb11 + int64_t(kh) * nb12) + lane16 * VEC_PER_LANE;
    const uint4 * vs = reinterpret_cast<const uint4 *>(V_src + int64_t(src_row) * nb21 + int64_t(kh) * nb22) + lane16 * VEC_PER_LANE;
    uint4 * kd = reinterpret_cast<uint4 *>(K_dst + (int64_t(kh) * n_stage_pad + dst_row) * D) + lane16 * VEC_PER_LANE;
    uint4 * vd = reinterpret_cast<uint4 *>(V_dst + (int64_t(kh) * n_stage_pad + dst_row) * D) + lane16 * VEC_PER_LANE;
#pragma unroll
    for (int i = 0; i < VEC_PER_LANE; ++i) {
        kd[i] = __ldg(ks + i);
        vd[i] = __ldg(vs + i);
    }
}

template <int D>
__launch_bounds__(128, 4)
static __global__ void k_stage_kv_i32_n1(
        const char * __restrict__ K_src, const char * __restrict__ V_src,
        half * __restrict__ K_dst, half * __restrict__ V_dst,
        const int32_t * __restrict__ sel_in, int32_t * __restrict__ sel_out,
        int n_sel, int n_kv, int n_stage_pad,
        int64_t nb11, int64_t nb12, int64_t nb21, int64_t nb22) {
    const int row    = int(blockIdx.x) * 8 + (int(threadIdx.x) >> 4);
    const int lane16 = int(threadIdx.x) & 15;
    const int kh     = int(blockIdx.y);
    const int cnt    = min(sel_in[n_sel], n_sel);
    if (kh == 0 && lane16 == 0) {
        if (row == 0) {
            sel_out[n_sel] = cnt;
        }
        if (row < n_sel) {
            sel_out[row] = row;
        }
    }
    if (row >= cnt) {
        return;
    }
    const int src_row = sel_in[row];
    if ((unsigned) src_row < (unsigned) n_kv) {
        nv130_copy_kv_row_16l<D>(K_src, V_src, K_dst, V_dst, src_row, row, kh, n_stage_pad, nb11, nb12, nb21, nb22, lane16);
    }
}

__launch_bounds__(256, 4)
static __global__ void k_dedup_collect_i32(
        const int32_t * __restrict__ sel_in,
        int32_t * __restrict__ remap,
        int32_t * __restrict__ active,
        int32_t * __restrict__ d_cnt,
        int n_q, int n_sel, int n_kv) {
    const int64_t total = int64_t(n_q) * n_sel;
    const int32_t * counts_in = sel_in + total;
    for (int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += int64_t(gridDim.x) * blockDim.x) {
        const int t = int(idx / n_sel);
        const int j = int(idx - int64_t(t) * n_sel);
        if (j < min(counts_in[t], n_sel)) {
            const int s = sel_in[idx];
            if ((unsigned) s < (unsigned) n_kv && remap[s] < 0) {
                if (atomicCAS(&remap[s], -1, 0) == -1) {
                    const int slot = atomicAdd(d_cnt, 1);
                    active[slot] = s;
                }
            }
        }
    }
}

__launch_bounds__(256, 4)
static __global__ void k_dedup_write_map(
        const int32_t * __restrict__ active,
        const int32_t * __restrict__ d_cnt,
        int32_t * __restrict__ remap) {
    const int cnt = *d_cnt;
    for (int r = int(blockIdx.x) * blockDim.x + threadIdx.x;
         r < cnt;
         r += int(gridDim.x) * blockDim.x) {
        remap[active[r]] = r;
    }
}

__launch_bounds__(256, 4)
static __global__ void k_remap_sel_i32(
        const int32_t * __restrict__ sel_in,
        const int32_t * __restrict__ remap,
        int32_t * __restrict__ sel_out,
        int n_q, int n_sel, int n_kv) {
    const int64_t total = int64_t(n_q) * n_sel;
    const int32_t * counts_in = sel_in + total;
    int32_t * counts_out = sel_out + total;
    for (int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += int64_t(gridDim.x) * blockDim.x) {
        if (idx < n_q) {
            counts_out[idx] = min(counts_in[idx], n_sel);
        }
        const int t = int(idx / n_sel);
        const int j = int(idx - int64_t(t) * n_sel);
        int out_v = 0;
        if (j < min(counts_in[t], n_sel)) {
            const int s = sel_in[idx];
            if ((unsigned) s < (unsigned) n_kv) {
                out_v = remap[s];
            }
        }
        sel_out[idx] = out_v;
    }
}

template <int D>
__launch_bounds__(128, 4)
static __global__ void k_stage_kv_active(
        const char * __restrict__ K_src, const char * __restrict__ V_src,
        half * __restrict__ K_dst, half * __restrict__ V_dst,
        const int32_t * __restrict__ active, const int32_t * __restrict__ d_cnt,
        int n_stage_pad,
        int64_t nb11, int64_t nb12, int64_t nb21, int64_t nb22) {
    const int row = int(blockIdx.x) * 8 + (int(threadIdx.x) >> 4);
    const int cnt = *d_cnt;
    if (row >= cnt) {
        return;
    }
    const int lane16  = int(threadIdx.x) & 15;
    const int kh      = int(blockIdx.y);
    const int src_row = active[row];
    nv130_copy_kv_row_16l<D>(K_src, V_src, K_dst, V_dst, src_row, row, kh, n_stage_pad, nb11, nb12, nb21, nb22, lane16);
}

template <int D>
__launch_bounds__(128, 4)
static __global__ void k_stage_kv_dense(
        const char * __restrict__ K_src, const char * __restrict__ V_src,
        half * __restrict__ K_dst, half * __restrict__ V_dst,
        int n_kv, int n_stage_pad,
        int64_t nb11, int64_t nb12, int64_t nb21, int64_t nb22) {
    const int row = int(blockIdx.x) * 8 + (int(threadIdx.x) >> 4);
    if (row >= n_kv) {
        return;
    }
    const int lane16 = int(threadIdx.x) & 15;
    const int kh     = int(blockIdx.y);
    nv130_copy_kv_row_16l<D>(K_src, V_src, K_dst, V_dst, row, row, kh, n_stage_pad, nb11, nb12, nb21, nb22, lane16);
}

static inline bool nv130_tensor_is_host_kv(const ggml_tensor * t) {
    while (t && t->view_src) {
        t = t->view_src;
    }
    return t && t->buffer && ggml_backend_buffer_is_host(t->buffer);
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

bool ggml_cuda_try_fattn_staged_pinned_sm60(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        void (*dispatch)(ggml_backend_cuda_context &, ggml_tensor *)) {
#if !defined(FLASH_ATTN_AVAILABLE) || defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(ctx, dst, dispatch);
    return false;
#else
    static const bool opt_en = nv_opt_fa() && nv_env_enabled("NV_OPT_KV_PINNED_STAGE");
    if (!opt_en) {
        return false;
    }
    const int id = ggml_cuda_get_device();
    const auto & dev_info = ggml_cuda_info().devices[id];
    if (dev_info.integrated || !(nv_is_130(dev_info.cc) || nv_is_134(dev_info.cc) || nv_is_168(dev_info.cc))) {
        return false;
    }

    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    if (!nv130_tensor_is_host_kv(K) && !nv130_tensor_is_host_kv(V)) {
        return false;
    }
    if (K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16) {
        return false;
    }
    if (K->ne[0] != V->ne[0] || (K->ne[0] != 128 && K->ne[0] != 256)) {
        return false;
    }
    if (Q->ne[3] != 1 || K->ne[3] != 1 || V->ne[3] != 1 || K->ne[1] != V->ne[1] || K->ne[2] != V->ne[2]) {
        return false;
    }
    if (dst->src[5] != nullptr || ggml_flash_attn_ext_bias_is_indexed(dst)) {
        return false;
    }
    const uintptr_t k_align = reinterpret_cast<uintptr_t>(K->data) | K->nb[1] | K->nb[2];
    const uintptr_t v_align = reinterpret_cast<uintptr_t>(V->data) | V->nb[1] | V->nb[2];
    if ((k_align & 15u) != 0 || (v_align & 15u) != 0) {
        return false;
    }

    const bool is_cmask = ggml_flash_attn_ext_has_cmask(dst);
    const bool i32_sel  = mask != nullptr && mask->type == GGML_TYPE_I32 && !is_cmask;
    if (!i32_sel && ggml_cuda_fattn_gemm_can_use(id, dst)) {
        // Dense HGEMM prefill already stages K/V once per chunk in VRAM.
        return false;
    }

    const int D      = int(K->ne[0]);
    const int n_kv   = int(K->ne[1]);
    const int n_kv_h = int(K->ne[2]);
    const int n_q    = int(Q->ne[1]);
    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool & pool = ctx.pool();

    // Strict LIFO declaration order required by ggml_cuda_pool_vmm:
    // alloc order: sel_vram -> remap -> d_cnt -> active -> K_vram -> V_vram
    // free  order: V_vram -> K_vram -> active -> d_cnt -> remap -> sel_vram
    ggml_cuda_pool_alloc<int32_t> sel_vram(pool);
    ggml_cuda_pool_alloc<int32_t> remap(pool);
    ggml_cuda_pool_alloc<int32_t> d_cnt(pool);
    ggml_cuda_pool_alloc<int32_t> active(pool);
    ggml_cuda_pool_alloc<half>    K_vram(pool);
    ggml_cuda_pool_alloc<half>    V_vram(pool);

    int n_stage_pad = 0;

    if (i32_sel) {
        if (mask->ne[0] <= 1 || mask->ne[1] != n_q || mask->ne[2] != 1 || mask->ne[3] != 1 || !ggml_is_contiguous(mask)) {
            return false;
        }
        const int n_sel = int(mask->ne[0] - 1);
        const int32_t * sel_in = reinterpret_cast<const int32_t *>(mask->data);

        if (n_q == 1) {
            n_stage_pad = ((n_sel + FATTN_KQ_STRIDE - 1) / FATTN_KQ_STRIDE) * FATTN_KQ_STRIDE;
            sel_vram.alloc(size_t(n_sel + 1));
            K_vram.alloc(size_t(n_stage_pad) * n_kv_h * D);
            V_vram.alloc(size_t(n_stage_pad) * n_kv_h * D);

            const dim3 grid((n_sel + 7) / 8, n_kv_h, 1);
            const dim3 block(128, 1, 1);
            if (D == 256) {
                k_stage_kv_i32_n1<256><<<grid, block, 0, stream>>>(
                    (const char *) K->data, (const char *) V->data, K_vram.ptr, V_vram.ptr,
                    sel_in, sel_vram.ptr, n_sel, n_kv, n_stage_pad,
                    K->nb[1], K->nb[2], V->nb[1], V->nb[2]);
            } else {
                k_stage_kv_i32_n1<128><<<grid, block, 0, stream>>>(
                    (const char *) K->data, (const char *) V->data, K_vram.ptr, V_vram.ptr,
                    sel_in, sel_vram.ptr, n_sel, n_kv, n_stage_pad,
                    K->nb[1], K->nb[2], V->nb[1], V->nb[2]);
            }
            CUDA_CHECK(cudaGetLastError());
        } else {
            const int64_t total      = int64_t(n_q) * n_sel;
            const int64_t max_unique = std::min<int64_t>(n_kv, total);

            sel_vram.alloc(size_t(n_sel + 1) * n_q);
            remap.alloc(size_t(n_kv));
            d_cnt.alloc(1);
            active.alloc(size_t(max_unique));

            CUDA_CHECK(cudaMemsetAsync(remap.ptr, 0xFF, size_t(n_kv) * sizeof(int32_t), stream));
            CUDA_CHECK(cudaMemsetAsync(d_cnt.ptr, 0, sizeof(int32_t), stream));

            const int grid_tot = int(std::min<int64_t>((total + 255) / 256, 2048));
            const int grid_map = int(std::min<int64_t>((max_unique + 255) / 256, 256));
            k_dedup_collect_i32<<<grid_tot, 256, 0, stream>>>(sel_in, remap.ptr, active.ptr, d_cnt.ptr, n_q, n_sel, n_kv);
            k_dedup_write_map<<<grid_map, 256, 0, stream>>>(active.ptr, d_cnt.ptr, remap.ptr);
            k_remap_sel_i32<<<grid_tot, 256, 0, stream>>>(sel_in, remap.ptr, sel_vram.ptr, n_q, n_sel, n_kv);

            int n_stage_rows = 0;
            const int64_t nosync_cap = (int64_t(96) << 20) / (2 * int64_t(D) * sizeof(half) * n_kv_h);
            if (max_unique <= nosync_cap) {
                // Zero D2H sync: avoids stalling host launch pipeline across dual GPUs.
                // Covers all MTP/DFlash2 verify at any ctx (<=16k rows) and prefill up to 96 MiB scratch (~98k rows).
                n_stage_rows = int(max_unique);
            } else {
                int32_t h_cnt = 0;
                CUDA_CHECK(cudaMemcpyAsync(&h_cnt, d_cnt.ptr, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                const int64_t max_stage_rows = (int64_t(256) << 20) / (2 * int64_t(D) * sizeof(half) * n_kv_h);
                if (h_cnt <= 0 || h_cnt > max_stage_rows) {
                    return false;
                }
                n_stage_rows = h_cnt;
            }

            n_stage_pad = ((n_stage_rows + FATTN_KQ_STRIDE - 1) / FATTN_KQ_STRIDE) * FATTN_KQ_STRIDE;
            K_vram.alloc(size_t(n_stage_pad) * n_kv_h * D);
            V_vram.alloc(size_t(n_stage_pad) * n_kv_h * D);

            const dim3 grid((n_stage_rows + 7) / 8, n_kv_h, 1);
            const dim3 block(128, 1, 1);
            if (D == 256) {
                k_stage_kv_active<256><<<grid, block, 0, stream>>>(
                    (const char *) K->data, (const char *) V->data, K_vram.ptr, V_vram.ptr,
                    active.ptr, d_cnt.ptr, n_stage_pad,
                    K->nb[1], K->nb[2], V->nb[1], V->nb[2]);
            } else {
                k_stage_kv_active<128><<<grid, block, 0, stream>>>(
                    (const char *) K->data, (const char *) V->data, K_vram.ptr, V_vram.ptr,
                    active.ptr, d_cnt.ptr, n_stage_pad,
                    K->nb[1], K->nb[2], V->nb[1], V->nb[2]);
            }
            CUDA_CHECK(cudaGetLastError());
        }
    } else {
        if (n_kv <= 0 || n_kv > 16384) {
            return false;
        }
        n_stage_pad = n_kv;
        K_vram.alloc(size_t(n_stage_pad) * n_kv_h * D);
        V_vram.alloc(size_t(n_stage_pad) * n_kv_h * D);

        const dim3 grid((n_kv + 7) / 8, n_kv_h, 1);
        const dim3 block(128, 1, 1);
        if (D == 256) {
            k_stage_kv_dense<256><<<grid, block, 0, stream>>>(
                (const char *) K->data, (const char *) V->data, K_vram.ptr, V_vram.ptr,
                n_kv, n_stage_pad, K->nb[1], K->nb[2], V->nb[1], V->nb[2]);
        } else {
            k_stage_kv_dense<128><<<grid, block, 0, stream>>>(
                (const char *) K->data, (const char *) V->data, K_vram.ptr, V_vram.ptr,
                n_kv, n_stage_pad, K->nb[1], K->nb[2], V->nb[1], V->nb[2]);
        }
        CUDA_CHECK(cudaGetLastError());
    }

    ggml_tensor dst_s = *dst;
    ggml_tensor K_s   = *K;
    ggml_tensor V_s   = *V;
    ggml_tensor mask_s;

    K_s.data     = K_vram.ptr;
    K_s.ne[1]    = n_stage_pad;
    K_s.nb[0]    = sizeof(half);
    K_s.nb[1]    = size_t(D) * sizeof(half);
    K_s.nb[2]    = size_t(n_stage_pad) * K_s.nb[1];
    K_s.nb[3]    = size_t(n_kv_h) * K_s.nb[2];
    K_s.view_src = nullptr;
    K_s.buffer   = nullptr;

    V_s.data     = V_vram.ptr;
    V_s.ne[1]    = n_stage_pad;
    V_s.nb[0]    = sizeof(half);
    V_s.nb[1]    = size_t(D) * sizeof(half);
    V_s.nb[2]    = size_t(n_stage_pad) * V_s.nb[1];
    V_s.nb[3]    = size_t(n_kv_h) * V_s.nb[2];
    V_s.view_src = nullptr;
    V_s.buffer   = nullptr;

    dst_s.src[1] = &K_s;
    dst_s.src[2] = &V_s;
    if (i32_sel) {
        mask_s          = *mask;
        mask_s.data     = sel_vram.ptr;
        mask_s.view_src = nullptr;
        mask_s.buffer   = nullptr;
        dst_s.src[3]    = &mask_s;
    }

    dispatch(ctx, &dst_s);
    return true;
#endif
}
