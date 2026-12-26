#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-math.cuh"
#include "fattn-common.cuh"
#include "fattn-vec-quant.cuh"

static int ggml_cuda_fattn_vec_get_nthreads_host(const int cc) {
    return 128;
    GGML_UNUSED(cc);
}

static constexpr __device__ int ggml_cuda_fattn_vec_get_nthreads_device() {
    return 128;
}

// Currently llvm with the amdgcn target does not support unrolling loops
// that contain a break that can not be resolved at compile time.
#ifdef __clang__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wpass-failed"
#endif // __clang__
template<int D, int ncols, ggml_type type_K, ggml_type type_V, bool use_logit_softcap, bool bias_indexed, bool use_kv_rows> // D == head size
__launch_bounds__(ggml_cuda_fattn_vec_get_nthreads_device(), 1)
static __global__ void flash_attn_ext_vec(
        const float2 * Q_ptr,
        const char   * K_ptr,
        const char   * V_ptr,
        const half   * mask_ptr,
        const float * sinks_ptr,
        const int   * KV_max_ptr,
        const int   * KV_rows_ptr,
        float       * dst_ptr,
        float2      * dst_meta_ptr,
        const float scale,
        const float max_bias,
        const float m0,
        const float m1,
        const uint32_t n_head_log2,
        const float logit_softcap,
        const int32_t ne00, const uint3   ne01, const int32_t ne02, const int32_t ne03,
                            const int32_t s01,  const int32_t s02,  const int32_t s03,
        const int32_t ne10, const int32_t ne11, const int32_t ne12, const int32_t ne13,
                            const int32_t s11,  const int32_t s12,  const int64_t s13,
                            const int32_t s21,  const int32_t s22,  const int64_t s23,
                            const int32_t ne31, const int32_t ne32, const int32_t ne33,
                            const int32_t s31,  const int64_t s32,  const int64_t s33,
        const fattn_bias_indexed bias) {
    ggml_cuda_pdl_lc();
#ifdef FLASH_ATTN_AVAILABLE
    const float2 * GGML_CUDA_RESTRICT Q        = Q_ptr;
    const char  * GGML_CUDA_RESTRICT K        = K_ptr;
    const char  * GGML_CUDA_RESTRICT V        = V_ptr;
    const half  * GGML_CUDA_RESTRICT mask     = mask_ptr;
    const float * GGML_CUDA_RESTRICT sinks    = sinks_ptr;
    const int   * GGML_CUDA_RESTRICT KV_max   = KV_max_ptr;
    float       * GGML_CUDA_RESTRICT dst      = dst_ptr;
    float2      * GGML_CUDA_RESTRICT dst_meta = dst_meta_ptr;

    // Skip unused kernel variants for faster compilation:
    if (use_logit_softcap && !(D == 128 || D == 256)) {
        GGML_UNUSED_VARS(Q, K, V, mask, sinks, KV_max, dst, dst_meta, scale,
            max_bias, m0, m1, n_head_log2, logit_softcap,
            ne00, ne01, ne02, ne03,
                  s01,  s02,  s03,
            ne10, ne11, ne12, ne13,
                  s11,  s12,  s13,
                  s21,  s22,  s23,
                  ne31, ne32, ne33,
                  s31,  s32,  s33);
        NO_DEVICE_CODE;
        return;
    }

    //In this kernel Q, K, V are matrices while i, j, k are matrix indices.

    constexpr int cpy_nb = ggml_cuda_get_max_cpy_bytes();
    constexpr int cpy_ne = cpy_nb / 4;

#ifdef GGML_USE_HIP
#ifdef RDNA
    constexpr int nthreads_KQ_q = bias_indexed && type_K == GGML_TYPE_F8_E4M3 ? 16 : 2;
#else
    constexpr int nthreads_KQ_q = type_K == GGML_TYPE_F8_E4M3 && D == 256 && ncols == 2 ? 16 : 4;
#endif // RDNA
    constexpr int nthreads_V_q  = (D/4 < 32 ? D/4 : 32);
#else
    constexpr int nthreads_KQ_q = (D/4 < 32 ? D/4 : 32);
    constexpr int nthreads_V_q  = (D/4 < 32 ? D/4 : 32);
#endif // GGML_USE_HIP

    constexpr int nthreads    = ggml_cuda_fattn_vec_get_nthreads_device();
    constexpr int nthreads_KQ = (type_K == GGML_TYPE_F16 || type_K == GGML_TYPE_BF16) ? 128 / cpy_nb : nthreads_KQ_q;
    constexpr int nthreads_V  = (type_V == GGML_TYPE_F16 || type_V == GGML_TYPE_BF16) ? 128 / cpy_nb : nthreads_V_q;

    static_assert(WARP_SIZE % nthreads_KQ == 0, "bad nthreads_K");
    static_assert(WARP_SIZE % nthreads_V  == 0, "bad nthreads_V");

    constexpr int V_rows_per_thread = (type_V == GGML_TYPE_F16 || type_V == GGML_TYPE_BF16) ? 2*cpy_ne : 4;
    constexpr int V_cols_per_iter   = WARP_SIZE / nthreads_V;

    constexpr vec_dot_KQ_t vec_dot_KQ = get_vec_dot_KQ<type_K, D, nthreads_KQ>();
    constexpr bool Q_q8_1 = type_K != GGML_TYPE_F16 && type_K != GGML_TYPE_BF16 && type_K != GGML_TYPE_F8_E4M3 && type_K != GGML_TYPE_NVFP4;
#ifdef V_DOT2_F32_F16_AVAILABLE
    constexpr dequantize_V_t dequantize_V = get_dequantize_V<type_V, half,  V_rows_per_thread>();
#else
    constexpr dequantize_V_t dequantize_V = get_dequantize_V<type_V, float, V_rows_per_thread>();
#endif // V_DOT2_F32_F16_AVAILABLE

    const int ic0 = blockIdx.x * ncols; // Index of the Q/QKV column to work on.

    const int sequence = blockIdx.z / ne02;
    const int head = blockIdx.z - sequence*ne02;
    const fattn_bias_indexed head_bias = bias_indexed ? bias.for_head(int64_t(sequence)*ne01.z, head) : bias;
    const int gqa_ratio = ne02 / ne12; // With grouped query attention there are > 1 Q matrices per K, V matrix.
    Q += s03*sequence + s02* head              + s01*ic0;
    K += s13*sequence + s12*(head / gqa_ratio);
    V += s23*sequence + s22*(head / gqa_ratio);

    const half * maskh  = bias_indexed || mask ? mask + s33*(sequence % ne33) + s32*(head % ne32) + s31*ic0 : nullptr;

    const float slope = get_alibi_slope(max_bias, head, n_head_log2, m0, m1);

    static_assert(D % (2*WARP_SIZE) == 0, "D not divisible by 2*WARP_SIZE == 64.");
    constexpr int nwarps = nthreads / WARP_SIZE;
    const int tid = WARP_SIZE*threadIdx.y + threadIdx.x;
    __builtin_assume(tid < nthreads);

    constexpr int ne_KQ      = ncols*D;
    constexpr int ne_combine = nwarps*V_cols_per_iter*D;
#ifdef V_DOT2_F32_F16_AVAILABLE
    half2            VKQ[ncols][(D/2)/nthreads_V] = {{{0.0f, 0.0f}}};
    __shared__ half   KQ[ne_KQ > ne_combine ? ne_KQ : ne_combine];
#else
    float2           VKQ[ncols][(D/2)/nthreads_V] = {{{0.0f, 0.0f}}};
    __shared__ float  KQ[ne_KQ > ne_combine ? ne_KQ : ne_combine];
#endif // V_DOT2_F32_F16_AVAILABLE

    float KQ_max[ncols];
    float KQ_sum[ncols];
#pragma unroll
    for (int j = 0; j < ncols; ++j) {
        KQ_max[j] = -FLT_MAX/2.0f;
        KQ_sum[j] = 0.0f;
    }

    // Convert Q to float2 (f16 K) or q8_1 (quantized K) and store in registers:
#ifdef V_DOT2_F32_F16_AVAILABLE
    half2  Q_reg[ncols][(D/2)/nthreads_KQ]; // Will be initialized completely.
#else
    __align__(16) float2 Q_reg[ncols][(D/2)/nthreads_KQ] = {{{0.0f, 0.0f}}}; // May be only partially initialized.
#endif // V_DOT2_F32_F16_AVAILABLE
    int    Q_i32[ncols][1 > D/(sizeof(int)*nthreads_KQ) ? 1 : D/(sizeof(int)*nthreads_KQ)];
    float2  Q_ds[ncols][1 > D/(sizeof(int)*nthreads_KQ) ? 1 : D/(sizeof(int)*nthreads_KQ)];

    ggml_cuda_pdl_sync();
    if constexpr (Q_q8_1) {
#pragma unroll
        for (int j0 = 0; j0 < ncols; j0 += nwarps) {
            const int j = j0 + threadIdx.y;

            if (j0 + nwarps > ncols && j >= ncols) {
                break;
            }

            // Reuse KQ as temporary storage for converting Q to q8_1:
            int    * tmp_q_i32 = (int    *) &KQ[j*D];
            float2 * tmp_q_ds  = (float2 *) (tmp_q_i32 + D/sizeof(int));

            // Set memory to zero if out of bounds:
            if (ncols > 1 && ic0 + j >= int(ne01.z)) {
#pragma unroll
                for (int i0 = 0; i0 < int(D/sizeof(int)); i0 += WARP_SIZE) {
                    const int i = i0 + threadIdx.x;

                    if (i0 + WARP_SIZE <= int(D/sizeof(int)) || i < int(D/sizeof(int))) {
                        tmp_q_i32[i] = 0;
                    }
                }
                if (threadIdx.x < D/QK8_1) {
                    tmp_q_ds[threadIdx.x] = make_float2(0.0f, 0.0f);
                }
            } else {
                const float * Q_f = (const float *) (Q + j*s01);
                constexpr int nthreads_quantize = D/sizeof(int) < WARP_SIZE ? D/sizeof(int) : WARP_SIZE;
#pragma unroll
                for (int i0 = 0; i0 < int(D/sizeof(int)); i0 += nthreads_quantize) {
                    quantize_q8_1_to_shared<float2, nthreads_quantize>
                        (Q_f + i0*sizeof(int), scale, tmp_q_i32 + i0, tmp_q_ds + i0/QI8_1);
                }
            }
        }

        __syncthreads();

#pragma unroll
        for (int j = 0; j < ncols; ++j) {
            int    * tmp_q_i32 = (int    *) &KQ[j*D];
            float2 * tmp_q_ds  = (float2 *) (tmp_q_i32 + D/sizeof(int));

#pragma unroll
            for (int i0 = 0; i0 < int(D/sizeof(int)); i0 += nthreads_KQ) {
                const int i = i0 + (nthreads_KQ == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads_KQ);

                Q_i32[j][i0/nthreads_KQ] = tmp_q_i32[i];
                Q_ds[j][i0/nthreads_KQ]  = tmp_q_ds[i/QI8_1];
            }
        }

        __syncthreads();
    } else if constexpr (type_K == GGML_TYPE_F8_E4M3 || type_K == GGML_TYPE_NVFP4) {
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
            const float * Q_j = (const float *) (Q + j*s01);
#pragma unroll
            for (int i0 = 0; i0 < D; i0 += nthreads_KQ*4) {
                const int i = i0 + (threadIdx.x % nthreads_KQ)*4;
                float4 tmp = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (ncols == 1 || ic0 + j < int(ne01.z)) {
                    ggml_cuda_memcpy_1<sizeof(tmp)>(&tmp, Q_j + i);
                }
#ifdef V_DOT2_F32_F16_AVAILABLE
                const half2 scale_h2 = make_half2(scale, scale);
                Q_reg[j][i0/(2*nthreads_KQ) + 0] = __hmul2(make_half2(tmp.x, tmp.y), scale_h2);
                Q_reg[j][i0/(2*nthreads_KQ) + 1] = __hmul2(make_half2(tmp.z, tmp.w), scale_h2);
#else
                Q_reg[j][i0/(2*nthreads_KQ) + 0] = make_float2(tmp.x*scale, tmp.y*scale);
                Q_reg[j][i0/(2*nthreads_KQ) + 1] = make_float2(tmp.z*scale, tmp.w*scale);
#endif
            }
        }
    } else {
#ifdef V_DOT2_F32_F16_AVAILABLE
        const half2 scale_h2 = make_half2(scale, scale);
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
            const float2 * Q_j = Q + j*s01;
#pragma unroll
            for (int i0 = 0; i0 < D/2; i0 += nthreads_KQ*cpy_ne) {
                const int i = i0 + (nthreads_KQ == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads_KQ)*cpy_ne;

                __align__(16) float2 tmp[cpy_ne] = {{0.0f, 0.0f}};
                if (ncols == 1 || ic0 + j < int(ne01.z)) {
                    ggml_cuda_memcpy_1<cpy_nb>(tmp,            &Q_j[i]);
                    ggml_cuda_memcpy_1<cpy_nb>(tmp + cpy_ne/2, &Q_j[i + cpy_ne/2]);
                }
#pragma unroll
                for (int i1 = 0; i1 < cpy_ne; ++i1) {
                    Q_reg[j][i0/nthreads_KQ + i1] = make_half2(tmp[i1].x, tmp[i1].y);
                }
            }
#pragma unroll
            for (int k = 0; k < (D/2)/nthreads_KQ; ++k) {
                Q_reg[j][k] *= scale_h2;
            }
        }
#else
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
            const float2 * Q_j = Q + j*s01;
#pragma unroll
            for (int i0 = 0; i0 < D/2; i0 += nthreads_KQ*cpy_ne) {
                const int i = i0 + (nthreads_KQ == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads_KQ)*cpy_ne;
                if (ncols == 1 || ic0 + j < int(ne01.z)) {
                    ggml_cuda_memcpy_1<cpy_nb>(&Q_reg[j][i0/nthreads_KQ],            &Q_j[i]);
                    ggml_cuda_memcpy_1<cpy_nb>(&Q_reg[j][i0/nthreads_KQ + cpy_ne/2], &Q_j[i + cpy_ne/2]);
                }
            }
#pragma unroll
            for (int k = 0; k < (D/2)/nthreads_KQ; ++k) {
                Q_reg[j][k].x *= scale;
                Q_reg[j][k].y *= scale;
            }
        }
#endif // V_DOT2_F32_F16_AVAILABLE
    }

            const int k_VKQ_max = KV_max ? KV_max[sequence*gridDim.x + blockIdx.x] : ne11;
    const bool is_cmask = bias.cmask.enabled();
    const int64_t cm_seq_off = is_cmask ? (int64_t(sequence % ne33) * s33) : 0;
    const int32_t * rows = use_kv_rows ? KV_rows_ptr + int64_t(sequence)*ne11 : nullptr;
    if constexpr (!use_kv_rows) {
        K += blockIdx.y*nthreads * s11;
        V += blockIdx.y*nthreads * s21;
    }
    maskh += blockIdx.y*nthreads;
    for (int k_VKQ_0 = blockIdx.y*nthreads; k_VKQ_0 < k_VKQ_max; k_VKQ_0 += gridDim.y*nthreads,
             // Increment pointers after each loop:
             K += use_kv_rows ? 0 : gridDim.y*nthreads*s11, V += use_kv_rows ? 0 : gridDim.y*nthreads*s21, maskh += gridDim.y*nthreads) {

        // Calculate KQ tile and keep track of new maximum KQ values:
        float KQ_reg[ncols]; // KQ in registers.

        float KQ_max_new[ncols];
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
            KQ_max_new[j] = KQ_max[j];
        }

#pragma unroll
        for (int i_KQ_0 = 0; i_KQ_0 < nthreads_KQ; ++i_KQ_0) {
            const int i_KQ = threadIdx.y*WARP_SIZE + (nthreads_KQ == WARP_SIZE ? 0 : (threadIdx.x & ~(nthreads_KQ-1))) + i_KQ_0;
            const char * K_row = use_kv_rows ? K + int64_t(max(rows[k_VKQ_0 + i_KQ], 0))*s11 : K + i_KQ*s11;

#pragma unroll
            for (int j = 0; j < ncols; ++j) {
                float sum = vec_dot_KQ(K_row, Q_reg[j], Q_i32[j], Q_ds[j]);
                sum = warp_reduce_sum<nthreads_KQ>(sum);

                if (use_logit_softcap) {
                    sum = logit_softcap*tanhf(sum);
                }

                if constexpr (!bias_indexed) {
                    if ((mask || is_cmask) && (ncols == 1 || ic0 + j < int(ne01.z))) {
                        sum += slope*(is_cmask ? bias.cmask.value(ic0 + j, k_VKQ_0 + i_KQ, cm_seq_off) : __half2float(maskh[j*ne11 + i_KQ]));
                    }

                    KQ_max_new[j] = fmaxf(KQ_max_new[j], sum + FATTN_KQ_MAX_OFFSET);
                }

                if ((nthreads_KQ == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads_KQ) == uint32_t(i_KQ_0)) {
                    KQ_reg[j] = sum;
                }
            }
        }

#pragma unroll
        for (int j = 0; j < ncols; ++j) {
            if constexpr (bias_indexed) {
                const int k = k_VKQ_0 + tid;
                const float m = head_bias.add(__half2float(maskh[j*ne11 + tid]), ic0 + j, k);
                KQ_reg[j] += slope*m;
                KQ_max_new[j] = fmaxf(KQ_max[j], KQ_reg[j] + FATTN_KQ_MAX_OFFSET);
            }
#pragma unroll
            for (int offset = bias_indexed ? 1 : nthreads_KQ; offset < WARP_SIZE; offset <<= 1) {
                KQ_max_new[j] = fmaxf(KQ_max_new[j], ggml_cuda_shfl_xor(KQ_max_new[j], offset, WARP_SIZE));
            }
            const float KQ_max_scale = expf(KQ_max[j] - KQ_max_new[j]);
            KQ_max[j] = KQ_max_new[j];

            KQ_reg[j] = expf(KQ_reg[j] - KQ_max[j]);
            KQ_sum[j] = KQ_sum[j]*KQ_max_scale + KQ_reg[j];
            KQ[j*nthreads + tid] = KQ_reg[j];

#ifdef V_DOT2_F32_F16_AVAILABLE
            const half2 KQ_max_scale_h2 = make_half2(KQ_max_scale, KQ_max_scale);
#pragma unroll
            for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V) {
                VKQ[j][i_VKQ_0/nthreads_V] *= KQ_max_scale_h2;
            }
#else
#pragma unroll
            for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V) {
                VKQ[j][i_VKQ_0/nthreads_V].x *= KQ_max_scale;
                VKQ[j][i_VKQ_0/nthreads_V].y *= KQ_max_scale;
            }
#endif // V_DOT2_F32_F16_AVAILABLE
        }

        ggml_cuda_syncwarp(); // Needed for KQ synchronization.

#pragma unroll
        for (int k0 = 0; k0 < WARP_SIZE; k0 += V_cols_per_iter) {
            const int k = threadIdx.y*WARP_SIZE + k0 + (nthreads_V == WARP_SIZE ? 0 : threadIdx.x / nthreads_V);
            const char * V_row = V + (use_kv_rows ? int64_t(max(rows[k_VKQ_0 + k], 0))*s21 : k*s21);

#ifdef V_DOT2_F32_F16_AVAILABLE
            half2 KQ_k[ncols];
#pragma unroll
            for (int j = 0; j < ncols; ++j) {
                KQ_k[j] = __half2half2(KQ[j*nthreads + k]);
            }
#pragma unroll
            for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V*V_rows_per_thread/2) {
                half2 tmp[V_rows_per_thread/2];
                if constexpr (type_V == GGML_TYPE_BF16) {
                    float2 tmp_f[V_rows_per_thread/2];
                    dequantize_V(V_row, tmp_f,
                        2*i_VKQ_0 + (nthreads_V == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads_V)*V_rows_per_thread);
#pragma unroll
                    for (int i_VKQ_1 = 0; i_VKQ_1 < V_rows_per_thread/2; ++i_VKQ_1) {
                        tmp[i_VKQ_1] = __float22half2_rn(tmp_f[i_VKQ_1]);
                    }
                } else {
                    dequantize_V(V_row, tmp,
                        2*i_VKQ_0 + (nthreads_V == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads_V)*V_rows_per_thread);
                }
#pragma unroll
                for (int i_VKQ_1 = 0; i_VKQ_1 < V_rows_per_thread/2; ++i_VKQ_1) {
#pragma unroll
                    for (int j = 0; j < ncols; ++j) {
                        VKQ[j][i_VKQ_0/nthreads_V + i_VKQ_1] += tmp[i_VKQ_1]*KQ_k[j];
                    }
                }
            }
#else
            float KQ_k[ncols];
#pragma unroll
            for (int j = 0; j < ncols; ++j) {
                KQ_k[j] = KQ[j*nthreads + k];
            }
#pragma unroll
            for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V*V_rows_per_thread/2) {
                float2 tmp[V_rows_per_thread/2];
                dequantize_V(V_row, tmp,
                    2*i_VKQ_0 + (nthreads_V == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads_V)*V_rows_per_thread);
#pragma unroll
                for (int i_VKQ_1 = 0; i_VKQ_1 < V_rows_per_thread/2; ++i_VKQ_1) {
#pragma unroll
                    for (int j = 0; j < ncols; ++j) {
                        VKQ[j][i_VKQ_0/nthreads_V + i_VKQ_1].x += tmp[i_VKQ_1].x*KQ_k[j];
                        VKQ[j][i_VKQ_0/nthreads_V + i_VKQ_1].y += tmp[i_VKQ_1].y*KQ_k[j];
                    }
                }
            }
#endif // V_DOT2_F32_F16_AVAILABLE
        }

        ggml_cuda_syncwarp(); // Needed for KQ synchronization.
    }

    if (sinks && blockIdx.y == 0) {
        const float sink = sinks[head];

#pragma unroll
        for (int j0 = 0; j0 < ncols; j0 += nwarps) {
            const int j = j0 + threadIdx.y;

            if (j0 + nwarps > ncols && j >= ncols) {
                break;
            }

            const float kqmax_new_j = fmaxf(sink, KQ_max[j]);
            const float KQ_max_scale = expf(KQ_max[j] - kqmax_new_j);
            KQ_max[j] = kqmax_new_j;

            KQ_sum[j] = KQ_sum[j]*KQ_max_scale + (threadIdx.x == 0 ? expf(sink - KQ_max[j]) : 0.0f);

#ifdef V_DOT2_F32_F16_AVAILABLE
            const half2 KQ_max_scale_h2 = make_half2(KQ_max_scale, KQ_max_scale);
#pragma unroll
            for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V) {
                VKQ[j][i_VKQ_0/nthreads_V] *= KQ_max_scale_h2;
            }
#else
#pragma unroll
            for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V) {
                VKQ[j][i_VKQ_0/nthreads_V].x *= KQ_max_scale;
                VKQ[j][i_VKQ_0/nthreads_V].y *= KQ_max_scale;
            }
#endif // V_DOT2_F32_F16_AVAILABLE
        }
    }

    __shared__ float KQ_max_shared[ncols][WARP_SIZE];
    __shared__ float KQ_sum_shared[ncols][WARP_SIZE];
#pragma unroll
    for (int j = 0; j < ncols; ++j) {
        if (threadIdx.y == 0) {
            KQ_max_shared[j][threadIdx.x] = -FLT_MAX/2.0f;
            KQ_sum_shared[j][threadIdx.x] = 0.0f;
        }
    }

    __syncthreads();

#pragma unroll
    for (int j = 0; j < ncols; ++j) {
        if (threadIdx.x == 0) {
            KQ_max_shared[j][threadIdx.y] = KQ_max[j];
        }
    }
    __syncthreads();

#pragma unroll
    for (int j_VKQ = 0; j_VKQ < ncols; ++j_VKQ) {
        if (ncols > 1 && ic0 + j_VKQ >= int(ne01.z)) {
            break;
        }

        float kqmax_new = KQ_max_shared[j_VKQ][threadIdx.x];
        kqmax_new = warp_reduce_max(kqmax_new);
        const float kqmax_scale = expf(KQ_max[j_VKQ] - kqmax_new);
        KQ_max[j_VKQ] = kqmax_new;

#ifdef V_DOT2_F32_F16_AVAILABLE
        half2 * VKQ_tmp = (half2 *) KQ + threadIdx.y*(V_cols_per_iter*D/2)
            + (nthreads_V == WARP_SIZE ? 0 : threadIdx.x / nthreads_V)*(D/2);

        const half2 kqmax_scale_h2 = make_half2(kqmax_scale, kqmax_scale);
#pragma unroll
        for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V) {
            VKQ[j_VKQ][i_VKQ_0/nthreads_V] *= kqmax_scale_h2;
        }
#pragma unroll
        for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V*V_rows_per_thread/2) {
            const int i_VKQ = i_VKQ_0 + (nthreads_V == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads_V)*(V_rows_per_thread/2);

            ggml_cuda_memcpy_1<V_rows_per_thread*sizeof(half)>(VKQ_tmp + i_VKQ, &VKQ[j_VKQ][i_VKQ_0/nthreads_V]);
        }
#else
        float2 * VKQ_tmp = (float2 *) KQ + threadIdx.y*(V_cols_per_iter*D/2)
            + (nthreads_V == WARP_SIZE ? 0 : threadIdx.x / nthreads_V)*(D/2);

#pragma unroll
        for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V) {
            VKQ[j_VKQ][i_VKQ_0/nthreads_V].x *= kqmax_scale;
            VKQ[j_VKQ][i_VKQ_0/nthreads_V].y *= kqmax_scale;
        }
#pragma unroll
        for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V*V_rows_per_thread/2) {
            const int i_VKQ = i_VKQ_0 + (nthreads_V == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads_V)*(V_rows_per_thread/2);

            ggml_cuda_memcpy_1<V_rows_per_thread/2*sizeof(float)>(VKQ_tmp + i_VKQ,                       &VKQ[j_VKQ][i_VKQ_0/nthreads_V]);
            ggml_cuda_memcpy_1<V_rows_per_thread/2*sizeof(float)>(VKQ_tmp + i_VKQ + V_rows_per_thread/4, &VKQ[j_VKQ][i_VKQ_0/nthreads_V + V_rows_per_thread/4]);
        }
#endif // V_DOT2_F32_F16_AVAILABLE

        KQ_sum[j_VKQ] *= kqmax_scale;
        KQ_sum[j_VKQ] = warp_reduce_sum<WARP_SIZE, true>(KQ_sum[j_VKQ]);
        if (threadIdx.x == 0) {
            KQ_sum_shared[j_VKQ][threadIdx.y] = KQ_sum[j_VKQ];
        }

        __syncthreads();

        if (nthreads <= D || tid < D) {
            KQ_sum[j_VKQ] = KQ_sum_shared[j_VKQ][threadIdx.x];
            KQ_sum[j_VKQ] = warp_reduce_sum(KQ_sum[j_VKQ]);

#pragma unroll
            for (int i0 = 0; i0 < D; i0 += nthreads) {
                float dst_val = 0;
#pragma unroll
                for (int w = 0; w < nwarps; ++w) {
#pragma unroll
                    for (int v = 0; v < V_cols_per_iter; ++v) {
                        dst_val += float(KQ[w*V_cols_per_iter*D + v*D + i0 + tid]);
                    }
                }
                if (gridDim.y == 1) {
                    dst_val = fattn_normalize(dst_val, KQ_sum[j_VKQ]);
                }
                dst[(((sequence*int(ne01.z) + ic0 + j_VKQ)*ne02 + head)*gridDim.y + blockIdx.y)*D + i0 + tid] = dst_val;
            }
        }

        if (j_VKQ < ncols-1) {
            __syncthreads();
        }

    }

    if (gridDim.y != 1 && tid < ncols && (ncols == 1 || ic0 + tid < int(ne01.z))) {
        dst_meta[((sequence*int(ne01.z) + ic0 + tid)*ne02 + head)*gridDim.y + blockIdx.y] = make_float2(KQ_max[tid], KQ_sum[tid]);
    }
#else
    GGML_UNUSED_VARS(Q_ptr, K_ptr, V_ptr, mask_ptr, sinks_ptr, KV_max_ptr, KV_rows_ptr, dst_ptr, dst_meta_ptr, scale,
        max_bias, m0, m1, n_head_log2, logit_softcap,
        ne00, ne01, ne02, ne03,
              s01,  s02,  s03,
        ne10, ne11, ne12, ne13,
              s11,  s12,  s13,
              s21,  s22,  s23,
              ne31, ne32, ne33,
              s31,  s32,  s33, bias);
    NO_DEVICE_CODE;
#endif // FLASH_ATTN_AVAILABLE
}
#ifdef __clang__
#pragma clang diagnostic pop
#endif // __clang__

template <int D, int cols_per_block, ggml_type type_K, ggml_type type_V, bool use_logit_softcap>
void ggml_cuda_flash_attn_ext_vec_case_impl(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;

    const int nthreads = ggml_cuda_fattn_vec_get_nthreads_host(cc);
    const int nwarps   = nthreads / WARP_SIZE;
    fattn_kernel_t fattn_kernel = flash_attn_ext_vec<D, cols_per_block, type_K, type_V, use_logit_softcap, false, false>;
    if constexpr (cols_per_block == 1 && !use_logit_softcap) {
        if (dst->src[5]) {
            fattn_kernel = flash_attn_ext_vec<D, cols_per_block, type_K, type_V, use_logit_softcap, false, true>;
        }
    }
    if constexpr (cols_per_block == 1 && (D == 64 || D == 128) && !use_logit_softcap) {
        if (ggml_flash_attn_ext_bias_is_indexed(dst)) {
            fattn_kernel = dst->src[5] ? flash_attn_ext_vec<D, cols_per_block, type_K, type_V, use_logit_softcap, true, true>
                                       : flash_attn_ext_vec<D, cols_per_block, type_K, type_V, use_logit_softcap, true, false>;
        }
    }
    const bool need_f16_K = type_K == GGML_TYPE_F16;
    const bool need_f16_V = type_V == GGML_TYPE_F16;
    constexpr size_t nbytes_shared = 0;
    launch_fattn<D, cols_per_block, 1, char, char>(ctx, dst, fattn_kernel, nwarps, nbytes_shared, D, need_f16_K, need_f16_V, false, false);
}

// Load each Q8_0 K block once and reuse across all ncols GQA heads (pure INT/dp4a + FP32).
template <int D, int nthreads, int ncols>
static __device__ __forceinline__ void vec_dot_fattn_vec_KQ_q8_0_multi(
        const char * GGML_CUDA_RESTRICT K_c,
        const int Q_q8[ncols][1 > D/(sizeof(int)*nthreads) ? 1 : D/(sizeof(int)*nthreads)],
        const float2 Q_ds[ncols][1 > D/(sizeof(int)*nthreads) ? 1 : D/(sizeof(int)*nthreads)],
        float sums[ncols]) {
    const block_q8_0 * K_q8_0 = (const block_q8_0 *) K_c;
#pragma unroll
    for (int j = 0; j < ncols; ++j) {
        sums[j] = 0.0f;
    }
#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < int(D/sizeof(int)); k_KQ_0 += nthreads) {
        const int k_KQ = k_KQ_0 + (nthreads == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads);
        const int ib   = k_KQ / QI8_0;
        const int iqs  = k_KQ % QI8_0;

        int v;
        ggml_cuda_memcpy_1<sizeof(v), 2>(&v, K_q8_0[ib].qs + 4*iqs);
        const float kd = __half2float(K_q8_0[ib].d);
        const int r = k_KQ_0 / nthreads;
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
            sums[j] += vec_dot_q8_0_q8_1_impl<float, 1>(&v, &Q_q8[j][r], kd, Q_ds[j][r].x);
        }
    }
}

// Fast FP16 HFMA2 vector FA kernel for non-TC fast-FP16 GPUs (NV130 sm_60, NV168 sm_75).
template<int D, int ncols1, ggml_type type_K, ggml_type type_V, bool use_logit_softcap, int ncols2 = 1, bool use_regkq = false>
__launch_bounds__(
    ggml_cuda_fattn_vec_get_nthreads_device(),
    ((type_K == GGML_TYPE_F8_E4M3 && type_V == GGML_TYPE_F8_E4M3) || type_V == GGML_TYPE_NVFP4) ? 2 : 1)
static __global__ void flash_attn_ext_vec_hfma2(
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
#if defined(FLASH_ATTN_AVAILABLE) && (NV130 || NV134 || NV168)
    const char * Q_ptr     = (const char *) Q_ptr_f2;
    const char * mask_ptr  = (const char *) mask_ptr_h;
    const char * sinks_ptr = (const char *) sinks_ptr_f;
    const int32_t nb01 = s01 * sizeof(float2);
    const int32_t nb02 = s02 * sizeof(float2);
    const int32_t nb03 = s03 * sizeof(float2);
    const int32_t nb31 = s31 * sizeof(half);
    const int64_t nb32 = s32 * sizeof(half);
    const int64_t nb33 = s33 * sizeof(half);
    GGML_UNUSED(bias);
    ggml_cuda_pdl_lc();

    const char * GGML_CUDA_RESTRICT Q        = Q_ptr;
    const char * GGML_CUDA_RESTRICT K        = K_ptr;
    const char * GGML_CUDA_RESTRICT V        = V_ptr;
    const char * GGML_CUDA_RESTRICT mask     = mask_ptr;
    const char * GGML_CUDA_RESTRICT sinks    = sinks_ptr;
    const int  * GGML_CUDA_RESTRICT KV_max   = KV_max_ptr;
    float      * GGML_CUDA_RESTRICT dst      = dst_ptr;
    float2     * GGML_CUDA_RESTRICT dst_meta = dst_meta_ptr;
    GGML_UNUSED(KV_rows_ptr);

    if (use_logit_softcap && !(D == 128 || D == 256)) {
        GGML_UNUSED_VARS(Q, K, V, mask, sinks, KV_max, dst, dst_meta, scale,
            max_bias, m0, m1, n_head_log2, logit_softcap,
            ne00, ne01, ne02, ne03,
                  nb01, nb02, nb03,
            ne10, ne11, ne12, ne13,
                  nb11, nb12, nb13,
                  nb21, nb22, nb23,
                  ne31, ne32, ne33,
                  nb31, nb32, nb33);
        NO_DEVICE_CODE;
        return;
    }

    constexpr int ncols = ncols1 * ncols2;
    constexpr int cpy_nb = ggml_cuda_get_max_cpy_bytes();
    constexpr int cpy_ne = cpy_nb / 4;

    constexpr int nthreads_KQ_q = (D/4 < 32 ? D/4 : 32);
    constexpr int nthreads_V_q  = (D/4 < 32 ? D/4 : 32);

    constexpr bool fast_f8_kv   = (type_K == GGML_TYPE_F8_E4M3 && type_V == GGML_TYPE_F8_E4M3);
    constexpr bool fast_fp4_k   = (type_K == GGML_TYPE_NVFP4);
    constexpr bool fast_fp4_v   = (type_V == GGML_TYPE_NVFP4);
    constexpr bool fast_f8_k    = (type_K == GGML_TYPE_F8_E4M3 && (fast_f8_kv || fast_fp4_v));
    constexpr bool fast_hfma2_kv = fast_f8_kv || fast_fp4_v;
#ifdef V_DOT2_F32_F16_AVAILABLE
    constexpr bool fp16_vec_acc = true;
#elif NV134
    // GP104 (sm_61) has 1/64-rate FP16; keep Q_reg, KQ, and VKQ in FP32.
    constexpr bool fp16_vec_acc = false;
#else
    constexpr bool fp16_vec_acc = fast_hfma2_kv;
#endif

    constexpr int nthreads        = ggml_cuda_fattn_vec_get_nthreads_device();
    constexpr int nthreads_f8_16B = (D / 16 < 8) ? (D / 16) : 8;
    constexpr int nthreads_KQ     = fast_hfma2_kv ? nthreads_f8_16B : ((type_K == GGML_TYPE_F16 || type_K == GGML_TYPE_BF16) ? 128 / cpy_nb : nthreads_KQ_q);
    constexpr int nthreads_V      = fast_hfma2_kv ? nthreads_f8_16B : ((type_V == GGML_TYPE_F16 || type_V == GGML_TYPE_BF16) ? 128 / cpy_nb : nthreads_V_q);

    static_assert(WARP_SIZE % nthreads_KQ == 0, "bad nthreads_K");
    static_assert(WARP_SIZE % nthreads_V  == 0, "bad nthreads_V");

    constexpr int V_rows_per_thread = fast_hfma2_kv ? 16 : ((type_V == GGML_TYPE_F16 || type_V == GGML_TYPE_BF16) ? 2*cpy_ne : 4);
    constexpr int V_cols_per_iter   = WARP_SIZE / nthreads_V;

    constexpr vec_dot_KQ_t vec_dot_KQ = fast_f8_kv ? vec_dot_fattn_vec_KQ_f8_e4m3<D, nthreads_KQ, true> : get_vec_dot_KQ<type_K, D, nthreads_KQ>();
    constexpr bool Q_q8_1 = type_K != GGML_TYPE_F16 && type_K != GGML_TYPE_BF16 && type_K != GGML_TYPE_F8_E4M3 && type_K != GGML_TYPE_NVFP4;
    constexpr dequantize_V_t dequantize_V = get_dequantize_V<type_V, std::conditional_t<fp16_vec_acc, half, float>, fast_hfma2_kv ? 8 : V_rows_per_thread>();

    const int col_Q_0 = blockIdx.x * ncols1;

    const int sequence  = blockIdx.z / (ne02 / ncols2);
    const int head0     = blockIdx.z * ncols2 - sequence * ne02;
    const int gqa_ratio = ne02 / ne12;
    Q += nb03*sequence + nb02*head0               + nb01*col_Q_0;
    K += nb13*sequence + nb12*(head0 / gqa_ratio);
    V += nb23*sequence + nb22*(head0 / gqa_ratio);

    const half * maskh = mask ? (const half *) (mask + nb33*(sequence % ne33) + nb32*(head0 % ne32) + nb31*col_Q_0) : nullptr;
    const float slope  = ncols2 == 1 ? get_alibi_slope(max_bias, head0, n_head_log2, m0, m1) : 1.0f;

    static_assert(D % (2*WARP_SIZE) == 0, "D not divisible by 2*WARP_SIZE == 64.");
    constexpr int nwarps = nthreads / WARP_SIZE;
    const int tid = WARP_SIZE*threadIdx.y + threadIdx.x;
    __builtin_assume(tid < nthreads);

    // Ensure KQ holds both Q quantization (ncols*D) and softmax scores (ncols*nthreads when D < nthreads).
    constexpr int ne_KQ      = ncols*(D > nthreads ? D : nthreads);
    constexpr int ne_combine = nwarps*V_cols_per_iter*D;
    std::conditional_t<fp16_vec_acc, half2, float2> VKQ[ncols][(D/2)/nthreads_V] = {{{0.0f, 0.0f}}};
    __shared__ std::conditional_t<fp16_vec_acc, half, float> KQ[ne_KQ > ne_combine ? ne_KQ : ne_combine];

    float KQ_max[ncols];
    float KQ_sum[ncols];
#pragma unroll
    for (int j = 0; j < ncols; ++j) {
        KQ_max[j] = -FLT_MAX/2.0f;
        KQ_sum[j] = 0.0f;
    }

    __align__(16) std::conditional_t<fp16_vec_acc, half2, float2> Q_reg[ncols][(D/2)/nthreads_KQ];
    int    Q_i32[ncols][1 > D/(sizeof(int)*nthreads_KQ) ? 1 : D/(sizeof(int)*nthreads_KQ)];
    float2  Q_ds[ncols][1 > D/(sizeof(int)*nthreads_KQ) ? 1 : D/(sizeof(int)*nthreads_KQ)];

    ggml_cuda_pdl_sync();
    if constexpr (Q_q8_1) {
#pragma unroll
        for (int j0 = 0; j0 < ncols; j0 += nwarps) {
            const int j = j0 + threadIdx.y;
            if (j0 + nwarps > ncols && j >= ncols) {
                break;
            }
            int    * tmp_q_i32 = (int    *) &KQ[j*D];
            float2 * tmp_q_ds  = (float2 *) (tmp_q_i32 + D/sizeof(int));
            if (ncols1 > 1 && col_Q_0 + (j / ncols2) >= int(ne01.z)) {
#pragma unroll
                for (int i0 = 0; i0 < int(D/sizeof(int)); i0 += WARP_SIZE) {
                    const int i = i0 + threadIdx.x;
                    if (i0 + WARP_SIZE <= int(D/sizeof(int)) || i < int(D/sizeof(int))) {
                        tmp_q_i32[i] = 0;
                    }
                }
                if (threadIdx.x < D/QK8_1) {
                    tmp_q_ds[threadIdx.x] = make_float2(0.0f, 0.0f);
                }
            } else {
                const float * Q_f = (const float *) (Q + (j % ncols2)*nb02 + (j / ncols2)*nb01);
                constexpr int nthreads_quantize = D/sizeof(int) < WARP_SIZE ? D/sizeof(int) : WARP_SIZE;
#pragma unroll
                for (int i0 = 0; i0 < int(D/sizeof(int)); i0 += nthreads_quantize) {
                    quantize_q8_1_to_shared<float2, nthreads_quantize>
                        (Q_f + i0*sizeof(int), scale, tmp_q_i32 + i0, tmp_q_ds + i0/QI8_1);
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
            int    * tmp_q_i32 = (int    *) &KQ[j*D];
            float2 * tmp_q_ds  = (float2 *) (tmp_q_i32 + D/sizeof(int));
#pragma unroll
            for (int i0 = 0; i0 < int(D/sizeof(int)); i0 += nthreads_KQ) {
                const int i = i0 + (nthreads_KQ == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads_KQ);
                Q_i32[j][i0/nthreads_KQ] = tmp_q_i32[i];
                Q_ds[j][i0/nthreads_KQ]  = tmp_q_ds[i/QI8_1];
            }
        }
        __syncthreads();
    } else if constexpr (type_K == GGML_TYPE_F8_E4M3 || type_K == GGML_TYPE_NVFP4) {
        const float q_scale = fast_f8_k ? (fp16_vec_acc ? (scale * 64.0f) : (scale * 256.0f))
                                        : ((fast_fp4_k && fp16_vec_acc && fast_hfma2_kv) ? (scale * 256.0f) : scale);
        if constexpr ((fast_f8_k || (fast_fp4_k && fast_hfma2_kv)) && (D % (nthreads_KQ * 16) == 0)) {
#pragma unroll
            for (int j = 0; j < ncols; ++j) {
                const float * Q_j = (const float *) (Q + (j % ncols2)*nb02 + (j / ncols2)*nb01);
#pragma unroll
                for (int i0 = 0; i0 < D; i0 += nthreads_KQ*16) {
                    const int i = i0 + (threadIdx.x % nthreads_KQ)*16;
                    float4 f0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    float4 f1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    float4 f2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    float4 f3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (ncols1 == 1 || col_Q_0 + (j / ncols2) < int(ne01.z)) {
                        ggml_cuda_memcpy_1<sizeof(f0)>(&f0, Q_j + i +  0);
                        ggml_cuda_memcpy_1<sizeof(f1)>(&f1, Q_j + i +  4);
                        ggml_cuda_memcpy_1<sizeof(f2)>(&f2, Q_j + i +  8);
                        ggml_cuda_memcpy_1<sizeof(f3)>(&f3, Q_j + i + 12);
                    }
                    const int base = i0 / (2 * nthreads_KQ);
                    if constexpr (fp16_vec_acc) {
                        if constexpr (fast_f8_k) {
                            Q_reg[j][base + 0] = make_half2(f0.x*q_scale, f0.z*q_scale);
                            Q_reg[j][base + 1] = make_half2(f0.y*q_scale, f0.w*q_scale);
                            Q_reg[j][base + 2] = make_half2(f1.x*q_scale, f1.z*q_scale);
                            Q_reg[j][base + 3] = make_half2(f1.y*q_scale, f1.w*q_scale);
                            Q_reg[j][base + 4] = make_half2(f2.x*q_scale, f2.z*q_scale);
                            Q_reg[j][base + 5] = make_half2(f2.y*q_scale, f2.w*q_scale);
                            Q_reg[j][base + 6] = make_half2(f3.x*q_scale, f3.z*q_scale);
                            Q_reg[j][base + 7] = make_half2(f3.y*q_scale, f3.w*q_scale);
                        } else {
                            Q_reg[j][base + 0] = make_half2(f0.x*q_scale, f0.y*q_scale);
                            Q_reg[j][base + 1] = make_half2(f0.z*q_scale, f0.w*q_scale);
                            Q_reg[j][base + 2] = make_half2(f1.x*q_scale, f1.y*q_scale);
                            Q_reg[j][base + 3] = make_half2(f1.z*q_scale, f1.w*q_scale);
                            Q_reg[j][base + 4] = make_half2(f2.x*q_scale, f2.y*q_scale);
                            Q_reg[j][base + 5] = make_half2(f2.z*q_scale, f2.w*q_scale);
                            Q_reg[j][base + 6] = make_half2(f3.x*q_scale, f3.y*q_scale);
                            Q_reg[j][base + 7] = make_half2(f3.z*q_scale, f3.w*q_scale);
                        }
                    } else {
                        if constexpr (fast_f8_k) {
                            Q_reg[j][base + 0] = make_float2(f0.x*q_scale, f0.z*q_scale);
                            Q_reg[j][base + 1] = make_float2(f0.y*q_scale, f0.w*q_scale);
                            Q_reg[j][base + 2] = make_float2(f1.x*q_scale, f1.z*q_scale);
                            Q_reg[j][base + 3] = make_float2(f1.y*q_scale, f1.w*q_scale);
                            Q_reg[j][base + 4] = make_float2(f2.x*q_scale, f2.z*q_scale);
                            Q_reg[j][base + 5] = make_float2(f2.y*q_scale, f2.w*q_scale);
                            Q_reg[j][base + 6] = make_float2(f3.x*q_scale, f3.z*q_scale);
                            Q_reg[j][base + 7] = make_float2(f3.y*q_scale, f3.w*q_scale);
                        } else {
                            Q_reg[j][base + 0] = make_float2(f0.x*q_scale, f0.y*q_scale);
                            Q_reg[j][base + 1] = make_float2(f0.z*q_scale, f0.w*q_scale);
                            Q_reg[j][base + 2] = make_float2(f1.x*q_scale, f1.y*q_scale);
                            Q_reg[j][base + 3] = make_float2(f1.z*q_scale, f1.w*q_scale);
                            Q_reg[j][base + 4] = make_float2(f2.x*q_scale, f2.y*q_scale);
                            Q_reg[j][base + 5] = make_float2(f2.z*q_scale, f2.w*q_scale);
                            Q_reg[j][base + 6] = make_float2(f3.x*q_scale, f3.y*q_scale);
                            Q_reg[j][base + 7] = make_float2(f3.z*q_scale, f3.w*q_scale);
                        }
                    }
                }
                if constexpr (fp16_vec_acc) {
#pragma unroll
                    for (int k = 0; k < (D/2)/nthreads_KQ; ++k) {
                        uint32_t q_bits;
                        memcpy(&q_bits, &Q_reg[j][k], sizeof(q_bits));
                        asm volatile("" : "+r"(q_bits));
                        memcpy(&Q_reg[j][k], &q_bits, sizeof(q_bits));
                    }
                }
            }
        } else if constexpr (fp16_vec_acc && fast_f8_k && (D % (nthreads_KQ * 8) == 0)) {
#pragma unroll
            for (int j = 0; j < ncols; ++j) {
                const float * Q_j = (const float *) (Q + (j % ncols2)*nb02 + (j / ncols2)*nb01);
#pragma unroll
                for (int i0 = 0; i0 < D; i0 += nthreads_KQ*8) {
                    const int i = i0 + (threadIdx.x % nthreads_KQ)*8;
                    float4 tmp0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    float4 tmp1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (ncols1 == 1 || col_Q_0 + (j / ncols2) < int(ne01.z)) {
                        ggml_cuda_memcpy_1<sizeof(tmp0)>(&tmp0, Q_j + i + 0);
                        ggml_cuda_memcpy_1<sizeof(tmp1)>(&tmp1, Q_j + i + 4);
                    }
                    Q_reg[j][i0/(2*nthreads_KQ) + 0] = make_half2(tmp0.x*q_scale, tmp0.y*q_scale);
                    Q_reg[j][i0/(2*nthreads_KQ) + 1] = make_half2(tmp0.z*q_scale, tmp0.w*q_scale);
                    Q_reg[j][i0/(2*nthreads_KQ) + 2] = make_half2(tmp1.x*q_scale, tmp1.y*q_scale);
                    Q_reg[j][i0/(2*nthreads_KQ) + 3] = make_half2(tmp1.z*q_scale, tmp1.w*q_scale);
                }
            }
        } else {
#pragma unroll
            for (int j = 0; j < ncols; ++j) {
                const float * Q_j = (const float *) (Q + (j % ncols2)*nb02 + (j / ncols2)*nb01);
#pragma unroll
                for (int i0 = 0; i0 < D; i0 += nthreads_KQ*4) {
                    const int i = i0 + (threadIdx.x % nthreads_KQ)*4;
                    float4 tmp = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (ncols1 == 1 || col_Q_0 + (j / ncols2) < int(ne01.z)) {
                        ggml_cuda_memcpy_1<sizeof(tmp)>(&tmp, Q_j + i);
                    }
                    if constexpr (fp16_vec_acc) {
                        Q_reg[j][i0/(2*nthreads_KQ) + 0] = make_half2(tmp.x*q_scale, tmp.y*q_scale);
                        Q_reg[j][i0/(2*nthreads_KQ) + 1] = make_half2(tmp.z*q_scale, tmp.w*q_scale);
                    } else {
                        Q_reg[j][i0/(2*nthreads_KQ) + 0] = make_float2(tmp.x*q_scale, tmp.y*q_scale);
                        Q_reg[j][i0/(2*nthreads_KQ) + 1] = make_float2(tmp.z*q_scale, tmp.w*q_scale);
                    }
                }
            }
        }
    } else {
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
            const float2 * Q_j = (const float2 *) (Q + (j % ncols2)*nb02 + (j / ncols2)*nb01);
#pragma unroll
            for (int i0 = 0; i0 < D/2; i0 += nthreads_KQ*cpy_ne) {
                const int i = i0 + (nthreads_KQ == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads_KQ)*cpy_ne;
                if (ncols1 == 1 || col_Q_0 + (j / ncols2) < int(ne01.z)) {
                    ggml_cuda_memcpy_1<cpy_nb>(&Q_reg[j][i0/nthreads_KQ],            &Q_j[i]);
                    ggml_cuda_memcpy_1<cpy_nb>(&Q_reg[j][i0/nthreads_KQ + cpy_ne/2], &Q_j[i + cpy_ne/2]);
                }
            }
#pragma unroll
            for (int k = 0; k < (D/2)/nthreads_KQ; ++k) {
                Q_reg[j][k].x *= scale;
                Q_reg[j][k].y *= scale;
            }
        }
    }

    const bool is_cmask = bias.cmask.enabled();
    const int64_t cm_seq_off = is_cmask ? (int64_t(sequence % ne33) * s33) : 0;
    int32_t cm_q_p1[ncols1 > 0 ? ncols1 : 1];
    uint32_t cm_q_sb[ncols1 > 0 ? ncols1 : 1];
    int32_t cm_q_x[ncols1 > 0 ? ncols1 : 1];
    int32_t cm_q_y[ncols1 > 0 ? ncols1 : 1];
    int32_t cm_q_sm[ncols1 > 0 ? ncols1 : 1];
    if (is_cmask) {
#pragma unroll
        for (int jq = 0; jq < ncols1; ++jq) {
            if (ncols1 == 1 || col_Q_0 + jq < int(ne01.z)) {
                bias.cmask.preload_q(col_Q_0 + jq, cm_seq_off, cm_q_p1[jq], cm_q_sb[jq], cm_q_x[jq], cm_q_y[jq], cm_q_sm[jq]);
            } else {
                cm_q_p1[jq] = 0; cm_q_sb[jq] = 0u; cm_q_x[jq] = 0; cm_q_y[jq] = 0; cm_q_sm[jq] = INT32_MAX;
            }
        }
    }
    const bool i32_sel = (mask == nullptr && !is_cmask && KV_max != nullptr && ne31 > 0);
    const int64_t sel_stride = i32_sel ? int64_t(s31) : 0;
    const int64_t sel_list   = i32_sel ? (int64_t(sequence % ne33)*ne01.z + col_Q_0) : 0;
    const int32_t * sel_rows = i32_sel ? (KV_max + sel_list*sel_stride) : nullptr;
    const int k_VKQ_max = i32_sel ? KV_max[int64_t(ne01.z)*ne33*sel_stride + sel_list]
                                  : (KV_max ? KV_max[sequence*gridDim.x + blockIdx.x] : ne11);
    const char * K_base = K;
    const char * V_base = V;
    const uint32_t nb11_u32 = uint32_t(nb11);
    const uint32_t nb21_u32 = uint32_t(nb21);
    const char * K_thr = K + (blockIdx.y*nthreads + threadIdx.y*WARP_SIZE + (nthreads_KQ == WARP_SIZE ? 0 : (threadIdx.x & ~(nthreads_KQ-1)))) * nb11;
    const char * V_thr = V + (blockIdx.y*nthreads + threadIdx.y*WARP_SIZE + (nthreads_V == WARP_SIZE ? 0 : threadIdx.x / nthreads_V)) * nb21
                           + (fast_f8_kv ? (threadIdx.x % nthreads_V)*16 : 0);
    K     += blockIdx.y*nthreads * nb11;
    V     += blockIdx.y*nthreads * nb21;
    maskh += blockIdx.y*nthreads;
    for (int k_VKQ_0 = blockIdx.y*nthreads; k_VKQ_0 < k_VKQ_max; k_VKQ_0 += gridDim.y*nthreads,
             K += gridDim.y*nthreads*nb11, V += gridDim.y*nthreads*nb21,
             K_thr += gridDim.y*nthreads*nb11, V_thr += gridDim.y*nthreads*nb21,
             maskh += gridDim.y*nthreads) {

        // Sparse-mask fast skip: build a warp-wide active bitmask of rows whose mask is not FP16 -inf (0xFC00).
        // Skips entire 32-row tiles when all masked out, plus dead K loads and dead V rows inside mixed tiles.
        uint32_t warp_active = 0xffffffffu;
        if (mask || i32_sel || is_cmask) {
            const int m_idx = threadIdx.y*WARP_SIZE + threadIdx.x;
            bool row_alive = false;
            if (i32_sel) {
                row_alive = (k_VKQ_0 + m_idx < k_VKQ_max);
            } else if (k_VKQ_0 + m_idx < ne11) {
                if (is_cmask) {
                    const int k_abs = k_VKQ_0 + m_idx;
                    if constexpr (ncols2 > 1 && ncols1 == 1) {
                        row_alive = bias.cmask.is_visible_preloaded(cm_q_p1[0], cm_q_sb[0], cm_q_x[0], cm_q_y[0], cm_q_sm[0], k_abs, cm_seq_off);
                    } else {
#pragma unroll
                        for (int jq = 0; jq < ncols1; ++jq) {
                            if (ncols1 == 1 || col_Q_0 + jq < int(ne01.z)) {
                                row_alive |= bias.cmask.is_visible_preloaded(cm_q_p1[jq], cm_q_sb[jq], cm_q_x[jq], cm_q_y[jq], cm_q_sm[jq], k_abs, cm_seq_off);
                            }
                        }
                    }
                } else if constexpr (ncols2 > 1 && ncols1 == 1) {
                    row_alive = (__half_as_ushort(__ldg(&maskh[m_idx])) != 0xFC00u);
                } else {
#pragma unroll
                    for (int jq = 0; jq < ncols1; ++jq) {
                        if (ncols1 == 1 || col_Q_0 + jq < int(ne01.z)) {
                            row_alive |= (__half_as_ushort(__ldg(&maskh[jq*ne11 + m_idx])) != 0xFC00u);
                        }
                    }
                }
            }
            warp_active = __ballot_sync(0xffffffffu, row_alive);
            if (warp_active == 0u) {
                continue;
            }
        }

        float KQ_reg[ncols];
        float KQ_max_new[ncols];
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
            KQ_max_new[j] = KQ_max[j];
        }

        const char * K_cur = K_thr;
#if NV130
#pragma unroll (fast_hfma2_kv ? 1 : 32)
#else
#pragma unroll
#endif
        for (int i_KQ_0 = 0; i_KQ_0 < nthreads_KQ; ++i_KQ_0, K_cur += nb11_u32) {
            const int i_KQ_in_warp = (nthreads_KQ == WARP_SIZE ? 0 : (threadIdx.x & ~(nthreads_KQ-1))) + i_KQ_0;
            const int i_KQ = threadIdx.y*WARP_SIZE + i_KQ_in_warp;
            const bool kq_alive = (!mask && !i32_sel && !is_cmask) || ((warp_active >> i_KQ_in_warp) & 1u) != 0u;
            const char * K_row = (i32_sel && kq_alive) ? (K_base + int64_t(sel_rows[k_VKQ_0 + i_KQ])*nb11) : K_cur;

            if constexpr (fast_f8_k || (fast_fp4_k && fast_hfma2_kv)) {
                float sums[ncols];
                if (kq_alive) {
                    if constexpr (fp16_vec_acc) {
                        if constexpr (fast_f8_k) {
                            vec_dot_fattn_vec_KQ_f8_e4m3_multi_hfma2<D, nthreads_KQ, ncols>(K_row, Q_reg, sums);
                        } else {
                            vec_dot_fattn_vec_KQ_nvfp4_multi_hfma2<D, nthreads_KQ, ncols>(K_row, Q_reg, sums);
                        }
                    } else {
#if NV134 && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
                        if constexpr (fast_f8_k) {
                            vec_dot_fattn_vec_KQ_f8_e4m3_multi_f32<D, nthreads_KQ, ncols>(K_row, Q_reg, sums);
                        } else {
                            vec_dot_fattn_vec_KQ_nvfp4_multi_f32<D, nthreads_KQ, ncols>(K_row, Q_reg, sums);
                        }
#endif
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < ncols; ++j) {
                        sums[j] = 0.0f;
                    }
                }
                const float mask_val = (kq_alive && ncols2 > 1 && ncols1 == 1 && (mask || is_cmask)) ?
                    (is_cmask ? (bias.cmask.is_visible_preloaded(cm_q_p1[0], cm_q_sb[0], cm_q_x[0], cm_q_y[0], cm_q_sm[0], k_VKQ_0 + i_KQ, cm_seq_off) ? 0.0f : -INFINITY)
                              : __half2float(maskh[i_KQ])) : 0.0f;
#pragma unroll
                for (int j = 0; j < ncols; ++j) {
                    float sum = warp_reduce_sum<nthreads_KQ>(sums[j]);
                    if (!kq_alive) {
                        sum = -INFINITY;
                    } else {
                        if (use_logit_softcap) {
                            sum = logit_softcap*tanhf(sum);
                        }
                        if ((mask || is_cmask) && (ncols1 == 1 || col_Q_0 + (j / ncols2) < int(ne01.z))) {
                            if constexpr (ncols2 > 1 && ncols1 == 1) {
                                sum += mask_val;
                            } else if (is_cmask) {
                                const int jq = j / ncols2;
                                if (!bias.cmask.is_visible_preloaded(cm_q_p1[jq], cm_q_sb[jq], cm_q_x[jq], cm_q_y[jq], cm_q_sm[jq], k_VKQ_0 + i_KQ, cm_seq_off)) {
                                    sum = -INFINITY;
                                }
                            } else {
                                sum += slope*__half2float(maskh[(j / ncols2)*ne11 + i_KQ]);
                            }
                        }
                    }
                    KQ_max_new[j] = fmaxf(KQ_max_new[j], sum + FATTN_KQ_MAX_OFFSET);
                    if ((nthreads_KQ == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads_KQ) == uint32_t(i_KQ_0)) {
                        KQ_reg[j] = sum;
                    }
                }
            } else if constexpr (type_K == GGML_TYPE_Q8_0 && ncols > 1) {
                float sums[ncols];
                if (kq_alive) {
                    vec_dot_fattn_vec_KQ_q8_0_multi<D, nthreads_KQ, ncols>(K_row, Q_i32, Q_ds, sums);
                } else {
#pragma unroll
                    for (int j = 0; j < ncols; ++j) {
                        sums[j] = 0.0f;
                    }
                }
                const float mask_val = (kq_alive && ncols2 > 1 && ncols1 == 1 && (mask || is_cmask)) ?
                    (is_cmask ? (bias.cmask.is_visible_preloaded(cm_q_p1[0], cm_q_sb[0], cm_q_x[0], cm_q_y[0], cm_q_sm[0], k_VKQ_0 + i_KQ, cm_seq_off) ? 0.0f : -INFINITY)
                              : __half2float(maskh[i_KQ])) : 0.0f;
#pragma unroll
                for (int j = 0; j < ncols; ++j) {
                    float sum = warp_reduce_sum<nthreads_KQ>(sums[j]);
                    if (!kq_alive) {
                        sum = -INFINITY;
                    } else {
                        if (use_logit_softcap) {
                            sum = logit_softcap*tanhf(sum);
                        }
                        if ((mask || is_cmask) && (ncols1 == 1 || col_Q_0 + (j / ncols2) < int(ne01.z))) {
                            if constexpr (ncols2 > 1 && ncols1 == 1) {
                                sum += mask_val;
                            } else if (is_cmask) {
                                const int jq = j / ncols2;
                                if (!bias.cmask.is_visible_preloaded(cm_q_p1[jq], cm_q_sb[jq], cm_q_x[jq], cm_q_y[jq], cm_q_sm[jq], k_VKQ_0 + i_KQ, cm_seq_off)) {
                                    sum = -INFINITY;
                                }
                            } else {
                                sum += slope*__half2float(maskh[(j / ncols2)*ne11 + i_KQ]);
                            }
                        }
                    }
                    KQ_max_new[j] = fmaxf(KQ_max_new[j], sum + FATTN_KQ_MAX_OFFSET);
                    if ((nthreads_KQ == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads_KQ) == uint32_t(i_KQ_0)) {
                        KQ_reg[j] = sum;
                    }
                }
            } else {
#pragma unroll
                for (int j = 0; j < ncols; ++j) {
                    float sum = kq_alive ? vec_dot_KQ(i32_sel ? K_row : (K + i_KQ*nb11), Q_reg[j], Q_i32[j], Q_ds[j]) : 0.0f;
                    sum = warp_reduce_sum<nthreads_KQ>(sum);
                    if (!kq_alive) {
                        sum = -INFINITY;
                    } else {
                        if (use_logit_softcap) {
                            sum = logit_softcap*tanhf(sum);
                        }
                        if ((mask || is_cmask) && (ncols1 == 1 || col_Q_0 + (j / ncols2) < int(ne01.z))) {
                            sum += slope*(is_cmask ? bias.cmask.value(col_Q_0 + (j / ncols2), k_VKQ_0 + i_KQ, cm_seq_off) : __half2float(maskh[(j / ncols2)*ne11 + i_KQ]));
                        }
                    }
                    KQ_max_new[j] = fmaxf(KQ_max_new[j], sum + FATTN_KQ_MAX_OFFSET);
                    if ((nthreads_KQ == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads_KQ) == uint32_t(i_KQ_0)) {
                        KQ_reg[j] = sum;
                    }
                }
            }
        }

#if NV130
        constexpr bool active_regkq     = use_regkq;
        constexpr bool active_regkq_h2  = active_regkq && fp16_vec_acc;
        constexpr bool active_regkq_f32 = active_regkq && !fp16_vec_acc;
#else
        constexpr bool active_regkq     = false;
        constexpr bool active_regkq_h2  = false;
        constexpr bool active_regkq_f32 = false;
#endif
        half2 KQ_p_h2[active_regkq_h2 ? ((ncols + 1) / 2) : 1];
        float KQ_p_f32[active_regkq_f32 ? ncols : 1];

#pragma unroll
        for (int j = 0; j < ncols; ++j) {
#pragma unroll
            for (int offset = nthreads_KQ; offset < WARP_SIZE; offset <<= 1) {
                KQ_max_new[j] = fmaxf(KQ_max_new[j], ggml_cuda_shfl_xor(KQ_max_new[j], offset, WARP_SIZE));
            }
            const float KQ_max_scale = expf(KQ_max[j] - KQ_max_new[j]);
            KQ_max[j] = KQ_max_new[j];

            if constexpr (fast_f8_kv) {
                KQ_reg[j] = expf((KQ_reg[j] - KQ_max[j]) + 5.54517744f);
            } else {
                KQ_reg[j] = expf(KQ_reg[j] - KQ_max[j]);
            }
            KQ_sum[j] = KQ_sum[j]*KQ_max_scale + KQ_reg[j];
            if constexpr (active_regkq_h2) {
                if ((j & 1) == 0) {
                    KQ_p_h2[j / 2] = __halves2half2(__float2half(KQ_reg[j]), __float2half(0.0f));
                } else {
                    KQ_p_h2[j / 2] = __halves2half2(__low2half(KQ_p_h2[j / 2]), __float2half(KQ_reg[j]));
                }
            } else if constexpr (active_regkq_f32) {
                KQ_p_f32[j] = KQ_reg[j];
            } else {
                KQ[j*nthreads + tid] = KQ_reg[j];
            }

            if constexpr (fp16_vec_acc) {
                const half2 KQ_max_scale_h2 = make_half2(KQ_max_scale, KQ_max_scale);
#pragma unroll
                for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V) {
                    VKQ[j][i_VKQ_0/nthreads_V] *= KQ_max_scale_h2;
                }
            } else {
#pragma unroll
                for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V) {
                    VKQ[j][i_VKQ_0/nthreads_V].x *= KQ_max_scale;
                    VKQ[j][i_VKQ_0/nthreads_V].y *= KQ_max_scale;
                }
            }
        }

        if constexpr (!active_regkq) {
            ggml_cuda_syncwarp();
        }

        const char * V_cur = V_thr;
#if NV130
#pragma unroll (fast_hfma2_kv ? 1 : 32)
#else
#pragma unroll
#endif
        for (int k0 = 0; k0 < WARP_SIZE; k0 += V_cols_per_iter, V_cur += V_cols_per_iter*nb21_u32) {
            const int k_in_warp = k0 + (nthreads_V == WARP_SIZE ? 0 : threadIdx.x / nthreads_V);
            half2 KQ_k_reg_h2[active_regkq_h2 ? ncols : 1];
            float KQ_k_reg_f32[active_regkq_f32 ? ncols : 1];
            // Perform warp-wide SHFL unconditionally before masked continue so all 32 lanes stay convergent.
            if constexpr (active_regkq_h2) {
#pragma unroll
                for (int jp = 0; jp < ncols / 2; ++jp) {
                    uint32_t bits;
                    memcpy(&bits, &KQ_p_h2[jp], sizeof(bits));
                    bits = ggml_cuda_shfl(bits, k_in_warp, WARP_SIZE);
                    half2 pp;
                    memcpy(&pp, &bits, sizeof(pp));
                    KQ_k_reg_h2[2*jp + 0] = __low2half2(pp);
                    KQ_k_reg_h2[2*jp + 1] = __high2half2(pp);
                }
                if constexpr ((ncols & 1) != 0) {
                    uint32_t bits;
                    memcpy(&bits, &KQ_p_h2[ncols / 2], sizeof(bits));
                    bits = ggml_cuda_shfl(bits, k_in_warp, WARP_SIZE);
                    half2 pp;
                    memcpy(&pp, &bits, sizeof(pp));
                    KQ_k_reg_h2[ncols - 1] = __low2half2(pp);
                }
            } else if constexpr (active_regkq_f32) {
#pragma unroll
                for (int j = 0; j < ncols; ++j) {
                    KQ_k_reg_f32[j] = ggml_cuda_shfl(KQ_p_f32[j], k_in_warp, WARP_SIZE);
                }
            }
            if ((mask || i32_sel) && ((warp_active >> k_in_warp) & 1u) == 0u) {
                continue;
            }
            const int k = threadIdx.y*WARP_SIZE + k_in_warp;
            const char * V_row_raw = i32_sel ? (V_base + int64_t(sel_rows[k_VKQ_0 + k])*nb21) : (V + k*nb21);
            const char * V_row     = i32_sel ? (V_row_raw + (fast_f8_kv ? (threadIdx.x % nthreads_V)*16 : 0)) : V_cur;

            if constexpr (fp16_vec_acc) {
                half2 KQ_k[ncols];
#pragma unroll
                for (int j = 0; j < ncols; ++j) {
                    if constexpr (active_regkq_h2) {
                        KQ_k[j] = KQ_k_reg_h2[j];
                    } else {
                        KQ_k[j] = __half2half2(KQ[j*nthreads + k]);
                    }
                }
                if constexpr (fast_f8_kv) {
#pragma unroll
                    for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V*8) {
                        uint4 u4;
                        ggml_cuda_memcpy_1<sizeof(uint4)>(&u4, V_row + 2*i_VKQ_0);
                        half2 tmp[8];
                        no_fp8_e4m3x4_to_half2x2_eo_raw_finite(u4.x, tmp[0], tmp[1]);
                        no_fp8_e4m3x4_to_half2x2_eo_raw_finite(u4.y, tmp[2], tmp[3]);
                        no_fp8_e4m3x4_to_half2x2_eo_raw_finite(u4.z, tmp[4], tmp[5]);
                        no_fp8_e4m3x4_to_half2x2_eo_raw_finite(u4.w, tmp[6], tmp[7]);
#pragma unroll
                        for (int i_VKQ_1 = 0; i_VKQ_1 < 8; ++i_VKQ_1) {
#pragma unroll
                            for (int j = 0; j < ncols; ++j) {
                                VKQ[j][i_VKQ_0/nthreads_V + i_VKQ_1] = __hfma2(tmp[i_VKQ_1], KQ_k[j], VKQ[j][i_VKQ_0/nthreads_V + i_VKQ_1]);
                            }
                        }
                    }
                } else if constexpr (fast_fp4_v) {
#pragma unroll
                    for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V*8) {
                        const int i_V = 2*i_VKQ_0 + (threadIdx.x % nthreads_V)*16;
                        const int ib  = i_V / QK_NVFP4;
                        const int sub = (i_V / QK_NVFP4_SUB) & 3;
                        const block_nvfp4 * V_blk = (const block_nvfp4 *) V_row + ib;
                        uint2 u2;
                        ggml_cuda_memcpy_1<sizeof(uint2), 4>(&u2, V_blk->qs + sub*(QK_NVFP4_SUB / 2));
                        const half2 d2 = __float2half2_rn(no_fp4_ue4m3_to_float(V_blk->d[sub]));
                        half2 tmp[8];
                        no_fp4_e2m1x8_to_half2x4(u2.x, tmp[0], tmp[1], tmp[4], tmp[5]);
                        no_fp4_e2m1x8_to_half2x4(u2.y, tmp[2], tmp[3], tmp[6], tmp[7]);
#pragma unroll
                        for (int j = 0; j < ncols; ++j) {
                            const half2 kd = __hmul2(KQ_k[j], d2);
#pragma unroll
                            for (int i_VKQ_1 = 0; i_VKQ_1 < 8; ++i_VKQ_1) {
                                VKQ[j][i_VKQ_0/nthreads_V + i_VKQ_1] = __hfma2(tmp[i_VKQ_1], kd, VKQ[j][i_VKQ_0/nthreads_V + i_VKQ_1]);
                            }
                        }
                    }
                } else {
#pragma unroll
                    for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V*V_rows_per_thread/2) {
                        half2 tmp[V_rows_per_thread/2];
                        if constexpr (type_V == GGML_TYPE_BF16) {
                            float2 tmp_f[V_rows_per_thread/2];
                            dequantize_V(V_row_raw, tmp_f,
                                2*i_VKQ_0 + (nthreads_V == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads_V)*V_rows_per_thread);
#pragma unroll
                            for (int i_VKQ_1 = 0; i_VKQ_1 < V_rows_per_thread/2; ++i_VKQ_1) {
                                tmp[i_VKQ_1] = __float22half2_rn(tmp_f[i_VKQ_1]);
                            }
                        } else {
                            dequantize_V(V_row_raw, tmp,
                                2*i_VKQ_0 + (nthreads_V == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads_V)*V_rows_per_thread);
                        }
#pragma unroll
                        for (int i_VKQ_1 = 0; i_VKQ_1 < V_rows_per_thread/2; ++i_VKQ_1) {
#pragma unroll
                            for (int j = 0; j < ncols; ++j) {
                                VKQ[j][i_VKQ_0/nthreads_V + i_VKQ_1] += tmp[i_VKQ_1]*KQ_k[j];
                            }
                        }
                    }
                }
            } else {
                float KQ_k[ncols];
#pragma unroll
                for (int j = 0; j < ncols; ++j) {
                    if constexpr (active_regkq_f32) {
                        KQ_k[j] = KQ_k_reg_f32[j];
                    } else {
                        KQ_k[j] = KQ[j*nthreads + k];
                    }
                }
                if constexpr (fast_fp4_v) {
#pragma unroll
                    for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V*8) {
                        const int i_V = 2*i_VKQ_0 + (threadIdx.x % nthreads_V)*16;
                        const int ib  = i_V / QK_NVFP4;
                        const int sub = (i_V / QK_NVFP4_SUB) & 3;
                        const block_nvfp4 * V_blk = (const block_nvfp4 *) V_row + ib;
                        uint2 u2;
                        ggml_cuda_memcpy_1<sizeof(uint2), 4>(&u2, V_blk->qs + sub*(QK_NVFP4_SUB / 2));
                        const float d_scaled = no_fp4_ue4m3_to_float(V_blk->d[sub]) * 16384.0f;
                        half2 h[8];
                        no_fp4_e2m1x8_to_half2x4_raw(u2.x, h[0], h[1], h[4], h[5]);
                        no_fp4_e2m1x8_to_half2x4_raw(u2.y, h[2], h[3], h[6], h[7]);
                        float2 tmp[8];
#pragma unroll
                        for (int i_VKQ_1 = 0; i_VKQ_1 < 8; ++i_VKQ_1) {
                            tmp[i_VKQ_1] = __half22float2(h[i_VKQ_1]);
                        }
#pragma unroll
                        for (int j = 0; j < ncols; ++j) {
                            const float kd = KQ_k[j] * d_scaled;
#pragma unroll
                            for (int i_VKQ_1 = 0; i_VKQ_1 < 8; ++i_VKQ_1) {
                                VKQ[j][i_VKQ_0/nthreads_V + i_VKQ_1].x += tmp[i_VKQ_1].x * kd;
                                VKQ[j][i_VKQ_0/nthreads_V + i_VKQ_1].y += tmp[i_VKQ_1].y * kd;
                            }
                        }
                    }
                } else {
#pragma unroll
                    for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V*V_rows_per_thread/2) {
                        float2 tmp[V_rows_per_thread/2];
                        dequantize_V(V_row_raw, tmp,
                            2*i_VKQ_0 + (nthreads_V == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads_V)*V_rows_per_thread);
#pragma unroll
                        for (int i_VKQ_1 = 0; i_VKQ_1 < V_rows_per_thread/2; ++i_VKQ_1) {
#pragma unroll
                            for (int j = 0; j < ncols; ++j) {
                                VKQ[j][i_VKQ_0/nthreads_V + i_VKQ_1].x += tmp[i_VKQ_1].x*KQ_k[j];
                                VKQ[j][i_VKQ_0/nthreads_V + i_VKQ_1].y += tmp[i_VKQ_1].y*KQ_k[j];
                            }
                        }
                    }
                }
            }
        }

        ggml_cuda_syncwarp();
    }

    if constexpr (fast_f8_kv) {
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
            KQ_sum[j] *= 0.00390625f;
        }
    }

    if (sinks && blockIdx.y == 0) {
        // Keep j compile-time constant so VKQ/KQ_max/KQ_sum stay in registers (STACK: 0).
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
            if ((j % nwarps) != int(threadIdx.y)) {
                continue;
            }
            const float sink         = ((const float *) sinks)[head0 + (j % ncols2)];
            const float kqmax_new_j  = fmaxf(sink, KQ_max[j]);
            const float KQ_max_scale = expf(KQ_max[j] - kqmax_new_j);
            KQ_max[j] = kqmax_new_j;
            KQ_sum[j] = KQ_sum[j]*KQ_max_scale + (threadIdx.x == 0 ? expf(sink - KQ_max[j]) : 0.0f);

            if constexpr (fp16_vec_acc) {
                const half2 KQ_max_scale_h2 = make_half2(KQ_max_scale, KQ_max_scale);
#pragma unroll
                for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V) {
                    VKQ[j][i_VKQ_0/nthreads_V] *= KQ_max_scale_h2;
                }
            } else {
#pragma unroll
                for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V) {
                    VKQ[j][i_VKQ_0/nthreads_V].x *= KQ_max_scale;
                    VKQ[j][i_VKQ_0/nthreads_V].y *= KQ_max_scale;
                }
            }
        }
    }

    __shared__ float KQ_max_shared[ncols][WARP_SIZE];
    __shared__ float KQ_sum_shared[ncols][WARP_SIZE];
#pragma unroll
    for (int j = 0; j < ncols; ++j) {
        if (threadIdx.y == 0) {
            KQ_max_shared[j][threadIdx.x] = -FLT_MAX/2.0f;
            KQ_sum_shared[j][threadIdx.x] = 0.0f;
        }
    }
    __syncthreads();

#pragma unroll
    for (int j = 0; j < ncols; ++j) {
        if (threadIdx.x == 0) {
            KQ_max_shared[j][threadIdx.y] = KQ_max[j];
        }
    }
    __syncthreads();

#pragma unroll
    for (int j_VKQ = 0; j_VKQ < ncols; ++j_VKQ) {
        if (ncols1 > 1 && col_Q_0 + (j_VKQ / ncols2) >= int(ne01.z)) {
            break;
        }

        float kqmax_new = KQ_max_shared[j_VKQ][threadIdx.x];
        kqmax_new = warp_reduce_max(kqmax_new);
        const float kqmax_scale = expf(KQ_max[j_VKQ] - kqmax_new);
        KQ_max[j_VKQ] = kqmax_new;

        if constexpr (fp16_vec_acc) {
            half2 * VKQ_tmp = (half2 *) KQ + threadIdx.y*(V_cols_per_iter*D/2)
                + (nthreads_V == WARP_SIZE ? 0 : threadIdx.x / nthreads_V)*(D/2);
            const half2 kqmax_scale_h2 = make_half2(kqmax_scale, kqmax_scale);
#pragma unroll
            for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V) {
                VKQ[j_VKQ][i_VKQ_0/nthreads_V] *= kqmax_scale_h2;
            }
            if constexpr (fast_f8_kv) {
#pragma unroll
                for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V*8) {
                    const int i_VKQ = i_VKQ_0 + (threadIdx.x % nthreads_V)*8;
                    const int rb = i_VKQ_0 / nthreads_V;
                    __align__(16) half2 out0[4], out1[4];
                    out0[0] = __lows2half2 (VKQ[j_VKQ][rb + 0], VKQ[j_VKQ][rb + 1]);
                    out0[1] = __highs2half2(VKQ[j_VKQ][rb + 0], VKQ[j_VKQ][rb + 1]);
                    out0[2] = __lows2half2 (VKQ[j_VKQ][rb + 2], VKQ[j_VKQ][rb + 3]);
                    out0[3] = __highs2half2(VKQ[j_VKQ][rb + 2], VKQ[j_VKQ][rb + 3]);
                    out1[0] = __lows2half2 (VKQ[j_VKQ][rb + 4], VKQ[j_VKQ][rb + 5]);
                    out1[1] = __highs2half2(VKQ[j_VKQ][rb + 4], VKQ[j_VKQ][rb + 5]);
                    out1[2] = __lows2half2 (VKQ[j_VKQ][rb + 6], VKQ[j_VKQ][rb + 7]);
                    out1[3] = __highs2half2(VKQ[j_VKQ][rb + 6], VKQ[j_VKQ][rb + 7]);
                    ggml_cuda_memcpy_1<16>(VKQ_tmp + i_VKQ + 0, out0);
                    ggml_cuda_memcpy_1<16>(VKQ_tmp + i_VKQ + 4, out1);
                }
            } else if constexpr (fast_fp4_v) {
#pragma unroll
                for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V*8) {
                    const int i_VKQ = i_VKQ_0 + (threadIdx.x % nthreads_V)*8;
                    const int rb = i_VKQ_0 / nthreads_V;
                    ggml_cuda_memcpy_1<16>(VKQ_tmp + i_VKQ + 0, &VKQ[j_VKQ][rb + 0]);
                    ggml_cuda_memcpy_1<16>(VKQ_tmp + i_VKQ + 4, &VKQ[j_VKQ][rb + 4]);
                }
            } else {
#pragma unroll
                for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V*V_rows_per_thread/2) {
                    const int i_VKQ = i_VKQ_0 + (nthreads_V == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads_V)*(V_rows_per_thread/2);
                    ggml_cuda_memcpy_1<V_rows_per_thread*sizeof(half)>(VKQ_tmp + i_VKQ, &VKQ[j_VKQ][i_VKQ_0/nthreads_V]);
                }
            }
        } else {
            float2 * VKQ_tmp = (float2 *) KQ + threadIdx.y*(V_cols_per_iter*D/2)
                + (nthreads_V == WARP_SIZE ? 0 : threadIdx.x / nthreads_V)*(D/2);
#pragma unroll
            for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V) {
                VKQ[j_VKQ][i_VKQ_0/nthreads_V].x *= kqmax_scale;
                VKQ[j_VKQ][i_VKQ_0/nthreads_V].y *= kqmax_scale;
            }
            if constexpr (fast_fp4_v) {
#pragma unroll
                for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V*8) {
                    const int i_VKQ = i_VKQ_0 + (threadIdx.x % nthreads_V)*8;
                    const int rb = i_VKQ_0 / nthreads_V;
                    ggml_cuda_memcpy_1<16>(VKQ_tmp + i_VKQ + 0, &VKQ[j_VKQ][rb + 0]);
                    ggml_cuda_memcpy_1<16>(VKQ_tmp + i_VKQ + 2, &VKQ[j_VKQ][rb + 2]);
                    ggml_cuda_memcpy_1<16>(VKQ_tmp + i_VKQ + 4, &VKQ[j_VKQ][rb + 4]);
                    ggml_cuda_memcpy_1<16>(VKQ_tmp + i_VKQ + 6, &VKQ[j_VKQ][rb + 6]);
                }
            } else {
#pragma unroll
                for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V*V_rows_per_thread/2) {
                    const int i_VKQ = i_VKQ_0 + (nthreads_V == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads_V)*(V_rows_per_thread/2);
#pragma unroll
                    for (int j = 0; j < V_rows_per_thread/2; j += 2) {
                        ggml_cuda_memcpy_1<16>(VKQ_tmp + i_VKQ + j, &VKQ[j_VKQ][i_VKQ_0/nthreads_V + j]);
                    }
                }
            }
        }

        KQ_sum[j_VKQ] *= kqmax_scale;
        KQ_sum[j_VKQ] = warp_reduce_sum(KQ_sum[j_VKQ]);
        if (threadIdx.x == 0) {
            KQ_sum_shared[j_VKQ][threadIdx.y] = KQ_sum[j_VKQ];
        }
        __syncthreads();

        if (nthreads <= D || tid < D) {
            KQ_sum[j_VKQ] = KQ_sum_shared[j_VKQ][threadIdx.x];
            KQ_sum[j_VKQ] = warp_reduce_sum(KQ_sum[j_VKQ]);
#pragma unroll
            for (int i0 = 0; i0 < D; i0 += nthreads) {
                float dst_val = 0;
#pragma unroll
                for (int w = 0; w < nwarps; ++w) {
#pragma unroll
                    for (int v = 0; v < V_cols_per_iter; ++v) {
                        dst_val += float(KQ[w*V_cols_per_iter*D + v*D + i0 + tid]);
                    }
                }
                if (gridDim.y == 1) {
                    dst_val = fattn_normalize(dst_val, KQ_sum[j_VKQ]);
                }
                dst[(((sequence*int(ne01.z) + col_Q_0 + (j_VKQ / ncols2))*ne02 + head0 + (j_VKQ % ncols2))*gridDim.y + blockIdx.y)*D + i0 + tid] = dst_val;
            }
        }

        if (j_VKQ < ncols-1) {
            __syncthreads();
        }
    }

    if (gridDim.y != 1) {
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
            if (tid == j && (ncols1 == 1 || col_Q_0 + (j / ncols2) < int(ne01.z))) {
                dst_meta[((sequence*int(ne01.z) + col_Q_0 + (j / ncols2))*ne02 + head0 + (j % ncols2))*gridDim.y + blockIdx.y] = make_float2(KQ_max[j], KQ_sum[j]);
            }
        }
    }
#else
    GGML_UNUSED_VARS(Q_ptr_f2, K_ptr, V_ptr, mask_ptr_h, sinks_ptr_f, KV_max_ptr, KV_rows_ptr, dst_ptr, dst_meta_ptr, scale,
        max_bias, m0, m1, n_head_log2, logit_softcap,
        ne00, ne01, ne02, ne03,
              s01,  s02,  s03,
        ne10, ne11, ne12, ne13,
              nb11, nb12, nb13,
              nb21, nb22, nb23,
              ne31, ne32, ne33,
              s31,  s32,  s33, bias);
    NO_DEVICE_CODE;
#endif // defined(FLASH_ATTN_AVAILABLE) && (NV130 || NV134 || NV168)
}

template <int D, int cols_per_block, ggml_type type_K, ggml_type type_V, bool use_logit_softcap, int ncols2 = 1>
void ggml_cuda_flash_attn_ext_vec_case_impl_hfma2(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;

    const int nthreads = ggml_cuda_fattn_vec_get_nthreads_host(cc);
    const int nwarps   = nthreads / WARP_SIZE;
    fattn_kernel_t fattn_kernel = (nv_is_130(cc) && nv_opt_fa_regkq())
        ? flash_attn_ext_vec_hfma2<D, cols_per_block, type_K, type_V, use_logit_softcap, ncols2, true>
        : flash_attn_ext_vec_hfma2<D, cols_per_block, type_K, type_V, use_logit_softcap, ncols2, false>;
    const bool need_f16_K = type_K == GGML_TYPE_F16;
    const bool need_f16_V = type_V == GGML_TYPE_F16;
    const bool i32_sel = dst->src[3] && dst->src[3]->type == GGML_TYPE_I32 && !ggml_flash_attn_ext_has_cmask(dst);
    const int nbatch_fa = i32_sel ? nthreads : D;
    constexpr size_t nbytes_shared = 0;
    launch_fattn<D, cols_per_block, ncols2, char, char>(ctx, dst, fattn_kernel, nwarps, nbytes_shared, nbatch_fa, need_f16_K, need_f16_V, false, i32_sel);
}

template <int D, ggml_type type_K, ggml_type type_V>
void ggml_cuda_flash_attn_ext_vec_case(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * KQV = dst;
    const ggml_tensor * Q   = dst->src[0];

    float logit_softcap;
    memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));

    // the kv_rows variant exists for one query per sequence without softcap
    GGML_ASSERT(!dst->src[5] || (Q->ne[1] == 1 && logit_softcap == 0.0f));

    const int  id     = ggml_cuda_get_device();
    const int  cc     = ggml_cuda_info().devices[id].cc;
    const int  nsm    = ggml_cuda_info().devices[id].nsm;
    const bool has_tc = ggml_cuda_info().devices[id].has_tensor_cores;
    constexpr bool f8_kv   = (type_K == GGML_TYPE_F8_E4M3 && type_V == GGML_TYPE_F8_E4M3);
    constexpr bool fast_kv = f8_kv || (type_V == GGML_TYPE_NVFP4);
    constexpr bool q8_kv   = (type_K == GGML_TYPE_Q8_0    && type_V == GGML_TYPE_Q8_0);
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * mask = dst->src[3];
    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));
    const int  gqa_ratio  = Q->ne[2] / K->ne[2];
    const bool can_gqa    = Q->ne[1] == 1 && max_bias == 0.0f && (!mask || mask->ne[2] == 1);
    // Only share GQA heads for Q8_0 KV once KV tiles fill the SMs (avoids short-context grid underutilization).
    const int64_t q8_gqa_blocks = K->ne[2] * Q->ne[3] * (K->ne[1] / D);
    const bool can_gqa_q8 = q8_kv && can_gqa && (gqa_ratio % 2 == 0) &&
        q8_gqa_blocks >= int64_t(nv_thresh::fa_q8_gqa_min_blk_per_sm) * nsm;
    const bool use_hfma2_chip = nv_has_fast_fp16(cc) && !turing_mma_available(cc, has_tc);
    const bool use_nv134_vec  = nv_is_134(cc) && (type_V == GGML_TYPE_NVFP4 || q8_kv || f8_kv);
    const bool f8_k_aligned = (type_K != GGML_TYPE_F8_E4M3) ||
        (dst->src[1]->nb[1] % 16 == 0 && reinterpret_cast<uintptr_t>(dst->src[1]->data) % 16 == 0);
    if (nv_opt_fa() && (use_hfma2_chip || use_nv134_vec) &&
            !ggml_flash_attn_ext_bias_is_indexed(dst) && dst->src[5] == nullptr &&
            (!f8_kv || ggml_cuda_fattn_tile_f8_aligned(dst->src[1], dst->src[2])) &&
            (!fast_kv || f8_k_aligned)) {
        const bool can_gqa_f8 = fast_kv && can_gqa &&
            q8_gqa_blocks >= int64_t(nv_thresh::fa_q8_gqa_min_blk_per_sm) * nsm;
        auto dispatch_hfma2_n1 = [&](auto ncols2_tag) {
            constexpr int ncols2 = decltype(ncols2_tag)::value;
            if (logit_softcap == 0.0f) ggml_cuda_flash_attn_ext_vec_case_impl_hfma2<D, 1, type_K, type_V, false, ncols2>(ctx, dst);
            else                       ggml_cuda_flash_attn_ext_vec_case_impl_hfma2<D, 1, type_K, type_V, true,  ncols2>(ctx, dst);
        };
        if constexpr (q8_kv) {
            // Q8_0 KV uses nthreads_KQ/V = min(D/4, 32), so ncols2 up to 8 stays under 255 regs (STACK: 0).
            if (can_gqa_q8 && gqa_ratio % 8 == 0) { dispatch_hfma2_n1(std::integral_constant<int, 8>{}); return; }
            if (can_gqa_q8 && gqa_ratio % 6 == 0) { dispatch_hfma2_n1(std::integral_constant<int, 6>{}); return; }
            if (can_gqa_q8 && gqa_ratio % 4 == 0) { dispatch_hfma2_n1(std::integral_constant<int, 4>{}); return; }
            if (can_gqa_q8 && gqa_ratio % 2 == 0) { dispatch_hfma2_n1(std::integral_constant<int, 2>{}); return; }
        }
        // Cap ncols2 <= 4 and ncols2 * D <= 512 so Q_reg + VKQ stay under 255 regs/thread (STACK: 0).
        if constexpr (4 * D <= 512) {
            if (can_gqa_f8 && gqa_ratio % 4 == 0) { dispatch_hfma2_n1(std::integral_constant<int, 4>{}); return; }
        }
        if constexpr (2 * D <= 512) {
            if (can_gqa_f8 && gqa_ratio % 2 == 0) { dispatch_hfma2_n1(std::integral_constant<int, 2>{}); return; }
        }
        if (Q->ne[1] == 1) {
            dispatch_hfma2_n1(std::integral_constant<int, 1>{});
        } else {
            if (logit_softcap == 0.0f) ggml_cuda_flash_attn_ext_vec_case_impl_hfma2<D, 2, type_K, type_V, false, 1>(ctx, dst);
            else                       ggml_cuda_flash_attn_ext_vec_case_impl_hfma2<D, 2, type_K, type_V, true,  1>(ctx, dst);
        }
        return;
    }

    if (Q->ne[1] == 1) {
        constexpr int cols_per_block = 1;
        if (logit_softcap == 0.0f) {
            constexpr bool use_logit_softcap = false;
            ggml_cuda_flash_attn_ext_vec_case_impl<D, cols_per_block, type_K, type_V, use_logit_softcap>(ctx, dst);
        } else {
            constexpr bool use_logit_softcap = true;
            ggml_cuda_flash_attn_ext_vec_case_impl<D, cols_per_block, type_K, type_V, use_logit_softcap>(ctx, dst);
        }
        return;
    }

    constexpr int cols_per_block = 2;
    if (logit_softcap == 0.0f) {
        constexpr bool use_logit_softcap = false;
        ggml_cuda_flash_attn_ext_vec_case_impl<D, cols_per_block, type_K, type_V, use_logit_softcap>(ctx, dst);
    } else {
        constexpr bool use_logit_softcap = true;
        ggml_cuda_flash_attn_ext_vec_case_impl<D, cols_per_block, type_K, type_V, use_logit_softcap>(ctx, dst);
    }
}

#define DECL_FATTN_VEC_CASE(D, type_K, type_V)                              \
    template void ggml_cuda_flash_attn_ext_vec_case                         \
    <D, type_K, type_V>(ggml_backend_cuda_context & ctx, ggml_tensor * dst) \

#define EXTERN_DECL_FATTN_VEC_CASES(D, type_K)             \
    extern DECL_FATTN_VEC_CASE(D, type_K, GGML_TYPE_F16);  \
    extern DECL_FATTN_VEC_CASE(D, type_K, GGML_TYPE_Q4_0); \
    extern DECL_FATTN_VEC_CASE(D, type_K, GGML_TYPE_Q4_1); \
    extern DECL_FATTN_VEC_CASE(D, type_K, GGML_TYPE_Q5_0); \
    extern DECL_FATTN_VEC_CASE(D, type_K, GGML_TYPE_Q5_1); \
    extern DECL_FATTN_VEC_CASE(D, type_K, GGML_TYPE_Q8_0); \
    extern DECL_FATTN_VEC_CASE(D, type_K, GGML_TYPE_BF16); \
    extern DECL_FATTN_VEC_CASE(D, type_K, GGML_TYPE_F8_E4M3); \
    extern DECL_FATTN_VEC_CASE(D, type_K, GGML_TYPE_NVFP4); \

EXTERN_DECL_FATTN_VEC_CASES( 64, GGML_TYPE_F16)
EXTERN_DECL_FATTN_VEC_CASES( 64, GGML_TYPE_Q4_0)
EXTERN_DECL_FATTN_VEC_CASES( 64, GGML_TYPE_Q4_1)
EXTERN_DECL_FATTN_VEC_CASES( 64, GGML_TYPE_Q5_0)
EXTERN_DECL_FATTN_VEC_CASES( 64, GGML_TYPE_Q5_1)
EXTERN_DECL_FATTN_VEC_CASES( 64, GGML_TYPE_Q8_0)
EXTERN_DECL_FATTN_VEC_CASES( 64, GGML_TYPE_BF16)
EXTERN_DECL_FATTN_VEC_CASES( 64, GGML_TYPE_F8_E4M3)

EXTERN_DECL_FATTN_VEC_CASES(128, GGML_TYPE_F16)
EXTERN_DECL_FATTN_VEC_CASES(128, GGML_TYPE_Q4_0)
EXTERN_DECL_FATTN_VEC_CASES(128, GGML_TYPE_Q4_1)
EXTERN_DECL_FATTN_VEC_CASES(128, GGML_TYPE_Q5_0)
EXTERN_DECL_FATTN_VEC_CASES(128, GGML_TYPE_Q5_1)
EXTERN_DECL_FATTN_VEC_CASES(128, GGML_TYPE_Q8_0)
EXTERN_DECL_FATTN_VEC_CASES(128, GGML_TYPE_BF16)
EXTERN_DECL_FATTN_VEC_CASES(128, GGML_TYPE_F8_E4M3)

EXTERN_DECL_FATTN_VEC_CASES(256, GGML_TYPE_F16)
EXTERN_DECL_FATTN_VEC_CASES(256, GGML_TYPE_Q4_0)
EXTERN_DECL_FATTN_VEC_CASES(256, GGML_TYPE_Q4_1)
EXTERN_DECL_FATTN_VEC_CASES(256, GGML_TYPE_Q5_0)
EXTERN_DECL_FATTN_VEC_CASES(256, GGML_TYPE_Q5_1)
EXTERN_DECL_FATTN_VEC_CASES(256, GGML_TYPE_Q8_0)
EXTERN_DECL_FATTN_VEC_CASES(256, GGML_TYPE_BF16)
EXTERN_DECL_FATTN_VEC_CASES(256, GGML_TYPE_F8_E4M3)
