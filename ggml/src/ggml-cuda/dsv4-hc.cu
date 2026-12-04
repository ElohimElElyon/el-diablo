#include "common.cuh"
#include "dsv4-hc.cuh"


template <int HC>
static __device__ void dsv4_hc_comb_norm_cols(float * comb, float eps) {
    for (int idst = 0; idst < HC; ++idst) {
        float sum = eps;
        for (int isrc = 0; isrc < HC; ++isrc) {
            sum += comb[idst + HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int isrc = 0; isrc < HC; ++isrc) {
            comb[idst + HC*isrc] *= inv_sum;
        }
    }
}

template <int HC>
static __device__ void dsv4_hc_comb_norm_rows(float * comb, float eps) {
    for (int isrc = 0; isrc < HC; ++isrc) {
        float sum = eps;
        for (int idst = 0; idst < HC; ++idst) {
            sum += comb[idst + HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < HC; ++idst) {
            comb[idst + HC*isrc] *= inv_sum;
        }
    }
}

template <int HC>
static __global__ void dsv4_hc_comb_f32(
        const float * mixes,
        const float * scale,
        const float * base,
        float * dst,
        int64_t n_tokens,
        int64_t sm0,
        int64_t sm1,
        int64_t ss0,
        int64_t sb0,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float eps,
        int32_t n_iter) {
    constexpr int comb_offset = 2*HC;

    ggml_cuda_pdl_lc();
    const int64_t it = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;

    if (it >= n_tokens) {
        return;
    }

    ggml_cuda_pdl_sync();

    const float scale_comb = scale ? scale[2*ss0] : 1.0f;

    if constexpr (HC == 2) {
        if (eps == 0.0f) {
            float c00 = mixes[(comb_offset + 0)*sm0 + it*sm1] * scale_comb + (base ? base[(comb_offset + 0)*sb0] : 0.0f);
            float c01 = mixes[(comb_offset + 1)*sm0 + it*sm1] * scale_comb + (base ? base[(comb_offset + 1)*sb0] : 0.0f);
            float c10 = mixes[(comb_offset + 2)*sm0 + it*sm1] * scale_comb + (base ? base[(comb_offset + 2)*sb0] : 0.0f);
            float c11 = mixes[(comb_offset + 3)*sm0 + it*sm1] * scale_comb + (base ? base[(comb_offset + 3)*sb0] : 0.0f);

            for (int32_t iter = 0; iter < n_iter; ++iter) {
                const float m0 = fmaxf(c00, c01);
                const float lse0 = m0 + logf(expf(c00 - m0) + expf(c01 - m0));
                c00 -= lse0;
                c01 -= lse0;

                const float m1 = fmaxf(c10, c11);
                const float lse1 = m1 + logf(expf(c10 - m1) + expf(c11 - m1));
                c10 -= lse1;
                c11 -= lse1;

                const float mc0 = fmaxf(c00, c10);
                const float lsec0 = mc0 + logf(expf(c00 - mc0) + expf(c10 - mc0));
                c00 -= lsec0;
                c10 -= lsec0;

                const float mc1 = fmaxf(c01, c11);
                const float lsec1 = mc1 + logf(expf(c01 - mc1) + expf(c11 - mc1));
                c01 -= lsec1;
                c11 -= lsec1;
            }

            dst[0*sd0 + 0*sd1 + it*sd2] = expf(c00);
            dst[1*sd0 + 0*sd1 + it*sd2] = expf(c01);
            dst[0*sd0 + 1*sd1 + it*sd2] = expf(c10);
            dst[1*sd0 + 1*sd1 + it*sd2] = expf(c11);
            return;
        }
    }

    float comb[HC*HC];

    for (int isrc = 0; isrc < HC; ++isrc) {
        float max = -INFINITY;
        for (int idst = 0; idst < HC; ++idst) {
            const int idx = idst + HC*isrc;
            const float bv = base ? base[(comb_offset + idx)*sb0] : 0.0f;
            const float v = mixes[(comb_offset + idx)*sm0 + it*sm1] * scale_comb + bv;
            comb[idx] = v;
            max = fmaxf(max, v);
        }

        float sum = 0.0f;
        for (int idst = 0; idst < HC; ++idst) {
            const int idx = idst + HC*isrc;
            const float v = expf(comb[idx] - max);
            comb[idx] = v;
            sum += v;
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < HC; ++idst) {
            const int idx = idst + HC*isrc;
            comb[idx] = comb[idx] * inv_sum + eps;
        }
    }

    dsv4_hc_comb_norm_cols<HC>(comb, eps);
    for (int32_t i = 1; i < n_iter; ++i) {
        dsv4_hc_comb_norm_rows<HC>(comb, eps);
        dsv4_hc_comb_norm_cols<HC>(comb, eps);
    }

    for (int isrc = 0; isrc < HC; ++isrc) {
        for (int idst = 0; idst < HC; ++idst) {
            const int idx = idst + HC*isrc;
            dst[idst*sd0 + isrc*sd1 + it*sd2] = comb[idx];
        }
    }
}

template <bool gated>
static __global__ void dsv4_hc_pre_f32(
        const float * x,
        const float * weights,
        float * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sx2,
        int64_t sw0,
        int64_t sw1,
        int64_t sw2,
        int64_t sd0,
        int64_t sd1,
        float   scale) {
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * n_tokens;

    if (ir >= nr) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0 = ir % n_embd;
    const int64_t it = ir / n_embd;

    float sum = 0.0f;
    for (int64_t ih = 0; ih < hc; ++ih) {
        const float xv = x[i0*sx0 + ih*sx1 + it*sx2];
        float wv;
        if constexpr (gated) {
            wv = 1.0f / (1.0f + expf(-weights[i0*sw0 + ih*sw1 + it*sw2]));
        } else {
            wv = weights[ih*sw0 + it*sw1];
        }
        sum += xv * wv;
    }

    dst[i0*sd0 + it*sd1] = scale * sum;
}

// gated: post = gate_scale_out*sigmoid(gate_scale_in*post), the fused SCALE -> SIGMOID -> SCALE chain of qwen4exp
template <bool has_comb, bool gated>
static __global__ void dsv4_hc_post_f32(
        const float * x,
        const float * residual,
        const float * post,
        const float * comb,
        float * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sr0,
        int64_t sr1,
        int64_t sr2,
        int64_t sp0,
        int64_t sp1,
        int64_t sc0,
        int64_t sc1,
        int64_t sc2,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float gate_scale_in,
        float gate_scale_out) {
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * hc * n_tokens;

    if (ir >= nr) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0   = ir % n_embd;
    const int64_t idst = (ir / n_embd) % hc;
    const int64_t it   = ir / (n_embd * hc);

    float p = post[idst*sp0 + it*sp1];
    if constexpr (gated) {
        p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * p))));
    }

    float sum = x[i0*sx0 + it*sx1] * p;
    if constexpr (has_comb) {
        for (int64_t isrc = 0; isrc < hc; ++isrc) {
            sum += residual[i0*sr0 + isrc*sr1 + it*sr2] * comb[idst*sc0 + isrc*sc1 + it*sc2];
        }
    } else {
        sum += residual[i0*sr0 + idst*sr1 + it*sr2];
    }

    dst[i0*sd0 + idst*sd1 + it*sd2] = sum;
}

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * mixes = dst->src[0];
    const ggml_tensor * scale = dst->src[1];
    const ggml_tensor * base  = dst->src[2];

    GGML_ASSERT(mixes->type == GGML_TYPE_F32);
    GGML_ASSERT((scale == nullptr) == (base == nullptr));
    if (scale != nullptr) {
        GGML_ASSERT(scale->type == GGML_TYPE_F32);
        GGML_ASSERT(base->type == GGML_TYPE_F32);
    }
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    const int64_t hc         = dst->ne[0];
    const int64_t hc_mix_dim = (2 + hc)*hc;

    GGML_ASSERT(hc == 2 || hc == 4);
    GGML_ASSERT(mixes->ne[0] == hc_mix_dim);
    GGML_ASSERT(dst->ne[0] == hc);
    GGML_ASSERT(dst->ne[1] == hc);
    GGML_ASSERT(dst->ne[2] == mixes->ne[1]);
    if (scale != nullptr) {
        GGML_ASSERT(scale->ne[0] >= 3);
        GGML_ASSERT(base->ne[0] == hc_mix_dim);
    }

    GGML_TENSOR_LOCALS(size_t, nbm, mixes, nb);
    const size_t nbs0 = scale ? scale->nb[0] : 0;
    const size_t nbb0 = base  ? base->nb[0]  : 0;
    GGML_TENSOR_LOCALS(size_t, nbd, dst,   nb);

    const int64_t n_tokens = mixes->ne[1];
    const float eps = ggml_get_op_params_f32(dst, 0);
    const int32_t n_iter = ggml_get_op_params_i32(dst, 1);

    const int block_size = 256;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((n_tokens + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    auto kernel = hc == 2 ? dsv4_hc_comb_f32<2> : dsv4_hc_comb_f32<4>;
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const float *) mixes->data,
            scale ? (const float *) scale->data : nullptr,
            base  ? (const float *) base->data  : nullptr,
            (float *) dst->data,
            n_tokens,
            nbm0 / sizeof(float), nbm1 / sizeof(float),
            nbs0 / sizeof(float),
            nbb0 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float),
            eps, n_iter);
}

void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x       = dst->src[0];
    const ggml_tensor * weights = dst->src[1];

    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    GGML_TENSOR_LOCALS(size_t, nbx, x,       nb);
    GGML_TENSOR_LOCALS(size_t, nbw, weights, nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,     nb);

    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = x->ne[1];
    const int64_t n_tokens = x->ne[2];

    const float scale = ggml_get_op_params_f32(dst, 0);
    const bool  gated = ggml_get_op_params_i32(dst, 1) != 0;

    const int block_size = 256;
    const int64_t nr = n_embd * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    auto kernel = gated ? dsv4_hc_pre_f32<true> : dsv4_hc_pre_f32<false>;
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const float *) x->data, (const float *) weights->data, (float *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(float), nbx1 / sizeof(float), nbx2 / sizeof(float),
            nbw0 / sizeof(float), nbw1 / sizeof(float), nbw2 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float),
            scale);
}

void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out) {
    const ggml_tensor * x        = dst->src[0];
    const ggml_tensor * residual = dst->src[1];
    const ggml_tensor * comb     = dst->src[3];

    // when fused, read the raw post weights from before the [SCALE ->] SIGMOID -> SCALE chain
    const bool          gated = gate_scale_out != nullptr;
    const ggml_tensor * post  = gate_scale_in  ? gate_scale_in->src[0]
                              : gate_scale_out ? gate_scale_out->src[0]->src[0]
                              : dst->src[2];

    const float gate_in  = gate_scale_in  ? ggml_get_op_params_f32(gate_scale_in,  0) : 1.0f;
    const float gate_out = gate_scale_out ? ggml_get_op_params_f32(gate_scale_out, 0) : 1.0f;

    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(residual->type == GGML_TYPE_F32);
    GGML_ASSERT(post->type == GGML_TYPE_F32);
    GGML_ASSERT(comb == nullptr || comb->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    GGML_TENSOR_LOCALS(size_t, nbx, x,        nb);
    GGML_TENSOR_LOCALS(size_t, nbr, residual, nb);
    GGML_TENSOR_LOCALS(size_t, nbp, post,     nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,      nb);

    const size_t nbc0 = comb ? comb->nb[0] : 0;
    const size_t nbc1 = comb ? comb->nb[1] : 0;
    const size_t nbc2 = comb ? comb->nb[2] : 0;

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];

    const int block_size = 256;
    const int64_t nr = n_embd * hc * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    auto kernel = comb ? (gated ? dsv4_hc_post_f32<true,  true> : dsv4_hc_post_f32<true,  false>)
                       : (gated ? dsv4_hc_post_f32<false, true> : dsv4_hc_post_f32<false, false>);
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const float *) x->data, (const float *) residual->data,
            (const float *) post->data, comb ? (const float *) comb->data : nullptr, (float *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(float), nbx1 / sizeof(float),
            nbr0 / sizeof(float), nbr1 / sizeof(float), nbr2 / sizeof(float),
            nbp0 / sizeof(float), nbp1 / sizeof(float),
            nbc0 / sizeof(float), nbc1 / sizeof(float), nbc2 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float),
            gate_in, gate_out);
}
