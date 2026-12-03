#include "nv130-norm-fp4.cuh"

#include <cstdint>
#include <cstring>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

template <int block_size>
static __global__ void rms_norm_mul_fp4_pack_f32(
        const float * __restrict__ x,
        const float * __restrict__ mul,
        float       * __restrict__ dst,
        uint4       * __restrict__ yq_out,
        float       * __restrict__ yd_out,
        const int ncols, const float eps) {
#if NV130
    const int row    = blockIdx.x;
    const int tid    = threadIdx.x;
    const int ncols4 = ncols >> 2;
    const int n_sub  = ncols >> 4;
    const float * xc   = x + int64_t(row) * ncols;
    float       * dstc = dst + int64_t(row) * ncols;
    const float4 * x4  = reinterpret_cast<const float4 *>(xc);
    const float4 * m4  = reinterpret_cast<const float4 *>(mul);
    float4       * d4  = reinterpret_cast<float4 *>(dstc);

    extern __shared__ float s_sum[];
    float tmp = 0.0f;
    for (int i = tid; i < ncols4; i += block_size) {
        const float4 v = x4[i];
        tmp += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
    const float scale = rsqrtf(tmp / ncols + eps);

    uint2 * yq_u2 = reinterpret_cast<uint2 *>(yq_out) + int64_t(row) * n_sub * 4;
    float * yd_r  = yd_out + int64_t(row) * n_sub;
    const int g    = tid & 3;
    // Matches fp4_pack_y_eo_sm60<false> NVFP4 sub-block slot order: {0, 2, 1, 3}.
    const int slot = (g == 1) ? 2 : ((g == 2) ? 1 : g);

    for (int i = tid; i < ncols4; i += block_size) {
        const float4 v = x4[i];
        const float4 m = m4[i];
        const float4 r = make_float4(scale * v.x * m.x, scale * v.y * m.y, scale * v.z * m.z, scale * v.w * m.w);
        d4[i] = r;

        float amax = fmaxf(fmaxf(fabsf(r.x), fabsf(r.y)), fmaxf(fabsf(r.z), fabsf(r.w)));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));

        const float inv_y = (amax > 0.0f) ? (8192.0f / amax) : 0.0f;
        half2 h[2];
        h[0] = __float22half2_rn(make_float2(r.x * inv_y, r.z * inv_y));
        h[1] = __float22half2_rn(make_float2(r.y * inv_y, r.w * inv_y));

        const int sub = i >> 2;
        yq_u2[sub * 4 + slot] = *reinterpret_cast<const uint2 *>(h);
        if (g == 0) {
            yd_r[sub] = amax * 2.0f;
        }
    }
#else
    GGML_UNUSED_VARS(x, mul, dst, yq_out, yd_out, ncols, eps);
#endif
}

static void ggml_cuda_op_rms_norm_fused_fp4_pack(ggml_backend_cuda_context & ctx,
                                                 const ggml_tensor *         dst,
                                                 const ggml_tensor *         mul_tensor,
                                                 uint4 *                     yq_out,
                                                 float *                     yd_out) {
    const ggml_tensor * rms_norm_src = dst->src[0];
    float eps = 0.0f;
    memcpy(&eps, dst->op_params, sizeof(float));
    const ggml_tensor * mul_src = (mul_tensor->src[0] == dst) ? mul_tensor->src[1] : mul_tensor->src[0];

    const int ncols = (int) rms_norm_src->ne[0];
    const int nrows = (int) rms_norm_src->ne[1];
    const dim3 grid(nrows, 1, 1);
    const int block_size = (ncols >= 2048) ? 512 : 256;
    const size_t shmem = (block_size / WARP_SIZE) * sizeof(float);
    if (block_size == 512) {
        rms_norm_mul_fp4_pack_f32<512><<<grid, 512, shmem, ctx.stream()>>>(
            (const float *) rms_norm_src->data, (const float *) mul_src->data, (float *) mul_tensor->data,
            yq_out, yd_out, ncols, eps);
    } else {
        rms_norm_mul_fp4_pack_f32<256><<<grid, 256, shmem, ctx.stream()>>>(
            (const float *) rms_norm_src->data, (const float *) mul_src->data, (float *) mul_tensor->data,
            yq_out, yd_out, ncols, eps);
    }
}

bool ggml_cuda_try_rms_norm_fused_fp4_pack(ggml_backend_cuda_context & ctx,
                                           const ggml_cgraph *         cgraph,
                                           int                         i) {
    if (!nv_opt_norm() || !nv_opt_fp4()) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!nv_is_130(cc) || ctx.fp4_yq_scratch == nullptr || ctx.curr_stream_no != 0) {
        return false;
    }
    if (i + 2 >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * node     = cgraph->nodes[i];
    const ggml_tensor * mul_node = cgraph->nodes[i + 1];
    // Scan a small lookahead window for an NVFP4 MUL_MAT consumer (handles VIEWs or
    // small FP16 projections like ssm_beta/alpha placed between RMSNorm+Mul and NVFP4).
    bool has_nvfp4_consumer = false;
    const int scan_end = (i + 12 < cgraph->n_nodes) ? (i + 12) : cgraph->n_nodes;
    for (int k = i + 2; k < scan_end; ++k) {
        const ggml_tensor * cand = cgraph->nodes[k];
        if (cand->op == GGML_OP_RMS_NORM) {
            break;
        }
        if (cand->op == GGML_OP_MUL_MAT && cand->src[0]->type == GGML_TYPE_NVFP4 && cand->src[1] == mul_node) {
            has_nvfp4_consumer = true;
            break;
        }
    }
    if (!has_nvfp4_consumer) {
        return false;
    }
    const ggml_tensor * rms_src = node->src[0];
    const ggml_tensor * mul_src = (mul_node->src[0] == node) ? mul_node->src[1] : mul_node->src[0];
    if (rms_src->type != GGML_TYPE_F32 || mul_src->type != GGML_TYPE_F32 || mul_node->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(rms_src) || !ggml_is_contiguous(mul_src) || !ggml_is_contiguous(mul_node)) {
        return false;
    }
    if ((((uintptr_t) rms_src->data | (uintptr_t) mul_src->data | (uintptr_t) mul_node->data) & 15) != 0) {
        return false;
    }
    if (rms_src->ne[2] != 1 || rms_src->ne[3] != 1 || rms_src->ne[1] > 8 || (rms_src->ne[0] & 15) != 0) {
        return false;
    }
    if (mul_src->ne[0] != rms_src->ne[0] || mul_src->ne[1] != 1 || mul_src->ne[2] != 1 || mul_src->ne[3] != 1) {
        return false;
    }
    const size_t total_sub = (size_t) rms_src->ne[1] * (size_t) (rms_src->ne[0] >> 4);
    if (total_sub > ggml_backend_cuda_context::FP4_SCRATCH_MAX_SUB) {
        return false;
    }
    ggml_cuda_op_rms_norm_fused_fp4_pack(ctx, node, mul_node, ctx.fp4_yq_scratch, ctx.fp4_yd_scratch);
    ctx.fp4_packed_node = mul_node;
    ctx.fp4_packed_data = mul_node->data;
    return true;
}

#else

bool ggml_cuda_try_rms_norm_fused_fp4_pack(ggml_backend_cuda_context & ctx,
                                           const ggml_cgraph *         cgraph,
                                           int                         i) {
    GGML_UNUSED_VARS(ctx, cgraph, i);
    return false;
}

#endif
