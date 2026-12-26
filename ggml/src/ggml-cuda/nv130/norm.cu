#include "nv130/norm.cuh"
#include "nv130/matmul/fp4.cuh"
#include "convert.cuh"
#include "nv130/pad.cuh"
#include "nv130/emu/no_int.cuh"
#include "unary.cuh"

#include <cstdint>
#include <cstring>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

template <int block_size, bool COL_SCALE = false>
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
    float col_amax = 0.0f;
    for (int i = tid; i < ncols4; i += block_size) {
        const float4 v = x4[i];
        tmp += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        if constexpr (COL_SCALE) {
            const float4 m = m4[i];
            col_amax = fmaxf(col_amax, fmaxf(fmaxf(fabsf(v.x * m.x), fabsf(v.y * m.y)),
                                             fmaxf(fabsf(v.z * m.z), fabsf(v.w * m.w))));
        }
    }
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
    const float scale = rsqrtf(tmp / ncols + eps);
    float inv_col = 0.0f;
    if constexpr (COL_SCALE) {
        col_amax = block_reduce<block_reduce_method::MAX, block_size>(col_amax, s_sum);
        const float final_amax = scale * col_amax;
        inv_col = (final_amax > 0.0f) ? (8192.0f / final_amax) : 0.0f;
        if (tid == 0) {
            yd_out[int64_t(row) * n_sub] = final_amax * 2.0f;
        }
    }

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

        float inv_y;
        if constexpr (COL_SCALE) {
            inv_y = inv_col;
        } else {
            float amax = fmaxf(fmaxf(fabsf(r.x), fabsf(r.y)), fmaxf(fabsf(r.z), fabsf(r.w)));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            inv_y = (amax > 0.0f) ? (8192.0f / amax) : 0.0f;
            if (g == 0) {
                yd_r[i >> 2] = amax * 2.0f;
            }
        }
        half2 h[2];
        h[0] = __float22half2_rn(make_float2(r.x * inv_y, r.z * inv_y));
        h[1] = __float22half2_rn(make_float2(r.y * inv_y, r.w * inv_y));

        const int sub = i >> 2;
        yq_u2[sub * 4 + slot] = *reinterpret_cast<const uint2 *>(h);
    }
#else
    GGML_UNUSED_VARS(x, mul, dst, yq_out, yd_out, ncols, eps);
#endif
}

static bool ggml_cuda_op_rms_norm_fused_fp4_pack(ggml_backend_cuda_context & ctx,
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
    const bool col_scale = nrows >= 2 && nrows <= 8;
    const dim3 grid(nrows, 1, 1);
    const int block_size = (ncols >= 2048) ? 1024 : 256;
    const size_t shmem = (block_size / WARP_SIZE) * sizeof(float);
    if (block_size == 1024) {
        if (col_scale) {
            rms_norm_mul_fp4_pack_f32<1024, true><<<grid, 1024, shmem, ctx.stream()>>>(
                (const float *) rms_norm_src->data, (const float *) mul_src->data, (float *) mul_tensor->data,
                yq_out, yd_out, ncols, eps);
        } else {
            rms_norm_mul_fp4_pack_f32<1024, false><<<grid, 1024, shmem, ctx.stream()>>>(
                (const float *) rms_norm_src->data, (const float *) mul_src->data, (float *) mul_tensor->data,
                yq_out, yd_out, ncols, eps);
        }
    } else {
        if (col_scale) {
            rms_norm_mul_fp4_pack_f32<256, true><<<grid, 256, shmem, ctx.stream()>>>(
                (const float *) rms_norm_src->data, (const float *) mul_src->data, (float *) mul_tensor->data,
                yq_out, yd_out, ncols, eps);
        } else {
            rms_norm_mul_fp4_pack_f32<256, false><<<grid, 256, shmem, ctx.stream()>>>(
                (const float *) rms_norm_src->data, (const float *) mul_src->data, (float *) mul_tensor->data,
                yq_out, yd_out, ncols, eps);
        }
    }
    return col_scale;
}

template <int block_size>
static __global__ void rms_norm_mul_fq4_pack_f32(
        const float * __restrict__ x,
        const float * __restrict__ mul,
        float       * __restrict__ dst,
        uint4       * __restrict__ yh_out,
        float2      * __restrict__ yds_out,
        const int ncols,
        const float eps) {
#if NV130
    const int row    = blockIdx.x;
    const int tid    = threadIdx.x;
    const int ncols4 = ncols >> 2;
    const int ncols8 = ncols >> 3;
    const int n_blk  = ncols >> 8;
    const float4 * x4 = reinterpret_cast<const float4 *>(x   + int64_t(row) * ncols);
    const float4 * m4 = reinterpret_cast<const float4 *>(mul);
    float4       * d4 = reinterpret_cast<float4 *>(dst + int64_t(row) * ncols);

    extern __shared__ float s_sum[];
    float tmp = 0.0f;
    for (int i = tid; i < ncols4; i += block_size) {
        const float4 v = x4[i];
        tmp += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
    const float scale = rsqrtf(tmp / ncols + eps);

    for (int j = tid; j < ncols8; j += block_size) {
        const int idx4 = j * 2;
        const float4 vx0 = x4[idx4 + 0];
        const float4 vx1 = x4[idx4 + 1];
        const float4 vm0 = m4[idx4 + 0];
        const float4 vm1 = m4[idx4 + 1];
        const float4 f0 = make_float4(scale * vx0.x * vm0.x, scale * vx0.y * vm0.y, scale * vx0.z * vm0.z, scale * vx0.w * vm0.w);
        const float4 f1 = make_float4(scale * vx1.x * vm1.x, scale * vx1.y * vm1.y, scale * vx1.z * vm1.z, scale * vx1.w * vm1.w);
        d4[idx4 + 0] = f0;
        d4[idx4 + 1] = f1;

        float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w)));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w))));
        float sum_x = (f0.x + f0.y + f0.z + f0.w) + (f1.x + f1.y + f1.z + f1.w);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax  = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            sum_x +=            __shfl_xor_sync(0xffffffffu, sum_x, off);
        }
        const int grp_g = row * n_blk + (j >> 5);
        const int lane  = tid & 31;
        const bool use_v1 = (gridDim.x > 1);
        if (lane == 0) {
            yds_out[grp_g] = make_float2(amax * 16.0f, sum_x);
        }
        const float inv_lo = (amax > 1e-30f) ? ((use_v1 ? 32768.0f : 16384.0f) / amax) : 0.0f;
        const float inv_hi = (amax > 1e-30f) ? ((use_v1 ?  2048.0f : 16384.0f) / amax) : 0.0f;
        uint4 u;
        *reinterpret_cast<half2 *>(&u.x) = __float22half2_rn(make_float2(f0.x * inv_lo, f1.x * inv_lo));
        *reinterpret_cast<half2 *>(&u.y) = __float22half2_rn(make_float2(f0.z * inv_lo, f1.z * inv_lo));
        *reinterpret_cast<half2 *>(&u.z) = __float22half2_rn(make_float2(f0.y * inv_hi, f1.y * inv_hi));
        *reinterpret_cast<half2 *>(&u.w) = __float22half2_rn(make_float2(f0.w * inv_hi, f1.w * inv_hi));
        const int sub_lane = lane >> 2;
        const int wi       = lane & 3;
        yh_out[int64_t(grp_g) * 32 + wi * 8 + sub_lane] = u;
    }
#else
    GGML_UNUSED_VARS(x, mul, dst, yh_out, yds_out, ncols, eps);
#endif
}

// Multi-CTA (G=8, 4 warps/CTA) single-pass RMS_NORM + MUL + FQ4_256 Y-pack for n_blk <= 32.
static __global__ void rms_norm_mul_fq4_pack_mcta_f32(
        const float * __restrict__ x,
        const float * __restrict__ mul,
        float       * __restrict__ dst,
        uint4       * __restrict__ yh_out,
        float2      * __restrict__ yds_out,
        float       * __restrict__ part,
        unsigned    * __restrict__ cnt,
        const int ncols,
        const float eps) {
#if NV130
    constexpr int G = 8;
    const int gx    = blockIdx.x;
    const int row   = blockIdx.y;
    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int n_blk = ncols >> 8;
    const int b0    = (gx * n_blk) / G;
    const int b1    = ((gx + 1) * n_blk) / G;
    const int blk   = b0 + wid;
    const bool ok   = (blk < b1);

    const float4 * x4 = reinterpret_cast<const float4 *>(x   + int64_t(row) * ncols);
    const float4 * m4 = reinterpret_cast<const float4 *>(mul);
    float4       * d4 = reinterpret_cast<float4 *>(dst + int64_t(row) * ncols);

    float4 vx0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 vx1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float ss = 0.0f;
    const int idx4 = (blk << 6) + lane * 2;
    if (ok) {
        vx0 = x4[idx4 + 0];
        vx1 = x4[idx4 + 1];
        ss = (vx0.x * vx0.x + vx0.y * vx0.y + vx0.z * vx0.z + vx0.w * vx0.w)
           + (vx1.x * vx1.x + vx1.y * vx1.y + vx1.z * vx1.z + vx1.w * vx1.w);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_xor_sync(0xffffffffu, ss, off);
    }
    __shared__ float sw[4];
    __shared__ float s_scale;
    if (lane == 0) {
        sw[wid] = ss;
    }
    __syncthreads();
    if (tid == 0) {
        part[row * G + gx] = (sw[0] + sw[1]) + (sw[2] + sw[3]);
        __threadfence();
        const unsigned old    = atomicAdd(&cnt[row], 1u);
        const unsigned target = (old / (unsigned) G + 1u) * (unsigned) G;
        while ((int) (*(volatile unsigned *) &cnt[row] - target) < 0) { }
        __threadfence();
        float tot = 0.0f;
        for (int k = 0; k < G; ++k) {
            tot += *(volatile float *) &part[row * G + k];
        }
        s_scale = rsqrtf(tot / (float) ncols + eps);
    }
    __syncthreads();
    if (ok) {
        const float scale = s_scale;
        const float4 vm0 = m4[idx4 + 0];
        const float4 vm1 = m4[idx4 + 1];
        const float4 f0 = make_float4(scale * vx0.x * vm0.x, scale * vx0.y * vm0.y, scale * vx0.z * vm0.z, scale * vx0.w * vm0.w);
        const float4 f1 = make_float4(scale * vx1.x * vm1.x, scale * vx1.y * vm1.y, scale * vx1.z * vm1.z, scale * vx1.w * vm1.w);
        d4[idx4 + 0] = f0;
        d4[idx4 + 1] = f1;

        float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w)));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w))));
        float sum_x = (f0.x + f0.y + f0.z + f0.w) + (f1.x + f1.y + f1.z + f1.w);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax  = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            sum_x +=            __shfl_xor_sync(0xffffffffu, sum_x, off);
        }
        const int grp_g = row * n_blk + blk;
        const bool use_v1 = (gridDim.y > 1);
        if (lane == 0) {
            yds_out[grp_g] = make_float2(amax * 16.0f, sum_x);
        }
        const float inv_lo = (amax > 1e-30f) ? ((use_v1 ? 32768.0f : 16384.0f) / amax) : 0.0f;
        const float inv_hi = (amax > 1e-30f) ? ((use_v1 ?  2048.0f : 16384.0f) / amax) : 0.0f;
        uint4 u;
        *reinterpret_cast<half2 *>(&u.x) = __float22half2_rn(make_float2(f0.x * inv_lo, f1.x * inv_lo));
        *reinterpret_cast<half2 *>(&u.y) = __float22half2_rn(make_float2(f0.z * inv_lo, f1.z * inv_lo));
        *reinterpret_cast<half2 *>(&u.z) = __float22half2_rn(make_float2(f0.y * inv_hi, f1.y * inv_hi));
        *reinterpret_cast<half2 *>(&u.w) = __float22half2_rn(make_float2(f0.w * inv_hi, f1.w * inv_hi));
        const int sub_lane = lane >> 2;
        const int wi       = lane & 3;
        yh_out[int64_t(grp_g) * 32 + wi * 8 + sub_lane] = u;
    }
#else
    GGML_UNUSED_VARS(x, mul, dst, yh_out, yds_out, part, cnt, ncols, eps);
#endif
}

template <int MODE>
static __global__ void act_fq4_pack_f32(
        const float * __restrict__ x,
        const float * __restrict__ g_ptr,
        float       * __restrict__ dst,
        uint4       * __restrict__ yh_out,
        float2      * __restrict__ yds_out,
        const int ncols,
        const int o0,
        const int o1) {
#if NV130
    const int n_blk  = ncols >> 8;
    const int g      = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane   = threadIdx.x & 31;
    if (g >= n_blk) {
        return;
    }
    const int row   = blockIdx.y;
    const int grp_g = row * n_blk + g;
    const int off   = (g << 8) + (lane << 3);

    const float4 * x4 = reinterpret_cast<const float4 *>(x + int64_t(row) * o0 + off);
    const float4 v0 = x4[0];
    const float4 v1 = x4[1];
    float4 f0, f1;
    if constexpr (MODE == 0) {
        f0 = make_float4(ggml_cuda_op_silu_single(v0.x), ggml_cuda_op_silu_single(v0.y), ggml_cuda_op_silu_single(v0.z), ggml_cuda_op_silu_single(v0.w));
        f1 = make_float4(ggml_cuda_op_silu_single(v1.x), ggml_cuda_op_silu_single(v1.y), ggml_cuda_op_silu_single(v1.z), ggml_cuda_op_silu_single(v1.w));
    } else if constexpr (MODE == 1) {
        const float4 * m4 = reinterpret_cast<const float4 *>(g_ptr + int64_t(row) * o1 + off);
        const float4 m0 = m4[0];
        const float4 m1 = m4[1];
        f0 = make_float4(ggml_cuda_op_silu_single(v0.x) * m0.x, ggml_cuda_op_silu_single(v0.y) * m0.y, ggml_cuda_op_silu_single(v0.z) * m0.z, ggml_cuda_op_silu_single(v0.w) * m0.w);
        f1 = make_float4(ggml_cuda_op_silu_single(v1.x) * m1.x, ggml_cuda_op_silu_single(v1.y) * m1.y, ggml_cuda_op_silu_single(v1.z) * m1.z, ggml_cuda_op_silu_single(v1.w) * m1.w);
    } else {
        const float4 * m4 = reinterpret_cast<const float4 *>(g_ptr + int64_t(row) * o1 + off);
        const float4 m0 = m4[0];
        const float4 m1 = m4[1];
        f0 = make_float4((1.0f / (1.0f + expf(-v0.x))) * m0.x, (1.0f / (1.0f + expf(-v0.y))) * m0.y, (1.0f / (1.0f + expf(-v0.z))) * m0.z, (1.0f / (1.0f + expf(-v0.w))) * m0.w);
        f1 = make_float4((1.0f / (1.0f + expf(-v1.x))) * m1.x, (1.0f / (1.0f + expf(-v1.y))) * m1.y, (1.0f / (1.0f + expf(-v1.z))) * m1.z, (1.0f / (1.0f + expf(-v1.w))) * m1.w);
    }
    float4 * d4 = reinterpret_cast<float4 *>(dst + int64_t(row) * ncols + off);
    d4[0] = f0;
    d4[1] = f1;

    float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w)));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w))));
    float sum_x = (f0.x + f0.y + f0.z + f0.w) + (f1.x + f1.y + f1.z + f1.w);
#pragma unroll
    for (int off_s = 16; off_s > 0; off_s >>= 1) {
        amax  = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off_s));
        sum_x +=            __shfl_xor_sync(0xffffffffu, sum_x, off_s);
    }
    const bool use_v1 = (gridDim.y > 1);
    if (lane == 0) {
        yds_out[grp_g] = make_float2(amax * 16.0f, sum_x);
    }
    const float inv_lo = (amax > 1e-30f) ? ((use_v1 ? 32768.0f : 16384.0f) / amax) : 0.0f;
    const float inv_hi = (amax > 1e-30f) ? ((use_v1 ?  2048.0f : 16384.0f) / amax) : 0.0f;
    uint4 u;
    *reinterpret_cast<half2 *>(&u.x) = __float22half2_rn(make_float2(f0.x * inv_lo, f1.x * inv_lo));
    *reinterpret_cast<half2 *>(&u.y) = __float22half2_rn(make_float2(f0.z * inv_lo, f1.z * inv_lo));
    *reinterpret_cast<half2 *>(&u.z) = __float22half2_rn(make_float2(f0.y * inv_hi, f1.y * inv_hi));
    *reinterpret_cast<half2 *>(&u.w) = __float22half2_rn(make_float2(f0.w * inv_hi, f1.w * inv_hi));
    const int sub_lane = lane >> 2;
    const int wi       = lane & 3;
    yh_out[int64_t(grp_g) * 32 + wi * 8 + sub_lane] = u;
#else
    GGML_UNUSED_VARS(x, g_ptr, dst, yh_out, yds_out, ncols, o0, o1);
#endif
}

bool ggml_cuda_try_rms_norm_fused_fp4_pack(ggml_backend_cuda_context & ctx,
                                           const ggml_cgraph *         cgraph,
                                           int                         i) {
    if (!nv_opt_norm() || (!nv_opt_fp4() && !nv_opt_fq4())) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!nv_is_130(cc) || ctx.curr_stream_no != 0) {
        return false;
    }
    if (i + 2 >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * node     = cgraph->nodes[i];
    const ggml_tensor * mul_node = cgraph->nodes[i + 1];
    // Scan lookahead window for an NVFP4 or FQ4_256 MUL_MAT consumer (handles VIEWs/RESHAPEs or
    // small FP16 projections like ssm_beta/alpha placed between RMSNorm+Mul and MUL_MAT).
    const ggml_tensor * consumer_src1 = nullptr;
    bool is_fq4 = false;
    const int64_t total_elems = ggml_nelements(mul_node);
    const uintptr_t out_lo = (uintptr_t) mul_node->data;
    const uintptr_t out_hi = out_lo + ggml_nbytes(mul_node);
    const int scan_end = (i + 48 < cgraph->n_nodes) ? (i + 48) : cgraph->n_nodes;
    for (int k = i + 2; k < scan_end; ++k) {
        const ggml_tensor * cand = cgraph->nodes[k];
        if (cand->op == GGML_OP_RMS_NORM) {
            break;
        }
        if (cand->op == GGML_OP_MUL_MAT) {
            const ggml_type wt = cand->src[0]->type;
            if ((nv_opt_fp4() && ctx.fp4_yq_scratch != nullptr && wt == GGML_TYPE_NVFP4) ||
                (nv_opt_fq4() && nv_opt_q() && ctx.y_pack_cache_buf != nullptr && wt == GGML_TYPE_FQ4_256)) {
                const ggml_tensor * s1 = cand->src[1];
                if (s1->type == GGML_TYPE_F32 && s1->data == mul_node->data &&
                        ggml_is_contiguous(s1) && ggml_nelements(s1) == total_elems &&
                        s1->ne[0] == mul_node->ne[0] && s1->ne[1] == mul_node->ne[1] &&
                        s1->ne[2] == 1 && s1->ne[3] == 1) {
                    consumer_src1 = s1;
                    is_fq4 = (wt == GGML_TYPE_FQ4_256);
                    break;
                }
            }
        }
        if (cand->op != GGML_OP_NONE && cand->op != GGML_OP_RESHAPE && cand->op != GGML_OP_VIEW &&
                cand->op != GGML_OP_PERMUTE && cand->op != GGML_OP_TRANSPOSE && cand->data != nullptr) {
            const uintptr_t clo = (uintptr_t) cand->data;
            const uintptr_t chi = clo + ggml_nbytes(cand);
            if (clo < out_hi && out_lo < chi) {
                break;
            }
        }
    }
    if (consumer_src1 == nullptr) {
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
    if (is_fq4) {
        const int ncols = (int) rms_src->ne[0];
        const int nrows = (int) rms_src->ne[1];
        if ((ncols & 255) != 0) {
            return false;
        }
        const int n_blk = ncols >> 8;
        const size_t yh_sz  = (size_t) nrows * (size_t) n_blk * 32 * sizeof(uint4);
        const size_t yds_sz = (size_t) nrows * (size_t) n_blk * sizeof(float2);
        void   * r_yh  = nullptr;
        float2 * r_yds = nullptr;
        int slot = -1;
        ctx.q8_1_cache_invalidate_tensor(node);
        ctx.q8_1_cache_invalidate_tensor(mul_node);
        ctx.y_pack_cache_invalidate_tensor(node);
        ctx.y_pack_cache_invalidate_tensor(mul_node);
        if (!ctx.y_pack_cache_reserve(mul_node, consumer_src1->data,
                ggml_backend_cuda_context::Y_PACK_FMT_FQ4_EO,
                ncols, nrows, nrows, consumer_src1->nb[1], 0,
                yh_sz, yds_sz, slot, r_yh, r_yds)) {
            return false;
        }
        float eps = 0.0f;
        memcpy(&eps, node->op_params, sizeof(float));
        const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
        if (ctx.mcta_cnt != nullptr && ctx.mcta_part != nullptr &&
                nrows <= 8 && n_blk >= 8 && n_blk <= 32 &&
                nrows * 8 <= ggml_backend_cuda_context::MCTA_PART_FLOATS &&
                nrows * 8 <= nsm * 2) {
            const dim3 mgrid(8, (unsigned int) nrows, 1);
            rms_norm_mul_fq4_pack_mcta_f32<<<mgrid, 128, 0, ctx.stream()>>>(
                (const float *) rms_src->data, (const float *) mul_src->data, (float *) mul_node->data,
                reinterpret_cast<uint4 *>(r_yh), r_yds, ctx.mcta_part, ctx.mcta_cnt, ncols, eps);
        } else {
            const dim3 grid(nrows, 1, 1);
            const int block_size = (ncols >= 2048) ? 1024 : 256;
            const size_t shmem = (block_size / WARP_SIZE) * sizeof(float);
            if (block_size == 1024) {
                rms_norm_mul_fq4_pack_f32<1024><<<grid, 1024, shmem, ctx.stream()>>>(
                    (const float *) rms_src->data, (const float *) mul_src->data, (float *) mul_node->data,
                    reinterpret_cast<uint4 *>(r_yh), r_yds, ncols, eps);
            } else {
                rms_norm_mul_fq4_pack_f32<256><<<grid, 256, shmem, ctx.stream()>>>(
                    (const float *) rms_src->data, (const float *) mul_src->data, (float *) mul_node->data,
                    reinterpret_cast<uint4 *>(r_yh), r_yds, ncols, eps);
            }
        }
        return true;
    }
    const size_t total_sub = (size_t) rms_src->ne[1] * (size_t) (rms_src->ne[0] >> 4);
    if (total_sub > ggml_backend_cuda_context::FP4_SCRATCH_MAX_SUB) {
        return false;
    }
    ctx.fp4_packed_col_scaled = ggml_cuda_op_rms_norm_fused_fp4_pack(ctx, node, mul_node, ctx.fp4_yq_scratch, ctx.fp4_yd_scratch);
    ctx.fp4_packed_node = consumer_src1;
    ctx.fp4_packed_data = consumer_src1->data;
    return true;
}

template <int MODE>
static __global__ void act_fp4_pack_f32(
        const float * x,
        const float * g_ptr,
        float       * dst,
        uint4       * __restrict__ yq_out,
        float       * __restrict__ yd_out,
        const int ncols,
        const int o0,
        const int o1) {
#if NV130
    const int row    = blockIdx.y;
    const int col4   = blockIdx.x * blockDim.x + threadIdx.x;
    const int ncols4 = ncols >> 2;
    if (col4 >= ncols4) {
        return;
    }

    const float4 v = reinterpret_cast<const float4 *>(x + int64_t(row) * o0)[col4];
    const float4 m = reinterpret_cast<const float4 *>(g_ptr + int64_t(row) * o1)[col4];
    float4 r;
    if constexpr (MODE == 1) {
        r = make_float4(
            ggml_cuda_op_silu_single(v.x) * m.x,
            ggml_cuda_op_silu_single(v.y) * m.y,
            ggml_cuda_op_silu_single(v.z) * m.z,
            ggml_cuda_op_silu_single(v.w) * m.w);
    } else {
        r = make_float4(
            (1.0f / (1.0f + expf(-v.x))) * m.x,
            (1.0f / (1.0f + expf(-v.y))) * m.y,
            (1.0f / (1.0f + expf(-v.z))) * m.z,
            (1.0f / (1.0f + expf(-v.w))) * m.w);
    }
    reinterpret_cast<float4 *>(dst + int64_t(row) * ncols)[col4] = r;

    float amax = fmaxf(fmaxf(fabsf(r.x), fabsf(r.y)), fmaxf(fabsf(r.z), fabsf(r.w)));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));

    const float inv_y = (amax > 0.0f) ? (8192.0f / amax) : 0.0f;
    half2 h[2];
    h[0] = __float22half2_rn(make_float2(r.x * inv_y, r.z * inv_y));
    h[1] = __float22half2_rn(make_float2(r.y * inv_y, r.w * inv_y));

    const int n_sub = ncols >> 4;
    const int sub   = row * n_sub + (col4 >> 2);
    const int g     = col4 & 3;
    const int slot  = (g == 1) ? 2 : ((g == 2) ? 1 : g);
    reinterpret_cast<uint2 *>(yq_out)[sub * 4 + slot] = *reinterpret_cast<const uint2 *>(h);
    if (g == 0) {
        yd_out[sub] = amax * 2.0f;
    }
#else
    GGML_UNUSED_VARS(x, g_ptr, dst, yq_out, yd_out, ncols, o0, o1);
#endif
}

bool ggml_cuda_try_unary_mul_fused_fp4_pack(ggml_backend_cuda_context & ctx,
                                            const ggml_cgraph *         cgraph,
                                            int                         i) {
    if (!nv_opt_fp4()) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!nv_is_130(cc) || ctx.fp4_yq_scratch == nullptr || ctx.curr_stream_no != 0 || i + 2 >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * unary_node = cgraph->nodes[i];
    const ggml_tensor * mul_node   = cgraph->nodes[i + 1];
    const ggml_unary_op uop        = ggml_get_unary_op(unary_node);
    int mode;
    if (uop == GGML_UNARY_OP_SILU) {
        mode = 1;
    } else if (uop == GGML_UNARY_OP_SIGMOID) {
        mode = 2;
    } else {
        return false;
    }
    const ggml_tensor * unary_src = unary_node->src[0];
    const ggml_tensor * other_src = (mul_node->src[0] == unary_node) ? mul_node->src[1] : mul_node->src[0];
    if (unary_src->type != GGML_TYPE_F32 || other_src->type != GGML_TYPE_F32 || mul_node->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(mul_node)) {
        return false;
    }
    const bool contig = ggml_is_contiguous(unary_src) && ggml_is_contiguous(other_src);
    if (!contig) {
        if (!ggml_is_contiguous_1(unary_src) || !ggml_is_contiguous_1(other_src) ||
                unary_src->ne[2] != 1 || unary_src->ne[3] != 1) {
            return false;
        }
    }
    if ((((uintptr_t) unary_src->data | (uintptr_t) other_src->data | (uintptr_t) mul_node->data) & 15) != 0) {
        return false;
    }
    const int64_t o0 = (int64_t) (unary_src->nb[1] / sizeof(float));
    const int64_t o1 = (int64_t) (other_src->nb[1] / sizeof(float));
    if ((o0 & 3) != 0 || (o1 & 3) != 0) {
        return false;
    }

    const int64_t total_elems = ggml_nelements(mul_node);
    const uintptr_t out_lo    = (uintptr_t) mul_node->data;
    const uintptr_t out_hi    = out_lo + ggml_nbytes(mul_node);
    const ggml_tensor * consumer_src1 = nullptr;
    const int scan_end = (i + 16 < cgraph->n_nodes) ? (i + 16) : cgraph->n_nodes;
    for (int k = i + 2; k < scan_end; ++k) {
        const ggml_tensor * cand = cgraph->nodes[k];
        if (cand->op == GGML_OP_MUL_MAT && cand->src[0]->type == GGML_TYPE_NVFP4) {
            const ggml_tensor * s1 = cand->src[1];
            if (s1->type == GGML_TYPE_F32 && s1->data == mul_node->data && ggml_is_contiguous(s1) &&
                    ggml_nelements(s1) == total_elems && s1->ne[2] == 1 && s1->ne[3] == 1 &&
                    s1->ne[1] <= 8 && (s1->ne[0] & 15) == 0) {
                if (contig || (s1->ne[0] == mul_node->ne[0] && s1->ne[1] == mul_node->ne[1])) {
                    consumer_src1 = s1;
                    break;
                }
            }
        }
        if (cand->op != GGML_OP_NONE && cand->op != GGML_OP_RESHAPE && cand->op != GGML_OP_VIEW &&
                cand->op != GGML_OP_PERMUTE && cand->op != GGML_OP_TRANSPOSE && cand->data != nullptr) {
            const uintptr_t clo = (uintptr_t) cand->data;
            const uintptr_t chi = clo + ggml_nbytes(cand);
            if (clo < out_hi && out_lo < chi) {
                break;
            }
        }
    }
    if (consumer_src1 == nullptr) {
        return false;
    }

    const int ncols = (int) consumer_src1->ne[0];
    const int nrows = (int) consumer_src1->ne[1];
    const size_t total_sub = (size_t) nrows * (size_t) (ncols >> 4);
    if (total_sub > ggml_backend_cuda_context::FP4_SCRATCH_MAX_SUB) {
        return false;
    }
    if (mul_node->data == unary_src->data && !contig && o0 != ncols) {
        return false;
    }
    if (mul_node->data == other_src->data && !contig && o1 != ncols) {
        return false;
    }

    const int k_o0   = contig ? ncols : (int) o0;
    const int k_o1   = contig ? ncols : (int) o1;
    const int ncols4 = ncols >> 2;
    const int tpb    = (ncols4 <= 128) ? 128 : 256;
    const dim3 grid((unsigned int) ((ncols4 + tpb - 1) / tpb), (unsigned int) nrows, 1);

    if (mode == 1) {
        act_fp4_pack_f32<1><<<grid, tpb, 0, ctx.stream()>>>(
            (const float *) unary_src->data, (const float *) other_src->data, (float *) mul_node->data,
            ctx.fp4_yq_scratch, ctx.fp4_yd_scratch, ncols, k_o0, k_o1);
    } else {
        act_fp4_pack_f32<2><<<grid, tpb, 0, ctx.stream()>>>(
            (const float *) unary_src->data, (const float *) other_src->data, (float *) mul_node->data,
            ctx.fp4_yq_scratch, ctx.fp4_yd_scratch, ncols, k_o0, k_o1);
    }
    ctx.fp4_packed_node = consumer_src1;
    ctx.fp4_packed_data = consumer_src1->data;
    ctx.fp4_packed_col_scaled = false;
    return true;
}

template <int block_size>
static __global__ void rms_norm_mul_q8_1_f32(
        const float * x,
        const float * __restrict__ mul,
        float       * dst,
        block_q8_1  * __restrict__ y_q8,
        const int ncols, const int mul_ne1, const float eps) {
    const int row     = blockIdx.x;
    const int mul_row = (mul_ne1 == 1) ? 0 : row;
    const int tid     = threadIdx.x;
    const int ncols4  = ncols >> 2;
    const float4 * x4 = reinterpret_cast<const float4 *>(x   + int64_t(row)     * ncols);
    const float4 * m4 = reinterpret_cast<const float4 *>(mul + int64_t(mul_row) * ncols);
    float4       * d4 = reinterpret_cast<float4 *>      (dst + int64_t(row)     * ncols);
    block_q8_1   * yr = y_q8 + int64_t(row) * (ncols / QK8_1);

    extern __shared__ float s_sum[];
    float tmp = 0.0f;
    for (int i = tid; i < ncols4; i += block_size) {
        const float4 v = x4[i];
        tmp += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
    const float scale = rsqrtf(tmp / ncols + eps);

    const int g = tid & 7;
    for (int i = tid; i < ncols4; i += block_size) {
        const float4 v = x4[i];
        const float4 m = m4[i];
        const float4 r = make_float4(scale * v.x * m.x, scale * v.y * m.y, scale * v.z * m.z, scale * v.w * m.w);
        d4[i] = r;

        float amax = fmaxf(fmaxf(fabsf(r.x), fabsf(r.y)), fmaxf(fabsf(r.z), fabsf(r.w)));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));

        const float d = amax / 127.0f;
        const int8_t q0 = (amax == 0.0f) ? 0 : (int8_t) roundf(r.x / d);
        const int8_t q1 = (amax == 0.0f) ? 0 : (int8_t) roundf(r.y / d);
        const int8_t q2 = (amax == 0.0f) ? 0 : (int8_t) roundf(r.z / d);
        const int8_t q3 = (amax == 0.0f) ? 0 : (int8_t) roundf(r.w / d);

        int sum = (int) q0 + (int) q1 + (int) q2 + (int) q3;
        sum += __shfl_xor_sync(0xffffffffu, sum, 1);
        sum += __shfl_xor_sync(0xffffffffu, sum, 2);
        sum += __shfl_xor_sync(0xffffffffu, sum, 4);

        const uint32_t q4 =
            ((uint32_t) (uint8_t) q0) |
            (((uint32_t) (uint8_t) q1) << 8) |
            (((uint32_t) (uint8_t) q2) << 16) |
            (((uint32_t) (uint8_t) q3) << 24);

        const int ib = i >> 3;
        reinterpret_cast<uint32_t *>(yr[ib].qs)[g] = q4;
        if (g == 0) {
            yr[ib].ds = make_half2(d, d * sum);
        }
    }
}

bool ggml_cuda_try_rms_norm_fused_q8_1(ggml_backend_cuda_context & ctx,
                                       const ggml_cgraph *         cgraph,
                                       int                         i) {
    if (!nv_opt_norm() || !nv_opt_q()) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!nv_is_130(cc)) {
        return false;
    }
    if (ctx.q8_1_cache_buf == nullptr || ctx.curr_stream_no != 0 || i + 2 >= cgraph->n_nodes) {
        return false;
    }

    const ggml_tensor * node     = cgraph->nodes[i];
    const ggml_tensor * mul_node = cgraph->nodes[i + 1];
    const ggml_tensor * rms_src  = node->src[0];
    const ggml_tensor * mul_src  = (mul_node->src[0] == node) ? mul_node->src[1] : mul_node->src[0];

    if (rms_src->type != GGML_TYPE_F32 || mul_src->type != GGML_TYPE_F32 || mul_node->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(rms_src) || !ggml_is_contiguous(mul_src) || !ggml_is_contiguous(mul_node)) {
        return false;
    }
    if ((((uintptr_t) rms_src->data | (uintptr_t) mul_src->data | (uintptr_t) mul_node->data) & 15) != 0) {
        return false;
    }
    if (rms_src->ne[2] != 1 || rms_src->ne[3] != 1 || rms_src->ne[1] > 8) {
        return false;
    }
    if ((rms_src->ne[0] % MATRIX_ROW_PADDING) != 0) {
        return false;
    }
    if (mul_src->ne[0] != rms_src->ne[0] || mul_src->ne[2] != 1 || mul_src->ne[3] != 1 ||
            (mul_src->ne[1] != 1 && mul_src->ne[1] != rms_src->ne[1])) {
        return false;
    }

    const int64_t total_elems = ggml_nelements(mul_node);
    const size_t  nbytes_q8_1 = (size_t) total_elems * sizeof(block_q8_1) / QK8_1;
    if (nbytes_q8_1 > ctx.Q8_1_CACHE_SLOT_BYTES) {
        return false;
    }

    // Look ahead for a quantized MMVQ consumer reading mul_node (directly or via contiguous RESHAPE).
    const ggml_tensor * consumer_src1 = nullptr;
    const int scan_end = (i + 12 < cgraph->n_nodes) ? (i + 12) : cgraph->n_nodes;
    for (int k = i + 2; k < scan_end; ++k) {
        const ggml_tensor * cand = cgraph->nodes[k];
        if (cand->op == GGML_OP_RMS_NORM) {
            break;
        }
        if (cand->op != GGML_OP_MUL_MAT && cand->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }
        const ggml_type wt = cand->src[0]->type;
        if (!ggml_is_quantized(wt)) {
            continue;
        }
        if (nv_is_130(cc) && (wt == GGML_TYPE_NVFP4 || wt == GGML_TYPE_MXFP4 || wt == GGML_TYPE_FQ4_256)) {
            continue;
        }
        const ggml_tensor * s1 = cand->src[1];
        if (s1->type != GGML_TYPE_F32 || s1->data != mul_node->data || !ggml_is_contiguous(s1)) {
            continue;
        }
        if (ggml_nelements(s1) != total_elems || (s1->ne[0] % MATRIX_ROW_PADDING) != 0) {
            continue;
        }
        const int64_t batch = (cand->op == GGML_OP_MUL_MAT_ID) ? cand->ne[2] : s1->ne[1];
        if (batch > nv_thresh::q_mmvq_max_batch) {
            continue;
        }
        consumer_src1 = s1;
        break;
    }
    if (consumer_src1 == nullptr) {
        return false;
    }

    // Invalidate any stale cache entries overlapping node/mul_node, then select LRU slot.
    ctx.q8_1_cache_invalidate_tensor(node);
    ctx.q8_1_cache_invalidate_tensor(mul_node);

    int lru = 0;
    for (int s = 0; s < ctx.Q8_1_CACHE_SLOTS; ++s) {
        const auto & slot = ctx.q8_1_cache[s];
        if (slot.src_data == nullptr ||
                (ctx.q8_1_cache[lru].src_data != nullptr && slot.tick < ctx.q8_1_cache[lru].tick)) {
            lru = s;
        }
    }
    block_q8_1 * q8_out = reinterpret_cast<block_q8_1 *>(ctx.q8_1_cache_buf + (size_t) lru * ctx.Q8_1_CACHE_SLOT_BYTES);

    float eps = 0.0f;
    memcpy(&eps, node->op_params, sizeof(float));
    const int ncols      = (int) rms_src->ne[0];
    const int nrows      = (int) rms_src->ne[1];
    const int mul_ne1    = (int) mul_src->ne[1];
    const int block_size = (ncols >= 2048) ? 1024 : 256;
    const size_t shmem   = (block_size / WARP_SIZE) * sizeof(float);
    const dim3 grid(nrows, 1, 1);

    if (block_size == 1024) {
        rms_norm_mul_q8_1_f32<1024><<<grid, 1024, shmem, ctx.stream()>>>(
            (const float *) rms_src->data, (const float *) mul_src->data, (float *) mul_node->data,
            q8_out, ncols, mul_ne1, eps);
    } else {
        rms_norm_mul_q8_1_f32<256><<<grid, 256, shmem, ctx.stream()>>>(
            (const float *) rms_src->data, (const float *) mul_src->data, (float *) mul_node->data,
            q8_out, ncols, mul_ne1, eps);
    }

    auto & slot     = ctx.q8_1_cache[lru];
    slot.src_data   = consumer_src1->data;
    slot.src_nbytes = ggml_nbytes(mul_node);
    slot.src_type   = GGML_TYPE_F32;
    slot.ne10       = consumer_src1->ne[0];
    slot.n_rows     = consumer_src1->ne[1] * consumer_src1->ne[2] * consumer_src1->ne[3];
    slot.tick       = ++ctx.q8_1_cache_tick;
    return true;
}

enum nv_act_q8_mode {
    NV_ACT_Q8_SILU_ONLY   = 0,
    NV_ACT_Q8_SILU_MUL    = 1,
    NV_ACT_Q8_SIGMOID_MUL = 2,
};

static __device__ __forceinline__ float nv_act_q8_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

template <int MODE, int Y_FMT = 0> // Y_FMT: 0=Q8_1, 1=Y16, 2=Q8_0_H2
static __global__ void act_q8_1_f32(
        const float * x,
        const float * g_ptr,
        float       * dst,
        block_q8_1  * __restrict__ y_q8,
        void        * __restrict__ yh_out,
        float2      * __restrict__ yds_out,
        const int ncols,
        const int ncols_padded,
        const int o0,
        const int o1) {
    const int row            = blockIdx.y;
    const int col4           = blockIdx.x * blockDim.x + threadIdx.x;
    const int ncols_padded_4 = ncols_padded >> 2;
    if (col4 >= ncols_padded_4) {
        return;
    }

    const int lane_g = col4 & 7;
    const int ib     = row * (ncols_padded_4 >> 3) + (col4 >> 3);
    const int ncols4 = ncols >> 2;
    if (col4 >= ncols4) {
        if constexpr (Y_FMT == 0) {
            reinterpret_cast<uint32_t *>(y_q8[ib].qs)[lane_g] = 0u;
            if (lane_g == 0) {
                y_q8[ib].ds = make_half2(0.0f, 0.0f);
            }
        }
        return;
    }

    const float4 v = reinterpret_cast<const float4 *>(x + int64_t(row) * o0)[col4];
    float4 r;
    if constexpr (MODE == NV_ACT_Q8_SILU_ONLY) {
        r = make_float4(
            ggml_cuda_op_silu_single(v.x),
            ggml_cuda_op_silu_single(v.y),
            ggml_cuda_op_silu_single(v.z),
            ggml_cuda_op_silu_single(v.w));
    } else if constexpr (MODE == NV_ACT_Q8_SILU_MUL) {
        const float4 m = reinterpret_cast<const float4 *>(g_ptr + int64_t(row) * o1)[col4];
        r = make_float4(
            ggml_cuda_op_silu_single(v.x) * m.x,
            ggml_cuda_op_silu_single(v.y) * m.y,
            ggml_cuda_op_silu_single(v.z) * m.z,
            ggml_cuda_op_silu_single(v.w) * m.w);
    } else {
        const float4 m = reinterpret_cast<const float4 *>(g_ptr + int64_t(row) * o1)[col4];
        r = make_float4(
            nv_act_q8_sigmoid(v.x) * m.x,
            nv_act_q8_sigmoid(v.y) * m.y,
            nv_act_q8_sigmoid(v.z) * m.z,
            nv_act_q8_sigmoid(v.w) * m.w);
    }

    reinterpret_cast<float4 *>(dst + int64_t(row) * ncols)[col4] = r;

    if constexpr (Y_FMT == 1) {
#if NV130
        const int g4 = col4 & 3;
        const int b16 = row * (ncols_padded_4 >> 2) + (col4 >> 2);
        float amax16 = fmaxf(fmaxf(fabsf(r.x), fabsf(r.y)), fmaxf(fabsf(r.z), fabsf(r.w)));
        amax16 = fmaxf(amax16, __shfl_xor_sync(0xffffffffu, amax16, 1));
        amax16 = fmaxf(amax16, __shfl_xor_sync(0xffffffffu, amax16, 2));

        float sum16 = (r.x + r.y) + (r.z + r.w);
        sum16 += __shfl_xor_sync(0xffffffffu, sum16, 1);
        sum16 += __shfl_xor_sync(0xffffffffu, sum16, 2);

        const float inv = (amax16 > 1e-30f) ? __fdividef(32768.0f, amax16) : 0.0f;
        const half2 h0 = __float22half2_rn(make_float2(r.x * inv, r.z * inv));
        const half2 h1 = __float22half2_rn(make_float2(r.y * inv, r.w * inv));
        uint32_t u0, u1;
        memcpy(&u0, &h0, sizeof(uint32_t));
        memcpy(&u1, &h1, sizeof(uint32_t));
        reinterpret_cast<uint2 *>(yh_out)[int64_t(b16) * 4 + g4] = make_uint2(u0, u1);
        if (g4 == 0) {
            yds_out[b16] = make_float2(amax16, sum16);
        }
#else
        GGML_UNUSED_VARS(y_q8, yh_out, yds_out, ib, lane_g);
#endif
    } else if constexpr (Y_FMT == 2) {
#if NV130
        // Matches q8_0_pack_y_h2_sm60: 16-elem block, pair (e0,e2) and (e1,e3), float2(amax*2048, -128*sum16).
        const int g4 = col4 & 3;
        const int b16 = row * (ncols_padded_4 >> 2) + (col4 >> 2);
        float amax16 = fmaxf(fmaxf(fabsf(r.x), fabsf(r.y)), fmaxf(fabsf(r.z), fabsf(r.w)));
        amax16 = fmaxf(amax16, __shfl_xor_sync(0xffffffffu, amax16, 1));
        amax16 = fmaxf(amax16, __shfl_xor_sync(0xffffffffu, amax16, 2));

        float sum16 = (r.x + r.y) + (r.z + r.w);
        sum16 += __shfl_xor_sync(0xffffffffu, sum16, 1);
        sum16 += __shfl_xor_sync(0xffffffffu, sum16, 2);

        const float inv = (amax16 > 0.0f) ? (2048.0f / amax16) : 0.0f;
        const half2 h0 = __float22half2_rn(make_float2(r.x * inv, r.z * inv));
        const half2 h1 = __float22half2_rn(make_float2(r.y * inv, r.w * inv));
        uint32_t u0, u1;
        memcpy(&u0, &h0, sizeof(uint32_t));
        memcpy(&u1, &h1, sizeof(uint32_t));
        reinterpret_cast<uint2 *>(yh_out)[int64_t(b16) * 4 + g4] = make_uint2(u0, u1);
        if (g4 == 0) {
            yds_out[b16] = make_float2(amax16 * 2048.0f, -128.0f * sum16);
        }
#else
        GGML_UNUSED_VARS(y_q8, yh_out, yds_out, ib, lane_g);
#endif
    } else {
        float amax = fmaxf(fmaxf(fabsf(r.x), fabsf(r.y)), fmaxf(fabsf(r.z), fabsf(r.w)));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));

        const float d = amax / 127.0f;
        const int8_t q0 = (amax == 0.0f) ? 0 : (int8_t) roundf(r.x / d);
        const int8_t q1 = (amax == 0.0f) ? 0 : (int8_t) roundf(r.y / d);
        const int8_t q2 = (amax == 0.0f) ? 0 : (int8_t) roundf(r.z / d);
        const int8_t q3 = (amax == 0.0f) ? 0 : (int8_t) roundf(r.w / d);

        int sum = (int) q0 + (int) q1 + (int) q2 + (int) q3;
        sum += __shfl_xor_sync(0xffffffffu, sum, 1);
        sum += __shfl_xor_sync(0xffffffffu, sum, 2);
        sum += __shfl_xor_sync(0xffffffffu, sum, 4);

        const uint32_t q4 =
            ((uint32_t) (uint8_t) q0) |
            (((uint32_t) (uint8_t) q1) << 8) |
            (((uint32_t) (uint8_t) q2) << 16) |
            (((uint32_t) (uint8_t) q3) << 24);

        reinterpret_cast<uint32_t *>(y_q8[ib].qs)[lane_g] = q4;
        if (lane_g == 0) {
            y_q8[ib].ds = make_half2(d, d * sum);
        }
    }
}

static bool nv_try_act_q8_1_common(ggml_backend_cuda_context & ctx,
                                   const ggml_cgraph *         cgraph,
                                   int                         scan_start,
                                   const ggml_tensor *         inval_extra,
                                   const ggml_tensor *         out,
                                   const float *               x_ptr,
                                   const float *               g_ptr,
                                   int64_t                     o0,
                                   int64_t                     o1,
                                   bool                        inputs_contig,
                                   int                         mode) {
    if (!nv_opt_q()) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!nv_is_130(cc)) {
        return false;
    }
    if ((ctx.q8_1_cache_buf == nullptr && ctx.y_pack_cache_buf == nullptr) || ctx.curr_stream_no != 0 || scan_start >= cgraph->n_nodes) {
        return false;
    }
    if (out->type != GGML_TYPE_F32 || !ggml_is_contiguous(out)) {
        return false;
    }
    const uintptr_t ptr_mask = (uintptr_t) x_ptr | (uintptr_t) out->data | (g_ptr ? (uintptr_t) g_ptr : 0u);
    if ((ptr_mask & 15) != 0) {
        return false;
    }
    if ((o0 & 3) != 0 || (g_ptr != nullptr && (o1 & 3) != 0)) {
        return false;
    }
    const int64_t out_ncols = out->ne[0];
    if (out_ncols <= 0 || (out_ncols % QK8_1) != 0) {
        return false;
    }
    if (out->data == x_ptr && o0 != out_ncols) {
        return false;
    }
    if (g_ptr != nullptr && out->data == g_ptr && o1 != out_ncols) {
        return false;
    }

    const int64_t total_elems = ggml_nelements(out);
    const uintptr_t out_lo = (uintptr_t) out->data;
    const uintptr_t out_hi = out_lo + ggml_nbytes(out);

    // Look ahead for a quantized MMVQ consumer reading out (directly or via contiguous RESHAPE).
    const ggml_tensor * consumer_src1 = nullptr;
    int y_fmt = 0; // 0=Q8_1, 1=Y16, 2=Q8_0_H2, 3=FQ4_EO
    const int scan_end = (scan_start + 12 < cgraph->n_nodes) ? (scan_start + 12) : cgraph->n_nodes;
    for (int k = scan_start; k < scan_end; ++k) {
        const ggml_tensor * cand = cgraph->nodes[k];
        if (cand->op == GGML_OP_MUL_MAT || cand->op == GGML_OP_MUL_MAT_ID) {
            const ggml_type wt = cand->src[0]->type;
            if (nv_is_130(cc) && wt == GGML_TYPE_FQ4_256 && cand->op == GGML_OP_MUL_MAT &&
                    nv_opt_fq4() && ctx.y_pack_cache_buf != nullptr) {
                const ggml_tensor * s1 = cand->src[1];
                if (s1->type == GGML_TYPE_F32 && s1->data == out->data && ggml_is_contiguous(s1) &&
                        ggml_nelements(s1) == total_elems && s1->ne[2] == 1 && s1->ne[3] == 1 &&
                        s1->ne[1] <= 8 && (s1->ne[0] % 256) == 0 && (inputs_contig || s1->ne[0] == out_ncols)) {
                    consumer_src1 = s1;
                    y_fmt = 3;
                    break;
                }
            }
            if (ggml_is_quantized(wt) &&
                    !(nv_is_130(cc) && (wt == GGML_TYPE_NVFP4 || wt == GGML_TYPE_MXFP4 || wt == GGML_TYPE_FQ4_256))) {
                const ggml_tensor * s1 = cand->src[1];
                if (s1->type == GGML_TYPE_F32 && s1->data == out->data && ggml_is_contiguous(s1) &&
                        ggml_nelements(s1) == total_elems) {
                    const int64_t batch = (cand->op == GGML_OP_MUL_MAT_ID) ? cand->ne[2] : s1->ne[1];
                    if (batch <= nv_thresh::q_mmvq_max_batch) {
                        const bool flat_ok  = inputs_contig && (s1->ne[0] % MATRIX_ROW_PADDING) == 0;
                        const bool exact_ok = (s1->ne[0] == out_ncols);
                        if (flat_ok || exact_ok) {
                            const bool is_y16_wt = (wt == GGML_TYPE_Q4_K || wt == GGML_TYPE_Q5_K || wt == GGML_TYPE_Q6_K);
                            if (nv_is_130(cc) && is_y16_wt && ctx.y_pack_cache_buf != nullptr &&
                                    (s1->ne[0] % 256) == 0 && (flat_ok || exact_ok) &&
                                    (cand->op == GGML_OP_MUL_MAT ? (s1->ne[2] == 1 && s1->ne[3] == 1) : (cand->ne[3] == 1 && s1->ne[3] == 1))) {
                                consumer_src1 = s1;
                                y_fmt = 1;
                                break;
                            }
                            if (nv_is_130(cc) && wt == GGML_TYPE_Q8_0 && cand->op == GGML_OP_MUL_MAT &&
                                    batch <= 4 && s1->ne[2] == 1 && s1->ne[3] == 1 &&
                                    ctx.y_pack_cache_buf != nullptr && (s1->ne[0] % 32) == 0) {
                                const int64_t cm = cand->src[0]->ne[1];
                                if (cm >= 1024 || (batch > 1 && cm >= 256)) {
                                    consumer_src1 = s1;
                                    y_fmt = 2;
                                    break;
                                }
                                // Paired shared-expert gate+up Q8_0 (even at batch=1, M>=256).
                                if (cm >= 256 && k + 2 < cgraph->n_nodes &&
                                        cgraph->nodes[k + 1]->op == GGML_OP_MUL_MAT &&
                                        cgraph->nodes[k + 1]->src[0]->type == GGML_TYPE_Q8_0 &&
                                        cgraph->nodes[k + 1]->src[0]->ne[1] == cm &&
                                        cgraph->nodes[k + 1]->src[1]->data == out->data &&
                                        cgraph->nodes[k + 2]->op == GGML_OP_GLU) {
                                    consumer_src1 = s1;
                                    y_fmt = 2;
                                    break;
                                }
                            }
                            if (ctx.q8_1_cache_buf != nullptr) {
                                consumer_src1 = s1;
                                break;
                            }
                        }
                    }
                }
            }
        }
        // Stop scanning if an intermediate non-view node writes into out's buffer.
        if (cand->op != GGML_OP_NONE && cand->op != GGML_OP_RESHAPE && cand->op != GGML_OP_VIEW &&
                cand->op != GGML_OP_PERMUTE && cand->op != GGML_OP_TRANSPOSE && cand->data != nullptr) {
            const uintptr_t clo = (uintptr_t) cand->data;
            const uintptr_t chi = clo + ggml_nbytes(cand);
            if (clo < out_hi && out_lo < chi) {
                break;
            }
        }
    }
    if (consumer_src1 == nullptr) {
        return false;
    }

    const int64_t ne10        = consumer_src1->ne[0];
    const int64_t n_rows      = consumer_src1->ne[1] * consumer_src1->ne[2] * consumer_src1->ne[3];
    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    const size_t  nbytes_q8_1 = (size_t) (n_rows * ne10_padded) * sizeof(block_q8_1) / QK8_1;

    int k_ncols, k_ncols_padded, k_nrows, k_o0, k_o1;
    if (inputs_contig && (ne10 % MATRIX_ROW_PADDING) == 0) {
        // Flat contiguous stream with zero padding: match consumer layout directly.
        k_ncols        = (int) ne10;
        k_ncols_padded = (int) ne10;
        k_nrows        = (int) n_rows;
        k_o0           = (int) ne10;
        k_o1           = (int) ne10;
    } else {
        k_ncols        = (int) out_ncols;
        k_ncols_padded = (int) ne10_padded;
        k_nrows        = (int) ggml_nrows(out);
        k_o0           = (int) o0;
        k_o1           = (int) o1;
    }

    if (y_fmt != 0 && k_ncols != k_ncols_padded) {
        // Unpadded y_pack rows only: require exact ne10 multiple of block size.
        return false;
    }
    if (y_fmt != 0) {
        const size_t n_b16  = (size_t) (ne10 >> 4);
        const size_t n_b256 = (size_t) (ne10 >> 8);
        const size_t yh_sz  = (y_fmt == 1)
            ? ((size_t) n_rows * n_b16 * 2 * sizeof(uint4))
            : ((y_fmt == 3)
                ? ((size_t) n_rows * n_b256 * 32 * sizeof(uint4))
                : ((size_t) n_rows * (size_t) (ne10 >> 1) * sizeof(half2)));
        const size_t yds_sz = (size_t) n_rows * (y_fmt == 3 ? n_b256 : n_b16) * sizeof(float2);
        const size_t yh_off = (yh_sz + 15) & ~size_t(15);
        if (yh_off + yds_sz > ctx.Y_PACK_CACHE_SLOT_BYTES) {
            return false;
        }
    } else if (nbytes_q8_1 > ctx.Q8_1_CACHE_SLOT_BYTES) {
        return false;
    }

    if (inval_extra != nullptr) {
        ctx.q8_1_cache_invalidate_tensor(inval_extra);
        ctx.y_pack_cache_invalidate_tensor(inval_extra);
    }
    ctx.q8_1_cache_invalidate_tensor(out);
    ctx.y_pack_cache_invalidate_tensor(out);

    block_q8_1 * q8_out = nullptr;
    void       * yh_out = nullptr;
    float2     * yds_out = nullptr;
    int lru = -1;
    if (y_fmt != 0) {
        const size_t n_b16  = (size_t) (ne10 >> 4);
        const size_t n_b256 = (size_t) (ne10 >> 8);
        const size_t yh_sz  = (y_fmt == 1)
            ? ((size_t) n_rows * n_b16 * 2 * sizeof(uint4))
            : ((y_fmt == 3)
                ? ((size_t) n_rows * n_b256 * 32 * sizeof(uint4))
                : ((size_t) n_rows * (size_t) (ne10 >> 1) * sizeof(half2)));
        const size_t yds_sz = (size_t) n_rows * (y_fmt == 3 ? n_b256 : n_b16) * sizeof(float2);
        const int64_t key_ne11 = consumer_src1->ne[1];
        const int64_t key_nb11 = consumer_src1->nb[1];
        const int64_t key_nb12 = (consumer_src1->ne[2] > 1) ? (int64_t) consumer_src1->nb[2] : 0;
        const auto pfmt = (y_fmt == 1)
            ? ggml_backend_cuda_context::Y_PACK_FMT_Y16
            : ((y_fmt == 3)
                ? ggml_backend_cuda_context::Y_PACK_FMT_FQ4_EO
                : ggml_backend_cuda_context::Y_PACK_FMT_Q8_0_H2);
        if (!ctx.y_pack_cache_reserve(out, consumer_src1->data, pfmt,
                ne10, n_rows, key_ne11, key_nb11, key_nb12,
                yh_sz, yds_sz, lru, yh_out, yds_out)) {
            return false;
        }
    } else {
        lru = 0;
        for (int s = 0; s < ctx.Q8_1_CACHE_SLOTS; ++s) {
            const auto & slot = ctx.q8_1_cache[s];
            if (slot.src_data == nullptr ||
                    (ctx.q8_1_cache[lru].src_data != nullptr && slot.tick < ctx.q8_1_cache[lru].tick)) {
                lru = s;
            }
        }
        q8_out = reinterpret_cast<block_q8_1 *>(ctx.q8_1_cache_buf + (size_t) lru * ctx.Q8_1_CACHE_SLOT_BYTES);
    }

    const int ncols_padded_4 = k_ncols_padded >> 2;
    const int tpb            = (ncols_padded_4 <= 128) ? 128 : 256;
    const dim3 grid((unsigned int) ((ncols_padded_4 + tpb - 1) / tpb), (unsigned int) k_nrows, 1);

    auto launch_act = [&](auto fmt_tag) {
        constexpr int YFMT = decltype(fmt_tag)::value;
        if (mode == NV_ACT_Q8_SILU_ONLY) {
            act_q8_1_f32<NV_ACT_Q8_SILU_ONLY, YFMT><<<grid, tpb, 0, ctx.stream()>>>(
                x_ptr, nullptr, (float *) out->data, q8_out, yh_out, yds_out, k_ncols, k_ncols_padded, k_o0, 0);
        } else if (mode == NV_ACT_Q8_SILU_MUL) {
            act_q8_1_f32<NV_ACT_Q8_SILU_MUL, YFMT><<<grid, tpb, 0, ctx.stream()>>>(
                x_ptr, g_ptr, (float *) out->data, q8_out, yh_out, yds_out, k_ncols, k_ncols_padded, k_o0, k_o1);
        } else {
            act_q8_1_f32<NV_ACT_Q8_SIGMOID_MUL, YFMT><<<grid, tpb, 0, ctx.stream()>>>(
                x_ptr, g_ptr, (float *) out->data, q8_out, yh_out, yds_out, k_ncols, k_ncols_padded, k_o0, k_o1);
        }
    };
    if (y_fmt == 3) {
        const int n_th = 128;
        const dim3 fgrid((unsigned int) (((k_ncols >> 3) + n_th - 1) / n_th), (unsigned int) k_nrows, 1);
        if (mode == NV_ACT_Q8_SILU_ONLY) {
            act_fq4_pack_f32<NV_ACT_Q8_SILU_ONLY><<<fgrid, n_th, 0, ctx.stream()>>>(
                x_ptr, nullptr, (float *) out->data, reinterpret_cast<uint4 *>(yh_out), yds_out, k_ncols, k_o0, 0);
        } else if (mode == NV_ACT_Q8_SILU_MUL) {
            act_fq4_pack_f32<NV_ACT_Q8_SILU_MUL><<<fgrid, n_th, 0, ctx.stream()>>>(
                x_ptr, g_ptr, (float *) out->data, reinterpret_cast<uint4 *>(yh_out), yds_out, k_ncols, k_o0, k_o1);
        } else {
            act_fq4_pack_f32<NV_ACT_Q8_SIGMOID_MUL><<<fgrid, n_th, 0, ctx.stream()>>>(
                x_ptr, g_ptr, (float *) out->data, reinterpret_cast<uint4 *>(yh_out), yds_out, k_ncols, k_o0, k_o1);
        }
        return true;
    }
    if (y_fmt == 1) {
        launch_act(std::integral_constant<int, 1>{});
    } else if (y_fmt == 2) {
        launch_act(std::integral_constant<int, 2>{});
    } else {
        launch_act(std::integral_constant<int, 0>{});
        auto & slot     = ctx.q8_1_cache[lru];
        slot.src_data   = consumer_src1->data;
        slot.src_nbytes = ggml_nbytes(out);
        slot.src_type   = GGML_TYPE_F32;
        slot.ne10       = ne10;
        slot.n_rows     = n_rows;
        slot.tick       = ++ctx.q8_1_cache_tick;
    }
    return true;
}

bool ggml_cuda_try_unary_mul_fused_q8_1(ggml_backend_cuda_context & ctx,
                                        const ggml_cgraph *         cgraph,
                                        int                         i) {
    if (i + 2 >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * unary_node = cgraph->nodes[i];
    const ggml_tensor * mul_node   = cgraph->nodes[i + 1];
    const ggml_unary_op uop        = ggml_get_unary_op(unary_node);
    int mode;
    if (uop == GGML_UNARY_OP_SILU) {
        mode = NV_ACT_Q8_SILU_MUL;
    } else if (uop == GGML_UNARY_OP_SIGMOID) {
        mode = NV_ACT_Q8_SIGMOID_MUL;
    } else {
        return false;
    }

    const ggml_tensor * unary_src = unary_node->src[0];
    const ggml_tensor * other_src = (mul_node->src[0] == unary_node) ? mul_node->src[1] : mul_node->src[0];
    if (unary_src->type != GGML_TYPE_F32 || other_src->type != GGML_TYPE_F32 || mul_node->type != GGML_TYPE_F32) {
        return false;
    }
    const bool contig = ggml_is_contiguous(unary_src) && ggml_is_contiguous(other_src);
    if (!contig) {
        if (!ggml_is_contiguous_1(unary_src) || !ggml_is_contiguous_1(other_src) ||
                unary_src->ne[2] != 1 || unary_src->ne[3] != 1) {
            return false;
        }
    }
    return nv_try_act_q8_1_common(
        ctx, cgraph, i + 2, unary_node, mul_node,
        (const float *) unary_src->data, (const float *) other_src->data,
        (int64_t) (unary_src->nb[1] / sizeof(float)), (int64_t) (other_src->nb[1] / sizeof(float)),
        contig, mode);
}

bool ggml_cuda_try_act_fused_q8_1(ggml_backend_cuda_context & ctx,
                                  const ggml_cgraph *         cgraph,
                                  int                         i) {
    if (i + 1 >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * dst = cgraph->nodes[i];
    if (dst->type != GGML_TYPE_F32) {
        return false;
    }

    if (dst->op == GGML_OP_GLU) {
        if (ggml_get_glu_op(dst) != GGML_GLU_OP_SWIGLU) {
            return false;
        }
        const ggml_tensor * src0 = dst->src[0];
        const ggml_tensor * src1 = dst->src[1];
        if (src0->type != GGML_TYPE_F32 || (src1 != nullptr && src1->type != GGML_TYPE_F32)) {
            return false;
        }
        const int64_t nc = dst->ne[0];
        const int32_t swapped = ((const int32_t *) dst->op_params)[1];
        const float * x_ptr = (const float *) src0->data;
        const float * g_ptr = src1 ? (const float *) src1->data : (const float *) src0->data;
        if (!src1) {
            x_ptr += swapped ? nc : 0;
            g_ptr += swapped ? 0 : nc;
        }
        const bool contig = src1 != nullptr && ggml_is_contiguous(src0) && ggml_is_contiguous(src1);
        if (!contig) {
            if (!ggml_is_contiguous_1(src0) || (src1 != nullptr && !ggml_is_contiguous_1(src1)) ||
                    src0->ne[2] != 1 || src0->ne[3] != 1) {
                return false;
            }
        }
        const int64_t o0 = (int64_t) (src0->nb[1] / sizeof(float));
        const int64_t o1 = src1 ? (int64_t) (src1->nb[1] / sizeof(float)) : o0;
        return nv_try_act_q8_1_common(
            ctx, cgraph, i + 1, nullptr, dst, x_ptr, g_ptr, o0, o1, contig, NV_ACT_Q8_SILU_MUL);
    }

    if (dst->op == GGML_OP_UNARY && ggml_get_unary_op(dst) == GGML_UNARY_OP_SILU) {
        const ggml_tensor * src0 = dst->src[0];
        if (src0->type != GGML_TYPE_F32 || !ggml_is_contiguous(src0)) {
            return false;
        }
        return nv_try_act_q8_1_common(
            ctx, cgraph, i + 1, nullptr, dst,
            (const float *) src0->data, nullptr,
            dst->ne[0], 0, true, NV_ACT_Q8_SILU_ONLY);
    }

    return false;
}

template <bool gated>
static __global__ void dsv4_hc_pre_q8_1_f32(
        const float * x,
        const float * weights,
        float       * dst,
        block_q8_1  * __restrict__ y_q8,
        int n_embd,
        int hc,
        int64_t sx0, int64_t sx1, int64_t sx2,
        int64_t sw0, int64_t sw1, int64_t sw2,
        float scale) {
    const int i0 = blockIdx.x * blockDim.x + threadIdx.x;
    const int it = blockIdx.y;
    if (i0 >= n_embd) {
        return;
    }

    float sum = 0.0f;
    for (int ih = 0; ih < hc; ++ih) {
        const float xv = x[i0 * sx0 + ih * sx1 + it * sx2];
        float wv;
        if constexpr (gated) {
            wv = 1.0f / (1.0f + expf(-weights[i0 * sw0 + ih * sw1 + it * sw2]));
        } else {
            wv = weights[ih * sw0 + it * sw1];
        }
        sum += xv * wv;
    }

    const float val = scale * sum;
    dst[int64_t(it) * n_embd + i0] = val;

    float amax = fabsf(val);
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));

    const float  d = amax / 127.0f;
    const int8_t q = (amax == 0.0f) ? 0 : (int8_t) roundf(val / d);

    int qsum = (int) q;
    qsum += __shfl_xor_sync(0xffffffffu, qsum, 1);
    qsum += __shfl_xor_sync(0xffffffffu, qsum, 2);
    qsum += __shfl_xor_sync(0xffffffffu, qsum, 4);
    qsum += __shfl_xor_sync(0xffffffffu, qsum, 8);
    qsum += __shfl_xor_sync(0xffffffffu, qsum, 16);

    const int lane = threadIdx.x & 31;
    const int ib   = it * (n_embd >> 5) + (i0 >> 5);
    y_q8[ib].qs[lane] = q;
    if (lane == 0) {
        y_q8[ib].ds = make_half2(d, d * qsum);
    }
}

bool ggml_cuda_try_dsv4_hc_pre_fused_q8_1(ggml_backend_cuda_context & ctx,
                                          const ggml_cgraph *         cgraph,
                                          int                         i) {
    if (!nv_opt_q()) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!nv_is_130(cc)) {
        return false;
    }
    if (ctx.q8_1_cache_buf == nullptr || ctx.curr_stream_no != 0 || i + 1 >= cgraph->n_nodes) {
        return false;
    }

    const ggml_tensor * dst     = cgraph->nodes[i];
    const ggml_tensor * x       = dst->src[0];
    const ggml_tensor * weights = dst->src[1];
    if (x->type != GGML_TYPE_F32 || weights->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(dst)) {
        return false;
    }
    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = x->ne[1];
    const int64_t n_tokens = x->ne[2];
    if (n_tokens <= 0 || n_tokens > nv_thresh::q_mmvq_max_batch || (n_embd % MATRIX_ROW_PADDING) != 0) {
        return false;
    }
    if (dst->nb[0] != sizeof(float) || dst->nb[1] != (size_t) n_embd * sizeof(float)) {
        return false;
    }
    const int64_t total_elems = n_embd * n_tokens;
    const size_t  nbytes_q8_1 = (size_t) total_elems * sizeof(block_q8_1) / QK8_1;
    if (nbytes_q8_1 > ctx.Q8_1_CACHE_SLOT_BYTES) {
        return false;
    }

    const uintptr_t out_lo = (uintptr_t) dst->data;
    const uintptr_t out_hi = out_lo + ggml_nbytes(dst);
    const ggml_tensor * consumer_src1 = nullptr;
    const int scan_end = (i + 64 < cgraph->n_nodes) ? (i + 64) : cgraph->n_nodes;
    for (int k = i + 1; k < scan_end; ++k) {
        const ggml_tensor * cand = cgraph->nodes[k];
        if (cand->op == GGML_OP_MUL_MAT || cand->op == GGML_OP_MUL_MAT_ID) {
            const ggml_type wt = cand->src[0]->type;
            if (ggml_is_quantized(wt) &&
                    !(nv_is_130(cc) && (wt == GGML_TYPE_NVFP4 || wt == GGML_TYPE_MXFP4 || wt == GGML_TYPE_FQ4_256))) {
                const ggml_tensor * s1 = cand->src[1];
                if (s1->type == GGML_TYPE_F32 && s1->data == dst->data && ggml_is_contiguous(s1) &&
                        ggml_nelements(s1) == total_elems && (s1->ne[0] % MATRIX_ROW_PADDING) == 0) {
                    const int64_t batch = (cand->op == GGML_OP_MUL_MAT_ID) ? cand->ne[2] : s1->ne[1];
                    if (batch <= nv_thresh::q_mmvq_max_batch) {
                        consumer_src1 = s1;
                        break;
                    }
                }
            }
        }
        if (cand->op != GGML_OP_NONE && cand->op != GGML_OP_RESHAPE && cand->op != GGML_OP_VIEW &&
                cand->op != GGML_OP_PERMUTE && cand->op != GGML_OP_TRANSPOSE && cand->data != nullptr) {
            const uintptr_t clo = (uintptr_t) cand->data;
            const uintptr_t chi = clo + ggml_nbytes(cand);
            if (clo < out_hi && out_lo < chi) {
                break;
            }
        }
    }
    if (consumer_src1 == nullptr) {
        return false;
    }

    ctx.q8_1_cache_invalidate_tensor(dst);

    int lru = 0;
    for (int s = 0; s < ctx.Q8_1_CACHE_SLOTS; ++s) {
        const auto & slot = ctx.q8_1_cache[s];
        if (slot.src_data == nullptr ||
                (ctx.q8_1_cache[lru].src_data != nullptr && slot.tick < ctx.q8_1_cache[lru].tick)) {
            lru = s;
        }
    }
    block_q8_1 * q8_out = reinterpret_cast<block_q8_1 *>(ctx.q8_1_cache_buf + (size_t) lru * ctx.Q8_1_CACHE_SLOT_BYTES);

    const float scale = ggml_get_op_params_f32(dst, 0);
    const bool  gated = ggml_get_op_params_i32(dst, 1) != 0;
    const dim3 grid((unsigned int) ((n_embd + 255) / 256), (unsigned int) n_tokens, 1);

    if (gated) {
        dsv4_hc_pre_q8_1_f32<true><<<grid, 256, 0, ctx.stream()>>>(
            (const float *) x->data, (const float *) weights->data, (float *) dst->data, q8_out,
            (int) n_embd, (int) hc,
            (int64_t) (x->nb[0] / sizeof(float)), (int64_t) (x->nb[1] / sizeof(float)), (int64_t) (x->nb[2] / sizeof(float)),
            (int64_t) (weights->nb[0] / sizeof(float)), (int64_t) (weights->nb[1] / sizeof(float)), (int64_t) (weights->nb[2] / sizeof(float)),
            scale);
    } else {
        dsv4_hc_pre_q8_1_f32<false><<<grid, 256, 0, ctx.stream()>>>(
            (const float *) x->data, (const float *) weights->data, (float *) dst->data, q8_out,
            (int) n_embd, (int) hc,
            (int64_t) (x->nb[0] / sizeof(float)), (int64_t) (x->nb[1] / sizeof(float)), (int64_t) (x->nb[2] / sizeof(float)),
            (int64_t) (weights->nb[0] / sizeof(float)), (int64_t) (weights->nb[1] / sizeof(float)), (int64_t) (weights->nb[2] / sizeof(float)),
            scale);
    }

    auto & slot     = ctx.q8_1_cache[lru];
    slot.src_data   = consumer_src1->data;
    slot.src_nbytes = ggml_nbytes(dst);
    slot.src_type   = GGML_TYPE_F32;
    slot.ne10       = consumer_src1->ne[0];
    slot.n_rows     = consumer_src1->ne[1] * consumer_src1->ne[2] * consumer_src1->ne[3];
    slot.tick       = ++ctx.q8_1_cache_tick;
    return true;
}

static __global__ void scale_silu_q8_1_f32(
        const float * x,
        float       * scale_dst,
        float       * silu_dst,
        block_q8_1  * __restrict__ y_q8,
        const int scale_ncols4,
        const int silu_ncols4,
        const int ncols_padded_4,
        const float scale,
        const float bias) {
    const int row  = blockIdx.y;
    const int col4 = blockIdx.x * blockDim.x + threadIdx.x;

    float4 sv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (col4 < scale_ncols4) {
        const float4 v = reinterpret_cast<const float4 *>(x)[int64_t(row) * scale_ncols4 + col4];
        sv = make_float4(
            scale * v.x + bias,
            scale * v.y + bias,
            scale * v.z + bias,
            scale * v.w + bias);
        reinterpret_cast<float4 *>(scale_dst)[int64_t(row) * scale_ncols4 + col4] = sv;
    }
    if (col4 >= ncols_padded_4) {
        return;
    }

    const int lane_g = col4 & 7;
    const int ib     = row * (ncols_padded_4 >> 3) + (col4 >> 3);
    if (col4 >= silu_ncols4) {
        reinterpret_cast<uint32_t *>(y_q8[ib].qs)[lane_g] = 0u;
        if (lane_g == 0) {
            y_q8[ib].ds = make_half2(0.0f, 0.0f);
        }
        return;
    }

    const float4 r = make_float4(
        ggml_cuda_op_silu_single(sv.x),
        ggml_cuda_op_silu_single(sv.y),
        ggml_cuda_op_silu_single(sv.z),
        ggml_cuda_op_silu_single(sv.w));
    reinterpret_cast<float4 *>(silu_dst)[int64_t(row) * silu_ncols4 + col4] = r;

    float amax = fmaxf(fmaxf(fabsf(r.x), fabsf(r.y)), fmaxf(fabsf(r.z), fabsf(r.w)));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));

    const float  d  = amax / 127.0f;
    const int8_t q0 = (amax == 0.0f) ? 0 : (int8_t) roundf(r.x / d);
    const int8_t q1 = (amax == 0.0f) ? 0 : (int8_t) roundf(r.y / d);
    const int8_t q2 = (amax == 0.0f) ? 0 : (int8_t) roundf(r.z / d);
    const int8_t q3 = (amax == 0.0f) ? 0 : (int8_t) roundf(r.w / d);

    int sum = (int) q0 + (int) q1 + (int) q2 + (int) q3;
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
    sum += __shfl_xor_sync(0xffffffffu, sum, 2);
    sum += __shfl_xor_sync(0xffffffffu, sum, 4);

    const uint32_t q4 =
        ((uint32_t) (uint8_t) q0) |
        (((uint32_t) (uint8_t) q1) << 8) |
        (((uint32_t) (uint8_t) q2) << 16) |
        (((uint32_t) (uint8_t) q3) << 24);

    reinterpret_cast<uint32_t *>(y_q8[ib].qs)[lane_g] = q4;
    if (lane_g == 0) {
        y_q8[ib].ds = make_half2(d, d * sum);
    }
}

int ggml_cuda_try_scale_silu_fused_q8_1(ggml_backend_cuda_context & ctx,
                                        const ggml_cgraph *         cgraph,
                                        int                         i) {
    if (!nv_opt_q()) {
        return 0;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!nv_is_130(cc)) {
        return 0;
    }
    if (ctx.q8_1_cache_buf == nullptr || ctx.curr_stream_no != 0 || i + 1 >= cgraph->n_nodes) {
        return 0;
    }

    const ggml_tensor * scale_node = cgraph->nodes[i];
    if (scale_node->op != GGML_OP_SCALE || scale_node->type != GGML_TYPE_F32) {
        return 0;
    }
    const ggml_tensor * scale_src = scale_node->src[0];
    if (scale_src == nullptr || scale_src->type != GGML_TYPE_F32) {
        return 0;
    }
    if (!ggml_is_contiguous(scale_src) || !ggml_is_contiguous(scale_node)) {
        return 0;
    }
    if (scale_node->ne[2] != 1 || scale_node->ne[3] != 1 || scale_node->ne[1] > nv_thresh::q_mmvq_max_batch) {
        return 0;
    }
    if ((scale_node->ne[0] & 3) != 0) {
        return 0;
    }
    if ((((uintptr_t) scale_src->data | (uintptr_t) scale_node->data) & 15) != 0) {
        return 0;
    }

    int silu_idx = -1;
    const int max_walk = (i + 4 < cgraph->n_nodes) ? (i + 4) : cgraph->n_nodes;
    for (int k = i + 1; k < max_walk; ++k) {
        const ggml_tensor * cand = cgraph->nodes[k];
        if (cand->op == GGML_OP_VIEW && cand->view_src == scale_node) {
            continue;
        }
        if (cand->op == GGML_OP_UNARY && ggml_get_unary_op(cand) == GGML_UNARY_OP_SILU) {
            silu_idx = k;
        }
        break;
    }
    if (silu_idx < 0 || silu_idx + 1 >= cgraph->n_nodes) {
        return 0;
    }

    const ggml_tensor * silu_node = cgraph->nodes[silu_idx];
    const ggml_tensor * silu_in   = silu_node->src[0];
    if (silu_node->type != GGML_TYPE_F32 || silu_in->type != GGML_TYPE_F32 || !ggml_is_contiguous(silu_node)) {
        return 0;
    }
    if (((uintptr_t) silu_node->data & 15) != 0 || silu_node->data == scale_node->data) {
        return 0;
    }
    // silu_in must be scale_node itself or a zero-offset contiguous prefix VIEW of scale_node.
    if (silu_in != scale_node) {
        if (silu_in->op != GGML_OP_VIEW || silu_in->view_src != scale_node ||
                silu_in->data != scale_node->data || silu_in->nb[0] != sizeof(float) ||
                silu_in->nb[1] != scale_node->nb[1] || silu_in->ne[1] != scale_node->ne[1] ||
                silu_in->ne[2] != 1 || silu_in->ne[3] != 1 || silu_in->ne[0] > scale_node->ne[0]) {
            return 0;
        }
    }
    const int64_t silu_ncols = silu_node->ne[0];
    const int64_t nrows      = silu_node->ne[1];
    if (silu_ncols <= 0 || (silu_ncols % QK8_1) != 0) {
        return 0;
    }

    const int64_t total_elems = silu_ncols * nrows;
    const uintptr_t out_lo    = (uintptr_t) silu_node->data;
    const uintptr_t out_hi    = out_lo + ggml_nbytes(silu_node);
    const ggml_tensor * consumer_src1 = nullptr;
    const int scan_end = (silu_idx + 12 < cgraph->n_nodes) ? (silu_idx + 12) : cgraph->n_nodes;
    for (int k = silu_idx + 1; k < scan_end; ++k) {
        const ggml_tensor * cand = cgraph->nodes[k];
        if (cand->op == GGML_OP_MUL_MAT || cand->op == GGML_OP_MUL_MAT_ID) {
            const ggml_type wt = cand->src[0]->type;
            if (ggml_is_quantized(wt) &&
                    !(nv_is_130(cc) && (wt == GGML_TYPE_NVFP4 || wt == GGML_TYPE_MXFP4 || wt == GGML_TYPE_FQ4_256))) {
                const ggml_tensor * s1 = cand->src[1];
                if (s1->type == GGML_TYPE_F32 && s1->data == silu_node->data && ggml_is_contiguous(s1) &&
                        ggml_nelements(s1) == total_elems && s1->ne[0] == silu_ncols) {
                    const int64_t batch = (cand->op == GGML_OP_MUL_MAT_ID) ? cand->ne[2] : s1->ne[1];
                    if (batch <= nv_thresh::q_mmvq_max_batch) {
                        consumer_src1 = s1;
                        break;
                    }
                }
            }
        }
        if (cand->op != GGML_OP_NONE && cand->op != GGML_OP_RESHAPE && cand->op != GGML_OP_VIEW &&
                cand->op != GGML_OP_PERMUTE && cand->op != GGML_OP_TRANSPOSE && cand->data != nullptr) {
            const uintptr_t clo = (uintptr_t) cand->data;
            const uintptr_t chi = clo + ggml_nbytes(cand);
            if (clo < out_hi && out_lo < chi) {
                break;
            }
        }
    }
    if (consumer_src1 == nullptr) {
        return 0;
    }

    const int64_t ne10_padded = GGML_PAD(silu_ncols, MATRIX_ROW_PADDING);
    const size_t  nbytes_q8_1 = (size_t) (nrows * ne10_padded) * sizeof(block_q8_1) / QK8_1;
    if (nbytes_q8_1 > ctx.Q8_1_CACHE_SLOT_BYTES) {
        return 0;
    }

    ctx.q8_1_cache_invalidate_tensor(scale_node);
    ctx.q8_1_cache_invalidate_tensor(silu_node);

    int lru = 0;
    for (int s = 0; s < ctx.Q8_1_CACHE_SLOTS; ++s) {
        const auto & slot = ctx.q8_1_cache[s];
        if (slot.src_data == nullptr ||
                (ctx.q8_1_cache[lru].src_data != nullptr && slot.tick < ctx.q8_1_cache[lru].tick)) {
            lru = s;
        }
    }
    block_q8_1 * q8_out = reinterpret_cast<block_q8_1 *>(ctx.q8_1_cache_buf + (size_t) lru * ctx.Q8_1_CACHE_SLOT_BYTES);

    float scale = 1.0f;
    float bias  = 0.0f;
    memcpy(&scale, (const float *) scale_node->op_params + 0, sizeof(float));
    memcpy(&bias,  (const float *) scale_node->op_params + 1, sizeof(float));

    const int scale_ncols4   = (int) (scale_node->ne[0] >> 2);
    const int silu_ncols4    = (int) (silu_ncols >> 2);
    const int ncols_padded_4 = (int) (ne10_padded >> 2);
    const int max_col4       = (scale_ncols4 > ncols_padded_4) ? scale_ncols4 : ncols_padded_4;
    const int tpb            = (max_col4 <= 128) ? 128 : 256;
    const dim3 grid((unsigned int) ((max_col4 + tpb - 1) / tpb), (unsigned int) nrows, 1);

    scale_silu_q8_1_f32<<<grid, tpb, 0, ctx.stream()>>>(
        (const float *) scale_src->data, (float *) scale_node->data, (float *) silu_node->data,
        q8_out, scale_ncols4, silu_ncols4, ncols_padded_4, scale, bias);

    auto & slot     = ctx.q8_1_cache[lru];
    slot.src_data   = consumer_src1->data;
    slot.src_nbytes = ggml_nbytes(silu_node);
    slot.src_type   = GGML_TYPE_F32;
    slot.ne10       = consumer_src1->ne[0];
    slot.n_rows     = consumer_src1->ne[1] * consumer_src1->ne[2] * consumer_src1->ne[3];
    slot.tick       = ++ctx.q8_1_cache_tick;
    return silu_idx - i;
}

static __device__ __forceinline__ float4 ar_add_f16_rt_vec4(const float4 va, const uint2 u) {
    const half2  d0 = __float22half2_rn(make_float2(fminf(fmaxf(va.x, -65504.0f), 65504.0f),
                                                    fminf(fmaxf(va.y, -65504.0f), 65504.0f)));
    const half2  d1 = __float22half2_rn(make_float2(fminf(fmaxf(va.z, -65504.0f), 65504.0f),
                                                    fminf(fmaxf(va.w, -65504.0f), 65504.0f)));
    const float2 f0 = __half22float2(d0);
    const float2 f1 = __half22float2(d1);
    const float2 p0 = __half22float2(*reinterpret_cast<const half2 *>(&u.x));
    const float2 p1 = __half22float2(*reinterpret_cast<const half2 *>(&u.y));
    return make_float4(f0.x + p0.x, f0.y + p0.y, f1.x + p1.x, f1.y + p1.y);
}

template <int block_size, bool PACK_FP4, bool COL_SCALE = false, bool WRITE_Q8 = true>
static __global__ void add_rms_norm_mul_pack_f32(
        const float * a,
        const float * b,
        const float * __restrict__ mul,
        float       * add_dst,
        float       * mul_dst,
        void        * __restrict__ pack_q,
        float       * __restrict__ pack_d,
        const int ncols,
        const int mul_ne1,
        const float eps,
        const half  * __restrict__ peer = nullptr,
        float       *              loc_wb = nullptr,
        half        * __restrict__ peer_clr = nullptr,
        const bool                 peer_lamport = false) {
    const int row    = blockIdx.x;
    const int tid    = threadIdx.x;
    const int ncols4 = ncols >> 2;
    const float4 * a4    = reinterpret_cast<const float4 *>(a       + int64_t(row) * ncols);
    const float4 * b4    = reinterpret_cast<const float4 *>(b       + int64_t(row) * ncols);
    const uint2  * p4    = peer     ? (reinterpret_cast<const uint2 *>(peer     + int64_t(row) * ncols)) : nullptr;
    uint2        * clr4  = peer_clr ? (reinterpret_cast<uint2 *>      (peer_clr + int64_t(row) * ncols)) : nullptr;
    float4       * wb4   = loc_wb   ? (reinterpret_cast<float4 *>     (loc_wb   + int64_t(row) * ncols)) : nullptr;
    float4       * add4  = reinterpret_cast<float4 *>      (add_dst + int64_t(row) * ncols);
    const float4 * m4    = reinterpret_cast<const float4 *>(mul     + int64_t(mul_ne1 > 1 ? row : 0) * ncols);
    float4       * dst4  = reinterpret_cast<float4 *>      (mul_dst + int64_t(row) * ncols);

    extern __shared__ float s_sum[];
    float tmp = 0.0f;
    float col_amax = 0.0f;
    for (int i = tid; i < ncols4; i += block_size) {
        float4 va = a4[i];
        if (p4 != nullptr) {
            const uint2 pu = peer_lamport ? nv130_ar_lamport_load_u2(&p4[i]) : p4[i];
            if (clr4 != nullptr) {
                clr4[i] = make_uint2(0x80008000u, 0x80008000u);
            }
            va = ar_add_f16_rt_vec4(va, pu);
            if (wb4 != nullptr) {
                wb4[i] = va;
            }
        }
        const float4 vb = b4[i];
        const float4 s  = make_float4(va.x + vb.x, va.y + vb.y, va.z + vb.z, va.w + vb.w);
        add4[i] = s;
        tmp += s.x * s.x + s.y * s.y + s.z * s.z + s.w * s.w;
        if constexpr (PACK_FP4 && COL_SCALE) {
            const float4 m = m4[i];
            col_amax = fmaxf(col_amax, fmaxf(fmaxf(fabsf(s.x * m.x), fabsf(s.y * m.y)),
                                             fmaxf(fabsf(s.z * m.z), fabsf(s.w * m.w))));
        }
    }
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
    const float scale = rsqrtf(tmp / ncols + eps);

    if constexpr (PACK_FP4) {
#if NV130
        const int n_sub = ncols >> 4;
        uint2 * yq_u2 = reinterpret_cast<uint2 *>(pack_q) + int64_t(row) * n_sub * 4;
        float * yd_r  = pack_d + int64_t(row) * n_sub;
        const int g    = tid & 3;
        const int slot = (g == 1) ? 2 : ((g == 2) ? 1 : g);

        float inv_col = 0.0f;
        if constexpr (COL_SCALE) {
            col_amax = block_reduce<block_reduce_method::MAX, block_size>(col_amax, s_sum);
            const float final_amax = scale * col_amax;
            inv_col = (final_amax > 0.0f) ? (8192.0f / final_amax) : 0.0f;
            if (tid == 0) {
                yd_r[0] = final_amax * 2.0f;
            }
        }

        for (int i = tid; i < ncols4; i += block_size) {
            const float4 v = add4[i];
            const float4 m = m4[i];
            const float4 r = make_float4(scale * v.x * m.x, scale * v.y * m.y, scale * v.z * m.z, scale * v.w * m.w);
            dst4[i] = r;

            float inv_y;
            if constexpr (COL_SCALE) {
                inv_y = inv_col;
            } else {
                float amax = fmaxf(fmaxf(fabsf(r.x), fabsf(r.y)), fmaxf(fabsf(r.z), fabsf(r.w)));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                inv_y = (amax > 0.0f) ? (8192.0f / amax) : 0.0f;
                if (g == 0) {
                    yd_r[i >> 2] = amax * 2.0f;
                }
            }
            half2 h[2];
            h[0] = __float22half2_rn(make_float2(r.x * inv_y, r.z * inv_y));
            h[1] = __float22half2_rn(make_float2(r.y * inv_y, r.w * inv_y));

            const int sub = i >> 2;
            yq_u2[sub * 4 + slot] = *reinterpret_cast<const uint2 *>(h);
        }
#else
        GGML_UNUSED_VARS(pack_q, pack_d);
#endif
    } else if constexpr (WRITE_Q8) {
        block_q8_1 * yr = reinterpret_cast<block_q8_1 *>(pack_q) + int64_t(row) * (ncols >> 5);
        const int g = tid & 7;
        for (int i = tid; i < ncols4; i += block_size) {
            const float4 v = add4[i];
            const float4 m = m4[i];
            const float4 r = make_float4(scale * v.x * m.x, scale * v.y * m.y, scale * v.z * m.z, scale * v.w * m.w);
            dst4[i] = r;

            float amax = fmaxf(fmaxf(fabsf(r.x), fabsf(r.y)), fmaxf(fabsf(r.z), fabsf(r.w)));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));

            const float  d  = amax / 127.0f;
            const int8_t q0 = (amax == 0.0f) ? 0 : (int8_t) roundf(r.x / d);
            const int8_t q1 = (amax == 0.0f) ? 0 : (int8_t) roundf(r.y / d);
            const int8_t q2 = (amax == 0.0f) ? 0 : (int8_t) roundf(r.z / d);
            const int8_t q3 = (amax == 0.0f) ? 0 : (int8_t) roundf(r.w / d);

            int sum = (int) q0 + (int) q1 + (int) q2 + (int) q3;
            sum += __shfl_xor_sync(0xffffffffu, sum, 1);
            sum += __shfl_xor_sync(0xffffffffu, sum, 2);
            sum += __shfl_xor_sync(0xffffffffu, sum, 4);

            const uint32_t q4 =
                ((uint32_t) (uint8_t) q0) |
                (((uint32_t) (uint8_t) q1) << 8) |
                (((uint32_t) (uint8_t) q2) << 16) |
                (((uint32_t) (uint8_t) q3) << 24);

            const int ib = i >> 3;
            reinterpret_cast<uint32_t *>(yr[ib].qs)[g] = q4;
            if (g == 0) {
                yr[ib].ds = make_half2(d, d * sum);
            }
        }
    } else {
        for (int i = tid; i < ncols4; i += block_size) {
            const float4 v = add4[i];
            const float4 m = m4[i];
            dst4[i] = make_float4(scale * v.x * m.x, scale * v.y * m.y, scale * v.z * m.z, scale * v.w * m.w);
        }
    }
}

static bool ar_tensor_is_single_use(const ggml_cgraph * cgraph, const ggml_tensor * t) {
    if (t == nullptr || (t->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
            cgraph->use_counts == nullptr || cgraph->visited_hash_set.size == 0) {
        return false;
    }
    const size_t pos = ggml_hash_find(&cgraph->visited_hash_set, t);
    return pos != GGML_HASHSET_FULL &&
           ggml_bitset_get(cgraph->visited_hash_set.used, pos) &&
           cgraph->use_counts[pos] == 1;
}

// Multi-CTA ADD + RMS_NORM + MUL + (NVFP4 | Q8_1 | F32) with optional deferred AR fold.
// Grid: (G=8, nrows), BS=256, c4=(ncols/4)/8 <= 256 (R=1 for ncols <= 8192). Disjoint columns per CTA
// support in-place add_dst/mul_dst aliasing cleanly; monotonic counter needs no memset.
template <bool PACK_FP4, bool WRITE_Q8>
__launch_bounds__(256, 4)
static __global__ void add_rms_norm_mul_mcta_f32(
        const float * a,
        const half  * __restrict__ peer,
        const float * b,
        const float * __restrict__ mul,
        float       * add_dst,
        float       * loc_wb,
        float       * mul_dst,
        void        * __restrict__ pack_q,
        float       * __restrict__ pack_d,
        float       * __restrict__ part,
        unsigned    * __restrict__ cnt,
        const int ncols,
        const int mul_ne1,
        const float eps,
        half        * __restrict__ peer_clr = nullptr,
        const bool                 peer_lamport = false) {
#if NV130
    const int G      = gridDim.x;
    const int gx     = blockIdx.x;
    const int row    = blockIdx.y;
    const int tid    = threadIdx.x;
    const int ncols4 = ncols >> 2;
    const int c4     = ncols4 / G;
    const int64_t b4 = int64_t(row) * ncols4 + int64_t(gx) * c4;

    const float4 * a4   = reinterpret_cast<const float4 *>(a) + b4;
    const float4 * b4p  = reinterpret_cast<const float4 *>(b) + b4;
    const uint2  * p4   = peer     ? (reinterpret_cast<const uint2 *>(peer)     + b4) : nullptr;
    uint2        * clr4 = peer_clr ? (reinterpret_cast<uint2 *>      (peer_clr) + b4) : nullptr;
    float4       * wb4  = loc_wb   ? (reinterpret_cast<float4 *>     (loc_wb)   + b4) : nullptr;
    float4       * add4 = reinterpret_cast<float4 *>(add_dst) + b4;
    const float4 * m4   = reinterpret_cast<const float4 *>(mul + int64_t(mul_ne1 > 1 ? row : 0) * ncols) + int64_t(gx) * c4;
    float4       * dst4 = reinterpret_cast<float4 *>(mul_dst) + b4;

    const bool ok = tid < c4;
    float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float ss = 0.0f;
    if (ok) {
        float4 va = a4[tid];
        if (p4 != nullptr) {
            const uint2 pu = peer_lamport ? nv130_ar_lamport_load_u2(&p4[tid]) : p4[tid];
            if (clr4 != nullptr) {
                clr4[tid] = make_uint2(0x80008000u, 0x80008000u);
            }
            va = ar_add_f16_rt_vec4(va, pu);
            if (wb4 != nullptr) {
                wb4[tid] = va;
            }
        }
        const float4 vb = b4p[tid];
        s = make_float4(va.x + vb.x, va.y + vb.y, va.z + vb.z, va.w + vb.w);
        add4[tid] = s;
        ss = s.x * s.x + s.y * s.y + s.z * s.z + s.w * s.w;
    }

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        ss += __shfl_xor_sync(0xffffffffu, ss, o);
    }
    __shared__ float sw[8];
    __shared__ float s_scale;
    if ((tid & 31) == 0) {
        sw[tid >> 5] = ss;
    }
    __syncthreads();
    if (tid == 0) {
        part[row * G + gx] = ((sw[0] + sw[1]) + (sw[2] + sw[3])) + ((sw[4] + sw[5]) + (sw[6] + sw[7]));
        __threadfence();
        const unsigned old    = atomicAdd(&cnt[row], 1u);
        const unsigned target = (old / (unsigned) G + 1u) * (unsigned) G;
        while ((int) (*(volatile unsigned *) &cnt[row] - target) < 0) { }
        __threadfence();
        float tot = 0.0f;
        for (int k = 0; k < G; ++k) {
            tot += *(volatile float *) &part[row * G + k];
        }
        s_scale = rsqrtf(tot / (float) ncols + eps);
    }
    __syncthreads();
    const float sc = s_scale;

    const float4 m  = ok ? m4[tid] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float4 rr = make_float4(sc * s.x * m.x, sc * s.y * m.y, sc * s.z * m.z, sc * s.w * m.w);
    if (ok) {
        dst4[tid] = rr;
    }

    if constexpr (PACK_FP4) {
        const int g    = tid & 3;
        const int slot = (g == 1) ? 2 : ((g == 2) ? 1 : g);
        float amax = fmaxf(fmaxf(fabsf(rr.x), fabsf(rr.y)), fmaxf(fabsf(rr.z), fabsf(rr.w)));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        const float inv_y = (amax > 0.0f) ? (8192.0f / amax) : 0.0f;
        if (ok) {
            half2 h[2];
            h[0] = __float22half2_rn(make_float2(rr.x * inv_y, rr.z * inv_y));
            h[1] = __float22half2_rn(make_float2(rr.y * inv_y, rr.w * inv_y));
            const int64_t sub = (b4 + tid) >> 2;
            reinterpret_cast<uint2 *>(pack_q)[sub * 4 + slot] = *reinterpret_cast<const uint2 *>(h);
            if (g == 0) {
                pack_d[sub] = amax * 2.0f;
            }
        }
    } else if constexpr (WRITE_Q8) {
        const int g = tid & 7;
        float amax = fmaxf(fmaxf(fabsf(rr.x), fabsf(rr.y)), fmaxf(fabsf(rr.z), fabsf(rr.w)));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        const float  d  = amax * (1.0f / 127.0f);
        const float  id = (amax == 0.0f) ? 0.0f : __fdividef(127.0f, amax);
        const int8_t q0 = (int8_t) roundf(rr.x * id);
        const int8_t q1 = (int8_t) roundf(rr.y * id);
        const int8_t q2 = (int8_t) roundf(rr.z * id);
        const int8_t q3 = (int8_t) roundf(rr.w * id);
        int qs = (int) q0 + (int) q1 + (int) q2 + (int) q3;
        qs += __shfl_xor_sync(0xffffffffu, qs, 1);
        qs += __shfl_xor_sync(0xffffffffu, qs, 2);
        qs += __shfl_xor_sync(0xffffffffu, qs, 4);
        if (ok) {
            block_q8_1 * yq = reinterpret_cast<block_q8_1 *>(pack_q);
            const int64_t ib = (b4 + tid) >> 3;
            reinterpret_cast<uint32_t *>(yq[ib].qs)[g] =
                ((uint32_t) (uint8_t) q0) |
                (((uint32_t) (uint8_t) q1) << 8) |
                (((uint32_t) (uint8_t) q2) << 16) |
                (((uint32_t) (uint8_t) q3) << 24);
            if (g == 0) {
                yq[ib].ds = make_half2(d, d * qs);
            }
        }
    }
#else
    GGML_UNUSED_VARS(a, peer, b, mul, add_dst, loc_wb, mul_dst, pack_q, pack_d, part, cnt, ncols, mul_ne1, eps);
#endif
}

bool ggml_cuda_try_add_rms_norm_fused_pack(ggml_backend_cuda_context & ctx,
                                           const ggml_cgraph *         cgraph,
                                           int                         i,
                                           bool                        require_ar) {
    if (!nv_opt_norm() || ctx.curr_stream_no != 0 || i + 2 >= cgraph->n_nodes) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!nv_is_130(cc)) {
        return false;
    }

    const ggml_tensor * add_node = cgraph->nodes[i];
    const ggml_tensor * rms_node = cgraph->nodes[i + 1];
    const ggml_tensor * mul_node = cgraph->nodes[i + 2];
    if (add_node->op != GGML_OP_ADD || rms_node->op != GGML_OP_RMS_NORM || mul_node->op != GGML_OP_MUL) {
        return false;
    }
    if (rms_node->src[0] != add_node) {
        return false;
    }
    if (mul_node->src[0] != rms_node && mul_node->src[1] != rms_node) {
        return false;
    }
    const ggml_tensor * a = add_node->src[0];
    const ggml_tensor * b = add_node->src[1];
    const ggml_tensor * w = (mul_node->src[0] == rms_node) ? mul_node->src[1] : mul_node->src[0];

    if (a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 || add_node->type != GGML_TYPE_F32 ||
            w->type != GGML_TYPE_F32 || mul_node->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(a) || !ggml_is_contiguous(b) || !ggml_is_contiguous(add_node) ||
            !ggml_is_contiguous(w) || !ggml_is_contiguous(mul_node)) {
        return false;
    }
    if (!ggml_are_same_shape(a, b) || !ggml_are_same_shape(a, add_node) || !ggml_are_same_shape(a, mul_node)) {
        return false;
    }
    if (add_node->ne[2] != 1 || add_node->ne[3] != 1 || add_node->ne[1] > 8) {
        return false;
    }
    if (w->ne[0] != add_node->ne[0] || w->ne[2] != 1 || w->ne[3] != 1 ||
            (w->ne[1] != 1 && w->ne[1] != add_node->ne[1])) {
        return false;
    }
    if (add_node->data == mul_node->data) {
        return false;
    }
    const uintptr_t align_mask = (uintptr_t) a->data | (uintptr_t) b->data |
                                 (uintptr_t) add_node->data | (uintptr_t) w->data | (uintptr_t) mul_node->data;
    if ((align_mask & 15) != 0) {
        return false;
    }

    const int64_t ncols       = add_node->ne[0];
    const int64_t nrows       = add_node->ne[1];
    const int64_t total_elems = ncols * nrows;

    const half * ar_peer    = nullptr;
    half       * ar_clr     = nullptr;
    bool         ar_lamport = false;
    float      * ar_wb      = nullptr;
    if (ctx.ar_pending.slot >= 0 && !ctx.ar_pending.consumed && ctx.ar_pending.ne == total_elems) {
        if (b->data == ctx.ar_pending.loc && a->data != ctx.ar_pending.loc) {
            std::swap(a, b);
        }
        if (a->data == ctx.ar_pending.loc && b->data != ctx.ar_pending.loc &&
                (((uintptr_t) ctx.ar_pending.peer) & 7) == 0) {
            ar_peer    = ctx.ar_pending.peer;
            ar_clr     = ctx.ar_pending.clr_peer;
            ar_lamport = ctx.ar_pending.lamport;
            const bool single_use = ar_tensor_is_single_use(cgraph, a);
            if (!single_use && a->data != add_node->data && a->data != mul_node->data) {
                ar_wb = (float *) a->data;
            }
        }
    }
    if (require_ar && ar_peer == nullptr) {
        return false;
    }

    // Multi-CTA G=8, BS=256 on NV130 (disjoint columns per CTA -> safe even with in-place add_dst/mul_dst).
    int mcta_g = 0;
    if (nv_is_130(cc) && ctx.mcta_cnt != nullptr && ctx.mcta_part != nullptr &&
            (ncols & 3) == 0 && nrows <= 4) {
        const int ncols4 = (int) (ncols >> 2);
        const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
        if ((ncols4 % 64) == 0 && (ncols4 / 8) <= 256 &&
                nrows * 8 <= nsm * 2 && nrows * 8 <= ggml_backend_cuda_context::MCTA_PART_FLOATS) {
            mcta_g = 8;
        }
    }

    const uintptr_t out_lo    = (uintptr_t) mul_node->data;
    const uintptr_t out_hi    = out_lo + ggml_nbytes(mul_node);

    // 1. Try NVFP4 pack consumer first on NV130.
    const ggml_tensor * fp4_consumer = nullptr;
    if (nv_is_130(cc) && nv_opt_fp4() && ctx.fp4_yq_scratch != nullptr && (ncols & 15) == 0 &&
            (size_t) nrows * (size_t) (ncols >> 4) <= ggml_backend_cuda_context::FP4_SCRATCH_MAX_SUB) {
        const int scan_end = (i + 49 < cgraph->n_nodes) ? (i + 49) : cgraph->n_nodes;
        for (int k = i + 3; k < scan_end; ++k) {
            const ggml_tensor * cand = cgraph->nodes[k];
            if (cand->op == GGML_OP_RMS_NORM) {
                break;
            }
            if (cand->op == GGML_OP_MUL_MAT && cand->src[0]->type == GGML_TYPE_NVFP4) {
                const ggml_tensor * s1 = cand->src[1];
                if (s1->type == GGML_TYPE_F32 && s1->data == mul_node->data && ggml_is_contiguous(s1) &&
                        ggml_nelements(s1) == total_elems && s1->ne[0] == ncols && s1->ne[1] == nrows) {
                    fp4_consumer = s1;
                    break;
                }
            }
            if (cand->op != GGML_OP_NONE && cand->op != GGML_OP_RESHAPE && cand->op != GGML_OP_VIEW &&
                    cand->op != GGML_OP_PERMUTE && cand->op != GGML_OP_TRANSPOSE && cand->data != nullptr) {
                const uintptr_t clo = (uintptr_t) cand->data;
                const uintptr_t chi = clo + ggml_nbytes(cand);
                if (clo < out_hi && out_lo < chi) {
                    break;
                }
            }
        }
    }

    float eps = 0.0f;
    memcpy(&eps, rms_node->op_params, sizeof(float));
    const int block_size = (ncols >= 2048) ? 1024 : 256;
    const size_t shmem   = (block_size / WARP_SIZE) * sizeof(float);
    const dim3 grid((unsigned int) nrows, 1, 1);

    if (fp4_consumer != nullptr) {
        ctx.q8_1_cache_invalidate_tensor(add_node);
        ctx.q8_1_cache_invalidate_tensor(rms_node);
        ctx.q8_1_cache_invalidate_tensor(mul_node);
        const bool col_scale = nrows >= 2 && nrows <= 8;
        if (!col_scale && mcta_g > 0) {
            const dim3 mgrid((unsigned int) mcta_g, (unsigned int) nrows, 1);
            add_rms_norm_mul_mcta_f32<true, false><<<mgrid, 256, 0, ctx.stream()>>>(
                (const float *) a->data, ar_peer, (const float *) b->data, (const float *) w->data,
                (float *) add_node->data, ar_wb, (float *) mul_node->data,
                ctx.fp4_yq_scratch, ctx.fp4_yd_scratch, ctx.mcta_part, ctx.mcta_cnt,
                (int) ncols, (int) w->ne[1], eps, ar_clr, ar_lamport);
        } else if (block_size == 1024) {
            if (col_scale) {
                add_rms_norm_mul_pack_f32<1024, true, true><<<grid, 1024, shmem, ctx.stream()>>>(
                    (const float *) a->data, (const float *) b->data, (const float *) w->data,
                    (float *) add_node->data, (float *) mul_node->data,
                    ctx.fp4_yq_scratch, ctx.fp4_yd_scratch, (int) ncols, (int) w->ne[1], eps, ar_peer, ar_wb, ar_clr, ar_lamport);
            } else {
                add_rms_norm_mul_pack_f32<1024, true, false><<<grid, 1024, shmem, ctx.stream()>>>(
                    (const float *) a->data, (const float *) b->data, (const float *) w->data,
                    (float *) add_node->data, (float *) mul_node->data,
                    ctx.fp4_yq_scratch, ctx.fp4_yd_scratch, (int) ncols, (int) w->ne[1], eps, ar_peer, ar_wb, ar_clr, ar_lamport);
            }
        } else {
            if (col_scale) {
                add_rms_norm_mul_pack_f32<256, true, true><<<grid, 256, shmem, ctx.stream()>>>(
                    (const float *) a->data, (const float *) b->data, (const float *) w->data,
                    (float *) add_node->data, (float *) mul_node->data,
                    ctx.fp4_yq_scratch, ctx.fp4_yd_scratch, (int) ncols, (int) w->ne[1], eps, ar_peer, ar_wb, ar_clr, ar_lamport);
            } else {
                add_rms_norm_mul_pack_f32<256, true, false><<<grid, 256, shmem, ctx.stream()>>>(
                    (const float *) a->data, (const float *) b->data, (const float *) w->data,
                    (float *) add_node->data, (float *) mul_node->data,
                    ctx.fp4_yq_scratch, ctx.fp4_yd_scratch, (int) ncols, (int) w->ne[1], eps, ar_peer, ar_wb, ar_clr, ar_lamport);
            }
        }
        ctx.fp4_packed_node = fp4_consumer;
        ctx.fp4_packed_data = fp4_consumer->data;
        ctx.fp4_packed_col_scaled = col_scale;
        if (ar_peer != nullptr) {
            ctx.ar_pending.consumed = true;
        }
        return true;
    }

    // 2. Otherwise try Q8_1 cache consumer (NV130).
    const ggml_tensor * q8_consumer = nullptr;
    if (nv_opt_q() && ctx.q8_1_cache_buf != nullptr && (ncols % MATRIX_ROW_PADDING) == 0 &&
            (size_t) total_elems * sizeof(block_q8_1) / QK8_1 <= ctx.Q8_1_CACHE_SLOT_BYTES) {
        const int scan_end = (i + 15 < cgraph->n_nodes) ? (i + 15) : cgraph->n_nodes;
        for (int k = i + 3; k < scan_end; ++k) {
            const ggml_tensor * cand = cgraph->nodes[k];
            if (cand->op == GGML_OP_RMS_NORM) {
                break;
            }
            if (cand->op == GGML_OP_MUL_MAT || cand->op == GGML_OP_MUL_MAT_ID) {
                const ggml_type wt = cand->src[0]->type;
                if (ggml_is_quantized(wt) &&
                        !(nv_is_130(cc) && (wt == GGML_TYPE_NVFP4 || wt == GGML_TYPE_MXFP4 || wt == GGML_TYPE_FQ4_256))) {
                    const ggml_tensor * s1 = cand->src[1];
                    if (s1->type == GGML_TYPE_F32 && s1->data == mul_node->data && ggml_is_contiguous(s1) &&
                            ggml_nelements(s1) == total_elems && (s1->ne[0] % MATRIX_ROW_PADDING) == 0) {
                        const int64_t batch = (cand->op == GGML_OP_MUL_MAT_ID) ? cand->ne[2] : s1->ne[1];
                        if (batch <= nv_thresh::q_mmvq_max_batch) {
                            q8_consumer = s1;
                            break;
                        }
                    }
                }
            }
        }
    }
    if (q8_consumer == nullptr) {
        // 3. No FP4/Q8_1 consumer (e.g. FP8/F16 consumer): still fuse ADD + RMS_NORM + MUL.
        if (nv_is_130(cc) && (ncols & 3) == 0 && ncols >= 256) {
            ctx.q8_1_cache_invalidate_tensor(add_node);
            ctx.q8_1_cache_invalidate_tensor(rms_node);
            ctx.q8_1_cache_invalidate_tensor(mul_node);
            if (mcta_g > 0) {
                const dim3 mgrid((unsigned int) mcta_g, (unsigned int) nrows, 1);
                add_rms_norm_mul_mcta_f32<false, false><<<mgrid, 256, 0, ctx.stream()>>>(
                    (const float *) a->data, ar_peer, (const float *) b->data, (const float *) w->data,
                    (float *) add_node->data, ar_wb, (float *) mul_node->data,
                    nullptr, nullptr, ctx.mcta_part, ctx.mcta_cnt,
                    (int) ncols, (int) w->ne[1], eps, ar_clr, ar_lamport);
            } else if (block_size == 1024) {
                add_rms_norm_mul_pack_f32<1024, false, false, false><<<grid, 1024, shmem, ctx.stream()>>>(
                    (const float *) a->data, (const float *) b->data, (const float *) w->data,
                    (float *) add_node->data, (float *) mul_node->data,
                    nullptr, nullptr, (int) ncols, (int) w->ne[1], eps, ar_peer, ar_wb, ar_clr, ar_lamport);
            } else {
                add_rms_norm_mul_pack_f32<256, false, false, false><<<grid, 256, shmem, ctx.stream()>>>(
                    (const float *) a->data, (const float *) b->data, (const float *) w->data,
                    (float *) add_node->data, (float *) mul_node->data,
                    nullptr, nullptr, (int) ncols, (int) w->ne[1], eps, ar_peer, ar_wb, ar_clr, ar_lamport);
            }
            if (ar_peer != nullptr) {
                ctx.ar_pending.consumed = true;
            }
            return true;
        }
        return false;
    }

    ctx.q8_1_cache_invalidate_tensor(add_node);
    ctx.q8_1_cache_invalidate_tensor(rms_node);
    ctx.q8_1_cache_invalidate_tensor(mul_node);

    int lru = 0;
    for (int s = 0; s < ctx.Q8_1_CACHE_SLOTS; ++s) {
        const auto & slot = ctx.q8_1_cache[s];
        if (slot.src_data == nullptr ||
                (ctx.q8_1_cache[lru].src_data != nullptr && slot.tick < ctx.q8_1_cache[lru].tick)) {
            lru = s;
        }
    }
    block_q8_1 * q8_out = reinterpret_cast<block_q8_1 *>(ctx.q8_1_cache_buf + (size_t) lru * ctx.Q8_1_CACHE_SLOT_BYTES);

    if (mcta_g > 0) {
        const dim3 mgrid((unsigned int) mcta_g, (unsigned int) nrows, 1);
        add_rms_norm_mul_mcta_f32<false, true><<<mgrid, 256, 0, ctx.stream()>>>(
            (const float *) a->data, ar_peer, (const float *) b->data, (const float *) w->data,
            (float *) add_node->data, ar_wb, (float *) mul_node->data,
            q8_out, nullptr, ctx.mcta_part, ctx.mcta_cnt,
            (int) ncols, (int) w->ne[1], eps, ar_clr, ar_lamport);
    } else if (block_size == 1024) {
        add_rms_norm_mul_pack_f32<1024, false><<<grid, 1024, shmem, ctx.stream()>>>(
            (const float *) a->data, (const float *) b->data, (const float *) w->data,
            (float *) add_node->data, (float *) mul_node->data,
            q8_out, nullptr, (int) ncols, (int) w->ne[1], eps, ar_peer, ar_wb, ar_clr, ar_lamport);
    } else {
        add_rms_norm_mul_pack_f32<256, false><<<grid, 256, shmem, ctx.stream()>>>(
            (const float *) a->data, (const float *) b->data, (const float *) w->data,
            (float *) add_node->data, (float *) mul_node->data,
            q8_out, nullptr, (int) ncols, (int) w->ne[1], eps, ar_peer, ar_wb, ar_clr, ar_lamport);
    }

    auto & slot     = ctx.q8_1_cache[lru];
    slot.src_data   = q8_consumer->data;
    slot.src_nbytes = ggml_nbytes(mul_node);
    slot.src_type   = GGML_TYPE_F32;
    slot.ne10       = q8_consumer->ne[0];
    slot.n_rows     = q8_consumer->ne[1] * q8_consumer->ne[2] * q8_consumer->ne[3];
    slot.tick       = ++ctx.q8_1_cache_tick;
    if (ar_peer != nullptr) {
        ctx.ar_pending.consumed = true;
    }
    return true;
}

// ---------------------------------------------------------------------------
// NV130: Fused deferred P2P AllReduce add + post-norm RMS_NORM -> MUL -> ADD
// (e.g. Muse-Glimmer / Gemma post-attention & post-FFN residual blocks).
// ---------------------------------------------------------------------------
static __global__ void ar_rms_norm_mul_add_mcta_f32(
        const float * a,
        const half  * __restrict__ peer,
        const float * __restrict__ mul,
        const float * res,
        float       * add_dst,
        float       * loc_wb,
        float       * __restrict__ part,
        unsigned    * __restrict__ cnt,
        const int ncols,
        const int mul_ne1,
        const float eps,
        half        * __restrict__ peer_clr,
        const bool                 peer_lamport) {
#if NV130
    const int G      = gridDim.x;
    const int gx     = blockIdx.x;
    const int row    = blockIdx.y;
    const int tid    = threadIdx.x;
    const int ncols4 = ncols >> 2;
    const int c4     = ncols4 / G;
    const int64_t b4 = int64_t(row) * ncols4 + int64_t(gx) * c4;

    const float4 * a4   = reinterpret_cast<const float4 *>(a) + b4;
    const uint2  * p4   = reinterpret_cast<const uint2 *>(peer) + b4;
    uint2        * clr4 = peer_clr ? (reinterpret_cast<uint2 *>(peer_clr) + b4) : nullptr;
    float4       * wb4  = loc_wb   ? (reinterpret_cast<float4 *>(loc_wb)  + b4) : nullptr;
    const float4 * m4   = reinterpret_cast<const float4 *>(mul + int64_t(mul_ne1 > 1 ? row : 0) * ncols) + int64_t(gx) * c4;
    const float4 * r4   = reinterpret_cast<const float4 *>(res) + b4;
    float4       * dst4 = reinterpret_cast<float4 *>(add_dst) + b4;

    const bool ok = tid < c4;
    float4 va = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float ss = 0.0f;
    if (ok) {
        const uint2 pu = peer_lamport ? nv130_ar_lamport_load_u2(&p4[tid]) : p4[tid];
        if (clr4 != nullptr) {
            clr4[tid] = make_uint2(0x80008000u, 0x80008000u);
        }
        va = ar_add_f16_rt_vec4(a4[tid], pu);
        if (wb4 != nullptr) {
            wb4[tid] = va;
        }
        ss = va.x * va.x + va.y * va.y + va.z * va.z + va.w * va.w;
    }

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        ss += __shfl_xor_sync(0xffffffffu, ss, o);
    }
    __shared__ float sw[8];
    __shared__ float s_scale;
    if ((tid & 31) == 0) {
        sw[tid >> 5] = ss;
    }
    __syncthreads();
    if (tid == 0) {
        part[row * G + gx] = ((sw[0] + sw[1]) + (sw[2] + sw[3])) + ((sw[4] + sw[5]) + (sw[6] + sw[7]));
        __threadfence();
        const unsigned old    = atomicAdd(&cnt[row], 1u);
        const unsigned target = (old / (unsigned) G + 1u) * (unsigned) G;
        while ((int) (*(volatile unsigned *) &cnt[row] - target) < 0) { }
        __threadfence();
        float tot = 0.0f;
        for (int k = 0; k < G; ++k) {
            tot += *(volatile float *) &part[row * G + k];
        }
        s_scale = rsqrtf(tot / (float) ncols + eps);
    }
    __syncthreads();
    if (ok) {
        const float sc = s_scale;
        const float4 m = m4[tid];
        const float4 r = r4[tid];
        dst4[tid] = make_float4(r.x + sc * va.x * m.x,
                                r.y + sc * va.y * m.y,
                                r.z + sc * va.z * m.z,
                                r.w + sc * va.w * m.w);
    }
#else
    GGML_UNUSED_VARS(a, peer, mul, res, add_dst, loc_wb, part, cnt, ncols, mul_ne1, eps, peer_clr, peer_lamport);
#endif
}

template <int block_size>
static __global__ void ar_rms_norm_mul_add_f32(
        const float * a,
        const half  * __restrict__ peer,
        const float * __restrict__ mul,
        const float * res,
        float       * add_dst,
        float       * loc_wb,
        const int ncols,
        const int mul_ne1,
        const float eps,
        half        * __restrict__ peer_clr,
        const bool                 peer_lamport) {
#if NV130
    const int row    = blockIdx.x;
    const int tid    = threadIdx.x;
    const int ncols4 = ncols >> 2;
    const int64_t b4 = int64_t(row) * ncols4;
    const float4 * a4   = reinterpret_cast<const float4 *>(a) + b4;
    const uint2  * p4   = reinterpret_cast<const uint2 *>(peer) + b4;
    uint2        * clr4 = peer_clr ? (reinterpret_cast<uint2 *>(peer_clr) + b4) : nullptr;
    float4       * wb4  = loc_wb   ? (reinterpret_cast<float4 *>(loc_wb)  + b4) : nullptr;
    const float4 * m4   = reinterpret_cast<const float4 *>(mul + int64_t(mul_ne1 > 1 ? row : 0) * ncols);
    const float4 * r4   = reinterpret_cast<const float4 *>(res) + b4;
    float4       * dst4 = reinterpret_cast<float4 *>(add_dst) + b4;

    extern __shared__ float s_sum[];
    float4 va0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 va1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float tmp = 0.0f;
    if (tid < ncols4) {
        const uint2 pu = peer_lamport ? nv130_ar_lamport_load_u2(&p4[tid]) : p4[tid];
        if (clr4 != nullptr) clr4[tid] = make_uint2(0x80008000u, 0x80008000u);
        va0 = ar_add_f16_rt_vec4(a4[tid], pu);
        if (wb4 != nullptr) wb4[tid] = va0;
        tmp += va0.x * va0.x + va0.y * va0.y + va0.z * va0.z + va0.w * va0.w;
    }
    const int i1 = tid + block_size;
    if (i1 < ncols4) {
        const uint2 pu = peer_lamport ? nv130_ar_lamport_load_u2(&p4[i1]) : p4[i1];
        if (clr4 != nullptr) clr4[i1] = make_uint2(0x80008000u, 0x80008000u);
        va1 = ar_add_f16_rt_vec4(a4[i1], pu);
        if (wb4 != nullptr) wb4[i1] = va1;
        tmp += va1.x * va1.x + va1.y * va1.y + va1.z * va1.z + va1.w * va1.w;
    }
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
    const float sc = rsqrtf(tmp / (float) ncols + eps);
    if (tid < ncols4) {
        const float4 m = m4[tid];
        const float4 r = r4[tid];
        dst4[tid] = make_float4(r.x + sc * va0.x * m.x, r.y + sc * va0.y * m.y,
                                r.z + sc * va0.z * m.z, r.w + sc * va0.w * m.w);
    }
    if (i1 < ncols4) {
        const float4 m = m4[i1];
        const float4 r = r4[i1];
        dst4[i1] = make_float4(r.x + sc * va1.x * m.x, r.y + sc * va1.y * m.y,
                               r.z + sc * va1.z * m.z, r.w + sc * va1.w * m.w);
    }
#else
    GGML_UNUSED_VARS(a, peer, mul, res, add_dst, loc_wb, ncols, mul_ne1, eps, peer_clr, peer_lamport);
#endif
}

// Multi-CTA (G=8, 4 warps/CTA) 5-op fused: deferred P2P AR add + post-norm RMS_NORM*w + residual ADD
// + pre-norm RMS_NORM*w_pre + FQ4_256 Y-pack (eliminates 103 norm launches & hidden DRAM roundtrips on Muse).
static __global__ void ar_post_add_pre_norm_fq4_pack_mcta_f32(
        const float * a,
        const half  * __restrict__ peer,
        const float * __restrict__ post_mul,
        const float * res,
        float       * add_dst,
        float       * loc_wb,
        const float * __restrict__ pre_mul,
        float       * mul_dst,
        uint4       * __restrict__ yh_out,
        float2      * __restrict__ yds_out,
        float       * __restrict__ part,
        unsigned    * __restrict__ cnt,
        const int ncols,
        const int post_mul_ne1,
        const float eps_post,
        const float eps_pre,
        half        * __restrict__ peer_clr,
        const bool                 peer_lamport) {
#if NV130
    constexpr int G = 8;
    const int gx    = blockIdx.x;
    const int row   = blockIdx.y;
    const int nrows = gridDim.y;
    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int n_blk = ncols >> 8;
    const int b0    = (gx * n_blk) / G;
    const int b1    = ((gx + 1) * n_blk) / G;
    const int blk   = b0 + wid;
    const bool ok   = (blk < b1);

    const int64_t row_off4 = int64_t(row) * (ncols >> 2);
    const float4 * a4     = reinterpret_cast<const float4 *>(a) + row_off4;
    const uint2  * p4     = reinterpret_cast<const uint2 *>(peer) + row_off4;
    uint2        * clr4   = peer_clr ? (reinterpret_cast<uint2 *>(peer_clr) + row_off4) : nullptr;
    float4       * wb4    = loc_wb   ? (reinterpret_cast<float4 *>(loc_wb)  + row_off4) : nullptr;
    const float4 * pm4    = reinterpret_cast<const float4 *>(post_mul + int64_t(post_mul_ne1 > 1 ? row : 0) * ncols);
    const float4 * r4     = reinterpret_cast<const float4 *>(res) + row_off4;
    float4       * adst4  = reinterpret_cast<float4 *>(add_dst) + row_off4;
    const float4 * nm4    = reinterpret_cast<const float4 *>(pre_mul);
    float4       * mdst4  = reinterpret_cast<float4 *>(mul_dst) + row_off4;

    const int idx4 = (blk << 6) + lane * 2;
    float4 va0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 va1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float ss = 0.0f;
    if (ok) {
        const uint2 pu0 = peer_lamport ? nv130_ar_lamport_load_u2(&p4[idx4 + 0]) : p4[idx4 + 0];
        const uint2 pu1 = peer_lamport ? nv130_ar_lamport_load_u2(&p4[idx4 + 1]) : p4[idx4 + 1];
        if (clr4 != nullptr) {
            clr4[idx4 + 0] = make_uint2(0x80008000u, 0x80008000u);
            clr4[idx4 + 1] = make_uint2(0x80008000u, 0x80008000u);
        }
        va0 = ar_add_f16_rt_vec4(a4[idx4 + 0], pu0);
        va1 = ar_add_f16_rt_vec4(a4[idx4 + 1], pu1);
        if (wb4 != nullptr) {
            wb4[idx4 + 0] = va0;
            wb4[idx4 + 1] = va1;
        }
        ss = (va0.x * va0.x + va0.y * va0.y + va0.z * va0.z + va0.w * va0.w)
           + (va1.x * va1.x + va1.y * va1.y + va1.z * va1.z + va1.w * va1.w);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        ss += __shfl_xor_sync(0xffffffffu, ss, o);
    }
    __shared__ float sw[4];
    __shared__ float s_scale;
    if (lane == 0) {
        sw[wid] = ss;
    }
    __syncthreads();
    if (tid == 0) {
        part[row * G + gx] = (sw[0] + sw[1]) + (sw[2] + sw[3]);
        __threadfence();
        const unsigned old    = atomicAdd(&cnt[row], 1u);
        const unsigned target = (old / (unsigned) G + 1u) * (unsigned) G;
        while ((int) (*(volatile unsigned *) &cnt[row] - target) < 0) { }
        __threadfence();
        float tot = 0.0f;
        for (int k = 0; k < G; ++k) {
            tot += *(volatile float *) &part[row * G + k];
        }
        s_scale = rsqrtf(tot / (float) ncols + eps_post);
    }
    __syncthreads();

    float4 h0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 h1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float ss2 = 0.0f;
    if (ok) {
        const float sc = s_scale;
        const float4 m0 = pm4[idx4 + 0];
        const float4 m1 = pm4[idx4 + 1];
        const float4 r0 = r4[idx4 + 0];
        const float4 r1 = r4[idx4 + 1];
        h0 = make_float4(r0.x + sc * va0.x * m0.x, r0.y + sc * va0.y * m0.y, r0.z + sc * va0.z * m0.z, r0.w + sc * va0.w * m0.w);
        h1 = make_float4(r1.x + sc * va1.x * m1.x, r1.y + sc * va1.y * m1.y, r1.z + sc * va1.z * m1.z, r1.w + sc * va1.w * m1.w);
        adst4[idx4 + 0] = h0;
        adst4[idx4 + 1] = h1;
        ss2 = (h0.x * h0.x + h0.y * h0.y + h0.z * h0.z + h0.w * h0.w)
            + (h1.x * h1.x + h1.y * h1.y + h1.z * h1.z + h1.w * h1.w);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        ss2 += __shfl_xor_sync(0xffffffffu, ss2, o);
    }
    if (lane == 0) {
        sw[wid] = ss2;
    }
    __syncthreads();
    if (tid == 0) {
        float * part2 = part + (nrows + row) * G;
        part2[gx] = (sw[0] + sw[1]) + (sw[2] + sw[3]);
        __threadfence();
        const unsigned old    = atomicAdd(&cnt[row], 1u);
        const unsigned target = (old / (unsigned) G + 1u) * (unsigned) G;
        while ((int) (*(volatile unsigned *) &cnt[row] - target) < 0) { }
        __threadfence();
        float tot = 0.0f;
        for (int k = 0; k < G; ++k) {
            tot += *(volatile float *) &part2[k];
        }
        s_scale = rsqrtf(tot / (float) ncols + eps_pre);
    }
    __syncthreads();

    if (ok) {
        const float sc2 = s_scale;
        const float4 vm0 = nm4[idx4 + 0];
        const float4 vm1 = nm4[idx4 + 1];
        const float4 f0 = make_float4(sc2 * h0.x * vm0.x, sc2 * h0.y * vm0.y, sc2 * h0.z * vm0.z, sc2 * h0.w * vm0.w);
        const float4 f1 = make_float4(sc2 * h1.x * vm1.x, sc2 * h1.y * vm1.y, sc2 * h1.z * vm1.z, sc2 * h1.w * vm1.w);
        mdst4[idx4 + 0] = f0;
        mdst4[idx4 + 1] = f1;

        float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w)));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w))));
        float sum_x = (f0.x + f0.y + f0.z + f0.w) + (f1.x + f1.y + f1.z + f1.w);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax  = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            sum_x +=            __shfl_xor_sync(0xffffffffu, sum_x, off);
        }
        const int grp_g = row * n_blk + blk;
        const bool use_v1 = (nrows > 1);
        if (lane == 0) {
            yds_out[grp_g] = make_float2(amax * 16.0f, sum_x);
        }
        const float inv_lo = (amax > 1e-30f) ? ((use_v1 ? 32768.0f : 16384.0f) / amax) : 0.0f;
        const float inv_hi = (amax > 1e-30f) ? ((use_v1 ?  2048.0f : 16384.0f) / amax) : 0.0f;
        uint4 u;
        *reinterpret_cast<half2 *>(&u.x) = __float22half2_rn(make_float2(f0.x * inv_lo, f1.x * inv_lo));
        *reinterpret_cast<half2 *>(&u.y) = __float22half2_rn(make_float2(f0.z * inv_lo, f1.z * inv_lo));
        *reinterpret_cast<half2 *>(&u.z) = __float22half2_rn(make_float2(f0.y * inv_hi, f1.y * inv_hi));
        *reinterpret_cast<half2 *>(&u.w) = __float22half2_rn(make_float2(f0.w * inv_hi, f1.w * inv_hi));
        const int sub_lane = lane >> 2;
        const int wi       = lane & 3;
        yh_out[int64_t(grp_g) * 32 + wi * 8 + sub_lane] = u;
    }
#else
    GGML_UNUSED_VARS(a, peer, post_mul, res, add_dst, loc_wb, pre_mul, mul_dst, yh_out, yds_out,
                     part, cnt, ncols, post_mul_ne1, eps_post, eps_pre, peer_clr, peer_lamport);
#endif
}

int ggml_cuda_try_ar_rms_norm_mul_add(ggml_backend_cuda_context & ctx,
                                      const ggml_cgraph *         cgraph,
                                      int                         i) {
    if (!nv_opt_global() || !nv_opt_norm()) {
        return 0;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!nv_is_130(cc)) {
        return 0;
    }
    if (ctx.ar_pending.slot < 0 || ctx.ar_pending.consumed || (((uintptr_t) ctx.ar_pending.peer) & 7) != 0) {
        return 0;
    }

    const ggml_tensor * norm_node = cgraph->nodes[i];
    const ggml_tensor * mul_node  = cgraph->nodes[i + 1];
    const ggml_tensor * add_node  = cgraph->nodes[i + 2];
    const ggml_tensor * x         = norm_node->src[0];
    if (x == nullptr || x->data != ctx.ar_pending.loc) {
        return 0;
    }
    const ggml_tensor * w   = (mul_node->src[0] == norm_node) ? mul_node->src[1] : mul_node->src[0];
    const ggml_tensor * res = (add_node->src[0] == mul_node)  ? add_node->src[1] : add_node->src[0];
    if (w == nullptr || res == nullptr || res->data == x->data) {
        return 0;
    }
    if (x->type != GGML_TYPE_F32 || norm_node->type != GGML_TYPE_F32 ||
            mul_node->type != GGML_TYPE_F32 || add_node->type != GGML_TYPE_F32 ||
            w->type != GGML_TYPE_F32 || res->type != GGML_TYPE_F32) {
        return 0;
    }
    if (!ggml_is_contiguous(x) || !ggml_is_contiguous(w) || !ggml_is_contiguous(res) || !ggml_is_contiguous(add_node)) {
        return 0;
    }
    if (!ggml_are_same_shape(x, res) || !ggml_are_same_shape(x, add_node) ||
            x->ne[2] != 1 || x->ne[3] != 1 || (x->ne[0] & 3) != 0) {
        return 0;
    }
    if (w->ne[0] != x->ne[0] || (w->ne[1] != 1 && w->ne[1] != x->ne[1]) || w->ne[2] != 1 || w->ne[3] != 1) {
        return 0;
    }
    const int64_t ncols       = x->ne[0];
    const int64_t nrows       = x->ne[1];
    const int64_t total_elems = ncols * nrows;
    if (ctx.ar_pending.ne != total_elems) {
        return 0;
    }
    const uintptr_t align_mask = (uintptr_t) x->data | (uintptr_t) w->data |
                                 (uintptr_t) res->data | (uintptr_t) add_node->data;
    if ((align_mask & 15) != 0) {
        return 0;
    }

    float eps = 0.0f;
    memcpy(&eps, norm_node->op_params, sizeof(float));
    if (eps < 0.0f) {
        return 0;
    }

    const half * ar_peer    = ctx.ar_pending.peer;
    half       * ar_clr     = ctx.ar_pending.clr_peer;
    const bool   ar_lamport = ctx.ar_pending.lamport;
    const bool   single_use = ar_tensor_is_single_use(cgraph, x);
    float      * ar_wb      = (!single_use && x->data != add_node->data) ? (float *) x->data : nullptr;

    // 5-op fast path: AR + post-norm + residual add + pre-norm + mul + FQ4_256 Y-pack (Muse layers)
    const int n_blk = (int) (ncols >> 8);
    const int nsm   = ggml_cuda_info().devices[ctx.device].nsm;
    if (nv_opt_fq4() && ctx.mcta_cnt != nullptr && ctx.mcta_part != nullptr &&
            (ncols & 255) == 0 && n_blk >= 8 && n_blk <= 32 &&
            nrows <= 8 && 2 * nrows * 8 <= ggml_backend_cuda_context::MCTA_PART_FLOATS &&
            nrows * 8 <= nsm * 2 && i + 4 < cgraph->n_nodes) {
        const ggml_tensor * pre_rms = cgraph->nodes[i + 3];
        const ggml_tensor * pre_mul = cgraph->nodes[i + 4];
        const ggml_op ops2[] = { GGML_OP_RMS_NORM, GGML_OP_MUL };
        const int out2 = i + 4;
        if (pre_rms->op == GGML_OP_RMS_NORM && pre_rms->src[0] == add_node &&
                pre_mul->op == GGML_OP_MUL &&
                ggml_can_fuse_subgraph(cgraph, i + 3, 2, ops2, &out2, 1)) {
            const ggml_tensor * w_pre = (pre_mul->src[0] == pre_rms) ? pre_mul->src[1] : pre_mul->src[0];
            if (w_pre != nullptr && w_pre->type == GGML_TYPE_F32 && pre_mul->type == GGML_TYPE_F32 &&
                    ggml_is_contiguous(w_pre) && ggml_is_contiguous(pre_mul) &&
                    ggml_are_same_shape(add_node, pre_mul) &&
                    w_pre->ne[0] == ncols && w_pre->ne[1] == 1 && w_pre->ne[2] == 1 && w_pre->ne[3] == 1 &&
                    pre_mul->data != add_node->data && (ar_wb == nullptr || pre_mul->data != x->data) &&
                    (((uintptr_t) w_pre->data | (uintptr_t) pre_mul->data) & 15) == 0) {
                const uintptr_t out_lo = (uintptr_t) pre_mul->data;
                const uintptr_t out_hi = out_lo + ggml_nbytes(pre_mul);
                const ggml_tensor * consumer_src1 = nullptr;
                const int scan_end = (i + 20 < cgraph->n_nodes) ? (i + 20) : cgraph->n_nodes;
                for (int k = i + 5; k < scan_end; ++k) {
                    const ggml_tensor * cand = cgraph->nodes[k];
                    if (cand->op == GGML_OP_MUL_MAT && cand->src[0]->type == GGML_TYPE_FQ4_256) {
                        const ggml_tensor * s1 = cand->src[1];
                        if (s1->type == GGML_TYPE_F32 && s1->data == pre_mul->data && ggml_is_contiguous(s1) &&
                                s1->ne[0] == ncols && s1->ne[1] == nrows && s1->ne[2] == 1 && s1->ne[3] == 1) {
                            consumer_src1 = s1;
                            break;
                        }
                    }
                    if (cand->op != GGML_OP_NONE && cand->op != GGML_OP_RESHAPE && cand->op != GGML_OP_VIEW &&
                            cand->op != GGML_OP_PERMUTE && cand->op != GGML_OP_TRANSPOSE && cand->data != nullptr) {
                        const uintptr_t clo = (uintptr_t) cand->data;
                        const uintptr_t chi = clo + ggml_nbytes(cand);
                        if (clo < out_hi && out_lo < chi) {
                            break;
                        }
                    }
                }
                if (consumer_src1 != nullptr) {
                    float eps_pre = 0.0f;
                    memcpy(&eps_pre, pre_rms->op_params, sizeof(float));
                    if (eps_pre >= 0.0f) {
                        const size_t yh_sz  = (size_t) nrows * (size_t) n_blk * 32 * sizeof(uint4);
                        const size_t yds_sz = (size_t) nrows * (size_t) n_blk * sizeof(float2);
                        int      slot  = -1;
                        void   * r_yh  = nullptr;
                        float2 * r_yds = nullptr;
                        ctx.y_pack_cache_invalidate_tensor(pre_mul);
                        if (ctx.y_pack_cache_reserve(pre_mul, consumer_src1->data,
                                ggml_backend_cuda_context::Y_PACK_FMT_FQ4_EO,
                                ncols, nrows, nrows, consumer_src1->nb[1], 0,
                                yh_sz, yds_sz, slot, r_yh, r_yds)) {
                            const dim3 mgrid(8, (unsigned int) nrows, 1);
                            ar_post_add_pre_norm_fq4_pack_mcta_f32<<<mgrid, 128, 0, ctx.stream()>>>(
                                (const float *) x->data, ar_peer, (const float *) w->data, (const float *) res->data,
                                (float *) add_node->data, ar_wb,
                                (const float *) w_pre->data, (float *) pre_mul->data,
                                reinterpret_cast<uint4 *>(r_yh), r_yds,
                                ctx.mcta_part, ctx.mcta_cnt,
                                (int) ncols, (int) w->ne[1], eps, eps_pre, ar_clr, ar_lamport);
                            ctx.ar_pending.consumed = true;
                            return 4;
                        }
                    }
                }
            }
        }
    }

    const int ncols4 = (int) (ncols >> 2);
    if (ctx.mcta_cnt != nullptr && ctx.mcta_part != nullptr &&
            nrows <= 8 && (ncols4 % 64) == 0 && (ncols4 / 8) <= 256 &&
            nrows * 8 <= ggml_backend_cuda_context::MCTA_PART_FLOATS) {
        const dim3 mgrid(8, (unsigned int) nrows);
        ar_rms_norm_mul_add_mcta_f32<<<mgrid, 256, 0, ctx.stream()>>>(
            (const float *) x->data, ar_peer, (const float *) w->data, (const float *) res->data,
            (float *) add_node->data, ar_wb, ctx.mcta_part, ctx.mcta_cnt,
            (int) ncols, (int) w->ne[1], eps, ar_clr, ar_lamport);
        ctx.ar_pending.consumed = true;
        return 2;
    }
    if (ncols4 <= 2048) {
        const size_t shmem = (1024 / WARP_SIZE) * sizeof(float);
        ar_rms_norm_mul_add_f32<1024><<<(unsigned int) nrows, 1024, shmem, ctx.stream()>>>(
            (const float *) x->data, ar_peer, (const float *) w->data, (const float *) res->data,
            (float *) add_node->data, ar_wb, (int) ncols, (int) w->ne[1], eps, ar_clr, ar_lamport);
        ctx.ar_pending.consumed = true;
        return 2;
    }
    return 0;
}

__launch_bounds__(128, 8)
static __global__ void q8_0_row_mmvq_sm60(
        const super_q8_0_x4 * __restrict__ W,
        const block_q8_1    * __restrict__ Y_q8,
        float               * __restrict__ D,
        const int M,
        const int n_sup,
        const int stride_sup) {
#if NV130
    const int row = blockIdx.x;
    if (row >= M) {
        return;
    }
    const int warp        = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int sup_in_warp = lane >> 4;        // 0 or 1 (2 superblocks per warp iter)
    const int idx_in_sup  = lane & 15;        // 0..15 (uint2 index in qs[128])
    const int blk_in_sup  = idx_in_sup >> 2;  // 0..3
    const int g_in_blk    = idx_in_sup & 3;   // 0..3 (8 elems each)

    const super_q8_0_x4 * row_W = W + int64_t(row) * stride_sup;
    float acc = 0.0f;

    for (int s = warp * 2 + sup_in_warp; s < n_sup; s += 8) {
        const super_q8_0_x4 * sp = row_W + s;
        const uint2 q8 = __ldg(reinterpret_cast<const uint2 *>(sp->qs) + idx_in_sup);
        const float dw = __half2float(__ldg(&sp->d[blk_in_sup]));

        const block_q8_1 * yblk = Y_q8 + s * 4 + blk_in_sup;
        const int * yq32 = reinterpret_cast<const int *>(yblk->qs);
        const uint32_t yq0 = (uint32_t) __ldg(&yq32[g_in_blk * 2 + 0]);
        const uint32_t yq1 = (uint32_t) __ldg(&yq32[g_in_blk * 2 + 1]);
        const float dy = __low2float(__ldg(&yblk->ds));

        // Exact int8 -> 0.25*q in FP16 via 0x5C00 (256 + 0.25*(q+128) - 288 = 0.25*q):
        // zero overflow (max 4*32*32=4096 << 65504), zero software dp4a on sm_60.
        auto s8x4_to_qtr_h2 = [](uint32_t u, half2 & h0, half2 & h1) {
            const uint32_t ub = u ^ 0x80808080u;
            uint32_t lo, hi;
            asm("prmt.b32 %0, %1, 0x00005c5c, 0x5140;" : "=r"(lo) : "r"(ub));
            asm("prmt.b32 %0, %1, 0x00005c5c, 0x5342;" : "=r"(hi) : "r"(ub));
            const half2 sub = make_half2(-288.0f, -288.0f);
            h0 = __hadd2(*reinterpret_cast<const half2 *>(&lo), sub);
            h1 = __hadd2(*reinterpret_cast<const half2 *>(&hi), sub);
        };
        half2 w0, w1, w2, w3, y0, y1, y2, y3;
        s8x4_to_qtr_h2(q8.x, w0, w1);
        s8x4_to_qtr_h2(q8.y, w2, w3);
        s8x4_to_qtr_h2(yq0,  y0, y1);
        s8x4_to_qtr_h2(yq1,  y2, y3);
        half2 ha = __hfma2(w0, y0, __hmul2(w1, y1));
        ha = __hfma2(w2, y2, ha);
        ha = __hfma2(w3, y3, ha);
        const float2 f = __half22float2(ha);
        acc += (f.x + f.y) * (16.0f * dw * dy);
    }

    acc += __shfl_xor_sync(0xffffffffu, acc, 16);
    acc += __shfl_xor_sync(0xffffffffu, acc, 8);
    acc += __shfl_xor_sync(0xffffffffu, acc, 4);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);

    __shared__ float s_w[4];
    if (lane == 0) {
        s_w[warp] = acc;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        D[row] = s_w[0] + s_w[1] + s_w[2] + s_w[3];
    }
#else
    GGML_UNUSED_VARS(W, Y_q8, D, M, n_sup, stride_sup);
#endif
}

bool ggml_cuda_try_q8_0_row_mmvq_sm60(ggml_backend_cuda_context & ctx,
                                      const void *                vx,
                                      const void *                vy_q8_1,
                                      float *                     dst,
                                      int64_t                     ne00,
                                      int64_t                     ne01,
                                      int64_t                     s01_blocks) {
    if (!nv_opt_q()) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!nv_is_130(cc)) {
        return false;
    }
    if (ne01 <= 0 || ne01 > 512 || ne00 < 4096 || (ne00 % 128) != 0 || (s01_blocks & 3) != 0) {
        return false;
    }
    const int n_sup      = (int) (ne00 >> 7);
    const int stride_sup = (int) (s01_blocks >> 2);
    q8_0_row_mmvq_sm60<<<(unsigned int) ne01, 128, 0, ctx.stream()>>>(
        reinterpret_cast<const super_q8_0_x4 *>(vx),
        reinterpret_cast<const block_q8_1 *>(vy_q8_1),
        dst, (int) ne01, n_sup, stride_sup);
    return true;
}

// ---------------------------------------------------------------------------
// Fused MoE shared-expert tail (all chips):
//   dst[tok, m] = moe_out[tok, m] + shexp[tok, m] * (sigmoid(gate[tok]) | gate[tok])
// Eliminates 2 tiny elementwise launches/layer (SIGMOID + MUL + ADD -> 1 kernel).
// ---------------------------------------------------------------------------
template <bool APPLY_SIGMOID>
static __global__ void shexp_tail_f32(
        const float * __restrict__ moe_out,
        const float * __restrict__ shexp,
        const float * __restrict__ gate,
        float       * __restrict__ dst,
        int M, int n_tokens, int64_t gate_s1) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int tok = blockIdx.y;
    const int M4  = M >> 2;
    if (tok >= n_tokens || tid >= M4) {
        return;
    }

    const float g_in = gate[int64_t(tok) * gate_s1];
    const float g    = APPLY_SIGMOID ? (1.0f / (1.0f + expf(-g_in))) : g_in;

    const int64_t row_off = (int64_t) tok * M;
    const float4 m4 = reinterpret_cast<const float4 *>(moe_out + row_off)[tid];
    const float4 s4 = reinterpret_cast<const float4 *>(shexp   + row_off)[tid];
    float4 o4;
    o4.x = __fadd_rn(m4.x, __fmul_rn(s4.x, g));
    o4.y = __fadd_rn(m4.y, __fmul_rn(s4.y, g));
    o4.z = __fadd_rn(m4.z, __fmul_rn(s4.z, g));
    o4.w = __fadd_rn(m4.w, __fmul_rn(s4.w, g));
    reinterpret_cast<float4 *>(dst + row_off)[tid] = o4;
}

// Single-launch fused shared-expert gate dot product + sigmoid + mul + add:
//   g = sigmoid(dot(w_gate[K], x[tok, K]))
//   dst[tok, m] = moe_out[tok, m] + shexp[tok, m] * g
// Eliminates standalone mul_mat_vec_f32_nc (grid=1) + shexp_tail launch (40 launches/tok on Qwen4/Flash-Next).
static __global__ void __launch_bounds__(512, 1) shexp_gate_tail_f32(
        const float * __restrict__ w_gate,
        const float * __restrict__ x_in,
        const float * __restrict__ moe_out,
        const float * __restrict__ shexp,
        float       * __restrict__ dst,
        int K, int M, int n_tokens, int64_t x_s1,
        half        * __restrict__ peer_out = nullptr) {
    const int tok = blockIdx.y;
    if (tok >= n_tokens) {
        return;
    }
    const int tid = threadIdx.x;
    const int K4  = K >> 2;
    const float4 * w4 = reinterpret_cast<const float4 *>(w_gate);
    const float4 * x4 = reinterpret_cast<const float4 *>(x_in + int64_t(tok) * x_s1);

    float dot = 0.0f;
    for (int j = tid; j < K4; j += 512) {
        const float4 wv = __ldg(&w4[j]);
        const float4 xv = __ldg(&x4[j]);
        dot = fmaf(wv.x, xv.x, dot);
        dot = fmaf(wv.y, xv.y, dot);
        dot = fmaf(wv.z, xv.z, dot);
        dot = fmaf(wv.w, xv.w, dot);
    }

    dot += __shfl_xor_sync(0xffffffffu, dot, 16);
    dot += __shfl_xor_sync(0xffffffffu, dot, 8);
    dot += __shfl_xor_sync(0xffffffffu, dot, 4);
    dot += __shfl_xor_sync(0xffffffffu, dot, 2);
    dot += __shfl_xor_sync(0xffffffffu, dot, 1);

    __shared__ float s_w[16];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) {
        s_w[warp] = dot;
    }
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 16; ++w) {
            tot += s_w[w];
        }
        s_w[0] = 1.0f / (1.0f + __expf(-tot));
    }
    __syncthreads();

    const float g = s_w[0];
    const int M4 = M >> 2;
    const int64_t row_off = int64_t(tok) * M;
    const float4 * m4 = reinterpret_cast<const float4 *>(moe_out + row_off);
    const float4 * s4 = reinterpret_cast<const float4 *>(shexp   + row_off);
    float4       * d4 = reinterpret_cast<float4 *>      (dst     + row_off);
    uint2        * p2 = peer_out ? reinterpret_cast<uint2 *>(peer_out + row_off) : nullptr;
    for (int j = tid; j < M4; j += 512) {
        const float4 mv = m4[j];
        const float4 sv = s4[j];
        const float4 ov = make_float4(fmaf(sv.x, g, mv.x), fmaf(sv.y, g, mv.y),
                                      fmaf(sv.z, g, mv.z), fmaf(sv.w, g, mv.w));
        d4[j] = ov;
        if (p2 != nullptr) {
            p2[j] = nv130_ar_pack_f16_u2(ov.x, ov.y, ov.z, ov.w);
        }
    }
}

// NV130 (sm_60): Multi-token (BN=2..8) fused MoE router GEMV (M=256) + parallel warp top-k.
// Reads cached FP16 router weights ONCE across all BN tokens (2x less HBM2 vs F32), and runs up to
// 4 tokens' 1-warp top-k in parallel inside the retiring CTA (eliminates topk_moe_cuda 1-SM stall).
template <bool W_F16, int BN>
static __global__ void __launch_bounds__(128, (W_F16 && BN <= 4) ? 6 : 4) f32_router_topk_moe_nc_sm60(
        const void  * __restrict__ W,
        const float * __restrict__ X,
        float       * __restrict__ ws_logits,
        int         * __restrict__ retire_ptr,
        float       * __restrict__ weights,
        int32_t     * __restrict__ ids,
        const int   K,
        const int64_t x_s1,
        const int   n_expert_used,
        const bool  with_norm,
        const float clamp_val,
        const float norm_bias,
        const float scale_val) {
#if NV130
    constexpr int N_CTAS = 128;
    const int row0 = blockIdx.x * 2;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float s0[BN], s1[BN];
    #pragma unroll
    for (int t = 0; t < BN; ++t) {
        s0[t] = 0.0f;
        s1[t] = 0.0f;
    }

    if constexpr (W_F16) {
        const int K8 = K >> 3;
        const uint4 * w80 = reinterpret_cast<const uint4 *>(static_cast<const half *>(W) + int64_t(row0 + 0) * K);
        const uint4 * w81 = reinterpret_cast<const uint4 *>(static_cast<const half *>(W) + int64_t(row0 + 1) * K);
        for (int j = tid; j < K8; j += 128) {
            const uint4  h0 = __ldg(&w80[j]);
            const uint4  h1 = __ldg(&w81[j]);
            const float2 a00 = __half22float2(*reinterpret_cast<const half2 *>(&h0.x));
            const float2 a01 = __half22float2(*reinterpret_cast<const half2 *>(&h0.y));
            const float2 a02 = __half22float2(*reinterpret_cast<const half2 *>(&h0.z));
            const float2 a03 = __half22float2(*reinterpret_cast<const half2 *>(&h0.w));
            const float2 b00 = __half22float2(*reinterpret_cast<const half2 *>(&h1.x));
            const float2 b01 = __half22float2(*reinterpret_cast<const half2 *>(&h1.y));
            const float2 b02 = __half22float2(*reinterpret_cast<const half2 *>(&h1.z));
            const float2 b03 = __half22float2(*reinterpret_cast<const half2 *>(&h1.w));
            #pragma unroll
            for (int t = 0; t < BN; ++t) {
                const float4 * x4 = reinterpret_cast<const float4 *>(X + int64_t(t) * x_s1);
                const float4 x0 = __ldg(&x4[j * 2 + 0]);
                const float4 x1 = __ldg(&x4[j * 2 + 1]);
                s0[t] = fmaf(a00.x, x0.x, fmaf(a00.y, x0.y, fmaf(a01.x, x0.z, fmaf(a01.y, x0.w, s0[t]))));
                s0[t] = fmaf(a02.x, x1.x, fmaf(a02.y, x1.y, fmaf(a03.x, x1.z, fmaf(a03.y, x1.w, s0[t]))));
                s1[t] = fmaf(b00.x, x0.x, fmaf(b00.y, x0.y, fmaf(b01.x, x0.z, fmaf(b01.y, x0.w, s1[t]))));
                s1[t] = fmaf(b02.x, x1.x, fmaf(b02.y, x1.y, fmaf(b03.x, x1.z, fmaf(b03.y, x1.w, s1[t]))));
            }
        }
    } else {
        const int K4 = K >> 2;
        const float4 * w40 = reinterpret_cast<const float4 *>(static_cast<const float *>(W) + int64_t(row0 + 0) * K);
        const float4 * w41 = reinterpret_cast<const float4 *>(static_cast<const float *>(W) + int64_t(row0 + 1) * K);
        for (int j = tid; j < K4; j += 128) {
            const float4 a0 = __ldg(&w40[j]);
            const float4 a1 = __ldg(&w41[j]);
            #pragma unroll
            for (int t = 0; t < BN; ++t) {
                const float4 * x4 = reinterpret_cast<const float4 *>(X + int64_t(t) * x_s1);
                const float4 xv = __ldg(&x4[j]);
                s0[t] = fmaf(a0.x, xv.x, fmaf(a0.y, xv.y, fmaf(a0.z, xv.z, fmaf(a0.w, xv.w, s0[t]))));
                s1[t] = fmaf(a1.x, xv.x, fmaf(a1.y, xv.y, fmaf(a1.z, xv.z, fmaf(a1.w, xv.w, s1[t]))));
            }
        }
    }

    auto wred = [](float v) {
        v += __shfl_xor_sync(0xffffffffu, v, 16);
        v += __shfl_xor_sync(0xffffffffu, v, 8);
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        return v;
    };

    __shared__ float sw[2][BN][4];
    #pragma unroll
    for (int t = 0; t < BN; ++t) {
        const float r0 = wred(s0[t]);
        const float r1 = wred(s1[t]);
        if (lane == 0) {
            sw[0][t][warp] = r0;
            sw[1][t][warp] = r1;
        }
    }
    __syncthreads();
    if (tid < 2 * BN) {
        const int r = tid & 1;
        const int t = tid >> 1;
        ws_logits[t * 256 + row0 + r] = (sw[r][t][0] + sw[r][t][1]) + (sw[r][t][2] + sw[r][t][3]);
    }

    __shared__ int is_last;
    if (tid == 0) {
        __threadfence();
        const int old = atomicAdd(retire_ptr, 1);
        is_last = (old == N_CTAS - 1);
    }
    __syncthreads();
    if (!is_last) {
        return;
    }

    // Parallel per-token 1-warp exact top-k across all 4 warps (BN <= 4 finishes in 1 pass).
    for (int t = warp; t < BN; t += 4) {
        const float4 * w4 = reinterpret_cast<const float4 *>(ws_logits + t * 256 + lane * 8);
        const float4 a = w4[0];
        const float4 b = w4[1];
        float v[8] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };
        bool any_nan = false;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (__isnanf(v[i])) {
                any_nan = true;
                v[i] = -FLT_MAX;
            }
        }
        any_nan = __any_sync(0xffffffffu, any_nan);

        float   * w_out = weights + t * n_expert_used;
        int32_t * i_out = ids     + t * 256;
        if (any_nan) {
            if (lane < n_expert_used) {
                i_out[lane] = lane;
                const float ow = -FLT_MAX;
                const float w  = with_norm ? (ow / (fmaxf(ow * (float) n_expert_used, clamp_val) + norm_bias)) : ow;
                w_out[lane] = w * scale_val;
            }
            continue;
        }

        float ow = 0.0f;
        int   oi = 0;
        for (int k = 0; k < n_expert_used; ++k) {
            float mv = fmaxf(fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3])),
                             fmaxf(fmaxf(v[4], v[5]), fmaxf(v[6], v[7])));
            float gm = mv;
            gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, 16));
            gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, 8));
            gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, 4));
            gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, 2));
            gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, 1));
            const int wl = __ffs(__ballot_sync(0xffffffffu, mv == gm)) - 1;
            int wi = 0;
            if (lane == wl) {
                if      (v[0] == gm) { wi = 0; v[0] = -INFINITY; }
                else if (v[1] == gm) { wi = 1; v[1] = -INFINITY; }
                else if (v[2] == gm) { wi = 2; v[2] = -INFINITY; }
                else if (v[3] == gm) { wi = 3; v[3] = -INFINITY; }
                else if (v[4] == gm) { wi = 4; v[4] = -INFINITY; }
                else if (v[5] == gm) { wi = 5; v[5] = -INFINITY; }
                else if (v[6] == gm) { wi = 6; v[6] = -INFINITY; }
                else                 { wi = 7; v[7] = -INFINITY; }
            }
            wi = __shfl_sync(0xffffffffu, wi, wl);
            if (lane == k) {
                ow = gm;
                oi = wl * 8 + wi;
            }
        }

        const float max_l = __shfl_sync(0xffffffffu, ow, 0);
        const float e_top = (lane < n_expert_used) ? __expf(ow - max_l) : 0.0f;
        const float s_top = wred(e_top);

        float out_w = 0.0f;
        if (with_norm && norm_bias == 0.0f && s_top >= 256.0f * clamp_val) {
            out_w = (e_top / s_top) * scale_val;
        } else {
            float ls = __expf(a.x - max_l) + __expf(a.y - max_l) + __expf(a.z - max_l) + __expf(a.w - max_l)
                     + __expf(b.x - max_l) + __expf(b.y - max_l) + __expf(b.z - max_l) + __expf(b.w - max_l);
            const float inv_e = 1.0f / wred(ls);
            const float p_top = e_top * inv_e;
            if (with_norm) {
                const float denom_v = fmaxf(s_top * inv_e, clamp_val) + norm_bias;
                out_w = (p_top / denom_v) * scale_val;
            } else {
                out_w = p_top * scale_val;
            }
        }

        if (lane < n_expert_used) {
            i_out[lane] = oi;
            w_out[lane] = out_w;
        }
    }
    __syncthreads();
    if (tid == 0) {
        *retire_ptr = 0;
    }
#else
    GGML_UNUSED_VARS(W, X, ws_logits, retire_ptr, weights, ids, K, x_s1, n_expert_used, with_norm, clamp_val, norm_bias, scale_val);
#endif
}

// NV130 (sm_60): Cooperative fused F32 MoE router GEMV (M=256, N=1) + fast 1-warp ballot top-k.
// 128 CTAs x 2 rows/CTA (2.29 waves on 56 SMs, 2x X reuse) + exact FMNMX/ballot/__ffs top-k
// (skips expf on non-top-k logits when with_norm && norm_bias==0 && s_top >= 256*clamp_val).
template <bool W_F16>
static __global__ void __launch_bounds__(128, 8) f32_router_topk_moe_sm60(
        const void  * __restrict__ W,
        const float * __restrict__ X,
        float       * __restrict__ ws_logits,
        int         * __restrict__ retire_ptr,
        float       * __restrict__ weights,
        int32_t     * __restrict__ ids,
        const int   K,
        const int   n_expert_used,
        const bool  with_norm,
        const float clamp_val,
        const float norm_bias,
        const float scale_val) {
#if NV130
    constexpr int N_CTAS = 128;
    const int row0 = blockIdx.x * 2;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float4 * x4 = reinterpret_cast<const float4 *>(X);
    float s0 = 0.0f, s1 = 0.0f;
    if constexpr (W_F16) {
        const int K8 = K >> 3;
        const uint4 * w80 = reinterpret_cast<const uint4 *>(static_cast<const half *>(W) + int64_t(row0 + 0) * K);
        const uint4 * w81 = reinterpret_cast<const uint4 *>(static_cast<const half *>(W) + int64_t(row0 + 1) * K);
        for (int j = tid; j < K8; j += 128) {
            const float4 x0 = __ldg(&x4[j * 2 + 0]);
            const float4 x1 = __ldg(&x4[j * 2 + 1]);
            const uint4  h0 = __ldg(&w80[j]);
            const uint4  h1 = __ldg(&w81[j]);
            const float2 a00 = __half22float2(*reinterpret_cast<const half2 *>(&h0.x));
            const float2 a01 = __half22float2(*reinterpret_cast<const half2 *>(&h0.y));
            const float2 a02 = __half22float2(*reinterpret_cast<const half2 *>(&h0.z));
            const float2 a03 = __half22float2(*reinterpret_cast<const half2 *>(&h0.w));
            s0 = fmaf(a00.x, x0.x, fmaf(a00.y, x0.y, fmaf(a01.x, x0.z, fmaf(a01.y, x0.w, s0))));
            s0 = fmaf(a02.x, x1.x, fmaf(a02.y, x1.y, fmaf(a03.x, x1.z, fmaf(a03.y, x1.w, s0))));
            const float2 b00 = __half22float2(*reinterpret_cast<const half2 *>(&h1.x));
            const float2 b01 = __half22float2(*reinterpret_cast<const half2 *>(&h1.y));
            const float2 b02 = __half22float2(*reinterpret_cast<const half2 *>(&h1.z));
            const float2 b03 = __half22float2(*reinterpret_cast<const half2 *>(&h1.w));
            s1 = fmaf(b00.x, x0.x, fmaf(b00.y, x0.y, fmaf(b01.x, x0.z, fmaf(b01.y, x0.w, s1))));
            s1 = fmaf(b02.x, x1.x, fmaf(b02.y, x1.y, fmaf(b03.x, x1.z, fmaf(b03.y, x1.w, s1))));
        }
    } else {
        const int K4 = K >> 2;
        const float4 * w40 = reinterpret_cast<const float4 *>(static_cast<const float *>(W) + int64_t(row0 + 0) * K);
        const float4 * w41 = reinterpret_cast<const float4 *>(static_cast<const float *>(W) + int64_t(row0 + 1) * K);
        for (int j = tid; j < K4; j += 128) {
            const float4 xv = __ldg(&x4[j]);
            const float4 a0 = __ldg(&w40[j]);
            const float4 a1 = __ldg(&w41[j]);
            s0 = fmaf(a0.x, xv.x, fmaf(a0.y, xv.y, fmaf(a0.z, xv.z, fmaf(a0.w, xv.w, s0))));
            s1 = fmaf(a1.x, xv.x, fmaf(a1.y, xv.y, fmaf(a1.z, xv.z, fmaf(a1.w, xv.w, s1))));
        }
    }

    __shared__ float sw[2][4];
    auto wred = [](float v) {
        v += __shfl_xor_sync(0xffffffffu, v, 16);
        v += __shfl_xor_sync(0xffffffffu, v, 8);
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        return v;
    };
    s0 = wred(s0);
    s1 = wred(s1);
    if (lane == 0) {
        sw[0][warp] = s0;
        sw[1][warp] = s1;
    }
    __syncthreads();
    if (tid < 2) {
        ws_logits[row0 + tid] = (sw[tid][0] + sw[tid][1]) + (sw[tid][2] + sw[tid][3]);
    }

    __shared__ int is_last;
    if (tid == 0) {
        __threadfence();
        const int old = atomicAdd(retire_ptr, 1);
        is_last = (old == N_CTAS - 1);
    }
    __syncthreads();
    if (!is_last || warp != 0) {
        return;
    }

    // 1-warp exact top-k: lane l owns contiguous [l*8 .. l*8+7], so lowest lane wins ties identically.
    const float4 * w4 = reinterpret_cast<const float4 *>(ws_logits + lane * 8);
    const float4 a = w4[0];
    const float4 b = w4[1];
    float v[8] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };
    bool any_nan = false;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (__isnanf(v[i])) {
            any_nan = true;
            v[i] = -FLT_MAX;
        }
    }
    any_nan = __any_sync(0xffffffffu, any_nan);

    if (any_nan) {
        // Match upstream NaN handling: all probabilities collapse to -FLT_MAX, lowest indices win.
        if (lane < n_expert_used) {
            ids[lane] = lane;
            const float ow = -FLT_MAX;
            float w = with_norm ? (ow / (fmaxf(ow * (float) n_expert_used, clamp_val) + norm_bias)) : ow;
            weights[lane] = w * scale_val;
        }
        if (lane == 0) {
            *retire_ptr = 0;
        }
        return;
    }

    float ow = 0.0f;
    int   oi = 0;
    for (int k = 0; k < n_expert_used; ++k) {
        float mv = fmaxf(fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3])),
                         fmaxf(fmaxf(v[4], v[5]), fmaxf(v[6], v[7])));
        float gm = mv;
        gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, 16));
        gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, 8));
        gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, 4));
        gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, 2));
        gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, 1));
        const int wl = __ffs(__ballot_sync(0xffffffffu, mv == gm)) - 1;
        int wi = 0;
        if (lane == wl) {
            if      (v[0] == gm) { wi = 0; v[0] = -INFINITY; }
            else if (v[1] == gm) { wi = 1; v[1] = -INFINITY; }
            else if (v[2] == gm) { wi = 2; v[2] = -INFINITY; }
            else if (v[3] == gm) { wi = 3; v[3] = -INFINITY; }
            else if (v[4] == gm) { wi = 4; v[4] = -INFINITY; }
            else if (v[5] == gm) { wi = 5; v[5] = -INFINITY; }
            else if (v[6] == gm) { wi = 6; v[6] = -INFINITY; }
            else                 { wi = 7; v[7] = -INFINITY; }
        }
        wi = __shfl_sync(0xffffffffu, wi, wl);
        if (lane == k) {
            ow = gm;
            oi = wl * 8 + wi;
        }
    }

    const float max_l = __shfl_sync(0xffffffffu, ow, 0);
    const float e_top = (lane < n_expert_used) ? __expf(ow - max_l) : 0.0f;
    const float s_top = wred(e_top);

    float out_w = 0.0f;
    if (with_norm && norm_bias == 0.0f && s_top >= 256.0f * clamp_val) {
        // Exact cancellation: s_top / sum_all >= s_top / 256 >= clamp_val, so sum_all cancels.
        out_w = (e_top / s_top) * scale_val;
    } else {
        float ls = __expf(a.x - max_l) + __expf(a.y - max_l) + __expf(a.z - max_l) + __expf(a.w - max_l)
                 + __expf(b.x - max_l) + __expf(b.y - max_l) + __expf(b.z - max_l) + __expf(b.w - max_l);
        const float inv_e = 1.0f / wred(ls);
        const float p_top = e_top * inv_e;
        if (with_norm) {
            const float denom_v = fmaxf(s_top * inv_e, clamp_val) + norm_bias;
            out_w = (p_top / denom_v) * scale_val;
        } else {
            out_w = p_top * scale_val;
        }
    }

    if (lane < n_expert_used) {
        ids[lane]     = oi;
        weights[lane] = out_w;
    }
    if (lane == 0) {
        *retire_ptr = 0;
    }
#else
    GGML_UNUSED_VARS(W, X, ws_logits, retire_ptr, weights, ids, K, n_expert_used, with_norm, clamp_val, norm_bias, scale_val);
#endif
}

static bool shexp_tail_overlaps(const ggml_tensor * a, const ggml_tensor * b);

// NV130 (sm_60): Role-specialized fused MoE router (blocks 0..63, 4 rows/CTA) + shared-expert
// scalar gate (block 64) + Q8_0 shared-expert gate+up+SwiGLU (blocks 65..65+M_sh/4-1).
// Eliminates standalone q8_0_shexp_gu_and_gate_sm60 launch and hides the 1-warp router top-k tail
// behind concurrent shared-expert CTAs on the remaining 55 SMs.
template <bool W_F16>
static __global__ void __launch_bounds__(128, 6) f32_router_shexp_gu_sm60(
        const void          * __restrict__ W_router,
        const float         * __restrict__ X,
        float               * __restrict__ ws_logits,
        int                 * __restrict__ retire_ptr,
        float               * __restrict__ weights,
        float               * __restrict__ weights_bak,
        int32_t             * __restrict__ ids,
        const super_q8_0_x4 * __restrict__ W_up,
        const super_q8_0_x4 * __restrict__ W_gate,
        const half2         * __restrict__ Yh_ptr,
        const float2        * __restrict__ Yds_ptr,
        const float         * __restrict__ w_shexp_gate,
        float               * __restrict__ shexp_h_dst,
        float               * __restrict__ gate_scalar_dst,
        const int   K,
        const int   M_sh,
        const int   n_expert_used,
        const bool  with_norm,
        const float clamp_val,
        const float norm_bias,
        const float scale_val) {
#if NV130
    constexpr int N_ROUTER_CTAS = 64;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (blockIdx.x == N_ROUTER_CTAS) {
        const int K4 = K >> 2;
        const float4 * wg4 = reinterpret_cast<const float4 *>(w_shexp_gate);
        const float4 * x4  = reinterpret_cast<const float4 *>(X);
        float dot = 0.0f;
        for (int j = tid; j < K4; j += 128) {
            const float4 wv = __ldg(&wg4[j]);
            const float4 xv = __ldg(&x4[j]);
            dot = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, dot))));
        }
        dot += __shfl_xor_sync(0xffffffffu, dot, 16);
        dot += __shfl_xor_sync(0xffffffffu, dot, 8);
        dot += __shfl_xor_sync(0xffffffffu, dot, 4);
        dot += __shfl_xor_sync(0xffffffffu, dot, 2);
        dot += __shfl_xor_sync(0xffffffffu, dot, 1);
        __shared__ float s_g[4];
        if (lane == 0) {
            s_g[warp] = dot;
        }
        __syncthreads();
        if (tid == 0) {
            const float tot = (s_g[0] + s_g[1]) + (s_g[2] + s_g[3]);
            *gate_scalar_dst = 1.0f / (1.0f + __expf(-tot));
        }
        return;
    }

    if (blockIdx.x > N_ROUTER_CTAS) {
        const int row = (blockIdx.x - (N_ROUTER_CTAS + 1)) * 4 + warp;
        if (row >= M_sh) {
            return;
        }
        const int n_b32     = K >> 5;
        const int b_in_w    = lane >> 1;
        const int half16    = lane & 1;
        const int sub       = b_in_w & 3;
        const int sup_q_off = sub * 32 + half16 * 16;

        const super_q8_0_x4 * w_sup = W_up   + int64_t(row) * (K >> 7) + (b_in_w >> 2);
        const super_q8_0_x4 * g_sup = W_gate + int64_t(row) * (K >> 7) + (b_in_w >> 2);
        const half2  * yh_p  = Yh_ptr  + (b_in_w << 4) + (half16 << 3);
        const float2 * yds_p = Yds_ptr + (b_in_w << 1) + half16;

        float acc_u = 0.0f;
        float acc_g = 0.0f;

        auto dot_q4 = [&](const uint2 qa, const uint2 qb, float dw, const half2 yh[8], const float2 yds) -> float {
            half2 we, wo;
            no_int8x4_to_half2x2_sub_raw(qa.x, we, wo);
            half2 ha0 = __hmul2(we, yh[0]);
            half2 ha1 = __hmul2(wo, yh[1]);
            no_int8x4_to_half2x2_sub_raw(qa.y, we, wo);
            ha0 = __hfma2(we, yh[2], ha0);
            ha1 = __hfma2(wo, yh[3], ha1);
            no_int8x4_to_half2x2_sub_raw(qb.x, we, wo);
            ha0 = __hfma2(we, yh[4], ha0);
            ha1 = __hfma2(wo, yh[5], ha1);
            no_int8x4_to_half2x2_sub_raw(qb.y, we, wo);
            ha0 = __hfma2(we, yh[6], ha0);
            ha1 = __hfma2(wo, yh[7], ha1);
            const half2 hs = __hadd2(ha0, ha1);
            const float d  = __half2float(__hadd(__low2half(hs), __high2half(hs)));
            return fmaf(d, yds.x, yds.y) * dw;
        };

        for (int b0 = 0; b0 < n_b32; b0 += 16) {
            if (b0 + b_in_w < n_b32) {
                half2 yh[8];
                const uint4 * src = reinterpret_cast<const uint4 *>(yh_p);
                reinterpret_cast<uint4 *>(yh)[0] = __ldg(&src[0]);
                reinterpret_cast<uint4 *>(yh)[1] = __ldg(&src[1]);
                const float2 yds = __ldg(yds_p);

                const uint2 * up2 = reinterpret_cast<const uint2 *>(w_sup->qs + sup_q_off);
                const float d_u   = __half2float(__ldcs(&w_sup->d[sub]));
                const uint2 ua    = __ldcs(&up2[0]);
                const uint2 ub    = __ldcs(&up2[1]);

                const uint2 * gp2 = reinterpret_cast<const uint2 *>(g_sup->qs + sup_q_off);
                const float d_g   = __half2float(__ldcs(&g_sup->d[sub]));
                const uint2 ga    = __ldcs(&gp2[0]);
                const uint2 gb    = __ldcs(&gp2[1]);

                acc_u += dot_q4(ua, ub, d_u, yh, yds);
                acc_g += dot_q4(ga, gb, d_g, yh, yds);
            }
            w_sup += 4;
            g_sup += 4;
            yh_p  += 256;
            yds_p += 32;
        }

        acc_u += __shfl_xor_sync(0xffffffffu, acc_u, 16);
        acc_u += __shfl_xor_sync(0xffffffffu, acc_u, 8);
        acc_u += __shfl_xor_sync(0xffffffffu, acc_u, 4);
        acc_u += __shfl_xor_sync(0xffffffffu, acc_u, 2);
        acc_u += __shfl_xor_sync(0xffffffffu, acc_u, 1);

        acc_g += __shfl_xor_sync(0xffffffffu, acc_g, 16);
        acc_g += __shfl_xor_sync(0xffffffffu, acc_g, 8);
        acc_g += __shfl_xor_sync(0xffffffffu, acc_g, 4);
        acc_g += __shfl_xor_sync(0xffffffffu, acc_g, 2);
        acc_g += __shfl_xor_sync(0xffffffffu, acc_g, 1);

        if (lane == 0) {
            shexp_h_dst[row] = acc_u * ggml_cuda_op_silu_single(acc_g);
        }
        return;
    }

    // Router CTA: 4 rows/CTA (64 CTAs cover all 256 experts).
    const int row0 = blockIdx.x * 4;
    const float4 * x4 = reinterpret_cast<const float4 *>(X);
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    if constexpr (W_F16) {
        const int K8 = K >> 3;
        const uint4 * w80 = reinterpret_cast<const uint4 *>(static_cast<const half *>(W_router) + int64_t(row0 + 0) * K);
        const uint4 * w81 = reinterpret_cast<const uint4 *>(static_cast<const half *>(W_router) + int64_t(row0 + 1) * K);
        const uint4 * w82 = reinterpret_cast<const uint4 *>(static_cast<const half *>(W_router) + int64_t(row0 + 2) * K);
        const uint4 * w83 = reinterpret_cast<const uint4 *>(static_cast<const half *>(W_router) + int64_t(row0 + 3) * K);
        for (int j = tid; j < K8; j += 128) {
            const float4 x0 = __ldg(&x4[j * 2 + 0]);
            const float4 x1 = __ldg(&x4[j * 2 + 1]);
            const uint4  h0 = __ldg(&w80[j]);
            const uint4  h1 = __ldg(&w81[j]);
            const uint4  h2 = __ldg(&w82[j]);
            const uint4  h3 = __ldg(&w83[j]);
            auto acc_h8 = [&](const uint4 h, float s) -> float {
                const float2 a0 = __half22float2(*reinterpret_cast<const half2 *>(&h.x));
                const float2 a1 = __half22float2(*reinterpret_cast<const half2 *>(&h.y));
                const float2 a2 = __half22float2(*reinterpret_cast<const half2 *>(&h.z));
                const float2 a3 = __half22float2(*reinterpret_cast<const half2 *>(&h.w));
                s = fmaf(a0.x, x0.x, fmaf(a0.y, x0.y, fmaf(a1.x, x0.z, fmaf(a1.y, x0.w, s))));
                return fmaf(a2.x, x1.x, fmaf(a2.y, x1.y, fmaf(a3.x, x1.z, fmaf(a3.y, x1.w, s))));
            };
            s0 = acc_h8(h0, s0);
            s1 = acc_h8(h1, s1);
            s2 = acc_h8(h2, s2);
            s3 = acc_h8(h3, s3);
        }
    } else {
        const int K4 = K >> 2;
        const float4 * w40 = reinterpret_cast<const float4 *>(static_cast<const float *>(W_router) + int64_t(row0 + 0) * K);
        const float4 * w41 = reinterpret_cast<const float4 *>(static_cast<const float *>(W_router) + int64_t(row0 + 1) * K);
        const float4 * w42 = reinterpret_cast<const float4 *>(static_cast<const float *>(W_router) + int64_t(row0 + 2) * K);
        const float4 * w43 = reinterpret_cast<const float4 *>(static_cast<const float *>(W_router) + int64_t(row0 + 3) * K);
        for (int j = tid; j < K4; j += 128) {
            const float4 xv = __ldg(&x4[j]);
            const float4 a0 = __ldg(&w40[j]);
            const float4 a1 = __ldg(&w41[j]);
            const float4 a2 = __ldg(&w42[j]);
            const float4 a3 = __ldg(&w43[j]);
            s0 = fmaf(a0.x, xv.x, fmaf(a0.y, xv.y, fmaf(a0.z, xv.z, fmaf(a0.w, xv.w, s0))));
            s1 = fmaf(a1.x, xv.x, fmaf(a1.y, xv.y, fmaf(a1.z, xv.z, fmaf(a1.w, xv.w, s1))));
            s2 = fmaf(a2.x, xv.x, fmaf(a2.y, xv.y, fmaf(a2.z, xv.z, fmaf(a2.w, xv.w, s2))));
            s3 = fmaf(a3.x, xv.x, fmaf(a3.y, xv.y, fmaf(a3.z, xv.z, fmaf(a3.w, xv.w, s3))));
        }
    }

    __shared__ float sw[4][4];
    auto wred = [](float v) {
        v += __shfl_xor_sync(0xffffffffu, v, 16);
        v += __shfl_xor_sync(0xffffffffu, v, 8);
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        return v;
    };
    s0 = wred(s0);
    s1 = wred(s1);
    s2 = wred(s2);
    s3 = wred(s3);
    if (lane == 0) {
        sw[0][warp] = s0;
        sw[1][warp] = s1;
        sw[2][warp] = s2;
        sw[3][warp] = s3;
    }
    __syncthreads();
    if (tid < 4) {
        ws_logits[row0 + tid] = (sw[tid][0] + sw[tid][1]) + (sw[tid][2] + sw[tid][3]);
    }

    __shared__ int is_last;
    if (tid == 0) {
        __threadfence();
        const int old = atomicAdd(retire_ptr, 1);
        is_last = (old == N_ROUTER_CTAS - 1);
    }
    __syncthreads();
    if (!is_last || warp != 0) {
        return;
    }

    const float4 * w4 = reinterpret_cast<const float4 *>(ws_logits + lane * 8);
    const float4 a = w4[0];
    const float4 b = w4[1];
    float v[8] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };
    bool any_nan = false;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (__isnanf(v[i])) {
            any_nan = true;
            v[i] = -FLT_MAX;
        }
    }
    any_nan = __any_sync(0xffffffffu, any_nan);

    if (any_nan) {
        if (lane < n_expert_used) {
            ids[lane] = lane;
            const float ow = -FLT_MAX;
            const float w  = (with_norm ? (ow / (fmaxf(ow * (float) n_expert_used, clamp_val) + norm_bias)) : ow) * scale_val;
            weights[lane]     = w;
            weights_bak[lane] = w;
        }
        if (lane == 0) {
            *retire_ptr = 0;
        }
        return;
    }

    float ow = 0.0f;
    int   oi = 0;
    for (int k = 0; k < n_expert_used; ++k) {
        float mv = fmaxf(fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3])),
                         fmaxf(fmaxf(v[4], v[5]), fmaxf(v[6], v[7])));
        float gm = mv;
        gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, 16));
        gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, 8));
        gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, 4));
        gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, 2));
        gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, 1));
        const int wl = __ffs(__ballot_sync(0xffffffffu, mv == gm)) - 1;
        int wi = 0;
        if (lane == wl) {
            if      (v[0] == gm) { wi = 0; v[0] = -INFINITY; }
            else if (v[1] == gm) { wi = 1; v[1] = -INFINITY; }
            else if (v[2] == gm) { wi = 2; v[2] = -INFINITY; }
            else if (v[3] == gm) { wi = 3; v[3] = -INFINITY; }
            else if (v[4] == gm) { wi = 4; v[4] = -INFINITY; }
            else if (v[5] == gm) { wi = 5; v[5] = -INFINITY; }
            else if (v[6] == gm) { wi = 6; v[6] = -INFINITY; }
            else                 { wi = 7; v[7] = -INFINITY; }
        }
        wi = __shfl_sync(0xffffffffu, wi, wl);
        if (lane == k) {
            ow = gm;
            oi = wl * 8 + wi;
        }
    }

    const float max_l = __shfl_sync(0xffffffffu, ow, 0);
    const float e_top = (lane < n_expert_used) ? __expf(ow - max_l) : 0.0f;
    const float s_top = wred(e_top);

    float out_w = 0.0f;
    if (with_norm && norm_bias == 0.0f && s_top >= 256.0f * clamp_val) {
        out_w = (e_top / s_top) * scale_val;
    } else {
        float ls = __expf(a.x - max_l) + __expf(a.y - max_l) + __expf(a.z - max_l) + __expf(a.w - max_l)
                 + __expf(b.x - max_l) + __expf(b.y - max_l) + __expf(b.z - max_l) + __expf(b.w - max_l);
        const float inv_e = 1.0f / wred(ls);
        const float p_top = e_top * inv_e;
        if (with_norm) {
            const float denom_v = fmaxf(s_top * inv_e, clamp_val) + norm_bias;
            out_w = (p_top / denom_v) * scale_val;
        } else {
            out_w = p_top * scale_val;
        }
    }

    if (lane < n_expert_used) {
        ids[lane]         = oi;
        weights[lane]     = out_w;
        weights_bak[lane] = out_w;
    }
    if (lane == 0) {
        *retire_ptr = 0;
    }
#else
    GGML_UNUSED_VARS(W_router, X, ws_logits, retire_ptr, weights, weights_bak, ids,
                     W_up, W_gate, Yh_ptr, Yds_ptr, w_shexp_gate, shexp_h_dst, gate_scalar_dst,
                     K, M_sh, n_expert_used, with_norm, clamp_val, norm_bias, scale_val);
#endif
}

bool ggml_cuda_launch_f32_router_topk_moe_sm60(ggml_backend_cuda_context & ctx,
                                               const ggml_tensor *         w_gate,
                                               const ggml_tensor *         x_in,
                                               ggml_tensor *               weights,
                                               ggml_tensor *               ids,
                                               const ggml_tensor *         denom,
                                               const ggml_tensor *         scale,
                                               const ggml_cgraph *         cgraph,
                                               int                         after_idx) {
    if (!nv_opt_norm()) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!nv_is_130(cc) || ctx.mmvf_splitk_ws == nullptr || ctx.mmvf_splitk_retire == nullptr) {
        return false;
    }
    if (w_gate->type != GGML_TYPE_F32 || x_in->type != GGML_TYPE_F32 ||
            weights->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32) {
        return false;
    }
    const int64_t n_tokens = x_in->ne[1];
    if (w_gate->ne[1] != 256 || w_gate->ne[2] != 1 || w_gate->ne[3] != 1 ||
            n_tokens < 1 || n_tokens > 8 || x_in->ne[2] != 1 || x_in->ne[3] != 1 ||
            x_in->ne[0] != w_gate->ne[0] || (w_gate->ne[0] & 3) != 0) {
        return false;
    }
    if (!ggml_is_contiguous(w_gate) || !ggml_is_contiguous(x_in) ||
            !ggml_is_contiguous(weights) ||
            !ggml_cuda_is_aligned(w_gate, 16) || !ggml_cuda_is_aligned(x_in, 16)) {
        return false;
    }
    const int n_expert_used = (int) weights->ne[1];
    if (n_expert_used <= 0 || n_expert_used > 32 ||
            ids->nb[1] / ggml_type_size(ids->type) != 256 ||
            (n_tokens > 1 && weights->ne[2] != n_tokens)) {
        return false;
    }
    ctx.shexp_pre.valid = false;

    const bool  with_norm = denom != nullptr;
    float       clamp_val = -INFINITY;
    float       norm_bias = 0.0f;
    if (denom && denom->op == GGML_OP_SCALE) {
        norm_bias = ggml_get_op_params_f32(denom, 1);
    } else if (denom) {
        clamp_val = ggml_get_op_params_f32(denom, 0);
    }
    const float scale_val = scale ? ggml_get_op_params_f32(scale, 0) : 1.0f;
    float * ws     = ctx.mmvf_splitk_ws + (size_t) ctx.curr_stream_no * ggml_backend_cuda_context::MMVF_SPLITK_WS_FLOATS;
    int   * retire = ctx.mmvf_splitk_retire + ctx.curr_stream_no;
    const void * w_f16 = ((w_gate->ne[0] & 7) == 0)
        ? ggml_cuda_get_router_f16_weight(w_gate, ctx.stream())
        : nullptr;

    if (n_tokens > 1) {
        const int64_t x_s1 = (int64_t) (x_in->nb[1] / sizeof(float));
        auto launch_nc = [&](auto bn_tag) {
            constexpr int BN = decltype(bn_tag)::value;
            if (w_f16 != nullptr) {
                f32_router_topk_moe_nc_sm60<true, BN><<<128, 128, 0, ctx.stream()>>>(
                    w_f16, (const float *) x_in->data,
                    ws, retire, (float *) weights->data, (int32_t *) ids->data,
                    (int) w_gate->ne[0], x_s1, n_expert_used, with_norm, clamp_val, norm_bias, scale_val);
            } else {
                f32_router_topk_moe_nc_sm60<false, BN><<<128, 128, 0, ctx.stream()>>>(
                    w_gate->data, (const float *) x_in->data,
                    ws, retire, (float *) weights->data, (int32_t *) ids->data,
                    (int) w_gate->ne[0], x_s1, n_expert_used, with_norm, clamp_val, norm_bias, scale_val);
            }
        };
        switch ((int) n_tokens) {
            case 2: launch_nc(std::integral_constant<int, 2>{}); return true;
            case 3: launch_nc(std::integral_constant<int, 3>{}); return true;
            case 4: launch_nc(std::integral_constant<int, 4>{}); return true;
            case 5: launch_nc(std::integral_constant<int, 5>{}); return true;
            case 6: launch_nc(std::integral_constant<int, 6>{}); return true;
            case 7: launch_nc(std::integral_constant<int, 7>{}); return true;
            case 8: launch_nc(std::integral_constant<int, 8>{}); return true;
            default: return false;
        }
    }

    // Look ahead for upcoming Q8_0 shared-expert (up+gate+SwiGLU + scalar gate) sharing x_in.
    // Fuses 65 shared-expert CTAs alongside 64 router CTAs into 1 launch (zero extra VRAM via ws[256..547]).
    const bool opt_router_shexp = nv_opt_norm() && nv_opt_q();
    const int64_t K = w_gate->ne[0];
    if (opt_router_shexp && cgraph != nullptr && after_idx >= 0 && ctx.curr_stream_no == 0 &&
            (K & 127) == 0 && K >= 256) {
        const void   * cached_yh = nullptr;
        const float2 * yds_ptr   = nullptr;
        if (ctx.y_pack_cache_find(x_in->data, ggml_backend_cuda_context::Y_PACK_FMT_Q8_0_H2,
                K, 1, 1, x_in->nb[1], 0, cached_yh, yds_ptr)) {
            const int scan_end = std::min(cgraph->n_nodes, after_idx + 40);
            for (int k = after_idx; k + 7 < scan_end; ++k) {
                const ggml_tensor * n0 = cgraph->nodes[k];
                if (n0->op == GGML_OP_MUL_MAT) {
                    const ggml_tensor * mm_a  = n0;
                    const ggml_tensor * mm_b  = cgraph->nodes[k + 1];
                    const ggml_tensor * glu   = cgraph->nodes[k + 2];
                    const ggml_tensor * mm_dn = cgraph->nodes[k + 3];
                    const ggml_tensor * mm_g  = cgraph->nodes[k + 4];
                    const ggml_tensor * sig   = cgraph->nodes[k + 5];
                    const ggml_tensor * mul   = cgraph->nodes[k + 6];
                    const ggml_tensor * add   = cgraph->nodes[k + 7];
                    if (mm_b->op == GGML_OP_MUL_MAT && glu->op == GGML_OP_GLU &&
                            ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU &&
                            mm_dn->op == GGML_OP_MUL_MAT && mm_g->op == GGML_OP_MUL_MAT &&
                            sig->op == GGML_OP_UNARY && ggml_get_unary_op(sig) == GGML_UNARY_OP_SIGMOID &&
                            mul->op == GGML_OP_MUL && add->op == GGML_OP_ADD &&
                            mm_dn->src[1] == glu && sig->src[0] == mm_g) {
                        const ggml_tensor * mm_gate = nullptr;
                        const ggml_tensor * mm_up   = nullptr;
                        if      (glu->src[0] == mm_a && glu->src[1] == mm_b) { mm_gate = mm_a; mm_up = mm_b; }
                        else if (glu->src[0] == mm_b && glu->src[1] == mm_a) { mm_gate = mm_b; mm_up = mm_a; }
                        if (mm_up && mm_up->src[1] == x_in && mm_gate->src[1] == x_in && mm_g->src[1] == x_in) {
                            const ggml_tensor * w_up   = mm_up->src[0];
                            const ggml_tensor * w_gt   = mm_gate->src[0];
                            const ggml_tensor * w_sg   = mm_g->src[0];
                            if (w_up->type == GGML_TYPE_Q8_0 && w_gt->type == GGML_TYPE_Q8_0 &&
                                    w_sg->type == GGML_TYPE_F32 && w_up->ne[1] == 256 &&
                                    ggml_are_same_shape(w_up, w_gt) && ggml_are_same_stride(w_up, w_gt) &&
                                    w_sg->ne[0] == K && w_sg->ne[1] == 1 && w_sg->ne[2] == 1 && w_sg->ne[3] == 1 &&
                                    ggml_is_contiguous(w_sg) && ggml_cuda_is_aligned(w_sg, 16)) {
                                bool up_pad = false, gt_pad = false;
                                const void * w_up_p = ggml_cuda_get_padded_weight(w_up, ctx.stream(), &up_pad);
                                const void * w_gt_p = ggml_cuda_get_padded_weight(w_gt, ctx.stream(), &gt_pad);
                                if (up_pad && gt_pad) {
                                    float * ws_h    = ws + 256;
                                    float * ws_gate = ws + 512;
                                    float * ws_wbak = ws + 516;
                                    const unsigned int grid = (unsigned int) (64 + 1 + (w_up->ne[1] >> 2));
                                    if (w_f16 != nullptr) {
                                        f32_router_shexp_gu_sm60<true><<<grid, 128, 0, ctx.stream()>>>(
                                            w_f16, (const float *) x_in->data,
                                            ws, retire, (float *) weights->data, ws_wbak, (int32_t *) ids->data,
                                            reinterpret_cast<const super_q8_0_x4 *>(w_up_p),
                                            reinterpret_cast<const super_q8_0_x4 *>(w_gt_p),
                                            reinterpret_cast<const half2 *>(cached_yh), yds_ptr,
                                            (const float *) w_sg->data, ws_h, ws_gate,
                                            (int) K, (int) w_up->ne[1], n_expert_used,
                                            with_norm, clamp_val, norm_bias, scale_val);
                                    } else {
                                        f32_router_shexp_gu_sm60<false><<<grid, 128, 0, ctx.stream()>>>(
                                            w_gate->data, (const float *) x_in->data,
                                            ws, retire, (float *) weights->data, ws_wbak, (int32_t *) ids->data,
                                            reinterpret_cast<const super_q8_0_x4 *>(w_up_p),
                                            reinterpret_cast<const super_q8_0_x4 *>(w_gt_p),
                                            reinterpret_cast<const half2 *>(cached_yh), yds_ptr,
                                            (const float *) w_sg->data, ws_h, ws_gate,
                                            (int) K, (int) w_up->ne[1], n_expert_used,
                                            with_norm, clamp_val, norm_bias, scale_val);
                                    }
                                    ctx.shexp_pre = {
                                        true, x_in->data, w_up_p, w_gt_p, w_sg->data, weights->data,
                                        w_up->ne[1], K, n_expert_used, ws_h, ws_gate, ws_wbak
                                    };
                                    return true;
                                }
                            }
                            break;
                        }
                    }
                    // Abort lookahead if an intervening MUL_MAT could clobber mmvf_splitk_ws.
                    if ((n0->src[0]->type == GGML_TYPE_F16 && n0->src[0]->ne[1] <= 4) ||
                            (n0->src[0]->type == GGML_TYPE_F32 && n0->src[0]->ne[1] == 256)) {
                        break;
                    }
                }
                if (!ggml_cuda_is_view_or_noop(n0) && shexp_tail_overlaps(n0, x_in)) {
                    break;
                }
            }
        }
    }

    if (w_f16 != nullptr) {
        f32_router_topk_moe_sm60<true><<<128, 128, 0, ctx.stream()>>>(
            w_f16, (const float *) x_in->data,
            ws, retire, (float *) weights->data, (int32_t *) ids->data,
            (int) w_gate->ne[0], n_expert_used, with_norm, clamp_val, norm_bias, scale_val);
        return true;
    }
    f32_router_topk_moe_sm60<false><<<128, 128, 0, ctx.stream()>>>(
        w_gate->data, (const float *) x_in->data,
        ws, retire, (float *) weights->data, (int32_t *) ids->data,
        (int) w_gate->ne[0], n_expert_used, with_norm, clamp_val, norm_bias, scale_val);
    return true;
}

static bool shexp_tail_overlaps(const ggml_tensor * a, const ggml_tensor * b) {
    auto span_end = [](const ggml_tensor * t) -> size_t {
        size_t sz = ggml_nbytes(t);
        if (t->ne[1] > 1 && t->nb[1] > 0) {
            const size_t s1 = (size_t) (t->ne[1] - 1) * t->nb[1] + (size_t) t->ne[0] * t->nb[0];
            if (s1 > sz) sz = s1;
        }
        return sz;
    };
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(a->data);
    const uintptr_t a1 = a0 + span_end(a);
    const uintptr_t b0 = reinterpret_cast<uintptr_t>(b->data);
    const uintptr_t b1 = b0 + span_end(b);
    return a0 < b1 && b0 < a1;
}

int ggml_cuda_try_shexp_tail_fused(ggml_backend_cuda_context & ctx,
                                   const ggml_cgraph *         cgraph,
                                   int                         i) {
    if (!nv_opt_norm()) {
        return 0;
    }

    const ggml_tensor * node = cgraph->nodes[i];
    bool apply_sigmoid = false;
    const ggml_tensor * gate    = nullptr;
    const ggml_tensor * shexp   = nullptr;
    const ggml_tensor * moe_out = nullptr;
    const ggml_tensor * add_dst = nullptr;
    int nodes_to_skip = 0;

    if (node->op == GGML_OP_MUL_MAT) {
        static const enum ggml_op ops4[4] = { GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD };
        const int out_idx = i + 3;
        if (!ggml_can_fuse_subgraph(cgraph, i, 4, ops4, &out_idx, 1)) {
            return 0;
        }
        const ggml_tensor * mm  = cgraph->nodes[i];
        const ggml_tensor * sig = cgraph->nodes[i + 1];
        const ggml_tensor * mul = cgraph->nodes[i + 2];
        const ggml_tensor * add = cgraph->nodes[i + 3];
        if (ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || sig->src[0] != mm) {
            return 0;
        }
        const ggml_tensor * w_g = mm->src[0];
        const ggml_tensor * x_g = mm->src[1];
        if (w_g->type != GGML_TYPE_F32 || x_g->type != GGML_TYPE_F32 || mm->type != GGML_TYPE_F32 ||
                w_g->ne[1] != 1 || w_g->ne[2] != 1 || w_g->ne[3] != 1 ||
                x_g->ne[2] != 1 || x_g->ne[3] != 1 ||
                !ggml_is_contiguous(w_g) || !ggml_is_contiguous(x_g) ||
                !ggml_cuda_is_aligned(w_g, 16) || !ggml_cuda_is_aligned(x_g, 16) ||
                (w_g->ne[0] & 3) != 0 || (x_g->nb[1] % 16) != 0) {
            return 0;
        }
        if (mul->src[0] == sig && mul->src[1] != sig) {
            shexp = mul->src[1];
        } else if (mul->src[1] == sig && mul->src[0] != sig) {
            shexp = mul->src[0];
        } else {
            return 0;
        }
        if (add->src[0] == mul && add->src[1] != mul) {
            moe_out = add->src[1];
        } else if (add->src[1] == mul && add->src[0] != mul) {
            moe_out = add->src[0];
        } else {
            return 0;
        }
        add_dst = add;
        const int64_t M        = shexp->ne[0];
        const int64_t n_tokens = shexp->ne[1];
        if (shexp->type != GGML_TYPE_F32 || moe_out->type != GGML_TYPE_F32 || add_dst->type != GGML_TYPE_F32 ||
                !ggml_is_contiguous(shexp) || !ggml_is_contiguous(moe_out) || !ggml_is_contiguous(add_dst) ||
                shexp->ne[2] != 1 || shexp->ne[3] != 1 ||
                !ggml_are_same_shape(shexp, moe_out) || !ggml_are_same_shape(shexp, add_dst) ||
                x_g->ne[1] != n_tokens || M < 4 || (M & 3) != 0 || n_tokens <= 0 || n_tokens > 65535 ||
                !ggml_cuda_is_aligned(shexp, 16) || !ggml_cuda_is_aligned(moe_out, 16) || !ggml_cuda_is_aligned(add_dst, 16)) {
            return 0;
        }
        if (shexp_tail_overlaps(w_g, add_dst) || shexp_tail_overlaps(x_g, add_dst)) {
            return 0;
        }
        if (shexp->data != add_dst->data && shexp_tail_overlaps(shexp, add_dst)) {
            return 0;
        }
        if (moe_out->data != add_dst->data && shexp_tail_overlaps(moe_out, add_dst)) {
            return 0;
        }
        half * ar_peer = nullptr;
        if (ctx.ar_push.peer != nullptr && !ctx.ar_push.pushed &&
                ctx.ar_push.node == add_dst && ctx.ar_push.ne == M * n_tokens &&
                (((uintptr_t) ctx.ar_push.peer) & 7) == 0) {
            ar_peer = ctx.ar_push.peer;
            ctx.ar_push.pushed = true;
        }
        const dim3 grid(1, (unsigned int) n_tokens, 1);
        shexp_gate_tail_f32<<<grid, 512, 0, ctx.stream()>>>(
            (const float *) w_g->data, (const float *) x_g->data,
            (const float *) moe_out->data, (const float *) shexp->data,
            (float *) add_dst->data, (int) w_g->ne[0], (int) M, (int) n_tokens,
            (int64_t) (x_g->nb[1] / sizeof(float)), ar_peer);
        return 3;
    }

    if (node->op == GGML_OP_UNARY) {
        static const enum ggml_op ops3[3] = { GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD };
        const int out_idx = i + 2;
        if (!ggml_can_fuse_subgraph(cgraph, i, 3, ops3, &out_idx, 1)) {
            return 0;
        }
        const ggml_tensor * sig = cgraph->nodes[i];
        const ggml_tensor * mul = cgraph->nodes[i + 1];
        const ggml_tensor * add = cgraph->nodes[i + 2];
        if (ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID) {
            return 0;
        }
        if (mul->src[0] == sig && mul->src[1] != sig) {
            shexp = mul->src[1];
        } else if (mul->src[1] == sig && mul->src[0] != sig) {
            shexp = mul->src[0];
        } else {
            return 0;
        }
        if (add->src[0] == mul && add->src[1] != mul) {
            moe_out = add->src[1];
        } else if (add->src[1] == mul && add->src[0] != mul) {
            moe_out = add->src[0];
        } else {
            return 0;
        }
        gate          = sig->src[0];
        add_dst       = add;
        apply_sigmoid = true;
        nodes_to_skip = 2;
    } else if (node->op == GGML_OP_MUL) {
        static const enum ggml_op ops2[2] = { GGML_OP_MUL, GGML_OP_ADD };
        const int out_idx = i + 1;
        if (!ggml_can_fuse_subgraph(cgraph, i, 2, ops2, &out_idx, 1)) {
            return 0;
        }
        const ggml_tensor * mul = cgraph->nodes[i];
        const ggml_tensor * add = cgraph->nodes[i + 1];
        if (mul->src[0]->ne[0] == 1 && mul->src[1]->ne[0] > 1) {
            gate  = mul->src[0];
            shexp = mul->src[1];
        } else if (mul->src[1]->ne[0] == 1 && mul->src[0]->ne[0] > 1) {
            gate  = mul->src[1];
            shexp = mul->src[0];
        } else {
            return 0;
        }
        if (add->src[0] == mul && add->src[1] != mul) {
            moe_out = add->src[1];
        } else if (add->src[1] == mul && add->src[0] != mul) {
            moe_out = add->src[0];
        } else {
            return 0;
        }
        add_dst       = add;
        apply_sigmoid = false;
        nodes_to_skip = 1;
    } else {
        return 0;
    }

    if (gate->type != GGML_TYPE_F32 || shexp->type != GGML_TYPE_F32 ||
            moe_out->type != GGML_TYPE_F32 || add_dst->type != GGML_TYPE_F32) {
        return 0;
    }
    if (gate->nb[0] != sizeof(float) || (gate->nb[1] % sizeof(float)) != 0 ||
            !ggml_is_contiguous(shexp) ||
            !ggml_is_contiguous(moe_out) || !ggml_is_contiguous(add_dst)) {
        return 0;
    }
    if (gate->ne[0] != 1 || gate->ne[2] != 1 || gate->ne[3] != 1 ||
            shexp->ne[2] != 1 || shexp->ne[3] != 1 ||
            !ggml_are_same_shape(shexp, moe_out) || !ggml_are_same_shape(shexp, add_dst)) {
        return 0;
    }
    const int64_t M        = shexp->ne[0];
    const int64_t n_tokens = shexp->ne[1];
    if (gate->ne[1] != n_tokens || M < 4 || (M & 3) != 0 || n_tokens <= 0 || n_tokens > 65535) {
        return 0;
    }
    if (!ggml_cuda_is_aligned(shexp, 16) || !ggml_cuda_is_aligned(moe_out, 16) || !ggml_cuda_is_aligned(add_dst, 16)) {
        return 0;
    }
    // Reject unsafe aliasing where add_dst overwrites scalar gate or partially overlaps vectors.
    if (shexp_tail_overlaps(gate, add_dst)) {
        return 0;
    }
    if (shexp->data != add_dst->data && shexp_tail_overlaps(shexp, add_dst)) {
        return 0;
    }
    if (moe_out->data != add_dst->data && shexp_tail_overlaps(moe_out, add_dst)) {
        return 0;
    }

    const int M4 = (int) (M >> 2);
    const int64_t gate_s1 = (int64_t) (gate->nb[1] / sizeof(float));
    const dim3 grid((unsigned int) ((M4 + 255) / 256), (unsigned int) n_tokens, 1);
    if (apply_sigmoid) {
        shexp_tail_f32<true><<<grid, 256, 0, ctx.stream()>>>(
            (const float *) moe_out->data, (const float *) shexp->data,
            (const float *) gate->data, (float *) add_dst->data, (int) M, (int) n_tokens, gate_s1);
    } else {
        shexp_tail_f32<false><<<grid, 256, 0, ctx.stream()>>>(
            (const float *) moe_out->data, (const float *) shexp->data,
            (const float *) gate->data, (float *) add_dst->data, (int) M, (int) n_tokens, gate_s1);
    }
    return nodes_to_skip;
}

// NV130 (sm_60): Fused shared-expert gate+up+SwiGLU (blocks 0..grid_m-1) + scalar gate sigmoid (block grid_m).
// Eliminates standalone 1-CTA shexp_gate_inp dot launch with zero extra wave on 56 SMs (64->65 CTAs).
static __global__ void __launch_bounds__(128, 6) q8_0_shexp_gu_and_gate_sm60(
        const super_q8_0_x4 * __restrict__ W_up,
        const super_q8_0_x4 * __restrict__ W_gate,
        const half2         * __restrict__ Yh_ptr,
        const float2        * __restrict__ Yds_ptr,
        const float         * __restrict__ w_shexp_gate,
        const float         * __restrict__ x_f32,
        float               * __restrict__ shexp_h_dst,
        float               * __restrict__ gate_scalar_dst,
        const float         * __restrict__ weights_in,
        float               * __restrict__ weights_dst,
        const float         * __restrict__ es_in,
        float               * __restrict__ es_dst,
        const int M_sh,
        const int K,
        const int n_exp) {
#if NV130
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grid_m = M_sh >> 2;

    if (blockIdx.x == grid_m) {
        if (weights_dst && tid < n_exp) {
            weights_dst[tid] = __ldg(&weights_in[tid]);
        }
        if (es_dst && tid < n_exp) {
            es_dst[tid] = __ldg(&es_in[tid]);
        }
        const int K4 = K >> 2;
        const float4 * wg4 = reinterpret_cast<const float4 *>(w_shexp_gate);
        const float4 * x4  = reinterpret_cast<const float4 *>(x_f32);
        float dot = 0.0f;
        for (int j = tid; j < K4; j += 128) {
            const float4 wv = __ldg(&wg4[j]);
            const float4 xv = __ldg(&x4[j]);
            dot = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, dot))));
        }
        dot += __shfl_xor_sync(0xffffffffu, dot, 16);
        dot += __shfl_xor_sync(0xffffffffu, dot, 8);
        dot += __shfl_xor_sync(0xffffffffu, dot, 4);
        dot += __shfl_xor_sync(0xffffffffu, dot, 2);
        dot += __shfl_xor_sync(0xffffffffu, dot, 1);
        __shared__ float s_g[4];
        if (lane == 0) {
            s_g[warp] = dot;
        }
        __syncthreads();
        if (tid == 0) {
            const float tot = (s_g[0] + s_g[1]) + (s_g[2] + s_g[3]);
            *gate_scalar_dst = 1.0f / (1.0f + __expf(-tot));
        }
        return;
    }

    const int row = blockIdx.x * 4 + warp;
    if (row >= M_sh) {
        return;
    }

    const int n_b32     = K >> 5;
    const int b_in_w    = lane >> 1;
    const int half16    = lane & 1;
    const int sub       = b_in_w & 3;
    const int sup_q_off = sub * 32 + half16 * 16;

    const super_q8_0_x4 * w_sup = W_up   + int64_t(row) * (K >> 7) + (b_in_w >> 2);
    const super_q8_0_x4 * g_sup = W_gate + int64_t(row) * (K >> 7) + (b_in_w >> 2);
    const half2  * yh_p  = Yh_ptr  + (b_in_w << 4) + (half16 << 3);
    const float2 * yds_p = Yds_ptr + (b_in_w << 1) + half16;

    float acc_u = 0.0f;
    float acc_g = 0.0f;

    auto dot_q4 = [&](const uint32_t q4[4], float dw, const half2 yh[8], const float2 yds) -> float {
        half2 w[8];
        no_int8x4_to_half2x2_sub_raw(q4[0], w[0], w[1]);
        no_int8x4_to_half2x2_sub_raw(q4[1], w[2], w[3]);
        no_int8x4_to_half2x2_sub_raw(q4[2], w[4], w[5]);
        no_int8x4_to_half2x2_sub_raw(q4[3], w[6], w[7]);
        half2 ha0 = __hmul2(w[0], yh[0]);
        half2 ha1 = __hmul2(w[1], yh[1]);
        ha0 = __hfma2(w[2], yh[2], ha0);
        ha1 = __hfma2(w[3], yh[3], ha1);
        ha0 = __hfma2(w[4], yh[4], ha0);
        ha1 = __hfma2(w[5], yh[5], ha1);
        ha0 = __hfma2(w[6], yh[6], ha0);
        ha1 = __hfma2(w[7], yh[7], ha1);
        const half2 hs = __hadd2(ha0, ha1);
        const float d  = __half2float(__hadd(__low2half(hs), __high2half(hs)));
        return fmaf(d, yds.x, yds.y) * dw;
    };

    for (int b0 = 0; b0 < n_b32; b0 += 16) {
        if (b0 + b_in_w < n_b32) {
            half2 yh[8];
            const uint4 * src = reinterpret_cast<const uint4 *>(yh_p);
            reinterpret_cast<uint4 *>(yh)[0] = __ldg(&src[0]);
            reinterpret_cast<uint4 *>(yh)[1] = __ldg(&src[1]);
            const float2 yds = __ldg(yds_p);

            const uint2 * up2 = reinterpret_cast<const uint2 *>(w_sup->qs + sup_q_off);
            const float d_u   = __half2float(__ldcs(&w_sup->d[sub]));
            const uint2 ua    = __ldcs(&up2[0]);
            const uint2 ub    = __ldcs(&up2[1]);
            const uint32_t uq[4] = { ua.x, ua.y, ub.x, ub.y };
            acc_u += dot_q4(uq, d_u, yh, yds);

            const uint2 * gp2 = reinterpret_cast<const uint2 *>(g_sup->qs + sup_q_off);
            const float d_g   = __half2float(__ldcs(&g_sup->d[sub]));
            const uint2 ga    = __ldcs(&gp2[0]);
            const uint2 gb    = __ldcs(&gp2[1]);
            const uint32_t gq[4] = { ga.x, ga.y, gb.x, gb.y };
            acc_g += dot_q4(gq, d_g, yh, yds);
        }
        w_sup += 4;
        g_sup += 4;
        yh_p  += 256;
        yds_p += 32;
    }

    acc_u += __shfl_xor_sync(0xffffffffu, acc_u, 16);
    acc_u += __shfl_xor_sync(0xffffffffu, acc_u, 8);
    acc_u += __shfl_xor_sync(0xffffffffu, acc_u, 4);
    acc_u += __shfl_xor_sync(0xffffffffu, acc_u, 2);
    acc_u += __shfl_xor_sync(0xffffffffu, acc_u, 1);

    acc_g += __shfl_xor_sync(0xffffffffu, acc_g, 16);
    acc_g += __shfl_xor_sync(0xffffffffu, acc_g, 8);
    acc_g += __shfl_xor_sync(0xffffffffu, acc_g, 4);
    acc_g += __shfl_xor_sync(0xffffffffu, acc_g, 2);
    acc_g += __shfl_xor_sync(0xffffffffu, acc_g, 1);

    if (lane == 0) {
        shexp_h_dst[row] = acc_u * ggml_cuda_op_silu_single(acc_g);
    }
#else
    GGML_UNUSED_VARS(W_up, W_gate, Yh_ptr, Yds_ptr, w_shexp_gate, x_f32, shexp_h_dst, gate_scalar_dst,
                     weights_in, weights_dst, es_in, es_dst, M_sh, K, n_exp);
#endif
}

// NV130 (sm_60): Multi-token (BN=2..4) fused shared-expert gate+up+SwiGLU (blocks 0..grid_m-1)
// + scalar gate sigmoid (block grid_m). Reads W_up/W_gate ONCE across all BN tokens.
template <int BN>
static __global__ void __launch_bounds__(128, (BN <= 3) ? 6 : 4) q8_0_shexp_gu_and_gate_nc_sm60(
        const super_q8_0_x4 * __restrict__ W_up,
        const super_q8_0_x4 * __restrict__ W_gate,
        const half2         * __restrict__ Yh_ptr,
        const float2        * __restrict__ Yds_ptr,
        const float         * __restrict__ w_shexp_gate,
        const float         * __restrict__ x_f32,
        float               * __restrict__ shexp_h_dst,
        float               * __restrict__ gate_scalar_dst,
        const float         * __restrict__ weights_in,
        float               * __restrict__ weights_dst,
        const float         * __restrict__ es_in,
        float               * __restrict__ es_dst,
        const int M_sh,
        const int K,
        const int n_exp,
        const int64_t x_s1) {
#if NV130
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grid_m = M_sh >> 2;

    if (blockIdx.x == grid_m) {
        const int total_w = BN * n_exp;
        if (weights_dst && tid < total_w) {
            weights_dst[tid] = __ldg(&weights_in[tid]);
        }
        if (es_dst && tid < total_w) {
            es_dst[tid] = __ldg(&es_in[tid]);
        }
        const int K4 = K >> 2;
        const float4 * wg4 = reinterpret_cast<const float4 *>(w_shexp_gate);
        float dot[BN];
        #pragma unroll
        for (int t = 0; t < BN; ++t) dot[t] = 0.0f;
        for (int j = tid; j < K4; j += 128) {
            const float4 wv = __ldg(&wg4[j]);
            #pragma unroll
            for (int t = 0; t < BN; ++t) {
                const float4 xv = __ldg(&reinterpret_cast<const float4 *>(x_f32 + int64_t(t) * x_s1)[j]);
                dot[t] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, dot[t]))));
            }
        }
        __shared__ float s_g[BN][4];
        #pragma unroll
        for (int t = 0; t < BN; ++t) {
            float d = dot[t];
            d += __shfl_xor_sync(0xffffffffu, d, 16);
            d += __shfl_xor_sync(0xffffffffu, d, 8);
            d += __shfl_xor_sync(0xffffffffu, d, 4);
            d += __shfl_xor_sync(0xffffffffu, d, 2);
            d += __shfl_xor_sync(0xffffffffu, d, 1);
            if (lane == 0) {
                s_g[t][warp] = d;
            }
        }
        __syncthreads();
        if (tid < BN) {
            const float tot = (s_g[tid][0] + s_g[tid][1]) + (s_g[tid][2] + s_g[tid][3]);
            gate_scalar_dst[tid] = 1.0f / (1.0f + __expf(-tot));
        }
        return;
    }

    const int row = blockIdx.x * 4 + warp;
    if (row >= M_sh) {
        return;
    }

    const int n_b32     = K >> 5;
    const int n_b16     = K >> 4;
    const int K2        = K >> 1;
    const int b_in_w    = lane >> 1;
    const int half16    = lane & 1;
    const int sub       = b_in_w & 3;
    const int sup_q_off = sub * 32 + half16 * 16;

    const super_q8_0_x4 * w_sup = W_up   + int64_t(row) * (K >> 7) + (b_in_w >> 2);
    const super_q8_0_x4 * g_sup = W_gate + int64_t(row) * (K >> 7) + (b_in_w >> 2);
    const half2  * yh_p  = Yh_ptr  + (b_in_w << 4) + (half16 << 3);
    const float2 * yds_p = Yds_ptr + (b_in_w << 1) + half16;

    float acc_u[BN], acc_g[BN];
    #pragma unroll
    for (int t = 0; t < BN; ++t) {
        acc_u[t] = 0.0f;
        acc_g[t] = 0.0f;
    }

    auto dot_q4 = [&](const uint2 qa, const uint2 qb, float dw, const half2 yh[8], const float2 yds) -> float {
        half2 we, wo;
        no_int8x4_to_half2x2_sub_raw(qa.x, we, wo);
        half2 ha0 = __hmul2(we, yh[0]);
        half2 ha1 = __hmul2(wo, yh[1]);
        no_int8x4_to_half2x2_sub_raw(qa.y, we, wo);
        ha0 = __hfma2(we, yh[2], ha0);
        ha1 = __hfma2(wo, yh[3], ha1);
        no_int8x4_to_half2x2_sub_raw(qb.x, we, wo);
        ha0 = __hfma2(we, yh[4], ha0);
        ha1 = __hfma2(wo, yh[5], ha1);
        no_int8x4_to_half2x2_sub_raw(qb.y, we, wo);
        ha0 = __hfma2(we, yh[6], ha0);
        ha1 = __hfma2(wo, yh[7], ha1);
        const half2 hs = __hadd2(ha0, ha1);
        const float d  = __half2float(__hadd(__low2half(hs), __high2half(hs)));
        return fmaf(d, yds.x, yds.y) * dw;
    };

    for (int b0 = 0; b0 < n_b32; b0 += 16) {
        if (b0 + b_in_w < n_b32) {
            const uint2 * up2 = reinterpret_cast<const uint2 *>(w_sup->qs + sup_q_off);
            const float d_u   = __half2float(__ldcs(&w_sup->d[sub]));
            const uint2 ua    = __ldcs(&up2[0]);
            const uint2 ub    = __ldcs(&up2[1]);

            const uint2 * gp2 = reinterpret_cast<const uint2 *>(g_sup->qs + sup_q_off);
            const float d_g   = __half2float(__ldcs(&g_sup->d[sub]));
            const uint2 ga    = __ldcs(&gp2[0]);
            const uint2 gb    = __ldcs(&gp2[1]);

            #pragma unroll
            for (int t = 0; t < BN; ++t) {
                half2 yh[8];
                const uint4 * src = reinterpret_cast<const uint4 *>(yh_p + int64_t(t) * K2);
                reinterpret_cast<uint4 *>(yh)[0] = __ldg(&src[0]);
                reinterpret_cast<uint4 *>(yh)[1] = __ldg(&src[1]);
                const float2 yds = __ldg(yds_p + int64_t(t) * n_b16);
                acc_u[t] += dot_q4(ua, ub, d_u, yh, yds);
                acc_g[t] += dot_q4(ga, gb, d_g, yh, yds);
            }
        }
        w_sup += 4;
        g_sup += 4;
        yh_p  += 256;
        yds_p += 32;
    }

    #pragma unroll
    for (int t = 0; t < BN; ++t) {
        float u = acc_u[t];
        u += __shfl_xor_sync(0xffffffffu, u, 16);
        u += __shfl_xor_sync(0xffffffffu, u, 8);
        u += __shfl_xor_sync(0xffffffffu, u, 4);
        u += __shfl_xor_sync(0xffffffffu, u, 2);
        u += __shfl_xor_sync(0xffffffffu, u, 1);

        float g = acc_g[t];
        g += __shfl_xor_sync(0xffffffffu, g, 16);
        g += __shfl_xor_sync(0xffffffffu, g, 8);
        g += __shfl_xor_sync(0xffffffffu, g, 4);
        g += __shfl_xor_sync(0xffffffffu, g, 2);
        g += __shfl_xor_sync(0xffffffffu, g, 1);

        if (lane == 0) {
            shexp_h_dst[int64_t(t) * M_sh + row] = u * ggml_cuda_op_silu_single(g);
        }
    }
#else
    GGML_UNUSED_VARS(W_up, W_gate, Yh_ptr, Yds_ptr, w_shexp_gate, x_f32, shexp_h_dst, gate_scalar_dst,
                     weights_in, weights_dst, es_in, es_dst, M_sh, K, n_exp, x_s1);
#endif
}

// NV130 (sm_60): Fused K=256 Q8_0 shexp_down (8 lanes/row, 0 idle lanes) + inline SMEM Y pack
// + deterministic MoE weighted reduction + gated residual add (supports N=1..4 via blockIdx.y).
// Replaces q8_0_pack_y_h2_sm60 + shexp_down + moe_weighted_reduction_f32 + shexp_gate_tail_f32.
template <bool MULTI_TOK = false>
static __global__ void __launch_bounds__(128, 8) q8_0_shexp_down_8l_moe_tail_sm60(
        const super_q8_0_x4 * __restrict__ W_down,
        const float         * __restrict__ shexp_h,
        const float         * __restrict__ gate_scalar,
        const float         * __restrict__ experts,
        const float         * __restrict__ expert_scale,
        const float         * __restrict__ weights,
        float               * __restrict__ dst,
        const int M_out,
        const int n_exp,
        half                * __restrict__ peer_out = nullptr) {
#if NV130
    if constexpr (MULTI_TOK) {
        const int tok = blockIdx.y;
        shexp_h     += int64_t(tok) * 256;
        gate_scalar += tok;
        experts     += int64_t(tok) * n_exp * M_out;
        if (expert_scale != nullptr) expert_scale += int64_t(tok) * n_exp;
        weights     += int64_t(tok) * n_exp;
        dst         += int64_t(tok) * M_out;
        if (peer_out != nullptr) peer_out += int64_t(tok) * M_out;
    }
    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int lane_k = lane & 7;
    const int r_in_w = lane >> 3;
    const int row    = blockIdx.x * 16 + warp * 4 + r_in_w;

    __shared__ alignas(16) uint4 sYh[32];
    __shared__ float2 sYds[16];
    __shared__ float  s_sh[16];

    // Pack K=256 (16x 16-elem blocks) once into SMEM, eliminating standalone q8_0_pack_y_h2_sm60.
    if (tid < 16) {
        const float4 * f4 = reinterpret_cast<const float4 *>(shexp_h + tid * 16);
        const float4 a = __ldg(&f4[0]);
        const float4 b = __ldg(&f4[1]);
        const float4 c = __ldg(&f4[2]);
        const float4 d = __ldg(&f4[3]);
        float amax = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w)));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)), fmaxf(fabsf(b.z), fabsf(b.w))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(c.x), fabsf(c.y)), fmaxf(fabsf(c.z), fabsf(c.w))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(d.x), fabsf(d.y)), fmaxf(fabsf(d.z), fabsf(d.w))));
        const float ysum = ((a.x + a.y) + (a.z + a.w)) + ((b.x + b.y) + (b.z + b.w))
                         + ((c.x + c.y) + (c.z + c.w)) + ((d.x + d.y) + (d.z + d.w));
        const float inv = (amax > 0.0f) ? __fdividef(2048.0f, amax) : 0.0f;
        uint4 u0, u1;
        half2 * h0 = reinterpret_cast<half2 *>(&u0);
        half2 * h1 = reinterpret_cast<half2 *>(&u1);
        h0[0] = __float22half2_rn(make_float2(a.x * inv, a.z * inv));
        h0[1] = __float22half2_rn(make_float2(a.y * inv, a.w * inv));
        h0[2] = __float22half2_rn(make_float2(b.x * inv, b.z * inv));
        h0[3] = __float22half2_rn(make_float2(b.y * inv, b.w * inv));
        h1[0] = __float22half2_rn(make_float2(c.x * inv, c.z * inv));
        h1[1] = __float22half2_rn(make_float2(c.y * inv, c.w * inv));
        h1[2] = __float22half2_rn(make_float2(d.x * inv, d.z * inv));
        h1[3] = __float22half2_rn(make_float2(d.y * inv, d.w * inv));
        sYh[tid * 2 + 0] = u0;
        sYh[tid * 2 + 1] = u1;
        sYds[tid] = make_float2(amax * 2048.0f, -128.0f * ysum);
    }
    __syncthreads();

    const int sp_i = lane_k >> 2;
    const int blk  = lane_k & 3;
    const super_q8_0_x4 * sp = W_down + int64_t(row) * 2 + sp_i;
    const uint2 * qp = reinterpret_cast<const uint2 *>(sp->qs + blk * 32);
    const uint2 q0 = MULTI_TOK ? __ldg(&qp[0]) : __ldcs(&qp[0]);
    const uint2 q1 = MULTI_TOK ? __ldg(&qp[1]) : __ldcs(&qp[1]);
    const uint2 q2 = MULTI_TOK ? __ldg(&qp[2]) : __ldcs(&qp[2]);
    const uint2 q3 = MULTI_TOK ? __ldg(&qp[3]) : __ldcs(&qp[3]);
    const float dw = __half2float(MULTI_TOK ? __ldg(&sp->d[blk]) : __ldcs(&sp->d[blk]));

    const int b16 = lane_k << 1;
    const uint4 y0a = sYh[b16 * 2 + 0];
    const uint4 y0b = sYh[b16 * 2 + 1];
    const uint4 y1a = sYh[b16 * 2 + 2];
    const uint4 y1b = sYh[b16 * 2 + 3];
    const float2 ds0 = sYds[b16 + 0];
    const float2 ds1 = sYds[b16 + 1];
    const half2 * h0a = reinterpret_cast<const half2 *>(&y0a);
    const half2 * h0b = reinterpret_cast<const half2 *>(&y0b);
    const half2 * h1a = reinterpret_cast<const half2 *>(&y1a);
    const half2 * h1b = reinterpret_cast<const half2 *>(&y1b);

    half2 we, wo;
    no_int8x4_to_half2x2_sub_raw(q0.x, we, wo);
    half2 a0 = __hfma2(wo, h0a[1], __hmul2(we, h0a[0]));
    no_int8x4_to_half2x2_sub_raw(q0.y, we, wo);
    a0 = __hfma2(we, h0a[2], a0);
    a0 = __hfma2(wo, h0a[3], a0);
    no_int8x4_to_half2x2_sub_raw(q1.x, we, wo);
    a0 = __hfma2(we, h0b[0], a0);
    a0 = __hfma2(wo, h0b[1], a0);
    no_int8x4_to_half2x2_sub_raw(q1.y, we, wo);
    a0 = __hfma2(we, h0b[2], a0);
    a0 = __hfma2(wo, h0b[3], a0);

    no_int8x4_to_half2x2_sub_raw(q2.x, we, wo);
    half2 a1 = __hfma2(wo, h1a[1], __hmul2(we, h1a[0]));
    no_int8x4_to_half2x2_sub_raw(q2.y, we, wo);
    a1 = __hfma2(we, h1a[2], a1);
    a1 = __hfma2(wo, h1a[3], a1);
    no_int8x4_to_half2x2_sub_raw(q3.x, we, wo);
    a1 = __hfma2(we, h1b[0], a1);
    a1 = __hfma2(wo, h1b[1], a1);
    no_int8x4_to_half2x2_sub_raw(q3.y, we, wo);
    a1 = __hfma2(we, h1b[2], a1);
    a1 = __hfma2(wo, h1b[3], a1);

    const float2 f0 = __half22float2(a0);
    const float2 f1 = __half22float2(a1);
    float acc = (((f0.x + f0.y) * ds0.x + ds0.y) + ((f1.x + f1.y) * ds1.x + ds1.y)) * dw;
    acc += __shfl_xor_sync(0xffffffffu, acc, 4);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);

    if (lane_k == 0) {
        s_sh[warp * 4 + r_in_w] = acc;
    }
    __syncthreads();

    // 16 contiguous rows -> coalesced 64B load per expert across the half-warp.
    if (tid < 16) {
        const int out_row = blockIdx.x * 16 + tid;
        const float g = __ldg(gate_scalar);
        float moe_sum = 0.0f;
        for (int e = 0; e < n_exp; ++e) {
            const float es = expert_scale ? __ldg(&expert_scale[e]) : 1.0f;
            moe_sum += (__ldg(&experts[int64_t(e) * M_out + out_row]) * es) * __ldg(&weights[e]);
        }
        const float v = fmaf(g, s_sh[tid], moe_sum);
        dst[out_row] = v;
        if (peer_out != nullptr) {
            s_sh[tid] = v;
        }
    }
    if (peer_out != nullptr) {
        __syncthreads();
        if (tid < 4) {
            reinterpret_cast<uint2 *>(peer_out)[blockIdx.x * 4 + tid] =
                nv130_ar_pack_f16_u2(s_sh[tid * 4 + 0], s_sh[tid * 4 + 1], s_sh[tid * 4 + 2], s_sh[tid * 4 + 3]);
        }
    }
#else
    GGML_UNUSED_VARS(W_down, shexp_h, gate_scalar, experts, expert_scale, weights, dst, M_out, n_exp, peer_out);
#endif
}

int ggml_cuda_try_shexp_moe_fused_sm60(ggml_backend_cuda_context & ctx,
                                       const ggml_cgraph *         cgraph,
                                       int                         i,
                                       int                         moe_node_count,
                                       const ggml_tensor *         experts,
                                       const ggml_tensor *         expert_scale,
                                       const ggml_tensor *         weights,
                                       const ggml_tensor *         moe_dst) {
    if (!nv_opt_norm() || !nv_opt_q() || ctx.curr_stream_no != 0) {
        return 0;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!nv_is_130(cc)) {
        return 0;
    }
    const int j0 = i + moe_node_count;
    if (j0 + 7 >= cgraph->n_nodes || moe_node_count + 8 > 31) {
        return 0;
    }
    const ggml_tensor * mm_a  = cgraph->nodes[j0 + 0];
    const ggml_tensor * mm_b  = cgraph->nodes[j0 + 1];
    const ggml_tensor * glu   = cgraph->nodes[j0 + 2];
    const ggml_tensor * mm_dn = cgraph->nodes[j0 + 3];
    const ggml_tensor * mm_g  = cgraph->nodes[j0 + 4];
    const ggml_tensor * sig   = cgraph->nodes[j0 + 5];
    const ggml_tensor * mul   = cgraph->nodes[j0 + 6];
    const ggml_tensor * add   = cgraph->nodes[j0 + 7];

    if (mm_a->op != GGML_OP_MUL_MAT || mm_b->op != GGML_OP_MUL_MAT || glu->op != GGML_OP_GLU ||
            mm_dn->op != GGML_OP_MUL_MAT || mm_g->op != GGML_OP_MUL_MAT ||
            sig->op != GGML_OP_UNARY || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID ||
            mul->op != GGML_OP_MUL || add->op != GGML_OP_ADD) {
        return 0;
    }
    if (ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || sig->src[0] != mm_g) {
        return 0;
    }
    const ggml_tensor * mm_gate = nullptr;
    const ggml_tensor * mm_up   = nullptr;
    if      (glu->src[0] == mm_a && glu->src[1] == mm_b) { mm_gate = mm_a; mm_up = mm_b; }
    else if (glu->src[0] == mm_b && glu->src[1] == mm_a) { mm_gate = mm_b; mm_up = mm_a; }
    else { return 0; }

    if (mm_dn->src[1] != glu) {
        return 0;
    }
    if (!((mul->src[0] == mm_dn && mul->src[1] == sig) || (mul->src[1] == mm_dn && mul->src[0] == sig))) {
        return 0;
    }
    if (!((add->src[0] == moe_dst && add->src[1] == mul) || (add->src[1] == moe_dst && add->src[0] == mul))) {
        return 0;
    }

    const ggml_tensor * cur    = mm_up->src[1];
    const ggml_tensor * w_up   = mm_up->src[0];
    const ggml_tensor * w_gate = mm_gate->src[0];
    const ggml_tensor * w_down = mm_dn->src[0];
    const ggml_tensor * w_sg   = mm_g->src[0];
    const int64_t K        = cur->ne[0];
    const int64_t n_tokens = cur->ne[1];
    const int64_t M_sh     = w_up->ne[1];
    const int64_t M_out    = w_down->ne[1];
    const int64_t n_exp    = experts->ne[1];

    constexpr int64_t max_nt = 4;
    if (n_tokens < 1 || n_tokens > max_nt || cur->ne[2] != 1 || cur->ne[3] != 1 || cur->type != GGML_TYPE_F32 ||
            mm_gate->src[1] != cur || mm_g->src[1] != cur ||
            w_up->type != GGML_TYPE_Q8_0 || w_gate->type != GGML_TYPE_Q8_0 || w_down->type != GGML_TYPE_Q8_0 ||
            w_sg->type != GGML_TYPE_F32 || glu->type != GGML_TYPE_F32 ||
            mm_g->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32 ||
            experts->type != GGML_TYPE_F32 || weights->type != GGML_TYPE_F32 ||
            (expert_scale && expert_scale->type != GGML_TYPE_F32)) {
        return 0;
    }
    if (M_sh != 256 || w_down->ne[0] != 256 || (K & 127) != 0 || K < 256 ||
            M_out <= 0 || (M_out & 15) != 0 || n_exp < 2 || n_exp > 15 ||
            experts->ne[0] != M_out || experts->ne[2] != n_tokens || experts->ne[3] != 1 ||
            (n_tokens > 1 && weights->ne[2] != n_tokens) ||
            !ggml_are_same_shape(w_up, w_gate) || !ggml_are_same_stride(w_up, w_gate) ||
            w_sg->ne[0] != K || w_sg->ne[1] != 1 || w_sg->ne[2] != 1 || w_sg->ne[3] != 1 ||
            !ggml_are_same_shape(add, moe_dst) || !ggml_is_contiguous(add) ||
            !ggml_is_contiguous(cur) || !ggml_is_contiguous(w_sg) ||
            !ggml_is_contiguous(glu) || !ggml_is_contiguous(experts) || !ggml_is_contiguous(weights) ||
            (expert_scale && !ggml_is_contiguous(expert_scale)) ||
            !ggml_cuda_is_aligned(cur, 16) || !ggml_cuda_is_aligned(w_sg, 16) ||
            !ggml_cuda_is_aligned(glu, 16) || !ggml_cuda_is_aligned(experts, 16) || !ggml_cuda_is_aligned(add, 16)) {
        return 0;
    }

    // Verify zero external consumers across all moe_node_count + 8 nodes except final add.
    const int total_n = moe_node_count + 8;
    ggml_op ops[31];
    for (int k = 0; k < total_n; ++k) {
        ops[k] = cgraph->nodes[i + k]->op;
    }
    const int out_idx = i + total_n - 1;
    if (!ggml_can_fuse_subgraph(cgraph, i, total_n, ops, &out_idx, 1)) {
        return 0;
    }

    // Redirect gate_scalar (and aliased MoE weights/scales) into mmvf_splitk_ws when gallocr reuses dead buffers.
    float * ws = ctx.mmvf_splitk_ws ? (ctx.mmvf_splitk_ws + (size_t) ctx.curr_stream_no * ggml_backend_cuda_context::MMVF_SPLITK_WS_FLOATS) : nullptr;
    const bool w_ovlp  = shexp_tail_overlaps(add, weights);
    const bool es_ovlp = expert_scale && shexp_tail_overlaps(add, expert_scale);
    const bool mmg_ovlp = shexp_tail_overlaps(mm_g, experts) || shexp_tail_overlaps(mm_g, weights) ||
            (expert_scale && shexp_tail_overlaps(mm_g, expert_scale)) ||
            shexp_tail_overlaps(mm_g, cur) || shexp_tail_overlaps(mm_g, w_sg) ||
            shexp_tail_overlaps(add, mm_g) || shexp_tail_overlaps(glu, mm_g);
    bool up_pad = false, gate_pad = false, down_pad = false;
    const void * w_up_p   = ggml_cuda_get_padded_weight(w_up,   ctx.stream(), &up_pad);
    const void * w_gate_p = ggml_cuda_get_padded_weight(w_gate, ctx.stream(), &gate_pad);
    const void * w_down_p = ggml_cuda_get_padded_weight(w_down, ctx.stream(), &down_pad);
    if (!up_pad || !gate_pad || !down_pad) {
        return 0;
    }

    // Fast path (N=1): router already computed shexp_h + gate_scalar (+ weights_bak) in mmvf_splitk_ws.
    const bool use_pre = (n_tokens == 1) && ctx.shexp_pre.valid &&
        ctx.shexp_pre.x_data    == cur->data &&
        ctx.shexp_pre.w_up_p    == w_up_p &&
        ctx.shexp_pre.w_gate_p  == w_gate_p &&
        ctx.shexp_pre.w_sg_data == w_sg->data &&
        ctx.shexp_pre.M_sh      == M_sh &&
        ctx.shexp_pre.K         == K &&
        !es_ovlp &&
        (!w_ovlp || (ctx.shexp_pre.weights_data == weights->data && ctx.shexp_pre.n_exp == (int) n_exp)) &&
        !shexp_tail_overlaps(add, experts);

    cudaStream_t stream = ctx.stream();
    const float * shexp_h_k2 = nullptr;
    const float * gate_k2    = nullptr;
    const float * w_k2       = nullptr;
    const float * es_k2      = nullptr;

    if (use_pre) {
        shexp_h_k2 = ctx.shexp_pre.shexp_h;
        gate_k2    = ctx.shexp_pre.gate_scalar;
        w_k2       = w_ovlp ? ctx.shexp_pre.weights_bak : (const float *) weights->data;
        es_k2      = expert_scale ? (const float *) expert_scale->data : nullptr;
        ctx.shexp_pre.valid = false;
    } else {
        if ((w_ovlp || es_ovlp || mmg_ovlp) && ws == nullptr) {
            return 0;
        }
        // Require non-overlapping live inputs/intermediates with dst and Kernel-1 outputs.
        if (shexp_tail_overlaps(add, experts) ||
                shexp_tail_overlaps(add, cur) || shexp_tail_overlaps(add, w_sg) ||
                shexp_tail_overlaps(add, glu) ||
                shexp_tail_overlaps(glu, experts) || shexp_tail_overlaps(glu, weights) ||
                (expert_scale && shexp_tail_overlaps(glu, expert_scale)) ||
                shexp_tail_overlaps(glu, cur) || shexp_tail_overlaps(glu, w_sg)) {
            return 0;
        }
        // Require cached Q8_0_H2 activation pack for cur (populated by preceding hc_up on Qwen4).
        const void   * cached_yh = nullptr;
        const float2 * yds_ptr   = nullptr;
        if (!ctx.y_pack_cache_find(cur->data, ggml_backend_cuda_context::Y_PACK_FMT_Q8_0_H2,
                K, n_tokens, n_tokens, cur->nb[1], 0, cached_yh, yds_ptr)) {
            return 0;
        }
        ctx.shexp_pre.valid = false;
        float * gate_ptr = ws ? (ws + 0) : (float *) mm_g->data;
        float * w_dst    = w_ovlp  ? (ws + 16) : nullptr;
        float * es_dst   = es_ovlp ? (ws + 80) : nullptr;
        shexp_h_k2 = (const float *) glu->data;
        gate_k2    = gate_ptr;
        w_k2       = w_ovlp  ? w_dst  : (const float *) weights->data;
        es_k2      = es_ovlp ? es_dst : (expert_scale ? (const float *) expert_scale->data : nullptr);

        if (n_tokens == 1) {
            q8_0_shexp_gu_and_gate_sm60<<<(unsigned int) ((M_sh >> 2) + 1), 128, 0, stream>>>(
                reinterpret_cast<const super_q8_0_x4 *>(w_up_p),
                reinterpret_cast<const super_q8_0_x4 *>(w_gate_p),
                reinterpret_cast<const half2 *>(cached_yh),
                yds_ptr,
                (const float *) w_sg->data,
                (const float *) cur->data,
                (float *) glu->data,
                gate_ptr,
                (const float *) weights->data,
                w_dst,
                expert_scale ? (const float *) expert_scale->data : nullptr,
                es_dst,
                (int) M_sh, (int) K, (int) n_exp);
        } else {
            const int64_t x_s1 = (int64_t) (cur->nb[1] / sizeof(float));
            auto launch_gu_nc = [&](auto bn_tag) {
                constexpr int BN = decltype(bn_tag)::value;
                q8_0_shexp_gu_and_gate_nc_sm60<BN><<<(unsigned int) ((M_sh >> 2) + 1), 128, 0, stream>>>(
                    reinterpret_cast<const super_q8_0_x4 *>(w_up_p),
                    reinterpret_cast<const super_q8_0_x4 *>(w_gate_p),
                    reinterpret_cast<const half2 *>(cached_yh),
                    yds_ptr,
                    (const float *) w_sg->data,
                    (const float *) cur->data,
                    (float *) glu->data,
                    gate_ptr,
                    (const float *) weights->data,
                    w_dst,
                    expert_scale ? (const float *) expert_scale->data : nullptr,
                    es_dst,
                    (int) M_sh, (int) K, (int) n_exp, x_s1);
            };
            if      (n_tokens == 2) launch_gu_nc(std::integral_constant<int, 2>{});
            else if (n_tokens == 3) launch_gu_nc(std::integral_constant<int, 3>{});
            else                    launch_gu_nc(std::integral_constant<int, 4>{});
        }
    }

    half * ar_peer = nullptr;
    if (ctx.ar_push.peer != nullptr && !ctx.ar_push.pushed &&
            ctx.ar_push.node == add && ctx.ar_push.ne == M_out * n_tokens &&
            (((uintptr_t) ctx.ar_push.peer) & 7) == 0) {
        ar_peer = ctx.ar_push.peer;
        ctx.ar_push.pushed = true;
    }

    if (n_tokens == 1) {
        q8_0_shexp_down_8l_moe_tail_sm60<false><<<(unsigned int) (M_out >> 4), 128, 0, stream>>>(
            reinterpret_cast<const super_q8_0_x4 *>(w_down_p),
            shexp_h_k2,
            gate_k2,
            (const float *) experts->data,
            es_k2,
            w_k2,
            (float *) add->data,
            (int) M_out, (int) n_exp, ar_peer);
    } else {
        const dim3 grid_dn((unsigned int) (M_out >> 4), (unsigned int) n_tokens, 1);
        q8_0_shexp_down_8l_moe_tail_sm60<true><<<grid_dn, 128, 0, stream>>>(
            reinterpret_cast<const super_q8_0_x4 *>(w_down_p),
            shexp_h_k2,
            gate_k2,
            (const float *) experts->data,
            es_k2,
            w_k2,
            (float *) add->data,
            (int) M_out, (int) n_exp, ar_peer);
    }

    return total_n - 1;
}

// ---------------------------------------------------------------------------
// Pack C -- Phase 1A: Fused [SCALE ->] [UNARY(SIGMOID) -> SCALE ->]
//   DSV4_HC_POST + RMS_NORM + MUL (+ optional Q8_1 into ctx.q8_1_cache).
// Writes both post_dst (residual stream) and mul_dst in a single pass,
// keeping res_hc in registers when ncols4 <= block_size.
// ---------------------------------------------------------------------------
static bool hc_fuse_enabled() {
    return nv_opt_norm();
}

static bool hc_span_overlaps(const ggml_tensor * a, const ggml_tensor * b) {
    auto span = [](const ggml_tensor * t, uintptr_t & lo, uintptr_t & hi) {
        lo = reinterpret_cast<uintptr_t>(t->data);
        size_t sz = ggml_nbytes(t);
        if (t->ne[1] > 1 && t->nb[1] > 0) {
            const size_t s1 = (size_t) (t->ne[1] - 1) * t->nb[1] + (size_t) t->ne[0] * t->nb[0];
            if (s1 > sz) sz = s1;
        }
        if (t->ne[2] > 1 && t->nb[2] > 0) {
            const size_t s2 = (size_t) (t->ne[2] - 1) * t->nb[2] + (size_t) t->ne[1] * t->nb[1];
            if (s2 > sz) sz = s2;
        }
        hi = lo + sz;
    };
    uintptr_t a0, a1, b0, b1;
    span(a, a0, a1);
    span(b, b0, b1);
    return a0 < b1 && b0 < a1;
}

struct alignas(16) hc_y_h2_blk {
    half2  yh[16];
    float2 yds;
    float2 _pad;
};
static_assert(sizeof(hc_y_h2_blk) == 80, "hc_y_h2_blk size");

template <int block_size, bool GATED, bool WRITE_Q8, bool WRITE_H2 = false, bool WRITE_F16 = false, bool SKIP_MUL_F32 = false>
static __global__ void dsv4_hc_post_rms_norm_mul_q8_1_f32(
        const float * __restrict__ x,
        const float *              residual,
        const float * __restrict__ post,
        const float * __restrict__ w_norm,
        float       *              post_dst,
        float       *              mul_dst,
        block_q8_1  * __restrict__ y_q8,
        const int                  n_embd,
        const int                  hc,
        const int                  w_ne1,
        const int64_t              sp1,
        const float                gate_scale_in,
        const float                gate_scale_out,
        const float                eps,
        half        * __restrict__ f16_dst  = nullptr,
        const half  * __restrict__ peer     = nullptr,
        half        * __restrict__ peer_clr = nullptr,
        const bool                 peer_lamport = false) {
    const int ih     = blockIdx.x;
    const int it     = blockIdx.y;
    const int tid    = threadIdx.x;
    const int ncols4 = n_embd >> 2;
    const int64_t row_idx = int64_t(it) * hc + ih;

    float p = post[int64_t(it) * sp1 + ih];
    if constexpr (GATED) {
        p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * p))));
    }

    const float4 * x4   = reinterpret_cast<const float4 *>(x        + int64_t(it) * n_embd);
    const uint2  * p4   = peer ? (reinterpret_cast<const uint2 *>(peer + int64_t(it) * n_embd)) : nullptr;
    uint2        * clr4 = (ih == 0 && peer_clr) ? (reinterpret_cast<uint2 *>(peer_clr + int64_t(it) * n_embd)) : nullptr;
    const float4 * r4   = reinterpret_cast<const float4 *>(residual + row_idx * n_embd);
    const float4 * w4   = reinterpret_cast<const float4 *>(w_norm   + int64_t(w_ne1 == 1 ? 0 : ih) * n_embd);
    float4       * pd4  = reinterpret_cast<float4 *>      (post_dst + row_idx * n_embd);
    float4       * md4  = reinterpret_cast<float4 *>      (mul_dst  + row_idx * n_embd);

    extern __shared__ float s_sum[];
    float4 v_reg = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float tmp = 0.0f;
    for (int i = tid; i < ncols4; i += block_size) {
        float4 xv = x4[i];
        if (p4 != nullptr) {
            const uint2 pu = peer_lamport ? nv130_ar_lamport_load_u2(&p4[i]) : p4[i];
            if (clr4 != nullptr) {
                clr4[i] = make_uint2(0x80008000u, 0x80008000u);
            }
            xv = ar_add_f16_rt_vec4(xv, pu);
        }
        const float4 rv = r4[i];
        const float4 v  = make_float4(xv.x * p + rv.x, xv.y * p + rv.y, xv.z * p + rv.z, xv.w * p + rv.w);
        pd4[i] = v;
        v_reg  = v;
        tmp   += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
    const float scale = rsqrtf(tmp / (float) n_embd + eps);

    block_q8_1  * yr   = WRITE_Q8 ? (y_q8 + row_idx * (n_embd / QK8_1)) : nullptr;
#if NV130
    hc_y_h2_blk * yh_r = WRITE_H2 ? (reinterpret_cast<hc_y_h2_blk *>(y_q8) + row_idx * (n_embd >> 5)) : nullptr;
#endif
    const int g = tid & 7;
    for (int i = tid; i < ncols4; i += block_size) {
        const float4 v = (ncols4 <= block_size) ? v_reg : pd4[i];
        const float4 w = w4[i];
        const float4 r = make_float4(scale * v.x * w.x, scale * v.y * w.y, scale * v.z * w.z, scale * v.w * w.w);
        if constexpr (!SKIP_MUL_F32) {
            md4[i] = r;
        }

        if constexpr (WRITE_F16) {
            const half2 h0 = __float22half2_rn(make_float2(r.x, r.y));
            const half2 h1 = __float22half2_rn(make_float2(r.z, r.w));
            uint2 u2;
            memcpy(&u2.x, &h0, sizeof(uint32_t));
            memcpy(&u2.y, &h1, sizeof(uint32_t));
            reinterpret_cast<uint2 *>(f16_dst + row_idx * n_embd)[i] = u2;
        }

        if constexpr (WRITE_H2) {
#if NV130
            float amax = fmaxf(fmaxf(fabsf(r.x), fabsf(r.y)), fmaxf(fabsf(r.z), fabsf(r.w)));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));

            float ysum = (r.x + r.y) + (r.z + r.w);
            ysum += __shfl_xor_sync(0xffffffffu, ysum, 1);
            ysum += __shfl_xor_sync(0xffffffffu, ysum, 2);
            ysum += __shfl_xor_sync(0xffffffffu, ysum, 4);

            const float inv_y = (amax > 0.0f) ? __fdividef(2048.0f, amax) : 0.0f;
            const half2 h0 = __float22half2_rn(make_float2(r.x * inv_y, r.z * inv_y));
            const half2 h1 = __float22half2_rn(make_float2(r.y * inv_y, r.w * inv_y));

            const int ib = i >> 3;
            uint32_t u0, u1;
            memcpy(&u0, &h0, sizeof(uint32_t));
            memcpy(&u1, &h1, sizeof(uint32_t));
            reinterpret_cast<uint2 *>(yh_r[ib].yh)[g] = make_uint2(u0, u1);
            if (g == 0) {
                // Store -32*sum_32 so all 4 lanes in q8_0_hc_down add 1/4 without a branch -> -128*sum_32 total.
                yh_r[ib].yds = make_float2(amax * 2048.0f, -32.0f * ysum);
            }
#endif
        } else if constexpr (WRITE_Q8) {
            float amax = fmaxf(fmaxf(fabsf(r.x), fabsf(r.y)), fmaxf(fabsf(r.z), fabsf(r.w)));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));

            const float  d     = amax * (1.0f / 127.0f);
            const float  inv_d = (amax == 0.0f) ? 0.0f : __fdividef(127.0f, amax);
            const int8_t q0 = (amax == 0.0f) ? 0 : (int8_t) roundf(r.x * inv_d);
            const int8_t q1 = (amax == 0.0f) ? 0 : (int8_t) roundf(r.y * inv_d);
            const int8_t q2 = (amax == 0.0f) ? 0 : (int8_t) roundf(r.z * inv_d);
            const int8_t q3 = (amax == 0.0f) ? 0 : (int8_t) roundf(r.w * inv_d);

            int qsum = (int) q0 + (int) q1 + (int) q2 + (int) q3;
            qsum += __shfl_xor_sync(0xffffffffu, qsum, 1);
            qsum += __shfl_xor_sync(0xffffffffu, qsum, 2);
            qsum += __shfl_xor_sync(0xffffffffu, qsum, 4);

            const uint32_t q4 =
                ((uint32_t) (uint8_t) q0) |
                (((uint32_t) (uint8_t) q1) << 8) |
                (((uint32_t) (uint8_t) q2) << 16) |
                (((uint32_t) (uint8_t) q3) << 24);

            const int ib = i >> 3;
            reinterpret_cast<uint32_t *>(yr[ib].qs)[g] = q4;
            if (g == 0) {
                yr[ib].ds = make_half2(d, d * qsum);
            }
        }
    }
}

static bool hc_can_overwrite_mul_with_f16(
        const ggml_cgraph * cgraph,
        int mul_idx,
        int chain_mm_idx,
        int down_end,
        int pre_idx) {
    if (cgraph->use_counts == nullptr || cgraph->visited_hash_set.size == 0) {
        return false;
    }
    const ggml_tensor * mul_node = cgraph->nodes[mul_idx];
    if (mul_node->view_src != nullptr || (mul_node->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
        return false;
    }

    const ggml_tensor * aliases[8];
    int local_uses[8] = {};
    int n_aliases = 0;
    aliases[n_aliases++] = mul_node;

    for (int k = mul_idx + 1; k <= pre_idx; ++k) {
        const ggml_tensor * node = cgraph->nodes[k];
        if (node->view_src == mul_node) {
            if ((node->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || n_aliases >= 8) {
                return false;
            }
            aliases[n_aliases++] = node;
        }
        bool refs_alias = false;
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = node->src[s];
            if (src == nullptr) {
                continue;
            }
            for (int a = 0; a < n_aliases; ++a) {
                if (src == aliases[a]) {
                    local_uses[a]++;
                    refs_alias = true;
                    break;
                }
            }
        }
        if (refs_alias && node->op != GGML_OP_NONE && node->op != GGML_OP_VIEW && node->op != GGML_OP_RESHAPE) {
            const bool allowed =
                (k == chain_mm_idx) ||
                (k == pre_idx) ||
                (k > chain_mm_idx && k <= down_end && node->op == GGML_OP_MUL_MAT);
            if (!allowed) {
                return false;
            }
        }
    }

    for (int a = 0; a < n_aliases; ++a) {
        const size_t pos = ggml_hash_find(&cgraph->visited_hash_set, aliases[a]);
        if (pos == GGML_HASHSET_FULL || !ggml_bitset_get(cgraph->visited_hash_set.used, pos) ||
                cgraph->use_counts[pos] != local_uses[a]) {
            return false;
        }
    }
    return true;
}

int ggml_cuda_try_hc_post_rms_norm_mul_q8_1(ggml_backend_cuda_context & ctx,
                                            const ggml_cgraph *         cgraph,
                                            int                         i,
                                            bool                        require_ar) {
    if (!hc_fuse_enabled()) {
        return 0;
    }

    const ggml_tensor * n0 = cgraph->nodes[i];
    const ggml_tensor * gate_scale_in  = nullptr;
    const ggml_tensor * gate_sig       = nullptr;
    const ggml_tensor * gate_scale_out = nullptr;
    int post_idx = -1;
    int sub_idxs[6];
    ggml_op sub_ops[6];
    int sub_n = 0;

    if (n0->op == GGML_OP_SCALE && i + 5 < cgraph->n_nodes &&
            cgraph->nodes[i + 1]->op == GGML_OP_UNARY &&
            ggml_get_unary_op(cgraph->nodes[i + 1]) == GGML_UNARY_OP_SIGMOID &&
            cgraph->nodes[i + 2]->op == GGML_OP_SCALE &&
            cgraph->nodes[i + 3]->op == GGML_OP_DSV4_HC_POST &&
            cgraph->nodes[i + 4]->op == GGML_OP_RMS_NORM &&
            cgraph->nodes[i + 5]->op == GGML_OP_MUL) {
        gate_scale_in  = n0;
        gate_sig       = cgraph->nodes[i + 1];
        gate_scale_out = cgraph->nodes[i + 2];
        post_idx       = i + 3;
        sub_n          = 6;
    } else if (n0->op == GGML_OP_UNARY &&
            ggml_get_unary_op(n0) == GGML_UNARY_OP_SIGMOID &&
            i + 4 < cgraph->n_nodes &&
            cgraph->nodes[i + 1]->op == GGML_OP_SCALE &&
            cgraph->nodes[i + 2]->op == GGML_OP_DSV4_HC_POST &&
            cgraph->nodes[i + 3]->op == GGML_OP_RMS_NORM &&
            cgraph->nodes[i + 4]->op == GGML_OP_MUL) {
        gate_sig       = n0;
        gate_scale_out = cgraph->nodes[i + 1];
        post_idx       = i + 2;
        sub_n          = 5;
    } else if (n0->op == GGML_OP_DSV4_HC_POST && i + 2 < cgraph->n_nodes &&
            cgraph->nodes[i + 1]->op == GGML_OP_RMS_NORM &&
            cgraph->nodes[i + 2]->op == GGML_OP_MUL) {
        post_idx       = i;
        sub_n          = 3;
    } else {
        return 0;
    }

    const int rms_idx = post_idx + 1;
    const int mul_idx = post_idx + 2;
    for (int k = 0; k < sub_n; ++k) {
        sub_idxs[k] = i + k;
        sub_ops[k]  = cgraph->nodes[i + k]->op;
    }
    const int outputs[2] = { post_idx, mul_idx };
    if (!ggml_can_fuse_subgraph_ext(cgraph, sub_idxs, sub_n, sub_ops, outputs, 2)) {
        return 0;
    }

    const ggml_tensor * post_node = cgraph->nodes[post_idx];
    const ggml_tensor * rms_node  = cgraph->nodes[rms_idx];
    const ggml_tensor * mul_node  = cgraph->nodes[mul_idx];

    if (post_node->src[3] != nullptr) {
        return 0; // comb != nullptr not handled here
    }
    if (rms_node->src[0] != post_node) {
        return 0;
    }
    if (mul_node->src[0] != rms_node && mul_node->src[1] != rms_node) {
        return 0;
    }

    // Verify gate chain wiring when gated.
    const bool gated = (gate_scale_out != nullptr);
    const ggml_tensor * post_in = post_node->src[2];
    if (gated) {
        if (post_node->src[2] != gate_scale_out || gate_scale_out->src[0] != gate_sig) {
            return 0;
        }
        if (gate_scale_in != nullptr) {
            if (gate_sig->src[0] != gate_scale_in) {
                return 0;
            }
            post_in = gate_scale_in->src[0];
        } else {
            post_in = gate_sig->src[0];
        }
    }

    const ggml_tensor * x        = post_node->src[0];
    const ggml_tensor * residual = post_node->src[1];
    const ggml_tensor * w_norm   = (mul_node->src[0] == rms_node) ? mul_node->src[1] : mul_node->src[0];

    if (x->type != GGML_TYPE_F32 || residual->type != GGML_TYPE_F32 || post_in->type != GGML_TYPE_F32 ||
            post_node->type != GGML_TYPE_F32 || w_norm->type != GGML_TYPE_F32 || mul_node->type != GGML_TYPE_F32) {
        return 0;
    }
    if (!ggml_is_contiguous(x) || !ggml_is_contiguous(residual) || !ggml_is_contiguous(post_node) ||
            !ggml_is_contiguous(w_norm) || !ggml_is_contiguous(mul_node)) {
        return 0;
    }
    if (post_in->nb[0] != sizeof(float) || (post_in->nb[1] % sizeof(float)) != 0) {
        return 0;
    }

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];
    if (n_embd < 32 || (n_embd % QK8_1) != 0 || hc < 1 || hc > 16 || n_tokens < 1 || n_tokens > 65535) {
        return 0;
    }
    if (x->ne[2] != 1 || x->ne[3] != 1 ||
            residual->ne[0] != n_embd || residual->ne[2] != n_tokens || residual->ne[3] != 1 ||
            post_in->ne[0] != hc || post_in->ne[1] != n_tokens || post_in->ne[2] != 1 || post_in->ne[3] != 1 ||
            !ggml_are_same_shape(residual, post_node) || !ggml_are_same_shape(residual, rms_node) ||
            !ggml_are_same_shape(residual, mul_node) ||
            w_norm->ne[0] != n_embd || (w_norm->ne[1] != hc && w_norm->ne[1] != 1) ||
            w_norm->ne[2] != 1 || w_norm->ne[3] != 1) {
        return 0;
    }
    if (!ggml_cuda_is_aligned(x, 16) || !ggml_cuda_is_aligned(residual, 16) ||
            !ggml_cuda_is_aligned(post_node, 16) || !ggml_cuda_is_aligned(w_norm, 16) ||
            !ggml_cuda_is_aligned(mul_node, 16)) {
        return 0;
    }

    // Memory safety: post_dst and mul_dst must be disjoint from each other and from x/post_in/w_norm;
    // either may exactly equal residual (each CTA (ih, it) reads its own slice before writing).
    if (hc_span_overlaps(post_node, mul_node) ||
            hc_span_overlaps(post_node, x) || hc_span_overlaps(post_node, post_in) || hc_span_overlaps(post_node, w_norm) ||
            hc_span_overlaps(mul_node,  x) || hc_span_overlaps(mul_node,  post_in) || hc_span_overlaps(mul_node,  w_norm)) {
        return 0;
    }
    if (post_node->data != residual->data && hc_span_overlaps(post_node, residual)) {
        return 0;
    }
    if (mul_node->data != residual->data && hc_span_overlaps(mul_node, residual)) {
        return 0;
    }

    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const half * ar_peer    = nullptr;
    half       * ar_clr     = nullptr;
    bool         ar_lamport = false;
    if (ctx.ar_pending.slot >= 0 && !ctx.ar_pending.consumed &&
            x->data == ctx.ar_pending.loc && ggml_nelements(x) == ctx.ar_pending.ne &&
            (((uintptr_t) ctx.ar_pending.peer) & 7) == 0 &&
            ar_tensor_is_single_use(cgraph, x)) {
        ar_peer    = ctx.ar_pending.peer;
        ar_clr     = ctx.ar_pending.clr_peer;
        ar_lamport = ctx.ar_pending.lamport;
    }
    if (require_ar && ar_peer == nullptr) {
        return 0;
    }

    // Look ahead for a quantized consumer reading mul_node (directly or via contiguous RESHAPE).
    const ggml_tensor * consumer_src1 = nullptr;
    bool pack_h2_for_hc_down = false;
    const int64_t total_elems = n_embd * hc * n_tokens;
    const size_t  nbytes_q8_1 = (size_t) total_elems * sizeof(block_q8_1) / QK8_1;
    const size_t  nbytes_h2   = (size_t) (total_elems >> 5) * sizeof(hc_y_h2_blk);
    if (nv_opt_norm() && nv_opt_q() && ctx.q8_1_cache_buf != nullptr && ctx.curr_stream_no == 0 &&
            nv_is_130(cc) &&
            n_tokens <= nv_thresh::q_mmvq_max_batch && nbytes_q8_1 <= ctx.Q8_1_CACHE_SLOT_BYTES) {
        const uintptr_t out_lo = reinterpret_cast<uintptr_t>(mul_node->data);
        const uintptr_t out_hi = out_lo + ggml_nbytes(mul_node);
        const int scan_end = (mul_idx + 16 < cgraph->n_nodes) ? (mul_idx + 16) : cgraph->n_nodes;
        for (int k = mul_idx + 1; k < scan_end; ++k) {
            const ggml_tensor * cand = cgraph->nodes[k];
            if (cand->op == GGML_OP_RMS_NORM) {
                break;
            }
            if (cand->op == GGML_OP_MUL_MAT || cand->op == GGML_OP_MUL_MAT_ID) {
                const ggml_type wt = cand->src[0]->type;
                if (ggml_is_quantized(wt) &&
                        !(nv_is_130(cc) && (wt == GGML_TYPE_NVFP4 || wt == GGML_TYPE_MXFP4 || wt == GGML_TYPE_FQ4_256))) {
                    const ggml_tensor * s1 = cand->src[1];
                    if (s1->type == GGML_TYPE_F32 && s1->data == mul_node->data && ggml_is_contiguous(s1) &&
                            ggml_nelements(s1) == total_elems && (s1->ne[0] % MATRIX_ROW_PADDING) == 0) {
                        const int64_t batch = (cand->op == GGML_OP_MUL_MAT_ID) ? cand->ne[2] : s1->ne[1];
                        if (nv_is_130(cc) && cand->op == GGML_OP_MUL_MAT && wt == GGML_TYPE_Q8_0 &&
                                cand->src[0]->ne[1] <= 512 && cand->src[0]->ne[0] >= 4096 &&
                                (cand->src[0]->ne[0] % 128) == 0 && batch >= 1 && batch <= 4 &&
                                nbytes_h2 <= ctx.Q8_1_CACHE_SLOT_BYTES &&
                                k + 2 < cgraph->n_nodes && cgraph->nodes[k + 1]->op == GGML_OP_SCALE) {
                            consumer_src1 = s1;
                            pack_h2_for_hc_down = true;
                            break;
                        }
                        if (batch <= nv_thresh::q_mmvq_max_batch) {
                            consumer_src1 = s1;
                            break;
                        }
                    }
                }
            }
            if (cand->op != GGML_OP_NONE && cand->op != GGML_OP_RESHAPE && cand->op != GGML_OP_VIEW &&
                    cand->op != GGML_OP_PERMUTE && cand->op != GGML_OP_TRANSPOSE && cand->data != nullptr) {
                const uintptr_t clo = reinterpret_cast<uintptr_t>(cand->data);
                const uintptr_t chi = clo + ggml_nbytes(cand);
                if (clo < out_hi && out_lo < chi) {
                    break;
                }
            }
        }
    }

    block_q8_1 * q8_out = nullptr;
    int lru = -1;
    if (consumer_src1 != nullptr) {
        for (int k = i; k <= mul_idx; ++k) {
            ctx.q8_1_cache_invalidate_tensor(cgraph->nodes[k]);
        }
        lru = 0;
        for (int s = 0; s < ctx.Q8_1_CACHE_SLOTS; ++s) {
            const auto & slot = ctx.q8_1_cache[s];
            if (slot.src_data == nullptr ||
                    (ctx.q8_1_cache[lru].src_data != nullptr && slot.tick < ctx.q8_1_cache[lru].tick)) {
                lru = s;
            }
        }
        q8_out = reinterpret_cast<block_q8_1 *>(ctx.q8_1_cache_buf + (size_t) lru * ctx.Q8_1_CACHE_SLOT_BYTES);
    }

    float eps = 0.0f;
    memcpy(&eps, rms_node->op_params, sizeof(float));
    const float gate_in  = gate_scale_in  ? ggml_get_op_params_f32(gate_scale_in,  0) : 1.0f;
    const float gate_out = gate_scale_out ? ggml_get_op_params_f32(gate_scale_out, 0) : 1.0f;
    const int64_t sp1    = (int64_t) (post_in->nb[1] / sizeof(float));
    const dim3 grid((unsigned int) hc, (unsigned int) n_tokens, 1);

    half * f16_out = nullptr;
    int chain_mm_idx = -1;
    int chain_down_skip = 0;
    int chain_up_mm_idx = -1;
    int chain_up_skip   = 0;
    bool use_inplace_xn_f16 = false;
    ggml_cuda_pool_alloc<half> y_f16_pool(ctx.pool());
    if (q8_out == nullptr && nv_opt_norm() && nv_is_130(cc) && ctx.curr_stream_no == 0 && n_tokens >= 16) {
        if (nv_opt_q() && hc_fuse_enabled()) {
            const int scan_end = (mul_idx + 6 < cgraph->n_nodes) ? (mul_idx + 6) : cgraph->n_nodes;
            for (int k = mul_idx + 1; k < scan_end; ++k) {
                const ggml_tensor * cand = cgraph->nodes[k];
                if (cand->op == GGML_OP_NONE || cand->op == GGML_OP_RESHAPE || cand->op == GGML_OP_VIEW) {
                    continue;
                }
                if (cand->op == GGML_OP_MUL_MAT) {
                    const ggml_tensor * s0 = cand->src[0];
                    const ggml_tensor * s1 = cand->src[1];
                    if ((s0->type == GGML_TYPE_Q8_0 || s0->type == GGML_TYPE_F16) &&
                            s0->ne[1] > 0 && s0->ne[1] <= 512 && s0->ne[0] >= 4096 && (s0->ne[0] % 128) == 0 &&
                            s1->type == GGML_TYPE_F32 && s1->data == mul_node->data && ggml_is_contiguous(s1) &&
                            ggml_nelements(s1) == total_elems && s1->ne[1] == n_tokens && s1->ne[2] == 1 && s1->ne[3] == 1) {
                        chain_mm_idx = k;
                        if (hc == 4 && !hc_span_overlaps(mul_node, residual)) {
                            const int d_skip = ggml_cuda_try_hc_down_scale_silu_sm60(ctx, cgraph, chain_mm_idx, nullptr, /*dry_run=*/ true);
                            if (d_skip > 0) {
                                const int down_end = chain_mm_idx + d_skip;
                                int up_k = down_end + 1;
                                const int up_lim = (down_end + 5 < cgraph->n_nodes) ? (down_end + 5) : cgraph->n_nodes;
                                while (up_k < up_lim && (cgraph->nodes[up_k]->op == GGML_OP_NONE ||
                                        cgraph->nodes[up_k]->op == GGML_OP_VIEW ||
                                        cgraph->nodes[up_k]->op == GGML_OP_RESHAPE)) {
                                    ++up_k;
                                }
                                if (up_k < cgraph->n_nodes) {
                                    const int u_skip = ggml_cuda_try_hc_up_pre_q8_1(ctx, cgraph, up_k, nullptr, /*dry_run=*/ true);
                                    if (u_skip > 0) {
                                        const int pre_idx = up_k + u_skip;
                                        if (cgraph->nodes[pre_idx]->src[0]->data == mul_node->data &&
                                                hc_can_overwrite_mul_with_f16(cgraph, mul_idx, chain_mm_idx, down_end, pre_idx)) {
                                            use_inplace_xn_f16 = true;
                                            chain_down_skip    = d_skip;
                                            chain_up_mm_idx    = up_k;
                                            chain_up_skip      = u_skip;
                                            f16_out            = reinterpret_cast<half *>(mul_node->data);
                                        }
                                    }
                                }
                            }
                        }
                        if (!use_inplace_xn_f16) {
                            y_f16_pool.alloc((size_t) total_elems);
                            f16_out = y_f16_pool.get();
                        }
                    }
                }
                break;
            }
        }
    }

    auto launch = [&](auto bs_tag, auto gated_tag, auto q8_tag, auto h2_tag, auto f16_tag, auto skip_f32_tag) {
        constexpr int  BS       = decltype(bs_tag)::value;
        constexpr bool G        = decltype(gated_tag)::value;
        constexpr bool Q8       = decltype(q8_tag)::value;
        constexpr bool H2       = decltype(h2_tag)::value;
        constexpr bool F16      = decltype(f16_tag)::value;
        constexpr bool SKIP_F32 = decltype(skip_f32_tag)::value;
        const size_t shmem = (BS / WARP_SIZE) * sizeof(float);
        dsv4_hc_post_rms_norm_mul_q8_1_f32<BS, G, Q8, H2, F16, SKIP_F32><<<grid, BS, shmem, ctx.stream()>>>(
            (const float *) x->data, (const float *) residual->data,
            (const float *) post_in->data, (const float *) w_norm->data,
            (float *) post_node->data, (float *) mul_node->data, q8_out,
            (int) n_embd, (int) hc, (int) w_norm->ne[1], sp1,
            gate_in, gate_out, eps, f16_out, ar_peer, ar_clr, ar_lamport);
    };

    const bool use_512   = (n_embd <= 2048);
    const bool write_q8  = (q8_out != nullptr && !pack_h2_for_hc_down);
    const bool write_h2  = (q8_out != nullptr && pack_h2_for_hc_down);
    const bool write_f16 = (f16_out != nullptr);
    auto dispatch_mode = [&](auto bs_tag, auto gated_tag) {
        if      (write_h2)           launch(bs_tag, gated_tag, std::false_type{}, std::true_type{},  std::false_type{}, std::false_type{});
        else if (write_q8)           launch(bs_tag, gated_tag, std::true_type{},  std::false_type{}, std::false_type{}, std::false_type{});
        else if (use_inplace_xn_f16) launch(bs_tag, gated_tag, std::false_type{}, std::false_type{}, std::true_type{},  std::true_type{});
        else if (write_f16)          launch(bs_tag, gated_tag, std::false_type{}, std::false_type{}, std::true_type{},  std::false_type{});
        else                         launch(bs_tag, gated_tag, std::false_type{}, std::false_type{}, std::false_type{}, std::false_type{});
    };
    if (use_512) {
        if (gated) dispatch_mode(std::integral_constant<int, 512>{},  std::true_type{});
        else       dispatch_mode(std::integral_constant<int, 512>{},  std::false_type{});
    } else {
        if (gated) dispatch_mode(std::integral_constant<int, 1024>{}, std::true_type{});
        else       dispatch_mode(std::integral_constant<int, 1024>{}, std::false_type{});
    }
    if (ar_peer != nullptr) {
        ctx.ar_pending.consumed = true;
    }

    if (write_q8 || write_h2) {
        auto & slot     = ctx.q8_1_cache[lru];
        slot.src_data   = consumer_src1->data;
        slot.src_nbytes = ggml_nbytes(mul_node);
        slot.src_type   = write_h2 ? GGML_TYPE_COUNT : GGML_TYPE_F32;
        slot.ne10       = consumer_src1->ne[0];
        slot.n_rows     = consumer_src1->ne[1] * consumer_src1->ne[2] * consumer_src1->ne[3];
        slot.tick       = ++ctx.q8_1_cache_tick;
    }

    if (chain_mm_idx > mul_idx && f16_out != nullptr) {
        const int down_skip = ggml_cuda_try_hc_down_scale_silu_sm60(ctx, cgraph, chain_mm_idx, f16_out);
        if (use_inplace_xn_f16) {
            GGML_ASSERT(down_skip == chain_down_skip);
            const int up_skip = ggml_cuda_try_hc_up_pre_q8_1(ctx, cgraph, chain_up_mm_idx, f16_out);
            GGML_ASSERT(up_skip == chain_up_skip);
            return (chain_up_mm_idx - i) + up_skip;
        }
        if (down_skip > 0) {
            return (chain_mm_idx - i) + down_skip;
        }
    }

    return sub_n - 1;
}

// ---------------------------------------------------------------------------
// Pack C -- Phase 1B: Fused w_up (Q8_0 super4 MUL_MAT, K=256, N=1) +
//   DSV4_HC_PRE (gated, hc=4) (+ optional Q8_1 into ctx.q8_1_cache).
// 64 CTAs (32 contiguous i0 per CTA = 1 exact block_q8_1), 512 threads/CTA
// (16 warps, 2 rows/warp, 16 lanes/row -> exact 128B coalesced LDG.64 per super4).
// ---------------------------------------------------------------------------
static __device__ __forceinline__ float hc_sigmoid_ftz_sm60(float x) {
#if NV130
    float e, r;
    const float k = -x * 1.4426950408889634f;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(k));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.0f + e));
    return r;
#else
    return 1.0f / (1.0f + expf(-x));
#endif
}

// BN==1: 4 warps/CTA (128 threads, 3 rows/CTA, 8 lanes/super4 = 4 super4/warp -> 4 iters at K=8192).
// BN>=2: 1 warp/CTA (32 threads, 4 super4/warp, zero SMEM, zero __syncthreads()).
// Two lanes cover each 32-element block, so yds.y (-32*sum_32) is doubled.
template <int BN, int NW = 1>
__launch_bounds__(NW * 32, (NW >= 8) ? 4 : 8)
static __global__ void q8_0_hc_down_scale_silu_packed_sm60(
        const super_q8_0_x4 * __restrict__ W,
        const hc_y_h2_blk   * __restrict__ Y_h2,
        float               * __restrict__ scale_dst,
        float               * __restrict__ silu_dst,
        const int M,
        const int n_lo,
        const int n_sup,
        const int stride_sup,
        const int n_b32,
        const float scale,
        const float bias) {
#if NV130
    if constexpr (BN == 1) {
        constexpr int NR_N1 = 3;
        const int row0 = blockIdx.x * NR_N1;
        if (row0 >= M) {
            return;
        }
        float acc[NR_N1] = { 0.0f, 0.0f, 0.0f };

        const int warp       = threadIdx.x >> 5;
        const int lane       = threadIdx.x & 31;
        const int sup_in_w   = lane >> 3;
        const int idx        = lane & 7;
        const int blk        = idx >> 1;
        const int hb         = idx & 1;

        for (int s = warp * 4 + sup_in_w; s < n_sup; s += NW * 4) {
            const hc_y_h2_blk * yb = Y_h2 + (s << 2) + blk;
            const uint4  y0  = __ldg(reinterpret_cast<const uint4 *>(yb->yh) + hb * 2 + 0);
            const uint4  y1  = __ldg(reinterpret_cast<const uint4 *>(yb->yh) + hb * 2 + 1);
            const float2 yds = __ldg(&yb->yds);

            uint2 q0[NR_N1], q1[NR_N1];
            float dw[NR_N1];
            #pragma unroll
            for (int r = 0; r < NR_N1; ++r) {
                const int rr = (row0 + r < M) ? (row0 + r) : (M - 1);
                const super_q8_0_x4 * sp = W + int64_t(rr) * stride_sup + s;
                q0[r] = __ldg(reinterpret_cast<const uint2 *>(sp->qs) + idx * 2 + 0);
                q1[r] = __ldg(reinterpret_cast<const uint2 *>(sp->qs) + idx * 2 + 1);
                dw[r] = __half2float(__ldg(&sp->d[blk]));
            }

            const half2 * h0 = reinterpret_cast<const half2 *>(&y0);
            const half2 * h1 = reinterpret_cast<const half2 *>(&y1);
            #pragma unroll
            for (int r = 0; r < NR_N1; ++r) {
                half2 we, wo;
                no_int8x4_to_half2x2_sub_raw(q0[r].x, we, wo);
                half2 ha = __hfma2(wo, h0[1], __hmul2(we, h0[0]));
                no_int8x4_to_half2x2_sub_raw(q0[r].y, we, wo);
                ha = __hfma2(we, h0[2], ha);
                ha = __hfma2(wo, h0[3], ha);
                no_int8x4_to_half2x2_sub_raw(q1[r].x, we, wo);
                ha = __hfma2(we, h1[0], ha);
                ha = __hfma2(wo, h1[1], ha);
                no_int8x4_to_half2x2_sub_raw(q1[r].y, we, wo);
                ha = __hfma2(we, h1[2], ha);
                ha = __hfma2(wo, h1[3], ha);
                const float2 f = __half22float2(ha);
                acc[r] += ((f.x + f.y) * yds.x + yds.y * 2.0f) * dw[r];
            }
        }

        __shared__ float s_w[NR_N1][NW];
        auto wred = [](float v) {
            v += __shfl_xor_sync(0xffffffffu, v, 16);
            v += __shfl_xor_sync(0xffffffffu, v, 8);
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            return v;
        };
        #pragma unroll
        for (int r = 0; r < NR_N1; ++r) {
            const float v = wred(acc[r]);
            if (lane == 0) {
                s_w[r][warp] = v;
            }
        }
        __syncthreads();
        if (threadIdx.x < NR_N1) {
            const int r = row0 + threadIdx.x;
            if (r < M) {
                float sum = 0.0f;
                #pragma unroll
                for (int w = 0; w < NW; ++w) {
                    sum += s_w[threadIdx.x][w];
                }
                const float sv  = sum * scale + bias;
                scale_dst[r] = sv;
                if (r < n_lo) {
                    silu_dst[r] = sv * hc_sigmoid_ftz_sm60(sv);
                }
            }
        }
        return;
    }

    const int row = blockIdx.x;
    if (row >= M) {
        return;
    }
    const super_q8_0_x4 * row_W = W + int64_t(row) * stride_sup;
    float acc[BN];
    #pragma unroll
    for (int t = 0; t < BN; ++t) {
        acc[t] = 0.0f;
    }
    {
        const int warp        = threadIdx.x >> 5;
        const int lane        = threadIdx.x & 31;
        const int sup_in_warp = lane >> 3;
        const int idx_in_sup  = lane & 7;
        const int blk_in_sup  = idx_in_sup >> 1;
        const int half_in_blk = idx_in_sup & 1;

        for (int s = warp * 4 + sup_in_warp; s < n_sup; s += NW * 4) {
            const super_q8_0_x4 * sp = row_W + s;
            const uint2 q0 = __ldg(reinterpret_cast<const uint2 *>(sp->qs) + idx_in_sup * 2 + 0);
            const uint2 q1 = __ldg(reinterpret_cast<const uint2 *>(sp->qs) + idx_in_sup * 2 + 1);
            const float dw = __half2float(__ldg(&sp->d[blk_in_sup]));

            half2 we0, wo0, we1, wo1, we2, wo2, we3, wo3;
            no_int8x4_to_half2x2_sub_raw(q0.x, we0, wo0);
            no_int8x4_to_half2x2_sub_raw(q0.y, we1, wo1);
            no_int8x4_to_half2x2_sub_raw(q1.x, we2, wo2);
            no_int8x4_to_half2x2_sub_raw(q1.y, we3, wo3);

            const int b32 = (s << 2) + blk_in_sup;
            #pragma unroll
            for (int t = 0; t < BN; ++t) {
                const hc_y_h2_blk * yb = Y_h2 + int64_t(t) * n_b32 + b32;
                const uint4  yh0 = __ldg(reinterpret_cast<const uint4 *>(yb->yh) + half_in_blk * 2 + 0);
                const uint4  yh1 = __ldg(reinterpret_cast<const uint4 *>(yb->yh) + half_in_blk * 2 + 1);
                const float2 yds = __ldg(&yb->yds);
                half2 h0[4], h1[4];
                memcpy(h0, &yh0, sizeof(h0));
                memcpy(h1, &yh1, sizeof(h1));

                half2 ha = __hfma2(we0, h0[0], __hmul2(wo0, h0[1]));
                ha = __hfma2(we1, h0[2], ha);
                ha = __hfma2(wo1, h0[3], ha);
                ha = __hfma2(we2, h1[0], ha);
                ha = __hfma2(wo2, h1[1], ha);
                ha = __hfma2(we3, h1[2], ha);
                ha = __hfma2(wo3, h1[3], ha);
                const float2 f = __half22float2(ha);
                acc[t] += ((f.x + f.y) * yds.x + yds.y * 2.0f) * dw;
            }
        }

        if constexpr (NW == 1) {
            #pragma unroll
            for (int t = 0; t < BN; ++t) {
                float v = acc[t];
                v += __shfl_xor_sync(0xffffffffu, v, 16);
                v += __shfl_xor_sync(0xffffffffu, v, 8);
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                v += __shfl_xor_sync(0xffffffffu, v, 2);
                v += __shfl_xor_sync(0xffffffffu, v, 1);
                if (lane == 0) {
                    const float sv = v * scale + bias;
                    scale_dst[int64_t(t) * M + row] = sv;
                    if (row < n_lo) {
                        silu_dst[int64_t(t) * n_lo + row] = sv * hc_sigmoid_ftz_sm60(sv);
                    }
                }
            }
        } else {
            __shared__ float s_w[BN][NW];
            #pragma unroll
            for (int t = 0; t < BN; ++t) {
                float v = acc[t];
                v += __shfl_xor_sync(0xffffffffu, v, 16);
                v += __shfl_xor_sync(0xffffffffu, v, 8);
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                v += __shfl_xor_sync(0xffffffffu, v, 2);
                v += __shfl_xor_sync(0xffffffffu, v, 1);
                if (lane == 0) {
                    s_w[t][warp] = v;
                }
            }
            __syncthreads();
            if (threadIdx.x < BN) {
                const int t = threadIdx.x;
                float sum = 0.0f;
                #pragma unroll
                for (int w = 0; w < NW; ++w) {
                    sum += s_w[t][w];
                }
                const float sv = sum * scale + bias;
                scale_dst[int64_t(t) * M + row] = sv;
                if (row < n_lo) {
                    silu_dst[int64_t(t) * n_lo + row] = sv * hc_sigmoid_ftz_sm60(sv);
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(W, Y_h2, scale_dst, silu_dst, M, n_lo, n_sup, stride_sup, n_b32, scale, bias);
#endif
}

template <int BN, int NR, int NW>
__launch_bounds__(NW * 32, (NW >= 8) ? 3 : 6)
static __global__ void q8_0_hc_down_scale_silu_packed_mr_sm60(
        const super_q8_0_x4 * __restrict__ W,
        const hc_y_h2_blk   * __restrict__ Y_h2,
        float               * __restrict__ scale_dst,
        float               * __restrict__ silu_dst,
        const int M,
        const int n_lo,
        const int n_sup,
        const int stride_sup,
        const int n_b32,
        const float scale,
        const float bias) {
#if NV130
    const int row0 = blockIdx.x * NR;
    if (row0 >= M) {
        return;
    }
    float acc[NR][BN];
    #pragma unroll
    for (int r = 0; r < NR; ++r) {
        #pragma unroll
        for (int t = 0; t < BN; ++t) {
            acc[r][t] = 0.0f;
        }
    }

    const int warp     = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int sup_in_w = lane >> 3;
    const int idx      = lane & 7;
    const int blk      = idx >> 1;
    const int hb       = idx & 1;

    for (int s = warp * 4 + sup_in_w; s < n_sup; s += NW * 4) {
        uint2 q0[NR], q1[NR];
        float dw[NR];
        #pragma unroll
        for (int r = 0; r < NR; ++r) {
            const int rr = (row0 + r < M) ? (row0 + r) : (M - 1);
            const super_q8_0_x4 * sp = W + int64_t(rr) * stride_sup + s;
            q0[r] = __ldg(reinterpret_cast<const uint2 *>(sp->qs) + idx * 2 + 0);
            q1[r] = __ldg(reinterpret_cast<const uint2 *>(sp->qs) + idx * 2 + 1);
            dw[r] = __half2float(__ldg(&sp->d[blk]));
        }

        const int b32 = (s << 2) + blk;
        #pragma unroll
        for (int t = 0; t < BN; ++t) {
            const hc_y_h2_blk * yb = Y_h2 + int64_t(t) * n_b32 + b32;
            const uint4  yh0 = __ldg(reinterpret_cast<const uint4 *>(yb->yh) + hb * 2 + 0);
            const uint4  yh1 = __ldg(reinterpret_cast<const uint4 *>(yb->yh) + hb * 2 + 1);
            const float2 yds = __ldg(&yb->yds);
            const half2 * h0 = reinterpret_cast<const half2 *>(&yh0);
            const half2 * h1 = reinterpret_cast<const half2 *>(&yh1);

            #pragma unroll
            for (int r = 0; r < NR; ++r) {
                half2 we, wo;
                no_int8x4_to_half2x2_sub_raw(q0[r].x, we, wo);
                half2 ha = __hfma2(wo, h0[1], __hmul2(we, h0[0]));
                no_int8x4_to_half2x2_sub_raw(q0[r].y, we, wo);
                ha = __hfma2(we, h0[2], ha);
                ha = __hfma2(wo, h0[3], ha);
                no_int8x4_to_half2x2_sub_raw(q1[r].x, we, wo);
                ha = __hfma2(we, h1[0], ha);
                ha = __hfma2(wo, h1[1], ha);
                no_int8x4_to_half2x2_sub_raw(q1[r].y, we, wo);
                ha = __hfma2(we, h1[2], ha);
                ha = __hfma2(wo, h1[3], ha);
                const float2 f = __half22float2(ha);
                acc[r][t] += ((f.x + f.y) * yds.x + yds.y * 2.0f) * dw[r];
            }
        }
    }

    __shared__ float s_w[NR][BN][NW];
    #pragma unroll
    for (int r = 0; r < NR; ++r) {
        #pragma unroll
        for (int t = 0; t < BN; ++t) {
            float v = acc[r][t];
            v += __shfl_xor_sync(0xffffffffu, v, 16);
            v += __shfl_xor_sync(0xffffffffu, v, 8);
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (lane == 0) {
                s_w[r][t][warp] = v;
            }
        }
    }
    __syncthreads();
    if (threadIdx.x < NR * BN) {
        const int r_i = threadIdx.x / BN;
        const int t   = threadIdx.x % BN;
        const int row = row0 + r_i;
        if (row < M) {
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < NW; ++w) {
                sum += s_w[r_i][t][w];
            }
            const float sv = sum * scale + bias;
            scale_dst[int64_t(t) * M + row] = sv;
            if (row < n_lo) {
                silu_dst[int64_t(t) * n_lo + row] = sv * hc_sigmoid_ftz_sm60(sv);
            }
        }
    }
#else
    GGML_UNUSED_VARS(W, Y_h2, scale_dst, silu_dst, M, n_lo, n_sup, stride_sup, n_b32, scale, bias);
#endif
}

template <int BN, int NR, int NWARPS>
__launch_bounds__(NWARPS * 32, (NWARPS == 16) ? 2 : 4)
static __global__ void q8_0_hc_down_scale_silu_sm60(
        const super_q8_0_x4 * __restrict__ W,
        const float         * __restrict__ Y,
        float               * __restrict__ scale_dst,
        float               * __restrict__ silu_dst,
        const int M,
        const int n_lo,
        const int n_sup,
        const int stride_sup,
        const int K,
        const float scale,
        const float bias) {
#if NV130
    const int row0 = blockIdx.x * NR;
    if (row0 >= M) {
        return;
    }
    const int warp        = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int sup_in_warp = lane >> 4;        // 0 or 1
    const int idx_in_sup  = lane & 15;        // 0..15 (uint2 index in qs[128])
    const int blk_in_sup  = idx_in_sup >> 2;  // 0..3
    const int g_in_blk    = idx_in_sup & 3;   // 0..3 (8 elems each)

    float acc[NR][BN];
    #pragma unroll
    for (int r = 0; r < NR; ++r) {
        #pragma unroll
        for (int t = 0; t < BN; ++t) {
            acc[r][t] = 0.0f;
        }
    }

    constexpr int SUP_STRIDE = NWARPS * 2;
    for (int s = warp * 2 + sup_in_warp; s < n_sup; s += SUP_STRIDE) {
        // Issue all NR weight HBM2 loads BEFORE loading/packing Y so W latency overlaps Y pack.
        uint2 q8[NR];
        half  dh[NR];
        #pragma unroll
        for (int r = 0; r < NR; ++r) {
            const int row = row0 + r;
            if (row < M) {
                const super_q8_0_x4 * sp = W + int64_t(row) * stride_sup + s;
                q8[r] = __ldg(reinterpret_cast<const uint2 *>(sp->qs) + idx_in_sup);
                dh[r] = __ldg(&sp->d[blk_in_sup]);
            }
        }

        const int k_base = (s << 7) + (blk_in_sup << 5) + (g_in_blk << 3);

        half2 yh0[BN], yh1[BN], yh2[BN], yh3[BN];
        float yd[BN], ysum_m128[BN];
        #pragma unroll
        for (int t = 0; t < BN; ++t) {
            const float4 * yf4 = reinterpret_cast<const float4 *>(Y + int64_t(t) * K + k_base);
            const float4 ya = __ldg(&yf4[0]);
            const float4 yb = __ldg(&yf4[1]);

            float amax = fmaxf(fmaxf(fmaxf(fabsf(ya.x), fabsf(ya.y)), fmaxf(fabsf(ya.z), fabsf(ya.w))),
                               fmaxf(fmaxf(fabsf(yb.x), fabsf(yb.y)), fmaxf(fabsf(yb.z), fabsf(yb.w))));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));

            const float inv_y = (amax > 0.0f) ? __fdividef(2048.0f, amax) : 0.0f;
            yh0[t] = __float22half2_rn(make_float2(ya.x * inv_y, ya.z * inv_y));
            yh1[t] = __float22half2_rn(make_float2(ya.y * inv_y, ya.w * inv_y));
            yh2[t] = __float22half2_rn(make_float2(yb.x * inv_y, yb.z * inv_y));
            yh3[t] = __float22half2_rn(make_float2(yb.y * inv_y, yb.w * inv_y));
            yd[t]        = amax * 2048.0f;
            ysum_m128[t] = -128.0f * ((ya.x + ya.y) + (ya.z + ya.w) + (yb.x + yb.y) + (yb.z + yb.w));
        }

        #pragma unroll
        for (int r = 0; r < NR; ++r) {
            const int row = row0 + r;
            if (row < M) {
                const float dw = __half2float(dh[r]);
                half2 we0, wo0, we1, wo1;
                no_int8x4_to_half2x2_sub_raw(q8[r].x, we0, wo0);
                no_int8x4_to_half2x2_sub_raw(q8[r].y, we1, wo1);

                #pragma unroll
                for (int t = 0; t < BN; ++t) {
                    half2 ha = __hfma2(we0, yh0[t], __hmul2(wo0, yh1[t]));
                    ha = __hfma2(we1, yh2[t], ha);
                    ha = __hfma2(wo1, yh3[t], ha);
                    const float2 f = __half22float2(ha);
                    acc[r][t] += ((f.x + f.y) * yd[t] + ysum_m128[t]) * dw;
                }
            }
        }
    }

    __shared__ float s_w[NR][BN][NWARPS];
    #pragma unroll
    for (int r = 0; r < NR; ++r) {
        #pragma unroll
        for (int t = 0; t < BN; ++t) {
            float v = acc[r][t];
            v += __shfl_xor_sync(0xffffffffu, v, 16);
            v += __shfl_xor_sync(0xffffffffu, v, 8);
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (lane == 0) {
                s_w[r][t][warp] = v;
            }
        }
    }
    __syncthreads();
    if (threadIdx.x < NR * BN) {
        const int r   = threadIdx.x / BN;
        const int t   = threadIdx.x - r * BN;
        const int row = row0 + r;
        if (row < M) {
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < NWARPS; ++w) {
                sum += s_w[r][t][w];
            }
            const float sv = sum * scale + bias;
            scale_dst[int64_t(t) * M + row] = sv;
            if (row < n_lo) {
                silu_dst[int64_t(t) * n_lo + row] = ggml_cuda_op_silu_single(sv);
            }
        }
    }
#else
    GGML_UNUSED_VARS(W, Y, scale_dst, silu_dst, M, n_lo, n_sup, stride_sup, K, scale, bias);
#endif
}

template <int BN, int NR, int NWARPS, bool WRITE_SCALE, bool HAS_INJ = false>
__launch_bounds__(NWARPS * 32, (NWARPS == 2) ? 8 : 4)
static __global__ void f16_hc_down_scale_silu_sm60(
        const half  * __restrict__ W,
        const float * __restrict__ Y,
        float       * __restrict__ scale_dst,
        float       * __restrict__ silu_dst,
        const int M,
        const int n_lo,
        const int K,
        const float scale,
        const float bias,
        const half  * __restrict__ W_inj = nullptr,
        float       * __restrict__ inj_dst = nullptr,
        const int M_inj = 0,
        const int down_blocks = 0,
        const float inj_scale = 1.0f,
        const float inj_bias = 0.0f) {
#if NV130
    const bool is_inj  = HAS_INJ && ((int) blockIdx.x >= down_blocks);
    const int  row0    = is_inj ? (((int) blockIdx.x - down_blocks) * NR) : ((int) blockIdx.x * NR);
    const half * W_cur = is_inj ? W_inj : W;
    const int    M_cur = is_inj ? M_inj : M;
    if (row0 >= M_cur) {
        return;
    }
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    half2 acc[NR][BN];
    #pragma unroll
    for (int r = 0; r < NR; ++r) {
        #pragma unroll
        for (int t = 0; t < BN; ++t) {
            acc[r][t] = make_half2(0.0f, 0.0f);
        }
    }

    const int K8 = K >> 3;
    const int K4 = K >> 2;
    #pragma unroll 2
    for (int col8 = tid; col8 < K8; col8 += NWARPS * 32) {
        half2 y0[BN], y1[BN], y2[BN], y3[BN];
        #pragma unroll
        for (int t = 0; t < BN; ++t) {
            const float4 * yf4 = reinterpret_cast<const float4 *>(Y) + int64_t(t) * K4 + col8 * 2;
            const float4 f0 = __ldg(&yf4[0]);
            const float4 f1 = __ldg(&yf4[1]);
            y0[t] = __float22half2_rn(make_float2(f0.x, f0.y));
            y1[t] = __float22half2_rn(make_float2(f0.z, f0.w));
            y2[t] = __float22half2_rn(make_float2(f1.x, f1.y));
            y3[t] = __float22half2_rn(make_float2(f1.z, f1.w));
        }
        #pragma unroll
        for (int r = 0; r < NR; ++r) {
            const int row = row0 + r;
            if (row < M_cur) {
                const uint4 uw = __ldg(reinterpret_cast<const uint4 *>(W_cur + int64_t(row) * K) + col8);
                const half2 * wh = reinterpret_cast<const half2 *>(&uw);
                #pragma unroll
                for (int t = 0; t < BN; ++t) {
                    acc[r][t] = __hfma2(wh[0], y0[t], acc[r][t]);
                    acc[r][t] = __hfma2(wh[1], y1[t], acc[r][t]);
                    acc[r][t] = __hfma2(wh[2], y2[t], acc[r][t]);
                    acc[r][t] = __hfma2(wh[3], y3[t], acc[r][t]);
                }
            }
        }
    }

    __shared__ float s_w[NR][BN][NWARPS];
    #pragma unroll
    for (int r = 0; r < NR; ++r) {
        #pragma unroll
        for (int t = 0; t < BN; ++t) {
            float v = __low2float(acc[r][t]) + __high2float(acc[r][t]);
            v += __shfl_xor_sync(0xffffffffu, v, 16);
            v += __shfl_xor_sync(0xffffffffu, v, 8);
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (lane == 0) {
                s_w[r][t][warp] = v;
            }
        }
    }
    __syncthreads();
    if (tid < NR * BN) {
        const int r   = tid / BN;
        const int t   = tid - r * BN;
        const int row = row0 + r;
        if (row < M_cur) {
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < NWARPS; ++w) {
                sum += s_w[r][t][w];
            }
            if (is_inj) {
                inj_dst[int64_t(t) * M_inj + row] = sum * inj_scale + inj_bias;
            } else {
                const float sv = sum * scale + bias;
                if constexpr (WRITE_SCALE) {
                    scale_dst[int64_t(t) * M + row] = sv;
                }
                if (row < n_lo) {
                    silu_dst[int64_t(t) * n_lo + row] = ggml_cuda_op_silu_single(sv);
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(W, Y, scale_dst, silu_dst, M, n_lo, K, scale, bias, W_inj, inj_dst, M_inj, down_blocks, inj_scale, inj_bias);
#endif
}

static __global__ void dequantize_super4_q8_0_f16_sm60(
        const super_q8_0_x4 * __restrict__ src,
        half                * __restrict__ dst,
        const int64_t n_super) {
    const int64_t idx  = (int64_t) blockIdx.x * 4 + (threadIdx.x >> 5);
    if (idx >= n_super) {
        return;
    }
    const int lane = threadIdx.x & 31;
    const int b    = lane >> 3;
    const super_q8_0_x4 * sup = src + idx;
    const half  d  = *reinterpret_cast<const half *>(&sup->d[b]);
    const half2 d2 = __half2half2(d);
    const uint32_t q4 = reinterpret_cast<const uint32_t *>(sup->qs)[lane];
    const int8_t q0 = (int8_t) (q4 & 0xffu);
    const int8_t q1 = (int8_t) ((q4 >>  8) & 0xffu);
    const int8_t q2 = (int8_t) ((q4 >> 16) & 0xffu);
    const int8_t q3 = (int8_t) ((q4 >> 24) & 0xffu);
    const half2 h0 = __hmul2(d2, __floats2half2_rn((float) q0, (float) q1));
    const half2 h1 = __hmul2(d2, __floats2half2_rn((float) q2, (float) q3));
    uint2 out;
    memcpy(&out.x, &h0, sizeof(uint32_t));
    memcpy(&out.y, &h1, sizeof(uint32_t));
    reinterpret_cast<uint2 *>(dst + idx * 128)[lane] = out;
}

void ggml_cuda_dequantize_super4_q8_0_f16(const void * src, half * dst, int64_t n_el, cudaStream_t stream) {
    const int64_t n_sup = n_el / 128;
    dequantize_super4_q8_0_f16_sm60<<<(unsigned int) ((n_sup + 3) / 4), 128, 0, stream>>>(
        reinterpret_cast<const super_q8_0_x4 *>(src), dst, n_sup);
}

template <int M_TAIL>
__launch_bounds__(128, 4)
static __global__ void hc_down_tail_f16_sm60(
        const half  * __restrict__ w_tail,
        const half  * __restrict__ y_f16,
        float       * __restrict__ scale_dst,
        const int K, const int M_full, const int n_lo, const int nt,
        const float scale, const float bias) {
#if NV130
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int t0   = (blockIdx.x * 4 + warp) * 2;
    if (t0 >= nt) {
        return;
    }
    const bool has_t1 = (t0 + 1 < nt);
    const int  K8     = K >> 3;
    const uint4 * y0_8 = reinterpret_cast<const uint4 *>(y_f16 + int64_t(t0) * K);
    const uint4 * y1_8 = has_t1 ? reinterpret_cast<const uint4 *>(y_f16 + int64_t(t0 + 1) * K) : y0_8;

    float acc0[M_TAIL], acc1[M_TAIL];
    half2 h0[M_TAIL],   h1[M_TAIL];
    #pragma unroll
    for (int r = 0; r < M_TAIL; ++r) {
        acc0[r] = 0.0f;
        acc1[r] = 0.0f;
        h0[r]   = make_half2(0.0f, 0.0f);
        h1[r]   = make_half2(0.0f, 0.0f);
    }

    int step = 0;
    for (int k8 = lane; k8 < K8; k8 += 32, ++step) {
        const uint4 yv0 = __ldg(&y0_8[k8]);
        const uint4 yv1 = has_t1 ? __ldg(&y1_8[k8]) : make_uint4(0, 0, 0, 0);
        const half2 * yh0 = reinterpret_cast<const half2 *>(&yv0);
        const half2 * yh1 = reinterpret_cast<const half2 *>(&yv1);
        #pragma unroll
        for (int r = 0; r < M_TAIL; ++r) {
            const uint4 wv = __ldg(reinterpret_cast<const uint4 *>(w_tail + int64_t(r) * K) + k8);
            const half2 * wh = reinterpret_cast<const half2 *>(&wv);
            h0[r] = __hfma2(wh[0], yh0[0], h0[r]);
            h0[r] = __hfma2(wh[1], yh0[1], h0[r]);
            h0[r] = __hfma2(wh[2], yh0[2], h0[r]);
            h0[r] = __hfma2(wh[3], yh0[3], h0[r]);
            if (has_t1) {
                h1[r] = __hfma2(wh[0], yh1[0], h1[r]);
                h1[r] = __hfma2(wh[1], yh1[1], h1[r]);
                h1[r] = __hfma2(wh[2], yh1[2], h1[r]);
                h1[r] = __hfma2(wh[3], yh1[3], h1[r]);
            }
        }
        if ((step & 15) == 15) {
            #pragma unroll
            for (int r = 0; r < M_TAIL; ++r) {
                const float2 f0 = __half22float2(h0[r]);
                const float2 f1 = __half22float2(h1[r]);
                acc0[r] += f0.x + f0.y;
                acc1[r] += f1.x + f1.y;
                h0[r] = make_half2(0.0f, 0.0f);
                h1[r] = make_half2(0.0f, 0.0f);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < M_TAIL; ++r) {
        const float2 f0 = __half22float2(h0[r]);
        const float2 f1 = __half22float2(h1[r]);
        float s0 = warp_reduce_sum<32>(acc0[r] + f0.x + f0.y);
        float s1 = warp_reduce_sum<32>(acc1[r] + f1.x + f1.y);
        if (lane == 0) {
            scale_dst[int64_t(t0) * M_full + n_lo + r] = s0 * scale + bias;
            if (has_t1) {
                scale_dst[int64_t(t0 + 1) * M_full + n_lo + r] = s1 * scale + bias;
            }
        }
    }
#else
    GGML_UNUSED_VARS(w_tail, y_f16, scale_dst, K, M_full, n_lo, nt, scale, bias);
#endif
}

template <bool WRITE_SCALE, bool WRITE_LO_F16>
static __global__ void hc_down_f16_scale_silu_sm60(
        const half * __restrict__ gemm_f16,
        float      * __restrict__ scale_dst,
        float      * __restrict__ silu_dst,
        half       * __restrict__ lo_f16_dst,
        const int n_lo, const int M_full,
        const float scale, const float bias) {
    const int col4  = blockIdx.x * blockDim.x + threadIdx.x;
    const int it    = blockIdx.y;
    const int n_lo4 = n_lo >> 2;
    if (col4 >= n_lo4) {
        return;
    }
    const uint2 u = __ldg(reinterpret_cast<const uint2 *>(gemm_f16 + int64_t(it) * n_lo) + col4);
    const float2 f01 = __half22float2(*reinterpret_cast<const half2 *>(&u.x));
    const float2 f23 = __half22float2(*reinterpret_cast<const half2 *>(&u.y));
    const float4 v = make_float4(
        f01.x * scale + bias, f01.y * scale + bias,
        f23.x * scale + bias, f23.y * scale + bias);
    if constexpr (WRITE_SCALE) {
        float * sd = scale_dst + int64_t(it) * M_full + col4 * 4;
        if ((M_full & 3) == 0) {
            *reinterpret_cast<float4 *>(sd) = v;
        } else {
            sd[0] = v.x; sd[1] = v.y; sd[2] = v.z; sd[3] = v.w;
        }
    }
    const float4 s = make_float4(
        ggml_cuda_op_silu_single(v.x), ggml_cuda_op_silu_single(v.y),
        ggml_cuda_op_silu_single(v.z), ggml_cuda_op_silu_single(v.w));
    reinterpret_cast<float4 *>(silu_dst + int64_t(it) * n_lo)[col4] = s;
    if constexpr (WRITE_LO_F16) {
        const half2 h0 = __float22half2_rn(make_float2(s.x, s.y));
        const half2 h1 = __float22half2_rn(make_float2(s.z, s.w));
        uint2 out;
        memcpy(&out.x, &h0, sizeof(uint32_t));
        memcpy(&out.y, &h1, sizeof(uint32_t));
        reinterpret_cast<uint2 *>(lo_f16_dst + int64_t(it) * n_lo)[col4] = out;
    }
}

template <bool WRITE_PRE_F16, bool XN_IS_F16 = false>
static __global__ void dsv4_hc_pre_f16w_vec4_sm60(
        const void  * __restrict__ xn,
        const half  * __restrict__ gate_f16,
        float       * __restrict__ dst,
        half        * __restrict__ pre_f16_dst,
        const int n_embd,
        const float pre_scale) {
    const int col4   = blockIdx.x * blockDim.x + threadIdx.x;
    const int it     = blockIdx.y;
    const int ncols4 = n_embd >> 2;
    if (col4 >= ncols4) {
        return;
    }
    const int64_t base_t = int64_t(it) * (n_embd * 4);
    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    #pragma unroll
    for (int ih = 0; ih < 4; ++ih) {
        float4 xv;
        if constexpr (XN_IS_F16) {
            const uint2  xu  = __ldg(reinterpret_cast<const uint2 *>(
                reinterpret_cast<const half *>(xn) + base_t + int64_t(ih) * n_embd) + col4);
            const float2 x01 = __half22float2(*reinterpret_cast<const half2 *>(&xu.x));
            const float2 x23 = __half22float2(*reinterpret_cast<const half2 *>(&xu.y));
            xv = make_float4(x01.x, x01.y, x23.x, x23.y);
        } else {
            xv = __ldg(reinterpret_cast<const float4 *>(
                reinterpret_cast<const float *>(xn) + base_t + int64_t(ih) * n_embd) + col4);
        }
        const uint2  gu  = __ldg(reinterpret_cast<const uint2  *>(gate_f16 + base_t + int64_t(ih) * n_embd) + col4);
        const float2 g01 = __half22float2(*reinterpret_cast<const half2 *>(&gu.x));
        const float2 g23 = __half22float2(*reinterpret_cast<const half2 *>(&gu.y));
        sum.x = fmaf(xv.x, hc_sigmoid_ftz_sm60(g01.x), sum.x);
        sum.y = fmaf(xv.y, hc_sigmoid_ftz_sm60(g01.y), sum.y);
        sum.z = fmaf(xv.z, hc_sigmoid_ftz_sm60(g23.x), sum.z);
        sum.w = fmaf(xv.w, hc_sigmoid_ftz_sm60(g23.y), sum.w);
    }
    const float4 r = make_float4(sum.x * pre_scale, sum.y * pre_scale, sum.z * pre_scale, sum.w * pre_scale);
    reinterpret_cast<float4 *>(dst + int64_t(it) * n_embd)[col4] = r;
    if constexpr (WRITE_PRE_F16) {
        const half2 h0 = __float22half2_rn(make_float2(r.x, r.y));
        const half2 h1 = __float22half2_rn(make_float2(r.z, r.w));
        uint2 out;
        memcpy(&out.x, &h0, sizeof(uint32_t));
        memcpy(&out.y, &h1, sizeof(uint32_t));
        reinterpret_cast<uint2 *>(pre_f16_dst + int64_t(it) * n_embd)[col4] = out;
    }
}

static void nv_run_cublas_hgemm_f16_sm60(
        ggml_backend_cuda_context & ctx,
        const half * w_f16, const half * x_f16, half * c_f16,
        int M, int N, int K, int lda, int ldb, int ldc) {
    static const half alpha_h = 1.0;
    static const half beta_h  = 0.0;
    cublasHandle_t cublas_h = ctx.cublas_handle();
    const cublasGemmAlgo_t algo = nv130_select_hgemm_algo(M, N, K);
    if (algo != CUBLAS_GEMM_DEFAULT) {
        const cublasStatus_t st = cublasGemmEx(
            cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
            M, N, K,
            &alpha_h, w_f16, CUDA_R_16F, lda,
                      x_f16, CUDA_R_16F, ldb,
            &beta_h,  c_f16, CUDA_R_16F, ldc,
            CUBLAS_COMPUTE_16F, algo);
        if (st == CUBLAS_STATUS_SUCCESS) {
            return;
        }
    }
    CUBLAS_CHECK(cublasGemmEx(
        cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
        M, N, K,
        &alpha_h, w_f16, CUDA_R_16F, lda,
                  x_f16, CUDA_R_16F, ldb,
        &beta_h,  c_f16, CUDA_R_16F, ldc,
        CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

int ggml_cuda_try_hc_down_scale_silu_sm60(ggml_backend_cuda_context & ctx,
                                          const ggml_cgraph *         cgraph,
                                          int                         i,
                                          const half *                pre_y_f16,
                                          bool                        dry_run) {
    if (!nv_opt_q() || !hc_fuse_enabled()) {
        return 0;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!nv_is_130(cc) || i + 2 >= cgraph->n_nodes) {
        return 0;
    }

    const ggml_tensor * mm = cgraph->nodes[i];
    if (mm->op != GGML_OP_MUL_MAT || mm->type != GGML_TYPE_F32 || mm->src[1]->type != GGML_TYPE_F32) {
        return 0;
    }
    const ggml_tensor * w = mm->src[0];
    const ggml_tensor * y = mm->src[1];
    const bool is_q8  = (w->type == GGML_TYPE_Q8_0);
    const bool is_f16 = (w->type == GGML_TYPE_F16);
    if (!is_q8 && !is_f16) {
        return 0;
    }
    const int64_t K  = w->ne[0];
    const int64_t M  = w->ne[1];
    const int64_t nt = y->ne[1];
    const bool is_prefill_nt = (nt >= 256 && nt <= 65535);
    if (M <= 0 || M > 512 || K < 4096 || (K % 128) != 0 || (!is_prefill_nt && (nt < 1 || nt > 4)) ||
            w->ne[2] != 1 || w->ne[3] != 1 || y->ne[2] != 1 || y->ne[3] != 1 ||
            !ggml_is_contiguous(w) || !ggml_is_contiguous(y) || !ggml_is_contiguous(mm)) {
        return 0;
    }
    if (!ggml_cuda_is_aligned(y, 16) || (y->nb[1] % 16) != 0) {
        return 0;
    }
    if (is_f16 && (!ggml_cuda_is_aligned(w, 16) || (w->nb[1] % 16) != 0)) {
        return 0;
    }

    const ggml_tensor * scale_node = cgraph->nodes[i + 1];
    if (scale_node->op != GGML_OP_SCALE || scale_node->type != GGML_TYPE_F32 ||
            scale_node->src[0] != mm || !ggml_is_contiguous(scale_node)) {
        return 0;
    }

    int silu_idx = -1;
    const int max_walk = (i + 5 < cgraph->n_nodes) ? (i + 5) : cgraph->n_nodes;
    for (int k = i + 2; k < max_walk; ++k) {
        const ggml_tensor * cand = cgraph->nodes[k];
        if (cand->op == GGML_OP_VIEW && cand->view_src == scale_node) {
            continue;
        }
        if (cand->op == GGML_OP_UNARY && ggml_get_unary_op(cand) == GGML_UNARY_OP_SILU) {
            silu_idx = k;
        }
        break;
    }
    if (silu_idx < 0) {
        return 0;
    }

    const ggml_tensor * silu_node = cgraph->nodes[silu_idx];
    const ggml_tensor * silu_in   = silu_node->src[0];
    if (silu_node->type != GGML_TYPE_F32 || silu_in->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(silu_node) || silu_node->ne[1] != nt ||
            silu_node->ne[2] != 1 || silu_node->ne[3] != 1) {
        return 0;
    }
    if (silu_in != scale_node) {
        if (silu_in->op != GGML_OP_VIEW || silu_in->view_src != scale_node ||
                silu_in->data != scale_node->data || silu_in->nb[0] != sizeof(float) ||
                silu_in->nb[1] != scale_node->nb[1] || silu_in->ne[1] != nt ||
                silu_in->ne[2] != 1 || silu_in->ne[3] != 1 || silu_in->ne[0] > M) {
            return 0;
        }
    }

    int sub_idxs[6];
    ggml_op sub_ops[6];
    int sub_n = 0;
    sub_idxs[sub_n] = i;     sub_ops[sub_n++] = GGML_OP_MUL_MAT;
    sub_idxs[sub_n] = i + 1; sub_ops[sub_n++] = GGML_OP_SCALE;
    for (int k = i + 2; k < silu_idx; ++k) {
        if (cgraph->nodes[k] == silu_in) {
            sub_idxs[sub_n] = k;
            sub_ops[sub_n++] = cgraph->nodes[k]->op;
        }
    }
    sub_idxs[sub_n] = silu_idx; sub_ops[sub_n++] = GGML_OP_UNARY;

    bool write_scale = true;
    if (silu_in == scale_node) {
        // Standalone hc_down (e.g. Flash-Next): only silu_node is an external output.
        const int out_one[1] = { silu_idx };
        if (ggml_can_fuse_subgraph_ext(cgraph, sub_idxs, sub_n, sub_ops, out_one, 1)) {
            write_scale = false;
        } else {
            const int out_two[2] = { i + 1, silu_idx };
            if (!ggml_can_fuse_subgraph_ext(cgraph, sub_idxs, sub_n, sub_ops, out_two, 2)) {
                return 0;
            }
        }
    } else {
        const int out_two[2] = { i + 1, silu_idx };
        if (!ggml_can_fuse_subgraph_ext(cgraph, sub_idxs, sub_n, sub_ops, out_two, 2)) {
            return 0;
        }
    }

    if (hc_span_overlaps(silu_node, y) || hc_span_overlaps(silu_node, w)) {
        return 0;
    }
    if (write_scale && (hc_span_overlaps(scale_node, y) || hc_span_overlaps(scale_node, silu_node) ||
            hc_span_overlaps(scale_node, w))) {
        return 0;
    }

    float scale = 1.0f;
    float bias  = 0.0f;
    memcpy(&scale, (const float *) scale_node->op_params + 0, sizeof(float));
    memcpy(&bias,  (const float *) scale_node->op_params + 1, sizeof(float));
    const int n_lo = (int) silu_node->ne[0];

    const ggml_tensor * w_inj        = nullptr;
    const ggml_tensor * inj_scale_nd = nullptr;
    float inj_scale   = 1.0f;
    float inj_bias    = 0.0f;
    int   inj_end_idx = silu_idx;
    if (is_f16 && silu_idx + 2 < cgraph->n_nodes) {
        const ggml_tensor * mm_inj  = cgraph->nodes[silu_idx + 1];
        const ggml_tensor * scl_inj = cgraph->nodes[silu_idx + 2];
        if (mm_inj->op == GGML_OP_MUL_MAT && mm_inj->type == GGML_TYPE_F32 &&
                mm_inj->src[1] == y && mm_inj->src[0]->type == GGML_TYPE_F16 &&
                mm_inj->src[0]->ne[0] == K && mm_inj->src[0]->ne[1] > 0 && mm_inj->src[0]->ne[1] <= 8 &&
                (!is_prefill_nt || (mm_inj->src[0]->ne[1] == 4 && ggml_cuda_is_aligned(scl_inj, 16))) &&
                mm_inj->src[0]->ne[2] == 1 && mm_inj->src[0]->ne[3] == 1 &&
                ggml_is_contiguous(mm_inj->src[0]) && ggml_is_contiguous(mm_inj) &&
                ggml_cuda_is_aligned(mm_inj->src[0], 16) && (mm_inj->src[0]->nb[1] % 16) == 0 &&
                scl_inj->op == GGML_OP_SCALE && scl_inj->type == GGML_TYPE_F32 &&
                scl_inj->src[0] == mm_inj && ggml_is_contiguous(scl_inj)) {
            int inj_sub[8];
            ggml_op inj_ops[8];
            int inj_n = sub_n;
            for (int k = 0; k < sub_n; ++k) {
                inj_sub[k] = sub_idxs[k];
                inj_ops[k] = sub_ops[k];
            }
            inj_sub[inj_n] = silu_idx + 1; inj_ops[inj_n++] = GGML_OP_MUL_MAT;
            inj_sub[inj_n] = silu_idx + 2; inj_ops[inj_n++] = GGML_OP_SCALE;
            bool ok_inj = false;
            if (!write_scale) {
                const int out_inj[2] = { silu_idx, silu_idx + 2 };
                ok_inj = ggml_can_fuse_subgraph_ext(cgraph, inj_sub, inj_n, inj_ops, out_inj, 2);
            } else {
                const int out_inj[3] = { i + 1, silu_idx, silu_idx + 2 };
                ok_inj = ggml_can_fuse_subgraph_ext(cgraph, inj_sub, inj_n, inj_ops, out_inj, 3);
            }
            if (ok_inj &&
                    !hc_span_overlaps(scl_inj, y) &&
                    !hc_span_overlaps(scl_inj, w) &&
                    !hc_span_overlaps(scl_inj, mm_inj->src[0]) &&
                    !hc_span_overlaps(scl_inj, silu_node) &&
                    (!write_scale || !hc_span_overlaps(scl_inj, scale_node))) {
                w_inj        = mm_inj->src[0];
                inj_scale_nd = scl_inj;
                inj_end_idx  = silu_idx + 2;
                memcpy(&inj_scale, (const float *) scl_inj->op_params + 0, sizeof(float));
                memcpy(&inj_bias,  (const float *) scl_inj->op_params + 1, sizeof(float));
            }
        }
    }

    if (is_prefill_nt) {
        const int m_tail = (int) M - n_lo;
        if (n_lo < 64 || (n_lo & 63) != 0 || m_tail < 0 || (m_tail != 0 && m_tail != 4) ||
                !ggml_cuda_is_aligned(silu_node, 16) || (write_scale && !ggml_cuda_is_aligned(scale_node, 16))) {
            return 0;
        }
        if (dry_run) {
            return inj_end_idx - i;
        }
        cudaStream_t stream = ctx.stream();
        const half * y_f16 = pre_y_f16;
        ggml_cuda_pool_alloc<half> y_f16_alloc(ctx.pool());
        if (y_f16 == nullptr) {
            if (ctx.curr_stream_no == 0 && ctx.fp4_x_f16_buf != nullptr &&
                    ctx.fp4_x_f16_src_data == y->data &&
                    ctx.fp4_x_f16_nc == (int) nt && ctx.fp4_x_f16_k == (int) K && ctx.fp4_x_f16_lds == (int) K) {
                y_f16 = ctx.fp4_x_f16_buf;
            } else {
                y_f16_alloc.alloc((size_t) K * (size_t) nt);
                ggml_get_to_fp16_cuda(GGML_TYPE_F32)(y->data, y_f16_alloc.get(), K * nt, stream);
                y_f16 = y_f16_alloc.get();
            }
        }

        const half * w_f16 = nullptr;
        ggml_cuda_pool_alloc<half> w_f16_alloc(ctx.pool());
        if (is_f16) {
            w_f16 = (const half *) w->data;
        } else {
            w_f16_alloc.alloc((size_t) M * (size_t) K);
            if (ggml_cuda_is_padded_weight(w)) {
                const int64_t n_sup_total = (M * K) >> 7;
                dequantize_super4_q8_0_f16_sm60<<<(unsigned int) ((n_sup_total + 3) / 4), 128, 0, stream>>>(
                    reinterpret_cast<const super_q8_0_x4 *>(w->data), w_f16_alloc.get(), n_sup_total);
            } else {
                ggml_get_to_fp16_cuda(GGML_TYPE_Q8_0)(w->data, w_f16_alloc.get(), M * K, stream);
            }
            w_f16 = w_f16_alloc.get();
        }

        ggml_cuda_pool_alloc<half> gemm_f16(ctx.pool(), (size_t) n_lo * (size_t) nt);
        nv_run_cublas_hgemm_f16_sm60(ctx, w_f16, y_f16, gemm_f16.get(), n_lo, (int) nt, (int) K, (int) K, (int) K, n_lo);

        if (m_tail == 4 && write_scale) {
            const unsigned int grid_tail = (unsigned int) ((nt + 7) / 8);
            hc_down_tail_f16_sm60<4><<<grid_tail, 128, 0, stream>>>(
                w_f16 + int64_t(n_lo) * K, y_f16, (float *) scale_node->data,
                (int) K, (int) M, n_lo, (int) nt, scale, bias);
        } else if (w_inj != nullptr) {
            const unsigned int grid_tail = (unsigned int) ((nt + 7) / 8);
            hc_down_tail_f16_sm60<4><<<grid_tail, 128, 0, stream>>>(
                (const half *) w_inj->data, y_f16, (float *) inj_scale_nd->data,
                (int) K, 4, 0, (int) nt, inj_scale, inj_bias);
        }

        half * lo_f16_out = nullptr;
        if (ctx.curr_stream_no == 0 && (size_t) n_lo * (size_t) nt * sizeof(half) <= ggml_backend_cuda_context::FP4_X_F16_CACHE_MAX_BYTES) {
            const int next_idx = inj_end_idx + 1;
            if (next_idx < cgraph->n_nodes && cgraph->nodes[next_idx]->op == GGML_OP_MUL_MAT &&
                    cgraph->nodes[next_idx]->src[1] == silu_node) {
                lo_f16_out = ctx.fp4_x_f16_cache_reserve(silu_node->data, ggml_nbytes(silu_node), (int) nt, n_lo, n_lo);
            }
        }

        const int n_lo4 = n_lo >> 2;
        const int tpb   = (n_lo4 <= 64) ? 64 : 256;
        const dim3 grid_ep((unsigned int) ((n_lo4 + tpb - 1) / tpb), (unsigned int) nt, 1);
        if (write_scale) {
            if (lo_f16_out != nullptr) {
                hc_down_f16_scale_silu_sm60<true, true><<<grid_ep, tpb, 0, stream>>>(
                    gemm_f16.get(), (float *) scale_node->data, (float *) silu_node->data, lo_f16_out,
                    n_lo, (int) M, scale, bias);
            } else {
                hc_down_f16_scale_silu_sm60<true, false><<<grid_ep, tpb, 0, stream>>>(
                    gemm_f16.get(), (float *) scale_node->data, (float *) silu_node->data, nullptr,
                    n_lo, (int) M, scale, bias);
            }
        } else {
            if (lo_f16_out != nullptr) {
                hc_down_f16_scale_silu_sm60<false, true><<<grid_ep, tpb, 0, stream>>>(
                    gemm_f16.get(), nullptr, (float *) silu_node->data, lo_f16_out,
                    n_lo, (int) M, scale, bias);
            } else {
                hc_down_f16_scale_silu_sm60<false, false><<<grid_ep, tpb, 0, stream>>>(
                    gemm_f16.get(), nullptr, (float *) silu_node->data, nullptr,
                    n_lo, (int) M, scale, bias);
            }
        }
        return inj_end_idx - i;
    }

    if (is_f16) {
        auto launch_f16 = [&](auto bn_tag) {
            constexpr int BN = decltype(bn_tag)::value;
            constexpr int NR = 2;
            constexpr int NW = (BN == 1) ? 2 : 4;
            const int down_blocks = (int) ((M + NR - 1) / NR);
            if (w_inj != nullptr) {
                const int m_inj = (int) w_inj->ne[1];
                const int inj_blocks = (m_inj + NR - 1) / NR;
                const unsigned int grid_x = (unsigned int) (down_blocks + inj_blocks);
                if (write_scale) {
                    f16_hc_down_scale_silu_sm60<BN, NR, NW, true, true><<<grid_x, NW * 32, 0, ctx.stream()>>>(
                        (const half *) w->data, (const float *) y->data,
                        (float *) scale_node->data, (float *) silu_node->data,
                        (int) M, n_lo, (int) K, scale, bias,
                        (const half *) w_inj->data, (float *) inj_scale_nd->data,
                        m_inj, down_blocks, inj_scale, inj_bias);
                } else {
                    f16_hc_down_scale_silu_sm60<BN, NR, NW, false, true><<<grid_x, NW * 32, 0, ctx.stream()>>>(
                        (const half *) w->data, (const float *) y->data,
                        nullptr, (float *) silu_node->data,
                        (int) M, n_lo, (int) K, scale, bias,
                        (const half *) w_inj->data, (float *) inj_scale_nd->data,
                        m_inj, down_blocks, inj_scale, inj_bias);
                }
            } else {
                const unsigned int grid_x = (unsigned int) down_blocks;
                if (write_scale) {
                    f16_hc_down_scale_silu_sm60<BN, NR, NW, true, false><<<grid_x, NW * 32, 0, ctx.stream()>>>(
                        (const half *) w->data, (const float *) y->data,
                        (float *) scale_node->data, (float *) silu_node->data,
                        (int) M, n_lo, (int) K, scale, bias);
                } else {
                    f16_hc_down_scale_silu_sm60<BN, NR, NW, false, false><<<grid_x, NW * 32, 0, ctx.stream()>>>(
                        (const half *) w->data, (const float *) y->data,
                        nullptr, (float *) silu_node->data,
                        (int) M, n_lo, (int) K, scale, bias);
                }
            }
        };
        if      (nt == 1) launch_f16(std::integral_constant<int, 1>{});
        else if (nt == 2) launch_f16(std::integral_constant<int, 2>{});
        else if (nt == 3) launch_f16(std::integral_constant<int, 3>{});
        else              launch_f16(std::integral_constant<int, 4>{});
        return inj_end_idx - i;
    }

    bool x_padded = false;
    const void * w_ptr = ggml_cuda_get_padded_weight(w, ctx.stream(), &x_padded);
    if (!x_padded) {
        return 0;
    }

    const int n_sup = (int) (K >> 7);

    const hc_y_h2_blk * y_h2 = nullptr;
    if (ctx.q8_1_cache_buf != nullptr && ctx.curr_stream_no == 0) {
        for (int s = 0; s < ctx.Q8_1_CACHE_SLOTS; ++s) {
            auto & slot = ctx.q8_1_cache[s];
            if (slot.src_data == y->data && slot.src_type == GGML_TYPE_COUNT &&
                    slot.ne10 == K && slot.n_rows == nt) {
                slot.tick = ++ctx.q8_1_cache_tick;
                y_h2 = reinterpret_cast<const hc_y_h2_blk *>(ctx.q8_1_cache_buf + (size_t) s * ctx.Q8_1_CACHE_SLOT_BYTES);
                break;
            }
        }
    }

    if (y_h2 != nullptr) {
        if (nt == 1) {
            const unsigned int grid_p = (unsigned int) ((M + 2) / 3);
            q8_0_hc_down_scale_silu_packed_sm60<1, 8><<<grid_p, 256, 0, ctx.stream()>>>(
                reinterpret_cast<const super_q8_0_x4 *>(w_ptr), y_h2,
                (float *) scale_node->data, (float *) silu_node->data,
                (int) M, n_lo, n_sup, n_sup, (int) (K >> 5), scale, bias);
            return silu_idx - i;
        }
        auto launch_mr = [&](auto bn_tag, auto nr_tag, auto nw_tag) {
            constexpr int BN = decltype(bn_tag)::value;
            constexpr int NR = decltype(nr_tag)::value;
            constexpr int NW = decltype(nw_tag)::value;
            const unsigned int gx = (unsigned int) ((M + NR - 1) / NR);
            q8_0_hc_down_scale_silu_packed_mr_sm60<BN, NR, NW><<<gx, NW * 32, 0, ctx.stream()>>>(
                reinterpret_cast<const super_q8_0_x4 *>(w_ptr), y_h2,
                (float *) scale_node->data, (float *) silu_node->data,
                (int) M, n_lo, n_sup, n_sup, (int) (K >> 5), scale, bias);
        };
        if      (nt == 2) launch_mr(std::integral_constant<int, 2>{}, std::integral_constant<int, 3>{}, std::integral_constant<int, 8>{});
        else if (nt == 3) launch_mr(std::integral_constant<int, 3>{}, std::integral_constant<int, 2>{}, std::integral_constant<int, 4>{});
        else              launch_mr(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{}, std::integral_constant<int, 4>{});
        return silu_idx - i;
    }

    auto launch = [&](auto bn_tag, auto nr_tag, auto nw_tag) {
        constexpr int BN = decltype(bn_tag)::value;
        constexpr int NR = decltype(nr_tag)::value;
        constexpr int NW = decltype(nw_tag)::value;
        const unsigned int grid_x = (unsigned int) ((M + NR - 1) / NR);
        q8_0_hc_down_scale_silu_sm60<BN, NR, NW><<<grid_x, NW * 32, 0, ctx.stream()>>>(
            reinterpret_cast<const super_q8_0_x4 *>(w_ptr),
            (const float *) y->data,
            (float *) scale_node->data,
            (float *) silu_node->data,
            (int) M, n_lo, n_sup, n_sup, (int) K, scale, bias);
    };
    if      (nt == 1) launch(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{}, std::integral_constant<int, 4>{});
    else if (nt == 2) launch(std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{}, std::integral_constant<int, 8>{});
    else if (nt == 3) launch(std::integral_constant<int, 3>{}, std::integral_constant<int, 2>{}, std::integral_constant<int, 8>{});
    else              launch(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{}, std::integral_constant<int, 8>{});

    return silu_idx - i;
}

template <int BN, bool WRITE_Q8, bool WRITE_FP4, bool WRITE_H2 = false>
__launch_bounds__((WRITE_Q8 ? 32 : ((WRITE_H2 || WRITE_FP4 || BN > 1) ? 16 : 8)) * 8, WRITE_Q8 ? 4 : ((WRITE_H2 || WRITE_FP4 || BN > 1) ? 8 : 16))
static __global__ void q8_0_hc_up_pre_hfma2_sm60(
        const super_q8_0_x4 * __restrict__ W,
        const float         * __restrict__ lo_f32,
        const float         * __restrict__ xn,
        float               * __restrict__ dst,
        block_q8_1          * __restrict__ y_q8,
        half2               * __restrict__ yh_out,
        float2              * __restrict__ yds_out,
        uint4               * __restrict__ yq_fp4,
        float               * __restrict__ yd_fp4,
        const int                          n_embd,
        const float                        scale,
        half2               * __restrict__ y16_yh_out = nullptr,
        float2              * __restrict__ y16_yds_out = nullptr) {
#if NV130
    constexpr int ROWS_PER_CTA = WRITE_Q8 ? 32 : ((WRITE_H2 || WRITE_FP4 || BN > 1) ? 16 : 8);
    constexpr int NTHREADS     = ROWS_PER_CTA * 8;
    constexpr bool DO_PF       = (BN == 1);

    const int tid      = threadIdx.x;
    const int i0_local = tid >> 3;
    const int tl       = tid & 7;
    const int blk      = tl >> 1;
    const int i0       = blockIdx.x * ROWS_PER_CTA + i0_local;

    __shared__ alignas(16) uint4 s_lo[BN][32];
    __shared__ float s_yd[BN][16];
    __shared__ float s_ysum[BN][16];

    const super_q8_0_x4 * sp0 = W + int64_t(i0) * 2;
    const int64_t ih_stride   = int64_t(n_embd) * 2;

    uint2 w0a, w0b, w1a, w1b;
    half d0, d1;
    if constexpr (DO_PF) {
        const super_q8_0_x4 * sp1 = sp0 + 1;
        w0a = __ldg(reinterpret_cast<const uint2 *>(sp0->qs) + tl * 2 + 0);
        w0b = __ldg(reinterpret_cast<const uint2 *>(sp0->qs) + tl * 2 + 1);
        w1a = __ldg(reinterpret_cast<const uint2 *>(sp1->qs) + tl * 2 + 0);
        w1b = __ldg(reinterpret_cast<const uint2 *>(sp1->qs) + tl * 2 + 1);
        d0  = __ldg(&sp0->d[blk]);
        d1  = __ldg(&sp1->d[blk]);
    }

    // 64 threads load 256 floats via float4 (16 groups of 4 threads = 16 floats -> only 2 shfl_xor)
    for (int idx = tid; idx < BN * 64; idx += NTHREADS) {
        const int t   = idx >> 6;
        const int k4  = idx & 63;
        const float4 f = __ldg(reinterpret_cast<const float4 *>(lo_f32 + int64_t(t) * 256) + k4);
        float amax = fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w)));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        float ysum = (f.x + f.y) + (f.z + f.w);
        ysum += __shfl_xor_sync(0xffffffffu, ysum, 1);
        ysum += __shfl_xor_sync(0xffffffffu, ysum, 2);

        const float inv = (amax > 0.0f) ? __fdividef(2048.0f, amax) : 0.0f;
        half2 * sh = reinterpret_cast<half2 *>(s_lo[t]);
        sh[k4 * 2 + 0] = __float22half2_rn(make_float2(f.x * inv, f.z * inv));
        sh[k4 * 2 + 1] = __float22half2_rn(make_float2(f.y * inv, f.w * inv));
        if ((k4 & 3) == 0) {
            const int g16 = k4 >> 2;
            s_yd[t][g16]   = amax * 2048.0f;
            s_ysum[t][g16] = -128.0f * ysum;
        }
    }
    __syncthreads();

    float mixed_acc[BN];
    #pragma unroll
    for (int t = 0; t < BN; ++t) {
        mixed_acc[t] = 0.0f;
    }

    uint4 y0_a_c, y0_b_c, y1_a_c, y1_b_c;
    float yd0_c = 0.0f, ys0_c = 0.0f, yd1_c = 0.0f, ys1_c = 0.0f;
    if constexpr (BN == 1) {
        y0_a_c = s_lo[0][tl * 2 + 0];
        y0_b_c = s_lo[0][tl * 2 + 1];
        y1_a_c = s_lo[0][16 + tl * 2 + 0];
        y1_b_c = s_lo[0][16 + tl * 2 + 1];
        yd0_c  = s_yd[0][tl];
        ys0_c  = s_ysum[0][tl];
        yd1_c  = s_yd[0][8 + tl];
        ys1_c  = s_ysum[0][8 + tl];
    }

    #pragma unroll (BN == 1 ? 4 : 1)
    for (int ih = 0; ih < 4; ++ih) {
        if constexpr (!DO_PF) {
            const super_q8_0_x4 * sp1 = sp0 + 1;
            w0a = __ldg(reinterpret_cast<const uint2 *>(sp0->qs) + tl * 2 + 0);
            w0b = __ldg(reinterpret_cast<const uint2 *>(sp0->qs) + tl * 2 + 1);
            w1a = __ldg(reinterpret_cast<const uint2 *>(sp1->qs) + tl * 2 + 0);
            w1b = __ldg(reinterpret_cast<const uint2 *>(sp1->qs) + tl * 2 + 1);
            d0  = __ldg(&sp0->d[blk]);
            d1  = __ldg(&sp1->d[blk]);
        }
        uint2 nw0a, nw0b, nw1a, nw1b;
        half nd0, nd1;
        if constexpr (DO_PF) {
            if (ih + 1 < 4) {
                const super_q8_0_x4 * nsp0 = sp0 + ih_stride;
                const super_q8_0_x4 * nsp1 = nsp0 + 1;
                nw0a = __ldg(reinterpret_cast<const uint2 *>(nsp0->qs) + tl * 2 + 0);
                nw0b = __ldg(reinterpret_cast<const uint2 *>(nsp0->qs) + tl * 2 + 1);
                nw1a = __ldg(reinterpret_cast<const uint2 *>(nsp1->qs) + tl * 2 + 0);
                nw1b = __ldg(reinterpret_cast<const uint2 *>(nsp1->qs) + tl * 2 + 1);
                nd0  = __ldg(&nsp0->d[blk]);
                nd1  = __ldg(&nsp1->d[blk]);
            }
        }
        sp0 += ih_stride;

        const float dw0 = __half2float(d0);
        const float dw1 = __half2float(d1);
        const int64_t row = int64_t(ih) * n_embd + i0;

        half2 we0, wo0, we1, wo1, we2, wo2, we3, wo3;
        half2 we4, wo4, we5, wo5, we6, wo6, we7, wo7;
        no_int8x4_to_half2x2_sub_raw(w0a.x, we0, wo0);
        no_int8x4_to_half2x2_sub_raw(w0a.y, we1, wo1);
        no_int8x4_to_half2x2_sub_raw(w0b.x, we2, wo2);
        no_int8x4_to_half2x2_sub_raw(w0b.y, we3, wo3);
        no_int8x4_to_half2x2_sub_raw(w1a.x, we4, wo4);
        no_int8x4_to_half2x2_sub_raw(w1a.y, we5, wo5);
        no_int8x4_to_half2x2_sub_raw(w1b.x, we6, wo6);
        no_int8x4_to_half2x2_sub_raw(w1b.y, we7, wo7);

        #pragma unroll
        for (int t = 0; t < BN; ++t) {
            const uint4 y0_a = (BN == 1) ? y0_a_c : s_lo[t][tl * 2 + 0];
            const uint4 y0_b = (BN == 1) ? y0_b_c : s_lo[t][tl * 2 + 1];
            const uint4 y1_a = (BN == 1) ? y1_a_c : s_lo[t][16 + tl * 2 + 0];
            const uint4 y1_b = (BN == 1) ? y1_b_c : s_lo[t][16 + tl * 2 + 1];
            const half2 * h0a = reinterpret_cast<const half2 *>(&y0_a);
            const half2 * h0b = reinterpret_cast<const half2 *>(&y0_b);
            const half2 * h1a = reinterpret_cast<const half2 *>(&y1_a);
            const half2 * h1b = reinterpret_cast<const half2 *>(&y1_b);
            const float yd0 = (BN == 1) ? yd0_c : s_yd[t][tl];
            const float ys0 = (BN == 1) ? ys0_c : s_ysum[t][tl];
            const float yd1 = (BN == 1) ? yd1_c : s_yd[t][8 + tl];
            const float ys1 = (BN == 1) ? ys1_c : s_ysum[t][8 + tl];

            half2 ha0 = __hfma2(wo0, h0a[1], __hmul2(we0, h0a[0]));
            ha0 = __hfma2(we1, h0a[2], ha0);
            ha0 = __hfma2(wo1, h0a[3], ha0);
            ha0 = __hfma2(we2, h0b[0], ha0);
            ha0 = __hfma2(wo2, h0b[1], ha0);
            ha0 = __hfma2(we3, h0b[2], ha0);
            ha0 = __hfma2(wo3, h0b[3], ha0);

            half2 ha1 = __hfma2(wo4, h1a[1], __hmul2(we4, h1a[0]));
            ha1 = __hfma2(we5, h1a[2], ha1);
            ha1 = __hfma2(wo5, h1a[3], ha1);
            ha1 = __hfma2(we6, h1b[0], ha1);
            ha1 = __hfma2(wo6, h1b[1], ha1);
            ha1 = __hfma2(we7, h1b[2], ha1);
            ha1 = __hfma2(wo7, h1b[3], ha1);

            const float2 f0 = __half22float2(ha0);
            const float2 f1 = __half22float2(ha1);
            float gate_v = ((f0.x + f0.y) * yd0 + ys0) * dw0
                         + ((f1.x + f1.y) * yd1 + ys1) * dw1;
            gate_v += __shfl_xor_sync(0xffffffffu, gate_v, 1);
            gate_v += __shfl_xor_sync(0xffffffffu, gate_v, 2);
            gate_v += __shfl_xor_sync(0xffffffffu, gate_v, 4);

            if (tl == 0) {
                const float xv = __ldg(&xn[int64_t(t) * (4 * n_embd) + row]);
                const float wv = hc_sigmoid_ftz_sm60(gate_v);
                mixed_acc[t] += xv * wv;
            }
        }
        if constexpr (DO_PF) {
            if (ih + 1 < 4) { w0a = nw0a; w0b = nw0b; w1a = nw1a; w1b = nw1b; d0 = nd0; d1 = nd1; }
        }
    }

    __shared__ __align__(16) float s_mixed[BN][ROWS_PER_CTA];
    if (tl == 0) {
        #pragma unroll
        for (int t = 0; t < BN; ++t) {
            const float mv = scale * mixed_acc[t];
            dst[int64_t(t) * n_embd + i0] = mv;
            if constexpr (WRITE_Q8 || WRITE_FP4 || WRITE_H2) {
                s_mixed[t][i0_local] = mv;
            }
        }
    }

    if constexpr (WRITE_Q8 || WRITE_FP4 || WRITE_H2) {
        __syncthreads();
    }

    if constexpr (WRITE_H2) {
        if (tid < BN * ROWS_PER_CTA) {
            const int t      = tid / ROWS_PER_CTA;
            const int l      = tid - t * ROWS_PER_CTA;
            const int half16 = l >> 4;
            const int l16    = l & 15;
            const float v    = s_mixed[t][l];
            const unsigned hmask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;

            float amax = fabsf(v);
            amax = fmaxf(amax, __shfl_xor_sync(hmask, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(hmask, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(hmask, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(hmask, amax, 8));

            float ysum = v;
            ysum += __shfl_xor_sync(hmask, ysum, 1);
            ysum += __shfl_xor_sync(hmask, ysum, 2);
            ysum += __shfl_xor_sync(hmask, ysum, 4);
            ysum += __shfl_xor_sync(hmask, ysum, 8);

            const float inv_y = (amax > 0.0f) ? (2048.0f / amax) : 0.0f;
            const float vs    = v * inv_y;
            const float vs_p2 = __shfl_down_sync(hmask, vs, 2);
            const int64_t b16_g = int64_t(t) * (n_embd >> 4) + int64_t(blockIdx.x) * (ROWS_PER_CTA >> 4) + half16;
            const int64_t out_h2_base = b16_g * 8 + (l16 >> 2) * 2;
            if ((l16 & 3) == 0) {
                yh_out[out_h2_base + 0] = __float22half2_rn(make_float2(vs, vs_p2));
                if (y16_yh_out != nullptr) {
                    y16_yh_out[out_h2_base + 0] = __float22half2_rn(make_float2(vs * 16.0f, vs_p2 * 16.0f));
                }
            } else if ((l16 & 3) == 1) {
                yh_out[out_h2_base + 1] = __float22half2_rn(make_float2(vs, vs_p2));
                if (y16_yh_out != nullptr) {
                    y16_yh_out[out_h2_base + 1] = __float22half2_rn(make_float2(vs * 16.0f, vs_p2 * 16.0f));
                }
            }
            if (l16 == 0) {
                yds_out[b16_g] = make_float2(amax * 2048.0f, -128.0f * ysum);
                if (y16_yds_out != nullptr) {
                    y16_yds_out[b16_g] = make_float2(amax, ysum);
                }
            }
        }
    }

    if constexpr (WRITE_Q8) {
        if (tid < BN * 32) {
            const int t   = tid >> 5;
            const int l   = tid & 31;
            const float val = s_mixed[t][l];
            float amax = fabsf(val);
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));

            const float  d = amax / 127.0f;
            const int8_t q = (amax == 0.0f) ? 0 : (int8_t) roundf(val / d);

            int qsum = (int) q;
            qsum += __shfl_xor_sync(0xffffffffu, qsum, 1);
            qsum += __shfl_xor_sync(0xffffffffu, qsum, 2);
            qsum += __shfl_xor_sync(0xffffffffu, qsum, 4);
            qsum += __shfl_xor_sync(0xffffffffu, qsum, 8);
            qsum += __shfl_xor_sync(0xffffffffu, qsum, 16);

            block_q8_1 * out_blk = y_q8 + int64_t(t) * (n_embd >> 5) + blockIdx.x;
            out_blk->qs[l] = q;
            if (l == 0) {
                out_blk->ds = make_half2(d, d * qsum);
            }
        }
    }

    if constexpr (WRITE_FP4) {
        constexpr int FP4_SUBS = ROWS_PER_CTA >> 4; // 2 if ROWS_PER_CTA==32, 1 if 16
        if (tid < BN * FP4_SUBS * 4) {
            const int t       = tid / (FP4_SUBS * 4);
            const int i_loc   = tid - t * (FP4_SUBS * 4);
            const int sub_loc = i_loc >> 2;
            const int gg      = i_loc & 3;
            const float4 r    = reinterpret_cast<const float4 *>(s_mixed[t])[i_loc];

            float amax = fmaxf(fmaxf(fabsf(r.x), fabsf(r.y)), fmaxf(fabsf(r.z), fabsf(r.w)));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));

            const float inv_y = (amax > 0.0f) ? (8192.0f / amax) : 0.0f;
            half2 h[2];
            h[0] = __float22half2_rn(make_float2(r.x * inv_y, r.z * inv_y));
            h[1] = __float22half2_rn(make_float2(r.y * inv_y, r.w * inv_y));

            const int n_sub  = n_embd >> 4;
            const int64_t sub_g = int64_t(t) * n_sub + blockIdx.x * FP4_SUBS + sub_loc;
            const int slot = (gg == 1) ? 2 : ((gg == 2) ? 1 : gg);
            reinterpret_cast<uint2 *>(yq_fp4)[sub_g * 4 + slot] = *reinterpret_cast<const uint2 *>(h);
            if (gg == 0) {
                yd_fp4[sub_g] = amax * 2.0f;
            }
        }
    }
#else
    GGML_UNUSED_VARS(W, lo_f32, xn, dst, y_q8, yh_out, yds_out, yq_fp4, yd_fp4, n_embd, scale);
#endif
}

// 16 lanes/row variant (8 lanes/super4 = exact 128B coalesced qs per quarter-warp)
// for BN>=2 (Q8/H2) and BN>=3 (!Q8&&!H2), cutting register pressure and latency.
template <int BN, bool WRITE_Q8, bool WRITE_FP4, bool WRITE_H2 = false>
__launch_bounds__((WRITE_Q8 ? 32 : ((WRITE_H2 || WRITE_FP4) ? 16 : 8)) * 16, WRITE_Q8 ? 2 : ((WRITE_H2 || WRITE_FP4) ? 4 : 8))
static __global__ void q8_0_hc_up_pre_hfma2_u4_sm60(
        const super_q8_0_x4 * __restrict__ W,
        const float         * __restrict__ lo_f32,
        const float         * __restrict__ xn,
        float               * __restrict__ dst,
        block_q8_1          * __restrict__ y_q8,
        half2               * __restrict__ yh_out,
        float2              * __restrict__ yds_out,
        uint4               * __restrict__ yq_fp4,
        float               * __restrict__ yd_fp4,
        const int                          n_embd,
        const float                        scale,
        half2               * __restrict__ y16_yh_out = nullptr,
        float2              * __restrict__ y16_yds_out = nullptr) {
#if NV130
    constexpr int ROWS_PER_CTA = WRITE_Q8 ? 32 : ((WRITE_H2 || WRITE_FP4) ? 16 : 8);
    constexpr int NTHREADS     = ROWS_PER_CTA * 16;

    const int tid      = threadIdx.x;
    const int tl       = tid & 15;
    const int sp_i     = tl >> 3;
    const int idx      = tl & 7;
    const int blk      = idx >> 1;
    const int i0_local = tid >> 4;
    const int i0       = blockIdx.x * ROWS_PER_CTA + i0_local;

    __shared__ alignas(16) uint4 s_lo[BN][32];
    __shared__ float s_yd[BN][16];
    __shared__ float s_ysum[BN][16];

    for (int i = tid; i < BN * 64; i += NTHREADS) {
        const int t  = i >> 6;
        const int k4 = i & 63;
        const float4 f = __ldg(reinterpret_cast<const float4 *>(lo_f32 + int64_t(t) * 256) + k4);
        float amax = fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w)));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        float ysum = (f.x + f.y) + (f.z + f.w);
        ysum += __shfl_xor_sync(0xffffffffu, ysum, 1);
        ysum += __shfl_xor_sync(0xffffffffu, ysum, 2);

        const float inv = (amax > 0.0f) ? __fdividef(2048.0f, amax) : 0.0f;
        half2 * sh = reinterpret_cast<half2 *>(s_lo[t]);
        sh[k4 * 2 + 0] = __float22half2_rn(make_float2(f.x * inv, f.z * inv));
        sh[k4 * 2 + 1] = __float22half2_rn(make_float2(f.y * inv, f.w * inv));
        if ((k4 & 3) == 0) {
            const int g16 = k4 >> 2;
            s_yd[t][g16]   = amax * 2048.0f;
            s_ysum[t][g16] = -128.0f * ysum;
        }
    }
    __syncthreads();

    const int64_t ih_stride = int64_t(n_embd) * 2;
    const super_q8_0_x4 * sp = W + int64_t(i0) * 2 + sp_i;

    float mixed_acc[BN];
    #pragma unroll
    for (int t = 0; t < BN; ++t) {
        mixed_acc[t] = 0.0f;
    }

    #pragma unroll 1
    for (int ih = 0; ih < 4; ++ih) {
        const uint2 q0 = __ldg(reinterpret_cast<const uint2 *>(sp->qs) + idx * 2 + 0);
        const uint2 q1 = __ldg(reinterpret_cast<const uint2 *>(sp->qs) + idx * 2 + 1);
        const float dw = __half2float(__ldg(&sp->d[blk]));
        sp += ih_stride;

        half2 we0, wo0, we1, wo1, we2, wo2, we3, wo3;
        no_int8x4_to_half2x2_sub_raw(q0.x, we0, wo0);
        no_int8x4_to_half2x2_sub_raw(q0.y, we1, wo1);
        no_int8x4_to_half2x2_sub_raw(q1.x, we2, wo2);
        no_int8x4_to_half2x2_sub_raw(q1.y, we3, wo3);

        const int64_t row = int64_t(ih) * n_embd + i0;
        #pragma unroll
        for (int t = 0; t < BN; ++t) {
            const uint4 ya = s_lo[t][tl * 2 + 0];
            const uint4 yb = s_lo[t][tl * 2 + 1];
            const half2 * h0 = reinterpret_cast<const half2 *>(&ya);
            const half2 * h1 = reinterpret_cast<const half2 *>(&yb);

            half2 ha = __hfma2(wo0, h0[1], __hmul2(we0, h0[0]));
            ha = __hfma2(we1, h0[2], ha);
            ha = __hfma2(wo1, h0[3], ha);
            ha = __hfma2(we2, h1[0], ha);
            ha = __hfma2(wo2, h1[1], ha);
            ha = __hfma2(we3, h1[2], ha);
            ha = __hfma2(wo3, h1[3], ha);

            const float2 f = __half22float2(ha);
            float gate_v = ((f.x + f.y) * s_yd[t][tl] + s_ysum[t][tl]) * dw;
            gate_v += __shfl_xor_sync(0xffffffffu, gate_v, 1);
            gate_v += __shfl_xor_sync(0xffffffffu, gate_v, 2);
            gate_v += __shfl_xor_sync(0xffffffffu, gate_v, 4);
            gate_v += __shfl_xor_sync(0xffffffffu, gate_v, 8);

            if (tl == 0) {
                const float xv = __ldg(&xn[int64_t(t) * (4 * n_embd) + row]);
                mixed_acc[t] += xv * hc_sigmoid_ftz_sm60(gate_v);
            }
        }
    }

    __shared__ __align__(16) float s_mixed[BN][ROWS_PER_CTA];
    if (tl == 0) {
        #pragma unroll
        for (int t = 0; t < BN; ++t) {
            const float mv = scale * mixed_acc[t];
            dst[int64_t(t) * n_embd + i0] = mv;
            if constexpr (WRITE_Q8 || WRITE_FP4 || WRITE_H2) {
                s_mixed[t][i0_local] = mv;
            }
        }
    }

    if constexpr (WRITE_Q8 || WRITE_FP4 || WRITE_H2) {
        __syncthreads();
    }

    if constexpr (WRITE_H2) {
        if (tid < BN * ROWS_PER_CTA) {
            const int t      = tid / ROWS_PER_CTA;
            const int l      = tid - t * ROWS_PER_CTA;
            const int half16 = l >> 4;
            const int l16    = l & 15;
            const float v    = s_mixed[t][l];
            const unsigned hmask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;

            float amax = fabsf(v);
            amax = fmaxf(amax, __shfl_xor_sync(hmask, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(hmask, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(hmask, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(hmask, amax, 8));

            float ysum = v;
            ysum += __shfl_xor_sync(hmask, ysum, 1);
            ysum += __shfl_xor_sync(hmask, ysum, 2);
            ysum += __shfl_xor_sync(hmask, ysum, 4);
            ysum += __shfl_xor_sync(hmask, ysum, 8);

            const float inv_y = (amax > 0.0f) ? (2048.0f / amax) : 0.0f;
            const float vs    = v * inv_y;
            const float vs_p2 = __shfl_down_sync(hmask, vs, 2);
            const int64_t b16_g = int64_t(t) * (n_embd >> 4) + int64_t(blockIdx.x) * (ROWS_PER_CTA >> 4) + half16;
            const int64_t out_h2_base = b16_g * 8 + (l16 >> 2) * 2;
            if ((l16 & 3) == 0) {
                yh_out[out_h2_base + 0] = __float22half2_rn(make_float2(vs, vs_p2));
                if (y16_yh_out != nullptr) {
                    y16_yh_out[out_h2_base + 0] = __float22half2_rn(make_float2(vs * 16.0f, vs_p2 * 16.0f));
                }
            } else if ((l16 & 3) == 1) {
                yh_out[out_h2_base + 1] = __float22half2_rn(make_float2(vs, vs_p2));
                if (y16_yh_out != nullptr) {
                    y16_yh_out[out_h2_base + 1] = __float22half2_rn(make_float2(vs * 16.0f, vs_p2 * 16.0f));
                }
            }
            if (l16 == 0) {
                yds_out[b16_g] = make_float2(amax * 2048.0f, -128.0f * ysum);
                if (y16_yds_out != nullptr) {
                    y16_yds_out[b16_g] = make_float2(amax, ysum);
                }
            }
        }
    }

    if constexpr (WRITE_Q8) {
        if (tid < BN * 32) {
            const int t   = tid >> 5;
            const int l   = tid & 31;
            const float val = s_mixed[t][l];
            float amax = fabsf(val);
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));

            const float  d = amax / 127.0f;
            const int8_t q = (amax == 0.0f) ? 0 : (int8_t) roundf(val / d);

            int qsum = (int) q;
            qsum += __shfl_xor_sync(0xffffffffu, qsum, 1);
            qsum += __shfl_xor_sync(0xffffffffu, qsum, 2);
            qsum += __shfl_xor_sync(0xffffffffu, qsum, 4);
            qsum += __shfl_xor_sync(0xffffffffu, qsum, 8);
            qsum += __shfl_xor_sync(0xffffffffu, qsum, 16);

            block_q8_1 * out_blk = y_q8 + int64_t(t) * (n_embd >> 5) + blockIdx.x;
            out_blk->qs[l] = q;
            if (l == 0) {
                out_blk->ds = make_half2(d, d * qsum);
            }
        }
    }

    if constexpr (WRITE_FP4) {
        constexpr int FP4_SUBS = ROWS_PER_CTA >> 4;
        if (tid < BN * FP4_SUBS * 4) {
            const int t       = tid / (FP4_SUBS * 4);
            const int i_loc   = tid - t * (FP4_SUBS * 4);
            const int sub_loc = i_loc >> 2;
            const int gg      = i_loc & 3;
            const float4 r    = reinterpret_cast<const float4 *>(s_mixed[t])[i_loc];

            float amax = fmaxf(fmaxf(fabsf(r.x), fabsf(r.y)), fmaxf(fabsf(r.z), fabsf(r.w)));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));

            const float inv_y = (amax > 0.0f) ? (8192.0f / amax) : 0.0f;
            half2 h[2];
            h[0] = __float22half2_rn(make_float2(r.x * inv_y, r.z * inv_y));
            h[1] = __float22half2_rn(make_float2(r.y * inv_y, r.w * inv_y));

            const int n_sub     = n_embd >> 4;
            const int64_t sub_g = int64_t(t) * n_sub + blockIdx.x * FP4_SUBS + sub_loc;
            const int slot = (gg == 1) ? 2 : ((gg == 2) ? 1 : gg);
            reinterpret_cast<uint2 *>(yq_fp4)[sub_g * 4 + slot] = *reinterpret_cast<const uint2 *>(h);
            if (gg == 0) {
                yd_fp4[sub_g] = amax * 2.0f;
            }
        }
    }
#else
    GGML_UNUSED_VARS(W, lo_f32, xn, dst, y_q8, yh_out, yds_out, yq_fp4, yd_fp4, n_embd, scale);
#endif
}

// Fused F16 hc_up (K=320, M=4*n_embd) + DSV4_HC_PRE (sigmoid gate * xn_3d sum * scale) + optional Q8_1 pack.
// Targets Flash-Next (sm_60 HFMA2, 8 lanes/row x 5 uint4 LDG.128 = 40 F16/thread = 320 elems, 0 spills).
template <int BN, bool WRITE_Q8, bool WRITE_Y16 = false>
__launch_bounds__(((WRITE_Q8 || WRITE_Y16 || BN > 1) ? 32 : 8) * 8, (WRITE_Q8 || WRITE_Y16 || BN > 1) ? 4 : 8)
static __global__ void f16_hc_up_pre_hfma2_sm60(
        const half       * __restrict__ W,
        const float      * __restrict__ lo_f32,
        const float      * __restrict__ xn,
        float            * __restrict__ dst,
        block_q8_1       * __restrict__ y_q8,
        uint4            * __restrict__ yh_out,
        float2           * __restrict__ yds_out,
        const int                       n_embd,
        const float                     scale) {
#if NV130
    constexpr int ROWS_PER_CTA = (WRITE_Q8 || WRITE_Y16 || BN > 1) ? 32 : 8;
    constexpr int NTHREADS     = ROWS_PER_CTA * 8;
    const int tid      = threadIdx.x;
    const int i0_local = tid >> 3;
    const int tl       = tid & 7;
    const int i0       = blockIdx.x * ROWS_PER_CTA + i0_local;

    __shared__ __align__(16) half2 s_lo[BN][160];
    const uint4 * wp0 = reinterpret_cast<const uint4 *>(W + int64_t(i0) * 320);
    const int64_t ih_u4_stride = int64_t(n_embd) * 40;
    uint4 w0, w1, w2, w3, w4;
    if constexpr (BN == 1) {
        w0 = __ldg(wp0 +  0 + tl);
        w1 = __ldg(wp0 +  8 + tl);
        w2 = __ldg(wp0 + 16 + tl);
        w3 = __ldg(wp0 + 24 + tl);
        w4 = __ldg(wp0 + 32 + tl);
    }

    for (int idx = tid; idx < BN * 80; idx += NTHREADS) {
        const int t  = idx / 80;
        const int k4 = idx - t * 80;
        const float4 fv = __ldg(reinterpret_cast<const float4 *>(lo_f32 + int64_t(t) * 320) + k4);
        s_lo[t][k4 * 2 + 0] = __float22half2_rn(make_float2(fv.x, fv.y));
        s_lo[t][k4 * 2 + 1] = __float22half2_rn(make_float2(fv.z, fv.w));
    }
    __syncthreads();

    float mixed_acc[BN];
    #pragma unroll
    for (int t = 0; t < BN; ++t) {
        mixed_acc[t] = 0.0f;
    }

    #pragma unroll (BN == 1 ? 4 : 1)
    for (int ih = 0; ih < 4; ++ih) {
        const int64_t row = int64_t(ih) * n_embd + i0;
        if constexpr (BN > 1) {
            const uint4 * wp = wp0 + int64_t(ih) * ih_u4_stride;
            w0 = __ldg(wp +  0 + tl);
            w1 = __ldg(wp +  8 + tl);
            w2 = __ldg(wp + 16 + tl);
            w3 = __ldg(wp + 24 + tl);
            w4 = __ldg(wp + 32 + tl);
        }
        uint4 nw0, nw1, nw2, nw3, nw4;
        if constexpr (BN == 1) {
            if (ih + 1 < 4) {
                const uint4 * nwp = wp0 + int64_t(ih + 1) * ih_u4_stride;
                nw0 = __ldg(nwp +  0 + tl);
                nw1 = __ldg(nwp +  8 + tl);
                nw2 = __ldg(nwp + 16 + tl);
                nw3 = __ldg(nwp + 24 + tl);
                nw4 = __ldg(nwp + 32 + tl);
            }
        }

        const half2 * h0 = reinterpret_cast<const half2 *>(&w0);
        const half2 * h1 = reinterpret_cast<const half2 *>(&w1);
        const half2 * h2 = reinterpret_cast<const half2 *>(&w2);
        const half2 * h3 = reinterpret_cast<const half2 *>(&w3);
        const half2 * h4 = reinterpret_cast<const half2 *>(&w4);

        #pragma unroll
        for (int t = 0; t < BN; ++t) {
            const uint4 * yp = reinterpret_cast<const uint4 *>(s_lo[t]);
            const uint4 y0 = yp[ 0 + tl];
            const uint4 y1 = yp[ 8 + tl];
            const uint4 y2 = yp[16 + tl];
            const uint4 y3 = yp[24 + tl];
            const uint4 y4 = yp[32 + tl];

            const half2 * hy0 = reinterpret_cast<const half2 *>(&y0);
            const half2 * hy1 = reinterpret_cast<const half2 *>(&y1);
            const half2 * hy2 = reinterpret_cast<const half2 *>(&y2);
            const half2 * hy3 = reinterpret_cast<const half2 *>(&y3);
            const half2 * hy4 = reinterpret_cast<const half2 *>(&y4);

            half2 ha = __hmul2(h0[0], hy0[0]);
            ha = __hfma2(h0[1], hy0[1], ha);
            ha = __hfma2(h0[2], hy0[2], ha);
            ha = __hfma2(h0[3], hy0[3], ha);
            ha = __hfma2(h1[0], hy1[0], ha);
            ha = __hfma2(h1[1], hy1[1], ha);
            ha = __hfma2(h1[2], hy1[2], ha);
            ha = __hfma2(h1[3], hy1[3], ha);
            ha = __hfma2(h2[0], hy2[0], ha);
            ha = __hfma2(h2[1], hy2[1], ha);
            ha = __hfma2(h2[2], hy2[2], ha);
            ha = __hfma2(h2[3], hy2[3], ha);
            ha = __hfma2(h3[0], hy3[0], ha);
            ha = __hfma2(h3[1], hy3[1], ha);
            ha = __hfma2(h3[2], hy3[2], ha);
            ha = __hfma2(h3[3], hy3[3], ha);
            ha = __hfma2(h4[0], hy4[0], ha);
            ha = __hfma2(h4[1], hy4[1], ha);
            ha = __hfma2(h4[2], hy4[2], ha);
            ha = __hfma2(h4[3], hy4[3], ha);

            const float2 f2 = __half22float2(ha);
            float gate_v = f2.x + f2.y;
            gate_v += __shfl_xor_sync(0xffffffffu, gate_v, 1);
            gate_v += __shfl_xor_sync(0xffffffffu, gate_v, 2);
            gate_v += __shfl_xor_sync(0xffffffffu, gate_v, 4);

            if (tl == 0) {
                const float xv = __ldg(&xn[int64_t(t) * (4 * n_embd) + row]);
                const float wv = hc_sigmoid_ftz_sm60(gate_v);
                mixed_acc[t] += xv * wv;
            }
        }
        if constexpr (BN == 1) {
            if (ih + 1 < 4) { w0 = nw0; w1 = nw1; w2 = nw2; w3 = nw3; w4 = nw4; }
        }
    }

    __shared__ __align__(16) float s_mixed[BN][ROWS_PER_CTA];
    if (tl == 0) {
        #pragma unroll
        for (int t = 0; t < BN; ++t) {
            const float mv = scale * mixed_acc[t];
            dst[int64_t(t) * n_embd + i0] = mv;
            if constexpr (WRITE_Q8 || WRITE_Y16) {
                s_mixed[t][i0_local] = mv;
            }
        }
    }

    if constexpr (WRITE_Y16) {
        __syncthreads();
        if (tid < BN * 8) {
            const int t      = tid >> 3;
            const int i8     = tid & 7;
            const int sub    = i8 >> 2;
            const int g4     = i8 & 3;
            const float4 r   = reinterpret_cast<const float4 *>(s_mixed[t])[i8];

            float amax16 = fmaxf(fmaxf(fabsf(r.x), fabsf(r.y)), fmaxf(fabsf(r.z), fabsf(r.w)));
            amax16 = fmaxf(amax16, __shfl_xor_sync(0xffffffffu, amax16, 1));
            amax16 = fmaxf(amax16, __shfl_xor_sync(0xffffffffu, amax16, 2));

            float sum16 = (r.x + r.y) + (r.z + r.w);
            sum16 += __shfl_xor_sync(0xffffffffu, sum16, 1);
            sum16 += __shfl_xor_sync(0xffffffffu, sum16, 2);

            const float inv = (amax16 > 1e-30f) ? __fdividef(32768.0f, amax16) : 0.0f;
            const half2 h0 = __float22half2_rn(make_float2(r.x * inv, r.z * inv));
            const half2 h1 = __float22half2_rn(make_float2(r.y * inv, r.w * inv));
            uint32_t u0, u1;
            memcpy(&u0, &h0, sizeof(uint32_t));
            memcpy(&u1, &h1, sizeof(uint32_t));
            const int64_t b16 = int64_t(t) * (n_embd >> 4) + int64_t(blockIdx.x) * 2 + sub;
            reinterpret_cast<uint2 *>(yh_out)[b16 * 4 + g4] = make_uint2(u0, u1);
            if (g4 == 0) {
                yds_out[b16] = make_float2(amax16, sum16);
            }
        }
    } else if constexpr (WRITE_Q8) {
        __syncthreads();
        if (tid < BN * 32) {
            const int t = tid >> 5;
            const int l = tid & 31;
            const float val = s_mixed[t][l];
            float amax = fabsf(val);
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));

            const float  d = amax / 127.0f;
            const int8_t q = (amax == 0.0f) ? 0 : (int8_t) roundf(val / d);

            int qsum = (int) q;
            qsum += __shfl_xor_sync(0xffffffffu, qsum, 1);
            qsum += __shfl_xor_sync(0xffffffffu, qsum, 2);
            qsum += __shfl_xor_sync(0xffffffffu, qsum, 4);
            qsum += __shfl_xor_sync(0xffffffffu, qsum, 8);
            qsum += __shfl_xor_sync(0xffffffffu, qsum, 16);

            block_q8_1 * out_blk = y_q8 + int64_t(t) * (n_embd >> 5) + blockIdx.x;
            out_blk->qs[l] = q;
            if (l == 0) {
                out_blk->ds = make_half2(d, d * qsum);
            }
        }
    }
#else
    GGML_UNUSED_VARS(W, lo_f32, xn, dst, y_q8, yh_out, yds_out, n_embd, scale);
#endif
}

template <int BN, bool HAS_LO_Q8, bool WRITE_Q8>
__launch_bounds__(512, 2)
static __global__ void q8_0_hc_up_pre_q8_1(
        const super_q8_0_x4 * __restrict__ W,
        const block_q8_1    * __restrict__ lo_q8,
        const float         * __restrict__ lo_f32,
        const float         * __restrict__ xn,
        float               * __restrict__ dst,
        block_q8_1          * __restrict__ y_q8,
        const int                          n_embd,
        const float                        scale) {
    const int tid       = threadIdx.x;
    const int warp      = tid >> 5;
    const int lane      = tid & 31;
    const int half_warp = lane >> 4;        // 0..1 (2 output i0 per warp)
    const int t16       = lane & 15;        // 0..15 (16 uint2 = 128B = 1 super_q8_0_x4)
    const int blk       = t16 >> 2;         // 0..3
    const int g         = t16 & 3;          // 0..3 (8 bytes = 2 int32)
    const int i0_local  = warp * 2 + half_warp;
    const int i0        = blockIdx.x * 32 + i0_local;

    __shared__ block_q8_1 s_lo[BN * 8];
    const block_q8_1 * lo_src = lo_q8;
    if constexpr (!HAS_LO_Q8) {
        for (int b = warp; b < BN * 8; b += 16) {
            const float val = lo_f32[b * 32 + lane];
            float amax = fabsf(val);
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
            const float  d = amax / 127.0f;
            const int8_t q = (amax == 0.0f) ? 0 : (int8_t) roundf(val / d);
            int qsum = (int) q;
            qsum += __shfl_xor_sync(0xffffffffu, qsum, 1);
            qsum += __shfl_xor_sync(0xffffffffu, qsum, 2);
            qsum += __shfl_xor_sync(0xffffffffu, qsum, 4);
            qsum += __shfl_xor_sync(0xffffffffu, qsum, 8);
            qsum += __shfl_xor_sync(0xffffffffu, qsum, 16);
            s_lo[b].qs[lane] = q;
            if (lane == 0) {
                s_lo[b].ds = make_half2(d, d * qsum);
            }
        }
        __syncthreads();
        lo_src = s_lo;
    }

    float mixed_acc[BN];
    #pragma unroll
    for (int t = 0; t < BN; ++t) {
        mixed_acc[t] = 0.0f;
    }

    #pragma unroll (BN <= 2 ? 4 : 1)
    for (int ih = 0; ih < 4; ++ih) {
        const int64_t row = int64_t(ih) * n_embd + i0;
        const super_q8_0_x4 * sp0 = W + row * 2;
        const super_q8_0_x4 * sp1 = sp0 + 1;

        const uint2 w0 = __ldg(reinterpret_cast<const uint2 *>(sp0->qs) + t16);
        const uint2 w1 = __ldg(reinterpret_cast<const uint2 *>(sp1->qs) + t16);
        const float dw0 = (g == 0) ? __half2float(__ldg(&sp0->d[blk])) : 0.0f;
        const float dw1 = (g == 0) ? __half2float(__ldg(&sp1->d[blk])) : 0.0f;

        #pragma unroll
        for (int t = 0; t < BN; ++t) {
            // When HAS_LO_Q8 is true, lo_q8 comes from ctx.q8_1_cache where each row is padded
            // to MATRIX_ROW_PADDING (512 elems = 16 block_q8_1), while local s_lo packs 8 blocks/token.
            constexpr int LO_ROW_BLOCKS = HAS_LO_Q8 ? (MATRIX_ROW_PADDING / QK8_1) : 8;
            const block_q8_1 * yb0 = lo_src + t * LO_ROW_BLOCKS + blk;
            const block_q8_1 * yb1 = lo_src + t * LO_ROW_BLOCKS + 4 + blk;
            const int * yq0_ptr = reinterpret_cast<const int *>(yb0->qs);
            const int * yq1_ptr = reinterpret_cast<const int *>(yb1->qs);
            const int yq0a = HAS_LO_Q8 ? __ldg(&yq0_ptr[g * 2 + 0]) : yq0_ptr[g * 2 + 0];
            const int yq0b = HAS_LO_Q8 ? __ldg(&yq0_ptr[g * 2 + 1]) : yq0_ptr[g * 2 + 1];
            const int yq1a = HAS_LO_Q8 ? __ldg(&yq1_ptr[g * 2 + 0]) : yq1_ptr[g * 2 + 0];
            const int yq1b = HAS_LO_Q8 ? __ldg(&yq1_ptr[g * 2 + 1]) : yq1_ptr[g * 2 + 1];

            int isum0 = ggml_cuda_dp4a((int) w0.x, yq0a, 0);
            isum0     = ggml_cuda_dp4a((int) w0.y, yq0b, isum0);
            isum0    += __shfl_xor_sync(0xffffffffu, isum0, 2);
            isum0    += __shfl_xor_sync(0xffffffffu, isum0, 1);

            int isum1 = ggml_cuda_dp4a((int) w1.x, yq1a, 0);
            isum1     = ggml_cuda_dp4a((int) w1.y, yq1b, isum1);
            isum1    += __shfl_xor_sync(0xffffffffu, isum1, 2);
            isum1    += __shfl_xor_sync(0xffffffffu, isum1, 1);

            float gate_v = 0.0f;
            if (g == 0) {
                const float dy0 = __low2float(HAS_LO_Q8 ? __ldg(&yb0->ds) : yb0->ds);
                const float dy1 = __low2float(HAS_LO_Q8 ? __ldg(&yb1->ds) : yb1->ds);
                gate_v = (float) isum0 * (dw0 * dy0) + (float) isum1 * (dw1 * dy1);
            }
            gate_v += __shfl_xor_sync(0xffffffffu, gate_v, 8);
            gate_v += __shfl_xor_sync(0xffffffffu, gate_v, 4);

            if (t16 == 0) {
                const float xv = __ldg(&xn[int64_t(t) * (4 * n_embd) + row]);
                const float wv = hc_sigmoid_ftz_sm60(gate_v);
                mixed_acc[t] += xv * wv;
            }
        }
    }

    __shared__ float s_mixed[BN][32];
    if (t16 == 0) {
        #pragma unroll
        for (int t = 0; t < BN; ++t) {
            const float mv = scale * mixed_acc[t];
            dst[int64_t(t) * n_embd + i0] = mv;
            if constexpr (WRITE_Q8) {
                s_mixed[t][i0_local] = mv;
            }
        }
    }

    if constexpr (WRITE_Q8) {
        __syncthreads();
        if (tid < BN * 32) {
            const int t = tid >> 5;
            const int l = tid & 31;
            const float val = s_mixed[t][l];
            float amax = fabsf(val);
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));

            const float  d = amax / 127.0f;
            const int8_t q = (amax == 0.0f) ? 0 : (int8_t) roundf(val / d);

            int qsum = (int) q;
            qsum += __shfl_xor_sync(0xffffffffu, qsum, 1);
            qsum += __shfl_xor_sync(0xffffffffu, qsum, 2);
            qsum += __shfl_xor_sync(0xffffffffu, qsum, 4);
            qsum += __shfl_xor_sync(0xffffffffu, qsum, 8);
            qsum += __shfl_xor_sync(0xffffffffu, qsum, 16);

            block_q8_1 * out_blk = y_q8 + int64_t(t) * (n_embd >> 5) + blockIdx.x;
            out_blk->qs[l] = q;
            if (l == 0) {
                out_blk->ds = make_half2(d, d * qsum);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Fused GDN norm_gated: RMS_NORM(ne0=128) * ssm_norm * (SILU|SIGMOID)(gate)
// (+ optional FP4, Q8_1, Q8_0_H2, or Y16 pack).
// 1 warp (32 lanes x float4) = 1 head of 128 floats, 0 SMEM, STACK:0.
// ---------------------------------------------------------------------------
template <int ACT_MODE, int PACK_MODE>
__launch_bounds__(128, 8)
static __global__ void gdn_norm_gated_pack_f32(
        const float * __restrict__ x,
        const float * __restrict__ w,
        const float * __restrict__ gate,
        float       * __restrict__ dst,
        void        * __restrict__ pack_q,
        void        * __restrict__ pack_d,
        const int                  n_heads_total,
        const int                  n_heads_per_tok,
        const int64_t              gate_tok_stride4,
        const float                eps) {
    const int h    = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (h >= n_heads_total) {
        return;
    }

    const int64_t idx4 = int64_t(h) * 32 + lane;
    const int tok = h / n_heads_per_tok;
    const int ih  = h - tok * n_heads_per_tok;
    const int64_t gidx4 = int64_t(tok) * gate_tok_stride4 + int64_t(ih) * 32 + lane;
    const float4 xv = reinterpret_cast<const float4 *>(x)[idx4];
    const float4 wv = reinterpret_cast<const float4 *>(w)[lane];
    const float4 gv = reinterpret_cast<const float4 *>(gate)[gidx4];

    float ss = xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
    ss += __shfl_xor_sync(0xffffffffu, ss, 16);
    ss += __shfl_xor_sync(0xffffffffu, ss, 8);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    const float scale = rsqrtf(ss * (1.0f / 128.0f) + eps);

    auto act = [](float v) -> float {
        if constexpr (ACT_MODE == 1) {
            return ggml_cuda_op_silu_single(v);
        } else {
            return 1.0f / (1.0f + expf(-v));
        }
    };
    const float4 r = make_float4(
        scale * xv.x * wv.x * act(gv.x),
        scale * xv.y * wv.y * act(gv.y),
        scale * xv.z * wv.z * act(gv.z),
        scale * xv.w * wv.w * act(gv.w));
    reinterpret_cast<float4 *>(dst)[idx4] = r;

    if constexpr (PACK_MODE == 1) {
#if NV130
        const int g = lane & 3;
        float amax = fmaxf(fmaxf(fabsf(r.x), fabsf(r.y)), fmaxf(fabsf(r.z), fabsf(r.w)));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        const float inv_y = (amax > 0.0f) ? (8192.0f / amax) : 0.0f;
        half2 hh[2];
        hh[0] = __float22half2_rn(make_float2(r.x * inv_y, r.z * inv_y));
        hh[1] = __float22half2_rn(make_float2(r.y * inv_y, r.w * inv_y));
        const int64_t sub = int64_t(h) * 8 + (lane >> 2);
        const int slot = (g == 1) ? 2 : ((g == 2) ? 1 : g);
        reinterpret_cast<uint2 *>(pack_q)[sub * 4 + slot] = *reinterpret_cast<const uint2 *>(hh);
        if (g == 0) {
            reinterpret_cast<float *>(pack_d)[sub] = amax * 2.0f;
        }
#else
        GGML_UNUSED_VARS(pack_q, pack_d);
#endif
    } else if constexpr (PACK_MODE == 2) {
        const int g = lane & 7;
        float amax = fmaxf(fmaxf(fabsf(r.x), fabsf(r.y)), fmaxf(fabsf(r.z), fabsf(r.w)));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        const float  d  = amax / 127.0f;
        const int8_t q0 = (amax == 0.0f) ? 0 : (int8_t) roundf(r.x / d);
        const int8_t q1 = (amax == 0.0f) ? 0 : (int8_t) roundf(r.y / d);
        const int8_t q2 = (amax == 0.0f) ? 0 : (int8_t) roundf(r.z / d);
        const int8_t q3 = (amax == 0.0f) ? 0 : (int8_t) roundf(r.w / d);
        int sum = (int) q0 + (int) q1 + (int) q2 + (int) q3;
        sum += __shfl_xor_sync(0xffffffffu, sum, 1);
        sum += __shfl_xor_sync(0xffffffffu, sum, 2);
        sum += __shfl_xor_sync(0xffffffffu, sum, 4);
        const uint32_t q4 =
            ((uint32_t) (uint8_t) q0) |
            (((uint32_t) (uint8_t) q1) << 8) |
            (((uint32_t) (uint8_t) q2) << 16) |
            (((uint32_t) (uint8_t) q3) << 24);
        block_q8_1 * y_q8 = reinterpret_cast<block_q8_1 *>(pack_q);
        const int64_t ib  = int64_t(h) * 4 + (lane >> 3);
        reinterpret_cast<uint32_t *>(y_q8[ib].qs)[g] = q4;
        if (g == 0) {
            y_q8[ib].ds = make_half2(d, d * sum);
        }
    } else if constexpr (PACK_MODE == 3 || PACK_MODE == 4) {
#if NV130
        const int g = lane & 3;
        const int64_t sub = int64_t(h) * 8 + (lane >> 2);
        float amax = fmaxf(fmaxf(fabsf(r.x), fabsf(r.y)), fmaxf(fabsf(r.z), fabsf(r.w)));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        float sum16 = (r.x + r.y) + (r.z + r.w);
        sum16 += __shfl_xor_sync(0xffffffffu, sum16, 1);
        sum16 += __shfl_xor_sync(0xffffffffu, sum16, 2);
        const float inv = (PACK_MODE == 3)
            ? ((amax > 0.0f) ? (2048.0f / amax) : 0.0f)
            : ((amax > 1e-30f) ? __fdividef(32768.0f, amax) : 0.0f);
        const half2 h0 = __float22half2_rn(make_float2(r.x * inv, r.z * inv));
        const half2 h1 = __float22half2_rn(make_float2(r.y * inv, r.w * inv));
        uint32_t u0, u1;
        memcpy(&u0, &h0, sizeof(uint32_t));
        memcpy(&u1, &h1, sizeof(uint32_t));
        reinterpret_cast<uint2 *>(pack_q)[sub * 4 + g] = make_uint2(u0, u1);
        if (g == 0) {
            reinterpret_cast<float2 *>(pack_d)[sub] = (PACK_MODE == 3)
                ? make_float2(amax * 2048.0f, -128.0f * sum16)
                : make_float2(amax, sum16);
        }
#else
        GGML_UNUSED_VARS(pack_q, pack_d);
#endif
    }
}

int ggml_cuda_try_gdn_norm_gated_pack(ggml_backend_cuda_context & ctx,
                                      const ggml_cgraph *         cgraph,
                                      int                         i) {
    if (!nv_opt_norm()) {
        return 0;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!nv_is_130(cc)) {
        return 0;
    }
    if (i + 3 >= cgraph->n_nodes) {
        return 0;
    }
    int n_views = 0;
    while (n_views < 3 && i + 2 + n_views < cgraph->n_nodes &&
           (cgraph->nodes[i + 2 + n_views]->op == GGML_OP_VIEW ||
            cgraph->nodes[i + 2 + n_views]->op == GGML_OP_RESHAPE)) {
        ++n_views;
    }
    const int un_idx  = i + 2 + n_views;
    const int out_idx = i + 3 + n_views;
    if (out_idx >= cgraph->n_nodes) {
        return 0;
    }
    int sub_idxs[7];
    ggml_op sub_ops[7];
    int sub_n = 0;
    sub_idxs[sub_n] = i;     sub_ops[sub_n++] = GGML_OP_RMS_NORM;
    sub_idxs[sub_n] = i + 1; sub_ops[sub_n++] = GGML_OP_MUL;
    for (int v = 0; v < n_views; ++v) {
        const ggml_tensor * vt = cgraph->nodes[i + 2 + v];
        // Include views rooted inside this subgraph; exclude external views (e.g. z_2d = VIEW(z))
        // because ggml_can_fuse_subgraph_ext rejects views whose view_src lies outside the subgraph.
        if (vt->view_src == cgraph->nodes[i] || vt->view_src == cgraph->nodes[i + 1]) {
            sub_idxs[sub_n] = i + 2 + v;
            sub_ops[sub_n++] = vt->op;
        }
    }
    sub_idxs[sub_n] = un_idx;  sub_ops[sub_n++] = GGML_OP_UNARY;
    sub_idxs[sub_n] = out_idx; sub_ops[sub_n++] = GGML_OP_MUL;
    if (!ggml_can_fuse_subgraph_ext(cgraph, sub_idxs, sub_n, sub_ops, &out_idx, 1)) {
        return 0;
    }
    const ggml_tensor * un = cgraph->nodes[un_idx];
    const int n_skip = 3 + n_views;
    const ggml_tensor * rms  = cgraph->nodes[i];
    const ggml_tensor * mulw = cgraph->nodes[i + 1];
    const ggml_tensor * out  = cgraph->nodes[out_idx];

    const ggml_unary_op uop = ggml_get_unary_op(un);
    int act_mode = 0;
    if (uop == GGML_UNARY_OP_SILU) {
        act_mode = 1;
    } else if (uop == GGML_UNARY_OP_SIGMOID) {
        act_mode = 2;
    } else {
        return 0;
    }

    const ggml_tensor * x    = rms->src[0];
    const ggml_tensor * w    = (mulw->src[0] == rms) ? mulw->src[1] : (mulw->src[1] == rms ? mulw->src[0] : nullptr);
    const ggml_tensor * gate = un->src[0];
    if (w == nullptr || !((out->src[0] == mulw && out->src[1] == un) || (out->src[1] == mulw && out->src[0] == un))) {
        return 0;
    }
    if (x->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || gate->type != GGML_TYPE_F32 || out->type != GGML_TYPE_F32) {
        return 0;
    }
    const bool gate_contig = ggml_is_contiguous(gate);
    const bool gate_strided = !gate_contig && ggml_is_contiguous_2(gate) && gate->ne[3] == 1 && ((gate->nb[2] & 15) == 0);
    if (x->ne[0] != 128 || w->ne[0] != 128 || ggml_nelements(w) != 128 ||
            !ggml_are_same_shape(x, gate) || !ggml_are_same_shape(x, out) ||
            !ggml_is_contiguous(x) || !ggml_is_contiguous(w) || (!gate_contig && !gate_strided) || !ggml_is_contiguous(out)) {
        return 0;
    }
    if ((((uintptr_t) x->data | (uintptr_t) w->data | (uintptr_t) gate->data | (uintptr_t) out->data) & 15) != 0) {
        return 0;
    }
    if (hc_span_overlaps(out, w) ||
            (out->data != x->data && hc_span_overlaps(out, x)) ||
            (gate_strided ? hc_span_overlaps(out, gate) : (out->data != gate->data && hc_span_overlaps(out, gate)))) {
        return 0;
    }

    const int64_t total_elems     = ggml_nelements(out);
    const int64_t n_heads_total   = total_elems / 128;
    const int     n_heads_per_tok = (int) x->ne[1];
    const int64_t gate_tok_str4   = (gate->ne[2] > 1) ? (int64_t) (gate->nb[2] >> 4) : (int64_t) n_heads_per_tok * 32;

    // Look ahead for a downstream NVFP4, Q8_0_H2, Y16, or Q8_1 MMVQ consumer of out (e.g. ssm_out).
    const ggml_tensor * consumer_src1 = nullptr;
    int pack_mode = 0;
    const bool can_fp4   = nv_is_130(cc) && nv_opt_fp4() && ctx.fp4_yq_scratch != nullptr && ctx.curr_stream_no == 0 &&
                           (size_t) (total_elems >> 4) <= ggml_backend_cuda_context::FP4_SCRATCH_MAX_SUB;
    const bool can_ypack = nv_is_130(cc) && nv_opt_q() && ctx.curr_stream_no == 0;
    const bool can_q8    = nv_opt_q() && ctx.q8_1_cache_buf != nullptr && ctx.curr_stream_no == 0 &&
                           (size_t) (total_elems / QK8_1) * sizeof(block_q8_1) <= ctx.Q8_1_CACHE_SLOT_BYTES;
    if (can_fp4 || can_ypack || can_q8) {
        const uintptr_t out_lo = (uintptr_t) out->data;
        const uintptr_t out_hi = out_lo + ggml_nbytes(out);
        const int scan_end = (out_idx + 9 < cgraph->n_nodes) ? (out_idx + 9) : cgraph->n_nodes;
        for (int k = out_idx + 1; k < scan_end; ++k) {
            const ggml_tensor * cand = cgraph->nodes[k];
            if (cand->op == GGML_OP_MUL_MAT) {
                const ggml_type wt = cand->src[0]->type;
                const ggml_tensor * s1 = cand->src[1];
                if (s1->type == GGML_TYPE_F32 && s1->data == out->data && ggml_is_contiguous(s1) &&
                        ggml_nelements(s1) == total_elems && s1->ne[2] == 1 && s1->ne[3] == 1) {
                    if (can_fp4 && wt == GGML_TYPE_NVFP4 && s1->ne[1] <= 8 && (s1->ne[0] & 15) == 0) {
                        consumer_src1 = s1;
                        pack_mode = 1;
                        break;
                    }
                    if (can_ypack && wt == GGML_TYPE_Q8_0 && s1->ne[1] <= 8 && (s1->ne[0] & 15) == 0) {
                        consumer_src1 = s1;
                        pack_mode = 3;
                        break;
                    }
                    if (can_ypack && (wt == GGML_TYPE_Q4_K || wt == GGML_TYPE_Q5_K || wt == GGML_TYPE_Q6_K ||
                                      wt == GGML_TYPE_Q4_0 || wt == GGML_TYPE_Q5_0) &&
                            s1->ne[1] <= 8 && (s1->ne[0] & 15) == 0) {
                        consumer_src1 = s1;
                        pack_mode = 4;
                        break;
                    }
                    if (can_q8 && ggml_is_quantized(wt) &&
                            !(nv_is_130(cc) && (wt == GGML_TYPE_NVFP4 || wt == GGML_TYPE_MXFP4 || wt == GGML_TYPE_FQ4_256)) &&
                            s1->ne[1] <= nv_thresh::q_mmvq_max_batch && (s1->ne[0] % MATRIX_ROW_PADDING) == 0) {
                        consumer_src1 = s1;
                        pack_mode = 2;
                        break;
                    }
                }
            }
            if (cand->op != GGML_OP_NONE && cand->op != GGML_OP_RESHAPE && cand->op != GGML_OP_VIEW &&
                    cand->op != GGML_OP_PERMUTE && cand->op != GGML_OP_TRANSPOSE && cand->data != nullptr) {
                const uintptr_t clo = (uintptr_t) cand->data;
                const uintptr_t chi = clo + ggml_nbytes(cand);
                if (clo < out_hi && out_lo < chi) {
                    break;
                }
            }
        }
    }

    ctx.q8_1_cache_invalidate_tensor(out);
    ctx.y_pack_cache_invalidate_tensor(out);

    void * pack_q = nullptr;
    void * pack_d = nullptr;
    int lru = -1;
    if (pack_mode == 1) {
        pack_q = ctx.fp4_yq_scratch;
        pack_d = ctx.fp4_yd_scratch;
    } else if (pack_mode == 2) {
        for (int s = 0; s < ctx.Q8_1_CACHE_SLOTS; ++s) {
            const auto & slot = ctx.q8_1_cache[s];
            if (lru < 0 || slot.src_data == nullptr ||
                    (ctx.q8_1_cache[lru].src_data != nullptr && slot.tick < ctx.q8_1_cache[lru].tick)) {
                lru = s;
            }
        }
        pack_q = ctx.q8_1_cache_buf + (size_t) lru * ctx.Q8_1_CACHE_SLOT_BYTES;
    } else if (pack_mode == 3 || pack_mode == 4) {
        const int64_t ne10   = consumer_src1->ne[0];
        const int64_t n_rows = consumer_src1->ne[1];
        const size_t  n_b16  = (size_t) (ne10 >> 4);
        const size_t  yh_sz  = (pack_mode == 4)
            ? ((size_t) n_rows * n_b16 * 2 * sizeof(uint4))
            : ((size_t) n_rows * (size_t) (ne10 >> 1) * sizeof(half2));
        const size_t  yds_sz = (size_t) n_rows * n_b16 * sizeof(float2);
        const auto    pfmt   = (pack_mode == 4)
            ? ggml_backend_cuda_context::Y_PACK_FMT_Y16
            : ggml_backend_cuda_context::Y_PACK_FMT_Q8_0_H2;
        float2 * yds_ptr = nullptr;
        if (ctx.y_pack_cache_reserve(out, consumer_src1->data, pfmt,
                ne10, n_rows, consumer_src1->ne[1], consumer_src1->nb[1], 0,
                yh_sz, yds_sz, lru, pack_q, yds_ptr)) {
            pack_d = yds_ptr;
        } else {
            pack_mode = 0;
        }
    }

    float eps = 0.0f;
    memcpy(&eps, rms->op_params, sizeof(float));
    const dim3 grid((unsigned int) ((n_heads_total + 3) / 4), 1, 1);

    auto launch = [&](auto am_tag, auto pm_tag) {
        constexpr int AM = decltype(am_tag)::value;
        constexpr int PM = decltype(pm_tag)::value;
        gdn_norm_gated_pack_f32<AM, PM><<<grid, 128, 0, ctx.stream()>>>(
            (const float *) x->data, (const float *) w->data, (const float *) gate->data,
            (float *) out->data, pack_q, pack_d,
            (int) n_heads_total, n_heads_per_tok, gate_tok_str4, eps);
    };
    auto dispatch_pm = [&](auto am_tag) {
        if      (pack_mode == 1) launch(am_tag, std::integral_constant<int, 1>{});
        else if (pack_mode == 2) launch(am_tag, std::integral_constant<int, 2>{});
        else if (pack_mode == 3) launch(am_tag, std::integral_constant<int, 3>{});
        else if (pack_mode == 4) launch(am_tag, std::integral_constant<int, 4>{});
        else                     launch(am_tag, std::integral_constant<int, 0>{});
    };
    if (act_mode == 1) dispatch_pm(std::integral_constant<int, 1>{});
    else               dispatch_pm(std::integral_constant<int, 2>{});

    if (pack_mode == 1) {
        ctx.fp4_packed_node = consumer_src1;
        ctx.fp4_packed_data = consumer_src1->data;
        ctx.fp4_packed_col_scaled = false;
    } else if (pack_mode == 2) {
        auto & slot     = ctx.q8_1_cache[lru];
        slot.src_data   = consumer_src1->data;
        slot.src_nbytes = ggml_nbytes(out);
        slot.src_type   = GGML_TYPE_F32;
        slot.ne10       = consumer_src1->ne[0];
        slot.n_rows     = consumer_src1->ne[1] * consumer_src1->ne[2] * consumer_src1->ne[3];
        slot.tick       = ++ctx.q8_1_cache_tick;
    }
    return n_skip;
}

// ---------------------------------------------------------------------------
// Fused strided CONT(3D view) + UNARY(SIGMOID) + MUL (+ optional pack).
// Eliminates standalone cpy_scalar on interleaved [q|gate] attention gating.
// Y_FMT: -1 = F32 only, 0 = Q8_1, 1 = Y16, 2 = Q8_0_H2, 4 = NVFP4 scratch.
// ---------------------------------------------------------------------------
template <int Y_FMT>
__launch_bounds__(256, 4)
static __global__ void act_strided_gate_f32(
        const float * __restrict__ gate_base,
        const float * __restrict__ cur,
        float       * __restrict__ dst,
        void        * __restrict__ pack_q,
        void        * __restrict__ pack_d,
        const int                  ncols,
        const int                  hd4_shift,
        const int                  hd4_mask,
        const int64_t              gate_nb1_4,
        const int64_t              gate_nb2_4) {
    const int col4   = blockIdx.x * blockDim.x + threadIdx.x;
    const int row    = blockIdx.y;
    const int ncols4 = ncols >> 2;
    if (col4 >= ncols4) {
        return;
    }

    const int h = col4 >> hd4_shift;
    const int c = col4 & hd4_mask;
    const float4 gv = reinterpret_cast<const float4 *>(gate_base)[int64_t(row) * gate_nb2_4 + int64_t(h) * gate_nb1_4 + c];
    const float4 mv = reinterpret_cast<const float4 *>(cur + int64_t(row) * ncols)[col4];
    const float4 r = make_float4(
        nv_act_q8_sigmoid(gv.x) * mv.x,
        nv_act_q8_sigmoid(gv.y) * mv.y,
        nv_act_q8_sigmoid(gv.z) * mv.z,
        nv_act_q8_sigmoid(gv.w) * mv.w);
    reinterpret_cast<float4 *>(dst + int64_t(row) * ncols)[col4] = r;

    if constexpr (Y_FMT == 0) {
        const int lane_g = col4 & 7;
        const int ib     = row * (ncols4 >> 3) + (col4 >> 3);
        float amax = fmaxf(fmaxf(fabsf(r.x), fabsf(r.y)), fmaxf(fabsf(r.z), fabsf(r.w)));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        const float d = amax / 127.0f;
        const int8_t q0 = (amax == 0.0f) ? 0 : (int8_t) roundf(r.x / d);
        const int8_t q1 = (amax == 0.0f) ? 0 : (int8_t) roundf(r.y / d);
        const int8_t q2 = (amax == 0.0f) ? 0 : (int8_t) roundf(r.z / d);
        const int8_t q3 = (amax == 0.0f) ? 0 : (int8_t) roundf(r.w / d);
        int sum = (int) q0 + (int) q1 + (int) q2 + (int) q3;
        sum += __shfl_xor_sync(0xffffffffu, sum, 1);
        sum += __shfl_xor_sync(0xffffffffu, sum, 2);
        sum += __shfl_xor_sync(0xffffffffu, sum, 4);
        const uint32_t q4 =
            ((uint32_t) (uint8_t) q0) |
            (((uint32_t) (uint8_t) q1) << 8) |
            (((uint32_t) (uint8_t) q2) << 16) |
            (((uint32_t) (uint8_t) q3) << 24);
        block_q8_1 * y_q8 = reinterpret_cast<block_q8_1 *>(pack_q);
        reinterpret_cast<uint32_t *>(y_q8[ib].qs)[lane_g] = q4;
        if (lane_g == 0) {
            y_q8[ib].ds = make_half2(d, d * sum);
        }
    } else if constexpr (Y_FMT == 1 || Y_FMT == 2) {
#if NV130
        const int g4  = col4 & 3;
        const int b16 = row * (ncols4 >> 2) + (col4 >> 2);
        float amax16 = fmaxf(fmaxf(fabsf(r.x), fabsf(r.y)), fmaxf(fabsf(r.z), fabsf(r.w)));
        amax16 = fmaxf(amax16, __shfl_xor_sync(0xffffffffu, amax16, 1));
        amax16 = fmaxf(amax16, __shfl_xor_sync(0xffffffffu, amax16, 2));
        float sum16 = (r.x + r.y) + (r.z + r.w);
        sum16 += __shfl_xor_sync(0xffffffffu, sum16, 1);
        sum16 += __shfl_xor_sync(0xffffffffu, sum16, 2);
        const float inv = (Y_FMT == 2)
            ? ((amax16 > 0.0f) ? (2048.0f / amax16) : 0.0f)
            : ((amax16 > 1e-30f) ? __fdividef(32768.0f, amax16) : 0.0f);
        const half2 h0 = __float22half2_rn(make_float2(r.x * inv, r.z * inv));
        const half2 h1 = __float22half2_rn(make_float2(r.y * inv, r.w * inv));
        uint32_t u0, u1;
        memcpy(&u0, &h0, sizeof(uint32_t));
        memcpy(&u1, &h1, sizeof(uint32_t));
        reinterpret_cast<uint2 *>(pack_q)[int64_t(b16) * 4 + g4] = make_uint2(u0, u1);
        if (g4 == 0) {
            reinterpret_cast<float2 *>(pack_d)[b16] = (Y_FMT == 2)
                ? make_float2(amax16 * 2048.0f, -128.0f * sum16)
                : make_float2(amax16, sum16);
        }
#else
        GGML_UNUSED_VARS(pack_q, pack_d);
#endif
    } else if constexpr (Y_FMT == 4) {
#if NV130
        const int g4  = col4 & 3;
        const int b16 = row * (ncols4 >> 2) + (col4 >> 2);
        float amax16 = fmaxf(fmaxf(fabsf(r.x), fabsf(r.y)), fmaxf(fabsf(r.z), fabsf(r.w)));
        amax16 = fmaxf(amax16, __shfl_xor_sync(0xffffffffu, amax16, 1));
        amax16 = fmaxf(amax16, __shfl_xor_sync(0xffffffffu, amax16, 2));
        const float inv_y = (amax16 > 0.0f) ? (8192.0f / amax16) : 0.0f;
        half2 hh[2];
        hh[0] = __float22half2_rn(make_float2(r.x * inv_y, r.z * inv_y));
        hh[1] = __float22half2_rn(make_float2(r.y * inv_y, r.w * inv_y));
        const int slot = (g4 == 1) ? 2 : ((g4 == 2) ? 1 : g4);
        reinterpret_cast<uint2 *>(pack_q)[int64_t(b16) * 4 + slot] = *reinterpret_cast<const uint2 *>(hh);
        if (g4 == 0) {
            reinterpret_cast<float *>(pack_d)[b16] = amax16 * 2.0f;
        }
#else
        GGML_UNUSED_VARS(pack_q, pack_d);
#endif
    }
}

int ggml_cuda_try_cont_unary_mul_fused_q8_1(ggml_backend_cuda_context & ctx,
                                            const ggml_cgraph *         cgraph,
                                            int                         i) {
    if (!nv_opt_norm()) {
        return 0;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!nv_is_130(cc)) {
        return 0;
    }
    if (i + 2 >= cgraph->n_nodes) {
        return 0;
    }
    static const ggml_op ops3[3] = { GGML_OP_CONT, GGML_OP_UNARY, GGML_OP_MUL };
    const int out_idx = i + 2;
    if (!ggml_can_fuse_subgraph(cgraph, i, 3, ops3, &out_idx, 1)) {
        return 0;
    }
    const ggml_tensor * cont_node  = cgraph->nodes[i];
    const ggml_tensor * unary_node = cgraph->nodes[i + 1];
    const ggml_tensor * mul_node   = cgraph->nodes[i + 2];
    if (ggml_get_unary_op(unary_node) != GGML_UNARY_OP_SIGMOID || unary_node->src[0] != cont_node) {
        return 0;
    }
    const ggml_tensor * view = cont_node->src[0];
    const ggml_tensor * cur  = (mul_node->src[0] == unary_node) ? mul_node->src[1]
                             : ((mul_node->src[1] == unary_node) ? mul_node->src[0] : nullptr);
    if (view == nullptr || cur == nullptr) {
        return 0;
    }
    if (view->type != GGML_TYPE_F32 || cur->type != GGML_TYPE_F32 || mul_node->type != GGML_TYPE_F32) {
        return 0;
    }
    if (view->nb[0] != sizeof(float) || view->ne[3] != 1 ||
            (view->ne[0] & 3) != 0 || (view->nb[1] & 15) != 0 || (view->nb[2] & 15) != 0) {
        return 0;
    }
    const int64_t hd4 = view->ne[0] >> 2;
    if (hd4 <= 0 || (hd4 & (hd4 - 1)) != 0) {
        return 0;
    }
    const int64_t ncols = view->ne[0] * view->ne[1];
    const int64_t nrows = view->ne[2];
    if (cont_node->ne[0] != ncols || cont_node->ne[1] != nrows || cont_node->ne[2] != 1 || cont_node->ne[3] != 1 ||
            !ggml_are_same_shape(cont_node, cur) || !ggml_are_same_shape(cont_node, mul_node) ||
            !ggml_is_contiguous(cur) || !ggml_is_contiguous(mul_node)) {
        return 0;
    }
    if ((ncols & 31) != 0 || (((uintptr_t) view->data | (uintptr_t) cur->data | (uintptr_t) mul_node->data) & 15) != 0) {
        return 0;
    }
    // Alias check: mul_node must not overlap strided view span; cur may alias mul_node only identically.
    const uintptr_t out_lo  = (uintptr_t) mul_node->data;
    const uintptr_t out_hi  = out_lo + ggml_nbytes(mul_node);
    const uintptr_t view_lo = (uintptr_t) view->data;
    const size_t    view_span = (nrows > 0 && view->ne[1] > 0)
        ? ((size_t) (nrows - 1) * view->nb[2] + (size_t) (view->ne[1] - 1) * view->nb[1] + (size_t) view->ne[0] * sizeof(float))
        : 0;
    if (view_lo < out_hi && out_lo < view_lo + view_span) {
        return 0;
    }
    if (mul_node->data != cur->data && hc_span_overlaps(mul_node, cur)) {
        return 0;
    }

    const int64_t total_elems = ncols * nrows;
    const ggml_tensor * consumer_src1 = nullptr;
    int y_fmt = -1;
    const bool can_fp4   = nv_is_130(cc) && nv_opt_fp4() && ctx.fp4_yq_scratch != nullptr && ctx.curr_stream_no == 0 &&
                           (size_t) (total_elems >> 4) <= ggml_backend_cuda_context::FP4_SCRATCH_MAX_SUB;
    const bool can_ypack = nv_is_130(cc) && nv_opt_q() && ctx.curr_stream_no == 0;
    const bool can_q8    = nv_opt_q() && ctx.q8_1_cache_buf != nullptr && ctx.curr_stream_no == 0 &&
                           (size_t) (total_elems / QK8_1) * sizeof(block_q8_1) <= ctx.Q8_1_CACHE_SLOT_BYTES;
    if (can_fp4 || can_ypack || can_q8) {
        const int scan_end = (out_idx + 9 < cgraph->n_nodes) ? (out_idx + 9) : cgraph->n_nodes;
        for (int k = out_idx + 1; k < scan_end; ++k) {
            const ggml_tensor * cand = cgraph->nodes[k];
            if (cand->op == GGML_OP_MUL_MAT) {
                const ggml_type wt = cand->src[0]->type;
                const ggml_tensor * s1 = cand->src[1];
                if (s1->type == GGML_TYPE_F32 && s1->data == mul_node->data && ggml_is_contiguous(s1) &&
                        s1->ne[0] == ncols && s1->ne[1] == nrows && s1->ne[2] == 1 && s1->ne[3] == 1) {
                    if (can_fp4 && wt == GGML_TYPE_NVFP4 && nrows <= 8) {
                        consumer_src1 = s1;
                        y_fmt = 4;
                        break;
                    }
                    if (can_ypack && wt == GGML_TYPE_Q8_0 && nrows <= 8) {
                        consumer_src1 = s1;
                        y_fmt = 2;
                        break;
                    }
                    if (can_ypack && (wt == GGML_TYPE_Q4_K || wt == GGML_TYPE_Q5_K || wt == GGML_TYPE_Q6_K ||
                                      wt == GGML_TYPE_Q4_0 || wt == GGML_TYPE_Q5_0) && nrows <= 8) {
                        consumer_src1 = s1;
                        y_fmt = 1;
                        break;
                    }
                    if (can_q8 && ggml_is_quantized(wt) &&
                            !(nv_is_130(cc) && (wt == GGML_TYPE_NVFP4 || wt == GGML_TYPE_MXFP4 || wt == GGML_TYPE_FQ4_256)) &&
                            nrows <= nv_thresh::q_mmvq_max_batch && (ncols % MATRIX_ROW_PADDING) == 0) {
                        consumer_src1 = s1;
                        y_fmt = 0;
                        break;
                    }
                }
            }
            if (cand->op != GGML_OP_NONE && cand->op != GGML_OP_RESHAPE && cand->op != GGML_OP_VIEW &&
                    cand->op != GGML_OP_PERMUTE && cand->op != GGML_OP_TRANSPOSE && cand->data != nullptr) {
                const uintptr_t clo = (uintptr_t) cand->data;
                const uintptr_t chi = clo + ggml_nbytes(cand);
                if (clo < out_hi && out_lo < chi) {
                    break;
                }
            }
        }
    }

    ctx.q8_1_cache_invalidate_tensor(mul_node);
    ctx.y_pack_cache_invalidate_tensor(mul_node);

    void * pack_q = nullptr;
    void * pack_d = nullptr;
    int lru = -1;
    if (y_fmt == 4) {
        pack_q = ctx.fp4_yq_scratch;
        pack_d = ctx.fp4_yd_scratch;
    } else if (y_fmt == 0) {
        for (int s = 0; s < ctx.Q8_1_CACHE_SLOTS; ++s) {
            const auto & slot = ctx.q8_1_cache[s];
            if (lru < 0 || slot.src_data == nullptr ||
                    (ctx.q8_1_cache[lru].src_data != nullptr && slot.tick < ctx.q8_1_cache[lru].tick)) {
                lru = s;
            }
        }
        pack_q = ctx.q8_1_cache_buf + (size_t) lru * ctx.Q8_1_CACHE_SLOT_BYTES;
    } else if (y_fmt == 1 || y_fmt == 2) {
        const size_t n_b16  = (size_t) (ncols >> 4);
        const size_t yh_sz  = (y_fmt == 1)
            ? ((size_t) nrows * n_b16 * 2 * sizeof(uint4))
            : ((size_t) nrows * (size_t) (ncols >> 1) * sizeof(half2));
        const size_t yds_sz = (size_t) nrows * n_b16 * sizeof(float2);
        const auto   pfmt   = (y_fmt == 1)
            ? ggml_backend_cuda_context::Y_PACK_FMT_Y16
            : ggml_backend_cuda_context::Y_PACK_FMT_Q8_0_H2;
        float2 * yds_ptr = nullptr;
        if (ctx.y_pack_cache_reserve(mul_node, consumer_src1->data, pfmt,
                ncols, nrows, consumer_src1->ne[1], consumer_src1->nb[1], 0,
                yh_sz, yds_sz, lru, pack_q, yds_ptr)) {
            pack_d = yds_ptr;
        } else {
            y_fmt = -1;
        }
    }

    int hd4_shift = 0;
    while ((int64_t(1) << hd4_shift) < hd4) {
        ++hd4_shift;
    }
    const int     hd4_mask   = (int) (hd4 - 1);
    const int64_t gate_nb1_4 = (int64_t) (view->nb[1] >> 4);
    const int64_t gate_nb2_4 = (int64_t) (view->nb[2] >> 4);
    const int     ncols4     = (int) (ncols >> 2);
    const int     tpb        = (ncols4 <= 128) ? 128 : 256;
    const dim3    grid((unsigned int) ((ncols4 + tpb - 1) / tpb), (unsigned int) nrows, 1);

    auto launch = [&](auto fmt_tag) {
        constexpr int YF = decltype(fmt_tag)::value;
        act_strided_gate_f32<YF><<<grid, tpb, 0, ctx.stream()>>>(
            (const float *) view->data, (const float *) cur->data, (float *) mul_node->data,
            pack_q, pack_d, (int) ncols, hd4_shift, hd4_mask, gate_nb1_4, gate_nb2_4);
    };
    if      (y_fmt == 0) launch(std::integral_constant<int, 0>{});
    else if (y_fmt == 1) launch(std::integral_constant<int, 1>{});
    else if (y_fmt == 2) launch(std::integral_constant<int, 2>{});
    else if (y_fmt == 4) launch(std::integral_constant<int, 4>{});
    else                 launch(std::integral_constant<int, -1>{});

    if (y_fmt == 4) {
        ctx.fp4_packed_node = consumer_src1;
        ctx.fp4_packed_data = consumer_src1->data;
        ctx.fp4_packed_col_scaled = false;
    } else if (y_fmt == 0) {
        auto & slot     = ctx.q8_1_cache[lru];
        slot.src_data   = consumer_src1->data;
        slot.src_nbytes = ggml_nbytes(mul_node);
        slot.src_type   = GGML_TYPE_F32;
        slot.ne10       = ncols;
        slot.n_rows     = nrows;
        slot.tick       = ++ctx.q8_1_cache_tick;
    }
    return 2;
}

// ---------------------------------------------------------------------------
// Fused QSA kpool repooling:
// GET_ROWS(kpool=4, dim=128) -> mean -> SCALE -> RMS_NORM -> MUL(w) -> ROPE -> SET_ROWS
// 1 CTA (64 threads = 2 warps) per pooled entry: thread tid owns RoPE pair (ix0, ix1).
// ---------------------------------------------------------------------------
struct nv_kpool_mrope_sections {
    int v[4];
};

static __device__ __forceinline__ int nv_kpool_mrope_pos_idx(
        const int iw, const int channel, const int nchannels,
        const nv_kpool_mrope_sections sections, const bool is_imrope) {
    const int sect_dims = sections.v[0] + sections.v[1] + sections.v[2] + sections.v[3];
    const int sec_w     = sections.v[1] + sections.v[0];
    const int sector    = (iw / 2) % sect_dims;
    if (is_imrope) {
        if (sector % 3 == 1 && sector < 3 * sections.v[1]) {
            return channel + nchannels * 1;
        } else if (sector % 3 == 2 && sector < 3 * sections.v[2]) {
            return channel + nchannels * 2;
        } else if (sector % 3 == 0 && sector < 3 * sections.v[0]) {
            return channel;
        } else {
            return channel + nchannels * 3;
        }
    } else {
        if (sector < sections.v[0]) {
            return channel;
        } else if (sector < sec_w) {
            return channel + nchannels * 1;
        } else if (sector < sec_w + sections.v[2]) {
            return channel + nchannels * 2;
        } else {
            return channel + nchannels * 3;
        }
    }
}

template <typename SrcT, typename DstT>
__launch_bounds__(64, 4)
static __global__ void kpool_repool_rope_set_rows_f32(
        const SrcT * __restrict__ raw_k,
        const int32_t * __restrict__ pool_flat,
        const float * __restrict__ norm_w,
        const int32_t * __restrict__ pos,
        const float * __restrict__ freq_factors,
        const int64_t * __restrict__ row_indices,
        DstT * __restrict__ dst_pooled,
        const int64_t raw_s01,
        const int64_t dst_s01,
        const int     n_new,
        const float   scale_val,
        const float   eps,
        const int     n_dims,
        const float   freq_scale,
        const float   ext_factor,
        const float   attn_factor,
        const float   corr_lo,
        const float   corr_hi,
        const float   theta_scale,
        const nv_kpool_mrope_sections sections,
        const bool    is_neox,
        const bool    is_mrope,
        const bool    is_imrope) {
    const int b   = blockIdx.x;
    const int tid = threadIdx.x; // 0..63
    if (b >= n_new) {
        return;
    }

    const int i0 = 2 * tid;
    int ix0, ix1;
    if ((is_neox || is_mrope) && i0 < n_dims) {
        ix0 = tid;
        ix1 = tid + (n_dims >> 1);
    } else {
        ix0 = i0;
        ix1 = i0 + 1;
    }

    float s0 = 0.0f;
    float s1 = 0.0f;
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int64_t ridx = (int64_t) pool_flat[b * 4 + m];
        const SrcT * row_p = raw_k + ridx * raw_s01;
        if constexpr (std::is_same_v<SrcT, half>) {
            s0 += __half2float(row_p[ix0]);
            s1 += __half2float(row_p[ix1]);
        } else {
            s0 += row_p[ix0];
            s1 += row_p[ix1];
        }
    }
    const float v0 = s0 * scale_val;
    const float v1 = s1 * scale_val;

    float ss = v0 * v0 + v1 * v1;
    ss += __shfl_xor_sync(0xffffffffu, ss, 16);
    ss += __shfl_xor_sync(0xffffffffu, ss, 8);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);

    __shared__ float s_wsum[2];
    if ((tid & 31) == 0) {
        s_wsum[tid >> 5] = ss;
    }
    __syncthreads();
    const float total_ss = s_wsum[0] + s_wsum[1];
    const float rscale   = rsqrtf(total_ss * (1.0f / 128.0f) + eps);

    const float x0 = rscale * v0 * norm_w[ix0];
    const float x1 = rscale * v1 * norm_w[ix1];

    float o0 = x0;
    float o1 = x1;
    if (i0 < n_dims) {
        const int pos_idx = is_mrope ? nv_kpool_mrope_pos_idx(i0, b, n_new, sections, is_imrope) : b;
        const float ff = (freq_factors != nullptr) ? freq_factors[tid] : 1.0f;
        const float theta_extrap = ((float) pos[pos_idx] * powf(theta_scale, (float) tid)) / ff;
        float theta_interp = freq_scale * theta_extrap;
        float theta = theta_interp;
        float mscale = attn_factor;
        if (ext_factor != 0.0f) {
            const float y = ((float) tid - corr_lo) / fmaxf(0.001f, corr_hi - corr_lo);
            const float ramp_mix = (1.0f - fminf(1.0f, fmaxf(0.0f, y))) * ext_factor;
            theta = theta_interp * (1.0f - ramp_mix) + theta_extrap * ramp_mix;
            mscale *= 1.0f + 0.1f * logf(1.0f / freq_scale);
        }
        const float cos_t = cosf(theta) * mscale;
        const float sin_t = sinf(theta) * mscale;
        o0 = x0 * cos_t - x1 * sin_t;
        o1 = x0 * sin_t + x1 * cos_t;
    }

    DstT * dst_row = dst_pooled + row_indices[b] * dst_s01;
    if constexpr (std::is_same_v<DstT, uint8_t>) {
        dst_row[ix0] = ggml_cuda_fp32_to_f8_e4m3(o0);
        dst_row[ix1] = ggml_cuda_fp32_to_f8_e4m3(o1);
    } else if constexpr (std::is_same_v<DstT, half>) {
        dst_row[ix0] = __float2half(o0);
        dst_row[ix1] = __float2half(o1);
    } else {
        dst_row[ix0] = o0;
        dst_row[ix1] = o1;
    }
}

static bool nv_opt_kpool_fuse() {
    return nv_opt_norm();
}

int ggml_cuda_try_kpool_repool_fused(ggml_backend_cuda_context & ctx,
                                     const ggml_cgraph *         cgraph,
                                     int                         i) {
    if (!nv_opt_norm() || !nv_opt_kpool_fuse()) {
        return 0;
    }
    if (i + 15 >= cgraph->n_nodes) {
        return 0;
    }

    static const ggml_op ops16[16] = {
        GGML_OP_GET_ROWS, GGML_OP_RESHAPE,
        GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_ADD,
        GGML_OP_VIEW, GGML_OP_ADD, GGML_OP_VIEW, GGML_OP_ADD,
        GGML_OP_SCALE, GGML_OP_RMS_NORM, GGML_OP_MUL,
        GGML_OP_RESHAPE, GGML_OP_ROPE, GGML_OP_RESHAPE, GGML_OP_SET_ROWS
    };
    static const ggml_op ops17[17] = {
        GGML_OP_GET_ROWS, GGML_OP_RESHAPE,
        GGML_OP_VIEW, GGML_OP_CONT, GGML_OP_VIEW, GGML_OP_ADD,
        GGML_OP_VIEW, GGML_OP_ADD, GGML_OP_VIEW, GGML_OP_ADD,
        GGML_OP_SCALE, GGML_OP_RMS_NORM, GGML_OP_MUL,
        GGML_OP_RESHAPE, GGML_OP_ROPE, GGML_OP_RESHAPE, GGML_OP_SET_ROWS
    };

    bool has_cont = false;
    int out_idx = i + 15;
    if (ggml_can_fuse_subgraph(cgraph, i, 16, ops16, &out_idx, 1)) {
        has_cont = false;
    } else if (i + 16 < cgraph->n_nodes) {
        out_idx = i + 16;
        if (!ggml_can_fuse_subgraph(cgraph, i, 17, ops17, &out_idx, 1)) {
            return 0;
        }
        has_cont = true;
    } else {
        return 0;
    }

    const int d = has_cont ? 1 : 0;
    const ggml_tensor * get_rows = cgraph->nodes[i + 0];
    const ggml_tensor * reshape1 = cgraph->nodes[i + 1];
    const ggml_tensor * slice0   = cgraph->nodes[i + 2];
    const ggml_tensor * p0       = has_cont ? cgraph->nodes[i + 3] : slice0;
    const ggml_tensor * slice1   = cgraph->nodes[i + 3 + d];
    const ggml_tensor * add1     = cgraph->nodes[i + 4 + d];
    const ggml_tensor * slice2   = cgraph->nodes[i + 5 + d];
    const ggml_tensor * add2     = cgraph->nodes[i + 6 + d];
    const ggml_tensor * slice3   = cgraph->nodes[i + 7 + d];
    const ggml_tensor * add3     = cgraph->nodes[i + 8 + d];
    const ggml_tensor * scale_n  = cgraph->nodes[i + 9 + d];
    const ggml_tensor * rms_n    = cgraph->nodes[i + 10 + d];
    const ggml_tensor * mul_n    = cgraph->nodes[i + 11 + d];
    const ggml_tensor * reshape2 = cgraph->nodes[i + 12 + d];
    const ggml_tensor * rope_n   = cgraph->nodes[i + 13 + d];
    const ggml_tensor * reshape3 = cgraph->nodes[i + 14 + d];
    const ggml_tensor * set_rows = cgraph->nodes[i + 15 + d];

    const ggml_tensor * raw_k     = get_rows->src[0];
    const ggml_tensor * pool_flat = get_rows->src[1];
    if (raw_k == nullptr || pool_flat == nullptr) {
        return 0;
    }
    if ((raw_k->type != GGML_TYPE_F16 && raw_k->type != GGML_TYPE_F32) ||
            raw_k->ne[0] != 128 || raw_k->ne[2] != 1 || raw_k->ne[3] != 1 ||
            raw_k->nb[0] != ggml_type_size(raw_k->type)) {
        return 0;
    }
    if (pool_flat->type != GGML_TYPE_I32 || !ggml_is_contiguous(pool_flat) ||
            pool_flat->ne[1] != 1 || pool_flat->ne[2] != 1 || pool_flat->ne[3] != 1 ||
            (pool_flat->ne[0] & 3) != 0 || pool_flat->ne[0] <= 0) {
        return 0;
    }
    const int64_t n_new = pool_flat->ne[0] >> 2;
    if (reshape1->src[0] != get_rows || reshape1->ne[0] != 128 || reshape1->ne[1] != 4 ||
            reshape1->ne[2] != n_new || reshape1->ne[3] != 1) {
        return 0;
    }
    const ggml_tensor * slices[4] = { slice0, slice1, slice2, slice3 };
    for (int m = 0; m < 4; ++m) {
        if (slices[m]->src[0] != reshape1 || slices[m]->ne[0] != 128 || slices[m]->ne[1] != n_new ||
                slices[m]->ne[2] != 1 || slices[m]->ne[3] != 1 || slices[m]->nb[1] != reshape1->nb[2] ||
                (uintptr_t) slices[m]->data != (uintptr_t) reshape1->data + (size_t) m * reshape1->nb[1]) {
            return 0;
        }
    }
    if (has_cont && p0->src[0] != slice0) {
        return 0;
    }
    auto is_pair = [](const ggml_tensor * n, const ggml_tensor * a, const ggml_tensor * b) {
        return (n->src[0] == a && n->src[1] == b) || (n->src[0] == b && n->src[1] == a);
    };
    if (!is_pair(add1, p0, slice1) || !is_pair(add2, add1, slice2) || !is_pair(add3, add2, slice3)) {
        return 0;
    }
    if (scale_n->src[0] != add3) {
        return 0;
    }
    float scale_val = 0.0f;
    float scale_bias = 0.0f;
    memcpy(&scale_val,  scale_n->op_params, sizeof(float));
    memcpy(&scale_bias, (const float *) scale_n->op_params + 1, sizeof(float));
    if (scale_bias != 0.0f) {
        return 0;
    }
    if (rms_n->src[0] != scale_n) {
        return 0;
    }
    const ggml_tensor * norm_w = (mul_n->src[0] == rms_n) ? mul_n->src[1]
                               : ((mul_n->src[1] == rms_n) ? mul_n->src[0] : nullptr);
    if (norm_w == nullptr || norm_w->type != GGML_TYPE_F32 || !ggml_is_contiguous(norm_w) ||
            norm_w->ne[0] != 128 || ggml_nelements(norm_w) != 128) {
        return 0;
    }
    if (reshape2->src[0] != mul_n || reshape2->ne[0] != 128 || reshape2->ne[1] != 1 ||
            reshape2->ne[2] != n_new || reshape2->ne[3] != 1) {
        return 0;
    }
    if (rope_n->src[0] != reshape2 || rope_n->src[1] == nullptr ||
            rope_n->src[1]->type != GGML_TYPE_I32 || !ggml_is_contiguous(rope_n->src[1])) {
        return 0;
    }
    if (rope_n->src[2] != nullptr && (rope_n->src[2]->type != GGML_TYPE_F32 || !ggml_is_contiguous(rope_n->src[2]))) {
        return 0;
    }
    const int n_dims     = ((const int32_t *) rope_n->op_params)[1];
    const int mode       = ((const int32_t *) rope_n->op_params)[2];
    const int n_ctx_orig = ((const int32_t *) rope_n->op_params)[4];
    if (n_dims <= 0 || n_dims > 128 || (n_dims & 1) != 0) {
        return 0;
    }
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX &&
            mode != GGML_ROPE_TYPE_MROPE && mode != GGML_ROPE_TYPE_IMROPE) {
        return 0;
    }
    if (reshape3->src[0] != rope_n || reshape3->ne[0] != 128 || reshape3->ne[1] != n_new ||
            reshape3->ne[2] != 1 || reshape3->ne[3] != 1) {
        return 0;
    }
    if (set_rows->src[0] != reshape3 || set_rows->src[1] == nullptr ||
            set_rows->src[1]->type != GGML_TYPE_I64 || !ggml_is_contiguous(set_rows->src[1]) ||
            set_rows->src[1]->ne[0] != n_new || set_rows->ne[0] != 128 ||
            set_rows->nb[0] != ggml_type_size(set_rows->type)) {
        return 0;
    }
    if (set_rows->type != GGML_TYPE_F16 && set_rows->type != GGML_TYPE_F8_E4M3 && set_rows->type != GGML_TYPE_F32) {
        return 0;
    }
    if (raw_k->data == set_rows->data) {
        return 0;
    }

    float eps = 0.0f;
    memcpy(&eps, rms_n->op_params, sizeof(float));

    float freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow;
    nv_kpool_mrope_sections sections;
    memcpy(&freq_base,   (const int32_t *) rope_n->op_params +  5, sizeof(float));
    memcpy(&freq_scale,  (const int32_t *) rope_n->op_params +  6, sizeof(float));
    memcpy(&ext_factor,  (const int32_t *) rope_n->op_params +  7, sizeof(float));
    memcpy(&attn_factor, (const int32_t *) rope_n->op_params +  8, sizeof(float));
    memcpy(&beta_fast,   (const int32_t *) rope_n->op_params +  9, sizeof(float));
    memcpy(&beta_slow,   (const int32_t *) rope_n->op_params + 10, sizeof(float));
    memcpy(&sections.v,  (const int32_t *) rope_n->op_params + 11, sizeof(int) * 4);

    float corr_dims[2];
    ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, ggml_rope_get_truncate(rope_n), corr_dims);
    const float theta_scale = powf(freq_base, -2.0f / (float) n_dims);
    const bool  is_neox     = (mode & GGML_ROPE_TYPE_NEOX) != 0;
    const bool  is_mrope    = (mode & GGML_ROPE_TYPE_MROPE) != 0;
    const bool  is_imrope   = (mode == GGML_ROPE_TYPE_IMROPE);

    const int64_t raw_s01 = (int64_t) (raw_k->nb[1] / ggml_type_size(raw_k->type));
    const int64_t dst_s01 = (int64_t) (set_rows->nb[1] / ggml_type_size(set_rows->type));
    const int32_t * pool_flat_d = (const int32_t *) pool_flat->data;
    const float   * norm_w_d    = (const float *) norm_w->data;
    const int32_t * pos_d       = (const int32_t *) rope_n->src[1]->data;
    const float   * ff_d        = rope_n->src[2] ? (const float *) rope_n->src[2]->data : nullptr;
    const int64_t * rep_d       = (const int64_t *) set_rows->src[1]->data;

    const dim3 grid((unsigned int) n_new, 1, 1);
    auto launch = [&](auto src_tag, auto dst_tag) {
        using SrcT = decltype(src_tag);
        using DstT = decltype(dst_tag);
        kpool_repool_rope_set_rows_f32<SrcT, DstT><<<grid, 64, 0, ctx.stream()>>>(
            (const SrcT *) raw_k->data, pool_flat_d, norm_w_d, pos_d, ff_d, rep_d,
            (DstT *) set_rows->data, raw_s01, dst_s01, (int) n_new,
            scale_val, eps, n_dims, freq_scale, ext_factor, attn_factor,
            corr_dims[0], corr_dims[1], theta_scale, sections,
            is_neox, is_mrope, is_imrope);
    };
    auto dispatch_dst = [&](auto src_tag) {
        if      (set_rows->type == GGML_TYPE_F8_E4M3) launch(src_tag, uint8_t{});
        else if (set_rows->type == GGML_TYPE_F16)     launch(src_tag, half{});
        else                                          launch(src_tag, float{});
    };
    if (raw_k->type == GGML_TYPE_F16) dispatch_dst(half{});
    else                              dispatch_dst(float{});

    return out_idx - i;
}

int ggml_cuda_try_hc_up_pre_q8_1(ggml_backend_cuda_context & ctx,
                                 const ggml_cgraph *         cgraph,
                                 int                         i,
                                 const half *                pre_xn_f16,
                                 bool                        dry_run) {
    if (!hc_fuse_enabled()) {
        return 0;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!nv_is_130(cc)) {
        return 0;
    }

    const ggml_tensor * mm = cgraph->nodes[i];
    if (mm->op != GGML_OP_MUL_MAT || mm->type != GGML_TYPE_F32 ||
            mm->src[1]->type != GGML_TYPE_F32) {
        return 0;
    }
    const bool is_f16 = (mm->src[0]->type == GGML_TYPE_F16);
    const bool is_q8  = (mm->src[0]->type == GGML_TYPE_Q8_0);
    if (!(is_q8 || (is_f16 && nv_is_130(cc)))) {
        return 0;
    }
    const ggml_tensor * w_up = mm->src[0];
    const ggml_tensor * lo   = mm->src[1];
    const int64_t nt = lo->ne[1];
    const int64_t max_nt = nv_is_130(cc) ? 4 : 5;
    const bool is_prefill_nt = nv_is_130(cc) && (nt >= 256 && nt <= 65535);
    const int64_t want_k = is_f16 ? 320 : 256;
    if (w_up->ne[0] != want_k || w_up->ne[2] != 1 || w_up->ne[3] != 1 ||
            lo->ne[0] != want_k || (!is_prefill_nt && (nt < 1 || nt > max_nt)) || lo->ne[2] != 1 || lo->ne[3] != 1 ||
            !ggml_is_contiguous(w_up) || !ggml_is_contiguous(lo) || !ggml_is_contiguous(mm)) {
        return 0;
    }

    // Scan forward past at most 4 view/reshape no-op nodes to find DSV4_HC_PRE.
    int pre_idx = -1;
    const int max_look = (i + 5 < cgraph->n_nodes) ? (i + 5) : (cgraph->n_nodes - 1);
    for (int k = i + 1; k <= max_look; ++k) {
        const ggml_op op = cgraph->nodes[k]->op;
        if (op == GGML_OP_DSV4_HC_PRE) {
            pre_idx = k;
            break;
        }
        if (op != GGML_OP_RESHAPE && op != GGML_OP_VIEW && op != GGML_OP_NONE) {
            return 0;
        }
    }
    if (pre_idx < 0) {
        return 0;
    }

    const ggml_tensor * pre = cgraph->nodes[pre_idx];
    if (ggml_get_op_params_i32(pre, 1) == 0) {
        return 0; // gated == true required
    }
    const ggml_tensor * xn_3d   = pre->src[0];
    const ggml_tensor * gate_3d = pre->src[1];
    if (xn_3d->type != GGML_TYPE_F32 || gate_3d->type != GGML_TYPE_F32 || pre->type != GGML_TYPE_F32) {
        return 0;
    }
    if (!ggml_is_contiguous(xn_3d) || !ggml_is_contiguous(gate_3d) || !ggml_is_contiguous(pre)) {
        return 0;
    }
    const int64_t n_embd = xn_3d->ne[0];
    const int64_t hc     = xn_3d->ne[1];
    if (hc != 4 || xn_3d->ne[2] != nt || xn_3d->ne[3] != 1 ||
            (n_embd % QK8_1) != 0 || n_embd * hc != w_up->ne[1] ||
            gate_3d->ne[0] != n_embd || gate_3d->ne[1] != hc || gate_3d->ne[2] != nt || gate_3d->ne[3] != 1 ||
            pre->ne[0] != n_embd || pre->ne[1] != nt || pre->ne[2] != 1 || pre->ne[3] != 1) {
        return 0;
    }
    if (gate_3d != mm && (gate_3d->view_src != mm || gate_3d->data != mm->data)) {
        return 0;
    }

    // Build subgraph indices excluding external views (e.g. RESHAPE(xn) whose view_src is outside).
    int sub_idxs[6];
    ggml_op sub_ops[6];
    int sub_n = 0;
    sub_idxs[sub_n] = i;
    sub_ops[sub_n]  = GGML_OP_MUL_MAT;
    ++sub_n;
    for (int k = i + 1; k < pre_idx; ++k) {
        const ggml_tensor * mid = cgraph->nodes[k];
        if (mid->view_src == mm) {
            sub_idxs[sub_n] = k;
            sub_ops[sub_n]  = mid->op;
            ++sub_n;
        }
    }
    sub_idxs[sub_n] = pre_idx;
    sub_ops[sub_n]  = GGML_OP_DSV4_HC_PRE;
    ++sub_n;

    if (!ggml_can_fuse_subgraph_ext(cgraph, sub_idxs, sub_n, sub_ops, &pre_idx, 1)) {
        return 0;
    }

    // Memory overlap checks: pre output must not overlap lo, xn_3d, or w_up.
    if (hc_span_overlaps(pre, lo) || hc_span_overlaps(pre, xn_3d) || hc_span_overlaps(pre, w_up)) {
        return 0;
    }

    if (is_prefill_nt) {
        if (!ggml_cuda_is_aligned(xn_3d, 16) || !ggml_cuda_is_aligned(pre, 16) ||
                (is_f16 && (!ggml_cuda_is_aligned(w_up, 16) || (w_up->nb[1] % 16) != 0))) {
            return 0;
        }
        if (dry_run) {
            return pre_idx - i;
        }
        cudaStream_t stream = ctx.stream();
        const half * lo_f16 = nullptr;
        ggml_cuda_pool_alloc<half> lo_f16_alloc(ctx.pool());
        if (ctx.curr_stream_no == 0 && ctx.fp4_x_f16_buf != nullptr &&
                ctx.fp4_x_f16_src_data == lo->data &&
                ctx.fp4_x_f16_nc == (int) nt && ctx.fp4_x_f16_k == (int) want_k && ctx.fp4_x_f16_lds == (int) want_k) {
            lo_f16 = ctx.fp4_x_f16_buf;
        } else {
            lo_f16_alloc.alloc((size_t) want_k * (size_t) nt);
            ggml_get_to_fp16_cuda(GGML_TYPE_F32)(lo->data, lo_f16_alloc.get(), want_k * nt, stream);
            lo_f16 = lo_f16_alloc.get();
        }

        const int64_t m_up = n_embd * 4;
        const half * w_up_f16 = nullptr;
        ggml_cuda_pool_alloc<half> w_up_alloc(ctx.pool());
        if (is_f16) {
            w_up_f16 = (const half *) w_up->data;
        } else {
            w_up_alloc.alloc((size_t) m_up * (size_t) want_k);
            if (ggml_cuda_is_padded_weight(w_up)) {
                const int64_t n_sup_total = (m_up * want_k) >> 7;
                dequantize_super4_q8_0_f16_sm60<<<(unsigned int) ((n_sup_total + 3) / 4), 128, 0, stream>>>(
                    reinterpret_cast<const super_q8_0_x4 *>(w_up->data), w_up_alloc.get(), n_sup_total);
            } else {
                ggml_get_to_fp16_cuda(GGML_TYPE_Q8_0)(w_up->data, w_up_alloc.get(), m_up * want_k, stream);
            }
            w_up_f16 = w_up_alloc.get();
        }

        ggml_cuda_pool_alloc<half> gate_f16(ctx.pool(), (size_t) m_up * (size_t) nt);
        nv_run_cublas_hgemm_f16_sm60(ctx, w_up_f16, lo_f16, gate_f16.get(), (int) m_up, (int) nt, (int) want_k, (int) want_k, (int) want_k, (int) m_up);

        half * pre_f16_out = nullptr;
        if (ctx.curr_stream_no == 0 && (size_t) n_embd * (size_t) nt * sizeof(half) <= ggml_backend_cuda_context::FP4_X_F16_CACHE_MAX_BYTES) {
            const uintptr_t out_lo = reinterpret_cast<uintptr_t>(pre->data);
            const uintptr_t out_hi = out_lo + ggml_nbytes(pre);
            const int scan_end = (pre_idx + 16 < cgraph->n_nodes) ? (pre_idx + 16) : cgraph->n_nodes;
            for (int k = pre_idx + 1; k < scan_end; ++k) {
                const ggml_tensor * cand = cgraph->nodes[k];
                if (cand->op == GGML_OP_MUL_MAT) {
                    const ggml_tensor * s1 = cand->src[1];
                    if (s1->type == GGML_TYPE_F32 && s1->data == pre->data && ggml_is_contiguous(s1) &&
                            s1->ne[0] == n_embd && s1->ne[1] == nt && s1->ne[2] == 1 && s1->ne[3] == 1) {
                        pre_f16_out = ctx.fp4_x_f16_cache_reserve(s1->data, ggml_nbytes(pre), (int) nt, (int) n_embd, (int) n_embd);
                        break;
                    }
                }
                if (cand->op != GGML_OP_NONE && cand->op != GGML_OP_RESHAPE && cand->op != GGML_OP_VIEW &&
                        cand->op != GGML_OP_PERMUTE && cand->op != GGML_OP_TRANSPOSE && cand->data != nullptr) {
                    const uintptr_t clo = reinterpret_cast<uintptr_t>(cand->data);
                    const uintptr_t chi = clo + ggml_nbytes(cand);
                    if (clo < out_hi && out_lo < chi) {
                        break;
                    }
                }
            }
        }

        const float pre_scale = ggml_get_op_params_f32(pre, 0);
        const int ncols4 = (int) (n_embd >> 2);
        const dim3 grid_pre((unsigned int) ((ncols4 + 255) / 256), (unsigned int) nt, 1);
        const bool xn_is_f16 = (pre_xn_f16 != nullptr);
        const void * xn_ptr  = xn_is_f16 ? (const void *) pre_xn_f16 : xn_3d->data;
        if (pre_f16_out != nullptr) {
            if (xn_is_f16) {
                dsv4_hc_pre_f16w_vec4_sm60<true, true><<<grid_pre, 256, 0, stream>>>(
                    xn_ptr, gate_f16.get(), (float *) pre->data, pre_f16_out, (int) n_embd, pre_scale);
            } else {
                dsv4_hc_pre_f16w_vec4_sm60<true, false><<<grid_pre, 256, 0, stream>>>(
                    xn_ptr, gate_f16.get(), (float *) pre->data, pre_f16_out, (int) n_embd, pre_scale);
            }
        } else {
            if (xn_is_f16) {
                dsv4_hc_pre_f16w_vec4_sm60<false, true><<<grid_pre, 256, 0, stream>>>(
                    xn_ptr, gate_f16.get(), (float *) pre->data, nullptr, (int) n_embd, pre_scale);
            } else {
                dsv4_hc_pre_f16w_vec4_sm60<false, false><<<grid_pre, 256, 0, stream>>>(
                    xn_ptr, gate_f16.get(), (float *) pre->data, nullptr, (int) n_embd, pre_scale);
            }
        }
        return pre_idx - i;
    }

    bool x_padded = false;
    const void * w_ptr = nullptr;
    if (is_q8) {
        w_ptr = ggml_cuda_get_padded_weight(w_up, ctx.stream(), &x_padded);
        if (!x_padded) {
            return 0;
        }
    } else {
        w_ptr = w_up->data;
    }

    // Check if lo is already quantized in ctx.q8_1_cache.
    const block_q8_1 * lo_q8 = nullptr;
    int lo_slot = -1;
    if (is_q8 && !nv_is_130(cc) && ctx.q8_1_cache_buf != nullptr && ctx.curr_stream_no == 0) {
        for (int s = 0; s < ctx.Q8_1_CACHE_SLOTS; ++s) {
            const auto & slot = ctx.q8_1_cache[s];
            if (slot.src_data == lo->data && slot.src_type == GGML_TYPE_F32 &&
                    slot.ne10 == 256 && slot.n_rows == nt) {
                lo_slot = s;
                lo_q8 = reinterpret_cast<const block_q8_1 *>(ctx.q8_1_cache_buf + (size_t) s * ctx.Q8_1_CACHE_SLOT_BYTES);
                break;
            }
        }
    }

    // Look ahead for quantized MMVQ, NV130 y16/q8_0_h2, and/or NVFP4 consumers of pre (mixed [n_embd, nt]).
    const ggml_tensor * consumer_src1 = nullptr;
    const ggml_tensor * ypack_consumer = nullptr;
    const ggml_tensor * ypack_y16_extra = nullptr;
    ggml_backend_cuda_context::y_pack_fmt ypack_fmt = ggml_backend_cuda_context::Y_PACK_FMT_NONE;
    bool need_fp4_pack = false;
    bool consumer_needs_q8 = false;
    const int64_t total_elems = n_embd * nt;
    const size_t nbytes_q8_1 = (size_t) total_elems * sizeof(block_q8_1) / QK8_1;
    const bool can_q8  = nv_opt_q() && ctx.q8_1_cache_buf != nullptr && ctx.curr_stream_no == 0 &&
                         (n_embd % MATRIX_ROW_PADDING) == 0 && nbytes_q8_1 <= ctx.Q8_1_CACHE_SLOT_BYTES;
    const bool can_y16 = (is_f16 || is_q8) && nv_is_130(cc) && nv_opt_q() && ctx.y_pack_cache_buf != nullptr &&
                         ctx.curr_stream_no == 0 && (n_embd % 256) == 0 &&
                         (((size_t) nt * (n_embd >> 4) * 2 * sizeof(uint4) + 15) & ~size_t(15)) +
                             (size_t) nt * (n_embd >> 4) * sizeof(float2) <= ctx.Y_PACK_CACHE_SLOT_BYTES;
    const bool can_h2  = is_q8 && nv_is_130(cc) && nv_opt_q() && ctx.y_pack_cache_buf != nullptr &&
                         ctx.curr_stream_no == 0 && (n_embd % 32) == 0 &&
                         (((size_t) nt * (n_embd >> 1) * sizeof(half2) + 15) & ~size_t(15)) +
                             (size_t) nt * (n_embd >> 4) * sizeof(float2) <= ctx.Y_PACK_CACHE_SLOT_BYTES;
    const bool can_fp4 = nv_is_130(cc) && nv_opt_fp4() && ctx.fp4_yq_scratch != nullptr &&
                         ctx.curr_stream_no == 0 &&
                         (size_t) (nt * (n_embd >> 4)) <= ggml_backend_cuda_context::FP4_SCRATCH_MAX_SUB;
    if (can_q8 || can_y16 || can_h2 || can_fp4) {
        const uintptr_t out_lo = reinterpret_cast<uintptr_t>(pre->data);
        const uintptr_t out_hi = out_lo + ggml_nbytes(pre);
        const int scan_end = (pre_idx + 64 < cgraph->n_nodes) ? (pre_idx + 64) : cgraph->n_nodes;
        for (int k = pre_idx + 1; k < scan_end; ++k) {
            const ggml_tensor * cand = cgraph->nodes[k];
            if (cand->op == GGML_OP_MUL_MAT || cand->op == GGML_OP_MUL_MAT_ID) {
                const ggml_type wt = cand->src[0]->type;
                const ggml_tensor * s1 = cand->src[1];
                if (s1->type == GGML_TYPE_F32 && s1->data == pre->data && ggml_is_contiguous(s1) &&
                        ggml_nelements(s1) == total_elems && s1->ne[0] == n_embd) {
                    if (can_fp4 && wt == GGML_TYPE_NVFP4) {
                        need_fp4_pack = true;
                    } else if ((can_q8 || can_y16 || can_h2) && ggml_is_quantized(wt) &&
                            !(nv_is_130(cc) && (wt == GGML_TYPE_NVFP4 || wt == GGML_TYPE_MXFP4 || wt == GGML_TYPE_FQ4_256)) &&
                            (s1->ne[0] % MATRIX_ROW_PADDING) == 0) {
                        const int64_t batch = (cand->op == GGML_OP_MUL_MAT_ID) ? cand->ne[2] : s1->ne[1];
                        bool sm60_bypasses_q8 = false;
                        if (nv_is_130(cc) && nv_opt_q()) {
                            if ((wt == GGML_TYPE_Q4_K || wt == GGML_TYPE_Q5_K || wt == GGML_TYPE_Q6_K) && (s1->ne[0] % 256) == 0) {
                                sm60_bypasses_q8 = true;
                                if (can_y16 && batch <= 8 &&
                                        (cand->op == GGML_OP_MUL_MAT ? (s1->ne[2] == 1 && s1->ne[3] == 1) : (cand->ne[3] == 1 && s1->ne[3] == 1))) {
                                    if (is_f16 && ypack_consumer == nullptr) {
                                        ypack_consumer = s1;
                                        ypack_fmt = ggml_backend_cuda_context::Y_PACK_FMT_Y16;
                                    } else if (is_q8 && ypack_y16_extra == nullptr) {
                                        ypack_y16_extra = s1;
                                    }
                                }
                            } else if (wt == GGML_TYPE_IQ4_XS && cand->op == GGML_OP_MUL_MAT_ID && batch <= 8 &&
                                    (s1->ne[0] % 256) == 0 && k + 2 < cgraph->n_nodes &&
                                    cgraph->nodes[k + 1]->op == GGML_OP_MUL_MAT_ID &&
                                    cgraph->nodes[k + 1]->src[0]->type == wt &&
                                    cgraph->nodes[k + 1]->src[1]->data == pre->data &&
                                    cgraph->nodes[k + 2]->op == GGML_OP_GLU) {
                                sm60_bypasses_q8 = true;
                                if (can_y16 && cand->ne[3] == 1 && s1->ne[3] == 1) {
                                    if (is_f16 && ypack_consumer == nullptr) {
                                        ypack_consumer = s1;
                                        ypack_fmt = ggml_backend_cuda_context::Y_PACK_FMT_Y16;
                                    } else if (is_q8 && ypack_y16_extra == nullptr) {
                                        ypack_y16_extra = s1;
                                    }
                                }
                                ++k; // skip paired gate/up
                            } else if (wt == GGML_TYPE_Q8_0 && cand->op == GGML_OP_MUL_MAT && batch <= 4) {
                                const int64_t cm = cand->src[0]->ne[1];
                                if (cm >= 1024 || (batch > 1 && cm >= 256)) {
                                    sm60_bypasses_q8 = true;
                                    if (can_h2 && ypack_consumer == nullptr && s1->ne[2] == 1 && s1->ne[3] == 1) {
                                        ypack_consumer = s1;
                                        ypack_fmt = ggml_backend_cuda_context::Y_PACK_FMT_Q8_0_H2;
                                    }
                                } else if (cm >= 256 && k + 2 < cgraph->n_nodes &&
                                        cgraph->nodes[k + 1]->op == GGML_OP_MUL_MAT &&
                                        cgraph->nodes[k + 1]->src[0]->type == GGML_TYPE_Q8_0 &&
                                        cgraph->nodes[k + 1]->src[0]->ne[1] == cm &&
                                        cgraph->nodes[k + 1]->src[1]->data == pre->data &&
                                        cgraph->nodes[k + 2]->op == GGML_OP_GLU) {
                                    sm60_bypasses_q8 = true;
                                    if (can_h2 && ypack_consumer == nullptr && s1->ne[2] == 1 && s1->ne[3] == 1) {
                                        ypack_consumer = s1;
                                        ypack_fmt = ggml_backend_cuda_context::Y_PACK_FMT_Q8_0_H2;
                                    }
                                    ++k; // skip paired shared-expert gate/up
                                }
                            }
                        }
                        if (can_q8 && consumer_src1 == nullptr && !sm60_bypasses_q8 && batch <= nv_thresh::q_mmvq_max_batch) {
                            consumer_src1 = s1;
                        }
                        if (can_q8 && !sm60_bypasses_q8 && batch <= nv_thresh::q_mmvq_max_batch) {
                            const bool q8_h2_small_ok = is_q8 && nv_is_130(cc) && nv_opt_q() &&
                                wt == GGML_TYPE_Q8_0 && cand->op == GGML_OP_MUL_MAT &&
                                batch <= 4 && s1->ne[2] == 1 && s1->ne[3] == 1 && (s1->ne[0] % 32) == 0;
                            if (!q8_h2_small_ok) {
                                consumer_needs_q8 = true;
                            }
                        }
                    }
                    if ((!can_q8 || consumer_needs_q8) &&
                            (!(can_y16 || can_h2) || (ypack_consumer != nullptr && (!is_q8 || ypack_y16_extra != nullptr))) &&
                            (!can_fp4 || need_fp4_pack)) {
                        break;
                    }
                }
            }
            if (cand->op != GGML_OP_NONE && cand->op != GGML_OP_RESHAPE && cand->op != GGML_OP_VIEW &&
                    cand->op != GGML_OP_PERMUTE && cand->op != GGML_OP_TRANSPOSE && cand->data != nullptr) {
                const uintptr_t clo = reinterpret_cast<uintptr_t>(cand->data);
                const uintptr_t chi = clo + ggml_nbytes(cand);
                if (clo < out_hi && out_lo < chi) {
                    break;
                }
            }
        }
    }

    // Prefer direct y16 for f16_hc_up_pre_hfma2_sm60 when both are present (avoids dual write).
    if (is_f16 && ypack_fmt == ggml_backend_cuda_context::Y_PACK_FMT_Y16) {
        consumer_src1 = nullptr;
    }
    // Small-M Q8_0 MUL_MAT (e.g. GDN ssm_beta_alpha_cat) reuses cached Q8_0_H2 directly on NV130.
    if (is_q8 && ypack_fmt == ggml_backend_cuda_context::Y_PACK_FMT_Q8_0_H2 && !consumer_needs_q8) {
        consumer_src1 = nullptr;
    }

    block_q8_1 * q8_out = nullptr;
    int lru = -1;
    if (consumer_src1 != nullptr) {
        ctx.q8_1_cache_invalidate_tensor(mm);
        ctx.q8_1_cache_invalidate_tensor(pre);
        // Never overwrite lo_slot while non-NV130 kernel reads lo_q8 from it.
        for (int s = 0; s < ctx.Q8_1_CACHE_SLOTS; ++s) {
            if (!nv_is_130(cc) && s == lo_slot) {
                continue;
            }
            const auto & slot = ctx.q8_1_cache[s];
            if (lru < 0 || slot.src_data == nullptr ||
                    (ctx.q8_1_cache[lru].src_data != nullptr && slot.tick < ctx.q8_1_cache[lru].tick)) {
                lru = s;
            }
        }
        q8_out = reinterpret_cast<block_q8_1 *>(ctx.q8_1_cache_buf + (size_t) lru * ctx.Q8_1_CACHE_SLOT_BYTES);
    }

    void   * yp_yh_raw = nullptr;
    float2 * yp_yds    = nullptr;
    int yp_lru = -1;
    void   * yp_y16_yh_raw = nullptr;
    float2 * yp_y16_yds    = nullptr;
    int yp_y16_lru = -1;
    const bool write_y16 = (is_f16 && ypack_consumer != nullptr && ypack_fmt == ggml_backend_cuda_context::Y_PACK_FMT_Y16);
    const bool write_h2  = (is_q8 && ypack_consumer != nullptr && ypack_fmt == ggml_backend_cuda_context::Y_PACK_FMT_Q8_0_H2);
    if (write_y16 || write_h2) {
        ctx.y_pack_cache_invalidate_tensor(mm);
        ctx.y_pack_cache_invalidate_tensor(pre);
        const size_t yh_sz = write_y16
            ? ((size_t) nt * (n_embd >> 4) * 2 * sizeof(uint4))
            : ((size_t) nt * (n_embd >> 1) * sizeof(half2));
        const size_t yds_sz = (size_t) nt * (n_embd >> 4) * sizeof(float2);
        const int64_t key_ne11 = ypack_consumer->ne[1];
        const int64_t key_nb11 = ypack_consumer->nb[1];
        const int64_t key_nb12 = (ypack_consumer->ne[2] > 1) ? (int64_t) ypack_consumer->nb[2] : 0;
        ctx.y_pack_cache_reserve(pre, ypack_consumer->data, ypack_fmt,
            n_embd, nt, key_ne11, key_nb11, key_nb12, yh_sz, yds_sz, yp_lru, yp_yh_raw, yp_yds);
        // Dual-pack Y16 into the 2nd y_pack_cache slot for Q8_0 hc_up feeding both Q8_0 shexp and Q5_K/Q6_K MoE.
        if (write_h2 && yp_yh_raw != nullptr && ypack_y16_extra != nullptr) {
            const size_t y16_yh_sz  = (size_t) nt * (n_embd >> 4) * 2 * sizeof(uint4);
            const size_t y16_yds_sz = (size_t) nt * (n_embd >> 4) * sizeof(float2);
            const int64_t e_ne11 = ypack_y16_extra->ne[1];
            const int64_t e_nb11 = ypack_y16_extra->nb[1];
            const int64_t e_nb12 = (ypack_y16_extra->ne[2] > 1) ? (int64_t) ypack_y16_extra->nb[2] : 0;
            ctx.y_pack_cache_reserve(pre, ypack_y16_extra->data, ggml_backend_cuda_context::Y_PACK_FMT_Y16,
                n_embd, nt, e_ne11, e_nb11, e_nb12, y16_yh_sz, y16_yds_sz, yp_y16_lru, yp_y16_yh_raw, yp_y16_yds);
        }
    }
    const bool do_write_y16 = write_y16 && yp_yh_raw != nullptr;
    const bool do_write_h2  = write_h2  && yp_yh_raw != nullptr;

    const float scale = ggml_get_op_params_f32(pre, 0);
    const dim3 grid((unsigned int) (n_embd / 32), 1, 1);
    const bool write_q8  = (q8_out != nullptr);
    const bool write_fp4 = need_fp4_pack;

    if (is_f16) {
        auto launch_f16 = [&](auto bn_tag) {
            constexpr int BN = decltype(bn_tag)::value;
            if (do_write_y16) {
                f16_hc_up_pre_hfma2_sm60<BN, false, true><<<grid, 256, 0, ctx.stream()>>>(
                    reinterpret_cast<const half *>(w_ptr), (const float *) lo->data,
                    (const float *) xn_3d->data, (float *) pre->data, nullptr,
                    reinterpret_cast<uint4 *>(yp_yh_raw), yp_yds, (int) n_embd, scale);
            } else if (write_q8) {
                f16_hc_up_pre_hfma2_sm60<BN, true, false><<<grid, 256, 0, ctx.stream()>>>(
                    reinterpret_cast<const half *>(w_ptr), (const float *) lo->data,
                    (const float *) xn_3d->data, (float *) pre->data, q8_out,
                    nullptr, nullptr, (int) n_embd, scale);
            } else {
                constexpr int RPC_F16 = (BN > 1) ? 32 : 8;
                const dim3 grid_f16((unsigned int) (n_embd / RPC_F16), 1, 1);
                f16_hc_up_pre_hfma2_sm60<BN, false, false><<<grid_f16, RPC_F16 * 8, 0, ctx.stream()>>>(
                    reinterpret_cast<const half *>(w_ptr), (const float *) lo->data,
                    (const float *) xn_3d->data, (float *) pre->data, nullptr,
                    nullptr, nullptr, (int) n_embd, scale);
            }
        };
        if      (nt == 1) launch_f16(std::integral_constant<int, 1>{});
        else if (nt == 2) launch_f16(std::integral_constant<int, 2>{});
        else if (nt == 3) launch_f16(std::integral_constant<int, 3>{});
        else              launch_f16(std::integral_constant<int, 4>{});
    } else if (nv_is_130(cc)) {
        auto launch_sm60 = [&](auto bn_tag, auto wq8_tag, auto wfp4_tag, auto wh2_tag) {
            constexpr int  BN   = decltype(bn_tag)::value;
            constexpr bool WQ8  = decltype(wq8_tag)::value;
            constexpr bool WFP4 = decltype(wfp4_tag)::value;
            constexpr bool WH2  = decltype(wh2_tag)::value;
            if constexpr (((WQ8 || WH2) && BN >= 2) || (!WQ8 && !WH2 && BN >= 3)) {
                constexpr int RPC = WQ8 ? 32 : ((WH2 || WFP4) ? 16 : 8);
                const dim3 grid_sm60((unsigned int) (n_embd / RPC), 1, 1);
                q8_0_hc_up_pre_hfma2_u4_sm60<BN, WQ8, WFP4, WH2><<<grid_sm60, RPC * 16, 0, ctx.stream()>>>(
                    reinterpret_cast<const super_q8_0_x4 *>(w_ptr),
                    (const float *) lo->data,
                    (const float *) xn_3d->data,
                    (float *) pre->data,
                    WQ8  ? q8_out : nullptr,
                    WH2  ? reinterpret_cast<half2 *>(yp_yh_raw) : nullptr,
                    WH2  ? yp_yds : nullptr,
                    WFP4 ? ctx.fp4_yq_scratch : nullptr,
                    WFP4 ? ctx.fp4_yd_scratch : nullptr,
                    (int) n_embd, scale,
                    WH2  ? reinterpret_cast<half2 *>(yp_y16_yh_raw) : nullptr,
                    WH2  ? yp_y16_yds : nullptr);
            } else {
                constexpr int RPC = WQ8 ? 32 : ((WH2 || WFP4 || BN > 1) ? 16 : 8);
                const dim3 grid_sm60((unsigned int) (n_embd / RPC), 1, 1);
                q8_0_hc_up_pre_hfma2_sm60<BN, WQ8, WFP4, WH2><<<grid_sm60, RPC * 8, 0, ctx.stream()>>>(
                    reinterpret_cast<const super_q8_0_x4 *>(w_ptr),
                    (const float *) lo->data,
                    (const float *) xn_3d->data,
                    (float *) pre->data,
                    WQ8  ? q8_out : nullptr,
                    WH2  ? reinterpret_cast<half2 *>(yp_yh_raw) : nullptr,
                    WH2  ? yp_yds : nullptr,
                    WFP4 ? ctx.fp4_yq_scratch : nullptr,
                    WFP4 ? ctx.fp4_yd_scratch : nullptr,
                    (int) n_embd, scale,
                    WH2  ? reinterpret_cast<half2 *>(yp_y16_yh_raw) : nullptr,
                    WH2  ? yp_y16_yds : nullptr);
            }
        };
        auto dispatch_flags = [&](auto bn_tag) {
            if (do_write_h2) {
                if (write_q8) {
                    if (write_fp4) launch_sm60(bn_tag, std::true_type{},  std::true_type{},  std::true_type{});
                    else           launch_sm60(bn_tag, std::true_type{},  std::false_type{}, std::true_type{});
                } else {
                    if (write_fp4) launch_sm60(bn_tag, std::false_type{}, std::true_type{},  std::true_type{});
                    else           launch_sm60(bn_tag, std::false_type{}, std::false_type{}, std::true_type{});
                }
            } else if (write_q8) {
                if (write_fp4) launch_sm60(bn_tag, std::true_type{},  std::true_type{},  std::false_type{});
                else           launch_sm60(bn_tag, std::true_type{},  std::false_type{}, std::false_type{});
            } else {
                if (write_fp4) launch_sm60(bn_tag, std::false_type{}, std::true_type{},  std::false_type{});
                else           launch_sm60(bn_tag, std::false_type{}, std::false_type{}, std::false_type{});
            }
        };
        if      (nt == 1) dispatch_flags(std::integral_constant<int, 1>{});
        else if (nt == 2) dispatch_flags(std::integral_constant<int, 2>{});
        else if (nt == 3) dispatch_flags(std::integral_constant<int, 3>{});
        else              dispatch_flags(std::integral_constant<int, 4>{});
    } else {
        const bool has_lo_q8 = (lo_q8 != nullptr);
        auto launch_dp4a = [&](auto bn_tag) {
            constexpr int BN = decltype(bn_tag)::value;
            if (has_lo_q8) {
                if (write_q8) {
                    q8_0_hc_up_pre_q8_1<BN, true, true><<<grid, 512, 0, ctx.stream()>>>(
                        reinterpret_cast<const super_q8_0_x4 *>(w_ptr), lo_q8, (const float *) lo->data,
                        (const float *) xn_3d->data, (float *) pre->data, q8_out, (int) n_embd, scale);
                } else {
                    q8_0_hc_up_pre_q8_1<BN, true, false><<<grid, 512, 0, ctx.stream()>>>(
                        reinterpret_cast<const super_q8_0_x4 *>(w_ptr), lo_q8, (const float *) lo->data,
                        (const float *) xn_3d->data, (float *) pre->data, nullptr, (int) n_embd, scale);
                }
            } else {
                if (write_q8) {
                    q8_0_hc_up_pre_q8_1<BN, false, true><<<grid, 512, 0, ctx.stream()>>>(
                        reinterpret_cast<const super_q8_0_x4 *>(w_ptr), nullptr, (const float *) lo->data,
                        (const float *) xn_3d->data, (float *) pre->data, q8_out, (int) n_embd, scale);
                } else {
                    q8_0_hc_up_pre_q8_1<BN, false, false><<<grid, 512, 0, ctx.stream()>>>(
                        reinterpret_cast<const super_q8_0_x4 *>(w_ptr), nullptr, (const float *) lo->data,
                        (const float *) xn_3d->data, (float *) pre->data, nullptr, (int) n_embd, scale);
                }
            }
        };
        if      (nt == 1) launch_dp4a(std::integral_constant<int, 1>{});
        else if (nt == 2) launch_dp4a(std::integral_constant<int, 2>{});
        else if (nt == 3) launch_dp4a(std::integral_constant<int, 3>{});
        else if (nt == 4) launch_dp4a(std::integral_constant<int, 4>{});
        else              launch_dp4a(std::integral_constant<int, 5>{});
    }

    if (write_q8) {
        auto & slot     = ctx.q8_1_cache[lru];
        slot.src_data   = consumer_src1->data;
        slot.src_nbytes = ggml_nbytes(pre);
        slot.src_type   = GGML_TYPE_F32;
        slot.ne10       = consumer_src1->ne[0];
        slot.n_rows     = consumer_src1->ne[1] * consumer_src1->ne[2] * consumer_src1->ne[3];
        slot.tick       = ++ctx.q8_1_cache_tick;
    }
    if (write_fp4) {
        ctx.fp4_packed_node = pre;
        ctx.fp4_packed_data = pre->data;
        ctx.fp4_packed_col_scaled = false;
    }

    return pre_idx - i;
}

// Coalesced 32x32 SMEM transposed 1D dilated depthwise conv (+ optional SiLU).
// Input padded: [IW, hc_dim, n_seqs] F32 (contiguous along time); output dst: [hc_dim, OW, n_seqs] F32.
template <bool W_F16, bool APPLY_SILU>
static __global__ void __launch_bounds__(256) ple_conv1d_trans_tile_f32(
        const float * __restrict__ padded,
        const void  * __restrict__ w,
        float       * __restrict__ dst,
        const int IW, const int OW, const int hc_dim,
        const int kern, const int dil, const int64_t w_s2) {
    __shared__ float tile[32][33];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int t0 = blockIdx.x * 32;
    const int c0 = blockIdx.y * 32;
    const int is = blockIdx.z;
    const int t  = t0 + tx;

    #pragma unroll
    for (int dc = 0; dc < 32; dc += 8) {
        const int c = c0 + ty + dc;
        float acc = 0.0f;
        if (c < hc_dim && t < OW) {
            const float * xp = padded + (int64_t(is) * hc_dim + c) * IW + t;
            const int64_t w_off = int64_t(c) * w_s2;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (k >= kern) break;
                const float wk = W_F16
                    ? __half2float(__ldg(reinterpret_cast<const half *>(w) + w_off + k))
                    : __ldg(reinterpret_cast<const float *>(w) + w_off + k);
                acc = fmaf(wk, __ldg(xp + k * dil), acc);
            }
            if constexpr (APPLY_SILU) {
                acc = ggml_cuda_op_silu_single(acc);
            }
        }
        tile[ty + dc][tx] = acc;
    }
    __syncthreads();

    const int c_out = c0 + tx;
    if (c_out < hc_dim) {
        #pragma unroll
        for (int dt = 0; dt < 32; dt += 8) {
            const int t_out = t0 + ty + dt;
            if (t_out < OW) {
                dst[(int64_t(is) * OW + t_out) * hc_dim + c_out] = tile[tx][ty + dt];
            }
        }
    }
}

template <bool W_F16, bool APPLY_SILU>
static __global__ void __launch_bounds__(128) ple_conv1d_trans_small_f32(
        const float * __restrict__ padded,
        const void  * __restrict__ w,
        float       * __restrict__ dst,
        const int IW, const int OW, const int hc_dim,
        const int kern, const int dil, const int64_t w_s2) {
    const int c  = blockIdx.x * 128 + threadIdx.x;
    const int t  = blockIdx.y;
    const int is = blockIdx.z;
    if (c >= hc_dim) {
        return;
    }
    const float * xp = padded + (int64_t(is) * hc_dim + c) * IW + t;
    const int64_t w_off = int64_t(c) * w_s2;
    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (k >= kern) break;
        const float wk = W_F16
            ? __half2float(__ldg(reinterpret_cast<const half *>(w) + w_off + k))
            : __ldg(reinterpret_cast<const float *>(w) + w_off + k);
        acc = fmaf(wk, __ldg(xp + k * dil), acc);
    }
    if constexpr (APPLY_SILU) {
        acc = ggml_cuda_op_silu_single(acc);
    }
    dst[(int64_t(is) * OW + t) * hc_dim + c] = acc;
}

int ggml_cuda_try_ple_conv1d_trans_silu(ggml_backend_cuda_context & ctx,
                                        const ggml_cgraph *         cgraph,
                                        int                         i) {
    if (!nv_opt_norm() || i + 4 >= cgraph->n_nodes) {
        return 0;
    }

    const ggml_tensor * im   = cgraph->nodes[i + 0];
    const ggml_tensor * rs1  = cgraph->nodes[i + 1];
    const ggml_tensor * mm   = cgraph->nodes[i + 2];
    const ggml_tensor * perm = cgraph->nodes[i + 3];
    const ggml_tensor * cont = cgraph->nodes[i + 4];

    if (im->op != GGML_OP_IM2COL || rs1->op != GGML_OP_RESHAPE || mm->op != GGML_OP_MUL_MAT ||
            perm->op != GGML_OP_PERMUTE || cont->op != GGML_OP_CONT) {
        return 0;
    }
    if (rs1->src[0] != im || mm->src[1] != rs1 || perm->src[0] != mm || cont->src[0] != perm) {
        return 0;
    }

    const int s0    = ggml_get_op_params_i32(im, 0);
    const int p0    = ggml_get_op_params_i32(im, 2);
    const int d0    = ggml_get_op_params_i32(im, 4);
    const int is_2D = ggml_get_op_params_i32(im, 6);
    if (s0 != 1 || p0 != 0 || d0 < 1 || is_2D != 0) {
        return 0;
    }

    const ggml_tensor * kshape  = im->src[0];
    const ggml_tensor * padded2 = im->src[1];
    const ggml_tensor * w       = mm->src[0];
    if (padded2->type != GGML_TYPE_F32 || cont->type != GGML_TYPE_F32 ||
            (w->type != GGML_TYPE_F32 && w->type != GGML_TYPE_F16)) {
        return 0;
    }
    if (!ggml_is_contiguous(padded2) || !ggml_is_contiguous(cont)) {
        return 0;
    }

    const int64_t kern   = kshape->ne[0];
    const int64_t IW     = padded2->ne[0];
    const int64_t OW     = rs1->ne[1];
    const int64_t hc_dim = rs1->ne[2];
    const int64_t n_seqs = rs1->ne[3];
    if (kern < 1 || kern > 8 || kshape->ne[1] != 1 || kshape->ne[2] != 1 || kshape->ne[3] != 1) {
        return 0;
    }
    if (padded2->ne[1] != 1 || padded2->ne[2] != hc_dim * n_seqs || padded2->ne[3] != 1) {
        return 0;
    }
    if (rs1->ne[0] != kern || OW <= 0 || hc_dim <= 0 || n_seqs <= 0 ||
            IW != OW + (kern - 1) * d0) {
        return 0;
    }
    const size_t w_esz = ggml_type_size(w->type);
    if (w->ne[0] != kern || w->ne[1] != 1 || w->ne[2] != hc_dim || w->ne[3] != 1 ||
            w->nb[0] != w_esz || (w->nb[2] % w_esz) != 0) {
        return 0;
    }
    if (perm->ne[0] != hc_dim || perm->ne[1] != OW || perm->ne[2] != 1 || perm->ne[3] != n_seqs ||
            perm->nb[0] != mm->nb[2] || perm->nb[1] != mm->nb[1] || perm->nb[3] != mm->nb[3]) {
        return 0;
    }

    bool apply_silu = false;
    const ggml_tensor * out_node = cont;
    int skip = 4;
    if (i + 6 < cgraph->n_nodes &&
            cgraph->nodes[i + 5]->op == GGML_OP_RESHAPE && cgraph->nodes[i + 5]->src[0] == cont &&
            cgraph->nodes[i + 6]->op == GGML_OP_UNARY &&
            ggml_get_unary_op(cgraph->nodes[i + 6]) == GGML_UNARY_OP_SILU &&
            cgraph->nodes[i + 6]->src[0] == cgraph->nodes[i + 5] &&
            cgraph->nodes[i + 6]->type == GGML_TYPE_F32 &&
            ggml_is_contiguous(cgraph->nodes[i + 6]) &&
            ggml_nelements(cgraph->nodes[i + 6]) == ggml_nelements(cont)) {
        const ggml_op ops7[7] = {
            GGML_OP_IM2COL, GGML_OP_RESHAPE, GGML_OP_MUL_MAT, GGML_OP_PERMUTE,
            GGML_OP_CONT, GGML_OP_RESHAPE, GGML_OP_UNARY
        };
        const int out7 = i + 6;
        if (ggml_can_fuse_subgraph(cgraph, i, 7, ops7, &out7, 1)) {
            apply_silu = true;
            out_node   = cgraph->nodes[i + 6];
            skip       = 6;
        }
    }
    if (!apply_silu) {
        const ggml_op ops5[5] = {
            GGML_OP_IM2COL, GGML_OP_RESHAPE, GGML_OP_MUL_MAT, GGML_OP_PERMUTE, GGML_OP_CONT
        };
        const int out5 = i + 4;
        if (!ggml_can_fuse_subgraph(cgraph, i, 5, ops5, &out5, 1)) {
            return 0;
        }
    }

    if (shexp_tail_overlaps(out_node, padded2) || shexp_tail_overlaps(out_node, w)) {
        return 0;
    }

    const int64_t w_s2 = (int64_t) (w->nb[2] / w_esz);
    const bool w_f16   = (w->type == GGML_TYPE_F16);
    cudaStream_t stream = ctx.stream();

    auto launch = [&](auto w_f16_tag, auto silu_tag) {
        constexpr bool WF16 = decltype(w_f16_tag)::value;
        constexpr bool SILU = decltype(silu_tag)::value;
        if (OW >= 16) {
            const dim3 grid((unsigned int) ((OW + 31) / 32), (unsigned int) ((hc_dim + 31) / 32), (unsigned int) n_seqs);
            const dim3 block(32, 8, 1);
            ple_conv1d_trans_tile_f32<WF16, SILU><<<grid, block, 0, stream>>>(
                (const float *) padded2->data, w->data, (float *) out_node->data,
                (int) IW, (int) OW, (int) hc_dim, (int) kern, d0, w_s2);
        } else {
            const dim3 grid((unsigned int) ((hc_dim + 127) / 128), (unsigned int) OW, (unsigned int) n_seqs);
            ple_conv1d_trans_small_f32<WF16, SILU><<<grid, 128, 0, stream>>>(
                (const float *) padded2->data, w->data, (float *) out_node->data,
                (int) IW, (int) OW, (int) hc_dim, (int) kern, d0, w_s2);
        }
    };

    if (w_f16) {
        if (apply_silu) launch(std::true_type{},  std::true_type{});
        else            launch(std::true_type{},  std::false_type{});
    } else {
        if (apply_silu) launch(std::false_type{}, std::true_type{});
        else            launch(std::false_type{}, std::false_type{});
    }
    return skip;
}

#else

int ggml_cuda_try_gdn_norm_gated_pack(ggml_backend_cuda_context & ctx,
                                      const ggml_cgraph *         cgraph,
                                      int                         i) {
    GGML_UNUSED_VARS(ctx, cgraph, i);
    return 0;
}

int ggml_cuda_try_cont_unary_mul_fused_q8_1(ggml_backend_cuda_context & ctx,
                                            const ggml_cgraph *         cgraph,
                                            int                         i) {
    GGML_UNUSED_VARS(ctx, cgraph, i);
    return 0;
}

int ggml_cuda_try_kpool_repool_fused(ggml_backend_cuda_context & ctx,
                                     const ggml_cgraph *         cgraph,
                                     int                         i) {
    GGML_UNUSED_VARS(ctx, cgraph, i);
    return 0;
}

bool ggml_cuda_try_rms_norm_fused_fp4_pack(ggml_backend_cuda_context & ctx,
                                           const ggml_cgraph *         cgraph,
                                           int                         i) {
    GGML_UNUSED_VARS(ctx, cgraph, i);
    return false;
}

bool ggml_cuda_try_unary_mul_fused_fp4_pack(ggml_backend_cuda_context & ctx,
                                            const ggml_cgraph *         cgraph,
                                            int                         i) {
    GGML_UNUSED_VARS(ctx, cgraph, i);
    return false;
}

bool ggml_cuda_try_rms_norm_fused_q8_1(ggml_backend_cuda_context & ctx,
                                       const ggml_cgraph *         cgraph,
                                       int                         i) {
    GGML_UNUSED_VARS(ctx, cgraph, i);
    return false;
}

bool ggml_cuda_try_unary_mul_fused_q8_1(ggml_backend_cuda_context & ctx,
                                        const ggml_cgraph *         cgraph,
                                        int                         i) {
    GGML_UNUSED_VARS(ctx, cgraph, i);
    return false;
}

bool ggml_cuda_try_act_fused_q8_1(ggml_backend_cuda_context & ctx,
                                  const ggml_cgraph *         cgraph,
                                  int                         i) {
    GGML_UNUSED_VARS(ctx, cgraph, i);
    return false;
}

bool ggml_cuda_try_dsv4_hc_pre_fused_q8_1(ggml_backend_cuda_context & ctx,
                                          const ggml_cgraph *         cgraph,
                                          int                         i) {
    GGML_UNUSED_VARS(ctx, cgraph, i);
    return false;
}

int ggml_cuda_try_scale_silu_fused_q8_1(ggml_backend_cuda_context & ctx,
                                        const ggml_cgraph *         cgraph,
                                        int                         i) {
    GGML_UNUSED_VARS(ctx, cgraph, i);
    return 0;
}

bool ggml_cuda_try_add_rms_norm_fused_pack(ggml_backend_cuda_context & ctx,
                                           const ggml_cgraph *         cgraph,
                                           int                         i,
                                           bool                        require_ar) {
    GGML_UNUSED_VARS(ctx, cgraph, i, require_ar);
    return false;
}

int ggml_cuda_try_ar_rms_norm_mul_add(ggml_backend_cuda_context & ctx,
                                      const ggml_cgraph *         cgraph,
                                      int                         i) {
    GGML_UNUSED_VARS(ctx, cgraph, i);
    return 0;
}

bool ggml_cuda_try_q8_0_row_mmvq_sm60(ggml_backend_cuda_context & ctx,
                                      const void *                vx,
                                      const void *                vy_q8_1,
                                      float *                     dst,
                                      int64_t                     ne00,
                                      int64_t                     ne01,
                                      int64_t                     s01_blocks) {
    GGML_UNUSED_VARS(ctx, vx, vy_q8_1, dst, ne00, ne01, s01_blocks);
    return false;
}

int ggml_cuda_try_shexp_tail_fused(ggml_backend_cuda_context & ctx,
                                   const ggml_cgraph *         cgraph,
                                   int                         i) {
    GGML_UNUSED_VARS(ctx, cgraph, i);
    return 0;
}

int ggml_cuda_try_shexp_moe_fused_sm60(ggml_backend_cuda_context & ctx,
                                       const ggml_cgraph *         cgraph,
                                       int                         i,
                                       int                         moe_node_count,
                                       const ggml_tensor *         experts,
                                       const ggml_tensor *         expert_scale,
                                       const ggml_tensor *         weights,
                                       const ggml_tensor *         moe_dst) {
    GGML_UNUSED_VARS(ctx, cgraph, i, moe_node_count, experts, expert_scale, weights, moe_dst);
    return 0;
}

int ggml_cuda_try_hc_post_rms_norm_mul_q8_1(ggml_backend_cuda_context & ctx,
                                            const ggml_cgraph *         cgraph,
                                            int                         i,
                                            bool                        require_ar) {
    GGML_UNUSED_VARS(ctx, cgraph, i, require_ar);
    return 0;
}

int ggml_cuda_try_hc_down_scale_silu_sm60(ggml_backend_cuda_context & ctx,
                                          const ggml_cgraph *         cgraph,
                                          int                         i,
                                          const half *                pre_y_f16,
                                          bool                        dry_run) {
    GGML_UNUSED_VARS(ctx, cgraph, i, pre_y_f16, dry_run);
    return 0;
}

int ggml_cuda_try_hc_up_pre_q8_1(ggml_backend_cuda_context & ctx,
                                 const ggml_cgraph *         cgraph,
                                 int                         i,
                                 const half *                pre_xn_f16,
                                 bool                        dry_run) {
    GGML_UNUSED_VARS(ctx, cgraph, i, pre_xn_f16, dry_run);
    return 0;
}

int ggml_cuda_try_ple_conv1d_trans_silu(ggml_backend_cuda_context & ctx,
                                        const ggml_cgraph *         cgraph,
                                        int                         i) {
    GGML_UNUSED_VARS(ctx, cgraph, i);
    return 0;
}

#endif
