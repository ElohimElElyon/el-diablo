#include "gated_delta_net.cuh"
#include "gated-delta-net-mma.cuh"
#include "ggml-cuda/common.cuh"

#include <cstdint>

constexpr int gdn_cols_per_warp = 4;

// replay: pending tokens to run before the new ones (see ggml_gated_delta_net_ext)
struct gdn_replay_args {
    const float *   pk;    // [S_v, H_k, n_pend, n_seqs]
    const float *   pv;    // [S_v, H, n_pend, n_seqs]
    const float *   pgb;   // [g0, H, 2*n_pend, n_seqs], gates then betas
    const int32_t * n_rep; // [n_seqs]
    int64_t         sk1, sk2, sk3; // head, token and seq strides in floats
    int64_t         sv1, sv2, sv3;
    int64_t         sg1, sg2, sg3;
    int             n_pend;
    bool            keep;  // write the state after the replay, not the final one

    // optional: store the k, v, g, beta inputs of the new tokens (fused cpys)
    float *         st[4];
    int64_t         st2[4]; // token stride in floats
    int64_t         st3[4]; // seq stride in floats
    unsigned *      pend_cnt; // non-null when st[0..3] alias pk/pv/pgb: retiring-CTA counters
    int             k_group;  // H / H_k for retiring-CTA k-store count

    // prologue: see ggml_cuda_gated_delta_net_prologue
    float           eps;
    float           qk_scale;
    const float *   dt;
    const float *   a;
};

// the scale of rms_norm_f32<float, 32, 1, true> for a row of 128 values, with the same order of the sums
static __device__ __forceinline__ float gdn_rms_norm_scale(const float * row, const int lane, const float eps) {
    const float4 x = ((const float4 *) row)[lane % 32];
    float tmp = 0.0f;
    tmp += x.x*x.x + x.y*x.y + x.z*x.z + x.w*x.w;
    tmp = warp_reduce_sum<32>(tmp);
    return rsqrtf(tmp / 128 + eps);
}

// prologue: q and k are the raw rows, beta the logits and g the alpha of the gate (see ggml_cuda_gated_delta_net_prologue)
template <int S_v, bool KDA, bool keep_rs_t, bool replay = false, int cols_per_warp = gdn_cols_per_warp, bool prologue = false>
__global__ void __launch_bounds__((ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v) * 4, 2)
gated_delta_net_cuda(const float * q,
                                     const float * k,
                                     const float * v,
                                     const float * g,
                                     const float * beta,
                                     const float * curr_state,
                                     float *       dst,
                                     float *       state,
                                     int64_t       H,
                                     int64_t       n_tokens,
                                     int64_t       n_seqs,
                                     int64_t       sq1,
                                     int64_t       sq2,
                                     int64_t       sq3,
                                     int64_t       sv1,
                                     int64_t       sv2,
                                     int64_t       sv3,
                                     int64_t       sb1,
                                     int64_t       sb2,
                                     int64_t       sb3,
                                     const uint3   neqk1_magic,
                                     const uint3   rq3_magic,
                                     float         scale,
                                     int64_t       state_slot_stride,
                                     int           K,
                                     const gdn_replay_args rep) {
    static_assert(!prologue || (!KDA && !keep_rs_t && S_v == 128), "the prologue is for S_v 128 without KDA");
    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v;
    static_assert(S_v % warp_size == 0, "S_v must be a multiple of warp_size");
    // the warp is split into cols_per_warp segments of lanes_per_col lanes; each segment owns
    // one state column and reduces within itself
    constexpr int lanes_per_col = warp_size / cols_per_warp;
    constexpr int rows_per_lane = S_v / lanes_per_col;
    static_assert(S_v % lanes_per_col == 0, "S_v must be a multiple of lanes_per_col");

    const int lane        = threadIdx.x;
    const int col_in_warp = lane / lanes_per_col;              // column slot within the warp
    const int lane_in_col = lane - col_in_warp * lanes_per_col;  // lane within the column's reduction segment
    const int col = (blockIdx.z * blockDim.y + threadIdx.y) * cols_per_warp + col_in_warp;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    float *       attn_data        = dst;

    // input state holds s0 only: [S_v, S_v, H, n_seqs] — seq stride is D = H * S_v * S_v.
    // output state layout (per-slot D * n_seqs) — same per-(seq,head) offset as before.
    const int64_t state_in_offset      = sequence * H * S_v * S_v + h_idx * S_v * S_v;
    const int64_t state_out_offset     = (sequence * H + h_idx) * S_v * S_v;
    state += state_out_offset;
    curr_state += state_in_offset + col * S_v;
    attn_data += (sequence * n_tokens * H + h_idx) * S_v;

    float         s_shard[rows_per_lane];
    // state is stored transposed: M[col][i] = S[i][col], row col is contiguous

    ggml_cuda_pdl_sync();
#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        const int i = r * lanes_per_col + lane_in_col;
        s_shard[r]  = curr_state[i];
    }

    if constexpr (replay) {
        const int     n_r = rep.n_rep[sequence];
        const float * pk  = rep.pk  + sequence * rep.sk3 + iq1   * rep.sk1;
        const float * pv  = rep.pv  + sequence * rep.sv3 + h_idx * rep.sv1;
        const float * pgb = rep.pgb + sequence * rep.sg3 + h_idx * rep.sg1;

        for (int t = 0; t < n_r; t++) {
            const float * k_t      = pk + t * rep.sk2;
            const float   v_col    = pv[t * rep.sv2 + col];
            const float * g_t      = pgb + t * rep.sg2;
            const float   beta_val = pgb[(rep.n_pend + t) * rep.sg2];

            float k_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                k_reg[r] = k_t[r * lanes_per_col + lane_in_col];
            }

            float g_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                g_reg[r] = expf(KDA ? g_t[r * lanes_per_col + lane_in_col] : g_t[0]);
            }

            // same update as below, without the attention output
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += (KDA ? g_reg[r] : 1.0f) * s_shard[r] * k_reg[r];
            }
            const float kv_col    = warp_reduce_sum<lanes_per_col>(kv_shard);
            const float delta_col = (v_col - (KDA ? 1.0f : g_reg[0]) * kv_col) * beta_val;

#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r] = g_reg[r] * s_shard[r] + k_reg[r] * delta_col;
            }
        }

        if (rep.keep) {
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                state[col * S_v + r * lanes_per_col + lane_in_col] = s_shard[r];
            }
        }
    }

    for (int t = 0; t < n_tokens; t++) {
        const float * q_t = q + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * k_t = k + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * v_t = v + sequence * sv3 + t * sv2 + h_idx * sv1;

        const int64_t gb_offset = sequence * sb3 + t * sb2 + h_idx * sb1;
        const float * beta_t = beta + gb_offset;
        const float * g_t    = g    + gb_offset * (KDA ? S_v : 1);

        float beta_val = *beta_t;

        // Cache k and q in registers
        float k_reg[rows_per_lane];
        float q_reg[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = r * lanes_per_col + lane_in_col;
            k_reg[r] = k_t[i];
            q_reg[r] = q_t[i];
        }

        [[maybe_unused]] float g_log = 0.0f;
        if constexpr (!KDA) {
            g_log = *g_t;
        }

        if constexpr (prologue) {
            // each step rounds as the op it stands for
            const float scale_k = gdn_rms_norm_scale(k_t, lane, rep.eps);
            const float scale_q = gdn_rms_norm_scale(q_t, lane, rep.eps);
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                k_reg[r]  = scale_k * k_reg[r];
                k_reg[r] *= rep.qk_scale;
                q_reg[r]  = scale_q * q_reg[r];
                q_reg[r] *= rep.qk_scale;
            }

            beta_val = 1.0f / (1.0f + expf(-beta_val));

            const float alpha = g_log + rep.dt[h_idx];
            g_log = ((alpha > 20.0f) ? alpha : log1pf(expf(alpha))) * rep.a[h_idx];
        }

        if constexpr (replay && !KDA) {
            if (rep.st[0] != nullptr) {
                // keep the inputs of this token pending: one CTA per k head writes k, each column its v
                const bool first = blockIdx.z == 0 && threadIdx.y == 0 && col_in_warp == 0;
                if (first && h_idx < neqk1_magic.z) {
                    float * dk = rep.st[0] + sequence * rep.st3[0] + t * rep.st2[0] + h_idx * S_v;
#pragma unroll
                    for (int r = 0; r < rows_per_lane; r++) {
                        dk[r * lanes_per_col + lane_in_col] = k_reg[r];
                    }
                }
                if (lane_in_col == 0) {
                    rep.st[1][sequence * rep.st3[1] + t * rep.st2[1] + h_idx * S_v + col] = v_t[col];
                }
                if (first && lane_in_col == 0) {
                    rep.st[2][sequence * rep.st3[2] + t * rep.st2[2] + h_idx] = g_log;
                    rep.st[3][sequence * rep.st3[3] + t * rep.st2[3] + h_idx] = beta_val;
                }
            }
        }

        if constexpr (!KDA) {
            const float g_val = expf(g_log);

            // kv[col] = (S^T @ k)[col] = sum_i S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += s_shard[r] * k_reg[r];
            }
            float kv_col = warp_reduce_sum<lanes_per_col>(kv_shard);

            // delta[col] = (v[col] - g * kv[col]) * beta
            float delta_col = (v_t[col] - g_val * kv_col) * beta_val;

            // fused: S[i][col] = g * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r]  = g_val * s_shard[r] + k_reg[r] * delta_col;
                attn_partial += s_shard[r] * q_reg[r];
            }

            float attn_col = warp_reduce_sum<lanes_per_col, true>(attn_partial);

            if (lane_in_col == 0) {
                attn_data[col] = attn_col * scale;
            }
        } else {
            // same arithmetic as the replay loop, so that a replayed state matches bit for bit
            float g_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                g_reg[r] = expf(g_t[r * lanes_per_col + lane_in_col]);
            }

            // kv[col] = sum_i g[i] * S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += g_reg[r] * s_shard[r] * k_reg[r];
            }

            float kv_col = warp_reduce_sum<lanes_per_col>(kv_shard);

            // delta[col] = (v[col] - kv[col]) * beta
            float delta_col = (v_t[col] - kv_col) * beta_val;

            // fused: S[i][col] = g[i] * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r]  = g_reg[r] * s_shard[r] + k_reg[r] * delta_col;
                attn_partial += s_shard[r] * q_reg[r];
            }

            float attn_col = warp_reduce_sum<lanes_per_col, true>(attn_partial);

            if (lane_in_col == 0) {
                attn_data[col] = attn_col * scale;
            }
        }

        attn_data += S_v * H;

        if constexpr (keep_rs_t) {
            // snapshot slot mapping: slot 0 = most recent state, slot s = s tokens back.
            // When n_tokens < K only slots 0..n_tokens-1 are written; older slots are caller-owned.
            const int target_slot = (int) n_tokens - 1 - t;
            if (target_slot >= 0 && target_slot < K) {
                float * curr_state = state + target_slot * state_slot_stride;
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    const int i = r * lanes_per_col + lane_in_col;
                    curr_state[col * S_v + i] = s_shard[r];
                }
            }
        }
    }

    if constexpr (!keep_rs_t) {
        if (replay && rep.keep) {
            return;
        }
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i          = r * lanes_per_col + lane_in_col;
            state[col * S_v + i] = s_shard[r];
        }
    }
}

template <bool KDA, bool keep_rs_t, bool replay = false>
static void launch_gated_delta_net(
        const float * q_d, const float * k_d, const float * v_d,
        const float * g_d, const float * b_d, const float * s_d,
        float * dst_d, float * state_d,
        int64_t S_v,   int64_t H, int64_t n_tokens, int64_t n_seqs,
        int64_t sq1,   int64_t sq2, int64_t sq3,
        int64_t sv1,   int64_t sv2, int64_t sv3,
        int64_t sb1,   int64_t sb2, int64_t sb3,
        int64_t neqk1, int64_t rq3,
        float scale, int64_t state_slot_stride, int K, const gdn_replay_args & rep, cudaStream_t stream, bool prologue = false) {
    //TODO: Add chunked kernel for even faster pre-fill
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    // four columns per warp (see the kernel); shrink the CTA when the wider CTA would leave
    // SMs without a CTA, so small head counts keep the device filled
    const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    const int cols_per_warp = gdn_cols_per_warp;
    int num_warps = 4;
    while (num_warps > 1 && H*n_seqs*(S_v / (cols_per_warp * num_warps)) < nsm) {
        num_warps /= 2;
    }
    // one CTA covers cols_per_warp*num_warps columns (see the kernel)
    dim3      grid_dims(H, n_seqs, (S_v + cols_per_warp * num_warps - 1) / (cols_per_warp * num_warps));
    dim3      block_dims(warp_size <= S_v ? warp_size : S_v, num_warps, 1);

    const uint3 neqk1_magic = init_fastdiv_values(neqk1);
    const uint3 rq3_magic   = init_fastdiv_values(rq3);

    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);
    if constexpr (!KDA && !keep_rs_t) {
        if (prologue) {
            GGML_ASSERT(S_v == 128);
            ggml_cuda_kernel_launch(gated_delta_net_cuda<128, false, false, replay, gdn_cols_per_warp, true>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            return;
        }
    }
    GGML_ASSERT(!prologue);
    switch (S_v) {
        case 16:
            ggml_cuda_kernel_launch(gated_delta_net_cuda<16, KDA, keep_rs_t, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            break;
        case 32:
            ggml_cuda_kernel_launch(gated_delta_net_cuda<32, KDA, keep_rs_t, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            break;
        case 64: {
            ggml_cuda_kernel_launch(gated_delta_net_cuda<64, KDA, keep_rs_t, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            break;
        }
        case 128: {
            ggml_cuda_kernel_launch(gated_delta_net_cuda<128, KDA, keep_rs_t, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            break;
        }
        default:
            GGML_ABORT("fatal error");
    }
}

static ggml_cuda_gdn_mma_args ggml_cuda_gdn_mma_args_from_tensor(const ggml_tensor * dst) {
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * g     = dst->src[3];
    const ggml_tensor * beta  = dst->src[4];
    const ggml_tensor * state = dst->src[5];

    const int64_t S_v = v->ne[0];
    const int64_t H   = v->ne[1];
    return {
        (const float *) q->data,
        (const float *) k->data,
        (const float *) v->data,
        (const float *) g->data,
        (const float *) beta->data,
        (const float *) state->data,
        (float *) dst->data,
        nullptr,
        H,
        q->ne[1],
        v->ne[2],
        v->ne[3],
        v->ne[3] / q->ne[3],
        (int64_t) (q->nb[1] / sizeof(float)),
        (int64_t) (q->nb[2] / sizeof(float)),
        (int64_t) (q->nb[3] / sizeof(float)),
        (int64_t) (v->nb[1] / sizeof(float)),
        (int64_t) (v->nb[2] / sizeof(float)),
        (int64_t) (v->nb[3] / sizeof(float)),
        (int64_t) (beta->nb[1] / sizeof(float)),
        (int64_t) (beta->nb[2] / sizeof(float)),
        (int64_t) (beta->nb[3] / sizeof(float)),
        1.0f / sqrtf((float) S_v),
        g->ne[0] == 1 && ggml_get_op_params_i32(dst, 0) < v->ne[2] && S_v == 128 && q->ne[0] == 128,
    };
}

// ---------------------------------------------------------------------------
// NV130 (sm_60) dedicated N=1 S_v=128 KDA=false !keep_rs !replay float2 GDN kernel:
// cols_per_warp=2 -> lanes_per_col=16 -> 4x float2 (LDG.E.64 / STG.E.64 = 128B/col).
// Drops q_reg[] (streams __ldg(q2) in pass 2) and optionally fuses inline alpha/beta gates.
// ---------------------------------------------------------------------------
template <bool FUSE_GATES, int NUM_WARPS>
#if NV130 || NV134
__launch_bounds__(32 * NUM_WARPS, NUM_WARPS == 2 ? 20 : 10)
#else
__launch_bounds__(32 * NUM_WARPS, 4)
#endif
static __global__ void gated_delta_net_n1_f2_sm60(
        const float * __restrict__ q,
        const float * __restrict__ k,
        const float * __restrict__ v,
        const float * __restrict__ g,
        const float * __restrict__ beta,
        const float *              curr_state,
        float       * __restrict__ dst,
        float       *              state,
        int64_t       H,
        int64_t       sq1,
        int64_t       sq3,
        int64_t       sv1,
        int64_t       sv3,
        int64_t       sb1,
        int64_t       sb3,
        const uint3   neqk1_magic,
        const uint3   rq3_magic,
        float         scale,
        ggml_cuda_gdn_gate_fusion gf) {
#if NV130 || NV134
    constexpr int S_v            = 128;
    constexpr int cols_per_warp  = 2;
    constexpr int lanes_per_col  = 16;
    constexpr int pairs_per_lane = 4;

    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;

    const int lane        = threadIdx.x;
    const int col_in_warp = lane >> 4;
    const int lane_in_col = lane & 15;
    const int col         = (blockIdx.z * NUM_WARPS + threadIdx.y) * cols_per_warp + col_in_warp;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    const int64_t state_off = (int64_t(sequence) * H + h_idx) * (S_v * S_v) + int64_t(col) * S_v;
    const float2 * cs2 = reinterpret_cast<const float2 *>(curr_state + state_off);
    float2       * st2 = reinterpret_cast<float2 *>(state + state_off);

    const int64_t qk_off = int64_t(iq3) * sq3 + int64_t(iq1) * sq1;
    const float2 * __restrict__ q2 = reinterpret_cast<const float2 *>(q + qk_off);
    const float2 * __restrict__ k2 = reinterpret_cast<const float2 *>(k + qk_off);
    const float  * __restrict__ v_t = v + int64_t(sequence) * sv3 + int64_t(h_idx) * sv1;

    float2 s_shard[pairs_per_lane];
    float2 k_reg[pairs_per_lane];
#pragma unroll
    for (int r = 0; r < pairs_per_lane; ++r) {
        const int idx = r * lanes_per_col + lane_in_col;
        s_shard[r] = __ldg(cs2 + idx);
        k_reg[r]   = __ldg(k2  + idx);
    }

    float g_val;
    float beta_val;
    if constexpr (FUSE_GATES) {
        const float a_in = __ldg(gf.alpha_raw + int64_t(sequence) * gf.sa_s + int64_t(h_idx) * gf.sa_h);
        const float dt   = __ldg(gf.ssm_dt + h_idx);
        const float a_sc = __ldg(gf.ssm_a  + h_idx);
        const float ab   = a_in + dt;
        const float sp   = (ab > 20.0f) ? ab : log1pf(expf(ab));
        g_val            = expf(sp * a_sc);
        const float b_in = __ldg(gf.beta_raw + int64_t(sequence) * gf.sb_s + int64_t(h_idx) * gf.sb_h);
        beta_val         = 1.0f / (1.0f + expf(-b_in));
    } else {
        const int64_t gb_off = int64_t(sequence) * sb3 + int64_t(h_idx) * sb1;
        g_val    = expf(__ldg(g + gb_off));
        beta_val = __ldg(beta + gb_off);
    }

    float kv_shard = 0.0f;
#pragma unroll
    for (int r = 0; r < pairs_per_lane; ++r) {
        kv_shard = fmaf(s_shard[r].x, k_reg[r].x, kv_shard);
        kv_shard = fmaf(s_shard[r].y, k_reg[r].y, kv_shard);
    }
    const float kv_col    = warp_reduce_sum<lanes_per_col>(kv_shard);
    const float v_col     = __ldg(v_t + col);
    const float delta_col = (v_col - g_val * kv_col) * beta_val;

    float attn_partial = 0.0f;
#pragma unroll
    for (int r = 0; r < pairs_per_lane; ++r) {
        const int idx = r * lanes_per_col + lane_in_col;
        s_shard[r].x = fmaf(g_val, s_shard[r].x, k_reg[r].x * delta_col);
        s_shard[r].y = fmaf(g_val, s_shard[r].y, k_reg[r].y * delta_col);
        st2[idx]     = s_shard[r];
        const float2 qv = __ldg(q2 + idx);
        attn_partial = fmaf(s_shard[r].x, qv.x, attn_partial);
        attn_partial = fmaf(s_shard[r].y, qv.y, attn_partial);
    }

    const float attn_col = warp_reduce_sum<lanes_per_col, true>(attn_partial);
    if (lane_in_col == 0) {
        dst[(int64_t(sequence) * H + h_idx) * S_v + col] = attn_col * scale;
    }
#else
    GGML_UNUSED_VARS(q, k, v, g, beta, curr_state, dst, state, H, sq1, sq3, sv1, sv3, sb1, sb3, neqk1_magic, rq3_magic, scale, gf);
#endif
}

static bool gdn_n1_f2_ptrs_ok(
        const float * q_d, const float * k_d, const float * s_d, const float * state_d,
        int64_t sq1, int64_t sq3) {
    return (((uintptr_t) q_d     & 7) == 0) &&
           (((uintptr_t) k_d     & 7) == 0) &&
           (((uintptr_t) s_d     & 7) == 0) &&
           (((uintptr_t) state_d & 7) == 0) &&
           ((sq1 & 1) == 0) && ((sq3 & 1) == 0);
}

static bool gdn_small_n_f2_ptrs_ok(
        const float * q_d, const float * k_d, const float * s_d, const float * state_d,
        int64_t sq1, int64_t sq2, int64_t sq3,
        const gdn_replay_args * rep) {
    if (!gdn_n1_f2_ptrs_ok(q_d, k_d, s_d, state_d, sq1, sq3) || (sq2 & 1) != 0) {
        return false;
    }
    if (rep != nullptr && rep->pk != nullptr) {
        if ((((uintptr_t) rep->pk & 7) != 0) ||
                (rep->sk1 & 1) != 0 || (rep->sk2 & 1) != 0 || (rep->sk3 & 1) != 0) {
            return false;
        }
        if (rep->st[0] != nullptr) {
            if ((((uintptr_t) rep->st[0] & 7) != 0) ||
                    (rep->st2[0] & 1) != 0 || (rep->st3[0] & 1) != 0) {
                return false;
            }
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// NV130 (sm_60) small-N (1..8) S_v=128 KDA=false !keep_rs float2 GDN kernel
// supporting optional rs_replay and inline alpha/beta gate fusion.
// Keeps state s_shard[4] in registers across replay + all n_tokens (1 load/store).
// ---------------------------------------------------------------------------
template <bool FUSE_GATES, bool REPLAY, int NUM_WARPS, bool PROLOGUE = false>
#if NV130 || NV134
__launch_bounds__(32 * NUM_WARPS, NUM_WARPS == 2 ? 16 : 8)
#else
__launch_bounds__(32 * NUM_WARPS, 4)
#endif
static __global__ void gated_delta_net_small_n_f2_sm60(
        const float * __restrict__ q,
        const float * __restrict__ k,
        const float * __restrict__ v,
        const float * __restrict__ g,
        const float * __restrict__ beta,
        const float *              curr_state,
        float       * __restrict__ dst,
        float       *              state,
        int64_t       H,
        int64_t       n_tokens,
        int64_t       sq1,
        int64_t       sq2,
        int64_t       sq3,
        int64_t       sv1,
        int64_t       sv2,
        int64_t       sv3,
        int64_t       sb1,
        int64_t       sb2,
        int64_t       sb3,
        const uint3   neqk1_magic,
        const uint3   rq3_magic,
        float         scale,
        const gdn_replay_args rep,
        ggml_cuda_gdn_gate_fusion gf) {
#if NV130 || NV134
    constexpr int S_v            = 128;
    constexpr int cols_per_warp  = 2;
    constexpr int lanes_per_col  = 16;
    constexpr int pairs_per_lane = 4;

    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;

    const int lane        = threadIdx.x;
    const int col_in_warp = lane >> 4;
    const int lane_in_col = lane & 15;
    const int col         = (blockIdx.z * NUM_WARPS + threadIdx.y) * cols_per_warp + col_in_warp;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    const int64_t state_off = (int64_t(sequence) * H + h_idx) * (S_v * S_v) + int64_t(col) * S_v;
    const float2 * cs2 = reinterpret_cast<const float2 *>(curr_state + state_off);
    float2       * st2 = reinterpret_cast<float2 *>(state + state_off);

    float2 s_shard[pairs_per_lane];
#pragma unroll
    for (int r = 0; r < pairs_per_lane; ++r) {
        s_shard[r] = __ldg(cs2 + r * lanes_per_col + lane_in_col);
    }

    __shared__ uint32_t s_pend_flags;
    uint32_t pend_flags = 0u;
    if constexpr (REPLAY) {
        const int     n_r = rep.n_rep[sequence];
        const float * pk  = rep.pk  + int64_t(sequence) * rep.sk3 + int64_t(iq1)   * rep.sk1;
        const float * pv  = rep.pv  + int64_t(sequence) * rep.sv3 + int64_t(h_idx) * rep.sv1;
        const float * pgb = rep.pgb + int64_t(sequence) * rep.sg3 + int64_t(h_idx) * rep.sg1;

        for (int t = 0; t < n_r; ++t) {
            const float2 * pk2 = reinterpret_cast<const float2 *>(pk + int64_t(t) * rep.sk2);
            float2 k_reg[pairs_per_lane];
#pragma unroll
            for (int r = 0; r < pairs_per_lane; ++r) {
                k_reg[r] = __ldg(pk2 + r * lanes_per_col + lane_in_col);
            }
            const float g_val    = expf(__ldg(pgb + int64_t(t) * rep.sg2));
            const float beta_val = __ldg(pgb + int64_t(rep.n_pend + t) * rep.sg2);
            const float v_col    = __ldg(pv + int64_t(t) * rep.sv2 + col);

            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < pairs_per_lane; ++r) {
                kv_shard = fmaf(s_shard[r].x, k_reg[r].x, kv_shard);
                kv_shard = fmaf(s_shard[r].y, k_reg[r].y, kv_shard);
            }
            const float kv_col    = warp_reduce_sum<lanes_per_col>(kv_shard);
            const float delta_col = (v_col - g_val * kv_col) * beta_val;
#pragma unroll
            for (int r = 0; r < pairs_per_lane; ++r) {
                s_shard[r].x = fmaf(g_val, s_shard[r].x, k_reg[r].x * delta_col);
                s_shard[r].y = fmaf(g_val, s_shard[r].y, k_reg[r].y * delta_col);
            }
        }
        if (rep.keep) {
#pragma unroll
            for (int r = 0; r < pairs_per_lane; ++r) {
                st2[r * lanes_per_col + lane_in_col] = s_shard[r];
            }
        }
        if (rep.st[0] != nullptr) {
            if (rep.pend_cnt != nullptr) {
                // Wait for all warps in this CTA to finish reading pk/pgb before signalling completion.
                __syncthreads();
                if (threadIdx.y == 0 && threadIdx.x == 0) {
                    uint32_t fl = 0u;
                    unsigned * cnt_gb = rep.pend_cnt + sequence * H + h_idx;
                    if (atomicAdd(cnt_gb, 1u) == (unsigned) (gridDim.z - 1)) {
                        *cnt_gb = 0u;
                        fl |= 1u;
                    }
                    unsigned * cnt_k = rep.pend_cnt + gridDim.y * H + sequence * neqk1_magic.z + iq1;
                    if (atomicAdd(cnt_k, 1u) == (unsigned) (gridDim.z * rep.k_group - 1)) {
                        *cnt_k = 0u;
                        fl |= 2u;
                    }
                    s_pend_flags = fl;
                }
                __syncthreads();
                pend_flags = s_pend_flags;
            } else {
                pend_flags = (blockIdx.z == 0 ? 1u : 0u) | ((blockIdx.z == 0 && h_idx < neqk1_magic.z) ? 2u : 0u);
            }
        }
    }

    float dt_val = 0.0f;
    float a_sc   = 0.0f;
    if constexpr (FUSE_GATES) {
        dt_val = __ldg(gf.ssm_dt + h_idx);
        a_sc   = __ldg(gf.ssm_a  + h_idx);
    }

    float * attn_data = dst + (int64_t(sequence) * n_tokens * H + h_idx) * S_v;

    for (int t = 0; t < n_tokens; ++t) {
        const int64_t qk_off = int64_t(iq3) * sq3 + int64_t(t) * sq2 + int64_t(iq1) * sq1;
        const float2 * __restrict__ q2  = reinterpret_cast<const float2 *>(q + qk_off);
        const float2 * __restrict__ k2  = reinterpret_cast<const float2 *>(k + qk_off);
        const float  * __restrict__ v_t = v + int64_t(sequence) * sv3 + int64_t(t) * sv2 + int64_t(h_idx) * sv1;

        float2 k_reg[pairs_per_lane];
        float2 q_reg[pairs_per_lane];
#pragma unroll
        for (int r = 0; r < pairs_per_lane; ++r) {
            k_reg[r] = __ldg(k2 + r * lanes_per_col + lane_in_col);
            if constexpr (PROLOGUE) {
                q_reg[r] = __ldg(q2 + r * lanes_per_col + lane_in_col);
            }
        }

        float g_raw;
        float beta_val;
        if constexpr (FUSE_GATES) {
            const float a_in = __ldg(gf.alpha_raw + int64_t(sequence) * gf.sa_s + int64_t(t) * gf.sa_t + int64_t(h_idx) * gf.sa_h);
            const float ab   = a_in + dt_val;
            const float sp   = (ab > 20.0f) ? ab : log1pf(expf(ab));
            g_raw            = sp * a_sc;
            const float b_in = __ldg(gf.beta_raw + int64_t(sequence) * gf.sb_s + int64_t(t) * gf.sb_t + int64_t(h_idx) * gf.sb_h);
            beta_val         = 1.0f / (1.0f + expf(-b_in));
        } else {
            const int64_t gb_off = int64_t(sequence) * sb3 + int64_t(t) * sb2 + int64_t(h_idx) * sb1;
            g_raw    = __ldg(g + gb_off);
            beta_val = __ldg(beta + gb_off);
        }
        if constexpr (PROLOGUE) {
            float k_ss = 0.0f;
            float q_ss = 0.0f;
#pragma unroll
            for (int r = 0; r < pairs_per_lane; ++r) {
                k_ss = fmaf(k_reg[r].x, k_reg[r].x, fmaf(k_reg[r].y, k_reg[r].y, k_ss));
                q_ss = fmaf(q_reg[r].x, q_reg[r].x, fmaf(q_reg[r].y, q_reg[r].y, q_ss));
            }
            k_ss = warp_reduce_sum<lanes_per_col>(k_ss);
            q_ss = warp_reduce_sum<lanes_per_col>(q_ss);
            const float sk = rsqrtf(k_ss * (1.0f / 128.0f) + rep.eps) * rep.qk_scale;
            const float sq = rsqrtf(q_ss * (1.0f / 128.0f) + rep.eps) * rep.qk_scale;
#pragma unroll
            for (int r = 0; r < pairs_per_lane; ++r) {
                k_reg[r].x *= sk; k_reg[r].y *= sk;
                q_reg[r].x *= sq; q_reg[r].y *= sq;
            }
            beta_val = 1.0f / (1.0f + expf(-beta_val));
            const float alpha = g_raw + __ldg(rep.dt + h_idx);
            g_raw = ((alpha > 20.0f) ? alpha : log1pf(expf(alpha))) * __ldg(rep.a + h_idx);
        }
        const float g_val = expf(g_raw);
        const float v_col = __ldg(v_t + col);

        if constexpr (REPLAY) {
            if (rep.st[0] != nullptr) {
                const bool first_lane = (threadIdx.y == 0 && col_in_warp == 0);
                if (first_lane && (pend_flags & 2u)) {
                    float2 * dk2 = reinterpret_cast<float2 *>(
                        rep.st[0] + int64_t(sequence) * rep.st3[0] + int64_t(t) * rep.st2[0] + int64_t(iq1) * S_v);
#pragma unroll
                    for (int r = 0; r < pairs_per_lane; ++r) {
                        dk2[r * lanes_per_col + lane_in_col] = k_reg[r];
                    }
                }
                if (lane_in_col == 0) {
                    rep.st[1][int64_t(sequence) * rep.st3[1] + int64_t(t) * rep.st2[1] + int64_t(h_idx) * S_v + col] = v_col;
                }
                if (first_lane && lane_in_col == 0 && (pend_flags & 1u)) {
                    rep.st[2][int64_t(sequence) * rep.st3[2] + int64_t(t) * rep.st2[2] + h_idx] = g_raw;
                    rep.st[3][int64_t(sequence) * rep.st3[3] + int64_t(t) * rep.st2[3] + h_idx] = beta_val;
                }
            }
        }

        float kv_shard = 0.0f;
#pragma unroll
        for (int r = 0; r < pairs_per_lane; ++r) {
            kv_shard = fmaf(s_shard[r].x, k_reg[r].x, kv_shard);
            kv_shard = fmaf(s_shard[r].y, k_reg[r].y, kv_shard);
        }
        const float kv_col    = warp_reduce_sum<lanes_per_col>(kv_shard);
        const float delta_col = (v_col - g_val * kv_col) * beta_val;

        float attn_partial = 0.0f;
#pragma unroll
        for (int r = 0; r < pairs_per_lane; ++r) {
            const int idx = r * lanes_per_col + lane_in_col;
            s_shard[r].x = fmaf(g_val, s_shard[r].x, k_reg[r].x * delta_col);
            s_shard[r].y = fmaf(g_val, s_shard[r].y, k_reg[r].y * delta_col);
            const float2 qv = PROLOGUE ? q_reg[r] : __ldg(q2 + idx);
            attn_partial = fmaf(s_shard[r].x, qv.x, attn_partial);
            attn_partial = fmaf(s_shard[r].y, qv.y, attn_partial);
        }

        const float attn_col = warp_reduce_sum<lanes_per_col, true>(attn_partial);
        if (lane_in_col == 0) {
            attn_data[col] = attn_col * scale;
        }
        attn_data += S_v * H;
    }

    if (!(REPLAY && rep.keep)) {
#pragma unroll
        for (int r = 0; r < pairs_per_lane; ++r) {
            st2[r * lanes_per_col + lane_in_col] = s_shard[r];
        }
    }
#else
    GGML_UNUSED_VARS(q, k, v, g, beta, curr_state, dst, state, H, n_tokens, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, rep, gf);
#endif
}

// NV130 fused ssm_conv_state/hist + q/k rms_norm+scale + alpha/beta gates + gated_delta_net (N=1..8).
// 256 threads/CTA (8 warps = 16 V-cols/CTA), grid=(H, n_seqs, 8): 1 thread per Q/K channel (256=128+128),
// 1 half-warp per V-col (exclusive V-state ownership), last-CTA-retires Q/K conv-state write (zero spin-wait).
template <bool REPLAY, bool HAS_COLS>
#if NV130
__launch_bounds__(256, REPLAY ? 3 : 4)
#else
__launch_bounds__(256, 2)
#endif
static __global__ void gdn_conv_small_n_f2_sm60(
        const float * __restrict__ g,
        const float * __restrict__ beta,
        const float *              curr_state,
        float       * __restrict__ dst,
        float       *              state,
        const float * __restrict__ conv_w,
        unsigned    *              cnt_qk,
        int64_t       H,
        int64_t       neqk1,
        int64_t       n_tokens,
        int64_t       sb1,
        int64_t       sb2,
        int64_t       sb3,
        const uint3   neqk1_magic,
        unsigned      n_ctas_per_qk,
        float         scale,
        const gdn_replay_args rep,
        const ggml_cuda_ssm_conv_state conv) {
#if NV130
    constexpr int S_v            = 128;
    constexpr int NUM_WARPS      = 8;
    constexpr int cols_per_warp  = 2;
    constexpr int lanes_per_col  = 16;
    constexpr int pairs_per_lane = 4;

    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;
    const int      lane     = threadIdx.x;
    const int      ty       = threadIdx.y;
    const int      tid      = ty * 32 + lane;
    const int      col_in_warp = lane >> 4;
    const int      lane_in_col = lane & 15;
    const int      col         = (blockIdx.z * NUM_WARPS + ty) * cols_per_warp + col_in_warp;
    const uint32_t iq1         = fastmodulo(h_idx, neqk1_magic);

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_ss[8];
    __shared__ float s_xqk[3][256];
    __shared__ float s_xv[3][16];
    __shared__ int   s_is_last_qk;

    const int64_t state_off = (int64_t(sequence) * H + h_idx) * (S_v * S_v) + int64_t(col) * S_v;
    const float2 * cs2 = reinterpret_cast<const float2 *>(curr_state + state_off);
    float2       * st2 = reinterpret_cast<float2 *>(state + state_off);

    float2 s_shard[pairs_per_lane];
#pragma unroll
    for (int r = 0; r < pairs_per_lane; ++r) {
        s_shard[r] = __ldg(cs2 + r * lanes_per_col + lane_in_col);
    }

    __shared__ uint32_t s_pend_flags;
    uint32_t pend_flags = 0u;
    if constexpr (REPLAY) {
        const int     n_r = rep.n_rep[sequence];
        const float * pk  = rep.pk  + int64_t(sequence) * rep.sk3 + int64_t(iq1)   * rep.sk1;
        const float * pv  = rep.pv  + int64_t(sequence) * rep.sv3 + int64_t(h_idx) * rep.sv1;
        const float * pgb = rep.pgb + int64_t(sequence) * rep.sg3 + int64_t(h_idx) * rep.sg1;

        for (int t = 0; t < n_r; ++t) {
            const float2 * pk2 = reinterpret_cast<const float2 *>(pk + int64_t(t) * rep.sk2);
            float2 k_reg[pairs_per_lane];
#pragma unroll
            for (int r = 0; r < pairs_per_lane; ++r) {
                k_reg[r] = __ldg(pk2 + r * lanes_per_col + lane_in_col);
            }
            const float g_val    = expf(__ldg(pgb + int64_t(t) * rep.sg2));
            const float beta_val = __ldg(pgb + int64_t(rep.n_pend + t) * rep.sg2);
            const float v_col    = __ldg(pv + int64_t(t) * rep.sv2 + col);

            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < pairs_per_lane; ++r) {
                kv_shard = fmaf(s_shard[r].x, k_reg[r].x, kv_shard);
                kv_shard = fmaf(s_shard[r].y, k_reg[r].y, kv_shard);
            }
            const float kv_col    = warp_reduce_sum<lanes_per_col>(kv_shard);
            const float delta_col = (v_col - g_val * kv_col) * beta_val;
#pragma unroll
            for (int r = 0; r < pairs_per_lane; ++r) {
                s_shard[r].x = fmaf(g_val, s_shard[r].x, k_reg[r].x * delta_col);
                s_shard[r].y = fmaf(g_val, s_shard[r].y, k_reg[r].y * delta_col);
            }
        }
        if (rep.keep) {
#pragma unroll
            for (int r = 0; r < pairs_per_lane; ++r) {
                st2[r * lanes_per_col + lane_in_col] = s_shard[r];
            }
        }
        if (rep.st[0] != nullptr) {
            if (rep.pend_cnt != nullptr) {
                // Wait for all warps in this CTA to finish reading pk/pgb before signalling completion.
                __syncthreads();
                if (threadIdx.y == 0 && threadIdx.x == 0) {
                    uint32_t fl = 0u;
                    unsigned * cnt_gb = rep.pend_cnt + sequence * H + h_idx;
                    if (atomicAdd(cnt_gb, 1u) == (unsigned) (gridDim.z - 1)) {
                        *cnt_gb = 0u;
                        fl |= 1u;
                    }
                    unsigned * cnt_k = rep.pend_cnt + gridDim.y * H + sequence * neqk1_magic.z + iq1;
                    if (atomicAdd(cnt_k, 1u) == (unsigned) (gridDim.z * rep.k_group - 1)) {
                        *cnt_k = 0u;
                        fl |= 2u;
                    }
                    s_pend_flags = fl;
                }
                __syncthreads();
                pend_flags = s_pend_flags;
            } else {
                pend_flags = (blockIdx.z == 0 ? 1u : 0u) | ((blockIdx.z == 0 && h_idx < neqk1_magic.z) ? 2u : 0u);
            }
        }
    }

    // Conv channel indices: Q=[0..neqk1*128), K=[neqk1*128..2*neqk1*128), V=[2*neqk1*128..).
    const int64_t c_qk  = (tid < 128) ? (int64_t(iq1) * 128 + tid) : (int64_t(neqk1 + iq1) * 128 + (tid - 128));
    const int64_t c_v   = int64_t(2 * neqk1 + h_idx) * 128 + col;
    const int     hw_id = ty * 2 + col_in_warp;

    {
        const float * s_qk_seq = conv.state + int64_t(sequence) * conv.state_ss + c_qk * conv.state_sc;
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int64_t jc = HAS_COLS ? conv.cols[int64_t(sequence) * conv.cols_ss + j] : j;
            s_xqk[j][tid] = __ldg(s_qk_seq + jc * conv.state_sj);
        }
        if (lane_in_col == 0) {
            const float * s_v_seq = conv.state + int64_t(sequence) * conv.state_ss + c_v * conv.state_sc;
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                const int64_t jc = HAS_COLS ? conv.cols[int64_t(sequence) * conv.cols_ss + j] : j;
                s_xv[j][hw_id] = __ldg(s_v_seq + jc * conv.state_sj);
            }
        }
    }
    const float * x_qk_seq = conv.x + int64_t(sequence) * conv.x_ss + c_qk;
    const float * x_v_seq  = conv.x + int64_t(sequence) * conv.x_ss + c_v;
    const float dt_val     = __ldg(rep.dt + h_idx);
    const float a_sc       = __ldg(rep.a  + h_idx);
    float * attn_data      = dst + (int64_t(sequence) * n_tokens * H + h_idx) * S_v;

    for (int t = 0; t < n_tokens; ++t) {
        const float4 w_qk = __ldg(reinterpret_cast<const float4 *>(conv_w) + c_qk);
        const float  x0   = s_xqk[0][tid];
        const float  x1   = s_xqk[1][tid];
        const float  x2   = s_xqk[2][tid];
        const float  x3   = __ldg(x_qk_seq + int64_t(t) * conv.x_st);
        if (t + 1 < n_tokens) {
            s_xqk[0][tid] = x1;
            s_xqk[1][tid] = x2;
            s_xqk[2][tid] = x3;
        }
        float sumf = 0.0f;
        sumf += x0 * w_qk.x;
        sumf += x1 * w_qk.y;
        sumf += x2 * w_qk.z;
        sumf += x3 * w_qk.w;
        const float qk_val = sumf / (1.0f + expf(-sumf));
        if (tid < 128) {
            s_q[tid] = qk_val;
        } else {
            s_k[tid - 128] = qk_val;
        }
        const float wss = warp_reduce_sum<32>(qk_val * qk_val);
        if (lane == 0) {
            s_ss[ty] = wss;
        }

        float v_col = 0.0f;
        if (lane_in_col == 0) {
            const float4 w_v = __ldg(reinterpret_cast<const float4 *>(conv_w) + c_v);
            const float  vx0 = s_xv[0][hw_id];
            const float  vx1 = s_xv[1][hw_id];
            const float  vx2 = s_xv[2][hw_id];
            const float  vx3 = __ldg(x_v_seq + int64_t(t) * conv.x_st);
            if (t + 1 < n_tokens) {
                s_xv[0][hw_id] = vx1;
                s_xv[1][hw_id] = vx2;
                s_xv[2][hw_id] = vx3;
            }
            float sv = 0.0f;
            sv += vx0 * w_v.x;
            sv += vx1 * w_v.y;
            sv += vx2 * w_v.z;
            sv += vx3 * w_v.w;
            v_col = sv / (1.0f + expf(-sv));
        }

        __syncthreads();

        const float q_ss = (s_ss[0] + s_ss[1]) + (s_ss[2] + s_ss[3]);
        const float k_ss = (s_ss[4] + s_ss[5]) + (s_ss[6] + s_ss[7]);
        const float sq   = rsqrtf(q_ss * (1.0f / 128.0f) + rep.eps) * rep.qk_scale;
        const float sk   = rsqrtf(k_ss * (1.0f / 128.0f) + rep.eps) * rep.qk_scale;

        const float2 * s_q2 = reinterpret_cast<const float2 *>(s_q);
        const float2 * s_k2 = reinterpret_cast<const float2 *>(s_k);
        float2 k_reg[pairs_per_lane];
#pragma unroll
        for (int r = 0; r < pairs_per_lane; ++r) {
            const float2 kv = s_k2[r * lanes_per_col + lane_in_col];
            k_reg[r] = make_float2(kv.x * sk, kv.y * sk);
        }
        v_col = __shfl_sync(0xffffffffu, v_col, col_in_warp * 16);

        const int64_t gb_off = int64_t(sequence) * sb3 + int64_t(t) * sb2 + int64_t(h_idx) * sb1;
        const float   alpha  = __ldg(g + gb_off) + dt_val;
        const float   g_raw  = ((alpha > 20.0f) ? alpha : log1pf(expf(alpha))) * a_sc;
        const float   g_val  = expf(g_raw);
        const float   beta_val = 1.0f / (1.0f + expf(-__ldg(beta + gb_off)));

        if constexpr (REPLAY) {
            if (rep.st[0] != nullptr) {
                const bool first = (blockIdx.z == 0 && ty == 0 && col_in_warp == 0);
                if (first && h_idx < neqk1_magic.z) {
                    float2 * dk2 = reinterpret_cast<float2 *>(
                        rep.st[0] + int64_t(sequence) * rep.st3[0] + int64_t(t) * rep.st2[0] + int64_t(h_idx) * S_v);
#pragma unroll
                    for (int r = 0; r < pairs_per_lane; ++r) {
                        dk2[r * lanes_per_col + lane_in_col] = k_reg[r];
                    }
                }
                if (lane_in_col == 0) {
                    rep.st[1][int64_t(sequence) * rep.st3[1] + int64_t(t) * rep.st2[1] + int64_t(h_idx) * S_v + col] = v_col;
                }
                if (first && lane_in_col == 0) {
                    rep.st[2][int64_t(sequence) * rep.st3[2] + int64_t(t) * rep.st2[2] + h_idx] = g_raw;
                    rep.st[3][int64_t(sequence) * rep.st3[3] + int64_t(t) * rep.st2[3] + h_idx] = beta_val;
                }
            }
        }

        float kv_shard = 0.0f;
#pragma unroll
        for (int r = 0; r < pairs_per_lane; ++r) {
            kv_shard = fmaf(s_shard[r].x, k_reg[r].x, kv_shard);
            kv_shard = fmaf(s_shard[r].y, k_reg[r].y, kv_shard);
        }
        const float kv_col    = warp_reduce_sum<lanes_per_col>(kv_shard);
        const float delta_col = (v_col - g_val * kv_col) * beta_val;

        float attn_partial = 0.0f;
#pragma unroll
        for (int r = 0; r < pairs_per_lane; ++r) {
            const int idx = r * lanes_per_col + lane_in_col;
            s_shard[r].x = fmaf(g_val, s_shard[r].x, k_reg[r].x * delta_col);
            s_shard[r].y = fmaf(g_val, s_shard[r].y, k_reg[r].y * delta_col);
            const float2 qv = s_q2[idx];
            attn_partial = fmaf(s_shard[r].x, qv.x * sq, attn_partial);
            attn_partial = fmaf(s_shard[r].y, qv.y * sq, attn_partial);
        }

        const float attn_col = warp_reduce_sum<lanes_per_col, true>(attn_partial);
        if (lane_in_col == 0) {
            attn_data[col] = attn_col * scale;
        }
        attn_data += S_v * H;

        if (t + 1 < n_tokens) {
            __syncthreads();
        }
    }

    if (!(REPLAY && rep.keep)) {
#pragma unroll
        for (int r = 0; r < pairs_per_lane; ++r) {
            st2[r * lanes_per_col + lane_in_col] = s_shard[r];
        }
    }

    // Write V conv state (each V channel owned exclusively by 1 half-warp).
    if (lane_in_col == 0) {
        const float * s_v_seq = conv.state + int64_t(sequence) * conv.state_ss + c_v * conv.state_sc;
        float win_s[3];
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int64_t jc = HAS_COLS ? conv.cols[int64_t(sequence) * conv.cols_ss + j] : j;
            win_s[j] = s_v_seq[jc * conv.state_sj];
        }
        float * st_v = conv.store + int64_t(sequence) * conv.store_ss + c_v * conv.store_sc;
        const int64_t first = 3 + n_tokens - conv.n_dst;
        for (int64_t k = 0; k < conv.n_dst; ++k) {
            const int64_t idx = first + k;
            st_v[k * conv.store_sj] = (idx < 3) ? win_s[idx] : x_v_seq[(idx - 3) * conv.x_st];
        }
    }

    // Last retiring CTA per (sequence, iq1) writes Q and K conv state (all CTAs have already read conv.state).
    if (tid == 0) {
        const unsigned old = atomicAdd(cnt_qk + int64_t(sequence) * neqk1 + iq1, 1u);
        const bool last = (old + 1u == n_ctas_per_qk);
        if (last) {
            cnt_qk[int64_t(sequence) * neqk1 + iq1] = 0u;
        }
        s_is_last_qk = last ? 1 : 0;
    }
    __syncthreads();
    if (s_is_last_qk) {
        const float * s_qk_seq = conv.state + int64_t(sequence) * conv.state_ss + c_qk * conv.state_sc;
        float win_s[3];
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int64_t jc = HAS_COLS ? conv.cols[int64_t(sequence) * conv.cols_ss + j] : j;
            win_s[j] = s_qk_seq[jc * conv.state_sj];
        }
        float * st_qk = conv.store + int64_t(sequence) * conv.store_ss + c_qk * conv.store_sc;
        const int64_t first = 3 + n_tokens - conv.n_dst;
        for (int64_t k = 0; k < conv.n_dst; ++k) {
            const int64_t idx = first + k;
            st_qk[k * conv.store_sj] = (idx < 3) ? win_s[idx] : x_qk_seq[(idx - 3) * conv.x_st];
        }
    }
#else
    GGML_UNUSED_VARS(g, beta, curr_state, dst, state, conv_w, cnt_qk, H, neqk1, n_tokens, sb1, sb2, sb3, neqk1_magic, n_ctas_per_qk, scale, rep, conv);
#endif
}

// Fast N=1, !REPLAY, !HAS_COLS specialization: zero s_xqk/s_xv SMEM, overlapped s_shard LDG + atomic retire,
// single-pass V conv-state update. 8 warps/CTA (b=256, 8 CTAs/head = 1 thread per Q/K channel).
#if NV130
__launch_bounds__(256, 4)
#else
__launch_bounds__(256, 2)
#endif
static __global__ void gdn_conv_n1_f2_sm60(
        const float * __restrict__ g,
        const float * __restrict__ beta,
        const float *              curr_state,
        float       * __restrict__ dst,
        float       *              state,
        const float * __restrict__ conv_w,
        unsigned    *              cnt_qk,
        int64_t       H,
        int64_t       neqk1,
        int64_t       sb1,
        int64_t       sb3,
        const uint3   neqk1_magic,
        unsigned      n_ctas_per_qk,
        float         scale,
        const gdn_replay_args rep,
        const ggml_cuda_ssm_conv_state conv) {
#if NV130
    constexpr int S_v            = 128;
    constexpr int NUM_WARPS      = 8;
    constexpr int cols_per_warp  = 2;
    constexpr int lanes_per_col  = 16;
    constexpr int pairs_per_lane = 4;

    const uint32_t h_idx       = blockIdx.x;
    const uint32_t sequence    = blockIdx.y;
    const int      lane        = threadIdx.x;
    const int      ty          = threadIdx.y;
    const int      tid         = ty * 32 + lane;
    const int      col_in_warp = lane >> 4;
    const int      lane_in_col = lane & 15;
    const int      col         = (blockIdx.z * NUM_WARPS + ty) * cols_per_warp + col_in_warp;
    const uint32_t iq1         = fastmodulo(h_idx, neqk1_magic);

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_ss[8];
    __shared__ int   s_is_last_qk;

    // Issue HBM2 state loads first so conv + BAR hides their ~400-cycle latency.
    const int64_t  state_off = (int64_t(sequence) * H + h_idx) * (S_v * S_v) + int64_t(col) * S_v;
    const float2 * cs2       = reinterpret_cast<const float2 *>(curr_state + state_off);
    float2       * st2       = reinterpret_cast<float2 *>(state + state_off);
    float2 s_shard[pairs_per_lane];
#pragma unroll
    for (int r = 0; r < pairs_per_lane; ++r) {
        s_shard[r] = __ldg(cs2 + r * lanes_per_col + lane_in_col);
    }

    const int64_t c_v = int64_t(2 * neqk1 + h_idx) * 128 + col;
    float v_col = 0.0f;
    if (lane_in_col == 0) {
        const float4  w_v     = __ldg(reinterpret_cast<const float4 *>(conv_w) + c_v);
        const float * s_v_seq = conv.state + int64_t(sequence) * conv.state_ss + c_v * conv.state_sc;
        const float   vx0     = __ldg(s_v_seq);
        const float   vx1     = __ldg(s_v_seq + conv.state_sj);
        const float   vx2     = __ldg(s_v_seq + 2 * conv.state_sj);
        const float   vx3     = __ldg(conv.x + int64_t(sequence) * conv.x_ss + c_v);
        float sv = 0.0f;
        sv += vx0 * w_v.x;
        sv += vx1 * w_v.y;
        sv += vx2 * w_v.z;
        sv += vx3 * w_v.w;
        v_col = sv / (1.0f + expf(-sv));
        float * st_v = conv.store + int64_t(sequence) * conv.store_ss + c_v * conv.store_sc;
        st_v[0]                 = vx1;
        st_v[conv.store_sj]     = vx2;
        st_v[2 * conv.store_sj] = vx3;
    }

    const int64_t c_qk     = (tid < 128) ? (int64_t(iq1) * 128 + tid) : (int64_t(neqk1 + iq1) * 128 + (tid - 128));
    const float4  w_qk     = __ldg(reinterpret_cast<const float4 *>(conv_w) + c_qk);
    const float * s_qk_seq = conv.state + int64_t(sequence) * conv.state_ss + c_qk * conv.state_sc;
    const float   x0       = __ldg(s_qk_seq);
    const float   x1       = __ldg(s_qk_seq + conv.state_sj);
    const float   x2       = __ldg(s_qk_seq + 2 * conv.state_sj);
    const float   x3       = __ldg(conv.x + int64_t(sequence) * conv.x_ss + c_qk);
    float sumf = 0.0f;
    sumf += x0 * w_qk.x;
    sumf += x1 * w_qk.y;
    sumf += x2 * w_qk.z;
    sumf += x3 * w_qk.w;
    const float qk_val = sumf / (1.0f + expf(-sumf));
    if (tid < 128) {
        s_q[tid] = qk_val;
    } else {
        s_k[tid - 128] = qk_val;
    }
    const float wss = warp_reduce_sum<32>(qk_val * qk_val);
    if (lane == 0) {
        s_ss[ty] = wss;
    }

    __syncthreads();

    // All threads in this CTA have already read conv.state; issue retire atomic now so GDN hides it.
    if (tid == 0) {
        const unsigned old = atomicAdd(cnt_qk + int64_t(sequence) * neqk1 + iq1, 1u);
        const bool last = (old + 1u == n_ctas_per_qk);
        if (last) {
            cnt_qk[int64_t(sequence) * neqk1 + iq1] = 0u;
        }
        s_is_last_qk = last ? 1 : 0;
    }

    const float q_ss = (s_ss[0] + s_ss[1]) + (s_ss[2] + s_ss[3]);
    const float k_ss = (s_ss[4] + s_ss[5]) + (s_ss[6] + s_ss[7]);
    const float sq   = rsqrtf(q_ss * (1.0f / 128.0f) + rep.eps) * rep.qk_scale;
    const float sk   = rsqrtf(k_ss * (1.0f / 128.0f) + rep.eps) * rep.qk_scale;

    const float2 * s_q2 = reinterpret_cast<const float2 *>(s_q);
    const float2 * s_k2 = reinterpret_cast<const float2 *>(s_k);
    float2 k_reg[pairs_per_lane];
#pragma unroll
    for (int r = 0; r < pairs_per_lane; ++r) {
        const float2 kv = s_k2[r * lanes_per_col + lane_in_col];
        k_reg[r] = make_float2(kv.x * sk, kv.y * sk);
    }
    v_col = __shfl_sync(0xffffffffu, v_col, col_in_warp * 16);

    const int64_t gb_off   = int64_t(sequence) * sb3 + int64_t(h_idx) * sb1;
    const float   alpha    = __ldg(g + gb_off) + __ldg(rep.dt + h_idx);
    const float   g_val    = expf(((alpha > 20.0f) ? alpha : log1pf(expf(alpha))) * __ldg(rep.a + h_idx));
    const float   beta_val = 1.0f / (1.0f + expf(-__ldg(beta + gb_off)));

    float kv_shard = 0.0f;
#pragma unroll
    for (int r = 0; r < pairs_per_lane; ++r) {
        kv_shard = fmaf(s_shard[r].x, k_reg[r].x, kv_shard);
        kv_shard = fmaf(s_shard[r].y, k_reg[r].y, kv_shard);
    }
    const float kv_col    = warp_reduce_sum<lanes_per_col>(kv_shard);
    const float delta_col = (v_col - g_val * kv_col) * beta_val;

    float attn_partial = 0.0f;
#pragma unroll
    for (int r = 0; r < pairs_per_lane; ++r) {
        const int idx = r * lanes_per_col + lane_in_col;
        s_shard[r].x = fmaf(g_val, s_shard[r].x, k_reg[r].x * delta_col);
        s_shard[r].y = fmaf(g_val, s_shard[r].y, k_reg[r].y * delta_col);
        st2[idx]     = s_shard[r];
        const float2 qv = s_q2[idx];
        attn_partial = fmaf(s_shard[r].x, qv.x * sq, attn_partial);
        attn_partial = fmaf(s_shard[r].y, qv.y * sq, attn_partial);
    }
    const float attn_col = warp_reduce_sum<lanes_per_col, true>(attn_partial);
    if (lane_in_col == 0) {
        dst[(int64_t(sequence) * H + h_idx) * S_v + col] = attn_col * scale;
    }

    __syncthreads();
    if (s_is_last_qk) {
        const float w1 = s_qk_seq[conv.state_sj];
        const float w2 = s_qk_seq[2 * conv.state_sj];
        const float w3 = conv.x[int64_t(sequence) * conv.x_ss + c_qk];
        float * st = conv.store + int64_t(sequence) * conv.store_ss + c_qk * conv.store_sc;
        st[0]                 = w1;
        st[conv.store_sj]     = w2;
        st[2 * conv.store_sj] = w3;
    }
#else
    GGML_UNUSED_VARS(g, beta, curr_state, dst, state, conv_w, cnt_qk, H, neqk1, sb1, sb3, neqk1_magic, n_ctas_per_qk, scale, rep, conv);
#endif
}

// NV130 (sm_60) & NV134 (sm_61) pure-FP32 chunked WY prefill kernel for S_v=128, !KDA, !keep_rs.
// Processes C=16 tokens per chunk over V value columns per block using 4-pass D_tile=32 staging
// and register-resident base_out.
// THREE_SLICE=false: V=64 (2 blocks/head -> 32 blocks for H=16, 48 blocks for H=24).
// THREE_SLICE=true:  3 uneven slices V=(48,40,40) (3 blocks/head -> 48 blocks for H=16, <=56 SMs, 1 CTA/SM).
template <bool THREE_SLICE>
static __global__ void __launch_bounds__(256, 2)
gdn_chunked_f32_sm60(const float * __restrict__ q,
                     const float * __restrict__ k,
                     const float * __restrict__ v,
                     const float * __restrict__ g,
                     const float * __restrict__ beta,
                     const float * __restrict__ curr_state,
                     float * __restrict__       dst,
                     float * __restrict__       state_out,
                     int64_t                    H,
                     int64_t                    n_tokens,
                     int64_t                    sq1,
                     int64_t                    sq2,
                     int64_t                    sq3,
                     int64_t                    sv1,
                     int64_t                    sv2,
                     int64_t                    sv3,
                     int64_t                    sb1,
                     int64_t                    sb2,
                     int64_t                    sb3,
                     const uint3                neqk1_magic,
                     const uint3                rq3_magic,
                     float                      scale) {
#if NV130 || NV134
    constexpr int D   = 128;
    constexpr int C   = 16;
    constexpr int V   = THREE_SLICE ? 48 : 64; // max V columns per CTA
    constexpr int NV  = V / 8;                 // 6 (3-slice) or 8 (2-slice) rows per warp
    constexpr int NVP = V / 16;                // 3 (3-slice) or 4 (2-slice) tiles per thread in step 2b/5

    struct alignas(16) smem_t {
        float Q_f[C][130]; // float2-aligned, stride 130 (2 mod 32) -> bank-conflict-free LDS.64
        float K_f[C][130];
        union {
            float S_f[V][34]; // stride 34 (2 mod 32) -> bank-conflict-free LDS.64
            struct {
                float W[C][C];
                float U[C][V];
            } post;
        } scratch;
        float A[C][C];
        float P[C][C];
        float delta[C][V];
        float prefix[C];
        float beta_s[C];
    };
    __shared__ smem_t s;

    const int lane = threadIdx.x; // 0..31
    const int warp = threadIdx.y; // 0..7

    const int slice = blockIdx.x; // 0..1 (2-slice) or 0..2 (3-slice)
    const int h     = blockIdx.y;
    const int seq   = blockIdx.z;
    const int v0    = THREE_SLICE ? (slice == 0 ? 0 : (slice == 1 ? 48 : 88)) : (slice * 64);
    const int v_len = THREE_SLICE ? (slice == 0 ? 48 : 40) : 64;

    const uint32_t iq1 = fastmodulo((uint32_t) h, neqk1_magic);
    const uint32_t iq3 = fastdiv((uint32_t) seq, rq3_magic);

    const int64_t soff   = ((int64_t) seq * H + h) * D * D;
    const float * q_base = q + (int64_t) iq3 * sq3 + (int64_t) iq1 * sq1 + lane * 4;
    const float * k_base = k + (int64_t) iq3 * sq3 + (int64_t) iq1 * sq1 + lane * 4;
    const float * v_base = v + (int64_t) seq * sv3 + (int64_t) h * sv1 + v0;
    const float * g_base = g + (int64_t) seq * sb3 + (int64_t) h * sb1;
    const float * b_base = beta + (int64_t) seq * sb3 + (int64_t) h * sb1;
    float *       out    = dst + ((int64_t) seq * n_tokens * H + h) * D + v0;

    // Persistent 4xNV FP32 state tile: d = lane*4..lane*4+3, vc = warp*NV..warp*NV+NV-1.
    const int sd = lane * 4;
    const int sv = warp * NV;
    float st[NV][4];
    {
        const float * s_in = curr_state + soff;
        const bool s_in_aligned = ((((uintptr_t) s_in) & 15) == 0);
#pragma unroll
        for (int c = 0; c < NV; ++c) {
            if (!THREE_SLICE || sv + c < v_len) {
                const float * p = s_in + (v0 + sv + c) * D + sd;
                if (s_in_aligned) {
                    const float4 f4 = *reinterpret_cast<const float4 *>(p);
                    st[c][0] = f4.x; st[c][1] = f4.y; st[c][2] = f4.z; st[c][3] = f4.w;
                } else {
                    st[c][0] = p[0]; st[c][1] = p[1]; st[c][2] = p[2]; st[c][3] = p[3];
                }
            } else {
                st[c][0] = 0.0f; st[c][1] = 0.0f; st[c][2] = 0.0f; st[c][3] = 0.0f;
            }
        }
    }

    const bool is_q = (warp >= 4);
    const int  w4   = warp & 3;
    const int  pt0  = 2 * (w4 * 2 + (lane >> 4));
    const int  pt1  = pt0 + 1;
    const int  vc0  = lane & 15;

    for (int64_t t0 = 0; t0 < n_tokens; t0 += C) {
        const int valid = (int) min((int64_t) C, n_tokens - t0);

        // 1. Load Q[16, 128] and K[16, 128] into FP32 smem.
#pragma unroll 1
        for (int j = 0; j < 2; ++j) {
            const int t = warp + j * 8;
            float4 fq = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 fk = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (t < valid) {
                const float * qp = q_base + (t0 + t) * sq2;
                const float * kp = k_base + (t0 + t) * sq2;
                if (((((uintptr_t) qp) | ((uintptr_t) kp)) & 15) == 0) {
                    fq = *reinterpret_cast<const float4 *>(qp);
                    fk = *reinterpret_cast<const float4 *>(kp);
                } else {
                    fq = make_float4(qp[0], qp[1], qp[2], qp[3]);
                    fk = make_float4(kp[0], kp[1], kp[2], kp[3]);
                }
            }
            *reinterpret_cast<float2 *>(&s.Q_f[t][sd + 0]) = make_float2(fq.x, fq.y);
            *reinterpret_cast<float2 *>(&s.Q_f[t][sd + 2]) = make_float2(fq.z, fq.w);
            *reinterpret_cast<float2 *>(&s.K_f[t][sd + 0]) = make_float2(fk.x, fk.y);
            *reinterpret_cast<float2 *>(&s.K_f[t][sd + 2]) = make_float2(fk.z, fk.w);
        }

        // Prefix sum of g and load beta (warp 0, lanes 0..15).
        if (warp == 0) {
            float gv = (lane < valid) ? g_base[(t0 + lane) * sb2] : 0.0f;
            const float bv = (lane < valid) ? b_base[(t0 + lane) * sb2] : 0.0f;
#pragma unroll
            for (int off = 1; off < 16; off <<= 1) {
                const float prev = __shfl_up_sync(0xffffffff, gv, off);
                if (lane >= off && lane < 16) {
                    gv += prev;
                }
            }
            if (lane < 16) {
                s.prefix[lane] = gv;
                s.beta_s[lane] = bv;
            }
        }
        __syncthreads();

        // 2a. Gram matrices A (warps 0..3) and P (warps 4..7): 2x2 tile/thread + split-D (32 iters, zero bank conflicts).
        {
            const int d_half = lane >> 4; // 0 -> d=0..63, 1 -> d=64..127
            const int tile   = w4 * 16 + (lane & 15);
            const int r0     = 2 * (tile >> 3);
            const int c0     = 2 * (tile & 7);
            const float2 * a0 = reinterpret_cast<const float2 *>(is_q ? s.Q_f[r0]     : s.K_f[r0])     + d_half * 32;
            const float2 * a1 = reinterpret_cast<const float2 *>(is_q ? s.Q_f[r0 + 1] : s.K_f[r0 + 1]) + d_half * 32;
            const float2 * b0 = reinterpret_cast<const float2 *>(s.K_f[c0])     + d_half * 32;
            const float2 * b1 = reinterpret_cast<const float2 *>(s.K_f[c0 + 1]) + d_half * 32;
            float g00 = 0.0f, g01 = 0.0f, g10 = 0.0f, g11 = 0.0f;
            if (c0 <= r0 + 1) {
#pragma unroll 4
                for (int i = 0; i < 32; ++i) {
                    const float2 av0 = a0[i];
                    const float2 av1 = a1[i];
                    const float2 bv0 = b0[i];
                    const float2 bv1 = b1[i];
                    g00 = fmaf(av0.x, bv0.x, g00); g00 = fmaf(av0.y, bv0.y, g00);
                    g01 = fmaf(av0.x, bv1.x, g01); g01 = fmaf(av0.y, bv1.y, g01);
                    g10 = fmaf(av1.x, bv0.x, g10); g10 = fmaf(av1.y, bv0.y, g10);
                    g11 = fmaf(av1.x, bv1.x, g11); g11 = fmaf(av1.y, bv1.y, g11);
                }
            }
            g00 += __shfl_xor_sync(0xffffffff, g00, 16);
            g01 += __shfl_xor_sync(0xffffffff, g01, 16);
            g10 += __shfl_xor_sync(0xffffffff, g10, 16);
            g11 += __shfl_xor_sync(0xffffffff, g11, 16);
            if (d_half == 0 && c0 <= r0 + 1) {
                const float pr0 = s.prefix[r0];
                const float pr1 = s.prefix[r0 + 1];
                const float pc0 = s.prefix[c0];
                const float pc1 = s.prefix[c0 + 1];
                if (is_q) {
                    if (c0 <= r0) {
                        s.P[r0][c0] = (r0 < valid) ? (g00 * scale * expf(pr0 - pc0)) : 0.0f;
                    }
                    if (c0 + 1 <= r0) {
                        s.P[r0][c0 + 1] = (r0 < valid) ? (g01 * scale * expf(pr0 - pc1)) : 0.0f;
                    }
                    s.P[r0 + 1][c0] = (r0 + 1 < valid) ? (g10 * scale * expf(pr1 - pc0)) : 0.0f;
                    if (c0 + 1 <= r0 + 1) {
                        s.P[r0 + 1][c0 + 1] = (r0 + 1 < valid) ? (g11 * scale * expf(pr1 - pc1)) : 0.0f;
                    }
                } else {
                    const float br0 = s.beta_s[r0];
                    const float br1 = s.beta_s[r0 + 1];
                    if (c0 < r0) {
                        s.A[r0][c0] = (r0 < valid) ? (br0 * g00 * expf(pr0 - pc0)) : 0.0f;
                    }
                    if (c0 + 1 < r0) {
                        s.A[r0][c0 + 1] = (r0 < valid) ? (br0 * g01 * expf(pr0 - pc1)) : 0.0f;
                    }
                    if (c0 < r0 + 1) {
                        s.A[r0 + 1][c0] = (r0 + 1 < valid) ? (br1 * g10 * expf(pr1 - pc0)) : 0.0f;
                    }
                    if (c0 + 1 < r0 + 1) {
                        s.A[r0 + 1][c0 + 1] = (r0 + 1 < valid) ? (br1 * g11 * expf(pr1 - pc1)) : 0.0f;
                    }
                }
            }
        }

        // 2b. Project KS = K@S (warps 0..3) and QS = Q@S (warps 4..7) in 4 D_tile=32 passes, 2xNVP tile/thread.
        float f0[NVP];
        float f1[NVP];
#pragma unroll
        for (int p = 0; p < NVP; ++p) {
            f0[p] = 0.0f;
            f1[p] = 0.0f;
        }
        {
            const float2 * m0p = reinterpret_cast<const float2 *>(is_q ? s.Q_f[pt0] : s.K_f[pt0]);
            const float2 * m1p = reinterpret_cast<const float2 *>(is_q ? s.Q_f[pt1] : s.K_f[pt1]);
            const float2 * sp[NVP];
#pragma unroll
            for (int p = 0; p < NVP; ++p) {
                sp[p] = reinterpret_cast<const float2 *>(s.scratch.S_f[vc0 + p * 16]);
            }

#pragma unroll 1
            for (int pass = 0; pass < 4; ++pass) {
                if ((lane >> 3) == pass) {
                    const int sd_lo = (lane & 7) * 4;
#pragma unroll
                    for (int c = 0; c < NV; ++c) {
                        *reinterpret_cast<float2 *>(&s.scratch.S_f[sv + c][sd_lo + 0]) = make_float2(st[c][0], st[c][1]);
                        *reinterpret_cast<float2 *>(&s.scratch.S_f[sv + c][sd_lo + 2]) = make_float2(st[c][2], st[c][3]);
                    }
                }
                __syncthreads();

                const int m_off = pass * 16;
#pragma unroll 4
                for (int i = 0; i < 16; ++i) {
                    const float2 m0 = m0p[m_off + i];
                    const float2 m1 = m1p[m_off + i];
#pragma unroll
                    for (int p = 0; p < NVP; ++p) {
                        const float2 svp = sp[p][i];
                        f0[p] = fmaf(m0.x, svp.x, f0[p]); f0[p] = fmaf(m0.y, svp.y, f0[p]);
                        f1[p] = fmaf(m1.x, svp.x, f1[p]); f1[p] = fmaf(m1.y, svp.y, f1[p]);
                    }
                }
                __syncthreads();
            }
        }

        // Convert KS -> delta in smem; keep QS * decay * scale (base_out) in f0/f1 registers for warps 4..7.
        {
            const float d0 = expf(s.prefix[pt0]);
            const float d1 = expf(s.prefix[pt1]);
            if (!is_q) {
                const float b0 = s.beta_s[pt0];
                const float b1 = s.beta_s[pt1];
                const float * vp0 = v_base + (t0 + pt0) * sv2 + vc0;
                const float * vp1 = v_base + (t0 + pt1) * sv2 + vc0;
                const bool vld0 = (pt0 < valid);
                const bool vld1 = (pt1 < valid);
#pragma unroll
                for (int p = 0; p < NVP; ++p) {
                    const bool col_ok = !THREE_SLICE || (vc0 + p * 16 < v_len);
                    s.delta[pt0][vc0 + p * 16] = (vld0 && col_ok) ? (b0 * (vp0[p * 16] - d0 * f0[p])) : 0.0f;
                    s.delta[pt1][vc0 + p * 16] = (vld1 && col_ok) ? (b1 * (vp1[p * 16] - d1 * f1[p])) : 0.0f;
                }
            } else {
                const float s0 = (pt0 < valid) ? (d0 * scale) : 0.0f;
                const float s1 = (pt1 < valid) ? (d1 * scale) : 0.0f;
#pragma unroll
                for (int p = 0; p < NVP; ++p) {
                    f0[p] *= s0;
                    f1[p] *= s1;
                }
            }
        }

        // 3. Forward substitution W = (I + A)^-1 (all 16 rows in parallel across 16 half-warps).
        // S_f is dead after Step 2b's final __syncthreads(), so scratch.post.W is safe to write now.
        {
            const int row = warp * 2 + (lane >> 4);
            const int col = lane & 15;
            float x = (col == row) ? 1.0f : ((col < row) ? -s.A[row][col] : 0.0f);
#pragma unroll 1
            for (int pivot = 15; pivot > 0; --pivot) {
                const float xp = __shfl_sync(0xffffffff, x, (lane & 16) | pivot);
                if (pivot < row && col < pivot) {
                    x -= xp * s.A[pivot][col];
                }
            }
            s.scratch.post.W[row][col] = x;
        }
        __syncthreads();

        // 4. U = W @ delta.
        const bool hi_u = (!THREE_SLICE) || (lane < 16);
#pragma unroll 1
        for (int j = 0; j < 2; ++j) {
            const int t = warp * 2 + j;
            float u0 = 0.0f, u1 = 0.0f;
            for (int i = 0; i <= t; ++i) {
                const float wti = s.scratch.post.W[t][i];
                u0 = fmaf(wti, s.delta[i][lane], u0);
                if (hi_u) {
                    u1 = fmaf(wti, s.delta[i][lane + 32], u1);
                }
            }
            s.scratch.post.U[t][lane] = u0;
            if (hi_u) {
                s.scratch.post.U[t][lane + 32] = u1;
            }
        }
        __syncthreads();

        // 5. Output out = base_out + P @ U (warps 4..7 already hold base_out in f0/f1).
        if (is_q) {
            if (pt0 < valid) {
                for (int i = 0; i <= pt0; ++i) {
                    const float pti = s.P[pt0][i];
#pragma unroll
                    for (int p = 0; p < NVP; ++p) {
                        f0[p] = fmaf(pti, s.scratch.post.U[i][vc0 + p * 16], f0[p]);
                    }
                }
                float * op0 = out + (t0 + pt0) * H * D + vc0;
#pragma unroll
                for (int p = 0; p < NVP; ++p) {
                    if (!THREE_SLICE || (vc0 + p * 16 < v_len)) {
                        op0[p * 16] = f0[p];
                    }
                }
            }
            if (pt1 < valid) {
                for (int i = 0; i <= pt1; ++i) {
                    const float pti = s.P[pt1][i];
#pragma unroll
                    for (int p = 0; p < NVP; ++p) {
                        f1[p] = fmaf(pti, s.scratch.post.U[i][vc0 + p * 16], f1[p]);
                    }
                }
                float * op1 = out + (t0 + pt1) * H * D + vc0;
#pragma unroll
                for (int p = 0; p < NVP; ++p) {
                    if (!THREE_SLICE || (vc0 + p * 16 < v_len)) {
                        op1[p * 16] = f1[p];
                    }
                }
            }
        }
        __syncthreads();

        // In-place scale U -> U_dec = U * exp(prefix[valid-1] - prefix[t]).
        const float g_end = s.prefix[valid - 1];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int t = warp * 2 + j;
            const float dec = (t < valid) ? expf(g_end - s.prefix[t]) : 0.0f;
            s.scratch.post.U[t][lane] *= dec;
            if (hi_u) {
                s.scratch.post.U[t][lane + 32] *= dec;
            }
        }
        __syncthreads();

        // 6. State update S = exp(g_end) * S + K^T @ U_dec (4xNV FP32 outer product).
        const float chunk_decay = expf(g_end);
#pragma unroll
        for (int c = 0; c < NV; ++c) {
            st[c][0] *= chunk_decay;
            st[c][1] *= chunk_decay;
            st[c][2] *= chunk_decay;
            st[c][3] *= chunk_decay;
        }
#pragma unroll 4
        for (int t = 0; t < C; ++t) {
            const float2 k0 = *reinterpret_cast<const float2 *>(&s.K_f[t][sd + 0]);
            const float2 k1 = *reinterpret_cast<const float2 *>(&s.K_f[t][sd + 2]);
            if constexpr (NV == 6) {
                const float2 u0 = *reinterpret_cast<const float2 *>(&s.scratch.post.U[t][sv + 0]);
                const float2 u1 = *reinterpret_cast<const float2 *>(&s.scratch.post.U[t][sv + 2]);
                const float2 u2 = *reinterpret_cast<const float2 *>(&s.scratch.post.U[t][sv + 4]);
                st[0][0] = fmaf(k0.x, u0.x, st[0][0]); st[0][1] = fmaf(k0.y, u0.x, st[0][1]);
                st[0][2] = fmaf(k1.x, u0.x, st[0][2]); st[0][3] = fmaf(k1.y, u0.x, st[0][3]);
                st[1][0] = fmaf(k0.x, u0.y, st[1][0]); st[1][1] = fmaf(k0.y, u0.y, st[1][1]);
                st[1][2] = fmaf(k1.x, u0.y, st[1][2]); st[1][3] = fmaf(k1.y, u0.y, st[1][3]);
                st[2][0] = fmaf(k0.x, u1.x, st[2][0]); st[2][1] = fmaf(k0.y, u1.x, st[2][1]);
                st[2][2] = fmaf(k1.x, u1.x, st[2][2]); st[2][3] = fmaf(k1.y, u1.x, st[2][3]);
                st[3][0] = fmaf(k0.x, u1.y, st[3][0]); st[3][1] = fmaf(k0.y, u1.y, st[3][1]);
                st[3][2] = fmaf(k1.x, u1.y, st[3][2]); st[3][3] = fmaf(k1.y, u1.y, st[3][3]);
                st[4][0] = fmaf(k0.x, u2.x, st[4][0]); st[4][1] = fmaf(k0.y, u2.x, st[4][1]);
                st[4][2] = fmaf(k1.x, u2.x, st[4][2]); st[4][3] = fmaf(k1.y, u2.x, st[4][3]);
                st[5][0] = fmaf(k0.x, u2.y, st[5][0]); st[5][1] = fmaf(k0.y, u2.y, st[5][1]);
                st[5][2] = fmaf(k1.x, u2.y, st[5][2]); st[5][3] = fmaf(k1.y, u2.y, st[5][3]);
            } else {
                const float4 u0 = *reinterpret_cast<const float4 *>(&s.scratch.post.U[t][sv + 0]);
                const float4 u1 = *reinterpret_cast<const float4 *>(&s.scratch.post.U[t][sv + 4]);
                st[0][0] = fmaf(k0.x, u0.x, st[0][0]); st[0][1] = fmaf(k0.y, u0.x, st[0][1]);
                st[0][2] = fmaf(k1.x, u0.x, st[0][2]); st[0][3] = fmaf(k1.y, u0.x, st[0][3]);
                st[1][0] = fmaf(k0.x, u0.y, st[1][0]); st[1][1] = fmaf(k0.y, u0.y, st[1][1]);
                st[1][2] = fmaf(k1.x, u0.y, st[1][2]); st[1][3] = fmaf(k1.y, u0.y, st[1][3]);
                st[2][0] = fmaf(k0.x, u0.z, st[2][0]); st[2][1] = fmaf(k0.y, u0.z, st[2][1]);
                st[2][2] = fmaf(k1.x, u0.z, st[2][2]); st[2][3] = fmaf(k1.y, u0.z, st[2][3]);
                st[3][0] = fmaf(k0.x, u0.w, st[3][0]); st[3][1] = fmaf(k0.y, u0.w, st[3][1]);
                st[3][2] = fmaf(k1.x, u0.w, st[3][2]); st[3][3] = fmaf(k1.y, u0.w, st[3][3]);
                st[4][0] = fmaf(k0.x, u1.x, st[4][0]); st[4][1] = fmaf(k0.y, u1.x, st[4][1]);
                st[4][2] = fmaf(k1.x, u1.x, st[4][2]); st[4][3] = fmaf(k1.y, u1.x, st[4][3]);
                st[5][0] = fmaf(k0.x, u1.y, st[5][0]); st[5][1] = fmaf(k0.y, u1.y, st[5][1]);
                st[5][2] = fmaf(k1.x, u1.y, st[5][2]); st[5][3] = fmaf(k1.y, u1.y, st[5][3]);
                st[6][0] = fmaf(k0.x, u1.z, st[6][0]); st[6][1] = fmaf(k0.y, u1.z, st[6][1]);
                st[6][2] = fmaf(k1.x, u1.z, st[6][2]); st[6][3] = fmaf(k1.y, u1.z, st[6][3]);
                st[7][0] = fmaf(k0.x, u1.w, st[7][0]); st[7][1] = fmaf(k0.y, u1.w, st[7][1]);
                st[7][2] = fmaf(k1.x, u1.w, st[7][2]); st[7][3] = fmaf(k1.y, u1.w, st[7][3]);
            }
        }
        __syncthreads();
    }

    float * s_out = state_out + soff;
    const bool s_out_aligned = ((((uintptr_t) s_out) & 15) == 0);
#pragma unroll
    for (int c = 0; c < NV; ++c) {
        if (!THREE_SLICE || sv + c < v_len) {
            float * p = s_out + (v0 + sv + c) * D + sd;
            if (s_out_aligned) {
                *reinterpret_cast<float4 *>(p) = make_float4(st[c][0], st[c][1], st[c][2], st[c][3]);
            } else {
                p[0] = st[c][0]; p[1] = st[c][1]; p[2] = st[c][2]; p[3] = st[c][3];
            }
        }
    }
#else
    GGML_UNUSED_VARS(q, k, v, g, beta, curr_state, dst, state_out, H, n_tokens, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3, neqk1_magic, rq3_magic, scale);
    NO_DEVICE_CODE;
#endif
}

// Adaptive-slice HFMA2-accelerated chunked WY prefill kernel for NV130 (sm_60, S_v = D = 128, C = 16).
// Persistent state st[][] and state update remain exact FP32; Gram and projection matmuls use HFMA2
// with per-chunk dynamic s_max scaling (256 / s_max) and 4 __syncthreads() per chunk.
template <int N_SLICES>
static __global__ void __launch_bounds__(256, 2)
gdn_chunked_hfma2_sm60(const float * __restrict__ q,
                       const float * __restrict__ k,
                       const float * __restrict__ v,
                       const float * __restrict__ g,
                       const float * __restrict__ beta,
                       const float * __restrict__ curr_state,
                       float * __restrict__       dst,
                       float * __restrict__       state_out,
                       int64_t                    H,
                       int64_t                    n_tokens,
                       int64_t                    sq1,
                       int64_t                    sq2,
                       int64_t                    sq3,
                       int64_t                    sv1,
                       int64_t                    sv2,
                       int64_t                    sv3,
                       int64_t                    sb1,
                       int64_t                    sb2,
                       int64_t                    sb3,
                       const uint3                neqk1_magic,
                       const uint3                rq3_magic,
                       float                      scale) {
#if NV130
    constexpr int D             = 128;
    constexpr int C             = 16;
    constexpr int V_MAX         = (N_SLICES == 2) ? 64 : ((N_SLICES == 3) ? 48 : 32);
    constexpr int COLS_PER_WARP = V_MAX / 8;
    constexpr int N_STRIPS      = V_MAX / 16;

    // Stride 132 halves = 66 half2 -> 0 bank conflicts on LDS.64 / STS.64, <= 32 KB -> 2 CTAs/SM.
    struct alignas(16) smem_t {
        half Q_h[C][132];
        half K_h[C][132];
        union {
            half S_h[V_MAX][132];
            struct {
                float U[C][V_MAX];
            } post;
        } scratch;
        float A[C][C];
        float P[C][C];
        float delta[C][V_MAX];
        float prefix[C];
        float beta_s[C];
        float decay_rem[C];
        float s_sc[V_MAX];
        float decay_end;
    };

    __shared__ smem_t s;

    const int lane  = threadIdx.x;
    const int warp  = threadIdx.y;
    const int tid   = warp * 32 + lane;
    const int slice = blockIdx.x;
    const int h     = blockIdx.y;
    const int seq   = blockIdx.z;

    const int v0 = (N_SLICES == 3) ? (slice * 48) : (slice * V_MAX);
    const int nv = (N_SLICES == 3 && slice == 2) ? 32 : V_MAX;

    const uint32_t iq1 = fastmodulo((uint32_t) h, neqk1_magic);
    const uint32_t iq3 = fastdiv((uint32_t) seq, rq3_magic);

    const int64_t soff   = ((int64_t) seq * H + h) * D * D;
    const float * q_base = q + (int64_t) iq3 * sq3 + (int64_t) iq1 * sq1 + lane * 4;
    const float * k_base = k + (int64_t) iq3 * sq3 + (int64_t) iq1 * sq1 + lane * 4;
    const float * v_base = v + (int64_t) seq * sv3 + (int64_t) h * sv1 + v0;
    const float * g_base = g + (int64_t) seq * sb3 + (int64_t) h * sb1;
    const float * b_base = beta + (int64_t) seq * sb3 + (int64_t) h * sb1;
    float *       out    = dst + ((int64_t) seq * n_tokens * H + h) * D + v0;

    const int sd = lane * 4;
    const int sv = warp * COLS_PER_WARP;

    float st[COLS_PER_WARP][4];
    {
        const float * s_in = curr_state + soff;
        const bool s_in_aligned = ((((uintptr_t) s_in) & 15) == 0);
#pragma unroll
        for (int c = 0; c < COLS_PER_WARP; ++c) {
            if (sv + c < nv) {
                const float * p = s_in + (v0 + sv + c) * D + sd;
                if (s_in_aligned) {
                    const float4 f4 = *reinterpret_cast<const float4 *>(p);
                    st[c][0] = f4.x; st[c][1] = f4.y; st[c][2] = f4.z; st[c][3] = f4.w;
                } else {
                    st[c][0] = p[0]; st[c][1] = p[1]; st[c][2] = p[2]; st[c][3] = p[3];
                }
            } else {
                st[c][0] = 0.0f; st[c][1] = 0.0f; st[c][2] = 0.0f; st[c][3] = 0.0f;
            }
        }
    }

    const bool is_q = (warp >= 4);
    const int  w4   = warp & 3;
    const int  pt0  = 2 * (w4 * 2 + (lane >> 4));
    const int  pt1  = pt0 + 1;
    const int  vc0  = lane & 15;

    for (int64_t t0 = 0; t0 < n_tokens; t0 += C) {
        const int valid = (int) min((int64_t) C, n_tokens - t0);

        // 1. Stage Q[16,128], K[16,128], and full S[nv,128] (per-column dynamic FP16 scale) into SMEM.
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int t = warp + j * 8;
            float4 fq = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 fk = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (t < valid) {
                const float * qp = q_base + (t0 + t) * sq2;
                const float * kp = k_base + (t0 + t) * sq2;
                if (((((uintptr_t) qp) | ((uintptr_t) kp)) & 15) == 0) {
                    fq = __ldg(reinterpret_cast<const float4 *>(qp));
                    fk = __ldg(reinterpret_cast<const float4 *>(kp));
                } else {
                    fq = make_float4(qp[0], qp[1], qp[2], qp[3]);
                    fk = make_float4(kp[0], kp[1], kp[2], kp[3]);
                }
            }
            const half2 qh0 = __float22half2_rn(make_float2(fq.x, fq.y));
            const half2 qh1 = __float22half2_rn(make_float2(fq.z, fq.w));
            const half2 kh0 = __float22half2_rn(make_float2(fk.x, fk.y));
            const half2 kh1 = __float22half2_rn(make_float2(fk.z, fk.w));
            uint2 qu, ku;
            memcpy(&qu.x, &qh0, 4); memcpy(&qu.y, &qh1, 4);
            memcpy(&ku.x, &kh0, 4); memcpy(&ku.y, &kh1, 4);
            reinterpret_cast<uint2 *>(s.Q_h[t])[lane] = qu;
            reinterpret_cast<uint2 *>(s.K_h[t])[lane] = ku;
        }

#pragma unroll
        for (int c = 0; c < COLS_PER_WARP; ++c) {
            float cmax = fmaxf(fmaxf(fabsf(st[c][0]), fabsf(st[c][1])),
                               fmaxf(fabsf(st[c][2]), fabsf(st[c][3])));
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                cmax = fmaxf(cmax, __shfl_xor_sync(0xffffffffu, cmax, off));
            }
            const float cinv = (cmax > 1e-30f) ? __fdividef(256.0f, cmax) : 0.0f;
            if (lane == 0) {
                s.s_sc[sv + c] = cmax * (1.0f / 256.0f);
            }
            const half2 sh0 = __float22half2_rn(make_float2(st[c][0] * cinv, st[c][1] * cinv));
            const half2 sh1 = __float22half2_rn(make_float2(st[c][2] * cinv, st[c][3] * cinv));
            uint2 su;
            memcpy(&su.x, &sh0, 4); memcpy(&su.y, &sh1, 4);
            reinterpret_cast<uint2 *>(s.scratch.S_h[sv + c])[lane] = su;
        }

        if (warp == 0) {
            float gv       = (lane < valid) ? g_base[(t0 + lane) * sb2] : 0.0f;
            const float bv = (lane < valid) ? b_base[(t0 + lane) * sb2] : 0.0f;
#pragma unroll
            for (int off = 1; off < 16; off <<= 1) {
                const float prev = __shfl_up_sync(0xffffffffu, gv, off);
                if (lane >= off && lane < 16) {
                    gv += prev;
                }
            }
            const float p_end = __shfl_sync(0xffffffffu, gv, valid - 1);
            if (lane < 16) {
                s.prefix[lane]    = gv;
                s.beta_s[lane]    = bv;
                s.decay_rem[lane] = (lane < valid) ? __expf(p_end - gv) : 0.0f;
                if (lane == 0) {
                    s.decay_end = __expf(p_end);
                }
            }
        }
        __syncthreads();

        // 2a. Gram matrices A (warps 0..3) and P (warps 4..7) via HFMA2.
        {
            const int d_half = lane >> 4;
            const int tile   = w4 * 16 + (lane & 15);
            const int r0     = 2 * (tile >> 3);
            const int c0     = 2 * (tile & 7);
            const uint2 * a0 = reinterpret_cast<const uint2 *>(is_q ? s.Q_h[r0]     : s.K_h[r0])     + d_half * 16;
            const uint2 * a1 = reinterpret_cast<const uint2 *>(is_q ? s.Q_h[r0 + 1] : s.K_h[r0 + 1]) + d_half * 16;
            const uint2 * b0 = reinterpret_cast<const uint2 *>(s.K_h[c0])     + d_half * 16;
            const uint2 * b1 = reinterpret_cast<const uint2 *>(s.K_h[c0 + 1]) + d_half * 16;

            float g00 = 0.0f, g01 = 0.0f, g10 = 0.0f, g11 = 0.0f;
            if (c0 <= r0 + 1) {
#pragma unroll
                for (int blk = 0; blk < 4; ++blk) {
                    half2 h00 = __float2half2_rn(0.0f), h01 = h00, h10 = h00, h11 = h00;
                    const int bo = blk * 4;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const uint2 au0 = a0[bo + i], au1 = a1[bo + i], bu0 = b0[bo + i], bu1 = b1[bo + i];
                        const half2 * av0 = reinterpret_cast<const half2 *>(&au0);
                        const half2 * av1 = reinterpret_cast<const half2 *>(&au1);
                        const half2 * bv0 = reinterpret_cast<const half2 *>(&bu0);
                        const half2 * bv1 = reinterpret_cast<const half2 *>(&bu1);
                        h00 = __hfma2(av0[0], bv0[0], h00); h00 = __hfma2(av0[1], bv0[1], h00);
                        h01 = __hfma2(av0[0], bv1[0], h01); h01 = __hfma2(av0[1], bv1[1], h01);
                        h10 = __hfma2(av1[0], bv0[0], h10); h10 = __hfma2(av1[1], bv0[1], h10);
                        h11 = __hfma2(av1[0], bv1[0], h11); h11 = __hfma2(av1[1], bv1[1], h11);
                    }
                    const float2 f00 = __half22float2(h00), f01 = __half22float2(h01);
                    const float2 f10 = __half22float2(h10), f11 = __half22float2(h11);
                    g00 += f00.x + f00.y; g01 += f01.x + f01.y;
                    g10 += f10.x + f10.y; g11 += f11.x + f11.y;
                }
            }
            g00 += __shfl_xor_sync(0xffffffffu, g00, 16);
            g01 += __shfl_xor_sync(0xffffffffu, g01, 16);
            g10 += __shfl_xor_sync(0xffffffffu, g10, 16);
            g11 += __shfl_xor_sync(0xffffffffu, g11, 16);

            if (d_half == 0 && c0 <= r0 + 1) {
                const float pr0 = s.prefix[r0], pr1 = s.prefix[r0 + 1];
                const float pc0 = s.prefix[c0], pc1 = s.prefix[c0 + 1];
                if (is_q) {
                    if (c0 <= r0)         s.P[r0][c0]         = (r0 < valid)     ? (g00 * scale * __expf(pr0 - pc0)) : 0.0f;
                    if (c0 + 1 <= r0)     s.P[r0][c0 + 1]     = (r0 < valid)     ? (g01 * scale * __expf(pr0 - pc1)) : 0.0f;
                    s.P[r0 + 1][c0]                           = (r0 + 1 < valid) ? (g10 * scale * __expf(pr1 - pc0)) : 0.0f;
                    if (c0 + 1 <= r0 + 1) s.P[r0 + 1][c0 + 1] = (r0 + 1 < valid) ? (g11 * scale * __expf(pr1 - pc1)) : 0.0f;
                } else {
                    const float br0 = s.beta_s[r0], br1 = s.beta_s[r0 + 1];
                    if (c0 < r0)          s.A[r0][c0]         = (r0 < valid)     ? (br0 * g00 * __expf(pr0 - pc0)) : 0.0f;
                    if (c0 + 1 < r0)      s.A[r0][c0 + 1]     = (r0 < valid)     ? (br0 * g01 * __expf(pr0 - pc1)) : 0.0f;
                    if (c0 < r0 + 1)      s.A[r0 + 1][c0]     = (r0 + 1 < valid) ? (br1 * g10 * __expf(pr1 - pc0)) : 0.0f;
                    if (c0 + 1 < r0 + 1)  s.A[r0 + 1][c0 + 1] = (r0 + 1 < valid) ? (br1 * g11 * __expf(pr1 - pc1)) : 0.0f;
                }
            }
        }

        // 2b. Single-pass KS = K@S (warps 0..3) and QS = Q@S (warps 4..7) via HFMA2.
        float f0[N_STRIPS], f1[N_STRIPS];
#pragma unroll
        for (int k_s = 0; k_s < N_STRIPS; ++k_s) {
            f0[k_s] = 0.0f;
            f1[k_s] = 0.0f;
        }
        {
            const uint2 * m0p = reinterpret_cast<const uint2 *>(is_q ? s.Q_h[pt0] : s.K_h[pt0]);
            const uint2 * m1p = reinterpret_cast<const uint2 *>(is_q ? s.Q_h[pt1] : s.K_h[pt1]);
            const uint2 * sp[N_STRIPS];
#pragma unroll
            for (int k_s = 0; k_s < N_STRIPS; ++k_s) {
                sp[k_s] = reinterpret_cast<const uint2 *>(s.scratch.S_h[vc0 + k_s * 16]);
            }

#pragma unroll
            for (int blk = 0; blk < 4; ++blk) {
                half2 a0[N_STRIPS], a1[N_STRIPS];
#pragma unroll
                for (int k_s = 0; k_s < N_STRIPS; ++k_s) {
                    a0[k_s] = __float2half2_rn(0.0f);
                    a1[k_s] = __float2half2_rn(0.0f);
                }
                const int off = blk * 8;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint2 mu0 = m0p[off + i];
                    const uint2 mu1 = m1p[off + i];
                    const half2 * m0 = reinterpret_cast<const half2 *>(&mu0);
                    const half2 * m1 = reinterpret_cast<const half2 *>(&mu1);
#pragma unroll
                    for (int k_s = 0; k_s < N_STRIPS; ++k_s) {
                        const uint2 su = sp[k_s][off + i];
                        const half2 * svh = reinterpret_cast<const half2 *>(&su);
                        a0[k_s] = __hfma2(m0[0], svh[0], a0[k_s]);
                        a0[k_s] = __hfma2(m0[1], svh[1], a0[k_s]);
                        a1[k_s] = __hfma2(m1[0], svh[0], a1[k_s]);
                        a1[k_s] = __hfma2(m1[1], svh[1], a1[k_s]);
                    }
                }
#pragma unroll
                for (int k_s = 0; k_s < N_STRIPS; ++k_s) {
                    const float2 p0 = __half22float2(a0[k_s]);
                    const float2 p1 = __half22float2(a1[k_s]);
                    f0[k_s] += p0.x + p0.y;
                    f1[k_s] += p1.x + p1.y;
                }
            }
        }

        // Write delta (warps 0..3) and scale base_out in f0[]/f1[] (warps 4..7).
        {
            const float d0 = __expf(s.prefix[pt0]);
            const float d1 = __expf(s.prefix[pt1]);
            if (!is_q) {
                const float b0 = s.beta_s[pt0];
                const float b1 = s.beta_s[pt1];
                const float * vp0 = v_base + (t0 + pt0) * sv2 + vc0;
                const float * vp1 = v_base + (t0 + pt1) * sv2 + vc0;
                const bool vld0 = (pt0 < valid);
                const bool vld1 = (pt1 < valid);
#pragma unroll
                for (int k_s = 0; k_s < N_STRIPS; ++k_s) {
                    const int vc = vc0 + k_s * 16;
                    if (vc < nv) {
                        const float sc_vc = s.s_sc[vc];
                        s.delta[pt0][vc] = vld0 ? (b0 * (vp0[k_s * 16] - (d0 * sc_vc) * f0[k_s])) : 0.0f;
                        s.delta[pt1][vc] = vld1 ? (b1 * (vp1[k_s * 16] - (d1 * sc_vc) * f1[k_s])) : 0.0f;
                    }
                }
            } else {
                const float sc0 = d0 * scale;
                const float sc1 = d1 * scale;
#pragma unroll
                for (int k_s = 0; k_s < N_STRIPS; ++k_s) {
                    const int vc = vc0 + k_s * 16;
                    const float sc_vc = (vc < nv) ? s.s_sc[vc] : 0.0f;
                    f0[k_s] *= (sc0 * sc_vc);
                    f1[k_s] *= (sc1 * sc_vc);
                }
            }
        }
        __syncthreads();

        // 3. Direct lower-triangular forward solve (I + A) U = delta.
        if (tid < nv) {
            float u[C];
#pragma unroll
            for (int r = 0; r < C; ++r) {
                float val = (r < valid) ? s.delta[r][tid] : 0.0f;
#pragma unroll
                for (int c = 0; c < r; ++c) {
                    val = fmaf(-s.A[r][c], u[c], val);
                }
                u[r] = (r < valid) ? val : 0.0f;
                s.scratch.post.U[r][tid] = u[r];
                s.delta[r][tid]          = u[r] * s.decay_rem[r];
            }
        }
        __syncthreads();

        // 4. Warps 4..7: Out = base_out + P @ U -> store to dst.
        if (is_q) {
            if (pt0 < valid) {
#pragma unroll
                for (int c = 0; c <= pt0; ++c) {
                    const float p = s.P[pt0][c];
#pragma unroll
                    for (int k_s = 0; k_s < N_STRIPS; ++k_s) {
                        const int vc = vc0 + k_s * 16;
                        if (vc < nv) f0[k_s] = fmaf(p, s.scratch.post.U[c][vc], f0[k_s]);
                    }
                }
                float * op0 = out + (t0 + pt0) * H * D;
#pragma unroll
                for (int k_s = 0; k_s < N_STRIPS; ++k_s) {
                    const int vc = vc0 + k_s * 16;
                    if (vc < nv) op0[vc] = f0[k_s];
                }
            }
            if (pt1 < valid) {
#pragma unroll
                for (int c = 0; c <= pt1; ++c) {
                    const float p = s.P[pt1][c];
#pragma unroll
                    for (int k_s = 0; k_s < N_STRIPS; ++k_s) {
                        const int vc = vc0 + k_s * 16;
                        if (vc < nv) f1[k_s] = fmaf(p, s.scratch.post.U[c][vc], f1[k_s]);
                    }
                }
                float * op1 = out + (t0 + pt1) * H * D;
#pragma unroll
                for (int k_s = 0; k_s < N_STRIPS; ++k_s) {
                    const int vc = vc0 + k_s * 16;
                    if (vc < nv) op1[vc] = f1[k_s];
                }
            }
        }

        // 5. All 8 warps: exact FP32 state update st = decay_end * st + K^T @ U_scaled.
        const float d_end = s.decay_end;
#pragma unroll
        for (int c = 0; c < COLS_PER_WARP; ++c) {
            st[c][0] *= d_end; st[c][1] *= d_end; st[c][2] *= d_end; st[c][3] *= d_end;
        }
        const bool k_f4_ok = ((((uintptr_t) k_base) & 15) == 0) && ((sq2 & 3) == 0);
        if (k_f4_ok) {
#pragma unroll 4
            for (int t = 0; t < valid; ++t) {
                const float4 fk = __ldg(reinterpret_cast<const float4 *>(k_base + (t0 + t) * sq2));
#pragma unroll
                for (int c = 0; c < COLS_PER_WARP; ++c) {
                    if (sv + c < nv) {
                        const float u_tc = s.delta[t][sv + c];
                        st[c][0] = fmaf(u_tc, fk.x, st[c][0]);
                        st[c][1] = fmaf(u_tc, fk.y, st[c][1]);
                        st[c][2] = fmaf(u_tc, fk.z, st[c][2]);
                        st[c][3] = fmaf(u_tc, fk.w, st[c][3]);
                    }
                }
            }
        } else {
#pragma unroll 4
            for (int t = 0; t < valid; ++t) {
                const float * kp = k_base + (t0 + t) * sq2;
                const float4 fk = make_float4(__ldg(kp + 0), __ldg(kp + 1), __ldg(kp + 2), __ldg(kp + 3));
#pragma unroll
                for (int c = 0; c < COLS_PER_WARP; ++c) {
                    if (sv + c < nv) {
                        const float u_tc = s.delta[t][sv + c];
                        st[c][0] = fmaf(u_tc, fk.x, st[c][0]);
                        st[c][1] = fmaf(u_tc, fk.y, st[c][1]);
                        st[c][2] = fmaf(u_tc, fk.z, st[c][2]);
                        st[c][3] = fmaf(u_tc, fk.w, st[c][3]);
                    }
                }
            }
        }
        __syncthreads();
    }

    float * s_out = state_out + soff;
    const bool s_out_aligned = ((((uintptr_t) s_out) & 15) == 0);
#pragma unroll
    for (int c = 0; c < COLS_PER_WARP; ++c) {
        if (sv + c < nv) {
            float * p = s_out + (v0 + sv + c) * D + sd;
            if (s_out_aligned) {
                *reinterpret_cast<float4 *>(p) = make_float4(st[c][0], st[c][1], st[c][2], st[c][3]);
            } else {
                p[0] = st[c][0]; p[1] = st[c][1]; p[2] = st[c][2]; p[3] = st[c][3];
            }
        }
    }
#else
    GGML_UNUSED_VARS(q, k, v, g, beta, curr_state, dst, state_out, H, n_tokens, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3, neqk1_magic, rq3_magic, scale);
    NO_DEVICE_CODE;
#endif
}

static bool nv_gdn_chunked_sm60_supported(int device, const ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache * cache) {
    if (!nv_opt_gdn()) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[device].cc;
    if (!nv_is_130(cc) && !nv_is_134(cc)) {
        return false;
    }
    const ggml_tensor * src_v = dst->src[2];
    const ggml_tensor * src_g = dst->src[3];
    if (src_v->ne[0] != 128 || src_g->ne[0] != 1 || ggml_get_op_params_i32(dst, 0) > 1) {
        return false;
    }
    if (src_v->ne[2] < 64 || src_v->ne[1] < 8) {
        return false;
    }
    if (dst->src[6] != nullptr) {
        const bool keep = ggml_get_op_params_i32(dst, 2) != 0;
        if (keep || (cache != nullptr && cache->in_dst[0] != nullptr)) {
            return false;
        }
    }
    return true;
}

bool ggml_cuda_gdn_can_fuse_gates_n1_sm60(const ggml_backend_cuda_context & ctx,
                                          const ggml_tensor *               gdn,
                                          const ggml_cuda_gated_delta_net_fused_cache * cache) {
    if (!nv_opt_gdn()) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!nv_is_130(cc) && !nv_is_134(cc)) {
        return false;
    }
    if (gdn == nullptr || gdn->op != GGML_OP_GATED_DELTA_NET || gdn->type != GGML_TYPE_F32) {
        return false;
    }
    const ggml_tensor * src_q     = gdn->src[0];
    const ggml_tensor * src_k     = gdn->src[1];
    const ggml_tensor * src_v     = gdn->src[2];
    const ggml_tensor * src_g     = gdn->src[3];
    const ggml_tensor * src_state = gdn->src[5];
    if (ggml_get_op_params_i32(gdn, 0) > 1) {
        return false;
    }
    const int64_t S_v      = src_v->ne[0];
    const int64_t H        = src_v->ne[1];
    const int64_t n_tokens = src_v->ne[2];
    const int64_t n_seqs   = src_v->ne[3];
    if (S_v != 128 || n_tokens < 1 || n_tokens > 8 || src_g->ne[0] != 1) {
        return false;
    }
    const float * state_d = cache ? cache->data : ((const float *) gdn->data + S_v * H * n_tokens * n_seqs);
    const int64_t sq1 = (int64_t) (src_q->nb[1] / sizeof(float));
    const int64_t sq2 = (int64_t) (src_q->nb[2] / sizeof(float));
    const int64_t sq3 = (int64_t) (src_q->nb[3] / sizeof(float));
    if (n_tokens == 1 && gdn->src[6] == nullptr) {
        return gdn_n1_f2_ptrs_ok(
            (const float *) src_q->data, (const float *) src_k->data,
            (const float *) src_state->data, state_d, sq1, sq3);
    }
    gdn_replay_args rep = {};
    if (gdn->src[6] != nullptr) {
        const ggml_tensor * src_pend = gdn->src[6];
        rep.pk  = (const float *) src_pend->data;
        rep.sk1 = src_pend->nb[1] / sizeof(float);
        rep.sk2 = src_pend->nb[2] / sizeof(float);
        rep.sk3 = src_pend->nb[3] / sizeof(float);
        if (cache != nullptr && cache->in_dst[0] != nullptr) {
            rep.st[0]  = cache->in_dst[0];
            rep.st2[0] = cache->in_nb2[0];
            rep.st3[0] = cache->in_nb3[0];
        }
    }
    return gdn_small_n_f2_ptrs_ok(
        (const float *) src_q->data, (const float *) src_k->data,
        (const float *) src_state->data, state_d, sq1, sq2, sq3,
        gdn->src[6] != nullptr ? &rep : nullptr);
}


bool ggml_cuda_gated_delta_net_prologue_supported(int device, const ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache & cache) {
    const ggml_tensor * v = dst->src[2];
    if (v->ne[0] != 128 || dst->src[3]->ne[0] != 1 || ggml_get_op_params_i32(dst, 0) > 1) {
        return false;
    }
    if (dst->src[6] != nullptr) {
        // replay: with the stores the kernel runs all the tokens of the ubatch
        return cache.in_dst[0] != nullptr;
    }
    if (nv_gdn_chunked_sm60_supported(device, dst, &cache)) {
        return false;
    }
    ggml_cuda_gdn_mma_args args = ggml_cuda_gdn_mma_args_from_tensor(dst);
    args.state_out = cache.data;
    return !ggml_cuda_gdn_mma_supported(device, args);
}

static void ggml_cuda_op_gated_delta_net_impl(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache * cache,
        const ggml_cuda_gated_delta_net_prologue * pro = nullptr,
        const ggml_cuda_gdn_gate_fusion * gates = nullptr) {
    ggml_tensor * src_q     = dst->src[0];
    ggml_tensor * src_k     = dst->src[1];
    ggml_tensor * src_v     = dst->src[2];
    ggml_tensor * src_g     = dst->src[3];
    ggml_tensor * src_beta  = dst->src[4];
    ggml_tensor * src_state = dst->src[5];

    GGML_TENSOR_LOCALS(int64_t, neq, src_q, ne);
    GGML_TENSOR_LOCALS(size_t , nbq, src_q, nb);
    GGML_TENSOR_LOCALS(int64_t, nek, src_k, ne);
    GGML_TENSOR_LOCALS(size_t , nbk, src_k, nb);
    GGML_TENSOR_LOCALS(int64_t, nev, src_v, ne);
    GGML_TENSOR_LOCALS(size_t,  nbv, src_v, nb);
    GGML_TENSOR_LOCALS(size_t,  nbb, src_beta, nb);

    const int64_t S_v      = nev0;
    const int64_t H        = nev1;
    const int64_t n_tokens = nev2;
    const int64_t n_seqs   = nev3;

    const bool kda = (src_g->ne[0] == S_v);

    GGML_ASSERT(neq1 == nek1);
    const int64_t neqk1 = neq1;

    GGML_ASSERT(neq3 > 0 && nev3 >= neq3 && nev3 % neq3 == 0);
    GGML_ASSERT(nek3 == neq3);
    const int64_t rq3 = nev3 / neq3;

    // with a prologue the kernel reads what the q, k, g and beta nodes read
    const float * q_d = pro ? pro->q     : (const float *) src_q->data;
    const float * k_d = pro ? pro->k     : (const float *) src_k->data;
    const float * v_d = (const float *) src_v->data;
    const float * g_d = pro ? pro->alpha : (const float *) src_g->data;
    const float * b_d = pro ? pro->beta  : (const float *) src_beta->data;

    const float * s_d   = (const float *) src_state->data;
    float *       dst_d = (float *) dst->data;

    GGML_ASSERT(ggml_is_contiguous_rows(src_q));
    GGML_ASSERT(ggml_is_contiguous_rows(src_k));
    GGML_ASSERT(ggml_is_contiguous_rows(src_v));
    GGML_ASSERT(ggml_are_same_stride(src_q, src_k));
    GGML_ASSERT(src_g->ne[0] == 1 || kda);
    GGML_ASSERT(ggml_is_contiguous(src_g));
    GGML_ASSERT(ggml_is_contiguous(src_beta));
    GGML_ASSERT(ggml_is_contiguous(src_state));

    // strides in floats (beta strides used for both g and beta offset computation)
    const int64_t sq1 = pro ? pro->sq1 : nbq1 / sizeof(float);
    const int64_t sq2 = pro ? pro->sq2 : nbq2 / sizeof(float);
    const int64_t sq3 = pro ? pro->sq3 : nbq3 / sizeof(float);
    const int64_t sv1 = nbv1 / sizeof(float);
    const int64_t sv2 = nbv2 / sizeof(float);
    const int64_t sv3 = nbv3 / sizeof(float);
    const int64_t sb1 = pro ? pro->sb1 : nbb1 / sizeof(float);
    const int64_t sb2 = pro ? pro->sb2 : nbb2 / sizeof(float);
    const int64_t sb3 = pro ? pro->sb3 : nbb3 / sizeof(float);

    const float scale = 1.0f / sqrtf((float) S_v);

    cudaStream_t stream = ctx.stream();

    // K (snapshot slot count) is an op param; state holds s0 only [S_v, S_v, H, n_seqs].
    const int K = ggml_get_op_params_i32(dst, 0);
    const bool keep_rs = K > 1;

    // recurrent state -> gdn_out tail (after attention scores), or the cache when fusing
    float * state_d           = dst_d + S_v * H * n_tokens * n_seqs;
    int64_t state_slot_stride = S_v * S_v * H * n_seqs;
    if (cache != nullptr) {
        state_d           = cache->data;
        state_slot_stride = cache->slot_stride;
    }

    const ggml_tensor * src_pend  = dst->src[6];

    gdn_replay_args rep = {};
    if (src_pend) {
        const ggml_tensor * src_pv  = dst->src[7];
        const ggml_tensor * src_pgb = dst->src[8];

        GGML_ASSERT(K == 1);
        rep.pk     = (const float *) src_pend->data;
        rep.pv     = (const float *) src_pv->data;
        rep.pgb    = (const float *) src_pgb->data;
        rep.n_rep  = (const int32_t *) dst->src[9]->data;
        rep.sk1    = src_pend->nb[1] / sizeof(float);
        rep.sk2    = src_pend->nb[2] / sizeof(float);
        rep.sk3    = src_pend->nb[3] / sizeof(float);
        rep.sv1    = src_pv->nb[1] / sizeof(float);
        rep.sv2    = src_pv->nb[2] / sizeof(float);
        rep.sv3    = src_pv->nb[3] / sizeof(float);
        rep.sg1    = src_pgb->nb[1] / sizeof(float);
        rep.sg2    = src_pgb->nb[2] / sizeof(float);
        rep.sg3    = src_pgb->nb[3] / sizeof(float);
        rep.n_pend = ggml_get_op_params_i32(dst, 1);
        rep.keep   = ggml_get_op_params_i32(dst, 2) != 0;
        if (cache != nullptr) {
            for (int i = 0; i < 4; ++i) {
                rep.st[i]  = cache->in_dst[i];
                rep.st2[i] = cache->in_nb2[i];
                rep.st3[i] = cache->in_nb3[i];
            }
        }
        const bool alias_pend = (rep.st[0] != nullptr) &&
            (rep.st[0] == rep.pk || rep.st[1] == rep.pv || rep.st[2] == rep.pgb);
        if (alias_pend) {
            GGML_ASSERT(ctx.mcta_cnt != nullptr && H % neqk1 == 0 && n_seqs * (H + neqk1) <= ggml_backend_cuda_context::MCTA_CNT_SLOTS - 32);
            rep.pend_cnt = ctx.mcta_cnt + 32;
            rep.k_group  = (int) (H / neqk1);
        }
    }

#define GDN_LAUNCH_N(KDA, KEEP, REPLAY, N_TOKENS, REP) \
    launch_gated_delta_net<KDA, KEEP, REPLAY>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, \
        S_v, H, N_TOKENS, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3, \
        sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, REP, stream)
#define GDN_LAUNCH(KDA, KEEP, REPLAY) GDN_LAUNCH_N(KDA, KEEP, REPLAY, n_tokens, rep)

    if (pro) {
        GGML_ASSERT(cache && ggml_cuda_gated_delta_net_prologue_supported(ctx.device, dst, *cache));
        rep.eps      = pro->eps;
        rep.qk_scale = pro->qk_scale;
        rep.dt       = pro->dt;
        rep.a        = pro->a;
        const int cc_pro = ggml_cuda_info().devices[ctx.device].cc;
        if (nv_opt_gdn() && nv_is_130(cc_pro) && S_v == 128 && n_tokens >= 1 && n_tokens <= 8 &&
                gdn_small_n_f2_ptrs_ok(q_d, k_d, s_d, state_d, sq1, sq2, sq3, src_pend ? &rep : nullptr) &&
                (((uintptr_t) q_d | (uintptr_t) k_d) & 15) == 0 && (sq1 & 3) == 0 && (sq2 & 3) == 0 && (sq3 & 3) == 0) {
            const uint3 neqk1_magic = init_fastdiv_values(neqk1);
            const uint3 rq3_magic   = init_fastdiv_values(rq3);
            const ggml_cuda_gdn_gate_fusion gf = {};
            const dim3 grid_dims(H, n_seqs, 128 / (2 * 2));
            const dim3 block_dims(32, 2, 1);
            if (src_pend) {
                gated_delta_net_small_n_f2_sm60<false, true, 2, true><<<grid_dims, block_dims, 0, stream>>>(
                    q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                    H, n_tokens, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
                    neqk1_magic, rq3_magic, scale, rep, gf);
            } else {
                gated_delta_net_small_n_f2_sm60<false, false, 2, true><<<grid_dims, block_dims, 0, stream>>>(
                    q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                    H, n_tokens, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
                    neqk1_magic, rq3_magic, scale, rep, gf);
            }
            return;
        }
        if (src_pend) {
            launch_gated_delta_net<false, false, true>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, rep, stream, /*prologue =*/ true);
        } else {
            launch_gated_delta_net<false, false, false>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, rep, stream, /*prologue =*/ true);
        }
        return;
    }

    if (!src_pend) {
        ggml_cuda_gdn_mma_args args = ggml_cuda_gdn_mma_args_from_tensor(dst);
        args.state_out = state_d;
        if (ggml_cuda_gdn_mma_launch(ctx.device, args, stream)) {
            return;
        }
    } else if (!rep.keep && rep.st[0] == nullptr) {
        // the chunked kernels (not KDA) do not replay: replay the pending tokens into the state output, then
        // run the new tokens from there in place (each thread reads and writes the same state elements)
        ggml_cuda_gdn_mma_args args = ggml_cuda_gdn_mma_args_from_tensor(dst);
        args.state     = state_d;
        args.state_out = state_d;
        if (ggml_cuda_gdn_mma_supported(ctx.device, args)) {
            gdn_replay_args rep_only = rep;
            rep_only.keep = true;
            GDN_LAUNCH_N(false, false, true, 0, rep_only);
            ggml_cuda_gdn_mma_launch(ctx.device, args, stream);
            return;
        }
    }

    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (gates == nullptr && nv_gdn_chunked_sm60_supported(ctx.device, dst, cache)) {
        const float * chunk_state_in = s_d;
        if (src_pend != nullptr) {
            gdn_replay_args rep_only = rep;
            rep_only.keep = true;
            GDN_LAUNCH_N(false, false, true, 0, rep_only);
            chunk_state_in = state_d;
        }
        const uint3 neqk1_magic = init_fastdiv_values(neqk1);
        const uint3 rq3_magic   = init_fastdiv_values(rq3);
        const dim3 block_dims(32, 8, 1);
        const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
        static const bool opt_gdn_hfma2 = []() {
            const char * v = std::getenv("NV_OPT_GDN_HFMA2");
            return v == nullptr || std::strcmp(v, "0") != 0;
        }();
        if (nv_is_130(cc) && opt_gdn_hfma2) {
            if (H * n_seqs * 4 <= nsm) {
                gdn_chunked_hfma2_sm60<4><<<dim3(4, H, n_seqs), block_dims, 0, stream>>>(
                    q_d, k_d, v_d, g_d, b_d, chunk_state_in, dst_d, state_d,
                    H, n_tokens, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
                    neqk1_magic, rq3_magic, scale);
            } else if (H * n_seqs * 3 <= nsm) {
                gdn_chunked_hfma2_sm60<3><<<dim3(3, H, n_seqs), block_dims, 0, stream>>>(
                    q_d, k_d, v_d, g_d, b_d, chunk_state_in, dst_d, state_d,
                    H, n_tokens, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
                    neqk1_magic, rq3_magic, scale);
            } else {
                gdn_chunked_hfma2_sm60<2><<<dim3(2, H, n_seqs), block_dims, 0, stream>>>(
                    q_d, k_d, v_d, g_d, b_d, chunk_state_in, dst_d, state_d,
                    H, n_tokens, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
                    neqk1_magic, rq3_magic, scale);
            }
            return;
        }
        static const bool opt_gdn_3s = []() {
            const char * v = std::getenv("NV_OPT_GDN_3S");
            return v == nullptr || std::strcmp(v, "0") != 0;
        }();
        if (opt_gdn_3s && H * n_seqs * 3 <= nsm) {
            const dim3 grid_dims(3, H, n_seqs);
            gdn_chunked_f32_sm60<true><<<grid_dims, block_dims, 0, stream>>>(
                q_d, k_d, v_d, g_d, b_d, chunk_state_in, dst_d, state_d,
                H, n_tokens, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
                neqk1_magic, rq3_magic, scale);
        } else {
            const dim3 grid_dims(2, H, n_seqs);
            gdn_chunked_f32_sm60<false><<<grid_dims, block_dims, 0, stream>>>(
                q_d, k_d, v_d, g_d, b_d, chunk_state_in, dst_d, state_d,
                H, n_tokens, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
                neqk1_magic, rq3_magic, scale);
        }
        return;
    }
    if (nv_opt_gdn() && (nv_is_130(cc) || nv_is_134(cc)) && S_v == 128 && !kda && !keep_rs) {
        if (n_tokens == 1 && !src_pend && gdn_n1_f2_ptrs_ok(q_d, k_d, s_d, state_d, sq1, sq3)) {
            const uint3 neqk1_magic = init_fastdiv_values(neqk1);
            const uint3 rq3_magic   = init_fastdiv_values(rq3);
            const ggml_cuda_gdn_gate_fusion gf = gates ? *gates : ggml_cuda_gdn_gate_fusion{};
            const dim3 grid_dims(H, n_seqs, 128 / (2 * 2));
            const dim3 block_dims(32, 2, 1);
            if (gates != nullptr) {
                gated_delta_net_n1_f2_sm60<true, 2><<<grid_dims, block_dims, 0, stream>>>(
                    q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                    H, sq1, sq3, sv1, sv3, sb1, sb3, neqk1_magic, rq3_magic, scale, gf);
            } else {
                gated_delta_net_n1_f2_sm60<false, 2><<<grid_dims, block_dims, 0, stream>>>(
                    q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                    H, sq1, sq3, sv1, sv3, sb1, sb3, neqk1_magic, rq3_magic, scale, gf);
            }
            return;
        }
        if (n_tokens >= 1 && n_tokens <= 8 &&
                gdn_small_n_f2_ptrs_ok(q_d, k_d, s_d, state_d, sq1, sq2, sq3, src_pend ? &rep : nullptr)) {
            const uint3 neqk1_magic = init_fastdiv_values(neqk1);
            const uint3 rq3_magic   = init_fastdiv_values(rq3);
            const ggml_cuda_gdn_gate_fusion gf = gates ? *gates : ggml_cuda_gdn_gate_fusion{};
            const dim3 grid_dims(H, n_seqs, 128 / (2 * 2));
            const dim3 block_dims(32, 2, 1);
            if (src_pend != nullptr) {
                if (gates != nullptr) {
                    gated_delta_net_small_n_f2_sm60<true, true, 2><<<grid_dims, block_dims, 0, stream>>>(
                        q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                        H, n_tokens, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
                        neqk1_magic, rq3_magic, scale, rep, gf);
                } else {
                    gated_delta_net_small_n_f2_sm60<false, true, 2><<<grid_dims, block_dims, 0, stream>>>(
                        q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                        H, n_tokens, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
                        neqk1_magic, rq3_magic, scale, rep, gf);
                }
            } else {
                if (gates != nullptr) {
                    gated_delta_net_small_n_f2_sm60<true, false, 2><<<grid_dims, block_dims, 0, stream>>>(
                        q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                        H, n_tokens, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
                        neqk1_magic, rq3_magic, scale, rep, gf);
                } else {
                    gated_delta_net_small_n_f2_sm60<false, false, 2><<<grid_dims, block_dims, 0, stream>>>(
                        q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                        H, n_tokens, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
                        neqk1_magic, rq3_magic, scale, rep, gf);
                }
            }
            return;
        }
    }

    GGML_ASSERT(gates == nullptr);
    GGML_ASSERT(rep.pend_cnt == nullptr && "in-place pending store requires NV130 small_n_f2 atomic retire");
    if (kda) {
        if (keep_rs) {
            GDN_LAUNCH(true, true, false);
        } else if (src_pend) {
            GDN_LAUNCH(true, false, true);
        } else {
            GDN_LAUNCH(true, false, false);
        }
    } else {
        if (keep_rs) {
            GDN_LAUNCH(false, true, false);
        } else if (src_pend) {
            GDN_LAUNCH(false, false, true);
        } else {
            GDN_LAUNCH(false, false, false);
        }
    }

#undef GDN_LAUNCH
#undef GDN_LAUNCH_N
}

void ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, nullptr, nullptr);
}

void ggml_cuda_op_gated_delta_net_fused_cache(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_cuda_gated_delta_net_fused_cache cache) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, &cache, nullptr);
}

void ggml_cuda_op_gated_delta_net_fused_gates(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_cuda_gated_delta_net_fused_cache * cache,
        const ggml_cuda_gdn_gate_fusion & gates) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, cache, nullptr, &gates);
}

void ggml_cuda_op_gated_delta_net_prologue(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_cuda_gated_delta_net_fused_cache cache,
        ggml_cuda_gated_delta_net_prologue pro) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, &cache, &pro);
}

bool ggml_cuda_op_gated_delta_net_conv_prologue(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_cuda_gated_delta_net_fused_cache & cache,
        const ggml_cuda_gated_delta_net_prologue & pro,
        const ggml_cuda_ssm_conv_state & conv,
        const ggml_tensor * conv_w) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!nv_opt_gdn_conv_fuse() || !nv_is_130(cc) || ctx.curr_stream_no != 0 || ctx.mcta_cnt == nullptr) {
        return false;
    }
    if (!ggml_cuda_gated_delta_net_prologue_supported(ctx.device, dst, cache)) {
        return false;
    }

    const ggml_tensor * src_q     = dst->src[0];
    const ggml_tensor * src_v     = dst->src[2];
    const ggml_tensor * src_g     = dst->src[3];
    const ggml_tensor * src_state = dst->src[5];
    const ggml_tensor * src_pend  = dst->src[6];

    const int64_t S_v      = src_v->ne[0];
    const int64_t H        = src_v->ne[1];
    const int64_t n_tokens = src_v->ne[2];
    const int64_t n_seqs   = src_v->ne[3];
    const int64_t neqk1    = src_q->ne[1];

    if (S_v != 128 || n_tokens < 1 || n_tokens > 8 || n_seqs <= 0 || neqk1 <= 0 ||
            src_q->ne[3] != n_seqs || H < neqk1 || (H % neqk1) != 0 ||
            src_g->ne[0] != 1 || ggml_get_op_params_i32(dst, 0) != 1 ||
            n_seqs * neqk1 > (ggml_backend_cuda_context::MCTA_CNT_SLOTS - 32)) {
        return false;
    }
    if (conv_w->type != GGML_TYPE_F32 || conv_w->ne[0] != 4 || conv_w->nb[0] != sizeof(float) ||
            conv_w->nb[1] != 4 * sizeof(float) || (((uintptr_t) conv_w->data) & 15) != 0) {
        return false;
    }

    const float * s_d     = (const float *) src_state->data;
    float *       dst_d   = (float *) dst->data;
    float *       state_d = cache.data;
    if ((((uintptr_t) s_d | (uintptr_t) state_d) & 7) != 0) {
        return false;
    }

    gdn_replay_args rep = {};
    if (src_pend != nullptr) {
        const ggml_tensor * src_pv  = dst->src[7];
        const ggml_tensor * src_pgb = dst->src[8];
        rep.pk     = (const float *) src_pend->data;
        rep.pv     = (const float *) src_pv->data;
        rep.pgb    = (const float *) src_pgb->data;
        rep.n_rep  = (const int32_t *) dst->src[9]->data;
        rep.sk1    = src_pend->nb[1] / sizeof(float);
        rep.sk2    = src_pend->nb[2] / sizeof(float);
        rep.sk3    = src_pend->nb[3] / sizeof(float);
        rep.sv1    = src_pv->nb[1] / sizeof(float);
        rep.sv2    = src_pv->nb[2] / sizeof(float);
        rep.sv3    = src_pv->nb[3] / sizeof(float);
        rep.sg1    = src_pgb->nb[1] / sizeof(float);
        rep.sg2    = src_pgb->nb[2] / sizeof(float);
        rep.sg3    = src_pgb->nb[3] / sizeof(float);
        rep.n_pend = ggml_get_op_params_i32(dst, 1);
        rep.keep   = ggml_get_op_params_i32(dst, 2) != 0;
        for (int i = 0; i < 4; ++i) {
            rep.st[i]  = cache.in_dst[i];
            rep.st2[i] = cache.in_nb2[i];
            rep.st3[i] = cache.in_nb3[i];
        }
        if ((((uintptr_t) rep.pk) & 7) != 0 || (rep.sk1 & 1) != 0 || (rep.sk2 & 1) != 0 || (rep.sk3 & 1) != 0) {
            return false;
        }
        if (rep.st[0] != nullptr && ((((uintptr_t) rep.st[0]) & 7) != 0 || (rep.st2[0] & 1) != 0 || (rep.st3[0] & 1) != 0)) {
            return false;
        }
    }
    rep.eps      = pro.eps;
    rep.qk_scale = pro.qk_scale;
    rep.dt       = pro.dt;
    rep.a        = pro.a;

    const float    scale         = 1.0f / sqrtf((float) S_v);
    const uint3    neqk1_magic   = init_fastdiv_values(neqk1);
    const unsigned n_ctas_per_qk = (unsigned) (8 * (H / neqk1));
    unsigned *     cnt_qk        = ctx.mcta_cnt + 32;
    const dim3     grid_dims(H, n_seqs, 8);
    const dim3     block_dims(32, 8, 1);
    cudaStream_t   stream        = ctx.stream();
    const bool     has_cols      = (conv.cols != nullptr);

    if (src_pend == nullptr && !has_cols && n_tokens == 1 && conv.n_dst == 3) {
        gdn_conv_n1_f2_sm60<<<grid_dims, block_dims, 0, stream>>>(
            pro.alpha, pro.beta, s_d, dst_d, state_d, (const float *) conv_w->data, cnt_qk,
            H, neqk1, pro.sb1, pro.sb3, neqk1_magic, n_ctas_per_qk, scale, rep, conv);
        return true;
    }

    if (src_pend != nullptr) {
        if (has_cols) {
            gdn_conv_small_n_f2_sm60<true, true><<<grid_dims, block_dims, 0, stream>>>(
                pro.alpha, pro.beta, s_d, dst_d, state_d, (const float *) conv_w->data, cnt_qk,
                H, neqk1, n_tokens, pro.sb1, pro.sb2, pro.sb3, neqk1_magic, n_ctas_per_qk, scale, rep, conv);
        } else {
            gdn_conv_small_n_f2_sm60<true, false><<<grid_dims, block_dims, 0, stream>>>(
                pro.alpha, pro.beta, s_d, dst_d, state_d, (const float *) conv_w->data, cnt_qk,
                H, neqk1, n_tokens, pro.sb1, pro.sb2, pro.sb3, neqk1_magic, n_ctas_per_qk, scale, rep, conv);
        }
    } else {
        if (has_cols) {
            gdn_conv_small_n_f2_sm60<false, true><<<grid_dims, block_dims, 0, stream>>>(
                pro.alpha, pro.beta, s_d, dst_d, state_d, (const float *) conv_w->data, cnt_qk,
                H, neqk1, n_tokens, pro.sb1, pro.sb2, pro.sb3, neqk1_magic, n_ctas_per_qk, scale, rep, conv);
        } else {
            gdn_conv_small_n_f2_sm60<false, false><<<grid_dims, block_dims, 0, stream>>>(
                pro.alpha, pro.beta, s_d, dst_d, state_d, (const float *) conv_w->data, cnt_qk,
                H, neqk1, n_tokens, pro.sb1, pro.sb2, pro.sb3, neqk1_magic, n_ctas_per_qk, scale, rep, conv);
        }
    }
    return true;
}
