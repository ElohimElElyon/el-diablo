#pragma once

#include "gated_delta_net.cuh"

bool nv_gdn_chunked_sm60_supported(int device, const ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache * cache);

bool nv130_gdn_try_prologue(
        ggml_backend_cuda_context & ctx,
        const float * q_d, const float * k_d, const float * v_d,
        const float * g_d, const float * b_d, const float * s_d,
        float * dst_d, float * state_d,
        int64_t S_v, int64_t H, int64_t n_tokens, int64_t n_seqs,
        int64_t sq1, int64_t sq2, int64_t sq3,
        int64_t sv1, int64_t sv2, int64_t sv3,
        int64_t sb1, int64_t sb2, int64_t sb3,
        uint32_t neqk1, uint32_t rq3, float scale,
        bool has_pend, const gdn_replay_args & rep, cudaStream_t stream);

void nv130_gdn_launch_chunked(
        ggml_backend_cuda_context & ctx,
        const float * q_d, const float * k_d, const float * v_d,
        const float * g_d, const float * b_d, const float * chunk_state_in,
        float * dst_d, float * state_d,
        int64_t H, int64_t n_tokens, int64_t n_seqs,
        int64_t sq1, int64_t sq2, int64_t sq3,
        int64_t sv1, int64_t sv2, int64_t sv3,
        int64_t sb1, int64_t sb2, int64_t sb3,
        uint32_t neqk1, uint32_t rq3, float scale, cudaStream_t stream);

bool nv130_gdn_try_small_n(
        ggml_backend_cuda_context & ctx,
        const float * q_d, const float * k_d, const float * v_d,
        const float * g_d, const float * b_d, const float * s_d,
        float * dst_d, float * state_d,
        int64_t S_v, int64_t H, int64_t n_tokens, int64_t n_seqs,
        int64_t sq1, int64_t sq2, int64_t sq3,
        int64_t sv1, int64_t sv2, int64_t sv3,
        int64_t sb1, int64_t sb2, int64_t sb3,
        uint32_t neqk1, uint32_t rq3, float scale,
        bool kda, bool keep_rs, bool has_pend,
        const gdn_replay_args & rep,
        const ggml_cuda_gdn_gate_fusion * gates, cudaStream_t stream);
