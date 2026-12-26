#pragma once

#include "common-context.cuh"
#include "ssm-conv.cuh"
#include "ggml.h"

// fused-kernel recurrent-state output; strides in elements (per-seq stride is always D, set in-kernel)
struct ggml_cuda_gated_delta_net_fused_cache {
    float * data;        // rollback slot 0
    int64_t slot_stride; // between rollback slots (0 when K==1)

    // rs_replay: the cpys of the k, v, g, beta inputs into the pending rows, null when not fused
    float * in_dst[4] = {};
    int64_t in_nb2[4] = {}; // token stride in elements
    int64_t in_nb3[4] = {}; // seq stride in elements
};

// optional inline alpha-gate (softplus(alpha + dt) * a) + beta (sigmoid(beta)) fusion for NV130 small-N
struct ggml_cuda_gdn_gate_fusion {
    const float * alpha_raw = nullptr;
    const float * ssm_dt    = nullptr;
    const float * ssm_a     = nullptr;
    const float * beta_raw  = nullptr;
    int64_t       sa_h      = 0;
    int64_t       sa_t      = 0;
    int64_t       sa_s      = 0;
    int64_t       sb_h      = 0;
    int64_t       sb_t      = 0;
    int64_t       sb_s      = 0;
};

inline bool nv_opt_gdn()           { return nv_opt_global(); }
inline bool nv_opt_gdn_conv_fuse() { return nv_opt_global(); }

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

bool ggml_cuda_gdn_can_fuse_gates_n1_sm60(const ggml_backend_cuda_context & ctx,
                                          const ggml_tensor *               gdn,
                                          const ggml_cuda_gated_delta_net_fused_cache * cache);

void ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// same op, but writes the snapshot(s) into the cache instead of dst (see ggml_cuda_try_gdn_cache_fusion)
void ggml_cuda_op_gated_delta_net_fused_cache(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
                                              ggml_cuda_gated_delta_net_fused_cache cache);

// fused beta/alpha gate prep + optional state cache cpy (NV130 N=1 fast float2 path)
void ggml_cuda_op_gated_delta_net_fused_gates(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
                                              const ggml_cuda_gated_delta_net_fused_cache * cache,
                                              const ggml_cuda_gdn_gate_fusion & gates);

// helper implemented in ggml-cuda.cu to evaluate an intervening independent MUL_MAT (e.g. ssm_beta)
void ggml_cuda_eval_mul_mat_node(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// the inputs that the kernel computes itself: q and k as rms_norm + scale of the raw rows, beta as the sigmoid of
// the logits, the gate as softplus(alpha + dt)*a. alpha has the strides of beta
struct ggml_cuda_gated_delta_net_prologue {
    const ggml_tensor * q;        // the raw rows, of the type of the q of the gdn
    const ggml_tensor * k;
    float               eps;      // of the rms_norm
    float               qk_scale; // of the scale after it
    const float *       beta;
    int64_t             sb1, sb2, sb3;
    const float *       alpha;
    const float *       dt;       // [H]
    const float *       a;        // [H]
};

// whether dst with these fused stores runs the kernel that takes the tokens one by one, the only one with a prologue
bool ggml_cuda_gated_delta_net_prologue_supported(int device, const ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache & cache);

// the gdn with the fused stores and the prologue (see ggml_cuda_try_fuse_gdn_prologue)
void ggml_cuda_op_gated_delta_net_prologue(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
                                           ggml_cuda_gated_delta_net_fused_cache cache,
                                           ggml_cuda_gated_delta_net_prologue pro);

// NV130 fused ssm_conv_state/hist + q/k rms_norm+scale + alpha/beta gates + gated_delta_net + cache stores
bool ggml_cuda_op_gated_delta_net_conv_prologue(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
                                                const ggml_cuda_gated_delta_net_fused_cache & cache,
                                                const ggml_cuda_gated_delta_net_prologue & pro,
                                                const ggml_cuda_ssm_conv_state<float> & conv,
                                                const ggml_tensor * conv_w);
