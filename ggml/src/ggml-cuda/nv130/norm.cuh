#pragma once

#include "nv130/common.cuh"

// NV130 (sm_60): Fused RMSNorm + Mul + NVFP4 activation even/odd pack.
// Writes both standard F32 mul output (for any non-NVFP4 consumers) and
// pre-packed NVFP4 activation scratch (consumed by following nv130-fp4 MUL_MAT).
bool ggml_cuda_try_rms_norm_fused_fp4_pack(ggml_backend_cuda_context & ctx,
                                           const ggml_cgraph *         cgraph,
                                           int                         i);

// NV130 (sm_60): Fused UNARY(SiLU/Sigmoid)+MUL + NVFP4 activation even/odd pack.
bool ggml_cuda_try_unary_mul_fused_fp4_pack(ggml_backend_cuda_context & ctx,
                                            const ggml_cgraph *         cgraph,
                                            int                         i);

// Universal (NV130/NV134/NV168): Fused RMSNorm + Mul + Q8_1 quantization directly into ctx.q8_1_cache.
// Eliminates the separate quantize_q8_1 launch and VRAM round-trip before MMVQ.
bool ggml_cuda_try_rms_norm_fused_q8_1(ggml_backend_cuda_context & ctx,
                                       const ggml_cgraph *         cgraph,
                                       int                         i);

// Universal (NV130/NV134/NV168): Fused UNARY(SiLU/Sigmoid)+MUL + Q8_1 into ctx.q8_1_cache.
bool ggml_cuda_try_unary_mul_fused_q8_1(ggml_backend_cuda_context & ctx,
                                        const ggml_cgraph *         cgraph,
                                        int                         i);

// Universal (NV130/NV134/NV168): Fused GLU(SwiGLU) or UNARY(SiLU) + Q8_1 into ctx.q8_1_cache.
bool ggml_cuda_try_act_fused_q8_1(ggml_backend_cuda_context & ctx,
                                  const ggml_cgraph *         cgraph,
                                  int                         i);

// Universal (NV130/NV134/NV168): Fused DSV4_HC_PRE + Q8_1 into ctx.q8_1_cache.
bool ggml_cuda_try_dsv4_hc_pre_fused_q8_1(ggml_backend_cuda_context & ctx,
                                          const ggml_cgraph *         cgraph,
                                          int                         i);

// Universal (NV130/NV134/NV168): Fused SCALE (+ optional split VIEWs) + UNARY(SiLU) + Q8_1.
// Returns nodes_to_skip (> 0) on hit, or 0 on fallback.
int ggml_cuda_try_scale_silu_fused_q8_1(ggml_backend_cuda_context & ctx,
                                        const ggml_cgraph *         cgraph,
                                        int                         i);

// Universal (NV130/NV134/NV168): Fused residual ADD + RMSNorm + Mul + (NVFP4 pack | Q8_1).
// Writes add_dst = a + b (preserving skip connections), mul_dst, and packed activation scratch/cache.
bool ggml_cuda_try_add_rms_norm_fused_pack(ggml_backend_cuda_context & ctx,
                                           const ggml_cgraph *         cgraph,
                                           int                         i,
                                           bool                        require_ar = false);

// NV130 (sm_60): Fused deferred P2P AllReduce add (Lamport -0.0 or event-fenced) + post-norm
// RMS_NORM -> MUL -> ADD (Gemma/Muse residual pattern), eliminating standalone ar_p2p_add launches.
bool ggml_cuda_try_ar_rms_norm_mul_add(ggml_backend_cuda_context & ctx,
                                       const ggml_cgraph *         cgraph,
                                       int                         i);

// NV130 (sm_60): 1-CTA-per-row (4 warps along K) Q8_0 super4 x Q8_1 GEMV for small-M large-K
// matrices (e.g. Qwen4 hc_down_inject M=260, K=8192) that underfill 56 SMs with 4-row CTAs.
bool ggml_cuda_try_q8_0_row_mmvq_sm60(ggml_backend_cuda_context & ctx,
                                      const void *                vx,
                                      const void *                vy_q8_1,
                                      float *                     dst,
                                      int64_t                     ne00,
                                      int64_t                     ne01,
                                      int64_t                     s01_blocks);

// All chips: Fused [MUL_MAT(F32, [K,1]) ->] [UNARY(SIGMOID) on [1, N]] -> MUL([M, N], [1, N]) -> ADD([M, N], [M, N])
// Returns nodes_to_skip (3, 2, or 1) on hit, or 0 on fallback.
int ggml_cuda_try_shexp_tail_fused(ggml_backend_cuda_context & ctx,
                                   const ggml_cgraph *         cgraph,
                                   int                         i);

// NV130 (sm_60): Optional cached FP16 copy of F32 MoE router weight tensor (freed with buffer).
const void * ggml_cuda_get_router_f16_weight(const ggml_tensor * t, cudaStream_t stream);

// NV130 (sm_60): Fused MoE weighted reduction + shared-expert gate/up/SwiGLU/down/gate-tail (5 -> 2 kernels).
// Replaces moe_weighted_reduction, shexp_gate_up, q8_0_pack_y_h2, shexp_down (fixing 50% dead lanes at K=256),
// and 1-CTA shexp_gate_tail_f32 with two deterministic launches (zero atomicAdd).
int ggml_cuda_try_shexp_moe_fused_sm60(ggml_backend_cuda_context & ctx,
                                       const ggml_cgraph *         cgraph,
                                       int                         i,
                                       int                         moe_node_count,
                                       const ggml_tensor *         experts,
                                       const ggml_tensor *         expert_scale,
                                       const ggml_tensor *         weights,
                                       const ggml_tensor *         moe_dst);

// NV130 (sm_60): Fused F32 router GEMV (M=256, N=1) + softmax top-k MoE selection.
// Uses 64 CTAs x 4 rows/CTA + mmvf_splitk_ws/retire barrier + compact warp top-k.
bool ggml_cuda_launch_f32_router_topk_moe_sm60(ggml_backend_cuda_context & ctx,
                                               const ggml_tensor *         w_gate,
                                               const ggml_tensor *         x_in,
                                               ggml_tensor *               weights,
                                               ggml_tensor *               ids,
                                               const ggml_tensor *         denom,
                                               const ggml_tensor *         scale,
                                               const ggml_cgraph *         cgraph    = nullptr,
                                               int                         after_idx = -1);

// All chips: Fused [SCALE ->] [UNARY(SIGMOID) -> SCALE ->] DSV4_HC_POST + RMS_NORM + MUL (+ optional Q8_1).
// Writes both post_dst (residual stream) and mul_dst, plus Q8_1 cache if an MMVQ consumer follows.
// Returns nodes_to_skip (> 0) on hit, or 0 on fallback.
int ggml_cuda_try_hc_post_rms_norm_mul_q8_1(ggml_backend_cuda_context & ctx,
                                            const ggml_cgraph *         cgraph,
                                            int                         i,
                                            bool                        require_ar = false);

// NV130 (sm_60): Fused hc_down_inject (Q8_0 super4 MUL_MAT, M<=512, K>=4096, N=1..4) + SCALE + VIEWs + SILU(lo).
// Uses subnormal HFMA2 (zero software dp4a) and eliminates 81 standalone scale_silu launches/tok.
// Returns nodes_to_skip (> 0) on hit, or 0 on fallback.
int ggml_cuda_try_hc_down_scale_silu_sm60(ggml_backend_cuda_context & ctx,
                                          const ggml_cgraph *         cgraph,
                                          int                         i,
                                          const half *                pre_y_f16 = nullptr,
                                          bool                        dry_run   = false);

// All chips: Fused GDN norm_gated: RMS_NORM(head=128) * ssm_norm * SILU/SIGMOID(gate)
// (+ optional FP4, Q8_1, Y16, or Q8_0_H2 pack; allows optional VIEW before UNARY).
// Returns nodes_to_skip (3 or 4) on hit, or 0 on fallback.
int ggml_cuda_try_gdn_norm_gated_pack(ggml_backend_cuda_context & ctx,
                                      const ggml_cgraph *         cgraph,
                                      int                         i);

// All chips: Fused strided CONT(3D view) + UNARY(SIGMOID) + MUL (+ optional pack).
// Eliminates standalone cpy_scalar for interleaved [q|gate] attention output gating.
// Returns nodes_to_skip (2) on hit, or 0 on fallback.
int ggml_cuda_try_cont_unary_mul_fused_q8_1(ggml_backend_cuda_context & ctx,
                                            const ggml_cgraph *         cgraph,
                                            int                         i);

// All chips: Fused QSA kpool repooling (GET_ROWS + 4-way mean + SCALE + RMS_NORM + MUL + ROPE + SET_ROWS).
// Replaces 8 tiny kernels/layer (16-17 cgraph nodes) with 1 warp-cooperative kernel.
// Returns nodes_to_skip (15 or 16) on hit, or 0 on fallback.
int ggml_cuda_try_kpool_repool_fused(ggml_backend_cuda_context & ctx,
                                     const ggml_cgraph *         cgraph,
                                     int                         i);

// All chips: Fused w_up (Q8_0 super4 MUL_MAT, K=256, N=1..4 on NV130 / N=1 on NV134/NV168)
// + DSV4_HC_PRE (gated) (+ optional Q8_1 and/or NVFP4 scratch pack).
// Eliminates intermediate gate VRAM write/read and DSV4_HC_PRE launch.
// Returns nodes_to_skip (> 0) on hit, or 0 on fallback.
int ggml_cuda_try_hc_up_pre_q8_1(ggml_backend_cuda_context & ctx,
                                 const ggml_cgraph *         cgraph,
                                 int                         i,
                                 const half *                pre_xn_f16 = nullptr,
                                 bool                        dry_run    = false);

// All chips: Fused 1D dilated depthwise conv (IM2COL + RESHAPE + MUL_MAT + PERMUTE + CONT [+ RESHAPE + SILU]).
// Eliminates im2col expansion, batched M=1 cuBLAS HGEMM, and scalar transpose (e.g. Qwen4 PLE conv).
// Returns nodes_to_skip (4 or 6) on hit, or 0 on fallback.
int ggml_cuda_try_ple_conv1d_trans_silu(ggml_backend_cuda_context & ctx,
                                        const ggml_cgraph *         cgraph,
                                        int                         i);
