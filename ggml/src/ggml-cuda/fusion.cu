#include "fusion.cuh"
#include "graph.cuh"
#include "binbcast.cuh"
#include "dsv4-hc.cuh"
#include "fp8.cuh"
#include "nv130/matmul/fp4.cuh"
#include "nv130/matmul/int4.cuh"
#include "nv130/matmul/fp8.cuh"
#include "nv130/norm.cuh"
#include "nv130/matmul/quant.cuh"
#include "gated_delta_net.cuh"
#include "inkling2.cuh"
#include "lightning-indexer.cuh"
#include "top-k.cuh"
#include "mmq.cuh"
#include "mmq-few.cuh"
#include "mmvf.cuh"
#include "mmvq.cuh"
#include "moe-weighted-reduction.cuh"
#include "norm.cuh"
#include "rope.cuh"
#include "snake.cuh"
#include "softcap.cuh"
#include "ssm-conv.cuh"
#include "ssm-scan.cuh"
#include "topk-moe.cuh"
#include "unary.cuh"

#include <cstring>
#include <initializer_list>

// the weight scale forms that the fused gate/up/GLU kernels apply: per-tensor or per-expert, NVFP4 (mmvq/mmq) or F8 (mmvf)
static bool ggml_cuda_mm_weight_scale_fusable(const ggml_tensor * mm) {
    const ggml_tensor * s = ggml_get_src_scale(mm, 0);
    return s && s->type == GGML_TYPE_F32 && ggml_is_contiguous(s) &&
        ggml_nelements(s) == (mm->op == GGML_OP_MUL_MAT_ID ? mm->src[0]->ne[2] : 1) &&
        (mm->src[0]->type == GGML_TYPE_NVFP4 || mm->src[0]->type == GGML_TYPE_F8_E4M3);
}

static bool ggml_cuda_should_fuse_fp8_block128(const ggml_tensor * ffn_up,
                                               const ggml_tensor * ffn_gate,
                                               const ggml_tensor * glu) {
    if (!nv_opt_fp8()) {
        return false;
    }
    const int dev = ggml_cuda_get_device();
    const int cc  = ggml_cuda_info().devices[dev].cc;
    if (!nv_is_130(cc)) {
        return false;
    }
    const bool is_mmid = ffn_up->op == GGML_OP_MUL_MAT_ID;
    if (ffn_up->src[0]->type != GGML_TYPE_F8_E4M3 || ffn_gate->src[0]->type != GGML_TYPE_F8_E4M3 ||
        ffn_up->src[1]->type != GGML_TYPE_F32     || glu->type != GGML_TYPE_F32) {
        return false;
    }
    const ggml_tensor * up_s   = ggml_get_src_scale(ffn_up, 0);
    const ggml_tensor * gate_s = ggml_get_src_scale(ffn_gate, 0);
    return ggml_cuda_fp8_is_block128(ffn_up->src[0], up_s, is_mmid) &&
           ggml_cuda_fp8_is_block128(ffn_gate->src[0], gate_s, is_mmid);
}

static bool ggml_cuda_should_fuse_mul_mat(const ggml_tensor * ffn_up,
                                          const ggml_tensor * ffn_gate,
                                          const ggml_tensor * glu,
                                          const ggml_tensor * ffn_up_bias = nullptr,
                                          const ggml_tensor * ffn_gate_bias = nullptr) {
    const bool has_bias = ffn_up_bias != nullptr || ffn_gate_bias != nullptr;

    if (has_bias && (!ffn_up_bias || !ffn_gate_bias)) {
        return false;
    }

    const bool is_mul_mat     = ffn_up->op == GGML_OP_MUL_MAT     && ffn_gate->op == GGML_OP_MUL_MAT     && glu->op == GGML_OP_GLU;
    const bool is_mul_mat_id  = ffn_up->op == GGML_OP_MUL_MAT_ID  && ffn_gate->op == GGML_OP_MUL_MAT_ID  && glu->op == GGML_OP_GLU;

    GGML_ASSERT(ffn_up && ffn_gate && glu);

    if (!is_mul_mat && !is_mul_mat_id) {
        return false;
    }

    if (ggml_get_src_scale(ffn_up, 0) || ggml_get_src_scale(ffn_gate, 0)) {
        const bool block128_ok = !has_bias && ggml_cuda_should_fuse_fp8_block128(ffn_up, ffn_gate, glu);
        if (!block128_ok && (!ggml_cuda_mm_weight_scale_fusable(ffn_up) || !ggml_cuda_mm_weight_scale_fusable(ffn_gate))) {
            return false;
        }
    }

    const ggml_op expected_bias_op = is_mul_mat ? GGML_OP_ADD : GGML_OP_ADD_ID;
    const ggml_tensor * ffn_up_out   = has_bias ? ffn_up_bias   : ffn_up;
    const ggml_tensor * ffn_gate_out = has_bias ? ffn_gate_bias : ffn_gate;

    if (glu->src[0] != ffn_gate_out || glu->src[1] != ffn_up_out) {
        return false;
    }

    if (has_bias) {
        if (ffn_up_bias->op != expected_bias_op || ffn_gate_bias->op != expected_bias_op) {
            return false;
        }

        if (expected_bias_op == GGML_OP_ADD) {
            const bool up_has_mul   = ffn_up_bias->src[0] == ffn_up || ffn_up_bias->src[1] == ffn_up;
            const bool gate_has_mul = ffn_gate_bias->src[0] == ffn_gate || ffn_gate_bias->src[1] == ffn_gate;
            if (!up_has_mul || !gate_has_mul) {
                return false;
            }
        } else { // GGML_OP_ADD_ID
            if (ffn_up_bias->src[0] != ffn_up || ffn_gate_bias->src[0] != ffn_gate) {
                return false;
            }
            if (ffn_up_bias->src[2] != ffn_up->src[2] || ffn_gate_bias->src[2] != ffn_gate->src[2]) {
                return false;
            }
        }
    }

    if (ffn_up->src[0]->type != ffn_gate->src[0]->type || !ggml_are_same_shape(ffn_up->src[0], ffn_gate->src[0]) ||
        !ggml_are_same_stride(ffn_up->src[0], ffn_gate->src[0])) {
        return false;
    }

    if (ffn_up->src[1] != ffn_gate->src[1]) {
        return false;
    }

    if (is_mul_mat_id && ffn_up->src[2] != ffn_gate->src[2]) {
        return false;
    }

    static constexpr std::array<ggml_glu_op, 4> valid_glu_ops = { GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU, GGML_GLU_OP_SWIGLU_OAI, GGML_GLU_OP_SWIGLU_CLAMP };

    if (std::find(valid_glu_ops.begin(), valid_glu_ops.end(), ggml_get_glu_op(glu)) == valid_glu_ops.end()) {
        return false;
    }

    if (const bool swapped = ggml_get_op_params_i32(glu, 1); swapped) {
        return false;
    }

    return true;
}

static bool ggml_cuda_should_fuse_mul_mat_vec_f(const ggml_tensor * tensor, const ggml_tensor * gate = nullptr) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    const bool is_mul_mat_id = tensor->op == GGML_OP_MUL_MAT_ID;

    bool use_mul_mat_vec_f =
        (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16 ||
         src0->type == GGML_TYPE_F8_E4M3) &&
        (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16) && dst->type == GGML_TYPE_F32;

    const int  dev       = ggml_cuda_get_device();
    const int  cc        = ggml_cuda_info().devices[dev].cc;
    const int  warp_size = ggml_cuda_info().devices[dev].warp_size;
    const bool has_tc    = ggml_cuda_info().devices[dev].has_tensor_cores;
    const int64_t ne11  = is_mul_mat_id ? src1->ne[2] : src1->ne[1];
    // a MUL_MAT_ID with an F32 src1 keeps the MUL_MAT rule here, with a BF16 src1 it takes MMVF where
    // ggml_cuda_mul_mat_id does, since MMF can not read a BF16 src1
    const bool mul_mat_id_rule = is_mul_mat_id && src1->type == GGML_TYPE_BF16;
    use_mul_mat_vec_f = use_mul_mat_vec_f && ggml_cuda_should_use_mmvf(src0, src1->type, cc, warp_size, ne11, mul_mat_id_rule, has_tc);

    if (gate && !ggml_cuda_should_use_mmvf(gate->src[0], src1->type, cc, warp_size, ne11, mul_mat_id_rule, has_tc)) {
        return false;
    }

    //we only support fusion for ncols_dst = 1
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] != 1) {
        return false;
    }


    return use_mul_mat_vec_f;
}

bool ggml_cuda_should_fuse_mul_mat_vec_q(const ggml_tensor * tensor) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                                   ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) &&
                                   src0->view_src;

    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    bool use_mul_mat_vec_q = ggml_cuda_should_use_mmvq(src0->type, cc, src1->ne[1]) && !bad_padding_clear &&
                             (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16) && dst->type == GGML_TYPE_F32;

    // fusion is not universally faster on Pascal, except NV134 (sm_61) where dp4a MMVQ GLU wins cleanly.
    if (cc < GGML_CUDA_CC_VOLTA && !(nv_opt_q() && nv_is_134(cc))) {
        return false;
    }
    //we only support fusion for ncols_dst = 1
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] > get_mmvq_mmid_max_batch(src0->type, cc)) {
        return false;
    }

    // do not fuse the matmuls that few-row MMQ takes in ggml_cuda_mul_mat_id
    if (tensor->op == GGML_OP_MUL_MAT_ID && ggml_cuda_should_use_mmq_few(src0, src1, tensor->src[2], tensor, cc)) {
        return false;
    }

    return use_mul_mat_vec_q;
}

static bool ggml_cuda_match_shared_expert(const ggml_cgraph * graph, int routed_idx, int shared_idx) {
    if (routed_idx + 2 >= graph->n_nodes || shared_idx + 2 >= graph->n_nodes || shared_idx < routed_idx + 3) {
        return false;
    }
    const int nodes[] = { routed_idx, routed_idx + 1, routed_idx + 2, shared_idx, shared_idx + 1, shared_idx + 2 };
    const ggml_op ops[] = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU,
                           GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU };
    const int outputs[] = { routed_idx + 2, shared_idx + 2 };
    if (!ggml_can_fuse_subgraph_ext(graph, nodes, 6, ops, outputs, 2)) {
        return false;
    }

    const ggml_tensor * routed = graph->nodes[routed_idx + 2];
    const ggml_tensor * shared = graph->nodes[shared_idx + 2];
    const ggml_tensor * gate = routed->src[0];
    const ggml_tensor * up = routed->src[1];
    const ggml_tensor * shared_gate = shared->src[0];
    const ggml_tensor * shared_up = shared->src[1];
    const auto is_pair = [&](const ggml_tensor * a, const ggml_tensor * b, int idx) {
        return (a == graph->nodes[idx] && b == graph->nodes[idx + 1]) ||
               (b == graph->nodes[idx] && a == graph->nodes[idx + 1]);
    };
    // only batch-size independent checks here: graph_optimize must produce the same graph topology for every ubatch
    // size, otherwise ggml-alloc has to re-reserve (and the scheduler to synchronize) at runtime.
    // the MMVQ batch size check is done in ggml_cuda_try_fuse
    if (!is_pair(gate, up, routed_idx) || !is_pair(shared_gate, shared_up, shared_idx) ||
            !ggml_cuda_should_fuse_mul_mat(up, gate, routed) ||
            !ggml_cuda_should_fuse_mul_mat(shared_up, shared_gate, shared) ||
            ggml_get_src_scale(up, 0) || ggml_get_src_scale(shared_up, 0) ||
            !up->src[0]->buffer ||
            !ggml_is_quantized(up->src[0]->type)) {
        return false;
    }
    const ggml_tensor * input = up->src[1];
    const ggml_tensor * weight = up->src[0];
    const ggml_tensor * shared_weight = shared_up->src[0];
    if (input->op != GGML_OP_RESHAPE || input->src[0] != shared_up->src[1] ||
            input->ne[1] != 1 || input->ne[3] != 1 || !ggml_is_contiguous(input) ||
            !ggml_is_contiguous(shared_up->src[1]) || !ggml_is_matrix(shared_up->src[1]) ||
            weight->type != shared_weight->type || weight->ne[0] != shared_weight->ne[0] ||
            weight->ne[1] != shared_weight->ne[1] || weight->nb[1] != shared_weight->nb[1] || weight->ne[3] != 1 ||
            !ggml_is_matrix(shared_weight) || !ggml_is_contiguous(shared_weight) ||
            !ggml_is_contiguous(shared_gate->src[0]) || !ggml_is_contiguous(routed) || !ggml_is_contiguous(shared)) {
        return false;
    }
    if (shared_weight->op != GGML_OP_NONE || shared_gate->src[0]->op != GGML_OP_NONE ||
            ggml_get_glu_op(routed) != ggml_get_glu_op(shared) ||
            ggml_get_op_params_f32(routed, 3) != ggml_get_op_params_f32(shared, 3)) {
        return false;
    }
    return true;
}

// Buffer- and batch-size independent, so graph_optimize produces the same graph topology for every ubatch size (see #29986).
static bool ggml_cuda_mul_mat_q_fusion_matches(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu, const int device) {
    const ggml_tensor * x_up = up->src[0];
    const ggml_tensor * y    = up->src[1];

    if ((up->op != GGML_OP_MUL_MAT && up->op != GGML_OP_MUL_MAT_ID) || !ggml_cuda_mmq_fusion_supported(x_up->type) ||
            (y->type != GGML_TYPE_F32 && y->type != GGML_TYPE_BF16)) {
        return false;
    }

    // The fused kernel is only compiled for weights whose rows fill whole tiles (no fallback).
    if (ggml_cuda_mmq_needs_fallback(x_up->ne[1])) {
        return false;
    }

    if (!ggml_cuda_should_fuse_mul_mat(up, gate, glu)) {
        return false;
    }

    // The fused kernel runs both MUL_MATs at one src1 precision, see ggml_cuda_mul_mat_q.
    if (ggml_prec_get_src(up, 1) != ggml_prec_get_src(gate, 1)) {
        return false;
    }

    // The fused write-back applies SWIGLU_OAI with the default alpha and limit of ggml_cuda_op_swiglu_oai_single.
    if (ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU_OAI && (ggml_get_op_params_f32(glu, 2) != 1.702f || ggml_get_op_params_f32(glu, 3) != 7.0f)) {
        return false;
    }

    // NVIDIA only: the fused write-back relies on the MMA accumulator layout.
    return turing_mma_available(ggml_cuda_info().devices[device].cc, ggml_cuda_info().devices[device].has_tensor_cores);
}

static bool ggml_cuda_should_fuse_mul_mat_q(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu) {
    // A hinted matmul can be fused, but its unfused path may be faster (e.g. FWHT for GGML_HINT_SRC0_IS_HADAMARD).
    if (ggml_get_op_params_i32(up, 1) != GGML_HINT_NONE || ggml_get_op_params_i32(gate, 1) != GGML_HINT_NONE) {
        return false;
    }

    // The padding of a compute-buffer weight that is a view cannot be cleared, see ggml_cuda_mul_mat.
    const auto bad_padding_clear = [](const ggml_tensor * x) {
        return ggml_backend_buffer_get_usage(x->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
            ggml_nbytes(x) != ggml_backend_buffer_get_alloc_size(x->buffer, x) && x->view_src;
    };
    const int device = ggml_cuda_get_device();
    if (!ggml_cuda_mul_mat_q_fusion_matches(up, gate, glu, device) || bad_padding_clear(up->src[0]) || bad_padding_clear(gate->src[0])) {
        return false;
    }

    // The batch size checks are done here, not in ggml_cuda_mul_mat_q_fusion_matches.
    const ggml_tensor * x_up = up->src[0];
    const ggml_tensor * y    = up->src[1];
    const bool          has_tc = ggml_cuda_info().devices[device].has_tensor_cores;
    const int           cc     = ggml_cuda_info().devices[device].cc;

    // For MUL_MAT_ID: the MMVQ/MMQ choice of ggml_cuda_mul_mat_id, with the nominal tiles of all experts (the per-expert token counts are only known on the GPU).
    const bool    is_id     = up->op == GGML_OP_MUL_MAT_ID;
    const int64_t ncols     = is_id ? y->ne[2]    : y->ne[1];
    const int64_t nchannels = is_id ? x_up->ne[2] : y->ne[2]*y->ne[3];
    const bool    use_mmvq  = is_id ? ncols <= get_mmvq_mmid_max_batch(x_up->type, cc) : ggml_cuda_should_use_mmvq(x_up->type, cc, ncols);
    // do not fuse the matmuls that few-row MMQ takes in ggml_cuda_mul_mat; for MUL_MAT_ID the fused MMQ keeps the expert gate and up
    if (!is_id && ggml_cuda_should_use_mmq_few(x_up, y, nullptr, up, cc)) {
        return false;
    }
    if (use_mmvq || !ggml_cuda_should_use_mmq(x_up->type, cc, ncols, /*n_experts =*/ is_id ? x_up->ne[2] : 0, has_tc)) {
        return false;
    }

    // The fused kernel needs one block per tile (no stream-k split), so only fuse if the tiling is efficient.
    return ggml_cuda_mmq_fusion_is_efficient(x_up->type, ggml_prec_get_src(up, 1), x_up->ne[1], ncols, nchannels, device);
}

static bool ggml_cuda_should_fuse_rope_set_rows(const ggml_tensor * rope,
                                                const ggml_tensor * view,
                                                const ggml_tensor * set_rows) {

    if (rope->op != GGML_OP_ROPE || view->op != GGML_OP_VIEW || set_rows->op != GGML_OP_SET_ROWS) {
        return false;
    }
    // ne3 not tested
    if (rope->src[0]->ne[3] != 1) {
        return false;
    }

    const bool f8_set_rows = (set_rows->type == GGML_TYPE_F8_E4M3) &&
        nv_opt_fa() && rope->type == GGML_TYPE_F32 && rope->src[0]->type == GGML_TYPE_F32;
    const int rope_n_offs = ((const int32_t *) rope->op_params)[15];
    const bool nvfp4_set_rows = (set_rows->type == GGML_TYPE_NVFP4) &&
        nv_opt_fa() && rope->type == GGML_TYPE_F32 && rope->src[0]->type == GGML_TYPE_F32 &&
        rope_n_offs == 0 && (rope->ne[0] % QK_NVFP4 == 0) && rope->ne[0] <= 1024;
    if (!f8_set_rows && !nvfp4_set_rows && set_rows->type != GGML_TYPE_F32 && set_rows->type != GGML_TYPE_F16 && set_rows->type != GGML_TYPE_BF16) {
        return false;
    }

    // BF16 rope fuses into an F16 or BF16 cache, other ropes not into a BF16 cache
    if (rope->type == GGML_TYPE_BF16 ? set_rows->type == GGML_TYPE_F32 : set_rows->type == GGML_TYPE_BF16) {
        return false;
    }

    if (set_rows->src[1]->type != GGML_TYPE_I64) {
        return false;
    }

    // The view should flatten two dims of rope into one dim
    if (!ggml_is_contiguous(view) || view->ne[0] != rope->ne[0] * rope->ne[1]) {
        return false;
    }

    // Only norm/neox/multi shaders have the fusion code
    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX &&
        mode != GGML_ROPE_TYPE_MROPE && mode != GGML_ROPE_TYPE_IMROPE) {
        return false;
    }

    return true;
}

static bool ggml_cuda_should_fuse_rms_norm_mul_rope(const ggml_tensor * rms_norm,
                                                    const ggml_tensor * mul,
                                                    const ggml_tensor * rope) {
    if (rms_norm->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || rope->op != GGML_OP_ROPE) {
        return false;
    }

    if (rms_norm->src[0]->type != GGML_TYPE_F32 || rms_norm->type != GGML_TYPE_F32 ||
        mul->src[0]->type != GGML_TYPE_F32 || mul->src[1]->type != GGML_TYPE_F32 ||
        mul->type != GGML_TYPE_F32 || rope->type != GGML_TYPE_F32) {
        return false;
    }

    if (rope->src[0] != mul) {
        return false;
    }

    //if rms norm is the B operand, then we don't handle broadcast
    if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
        return false;
    }

    if (!ggml_are_same_shape(rms_norm, mul)) {
        return false;
    }

    //rms_norm kernel assumes contiguous rows
    if (!ggml_is_contiguous_rows(rms_norm->src[0]) ||
        !ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
        return false;
    }

    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX &&
        mode != GGML_ROPE_TYPE_MROPE && mode != GGML_ROPE_TYPE_IMROPE) {
        return false;
    }

    if (mode & GGML_ROPE_TYPE_MROPE) {
        int sections[4];
        memcpy(sections, (const int32_t *) rope->op_params + 11, sizeof(int) * 4);
        const int sect_dims = sections[0] + sections[1] + sections[2] + sections[3];
        if ((sections[0] <= 0 && sections[1] <= 0 && sections[2] <= 0) || sect_dims <= 0) {
            return false;
        }
    }

    const int n_dims = ((const int32_t *) rope->op_params)[1];
    if (n_dims % 2 != 0 || rope->src[0]->ne[0] % 2 != 0) {
        return false;
    }

    // ggml_rope_set_offset is not yet supported in the fused kernel
    const int n_offs = ((const int32_t *) rope->op_params)[15];
    if (n_offs != 0) {
        return false;
    }

    return true;
}

// match gated_delta_net + the strided cpy that scatters its state snapshots into the cache
// (slot i -> rollback group i, slot 0 newest), so the kernel can write them and skip the cpy.
static int ggml_cuda_try_gdn_cache_fusion(
        const ggml_backend_cuda_context & ctx,
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_gated_delta_net_fused_cache & fused_state_cpy) {
    const ggml_tensor * gdn = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the gdn output must not be a graph output
    if (gdn->op != GGML_OP_GATED_DELTA_NET || gdn->type != GGML_TYPE_F32 ||
        (gdn->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const ggml_tensor * src_v     = gdn->src[2];
    const int64_t       S_v       = src_v->ne[0];
    const int64_t       H         = src_v->ne[1];
    const int64_t       n_tokens  = src_v->ne[2];
    const int64_t       n_seqs    = src_v->ne[3];
    const int64_t       D         = S_v * S_v * H;
    const int64_t       K         = ggml_get_op_params_i32(gdn, 0); // snapshot slot count
    const int64_t       n_written = std::min<int64_t>(n_tokens, K); // newest n_written slots are written

    // snapshot tail starts right after the attention scores
    const size_t tail_off = ggml_row_size(GGML_TYPE_F32, S_v * H * n_tokens * n_seqs);

    // snapshot cpy is the first real node after the gdn (skip views/no-ops)
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the gdn snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this gdn's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != gdn || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view; require nb[1] == D (the per-seq stride the kernel
    // assumes). ggml_cpy pins src to the same element count.
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    if (dst->op != GGML_OP_VIEW || dst->type != GGML_TYPE_F32 || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) || dst->nb[1] != (size_t) ggml_row_size(GGML_TYPE_F32, D)) {
        return 0;
    }

    fused_state_cpy.data        = (float *) dst->data; // rollback group 0 (newest)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / sizeof(float)) : 0;

    // rs_replay: the next 4 real nodes may store the k, v, g, beta inputs into the pending rows
    if (gdn->src[6] != nullptr && gdn->src[3]->ne[0] == 1) {
        int    j = node_idx + skip + 1;
        int    skip_in = skip;
        float * in_dst[4];
        int64_t in_nb2[4];
        int64_t in_nb3[4];
        int i = 0;
        for (; i < 4 && j < cgraph->n_nodes; ++j) {
            const ggml_tensor * n = cgraph->nodes[j];
            if (ggml_cuda_is_view_or_noop(n)) {
                continue;
            }
            const ggml_tensor * in = gdn->src[1 + i];
            const ggml_tensor * d  = n->src[1];
            // the cpy reads the whole input, directly or through a view of the same data
            const ggml_tensor * s0 = n->src[0];
            const bool whole_in = s0 == in || (s0 != nullptr && s0->data == in->data && ggml_are_same_shape(s0, in) &&
                                               ggml_are_same_stride(s0, in));
            if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT) || !whole_in ||
                d->type != GGML_TYPE_F32 || d->data == nullptr || !ggml_are_same_shape(d, in) ||
                d->nb[0] != sizeof(float) || d->nb[1] != d->ne[0]*sizeof(float) || d->nb[2] != d->ne[0]*d->ne[1]*sizeof(float)) {
                break;
            }
            in_dst[i] = (float *) d->data;
            in_nb2[i] = d->nb[2] / sizeof(float);
            in_nb3[i] = d->nb[3] / sizeof(float);
            skip_in   = j - node_idx;
            ++i;
        }
        if (i == 4) {
            const bool alias_pend =
                in_dst[0] == gdn->src[6]->data ||
                in_dst[1] == gdn->src[7]->data ||
                in_dst[2] == gdn->src[8]->data;
            bool allow_store_fuse = !alias_pend;
            if (alias_pend) {
                const int cc = ggml_cuda_info().devices[ctx.device].cc;
                const ggml_tensor * sq = gdn->src[0];
                const ggml_tensor * sk = gdn->src[1];
                const ggml_tensor * ss = gdn->src[5];
                const ggml_tensor * pk = gdn->src[6];
                const int64_t neqk1    = sq->ne[1];
                const bool ptrs_ok =
                    ((((uintptr_t) sq->data | (uintptr_t) sk->data | (uintptr_t) ss->data |
                       (uintptr_t) fused_state_cpy.data | (uintptr_t) pk->data | (uintptr_t) in_dst[0]) & 7) == 0) &&
                    (((sq->nb[1] / sizeof(float)) & 1) == 0) &&
                    (((sq->nb[2] / sizeof(float)) & 1) == 0) &&
                    (((sq->nb[3] / sizeof(float)) & 1) == 0) &&
                    (((pk->nb[1] / sizeof(float)) & 1) == 0) &&
                    (((pk->nb[2] / sizeof(float)) & 1) == 0) &&
                    (((pk->nb[3] / sizeof(float)) & 1) == 0) &&
                    ((in_nb2[0] & 1) == 0) && ((in_nb3[0] & 1) == 0);
                allow_store_fuse = nv_opt_gdn() && nv_is_130(cc) && ctx.mcta_cnt != nullptr &&
                    S_v == 128 && K == 1 && n_tokens >= 1 && n_tokens <= 8 &&
                    neqk1 > 0 && (H % neqk1) == 0 && n_seqs * (H + neqk1) <= ggml_backend_cuda_context::MCTA_CNT_SLOTS - 32 && ptrs_ok;
            }
            if (allow_store_fuse) {
                for (int c = 0; c < 4; ++c) {
                    fused_state_cpy.in_dst[c] = in_dst[c];
                    fused_state_cpy.in_nb2[c] = in_nb2[c];
                    fused_state_cpy.in_nb3[c] = in_nb3[c];
                }
                skip = skip_in;
            }
        }
    }

    return skip;
}

// Match alpha-gate (ADD(alpha, dt) -> SOFTPLUS -> MUL(..., a)) + beta (SIGMOID(beta))
// immediately preceding GATED_DELTA_NET (+ optional state cache cpy) for NV130 N=1.
static int ggml_cuda_try_gdn_gate_fusion(
        ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!nv_opt_gdn() || (!nv_is_130(cc) && !nv_is_134(cc)) ||
            ctx.curr_stream_no != 0 || !ctx.stream_context().concurrent_events.empty()) {
        return 0;
    }
    const ggml_tensor * first = cgraph->nodes[i];
    if (first->op != GGML_OP_ADD &&
            !(first->op == GGML_OP_UNARY && ggml_get_unary_op(first) == GGML_UNARY_OP_SIGMOID)) {
        return 0;
    }

    int gdn_idx = -1;
    int idx_add = -1, idx_sp = -1, idx_mul = -1, idx_sig = -1, idx_mm = -1;
    const int scan_end = std::min(i + 16, cgraph->n_nodes);
    for (int k = i; k < scan_end; ++k) {
        const ggml_tensor * n = cgraph->nodes[k];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (n->op == GGML_OP_GATED_DELTA_NET) {
            gdn_idx = k;
            break;
        }
        if (n->op == GGML_OP_ADD && idx_add < 0) {
            idx_add = k;
        } else if (n->op == GGML_OP_UNARY && ggml_get_unary_op(n) == GGML_UNARY_OP_SOFTPLUS && idx_sp < 0) {
            idx_sp = k;
        } else if (n->op == GGML_OP_MUL && idx_mul < 0) {
            idx_mul = k;
        } else if (n->op == GGML_OP_UNARY && ggml_get_unary_op(n) == GGML_UNARY_OP_SIGMOID && idx_sig < 0) {
            idx_sig = k;
        } else if (n->op == GGML_OP_MUL_MAT && idx_mm < 0 && idx_add >= 0 && idx_sig < 0) {
            idx_mm = k;
        } else {
            return 0;
        }
    }
    if (gdn_idx < 0 || idx_add < 0 || idx_sp < 0 || idx_mul < 0 || idx_sig < 0) {
        return 0;
    }

    ggml_tensor * gdn            = cgraph->nodes[gdn_idx];
    const ggml_tensor * g_add    = cgraph->nodes[idx_add];
    const ggml_tensor * g_sp     = cgraph->nodes[idx_sp];
    const ggml_tensor * g_mul    = cgraph->nodes[idx_mul];
    const ggml_tensor * beta_sig = cgraph->nodes[idx_sig];
    ggml_tensor * beta_mm        = (idx_mm >= 0) ? cgraph->nodes[idx_mm] : nullptr;

    if (beta_mm != nullptr) {
        if ((beta_mm->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || (beta_mm->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
            return 0;
        }
        // beta_mm must be independent of nodes in [i .. idx_mm - 1]
        for (int k = i; k < idx_mm; ++k) {
            if (beta_mm->src[0] == cgraph->nodes[k] || beta_mm->src[1] == cgraph->nodes[k]) {
                return 0;
            }
        }
    }

    if (g_sp->src[0] != g_add) {
        return 0;
    }
    const ggml_tensor * ssm_a = nullptr;
    if (g_mul->src[0] == g_sp && g_mul->src[1] != g_sp) {
        ssm_a = g_mul->src[1];
    } else if (g_mul->src[1] == g_sp && g_mul->src[0] != g_sp) {
        ssm_a = g_mul->src[0];
    } else {
        return 0;
    }

    auto unwrap_single_view = [](const ggml_tensor * t, const ggml_tensor * target) -> const ggml_tensor * {
        if (t == target) return nullptr;
        if ((t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW) && t->src[0] == target) return t;
        return reinterpret_cast<const ggml_tensor *>(1);
    };
    const ggml_tensor * g_rs = unwrap_single_view(gdn->src[3], g_mul);
    const ggml_tensor * b_rs = unwrap_single_view(gdn->src[4], beta_sig);
    if (g_rs == reinterpret_cast<const ggml_tensor *>(1) || b_rs == reinterpret_cast<const ggml_tensor *>(1)) {
        return 0;
    }

    ggml_cuda_gated_delta_net_fused_cache fused_state_cpy;
    const int cache_skip = ggml_cuda_try_gdn_cache_fusion(ctx, cgraph, gdn_idx, fused_state_cpy);
    const ggml_cuda_gated_delta_net_fused_cache * cache_ptr = (cache_skip > 0) ? &fused_state_cpy : nullptr;

    int sub_idxs[24];
    enum ggml_op sub_ops[24];
    int out_idxs[8];
    int sub_n = 0;
    int out_n = 0;
    for (int k = i; k <= gdn_idx; ++k) {
        const ggml_tensor * n = cgraph->nodes[k];
        if (k == idx_add || k == idx_sp || k == idx_mul || k == idx_sig || k == gdn_idx ||
                (g_rs != nullptr && n == g_rs) || (b_rs != nullptr && n == b_rs)) {
            sub_idxs[sub_n] = k;
            sub_ops[sub_n]  = n->op;
            ++sub_n;
        }
    }
    out_idxs[out_n++] = gdn_idx;
    // When rs_replay input copies are fused into GDN, include trailing views/copies consuming
    // g/beta in the fusion subgraph check so their internal uses do not block gate fusion.
    if (cache_skip > 0 && fused_state_cpy.in_dst[0] != nullptr) {
        for (int k = gdn_idx + 1; k <= gdn_idx + cache_skip; ++k) {
            const ggml_tensor * n = cgraph->nodes[k];
            bool uses_sub = false;
            for (int s = 0; s < GGML_MAX_SRC && !uses_sub; ++s) {
                if (n->src[s] == nullptr) continue;
                for (int m = 0; m < sub_n; ++m) {
                    if (cgraph->nodes[sub_idxs[m]] == n->src[s]) {
                        uses_sub = true;
                        break;
                    }
                }
            }
            if (uses_sub) {
                if (sub_n >= 24) {
                    return 0;
                }
                sub_idxs[sub_n] = k;
                sub_ops[sub_n]  = n->op;
                ++sub_n;
                if (n->op == GGML_OP_CPY) {
                    if (out_n >= 8) {
                        return 0;
                    }
                    out_idxs[out_n++] = k;
                }
            }
        }
    }
    if (!ggml_can_fuse_subgraph_ext(cgraph, sub_idxs, sub_n, sub_ops, out_idxs, out_n)) {
        return 0;
    }

    const ggml_tensor * src_v = gdn->src[2];
    const int64_t H        = src_v->ne[1];
    const int64_t n_tokens = src_v->ne[2];
    const int64_t n_seqs   = src_v->ne[3];
    if (n_tokens < 1 || n_tokens > 8 || H <= 0 || n_seqs <= 0) {
        return 0;
    }
    if (g_add->type != GGML_TYPE_F32 || g_sp->type != GGML_TYPE_F32 ||
            g_mul->type != GGML_TYPE_F32 || beta_sig->type != GGML_TYPE_F32 ||
            ssm_a->type != GGML_TYPE_F32 || ssm_a->ne[0] != H ||
            ssm_a->ne[1] != 1 || ssm_a->ne[2] != 1 || ssm_a->ne[3] != 1 ||
            ssm_a->nb[0] != sizeof(float)) {
        return 0;
    }

    const ggml_tensor * a0 = g_add->src[0];
    const ggml_tensor * a1 = g_add->src[1];
    if (a0->type != GGML_TYPE_F32 || a1->type != GGML_TYPE_F32 ||
            a0->ne[0] != H || a1->ne[0] != H || a0->nb[0] != sizeof(float) || a1->nb[0] != sizeof(float)) {
        return 0;
    }
    const ggml_tensor * alpha_raw = nullptr;
    const ggml_tensor * ssm_dt    = nullptr;
    if (a1->ne[1] == 1 && a1->ne[2] == 1 && a1->ne[3] == 1 &&
            a0->ne[1] == n_tokens && a0->ne[2] == n_seqs && a0->ne[3] == 1) {
        alpha_raw = a0;
        ssm_dt    = a1;
    } else if (a0->ne[1] == 1 && a0->ne[2] == 1 && a0->ne[3] == 1 &&
            a1->ne[1] == n_tokens && a1->ne[2] == n_seqs && a1->ne[3] == 1) {
        alpha_raw = a1;
        ssm_dt    = a0;
    } else {
        return 0;
    }

    const ggml_tensor * beta_raw = beta_sig->src[0];
    if (beta_raw->type != GGML_TYPE_F32 || beta_raw->ne[0] != 1 || beta_raw->ne[1] != H ||
            beta_raw->ne[2] != n_tokens || beta_raw->ne[3] != n_seqs || beta_raw->nb[0] != sizeof(float)) {
        return 0;
    }

    if (!ggml_cuda_gdn_can_fuse_gates_n1_sm60(ctx, gdn, cache_ptr)) {
        return 0;
    }

    auto ptr_overlaps = [](const void * p0, size_t n0, const void * p1, size_t n1) {
        const uintptr_t a0 = reinterpret_cast<uintptr_t>(p0);
        const uintptr_t b0 = reinterpret_cast<uintptr_t>(p1);
        return a0 < b0 + n1 && b0 < a0 + n0;
    };
    const size_t gdn_bytes = ggml_nbytes(gdn);
    const size_t st_bytes  = cache_ptr ? (size_t) (128 * 128 * H * n_seqs * sizeof(float)) : 0;
    const ggml_tensor * raw_ins[4] = { alpha_raw, ssm_dt, ssm_a, beta_raw };
    for (int r = 0; r < 4; ++r) {
        const size_t rb = ggml_nbytes(raw_ins[r]);
        if (ptr_overlaps(raw_ins[r]->data, rb, gdn->data, gdn_bytes)) {
            return 0;
        }
        if (cache_ptr && ptr_overlaps(raw_ins[r]->data, rb, cache_ptr->data, st_bytes)) {
            return 0;
        }
        if (cache_ptr && cache_ptr->in_dst[0] != nullptr) {
            for (int c = 0; c < 4; ++c) {
                const size_t span = ((size_t)(n_seqs - 1) * cache_ptr->in_nb3[c] +
                        (size_t)n_tokens * cache_ptr->in_nb2[c]) * sizeof(float);
                const size_t cb = std::max(ggml_nbytes(gdn->src[1 + c]), span);
                if (ptr_overlaps(raw_ins[r]->data, rb, cache_ptr->in_dst[c], cb)) {
                    return 0;
                }
            }
        }
        if (beta_mm != nullptr && r < 3 && ptr_overlaps(raw_ins[r]->data, rb, beta_mm->data, ggml_nbytes(beta_mm))) {
            return 0;
        }
    }

    if (beta_mm != nullptr) {
        ggml_cuda_eval_mul_mat_node(ctx, beta_mm);
        ctx.q8_1_cache_invalidate_tensor(beta_mm);
    }

    ggml_cuda_gdn_gate_fusion gf{};
    gf.alpha_raw = (const float *) alpha_raw->data;
    gf.ssm_dt    = (const float *) ssm_dt->data;
    gf.ssm_a     = (const float *) ssm_a->data;
    gf.beta_raw  = (const float *) beta_raw->data;
    gf.sa_h      = (int64_t) (alpha_raw->nb[0] / sizeof(float));
    gf.sa_t      = (int64_t) (alpha_raw->nb[1] / sizeof(float));
    gf.sa_s      = (int64_t) (alpha_raw->nb[2] / sizeof(float));
    gf.sb_h      = (int64_t) (beta_raw->nb[1]  / sizeof(float));
    gf.sb_t      = (int64_t) (beta_raw->nb[2]  / sizeof(float));
    gf.sb_s      = (int64_t) (beta_raw->nb[3]  / sizeof(float));

    ggml_cuda_op_gated_delta_net_fused_gates(ctx, gdn, cache_ptr, gf);
    return (gdn_idx - i) + cache_skip;
}

// match ssm_scan + the strided cpy that scatters its state snapshots into the cache, so the kernel writes them and skips the cpy
static int ggml_cuda_try_ssm_scan_cache_fusion(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_ssm_scan_fused_cache & fused_state_cpy) {
    const ggml_tensor * ssm = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the scan output must not be a graph output
    if (ssm->op != GGML_OP_SSM_SCAN || ssm->type != GGML_TYPE_F32 || (ssm->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const int64_t K = ggml_get_op_params_i32(ssm, 0); // snapshot slot count

    const ggml_tensor * s = ssm->src[0];
    const ggml_tensor * x = ssm->src[1];
    const ggml_tensor * A = ssm->src[3];

    const int64_t d_state = s->ne[0];
    const int64_t D       = d_state * s->ne[1] * x->ne[1]; // d_state * head_dim * n_head
    const int64_t n_tok   = x->ne[2];
    const int64_t n_seqs  = x->ne[3];

    // only the mamba-2 kernels (group scan and SSD) write to the cache; mamba-1 still uses the cpy
    if (A->nb[1] != sizeof(float) || (d_state != 96 && d_state != 128 && d_state != 256)) {
        return 0;
    }

    // the scan reads its input rows from the cache (picked by ids), so with more than one seq a seq can read a row that another seq writes in the same launch
    if (n_seqs != 1) {
        return 0;
    }

    const int64_t n_written = std::min<int64_t>(n_tok, K);
    const size_t  tail_off  = ggml_row_size(GGML_TYPE_F32, ggml_nelements(x));

    // snapshot cpy is the first real node after the scan (skip views/no-ops)
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the scan snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this scan's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != ssm || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view; require nb[1] == D, the per-seq stride the kernel takes from src0->nb[3]
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    if (dst->op != GGML_OP_VIEW || dst->type != GGML_TYPE_F32 || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) || dst->nb[1] != (size_t) ggml_row_size(GGML_TYPE_F32, D)) {
        return 0;
    }

    fused_state_cpy.data        = (float *) dst->data; // rollback slot 0 (newest)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / sizeof(float)) : 0;
    return skip;
}

// expert group selection from build_moe_ffn (n_expert_groups > 1)
// src0/src1 index into this table, -1 is the (biased) probs, -2 is not checked
static const struct {
    ggml_op op;
    int     src0;
    int     src1;
} topk_moe_group_pattern[] = {
    { GGML_OP_RESHAPE,  -1, -2 }, //  0: [n_exp_per_group, n_expert_groups, n_tokens]
    { GGML_OP_RESHAPE,   0, -2 }, //  1: [1, n_exp_per_group, n_expert_groups, n_tokens]
    { GGML_OP_ARGSORT,   0, -2 }, //  2
    { GGML_OP_VIEW,      2, -2 }, //  3: top-2 per group
    { GGML_OP_GET_ROWS,  1,  3 }, //  4
    { GGML_OP_RESHAPE,   4, -2 }, //  5
    { GGML_OP_SUM_ROWS,  5, -2 }, //  6: group scores
    { GGML_OP_RESHAPE,   6, -2 }, //  7
    { GGML_OP_ARGSORT,   7, -2 }, //  8
    { GGML_OP_VIEW,      8, -2 }, //  9: top n_group_used groups
    { GGML_OP_GET_ROWS,  0,  9 }, // 10
    { GGML_OP_FILL,      0, -2 }, // 11
    { GGML_OP_SET_ROWS, 10,  9 }, // 12: unused groups -> -inf
    { GGML_OP_RESHAPE,  12, -2 }, // 13: [n_expert, n_tokens]
};

static bool ggml_cuda_topk_moe_group_fusion(const struct ggml_cgraph * cgraph, int node_idx, const ggml_tensor * selection, ggml_cuda_topk_moe_args & args) {
    const int n_ops = (int) std::size(topk_moe_group_pattern);
    if (node_idx + n_ops > cgraph->n_nodes) {
        return false;
    }

    ggml_tensor ** nodes = cgraph->nodes + node_idx;
    auto src_ok = [&](const ggml_tensor * src, int idx) {
        return idx == -2 || src == (idx == -1 ? selection : nodes[idx]);
    };

    for (int i = 0; i < n_ops; i++) {
        const auto & p = topk_moe_group_pattern[i];
        if (nodes[i]->op != p.op || !src_ok(nodes[i]->src[0], p.src0) || !src_ok(nodes[i]->src[1], p.src1)) {
            return false;
        }
    }

    const int n_groups     = nodes[0]->ne[1];
    const int n_group_used = nodes[9]->ne[0];

    if (nodes[3]->ne[0] != 2 || nodes[12]->src[2] != nodes[11] || ggml_get_op_params_f32(nodes[11], 0) != -INFINITY ||
            n_groups > WARP_SIZE) {
        return false;
    }

    args.n_groups     = n_groups;
    args.n_group_used = n_group_used;
    return true;
}

static bool ggml_cuda_topk_moe_fusion(const struct ggml_cgraph * cgraph, int node_idx, ggml_cuda_topk_moe_args & args) {
    args.sigmoid         = false;
    args.sqrt_softplus   = false;
    args.softmax         = false;
    args.delayed_softmax = false;
    args.prob_bias       = false;
    args.norm            = false;
    args.norm_bias       = false;
    args.n_groups        = 0;
    args.n_group_used    = 0;

    const int      n_nodes = cgraph->n_nodes;
    ggml_tensor ** nodes   = cgraph->nodes;

    if (nodes[node_idx]->op == GGML_OP_SOFT_MAX) {
        args.softmax = true;
    }

    if (nodes[node_idx]->op == GGML_OP_UNARY) {
        const ggml_unary_op unary_op = ggml_get_unary_op(nodes[node_idx]);
        if (unary_op == GGML_UNARY_OP_SIGMOID) {
            args.sigmoid = true;
        } else if (unary_op == GGML_UNARY_OP_SOFTPLUS && node_idx + 1 < n_nodes &&
                   nodes[node_idx + 1]->op == GGML_OP_SQRT && nodes[node_idx + 1]->src[0] == nodes[node_idx]) {
            // sqrt(softplus(x)) scoring (DeepSeek-V4)
            args.sqrt_softplus = true;
            node_idx++;
        } else {
            return false;
        }
    }

    if (nodes[node_idx]->op == GGML_OP_ARGSORT) {
        args.delayed_softmax = true;
    }

    node_idx++;

    if (args.sigmoid || args.sqrt_softplus || args.softmax) {
        // SOFTMAX -> RESHAPE
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_RESHAPE ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx];
        node_idx++;

        if (node_idx >= n_nodes) {
            return false;
        }

        // src of bias add is the unreshaped probs (-2 instead of -1)
        const ggml_tensor * selection = nodes[node_idx - 2];
        if (nodes[node_idx]->op == GGML_OP_ADD && nodes[node_idx]->src[0] == selection) {
            args.prob_bias = true;
            selection = nodes[node_idx];
            node_idx++;
        }

        if (ggml_cuda_topk_moe_group_fusion(cgraph, node_idx, selection, args)) {
            node_idx += (int) std::size(topk_moe_group_pattern);
            selection = nodes[node_idx - 1];
        }

        // RESHAPE/ADD/group mask -> ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_ARGSORT || nodes[node_idx]->src[0] != selection) {
            return false;
        }

        node_idx++;

        // ARGSORT-> VIEW
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }

        // kept groups must hold all used experts
        if (args.n_groups > 0 && nodes[node_idx]->ne[0] > args.n_group_used * (probs_reshaped->ne[1] / args.n_groups)) {
            return false;
        }
        node_idx++;

        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_GET_ROWS) {
            return false;
        }

        // GET_ROWS
        if (nodes[node_idx]->src[0] != probs_reshaped || nodes[node_idx]->src[1] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;
    } else if (args.delayed_softmax) {
        if (node_idx - 2 < 0) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx - 2];

        // VIEW->ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
            nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;

        // GET_ROWS
        if (node_idx >= n_nodes || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
                nodes[node_idx]->src[0] != probs_reshaped) {
            return false;
        }
        node_idx++;

        static const std::vector<ggml_op> remaining_ops = { GGML_OP_RESHAPE, GGML_OP_SOFT_MAX, GGML_OP_RESHAPE };

        for (const ggml_op op : remaining_ops) {
            if (node_idx >= n_nodes || nodes[node_idx]->op != op || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
                return false;
            }
            node_idx++;
        }
    }

    // At this point we can check for norm + scale. Everything is now at least valid till the norm
    if (node_idx >= n_nodes) {
        return true;
    }

    if (nodes[node_idx]->op == GGML_OP_RESHAPE) {
        //check RESHAPE->SUM_ROWS->CLAMP|SCALE->DIV->RESHAPE
        static const std::vector<ggml_op> norm_ops = { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS };

        args.norm = true;
        for (const ggml_op op : norm_ops) {
            if (nodes[node_idx]->op == op && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
                node_idx++;
            } else {
                args.norm = false;
                return true;
            }
        }

        // the sum is clamped from below, or a SCALE with scale 1 adds a bias (DeepSeek-V4.1, Inkling 2)
        const ggml_tensor * denom = node_idx < n_nodes ? nodes[node_idx] : nullptr;
        const bool is_clamp = denom && denom->op == GGML_OP_CLAMP;
        const bool is_bias  = denom && denom->op == GGML_OP_SCALE && ggml_get_op_params_f32(denom, 0) == 1.0f;
        if ((!is_clamp && !is_bias) || denom->src[0] != nodes[node_idx - 1]) {
            args.norm = false;
            return true;
        }
        args.norm_bias = is_bias;
        node_idx++;

        // DIV <- CLAMP|SCALE, RESHAPE
        if (nodes[node_idx]->op != GGML_OP_DIV || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
            nodes[node_idx]->src[0] != nodes[node_idx - 3]) {
            args.norm = false;
            return true;
        }
        node_idx++;

        if (nodes[node_idx]->op != GGML_OP_RESHAPE || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            args.norm = false;
            return true;
        }

        node_idx++;
    }

    if (nodes[node_idx]->op == GGML_OP_SCALE && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
        args.scale = true;
    }

    return true;
}

// returns whether the write (out) nodes overwrite the read nodes in operation
// may_alias is a src that the fused kernel reads completely before it writes over it
static bool ggml_cuda_check_fusion_memory_ranges(const ggml_cgraph * cgraph,
                                                 const int           node_idx,
                                                 const int           node_count,
                                                 const int *         out_nodes,
                                                 const int           out_count,
                                                 const ggml_tensor * may_alias = nullptr) {
    auto nodes_overlap = [&](const ggml_tensor * a, const ggml_tensor * b) {
        const int64_t a_start = (int64_t) a->data;
        const int64_t a_end   = a_start + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);

        const int64_t b_start = (int64_t) b->data;
        const int64_t b_end   = b_start + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);

        if ((b_start <= a_start && a_start < b_end) || (a_start <= b_start && b_start < a_end)) {
            return true;
        }

        return false;
    };

    bool is_ok = true;

    for (int i = 0; i < out_count; ++i) {
        const ggml_tensor * dst = cgraph->nodes[out_nodes[i]];

        for (int j = node_idx; j < node_idx + node_count; ++j) {
            // Loop over all srcs of all nodes in the fusion. If the src overlaps
            // the destination and the src is not an intermediate node that's being
            // elided, then disable fusion.

            for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
                const ggml_tensor * src = cgraph->nodes[j]->src[src_idx];

                if (!src || src->op == GGML_OP_NONE || src == may_alias) {
                    continue;
                }

                if (nodes_overlap(dst, src)) {
                    bool found = false;

                    for (int k = node_idx; k < j; ++k) {
                        if (cgraph->nodes[k] == src) {
                            found = true;
                            break;
                        }
                    }

                    if (!found) {
                        is_ok = false;
                        break;
                    }
                }
            }
        }
    }

    return is_ok;
}

// The long form spans 2*k + 1 nodes. ggml_can_fuse_subgraph() accepts at most
// 31 nodes, so k <= 15; larger values use the per-operation path.
static constexpr int MOE_WEIGHTED_REDUCTION_MAX_EXPERTS = 15;

struct ggml_cuda_moe_weighted_reduction_match {
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    ggml_tensor *       dst          = nullptr;
    int                 node_count   = 0;
};

static bool ggml_cuda_match_moe_weighted_reduction(
        const ggml_cgraph * cgraph,
        int node_idx,
        ggml_cuda_moe_weighted_reduction_match & match) {
    const ggml_tensor * first = cgraph->nodes[node_idx];
    if (first->op != GGML_OP_MUL || first->type != GGML_TYPE_F32 || !ggml_is_contiguous(first)) {
        return false;
    }

    auto split_mul = [](const ggml_tensor * mul, const ggml_tensor *& full, const ggml_tensor *& broadcast) {
        auto is_weights = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) && tensor->ne[0] == 1 &&
                tensor->ne[1] == mul->ne[1] && tensor->ne[2] == mul->ne[2] && tensor->ne[3] == mul->ne[3];
        };
        auto is_experts = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) &&
                ggml_are_same_shape(tensor, mul);
        };

        if (is_experts(mul->src[0]) && is_weights(mul->src[1])) {
            full      = mul->src[0];
            broadcast = mul->src[1];
            return true;
        }
        if (is_experts(mul->src[1]) && is_weights(mul->src[0])) {
            full      = mul->src[1];
            broadcast = mul->src[0];
            return true;
        }
        return false;
    };

    const ggml_tensor * weighted     = first;
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    int                 mul_count    = 1;

    // Match both structural forms:
    //   (experts * expert_scale) * router_weight
    //   experts * router_weight
    // The matcher does not depend on the model or quantization type.
    if (node_idx + 1 < cgraph->n_nodes) {
        const ggml_tensor * second = cgraph->nodes[node_idx + 1];
        const ggml_tensor * scaled = nullptr;
        const ggml_tensor * route  = nullptr;
        const ggml_tensor * raw    = nullptr;
        const ggml_tensor * scale  = nullptr;
        if (second->op == GGML_OP_MUL && second->type == GGML_TYPE_F32 && ggml_is_contiguous(second) &&
                split_mul(second, scaled, route) && scaled == first && split_mul(first, raw, scale)) {
            weighted     = second;
            experts      = raw;
            expert_scale = scale;
            weights      = route;
            mul_count    = 2;
        }
    }

    if (experts == nullptr && !split_mul(first, experts, weights)) {
        return false;
    }

    const int     n_expert_used = (int) weighted->ne[1];
    const int64_t n_tokens      = weighted->ne[2] * weighted->ne[3];
    if (n_expert_used < 2 || n_expert_used > MOE_WEIGHTED_REDUCTION_MAX_EXPERTS) {
        return false;
    }

    const int node_count = 2 * n_expert_used + mul_count - 1;
    if (node_idx + node_count > cgraph->n_nodes) {
        return false;
    }

    std::vector<ggml_op> ops(node_count, GGML_OP_VIEW);
    ops[0] = GGML_OP_MUL;
    if (mul_count == 2) {
        ops[1] = GGML_OP_MUL;
    }
    std::vector<const ggml_tensor *> views;
    views.reserve(n_expert_used);
    const ggml_tensor * previous = nullptr;
    int n_adds = 0;
    for (int offset = mul_count; offset < node_count; ++offset) {
        const ggml_tensor * candidate = cgraph->nodes[node_idx + offset];
        ops[offset] = candidate->op;

        if (candidate->op == GGML_OP_VIEW) {
            const int expert = (int) views.size();
            if (expert >= n_expert_used || candidate->src[0] != weighted || candidate->view_src != weighted ||
                    candidate->type != GGML_TYPE_F32 || candidate->ne[0] != weighted->ne[0] ||
                    candidate->ne[1] != n_tokens || candidate->ne[2] != 1 || candidate->ne[3] != 1 ||
                    candidate->nb[0] != weighted->nb[0] || candidate->nb[1] != weighted->nb[2] ||
                    candidate->view_offs != (size_t) expert * weighted->nb[1]) {
                return false;
            }
            views.push_back(candidate);
            continue;
        }

        if (candidate->op != GGML_OP_ADD || views.size() < 2 || n_adds + 1 >= (int) views.size()) {
            return false;
        }
        const ggml_tensor * lhs = n_adds == 0 ? views[0] : previous;
        const ggml_tensor * rhs = views[n_adds + 1];
        if (candidate->src[0] != lhs || candidate->src[1] != rhs || candidate->type != GGML_TYPE_F32) {
            return false;
        }
        previous = candidate;
        ++n_adds;
    }

    if ((int) views.size() != n_expert_used || n_adds != n_expert_used - 1 || previous == nullptr) {
        return false;
    }
    if (!ggml_is_contiguous(previous) || previous->ne[0] != weighted->ne[0] ||
            previous->ne[1] != n_tokens || previous->ne[2] != 1 || previous->ne[3] != 1) {
        return false;
    }

    const int output_idx = node_idx + node_count - 1;
    if (!ggml_can_fuse_subgraph(cgraph, node_idx, node_count, ops.data(), &output_idx, 1)) {
        return false;
    }

    match.experts      = experts;
    match.expert_scale = expert_scale;
    match.weights      = weights;
    match.dst          = cgraph->nodes[output_idx];
    match.node_count   = node_count;
    return true;
}


static bool ggml_cuda_can_fuse(const struct ggml_cgraph *                cgraph,
                               int                                       node_idx,
                               std::initializer_list<enum ggml_op>       ops,
                               std::initializer_list<enum ggml_unary_op> unary_ops) {
#ifndef NDEBUG
    const size_t num_unary = std::count(ops.begin(), ops.end(), GGML_OP_UNARY);
    GGML_ASSERT(unary_ops.size() == num_unary);
#endif

    const auto is_equal = [](const std::initializer_list<enum ggml_op> & list1,
                             const std::initializer_list<enum ggml_op> & list2) {
        return std::equal(list1.begin(), list1.end(), list2.begin(), list2.end());
    };

    std::initializer_list<enum ggml_op> mul_mat_bias_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_id_bias_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_GLU };

    std::initializer_list<enum ggml_op> mul_mat_id_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_MUL_MAT,    GGML_OP_GLU };

    if ((is_equal(mul_mat_bias_glu_ops, ops) || is_equal(mul_mat_id_bias_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * ffn_gate      = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_gate_bias = cgraph->nodes[node_idx + 1];
        const ggml_tensor * ffn_up        = cgraph->nodes[node_idx + 2];
        const ggml_tensor * ffn_up_bias   = cgraph->nodes[node_idx + 3];
        const ggml_tensor * glu           = cgraph->nodes[node_idx + 4];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu, ffn_up_bias, ffn_gate_bias)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if ((is_equal(mul_mat_id_glu_ops, ops) || is_equal(mul_mat_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * glu      = cgraph->nodes[node_idx + 2];
        const ggml_tensor * ffn_gate = glu->src[0];
        const ggml_tensor * ffn_up   = glu->src[1];
        const bool pair_ok = (ffn_gate == cgraph->nodes[node_idx] && ffn_up == cgraph->nodes[node_idx + 1]) ||
                             (ffn_gate == cgraph->nodes[node_idx + 1] && ffn_up == cgraph->nodes[node_idx]);

        if (pair_ok && ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu)) {
            // mmvq quantizes src1 into a pool buffer before the matmul writes, so the output may overlap src1
            const bool src1_quantized = !ggml_cuda_should_fuse_mul_mat_vec_f(ffn_up, ffn_gate) && ggml_cuda_should_fuse_mul_mat_vec_q(ffn_up);
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1, src1_quantized ? ffn_up->src[1] : nullptr);
        }
    }

    std::initializer_list<enum ggml_op> rms_norm_mul_rope_ops          = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE };
    std::initializer_list<enum ggml_op> rms_norm_mul_rope_set_rows_ops = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rms_norm_mul_rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 3];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 4];

        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}, {3, 0, 2}, {4, 0, 3}}) &&
            ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope) &&
            ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if (is_equal(rms_norm_mul_rope_ops, ops) && ggml_can_fuse(cgraph, node_idx, ops)) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope)) {
            // a block reads its row before it writes it, so the output may be the norm input itself but must not overlap it otherwise
            const ggml_tensor * x = rms_norm->src[0];
            const bool x_in_place = x->data == rope->data && ggml_are_same_stride(x, rope);
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1, x_in_place ? x : nullptr);
        }
        return false;
    }

    std::initializer_list<enum ggml_op> rope_set_rows_ops = { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * rope     = cgraph->nodes[node_idx];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 1];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    // scale_out*sigmoid(scale_in*post) as the hc_post weights (qwen4exp hc_combine)
    std::initializer_list<enum ggml_op> hc_post_gate_ops = { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST };

    if (is_equal(hc_post_gate_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 3 })) {
        const ggml_tensor * scale_in  = cgraph->nodes[node_idx];
        const ggml_tensor * sigmoid   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * scale_out = cgraph->nodes[node_idx + 2];

        // the chain must feed hc_post->src[2]; a bias on either scale is not handled
        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}, {3, 2, 2}}) &&
            ggml_get_unary_op(sigmoid) == GGML_UNARY_OP_SIGMOID &&
            ggml_get_op_params_f32(scale_in, 1) == 0.0f && ggml_get_op_params_f32(scale_out, 1) == 0.0f &&
            scale_in->src[0]->type == GGML_TYPE_F32 && scale_out->type == GGML_TYPE_F32 &&
            ggml_are_same_shape(scale_in->src[0], scale_out)) {
            int out_nodes[] = { node_idx + 3 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    // scale_out*sigmoid(post) as the hc_post weights (qwen4exp hc_combine when inject was already scaled in hc_mix)
    std::initializer_list<enum ggml_op> hc_post_gate_ops_3 = { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST };

    if (is_equal(hc_post_gate_ops_3, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * sigmoid   = cgraph->nodes[node_idx];
        const ggml_tensor * scale_out = cgraph->nodes[node_idx + 1];

        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 2, 1}}) &&
            ggml_get_unary_op(sigmoid) == GGML_UNARY_OP_SIGMOID &&
            ggml_get_op_params_f32(scale_out, 1) == 0.0f &&
            sigmoid->src[0]->type == GGML_TYPE_F32 && scale_out->type == GGML_TYPE_F32 &&
            ggml_are_same_shape(sigmoid->src[0], scale_out)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    if (!ggml_can_fuse(cgraph, node_idx, ops)) {
        return false;
    }

    if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_NORM && ops.begin()[1] == GGML_OP_MUL) {
        const ggml_tensor * norm   = cgraph->nodes[node_idx];
        const ggml_tensor * mul    = cgraph->nodes[node_idx + 1];
        const ggml_tensor * weight = mul->src[0] == norm ? mul->src[1] : mul->src[0];
        if (norm->src[0]->type != GGML_TYPE_F32 || norm->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 ||
            weight->type != GGML_TYPE_F32 || !ggml_is_vector(weight) || weight->ne[0] != norm->ne[0] ||
            !ggml_is_contiguous(weight)) {
            return false;
        }
        if (ops.size() == 3) {
            const ggml_tensor * add  = cgraph->nodes[node_idx + 2];
            const ggml_tensor * bias = add->src[0] == mul ? add->src[1] : add->src[0];
            if (ops.begin()[2] != GGML_OP_ADD || add->type != GGML_TYPE_F32 || bias->type != GGML_TYPE_F32 ||
                !ggml_is_vector(bias) || bias->ne[0] != norm->ne[0] || !ggml_is_contiguous(bias)) {
                return false;
            }
        }
        return true;
    }

    if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_MUL) {
        const ggml_tensor *rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor *mul      = cgraph->nodes[node_idx+1];
        const ggml_tensor *add      = nullptr;

        if (ops.size() == 3 && ops.begin()[2] == GGML_OP_ADD) {
            add = cgraph->nodes[node_idx+2];
        }

        // the mul operand is a norm weight, which model files store as F32;
        // the add operand is an F32 bias or a residual with the type of x
        const ggml_type type = rms_norm->type;
        if ((type != GGML_TYPE_F32 && type != GGML_TYPE_BF16) || rms_norm->src[0]->type != type) {
            return false;
        }

        const ggml_tensor * mul_src = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];
        if (mul_src->type != GGML_TYPE_F32 || mul->type != type) {
            return false;
        }

        if (add) {
            const ggml_tensor * add_src = add->src[0] == mul ? add->src[1] : add->src[0];
            if ((add_src->type != GGML_TYPE_F32 && add_src->type != type) || add->type != type) {
                return false;
            }
        }

        //if rms norm is the B operand, then we don't handle broadcast
        if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
            return false;
        }

        //rms_norm kernel assumes contiguous rows
        if (!ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
            return false;
        }

        if (add && (!ggml_is_contiguous(add->src[0]) || !ggml_is_contiguous_rows(add->src[1]))) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_SCALE) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * scale    = cgraph->nodes[node_idx+1];

        if (rms_norm->src[0]->type != GGML_TYPE_F32 || rms_norm->type != GGML_TYPE_F32) {
            return false;
        }

        float bias;
        memcpy(&bias, (const float *) scale->op_params + 1, sizeof(float));

        return bias == 0.0f && scale->type == GGML_TYPE_F32;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_UNARY
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+1];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if (ssm_conv->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_ADD
     && ops.begin()[2] == GGML_OP_UNARY && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * add      = cgraph->nodes[node_idx+1];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+2];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if (ssm_conv->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
            return false;
        }

        // ADD must consume ssm_conv's output and broadcast a 1-D channel-wise bias.
        const ggml_tensor * bias = (add->src[0] == ssm_conv) ? add->src[1] : add->src[0];
        if (bias->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias)) {
            return false;
        }
        if (ggml_nelements(bias) != ssm_conv->ne[0] || bias->ne[0] != ssm_conv->ne[0]) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_MUL
     && unary_ops.size() == 1 && (unary_ops.begin()[0] == GGML_UNARY_OP_SILU || unary_ops.begin()[0] == GGML_UNARY_OP_SIGMOID || unary_ops.begin()[0] == GGML_UNARY_OP_SOFTPLUS)) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * mul   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != unary_ops.begin()[0]) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16 && unary->type != GGML_TYPE_BF16) {
            return false;
        }

        if (unary->type != mul->type) {
            return false;
        }

        const ggml_tensor * other = (mul->src[0] == unary) ? mul->src[1] : mul->src[0];
        if (other->type != unary->type) {
            return false;
        }
        if (!ggml_is_contiguous_1(other) || !ggml_is_contiguous_1(unary->src[0]) || !ggml_are_same_shape(other, unary)) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_SQR
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_RELU) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * sqr   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != GGML_UNARY_OP_RELU) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16) {
            return false;
        }

        if (unary->type != sqr->type) {
            return false;
        }

        if (!ggml_is_contiguous(unary->src[0])) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SCALE && ops.begin()[1] == GGML_OP_UNARY && ops.begin()[2] == GGML_OP_SCALE
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_TANH) {
        const ggml_tensor *scale  = cgraph->nodes[node_idx];
        const ggml_tensor *tanh   = cgraph->nodes[node_idx+1];
        const ggml_tensor *scale2 = cgraph->nodes[node_idx+2];

        // the fused softcap kernel is F32 only
        if (scale->src[0]->type != GGML_TYPE_F32 || scale->type != GGML_TYPE_F32) {
            return false;
        }

        // TODO: make the fused softcap kernel stride aware, it reads src and writes dst as dense
        if (!ggml_is_contiguous(scale->src[0]) || !ggml_is_contiguous(scale2)) {
            return false;
        }

        if (ggml_get_unary_op(tanh) != GGML_UNARY_OP_TANH) {
            return false;
        }

        // Check for bias
        if (ggml_get_op_params_f32(scale, 1) != 0.0f || ggml_get_op_params_f32(scale2, 1) != 0.0f) {
            return false;
        }

        return true;
    }

    return false;
}

// fused op chains of the Inkling 2 graph (inkling2.cuh, ggml_cuda_op_l2_clip)

static bool ggml_cuda_tensors_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    const char * a1 = a0 + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);
    const char * b1 = b0 + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);
    return a0 < b1 && b0 < a1;
}

// a dimension of src broadcasts to dst if it is 1 or equal
static bool ggml_cuda_can_bcast_to(const ggml_tensor * src, const ggml_tensor * dst, int first_dim) {
    for (int d = first_dim; d < GGML_MAX_DIMS; ++d) {
        if (src->ne[d] != 1 && src->ne[d] != dst->ne[d]) {
            return false;
        }
    }
    return true;
}

// [MUL by a per-column weight] -> L2_NORM -> SCALE [-> MUL by a per-channel/sample factor]
static int ggml_cuda_try_fuse_l2_clip(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const ggml_tensor * node  = cgraph->nodes[i];
    const bool          has_w = node->op == GGML_OP_MUL;
    if (!has_w && node->op != GGML_OP_L2_NORM) {
        return 0;
    }

    const ggml_tensor * x = node->src[0];
    const ggml_tensor * w = has_w ? node->src[1] : nullptr;
    if (x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float)) {
        return 0;
    }
    if (has_w && (!ggml_are_same_shape(x, node) || w->type != GGML_TYPE_F32 || w->nb[0] != sizeof(float) ||
                  w->ne[0] != x->ne[0] || !ggml_cuda_can_bcast_to(w, x, 1))) {
        return 0;
    }

    for (const bool has_f : { true, false }) {
        ggml_op ops[4];
        int     n = 0;
        if (has_w) {
            ops[n++] = GGML_OP_MUL;
        }
        ops[n++] = GGML_OP_L2_NORM;
        ops[n++] = GGML_OP_SCALE;
        if (has_f) {
            ops[n++] = GGML_OP_MUL;
        }

        if (!ggml_can_fuse(cgraph, i, ops, n)) {
            continue;
        }

        const ggml_tensor * l2  = cgraph->nodes[i + n - (has_f ? 3 : 2)];
        const ggml_tensor * sc  = cgraph->nodes[i + n - (has_f ? 2 : 1)];
        ggml_tensor *       dst = cgraph->nodes[i + n - 1];
        const ggml_tensor * f   = nullptr;

        if (l2->type != GGML_TYPE_F32 || sc->type != GGML_TYPE_F32 || sc->src[0] != l2 || (has_w && l2->src[0] != node) ||
            !ggml_is_contiguous(dst)) {
            continue;
        }
        if (has_f) {
            f = dst->src[1];
            if (dst->src[0] != sc || f->type != GGML_TYPE_F32 || f->ne[0] != 1 || f->ne[1] != 1 || !ggml_cuda_can_bcast_to(f, dst, 2)) {
                continue;
            }
        }

        // a block reads its row before it writes it, so dst may be x itself but must not overlap it otherwise
        const bool x_in_place = x->data == dst->data && ggml_is_contiguous(x);
        if ((!x_in_place && ggml_cuda_tensors_overlap(x, dst)) || (w && ggml_cuda_tensors_overlap(w, dst)) ||
            (f && ggml_cuda_tensors_overlap(f, dst))) {
            continue;
        }

        ggml_cuda_op_l2_clip(*cuda_ctx, x, w, l2, sc, f, dst);
        return n - 1;
    }

    return 0;
}

// situ on the halves of a merged gate_up: SCALE -> TANH -> SCALE, SIGMOID, MUL, (up view) SCALE -> TANH -> SCALE, MUL
static int ggml_cuda_try_fuse_situ(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_VIEW,
        GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_MUL,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd = cgraph->nodes + i;

    const ggml_tensor * gate = nd[0]->src[0];
    const ggml_tensor * up   = nd[5];

    const auto is_mul_of = [](const ggml_tensor * t, const ggml_tensor * a, const ggml_tensor * b) {
        return (t->src[0] == a && t->src[1] == b) || (t->src[0] == b && t->src[1] == a);
    };

    if (ggml_get_unary_op(nd[1]) != GGML_UNARY_OP_TANH || ggml_get_unary_op(nd[3]) != GGML_UNARY_OP_SIGMOID ||
        ggml_get_unary_op(nd[7]) != GGML_UNARY_OP_TANH ||
        nd[1]->src[0] != nd[0] || nd[2]->src[0] != nd[1] || nd[3]->src[0] != gate || !is_mul_of(nd[4], nd[2], nd[3]) ||
        nd[6]->src[0] != up || nd[7]->src[0] != nd[6] || nd[8]->src[0] != nd[7] || !is_mul_of(nd[9], nd[4], nd[8])) {
        return 0;
    }

    if (gate->type != GGML_TYPE_F32 || up->type != GGML_TYPE_F32 || gate->nb[0] != sizeof(float) || up->nb[0] != sizeof(float) ||
        !ggml_are_same_shape(gate, up) || !ggml_are_same_shape(gate, nd[9]) || !ggml_is_contiguous(nd[9])) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (nd[k]->type != GGML_TYPE_F32) {
            return 0;
        }
    }

    // the up view is a view of a node outside the group, it is not part of the subgraph check
    const int     idxs[]   = { i, i + 1, i + 2, i + 3, i + 4, i + 6, i + 7, i + 8, i + 9 };
    const ggml_op ops_ext[] = { ops[0], ops[1], ops[2], ops[3], ops[4], ops[6], ops[7], ops[8], ops[9] };
    const int     out       = i + n - 1;
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 9, ops_ext, &out, 1) || !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n, &out, 1)) {
        return 0;
    }

    const float s[4] = {
        ggml_get_op_params_f32(nd[0], 0), ggml_get_op_params_f32(nd[2], 0), ggml_get_op_params_f32(nd[6], 0), ggml_get_op_params_f32(nd[8], 0),
    };
    const float b[4] = {
        ggml_get_op_params_f32(nd[0], 1), ggml_get_op_params_f32(nd[2], 1), ggml_get_op_params_f32(nd[6], 1), ggml_get_op_params_f32(nd[8], 1),
    };

    ggml_cuda_op_situ(*cuda_ctx, gate, up, s, b, nd[9]);
    return n - 1;
}

// depth mix: [RMS_NORM(cur)] -> CONCAT(stack, norm) -> [REPEAT(query)] -> MUL_MAT -> SOFT_MAX, TRANSPOSE -> CONT -> MUL_MAT
static int ggml_cuda_try_fuse_depth_mix(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const ggml_tensor * node     = cgraph->nodes[i];
    const bool          has_norm = node->op == GGML_OP_RMS_NORM;

    const int j = i + (has_norm ? 1 : 0);
    if (j + 1 >= cgraph->n_nodes) {
        return 0;
    }

    const ggml_tensor * cc = cgraph->nodes[j];
    if (cc->op != GGML_OP_CONCAT || ggml_get_op_params_i32(cc, 0) != 1 || (has_norm && cc->src[1] != node) ||
        (!has_norm && cc->src[1]->op != GGML_OP_RMS_NORM)) {
        return 0;
    }

    const bool has_rep = cgraph->nodes[j + 1]->op == GGML_OP_REPEAT;

    ggml_op ops[8];
    int     n = 0;
    if (has_norm) {
        ops[n++] = GGML_OP_RMS_NORM;
    }
    ops[n++] = GGML_OP_CONCAT;
    if (has_rep) {
        ops[n++] = GGML_OP_REPEAT;
    }
    ops[n++] = GGML_OP_MUL_MAT;
    ops[n++] = GGML_OP_SOFT_MAX;
    ops[n++] = GGML_OP_TRANSPOSE;
    ops[n++] = GGML_OP_CONT;
    ops[n++] = GGML_OP_MUL_MAT;

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    const ggml_tensor * rep = has_rep ? cgraph->nodes[j + 1] : nullptr;
    const ggml_tensor * mm1 = cgraph->nodes[i + n - 5];
    const ggml_tensor * sm  = cgraph->nodes[i + n - 4];
    const ggml_tensor * tr  = cgraph->nodes[i + n - 3];
    const ggml_tensor * ct  = cgraph->nodes[i + n - 2];
    ggml_tensor *       mm2 = cgraph->nodes[i + n - 1];

    const ggml_tensor * stack = cc->src[0];
    const ggml_tensor * cur   = has_norm ? node->src[0] : cc->src[1];
    const ggml_tensor * query = has_rep ? rep->src[0] : mm1->src[1];

    if (mm1->src[0] != cc || mm1->src[1] != (has_rep ? rep : query) || sm->src[0] != mm1 || sm->src[1] || sm->src[2] ||
        ggml_get_op_params_f32(sm, 1) != 0.0f || tr->src[0] != cc || ct->src[0] != tr || mm2->src[0] != sm || mm2->src[1] != ct) {
        return 0;
    }

    const int64_t ne = cur->ne[0];
    const int64_t T  = cur->ne[2];
    const int64_t B  = stack->ne[1];
    const int64_t Q  = query->ne[1];

    for (const ggml_tensor * t : std::initializer_list<const ggml_tensor *>{ stack, cur, query, cc, mm1, sm, mm2 }) {
        if (t->type != GGML_TYPE_F32) {
            return 0;
        }
    }
    if (cur->nb[0] != sizeof(float) || cur->ne[1] != 1 || cur->ne[3] != 1 || !ggml_is_contiguous(stack) ||
        stack->ne[0] != ne || stack->ne[2] != T || stack->ne[3] != 1 || B < 1 || B > GGML_CUDA_DEPTH_MIX_MAX_ROWS ||
        !ggml_is_contiguous(query) || query->ne[0] != ne || query->ne[2] != 1 || query->ne[3] != 1 || (!has_rep && T != 1) ||
        mm2->ne[0] != Q || mm2->ne[1] != ne || mm2->ne[2] != T || !ggml_is_contiguous(mm2)) {
        return 0;
    }

    const int out = i + n - 1;
    if (!ggml_can_fuse_subgraph(cgraph, i, n, ops, &out, 1) || !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n, &out, 1)) {
        return 0;
    }

    const float eps = has_norm ? ggml_get_op_params_f32(node, 0) : 0.0f;
    ggml_cuda_op_depth_mix(*cuda_ctx, stack, cur, has_norm, eps, query, ggml_get_op_params_f32(sm, 0), mm2);
    return n - 1;
}

// loop controller: CONCAT(cur, msg) -> RMS_NORM -> RESHAPE -> MUL_MAT(down) -> MUL_MAT(forget) -> TANH -> MUL(cur) -> SUB(cur),
// MUL_MAT(gain) -> TANH -> MUL(msg) -> ADD, optionally after the copies of msg, or of cur and msg, from columns of [k, n, T] tensors
static int ggml_cuda_try_fuse_loop_ctrl(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_CONCAT, GGML_OP_RMS_NORM, GGML_OP_RESHAPE, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_SUB,
        GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    // the nodes before the CONCAT: none, CONT -> RESHAPE -> RESHAPE for msg, or the same for cur, VIEW and the same for msg
    int n_pre = 0;
    if (cgraph->nodes[i]->op == GGML_OP_CONT) {
        if (i + 3 < cgraph->n_nodes && cgraph->nodes[i + 3]->op == GGML_OP_CONCAT) {
            n_pre = 3;
        } else if (i + 7 < cgraph->n_nodes && cgraph->nodes[i + 7]->op == GGML_OP_CONCAT) {
            n_pre = 7;
        } else {
            return 0;
        }
    }
    const int ic = i + n_pre;

    if (ic + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[ic + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd = cgraph->nodes + ic;

    const ggml_tensor * cc = nd[0];
    if (ggml_get_op_params_i32(cc, 0) != 1 || cc->src[0]->op != GGML_OP_RESHAPE || cc->src[1]->op != GGML_OP_RESHAPE) {
        return 0;
    }

    const ggml_tensor * cur  = cc->src[0]->src[0];
    const ggml_tensor * msg  = cc->src[1]->src[0];
    const ggml_tensor * down = nd[3];
    const ggml_tensor * wd   = down->src[0];
    const ggml_tensor * wf   = nd[4]->src[0];
    const ggml_tensor * wg   = nd[8]->src[0];
    ggml_tensor *       dst  = nd[11];

    if (nd[1]->src[0] != cc || nd[2]->src[0] != nd[1] || down->src[1] != nd[2] || nd[4]->src[1] != down ||
        ggml_get_unary_op(nd[5]) != GGML_UNARY_OP_TANH || nd[5]->src[0] != nd[4] ||
        nd[6]->src[0] != nd[5] || nd[6]->src[1] != cur || nd[7]->src[0] != cur || nd[7]->src[1] != nd[6] ||
        nd[8]->src[1] != down || ggml_get_unary_op(nd[9]) != GGML_UNARY_OP_TANH || nd[9]->src[0] != nd[8] ||
        nd[10]->src[0] != nd[9] || nd[10]->src[1] != msg || dst->src[0] != nd[7] || dst->src[1] != nd[10]) {
        return 0;
    }

    const int64_t ne   = cur->ne[0];
    const int64_t T    = cur->ne[1];
    const int64_t rank = wd->ne[1];

    if (T > GGML_CUDA_LOOP_CTRL_MAX_TOKENS || !ggml_is_contiguous(cur) || !ggml_is_contiguous(msg) || !ggml_are_same_shape(cur, msg) ||
        cur->ne[2] != 1 || cur->ne[3] != 1 || !ggml_are_same_shape(cur, dst) || !ggml_is_contiguous(dst) ||
        !ggml_is_contiguous(down) || down->ne[0] != rank || down->ne[1] != T) {
        return 0;
    }
    for (const ggml_tensor * t : std::initializer_list<const ggml_tensor *>{ cur, msg, wd, wf, wg, down, dst }) {
        if (t->type != GGML_TYPE_F32) {
            return 0;
        }
    }
    for (const ggml_tensor * w : { wd, wf, wg }) {
        if (!ggml_is_contiguous(w) || w->ne[2] != 1 || w->ne[3] != 1) {
            return 0;
        }
    }
    if (wd->ne[0] != 2*ne || wf->ne[0] != rank || wg->ne[0] != rank || wf->ne[1] != ne || wg->ne[1] != ne) {
        return 0;
    }

    // the subgraph without the VIEW of msg, which is a view of a tensor outside of it
    int     idxs[7 + n];
    ggml_op sub_ops[7 + n];
    int     count = 0;

    // the tensors the kernels read cur and msg from
    const ggml_tensor * cur_src = cur;
    const ggml_tensor * msg_src = msg;
    if (n_pre > 0) {
        ggml_tensor ** pre = cgraph->nodes + i;

        // pre[k] copies a [1, n, T] tensor to x, pre[k + 2] is x as the CONCAT input x3
        auto is_copy = [&](int k, const ggml_tensor * x, const ggml_tensor * x3) {
            const ggml_tensor * v = pre[k]->src[0];
            return pre[k]->op == GGML_OP_CONT && pre[k + 1] == x && x->op == GGML_OP_RESHAPE && x->src[0] == pre[k] && pre[k + 2] == x3 &&
                v->ne[0] == 1 && v->ne[1] == ne && v->ne[2] == T &&
                v->nb[1] % sizeof(float) == 0 && v->nb[2] % sizeof(float) == 0;
        };
        // the kernels read cur as it is, so it must be neither msg nor the copy of msg, which is skipped
        if (!is_copy(n_pre - 3, msg, cc->src[1]) || cur == msg || cur == pre[n_pre - 3]) {
            return 0;
        }
        msg_src = pre[n_pre - 3]->src[0];
        if (n_pre == 7) {
            if (!is_copy(0, cur, cc->src[0]) || pre[3] != msg_src || msg_src->op != GGML_OP_VIEW) {
                return 0;
            }
            cur_src = pre[0]->src[0];
        }
        for (int k = 0; k < n_pre; ++k) {
            if (pre[k]->op != GGML_OP_VIEW) {
                idxs[count]    = i + k;
                sub_ops[count] = pre[k]->op;
                count++;
            }
        }
    }
    for (int k = 0; k < n; ++k) {
        idxs[count]    = ic + k;
        sub_ops[count] = ops[k];
        count++;
    }

    // the down product is written by the first kernel and read by the second, so the output must not overlap it
    const int outs[] = { ic + 3, ic + n - 1 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, count, sub_ops, outs, 2) ||
        !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_pre + n, outs, 2) || ggml_cuda_tensors_overlap(dst, down)) {
        return 0;
    }
    // the range check above skips the msg VIEW in the subgraph and sources without an op, so check down and dst against the columns
    for (const ggml_tensor * out : std::initializer_list<const ggml_tensor *>{ down, dst }) {
        if ((n_pre > 0 && ggml_cuda_tensors_overlap(out, msg_src)) || (n_pre == 7 && ggml_cuda_tensors_overlap(out, cur_src))) {
            return 0;
        }
    }

    ggml_cuda_op_loop_ctrl(*cuda_ctx, cur_src, msg_src, ggml_get_op_params_f32(nd[1], 0), wd, wg, wf, nd[3], dst);
    return n_pre + n - 1;
}

// short conv: CONCAT(past, cur^T) -> the state store -> SSM_CONV -> RESHAPE -> [taps] -> ADD(cur) -> SCALE [-> ADD]
// each tap: VIEW(x) -> TRANSPOSE -> CONT -> RESHAPE, [RESHAPE(dyn)], VIEW(dyn) -> MUL -> RESHAPE -> ADD
static int ggml_cuda_try_fuse_short_conv(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    // the subgraph nodes: 5 for the concat, state store and conv, 7 per tap, 3 for the adds and the scale
    constexpr int MAX_NODES = 8 + 7*GGML_CUDA_SHORT_CONV_MAX_K;

    const ggml_tensor * cc = cgraph->nodes[i];
    if (cc->op != GGML_OP_CONCAT || ggml_get_op_params_i32(cc, 0) != 0 || i + 8 > cgraph->n_nodes) {
        return 0;
    }

    const ggml_tensor * past = cc->src[0];
    const ggml_tensor * xin  = cc->src[1];

    if (cc->type != GGML_TYPE_F32 || past->type != GGML_TYPE_F32 || past->nb[0] != sizeof(float) || cc->ne[3] != 1 ||
        !ggml_is_contiguous(cc) || xin->op != GGML_OP_TRANSPOSE || xin->src[0]->op != GGML_OP_RESHAPE) {
        return 0;
    }

    const int64_t K1 = past->ne[0];
    const int64_t C  = cc->ne[1];
    const int64_t S  = cc->ne[2];
    const int64_t Ts = cc->ne[0] - K1;
    const int64_t K  = K1 + 1;

    const ggml_tensor * cur = xin->src[0]->src[0];
    if (K < 2 || K > GGML_CUDA_SHORT_CONV_MAX_K || Ts < 1 || past->ne[1] != C || past->ne[2] != S || xin->ne[0] != Ts ||
        cur->type != GGML_TYPE_F32 || !ggml_is_contiguous(cur) || cur->ne[0] != C || ggml_nelements(cur) != C*Ts*S) {
        return 0;
    }

    int     idxs[MAX_NODES];
    ggml_op ops[MAX_NODES];
    int     n_sub = 0;
    auto    add_node = [&](int k) {
        idxs[n_sub] = k;
        ops[n_sub]  = cgraph->nodes[k]->op;
        n_sub++;
    };

    int k = i;
    add_node(k++);

    // the state store: the last K - 1 columns of x copied to the cell of each sequence (VIEW, VIEW, CPY), or with rollback
    // slots the windows that end at the last kw tokens set into slots kw - 1 .. 0 (VIEW, ARANGE, SCALE, CPY, VIEW, VIEW, SET_ROWS)
    const ggml_tensor * cell    = nullptr;
    int                 st_idx  = -1;
    int64_t             kw      = 1;
    int64_t             slot_s  = 0;
    int64_t             ch_s    = K1;
    int64_t             seq_s   = 0;
    if (cgraph->nodes[k + 1]->op == GGML_OP_ARANGE) {
        if (k + 7 > cgraph->n_nodes) {
            return 0;
        }
        const ggml_tensor * win = cgraph->nodes[k];
        const ggml_tensor * ar  = cgraph->nodes[k + 1];
        const ggml_tensor * sb  = cgraph->nodes[k + 2];
        const ggml_tensor * cs  = cgraph->nodes[k + 3];
        const ggml_tensor * ord = cgraph->nodes[k + 4];
        const ggml_tensor * sl  = cgraph->nodes[k + 5];
        const ggml_tensor * sr  = cgraph->nodes[k + 6];

        const int64_t n_slots = ar->ne[0];
        kw = ord->ne[0];

        // the slot order {n_slots - 1, ..., 0}, its last kw entries
        if (win->op != GGML_OP_VIEW || sb->op != GGML_OP_SCALE || cs->op != GGML_OP_CPY || ord->op != GGML_OP_VIEW ||
            sl->op != GGML_OP_VIEW || sr->op != GGML_OP_SET_ROWS ||
            ggml_get_op_params_f32(ar, 0) != 0.0f || ggml_get_op_params_f32(ar, 2) != 1.0f || sb->src[0] != ar ||
            ggml_get_op_params_f32(sb, 0) != -1.0f || ggml_get_op_params_f32(sb, 1) != (float) (n_slots - 1) ||
            cs->src[0] != sb || cs->type != GGML_TYPE_I32 || ord->view_src != cs ||
            ord->view_offs != (size_t) (n_slots - kw)*sizeof(int32_t) || kw < 1 || kw > n_slots || kw > Ts) {
            return 0;
        }
        // window w is x[Ts - (kw - 1) + w, +K - 1) of each channel
        if (win->view_src != cc || win->ne[0] != K1 || win->ne[1] != kw || win->ne[2] != C || win->ne[3] != S ||
            win->nb[0] != sizeof(float) || win->nb[1] != sizeof(float) || win->nb[2] != cc->nb[1] || win->nb[3] != cc->nb[2] ||
            win->view_offs != (size_t) (Ts - (kw - 1))*sizeof(float)) {
            return 0;
        }
        // SET_ROWS: src[0] the rows, src[1] the indices, src[2] the destination
        if (sr->src[0] != win || sr->src[1] != ord || sr->src[2] != sl || sl->type != GGML_TYPE_F32 || sl->nb[0] != sizeof(float) ||
            sl->ne[0] != K1 || sl->ne[1] != n_slots || sl->ne[2] != C || sl->ne[3] != S) {
            return 0;
        }
        // the slot order is a constant the kernel does not need; the cast is its own src[1], so its uses are checked here
        if (ggml_node_get_use_count(cgraph, k + 1) != 1 || ggml_node_get_use_count(cgraph, k + 2) != 1 ||
            ggml_node_get_use_count(cgraph, k + 3) != 1 + (cs->src[1] == cs ? 1 : 0) || ggml_node_get_use_count(cgraph, k + 4) != 1) {
            return 0;
        }
        cell   = sl;
        st_idx = k + 6;
        slot_s = sl->nb[1]/sizeof(float);
        ch_s   = sl->nb[2]/sizeof(float);
        seq_s  = sl->nb[3]/sizeof(float);
        add_node(k);     // windows
        add_node(k + 6); // set_rows, the slots are a view of the state outside the group
        k += 7;
    } else {
        const ggml_tensor * tail = cgraph->nodes[k];
        const ggml_tensor * cpy  = cgraph->nodes[k + 2];
        cell = cgraph->nodes[k + 1];
        if (tail->op != GGML_OP_VIEW || cell->op != GGML_OP_VIEW || cpy->op != GGML_OP_CPY ||
            tail->view_src != cc || tail->view_offs != (size_t) Ts*sizeof(float) || tail->ne[0] != K1 || tail->ne[1] != C ||
            tail->ne[2] != S || tail->nb[1] != cc->nb[1] || tail->nb[2] != cc->nb[2] || cpy->src[0] != tail || cpy->src[1] != cell ||
            cell->type != GGML_TYPE_F32 || cell->nb[0] != sizeof(float) || cell->ne[0] != K1*C || ggml_nrows(cell) != S ||
            ggml_get_op_params_i32(cpy, 0) != 0) {
            return 0;
        }
        st_idx = k + 2;
        seq_s  = cell->nb[1]/sizeof(float);
        add_node(k);     // tail
        add_node(k + 2); // cpy, the cell is a view of the state outside the group
        k += 3;
    }
    const int cpy_idx = st_idx;

    if (k + 4 > cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * conv = cgraph->nodes[k];
    const ggml_tensor * w    = conv->src[1];
    const ggml_tensor * out  = cgraph->nodes[k + 1];
    if (conv->op != GGML_OP_SSM_CONV || conv->src[0] != cc || w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) ||
        w->ne[0] != K || w->ne[1] != C || out->op != GGML_OP_RESHAPE || out->src[0] != conv || out->ne[0] != C || out->ne[1] != Ts*S) {
        return 0;
    }
    add_node(k);
    add_node(k + 1);
    k += 2;

    // the input-dependent taps, one per lag
    const ggml_tensor * dyn     = nullptr;
    int64_t             n_heads = 0;
    if (cgraph->nodes[k]->op == GGML_OP_VIEW && cgraph->nodes[k]->view_src == cc) {
        for (int64_t lag = 0; lag < K; ++lag) {
            if (k + 9 > cgraph->n_nodes) {
                return 0;
            }
            const ggml_tensor * win = cgraph->nodes[k];
            const ggml_tensor * tr  = cgraph->nodes[k + 1];
            const ggml_tensor * ct  = cgraph->nodes[k + 2];
            const ggml_tensor * wr  = cgraph->nodes[k + 3];
            if (win->op != GGML_OP_VIEW || tr->op != GGML_OP_TRANSPOSE || ct->op != GGML_OP_CONT || wr->op != GGML_OP_RESHAPE ||
                win->view_src != cc || win->view_offs != (size_t) (K1 - lag)*sizeof(float) || win->ne[0] != Ts || win->ne[1] != C ||
                win->ne[2] != S || win->nb[1] != cc->nb[1] || win->nb[2] != cc->nb[2] ||
                tr->src[0] != win || ct->src[0] != tr || wr->src[0] != ct) {
                return 0;
            }
            for (int m = 0; m < 4; ++m) {
                add_node(k + m);
            }
            k += 4;

            if (lag == 0) {
                const ggml_tensor * d3 = cgraph->nodes[k];
                if (d3->op != GGML_OP_RESHAPE || d3->ne[0] != K || d3->ne[2] != Ts*S) {
                    return 0;
                }
                dyn     = d3->src[0];
                n_heads = d3->ne[1];
                if (dyn->type != GGML_TYPE_F32 || !ggml_is_contiguous(dyn) || dyn->ne[0] != K*n_heads || n_heads < 1 || C % n_heads != 0) {
                    return 0;
                }
                k += 1; // a view of the taps input outside the group
            }

            const ggml_tensor * tap  = cgraph->nodes[k];
            const ggml_tensor * mul  = cgraph->nodes[k + 1];
            const ggml_tensor * term = cgraph->nodes[k + 2];
            const ggml_tensor * add  = cgraph->nodes[k + 3];
            if (tap->op != GGML_OP_VIEW || mul->op != GGML_OP_MUL || term->op != GGML_OP_RESHAPE || add->op != GGML_OP_ADD ||
                tap->view_src != dyn || tap->view_offs != dyn->view_offs + (size_t) lag*sizeof(float) || tap->ne[0] != 1 ||
                tap->ne[1] != n_heads || tap->nb[1] != dyn->nb[0]*K || tap->nb[2] != dyn->nb[1] ||
                wr->ne[0] != C/n_heads || wr->ne[1] != n_heads ||
                mul->src[0] != wr || mul->src[1] != tap || term->src[0] != mul || add->src[0] != out || add->src[1] != term) {
                return 0;
            }
            add_node(k + 1);
            add_node(k + 2);
            add_node(k + 3);
            k += 4;
            out = add;
        }
    }

    if (k + 2 > cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * res_add = cgraph->nodes[k];
    ggml_tensor *       sc      = cgraph->nodes[k + 1];
    if (res_add->op != GGML_OP_ADD || sc->op != GGML_OP_SCALE || res_add->src[0] != cur || res_add->src[1] != out ||
        sc->src[0] != res_add || !ggml_is_contiguous(sc) || sc->type != GGML_TYPE_F32) {
        return 0;
    }
    add_node(k);
    add_node(k + 1);
    k += 2;

    // the residual add that follows the attention and FFN output convs
    ggml_tensor *       dst   = sc;
    const ggml_tensor * resid = nullptr;
    if (k < cgraph->n_nodes && cgraph->nodes[k]->op == GGML_OP_ADD &&
        (cgraph->nodes[k]->src[0] == sc || cgraph->nodes[k]->src[1] == sc)) {
        ggml_tensor *       add = cgraph->nodes[k];
        const ggml_tensor * r   = add->src[0] == sc ? add->src[1] : add->src[0];
        if (r != sc && r->type == GGML_TYPE_F32 && ggml_is_contiguous(r) && ggml_are_same_shape(r, sc) &&
            ggml_is_contiguous(add) && add->type == GGML_TYPE_F32) {
            int     outs[] = { cpy_idx, k };
            add_node(k);
            if (ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops, outs, 2)) {
                dst   = add;
                resid = r;
                k += 1;
            } else {
                n_sub--;
            }
        }
    }

    const int n      = k - i;
    const int outs[] = { cpy_idx, k - 1 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops, outs, 2)) {
        return 0;
    }

    // the kernel reads past, cur, w, the taps and the residual and writes the state and dst. a thread reads the residual
    // and cur at a token right before it writes dst there, so dst may be either of them in place when one thread has
    // the whole sequence; any other overlap is rejected
    const bool cur_in_place = cur->data == dst->data;
    // one thread runs the whole sequence of a channel, so it reads all its inputs before it writes any output
    const bool one_run      = cur_in_place || Ts <= 8;
    // with the recurrent states read in place from the cache, past is the cell itself: a thread reads the K - 1 past
    // values of its channel into registers before it stores the new ones at the same addresses, so the exact alias is
    // safe when one thread has the whole sequence
    const bool past_is_cell = one_run && kw == 1 && past->data == cell->data &&
        past->nb[1] == (size_t) ch_s*sizeof(float) && past->nb[2] == (size_t) seq_s*sizeof(float);
    if ((cur_in_place && Ts > 64) || (!cur_in_place && ggml_cuda_tensors_overlap(cur, dst)) ||
        (resid && resid->data != dst->data && ggml_cuda_tensors_overlap(resid, dst)) ||
        ggml_cuda_tensors_overlap(cell, dst) || (resid && ggml_cuda_tensors_overlap(resid, cell))) {
        return 0;
    }
    for (const ggml_tensor * t : { cell, (const ggml_tensor *) dst }) {
        for (const ggml_tensor * src : { past, w, dyn }) {
            if (t == cell && src == past && past_is_cell) {
                continue;
            }
            if (src && ggml_cuda_tensors_overlap(t, src)) {
                return 0;
            }
        }
    }
    if (ggml_cuda_tensors_overlap(cell, cur)) {
        return 0;
    }

    ggml_cuda_short_conv_args args = {};
    args.past         = (const float *) past->data;
    args.past_s1      = past->nb[1]/sizeof(float);
    args.past_s2      = past->nb[2]/sizeof(float);
    args.cur          = (const float *) cur->data;
    args.w            = (const float *) w->data;
    args.dyn          = dyn ? (const float *) dyn->data : nullptr;
    args.dyn_s1       = dyn ? dyn->nb[1]/sizeof(float) : 0;
    args.n_heads      = n_heads;
    args.res          = resid ? (const float *) resid->data : nullptr;
    args.dst          = (float *) dst->data;
    args.state        = (float *) cell->data;
    args.state_slot_s = slot_s;
    args.state_ch_s   = ch_s;
    args.state_seq_s  = seq_s;
    args.kw           = kw;
    args.run          = one_run ? Ts : 1;
    args.C            = C;
    args.K            = K;
    args.Ts           = Ts;
    args.S            = S;
    args.scale        = ggml_get_op_params_f32(sc, 0);
    args.bias         = ggml_get_op_params_f32(sc, 1);

    ggml_cuda_op_short_conv(*cuda_ctx, args);
    return n - 1;
}

// conv history of a recurrent layer (build_conv_state_replay):
// GET_ROWS(hist, cols) -> CONCAT(win, x) -> the store (VIEW, RESHAPE, VIEW, CPY) -> TRANSPOSE -> CONT -> SSM_CONV -> SILU
static int ggml_cuda_try_fuse_ssm_conv_hist(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_GET_ROWS, GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_RESHAPE, GGML_OP_VIEW, GGML_OP_CPY,
        GGML_OP_TRANSPOSE, GGML_OP_CONT, GGML_OP_SSM_CONV, GGML_OP_UNARY,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd = cgraph->nodes + i;

    const ggml_tensor * win   = nd[0];
    const ggml_tensor * cat   = nd[1];
    const ggml_tensor * tail  = nd[2];
    const ggml_tensor * store = nd[4];
    const ggml_tensor * conv  = nd[8];
    ggml_tensor *       silu  = nd[9];

    const ggml_tensor * hist = win->src[0];
    const ggml_tensor * cols = win->src[1];
    const ggml_tensor * x    = cat->src[1];
    const ggml_tensor * w    = conv->src[1];

    if (cat->src[0] != win || ggml_get_op_params_i32(cat, 0) != 1 || tail->src[0] != cat || tail->view_src != cat ||
        nd[5]->src[0] != tail || nd[5]->src[1] != store || nd[6]->src[0] != cat || nd[7]->src[0] != nd[6] ||
        conv->src[0] != nd[7] || silu->src[0] != conv || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU) {
        return 0;
    }

    const int64_t C      = cat->ne[0];
    const int64_t n_conv = win->ne[1];
    const int64_t n_t    = x->ne[1];
    const int64_t S      = cat->ne[2];
    const int64_t n_dst  = tail->ne[1];

    for (const ggml_tensor * t : { hist, win, x, cat, tail, store, w, conv, (const ggml_tensor *) silu }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
            return 0;
        }
    }
    // the kernel takes d_conv 4 and one thread per channel in blocks of 128
    if (n_conv != 3 || w->ne[0] != n_conv + 1 || w->ne[1] != C || C % 128 != 0 || n_t < 1 || n_t > 32 || cat->ne[3] != 1 ||
        hist->ne[0] != C || hist->ne[2] != S || cols->ne[0] != n_conv || cols->ne[1] != S || cols->nb[0] != sizeof(int32_t) ||
        x->ne[0] != C || x->ne[2] != S || !ggml_is_contiguous(cat) || !ggml_is_contiguous(silu) ||
        silu->ne[0] != C || silu->ne[1] != n_t || silu->ne[2] != S) {
        return 0;
    }
    // the store keeps the last n_dst columns
    if (n_dst < 1 || n_dst > n_conv + n_t || tail->ne[0] != C || tail->ne[2] != S || tail->nb[1] != cat->nb[1] ||
        tail->nb[2] != cat->nb[2] || tail->view_offs != (size_t) (n_conv + n_t - n_dst)*cat->nb[1] || !ggml_are_same_shape(tail, store)) {
        return 0;
    }

    // the store views are views of the history outside the group
    const int     idxs[]    = { i, i + 1, i + 2, i + 5, i + 6, i + 7, i + 8, i + 9 };
    const ggml_op ops_ext[] = { ops[0], ops[1], ops[2], ops[5], ops[6], ops[7], ops[8], ops[9] };
    const int     outs[]    = { i + 5, i + 9 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 8, ops_ext, outs, 2)) {
        return 0;
    }

    // a thread reads the window of its channel before it stores, so the store may be the history itself
    if (hist->data != store->data || hist->nb[1] != store->nb[1] || hist->nb[2] != store->nb[2]) {
        return 0;
    }
    for (const ggml_tensor * src : { hist, cols, x, w }) {
        if (ggml_cuda_tensors_overlap(silu, src) || (src != hist && ggml_cuda_tensors_overlap(store, src))) {
            return 0;
        }
    }

    ggml_cuda_ssm_conv_state args = {};
    args.state    = (const float *) hist->data;
    args.state_sc = 1;
    args.state_sj = hist->nb[1]/sizeof(float);
    args.state_ss = hist->nb[2]/sizeof(float);
    args.cols     = (const int32_t *) cols->data;
    args.cols_ss  = cols->nb[1]/sizeof(int32_t);
    args.x        = (const float *) x->data;
    args.x_st     = x->nb[1]/sizeof(float);
    args.x_ss     = x->nb[2]/sizeof(float);
    args.store    = (float *) store->data;
    args.store_sc = 1;
    args.store_sj = store->nb[1]/sizeof(float);
    args.store_ss = store->nb[2]/sizeof(float);
    args.n_dst    = n_dst;

    ggml_cuda_op_ssm_conv_state(*cuda_ctx, args, w, silu);
    return n - 1;
}

// conv state of a recurrent layer without rollback (build_conv_state):
// CONCAT(state, x^T) -> the store (VIEW, VIEW, CPY) -> SSM_CONV -> SILU
static int ggml_cuda_try_fuse_ssm_conv_state(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_CPY, GGML_OP_SSM_CONV, GGML_OP_UNARY,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd = cgraph->nodes + i;

    const ggml_tensor * cat   = nd[0];
    const ggml_tensor * tail  = nd[1];
    const ggml_tensor * store = nd[2];
    const ggml_tensor * conv  = nd[4];
    ggml_tensor *       silu  = nd[5];

    const ggml_tensor * state = cat->src[0];
    const ggml_tensor * xt    = cat->src[1];
    const ggml_tensor * w     = conv->src[1];

    if (ggml_get_op_params_i32(cat, 0) != 0 || xt->op != GGML_OP_TRANSPOSE || tail->src[0] != cat || tail->view_src != cat ||
        nd[3]->src[0] != tail || nd[3]->src[1] != store || conv->src[0] != cat || silu->src[0] != conv ||
        ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU) {
        return 0;
    }

    const ggml_tensor * x = xt->src[0];

    const int64_t n_conv = state->ne[0];
    const int64_t C      = cat->ne[1];
    const int64_t S      = cat->ne[2];
    const int64_t n_t    = x->ne[1];

    for (const ggml_tensor * t : { state, x, cat, tail, store, w, conv, (const ggml_tensor *) silu }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
            return 0;
        }
    }
    // the kernel takes d_conv 4 and one thread per channel in blocks of 128
    if (n_conv != 3 || w->ne[0] != n_conv + 1 || w->ne[1] != C || C % 128 != 0 || n_t < 1 || n_t > 32 || cat->ne[3] != 1 ||
        state->ne[1] != C || state->ne[2] != S || x->ne[0] != C || x->ne[2] != S || !ggml_is_contiguous(cat) ||
        !ggml_is_contiguous(silu) || silu->ne[0] != C || silu->ne[1] != n_t || silu->ne[2] != S) {
        return 0;
    }
    // the store keeps the last n_conv columns of each channel, one row of the state per seq
    if (tail->ne[0] != n_conv || tail->ne[1] != C || tail->ne[2] != S || tail->nb[1] != cat->nb[1] || tail->nb[2] != cat->nb[2] ||
        tail->view_offs != (size_t) n_t*sizeof(float) || store->ne[0] != n_conv*C || store->ne[1] != S || store->ne[2] != 1 || store->ne[3] != 1) {
        return 0;
    }

    // the cell is a view of the state outside the group
    const int     idxs[]    = { i, i + 1, i + 3, i + 4, i + 5 };
    const ggml_op ops_ext[] = { ops[0], ops[1], ops[3], ops[4], ops[5] };
    const int     outs[]    = { i + 3, i + 5 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 5, ops_ext, outs, 2)) {
        return 0;
    }

    // a thread reads the window of its channel before it stores, so the store may be the state itself
    if (state->data != store->data || state->nb[1] != n_conv*sizeof(float) || state->nb[2] != store->nb[1]) {
        return 0;
    }
    for (const ggml_tensor * src : { state, x, w }) {
        if (ggml_cuda_tensors_overlap(silu, src) || (src != state && ggml_cuda_tensors_overlap(store, src))) {
            return 0;
        }
    }

    ggml_cuda_ssm_conv_state args = {};
    args.state    = (const float *) state->data;
    args.state_sc = n_conv;
    args.state_sj = 1;
    args.state_ss = state->nb[2]/sizeof(float);
    args.x        = (const float *) x->data;
    args.x_st     = x->nb[1]/sizeof(float);
    args.x_ss     = x->nb[2]/sizeof(float);
    args.store    = (float *) store->data;
    args.store_sc = n_conv;
    args.store_sj = 1;
    args.store_ss = store->nb[1]/sizeof(float);
    args.n_dst    = n_conv;

    ggml_cuda_op_ssm_conv_state(*cuda_ctx, args, w, silu);
    return n - 1;
}

static const ggml_tensor * ggml_cuda_view_root(const ggml_tensor * t) {
    while (t->view_src) {
        t = t->view_src;
    }
    return t;
}

// index of t in nodes [lo, hi), -1 if none
static int ggml_cuda_node_idx(const ggml_cgraph * cgraph, const ggml_tensor * t, int lo, int hi) {
    for (int j = std::max(lo, 0); j < std::min(hi, cgraph->n_nodes); ++j) {
        if (cgraph->nodes[j] == t) {
            return j;
        }
    }
    return -1;
}

// move the nodes `moved` (sorted) to right before node `end`, the other nodes keep their order
// state is what the moved nodes write in place (or null): no node in between may read or write it
static bool ggml_cuda_gather_nodes(ggml_cgraph * cgraph, const std::vector<int> & moved, int end, const ggml_tensor * state) {
    const int start = moved.front();

    std::vector<ggml_tensor *> run, kept;
    size_t k = 0;
    for (int j = start; j < end; ++j) {
        if (k < moved.size() && moved[k] == j) {
            run.push_back(cgraph->nodes[j]);
            ++k;
        } else {
            kept.push_back(cgraph->nodes[j]);
        }
    }
    if (k != moved.size()) {
        return false;
    }

    const auto is_moved = [&](const ggml_tensor * t) {
        return t && std::find(run.begin(), run.end(), t) != run.end();
    };
    for (const ggml_tensor * t : kept) {
        if (is_moved(t->view_src) || (state && ggml_cuda_view_root(t) == state)) {
            return false;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = t->src[s];
            if (src && (is_moved(src) || is_moved(src->view_src) || (state && ggml_cuda_view_root(src) == state))) {
                return false;
            }
        }
    }

    std::copy(kept.begin(), kept.end(), cgraph->nodes + start);
    std::copy(run.begin(), run.end(), cgraph->nodes + start + kept.size());
    return true;
}

// gather the nodes of ggml_cuda_try_fuse_ssm_conv_hist or ggml_cuda_try_fuse_ssm_conv_state that end at the SILU at
// silu_idx, and keep x until the SILU
// no batch size checks here, graph_optimize must give the same node order for every ubatch size
static void ggml_cuda_gather_ssm_conv_state(ggml_cgraph * cgraph, int silu_idx, ggml_backend_graph_optimize_params * params) {
    if (silu_idx < 5) {
        return;
    }
    ggml_tensor *       silu = cgraph->nodes[silu_idx];
    const ggml_tensor * conv = cgraph->nodes[silu_idx - 1];
    if (silu->op != GGML_OP_UNARY || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU || silu->src[0] != conv || conv->op != GGML_OP_SSM_CONV) {
        return;
    }

    // with rollback the conv reads CONT(TRANSPOSE(cat)), without it the concat
    const ggml_tensor * cat = conv->src[0];
    int                 end = silu_idx - 1;
    if (cat->op == GGML_OP_CONT && cat->src[0]->op == GGML_OP_TRANSPOSE && cgraph->nodes[silu_idx - 2] == cat &&
        cgraph->nodes[silu_idx - 3] == cat->src[0]) {
        cat = cat->src[0]->src[0];
        end = silu_idx - 3;
    }
    if (cat->op != GGML_OP_CONCAT) {
        return;
    }
    const bool          hist = end == silu_idx - 3;
    const ggml_tensor * win  = cat->src[0];
    const ggml_tensor * x    = hist ? cat->src[1] : cat->src[1]->src[0];
    if (hist ? win->op != GGML_OP_GET_ROWS : cat->src[1]->op != GGML_OP_TRANSPOSE) {
        return;
    }

    const int lo      = end - 128;
    const int cat_idx = ggml_cuda_node_idx(cgraph, cat, lo, end);
    if (cat_idx < 0) {
        return;
    }

    // the store: CPY(VIEW(cat), VIEW(state))
    const ggml_tensor * cpy = nullptr;
    for (int j = cat_idx + 1; j < end && cpy == nullptr; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (t->op == GGML_OP_CPY && t->src[0]->op == GGML_OP_VIEW && t->src[0]->src[0] == cat) {
            cpy = t;
        }
    }
    if (cpy == nullptr || cpy->src[1]->op != GGML_OP_VIEW) {
        return;
    }

    // the nodes of the run in graph order, the view of the state has a RESHAPE in front with rollback
    std::vector<const ggml_tensor *> run = { cat, cpy->src[0], cpy->src[1], cpy };
    if (hist) {
        run.insert(run.begin(), win);
        run.insert(run.begin() + 3, cpy->src[1]->src[0]);
    }
    std::vector<int> moved;
    for (const ggml_tensor * t : run) {
        const int idx = ggml_cuda_node_idx(cgraph, t, moved.empty() ? lo : moved.back() + 1, end);
        if (idx < 0) {
            return;
        }
        moved.push_back(idx);
    }

    if (ggml_cuda_gather_nodes(cgraph, moved, end, ggml_cuda_view_root(cpy->src[1]))) {
        params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(x), silu);
    }
}

// gated delta net with its inputs (single gate):
// RMS_NORM -> SCALE (q), RMS_NORM -> SCALE (k), ADD(alpha, dt) -> SOFTPLUS -> MUL(a) -> RESHAPE (gate), SIGMOID (beta),
// GATED_DELTA_NET -> the stores of ggml_cuda_try_gdn_cache_fusion
static int ggml_cuda_try_fuse_gdn_prologue(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_RMS_NORM, GGML_OP_SCALE, GGML_OP_RMS_NORM, GGML_OP_SCALE, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL,
        GGML_OP_RESHAPE, GGML_OP_UNARY, GGML_OP_GATED_DELTA_NET,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd  = cgraph->nodes + i;
    ggml_tensor *  gdn = nd[9];

    if (nd[1]->src[0] != nd[0] || nd[3]->src[0] != nd[2] || nd[5]->src[0] != nd[4] || nd[6]->src[0] != nd[5] || nd[7]->src[0] != nd[6] ||
        ggml_get_unary_op(nd[5]) != GGML_UNARY_OP_SOFTPLUS || ggml_get_unary_op(nd[8]) != GGML_UNARY_OP_SIGMOID ||
        gdn->src[0] != nd[1] || gdn->src[1] != nd[3] || gdn->src[3] != nd[7] || gdn->src[4] != nd[8]) {
        return 0;
    }

    const ggml_tensor * q     = nd[0]->src[0];
    const ggml_tensor * k     = nd[2]->src[0];
    const ggml_tensor * v     = gdn->src[2];
    const ggml_tensor * alpha = nd[4]->src[0];
    const ggml_tensor * dt    = nd[4]->src[1];
    const ggml_tensor * a     = nd[6]->src[1];
    const ggml_tensor * beta  = nd[8]->src[0];

    const int64_t S_v      = v->ne[0];
    const int64_t H        = v->ne[1];
    const int64_t n_tokens = v->ne[2];
    const int64_t n_seqs   = v->ne[3];

    for (int j = 0; j < n; ++j) {
        if (nd[j]->type != GGML_TYPE_F32) {
            return 0;
        }
    }
    for (const ggml_tensor * t : { q, k, alpha, dt, a, beta }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
            return 0;
        }
    }

    // the kernel norms a row of 128 values per warp, as the rms_norm kernel does for aligned rows
    if (S_v != 128 || q->ne[0] != S_v ||
        !ggml_are_same_shape(q, nd[1]) || !ggml_are_same_shape(k, nd[3]) || !ggml_are_same_stride(q, k) ||
        !ggml_cuda_is_aligned(q, 16) || !ggml_cuda_is_aligned(k, 16) ||
        (uintptr_t) nd[1]->data % 16 != 0 || (uintptr_t) nd[3]->data % 16 != 0 ||
        ggml_get_op_params_f32(nd[0], 0) != ggml_get_op_params_f32(nd[2], 0) ||
        ggml_get_op_params_f32(nd[1], 0) != ggml_get_op_params_f32(nd[3], 0) ||
        ggml_get_op_params_f32(nd[1], 1) != 0.0f || ggml_get_op_params_f32(nd[3], 1) != 0.0f) {
        return 0;
    }

    // the gate and beta are one value per head, alpha is read with the strides of beta
    if (nd[7]->ne[0] != 1 || nd[7]->ne[1] != H || nd[7]->ne[2] != n_tokens || nd[7]->ne[3] != n_seqs || !ggml_are_same_shape(nd[7], beta) ||
        alpha->ne[0] != H || alpha->ne[1] != n_tokens || alpha->ne[2] != n_seqs || alpha->ne[3] != 1 ||
        !ggml_are_same_shape(alpha, nd[4]) || !ggml_are_same_shape(alpha, nd[6]) ||
        alpha->nb[0] != beta->nb[1] || alpha->nb[1] != beta->nb[2] || alpha->nb[2] != beta->nb[3] ||
        !ggml_is_contiguous(dt) || !ggml_is_contiguous(a) || dt->ne[0] != H || ggml_nelements(dt) != H || a->ne[0] != H || ggml_nelements(a) != H) {
        return 0;
    }

    // only together with the stores, and only where the kernel with the prologue runs
    ggml_cuda_gated_delta_net_fused_cache cache;
    const int skip = ggml_cuda_try_gdn_cache_fusion(*cuda_ctx, cgraph, i + n - 1, cache);
    if (skip == 0 || !ggml_cuda_gated_delta_net_prologue_supported(cuda_ctx->device, gdn, cache)) {
        return 0;
    }

    // the group: the nodes above, the stores and their views of the gdn output, k, the gate and beta
    int     idxs[31];
    ggml_op ops_ext[31];
    int     outs[8];
    int     n_sub = 0;
    int     n_out = 0;
    for (int j = 0; j < n; ++j) {
        idxs[n_sub]      = i + j;
        ops_ext[n_sub++] = ops[j];
    }
    outs[n_out++] = i + n - 1;
    for (int j = i + n; j <= i + n - 1 + skip; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        const bool is_store = t->op == GGML_OP_CPY;
        const bool is_view  = t->op == GGML_OP_VIEW && (t->view_src == gdn || t->view_src == nd[3] || t->view_src == nd[6] || t->view_src == nd[8]);
        if (!is_store && !is_view) {
            continue;
        }
        if (n_sub == 31 || n_out == 8) {
            return 0;
        }
        idxs[n_sub]      = j;
        ops_ext[n_sub++] = t->op;
        if (is_store) {
            outs[n_out++] = j;
        }
    }
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops_ext, outs, n_out)) {
        return 0;
    }

    for (const ggml_tensor * src : { q, k, alpha, dt, a, beta }) {
        if (ggml_cuda_tensors_overlap(gdn, src)) {
            return 0;
        }
    }

    ggml_cuda_gated_delta_net_prologue pro = {};
    pro.q        = (const float *) q->data;
    pro.k        = (const float *) k->data;
    pro.sq1      = q->nb[1]/sizeof(float);
    pro.sq2      = q->nb[2]/sizeof(float);
    pro.sq3      = q->nb[3]/sizeof(float);
    pro.eps      = ggml_get_op_params_f32(nd[0], 0);
    pro.qk_scale = ggml_get_op_params_f32(nd[1], 0);
    pro.beta     = (const float *) beta->data;
    pro.sb1      = beta->nb[1]/sizeof(float);
    pro.sb2      = beta->nb[2]/sizeof(float);
    pro.sb3      = beta->nb[3]/sizeof(float);
    pro.alpha    = (const float *) alpha->data;
    pro.dt       = (const float *) dt->data;
    pro.a        = (const float *) a->data;

    ggml_cuda_op_gated_delta_net_prologue(*cuda_ctx, gdn, cache, pro);
    return n - 1 + skip;
}

// gather the nodes of ggml_cuda_try_fuse_gdn_prologue in front of the gdn at gdn_idx, and keep what the kernel reads
// in their place until the gdn. no batch size checks here (see ggml_cuda_gather_ssm_conv_state)
static void ggml_cuda_gather_gdn_prologue(ggml_cgraph * cgraph, int gdn_idx, ggml_backend_graph_optimize_params * params) {
    ggml_tensor * gdn = cgraph->nodes[gdn_idx];
    if (gdn->op != GGML_OP_GATED_DELTA_NET) {
        return;
    }

    const ggml_tensor * q    = gdn->src[0];
    const ggml_tensor * k    = gdn->src[1];
    const ggml_tensor * gate = gdn->src[3];
    const ggml_tensor * beta = gdn->src[4];
    if (q->op != GGML_OP_SCALE || q->src[0]->op != GGML_OP_RMS_NORM || k->op != GGML_OP_SCALE || k->src[0]->op != GGML_OP_RMS_NORM ||
        gate->op != GGML_OP_RESHAPE || gate->src[0]->op != GGML_OP_MUL || gate->src[0]->src[0]->op != GGML_OP_UNARY ||
        gate->src[0]->src[0]->src[0]->op != GGML_OP_ADD || beta->op != GGML_OP_UNARY) {
        return;
    }
    const ggml_tensor * mul = gate->src[0];
    const ggml_tensor * add = mul->src[0]->src[0];

    std::vector<int> moved;
    for (const ggml_tensor * t : std::initializer_list<const ggml_tensor *>{ q->src[0], q, k->src[0], k, add, mul->src[0], mul, gate, beta }) {
        const int idx = ggml_cuda_node_idx(cgraph, t, moved.empty() ? gdn_idx - 128 : moved.back() + 1, gdn_idx);
        if (idx < 0) {
            return;
        }
        moved.push_back(idx);
    }

    if (ggml_cuda_gather_nodes(cgraph, moved, gdn_idx, nullptr)) {
        for (ggml_tensor * t : { q->src[0]->src[0], k->src[0]->src[0], add->src[0], beta->src[0] }) {
            params->add_alloc_dep(params->user_data, t, gdn);
        }
    }
}

// gather a gathered ssm_conv_state/hist run + its q/k/v views right in front of gdn_prologue,
// keeping conv inputs alive until the gdn node finishes.
static void ggml_cuda_gather_gdn_conv_prologue(ggml_cgraph * cgraph, int gdn_idx, ggml_backend_graph_optimize_params * params) {
    if (gdn_idx < 9 || cgraph->nodes[gdn_idx]->op != GGML_OP_GATED_DELTA_NET) {
        return;
    }
    const int pro_start = gdn_idx - 9;
    static constexpr ggml_op pro_ops[10] = {
        GGML_OP_RMS_NORM, GGML_OP_SCALE, GGML_OP_RMS_NORM, GGML_OP_SCALE, GGML_OP_ADD,
        GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_UNARY, GGML_OP_GATED_DELTA_NET,
    };
    for (int k = 0; k < 10; ++k) {
        if (cgraph->nodes[pro_start + k]->op != pro_ops[k]) {
            return;
        }
    }
    ggml_tensor ** nd  = cgraph->nodes + pro_start;
    ggml_tensor *  gdn = nd[9];
    const ggml_tensor * q_view = nd[0]->src[0];
    const ggml_tensor * k_view = nd[2]->src[0];
    const ggml_tensor * v_view = gdn->src[2];
    if (q_view->op != GGML_OP_VIEW || k_view->op != GGML_OP_VIEW || v_view->op != GGML_OP_VIEW) {
        return;
    }
    const ggml_tensor * silu = q_view->view_src;
    if (silu == nullptr || k_view->view_src != silu || v_view->view_src != silu ||
            q_view->src[0] != silu || k_view->src[0] != silu || v_view->src[0] != silu) {
        return;
    }
    if (silu->op != GGML_OP_UNARY || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU ||
            silu->src[0] == nullptr || silu->src[0]->op != GGML_OP_SSM_CONV) {
        return;
    }

    const int silu_idx = ggml_cuda_node_idx(cgraph, silu, pro_start - 64, pro_start);
    if (silu_idx < 5) {
        return;
    }

    int conv_start = -1;
    const ggml_tensor * store_view = nullptr;
    const ggml_tensor * dep_x      = nullptr;
    const ggml_tensor * dep_state  = nullptr;
    const ggml_tensor * dep_cols   = nullptr;
    const ggml_tensor * dep_w      = silu->src[0]->src[1];

    static constexpr ggml_op hist_ops[10] = {
        GGML_OP_GET_ROWS, GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_RESHAPE, GGML_OP_VIEW,
        GGML_OP_CPY, GGML_OP_TRANSPOSE, GGML_OP_CONT, GGML_OP_SSM_CONV, GGML_OP_UNARY,
    };
    static constexpr ggml_op state_ops[6] = {
        GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_CPY, GGML_OP_SSM_CONV, GGML_OP_UNARY,
    };

    bool is_hist = (silu_idx >= 9);
    for (int k = 0; is_hist && k < 10; ++k) {
        if (cgraph->nodes[silu_idx - 9 + k]->op != hist_ops[k]) {
            is_hist = false;
        }
    }
    if (is_hist) {
        conv_start = silu_idx - 9;
        dep_state  = cgraph->nodes[conv_start]->src[0];
        dep_cols   = cgraph->nodes[conv_start]->src[1];
        dep_x      = cgraph->nodes[conv_start + 1]->src[1];
        store_view = cgraph->nodes[conv_start + 4];
    } else {
        bool is_state = true;
        for (int k = 0; k < 6; ++k) {
            if (cgraph->nodes[silu_idx - 5 + k]->op != state_ops[k]) {
                is_state = false;
                break;
            }
        }
        if (!is_state) {
            return;
        }
        conv_start = silu_idx - 5;
        const ggml_tensor * xt = cgraph->nodes[conv_start]->src[1];
        if (xt == nullptr || xt->op != GGML_OP_TRANSPOSE) {
            return;
        }
        dep_state  = cgraph->nodes[conv_start]->src[0];
        dep_x      = xt->src[0];
        store_view = cgraph->nodes[conv_start + 2];
    }

    const int q_idx = ggml_cuda_node_idx(cgraph, q_view, silu_idx + 1, pro_start);
    const int k_idx = ggml_cuda_node_idx(cgraph, k_view, silu_idx + 1, pro_start);
    const int v_idx = ggml_cuda_node_idx(cgraph, v_view, silu_idx + 1, pro_start);
    if (q_idx < 0 || k_idx < 0 || v_idx < 0 || q_idx == k_idx || q_idx == v_idx || k_idx == v_idx) {
        return;
    }
    int v_idxs[3] = { q_idx, k_idx, v_idx };
    std::sort(v_idxs, v_idxs + 3);

    std::vector<int> moved;
    moved.reserve((silu_idx - conv_start + 1) + 3);
    for (int j = conv_start; j <= silu_idx; ++j) {
        moved.push_back(j);
    }
    moved.push_back(v_idxs[0]);
    moved.push_back(v_idxs[1]);
    moved.push_back(v_idxs[2]);

    if (ggml_cuda_gather_nodes(cgraph, moved, pro_start, ggml_cuda_view_root(store_view))) {
        if (dep_x)     params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(dep_x), gdn);
        if (dep_w)     params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(dep_w), gdn);
        if (dep_state) params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(dep_state), gdn);
        if (dep_cols)  params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(dep_cols), gdn);
    }
}

// NV130 fused ssm_conv_state/hist + q/k/v views + gdn_prologue + cache stores -> single kernel launch.
static int ggml_cuda_try_fuse_gdn_conv_prologue(
        ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i, bool is_hist) {
    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
    if (!nv_opt_gdn_conv_fuse() || !nv_is_130(cc) || cuda_ctx->curr_stream_no != 0 ||
            !cuda_ctx->stream_context().concurrent_events.empty() || cuda_ctx->mcta_cnt == nullptr) {
        return 0;
    }

    static constexpr ggml_op hist_ops[10] = {
        GGML_OP_GET_ROWS, GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_RESHAPE, GGML_OP_VIEW,
        GGML_OP_CPY, GGML_OP_TRANSPOSE, GGML_OP_CONT, GGML_OP_SSM_CONV, GGML_OP_UNARY,
    };
    static constexpr ggml_op state_ops[6] = {
        GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_CPY, GGML_OP_SSM_CONV, GGML_OP_UNARY,
    };
    static constexpr ggml_op pro_ops[10] = {
        GGML_OP_RMS_NORM, GGML_OP_SCALE, GGML_OP_RMS_NORM, GGML_OP_SCALE, GGML_OP_ADD,
        GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_UNARY, GGML_OP_GATED_DELTA_NET,
    };

    const int conv_n = is_hist ? 10 : 6;
    const int v0     = i + conv_n;
    const int p0     = v0 + 3;
    if (p0 + 10 > cgraph->n_nodes) {
        return 0;
    }

    const ggml_op * c_ops = is_hist ? hist_ops : state_ops;
    for (int k = 0; k < conv_n; ++k) {
        if (cgraph->nodes[i + k]->op != c_ops[k]) {
            return 0;
        }
    }
    for (int k = 0; k < 3; ++k) {
        if (cgraph->nodes[v0 + k]->op != GGML_OP_VIEW) {
            return 0;
        }
    }
    for (int k = 0; k < 10; ++k) {
        if (cgraph->nodes[p0 + k]->op != pro_ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd_c = cgraph->nodes + i;
    ggml_tensor ** nd_p = cgraph->nodes + p0;
    ggml_tensor *  silu = nd_c[conv_n - 1];
    ggml_tensor *  gdn  = nd_p[9];

    const ggml_tensor * conv_state_in = nullptr;
    const ggml_tensor * conv_cols     = nullptr;
    const ggml_tensor * conv_x        = nullptr;
    const ggml_tensor * conv_w        = nullptr;
    const ggml_tensor * conv_store    = nullptr;
    int                 conv_cpy_idx  = -1;
    int64_t             C = 0, n_t = 0, S = 0, n_dst = 0;
    ggml_cuda_ssm_conv_state conv_args = {};

    if (is_hist) {
        const ggml_tensor * win  = nd_c[0];
        const ggml_tensor * cat  = nd_c[1];
        const ggml_tensor * tail = nd_c[2];
        conv_store = nd_c[4];
        const ggml_tensor * conv = nd_c[8];
        conv_state_in = win->src[0];
        conv_cols     = win->src[1];
        conv_x        = cat->src[1];
        conv_w        = conv->src[1];
        conv_cpy_idx  = i + 5;
        if (cat->src[0] != win || ggml_get_op_params_i32(cat, 0) != 1 || tail->src[0] != cat || tail->view_src != cat ||
                nd_c[5]->src[0] != tail || nd_c[5]->src[1] != conv_store || nd_c[6]->src[0] != cat || nd_c[7]->src[0] != nd_c[6] ||
                conv->src[0] != nd_c[7] || silu->src[0] != conv || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU) {
            return 0;
        }
        C = cat->ne[0]; n_t = conv_x->ne[1]; S = cat->ne[2]; n_dst = tail->ne[1];
        const int64_t n_conv = win->ne[1];
        for (const ggml_tensor * t : { conv_state_in, win, conv_x, cat, tail, conv_store, conv_w, conv, (const ggml_tensor *) silu }) {
            if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) return 0;
        }
        if (n_conv != 3 || conv_w->ne[0] != 4 || conv_w->ne[1] != C || C % 128 != 0 || n_t < 1 || n_t > 8 || cat->ne[3] != 1 ||
                conv_state_in->ne[0] != C || conv_state_in->ne[2] != S ||
                conv_cols->ne[0] != 3 || conv_cols->ne[1] != S || conv_cols->nb[0] != sizeof(int32_t) ||
                conv_x->ne[0] != C || conv_x->ne[2] != S || !ggml_is_contiguous(cat) || !ggml_is_contiguous(silu) ||
                silu->ne[0] != C || silu->ne[1] != n_t || silu->ne[2] != S ||
                n_dst < 1 || n_dst > 3 + n_t || tail->ne[0] != C || tail->ne[2] != S ||
                tail->nb[1] != cat->nb[1] || tail->nb[2] != cat->nb[2] ||
                tail->view_offs != (size_t) (3 + n_t - n_dst) * cat->nb[1] || !ggml_are_same_shape(tail, conv_store) ||
                conv_state_in->data != conv_store->data || conv_state_in->nb[1] != conv_store->nb[1] ||
                conv_state_in->nb[2] != conv_store->nb[2]) {
            return 0;
        }
        conv_args.state    = (const float *) conv_state_in->data;
        conv_args.state_sc = 1;
        conv_args.state_sj = conv_state_in->nb[1] / sizeof(float);
        conv_args.state_ss = conv_state_in->nb[2] / sizeof(float);
        conv_args.cols     = (const int32_t *) conv_cols->data;
        conv_args.cols_ss  = conv_cols->nb[1] / sizeof(int32_t);
        conv_args.x        = (const float *) conv_x->data;
        conv_args.x_st     = conv_x->nb[1] / sizeof(float);
        conv_args.x_ss     = conv_x->nb[2] / sizeof(float);
        conv_args.store    = (float *) conv_store->data;
        conv_args.store_sc = 1;
        conv_args.store_sj = conv_store->nb[1] / sizeof(float);
        conv_args.store_ss = conv_store->nb[2] / sizeof(float);
        conv_args.n_dst    = n_dst;
    } else {
        const ggml_tensor * cat  = nd_c[0];
        const ggml_tensor * tail = nd_c[1];
        conv_store = nd_c[2];
        const ggml_tensor * conv = nd_c[4];
        conv_state_in = cat->src[0];
        const ggml_tensor * xt = cat->src[1];
        conv_w       = conv->src[1];
        conv_cpy_idx = i + 3;
        if (ggml_get_op_params_i32(cat, 0) != 0 || xt->op != GGML_OP_TRANSPOSE || tail->src[0] != cat || tail->view_src != cat ||
                nd_c[3]->src[0] != tail || nd_c[3]->src[1] != conv_store || conv->src[0] != cat || silu->src[0] != conv ||
                ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU) {
            return 0;
        }
        conv_x = xt->src[0];
        const int64_t n_conv = conv_state_in->ne[0];
        C = cat->ne[1]; S = cat->ne[2]; n_t = conv_x->ne[1]; n_dst = n_conv;
        for (const ggml_tensor * t : { conv_state_in, conv_x, cat, tail, conv_store, conv_w, conv, (const ggml_tensor *) silu }) {
            if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) return 0;
        }
        if (n_conv != 3 || conv_w->ne[0] != 4 || conv_w->ne[1] != C || C % 128 != 0 || n_t < 1 || n_t > 8 || cat->ne[3] != 1 ||
                conv_state_in->ne[1] != C || conv_state_in->ne[2] != S || conv_x->ne[0] != C || conv_x->ne[2] != S ||
                !ggml_is_contiguous(cat) || !ggml_is_contiguous(silu) ||
                silu->ne[0] != C || silu->ne[1] != n_t || silu->ne[2] != S ||
                tail->ne[0] != 3 || tail->ne[1] != C || tail->ne[2] != S ||
                tail->nb[1] != cat->nb[1] || tail->nb[2] != cat->nb[2] || tail->view_offs != (size_t) n_t * sizeof(float) ||
                conv_store->ne[0] != 3 * C || conv_store->ne[1] != S || conv_store->ne[2] != 1 || conv_store->ne[3] != 1 ||
                conv_state_in->data != conv_store->data || conv_state_in->nb[1] != 3 * sizeof(float) ||
                conv_state_in->nb[2] != conv_store->nb[1]) {
            return 0;
        }
        conv_args.state    = (const float *) conv_state_in->data;
        conv_args.state_sc = 3;
        conv_args.state_sj = 1;
        conv_args.state_ss = conv_state_in->nb[2] / sizeof(float);
        conv_args.x        = (const float *) conv_x->data;
        conv_args.x_st     = conv_x->nb[1] / sizeof(float);
        conv_args.x_ss     = conv_x->nb[2] / sizeof(float);
        conv_args.store    = (float *) conv_store->data;
        conv_args.store_sc = 3;
        conv_args.store_sj = 1;
        conv_args.store_ss = conv_store->nb[1] / sizeof(float);
        conv_args.n_dst    = 3;
    }

    if (conv_w->nb[1] != 4 * sizeof(float) || (((uintptr_t) conv_w->data) & 15) != 0) {
        return 0;
    }

    // Verify gdn_prologue wiring and Q/K/V views of silu.
    if (nd_p[1]->src[0] != nd_p[0] || nd_p[3]->src[0] != nd_p[2] || nd_p[5]->src[0] != nd_p[4] ||
            nd_p[6]->src[0] != nd_p[5] || nd_p[7]->src[0] != nd_p[6] ||
            ggml_get_unary_op(nd_p[5]) != GGML_UNARY_OP_SOFTPLUS || ggml_get_unary_op(nd_p[8]) != GGML_UNARY_OP_SIGMOID ||
            gdn->src[0] != nd_p[1] || gdn->src[1] != nd_p[3] || gdn->src[3] != nd_p[7] || gdn->src[4] != nd_p[8]) {
        return 0;
    }
    const ggml_tensor * q     = nd_p[0]->src[0];
    const ggml_tensor * k     = nd_p[2]->src[0];
    const ggml_tensor * v     = gdn->src[2];
    const ggml_tensor * alpha = nd_p[4]->src[0];
    const ggml_tensor * dt    = nd_p[4]->src[1];
    const ggml_tensor * a     = nd_p[6]->src[1];
    const ggml_tensor * beta  = nd_p[8]->src[0];

    bool q_ok = false, k_ok = false, v_ok = false;
    for (int j = 0; j < 3; ++j) {
        const ggml_tensor * vt = cgraph->nodes[v0 + j];
        if (vt->src[0] != silu || vt->view_src != silu) return 0;
        if (vt == q) q_ok = true;
        else if (vt == k) k_ok = true;
        else if (vt == v) v_ok = true;
        else return 0;
    }
    if (!q_ok || !k_ok || !v_ok) {
        return 0;
    }

    const int64_t H     = v->ne[1];
    const int64_t neqk1 = q->ne[1];
    if (v->ne[0] != 128 || q->ne[0] != 128 || k->ne[0] != 128 || k->ne[1] != neqk1 ||
            q->ne[2] != n_t || k->ne[2] != n_t || v->ne[2] != n_t ||
            q->ne[3] != S || k->ne[3] != S || v->ne[3] != S ||
            C != (2 * neqk1 + H) * 128 || H < neqk1 || (H % neqk1) != 0) {
        return 0;
    }
    const size_t row_c = (size_t) C * sizeof(float);
    if (q->view_offs != 0 || k->view_offs != (size_t) neqk1 * 128 * sizeof(float) ||
            v->view_offs != (size_t) 2 * neqk1 * 128 * sizeof(float) ||
            q->nb[1] != 128 * sizeof(float) || k->nb[1] != 128 * sizeof(float) || v->nb[1] != 128 * sizeof(float) ||
            q->nb[2] != row_c || k->nb[2] != row_c || v->nb[2] != row_c ||
            q->nb[3] != row_c * (size_t) n_t || k->nb[3] != row_c * (size_t) n_t || v->nb[3] != row_c * (size_t) n_t) {
        return 0;
    }
    for (int j = 0; j < 10; ++j) {
        if (nd_p[j]->type != GGML_TYPE_F32) return 0;
    }
    for (const ggml_tensor * t : { q, k, v, alpha, dt, a, beta }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) return 0;
    }
    if (!ggml_are_same_shape(q, nd_p[1]) || !ggml_are_same_shape(k, nd_p[3]) ||
            ggml_get_op_params_f32(nd_p[0], 0) != ggml_get_op_params_f32(nd_p[2], 0) ||
            ggml_get_op_params_f32(nd_p[1], 0) != ggml_get_op_params_f32(nd_p[3], 0) ||
            ggml_get_op_params_f32(nd_p[1], 1) != 0.0f || ggml_get_op_params_f32(nd_p[3], 1) != 0.0f) {
        return 0;
    }
    if (nd_p[7]->ne[0] != 1 || nd_p[7]->ne[1] != H || nd_p[7]->ne[2] != n_t || nd_p[7]->ne[3] != S ||
            !ggml_are_same_shape(nd_p[7], beta) ||
            alpha->ne[0] != H || alpha->ne[1] != n_t || alpha->ne[2] != S || alpha->ne[3] != 1 ||
            !ggml_are_same_shape(alpha, nd_p[4]) || !ggml_are_same_shape(alpha, nd_p[6]) ||
            alpha->nb[0] != beta->nb[1] || alpha->nb[1] != beta->nb[2] || alpha->nb[2] != beta->nb[3] ||
            !ggml_is_contiguous(dt) || !ggml_is_contiguous(a) ||
            dt->ne[0] != H || ggml_nelements(dt) != H || a->ne[0] != H || ggml_nelements(a) != H) {
        return 0;
    }

    ggml_cuda_gated_delta_net_fused_cache cache;
    const int skip = ggml_cuda_try_gdn_cache_fusion(*cuda_ctx, cgraph, p0 + 9, cache);
    if (skip == 0 || !ggml_cuda_gated_delta_net_prologue_supported(cuda_ctx->device, gdn, cache)) {
        return 0;
    }

    // Subgraph escape check covering conv + 3 views + prologue + gdn + cache stores.
    int     idxs[64];
    ggml_op ops_ext[64];
    int     outs[12];
    int     n_sub = 0;
    int     n_out = 0;

    for (int k = 0; k < conv_n; ++k) {
        if (is_hist && (k == 3 || k == 4)) continue;
        if (!is_hist && k == 2) continue;
        idxs[n_sub]      = i + k;
        ops_ext[n_sub++] = c_ops[k];
    }
    for (int k = 0; k < 3; ++k) {
        idxs[n_sub]      = v0 + k;
        ops_ext[n_sub++] = GGML_OP_VIEW;
    }
    for (int k = 0; k < 10; ++k) {
        idxs[n_sub]      = p0 + k;
        ops_ext[n_sub++] = pro_ops[k];
    }
    outs[n_out++] = conv_cpy_idx;
    outs[n_out++] = p0 + 9;
    for (int j = p0 + 10; j <= p0 + 9 + skip; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        const bool is_store = (t->op == GGML_OP_CPY);
        const bool is_view  = (t->op == GGML_OP_VIEW &&
            (t->view_src == gdn || t->view_src == nd_p[3] || t->view_src == nd_p[6] ||
             t->view_src == nd_p[8] || t->view_src == v));
        if (!is_store && !is_view) {
            continue;
        }
        if (n_sub >= 64 || n_out >= 12) {
            return 0;
        }
        idxs[n_sub]      = j;
        ops_ext[n_sub++] = t->op;
        if (is_store) {
            outs[n_out++] = j;
        }
    }
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops_ext, outs, n_out)) {
        return 0;
    }

    // Memory overlap checks between inputs and outputs.
    const ggml_tensor * srcs[8] = { conv_state_in, conv_x, conv_w, conv_cols, alpha, dt, a, beta };
    for (const ggml_tensor * src : srcs) {
        if (src == nullptr) continue;
        if (ggml_cuda_tensors_overlap(gdn, src)) return 0;
        if (src != conv_state_in && ggml_cuda_tensors_overlap(conv_store, src)) return 0;
    }
    if (ggml_cuda_tensors_overlap(gdn, conv_store)) {
        return 0;
    }

    ggml_cuda_gated_delta_net_prologue pro = {};
    pro.eps      = ggml_get_op_params_f32(nd_p[0], 0);
    pro.qk_scale = ggml_get_op_params_f32(nd_p[1], 0);
    pro.beta     = (const float *) beta->data;
    pro.sb1      = beta->nb[1] / sizeof(float);
    pro.sb2      = beta->nb[2] / sizeof(float);
    pro.sb3      = beta->nb[3] / sizeof(float);
    pro.alpha    = (const float *) alpha->data;
    pro.dt       = (const float *) dt->data;
    pro.a        = (const float *) a->data;

    if (!ggml_cuda_op_gated_delta_net_conv_prologue(*cuda_ctx, gdn, cache, pro, conv_args, conv_w)) {
        return 0;
    }
    return (p0 + 9 + skip) - i;
}

static int ggml_cuda_try_fuse_inkling2(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    switch (cgraph->nodes[i]->op) {
        case GGML_OP_CONCAT:
            if (int n = ggml_cuda_try_fuse_short_conv(cuda_ctx, cgraph, i)) {
                return n;
            }
            if (int n = ggml_cuda_try_fuse_loop_ctrl(cuda_ctx, cgraph, i)) {
                return n;
            }
            return ggml_cuda_try_fuse_depth_mix(cuda_ctx, cgraph, i);
        case GGML_OP_CONT:
            return ggml_cuda_try_fuse_loop_ctrl(cuda_ctx, cgraph, i);
        case GGML_OP_RMS_NORM:
            return ggml_cuda_try_fuse_depth_mix(cuda_ctx, cgraph, i);
        case GGML_OP_MUL:
        case GGML_OP_L2_NORM:
            return ggml_cuda_try_fuse_l2_clip(cuda_ctx, cgraph, i);
        case GGML_OP_SCALE:
            return ggml_cuda_try_fuse_situ(cuda_ctx, cgraph, i);
        default:
            return 0;
    }
}

static int ggml_cuda_try_fuse_li_get_rows(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static const bool opt_li_fused = nv_opt_global() && nv_env_enabled("NV_OPT_LI_FUSED_POOL");
    if (!opt_li_fused || i + 3 >= cgraph->n_nodes) {
        return 0;
    }
    const ggml_op ops[4] = { GGML_OP_GET_ROWS, GGML_OP_RESHAPE, GGML_OP_FILL, GGML_OP_LIGHTNING_INDEXER };
    const int out_idx = i + 3;
    if (!ggml_can_fuse_subgraph(cgraph, i, 4, ops, &out_idx, 1)) {
        return 0;
    }
    if (!ggml_cuda_check_fusion_memory_ranges(cgraph, i, 4, &out_idx, 1)) {
        return 0;
    }
    ggml_tensor * gr = cgraph->nodes[i + 0];
    ggml_tensor * rs = cgraph->nodes[i + 1];
    ggml_tensor * fl = cgraph->nodes[i + 2];
    ggml_tensor * li = cgraph->nodes[i + 3];
    if (rs->src[0] != gr || li->src[1] != rs || li->src[2] != fl) {
        return 0;
    }
    if (fl->type != GGML_TYPE_F32 || !ggml_is_contiguous(fl)) {
        return 0;
    }
    const ggml_tensor * q     = li->src[0];
    const ggml_tensor * k_src = gr->src[0];
    const ggml_tensor * idxs  = gr->src[1];
    const ggml_tensor * mask  = li->src[3];
    if (q == nullptr || k_src == nullptr || idxs == nullptr || mask == nullptr) {
        return 0;
    }
    if (fl->ne[0] != q->ne[1] || fl->ne[1] != q->ne[2] || fl->ne[2] != q->ne[3]) {
        return 0;
    }
    const float w_val = ggml_get_op_params_f32(fl, 0);
    if (!ggml_cuda_lightning_indexer_fused_f16(*cuda_ctx, q, k_src, idxs, mask, w_val, li)) {
        return 0;
    }
    return 3;
}

static int ggml_cuda_try_fuse_top_k_sel_idx(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    if (i + 1 >= cgraph->n_nodes) {
        return 0;
    }
    const ggml_op ops[2] = { GGML_OP_TOP_K, GGML_OP_TOP_K_MASK };
    const int out_idx = i + 1;
    if (!ggml_can_fuse_subgraph(cgraph, i, 2, ops, &out_idx, 1)) {
        return 0;
    }
    if (!ggml_cuda_check_fusion_memory_ranges(cgraph, i, 2, &out_idx, 1)) {
        return 0;
    }
    ggml_tensor * top_k = cgraph->nodes[i + 0];
    ggml_tensor * sel   = cgraph->nodes[i + 1];
    if (!ggml_cuda_op_top_k_sel_idx_blk4(*cuda_ctx, top_k, sel)) {
        return 0;
    }
    return 1;
}

// try and fuse nodes and return the number of nodes to skip
int ggml_cuda_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    if (int n = ggml_cuda_try_fuse_inkling2(cuda_ctx, cgraph, i)) {
        return n;
    }

    ggml_tensor * node = cgraph->nodes[i];

    if (node->op == GGML_OP_TOP_K) {
        if (int n = ggml_cuda_try_fuse_top_k_sel_idx(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    if (node->op == GGML_OP_GET_ROWS) {
        if (int n = ggml_cuda_try_fuse_li_get_rows(cuda_ctx, cgraph, i)) {
            return n;
        }
        if (int n = ggml_cuda_try_fuse_gdn_conv_prologue(cuda_ctx, cgraph, i, /*is_hist=*/ true)) {
            return n;
        }
        if (int n = ggml_cuda_try_fuse_ssm_conv_hist(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    if (node->op == GGML_OP_CONCAT) {
        if (int n = ggml_cuda_try_fuse_gdn_conv_prologue(cuda_ctx, cgraph, i, /*is_hist=*/ false)) {
            return n;
        }
        if (int n = ggml_cuda_try_fuse_ssm_conv_state(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    if (node->op == GGML_OP_RMS_NORM) {
        if (int n = ggml_cuda_try_fuse_gdn_prologue(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    // a scaled matmul only takes part in the gate/up/GLU fusion, which passes its weight scale on
    const bool scaled_mm = (node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID) && ggml_get_src_scale(node, 0);

    if (node->op == GGML_OP_MUL_MAT_ID && cuda_ctx->stream_context().concurrent_events.empty() &&
            ggml_cuda_match_shared_expert(cgraph, i, i + 3) &&
            ggml_cuda_should_fuse_mul_mat_vec_q(cgraph->nodes[i + 2]->src[1])) {
        const int outputs[] = { i + 2, i + 5 };
        if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, 6, outputs, 2)) {
            ggml_tensor * routed = cgraph->nodes[i + 2];
            ggml_tensor * shared = cgraph->nodes[i + 5];
            const ggml_tensor * up = routed->src[1];
            ggml_cuda_mm_fusion_args_host fusion{};
            fusion.gate = routed->src[0]->src[0];
            fusion.glu_op = ggml_get_glu_op(routed);
            fusion.glu_limit = ggml_get_op_params_f32(routed, 3);
            fusion.shared_up = shared->src[1]->src[0];
            fusion.shared_gate = shared->src[0]->src[0];
            fusion.shared_dst = shared;
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, up->src[0], up->src[1], up->src[2], routed, &fusion);
            return 5;
        }
    }

    if (node->op == GGML_OP_MUL) {
        ggml_cuda_moe_weighted_reduction_match match;
        if (ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
            if (const int skip_sm = ggml_cuda_try_shexp_moe_fused_sm60(
                    *cuda_ctx, cgraph, i, match.node_count,
                    match.experts, match.expert_scale, match.weights, match.dst)) {
                return skip_sm;
            }
            const int output_idx = i + match.node_count - 1;
            if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, match.node_count, &output_idx, 1)) {
                ggml_cuda_op_moe_weighted_reduction(
                    *cuda_ctx, match.experts, match.expert_scale, match.weights, match.dst);
                return match.node_count - 1;
            }
        }
    }

    // Fused 1D dilated depthwise conv: IM2COL -> RESHAPE -> MUL_MAT -> PERMUTE -> CONT [-> RESHAPE -> SILU].
    if (node->op == GGML_OP_IM2COL) {
        if (const int skip = ggml_cuda_try_ple_conv1d_trans_silu(*cuda_ctx, cgraph, i)) {
            return skip;
        }
    }

    // alpha/beta gate prep + gated_delta_net (+ optional state cache cpy) on NV130 N=1
    if (node->op == GGML_OP_ADD || (node->op == GGML_OP_UNARY && ggml_get_unary_op(node) == GGML_UNARY_OP_SIGMOID)) {
        if (const int skip = ggml_cuda_try_gdn_gate_fusion(*cuda_ctx, cgraph, i)) {
            return skip;
        }
    }

    // gated_delta_net -> cpy: scatter recurrent-state snapshots into the cache
    if (node->op == GGML_OP_GATED_DELTA_NET) {
        ggml_cuda_gated_delta_net_fused_cache fused_state_cpy;
        const int nodes_to_skip = ggml_cuda_try_gdn_cache_fusion(*cuda_ctx, cgraph, i, fused_state_cpy);
        if (nodes_to_skip > 0) {
#ifdef GGML_CUDA_DEBUG
            GGML_LOG_INFO("%s: fused gated_delta_net snapshot copies for %s (skipped %d nodes)\n",
                          __func__, node->name, nodes_to_skip);
#endif
            ggml_cuda_op_gated_delta_net_fused_cache(*cuda_ctx, node, fused_state_cpy);
            return nodes_to_skip;
        }
    }

    // ssm_scan -> cpy: scatter recurrent-state snapshots into the cache
    if (node->op == GGML_OP_SSM_SCAN) {
        ggml_cuda_ssm_scan_fused_cache fused_state_cpy;
        const int nodes_to_skip = ggml_cuda_try_ssm_scan_cache_fusion(cgraph, i, fused_state_cpy);
        if (nodes_to_skip > 0) {
#ifdef GGML_CUDA_DEBUG
            GGML_LOG_INFO("%s: fused ssm_scan snapshot copies for %s (skipped %d nodes)\n",
                          __func__, node->name, nodes_to_skip);
#endif
            ggml_cuda_op_ssm_scan_fused_cache(*cuda_ctx, node, fused_state_cpy);
            return nodes_to_skip;
        }
    }

    //topk-moe
    if (cgraph->nodes[i]->op == GGML_OP_UNARY || cgraph->nodes[i]->op == GGML_OP_SOFT_MAX ||
            cgraph->nodes[i]->op == GGML_OP_ARGSORT) {
        ggml_cuda_topk_moe_args args;
        const bool              can_fuse = ggml_cuda_topk_moe_fusion(cgraph, i, args);
        std::vector<ggml_op>    ops;
        ops.reserve(13);  // max ops; avoids gcc -Wstringop-overflow false positive

        if (can_fuse) {
            const ggml_tensor * logits  = node->src[0];
            ggml_tensor *       weights = nullptr;
            ggml_tensor *       ids     = nullptr;
            const ggml_tensor * bias    = nullptr;
            const ggml_tensor * denom   = nullptr;
            const ggml_tensor * scale   = nullptr;

            // one block reads all logits before it writes, so logits may alias the out nodes
            const ggml_tensor * logits_may_alias = ggml_nrows(node) <= TOPK_MOE_ROWS_PER_BLOCK ? logits : nullptr;

            if (!args.delayed_softmax) {
                int out_nodes[2];  // nodes which can't be elided

                if (args.sigmoid) {
                    ops.insert(ops.end(), { GGML_OP_UNARY });
                } else if (args.sqrt_softplus) {
                    ops.insert(ops.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
                } else {
                    ops.insert(ops.end(), { GGML_OP_SOFT_MAX });
                }
                ops.push_back(GGML_OP_RESHAPE);
                if (args.prob_bias) {
                    ops.push_back(GGML_OP_ADD);
                    bias = cgraph->nodes[i + ops.size() - 1]->src[1];
                }
                if (args.n_groups > 0) {
                    for (const auto & p : topk_moe_group_pattern) {
                        ops.push_back(p.op);
                    }
                }
                ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
                out_nodes[0] = i + ops.size() - 2;
                ids = cgraph->nodes[out_nodes[0]];

                if (args.norm) {
                    ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, args.norm_bias ? GGML_OP_SCALE : GGML_OP_CLAMP,
                                            GGML_OP_DIV, GGML_OP_RESHAPE });
                    denom = cgraph->nodes[i + ops.size() - 3];
                }
                if (args.scale) {
                    ops.insert(ops.end(), { GGML_OP_SCALE });
                    scale = cgraph->nodes[i + ops.size() - 1];
                }

                weights      = cgraph->nodes[i + ops.size() - 1];
                out_nodes[1] = i + ops.size() - 1;

                if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                        ggml_cuda_should_use_topk_moe(node, logits, weights, ids) &&
                        ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops.size(), out_nodes, 2, logits_may_alias)) {
                    ggml_cuda_op_topk_moe(*cuda_ctx, logits, weights, ids, denom, scale, bias, args);
                    return ops.size() - 1;
                }
            } else if (!args.norm && !args.prob_bias) {
                //special case gpt-oss, no norm, no bias.
                ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_RESHAPE,
                                        GGML_OP_SOFT_MAX, GGML_OP_RESHAPE });
                weights                     = cgraph->nodes[i + 5];
                ids                         = cgraph->nodes[i + 1];
                const ggml_tensor * softmax = cgraph->nodes[i + 4];

                int out_nodes[2] = { i + 1, i + 5 };
                if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                        ggml_cuda_should_use_topk_moe(softmax, logits, weights, ids) &&
                        ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops.size(), out_nodes, 2, logits_may_alias)) {
                    ggml_cuda_op_topk_moe(*cuda_ctx, logits, weights, ids, denom, scale, bias, args);
                    return ops.size() - 1;
                }
            }
        }
    }

    //RoPE + view + set-rows
    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_tensor * rope     = cgraph->nodes[i];
        ggml_tensor * set_rows = cgraph->nodes[i + 2];

        ggml_cuda_op_rope_fused(*cuda_ctx, rope, set_rows);
        return 2;
    }

    // Snake activation: y = x + sin(a*x)^2 * inv_b
    // Naive 5-op decomposition emitted by frontends: mul -> sin -> sqr -> mul -> add
    if (ggml_can_fuse_subgraph(cgraph, i,
            { GGML_OP_MUL, GGML_OP_SIN, GGML_OP_SQR, GGML_OP_MUL, GGML_OP_ADD },
            { i + 4 })) {
        const ggml_tensor * mul0 = cgraph->nodes[i];
        const ggml_tensor * sqr  = cgraph->nodes[i + 2];
        const ggml_tensor * mul1 = cgraph->nodes[i + 3];
        ggml_tensor *       add  = cgraph->nodes[i + 4];

        // x carries the full activation shape, a is the broadcast operand
        const ggml_tensor * x = ggml_are_same_shape(mul0, mul0->src[0]) ? mul0->src[0] : mul0->src[1];
        const ggml_tensor * a = (x == mul0->src[0]) ? mul0->src[1] : mul0->src[0];

        // mul1 reads sqr and inv_b in either operand order
        const ggml_tensor * inv_b = (mul1->src[0] == sqr) ? mul1->src[1] : mul1->src[0];

        // closure check: the trailing add must read the same x as the leading mul
        const ggml_tensor * x_in_add = (add->src[0] == mul1) ? add->src[1] : add->src[0];

        // Kernel iterates over total = T * C, so x and add must be 2D and
        // a / inv_b must collapse to [1, C, 1, 1]. Higher dims are not handled.
        const bool dim_ok   = (x->ne[2]   == 1 && x->ne[3]   == 1) &&
                              (add->ne[2] == 1 && add->ne[3] == 1) &&
                              (a->ne[2]   == 1 && a->ne[3]   == 1);
        const bool shape_ok = ggml_are_same_shape(a, inv_b) && a->ne[0] == 1 && a->ne[1] == x->ne[1];

        // x is in the supported whitelist and every chain intermediate shares
        // x's type. launch_snake reads a and inv_b as const float *, so they
        // stay F32.
        const ggml_tensor * sin1 = cgraph->nodes[i + 1];
        const bool types_ok = (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F16 || x->type == GGML_TYPE_BF16) &&
                              (a->type    == GGML_TYPE_F32) && (inv_b->type == GGML_TYPE_F32) &&
                              (mul0->type == x->type) && (sin1->type  == x->type) &&
                              (sqr->type  == x->type) && (mul1->type  == x->type) &&
                              (add->type  == x->type);

        // kernel reads x[idx] and a[c] / inv_b[c] linearly, so every operand is contiguous
        const bool contig_ok = ggml_is_contiguous(x) && ggml_is_contiguous(add) &&
                               ggml_is_contiguous(a) && ggml_is_contiguous(inv_b);

        if (types_ok && shape_ok && dim_ok && contig_ok && x_in_add == x) {
            ggml_cuda_op_snake_fused(*cuda_ctx, x, a, inv_b, add);
            return 4;
        }
    }

    // Fused MoE shared-expert tail: [UNARY(SIGMOID) [1,N]] -> MUL([M,N], [1,N]) -> ADD([M,N], [M,N])
    if (node->op == GGML_OP_UNARY || node->op == GGML_OP_MUL) {
        if (const int skip = ggml_cuda_try_shexp_tail_fused(*cuda_ctx, cgraph, i)) {
            return skip;
        }
    }

    // multi-(add or mul)
    if (node->op == GGML_OP_ADD || node->op == GGML_OP_MUL) {
        int     n_fuse = 0;
        ggml_op ops[8];
        std::fill(ops, ops + 8, node->op);

        for (; n_fuse <= 6; ++n_fuse) {
            if (!ggml_can_fuse(cgraph, i + n_fuse, ops + n_fuse, 2)) {
                break;
            }
            if (cgraph->nodes[i + n_fuse] != cgraph->nodes[i + n_fuse + 1]->src[0]) {
                break;
            }
            if (!ggml_are_same_layout(cgraph->nodes[i + n_fuse]->src[1], cgraph->nodes[i + n_fuse + 1]->src[1])) {
                break;
            }
        }

        n_fuse++;

        if (n_fuse > 1) {
            ggml_tensor fused_node;
            memcpy(&fused_node, node, sizeof(ggml_tensor));
            for (int j = 0; j < n_fuse - 1; ++j) {
                fused_node.src[j + 2] = cgraph->nodes[i + j + 1]->src[1];
            }
            fused_node.data = cgraph->nodes[i + n_fuse - 1]->data;
            if (node->op == GGML_OP_ADD) {
                ggml_cuda_op_fused_add(*cuda_ctx, &fused_node, n_fuse);
            } else {
                ggml_cuda_op_fused_mul(*cuda_ctx, &fused_node, n_fuse);
            }
            return n_fuse - 1;
        }
    }

    bool fused_mul_mat_vec = false;
    int  fused_node_count  = 0;

    auto get_bias_tensor = [](const ggml_tensor * bias_node, const ggml_tensor * mul_node, ggml_op op_bias) -> const ggml_tensor * {
        if (op_bias == GGML_OP_ADD) {
            if (bias_node->src[0] == mul_node) {
                return bias_node->src[1];
            }
            if (bias_node->src[1] == mul_node) {
                return bias_node->src[0];
            }
            return nullptr;
        }
        GGML_ASSERT(op_bias == GGML_OP_ADD_ID);
        GGML_ASSERT(bias_node->src[0] == mul_node);
        return bias_node->src[1];
    };

    // gate + glu + up, with optional bias on both lanes.
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (ggml_cuda_can_fuse(cgraph, i, { op, bias_op, op, bias_op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu         = cgraph->nodes[i + 4];
            ggml_tensor * gate_bias_n = glu->src[0];
            ggml_tensor * up_bias_n   = glu->src[1];

            //we don't assume the order for {gate, up}. Instead infer it from the bias tensor
            ggml_tensor * gate_n = nullptr;
            ggml_tensor * up_n   = nullptr;

            if (gate_bias_n->src[0] == cgraph->nodes[i] || gate_bias_n->src[1] == cgraph->nodes[i]) {
                gate_n = cgraph->nodes[i];
                up_n   = cgraph->nodes[i + 2];
            } else if (gate_bias_n->src[0] == cgraph->nodes[i + 2] || gate_bias_n->src[1] == cgraph->nodes[i + 2]) {
                gate_n = cgraph->nodes[i + 2];
                up_n   = cgraph->nodes[i];
            } else {
                continue;
            }

            const ggml_tensor * up_bias_tensor   = get_bias_tensor(up_bias_n, up_n, bias_op);
            const ggml_tensor * gate_bias_tensor = get_bias_tensor(gate_bias_n, gate_n, bias_op);

            if (!up_bias_tensor || !gate_bias_tensor) {
                continue;
            }

            // we don't support repeating adds
            if (bias_op == GGML_OP_ADD && (!ggml_are_same_shape(gate_bias_n->src[0], gate_bias_n->src[1]) ||
                                           !ggml_are_same_shape(up_bias_n->src[0], up_bias_n->src[1]))) {
                continue;
            }

            const ggml_tensor * src0 = up_n->src[0];
            const ggml_tensor * src1 = up_n->src[1];
            const ggml_tensor * ids  = op == GGML_OP_MUL_MAT_ID ? up_n->src[2] : nullptr;

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up_n, gate_n)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias_tensor;
                fusion_data.gate_bias  = gate_bias_tensor;
                fusion_data.x_scale    = ggml_get_src_scale(up_n, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate_n, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias_tensor;
                fusion_data.gate_bias  = gate_bias_tensor;
                fusion_data.x_scale    = ggml_get_src_scale(up_n, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate_n, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }
        } else if (ggml_cuda_can_fuse(cgraph, i, { op, op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu  = cgraph->nodes[i + 2];
            ggml_tensor * gate = glu->src[0];
            ggml_tensor * up   = glu->src[1];

            bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) ||
                      (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);

            if (!ok) {
                continue;
            }

            const ggml_tensor * src0 = up->src[0];
            const ggml_tensor * src1 = up->src[1];
            const ggml_tensor * ids  = op == GGML_OP_MUL_MAT_ID ? up->src[2] : nullptr;

            const int cc_fp4 = ggml_cuda_info().devices[cuda_ctx->device].cc;
            if (nv_opt_fp4() && nv_is_130(cc_fp4) &&
                    (src0->type == GGML_TYPE_NVFP4 || src0->type == GGML_TYPE_MXFP4) &&
                    ggml_cuda_should_fuse_mul_mat(up, gate, glu)) {
                const ggml_tensor * up_s   = ggml_get_src_scale(up, 0);
                const ggml_tensor * gate_s = ggml_get_src_scale(gate, 0);
                const ggml_glu_op glu_op   = ggml_get_glu_op(glu);
                const float glu_limit      = ggml_get_op_params_f32(glu, 3);
                const bool handled = ids
                    ? ggml_cuda_mul_mat_id_fp4(*cuda_ctx, src0, src1, ids, glu, up_s, gate->src[0], gate_s, glu_op, glu_limit)
                    : ggml_cuda_mul_mat_fp4   (*cuda_ctx, src0, src1,      glu, up_s, gate->src[0], gate_s, glu_op, glu_limit);
                if (handled) {
                    fused_mul_mat_vec = true;
                    fused_node_count  = 3;
                    break;
                }
            }

            if (nv_opt_fq4() && nv_is_130(cc_fp4) &&
                    src0->type == GGML_TYPE_FQ4_256 && !ids &&
                    ggml_cuda_should_fuse_mul_mat(up, gate, glu)) {
                const ggml_glu_op glu_op = ggml_get_glu_op(glu);
                const float glu_limit    = ggml_get_op_params_f32(glu, 3);
                if (ggml_cuda_mul_mat_fq4(*cuda_ctx, src0, src1, glu, gate->src[0], glu_op, glu_limit)) {
                    fused_mul_mat_vec = true;
                    fused_node_count  = 3;
                    break;
                }
            }

            if (nv_opt_q() && nv_is_130(cc_fp4) &&
                    ggml_cuda_is_q_hfma2_type(src0->type) &&
                    ggml_cuda_should_fuse_mul_mat(up, gate, glu)) {
                const ggml_glu_op glu_op = ggml_get_glu_op(glu);
                const float glu_limit    = ggml_get_op_params_f32(glu, 3);
                const bool handled = ids
                    ? ggml_cuda_mul_mat_id_q_hfma2(*cuda_ctx, src0, src1, ids, glu, gate->src[0], glu_op, glu_limit)
                    : ggml_cuda_mul_mat_q_hfma2   (*cuda_ctx, src0, src1,      glu, gate->src[0], glu_op, glu_limit);
                if (handled) {
                    fused_mul_mat_vec = true;
                    fused_node_count  = 3;
                    break;
                }
            }

            if (nv_opt_fp8() && nv_is_130(cc_fp4) &&
                    src0->type == GGML_TYPE_F8_E4M3 && gate->src[0]->type == GGML_TYPE_F8_E4M3 &&
                    glu->src[0] == gate && glu->src[1] == up &&
                    up->src[1] == gate->src[1] && (ids == nullptr || up->src[2] == gate->src[2])) {
                const bool is_mmid = ids != nullptr;
                const ggml_tensor * up_s   = ggml_get_src_scale(up, 0);
                const ggml_tensor * gate_s = ggml_get_src_scale(gate, 0);
                if (ggml_cuda_fp8_is_block128(src0, up_s, is_mmid) && ggml_cuda_fp8_is_block128(gate->src[0], gate_s, is_mmid)) {
                    const ggml_glu_op glu_op = ggml_get_glu_op(glu);
                    const float glu_limit    = ggml_get_op_params_f32(glu, 3);
                    const bool handled = is_mmid
                        ? ggml_cuda_mul_mat_id_fp8_block128_nv(*cuda_ctx, src0, src1, ids, glu, up_s, gate->src[0], gate_s, glu_op, glu_limit)
                        : ggml_cuda_mul_mat_fp8_block128_nv   (*cuda_ctx, src0, src1,      glu, up_s, gate->src[0], gate_s, glu_op, glu_limit);
                    if (handled) {
                        fused_mul_mat_vec = true;
                        fused_node_count  = 3;
                        break;
                    }
                }
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up, gate)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate->src[0];
                fusion_data.x_scale    = ggml_get_src_scale(up, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate->src[0];
                fusion_data.x_scale    = ggml_get_src_scale(up, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_q(up, gate, glu)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate->src[0];
                fusion_data.x_scale    = ggml_get_src_scale(up, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);
                fusion_data.prec_src1  = ggml_prec_get_src(up, 1);

                ggml_cuda_mul_mat_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (ids == nullptr && ggml_cuda_should_fuse_mul_mat(up, gate, glu)) {
                if (ggml_cuda_mul_mat_cublas_glu(*cuda_ctx, up, gate, glu)) {
                    fused_mul_mat_vec = true;
                    fused_node_count  = 3;
                    break;
                }
            }
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    // Sibling NVFP4 GDN pair fusion on NV130: MUL_MAT(a), [RESHAPE], MUL_MAT(b) sharing src1.
    if (nv_opt_fp4() && nv_is_130(ggml_cuda_info().devices[cuda_ctx->device].cc) &&
            node->op == GGML_OP_MUL_MAT && node->src[0]->type == GGML_TYPE_NVFP4 && node->src[1]->type == GGML_TYPE_F32) {
        auto scale_ok = [](const ggml_tensor * s) {
            return s == nullptr || (s->type == GGML_TYPE_F32 && ggml_is_contiguous(s) && ggml_nelements(s) == 1);
        };
        const ggml_tensor * scale_a = ggml_get_src_scale(node, 0);
        if (scale_ok(scale_a)) {
            if (i + 2 < cgraph->n_nodes) {
                const ggml_op ops3[] = { GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_MUL_MAT };
                const int out3[] = { i + 1, i + 2 };
                if (ggml_can_fuse_subgraph(cgraph, i, 3, ops3, out3, 2) &&
                        cgraph->nodes[i + 1]->src[0] == node &&
                        cgraph->nodes[i + 1]->data == node->data &&
                        ggml_cuda_check_fusion_memory_ranges(cgraph, i, 3, out3, 2)) {
                    ggml_tensor * mm_b = cgraph->nodes[i + 2];
                    const ggml_tensor * scale_b = ggml_get_src_scale(mm_b, 0);
                    if (mm_b->src[0]->type == GGML_TYPE_NVFP4 && mm_b->src[1] == node->src[1] &&
                            scale_ok(scale_b) &&
                            ggml_cuda_mul_mat_fp4_pair(*cuda_ctx, node->src[0], mm_b->src[0], node->src[1],
                                                       node, mm_b, scale_a, scale_b)) {
                        return 2;
                    }
                }
            }
            if (i + 1 < cgraph->n_nodes) {
                const ggml_op ops2[] = { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT };
                const int out2[] = { i, i + 1 };
                if (ggml_can_fuse_subgraph(cgraph, i, 2, ops2, out2, 2) &&
                        ggml_cuda_check_fusion_memory_ranges(cgraph, i, 2, out2, 2)) {
                    ggml_tensor * mm_b = cgraph->nodes[i + 1];
                    const ggml_tensor * scale_b = ggml_get_src_scale(mm_b, 0);
                    if (mm_b->src[0]->type == GGML_TYPE_NVFP4 && mm_b->src[1] == node->src[1] &&
                            scale_ok(scale_b) &&
                            ggml_cuda_mul_mat_fp4_pair(*cuda_ctx, node->src[0], mm_b->src[0], node->src[1],
                                                       node, mm_b, scale_a, scale_b)) {
                        return 1;
                    }
                }
            }
        }
    }

    // Sibling small-M F16/BF16 pair fusion on NV130: MUL_MAT(a), [RESHAPE], MUL_MAT(b) sharing src1 (e.g. GDN ssm_beta + ssm_alpha).
    if (nv_opt_q() && nv_is_130(ggml_cuda_info().devices[cuda_ctx->device].cc) &&
            !scaled_mm && node->op == GGML_OP_MUL_MAT &&
            (node->src[0]->type == GGML_TYPE_F16 || node->src[0]->type == GGML_TYPE_BF16) &&
            node->src[1]->type == GGML_TYPE_F32) {
        if (i + 2 < cgraph->n_nodes) {
            const ggml_op ops3[] = { GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_MUL_MAT };
            const int out3[] = { i + 1, i + 2 };
            if (ggml_can_fuse_subgraph(cgraph, i, 3, ops3, out3, 2) &&
                    cgraph->nodes[i + 1]->src[0] == node &&
                    cgraph->nodes[i + 1]->data == node->data &&
                    ggml_cuda_check_fusion_memory_ranges(cgraph, i, 3, out3, 2)) {
                ggml_tensor * mm_b = cgraph->nodes[i + 2];
                if (mm_b->src[0]->type == node->src[0]->type && mm_b->src[1] == node->src[1] &&
                        ggml_get_src_scale(mm_b, 0) == nullptr &&
                        ggml_cuda_mul_mat_f16_pair(*cuda_ctx, node->src[0], mm_b->src[0], node->src[1], node, mm_b)) {
                    return 2;
                }
            }
        }
        if (i + 1 < cgraph->n_nodes) {
            const ggml_op ops2[] = { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT };
            const int out2[] = { i, i + 1 };
            if (ggml_can_fuse_subgraph(cgraph, i, 2, ops2, out2, 2) &&
                    ggml_cuda_check_fusion_memory_ranges(cgraph, i, 2, out2, 2)) {
                ggml_tensor * mm_b = cgraph->nodes[i + 1];
                if (mm_b->src[0]->type == node->src[0]->type && mm_b->src[1] == node->src[1] &&
                        ggml_get_src_scale(mm_b, 0) == nullptr &&
                        ggml_cuda_mul_mat_f16_pair(*cuda_ctx, node->src[0], mm_b->src[0], node->src[1], node, mm_b)) {
                    return 1;
                }
            }
        }
    }

    if (scaled_mm) {
        return 0;
    }

    if (node->op == GGML_OP_MUL_MAT) {
        const int skip_down = ggml_cuda_try_hc_down_scale_silu_sm60(*cuda_ctx, cgraph, i);
        if (skip_down > 0) {
            return skip_down;
        }
        const int skip = ggml_cuda_try_hc_up_pre_q8_1(*cuda_ctx, cgraph, i);
        if (skip > 0) {
            return skip;
        }
        const int skip_shexp = ggml_cuda_try_shexp_tail_fused(*cuda_ctx, cgraph, i);
        if (skip_shexp > 0) {
            return skip_shexp;
        }
        // Fused F32 MoE router GEMV (M=256, N=1..8) + softmax top-k MoE on NV130.
        if (i + 1 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_SOFT_MAX &&
                cgraph->nodes[i + 1]->src[0] == node && node->src[0]->ne[1] == 256 &&
                node->src[1]->ne[1] >= 1 && node->src[1]->ne[1] <= 8) {
            ggml_cuda_topk_moe_args args;
            if (ggml_cuda_topk_moe_fusion(cgraph, i + 1, args) &&
                    !args.delayed_softmax && !args.sigmoid && !args.sqrt_softplus &&
                    !args.prob_bias && args.n_groups == 0) {
                std::vector<ggml_op> ops = { GGML_OP_MUL_MAT, GGML_OP_SOFT_MAX, GGML_OP_RESHAPE,
                                             GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS };
                int out_nodes[2];
                out_nodes[0] = i + 4; // VIEW (ids)
                ggml_tensor * ids = cgraph->nodes[out_nodes[0]];
                const ggml_tensor * denom = nullptr;
                const ggml_tensor * scale = nullptr;
                if (args.norm) {
                    ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, args.norm_bias ? GGML_OP_SCALE : GGML_OP_CLAMP,
                                            GGML_OP_DIV, GGML_OP_RESHAPE });
                    denom = cgraph->nodes[i + ops.size() - 3];
                }
                if (args.scale) {
                    ops.insert(ops.end(), { GGML_OP_SCALE });
                    scale = cgraph->nodes[i + ops.size() - 1];
                }
                ggml_tensor * weights = cgraph->nodes[i + ops.size() - 1];
                out_nodes[1] = i + ops.size() - 1;
                if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                        ggml_cuda_should_use_topk_moe(cgraph->nodes[i + 1], node, weights, ids) &&
                        ggml_cuda_launch_f32_router_topk_moe_sm60(*cuda_ctx, node->src[0], node->src[1], weights, ids, denom, scale, cgraph, i + (int) ops.size())) {
                    return (int) ops.size() - 1;
                }
            }
        }
        // Sibling Q8_0 multi-projection fusion on NV130: 2 or 3 adjacent MUL_MAT(Q8_0, x) sharing src[1].
        if (nv_opt_q() && nv_is_130(ggml_cuda_info().devices[cuda_ctx->device].cc) &&
                !scaled_mm && node->src[0]->type == GGML_TYPE_Q8_0 && node->src[1]->type == GGML_TYPE_F32) {
            if (i + 2 < cgraph->n_nodes) {
                const ggml_op ops3[] = { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT };
                const int out3[] = { i, i + 1, i + 2 };
                if (ggml_can_fuse_subgraph(cgraph, i, 3, ops3, out3, 3) &&
                        ggml_cuda_check_fusion_memory_ranges(cgraph, i, 3, out3, 3) &&
                        ggml_cuda_mul_mat_q8_multi(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2])) {
                    return 2;
                }
            }
            if (i + 1 < cgraph->n_nodes) {
                const ggml_op ops2[] = { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT };
                const int out2[] = { i, i + 1 };
                if (ggml_can_fuse_subgraph(cgraph, i, 2, ops2, out2, 2) &&
                        ggml_cuda_check_fusion_memory_ranges(cgraph, i, 2, out2, 2) &&
                        ggml_cuda_mul_mat_q8_multi(*cuda_ctx, node, cgraph->nodes[i + 1], nullptr)) {
                    return 1;
                }
            }
        }
    }

    // mul_mat + add
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (!ggml_can_fuse(cgraph, i, { op, bias_op })) {
            continue;
        }

        ggml_tensor * mm_node   = cgraph->nodes[i];
        ggml_tensor * bias_node = cgraph->nodes[i + 1];

        ggml_tensor * bias_tensor = nullptr;
        if (bias_op == GGML_OP_ADD) {
            if (bias_node->src[0] == mm_node) {
                bias_tensor = bias_node->src[1];
            } else if (bias_node->src[1] == mm_node) {
                bias_tensor = bias_node->src[0];
            } else {
                continue;
            }
        } else {
            if (bias_node->src[0] != mm_node) {
                continue;
            }
            bias_tensor = bias_node->src[1];
        }

        const ggml_tensor * src0 = mm_node->src[0];
        const ggml_tensor * src1 = mm_node->src[1];
        const ggml_tensor * ids  = mm_node->src[2];

        if (bias_op == GGML_OP_ADD_ID && bias_node->src[2] != ids) {
            continue;
        }

        if (bias_op == GGML_OP_ADD && !ggml_are_same_shape(bias_node->src[0], bias_node->src[1])) {
            continue;
        }

        ggml_cuda_mm_fusion_args_host fusion_data{};
        fusion_data.x_bias = bias_tensor;

        if (ggml_cuda_should_fuse_mul_mat_vec_f(mm_node)) {
            ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }

        if (ggml_cuda_should_fuse_mul_mat_vec_q(mm_node)) {
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 4]);
        return 4;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], nullptr);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_NORM, GGML_OP_MUL, GGML_OP_ADD }, {})) {
        ggml_cuda_op_norm(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_NORM, GGML_OP_MUL }, {})) {
        ggml_cuda_op_norm(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (node->op == GGML_OP_ADD && i + 2 < cgraph->n_nodes &&
        ggml_can_fuse_subgraph(cgraph, i + 1, { GGML_OP_RMS_NORM, GGML_OP_MUL }, { i + 2 })) {
        if (ggml_cuda_try_add_rms_norm_fused_pack(*cuda_ctx, cgraph, i)) {
            return 2;
        }
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD }, {})) {
        ggml_cuda_op_rms_norm_fused_add(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (node->op == GGML_OP_GET_ROWS) {
        const int skip = ggml_cuda_try_kpool_repool_fused(*cuda_ctx, cgraph, i);
        if (skip > 0) {
            return skip;
        }
    }

    if (node->op == GGML_OP_CONT) {
        const int skip = ggml_cuda_try_cont_unary_mul_fused_q8_1(*cuda_ctx, cgraph, i);
        if (skip > 0) {
            return skip;
        }
    }

    if (node->op == GGML_OP_RMS_NORM && i + 3 < cgraph->n_nodes) {
        const int skip = ggml_cuda_try_gdn_norm_gated_pack(*cuda_ctx, cgraph, i);
        if (skip > 0) {
            return skip;
        }
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {})) {
        if (!ggml_cuda_try_rms_norm_fused_fp4_pack(*cuda_ctx, cgraph, i) &&
            !ggml_cuda_try_rms_norm_fused_q8_1(*cuda_ctx, cgraph, i)) {
            ggml_cuda_op_rms_norm_fused(*cuda_ctx, node, cgraph->nodes[i + 1]);
        }
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_SCALE }, {})) {
        ggml_cuda_op_rms_norm_scale_fused(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_ADD, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, /*bias_add_node=*/ nullptr, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SILU }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SIGMOID }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SOFTPLUS })) {
        if (!ggml_cuda_try_unary_mul_fused_fp4_pack(*cuda_ctx, cgraph, i) &&
            !ggml_cuda_try_unary_mul_fused_q8_1(*cuda_ctx, cgraph, i)) {
            ggml_cuda_op_unary_mul(*cuda_ctx, node, cgraph->nodes[i + 1]);
        }
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_SQR }, { GGML_UNARY_OP_RELU })) {
        ggml_cuda_op_relu_sqr(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (node->op == GGML_OP_SCALE || node->op == GGML_OP_UNARY || node->op == GGML_OP_DSV4_HC_POST) {
        const int skip = ggml_cuda_try_hc_post_rms_norm_mul_q8_1(*cuda_ctx, cgraph, i);
        if (skip > 0) {
            return skip;
        }
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { GGML_UNARY_OP_SIGMOID })) {
        ggml_cuda_op_dsv4_hc_post(*cuda_ctx, cgraph->nodes[i + 3], node, cgraph->nodes[i + 2]);
        return 3;
    }

    if (node->op == GGML_OP_SCALE) {
        const int skip = ggml_cuda_try_scale_silu_fused_q8_1(*cuda_ctx, cgraph, i);
        if (skip > 0) {
            return skip;
        }
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { GGML_UNARY_OP_SIGMOID })) {
        ggml_cuda_op_dsv4_hc_post(*cuda_ctx, cgraph->nodes[i + 2], nullptr, cgraph->nodes[i + 1]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE }, { GGML_UNARY_OP_TANH })) {
        ggml_cuda_op_softcap(*cuda_ctx, cgraph->nodes[i + 2], node);
        return 2;
    }

    return 0;
}

void ggml_cuda_fusion_add_alloc_deps(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    auto add_alloc_deps = [&](size_t start, size_t last_node) {

        for (size_t i = start; i < last_node; ++i) {
            params->add_alloc_dep(params->user_data, cgraph->nodes[i], cgraph->nodes[last_node]);

            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                if (cgraph->nodes[i]->src[j]) {
                    params->add_alloc_dep(params->user_data, cgraph->nodes[i]->src[j], cgraph->nodes[last_node]);
                }
            }
        }
    };

    ggml_cuda_set_device(cuda_ctx->device);
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_cuda_gather_ssm_conv_state(cgraph, i, params);
        ggml_cuda_gather_gdn_prologue(cgraph, i, params);
        ggml_cuda_gather_gdn_conv_prologue(cgraph, i, params);
    }
    for (int i = 0; i + 5 < cgraph->n_nodes; ++i) {
        if (cgraph->nodes[i]->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }
        for (int j = i + 3; j + 2 < cgraph->n_nodes; ++j) {
            if (cgraph->nodes[j]->op == GGML_OP_MUL_MAT_ID && cgraph->nodes[j + 1]->op == GGML_OP_MUL_MAT_ID) {
                break;
            }
            if (cgraph->nodes[j]->op != GGML_OP_MUL_MAT || !ggml_cuda_match_shared_expert(cgraph, i, j)) {
                continue;
            }
            // Group both outputs before allocation so the shared result cannot alias intervening nodes.
            std::rotate(cgraph->nodes + i + 3, cgraph->nodes + j, cgraph->nodes + j + 3);
            ggml_tensor * up = cgraph->nodes[i + 2]->src[1];
            params->add_alloc_dep(params->user_data, up->src[1], cgraph->nodes[i + 5]);
            params->add_alloc_dep(params->user_data, up->src[2], cgraph->nodes[i + 5]);
            i += 5;
            break;
        }
    }
    if (nv_is_130(ggml_cuda_info().devices[cuda_ctx->device].cc) && (nv_opt_q() || nv_opt_fp4())) {
        static const bool opt_fp4_gather = nv_env_enabled("NV_OPT_FP4_GATHER");
        auto scale_ok = [](const ggml_tensor * s) {
            return s == nullptr || (s->type == GGML_TYPE_F32 && ggml_is_contiguous(s) && ggml_nelements(s) == 1);
        };
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            ggml_tensor * mm0 = cgraph->nodes[i];
            if (mm0->op != GGML_OP_MUL_MAT || mm0->type != GGML_TYPE_F32 ||
                    mm0->src[1]->type != GGML_TYPE_F32 ||
                    mm0->src[0]->ne[1] < 1024 || (mm0->src[0]->ne[0] % 128) != 0 ||
                    mm0->src[0]->ne[2] != 1 || mm0->src[0]->ne[3] != 1 ||
                    mm0->src[1]->ne[2] != 1 || mm0->src[1]->ne[3] != 1 ||
                    (i + 2 < cgraph->n_nodes && cgraph->nodes[i + 2]->op == GGML_OP_GLU &&
                     (cgraph->nodes[i + 2]->src[0] == mm0 || cgraph->nodes[i + 2]->src[1] == mm0))) {
                continue;
            }
            const ggml_type wt = mm0->src[0]->type;
            const bool is_q8  = (wt == GGML_TYPE_Q8_0) && nv_opt_q() && ggml_get_src_scale(mm0, 0) == nullptr;
            const bool is_f48 = (wt == GGML_TYPE_NVFP4 || wt == GGML_TYPE_F8_E4M3) && nv_opt_fp4() && opt_fp4_gather &&
                                scale_ok(ggml_get_src_scale(mm0, 0));
            if (!is_q8 && !is_f48) {
                continue;
            }
            const ggml_tensor * x_root = ggml_cuda_view_root(mm0->src[1]);
            int n_gathered = 1;
            const int max_k = std::min(i + 64, cgraph->n_nodes);
            for (int k = i + 1; k < max_k && n_gathered < 3; ++k) {
                ggml_tensor * cand = cgraph->nodes[k];
                if (cand->op != GGML_OP_MUL_MAT || cand->type != GGML_TYPE_F32 ||
                        cand->src[0]->type != wt || cand->src[1] != mm0->src[1] ||
                        cand->src[0]->ne[0] != mm0->src[0]->ne[0] ||
                        cand->src[0]->ne[2] != 1 || cand->src[0]->ne[3] != 1) {
                    continue;
                }
                const ggml_tensor * scale_b = ggml_get_src_scale(cand, 0);
                if (is_q8 ? (scale_b != nullptr) : !scale_ok(scale_b)) {
                    continue;
                }
                if ((k + 1 < cgraph->n_nodes && cgraph->nodes[k + 1]->op == GGML_OP_GLU &&
                        (cgraph->nodes[k + 1]->src[0] == cand || cgraph->nodes[k + 1]->src[1] == cand)) ||
                    (k + 2 < cgraph->n_nodes && cgraph->nodes[k + 2]->op == GGML_OP_GLU &&
                        (cgraph->nodes[k + 2]->src[0] == cand || cgraph->nodes[k + 2]->src[1] == cand))) {
                    continue;
                }
                const int dest = i + n_gathered;
                const ggml_tensor * w_root = ggml_cuda_view_root(cand->src[0]);
                bool safe = true;
                for (int m = dest; m < k && safe; ++m) {
                    const ggml_tensor * t = cgraph->nodes[m];
                    if (t == cand->src[0] || t == w_root || t == x_root || ggml_cuda_view_root(t) == x_root ||
                            (scale_b != nullptr && t == scale_b)) {
                        safe = false;
                        break;
                    }
                    for (int s = 0; s < GGML_MAX_SRC; ++s) {
                        if (cand->src[s] != nullptr && t == cand->src[s]) {
                            safe = false;
                            break;
                        }
                    }
                    if (!safe) break;
                    if ((t->op == GGML_OP_CPY || t->op == GGML_OP_SET_ROWS) &&
                            (ggml_cuda_view_root(t->src[1]) == x_root || ggml_cuda_view_root(t->view_src) == x_root ||
                             ggml_cuda_view_root(t->src[1]) == w_root || ggml_cuda_view_root(t->view_src) == w_root)) {
                        safe = false;
                        break;
                    }
                }
                if (safe) {
                    std::rotate(cgraph->nodes + dest, cgraph->nodes + k, cgraph->nodes + k + 1);
                    ++n_gathered;
                }
            }
            if (n_gathered > 1) {
                add_alloc_deps(i, i + n_gathered - 1);
                i += n_gathered - 1;
            }
        }
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        // Keep the inputs of the fused gate/up/GLU MMQ/FP4/q-hfma2 kernel alive until the GLU so that they cannot alias its output.
        if (i + 2 < cgraph->n_nodes && cgraph->nodes[i + 2]->op == GGML_OP_GLU) {
            ggml_tensor * glu  = cgraph->nodes[i + 2];
            ggml_tensor * gate = glu->src[0];
            ggml_tensor * up   = glu->src[1];
            const bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) || (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);
            const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
            const bool fp4_nv130 = nv_is_130(cc) &&
                (up->src[0]->type == GGML_TYPE_NVFP4 || up->src[0]->type == GGML_TYPE_MXFP4 ||
                 up->src[0]->type == GGML_TYPE_FQ4_256);
            const bool q_hfma2_nv130 = nv_is_130(cc) &&
                ggml_cuda_is_q_hfma2_type(up->src[0]->type);
            if (ok && (fp4_nv130 || q_hfma2_nv130 || ggml_cuda_mul_mat_q_fusion_matches(up, gate, glu, cuda_ctx->device))) {
                add_alloc_deps(i, i + 2);
                i += 2;
                continue;
            }
        }
        // Sibling NVFP4 GDN pair: MUL_MAT(a), [RESHAPE], MUL_MAT(b).
        if (i + 2 < cgraph->n_nodes &&
                nv_is_130(ggml_cuda_info().devices[cuda_ctx->device].cc) &&
                cgraph->nodes[i]->op == GGML_OP_MUL_MAT && cgraph->nodes[i]->src[0]->type == GGML_TYPE_NVFP4 &&
                cgraph->nodes[i + 1]->op == GGML_OP_RESHAPE &&
                cgraph->nodes[i + 2]->op == GGML_OP_MUL_MAT && cgraph->nodes[i + 2]->src[0]->type == GGML_TYPE_NVFP4 &&
                cgraph->nodes[i]->src[1] == cgraph->nodes[i + 2]->src[1]) {
            add_alloc_deps(i, i + 2);
            i += 2;
            continue;
        }
        if (i + 1 < cgraph->n_nodes &&
                nv_is_130(ggml_cuda_info().devices[cuda_ctx->device].cc) &&
                cgraph->nodes[i]->op == GGML_OP_MUL_MAT && cgraph->nodes[i]->src[0]->type == GGML_TYPE_NVFP4 &&
                cgraph->nodes[i + 1]->op == GGML_OP_MUL_MAT && cgraph->nodes[i + 1]->src[0]->type == GGML_TYPE_NVFP4 &&
                cgraph->nodes[i]->src[1] == cgraph->nodes[i + 1]->src[1]) {
            add_alloc_deps(i, i + 1);
            i += 1;
            continue;
        }
        // Sibling small-M F16 pair: MUL_MAT(a), [RESHAPE], MUL_MAT(b) (e.g. GDN ssm_beta + ssm_alpha).
        if (i + 2 < cgraph->n_nodes &&
                nv_is_130(ggml_cuda_info().devices[cuda_ctx->device].cc) &&
                cgraph->nodes[i]->op == GGML_OP_MUL_MAT && cgraph->nodes[i]->src[0]->type == GGML_TYPE_F16 &&
                cgraph->nodes[i + 1]->op == GGML_OP_RESHAPE &&
                cgraph->nodes[i + 2]->op == GGML_OP_MUL_MAT && cgraph->nodes[i + 2]->src[0]->type == GGML_TYPE_F16 &&
                cgraph->nodes[i]->src[1] == cgraph->nodes[i + 2]->src[1]) {
            add_alloc_deps(i, i + 2);
            i += 2;
            continue;
        }
        if (i + 1 < cgraph->n_nodes &&
                nv_is_130(ggml_cuda_info().devices[cuda_ctx->device].cc) &&
                cgraph->nodes[i]->op == GGML_OP_MUL_MAT && cgraph->nodes[i]->src[0]->type == GGML_TYPE_F16 &&
                cgraph->nodes[i + 1]->op == GGML_OP_MUL_MAT && cgraph->nodes[i + 1]->src[0]->type == GGML_TYPE_F16 &&
                cgraph->nodes[i]->src[1] == cgraph->nodes[i + 1]->src[1]) {
            add_alloc_deps(i, i + 1);
            i += 1;
            continue;
        }

        if (i + 2 < cgraph->n_nodes &&
                cgraph->nodes[i]->op == GGML_OP_UNARY && ggml_get_unary_op(cgraph->nodes[i]) == GGML_UNARY_OP_SIGMOID &&
                cgraph->nodes[i]->ne[0] == 1 &&
                cgraph->nodes[i + 1]->op == GGML_OP_MUL &&
                cgraph->nodes[i + 2]->op == GGML_OP_ADD) {
            add_alloc_deps(i, i + 2);
            i += 2;
            continue;
        }
        if (i + 1 < cgraph->n_nodes &&
                cgraph->nodes[i]->op == GGML_OP_MUL &&
                (cgraph->nodes[i]->src[0]->ne[0] == 1 || cgraph->nodes[i]->src[1]->ne[0] == 1) &&
                cgraph->nodes[i + 1]->op == GGML_OP_ADD) {
            add_alloc_deps(i, i + 1);
            i += 1;
            continue;
        }

        // Cluster alpha-gate (ADD->SOFTPLUS->MUL) and beta (SIGMOID) prep ops right before GATED_DELTA_NET
        // by hoisting an intervening independent beta MUL_MAT earlier, and add alloc deps through GDN.
        if (cgraph->nodes[i]->op == GGML_OP_GATED_DELTA_NET) {
            ggml_tensor * gdn = cgraph->nodes[i];
            auto unwrap_v = [](ggml_tensor * t) -> ggml_tensor * {
                return (t && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW)) ? t->src[0] : t;
            };
            ggml_tensor * g_mul = unwrap_v(gdn->src[3]);
            ggml_tensor * b_sig = unwrap_v(gdn->src[4]);
            if (g_mul && g_mul->op == GGML_OP_MUL && b_sig && b_sig->op == GGML_OP_UNARY &&
                    ggml_get_unary_op(b_sig) == GGML_UNARY_OP_SIGMOID) {
                ggml_tensor * g_sp = (g_mul->src[0]->op == GGML_OP_UNARY && ggml_get_unary_op(g_mul->src[0]) == GGML_UNARY_OP_SOFTPLUS)
                    ? g_mul->src[0]
                    : ((g_mul->src[1]->op == GGML_OP_UNARY && ggml_get_unary_op(g_mul->src[1]) == GGML_UNARY_OP_SOFTPLUS) ? g_mul->src[1] : nullptr);
                ggml_tensor * g_add = (g_sp && g_sp->src[0]->op == GGML_OP_ADD) ? g_sp->src[0] : nullptr;
                if (g_add) {
                    int idx_add = -1, idx_sp = -1, idx_mul = -1, idx_sig = -1;
                    const int lo = std::max(0, i - 24);
                    for (int k = lo; k < i; ++k) {
                        if (cgraph->nodes[k] == g_add) idx_add = k;
                        else if (cgraph->nodes[k] == g_sp)  idx_sp  = k;
                        else if (cgraph->nodes[k] == g_mul) idx_mul = k;
                        else if (cgraph->nodes[k] == b_sig) idx_sig = k;
                    }
                    if (idx_add >= 0 && idx_sp >= 0 && idx_mul >= 0 && idx_sig >= 0) {
                        int first_idx = std::min(idx_add, idx_sig);
                        int extra_mm = -1;
                        bool can_cluster = true;
                        for (int k = first_idx; k < i; ++k) {
                            ggml_tensor * n = cgraph->nodes[k];
                            if (ggml_cuda_is_view_or_noop(n) || k == idx_add || k == idx_sp || k == idx_mul || k == idx_sig) {
                                continue;
                            }
                            if (n->op == GGML_OP_MUL_MAT && extra_mm < 0 && k > idx_add && k < idx_sig) {
                                extra_mm = k;
                            } else {
                                can_cluster = false;
                                break;
                            }
                        }
                        if (can_cluster) {
                            ggml_tensor * a0 = g_add->src[0];
                            ggml_tensor * a1 = g_add->src[1];
                            ggml_tensor * b0 = b_sig->src[0];
                            if (a0) params->add_alloc_dep(params->user_data, a0, gdn);
                            if (a1) params->add_alloc_dep(params->user_data, a1, gdn);
                            if (b0) params->add_alloc_dep(params->user_data, b0, gdn);
                        }
                    }
                }
            }
        }

        // Pack C Phase 1A: [SCALE ->] [SIGMOID -> SCALE ->] DSV4_HC_POST -> RMS_NORM -> MUL.
        // Keep activation inputs alive through MUL so mul_node cannot alias them.
        if (cgraph->nodes[i]->op == GGML_OP_DSV4_HC_POST && i + 2 < cgraph->n_nodes &&
                cgraph->nodes[i + 1]->op == GGML_OP_RMS_NORM && cgraph->nodes[i + 2]->op == GGML_OP_MUL &&
                cgraph->nodes[i]->src[3] == nullptr && cgraph->nodes[i + 1]->src[0] == cgraph->nodes[i]) {
            ggml_tensor * post = cgraph->nodes[i];
            ggml_tensor * mul  = cgraph->nodes[i + 2];
            ggml_tensor * pin  = post->src[2];
            if (pin && pin->op == GGML_OP_SCALE && pin->src[0] &&
                    pin->src[0]->op == GGML_OP_UNARY && ggml_get_unary_op(pin->src[0]) == GGML_UNARY_OP_SIGMOID) {
                pin = pin->src[0]->src[0];
                if (pin && pin->op == GGML_OP_SCALE && pin->src[0]) {
                    pin = pin->src[0];
                }
            }
            if (post->src[0]) params->add_alloc_dep(params->user_data, post->src[0], mul);
            if (post->src[1]) params->add_alloc_dep(params->user_data, post->src[1], mul);
            if (pin)          params->add_alloc_dep(params->user_data, pin, mul);
            params->add_alloc_dep(params->user_data, post, mul);
        }

        // GDN norm_gated: RMS_NORM -> MUL(ssm_norm) -> [0..3 VIEW/RESHAPE] -> UNARY(SILU|SIGMOID) -> MUL.
        if (cgraph->nodes[i]->op == GGML_OP_RMS_NORM && i + 3 < cgraph->n_nodes &&
                cgraph->nodes[i + 1]->op == GGML_OP_MUL &&
                cgraph->nodes[i]->ne[0] == 128) {
            int nv = 0;
            while (nv < 3 && i + 2 + nv < cgraph->n_nodes &&
                   (cgraph->nodes[i + 2 + nv]->op == GGML_OP_VIEW ||
                    cgraph->nodes[i + 2 + nv]->op == GGML_OP_RESHAPE)) {
                ++nv;
            }
            if (i + 3 + nv < cgraph->n_nodes &&
                    cgraph->nodes[i + 2 + nv]->op == GGML_OP_UNARY &&
                    cgraph->nodes[i + 3 + nv]->op == GGML_OP_MUL) {
                add_alloc_deps(i, i + 3 + nv);
            }
        }

        // Pack C Phase 1C (NV130): MUL_MAT(w_down[_inject] Q8_0/F16, xn) -> SCALE -> [VIEWs] -> SILU(lo).
        if (cgraph->nodes[i]->op == GGML_OP_MUL_MAT &&
                (cgraph->nodes[i]->src[0]->type == GGML_TYPE_Q8_0 || cgraph->nodes[i]->src[0]->type == GGML_TYPE_F16) &&
                cgraph->nodes[i]->src[0]->ne[0] >= 4096 && cgraph->nodes[i]->src[0]->ne[1] <= 512 &&
                ((cgraph->nodes[i]->src[1]->ne[1] >= 1 && cgraph->nodes[i]->src[1]->ne[1] <= 4) ||
                 (cgraph->nodes[i]->src[1]->ne[1] >= 256 && cgraph->nodes[i]->src[1]->ne[1] <= 65535)) &&
                i + 2 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_SCALE &&
                cgraph->nodes[i + 1]->src[0] == cgraph->nodes[i]) {
            const int max_walk = std::min(i + 5, cgraph->n_nodes);
            for (int k = i + 2; k < max_walk; ++k) {
                const ggml_tensor * cand = cgraph->nodes[k];
                if (cand->op == GGML_OP_VIEW && cand->view_src == cgraph->nodes[i + 1]) {
                    continue;
                }
                if (cand->op == GGML_OP_UNARY && ggml_get_unary_op(cand) == GGML_UNARY_OP_SILU) {
                    if (cgraph->nodes[i]->src[1]) {
                        params->add_alloc_dep(params->user_data, cgraph->nodes[i]->src[1], const_cast<ggml_tensor *>(cand));
                    }
                    params->add_alloc_dep(params->user_data, cgraph->nodes[i + 1], const_cast<ggml_tensor *>(cand));
                    if (cgraph->nodes[i]->src[0]->type == GGML_TYPE_F16 && k + 2 < cgraph->n_nodes &&
                            cgraph->nodes[k + 1]->op == GGML_OP_MUL_MAT &&
                            cgraph->nodes[k + 1]->src[0]->type == GGML_TYPE_F16 &&
                            cgraph->nodes[k + 1]->src[0]->ne[0] == cgraph->nodes[i]->src[0]->ne[0] &&
                            cgraph->nodes[k + 1]->src[0]->ne[1] <= 8 &&
                            cgraph->nodes[k + 1]->src[1] == cgraph->nodes[i]->src[1] &&
                            cgraph->nodes[k + 2]->op == GGML_OP_SCALE &&
                            cgraph->nodes[k + 2]->src[0] == cgraph->nodes[k + 1]) {
                        ggml_tensor * inj_s = cgraph->nodes[k + 2];
                        if (cgraph->nodes[i]->src[1]) {
                            params->add_alloc_dep(params->user_data, cgraph->nodes[i]->src[1], inj_s);
                        }
                        params->add_alloc_dep(params->user_data, cgraph->nodes[i + 1], inj_s);
                        params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(cand), inj_s);
                    }
                }
                break;
            }
        }

        // Pack C Phase 1B: MUL_MAT(w_up, lo) -> [RESHAPE/VIEW...] -> DSV4_HC_PRE.
        if (cgraph->nodes[i]->op == GGML_OP_MUL_MAT &&
                ((cgraph->nodes[i]->src[0]->type == GGML_TYPE_Q8_0 && cgraph->nodes[i]->src[0]->ne[0] == 256) ||
                 (cgraph->nodes[i]->src[0]->type == GGML_TYPE_F16  && cgraph->nodes[i]->src[0]->ne[0] == 320)) &&
                ((cgraph->nodes[i]->src[1]->ne[1] >= 1 && cgraph->nodes[i]->src[1]->ne[1] <= 4) ||
                 (cgraph->nodes[i]->src[1]->ne[1] >= 256 && cgraph->nodes[i]->src[1]->ne[1] <= 65535))) {
            const int max_look = std::min(i + 5, cgraph->n_nodes - 1);
            for (int k = i + 1; k <= max_look; ++k) {
                const ggml_op op = cgraph->nodes[k]->op;
                if (op == GGML_OP_DSV4_HC_PRE) {
                    ggml_tensor * pre = cgraph->nodes[k];
                    if (cgraph->nodes[i]->src[1]) {
                        params->add_alloc_dep(params->user_data, cgraph->nodes[i]->src[1], pre);
                    }
                    break;
                }
                if (op != GGML_OP_RESHAPE && op != GGML_OP_VIEW && op != GGML_OP_NONE) {
                    break;
                }
            }
        }

        ggml_cuda_moe_weighted_reduction_match match;
        if (ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.experts), match.dst);
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.weights), match.dst);
            if (match.expert_scale != nullptr) {
                params->add_alloc_dep(
                    params->user_data, const_cast<ggml_tensor *>(match.expert_scale), match.dst);
            }
            i += match.node_count - 1;
        }

        if (cgraph->nodes[i]->op == GGML_OP_UNARY || cgraph->nodes[i]->op == GGML_OP_SOFT_MAX ||
                cgraph->nodes[i]->op == GGML_OP_ARGSORT) {
            ggml_cuda_topk_moe_args args;
            const bool              can_fuse = ggml_cuda_topk_moe_fusion(cgraph, i, args);
            std::vector<ggml_op>    ops;
            ops.reserve(13);  // max ops; avoids gcc -Wstringop-overflow false positive

            const ggml_tensor * node = cgraph->nodes[i];

            if (can_fuse) {
                const ggml_tensor * logits  = node->src[0];
                ggml_tensor *       weights = nullptr;
                ggml_tensor *       ids     = nullptr;

                if (!args.delayed_softmax) {
                    int out_nodes[2];  // nodes which can't be elided

                    if (args.sigmoid) {
                        ops.insert(ops.end(), { GGML_OP_UNARY });
                    } else if (args.sqrt_softplus) {
                        ops.insert(ops.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
                    } else {
                        ops.insert(ops.end(), { GGML_OP_SOFT_MAX });
                    }
                    const int i_probs = i + (int) ops.size() - 1;  // last node of the gating activation

                    if (args.prob_bias) {
                        ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW,
                                                GGML_OP_GET_ROWS });
                        out_nodes[0] = i_probs + 4;
                    } else {
                        ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
                        out_nodes[0] = i_probs + 3;
                    }
                    ids = cgraph->nodes[out_nodes[0]];

                    if (args.norm) {
                        ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS,
                                                args.norm_bias ? GGML_OP_SCALE : GGML_OP_CLAMP, GGML_OP_DIV,
                                                GGML_OP_RESHAPE });
                    }
                    if (args.scale) {
                        ops.insert(ops.end(), { GGML_OP_SCALE });
                    }

                    weights      = cgraph->nodes[i + ops.size() - 1];
                    out_nodes[1] = i + ops.size() - 1;

                    if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                            ggml_cuda_should_use_topk_moe(node, logits, weights, ids)) {

                        add_alloc_deps(i, i + ops.size());
                        i += ops.size() - 1;
                    }
                }
            }
        }
    }
}
