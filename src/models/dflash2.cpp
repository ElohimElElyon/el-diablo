#include "models.h"

#include "llama-context.h"

#include <cstdlib>
#include <cstring>

extern "C" size_t ggml_backend_meta_dev_n_devs_pub(ggml_backend_dev_t dev);
extern "C" struct ggml_backend_meta_split_state ggml_backend_meta_tensor_split_state_pub(const struct ggml_tensor * tensor);

namespace {

struct llm_graph_input_df2_shard_offs : public llm_graph_input_i {
    std::vector<float> offs;
    ggml_tensor * t_offs = nullptr;
    llm_graph_input_df2_shard_offs(std::vector<float> offs) : offs(std::move(offs)) {}
    void set_input(const llama_ubatch *) override {
        if (t_offs) {
            ggml_backend_tensor_set(t_offs, offs.data(), 0, offs.size() * sizeof(float));
        }
    }
    bool can_reuse(const llm_graph_params &) override { return true; }
};

} // namespace

#include "llama-impl.h"

void llama_model_dflash::load_tensors_dflash2() {
    LLAMA_LOAD_LOCALS;

    const int64_t rank = hparams.dflash_selector_rank;
    if (rank <= 0 || hparams.dflash_block_size <= 0 || hparams.dflash_selector_top_k <= 0 ||
            hparams.dflash_conv_kernel_size <= 0 || hparams.dflash_conv_group_size <= 0) {
        throw std::runtime_error("DFlash2 model is missing conv/selector metadata");
    }
    if (n_embd < hparams.dflash_selector_top_k * (hparams.dflash_selector_top_k + 1)) {
        throw std::runtime_error("DFlash2 hidden size is too small for the selector lattice");
    }

    dflash_selector_prev   = create_tensor(tn(LLM_TENSOR_DFLASH_SELECTOR_PREV,   "weight"), { rank, n_vocab }, 0);
    dflash_selector_next   = create_tensor(tn(LLM_TENSOR_DFLASH_SELECTOR_NEXT,   "weight"), { rank, n_vocab }, 0);
    dflash_selector_hidden = create_tensor(tn(LLM_TENSOR_DFLASH_SELECTOR_HIDDEN, "weight"), { n_embd, rank }, 0);

    load_tensors_dflash2_conv();

    LLAMA_LOG_INFO("%s: DFlash2 conv kernel = %u, group = %u, selector rank = %u, top-k = %u\n", __func__,
            hparams.dflash_conv_kernel_size, hparams.dflash_conv_group_size,
            hparams.dflash_selector_rank, hparams.dflash_selector_top_k);
}

void llama_model_dflash::load_tensors_dflash2_conv() {
    LLAMA_LOAD_LOCALS;

    const bool conv_meta = hparams.dflash_conv_kernel_size > 0 && hparams.dflash_conv_group_size > 0;
    if (!conv_meta) {
        return;
    }
    if (n_embd % hparams.dflash_conv_group_size != 0) {
        throw std::runtime_error("DFlash hidden size must be divisible by conv_group_size");
    }

    const int64_t kernel = hparams.dflash_conv_kernel_size;
    const int64_t groups = n_embd / hparams.dflash_conv_group_size;
    const int64_t projected = 2 * kernel * groups;

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        layer.dflash_attn_conv_base = create_tensor(tn(LLM_TENSOR_DFLASH_ATTN_CONV_BASE, i), { n_embd, kernel, 2 }, 0);
        layer.dflash_attn_conv_proj = create_tensor(tn(LLM_TENSOR_DFLASH_ATTN_CONV_PROJ, "weight", i), { n_embd, projected }, 0);
        layer.dflash_ffn_conv_base  = create_tensor(tn(LLM_TENSOR_DFLASH_FFN_CONV_BASE, i), { n_embd, kernel, 2 }, 0);
        layer.dflash_ffn_conv_proj  = create_tensor(tn(LLM_TENSOR_DFLASH_FFN_CONV_PROJ,  "weight", i), { n_embd, projected }, 0);
    }
}

ggml_tensor * llama_model_dflash::build_dflash2_conv(
        llm_graph_context & g,
        ggml_tensor * hidden,
        ggml_tensor * dynamic,
        ggml_tensor * base,
        int side) {
    const auto & hparams = g.hparams;
    const int64_t hidden_size = hidden->ne[0];
    const int64_t n_tokens    = hidden->ne[1];
    const int64_t n_blocks    = g.ubatch.n_seqs_unq;
    const int64_t kernel_size = hparams.dflash_conv_kernel_size;
    const int64_t group_size  = hparams.dflash_conv_group_size;
    const int64_t n_groups    = hidden_size / group_size;

    GGML_ASSERT(n_blocks > 0 && n_tokens % n_blocks == 0);
    GGML_ASSERT(dynamic && base && side >= 0 && side < 2);

    const int64_t block_size = n_tokens / n_blocks;
    ggml_context * ctx0 = g.ctx0;
    // ggml_cont copies even when the tensor is already contiguous
    if (!ggml_is_contiguous(hidden) || hidden->ne[1] != n_tokens) {
        hidden = ggml_cont_2d(ctx0, hidden, hidden_size, n_tokens);
    }
    if (!ggml_is_contiguous(dynamic) || dynamic->ne[1] != n_tokens) {
        dynamic = ggml_cont_2d(ctx0, dynamic, dynamic->ne[0], n_tokens);
    }
    ggml_tensor * blocks = ggml_reshape_3d(ctx0, hidden, hidden_size, block_size, n_blocks);
    ggml_tensor * coeffs = ggml_reshape_4d(ctx0, dynamic, n_groups, kernel_size, 2, n_tokens);
    ggml_tensor * coeffs_side = ggml_view_3d(ctx0, coeffs, n_groups, kernel_size, n_tokens,
            coeffs->nb[1], coeffs->nb[3], side * coeffs->nb[2]);

    ggml_tensor * coeff_all = ggml_cont(ctx0, coeffs_side);
    coeff_all = ggml_reshape_4d(ctx0, coeff_all, 1, n_groups, kernel_size, n_tokens);
    coeff_all = ggml_repeat_4d(ctx0, coeff_all, group_size, n_groups, kernel_size, n_tokens);

    ggml_tensor * base_side = ggml_reshape_4d(ctx0,
            ggml_view_1d(ctx0, base, hidden_size * kernel_size, side * base->nb[2]),
            group_size, n_groups, kernel_size, 1);

    ggml_tensor * weight_all = ggml_add(ctx0, coeff_all, base_side);

    // taps at or past block_size only read the left padding and add nothing
    const int64_t n_taps = std::min(kernel_size, block_size);

    ggml_tensor * result = nullptr;
    for (int64_t tap = 0; tap < n_taps; ++tap) {
        ggml_tensor * values = blocks;
        if (tap > 0) {
            ggml_tensor * previous = ggml_view_3d(ctx0, blocks, hidden_size, block_size - tap, n_blocks,
                    blocks->nb[1], blocks->nb[2], 0);
            values = ggml_pad_ext(ctx0, previous, 0, 0, tap, 0, 0, 0, 0, 0);
        }
        values = ggml_reshape_2d(ctx0, values, hidden_size, n_tokens);

        ggml_tensor * weight = ggml_reshape_2d(ctx0,
                ggml_cont(ctx0, ggml_view_4d(ctx0, weight_all, group_size, n_groups, 1, n_tokens,
                        weight_all->nb[1], weight_all->nb[2], weight_all->nb[3], tap * weight_all->nb[2])),
                hidden_size, n_tokens);

        ggml_tensor * term = ggml_mul(ctx0, weight, values);
        result = result ? ggml_add(ctx0, result, term) : term;
    }
    return result;
}

// DFlash2 selector: top-k candidates per block position plus the pairwise
// transition scores, packed into the nextn output slot for the CPU-side walk.
static void build_dflash2_selector(llm_graph_context & g, const llama_model & model, ggml_tensor * tokens, bool skip_anchor = false) {
    ggml_context * ctx0 = g.ctx0;
    auto         & res  = g.res;

    const auto & hparams = g.hparams;
    const int64_t n_tokens = g.n_tokens;
    const int64_t n_embd   = g.n_embd;

    const int64_t top_k    = hparams.dflash_selector_top_k;
    const int64_t rank     = hparams.dflash_selector_rank;
    const int64_t n_blocks = g.ubatch.n_seqs_unq;
    GGML_ASSERT(n_blocks > 0 && n_tokens % n_blocks == 0);
    const int64_t n_lg_rows = skip_anchor ? (n_tokens - 1) : n_tokens;
    GGML_ASSERT(res->t_logits->ne[1] == n_lg_rows);
    if (!tokens) {
        return;
    }

    const int64_t tokens_per_block = n_tokens / n_blocks;
    const int64_t block_size = std::min<int64_t>(tokens_per_block, hparams.dflash_block_size);
    const int64_t row_used   = top_k + top_k * top_k;

    ggml_tensor * candidates = nullptr;
    ggml_tensor * unary      = nullptr;

    static const bool opt_df2_shard_topk = []() {
        const char * v = std::getenv("NV_OPT_DF2_SHARD_TOPK");
        return v == nullptr || std::strcmp(v, "0") != 0;
    }();
    bool use_sharded_topk = false;
    ggml_backend_t meta_be = nullptr;
    std::vector<float> shard_offs_f32;
    int64_t n_active_shards = 0;
    if (opt_df2_shard_topk &&
            model.output == nullptr && !model.dev_output_is_meta() &&
            g.cparams.ctx_other != nullptr &&
            llama_get_model(g.cparams.ctx_other)->dev_output_is_meta() &&
            g.sched != nullptr && ggml_backend_sched_get_n_backends(g.sched) > 0 &&
            !model.d2t &&
            res->t_logits->ne[0] == (int64_t) model.vocab.n_tokens() &&
            n_lg_rows <= 16 &&
            (hparams.f_logit_scale == 0.0f || hparams.f_logit_scale == 1.0f) &&
            (hparams.f_final_logit_softcapping <= 0.0f || hparams.dflash_softcap_post) &&
            g.samplers.empty()) {
        const auto * m_tgt = llama_get_model(g.cparams.ctx_other);
        const int n_be = ggml_backend_sched_get_n_backends(g.sched);
        for (int bi = 0; bi < n_be; ++bi) {
            ggml_backend_t be = ggml_backend_sched_get_backend(g.sched, bi);
            if (ggml_backend_get_device(be) == m_tgt->dev_output()) {
                meta_be = be;
                break;
            }
        }
        const ggml_tensor * lm_w = m_tgt->output ? m_tgt->output : m_tgt->tok_embd;
        if (meta_be != nullptr && lm_w != nullptr) {
            const auto ss = ggml_backend_meta_tensor_split_state_pub(lm_w);
            if (ss.axis == GGML_BACKEND_SPLIT_AXIS_1 && ss.n_segments == 1 && ss.nr[0] == 1) {
                const size_t n_devs = ggml_backend_meta_dev_n_devs_pub(m_tgt->dev_output());
                int64_t off = 0;
                for (size_t j = 0; j < n_devs; ++j) {
                    if (ss.ne[j] > 0) {
                        for (int64_t k = 0; k < top_k; ++k) {
                            shard_offs_f32.push_back((float) off);
                        }
                        off += ss.ne[j];
                        n_active_shards++;
                    }
                }
                if (n_active_shards >= 2 && off == res->t_logits->ne[0]) {
                    use_sharded_topk = true;
                }
            }
        }
    }

    if (use_sharded_topk) {
        ggml_backend_t b0 = ggml_backend_sched_get_backend(g.sched, 0);
        auto inp_offs = std::make_unique<llm_graph_input_df2_shard_offs>(shard_offs_f32);
        const int64_t k_eff = top_k * n_active_shards;
        ggml_tensor * t_offs = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, k_eff);
        ggml_set_input(t_offs);
        ggml_backend_sched_set_tensor_backend(g.sched, t_offs, b0);
        inp_offs->t_offs = t_offs;
        res->add_input(std::move(inp_offs));

        const int64_t n_vocab = res->t_logits->ne[0];
        ggml_tensor * lg_3d    = ggml_reshape_3d(ctx0, res->t_logits, 1, n_vocab, n_lg_rows);
        ggml_tensor * tk_s     = ggml_top_k(ctx0, res->t_logits, k_eff);
        ggml_tensor * val_s    = ggml_get_rows(ctx0, lg_3d, tk_s);
        ggml_tensor * tk_f32_s = ggml_cast(ctx0, tk_s, GGML_TYPE_F32);
        ggml_tensor * val_2d_s = ggml_reshape_2d(ctx0, val_s, k_eff, n_lg_rows);
        ggml_tensor * packed_s = ggml_concat(ctx0, tk_f32_s, val_2d_s, 1);
        ggml_backend_sched_set_tensor_backend(g.sched, lg_3d,    meta_be);
        ggml_backend_sched_set_tensor_backend(g.sched, tk_s,     meta_be);
        ggml_backend_sched_set_tensor_backend(g.sched, val_s,    meta_be);
        ggml_backend_sched_set_tensor_backend(g.sched, tk_f32_s, meta_be);
        ggml_backend_sched_set_tensor_backend(g.sched, val_2d_s, meta_be);
        ggml_backend_sched_set_tensor_backend(g.sched, packed_s, meta_be);

        // Single Meta->b0 gather for both top-k indices and values (avoids 2 separate host-staged bounces).
        ggml_tensor * packed_g = ggml_dup(ctx0, packed_s);
        ggml_backend_sched_set_tensor_backend(g.sched, packed_g, b0);

        ggml_tensor * tk_g_f32 = ggml_view_2d(ctx0, packed_g, k_eff, n_lg_rows, packed_g->nb[1], 0);
        ggml_tensor * val_2d   = ggml_view_2d(ctx0, packed_g, k_eff, n_lg_rows, packed_g->nb[1], n_lg_rows * packed_g->nb[1]);
        ggml_tensor * best_idx = ggml_top_k(ctx0, val_2d, top_k);
        ggml_tensor * tk_abs   = ggml_cast(ctx0, ggml_add(ctx0, tk_g_f32, t_offs), GGML_TYPE_I32);
        candidates = ggml_reshape_2d(ctx0,
                ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, tk_abs, 1, k_eff, n_lg_rows), best_idx),
                top_k, n_lg_rows);
        unary = ggml_reshape_2d(ctx0,
                ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, val_2d, 1, k_eff, n_lg_rows), best_idx),
                top_k, n_lg_rows);
        if (skip_anchor) {
            ggml_tensor * z_f32  = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, top_k, 1), 0.0f);
            ggml_tensor * z_cand = ggml_cast(ctx0, z_f32, GGML_TYPE_I32);
            ggml_tensor * z_unar = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, top_k, 1), 0.0f);
            ggml_backend_sched_set_tensor_backend(g.sched, z_f32,  b0);
            ggml_backend_sched_set_tensor_backend(g.sched, z_cand, b0);
            ggml_backend_sched_set_tensor_backend(g.sched, z_unar, b0);
            candidates = ggml_concat(ctx0, z_cand, candidates, 1);
            unary      = ggml_concat(ctx0, z_unar, unary,      1);
        }
    } else {
        candidates  = ggml_top_k(ctx0, res->t_logits, top_k);
        ggml_tensor * logits_rows = ggml_reshape_3d(ctx0, res->t_logits, 1, res->t_logits->ne[0], n_lg_rows);
        unary       = ggml_reshape_2d(ctx0,
                ggml_get_rows(ctx0, logits_rows, candidates), top_k, n_lg_rows);
    }
    ggml_tensor * gate        = g.build_lora_mm(model.dflash_selector_hidden, res->t_embd);

    // Everything below indexes [.., tokens_per_block, n_blocks]: the block
    // position varies fastest, sequences are the outer dimension.
    ggml_tensor * cand_blk  = ggml_reshape_3d(ctx0, candidates, top_k, tokens_per_block, n_blocks);
    ggml_tensor * unary_blk = ggml_reshape_3d(ctx0, unary,      top_k, tokens_per_block, n_blocks);
    ggml_tensor * gate_blk  = ggml_reshape_3d(ctx0, gate,       rank,  tokens_per_block, n_blocks);

    // a position's score reads only the candidate sets at pos-1 and pos, so a run
    // of positions has no internal dependency and scores in one batched matmul
    auto score_run = [&](int64_t beg_pos, int64_t n_pos, ggml_tensor * pred_ids) {
        ggml_tensor * cand_run = ggml_cont(ctx0, ggml_view_3d(ctx0, cand_blk, top_k, n_pos, n_blocks,
                    cand_blk->nb[1], cand_blk->nb[2], beg_pos * cand_blk->nb[1]));
        ggml_tensor * unary_run = ggml_cont(ctx0, ggml_view_3d(ctx0, unary_blk, top_k, n_pos, n_blocks,
                    unary_blk->nb[1], unary_blk->nb[2], beg_pos * unary_blk->nb[1]));
        ggml_tensor * gate_run = ggml_cont(ctx0, ggml_view_3d(ctx0, gate_blk, rank, n_pos, n_blocks,
                    gate_blk->nb[1], gate_blk->nb[2], beg_pos * gate_blk->nb[1]));

        const int64_t n_pred = pred_ids->ne[0] / (n_pos * n_blocks);

        ggml_tensor * successor = ggml_reshape_4d(ctx0,
                ggml_get_rows(ctx0, model.dflash_selector_next, ggml_reshape_1d(ctx0, cand_run, top_k * n_pos * n_blocks)),
                rank, top_k, n_pos, n_blocks);
        ggml_tensor * predecessor = ggml_reshape_4d(ctx0,
                ggml_get_rows(ctx0, model.dflash_selector_prev, pred_ids),
                rank, n_pred, n_pos, n_blocks);

        ggml_tensor * gate_bcast = ggml_reshape_4d(ctx0, gate_run, rank, 1, n_pos, n_blocks);
        ggml_tensor * cond  = ggml_mul(ctx0, predecessor, ggml_repeat(ctx0, gate_bcast, predecessor));
        ggml_tensor * score = ggml_mul_mat(ctx0, successor, cond);
        if (n_pred == 1) {
            score = ggml_repeat_4d(ctx0, score, top_k, top_k, n_pos, n_blocks);
        }
        ggml_tensor * unary_bcast = ggml_reshape_4d(ctx0, unary_run, top_k, 1, n_pos, n_blocks);
        score = ggml_add(ctx0, score, ggml_repeat(ctx0, unary_bcast, score));
        if (hparams.dflash_softcap_post && hparams.f_final_logit_softcapping > 0.0f) {
            const float cap = hparams.f_final_logit_softcapping;
            score = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, score, 1.0f / cap)), cap);
        }

        ggml_tensor * row = ggml_concat(ctx0,
                ggml_cast(ctx0, cand_run, GGML_TYPE_F32),
                ggml_reshape_3d(ctx0, score, top_k * top_k, n_pos, n_blocks), 0);
        return ggml_pad(ctx0, row, n_embd - row_used, 0, 0, 0);
    };

    ggml_tensor * packed = ggml_fill(ctx0,
            ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_embd, 1, n_blocks), 0.0f);

    if (block_size > 1) {
        // Position 1 alone: its predecessor is the anchor token, one id per
        // sequence rather than a candidate set.
        ggml_tensor * anchor_ids = ggml_cont_1d(ctx0,
                ggml_view_2d(ctx0, tokens, 1, n_blocks, tokens_per_block * tokens->nb[0], 0), n_blocks);
        packed = ggml_concat(ctx0, packed, score_run(1, 1, anchor_ids), 1);
    }
    if (block_size > 2) {
        ggml_tensor * prev_ids = ggml_reshape_1d(ctx0,
                ggml_cont(ctx0, ggml_view_3d(ctx0, cand_blk, top_k, block_size - 2, n_blocks,
                        cand_blk->nb[1], cand_blk->nb[2], cand_blk->nb[1])),
                top_k * (block_size - 2) * n_blocks);
        packed = ggml_concat(ctx0, packed, score_run(2, block_size - 2, prev_ids), 1);
    }

    packed = ggml_reshape_2d(ctx0, packed, n_embd, block_size * n_blocks);
    g.cb(packed, "dflash2_lattice", -1);
    res->t_h_nextn = packed;
    ggml_build_forward_expand(g.gf, packed);
}

llama_model_dflash::graph_dflash2::graph_dflash2(const llm_graph_params & params) : graph_base(params) {
    ASSERT_EMBD_OR_TOKEN(ubatch);
    if (ubatch.embd || ubatch.embd_row) {
        build_inject();
        return;
    }

    ggml_tensor * inp_tokens = build_inp_tokens();
    ggml_tensor * cur        = build_layers(inp_tokens);

    // single block: the anchor row (pos 0) logits are never used, so skip it in lm_head
    const bool skip_anchor = ubatch.n_seqs_unq == 1 && n_tokens > 1 && cur->ne[1] == n_tokens;
    if (skip_anchor) {
        cur = ggml_view_2d(ctx0, cur, cur->ne[0], n_tokens - 1, cur->nb[1], cur->nb[1]);
    }
    build_logits(cur);
    const bool skip_anchor_sharded = skip_anchor &&
        res->t_logits->buffer == nullptr &&
        model.output == nullptr && !model.dev_output_is_meta() &&
        cparams.ctx_other != nullptr && llama_get_model(cparams.ctx_other)->dev_output_is_meta() &&
        !model.d2t && res->t_logits->ne[0] == (int64_t) model.vocab.n_tokens() &&
        res->t_logits->ne[1] <= 16 &&
        (hparams.f_logit_scale == 0.0f || hparams.f_logit_scale == 1.0f) &&
        (hparams.f_final_logit_softcapping <= 0.0f || hparams.dflash_softcap_post) &&
        samplers.empty() &&
        []() { const char * v = std::getenv("NV_OPT_DF2_SHARD_TOPK"); return v == nullptr || std::strcmp(v, "0") != 0; }();
    if (skip_anchor && !skip_anchor_sharded) {
        ggml_tensor * lg   = res->t_logits;
        ggml_tensor * zero = ggml_scale(ctx0, ggml_view_2d(ctx0, lg, lg->ne[0], 1, lg->nb[1], 0), 0.0f);
        lg = ggml_concat(ctx0, zero, lg, 1);
        cb(lg, "result_output", -1);
        res->t_logits = lg;
    }

    build_dflash2_selector(*this, model, inp_tokens, skip_anchor_sharded);
}
