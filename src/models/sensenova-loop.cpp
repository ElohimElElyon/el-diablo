#include "models.h"
#include "llama-memory-recurrent.h"

int llama_model_sensenova_loop::layer_phys(int il) const {
    const int loop_len = (int) (loop_end - loop_start);
    const int unrolled_end = (int) (loop_start + loop_count * (uint32_t) loop_len);
    if (il >= (int) loop_start && il < unrolled_end) {
        return (int) loop_start + (il - (int) loop_start) % loop_len;
    }
    return il;
}

void llama_model_sensenova_loop::load_arch_hparams(llama_model_loader & ml) {
    llama_model_qwen35::load_arch_hparams(ml);

    ml.get_key(LLM_KV_LOOP_START, loop_start);
    ml.get_key(LLM_KV_LOOP_END,   loop_end);
    ml.get_key(LLM_KV_LOOP_COUNT, loop_count);

    ml.get_key(LLM_KV_HYPER_CONNECTION_START,               hc_start);
    ml.get_key(LLM_KV_HYPER_CONNECTION_END,                 hc_end);
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,               hparams.dsv4_hc_mult);
    ml.get_key(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS, hparams.dsv4_hc_sinkhorn_iters);
    ml.get_key(LLM_KV_HYPER_CONNECTION_FIXED_IDENTITY,      hc_fixed_id,  false);
    ml.get_key(LLM_KV_HYPER_CONNECTION_PRE_SCALE,           hc_pre_scale, false);

    if (loop_count < 1 || loop_start >= loop_end ||
        loop_start + loop_count * (loop_end - loop_start) > hparams.n_layer() ||
        hc_start != loop_start || hc_end != loop_end ||
        hparams.dsv4_hc_mult != 2 || hc_fixed_id || hparams.dsv4_hc_sinkhorn_iters == 0) {
        throw std::runtime_error("sensenova_loop: unsupported loop or hyper_connection configuration");
    }

    type = LLM_TYPE_9B;
}

void llama_model_sensenova_loop::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const auto nf = nextn_flags(ml);
    const int trunk_flags = nf.trunk;
    const int mtp_flags   = nf.mtp;

    tok_embd    = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,  "weight"), { n_embd, n_vocab }, 0);
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), { n_embd },          0);

    if (has_lm_head()) {
        output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), { n_embd, n_vocab }, TENSOR_NOT_REQUIRED);
        if (output == NULL) {
            output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_DUPLICATED);
        }
    }

    cls_out   = create_tensor(tn(LLM_TENSOR_CLS_OUT, "weight"), { n_embd, hparams.n_embd_out() }, TENSOR_NOT_REQUIRED);
    cls_out_b = create_tensor(tn(LLM_TENSOR_CLS_OUT, "bias"),   { hparams.n_embd_out() },         TENSOR_NOT_REQUIRED);

    auto load_block_trunk = [&](int il, int flags) {
        auto & layer = layers[il];

        const int64_t head_k_dim = hparams.ssm_d_state;
        const int64_t head_v_dim = hparams.ssm_d_state;
        const int64_t n_k_heads  = hparams.ssm_n_group;
        const int64_t n_v_heads  = hparams.ssm_dt_rank;
        const int64_t key_dim    = head_k_dim * n_k_heads;
        const int64_t value_dim  = head_v_dim * n_v_heads;
        const int64_t conv_dim   = key_dim * 2 + value_dim;

        layer.attn_norm      = create_tensor(tn(LLM_TENSOR_ATTN_NORM,      "weight", il), { n_embd }, flags);
        layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", il), { n_embd }, flags);

        if (!hparams.is_recr(il)) {
            create_tensor_qkv(layer, il, n_embd, n_embd_head_k * n_head * 2, n_embd_k_gqa, n_embd_v_gqa, flags);
            layer.wo          = create_tensor(tn(LLM_TENSOR_ATTN_OUT,    "weight", il), { n_embd_head_k * n_head, n_embd }, flags);
            layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", il), { n_embd_head_k }, flags);
            layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", il), { n_embd_head_k }, flags);
        } else {
            const int separate_flags = flags & TENSOR_SKIP ? flags | TENSOR_NOT_REQUIRED : flags;
            layer.wqkv_z = create_tensor(tn(LLM_TENSOR_ATTN_QKV_GATE, "weight", il), { n_embd, key_dim * 2 + value_dim * 2 }, flags | TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
            if (!layer.wqkv_z) {
                layer.wqkv      = create_tensor(tn(LLM_TENSOR_ATTN_QKV,  "weight", il), { n_embd, key_dim * 2 + value_dim }, separate_flags);
                layer.wqkv_gate = create_tensor(tn(LLM_TENSOR_ATTN_GATE, "weight", il), { n_embd, value_dim }, separate_flags);
            }
            layer.ssm_conv1d = create_tensor(tn(LLM_TENSOR_SSM_CONV1D,   "weight", il), { hparams.ssm_d_conv, conv_dim }, flags);
            layer.ssm_dt     = create_tensor(tn(LLM_TENSOR_SSM_DT,       "bias",   il), { hparams.ssm_dt_rank }, flags);
            layer.ssm_a      = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN,           il), { hparams.ssm_dt_rank }, flags);
            layer.ssm_beta_alpha_cat = create_tensor(tn(LLM_TENSOR_SSM_BETA_ALPHA_CAT, "weight", il), { n_embd, n_v_heads * 2 }, flags | TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
            if (!layer.ssm_beta_alpha_cat) {
                layer.ssm_beta  = create_tensor(tn(LLM_TENSOR_SSM_BETA,  "weight", il), { n_embd, n_v_heads }, separate_flags);
                layer.ssm_alpha = create_tensor(tn(LLM_TENSOR_SSM_ALPHA, "weight", il), { n_embd, n_v_heads }, separate_flags);
            }
            layer.ssm_norm = create_tensor(tn(LLM_TENSOR_SSM_NORM, "weight", il), { head_v_dim }, flags);
            layer.ssm_out  = create_tensor(tn(LLM_TENSOR_SSM_OUT,  "weight", il), { value_dim, n_embd }, flags);
        }

        if (il >= (int) hc_start && il < (int) hc_end) {
            const int64_t hc = hparams.dsv4_hc_mult;
            const int64_t hc_mix_dim = (2 + hc) * hc;
            layer.hc_attn_fn   = create_tensor(tn(LLM_TENSOR_HC_ATTN_FN, "weight", il), { hc * n_embd, hc_mix_dim }, flags);
            layer.hc_attn_base = create_tensor(tn(LLM_TENSOR_HC_ATTN_FN, "bias",   il), { hc_mix_dim },              flags);
            layer.hc_ffn_fn    = create_tensor(tn(LLM_TENSOR_HC_FFN_FN,  "weight", il), { hc * n_embd, hc_mix_dim }, flags);
            layer.hc_ffn_base  = create_tensor(tn(LLM_TENSOR_HC_FFN_FN,  "bias",   il), { hc_mix_dim },              flags);
        }

        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", il), { n_embd, n_ff }, flags);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", il), { n_ff, n_embd }, flags);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", il), { n_embd, n_ff }, flags);
    };

    auto load_block_mtp = [&](int il) {
        auto & layer = layers[il];

        layer.attn_norm      = create_tensor(tn(LLM_TENSOR_ATTN_NORM,      "weight", il), { n_embd }, mtp_flags);
        layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", il), { n_embd }, mtp_flags);

        create_tensor_qkv(layer, il, n_embd, n_embd_head_k * n_head * 2, n_embd_k_gqa, n_embd_v_gqa, mtp_flags);
        layer.wo          = create_tensor(tn(LLM_TENSOR_ATTN_OUT,    "weight", il), { n_embd_head_k * n_head, n_embd }, mtp_flags);
        layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", il), { n_embd_head_k }, mtp_flags);
        layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", il), { n_embd_head_k }, mtp_flags);

        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", il), { n_embd, n_ff }, mtp_flags);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", il), { n_ff, n_embd }, mtp_flags);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", il), { n_embd, n_ff }, mtp_flags);

        layer.nextn.eh_proj          = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,          "weight", il), { 2 * n_embd, n_embd }, mtp_flags);
        layer.nextn.enorm            = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,            "weight", il), { n_embd },              mtp_flags);
        layer.nextn.hnorm            = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,            "weight", il), { n_embd },              mtp_flags);
        layer.nextn.embed_tokens     = create_tensor(tn(LLM_TENSOR_NEXTN_EMBED_TOKENS,     "weight", il), { n_embd, n_vocab },     mtp_flags | TENSOR_NOT_REQUIRED);
        layer.nextn.shared_head_head = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_HEAD, "weight", il), { n_embd, n_vocab },     mtp_flags | TENSOR_NOT_REQUIRED);
        layer.nextn.shared_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_NORM, "weight", il), { n_embd },              mtp_flags | TENSOR_NOT_REQUIRED);
    };

    for (int i = 0; i < n_layer; ++i) {
        const int p = layer_phys(i);
        if (p == i) {
            load_block_trunk(i, trunk_flags);
        } else {
            // Pass 2 shares physical weights while keeping its own KV/recurrent state index i.
            layers[i] = layers[p];
        }
    }
    for (int i = n_layer; i < n_layer_all; ++i) {
        load_block_mtp(i);
    }
}

std::unique_ptr<llm_graph_context> llama_model_sensenova_loop::build_arch_graph(const llm_graph_params & params) const {
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        return std::make_unique<llama_model_qwen35::graph_mtp>(params);
    }
    return std::make_unique<graph>(params);
}

llama_model_sensenova_loop::graph::graph(const llm_graph_params & params) :
    llama_model_qwen35::graph(params, no_build{}) {
    const auto & loop_model = static_cast<const llama_model_sensenova_loop &>(this->model);
    const int64_t n_embd_head = hparams.n_embd_head_v();
    const int64_t hc = hparams.dsv4_hc_mult;
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());
    GGML_ASSERT(hc == 2);

    ggml_tensor * inpL = build_inp_embd(model.tok_embd);
    cb(inpL, "model.input_embed", -1);

    auto * inp = build_inp_mem_hybrid();
    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    auto mhc_route = [&](ggml_tensor * residual, ggml_tensor * hc_fn, ggml_tensor * hc_bias, int phys_il,
                         ggml_tensor *& out_post, ggml_tensor *& out_comb_t) -> ggml_tensor * {
        ggml_tensor * flat      = ggml_reshape_2d(ctx0, ggml_cont(ctx0, residual), hc * n_embd, n_tokens);
        ggml_tensor * flat_norm = ggml_rms_norm(ctx0, flat, 1e-6f);
        ggml_tensor * logits    = ggml_add(ctx0, build_lora_mm(hc_fn, flat_norm), hc_bias);

        ggml_tensor * pre = ggml_sigmoid(ctx0, ggml_view_2d(ctx0, logits, hc, n_tokens, logits->nb[1], 0));
        out_post = ggml_scale(ctx0, ggml_sigmoid(ctx0, ggml_view_2d(ctx0, logits, hc, n_tokens, logits->nb[1], hc * sizeof(float))), 2.0f);

        if (cparams.fused_dsv4_hc_comb) {
            ggml_tensor * comb = ggml_dsv4_hc_comb(ctx0, logits, nullptr, nullptr, 0.0f, (int32_t) hparams.dsv4_hc_sinkhorn_iters);
            res->add_fused_node({ LLM_FUSED_OP_DSV4_HC_COMB, comb, phys_il });
            out_comb_t = ggml_cont(ctx0, ggml_permute(ctx0, comb, 1, 0, 2, 3));
        } else {
            ggml_tensor * m = ggml_reshape_3d(ctx0, ggml_view_2d(ctx0, logits, hc * hc, n_tokens, logits->nb[1], 2 * hc * sizeof(float)), hc, hc, n_tokens);
            m = ggml_soft_max(ctx0, m);
            for (uint32_t it = 0; it < hparams.dsv4_hc_sinkhorn_iters; ++it) {
                if (it > 0) {
                    ggml_tensor * rsum = ggml_cont(ctx0, ggml_permute(ctx0, m, 1, 0, 2, 3));
                    rsum = ggml_permute(ctx0, ggml_sum_rows(ctx0, rsum), 1, 0, 2, 3);
                    m = ggml_div(ctx0, m, rsum);
                }
                ggml_tensor * csum = ggml_sum_rows(ctx0, m);
                m = ggml_div(ctx0, m, csum);
            }
            out_comb_t = ggml_cont(ctx0, ggml_permute(ctx0, m, 1, 0, 2, 3));
        }

        if (cparams.fused_dsv4_hc_pre) {
            ggml_tensor * branch = ggml_dsv4_hc_pre(ctx0, residual, pre);
            res->add_fused_node({ LLM_FUSED_OP_DSV4_HC_PRE, branch, phys_il });
            if (loop_model.hc_pre_scale != 1.0f) {
                branch = ggml_scale(ctx0, branch, loop_model.hc_pre_scale);
            }
            return branch;
        }
        ggml_tensor * s0 = ggml_mul(ctx0, ggml_view_2d(ctx0, residual, n_embd, n_tokens, residual->nb[2], 0),
                                          ggml_view_2d(ctx0, pre, 1, n_tokens, pre->nb[1], 0));
        ggml_tensor * s1 = ggml_mul(ctx0, ggml_view_2d(ctx0, residual, n_embd, n_tokens, residual->nb[2], residual->nb[1]),
                                          ggml_view_2d(ctx0, pre, 1, n_tokens, pre->nb[1], sizeof(float)));
        ggml_tensor * branch = ggml_add(ctx0, s0, s1);
        if (loop_model.hc_pre_scale != 1.0f) {
            branch = ggml_scale(ctx0, branch, loop_model.hc_pre_scale);
        }
        return branch;
    };

    auto mhc_merge = [&](ggml_tensor * branch_out, ggml_tensor * residual, ggml_tensor * post, ggml_tensor * comb_t, int phys_il) -> ggml_tensor * {
        if (cparams.fused_dsv4_hc_post) {
            ggml_tensor * out = ggml_dsv4_hc_post(ctx0, branch_out, residual, post, comb_t);
            res->add_fused_node({ LLM_FUSED_OP_DSV4_HC_POST, out, phys_il });
            return out;
        }
        ggml_tensor * r_t  = ggml_cont(ctx0, ggml_permute(ctx0, residual, 1, 0, 2, 3));
        ggml_tensor * mix  = ggml_mul_mat(ctx0, comb_t, r_t);
        ggml_tensor * term = ggml_mul(ctx0, ggml_reshape_3d(ctx0, branch_out, n_embd, 1, n_tokens),
                                            ggml_reshape_3d(ctx0, post, 1, hc, n_tokens));
        return ggml_add(ctx0, mix, term);
    };

    ggml_tensor * mhc_res = nullptr;
    ggml_tensor * cur     = nullptr;
    const bool extract_final_inp = (size_t) n_layer < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[n_layer];

    for (int il = 0; il < n_layer; ++il) {
        const int phys_il = loop_model.layer_phys(il);
        const bool in_mhc = phys_il >= (int) loop_model.hc_start && phys_il < (int) loop_model.hc_end;

        if (!in_mhc) {
            res->t_layer_inp[il] = inpL;
            ggml_tensor * inpSA = inpL;

            cur = build_norm(inpL, model.layers[il].attn_norm, nullptr, LLM_NORM_RMS, il);
            cb(cur, "attn_norm", il);
            ggml_build_forward_expand(gf, cur);

            if (hparams.is_recr(il)) {
                cur = build_layer_attn_linear(inp->get_recr(), cur, il);
            } else {
                cur = build_layer_attn(inp->get_attn(), cur, inp_pos, nullptr, il);
            }

            if (il == n_layer - 1 && crop_before_nextn(inp_out_ids) && !extract_final_inp) {
                cur   = ggml_get_rows(ctx0, cur,   inp_out_ids);
                inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
            }

            cur = ggml_add(ctx0, cur, inpSA);
            cb(cur, "attn_residual", il);

            ggml_tensor * ffn_residual = cur;
            ggml_tensor * attn_post_norm = build_norm(cur, model.layers[il].attn_post_norm, nullptr, LLM_NORM_RMS, il);
            cb(attn_post_norm, "attn_post_norm", il);

            cur = build_layer_ffn(attn_post_norm, il);
            cb(cur, "ffn_out", il);

            cur = ggml_add(ctx0, cur, ffn_residual);
            cb(cur, "post_ffn", il);

            cur = build_cvec(cur, il);
            cb(cur, "l_out", il);
            inpL = cur;
        } else {
            if (phys_il == (int) loop_model.hc_start) {
                res->t_layer_inp[il] = inpL;
                ggml_tensor * inp_f32 = inpL->type == GGML_TYPE_F32 ? inpL : ggml_cast(ctx0, inpL, GGML_TYPE_F32);
                ggml_tensor * inp3    = ggml_reshape_3d(ctx0, inp_f32, n_embd, 1, n_tokens);
                mhc_res = ggml_repeat(ctx0, inp3, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_embd, hc, n_tokens));
            } else {
                res->t_layer_inp[il] = ggml_view_2d(ctx0, mhc_res, n_embd, n_tokens, mhc_res->nb[2], 0);
            }

            ggml_tensor * post_a = nullptr;
            ggml_tensor * comb_a = nullptr;
            ggml_tensor * branch = mhc_route(mhc_res, model.layers[il].hc_attn_fn, model.layers[il].hc_attn_base, phys_il, post_a, comb_a);

            cur = build_norm(branch, model.layers[il].attn_norm, nullptr, LLM_NORM_RMS, il);
            cb(cur, "attn_norm", il);
            ggml_build_forward_expand(gf, cur);

            if (hparams.is_recr(il)) {
                cur = build_layer_attn_linear(inp->get_recr(), cur, il);
            } else {
                cur = build_layer_attn(inp->get_attn(), cur, inp_pos, nullptr, il);
            }
            mhc_res = mhc_merge(cur, mhc_res, post_a, comb_a, phys_il);

            ggml_tensor * post_f = nullptr;
            ggml_tensor * comb_f = nullptr;
            branch = mhc_route(mhc_res, model.layers[il].hc_ffn_fn, model.layers[il].hc_ffn_base, phys_il, post_f, comb_f);

            cur = build_norm(branch, model.layers[il].attn_post_norm, nullptr, LLM_NORM_RMS, il);
            cb(cur, "attn_post_norm", il);

            cur = build_layer_ffn(cur, il);
            cb(cur, "ffn_out", il);
            mhc_res = mhc_merge(cur, mhc_res, post_f, comb_f, phys_il);

            if (phys_il == (int) loop_model.hc_end - 1) {
                ggml_tensor * s0 = ggml_view_2d(ctx0, mhc_res, n_embd, n_tokens, mhc_res->nb[2], 0);
                ggml_tensor * s1 = ggml_view_2d(ctx0, mhc_res, n_embd, n_tokens, mhc_res->nb[2], mhc_res->nb[1]);
                cur = ggml_scale(ctx0, ggml_add(ctx0, s0, s1), 1.0f / (float) hc);
                cur = build_cvec(cur, il);
                cb(cur, "l_out", il);
                inpL    = cur;
                mhc_res = nullptr;
            }
        }
    }

    cur = build_norm(inpL, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    res->t_layer_inp[n_layer] = cur;
    if (extract_final_inp && crop_before_nextn(inp_out_ids)) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }
    cb(cur, "h_nextn", -1);
    res->t_h_nextn = cur;

    if (crop_after_nextn(inp_out_ids)) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    if (model.cls_out) {
        ggml_tensor * embd = build_lora_mm(model.cls_out, cur);
        if (model.cls_out_b) {
            embd = ggml_add(ctx0, embd, model.cls_out_b);
        }
        cb(embd, "result_embd_proj", -1);
        res->t_embd = embd;
        ggml_build_forward_expand(gf, embd);
    }

    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}
