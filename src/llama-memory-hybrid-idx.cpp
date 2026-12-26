#include "llama-memory-hybrid-idx.h"

#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-io.h"
#include "llama-model.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <iterator>
#include <stdexcept>
#include <type_traits>

//
// llama_memory_hybrid_idx
//

static bool nv_opt_kpool_fp8() {
    const char * env = getenv("NV_OPT_KPOOL_FP8");
    return env != nullptr && atoi(env) != 0;
}

static bool nv_opt_compact_kpool() {
    const char * env_g = getenv("NV_OPT");
    if (env_g && atoi(env_g) == 0) {
        return false;
    }
    const char * env_u = getenv("NV_OPT_UVA_GET_ROWS");
    if (env_u && atoi(env_u) == 0) {
        return false;
    }
    const char * env = getenv("NV_OPT_COMPACT_KPOOL");
    return env == nullptr || atoi(env) != 0;
}

static bool can_compact_kpool(
        const llama_model & model,
        bool offload,
        const llama_memory_hybrid_idx::layer_filter_cb & filter_idx) {
    if (!filter_idx || !offload || !nv_opt_compact_kpool()) {
        return false;
    }
    if (model.hparams.indexer_kpool == 0 || model.hparams.indexer_kpool_row != 2 || model.hparams.indexer_head_size == 0) {
        return false;
    }
    for (uint32_t il = 0; il < model.hparams.n_layer_all; ++il) {
        if (!model.hparams.has_kv(il) || !filter_idx(il)) {
            continue;
        }
        auto * dev = model.dev_layer(il);
        if (!dev || !ggml_backend_meta_host_buffer_type(dev)) {
            return false;
        }
    }
    return true;
}

llama_memory_hybrid_idx::llama_memory_hybrid_idx(
        const llama_model & model,
                     bool   no_alloc,
                            /* attn */
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                 uint32_t   kv_size,
                 uint32_t   n_swa,
           llama_swa_type   swa_type,
                            /* recurrent */
                ggml_type   type_r,
                ggml_type   type_s,
                 uint32_t   rs_size,
                            /* common */
                 uint32_t   n_seq_max,
                 uint32_t   n_rs_seq,
                     bool   rs_replay,
                     bool   offload,
                     bool   unified,
                            /* layer filters */
    const layer_filter_cb & filter_attn,
    const layer_filter_cb & filter_recr,
    const layer_filter_cb & filter_idx,
               const char * attn_mmap_dir,
    const layer_filter_cb & filter_attn_mmap) :
    llama_memory_hybrid(
        model,
        no_alloc,
        type_k, type_v, v_trans, kv_size, n_swa, swa_type,
        type_r, type_s, rs_size,
        n_seq_max, n_rs_seq, rs_replay, offload, unified,
        filter_attn, filter_recr, attn_mmap_dir, filter_attn_mmap),
    hparams_idx(model.hparams),
    mem_idx(filter_idx == nullptr ? nullptr : [&] {
        // MQA with a single key head of indexer_head_size, as llama_kv_cache_dsa shapes its own
        std::fill(hparams_idx.n_head_kv_arr.begin(), hparams_idx.n_head_kv_arr.end(), 1);
        // a k-pool indexer caches its per-token rows and the pooled key side by side
        // (glm5-next: key | gate | pooled, qwen4exp: key | pooled)
        hparams_idx.n_embd_head_k_full = model.hparams.indexer_head_size * (model.hparams.indexer_kpool > 0 ? model.hparams.indexer_kpool_row : 1);

        // the cached indexer keys are raw, rotation happens after pooling at read time, so a
        // K-shift must not rotate them while the stream copies in the same update still apply
        hparams_idx.rope_type = LLAMA_ROPE_TYPE_NONE;

        // fool llama_kv_cache into thinking this is a MLA cache, so it won't cache V tensors
        hparams_idx.n_embd_head_k_mla_impl = model.hparams.indexer_head_size;
        hparams_idx.n_embd_head_v_mla_impl = model.hparams.indexer_head_size;

        compact_kpool = can_compact_kpool(model, offload, filter_idx);
        if (compact_kpool) {
            LLAMA_LOG_INFO("%s: creating compact indexer KV cache, size = %u cells (pooled VRAM + raw CUDA_Host)\n", __func__, kv_size);
        } else {
            LLAMA_LOG_INFO("%s: creating indexer KV cache, size = %u cells\n", __func__, kv_size);
        }

        const ggml_type idx_type_k = (type_k == GGML_TYPE_F8_E4M3 || type_k == GGML_TYPE_NVFP4) ? GGML_TYPE_F16 : type_k;
        const ggml_type idx_type_v = (type_v == GGML_TYPE_F8_E4M3 || type_v == GGML_TYPE_NVFP4) ? GGML_TYPE_F16 : type_v;

        return new llama_kv_cache(
            model, compact_kpool ? true : no_alloc, hparams_idx, idx_type_k, idx_type_v, v_trans, offload, unified,
            kv_size, n_seq_max, n_swa, swa_type,
            nullptr, filter_idx, nullptr, nullptr, "idx_");
    }()) {
    if (compact_kpool && mem_idx) {
        const uint32_t kpool    = model.hparams.indexer_kpool;
        const uint32_t n_stream = unified ? 1 : n_seq_max;
        const int64_t  idx_dim  = model.hparams.indexer_head_size;
        const uint32_t n_pad_new = std::max<uint32_t>(2048u, n_seq_max * 64u);
        n_pool_cap = GGML_PAD((uint32_t) ((uint64_t(kv_size) / kpool) * n_stream) + n_pad_new, 64u);

        struct buft_cmp {
            bool operator()(const ggml_backend_buffer_type_t & a, const ggml_backend_buffer_type_t & b) const {
                return strcmp(ggml_backend_buft_name(a), ggml_backend_buft_name(b)) < 0;
            }
        };
        std::map<ggml_backend_buffer_type_t, ggml_context *, buft_cmp> pooled_ctxs;
        std::map<ggml_backend_buffer_type_t, ggml_context *, buft_cmp> raw_ctxs;

        auto get_ctx = [&](auto & map, ggml_backend_buffer_type_t buft) -> ggml_context * {
            auto it = map.find(buft);
            if (it != map.end()) {
                return it->second;
            }
            ggml_init_params p = {
                /*.mem_size   =*/ size_t((2u * model.hparams.n_layer_all + 4u) * ggml_tensor_overhead()),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            ggml_context * ctx = ggml_init(p);
            if (!ctx) {
                throw std::runtime_error("failed to create ggml context for compact kpool cache");
            }
            kpool_ctxs.emplace_back(ctx);
            map.emplace(buft, ctx);
            return ctx;
        };

        const ggml_type pool_type = nv_opt_kpool_fp8() ? GGML_TYPE_F8_E4M3 : GGML_TYPE_F16;
        const ggml_type raw_type  = GGML_TYPE_F16;

        for (uint32_t il : mem_idx->get_layer_ids()) {
            auto * dev = model.dev_layer(il);
            auto * p_buft = ggml_backend_dev_buffer_type(dev);
            auto * r_buft = ggml_backend_meta_host_buffer_type(dev);
            GGML_ASSERT(p_buft && r_buft);

            ggml_tensor * pk = ggml_new_tensor_2d(get_ctx(pooled_ctxs, p_buft), pool_type, idx_dim, n_pool_cap);
            ggml_format_name(pk, "cache_idx_k_l%d", il);
            kpool_pooled_k[il] = pk;

            ggml_tensor * rk = ggml_new_tensor_3d(get_ctx(raw_ctxs, r_buft), raw_type, idx_dim, kv_size, n_stream);
            ggml_format_name(rk, "cache_idx_r_l%d", il);
            kpool_raw_k[il] = rk;
        }

        if (!mem_idx->get_layer_ids().empty()) {
            auto * dev0 = model.dev_layer(mem_idx->get_layer_ids()[0]);
            auto * p_buft0 = ggml_backend_dev_buffer_type(dev0);
            ggml_context * pctx0 = get_ctx(pooled_ctxs, p_buft0);
            kpool_dev_cells = ggml_new_tensor_1d(pctx0, GGML_TYPE_I32, n_pool_cap);
            ggml_set_name(kpool_dev_cells, "idx_pool_cells");
            kpool_dev_idxs  = ggml_new_tensor_2d(pctx0, GGML_TYPE_I32, kpool, n_pool_cap);
            ggml_set_name(kpool_dev_idxs,  "idx_pool_idxs");
        }

        if (!no_alloc) {
            size_t pooled_bytes = 0;
            for (auto & [buft, ctx] : pooled_ctxs) {
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
                if (!buf) {
                    throw std::runtime_error("failed to allocate compact kpool pooled VRAM buffer");
                }
                ggml_backend_buffer_clear(buf, 0);
                pooled_bytes += ggml_backend_buffer_get_size(buf);
                kpool_pooled_bufs.emplace_back(buf);
            }
            size_t raw_bytes = 0;
            for (auto & [buft, ctx] : raw_ctxs) {
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
                if (!buf) {
                    throw std::runtime_error("failed to allocate compact kpool raw CUDA_Host buffer");
                }
                ggml_backend_buffer_clear(buf, 0);
                raw_bytes += ggml_backend_buffer_get_size(buf);
                kpool_raw_bufs.emplace_back(buf);
            }
            LLAMA_LOG_INFO("%s: compact kpool allocated: pooled = %.2f MiB (%u slots, %s) + raw = %.2f MiB (%u cells, CUDA_Host, %s), %zu layers\n",
                    __func__,
                    pooled_bytes / 1024.0 / 1024.0, n_pool_cap, ggml_type_name(pool_type),
                    raw_bytes    / 1024.0 / 1024.0, kv_size * n_stream, ggml_type_name(raw_type),
                    kpool_pooled_k.size());
        }
        mem_idx->set_state_k_ext(&kpool_raw_k);
    }
}

llama_memory_context_ptr llama_memory_hybrid_idx::init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) {
    // note: repeats llama_memory_hybrid::init_batch, as the indexer needs the attention slot infos that the base context hides
    do {
        balloc.split_reset();

        // follow the recurrent pattern for creating the ubatch splits
        std::vector<llama_ubatch> ubatches;

        while (true) {
            llama_ubatch ubatch;

            if (embd_all) {
                // if all tokens are output, split by sequence
                ubatch = balloc.split_seq(n_ubatch);
            } else {
                // Use non-sequential split when KV cache is unified (needed for hellaswag/winogrande/multiple-choice)
                const bool unified = (get_mem_attn()->get_n_stream() == 1);

                // [TAG_RECURRENT_ROLLBACK_SPLITS]
                // the trailing (1 + n_rs_seq) tokens of each seq must stay in the same ubatch
                //   so that the rollback snapshots remain valid
                const uint32_t n_rs_seq = get_mem_recr()->n_rs_seq;

                ubatch = balloc.split_equal(n_ubatch, !unified, n_rs_seq > 0 ? n_rs_seq + 1 : 0);
            }

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        // the graph reserve is too small for this batch: the context runs a memory update, which reserves again, then retries
        if (kpool_shared_update(ubatches)) {
            break;
        }

        // prepare the recurrent batches first
        if (!get_mem_recr()->prepare(ubatches)) {
            // TODO: will the recurrent cache be in an undefined context at this point?
            LLAMA_LOG_ERROR("%s: failed to prepare recurrent ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        // prepare the attention cache
        auto heads_attn = get_mem_attn()->prepare(ubatches);
        if (heads_attn.empty()) {
            LLAMA_LOG_ERROR("%s: failed to prepare attention ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        // the indexer uses the attention cache's slot layout; a separate one can drift from it
        llama_kv_cache::slot_info_vec_t heads_idx;
        if (mem_idx) {
            heads_idx = heads_attn;
        }

        return std::make_unique<llama_memory_hybrid_idx_context>(
                this, std::move(heads_attn), std::move(heads_idx), std::move(ubatches));
    } while(false);

    return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

llama_memory_context_ptr llama_memory_hybrid_idx::init_full() {
    return std::make_unique<llama_memory_hybrid_idx_context>(this);
}

llama_memory_context_ptr llama_memory_hybrid_idx::init_update(llama_context * lctx, bool optimize) {
    return std::make_unique<llama_memory_hybrid_idx_context>(this, lctx, optimize);
}

void llama_memory_hybrid_idx::clear(bool data) {
    llama_memory_hybrid::clear(data);

    if (mem_idx) {
        mem_idx->clear(data);
        if (compact_kpool) {
            if (data) {
                kpool_lay_saved.reset();
                for (auto & buf : kpool_pooled_bufs) {
                    ggml_backend_buffer_clear(buf.get(), 0);
                }
                for (auto & buf : kpool_raw_bufs) {
                    ggml_backend_buffer_clear(buf.get(), 0);
                }
            } else if (kpool_lay) {
                // Keep layout metadata across clear(false) so an immediate state_read of
                // unchanged raw host keys can reuse the intact VRAM pooled cache.
                kpool_lay_saved = std::make_unique<kpool_layout>(*kpool_lay);
                mem_idx_stale_saved = mem_idx_stale;
            }
            kpool_slots_reset();
        }
        mem_idx_stale_set(-1, 0);
    }
}

// A pooled key is only valid while the grouping that produced it holds. Grouping is sequence relative,
// so an edit at p0 leaves every pool that ends before p0 alone.
void llama_memory_hybrid_idx::mem_idx_stale_set(llama_seq_id seq_id, llama_pos p0) {
    p0 = std::max<llama_pos>(p0, 0);

    if (seq_id < 0) {
        for (auto & p : mem_idx_stale) {
            p = std::min(p, p0);
        }
        compact_slots_dirty = true;

        return;
    }

    GGML_ASSERT(seq_id < (llama_seq_id) LLAMA_MAX_SEQ);

    mem_idx_stale[seq_id] = std::min(mem_idx_stale[seq_id], p0);
    compact_slots_dirty = true;
}

// An edit at or below the first position moves pos_min, which regroups the whole sequence.
llama_pos llama_memory_hybrid_idx::mem_idx_stale_pos(llama_seq_id seq_id, llama_pos p0) const {
    if (seq_id < 0 || p0 <= mem_idx->seq_pos_min(seq_id)) {
        return 0;
    }

    return p0;
}

bool llama_memory_hybrid_idx::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    // same order as llama_memory_hybrid::seq_rm: the recurrent cache can refuse, so try it first
    if (!get_mem_recr()->seq_rm(seq_id, p0, p1)) {
        return false;
    }

    if (mem_idx) {
        const llama_pos stale = mem_idx_stale_pos(seq_id, p0);
        mem_idx->seq_rm(seq_id, p0, p1);
        mem_idx_stale_set(seq_id, stale);
    }

    return get_mem_attn()->seq_rm(seq_id, p0, p1);
}

void llama_memory_hybrid_idx::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    // only whole sequences are copied: the recurrent state ignores the range, and a shared cell holds a single pool grouping
    GGML_ASSERT(p0 <= 0 && p1 < 0 && "partial seq_cp is not supported");

    llama_memory_hybrid::seq_cp(seq_id_src, seq_id_dst, p0, p1);

    if (mem_idx) {
        mem_idx->seq_cp(seq_id_src, seq_id_dst, p0, p1);
        // a whole sequence copy gives the destination the source's pools, rep rows included: the source keeps its
        // pooled keys, the destination rebuilds its layout and re-pools into the same rows
        mem_idx_stale_set(seq_id_dst, 0);
    }
}

void llama_memory_hybrid_idx::seq_keep(llama_seq_id seq_id) {
    llama_memory_hybrid::seq_keep(seq_id);

    if (mem_idx) {
        mem_idx->seq_keep(seq_id);
        // every other sequence loses its cells, so their layouts must rebuild
        mem_idx_stale_set(-1, 0);
    }
}

void llama_memory_hybrid_idx::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    llama_memory_hybrid::seq_add(seq_id, p0, p1, shift);

    if (mem_idx) {
        // a negative shift moves the cells below p0, so they regroup as well
        const llama_pos stale = mem_idx_stale_pos(seq_id, shift < 0 ? p0 + shift : p0);
        mem_idx->seq_add(seq_id, p0, p1, shift);
        mem_idx_stale_set(seq_id, stale);
    }
}

void llama_memory_hybrid_idx::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    llama_memory_hybrid::seq_div(seq_id, p0, p1, d);

    if (mem_idx) {
        mem_idx->seq_div(seq_id, p0, p1, d);
        mem_idx_stale_set(seq_id, 0);
    }
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_hybrid_idx::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> mb = llama_memory_hybrid::memory_breakdown();

    if (compact_kpool) {
        for (const auto & buf : kpool_pooled_bufs) {
            mb[ggml_backend_buffer_get_type(buf.get())] += ggml_backend_buffer_get_size(buf.get());
        }
        for (const auto & buf : kpool_raw_bufs) {
            mb[ggml_backend_buffer_get_type(buf.get())] += ggml_backend_buffer_get_size(buf.get());
        }
    } else if (mem_idx) {
        for (const auto & buft_size : mem_idx->memory_breakdown()) {
            mb[buft_size.first] += buft_size.second;
        }
    }

    return mb;
}

void llama_memory_hybrid_idx::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    llama_memory_hybrid::state_write(io, seq_id, flags);

    // [TAG_HYBRID_IDX_STATE] the indexer section goes last, so it is a pure suffix: an old reader stops early instead of misparsing it
    if (mem_idx) {
        mem_idx->state_write(io, seq_id, flags);
    }
}

void llama_memory_hybrid_idx::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    // note: repeats llama_memory_hybrid::state_read
    // the indexer needs the attention cache's cells, and a half-failed restore must leave all three caches alike

    // [TAG_HYBRID_IDX_SINFO]
    // the indexer restore adopts the attention cache's layout instead of searching for cells of its own
    // two find_slot calls agree only while both caches see the same occupancy, which a restore cannot promise
    llama_kv_cache::slot_info_vec_t sinfos_attn;

    try {
        // the indexer cache has the SWA type of the attention cache, so both read the same partial state
        get_mem_attn()->state_read_sinfo(io, seq_id, flags, mem_idx ? &sinfos_attn : nullptr, nullptr);

        get_mem_recr()->state_read(io, seq_id, flags);

        // [TAG_HYBRID_IDX_STATE] must mirror the write order in state_write
        if (mem_idx) {
            bool k_unchanged = false;
            const bool check_reuse = compact_kpool && seq_id >= 0 && (kpool_lay || kpool_lay_saved);
            mem_idx->state_read_sinfo(io, seq_id, flags, nullptr, &sinfos_attn, check_reuse ? &k_unchanged : nullptr);
            // a restore that rewrites cells does it behind the pool layout's back
            if (!sinfos_attn.empty()) {
                if (!kpool_try_reuse_on_state_read(seq_id, k_unchanged)) {
                    mem_idx_stale_set(seq_id, 0);
                }
            } else {
                kpool_lay_saved.reset();
            }
        }

    } catch (...) {
        // a half-restored context is the one state the indexer cannot fix by itself: attention holds new cells, the indexer old ones
        // drop what was being restored from all of them, which is a state they do agree on.
        state_drop(seq_id);

        throw;
    }
}

void llama_memory_hybrid_idx::state_drop(llama_seq_id seq_id) {
    // dropped directly, not via seq_rm: the recurrent cache may refuse it and then only the other two get cleared
    if (seq_id < 0) {
        clear(true);

        return;
    }

    get_mem_attn()->state_clear(seq_id);
    get_mem_recr()->seq_rm(seq_id, -1, -1);

    if (mem_idx) {
        mem_idx->state_clear(seq_id);
        kpool_lay_saved.reset();
        mem_idx_stale_set(seq_id, 0);
    }
}

llama_kv_cache * llama_memory_hybrid_idx::get_mem_idx() const {
    return mem_idx.get();
}

//
// llama_memory_hybrid_idx_context
//

// streams in each ubatch's slot info, matching get_k/get_v's `ns`
static std::vector<uint32_t> llama_memory_hybrid_idx_ns(const llama_kv_cache::slot_info_vec_t & sinfos) {
    std::vector<uint32_t> res;
    res.reserve(sinfos.size());

    for (const auto & sinfo : sinfos) {
        res.push_back(sinfo.s1 - sinfo.s0 + 1);
    }

    return res;
}

// Which cells of a sequence make up which pool, for the whole cache.
struct llama_memory_hybrid_idx::kpool_layout {
    struct seq {
        llama_pos pos_min = 0;
        uint32_t  strm    = 0; // Stream holding this sequence's cells
        std::vector<std::pair<llama_pos, uint32_t>> cells; // Position and stream local cell pairs, sorted by position.
        std::vector<uint32_t> pools;

        // Where the pool scan stopped, so an append resumes instead of starting over.
        size_t j_next = 0;
        // Number of leading pools already assigned a compact kpool slot.
        size_t n_slots_synced = 0;
    };

    std::array<seq, LLAMA_MAX_SEQ> seqs;

    uint32_t n_pool_real = 0;

    // Compact kpool slot allocator (maps global rep cell -> slot in [0, n_pool_cap)).
    std::vector<int32_t>  rep_slot;
    std::vector<uint32_t> free_slots;
    std::vector<uint32_t> live_reps;
    std::vector<uint32_t> live_gen;
    uint32_t              slot_gen = 0;
};

// Which pools of the layout the current ubatch must re-pool, in the layout's pool order.
struct llama_memory_hybrid_idx_context::kpool_state {
    std::vector<uint32_t> is_new;
    std::vector<uint32_t> rep_gen; // per global cell, the generation that last marked a pool with that rep
    std::vector<std::pair<llama_seq_id, uint32_t>> new_pools; // exact (seq, pool_idx) entries marked new
    uint32_t generation = 0;

    uint32_t n_pool_real = 0;
    uint32_t n_pool_ub   = 0; // pools of the ubatch's sequences, the only ones the indexer scores
    uint32_t n_new       = 0;
    uint32_t n_new_g     = 1; // graph size of the new pool list, stable across decode steps
};

namespace {

// The last padded pool is always unused.
uint32_t kpool_pad(uint32_t n_pool) {
    return std::max<uint32_t>(64u, GGML_PAD(n_pool + 1, 64u));
}

// Rank of (pos, cell) in a sequence's cells sorted by position then cell, or -1 when absent.
// In order mode the rank alone places a token: cells sharing a position (M-RoPE images) have distinct ranks.
int64_t kpool_rank(const std::vector<std::pair<llama_pos, uint32_t>> & cells, llama_pos pos, uint32_t cell) {
    auto it = std::lower_bound(cells.begin(), cells.end(), std::make_pair(pos, cell));
    return it != cells.end() && it->second == cell && it->first == pos ? it - cells.begin() : -1;
}

}

llama_memory_hybrid_idx::~llama_memory_hybrid_idx() = default;

const llama_memory_hybrid_idx::kpool_layout & llama_memory_hybrid_idx::kpool_layout_get() const {
    GGML_ASSERT(kpool_lay != nullptr);

    return *kpool_lay;
}

void llama_memory_hybrid_idx::kpool_slots_reset() {
    kpool_dev_invalidate();
    if (!compact_kpool || !kpool_lay || !mem_idx) {
        return;
    }
    auto & lay = *kpool_lay;
    const size_t n_cells = (size_t) mem_idx->get_size() * mem_idx->get_n_stream();
    lay.rep_slot.assign(n_cells, -1);
    lay.live_gen.assign(n_cells, 0);
    lay.slot_gen = 0;
    lay.live_reps.clear();
    lay.free_slots.resize(n_pool_cap);
    for (uint32_t i = 0; i < n_pool_cap; ++i) {
        lay.free_slots[i] = n_pool_cap - 1 - i;
    }
    for (auto & sq : lay.seqs) {
        sq.n_slots_synced = 0;
    }
    compact_slots_dirty = false;
}

void llama_memory_hybrid_idx::kpool_slots_prune() {
    if (!compact_kpool || !kpool_lay || !mem_idx) {
        return;
    }
    auto & lay = *kpool_lay;
    if (lay.rep_slot.empty()) {
        kpool_slots_reset();
        return;
    }
    if (!compact_slots_dirty) {
        return;
    }
    compact_slots_dirty = false;
    if (++lay.slot_gen == 0) {
        std::fill(lay.live_gen.begin(), lay.live_gen.end(), 0);
        lay.slot_gen = 1;
    }
    const uint32_t kpool   = get_kpool();
    const uint32_t kv_size = mem_idx->get_size();
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        auto & sq = lay.seqs[s];
        for (uint32_t j : sq.pools) {
            const uint32_t rep = sq.strm * kv_size + sq.cells[j + kpool - 1].second;
            lay.live_gen[rep] = lay.slot_gen;
        }
        // Force re-check of any pool that may have moved/regrouped after a sequence edit.
        sq.n_slots_synced = 0;
    }
    size_t out = 0;
    for (size_t i = 0; i < lay.live_reps.size(); ++i) {
        const uint32_t r = lay.live_reps[i];
        if (lay.live_gen[r] != lay.slot_gen) {
            const int32_t slot = lay.rep_slot[r];
            GGML_ASSERT(slot >= 0);
            lay.free_slots.push_back((uint32_t) slot);
            lay.rep_slot[r] = -1;
        } else {
            lay.live_reps[out++] = r;
        }
    }
    lay.live_reps.resize(out);
}

int32_t llama_memory_hybrid_idx::kpool_slot_get_or_alloc(uint32_t rep, bool & allocated) {
    auto & lay = *kpool_lay;
    if (lay.rep_slot[rep] >= 0) {
        allocated = false;
        return lay.rep_slot[rep];
    }
    GGML_ASSERT(!lay.free_slots.empty());
    const uint32_t slot = lay.free_slots.back();
    lay.free_slots.pop_back();
    lay.rep_slot[rep] = (int32_t) slot;
    lay.live_reps.push_back(rep);
    allocated = true;
    return (int32_t) slot;
}

bool llama_memory_hybrid_idx::kpool_try_reuse_on_state_read(llama_seq_id seq_id, bool k_unchanged) {
    std::unique_ptr<kpool_layout> saved = std::move(kpool_lay_saved);
    if (!compact_kpool || seq_id < 0 || !k_unchanged || !mem_idx) {
        return false;
    }
    const bool from_saved = (saved != nullptr);
    const kpool_layout * snap = from_saved ? saved.get() : kpool_lay.get();
    const stale_pos_t & stale_snap = from_saved ? mem_idx_stale_saved : mem_idx_stale;
    if (!snap || stale_snap[seq_id] != POS_CLEAN) {
        return false;
    }

    const auto & prev_cells = snap->seqs[seq_id].cells;
    if (prev_cells.empty()) {
        return false;
    }

    const uint32_t strm = mem_idx->get_n_stream() == 1 ? 0 : mem_idx->get_stream(seq_id);
    const auto & sp = mem_idx->get_cells(strm).seq_pos_get(seq_id);
    if (sp.empty() || sp.size() > prev_cells.size()) {
        return false;
    }

    size_t i = 0;
    for (const auto & pc : sp) {
        if (pc != prev_cells[i++]) {
            return false;
        }
    }

    if (from_saved) {
        bool has_other_pools = false;
        kpool_lay = std::move(saved);
        for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
            if (s != seq_id && !kpool_lay->seqs[s].pools.empty()) {
                has_other_pools = true;
                kpool_lay->seqs[s] = kpool_layout::seq();
            }
        }
        compact_slots_dirty = has_other_pools;
    } else {
        compact_slots_dirty = false;
    }

    mem_idx_stale[seq_id] = POS_CLEAN;
    if (sp.size() < prev_cells.size()) {
        mem_idx_stale_set(seq_id, prev_cells[sp.size()].first);
    }
    return true;
}

// Pools are fixed by the positions relative to the sequence's first one, so the layout survives a plain
// append. A sequence edit can regroup them, and mem_idx_stale tells us it happened.
const llama_memory_hybrid_idx::kpool_layout & llama_memory_hybrid_idx::kpool_layout_update() {
    GGML_ASSERT(mem_idx != nullptr);

    kpool_lay_saved.reset();

    if (!kpool_lay) {
        kpool_lay = std::make_unique<kpool_layout>();
    }

    auto & lay = *kpool_lay;

    const uint32_t kpool       = get_kpool();
    const uint32_t n_stream_kv = mem_idx->get_n_stream();
    const bool     unified     = n_stream_kv == 1;

    lay.n_pool_real = 0;

    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        auto & sq = lay.seqs[s];

        // a non unified cache gives each sequence its own stream, with stream local cell indices
        if (!unified && s >= (llama_seq_id) n_stream_kv) {
            sq = kpool_layout::seq();
            continue;
        }

        const auto & cells = mem_idx->get_cells(unified ? 0 : s);
        const auto & sp    = cells.seq_pos_get(s);

        const uint32_t prev_strm = sq.strm;
        sq.strm = unified ? 0 : mem_idx->get_stream(s);

        // an append (POS_CLEAN) or an edit after pos_min keeps every cell and pool before the stale position
        // speculative decoding edits the end of the sequence on each rejected draft, a full rebuild there costs O(n_ctx) per step
        const llama_pos stale = mem_idx_stale[s];
        bool keep = !sq.cells.empty() && !sp.empty() && sq.pos_min == sp.begin()->first && stale > sq.pos_min;
        if (keep) {
            if (stale != POS_CLEAN) {
                const auto cut = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair(stale, uint32_t(0)));
                sq.cells.erase(cut, sq.cells.end());
                while (!sq.pools.empty() && sq.pools.back() + kpool > sq.cells.size()) {
                    sq.pools.pop_back();
                }
                sq.n_slots_synced = std::min(sq.n_slots_synced, sq.pools.size());
                sq.j_next = sq.pools.empty() ? 0 : sq.pools.back() + kpool;
            }
            auto it = stale == POS_CLEAN ? sp.upper_bound(sq.cells.back()) : sp.lower_bound(std::make_pair(stale, uint32_t(0)));
            for (; it != sp.end(); ++it) {
                sq.cells.push_back(*it);
            }
            keep = sq.cells.size() == sp.size();
        }

        // a new sequence, an edit at or before pos_min, or cells that do not match: group the whole sequence again
        if (!keep) {
            sq.cells.assign(sp.begin(), sp.end());
            sq.pools.clear();
            sq.n_slots_synced = 0;
            sq.j_next  = 0;
            sq.pos_min = sp.empty() ? 0 : sp.begin()->first;
            if (s == kpool_dev_seq) {
                kpool_dev_invalidate();
            }
        } else if (s == kpool_dev_seq) {
            if (sq.strm != prev_strm) {
                kpool_dev_invalidate();
            } else if (kpool_dev_synced > sq.pools.size()) {
                kpool_dev_synced = (uint32_t) sq.pools.size();
            }
        }

        // Pools start at the first valid token
        size_t j = sq.j_next;
        if (hparams_idx.indexer_kpool_by_order) {
            // consecutive cells in sequence order, whatever their positions
            for (; j + kpool <= sq.cells.size(); j += kpool) {
                sq.pools.push_back((uint32_t) j);
            }
        } else {
            while (j + kpool <= sq.cells.size()) {
                const llama_pos p0 = sq.cells[j].first;
                if ((p0 - sq.pos_min) % (llama_pos) kpool != 0) {
                    ++j;
                    continue;
                }
                bool ok = true;
                for (uint32_t k = 1; k < kpool; ++k) {
                    if (sq.cells[j + k].first != p0 + (llama_pos) k) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    sq.pools.push_back((uint32_t) j);
                    j += kpool;
                } else {
                    ++j;
                }
            }
        }
        sq.j_next = j;

        lay.n_pool_real += (uint32_t) sq.pools.size();
    }

    return lay;
}

uint32_t llama_memory_hybrid_idx::kpool_n_max() const {
    const uint64_t n_pool_stream = mem_idx->get_size() / get_kpool();
    GGML_ASSERT(n_pool_stream * mem_idx->get_n_seq_max() <= UINT32_MAX - 64);

    return (uint32_t) (n_pool_stream * (kpool_shared ? mem_idx->get_n_seq_max() : mem_idx->get_n_stream()));
}

bool llama_memory_hybrid_idx::kpool_shared_update(const std::vector<llama_ubatch> & ubatches) {
    // only a unified cache shares cells between sequences
    if (!mem_idx || get_kpool() == 0 || kpool_shared || mem_idx->get_n_stream() != 1) {
        return false;
    }

    const auto & cells = mem_idx->get_cells(0);

    std::array<uint32_t, LLAMA_MAX_SEQ> n_cells;
    uint64_t n_cells_all = 0;
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        n_cells[s] = (uint32_t) cells.seq_pos_get(s).size();
        n_cells_all += n_cells[s];
    }

    bool shared = n_cells_all > cells.get_used();
    for (const auto & ubatch : ubatches) {
        for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
            for (int32_t k = 0; k < ubatch.n_seq_id[i]; ++k) {
                n_cells[ubatch.seq_id[i][k]]++;
            }
            shared = shared || ubatch.n_seq_id[i] > 1;
        }
    }

    // without shared cells the pools cannot pass the bound, a batch that does not fit fails in prepare
    if (!shared) {
        return false;
    }

    uint64_t n_pool = 0;
    for (const uint32_t n : n_cells) {
        n_pool += n / get_kpool();
    }

    if (n_pool <= kpool_n_max()) {
        return false;
    }

    const uint32_t n_pool_max = kpool_n_max();

    kpool_shared = true;
    kpool_stale  = true;

    LLAMA_LOG_INFO("%s: sequences share cells, the graph reserve grows from %u to %u pools\n", __func__, n_pool_max, kpool_n_max());

    return true;
}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(llama_memory_status status) :
    llama_memory_hybrid_context(status) {}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(llama_memory_hybrid_idx * mem) :
    llama_memory_hybrid_context(mem),
    mem(mem),
    // graph reservation walks a full context, and qwen4exp builds the sparse attention only when this is set
    // without it the reserved worst case is the dense graph, so ggml-alloc must grow the buffer on the first decode
    ns_ubatch(mem->get_mem_idx() == nullptr ?
        std::vector<uint32_t>() : std::vector<uint32_t>{ mem->get_mem_idx()->get_n_stream() }),
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        new llama_kv_cache_context(mem->get_mem_idx())) {
    if (kpool_track()) {
        mem->kpool_layout_update();
        auto st = kpool_build_sizes();
        st.n_pool_real = std::max(st.n_pool_real, mem->kpool_n_max());
        st.n_pool_ub   = st.n_pool_real;
        // Reserve for a typical ubatch re-pool (not the entire context at once); ggml-alloc grows if a mid-sequence edit stales more.
        const uint32_t n_new_res = mem->is_compact_kpool() ? std::min<uint32_t>(st.n_pool_real, 1024u) : st.n_pool_real;
        st.n_new   = n_new_res;
        st.n_new_g = std::max(st.n_new, 1u);
        kpool_st = std::make_unique<kpool_state>(std::move(st));
        i_kpool  = 0;
    }
}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(
        llama_memory_hybrid_idx * mem,
                  llama_context * lctx,
                           bool   optimize) :
    llama_memory_hybrid_context(mem, lctx, optimize),
    mem(mem),
    // update() applies a pending cross-stream seq_cp, else the copy keeps stale indexer keys
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        mem->get_mem_idx()->init_update(lctx, optimize)),
    reserve_stale(mem->kpool_reserve_stale()) {}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(
        llama_memory_hybrid_idx * mem,
                slot_info_vec_t   sinfos_attn,
                slot_info_vec_t   sinfos_idx,
      std::vector<llama_ubatch>   ubatches) :
    // note: the base copies the ubatches; ctx_idx gets a copy of its own
    llama_memory_hybrid_context(mem, std::move(sinfos_attn), ubatches),
    mem(mem),
    ns_ubatch(llama_memory_hybrid_idx_ns(sinfos_idx)),
    sinfos_kpool(mem->get_mem_idx() != nullptr && mem->get_kpool() > 0 && mem->get_kpool_by_order() ? sinfos_idx : slot_info_vec_t()),
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        new llama_kv_cache_context(mem->get_mem_idx(), std::move(sinfos_idx), ubatches)) {
    // Sequence edits force the touched positions to re-pool.
    mem_idx_stale_batch = mem->mem_idx_stale_get();
}

llama_memory_hybrid_idx_context::~llama_memory_hybrid_idx_context() = default;

bool llama_memory_hybrid_idx_context::next() {
    // Clear only after a successful ubatch.
    if (i_cur == 0 && mem != nullptr) {
        mem->mem_idx_stale_clear();
    }

    if (ctx_idx) {
        ctx_idx->next();
    }

    ++i_cur;

    return llama_memory_hybrid_context::next();
}

bool llama_memory_hybrid_idx_context::apply() {
    bool res = llama_memory_hybrid_context::apply();

    if (ctx_idx) {
        res = res & ctx_idx->apply();
    }

    if (reserve_stale) {
        mem->kpool_reserve_done();
    }

    // Extend the pool layout with this ubatch's cells, then pick what it must re-pool.
    if (res && kpool_track()) {
        mem->kpool_layout_update();
        if (!kpool_st) {
            kpool_st = std::make_unique<kpool_state>();
        }
        kpool_build_state(get_ubatch());
        i_kpool  = i_cur;
    }

    return res;
}

llama_memory_status llama_memory_hybrid_idx_context::get_status() const {
    const llama_memory_status res = llama_memory_hybrid_context::get_status();

    // a new pool bound is an update: the context reserves its worst-case graph again after it
    if (res == LLAMA_MEMORY_STATUS_NO_UPDATE && reserve_stale) {
        return LLAMA_MEMORY_STATUS_SUCCESS;
    }

    return res;
}

bool llama_memory_hybrid_idx_context::kpool_track() const {
    // Derived from mem instead of being cached.
    return mem != nullptr && mem->get_mem_idx() != nullptr && mem->get_kpool() > 0 && !ns_ubatch.empty();
}

const llama_kv_cache_context * llama_memory_hybrid_idx_context::get_idx() const {
    return static_cast<const llama_kv_cache_context *>(ctx_idx.get());
}

uint32_t llama_memory_hybrid_idx_context::get_n_stream() const {
    GGML_ASSERT(i_cur < ns_ubatch.size());

    return ns_ubatch[i_cur];
}

llama_memory_hybrid_idx_context::kpool_access::kpool_access(ggml_context * ctx, ggml_tensor * k, int64_t n_embd) : ctx(ctx) {
    // rows are the per-token part (glm5-next: key | gate, qwen4exp: key), then the pooled key
    const int64_t n_tok = k->ne[0] - n_embd;
    GGML_ASSERT(n_tok > 0 && n_tok % n_embd == 0);

    const int64_t n_cells = k->ne[1]*k->ne[2];

    // Pool indices can refer to other streams. Revisit these full-storage views if that changes:
    // https://github.com/ggml-org/llama.cpp/pull/27773#discussion_r4130905603
    key_gate = ggml_view_2d(ctx, k, n_tok,  n_cells, k->nb[1], 0);
    pooled   = ggml_view_2d(ctx, k, n_embd, n_cells, k->nb[1], ggml_row_size(k->type, n_tok));
}

llama_memory_hybrid_idx_context::kpool_access::kpool_access(ggml_context * ctx, ggml_tensor * raw, ggml_tensor * pooled_in, int64_t n_embd) : ctx(ctx) {
    const int64_t n_cells = raw->ne[1] * raw->ne[2];
    key_gate = ggml_view_2d(ctx, raw, n_embd, n_cells, raw->nb[1], 0);
    pooled   = pooled_in;
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::scatter_raw(ggml_tensor * values, ggml_tensor * idxs) const {
    return ggml_set_rows(ctx, key_gate, values, idxs);
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::gather_key_gate(ggml_tensor * idxs) const {
    return ggml_get_rows(ctx, key_gate, idxs);
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::scatter_pooled(ggml_tensor * values, ggml_tensor * idxs) const {
    return ggml_set_rows(ctx, pooled, values, idxs);
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::gather_pooled(ggml_tensor * idxs) const {
    return ggml_get_rows(ctx, pooled, idxs);
}

llama_memory_hybrid_idx_context::kpool_access llama_memory_hybrid_idx_context::get_kpool_access(
        ggml_context * ctx, int32_t il, int64_t n_embd) const {
    GGML_ASSERT(mem != nullptr && mem->get_mem_idx() != nullptr);

    if (mem->is_compact_kpool()) {
        return kpool_access(ctx, mem->kpool_raw_k.at(il), mem->kpool_pooled_k.at(il), n_embd);
    }
    return kpool_access(ctx, mem->get_mem_idx()->get_k_storage(il), n_embd);
}

// k-pool DSA indexer (glm5-next, qwen4exp QSA)

// Sizes only, used by the full cache context so get_n_kpool() works during graph reserve.
llama_memory_hybrid_idx_context::kpool_state llama_memory_hybrid_idx_context::kpool_build_sizes() const {
    const auto & lay = mem->kpool_layout_get();

    kpool_state st;
    st.n_pool_real = lay.n_pool_real;

    return st;
}

// Which pools this ubatch must re-pool.
// Pool cache lifecycle:
// 1. cpy_k writes each token's key | gate into its idx cache row, pooled slot are zeroed.
// 2. This marks the pools the ubatch touches or completes as new, during decode that's one pool every kpool tokens, zero elsewise.
// 3. The graph pools only the new pools and set_rows each result into the pooled slot of the pool's last member row.
// 4. All pools are gathered in one get_rows via pool_cells, fresh ones just written, older ones from whatever batch last wrote them.
// A seq_* edit regroups the pools from the edited position on, so it stales them and the first ubatch of the next batch
// rebuilds them from the still-valid key | gate rows, rewriting the (possibly different) rep rows.
// Orphaned pooled slots are never cleared, a slot is only ever read through pool_cells, which follows the current grouping.
void llama_memory_hybrid_idx_context::kpool_build_state(const llama_ubatch & ubatch) {
    const auto & lay = mem->kpool_layout_get();
    auto & st = *kpool_st;

    const auto *   idx     = mem->get_mem_idx();
    const uint32_t kv_size = idx->get_size();
    const uint32_t kpool   = mem->get_kpool();
    const bool     compact = mem->is_compact_kpool();

    if (compact) {
        mem->kpool_slots_prune();
    }

    st.n_pool_real = lay.n_pool_real;
    st.n_new       = 0;
    st.new_pools.clear();
    if (++st.generation == 0) {
        std::fill(st.is_new.begin(),  st.is_new.end(),  0);
        std::fill(st.rep_gen.begin(), st.rep_gen.end(), 0);
        st.generation = 1;
    }
    st.is_new.resize(lay.n_pool_real, 0);
    st.rep_gen.resize((size_t) kv_size*idx->get_n_stream(), 0);

    std::array<uint32_t, LLAMA_MAX_SEQ> pool_start;

    // a pool is marked once per rep: sequences sharing cells (a seq_cp, or tokens decoded for several sequences)
    // share their pools, whose single pooled row they all read through pool_cells, so the scatter rows stay unique
    auto mark = [&](llama_seq_id s, size_t k) {
        const auto & sq  = lay.seqs[s];
        const size_t rep = (size_t) sq.strm*kv_size + sq.cells[sq.pools[k] + kpool - 1].second;
        if (st.rep_gen[rep] != st.generation) {
            st.rep_gen[rep] = st.generation;
            st.is_new[pool_start[s] + k] = st.generation;
            st.new_pools.emplace_back(s, (uint32_t) k);
            ++st.n_new;
        }
    };

    uint32_t ip = 0;
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        const auto & sq = lay.seqs[s];
        pool_start[s] = ip;
        ip += (uint32_t) sq.pools.size();

        if (compact) {
            auto & sq_mut = const_cast<llama_memory_hybrid_idx::kpool_layout::seq &>(sq);
            for (size_t k = sq_mut.n_slots_synced; k < sq.pools.size(); ++k) {
                const uint32_t rep = sq.strm * kv_size + sq.cells[sq.pools[k] + kpool - 1].second;
                bool allocated = false;
                mem->kpool_slot_get_or_alloc(rep, allocated);
                if (allocated) {
                    mark(s, k);
                }
            }
            sq_mut.n_slots_synced = sq.pools.size();
        }

        // A sequence edit invalidates only pools ending after the edited position.
        const llama_pos stale_from = i_cur == 0 ?
            mem_idx_stale_batch[s] : llama_memory_hybrid_idx::POS_CLEAN;
        if (stale_from == llama_memory_hybrid_idx::POS_CLEAN) {
            continue;
        }

        auto first = std::lower_bound(sq.pools.begin(), sq.pools.end(), stale_from,
                [&](uint32_t j, llama_pos p) { return sq.cells[j + kpool - 1].first < p; });
        for (auto it = first; it != sq.pools.end(); ++it) {
            mark(s, it - sq.pools.begin());
        }
    }
    GGML_ASSERT(ip == st.is_new.size());

    // the indexer scores only the pools of the ubatch's sequences
    st.n_pool_ub = 0;
    for (uint32_t i = 0; i < ubatch.n_seqs_unq; ++i) {
        st.n_pool_ub += (uint32_t) lay.seqs[ubatch.seq_id_unq[i]].pools.size();
    }

    // in order mode a token's cell gives its rank, and the rank its pool: positions cannot, as an image shares one
    const bool by_order = mem->get_kpool_by_order();
    const auto *   sinfo = by_order ? &sinfos_kpool[i_cur] : nullptr;
    const uint32_t n_tps = by_order ? (uint32_t) sinfo->size() : 0;

    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        const llama_pos p = ubatch.pos[i];
        for (int32_t k = 0; k < ubatch.n_seq_id[i]; ++k) {
            const llama_seq_id s = ubatch.seq_id[i][k];
            const auto & sq = lay.seqs[s];
            if (by_order) {
                const int64_t r = kpool_rank(sq.cells, p, sinfo->idxs[i / n_tps][i % n_tps]);
                GGML_ASSERT(r >= 0);
                if ((size_t) r / kpool < sq.pools.size()) {
                    mark(s, (size_t) r / kpool);
                }
                continue;
            }
            auto it = std::upper_bound(sq.pools.begin(), sq.pools.end(), p,
                    [&](llama_pos pos, uint32_t j) { return pos < sq.cells[j].first; });
            if (it == sq.pools.begin()) {
                continue;
            }
            --it;
            if (p <= sq.cells[*it + kpool - 1].first) {
                mark(s, it - sq.pools.begin());
            }
        }
    }

    // a ubatch touches at most t_s/kpool + 1 pools per sequence, pad to that bound so the graph keeps its shape
    // as the count moves; reserve sizes the list for every pool the cache can hold, so never pad past n_pool_max
    const uint32_t n_pool_max = mem->kpool_n_max();
    const uint32_t bound = ubatch.n_tokens/kpool + ubatch.n_seqs_unq;
    const uint32_t max_pad = compact ? (uint32_t) lay.free_slots.size() : UINT32_MAX;
    const uint32_t cap_new = std::min({bound, kpool_pad(st.n_pool_real) - 1, n_pool_max});
    st.n_new_g = std::max({st.n_new, 1u, std::min(cap_new, st.n_new + max_pad)});
}

const llama_memory_hybrid_idx_context::kpool_state & llama_memory_hybrid_idx_context::kpool_cur() const {
    GGML_ASSERT(kpool_st != nullptr && i_kpool == i_cur && "k-pool state read before apply()");

    return *kpool_st;
}

uint32_t llama_memory_hybrid_idx_context::get_n_kpool() const {
    return kpool_pad(kpool_cur().n_pool_ub);
}

uint32_t llama_memory_hybrid_idx_context::get_n_kpool_new() const {
    return kpool_cur().n_new_g;
}

void llama_memory_hybrid_idx_context::set_input_kpool(ggml_tensor * pool_cells, ggml_tensor * pool_idxs, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
        ggml_tensor * sel_mask, ggml_tensor * new_pool_idxs, ggml_tensor * new_pool_rep,
        const llama_ubatch * ubatch, ggml_tensor * new_pool_pos,
        ggml_backend_t dev_backend) const {
    GGML_ASSERT(mem != nullptr && mem->get_mem_idx() != nullptr);
    const bool dev_pool_cache = !ggml_backend_buffer_is_host(pool_cells->buffer);
    GGML_ASSERT(dev_pool_cache == !ggml_backend_buffer_is_host(pool_idxs->buffer));
    GGML_ASSERT(ggml_backend_buffer_is_host(pool_mask->buffer));
    GGML_ASSERT(ggml_backend_buffer_is_host(tail_idxs->buffer));

    const uint32_t kpool = mem->get_kpool();
    const uint32_t n_kv  = get_idx()->get_n_kv();

    const auto & st  = kpool_cur();
    const auto & lay = mem->kpool_layout_get();

    const uint32_t n_tokens = ubatch->n_tokens;
    const uint32_t n_pool   = (uint32_t) pool_cells->ne[0];
    const uint32_t n_new    = st.n_new;
    // the graph always pools at least one entry, padded to a stable bound, see kpool_build_state
    const uint32_t n_new_g  = st.n_new_g;

    const bool by_order = mem->get_kpool_by_order();

    const bool is_range_mask = (pool_mask->type == GGML_TYPE_I32 && pool_mask->ne[0] == 2);
    GGML_ASSERT(n_pool == kpool_pad(st.n_pool_ub));
    GGML_ASSERT(st.is_new.size() == st.n_pool_real);
    GGML_ASSERT(pool_mask->ne[0] == (is_range_mask ? 2 : (int64_t) n_pool) && pool_mask->ne[1] == (int64_t) n_tokens);
    GGML_ASSERT(tail_idxs->ne[0] == (int64_t) kpool - 1 && tail_idxs->ne[1] == (int64_t) n_tokens);
    GGML_ASSERT(pool_idxs->ne[0] == (int64_t) kpool && pool_idxs->ne[1] == (int64_t) n_pool);
    GGML_ASSERT(ggml_backend_buffer_is_host(new_pool_idxs->buffer));
    GGML_ASSERT(ggml_nelements(new_pool_idxs) == (int64_t) kpool*n_new_g);
    // the graph always scatters the fresh pooled keys back into the cache, see build_qsa_sel
    GGML_ASSERT(new_pool_rep != nullptr && ggml_backend_buffer_is_host(new_pool_rep->buffer));
    GGML_ASSERT(new_pool_rep->ne[0] == (int64_t) n_new_g);
    if (new_pool_pos != nullptr) {
        GGML_ASSERT(ggml_backend_buffer_is_host(new_pool_pos->buffer));
        GGML_ASSERT(new_pool_pos->ne[0] == 4*(int64_t) n_new_g);
    }

    const uint32_t kv_size = mem->get_mem_idx()->get_size();
    const uint32_t n_stream_kv = mem->get_mem_idx()->get_n_stream();

    auto gcell = [&](const llama_memory_hybrid_idx::kpool_layout::seq & sq, uint32_t cell) {
        return (int64_t) sq.strm*kv_size + cell;
    };

    // Sequences present in this ubatch, only their pools are scored.
    std::vector<uint8_t> seq_in_ub(LLAMA_MAX_SEQ, 0);
    for (uint32_t i = 0; i < n_tokens; ++i) {
        for (int32_t k = 0; k < ubatch->n_seq_id[i]; ++k) {
            seq_in_ub[ubatch->seq_id[i][k]] = 1;
        }
    }

    // a cell of this ubatch, written before any read, so the padded pools read a finite K row
    int64_t dummy_cell = 0;
    {
        const llama_seq_id s = ubatch->seq_id[0][0];
        const auto & sq = lay.seqs[s];
        auto it = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair(ubatch->pos[0], 0u));
        GGML_ASSERT(it != sq.cells.end() && it->first == ubatch->pos[0]);
        dummy_cell = gcell(sq, it->second);
    }

    // in order mode a token sees the pools and the tail up to its own rank in the sequence, which its cell pins down
    std::vector<int64_t> rank;
    if (by_order) {
        const auto &   sinfo = sinfos_kpool[i_cur];
        const uint32_t n_tps = (uint32_t) sinfo.size();

        rank.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; ++i) {
            rank[i] = kpool_rank(lay.seqs[ubatch->seq_id[i][0]].cells, ubatch->pos[i], sinfo.idxs[i / n_tps][i % n_tps]);
            GGML_ASSERT(rank[i] >= 0);
        }
    }

    // padding and absent cells point at the n_kv sentinel row, one past the live cells
    const int32_t sentinel = (int32_t) n_kv;

    float *  gm    = nullptr;
    uint32_t n_sel = 0;
    uint32_t n_top = 0; // Pools per token in the selection.
    if (sel_mask != nullptr) {
        GGML_ASSERT(ggml_backend_buffer_is_host(sel_mask->buffer));
        GGML_ASSERT(sel_mask->type == GGML_TYPE_F32);
        GGML_ASSERT(sel_mask->ne[3] == (int64_t) n_tokens && sel_mask->ne[1] == 1 && sel_mask->ne[2] == 1);
        n_sel = (uint32_t) sel_mask->ne[0];
        // The tail slots, when selected, are the n_sel % kpool != 0 remainder.
        n_top = n_sel / kpool;
        GGML_ASSERT(n_sel % kpool == 0 || n_sel % kpool == kpool - 1);
        gm = (float *) sel_mask->data;
    }

    const bool compact = mem->is_compact_kpool();

    // Fast O(1) incremental path for persistent device pool_cells/pool_idxs cache:
    // single sequence, by_order, compact_kpool (Qwen4 decode & prefill).
    if (dev_pool_cache && by_order && compact && ubatch->n_seqs_unq == 1 && gm == nullptr) {
        const llama_seq_id s0 = ubatch->seq_id_unq[0];
        const auto & sq = lay.seqs[s0];
        const uint32_t n_real = (uint32_t) sq.pools.size();
        GGML_ASSERT(n_real == st.n_pool_ub && n_real < n_pool);

        int32_t * nidx = (int32_t *) new_pool_idxs->data;
        int64_t * nrep = (int64_t *) new_pool_rep->data;
        int32_t * npos = new_pool_pos != nullptr ? (int32_t *) new_pool_pos->data : nullptr;
        if (npos != nullptr) {
            std::fill(npos, npos + 4*n_new_g, 0);
        }

        // Fill only the newly marked pools (0 or 1 on decode, O(n_new) instead of O(n_pool_real)).
        uint32_t i_new = 0;
        for (const auto & [ns, pi] : st.new_pools) {
            const auto & nsq = lay.seqs[ns];
            const uint32_t j   = nsq.pools[pi];
            const uint32_t rep = nsq.cells[j + kpool - 1].second;
            const int64_t  gr  = gcell(nsq, rep);
            const int64_t  slot = (int64_t) lay.rep_slot[gr];
            GGML_ASSERT(slot >= 0 && i_new < n_new);
            for (uint32_t k = 0; k < kpool; ++k) {
                nidx[(size_t) i_new*kpool + k] = (int32_t) gcell(nsq, nsq.cells[j + k].second);
            }
            nrep[i_new] = slot;
            if (npos != nullptr) {
                const uint32_t c = nsq.cells[j].second;
                const auto &   e = mem->get_mem_idx()->get_cells(ns).ext_get(c);
                npos[0*n_new_g + i_new] = nsq.cells[j].first;
                npos[1*n_new_g + i_new] = e.y;
                npos[2*n_new_g + i_new] = e.x;
                npos[3*n_new_g + i_new] = nsq.cells[j].first;
            }
            ++i_new;
        }
        GGML_ASSERT(i_new == n_new);

        if (n_new_g > n_new) {
            GGML_ASSERT(lay.free_slots.size() >= (size_t) (n_new_g - n_new));
            for (uint32_t i = n_new; i < n_new_g; ++i) {
                for (uint32_t k = 0; k < kpool; ++k) {
                    nidx[(size_t) i*kpool + k] = (int32_t) dummy_cell;
                }
                nrep[i] = (int64_t) lay.free_slots[lay.free_slots.size() - 1 - (i - n_new)];
            }
        }

        const int32_t dummy_slot = n_real > 0
            ? lay.rep_slot[gcell(sq, sq.cells[sq.pools[0] + kpool - 1].second)]
            : 0;
        if (mem->kpool_dev_seq != s0 || mem->kpool_dev_strm != sq.strm || n_real < mem->kpool_dev_synced) {
            mem->kpool_dev_synced   = 0;
            mem->kpool_dev_pad_lo   = 0;
            mem->kpool_dev_pad_hi   = 0;
            mem->kpool_dev_seq      = s0;
            mem->kpool_dev_strm     = sq.strm;
            mem->kpool_dev_sentinel = -1;
            mem->kpool_dev_dummy    = -1;
        }
        // Async pinned-ring upload for small <= 64 KiB incremental kpool updates (avoids 4 blocking
        // cudaStreamSynchronize calls per target verify step on 2-GPU meta buffers).
        auto upload_dev = [&](ggml_tensor * dst, const void * src, size_t off, size_t nbytes) {
            if (dev_backend != nullptr && nbytes <= 64 * 1024) {
                ggml_backend_tensor_set_async(dev_backend, dst, src, off, nbytes);
            } else {
                if (dev_backend != nullptr) {
                    ggml_backend_synchronize(dev_backend);
                }
                ggml_backend_tensor_set(dst, src, off, nbytes);
            }
        };
        const uint32_t start = mem->kpool_dev_synced;
        const uint32_t n_delta = n_real - start;
        if (n_delta > 0) {
            std::vector<int32_t> dcells(n_delta);
            std::vector<int32_t> didxs((size_t) n_delta * kpool);
            for (uint32_t d = 0; d < n_delta; ++d) {
                const uint32_t j   = sq.pools[start + d];
                const uint32_t rep = sq.cells[j + kpool - 1].second;
                dcells[d] = lay.rep_slot[gcell(sq, rep)];
                for (uint32_t k = 0; k < kpool; ++k) {
                    didxs[(size_t) d*kpool + k] = (int32_t) sq.cells[j + k].second;
                }
            }
            upload_dev(mem->kpool_dev_cells, dcells.data(),
                (size_t) start * sizeof(int32_t), (size_t) n_delta * sizeof(int32_t));
            upload_dev(mem->kpool_dev_idxs, didxs.data(),
                (size_t) start * kpool * sizeof(int32_t), (size_t) n_delta * kpool * sizeof(int32_t));
            mem->kpool_dev_synced = n_real;
            if (mem->kpool_dev_pad_lo < n_real) {
                mem->kpool_dev_pad_lo = n_real;
            }
        }
        auto write_pad = [&](uint32_t lo, uint32_t hi) {
            if (hi <= lo) {
                return;
            }
            const uint32_t cnt = hi - lo;
            std::vector<int32_t> pcells(cnt, dummy_slot);
            std::vector<int32_t> pidxs((size_t) cnt * kpool, sentinel);
            upload_dev(mem->kpool_dev_cells, pcells.data(),
                (size_t) lo * sizeof(int32_t), (size_t) cnt * sizeof(int32_t));
            upload_dev(mem->kpool_dev_idxs, pidxs.data(),
                (size_t) lo * kpool * sizeof(int32_t), (size_t) cnt * kpool * sizeof(int32_t));
        };
        const bool pad_valid = (sentinel == mem->kpool_dev_sentinel) && (dummy_slot == mem->kpool_dev_dummy) &&
            (mem->kpool_dev_pad_lo < mem->kpool_dev_pad_hi);
        if (!pad_valid) {
            write_pad(n_real, n_pool);
            mem->kpool_dev_pad_lo   = n_real;
            mem->kpool_dev_pad_hi   = n_pool;
            mem->kpool_dev_sentinel = sentinel;
            mem->kpool_dev_dummy    = dummy_slot;
        } else {
            if (n_real < mem->kpool_dev_pad_lo) {
                write_pad(n_real, std::min(mem->kpool_dev_pad_lo, n_pool));
                mem->kpool_dev_pad_lo = n_real;
            }
            if (n_pool > mem->kpool_dev_pad_hi) {
                write_pad(std::max(n_real, mem->kpool_dev_pad_hi), n_pool);
                mem->kpool_dev_pad_hi = n_pool;
            }
        }

        if (is_range_mask) {
            int32_t * rdata = (int32_t *) pool_mask->data;
            for (uint32_t i = 0; i < n_tokens; ++i) {
                const uint32_t nv = std::min(n_real, (uint32_t) ((rank[i] + 1) / kpool));
                rdata[(size_t) i*2 + 0] = 0;
                rdata[(size_t) i*2 + 1] = (int32_t) nv;
            }
        } else {
            auto fill_m = [&](auto * data) {
                using T = std::remove_pointer_t<decltype(data)>;
                const T keep = llama_cast<T>(0.0f);
                const T drop = llama_cast<T>(-INFINITY);
                for (uint32_t i = 0; i < n_tokens; ++i) {
                    T * row = data + (size_t) i*n_pool;
                    const uint32_t nv = std::min(n_real, (uint32_t) ((rank[i] + 1) / kpool));
                    std::fill(row, row + nv, keep);
                    std::fill(row + nv, row + n_pool, drop);
                }
            };
            if (pool_mask->type == GGML_TYPE_F16) {
                fill_m((ggml_fp16_t *) pool_mask->data);
            } else {
                fill_m((float *) pool_mask->data);
            }
        }

        int32_t * tidx = (int32_t *) tail_idxs->data;
        for (uint32_t i = 0; i < n_tokens; ++i) {
            const uint32_t n_tail = (uint32_t) ((rank[i] + 1) % kpool);
            for (uint32_t k = 0; k < kpool - 1; ++k) {
                tidx[(size_t) i*(kpool - 1) + k] = (k < n_tail) ? (int32_t) sq.cells[rank[i] - k].second : sentinel;
            }
        }
        return;
    }

    // pools are laid out per sequence
    std::vector<uint32_t>  seq_pool_start(LLAMA_MAX_SEQ, 0);
    std::vector<llama_pos> pool_end;
    pool_end.reserve(n_pool);

    std::vector<int32_t> host_cells_tmp;
    std::vector<int32_t> host_idxs_tmp;
    int32_t * pcell = nullptr;
    int32_t * pidx  = nullptr;
    if (dev_pool_cache) {
        mem->kpool_dev_invalidate();
        host_cells_tmp.resize(n_pool);
        host_idxs_tmp.resize((size_t) kpool * n_pool);
        pcell = host_cells_tmp.data();
        pidx  = host_idxs_tmp.data();
    } else {
        pcell = (int32_t *) pool_cells->data;
        pidx  = (int32_t *) pool_idxs->data;
    }
    int32_t * nidx  = (int32_t *) new_pool_idxs->data;
    int64_t * nrep  = (int64_t *) new_pool_rep->data;
    int32_t * npos  = new_pool_pos != nullptr ? (int32_t *) new_pool_pos->data : nullptr;

    if (npos != nullptr) {
        std::fill(npos, npos + 4*n_new_g, 0);
    }

    // the reps of all pools, the padded new entries must not write them
    const int64_t n_cells = (int64_t) kv_size*n_stream_kv;
    std::vector<uint8_t> is_rep(!compact && n_new_g > n_new ? n_cells : 0, 0);

    uint32_t i_new  = 0;
    uint32_t ip_all = 0;
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        const auto & sq = lay.seqs[s];
        seq_pool_start[s] = (uint32_t) pool_end.size();

        for (size_t pi = 0; pi < sq.pools.size(); ++pi, ++ip_all) {
            const uint32_t j = sq.pools[pi];

            // The pooled key lives in the last member's row (or its compact slot).
            const uint32_t rep = sq.cells[j + kpool - 1].second;
            const int64_t  gr  = gcell(sq, rep);
            const int64_t  slot = compact ? (int64_t) lay.rep_slot[gr] : gr;
            GGML_ASSERT(slot >= 0);
            if (!is_rep.empty()) {
                is_rep[gr] = 1;
            }

            if (st.is_new[ip_all] == st.generation) {
                GGML_ASSERT(i_new < n_new);
                for (uint32_t k = 0; k < kpool; ++k) {
                    nidx[(size_t) i_new*kpool + k] = (int32_t) gcell(sq, sq.cells[j + k].second);
                }
                nrep[i_new] = slot;
                if (npos != nullptr) {
                    // a pooled key is rotated to the M-RoPE position of its first member
                    const uint32_t c = sq.cells[j].second;
                    const auto &   e = mem->get_mem_idx()->get_cells(s).ext_get(c);
                    npos[0*n_new_g + i_new] = sq.cells[j].first;
                    npos[1*n_new_g + i_new] = e.y;
                    npos[2*n_new_g + i_new] = e.x;
                    npos[3*n_new_g + i_new] = sq.cells[j].first;
                }
                ++i_new;
            }

            if (!seq_in_ub[s]) {
                continue;
            }

            const uint32_t ip = (uint32_t) pool_end.size();
            GGML_ASSERT(ip + 1 < n_pool);

            pcell[ip] = (int32_t) slot;
            for (uint32_t k = 0; k < kpool; ++k) {
                pidx[(size_t) ip*kpool + k] = (int32_t) sq.cells[j + k].second;
            }

            pool_end.push_back(sq.cells[j + kpool - 1].first);
        }
    }
    GGML_ASSERT(i_new == n_new);
    GGML_ASSERT(ip_all == st.n_pool_real && pool_end.size() == st.n_pool_ub);

    // Padded entries re-pool cells whose pooled slot is never read: only the reps of complete pools are read.
    // Each entry takes its own cell, entries sharing one would write it from several threads in the scatter.
    if (n_new_g > n_new) {
        if (compact) {
            GGML_ASSERT(lay.free_slots.size() >= (size_t) (n_new_g - n_new));
            for (uint32_t i = n_new; i < n_new_g; ++i) {
                for (uint32_t k = 0; k < kpool; ++k) {
                    nidx[(size_t) i*kpool + k] = (int32_t) dummy_cell;
                }
                nrep[i] = (int64_t) lay.free_slots[lay.free_slots.size() - 1 - (i - n_new)];
            }
        } else {
            int64_t pad_cell = 0;
            for (uint32_t i = n_new; i < n_new_g; ++i, ++pad_cell) {
                while (pad_cell < n_cells && is_rep[pad_cell]) {
                    ++pad_cell;
                }
                GGML_ASSERT(pad_cell < n_cells);
                for (uint32_t k = 0; k < kpool; ++k) {
                    nidx[(size_t) i*kpool + k] = (int32_t) pad_cell;
                }
                nrep[i] = pad_cell;
            }
        }
    }

    const uint32_t n_pool_real = (uint32_t) pool_end.size();
    const int32_t  dummy_slot  = compact ? (n_pool_real > 0 ? pcell[0] : 0) : (int32_t) dummy_cell;
    for (uint32_t ip = n_pool_real; ip < n_pool; ++ip) {
        pcell[ip] = dummy_slot; // pool_cells always addresses the K storage
        for (uint32_t k = 0; k < kpool; ++k) {
            pidx[(size_t) ip*kpool + k] = sentinel;
        }
    }
    if (dev_pool_cache) {
        ggml_backend_tensor_set(mem->kpool_dev_cells, pcell, 0, (size_t) n_pool * sizeof(int32_t));
        ggml_backend_tensor_set(mem->kpool_dev_idxs,  pidx,  0, (size_t) kpool * n_pool * sizeof(int32_t));
    }

    // a pool is visible when it belongs to the token's sequence and ends at or before it
    auto fill_mask = [&](auto * data) {
        using T = std::remove_pointer_t<decltype(data)>;
        const T keep = llama_cast<T>(0.0f);
        const T drop = llama_cast<T>(-INFINITY);

        for (uint32_t i = 0; i < n_tokens; ++i) {
            const llama_seq_id s = ubatch->seq_id[i][0];
            const llama_pos    p = ubatch->pos[i];

            T * row = data + (size_t) i*n_pool;
            std::fill(row, row + n_pool, drop);

            const uint32_t p0 = seq_pool_start[s];
            const uint32_t p1 = p0 + (uint32_t) lay.seqs[s].pools.size();
            const uint32_t nv = by_order ? std::min(p1 - p0, (uint32_t) ((rank[i] + 1)/kpool)) :
                (uint32_t) (std::upper_bound(pool_end.begin() + p0, pool_end.begin() + p1, p) - (pool_end.begin() + p0));
            std::fill(row + p0, row + p0 + nv, keep);

            // Finite visible pools occupy the first min(nv, n_top) ranked slots.
            if (gm != nullptr) {
                const uint32_t nvc = std::min(nv, n_top);
                float * grow = gm + (size_t) i*n_sel;
                std::fill(grow,                        grow + (size_t) nvc*kpool,  0.0f);
                std::fill(grow + (size_t) nvc*kpool,   grow + (size_t) n_top*kpool, -INFINITY);
            }
        }
    };
    if (is_range_mask) {
        int32_t * rdata = (int32_t *) pool_mask->data;
        for (uint32_t i = 0; i < n_tokens; ++i) {
            const llama_seq_id s = ubatch->seq_id[i][0];
            const llama_pos    p = ubatch->pos[i];

            const uint32_t p0 = seq_pool_start[s];
            const uint32_t p1 = p0 + (uint32_t) lay.seqs[s].pools.size();
            const uint32_t nv = by_order ? std::min(p1 - p0, (uint32_t) ((rank[i] + 1)/kpool)) :
                (uint32_t) (std::upper_bound(pool_end.begin() + p0, pool_end.begin() + p1, p) - (pool_end.begin() + p0));

            rdata[(size_t) i*2 + 0] = (int32_t) p0;
            rdata[(size_t) i*2 + 1] = (int32_t) (p0 + nv);

            if (gm != nullptr) {
                const uint32_t nvc = std::min(nv, n_top);
                float * grow = gm + (size_t) i*n_sel;
                std::fill(grow,                      grow + (size_t) nvc*kpool,   0.0f);
                std::fill(grow + (size_t) nvc*kpool, grow + (size_t) n_top*kpool, -INFINITY);
            }
        }
    } else if (pool_mask->type == GGML_TYPE_F16) {
        fill_mask((ggml_fp16_t *) pool_mask->data);
    } else {
        fill_mask((float *) pool_mask->data);
    }

    int32_t * tidx = (int32_t *) tail_idxs->data;
    for (uint32_t i = 0; i < n_tokens; ++i) {
        const llama_seq_id s = ubatch->seq_id[i][0];
        const llama_pos    p = ubatch->pos[i];
        const auto & sq = lay.seqs[s];

        const uint32_t n_tail = by_order ?
            (uint32_t) ((rank[i] + 1) % kpool) :
            (uint32_t) ((p - sq.pos_min + 1) % (llama_pos) kpool);

        for (uint32_t k = 0; k < kpool - 1; ++k) {
            int32_t cell = sentinel;
            bool    real = false;
            if (k < n_tail && by_order) {
                const uint32_t c = sq.cells[rank[i] - k].second;
                cell = (int32_t) c;
                real = true;
            } else if (k < n_tail) {
                const llama_pos pt = p - (llama_pos) k;
                auto it = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair(pt, 0u));
                if (it != sq.cells.end() && it->first == pt) {
                    cell = (int32_t) it->second;
                    real = true;
                }
            }
            tidx[(size_t) i*(kpool - 1) + k] = cell;

            if (gm != nullptr && n_sel % kpool != 0) {
                gm[(size_t) i*n_sel + (size_t) n_top*kpool + k] = real ? 0.0f : -INFINITY;
            }
        }
    }
}
