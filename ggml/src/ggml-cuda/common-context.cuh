#pragma once

#include "common.cuh"

#include <array>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#if CUDART_VERSION >= 12000 || defined(GGML_USE_MUSA) || defined(GGML_USE_HGGC)
    static const char * cublas_get_error_str(const cublasStatus_t err) {
        return cublasGetStatusString(err);
    }
#else
    static const char * cublas_get_error_str(const cublasStatus_t err) {
        switch (err) {
            case CUBLAS_STATUS_SUCCESS: return "CUBLAS_STATUS_SUCCESS";
            case CUBLAS_STATUS_NOT_INITIALIZED: return "CUBLAS_STATUS_NOT_INITIALIZED";
            case CUBLAS_STATUS_ALLOC_FAILED: return "CUBLAS_STATUS_ALLOC_FAILED";
            case CUBLAS_STATUS_INVALID_VALUE: return "CUBLAS_STATUS_INVALID_VALUE";
            case CUBLAS_STATUS_ARCH_MISMATCH: return "CUBLAS_STATUS_ARCH_MISMATCH";
            case CUBLAS_STATUS_MAPPING_ERROR: return "CUBLAS_STATUS_MAPPING_ERROR";
            case CUBLAS_STATUS_EXECUTION_FAILED: return "CUBLAS_STATUS_EXECUTION_FAILED";
            case CUBLAS_STATUS_INTERNAL_ERROR: return "CUBLAS_STATUS_INTERNAL_ERROR";
            case CUBLAS_STATUS_NOT_SUPPORTED: return "CUBLAS_STATUS_NOT_SUPPORTED";
            default: return "unknown error";
        }
    }
#endif // CUDART_VERSION >= 12000 || defined(GGML_USE_HGGC)

#define CUBLAS_CHECK(err) CUDA_CHECK_GEN(err, CUBLAS_STATUS_SUCCESS, cublas_get_error_str)

#ifdef GGML_USE_NCCL
#define NCCL_CHECK(err) CUDA_CHECK_GEN(err, ncclSuccess, ncclGetErrorString)
#endif // GGML_USE_NCCL

#if !defined(GGML_USE_HIP) && !defined(GGML_CUDA_NO_VMM)
static const char * cu_get_error_str(CUresult err) {
    const char * err_str;
    cuGetErrorString(err, &err_str);
    return err_str;
}
#define CU_CHECK(err) CUDA_CHECK_GEN(err, CUDA_SUCCESS, cu_get_error_str)
#endif

// Checks whether the tensor's base data pointer and higher-dimensional strides are byte-aligned to `alignment` bytes.
static bool ggml_cuda_is_aligned(const ggml_tensor * tensor, const size_t alignment) {
    GGML_ASSERT(tensor != nullptr);
    return (reinterpret_cast<uintptr_t>(tensor->data) % alignment) == 0 &&
           tensor->nb[1] % alignment == 0 &&
           tensor->nb[2] % alignment == 0 &&
           tensor->nb[3] % alignment == 0;
}

static bool ggml_cuda_is_view_or_noop(const ggml_tensor * t) {
    return ggml_is_empty(t) || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_TRANSPOSE ||
           t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_NONE;
}

struct ggml_cuda_device_info {
    int device_count;           // number of (possibly virtual) devices exposed to the rest of ggml
    int physical_device_count;  // number of physical CUDA devices actually present
    int driver_version;         // can be older than CUDART_VERSION; 0 with HIP and MUSA
    int runtime_version;        // 0 with HIP and MUSA

    struct cuda_device_info {
        int     cc;                             // compute capability
        int     nsm;                            // number of streaming multiprocessors
        size_t  smpb;                           // max. shared memory per block
        size_t  smpbo;                          // max. shared memory per block (with opt-in)
        bool    integrated;                     // Device is integrated as opposed to discrete
        enum ggml_backend_dev_type type;        // GPU or IGPU, from cudaDeviceProp::integrated
        bool    vmm;                            // virtual memory support
        size_t  vmm_granularity;                // granularity of virtual memory
        size_t  total_vram;
        int     warp_size;                      // Number of threads in a dispatch
        bool    supports_cooperative_launch;    // whether cooperative launch is supported
        bool    prefer_fp32_acc;                // prefer BF16 inputs with FP32 accumulation for quantized cuBLAS
        int     physical_device;                // backing physical CUDA device for this (virtual) device
        int     physical_share_count;           // number of (virtual) devices sharing this device's physical GPU
        bool    has_tensor_cores = true;        // false on Turing GPUs without tensor cores (GTX 16xx, MX450)
        int     virtual_index;                  // index of this (virtual) device among those sharing its physical GPU
    };

    cuda_device_info devices[GGML_CUDA_MAX_DEVICES] = {};

    std::array<float, GGML_CUDA_MAX_DEVICES> default_tensor_split = {};
};

const ggml_cuda_device_info & ggml_cuda_info();

bool ggml_cuda_pool_debug_enabled();

struct ggml_cuda_pool {
    virtual ~ggml_cuda_pool() = default;

    virtual void * alloc(size_t size, size_t * actual_size) = 0;
    virtual void free(void * ptr, size_t size) = 0;
};

template<typename T>
struct ggml_cuda_pool_alloc {
    ggml_cuda_pool * pool = nullptr;
    T * ptr = nullptr;
    size_t actual_size = 0;

    ggml_cuda_pool_alloc() = default;

    explicit ggml_cuda_pool_alloc(ggml_cuda_pool & pool) : pool(&pool) {
    }

    ggml_cuda_pool_alloc(ggml_cuda_pool & pool, size_t size) : pool(&pool) {
        alloc(size);
    }

    ~ggml_cuda_pool_alloc() {
        if (ptr != nullptr) {
            pool->free(ptr, actual_size);
        }
    }

    // size is in number of elements
    T * alloc(size_t size) {
        GGML_ASSERT(pool != nullptr);
        GGML_ASSERT(ptr == nullptr);
        ptr = (T *) pool->alloc(size * sizeof(T), &this->actual_size);
        return ptr;
    }

    T * alloc(ggml_cuda_pool & pool, size_t size) {
        this->pool = &pool;
        return alloc(size);
    }

    T * get() {
        return ptr;
    }

    ggml_cuda_pool_alloc(const ggml_cuda_pool_alloc &) = delete;
    ggml_cuda_pool_alloc(ggml_cuda_pool_alloc &&) = delete;
    ggml_cuda_pool_alloc& operator=(const ggml_cuda_pool_alloc &) = delete;
    ggml_cuda_pool_alloc& operator=(ggml_cuda_pool_alloc &&) = delete;
};


// backend interface

struct ggml_tensor_extra_gpu {
    void * data_device[GGML_CUDA_MAX_DEVICES]; // 1 pointer for each device for split tensors
    cudaEvent_t events[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS]; // events for synchronizing multiple GPUs
};


#if (defined(GGML_CUDA_USE_GRAPHS) || defined(GGML_HIP_GRAPHS)) || defined(GGML_MUSA_GRAPHS)
#define USE_CUDA_GRAPH
#endif

// defined in graph.cuh
struct ggml_cuda_graph;
struct ggml_cuda_stream_context;

// defined in internal-ops.cuh
struct ggml_cuda_internal_async;

// [TAG_CONVERT_SCRATCH]
// A producer node can also write its output converted to another type, for the matmuls that read it (now: q8_1 rows of a fused RMS_NORM -> MUL for MMVQ).
// graph_optimize reserves the scratch with add_scratch. producer->extra points to the scratch, scratch->extra points back to the producer.
// The producer sets the op_params of the scratch when it writes converted rows. They are cleared at the end of the graph_compute call that wrote them: graph_optimize only sees the producer's split, so the scratch is freed after the last reader in that split and must not be read from a later split or evaluation.
enum ggml_cuda_convert_param {
    GGML_CUDA_CONVERT_PARAM_NROWS = 0, // rows written in the current graph_compute call, 0: none
    GGML_CUDA_CONVERT_PARAM_TYPE  = 1, // ggml_type of the rows
};

// the convert scratch of a producer, or nullptr; only the MUL of a fused RMS_NORM -> MUL has one
static inline ggml_tensor * ggml_cuda_convert_scratch(const ggml_tensor * producer) {
    if (producer->op != GGML_OP_MUL || producer->extra == nullptr) {
        return nullptr;
    }
    ggml_tensor * scratch = (ggml_tensor *) producer->extra;
    GGML_ASSERT(scratch->op == GGML_OP_NONE && scratch->type == GGML_TYPE_I8 && scratch->extra == producer && "extra of a MUL must be its convert scratch");
    return scratch;
}

struct ggml_backend_cuda_context {
    int device;
    std::string name;
    cudaEvent_t copy_event = nullptr;

    cudaStream_t streams[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS] = {};
    cublasHandle_t cublas_handles[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS] = {};
    void * cublas_workspaces[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS] = {};
    size_t cublas_workspace_sizes[GGML_CUDA_MAX_DEVICES] = {};
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080
    cublasLtHandle_t cublaslt_handles[GGML_CUDA_MAX_DEVICES] = {};
#endif

    int curr_stream_no = 0;

    // [TAG_CONVERT_SCRATCH] convert scratches written in the current graph_compute call
    std::vector<ggml_tensor *> convert_written;

    // at the producer: nrows rows of type were written to the scratch
    void convert_scratch_set(ggml_tensor * scratch, const int64_t nrows, const ggml_type type) {
        GGML_ASSERT(nrows > 0 && nrows <= INT32_MAX);
        ggml_set_op_params_i32(scratch, GGML_CUDA_CONVERT_PARAM_NROWS, (int32_t) nrows);
        ggml_set_op_params_i32(scratch, GGML_CUDA_CONVERT_PARAM_TYPE,  (int32_t) type);
        convert_written.push_back(scratch);
    }

    // at the end of graph_compute: the rows are not valid outside the call that wrote them
    void convert_scratch_clear() {
        for (ggml_tensor * scratch : convert_written) {
            memset(scratch->op_params, 0, sizeof(scratch->op_params));
        }
        convert_written.clear();
    }

    static constexpr size_t FP4_SCRATCH_MAX_SUB = 8 * 2048;
    uint4 * fp4_yq_scratch = nullptr;
    float * fp4_yd_scratch = nullptr;
    const ggml_tensor * fp4_packed_node = nullptr;
    const void        * fp4_packed_data = nullptr;
    bool                fp4_packed_col_scaled = false;

    // 2-slot LRU cache for MMVQ quantized src1 (Q8_1) across shared-input projections.
    static constexpr int    Q8_1_CACHE_SLOTS      = 2;
    static constexpr size_t Q8_1_CACHE_SLOT_BYTES = 256 * 1024;

    // Pinned host staging ring for small async H2D inputs (<= 64 KiB) to avoid host-blocking sync before graph launch.
    static constexpr size_t HOST_STAGE_CAP     = 16 * 1024 * 1024;
    static constexpr size_t HOST_STAGE_MAX_CPY =  4 * 1024 * 1024;
    char * host_stage_buf = nullptr;
    size_t host_stage_off = 0;
    struct q8_1_cache_slot {
        const void * src_data   = nullptr;
        size_t       src_nbytes = 0;
        ggml_type    src_type   = GGML_TYPE_COUNT;
        int64_t      ne10       = 0;
        int64_t      n_rows     = 0;
        uint64_t     tick       = 0;
    };
    char *          q8_1_cache_buf = nullptr;
    q8_1_cache_slot q8_1_cache[Q8_1_CACHE_SLOTS];
    uint64_t        q8_1_cache_tick = 0;

    // NV130 small-M F16 GEMV split-K & MoE router workspace (2048 floats = 256 experts x 8 tokens).
    static constexpr int MMVF_SPLITK_SK = 20;
    static constexpr int MMVF_SPLITK_MAX_M = 4;
    static constexpr int MMVF_SPLITK_MAX_N = 8;
    static constexpr int MMVF_SPLITK_WS_FLOATS = 2048;
    float * mmvf_splitk_ws = nullptr;
    int   * mmvf_splitk_retire = nullptr;

    // Cross-subgraph deferred P2P AllReduce add state (small-P2P FP16 wire).
    struct ggml_cuda_ar_pending {
        float      * loc      = nullptr;
        const half * peer     = nullptr;
        half       * clr_peer = nullptr; // previous Lamport slot to reset to -0.0 (0x8000)
        int64_t      ne       = 0;
        int          slot     = -1;
        bool         consumed = false;
        bool         lamport  = false;   // true => spin-wait peer != 0x8000 (zero cudaEvent)
    };
    ggml_cuda_ar_pending ar_pending;

    // Armed epilogue P2P AllReduce push target for the final GEMV of a subgraph.
    struct ggml_cuda_ar_push_target {
        const ggml_tensor * node   = nullptr;
        half              * peer   = nullptr;
        int64_t             ne     = 0;
        int                 slot   = -1;
        bool                pushed = false;
    };
    ggml_cuda_ar_push_target ar_push;

    // NV130 multi-CTA scratch: [0..31] add_rms_norm_mul_mcta, [32..127] gdn_conv QK-retire counters.
    static constexpr int MCTA_CNT_SLOTS   = 128;
    static constexpr int MCTA_PART_FLOATS = 256;
    unsigned * mcta_cnt  = nullptr;
    float    * mcta_part = nullptr;

    // 1-slot lazy cache for NV130 Path 4 FP16-converted src1 across shared-input projections.
    static constexpr size_t FP4_X_F16_CACHE_MAX_BYTES = 24 * 1024 * 1024;
    half *       fp4_x_f16_buf        = nullptr;
    size_t       fp4_x_f16_cap_bytes  = 0;
    const void * fp4_x_f16_src_data   = nullptr;
    size_t       fp4_x_f16_src_nbytes = 0;
    int          fp4_x_f16_nc         = 0;
    int          fp4_x_f16_k          = 0;
    int          fp4_x_f16_lds        = 0;
    uint64_t     fp4_x_f16_tick       = 0;

    // 2-slot LRU cache for NV130 packed-Y activations (y16 for Q4_K/Q5_K/Q6_K/IQ4_XS, q8_0_h2 for Q8_0 small-N).
    static constexpr int    Y_PACK_CACHE_SLOTS      = 2;
    static constexpr size_t Y_PACK_CACHE_SLOT_BYTES = 256 * 1024;
    enum y_pack_fmt : uint8_t {
        Y_PACK_FMT_NONE         = 0,
        Y_PACK_FMT_Y16          = 1,
        Y_PACK_FMT_Q8_0_H2      = 2,
        Y_PACK_FMT_REGY_KC256   = 3,
        Y_PACK_FMT_REGY_KC512   = 4,
        Y_PACK_FMT_FP4_REGY_256 = 5,
        Y_PACK_FMT_FP4_REGY_512 = 6,
        Y_PACK_FMT_FQ4_EO       = 7,
        Y_PACK_FMT_FQ4_REGY_SUB = 8,
        Y_PACK_FMT_FQ4_REGY     = 9,
    };
    struct y_pack_cache_slot {
        const void * src_data   = nullptr;
        size_t       src_nbytes = 0;
        y_pack_fmt   fmt        = Y_PACK_FMT_NONE;
        int64_t      ne10       = 0;
        int64_t      n_y_rows   = 0;
        int64_t      ne11       = 0;
        int64_t      nb11       = 0;
        int64_t      nb12       = 0;
        size_t       yh_bytes   = 0; // aligned offset of Yds inside slot buffer
        uint64_t     tick       = 0;
    };
    char *            y_pack_cache_buf = nullptr;
    y_pack_cache_slot y_pack_cache[Y_PACK_CACHE_SLOTS];
    uint64_t          y_pack_cache_tick = 0;

    // Precomputed shared-expert gate+up+SwiGLU + scalar gate state produced by fused router+shexp_gu.
    struct shexp_pre_state {
        bool         valid          = false;
        const void * x_data         = nullptr;
        const void * w_up_p         = nullptr;
        const void * w_gate_p       = nullptr;
        const void * w_sg_data      = nullptr;
        const void * weights_data   = nullptr;
        int64_t      M_sh           = 0;
        int64_t      K              = 0;
        int          n_exp          = 0;
        const float * shexp_h       = nullptr;
        const float * gate_scalar   = nullptr;
        const float * weights_bak   = nullptr;
    };
    shexp_pre_state shexp_pre;

    void q8_1_cache_clear() {
        fp4_x_f16_src_data = nullptr;
        shexp_pre.valid    = false;
        for (int s = 0; s < Q8_1_CACHE_SLOTS; ++s) {
            q8_1_cache[s].src_data = nullptr;
        }
        for (int s = 0; s < Y_PACK_CACHE_SLOTS; ++s) {
            y_pack_cache[s].src_data = nullptr;
        }
    }

    void y_pack_cache_invalidate_tensor(const ggml_tensor * t) {
        if (y_pack_cache_buf == nullptr || t == nullptr || t->data == nullptr) {
            return;
        }
        const ggml_tensor * base = t->view_src ? t->view_src : t;
        const uintptr_t b0 = reinterpret_cast<uintptr_t>(base->data);
        const uintptr_t b1 = b0 + ggml_nbytes(base);
        for (int s = 0; s < Y_PACK_CACHE_SLOTS; ++s) {
            if (y_pack_cache[s].src_data != nullptr) {
                const uintptr_t a0 = reinterpret_cast<uintptr_t>(y_pack_cache[s].src_data);
                const uintptr_t a1 = a0 + y_pack_cache[s].src_nbytes;
                if (a0 < b1 && b0 < a1) {
                    y_pack_cache[s].src_data = nullptr;
                }
            }
        }
    }

    // Lookup matching packed-Y slot; on miss, return false (caller may alloc).
    bool y_pack_cache_find(
            const void * src_data, y_pack_fmt fmt, int64_t ne10, int64_t n_y_rows,
            int64_t ne11, int64_t nb11, int64_t nb12,
            const void * & yh_out, const float2 * & yds_out) {
        if (y_pack_cache_buf == nullptr || curr_stream_no != 0) {
            return false;
        }
        // Normalize unused stride dimensions so producer/consumer keys match identically.
        const int64_t key_nb11 = (ne11 > 1) ? nb11 : 0;
        const int64_t key_nb12 = (n_y_rows > ne11) ? nb12 : 0;
        for (int s = 0; s < Y_PACK_CACHE_SLOTS; ++s) {
            auto & slot = y_pack_cache[s];
            if (slot.src_data == src_data && slot.fmt == fmt &&
                    slot.ne10 == ne10 && slot.n_y_rows == n_y_rows &&
                    slot.ne11 == ne11 && slot.nb11 == key_nb11 && slot.nb12 == key_nb12) {
                slot.tick = ++y_pack_cache_tick;
                char * base = y_pack_cache_buf + (size_t) s * Y_PACK_CACHE_SLOT_BYTES;
                yh_out  = base;
                yds_out = reinterpret_cast<const float2 *>(base + slot.yh_bytes);
                return true;
            }
        }
        return false;
    }

    // Reserve LRU slot for writing packed-Y; returns false if payload exceeds slot bytes.
    bool y_pack_cache_reserve(
            const ggml_tensor * src_t, const void * key_data, y_pack_fmt fmt,
            int64_t ne10, int64_t n_y_rows, int64_t ne11, int64_t nb11, int64_t nb12,
            size_t yh_bytes, size_t yds_bytes,
            int & slot_out, void * & yh_out, float2 * & yds_out) {
        if (y_pack_cache_buf == nullptr || curr_stream_no != 0) {
            return false;
        }
        const size_t yh_off = (yh_bytes + 15) & ~size_t(15);
        if (yh_off + yds_bytes > Y_PACK_CACHE_SLOT_BYTES) {
            return false;
        }
        const int64_t key_nb11 = (ne11 > 1) ? nb11 : 0;
        const int64_t key_nb12 = (n_y_rows > ne11) ? nb12 : 0;
        int lru = 0;
        for (int s = 0; s < Y_PACK_CACHE_SLOTS; ++s) {
            const auto & slot = y_pack_cache[s];
            if (slot.src_data == nullptr ||
                    (y_pack_cache[lru].src_data != nullptr && slot.tick < y_pack_cache[lru].tick)) {
                lru = s;
            }
        }
        char * base = y_pack_cache_buf + (size_t) lru * Y_PACK_CACHE_SLOT_BYTES;
        const size_t src_span = src_t ? ggml_nbytes(src_t) : 0;
        // Guard non-contiguous strides: cover the full accessed span from key_data.
        size_t span = src_span;
        if (n_y_rows > 0 && ne11 > 0) {
            const int64_t n_tok = n_y_rows / ne11;
            const size_t s_row = (ne11 > 1 ? (size_t) (ne11 - 1) * (size_t) key_nb11 : 0) +
                                 (n_tok > 1 ? (size_t) (n_tok - 1) * (size_t) key_nb12 : 0) +
                                 (size_t) ne10 * sizeof(float);
            if (s_row > span) span = s_row;
        }
        auto & slot     = y_pack_cache[lru];
        slot.src_data   = key_data;
        slot.src_nbytes = span;
        slot.fmt        = fmt;
        slot.ne10       = ne10;
        slot.n_y_rows   = n_y_rows;
        slot.ne11       = ne11;
        slot.nb11       = key_nb11;
        slot.nb12       = key_nb12;
        slot.yh_bytes   = yh_off;
        slot.tick       = ++y_pack_cache_tick;
        slot_out        = lru;
        yh_out          = base;
        yds_out         = reinterpret_cast<float2 *>(base + yh_off);
        return true;
    }

    half * fp4_x_f16_cache_reserve(const void * src_data, size_t src_nbytes, int nc, int k, int lds) {
        if (curr_stream_no != 0 || src_data == nullptr || nc <= 0 || k <= 0 || lds < k) {
            return nullptr;
        }
        const size_t need = (size_t) nc * (size_t) lds * sizeof(half);
        if (need == 0 || need > FP4_X_F16_CACHE_MAX_BYTES) {
            return nullptr;
        }
        if (need > fp4_x_f16_cap_bytes) {
            cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(stream(), &cap_st) != cudaSuccess || cap_st != cudaStreamCaptureStatusNone) {
                return nullptr;
            }
            size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || free_b < need + (384ULL << 20)) {
                return nullptr;
            }
            if (fp4_x_f16_buf != nullptr) {
                CUDA_CHECK(cudaFree(fp4_x_f16_buf));
                fp4_x_f16_buf = nullptr;
                fp4_x_f16_cap_bytes = 0;
            }
            if (cudaMalloc(&fp4_x_f16_buf, need) != cudaSuccess) {
                fp4_x_f16_buf = nullptr;
                return nullptr;
            }
            fp4_x_f16_cap_bytes = need;
        }
        fp4_x_f16_src_data   = src_data;
        fp4_x_f16_src_nbytes = src_nbytes;
        fp4_x_f16_nc         = nc;
        fp4_x_f16_k          = k;
        fp4_x_f16_lds        = lds;
        ++fp4_x_f16_tick;
        return fp4_x_f16_buf;
    }

    void fp4_x_f16_cache_invalidate_tensor(const ggml_tensor * t) {
        if (fp4_x_f16_src_data == nullptr || t == nullptr || t->data == nullptr) {
            return;
        }
        const ggml_tensor * base = t->view_src ? t->view_src : t;
        const uintptr_t b0 = reinterpret_cast<uintptr_t>(base->data);
        const uintptr_t b1 = b0 + ggml_nbytes(base);
        const uintptr_t a0 = reinterpret_cast<uintptr_t>(fp4_x_f16_src_data);
        const uintptr_t a1 = a0 + fp4_x_f16_src_nbytes;
        if (a0 < b1 && b0 < a1) {
            fp4_x_f16_src_data = nullptr;
        }
    }

    void q8_1_cache_invalidate_tensor(const ggml_tensor * t) {
        fp4_x_f16_cache_invalidate_tensor(t);
        y_pack_cache_invalidate_tensor(t);
        if (q8_1_cache_buf == nullptr || t == nullptr || t->data == nullptr) {
            return;
        }
        const ggml_tensor * base = t->view_src ? t->view_src : t;
        const uintptr_t b0 = reinterpret_cast<uintptr_t>(base->data);
        const uintptr_t b1 = b0 + ggml_nbytes(base);
        for (int s = 0; s < Q8_1_CACHE_SLOTS; ++s) {
            if (q8_1_cache[s].src_data != nullptr) {
                const uintptr_t a0 = reinterpret_cast<uintptr_t>(q8_1_cache[s].src_data);
                const uintptr_t a1 = a0 + q8_1_cache[s].src_nbytes;
                if (a0 < b1 && b0 < a1) {
                    q8_1_cache[s].src_data = nullptr;
                }
            }
        }
    }


#ifdef USE_CUDA_GRAPH
    // Map from first_node_ptr to cuda_graph - allows multiple graphs per context
    // when the computation is split across CPU/GPU (e.g., with --n-cpu-moe)
    std::unordered_map<const void *, std::unique_ptr<ggml_cuda_graph>> cuda_graphs;

    int64_t next_graph_eviction_time = 0;
    int64_t last_graph_use_time = 0;

    // defined in ggml-cuda.cu, which includes graph.cuh
    ggml_cuda_graph * cuda_graph(const void * first_node_ptr, int64_t time_now = ggml_time_us());

    // Check if any CUDA graph is enabled for this context (used by kernels that need to know
    // if graphs are in use without having access to the specific graph key)
    bool any_cuda_graph_enabled() const;

    // Check if any CUDA graph has an instance for this context
    bool any_cuda_graph_has_instance() const;
#endif // USE_CUDA_GRAPH

    explicit ggml_backend_cuda_context(int device);

    std::unique_ptr<ggml_cuda_stream_context> concurrent_stream_context;
    std::unique_ptr<ggml_cuda_internal_async> internal_async;

    ~ggml_backend_cuda_context();

    cudaStream_t stream(int device, int stream) {
        if (streams[device][stream] == nullptr) {
            ggml_cuda_set_device(device);
            CUDA_CHECK(cudaStreamCreateWithFlags(&streams[device][stream], cudaStreamNonBlocking));
        }
        return streams[device][stream];
    }

    cudaStream_t stream() { return stream(device, curr_stream_no); }

    ggml_cuda_stream_context & stream_context() { return *concurrent_stream_context; }

    cublasHandle_t cublas_handle() {
        if (cublas_handles[device][curr_stream_no] == nullptr) {
            ggml_cuda_set_device(device);
            CUBLAS_CHECK(cublasCreate(&cublas_handles[device][curr_stream_no]));
            CUBLAS_CHECK(cublasSetMathMode(cublas_handles[device][curr_stream_no], CUBLAS_TF32_TENSOR_OP_MATH));
            CUBLAS_CHECK(cublasSetStream(cublas_handles[device][curr_stream_no], stream()));
#if (defined(GGML_USE_HIP) && HIP_VERSION >= 70000000) || (!defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC) && (CUBLAS_VER_MAJOR > 11 || (CUBLAS_VER_MAJOR == 11 && CUBLAS_VER_MINOR >= 2)))
            if (cublas_workspace_sizes[device] == 0) {
#if defined(GGML_USE_HIP)
                cublas_workspace_sizes[device] = 32 * 1024 * 1024;
#else
                const int cc = ggml_cuda_info().devices[device].cc;
                cublas_workspace_sizes[device] = (cc >= GGML_CUDA_CC_HOPPER) ? 32 * 1024 * 1024 : 4 * 1024 * 1024;
#endif
            }
            CUDA_CHECK(cudaMalloc(&cublas_workspaces[device][curr_stream_no], cublas_workspace_sizes[device]));
            CUBLAS_CHECK(cublasSetWorkspace(cublas_handles[device][curr_stream_no], cublas_workspaces[device][curr_stream_no], cublas_workspace_sizes[device]));
#endif
        }
        return cublas_handles[device][curr_stream_no];
    }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080
    cublasLtHandle_t cublaslt_handle() {
        if (cublaslt_handles[device] == nullptr) {
            ggml_cuda_set_device(device);
            CUBLAS_CHECK(cublasLtCreate(&cublaslt_handles[device]));
        }
        return cublaslt_handles[device];
    }
#endif

    // pool
    std::unique_ptr<ggml_cuda_pool> pools[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS];

    static std::unique_ptr<ggml_cuda_pool> new_pool_for_device(ggml_backend_cuda_context & ctx, int device, int stream_no);

    ggml_cuda_pool & pool(int device) {
        if (pools[device][curr_stream_no] == nullptr) {
            pools[device][curr_stream_no] = new_pool_for_device(*this, device, curr_stream_no);
        }
        return *pools[device][curr_stream_no];
    }

    ggml_cuda_pool & pool() {
        return pool(device);
    }
};
