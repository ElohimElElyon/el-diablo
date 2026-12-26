#include "ggml.h"
#include "ggml-impl.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-alloc.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

// Input tensors marked with these op_params values split like the model output weight.
static constexpr int32_t GGML_META_SPLIT_LIKE_MAGIC0 = 0x4d455441; // "META"
static constexpr int32_t GGML_META_SPLIT_LIKE_MAGIC1 = 0x53504c54; // "SPLT"

struct ggml_backend_meta_device;
struct ggml_backend_meta_buffer_type;
struct ggml_backend_meta_buffer;
struct ggml_backend_meta;

const char * ggml_backend_meta_split_axis_name(enum ggml_backend_meta_split_axis split_axis) {
    switch (split_axis) {
        case GGML_BACKEND_SPLIT_AXIS_0:
            return "0";
        case GGML_BACKEND_SPLIT_AXIS_1:
            return "1";
        case GGML_BACKEND_SPLIT_AXIS_2:
            return "2";
        case GGML_BACKEND_SPLIT_AXIS_3:
            return "3";
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED:
            return "MIRRORED";
        case GGML_BACKEND_SPLIT_AXIS_PARTIAL:
            return "PARTIAL";
        case GGML_BACKEND_SPLIT_AXIS_NONE:
            return "NONE";
        case GGML_BACKEND_SPLIT_AXIS_UNKNOWN:
            return "UNKNOWN";
        default:
            GGML_ABORT("fatal error");
    }
}

//
// meta backend device
//

struct ggml_backend_meta_device_context {
    std::vector<ggml_backend_dev_t>     simple_devs;
    ggml_backend_meta_get_split_state_t get_split_state;
    void *                              get_split_state_ud;

    std::string name;
    std::string description;

    ggml_backend_meta_device_context(
            std::vector<ggml_backend_dev_t> simple_devs, ggml_backend_meta_get_split_state_t get_split_state, void * get_split_state_ud) :
            simple_devs(std::move(simple_devs)), get_split_state(get_split_state), get_split_state_ud(get_split_state_ud) {
        name        = std::string("Meta(");
        description = std::string("Meta(");
        for (size_t i = 0; i < simple_devs.size(); i++) {
            if (i > 0) {
                name        += ",";
                description += ",";
            }
            name        += ggml_backend_dev_name       (simple_devs[i]);
            description += ggml_backend_dev_description(simple_devs[i]);
        }
        name        += ")";
        description += ")";
    }

    bool operator<(const ggml_backend_meta_device_context & other) const {
        return std::tie(simple_devs, get_split_state, get_split_state_ud)
            < std::tie(other.simple_devs, other.get_split_state, other.get_split_state_ud);
    }
};

static bool ggml_backend_dev_is_meta(ggml_backend_dev_t dev);

static const char * ggml_backend_meta_device_get_name(ggml_backend_dev_t dev) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
    return meta_dev_ctx->name.c_str();
}

static const char * ggml_backend_meta_device_get_description(ggml_backend_dev_t dev) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
    return meta_dev_ctx->description.c_str();
}

static void ggml_backend_meta_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
    *free  = 0;
    *total = 0;
    for (ggml_backend_dev_t dev : meta_dev_ctx->simple_devs) {
        size_t tmp_free, tmp_total;
        ggml_backend_dev_memory(dev, &tmp_free, &tmp_total);
        *free  += tmp_free;
        *total += tmp_total;
    }
}

static enum ggml_backend_dev_type ggml_backend_meta_device_get_type(ggml_backend_dev_t dev) {
    return GGML_BACKEND_DEVICE_TYPE_META;

    GGML_UNUSED(dev);
}

static void ggml_backend_meta_device_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;

    // TODO replace placeholders
    props->name        = ggml_backend_meta_device_get_name(dev);
    props->description = ggml_backend_meta_device_get_description(dev);
    props->type        = ggml_backend_meta_device_get_type(dev);
    props->device_id   = 0;

    ggml_backend_meta_device_get_memory(dev, &props->memory_free, &props->memory_total);

    props->caps = {
        /* .async                 = */ true,
        /* .host_buffer           = */ false, // Not implemented.
        /* .buffer_from_host_ptr  = */ false, // Not implemented.
        /* .events                = */ true,
        /* .mmap_support          = */ true,
        /* .fast_async_host_input = */ true,
    };
    for (ggml_backend_dev_t simple_dev : meta_dev_ctx->simple_devs) {
        ggml_backend_dev_props tmp_props;
        ggml_backend_dev_get_props(simple_dev, &tmp_props);
        props->caps.async                 = props->caps.async                 && tmp_props.caps.async;
        props->caps.host_buffer           = props->caps.host_buffer           && tmp_props.caps.host_buffer;
        props->caps.buffer_from_host_ptr  = props->caps.buffer_from_host_ptr  && tmp_props.caps.buffer_from_host_ptr;
        props->caps.events                = props->caps.events                && tmp_props.caps.events;
        props->caps.mmap_support          = props->caps.mmap_support          && tmp_props.caps.mmap_support;
        props->caps.fast_async_host_input = props->caps.fast_async_host_input && tmp_props.caps.fast_async_host_input;
    }
}

static ggml_backend_t ggml_backend_meta_device_init_backend(ggml_backend_dev_t dev, const char * params);

static ggml_backend_buffer_type_t ggml_backend_meta_device_get_buffer_type(ggml_backend_dev_t dev);

static ggml_backend_buffer_type_t ggml_backend_meta_device_get_host_buffer_type(ggml_backend_dev_t dev);

static bool ggml_backend_meta_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    if (ggml_flash_attn_ext_has_bias(op)) {
        return false;
    }

    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
    return std::all_of(meta_dev_ctx->simple_devs.begin(), meta_dev_ctx->simple_devs.end(),
        [op](ggml_backend_dev_t simple_dev) { return ggml_backend_dev_supports_op(simple_dev, op); });
}

static bool ggml_backend_meta_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    ggml_backend_dev_t dev_buft = ggml_backend_buft_get_device(buft);
    if (!ggml_backend_dev_is_meta(dev_buft)) {
        return false;
    }
    const ggml_backend_meta_device_context * meta_dev_ctx      = (const ggml_backend_meta_device_context *) dev->context;
    const ggml_backend_meta_device_context * meta_buft_dev_ctx = (const ggml_backend_meta_device_context *) dev_buft->context;
    if (meta_dev_ctx->simple_devs.size() != meta_buft_dev_ctx->simple_devs.size()) {
        return false;
    }
    for (size_t i = 0; i < meta_dev_ctx->simple_devs.size(); i++) {
        if (meta_dev_ctx->simple_devs[i] != meta_buft_dev_ctx->simple_devs[i]) {
            return false;
        }
    }
    return true;
}

struct ggml_backend_meta_event_context {
    std::vector<ggml_backend_event_t> simple_events;
};

static ggml_backend_event_t ggml_backend_meta_device_event_new(ggml_backend_dev_t dev) {
    const ggml_backend_meta_device_context * dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
    const size_t n_devs = dev_ctx->simple_devs.size();
    auto * ev_ctx = new ggml_backend_meta_event_context();
    ev_ctx->simple_events.reserve(n_devs);
    for (size_t j = 0; j < n_devs; ++j) {
        ggml_backend_event_t ev = ggml_backend_event_new(dev_ctx->simple_devs[j]);
        if (ev == nullptr) {
            for (ggml_backend_event_t prev : ev_ctx->simple_events) {
                ggml_backend_event_free(prev);
            }
            delete ev_ctx;
            return nullptr;
        }
        ev_ctx->simple_events.push_back(ev);
    }
    ggml_backend_event_t event = new struct ggml_backend_event;
    event->device  = dev;
    event->context = ev_ctx;
    return event;
}

static void ggml_backend_meta_device_event_free(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);
    auto * ev_ctx = (ggml_backend_meta_event_context *) event->context;
    for (ggml_backend_event_t ev : ev_ctx->simple_events) {
        ggml_backend_event_free(ev);
    }
    delete ev_ctx;
    delete event;
}

static void ggml_backend_meta_device_event_synchronize(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);
    auto * ev_ctx = (ggml_backend_meta_event_context *) event->context;
    for (ggml_backend_event_t ev : ev_ctx->simple_events) {
        ggml_backend_event_synchronize(ev);
    }
}

static const ggml_backend_device_i ggml_backend_meta_device_iface = {
    /* .get_name             = */ ggml_backend_meta_device_get_name,
    /* .get_description      = */ ggml_backend_meta_device_get_description,
    /* .get_memory           = */ ggml_backend_meta_device_get_memory,
    /* .get_type             = */ ggml_backend_meta_device_get_type,
    /* .get_props            = */ ggml_backend_meta_device_get_props,
    /* .init_backend         = */ ggml_backend_meta_device_init_backend,
    /* .get_buffer_type      = */ ggml_backend_meta_device_get_buffer_type,
    /* .get_host_buffer_type = */ ggml_backend_meta_device_get_host_buffer_type,
    /* .buffer_from_host_ptr = */ nullptr,
    /* .supports_op          = */ ggml_backend_meta_device_supports_op,
    /* .supports_buft        = */ ggml_backend_meta_device_supports_buft,
    /* .offload_op           = */ nullptr,
    /* .event_new            = */ ggml_backend_meta_device_event_new,
    /* .event_free           = */ ggml_backend_meta_device_event_free,
    /* .event_synchronize    = */ ggml_backend_meta_device_event_synchronize,
};

static bool ggml_backend_dev_is_meta(ggml_backend_dev_t dev) {
    return dev != nullptr && dev->iface.get_name == ggml_backend_meta_device_iface.get_name;
}

static size_t ggml_backend_meta_dev_n_devs(ggml_backend_dev_t meta_dev) {
    GGML_ASSERT(ggml_backend_dev_is_meta(meta_dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) meta_dev->context;
    return meta_dev_ctx->simple_devs.size();
}

static ggml_backend_dev_t ggml_backend_meta_dev_simple_dev(ggml_backend_dev_t meta_dev, size_t index) {
    GGML_ASSERT(ggml_backend_dev_is_meta(meta_dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) meta_dev->context;
    GGML_ASSERT(index < meta_dev_ctx->simple_devs.size());
    return meta_dev_ctx->simple_devs[index];
}

ggml_backend_dev_t ggml_backend_meta_device(
        ggml_backend_dev_t * devs, size_t n_devs, ggml_backend_meta_get_split_state_t get_split_state, void * get_split_state_ud) {
    GGML_ASSERT(n_devs <= GGML_BACKEND_META_MAX_DEVICES);
    // TODO: this is not thread-safe - needs to be fixed
    static std::vector<std::unique_ptr<ggml_backend_meta_device_context>>         ctxs;
    static std::map<ggml_backend_meta_device_context, struct ggml_backend_device> meta_devs;

    std::vector<ggml_backend_dev_t> simple_devs;
    simple_devs.reserve(n_devs);
    for (size_t i = 0; i < n_devs; i++) {
        simple_devs.push_back(devs[i]);
    }
    ggml_backend_meta_device_context ctx(simple_devs, get_split_state, get_split_state_ud);

    {
        auto it = meta_devs.find(ctx);
        if (it != meta_devs.end()) {
            return &it->second;
        }
    }
    ctxs.push_back(std::make_unique<ggml_backend_meta_device_context>(ctx));

    struct ggml_backend_device meta_dev = {
        /*iface  =*/ ggml_backend_meta_device_iface,
        /*reg    =*/ nullptr,
        /*ctx    =*/ ctxs.back().get(),
    };

    auto result = meta_devs.emplace(*ctxs.back(), meta_dev);
    return &result.first->second;
}

//
// meta backend buffer type
//

struct ggml_backend_meta_buffer_type_context {
    std::vector<ggml_backend_buffer_type_t> simple_bufts;

    std::string name;

    ggml_backend_meta_buffer_type_context(std::vector<ggml_backend_buffer_type_t> simple_bufts) : simple_bufts(std::move(simple_bufts)) {
        name = "Meta(";
        for (size_t i = 0; i < simple_bufts.size(); i++) {
            if (i > 0) {
                name += ",";
            }
            name += ggml_backend_buft_name(simple_bufts[i]);
        }
        name += ")";
    }

    bool operator<(const ggml_backend_meta_buffer_type_context & other) const {
        return simple_bufts < other.simple_bufts;
    }
};

static size_t ggml_backend_meta_buft_n_bufts(ggml_backend_buffer_type_t meta_buft) {
    GGML_ASSERT(ggml_backend_buft_is_meta(meta_buft));
    const ggml_backend_meta_buffer_type_context * meta_buft_ctx = (const ggml_backend_meta_buffer_type_context *) meta_buft->context;
    return meta_buft_ctx->simple_bufts.size();
}

static const char * ggml_backend_meta_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(ggml_backend_buft_is_meta(buft));
    const ggml_backend_meta_buffer_type_context * meta_buft_ctx = (const ggml_backend_meta_buffer_type_context *) buft->context;
    return meta_buft_ctx->name.c_str();
}

static ggml_backend_buffer_type_t ggml_backend_meta_buft_simple_buft(ggml_backend_buffer_type_t meta_buft, size_t index) {
    GGML_ASSERT(ggml_backend_buft_is_meta(meta_buft));
    const ggml_backend_meta_buffer_type_context * meta_buft_ctx = (const ggml_backend_meta_buffer_type_context *) meta_buft->context;
    GGML_ASSERT(index < meta_buft_ctx->simple_bufts.size());
    return meta_buft_ctx->simple_bufts[index];
}

static ggml_backend_buffer_t ggml_backend_meta_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size);

static ggml_backend_buffer_t ggml_backend_meta_buffer_type_alloc_buffer_n(ggml_backend_buffer_type_t buft, ggml_tensor ** tensors, int n_tensors);

static size_t ggml_backend_meta_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    const size_t n_simple_bufts = ggml_backend_meta_buft_n_bufts(buft);
    size_t max_alignment = 1;
    for (size_t i = 0; i < n_simple_bufts; i++) {
        const size_t alignment = ggml_backend_buft_get_alignment(ggml_backend_meta_buft_simple_buft(buft, i));
        max_alignment = std::max(max_alignment, alignment);
        GGML_ASSERT(max_alignment % alignment == 0);
    }
    return max_alignment;
}

static size_t ggml_backend_meta_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {
    const size_t n_simple_bufts = ggml_backend_meta_buft_n_bufts(buft);
    size_t max_size = SIZE_MAX;
    for (size_t i = 0; i < n_simple_bufts; i++) {
        max_size = std::min(max_size, ggml_backend_buft_get_max_size(ggml_backend_meta_buft_simple_buft(buft, i)));
    }
    return max_size;
}

static struct ggml_backend_meta_split_state ggml_backend_meta_get_split_state(const struct ggml_tensor * tensor, bool assume_sync);

static size_t ggml_backend_meta_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    const size_t n_simple_bufts = ggml_backend_meta_buft_n_bufts(buft);
    size_t max_alloc_size = 0;

    // For split FLASH_ATTN_EXT, query each sub-device with its local Q/K/V head slice
    // so backends do not over-reserve full-model F16 KV scratch on every GPU.
    bool split_fa = false;
    ggml_backend_meta_split_state ss_k = {}, ss_v = {};
    if (tensor->op == GGML_OP_FLASH_ATTN_EXT && n_simple_bufts > 1) {
        const ggml_tensor * Q = tensor->src[0];
        const ggml_tensor * K = tensor->src[1];
        const ggml_tensor * V = tensor->src[2];
        auto find_root = [](const ggml_tensor * t) -> const ggml_tensor * {
            while (t && t->view_src) {
                t = t->view_src;
            }
            return t;
        };
        const ggml_tensor * kr = find_root(K);
        const ggml_tensor * vr = find_root(V);
        if (Q && K && V && kr && vr &&
                kr->buffer && ggml_backend_buffer_is_meta(kr->buffer) &&
                vr->buffer && ggml_backend_buffer_is_meta(vr->buffer) &&
                K->ne[2] > 0 && V->ne[2] > 0) {
            ss_k = ggml_backend_meta_get_split_state(kr, true);
            ss_v = ggml_backend_meta_get_split_state(vr, true);
            if (ss_k.axis == GGML_BACKEND_SPLIT_AXIS_0 && ss_k.n_segments == 1 &&
                    ss_v.axis == GGML_BACKEND_SPLIT_AXIS_0 && ss_v.n_segments == 1 &&
                    kr->ne[0] == K->ne[0] * K->ne[2] && vr->ne[0] == V->ne[0] * V->ne[2] &&
                    K->ne[3] == 1 && V->ne[3] == 1) {
                // Reshaped KV cache [n_head_kv * d, n_kv] -> permuted [d, n_kv, n_head_kv].
                bool ok = true;
                for (size_t i = 0; i < n_simple_bufts; ++i) {
                    const int64_t wk = ss_k.ne[i] * ss_k.nr[0];
                    const int64_t wv = ss_v.ne[i] * ss_v.nr[0];
                    if (wk % K->ne[0] != 0 || wv % V->ne[0] != 0) {
                        ok = false;
                        break;
                    }
                    ss_k.ne[i] = wk / K->ne[0];
                    ss_v.ne[i] = wv / V->ne[0];
                }
                if (ok) {
                    ss_k.axis = GGML_BACKEND_SPLIT_AXIS_2;
                    ss_v.axis = GGML_BACKEND_SPLIT_AXIS_2;
                    ss_k.nr[0] = 1;
                    ss_v.nr[0] = 1;
                    split_fa = true;
                }
            } else if (ss_k.axis == GGML_BACKEND_SPLIT_AXIS_2 && ss_k.n_segments == 1 &&
                    ss_v.axis == GGML_BACKEND_SPLIT_AXIS_2 && ss_v.n_segments == 1 &&
                    K->ne[2] == kr->ne[2] && V->ne[2] == vr->ne[2]) {
                split_fa = true;
            }
        }
    }

    for (size_t i = 0; i < n_simple_bufts; i++) {
        size_t alloc_size = 0;
        if (split_fa &&
                (tensor->src[0]->ne[2] * (ss_k.ne[i] * ss_k.nr[0])) % tensor->src[1]->ne[2] == 0) {
            ggml_tensor q_local   = *tensor->src[0];
            ggml_tensor k_local   = *tensor->src[1];
            ggml_tensor v_local   = *tensor->src[2];
            ggml_tensor dst_local = *tensor;
            k_local.ne[2]   = ss_k.ne[i] * ss_k.nr[0];
            v_local.ne[2]   = ss_v.ne[i] * ss_v.nr[0];
            q_local.ne[2]   = (tensor->src[0]->ne[2] * k_local.ne[2]) / tensor->src[1]->ne[2];
            dst_local.ne[1] = q_local.ne[2];
            if (tensor->src[2]->view_src == tensor->src[1]) {
                v_local.view_src = &k_local;
            }
            dst_local.src[0] = &q_local;
            dst_local.src[1] = &k_local;
            dst_local.src[2] = &v_local;
            alloc_size = ggml_backend_buft_get_alloc_size(ggml_backend_meta_buft_simple_buft(buft, i), &dst_local);
            // Keep at least the full meta tensor byte size so ggml_gallocr_free_extra_space
            // (parent_size >= node_size) cannot assert when a view/alias reuses this slot.
            alloc_size = std::max(alloc_size, ggml_nbytes(tensor));
        } else {
            alloc_size = ggml_backend_buft_get_alloc_size(ggml_backend_meta_buft_simple_buft(buft, i), tensor);
        }
        max_alloc_size = std::max(max_alloc_size, alloc_size);
    }
    return max_alloc_size;
}

static bool ggml_backend_meta_buffer_type_is_host(ggml_backend_buffer_type_t buft) {
    const size_t n_simple_bufts = ggml_backend_meta_buft_n_bufts(buft);
    for (size_t i = 0; i < n_simple_bufts; i++) {
        if (!ggml_backend_buft_is_host(ggml_backend_meta_buft_simple_buft(buft, i))) {
            return false;
        }
    }
    return true;
}

static const struct ggml_backend_buffer_type_i ggml_backend_meta_buffer_type_iface = {
    /* .get_name            = */ ggml_backend_meta_buffer_type_get_name,
    /* .alloc_buffer        = */ ggml_backend_meta_buffer_type_alloc_buffer,
    /* .alloc_buffer_n      = */ ggml_backend_meta_buffer_type_alloc_buffer_n,
    /* .get_alignment       = */ ggml_backend_meta_buffer_type_get_alignment,
    /* .get_max_size        = */ ggml_backend_meta_buffer_type_get_max_size,
    /* .get_alloc_size      = */ ggml_backend_meta_buffer_type_get_alloc_size,
    /* .get_alloc_size_n    = */ NULL,
    /* .is_host             = */ ggml_backend_meta_buffer_type_is_host,
};

bool ggml_backend_buft_is_meta(ggml_backend_buffer_type_t buft) {
    return buft != nullptr && buft->iface.get_name == ggml_backend_meta_buffer_type_iface.get_name;
}

static ggml_backend_buffer_type_t ggml_backend_meta_device_get_buffer_type(ggml_backend_dev_t dev) {
    static std::map<ggml_backend_dev_t, struct ggml_backend_buffer_type> meta_bufts;
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    {
        auto it = meta_bufts.find(dev);
        if (it != meta_bufts.end()) {
            return &it->second;
        }
    }

    const size_t n_devs = ggml_backend_meta_dev_n_devs(dev);
    std::vector<ggml_backend_buffer_type_t> simple_bufts;
    simple_bufts.reserve(n_devs);
    for (size_t i = 0; i < n_devs; i++) {
        simple_bufts.push_back(ggml_backend_dev_buffer_type(ggml_backend_meta_dev_simple_dev(dev, i)));
    }
    ggml_backend_meta_buffer_type_context * buft_ctx = new ggml_backend_meta_buffer_type_context(simple_bufts);

    struct ggml_backend_buffer_type meta_buft = {
        /*iface  =*/ ggml_backend_meta_buffer_type_iface,
        /*device =*/ dev,
        /*ctx    =*/ buft_ctx,
    };
    auto result = meta_bufts.emplace(dev, meta_buft);
    return &result.first->second;
}

static ggml_backend_buffer_type_t ggml_backend_meta_device_get_host_buffer_type(ggml_backend_dev_t dev) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;

    ggml_backend_buffer_type_t host_buft = nullptr;
    for (ggml_backend_dev_t simple_dev : meta_dev_ctx->simple_devs) {
        ggml_backend_buffer_type_t simple_host_buft = ggml_backend_dev_host_buffer_type(simple_dev);
        if (simple_host_buft == nullptr) {
            return nullptr;
        }
        if (host_buft == nullptr) {
            host_buft = simple_host_buft;
        } else if (host_buft != simple_host_buft) {
            // if different simple devices have different host buffer types,
            // we cannot provide a single host buffer type for the meta device
            return nullptr;
        }
    }
    return host_buft;
}

ggml_backend_buffer_type_t ggml_backend_meta_host_buffer_type(ggml_backend_dev_t dev) {
    if (!ggml_backend_dev_is_meta(dev)) {
        return ggml_backend_dev_host_buffer_type(dev);
    }
    static std::map<ggml_backend_dev_t, struct ggml_backend_buffer_type> meta_host_bufts;
    auto it = meta_host_bufts.find(dev);
    if (it != meta_host_bufts.end()) {
        return &it->second;
    }

    const size_t n_devs = ggml_backend_meta_dev_n_devs(dev);
    std::vector<ggml_backend_buffer_type_t> simple_bufts;
    simple_bufts.reserve(n_devs);
    for (size_t i = 0; i < n_devs; i++) {
        ggml_backend_buffer_type_t hbuft = ggml_backend_dev_host_buffer_type(ggml_backend_meta_dev_simple_dev(dev, i));
        if (hbuft == nullptr) {
            return nullptr;
        }
        simple_bufts.push_back(hbuft);
    }
    auto * buft_ctx = new ggml_backend_meta_buffer_type_context(simple_bufts);
    struct ggml_backend_buffer_type meta_buft = {
        /*iface  =*/ ggml_backend_meta_buffer_type_iface,
        /*device =*/ dev,
        /*ctx    =*/ buft_ctx,
    };
    return &meta_host_bufts.emplace(dev, meta_buft).first->second;
}

//
// meta backend buffer
//

template <typename V>
struct meta_flat_map {
    struct slot_t {
        uintptr_t key = 0;
        uint32_t  gen = 0;
        V         val;
    };
    std::vector<slot_t> table;
    uint32_t gen   = 1;
    size_t   count = 0;

    static size_t hash_key(uintptr_t k) {
        uint64_t x = (uint64_t) k;
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33;
        return (size_t) x;
    }

    void clear() {
        ++gen;
        if (gen == 0) {
            for (auto & s : table) {
                s.gen = 0;
            }
            gen = 1;
        }
        count = 0;
    }

    void grow(size_t min_cap) {
        size_t cap = table.empty() ? 256 : table.size() * 2;
        while (cap < min_cap) {
            cap *= 2;
        }
        std::vector<slot_t> old = std::move(table);
        table.assign(cap, slot_t{});
        const size_t mask = cap - 1;
        const uint32_t cur_gen = gen;
        for (auto & s : old) {
            if (s.gen == cur_gen) {
                size_t idx = hash_key(s.key) & mask;
                while (table[idx].gen == cur_gen) {
                    idx = (idx + 1) & mask;
                }
                table[idx].key = s.key;
                table[idx].gen = cur_gen;
                table[idx].val = std::move(s.val);
            }
        }
    }

    V * find(uintptr_t key) {
        if (count == 0) {
            return nullptr;
        }
        const size_t mask = table.size() - 1;
        size_t idx = hash_key(key) & mask;
        while (table[idx].gen == gen) {
            if (table[idx].key == key) {
                return &table[idx].val;
            }
            idx = (idx + 1) & mask;
        }
        return nullptr;
    }

    V & get_or_insert(uintptr_t key) {
        if ((count + 1) * 10 >= table.size() * 7) {
            grow(std::max<size_t>(256, (count + 1) * 2));
        }
        const size_t mask = table.size() - 1;
        size_t idx = hash_key(key) & mask;
        while (table[idx].gen == gen) {
            if (table[idx].key == key) {
                return table[idx].val;
            }
            idx = (idx + 1) & mask;
        }
        table[idx].key = key;
        table[idx].gen = gen;
        ++count;
        return table[idx].val;
    }
};

// Container to hold the tensor slices per simple ggml backend buffer.
struct ggml_backend_meta_simple_tensor_container {
    using simple_tensor_arr = std::array<ggml_tensor *, GGML_BACKEND_META_MAX_DEVICES>;
    std::vector<ggml_context_ptr> ctxs;
    meta_flat_map<simple_tensor_arr> simple_tensors;

    ggml_backend_meta_simple_tensor_container(const ggml_init_params & params, const int n_simple) {
        ctxs.reserve(n_simple);
        for (int i = 0; i < n_simple; i++) {
            ctxs.emplace_back(ggml_init(params));
        }
    }
    ggml_backend_meta_simple_tensor_container() {}
};

struct ggml_backend_meta_buffer_context {
    // FIXME
    // Most tensors can simply be stored statically in their own buffer.
    // Externally created views however also need a mapping to simple tensors but they use the buffer of the view source.
    // If external views are simply using that buffer they will slowly deplete its memory.
    // Current solution: rotating set of 5 "compute" containers (4 live cached graph slots + 1 pre-cleared next slot).
    // Long-term: tie the lifetime of external views to the meta backend executing the graph instead,
    //     currently not possible due to graph-external operations in the backend scheduler.
    static constexpr size_t N_COMPUTE_SLOTS = 5;
    ggml_backend_meta_simple_tensor_container stc_static;
    std::array<ggml_backend_meta_simple_tensor_container, N_COMPUTE_SLOTS> stc_compute;
    int stc_compute_index      = 0;
    int stc_compute_index_next = 0;
    std::vector<ggml_backend_buffer_ptr> bufs;

    // FIXME
    // The size of the split state cache is unbounded and can theoretically grow infinitely large.
    // However, it is also expensive to build and clearing it on every rebuild in ggml_backend_meta_graph_compute is too expensive.
    static constexpr size_t nbtc = GGML_TENSOR_SIZE - sizeof(ggml_tensor::padding);
    struct split_cache_entry {
        ggml_backend_meta_split_state first;
        char second[nbtc];
    };
    meta_flat_map<split_cache_entry> split_state_cache;

    static uintptr_t split_cache_key(const ggml_tensor * tensor, bool assume_sync) {
        GGML_ASSERT(((uintptr_t) tensor & uintptr_t(1)) == 0);
        return ((uintptr_t) tensor) | (assume_sync ? uintptr_t(1) : uintptr_t(0));
    }

    int debug;

    ggml_backend_meta_buffer_context(
            ggml_backend_meta_simple_tensor_container & stc_static,
            std::array<ggml_backend_meta_simple_tensor_container, N_COMPUTE_SLOTS> & stc_compute_in,
            const std::vector<ggml_backend_buffer_t> & bufs)
            : stc_static(std::move(stc_static)), stc_compute(std::move(stc_compute_in)) {
        this->bufs.reserve(bufs.size());
        for (ggml_backend_buffer_t buf : bufs) {
            this->bufs.emplace_back(buf);
        }
        const char * GGML_META_DEBUG = getenv("GGML_META_DEBUG");
        debug = GGML_META_DEBUG ? atoi(GGML_META_DEBUG) : 0;
    }

    ggml_backend_meta_simple_tensor_container & get_simple_tensor_container(const ggml_tensor * tensor) {
        if (stc_static.simple_tensors.find((uintptr_t) tensor) != nullptr) {
            return stc_static;
        }
        return stc_compute[stc_compute_index];
    }
};

static void ggml_backend_meta_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(buffer));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) buffer->context;
    delete buf_ctx;
}

static size_t ggml_backend_meta_buffer_n_bufs(ggml_backend_buffer_t meta_buf) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(meta_buf));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) meta_buf->context;
    return buf_ctx->bufs.size();
}

static ggml_backend_buffer_t ggml_backend_meta_buffer_simple_buffer(ggml_backend_buffer_t meta_buf, size_t index) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(meta_buf));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) meta_buf->context;
    GGML_ASSERT(index < buf_ctx->bufs.size());
    return buf_ctx->bufs[index].get();
}

static struct ggml_tensor * ggml_backend_meta_buffer_simple_tensor(const struct ggml_tensor * tensor, size_t index) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(tensor->buffer));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) tensor->buffer->context;
    GGML_ASSERT(index < buf_ctx->bufs.size());

    const uintptr_t key = (uintptr_t) tensor;
    if (auto * p = buf_ctx->stc_static.simple_tensors.find(key)) {
        return (*p)[index];
    }
    for (size_t s = 0; s < ggml_backend_meta_buffer_context::N_COMPUTE_SLOTS; ++s) {
        const size_t si = (buf_ctx->stc_compute_index + s) % ggml_backend_meta_buffer_context::N_COMPUTE_SLOTS;
        if (auto * p = buf_ctx->stc_compute[si].simple_tensors.find(key)) {
            return (*p)[index];
        }
    }
    return nullptr;
}

// bytes spanned by all dims except skip_dim
static size_t ggml_backend_meta_inner_extent(const struct ggml_tensor * tensor, int skip_dim) {
    size_t extent = 0;
    for (int i = 0; i < GGML_MAX_DIMS; i++) {
        if (i != skip_dim && tensor->ne[i] > 1) {
            extent += (size_t) (tensor->ne[i] - 1) * tensor->nb[i];
        }
    }
    return extent;
}

// the view dim that holds the split axis of src, or -1
// all other dims of src and view must stay inside one slab of that axis
static int ggml_backend_meta_view_slab_dim(const struct ggml_tensor * view, const struct ggml_tensor * src, int axis) {
    const size_t slab = src->nb[axis];
    if (ggml_backend_meta_inner_extent(src, axis) >= slab) {
        return -1;
    }
    for (int dim = 0; dim < GGML_MAX_DIMS; dim++) {
        if (view->ne[dim] == src->ne[axis] && view->nb[dim] == slab) {
            return ggml_backend_meta_inner_extent(view, dim) < slab ? dim : -1;
        }
    }
    return -1;
}

static struct ggml_backend_meta_split_state ggml_backend_meta_get_split_state(const struct ggml_tensor * tensor, bool assume_sync);

static struct ggml_backend_meta_split_state ggml_backend_meta_get_split_state_impl(
        ggml_backend_meta_simple_tensor_container & stc, const struct ggml_tensor * tensor, bool assume_sync) {
    if (tensor != nullptr && tensor->buffer != nullptr && !ggml_backend_buffer_is_meta(tensor->buffer)) {
        if (ggml_backend_buffer_is_host(tensor->buffer) &&
                ggml_backend_buffer_get_usage(tensor->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
            return { GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1 };
        }
        return { GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1 };
    }
    // FIXME Currently this function preserves/erases the information in n_segments and nr in an inconsistent way.
    // Since the operations in question are developed specifically for llama.cpp this currently does not manifest as a bug there.
    // However, in a broader ggml context with arbitrary ggml graphs this can lead to unexpected results.
    const size_t n_bufs = ggml_backend_meta_buffer_n_bufs(tensor->buffer);
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) tensor->buffer->context;

    auto split_states_equal = [&](const ggml_backend_meta_split_state & a, const ggml_backend_meta_split_state & b) -> bool {
        if (a.axis != b.axis) {
            return false;
        }
        if (a.axis == GGML_BACKEND_SPLIT_AXIS_NONE) {
            for (size_t j = 0; j < n_bufs; j++) {
                if ((a.ne[j] == 0) != (b.ne[j] == 0)) {
                    return false;
                }
            }
            return true;
        }
        for (size_t j = 0; j < n_bufs; j++) {
            int64_t sum_a = 0;
            for (size_t s = 0; s < a.n_segments; s++) {
                sum_a += a.ne[s*n_bufs + j] * a.nr[s];
            }
            int64_t sum_b = 0;
            for (size_t s = 0; s < b.n_segments; s++) {
                sum_b += b.ne[s*n_bufs + j] * b.nr[s];
            }
            if (sum_a != sum_b) {
                return false;
            }
        }
        return true;
    };

    auto handle_generic = [&](const std::vector<ggml_backend_meta_split_state> & src_ss, bool scalar_only) -> ggml_backend_meta_split_state {
        ggml_backend_meta_split_state ret = {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
        for (size_t i = 0; i < GGML_MAX_SRC; i++) {
            if (tensor->src[i] == nullptr || tensor->src[i] == tensor) {
                continue;
            }
            // The first valid source sets the split state from the UNKNOWN default:
            if (ret.axis == GGML_BACKEND_SPLIT_AXIS_UNKNOWN) {
                ret = src_ss[i];
                continue;
            }
            // If after the first source there is an inconsistency, restore the UNKNOWN default and terminate the loop:
            if (!split_states_equal(src_ss[i], ret)) {
                ret = {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
                break;
            }
        }
        if (scalar_only && ret.axis >= 0 && ret.axis < GGML_MAX_DIMS) {
            ret = {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
        }
        GGML_ASSERT(ret.axis != GGML_BACKEND_SPLIT_AXIS_UNKNOWN);
        return ret;
    };

    // Some ops process data on a per-row bases:
    auto handle_per_row = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        GGML_ASSERT(src_ss[0].axis != GGML_BACKEND_SPLIT_AXIS_0);
        return src_ss[0];
    };

    // Some ops broadcast the src1 data across src0:
    auto handle_bin_bcast = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        if (src_ss[0].axis >= 0 && src_ss[0].axis < GGML_MAX_DIMS &&
                tensor->src[1]->ne[src_ss[0].axis] == 1 && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return src_ss[0];
        }
        if (src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && (src_ss[0].axis == src_ss[1].axis ||
           (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && (src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL)))) {
            return src_ss[0]; // GGML_OP_ADD_ID
        }
        GGML_ASSERT(tensor->src[2] == nullptr || src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        return handle_generic(src_ss, /*scalar_only =*/ false);
    };

    auto handle_concat = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        const ggml_backend_meta_split_axis concat_axis = ggml_backend_meta_split_axis(ggml_get_op_params_i32(tensor, 0));
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[1].axis >= 0 && src_ss[1].axis < GGML_MAX_DIMS) {
            GGML_ASSERT(concat_axis != src_ss[1].axis);
            return src_ss[1];
        }
        if (src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[0].axis >= 0 && src_ss[0].axis < GGML_MAX_DIMS) {
            GGML_ASSERT(concat_axis != src_ss[0].axis);
            return src_ss[0];
        }
        if (src_ss[0].axis == src_ss[1].axis && src_ss[0].axis != concat_axis) {
            return src_ss[0];
        }
        return handle_generic(src_ss, /*scalar_only =*/ true);
    };

    auto handle_mul_mat = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
        }
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_1 && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            ggml_backend_meta_split_state ret = src_ss[0];
            ret.axis = GGML_BACKEND_SPLIT_AXIS_0;
            ret.nr[0] = 1;
            ret.n_segments = 1;
            return ret;
        }
        if (src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_1 && src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return src_ss[1];
        }
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_0 && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_0) {
            GGML_ASSERT(split_states_equal(src_ss[0], src_ss[1]));
            return {assume_sync ? GGML_BACKEND_SPLIT_AXIS_MIRRORED : GGML_BACKEND_SPLIT_AXIS_PARTIAL, {0}, {1}, 1};
        }
        if (src_ss[0].axis == src_ss[1].axis && src_ss[0].axis >= GGML_BACKEND_SPLIT_AXIS_2 &&
                src_ss[0].axis < GGML_MAX_DIMS) {
            GGML_ASSERT(split_states_equal(src_ss[0], src_ss[1]));
            return src_ss[0];
        }
        // batched matmul with the batches split across devices and a replicated activation
        if (src_ss[0].axis >= GGML_BACKEND_SPLIT_AXIS_2 && src_ss[0].axis < GGML_MAX_DIMS &&
                src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return src_ss[0];
        }
        GGML_ABORT("unsupported mul_mat split states: node=%s src0=%s axis=%d src1=%s axis=%d",
            tensor->name, tensor->src[0]->name, (int) src_ss[0].axis, tensor->src[1]->name, (int) src_ss[1].axis);
        //return {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
    };

    auto handle_reshape = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        switch (src_ss[0].axis) {
            case GGML_BACKEND_SPLIT_AXIS_0:
            case GGML_BACKEND_SPLIT_AXIS_1:
            case GGML_BACKEND_SPLIT_AXIS_2:
            case GGML_BACKEND_SPLIT_AXIS_3: {
                int64_t base_ne_in = 1;
                for (int dim = 0; dim <= src_ss[0].axis; dim++) {
                    base_ne_in *= tensor->src[0]->ne[dim];
                }
                if (src_ss[0].n_segments == 1) {
                    base_ne_in /= src_ss[0].nr[0];
                    if (src_ss[0].axis == ggml_n_dims(tensor->src[0]) - 1 && src_ss[0].nr[0] == 1) {
                        return {ggml_backend_meta_split_axis(ggml_n_dims(tensor) - 1), {0}, {1}, 1};
                    }
                    if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_0 && tensor->ne[0] == tensor->src[0]->ne[0] &&
                            tensor->ne[1] == 1 && src_ss[0].nr[0] == 1) {
                        bool complete_rows = true;
                        for (size_t j = 0; j < n_bufs; j++) {
                            const int64_t ne = src_ss[0].ne[j];
                            complete_rows = complete_rows && (ne == 0 || ne == tensor->src[0]->ne[0]);
                        }
                        if (complete_rows) {
                            // Move a complete dim-0 split to the following singleton dimension.
                            return {GGML_BACKEND_SPLIT_AXIS_1, {0}, {1}, 1};
                        }
                    }
                }
                // Reshape outputs use one segment; split-state propagation merges source segments.
                int64_t base_ne_out = 1;
                for (int dim = 0; dim < GGML_MAX_DIMS; dim++) {
                    base_ne_out *= tensor->ne[dim];
                    if (base_ne_out % base_ne_in == 0) {
                        return {ggml_backend_meta_split_axis(dim), {0}, {uint32_t(base_ne_out/base_ne_in)}, 1};
                    }
                    if (base_ne_out > base_ne_in) {
                        GGML_ASSERT(src_ss[0].n_segments == 1);
                        GGML_ASSERT(src_ss[0].nr[0]      == 1);
                        return {ggml_backend_meta_split_axis(dim), {0}, {1}, 1};
                    }
                }
                GGML_ABORT("shape mismatch for %s", ggml_op_name(tensor->op));
            }
            case GGML_BACKEND_SPLIT_AXIS_MIRRORED:
            case GGML_BACKEND_SPLIT_AXIS_PARTIAL: {
                return src_ss[0];
            }
            default: {
                GGML_ABORT("fatal error");
                //return {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
            }
        }
    };

    auto handle_cpy = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        if (src_ss[0].axis >= 0 && src_ss[0].axis < GGML_MAX_DIMS) {
            return handle_reshape(src_ss);
        }
        return handle_generic(src_ss, /*scalar_only =*/ false);
    };

    auto handle_view = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        const int axis = src_ss[0].axis;
        {
            // Keep the split axis when strides match; reshape is ambiguous across singleton dimensions.
            bool all_strides_the_same = true;
            for (int dim = 0; dim < GGML_MAX_DIMS; dim++) {
                if (tensor->ne[dim] == 1 && tensor->src[0]->ne[dim] == 1) {
                    continue;
                }
                if (tensor->nb[dim] != tensor->src[0]->nb[dim]) {
                    all_strides_the_same = false;
                    break;
                }
            }
            if (all_strides_the_same) {
                return src_ss[0];
            }
        }
        if (ggml_is_contiguous(tensor) && ggml_is_contiguous(tensor->src[0])) {
            return handle_reshape(src_ss);
        }
        if (!ggml_is_permuted(tensor) && !ggml_is_permuted(tensor->src[0]) && axis >= 0 && axis < GGML_MAX_DIMS-1) {
            for (int dim = 0; dim < GGML_MAX_DIMS-1; dim++) {
                if (tensor->nb[dim+1] == tensor->src[0]->nb[axis+1]) {
                    return {ggml_backend_meta_split_axis(dim), {0}, {1}, 1};
                }
            }
            GGML_ABORT("fatal error");
        }
        // permuted view: split the view dim that spans the src split axis, other dims must be inside one element of it or outside the span
        if (ggml_is_permuted(tensor) && !ggml_is_permuted(tensor->src[0]) && axis >= 0 && axis < GGML_MAX_DIMS-1) {
            const size_t nb_axis = tensor->src[0]->nb[axis];
            const size_t nb_next = tensor->src[0]->nb[axis+1];
            for (int dim = 0; dim < GGML_MAX_DIMS; dim++) {
                if (tensor->ne[dim] == 1 || tensor->nb[dim] < nb_axis || tensor->nb[dim]*tensor->ne[dim] != nb_next) {
                    continue;
                }
                bool others_ok = true;
                for (int i = 0; i < GGML_MAX_DIMS; i++) {
                    if (i == dim || tensor->ne[i] == 1) {
                        continue;
                    }
                    others_ok = others_ok && (tensor->nb[i]*tensor->ne[i] <= tensor->nb[dim] || tensor->nb[i] % nb_next == 0);
                }
                if (others_ok) {
                    return {ggml_backend_meta_split_axis(dim), {0}, {1}, 1};
                }
            }
        }
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED || src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL) {
            return src_ss[0];
        }
        // a view that only regroups dims inside one slab of the split axis keeps the split,
        // the per-device strides are only rescaled above nb[axis] (e.g. the KV streams of a permuted q)
        if (axis >= 0 && axis < GGML_MAX_DIMS && tensor->view_offs == tensor->src[0]->view_offs) {
            const int dim = ggml_backend_meta_view_slab_dim(tensor, tensor->src[0], axis);
            if (dim >= 0) {
                ggml_backend_meta_split_state ret = src_ss[0];
                ret.axis = ggml_backend_meta_split_axis(dim);
                return ret;
            }
        }
        GGML_ABORT("view of permuted tensor not implemented");
        //return {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
    };

    auto handle_permute = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        switch (src_ss[0].axis) {
            case GGML_BACKEND_SPLIT_AXIS_0:
            case GGML_BACKEND_SPLIT_AXIS_1:
            case GGML_BACKEND_SPLIT_AXIS_2:
            case GGML_BACKEND_SPLIT_AXIS_3: {
                GGML_ASSERT(src_ss[0].n_segments == 1 || src_ss[0].nr[0] == 1);
                return {ggml_backend_meta_split_axis(tensor->op_params[src_ss[0].axis]), {0}, {src_ss[0].nr[0]}, 1};
            }
            case GGML_BACKEND_SPLIT_AXIS_MIRRORED:
            case GGML_BACKEND_SPLIT_AXIS_PARTIAL: {
                return src_ss[0];
            }
            default: {
                GGML_ABORT("fatal error");
                //return {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
            }
        }
    };

    auto handle_transpose = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        switch (src_ss[0].axis) {
            case GGML_BACKEND_SPLIT_AXIS_0:
            case GGML_BACKEND_SPLIT_AXIS_1: {
                GGML_ASSERT(src_ss[0].n_segments == 1 || src_ss[0].nr[0] == 1);
                return {ggml_backend_meta_split_axis(int(src_ss[0].axis) ^ 1), {0}, {src_ss[0].nr[0]}, 1};
            }
            case GGML_BACKEND_SPLIT_AXIS_2:
            case GGML_BACKEND_SPLIT_AXIS_3:
            case GGML_BACKEND_SPLIT_AXIS_MIRRORED:
            case GGML_BACKEND_SPLIT_AXIS_PARTIAL: {
                return src_ss[0];
            }
            default: {
                GGML_ABORT("fatal error");
                //return {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
            }
        }
    };

    auto handle_get_rows = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_0 && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return src_ss[0];
        }
        return handle_generic(src_ss, /*scalar_only =*/ true);
    };

    auto handle_set_rows = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        GGML_ASSERT(src_ss[0].axis != GGML_BACKEND_SPLIT_AXIS_1);
        GGML_ASSERT(src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        GGML_ASSERT(split_states_equal(src_ss[0], src_ss[2]));
        return src_ss[0];
    };

    auto handle_rope = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        GGML_ASSERT(src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        return src_ss[0];
    };

    auto handle_pad = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        if (src_ss[0].axis >= 0 && src_ss[0].axis < GGML_MAX_DIMS) {
            GGML_ASSERT(tensor->op_params[2*src_ss[0].axis + 0] == 0);
            GGML_ASSERT(tensor->op_params[2*src_ss[0].axis + 1] == 0);
        }
        return src_ss[0];
    };

    auto handle_flash_attn_ext = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        GGML_ASSERT(tensor->src[3] == nullptr || src_ss[3].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        // every device reads its K/V heads through the full row lists
        GGML_ASSERT(tensor->src[5] == nullptr || src_ss[5].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);

        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            GGML_ASSERT(src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            GGML_ASSERT(src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            GGML_ASSERT(tensor->src[4] == nullptr || src_ss[4].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
        }

        GGML_ASSERT(src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_2);
        const bool kv_split = src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_2 &&
                src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_2;
        const bool kv_mirrored = src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED;
        GGML_ASSERT(kv_split || kv_mirrored);
        GGML_ASSERT(tensor->src[4] == nullptr || src_ss[4].axis == GGML_BACKEND_SPLIT_AXIS_0);
        return {GGML_BACKEND_SPLIT_AXIS_1, {0}, {1}, 1};
    };

    auto handle_lightning_indexer = [&](
            const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        for (size_t i = 0; i < 4; i++) {
            GGML_ASSERT(src_ss[i].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        }
        return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
    };

    auto handle_ssm_conv = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        if (src_ss[0].axis == src_ss[1].axis) {
            if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_0) {
                return {GGML_BACKEND_SPLIT_AXIS_1, {0}, {1}, 1};
            }
            if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_1) {
                return {GGML_BACKEND_SPLIT_AXIS_0, {0}, {1}, 1};
            }
        }
        return handle_generic(src_ss, /*scalar_only =*/ false);
    };

    auto handle_gated_delta_net = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        // replay (src 6..9): the pending k, v and gates/betas are split by heads like k, v and g, n_rep is per seq
        const bool replay = tensor->src[6] != nullptr;
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[3].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                src_ss[4].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[5].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            for (int i = 6; replay && i < 10; i++) {
                GGML_ASSERT(src_ss[i].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            }
            return src_ss[0];
        }
        if (replay) {
            GGML_ASSERT(src_ss[6].axis == GGML_BACKEND_SPLIT_AXIS_1);
            GGML_ASSERT(src_ss[7].axis == GGML_BACKEND_SPLIT_AXIS_1);
            GGML_ASSERT(src_ss[8].axis == GGML_BACKEND_SPLIT_AXIS_1);
            GGML_ASSERT(src_ss[9].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        }
        GGML_ASSERT(src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_1);
        GGML_ASSERT(src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_1);
        GGML_ASSERT(src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_1);
        GGML_ASSERT(src_ss[3].axis == GGML_BACKEND_SPLIT_AXIS_1);
        GGML_ASSERT(src_ss[4].axis == GGML_BACKEND_SPLIT_AXIS_1);
        // state shape is [S_v, S_v, H_v, n_seqs] (s0 only); the heads dim is its own axis 2,
        // so a head-aligned split on the input cache lands on axis 2 here.
        GGML_ASSERT(src_ss[5].axis == GGML_BACKEND_SPLIT_AXIS_2 || src_ss[5].axis == GGML_BACKEND_SPLIT_AXIS_1 || src_ss[5].axis == GGML_BACKEND_SPLIT_AXIS_0);
        return {GGML_BACKEND_SPLIT_AXIS_0, {0}, {1}, 1};
    };

    auto calculate_split_state = [&]() -> ggml_backend_meta_split_state {
        if (ggml_nelements(tensor) == 0) {
            return {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
        }
        if (tensor->op == GGML_OP_NONE && tensor->view_src == nullptr &&
                tensor->op_params[0] == GGML_META_SPLIT_LIKE_MAGIC0 &&
                tensor->op_params[1] == GGML_META_SPLIT_LIKE_MAGIC1) {
            ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(tensor->buffer));
            const ggml_backend_meta_device_context * dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
            ggml_tensor tmp = *tensor;
            ggml_set_name(&tmp, "output.weight");
            const ggml_backend_meta_split_state ret = dev_ctx->get_split_state(&tmp, dev_ctx->get_split_state_ud);
            GGML_ASSERT(ret.axis != GGML_BACKEND_SPLIT_AXIS_UNKNOWN);
            if (ret.axis >= 0 && ret.axis < GGML_MAX_DIMS) {
                int64_t ne_sum = 0;
                for (size_t s = 0; s < ret.n_segments; s++) {
                    for (size_t j = 0; j < n_bufs; j++) {
                        ne_sum += ret.ne[s*n_bufs + j] * ret.nr[s];
                    }
                }
                GGML_ASSERT(ne_sum == tensor->ne[ret.axis]);
            }
            return ret;
        }
        if (ggml_backend_buffer_get_usage(tensor->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE && tensor->view_src == nullptr) {
            ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(tensor->buffer));
            const ggml_backend_meta_device_context * dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
            ggml_backend_meta_split_state ret = dev_ctx->get_split_state(tensor, dev_ctx->get_split_state_ud);
            if (ret.axis >= 0 && ret.axis < GGML_MAX_DIMS) {
                const int64_t granularity = ret.axis == GGML_BACKEND_SPLIT_AXIS_0 ? ggml_blck_size(tensor->type) : 1;
                int64_t ne_sum = 0;
                int64_t ne_dev[GGML_BACKEND_META_MAX_DEVICES] = {0};
                for (size_t s = 0; s < ret.n_segments; s++) {
                    for (size_t j = 0; j < n_bufs; j++) {
                        GGML_ASSERT(ret.ne[s*n_bufs + j] % granularity == 0);
                        const int64_t ne_sj = ret.ne[s*n_bufs + j] * ret.nr[s];
                        ne_sum += ne_sj;
                        ne_dev[j] += ne_sj;
                    }
                }
                GGML_ASSERT(ne_sum == tensor->ne[ret.axis]);
                // override split state with NONE if all data is on the same device:
                if (n_bufs > 1) {
                    size_t n_active_devs = 0;
                    size_t j_single = 0;
                    for (size_t j = 0; j < n_bufs; j++) {
                        if (ne_dev[j] > 0) {
                            n_active_devs++;
                            j_single = j;
                        }
                    }
                    if (n_active_devs == 1) {
                        ret.axis = GGML_BACKEND_SPLIT_AXIS_NONE;
                        memset(ret.ne, 0, sizeof(ret.ne));
                        ret.ne[j_single] = 1;
                        ret.nr[0] = 1;
                        ret.n_segments = 1;
                    }
                }
            } else if (ret.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED || ret.axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL || ret.axis == GGML_BACKEND_SPLIT_AXIS_NONE) {
                GGML_ASSERT(ret.n_segments == 1);
                GGML_ASSERT(ret.nr[0] == 1);
            }
            return ret;
        }

        if (tensor->op == GGML_OP_NONE) {
            if (tensor->view_src != nullptr) {
                // full-tensor view created with ggml_view_tensor (including scheduler alloc_dep nodes),
                // transparent for the split state regardless of any dummy src[] entries
                return ggml_backend_meta_get_split_state(tensor->view_src, assume_sync);
            }
            return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
        }

        std::vector<ggml_backend_meta_split_state> src_ss(GGML_MAX_SRC, {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1});
        for (size_t i = 0; i < GGML_MAX_SRC; i++) {
            if (tensor->src[i] == nullptr || tensor->src[i] == tensor) {
                continue;
            }
            src_ss[i] = ggml_backend_meta_get_split_state_impl(stc, tensor->src[i], /*assume_sync =*/ true);
            GGML_ASSERT(src_ss[i].axis != GGML_BACKEND_SPLIT_AXIS_UNKNOWN);
        }

        bool has_none_axis = false;
        bool all_axes_none_or_mirrored = true;
        ggml_backend_meta_split_state single_dev_ss = {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
        for (size_t i = 0; i < GGML_MAX_SRC; i++) {
            if (tensor->src[i] == nullptr || tensor->src[i] == tensor) {
                continue;
            }
            if (src_ss[i].axis == GGML_BACKEND_SPLIT_AXIS_NONE) {
                if (!has_none_axis) {
                    single_dev_ss = src_ss[i];
                    has_none_axis = true;
                } else if (!split_states_equal(src_ss[i], single_dev_ss)) {
                    all_axes_none_or_mirrored = false;
                    break;
                }
            } else if (src_ss[i].axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                all_axes_none_or_mirrored = false;
                break;
            }
        }
        if (has_none_axis) {
            // if at least one NONE, then all other sources must be NONE with same dev or MIRRORED:
            GGML_ASSERT(all_axes_none_or_mirrored);
            if (tensor->op == GGML_OP_MUL_MAT || tensor->op == GGML_OP_MUL_MAT_ID) {
                // the synchronization pattern is to sync and restore MIRRORED after 2 matrix multiplications,
                //   therefore if src1 is already NONE, then we should transition back to PARTIAL/MIRRORED
                if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_NONE && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_NONE) {
                    return {assume_sync ? GGML_BACKEND_SPLIT_AXIS_MIRRORED : GGML_BACKEND_SPLIT_AXIS_PARTIAL, {0}, {1}, 1};
                }
            } else if (tensor->op == GGML_OP_CPY) {
                GGML_ASSERT(src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_NONE);
            } else if (tensor->op == GGML_OP_SET_ROWS) {
                GGML_ASSERT(src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_NONE);
            } else if (tensor->op == GGML_OP_SET || tensor->op == GGML_OP_ACC) {
                GGML_ASSERT(src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_NONE);
            }
            return single_dev_ss;
        }

        ggml_backend_meta_split_state split_state;
        switch (tensor->op) {
            case GGML_OP_NONE: {
                if (tensor->view_src != nullptr) {
                    // full-tensor view created with ggml_view_tensor, transparent for the split state;
                    // sched dep nodes preserve the original tensor in src[0], while view_src may be root-folded
                    const ggml_tensor * base = (tensor->src[0] != nullptr && ggml_are_same_shape(tensor, tensor->src[0])) ? tensor->src[0] : tensor->view_src;
                    return ggml_backend_meta_get_split_state_impl(stc, base, assume_sync);
                }
                split_state = {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
            } break;
            case GGML_OP_DUP: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_ADD:
            case GGML_OP_ADD_ID: {
                split_state = handle_bin_bcast(src_ss);
            } break;
            case GGML_OP_ACC: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SUB:
            case GGML_OP_MUL:
            case GGML_OP_DIV: {
                split_state = handle_bin_bcast(src_ss);
            } break;
            case GGML_OP_SQR:
            case GGML_OP_SQRT:
            case GGML_OP_LOG:
            case GGML_OP_SIN:
            case GGML_OP_COS: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_SUM: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SUM_ROWS:
            case GGML_OP_CUMSUM:
            case GGML_OP_MEAN:
            case GGML_OP_ARGMAX:
            case GGML_OP_COUNT_EQUAL: {
                split_state = handle_per_row(src_ss);
            } break;
            case GGML_OP_REPEAT:
            case GGML_OP_REPEAT_BACK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_CONCAT: {
                split_state = handle_concat(src_ss);
            } break;
            case GGML_OP_SILU_BACK:
            case GGML_OP_SIGMOID_BACK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_NORM:
            case GGML_OP_RMS_NORM:
            case GGML_OP_RMS_NORM_BACK:
            case GGML_OP_GROUP_NORM:
            case GGML_OP_L2_NORM: {
                split_state = handle_per_row(src_ss);
            } break;
            case GGML_OP_MUL_MAT:
            case GGML_OP_MUL_MAT_ID: {
                split_state = handle_mul_mat(src_ss);
            } break;
            case GGML_OP_OUT_PROD: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SCALE: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_SET: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_CPY: {
                split_state = handle_cpy(src_ss);
            } break;
            case GGML_OP_CONT:
            case GGML_OP_RESHAPE: {
                split_state = handle_reshape(src_ss);
            } break;
            case GGML_OP_VIEW: {
                split_state = handle_view(src_ss);
            } break;
            case GGML_OP_PERMUTE: {
                split_state = handle_permute(src_ss);
            } break;
            case GGML_OP_TRANSPOSE: {
                split_state = handle_transpose(src_ss);
            } break;
            case GGML_OP_GET_ROWS: {
                if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_1 && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_0 &&
                        tensor->src[0]->ne[0] == 1 && ggml_n_dims(tensor->src[1]) <= 2 &&
                        tensor->src[0]->ne[2] == tensor->src[1]->ne[1] && tensor->src[0]->ne[3] == 1) {
                    ggml_backend_meta_split_state ret = {GGML_BACKEND_SPLIT_AXIS_1, {0}, {1}, 1};
                    for (size_t j = 0; j < n_bufs; j++) {
                        ret.ne[j] = src_ss[1].ne[j];
                    }
                    return ret;
                }
                split_state = handle_get_rows(src_ss);
            } break;
            case GGML_OP_GET_ROWS_BACK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SET_ROWS: {
                split_state = handle_set_rows(src_ss);
            } break;
            case GGML_OP_DIAG: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SOFT_MAX:
            case GGML_OP_SOFT_MAX_BACK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_ROPE: {
                split_state = handle_rope(src_ss);
            } break;
            case GGML_OP_ROPE_BACK: {
                split_state = handle_rope(src_ss);
            } break;
            case GGML_OP_CLAMP: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_CONV_TRANSPOSE_1D:
            case GGML_OP_IM2COL:
            case GGML_OP_IM2COL_BACK:
            case GGML_OP_IM2COL_3D:
            case GGML_OP_CONV_2D:
            case GGML_OP_CONV_3D:
            case GGML_OP_CONV_2D_DW:
            case GGML_OP_CONV_TRANSPOSE_2D:
            case GGML_OP_POOL_1D:
            case GGML_OP_POOL_2D:
            case GGML_OP_POOL_2D_BACK:
            case GGML_OP_UPSCALE: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_PAD: {
                split_state = handle_pad(src_ss);
            } break;
            case GGML_OP_PAD_REFLECT_1D:
            case GGML_OP_ROLL: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_ARANGE: {
                // no sources, every device computes the full range
                split_state = {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
            } break;
            case GGML_OP_TIMESTEP_EMBEDDING: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_ARGSORT: {
                split_state = handle_per_row(src_ss);
            } break;
            case GGML_OP_TOP_K: {
                if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_0 && ggml_n_dims(tensor->src[0]) <= 2) {
                    ggml_backend_meta_split_state ret = {GGML_BACKEND_SPLIT_AXIS_0, {0}, {1}, 1};
                    size_t n_active = 0;
                    for (size_t j = 0; j < n_bufs; j++) {
                        if (src_ss[0].ne[j] > 0) {
                            n_active++;
                        }
                    }
                    GGML_ASSERT(n_active > 0 && tensor->ne[0] % (int64_t) n_active == 0);
                    const int64_t k_per_shard = tensor->ne[0] / (int64_t) n_active;
                    for (size_t j = 0; j < n_bufs; j++) {
                        ret.ne[j] = src_ss[0].ne[j] > 0 ? k_per_shard : 0;
                    }
                    return ret;
                }
                split_state = handle_per_row(src_ss);
            } break;
            case GGML_OP_LEAKY_RELU: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_TRI: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_FILL: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_FLASH_ATTN_EXT: {
                split_state = handle_flash_attn_ext(src_ss);
            } break;
            case GGML_OP_FLASH_ATTN_BACK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SSM_CONV: {
                split_state = handle_ssm_conv(src_ss);
            } break;
            case GGML_OP_SSM_SCAN:
            case GGML_OP_WIN_PART:
            case GGML_OP_WIN_UNPART:
            case GGML_OP_GET_REL_POS:
            case GGML_OP_ADD_REL_POS:
            case GGML_OP_RWKV_WKV6:
            case GGML_OP_GATED_LINEAR_ATTN:
            case GGML_OP_RWKV_WKV7:
            case GGML_OP_SOLVE_TRI: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_GATED_DELTA_NET: {
                split_state = handle_gated_delta_net(src_ss);
            } break;
            case GGML_OP_LIGHTNING_INDEXER: {
                split_state = handle_lightning_indexer(src_ss);
            } break;
            case GGML_OP_DSV4_HC_COMB:
            case GGML_OP_DSV4_HC_PRE:
            case GGML_OP_DSV4_HC_POST:
            case GGML_OP_TOP_K_MASK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_UNARY: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_MAP_CUSTOM1:
            case GGML_OP_MAP_CUSTOM2:
            case GGML_OP_MAP_CUSTOM3:
            case GGML_OP_CUSTOM: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_CROSS_ENTROPY_LOSS:
            case GGML_OP_CROSS_ENTROPY_LOSS_BACK: {
                split_state = handle_per_row(src_ss);
            } break;
            case GGML_OP_OPT_STEP_ADAMW:
            case GGML_OP_OPT_STEP_SGD:
            case GGML_OP_GLU: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            default: {
                GGML_ABORT("ggml op not implemented: %s", ggml_op_name(tensor->op));
                split_state = {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
            } break;
        }
        if (split_state.axis >= 0 && split_state.axis < GGML_MAX_DIMS) {
            bool first_src_split_by_axis = true;
            const size_t n_bufs = ggml_backend_meta_buffer_n_bufs(tensor->buffer);

            for (size_t i = 0; i < GGML_MAX_SRC; i++) {
                if (tensor->src[i] == nullptr || src_ss[i].axis < 0 || src_ss[i].axis >= GGML_MAX_DIMS) {
                    continue;
                }
                if (first_src_split_by_axis) {
                    for (size_t j = 0; j < n_bufs; j++) {
                        // Take over ratio from src:
                        for (size_t s = 0; s < src_ss[i].n_segments; s++) {
                            split_state.ne[s*n_bufs + j] = 0;
                        }
                        for (size_t s = 0; s < src_ss[i].n_segments; s++) {
                            split_state.ne[j] += src_ss[i].ne[s*n_bufs + j] * src_ss[i].nr[s];
                        }
                        split_state.ne[j] *= tensor->ne[split_state.axis];
                        if (split_state.ne[j] != 0 || tensor->src[i]->ne[src_ss[i].axis] != 0) {
                            const int64_t div = tensor->src[i]->ne[src_ss[i].axis] * split_state.nr[0];
                            GGML_ASSERT(split_state.ne[j] % div == 0);
                            split_state.ne[j] /= div;
                        }
                    }
                } else {
                    GGML_ASSERT(split_state.n_segments == 1);
                    for (size_t j = 0; j < n_bufs; j++) {
                        // Assert that ratio is consistent:
                        int64_t sum = 0;
                        for (size_t s = 0; s < src_ss[i].n_segments; s++) {
                            sum += src_ss[i].ne[s*n_bufs + j] * src_ss[i].nr[s];
                        }
                        GGML_ASSERT(split_state.ne[j]*split_state.nr[0] * tensor->src[i]->ne[src_ss[i].axis]
                                                                 == sum * tensor->ne[split_state.axis]);
                    }
                }
                first_src_split_by_axis = false;
            }
            GGML_ASSERT(!first_src_split_by_axis);
        }
        return split_state;
    };

    const uintptr_t key = ggml_backend_meta_buffer_context::split_cache_key(tensor, assume_sync);
    auto * cached = buf_ctx->split_state_cache.find(key);
    if (cached != nullptr && memcmp(cached->second, (const char *) tensor, sizeof(cached->second)) != 0) {
        buf_ctx->split_state_cache.clear();
        cached = nullptr;
    }

    ggml_backend_meta_split_state ret;
    if (cached == nullptr) {
        ret = calculate_split_state();
        auto & entry = buf_ctx->split_state_cache.get_or_insert(key);
        entry.first = ret;
        memcpy(entry.second, tensor, sizeof(entry.second));
        if (buf_ctx->debug > 0) {
            std::string srcs_info;
            for (size_t i = 0; i < GGML_MAX_SRC; i++) {
                if (tensor->src[i] == nullptr || tensor->src[i] == tensor) {
                    continue;
                }
                if (!srcs_info.empty()) {
                    srcs_info += ", ";
                }
                const ggml_backend_meta_split_state split_state =
                        ggml_backend_meta_get_split_state(tensor->src[i], true);
                GGML_ASSERT(split_state.n_segments == 1);
                const char * axis_name = ggml_backend_meta_split_axis_name(split_state.axis);
                std::string ne_info;
                for (size_t j = 0; j < n_bufs; j++) {
                    if (!ne_info.empty()) {
                        ne_info += ", ";
                    }
                    ne_info += std::to_string(split_state.ne[j]) + "x" + std::to_string(split_state.nr[0]);
                }
                srcs_info += std::string(tensor->src[i]->name) + "[" + ggml_op_name(tensor->src[i]->op) + ", " + axis_name + ", {" + ne_info + "}]";
            }
            std::string ne_info;
            for (size_t j = 0; j < n_bufs; j++) {
                if (!ne_info.empty()) {
                    ne_info += ", ";
                }
                ne_info += std::to_string(ret.ne[j]) + "x" + std::to_string(ret.nr[0]);
            }
            GGML_LOG_DEBUG("SPLIT_STATE: {%s} -> %s[%s, %s, {%s}]\n", srcs_info.c_str(), tensor->name, ggml_op_name(tensor->op),
                ggml_backend_meta_split_axis_name(ret.axis), ne_info.c_str());
        }
    } else {
        ret = cached->first;
    }
#ifndef NDEBUG
    if (ret.axis >= 0 && ret.axis < GGML_MAX_DIMS) {
        int64_t ne_ret = 0;
        for (size_t s = 0; s < ret.n_segments; s++) {
            for (size_t j = 0; j < n_bufs; j++) {
                ne_ret += ret.ne[s*n_bufs + j] * ret.nr[s];
            }
        }
        assert(ne_ret == tensor->ne[int(ret.axis)]);
    }
#endif // NDEBUG
    return ret;
}

static struct ggml_backend_meta_split_state ggml_backend_meta_get_split_state(
        ggml_backend_meta_simple_tensor_container & stc, const struct ggml_tensor * tensor, bool assume_sync) {
    if (tensor != nullptr && tensor->buffer != nullptr && !ggml_backend_buffer_is_meta(tensor->buffer)) {
        if (ggml_backend_buffer_is_host(tensor->buffer) &&
                ggml_backend_buffer_get_usage(tensor->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
            return { GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1 };
        }
        return { GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1 };
    }
    // Fast path: already cached and fresh.
    if (tensor != nullptr && tensor->buffer != nullptr && ggml_backend_buffer_is_meta(tensor->buffer)) {
        ggml_backend_meta_buffer_context * root_ctx = (ggml_backend_meta_buffer_context *) tensor->buffer->context;
        auto * root_hit = root_ctx->split_state_cache.find(
                ggml_backend_meta_buffer_context::split_cache_key(tensor, assume_sync));
        if (root_hit != nullptr &&
                memcmp(root_hit->second, (const char *) tensor, sizeof(root_hit->second)) == 0) {
            return root_hit->first;
        }
    }

    // Warm split_state_cache iteratively bottom-up so deep graphs (e.g. 64L + MTP) never overflow default 8 MiB thread stacks.
    struct frame {
        const struct ggml_tensor * t;
        bool                       sync;
        bool                       expanded;
    };
    thread_local std::vector<frame> stack;
    if (stack.capacity() < 256) {
        stack.reserve(256);
    }
    const size_t stack_base = stack.size();
    stack.push_back({tensor, assume_sync, false});
    while (stack.size() > stack_base) {
        const frame f = stack.back();
        stack.pop_back();
        const struct ggml_tensor * t = f.t;
        if (t == nullptr || t->buffer == nullptr || !ggml_backend_buffer_is_meta(t->buffer) || ggml_nelements(t) == 0) {
            continue;
        }
        ggml_backend_meta_buffer_context * bctx = (ggml_backend_meta_buffer_context *) t->buffer->context;
        const uintptr_t key = ggml_backend_meta_buffer_context::split_cache_key(t, f.sync);
        auto * hit = bctx->split_state_cache.find(key);
        if (hit != nullptr) {
            if (memcmp(hit->second, (const char *) t, sizeof(hit->second)) == 0) {
                continue;
            }
            bctx->split_state_cache.clear();
        }
        const bool is_leaf = ggml_backend_buffer_get_usage(t->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                             t->view_src == nullptr;
        if (f.expanded || is_leaf) {
            (void) ggml_backend_meta_get_split_state_impl(stc, t, f.sync);
            continue;
        }
        stack.push_back({t, f.sync, true});
        if (t->op == GGML_OP_NONE && t->view_src != nullptr && t->view_src != t) {
            stack.push_back({t->view_src, f.sync, false});
        }
        for (size_t i = 0; i < GGML_MAX_SRC; i++) {
            if (t->src[i] != nullptr && t->src[i] != t) {
                stack.push_back({t->src[i], true, false});
            }
        }
    }
    return ggml_backend_meta_get_split_state_impl(stc, tensor, assume_sync);
}

static bool ggml_backend_meta_is_host_view(const struct ggml_tensor * tensor) {
    return ggml_is_view(tensor) && ggml_backend_buffer_is_host(tensor->view_src->buffer);
}

static struct ggml_backend_meta_split_state ggml_backend_meta_get_split_state(const struct ggml_tensor * tensor, bool assume_sync) {
    // [TAG_META_HOST_VIEWS]
    // TODO: technically, this check should not be needed if the backend scheduler correctly prevents assigning
    //       such host-buffer views to the meta backend. figure out how to update the scheduler logic to achieve that
    //       ref: https://github.com/ggml-org/llama.cpp/pull/30217
    if (!ggml_backend_buffer_is_meta(tensor->buffer)) {
        if (!ggml_backend_meta_is_host_view(tensor) && tensor->buffer != nullptr &&
                ggml_backend_buffer_is_host(tensor->buffer) &&
                ggml_backend_buffer_get_usage(tensor->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
            return { GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1 };
        }
        GGML_ASSERT(ggml_backend_meta_is_host_view(tensor));

        // the view is not allocated in the meta buffer, it is not split across the sub-devices
        return { GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1 };
    }

    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) tensor->buffer->context;
    return ggml_backend_meta_get_split_state(buf_ctx->get_simple_tensor_container(tensor), tensor, assume_sync);
}

static void * ggml_backend_meta_buffer_get_base(ggml_backend_buffer_t buffer) {
    GGML_UNUSED(buffer);
    return (void *) 0x1000000000000000; // FIXME
}

static enum ggml_status ggml_backend_meta_buffer_init_tensor_impl(ggml_backend_meta_simple_tensor_container & stc, ggml_tensor * tensor) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(tensor->buffer));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) tensor->buffer->context;
    const size_t n_simple_bufs = ggml_backend_meta_buffer_n_bufs(tensor->buffer);

    const ggml_backend_meta_split_state split_state = ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ true);
    GGML_ASSERT(ggml_nelements(tensor) == 0 || split_state.axis != GGML_BACKEND_SPLIT_AXIS_UNKNOWN);
    GGML_ASSERT(split_state.n_segments <= 16);

    int split_dim = split_state.axis;

    ggml_backend_meta_simple_tensor_container::simple_tensor_arr simple_tensors{};
    for (size_t j = 0; j < n_simple_bufs; j++) {
        ggml_context          * simple_ctx = stc.ctxs[j].get();
        ggml_backend_buffer_t   simple_buf = buf_ctx->bufs[j].get();

        int64_t ne[GGML_MAX_DIMS];
        size_t  nb[GGML_MAX_DIMS];
        for (size_t k = 0; k < GGML_MAX_DIMS; k++) {
            ne[k] = tensor->ne[k];
            nb[k] = tensor->nb[k];
        }

        if (split_dim >= 0 && split_dim < GGML_MAX_DIMS) {
            // TODO: the following assert fails for llama-parallel even though the results are correct:
            // GGML_ASSERT(ggml_is_contiguously_allocated(tensor));
            ne[split_dim] = 0;
            for (size_t s = 0; s < split_state.n_segments; s++) {
                ne[split_dim] += split_state.ne[s*n_simple_bufs + j] * split_state.nr[s];
            }
            for (int i = 0; i < GGML_MAX_DIMS; i++) {
                if (tensor->nb[i] > tensor->nb[split_dim]) {
                    nb[i] = tensor->nb[i] * ne[split_dim]/tensor->ne[split_dim];
                }
            }
        } else if (split_dim == GGML_BACKEND_SPLIT_AXIS_NONE && split_state.ne[j] == 0) {
            for (int i = 0; i < GGML_MAX_DIMS; i++) {
                ne[i] = 0;
                nb[i] = 0;
            }
        }

        ggml_tensor * t_ij = ggml_new_tensor(simple_ctx, tensor->type, GGML_MAX_DIMS, ne);
        t_ij->op = tensor->op;
        for (int i = 0; i < GGML_MAX_DIMS; i++) {
            t_ij->nb[i] = nb[i];
        }
        t_ij->flags = tensor->flags;
        memcpy(t_ij->op_params, tensor->op_params, sizeof(tensor->op_params));
        ggml_set_name(t_ij, tensor->name);
        t_ij->buffer = simple_buf;
        t_ij->view_src = tensor->view_src;
        t_ij->view_offs = tensor->view_offs;
        if (t_ij->view_src != nullptr && ggml_backend_buffer_is_meta(t_ij->view_src->buffer)) {
            t_ij->view_src = ggml_backend_meta_buffer_simple_tensor(tensor->view_src, j);
            if (t_ij->view_offs > 0 && split_dim >= 0 && split_dim < GGML_MAX_DIMS) {
                GGML_ASSERT(tensor->ne[split_dim] != 0);
                const int split_dim_view_src = ggml_backend_meta_get_split_state(tensor->view_src, /*assume_sync =*/ true).axis;
                GGML_ASSERT(split_dim_view_src >= 0 && split_dim_view_src < GGML_MAX_DIMS);

                // The offset can be internal to the data split, in those cases the view offset should not be scaled.
                // If however, the offset is larger than the data split then it needs to be scaled proportionally.
                bool split_internal_offset = t_ij->view_offs <= tensor->view_src->nb[split_dim_view_src];
                for (int i = 0; i < GGML_MAX_DIMS; i++) {
                    const size_t dim_size = tensor->ne[i] * tensor->nb[i];
                    if (tensor->view_offs <= dim_size && dim_size < tensor->nb[split_dim]) {
                        split_internal_offset = true;
                        break;
                    }
                }
                if (!split_internal_offset) {
                    t_ij->view_offs = t_ij->view_offs * ne[split_dim]/tensor->ne[split_dim];
                }
            }
        }
        // TODO: revisit once the graph allocator has been refactored, see https://github.com/ggml-org/llama.cpp/pull/25051#issuecomment-4842873396
        ggml_backend_buffer_t init_buf = simple_buf;
        if (t_ij->view_src != nullptr) {
            t_ij->data = (char *) t_ij->view_src->data + t_ij->view_offs;
            // views inherit the source slice's concrete sub-buffer (issue 22197)
            if (tensor->view_src != nullptr && ggml_backend_buffer_is_meta(tensor->view_src->buffer)
                    && t_ij->view_src->buffer != nullptr) {
                t_ij->buffer = t_ij->view_src->buffer;
                init_buf     = t_ij->view_src->buffer;
            }
        } else if (simple_buf != nullptr) {
            if (ggml_backend_buffer_is_multi_buffer(simple_buf)) {
                GGML_ABORT("multi buffers are not supported by the meta backend");
            }
            t_ij->data = (char *) ggml_backend_buffer_get_base(simple_buf)
                + size_t(tensor->data) - size_t(ggml_backend_buffer_get_base(tensor->buffer));
        }

        if (init_buf) {
            // the backend that owns the buffer will set .extra
            ggml_backend_buffer_init_tensor(init_buf, t_ij);
        } else {
            t_ij->extra = tensor->extra;
        }

        for (int i = 0; i < GGML_MAX_SRC; i++) {
            t_ij->src[i] = tensor->src[i];
            if (tensor->src[i] == tensor) {
                t_ij->src[i] = t_ij;
            } else if (t_ij->src[i] != nullptr && ggml_backend_buffer_is_meta(t_ij->src[i]->buffer)) {
                t_ij->src[i] = ggml_backend_meta_buffer_simple_tensor(tensor->src[i], j);
            }
        }

        simple_tensors[j] = t_ij;
    }

    if (split_state.axis == GGML_BACKEND_SPLIT_AXIS_NONE) {
        for (size_t j = 0; j < n_simple_bufs; j++) {
            if (split_state.ne[j] == 0) {
                simple_tensors[j]->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
            }
        }
    }

    // If one of the sources has a zero-sized slice, disable the computation:
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (tensor->src[i] == nullptr || !ggml_backend_buffer_is_meta(tensor->src[i]->buffer)) {
            continue;
        }

        const ggml_backend_meta_split_state split_state_src = ggml_backend_meta_get_split_state(tensor->src[i], /*assume_sync =*/ true);
        if (split_state_src.axis == GGML_BACKEND_SPLIT_AXIS_NONE) {
            for (size_t j = 0; j < n_simple_bufs; j++) {
                if (split_state_src.ne[j] == 0) {
                    simple_tensors[j]->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
                }
            }
            continue;
        }
        if (split_state_src.axis < 0 || split_state_src.axis >= GGML_MAX_DIMS) {
            continue;
        }
        for (size_t j = 0; j < n_simple_bufs; j++) {
            int64_t ne_sum = 0;
            for (size_t s = 0; s < split_state_src.n_segments; s++) {
                ne_sum += split_state_src.ne[s*n_simple_bufs + j] * split_state_src.nr[s];
            }
            if (ne_sum == 0) {
                simple_tensors[j]->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
            }
        }
    }

    if (tensor->extra != nullptr) {
        if (auto * extra_st = stc.simple_tensors.find((uintptr_t) tensor->extra)) {
            const ggml_tensor * extra_meta = (const ggml_tensor *) tensor->extra;
            for (size_t j = 0; j < n_simple_bufs; j++) {
                if (simple_tensors[j]->extra == nullptr) {
                    simple_tensors[j]->extra = (*extra_st)[j];
                    if (extra_meta->extra == tensor && (*extra_st)[j]->extra == nullptr) {
                        (*extra_st)[j]->extra = simple_tensors[j];
                    }
                }
            }
        }
    }
    stc.simple_tensors.get_or_insert((uintptr_t) tensor) = simple_tensors;

    return GGML_STATUS_SUCCESS;
}

static enum ggml_status ggml_backend_meta_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(buffer));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) buffer->context;
    buf_ctx->stc_compute_index = buf_ctx->stc_compute_index_next;
    return ggml_backend_meta_buffer_init_tensor_impl(buf_ctx->get_simple_tensor_container(tensor), tensor);
}

static void ggml_backend_meta_buffer_memset_tensor(
        ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    const size_t n_bufs = ggml_backend_meta_buffer_n_bufs(buffer);
    const ggml_backend_meta_split_state split_state =
            ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);
    GGML_ASSERT(ggml_is_contiguous(tensor) || split_state.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);

    if (split_state.n_segments != 1 || split_state.nr[0] != 1) {
        GGML_ASSERT(split_state.axis >= 0 && split_state.axis < GGML_MAX_DIMS);
        GGML_ASSERT(split_state.nr[0] != 0);
        GGML_ASSERT(tensor->ne[3] == 1);

        std::vector<size_t> simple_offsets(n_bufs, 0);
        if (split_state.axis == GGML_BACKEND_SPLIT_AXIS_0) {
            GGML_ASSERT(tensor->ne[2] == 1);

            const size_t row_stride = tensor->nb[1];
            GGML_ASSERT(offset % row_stride == 0);
            GGML_ASSERT(size   % row_stride == 0);
            const int64_t row_start = offset / row_stride;
            const int64_t row_count = size   / row_stride;
            GGML_ASSERT(row_start + row_count <= tensor->ne[1]);

            const int64_t blck_size = ggml_blck_size(tensor->type);
            for (size_t s = 0; s < split_state.n_segments; s++) {
                for (size_t r = 0; r < split_state.nr[s]; r++) {
                    for (size_t j = 0; j < n_bufs; j++) {
                        ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                        GGML_ASSERT(split_state.ne[s*n_bufs + j] % blck_size == 0);
                        const size_t nbytes = split_state.ne[s*n_bufs + j]/blck_size * tensor->nb[0];
                        for (int64_t row = 0; row < row_count; row++) {
                            ggml_backend_tensor_memset(simple_tensor, value,
                                    simple_offsets[j] + (row_start + row)*simple_tensor->nb[1], nbytes);
                        }
                        simple_offsets[j] += nbytes;
                    }
                }
            }
            return;
        }

        GGML_ASSERT(split_state.axis == GGML_BACKEND_SPLIT_AXIS_1);

        const size_t row_stride = tensor->nb[2];
        GGML_ASSERT(offset % row_stride == 0);
        GGML_ASSERT(size   % row_stride == 0);
        const int64_t row_start = offset / row_stride;
        const int64_t row_count = size   / row_stride;
        GGML_ASSERT(row_start + row_count <= tensor->ne[2]);

        for (size_t s = 0; s < split_state.n_segments; s++) {
            for (size_t r = 0; r < split_state.nr[s]; r++) {
                for (size_t j = 0; j < n_bufs; j++) {
                    ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                    const size_t nbytes = split_state.ne[s*n_bufs + j] * tensor->nb[1];
                    for (int64_t row = 0; row < row_count; row++) {
                        ggml_backend_tensor_memset(simple_tensor, value,
                                simple_offsets[j] + (row_start + row)*simple_tensor->nb[2], nbytes);
                    }
                    simple_offsets[j] += nbytes;
                }
            }
        }
        return;
    }

    switch (split_state.axis) {
        case GGML_BACKEND_SPLIT_AXIS_0:
        case GGML_BACKEND_SPLIT_AXIS_1:
        case GGML_BACKEND_SPLIT_AXIS_2: {
            const size_t chunk_size_full = tensor->nb[split_state.axis + 1];
            GGML_ASSERT(offset % chunk_size_full == 0);
            GGML_ASSERT(size   % chunk_size_full == 0);
            const int64_t i_start =  offset        / chunk_size_full;
            const int64_t i_stop  = (offset + size) / chunk_size_full;
            for (size_t j = 0; j < n_bufs; j++) {
                ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                const size_t chunk_size = simple_tensor->nb[split_state.axis + 1];
                if (chunk_size == 0) {
                    continue;
                }
                for (int64_t i = i_start; i < i_stop; i++) {
                    ggml_backend_tensor_memset(simple_tensor, value, i*chunk_size, chunk_size);
                }
            }
        } break;
        case GGML_BACKEND_SPLIT_AXIS_PARTIAL: {
            GGML_ASSERT(value == 0);
            [[fallthrough]];
        }
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED: {
            for (size_t j = 0; j < n_bufs; j++) {
                ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                ggml_backend_tensor_memset(simple_tensor, value, offset, size);
            }
        } break;
        case GGML_BACKEND_SPLIT_AXIS_NONE: {
            for (size_t j = 0; j < n_bufs; j++) {
                if (split_state.ne[j] != 0) {
                    ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                    ggml_backend_tensor_memset(simple_tensor, value, offset, size);
                }
            }
        } break;
        default: {
            GGML_ABORT("fatal error");
        }
    }
}

static void ggml_backend_meta_sync_bf16_converted_type(ggml_tensor * tensor, size_t n_bufs, size_t offset, size_t size) {
    if (tensor->type != GGML_TYPE_BF16 || tensor->view_src != nullptr || offset != 0 || size != ggml_nbytes(tensor)) {
        return;
    }
    bool any_nonempty = false;
    bool any_f16      = false;
    bool all_f16      = true;
    for (size_t j = 0; j < n_bufs; j++) {
        ggml_tensor * st = ggml_backend_meta_buffer_simple_tensor(tensor, j);
        if (ggml_nbytes(st) == 0) {
            continue;
        }
        any_nonempty = true;
        if (st->type == GGML_TYPE_F16) {
            any_f16 = true;
        } else {
            all_f16 = false;
        }
    }
    if (any_nonempty && all_f16) {
        for (size_t j = 0; j < n_bufs; j++) {
            ggml_backend_meta_buffer_simple_tensor(tensor, j)->type = GGML_TYPE_F16;
        }
        tensor->type = GGML_TYPE_F16;
    } else if (any_f16) {
        GGML_ABORT("ggml-backend-meta: partial BF16->F16 weight conversion across heterogeneous devices; disable with NV_OPT_BF16=0");
    }
}

static void ggml_backend_meta_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    const size_t n_bufs = ggml_backend_meta_buffer_n_bufs(buffer);
    const ggml_backend_meta_split_state split_state = ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);
    GGML_ASSERT(ggml_is_contiguous(tensor) || split_state.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);

    if (split_state.n_segments != 1 || split_state.nr[0] != 1) {
        GGML_ASSERT(split_state.axis >= 0 && split_state.axis < GGML_MAX_DIMS);
        GGML_ASSERT(split_state.nr[0] != 0);
        GGML_ASSERT(tensor->ne[3] == 1);

        size_t offset_data = 0;
        std::vector<size_t> simple_offsets(n_bufs, 0);
        if (split_state.axis == GGML_BACKEND_SPLIT_AXIS_0) {
            GGML_ASSERT(tensor->ne[2] == 1);

            const size_t row_stride = tensor->nb[1];
            GGML_ASSERT(offset % row_stride == 0);
            GGML_ASSERT(size   % row_stride == 0);
            const int64_t row_start = offset / row_stride;
            const int64_t row_count = size   / row_stride;
            GGML_ASSERT(row_start + row_count <= tensor->ne[1]);

            const int64_t blck_size = ggml_blck_size(tensor->type);
            for (size_t s = 0; s < split_state.n_segments; s++) {
                for (size_t r = 0; r < split_state.nr[s]; r++) {
                    for (size_t j = 0; j < n_bufs; j++) {
                        ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                        GGML_ASSERT(split_state.ne[s*n_bufs + j] % blck_size == 0);
                        const size_t nbytes = split_state.ne[s*n_bufs + j]/blck_size * tensor->nb[0];
                        ggml_backend_tensor_set_2d(simple_tensor, (const char *) data + offset_data,
                            simple_offsets[j] + row_start * simple_tensor->nb[1], nbytes,
                            row_count, simple_tensor->nb[1], tensor->nb[1]);
                        offset_data       += nbytes;
                        simple_offsets[j] += nbytes;
                    }
                }
            }
            GGML_ASSERT(offset_data*row_count == size);
            ggml_backend_meta_sync_bf16_converted_type(tensor, n_bufs, offset, size);
            return;
        }
        GGML_ASSERT(split_state.axis == GGML_BACKEND_SPLIT_AXIS_1);

        const size_t row_stride = tensor->nb[2];
        GGML_ASSERT(offset % row_stride == 0);
        GGML_ASSERT(size   % row_stride == 0);
        const int64_t row_start = offset / row_stride;
        const int64_t row_count = size   / row_stride;
        GGML_ASSERT(row_start + row_count <= tensor->ne[2]);

        for (size_t s = 0; s < split_state.n_segments; s++) {
            for (size_t r = 0; r < split_state.nr[s]; r++) {
                for (size_t j = 0; j < n_bufs; j++) {
                    ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                    const size_t nbytes = split_state.ne[s*n_bufs + j] * tensor->nb[1];
                    ggml_backend_tensor_set_2d(simple_tensor, (const char *) data + offset_data,
                        simple_offsets[j] + row_start * simple_tensor->nb[2], nbytes,
                        row_count, simple_tensor->nb[2], tensor->nb[2]);
                    offset_data       += nbytes;
                    simple_offsets[j] += nbytes;
                }
            }
        }
        GGML_ASSERT(offset_data*row_count == size);
        ggml_backend_meta_sync_bf16_converted_type(tensor, n_bufs, offset, size);
        return;
    }

    switch (split_state.axis) {
        case GGML_BACKEND_SPLIT_AXIS_0:
        case GGML_BACKEND_SPLIT_AXIS_1:
        case GGML_BACKEND_SPLIT_AXIS_2: {
            // Exploit that tensors are contiguous to splice it with simple tensors as "chunks".
            const size_t chunk_size_full = tensor->nb[split_state.axis + 1];
            GGML_ASSERT(offset % chunk_size_full == 0);
            GGML_ASSERT(size   % chunk_size_full == 0);
            const int64_t i_start =  offset        /chunk_size_full;
            const int64_t i_stop  = (offset + size)/chunk_size_full;
            size_t offset_j = 0;
            for (size_t j = 0; j < n_bufs; j++) {
                ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                const size_t chunk_size_j = simple_tensor->nb[split_state.axis + 1];
                if (chunk_size_j == 0) {
                    continue;
                }
                const size_t simple_offset = i_start * chunk_size_j;
                ggml_backend_tensor_set_2d(simple_tensor, (const char *) data + offset_j, simple_offset, chunk_size_j, i_stop - i_start, chunk_size_j, chunk_size_full);
                offset_j += chunk_size_j;
            }
            GGML_ASSERT(offset_j == chunk_size_full);
        } break;
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED: {
            for (size_t j = 0; j < n_bufs; j++) {
                ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                ggml_backend_tensor_set(simple_tensor, data, offset, size);
            }
        } break;
        case GGML_BACKEND_SPLIT_AXIS_NONE: {
            for (size_t j = 0; j < n_bufs; j++) {
                if (split_state.ne[j] != 0) {
                    ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                    ggml_backend_tensor_set(simple_tensor, data, offset, size);
                }
            }
        } break;
        case GGML_BACKEND_SPLIT_AXIS_PARTIAL: {
            GGML_ASSERT(tensor->type == GGML_TYPE_F32);
            GGML_ASSERT(offset % sizeof(float) == 0);
            GGML_ASSERT(size   % sizeof(float) == 0);
            const size_t n_values = size / sizeof(float);
            size_t n_contributors = 0;
            for (size_t j = 0; j < n_bufs; j++) {
                n_contributors += split_state.ne[j] != 0;
            }
            const bool has_contributor_mask = n_contributors != 0;
            if (!has_contributor_mask) {
                n_contributors = n_bufs;
            }
            std::vector<float> tmp(n_values);
            for (size_t i = 0; i < n_values; i++) {
                tmp[i] = ((const float *) data)[i] / n_contributors;
            }
            std::vector<float> zero;
            if (has_contributor_mask) {
                zero.resize(n_values, 0.0f);
            }
            for (size_t j = 0; j < n_bufs; j++) {
                ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                const float * partial = has_contributor_mask && split_state.ne[j] == 0 ? zero.data() : tmp.data();
                ggml_backend_tensor_set(simple_tensor, partial, offset, size);
            }
        } break;
        default: {
            GGML_ABORT("fatal error");
        }
    }
    ggml_backend_meta_sync_bf16_converted_type(tensor, n_bufs, offset, size);
}

static void ggml_backend_meta_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    const size_t n_bufs = ggml_backend_meta_buffer_n_bufs(buffer);
    const ggml_backend_meta_split_state split_state = ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);
    GGML_ASSERT(ggml_is_contiguous(tensor) || split_state.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED || split_state.axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL);

    if (split_state.n_segments != 1 || split_state.nr[0] != 1) {
        GGML_ASSERT(split_state.axis >= 0 && split_state.axis < GGML_MAX_DIMS);
        GGML_ASSERT(split_state.nr[0] != 0);
        GGML_ASSERT(tensor->ne[3] == 1);

        size_t offset_data = 0;
        std::vector<size_t> simple_offsets(n_bufs, 0);
        if (split_state.axis == GGML_BACKEND_SPLIT_AXIS_0) {
            GGML_ASSERT(tensor->ne[2] == 1);

            const size_t row_stride = tensor->nb[1];
            GGML_ASSERT(offset % row_stride == 0);
            GGML_ASSERT(size   % row_stride == 0);
            const int64_t row_start = offset / row_stride;
            const int64_t row_count = size   / row_stride;
            GGML_ASSERT(row_start + row_count <= tensor->ne[1]);

            const int64_t blck_size = ggml_blck_size(tensor->type);
            // Batch multi-segment SPLIT_AXIS_0 D2H reads (e.g. rs_replay spk/spv/spgb with n_pend=13)
            // into one get_tensor per GPU + CPU gather instead of n_segments*n_bufs synchronous get_2d calls.
            bool can_batch_get = (split_state.n_segments > 1 || split_state.nr[0] > 1) && (row_count > 0);
            size_t max_bytes_j = 0;
            if (can_batch_get) {
                for (size_t j = 0; j < n_bufs; j++) {
                    const ggml_tensor * st = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                    const size_t b_j = (size_t) row_count * st->nb[1];
                    max_bytes_j = std::max(max_bytes_j, b_j);
                }
                if (max_bytes_j > 4u * 1024u * 1024u) {
                    can_batch_get = false;
                }
            }
            if (can_batch_get) {
                std::vector<std::vector<char>> tmp_j(n_bufs);
                for (size_t j = 0; j < n_bufs; j++) {
                    const ggml_tensor * st = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                    const size_t b_j = (size_t) row_count * st->nb[1];
                    if (b_j > 0) {
                        tmp_j[j].resize(b_j);
                        ggml_backend_tensor_get(st, tmp_j[j].data(), (size_t) row_start * st->nb[1], b_j);
                    }
                }
                for (size_t s = 0; s < split_state.n_segments; s++) {
                    for (size_t r = 0; r < split_state.nr[s]; r++) {
                        for (size_t j = 0; j < n_bufs; j++) {
                            const ggml_tensor * st = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                            GGML_ASSERT(split_state.ne[s*n_bufs + j] % blck_size == 0);
                            const size_t nbytes = split_state.ne[s*n_bufs + j]/blck_size * tensor->nb[0];
                            if (nbytes > 0) {
                                for (int64_t row = 0; row < row_count; row++) {
                                    std::memcpy((char *) data + offset_data + (size_t) row * tensor->nb[1],
                                                tmp_j[j].data() + simple_offsets[j] + (size_t) row * st->nb[1],
                                                nbytes);
                                }
                            }
                            offset_data       += nbytes;
                            simple_offsets[j] += nbytes;
                        }
                    }
                }
                GGML_ASSERT(offset_data*row_count == size);
                return;
            }
            for (size_t s = 0; s < split_state.n_segments; s++) {
                for (size_t r = 0; r < split_state.nr[s]; r++) {
                    for (size_t j = 0; j < n_bufs; j++) {
                        const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                        GGML_ASSERT(split_state.ne[s*n_bufs + j] % blck_size == 0);
                        const size_t nbytes = split_state.ne[s*n_bufs + j]/blck_size * tensor->nb[0];
                        ggml_backend_tensor_get_2d(simple_tensor, (char *) data + offset_data,
                            simple_offsets[j] + row_start * simple_tensor->nb[1], nbytes,
                            row_count, simple_tensor->nb[1], tensor->nb[1]);
                        offset_data       += nbytes;
                        simple_offsets[j] += nbytes;
                    }
                }
            }
            GGML_ASSERT(offset_data*row_count == size);
            return;
        }
        GGML_ASSERT(split_state.axis == GGML_BACKEND_SPLIT_AXIS_1);

        const size_t row_stride = tensor->nb[2];
        GGML_ASSERT(offset % row_stride == 0);
        GGML_ASSERT(size   % row_stride == 0);
        const int64_t row_start = offset / row_stride;
        const int64_t row_count = size   / row_stride;
        GGML_ASSERT(row_start + row_count <= tensor->ne[2]);

        for (size_t s = 0; s < split_state.n_segments; s++) {
            for (size_t r = 0; r < split_state.nr[s]; r++) {
                for (size_t j = 0; j < n_bufs; j++) {
                    const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                    const size_t nbytes = split_state.ne[s*n_bufs + j] * tensor->nb[1];
                    ggml_backend_tensor_get_2d(simple_tensor, (char *) data + offset_data,
                        simple_offsets[j] + row_start * simple_tensor->nb[2], nbytes,
                        row_count, simple_tensor->nb[2], tensor->nb[2]);
                    offset_data       += nbytes;
                    simple_offsets[j] += nbytes;
                }
            }
        }
        GGML_ASSERT(offset_data*row_count == size);
        return;
    }

    switch (split_state.axis) {
        case GGML_BACKEND_SPLIT_AXIS_0:
        case GGML_BACKEND_SPLIT_AXIS_1:
        case GGML_BACKEND_SPLIT_AXIS_2: {
            // Exploit that tensors are contiguous to splice it with simple tensors as "chunks".
            const size_t chunk_size_full = tensor->nb[split_state.axis + 1];
            GGML_ASSERT(offset % chunk_size_full == 0);
            GGML_ASSERT(size   % chunk_size_full == 0);
            const int64_t i_start =  offset        /chunk_size_full;
            const int64_t i_stop  = (offset + size)/chunk_size_full;
            size_t offset_j = 0;
            for (size_t j = 0; j < n_bufs; j++){
                const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                const size_t chunk_size_j = simple_tensor->nb[split_state.axis + 1];
                if (chunk_size_j == 0) {
                    continue;
                }
                const size_t simple_offset = i_start * chunk_size_j;
                ggml_backend_tensor_get_2d(simple_tensor, (char *) data + offset_j, simple_offset, chunk_size_j, i_stop - i_start, chunk_size_j, chunk_size_full);
                offset_j += chunk_size_j;
            }
            GGML_ASSERT(offset_j == chunk_size_full);
        } break;
        case GGML_BACKEND_SPLIT_AXIS_PARTIAL: {
            GGML_ASSERT(ggml_backend_buffer_get_usage(tensor->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE);
            [[fallthrough]];
        }
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED: {
            // TODO other simple backend may be better
            const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, 0);
            ggml_backend_tensor_get(simple_tensor, data, offset, size);
        } break;
        case GGML_BACKEND_SPLIT_AXIS_NONE: {
            for (size_t j = 0; j < n_bufs; j++) {
                if (split_state.ne[j] != 0) {
                    const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                    ggml_backend_tensor_get(simple_tensor, data, offset, size);
                    break;
                }
            }
        } break;
        default: {
            GGML_ABORT("fatal error");
        }
    }
}

static void ggml_backend_meta_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    const size_t n_buffers = ggml_backend_meta_buffer_n_bufs(buffer);
    for (size_t i = 0; i < n_buffers; i++) {
        ggml_backend_buffer_clear(ggml_backend_meta_buffer_simple_buffer(buffer, i), value);
    }
}

static void ggml_backend_meta_buffer_reset(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(buffer));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) buffer->context;
    for (size_t i = 0; i < buf_ctx->bufs.size(); i++) {
        ggml_backend_buffer_reset(ggml_backend_meta_buffer_simple_buffer(buffer, i));
    }
}

static void ggml_backend_meta_buffer_get_tensor_n(
        ggml_backend_buffer_t buffer, const ggml_tensor * const * tensors,
        void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors) {
    const size_t n_bufs = ggml_backend_meta_buffer_n_bufs(buffer);
    std::vector<std::vector<const ggml_tensor *>> s_tensors(n_bufs);
    std::vector<std::vector<void *>>              s_data(n_bufs);
    std::vector<std::vector<size_t>>              s_offsets(n_bufs);
    std::vector<std::vector<size_t>>              s_sizes(n_bufs);
    std::vector<size_t>                           fallback;

    for (size_t i = 0; i < n_tensors; ++i) {
        const ggml_tensor * t = tensors[i];
        const size_t off = offsets[i];
        const size_t sz  = sizes[i];
        if (sz == 0) {
            continue;
        }
        const ggml_backend_meta_split_state ss = ggml_backend_meta_get_split_state(t, /*assume_sync =*/ false);
        if (ss.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED ||
                (ss.axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL &&
                 ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE)) {
            s_tensors[0].push_back(ggml_backend_meta_buffer_simple_tensor(t, 0));
            s_data[0].push_back(data[i]);
            s_offsets[0].push_back(off);
            s_sizes[0].push_back(sz);
        } else if (ss.axis == GGML_BACKEND_SPLIT_AXIS_NONE) {
            for (size_t j = 0; j < n_bufs; ++j) {
                if (ss.ne[j] != 0) {
                    s_tensors[j].push_back(ggml_backend_meta_buffer_simple_tensor(t, j));
                    s_data[j].push_back(data[i]);
                    s_offsets[j].push_back(off);
                    s_sizes[j].push_back(sz);
                    break;
                }
            }
        } else if ((ss.axis == GGML_BACKEND_SPLIT_AXIS_0 || ss.axis == GGML_BACKEND_SPLIT_AXIS_1 || ss.axis == GGML_BACKEND_SPLIT_AXIS_2) &&
                ss.n_segments == 1 && ss.nr[0] == 1 && ggml_is_contiguous(t)) {
            const size_t chunk_size_full = t->nb[ss.axis + 1];
            if (chunk_size_full > 0 && off % chunk_size_full == 0 && sz == chunk_size_full) {
                const int64_t i_start = off / chunk_size_full;
                size_t offset_j = 0;
                for (size_t j = 0; j < n_bufs; ++j) {
                    const ggml_tensor * st = ggml_backend_meta_buffer_simple_tensor(t, j);
                    const size_t chunk_size_j = st->nb[ss.axis + 1];
                    if (chunk_size_j == 0) {
                        continue;
                    }
                    s_tensors[j].push_back(st);
                    s_data[j].push_back((char *) data[i] + offset_j);
                    s_offsets[j].push_back((size_t) i_start * chunk_size_j);
                    s_sizes[j].push_back(chunk_size_j);
                    offset_j += chunk_size_j;
                }
            } else {
                fallback.push_back(i);
            }
        } else {
            fallback.push_back(i);
        }
    }

    for (size_t j = 0; j < n_bufs; ++j) {
        if (s_tensors[j].empty()) {
            continue;
        }
        ggml_backend_buffer_t sbuf = s_tensors[j][0]->view_src ? s_tensors[j][0]->view_src->buffer : s_tensors[j][0]->buffer;
        if (sbuf->iface.get_tensor_n != NULL) {
            sbuf->iface.get_tensor_n(sbuf, s_tensors[j].data(), s_data[j].data(), s_offsets[j].data(), s_sizes[j].data(), s_tensors[j].size());
        } else {
            for (size_t k = 0; k < s_tensors[j].size(); ++k) {
                ggml_backend_tensor_get(s_tensors[j][k], s_data[j][k], s_offsets[j][k], s_sizes[j][k]);
            }
        }
    }

    for (size_t idx : fallback) {
        ggml_backend_meta_buffer_get_tensor(tensors[idx]->buffer, tensors[idx], data[idx], offsets[idx], sizes[idx]);
    }
}

static void ggml_backend_meta_buffer_set_tensor_n(
        ggml_backend_buffer_t buffer, ggml_tensor * const * tensors,
        const void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors) {
    const size_t n_bufs = ggml_backend_meta_buffer_n_bufs(buffer);
    std::vector<std::vector<ggml_tensor *>> s_tensors(n_bufs);
    std::vector<std::vector<const void *>>  s_data(n_bufs);
    std::vector<std::vector<size_t>>        s_offsets(n_bufs);
    std::vector<std::vector<size_t>>        s_sizes(n_bufs);
    std::vector<size_t>                     fallback;

    for (size_t i = 0; i < n_tensors; ++i) {
        ggml_tensor * t = tensors[i];
        const size_t off = offsets[i];
        const size_t sz  = sizes[i];
        if (sz == 0) {
            continue;
        }
        const ggml_backend_meta_split_state ss = ggml_backend_meta_get_split_state(t, /*assume_sync =*/ false);
        if (ss.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            for (size_t j = 0; j < n_bufs; ++j) {
                s_tensors[j].push_back(ggml_backend_meta_buffer_simple_tensor(t, j));
                s_data[j].push_back(data[i]);
                s_offsets[j].push_back(off);
                s_sizes[j].push_back(sz);
            }
        } else if (ss.axis == GGML_BACKEND_SPLIT_AXIS_NONE) {
            for (size_t j = 0; j < n_bufs; ++j) {
                if (ss.ne[j] != 0) {
                    s_tensors[j].push_back(ggml_backend_meta_buffer_simple_tensor(t, j));
                    s_data[j].push_back(data[i]);
                    s_offsets[j].push_back(off);
                    s_sizes[j].push_back(sz);
                    break;
                }
            }
        } else if ((ss.axis == GGML_BACKEND_SPLIT_AXIS_0 || ss.axis == GGML_BACKEND_SPLIT_AXIS_1 || ss.axis == GGML_BACKEND_SPLIT_AXIS_2) &&
                ss.n_segments == 1 && ss.nr[0] == 1 && ggml_is_contiguous(t)) {
            const size_t chunk_size_full = t->nb[ss.axis + 1];
            if (chunk_size_full > 0 && off % chunk_size_full == 0 && sz == chunk_size_full) {
                const int64_t i_start = off / chunk_size_full;
                size_t offset_j = 0;
                for (size_t j = 0; j < n_bufs; ++j) {
                    ggml_tensor * st = ggml_backend_meta_buffer_simple_tensor(t, j);
                    const size_t chunk_size_j = st->nb[ss.axis + 1];
                    if (chunk_size_j == 0) {
                        continue;
                    }
                    s_tensors[j].push_back(st);
                    s_data[j].push_back((const char *) data[i] + offset_j);
                    s_offsets[j].push_back((size_t) i_start * chunk_size_j);
                    s_sizes[j].push_back(chunk_size_j);
                    offset_j += chunk_size_j;
                }
            } else {
                fallback.push_back(i);
            }
        } else {
            fallback.push_back(i);
        }
    }

    for (size_t j = 0; j < n_bufs; ++j) {
        if (s_tensors[j].empty()) {
            continue;
        }
        ggml_backend_buffer_t sbuf = s_tensors[j][0]->view_src ? s_tensors[j][0]->view_src->buffer : s_tensors[j][0]->buffer;
        if (sbuf->iface.set_tensor_n != NULL) {
            sbuf->iface.set_tensor_n(sbuf, s_tensors[j].data(), s_data[j].data(), s_offsets[j].data(), s_sizes[j].data(), s_tensors[j].size());
        } else {
            for (size_t k = 0; k < s_tensors[j].size(); ++k) {
                ggml_backend_tensor_set(s_tensors[j][k], s_data[j][k], s_offsets[j][k], s_sizes[j][k]);
            }
        }
    }

    for (size_t idx : fallback) {
        ggml_backend_meta_buffer_set_tensor(tensors[idx]->buffer, tensors[idx], data[idx], offsets[idx], sizes[idx]);
    }
}

static bool ggml_backend_meta_buffer_cpy_tensor_n(
        ggml_backend_buffer_t buffer, const ggml_tensor * const * srcs, ggml_tensor * const * dsts, size_t n_tensors) {
    const size_t n_bufs = ggml_backend_meta_buffer_n_bufs(buffer);
    std::vector<std::vector<const ggml_tensor *>> s_srcs(n_bufs);
    std::vector<std::vector<ggml_tensor *>>       s_dsts(n_bufs);

    for (size_t i = 0; i < n_tensors; ++i) {
        ggml_backend_buffer_t src_buf = srcs[i]->view_src ? srcs[i]->view_src->buffer : srcs[i]->buffer;
        ggml_backend_buffer_t dst_buf = dsts[i]->view_src ? dsts[i]->view_src->buffer : dsts[i]->buffer;
        if (!ggml_backend_buffer_is_meta(src_buf) || !ggml_backend_buffer_is_meta(dst_buf) ||
                ggml_backend_meta_buffer_n_bufs(src_buf) != n_bufs ||
                ggml_backend_meta_buffer_n_bufs(dst_buf) != n_bufs) {
            return false;
        }
        const ggml_backend_meta_split_state ss_src = ggml_backend_meta_get_split_state(srcs[i], /*assume_sync =*/ false);
        const ggml_backend_meta_split_state ss_dst = ggml_backend_meta_get_split_state(dsts[i], /*assume_sync =*/ false);
        if (ss_src.axis != ss_dst.axis || ss_src.n_segments != ss_dst.n_segments ||
                std::memcmp(ss_src.ne, ss_dst.ne, sizeof(ss_src.ne)) != 0 ||
                std::memcmp(ss_src.nr, ss_dst.nr, sizeof(ss_src.nr)) != 0) {
            return false;
        }
        for (size_t j = 0; j < n_bufs; ++j) {
            const ggml_tensor * st_src = ggml_backend_meta_buffer_simple_tensor(srcs[i], j);
            ggml_tensor       * st_dst = ggml_backend_meta_buffer_simple_tensor(dsts[i], j);
            if (!ggml_are_same_layout(st_src, st_dst)) {
                return false;
            }
            if (ggml_nbytes(st_src) > 0) {
                s_srcs[j].push_back(st_src);
                s_dsts[j].push_back(st_dst);
            }
        }
    }

    for (size_t j = 0; j < n_bufs; ++j) {
        if (s_srcs[j].empty()) {
            continue;
        }
        ggml_backend_buffer_t sbuf = s_dsts[j][0]->view_src ? s_dsts[j][0]->view_src->buffer : s_dsts[j][0]->buffer;
        if (sbuf->iface.cpy_tensor_n == NULL) {
            return false;
        }
    }

    for (size_t j = 0; j < n_bufs; ++j) {
        if (s_srcs[j].empty()) {
            continue;
        }
        ggml_backend_buffer_t sbuf = s_dsts[j][0]->view_src ? s_dsts[j][0]->view_src->buffer : s_dsts[j][0]->buffer;
        if (!sbuf->iface.cpy_tensor_n(sbuf, s_srcs[j].data(), s_dsts[j].data(), s_srcs[j].size())) {
            for (size_t k = 0; k < s_srcs[j].size(); ++k) {
                ggml_backend_tensor_copy(s_srcs[j][k], s_dsts[j][k]);
            }
        }
    }
    return true;
}

static const ggml_backend_buffer_i ggml_backend_meta_buffer_iface = {
    /* .free_buffer     = */ ggml_backend_meta_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_meta_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_meta_buffer_init_tensor,
    /* .memset_tensor   = */ ggml_backend_meta_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_meta_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_meta_buffer_get_tensor,
    /* .set_tensor_2d   = */ nullptr,
    /* .get_tensor_2d   = */ nullptr,
    /* .cpy_tensor      = */ nullptr,
    /* .clear           = */ ggml_backend_meta_buffer_clear,
    /* .reset           = */ ggml_backend_meta_buffer_reset,
    /* .set_tensor_n    = */ ggml_backend_meta_buffer_set_tensor_n,
    /* .get_tensor_n    = */ ggml_backend_meta_buffer_get_tensor_n,
    /* .cpy_tensor_n    = */ ggml_backend_meta_buffer_cpy_tensor_n,
};

bool ggml_backend_buffer_is_meta(ggml_backend_buffer_t buf) {
    return buf != nullptr && buf->iface.free_buffer == ggml_backend_meta_buffer_iface.free_buffer;
}

void ggml_backend_meta_buffer_set_usage(ggml_backend_buffer_t buffer, enum ggml_backend_buffer_usage usage) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(buffer));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) buffer->context;
    for (size_t i = 0; i < buf_ctx->bufs.size(); i++) {
        if (buf_ctx->bufs[i]) {
            ggml_backend_buffer_set_usage(buf_ctx->bufs[i].get(), usage);
        }
    }
}

static ggml_backend_buffer_t ggml_backend_meta_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    const size_t n_simple_bufts = ggml_backend_meta_buft_n_bufts(buft);

    const ggml_init_params params = {
        /*.mem_size   =*/ 1024*1024*ggml_tensor_overhead(), // FIXME
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_backend_meta_simple_tensor_container stc_static;
    std::array<ggml_backend_meta_simple_tensor_container, ggml_backend_meta_buffer_context::N_COMPUTE_SLOTS> stc_compute_arr = {{
        ggml_backend_meta_simple_tensor_container(params, n_simple_bufts),
        ggml_backend_meta_simple_tensor_container(params, n_simple_bufts),
        ggml_backend_meta_simple_tensor_container(params, n_simple_bufts),
        ggml_backend_meta_simple_tensor_container(params, n_simple_bufts),
        ggml_backend_meta_simple_tensor_container(params, n_simple_bufts),
    }};

    size_t max_size = 0;
    std::vector<ggml_backend_buffer_t> bufs;
    bufs.reserve(n_simple_bufts);
    for (size_t i = 0; i < n_simple_bufts; i++) {
        bufs.push_back(ggml_backend_buft_alloc_buffer(ggml_backend_meta_buft_simple_buft(buft, i), size));
        GGML_ASSERT(bufs.back() != nullptr);
        max_size = std::max(max_size, ggml_backend_buffer_get_size(bufs.back()));
    }
    ggml_backend_meta_buffer_context * buf_ctx = new ggml_backend_meta_buffer_context(stc_static, stc_compute_arr, bufs);

    return ggml_backend_buffer_init(buft, ggml_backend_meta_buffer_iface, buf_ctx, max_size);
}

static ggml_backend_buffer_t ggml_backend_meta_buffer_type_alloc_buffer_n(ggml_backend_buffer_type_t buft, ggml_tensor ** tensors, int n_tensors) {
    const size_t n_simple_bufts = ggml_backend_meta_buft_n_bufts(buft);

    constexpr size_t compute_headroom = 32; // Maximum number of views per statically allocated tensor that can be created between evals.
    constexpr size_t compute_headroom_min = 256; // A buffer with few tensors can still get many views, e.g. a KV cache shared by many layers.
    const ggml_init_params params_static = {
        /*.mem_size   =*/ n_tensors * ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    const ggml_init_params params_compute = {
        /*.mem_size   =*/ std::max(compute_headroom * n_tensors, compute_headroom_min) * ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_backend_meta_simple_tensor_container stc_static(params_static, n_simple_bufts);
    std::array<ggml_backend_meta_simple_tensor_container, ggml_backend_meta_buffer_context::N_COMPUTE_SLOTS> stc_compute_arr = {{
        ggml_backend_meta_simple_tensor_container(params_compute, n_simple_bufts),
        ggml_backend_meta_simple_tensor_container(params_compute, n_simple_bufts),
        ggml_backend_meta_simple_tensor_container(params_compute, n_simple_bufts),
        ggml_backend_meta_simple_tensor_container(params_compute, n_simple_bufts),
        ggml_backend_meta_simple_tensor_container(params_compute, n_simple_bufts),
    }};

    std::vector<ggml_backend_buffer_t> bufs(n_simple_bufts, nullptr);
    ggml_backend_meta_buffer_context * meta_buf_ctx = new ggml_backend_meta_buffer_context(stc_static, stc_compute_arr, bufs);

    ggml_backend_buffer_t meta_buf = ggml_backend_buffer_init(buft, ggml_backend_meta_buffer_iface, meta_buf_ctx, 0);
    for (int i = 0; i < n_tensors; i++) {
        ggml_tensor * t = tensors[i];
        t->buffer = meta_buf;
        ggml_backend_meta_buffer_init_tensor_impl(meta_buf_ctx->stc_static, t);
        t->data = (void *) 0x2000000000000000; // FIXME
    }
    for (size_t i = 0; i < n_simple_bufts; i++) {
        ggml_context * ctx = meta_buf_ctx->stc_static.ctxs[i].get();
        ggml_backend_buffer_type_t simple_buft = ggml_backend_meta_buft_simple_buft(buft, i);

        // If a ggml_context only has zero-sized tensors, ggml_backend_alloc_ctx_tensors_from_buft returns NULL.
        // For those edge cases, allocate a dummy buffer instead.
        bool any_nonzero_slice = false;
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (ggml_nelements(t) != 0) {
                any_nonzero_slice = true;
                break;
            }
        }
        if (any_nonzero_slice) {
            meta_buf_ctx->bufs[i].reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx, simple_buft));
        } else {
            meta_buf_ctx->bufs[i].reset(ggml_backend_buft_alloc_buffer(simple_buft, 0));
            for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
                t->buffer = meta_buf_ctx->bufs[i].get();
            }
        }
        GGML_ASSERT(meta_buf_ctx->bufs[i]);
        meta_buf->size = std::max(meta_buf->size, ggml_backend_buffer_get_size(meta_buf_ctx->bufs[i].get()));
    }
    return meta_buf;
}

//
// meta backend
//

static ggml_guid_t ggml_backend_meta_guid() {
    static ggml_guid guid = {0xf1, 0x0e, 0x34, 0xcf, 0x9c, 0x6f, 0x43, 0xcb, 0x96, 0x92, 0xbe, 0x8e, 0xbb, 0x71, 0x3f, 0xda};
    return &guid;
}

struct ggml_backend_meta_context {
    static constexpr size_t N_GRAPH_SLOTS = 4;
    struct cgraph_config {
        ggml_cgraph   cgraph_view = {};
        ggml_cgraph * cgraph_main = nullptr;
        int           offset      = 0; // Node offset vs. original graph

        std::vector<ggml_cgraph *> cgraphs_aux;
    };
    struct backend_config {
        ggml_backend_t backend;

        ggml_cgraph *                        shared_cgraph[N_GRAPH_SLOTS] = {};
        std::vector<cgraph_config>           cgraphs[N_GRAPH_SLOTS];
        std::vector<ggml_tensor *>           nodes[N_GRAPH_SLOTS];
        std::vector<ggml_backend_buffer_ptr> bufs;

        backend_config(ggml_backend_t backend, const size_t n_reduce_steps) : backend(backend) {
            bufs.resize(n_reduce_steps);
        }
    };
    std::string                 name;
    std::vector<backend_config> backend_configs;
    ggml_context_ptr            ctx[N_GRAPH_SLOTS];
    std::vector<ggml_cgraph *>  cgraphs_aux[N_GRAPH_SLOTS];
    std::vector<ggml_tensor *>  nodes_aux[N_GRAPH_SLOTS];
    size_t                      n_reduce_steps;
    int                         max_nnodes[N_GRAPH_SLOTS]    = {};
    size_t                      max_tmp_size                 = 0;
    size_t                      max_subgraphs[N_GRAPH_SLOTS] = {};
    size_t                      n_subgraphs[N_GRAPH_SLOTS]   = {};
    std::vector<bool>           subgraph_needs_allreduce[N_GRAPH_SLOTS];
    uint64_t                    uid[N_GRAPH_SLOTS]           = {};
    size_t                      active_slot                  = 0;
    size_t                      next_slot                    = 0;

    void *                               comm_ctx               = nullptr;
    ggml_backend_comm_allreduce_tensor_t comm_allreduce         = nullptr;
    ggml_backend_comm_allreduce_tensor_t comm_prepare_allreduce = nullptr;

    // Persistent prelaunch worker thread for 2-GPU tensor-split subgraph 0 (avoids per-call
    // pthread create/join jitter and cold CUDA runtime TLS on backend 1).
    // Uses a lock-free Dekker handshake + adaptive _mm_pause() spin (NV_OPT_META_SPIN_MS,
    // default 25 ms) so active decode/MTP rounds wake in <1 us with zero futex overhead,
    // while sleeping at 0% CPU when idle between requests.
    struct prelaunch_worker {
        std::thread             th;
        std::mutex              mtx;
        std::condition_variable cv_work;
        std::condition_variable cv_done;
        std::atomic<bool>       has_work{false};
        std::atomic<bool>       done{true};
        std::atomic<bool>       stop{false};
        std::atomic<bool>       worker_sleeping{false};
        std::atomic<bool>       waiter_sleeping{false};
        ggml_backend_t          backend = nullptr;
        ggml_cgraph *           cgraph  = nullptr;
        ggml_status             status  = GGML_STATUS_SUCCESS;

        static inline void cpu_pause() {
#if defined(__x86_64__) || defined(_M_X64)
            _mm_pause();
#else
            std::this_thread::yield();
#endif
        }

        static int64_t spin_timeout_us() {
            static const int64_t val = []() -> int64_t {
                const char * e = std::getenv("NV_OPT_META_SPIN_MS");
                if (e == nullptr || e[0] == '\0') {
                    return 25000; // 25 ms covers tg128 (~7.5 ms), 27B (~19 ms), and MTP (~1-11 ms)
                }
                const int64_t ms = std::strtoll(e, nullptr, 10);
                return ms > 0 ? ms * 1000 : 0;
            }();
            return val;
        }

        void ensure_started() {
            if (th.joinable()) {
                return;
            }
            th = std::thread([this]() {
                const int64_t max_spin_us = spin_timeout_us();
                for (;;) {
                    if (max_spin_us > 0 && !has_work.load(std::memory_order_acquire) && !stop.load(std::memory_order_acquire)) {
                        const auto t0 = std::chrono::steady_clock::now();
                        uint32_t it = 0;
                        while (!has_work.load(std::memory_order_acquire) && !stop.load(std::memory_order_acquire)) {
                            cpu_pause();
                            if ((++it & 4095u) == 0) {
                                const auto dt = std::chrono::duration_cast<std::chrono::microseconds>(
                                    std::chrono::steady_clock::now() - t0).count();
                                if (dt >= max_spin_us) {
                                    break;
                                }
                            }
                        }
                    }
                    if (!has_work.load(std::memory_order_acquire)) {
                        std::unique_lock<std::mutex> lk(mtx);
                        worker_sleeping.store(true, std::memory_order_seq_cst);
                        if (!has_work.load(std::memory_order_seq_cst) && !stop.load(std::memory_order_seq_cst)) {
                            cv_work.wait(lk, [&]() {
                                return stop.load(std::memory_order_acquire) || has_work.load(std::memory_order_acquire);
                            });
                        }
                        worker_sleeping.store(false, std::memory_order_release);
                        if (stop.load(std::memory_order_acquire) && !has_work.load(std::memory_order_acquire)) {
                            return;
                        }
                    }
                    status = ggml_backend_graph_compute_async(backend, cgraph);
                    has_work.store(false, std::memory_order_release);
                    done.store(true, std::memory_order_seq_cst);
                    if (waiter_sleeping.load(std::memory_order_seq_cst)) {
                        std::lock_guard<std::mutex> lk(mtx);
                        cv_done.notify_one();
                    }
                }
            });
        }

        void submit(ggml_backend_t b, ggml_cgraph * cg) {
            ensure_started();
            backend = b;
            cgraph  = cg;
            status  = GGML_STATUS_SUCCESS;
            done.store(false, std::memory_order_release);
            has_work.store(true, std::memory_order_seq_cst);
            if (worker_sleeping.load(std::memory_order_seq_cst)) {
                std::lock_guard<std::mutex> lk(mtx);
                cv_work.notify_one();
            }
        }

        ggml_status wait() {
            for (int s = 0; s < 200000 && !done.load(std::memory_order_acquire); ++s) {
                cpu_pause();
            }
            if (!done.load(std::memory_order_acquire)) {
                std::unique_lock<std::mutex> lk(mtx);
                waiter_sleeping.store(true, std::memory_order_seq_cst);
                if (!done.load(std::memory_order_seq_cst)) {
                    cv_done.wait(lk, [&]() { return done.load(std::memory_order_acquire); });
                }
                waiter_sleeping.store(false, std::memory_order_release);
            }
            return status;
        }

        ~prelaunch_worker() {
            if (th.joinable()) {
                stop.store(true, std::memory_order_seq_cst);
                {
                    std::lock_guard<std::mutex> lk(mtx);
                }
                cv_work.notify_one();
                th.join();
            }
        }
    };
    prelaunch_worker prelauncher;

    ggml_backend_meta_context(ggml_backend_dev_t meta_dev, const char * params) {
        const size_t n_devs = ggml_backend_meta_dev_n_devs(meta_dev);
        n_reduce_steps = std::ceil(std::log2(n_devs));
        name = "Meta(";
        std::vector<ggml_backend_t> simple_backends;
        backend_configs.reserve(n_devs);
        simple_backends.reserve(n_devs);
        for (size_t i = 0; i < n_devs; i++) {
            ggml_backend_dev_t simple_dev = ggml_backend_meta_dev_simple_dev(meta_dev, i);
            if (i > 0) {
                name += ",";
            }
            name += ggml_backend_dev_name(simple_dev);
            simple_backends.push_back(ggml_backend_dev_init(simple_dev, params));
            backend_configs.emplace_back(simple_backends.back(), n_reduce_steps);
        }
        name += ")";

        if (n_devs > 1) {
            ggml_backend_comm_init_t comm_init = (ggml_backend_comm_init_t) ggml_backend_reg_get_proc_address(
                ggml_backend_dev_backend_reg(ggml_backend_get_device(simple_backends[0])), "ggml_backend_comm_init");
            if (comm_init != nullptr) {
                comm_ctx = comm_init(simple_backends.data(), simple_backends.size());
            }
        }
        if (comm_ctx != nullptr) {
            comm_allreduce = (ggml_backend_comm_allreduce_tensor_t)
                ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(
                    ggml_backend_get_device(simple_backends[0])), "ggml_backend_comm_allreduce_tensor");
            GGML_ASSERT(comm_allreduce != nullptr);
            comm_prepare_allreduce = (ggml_backend_comm_allreduce_tensor_t)
                ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(
                    ggml_backend_get_device(simple_backends[0])), "ggml_backend_comm_prepare_allreduce_tensor");
        }
    }

    ~ggml_backend_meta_context() {
        if (comm_ctx != nullptr) {
            ggml_backend_comm_free_t comm_free = (ggml_backend_comm_free_t) ggml_backend_reg_get_proc_address(
                ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_configs[0].backend)), "ggml_backend_comm_free");
            GGML_ASSERT(comm_free != nullptr);
            comm_free(comm_ctx);
        }
        for (auto & bc : backend_configs) {
            ggml_backend_free(bc.backend);
        }
    }
};

static const char * ggml_backend_meta_get_name(ggml_backend_t backend) {
    GGML_ASSERT(ggml_backend_is_meta(backend));
    const ggml_backend_meta_context * backend_ctx = (const ggml_backend_meta_context *) backend->context;
    return backend_ctx->name.c_str();
}

static void ggml_backend_meta_free(ggml_backend_t backend) {
    GGML_ASSERT(ggml_backend_is_meta(backend));
    ggml_backend_meta_context * backend_ctx = (ggml_backend_meta_context *) backend->context;
    delete backend_ctx;
    delete backend;
}

static void ggml_backend_meta_set_tensor_async(ggml_backend_t backend, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    const size_t n_backends = ggml_backend_meta_n_backends(backend);
    const ggml_backend_meta_split_state split_state = ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);
    if (!ggml_is_contiguous(tensor) || split_state.n_segments != 1 || split_state.nr[0] != 1 ||
            split_state.axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL) {
        ggml_backend_meta_buffer_set_tensor(tensor->buffer, tensor, data, offset, size);
        return;
    }

    switch (split_state.axis) {
        case GGML_BACKEND_SPLIT_AXIS_0:
        case GGML_BACKEND_SPLIT_AXIS_1:
        case GGML_BACKEND_SPLIT_AXIS_2: {
            // Exploit that tensors are contiguous to splice it with simple tensors as "chunks".
            const size_t chunk_size_full = tensor->nb[split_state.axis + 1];
            if (offset % chunk_size_full != 0 || size % chunk_size_full != 0) {
                ggml_backend_meta_buffer_set_tensor(tensor->buffer, tensor, data, offset, size);
                return;
            }
            const int64_t i_start =  offset        /chunk_size_full;
            const int64_t i_stop  = (offset + size)/chunk_size_full;
            size_t offset_j = 0;
            for (size_t j = 0; j < n_backends; j++){
                ggml_backend_t simple_backend = ggml_backend_meta_simple_backend(backend, j);
                ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                const size_t chunk_size_j = simple_tensor->nb[split_state.axis + 1];
                if (chunk_size_j == 0) {
                    continue;
                }
                const size_t simple_offset = (size_t) i_start * chunk_size_j;
                ggml_backend_tensor_set_2d_async(simple_backend, simple_tensor, (const char *) data + offset_j, simple_offset, chunk_size_j,
                    i_stop - i_start, chunk_size_j, chunk_size_full);
                offset_j += chunk_size_j;
            }
            GGML_ASSERT(offset_j == chunk_size_full);
        } break;
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED: {
            for (size_t j = 0; j < n_backends; j++) {
                ggml_backend_tensor_set_async(
                    ggml_backend_meta_simple_backend(backend, j), ggml_backend_meta_buffer_simple_tensor(tensor, j), data, offset, size);
            }
        } break;
        case GGML_BACKEND_SPLIT_AXIS_NONE: {
            for (size_t j = 0; j < n_backends; j++) {
                if (split_state.ne[j] != 0) {
                    ggml_backend_tensor_set_async(
                        ggml_backend_meta_simple_backend(backend, j), ggml_backend_meta_buffer_simple_tensor(tensor, j), data, offset, size);
                }
            }
        } break;
        default: {
            GGML_ABORT("fatal error");
        }
    }
    ggml_backend_meta_sync_bf16_converted_type(tensor, n_backends, offset, size);
}

static void ggml_backend_meta_get_tensor_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    const size_t n_backends = ggml_backend_meta_n_backends(backend);
    GGML_ASSERT(offset == 0);

    const ggml_backend_meta_split_state split_state = ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);
    GGML_ASSERT(ggml_is_contiguous(tensor) || split_state.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED || split_state.axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL);
    GGML_ASSERT(split_state.n_segments == 1);
    GGML_ASSERT(split_state.nr[0]      == 1);

    switch (split_state.axis) {
        case GGML_BACKEND_SPLIT_AXIS_0:
        case GGML_BACKEND_SPLIT_AXIS_1:
        case GGML_BACKEND_SPLIT_AXIS_2: {
            // Exploit that tensors are contiguous to splice it with simple tensors as "chunks".
            const size_t chunk_size_full = tensor->nb[split_state.axis + 1];
            GGML_ASSERT(offset % chunk_size_full == 0);
            GGML_ASSERT(size   % chunk_size_full == 0);
            const int64_t i_start =  offset        /chunk_size_full;
            const int64_t i_stop  = (offset + size)/chunk_size_full;
            size_t offset_j = 0;
            for (size_t j = 0; j < n_backends; j++){
                ggml_backend_t simple_backend = ggml_backend_meta_simple_backend(backend, j);
                const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                const size_t chunk_size_j = simple_tensor->nb[split_state.axis + 1];
                if (chunk_size_j == 0) {
                    continue;
                }
                ggml_backend_tensor_get_2d_async(simple_backend, simple_tensor, (char *) data + offset_j, offset, chunk_size_j,
                    i_stop - i_start, chunk_size_j, chunk_size_full);
                offset_j += chunk_size_j;
            }
            GGML_ASSERT(offset_j == chunk_size_full);
        } break;
        case GGML_BACKEND_SPLIT_AXIS_PARTIAL: {
            GGML_ASSERT(ggml_backend_buffer_get_usage(tensor->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE);
            [[fallthrough]];
        }
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED: {
            // TODO other simple backend may be better
            ggml_backend_t simple_backend = ggml_backend_meta_simple_backend(backend, 0);
            const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, 0);
            ggml_backend_tensor_get_async(simple_backend, simple_tensor, data, offset, size);
        } break;
        case GGML_BACKEND_SPLIT_AXIS_NONE: {
            for (size_t j = 0; j < n_backends; j++) {
                if (split_state.ne[j] != 0) {
                    ggml_backend_t simple_backend = ggml_backend_meta_simple_backend(backend, j);
                    const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                    ggml_backend_tensor_get_async(simple_backend, simple_tensor, data, offset, size);
                    break;
                }
            }
        } break;
        default: {
            GGML_ABORT("fatal error");
        }
    }
}

static void ggml_backend_meta_synchronize(ggml_backend_t backend) {
    const size_t n_backends = ggml_backend_meta_n_backends(backend);
    for (size_t i = 0; i < n_backends; i++) {
        ggml_backend_synchronize(ggml_backend_meta_simple_backend(backend, i));
    }
}

static enum ggml_status ggml_backend_meta_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    GGML_ASSERT(cgraph->grads == nullptr);
    const size_t n_backends = ggml_backend_meta_n_backends(backend);
    ggml_backend_meta_context * backend_ctx = (ggml_backend_meta_context *) backend->context;

    // If one of the cached cgraph slots matches cgraph->uid, skip rebuilding the subgraphs per simple backend.
    size_t slot = 0;
    bool needs_rebuild = true;
    if (cgraph->uid != 0) {
        for (size_t s = 0; s < ggml_backend_meta_context::N_GRAPH_SLOTS; ++s) {
            if (backend_ctx->uid[s] == cgraph->uid) {
                slot = s;
                needs_rebuild = false;
                break;
            }
        }
    }
    if (needs_rebuild) {
        slot = backend_ctx->next_slot;
        backend_ctx->next_slot = (backend_ctx->next_slot + 1) % ggml_backend_meta_context::N_GRAPH_SLOTS;
    }
    backend_ctx->active_slot = slot;

    bool max_nnodes_raised = false;
    if (cgraph->n_nodes > backend_ctx->max_nnodes[slot]) {
        for (size_t j = 0; j < n_backends; j++) {
            auto & bcj = backend_ctx->backend_configs[j];
            bcj.nodes[slot].resize(cgraph->n_nodes);
            bcj.cgraphs[slot].resize(cgraph->n_nodes);
        }
        backend_ctx->subgraph_needs_allreduce[slot].resize(cgraph->n_nodes, false);
        backend_ctx->max_nnodes[slot] = cgraph->n_nodes;
        max_nnodes_raised = true;
        assert(needs_rebuild);
    }

    if (needs_rebuild) {
        std::vector<ggml_backend_buffer_t> used_buffers;
        used_buffers.reserve(8);
        auto add_used_buf = [&](ggml_backend_buffer_t b) {
            if (!ggml_backend_buffer_is_meta(b)) {
                return;
            }
            for (ggml_backend_buffer_t existing : used_buffers) {
                if (existing == b) {
                    return;
                }
            }
            used_buffers.push_back(b);
        };
        for (int i = 0; i < cgraph->n_leafs; i++) {
            add_used_buf(cgraph->leafs[i]->buffer);
        }
        for (int i = 0; i < cgraph->n_nodes; i++) {
            const ggml_tensor * node = cgraph->nodes[i];
            add_used_buf(node->buffer);
            for (int j = 0; j < GGML_MAX_SRC; j++) {
                if (node->src[j] != nullptr) {
                    add_used_buf(node->src[j]->buffer);
                }
            }
        }
        for (ggml_backend_buffer_t buf : used_buffers) {
            ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) buf->context;
            buf_ctx->stc_compute_index_next = (buf_ctx->stc_compute_index + 1) % ggml_backend_meta_buffer_context::N_COMPUTE_SLOTS;
            ggml_backend_meta_simple_tensor_container & stc = buf_ctx->stc_compute[buf_ctx->stc_compute_index_next];
            for (ggml_context_ptr & ctx : stc.ctxs) {
                ggml_reset(ctx.get());
            }
            stc.simple_tensors.clear();
        }
        size_t n_subgraphs  = 0;
        size_t max_tmp_size = 0;

        for (int i = 0; i < cgraph->n_nodes; i++) {
            ggml_tensor * node = cgraph->nodes[i];
            if (!ggml_backend_buffer_is_meta(node->buffer)) {
                // [TAG_META_HOST_VIEWS]
                GGML_ASSERT(ggml_backend_meta_is_host_view(node));

                // keep the node as is, mapping it to a simple tensor is not possible
                for (size_t j = 0; j < n_backends; j++) {
                    backend_ctx->backend_configs[j].nodes[slot][i] = node;
                }
                continue;
            }
            ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) node->buffer->context;
            const uintptr_t key = (uintptr_t) node;
            auto * arr = buf_ctx->stc_static.simple_tensors.find(key);
            if (arr == nullptr) {
                for (size_t s = 0; s < ggml_backend_meta_buffer_context::N_COMPUTE_SLOTS; ++s) {
                    const size_t si = (buf_ctx->stc_compute_index + s) % ggml_backend_meta_buffer_context::N_COMPUTE_SLOTS;
                    arr = buf_ctx->stc_compute[si].simple_tensors.find(key);
                    if (arr != nullptr) {
                        break;
                    }
                }
            }
            GGML_ASSERT(arr != nullptr);
            for (size_t j = 0; j < n_backends; j++) {
                backend_ctx->backend_configs[j].nodes[slot][i] = (*arr)[j];
                GGML_ASSERT(backend_ctx->backend_configs[j].nodes[slot][i]);
            }
        }

        {
            // For MoE models it may make sense to delay the AllReduce in order to reduce I/O:
            auto get_i_delayed_branch = [&](const int i) -> int {
                int id = i; // i_delayed
                int idr = i; // i_delayed return, last safe return value

                ggml_tensor * node = cgraph->nodes[id];
                int32_t n_used = ggml_node_get_use_count(cgraph, id);

                // Skip MIRRORED nodes that don't consume node
                auto skip_unrelated = [&]() {
                    while (id + 1 < cgraph->n_nodes) {
                        ggml_tensor * next = cgraph->nodes[id+1];
                        if (ggml_backend_meta_get_split_state(next, false).axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                            break;
                        }
                        bool safe = true;
                        for (int s = 0; s < GGML_MAX_SRC; s++) {
                            if (next->src[s] == nullptr) {
                                continue;
                            }
                            if (next->src[s] == node) {
                                safe = false;
                                break;
                            }
                            if (ggml_backend_meta_get_split_state(next->src[s], false).axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                                safe = false;
                                break;
                            }
                        }
                        if (!safe) {
                            break;
                        }
                        id++;
                    }
                };

                // Chain of MULs with MIRRORED src[1], returns false at the end of the graph
                auto absorb_muls = [&]() -> bool {
                    while (true) {
                        skip_unrelated();
                        if (id + 1 >= cgraph->n_nodes) {
                            return false;
                        }
                        ggml_tensor * next = cgraph->nodes[id+1];
                        if (n_used == 1 && next->op == GGML_OP_MUL && next->src[0] == node &&
                                ggml_backend_meta_get_split_state(next->src[1], false).axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                            node = next;
                            id++;
                            idr = id;
                            n_used = ggml_node_get_use_count(cgraph, id);
                        } else {
                            return true;
                        }
                    }
                };

                // MULs before the PARTIAL bias (e.g. a per-expert weight scale): sum_j(s*p_j + b/n) == s*sum_j(p_j) + b
                if (!absorb_muls()) {
                    return idr;
                }
                {
                    ggml_tensor * next = cgraph->nodes[id+1];
                    if (n_used == 1 && next->op == GGML_OP_ADD_ID && next->src[0] == node &&
                            ggml_backend_meta_get_split_state(next->src[1], false).axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL &&
                            ggml_backend_meta_get_split_state(next->src[2], false).axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                        node = next;
                        id++;
                        idr = id;
                        n_used = ggml_node_get_use_count(cgraph, id);
                    }
                }
                if (!absorb_muls()) {
                    return idr;
                }

                if (n_used != node->ne[1] || id + 2*n_used-1 >= cgraph->n_nodes) {
                    return idr;
                }
                for (int32_t k = 0; k < n_used; k++) {
                    ggml_tensor * next = cgraph->nodes[id+1];
                    if (next->op != GGML_OP_VIEW || next->view_src != node || next->view_offs != k*node->nb[1] ||
                            next->ne[0] != node->ne[0] || next->ne[1] != node->ne[2] || next->nb[1] != node->nb[2] ||
                            ggml_node_get_use_count(cgraph, id+1) != 1) {
                        return idr;
                    }
                    id++;
                }
                {
                    ggml_tensor * next = cgraph->nodes[id+1];
                    if (next->op != GGML_OP_ADD || next->src[0] != cgraph->nodes[id - (n_used-1)] ||
                            next->src[1] != cgraph->nodes[id - (n_used-2)] || ggml_node_get_use_count(cgraph, id+1) != 1) {
                        return idr;
                    }
                    id++;
                }
                for (int32_t k = 0; k < n_used - 2; k++) {
                    ggml_tensor * next = cgraph->nodes[id+1];
                    if (next->op != GGML_OP_ADD || next->src[0] != cgraph->nodes[id] ||
                            next->src[1] != cgraph->nodes[id - (n_used-2)] || ggml_node_get_use_count(cgraph, id+1) != 1) {
                        return idr;
                    }
                    id++;
                }
                idr = id;
                return idr;
            };

            // AllReduce(a) + AllReduce(b) == AllReduce(a + b) for independent partial branches.
            auto get_i_delayed = [&](const int i) -> int {
                const int i_delayed = get_i_delayed_branch(i);
                ggml_tensor * node = cgraph->nodes[i_delayed];

                if (ggml_node_get_use_count(cgraph, i_delayed) != 1) {
                    return i_delayed;
                }

                for (int id = i_delayed + 1; id < cgraph->n_nodes; id++) {
                    ggml_tensor * next = cgraph->nodes[id];
                    if (next->view_src == node) {
                        return i_delayed;
                    }
                    for (int s = 0; s < GGML_MAX_SRC; s++) {
                        if (next->src[s] == node) {
                            return i_delayed;
                        }
                    }

                    if (next->view_src != nullptr && next->view_src->op == GGML_OP_NONE && ggml_backend_buffer_is_host(next->view_src->buffer)) {
                        continue;
                    }
                    if (ggml_backend_meta_get_split_state(next, false).axis != GGML_BACKEND_SPLIT_AXIS_PARTIAL) {
                        continue;
                    }

                    const int i_other = id;
                    const int i_other_delayed = get_i_delayed_branch(i_other);
                    ggml_tensor * other = cgraph->nodes[i_other_delayed];
                    if (ggml_node_get_use_count(cgraph, i_other_delayed) != 1 || i_other_delayed + 1 >= cgraph->n_nodes) {
                        return i_delayed;
                    }

                    ggml_tensor * sum = cgraph->nodes[i_other_delayed + 1];
                    if (sum->op != GGML_OP_ADD ||
                            !ggml_are_same_shape(node, other) || node->type != other->type || sum->type != node->type ||
                            !((sum->src[0] == node && sum->src[1] == other) ||
                              (sum->src[0] == other && sum->src[1] == node)) ||
                            ggml_backend_meta_get_split_state(sum, false).axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                        return i_delayed;
                    }

                    for (size_t j = 0; j < n_backends; j++) {
                        auto & bcj = backend_ctx->backend_configs[j];
                        const bool compute       = bcj.nodes[slot][i]->flags       & GGML_TENSOR_FLAG_COMPUTE;
                        const bool compute_other = bcj.nodes[slot][i_other]->flags & GGML_TENSOR_FLAG_COMPUTE;
                        if (compute != compute_other) {
                            return i_delayed;
                        }
                    }
                    return i_other_delayed + 1;
                }
                return i_delayed;
            };

            int i_start = 0;
            for (int i = 0; i < cgraph->n_nodes; i++) {
                ggml_tensor * node = cgraph->nodes[i];
                if (node->view_src != nullptr && node->view_src->op == GGML_OP_NONE && ggml_backend_buffer_is_host(node->view_src->buffer)) {
                    continue;
                }
                const ggml_backend_meta_split_state split_state = ggml_backend_meta_get_split_state(node, /*assume_sync =*/ false);
                const bool needs_ar = (split_state.axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL);
                const bool new_subgraph = i + 1 == cgraph->n_nodes || needs_ar;
                if (!new_subgraph) {
                    continue;
                }

                const int i_delayed = get_i_delayed(i);
                if (needs_ar) {
                    max_tmp_size = std::max(max_tmp_size, ggml_nbytes(cgraph->nodes[i_delayed]));
                }

                // If we can delay the AllReduce we need to consider the interaction with zero-sized tensor slices.
                // A backend with such a slice would normally have valid data after participating in the AllReduce with a node that has
                //     its compute flag disabled and thus gets its data zeroed out.
                // If the AllReduce is delayed then the dependent nodes until that point also need to have their compute flag disabled,
                //     while unrelated nodes skipped over by get_i_delayed must keep their compute flag intact.
                if (i_delayed > i) {
                    for (size_t j = 0; j < n_backends; j++) {
                        auto & bcj = backend_ctx->backend_configs[j];
                        if ((bcj.nodes[slot][i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                            std::set<const ggml_tensor *> disabled;
                            disabled.insert(bcj.nodes[slot][i]);
                            for (int ii = i + 1; ii <= i_delayed; ii++) {
                                ggml_tensor * node_ii = bcj.nodes[slot][ii];
                                if ((node_ii->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                                    disabled.insert(node_ii);
                                    continue;
                                }
                                bool depends = node_ii->view_src != nullptr && disabled.count(node_ii->view_src);
                                for (int s = 0; !depends && s < GGML_MAX_SRC; s++) {
                                    if (node_ii->src[s] != nullptr && disabled.count(node_ii->src[s])) {
                                        depends = true;
                                    }
                                }
                                if (depends) {
                                    node_ii->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
                                    disabled.insert(node_ii);
                                }
                            }
                        }
                    }
                }

                i = i_delayed;

                for (size_t j = 0; j < n_backends; j++) {
                    auto & bcj = backend_ctx->backend_configs[j];
                    bcj.cgraphs[slot][n_subgraphs].offset = i_start;
                }
                backend_ctx->subgraph_needs_allreduce[slot][n_subgraphs] = needs_ar;
                n_subgraphs++;
                i_start = i + 1;
            }
            GGML_ASSERT(i_start == cgraph->n_nodes);
        }

        backend_ctx->uid[slot]         = cgraph->uid;
        backend_ctx->n_subgraphs[slot] = n_subgraphs;

        if (max_tmp_size > backend_ctx->max_tmp_size) {
            for (size_t j = 0; j < n_backends; j++) {
                auto & bcj = backend_ctx->backend_configs[j];
                for (size_t i = 0; i < backend_ctx->n_reduce_steps; i++) {
                    bcj.bufs[i].reset(ggml_backend_alloc_buffer(bcj.backend, max_tmp_size));
                }
            }
            backend_ctx->max_tmp_size = max_tmp_size;
        }

        if (max_nnodes_raised || n_subgraphs > backend_ctx->max_subgraphs[slot]) {
            backend_ctx->max_subgraphs[slot] = std::max(backend_ctx->max_subgraphs[slot], n_subgraphs);
            const size_t n_nodes_per_device = 3 * backend_ctx->n_reduce_steps; // tmp + ADD (+zeroing) graph per step and device
            const size_t n_cgraphs_per_device = 2 * backend_ctx->n_reduce_steps; // ADD ( + zeroing) graph per step and device
            const size_t mem_per_device_graphs_main = ggml_graph_overhead_custom(backend_ctx->max_nnodes[slot], cgraph->grads);
            const size_t mem_per_device_graphs_aux = n_cgraphs_per_device*backend_ctx->max_subgraphs[slot]*ggml_graph_overhead_custom(1, cgraph->grads);
            const size_t mem_per_device_nodes_aux = n_nodes_per_device*backend_ctx->max_subgraphs[slot]*ggml_tensor_overhead();
            const ggml_init_params params = {
                /*.mem_size   =*/ n_backends * (mem_per_device_graphs_main + mem_per_device_graphs_aux + mem_per_device_nodes_aux),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            backend_ctx->ctx[slot].reset(ggml_init(params));
            for (size_t j = 0; j < n_backends; j++) {
                auto & bcj = backend_ctx->backend_configs[j];
                bcj.shared_cgraph[slot] = ggml_new_graph_custom(backend_ctx->ctx[slot].get(), backend_ctx->max_nnodes[slot], /*grads =*/ false);
            }
            backend_ctx->cgraphs_aux[slot].resize(n_backends*n_cgraphs_per_device*backend_ctx->max_subgraphs[slot]);
            for (size_t k = 0; k < backend_ctx->cgraphs_aux[slot].size(); k++) {
                backend_ctx->cgraphs_aux[slot][k] = ggml_new_graph_custom(backend_ctx->ctx[slot].get(), 1, cgraph->grads);
            }
            backend_ctx->nodes_aux[slot].resize(n_backends*n_nodes_per_device*backend_ctx->max_subgraphs[slot]);
            for (size_t k = 0; k < backend_ctx->nodes_aux[slot].size(); k++) {
                backend_ctx->nodes_aux[slot][k] = ggml_new_tensor_1d(backend_ctx->ctx[slot].get(), GGML_TYPE_F32, 1);
            }
        }

        for (size_t j = 0; j < n_backends; j++) {
            auto & bcj = backend_ctx->backend_configs[j];
            ggml_cgraph * shared = bcj.shared_cgraph[slot];
            ggml_hash_set_reset(&shared->visited_hash_set);
            for (int i_node = 0; i_node < cgraph->n_nodes; i_node++) {
                ggml_tensor * node_ij = bcj.nodes[slot][i_node];
                const size_t hash_pos_orig = ggml_hash_find(&cgraph->visited_hash_set, cgraph->nodes[i_node]);
                const size_t hash_pos_ij = ggml_hash_find_or_insert(&shared->visited_hash_set, node_ij);
                shared->use_counts[hash_pos_ij] = cgraph->use_counts[hash_pos_orig];
            }
            for (size_t i_graph = 0; i_graph < n_subgraphs; i_graph++) {
                const size_t i_node_start = bcj.cgraphs[slot][i_graph].offset;
                const size_t i_node_stop = i_graph + 1 < n_subgraphs ? bcj.cgraphs[slot][i_graph + 1].offset : cgraph->n_nodes;
                ggml_cgraph & cv = bcj.cgraphs[slot][i_graph].cgraph_view;
                cv.size             = 0;
                cv.n_nodes          = (int) (i_node_stop - i_node_start);
                cv.n_leafs          = 0;
                cv.nodes            = bcj.nodes[slot].data() + i_node_start;
                cv.grads            = nullptr;
                cv.grad_accs        = nullptr;
                cv.leafs            = nullptr;
                cv.use_counts       = shared->use_counts;
                cv.visited_hash_set = shared->visited_hash_set;
                cv.order            = cgraph->order;
                cv.uid              = ggml_graph_next_uid();
                bcj.cgraphs[slot][i_graph].cgraph_main = &cv;
            }
        }
    }

    size_t iga = 0; // i graph aux
    size_t ina = 0; // i node aux

    auto get_node_aux = [&](ggml_tensor * t) -> ggml_tensor * {
        ggml_tensor * ret = backend_ctx->nodes_aux[slot][ina++];
        memset(ret, 0, sizeof(ggml_tensor));
        ret->op   = GGML_OP_NONE;
        ret->type = t->type;
        for (size_t k = 0; k < GGML_MAX_DIMS; k++) {
            ret->ne[k] = t->ne[k];
            ret->nb[k] = t->nb[k];
        }
        return ret;
    };
    auto set_tmp_data = [&](ggml_tensor * tensor, const size_t j, const size_t i_buf) {
        auto & bcj = backend_ctx->backend_configs[j];
        ggml_backend_buffer_ptr & buf_ptr = bcj.bufs[i_buf];
        if (!buf_ptr || ggml_backend_buffer_get_size(buf_ptr.get()) < backend_ctx->max_tmp_size) {
            buf_ptr.reset(ggml_backend_alloc_buffer(bcj.backend, backend_ctx->max_tmp_size));
        }
        tensor->buffer = buf_ptr.get();
        tensor->data   = ggml_backend_buffer_get_base(buf_ptr.get());
    };
    // FIXME usage_counts
    auto get_cgraph_aux = [&]() -> ggml_cgraph * {
        ggml_cgraph * ret = backend_ctx->cgraphs_aux[slot][iga++];
        return ret;
    };

    // Preferentially use backend-specific allreduce_tensor_async (e.g. NCCL for CUDA), use a generic fallback if unavailable:
    auto allreduce_fallback = [&](size_t i) -> ggml_status {
        std::vector<ggml_cgraph *> step_cgraphs(n_backends, nullptr);

        // Zero out nodes that were disabled due to having a zero-sized slice:
        for (size_t j = 0; j < n_backends; j++) {
            auto & bcj = backend_ctx->backend_configs[j];
            ggml_tensor * node = bcj.cgraphs[slot][i].cgraph_main->nodes[bcj.cgraphs[slot][i].cgraph_main->n_nodes - 1];
            if (node->flags & GGML_TENSOR_FLAG_COMPUTE) {
                continue;
            }
            if (ggml_nelements(node) > 0) {
                ggml_tensor * node_zero = get_node_aux(node);
                node_zero->op = GGML_OP_FILL;
                node_zero->src[0] = node; // only used for the shape, the data is not read
                ggml_set_op_params_f32(node_zero, 0, 0.0f);
                node_zero->data = node->data;
                node_zero->buffer = node->buffer;
                node_zero->flags |= GGML_TENSOR_FLAG_COMPUTE;

                step_cgraphs[j] = get_cgraph_aux();
                step_cgraphs[j]->nodes[0] = node_zero;
                step_cgraphs[j]->n_nodes = 1;
                const ggml_status status = ggml_backend_graph_compute_async(bcj.backend, step_cgraphs[j]);
                if (status != GGML_STATUS_SUCCESS) {
                    return status;
                }
            }
        }
        std::fill(step_cgraphs.begin(), step_cgraphs.end(), nullptr);

        auto push_data = [&](const size_t j_src, const size_t j_dst, const size_t i_buf) {
            assert(step_cgraphs[j_dst] == nullptr);
            auto & bcj_src = backend_ctx->backend_configs[j_src];
            auto & bcj_dst = backend_ctx->backend_configs[j_dst];

            ggml_tensor * node_src = bcj_src.cgraphs[slot][i].cgraph_main->nodes[bcj_src.cgraphs[slot][i].cgraph_main->n_nodes - 1];
            ggml_tensor * node_dst = bcj_dst.cgraphs[slot][i].cgraph_main->nodes[bcj_dst.cgraphs[slot][i].cgraph_main->n_nodes - 1];
            GGML_ASSERT(ggml_is_contiguous(node_src));
            GGML_ASSERT(ggml_is_contiguous(node_dst));

            ggml_tensor * node_tmp = get_node_aux(node_dst);
            set_tmp_data(node_tmp, j_dst, i_buf);

            ggml_backend_tensor_copy_async(bcj_src.backend, bcj_dst.backend, node_src, node_tmp);

            ggml_tensor * node_red = get_node_aux(node_dst);
            node_red->view_src = node_dst->view_src == nullptr ? node_dst : node_dst->view_src;
            node_red->view_offs = node_dst->view_offs;
            node_red->op = GGML_OP_ADD;
            node_red->src[0] = node_dst;
            node_red->src[1] = node_tmp;
            node_red->flags |= GGML_TENSOR_FLAG_COMPUTE;
            ggml_backend_view_init(node_red);

            ggml_cgraph * cgraph_aux = get_cgraph_aux();
            cgraph_aux->nodes[0] = node_red;
            cgraph_aux->n_nodes = 1;
            step_cgraphs[j_dst] = cgraph_aux;
        };

        size_t offset_j = n_backends/2;
        while ((offset_j & (offset_j - 1)) != 0) {
            offset_j--;
        }
        const size_t offset_j_max = offset_j;
        size_t i_buf = 0;

        // If n_backends is not a power of 2, fold in the excess prior to butterfly reduction:
        for (size_t j_src = 2*offset_j_max; j_src < n_backends; j_src++) {
            const size_t j_dst = j_src - 2*offset_j_max;
            push_data(j_src, j_dst, i_buf);
            const ggml_status status = ggml_backend_graph_compute_async(backend_ctx->backend_configs[j_dst].backend, step_cgraphs[j_dst]);
            if (status != GGML_STATUS_SUCCESS) {
                return status;
            }
            i_buf = 1;
        }

        // Butterfly reduction:
        for (; offset_j >= 1; offset_j /= 2) {
            std::fill(step_cgraphs.begin(), step_cgraphs.end(), nullptr);

            for (size_t j = 0; j < 2*offset_j_max; j++) {
                const size_t j_other = j ^ offset_j;
                if (j_other >= n_backends) {
                    continue;
                }
                push_data(j, j_other, i_buf);
            }

            for (size_t j = 0; j < 2*offset_j_max; j++) {
                if (step_cgraphs[j] == nullptr) {
                    continue;
                }
                auto & bcj = backend_ctx->backend_configs[j];
                const ggml_status status = ggml_backend_graph_compute_async(bcj.backend, step_cgraphs[j]);
                if (status != GGML_STATUS_SUCCESS) {
                    return status;
                }
            }
            i_buf++;
        }
        assert(i_buf == backend_ctx->n_reduce_steps);

        // If n_backends is not a power of 2, copy back the reduced tensors to the excess:
        for (size_t j = 2*offset_j_max; j < n_backends; j++) {
            auto & bcj_src = backend_ctx->backend_configs[j - 2*offset_j_max];
            auto & bcj_dst = backend_ctx->backend_configs[j];

            ggml_tensor * node_src = bcj_src.cgraphs[slot][i].cgraph_main->nodes[bcj_src.cgraphs[slot][i].cgraph_main->n_nodes - 1];
            ggml_tensor * node_dst = bcj_dst.cgraphs[slot][i].cgraph_main->nodes[bcj_dst.cgraphs[slot][i].cgraph_main->n_nodes - 1];
            ggml_backend_tensor_copy_async(bcj_src.backend, bcj_dst.backend, node_src, node_dst);
        }

        return GGML_STATUS_SUCCESS;
    };


    // NV_OPT_META_PRELAUNCH (default ON; NV_OPT=0 or NV_OPT_META_PRELAUNCH=0
    // restores sequential launches): the single-thread launch loop below starts
    // backend 0's subgraph ~135 us before backend 1's -- the host cost of
    // graph_compute_async separates the two launches -- so backend 0 idles at
    // the first AllReduce waiting for backend 1 (~110-190 us x 3 subgraphs
    // per MTP round).  For the first subgraph of each meta compute, interleave
    // the two launches on host threads: a worker launches the last backend
    // while the calling thread launches the first, then join before the
    // AllReduce, so every enqueue order -- and thus stream order -- is
    // preserved.  Later subgraphs need no interleave: each is preceded by an
    // AllReduce barrier that re-synchronizes the two devices' start times.
    // Restricted to the 2-CUDA-device tensor-split setup (comm pipeline
    // present): a non-null comm_ctx means the simple backends registered the
    // CUDA comm procs, so both launches are CUDA graph computes whose
    // concurrent host-side enqueue is safe (per-device contexts/streams,
    // mutex-guarded capture counter, thread-safe CUDA runtime).  Disable for
    // other configurations via NV_OPT_META_PRELAUNCH=0.
    static const bool meta_prelaunch = []() {
        const char * g = std::getenv("NV_OPT");
        if (g != nullptr && std::strcmp(g, "0") == 0) {
            return false;
        }
        const char * e = std::getenv("NV_OPT_META_PRELAUNCH");
        return e == nullptr || std::strcmp(e, "0") != 0;
    }();
    const bool prelaunch_first = meta_prelaunch && n_backends == 2 && backend_ctx->comm_ctx != nullptr;

    for (size_t i = 0; i < backend_ctx->n_subgraphs[slot]; i++) {
        if (n_backends > 1 && backend_ctx->subgraph_needs_allreduce[slot][i] &&
                backend_ctx->comm_ctx && backend_ctx->comm_prepare_allreduce) {
            ggml_tensor * ar_nodes[GGML_BACKEND_META_MAX_DEVICES];
            for (size_t j = 0; j < n_backends; j++) {
                auto & bcj = backend_ctx->backend_configs[j];
                ggml_cgraph * cgraph_ij = bcj.cgraphs[slot][i].cgraph_main;
                ar_nodes[j] = cgraph_ij->nodes[cgraph_ij->n_nodes - 1];
            }
            backend_ctx->comm_prepare_allreduce(backend_ctx->comm_ctx, ar_nodes);
        }
        if (prelaunch_first && i == 0) {
            auto & bcj_last  = backend_ctx->backend_configs[n_backends - 1];
            auto & bcj_first = backend_ctx->backend_configs[0];
            backend_ctx->prelauncher.submit(bcj_last.backend, bcj_last.cgraphs[slot][0].cgraph_main);
            const ggml_status status_first = ggml_backend_graph_compute_async(bcj_first.backend, bcj_first.cgraphs[slot][0].cgraph_main);
            const ggml_status status_last  = backend_ctx->prelauncher.wait();
            if (status_first != GGML_STATUS_SUCCESS) {
                return status_first;
            }
            if (status_last != GGML_STATUS_SUCCESS) {
                return status_last;
            }
        } else {
            for (size_t j = 0; j < n_backends; j++) {
                auto & bcj = backend_ctx->backend_configs[j];
                const ggml_status status = ggml_backend_graph_compute_async(bcj.backend, bcj.cgraphs[slot][i].cgraph_main);
                if (status != GGML_STATUS_SUCCESS) {
                    return status;
                }
            }
        }

        if (n_backends > 1 && backend_ctx->subgraph_needs_allreduce[slot][i]) {
            bool backend_allreduce_success = false;
            if (backend_ctx->comm_ctx) {
                ggml_tensor * nodes[GGML_BACKEND_META_MAX_DEVICES];
                for (size_t j = 0; j < n_backends; j++) {
                    auto & bcj = backend_ctx->backend_configs[j];
                    ggml_cgraph * cgraph_ij = bcj.cgraphs[slot][i].cgraph_main;
                    nodes[j] = cgraph_ij->nodes[cgraph_ij->n_nodes-1];
                }
                backend_allreduce_success = backend_ctx->comm_allreduce(backend_ctx->comm_ctx, nodes);
            }

            if (!backend_allreduce_success) {
                const ggml_status status = allreduce_fallback(i);
                if (status != GGML_STATUS_SUCCESS) {
                    return status;
                }
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_meta_graph_optimize(ggml_backend_t backend, struct ggml_cgraph * cgraph, struct ggml_backend_graph_optimize_params * params) {
    static const bool no_fuse = []() {
        const char * e = getenv("GGML_CUDA_NO_FUSE");
        return e != nullptr && e[0] != '\0' && e[0] != '0';
    }();
    if (no_fuse) {
        return;
    }

    auto add_alloc_deps = [&](size_t start, size_t last_node) {
        for (size_t k = start; k < last_node; ++k) {
            params->add_alloc_dep(params->user_data, cgraph->nodes[k], cgraph->nodes[last_node]);
            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                if (cgraph->nodes[k]->src[j]) {
                    params->add_alloc_dep(params->user_data, cgraph->nodes[k]->src[j], cgraph->nodes[last_node]);
                }
            }
        }
    };

    // Port of ggml_cuda_gather_ssm_conv_state for -sm tensor meta graphs so ssm_conv_state
    // fusion fires across all GDN layers (prevents silu from aliasing qkv_mixed x).
    auto meta_view_root = [](const ggml_tensor * t) -> const ggml_tensor * {
        while (t && t->view_src) {
            t = t->view_src;
        }
        return t;
    };
    auto meta_node_idx = [&](const ggml_tensor * t, int lo, int hi) -> int {
        for (int j = std::max(lo, 0); j < std::min(hi, cgraph->n_nodes); ++j) {
            if (cgraph->nodes[j] == t) {
                return j;
            }
        }
        return -1;
    };
    auto meta_gather_nodes = [&](const std::vector<int> & moved, int end, const ggml_tensor * state) -> bool {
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
            if (is_moved(t->view_src) || (state && meta_view_root(t) == state)) {
                return false;
            }
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                const ggml_tensor * src = t->src[s];
                if (src && (is_moved(src) || is_moved(src->view_src) || (state && meta_view_root(src) == state))) {
                    return false;
                }
            }
        }
        std::copy(kept.begin(), kept.end(), cgraph->nodes + start);
        std::copy(run.begin(), run.end(), cgraph->nodes + start + kept.size());
        return true;
    };
    for (int silu_idx = 5; silu_idx < cgraph->n_nodes; ++silu_idx) {
        ggml_tensor *       silu = cgraph->nodes[silu_idx];
        const ggml_tensor * conv = cgraph->nodes[silu_idx - 1];
        if (silu->op != GGML_OP_UNARY || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU ||
                silu->src[0] != conv || conv->op != GGML_OP_SSM_CONV) {
            continue;
        }
        const ggml_tensor * cat = conv->src[0];
        int                 end = silu_idx - 1;
        if (cat->op == GGML_OP_CONT && cat->src[0]->op == GGML_OP_TRANSPOSE &&
                cgraph->nodes[silu_idx - 2] == cat && cgraph->nodes[silu_idx - 3] == cat->src[0]) {
            cat = cat->src[0]->src[0];
            end = silu_idx - 3;
        }
        if (cat->op != GGML_OP_CONCAT) {
            continue;
        }
        const bool          hist = (end == silu_idx - 3);
        const ggml_tensor * win  = cat->src[0];
        const ggml_tensor * x    = hist ? cat->src[1] : cat->src[1]->src[0];
        if (hist ? (win->op != GGML_OP_GET_ROWS) : (cat->src[1]->op != GGML_OP_TRANSPOSE)) {
            continue;
        }
        const int lo      = end - 128;
        const int cat_idx = meta_node_idx(cat, lo, end);
        if (cat_idx < 0) {
            continue;
        }
        const ggml_tensor * cpy = nullptr;
        for (int j = cat_idx + 1; j < end && cpy == nullptr; ++j) {
            const ggml_tensor * t = cgraph->nodes[j];
            if (t->op == GGML_OP_CPY && t->src[0]->op == GGML_OP_VIEW && t->src[0]->src[0] == cat) {
                cpy = t;
            }
        }
        if (cpy == nullptr || cpy->src[1]->op != GGML_OP_VIEW) {
            continue;
        }
        std::vector<const ggml_tensor *> run = { cat, cpy->src[0], cpy->src[1], cpy };
        if (hist) {
            run.insert(run.begin(), win);
            run.insert(run.begin() + 3, cpy->src[1]->src[0]);
        }
        std::vector<int> moved;
        bool ok = true;
        for (const ggml_tensor * t : run) {
            const int idx = meta_node_idx(t, moved.empty() ? lo : moved.back() + 1, end);
            if (idx < 0) {
                ok = false;
                break;
            }
            moved.push_back(idx);
        }
        if (ok && meta_gather_nodes(moved, end, meta_view_root(cpy->src[1]))) {
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(x), silu);
        }
    }

    // Port of ggml_cuda_gather_gdn_prologue for -sm tensor meta graphs so both
    // fused GDN prologue and sibling F16/BF16 ssm_alpha+ssm_beta pair GEMV fire.
    for (int gdn_idx = 0; gdn_idx < cgraph->n_nodes; ++gdn_idx) {
        ggml_tensor * gdn = cgraph->nodes[gdn_idx];
        if (gdn->op != GGML_OP_GATED_DELTA_NET) {
            continue;
        }
        const ggml_tensor * q    = gdn->src[0];
        const ggml_tensor * k    = gdn->src[1];
        const ggml_tensor * gate = gdn->src[3];
        const ggml_tensor * beta = gdn->src[4];
        if (!q || !k || !gate || !beta ||
                q->op != GGML_OP_SCALE || !q->src[0] || q->src[0]->op != GGML_OP_RMS_NORM ||
                k->op != GGML_OP_SCALE || !k->src[0] || k->src[0]->op != GGML_OP_RMS_NORM ||
                gate->op != GGML_OP_RESHAPE || !gate->src[0] || gate->src[0]->op != GGML_OP_MUL ||
                !gate->src[0]->src[0] || gate->src[0]->src[0]->op != GGML_OP_UNARY ||
                !gate->src[0]->src[0]->src[0] || gate->src[0]->src[0]->src[0]->op != GGML_OP_ADD ||
                beta->op != GGML_OP_UNARY) {
            continue;
        }
        const ggml_tensor * mul = gate->src[0];
        const ggml_tensor * add = mul->src[0]->src[0];

        std::vector<int> moved;
        bool ok = true;
        for (const ggml_tensor * t : std::initializer_list<const ggml_tensor *>{ q->src[0], q, k->src[0], k, add, mul->src[0], mul, gate, beta }) {
            const int idx = meta_node_idx(t, moved.empty() ? gdn_idx - 128 : moved.back() + 1, gdn_idx);
            if (idx < 0) {
                ok = false;
                break;
            }
            moved.push_back(idx);
        }
        if (ok && meta_gather_nodes(moved, gdn_idx, nullptr)) {
            for (ggml_tensor * t : { q->src[0]->src[0], k->src[0]->src[0], add->src[0], beta->src[0] }) {
                if (t) {
                    params->add_alloc_dep(params->user_data, t, gdn);
                }
            }
        }
    }

    // Port of ggml_cuda_gather_gdn_conv_prologue for -sm tensor meta graphs:
    // place gathered ssm_conv_state/hist + q/k/v views right in front of gdn_prologue.
    for (int gdn_idx = 9; gdn_idx < cgraph->n_nodes; ++gdn_idx) {
        if (cgraph->nodes[gdn_idx]->op != GGML_OP_GATED_DELTA_NET) {
            continue;
        }
        const int pro_start = gdn_idx - 9;
        static constexpr ggml_op pro_ops[10] = {
            GGML_OP_RMS_NORM, GGML_OP_SCALE, GGML_OP_RMS_NORM, GGML_OP_SCALE, GGML_OP_ADD,
            GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_UNARY, GGML_OP_GATED_DELTA_NET,
        };
        bool pro_ok = true;
        for (int k = 0; k < 10; ++k) {
            if (cgraph->nodes[pro_start + k]->op != pro_ops[k]) {
                pro_ok = false;
                break;
            }
        }
        if (!pro_ok) {
            continue;
        }
        ggml_tensor ** nd  = cgraph->nodes + pro_start;
        ggml_tensor *  gdn = nd[9];
        const ggml_tensor * q_view = nd[0]->src[0];
        const ggml_tensor * k_view = nd[2]->src[0];
        const ggml_tensor * v_view = gdn->src[2];
        if (!q_view || !k_view || !v_view ||
                q_view->op != GGML_OP_VIEW || k_view->op != GGML_OP_VIEW || v_view->op != GGML_OP_VIEW) {
            continue;
        }
        const ggml_tensor * silu = q_view->view_src;
        if (!silu || k_view->view_src != silu || v_view->view_src != silu ||
                q_view->src[0] != silu || k_view->src[0] != silu || v_view->src[0] != silu ||
                silu->op != GGML_OP_UNARY || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU ||
                !silu->src[0] || silu->src[0]->op != GGML_OP_SSM_CONV) {
            continue;
        }
        const int silu_idx = meta_node_idx(silu, pro_start - 64, pro_start);
        if (silu_idx < 5) {
            continue;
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
                continue;
            }
            conv_start = silu_idx - 5;
            const ggml_tensor * xt = cgraph->nodes[conv_start]->src[1];
            if (!xt || xt->op != GGML_OP_TRANSPOSE) {
                continue;
            }
            dep_state  = cgraph->nodes[conv_start]->src[0];
            dep_x      = xt->src[0];
            store_view = cgraph->nodes[conv_start + 2];
        }
        const int q_idx = meta_node_idx(q_view, silu_idx + 1, pro_start);
        const int k_idx = meta_node_idx(k_view, silu_idx + 1, pro_start);
        const int v_idx = meta_node_idx(v_view, silu_idx + 1, pro_start);
        if (q_idx < 0 || k_idx < 0 || v_idx < 0 || q_idx == k_idx || q_idx == v_idx || k_idx == v_idx) {
            continue;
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
        if (meta_gather_nodes(moved, pro_start, meta_view_root(store_view))) {
            if (dep_x)     params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(dep_x), gdn);
            if (dep_w)     params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(dep_w), gdn);
            if (dep_state) params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(dep_state), gdn);
            if (dep_cols)  params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(dep_cols), gdn);
        }
    }

    for (int i = 0; i < cgraph->n_nodes; ++i) {
        if (i + 2 < cgraph->n_nodes && cgraph->nodes[i + 2]->op == GGML_OP_GLU) {
            ggml_tensor * glu  = cgraph->nodes[i + 2];
            ggml_tensor * gate = glu->src[0];
            ggml_tensor * up   = glu->src[1];
            const bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) ||
                            (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);
            if (ok && (up->op == GGML_OP_MUL_MAT || up->op == GGML_OP_MUL_MAT_ID) && gate->op == up->op) {
                add_alloc_deps(i, i + 2);
                i += 2;
                continue;
            }
        }
        if (i + 4 < cgraph->n_nodes && cgraph->nodes[i + 4]->op == GGML_OP_GLU) {
            ggml_tensor * glu        = cgraph->nodes[i + 4];
            ggml_tensor * gate_scale = cgraph->nodes[i + 1];
            ggml_tensor * up_scale   = cgraph->nodes[i + 3];
            if (glu->src[0] == gate_scale && glu->src[1] == up_scale &&
                    cgraph->nodes[i]->op == GGML_OP_MUL_MAT && cgraph->nodes[i + 2]->op == GGML_OP_MUL_MAT &&
                    gate_scale->op == GGML_OP_MUL && up_scale->op == GGML_OP_MUL) {
                add_alloc_deps(i, i + 4);
                i += 4;
                continue;
            }
        }
        if (i + 10 < cgraph->n_nodes && cgraph->nodes[i + 10]->op == GGML_OP_GLU) {
            ggml_tensor * glu        = cgraph->nodes[i + 10];
            ggml_tensor * gate_scale = cgraph->nodes[i + 4];
            ggml_tensor * up_scale   = cgraph->nodes[i + 9];
            if (glu->src[0] == gate_scale && glu->src[1] == up_scale &&
                    cgraph->nodes[i]->op == GGML_OP_MUL_MAT_ID && cgraph->nodes[i + 5]->op == GGML_OP_MUL_MAT_ID &&
                    gate_scale->op == GGML_OP_MUL && up_scale->op == GGML_OP_MUL) {
                add_alloc_deps(i, i + 10);
                i += 10;
                continue;
            }
        }
        // Sibling NVFP4/F16/BF16 GDN pair: MUL_MAT(a), [RESHAPE], MUL_MAT(b) sharing src1.
        auto is_pair_mm_type = [](ggml_type t) {
            return t == GGML_TYPE_NVFP4 || t == GGML_TYPE_F16 || t == GGML_TYPE_BF16;
        };
        if (i + 2 < cgraph->n_nodes &&
                cgraph->nodes[i]->op == GGML_OP_MUL_MAT && is_pair_mm_type(cgraph->nodes[i]->src[0]->type) &&
                cgraph->nodes[i + 1]->op == GGML_OP_RESHAPE &&
                cgraph->nodes[i + 2]->op == GGML_OP_MUL_MAT && cgraph->nodes[i + 2]->src[0]->type == cgraph->nodes[i]->src[0]->type &&
                cgraph->nodes[i]->src[1] == cgraph->nodes[i + 2]->src[1]) {
            add_alloc_deps(i, i + 2);
            i += 2;
            continue;
        }
        if (i + 1 < cgraph->n_nodes &&
                cgraph->nodes[i]->op == GGML_OP_MUL_MAT && is_pair_mm_type(cgraph->nodes[i]->src[0]->type) &&
                cgraph->nodes[i + 1]->op == GGML_OP_MUL_MAT && cgraph->nodes[i + 1]->src[0]->type == cgraph->nodes[i]->src[0]->type &&
                cgraph->nodes[i]->src[1] == cgraph->nodes[i + 1]->src[1]) {
            add_alloc_deps(i, i + 1);
            i += 1;
            continue;
        }
        // Gather sibling Q8_0 / NVFP4 / F8_E4M3 projections sharing src1 (e.g. wqkv + attn_gate, wqkv_z + ba, Q + K + V).
        static const bool opt_meta_q8_gather = []() {
            const char * g = std::getenv("NV_OPT");
            if (g && std::strcmp(g, "0") == 0) return false;
            const char * v = std::getenv("NV_OPT_Q");
            return v == nullptr || std::strcmp(v, "0") != 0;
        }();
        static const bool opt_meta_fp4_gather = []() {
            const char * g = std::getenv("NV_OPT");
            if (g && std::strcmp(g, "0") == 0) return false;
            const char * f = std::getenv("NV_OPT_FP4");
            if (f && std::strcmp(f, "0") == 0) return false;
            const char * v = std::getenv("NV_OPT_FP4_GATHER");
            return v == nullptr || std::strcmp(v, "0") != 0;
        }();
        auto scale_ok = [](const ggml_tensor * s) {
            return s == nullptr || (s->type == GGML_TYPE_F32 && ggml_is_contiguous(s) && ggml_nelements(s) == 1);
        };
        if (cgraph->nodes[i]->op == GGML_OP_MUL_MAT && cgraph->nodes[i]->type == GGML_TYPE_F32 &&
                cgraph->nodes[i]->src[1]->type == GGML_TYPE_F32 &&
                cgraph->nodes[i]->src[0]->ne[1] >= 1024 && (cgraph->nodes[i]->src[0]->ne[0] % 128) == 0 &&
                cgraph->nodes[i]->src[0]->ne[2] == 1 && cgraph->nodes[i]->src[0]->ne[3] == 1 &&
                cgraph->nodes[i]->src[1]->ne[2] == 1 && cgraph->nodes[i]->src[1]->ne[3] == 1 &&
                !(i + 2 < cgraph->n_nodes && cgraph->nodes[i + 2]->op == GGML_OP_GLU &&
                  (cgraph->nodes[i + 2]->src[0] == cgraph->nodes[i] || cgraph->nodes[i + 2]->src[1] == cgraph->nodes[i]))) {
            ggml_tensor * mm0 = cgraph->nodes[i];
            const ggml_type wt = mm0->src[0]->type;
            const bool is_q8  = (wt == GGML_TYPE_Q8_0) && opt_meta_q8_gather && ggml_get_src_scale(mm0, 0) == nullptr;
            const bool is_f48 = (wt == GGML_TYPE_NVFP4 || wt == GGML_TYPE_F8_E4M3) && opt_meta_fp4_gather &&
                                scale_ok(ggml_get_src_scale(mm0, 0));
            if (is_q8 || is_f48) {
                const ggml_tensor * x_root = meta_view_root(mm0->src[1]);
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
                    const ggml_tensor * w_root = meta_view_root(cand->src[0]);
                    bool safe = true;
                    for (int m = dest; m < k && safe; ++m) {
                        const ggml_tensor * t = cgraph->nodes[m];
                        if (t == cand->src[0] || t == w_root || t == x_root || meta_view_root(t) == x_root ||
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
                                (meta_view_root(t->src[1]) == x_root || meta_view_root(t->view_src) == x_root ||
                                 meta_view_root(t->src[1]) == w_root || meta_view_root(t->view_src) == w_root)) {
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
                    continue;
                }
            }
        }
        // Fused MoE shared-expert tail: [UNARY(SIGMOID) [1,N]] -> MUL -> ADD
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
            auto is_noop = [](const ggml_tensor * t) {
                return t->op == GGML_OP_NONE || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW ||
                       t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE;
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
                            if (is_noop(n) || k == idx_add || k == idx_sp || k == idx_mul || k == idx_sig) {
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
                 (cgraph->nodes[i]->src[1]->ne[1] >= 16 && cgraph->nodes[i]->src[1]->ne[1] <= 65535)) &&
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
                    // Optional adjacent F16 hc_inject: MUL_MAT(w_inj, xn) -> SCALE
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
                 (cgraph->nodes[i]->src[1]->ne[1] >= 16 && cgraph->nodes[i]->src[1]->ne[1] <= 65535))) {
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
    }
    // Forward to underlying backend graph_optimize when all sub-backends share the same hook (upstream #35367).
    const size_t n_backends = ggml_backend_meta_n_backends(backend);
    if (n_backends > 0) {
        ggml_backend_t simple_0 = ggml_backend_meta_simple_backend(backend, 0);
        auto graph_optimize_0 = simple_0->iface.graph_optimize;
        if (graph_optimize_0 != nullptr) {
            bool all_same = true;
            for (size_t j = 1; j < n_backends; j++) {
                if (ggml_backend_meta_simple_backend(backend, j)->iface.graph_optimize != graph_optimize_0) {
                    all_same = false;
                    break;
                }
            }
            if (all_same) {
                graph_optimize_0(simple_0, cgraph, params);
            }
        }
    }

}

static void ggml_backend_meta_event_record(ggml_backend_t backend, ggml_backend_event_t event) {
    GGML_ASSERT(ggml_backend_is_meta(backend));
    auto * ev_ctx = (ggml_backend_meta_event_context *) event->context;
    const size_t n_backends = ggml_backend_meta_n_backends(backend);
    GGML_ASSERT(ev_ctx->simple_events.size() == n_backends);
    for (size_t j = 0; j < n_backends; ++j) {
        ggml_backend_event_record(ev_ctx->simple_events[j], ggml_backend_meta_simple_backend(backend, j));
    }
}

static void ggml_backend_meta_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    GGML_ASSERT(ggml_backend_is_meta(backend));
    auto * ev_ctx = (ggml_backend_meta_event_context *) event->context;
    const size_t n_backends = ggml_backend_meta_n_backends(backend);
    GGML_ASSERT(ev_ctx->simple_events.size() == n_backends);
    for (size_t j = 0; j < n_backends; ++j) {
        ggml_backend_event_wait(ggml_backend_meta_simple_backend(backend, j), ev_ctx->simple_events[j]);
    }
}

static bool ggml_backend_meta_cpy_tensor_async(ggml_backend_t backend_src, ggml_backend_t backend_dst, const ggml_tensor * src, ggml_tensor * dst) {
    if (!ggml_backend_is_meta(backend_src)) {
        return false;
    }
    if (!ggml_is_contiguous(src) || !ggml_is_contiguous(dst) || ggml_nbytes(src) != ggml_nbytes(dst)) {
        return false;
    }
    const ggml_tensor * src_base = src->view_src ? src->view_src : src;
    const ggml_tensor * dst_base = dst->view_src ? dst->view_src : dst;
    if (!ggml_backend_buffer_is_meta(src_base->buffer)) {
        return false;
    }
    const auto ss_src = ggml_backend_meta_get_split_state(src_base, /*assume_sync =*/ false);
    if (ss_src.axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
        return false;
    }
    const size_t n_backends = ggml_backend_meta_n_backends(backend_src);
    const size_t src_off = src->view_src ? src->view_offs : 0;
    const size_t dst_off = dst->view_src ? dst->view_offs : 0;

    if (!ggml_backend_is_meta(backend_dst)) {
        static const bool opt_mirror_d2d = []() {
            const char * v = std::getenv("NV_OPT_META_MIRROR_D2D");
            return v == nullptr || std::strcmp(v, "0") != 0;
        }();
        if (!opt_mirror_d2d) {
            return false;
        }
        size_t best_j = 0;
        const ggml_backend_dev_t dst_dev = ggml_backend_get_device(backend_dst);
        for (size_t j = 0; j < n_backends; ++j) {
            if (ggml_backend_get_device(ggml_backend_meta_simple_backend(backend_src, j)) == dst_dev) {
                best_j = j;
                break;
            }
        }
        ggml_backend_t simple_src = ggml_backend_meta_simple_backend(backend_src, best_j);
        ggml_tensor * sb = ggml_backend_meta_buffer_simple_tensor(src_base, best_j);
        if (!sb || !simple_src->iface.cpy_tensor_async) {
            return false;
        }
        ggml_tensor s_tmp = *sb;
        s_tmp.data = (char *) sb->data + src_off;
        s_tmp.view_src = nullptr; s_tmp.view_offs = 0;
        for (int k = 0; k < GGML_MAX_DIMS; ++k) {
            s_tmp.ne[k] = src->ne[k]; s_tmp.nb[k] = src->nb[k];
        }
        return simple_src->iface.cpy_tensor_async(simple_src, backend_dst, &s_tmp, dst);
    }

    if (n_backends != ggml_backend_meta_n_backends(backend_dst)) {
        return false;
    }
    if (!ggml_backend_buffer_is_meta(dst_base->buffer)) {
        return false;
    }
    const auto ss_dst = ggml_backend_meta_get_split_state(dst_base, /*assume_sync =*/ false);
    if (ss_dst.axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
        return false;
    }
    for (size_t j = 0; j < n_backends; ++j) {
        ggml_tensor * sb = ggml_backend_meta_buffer_simple_tensor(src_base, j);
        ggml_tensor * db = ggml_backend_meta_buffer_simple_tensor(dst_base, j);
        if (!sb || !db) {
            return false;
        }
        ggml_tensor s_tmp = *sb;
        ggml_tensor d_tmp = *db;
        s_tmp.data = (char *) sb->data + src_off;
        d_tmp.data = (char *) db->data + dst_off;
        s_tmp.view_src = nullptr; s_tmp.view_offs = 0;
        d_tmp.view_src = nullptr; d_tmp.view_offs = 0;
        for (int k = 0; k < GGML_MAX_DIMS; ++k) {
            s_tmp.ne[k] = src->ne[k]; s_tmp.nb[k] = src->nb[k];
            d_tmp.ne[k] = dst->ne[k]; d_tmp.nb[k] = dst->nb[k];
        }
        ggml_backend_tensor_copy_async(
            ggml_backend_meta_simple_backend(backend_src, j),
            ggml_backend_meta_simple_backend(backend_dst, j),
            &s_tmp, &d_tmp);
    }
    return true;
}

static const ggml_backend_i ggml_backend_meta_i = {
    /* .get_name                = */ ggml_backend_meta_get_name,
    /* .free                    = */ ggml_backend_meta_free,
    /* .set_tensor_async        = */ ggml_backend_meta_set_tensor_async,
    /* .get_tensor_async        = */ ggml_backend_meta_get_tensor_async,
    /* .set_tensor_2d_async     = */ nullptr,
    /* .get_tensor_2d_async     = */ nullptr,
    /* .cpy_tensor_async        = */ ggml_backend_meta_cpy_tensor_async,
    /* .synchronize             = */ ggml_backend_meta_synchronize,
    /* .graph_plan_create       = */ nullptr,
    /* .graph_plan_free         = */ nullptr,
    /* .graph_plan_update       = */ nullptr,
    /* .graph_plan_compute      = */ nullptr,
    /* .graph_compute           = */ ggml_backend_meta_graph_compute,
    /* .event_record            = */ ggml_backend_meta_event_record,
    /* .event_wait              = */ ggml_backend_meta_event_wait,
    /* .graph_optimize          = */ ggml_backend_meta_graph_optimize,
};

bool ggml_backend_is_meta(ggml_backend_t backend) {
    return backend != nullptr && backend->iface.get_name == ggml_backend_meta_i.get_name;
}

static ggml_backend_t ggml_backend_meta_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    ggml_backend_meta_context * backend_ctx = new ggml_backend_meta_context(dev, params);

    ggml_backend_t backend = new struct ggml_backend;
    backend->guid    = ggml_backend_meta_guid();
    backend->iface   = ggml_backend_meta_i;
    backend->device  = dev;
    backend->context = backend_ctx;
    return backend;
}

size_t ggml_backend_meta_n_backends(ggml_backend_t meta_backend) {
    GGML_ASSERT(ggml_backend_is_meta(meta_backend));
    const ggml_backend_meta_context * backend_ctx = (const ggml_backend_meta_context *) meta_backend->context;
    return backend_ctx->backend_configs.size();
}

ggml_backend_t ggml_backend_meta_simple_backend(ggml_backend_t meta_backend, size_t index) {
    GGML_ASSERT(ggml_backend_is_meta(meta_backend));
    const ggml_backend_meta_context * backend_ctx = (const ggml_backend_meta_context *) meta_backend->context;
    return backend_ctx->backend_configs[index].backend;
}

extern "C" {
GGML_API size_t ggml_backend_meta_dev_n_devs_pub(ggml_backend_dev_t dev);
GGML_API struct ggml_backend_meta_split_state ggml_backend_meta_tensor_split_state_pub(const struct ggml_tensor * tensor);
GGML_API void ggml_backend_meta_tensor_set_output_split(struct ggml_tensor * tensor);
}

size_t ggml_backend_meta_dev_n_devs_pub(ggml_backend_dev_t dev) {
    if (dev == nullptr || !ggml_backend_dev_is_meta(dev)) {
        return 0;
    }
    return ggml_backend_meta_dev_n_devs(dev);
}

struct ggml_backend_meta_split_state ggml_backend_meta_tensor_split_state_pub(const struct ggml_tensor * tensor) {
    if (tensor == nullptr || tensor->buffer == nullptr || !ggml_backend_buffer_is_meta(tensor->buffer)) {
        return {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
    }
    return ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);
}

void ggml_backend_meta_tensor_set_output_split(struct ggml_tensor * tensor) {
    GGML_ASSERT(tensor != nullptr);
    GGML_ASSERT(tensor->op == GGML_OP_NONE && tensor->view_src == nullptr);
    tensor->op_params[0] = GGML_META_SPLIT_LIKE_MAGIC0;
    tensor->op_params[1] = GGML_META_SPLIT_LIKE_MAGIC1;
}
