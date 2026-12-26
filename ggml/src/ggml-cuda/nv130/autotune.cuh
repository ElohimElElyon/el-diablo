#pragma once

// Disk-cached per-shape runtime autotuner for sm_60 (GP100) GEMM/GEMV/MoE dispatch.
// Design ref: humming-kernels (Apache-2.0, Ant Group / vLLM community) —
// candidate benchmarking and persistent cache concept (tune/candidate.py, jit/compiler.py).
// Clean-room C++17/CUDA implementation for ggml-cuda.

#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <unordered_map>
#include <vector>

namespace nv130_autotune {

struct Key {
    int op;      // 1=dense_q, 2=mmid_bn, 3=qk_gemv, 4=dense_fp4
    int type;
    int m;
    int n;
    int k;
    int extra;   // bitmask: has_gate | (x_padded<<1) | (n_experts<<2)

    bool operator==(const Key & o) const {
        return op == o.op && type == o.type && m == o.m && n == o.n && k == o.k && extra == o.extra;
    }
};

struct KeyHash {
    size_t operator()(const Key & k) const {
        uint64_t h = 1469598103934665603ULL;
        auto mix = [&](uint64_t v) { h ^= v; h *= 1099511628211ULL; };
        mix((uint64_t) k.op);
        mix((uint64_t) k.type);
        mix((uint64_t) k.m);
        mix((uint64_t) k.n);
        mix((uint64_t) k.k);
        mix((uint64_t) k.extra);
        return (size_t) h;
    }
};

inline bool enabled() {
    static const bool on = []() {
        const char * e = getenv("GGML_SM60_AUTOTUNE");
        return (e && e[0] == '1');
    }();
    return on;
}

class Cache {
public:
    static Cache & instance() {
        static Cache c;
        return c;
    }

    bool lookup(const Key & k, int & choice_out) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = map_.find(k);
        if (it == map_.end()) return false;
        choice_out = it->second;
        return true;
    }

    void store(const Key & k, int choice, float best_ms) {
        std::lock_guard<std::mutex> lk(mu_);
        map_[k] = choice;
        if (!path_.empty()) {
            FILE * f = fopen(path_.c_str(), "a");
            if (f) {
                fprintf(f, "%d\t%d\t%d\t%d\t%d\t%d\t%d\t%.4f\n",
                        k.op, k.type, k.m, k.n, k.k, k.extra, choice, best_ms);
                fclose(f);
            }
        }
    }

private:
    std::mutex mu_;
    std::unordered_map<Key, int, KeyHash> map_;
    std::string path_;

    Cache() {
        const char * env_p = getenv("GGML_SM60_AUTOTUNE_CACHE");
        if (env_p && env_p[0]) {
            path_ = env_p;
        } else {
            const char * home = getenv("HOME");
            if (home && home[0]) {
                std::string dir1 = std::string(home) + "/.cache";
                std::string dir2 = dir1 + "/el-diablo";
                mkdir(dir1.c_str(), 0755);
                mkdir(dir2.c_str(), 0755);
                path_ = dir2 + "/sm60_autotune_v1.tsv";
            }
        }
        if (!path_.empty()) {
            FILE * f = fopen(path_.c_str(), "r");
            if (f) {
                char buf[256];
                while (fgets(buf, sizeof(buf), f)) {
                    Key k{};
                    int ch = 0;
                    float ms = 0.0f;
                    if (sscanf(buf, "%d\t%d\t%d\t%d\t%d\t%d\t%d\t%f",
                               &k.op, &k.type, &k.m, &k.n, &k.k, &k.extra, &ch, &ms) >= 7) {
                        map_[k] = ch;
                    }
                }
                fclose(f);
            }
        }
    }
};

// Benchmarks candidate lambdas (each returning bool: true if launched) on stream.
// Returns winning candidate index (or default_choice if tuning is skipped/disabled).
template <typename LaunchFn>
inline int select_or_tune(
        const Key & key, int n_candidates, int default_choice,
        cudaStream_t stream, LaunchFn && launch_candidate) {
    if (!enabled() || n_candidates <= 1) {
        return default_choice;
    }
    int cached = default_choice;
    if (Cache::instance().lookup(key, cached) && cached >= 0 && cached < n_candidates) {
        return cached;
    }
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess && cap_status != cudaStreamCaptureStatusNone) {
        return default_choice;
    }

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);

    int best_idx = default_choice;
    float best_ms = 1e30f;

    for (int c = 0; c < n_candidates; ++c) {
        // Warmup
        if (!launch_candidate(c)) {
            continue;
        }
        cudaStreamSynchronize(stream);
        float times[3];
        bool ok = true;
        for (int it = 0; it < 3; ++it) {
            cudaEventRecord(ev0, stream);
            if (!launch_candidate(c)) {
                ok = false;
                break;
            }
            cudaEventRecord(ev1, stream);
            cudaEventSynchronize(ev1);
            cudaEventElapsedTime(&times[it], ev0, ev1);
        }
        if (!ok) continue;
        std::sort(times, times + 3);
        const float med = times[1];
        if (med < best_ms) {
            best_ms = med;
            best_idx = c;
        }
    }

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);

    Cache::instance().store(key, best_idx, best_ms);
    return best_idx;
}

} // namespace nv130_autotune
