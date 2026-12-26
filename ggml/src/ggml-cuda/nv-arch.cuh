#pragma once

#include <cstdlib>
#include <cstring>

// Device compile-time architecture guard (exact match only; never use < 700).
// NV130: Tesla P100 (GP100, sm_60) - native FP16 HFMA2, no dp4a.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 600)
#    define NV130 1
#else
#    define NV130 0
#endif

// Host-side dynamic per-device helper (never cache cc in static).
inline constexpr bool nv_is_130(int cc) { return cc == 600; }

// Runtime A/B kill-switches:
// NV_OPT=0 disables all optimizations globally.
// Per-module NV_OPT_<MOD>=0 disables that module; default enabled when NV_OPT != 0.
inline bool nv_env_enabled(const char * name) {
    const char * val = std::getenv(name);
    return val == nullptr || std::strcmp(val, "0") != 0;
}

inline bool nv_opt_global() {
    static const bool enabled = nv_env_enabled("NV_OPT");
    return enabled;
}

inline bool nv_opt_fp4()      { static const bool v = nv_opt_global() && nv_env_enabled("NV_OPT_FP4");  return v; }
inline bool nv_opt_fq4()      { static const bool v = nv_opt_global() && nv_env_enabled("NV_OPT_FQ4");  return v; }
inline bool nv_opt_q()        { static const bool v = nv_opt_global() && nv_env_enabled("NV_OPT_Q");    return v; }
inline bool nv_opt_fa()       { static const bool v = nv_opt_global() && nv_env_enabled("NV_OPT_FA");   return v; }
inline bool nv_opt_fa_regkq() { return nv_opt_fa(); }
inline bool nv_opt_fa_nomask(){ return nv_opt_fa(); }
inline bool nv_opt_ar()       { static const bool v = nv_opt_global() && nv_env_enabled("NV_OPT_AR");   return v; }
inline bool nv_opt_norm()     { static const bool v = nv_opt_global() && nv_env_enabled("NV_OPT_NORM"); return v; }
inline bool nv_opt_bf16()     { static const bool v = nv_opt_global() && nv_env_enabled("NV_OPT_BF16"); return v; }
inline bool nv_opt_fp8()      { static const bool v = nv_opt_global() && nv_env_enabled("NV_OPT_FP8");  return v; }
inline bool nv_opt_pad()      { static const bool v = nv_opt_global() && nv_env_enabled("NV_OPT_PAD");  return v; }
inline bool nv_opt_q6_hfma2() { return nv_opt_q(); }
inline bool nv_opt_qk_hfma2() { return nv_opt_q(); }

// Centralized crossover thresholds for L1-L4 dispatch hooks.
namespace nv_thresh {
inline constexpr int fp4_mmvq_max_batch = 8;
inline constexpr int q_mmvq_max_batch   = 8;
inline constexpr int q_hfma2_min_batch  = 9;
inline constexpr int q_hfma2_max_batch  = 160; // Covers pp128 with BN=64 DualSMEM; cuBLAS ALGO5 at N > 160
inline constexpr int q_hfma2_q6k_max    = 160;
inline constexpr int fa_min_seq_len            = 1;
inline constexpr int fa_q8_gqa_min_blk_per_sm  = 3; // min KV-tiled blocks/SM before enabling Q8_0 GQA ncols2>1
inline constexpr int ar_p2p_max_bytes          = 1 << 20;
} // namespace nv_thresh
