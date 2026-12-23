#pragma once

#include <cstdlib>
#include <cstring>

// Device compile-time architecture guards (exact match only; never use < 700).
// NV130: Tesla P100 (GP100, sm_60) - native FP16 HFMA2, no dp4a.
// NV134: P104-100   (GP104, sm_61) - native dp4a, 1:64 crippled FP16.
// NV168: GTX 1650S  (TU116, sm_75) - Turing FP16 + dp4a, no Tensor Cores.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 600)
#    define NV130 1
#else
#    define NV130 0
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 610)
#    define NV134 1
#else
#    define NV134 0
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 750)
#    define NV168 1
#else
#    define NV168 0
#endif

// Host-side dynamic per-device helpers (never cache cc in static).
inline constexpr bool nv_is_130(int cc) { return cc == 600; }
inline constexpr bool nv_is_134(int cc) { return cc == 610; }
inline constexpr bool nv_is_168(int cc) { return cc == 750; }

inline constexpr bool nv_has_fast_fp16(int cc) { return nv_is_130(cc) || nv_is_168(cc); }
inline constexpr bool nv_has_dp4a(int cc)      { return nv_is_134(cc) || nv_is_168(cc); }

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

inline bool nv_opt_fp4()  { static const bool v = nv_opt_global() && nv_env_enabled("NV_OPT_FP4");  return v; }
inline bool nv_opt_fq4()  { static const bool v = nv_opt_global() && nv_env_enabled("NV_OPT_FQ4");  return v; }
inline bool nv_opt_q()    { static const bool v = nv_opt_global() && nv_env_enabled("NV_OPT_Q");    return v; }
inline bool nv_opt_fa()   { static const bool v = nv_opt_global() && nv_env_enabled("NV_OPT_FA");   return v; }
inline bool nv_opt_fa_regkq()  { static const bool v = nv_opt_fa() && nv_env_enabled("NV_OPT_FA_REGKQ");  return v; }
inline bool nv_opt_fa_nomask() { static const bool v = nv_opt_fa() && nv_env_enabled("NV_OPT_FA_NOMASK"); return v; }
inline bool nv_opt_ar()   { static const bool v = nv_opt_global() && nv_env_enabled("NV_OPT_AR");   return v; }
inline bool nv_opt_norm() { static const bool v = nv_opt_global() && nv_env_enabled("NV_OPT_NORM"); return v; }
inline bool nv_opt_bf16() { static const bool v = nv_opt_global() && nv_env_enabled("NV_OPT_BF16"); return v; }
inline bool nv_opt_fp8()      { static const bool v = nv_opt_global() && nv_env_enabled("NV_OPT_FP8");      return v; }
inline bool nv_opt_pad()      { static const bool v = nv_opt_global() && nv_env_enabled("NV_OPT_PAD");      return v; }
inline bool nv_opt_q6_hfma2() { static const bool v = nv_opt_global() && nv_env_enabled("NV_OPT_Q6_HFMA2"); return v; }
inline bool nv_opt_qk_hfma2() { static const bool v = nv_opt_global() && nv_env_enabled("NV_OPT_QK_HFMA2"); return v; }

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
