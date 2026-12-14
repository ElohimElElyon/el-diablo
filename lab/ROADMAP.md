<img src="../media/0857b2491a8327fdd8f7ab7b7906ca39.jpg" width="360" alt="el-diablo">

# el-diablo Roadmap

## Tested
- `[Done]` `01_99860d1` `sensenova_loop` + MTP + DFlash2 (`MTP` `32.2 t/s` > `DFlash2` `30.7/25.1`)
- `[Done]` `02_1713c3d` merge upstream `b12926` (`NV134` 2-warp `mmvq` +9% TG on `Qwen3.5-4B`)
- `[Done]` `03_92eb985` `NV168` TU116 no-TC (+214..226% PP), `NV134` `Q8_0->F16` (0 HMUL2), `NV130` `no_dp4a` 2-acc (+4.8..6.7% TG)
- `[Done]` `04_12ca7c6` `NV168` cuBLAS `PEDANTIC` (+15.1x FP16, +70% BF16 PP), `BF16->F16/F32` (+29..110% PP), wire `no_fp8`/`no_fp4`/`no_bf16`
- `[Done]` `05_cbac88c` `NV130` GP100 `MMVQ` 4-row/`small_k` (+22.8..26.0% TG; +34..37% vs b12886) + Pascal `MMQ` `occ=3`/`stream_k`
- `[Done]` `06_e431fa8` `NV130` `nv130-fp4` `HFMA2` GEMV/MTP/prefill + `GROUP_M=8` swizzle (`+38..74%` PP / `+31%` TG on 27B NVFP4)
- `[Done]` `07_ff920c6` `NV130` `nv130-q-hfma2` subnormal `HFMA2` + `GROUP_M=8` (`+94..174%` pp32, `+21..70%` pp64 on Q4/Q6/Q8)
- `[Done]` `08_085a90c` `NV130` 2-GPU P2P `FP16` wire AllReduce (`27B NVFP4` `+59%` PP / `+55%` TG vs b12886; `34.0-34.6 t/s`)
- `[Done]` `09_01d2635` `NV130`/`NV168` native `F8_E4M3` KV `HFMA2` FlashAttention (`+16.6..41.1%` TG @ 32k) + `-ctk/-ctv fp8/f8` aliases
- `[Done]` `10_21ca3e5` `NV130`/`NV168` `64x` F8 `q_scale` PPL fix + `NV134` native `F8->FP32` TILE FA (`+17.6%` TG @ 32k, `0 HMUL2`, zero `f16_extra` VRAM)
- `[Done]` `11_fb4d18d` `NV130` fused `RMSNorm+Mul+NVFP4` activation pack (`2xP100` `27B NVFP4` `tg128` `34.28 t/s`, `-26.7%` pack launches)
- `[Done]` `12_1dcb5d6` `NV130`/`NV168` native `HFMA2` `F8_E4M3` GEMV/GEMM (`2.19x`..`5.66x` on `4096x14336`) + `NV168` `PEDANTIC` HGEMM
- `[Done]` `13_8da26fb` SASS-upgraded `no-fp8`/`no-fp4`/`no-bf16`/`no-dp4a` (`1.33x-5.25x` `prim4_bench`, `0 HMUL2` on `sm_61`, `-2..-18` REG in `nv130-fp4`)
- `[Done]` `14_19149c4` `NV130` lazy in-place GPU `super4` repack (`NVFP4`/`MXFP4`, 0% VRAM): `2xP100 27B NVFP4` `39.0 t/s` (`-sm tensor`, `+12.7%`) / `25.3 t/s` (`-sm layer`, `+13.6%`)
- `[Done]` `15_0451395` `NV130`/`NV134`/`NV168` lazy in-place GPU `super4` repack (`Q4_0`/`Q8_0`/`Q6_K`, 0% VRAM): `2xP100 27B Q4_0` `40.4 t/s` (`+15.2%`), `27B Q6_K` `26.1 t/s` (`+11.6%`), `1xP100 9B Q8_0` `27.9 t/s` (`+21.3%`), `NV134` `+2.0..5.9%`, `NV168` `+0.4..1.6%`
- `[Done]` `16_a080a31` `NV130` `q-hfma2` `N=9..128` crossover (`pp16` `1.7x-3.0x`, `Q4_K` `pp128` `+13.0%`), `FP8` `scale_fold` fix, final `pp4k` + `PPL` sweep across all 3 chips (`2xP100 27B NVFP4` `40.3 t/s` `+83.8% TG`, `1xP100 4B Q4_0` `96.0 t/s` `+46.6% TG`)
- `[Done]` `17_089ae42` `NV130` wire `fp4_pair` fusion + `add_alloc_deps` + `ggml_backend_meta_graph_optimize` (`2xP100 27B NVFP4` warm ABBA: `pp256` `+0.66%`, `pp1024` `+0.49%`, `tg128` `+0.25%`)
- `[Done]` `18_acf1657` `NV130`/`NV168` load-time inplace `BF16->F16` weight conversion (`NV130 4B BF16` `pp32` `+26.6%` / `pp256` `+13.0%`; `NV168 0.8B BF16` `pp32` `+33.7%` / `pp1k` `+10.0%`; `NV134` untouched)
- `[Done]` `19_1ebb99a` `NV130` `F16 mr4` GEMV (`4B BF16->F16` `tg128` `38.0 -> 53.1 t/s`, `+39.8%`) + `Qwen3.5` `graph_mtp kv_only` prefill fast path
- `[Done]` `20_9ce3557` merge upstream `b12973` (`qwen4exp`, internal ops) + `f8_e4m3` Qwen4 KV + 2-slot LRU `q8_1_cache`
- `[Done]` `21_2a3f323` `NV130` `3:1` `no_dp4a_gemm` prefill optimization
- `[Done]` `22_3c5d9a2` `NV130` Pack A/B/C fused Norm/Act/HC/GDN/shexp pipelines, `Q6_K HFMA2` GEMV (`STACK:0`), 16B `fattn-tile`, flat `im2col` (`Qwen4` `+18%` TG, `27B` `42.5 t/s`)
- `[Done]` `23_05b130e` `DFlash2` / `DSpark` `-sm tensor` fix + eliminate `200 MiB` (`84.6 ms/step`) `layer_inp_dev` host bounce
- `[Done]` `24_1fa1d6a` `NV130`/`NV134`/`NV168` Sparse FA + multi-block `top-k-mask` (`Qwen4 128k` PP `+106.8%` / TG `+11.3%`), `q_hfma2` GMEM->SMEM pre-scale + 4-CTA L2 cap (`+4.7..5.8%` PP), `NV134` FP32/`dp4a` unlock (`+6.2%` TG), `Q8_0` KV GQA (`27B 64k` `+25.0%`)
- `[Done]` `25_f54ee8c` `NV130`/`NV134` paired-row `fp4_gemm_pair_h2_sm60` (`BN=2..8`) + fused `gated_delta_net_small_n_f2_sm60` (`n=1..8`, `REPLAY=1`): `27B NVFP4` `pp2..8` `+9.4..+36.9%`, live `MTP_2` `53.9 -> 59.8 t/s` (`+11.0%` CODE) / `48.7 -> 57.1 t/s` (`+17.3%` CHAT)
- `[Done]` `26_67e2004` `NV130` `flash_attn_tile_hfma2` tile-wide `half2` KQ accumulation (`FLASH_ATTN_EXT` `hsk=256 kv=16384 nb=512` `8.62 -> 9.94 TFLOPS` `+15.3%`, `27B d128k` `151.9 -> 165.5 t/s` `+9%`); proved `4x8`/`8x8` FA tiles `NO-GO` on `sm_60`
- `[Done]` `27_cf9d53e` `NV130` lean `Q8_0` `HFMA2` (`b=3..4`), fused `F16` `alpha+beta` pair (`-48` launches), fused `fp4_pack_y_eo` epilogue in `ffn_gate+up` (`-64` launches), and surgical `Split-K=2` on `attn_gate` (`grid<=224`): `27B NVFP4` `tg128` `42.51 -> 43.06 t/s` (`+1.3%`), `pp4` `112.47 -> 116.72 t/s` (`+3.8%`)
- `[Done]` `28_7f97c40` merge `upstream/master` (`2026-12-09`: GDN prologue fusion, `q8_0` sparse FA decode, `f8_e4m3` lightning indexer, `qwen4exp` MTP/QKV fixes, server cache/checkpoint improvements; 0% regression on `27B`)
- `[Done]` `29_c8866b3` enable `-sm tensor` for `sensenova_loop` (`2x P100 SenseNova-Loop-9B Q4_K_M`: `pp512 346.5 -> 522.8` `+50.9%`, `tg128 29.9 -> 46.0` `+53.6%`, `MTP n=2 32.2 -> 61.0`, `512k` ctx, 100% greedy match)
- `[Done]` `30_8f4d808` `NV130` native `block128` `F8_E4M3` converter + CPU AVX2/F16C expert-grouped `-ncmoe` + fused CUDA `HFMA2` `gate+up+GLU` (`REG:46-67 STACK:0`): `Qwen4-35B-A3B-FP8` (`-ncmoe 10`, `16k`) `487.6 / 44.6 t/s`, `PPL 6.02` (beats `Q8_0` `6.04`)
- `[Done]` `NV130` `Q5_K` `N=1..8` `HFMA2` + fused `gate+up+GLU` + `ROPE+VIEW+SET_ROWS` `F8_E4M3` KV (`nv130-q-hfma2.cu`, `rope.cu`, `fusion.cu`, `STACK:0`): `2xP100 Qwen4 UD-Q5_K_XL` `pp3 152.1 -> 154.0` (`+1.2%`), `tg128 76.9 -> 77.3` (`+0.6%`), `MTP 2 83.7 -> 87.8 t/s` (`+4.9%`); `Q4_K` `N=1..4` `HFMA2` disabled (no-dp4a MMVQ still faster on `Q4_K`)
- `[Done]` `NV130`/`NV134` iterative `ggml-backend-meta` `split_state_cache` warmer (fixes `8 MiB` stack overflow on `27B NVFP4 -sm tensor + MTP`), pure-FP32 chunked WY `gdn_chunked_f32_sm60` (`C=16, V=64, REG:124 STACK:0`, `94/94` PASS, `H=48 n=512` `2.70x` on `NV130` / `1.45x` on `NV134`, `2xP100 27B NVFP4` `pp512 313.5 -> 319.2` `+1.8%` / `pp2048 309.7 -> 313.4` `+1.2%`), `Q*` MoE `min_neff 16 -> 4` (`Qwen4 Q5_K_XL` `pp512 1013.8 -> 1144.6` `+12.9%`, `pp256 +9.2%`), and `NV130` `fp4_hfma2_tiled_mmid_sm60` (`REG:70-92 STACK:0`, `102/102` PASS, `Qwen4 NVFP4` `pp64 +40.9%`, `pp256 +33.8%`, `pp512 974.6 -> 1319.7` `+35.4%`)
- `[Dead-End]` `NV130` `fattn-vec.cuh` `f8_e4m3` GQA `8B/16B` decode (reverted): existing `flash_attn_tile_hfma2` (`26_67e2004`) already routes GQA `f8_e4m3` at `462-492 GB/s` (`gqa=1..4`) and `265-296 GB/s` (`gqa=6..8`), beating `fattn-vec` by `15-27%`
- `[Done]` `36_39631a0` `NV130` `__ldcg` coherency fix in `fp4_gemv_splitk2_hfma2_sm60` + GP100 memory-arch audit
- `[Done]` `37_186dcd9` `NV130` `Q5_K`/`Q6_K` `N=1` GEMV overhaul (`q_pack_y16_sm60`, 8 lanes/sb, hoisted loads, branchless `u2f_nocvt`/`s2f_nocvt`, `ROWS_PER_WARP=4`, `STACK:0`): `2xP100 27B UD-Q4_K_XL` `tg128 30.29 -> 35.17 t/s` (`+16.1%`), `d16384 29.05 -> 33.25` (`+14.5%`)
- `[Done]` `38_4bea7b4` `NV130` `Q4_K` `N=1` GEMV on shared `q_pack_y16_sm60`: `27B UD-Q4_K_XL` `tg128 35.53 -> 36.01 t/s` (`+1.35%`), `d16384 33.95 -> 34.45` (`+1.47%`)
- `[Done]` `39_9044168` `NV130` route dense `N=2..8` `Q4_K`/`Q5_K` to `no-dp4a` `VMAD` `MMVQ`: `27B UD-Q4_K_XL` `pp2/3/4` `+25.6..+37.5%`, `Qwen4 UD-Q5_K_XL` `pp2/3/4 +4.3..4.9%`, `tg128 +3.5%`
- `[Done]` `40_1dadc77` `NV130` `Q6_K` `prefetch.global.L1` in MoE tiled GEMM + dead small-N cleanup: `Qwen4 UD-Q6_K_XL` `pp512 1017.1 -> 1151.3 t/s` (`+13.2%`), `tg128 76.8 -> 78.9` (`+2.8%`)
- `[Done]` `41_f68b555` `dflash2` skip anchor row in drafter `lm_head` (single block): `27B NVFP4` `DFlash2 Q8_0 n=3` `58.0-58.4 -> 58.6-58.7 t/s` (`+0.7%`)
- `[Done]` `42_88fab32` `NV130` auto `CUDA_SCALE_LAUNCH_QUEUES=4x` in `ggml_cuda_init()`: removes `~318 ms/ubatch` 1024-queue host stall in `-sm layer`; `2xP100 -sm layer pp2048` `27B UD-Q4_K_XL 290.0 -> 336.0 t/s` (`+15.8%`), `27B NVFP4 295.9 -> 363.7 t/s` (`+22.9%`)
- `[Done]` `43_44fe4b8` `NV130` `cuBLAS` wave-aware `ALGO` + `src1` `F16` cache + fused `FP16 GLU` + `IQ4_XS`/`IQ4_NL` `HFMA2` `N=9..96` (`max_batch=96`, non-contig `BF16`/quant view fix): `2xP100 27B UD-Q4_K_XL` `pp32 118.9 -> 202.8` (`+70.5%`), `pp64 183.9 -> 244.5` (`+32.9%`), `pp128 +5.9%`, `pp256 +4.6%`, `pp2048 -ub 2048 441.5 -> 446.9 t/s` (`+1.2%`), `tg128` flat (`35.9 t/s`); `27B NVFP4` flat (`-0.3..-0.6%`)
- `[Done]` `44_dfcd7e5` hybrid TP+PP device grouping (`-dev CUDA0+CUDA1,CUDA2` under `-sm layer`, `device_group_sizes` C API, trailing `PARTIAL` AllReduce & `buffer_get_tensor` fix in `ggml-backend-meta`, pointer-stable per-stage split-state userdata): `2xP100+P104` vs 3-GPU `-sm layer` (`q8_0` KV): `Qwen4-35B UD-Q4_K_M` `790.2/55.1 -> 1145.9/59.7 t/s` (`+45.0% PP / +8.4% TG`), `27B UD-Q4_K_XL` `206.8/17.1 -> 321.0/22.9` (`+55.2% / +34.2%`), `27B NVFP4` `228.0/21.9 -> 353.5/28.1` (`+55.1% / +28.6%`)
- `[Done]` `46_3d33311` / `47_afda5d8` native `GGML_TYPE_NVFP4` KV cache + warp-parallel `k_set_rows_nvfp4_warp` (`27B-NVFP4 tg128 +4.1%`, `Qwen3.6 tg128 +7.1%`, `0.5625 B/elem`)
- `[Done]` `48_0506ace` / `53_4cd3f97` / `54_32158a4` tensor-split `Meta` events (`h_nextn_dev`), `fast_async_host_input` + pinned host staging ring, vocab-sharded `Meta` GPU `top_k` prefix sampling (`cudaStreamSynchronize -74% -> -56%`, `27B-QAD MTP3 -> 72.5 t/s`, `Qwen4-Q5 MTP2 -> 108-109 t/s`)
- `[Done]` `49_208c65c` / `50_8e73c79` / `51_6de06f4` / `52_*` multi-col `F16` HFMA2 MMVF, `sm_61` FP32 `nvfp4` KV `fattn-vec`, shared-Y `Q4_K`/`Q5_K`/`Q6_K` small-N HFMA2 (`27B Q5_K_XL pp4 +41.3%`), VRAM recurrent rollback for external `draft-simple`
- `[Done]` `55_f1957b7` / `56_9345108` / `57_db40e5a` / `58_84cf00d` silent-fallback sweep (`fattn-vec Q<=8`, `Q4_K`/`Q6_K` MoE `N=1..8`, `q6k_gemv_sb1`, zero-spill `topk-moe`/`q5k`/`q6k`, `F16` 1-row/CTA `row_nc_sm60`, full VRAM-resident MTP, `Flash-Next` `F16 K=320 hc_up_pre`, fused `NVFP4` KV `ROPE+VIEW+SET_ROWS`)
- `[Done]` `59_ffc2ee1` / `60_*` `NVFP4` `fp4_gemm_pair_h2_sm60` + `N=1` `half2` overhaul (zero-`XMAD`, SWAR `UE4M3->half2`, `PF1=1` on `BN=4 HAS_GATE`, warp-shuffle `PACK_GLU`, `M=5120` 320-CTA grid; `27B-QAD pp4 +5.51%`, `tg128 +1.55%`, live `MTP3` `78.7 -> 81.5` / `61.7 -> 68.9 t/s`) + `sm_61` `q8_0_hc_up_pre_q8_1` `LO_ROW_BLOCKS` stride fix (`100%` char-exact; clean `P104 Qwen4-Q5` optimal `MTP n=2` `43.2/36.5 t/s`)

- `[Done]` `61_2207fbd` lockstep P2P AllReduce zero-CPU-sync (`EventSync 4824 -> 0`) + MTP dual-scheduler (`sched_no_out`) & Meta 2-UID cache (`StreamSync 354 -> 284`): `Qwen4-Q5 MTP n=2` `115.0 -> 121.3 t/s (+5.48%)` CODE / `88.8 -> 93.5 (+5.29%)` PROSE, `tg128 79.62 -> 80.03 (+0.52%)`; `P104 Qwen4-Q5 MTP n=2` `40.35 -> 42.25 (+4.71%)`; `27B-QAD` `pp4 123.86`, `MTP3 CODE 85.30` (`150W` vs `250W` PL: `+4.75%` `pp512`, `+1.99%` `MTP3`, `-0.07%` `tg128`)
- `[Done]` `62_*` `NV130` MoE `HFMA2` completion (`q5k_gemv_sb1` + in-CTA SMEM Y-pack on `q5k/q6k_sb1`, fused `IQ4_XS` MoE `gate+up`, `IQ2_S`/`IQ3_XXS`/`IQ3_S`/`Q2_0` tiled MMID) + MTP CPU-sampling `gf_res_prev_active[2]` crash fix: `Qwen4 UD-Q4_K_M` `tg128 75.48 -> 81.25 (+7.64%)`, `pp4 175.93 -> 203.83 (+15.86%)`, `MTP2 CODE +13.27%`; `Qwen4 UD-Q5_K_XL` `tg128 79.03 -> 81.06 (+2.58%)`; `Flash-Next` `pp512 600.50 -> 741.53 (+23.48%)`, `tg128 +1.21%`

## Queue
- `NV130`: `Qwen4-Q5` MoE `mul_mat_id` prefill (`PP 1248 -> ~2400 t/s` headroom)
- `NV130`: further trim remaining `StreamSync` (`284` / 64 tok) in MTP loop if needed
