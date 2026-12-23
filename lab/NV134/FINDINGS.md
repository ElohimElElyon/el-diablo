# NV134 Findings (`GP104`, `sm_61`)

## Hardware Micro-Probe (`hw_probe`, GPU 3)

| Experiment | Measured | Takeaway |
| --- | --- | --- |
| VRAM Read BW (256 MB, `float4`) | `__ldg 297.9`, `.ca 298.0`, `.cg 297.9`, `.cs 297.9 GB/s` | Cache hint has zero impact on pure streaming BW (~93% of 320 GB/s GDDR5X) |
| L1-Pollution (64 MB W + 4x 16 KB y) | `W:__ldg 291.6` vs `W:.cs 291.9` vs `W:.cg 290.9 GB/s` | 0% delta; 2 MB L2 absorbs hot `y` traffic cleanly |
| 16 KB `y` Broadcast (256 thr, 8 rows) | Coop SMEM `20.90 cyc` (`159.8 GB/s`), SHFL `21.00` (`159.3`), Warp0 SMEM `21.40` (`156.2`), `__ldg 40.59` (`82.8`) | Coop SMEM beats `__ldg` by `1.93x`; SHFL ties Coop SMEM (`-0.3%`) at `0` SMEM |
| Multi-Block SMEM (128 thr, 1..8 blk/SM) | `agg`: `74.5 -> 127.0 -> 128.0 -> 127.4 B/cyc/SM`; `dep_lat`: `25.5 -> 26.1 -> 27.9 -> 32.8 cyc` | No aggregate SMEM penalty; hits `128.0 B/cyc/SM` peak at `2-4 blk/SM`; low dep-latency growth |

## `IDP4A` (`__dp4a`) Pipeline Debug (`pipe_cmp_sm61`, GPU 3, 15 SMs, `STACK: 0`)

| Kernel / SASS | ops/cyc/SM | MACs/cyc/SM | TOPS/TFLOPS | DepLat | ILP8 (1w) | EffGHz | Pipe / Takeaway |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `IDP.4A.S8.S8` (`__dp4a`) | `117.63` | `470.52` | `22.44` | `6.16c` | `1.72c/op` | `1.589` | 128-wide ALU pipe (`4 MAC/op`, `3.9x` INT8 MACs vs `FFMA`) |
| `FFMA.FTZ` (FP32) | `121.20` | `121.20` | `5.76` | `6.16c` | `1.50c/op` | `1.585` | 128-wide FP32/ALU core pipe |
| `XMAD.S16.S16` (`int16`) | `121.56` | `121.56` | `5.75` | `6.19c` | `1.50c/op` | `1.578` | 128-wide FP32/INT16 core pipe |
| `LDS.U.32` (SMEM 32b) | `32.04` | `-` | `-` | `-` | `-` | `1.611` | 32-wide LD/ST pipe (`128 B/cyc/SM`) |
| Mix `IDP4A + FFMA` (1:1) | `117.66` | `294.14` | `15.33` | `-` | `-` | `1.738` | **SAME 128-wide pipe** (0% overlap vs solo `117.63`) |
| Mix `IDP4A + XMAD` (1:1) | `117.76` | `294.39` | `15.32` | `-` | `-` | `1.734` | **SAME 128-wide pipe** (0% overlap vs solo `117.63`) |
| Mix `IDP4A + LDS` (1:1) | `62.26` | `124.52` | `6.57` | `-` | `-` | `1.759` | **100% OVERLAP** (`31.13 LDS` = `97.2%` solo + `31.13 IDP4A` free) |

## Open-Accumulator ILP Probe (`__dp4a`, `sm_61`)

| Regime | Measured (`1-acc -> 2-acc`) | Verdict |
| --- | --- | --- |
| VRAM GEMV | `284.0 -> 284.8 GB/s` (`+0.2%`) | **SKIP in `mmvq`**: strictly GDDR5X-bound |
| L1/L2 `2w/blk` | `+10..11.5%` | **CANDIDATE for `MMQ`**: compute/L1-bound inner loops benefit from 2-acc ILP |

## `stream_k` Dead-End (`GPU 3`, `mmq-config-pascal-dp4a.cuh`)

- Enabling `stream_k = true` regressed `NV134` (15 SMs) across all `pp32..2048`: `Q4_K_M` `-0.5..-2.8%`, `Q5_K_M` `-0.5..-1.1%`, `Q8_0` `-1.0..-7.5%` (fixup overhead outweighs tail-wave savings). **Reverted**.

## `NV134` Kernel Unlocks & Dead-Ends (`GPU 3`, `P104-100 8GB`)

- **Unlocked pure-FP32 / `dp4a` paths (`gated_delta_net.cu`, `fusion.cu`, `vecdotq.cuh`, KEPT)**:
  - `gated_delta_net_n1_f2_sm60` + inline `beta/alpha` gate fusion (pure FP32, `0` FP16 ops, `REG: 40/48, STACK: 0`): SenseNova-9B `tg128 +1.22%`, Qwen4 sidecar `+0.5%`.
  - `super_q6_K_x4` `uint2` (`LDG.E.64`) in `vecdotq.cuh` (`STACK: 0`): SenseNova-9B `tg128 +1.45%`.
  - `MMVQ gate+up+GLU` fusion in `fusion.cu` (`nv_opt_q()`): SenseNova-9B `tg128 +3.72%`, Qwen4 sidecar `+1.4%` (unlike `NV130`, `NV134` `dp4a` MMVQ benefits strongly).
  - Combined (`23_05b130e -> build-exp`, `q8_0` KV): SenseNova-Loop-9B `tg128 18.57 -> 19.73 t/s` (**`+6.2%`**), `d=16k 15.89 -> 16.76` (**`+5.5%`**); Qwen4-35B-A3B `UD-Q5_K_XL` (`-ot exps=CPU`) `tg128 27.90 -> 28.58 t/s` (**`+2.4%`**). Gates: `GATED_DELTA_NET 94/94`, `MUL_MAT 653/653`, `MUL_MAT_ID 280/280`, `FLASH_ATTN_EXT 4466/4466` PASS, greedy `--temp 0` 100% exact match.
- **Dead-ends on `NV134` (reverted)**:
  - `q8_0_row_mmvq_sm60`: `0.0%` neutral (`28.58` vs `28.60`) because upstream `dp4a` `super_q8_0_x4` MMVQ already matches it.
  - 2-acc `__dp4a` ILP in `MMQ` (`vecdotq.cuh`): SenseNova-9B `pp512` regressed `-2.13%` (`301.87 -> 295.45`) because `MMQ` 2D tiles already saturate `IDP4A` ILP and extra accumulators/`IADD` add overhead.
  - `Q8_0` KV `ncols2 > 1` (`fattn-vec.cuh`): `D=256 ncols2=4` hit `REG: 255` on 15 SMs and regressed `d=16k` (`16.76 -> 15.89`); restricted to `NV130`/`NV168`.
- **`sm_61` `nvfp4` KV FA + multi-token `q8_0_hc_up_pre_q8_1` (`50_*`, `55_*`, `57_*`, `60_*`, KEPT)**:
  - Enabled FP32-unpack `flash_attn_ext_vec_hfma2` for `nvfp4` KV (`7/7` PASS, `0 HMUL2`, `STACK:0`, `Qwen3.5-0.8B d4096 +23.5%`), raised `fattn-vec` `Q->ne[1]` cap to `8` + `q8_kv`/`f8_kv` GQA head-sharing (`Qwen4-Q5 MTP4 +4.3%`), and fixed `q8_0_hc_up_pre_q8_1` `LO_ROW_BLOCKS = HAS_LO_Q8 ? 16 : 8` stride (`60_*`, `100%` char-exact `1158/1158`, `STACK:0`).
  - Clean `P104-100` `Qwen4-35B-A3B UD-Q5_K_XL` (`-ot exps=CPU --moe-cache-mib 1900 --moe-cache-cpu-share 1.00`, `q8_0` KV, `--temp 0 --backend-sampling -n 256`, `CODE/PROSE`): `n=0 32.6/31.6 (32.1)`, `n=1 39.9/36.6 (38.3)`, **`n=2 43.2/36.5 (39.9 t/s)`**, `n=3 39.4/31.9 (35.7)`, `n=4 38.3/30.1 (34.2)`, `n=5 35.6/27.2 (31.4)` -> **optimal `MTP n=2`**.
  - **`61_a1c9d60` MTP dual-sched (`sched_no_out`)**: lifted `P104 Qwen4-Q5 MTP n=2` (`CODE`) `40.35 -> 42.25 t/s (+4.71%)`; with `--moe-cache-cpu-share 1.00` misses after warmup run on CPU (`28756/29357`), so async DMA overlap for cache-miss uploads is unnecessary.

## Dead-End: `BC4_UNORM`, Byte LUT & `SiLU` TMU LUT (`2026-12-23`, `GPU 2` `P104-100`, `sm_61`, `15 SMs`, `L2=2.0 MiB`)

- From `scratch/tmu_int4/bench_ideas.cu` (`STACK:0`, `32 MiB` = 67.1M 4-bit weights):
  - **`SiLU` 1024-entry TMU 1D linear LUT (`[-8, 8]`)**: **`0.005 ms` (`770.8 Gelem/s`, max err `0.007836`)** vs SFU `t / (1 + __expf(-t))` **`0.003 ms` (`1312.8 Gelem/s`)** - `NV134` FP32/SFU is full-rate; only FP16 is 1:64.
  - **`BC4_UNORM` (`32.00 MiB`, `4.00 bpw`)**: `0.690 ms` (`48.6 GB/s`, `97.2 Gelem/s`) scalar, **`0.370 ms` (`90.7 GB/s`, `181.4 Gelem/s`)** 4x unroll - beats `LDG u128 + PRMT + HFMA2` (`1.222..2.443 ms`, `27.5..54.9 Gelem/s`) only because `BC4` accumulates in FP32 while `HFMA2`/`HADD2` hit the 1:64 FP16 wall (raw GDDR5X `LDG u128` XOR ceiling: `0.114 ms`, `293.9 GB/s`).
  - **Cache-resident unpack**: `PRMT`+`HADD2` `27.2 Gelem/s`, `PRMT` bias-folded `53.8 Gelem/s`, `TMU tex1Dfetch 256x float2` LUT `54.0 Gelem/s`, SMEM `256x half2` LUT `44.9 Gelem/s`.
  - **Takeaway**: skip TMU/3D offload; on `NV134` use pure FP32 / `dp4a` with `LDG u128`.
