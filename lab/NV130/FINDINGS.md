# NV130 Findings (`GP100`, `sm_60`)

## Layer 0 Microbenchmarks (`no_dp4a` & On-Chip Staging)

| Experiment | Measured | Takeaway |
| --- | --- | --- |
| `no_dp4a` operand staging | SMEM `38.6 cyc` vs L1 `42.1 cyc` vs SHFL `45.1 cyc` | SMEM beats L1 by `+9%` and SHFL by `+16%` |
| `no_dp4a_gemm` (3:1) vs `no_dp4a_gemv` | `5.50 cyc/4B` vs `6.94 cyc/4B` (pre-unpacked) | `PRMT` shares the video/XLU pipe; `3:1 gemm` only beats `gemv` when both operands are pre-unpacked |

## Hardware Micro-Probe (`hw_probe`, GPU 0)

| Experiment | Measured | Takeaway |
| --- | --- | --- |
| VRAM Read BW (256 MB, `float4`) | `__ldg 595.8`, `.ca 595.9`, `.cg 595.8`, `.cs 595.9 GB/s` | Cache hint has zero impact on pure streaming BW (~81% of 732 GB/s HBM2) |
| L1-Pollution (64 MB W + 4x 16 KB y) | `W:__ldg 450.0` vs `W:.cs 450.0` vs `W:.cg 450.1 GB/s` | 0% delta; 4 MB L2 absorbs hot `y` traffic cleanly |
| 16 KB `y` Broadcast (256 thr, 8 rows) | Coop SMEM `26.97 cyc` (`334.6 GB/s`), Warp0 SMEM `27.75` (`326.8`), SHFL `27.64` (`326.1`), `__ldg 65.45` (`140.1`) | Coop SMEM beats `__ldg` by `2.39x`; SHFL matches within `-2.5%` at `0` SMEM |
| Multi-Block SMEM (128 thr, 1..8 blk/SM) | `agg`: `92.9 -> 122.5 -> 122.1 -> 127.1 B/cyc/SM`; `dep_lat`: `28.3 -> 30.3 -> 32.3 -> 48.5 cyc` | No aggregate SMEM penalty; saturates `~128 B/cyc/SM` at `2 blk/SM`; dep latency rises at `8 blk/SM` |
| Load Width (256 MB Read BW / Lat / Regs) | `32b`: `554 GB/s`, `89.5/506.6 cyc`, `26 R`; `64b`: `595 GB/s`, `92.6/509.9 cyc`, `26 R`; `128b`: `597 GB/s`, `99.5/514.3 cyc`, `32 R` | **`64-bit` is the GP100 sweet spot**: `+7.3%` BW over `32b` at `+0` regs; `128b` adds only `+0.4%` BW for `+6` regs and `+10 cyc` L1/L2 lat |
| Cache Bypass Hint (`sm_60` SASS) | `ld.global.cs -> LDG.E` (`89.5 cyc` L1 hit); `ld.global.cg -> LDG.E.CG` (`261.3 cyc` L2) | Only `.cg` truly bypasses L1/TEX on GP100; `.cs` still hits L1/TEX |
| Native `VMAD` (`cuobjdump -sass`) | `sm_60`: `4` native `VMAD.S8/S16` insns (`no_dp4a_vec`); `sm_75`: `0` `VMAD` (`16 PRMT + 15 IMAD`) | `VMAD` is a real 1-op hardware SASS instruction on Pascal `sm_60` (removed on Volta/Turing) |

## Hardware Claims Verification (`claims_sm60`, GPU 0, `sm_60`)

| Claim | SASS Proof & Measured (GPU 0, `STACK: 0`) | Verdict |
| --- | --- | --- |
| `atomicAdd(__half2*)` vs `atomicAdd(float*)` | Global emits native `RED.E.ADD.F16x2.RN` / `ATOM.E.ADD.F16x2.RN` (SMEM branch uses `ATOMS.CAS` + `HADD2`). `RED`: `1.00` vs `1.00 cyc/op` (uncontended, 256t), `3.03` vs `3.03` (contended, 32t). `ATOM` (32t): `10.13` vs `5.53` uncont., `11.81` vs `7.22` cont. | **WORKS (global `RED`/`ATOM`)**: native FP16x2 global atomics match `float` `RED` (`2x` element rate); SMEM is `ATOMS.CAS` dead-end |
| `0x64006400` vs `no_int_hfma2.cuh` subnormal | Exact (`0` err, all 16 INT4 / 256 INT8, `--use_fast_math` keeps FP16 subnormals). INT4: `sub_raw` `12` vs `19` insns (`6.53` vs `9.94 SM-cyc/warp`, `2605` vs `1658 Gelem/s`, **`1.52x`**). INT8: `sub_raw` `8` vs `10` insns (`4.46` vs `5.48 SM-cyc/warp`, `2037` vs `1656 Gelem/s`, **`1.23x`**) | **`no_int_hfma2.cuh` WINS**: `0x64006400` is strictly slower on `sm_60` (`+LOP32I.OR + HADD2` overhead) |
| `__hmax2` on `sm_60` | `0` `HMAX2`, `0` `HSET2`/`HSETP2`; lowers to **9 insns**: `4x HADD2.F32` + `2x FMNMX` + `2x F2F.F16.F32` + `1x XMAD.PSL.CLO` (`REG: 11`) | **MYTH / DEAD-END**: no native `HMAX2` on `sm_60`; silently emulates via FP32 unpack-`FMNMX`-repack |
| `VMAD.S8.S8` vs `HFMA2` (56 SMs) | `HFMA2`: `128.74 MACs/cyc/SM` (`18.69 TFLOPS`, `1.30 GHz`); `VMAD.S8.S8`: `32.15 MACs/cyc/SM` (`4.72 TOPS`, `1.31 GHz`); ref `VMAD.S16.S16`: `63.43 MACs/cyc/SM` (`9.37 TOPS`) | **CONFIRMED**: `HFMA2` beats `VMAD.S8.S8` by **`4.00x`** (`2.03x` vs `VMAD.S16.S16`) |
| `XMAD` (`int32` vs `uint16_t` vs `__mul24`) | `int32*int32`: `3 XMAD`; `uint16_t*uint16_t`: **`1 XMAD`** (`3x` fewer); `__mul24`/`__umul24`: `2 BFE/AND + 3 XMAD = 5` ops | **USE `uint16_t` (1 XMAD); NEVER `__mul24`** (`__mul24` is *worse* than `int32*int32` on `sm_60`) |
| `__constant__` folding (`FFMA` vs `HFMA2`) | `FFMA` static idx: folds `c[0x3][imm]` directly (`0 LDC`); `HFMA2` static idx: **NO folding** (`2x LDC.U16 + XMAD.PSL.CLO` + reg-only `HFMA2`) | **FFMA ONLY**: `HFMA2` is reg-reg-reg only on `sm_60` and never folds constant bank operands |
| Quarter-warp `LDS.128` bank conflicts | Same banks across 8-lane quarter-warps (`lane & 7`): `14.003 cyc` vs `14.004 cyc` (`0.00%` penalty); 2-way inside qw: `21.75 cyc` (`+55%`); 4-way: `38.00 cyc` (`+171%`) | **CONFIRMED**: `sm_60` checks `LDS.128` bank conflicts strictly per 8-lane quarter-warp |
| Threadblock Swizzling (`GROUP_M=8`, 4 MB L2) | `M=4096, N=2048, K=4096` (`2 CTA/SM`, `24 KB` SMEM): Linear `1.382-1.387 ms` vs `GROUP_M=8` **`1.274 ms`** (`1686 GB/s` eff) | **CONFIRMED (`+8.5%..+8.9%`)**: free L2 hit-rate boost for `nv130-fp4` and `nv130-q-hfma2` GEMMs |
| PCIe Topology & ACS (`nvidia-smi topo -m`) | `GPU 0 <-> GPU 1` = `PHB` (CPU root `00:01.0`/`00:01.1`, `Gen3 x8`), IOMMU off (`P2P` `6.06 GB/s` verified); `ACSCtl` requires root | **OK**: direct CPU-root P2P active (no CPU/RAM bounce) |

## Pipeline & MAC-Throughput Comparison (`pipe_cmp_sm60`, GPU 0, 56 SMs, `STACK: 0`)

| Kernel / SASS | MACs/cyc/SM | TOPS/TFLOPS | DepLat | EffGHz | Pipe / Takeaway |
| --- | --- | --- | --- | --- | --- |
| `HFMA2` (`FP16x2`) | `118.31` | `14.92` | `6.18c` | `1.126` | 2x64-wide FP16x2 pipe (power-throttled at 150W TDP) |
| `XMAD.S16.S16` (`int16`) | `62.97` | `8.79` | `6.16c` | `1.247` | Full 64-wide FP32/INT16 core pipe |
| `VMAD.S16.S16` | `58.99` | `8.29` | `6.29c` | `1.255` | 64-wide core pipe (`-6%` vs `XMAD`) |
| `VMAD.S8.S8` | `32.28` | `4.58` | `6.30c` | `1.268` | 32-wide XLU/video pipe (`0.51x` of `XMAD`) |
| Mix `XMAD + VMAD.S16` (1:1) | `59.17` | `8.29` | `-` | `1.251` | **SAME pipe** (0% dual-issue vs solo `58.99`) |
| Mix `VMAD.S16 + VMAD.S8` (1:1) | `51.63` | `7.62` | `-` | `1.318` | **SEPARATE pipes** (`+24%` over 41.7 single-pipe harmonic cap) |
| `no_dp4a_gemv (vec,vec)` | `42.83` | `6.15` | `-` | `1.283` | 1:1 `VMAD.S16:S8` (4B/call), XLU-limited |
| `no_dp4a_gemv (int,int)` | `39.49` | `5.51` | `-` | `1.246` | Adds `2x PRMT` on XLU pipe (`-7.8%` vs `vec,vec`) |
| `no_dp4a_gemm (vec 3:1)` | `57.51` | `7.93` | `-` | `1.231` | 3:1 `VMAD.S16:S8` (`+34.3%` vs `gemv`, `97.5%` of `VMAD.S16` ceiling) |

## TMU Fixed-Function Dead-Ends (`tmu_probe_sm60`, GPU 1, `STACK: 0`)

| Idea | Measured (`NV130`, 56 SMs) | Verdict |
| --- | --- | --- |
| TMU HW `BC4` (4b) & `BC6H` (8b) Dequant | `BC4` `tex2D` (`8192x8192`): `130.9 GB/s` (`261.9 Gelem/s`); `BC6H`: `113.7 GB/s` (`341.2 Gfloat/s`); vs **Q4 `__ldg + no_int_hfma2`**: **`548.0 GB/s` (`1096.0 Gelem/s`)** | **DEAD-END (`4.19x` slower)**: capped by GP100's `4 TMU/SM/cyc` (`297.5 Gtexel/s` ceiling) |
| TMU `tex1D` Linear LUT (`SiLU`) vs SFU | `tex1D_256`: `264.2 Gelem/s` (`3.15e-4` err); `tex1D_1024`: `124.7 Gelem/s`; vs **SFU `rcp.approx`**: **`581.6 Gelem/s` (`1.0e-6` err)** | **DEAD-END (`2.20x` slower, `313x` worse err)**: use SFU `ex2.approx + rcp.approx` |

## Open-Accumulator ILP Probe (`no_dp4a` GEMV, `sm_60`)

| Variant | `4w/blk` VRAM BW | `2w/blk` VRAM BW | Regs / Stack | Verdict |
| --- | --- | --- | --- | --- |
| `1-acc` (baseline) | `435.5 GB/s` | `458.3 GB/s` | `REG <= 32`, `STACK: 0` | Long dependent `VMAD` chain |
| **`2-acc` (`sumi0`, `sumi1`)** | **`494.3 GB/s` (`+13.5%`)** | **`513.6 GB/s` (`+12.1%`)** | **`REG <= 32`, `STACK: 0`** | **SWEET SPOT**: halves `VMAD` dependency chain at `0` spill |
| `4-acc` | `+7.2%` vs `1-acc` | `-3.6%` pure ALU | `REG: 37`, `STACK: 0` | **WORSE**: reg pressure + fold overhead regresses vs `2-acc` |

## cuBLAS FP16 Roofline Sweep (`GPU 0`, `M/K = 1024..12288`)

| Regime | Measured (`CUBLAS_COMPUTE_16F`) | % Roofline | Verdict |
| --- | --- | ---: | --- |
| `N = 8..32` | `1.1-4.9 TF` (`83-156 GB/s`) | `14-26%` | **WEAK**: slower than `F32` (`0.67-0.91x`); prime target for custom `64x32 HFMA2` |
| `N = 48..128` | `3.9-11.2 TF` (`67-156 GB/s`) | `21-59%` | **MODERATE**: `2-3x` below roofline; `MoE (1024x4096)` only `10-33%` |
| `N >= 512` | `13.0-15.5 TF` | `68-81%` | **STRONG**: `2.0-2.2x` faster than `F32` (`6.6-7.0 TF`); keep cuBLAS |

## INT8 MMQ-Tile Mode Sweep (`GPU 0`, `4096x4096`, `no_dp4a` vs `HFMA2`)

| Mode | Regs | `N=8..32` (`NJ=2`) | `N=64` (`NJ=4`) | `N=256` (`NJ=4`) | Note |
| --- | ---: | ---: | ---: | ---: | --- |
| `0:4` pure `VMAD.S8` | `48R` | `1.26-3.00 TF` | `3.51 TF` | `3.67 TF` | Slowest (`-13..-25%`, 32-wide XLU cap) |
| `4:0` pure `VMAD.S16` | `48R` | `1.38-3.46 TF` | `4.41 TF` | `4.60 TF` | Loses to mixed (`-4..-7%`, XLU idle) |
| `2:2` `no_dp4a_gemv` | `48R` | `1.43-3.73 TF` | `4.55 TF` | `4.86 TF` | **Best at `N<=32` & `N=256`** (`-8R`, `-1 PRMT` vs `3:1`) |
| `3:1` `no_dp4a_gemm` | `56R` | `1.42-3.71 TF` | `4.76 TF` | `4.81 TF` | **Best at `N=64` (`NJ=4`)** |
| `HFMA2` (`int8 x int8` unpack) | `40R` | `1.18-2.79 TF` | `3.93 TF` | `4.05 TF` | Loses `-20%` when `Y` is also `int8`; `HFMA2` needs `Y` pre-stored in `half2` |

- **End-of-porting crossover sweep (TODO after L2 kernels land)**: benchmark all candidates per `pp` bucket (`N=1..8`, `N=9..32`, `N=33..256`, `N>=512`) separately from `tg` (BW-bound) to pick exact dispatch thresholds in `nv-chip.cuh`.


## SASS & Occupancy Dead-Ends (`11_fb4d18d` .. `14_19149c4`)
- **`vabsdiff4.s32` (signed) in `no_dp4a_sum4_s8_acc` (DEAD-END, reverted)**: `sm_60` hardware only supports unsigned `VABSDIFF4.U8.U8.ACC`; signed `vabsdiff4.s32.s32.s32.add` is emulated by `ptxas` into **40 instructions + 10 PRMTs** (causing `-0.5%` regression on `4B Q4_K_M`). Keeping `XOR 0x80808080 + vabsdiff4.u32` compiles to **2 native instructions**.
- **`__byte_perm(..., 0xBB99u)` in `no_bf16x2_to_half2_safe` (BUG caught & fixed)**: CUDA `__byte_perm` strips bit 3 (`0x8`) of selectors, disabling sign-extension; inline PTX `asm("prmt.b32 %0, %1, 0, 0xBB99;")` is required for `sm_60`/`sm_61` (verified 65,536/65,536 exact).
- **`fp4_gemm_pair_smem_y_sm60<BN=8>` occupancy**: block size is `128` threads (4 warps) and SMEM is `18 KiB` (`4x sY` + `sYd` for 2 sub-blocks x 8 tokens), capping occupancy at **3 blocks/SM (12 warps)** regardless of registers (`104R -> 86R` has zero occupancy impact because SMEM is the limiter). Kernel only runs for MTP `N=5..8`.
- **Lazy in-place GPU `super4` repack (`14_19149c4`, `15_0451395`)**: eliminates unaligned 36B `block_nvfp4`, 18B `block_q4_0`, 34B `block_q8_0`, and 210B `block_q6_K` loads via aligned superblock loads (0% extra VRAM). Automatically works for `-sm tensor` (`ggml-backend-meta` `set_tensor_2d`), `-sm layer`, and pinned loading -> `+12.7%` TG on `27B NVFP4`, `+15.2%` on `27B Q4_0`, `+11.6%` on `27B Q6_K`, `+21.3%` on `9B Q8_0`.
- **Load-time inplace `BF16 -> F16` weight conversion (`18_acf1657`, `NV130`/`NV168` only)**: converts `>=2D` contiguous BF16 weights to IEEE FP16 once at load (`no_bf16_convert_inplace`, clamping `|w| > 65280` to `+-65280`, flushing `< 2^-14` to `+-0.0`), while **all activations remain FP32**. LLM weights typically lie in `[-10, 10]` and gain 10-bit vs 7-bit mantissa precision (`4B BF16` PPL `8.1472 -> 8.1519`, `+0.058%` vs `+/- 0.238` SE). Strictly disabled on `NV134` (`sm_61` 1:64 FP16); skips 1D weights and `moe_cache.*`; fails fast on heterogeneous meta-buffers. Disable via `NV_OPT_BF16=0` or protect `output.weight`/`token_embd.weight` via `GGML_CUDA_NOBF16_SKIP_OUTPUT=1` if any exotic model has outlier weights `> 65280`.
- **`GGML_CUDA_AR_WIRE=fp8|q8` lowbit P2P AllReduce (DEAD-END, reverted)**: strided 4B writes across 36B blocks (`float d + uint32_t qs[8]`) over PCIe Gen3 x8 regressed `2xP100 27B NVFP4 -sm tensor` by `-42%` PP (`310 -> 180 t/s`) and `-9%` TG (`40.2 -> 36.4 t/s`) vs default coalesced 8B `uint2` `FP16` wire.
- **`k_set_rows_f8_vec4` (DEAD-END, reverted)**: `0%` measurable end-to-end gain on `Qwen3.5-4B Q4_K_M -ctk fp8 -ctv fp8` (`pp4k 957.7 -> 952.2`, thermal noise) because upstream `k_set_rows` already calls our fast SASS `no_fp8_fp32_to_e4m3` and `SET_ROWS` is `< 0.2%` of total runtime.

## Post-`22_2a3f323` Pipeline Audit, Wins & Dead-Ends (`Qwen3.8-27B-NVFP4` & `Qwen4-35B-A3B-UD-Q4_K_M`)

- **Flat `im2col_kernel_flat` for small `IC*KH*KW < 32` (`im2col.cu`, KEPT)**: `ple_conv1d` (`KW=4, IC=1`) previously launched `4,194,304` blocks x `4` threads/block (`28/32` dead warp lanes), taking `12.64 ms` (`2.6%` of `Qwen4 PP512`). Flattening to `256`-thread coalesced blocks cut kernel time `6.65x` (`12.64 -> 1.90 ms`, `REG: 40`, `STACK: 0`, `LOCAL: 0`, `test-backend-ops IM2COL` PASS on `NV130`/`NV168`/`NV134`), yielding ABBA `+2.34%` `pp512` (`1079.0 -> 1104.2 t/s`) and `+2.27%` `pp1024` (`1058.3 -> 1082.3 t/s`) on `2xP100 Qwen4-35B-A3B -sm tensor`.
- **Local `cpy_nb=16` (`LDG.128`/`LDS.128`) in `flash_attn_tile_hfma2` on `NV130` (`fattn-tile.cuh`, KEPT)**: `common.cuh:449` clamped `NV130` to `8B`, forcing `32b` F8 KV loads, disabling `eo_f8`, halving `LDS` width, and doubling `H2F` adds. Overriding `fattn_tile_hfma2_cpy_nb() = 16` on `NV130` passed `4466/4466` `FLASH_ATTN_EXT` tests, eliminated existing `STACK:40..96` spills on `sm_60`, fixed long-prompt `F8_E4M3 KV` greedy drift (now bit-exact with `F16 KV`), and improved `2xP100 27B NVFP4 pp512 @ d16384` by `+1.62%` on `F8_E4M3 KV` (`266.3 -> 270.7 t/s`) and `+1.63%` on `F16 KV` (`265.7 -> 270.0 t/s`).
- **Aligned `uint2` (`LDG.64`) in `vec_dot_q6_K_q8_1_padded` (`vecdotq.cuh`, KEPT)**: upgrades aligned `super_q6_K_x4` `ql`/`qh` loads from `4x 32b` to `2x 64b` at `+0` regs and `STACK: 0`, contributing `+0.6%` on `Qwen4-35B-A3B tg64` (`65.81 -> 66.20 t/s`).
- **Universal fused `RMSNorm + Mul + Q8_1` into `ctx.q8_1_cache` (`nv130-norm-fp4.cu`, `fusion.cu`, `ggml-cuda.cu`, KEPT)**: fuses `RMS_NORM + MUL` with vectorized `float4` 8-lane warp-shuffle `block_q8_1` quantization directly into `ctx.q8_1_cache` (both `mul_ne1=1` broadcast and grouped `hc` `mul_ne1=4` + contiguous `RESHAPE` consumers, `block_size=1024` matching `norm.cu` reduction order -> exact `PPL 2.5398 -> 2.5398` on `4B Q4_0 -b 1 -ub 1`, `REG: 32` on `sm_60`/`sm_61` and `64` on `sm_75`, `STACK: 0`). Disable via `NV_OPT_NORM_Q8=0`.
- **Universal fused `GLU(SwiGLU) / UNARY+MUL(SiLU/Sigmoid) / UNARY(SiLU) + Q8_1`, `DSV4_HC_PRE + Q8_1`, `SCALE(+VIEW)+SiLU+Q8_1`, `UNARY+MUL+fp4_pack`, and `ADD+RMSNorm+Mul+(fp4_pack|Q8_1)` (`nv130-norm-fp4.cu`, `fusion.cu`, `ggml-cuda.cu`, KEPT)**:
  - All kernels compile with `REG: 21-32` (`sm_60`/`sm_61`), `25-60` (`sm_75`), `STACK: 0`, `LOCAL: 0`.
  - All RMSNorm paths use `block_size=1024` matching upstream `norm.cu` reduction order: `4B Q4_0` PPL `-b 1 -ub 1` exact `2.5398 -> 2.5398`, `Qwen4-35B-A3B` PPL exact `2.7316 -> 2.7316`, `27B NVFP4` PPL `2.6583 -> 2.6589` (`+/- 0.193` SE).
  - Launch reductions per decode token: `Qwen4-35B-A3B` `quantize_q8_1` `403 -> 51` (`-87.3%`) + `scale_f32` `93 -> 13` (`-86.0%`); `27B NVFP4` `fp4_pack_y_eo_sm60` `178 -> 64` (`-64.0%`, expanding lookahead to 48 nodes + `act_fp4_pack_f32`) + `k_bin_bcast` `176 -> 58` (`-67.0%`, `add_rms_norm_mul_pack_f32` firing `118/tok`).
  - Combined ABBA vs `22_2a3f323` (all kept optimizations active together):
    - `2xP100 Qwen4-35B-A3B -sm tensor`: `tg128` `66.58 -> 71.34 t/s` (**`+7.15%`**), `pp512` `1076.8 -> 1103.4 t/s` (`+2.47%`).
    - `2xP100 Qwen3.8-27B-NVFP4 -sm tensor`: `tg128` `40.49 -> 41.69 t/s` (**`+2.96%`**), `pp512 @ d16384` `+1.62..1.63%`.
    - `1xP100 (NV130) Qwen3.5-4B Q4_0`: `tg128` `100.87 -> 104.32 t/s` (**`+3.42%`**).
    - `NV134 (P104-100) Qwen3.5-4B Q4_0`: `tg128` `61.68 -> 63.01 t/s` (**`+2.16%`**).
    - `NV168 (GTX 1650S) Qwen3.5-4B Q4_0`: `tg128` `53.18 -> 53.53 t/s` (**`+0.66%`**).
  - Runtime kill-switches: `NV_OPT_NORM_Q8=0`, `NV_OPT_ACT_Q8=0`, `NV_OPT_ACT_FP4=0`, `NV_OPT_ADD_NORM=0`.
- **`q8_0_row_mmvq_sm60` 1-CTA-per-row Q8_0 GEMV for small-M, large-K (`nv130-norm-fp4.cu`, `mmvq.cu`, KEPT)**: `hc_down_inject` (`M=260, K=8192`) in upstream `mmvq.cu` launched only `65` CTAs (`4` rows/CTA -> ~1.16 CTAs/SM) and hit `10.19 us` (`220 GB/s`). Assigning 1 CTA (4 warps cooperating along K, `REG: 56, STACK: 0, SHARED: 16B`) per row reading `super_q8_0_x4` (`uint2` `LDG.64`) x `block_q8_1` (`9 KB`, fits in 24 KB Tex/L1 vs `32 KB` F32 `y` spilling L1) cut microbench time `10.19 -> 7.68 us` (`295 GB/s`, `+32%`; HFMA2 `7.84 us` vs VMAD `7.68 us`), yielding isolated ABBA `+0.45%` on `2xP100 Qwen4-35B-A3B UD-Q4_K_M tg128` (`71.30 -> 71.62 t/s`). Disable via `NV_OPT_Q8_ROW=0`.
- **Unlock `super_q6_K_x4` (`uint2` `LDG.64`) for `K % 512 == 0` with even `M` (`nv-pad.cuh`, `mmvq.cu`, `nv130-q-hfma2.cu`, KEPT)**: previously `nv_is_super4_eligible` required `K % 1024 == 0` for `Q6_K`, leaving `Qwen4` MoE `ffn_down_exps` and `ffn_down_shexp` (`K=512, M=2048`) on unaligned 2-byte `get_int_b2` loads. Relaxing `Q6_K` eligibility to `K % 512 == 0 && (M & 1) == 0` (2 superblocks/row -> 4 superblocks per row-pair = 1 `super_q6_K_x4`, flat block indexing `row * n_sb + sb` in `nv130-q-hfma2.cu` with zero integer division) passed `test-backend-ops -o MUL_MAT_ID` (`2/2` PASS) and `UD-Q6_K_XL` PPL (`2.7467 -> 2.7267`), improving `2xP100 Qwen4-35B-A3B UD-Q6_K_XL` `pp512` `979.6 -> 992.4 t/s` (`+1.31%` incremental; `+3.4%..+14.6%` vs `22_2a3f323`) and `tg128` `70.36 -> 70.58 t/s` (`+6.9..+9.3%` vs `22_2a3f323`).
- **`Q6_K` `HFMA2 + LDG.128` MoE `N=1` microbench note (`ffn_down_exps` `M=2048, K=512 x 8` experts)**: pure `LDG.128` 8-expert scatter bandwidth ceiling on `NV130` is `15.32 us` (`449 GB/s`); an `HFMA2 + LDG.128` probe on 16B-aligned `224B` blocks reached `20.32 us` (`339 GB/s`, `REG: 46, STACK: 0`) vs `mmvq.cu` `25.41 us` (`271 GB/s`, `REG: 94`).
- **`q6k_gemv_n1_hfma2_sm60<2, HAS_GATE>` native `N=1` `HFMA2` `Q6_K` GEMV + fused GLU (`nv130-q-hfma2.cu`, `nv-chip.cuh`, KEPT)**: `64` threads/CTA (`2` warps, `2` rows/warp, `0` SMEM, `0` `__syncthreads()`), reads in-place `super_q6_K_x4` (`uint2` `LDG.64`) and FP32 `src1` (`float4` `LDG.128`, skipping `Q8_1` quant) with bit-shifted FP16 subnormal unpack + `HFMA2` dot, fusing `gate+up+GLU` inside GP100's `64R` cliff (`REG: 48` unfused `65.6%` occ, `REG: 64` fused GLU `50.0%` occ, `STACK: 0`, `LOCAL: 0`). Gates: `MUL_MAT_ID` `1099/1099` PASS, `MUL_MAT q6_K n=1` `3/3` PASS, `UD-Q6_K_XL` PPL `3.7210 -> 3.7317` (`+0.02 sigma`, `-1.27%` wall time). ABBA on `2xP100 Qwen4-35B-A3B UD-Q6_K_XL`: `pp512` `995.27 -> 995.26` (`0.00%`), `tg128` `70.28 -> 70.95 t/s` (`+0.95%`, standalone `-p 0` `70.88 -> 71.59 t/s`, `+1.00%`, matching `UD-Q4_K_M` `71.62 t/s`). Disable via `NV_OPT_Q6_HFMA2=0`.
- **Pack A: `q8_1_cache` survival across AllReduce + `dsv4_hc_pre_fused_q8_1` `i+64` lookahead + fused MoE `shexp_tail_f32` (`ggml-cuda.cu`, `nv130-norm-fp4.cu`, `nv130-norm-fp4.cuh`, `fusion.cu`, `ggml-backend-meta.cpp`, KEPT)**:
  - Raised `dsv4_hc_pre_fused_q8_1` lookahead `i+16 -> i+64` (eliminates `10` QSA `quantize_q8_1`/tok); added atomic per-device write epoch + per-tensor invalidation in async/AllReduce/set/cpy/memset paths so `q8_1_cache` survives intra-step AllReduce splits (`NV_OPT_Q8_CACHE_KEEP=0` disables; eliminates `40` `ffn_up_shexp` `quantize_q8_1`/tok); fused `SIGMOID(scalar) * shexp + moe_out` (`shexp_tail_f32`, `REG: 17-20, STACK: 0, SHARED: 0`, IEEE `__fadd_rn`/`__fmul_rn`, `NV_OPT_SHEXP_TAIL=0` disables; eliminates `80` launches/tok across Qwen4 & Qwen3.x).
  - Gates: `ADD`/`MUL`/`SIGMOID`/`MUL_MAT_ID` PASS, `Qwen4 UD-Q4_K_M` PPL `-b 1 -ub 1` **100% bit-exact `3.6781 -> 3.6781`** (`-3.03%` wall time), long-prompt greedy bit-exact.
  - Warm ABBA on `2xP100`: `Qwen4 UD-Q4_K_M` `pp512 1103.85 -> 1108.62` (`+0.43%`), `tg128 71.76 -> 73.76 t/s` (**`+2.79%`, `+2.00 t/s`**); `Qwen4 UD-Q6_K_XL` `pp512 994.51 -> 998.51` (`+0.40%`), `tg128 71.32 -> 73.28 t/s` (**`+2.75%`, `+1.96 t/s`**).
- **Pack B: `NV130` `N=1` `float2` `gated_delta_net_n1_f2_sm60` + inline `beta/alpha` gate fusion (`gated_delta_net.cu`, `gated_delta_net.cuh`, `fusion.cu`, `ggml-cuda.cu`, `ggml-backend-meta.cpp`, KEPT)**:
  - Dedicated `NV130` `N=1` `S_v=128` `KDA=false !keep_rs !replay` kernel (`cols_per_warp=2`, `lanes_per_col=16`, `4x float2` `LDG.E.64/STG.E.64` = `128B/col`, dropped `q_reg[]` streaming `__ldg(q2)`, `NUM_WARPS=2`, `REG: 40` unfused `75%` occ / `REG: 48` fused `65.6%` occ vs upstream `84R` `37.5%`, `STACK: 0, SHARED: 0, LOCAL: 0`).
  - Chains with in-place state cache fusion to inline `SIGMOID(beta)` + `expf(softplus(alpha+dt)*a)` right into the GDN prologue (handles both `Qwen4` combined `ssm_beta_alpha` and `Qwen3.8-27B`/`Qwen3.5` intervening `ssm_beta` `MUL_MAT`): eliminates `90` launches/tok on `Qwen4` (`30L x 3`) and `144` launches/tok on `27B` (`48L x 3`). Disable via `NV_OPT_GDN=0`.
  - Gates: `GATED_DELTA_NET` `94/94` PASS; `27B NVFP4` greedy `64/64` **100% BIT-EXACT**, PPL `4.3270 -> 4.3285` (`-2.98%` time); `Qwen4 UD-Q4_K_M` PPL `3.6781 -> 3.6302` (`-3.81%` time).
  - Warm ABBA on `2xP100`: `Qwen3.8-27B-NVFP4` `pp512 310.38 -> 311.19` (`+0.26%`), `tg128 41.48 -> 42.72 t/s` (**`+2.99%`, `+1.24 t/s`**, standalone `42.94 t/s`); `Qwen4 UD-Q4_K_M` `pp512 1105.41 -> 1105.64` (`+0.02%`), `tg128 73.68 -> 75.83 t/s` (**`+2.92%`, `+2.15 t/s`**, standalone `76.01 t/s`).
- **Pack C: Fat HC Pipeline Fusion -- Phase 1A (`hc_post + RMSNorm + Mul + Q8_1`) + Phase 1B (`w_up Q8_0 + hc_pre + Q8_1`) (`nv130-norm-fp4.cu`, `nv130-norm-fp4.cuh`, `fusion.cu`, `ggml-cuda.cu`, `ggml-backend-meta.cpp`, KEPT)**:
  - Phase 1A (`dsv4_hc_post_rms_norm_mul_q8_1_f32`, `REG: 32-40, STACK: 0`): fuses `[SCALE ->] [SIGMOID -> SCALE ->] DSV4_HC_POST + RMS_NORM + MUL + Q8_1` for both `N=1` and `N>1` (`80/tok` per GPU).
  - Phase 1B (`q8_0_hc_up_pre_q8_1`, `REG: 48-56, STACK: 0, SHARED: 128B`): fuses `w_up` (`super_q8_0_x4`, `K=256, N=1`) + `DSV4_HC_PRE(gated, hc=4) + Q8_1` using `64` CTAs x `16` warps (`128B` coalesced `LDG.64`, reusing `lo` from `ctx.q8_1_cache`, INT32 intra-block reduction; `80/tok` per GPU). Total `-160` launches/tok/GPU; disable via `NV_OPT_HC_FUSE=0`.
  - Gates: `RMS_NORM`/`MUL`/`MUL_MAT q8_0`/`DSV4_HC_POST`/`DSV4_HC_PRE` 100% PASS; `Qwen4 UD-Q4_K_M` N=1 PPL `3.7446 (NV_OPT=0) -> 3.7092 (HC=0) -> 3.6806 (HC=1)`; greedy coherent & matching prefix.
  - Warm ABBA on `2xP100`: `Qwen4 UD-Q4_K_M` `pp512 1107.27 -> 1157.91` (**`+4.57%`**), `tg128 75.59 -> 78.12 t/s` (**`+3.35%`**, `+17.6%` vs `22_2a3f323`); `Qwen4 UD-Q6_K_XL` `pp512 997.49 -> 1037.49` (**`+4.01%`**), `tg128 75.38 -> 78.15 t/s` (**`+3.66%`**, `+18.4%` vs `22_2a3f323`, beating `UD-Q4_K_M`!).
- **Fix `DFlash2` / `DSpark` on `-sm tensor` + eliminate `200 MiB` (`84.6 ms/step`) `layer_inp_dev` bounce (`src/models/dflash.cpp`, `common/speculative.cpp`, KEPT)**:
  - Root cause 1 (abort): block drafts share the target's `Meta` LM head (`SPLIT_AXIS_1` -> `SPLIT_AXIS_0` logits), crashing downstream `ggml_top_k` (`meta.cpp:587`) and strided `DSpark` views (`meta.cpp:1861`). Fixed by gathering logits onto draft backend 0 via `ggml_dup` in `dflash.cpp:565` and forcing `LLAMA_SPLIT_MODE_NONE` for tiny block drafts in `common/speculative.cpp`.
  - Root cause 2 (`2.7x` slowdown, `19.1 t/s`): `layer_inp_dev` (`200 MiB` on `Meta`) lacked `USAGE_WEIGHTS`, so `ggml_get_rows(layer_inp_src)` ran on `CUDA0`, copying all `200 MiB` `GPU0 -> CPU -> GPU0` every step (`84.6 ms/step` in `nsys`). Pinning `ggml_get_rows` in `dflash.cpp:232` to `layer_inp_src`'s backend (`Meta`) transfers only `~100-400 KB`.
  - Live `2xP100` `-sm tensor` `Qwen3.8-27B-NVFP4-QAD` coding prompt (`-n 512`): `NO_DRAFT` `42.46 t/s` -> `MTP_3` `46.99 t/s` (`+10.7%`, acc `2.28`) -> **`DFlash2 Q8_0 n_max=3` `49.59-51.0 t/s`** (`+16.8..+20.1%`, acc `2.69-2.75`, `10.5 ms` draft + `43.7 ms` verify@b4); `n_max=5/7` drops to `32.7-36.9 t/s` because `P100` `NVFP4` verify scales `23.5 ms (b1) -> 43.7 ms (b4) -> 66.0 ms (b6) -> 73.9 ms (b8)`. `DSpark Q8_0 n_max=7`: `28.02 t/s` (acc `2.48`).
  - Also verified `Qwen4-35B-A3B UD-Q4_K_M` on `NV134` (`P104-100 8GB`) + `i9-14900K` P-cores (`-ot "\.ffn_.*_exps\.=CPU"`): fits cleanly in `8 GB` VRAM at `tg128 = 28.88 t/s`, `pp512 = 42.01 t/s` concurrently with `2xP100`.
- **Audit notes (`vecdotq.cuh` `Q4_K`/`Q5_K` and `allreduce.cu` + residual `ADD`)**:
  - `vec_dot_q4_K_q8_1` / `vec_dot_q5_K_q8_1` load `q4[0]` and `q4[4]` 16B apart across 4 contiguous threads (already 100% coalesced 128B warp loads; cannot merge into `uint2`).
  - `ggml_cuda_allreduce` runs outside `cgraph` in `ggml-backend-meta`, so `ar_p2p_add_f16_to_f32` cannot see downstream residual `ADD`; instead, fusing `ADD + RMSNorm + Mul + pack` directly inside `cgraph` removes the same 118 residual `k_bin_bcast` launches/tok on `27B NVFP4`.
- **`flash_attn_tile_hfma2` `DKQ=256` `occupancy=3` + `nbatch_fa=32` SMEM reduction (`fattn-tile.cuh`, DEAD-END, reverted)**: shrinking `ncols=24` SMEM from `24.5 KB -> 18.4 KB` and forcing `occupancy=3` (`96R` cap) on `ncols=6/8/12/24` caused `STACK: 8..64` spills on `sm_60` and dropped `2xP100 27B NVFP4 pp512 @ d16384 (F8 KV)` gain from `+1.62%` down to `+0.99%` (`tg64 @ d16384` flat `38.86 -> 38.92`). Note: `flash_attn_tile_hfma2` already groups all GQA Q-heads (`ncols2=6` on 27B, `ncols2=8` on Qwen4) inside a single CTA sharing KV in SMEM.
- **`fp4_gemm_smem_y_sm60<BN=8>` half-SMEM (`18 -> 10 KB`) sub-block staging for MTP `N=5..8` (`nv130-fp4.cu`, DEAD-END, reverted)**: compiled cleanly at `REG: 81-83 / 119, STACK: 0, SHARED: 10240` (lifting occupancy from `3 -> 5/4 CTAs/SM`), but doubling `__syncthreads()` barriers (`2 -> 4` per K-step) regressed `2xP100 27B NVFP4` `pp6` `99.36 -> 97.72 t/s` (`-1.65%`) and left `pp8` flat (`120.28 -> 120.05 t/s`).
- **Hyper-Q parallel CUDA streams (`GGML_CUDA_GRAPH_OPT=1` without CUDA Graphs, `fan_out=2..3`, `ggml-cuda.cu`, DEAD-END, reverted)**: on `1xP100 4B Q4_0 tg128`, forking `attn_norm`/`ffn_norm` across concurrent streams regressed `103.92 -> 103.19 t/s` (`-0.71%`) because `cudaEventRecord`/`WaitEvent` overhead + losing `q8_1_cache` (`curr_stream_no != 0`) + HBM2 bank contention outweigh overlap when single-token MMVQ already saturates HBM2. On `2xP100 Qwen4 -sm tensor`, `AllReduce` graph splits already separate `routed` and `shared` experts into distinct subgraphs (`0` concurrent forks triggered).
- **`fp4_gemv_hfma2_sm60` memory & tiling experiments on `NV130` (`nv130-fp4.cu`, 3 DEAD-ENDS, all reverted)**:
  - **Cooperative SMEM `y` staging (`2.25 KB/CTA`, `__syncthreads()` per superblock)**: `REG: 59-61, STACK: 0`, greedy exact, but regressed `2xP100 27B NVFP4 tg128` `40.48 -> 39.77 t/s` (`-1.74%`) because cross-warp barriers destroy independent warp HBM2 latency hiding while `y` (`11.5-19.6 KB`) already fits in 24 KB Tex/L1.
  - **L1/Tex bypass on streaming weights (`__ldcg` -> `LDG.E.CG`) while pinning `y` in L1 (`__ldg` -> `LDG.E.CI`)**: `REG: 60-64, STACK: 0`, regressed `2xP100 27B NVFP4 tg128` `40.52 -> 39.85 t/s` (`-1.65%`) because GP100's Texture/L1 path (`LDG.E.CI`) also handles fast 32B-sectored coalescing and adjacent-lane `sup->d` scale broadcasts.
  - **`ROWS_PER_WARP = 2` for `M <= 6144` (`grid 192->384, 320->640`)**: `REG: 55, STACK: 0` (same `<= 64R` 50% occupancy tier), regressed `2xP100 27B NVFP4 tg128` `40.52 -> 38.93 t/s` (`-3.92%`) because halving 4-row register reuse of `y` doubles L1 load traffic and `ptxas` still serialized the two row `LDG.128` loads.
- **`q_hfma2_tiled_mmid_sm60` `__launch_bounds__(128, 8)` (`73R -> 64R`) (DEAD-END, reverted)**: compiled cleanly at `REG: 64, STACK: 0` (50% occupancy vs 37.5%), but regressed `2xP100 Qwen4-35B-A3B` by `-1.9%` `pp512` (`1104.2 -> 1083.4 t/s`) and `-2.05%` `pp1024` (`1082.3 -> 1060.1 t/s`) because `ptxas` broke inner-loop ILP/rematerialization on an already compute-bound HFMA2 kernel.
- **Enabling CUDA Graphs on `NV130` (`sm_60`) (DEAD-END, reverted)**: bypassing `cc < GGML_CUDA_CC_VOLTA` (`ggml-cuda.cu:3801`) activated `5022` `cudaGraphLaunch` calls (`-81.6%` direct launches), but regressed TG universally due to lack of Volta+ hardware graph launch: `-1.22%` on `1xP100 Qwen3.5-4B Q4_0` (`101.08 -> 99.85 t/s`), `-1.38%` on `2xP100 27B NVFP4 -sm tensor` (`40.56 -> 40.00 t/s`), and `-3.15%` on `2xP100 Qwen4-35B-A3B -sm tensor` (`66.88 -> 64.77 t/s`, 324 subgraphs between AllReduces).
- **Note on `bins/NN_<hash7>/` snapshots**: `RUNPATH` points to `build-exp/bin`, so A/B runs against old snapshots MUST set `LD_LIBRARY_PATH=./bins/NN_<hash7>`.
- **Enabling MMVQ `gate+up+GLU` fusion on `NV130` (`fusion.cu:170`, DEAD-END, reverted)**: bypassing upstream `cc < GGML_CUDA_CC_VOLTA` (PR #16715) regressed TG across both dense and MoE models (`1xP100 4B Q4_0`: `101.33 -> 97.61 t/s`, `-3.67%`; `2xP100 Qwen4-35B-A3B`: `66.82 -> 65.68 t/s` MoE-only `-1.7%`, `65.13 t/s` all `-2.5%`). Fused `mul_mat_vec_q` jumps to `110-134R` (`+3 KB` SMEM), halving GP100 occupancy to `12.5%` (8 warps/SM) and hurting HBM2 latency hiding more than launch savings.
- **MMVQ `rpb=1` for small-M (`M<=512`) and `rpb=2` for `small_k` `Q5_K`/`Q6_K` (`mmvq.cu`, DEAD-END, reverted)**: despite lowering regs (`80->45R` / `94->47R` / `79->69R`, `STACK: 0`) and increasing wave count on `hc_down_inject` (`M=260`) and `shexp` (`M=512`), losing 4-row activation (`y`) reuse in registers cancelled the occupancy gain (`Qwen4 tg128`: `66.88 -> 66.50 t/s`, `-0.5%`; `27B NVFP4 tg128`: `40.44 -> 40.52`, noise).
- **Root cause of `Qwen4-35B-A3B` (`~66.8 t/s`) vs `Qwen3.6-35B-A3B` (`~91 t/s`) TG gap**: single-token `nsys` audit (`15.55 ms/tok`, `2,495` launches/tok) shows `~3.5 ms/tok` is architectural Hyper-Connections overhead (`81` HC blocks: `hc_down_inject`, `hc_up`, `hc_pre/post`, `rms_norm`, `scale`, `quantize_q8_1`), `2.15 ms` (`13.8%`) is GPU idle bubble across 2,495 launches + 80 PCIe AllReduces, and `0.82 ms` (`5.3%`) is `363` tiny `quantize_q8_1` launches/tok. Remaining real TG headroom on `Qwen4` requires **fusing HC / `RMSNorm + quantize_q8_1`** (eliminating tiny `blk=2..32` launches without inflating MMVQ register counts).
