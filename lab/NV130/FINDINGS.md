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
- **Small-batch `NVFP4` `fp4_gemm_pair_h2_sm60` (`BN=2..8`) + `gated_delta_net_small_n_f2_sm60` (`n_tokens=1..8`, `REPLAY=1`) (`nv130-fp4.cu`, `gated_delta_net.cu`, `gated_delta_net.cuh`, `fusion.cu`, KEPT)**:
  - `nsys` on `2xP100 27B NVFP4` `b=4` (`40.09 ms`) vs `b=1` (`23.85 ms`) showed `fp4_gemm_smem_y_sm60` (`22.59 ms`, `72-80R`) and unfused `n_tokens=4` GDN (`1.30 ms`, `99R` + `192` gate launches/step) dominated the gap.
  - Added `fp4_gemm_pair_h2_sm60` (`256` thr, paired-row SMEM `y` reuse = `2x` fewer `LDS.128`, `half2 sYd` + `__hfma2(__hmul2(t, dw), dy, acc)` zero-overflow scale-acc, 1-pair W prefetch, exact `BN={2,3,4,5,6,8}`) and `gated_delta_net_small_n_f2_sm60` (`R=63-64, SHARED: 0`, keeps `s_shard[4]` in registers across `REPLAY=1` + all `n_tokens<=8`, `-192` launches/step, `NV130`/`NV134`). Cut `b=4` step `40.09 -> 36.24 ms` (`-3.85 ms`).
  - Gates: `cuobjdump` `100%` `STACK: 0 LOCAL: 0` across `sm_60`/`61`/`75`; `test-backend-ops` `GATED_DELTA_NET 94/94`, `MUL_MAT mxfp4 92/92`, `nvfp4 19/19` PASS; greedy `--temp 0` 100% char-exact (`626/626`, `1092/1092` on `NO_DRAFT` & `MTP_3`); `theia` audit fixes applied (`concurrent_events` guard, `n_seqs > 1` replay overlap span, `t*dw` before `*dy`, `gates == nullptr` assert).
  - ABBA (`2xP100 27B NVFP4`, `24_1fa1d6a -> build-exp`): `pp2 66.7 -> 73.3 (+9.8%)`, `pp3 80.4 -> 93.5 (+16.3%)`, `pp4 101.4 -> 111.0 (+9.4%)`, `pp5 87.2 -> 119.4 (+36.9%)`, `pp6 99.8 -> 128.8 (+29.0%)`, `pp8 121.6 -> 144.6 (+18.9%)`, `pp512`/`tg128` flat; live `MTP_2` (new optimal!) CODE `53.9 -> 59.8 (+11.0%)`, CHAT `48.7 -> 57.1 (+17.3%)`; `MTP_3` CODE `54.5 -> 58.3 (+7.1%)`, CHAT `50.5 -> 55.6 (+10.1%)`; `MTP_4` CODE `42.7 -> 53.3 (+24.8%)`.
  - Dead-ends verified during profiling: 0-SMEM `__ldg` `y` streaming at `BN=4` hit GP100's 140 GB/s Tex/L1 cap (`2.4x` slower than Coop SMEM); `GGML_Q_HFMA2_MIN_N=2` regressed `pp2..pp8` (`-1.5..-6.5%`).
- **Whole-Step 2-GPU CUDA Graph (`ggml-backend-meta.cpp` + `ggml-cuda.cu`) & Single-Kernel `membar.sys` P2P AllReduce (`allreduce.cu`) (DEAD-END, reverted)**:
  - Achieved 100% whole-step capture/replay across all `81-129` subgraphs (`1630` CUDA nodes on `Qwen4`, `1288` on `27B`, `253/253` replays, `0` errors, `STACK: 0`, coherent greedy output), including 8-chunk interleaved launch and a 1-block `p2p_seq` double-buffered P2P FP16 AllReduce (`REG: 24, STACK: 0`, zero cross-GPU events).
  - Why DEAD-END (`nsys` + microbench): on `i9-14900K` (`5.5 GHz` P-cores), eager host `cudaLaunchKernel` takes only `5.23 ms/step`, 100% overlapped behind `13.28 ms` GPU compute (zero CPU launch starvation!). Meanwhile Pascal (`sm_60`) lacks Volta+ hardware graph launch, so software-emulated replay on diverse kernels + `22` D2D memcpys adds `+0.36 ms/tok` on `Qwen4` and `+0.20 ms/tok` on `27B`. Single-kernel `membar.sys` P2P AR (`8.94 us` @ `ne=2048`, `10.38 us` @ `ne=5120`) is also `0.7-0.9 us/AR` slower than existing 2-kernel hardware-event P2P AR (`8.29 us` / `9.50 us`).
  - ABBA (`2xP100`, `24_1fa1d6a -> 1kAR / 1kAR+MetaGraph`): `Qwen4 Q5` `tg128 76.66 -> 76.76 / 74.29 (-3.1%)`, `MTP_2 80.1 -> 77.5 / 75.0 (-6.4%)`; `Qwen4 Q4_K_XL` `tg128 77.13 -> 76.80 / 74.38 (-3.6%)`, `MTP_2 83.6 -> 82.1 / 79.2 (-5.2%)`; `27B NVFP4` `tg128 42.60 -> 42.43 / 42.18 (-1.0%)`, `d=16k 40.55 -> 40.26 / 39.84 (-1.8%)`.
  - Key takeaway: remaining `Qwen4` decode headroom is GPU-side kernel count / DRAM traffic / D2D copies, NOT host CPU launch latency.
- **`Q8_0` KV `ncols2 > 1` GQA head-sharing (`fattn-vec.cuh`, `nv-chip.cuh`, KEPT on `NV130`/`NV168`)**:
  - Added `vec_dot_fattn_vec_KQ_q8_0_multi`, `ncols2 in {8, 6, 4, 2}`, compile-time constant `j` in `sinks`/`dst_meta` (eliminating `40B*ncols` / `24B*ncols` local stack spills), and SM-occupancy threshold `nv_thresh::fa_q8_gqa_min_blk_per_sm = 3` (`K->ne[2]*Q->ne[3]*(K->ne[1]/D) >= 3*nsm`, avoiding `-11.5%` small-grid regression at `d=0`).
  - Gates: `cuobjdump` `30/30` `flash_attn_ext_vec_hfma2` kernels `STACK: 0 LOCAL: 0` on `sm_60`/`sm_75`; `test-backend-ops FLASH_ATTN_EXT` `4466/4466` PASS on `NV130`/`NV134`/`NV168`; greedy `--temp 0` 100% exact match (`NV_OPT_FA=0` vs `1`, short & long).
  - Benchmarks (`2xP100 Qwen3.8-27B-NVFP4`, `-ctk q8_0 -ctv q8_0`, `23_05b130e -> build-exp`): `d=0` `41.92 -> 41.77` (flat), `d=16k` `35.80 -> 35.55` (flat), `d=32k` `31.23 -> 34.33` (**`+9.9%`**), `d=64k` `24.85 -> 31.05 t/s` (**`+25.0%`**). Excluded on `NV134` (`D=256 ncols2=4` hit `REG=255` on 15 SMs and regressed `d=16k`).
- **`q_hfma2_tiled_sm60` & `q_hfma2_tiled_mmid_sm60` GMEM->SMEM pre-scale + 8-block `HFMA2` accumulation + L2 occupancy cap (`nv130-q-hfma2.cu`, KEPT, net -29 lines)**:
  - Pre-dequantizes `Q8_0`/`Q4_0`/`Q4_K`/`Q5_K`/`Q6_K` weights to exact FP16 on GMEM->SMEM load via 1024-bias unpack + `HMUL2`/`HFMA2`, drops `y_ds`/`sWdm`/`sYds`/`sum_y`, accumulates pure `HFMA2` across 8 `b32` blocks (`256` K-elems) before FP32 flush, and caps `mmid` to `4` CTAs/SM via dynamic SMEM so concurrent active experts fit GP100's 4MB L2 (without cap, `8` CTAs/SM thrashed L2 on `Q6_K`: `4.50 -> 1.77 ms`).
  - Gates: `cuobjdump` `89/89` touched kernels `STACK: 0 LOCAL: 0` (`Q6_K BN=16` `80->64/72R`, `BN=32` `111->80-88R`); `test-backend-ops` `MUL_MAT`+`MUL_MAT_ID` `1099/1099` PASS on `NV130`; greedy `--temp 0` coherent (`UD-Q6_K_XL` long 100% char-identical).
  - Micro (`NV130` P100): `MUL_MAT_ID Q6_K` `n=128` `+55.8%` (`2762 -> 1773 us`, `2.12 TFLOPS`), `n=512` `+9.0%`; `Q4_K` `+8.1..13.5%`; dense `Q4_K` `+9.4..16.1%` (`6.41 TFLOPS`).
  - End-to-end ABBA (`2xP100`, `f8_e4m3` KV, `d=0`): `Qwen4 UD-Q5_K_XL` `pp512` `1057.6 -> 1118.8` (**`+5.8%`** P0 / `944.1 -> 991.1`, **`+5.1%`** steady), `pp1024` `1027.3 -> 1082.3` (**`+5.4%`**); `Qwen4 UD-Q6_K_XL` `pp512` `926.3 -> 969.8` (**`+4.7%`**), `pp1024` `903.0 -> 938.6` (**`+3.9%`**), `tg128` `+0.6%`.
- **`fp4_gemm_hfma2_64x32/64x64` drop redundant `8 HMUL2` (`nv130-fp4.cu`, DEAD-END, reverted)**: clamping `fp4_safe_ws_f16` to `[1/4096, 1/128]` passed `cuobjdump STACK: 0` and `1099/1099` `MUL_MAT`/`MUL_MAT_ID`, but `2xP100 27B NVFP4` ABBA was flat (`pp128 -0.17%`, `pp256 +0.19%`, `pp512 -0.08%`, `pp1024 +0.07%`, `tg128 +0.07%`) because `nvfp4_to_fp16` is memory-bound on cuBLAS Path 4 and `8 HMUL2` on `tid<128` is hidden behind memory loads and the 256-HFMA2 loop.
- **Sparse FlashAttention (`use_sparse`) + 2-pass multi-block mask compaction + multi-block `top-k-mask` (`fattn.cu`, `fattn-common.cuh`, `fattn-tile.cuh`, `top-k-mask.cu`, KEPT)**:
  - Enabled `use_sparse` on `NV130`/`NV134`/`NV168` (`nv_opt_fa()`, `DKQ > 64`, `n_kv_max <= n_kv/4`) including `flash_attn_tile_hfma2` (both `F16` and `F8_E4M3` KV, 64-bit KV row offsets, register-only zero fill); added 2-pass 32-block `uint4` mask compaction for decode (`n_queries=1, n_kv>=16384`) and multi-block `top-k-mask` fill+scatter (`0 < nrows < 32, n_kv>=16384`).
  - Gates: `cuobjdump` `STACK: 0 LOCAL: 0` on `fattn.cu.o`, `top-k-mask.cu.o`, and `dkq256-dv256.cu.o` (`sm_60`/`61`/`75`); `test-backend-ops` `TOP_K_MASK` `38/38` PASS and `FLASH_ATTN_EXT` 100% PASS (incl. `50/50` sparse) on `NV130` & `NV134`; greedy `--temp 0` match (`NV_OPT_FA=0` bit-exact; `1` matches short/9k exact and 18k final answer identical); `theia` audit PASS.
  - Micro (`NV130` P100): `TOP_K_MASK` `131k` `18.26 -> 10.34 us` (`1.77x` QSA) / `16.01 -> 7.10 us` (`2.25x` DSA); `FLASH_ATTN_EXT` `DKQ=256 n_kv_max=2048` `65k nb=1` `392.2 -> 38.1 us` (`10.28x`, O(1) flat `16k-65k`), `nb=64` `12169 -> 1200 us` (`10.14x`).
  - End-to-end ABBA (`2xP100 Qwen4-35B-A3B UD-Q5_K_XL`, `f8_e4m3` KV, `23_05b130e -> build-exp`): `d=0` `1056.8 -> 1057.9` / `76.6 -> 76.7`; `d=16k` `pp512 881.8 -> 976.5 (+10.8%)`, `tg128 69.6 -> 69.9`; `d=64k` `pp512 578.8 -> 891.2 (+54.0%)`, `tg128 60.0 -> 62.9 (+4.9%)`; `d=128k` `pp512 391.1 -> 808.5 (+106.8%)`, `tg128 50.6 -> 56.3 (+11.3%)`. `27B NVFP4` dense regression check: `0.00%` (`d=0/16k`).
- **`flash_attn_tile_hfma2` tile-wide `half2` KQ accumulation (`fattn-tile.cuh`, `67e200442`, KEPT)**: gated on `NV130` (`DKQ<=256, n_rows<=2, n_rows*cpw<=8, nbatch_K%64==0`) with `#pragma unroll 1` on multi-tile `k_KQ_0`; cuts `HADD2.F32`/`FADD` by ~9x (`8361 -> 5118` insns, `HFMA2` `40.6% -> 49.7%` F8 / `51.3%` F16, `REG:128 STACK:0 LOCAL:0`). Pure `FLASH_ATTN_EXT` (`hsk=256, kv=16384, nb=512`): `8.62 -> 9.94 TFLOPS` (**`+15.3%`**); `2xP100 27B NVFP4 f8_e4m3` `d0->d16k` attn delta `-11.9%`, `d128k` `~151.9 -> 165.5 t/s` (`+9%`); `4466/4466` PASS on `NV130`/`NV168`, greedy exact, `theia` PASS. (`expf` already compiles to `RRO.EX2+MUFU.EX2`, 1.3% of insns.)
- **Fat `4x8`/`8x8` `ncols=64/128` FA register tiles on `sm_60` (`scratch/fa_tile_micro.cu`, DEAD-END, NO-GO)**: standalone `nvcc -arch=sm_60` microbench (`DKQ=DV=256, kv=16384, nb=512`, `1328 MHz`, `137.7 W`, `PRMT=0`, `.H0_H0/.H1_H1` folded) showed `2 CTA/SM` is mandatory on GP100. Control `2x4/4x4 ncols=32` (`REG:122, STACK:0`) hit `10.55 TFLOPS`; `4x8`/`8x8` (`HFMA2` `75.5-77.1%`) needed `168-200R` (1 CTA/SM `-2.5..-4.5%`, or forced `128R` spilled `STACK:56`); best `STACK:0` fat tile (`2x8/4x8 ncols=64`, `REG:127`) reached only `10.94 TFLOPS` (`+3.7%` without masks/f8). Current `flash_attn_tile_hfma2` is already at ~95% of practical `sm_60` `DKQ=256` tile ceiling.
- **`flash_attn_tile_hfma2` `DKQ=256` `occupancy=3` + `nbatch_fa=32` SMEM reduction (`fattn-tile.cuh`, DEAD-END, reverted)**: shrinking `ncols=24` SMEM from `24.5 KB -> 18.4 KB` and forcing `occupancy=3` (`96R` cap) on `ncols=6/8/12/24` caused `STACK: 8..64` spills on `sm_60` and dropped `2xP100 27B NVFP4 pp512 @ d16384 (F8 KV)` gain from `+1.62%` down to `+0.99%` (`tg64 @ d16384` flat `38.86 -> 38.92`). Note: `flash_attn_tile_hfma2` already groups all GQA Q-heads (`ncols2=6` on 27B, `ncols2=8` on Qwen4) inside a single CTA sharing KV in SMEM.
- **`fp4_gemm_smem_y_sm60<BN=8>` half-SMEM (`18 -> 10 KB`) sub-block staging for MTP `N=5..8` (`nv130-fp4.cu`, DEAD-END, reverted)**: compiled cleanly at `REG: 81-83 / 119, STACK: 0, SHARED: 10240` (lifting occupancy from `3 -> 5/4 CTAs/SM`), but doubling `__syncthreads()` barriers (`2 -> 4` per K-step) regressed `2xP100 27B NVFP4` `pp6` `99.36 -> 97.72 t/s` (`-1.65%`) and left `pp8` flat (`120.28 -> 120.05 t/s`).
- **Hyper-Q parallel CUDA streams (`GGML_CUDA_GRAPH_OPT=1` without CUDA Graphs, `fan_out=2..3`, `ggml-cuda.cu`, DEAD-END, reverted)**: on `1xP100 4B Q4_0 tg128`, forking `attn_norm`/`ffn_norm` across concurrent streams regressed `103.92 -> 103.19 t/s` (`-0.71%`) because `cudaEventRecord`/`WaitEvent` overhead + losing `q8_1_cache` (`curr_stream_no != 0`) + HBM2 bank contention outweigh overlap when single-token MMVQ already saturates HBM2. On `2xP100 Qwen4 -sm tensor`, `AllReduce` graph splits already separate `routed` and `shared` experts into distinct subgraphs (`0` concurrent forks triggered).
- **`fp4_gemv_hfma2_sm60` memory & tiling experiments on `NV130` (`nv130-fp4.cu`, 3 DEAD-ENDS, all reverted)**:
  - **Cooperative SMEM `y` staging (`2.25 KB/CTA`, `__syncthreads()` per superblock)**: `REG: 59-61, STACK: 0`, greedy exact, but regressed `2xP100 27B NVFP4 tg128` `40.48 -> 39.77 t/s` (`-1.74%`) because cross-warp barriers destroy independent warp HBM2 latency hiding while `y` (`11.5-19.6 KB`) already fits in 24 KB Tex/L1.
  - **L1/Tex bypass on streaming weights (`__ldcg` -> `LDG.E.CG`) while pinning `y` in L1 (`__ldg` -> `LDG.E.CI`)**: `REG: 60-64, STACK: 0`, regressed `2xP100 27B NVFP4 tg128` `40.52 -> 39.85 t/s` (`-1.65%`) because GP100's Texture/L1 path (`LDG.E.CI`) also handles fast 32B-sectored coalescing and adjacent-lane `sup->d` scale broadcasts.
  - **`ROWS_PER_WARP = 2` for `M <= 6144` (`grid 192->384, 320->640`)**: `REG: 55, STACK: 0` (same `<= 64R` 50% occupancy tier), regressed `2xP100 27B NVFP4 tg128` `40.52 -> 38.93 t/s` (`-3.92%`) because halving 4-row register reuse of `y` doubles L1 load traffic and `ptxas` still serialized the two row `LDG.128` loads.
  - **`REG:66 -> <=64` (`__launch_bounds__(128, 8)`) and loop unswitch / W-before-y load order (`187_46332c5`, 2 DEAD-ENDS, reverted)**: `lb(128,8)` hit `REG:64 STACK:0` but `ptxas` issued only 3 of 4 row `LDG.E.CI.128` up front and deferred all 4 `sup->d` scale loads + the 4th row load until after rows 0-2 were dotted (2 HBM2 round trips per iteration), `27B-QAD tg128 52.39 -> 51.31 t/s`. Occupancy is not the limiter: per-GPU grids are `320` (`ffn_down`, `attn_qkv`, `ssm_out`) and `192` (`attn_gate`) CTAs = `<= 6 CTAs/SM`, already fully resident at `REG:66` (7 CTAs/SM cap). Unswitching `row0 + 4 <= M` out of the loop (so `y_d` F2F no longer gates the W loads) raised `REG:66 -> 78` (6 CTAs/SM) with identical nsys medians (`ffn_down 52.35 -> 52.32 us`, `attn_gate 21.70 -> 21.66 us`, `lm_head g=7760 616.1 -> 615.5 us`). `lm_head` already runs at `581 GB/s` (ceiling); the smaller calls lose `~6.5 us` (non-peer) / `~9-12 us` (peer AR epilogue) per launch to fixed ramp/drain cost (`ffn_down 479 GB/s`, `attn_qkv 461`, `attn_gate 408`, `ssm_out 323`), not to occupancy or `y` latency.
- **`q_hfma2_tiled_mmid_sm60` `__launch_bounds__(128, 8)` (`73R -> 64R`) (DEAD-END, reverted)**: compiled cleanly at `REG: 64, STACK: 0` (50% occupancy vs 37.5%), but regressed `2xP100 Qwen4-35B-A3B` by `-1.9%` `pp512` (`1104.2 -> 1083.4 t/s`) and `-2.05%` `pp1024` (`1082.3 -> 1060.1 t/s`) because `ptxas` broke inner-loop ILP/rematerialization on an already compute-bound HFMA2 kernel.
- **Enabling CUDA Graphs on `NV130` (`sm_60`) (DEAD-END, reverted)**: bypassing `cc < GGML_CUDA_CC_VOLTA` (`ggml-cuda.cu:3801`) activated `5022` `cudaGraphLaunch` calls (`-81.6%` direct launches), but regressed TG universally due to lack of Volta+ hardware graph launch: `-1.22%` on `1xP100 Qwen3.5-4B Q4_0` (`101.08 -> 99.85 t/s`), `-1.38%` on `2xP100 27B NVFP4 -sm tensor` (`40.56 -> 40.00 t/s`), and `-3.15%` on `2xP100 Qwen4-35B-A3B -sm tensor` (`66.88 -> 64.77 t/s`, 324 subgraphs between AllReduces).
- **Note on `bins/NN_<hash7>/` snapshots**: `RUNPATH` points to `build-exp/bin`, so A/B runs against old snapshots MUST set `LD_LIBRARY_PATH=./bins/NN_<hash7>`.
- **Enabling MMVQ `gate+up+GLU` fusion on `NV130` (`fusion.cu:170`, DEAD-END, reverted)**: bypassing upstream `cc < GGML_CUDA_CC_VOLTA` (PR #16715) regressed TG across both dense and MoE models (`1xP100 4B Q4_0`: `101.33 -> 97.61 t/s`, `-3.67%`; `2xP100 Qwen4-35B-A3B`: `66.82 -> 65.68 t/s` MoE-only `-1.7%`, `65.13 t/s` all `-2.5%`). Fused `mul_mat_vec_q` jumps to `110-134R` (`+3 KB` SMEM), halving GP100 occupancy to `12.5%` (8 warps/SM) and hurting HBM2 latency hiding more than launch savings.
- **MMVQ `rpb=1` for small-M (`M<=512`) and `rpb=2` for `small_k` `Q5_K`/`Q6_K` (`mmvq.cu`, DEAD-END, reverted)**: despite lowering regs (`80->45R` / `94->47R` / `79->69R`, `STACK: 0`) and increasing wave count on `hc_down_inject` (`M=260`) and `shexp` (`M=512`), losing 4-row activation (`y`) reuse in registers cancelled the occupancy gain (`Qwen4 tg128`: `66.88 -> 66.50 t/s`, `-0.5%`; `27B NVFP4 tg128`: `40.44 -> 40.52`, noise).
- **Root cause of `Qwen4-35B-A3B` (`~66.8 t/s`) vs `Qwen3.6-35B-A3B` (`~91 t/s`) TG gap**: single-token `nsys` audit (`15.55 ms/tok`, `2,495` launches/tok) shows `~3.5 ms/tok` is architectural Hyper-Connections overhead (`81` HC blocks: `hc_down_inject`, `hc_up`, `hc_pre/post`, `rms_norm`, `scale`, `quantize_q8_1`), `2.15 ms` (`13.8%`) is GPU idle bubble across 2,495 launches + 80 PCIe AllReduces, and `0.82 ms` (`5.3%`) is `363` tiny `quantize_q8_1` launches/tok. Remaining real TG headroom on `Qwen4` requires **fusing HC / `RMSNorm + quantize_q8_1`** (eliminating tiny `blk=2..32` launches without inflating MMVQ register counts).
- **`fattn-vec.cuh` `f8_e4m3` GQA `8B/16B` decode (`ncols2=4/6/8`, DEAD-END, reverted)**: `fattn.cu:1096` already routes GQA `f8_e4m3` decode to `flash_attn_tile_hfma2`, which measured `462.9 GB/s` (`SenseNova gqa=4 64k`), `273.2/296.3 GB/s` (`27B gqa=6 64k/128k`), and `233.4/265.3 GB/s` (`Qwen4 gqa=8 64k/128k`). Both `8B` (`LDG.64`) and `16B/8B` `fattn-vec` variants regressed `15-27%` vs `flash_attn_tile_hfma2` across GQA shapes (`193-208 GB/s` on `Qwen4 128k`, `394-396 GB/s` on `SenseNova 64k`).
- **Lean `N=1..8` `HFMA2` + fused `gate+up+GLU` for `Q5_K` (`nv130-q-hfma2.cu`, `nv-chip.cuh`, KEPT; `Q4_K` dispatch disabled)**: `q5k_gemv_n1_hfma2_sm60<2, HAS_GATE>` (`REG:59/64, STACK:0`) and `qk_gemm_small_n_hfma2_sm60` (`BN=2..4, STACK:0`) win cleanly on `Qwen4 UD-Q5_K_XL` (`pp3 +1.2%`, `tg128 +0.6%`, `MTP 2 83.7 -> 87.8 t/s` `+4.9%`). Clean cool-GPU ABBA showed `no-dp4a` MMVQ still beats `HFMA2` on `Q4_K` at `N=1..4`, so `Q4_K` dispatch is disabled. Disable via `NV_OPT_QK_HFMA2=0`.
- **Iterative `ggml-backend-meta` `split_state_cache` warmer (`ggml-backend-meta.cpp`, KEPT)**: warms `split_state_cache` bottom-up on cache miss (`O(1)` fast path on hit), eliminating `8 MiB` thread stack SIGSEGV on `27B NVFP4 -sm tensor + MTP` under default `ulimit -s 8192`.
- **Pure-FP32 chunked WY `gdn_chunked_f32_sm60` (`C=16, V=64`, `gated_delta_net.cu`, KEPT)**: `2`-block/head, `4`-pass `D_tile=32` staging (`31,616 B` SMEM -> `2 CTAs/SM`, `REG:124 STACK:0`, `94/94` PASS on `NV130` & `NV134`; note single-FP16 `HFMA2` variant failed `1e-7` NMSE at `1.3-4.9e-7` and `hi+lo` FP16 costs `1.5x` FP32 on GP100). Microbench `n=512`: `NV130` `H=16 948->575 us` (`1.65x`), `H=32 1454->856 us` (`1.70x`), `H=48 pend 2363->874 us` (`2.70x`); `NV134` `H=48 pend 2821->1952 us` (`1.45x`). `2xP100 27B NVFP4`: `pp512 313.5 -> 319.2 t/s` (`+1.81%`), `pp2048 309.7 -> 313.4 t/s` (`+1.20%`), greedy `--temp 0` bit-exact.
- **MoE `MUL_MAT_ID` prefill unlock (`nv130-q-hfma2.cu` `min_neff=4` + `nv130-fp4.cu` `fp4_hfma2_tiled_mmid_sm60`, KEPT)**:
  - Lowering `q_hfma2_tiled_mmid_sm60` `min_neff` `16 -> 4` unlocked tiled `HFMA2` + fused GLU on `Qwen4 UD-Q5_K_XL`: `pp64 533.8 -> 581.8` (`+9.0%`), `pp256 877.9 -> 958.5` (`+9.2%`), `pp512 1013.8 -> 1144.6 t/s` (`+12.9%`).
  - Adding expert-grouped SMEM-tiled `fp4_hfma2_tiled_mmid_sm60<BN=16/32>` (`REG:70-92 STACK:0`, `102/102` `MUL_MAT_ID` PASS) for `NVFP4` (`n_tokens > 8, n_eff >= 2`) boosted `2xP100 Qwen4-35B-A3B-NVFP4`: `pp64 352.8 -> 497.2` (`+40.9%`), `pp256 792.6 -> 1060.7` (`+33.8%`), `pp512 974.6 -> 1319.7 t/s` (`+35.4%`).
- **GP100 `sW[64][17]` `k+1` register-preload + `CCTL.E.PF1` sweep (`scratch/l1_preload_micro.cu`, `nv130-fp4.cu`, `nv130-q-hfma2.cu`, KEPT winners / REVERTED dead-ends)**:
  - **Kept**: `k+1` raw-compressed `reg-preload` on 128-thread `sW[64][17]` (`LDS.32`, 0 bank conflicts, `STACK: 0`) won cleanly on `fp4_gemm_hfma2_64x32_sm60` (`REG:84`, `2xP100 27B NVFP4` `pp32 191.75 -> 206.44 t/s` `+7.7%`, `pp64 +0.5%`), `fp4_hfma2_tiled_mmid_sm60` (`REG:84-104`, `Qwen4 NVFP4` `pp64 497.2 -> 512.8` `+3.1%`, `pp256 1060.7 -> 1087.5` `+2.5%`, `pp512 1319.7 -> 1350.7` `+2.4%`), and `q_hfma2_tiled_mmid_sm60` (`y_q` `uint4` preload + `prefetch.global.L1` on `Q4_K`/`Q5_K` weights, `REG:71-96`, `Qwen4 Q5_K_XL` `pp256 958.5 -> 969.0` `+1.1%`, `pp512 1144.6 -> 1176.0 t/s` `+2.7%`).
  - **Dead-end 1 (`LDS.128` in `fp4` GEMM, reverted)**: `[20]` stride caused 8-way SMEM bank conflicts (`-18..-25%`); even zero-conflict transposed `uint4 sW[4][64]` (`10.38 TF`) lost to conflict-free `sW[64][17]` `LDS.32` (`12.08 TF`) on `sm_60` because 1-cycle `LDS.32` dual-issues cleanly with `HFMA2` without 4-phase replays.
  - **Dead-end 2 (`reg-preload` on 256-thread `fp4_gemm_hfma2_64x64_sm60`, reverted)**: baseline `69R` already runs at `3 CTAs/SM` (`24` warps/SM); preloading regressed `27B pp128` `-1.1..-7.8%`.
  - **Dead-end 3 (`prefetch.global.L1` on `V` in `flash_attn_tile_hfma2`, reverted)**: regressed `hsk=256 kv=16384 nb=1` by `-6..-27%` (`f8_e4m3 115.7 -> 159.4 us`, `gqa=6 137.4 -> 148.9 us`, `gqa=8 286.3 -> 305.4 us`) and added `STACK:8` on `ncols1=2`.
- **`Path 4` NVFP4 prefill overhaul + chunked P2P FP16 AllReduce (`nv130-fp4.cu`, `common.cuh`, `allreduce.cu`, KEPT) vs fused `128x64` microbench (`scratch/fp4_128x64_micro.cu`, DEAD-END)**:
  - **Root causes found (`scratch/path4_probe.cu`)**: (1) `nvfp4_to_fp16_sm60` stride-32B `STG.32` ran at only `125 GB/s` (`0.430 ms` for `4096x5120`); warp-level `8 KB` SMEM transpose + coalesced `STG.128` jumped **4.07x** to `508 GB/s` (`0.106 ms`). (2) `sm_60` `cublasGemmEx(CUDA_R_16F)` has severe heuristic cliffs at `M >= 5120` for `N <= 1024` (`14.25 TF @ M=4352` vs `8.85 TF @ M=5120`, `7.59 TF @ M=6144`) and at `M == 2560` for `N == 2048` (`10.82 TF @ 2560` vs `15.71 TF @ 5120`).
  - **Kept**: warp-SMEM `STG.128` `nvfp4_to_fp16_sm60` (`REG:18-30 STACK:0`), cliff-aware balanced `M_chunk` (`64 MiB & M<=4352` for `N<=1024`; `128 MiB` for `N>1024`), 1-slot lazy `fp4_x_f16` cache, `uint2`/`float4` 2D epilogues, and chunked P2P FP16 wire loop in `allreduce.cu` (`pp2048` 20 MiB stays on P2P). `2xP100 27B NVFP4` (true `LD_LIBRARY_PATH=./bins/32_f235053` A/B): `pp512 (-ub 512) 320.4 -> 377.5 t/s` (`+17.8%`), `pp2048 (-ub 512) 315.1 -> 370.2 t/s` (`+17.5%`), `pp2048 (-ub 2048) 383.4 -> 416.3 t/s` (`+8.6%`), greedy `--temp 0` bit-exact (`llama-cli` prompt `253.4 -> 286.4 t/s`).
  - **Dead-end (`scratch/fp4_128x64_micro.cu`, NOT integrated)**: double-buffered `128x64` (`8x4`, `26.1 KB` SMEM, `REG:121, STACK:0`, 2 CTAs/SM) reached `11.6-11.8 TF` end-to-end vs fixed `Path 4`'s `13.3-14.6 TF` effective; skipped.
- **Qwen4 HC Pack C v2 + `Q8_0 small_n N=2..4` subnormal `HFMA2` + NVFP4 scratch reuse (`nv130-norm-fp4.cu`, `nv130-q-hfma2.cu`, `nv130-fp4.cu`, `qwen4exp.cpp`, KEPT)**:
  - Replaced software `dp4a` in HC with subnormal `HFMA2`: fused `q8_0_hc_down_scale_silu_sm60<BN=1..4>` (`REG:43-61 STACK:0`, `-81` `scale_silu` launches/tok at `N=1`, `-162` at `N=2..4`), upgraded `q8_0_hc_up_pre_hfma2_sm60<BN=1..4, WRITE_Q8, WRITE_FP4>` (`REG:48-64 STACK:0`, extends Phase 1B to MTP `N=2..4` + writes `fp4_yq_scratch` inline), allowed `head_mix` (`il==-1`) fused `DSV4_HC_PRE`, reused `fp4_yq_scratch` in `ggml_cuda_mul_mat_id_fp4` (`-160` `fp4_pack` launches/tok on `Qwen4-NVFP4`), and overhauled `q8_0_gemm_hfma2_small_n_sm60` (`N=2..4`, `M>=256`, subnormal `HFMA2`, `HAS_GATE` GLU, `125/125` `MUL_MAT q8_0` & `97/97` `MUL_MAT_ID nvfp4` PASS).
  - `2xP100 Qwen4-35B-A3B UD-Q5_K_XL` (vs `32_f235053`): `tg128 74.5 -> 78.1 t/s` (`+4.9%`), `pp2 114.0 -> 122.2` (`+7.2%`), `pp3 146.6 -> 153.1` (`+4.4%`), `pp4 168.6 -> 174.4` (`+3.5%`), greedy `--temp 0` bit-exact vs pure upstream FP32 `NV_OPT=0`.
  - `2xP100 Qwen4-35B-A3B NVFP4` (vs `32_f235053`): `tg128 61.7 -> 65.1 t/s` (`+5.5%`), `pp3 88.1 -> 94.0 t/s` (`+6.7%`), greedy `--temp 0` bit-exact (`llama-cli` prompt `97.0 -> 119.2 t/s`).
- **`sm_60` `cuBLAS` `ALGO2/3/5/6` + 4-chunk 2-stream `PeerDMA` AllReduce + `27B` `ssm_conv_state`/`BF16 pair`/`q8_0_row HFMA2`/`gdn_norm_gated` (`nv130-fp4.cu`, `ggml-cuda.cu`, `allreduce.cu`, `ggml-backend-meta.cpp`, `nv130-q-hfma2.cu`, `nv130-norm-fp4.cu`, KEPT) vs `Path 4` 2-stream overlap (DEAD-END, reverted)**:
  - **Root causes (`scratch/cublas_algo_micro.cu`, `scratch/p2p_dma_micro.cu`, `nsys`)**: (1) `CUBLAS_GEMM_DEFAULT` on `sm_60` fell into `6.8-10.4 TF` cliffs on `M>=5120, N<=1024` (affecting BOTH `NVFP4` Path 4 and `Q8_0` `ggml_cuda_mul_mat_cublas`); explicit `ALGO2/3/5/6` unlocked `14.5-16.5 TF` (`M=5120 @ N=512`: `16.04 TF`, `M=8704 @ N=2048`: `16.33 TF`). (2) Bidirectional P2P `STG.64` saturated at `3.28 GB/s/dir` (`1.60 ms` / 5.24 MB); 4-chunk 2-stream `LocF16 + cudaMemcpyPeerAsync` DMA reached `1.17 ms` (`-54 ms` / 128 ARs, lossless FP16), and opt-in `NV_OPT_AR_Q8=1` (`Q8_0` wire + `PeerDMA`, `REG:14-16 STACK:0`) reached `0.766 ms` (`-106.5 ms` / 128 ARs). (3) On `27B -sm tensor`, `ggml-backend-meta.cpp` omitted `ssm_conv_state` gather/alloc_dep (breaking fusion on all 48 GDN layers), `ssm_alpha/beta` were `BF16` (missed `f16_gemv_pair_sm60`), `q8_0_row_mmvq_sm60` used software `dp4a`, and `gdn_norm_gated` ran unfused.
  - **Kept results (`2xP100 Qwen3.8-27B NVFP4`)**:
    - `-sm tensor` lossless default (`ALGO2/3` + 4-chunk FP16 `PeerDMA` + TG fixes): `pp512 (-ub 512)` `320.4 -> 433.5 t/s` (`+35.3%` vs `32_f235053`, `+14.8%` vs `33_4daef0e`), `pp2048 (-ub 512)` `315.1 -> 426.7 t/s` (`+35.4%`), `pp2048 (-ub 2048)` `383.4 -> 446.9 t/s` (`+16.6%`), `tg128` `43.01 -> 43.89 t/s` (`+2.0%`), `pp3` `95.49 -> 96.66 t/s`.
    - `-sm tensor` with opt-in `NV_OPT_AR_Q8=1`: `pp512 (-ub 512)` `445.8 t/s` (`+39.1%`), `pp2048 (-ub 2048)` `468.1 t/s` (`+22.1%`).
    - `-sm layer` (`1-GPU` effective, 0 AR): `pp512` `223.5 -> 243.3 t/s` (`+8.9%`, 94% of realistic 1-GPU ceiling).
    - `2xP100 Qwen4-35B-A3B UD-Q5_K_XL` bonus from `gdn_norm_gated_pack_f32`: `tg128 76.65 -> 79.13 t/s` (`+3.2%`), `pp3 152.77 -> 155.00 t/s` (`+1.5%`).
  - **Dead-end (`Path 4` 2-stream `deq`/`cuBLAS` overlap, reverted)**: concurrent `nvfp4_to_fp16` on `stream 1` contended with `cuBLAS` `ALGO2/6` on `sm_60` and regressed `27B pp512` by `-3.2%` (`432.8 -> 418.7 t/s`).
- **`fp4_gemm_pair_h2_sm60` inline `PACK_GLU` (`N=2..4`, `35ac86da0`, KEPT) & `ldg_nobar` zero-SMEM (DEAD-END)**:
  - Extending `s_fp4_glu_cache` (`PACK_GLU=true`) from `N=1` to `N=2..4` saved `~0.1-0.25 ms` on `2xP100 27B NVFP4` (`pp2 73.66`, `pp3 96.76`, `pp4 116.91`, `STACK: 0`, greedy `--temp 0` exact match).
  - Zero-SMEM `__ldg` (`ldg_nobar` in `scratch/fp4_smalln_micro.cu`) ran at `147 GB/s` vs `321 GB/s` for `fp4_gemm_pair_h2_sm60` (`>2x` slower; SMEM sharing of `Y` across 8 warps is essential).
- **GP100 (`sm_60`) memory-architecture audit on `nv130-fp4.cu` (`__ldcg` KEPT; 3 dead-ends REVERTED)**:
  - **Kept**: `__ldcg(&oth[r])` in `fp4_gemv_splitk2_hfma2_sm60` (`nv130-fp4.cu:520`) so peer partial reads bypass GP100's non-coherent L1/TEX cache after `__threadfence()` + `atomicInc`.
  - **Dead-end 1 (`strided tm` on `sW[64][17]`, reverted)**: changing `tm = (tid & 15) * 4` -> `tm = tid & 15, mi * 16` eliminated 2-way `LDS.32` SMEM bank conflicts, but inflated `64x64` from `69R` to `80R` and regressed `27B NVFP4` `pp64` `-3.6%` (`289.4 -> 279.0 t/s`) and `pp128` `-1.25%` (`322.3 -> 318.3 t/s`).
  - **Dead-end 2 (`__launch_bounds__(256, 4)` on `fp4_gemm_hfma2_64x64_sm60`, reverted)**: forced `69R -> 64R` (`4 CTAs/SM`), but spilled `STACK: 8` and regressed `27B pp128` `-3.0%` (`323.3 -> 313.6 t/s`).
  - **Dead-end 3 (`#pragma unroll 1` on `p` or `sb` loop in `fp4_gemm_pair_h2_sm60`, reverted)**: unrolling `p=1` spilled `acc[p]` (`STACK: 32..128B`, `-15%`); unrolling `sb=1` shrank SASS (`1338 -> 1026` insns, `STACK: 0`) but dynamic `sYa[sb]` / ternary selection regressed `27B pp2..pp4` by `-4.4..-6.6%` (`pp3 96.61 -> 92.18 t/s`).

- **Package #2 small-N microbenches (`scratch/q8_smalln_micro.cu`, `scratch/fp4_smalln_micro.cu`, GPU 0 `sm_60`)**:
  - **Dead-end 4 (`Q8_0` `u4_stream` `RPW=1,2,4` vs `base_rpw2`)**: fixed host `SIGSEGV` (`uint4` misaligned load on 8-byte-aligned `super_q8_0_x4::qs` -> two `uint2` loads, `STACK: 0`, `diff=0.00e+00`). `base_rpw2` beat `u4_stream` on `M=6144,K=5120,N=3` (`93.2 us` vs `143.0..181.5 us`) and `M=5120,K=5120,N=3` (`83.1 us` vs `126.3..168.3 us`); on `M=512,K=5120,N=3`, `u4_stream_rpw1` was only `+2.6%` (`18.4 us` vs `18.9 us`, `<5%` threshold). Not integrated.
  - **Dead-end 5 (`NVFP4` double-buffered SMEM `db_rpw2_nopf2`/`db_rpw2_pf2`, `RPW=4`, and `ldg_nobar`)**: all `STACK: 0`, `diff=0.00e+00`. `base_pair_h2` (`RPW=2`) beat `db` and `ldg_nobar` on `ffn_gate+up` (`M=8704,K=5120,N=2,3,4`: `136.2/154.2/174.5 us` vs `137.8..190.8 us` for `db` and `232..468 us` for `ldg_nobar`). On `ffn_down` (`M=5120,K=8704,N=2,3,4`), `base_pair_h2` (`69.1/79.9/90.7 us`) and `base_rpw4` (`69.1/79.6/90.5 us`) tied (`<0.5%`), both beating `db` (`74.5..99.1 us`). Not integrated.
- **`2xP100` `27B NVFP4` `pp512 (-ub 512)` `nsys` + `250 W` power-limit test (`39631a078`)**:
  - At `150 W` cap (`1185 ms`, `432 t/s`): `cuBLAS HGEMM` (`ALGO2/3/5/6`) = `871.5 ms` (`73.6%`, `13.7-13.9 TF/GPU`), `PeerDMA` AllReduce = `124.6 ms` (`10.5%`), `NVFP4 -> FP16` + epilogues = `69.8 ms` (`5.9%`, `508 GB/s`), `GDN` = `33.5 ms` (`2.8%`), idle = `24.7 ms` (`2.1%`).
  - Lifting power cap `150 W -> 250 W` (actual peak `181 W`): `pp512` `433.62 -> 452.21 t/s` (`+4.3%`), `tg128` unchanged (`43.76 t/s`, HBM2-bound).
- **`2xP100` `27B NVFP4` `DFlash2` vs `MTP` (`llama-cli -n 256 -c 4096 --temp 0`, `39631a078`)**:
  - Baseline (`none`): `43.4 t/s`; builtin `MTP n=2`: `56.1 t/s` (`+29.3%`, best); `DFlash2 Q4_K_M`: `n=2 51.9`, `n=3 52.4` (`+20.7%`), `n=4 49.7` (`+14.5%`), `n=6 40.6 t/s`; `DFlash2 Q8_0 n=3`: `53.2 t/s` (`+22.6%`).
- **Q5_K/Q6_K N=1 GEMV overhaul (`nv130-q-hfma2.cu`, `186dcd90c`, KEPT)**: unified `q_pack_y16_sm60` Y pre-pack (2x uint4 half2 + float2(amax16, sum16) per 16 elements, REG:28 STACK:0), 8 lanes/sb with `LDG.E.128` and hoisted loads, pointer increments, branchless hdr decode and `u2f_nocvt`/`s2f_nocvt` (no I2F), `__hadd2` before `__half22float2`, `ROWS_PER_WARP=4` for `!HAS_GATE && M >= 1024`. Q6_K `super_q6_K_x4` is 840 B (8 mod 16) so ql/qh use 2x `uint2` loads, not `uint4`. Root cause found by nsys: `UD-Q4_K_XL` is mostly Q5_K, and the old per-warp Y re-pack kept `q5k_gemv_n1` at 15.6 ms/tok vs 10.4 ms/tok in the reference build. `2xP100 27B UD-Q4_K_XL` (150 W, `-sm tensor`, f8_e4m3 KV): `tg128 30.29 -> 35.17 t/s` (+16.1%), `tg128 @ d16384 29.05 -> 33.25` (+14.5%), `pp512 401.3 -> 397.9` (-0.9%). Gates: STACK 0, `test-backend-ops` q5_K/q6_K MUL_MAT 149/149, n=1 8/8, MUL_MAT_ID 10/10, greedy `--temp 0` exact match. Independent audit by theia not done (quota).
- **Q4_K N=1 GEMV on shared `q_pack_y16_sm60` (`nv130-q-hfma2.cu`, KEPT)**: parameterized `q5k_gemv_n1_hfma2_sm60<ROWS_PER_WARP, HAS_GATE, IS_Q4_K>` (`144 B` `block_q4_K`, 8 lanes/sb `LDG.E.128`, skips `qh4`, `no_int4x8_to_half2x4_sub_raw`, `y_scale=8.0f`). `2xP100 27B UD-Q4_K_XL` (150 W, `-sm tensor`, `f8_e4m3` KV): `tg128 35.53 -> 36.01 t/s` (`+1.35%`), `tg128 @ d16384 33.95 -> 34.45` (`+1.47%`). Gates: `STACK: 0`, `MUL_MAT_ID` `q4_K` 137/137, `MUL_MAT` `q4_K` `n=1..8` pass, greedy `--temp 0` exact match. Small-batch curve on `27B UD-Q4_K_XL`: `pp1 34.55 | pp2 37.09 | pp3 42.95 | pp4 44.92 | pp8 72.84 | pp16 73.29 | pp32 118.99 | pp64 183.25 | pp512 397.77`.
- **Route dense `N=2..8` `Q4_K`/`Q5_K` to `no-dp4a` `VMAD` `MMVQ` (`nv130-q-hfma2.cu`, KEPT)**: disabled `qk_try_gemm_small_n_sm60` in `ggml_cuda_mul_mat_q_hfma2` (keeping `N=1` and `N=9..128` on `HFMA2`, MoE untouched). `2xP100` (`150 W`, `-sm tensor`, `f8_e4m3` KV): `27B UD-Q4_K_XL` `pp2 38.11 -> 47.88` (`+25.6%`), `pp3 43.66 -> 56.45` (`+29.3%`), `pp4 45.62 -> 62.73` (`+37.5%`); `Qwen4 UD-Q5_K_XL` `pp2 119.19 -> 124.49` (`+4.4%`), `pp3 148.93 -> 156.27` (`+4.9%`), `pp4 170.81 -> 178.20` (`+4.3%`), `tg128 76.37 -> 79.05` (`+3.5%`). Greedy `--temp 0` exact match.
- **`Q6_K` `prefetch.global.L1` in `q_hfma2_tiled_mmid_sm60` + dead-code cleanup (`nv130-q-hfma2.cu`, KEPT)**: removed unused `qk_gemm_small_n_hfma2_sm60`/`qk_try_gemm_small_n_sm60` (`-144` lines) and added `prefetch.global.L1` for `b32+1` `ql`/`qh` in `Q6_K` MoE tiled prefill (`STACK: 0`, `LOCAL: 0`, `MUL_MAT_ID q6_K` `5/5` pass, greedy `--temp 0` exact match). `2xP100 Qwen4-35B-A3B UD-Q6_K_XL` (`150 W`, `-sm tensor`, `f8_e4m3` KV): `pp64 533.06 -> 545.55` (`+2.3%`), `pp256 791.78 -> 796.34` (`+0.6%`), `pp512 1017.14 -> 1151.34 t/s` (`+13.2%`), `tg128 76.78 -> 78.92 t/s` (`+2.8%`).
- **`27B NVFP4` `DFlash2 Q8_0 n=3` nsys profile + dead-ends (`1dadc77d4`, `2xP100`, `-sm tensor -fa 1 -c 2048`, `--temp 0`, NOT COMMITTED as code)**: tg `none 43.2 | MTP n=2 ~55.5 | DFlash2 n=3 ~58.2 t/s`. Steady cycle `47.8 ms` = drafter `10.5 ms` (22%) + target verify `37.3 ms` (78%), ~2.9 tok/cycle, ~3263 kernel launches/cycle (drafter 281), no CUDA graphs (all `cudaLaunchKernel`). Drafter phase is sync-bound (68 `cudaStreamSynchronize`, 61 `cudaMemcpy2DAsync`; GPU1 idle 90%); drafter `lm_head` ~4.6 ms of 10.5; logits D2H ~0.5 ms drafter + ~0.7 ms target phase; no GPU `top_k` kernel seen. Target phase: 256 `cudaEventSynchronize` (AR) = 26.6 ms CPU wait; top kernels `fp4_gemm_pair` 21.5 + 19.2 ms/cycle, `q8_0_gemm_small_n` 13.7 ms.
  - Dead-end: `GGML_CUDA_AR_POOL_SIZE` 2 -> 4/8/16 (needs `dev_tmp` alloc of `(copy_bytes/2)*POOL_SIZE`, else illegal memory access): MTP2 `54.4-56.2` and DFlash2 `58.0-58.4 t/s` for every size, i.e. noise. Reverted.
  - Dead-end: pinning selector `ggml_top_k` to sched backend 0 in `dflash2.cpp`: DFlash2 `58.1/58.1/58.3 t/s`, no change. Reverted.
  - Not tried: cutting anchor pos 0 before `lm_head` (~1 ms/cycle, ~2%), CUDA graphs on `sm_60`, `fp4_gemm_pair` `N=2..8` branch audit (largest remaining target-side cost).
  - Coherence: greedy `--temp 0` text identical across `none`/MTP/DFlash2 on the story prompt; CPU-cache/prime prompt coherent in all 3 modes (gen `43.5 | 67.8 | 63.8 t/s`).
- **`fp4_gemm_pair_h2_sm60` small-N tuning dead-ends (`27B NVFP4`, `2xP100`, `-sm tensor -fa 1`, `f8_e4m3` KV, `llama-bench -r 3`, all REVERTED)**: baseline `pp1 41.87 | pp2 72.28 | pp3 96.30 | pp4 116.17 | pp8 147.31 | tg128 43.73`. (a) `h2_rpw=4` threshold `ne01 > 4096 -> 16384`: `pp2 72.72, pp4 115.53` (noise). (b) `__launch_bounds__(256, 3)` on `h2`: `pp2 70.83, pp4 114.25` (-1.7..-2%), one instance `STACK: 32`. (c) `PF1=true` for `HAS_GATE && N==4` (packed and unpacked): `pp2 72.27, pp4 116.74` (+0.5%, noise), `STACK: 0` on all 54 instances. Remaining `fp4_gemm_pair` headroom (~9 ms/GPU/cycle vs 535 GB/s ideal) is not reachable by threshold/bounds/prefetch tweaks; needs a K-loop restructure (earlier double-buffered `sY` and `PF2` attempts were slower).
- **`27B UD-Q4_K_XL` `pp512` nsys profile + fast-FP16-dequant dead-end (`f68b55580`, `2xP100`, `150 W`, `-sm tensor -fa 1`, `f8_e4m3` KV, PCIe 3.0 x8, REVERTED)**:
  - `nsys` `cuda_gpu_kern_sum` (`pp512`, warmup+1 run): `cuBLAS HGEMM` `75.4%` (`maxwell_hgemm_256x128_tn` 43.8%, `128x128` 30.4%, `128x64` 1.2%), `dequantize_block_*<__half>` `13.1%` (`q5_K` 6.8% / 313 ms, `iq4_xs` 3.9% / 181 ms, `q4_K` 1.4% / 63.8 ms, `q6_K` 0.6% / 25.9 ms, `iq4_nl` 0.4% / 18.3 ms), `gdn_chunked_f32_sm60` 2.5%, `PeerDMA` ~125 ms/run.
  - Dead-end: `nv130_dequantize_qk45_f16_sm60` (`Q4_K`/`Q5_K`, `0x6400` bias + `u2f_nocvt` + `HFMA2` + `float2` stores, `REG:21-22 STACK:0`) and `nv130_dequantize_iq4_xs_f16_sm60` (`__shared__` FP16 LUT + `s2f_nocvt` + `float2` stores, `REG:18 STACK:0`, 295/295 `test-backend-ops` pass) cut dequantize kernel time `2.2x` (`q5_K` `313 -> 130 ms`, `iq4_xs` `181 -> 101 ms`, `q4_K` `63.8 -> 20.2 ms`), yet `maxwell_hgemm` stretched `3,459 -> 3,604 ms` (+145 ms, denser `150 W` throttling) and end-to-end `llama-bench` regressed slightly across all sizes (`40_1dadc77` vs `build-exp`: `pp64` `195.19 -> 194.81`, `pp128` `250.72 -> 249.97`, `pp256` `351.42 -> 350.49`, `pp512` `420.09 -> 416.43`, `pp2048` `413.27 -> 409.71`, `tg128` `35.70 -> 35.63`). Reverted.
- **`-sm layer` `pp2048` 1024-kernel queue stall & `CUDA_SCALE_LAUNCH_QUEUES=4x` (`ggml-cuda.cu`, KEPT)**:
  - `nsys` on `27B UD-Q4_K_XL` `-sm layer` (`2xP100`, `150 W`, `f16` KV) showed `1570` kernels/ubatch on `dev0` and `1457` on `dev1` (474 of which are `float<->half` casts around `cuBLAS`). Once `dev1` hit CUDA's default ~1024 in-flight launch queue (`in_flight=981`), the single host dispatch thread blocked inside `cudaLaunchKernel` for `~318 ms/ubatch`, starving `dev0` and cutting pipeline overlap to `52%`.
  - Fix: set `CUDA_SCALE_LAUNCH_QUEUES=4x` (`overwrite=0`, gated by `nv_opt_global()`) in `ggml_cuda_init()` before `cudaGetDeviceCount()`. Sweep on `27B UD-Q4_K_XL` `-sm layer` `pp2048` (true A/B with `LD_LIBRARY_PATH=bins/40_1dadc77`, since `bins/NN_*` have `RUNPATH=build-exp/bin`): `40_1dadc77` `290.02`, `1x` `289.04`, `2x` `336.40` (`+16.0%`), `4x` `335.96` (`+15.8%`, chosen for deeper-model headroom), `8x` `287.92` (ignored by driver -> `1x`).
  - `27B NVFP4` `-sm layer` `pp2048` (`f8_e4m3` KV): **`295.90 -> 363.72 t/s` (`+22.9%`)**, `tg128` unchanged (`27.90 -> 27.88`). `-sm tensor` `27B UD-Q4_K_XL` unchanged (`tg128` `35.74 -> 35.63`, `pp512` `397.49 -> 394.79`). Greedy `--temp 0` exact match (`1x` vs `4x`).
  - Dead-ends logged during same pass (REVERTED):
    1. `iq4_xs_gemv_n1_hfma2_sm60` (shared `q_pack_y16_sm60`, 8 lanes/sb, `uint2` loads, warp-shuffle FP16 LUT, `REG:64 STACK:0`, 71/71 `MUL_MAT` + 25/25 `MUL_MAT_ID` pass, greedy match): cut `IQ4_XS` `9.64 -> 9.04 ms/tok` (461 GB/s, `SHFL`/`PRMT` issue-bound) offset by 91 extra `q_pack_y16_sm60` launches -> net `+0.8%` (`22.24 -> 22.41 t/s` in `-sm layer`, `35.74 -> 35.63` in `-sm tensor`). Not worth +274 LOC.
    2. Enabling CUDA Graphs on `NV130` (`cc < GGML_CUDA_CC_VOLTA` override): software-emulated on Pascal, regressed `-0.8..-1.6%` (`-sm layer tg128 22.40 -> 22.05`, `-sm tensor tg128 35.56 -> 35.27`).
- **Async P2P AllReduce (`cudaStreamWaitEvent` replacing host `cudaEventSynchronize` in `allreduce.cu`, REVERTED)**: `27B NVFP4` `-sm tensor` `42_88fab32` vs async AR: `pp512 432.78 -> 430.77` (`-0.5%`), `tg128 43.62 -> 43.36` (`-0.6%`), `DFlash2 Q8_0 n=3` `58.1/58.4 -> 58.1/58.1 t/s`. The 26.6 ms `cudaEventSynchronize` in `nsys` is host waiting on busy GPUs (not host-starved), and an extra cross-device `cudaStreamWaitEvent` adds GPU-side event latency. Reverted.
- **`-sm tensor` `pp2048` `-ub` sweep & `NV_OPT_AR_Q8=1` KLD/speed (`42_88fab32`, `2xP100`, `150 W`, `-fa 1`, `f8_e4m3` KV)**:
  - `27B UD-Q4_K_XL` `pp2048`: FP16 AR `-ub 512/1024/2048` = `395.63 / 401.26 / 441.38 t/s` (`+11.6%`); `NV_OPT_AR_Q8=1` `-ub 512/1024/2048` = `401.75 / 420.09 / 464.63 t/s` (`+17.4%` vs default `-ub 512`).
  - `27B NVFP4` `pp2048`: FP16 AR `-ub 512/1024/2048` = `419.94 / 426.86 / 438.35 t/s` (`+4.4%`); `NV_OPT_AR_Q8=1` `-ub 512/1024/2048` = `434.13 / 448.31 / 458.14 t/s` (`+9.1%`).
  - Quality (`27B UD-Q4_K_XL`, `wikitext-2`, `16 x 512`, `-ub 512`, `f8_e4m3` KV): FP16 AR base `PPL = 7.3731` vs `NV_OPT_AR_Q8=1` `Mean KLD = 0.000594`, `RMS dp = 0.662%`, `Same top-1 = 98.676%` (same tier as `f8_e4m3` KV). Kept opt-in (`NV_OPT_AR_Q8=0` default) to preserve strict default greedy parity.
- **`cuBLAS` wave-aware `ALGO` + `src1` FP16 cache + fused FP16 `GLU` + `IQ4_XS`/`IQ4_NL` `HFMA2` `N=9..96` (`nv130-fp4.cuh`, `ggml-cuda.cu`, `fusion.cu`, `nv130-q-hfma2.cu`, `nv-chip.cuh`, `common.cuh`, KEPT)**:
  - **Root causes (`nsys` + `scratch/bench_cublas_algos*.cu`)**: (1) `IQ4_XS` (`96` MLP tensors in `27B UD-Q4_K_XL`) and `IQ4_NL` lacked `q_hfma2` tiled kernels, falling into `FP16` dequant + `CUBLAS_GEMM_DEFAULT` at `N=9..128` (`6.8-10.4 TF`). (2) `ggml_cuda_mul_mat_cublas_impl` lacked `ctx.fp4_x_f16_buf` activation caching (240 redundant 42 MiB `F32->F16` casts at `pp2048`), lacked `nv130_select_hgemm_algo` (`ALGO3` on `M=512 N=2048` took `1253 us` vs `ALGO5` `752 us`; `N<256` hit `DEFAULT`), and left `ffn_gate+up+GLU` unfused. (3) Pre-existing `test-backend-ops` crash on non-contiguous `BF16`/quantized views (`convert_func != nullptr`).
  - **Fixes**: Shared `nv130_select_hgemm_algo` (`N >= 32`) + `ggml_cuda_nv130_f16_glu_to_f32` via `nv130-fp4.cuh`; wired `ctx.fp4_x_f16_buf` cache (`F32`, contiguous, unconditional invalidation via `fp4_x_f16_cache_invalidate_tensor` in `common.cuh`) and `ggml_cuda_mul_mat_cublas_glu` fallback (`ggml-cuda.cu`, `fusion.cu`, guarded against `MMVQ`/`MMVF`/`MMF`/`MMQ`); added branchless `__byte_perm` LUT `q_hfma2_iq4nl_lut_u32` for `IQ4_XS`/`IQ4_NL` (`N=9..96`, `q_hfma2_max_batch` `128 -> 96` in `nv-chip.cuh`, `__launch_bounds__(128, 3)` for `BN=4, HAS_GATE`); guarded non-contiguous `BF16` and quantized views (`!= IQ1_M`) in `ggml-cuda.cu`.
  - **Gates**: `cuobjdump` `STACK: 0 LOCAL: 0` on `nv130-q-hfma2.cu.o`, `ggml-cuda.cu.o`, `fusion.cu.o`, `nv130-fp4.cu.o`; `test-backend-ops` `NV134` `MUL_MAT,GLU` **`2883/2883` PASS**, `NV130` `MUL_MAT,MUL_MAT_ID,GLU` `4399/4401` (2 pre-existing `bf16 wide_range=1` F16 overflows match `42_88fab32`, `100%` `IQ4_XS`/`IQ4_NL`/`MUL_MAT`/`GLU` pass); greedy `--temp 0` (`27B UD-Q4_K_XL`) `100%` exact (`short` `594/594` vs `NV_OPT=0` & `42_88fab32`; `long` `561/561` vs `42_88fab32`).
  - **Benchmarks (`2xP100`, `150 W`, `-sm tensor`, `f8_e4m3` KV, `42_88fab32 -> build-exp`)**:
    - `27B UD-Q4_K_XL`: `pp32` `118.93 -> 202.75` (**`+70.5%`**), `pp64` `183.92 -> 244.46` (**`+32.9%`**), `pp96` `189.69 -> 242.63` (**`+27.9%`**), `pp128` `244.05 -> 258.41` (**`+5.9%`**), `pp256` `323.10 -> 338.08` (**`+4.6%`**), `pp512` `398.81 -> 399.38` (`+0.1%`), `pp2048 -ub 512` `395.18 -> 396.30` (`+0.3%`), `pp2048 -ub 2048` `441.48 -> 446.90 t/s` (**`+1.2%`**), `tg128` `36.01 -> 35.90` (flat).
    - `27B NVFP4` (control; already used `fp4` cache/GLU/algo): flat within `0.3-0.6%` (`pp512` `433.72 -> 430.88`, `pp2048 -ub 512` `427.97 -> 425.21`, `pp2048 -ub 2048` `446.26 -> 445.07 t/s`).
- **Native `GGML_TYPE_NVFP4` KV cache + warp-parallel `SET_ROWS` (`3d3331161` / `46_3d33311`, `afda5d80d` / `47_afda5d8`, KEPT)**:
  - `nvfp4-nvfp4` & `f8_e4m3-nvfp4` FA (`no_fp4.cuh` `HFMA2` + multi-GQA `fattn-vec` + `nv130-fattn-gemm` chunk dequant, 4B-aligned `uint2` loads for 36B `block_nvfp4`; `0.5625 B/elem` = `1.78x` smaller than `f8_e4m3`). Gates: `CPY` 7/7, `SET_ROWS` 13/13, `FLASH_ATTN_EXT` 7/7 pass.
  - `k_set_rows_nvfp4_warp` (`set-rows.cu`, 1 warp/block vs 1 thread/block, bit-identical): cut `SET_ROWS` `21.9 -> 3.1 us` (`7x`), lifting `2xP100 27B NVFP4` `tg128` `41.16 -> 42.85 t/s` (`+4.11%`) and `Qwen3.6-35B-A3B UD-Q4_K_M` `tg128` `91.80 -> 98.28 t/s` (`+7.06%`, faster than `q8_0` `96.69`).
  - Long-context `1xP100 Qwen3.5-0.8B Q8_0` (`46_3d33311`): `d=64k` `tg128` `q8_0 182.5 | f8_e4m3 230.3 (+26.2%) | nvfp4 205.7 (+12.7%)`; `d=256k` `tg128` `q8_0 94.9 | f8_e4m3 143.3 (+51.0%) | nvfp4 125.7 (+32.4%)`.
  - Quality (`wikitext-2`, `-c 2048 --chunks 8`, base `f16/f16`): `27B NVFP4` PPL `5.0003 -> 5.0133` (`+0.26%`); `Qwen3.6-35B-A3B` PPL `4.8400`, `f8/nvfp4` `4.8380` (`KLD 0.0094`, max `0.80`), `nvfp4/nvfp4` `4.8557` (`KLD 0.0124`, max `7.11`); `Qwen4-35B-A3B` PPL `5.3430`, `nvfp4/nvfp4` `5.3333` (`KLD 0.0302`, max `4.15` vs `q8_0` `3.29`).
  - `-ub` sweep (`47_afda5d8`, `nvfp4` KV, `pp4096`): `27B NVFP4` `ub 1024/2048/4096 = 432.01 / 438.53 / 428.00 t/s` (`2048` peak); `Qwen3.6 MoE` `ub 1024/2048 = 1918.77 / 2073.80 t/s` (`+8.1%`).
  - **Dead-ends verified & reverted during `47_afda5d8` pass**:
    1. `q8_0_gemv_n1_hfma2_sm60` for MoE (`MUL_MAT_ID`, 134/134 pass): `Qwen3.6` `+0.1%`, `Qwen4` `-4.7%` (extra `q_pack_y16` launch overhead on small expert `K/M`).
    2. `iq4xs_gemv_n1_hfma2_sm60` (`PRMT` LUT, 71/71 + 25/25 pass): `27B Q4_K_XL` `34.79 -> 33.54 t/s` (`-3.6%`, `PRMT` ALU-bound vs `57.6 us` stock MMVQ).
    3. Lifting `q8_0_row_mmvq_sm60` `ne01 <= 512` cap: `27B NVFP4` `41.16 -> 40.23 t/s` (`-2.27%`, 4 warps/row `__syncthreads()` hurts large `M`).
    4. `fp4_gemv_gate_pack_hfma2_sm60` `__launch_bounds__(256, 4)` (`77R -> 64R`, `STACK:0`, warp epilogue): `42.85 -> 41.96 t/s` (`-2.07%`, less `LDG` ILP); batched `LDG`-ILP at `77R` + `ops4` `ssm_beta/alpha` pair fusion: `+0.14%` on `27B`, `-0.30%` on `Qwen3.6` (noise).
- **Tensor-split `meta` events (`h_nextn_dev`) + `fast_async_host_input` (`0506ace3d` / `48_0506ace`, KEPT)**:
  - **Root causes (`nsys` on `2xP100 Qwen4-35B-A3B-UD-Q4_K_XL` `-sm tensor`, `nvfp4` KV, `MTP n=2`)**: (1) `ggml_backend_meta_device_iface` lacked `event_new/free/synchronize` and `event_record/wait` (`.events = false`), causing `h_nextn_dev_alloc()` to fail ("the device has no events") and bounce `h_nextn` (`98 KB`/`32 KB`) D2H+H2D on every MTP step. (2) `ggml_backend_sched_new` had `&& !ggml_backend_is_meta(backends[b])` on `fast_async_host_input`, forcing ~30 small CPU->GPU input copies per graph through `ggml_backend_synchronize` + sync `ggml_backend_tensor_copy` (`8,408` `cudaStreamSynchronize` in 750 ms = `4.55 ms` dead GPU idle/cycle).
  - **Fixes**: Implemented `event_new/free/synchronize/record/wait` + `.events = true` + `.fast_async_host_input = true` + sync fallback in `ggml_backend_meta_set_tensor_async` (`ggml-backend-meta.cpp`), removed `!ggml_backend_is_meta` guard (`ggml-backend.cpp`), added `ggml_cuda_set_device(cuda_ctx->device)` in `ggml_backend_cuda_set_tensor_async` (`ggml-cuda.cu`).
  - **Results (`2xP100`, `-sm tensor`, `nvfp4` KV, `47_afda5d8 -> 48_0506ace`)**:
    - `nsys` (`Qwen4 Q4_K_XL MTP n=2`, 750 ms steady window): `cudaStreamSynchronize` `8,408 -> 2,168` (`-74%`), GPU active `76.1% -> 80.6%`, inter-graph dead gaps `4.55 -> 2.59 ms/cycle` (`+6.9%` cycles/s), `h_nextn_dev` live on `Meta()` (`64.03 MiB`).
    - `Qwen4-35B-A3B-UD-Q4_K_XL`: `tg128 75.7 -> 76.4 (+1.0%)`, `pp3 146.4 -> 151.7 (+3.6%)`, `pp4 167.7 -> 171.6 (+2.3%)`, `MTP n=2` 3-run median `91.1 -> 93.0 t/s` (peak `96.9`).
    - `Qwen4-35B-A3B-UD-Q4_K_M`: `tg128 72.3 -> 75.5 (+4.4%)`, `pp3 139.1 -> 146.2 (+5.1%)`, `pp4 156.4 -> 164.7 (+5.3%)`, `pp512 1139.5 -> 1320.5 (+15.9%)`.
    - `Qwen3.8-27B-NVFP4`: `llama-bench` flat (`+/-0.3%`), `MTP n=3` `65.8 -> 66.9 t/s` (`+1.7%`, peak `70.0`).
  - **Dead-ends & sweeps verified during `48_0506ace` pass (REVERTED/KEPT DEFAULT)**:
    1. `ggml_backend_meta_buffer_cpy_tensor_n`: `0%` speedup (`cudaStreamSynchronize` unchanged at `8,408` -- syncs came from input copies, not GDN state copies). Reverted.
    2. `no_dp4a_gemv` `2x VMAD.S8 + 2x XMAD.S16` (`no_dp4a.cuh`): `27B Q4_K_XL` `+0.9..1.0%` (`pp2..8`), `27B-NVFP4` `0.0%`, `0.8B-Q8_0` `0.0%`, `Flash-Next` (`IQ4_NL/IQ3/IQ2`) `+/-0.5%`, **`Qwen4 Q4_K_XL` (MoE) `-2.7..-4.8%`** (register pressure in `mul_mat_vec_q_moe`). Reverted.
    3. `no-dp4a / half2` crossover sweep (`pp1..pp512`): `MIN_N=9` and `MMID_NEFF=4` remain optimal for both dense and MoE; `TILED_MAX=64` remains optimal for dense (`27B Q4_K_XL` `pp128`: `257.9` vs `244.6` at `128`), while MoE `Qwen4` gains `+6.4%` at `pp128` with `TILED_MAX=128` (`783.9 -> 833.8`). Kept global default `64` to avoid dense regression.
- **Multi-col `sm_60` `F16` HFMA2 MMVF + `sm_61` FP32 `nvfp4` KV `fattn-vec` (`208c65c30` / `49_208c65c`, `8e73c7952` / `50_8e73c79`, KEPT)**:
  - `mmvf.cu`: added `mul_mat_vec_f_mr_nc_sm60<ncols_dst=2..8>` (`0` spills, single `uint4` weight read across columns) + enabled `allow_fp16_acc` for `F16` fused GLU on `sm_60`; then relaxed `mr4_sm60` `ncols % 256 == 0` guard to `ncols >= 256 && ncols % elem_align == 0` (`8e73c7952`, fixing `ncols=320` fallback in `Flash-Next`). Gates: `MUL_MAT f16` 403/403 pass.
  - `fattn-common.cuh` + `fattn-vec.cuh`: enabled `flash_attn_ext_vec_hfma2` with `fp16_vec_acc=false` (register-only FP32 unpack + GQA `ncols2=2/4`, `H*2=0`, `STACK=0`) for `NV134` (`sm_61` P104-100) `nvfp4` KV. Gates: `FLASH_ATTN_EXT nvfp4` 7/7 on P100 and 7/7 on P104-100.
  - Results (`48 -> 49/50`): `2xP100 Qwen4-NVFP4` `pp3 94.5 -> 116.5 (+23.3%)`, `pp4 101.6 -> 142.0 (+39.7%)`, `pp8 123.9 -> 210.9 (+70.2%)`, `MTP n=2 55.4 -> 67.8 (+22.4%)`; `Qwen4 Q4_K_XL` `pp3..8 +4..6.5%`, `MTP n=2 92.2 -> 95.8 (+3.9%)`; `Flash-Next` `tg64 32.43 -> 42.53 (+31.1%)`; `P104-100 Qwen3.5-0.8B` `nvfp4` KV `tg128@d0 162.5 -> 170.5 (+5.0%)`, `tg128@d4096 131.5 -> 162.3 (+23.5%)`.
- **Shared-Y multi-col `sm_60` `Q4_K`/`Q5_K`/`Q6_K` small-N HFMA2 (`6de06f460` / `51_6de06f4`, KEPT)**:
  - `nv130-q-hfma2.cu`: added cooperative shared-memory `sYh`/`sYds` kernels `q5k_gemm_small_n_hfma2_sm60` (`Q4_K`/`Q5_K`, `n=2..8`) and `q6k_gemm_small_n_hfma2_sm60` (`Q6_K`, `n=2..6`) with fused GLU support. Gates: `Q4_K` 147/147, `Q5_K` 92/92, `Q6_K` 71/71 pass.
  - Results (`2xP100 -sm tensor`, `q4_0` KV): `27B UD-Q5_K_XL` `pp2 44.1->51.8`, `pp3 54.2->69.2`, `pp4 59.1->83.5 (+41.3%)`, `pp6 67.1->93.7 (+39.7%)`; `27B UD-Q6_K_XL` `pp2 46.2->51.1`, `pp3 59.1->69.3`, `pp4 67.4->84.6 (+25.6%)`, `pp6 72.1->86.0 (+19.2%)`.
- **VRAM recurrent rollback (`n_rs_seq`) for external `draft-simple` (`52_*`, KEPT)**:
  - `common/common.h`: added `COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE` to `need_n_rs_seq()`; `tools/server/server-context.cpp`: kept RAM checkpoint fallback when `ctx_dft` itself is recurrent (`COMMON_CONTEXT_SEQ_RM_TYPE_FULL`).
  - Eliminates per-step `199 MiB` GDN RAM checkpoint copy (`~48 ms/step`) for pure-Transformer external drafts (`nvidia/Llama-3.2-1B-Qwen3.8-27B-Draft` on `Qwen3.8-27B`): `Q5_K_XL` `19.8 -> 37.0 t/s` (`+13.5%` over `32.6` baseline), `Q6_K_XL` `~19 -> 36.6 t/s` (`+21.2%` over `30.2` baseline), `QAD-NVFP4` `42.6 -> 49.1 t/s` (`Q4`).
- **Vocab-sharded `Meta` GPU `top_k` + batched `Meta` buffer ops + CUDA pinned H2D staging ring (`53_*`, KEPT)**:
  - `ggml-backend-meta.cpp` + `llama-sampler.cpp` + `llama-context.cpp` + `llama-graph.cpp`: enabled vocab-sharded (`AXIS_0`) per-GPU `GGML_OP_TOP_K` + `GGML_OP_GET_ROWS` on `Meta` (copies `n_gpus*k` = `160 B` D2H instead of `1 MB` logits per MTP draft step, applies shard vocab offsets on `synchronize()`; skips `build_sampling()` on 0-element `t_logits`). Added batched `ggml_backend_meta_buffer_{get,set,cpy}_tensor_n`.
  - `ggml-cuda.cu` + `common.cuh` + `ggml-backend.cpp` + `llama-context.cpp`: added 4 MiB per-backend pinned host staging ring for `<= 64 KiB` `fast_async_host_input` (eliminates blocking `cudaStreamSynchronize` before graph launch), `llama_context::is_synced` guard, and device-side `ggml_backend_event_wait` for non-Metal `h_nextn` state sync.
  - Results (`2xP100 -sm tensor`, `nvfp4` KV): `nsys` `27B-QAD MTP n=3` steady window `cudaStreamSynchronize 4,431 -> 1,952 (-56%)`, `cudaMemcpyAsync 38.7 -> 13.9 ms (-64%)`, clean decode GPU0 active **`90.0%`**; `27B-QAD MTP n=3` (`--temp 0`, char-exact) `60.4 -> 61.5 t/s (+1.8%)` (`--temp 0.6 --top-k 20`: `72.3 t/s`); `Qwen4-Q5 MTP n=2` (`-n 512`) `96.0 -> 96.6 t/s (+0.6%)`.
  - Audited `Q5_K super4` repack on `sm_60` SASS (`nv130-q-hfma2.cu.o`, SKIPPED): `block_q5_K` (`176B = 11x16B`) already issues aligned `LDG.128` with identical 22-sector HBM2 traffic; actual `n=1` limiter (`64%` HBM2) is bit-unpack ALU (`4.56 B/inst`, `80R` / `37.5%` occ), not alignment.
  - Note -- `force p2p chipset` experiment (P2P disabled, `nvidia-smi topo -p2p r` = `NS`, `0` P2P memcpy vs `1,024` baseline) cost on `bins/53_4cd3f97` (`2xP100 -sm tensor`, `nvfp4` KV, `--temp 0 -n 256`): `27B-QAD NO_DRAFT ~43.0 -> 40.9 t/s (-4.9%)`, `27B-QAD MTP n=3 61.5 -> 59.5 t/s (-3.3%)`, `Qwen4-Q5 MTP n=2 94.3 -> 87.3 t/s (-7.4%)`.
- **2026-12-14 -- Meta `top-k` prefix backend sampling + exact shard merge (`54_*`):**
  - `src/llama-sampler.cpp` + `src/llama-context.cpp`: generalized Meta (`SPLIT_MODE_TENSOR`) backend sampling from single-`top-k` chains to any chain starting with optional `empty` no-op samplers followed by `top-k` (stopping Meta offload after `top-k` so `top-p`/`min-p`/`temp`/`dist`/`greedy` run on CPU over `k` candidates instead of `248k` logits D2H); added exact `std::partial_sort` merge-trim in `llama_context::synchronize()` (`n_shards * k -> k` descending logit, tie-break by smaller token id).
  - Verified A/B (`2xP100 -sm tensor`, `nvfp4` KV, `-n 256`, 2 runs each): `27B-QAD MTP n=3 --temp 0` `70.8 -> 72.5 t/s (+2.4%, 100% char-exact)`, `27B-QAD MTP n=3 --temp 0.6 --top-k 20 --seed 42` `67.8 -> 68.9 t/s (+1.6%, 100% char-exact)`, `Qwen4-Q5 MTP n=2` `106.9 -> 108.2-109.2 t/s`.
  - Tested & reverted `q5k_gemv_n1_hfma2_sm60` `__launch_bounds__(64, 16)` + 1-row streaming (`80R -> 64R`): `ROWS=2` (`REG:64 STACK:0`) gave `0.0%` (`74.0 vs 74.0 t/s` on `Qwen4-Q5 NO_DRAFT`), while `ROWS=4`/`HAS_GATE` spilled `STACK:80/56` -- confirmed `Q5_K n=1` is not occupancy-limited at `37.5%` on `sm_60`.
- **2026-12-14 -- SM60/SM61 silent-fallback sweep (Waves 1-3, `55_*`):**
  - `fattn.cu:1112` + `fattn-vec.cuh:1430`: raised `fattn-vec` `Q->ne[1]` cap from `2 -> 8` on `sm_60/sm_61` for quantized KV (eliminates full-KV FP16 dequant + `fattn-tile` on every MTP verify step across all 3 models, reusing existing zero-spill `ncols1=2` grid tiling); enabled `q8_kv || f8_kv` GQA head-sharing on `P104` (`sm_61`).
  - `nv-pad.cuh:62` + `mmvq.cu:1791` + `nv130-q-hfma2.cu`: enabled `Q4_K`/`Q6_K` MoE `n_tokens = 1..8`, `Q6_K` dense `N = 7..8`, lowered MoE `min_neff = 1` for `n_tokens > 8` (eliminates `mmq` + `unrepack` thrashing), relaxed `super_q6_K_x4` guard to `ne00 % 256 == 0 && ((ne00/256)*ne01) % 4 == 0`, added specialized `q6k_gemv_sb1_hfma2_sm60` (`REG:48/56 STACK:0`, 8 lanes/row, 100% active lanes for TP-sharded `ne00 = 256` `down_proj`), and enabled `q8_0_gemm_hfma2_small_n_sm60` at `N=1` for `M >= 1024` (`REG:38 STACK:0`).
  - Verified A/B vs `bins/54_32158a4` (`--temp 0 --backend-sampling -n 256`):
    - `Qwen4-Q5 MTP n=2 (2xP100)`: **`109.4 -> 119.2 t/s (+9.0%)`**, `pp 112.6 -> 122.2 (+8.5%)`; `NO_DRAFT`: `74.7 -> 77.5-79.4 t/s (+3.7..5.9%)`, `pp 136.5 -> 151.7 (+11.1%)`; `llama-bench` (`-p 512,2048 -n 128`): **`pp512 = 1099.5 t/s`**, **`pp2048 = 1052.6 t/s`**, `tg128 = 76.0 t/s`.
    - `P104 Qwen4-Q5 MTP n=4 (q8_0 KV)`: **`39.6 -> 41.3 t/s (+4.3%)`**.
    - `Flash-Next-Coder MTP n=3 (3 GPU)`: **`38.6 -> 40.7 t/s (+5.4%)`**, `pp 86.1 -> 91.7 (+6.5%)`.
    - `27B-QAD MTP n=3 (2xP100)`: **`72.8 -> 73.4-74.0 t/s (+0.8..1.6%)`** (`~4k` ctx: `67.4 -> 68.0`, zero FP16 KV scratch).
  - `nsys` verified on both `27B-QAD MTP3` and `Qwen4-Q5 MTP2`: **0** stock `mmvq`, **0** stock `mmq`, **0** `fattn-tile`, **0** `k_unrepack_*` in top-20 kernels; `gated_delta_net_small_n_f2_sm60` already active (Wave 4 skipped).
- **2026-12-14 -- Zero-spill `sm_60` kernels + 1-row/CTA `F16` HFMA2 + full VRAM-resident MTP (`56_*`):**
  - `topk-moe.cu`: replaced dynamic `wt[]`/`selection_wt[]`/`output_weights[]` register-array indexing with `#pragma unroll` select loops (`STK 64..144 -> 0` on 256/512-expert MoE).
  - `nv130-q-hfma2.cu`: relaxed `__launch_bounds__` on `q6k_gemm_small_n_hfma2_sm60` (`BN >= 6 ? 2 : 4`) and `q5k_gemm_small_n_hfma2_sm60` (`BN >= 5 ? 3 : 4`) (`STK 16..216 -> 0`); set `q8_0_try_gemm_small_n_sm60` `min_m = (ne11 == 1 && !has_gate) ? 1024 : 256` (unlocks fused `Q8_0` `ffn_gate_shexp + ffn_up_shexp` GLU at `N=1`).
  - `nv130-norm-fp4.cu`: added strided `gate` (`gate_s1 = gate->nb[1]/4`, overlap check) to `shexp_tail_f32` (enables fusion for all `N > 1` MTP verify & PP512).
  - `common.cuh`: raised CUDA host staging ring `HOST_STAGE_CAP 4 -> 16 MiB` and `HOST_STAGE_MAX_CPY 64 KiB -> 4 MiB` (eliminates pageable `KQ_mask` H2D stalls).
  - `mmvf.cu`: added 1-row/CTA 4-warp `HFMA2` kernel `mul_mat_vec_f_row_nc_sm60<1..8>` (`REG 64..106, STACK 0`) for `nrows < 896 && ncols >= 1024` (fixes `Flash-Next` `F16` `hc_down` `23.3%` / `74 GB/s` occupancy collapse and `Qwen4` `indexer`).
  - `ggml-backend-meta.cpp` + `llama.h` + `llama-context.{h,cpp}` + `common/speculative.cpp`: implemented `ggml_backend_meta_cpy_tensor_async` for `MIRRORED` tensors/views, expanded `h_nextn_dev` (`n_batch + 2*n_seq_max`), added `llama_copy_embeddings_nextn_rows`, and wired `ctx_dft` + `pending_h` to stay 100% in VRAM via async D2D copies.
  - Verified A/B cumulative vs `bins/55_f1957b7` (`2xP100 -sm tensor`, `nvfp4` KV, `llama-bench -r 3` & `llama-cli --temp 0 --backend-sampling -n 256`, `spills=0`, `MUL_MAT q5_K 92/92`, `f16 403/403`, `100%` char-exact):
    - `Qwen4-Q5`: `pp3 162.02 -> 172.40 t/s (+6.41%)`, `pp512 1093.94 -> 1247.66 t/s (+14.05%)`, `tg128 76.25 -> 79.16 t/s (+3.82%)`; live `MTP n=2`: `pp 97.0 -> 106.9 (+10.2%)`, `tg 85.2 -> 87.4 (+2.6%)`.
    - `Flash-Next 118B-A3B`: `pp3 69.22 -> 82.56 t/s (+19.27%)`, `pp4 81.43 -> 92.28 t/s (+13.32%)`, `pp512 580.80 -> 625.65 t/s (+7.72%)`, `tg64 41.08 -> 41.96 t/s (+2.14%)`; live `MTP n=3`: `2xP100 tg 36.7 -> 38.3 (+4.4%)`, `3-GPU tg 31.5 -> 32.5 (+3.2%)`.
    - `27B-QAD`: `pp4 116.48 -> 116.80 (+0.27%)`, `tg128 42.57 -> 42.59 (+0.05%)`, `MTP n=3 68.8 -> 68.8`.
  - **Dead-ends verified & reverted during `56_*` pass**:
    1. `fp4_gemm_pair_h2_sm60` `KU=2` (`128` sub-blocks/barrier, `nv130-fp4.cu`): doubled SMEM `9.2 -> 18.4 KB` (> `16 KB` 4-CTA/SM ceiling on GP100's 64 KB SMEM), dropping occupancy `4 -> 3` CTAs/SM and regressing `27B-QAD` `pp2..pp4` `-1.69%..-3.17%`. Reverted.
    2. `Q5_K [8..4]` shift cut (`no_uint5x8_q5k_to_half2x4_sub_b4_raw`): keeping 4 live per-lane shift regs instead of 1 blew the 80-reg budget, causing `STK=16` on `q5k_gemv_n1_hfma2_sm60<2,true>` and regressing `Qwen4 tg128` `79.75 -> 78.66 t/s`. Reverted.
- **2026-12-14 -- `Flash-Next` `F16` `K=320` `hc_up_pre` + `P104` `dp4a` `hc_up_pre` `BN=1..5` (`57_*`):**
  - `nv130-norm-fp4.cu`: added `f16_hc_up_pre_hfma2_sm60<BN=1..4, WRITE_Q8>` (fuses `F16` `hc_up` `[320, 10240]` + `DSV4_HC_PRE` + `Q8_1` pre-pack on `sm_60`, `spills=0`) and templated `q8_0_hc_up_pre_q8_1<BN=1..5, HAS_LO_Q8, WRITE_Q8>` (`dp4a` multi-token verify on `sm_61` P104, `spills=0`).
  - Verified A/B vs `bins/56_9345108` (`--temp 0 --backend-sampling -n 256`, `spills=0` on `sm_60` & `sm_61`):
    - `Flash-Next 118B-A3B` (`2xP100 -sm tensor`, `llama-bench -r 3`): `pp3 80.55 -> 84.11 (+4.42%)`, `pp4 90.28 -> 94.50 (+4.67%)`, `tg64 41.22 -> 42.67 (+3.52%)`; live `MTP n=3`: `50.9 -> 52.6 t/s (+3.3%)`.
    - `Flash-Next 118B-A3B` (`3-GPU -dev CUDA2,CUDA0+CUDA1 -sm layer -ts 5,26`, `MTP n=3`): `pp 76.1 -> 78.6 (+3.3%)`, **`tg 45.7 -> 47.6 t/s (+4.2%)`**.
    - `P104 Qwen4-Q5 MTP n=4` (`q8_0` KV, `--moe-cache-mib 1900`): **`tg 37.2-37.9 -> 43.6-43.8 t/s (+15.6..17.2%)`**.
  - **Dead-end verified & reverted during `57_*` pass**: `f16_hc_down_scale_silu_sm60` (converting `Y` `float4 -> half2` and flushing to `float` every 8 elems was slower than `mul_mat_vec_f_row_nc_sm60`, regressing `Flash-Next` `pp3/pp4` `-1.7..-1.9%` and `3-GPU` `-7.2%`). Reverted.
- **2026-12-14 -- Fused `NVFP4` KV `ROPE + VIEW + SET_ROWS` (`+ RMS_NORM + MUL`) (`58_*`):**
  - `fusion.cu` + `rope.cu`: enabled `GGML_TYPE_NVFP4` in `ggml_cuda_should_fuse_rope_set_rows` (`n_offs == 0, ne0 % 64 == 0, ne0 <= 1024`) and added `rope_set_rows_nvfp4_f32` (unified SMEM RoPE + 1-warp-per-`block_nvfp4` quantizer bit-identical to `k_set_rows_nvfp4_warp`, `spills=0` on `sm_60` & `sm_61`, `27B_MTP3` 100% char-exact).
  - Warm interleaved `ABAB` vs `bins/57_db40e5a`: `27B-QAD` `pp4 116.55 -> 116.62 (+0.06%)`, `tg128 42.56 -> 42.53 (-0.07%)`; `Qwen4-Q5` `pp3 172.28 -> 172.55 (+0.15%)`, `tg128 79.56 -> 79.34 (-0.28%)` (neutral on short ctx, removes separate K-cache `set_rows` launches + intermediate F32 write).
  - **Dead-end verified & reverted (`02ca565de`)**: `mul_mat_vec_f32_warp_nc` (`mmvf.cu`, 1 warp/row `float4`): initial un-warmed A/B looked positive due to cold-start bias; warm `ABAB` showed `-1.14%` regression on `Qwen4 tg128` (`79.60 -> 78.69 t/s`) vs stock 8-warp/row `mul_mat_vec_f`. Reverted.
- **2026-12-14 -- `NVFP4` `fp4_gemm_pair_h2_sm60` + `N=1` `half2` overhaul + `F16` `nrows >= 16` (`59_*`):**
  - `nv130-fp4.cu`: overhauled `fp4_gemm_pair_h2_sm60` with zero-`XMAD` incremental row/Y pointers, branchless SWAR 2x`UE4M3->half2` unpack (`fp4_ue4m3x2_to_h2_sel`), `#pragma unroll` conflict-free SMEM `Y` load, aliased `s_glu_out`, 8-lane `__shfl_xor_sync` + coalesced `half2` `PACK_GLU` epilogue (`fp4_pack_glu16_warp_sm60`), `PF1=1` unlocked on `BN=4 HAS_GATE=true` at `REG=64, STACK=0`, and `h2_rpw=2` for `M <= 8192` (`M=5120` grid `160 -> 320` CTAs, eliminating SM underfill); overhauled `N=1` (`fp4_gemv_hfma2_sm60<true, *, true>`, `fp4_gemv_gate_pack_hfma2_sm60` at `__launch_bounds__(256, 3)` `80R/0` spills, `fp4_gemv_splitk2_hfma2_sm60`) with zero-`XMAD` pointers, `fp4_dot16_eo_h2`, SWAR `UE4M3->half2`, and warp-shuffle `PACK_GLU`.
  - `mmvf.cu`: lowered `mul_mat_vec_f_row_nc_sm60` `nrows` floor to `>= 16` (`ncols_dst = 1..8`, routes `27B-QAD`'s `3,648` `nrows=24` `F16` GDN projection calls out of stock `mul_mat_vec_f`).
  - Gates: `STACK=0` on `nv130-fp4.cu.o` and `mmvf.cu.o` (`sm_60` & `sm_61`); `test-backend-ops` `MUL_MAT nvfp4` **`92/92` PASS**, `f16` **`403/403` PASS**.
  - Warm symmetric `ABCCBA` / `ABBA` vs `bins/58_84cf00d` (`2xP100 -sm tensor`, `nvfp4` KV, `27B-QAD`):
    - `llama-bench` (`-r 3` x 2): `pp2 72.83 -> 75.77 (+4.03%)`, `pp3 96.51 -> 101.61 (+5.29%)`, **`pp4 115.62 -> 121.99 (+5.51%)`**, **`tg128 42.67 -> 43.33 (+1.55%)`**.
    - Live `llama-cli MTP n=3` (`--temp 0 --backend-sampling -n 256`): `PY_LRU` **`78.65 -> 81.50 t/s (+3.62%, 1040/1040 char-exact)`**, `CUDA_P2P` **`61.70 -> 68.90 t/s (+11.67%)`**.
  - **Dead-ends verified & stripped during `59_*` tournament**:
    1. `NWARPS=4` (`128`-thr, `79-80R` = `6` CTAs/SM = `768` thr/SM) & `PF=2` (`8 B` spill): slower than `256`-thr `PF=1` (`1024` thr/SM, `pp4 -0.52%..+1.69%` vs `+5.51%`).
    2. Fire-and-forget `RED.E.ADD.F32` Split-K on `M=3072/5120` (`MODE_2/3`) & `N=1 splitk2 <= 320`: regressed `pp4` `+5.20% -> +3.67% / +2.50%` and `tg128` `-5.7..-6.1%` (extra `cudaMemsetAsync` + doubled `Y` reads + atomic overhead).
    3. Zero-SMEM L1/TEX `Y`-streaming (`fp4_gemm_pair_nosmem_h2_sm60`, `MODE_4`): `-27.8%..-46.0%` (`Y` thrashing L1/TEX + `y_d` FP32->FP16 repeated per row).
    4. `__launch_bounds__(256, 4)` on `fp4_gemv_gate_pack_hfma2_sm60`: `tg128` `42.68 -> 41.85 (-1.95%)` vs `43.33 (+1.55%)` at `(256, 3)` (`80R`, preserving `LDG` ILP).
- **2026-12-14 -- `sm_61` `q8_0_hc_up_pre_q8_1` `LO_ROW_BLOCKS` stride bugfix + full MTP-`n` re-sweep (`60_*`):**
  - `nv130-norm-fp4.cu`: fixed `q8_0_hc_up_pre_q8_1<BN >= 2, HAS_LO_Q8=true>` reading `lo_q8` at stride `t * 8` instead of `MATRIX_ROW_PADDING / QK8_1` (`16` blocks/token in `ctx.q8_1_cache`), which corrupted tokens `t >= 1` on `sm_61` (`P104-100`) during MTP verify (`57_db40e5a` P104 `+16%` was an artifact of corrupted greedy output; fixed `n=3` is `100%` char-exact `1158/1158` vs `NV_OPT_ACT_Q8=0`, `STACK=0` on `sm_60`/`sm_61`).
  - Clean warm MTP-`n` sweep on `59/60` (`--temp 0 --top-k 1 --backend-sampling -n 256`, `CODE / PROSE`, avg t/s):
    - `27B-QAD` (`2xP100 -sm tensor`, `nvfp4` KV): `n=1 64.8/60.9 (62.9)`, `n=2 76.2/69.2 (72.7)`, **`n=3 81.1/69.2 (75.2)`**, `n=4 74.9/58.4 (66.7)` -> **best `n=3`**.
    - `Qwen4-Q5` (`2xP100 -sm tensor`, `nvfp4` KV): `n=0 78.4/77.1 (77.8)`, `n=1 93.2/84.6 (88.9)`, **`n=2 108.1/82.9 (95.5)`**, `n=3 103.5/82.2 (92.9)`, `n=4 94.7/66.3 (80.5)` -> **best `n=2`**.
    - `Flash-Next 118B-A3B` (`3-GPU CUDA2,CUDA0+CUDA1 -sm layer`, `nvfp4` KV): `n=1 46.7/41.9 (44.3)`, **`n=2 47.7/41.0 (44.4)`**, `n=3 45.7/35.5 (40.6)`, `n=4 41.5/31.0 (36.3)` -> **best `n=2`** (ties `n=1`, wins code).
    - `P104 Qwen4-Q5` (`CUDA2`, `-ot exps=CPU --moe-cache-mib 1900`, `q8_0` KV): `n=0 32.6/31.6 (32.1)`, `n=1 39.9/36.6 (38.3)`, **`n=2 43.2/36.5 (39.9)`**, `n=3 39.4/31.9 (35.7)`, `n=4 38.3/30.1 (34.2)`, `n=5 35.6/27.2 (31.4)` -> **best `n=2`**.

- **2026-12-14 -- Lockstep P2P AllReduce zero-CPU-sync + MTP dual-scheduler (`sched_no_out`) & Meta 2-UID cache (`61_*`):**
  - `allreduce.cu`: removed host-blocking `ggml_cuda_ar_acquire_slot()` (`cudaEventSynchronize` 4824 -> 0 per 64 tokens) on the 2-slot lockstep direct-P2P FP16 path (`ev_pool[peer][slot_prev].app` already guarantees peer consumed `slot` from AR `N-2`).
  - `llama-context.h/cpp` + `ggml-backend-meta.cpp`: dedicated `sched_no_out` for `LLAMA_CONTEXT_TYPE_MTP` (`n_outputs == 0` catch-up) + 2-slot UID cache in `ggml_backend_meta_context`, stopping per-cycle `ctx_dft` graph rebuild/realloc thrashing (`StreamSync 354 -> 284` per 64 tokens).
  - Warm `ABBA` vs `60_a634afc` (`2xP100 -sm tensor`, `nvfp4` KV, `150 W`):
    - `Qwen4-Q5` `MTP n=2`: `CODE` **`115.00 -> 121.30 t/s (+5.48%)`**, `PROSE` **`88.80 -> 93.50 t/s (+5.29%)`**; `llama-bench` `tg128` `79.62 -> 80.03 t/s (+0.52%)`, `pp4` `201.49 -> 201.46 t/s`.
    - `P104 Qwen4-Q5` (`--moe-cache-mib 1900 --moe-cache-cpu-share 1.00`, `MTP n=2`): **`40.35 -> 42.25 t/s (+4.71%)`**.
    - `27B-QAD` (`150 W` vs `250 W` PL check): `pp512 432.69 -> 453.23 (+4.75%)`, `pp4 123.86 -> 125.31 (+1.17%)`, `tg128 43.67 -> 43.64 (-0.07%)`, `MTP n=3 CODE 85.30 -> 87.00 (+1.99%)` (peak `191.5 W`, `1227 -> 1328 MHz`).
  - Reverted dead-end: `q5k_gemm_small_n_hfma2_sm60` / `q6k_gemm_small_n_hfma2_sm60` pointer-hoisting increased register pressure and regressed `Qwen4-Q5` `pp2..pp4` by `-0.52..-1.11%`.

- **2026-12-14 -- MoE `sm_60` HFMA2 completion (`q5k_gemv_sb1` + in-CTA SMEM Y-pack + fused `IQ4_XS` + `IQ2_S`/`IQ3_XXS`/`IQ3_S`/`Q2_0` PP512) + MTP CPU-sampling crash fix (`62_*`):**
  - `src/llama-context.h`, `src/llama-context.cpp`: per-scheduler `gf_res_prev_active[2]` + `last_gf_sched_idx` gating cross-scheduler graph reuse on `ggml_backend_sched_get_n_splits(active_sched) == 1` -- fixes `GGML_ASSERT(bcj.nodes[slot][i])` in `ggml-backend-meta.cpp` when CPU sampling (`--reasoning-budget`) splits graphs across Meta/CPU.
  - `ggml/src/ggml-cuda/nv130-q-hfma2.cu`, `nv130-q-hfma2.cuh`:
    - Added `q5k_gemv_sb1_hfma2_sm60` (`8` lanes/row, `8` rows/CTA, `100%` active lanes vs `25%` in generic `q5k_gemv_n1` on TP-sharded `K=256` `ffn_down_exps`).
    - Moved `Y` packing into `640B` in-CTA SMEM for both `q5k_gemv_sb1_hfma2_sm60` and `q6k_gemv_sb1_hfma2_sm60` (eliminates `q_pack_y16_sm60` launches on `n_sb == 1`).
    - Added fused `gate+up` `IQ4_XS` MoE `mul_mat_id` `N=1..8` (`iq4_gemv_warp_hfma2_sm60<2, true, true>`) and tiled `q_hfma2_tiled_mmid_sm60` / `q_hfma2_load_tile_w` support for `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `Q2_0`.
  - Gates: `STACK:0` on `sm_60` & `sm_61`; `test-backend-ops` `MUL_MAT` & `MUL_MAT_ID` PASS on `q4_K`, `q5_K`, `q6_K`, `iq4_xs`, `iq2_s`, `iq3_xxs`, `iq3_s`, `q2_0`; `llama-server` `27B-QAD` `3859`-tok prompt + `reasoning_budget` PASS.
  - Warm `ABBA` vs `bins/61_2207fbd` (`2xP100 -sm tensor`, `nvfp4` KV, `150W`):
    - `Qwen4 UD-Q4_K_M`: `tg128` **`75.48 -> 81.25 t/s (+7.64%)`**, `pp4` **`175.93 -> 203.83 (+15.86%)`**, `MTP2 CODE` **`82.90 -> 93.90 (+13.27%)`** (now faster than `UD-Q5_K_XL`).
    - `Qwen4 UD-Q5_K_XL`: `tg128` **`79.03 -> 81.06 t/s (+2.58%)`**, `pp4` **`195.47 -> 200.70 (+2.68%)`**.
    - `Flash-Next Coder Q4_K_M`: `pp512` **`600.50 -> 741.53 t/s (+23.48%)`**, `pp4` **`93.01 -> 95.09 (+2.24%)`**, `tg128` **`43.32 -> 43.84 (+1.21%)`**.

- **2026-12-14 -- Pipelined `q_hfma2_tiled_mmid_sm60` (`BN=32` + SB cache + double-buffered SMEM + `LDS.128` `sY`) & HC `half2` pre-pack (`63_*`):**
  - `ggml/src/ggml-cuda/nv130-q-hfma2.cu`:
    - Double-buffered `sW[2][64][17]` + `sY[2][BN][20]` in `q_hfma2_tiled_mmid_sm60` (1 `__syncthreads()` per `b32` instead of 2, keeping `CAP4` `16384B` dynamic SMEM cap).
    - Added software-pipelined register super-block cache (`q_hfma2_sb_cache`: `LDG.128` `hdr`/`qs`/`qh` hoisted across `b32` for `Q4_K`/`Q5_K`, `uint2` for `Q6_K`, hoisted scales/prefetch for `IQ4_XS`/`IQ4_NL`/`IQ3_S`/`IQ3_XXS`/`IQ2_S`) issued ahead of the `HFMA2` loop, `LDS.128` broadcast reads on `sY`, and `bn = (n_eff < 16) ? 16 : 32` (`BN=32` at `pp512`).
    - Total `q_hfma2_tiled_mmid_sm60` on `Qwen4 UD-Q4_K_M` `pp512`: **`250.3 -> 191.8 ms (-23.4%)`** (`Q5_K gate+up -35.7%`, `Q5_K down -25.1%`, `Q4_K gate+up -24.5%`, `Q6_K down -22.5%`).
  - `ggml/src/ggml-cuda/nv130-norm-fp4.cu`:
    - Replaced unused `sm_60` `block_q8_1` write in `dsv4_hc_post_rms_norm_mul_q8_1_f32` with pre-packed `hc_y_h2_blk` (`80B`/block tagged `GGML_TYPE_COUNT` in `q8_1_cache`) consumed directly by `q8_0_hc_down_scale_silu_packed_sm60` (eliminates 260x redundant `Y` packing: `pp4` `22.15 -> 16.80 us` `-24.2%`, `tg` `9.69 -> 9.32 us` at P100 launch+HBM2 floor).
    - Refined `sm_60` `can_q8` consumer check in `ggml_cuda_try_hc_up_pre_q8_1` so MoE `hc_ffn_up` (40 layers) skips dead `WRITE_Q8` and launches `grid = n_embd / 8` (`256` CTAs, eliminating the 8-SM tail wave: `11.20 -> 10.39 us`). Note: `__frcp_rn`/`__expf` on `sm_60` expanded into 26 `SYNC` branches (`17.5 -> 26.7 us` on `BN=4`), reverted to standard `1.0f / (1.0f + expf(...))`.
  - Gates: `372/372` checked kernels `STACK:0` (`sm_60`+`sm_61`+`sm_75`), `test-backend-ops` `MUL_MAT_ID` `292/292` (all 9 MoE quants) + `MUL_MAT` `q8_0` `127/127` PASS, greedy coherence verified on `Qwen4` and `Flash-Next` (`100%` char-exact on `Flash-Next`).
  - Warm `ABBA` vs `bins/62_147e05a` (`2xP100 -sm tensor`, `nvfp4` KV, `150W`, warm `A2 -> B`):
    - `Qwen4 UD-Q4_K_M`: `pp512` **`1342.91 -> 1455.68 t/s (+8.40%)`**, `pp2048` **`1281.44 -> 1390.63 (+8.52%)`**, `pp4` **`203.81 -> 207.04 (+1.58%)`**, `tg128` **`81.55 -> 81.92 (+0.46%)`**.
    - `Qwen4 UD-Q5_K_XL`: `pp512` **`1257.26 -> 1435.17 t/s (+14.15%)`**, `pp2048` **`1208.75 -> 1372.01 (+13.51%)`**, `tg128` **`81.27 -> 81.48 (+0.27%)`**.
    - `Qwen4 UD-Q6_K_XL`: `pp512` **`1186.63 -> 1417.44 t/s (+19.45%)`**, `pp2048` **`1151.26 -> 1355.97 (+17.78%)`**, `tg128` **`80.76 -> 81.19 (+0.53%)`**.
    - `Flash-Next Coder Q4_K_M`: `pp512` **`747.15 -> 759.48 t/s (+1.65%)`**, `pp2048` **`723.57 -> 737.16 (+1.88%)`**, `tg128` `43.92 -> 43.79 (-0.30%)`.
    - `27B-QAD (NVFP4)`: `pp512` `429.31 -> 429.24 (-0.02%)`, `tg128` `43.88 -> 43.89 (+0.02%)`.

- **2026-12-15 -- Meta flat hash maps + shared per-GPU `cgraph` hash + `-sm tensor` GDN prologue / `F16` pair fusion (`64_*`):**
  - `ggml/src/ggml-backend-meta.cpp`:
    - Replaced `std::map` (`split_state_cache` and `simple_tensors`) with generation-cleared open-addressing `meta_flat_map` (`std::array<ggml_tensor *, GGML_BACKEND_META_MAX_DEVICES>` values, zero per-tensor heap allocs), eliminated redundant double container lookup in `ggml_backend_meta_buffer_simple_tensor`, replaced `std::set` `used_buffers` and per-AllReduce `std::vector` with stack/flat storage, and reused a re-entrant `thread_local` warm stack.
    - Replaced per-subgraph full-size `ggml_cgraph` allocations (`258 x 196 KB = 51 MB`) with one `shared_cgraph[slot]` per backend + lightweight `cgraph_view` slices (`2` `ggml_hash_set_reset` calls instead of `258`). Total Meta rebuild on graph shape flip (`n_tokens` / `n_kv` change): `27B-QAD` `20.8 -> 12.1 ms (-42%)`, `Qwen4` `24.8 -> 15.6 ms (-37%)`.
    - Ported `ggml_cuda_gather_gdn_prologue` and extended sibling pair `add_alloc_deps` to `GGML_TYPE_F16` / `GGML_TYPE_BF16`, enabling `f16_gemv_pair_sm60` on 100% of 48 GDN layers in `-sm tensor` (`mul_mat_vec_f_row_nc_sm60` `12,480 -> 0` calls, `f16_gemv_pair_sm60` `6,240` calls, `50.4 -> 30.1 ms` `-40.4%`).
  - Gates: `test-backend-ops` (`GATED_DELTA_NET`, `MUL_MAT`) `3/3` PASS; zero CUDA kernel edits (`STACK:0` preserved); greedy coherence verified (`100%` deterministic across repeats on `27B-QAD` & `Flash-Next`).
  - Warm `LD_LIBRARY_PATH`-isolated `ABBA` vs `bins/63_e970f1f` (`2xP100 -sm tensor`, `nvfp4` KV, `150W`, `--temp 0 --top-k 20 --backend-sampling` for MTP):
    - `27B-QAD (NVFP4)`: `tg128` **`43.87 -> 44.27 t/s (+0.91%)`**, `pp4` **`123.28 -> 124.37 (+0.88%)`**, `pp512` `430.01 -> 429.88 (-0.03%)`, `MTP3 code` **`63.50 -> 67.15 (+5.75%)`**, `MTP3 prose` **`66.00 -> 70.50 (+6.82%)`**.
    - `Qwen4 UD-Q4_K_M`: `tg128` **`81.98 -> 82.49 (+0.62%)`**, `pp512` `1455.74 -> 1456.28 (+0.04%)` (`pp2048 -ub 2048` `1798.5 t/s` on `cuBLAS`), `MTP2 code` **`107.10 -> 111.00 (+3.64%)`**.
    - `Flash-Next Coder Q4_K_M`: `tg128` **`43.75 -> 44.09 (+0.78%)`**, `pp512` `758.52 -> 757.98 (-0.07%)`, `MTP2 code` **`47.67 -> 49.07 (+2.94%)`**.
  - Dead-ends verified & discarded: (1) inline `WRITE_Q8_H2` in `hc_attn_up` (`+0.45 us/call`, `ffn_down_shexp` TP2 is `K=512`, warm ABBA `tg128 82.09 -> 81.94`, reverted); (2) raising `GGML_Q_HFMA2_TILED_MAX_N` above `96` (`cuBLAS` beats tiled warm by `+4.7%` at `pp512` and `+15.0%` at `pp2048 -ub 2048`); (3) `NV_OPT_AR_Q8=1` (`27B-QAD` PPL `4.7798 -> 4.7920`, rejected to keep lossless `FP16` P2P AllReduce).

- **2026-12-15 -- `NV130` `F32` small-N GEMV (`mul_mat_vec_f32_nc_sm60`, `N=1..8`) (`65_*`):**
  - `ggml/src/ggml-cuda/mmvf.cu`:
    - Added `mul_mat_vec_f32_nc_sm60<1..8>` (`1` row/CTA, `128` threads = 4 warps cooperating on `K`, `float4` `LDG.128`, `REG:63-64 STACK:0 LOCAL:0`) and extended `ggml_cuda_should_use_mmvf` for `GGML_TYPE_F32` on `NV130` (`src0_ne[1] <= 1024`) from `ne11 <= 3` to `ne11 <= 8` (`MMVF_MAX_BATCH_SIZE`), eliminating `cuBLAS SGEMM/SGEMV` fallbacks on MoE `F32` routers (`ffn_gate_inp [2048, 256]` + `ffn_gate_inp_shexp [2048, 1]`) at `N=4..8`.
    - `nsys` (`Qwen4 UD-Q4_K_M pp4`): `F32` router `30.28 ms (7.2%, cuBLAS gemmSN_TN + gemv2T) -> 12.12 ms (3.0%)` (**`-60.0%`**); `tg64`: `61.99 -> 57.86 ms`.
  - Gates: `STACK:0` across `sm_60`/`sm_61`/`sm_75`, `test-backend-ops MUL_MAT f32` `3/3` PASS, greedy coherence verified on `Qwen4 MTP2/MTP3`.
  - Warm `LD_LIBRARY_PATH`-isolated `ABBA` vs `bins/64_b2d1ba1` (`2xP100 -sm tensor`, `nvfp4` KV, `150W`):
    - `Qwen4 UD-Q4_K_M`: `tg128` **`82.52 -> 82.94 t/s (+0.51%)`**, `pp2` **`134.26 -> 135.10 (+0.62%)`**, `pp3` **`174.97 -> 177.63 (+1.52%)`**, `pp4` **`207.06 -> 215.87 (+4.25%)`**, `MTP2 code` **`104.45 -> 106.25 (+1.72%)`**, `MTP3 code` **`102.75 -> 109.25 (+6.33%, peak 113.3)`**.
    - `Flash-Next Coder Q4_K_M`: `pp4` `95.16 -> 95.24 (+0.09%)`, `tg128` `44.09 -> 44.05 (-0.08%)`.
  - Dead-end discarded: 4-warp `STG.128` `dequantize_block_q8_0_f16_sm60` in `convert.cu` (`26.57 -> 28.08 ms`, `pp512 -0.12%`, reverted cleanly -- 1-warp `dequantize_block_q8_0_f16` already saturates HBM2).

- **2026-12-16 -- `NV130` fused `gate+up+GLU` for `IQ2_S`/`IQ3_XXS`/`IQ3_S` MoE `N=1..8` (`67_*`):**
  - `ggml/src/ggml-cuda/nv130-q-hfma2.cu`:
    - Added `iq_dot_block_sm60<TYPE>` (shared SMEM LUT decode + branchless Core ALU signs + `no_dp4a` pre-unpacked Y dot) and `iq_gemv_glu_hfma2_sm60<TYPE, TOK_SHARED>`: `N=1` uses 2 gate/up warp-pairs per CTA (`128` threads, `CPA=2`, `RPB=2`, grid `ceil(M/4) x n_slots x 1`); `N=2..8` uses one warp per token computing BOTH gate and up (`block=(32,N)`, `RPB=2`, grid `ceil(M/2) x n_slots x 1`, shared SMEM LUT, no `s_gate`/end barrier). `REG:56-64` (N=1) / `64-80` (N>1), `STACK:0 LOCAL:0`.
    - Reuses `ctx.q8_1_cache` 2-slot LRU (same layout/key as `mmvq`) with `ctx.pool()` + `quantize_row_q8_1_cuda` fallback; fuses gate/up/GLU via existing `fusion.cu:3182` hook before the old `n_tokens<=8` early return; validates gate shape/stride/alignment, handles `id<0`/row bounds/non-zero `ids_stride`; non-fused `gate==nullptr` still falls back to stock MMVQ.
  - Gates: `cuobjdump` `STACK:0 LOCAL:0` on all 6 sm_60 instantiations; `test-backend-ops MUL_MAT_ID,GLU` `1516/1518` (only 2 pre-existing bf16 `wide_range=1` F16 overflow failures matching `42_88fab32`); Flash-Next PPL `-b 4 -ub 4` `4.2646 -> 4.2646`, `-b 8 -ub 8` `4.3529 -> 4.3529`; greedy `--temp 0` short+long coherent vs baseline and `NV_OPT_Q=0`; dense n=4 IQ perf vs `bins/65_052d86e`: IQ2_S `259.38 -> 214.80 us`, IQ3_XXS `275.47 -> 215.23 us`, IQ3_S `308.94 -> 239.24 us` (no SMEM LUT regression).
  - Warm `LD_LIBRARY_PATH`-isolated ABBA vs `bins/66_b3d6c6b` (`2xP100 -sm tensor`, `nvfp4` KV, `150W`, `-ot per_layer_token_embd=CPU`, `-p 4 -n 128 -r 3`):
    - `Flash-Next Coder Q4_K_M`: `pp4` `101.26 -> 101.55 t/s (+0.29%)`, `tg128` `44.36 -> 45.74 t/s (+3.10%)`.
  - Dead-ends discarded during tuning: (1) `grid.z=n_tokens` 2-warp pair at `N=4` (`pp4 -1.3%`, tg `+3.0%`); (2) CTA token loop to amortize LUT (`pp4 -2.05%`, IQ kernel `27.30 -> 28.37 ms`); (3) 2-warp token-shared `block=(32,2N)` (`pp4 -1.62%`); (4) microbench probe 4-lane IQ mapping only covered half the weights, so its speedup numbers are not trustworthy.

- **2026-12-16 -- `NV130` small-K sub-warp `MUL_MAT_ID` for `IQ4_NL`/`Q2_0` (`68_*`):**
  - `ggml/src/ggml-cuda/nv130-q-hfma2.cu`:
    - Added `q_hfma2_iq4nl_lut_s8_u32` and `iq_smallk_mmid_sm60<TYPE, NB>`: 4 lanes/row, 128 threads, 32 rows/CTA, cooperative 10-block (`NB=8/10/12` for runtime `K=256/320/384` after TP2 K split) Y preload into SMEM (`544-816 B`), gate-less `MUL_MAT_ID` entry before the `n_tokens<=8` fallback; reuses 2-slot `q8_1` LRU cache, validates 2B alignment/even strides and `K=256/320/384`, handles negative ids and strided ids; IQ4_NL uses signed `kvalues_iq4nl` table, Q2_0 matches vecdotq decode. `REG:46-61 STACK:0 LOCAL:0`.
    - `IQ4_NL` `N=1` stays on legacy MMVQ (new kernel slower there); `Q2_0` `N=1` and both types `N=2..8` use the new path.
  - Gates: `test-backend-ops MUL_MAT_ID,GLU` `1516/1518` (same 2 pre-existing bf16 `wide_range=1` failures); standalone vs real `vecdotq.cuh` functions max abs diff `<=6e-5` on `~20000`-scale outputs (relative `~3e-7`); live Flash-Next new-vs-old op max abs diff `<=1.2e-7` over 594 calls; greedy `--temp 0` long-32 tokens bit-identical, short code block identical and trailing continuation differs coherently at EOS; tiny PPL probes drift within chunk noise (`4.1257 -> 4.2570` at 2 chunks, `8.3107 -> 8.1027` at 8 chunks; opposite sign, stderr `~1.0`) due MoE top-k sensitivity.
  - Warm `LD_LIBRARY_PATH`-isolated ABBA vs `bins/67_6b87120` (`2xP100 -sm tensor`, `nvfp4` KV, `150W`, `-ot per_layer_token_embd=CPU`, `-p 4 -n 128 -r 3`):
    - `Flash-Next Coder Q4_K_M`: `pp4` `101.47 -> 107.98 t/s (+6.41%)`, `tg128` `45.68 -> 46.13 t/s (+0.97%)`.
  - Dead-end discarded: `IQ4_NL` `N=1` sub-warp (slower than generic MMVQ; gated off).

- **2026-12-16 -- `NV130` single-launch split-K `F16` GEMV for small-M dense `MUL_MAT` (`69_*`):**
  - `ggml/src/ggml-cuda/common.cuh`, `ggml-cuda.cu`, `mmvf.cu`:
    - Added per-stream split-K workspace/retire counter in `ggml_backend_cuda_context` (20-way split, `M<=4`, `N<=8`; zeroed once at context init; last retiring CTA reduces `WS -> D` and resets counter to 0, no per-call `cudaMemsetAsync`).
    - Added `mul_mat_vec_f16_splitk_sm60<N=2..8>` (`64` threads, `20` CTAs, all `M<=4` rows share Y loads, `half2` FMA accumulation, 2-warp shared reduction, `REG:48-112 STACK:0 LOCAL:0`); dispatch in dense `F16`/`F32` `ggml_cuda_mul_mat_vec_f` for `K>=4096`, `K%8==0`, `M=1..4`, `N=2..8`, 16B alignment, unit channel/sample dims, no fusion, `prec==UNDEFINED`.
  - Gates: `cuobjdump` `STACK:0 LOCAL:0`; `test-backend-ops MUL_MAT` `2883/2883` PASS; Flash-Next long greedy bit-identical, short coherent (EOS boundary differs); tiny PPL probe `4.1279 -> 4.2434` (same MoE routing sensitivity as step 2); standalone split-K vs generic max abs diff `0.053` on `~10` outputs (float accumulation order; backend NMSE pass).
  - Warm `LD_LIBRARY_PATH`-isolated ABBA vs `bins/68_9ee73a7` (`2xP100 -sm tensor`, `nvfp4` KV, `150W`, `-ot per_layer_token_embd=CPU`, `-p 4 -n 128 -r 3`):
    - `Flash-Next Coder Q4_K_M`: `pp4` `107.92 -> 109.04 t/s (+1.04%)`, `tg128` `46.15 -> 46.16 t/s (+0.03%)`.

- **2026-12-16 -- `NV130` IQ small-N GEMV follow-ups (`exp/own-streaming`, not merged):**
  - `ggml/src/ggml-cuda/nv130-q-hfma2.cu`:
    - Added `iq_prepare_lut_sm60<TYPE>` (16-byte `uint4` SMEM LUT copy, `alignas(16)` shared arrays) for the IQ2_S/IQ3_XXS/IQ3_S MoE gate+up kernels: real nsys IQ3_XXS `N=1` `93.5 -> 90.5 ms` (`-3.2%`), IQ2_S/IQ3_XXS `N=4` slightly lower; IQ3_S `N=1` flat.
    - Added `iq_gemv_glu_indep_hfma2_sm60<TYPE, RPB, NW, MAXT>` (one warp computes both gate and up for `RPB=2` rows; `NW=4` for `N<=4`, `NW=2` for `N=5..8`; `__launch_bounds__(NT*NW*32)`; `it/act/kv` loop shape matches the ptxas schedule (`REG:83`, hot-loop `DEPBAR 13`)). Dispatch only for `IQ2_S` (`N=1..8`); `IQ3_XXS`/`IQ3_S` stay on the paired-warp kernel because on production `M=256/384` splits the independent path regressed IQ3_S (`N=1` `57.7 -> 61.1 ms`) and IQ3_XXS `N>1`. Real nsys IQ2_S `N=1` `111.1 -> 107.1 ms` (`-3.6%`), `N=4` `10.7 -> 10.4 ms` (`-2.8%`).
    - Microbench dead-ends (`scratch/mb_iq_glu.cu`, `scratch/mb_iq_smallk.cu`): shfl-distributed IQ3 LUT `0.38-0.58x` (20/16 SHFL per lookup); direct `__ldg` LUT `0.87x` on IQ3_XXS/IQ3_S; `RPB=8`/looser launch bounds regress; smallk direct/register/shfl Y `0.5-0.96x`; IQ4_NL `TPB=64` won `+3-7%` at microbench `K=320` but lost on production `K=384`/`N=4` (`107 vs 74 us`) and enabling `IQ4_NL N=1` smallk regressed vs legacy MMVQ, so both reverted; `Q2_0` stays `TPB=128`.
  - Gates: `cuobjdump` `STACK:0 LOCAL:0` on `nv130-q-hfma2.cu.o`; `test-backend-ops MUL_MAT_ID,GLU` `1516/1518` (same 2 pre-existing bf16 `wide_range=1` failures); greedy `--temp 0` long output identical (excluding build/timing banner), short coherent (baseline itself varies across identical short runs on near-tie tokens).
  - Warm `LD_LIBRARY_PATH`-isolated ABBA vs pre-change `scratch/bin_base_7132679` (`2xP100 -sm tensor`, `nvfp4` KV, `150W`, `-ot per_layer_token_embd=CPU`, `-p 4 -n 128 -r 3`):
    - `Flash-Next Coder Q4_K_M`: `pp4` `109.03 -> 109.42 t/s (+0.35%)`, `tg128` `46.12 -> 46.14 t/s (+0.07%)`.

- **2026-12-16 -- tensor-split Meta backend sampling with logit-bias/penalties prefix (`exp/own-streaming`, not merged):**
  - `src/llama-sampler.cpp`: `llama_sampler_meta_supported` and `llama_sampler_chain_backend_init` now allow optional `logit-bias` and `penalties` samplers before `top-k` on Meta; Meta backend offload still stops after `top-k` and later samplers run on CPU over `k` candidates.
  - `src/llama-sampler.cpp` + `ggml/src/ggml-backend-meta.cpp` + `ggml/src/ggml-backend.cpp`: added dense Meta backend paths for `logit-bias` (full-vocab add) and `penalties` (full-vocab elementwise repeat/freq/present graph) using `[1, n_vocab]` input tensors split along the vocabulary axis. A marker in `op_params` makes Meta obtain the split state from the model output-weight split callback; scheduler leaf copies now preserve `op_params` so the marker survives the CPU-to-Meta input copy. Host fills full dense vectors and Meta `set_tensor` slices them per shard.
  - Verified on `2xP100 -sm tensor`, Flash-Next Coder Q4_K_M, `nvfp4` KV, `--backend-sampling`, request with `ignore_eos: true` and `repeat_penalty`: server chain log shows `+logit-bias -> +penalties -> +top-k`, no `backend sampling not supported with SPLIT_MODE_TENSOR` warning (baseline binary prints the warning); forced-token test `logit_bias {token 100: +1000}` returns token 100 while `-1000` and plain return space; MTP n=2 server request succeeds. Single server spot check (prompt 5 tokens, `n_predict=64`, `--temp 0 --top-k 20 --ignore_eos --repeat_penalty 1.2`): `42.70 -> 44.12 t/s (+3.3%)` vs pre-change binary; outputs differ on greedy near-ties as expected for CPU vs backend sampler arithmetic (docs note).
  - `docs/speculative.md`: documented tensor-split backend sampling prefix support.

- **2026-12-19 -- `NV130` Meta first-subgraph launch interleave & spec strong-match gate (`72_505f141`):**
  - `ggml/src/ggml-backend-meta.cpp` (`NV_OPT_META_PRELAUNCH`, default ON):
    - Concurrent host thread launches backend 1's first subgraph while calling thread launches backend 0's, eliminating the ~135 us host enqueue skew before the first AllReduce on 2-GPU tensor split.
    - `llama-bench` on `Qwen4 UD-Q4_K_M` (2xP100 PL 250W, `-sm tensor -fa 1 -b 512 -ub 512`): `pp512` **`1337.41 -> 1571.29 t/s (+17.49%)`**, `pp2048` **`1283.19 -> 1505.41 t/s (+17.32%)`**, `tg64` **`83.98 -> 86.34 t/s (+2.81%)`**.
    - Live MTP (`--spec-type draft-mtp --spec-draft-n-max 2`): Qwen4 code **`107.30 -> 111.25 t/s (+3.68%)`** (`mtp_ms 296.1 -> 288.1 ms`).
  - `common/speculative.cpp` (`NV_OPT_NGRAM_MTP`, default ON):
    - Added `strong_only` gate to `ngram-simple` when chained with `draft-mtp`: only drafts with length `>= config.size_mgram` are kept, preventing weak n-gram matches from preempting the trained MTP head.
    - Repeated code benchmark (`ngram-simple,draft-mtp`): **`186.10 -> 196.30 t/s (+5.48%)`** (peak `199.0 t/s`, 5x 41-token drafts, `acc=1.000`).
  - Dead-ends benchmarked and discarded:
    - `exp/ll-01-spin-ar`: Single-kernel spin P2P AllReduce (NV130): 10,876 launches, med 9.2 us, but raw TG flat (+0.60% / -0.10%) and MTP code regressed -3.80% / -0.71%. Discarded.
    - `exp/ll-03-mtp-meta-reuse`: Cross-scheduler MTP reuse with 2 STC slots caused context pool memory exhaustion (`GGML_ASSERT(obj_new)` failed, needed 889456, available 889088). Discarded.
    - `exp/ll-04-target-backend-sampling`: Lifting reasoning budget constraint for budget=0 inflated draft round duration by +34..+88 ms due to host candidate merge logic. Discarded.
    - `exp/ll-05-small-n-moe-hc`: Batched N=2..4 warp-per-row MoE GEMV `q5k_gemv_n24_hfma2_sm60`: autotuner selected existing N=1 kernel; manual force (`GGML_SM60_AUTOTUNE=0`) showed `37.5 us` vs `34.0 us` on Q4_K and `46.3 us` vs `42.9 us` on Q5_K. Discarded.

- **2026-12-19 -- `NV130` Dead kernel cleanup & Qwen4 64k/prefill profiling (`c954c91`):**
  - Cleaned dead code: removed unused `q4k_mmid_regy_sm60` (190 lines, 0 call sites) from `nv130-q-hfma2.cu`. Clean build, verified `STACK:0 LOCAL:0` across 1647 functions, `MUL_MAT_ID` passed.
  - Prefill scaling benchmark (`Qwen4 UD-Q4_K_M`, 2xP100 PL 250W, `-sm tensor -fa 1`):
    - `-ub 2048` vs `-ub 512`: `pp512` **`1306.5 -> 1433.98 t/s`**, `pp2048` **`1247.3 -> 1771.02 t/s (+42.0%)`** at `d=0`. Prefill throughput matches Scream-P100 (1674-1801 t/s) via full batching without draft vocab trimming.
  - Context depth TG breakdown (`d=0` to `65536`):
    - `d=0`: 80.60 t/s -> `d=16k`: 71.09 t/s -> `d=32k`: 66.16 t/s -> `d=48k`: 61.45 t/s -> `d=64k`: 59.28 t/s.
    - Correction (pure decode window after last `maxwell_hgemm_256x128_tn`, dev0 242.80 ms): the earlier "last 15s" slice included prefill. Actual 64k pure decode top kernels are `q8_0_gemm_hfma2_small_n_sm60` (**17.2%**), `flash_attn_ext_vec_hfma2` (**11.6%**, 175.7 us/call), `k_get_rows_float<half,float>` (**10.3%**, 78.0 us/call), `q8_0_hc_down_scale_silu_packed_sm60` (**4.9%**), `q8_0_hc_up_pre_hfma2_sm60` (**5.3%**), `q5k_gemv_sb1_hfma2_sm60` (**3.2%**), `lightning_indexer_kernel_vec` (**3.1%**, 46.9 us/call), `q5k_gemv_n1_hfma2_sm60` (**2.5%**).

- **2026-12-20 -- `NV130` Higher-MLP `q5k_gemv_sb1_r4_hfma2_sm60` (`73_2015aa2`):**
  - `ggml/src/ggml-cuda/nv130-q-hfma2.cu` (`NV_OPT_Q5K_SB1_R4`, default ON):
    - Microbench (`Q5_K sb1`, `M=2048, K=256, 128 exp`): baseline `64 thr / 1 row/sub-warp` hit only `224-263 GB/s` (`12.85 us` N=1, `33.33 us` N=3 unique, `32.92 us` N=3 50%-dup MTP) due to 256x redundant in-CTA Y-pack + barrier and single-row MLP.
    - New `q5k_gemv_sb1_r4_hfma2_sm60` (`128 thr`, `16 sub-warps x 4 rows = 64 rows/CTA`, 2-row software-pipelined loads, 8x less Y-pack/barrier): microbench **`9.29 us (-27.7%)`** N=1, **`25.55 us (-23.3%)`** N=3 unique, **`22.92 us (-30.4%)`** N=3 dup50. Pre-packed Y16 variant was slower due to launch overhead.
    - Gates: `cuobjdump` **`REG:56 STACK:0 SHARED:640 LOCAL:0`** (`sm_60`), `0` spills across all `sm_60/61/75` functions in `nv130-q-hfma2.cu.o`; `test-backend-ops` `Q5_K` (`MUL_MAT_ID` 5/5, `MUL_MAT` 92/92) passed; greedy `--temp 0` `OFF1-vs-OFF2 first_diff=220`, `OFF1-vs-ON1 first_diff=499` (coherent).
    - Paired ABBA / ABBAAB (2xP100 PL 250W, `GGML_SM60_AUTOTUNE=1`, `-sm tensor -fa 1`):
      - `Qwen4 UD-Q4_K_M` `llama-bench tg128`: **`86.83 -> 87.30 t/s (+0.54%)`** (both ON > both OFF).
      - `Qwen4` MTP `n=2` `code`: **`108.23 -> 109.47 t/s (+1.14%)`**, acceptance-normalized `ms/rnd` **`21.54 -> 21.32 ms (-1.03%)`**.
      - `Qwen4` MTP `n=2` `prose`: **`91.77 -> 92.33 t/s (+0.62%)`**, acceptance-normalized `ms/rnd` **`21.58 -> 20.98 ms (-2.78%)`** (all 3 ON < all 3 OFF).
      - `3.8-FN` MTP `n=2` `code`: **`71.00 -> 71.37 t/s (+0.52%)`**, `ms/rnd` **`32.82 -> 32.60 ms (-0.66%)`**; `tg128` flat (`54.05 t/s`).

- **2026-12-20 -- `NV130` Fused `GET_ROWS(F16) + RESHAPE + FILL + LIGHTNING_INDEXER` (`74_d240f92`):**
  - `ggml/src/ggml-cuda/{lightning-indexer.cuh,lightning-indexer.cu,fusion.cu}` (`NV_OPT_LI_FUSED_POOL`, default ON):
    - Root cause on 64k pure decode (`nvfp4` KV): Qwen4 indexer cache uses `GGML_TYPE_F16` (`llama-memory-hybrid-idx.cpp:68`), so `k_get_rows_float<__half, float>` materialized all 16,448 pooled F16 rows (`4.21 MB`) into F32 (`8.42 MB`) using 16,448 half-empty 256-thread CTAs (`151.9 us/layer`, `83 GB/s`, `10.0%` of 64k decode), followed by `fill_kernel<float>` (`3.3 us`) and `lightning_indexer_kernel_vec<F32>` (`46.9 us`, reading `8.42 MB` back).
    - Fix: fused 4-node pattern `GET_ROWS -> RESHAPE -> FILL -> LIGHTNING_INDEXER` (`n_embd=128, n_head=4, n_batch<8, F16 k_src`) into `lightning_indexer_kernel_vec_f16_indexed` -- reads F16 rows directly via `pool_cells` once across the entire MTP verify batch (`n_batch`), takes `FILL` weight as a scalar arg, and cuts barriers from 8 to 2 per token.
    - Gates: `cuobjdump` **`REG:48 STACK:0 SHARED:2176 LOCAL:0`** (`sm_60`/`sm_61`), `REG:63 STACK:0 LOCAL:0` (`sm_75`); `test-backend-ops LIGHTNING_INDEXER` **264/264 PASS**; greedy `--temp 0` (`nvfp4` KV) `OFF1-vs-OFF2=133`, `OFF1-vs-ON1=162` (coherent).
    - Paired ABBA (2xP100 PL 250W, `GGML_SM60_AUTOTUNE=1`, `-sm tensor -fa 1`):
      - `Qwen4 UD-Q4_K_M` `tg64` (`nvfp4` KV) **`d=0`**: **`80.44 -> 84.14 t/s (+4.60%)`**.
      - `Qwen4 UD-Q4_K_M` `tg64` (`nvfp4` KV) **`d=32768`**: **`67.68 -> 72.94 t/s (+7.78%)`**.
      - `Qwen4 UD-Q4_K_M` `tg64` (`nvfp4` KV) **`d=65536`**: **`60.78 -> 68.22 t/s (+12.22%)`**!
      - `Qwen4` MTP `n=2` (`nvfp4` KV, short ctx): `code` `ms/rnd` **`21.63 -> 21.32 ms (-1.42%)`**; `prose` `ms/rnd` **`21.56 -> 21.24 ms (-1.52%)`**, TG **`90.20 -> 93.00 t/s (+3.10%)`**.
      - `Qwen4` MTP `n=2` (`f16` KV): `ms/rnd` **`21.03 -> 20.98 ms (-0.21%)`**.
      - `3.8-FN` MTP `n=2` `code`: `ms/rnd` **`32.78 -> 32.47 ms (-0.97%)`**, TG flat (`71.25 -> 71.15`).

- **2026-12-20 -- `NV130` Sparse FP16 `-inf` mask skip in `flash_attn_ext_vec_hfma2` (`75_69dbdfa`):**
  - `ggml/src/ggml-cuda/fattn-vec.cuh` (gated by existing `NV_OPT_FA`, default ON):
    - Root cause on 64k pure decode (`nvfp4` KV): `flash_attn_ext_vec_hfma2` (`175.7 us/layer`, `11.6%` of dev0) read and multiplied all masked-out KV rows even when sparse `top_k` attention masked ~96.9% of rows to FP16 `-inf` (`0xFC00u`).
    - Fix: compute warp-wide `warp_active = __ballot_sync(0xffffffffu, row_alive)` across active query columns (`0xFC00u` check); skip whole 32-row tiles when `warp_active == 0`, skip dead K loads/dot (keeping `warp_reduce_sum` warp-uniform with `sums=0 -> -INFINITY`), and skip dead V rows.
    - Gates: `cuobjdump` **`REG:179 STACK:0 SHARED:8704 LOCAL:0`** (`sm_60` for `<256,1,40,40,0,2>`, down from `REG:213`, -34 regs), `STACK:0 LOCAL:0` on `sm_61/75` (34 pre-existing spills elsewhere in `fattn-vec-instance-nvfp4-nvfp4.cu.o`); `test-backend-ops FLASH_ATTN_EXT` **4496/4496 PASS** on `CUDA0`; greedy `--temp 0` (`nvfp4` KV) `OFF1-vs-OFF2=220`, `OFF1-vs-ON1=133` (coherent).
    - Paired ABBA (2xP100 PL 250W, `GGML_SM60_AUTOTUNE=1`, `-sm tensor -fa 1`, `nvfp4` KV):
      - `Qwen4 UD-Q4_K_M` `tg64` **`d=0`**: `82.88 -> 84.06 t/s (+1.42%)` (OFF2 `84.20`, neutral).
      - `Qwen4 UD-Q4_K_M` `tg64` **`d=32768`**: **`72.03 -> 75.03 t/s (+4.16%)`**.
      - `Qwen4 UD-Q4_K_M` `tg64` **`d=65536`**: **`67.62 -> 73.45 t/s (+8.63%)`** (**`+20.8%..+23.9%`** combined vs `72_505f141` `59.28-60.78 t/s`!).
      - `Qwen4` MTP `n=2` `code` (`nvfp4` KV, short ctx): `ms/rnd 21.35 -> 21.36 (+0.06%)` (TG variance from `ml=2.36/2.40` vs `2.26/2.43`).
      - `3.8-FN` MTP `n=2` `code`: `ms/rnd` **`32.53 -> 32.35 ms (-0.54%)`**, TG `71.80 -> 71.40 (-0.56%)`.

- **2026-12-20 -- `NV130` Single-CTA register-cached `12/10/10` radix `top_k` (`76_3297373`):**
  - `ggml/src/ggml-cuda/top-k.cu` (`NV_OPT_TOPK_1CTA`, default ON):
    - Root cause: `top_k_radix_cuda` launched 10 kernels per call (init + 4x hist + 4x select + gather), and `top_k_radix_select` ran a serial 256-iteration `while` loop on `tid==0` (`9.78 us x 4 = 39 us` at 64k, `~90 us/layer` wall time).
    - Fix: `top_k_radix_1row_reg12_sm60<17>` (`BS=1024`, `ncols <= 17408`, covers 64k pooled indexer): single coalesced global read into register-resident `keys[17]`, 3-pass `12/10/10` radix (`4096` bins = `16.6 KB` SMEM), exact `-inf` (`0x007FFFFFu`) count folding in pass 0, parallel warp/block descending scan, tie-free early exit, and exact ascending column-order tie fill from registers (plus `top_k_radix_1row_sm60<1024, 8>` fallback for `17408 < ncols <= 65536`).
    - Gates: `cuobjdump` **`REG:64 STACK:0 SHARED:16660 LOCAL:0`** (`sm_60`), `REG:39 STACK:0` (`1024,8`), `0` spills across all `sm_60/61/75` functions; `test-backend-ops TOP_K` **534/534 PASS** (incl. `ties=1`); `test-backend-ops perf` `ne=[16384,1]` **`54.32 -> 20.89 us (-61.5%)`**, `ne=[16384,16]` **`67.06 -> 21.07 us (-68.6%)`**; greedy `--temp 0` `OFF1-vs-OFF2=142`, `OFF1-vs-ON1=142`.
    - Paired ABBA (2xP100 PL 250W, `GGML_SM60_AUTOTUNE=1`, `-sm tensor -fa 1`, `nvfp4` KV):
      - `Qwen4 UD-Q4_K_M` `tg64` **`d=0`**: `83.00 -> 83.94 t/s (+1.12%)` (OFF2 `84.29`, neutral).
      - `Qwen4 UD-Q4_K_M` `tg64` **`d=32768`**: **`73.87 -> 76.44 t/s (+3.49%)`**.
      - `Qwen4 UD-Q4_K_M` `tg64` **`d=65536`**: **`71.69 -> 73.84 t/s (+2.99%)`**.
      - `Qwen4` MTP `n=2` `code` (`nvfp4` KV, short ctx): `ms/rnd` **`21.80 -> 21.55 ms (-1.13%)`** (`TG 105.50 -> 116.90`, `ml` boosted on ON1); `prose` `ms/rnd` flat (`21.57 -> 21.58`, `+0.07%`).

- **2026-12-20 -- `NV130` Dead-end: Phase 2C `hc_up` `BN=3` `DO_PF` + `RPC=8` & `hc_down` `PF=1` (dropped):**
  - `exp/q4-hc-up-pf` (branched from `f482af6fe`, discarded):
    - Microbench (`scratch/bench_hc_fast.cu`, cold L2 `2.23-2.26 MB`): `hc_up` `RPC=8 PF=1 U=1 __expf` looked `-24.2%` (`18.27 -> 13.85 us`) and `hc_down` `PF=1 __expf` `-9.9%` (`16.84 -> 15.18 us`), while `W-ONLY` roof is `6.77-7.12 us`.
    - Real kernel hit `STACK:192..200` on `BN=3` with `#pragma unroll 4` (`cuobjdump`). Reverting to `#pragma unroll (BN == 1 ? 4 : 1)` gave `0` spills across all `sm_60/61/75` functions.
    - Paired ABBAAB (`bins/76_3297373` vs `build-exp`, 2xP100 PL 250W): `qwen4 tg128` flat (`OFF2 85.02` vs `ON 84.98/85.12`); **`qwen4 mtp2 code` `ms/rnd` `21.33 -> 21.72 (+1.84%)`**, **`prose` `21.52 -> 21.78 (+1.22%)`**, `3.8-FN` flat (`32.46 -> 32.50`, `+0.11%`). Discarded.

- **2026-12-20 -- `NV130` Bypass dense `cuBLAS` `NV_OPT_FA_GEMM` on sparse `TOP_K_MASK` and `K < 4096` (`77_0ac02fb`):**
  - `ggml/src/ggml-cuda/nv130-fattn-gemm.cu` (gated by existing `NV_OPT_FA_GEMM`, default ON):
    - Root cause (`nsys` `prof_pp64k_ub512.sqlite` vs `prof_pp64k_ub2048.sqlite`): at `ub=2048 d=65536`, `Qwen4` (`Q->ne[1] >= 640 && K->ne[1] >= 2048`) routed into `nv130-fattn-gemm.cu`, a dense chunked cuBLAS HGEMM FlashAttention with no `-inf` sparse skip. It spent **`~15.9 s`** (`maxwell_hgemm_256x128_tn` +5.3s, `128x64_nn` 7.0s, `online_softmax` 3.2s, `accum_o` 0.4s) vs **`2.84 s`** on `flash_attn_tile_hfma2` (**5.6x slower**), tanking `pp2048 @ d=65536` from `1087.5 -> 818.6 t/s (-24.7%)`.
    - Fix: raise `K->ne[1]` floor `2048 -> 4096` and walk `mask->view_src` rejecting `GGML_OP_TOP_K_MASK`.
    - Verification (2xP100 PL 250W, default `NV_OPT_FA_GEMM=1`, `nvfp4` KV, `-b 2048 -ub 2048`):
      - `Qwen4 UD-Q4_K_M` `pp2048` **`d=0`**: **`1567.18 t/s`** (`+21.1%` vs `ub=512` `1293.99`).
      - `Qwen4 UD-Q4_K_M` `pp2048` **`d=24576`**: **`1449.61 t/s`** (**`+23.75%`** vs old `ub=2048` `1171.36`, `+22.1%` vs `ub=512` `1187.38`).
      - `Qwen4 UD-Q4_K_M` `pp2048` **`d=65536`**: **`1340.87 t/s`** (**`+63.80%`** vs old `ub=2048` `818.62`, `+23.3%` vs `ub=512` `1087.51`).
      - `Muse-Glimmer NVFP4` (dense) `pp2048` `d=0`: **`483.48 t/s`** (`+2.04%` vs `473.81`); `d=32768`: **`360.89 t/s`** (keeps dense `+1.4%` win vs `FA_GEMM=0` `355.88`).
      - Greedy `--temp 0` (`76 ub=512` vs `77 ub=2048`): **767/767 char-exact match**.

- **2026-12-20 -- `NV130` Final live `llama-server` verification (`bins/72_505f141` vs `bins/77_0ac02fb`) + Phase 4A/4B measurements:**
  - Live `llama-server` (`Qwen4 UD-Q4_K_M`, 2xP100 PL 250W, `-sm tensor -fa 1 -ctk nvfp4 -ctv nvfp4 -c 98304 -np 1 --spec-type ngram-simple,draft-mtp --spec-draft-n-max 2 --spec-draft-p-min 0.2`, `temperature=0`, `n_predict=256`):
    - **`~24k` (`26,317` tok)**: `72` (`ub=512`) `PP 1311.71 / TG 89.04` (`draft 157/235`, `29.0 ms/rnd`) -> **`77` (`ub=2048`) `PP 1518.53 (+15.77%) / TG 87.01`** (`draft 143/267`, **`26.0 ms/rnd`, `-10.3%`**).
    - **`~70k` (`76,917` tok)**: `72` (`ub=512`) `PP 1211.25 / TG 90.62` (`draft 169/171`, `0.99`) -> **`77` (`ub=2048`) `PP 1465.17 (+20.96%) / TG 117.56 (+29.73%)`** (identical `169/171` draft acceptance!).
  - Deferred / measured items:
    - Phase 4A (`grammar + backend sampling`): `json-gbnf` disables `backend_sampling` (`common/sampling.cpp:430`), costing `54.99 ms / 128 tok` (`0.43 ms/tok`) vs `0.34 ms` without grammar. Left for dedicated follow-up to avoid `exp/ll-04` host-merge overhead.
    - Phase 4B (`ctx_dft` graph reuse): `ctx_tgt` already reuses `61/63` graphs (97%). `ctx_dft` `pos 0` takes `1.41-1.42 ms` vs `pos 1` `1.16-1.28 ms` (constant `~0.25 ms` gap regardless of acceptance, `~1.1%` ceiling of `21.2 ms` round). Deferred.

- **2026-12-20 -- `NV130` Safe MTP cross-scheduler graph reuse (`78_df55362`):**
  - `src/llama-context.cpp` + `ggml/src/ggml-backend-meta.cpp` (`NV_OPT_MTP_XREUSE`, default ON):
    - Root cause (`prof_77_mtp2.sqlite` + `MTP` trace): on `2xP100`, `ctx_dft` has `nsplits=2`, so `can_cross_reuse` (`147e05a`) was `false` on both `catch-up` (`sched=0, nt=3, nout=0`) and `pos 0` (`sched=1, nt=1, nout=1`), forcing full rebuild + realloc every round (`~700-970 us` pure CPU gap vs `48-53 us` on reused `pos 1`). Earlier `exp/ll-03` crashed by 368 bytes due to `compute_headroom=16` in `ggml_backend_meta_buffer_type_alloc_buffer_n`.
    - Fix: raise `compute_headroom` `16 -> 32` (host metadata only, 0 VRAM), allow `can_cross_reuse` when `sched_no_out != nullptr && NV_OPT_MTP_XREUSE`, and when rebuilding a scheduler while both slots are live, clear `gf_res_prev_active[sched_idx ^ 1]` so the 2-slot meta `stc_compute` ring never leaves a dangling slot.
    - Stability (512 tok each, 0 crashes/asserts): `qwen4` backend-smpl (`111.50 t/s`, `20.99 ms/rnd`) + cpu-smpl (`108.10 t/s`, `21.00 ms/rnd`); `3.8-FN` backend-smpl (`74.90 t/s`) + cpu-smpl (`74.70 t/s`).
    - Paired ABBAAB (`bins/77_0ac02fb` vs `bins/78_df55362`, 2xP100 PL 250W, **12/12 ON beats 12/12 OFF** on `ms/rnd`):
      - `Qwen4` MTP2 `code` (`--backend-sampling`): `ms/rnd` **`21.64 -> 21.19 ms (-2.04%)`**, TG `104.30 -> 115.60 (+10.83%)`.
      - `Qwen4` MTP2 `prose` (`--backend-sampling`): `ms/rnd` **`21.63 -> 21.16 ms (-2.17%)`**.
      - `Qwen4` MTP2 `code` (CPU sampling): `ms/rnd` **`21.46 -> 21.09 ms (-1.71%)`**.
      - `3.8-FN` MTP2 `code` (`--backend-sampling`): `ms/rnd` **`32.39 -> 32.08 ms (-0.96%)`**, TG **`70.90 -> 71.90 (+1.41%)`**.

- **2026-12-20 -- `NV130` `Qwen3.8-27B-NVFP4` + `DFlash2-NVFP4` / `MTP` speculative opt series (`exp/qwen27b-draft-opt`, `a2a1ac01e..fd404ee3e`, not merged into `pushin-P`):**
  - Target/draft setup: `2xP100` (`sm_60`), `-sm tensor -fa 1 -ctk nvfp4 -ctv nvfp4 -b 2048 -ub 2048 --spec-draft-n-ubatch 64`, `Qwen3.8-27B-NVFP4-QAD-MTP.gguf` + `Qwen3.8-27B-DFlash2-NVFP4.gguf` / `draft-mtp`.
  - Commits (all default ON with `NV_OPT_*` kill-switches, `STACK:0 LOCAL:0`):
    - `a2a1ac01e` (`NV_OPT_DFT_SPLIT_CKPT`): avoid target RAM checkpoint/replay for recurrent drafts.
    - `0ef5a94f7` (`NV_OPT_FP4_B58`, `NV_OPT_FP8_B56`): tighten `BN=5..8` `pair_h2`/`shfl` occupancy and enable `PACK_GLU`.
    - `3dfb03dd2` (`NV_OPT_DF2_SHARD_TOPK`): shard DFlash2 selector `top_k` + `get_rows` on Meta (batched 2D/3D ops; fixed `GGML_OP_NONE` split-state lookup following `tensor->src[0]`). Eliminated `1.49 MB x 2` DtoH + `2.98 MB` HtoD PCIe bounce.
    - `39c2610dc` (`NV_OPT_META_MIRROR_D2D`): added `backend_src->iface.cpy_tensor_async` fallback in `ggml-backend.cpp` + `Meta MIRRORED -> CUDA` D2D path (`409600 B` `layer_inp_dev` `2.50 ms DtoH + 2.38 ms HtoD -> 0.12 ms DtoD`); packed selector `tk_s`+`val_s` via `ggml_concat` into 1 `768 B` gather.
    - `f076395f6` (`NV_OPT_FP4_RPW4_ALL`): `RPW=4` for non-gated `ne01>=3072` at `N<=4` (`92/92` `nvfp4` PASS, `pp4 120.75 -> 122.74 t/s`).
    - `2c9aba3ba` (`NV_OPT_FP4_NO_YD`, `NV_OPT_FP8_R1K8`): col-scaled `NO_YD` `pair_h2` (`col_amax` in norm pass, `BN=5 gate=1` `REG 110->96`) + `R1xK8` `SHFL` half2-Y FP8 GEMM (`0` SMEM, `0` sync, `0` spills, `ne11=2..5`, `132/132` `f8_e4m3` PASS). `pp2 70.76->81.27 (+14.85%)`, `pp3 97.29->106.26 (+9.22%)`, `pp4 120.58->126.20 (+4.66%)`, `pp5 128.72->134.73 (+4.67%)`.
    - `fd404ee3e` (`NV_OPT_FP4_GATE_R1`): `RPW=1, HAS_GATE=true, PACK_GLU=false` at `N=5` only (`REG:64 STACK:0 LOCAL:0`, `occ=4` vs `RPW=2` `REG:104` `occ=2`). `pp5 135.07->138.68 (+2.67%, -0.97 ms/fwd)`, `DF2 n=4 46.41->45.51 ms/rnd`. `92/92` `nvfp4` PASS; greedy parity vs `B58=0,R1=0` matched ~160 tokens (`ml=3.24` both).
  - Verify-logit DtoH (`--backend-sampling`, no code change): cut `-0.26..-0.97 ms/rnd` across `-n 384` matrix (`-0.96 ms/rnd` on `-n 256`: `39.77 -> 38.81 ms/rnd`).
  - Final matrix (`fd404ee3e`, `-n 384`, `temp=0`, `ALL_OFF -> ON -> ON+BS`):
    - `code` `MTP n=3`: `40.56 -> 39.25 -> 38.91 ms/rnd (+4.24%)`, `dr=5.64`, `ml=2.42`, `62.2 t/s`.
    - `code` `DF2 n=3`: `42.13 -> 39.28 -> 38.78 ms/rnd (+8.65%)`, `dr=5.70`, `ml=2.47`, `63.7 t/s` (`ON` was `71.8 t/s @ ml=2.82`; earlier `-n 256` `ON+BS` was `79.1 t/s @ 38.81 ms/rnd, ml=3.07`).
    - `code` `DF2 n=4`: `51.21 -> 44.90 -> 44.64 ms/rnd (+14.71%)`, `dr=6.60`, `ml=2.79`, `62.5 t/s`.
    - `prose` `MTP n=3`: `40.54 -> 39.16 -> 38.73 ms/rnd (+4.69%)`, `dr=5.64`, `ml=2.37`, `61.2 t/s`.
    - `prose` `DF2 n=3`: `42.05 -> 39.75 -> 38.78 ms/rnd (+8.43%)`, `dr=5.78`, `ml=2.42`, `62.4 t/s`.
    - `prose` `DF2 n=4`: `51.29 -> 44.97 -> 44.59 ms/rnd (+15.02%)`, `dr=6.60`, `ml=3.09`, `69.3 t/s`.
  - Dead-ends / deferred (do not re-test):
    - `CUDA Graphs` on `sm_60` (reverted): 128 P2P ARs split target into ~128 subgraphs (`pp1 43.13->40.38`, `pp4 126.15->120.90`, `tg128 44.56->44.12`, `DF2 n=3 40.26->40.08 ms`).
    - Fused P2P AR (`push+poll+add`): existing event-based AR (`14.87 us/AR`, `1.90 ms`) beat all polled variants (`16.55-20.58 us/AR`).
    - `NV_OPT_FP4_GATE_R1` at `N=3,4` (lost `PACK_GLU`, `RPW=2` already `occ=4`), `N=6` (`+2.17%` but `STACK:8`), `N=7,8` (`occ=2`, slower).
    - `NVFP4 R1xK8 occ=8 SHFL`, `50/50 SMEM+LDG`, and `all_LDG` (all slower than pure SMEM `pair_h2` due to L1 `32 B/clk` cap and 2x weights/byte).
    - `DF2-NVFP4 n=6,7` (plateau/drop in `ml`, `n=3` wins end-to-end).
    - `DFlash2` tensor-split (skipped, low ROI): `common/speculative.cpp:3246` resets `-sm tensor` to `NONE` unless `-devd` overrides; only `899.5 MB` FFN+attn match `llama-model.cpp` split rules (`204.8 MB` `attn_conv_proj`+`ffn_conv_proj`+`fc` unsplit), and `src/models/dflash2.cpp:178` disables `NV_OPT_DF2_SHARD_TOPK` when `model.dev_output_is_meta()`. Ideal ceiling `~0.8-1.0 ms/rnd` minus 10 P2P ARs.

- **Reg-Y N-gates, 2D non-SK grid & `y_pack_cache` (Task 01, 2026-12-20)**:
  - Changes (`sm_60` isolated, `STACK:0 LOCAL:0` across 660 `nv130-fp4` + 1818 `nv130-q-hfma2` functions, `2883/2883` `MUL_MAT` PASS, `qwen4_q4km` greedy `OFF1-vs-OFF2 = 813/813`, `OFF1-vs-ON = 813/813`):
    - `common.cuh`: added `Y_PACK_FMT_REGY_KC256/512` and `Y_PACK_FMT_FP4_REGY_256/512` tags.
    - `nv130-fp4.cu` & `nv130-q-hfma2.cu`: wired `2 x 256 KiB` `y_pack_cache` (`NV_OPT_REGY_YPACKC`) for `Reg-Y` `(Yh, Yd)` via `q_regy_get_or_pack_y` (bit-exact `0.000` on `Q4_K`; `~1e-7` `atomicAdd` order noise on `NVFP4`/`Q8_0`, matching off-vs-off).
    - Added `<bool STREAM_K, bool FUSE_GATE>` 2D `GROUP_M=8` grid + direct GLU fusion (zero `cudaMemsetAsync`, zero `atomicAdd`) to `q_dense_regy_all_sm60` and wired `use_sk_128 = (N <= 256) || (tiles_64x128 < 224)` across `q4k`, `q8_0`, `fp4`, and unified 9-quant dispatch behind `NV_OPT_REGY_MAX_N` (default `256`), plus `NV_OPT_REGY_MIN_N` / `NV_OPT_REGY_FORCE_CH` / `NV_OPT_REGY_SK_MIN_TILES`.
    - Enabled `Reg-Y` by default for `Q8_0` gated (`M <= 6144, N = 16..64`) and `NVFP4` gated (`M <= 4096, N = 16..17`).
  - Microbench (`M=4096, K=4096`, `CUDA0`, 250W):
    - `N >= 512` (`512/1024/2048`, `mm` & `glu`): chunked cuBLAS FP16 beats `Reg-Y 2D` by `+9..+35%` across all 12 tested quant types (`NVFP4 13.08/14.18/15.06 TF` vs `10.15/11.05/12.02 TF`, `Q4_K 11.56/13.23/14.51` vs `10.56/10.40/11.37`). Default `NV_OPT_REGY_MAX_N` kept at `256`.
    - `Q8_0` `glu` `N=16/32/64`: `Reg-Y` beats `SMEM-Y` by `+45.7% / +48.8% / +64.8%` at `M=4096` and `+3..+20%` at `M=6144` (`SMEM-Y` wins at `M=12288`).
    - `NVFP4` `glu` `N=16`: `Reg-Y` beats `SMEM-Y` by `+35.8%` (`M=4096, K=4096`) and `+39.0%` (`M=4096, K=3584`).
    - `y_pack_cache` `qkv` (`M=4096`, `ch=0`): `NVFP4 N=16 K=4096 +2.75%`, `N=32 K=3584 +3.21%`; `Q4_K +0.83..+1.00%`; `Q8_0 +1.51..+2.44%`. (`N=32, K=4096` is `263,168 B > 256 KiB` and cleanly falls back.)
  - Paired ABBA `llama-bench` (`79_fd404ee` vs new, 2x P100 `-sm tensor -fa 1 -b 2048 -ub 2048 -r 3`):
    - `Qwen4-35B-A3B UD-Q4_K_M`: **`pp16 320.12 -> 351.42 (+9.78%)`**, **`pp32 471.36 -> 501.25 (+6.34%)`**, **`pp64 653.14 -> 688.43 (+5.40%)`**, `pp128 929.05 -> 926.42 (-0.28%)`, `pp256 1235.34 -> 1234.38 (-0.08%)`, `pp512 1559.05 -> 1558.70 (-0.02%)`.
    - `Muse-Glimmer-1.5-30B-NVFP4`: `pp16..512` all neutral (`-0.01..-0.19%`).
  - Reverted/discarded after live ABBA:
    - Lowering `NVFP4` `regy_max_n` to `128` regressed `Muse-Glimmer NVFP4 pp256` by `-2.02%` (`407.62 -> 399.38 t/s`, sharded `M` on `-sm tensor`). Restored to `256`.
    - `NV_OPT_REGY_BAND` (routing `Q5_K/Q6_K/Q8_0/IQ4_XS` `N > 128` to cuBLAS) regressed `Qwen4 pp256` by `-35.56%` (`1234.82 -> 795.67 t/s`). Removed.

- **FP8 (per-tensor & block128) `Reg-Y + .H0_H0/.H1_H1 + Stream-K` (Task 02, 2026-12-20)**:
  - Changes (`ggml/src/ggml-cuda/nv130-fp8.cu` only, `sm_60` isolated, default-ON `NV_OPT_FP8_REGY`, `STACK:0 LOCAL:0` across all 291 functions, `SHARED:4608`, `REG:80..168`, `2883/2883` `MUL_MAT` incl. `132/132` `f8_e4m3` PASS, `test_fp8_b128` PASS):
    - Unified `fp8_gemm_regy_sm60<BLOCK128, FUSE_GATE, BM, BN, THR, BK, DB, K_CHUNK, STREAM_K, MIN_CTAS>` using hardware `.H0_H0`/`.H1_H1` broadcast (`0` inner-loop `PRMT`), `wr[2]` SMEM prefetch, K-major M-paired `sW`, and overflow-free unscaled `no_fp8_e4m3x4_to_half2x2_eo_raw` (`E4M3 * 2^-8`), applying `w_scale * Yd * 256.0f` in FP32 at each `K_CHUNK` flush.
    - `fp8_pack_y_regy_sm60<128/256/512>` matches `q4k_pack_y_regy_sm60` byte-for-byte (`sc = max(amax*0.25, 1e-30->1.0)`), reusing `Y_PACK_FMT_REGY_KC256/512` (`NV_OPT_FP8_REGY_YPACKC`) without touching `common.cuh`; `K_CHUNK=128` uses a 1-warp-per-chunk zero-SMEM fast path.
    - `BLOCK128=true`: `K_CHUNK=128` (exact 128x128 scale tile), handles all `N >= 9` with direct `FUSE_GATE=true` on non-SK 2D paths and `fp8_f32_glu_inplace_sm60` on Stream-K paths.
    - `BLOCK128=false` (per-tensor, 94 dense tensors in `Qwen3.8-27B-NVFP4-QAD-MTP.gguf`): `K_CHUNK=512/256/128`, `NV_OPT_FP8_REGY_MIN_N=33`, `NV_OPT_FP8_REGY_MAX_N=1024`, gated `(M >= 1024 || N >= 256)` so small-M `attn_k/v` (`M=512`) avoid 336-CTA Stream-K `atomicAdd` over-splitting at `N <= 128`.
  - Numerical accuracy (`scratch/check_fp8_regy_acc.cpp`, vs CPU, incl. `scale=100` overflow stress): all finite (`pt` & `b128`), `b128` `l2_rel=5.75e-4..7.69e-4`; on `pt M1024 K512 N1024`, `Reg-Y` is more accurate than cuBLAS FP16 (`l2_rel=2.088e-3, maxd=0.576` vs cuBLAS `2.721e-3, maxd=0.788`).
  - Greedy `--temp 0` coherence (`Qwen3.8-27B-NVFP4-QAD-MTP.gguf`, `2x P100 -sm tensor -c 2048 -b 512 -ub 512 -n 128`): `OFF1-vs-OFF2 = 758/758`, `OFF1-vs-ON = 758/758` (char-exact).
  - Microbench (`CUDA0`, 250W, `M=4096, K=4096` `BLOCK128` old DualSMEM -> new `Reg-Y KC=128`):
    - `N=9`: `0.3060 -> 0.1111 ms` (`0.99 -> 2.72 TF`, **`+175%`**), `N=16`: `0.3033 -> 0.1253 ms` (`1.77 -> 4.28 TF`, **`+142%`**), `N=32`: `0.3694 -> 0.1660 ms` (`2.91 -> 6.47 TF`, **`+122%`**), `N=64`: `0.4901 -> 0.2466 ms` (`4.38 -> 8.71 TF`, **`+99%`**), `N=128`: `0.5835 -> 0.3986 ms` (`7.36 -> 10.78 TF`, **`+46%`**), `N=256`: `1.0410 -> 0.7372 ms` (`8.25 -> 11.65 TF`, **`+41%`**), `N=512`: `2.1142 -> 1.4813 ms` (`8.13 -> 11.60 TF`, **`+43%`**), `N=2048`: `7.2105 -> 5.5143 ms` (`9.53 -> 12.46 TF`, **`+31%`**).
  - Per-tensor microbench (`CUDA0`, 250W, `Qwen3.8-27B` TP2 shapes):
    - `M=5120, K=5120` (`attn_qkv/2`): `N=64 8.44->10.70 TF (+26.8%)`, `N=128 8.30->11.88 TF (+43.1%)`, `N=256 10.89->12.40 TF (+13.9%)`, `N=512 8.51->13.33 TF (+56.6%)`, `N=768 7.22->13.38 TF (+85.3%)`, `N=1024 7.53->13.43 TF (+78.4%)` (`N=2048` cuBLAS `15.22 TF` wins).
    - `M=6144, K=5120` (`attn_q/2`): `N=64 8.16->10.79 TF (+32.2%)`, `N=128 8.84->11.66 TF (+31.9%)`, `N=256 9.59->12.47 TF (+30.0%)`, `N=512 6.99->12.29 TF (+75.8%)`.
  - Paired ABBA `llama-bench` (`NV_OPT_FP8_REGY=0` vs `1`, `Qwen3.8-27B-NVFP4-QAD-MTP.gguf`, `2x P100 -sm tensor -fa 1 -b 2048 -ub 2048 -r 3`):
    - Unthrottled `A1 -> B1`: `pp16 183.32->183.44 (+0.07%)`, `pp32 218.55->218.52 (-0.01%)`, **`pp64 307.70->313.19 (+1.78%)`**, **`pp128 363.24->374.50 (+3.10%)`**, **`pp256 394.35->401.03 (+1.69%)`**, **`pp512 434.14->452.40 (+4.21%)`**, **`pp1024 452.79->464.42 (+2.57%)`**, `pp2048 476.88->474.20` (cold `477.46->477.20`, flat).
    - ABBA avg: `pp64 +1.74%`, `pp128 +3.07%`, `pp256 +2.00%`, `pp512 +4.92%`, `pp1024 +3.75%`, `pp2048 +0.77%` (some late-run thermal throttle on `B2/A2`).
  - Note: `bins/NN_<hash>/llama-bench` embeds `RUNPATH=build-exp/bin`; always use `LD_LIBRARY_PATH=<snap>` or env kill-switch for true A/B.

- **FP16 Dense `Reg-Y + .H0_H0/.H1_H1` Generalized (`M >= 1024, N = 9..64` vs cuBLAS, Task 03, 2026-12-20)**:
  - Changes (`ggml/src/ggml-cuda/nv130-q-hfma2.cu` only, `sm_60` isolated, default-ON `NV_OPT_F16_REGY`, `STACK:0 LOCAL:0` across all 1854 functions, `SHARED:4608`, `REG:112..167`, `2883/2883` `MUL_MAT` PASS):
    - Added `f16_gemm_regy_sm60<BM, BN, THR, BK, K_CHUNK, STREAM_K, MIN_CTAS>` (`K_CHUNK=256/512`, `GROUP_M=8` 2D grid with zero `cudaMemsetAsync`/atomics when `!STREAM_K`, `int` Stream-K loop + `load_y_direct` without `pf_y` on `BN=64, THR=64, STREAM_K=true` to eliminate an 8B register spill) reusing `q_regy_get_or_pack_y` (`y_pack_cache`).
    - Kept thin-M `f16_gemm_regy_fine_sk_sm60` (`M in [128,384], N in [256,512], K>=4096`) intact and gated by `NV_OPT_F16_REGY`.
    - Strictly respects `ggml_prec_get_acc(dst) != GGML_PREC_F32`, contiguous 2D non-batched (`ne02/03/12/13==1`), 16B-aligned `src0`.
    - Env knobs: `NV_OPT_F16_REGY` (default ON), `NV_OPT_F16_REGY_MIN_M=1024`, `NV_OPT_F16_REGY_MIN_N=9`, `NV_OPT_F16_REGY_MAX_N=64`, `NV_OPT_F16_REGY_SK_MIN_TILES=224`, `NV_OPT_F16_REGY_FORCE_SK=-1`, `NV_OPT_F16_REGY_KC=0`; `use_sk = (tiles_m < 168)` for `N <= 64`.
  - Numerical accuracy (`scratch/mb_f16_regy acc`, vs CPU, incl. `M=513/700/1025`, `N=33/129/257`, `wscale=10/100`): all finite; `Reg-Y` is 30-50% more accurate than cuBLAS FP16 on every shape (`l2_rel=1.09e-3..1.93e-3` vs cuBLAS `1.70e-3..3.08e-3`; `wscale=100` `max_abs=0.983` vs cuBLAS `2.420`).
  - Greedy `--temp 0` coherence (`Qwen4-35B-A3B UD-Q4_K_M`, `2x P100 -sm tensor -fa 1 -c 2048 -b 512 -ub 512 -n 128 --single-turn`): coherent output; `OFF1-vs-OFF2 = 1145/1523`, `OFF1-vs-ON = 1145/1522` (diverges at the same first generated token as `OFF1-vs-OFF2`).
  - Microbench (`CUDA0`, 250W, `scratch/mb_f16_regy`, `Reg-Y` vs `el-diablo` cuBLAS FP16):
    - `N=9..64` wins all 40/40 cells across `M >= 1024`: `m_kv (1024x5120)` `+30.9..+91.8%`, `ple_v (2048x2048)` `+6.8..+89.8%`, `dn_qkv (5120x5120)` `+24.4..+100.3%`, `ple_k (8192x2048)` `+57.3..+127.4%`, `q38_f (17408x5120)` `+3.5..+22.7%`.
    - `M=512, K=2048` regresses (`-18.7..-36.6%` at `N=16/64`) due to Stream-K contention -> default `MIN_M=1024`.
    - `N=128..2048`: `el-diablo`'s tuned cuBLAS FP16 already reaches `12.0..16.2 TF` (vs naive `DFALT` `8.66..13.20 TF` in `exp18`), beating `Reg-Y 2D` (`10.3..14.4 TF`) on most shapes -> default `MAX_N=64` (opt-in up to `2048` via `NV_OPT_F16_REGY_MAX_N`).
  - Warmed paired ABBA `llama-bench` (`NV_OPT_F16_REGY=0` vs `1`, `2x P100 -sm tensor -fa 1 -b 2048 -ub 2048 -t 8`):
    - `Qwen4-35B-A3B UD-Q4_K_M` (`-r 5`, 2 runtime `BF16->F16` tensors `ple_key (2048,8192)` + `ple_value (2048,2048)`): **`pp16 348.64 -> 350.53 (+0.54%)`**, **`pp32 502.21 -> 505.00 (+0.56%)`**, **`pp48 588.72 -> 591.78 (+0.52%)`**, **`pp64 687.70 -> 690.16 (+0.36%)`** (`pp128/pp512` flat, `-0.09..-0.13%`).
    - `Qwen3.8-27B-NVFP4-QAD-MTP`: flat (`-0.03..+0.05%`; its 9 big `BF16->F16` tensors are `token_embd` lookup and inactive `blk.64` MTP).

- **IQ1_S & IQ1_M 8 KB SMEM-LUT + `Reg-Y` + Stream-K (Dense & MoE `MUL_MAT_ID`, Task 04, 2026-12-20)**:
  - Changes (`ggml/src/ggml-cuda/nv130-q-hfma2.cuh`, `nv130-q-hfma2.cu`, `ggml-cuda.cu`, `sm_60` isolated, default-ON `NV_OPT_IQ1_REGY`):
    - Added `GGML_TYPE_IQ1_S` and `GGML_TYPE_IQ1_M` to `ggml_cuda_is_q_hfma2_type`, enabling dense `q_dense_regy_all_sm60`, MoE `q_mmid_regy64_sm60` / `q_hfma2_tiled_mmid_sm60`, and fused `gate+up+GLU` routing in `fusion.cu`.
    - Preloads the exact 8 KB `iq1s_grid_gpu[2048]` (`uint32_t`, 4 `uint4` loads/thread) into freed SMEM (`17408 B` dense, `17920 B` mmid `regy64`, `19584 B` mmid `BN=16` -> preserves 3 CTAs/SM = 12 warps/SM; `22272 B` mmid `BN=32`).
    - Decodes bit-exact `block_iq1_s` (50B, 2B-aligned `__ldg`) and `block_iq1_m` (56B, `uint16_t` `scales[0..3]` top-nibble super-scale + 3-bit sub-scales) using `q_hfma2_u16_bias1024_to_h2` + `__hfma2` with exact `h_off = d * delta`.
    - Fixed `q_hfma2_tiled_mmid_sm60` `dyn_smem` to `std::max(lut_smem, 16384u - base_smem)` when `cap4_c` is set.
    - Guarded `ggml_cuda_mul_mat_id_needs_sync` (`ggml-cuda.cu:2797`) with `nv_opt_iq1_regy()` because `IQ1_M` lacks a sync-free `mmq` fallback on `sm_60` (and hits the stream-sync fallback when `NV_OPT_IQ1_REGY=0`).
  - Verification (`build-exp`, `sm_60/61/75`):
    - `cuobjdump --dump-resource-usage`: **0 spills (`STACK:0 LOCAL:0`)** across `nv130-q-hfma2.cu.o` (1998 fns; `dense regy`: `REG:164..167, SHARED:17408`; `mmid regy64`: `REG:111, SHARED:9728+8192=17920`), `ggml-cuda.cu.o` (12 fns), `fusion.cu.o` (3 fns).
    - `test-backend-ops`: `MUL_MAT iq1_s` **49/49**, `MUL_MAT iq1_m` **49/49**, `MUL_MAT_ID iq1_s` **4/4**, `MUL_MAT_ID iq1_m` **4/4** PASS.
    - Accuracy (`scratch/mb_iq1`, 12 shapes incl. `Dense N=64/128/257` & `MoE N=128/256 GLU=false/true`): 0 NaN/Inf, `l2_rel=2.53e-3..6.36e-3`, `cos=0.999980..0.999993` (`max_diff/max_val=0.0043..0.0080`).
    - Greedy `--temp 0` coherence (`2x P100 -sm tensor -fa 1 -c 2048 -b 512 -ub 512 -n 128 --single-turn`): `UD-IQ1_S` `OFF1-vs-OFF2=1181/1621`, `OFF1-vs-ON=1461/1618`; `UD-IQ1_M` `OFF1-vs-OFF2=1098/1593`, `OFF1-vs-ON=1098/1593`.
  - Standalone microbench (`CUDA0`, 250W, `scratch/mb_iq1`, `NV_OPT_IQ1_REGY=0 -> 1`):
    - Dense `IQ1_S 12800x5120`: `N=16` `2.396->0.403 ms` (`5.95x`, `5.20 TF`), `N=64` `2.503->1.053 ms` (`2.38x`, `7.96 TF`), `N=128` `2.653->1.391 ms` (`1.91x`, `12.06 TF`), `N=256` `3.649->2.727 ms` (`1.34x`, `12.30 TF`).
    - Dense `IQ1_M 12800x5120`: `N=16` `2.416->0.445 ms` (`5.43x`, `4.72 TF`), `N=64` `2.525->1.102 ms` (`2.29x`, `7.61 TF`), `N=128` `2.676->1.438 ms` (`1.86x`, `11.67 TF`), `N=256` `3.671->2.824 ms` (`1.30x`, `11.88 TF`).
    - MoE `IQ1_S (512x2048, E=256, used=8, GLU=true)`: `N=64` `1.935->1.648 ms` (`1.17x`), `N=128` `2.192->1.915 ms` (`1.14x`), `N=256` `3.118->2.196 ms` (`1.42x`), `N=512` `5.047->3.370 ms` (`1.50x`), `N=1024` `9.443->5.214 ms` (`1.81x`, `6.59 TF`).
    - MoE `IQ1_M (512x2048, E=256, used=8, GLU=true)`: `N=64` `5.329->1.855 ms` (`2.87x`), `N=128` `6.982->2.141 ms` (`3.26x`), `N=256` `16.677->2.429 ms` (`6.87x`), `N=512` `39.047->3.660 ms` (`10.67x`), `N=1024` `58.167->5.550 ms` (`10.48x`, `6.19 TF`).
  - End-to-end `llama-bench` (`Qwen4-35B-A3B`, `2x P100 -sm tensor -fa 1 -b 2048 -ub 2048 -t 8`, 250W):
    - `UD-IQ1_S` (`48 IQ1_S + 16 IQ1_M` MoE tensors; clean `bins/82_574804d` & `OFF` vs `ON`, `-r 3..5`): `pp16` `207.9->275.5 (+32.5%)`, `pp64` `386.5->569.5 (+47.4%)`, `pp128` `544.2->828.3 (+52.2%)`, `pp256` `732.8->1089.2 (+48.6%)`, `pp512` `953.5->1365.8 (+43.3%)`, `pp1024` `1118.9->1546.3 (+38.2%)`, `pp2048` `1266.3->1697.8 (+34.1%)`, `tg64` `70.1->71.6 (+2.1%)` (`A1` in `-r 5` ABBA ran cold vs `A2`/`82_574804d`; reported against clean `A2`/`82_574804d` baseline).
    - `UD-IQ1_M` (`16 IQ1_M` MoE tensors; paired ABBA `-r 5`, `A1==A2` within `0.1%`): `pp16` `204.7->260.4 (+27.2%)`, `pp64` `376.8->544.9 (+44.6%)`, `pp128` `498.0->784.9 (+57.6%)`, `pp256` `641.4->1027.4 (+60.2%)`, `pp512` `814.1->1289.4 (+58.4%)`, `pp1024` `981.5->1447.8 (+47.5%)`, `pp2048` `1166.8->1585.1 (+35.9%)`, `tg64` `69.27->68.96 (-0.45%)`.

- **IQ2_XXS & IQ2_XS SMEM-LUT + `Reg-Y` + Stream-K (Dense & MoE `MUL_MAT_ID`, 2026-12-20)**:
  - Motivation: GGUF scan of 39 local models showed `IQ2_XXS` (`48`/`72` MoE tensors) and `IQ2_XS` (`8`/`24`) were the only remaining non-`HFMA2` tensor types actively used in `Qwen4-35B-A3B` `UD-IQ1_S`/`UD-IQ1_M`.
  - Changes (`ggml/src/ggml-cuda/nv130-q-hfma2.cuh`, `nv130-q-hfma2.cu`, `ggml-cuda.cu`, `sm_60` isolated, default-ON `NV_OPT_IQ2X_REGY`):
    - Added `GGML_TYPE_IQ2_XXS` (`2048 B` `iq2xxs_grid` + `128 B` `ksigns_iq2xs` = `2176 B` SMEM LUT) and `GGML_TYPE_IQ2_XS` (`4096 B` `iq2xs_grid` + `128 B` `ksigns_iq2xs` = `4224 B` SMEM LUT) to `ggml_cuda_is_q_hfma2_type`, `q_hfma2_load_tile_w`, `q_hfma2_sb_cache` (0 extra fields), `q_dense_regy_all_sm60`, `q_hfma2_tiled_mmid_sm60`, and `q_mmid_regy64_sm60`.
    - Exact 2B-aligned `__ldg` loads for `block_iq2_xxs` (66B) and `block_iq2_xs` (74B); guarded `ggml_cuda_mul_mat_id_needs_sync` with `nv_opt_iq2x_regy()`.
  - Verification (`build-exp`, `sm_60/61/75`):
    - `cuobjdump --dump-resource-usage`: **0 spills (`STACK:0 LOCAL:0`)** across `nv130-q-hfma2.cu.o` (2142 fns; `IQ2_XS dense regy`: `REG:166..167, SHARED:13440`), `ggml-cuda.cu.o` (12 fns), `fusion.cu.o` (3 fns).
    - `test-backend-ops`: `MUL_MAT iq2_xxs`/`iq2_xs` 100% PASS, `MUL_MAT_ID iq2_xxs` **84/84**, `MUL_MAT_ID iq2_xs` **15/15** PASS (incl. `n=129` and `n=49` `q_mmid_regy64_sm60`).
    - Greedy `--temp 0` coherence (`2x P100 -sm tensor -fa 1 -c 2048 -b 512 -ub 512 -n 128 --single-turn`): `UD-IQ1_S` `OFF1-vs-OFF2=1214/1511`, `OFF1-vs-ON=1214/1511`; `UD-IQ1_M` `OFF1-vs-OFF2=1138/1541`, `OFF1-vs-ON=1207/1536`.
  - Warmed paired ABBA `llama-bench` (`NV_OPT_IQ2X_REGY=0` vs `1`, `2x P100 -sm tensor -fa 1 -b 2048 -ub 2048 -t 8 -r 5`, 250W):
    - `UD-IQ1_S` (`48 IQ2_XXS + 8 IQ2_XS`; vs clean `A2` as `A1` ran cold on `pp128..512`): `pp16` `275.1->291.9 (+6.1%)`, `pp64` `572.4->595.3 (+4.0%)`, `pp128` `826.7->870.4 (+5.3%)`, `pp256` `1088.0->1158.0 (+6.4%)`, `pp512` `1365.4->1468.3 (+7.5%)`, `pp1024` `1544.3->1642.1 (+6.3%)`, `pp2048` `1702.2->1817.9 (+6.8%)` (`+43.6%` cumulative vs `82_574804d` `1266.3 t/s`); standalone `tg128` ABBA (`-r 7`): `72.43->72.47 (+0.06%)`.
    - `UD-IQ1_M` (`72 IQ2_XXS + 24 IQ2_XS`; `A1==A2` within `0.1%`): `pp16` `260.5->285.6 (+9.6%)`, `pp64` `545.4->588.9 (+8.0%)`, `pp128` `784.4->857.8 (+9.4%)`, `pp256` `1027.9->1141.3 (+11.0%)`, `pp512` `1288.9->1464.2 (+13.6%)`, `pp1024` `1447.8->1632.4 (+12.8%)`, `pp2048` `1584.9->1810.1 (+14.2%)` (`+56.7%` cumulative vs `82_574804d` `1155.1 t/s`), `tg64` `69.03->68.82 (-0.30%)`.

- **Task 05: `Reg-KQ` Warp-SHFL in `flash_attn_ext_vec_hfma2` (2026-12-20, KEPT; Tile FA & Indexer KILLED at microbench gate)**:
  - Standalone 250W microbench (`scratch/mb_sreg_fattn.cu`, `scratch/mb_sreg_fattn_v2.cu`, cold-L2, `0` spills):
    - `fattn-vec` `Reg-KQ SHFL` (`half2`-packed warp `__shfl_sync` replacing `KQ` SMEM `STS.U16`/`LDS.U.U16` + `__syncwarp()`): **1.30x-1.77x** (`F16 D=128 RQ4`: `1.30-1.45x`, `F8 D=128 RQ8`: `1.61-1.77x`, `NVFP4 D=256 RQ8`: `1.34-1.57x`). Matches measured `sm_60` pipe physics (`HFMA2 + SHFL` `+63.6%` overlap vs `HFMA2 + LDS` `-93%` contention).
    - `fattn-tile` (Prefill, `N_q=512x8h, ncols=32, KV=8192`): **DEAD-END** (`Reg-KQ` `0.974x` at `D=128` / `0.927x` at `D=256`, `Reg-Q+Reg-KQ` `0.838x` with `127R+32B` stack; `LDS.128` 16:1 broadcast already saturates ~93.7% peak). Untouched.
    - `lightning_indexer` (`vec_f16_indexed`, `D=128, H=4, KV=32768`): **DEAD-END** (`B=1` `1.008x`, `B=4` `1.062x`, below `+10%` gate). Untouched.
  - Changes (`ggml/src/ggml-cuda/nv-chip.cuh`, `ggml/src/ggml-cuda/fattn-vec.cuh`, `#if NV130` + `nv_is_130(cc)` isolated, default-ON `NV_OPT_FA_REGKQ`):
    - Eliminates inner-loop `KQ[j*nthreads + tid]` `STS`/`LDS` and `ggml_cuda_syncwarp()` in `flash_attn_ext_vec_hfma2`, packing pairs of `fp16_vec_acc` probabilities into `half2` registers (`__low2half2`/`__high2half2` -> `.H0_H0`/`.H1_H1`) and using scalar `float` `__shfl_sync` for `fp16_vec_acc=false` (`Q8_0` KV). Unconditional warp-wide `shfl` before masked `continue` keeps all 32 lanes convergent.
  - Verification (`build-exp`, `sm_60/61/75`):
    - `cuobjdump --dump-resource-usage`: **0 real spills (`REG>32`)** across `sm_60/61/75` on `nvfp4-nvfp4`, `f8_e4m3-nvfp4`, `f8_e4m3-f8_e4m3`, `f16-f16`, `bf16-bf16`, `q4_0-q4_0`; registers dropped **-20 to -96** on `sm_60` (`f16 D=256 n1=1 n2=1: 161->95`, `q8_0 D=256 n1=1 n2=1: 222->126`, `q4_0 D=256 n1=1 n2=1: 218->128`). Note pre-existing `q8_0 n2=6/8` spills (`48B`) bumped slightly (`56B`/`72B`); `Q_ds` `.y` dead-field + 32-iter `#pragma unroll` noted for follow-up.
    - `test-backend-ops test -o FLASH_ATTN_EXT`: **4496/4496 PASS** (`CUDA0`, `NV_OPT_FA_REGKQ=1`).
    - Greedy `--temp 0` (`Qwen4-35B-A3B UD-IQ1_S`, `2xP100 -sm tensor -fa 1 -c 2048 -n 160 --single-turn`): `q8_0` `OFF1-vs-OFF2=268/679, OFF1-vs-ON=377/679`; `nvfp4` `OFF1-vs-OFF2=170/730, OFF1-vs-ON=145/730` (both coherent).
    - Warmed paired ABBA `llama-bench` (`NV_OPT_FA_REGKQ=0` vs `1`, `2xP100 250W -sm tensor -fa 1 -b 512 -ub 512 -t 8 -r 3`):
      - `q8_0 d=32768 tg64`: **`56.13->58.08 t/s (+3.47%)`** (`A1=56.08, B1=58.10, B2=58.05, A2=56.18`)
      - `q8_0 d=65536 tg64`: `52.67->52.47 t/s (-0.37%)`
      - `nvfp4 d=32768 tg64`: `64.50->64.86 t/s (+0.54%, +0.14% vs warm A2)`
      - `nvfp4 d=65536 tg64`: `63.01->63.11 t/s (+0.15%)`
      - `f8_e4m3 d=32768 tg64`: `67.31->67.37 t/s (+0.09%)` (`f8_e4m3`/`f16` GQA already route to `flash_attn_tile_hfma2`)
      - `f16 d=32768 tg64`: `67.53->67.47 t/s (-0.08%)`
    - Unrelated note spotted during `test-backend-ops perf`: pre-existing `nv130-fattn-gemm.cu:488` `invalid configuration argument` crash with `NV_OPT_FA_REGKQ=0`.

- **Task 06: Gated DeltaNet `Reg-S` & 1-Warp `SHFL` WY Solve (2026-12-20, KILLED at microbench gate -- code untouched)**:
  - Audit of `ggml/src/ggml-cuda/gated_delta_net.cu` showed both `sm_60` kernels already hold state in registers: `gated_delta_net_small_n_f2_sm60` (`s_shard[4]`, `0 B` SMEM, `0` barriers, `64` regs, `16` blocks/SM) and `gdn_chunked_f32_sm60` (`st[8][4]` persistent across chunks + parallel 16-half-warp `__shfl_sync` forward substitution for `W = (I+A)^-1`, `125` regs, `31,616 B` SMEM, `14` barriers/chunk).
  - Standalone 250W cold-L2 (`32 MB` flush) microbenches (`scratch/mb_sreg_gdn.cu`, `scratch/mb_sreg_gdn_v2.cu`, `D=128`, `H=16/32`, `T=2..2048`, `0` spills on all candidates except `nosf_only` `32 B` frame):
    - `small_n` (`T=2..16`, `H=16`): `f4_regs(w2, vw2)` (32 lanes/col, `40` regs) `0.984x..1.074x` (`T=2: 0.984x`, `T=3: 1.003x`, `T=4: 1.074x`, `T=8: 1.028x`, `T=16: 1.027x`) -- below `+15%` gate. Wider `f4_regs(w2, vw4/8)` (`0.458x..1.000x`), `f4_regs(w4, vw1)` (`0.809x..0.918x`), and `f2_wide(4c/w, 8c/w)` (`0.572x..0.772x`) regress due to reduced occupancy/latency hiding.
    - `chunked` (`T=16..2048`, `H=16/32`) `SHFL` WY variants vs `gdn_chunk_v64` (`0.0332 ms` @ `H=16,T=16`, `0.572 ms` @ `H=16,T=512`, `0.839 ms` @ `H=32,T=512`, `2.235 ms` @ `H=16,T=2048`, `3.300 ms` @ `H=32,T=2048`):
      - `nosf_only` (32-lane butterfly reduce-scatter replacing `S_f[64][34]` + 8 barriers with `248` `SHFL.BFLY`): **`0.720x..0.824x`** (`-18%..-28%`). On `sm_60`, `248` `SHFL.BFLY` instructions hurt more than `8` `__syncthreads()` + `LDS.64` broadcast.
      - `chunk_regs_shfl(w8, W / fused)` (`96..100` regs, `19,840 B` SMEM, `2..3` barriers/chunk, moving `delta`/`U`/`out`/state-update off SMEM onto `SHFL.IDX`): **`0.518x..0.719x`** (`-28%..-48%`).
      - `chunk_regs_shfl(w4, W / fused)` (`grid=(4,H,1)`): **`0.541x..0.763x`**.
    - Secondary probes (`mb_sreg_gdn_v2.cu`, also below `+15%` gate, untouched):
      - `V=32` (`w8, D_tile=64`, `grid=(4,H,1)` filling all 56 SMs on TP=2 `H=16`): `1.096x` (`H=16,T=16`), `1.062x` (`H=16,T=512`), `0.965x` (`H=16,T=2048`), `0.821x..0.826x` (`H=32`) -- 2x duplicated Gram `A/P` + `W` work hurts full-grid shapes.
      - `ex2.approx.ftz.f32` (`MUFU.EX2.FTZ`): **`+1.3%..+2.1%`** across all `chunked` shapes (`v64_w8`: `1.013x..1.021x`).

- **Task 07: `ssm_conv` `float4` + `SHFL_UP` 3-Float Halo Transpose (`NV_OPT_SSM_CONV_SHFL`, 2026-12-20, KEPT)**:
  - `nsys` share baseline (`Qwen4-35B-A3B UD-IQ1_S`, `2xP100 -sm tensor -b 2048 -ub 2048`): `ssm_conv_long_token_f32<true,128,4,32>` took **`0.92%` (`36.08 ms`, `300.6 us` avg, `120` calls, `223 GB/s`)** on `pp2048` (`d_inner=4096, n_t=2048, d_conv=4, stride_x=2051`); `ssm_conv_state_f32` took `1.2%` on decode (`6.8 us` avg). Both exceed the `0.5%` gate.
  - Standalone 250W cold-L2 microbench (`scratch/mb_sreg_ssm_conv.cu`, `scratch/mb_sreg_ssm_conv_v2.cu`, `0` spills, `max_abs <= 1e-5` vs FP32 `silu`):
    - Zero-SMEM direct strided write (`nosmem_w4_ch4_ftz`): **`0.551x..0.933x`** (uncoalesced transpose write kills bandwidth).
    - `f4_pipe_w8_ftz` (`C_TILE=32, T_TILE=128, WARPS=8`, prefetched `LDG.128`/`LDG.32` + `__shfl_up_sync` 3-float halo + bank-conflict-free `tile[128][33]` transpose + coalesced `STG.32` + `ex2.approx.ftz`/`rcp.approx.ftz`): `4096x67` **`1.77x` (`149 GB/s`)**, `4096x512` **`2.41x` (`394 GB/s`)**, `4096x2048` **`2.10x` (`424 GB/s`)**, `8192x2048` **`2.10x` (`436 GB/s`)** (even exact `expf` `f4_pipe_w8_ref` hit `2.07-2.24x` on `n_t>=512`; `base_ftz` alone only `1.09-1.11x`).
  - Changes (`ggml/src/ggml-cuda/ssm-conv.cu`, `#if NV130` + `nv_is_130(cc)` isolated, local default-ON `NV_OPT_SSM_CONV_SHFL`, `nc == 4 && n_t > 32 && dst_nb0 == 4`, `0` edits to `nv-chip.cuh`).
  - Verification (`build-exp`, `sm_60/61/75`):
    - `cuobjdump --dump-resource-usage`: `sm_60` `ssm_conv_shfl_f4_sm60<false>` **`REG:64 STACK:0 SHARED:16896 LOCAL:0`**, `<true>` **`REG:72 STACK:0 SHARED:16896 LOCAL:0`** (`sm_61/75` `NO_DEVICE_CODE` stubs only).
    - `test-backend-ops test -o SSM_CONV,SSM_CONV_BIAS_SILU,SSM_CONV_CONCAT_FUSION`: **`251/251 PASS`**.
    - Greedy `--temp 0` (`Qwen4-35B-A3B UD-IQ1_S`, `2xP100 -sm tensor -fa 1 -c 2048 -n 128 --single-turn`): `A1-vs-A2=282/529`, `A1-vs-B1=282/523` (coherent, identical run-to-run variance).
    - `nsys` kernel verification (`pp2048`): `ssm_conv` dropped **`300.6 us -> 164.1 us` (`1.83x`, `36.08 -> 19.70 ms`, `0.92% -> 0.50%`)**.
    - Warmed paired ABBA `llama-bench` (`NV_OPT_SSM_CONV_SHFL=0` vs `1`, `2xP100 250W -sm tensor -fa 1 -b 2048 -ub 2048 -t 8 -r 5`):
      - `pp512`: **`1481.14 -> 1485.66 t/s (+0.31%)`** (`A1=1481.35, B1=1485.53, B2=1485.79, A2=1480.92`)
      - `pp2048`: **`1814.64 -> 1823.16 t/s (+0.47%)`** (`A1=1814.54, B1=1823.94, B2=1822.38, A2=1814.74`)

- **Task 08: `SHFL-LUT32` SFU Bypass & `>48 KB` Big-SREG Rows (2026-12-20, logged as microbench findings -- code untouched)**:
  - **Exploit A -- 1-reg 32-seg `SHFL.IDX + HFMA2` LUT (`scratch/mb_shfl_sfu_lut.cu`, 250W, `grid=224, blk=256, it=4096, 0 spills`)**: **DEAD-END vs `MUFU.EX2.FTZ`**.
    - Accuracy on `2^x, x in [-12, 12]`: `exp2f` `max_rel=1.391e-7`, `ex2.approx.ftz.f32` **`1.391e-7`**, `shfl32_h` (1 reg) `7.345e-4`, `shfl32_f32` (2 reg) `2.962e-5`.
    - Throughput vs `ex2.approx.ftz.f32`: `shfl32_h` **`0.433x` (ratio 0) / `0.689x` (ratio 8) / `0.825x` (ratio 16)**; `shfl32_f32` **`0.507x / 0.714x / 0.836x`**.
    - Key `.ftz` trap confirmed on `sm_60` silicon: `ex2.approx.ftz.f32` beats non-FTZ `ex2.approx.f32`/`exp2f` by **`1.50x`** (`0.5896 vs 0.8850 ms`), `rcp.approx.ftz.f32` beats non-FTZ `rcp.approx.f32` by **`1.91x`** (`0.5666 vs 1.0809 ms`), and `silu_ex2ftz_rcpftz` beats `x/(1+expf(-x))` by **`3.03x`** (`0.6898 vs 2.0893 ms`, vs `silu_shfl32_rcpftz` `1.474x`).
  - **Exploit B -- Single-CTA `128-256 KB` SREG Rows (`scratch/mb_sreg_bigrow.cu`, 250W cold-L2 `32 MB` flush)**: **NO PORT (`soft_max` is `0.00%` of `Qwen4 d=32k`!)**.
    - `nsys` (`Qwen4-35B-A3B UD-IQ1_S`, `2xP100 -sm tensor -b 2048 -ub 2048 -d 32768 -n 16`, `bins/86_0e409c1`): `soft_max` **not launched (`0.00%`)**; `unary_op_kernel_strided<&op_silu, float>` is `0.3%` (`36.8 us`); `ssm_conv_shfl_f4_sm60` confirmed `163.9 us` avg (`0.5%`).
    - Register ceiling under `__launch_bounds__(1024, 1)` on `sm_60` is `64 regs/thr`: `sreg_fp32<32, ftz>` (`128 KB`, `0 B` stack, `0` spills) hit `1.372x` (`rows=1, 32K`), `1.451x` (`rows=16, 32K`, `205 GB/s`), `1.595x` (`rows=32, 32K`, `305 GB/s`). `sreg_fp32<64>` (`320 B` stack) and `sreg_h2<32/38/64>` (`248..768 B` stack) all spilled (`0.63-1.14x`).
    - On `rows=1`, `multi_sm_2pass(56)` (`17-27` regs, `0` spills) dominated every single-CTA SREG kernel: `32K` **`2.376x`** (`0.0112 ms`), `64K` **`3.663x`** (`0.0129 ms`), `76K` **`4.009x`** (`0.0137 ms`), `128K` **`5.260x`** (`0.0168 ms`).

- **`Q8_0` `N=5..8` Warp-`SHFL_X` Kernel (`q8_0_shflx_k8_sm60`, `NV_OPT_Q8_SHFLX`, 2026-12-20, KEPT; old `q_hfma2_vec_sm60` and `q8_0_gemm_hfma2_small_n_sm60` retained)**:
  - Root cause found via `nsys` + `test-backend-ops perf` (`m=4096, k=14336`):
    - `Q8_0 N=5..8` fell through the gap between `q8_0_try_gemm_small_n_sm60` (`N=1..4`) and `q_hfma2_min_batch=9` straight into upstream `mul_mat_vec_q<Q8_0, 8>` (software `dp4a` on `sm_60`, `531 us / 1.77 TF`). Forcing `GGML_Q_HFMA2_MIN_N=5` routed to `q_hfma2_vec_sm60`, which was even slower (`N=5: 480 vs 283 us`, `N=8: 571 vs 531 us`).
    - All `IQ*` types (`tiled_only`) still skip `N=1..8` to upstream `mul_mat_vec_q` (`N=4->8` takes `1.91-2.37x` time).
    - Also verified all 50 `__byte_perm` hits in `nv130-q-hfma2.cu` are in `IQ4` LUT (`14`), `iq_smallk` (`10`), and `y_reg` `0x5410/0x7632` pack (`26`) -- none in hot `HFMA2` dot loops.
    - Initial `ne01 >= 256` gate regressed `Qwen4 UD-IQ1_S pp8` (`209 -> 168 t/s`) because `M~288` launched `9` CTAs on `56` SMs (`24.2 -> 128.3 us`). Raising the gate to `ne01 >= 2048` (`>= 64` CTAs) eliminates SM underfill. `ne11 == 4` stayed on `q8_0_gemm_hfma2_small_n_sm60<4>` after `UD-Q4_K_M pp4` regressed `-2.62%` (`222.6 -> 216.7 t/s`); unpadded `ne11 == 5` skips `pack_y` and returns `false` (`282.8 vs 285.0 us`).
  - Standalone 250W microbench (`scratch/mb_q8_shflx_32x8.cu`, `M=4096, K=14336`, `0` spills): `x_pad N=4: 288->183 us (1.57x)`, `N=5: 283->172 us (1.64x)`, `N=8: 531->303 us (1.75x)`.
  - Changes (`ggml/src/ggml-cuda/nv130-q-hfma2.cu`, `#if NV130`, `nv_is_130(cc)`, local default-ON `NV_OPT_Q8_SHFLX`, reuses `q8_0_pack_y_h2_sm60` + `y_pack_cache`, zero deletions).
  - Verification (`build-exp`, `sm_60/61/75`):
    - `cuobjdump --dump-resource-usage`: all 10 `sm_60` instantiations `STACK:0 SHARED:0 LOCAL:0` (`REG:72..128`; `sm_61/75` `NO_DEVICE_CODE` stubs only).
    - `test-backend-ops test -o MUL_MAT -p "type_a=q8_0"`: **`127/127 PASS`**.
    - `test-backend-ops perf` (`m=4096, k=14336`, unpadded): `N=4` `267.7->266.9 us` (untouched), `N=5` `282.8->282.8 us` (untouched), **`N=8` `531.23->408.72 us` (`1.77->2.30 TF, +30.0%`)**.
    - Warmed paired ABBA `llama-bench` (`NV_OPT_Q8_SHFLX=0` vs `1`, `2xP100 250W -sm tensor -fa 1 -b 512 -ub 512 -t 8 -r 5`):
      - `Qwen4 UD-IQ1_S`: `pp4/5/6/8` flat (`+/-0.2%`, `M~288` stays on `mul_mat_vec_q`).
      - `Qwen4 UD-Q4_K_M`: `pp4` `222.88->222.22 t/s` (`-0.30%`, untouched), **`pp8` `308.71->310.70 t/s (+0.65%)`** (`A1=308.83, B1=310.48, B2=310.92, A2=308.58`).

- **`FP8` `r1k8` `launch_bounds(128,4)` Fix (`fp8_gemm_r1k8_sm60`, 2026-12-20, KEPT)**:
  - Root cause: `__launch_bounds__(128, (BN <= 4) ? 8 : 4)` in `ggml/src/ggml-cuda/nv130-fp8.cu:141` forced 8 CTAs/SM (`64`-reg cap) for `BN<=4`, throttling `w[16]` + `x_sh` ILP on `sm_60` even with `STACK:0`.
  - Fix: changed to `__launch_bounds__(128, 4)` (1-line change, unlocks `88` regs at `BN=4`, `71` at `BN=3`, `51` at `BN=2`).
  - Verification (`build-exp`, `sm_60/61/75`):
    - `cuobjdump --dump-resource-usage`: 8/8 `sm_60` `fp8_gemm_r1k8_sm60` instantiations `STACK:0 SHARED:0 LOCAL:0` (`BN=2: REG 47->51/56`, `BN=3: 56->71`, `BN=4: 62->88/86`, `BN=5: 88/106`).
    - `test-backend-ops test -o MUL_MAT -p "type_a=f8_e4m3"`: **`132/132 PASS`**.
    - `test-backend-ops perf` (`m=4096, k=14336`): `N=2` `113.60->114.02 us` (`2.06 TF`, flat), **`N=3` `168.08->117.30 us` (`2.10->3.00 TF, +43.3%`)**, **`N=4` `202.01->122.53 us` (`2.33->3.83 TF, +64.9%`)**, `N=5` `166.41->166.32 us` (flat), `N=8` `264.61->265.17 us` (flat).
    - Greedy `--temp 0` (`Qwen3.8-27B-NVFP4-QAD-MTP`, `bins/87_8b50704` vs `build-exp/bin`): `LCP A1-vs-A2=530/530`, **`LCP A1-vs-B1=530/530`** (char-exact).
    - Warmed paired ABBA `llama-bench` (`Qwen3.8-27B-NVFP4-QAD-MTP`, 94 dense `F8_E4M3` tensors, `bins/87_8b50704` vs `build-exp/bin`, `2xP100 250W -sm tensor -fa 1 -b 512 -ub 512 -t 8 -r 5`): `pp2` `82.16->82.12` (`-0.05%`), **`pp3` `105.25->110.02 t/s (+4.54%)`**, **`pp4` `125.71->132.24 t/s (+5.19%)`**, `pp5` `137.79->138.25` (`+0.33%`).

- **`FP8` `N=5..8` Transposed-SMEM `fp8_gemm_r1k8_sy_sm60` (`NV_OPT_FP8_R1K8`, `NV_OPT_FP8_R1K8_MAX_N=8`, 2026-12-20, KEPT)**:
  - Root cause: extending register-only `fp8_gemm_r1k8_sm60` to `BN=8` regressed (`N=8 265.2->552.5 us`) due to `REG:127` and L1/TEX thrashing on `Yh` (`>24 KB` across resident CTAs); naive SMEM `uint4 sYh[BN][32]` hit a 4-way bank conflict on `lk << 2` (`N=8 478.2 us`).
  - Fix: added `fp8_gemm_r1k8_sy_sm60<BN, SPLIT_K>` for `BN=5..8` with transposed `uint4 sYh[BN][4][8]` (`sYh[j][p & 3][p >> 2]` write / `sYh[j][c][lk]` read -> 0 bank conflicts on both `STS.128` and `LDS.128`), `q0/q1` hoisted before `__syncthreads()`, and `2.5..4 KB` SMEM (`BN=2..4` stays on zero-SMEM `fp8_gemm_r1k8_sm60`; `fp8_gemm_shfl_sm60` retained).
  - Verification (`build-exp`, `sm_60`):
    - `cuobjdump --dump-resource-usage`: 8/8 `sm_60` fns `STACK:0 LOCAL:0` (`REG:88..98`, `SHARED:2560..4096`).
    - `test-backend-ops test -o MUL_MAT -p "type_a=f8_e4m3"`: **`132/132 PASS`** (both GPUs).
    - `test-backend-ops perf` (`m=4096, k=14336`): `N=4` `123.3->122.5 us` (untouched), **`N=5` `166.6->153.1 us` (`3.53->3.84 TF`, `-8.1%` vs `r1k8<5>`, `-36.5%` vs `shfl`)**, **`N=8` `265.2->197.1 us` (`3.54->4.77 TF`, `-25.7%` / `+34.7%` TF)**.
    - Greedy `--temp 0` (`Qwen3.8-27B-NVFP4-QAD-MTP`, `bins/88_772e719` vs `build-exp/bin`): `LCP A1-vs-A2=530/530`, **`LCP A1-vs-B1=530/530`**.
    - Warmed paired ABBA `llama-bench` (`Qwen3.8-27B-NVFP4-QAD-MTP`, `bins/88_772e719` vs `build-exp/bin`, `2xP100 250W -sm tensor -fa 1 -b 512 -ub 512 -t 8 -r 5`): `pp4` `132.53->132.36` (`-0.13%`), **`pp5` `137.93->138.51 (+0.42%)`**, **`pp6` `136.93->145.20 (+6.04%)`**, **`pp7` `147.31->154.04 (+4.57%)`**, **`pp8` `162.90->169.54 (+4.08%)`**.

- **`Qwen4` HC `hc_sigmoid_ftz_sm60` + `RPC=16` (`nv130-norm-fp4.cu`, 2026-12-20, KEPT)**:
  - Dead-ends rejected via `nsys` on `Qwen4 UD-Q4_K_M pp4`:
    - `fp4_gemm_pair_h2_sm60` `__launch_bounds__(256, 3)` (reverted): `pp5` regressed `-2.16%` (`138.22->135.24`), `pp2/3` `-0.55%` (only `pp4 +0.42%`).
    - `q8_0_hc_up_pre_hfma2_sm60` `DO_PF=(BN<=4)` (reverted): regressed `+2.2..+6.3%` (`18.75->19.52 us`, `19.81->21.05 us`).
    - `q8_0_hc_down_scale_silu_packed_sm60` `(128,4)` (`REG:62->80`) and `256` thr (reverted): regressed `+2.1%` (`16.78->17.14 us`) and `+22.2%` (`16.78->20.50 us`).
  - Kept (`ggml/src/ggml-cuda/nv130-norm-fp4.cu`): `hc_sigmoid_ftz_sm60` (`ex2/rcp.approx.ftz`, `#if NV130`) in HC `up_pre`/`down_scale_silu_packed` + `ROWS_PER_CTA=16` (`g=128, b=128`) on `q8_0_hc_up_pre_hfma2_sm60<BN> (!WQ8 && !WH2 && BN>1)` to eliminate `64`-CTA wave tail on 56 SMs.
  - Verification: `cuobjdump` `STACK:0`; `nsys` `Qwen4 UD-Q4_K_M pp4` **`hc_up_pre<4,0,0,0> 18.75->18.27 us (-2.56%, 4.39->4.28 ms)`**, `hc_up_pre<4,0,0,1> 20.75->20.47 us (-1.35%)`, `hc_down_scale_silu_packed<4> 16.78->16.75 us (-0.18%)`; greedy `--temp 0` `LCP A1-vs-A2=528/528`, **`A1-vs-B1=528/528`**.

- **`Q8_0` `N=4` `q8_0_shflx_k8_sm60<4,1>` Gate (`NV_OPT_Q8_SHFLX`, 2026-12-20, KEPT)**:
  - Root cause from `nsys` on `Qwen4 UD-Q4_K_M pp4`: `q8_0_gemm_hfma2_small_n_sm60<4,1,0>` spent `7.66 ms` at `M=6144` (`42.58 us`, `315 GB/s`) and `2.01 ms` at `M=4096` (`33.57 us`), while `RPW=2` regressed at `M=2048` (`64` CTAs).
  - Fix (`ggml/src/ggml-cuda/nv130-q-hfma2.cu`): route `N=4` (`!has_gate`, `K%256==0`) to `q8_0_shflx_k8_sm60<4,1>` (`16` rows/CTA) when `ne01 >= 6144 || (ne01 >= 4096 && ne00 >= 8192)` (leaves `M=2048` and `M=4096,K=2048` on `small_n` where `nsys` showed `33.57 vs 35.32 us`).
  - Verification (`build-exp`, `sm_60`):
    - `cuobjdump`: `q8_0_shflx_k8_sm60<4,1,false/true>` both `REG:72 STACK:0 SHARED:0 LOCAL:0`.
    - `test-backend-ops test -o MUL_MAT -p "type_a=q8_0"`: **`127/127 PASS`**.
    - `test-backend-ops perf` (`m=4096, n=4, k=14336`): **`269.15->237.15 us (-11.9%)`**.
    - `nsys` `Qwen4 UD-Q4_K_M pp4`: `M=6144` **`42.58->41.28 us (-3.1%, 7.66->7.43 ms)`**.
    - Warmed paired ABBA `llama-bench` (`Qwen4 UD-Q4_K_M pp4`, `r=7`, `bins/90_3cb3ed5` vs `build-exp/bin`): `A1=223.38, B1=223.78, B2=223.82, A2=223.32` -> **`223.35->223.80 t/s (+0.20%)`**.
    - Greedy `--temp 0`: `LCP A1-vs-A2=138/534`, `A1-vs-B1=170/534`.

- **Bugfix: `nv130-fattn-gemm.cu:488` `invalid configuration argument` crash (2026-12-20, KEPT)**:
  - Root cause: `nv130_fa_accum_o` placed `total_cols = n_q_h * NQ` on `grid_a.y` (`maxGridSize[1] = 65535`). On `test-backend-ops perf -o FLASH_ATTN_EXT` (`nh=16, nb=5776`), `total_cols = 92416 > 65535`.
  - Fix (`ggml/src/ggml-cuda/nv130-fattn-gemm.cu:313,479`): swapped `grid_a` axes so `col = blockIdx.x` and `d2` chunk = `blockIdx.y`.
  - Verification: `test-backend-ops test -o FLASH_ATTN_EXT -p "type_K=f16"` **`2003/2003 PASS`**; full `test-backend-ops perf -o FLASH_ATTN_EXT` **`2/2 backends passed -- OK`**.

- **`IQ4_XS` `iq4_eval_b32_sm60` `3x LDG.64` Coalescing (2026-12-20, KEPT)**:
  - Root cause: `nsys` on `Qwen4 UD-Q4_K_M pp4` showed `iq4_gemv_warp_hfma2_sm60<2,true,true>` running at `284 GB/s` (`62.77 us`, `3.01 ms`) vs `Q4_K`/`Q5_K`'s `427 GB/s`, issuing 7 scalar/u32 loads per `b32` (`d`, `scales_h`, `scales_l`, 4x `u32 qs`). `block_iq4_xs` is 136 B (8-byte aligned).
  - Fix (`ggml/src/ggml-cuda/nv130-q-hfma2.cu:3085`): replaced with 1x `uint2` header load + 2x `uint2` `qs` loads (3x `LDG.64`, `-57%` load ops; `1-reg SHFL-LUT` microbenched equal at `51.9 vs 51.4 us`, not ported).
  - Verification (`build-exp`, `sm_60`): `cuobjdump` `REG:95 STACK:0 SHARED:0 LOCAL:0`; `test-backend-ops test -o MUL_MAT_ID -p "type_a=iq4_xs"` **`25/25 PASS`**; standalone 250W microbench `61.59->51.35 us (+20.0% BW)`; `nsys` `Qwen4 UD-Q4_K_M pp4` **`62.77->56.80 us (-9.5%, 3.01->2.73 ms)`**; warmed ABBA (vs warmed `A2=222.35/86.71`; `A1` cold `216.66/84.24`) `pp4` **`222.35->223.37 (+0.46%)`**, `tg64` **`86.71->86.96 (+0.29%)`**; greedy `--temp 0` **`LCP A1-vs-B1=528/528`**.
- **Audited Remaining Queue Items (2026-12-20, no code port)**:
  - `Grouped-MoE dynq_bn32` / `IQ* N=1..8`: `nsys` `Q4_K_M pp4` has `N_eff~1` per expert (`g=(64,8,4)` -> 256 experts); `IQ*` `mul_mat_vec_q` is only `0.47 ms` (`0.01%`) of `UD-IQ1_S pp2048` (`3942 ms`). Deferred.
  - `fattn-vec.cuh` `Q_ds.y` dead field: already DCE'd by `nvcc` (exact `88` spills, max `STACK:72 REG:255` unchanged after scalarizing `Q_ds` -> reverted).
  - `ctx_dft` `ll-03`: already fixed in `df5536252` (`bins/78_df55362`, `NV_OPT_MTP_XREUSE`); stale queue line removed from `lab/ROADMAP.md`.
  - `common/sampling.cpp` grammar + backend sampling: `src/llama-context.cpp:2696-2703` copies only top-k `t_sampled_logits` when `has_samplers` is active; enabling rejection-sampled grammar with backend sampling requires retaining full `t_logits` on GPU + lazy D2H fallback in `llama-graph.cpp`/`llama-context.cpp`. Deferred.

- **Zero-Copy UVA `CUDA_Host` `GGML_OP_GET_ROWS` + `IQ4_NL` sub-`QK_K` fix (2026-12-20, KEPT)**:
  - Root causes:
    1. On discrete GPUs (`!integrated`), `ggml-cuda.cu` rejected `CUDA_Host` in `supports_op` / debug asserts, and `common/arg.cpp` / `tools/llama-bench/llama-bench.cpp` did not expose host buffer types in `-ot`.
    2. Returning `true` from `supports_buft(Meta, CUDA_Host)` broke H2D DMA copies for `CPU`'s `CUDA_Host` compute buffer (`inp_pos`, `attn_inp_kq_mask`, `model.input_embed`), causing `27B pp4 -13.8%` and `ggml-backend-meta.cpp:2820` assert. Fixed by keeping `supports_buft` unchanged and gating UVA strictly to `GGML_OP_GET_ROWS src[0]` with `GGML_BACKEND_BUFFER_USAGE_WEIGHTS` in `ggml-cuda.cu`, `ggml-backend.cpp`, and `ggml-backend-meta.cpp`.
    3. `per_layer_token_embd.weight` (`IQ4_NL`, `ple_head_dim=128`) was rejected by `ne[0] % QK_K == 0` in `ggml-cuda.cu` even when addressable via UVA; added `dequantize_iq4_nl_pair` using `k_get_rows<QK4_NL, 2, ...>` in `getrows.cu` and relaxed `GGML_TYPE_IQ4_NL` to `ne[0] % QK4_NL == 0`.
  - Verification (`build-exp`, `2x P100 250W -sm tensor -fa 1 -ctk nvfp4 -ctv nvfp4`):
    - `cuobjdump` (`getrows.cu.o`): `STACK:0 LOCAL:0`; `test-backend-ops test -o GET_ROWS`: **`242/242 PASS`** (both GPUs); standalone `IQ4_NL n=128` GPU vs CPU test: **`max_diff=0 bad=0/896`**.
    - `NV_OPT_UVA_GET_ROWS` default ON (note: requires `-lm none -lzm off -ot per_layer_token_embd=CUDA_Host,token_embd\.weight=CUDA_Host` to avoid lazy-read mmap and eliminate both CPU splits).
    - `Qwen4-35B-A3B UD-Q4_K_XL` (`BASE_CPU` vs `UVA_ALL`): `pp4` `222.59->224.55 (+0.88%)`, `pp512` **`1568.06->1600.79 (+2.09%)`**, `pp2048` **`1866.36->1894.29 (+1.50%)`**, `tg128` `85.55->85.50 (-0.06%)`; coding `none` `82.9->82.7` (`12.03->12.06 ms`), `mtp_n2` `ver 18.33->18.08`, `ms/rnd` **`20.72->20.50 (-1.06%)`** (`ml 2.61->2.31` from `-sm tensor` greedy divergence), `dflash2_n3` `ver 20.47->20.32`, `ms/rnd` **`24.67->24.50 (-0.69%)`** (`ml 2.20->2.10`).
    - `Qwen3.8-27B NVFP4-QAD` (`BASE_CPU` vs `UVA_EMB`): `pp4` `133.41->133.65 (+0.18%)`, `pp512` `453.00->453.43 (+0.09%)`, `pp2048` `478.63->478.81 (+0.04%)`, `tg128` `44.23->44.23 (0.00%)`; coding `none` `43.4->43.5` (`22.90->22.85 ms`), `mtp_n3` `91.1->91.0` (`38.42->38.44 ms`, `ml 3.50`), `dflash2_n3` `ver 32.61->32.61`, `ms/rnd` `38.33->38.16 (-0.44%)` (`82.5->91.3 t/s`, `ml 3.19->3.48`).
    - `Qwen3.8-Flash-Next Coder Q4_K_M` (`BASE_CPU` vs `UVA_ALL`): `pp4` `126.39->125.99 (-0.32%)`, `pp512` **`799.40->892.71 (+11.67%)`**, `pp2048` **`774.40->862.27 (+11.35%)`**, `tg128` **`50.34->51.14 (+1.59%)`**; coding `none` `49.2->49.7` (`20.26->20.06 ms`), `mtp_n2` `ver 29.93->29.27`, `ms/rnd` **`33.12->32.38 (-2.23%)`** (`73.7->74.4 t/s`), `dflash2_n3` `ver 33.99->33.48`, `ms/rnd` **`38.02->37.54 (-1.26%)`** (`70.0->81.6 t/s`, `ml 2.66->3.06`).

- **`NVFP4 N=6..8` `fp4_gemm_r1k8_sy_sm60` (2026-12-20, KEPT)**:
  - Root cause: `fp4_gemm_pair_h2_sm60` (`256` thr) drops to `occ=2` (`REG:96..128`, `12-18 KB` SMEM) at `BN=6..8` (and `GT=1 BN=5`).
  - Fix (`ggml/src/ggml-cuda/nv130-fp4.cu`, `NV_OPT_FP4_R1K8_SY` default ON): added `128`-thr (`4` warps x `4` rows/warp) `fp4_gemm_r1k8_sy_sm60<BN, HAS_GATE, MPAIR, PACK_GLU, NO_YD>` processing 1 `super_nvfp4_x4`/step with `2.56-4.61 KB` broadcast SMEM (`MIN_BLK=6` for `GT=1 BN<=6`, `4` otherwise; `MPAIR=2` for `GT=0`). Routed strictly to `6 <= N <= 8` (`(K & 255) == 0 && K >= 256`); `N=5` stayed on `pair_h2` because even `GT=1`-only at `N=5` regressed `27B pp5 -1.05%` (and both `-3.99%`).
  - Verification (`build-exp`, `sm_60`): `cuobjdump` 24/24 **`STACK:0 LOCAL:0`** (`REG:75..103`, `SHARED:2560..4608`); `test-backend-ops test -o MUL_MAT -p "type_a=nvfp4"` **`92/92 PASS`** (both GPUs).
  - Microbench (`scratch/mb_fp4_n5_8.cu`, 250W GPU 0): `27B gate_up (17408x5120) N=6 GT=1` `498.9 (r1) -> 369.5 us (+35.0%)`, `GT=0 N=6` `235.4 -> 172.7 us (+36.3%)`; `down (5120x17408) N=6 GT=1` `461.9 -> 344.2 us (+34.2%)`.
  - `Qwen3.8-27B NVFP4-QAD` `llama-bench` (`-p 4,5,6,7,8 -r 5`, `SY=0` vs `1`): `pp4` `133.90->133.47 (-0.32%)`, `pp5` `139.03->139.35 (+0.23%)`, **`pp6` `145.65->151.67 (+4.13%)`**, **`pp7` `154.25->165.07 (+7.01%)`**, **`pp8` `169.67->174.65 (+2.94%)`**.
  - `Qwen3.8-27B` `DFlash2` coding (`-n 384`): `df2_n5` `ver` **`45.01->43.06 ms (-1.95 ms)`**, `80.4->83.6 t/s (+4.0%)` at `ml=4.21`; `df2_n7` `ver` **`51.67->50.72 ms (-0.95 ms)`**, `73.1->79.9 t/s (+9.3%)`.

- **`DFlash2` Viterbi log-softmax DP + `P_surv` dynamic early-stop (2026-12-20, REVERTED)**:
  - Tested in `common/speculative.cpp` on `Qwen3.8-27B QAD` (coding + prose, `n3/n5/n7`) and `Flash-Next Q4_K_M` (coding, `n3/n5`).
  - **Dynamic `P_surv` early-stop made `ver` +1.5..+6.0 ms/rnd SLOWER everywhere** (`27B n3` prose `32.16->38.14 ms`, coding `32.58->35.28 ms`; `27B n5` coding `43.33->48.82 ms`; `FN n3` coding `33.79->39.68 ms`). Root cause: varying verify batch `N` round-to-round invalidates `llama-context`'s cached `cgraph` (`graphs reused`), adding a `3-6 ms` rebuild/launch tax that dwarfs smaller-`N` savings. Any future variable-`N` early-stop on `-sm tensor` requires a per-`N` graph cache first.
  - **Viterbi log-softmax DP (`V=1, ps=0`) regressed coding** (`27B n3` `91.2->82.6`, `n7` `79.4->64.2`; `FN n3` `80.6->79.2`, `n5` `61.9->57.0`), mixed on prose (`27B n3` `67.3->70.2`, `n5` `53.8->51.0`). Maximizing joint log-prob does not maximize expected accepted prefix length. Reverted cleanly.

- **2-Bucket Verify Graph Cache + Greedy `DFlash2` `P_surv` Early-Stop (2026-12-20, KEPT)**:
  - Root cause of variable-`N` early-stop regression: `llama-context` only kept one active graph slot for target verify (`n_outputs > 0`), leaving `sched_no_out` + `gf_res_prev[0]` + `Meta` `stc_compute[0]` unused on non-MTP contexts (`ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && ctx_other == nullptr`).
  - Fix:
    - `src/llama-context.cpp` (`NV_OPT_VERIFY_2BUCKET` default ON, `NV_OPT_VERIFY_SMALL_N` default `2`): reuses `sched_no_out` + `gf_res_prev[0]` for `n_outputs > 0 && n_tokens <= verify_small_n`, keeping both `N=2` and `N=max` graphs live simultaneously (`last_sched` passed to all post-compute tensor reads).
    - `common/speculative.cpp` (`NV_OPT_DFLASH2_PSURV`, default `0.55` for `n_max >= 4`, `0.0` for `n_max <= 3`): keeps native forward greedy walk (no Viterbi) and buckets draft lengths strictly into `{small_draft, n_max}`.
  - Verification (`build-exp`, `2x P100 250W -sm tensor`):
    - Graph reuse restored to **`96-97%`** (`110/115`, `151/156`, `122/127`).
    - `27B-QAD` `n5` **prose** (`ps=0 -> 0.55`): `ver` **`42.70->34.97 ms (-18.1%)`**, **`58.5->62.9 t/s (+7.5%)`**; `ps=0.70`: `ver 32.28 ms (-24.4%)`.
    - `27B-QAD` `n5` **coding** (`ps=0 -> 0.55`): `ver` **`43.29->40.69 ms (-6.0%)`**; `n7` `ver` **`50.14->46.85 ms (-6.6%)`** (`82.7->82.4 t/s`).
    - `27B-QAD` `n3` **coding** (`ps=0 -> 0.70`): `ver` `32.72->31.73 ms (-3.0%)`, `87.1->89.3 t/s (+2.5%)`; `n3` **prose** (`ps=0.55`): `70.8->69.2 t/s (-2.3%)` (hence default `0.0` at `n_max <= 3`).
    - `Flash-Next Q4_K_M` **coding**: `n3` (`ps=0 -> 0.55`): `ver` **`33.37->31.42 ms (-5.8%)`**, **`73.2->79.0 t/s (+7.9%)`** (`ps=0.35`: `81.9 t/s`); `n5` (`ps=0 -> 0.55`): `ver` **`48.06->40.67 ms (-15.4%)`**, **`65.0->74.9 t/s (+15.2%)`** (`ps=0.70`: **`76.0 t/s, +16.9%`**).

- **Dense `iq4_gemm_small_n_sm60` for `IQ4_XS`/`IQ4_NL` `N=1..8` (2026-12-20, REVERTED)**:
  - Tested replacing upstream `mul_mat_vec_q<IQ4_XS/IQ4_NL, 4>` (`16.28 ms = 6.0%` of `Flash-Next pp4`) in `ggml/src/ggml-cuda/nv130-q-hfma2.cu`.
  - Passed `test-backend-ops` (`iq4_xs` `71/71`, `iq4_nl` `78/78`), but `BN=7..8` spilled `STACK:8..24` under `__launch_bounds__(128, 6)` and paired ABBA `llama-bench` on `Flash-Next` regressed `pp2 -1.65%`, `pp3 -5.06%`, `pp4 -2.50%`, `pp6 -3.65%`, `pp8 -4.04%` (`tg64 +0.67%`). Reverted cleanly.

- **`IQ2_S`/`IQ3_XXS`/`IQ3_S` MoE GLU `S-p2 + s_sgn[16]` `HFMA2` (`bins/97_adb1818`, 2026-12-20, KEPT; `NV_OPT_MMID_DEDUP` opt-in)**:
  - Root cause (`nsys` `Flash-Next pp4`): `IQ2_S` (`149.2 us`), `IQ3_XXS` (`138.6 us`), `IQ3_S` (`149.4 us`) totaled `41.00 ms` (`~19-20%` of pass time) using `no_dp4a` `int32` emulated MAC + `uint64_t` `s_iq2s` SMEM LUT + `q8_1` activations (`rel_l2=5.5e-3`).
  - Fix (`ggml/src/ggml-cuda/nv130-q-hfma2.cu`, `NV_OPT_IQ_GLU_SP2` default ON): added `iq_gemv_glu_sp2_hfma2_sm60` using pre-shifted FP16 subnormal `uint2` codebooks (`grid * 2^-20`, `iq2s_p0/p1_sm60`, `iq3xxs_p_sm60`, `iq3s_p_sm60`), 128-byte `s_sgn[16]` sign-mask SMEM LUT (replacing `XMAD` sign synthesis), 16 lanes/row (`2` rows/half-warp), and shared `y16` packed activation cache (`rel_l2=7.5e-4` vs exact FP32, `7x` tighter than `q8_1`).
  - Also implemented `mmid_small_coalesce_sm60` (`MAX_BN=2`, `n_slots <= 64`, `2 <= N <= 5`) behind `NV_OPT_MMID_DEDUP`, set default **OFF** (opt-in `=1`): even after switching from serial ballot (`15.57 us`, `4.39 ms`) to a parallel `rank` coalescer (`12.84 us`, `3.62 ms`, `REG:31 STACK:0`), `dedup` remained slightly slower than `sp2`-only on `Flash-Next` (`pp4 131.52 -> 130.90 -0.47%`; coding `mtp_n2` `32.57 -> 32.93 ms/rnd`, `dflash2_n3` `37.43 -> 37.70 ms/rnd`). Note: `ub=4` greedy coding matched `sp2`-only identically (`48.86` vs `48.88 t/s`, `105.66` vs `105.45 pp t/s`).
  - Verification (`build-exp`, `sm_60`): `cuobjdump` 7/7 **`STACK:0 LOCAL:0`** (`IQ2_S REG:144..165`, `IQ3_XXS REG:106..115`, `IQ3_S REG:104..105`, `coalesce REG:31`); `test-backend-ops test -o MUL_MAT_ID` **`1516/1518`** (only 2 pre-existing `bf16 wide_range` fail), and final `iq2_s`/`iq3_xxs`/`iq3_s` **`3/3 backends PASS`**.
  - Microbench (`scratch/mb_iq23_v3.cu`, 250W GPU 0, 20% dup): `IQ2_S` `157.15 -> 103.03 us (+52.5%)` (`0%` dup: `123.01 us +27.8%`), `IQ3_XXS` `119.93 -> 91.79 us (+30.7%)`, `IQ3_S` `130.89 -> 107.93 us (+21.3%)`.
  - `nsys` `Flash-Next pp4` (`282` calls across 6 passes): `IQ2_S` **`149.2 -> 114.0 us (+30.9%, 17.90 -> 13.68 ms)`**, `IQ3_XXS` **`138.6 -> 115.4 us (+20.1%, 14.14 -> 11.77 ms)`**, `IQ3_S` **`149.4 -> 123.2 us (+21.3%, 8.96 -> 7.39 ms)`**; total IQ MoE **`41.00 -> 32.84 ms (-8.16 ms, +24.8%)`**.
  - Paired ABBA `Flash-Next` (`llama-bench`, 250W, `NV_OPT_IQ_GLU_SP2=0` vs `1`): **`pp1 46.78->48.02 (+2.64%)`**, **`pp2 81.84->84.43 (+3.16%)`**, **`pp3 112.57->113.46 (+0.79%)`**, **`pp4 131.24->131.96 (+0.55%)`**, **`pp5 128.95->130.83 (+1.46%)`**, **`pp6 137.56->138.43 (+0.63%)`**, **`pp8 138.12->139.66 (+1.12%)`**, `tg64 50.62->50.55 (-0.13%)`. Coding (`-n 384`): `mtp_n2` `73.4->74.0 (+0.82%)`, `dflash2_n3` `77.0->77.9 (+1.17%)`.

- **`MTP` Fast Argmax Audit + Opt-in Step-0 Logit-Margin Early-Stop (`bins/98_35188f0`, 2026-12-20)**:
  - Audited `ctx_dft` D2H in `nsys` (`scratch/nsys_fn_mtp_d2h.sqlite`, `Flash-Next mtp_n2`): `backend_sampling=1` is already default ON (`llama_sampler_init_top_k(10)` -> **`40 B` D2H**, `188` transfers = `0.27 ms` total during decode; zero full-vocab D2H on `ctx_dft`).
  - **New finding on `ctx_tgt`**: `--reasoning-budget 0` disables `backend_sampling` at `common/sampling.cpp:436`, causing `ctx_tgt` to copy full sharded logits D2H on every verify round (**`1.49 MB` x `36` = `8.12 ms` + `993 KB` x `20` = `3.02 ms` = `11.14 ms / 28 rnd = 0.40 ms/rnd`**). Also `llama_sampler_meta_supported` (`src/llama-sampler.cpp:783`) only accepts `top-k` prefix (not standalone `greedy`).
  - Implemented opt-in `NV_OPT_MTP_ADAPT=<0..1>` (default **`0.0`**, `common/speculative.cpp`): stops greedy `draft-mtp` after step 0 (`result.size()==1`, verify batch `N=2`) when top-1 softmax over top-10 logits `< p_stop`. Confirmed `NV_OPT_VERIFY_2BUCKET` stays active (`ctx_tgt` is `LLAMA_CONTEXT_TYPE_DEFAULT`, `graphs reused = 46/49 = 94%` on `Qwen4 ps=0.55`).
  - Sweep (`-n 384`, 250W `-sm tensor`):
    - **`Flash-Next Q4_K_M` (`mtp_n2`)**: prose **`56.9 -> 60.8 t/s (+6.9% at ps=0.55, acc 0.412->0.556, ms/rnd 31.99->31.09; ps=0.45: 60.7 +6.7%)`**; coding `72.7 -> 72.9` (`ms/rnd 32.60 -> 30.86 -5.3%` at `ps=0.75`).
    - **`Qwen4 UD-Q4_K_XL` (`mtp_n2`)**: `ms/rnd` improved (`code 21.65->20.19 ms`, `prose 21.29->20.38 ms`), **but** `tg` regressed at `n=384` (`code 117.8->108.1` at `ps=0.55`, `prose 99.1->90.5`) because `N=2->N=3` is too cheap on `Qwen4` to offset dropped draft length (single `n=128` run hit `113.0->114.8, acc 0.760->0.865`). Hence default `0.0`.
    - **`Qwen3.8-27B NVFP4-QAD` (`mtp_n3`)**: code `89.6 -> 90.6 (+1.1% at ps=0.45)`, prose `69.2 -> 70.9 (+2.5% at ps=0.65, ms/rnd 38.01->35.97)`.

- **Lossless `backend_sampling` with `--reasoning-budget` (`bins/99_2446f5e`, 2026-12-20, KEPT)**:
  - Root cause: `common/sampling.cpp:436` forced `params.backend_sampling = false` whenever `rbudget != nullptr` (even for `--reasoning-budget 0` passthrough), causing `ctx_tgt` to copy full sharded vocab logits D2H (`1.49 MB` x `36` + `993 KB` x `20` = `11.14 ms / 28 rnd` on `Flash-Next mtp_n2`).
  - Fix (`common/reasoning-budget.{h,cpp}`, `common/sampling.cpp`, `NV_OPT_RBUDGET_BACKEND` default ON): added `common_reasoning_budget_get_forced_token`; when `rbudget` is in `REASONING_BUDGET_FORCING`, `common_sampler_sample` returns the forced token directly before backend/CPU `top_k` sampling (fixes `</think>` falling outside GPU `top_k(40)` and leaking `[Start thinking]`).
  - Verification: `test-reasoning-budget` **`12/12 OK`**, `test-sampling` **`OK`**, **`think=(0,0)` on 36/36 runs**; `nsys` (`scratch/nsys_fn_rbudget_on.sqlite`) confirmed **`1.49 MB` and `993 KB` D2H copies dropped to `0`**, replaced by `80 B` (`0.43 ms`) -- **`18,624x` less D2H per verify round**.
  - Paired ABBA (`coding -n 384`, `2xP100 250W -sm tensor`, `--reasoning-budget 0 --backend-sampling`, `NV_OPT_RBUDGET_BACKEND=0` vs `1`):
    - **`Qwen4 UD-Q4_K_XL`**: `none` **`80.1 -> 82.1 t/s (+2.50%, 12.48 -> 12.18 ms/r, -0.30 ms/r)`** (`pp 234.3->245.2 +4.65%`), `mtp_n2` `110.5 -> 113.8 t/s (+2.99%, 21.00->21.18 ms/r)`, `dflash2_n3` **`25.24 -> 24.62 ms/r (-0.62 ms/r, -2.45%)`**.
    - **`Flash-Next Q4_K_M`**: `none` `48.2 -> 48.1 (+0.04 ms/r)`, `mtp_n2` **`74.0 -> 75.0 t/s (+1.35%, 32.57 -> 32.40 ms/r, -0.17 ms/r)`**, `dflash2_n3` **`37.72 -> 37.16 ms/r (-0.57 ms/r, -1.50%)`**.
    - **`Qwen3.8-27B NVFP4-QAD`**: `none` **`43.0 -> 43.5 t/s (+1.16%, 23.26 -> 22.99 ms/r, -0.27 ms/r)`**, `mtp_n3` **`87.8 -> 90.8 t/s (+3.42%, 38.15 -> 37.78 ms/r, -0.38 ms/r)`**, `dflash2_n3` **`38.32 -> 37.89 ms/r (-0.43 ms/r, -1.12%)`**.

- **Dense `IQ4_NL` / `IQ4_XS` `q8_1` SMEM `PRMT` GEMV (`bins/100_347bc31`, 2026-12-21, KEPT)**:
  - Root cause (`nsys` `Flash-Next pp4`): dense `IQ4_NL` (`M=2560, K=640`, `282x`, `20.18 us`, `5.69 ms`, `45.6 GB/s`) and dense `IQ4_XS` (`M=640/3072/5120/6144, K=2560`, `252x`, `18.0/43.1/67.1/71.0 us`, `7.21 ms`) were the last layers falling back to upstream `mul_mat_vec_q` (`blk=(32,4)`, `smem=3072`, unhoisted `no_dp4a` unpack).
  - Fix (`ggml/src/ggml-cuda/nv130-q-hfma2.{cu,cuh}`, `ggml/src/ggml-cuda/mmvq.cu`, `NV_OPT_IQ4_SMALL_N` default ON): `iq4_q8_smem_prmt_sm60` cooperatively stages already-quantized `block_q8_1` into SMEM (`s_yq[BN][MAX_B32][8]` + `s_yd`, stride-aware via `y_stride_b32`), decodes exact signed `kvalues_iq4nl` via 4-`PRMT` LUT (outperformed `256`-entry SMEM LUT due to zero bank conflicts), and hoists `no_dp4a_gemm` (3:1 pipe-balanced) outside the `BN=1..8` loop. `IQ4_NL` uses `LPR=8, THR=128` for `n_b32<=20` (`LPR=16, THR=256` up to `n_b32<=80`); `IQ4_XS` gates `ne01>=1024` with `LPR=16, THR=256` (`M=640` kept on `mul_mat_vec_q` pending separate micro-tune).
  - Rejected variants during microbench (`150W` P100): `half2` subnormal `HFMA2` (`s_yh` is 2x larger than `q8_1` and hit `111-135` regs / tail waves), `256`-entry SMEM LUT (random bank conflicts, slower than `PRMT` on every shape), and FP32 FMA (`-26..-85%`).
  - Verification: `cuobjdump -arch sm_60` `24/24` kernels **`STACK:0 LOCAL:0`** (`REG:32..52`, `SHARED:720..23040`); `rel_l2=1.198e-07` vs `mmvq_4warp`; `test-backend-ops -o MUL_MAT -p "type_a=iq4_(nl|xs)"` **`149/149 OK`**, `2/2` backends OK.
  - Live `nsys` `Flash-Next pp4` (`150W` cap, `scratch/nsys_fn_100_on.sqlite`): `IQ4_NL 2560x640` **`20.18 -> 12.18 us (+65.7%)`**, `IQ4_XS 3072` **`43.08 -> 29.37 us (+46.7%)`**, `5120` **`67.09 -> 42.74 us (+57.0%)`**, `6144` **`71.00 -> 47.79 us (+48.6%)`**.
  - Paired ABBA `llama-bench` (`150W` cap, `-sm tensor`, `NV_OPT_IQ4_SMALL_N=0` vs `1`, `r=5`):
    - **`Flash-Next Q4_K_M`** (`A1`/`A2` within `0.2%`): `pp1` `50.18 -> 50.27 (+0.17%)`, **`pp2 87.38 -> 88.33 (+1.09%)`**, **`pp3 112.84 -> 113.69 (+0.75%)`**, **`pp4 131.12 -> 132.84 (+1.31%)`**, **`pp5 129.66 -> 131.43 (+1.36%)`**, **`pp6 137.50 -> 139.71 (+1.61%)`**, **`pp8 139.46 -> 141.44 (+1.42%)`**, `tg64 52.42 -> 52.40 (-0.04%)`.
    - **`Qwen4 UD-Q4_K_XL`**: flat after cold `A1` (`A2 pp4=220.16` vs `B1=219.95, B2=219.51`).
    - Coding (`llama-cli -n 384`, `150W` cap): `none` `46.80 -> 46.90 (+0.21%, 21.30->21.24 ms/r)`, `mtp_n2` `67.05 -> 65.05` (`ver 29.93->29.98`, `ml 2.26->2.20`), `dflash2_n3` `71.55 -> 76.80` (`ver 34.12->34.32`, `ml 2.73->2.94`, greedy trajectory variance across `-sm tensor`).

- **Zero-Flag Auto-UVA (`mmap`-Compatible), Auto-`ngram-simple` for MTP & Default `backend_sampling` (`bins/101_2f7c8cd`, 2026-12-21, KEPT)**:
  - Root causes blocking zero-flag parity:
    1. `lazy_read::add` (`src/llama-model-loader.cpp:1512`) forced `per_layer_token_embd.weight` (`>4 GiB`) into CPU lazy read; `src/llama-model-loader.cpp:1435` downgraded `CUDA_Host` back to `CPU` whenever `use_mmap == true`; and `weight_buft_supported` (`src/llama-model-loader.cpp:1157`) left the dummy weight buffer usage as `ANY` instead of `GGML_BACKEND_BUFFER_USAGE_WEIGHTS`, causing `ggml_backend_cuda_device_supports_op` to reject `CUDA_Host`.
    2. `common_speculative_init` did not auto-prepend `ngram-simple` (`strong_only=true`) when only `--spec-type draft-mtp` was requested.
    3. `backend_sampling` defaulted to `false` even though `2446f5e7f` made it lossless with `--reasoning-budget`.
  - Fix (`src/llama-model-loader.{h,cpp}`, `ggml/src/ggml-cuda/ggml-cuda.cu`, `common/speculative.cpp`, `common/arg.cpp`, `5 files, +113/-7 lines`):
    - Auto-UVA (`NV_OPT_UVA_GET_ROWS` default ON): skip `lazy.add` (unless `-lzm on`) and skip `mmap` downgrade for `per_layer_token_embd` / non-duplicated `token_embd` when a device host buffer exists and `/proc/meminfo` `MemAvailable >= nbytes + promoted + 4 GiB`; mark dummy buffer in `weight_buft_supported` as `WEIGHTS`; read `CUDA_Host` tensors straight via `file->read_raw` (`from_mapping = false`); upgrade `ggml_cuda_host_malloc` failure log to `WARN` for `>=64 MiB`.
    - Auto-`ngram-simple` (`NV_OPT_AUTO_NGRAM` default ON): prepend `COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE` (with existing `strong_only=true` gate) when `draft-mtp` is enabled without any `NGRAM_*` type.
    - Auto-`backend_sampling` (`NV_OPT_AUTO_BS` default ON): enable `params.sampling.backend_sampling` in `common_params_parser_init` and add `--no-backend-sampling`.
    - Dropped blind `n_ubatch=2048` auto-bump after live verification caught `Flash-Next` OOM (`757.04 MiB` compute buffer on 16 GiB P100s with `14713.67 MiB` weights/GPU).
  - Verification (`build-exp`, `2x P100 150W -sm tensor`):
    - `test-sampling OK`, `test-reasoning-budget 12/12 OK`, `test-backend-ops -o GET_ROWS 242/242 OK` (`3/3` backends), `cuobjdump ggml-cuda.cu.o` `STACK:0 LOCAL:0`.
    - Zero-flag `llama-cli` (`-c 4096 --spec-type draft-mtp`, no `-lm/-lzm/-ot/--backend-sampling`): `Qwen4` (`CUDA_Host 11259.39 MiB`, load `26.4->8.1s`, `ngram-simple strong_match_gate=on`), `27B-QAD` (`CUDA_Host 2425.00 MiB`, `ngram-simple strong_match_gate=on`), `Flash-Next` (`rc=0`, `CUDA_Host 27788.02 MiB`, `n_ubatch=512`, `Prompt 6.9->75.4 t/s`, `Gen 1.1->46.8 t/s`, `ngram-simple` active).
    - `llama-bench` (`150W`, `NV_OPT_UVA_GET_ROWS=0` vs `1`, `r=3`):
      - `Qwen4` zero-flag (`b2048 ub2048`): `pp4 223.35->226.15 (+1.25%)`, **`pp512 1567.12->1592.27 (+1.60%)`**, **`pp2048 1826.70->1850.81 (+1.32%, manual UVA parity 1856.43)`**, `tg64 84.12->84.75 (+0.75%)`.
      - `Qwen4` `-ot per_layer_token_embd=CPU`: `pp4 222.91->226.25 (+1.50%)`, **`pp512 1565.60->1592.58 (+1.72%)`**, **`pp2048 1821.08->1848.77 (+1.52%)`**, `tg64 84.24->84.50 (+0.31%)`.
      - `Flash-Next` zero-flag (`b512 ub512`): `pp4 123.34->124.17 (+0.67%)`, **`pp512 769.63->876.80 (+13.92%)`**, **`pp2048 740.70->840.60 (+13.49%)`**, **`tg64 49.50->50.65 (+2.32%)`**.
      - `Flash-Next` `-ot per_layer_token_embd=CPU`: **`pp4 130.32->133.42 (+2.38%)`**, **`pp512 804.71->873.61 (+8.56%)`**, **`pp2048 770.63->839.63 (+8.95%)`**, **`tg64 49.94->50.62 (+1.36%)`**.
      - `27B-QAD` warmed ABBA (`r=5`): `pp4 128.98->128.43 (-0.43%)`, `pp512 421.49->421.58 (+0.02%)`, `pp2048 438.43->438.04 (-0.09%)`, `tg64 43.92->43.89 (-0.09%)` (flat; moves `token_embd.weight` `2.37 GiB` from `CPU_Mapped` to `CUDA_Host` RAM, 0 VRAM change).
    - Zero-flag coding (`llama-cli -n 256 --temp 0 --reasoning-budget 0 --spec-type draft-mtp --spec-draft-n-max 2`, `AUTO_OFF` vs `AUTO_ON`, `150W`): `Qwen4` `Prompt 155.4->186.1`, `Gen 112.5->115.2 (+2.4%)`; `Flash-Next` `Prompt 127.8->142.7`, `Gen 73.4->76.1 (+3.7%)`.

- **Auto-`ngram-simple` Output Clamp, `qwen35`/`qwen35moe` Masked `t_h_nextn` Fix & Opt-In Fused MTP Catch-Up (`bins/102_a6912b5`, 2026-12-21, FIXES KEPT / FUSE OPT-IN DEFAULT OFF)**:
  - Two real bugs fixed (always ON):
    1. Auto-prepended `ngram-simple` (`size_m=48`, from `bins/101_2f7c8cd`) caused `decode: backend sampling supports at most 3 outputs per sequence (seq_id 0 had 4)` (`Invalid input batch.`) on the first strong match (e.g. `Flash-Next` prose, `Qwen4` code) because `cparams.n_outputs_max_per_seq` was sized to `draft.n_max + 1` before auto-prepend. Fixed by keeping the full `size_m=48` strong-match gate and clamping `dp.result` to `draft.n_max` only when auto-prepended (`common/speculative.cpp`).
    2. `src/models/qwen35.cpp:717` and `src/models/qwen35moe.cpp:696` assigned `res->t_h_nextn = cur` before `ggml_get_rows(ctx0, cur, inp_out_ids)`, causing `GGML_ASSERT(ggml_are_same_layout(src, dst))` whenever `ctx_dft` ran `n_tokens > 1, n_outputs == 1` with `embeddings_nextn_masked=true` (`qwen4exp.cpp:673` already had the fix). Fixed both to match `qwen4exp.cpp`.
  - Opt-in `NV_OPT_MTP_FUSE_CATCHUP=1` (default **OFF**): skips redundant `MTP::process()` catch-up decode on single-seq pure-KV MTP rounds and folds accepted tokens `1..n_acc` + `id_last` into `draft()` step `0` (with `flush_pending()` for `ngram-simple` preemption, `h_out_row=0` for masked `dev_rows`, and `ctx_dft` 2-bucket `sched_no_out` routing for `N=1` vs `N>1`).
  - `nsys` `27B-QAD` (`-n 128`, `150W`, `FUSE=0` vs `1`): **`143,106 -> 139,246` launches (`-3,860`)**, **`4303.00 -> 4228.37 ms` GPU kernel time (`-74.63 ms, -1.73%`)**, **`24,496 -> 23,960` AllReduces (`-536`)**, but `0.5-5 ms` host gaps rose **`151 -> 163`** (`+12` rebuilds from 2-slot `Meta stc_compute[2]`).
  - Clean ANSI-stripped paired ABBA (`llama-cli -n 384 --temp 0 --reasoning-budget 0`, `150W`, `24/24` runs `0` errors, `ms/r = ml / tg * 1000`, `+/-0.1%` repeatability, with `ctx_dft` 2-bucket cache):
    - **`Flash-Next Q4_K_M`**: prose `31.23 -> 30.86 ms/r` (**`-1.20%`**, `dft 3.77->3.68`), code `32.08 -> 31.71 ms/r` (**`-1.15%`**, `dft 3.76->3.81`).
    - **`Qwen4 UD-Q4_K_XL`**: prose `20.26 -> 20.30 ms/r` (`+0.17%`, `dft 2.92->2.98`), code `20.04 -> 20.21 ms/r` (`+0.86%`, `dft 2.93->3.13`).
    - **`Qwen3.8-27B NVFP4-QAD`**: prose `37.87 -> 38.22 ms/r` (`+0.92%`, `dft 5.69->6.02`), code `38.22 -> 38.56 ms/r` (`+0.87%`, `dft 5.68->6.11`).
  - Gate verdict: left `NV_OPT_MTP_FUSE_CATCHUP` opt-in (`default OFF`) because `2-slot` `Meta stc_compute[2]` thrashing when `n_accepted` varies across `0..n_max` turns `-74.6 ms` GPU savings into `+0.86..+0.92%` wall-clock regression on `Qwen4 code` / `27B-QAD` (unblocks once a 4-slot graph cache or whole-pass CUDA Graph lands).
  - Verified default-env repro of `Flash-Next` prose (`Invalid input batch.`): **PASS** (`rc=0`, `63.8 t/s`).

- **Dead-end: O(1) `64K` Short-Suffix Hash Table in `ngram-simple` (`NV_OPT_FAST_NGRAM`, 2026-12-21, REVERTED)**:
  - Tested 3 variants of a `64K` (`pos1`, `pos2`, `512 KiB`/seq) suffix index in `common/speculative.cpp` chained with `draft-mtp` across `code`, `repoedit` (140-line `bench_trio_tensor.py` refactor), and `prose` (`150W`, paired ABBA, `n=384`):
    1. **3-gram (`1-hit 4-gram` or `2-hit agreeing 3-gram`), `cap=4/5`**: initial explicit `--spec-type ngram-simple,draft-mtp --spec-draft-n-max 2 --spec-ngram-simple-size-m 4` collapsed `Qwen4 repoedit` to `71.9 t/s` (`46.9 ms/r` vs `19.8 ms/r`) despite raising `mean_len 2.56 -> 3.36` (`100/93/85/81%` acc). `nsys` (`scratch/nsys_qwen4_m4.sqlite`) caught the root cause: **`common/common.h:423` `need_n_rs_seq()` stayed at `draft.n_max=2`, so `draft.size()=4 > llama_n_rs_seq(ctx_tgt)` forced a `32.4 ms` D2H GDN state checkpoint (`2,864` `cudaMemcpyAsync`, `60x 524 KiB` + `990x 4 KiB` per GPU) on every `ngram-simple` round** (`tools/server/server-context.cpp:3954`). Raising `n_rs_seq` and `n_outputs_max_per_seq` to match `fast_cap` (`4`/`5`, `rs_replay=true`) removed the checkpoint (`46.9 -> 24.48 ms/r`), but still regressed every model due to higher `N=5/6` verify cost (`Qwen4 pp3 15.98 ms -> pp5 19.66 ms, +3.68 ms`) and lower acceptance (`~80%` vs `~98%`): `Qwen4 code 119.90->106.15 (-11.47%)`, `repoedit 134.35->114.35 (-14.89%)`, `prose 100.90->98.45 (-2.43%)`; `27B-QAD code 90.00->81.45 (-9.50%)`, `repoedit 116.90->105.65 (-9.62%, ml 3.95->4.91, ms/r 33.79->46.48)`, `prose 64.40->68.40 (+6.21%)`; `Flash-Next code 71.85->65.75 (-8.49%)`.
    2. **3-gram, `cap=draft.n_max` (same verify bucket, no `n_rs_seq` bump)**: `Qwen4 code 113.70->118.00 (+3.78%)`, `repoedit 133.40->131.75 (-1.24%, acc 96.7%->86.1%)`, `prose 97.60->102.00 (+4.51%)`; `27B-QAD code 89.10->90.05 (+1.07%)`, **`repoedit 117.10->106.90 (-8.71%, tail_match=True, acc 98.6%->87.7%)`**, `prose 67.70->66.85 (-1.26%, 2/6 false pos)`.
    3. **4-gram longest-suffix match (`>=6`-gram or `2-hit agreeing 4-gram`), `cap=draft.n_max`**: eliminated prose false positives (`0` hits on `Qwen4` and `27B-QAD`), `Qwen4 code 113.55->122.25 (+7.66%, noise/ml drift, ms/r 20.56->20.61)`, `repoedit 137.25->136.60 (-0.47%, acc 97.7%->97.1%)`, `prose 99.75->97.05 (-2.71%)`; `27B-QAD code 87.60->91.00 (+3.88%)`, **`repoedit 116.80->110.00 (-5.82%, tail_match=True, acc 98.6%->92.4%)`**, `prose 66.85->64.95 (-2.84%)`; `Flash-Next code 75.95->71.05 (-6.45%, ng acc 3/18=17%)`, `repoedit` OOM at `-c 3072`, `prose 62.20->59.40 (-4.50%)`.
  - Verdict: reverted `common/speculative.cpp` and `common/common.cpp` cleanly to `4b3dcab92`. Legacy `12`-gram `common_ngram_simple_draft` already takes only `0.1-0.2 ms` total on `1.5K`-tok `repoedit` while holding `97-99%` accuracy; shorter `4/6`-gram matches preempt `draft-mtp` on wrong lines and lose `5.8-8.7%` TG. Note: if explicit `ngram-simple` with `size_m > draft.n_max` is ever used on hybrid GDN models, `need_n_rs_seq()` must match `size_m` to avoid the `32.4 ms` D2H checkpoint.

- **Dead-end / Kill-gate stop: Whole-Pass 2-GPU `Meta` CUDA Graph via Device-Counter `spin-AR` (`lesscode-04`, 2026-12-21, NO PRODUCTION EDITS)**:
  - Built standalone proof `scratch/mb_2gpu_spin_graph.cu` (`sm_60`, `STACK:0 LOCAL:0`, `REG:24` on `spin_ar_fp16_kernel`, `0` edits to `ggml-backend-meta.cpp` or `allreduce.cu`): chains `80 x (20 dummy kernels + 1 FP16 spin-AR)` with per-block device-memory step counter `d_step[bid]` + 2 ping-pong slots (`s = token & 1`) captured into 1 `cudaGraphExec_t` per GPU (`1,680` nodes/GPU, `cudaStreamCaptureModeRelaxed`).
  - Correctness verified: `0` deadlocks and `bad=(0,0) steps=(80000,80000)` across 1,000 replays (80,000 ARs) for both `spin_p2p_vram` and `spin_pinned_host` at `4096` and `16384` floats.
  - Timing on `2x P100` (`150.00 W` PL, `500` replays, persistent worker thread `graph_persist` vs `eager_spin` and vs current `allreduce.cu` 2-kernel event-AR `eager_2k_event`):
    - `dummy_iters=0` (`2.12 us/launch` floor), `4096` floats (`8 KB` FP16 wire): `eager_2k_event 3.716 ms`, `eager_spin 4.152/4.189 ms`, `graph_persist` `p2p_vram 3.537 ms` (`-0.615 ms` vs eager spin, **`-0.179 ms` vs baseline**), `pinned_host 3.483 ms` (`-0.706 ms` vs eager spin, **`-0.233 ms` vs baseline**).
    - `dummy_iters=0`, `16384` floats (`32 KB` FP16 wire): `eager_2k_event 3.994 ms`, `p2p_vram graph_persist 3.843 ms` (`-0.637 ms` vs eager spin, **`-0.151 ms` vs baseline**), `pinned_host graph_persist 4.138 ms` (`-0.734 ms` vs eager spin, **`+0.144 ms` slower vs baseline**).
    - `dummy_iters=40` (`2.20 us/launch`): `4096` `4.200 -> 4.032 ms` (**`-0.168 ms` vs baseline**, `-0.794 ms` vs eager spin); `16384` `4.580 -> 4.392 ms` (**`-0.188 ms` vs baseline**, `-0.723 ms` vs eager spin).
    - `dummy_iters=200` (`3.36 us/launch`): `4096` `6.116 -> 5.897 ms` (**`-0.219 ms` vs baseline**, `-0.864 ms` vs eager spin); `16384` `6.502 -> 6.256 ms` (**`-0.246 ms` vs baseline**, `-0.792 ms` vs eager spin).
  - Real `nsys` gap check confirms why (`deviceId=0`, decode slice):
    - `Qwen4-m4` (`scratch/nsys_qwen4_m4.sqlite`, `bins/102`, `4,162` kernels): `3,549` non-AR gaps `<= 2 us` (`2.49 ms`), only `103` non-AR gaps `2-50 us` (`0.55 ms`, **`0.22 ms/1680k`**); `ar_gap` `1.66 ms` (`0.67 ms/1680k`), `ar_dur` `1.37 ms`.
    - `27B-QAD` (`scratch/nsys_27b_fuse0.sqlite`, `bins/101`, `4,791` kernels): `3,471` non-AR gaps `<= 2 us` (`2.41 ms`), only `98` non-AR gaps `2-50 us` (`0.67 ms`, **`0.24 ms/1680k`**); `ar_gap` `3.86 ms` (`1.35 ms/1680k`), `ar_dur` `5.21 ms` (plus `6.31 ms` in `>50 us` `ctx_dft` rebuild gaps).
    - `Flash-Next` (`scratch/nsys_fn_100_on.sqlite`, `bins/100`, `4,694` kernels): `3,593` non-AR gaps `<= 2 us` (`2.56 ms`), `404` non-AR gaps `2-50 us` (`1.90 ms`, **`0.68 ms/1680k`**); `ar_gap` `2.91 ms` (`1.04 ms/1680k`).
  - Kill-gate verdict: **STOP** without touching `ggml-backend-meta.cpp` or `allreduce.cu`. On `sm_60`, the hardware command processor itself incurs `~2.07 us/node` even inside a single 1,680-node CUDA Graph (`3.483 ms` for 1,680 empty nodes), and host launch overhead is already hidden behind compute; total saving is `0.615-0.866 ms` vs `eager_spin` (`< 1.0 ms` kill gate) and only `0.151-0.246 ms` vs the existing 2-kernel P2P event-AR baseline. The `>50 us` gaps on `27B-QAD` are `ctx_dft` rebuilds (`4-slot` graph cache territory), not kernel launch overhead.

- **Enable `--moe-cache-mib` Under `-sm tensor` (`Meta` TP) + Fix `sched_no_out` `build_graph` Swap Bug (`lesscode-05`, `bins/103_6e83e79`, 2026-12-21, KEPT)**:
  - Changes (`4 files, +46/-18 lines`, CPU/host-side only, 0 CUDA kernel edits):
    1. `ggml/src/ggml-backend-meta.cpp`: allowed `offset != 0` in `ggml_backend_meta_set_tensor_async` (falling back to `ggml_backend_meta_buffer_set_tensor` if unaligned to `chunk_size_full`), and fixed per-shard `ggml_backend_tensor_set_2d_async` offset from full-tensor `offset` to `(size_t) i_start * chunk_size_j`.
    2. `src/llama-model.cpp`: stripped `"moe_cache."` and optional `"<digits>."` group prefix in `llama_meta_device_get_split_state` so cached expert banks/views and scales inherit exact TP split axes/granularity.
    3. `src/llama-moe-cache.cpp`: removed the `model.has_meta_device()` throw stub, accepted `GGML_BACKEND_DEVICE_TYPE_META` in device discovery, queried `"ggml_backend_register_host_buffer"` on `ggml_backend_meta_simple_backend(backend, 0)` for in-place `mmap` pinning, and kept Meta direct-I/O ranges expert-aligned (`offs/size % nb[2] == 0`, `size + skew0 <= slot_size`).
    4. `src/llama-context.cpp`: fixed a silent pre-existing bug where `NV_OPT_VERIFY_2BUCKET` (`sched_idx == 0`) called `model.build_graph(gparams)` with `sched` BEFORE swapping `sched` and `sched_no_out`, causing `llama_moe_cache::build_lookup` to bind `slots` to the wrong scheduler and skip `moe_cache::copy()` on every `n_tokens <= 2` token (only `170+54=224` lookups instead of `~6,144` on 64-token `raw` decode, confirmed with `NV_OPT_VERIFY_2BUCKET=0`: `4,958+1,629` lookups). Fixed via RAII `sched_swap_guard` wrapping `graph_params`, `build_graph`, and `graph_compute`.
  - Operational requirements discovered on Linux:
    - `--no-repack` is needed for CPU-offloaded `Q4_K`/`Q5_K` layers so `llama_moe_cache_is_host_weight` accepts them (otherwise `CPU_REPACK` disables the cache).
    - `GGML_CUDA_REGISTER_HOST=1` is critical on Linux (`ggml-cuda.cu:184` defaults to `0`): without it, `cudaMemcpy2DAsync` stages from pageable `mmap` RAM (`Q8_0` `PP 13.3 / TG 39.4 t/s` vs pinned **`PP 112.0 / TG 57.9 t/s`**!).
    - Pre-existing bonus bug noticed (not fixed here): `llama-perplexity` hits `decode: backend sampling supports at most 1 outputs per sequence (seq_id 0 had 2)` under default `backend_sampling=true` (`bins/101`); pass `--no-backend-sampling` for `llama-perplexity`.
  - Verification (`2x P100 150.00 W -sm tensor -fa 1 -ctk nvfp4 -ctv nvfp4 -b 512 -ub 512`):
    - `Qwen4 UD-Q4_K_XL` `llama-perplexity` (`README.md` 2 chunks, `f16` KV, `--no-backend-sampling`): `base_gpu 3.4042 +/- 0.3353`, `ncmoe8_cpu_norepack 3.3639 +/- 0.3256`, `ncmoe8_cache4096 3.4319 +/- 0.3390`, `ncmoe8_cache1024 3.4183 +/- 0.3366`, `ncmoe8_cache1024_cpu025 3.4436 +/- 0.3423` (note: `ub=512` exercises `ubatch > 8` path; post-fix `raw` decode verified coherent on `q4_nc8_c4096_pin1_raw`: `rc=0`, `PP=70.5 TG=64.4`, `5,674 hits / 753 misses = 88.28%`, `pinned 3712 MiB` in `0.10s`).
    - **`Qwen4-35B-A3B Q8_0` (`55.9 GB`, `-c 4096`, `code` prompt `n=256`, `150W`)**:
      - `-ncmoe 12 --no-repack` OFF: `raw` `PP 18.5 / TG 43.0`, `mtp2` `PP 23.0 / TG 61.9` (`ml=2.77`).
      - `-ncmoe 16 --no-repack` OFF: `raw` `PP 20.8 / TG 44.2`.
      - `-ncmoe 16 --moe-cache-mib 6144` (`1,926 slots = 47.0%`, unpinned): `cs=0` `PP 13.3 / TG 39.4` (`93.14%` hit), `cs=0.5` `PP 14.0 / TG 41.2` (`91.74%`), `cs=1.0` `PP 13.4 / TG 39.7` (`84.48%`).
      - **`-ncmoe 16 --moe-cache-mib 6144` + `GGML_CUDA_REGISTER_HOST=1`**: `raw` **`PP 112.0 (+438%) / TG 57.9 (+31.0%)`** (`92.91%` hit); `mtp2` **`PP 94.7 (+312% vs nc12 off) / TG 85.3 (+37.8% vs nc12 off)`** (`ml=2.73`, `90.11%` hit, `pinned 13,056 MiB`).
      - Note: `-ncmoe 12 --moe-cache-mib 6144` OOM'd cleanly (`cudaMalloc 3071.16 MiB` on GPU 0).
    - **`Flash-Next Q4_K_M` (`-c 32768`, `-ncmoe 6 --no-repack`, `code` prompt `n=256`, `150W`)**:
      - OFF: `raw` `PP 44.4 / TG 39.1`, `mtp2` `PP 40.3 / TG 56.1` (`ml=2.41`, `2,373 MiB` free total).
      - `cache 3072` (`100.0%` slots, unpinned, `raw`): `cs=0` `PP 44.6 / TG 40.9` (`92.43%`), `cs=0.5` `PP 16.1 / TG 39.7` (`92.53%`).
      - `cache 3072` + `GGML_CUDA_REGISTER_HOST=1` (`raw`, `n=96`): **`PP 82.8 (+86%) / TG 43.0 (+10%)`** (`85.65%`, `pinned 2,825 MiB` in `1.1s`, coherent Python).
      - **`cache 1536` + `GGML_CUDA_REGISTER_HOST=1` (`mtp2`, `54%` slots)**: **`PP 115.4 (+186%) / TG 64.3 (+14.6%)`** (`ml=2.34`, `87.55%` hit, `837 MiB` free total).

- **Zero-mask `I32` indexed sparse `QSA` + chunked `lightning_indexer` (`104_3fbad0d`, `NV_OPT_FA_QSA`, default ON, KEPT)**:
  - **Root causes & dead-ends found via `nsys` (`prof_qsa*_d0/d65k.sqlite`)**:
    - v1 custom `nv130_fa_qsa_indexed_d256_kernel` + unfused `get_rows` `sel_idx` regressed `pp2048` (`1807 -> 1245 t/s` at `d=0`, `1424 -> 1028` at `d=65k`): `k_get_rows_float` (`16.65 s` / `24.5 ms/call`) + `k_get_rows_float_vec` (`15.54 s` / `22.9 ms/call`) ate 80% of the loss, and redundant per-query NVFP4 dequant inside 1-token CTAs took `12.14 / 21.31 ms/call` vs `flash_attn_tile_hfma2` sparse `2.03 / 8.39 ms/call`.
    - Per-layer `ggml_view_2d(pool_mask)` inside chunked loop triggered 10x redundant H2D uploads (`+639 MiB` at `65k`, `+1320 MiB` at `132k`); hoisting `pool_mask_chunks`/`tail_idxs_chunks` into `build_inp_kpool` cut `132k` `Meta()` compute from `1991.50 -> 801.04 MiB`.
    - Routing `NQ=1` `i32_sel` to `fattn-tile` forced full-cache `NVFP4 -> F16` dequant per token (`tg64 @ 196k` `66.94 -> 42.12 t/s`); routing `NQ=1` to `fattn-vec` keeps `NVFP4` in registers and restores/beats `tg64`.
  - **Final implementation (`11 files, +327/-51`)**: `top_k_sel_idx_kernel` in `top-k-mask.cu` emits flat `KV_max`-compatible `I32` `[rows | counts]` (0 B dense `[n_kv, n_tokens]` mask, `0` `compact_mask`), `q_chunk=256` chunking in `qwen4exp.cpp` when `n_pool * n_tokens > 8M` with hoisted chunk views, `fattn-tile` sparse for prefill (`maskh == nullptr`), and `fattn-vec` for `NQ=1` decode. Runtime toggle: `NV_OPT_FA_QSA=0`.
  - **Next `pp2048 @ 200k` bottleneck found (`prof_qsa0_d65k.sqlite`)**: `lightning_indexer_kernel_tile` runs in **`GGML_TYPE_F32`** (`79 ms/step` at `65k`, `~237 ms/step` at `196k`, `mem_idx = 1600 MiB` at `320k`), plus `pool_mask` PCIe upload (`201 MiB/step` at `196k`) and `top_k_radix` (`17 ms/step` at `65k`). Address in Task 02 (compact `kpool` `F16`/`F8` `mem_idx`).
  - **Gates**: `cuobjdump` `STACK:0 LOCAL:0` (`sm_60/61/75`: `top_k_sel_idx_kernel` `REG:40/40/53`, `flash_attn_ext_vec_hfma2` `nvfp4` `d=256`); `test-backend-ops` `FLASH_ATTN_EXT` `4496/4496` & `TOP_K_MASK` `3/3` PASS; `llama-perplexity` (`README.md`, 2 chunks, `n_ctx=2048`, `nvfp4` KV) `1.8038 +/- 0.05791 -> 1.7962 +/- 0.05725`; greedy `--temp 0` coherent Python.
  - **`Qwen4 UD-Q4_K_XL` (`2xP100 150W -sm tensor -fa 1 -ctk/-ctv nvfp4 -b/-ub 2048 -t 8`)**:
    - `d=0`: `pp2048 1807.43 -> 1830.45 (+1.27%)`, `tg64 85.10 -> 85.03 (-0.08%)`.
    - `d=32768`: `pp2048 1551.30 -> 1580.55 (+1.89%)`, `tg64 76.28 -> 77.82 (+2.02%)`.
    - `d=65536`: `pp2048 1423.89 -> 1450.73 (+1.89%)`, `tg64 74.16 -> 75.84 (+2.27%)`.
    - `d=131072`: `pp2048 1239.17 -> 1267.25 (+2.27%)`, `tg64 70.12 -> 72.21 (+2.98%)`.
    - `d=196608`: `pp2048 1096.71 -> 1118.32 (+1.97%)`, `tg64 66.94 -> 68.70 (+2.63%)`.
    - Max ctx VRAM: `c=262144` (`-ub 2048`) `QSA=0` OOM (`2596.07 MiB` fail) vs `QSA=1` PASS (`Meta() compute = 1054.65 MiB`); `c=327680` PASS (`KV 900 MiB`, `mem_idx 1600 MiB`, `compute 1247.59 MiB`).

- **Compact `mem_idx` (`pooled` VRAM + `raw` `CUDA_Host` UVA) + `split_fa` `meta` alloc fix + `FP8` fused indexer (`105_560c3a7`, `NV_OPT_COMPACT_KPOOL`, default ON; `NV_OPT_KPOOL_FP8`, default OFF, KEPT)**:
  - **Changes (`11 files, +580/-59`)**:
    1. `ggml/include/ggml-backend.h`, `ggml/src/ggml-backend-meta.cpp`: added `ggml_backend_meta_host_buffer_type(dev)` (per-sub-device `CUDA_Host` meta buft) and `split_fa` root-walk in `ggml_backend_meta_buffer_type_get_alloc_size` so split `FLASH_ATTN_EXT` reserves local Q/K/V head slice instead of full-model KV (`-768 MiB/GPU` at `768k`).
    2. `ggml/src/ggml-cuda/ggml-cuda.cu`: allowed `CUDA_Host` strictly for `cache_idx_r_*` in `SET_ROWS` (dst) and `GET_ROWS` (`src[0]`).
    3. `src/llama-memory-hybrid-idx.{h,cpp}`, `src/llama-kv-cache.{h,cpp}`, `src/llama-model.cpp`, `src/models/qwen4exp.cpp`: split `mem_idx` into compact VRAM `pooled [128, kv_size/4 + pad]` (`cache_idx_k_lN`, `F16` default or `F8_E4M3` via `NV_OPT_KPOOL_FP8=1`) and `CUDA_Host` UVA `raw [128, kv_size]` (`cache_idx_r_lN`, `F16`); added O(1) dirty-gated `kpool_slots_prune()` / `n_slots_synced` slot allocator; wired `set_state_k_ext(&kpool_raw_k)` for lossless `state_write`/`state_read`; capped `init_full()` `n_new_res` at `1024`.
    4. `ggml/src/ggml-cuda/convert.cu`: added `dequantize_block_nvfp4_f16_rows` (`REG:15/15/14 STACK:0 LOCAL:0` across `sm_60/61/75`).
    5. `ggml/src/ggml-cuda/lightning-indexer.cu`: templated `lightning_indexer_kernel_vec_f16_indexed<8, 32, IS_FP8>` to decode `F8_E4M3` pooled keys directly with `no_fp8_e4m3x4_to_half2x2_raw` (fixed `FP8` decode drop `49.42 -> 63.99 / 69.44 t/s`).
  - **Gates**: `cuobjdump` `STACK:0 LOCAL:0` (`sm_60/61/75`) on `convert.cu.o` (`nvfp4_f16_rows` `REG:15/15/14`) and `lightning-indexer.cu.o` (`vec_f16_indexed<0/1>` `REG:48/48/63`); `test-backend-ops` `GET_ROWS 242/242`, `SET_ROWS 225/225`, `FLASH_ATTN_EXT 4496/4496`, `LIGHTNING_INDEXER 264/264` PASS; greedy `--temp 0` (`def fib(n):`) identical across `0:0`, `1:0`, `1:1`; `llama-perplexity` (`README.md`, 2 chunks, `n_ctx=2048`, `nvfp4` KV, `--no-backend-sampling`): `0:0 1.8070 +/- 0.05849`, `1:0 1.8037 +/- 0.05797`, `1:1 1.8003 +/- 0.05760`.
  - **768k (`-c 786432`) VRAM on `2x 16GB P100` (`Qwen4 UD-Q4_K_XL`, `150W`, `-sm tensor -fa 1 -ctk/-ctv nvfp4`)**:
    - `mem_idx` VRAM: `3840.00 MiB/GPU` -> **`485.00 MiB/GPU` (`F16`, `-3355 MiB`, `7.92x`)** / **`242.50 MiB/GPU` (`FP8`, `15.84x`)** (+ `1920 MiB` `CUDA_Host` RAM).
    - `-ub 1024` (no MTP): `F16` **PASS** (`Meta() = 15645 MiB`, `497 MiB` free, `77.7 t/s`); `FP8` **PASS** (`Meta() = 15402 MiB`, **`981 MiB` free**, `77.1 t/s`).
    - `-ub 256` with `draft-mtp n=2 -ctkd/-ctvd nvfp4`: OOM at `ctx_dft` `sched_reserve` (`896.09 MiB` second compute buffer).
    - Pure `tg64` (`p=0 -n 64`, `150W`, no `state_read` invalidation): `d=131072` `K=0 72.43` vs `K=1 F16 72.69 (+0.36%)`; `d=196608` `K=0 69.65` vs `K=1 F16 69.82 (+0.24%)` vs `K=1 FP8 69.44 (-0.30%)`.
    - Note on `llama-bench -p 2048 -n 64`: `pp2048` `d=0..196k`: `K=0 1770/1423/1247/1109` vs `K=1 F16 1821/1446/1261/1114` vs `K=1 FP8 1777/1425/1251/1114`; `tg64` after `pp2048` dipped `68.5 -> 64.2` because `llama-bench`'s `state_seq_set_data` calls `mem_idx_stale_set(seq_id, 0)`, forcing a one-shot re-pool of all `49,152` pools from `CUDA_Host` raw keys on token 0 (`~500 MiB` PCIe read). Note also `nsys` hangs inside `CUPTI` on `COMPACT=1 d=131k` (non-`nsys` runs finish cleanly).

- **Tensor-Split Shared Experts (`0` Extra ARs) + Hybrid `q8_0` `DSV4_HC` Kernels + `split_fa` `draft-mtp` Fix (`106_92c7270`, code `2cb75cebe` + `92c7270f7`, 2026-12-21, KEPT)**:
  - **Changes (`3 files, +351/-52`)**:
    1. `ggml/src/ggml-backend-meta.cpp` (`2cb75cebe`): clamped `split_fa` `alloc_size` with `std::max(alloc_size, ggml_nbytes(tensor))`. Fixes `ggml-alloc.c:605: GGML_ASSERT(parent_size >= node_size)` introduced by `560c3a7ba` under `Qwen4 draft-mtp` (bisected: `103_6e83e79` PASS `90.5 t/s`, `104_3fbad0d` PASS `84.1 t/s`, `105_560c3a7` FAIL even with `NV_OPT_COMPACT_KPOOL=0`). Keeps `768k` compute scratch identical (`1292.27 MiB`).
    2. `src/llama-model.cpp` (`92c7270f7`): added `LLM_ARCH_QWEN4EXP || LLM_ARCH_QWEN35MOE` to the `pattern_ffn_{up,gate,down}_shexp_weight` TP split block. Existing `ggml-backend-meta.cpp` `get_i_delayed_branch` (`absorb_muls` + `skip_unrelated`) + `get_i_delayed` already merges `(moe_out) + (ffn_shexp * shared_gate)` into one AllReduce: `nsys` verified **`ar_p2p` identical (`2800 == 2800`, 0 extra ARs)**. Also halves `q8_0_pack_y_h2_sm60` launches (`2860 -> 1460`, `-1,400` kernels, `-2.31 ms` per `p4+n32` slice) and frees **`-63.3 MiB/GPU`** (`11673 -> 11609.68 MiB` model buffer, **`625 MiB` free** at `-c 786432 -ub 1024`).
    3. `ggml/src/ggml-cuda/nv130-norm-fp4.cu` (`92c7270f7`):
       - `q8_0_hc_down_scale_silu_packed_sm60`: kept `128t` (4 warps/CTA) for `BN == 1`; switched `BN >= 2` to 1-warp/row (`32t`, `4 super4/warp`, zero SMEM, zero `__syncthreads()`, `yds.y * 2.0f` for 2 lanes/block).
       - `q8_0_hc_up_pre_hfma2_u4_sm60`: added 16-lane/row variant (`8 lanes/super4` = exact 128B coalesced `qs` per quarter-warp, `REG:38..56`, `STACK:0`, `LOCAL:0`) for `(WQ8 || WH2) && BN >= 2` and `(!WQ8 && !WH2) && BN >= 3`.
  - **Dead-ends rejected via `mb_hc_roofline`/`mb_hc_shootout`/`nsys`**:
    - `hc_down` persistent exact-wave (`g56`/`g112`) and `2r_256t`: slower than `1r_32t` in ring buffer (`24-slot 54.3 MB >> 4 MB L2`; `roofline pure_read_bw 2.26 MB = 6.64 us / 340.6 GB/s`, `hc_down_memonly = 7.16 us`).
    - `hc_down` `32t` 1-warp/row at `BN == 1`: beat `128t` in standalone ring buffer (`8.55 vs 9.62 us`), but regressed slightly in real `nsys` `BN=1` decode (`med=9.54 mean=9.62` vs `128t` `med=9.31 mean=9.43`), so reverted `BN == 1` to `128t` while keeping `32t` for `BN >= 2` (`BN=4` `nsys` `16.80 -> 16.07 us`, `-4.3%`).
    - `hc_up` `1wpr` (`32 lanes/row`), `IH_PAR=2/4`: slower than `u4` `16 lanes/row` (`BN=3 Q8: 15.75 base -> 12.73 u4 -> 20.54 1wpr`).
    - `hc_up` `u4` at `BN=1,2 !Q8`: slightly slower than `8 lanes/row` (`7.71 vs 8.24 us` at `BN=1`).
    - `Part A` alone (`src/llama-model.cpp` only) gave `Qwen4`: `pp4 225.94->227.84 (+0.84%)`, `pp512 1594.93->1625.14 (+1.89%)`, `pp2048 1514.13->1542.21 (+1.85%)`, `tg64 84.66->85.53 (+1.03%)`.
  - **Verification (`2x P100 150.00 W -sm tensor -fa 1 -ctk/-ctv nvfp4`, `bins/105_560c3a7` vs `bins/106_92c7270`)**:
    - `cuobjdump` `STACK:0 LOCAL:0` across `sm_60/61/75` (`hc_down_packed` `sm_60` `REG:64/72/96/70`, `SHARED:0` for `BN>=2`; `hc_up_u4` `sm_60` `REG:38..56`).
    - Greedy `--temp 0` (`def fib(n):`) identical on `Qwen4` raw and `Flash-Next` raw.
    - `Qwen4 UD-Q4_K_XL` `llama-bench` ABBA (`r=3`): `pp4` `226.88 -> 233.72` (**`+3.02%`**), `pp512` `1594.43 -> 1626.17` (**`+1.99%`**), `pp2048` `1514.88 -> 1542.23` (**`+1.81%`**), `tg64` `84.47 -> 85.32` (**`+1.01%`**).
    - `Flash-Next Q4_K_M` `llama-bench` ABBA (`r=2`): `pp4` `124.03 -> 126.96` (**`+2.36%`**), `pp512` `875.61 -> 885.19` (**`+1.09%`**), `pp2048` `843.88 -> 853.22` (**`+1.11%`**), `tg64` `50.74 -> 51.80` (**`+2.09%`**).
    - `Qwen4` `draft-mtp n=2` coding (`n=256`, `--temp 0 --seed 42 --backend-sampling`, default `COMPACT_KPOOL=1`, vs `104_3fbad0d`): matched `mean len 2.42 vs 2.41` (`149` accepted): **`117.34 -> 124.13 t/s` (`+5.79%`, `8.52 -> 8.06 ms/tok`)** (`NEW_B1`: `123.82 t/s`, `mean len 2.45`).
    - `nsys` (`p=4 -n 32`, `NV_OPT_COMPACT_KPOOL=0`, dev0): `ar_p2p 2800 == 2800`, `q8_0_hc_up_pre_hfma2_u4_sm60` `17.28 -> 15.33 us (-11.3% at BN=4)`, `q8_0_gemm_hfma2_small_n_sm60` `73.39 -> 70.56 ms`, `q8_0_pack_y_h2_sm60` `2860 -> 1460` (`6.38 -> 4.07 ms`), total dev0 GPU time `402.68 -> 399.66 ms` (`52,835 -> 51,435` kernels).
    - `768k` (`-c 786432 -b 1024 -ub 1024`, F16 pooled): **PASS** (`Meta() = 15581 = 11609.68 + 2679 + 1292.27 MiB`, **`625 MiB` free**, `92.0 t/s` prompt / `59.2 t/s` 8-tok gen).
    - Note: `test-backend-ops -o DSV4_HC` reports `no test case matches the filters`; `draft-mtp` + `split_fa` regression fixed cleanly in `2cb75cebe`.

- **Reuse Intact Compact `kpool` VRAM Across `clear(false)` + `state_read` (`107_223f226`, code `223f2261a`, 2026-12-21, KEPT)**:
  - **Root cause**: `llama-bench` (and slot-reset callers) invoke `llama_memory_clear(ctx, false)` right before `llama_state_seq_set_data`; `llama_memory_hybrid_idx::clear(false)` wiped `kpool_lay` via `kpool_slots_reset()` and forced `mem_idx_stale_set(-1, 0)` even though `kpool_pooled_bufs` and `kpool_raw_bufs` were untouched, forcing a `~65 ms` PCIe re-pool of all `49,152` pools on token 0 (`d=196608`).
  - **Changes (`6 files, +130/-8`, host-side only, 0 CUDA edits, 0 format change)**:
    1. `src/llama-io.h`, `src/llama-context.cpp`: added `read_tensor_skip_if_equal` using chunked `256 KiB` `ggml_backend_tensor_get` + `memcmp` (safe on `Meta()` host buffers where `tensor->data` is a virtual address; verified via `gdb` SIGSEGV fix).
    2. `src/llama-kv-cache.{h,cpp}`: added optional `bool * k_unchanged` to `state_read_{sinfo,data}`.
    3. `src/llama-memory-hybrid-idx.{h,cpp}`: saved single-use `kpool_lay_saved` + `mem_idx_stale_saved` on `clear(false)` (cleared on `clear(true)`, `state_drop`, `kpool_layout_update`, or after `state_read`); added `kpool_try_reuse_on_state_read` checking exact `(pos, cell)` prefix + byte-identical raw host keys; clamped `sq.n_slots_synced` on trim/reset.
  - **Verification (`Qwen4 UD-Q4_K_XL`, `2x P100 150.00 W`, `-b 2048 -ub 2048 -p 2048 -n 64 -d 196608`, `r=2`)**:
    - `pp2048 @ d196608`: `106 (K=1)` `1096.38 +/- 62.23` -> **`107 (K=1)` `1138.50 +/- 6.41 t/s` (`+3.84%`, beats `K=0` `1117.47 +/- 15.25`)**.
    - `tg64 @ d196608`: `106 (K=1)` `65.39 +/- 1.10` -> **`107 (K=1)` `69.75 +/- 7.58 t/s` (`+6.67%`, beats `K=0` `69.57 +/- 1.10`)**.
    - Also verified `d=2048` smoke (`rc=0`, no segfault).

- **Task 04: Wide SMEM `Q6_K N=2..4` & `RPW=4` `Q8_0 N=1..2` Small-N (`108_52bbe21`, code `52bbe218f`, 2026-12-21, KEPT)**:
  - **Changes (`1 file, +205/-5`: `ggml/src/ggml-cuda/nv130-q-hfma2.cu`, 0 extra VRAM, 0 extra launches, `#if NV130` inside `__global__`)**:
    1. Added `q6k_gemm_small_n_wide_hfma2_sm60<BN, ROWS, WARPS, SB_TILE, MIN_B>` for `!HAS_GATE && M >= 1792 && BN in {2, 3, 4}`:
       - `BN=2`: `ROWS=4, WARPS=4, SB_TILE=8` (`n_sb%8==0`, else `4`), `REG:105/115, SMEM:10240/5120`.
       - `BN=3`: `ROWS=4, WARPS=4, SB_TILE=8` (`n_sb%8==0`, else `4`), `REG:127/128, SMEM:15360/7680` (halves `sYh` loads and barriers vs `base`).
       - `BN=4`: `ROWS=2, WARPS=8, SB_TILE=8` (`n_sb%8==0`), `REG:107, SMEM:20480`.
    2. Parameterized `q8_0_gemm_hfma2_small_n_sm60<BN, X_PADDED, HAS_GATE, RPW_OVR=0, WARPS=4>` and dispatched `RPW=4` on padded `!HAS_GATE`:
       - `N=1 && M>=6144`: `<1, true, false, 4, 4>` (`REG:45, g=384 b=128`).
       - `N=2 && M>=4096`: `<2, true, false, 4, 2>` (`REG:55, g=768 b=64`).
  - **Dead-ends / reverted (measured, not kept)**:
    - `q8_0_shflx_k8_sm60<BN=1..3>`: slower than `q8_0_gemm_hfma2_small_n_sm60` in microbench (`BN=1 M=6144: 30.83 vs 29.67 us`, `BN=3 M=4096: 31.39 vs 27.64 us`, `BN=3 M=2048: 21.90 vs 15.01 us`); `BN=3 R_ROWS=2` won `-2.5%` in microbench (`37.16 vs 38.12 us`) but regressed `pp3` in `llama-bench` (`197.05 vs 197.85`) and added `STACK:40` on `sm_61/75` via `NO_DEVICE_CODE` -> reverted.
    - `q8_0_gemm_hfma2_small_n_sm60<3, true, false, 4, 2>` (`M=4096..6143, BN=3`): won microbench (`26.84 vs 29.65 us`) but ate the entire `Q6_K BN=3` `MTP n=2` win (`ver` delta `-0.02 ms` vs `-0.12 ms`) -> reverted.
    - `q8_0` retire-counter `Split-K=2/4` (`M<=1024`): `M=1024` is `0x` post-Task 03, saved only `0.24-0.39 us` at `M=1024`/`M=256 GT=1 BN=2..3`, and lost at `M=256 GT=1 BN=1` (`6.17 vs 5.78 us`) -> not added.
    - `q6k_nosmem_ldg` (drop SMEM on `Q6_K N=2..4`): `-26..-47%` slower than SMEM broadcast (`BN=3: 781.69 vs 533.53 us`).
  - **Verification (`2x P100 150.00 W -sm tensor -fa 1 -ctk/-ctv nvfp4`, `bins/107_223f226` vs `bins/108_52bbe21`)**:
    - `cuobjdump`: `STACK:0 LOCAL:0` on all 7 new instantiations across `sm_60`, `sm_61`, `sm_75`.
    - `test-backend-ops`: `MUL_MAT type_a=q8_0` `127/127 PASS`, `type_a=q6_K` `71/71 PASS`.
    - `nsys` `Qwen4 MTP n=2` (`43,421` kernels exact match, `NV_OPT_COMPACT_KPOOL=0`):
      - `q6k_gemm_small_n` `lm_head` (`N=3`, `208.6 MB`, `17x`): `546.20 -> 446.16 us` (**`-100.04 us/rnd`, `-18.3%`, `381.9 -> 467.5 GB/s`**).
      - `q8_0_small_n` `M=6144 BN=2` (`30x`): `37.69 -> 33.64 us` (**`-10.7%`, `354.7 -> 397.4 GB/s`**).
      - `q8_0_small_n` `M=6144 BN=1` (`30x`): `29.64 -> 28.09 us` (**`-5.2%`, `451.0 -> 475.9 GB/s`**).
      - `q8_0_small_n` `g=64` (`shexp_gu`, `680x`): `10.56 -> 9.98 us` (`7.18 -> 6.79 ms`).
      - Total GPU time: `dev0 454.415 -> 450.368 ms (-4.05 ms, -0.89%)`, `dev1 454.156 -> 449.961 ms (-4.20 ms, -0.92%)`.
    - `nsys` `pp3` (`p=3 -n 0 -r 3`): `dev0 74.242 -> 74.207 ms`, `dev1 73.962 -> 73.900 ms` (`0.00%` regression).
    - `Qwen4 UD-Q4_K_XL` `llama-bench` ABBA (`-b 2048 -ub 2048, r=3`): `tg128` `86.34/86.12 -> 87.18/87.08` (**`+1.04%`**); `pp2` `147.66 -> 147.79` (`+0.09%`, prior ABBA `+0.58%/+0.28%`); `pp1/pp4/pp2048` flat. Note: `pp3` `llama-bench` wall-clock showed `199.18 -> 197.28` despite `nsys` confirming `0.00%` GPU diff (`74.24 vs 74.21 ms`).
    - `Qwen4` coding ABBA (`bench_trio_tensor.py --n-tokens 384`): `mtp_n2` `ver` `16.55/16.61 -> 16.39 ms` (`ms/rnd 19.57/19.60 -> 19.41/19.12`); `dflash2_n3` `ver` `18.60/18.88 -> 18.56/18.69 ms` (`ms/rnd 22.79/23.05 -> 22.64/22.80`; prior run before dropping `q8_0<3,4,2>`: `18.82 -> 18.545 ms, -1.46%`).

- **Task 05: 4-Slot Graph Cache, Default `FUSE_CATCHUP`, `auto-ngram 12`, & Batched `Meta` D2H (`109_7411767`, code `741176763`, 2026-12-21, KEPT)**:
  - **Changes (`7 files, +212/-55`, host-only C++, 0 CUDA edits)**:
    1. `ggml/src/ggml-backend-meta.cpp`: bumped `N_COMPUTE_SLOTS` and `N_GRAPH_SLOTS` `2 -> 4`, converted `stc_compute` to `std::array`, searched all `N_COMPUTE_SLOTS` starting from `stc_compute_index` in `simple_tensor` and `graph_compute`.
    2. `src/llama-context.{h,cpp}`: bumped `N_GRAPH_SLOTS` `2 -> 4` with `sched_extra[2]` and monotonic `gf_rebuild_counter` eviction guard; routed `ctx_dft` `n_tokens` `{1,2,3,>=4}` to slots `{0,1,2,3}` and `ctx_tgt` `{<=2, 3, 4, >4/pp}` to `{0, 2, 3, 1}` (reusing main `sched` buffer for `N>4` burst verify at 0 extra VRAM); flipped `NV_OPT_MTP_FUSE_CATCHUP` default ON.
    3. `common/arg.cpp`, `common/common.h`, `common/speculative.{h,cpp}`: added `common_speculative_apply_auto_ngram` called after `params.lr.init()` (prepends `ngram-simple` capped to `NV_OPT_AUTO_NGRAM_M=12` before `draft-mtp` so `server_output_limits` sizes `per_seq=13` and `need_n_rs_seq()` sizes `n_rs_seq=12`); flipped `NV_OPT_MTP_FUSE_CATCHUP` default ON.
    4. `ggml/src/ggml-backend-meta.cpp`: batched multi-segment/multi-replica `SPLIT_AXIS_0` D2H reads (`n_segments > 1 || nr[0] > 1`, `<= 4 MiB/GPU`) into one `ggml_backend_tensor_get` per GPU + CPU scatter. Root cause caught via `nsys`: `n_rs_seq=12` (`nr[0]=13` on `spk/spv/spgb`) caused `12,360` `4 KiB` + `6,240` `32 B` D2H copies and `+12,918` `cudaStreamSynchronize` (`-15..-22%` prompt speed).
  - **Verification (`2x P100 150.00 W -sm tensor -fa 1 -ctk/-ctv nvfp4`, `bins/108_52bbe21` vs `bins/109_7411767`)**:
    - `nsys` `TokenBucket` (`auto-ngram 12`, `9/9` drafts, `99/108` tok, `gr=48`): `512 KiB` GDN checkpoints unchanged (`240 == 240`, `19.10 ms`); `4096 B` D2H **`12,360 -> 0`**, `32 B` D2H **`6,240 -> 0`**, `cudaMemcpyAsync` **`29,331 -> 12,561 (-57.2%, 718.16 -> 341.40 ms)`**, `cudaStreamSynchronize` **`23,422 -> 5,282 (-77.4%)`**, `pp` **`258.7 -> 287.8 t/s`** under `nsys`.
    - `Qwen4 UD-Q4_K_XL` (`MTP n=2`, `ABBA`): `prose` `tg 102.9 -> 105.3` (`pp 159.9 -> 149.4`, recovered from `121.4`; `dft 3.03 -> 2.65 ms -12.5%`); `coding` `dft 3.03 -> 2.70 ms (-10.6%)`; **`repoedit`** `pp 496.5 -> 480.9` (recovered from `424.4`), **`tg 173.5 -> 188.5 t/s (+8.6%, ml 2.98 -> 9.71, ng 12.35)`**.
    - `Flash-Next Q4_K_M` (`MTP n=2`): `prose` `pp 117.3 -> 116.3` (recovered from `93.9`), `tg 61.0 -> 64.1` (`dft 3.75 -> 3.25 ms -13.3%`). Note: `Flash-Next repoedit` aborted (`rc=-6`) identically on both `OLD` and `NEW` (pre-existing).
    - `27B-QAD NVFP4` (`MTP n=3`): `prose` `pp 114.0 -> 116.2`; `coding` graph reuse **`gr 30 -> 117 (4x)`**; **`repoedit`** **`pp 273.0 -> 275.8 (+1.0%)`**, **`tg 116.1 -> 125.8 t/s (+8.4%, ml 3.97 -> 9.57, ng 12.33)`**.
    - `768k` raw (`-c 786432 -b 1024 -ub 1024`): **PASS** (`87.4 / 58.9 t/s`). Note: `768k + MTP` OOMs (`+216 MiB` draft KV even with `-ctkd/-ctvd nvfp4`) under F16 pooled.

- **Task 06: `RPC=16` `hc_up_u4` & Small-M `Q8_0_H2` Reuse (`110_a20d1d2`, code `a20d1d219`, 2026-12-21, KEPT)**:
  - **Changes (`2 files, +74/-36`)**:
    1. `ggml/src/ggml-cuda/nv130-norm-fp4.cu`: ran `q8_0_hc_up_pre_hfma2_u4_sm60` at `RPC=16` (`128` CTAs, `256` threads, `MIN_B=4`) for `WH2 && !WQ8` (including `BN=1`), using 16-lane aligned `hmask` (`0x0000ffffu` / `0xffff0000u`) reductions to eliminate the 64-CTA 1.14-wave tail on 56 SMs. Updated `hc_up` lookahead to drop `WRITE_Q8` when all non-bypassed `Q8_0` consumers are `batch<=4, ne[2]==1, ne[3]==1, K%32==0`.
    2. `ggml/src/ggml-cuda/nv130-q-hfma2.cu`: allowed `q8_0_try_gemm_small_n_sm60` to serve small-M (`< min_m`) `!has_gate` `Q8_0 MUL_MAT` (e.g. GDN `ssm_beta_alpha_cat`, `M=32`) via `RPW=1, WARPS=1` (`grid=M, block=32`) strictly on `y_pack_cache_find` hit (returns `false` on miss).
  - **Verification (`2x P100 150.00 W -sm tensor`, `bins/109_7411767` vs `bins/110_a20d1d2`)**:
    - `cuobjdump`: `STACK:0 LOCAL:0` across `sm_60/61/75` (`72` hits, `0` bad); `hc_up_u4<1..4,0,0,1>` `REG:34/48/48/55`.
    - `test-backend-ops` `MUL_MAT type_a=q8_0`: **`127/127 PASS`**.
    - `Qwen4 UD-Q4_K_XL` PPL (`--no-backend-sampling`, `-c 256 -fa on`): `b=1` (`2` chunks) `5.3409 -> 5.2109 (+/- 0.80)`, `b=3` (`8` chunks) `7.4177 -> 7.3994 (+/- 0.59)`.
    - `nsys` `Qwen4 MTP n=2` (`t04_mtp_new.sqlite` vs `t06_mtp_new.sqlite`, `NV_OPT_COMPACT_KPOOL=0`): `hc_up_u4<3, WQ8=1>` **`493 -> 0` calls**, `mul_mat_vec_q<Q8_0>` **`510 -> 0` calls**; `hc_up_u4<3>` **`12.46 / 13.36 -> 10.96 us (-12.0% / -18.0%)`**, `hc_up_u4<4>` **`15.06 / 15.75 -> 12.67 us (-15.9% / -19.6%)`**, `hc_up_u4<2>` **`11.09 / 11.47 -> 10.08 us (-9.1% / -12.1%)`**; `ssm_beta_alpha_cat` `BN=4` `6.57 -> 5.78 us`, `BN=2` `5.30 -> 5.25 us`, `BN=3` `5.00 -> 5.14 us`.
    - `Qwen4 UD-Q4_K_XL` `llama-bench` ABBA (`-b 2048 -ub 2048, r=3`): `pp2048` `1862.89 -> 1860.85` (`-0.11%`), **`pp4` `235.14 -> 240.65 (+2.34%)`**, **`pp3` `196.83 -> 203.27 (+3.27%)`**, `pp2` `149.34 -> 149.85 (+0.34%)`, **`pp1` `85.01 -> 86.57 (+1.84%)`**, **`tg128` `88.62 -> 89.87 (+1.41%)`**.
    - `Qwen4` coding (`bench_trio_tensor.py --n-tokens 384`): pure `ver_ms` `none` **`11.75 -> 11.54 ms (-1.8%, 84.9 -> 86.4 t/s)`**, `mtp_n2` **`16.11 -> 15.76 ms (-2.2%, ms/rnd 18.78 -> 18.46, 122.1 -> 134.7 t/s with ml 2.29 -> 2.49)`**, `dflash2_n3` **`19.24 -> 18.62 ms (-3.2%, ms/rnd 23.36 -> 22.71, 94.2 -> 117.9 t/s with ml 2.20 -> 2.68)`**.
  - **Dead-ends rejected (`mb_hc_t06.cu`, `mb_hc_t06b.cu`)**: `hc_down` `PF=1` (`15.90 vs 14.29 us`), `hc_up` `PF=1` (`12.59 vs 11.96 us`), `hc_down` `2w/4w/sk2/sk4` (all slower than `1w_32t_lb8_ldg` `14.29 us`), and TP-splitting `hc_up` (`+5.2 us` P2P AR > `2.36 us` saved).

- **Task 07: `q6k_gemv_sb1_r2_hfma2_sm60` MoE Down & `sm_60`-only Build Fix (`111_bf54a10`, code `bf54a10e2` + `80cc0e47a`, 2026-12-21, KEPT)**:
  - **Changes**:
    1. `ggml/src/ggml-cuda/nv130-q-hfma2.cu` (`80cc0e47a`): fixed `sm_60`-only host stub build by guarding `iq*_sm60` tables with `#if !defined(__CUDA_ARCH__) || NV130`; reconfigured `build-exp` to `CMAKE_CUDA_ARCHITECTURES=60` (`libggml-cuda.so` `169M -> 101M`).
    2. `ggml/src/ggml-cuda/nv130-q-hfma2.cu` (`bf54a10e2`, `+165`): added `q6k_gemv_sb1_r2_hfma2_sm60` (`n_sb==1, !HAS_GATE, ne01>=16, g=(M/16,8,3), b=64`) loading both rows of the shared `super_q6_K_x4` struct before computing (`ILP=2`), halving CTAs and redundant in-CTA SMEM Y-packs.
  - **Verification (`2x P100 150.00 W -sm tensor`, `sm_60`, `bins/110_a20d1d2` vs `bins/111_bf54a10`)**:
    - `cuobjdump`: `REG:56 STACK:0 SHARED:640 LOCAL:0`; `MUL_MAT_ID type_a=q6_K`: **`5/5 PASS`**.
    - `nsys` `Qwen4 MTP n=2` (`t06_mtp_new.sqlite` vs `t07_mtp_new.sqlite`, `NV_OPT_COMPACT_KPOOL=0`): `g=(*,8,3)` **`33.70 -> 27.08 us (-19.6%)`**, `g=(*,8,4)` **`43.91 -> 35.27 us (-19.7%)`**, `g=(*,8,2)` **`24.11 -> 22.12 us (-8.3%)`**, `g=(*,8,1)` **`17.70 -> 12.87 us (-27.3%)`**.
    - `Qwen4 UD-Q4_K_XL` `llama-bench` ABBA (`-b 2048 -ub 2048, r=3`): **`pp4` `240.19 -> 243.65 (+1.44%)`**, **`pp3` `202.41 -> 205.29 (+1.42%)`**, **`pp2` `149.58 -> 151.02 (+0.96%)`**, `tg128` `89.75 -> 89.94 (+0.21%)`, `pp2048` flat (`1861.54 -> 1860.06`).
    - `Qwen4` coding (`bench_trio_tensor.py --n-tokens 384`): `none` `11.54 -> 11.55 ms`, **`mtp_n2` `ver 16.28 -> 15.85 ms (-2.64%, ms/rnd 18.94 -> 18.57, 148.4 t/s at ml=2.76)`**, `dflash2_n3` `ver 18.25 -> 18.27 ms` (`ms/rnd 22.66 -> 22.37`).
  - **Dead-ends rejected (`mb_moe_q56_t07.cu`, `mb_moe_q56_t07b.cu`)**: global prepacked `Yh/Yds` for `q6k_sb1` (`34.61 vs 27.35 us`), `q6k_sb1` `r4`/`r8` (`32.95/35.77 us`), `q4k/q5k gate+up` `SB_PF` (`39.98/58.62 vs 32.68/43.75 us`, `REG:119/156`), and serial/1-row/4-warp `q4k/q5k gate+up` variants.

- **Task 08: `q8_0 N=3 M=128..1023 !HAS_GATE` Wave-Fill (`112_322bcb5`, code `322bcb5b5`, 2026-12-21, KEPT)**:
  - **Changes (`1 file, +6/-1`, `ggml/src/ggml-cuda/nv130-q-hfma2.cu`)**: dispatched `<3, true, false, 1, 1>` (`g=256 b=32`, `REG:62 STACK:0 LOCAL:0`) on padded `q8_0 N=3 !HAS_GATE M=128..1023` (previously `g=32 b=128`, leaving 24/56 SMs idle) and set `WARPS==1` `minBlocksPerMultiprocessor=16`.
  - **Verification (`2x P100 150.00 W -sm tensor`, `sm_60`, `bins/111_bf54a10` vs `bins/112_322bcb5`)**:
    - `test-backend-ops` `MUL_MAT type_a=q8_0`: **`127/127 PASS`**.
    - `nsys` `t08c_mtp_new.sqlite` vs `t07_mtp_new.sqlite`: `q8_0<3> M=256 !GATE` **`7.48 -> 5.62 us (-24.9%)`** with zero neighbor regressions (`M=2048 10.68`, `M=4096 28.34`, `M=6144 37.87`, `shexp_gu 9.34`, `GDN 18.40`, `ssm_conv 8.86 us`).
    - `Qwen4 UD-Q4_K_XL` `llama-bench` ABBA (`-b 2048 -ub 2048, r=3`): `pp3` `204.59 -> 205.03 (+0.22%)`, `tg128` `90.16 -> 90.24 (+0.09%)`.
  - **Reverted via `nsys` diff**: `M>=2048 r4_w2` regressed `M=2048` (`10.68 -> 11.92 us, +11.6%`); `M>=4096 r4_w2` won `M=4096` (`28.35 -> 25.36 us`) and stayed flat on `M=6144` (`37.90 -> 38.05 us`) but regressed neighbors (`shexp_gu +1.26 us`, `GDN +0.87 us`, `ssm_conv +0.81 us`, `pp3 205.81 -> 203.59, -1.08%`); `M=256 HAS_GATE=1 r1_w1` was flat (`9.34 -> 9.31 us`).

- **Task 09: `PROLOGUE=true` in `gated_delta_net_small_n_f2_sm60` (`113_e5072b8`, code `e5072b8e0`, 2026-12-21, KEPT)**:
  - **Changes (`1 file, +42/-2`, `ggml/src/ggml-cuda/gated_delta_net.cu`)**: added `bool PROLOGUE = false` template parameter to `gated_delta_net_small_n_f2_sm60` and dispatched it from `ggml_cuda_op_gated_delta_net_prologue` on `NV130` (`S_v==128, n_tokens 1..8`, 16B-aligned `q/k`), switching `g=(16,1,8) b=(32,4) r=108` `float` -> `g=(16,1,32) b=(32,2) r=56/64` `float2` (`50%` vs `25%` occupancy).
  - **Verification (`2x P100 150.00 W -sm tensor`, `sm_60`, `bins/112_322bcb5` vs `bins/113_e5072b8`)**:
    - `cuobjdump`: `REG:56` (`REPLAY=false`), `REG:64` (`REPLAY=true`), `STACK:0 SHARED:0 LOCAL:0`.
    - `test-backend-ops -o GATED_DELTA_NET`: **`94/94 PASS`**; `Qwen4 PPL b=3` (`--no-backend-sampling`): `7.4146 +/- 0.58977` (vs `7.3994 +/- 0.58755`).
    - `nsys` `t09_mtp_new.sqlite` vs `t08c_mtp_new.sqlite`: `GDN` small-N **`17.74 -> 17.32 us (-2.4%)`**.
    - `Qwen4 UD-Q4_K_XL` `llama-bench` ABBA (`-b 2048 -ub 2048, r=3`): **`tg128` `90.43 -> 91.76 t/s (+1.47%, +1.33 t/s, peak 91.82)`**, **`pp1` `87.35 -> 88.15 (+0.92%)`**, `pp2` `152.25 -> 152.42`, `pp3` `205.43 -> 205.10`, `pp4` `245.71 -> 245.71`.

- **Task 10: Single-load `k_reg/q_reg` RMSNorm in `GDN PROLOGUE` (`114_67116be`, code `67116beaf`, 2026-12-21, KEPT)**:
  - **Changes (`1 file, +11/-4`, `ggml/src/ggml-cuda/gated_delta_net.cu`)**: replaced redundant `gdn_rms_norm_scale` `float4` loads in `gated_delta_net_small_n_f2_sm60<..., PROLOGUE=true>` with 16-lane sum-of-squares reductions over `k_reg`/`q_reg` (`REG:60/64 STACK:0 SHARED:0 LOCAL:0`).
  - **Verification (`2x P100 150.00 W -sm tensor`, `sm_60`, `bins/113_e5072b8` vs `bins/114_67116be`)**:
    - `nsys` `t10_mtp_new.sqlite` vs `t09_mtp_new.sqlite`: `GDN` **`17.32 -> 16.74 us (-3.3%, cumulative 17.74 -> 16.74 us -5.6%)`**, zero regressions.
    - `Qwen4 PPL b=3` (`--no-backend-sampling`): `7.4146 -> 7.4052 (+/- 0.587)`.
    - `Qwen4 UD-Q4_K_XL` `llama-bench` ABBA (`-b 2048 -ub 2048, r=3`): `pp3` `206.22 -> 206.85 (+0.31%, peak 207.39)`, `pp4` `247.13 -> 247.06`, `pp2` `152.97 -> 152.87`, `pp1` `88.66 -> 88.36`, `tg128` `91.82 -> 91.70`.

- **Task 11: `half2 Q` + `chunk16` `HFMA2` in `lightning_indexer_kernel_tile` (`115_50bc9e2`, code `50bc9e280`, 2026-12-21, KEPT)**:
  - **Changes (`1 file, +48/-0`, `ggml/src/ggml-cuda/lightning-indexer.cu`)**: staged `q_shared` as `half2` instead of `float2` on `NV130` (`SMEM` `33,280 -> 24,960 B`, enabling 2 CTAs/SM) and accumulated dot products via `chunk16` `half2` `__hfma2` flushed to `float` every 32 elements (`REG:48 STACK:0 LOCAL:0`).
  - **Verification (`2x P100 150.00 W -sm tensor -ctk/-ctv nvfp4`, `sm_60`, `bins/114_67116be` vs `bins/115_50bc9e2`)**:
    - `test-backend-ops -o LIGHTNING_INDEXER`: **`264/264 PASS`** (note: pure full-length `half2` failed 3/264 tolerance checks; `chunk16` passed all 264).
    - `nsys` `Qwen4 d=65536 pp2048` (`t11_d65k_old.sqlite` vs `t11_d65k_new.sqlite`): `lightning_indexer_kernel_tile` **`2676.56 -> 1567.05 ms` (`-1109.51 ms`, `1239.15 -> 725.49 us`, `-41.5%`)**, `dev0` `38207.62 -> 37516.63 ms`. Note: neighbors drifted slightly (`maxwell_hgemm_256x128_tn +147 ms`), likely thermal/power after sustained prefill.
    - `Qwen4 UD-Q4_K_XL` `llama-bench` ABBA (`-b 2048 -ub 2048, -d 65536 -p 2048 -n 32`): **`pp2048 @ d65536` `1464.24 -> 1532.87 t/s (+4.69%, +68.6 t/s)`**, `tg32 @ d65536` flat (`70.01 -> 70.01 t/s`).

- **Task 12: `Reg-Q` `lightning_indexer_kernel_tile` & Parallel-Scan `top_k_radix_select` (`116_7cb8620`, code `8f7efcf06` + `7cb86205f`, 2026-12-21, KEPT)**:
  - **Changes**:
    1. `ggml/src/ggml-cuda/top-k.cu` (`8f7efcf06` + `7cb86205f`): replaced `tid==0` serial 256-bin loop in `top_k_radix_select<256,8>` with warp/block `__shfl_up_sync` scan + `__ldg` reads (`REG:72 -> 32`, `SMEM:1024 -> 32 B`, `STACK:0 LOCAL:0`). Reverted `float4` path in `top_k_radix_histogram` after `nsys` caught `+1.9%` regression (`373.42 -> 380.41 ms`).
    2. `ggml/src/ggml-cuda/lightning-indexer.cu` (`7cb86205f`): eliminated `q_shared` on `NV130` (`KEY_LANES==32, N_EMBD==128, HEADS_PER_PASS==N_HEAD`) by preloading `half2 Q` into registers and broadcasting via `__shfl_sync`, dropping `SMEM` `24,960 -> 16,768 B` (`3` CTAs/SM, `REG:40 STACK:0 LOCAL:0`).
  - **Verification (`2x P100 150.00 W -sm tensor -ctk/-ctv nvfp4`, `sm_60`, `bins/115_50bc9e2` vs `bins/116_7cb8620`)**:
    - `test-backend-ops`: `LIGHTNING_INDEXER` **`264/264 PASS`**, `TOP_K` **`534/534 PASS`**.
    - `nsys` `Qwen4 d=65536 pp2048` (`t13_d65k_new.sqlite` vs `t11_d65k_new.sqlite`): `lightning_indexer_kernel_tile` **`1567.05 -> 1263.17 ms` (`-303.88 ms`, `725.49 -> 584.80 us`, `-19.4%`; cumulative from `114`: `2676.56 -> 1263.17 ms, -52.8%`)**; `top_k_radix_select` **`211.63 -> 140.53 ms` (`-71.10 ms`, `24.49 -> 16.26 us`, `-33.6%`)**; `histogram` flat (`373.42 -> 373.48 ms`).
    - `Qwen4 UD-Q4_K_XL` `llama-bench` ABBA (`-b 2048 -ub 2048, -d 65536 -p 2048 -n 32`): **`pp2048 @ d65536` `1530.46 -> 1540.28 t/s (+0.64%, peak 1545.67; cumulative from `114`: `1464.24 -> 1540.28 t/s, +5.19%, +76.0 t/s`)`**, `tg32 @ d65536` flat (`69.94 -> 69.79 t/s`).
  - **Dead-ends rejected (`mb_topk_t12.cu`, `mb_li_regq.cu`)**: `top_k_radix` `1cta_reg12` at `ncols=16k/32k` (`359.5/672.5 us` vs `231.4/431.0 us` 4-pass), `top_k_radix_histogram` `float4` (`373.42 -> 380.41 ms` in `nsys`), and streaming per-chunk `SHFL` Q (`1.506` vs `1.283 ms` preloaded).

- **Task 13: `fp4_gemv_gate_pack` `(256, 2)` & Remove Stale `splitk2` Dispatch (`117_22176cc`, code `22176cc11`, 2026-12-21, KEPT)**:
  - **Changes (`1 file, +2/-10`, `ggml/src/ggml-cuda/nv130-fp4.cu`)**:
    1. Relaxed `fp4_gemv_gate_pack_hfma2_sm60` `__launch_bounds__(256, 3)` -> `(256, 2)` (`REG:80 -> 92`, `STACK:0 SHARED:64 LOCAL:0`) and hoisted `gsup` pointer calculation before `__ldg` loads.
    2. Removed stale FP32 `fp4_gemv_splitk2_hfma2_sm60` dispatch (`attn_gate` `grid_x=192` now routes directly to `FP16_ACC` `fp4_gemv_hfma2_sm60`, dropping `__threadfence()`, `atomicInc()`, pool alloc, and flag memset).
  - **Verification (`2x P100 150.00 W -sm tensor -ctk/-ctv nvfp4`, `sm_60`, `bins/116_7cb8620` vs `bins/117_22176cc`)**:
    - `test-backend-ops` `MUL_MAT type_a=nvfp4`: **`92/92 PASS`**.
    - `nsys` `27B-QAD tg64` (`qad_tg64.sqlite` vs `qad_tg64_t15.sqlite`): `gate_pack` **`101.75 -> 96.41 us (-5.2%, 6.512 -> 6.170 ms/tok)`**; `attn_gate` `splitk2` `28.00 us` (`1.064 ms/tok`) -> `fp4_gemv_hfma2` `28.27 us` (`1.074 ms/tok`); `dev0` **`21.271 -> 20.869 ms/tok (-0.402 ms/tok)`** (`tg64` `42.69 -> 43.52 t/s` under `nsys`).
    - `27B-QAD` `llama-bench` ABBA (`-b 2048 -ub 2048, -p 1 -n 128, r=3`): **`pp1` `43.41 -> 44.25 t/s (+1.92%)`**, **`tg128` `44.82 -> 45.89 t/s (+2.38%, +1.07 t/s)`**.
  - **Note on next `27B-QAD` bottleneck**: `g=192` `attn_gate` (`8.85 MB`) runs at `28.27 us` (`313 GB/s`) vs `g=320` `ssm_out` (`8.85 MB`) at `22.7 us` (`390 GB/s`) -- `mb_fp4_body2.cu` showed `2w x 4r` (`b=64, g=384`) hits `20.49 us` (`432 GB/s`). Also `mul_mat_scale_dense` runs `94x/tok` (`0.384 ms/tok`) after `fp8_mr4`.

- **Task 14: Fold `F8_E4M3` Weight Scale into `mmvf` / `mul_mat_vec_f_mr4_sm60` (`118_868fbd0`, code `868fbd083`, 2026-12-21, KEPT)**:
  - **Changes (`2 files, +20/-9`, `ggml/src/ggml-cuda/ggml-cuda.cu`, `ggml/src/ggml-cuda/mmvf.cu`)**:
    1. In `ggml_cuda_mul_mat`, pass `fusion` to `ggml_cuda_mul_mat_vec_f` and return `true` when `scale_fold && src0->type == GGML_TYPE_F8_E4M3 && dst->ne[1] == 1 && ggml_is_contiguous(ggml_get_src_scale(dst, 0))`.
    2. Added dedicated `has_scale` template fast path to `mul_mat_vec_f_mr4_sm60<T, false, true>` (`REG:56`, `STACK:0 SHARED:0 LOCAL:0`) so scale-only `F8_E4M3` GEMVs avoid the heavy `has_fusion=true` (`REG:68`) path that regressed `mr4` by `+18.9 ms` (`+4.87 us` on `g=64`) in the first `nsys` check (`qad_tg64_t16.sqlite`).
  - **Verification (`2x P100 150.00 W -sm tensor -ctk/-ctv nvfp4`, `sm_60`, `bins/117_22176cc` vs `bins/118_868fbd0`)**:
    - `test-backend-ops` `MUL_MAT type_a=f8_e4m3`: **`132/132 PASS`**.
    - `nsys` `27B-QAD tg64` (`qad_tg64_t15.sqlite` vs `qad_tg64_t18.sqlite`): `mul_mat_scale_dense` **`6,110 -> 0` (`24.94 -> 0.00 ms`, `-0.384 ms/tok`)**; `mul_mat_vec_f_mr4_sm60` `190.42 -> 193.46 ms`; `dev0` total **`1737.95 -> 1713.02 ms (-24.93 ms)`**; steady-state wall/tok **`22.787 -> 22.370 ms (-0.417 ms/tok)`**.
    - `27B-QAD` `llama-bench` ABBA (`-b 2048 -ub 2048, -p 1 -n 128, r=3`): **`pp1` `44.30 -> 45.05 t/s (+1.68%)`**, **`tg128` `45.86 -> 46.67 t/s (+1.77%, +0.81 t/s)`** (cumulative from `116`: `44.82 -> 46.67 t/s`, `+4.13%`).
  - **Dead-end checked & reverted**: `fp4_gemv_hfma2_sm60<true, false, true, 2, 12>` (`g=384, b=64`) on `attn_gate` (`3072x5120`) was flat in real `nsys` (`qad_tg64_t17.sqlite`: `28.27 -> 28.24 us` despite `19.82 us` in `mb_fp4_body2.cu`); reverted. Root cause isolated with `mb_gdn_l2b.cu`: `GDN` writes `1.57 MB` of dirty F32 state `S` into the 4 MB L2, and `attn_gate` pays the deferred HBM writeback (`+3.75 us` even on a bare `8.85 MB` read). Also reverted `mul_mat_vec_f_mr4_sm60` `k_split2` (`g=64 -> 128`, `10.82 -> 9.20 us` in `qad_tg64_t19.sqlite`, but neighbor small kernels regressed `+4.5 ms` and ABBA dropped `46.71 -> 46.56 t/s`).

- **Task 15: Resident-K Paired-Key `.H0_H0/.H1_H1` `T64xK64` `lightning_indexer` (`119_af5f2c0`, code `af5f2c0ac`, 2026-12-21, KEPT)**:
  - **Changes (`1 file, +267/-0`, `ggml/src/ggml-cuda/lightning-indexer.cu`)**:
    1. Added `lightning_indexer_kernel_tile_t64_sm60<TYPE_K>` for `N_EMBD=128, N_HEAD=4, n_batch>=32` (`__launch_bounds__(256, 3)`, `REG:78`, `SHARED:20,480 B`, `STACK:0 LOCAL:0`, `3 CTAs/SM`): `16x16` thread grid covering `64 tokens x 64 keys`, resident `k_smem[128][32]` paired-key `half2` (`16 KB`, loaded once via 2-row paired loads with 0 `STS.16` and 0 bank conflicts), streamed `q_smem[64][4]` `uint4` (`4 KB`, `LDS.128` broadcast), native `.H0_H0/.H1_H1` `HFMA2` with `chunk32` FP32 flush, and coalesced `float4` (`STG.128`) output + `uint2` mask load.
    2. Cuts LSU pressure `5.4x` vs `SHFL.IDX` + `LDS.U.32` (`mb_li_h0h1c.cu`: `1.385 -> 1.050 ms`, `6.20 -> 8.18 TF/s`, `-24.2%`).
  - **Verification (`2x P100 150.00 W -sm tensor -ctk/-ctv nvfp4`, `sm_60`, `bins/118_868fbd0` vs `bins/119_af5f2c0`)**:
    - `test-backend-ops` `-o LIGHTNING_INDEXER`: **`264/264 PASS`**.
    - `nsys` `Qwen4 d=65536 pp2048` (`t13_d65k_new.sqlite` vs `t23_d65k_new.sqlite`): `lightning_indexer_kernel_tile` **`1263.17 -> 848.88 ms` (`-414.29 ms`, `584.80 -> 393.00 us`, `-32.8%`; cumulative from `114`: `2676.56 -> 848.88 ms, -68.3%`!)**, 0 neighbor regressions.
    - `Qwen4 UD-Q4_K_XL` `llama-bench` ABBA (`-b 2048 -ub 2048, -d 65536 -p 2048 -n 0, r=2`): **`pp2048 @ d65536` `1553.04 -> 1596.27 t/s (+2.78%, +43.2 t/s; cumulative from 114: 1464.24 -> 1596.27 t/s, +9.02%, +132.0 t/s)`**.
  - **Dead-end checked & reverted**: `4 CTA/SM` `k_shared[64][57] + k_reg[2][8]` (`t20`/`t21_d65k_new.sqlite`) was flat even with `__ldg` (`1263.17 -> 1263.76 ms` at `REG:64`).

- **Dead-End: 3D/TMU Offload for INT4 Weights & SiLU LUT (`2026-12-23`, `GPU 1` `P100` `sm_60`, `scratch/tmu_int4/`, `STACK:0`, REJECTED)**:
  - **Context**: Tested whether non-CUDA 3D hardware (TMU `GL_RGBA4`, `BC4_UNORM`, linear filtering LUT, `tex1Dfetch`/SMEM byte LUT) can offload INT4->FP16 unpack or activations vs CUDA `LDG + PRMT -> HFMA2` (also checked `Muse-Glimmer-1.5-30B-INT4` layout: `fractional_q4`, `uint4 [0..15]`, `group_size=256`, `F16` `weight_scale`/`weight_offset`).
  - **`GL_RGBA4` interop (EGL + GL 4.6, driver `580.196.07`)**: `cuGraphicsGLRegisterImage` works, but driver silently expands `GL_RGBA4` to `RGBA8` (`cudaArrayGetInfo`: `x=8 y=8 z=8 w=8 f=1`, `64.06 MiB` for 67.1M weights = `8.01 bpw`). SASS emits `TEXS` + `F2F.F16.F32` per element.
    - Cache-resident (`56 SMs, 1328 MHz`): raw TMU `float4` `22.15 INT4/(SM*cyc)` (`1648.1 Gelem/s`), TMU `F2F->HFMA2` `19.39` (`1442.4`), `LDG u32 + PRMT->HFMA2` `14.83` (`1103.6`), hybrid `TMU+LDG` `13.83` (`1028.9`, not additive: shared tex/L1 pipe).
    - Pure ALU conversion: `F2FP` `2411.4 Gelem/s` (`REG:16`) vs `PRMT` `2213.6 Gelem/s` (`REG:26`).
    - Hardware bilinear filter (`cudaFilterModeLinear` on `RGBA8`): max abs error `0.00011` on `[0..15]` (`0.000008` on `[0..1]`), unusable for arbitrary weights.
    - HBM2 stream (67.1M weights): `TMU GL_RGBA4` (`64 MiB`) **`0.152 ms` (`442.6 Gelem/s`, `442.6 GB/s`)** vs `LDG u32 + PRMT` (`32 MiB`) **`0.088 ms` (`765.5 Gelem/s`, `382.7 GB/s`)**; `1.73x` slower due to 2x VRAM bloat.
  - **`BC4_UNORM` (`CU_AD_FORMAT_BC4_UNORM`, 8192x8192)**: real `4.00 bpw` (`32.00 MiB`), but HBM2 stream **`0.344 ms` (`97.4 GB/s`, `194.8 Gelem/s`)** scalar / `0.369 ms` (`181.8 Gelem/s`) 4x unroll - `5.6x` slower than `LDG u128` due to BC4 decoder/sample ceiling.
  - **256-entry byte LUT**: `tex1Dfetch<float2>` `230.3 Gelem/s`, SMEM `half2` `672.8 Gelem/s` vs `PRMT` `1095.0 Gelem/s` (`1319.6` bias-folded).
  - **`SiLU` 1024-entry 1D linear texture LUT (`[-8, 8]`)**: `0.005 ms` (`815.2 Gelem/s`, max err `0.007836`) vs SFU `t / (1 + __expf(-t))` `0.003 ms` (`1184.3 Gelem/s`).
  - **Real INT4 winner (`32 MiB` HBM2 stream, `Muse-Glimmer` layout)**: `LDG u128` (128-bit load = 32 weights) + `PRMT` with `-1024` bias folded into `gs=256` `weight_offset` hits **`0.061 ms` (`548.2 GB/s`, `1096.4 Gelem/s`)** - **`96%` of HBM2 ceiling** (`LDG u128` raw XOR: `0.059 ms`, `570.3 GB/s`), making unpack effectively free.

- **Dead-End: CUDA Graphs on `NV130` Decode (`2026-12-23`, `2x P100`, REVERTED)**:
  - Regressed `-sm tensor` decode `45.22 -> 44.81 t/s` and `-sm layer` decode `28.76 -> 28.61 t/s`; reverted.

- **Task 16: Compact Inline `kq_mask` (`122_065842d`, code `065842daf`, `2026-12-23`, KEPT, auto >=256 MiB)**:
  - **Changes (`14 files, +723/-85`)**: Replaced dense `F16 [n_kv, n_tps, 1, n_stream]` attention mask with compact `I32` `cmask` metadata (`8 B/cell` 1D, `16 B/cell` 2D) evaluated inline inside `nv130-fattn-gemm.cu`, `fattn-vec.cuh`, and `fattn-tile.cuh` with `preload_q()` + vectorized `int2` `__ldg` loads. Auto-enabled when worst-case dense F16 mask >= `256 MiB` (`NV_OPT_FA_NOMASK=1` forces on, `=0` forces off).
  - **Verification (`2x P100 -sm tensor`)**:
    - `test-backend-ops -b CUDA0 -o FLASH_ATTN_EXT`: **`4496/4496 PASS`**.
    - `cuobjdump`: `nv130-fattn-gemm.cu.o` `7/7` and `flash_attn_ext_vec_hfma2` **`STACK:0 LOCAL:0`**.
    - `27B-QAD` auto threshold verified: `c=32768 ub=2048` (`128 MiB`) stays dense; `c=65536 ub=2048` (`256 MiB`) enables `cmask` (`Meta() compute 4297.05 -> 4042.09 MiB`, `CUDA_Host 336.10 -> 81.14 MiB`, **`-254.96 MiB`**).
    - `Muse-1.5` `1M` ctx unlocked (`-ub 2048`): `nvfp4` fits (`Meta() 3373.96 MiB`, `CUDA_Host 112.19 MiB`, `39.26 t/s`, also with `DFlash`), `q8_0` fits (`34.59 t/s`), `f16 -ub 1024` fits (`41.52 t/s`). Saves `1037.92 MiB` at `262k`.
    - Greedy `--temp 0` A/B (`NOMASK=0` vs `1`): exact match on `27B-QAD` (`65k`) and `Muse-1.5` (`262k`).
    - `27B-QAD` ABBA throughput (forced `NOMASK=1` vs `0` with `int2`): `pp512@0 -0.08%`, `pp2048@0 -0.65%`, `tg64@0 -0.78%`, `pp512@16k -0.93%`, `pp2048@16k -1.79%`, `tg64@16k -1.84%` (hence auto >= `256 MiB` default).

- **Task 17: FP8 GEMV `ksplit<4,4>` & `mr8` (`123_ba2bc35`, code `ba2bc35ed`, `2026-12-23`, KEPT)**:
  - **Changes (`ggml/src/ggml-cuda/mmvf.cu`, `+203/-0`)**: Added `mul_mat_vec_f_fp8_ksplit_sm60<4,4,has_scale>` (`REG:56 STACK:0 SHARED:64`) for `128 <= nrows <= 1024` (fixes severe occupancy starvation: `M=512` went `64 -> 128` CTAs x 4 warps) and `mul_mat_vec_f_fp8_mr_sm60<8,2,has_scale>` (`REG:77..78 STACK:0`) for `nrows >= 4096` (halves `y` load/cvt overhead).
  - **Verification (`2x P100 -sm tensor`, `27B-QAD`)**:
    - `test-backend-ops -b CUDA0 -o MUL_MAT`: **`2883/2883 PASS`**. Greedy `--temp 0` A/B exact match (`122_065842d` vs `123_ba2bc35`).
    - `nsys` `27B-QAD tg64` (`dev0`): `mul_mat_vec_f` **`195.93 -> 184.53 ms (-11.40 ms, -5.8%)`** across `g=640 (37.84 -> 35.40 us)`, `g=768 (58.85 -> 56.55 us)`, `g=64 (11.25 -> 9.50 us)`. Total both GPUs **`392.44 -> 369.24 ms (-23.20 ms)`**.
    - Interleaved `tg128` (`r=3`, paired with thermal drift): `44.934 -> 44.966`, `44.829 -> 44.875`, `44.700 -> 44.725` (**mean `+0.034 t/s`, `+0.08%`**; consistent win in all 3 pairs).

- **Eval: `--no-warmup` on `llama-server` (`2026-12-23`, `2x P100`, `27B-QAD -c 16384 -np 1 MTP`, NOT ENABLED in `scratch/serve.py`)**:
  - `with_warmup`: startup `5.15 s`, first req `908.1 ms` (`pp 348.2 ms`, `tg 55.58 t/s`).
  - `--no-warmup`: startup `4.20 s` (`-0.95 s`), first req `1657.7 ms` (`pp 1117.4 ms`, `+769.2 ms`, `tg 57.64 t/s`). Total time-to-first-completion: `6.06 s -> 5.86 s` (only `-0.20 s`, shifts compile/JIT latency onto user's first request). Kept default warmup on in `scratch/serve.py`, updated `BIN_DIR` to `bins/123_ba2bc35`.

- **Task 18: Native `HFMA2` `GGML_TYPE_FQ4_256` (`Muse-Glimmer-1.5-30B-INT4`) Support (`124_5ffeb0e`, 2026-12-23, KEPT)**:
  - **Changes (`25 files`: format/GGUF/CPU/CUDA registration + `ggml/src/ggml-cuda/nv130-fq4.{cu,cuh}` + planar repack in `nv-pad.{cu,cuh}` + `LLAMA_FTYPE_MOSTLY_FQ4_256` label)**:
    1. Added exact `GGML_TYPE_FQ4_256 = 44` (`block_fq4_256 { half d; half o; uint8_t qs[128]; }`, `132 B / 256 weights = 4.125 bpw`, `w = (q + o) * d`) with zero-overhead tensor-planar load repack (`[qs: M*(K/2) 16B-aligned][do: M*(K/256) half2]`, handles odd `K/256` like TP `down_proj` `K=9984 -> 39`).
    2. `nv130-fq4.cu` regimes (all `STACK:0 LOCAL:0`): `N=1` planar `LDG.128` subnormal `mwpr` GEMV (`445 GB/s`); `N=2..4` double-buffered paired-row subnormal `HFMA2` (`fq4_smalln_pair_db_sm60` + `fq4_smalln_mwpr_sm60` for `M<=512`, lean `half2` offset folding `NMSE=1.8e-6..7.4e-6`); `N=5..128` `Reg-Y` warp-shfl + `.H0_H0/.H1_H1` PTX `HFMA2` + `Stream-K` (`3.7..11.1 TF`, periodic FP32 flush every `K=256`, `NMSE=5.5e-6`); `N>128` chunked `fq4_planar_to_fp16_u32_sm60` (`REG:13`, `513 GB/s`) + `nv130_select_hgemm_algo` (`ALGO2/3/5/6`, `12.2..15.5 TF`) + `fq4_f32_to_f16_vec4_sm60` + `ggml_cuda_nv130_f16_glu_to_f32`.
    3. Reverted a `32 MiB` `FP4_X_F16_CACHE_MAX_BYTES` probe after `Muse-Glimmer NVFP4` (`15.22 GiB`) hit OOM on `pp2048`.
  - **Verification (`2x P100 -sm tensor -fa 1 -b 2048 -ub 2048 -ctk/-ctv nvfp4`, `r=3`)**:
    - `cuobjdump`: `nv130-fq4.cu.o` & `nv-pad.cu.o` **`STACK:0 LOCAL:0`**.
    - `test-backend-ops`: `MUL_MAT fq4_256 73/73 PASS` (`NV_OPT_FQ4=1` and `0`), `GET_ROWS fq4_256 8/8 PASS`, `MUL_MAT nvfp4 92/92 PASS`, `test-quantize-fns` exit 0.
    - `llama-perplexity` (`wiki.test.raw`, `--no-backend-sampling -c 512 --chunks 16`): `FQ4_256` **`8.0261 +/- 0.33952`** vs `NVFP4` **`8.0318 +/- 0.34210`**.
    - Greedy `--temp 0` A/B (`NV_OPT_FQ4=1` vs `0`): `43.0 t/s` vs `2.4 t/s` coherent prefix match (`ftype : FQ4_256`).
    - `llama-bench` (`13.38 GiB` vs `15.22 GiB`, **`-1.84 GiB` VRAM**):
      - `pp1`: **`45.31`** vs `42.37` (`+6.9%`); `pp4`: `116.85` vs `124.02` (`-5.8%`, up from `81.15` v1 / `96.01` v2); `pp16`: **`205.38`** vs `174.28` (`+17.8%`); `pp64`: **`326.75`** vs `234.78` (`+39.2%`); `pp256`: **`359.11`** vs `353.43` (`+1.6%`); `pp512`: `406.48` vs `407.90` (`-0.3%`); `pp2048`: `424.21` vs `427.76` (`-0.8%`); `tg128`: **`44.43`** vs `41.01` (`+8.3%`).
    - `DFlash2` (`llama-cli -n 256 --temp 0`): `FQ4_256 + dflash-FQ4_256` **`59.8 t/s`** (`pp 182.5 t/s`) vs `NVFP4 + dflash-Q4_K_M` **`52.6 t/s`** (`pp 181.1 t/s`, **`+13.7%`**); no-draft `FQ4_256` `43.5 t/s` (`pp 196.2 t/s`).
  - **Key diagnosis**: Subnormal `no_int4x8` unpack beats `no_fp4_e2m1x8` by `16 us` on `N=4` fused `gate+up` (`253 vs 268 us`), and `fq4_smalln_pair_db_sm60` (`BTILE=4` double-buffered `sY`, `REG:107..110`) cut `pp4` `96.01 -> 116.85 t/s (+21.7%)`.

- **Task 19: `FQ4_256` v8b Small-N/Reg-Y/cuBLAS Tuning (`125_v8b`, 2026-12-23, KEPT)**:
  - **Changes (`ggml/src/ggml-cuda/nv130-fq4.cu` only)**:
    1. 32-bit stride/offset addressing (`uint32_t row_qs_stride`, `b_off`) in `fq4_gemv_n1_mwpr_sm60` (`77.1 -> 73.6 us`, `465.8 GB/s`) and `fq4_smalln_pair_db_sm60`.
    2. Routed `!has_gate N=2` to `fq4_smalln_pair_db_sm60<2,8,4,false,3>` (`95.6 -> 78.9 us` microbench) and tuned `MIN_CTAS` with `STACK:0` (`N=2 GU` `m3`, `N=4 GU` `m2`).
    3. Added `DB_Y=false` single-buffered 16 KB `sY` `BN=8` path for `N=5..8` (`186..193 us` S / `367..390 us` GU vs `340/684 us` 2x `BN=4` DB; `REG:125..128, STACK:0`).
    4. Added zero-PRMT subnormal `Reg-Y` (`MODE_SUB=1`, `fq4_pack_y_regy_sub_sm60`) for `N=9..64` (`BK=32, DB=0` for `N<=32`; `BK=16, DB=1` for `N<=64`); kept `PRMT-1024` (`MODE_SUB=0`) for `N=65..128`.
    5. Added `fq4_select_hgemm_algo` (`CUBLAS_GEMM_ALGO2` for `N==256 && M>=6656`) and local `32 MiB` X cache cap inside `nv130-fq4.cu` (`common.cuh` stays `24 MiB` so `NVFP4` does not OOM).
  - **Verification (`2x P100 -sm tensor -fa 1 -b 2048 -ub 2048 -ctk/-ctv nvfp4`)**:
    - `cuobjdump`: `44/44` kernels in `nv130-fq4.cu.o` **`STACK:0 LOCAL:0`**.
    - `test-backend-ops`: `MUL_MAT fq4_256` PASS (`NV_OPT_FQ4=1` and `0`), `GET_ROWS fq4_256` PASS; greedy `--temp 0` A/B coherent match (`NV_OPT_FQ4=1` `42.5 t/s` vs `0` `2.4 t/s`); `NVFP4` completes `pp1..pp2048` with no OOM; `DFlash2` `57.6 t/s` (`125 W`, `50-52C`).
    - `125 W` `v8b` vs `NVFP4` (`r=3` vs `r=2`): `pp1 44.67/42.38 (+5.4%)`, `pp2 75.96/80.42 (-5.5%)`, `pp4 119.43/124.44 (-4.0%)`, `pp8 148.11/151.61 (-2.3%, up from 120.01 in v6)`, `pp16 214.59/173.54 (+23.7%)`, `pp32 286.51/196.94 (+45.5%)`, `pp64 333.08/234.53 (+42.0%)`, `pp128 367.79/336.19 (+9.4%)`, `pp256 358.32/352.60 (+1.6%)`, `pp512 404.19/406.78 (-0.6%)`, `pp2048 424.79/427.41 (-0.6%)`, `tg128 44.24/41.02 (+7.8%)`.
    - `250 W` `v8b` vs `NVFP4` (`1328 MHz`, `r=3` vs `r=2`): `pp1 44.80/42.48 (+5.5%)`, `pp2 76.68/83.76 (-8.5%)`, `pp4 121.54/135.23 (-10.1%)`, `pp8 148.92/158.80 (-6.2%)`, `pp16 233.06/190.18 (+22.5%)`, `pp32 317.48/199.51 (+59.1%)`, `pp64 370.56/252.17 (+46.9%)`, `pp128 417.29/378.77 (+10.2%)`, `pp256 399.75/404.55 (-1.2%)`, `pp512 464.11/463.97 (+0.0%)`, `pp2048 493.64/490.32 (+0.7%)`, `tg128 44.98/41.79 (+7.6%)`.

- **Dead-End / Hardware Study: GP100 `HFMA2`/`FFMA`/`DFMA` Dual-Pipe & Packed Integer MACs (`2026-12-23`, `GPU 0`, NO PROD CODE)**:
  - **1-SM exact issue (`%%clock64`, 24-32 warps/SM, inline PTX)**: `SOLO HFMA2 1.824 w-op/c` (`116.7 MAC/c/SM`), `SOLO FFMA 1.822 w-op/c`, `SOLO DFMA 0.998 w-op/c` (`127.8 MAC/c/SM` at 4-way `u4xu4`). `HFMA2` and `FFMA` share the same 64-wide pipe (`H+F 1:1 = -43.7%` overlap), so replacing `HFMA2 -> FFMA` frees zero issue slots.
  - **Carry-free packing capacity (bit-exact CPU-verified)**: `FP16` 1 lane `u4xu4 K<=8`; `FP32` 2-way `u4xu4` (`12b*2=24/24b, K=16`, overflows at `K=32`; only 1-way for `u4xu8`); `FP64` 4-way `u4xu4` (`13b*4=52/53b, K=32`), 3-way `u4xu8` (`17b*3=51/53b, K=32`), 2-way `u4xu8` (`20b*2=40/53b, K=256`). Adding `2^52` (`4503599627370496.0`) to `DFMA-4w` avoids `__double2ull_rz` with `0` errors at `K=4096`.
  - **56-SM sustained ALU (`125 W -> 250 W`, 112 CTAs x 1024 thr)**:
    - `SOLO H (8ch)`: `15.42 -> 15.40 TF`; `SOLO D (4ch)`: `4.65 TF` raw (`u4u8 13.95 T / u4u4 18.60 T`).
    - `H+D 1:1 interleave`: `17.78 ms (16.91/20.29 T)` -> `15.41 ms` (`7.80+3.90 TF`, **`u4u8 19.51 T / u4u4 23.41 T`**).
    - `H+D 1:1 grouped`: `17.53 ms` -> `15.44 ms` (`u4u8 19.47 T / u4u4 23.36 T`).
    - `H+D 2:1 grouped`: `23.67 ms (17.78/20.32 T)` -> `22.35 ms` (`u4u8 18.83 T / u4u4 21.52 T`).
    - `F+D 1:1 interleave`: `16.80 ms (17.89/21.47 T)` -> `15.26 ms` (`7.88+3.94 TF`, **`u4u8 19.70 T / u4u4 23.63 T`**).
  - **Real SMEM-staged packed GEMMs (`M=K=4096, N=512`, `0` spills, `125 W`, pre-packed W, exact)**: `FFMA-2w DB 128x64x16` `5.95 TOPS`, `DFMA-4w MAGIC 128x64x16` `5.70 TOPS`, `COMBO F2w+D4w DB 192x64x8` `5.77 TOPS`, `COMBO 1:1 MAGIC` `4.82 TOPS` (bottlenecked by `99-128R` = `2 CTA/SM` and 2x-4x wider `float`/`double` SMEM/operands).
  - **`cuBLAS` upper bounds (`250 W`, `M=9984, K=6656`, no flush except K=32 check)**:
    - `N=128`: `HGEMM 10.13`, `SGEMM(2x) 9.62`, `DGEMM(4x) 13.71`, `2-str S+D 12.96 TOPS`.
    - `N=256`: `HGEMM 15.19`, `SGEMM(2x) 14.54`, `DGEMM(4x) 15.46`, `2-str S+D 12.46 TOPS`.
    - `N=512`: `HGEMM 13.37`, `SGEMM(2x) 12.01`, `DGEMM(4x) 16.19`, `2-str S+D 13.49 TOPS`.
    - `N=1024`: `HGEMM 16.07`, `SGEMM(2x) 15.92`, `DGEMM(4x) 16.43`, **`2-str S+D 17.00 TOPS`**.
    - `N=2048`: `HGEMM ALGO3 16.09`, `SGEMM(2x) 15.92`, `DGEMM(4x) 16.26`, `2-str S+D 15.83 TOPS` (`2-str H+D 10.96 TOPS`).
    - Mandatory `K=32` carry-free penalty (`M=9984, N=512, K=256`): `DGEMM single 12.86 TOPS` -> `stridedBatched 8xK=32 9.89 TOPS` (`-23.1%`) -> `looped 8xK=32 7.04 TOPS` (`-45.3%`). At `K=6656, N=2048`, `DGEMM K=32 looped` dropped `16.14 -> 9.42 TOPS` (`-41.6%`).
  - **Takeaway**: `FP64` `4-way u4xu4` beats `HFMA2` only in bare ALU (`23.4-23.6 T` vs `15.4 T`) or without `K=32` flush at `N=512..1024` (`16.19..17.00 T`). For `FQ4_256` with continuous `FP16/FP32` activations and mandatory carry-free flushes, `HFMA2` remains the practical winner.
  - **Caveat (Resolved 2026-12-23 - FAT-REGISTER / WARP-SPECIALIZED FP64 CLOSED AS DEAD-END)**:
    - Benchmarked zero-SMEM fat-register `DFMA-4w`/`FFMA-2w`/`COMBO` (`M=10240, K=6656, 250 W`): `DFMA-4w` hit `2.69..6.44 TOPS` across `N=32..2048`, `FFMA-2w` `5.18..7.50 TOPS`, `COMBO` `3.71..5.65 TOPS`.
    - Benchmarked senior-model 1 CTA/SM warp-specialized 4H+4D (`ws_hd_320x64`, `(warp_id>>1)&1`, `48 KB` SMEM, `250 W, M=9920, K=6656`): hit `6.79..9.88 TOPS` (and `ws_hd_split_load` hit `9.90 TOPS` at `N=2048` max), failing the `>= 17.5 TOPS` threshold vs `cuBLAS HGEMM` (`16.09 TOPS`). Flush / LDS / memory bandwidth constraints dominate; FP64 custom compute closed permanently. Zero production code added.

- **Task 21: `NV130` `FQ4_256` Fused Activation Pack + Small-N Tuning (`127_25b4085`, 2026-12-23, KEPT)**:
  - **Changes (`4 files`: `common.cuh`, `ggml-cuda.cu`, `nv130-fq4.cu`, `nv130-norm-fp4.cu`)**:
    1. Extended `y_pack_cache` to support `Y_PACK_FMT_FQ4_EO` across `N=1..8` (and `Y_PACK_FMT_FQ4_REGY_SUB`, `FQ4_REGY`).
    2. Added `rms_norm_mul_fq4_pack_f32<1024/256>` and `act_fq4_pack_f32<MODE>` in `nv130-norm-fp4.cu` for fused activation packing into `y_pack_cache`.
    3. Tuned `nv130-fq4.cu`: `N=2` dispatch (`mwpr<2,4,1>` for `M<=512`, `pair_db<2,4,4,false,6>` for `M<=4096`), `N=4` `!has_gate` dispatch (`pair_db<4,4,4,false,3>` for `M<=4096`), raised `chunk_budget` to `160 MiB` for `pp256` single-chunk ALGO2 execution.
  - **Verification (`250 W`, `2x P100`, `1328 MHz`)**:
    - `cuobjdump`: all touched `.cu.o` (`nv130-fq4.cu.o`, `nv130-norm-fp4.cu.o`, `ggml-cuda.cu.o`) **`STACK:0 LOCAL:0`**.
    - `test-backend-ops`: `MUL_MAT fq4_256 73/73 PASS`, `RMS_NORM 121/121 PASS`.
    - `llama-bench` (`13.38 GiB` `FQ4_256` vs `15.22 GiB` `NVFP4` at `250 W`):
      - `pp1`: **`47.02`** vs `42.48` (`+10.7%`)
      - `pp2`: **`86.89`** vs `83.76` (`+3.7%`, was `-8.5%` deficit!)
      - `pp4`: `130.91` vs `135.23` (`-3.2%`, was `-10.1%` deficit!)
      - `pp8`: **`164.43`** vs `158.80` (`+3.5%`)
      - `pp16..128`: **`+10%..+59%`** win for INT4
      - `pp256`: **`425.79`** vs `404.55` (`+5.2%`, was `-1.2%` deficit!)
      - `tg128`: **`49.07`** vs `41.79` (`+17.4%`)
    - `DFlash2` (`llama-cli -n 128 --temp 0`): `FQ4_256 + dflash-FQ4_256` **`65.4..71.5 t/s`** vs `UD-Q4_K_XL + dflash-Q4_K_M` **`47.7 t/s`**.

- **Task 22: `NV130` `FQ4_256` SwiGLU Half-Warp `pair_bt2` Kernel (`128_...`, 2026-12-23, KEPT)**:
  - **Changes (`ggml/src/ggml-cuda/nv130-fq4.cu` only)**:
    1. Added `fq4_smalln_pair_bt2_sm60<BN, NWARPS, RPW, MIN_CTA>` for `N=2` and `N=4` SwiGLU (`has_gate=true`, `M % 32 == 0`).
    2. Architecture: warp split into two 16-lane halves (`is_B = lane >> 4`), where half A computes `Up` and half B computes `Gate`. Halves register pressure for accumulators/weights, cutting SMEM from 16.6 KiB to 8.3 KiB (`BTILE=2` double-buffered).
    3. Optimization: zero-division load indexing (`>> sh` and `& mask`), deferred STS (issue LDG before compute, store to SMEM after compute), and lane-0 fast SwiGLU exchange via `__shfl_xor_sync(..., 16)`.
  - **Verification (`250 W`, `2x P100`, `1328 MHz`)**:
    - `cuobjdump nv130-fq4.cu.o`: **`STACK:0 LOCAL:0`** (128 regs, 8320 B SMEM, 2 CTA/SM).
    - Numerical accuracy: bit-level validation against `ref_pair_db4` on `9984x6656 N=4` passed (`NMSE = 1.99e-7 <= 1e-4`).
    - `test-backend-ops`: `MUL_MAT fq4_256 73/73 PASS`.
    - `llama-bench` (`pp4`): **`130.91 -> 141.76 +/- 0.04 t/s (+8.3%)`** (now beats `NVFP4` `135.23` by **`+4.8%`**).
    - `llama-bench` (`pp2`): **`85.86 +/- 3.77 t/s`** (beats `NVFP4` `83.76` by **`+2.5%`**).
    - Comprehensive outcome: `FQ4_256` INT4 now beats `NVFP4` across **ALL** regimes (`pp1..2048`, `tg128`, `DFlash2`).

- **Task 23: `NV130` `FQ4_256` 1-Shift Subnormal INT4 Unpack for `N>=2` (`129_1ca9982`, 2026-12-24, KEPT)**:
  - **Changes (`no_int_hfma2.cuh`, `nv130-fq4.cu`, `nv130-norm-fp4.cu`)**:
    1. Added `no_int4x8_to_half2x4_sub_v1_raw` (`0x000F000F` / `0x00F000F0` + single `>> 8`, saving 3 half-rate shifts per `uint32` on `sm_60`). Paired with `inv_lo = 32768/amax`, `inv_hi = 2048/amax`, `ds.x = 512*amax` (no `half` overflow; avoids `16 * 16384 = 262144 > 65504`).
    2. Switched `Y_PACK_FMT_FQ4_EO` packers (`fq4_pack_y_eo_sm60`, `rms_norm_mul_fq4_pack_f32`, `act_fq4_pack_f32`) to `v1` for `N>=2` (`N > 1` / `gridDim.x > 1` / `gridDim.y > 1`) while keeping `N=1` (`fq4_dot32_eo` / `mwpr`) on the original `0x03C003C0` path (`REG:56`, avoids `-1.2%` micro / `-2.3%` `tg128` dip at `REG:63`).
    3. Switched `fq4_pack_y_regy_sub_sm60` and `fq4_gemm_regy_sm60` (`MODE_SUB == 1`) to `v1` (even/odd `k` maps cleanly to `lo`/`hi` nibbles).
    4. Lowered `fq4_smalln_pair_db_sm60<2,8,4,false>` `MIN_CTA` from `4` to `3` to clear `STACK:24`.
  - **Verification (`GPU 0`, `9984x6656 GU`)**:
    - Exact FP32 NMSE: `gauss 1.12e-5` (vs `1.12e-5`), `out100 5.51e-6` (vs `5.46e-6`), `tiny-12 0.00e+00`, `negonly 1.26e-4` (vs `1.26e-4`).
    - Alternating 5-round microbench: `bt2 N=4` `198.2 -> 171.8..173.3 us (+14.4..+15.1%, ~398 GB/s)`, `bt2 N=2` `139.7 -> 135.1 us (+3.4%, ~507 GB/s)`, `pack_y N=4` `2.57 -> 2.59 us`, `regy N=64` `693.6 -> 687.9 us (+0.8%)`.
    - `cuobjdump`: `nv130-fq4.cu.o` `48/48` and `nv130-norm-fp4.cu.o` `141/141` `STACK:0 LOCAL:0`.
  - **Dead-ends recorded**:
    - `k_sub` outer loop reorder in `bt2`: `REG:80 STACK:64..80` at `MIN_CTA=3` (`301.8..327.3 us`), and `183.5 us` vs `orig_v1 171.8 us` at `MIN_CTA=2`.
    - `v1` unpack on `N=1 mwpr`: `REG:56 -> 63`, `126.1 -> 127.6 us (-1.2%)`, `tg128 49.11 -> 47.96 t/s (-2.3%)`.
    - Earlier SASS review trap: `fq4_gemv_n1_sm60` is the AoS fallback (`PLANAR=false`); real prod `N=1` is `fq4_gemv_n1_mwpr_sm60` (`12x LDG.128`, `4x XMAD`, `0x BRX`, `0x SYNC` in loop). Also `0x0628 MOV R47, R5` is live (high half of 64-bit pointer `[R46:R47]`).

- **Task 24: `NV130` `FQ4_256` `regy_n64` Prefetch-Y `LDG.128` + `n_ctas=280` (`130_...`, 2026-12-24, KEPT)**:
  - **Changes (`ggml/src/ggml-cuda/nv130-fq4.cu` only)**:
    1. In `fq4_gemm_regy_sm60` (`DB == 1 && MODE_SUB == 1 && K_PER_LANE == 8`, `THR=64`, `6 CTA/SM`), issued next `Yp0`/`Yp1` `LDG.E.CI.128` before `comp(st)` and ran `__byte_perm` + `y_reg` update after `comp(st)`.
    2. Lowered `N <= 64` Stream-K launch grid from `n_ctas=336` to `280` (`56 * 5`, lower split/atomic contention).
  - **Verification (`250 W`, `2x P100`, `Muse-Glimmer-1.5-30B-INT4-FQ4_256`, `-r 3`)**:
    - Microbench (`9984x64x6656`, `GPU 0`): `m0_336 693.6 us (12.26 TF)` -> `m0_280 682.2 us (12.47 TF)` -> `pfY_280 657.5 us (12.94 TF)` -> `pfY+v1_280 651.2 us (13.06 TF, +6.2%)`.
    - `cuobjdump`: `nv130-fq4.cu.o` `48/48` `STACK:0 LOCAL:0` (`regy<64,64,64,16,1,256,true,1,6>` `REG:167`), `nv130-norm-fp4.cu.o` `141/141` `STACK:0 LOCAL:0`.
    - `test-backend-ops`: `MUL_MAT fq4_256 73/73 PASS`, `RMS_NORM 121/121 PASS`; greedy `--temp 0` coherent (`46.8 t/s`).
    - Combined `llama-bench` (`128_3bc6493` -> `130`): `pp1 48.69->48.54`, `pp2 88.09->88.22 (+0.1%)`, `pp4 141.81->145.08 (+2.3%)`, `pp8 164.34->168.29 (+2.4%)`, `pp16 235.12->236.85 (+0.7%)`, `pp32 317.32->321.14 (+1.2%)`, `pp64 370.22->391.84 (+5.8%)`, `pp128 417.24->416.86`, `pp256 425.48->425.74`, `tg128 49.11->49.07`.
  - **Dead-ends recorded**:
    - Hoisting `Wdo_row[8]`/`Yds_col[8]` arrays in `regy_n64`: `REG:168 STACK:176`, regressed `11.12 -> 8.69 TF`.
    - `float4` (`STG.E.128`) epilogue in `regy_n64`: `STACK:0` but `REG:164 -> 168` altered K-loop scheduling (`DEPBAR: 10 -> 7`), regressed `12.32 -> 11.60 TF`.
    - Note: `THR=64` (not `256`), so `REG:164..167` runs `6 CTA/SM` (12 warps/SM, 18.75% occ); `sW` max offset `4590 < 4608 B` (no OOB).

- **Task 25: `NV130` `FQ4_256` `mwpr_n1` Branchless `CHECK_M=false` + `__ldcs` Streaming Weights (`131_...`, 2026-12-24, KEPT)**:
  - **Changes (`ggml/src/ggml-cuda/nv130-fq4.cu` only)**:
    1. Templated `fq4_gemv_n1_mwpr_sm60` on `bool CHECK_M` to eliminate per-row `@P0/@P1/@P2 BRA` inside the K-loop on aligned `M` (`M % 2 == 0 && M <= 5120` -> `<4,2,true,false>`, `M % 4 == 0` -> `<4,4,true/false,false>`).
    2. Switched streaming weight/scale loads (`W_qs`, `W_do`, `G_qs`, `G_do`) to `__ldcs` while keeping reused `yh`/`yds` on `__ldg` (`LDG.E.CI.128`).
  - **Verification (`250 W`, `2x P100`, `Muse-Glimmer-1.5-30B-INT4-FQ4_256`)**:
    - Microbench (`GPU 0`, `STACK:0`): `GU_sharded` `69.92 -> 64.52 us` (`r2_cg: 63.81`, **`+8.4..+9.6%`**), `Down_sharded` `40.38 -> 34.05 us` (**`+18.6%`**), `QKV_sharded` `20.27 -> 17.18 us` (**`+18.0%`**), `Q_small` `9.32 -> 7.94 us` (**`+17.4%`**), `GU_full` `126.18 -> 121.35 us` (**`+4.0%`**, `564.7 GB/s`).
    - `cuobjdump nv130-fq4.cu.o`: **`49/49 STACK:0 LOCAL:0`** (`<4,4,false,false>` `REG:48`, `<4,2,true,false>` `REG:56`, `<4,4,true,false>` `REG:64`).
    - `test-backend-ops`: `MUL_MAT fq4_256 73/73 PASS`; greedy `--temp 0` coherent (`llama-cli` `46.8 -> 49.0 t/s`, **`+4.7%`**).
    - `llama-bench` (`-p 1 -n 128 -r 5`, `LD_LIBRARY_PATH` apples-to-apples vs `bins/130_14b3418`):
      - `tg128`: `49.05 +/- 0.04` -> **`50.01 +/- 0.03 t/s` (`+2.0%`, `+0.96 t/s`; `+19.7%` vs `NVFP4` `41.79`)**.
      - `pp1`: `49.20 +/- 2.13` -> **`49.98 +/- 2.16 t/s` (`+1.6%`, `+0.78 t/s`)**.
  - **Dead-ends recorded**:
    - `1 warp = 1 row` (`w1r1_n1`, zero SMEM/BAR): **`-11.3%..-15.9%`** across all shapes (`GU`, `Down`, `QKV`, `GU_full`).
    - Forcing `MIN_CTA=9` (`56` regs) on `HAS_GATE=true` branchless `mwpr`: `STACK:48`, **`-36.6%..-39.4%`** (`310..329 GB/s`).
    - SASS review traps corrected: `0x0730/0e18/13c8/16c8` load `dm` scales, not `x` (`x` is loaded once per K-iter); `a *= 64` on pre-scaled `y` (`16384/amax`) overflows FP16 (`65504`).

- **Task 26: `NV130` `FQ4_256` `pair_db` Zero-Div + `__ldcs` and `bt2` `N=8` + `FAST_SWIGLU` (`132_...`, 2026-12-24, KEPT)**:
  - **Changes (`ggml/src/ggml-cuda/nv130-fq4.cu` only)**:
    1. Replaced software 32-bit `idx / n_u4` in `fq4_smalln_pair_db_sm60` `load_y` with zero-division `tid & 127` / `tid >> 7` (`C_STEP = (NWARPS * 32) / 128`) and switched streaming weights/scales to `__ldcs`.
    2. Extended `fq4_smalln_pair_bt2_sm60` to `BN=8` (`<8,8,2,2>`, `REG:104`, `16640 B` double-buffered SMEM, `2 CTA/SM`, `__ldcs` weights for `BN>4`, keeping original `sh/mask` + `__ldg` for `BN<=4` to stay `STACK:0`).
    3. Added `bool FAST_SWIGLU` template parameter on `pair_bt2` (`N=2, 4, 8`) to bypass `switch(glu_op)` (`BRX:32 -> 0`, inline `__expf`).
  - **Verification (`250 W`, `2x P100`, `Muse-Glimmer-1.5-30B-INT4-FQ4_256`, `-r 3`)**:
    - Microbench (`GPU 0`, `STACK:0`): `GU_sharded N=8` `177.85 -> 165.11 us (+7.7%)` (`pair_db nodiv+cs`), **`162.28 us (+9.6%, bt2_n8)`**; `Down_sharded N=8` `87.42 -> 80.71 us (+8.3%)`.
    - `cuobjdump nv130-fq4.cu.o`: **`52/52 STACK:0 LOCAL:0`** (`bt2_n8 REG:104`, `bt2_n4 REG:128`, `bt2_n2 REG:88`).
    - `test-backend-ops`: `MUL_MAT fq4_256 73/73 PASS`.
    - `llama-bench` (`131_7690984` -> `132`): **`pp2 85.89 -> 90.97 (+5.9%)`**, **`pp4 145.17 -> 151.24 (+4.2%)`**, **`pp8 168.89 -> 186.62 (+10.5%, +17.5% vs NVFP4)`**, `pp16 237.55`, `pp32 321.32`, `pp64 392.38`, `tg128 49.96`.

- **Task 27: `NV130` `FQ4_256` Fix `half2 sDSx` Overflow in `v1` Unpack (`DFlash2` `0% -> 42..58%`, `133_...`, 2026-12-24, KEPT)**:
  - **Root cause**: `1ca9982e8` (`v1` unpack) stored `yds.x = amax * 512.0f` in `half2 sDSx` (`max = 65504`), overflowing to `+INF -> NaN` whenever `amax > 127.94` (hit inside `dflash-Muse-Glimmer-1.5-30B-INT4-FQ4_256.gguf`, causing `draft acceptance = 0.00000`).
  - **Fix (`nv130-fq4.cu`, `nv130-norm-fp4.cu`)**: restored `yds.x = amax * 16.0f` (`max amax = 4094.0`) across all `Y_PACK_FMT_FQ4_EO` packers and multiplied the normalized `h[c]` (`|h| <= 0.47`) by `32.0f` (`|h*32| <= 15.0 << 65504`) in `pair_db`, `pair_bt2`, and `smalln_mwpr`. `regy_sub` keeps FP32 `Yds`.
  - **Verification (`250 W`, `2x P100`)**:
    - `cuobjdump`: `nv130-fq4.cu.o` `52/52` and `nv130-norm-fp4.cu.o` `141/141` `STACK:0 LOCAL:0`; `MUL_MAT fq4_256 73/73 PASS`.
    - `DFlash2` (`draft-max 16`, `n=256`): `0.00%` -> **`39.35..42.27%` (`mean len 4.18`, `62.0..64.2 t/s`)**; `draft-max 8`: **`58.20%` (`60.1 t/s`)**.
    - Per-step `DFlash2` (`128_3bc6493` -> `133`): **`69.95 -> 67.37 ms/step (+3.8%)`** (target verify: **`51.86 -> 49.37 ms, +5.0%`**; draft: `18.09 -> 18.00 ms`).
    - `llama-bench`: `pp2 87.70`, **`pp4 153.29`**, **`pp8 183.19`**, `pp16 236.69`, `pp64 390.16`, `tg128 49.31`.


- **Task 20: `NV130` 12-bit Candidate-Buffer `top_k` (`ncols > 17408` / `nrows > 56`, `2026-12-23`, KEPT)**:
  - **Changes (`ggml/src/ggml-cuda/top-k.cu` only)**:
    1. Added `top_k_radix_1row_h12_cand_sm60` (`BS=1024, CAP=2048, REG:42, STACK:0, SHARED:32924, LOCAL:0`) for `nrows >= 56 || (nrows >= 32 && ncols <= 65536)`.
    2. Added 3-kernel multi-CTA path (`top_k_m12_hist_sm60` `REG:25 SHARED:16384`, `top_k_m12_gather_sm60` `REG:32 SHARED:72`, `top_k_m12_fin_sm60` `REG:36 SHARED:4184`, all `STACK:0 LOCAL:0`, `TOPK_M12_MAX_CAND=4096`) for `nrows < 56 && ncols > 17408` (except `nrows >= 32 && ncols <= 65536`).
    3. Kept `top_k_radix_1row_reg12_sm60<17>` (`REG:64 STACK:0`) for `ncols <= 17408 && nrows <= 56`, and deleted dead `top_k_radix_1row_sm60` (`-195` lines).
    4. Fixed unaligned odd-`ncols` tail splitting across all `bpr` CTAs and overflow `(ky & b_mask) == b_prefix` filtering in both candidate paths.
  - **Verification (`250 W`, `2x P100`, `1328 MHz`)**:
    - `cuobjdump top-k.cu.o`: all 5 `sm60` kernels **`STACK:0 LOCAL:0`**.
    - `test-backend-ops test -b CUDA0 -o TOP_K`: **`534/534 PASS`** (`NV_OPT_TOPK_1CTA=1` and `0`).
    - `Qwen4-35B-A3B-UD-Q4_K_XL` `llama-bench` (`d=262144` = `65536` pooled cols, `-b 2048 -ub 1024 -ctk/-ctv nvfp4 -r 2 -p 1024 -n 64`): `NV_OPT_TOPK_1CTA=0` -> `1`: `pp1024` **`1239.46 +/- 13.43 -> 1277.05 +/- 13.69 t/s (+3.03%, +37.59 t/s)`**, `tg64` `71.00 +/- 9.44 -> 70.69 +/- 9.19 t/s (-0.4%)`.
    - Microbench (`GPU 0`, `k=512`): `16k x 1` `33.0 -> 25.8 us`, `32k..196k x 1` `35.2..46.9 -> 31.0..32.0 us (1.13-1.47x)`, `196k x 16` `189.7 -> 92.4 us (2.05x)`, `64k x 64/256` `304.2/1051.5 -> 138.6/359.1 us (2.19/2.93x)`, `196k x 64/256` `596.8/2209.3 -> 350.2/900.9 us (1.70/2.45x)`.

- **Dead-end: `NV130` `Q8_0` KV FA Drop-in + `cublasGemmStridedBatchedEx` Algo + Scalar Single-Pass Softmax (`2026-12-25`, REVERTED)**:
  - **Tested changes (all `STACK:0 LOCAL:0`, `test-backend-ops FLASH_ATTN_EXT 4496/4496 PASS`)**:
    1. `nv130_select_hgemm_algo` (`CUBLAS_GEMM_ALGO2/3/5/6`) in `nv130-fattn-gemm.cu` `cublasGemmStridedBatchedEx` (`CUDA_R_16F`, `CUBLAS_COMPUTE_16F`): **FAILED** with `CUBLAS_STATUS_NOT_SUPPORTED` on `sm_60` (`cublasGemmStridedBatchedEx` requires `CUBLAS_GEMM_DEFAULT`).
    2. `nv130_fa_online_softmax` scalar `half` single-pass (`EPT=8`, `ex2.approx.ftz.f32`) + `nv130_fa_gather_kv_chunk_q8_0`: regressed `27B-QAD` `pp2048 @ d32768` (`2x P100`, `76-77C`, `-b 2048 -ub 2048 -sm tensor`):
       - `f16/f16`: `361.04 -> 352.39 t/s (-2.4%)` (scalar 16-bit `LDG/STG` + `NT=128` at `chunk=1024` slower than `half2` coalesced `vec2`).
       - `q8_0/q8_0`: `355.39 -> 329.73 t/s (-7.2%)` (`fattn-tile` `to_fp16` path beat chunked `q8_0` gather + scalar softmax).
    3. `fattn-vec.cuh` `NV130` `Q8_0` PRMT+HFMA2 (`vec_dot_fattn_vec_KQ_q8_0_multi_hfma2`, `dequantize_V_q8_0_h2`, `REG:209` for `D=256 ncols2=8`): **0.0% decode delta** (`tg128 @ d0 45.91 -> 45.91`, `@ d16384 34.58 -> 34.59`, `@ d32768 31.24 -> 31.21 t/s`). Decode bottleneck is `fattn-vec` 16-bit `LDG.U16` + 1-row/warp + no fused `ROPE+SET_ROWS` for `Q8_0`, not `dp4a` ALU.
  - **Accuracy note (`nv130-fattn-gemm.cu`)**: `CUBLAS_COMPUTE_16F` FP16 accumulation on long prefill (`27B-QAD`, `-c 4096 -ub 2048`) gives `Same top p = 97.09%` (`dPPL = -0.0015`, `Max KLD = 0.0494`) vs FP32-acc `NV_OPT_FA=0` (unchanged by `ex2.approx.ftz`). Motivates a custom KV-direct FP16->FP32 FA prefill GEMM later.
  - **Key takeaway (`27B-QAD`, `2x P100`, `77C`)**: `f8_e4m3/f8_e4m3` KV (`KLD 0.000532`, `top1 98.97%`, `1.00 B/el`) beats both `q8_0` and `f16`: `tg128 @ d0=50.19 / d16384=47.48 / d32768=45.49 t/s` (**`+45.6%` over `q8_0` `31.24 t/s`**) and `pp2048 @ d32768=358.32 t/s`.

- **Task 28: `NV130` Post-Audit Series (`169_aebe15f..174_6a603c9`, `2026-12-25`, KEPT)**:
  - **Key shipped wins (`2x P100 @ 250 W`, lossless `NV_OPT_AR_Q8=0`)**:
    1. `169_aebe15f`: small-P2P->DMA/copy AR cross-stream fence, CUDA Graph capture guard on router FP16 cache, `-400L` dead-kernel cleanup.
    2. `170_c0135fd`: device-side `cudaStreamWaitEvent` on DMA AR wraparound, hoisted `fast_div_modulo` + `STS.32` in `q_mmid_regy64_sm60`, prefill FP16 MoE router (`Qwen4 pp2048 1897.70 -> 1961.16 t/s`).
    3. `171_6e3a47d`: fused prefill HyperConnections (`M=256` `CUBLAS_GEMM_ALGO5` + 4-row tail/inject via VMM pool + FP16 `hc_up->hc_pre`) and lazy AR scratch (`Qwen4 pp2048 1960.87 -> 2059.37 t/s`, `Flash-Next pp512 925.63 -> 947.26 t/s`).
    4. `173_9d4cff1`: 3-slice `gdn_chunked_f32_sm60<true>` (`V=(48,40,40)`, `48 <= 56` SMs, `REG:112, SHARED:28416, STACK:0`, `NV_OPT_GDN_3S`) + generalized `0..3 VIEW/RESHAPE` gated-norm fusion (`Qwen4 pp2048 ABBA 2069.47 -> 2079.50 t/s`).
    5. `174_6a603c9`: deferred small-P2P FP16 AllReduce add (`NV_OPT_AR_DEFER`, transitive `slot 0/1` fencing without per-AR `ev.ker`, single-use `loc_wb` elision via global `cgraph->use_counts`) + direct `peer` fold in 4-CTA `dsv4_hc_post_rms_norm_mul_q8_1_f32` (`780/800` `ar_p2p_add` removed) + disjoint-column 8-CTA `BS=256` `add_rms_norm_mul_mcta_f32` (`NV_OPT_NORM_MCTA`, `REG:35, SHARED:48, STACK:0`, `1260/1280` `ar_p2p_add` removed): `27B-QAD tg128 ABBA 50.11 -> 51.08 t/s (+0.97 t/s)`, `Qwen4 tg128 ABBA 119.02 -> 121.96 t/s (+2.94 t/s)`.
  - **Verified `174_6a603c9` 3-model suite (`250 W`, `LD_LIBRARY_PATH=$PWD/bins/174_6a603c9`)**:
    - `Qwen4`: `pp2048 2076.29`, `pp512 1697.95`, `pp3 236.07`, `tg128 121.04` (`nvfp4` KV `119.99`), `tg64@32k 104.09 t/s`.
    - `27B-QAD`: `pp512 455.42`, `tg128 51.11 t/s`.
    - `Flash-Next` (`nvfp4` KV): `pp3 120.01`, `pp512 941.08`, `tg128 62.25 t/s`.
  - **Architectural notes**:
    - Snapshot `RUNPATH` trap: `bins/NN_<hash7>/llama-bench` embeds `RUNPATH = .../build-exp/bin`; always export `LD_LIBRARY_PATH=$PWD/bins/NN_<hash7>` for valid A/B runs.
    - `ggml-backend-meta.cpp` copies global `use_counts` into every subgraph `cgraph_view`, proving exact single-use for AR `loc_wb` elision.
    - In `27B-QAD`, `wqkv`, `wqkv_gate`, and `ssm_out` are `F8_E4M3` (`~5.39 ms/tok` across 48 layers, ~27% of decode), not `NVFP4`.
  - **Dead-ends verified & reverted (`2026-12-25`, DO NOT REPEAT)**:
    1. `fp4_gemv_gate_pack` warp-specialized `W`/`G` clamped to `__launch_bounds__(256, 4)` (`REG:64`): regressed `27B-QAD tg128 49.68 -> 46.74 t/s (-5.9%)`.
    2. `q_mmid_regy_sm60<BN=96>` (`192` threads): regressed `Qwen4 pp2048 1960.17 -> 1892.94 t/s (-3.4%)`.
    3. GDN prefill `V=32` (`64` CTAs on `56` SMs): regressed `Qwen4 pp2048 2066.3 -> 2053.7 t/s (-12.6 t/s)` (8 SMs took 2 CTAs + duplicated Gram/W solve); 3-slice `V=(48,40,40)` fits `48 <= 56` SMs cleanly.
    4. Eager `ggml_build_forward_expand(gf, qkv_mixed/z)` in `src/models/qwen*.cpp`: regressed `27B-QAD tg128 50.15 -> 49.56 t/s (-0.59 t/s)` (`wqkv`/`z` are FP8, not NVFP4).
    5. `q8_0_hc_down_scale_silu_packed_sm60<BN=1, NR=1>` (`260` CTAs vs `NR=3` `87` CTAs): regressed `Qwen4 tg128 119.32 -> 117.80 t/s (-1.52 t/s)` (3x `Y_h2` L2 reads + `REG 56->64` + 3x CTA dispatch).
    6. Multi-CTA `top_k_m12` for `nrows<=4, ncols=8192`: regressed `Qwen4 tg64@32k 98.87 -> 97.92 t/s (-0.95 t/s)` (1 memset + 3 launches slower than 1-CTA register-cached `reg12<9>` on a 32 KB L2-hot row).
    7. Serial-4-stream `dsv4_hc_post_rms_norm_mul_mcta_f32` (`8` CTAs x `128` thr + `__threadfence()`): regressed `Qwen4 tg128 119.35 -> 111.78 t/s (-7.5 t/s)` vs parallel 4-CTA x `1024`-thread `dsv4_hc_post_rms_norm_mul_q8_1_f32`.
    8. Barrier-free redundant-read `add_rms_norm_mul_zb_f32` requiring disjoint `add_dst`/`mul_dst`: 0 hits on `27B-QAD` because `ggml_gallocr` aliases `add_dst`/`mul_dst` onto single-use `ar_out`; replaced by disjoint-column 8-CTA `add_rms_norm_mul_mcta_f32`.

- **Task 29: `NV130` Prefill Quick-Win Series (`175_8edb99e..179`, `2026-12-25`, KEPT)**:
  - **Shipped wins (`2x P100 @ 250 W`, lossless `NV_OPT_AR_Q8=0`)**:
    1. `175_8edb99e`: `nv130_select_hgemm_algo` tuned via live `CUBLAS_GEMM_ALGO` sweep (`ALGO2` for `K<=256, M>=2048, N>=512` `hc_up`/`shexp_down`; `DEFAULT`/`ALGO5`/`ALGO3` for `N>1024`; `ALGO5` for `N=512, M=2048`): `Qwen4 pp512 1720.26 -> 1744.63 (+24.37 t/s)`, `pp2048 2073.59 -> 2082.08 (+8.49 t/s)`.
    2. `176_2c7be59`: `unary_op_kernel_strided_f4` (`float4` + `fast_div_modulo` replacing 3x 64-bit integer divisions/elem) + hoisted `concat_non_cont`: `Qwen4 pp512 1745.09 -> 1753.08 (+7.99 t/s)`, `pp2048 2086.06 -> 2095.38 (+9.32 t/s)`.
    3. `177_b61196a`: route `K<=256` MoE `q_mmid` (`ffn_down_exps`, `n_sb=1`) to `q_hfma2_tiled_mmid_sm60<BN=32>` instead of `q_mmid_regy64_sm60` (confirmed via `GGML_SM60_AUTOTUNE=1`): `Qwen4 pp2048 2093.05 -> 2102.39 (+9.34 t/s)`.
    4. `178_8b2c6c3`: 32x32 SMEM coalesced transpose `concat_dim0_trans_f32` (`sizeof(T)==4`, note `ggml_cuda_op_concat` dispatches `uint32_t`, not `float`!) + `float4` `moe_weighted_reduction_f4`: `Qwen4 pp2048 2101.65 -> 2120.39 (+18.74 t/s)`, `pp512 1753.26 -> 1762.72 (+9.46 t/s)`, `Flash-Next pp512 948.92 -> 953.94`, `27B-QAD pp512 455.50 -> 456.45`.
    5. `179_77e9e0d`: concatenate quantized `up+gate` weights into a single `2*M` `cublasGemmEx` call in `ggml_cuda_mul_mat_cublas_impl<F16>` + strided `ldf16` in `ggml_cuda_nv130_f16_glu_to_f32`: `Qwen4 pp512 1762.42 -> 1775.81 (+13.39 t/s)`, `pp2048 2122.26 -> 2128.91 (+6.65 t/s)`, `Flash-Next pp512 953.94 -> 959.70 (+5.76 t/s)`.
    6. `180_deb20a9`: `gdn_chunked_hfma2_sm60` (`N_SLICES=2/3/4`, per-column dynamic `s_sc[V_MAX]` FP16 scaling, 4-step FP32 Gram flush, hoisted `LDG.128` FP32 `K` state update, `NV_OPT_GDN_HFMA2`): `Qwen4 pp2048 2127.68 -> 2165.34 (+37.66 t/s)`, `pp512 1775.41 -> 1795.96 (+20.55 t/s)`.
    7. `181_a7c357d`: zero-VRAM in-place FP16 `xn` prefill HC chain (`NV_OPT_HC_XN_F16`, `SKIP_MUL_F32=true` + `(half *) mul_node->data` reuse verified via `cgraph->use_counts` + `dsv4_hc_pre_f16w_vec4_sm60<XN_IS_F16=true>` + `hc_sigmoid_ftz_sm60`): `Qwen4` ABBA `pp512 1795.64 -> 1819.69 (+24.05 t/s)`, `pp2048 2164.92 -> 2197.83 (+32.91 t/s, -14.2 ms/run, -33.5 MB pool)`, `tg128 121.31 -> 121.44`.
    8. `182_b5c7a29`: gather sibling `NVFP4`/`F8_E4M3` projections (`NV_OPT_FP4_GATHER`, moves `attn_gate` next to `attn_qkv`) + exclude external `VIEW`s from `sub_idxs` in `ggml_cuda_try_gdn_norm_gated_pack` (fixes `ggml_can_fuse_subgraph_ext` rejecting `VIEW(z_2d)` whose `view_src` lies outside the subgraph, fusing 48/48 GDN layers on `27B-QAD` and eliminating `rms_norm_f32` + `act_fp4_pack_f32`/`unary_gated` -> `-48 launches/tok`): `27B-QAD` ABBA `tg128 51.09 -> 51.53 (+0.44 t/s)`, `pp4 136.98 -> 137.52`, `pp512 456.07 -> 456.82`; `Qwen4` `pp512 1830.86`, `pp2048 2209.37`, `tg128 122.60 t/s`. Note: `fp4_gemv_pair_hfma2_sm60` (`REG:64`, `61.7 us`) is opt-in (`NV_OPT_FP4_PAIR=1`) because back-to-back `fp4_gemv_hfma2_sm60` (`REG:53`, `30.9 + 20.9 = 51.8 us`) is `10 us/layer` faster.
    9. `183_fa54ff1`: coalesced epilogue P2P AllReduce push (`NV_OPT_AR_EPILOGUE_PUSH`, `ggml_backend_comm_prepare_allreduce_tensor` + CUDA Graph `ar_push_baked` + 32B/16B coalesced SMEM-staged `uint2` PCIe writes in `fp4_gemv_hfma2_sm60`, `mul_mat_vec_f_fp8_mr_sm60`, `q8_0_shexp_down_8l_moe_tail_sm60`, `q8_0_gemm_hfma2_small_n_sm60`; uncoalesced per-warp 8B PCIe writes regressed `27B` by `-1.17 t/s` whereas 32B coalesced flipped it to `+0.89..+1.04 t/s` and added `+1.5 t/s` on `Qwen4`): eliminates `128/128` `ar_p2p_push` on `27B-QAD` and `79/80` on `Qwen4`; `250 W` ABBA **`Qwen4 tg128 122.81 -> 126.60 (+3.79 t/s, +3.09%)`**, **`27B-QAD tg128 51.56 -> 52.45 (+0.89 t/s, +1.73%)`**.
    10. `184_7faeee5`: role-fused `f32_router_shexp_gu_sm60` (`NV_OPT_ROUTER_SHEXP`, `REG:80 STACK:0`, 64 router CTAs x 4 rows/CTA + 1 scalar gate CTA + 64 `Q8_0` `shexp_gu` CTAs = 129 CTAs resident concurrently on 56 SMs, hides 1-warp router top-k tail behind shared-expert CTAs, zero extra VRAM via `ctx.mmvf_splitk_ws[256..547]` incl. `weights_bak` for `d=32k` buffer aliasing): eliminates all standalone `q8_0_shexp_gu_and_gate_sm60` launches on `Qwen4`; `250 W` ABBA **`Qwen4 tg128 126.51 -> 129.64 (+3.13 t/s, +2.47%, peak 129.87)`**, **`tg64@32k 105.44 -> 107.40 (+1.96 t/s)`**.
    11. `185_8829b8c`: fused 1D dilated depthwise conv `ple_conv1d_trans_tile_f32` / `ple_conv1d_trans_small_f32` (`NV_OPT_PLE_CONV`, `REG:24-30 STACK:0`, fuses `IM2COL + RESHAPE + MUL_MAT + PERMUTE + CONT [+ RESHAPE + SILU]` into 1 coalesced `32x32` SMEM-transposed kernel, eliminating `Qwen4 ple_conv_out`'s `268 MB` im2col + `9.03 ms` `8,192`-batch `M=1` `maxwell_hgemm` + `2.02 ms` `cpy_scalar`): `250 W` `Qwen4` ABBA **`pp512 1828.85 -> 1849.08 (+20.23 t/s)`**, **`pp2048 2214.42 -> 2239.29 (+24.87 t/s, -10.3 ms/run)`**, **`tg128 128.64 -> 129.08 (+0.44 t/s)`**.
    12. `186_efde35d5`: multi-token `N=2..8` fused MoE router+top-k (`f32_router_topk_moe_nc_sm60`, FP16 weights read once across `BN` tokens, 4-warp parallel top-k in retiring CTA, `MMVF_SPLITK_WS_FLOATS=2048`) + `N=2..4` coalesced epilogue P2P AllReduce push in `q8_0_gemm_hfma2_small_n_sm60` & `shexp_gate_tail_f32` (`ALL STACK:0 LOCAL:0`, `MUL_MAT 453/453`, `SOFT_MAX PASS`): `250 W` `Qwen4` ABBA **`pp2 185.26 -> 190.74 (+5.48 t/s)`**, **`pp3 244.08 -> 250.91 (+6.83 t/s)`**, **`pp4 285.25 -> 291.08 (+5.83 t/s)`**, `pp8 365.83 -> 367.54`; live `MTP n=2` (`-n 512`) **`code 144.0 -> 149.1 (+5.1 t/s)`**, **`prose 145.0 -> 155.5 (+10.5 t/s)`**.
    13. `187_46332c5`: extend `q8_0_shexp_gu_and_gate_nc_sm60<BN=2..4>` + `q8_0_shexp_down_8l_moe_tail_sm60<MULTI_TOK=true>` (`NV_OPT_SHEXP_MOE_NC`, `REG:36/40 & 64/79/108, ALL STACK:0 LOCAL:0`, 3-tok greedy bit-exact PASS, eliminates `120` launches/verify on `N=2..4`): `250 W` `Qwen4` ABBA **`pp2 190.51 -> 197.55 (+7.04 t/s, +3.70%)`**, **`pp3 249.18 -> 255.15 (+5.97 t/s, +2.40%)`**, **`pp4 289.36 -> 295.05 (+5.69 t/s, +1.97%)`**; live `MTP n=2` (`-n 512`) **`code 150.4 -> 154.8 (+4.4 t/s)`**, **`prose 147.1 -> 156.5 (+9.4 t/s)`**.
    14. `188_6c361c8`: fuse `ssm_conv_state`/`ssm_conv_hist` into `gated_delta_net` prologue (`NV_OPT_GDN_CONV_FUSE`, `gdn_conv_n1_f2_sm60` `REG:53 STACK:0 SHARED:1060` + `gdn_conv_small_n_f2_sm60<REPLAY,HAS_COLS>` `REG:63/63/79/77 STACK:0 SHARED:4324`, transposed `s_xqk[3][256]`, last-CTA-retires Q/K conv-state write via `mcta_cnt[32..127]`, `-sm tensor` gather in `ggml-backend-meta.cpp`; eliminates `30` launches/tok on `Qwen4` & `48` on `27B-QAD`; `nsys` `12.61 -> 9.24 us/layer`; `GATED_DELTA_NET` & `SSM_CONV` PASS, `27B` greedy bit-exact, `Qwen4` 2k needle `DELTA-7492-OMEGA` PASS): `250 W` ABBA **`Qwen4 tg128 129.61 -> 131.31 (+1.70 t/s, +1.31%, peak 131.63)`**, `pp2 197.23 -> 198.12`, `pp3 256.40 -> 257.09`, `pp4 295.40 -> 296.32`, **`MTP n=2 ms/rnd 16.34 -> 15.87 ms (-0.47 ms/rnd, -2.9%, 164.6 -> 167.7 t/s)`**; **`27B-QAD tg128 52.40 -> 52.67 (+0.27 t/s)`**.
    15. `189`: default `NV_OPT_META_PRELAUNCH` OFF (`ggml-backend-meta.cpp`: eliminates `121 us` OS futex wakeup skew on Layer 0 once fused down to `14` launches = `41 us`) + defer `h_nextn_dev` D2D row copy from `process()` into `materialize_pending_h()` (`common/speculative.cpp`, `2 -> 1` D2D copy on partial accepts): `250 W` ABBA **`Qwen4 tg128 131.14 -> 131.87 (+0.73 t/s, peak 132.26)`**, `pp3 255.31 -> 255.76`, `pp2048 2238.7 -> 2239.8`, `MTP n=2` (`NV_OPT_AUTO_NGRAM=0`) `174.0 -> 176.0 t/s` (peak **`181.36 t/s`**); `27B-QAD tg128 52.69 -> 52.77`. Note: `NV_OPT_AUTO_NGRAM=0` beats default `auto-ngram` (`174..181` vs `164..168 t/s`) on `Qwen4` because `M=32` hits trigger GDN checkpoints and non-fused `N=33` rebuilds.
    16. `190`: compact `I32 [2, n_tokens]` `[lo, hi)` range mask for `GGML_OP_LIGHTNING_INDEXER` (`NV_OPT_LI_RANGE_MASK` default ON; replaces `64-192 MiB` F16 `pool_mask[n_pool, n_tokens]` CPU fill + PCIe H2D with `16 KiB` range pairs + empty-tile causal skip in `lightning_indexer_kernel_tile_t64_sm60<TYPE_K, IS_RANGE_MASK>`; `20/20 sm_60` kernels `REG:48..80 STACK:0 LOCAL:0`, `test-backend-ops LIGHTNING_INDEXER 264/264 PASS`, 8k needle `ORION-8841-DELTA` PASS): `250 W` `Qwen4` 64k ABBA (`ub=2048`, `dft_ub=256`, `f16` KV) **`pp64k 1692.6 -> 1739.0 t/s (+46.4 t/s, -1.01 s)`**, peak VRAM **`-152 MiB/GPU`** (`15068 -> 14916 MiB`); with `dft_ub=1024` **`pp64k 1768.3 t/s`**.
    17. `191`: `NV130` `D=256 ncols=8` full-row `flash_attn_tile_hfma2` tile (`(256, 3, 32, 256)` replacing `(256, 2, 64, 64)`: `REG:127 -> 61`, `STACK:0 LOCAL:0`, `SHARED:21504 B`, 3 CTAs/SM, full 512 B coalesced K/V row bursts, 4x fewer barriers) + disable split-K (`parallel_blocks=1`) on sparse QSA prefill when `ntiles_dst >= 2*blocks_per_wave` (`fattn-tile.cuh`, `fattn-common.cuh`; `FLASH_ATTN_EXT 4496/4496 PASS`, 8k needle PASS): `250 W` `Qwen4` ABBA **`pp64k (MTP dft_ub=1024) 1767.1 -> 1825.5 t/s (+58.4 t/s, -1.16 s)`**, **`pp2048 2248.54 -> 2276.73 (+28.19 t/s)`**, **`tg64@32k 109.89 -> 110.32`**, `tg128 132.28`.
    18. `192`: in-place `rs_replay` pending `pk/pv/pgb` reads (`NV_OPT_GDN_PK_INPLACE` default ON in `src/models/delta-net-base.cpp`, eliminating `90` `k_get_rows_float`/round on `Qwen4` and `144` on `27B-QAD`) + zero-spin-wait retiring-CTA atomic barrier (`cnt_gb`, `cnt_k` in `mcta_cnt[32..127]`, auto-reset to `0` by last CTA, CUDA-Graph safe) inside `gated_delta_net_small_n_f2_sm60` so fused pending `store_inputs` never races across `grid.z=32` or GQA `k_group` CTAs (`gated_delta_net.cu`, `fusion.cu`; `6/6` kernels `REG:60..64 STACK:0 LOCAL:0`, `GATED_DELTA_NET 94/94 PASS`, `27B-QAD MTP 4/4` bit-exact PASS): `250 W` ABBA **`Qwen4 MTP n=2 14.77 -> 14.27 ms/round (-0.50 ms/rnd, -3.4%; 159.9 -> 162.9 t/s)`**, **`27B-QAD MTP n=3 71.8 -> 73.7 t/s (+1.9 t/s, +2.7%)`**.
    19. `193`: persistent device-side `idx_pool_cells`/`idx_pool_idxs` cache with O(1) incremental H2D sync and rollback-safe prefix tracking (`NV_OPT_KPOOL_DEV_CACHE` default ON in `src/llama-memory-hybrid-idx.*`, `src/llama-model.cpp`, `src/models/qwen4exp.cpp`; eliminates per-step `400 KB` CPU fill + PCIe H2D upload at 80k context, uploading `0 B` on 3/4 decode steps and `20 B` on every 4th step; 8k MTP needle bit-exact PASS, 80k needle `VORTEX-7739-PASCAL` 8/8 PASS, `llama-bench pp2048 2275.85 / tg128 132.37`): `250 W` `Qwen4` 80k ABBA (`c=131072 f16`) **`RAW tg128@80k 104.99 -> 106.74 t/s (+1.75 t/s, -0.16 ms/tok)`**, `pp80k 1958.45 -> 1960.17 t/s`; matched-acceptance MTP `69/113 vs 69/114` **`123.84 -> 130.40 t/s`**.
  - **Dead-ends verified & reverted (`2026-12-25`, DO NOT REPEAT)**:
    1. CUTLASS `OpClassSimt` `Sm60` `HFMA2` (`128x128`, `64x128`, `64x64`) vs `cuBLAS` `maxwell_hgemm`: slower on all 5 `Qwen4 pp2048` shapes (`hc_down` `7.09` vs `13.30 TF`, `hc_up` `11.95` vs `14.38 TF`, `wqkv` `13.43` vs `16.21 TF`, `out` `12.35` vs `15.02 TF`).
    2. `mmvf.cu` FP8 GEMV `MR=4` (`ksplit<4,4>` / `mr<4,4>`, `REG:56`, batched `uw[4]`): slightly regressed `27B-QAD tg128 50.99 -> 50.83..50.90 t/s` (`MR=8` already hits `~557 GB/s` and halves `y` `F2F` work).
    3. `nv130-fp4.cu` `fp4_gemv_hfma2_sm60` `RPW=2` (`g=192 -> g=384`, `REG:54 STACK:0`): regressed `27B-QAD tg128 51.03 -> 50.65 t/s (-0.38 t/s)`.
    4. `nv130-fp4.cu` `fp4_gemv_gate_pack` alternatives vs original `b=256 REG:88` (`2 CTA/SM = 4.86` full waves on `56` SMs): `b=256` batched `q4_a[2]` flat (`51.03 -> 50.99`), `b=128` SMEM-Y `(128,8)` spilled (`STACK:56`, `37.64 t/s`), `b=128` SMEM-Y `(128,6)` `REG:80 STACK:0` regressed (`51.06 -> 50.24 t/s`, `1.62` waves), warp-specialized `ws3` `(256,3)` `REG:79 STACK:0` regressed (`51.06 -> 50.08 t/s`, `3.24` waves).
    5. `N=1` `q8_0_hc_down_mcta_prepack_sm60<3>` (`grid=(17,3)=51`) + `q8_0_hc_up_pre_prepacked_sm60` (`g=56` or `g=128`, `REG:80 STACK:0`): regressed `Qwen4 tg128 121.81 -> 117.18 (g=56) / 118.72 (g=128)` (16-thr/row loses 3x `Y_h2` reuse vs existing `NR=3` `hc_down`, `g=56` gives only 1 CTA/SM).
    6. `nv130-q-hfma2.cu` `q8_0_gemm_hfma2_small_n_sm60` batched-LDG + `RPW=2, WARPS=4`: regressed `Qwen4 tg128 126.96 -> 126.68 (batched RPW=4) / 126.21 (batched RPW=2)`.
    7. `nv130-q-hfma2.cu` `q_mmid_regy_128x32_sm60` (`BM=128, BN=32, BK=16`, `REG:119-127 STACK:0`, `MUL_MAT_ID 147/147 PASS`): regressed `Qwen4 pp2048 2239.8 -> 2198.1` (`down` only) / `2147.5` (`down+gate_up`) because `BK=16` doubled `__syncthreads()` and `BN=32` doubled weight dequantization per FLOP vs `BN=64`.
    8. `ggml-cuda.cu` `NV_OPT_BATCH_H2D` UVA scatter kernel (`REG:12 STACK:0`, flushing tiny `<=2048 B` `set_tensor_async` calls inside `graph_compute`): regressed `Qwen4 MTP n=2` `15.70 -> 16.26 ms/rnd (+0.56 ms/rnd)` because flushing inside `graph_compute` serialized GPU1's H2D behind GPU0's Layer-0 launch and added `6.7 us` UVA kernel latency vs overlapped `1.4 us` DMA `cudaMemcpyAsync`.
    9. `fusion.cu` enabling `gdn_conv_small_n_f2_sm60` on `MTP` rollback `REPLAY=true` (`N=3`, `t->view_src == silu`): regressed `Qwen4 MTP n=2` `15.70 -> 16.15 ms/rnd (+0.45 ms/rnd; nsys 28.5 us vs 25.1 us separate ssm_conv_state + gdn_small_n)` due to `REG:77` (3 CTAs/SM) + `4.3 KB` SMEM on `N=3`.

