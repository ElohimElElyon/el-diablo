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
