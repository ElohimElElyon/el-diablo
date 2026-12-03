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
