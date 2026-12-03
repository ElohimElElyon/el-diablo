# NV168 Findings (`TU116`, `sm_75` non-TC)

## Hardware Micro-Probe (`hw_probe`, GPU 2)

| Experiment | Measured | Takeaway |
| --- | --- | --- |
| VRAM Read BW (128 MB, `float4`) | `__ldg 180.0`, `.ca 180.1`, `.cg 180.1`, `.cs 180.0 GB/s` | Cache hint has zero impact on pure streaming BW (~94% of 192 GB/s GDDR6) |
| L1-Pollution (64 MB W + 4x 16 KB y) | `W:__ldg 175.3` vs `W:.cs 178.2` (`+1.7%`) vs `W:.cg 178.4 GB/s` (`+1.8%`) | Unified L1 benefits from L1-bypass (`.cs`/`.cg`) on streaming weights while keeping `y` in L1 |
| 16 KB `y` Broadcast (256 thr, 8 rows) | Coop SMEM `22.87 cyc` (`169.3 GB/s`), Warp0 SMEM `22.94` (`167.1`), SHFL `27.95` (`140.5`), `__ldg 27.65` (`139.4`) | Coop SMEM wins by `+21%` over `__ldg` and `+20%` over SHFL (MIO-limited) |
| Multi-Block SMEM (128 thr, 1..8 blk/SM) | `agg`: `57.5 -> 75.3 -> 91.2 -> 105.5 B/cyc/SM`; `dep_lat`: `22.0 -> 22.0 -> 32.0 -> 55.9 cyc` | Aggregate SMEM scales cleanly with blocks/SM; dep latency flat to `2 blk/SM`, climbs at `4-8 blk/SM` |

## Open-Accumulator ILP Probe (`__dp4a`, `sm_75`)

| Regime | Measured (`1-acc -> 2-acc`) | Verdict |
| --- | --- | --- |
| VRAM GEMV | `175.3 -> 175.4 GB/s` (`+0.05%`) | **SKIP**: GDDR6-bound, zero gain |
| Pure ALU | `-0.4..-1.4%` | **SKIP**: `IADD3` fold overhead regresses throughput |

## cuBLAS FP16 Emulated-TC Bug (`CUDA 12.9`, `sm_75` TU116)

| Mode (`4096x4096`, `N=2048`) | Throughput | % of `10.75 TF` Peak | Verdict |
| --- | ---: | ---: | --- |
| `CUBLAS_COMPUTE_16F` + `DEFAULT_TENSOR_OP` (stock) | `0.56 TF` | `5%` | **BUG**: cuBLAS dispatches SW-emulated TC kernels on non-TC `sm_75` |
| `CUBLAS_COMPUTE_16F_PEDANTIC` + `DEFAULT` | `8.16-8.48 TF` | `76-79%` | **+15.1x FIX**: native Turing `HFMA2`; skinny `N=8..64` still only `16-33%` roof |

## Live `ncu` Profile & `stream_k` Dead-End (`GPU 2`, `Qwen3.5-2B Q4_K_M`)

| Kernel / Experiment | Live `ncu` / Measured | Verdict |
| --- | --- | --- |
| `mmvq` (`tg`, `Q4_K/Q5_K/Q6_K`) | `89-92%` achieved occ, `85-89%` DRAM BW, `84-90%` L1 hit, `38-57%` long_scoreboard | Near GDDR6 ceiling; little headroom left |
| `mmq` (`pp256`, `Q4_K`, `115R`, `19.5 KB`) | `48.8%` achieved occ, `65.6%` SM, `12.6%` DRAM, `16.6%` math_pipe_throttle, `5.8%` long_scoreboard | Compute/ALU-bound (`IDP4A` shares INT/FP32 pipe) |
| `stream_k = true` in `mmq-config-pascal-dp4a.cuh` | `pp256..2048`: `-0.8..-1.5%` on `Q4_K_M`, `Q5_K_M`, `Q8_0` | **DEAD-END (reverted)**: fixup overhead outweighs tail-wave savings on 20 SMs |


## FP8 MMVF Dead-End (`12_1dcb5d6`)
- **`mmvf.cu` `type_acc = half` for `F8_E4M3` on `NV168` (DEAD-END, restricted to `NV130`)**: `N=4` regressed **2x** (`1146 us -> 2343 us`) on `TU116` due to inner-loop `__float22half2_rn` + register pressure; keeping `can_vec4` F32 in `mmvf` + `CUBLAS_COMPUTE_16F_PEDANTIC` for scaled `N > 128` preserves full `NV168` throughput.
