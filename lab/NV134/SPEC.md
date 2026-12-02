# NV134 - GP104 / GP102 / GP106 (`sm_61`)

- **Target GPUs**: NVIDIA P104-100, GTX 1070 / 1080 / 1080 Ti, Tesla P40 / P4
- **Compute**: `128` FP32 cores/SM, native `4x INT8` (`__dp4a`), `1:64` throughput `FP16` (avoid `HFMA2` compute paths), no Tensor Cores
- **Memory & Limits**: GDDR5 / GDDR5X, `96 KB` SMEM/SM (`48 KB` max per CTA), `65536` regs/SM (`max 255/thread`)

## Measured Microarchitecture & Primitive Rules (`el-diablo`, GPU 3)

| Path / Primitive | Measured | Policy / Notes |
| --- | --- | --- |
| SHFL | `30.6 cyc` | Low-latency warp shuffle |
| SMEM | `34.6 cyc` | Stage reused tiles over L1/TEX |
| L1 / TEX | `92.0 cyc` | Pascal TEX latency |
| L2 | `229.4 cyc` | Pointer-chase L2 hit |
| HW `__dp4a` | `6.72 cyc` lat / `1.71 cyc` tp | Always use native `__dp4a` for INT8 dots |
| FP16 `HMUL2` / `HFMA2` | `8.5-9.4x` penalty (`1:64` rate) | **Hard ban** on `no_int_hfma2` and `HMUL2` helpers |
| `no_fp8_e4m3_to_float*` | F32 `FMUL` (`* 256.0f`) | Fixed to avoid `HMUL2`; full F32 speed on `sm_61` |
| DRAM (64 MB, 256B) | `406.3 - 407.1 cyc` | `__ldg 406.3`, `.ca 407.1`, `.cg 407.0`, `.cs 406.4` cyc |

## SM Resource & Occupancy Budgets (`sm_61`, P104-100 live `cudaGetDeviceProperties`)

- **Limits**: `15` SMs, `warpSize=32`, `2048` maxThreads/SM (`64` warps/SM), `32` maxBlocks/SM, `1024` maxThreads/block, `65536` regs/SM (`65536`/block), `96 KB` SMEM/SM (`48 KB`/block), `2048 KB` L2.
- **Register budget / thread**: `100%` (64w) = `32`, `75%` (48w) = `40`, `50%` (32w) = `64`, `25%` (16w) = `128`.
- **SMEM budget @ 100% occ**: `block=128` (16 blk/SM) = `6144 B` (`48 B/thr`), `block=256` (8 blk/SM) = `12288 B` (`48 B/thr`), `block=512` (4 blk/SM) = `24576 B` (`48 B/thr`).
