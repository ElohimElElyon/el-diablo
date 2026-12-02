# NV168 - TU116 / TU117 (`sm_75` non-TC)

- **Target GPUs**: NVIDIA GTX 1650 / 1650 SUPER / 1660 / 1660 SUPER / 1660 Ti
- **Compute**: `64` FP32 + `64` INT32 concurrent pipes/SM, `2x FP16` shader units, native `INT8 dp4a`, **no hardware Tensor Cores**
- **Memory & Limits**: GDDR5 / GDDR6, `64 KB` unified L1/SMEM per SM, `65536` regs/SM (`max 255/thread`)

## Measured Microarchitecture & Primitive Policy (`el-diablo`, GPU 2)

| Path / Primitive | Measured | Policy / Notes |
| --- | --- | --- |
| SHFL | `25.1 cyc` | Fast Turing warp shuffle |
| SMEM | `30.1 cyc` | Unified L1/SMEM |
| L1 / TEX | `40.0 cyc` | `2.3x` faster than Pascal TEX |
| L2 | `226.8 cyc` | Pointer-chase L2 hit |
| HW `__dp4a` | `4.55 cyc` lat / `2.37 cyc` tp | Prefer HW `__dp4a` over `no_int_hfma2` |
| Emulation headers | `no_fp4`, `no_fp8`, `no_bf16` | Enable on `sm_75` (fast FP16 + no native FP4/FP8/BF16) |
| DRAM (64 MB, 256B) | `413.7 - 437.6 cyc` | `.cs 413.7` (`-24 cyc`), `__ldg 437.3`, `.ca 437.6`, `.cg 437.5` cyc |

## SM Resource & Occupancy Budgets (`sm_75`, GTX 1650 SUPER live `cudaGetDeviceProperties`)

- **Limits**: `20` SMs, `warpSize=32`, `1024` maxThreads/SM (`32` warps/SM), `16` maxBlocks/SM, `1024` maxThreads/block, `65536` regs/SM (`65536`/block), `64 KB` SMEM/SM (`48 KB` default / `64 KB` opt-in per block), `1024 KB` L2.
- **Register budget / thread**: `100%` (32w) = `64`, `75%` (24w) = `80`, `50%` (16w) = `128`, `25%` (8w) = `255`.
- **SMEM budget @ 100% occ**: `block=128` (8 blk/SM) = `8192 B` (`64 B/thr`), `block=256` (4 blk/SM) = `16384 B` (`64 B/thr`), `block=512` (2 blk/SM) = `32768 B` (`64 B/thr`).
