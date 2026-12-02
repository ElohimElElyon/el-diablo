# NV130 - GP100 (`sm_60`)

- **Target GPUs**: NVIDIA Tesla P100 (`16 GB` / `12 GB` HBM2)
- **Compute**: `56` SMs (`3584` FP32 cores), full-rate `2x FP16` (`HFMA2`), `1/2`-rate `FP64`, no `INT8 dp4a`, no Tensor Cores
- **Memory & Limits**: `732 GB/s` theoretical HBM2 (`4096 KB` L2), `64 KB` SMEM/SM, `65536` regs/SM (`max 255/thread`)

## Measured Microarchitecture Latencies (`el-diablo`, GPU 0/1)

| Path | Latency (cyc) | Notes |
| --- | ---: | --- |
| SMEM | `30.0` | Fastest on-chip staging path |
| SHFL | `30.5` | `4.88 cyc/op` throughput |
| L1 / TEX | `91.0` | High Pascal TEX latency; stage reused tiles in SMEM |
| L2 | `257.2` | Pointer-chase L2 hit |
| DRAM (64 MB, 256B) | `478.4 - 505.5` | `__ldg 478.4`, `.ca 482.8`, `.cg 496.8`, `.cs 505.5` cyc |

## SM Resource & Occupancy Budgets (`sm_60`, live `cudaGetDeviceProperties`)

- **Limits**: `56` SMs, `warpSize=32`, `2048` maxThreads/SM (`64` warps/SM), `32` maxBlocks/SM, `1024` maxThreads/block, `65536` regs/SM (`65536`/block), `64 KB` SMEM/SM (`48 KB`/block), `4096 KB` L2.
- **Register budget / thread**: `100%` (64w) = `32`, `75%` (48w) = `40`, `50%` (32w) = `64`, `25%` (16w) = `128`.
- **SMEM budget @ 100% occ**: `block=128` (16 blk/SM) = `4096 B` (`32 B/thr`), `block=256` (8 blk/SM) = `8192 B` (`32 B/thr`), `block=512` (4 blk/SM) = `16384 B` (`32 B/thr`).
