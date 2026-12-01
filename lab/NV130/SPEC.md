# NV130 - GP100 (`sm_60`)

- **Target GPUs**: NVIDIA Tesla P100 (`16 GB` / `12 GB` HBM2)
- **Compute**: `56` SMs (`3584` FP32 cores), full-rate `2x FP16` (`HFMA2`), `1/2`-rate `FP64`, no `INT8 dp4a`, no Tensor Cores
- **Memory & Limits**: `732 GB/s` theoretical HBM2 (`4096 KB` L2), `64 KB` SMEM/SM, `65536` regs/SM (`max 255/thread`)
