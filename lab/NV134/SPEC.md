# NV134 - GP104 / GP102 / GP106 (`sm_61`)

- **Target GPUs**: NVIDIA P104-100, GTX 1070 / 1080 / 1080 Ti, Tesla P40 / P4
- **Compute**: `128` FP32 cores/SM, native `4x INT8` (`__dp4a`), `1:64` throughput `FP16` (avoid `HFMA2` compute paths), no Tensor Cores
- **Memory & Limits**: GDDR5 / GDDR5X, `96 KB` SMEM/SM (`48 KB` max per CTA), `65536` regs/SM (`max 255/thread`)
