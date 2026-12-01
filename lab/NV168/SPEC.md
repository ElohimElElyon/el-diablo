# NV168 - TU116 / TU117 (`sm_75` non-TC)

- **Target GPUs**: NVIDIA GTX 1650 / 1650 SUPER / 1660 / 1660 SUPER / 1660 Ti
- **Compute**: `64` FP32 + `64` INT32 concurrent pipes/SM, `2x FP16` shader units, native `INT8 dp4a`, **no hardware Tensor Cores**
- **Memory & Limits**: GDDR5 / GDDR6, `64 KB` unified L1/SMEM per SM, `65536` regs/SM (`max 255/thread`)
