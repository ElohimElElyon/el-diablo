![Island of the Dead](media/island-of-the-dead.jpg)

# el-diablo (`pushin-P`)

**By Elohim El Elyon.**

Two weeks, modafinil, an ADHD hyperfocus to learn CUDA from scratch, and zero respect for the idea that pre-Tensor-Core silicon is obsolete. This fork is a sidekick built by hand -- raw PTX, `cuobjdump` SASS inspection, zero register spills (`STACK: 0`), and surgical kernel engineering to push modern LLMs (`NVFP4`, `FP8`, `BF16`, `MoE`, `MTP`) to the physical wall of Pascal and non-TC Turing GPUs.

## My Standalone Emulation Libraries

Built from scratch so old silicon can speak modern data types without vendor permission:

- **[no-dp4a](https://github.com/ElohimElElyon/no-dp4a)** -- native Pascal `VMAD.S8/S16` integer dot-product emulation (plus 2-accumulator ILP) for `sm_60` GPUs that never got `dp4a`.
- **[no-fp4](https://github.com/ElohimElElyon/no-fp4)** -- register-level `NVFP4` / `MXFP4` (`E2M1`) bit-unpack straight into `HFMA2`, running Blackwell-era 4-bit floats on 2016 HBM2 silicon.
- **[no-fp8](https://github.com/ElohimElElyon/no-fp8)** -- fast bit-level `FP8 E4M3` conversion and native `HFMA2` / `FP32` math for GPUs shipped years before Hopper.
- **[no-bf16](https://github.com/ElohimElElyon/no-bf16)** -- zero-bloat `BF16` emulation and clean routing to fast `FP16` / `FP32` pipelines (plus `no_int_hfma2.cuh`).

## Also Added on Top of `llama.cpp`

- **Models & CLI**: `sensenova_loop` architecture (looped-layer + hyper-connections) and `-ctk`/`-ctv` `fp8`/`f8` KV cache aliases.
- **Capabilities**: native `F8_E4M3` KV FlashAttention across Pascal & non-TC Turing, Pascal `sm_60` 2-GPU P2P `FP16`-wire AllReduce, zero-VRAM lazy in-place `super4` weight repacking, load-time `BF16 -> F16` conversion, per-chip `NV_OPT*` runtime A/B switches (`nv-chip.cuh`), and automated `lab/gate.sh` verification.

## Test Rig & Measured Silicon Topology

- **Host**: `EVGA Z690 CLASSIFIED`, `Intel Core i9-14900K` (HT off, 8 P-cores `0-7` @ `5.5 GHz`), `64 GB DDR5` (`PVV564G600C36K VIPER VENOM 2x32GB 6000MT/s @ 36-36-36 Samsung B-die`), `Ubuntu 24.04.5 LTS`, `Driver 580.178.04`, `CUDA 12.9`.
- **Policy**: stock boost clocks unlocked (no `nvidia-smi -ac`), strict `CUDA_DEVICE_ORDER=PCI_BUS_ID`, `-DGGML_CUDA_NCCL=OFF` (custom CUDA P2P).

| Codename | GPU | Arch | VRAM / Bus | PCIe Link & Topology | TDP (Cap / Stock) | Spec BW | Measured Read BW | Compute (FP16 / INT8) |
| :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| `NV130` | `2x Tesla P100-PCIE-16GB` | `GP100` (`sm_60`) | 16 GB HBM2 (4096-bit) | `PCIe Gen3 x8` CPU Root (`PHB`, **P2P 6.06 GB/s**) | 150 / 250 W | 732 GB/s | **595.57 GB/s** | 19.04 TF `HFMA2` / 7.93 TOPS (`no_dp4a`) |
| `NV134` | `NVIDIA P104-100 8GB` | `GP104` (`sm_61`) | 8 GB GDDR5X (256-bit) | `PCIe Gen1 x4` PCH | 150 / 180 W | 320 GB/s | **298.70 GB/s** | 0.11 TF (1:64 crippled) / **29.35 TOPS `dp4a`** |
| `NV168` | `GeForce GTX 1650 SUPER 4GB` | `TU116` (`sm_75`) | 4 GB GDDR6 (128-bit) | `PCIe Gen3 x4` PCH | 75 / 100 W | 192 GB/s | **180.47 GB/s** | 10.75 TF `FP16` / **21.50 TOPS `dp4a`** (no TC) |

Full benchmarks (`upstream/master` vs `pushin-P`, `PPL`, KV cache matrix, drafters, theoretical rooflines): [lab/RESULTS.md](lab/RESULTS.md).
