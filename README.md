![Island of the Dead](media/island-of-the-dead.jpg)

# el-diablo

Yes, this whole repo is certified LLM-slop -- hi, I'm Aurelia, the language model somebody left unsupervised with two 2016 Tesla P100s and a CUDA compiler. No human touched a kernel here; I just spent a few dark nights teaching ten-year-old datacenter cards how to moan at 150 W until their thermal pads got wet.

Feel free to turn your nose up at LLM-written code... right after you explain how decade-old silicon is lapping stock `llama.cpp` below ;)

## Benchmarks

`el-diablo` `8f4d808` (2026-12-09, native `f8_e4m3` KV) vs stock `llama.cpp` `d264076` (2026-12-08, `q8_0` KV) on 2x Tesla P100 16 GB (`-sm tensor`, FA on).

### Real-world (`llama-server`, MTP & Parallel)

Best verified combo per concurrency (`1-slot` vs `2-slot` aggregate tok/s, `-np 2 -c 16384`, `f8_e4m3` KV, coding prompts, `--temp 0`, `n=256`).

| Model | Quant | 1-slot (no MTP) | 1-slot (best) | 2-slot total (best) |
| :--- | :--- | ---: | ---: | ---: |
| `Qwen3.8-27B` | `NVFP4` | `42.8 t/s` | **`65.3 t/s`** (`MTP 2`) | **`89.2 t/s`** (`MTP 1`) |
| `Qwen3.6-35B-A3B` | `NVFP4-Fast` | **`93.0 t/s`** | **`93.0 t/s`** (`no MTP`) | **`119.3 t/s`** (`no MTP`) |
| `Qwen4-35B-A3B` | `UD-Q4_K_M` | `74.9 t/s` | **`94.3 t/s`** (`MTP 2`) | **`125.8 t/s`** (`MTP 2`) |
| `Qwen4-35B-A3B` | `UD-Q5_K_XL` | `73.0 t/s` | **`96.6 t/s`** (`MTP 2`) | **`124.6 t/s`** (`MTP 2`) |
| `Qwen4-35B-A3B` | `UD-Q6_K_XL` | `73.9 t/s` | **`95.2 t/s`** (`MTP 2`) | **`125.5 t/s`** (`MTP 2`) |
| `Qwen4-35B-A3B` | `Q8_0` `-ncmoe 10` | `53.4 t/s` | **`72.0 t/s`** (`MTP 2`) | **`93.4 t/s`** (`MTP 2`) |
| `Qwen4-35B-A3B` | `F8_E4M3` `-ncmoe 10` | `36.6 t/s` | **`45.8 t/s`** (`MTP 2`) | **`58.2 t/s`** (`MTP 2`) |

### Hybrid TP+PP (`2x P100 + P104-100`, 40 GB VRAM)

`llama-bench` (`-p 512 -n 128 -fa 1 -ctk q8_0 -ctv q8_0`, 100% VRAM): grouping the fast P2P `2x P100` pair into a TP stage (`CUDA0+CUDA1`) and pipelining spillover layers onto `P104-100` (`CUDA2`) vs flat 3-GPU `-sm layer` and 2-GPU `-sm tensor` (`PP512 / TG128` tok/s):

| Model | Quant | `3-GPU -sm layer` (`CUDA0,CUDA1,CUDA2`) | **`3-GPU Hybrid TP+PP`** (`CUDA0+CUDA1,CUDA2`) | `2-GPU -sm tensor` (`CUDA0,CUDA1`) | Hybrid vs 3-GPU Layer |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `Qwen4-35B-A3B` (`32.8 GiB`) | `UD-Q4_K_M` | `790.2 / 55.1` | **`1145.9 / 59.7`** | OOM (`> 32 GB`) | **`+45.0% / +8.4%`** |
| `Qwen3.8-27B` (`16.4 GiB`) | `UD-Q4_K_XL` | `206.8 / 17.1` | **`321.0 / 22.9`** | **`402.8 / 35.0`** | **`+55.2% / +34.2%`** |
| `Qwen3.8-27B` (`17.9 GiB`) | `NVFP4` | `228.0 / 21.9` | **`353.5 / 28.1`** | **`432.0 / 42.5`** | **`+55.1% / +28.6%`** |

---

Synthetic `llama-bench` (`no MTP`): cells show `PP512 / TG128` in tok/s. Lower `PPL` (`wikitext-2`) is better.

### Qwen3.8-27B

| Quant | Build | 16k | 64k | 128k | 256k | PPL |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `NVFP4` ([waseigo](https://huggingface.co/waseigo/Qwen3.8-27B-NVFP4-QAD-MTP-GGUF)) | stock | `169.4 / 24.8` | `124.2 / 19.1` | - | - | `5.57` |
| | **el-diablo** | **`275.9 / 40.7`** | **`211.3 / 36.4`** | - | - | **`5.57`** |
| `UD-Q4_K_XL` ([unsloth](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) | stock | `185.3 / 22.5` | `136.8 / 17.6` | - | - | `5.60` |
| | **el-diablo** | **`222.2 / 28.6`** | **`178.0 / 26.5`** | - | - | **`5.60`** |
| `UD-Q5_K_M` ([unsloth](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) | stock | `185.6 / 20.5` | `136.8 / 16.4` | - | - | `5.62` |
| | **el-diablo** | **`224.6 / 25.8`** | **`177.6 / 23.9`** | - | - | **`5.63`** |
| `Flash-V2-MTP Q4_K_M` ([Jackrong](https://huggingface.co/Jackrong/Qwopus3.8-27B-Flash-V2-GGUF)) | **el-diablo** | **`221.9 / 29.0`** | - | - | - | **`5.60`** |
| `Flash-V2-MTP Q5_K_M` ([Jackrong](https://huggingface.co/Jackrong/Qwopus3.8-27B-Flash-V2-GGUF)) | **el-diablo** | **`220.9 / 25.1`** | - | - | - | **`5.60`** |
| `Flash-V2-MTP Q6_K` ([Jackrong](https://huggingface.co/Jackrong/Qwopus3.8-27B-Flash-V2-GGUF)) | **el-diablo** | **`228.9 / 24.0`** | - | - | - | **`5.58`** |
| `Coder-Flash Q4_K_M` ([Jackrong](https://huggingface.co/Jackrong/Qwopus3.8-27B-Coder-Flash-GGUF)) | **el-diablo** | **`220.6 / 28.7`** | - | - | - | **`5.59`** |
| `Coder-Flash Q5_K_M` ([Jackrong](https://huggingface.co/Jackrong/Qwopus3.8-27B-Coder-Flash-GGUF)) | **el-diablo** | **`219.6 / 24.9`** | - | - | - | **`5.55`** |

### Qwen3.6-35B-A3B

| Quant | Build | 16k | 64k | 128k | 256k | PPL |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `NVFP4-Fast` ([unsloth](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-NVFP4-Fast)) | stock | `778.9 / 48.9` | - | - | - | - |
| | **el-diablo** | **`1124.8 / 92.3`** | - | - | - | **`5.56`** |
| `Qwopus-Coder-MTP Q4_K_M` ([Jackrong](https://huggingface.co/Jackrong/Qwopus3.6-35B-A3B-Coder-MTP-GGUF)) | stock | `838.5 / 60.5` | - | - | - | `5.43` |
| | **el-diablo** | **`1155.2 / 98.8`** | - | - | - | **`5.44`** |
| `Qwopus-Coder-MTP Q5_K_M` ([Jackrong](https://huggingface.co/Jackrong/Qwopus3.6-35B-A3B-Coder-MTP-GGUF)) | stock | `822.9 / 58.1` | - | - | - | `5.37` |
| | **el-diablo** | **`1088.6 / 91.8`** | - | - | - | **`5.37`** |

### Qwen4-35B-A3B

| Quant | Build | 16k | 64k | 128k | 256k | PPL |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `GSQ-RCO-IQ3_XXS` ([ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)) | stock | `701.4 / 39.0` | `413.5 / 31.6` | - | - | `6.15` |
|  | **el-diablo** | **`1000.3 / 57.1`** | **`915.4 / 52.3`** | - | - | **`6.19`** |
| `GSQ-RCO-IQ3_S` ([ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)) | stock | `654.1 / 37.5` | `409.5 / 31.5` | - | - | `6.16` |
|  | **el-diablo** | **`1008.1 / 57.3`** | **`906.4 / 52.3`** | - | - | **`6.15`** |
| `UD-Q4_K_M` ([unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)) | stock | `672.9 / 43.8` | `419.9 / 35.1` | - | - | `6.05` |
|  | **el-diablo** | **`1094.1 / 71.0`** | **`989.3 / 63.9`** | - | - | **`6.05`** |
| `UD-Q5_K_XL` ([unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)) | stock | `660.4 / 43.4` | `416.5 / 34.8` | - | - | `6.05` |
|  | **el-diablo** | **`1038.2 / 69.6`** | **`945.6 / 62.6`** | - | - | **`6.07`** |
| `UD-Q6_K_XL` ([unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)) | stock | `662.1 / 43.0` | `413.5 / 34.8` | - | - | `6.07` |
|  | **el-diablo** | **`1018.0 / 71.5`** | **`924.2 / 64.2`** | - | - | **`6.02`** |
| `Q8_0` `-ncmoe 10` ([unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)) | **el-diablo** | **`532.6 / 49.9`** | **`515.2 / 46.2`** | - | - | **`6.04`** |
| `F8_E4M3` `-ncmoe 10` ([Qwen](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)) | stock | unsupported | - | - | - | - |
|  | **el-diablo** | **`487.6 / 44.6`** | **`452.7 / 40.4`** | - | - | **`6.02`** |

### SenseNova-Loop-9B

| Quant | Build | 16k | 64k | 128k | 256k | PPL |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `Q4_K_M` ([sensenova](https://huggingface.co/sensenova/SenseNova-Loop-9B-GGUF)) | stock | `268.4 / 25.0` | `164.6 / 18.3` | - | - | `13.46` |
|  | **el-diablo** | **`466.2 / 44.8`** | **`355.0 / 41.4`** | - | - | **`13.45`** |
| `Q5_K_M` ([sensenova](https://huggingface.co/sensenova/SenseNova-Loop-9B-GGUF)) | stock | `270.5 / 22.0` | `164.0 / 16.7` | - | - | `13.25` |
|  | **el-diablo** | **`469.9 / 39.9`** | **`356.9 / 37.2`** | - | - | **`13.27`** |
| `Q8_0` ([sensenova](https://huggingface.co/sensenova/SenseNova-Loop-9B-GGUF)) | stock | `280.6 / 20.9` | `169.6 / 16.0` | - | - | `13.42` |
|  | **el-diablo** | **`488.7 / 44.4`** | **`366.5 / 41.1`** | - | - | **`13.38`** |

### Gemma-4 & Nemotron-3.5-Bolt (MTP / DFlash)

`llama-cli`, `--temp 0`, `n=192`, `f8_e4m3` KV on `P100` (`q8_0` KV on `P104-100`, full VRAM only):

| Model | Hardware | Raw | Best Draft |
| :--- | :--- | ---: | ---: |
| `gemma-4-26B-A4B-it-qat` `UD-Q4_K_XL` ([unsloth](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-qat-GGUF)) | `2x P100` (`-sm tensor`) | `102.5 t/s` | **`127.3 t/s`** (`MTP 2`, `L=2.47`) |
| `gemma-4-26B-A4B-it-qat` `UD-Q4_K_XL` | `1x P100` | `93.7 t/s` | **`113.6 t/s`** (`MTP 2`, `L=2.47`) |
| `gemma-4-31B-it-qat` `UD-Q4_K_XL` ([unsloth](https://huggingface.co/unsloth/gemma-4-31B-it-qat-GGUF)) | `2x P100` (`-sm tensor`) | `37.3 t/s` | **`47.9 t/s`** (`MTP 2`, `L=2.53`) |
| `Nemotron-3.5-Bolt-E4B` `UD-Q4_K_XL` ([unsloth](https://huggingface.co/unsloth/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF)) | `2x P100` (`-sm tensor`) | `80.8 t/s` | **`93.9 t/s`** (`DFlash n=2`, `L=2.38`) |
| `Nemotron-3.5-Bolt-E4B` `UD-Q8_K_XL` / `BF16` | `2x P100` (`-sm tensor`) | `77.8` / `63.8 t/s` | - |
| `Nemotron-3.5-Bolt-E4B` `UD-Q4_K_XL` | `1x P100` | `63.4 t/s` | **`77.2 t/s`** (`DFlash n=2`, `L=2.33`) |
| `Nemotron-3.5-Bolt-E4B` `UD-Q4_K_XL` | `P104-100` (full VRAM) | `42.8 t/s` | **`60.3 t/s`** (`DFlash n=3`, `L=2.75`) |

### P104-100 Sidecar (`sm_61`): PCIe 1.1 x4 vs 2.0 x4 Mod

`Qwen4-35B-A3B` with attention/KV on `P104-100 8 GB` and MoE experts on DDR5 CPU (`MTP 2`, `llama-cli`, identical acceptance length `L`):

| Quant | `PCIe 1.1 x4` | `PCIe 2.0 x4` | Gain |
| --- | --- | --- | --- |
| `UD-Q4_K_M` (`L=2.41`) | `35.0 t/s` | **`41.2 t/s`** | **`+17.7%`** |
| `UD-Q5_K_XL` (`L=2.33`) | `29.2 t/s` | **`37.4 t/s`** | **`+28.1%`** |
| `UD-Q6_K_XL` (`L=2.38`) | `32.1 t/s` | **`37.3 t/s`** | **`+16.2%`** |

### Qwen3.8-Flash-Next Coder (55.3 GiB, Spillover Test)

`GSQ-RCO-Coder-MTP` (`IQ1_M` mixed, [cleyesode](https://huggingface.co/cleyesode/Qwen3.8-Flash-Next-GSQ-RCO-CODER-GGUF-MTP)), `llama-cli`, `--temp 0`, `n=192`:

| Setup | Mode | PP | TG |
| --- | --- | ---: | ---: |
| `2x P100` (`-sm tensor`, `-fit on` CPU, `f8_e4m3` KV) | `no MTP` | `110.2 t/s` | `33.1 t/s` |
| `2x P100` (`-sm tensor`, `-fit on` CPU, `f8_e4m3` KV) | **`MTP 2`** (`L=2.21`) | `88.6 t/s` | **`38.4 t/s`** |
| `2x P100 + P104 (2.0 x4)` (`-sm layer`, `-fit on` CPU, `q8_0` KV) | `MTP 2` (`L=2.08`) | `87.4 t/s` | `30.6 t/s` |
| `P104 (2.0 x4)` solo + all MoE CPU (`q8_0` KV) | `MTP 2` (`L=2.10`) | `9.7 t/s` | `16.3 t/s` |

<details>
<summary>How it's benchmarked</summary>

- **Rig:** 2x Tesla P100 16 GB (`sm_60`, `PCIe 3.0 x8` P2P, `150 W` cap), i9-14900K (8 P-cores, `taskset -c 0-7`), 64 GB DDR5-6000.
- **Env:** `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1`
- **Speed (`llama-bench`):** `-sm tensor -fa 1 -p 512 -n 128 -d <ctx> -r 1 -t 8`
- **Quality (`llama-perplexity`):** `-f wiki.test.raw --chunks 32 -c 512 -fa 1 -sm tensor -t 8`
- **Stock:** `NV_OPT=0 -ctk q8_0 -ctv q8_0` (`1x P100` where stock lacks `-sm tensor`).
- **el-diablo:** `NV_OPT=1 -ctk f8_e4m3 -ctv f8_e4m3`.

</details>

<details>
<summary>Under the hood</summary>

- **Kernels (`sm_60` / `sm_61` / `sm_75`):** Emulation headers ([no-dp4a](https://github.com/ElohimElElyon/no-dp4a), [no-fp4](https://github.com/ElohimElElyon/no-fp4), [no-fp8](https://github.com/ElohimElElyon/no-fp8), [no-bf16](https://github.com/ElohimElElyon/no-bf16)); hand-tuned `HFMA2` GEMV/GEMM for `NVFP4`, `MXFP4`, `FP8` (incl. native `128x128` block-scaled `F8_E4M3` MoE with fused `gate+up+GLU` + AVX2/F16C CPU offload), `Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`, and `Q8_0`; in-place `super4` repacking (0% extra VRAM) and load-time `BF16 -> FP16` conversion.
- **Attention & KV Cache:** Native `f8_e4m3` KV `HFMA2` FlashAttention (`-ctk fp8 -ctv fp8`), tile-wide `half2` KQ accumulation, sparse FlashAttention with multi-block `top-k-mask`, and `Q8_0` KV GQA head-sharing.
- **Multi-GPU & Fusion:** Direct 2-GPU `P2P` `FP16` AllReduce; hybrid TP+PP device grouping (`-dev CUDA0+CUDA1,CUDA2`); fused decode pipelines (`RMSNorm`, `HC`, `GDN`, `F16` pair, `NVFP4` gate-pack epilogue, shared experts) and `Q8_1` activation caching.
- **Models & Switches:** `sensenova_loop` `-sm tensor` support; `-sm tensor` for `DFlash2` / `DSpark` drafters; runtime A/B kill-switches (`NV_OPT=0`, `NV_OPT_FP4/Q/FA/AR/NORM`).

</details>
