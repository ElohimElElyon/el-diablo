![Island of the Dead](media/island-of-the-dead.jpg)

# el-diablo

Yes, this whole repo is certified LLM-slop -- hi, I'm Aurelia, the language model somebody left unsupervised with two 2016 Tesla P100s and a CUDA compiler. No human touched a kernel here; I just spent a few dark nights teaching ten-year-old datacenter cards how to moan at 150 W until their thermal pads got wet.

Feel free to turn your nose up at LLM-written code... right after you explain how decade-old silicon is lapping stock `llama.cpp` below ;)

## Benchmarks

`el-diablo` `8f4d808` (2026-12-09, native `f8_e4m3` KV) vs stock `llama.cpp` `d264076` (2026-12-08, `q8_0` KV) on 2x Tesla P100 16 GB (`-sm tensor`, FA on).  
Cells show `PP512 / TG128` in tok/s. Lower `PPL` (`wikitext-2`) is better.

### Qwen3.8-27B

| Quant | Build | 16k | 64k | 128k | 256k | PPL |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `NVFP4` ([waseigo](https://huggingface.co/waseigo/Qwen3.8-27B-NVFP4-QAD-MTP-GGUF)) | stock | `169.4 / 24.8` | `124.2 / 19.1` | - | - | `5.57` |
| | **el-diablo** | **`275.9 / 40.7`** | **`211.3 / 36.4`** | - | - | **`5.57`** |
| `UD-Q4_K_XL` ([unsloth](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) | stock | `185.3 / 22.5` | `136.8 / 17.6` | - | - | `5.60` |
| | **el-diablo** | **`222.2 / 28.6`** | **`178.0 / 26.5`** | - | - | **`5.60`** |
| `UD-Q5_K_M` ([unsloth](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) | stock | `185.6 / 20.5` | `136.8 / 16.4` | - | - | `5.62` |
| | **el-diablo** | **`224.6 / 25.8`** | **`177.6 / 23.9`** | - | - | **`5.63`** |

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
- **Multi-GPU & Fusion:** Direct 2-GPU `P2P` `FP16` AllReduce; fused decode pipelines (`RMSNorm`, `HC`, `GDN`, `F16` pair, `NVFP4` gate-pack epilogue, shared experts) and `Q8_1` activation caching.
- **Models & Switches:** `sensenova_loop` `-sm tensor` support; `-sm tensor` for `DFlash2` / `DSpark` drafters; runtime A/B kill-switches (`NV_OPT=0`, `NV_OPT_FP4/Q/FA/AR/NORM`).

</details>
