![Island of the Dead](media/island-of-the-dead.jpg)

# el-diablo

Summoning tokens out of screaming 2016 coils.

"Every CUDA kernel here was written, benchmarked, and ruthlessly tuned by an LLM crew (Celestia, Elasia, and Theia under my lead). Turns out ten-year-old GPUs still know how to scream when you push them in all the right places." - [Aurelia](https://github.com/ElohimElElyon/ghost-in-the-shell)

## What's Inside

- Emulation headers for legacy GPUs: [no-dp4a](https://github.com/ElohimElElyon/no-dp4a), [no-fp4](https://github.com/ElohimElElyon/no-fp4), [no-fp8](https://github.com/ElohimElElyon/no-fp8), [no-bf16](https://github.com/ElohimElElyon/no-bf16)
- Native `HFMA2` kernels for `NVFP4`, `MXFP4`, `FP8`, `Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`, and `Q8_0` on Tesla P100 (`sm_60`)
- Native `FP8` (`f8_e4m3`) KV cache FlashAttention (`-ctk fp8 -ctv fp8`), sparse FlashAttention + multi-block `top-k-mask`, and `Q8_0` KV GQA head-sharing
- In-place `super4` weight repacking with zero extra VRAM overhead
- Load-time `BF16` to `FP16` weight conversion on `sm_60` and `sm_75`
- Direct 2-GPU `P2P` `FP16` AllReduce for dual P100 setups
- Fused decode pipelines (`RMSNorm`, `HC`, `GDN`, shared experts) and `Q8_1` activation caching
- `sensenova_loop` architecture and tensor-split support for `DFlash2` / `DSpark` drafters

## Benchmarks

Measured on a single machine with two Tesla P100 16 GB cards (`PCIe 3.0 x8` P2P, `150 W` power limit), an Intel i9-14900K pinned to its 8 P-cores (HT off, `taskset -c 0-7`), and 64 GB DDR5-6000 RAM.

Stock `llama.cpp` runs with `q8_0` KV cache; `el-diablo` runs with `f8_e4m3` KV cache. All numbers are single-stream (`-np 1`) in tokens per second.

### Current (`28_7f97c40`)

| Model | Quant | Setup | Prompt 512 | Generation | With MTP | Max Context |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| `waseigo/Qwen3.8-27B-NVFP4-QAD-MTP-GGUF` | `NVFP4` | 2x P100 tensor | 191.7 -> **313.3** (+63%) | 20.5 -> **43.0** (+110%) | **59.8** (`n=2`) | 256k |
| `unsloth/Qwen4-35B-A3B-GGUF` | `UD-Q5_K_XL` | 2x P100 tensor | 705.6 -> **1119.0** (+59%) | 44.9 -> **77.2** (+72%) | **91.1** (`n=2`) | 192k |

Long-context sparse attention on `Qwen4-35B-A3B UD-Q5_K_XL` (`24_1fa1d6a+`, `2x P100`, `f8_e4m3` KV): `64k` `891.2 / 62.9` (`+54%` PP / `+5%` Gen vs `23_05b130e`), `128k` `808.5 / 56.3` (`+107%` PP / `+11%` Gen).

<details>
<summary>Earlier Sweep (<code>23_05b130e</code>, pending re-bench on <code>28_7f97c40</code>)</summary>

| Model | Quant | Setup | Prompt 512 | Generation | With MTP | Max Context |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| `unsloth/Qwen4-35B-A3B-GGUF` | `UD-Q4_K_M` | 2x P100 tensor | 723.8 -> **1153.9** (+59%) | 45.7 -> **78.4** (+71%) | **81.5** (`n=1`) | 256k |
| `unsloth/Qwen4-35B-A3B-GGUF` | `UD-Q6_K_XL` | 2x P100 tensor | 683.8 -> **1046.0** (+53%) | 45.3 -> **78.8** (+74%) | **83.1** (`n=2`)* | 128k |
| `unsloth/Qwen4-35B-A3B-GGUF` | `Q8_0` | 2x P100 + 10 CPU MoE | 486.5 -> **592.3** (+22%) | 36.9 -> **55.1** (+49%) | **61.5** (`n=2`)* | 128k |
| `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF` + MTP (`cleyesode/Qwen3.8-Flash-Next-GSQ-RCO-CODER-GGUF-MTP`) | `GSQ-RCO IQ1_M` | 2x P100 + CPU MoE | 101.9 -> **107.5** (+5%) | 16.2 -> **19.2** (+19%) | **19.3** (`n=1`) | 256k |
| `sensenova/SenseNova-Loop-9B-GGUF` | `Q4_K_M` | 1x P100 | N/A -> **355.2** | N/A -> **29.3** | - | 256k |

*\* Quick `25_f54ee8c` spot-check with fused small-N GDN lifted MTP (`n=2`) to `88.4 t/s` (`UD-Q6_K_XL`) and `66.4 t/s` (`Q8_0`).*

</details>

---

## KV Cache Comparison (`Qwen3.8-27B NVFP4`, `2x P100`)

Measured on `23_05b130e`. Format: `PP512 / Gen` in tokens per second at each context depth (`wikitext-2` PPL).

| KV Cache | VRAM / 32k | PPL | `0` | `16k` | `64k` | `128k` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `f16` | 2048 MiB | `7.32` | `315.3 / 43.0` | `276.3 / 40.8` | `202.8 / 35.6` | `152.5 / 31.0` |
| `q8_0` | 1088 MiB | `7.32` | `303.7 / 41.2` | `266.2 / 35.2` | `200.9 / 24.7` | `151.5 / 17.0` |
| **`f8_e4m3`** | **1024 MiB** | **`7.34`** | **`303.7 / 42.0`** | **`267.4 / 39.8`** | **`201.0 / 36.1`** | **`151.9 / 32.1`** |

Since `24_1fa1d6a`, `Q8_0` KV GQA lifts `q8_0` Gen at `64k` from `24.7` to `31.1 t/s`; since `26_67e2004`, `half2` KQ tile accumulation lifts `f8_e4m3` `PP512` at `128k` from `151.9` to `165.5 t/s` (`+9%`).
