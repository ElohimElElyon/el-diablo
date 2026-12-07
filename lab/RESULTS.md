# el-diablo Benchmark Results (`pushin-P`)

- **Comparison**: clean original `llama.cpp` `upstream/master` (`59b716523`, `2026-12-04`) vs `pushin-P` (`23_05b130e`, with `Qwen4` tracked from `22_2a3f323`). Original base: `00_0bdfeab` (`llama.cpp b12886`, `2026-12-01`).
- **Rig**: `i9-14900K` (HT off, P-cores `0-7` @ `5.5 GHz`), `64 GB DDR5-6000 36-36-36 Samsung B-die`, `CUDA 12.9`, stock boost clocks unlocked.
- **Legend**: `PPL (<)` = lower is better (measures quality / drift on `wikitext-2`); `KV` = KV cache quant type; `Drafter` = `none` (`llama-bench`) or `draft-mtp` (`llama-cli`); `Max PP / TG` = theoretical ceiling from measured Read BW.

## Top Highlights (`upstream -> pushin-P`)

| Chip | Model | Quant / KV / Drafter | PPL (<) | pp1k | tg128 | Max PP / TG |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| `NV130 2x` | `waseigo/Qwen3.8-27B-NVFP4-QAD-MTP-GGUF` | `NVFP4` / `f16` / `none` | `5.5722` | 191 -> **311** (+63%) | 20.7 -> **42.9** (+107%) | `689 / 62` |
| `NV130 2x` | `waseigo/Qwen3.8-27B-NVFP4-QAD-MTP-GGUF` | `NVFP4` / `f16` / `draft-mtp` / `dflash2` | `5.5722` | - | 39.9 -> **61.5** (`dflash2` **51.1** code) | `689 / 62` |
| `NV130 2x` | `unsloth/Qwen4-35B-A3B-GGUF` | `UD-Q6_K_XL` / `f16` / `none` | `2.7267`^ | 959 -> **1037** (`pp512`, +8%) | 66.0 -> **78.2** (+18% vs `22_2a3f323`) | `5400 / 280` |
| `NV130 2x` | `unsloth/Qwen4-35B-A3B-GGUF` | `UD-Q4_K_M` / `f16` / `none` / `mtp2` | `3.6806`^ | 1078 -> **1158** (`pp512`, +7%) | 66.4 -> **78.1** (`mtp2` **80.3**) | `5400 / 280` |
| `NV130 2x` | `unsloth/Qwen3.6-35B-A3B-MTP-GGUF` | `UD-Q4_K_XL` / `f16` / `none` | `7.1151`* | 886 -> **1337** (+51%) | 62.4 -> **90.8** (+46%) | `5400 / 280` |
| `NV130 2x` | `unsloth/Qwen3.6-35B-A3B-MTP-GGUF` | `UD-Q4_K_XL` / `f16` / `draft-mtp` | `7.1151`* | - | 88.0 -> **136.6** (+55%) | `5400 / 280` |
| `NV130 1x` | `unsloth/Qwen3.5-4B-GGUF` | `Q4_0` / `f16` / `none` | `8.3116` | 1002 -> **1007** (+0.4%) | 67.2 -> **104.3** (+55%) | `2235 / 228` |
| `NV134 1x` | `unsloth/Qwen3.5-4B-GGUF` | `Q4_0` / `f16` / `none` | `8.3116` | 1216 -> **1213** (0%) | 58.4 -> **63.0** (+7.9%) | `1693 / 92` |
| `NV168 1x` | `unsloth/Qwen3.5-4B-GGUF` | `Q4_0` / `f16` / `none` | `11.1827`*** | 244 -> **996** (+308%) | 51.6 -> **53.5** (+3.7%) | `1240 / 70` |

*\* 16 chunks `wikitext-2`; unstarred = 32 chunks; `^` N=1 `-b 1 -ub 1` PPL check; `***` `NV168` `2B Q4_0` PPL.*

---

## Detailed Benchmarks (Click to Expand)

<details>
<summary><b>NV130 - 2x Tesla P100-PCIE-16GB (sm_60, PCIe Gen3 x8 P2P 6.06 GB/s) (9 models, 24 configs)</b></summary>

<details>
<summary><code>waseigo/Qwen3.8-27B-NVFP4-QAD-MTP-GGUF</code> (2 configs)</summary>

| Quant / Split | KV | Drafter | PPL (<) | pp32 (up -> pushin-P) | pp1k (up -> pushin-P) | tg128 (up -> pushin-P) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: |
| `NVFP4 / tensor` | `f16` | `none` | `5.5722` | 70.7 -> **189.9** (+169%) | 190.9 -> **311.2** (+63%) | 20.7 -> **42.9** (+107.2%) |
| `NVFP4 / layer` | `f16` | `none` | `5.5632` | 46.9 -> **126.9** (+171%) | 149.1 -> **192.0** (+29%) | 13.3 -> **27.3** (+105.3%) |

</details>

<details>
<summary><code>unsloth/Qwen4-35B-A3B-GGUF</code> (3 configs, vs <code>22_2a3f323</code>)</summary>

| Quant / Split | KV | Drafter | PPL (<) | pp512 (`22_2a3f323` -> `23_05b130e`) | tg128 (`22_2a3f323` -> `23_05b130e`) |
| :--- | :---: | :---: | ---: | ---: | ---: |
| `UD-Q6_K_XL / tensor` | `f16` | `none` | `2.7267`^ | 959.8 -> **1037.5** (+8.1%) | 66.0 -> **78.15** (+18.4%) |
| `UD-Q4_K_M / tensor` | `f16` | `none` | `3.6806`^ | 1078.3 -> **1157.9** (+7.4%) | 66.4 -> **78.12** (+17.6%) |
| `UD-Q4_K_M / NV134 + CPU` | `f16` | `none` | `-` | **42.0** (`-ot exps=CPU`, 8 GB VRAM) | **28.88** (concurrent w/ `2x NV130`) |

</details>

<details>
<summary><code>unsloth/Qwen3.8-27B-GGUF</code> (9 configs)</summary>

| Quant / Split | KV | Drafter | PPL (<) | pp32 (up -> pushin-P) | pp1k (up -> pushin-P) | tg128 (up -> pushin-P) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: |
| `Q4_0 / tensor` | `f16` | `none` | `5.7301` | 62.1 -> **198.6** (+220%) | 210.4 -> **245.7** (+17%) | 23.6 -> **40.0** (+69.9%) |
| `Q4_0 / layer` | `f16` | `none` | `5.7301` | 39.9 -> **119.5** (+200%) | 173.8 -> **174.9** (+1%) | 15.6 -> **25.7** (+65.4%) |
| `UD-Q4_K_XL / tensor` | `f16` | `none` | `5.6098` | 60.2 -> **110.0** (+83%) | 212.0 -> **241.4** (+14%) | 20.1 -> **28.9** (+43.9%) |
| `UD-Q4_K_XL / layer` | `f16` | `none` | `5.6098` | 38.6 -> **63.3** (+64%) | 170.1 -> **170.2** (+0%) | 12.7 -> **17.7** (+39.7%) |
| `UD-Q6_K / tensor` | `f16` | `none` | `5.6144` | 63.8 -> **132.4** (+108%) | 214.5 -> **247.5** (+15%) | 17.9 -> **25.9** (+44.3%) |
| `UD-Q6_K / layer` | `f16` | `none` | `5.6144` | 41.6 -> **63.3** (+52%) | 174.6 -> 174.0 (-0.3%) | 11.0 -> **16.0** (+45.4%) |
| `UD-Q5_K_M / tensor` | `f16` | `none` | `5.6267` | 61.7 -> **134.3** (+118%) | 202.8 -> **233.1** (+15%) | 18.8 -> **26.6** (+41.7%) |
| `UD-Q6_K_M / tensor` | `f16` | `none` | `-` | 65.0 -> **135.5** (+108%) | 216.7 -> **244.6** (+13%) | 17.8 -> **26.2** (+46.9%) |
| `UD-Q6_K_XL / tensor` | `f16` | `none` | `-` | 67.2 -> **151.7** (+126%) | 206.2 -> **241.9** (+17%) | 17.8 -> **26.7** (+50.2%) |

</details>

<details>
<summary><code>Jackrong/Qwopus3.8-27B-Coder-Flash-GGUF</code> (2 configs)</summary>

| Quant / Split | KV | Drafter | PPL (<) | pp32 (up -> pushin-P) | pp1k (up -> pushin-P) | tg128 (up -> pushin-P) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: |
| `Q4_K_M / tensor` | `f16` | `none` | `7.4133`* | 57.8 -> **161.5** (+180%) | 201.5 -> **243.1** (+21%) | 20.1 -> **29.1** (+45.2%) |
| `Q5_K_M / tensor` | `f16` | `none` | `-` | 60.2 -> **147.3** (+145%) | 207.5 -> **245.2** (+18%) | 18.7 -> **25.6** (+36.8%) |

</details>

<details>
<summary><code>Jackrong/Qwopus3.8-27B-Flash-V2-GGUF</code> (3 configs)</summary>

| Quant / Split | KV | Drafter | PPL (<) | pp32 (up -> pushin-P) | pp1k (up -> pushin-P) | tg128 (up -> pushin-P) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: |
| `Q4_K_M / tensor` | `f16` | `none` | `7.4151`* | 57.8 -> **161.5** (+180%) | 201.4 -> **242.5** (+20%) | 20.0 -> **29.1** (+45.1%) |
| `Q5_K_M / tensor` | `f16` | `none` | `-` | 60.2 -> **147.3** (+145%) | 207.0 -> **245.5** (+19%) | 18.6 -> **25.5** (+37.2%) |
| `Q6_K / tensor` | `f16` | `none` | `-` | 65.0 -> **123.7** (+90%) | 211.5 -> **250.5** (+18%) | 17.4 -> **26.0** (+49.4%) |

</details>

<details>
<summary><code>unsloth/Qwen3.6-35B-A3B-MTP-GGUF</code> (2 configs)</summary>

| Quant / Split | KV | Drafter | PPL (<) | pp32 (up -> pushin-P) | pp1k (up -> pushin-P) | tg128 (up -> pushin-P) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: |
| `UD-Q4_K_XL / tensor` | `f16` | `none` | `7.1151*` | 295.2 -> **431.3** (+46%) | 885.5 -> **1337.2** (+51%) | 62.4 -> **90.8** (+45.5%) |
| `UD-Q4_K_XL / layer` | `f16` | `none` | `7.1151*` | 224.2 -> **319.7** (+43%) | 805.8 -> **1080.0** (+34%) | 60.2 -> **77.3** (+28.5%) |

</details>

<details>
<summary><code>Jackrong/Qwopus3.6-35B-A3B-Coder-MTP-GGUF</code> (2 configs)</summary>

| Quant / Split | KV | Drafter | PPL (<) | pp32 (up -> pushin-P) | pp1k (up -> pushin-P) | tg128 (up -> pushin-P) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: |
| `Q4_K_M / tensor` | `f16` | `none` | `7.0467`* | 275.8 -> **429.1** (+56%) | 850.3 -> **1313.7** (+54%) | 61.2 -> **88.7** (+45.0%) |
| `Q5_K_M / tensor` | `f16` | `none` | `-` | 276.4 -> **403.6** (+46%) | 897.2 -> **1179.5** (+31%) | 59.4 -> **84.9** (+43.0%) |

</details>

<details>
<summary><code>ornith-ai/Ornith-1.5-35B-A3B-GGUF</code> (2 configs)</summary>

| Quant / Split | KV | Drafter | PPL (<) | pp32 (up -> pushin-P) | pp1k (up -> pushin-P) | tg128 (up -> pushin-P) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: |
| `Q4_K_M / tensor` | `f16` | `none` | `8.8973`* | 275.0 -> **427.8** (+56%) | 844.9 -> **1306.2** (+55%) | 61.1 -> **88.5** (+45.0%) |
| `Q5_K_M / tensor` | `f16` | `none` | `-` | 255.7 -> **403.9** (+58%) | 883.4 -> **1177.7** (+33%) | 58.5 -> **84.8** (+44.9%) |

</details>

<details>
<summary><code>unsloth/flint-v1.1-GGUF</code> (1 configs)</summary>

| Quant / Split | KV | Drafter | PPL (<) | pp32 (up -> pushin-P) | pp1k (up -> pushin-P) | tg128 (up -> pushin-P) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: |
| `UD-Q4_K_XL / layer` | `f16` | `none` | `93.4631`* | 198.2 -> **292.9** (+48%) | 768.6 -> **1002.1** (+30%) | 64.0 -> **79.5** (+24.2%) |

</details>

<details>
<summary><code>cleyesode/Qwen3.8-Flash-Next-GSQ-RCO-CODER-GGUF-MTP</code> (1 configs)</summary>

| Quant / Split | KV | Drafter | PPL (<) | pp32 (up -> pushin-P) | pp1k (up -> pushin-P) | tg128 (up -> pushin-P) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: |
| `Q4_K_M (-ngl 24) / layer` | `f16` | `none` | `-` | 19.4 -> **26.9** (+38%) | 156.9 -> **170.4** (+9%) | 14.7 -> **15.6** (+6.0%) |

</details>

</details>

<details>
<summary><b>NV130 - 1x Tesla P100-PCIE-16GB (sm_60, Read BW 595.6 GB/s) (7 models, 36 configs)</b></summary>

<details>
<summary><code>unsloth/Qwen3.5-0.8B-GGUF</code> (1 configs)</summary>

| Quant | KV | Drafter | PPL (<) | pp32 (up -> pushin-P) | pp1k (up -> pushin-P) | tg128 (up -> pushin-P) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: |
| `BF16` | `f16` | `none` | `20.6431`* | 541.8 -> **1522.8** (+181%) | 4549.4 -> **6354.1** (+40%) | 102.4 -> **183.5** (+79.2%) |

</details>

<details>
<summary><code>unsloth/Qwen3.5-2B-GGUF</code> (7 configs)</summary>

| Quant | KV | Drafter | PPL (<) | pp32 (up -> pushin-P) | pp1k (up -> pushin-P) | tg128 (up -> pushin-P) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: |
| `Q4_0` | `f16` | `none` | `11.1827` | 630.4 -> **1362.2** (+116%) | 2871.0 -> **2895.3** (+1%) | 119.7 -> **168.0** (+40.4%) |
| `Q4_K_M` | `f16` | `none` | `-` | 587.1 -> **1134.4** (+93%) | 2804.7 -> **2838.4** (+1%) | 107.7 -> **140.4** (+30.4%) |
| `Q5_K_M` | `f16` | `none` | `-` | 631.6 -> **1037.9** (+64%) | 2859.8 -> **2894.1** (+1%) | 103.5 -> **134.9** (+30.3%) |
| `Q6_K` | `f16` | `none` | `-` | 683.0 -> **1069.9** (+57%) | 2914.9 -> **2946.2** (+1%) | 99.8 -> **139.5** (+39.8%) |
| `Q8_0` | `f16` | `none` | `-` | 748.0 -> **1359.1** (+82%) | 2986.3 -> **3011.7** (+1%) | 113.0 -> **146.2** (+29.3%) |
| `IQ4_XS` | `f16` | `none` | `-` | 618.0 -> **683.3** (+11%) | 2832.6 -> **2873.4** (+1%) | 118.5 -> **158.5** (+33.8%) |
| `UD-IQ2_M` | `f16` | `none` | `-` | 516.7 -> **558.9** (+8%) | 2719.8 -> **2746.4** (+1%) | 109.1 -> **133.6** (+22.4%) |

</details>

<details>
<summary><code>unsloth/Qwen3.5-4B-GGUF</code> (11 configs)</summary>

| Quant | KV | Drafter | PPL (<) | pp32 (up -> pushin-P) | pp1k (up -> pushin-P) | tg128 (up -> pushin-P) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: |
| `Q4_0` | `f16` | `none` | `8.3116` | 226.9 -> **654.6** (+188%) | 1002.5 -> **1006.6** (+0%) | 67.2 -> **98.0** (+45.8%) |
| `Q4_K_M` | `f16` | `none` | `11.1298*` | 213.7 -> **550.9** (+158%) | 982.5 -> **986.7** (+0%) | 58.3 -> **78.2** (+34.0%) |
| `Q8_0` | `f16` | `none` | `-` | 266.2 -> **671.8** (+152%) | 1030.8 -> **1033.0** (+0%) | 56.6 -> **76.6** (+35.2%) |
| `BF16` | `f16` | `none` | `8.1519` | 166.8 -> **320.2** (+92%) | 785.1 -> **1080.4** (+38%) | 37.2 -> **53.3** (+43.2%) |
| `Q5_K_M` | `f16` | `none` | `-` | 228.1 -> **479.4** (+110%) | 999.9 -> **1004.3** (+0%) | 54.9 -> **71.4** (+30.1%) |
| `Q6_K` | `f16` | `none` | `-` | 244.6 -> **453.6** (+85%) | 1011.9 -> **1016.4** (+0%) | 52.1 -> **68.1** (+30.7%) |
| `IQ4_NL` | `f16` | `none` | `-` | 225.2 -> **239.1** (+6%) | 993.2 -> **994.9** (+0%) | 62.0 -> **87.6** (+41.2%) |
| `IQ4_XS` | `f16` | `none` | `-` | 223.5 -> **236.7** (+6%) | 989.1 -> **993.3** (+0%) | 61.5 -> **87.1** (+41.5%) |
| `UD-IQ3_XXS` | `f16` | `none` | `-` | 193.4 -> **197.2** (+2%) | 951.7 -> **955.9** (+0%) | 53.1 -> **69.2** (+30.4%) |
| `UD-IQ2_XXS` | `f16` | `none` | `-` | 189.8 -> **200.3** (+6%) | 947.4 -> **953.1** (+1%) | 55.8 -> **76.8** (+37.5%) |
| `UD-Q8_K_XL` | `f16` | `none` | `-` | 269.2 -> **533.5** (+98%) | 1033.0 -> **1040.5** (+1%) | 45.0 -> **68.0** (+51.2%) |

</details>

<details>
<summary><code>sensenova/SenseNova-Loop-9B-GGUF</code> (3 configs)</summary>

| Quant | KV | Drafter | PPL (<) | pp32 (up -> pushin-P) | pp1k (up -> pushin-P) | tg128 (up -> pushin-P) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: |
| `Q4_K_M` | `f16` | `none` | `18.2637`* | N/A -> **166.3** | N/A -> **348.3** | N/A -> **29.2** |
| `Q8_0` | `f16` | `none` | `-` | N/A -> **207.6** | N/A -> **373.2** | N/A -> **27.9** |
| `Q5_K_M` | `f16` | `none` | `-` | N/A -> **147.2** | N/A -> **351.8** | N/A -> **25.6** |

</details>

<details>
<summary><code>unsloth/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF</code> (6 configs)</summary>

| Quant | KV | Drafter | PPL (<) | pp32 (up -> pushin-P) | pp1k (up -> pushin-P) | tg128 (up -> pushin-P) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: |
| `UD-Q4_K_XL` | `f16` | `none` | `184.68`* | 317.3 -> **677.0** (+113%) | 1503.4 -> **1545.0** (+3%) | 47.2 -> **61.2** (+29.7%) |
| `BF16` | `f16` | `none` | `-` | 205.4 -> **431.8** (+110%) | 1203.7 -> **1667.3** (+39%) | 33.6 -> **45.7** (+36.0%) |
| `UD-Q5_K_XL` | `f16` | `none` | `-` | 341.4 -> **640.4** (+88%) | 1540.5 -> **1576.2** (+2%) | 45.1 -> **59.3** (+31.4%) |
| `UD-Q6_K_XL` | `f16` | `none` | `-` | 365.6 -> **821.7** (+125%) | 1564.0 -> **1599.8** (+2%) | 48.0 -> **63.2** (+31.6%) |
| `UD-Q8_K_XL` | `f16` | `none` | `-` | 367.4 -> **809.1** (+120%) | 1570.3 -> **1608.7** (+2%) | 47.1 -> **61.9** (+31.4%) |
| `UD-IQ2_M` | `f16` | `none` | `-` | 269.7 -> **288.3** (+7%) | 1446.6 -> **1483.2** (+3%) | 46.6 -> **58.8** (+26.3%) |

</details>

<details>
<summary><code>unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF</code> (7 configs)</summary>

| Quant | KV | Drafter | PPL (<) | pp32 (up -> pushin-P) | pp1k (up -> pushin-P) | tg128 (up -> pushin-P) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: |
| `Q3_K_M` | `f16` | `none` | `10.7708`* | 179.1 -> **272.4** (+52%) | 518.1 -> **684.1** (+32%) | 73.3 -> **84.7** (+15.5%) |
| `Q2_K` | `f16` | `none` | `-` | 186.3 -> **268.3** (+44%) | 537.2 -> **621.0** (+16%) | 69.7 -> **82.2** (+17.9%) |
| `Q3_K_S` | `f16` | `none` | `-` | 184.4 -> **261.3** (+42%) | 521.6 -> **619.5** (+19%) | 68.0 -> **74.9** (+10.1%) |
| `UD-IQ3_XXS` | `f16` | `none` | `-` | 183.5 -> **258.3** (+41%) | 544.3 -> **672.4** (+24%) | 60.1 -> **74.6** (+24.2%) |
| `UD-IQ2_XXS` | `f16` | `none` | `-` | 189.1 -> **268.6** (+42%) | 548.8 -> **672.7** (+23%) | 61.4 -> **79.4** (+29.3%) |
| `UD-IQ1_M` | `f16` | `none` | `-` | 148.7 -> **173.7** (+17%) | 475.4 -> **527.8** (+11%) | 63.9 -> **79.3** (+24.1%) |
| `UD-TQ1_0` | `f16` | `none` | `-` | 193.2 -> **268.7** (+39%) | 553.8 -> **667.4** (+21%) | 67.7 -> **81.3** (+20.1%) |

</details>

<details>
<summary><code>unsloth/Qwen3.8-27B-GGUF</code> (1 configs)</summary>

| Quant | KV | Drafter | PPL (<) | pp32 (up -> pushin-P) | pp1k (up -> pushin-P) | tg128 (up -> pushin-P) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: |
| `Q4_0` | `f16` | `none` | `5.7301` | 39.7 -> **116.8** (+194%) | 145.4 -> 144.3 (-0.7%) | 14.8 -> **23.7** (+60.6%) |

</details>

</details>

<details>
<summary><b>NV134 - 1x NVIDIA P104-100 8GB (sm_61, PCIe Gen1 x4 PCH, Read BW 298.7 GB/s) (5 models, 24 configs)</b></summary>

<details>
<summary><code>unsloth/Qwen3.5-0.8B-GGUF</code> (1 configs)</summary>

| Quant | KV | Drafter | PPL (<) | pp32 (up -> pushin-P) | pp1k (up -> pushin-P) | tg128 (up -> pushin-P) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: |
| `BF16` | `f16` | `none` | `20.6431`* | 720.7 -> **1039.6** (+44%) | 3307.1 -> **3307.5** (+0%) | 72.7 -> 72.5 (-0.3%) |

</details>

<details>
<summary><code>unsloth/Qwen3.5-2B-GGUF</code> (7 configs)</summary>

| Quant | KV | Drafter | PPL (<) | pp32 (up -> pushin-P) | pp1k (up -> pushin-P) | tg128 (up -> pushin-P) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: |
| `Q4_0` | `f16` | `none` | `11.1827` | 1316.2 -> 1288.3 (-2.1%) | 2957.2 -> 2947.1 (-0.3%) | 106.7 -> **109.4** (+2.5%) |
| `Q8_0` | `f16` | `none` | `-` | 1342.2 -> 1339.7 (-0.2%) | 2933.4 -> **2951.3** (+1%) | 82.7 -> **86.1** (+4.1%) |
| `Q4_K_M` | `f16` | `none` | `-` | 1210.2 -> 1186.3 (-2.0%) | 2402.1 -> 2388.1 (-0.6%) | 96.9 -> **97.4** (+0.5%) |
| `Q5_K_M` | `f16` | `none` | `-` | 1157.5 -> 1146.6 (-0.9%) | 2286.2 -> **2288.1** (+0%) | 91.8 -> **93.0** (+1.4%) |
| `Q6_K` | `f16` | `none` | `-` | 1185.0 -> **1185.9** (+0%) | 2284.3 -> 2278.6 (-0.3%) | 87.8 -> **92.3** (+5.2%) |
| `IQ4_XS` | `f16` | `none` | `-` | 1328.0 -> **1352.8** (+2%) | 2890.4 -> 2878.3 (-0.4%) | 105.4 -> 105.3 (-0.2%) |
| `UD-IQ2_M` | `f16` | `none` | `-` | 1213.4 -> 1190.6 (-1.9%) | 2433.8 -> **2435.0** (+0%) | 95.7 -> **95.9** (+0.2%) |

</details>

<details>
<summary><code>unsloth/Qwen3.5-4B-GGUF</code> (9 configs)</summary>

| Quant | KV | Drafter | PPL (<) | pp32 (up -> pushin-P) | pp1k (up -> pushin-P) | tg128 (up -> pushin-P) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: |
| `Q4_0` | `f16` | `none` | `8.3116` | 634.8 -> 628.9 (-0.9%) | 1216.0 -> 1212.7 (-0.3%) | 58.4 -> **60.4** (+3.4%) |
| `Q4_K_M` | `f16` | `none` | `11.1298*` | 578.2 -> **578.7** (+0%) | 966.7 -> **967.5** (+0%) | 50.6 -> **51.0** (+0.7%) |
| `Q8_0` | `f16` | `none` | `-` | 642.6 -> **648.1** (+1%) | 1207.0 -> **1207.5** (+0%) | 42.0 -> **44.5** (+6.0%) |
| `Q5_K_M` | `f16` | `none` | `-` | 549.2 -> **555.1** (+1%) | 925.6 -> 924.5 (-0.1%) | 47.2 -> **47.6** (+0.8%) |
| `Q6_K` | `f16` | `none` | `-` | 565.1 -> **565.8** (+0%) | 920.9 -> **922.0** (+0%) | 44.0 -> **44.9** (+2.0%) |
| `IQ4_NL` | `f16` | `none` | `-` | 658.8 -> **662.1** (+1%) | 1189.0 -> 1185.8 (-0.3%) | 57.6 -> **57.6** (+0.0%) |
| `IQ4_XS` | `f16` | `none` | `-` | 651.4 -> **652.6** (+0%) | 1178.8 -> **1182.0** (+0%) | 55.6 -> 55.4 (-0.4%) |
| `UD-IQ3_XXS` | `f16` | `none` | `-` | 616.6 -> 612.0 (-0.7%) | 1125.0 -> 1123.5 (-0.1%) | 43.8 -> **44.7** (+1.9%) |
| `UD-Q8_K_XL` | `f16` | `none` | `-` | 406.9 -> **407.1** (+0%) | 961.2 -> **962.0** (+0%) | 32.6 -> **33.6** (+3.1%) |

</details>

<details>
<summary><code>sensenova/SenseNova-Loop-9B-GGUF</code> (2 configs)</summary>

| Quant | KV | Drafter | PPL (<) | pp32 (up -> pushin-P) | pp1k (up -> pushin-P) | tg128 (up -> pushin-P) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: |
| `Q4_K_M` | `f16` | `none` | `18.2637`* | N/A -> **188.6** | N/A -> **301.0** | N/A -> **18.5** |
| `Q5_K_M` | `f16` | `none` | `-` | N/A -> **175.7** | N/A -> **284.8** | N/A -> **16.7** |

</details>

<details>
<summary><code>unsloth/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF</code> (5 configs)</summary>

| Quant | KV | Drafter | PPL (<) | pp32 (up -> pushin-P) | pp1k (up -> pushin-P) | tg128 (up -> pushin-P) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: |
| `UD-Q4_K_XL` | `f16` | `none` | `184.68`* | 623.9 -> **628.0** (+1%) | 1266.7 -> **1269.3** (+0%) | 41.5 -> **42.1** (+1.3%) |
| `UD-Q6_K_XL` | `f16` | `none` | `-` | 690.1 -> **699.4** (+1%) | 1550.0 -> 1549.2 (-0.1%) | 36.7 -> **38.6** (+5.2%) |
| `UD-Q5_K_XL` | `f16` | `none` | `-` | 636.3 -> **644.1** (+1%) | 1264.9 -> **1266.5** (+0%) | 38.8 -> **39.8** (+2.4%) |
| `UD-Q8_K_XL` | `f16` | `none` | `-` | 693.9 -> **703.8** (+1%) | 1573.8 -> 1573.1 (-0.0%) | 35.6 -> **37.6** (+5.7%) |
| `UD-IQ2_M` | `f16` | `none` | `-` | 707.0 -> 700.8 (-0.9%) | 1522.3 -> 1519.0 (-0.2%) | 39.4 -> 39.4 (-0.1%) |

</details>

</details>

<details>
<summary><b>NV168 - 1x GTX 1650 SUPER 4GB (sm_75, PCIe Gen3 x4 PCH, Read BW 180.5 GB/s) (4 models, 18 configs)</b></summary>

<details>
<summary><code>unsloth/Qwen3.5-0.8B-GGUF</code> (1 configs)</summary>

| Quant | KV | Drafter | PPL (<) | pp32 (up -> pushin-P) | pp1k (up -> pushin-P) | tg128 (up -> pushin-P) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: |
| `BF16` | `f16` | `none` | `20.6431`* | 545.9 -> **911.4** (+67%) | 1844.1 -> **3661.0** (+99%) | 78.5 -> **78.7** (+0.3%) |

</details>

<details>
<summary><code>unsloth/Qwen3.5-2B-GGUF</code> (7 configs)</summary>

| Quant | KV | Drafter | PPL (<) | pp32 (up -> pushin-P) | pp1k (up -> pushin-P) | tg128 (up -> pushin-P) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: |
| `Q4_0` | `f16` | `none` | `11.1827` | 521.3 -> **1297.4** (+149%) | 623.9 -> **2404.0** (+285%) | 109.0 -> **111.5** (+2.2%) |
| `Q4_K_M` | `f16` | `none` | `-` | 528.5 -> **1189.2** (+125%) | 626.4 -> **1970.0** (+215%) | 105.3 -> **106.3** (+1.0%) |
| `Q8_0` | `f16` | `none` | `-` | 489.1 -> **1078.4** (+120%) | 619.5 -> **2020.4** (+226%) | 74.4 -> **75.2** (+1.0%) |
| `Q5_K_M` | `f16` | `none` | `-` | 508.3 -> **1087.8** (+114%) | 629.2 -> **1869.2** (+197%) | 96.4 -> **98.0** (+1.7%) |
| `Q6_K` | `f16` | `none` | `-` | 524.1 -> **1106.6** (+111%) | 636.5 -> **1894.8** (+198%) | 89.8 -> **91.6** (+2.0%) |
| `IQ4_XS` | `f16` | `none` | `-` | 528.0 -> **1177.8** (+123%) | 620.6 -> **2082.6** (+236%) | 105.3 -> **106.2** (+0.9%) |
| `UD-IQ2_M` | `f16` | `none` | `-` | 502.7 -> **1008.9** (+101%) | 623.1 -> **1775.8** (+185%) | 89.0 -> **90.1** (+1.2%) |

</details>

<details>
<summary><code>unsloth/Qwen3.5-4B-GGUF</code> (7 configs)</summary>

| Quant | KV | Drafter | PPL (<) | pp32 (up -> pushin-P) | pp1k (up -> pushin-P) | tg128 (up -> pushin-P) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: |
| `Q4_0` | `f16` | `none` | `8.3116` | 217.0 -> **586.3** (+170%) | 244.4 -> **995.7** (+307%) | 51.6 -> **52.5** (+1.7%) |
| `Q4_K_M` | `f16` | `none` | `11.1298*` | 218.4 -> **538.6** (+147%) | 248.6 -> **802.8** (+223%) | 52.2 -> **52.6** (+0.8%) |
| `Q6_K` | `f16` | `none` | `-` | 214.8 -> **486.3** (+126%) | OOM | OOM |
| `IQ4_NL` | `f16` | `none` | `-` | 216.5 -> **520.7** (+141%) | 245.4 -> **847.2** (+245%) | 50.7 -> **51.0** (+0.6%) |
| `IQ4_XS` | `f16` | `none` | `-` | 220.1 -> **521.0** (+137%) | 248.1 -> **863.1** (+248%) | 54.6 -> **54.9** (+0.5%) |
| `UD-IQ3_XXS` | `f16` | `none` | `-` | 205.6 -> **469.4** (+128%) | 241.7 -> **792.2** (+228%) | 44.3 -> 43.0 (-3.0%) |
| `UD-IQ2_XXS` | `f16` | `none` | `-` | 211.0 -> **476.6** (+126%) | 241.2 -> **793.9** (+229%) | 49.3 -> **49.5** (+0.5%) |

</details>

<details>
<summary><code>unsloth/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF</code> (3 configs)</summary>

| Quant | KV | Drafter | PPL (<) | pp32 (up -> pushin-P) | pp1k (up -> pushin-P) | tg128 (up -> pushin-P) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: |
| `UD-IQ3_XXS` | `f16` | `none` | `-` | 287.9 -> **548.3** (+90%) | 359.2 -> **1102.0** (+207%) | 34.0 -> **34.6** (+1.8%) |
| `UD-IQ2_M` | `f16` | `none` | `-` | 294.4 -> **584.6** (+99%) | 360.9 -> **1213.0** (+236%) | 37.5 -> **38.3** (+2.1%) |
| `UD-Q2_K_XL` | `f16` | `none` | `-` | 288.0 -> **553.6** (+92%) | 358.7 -> **1105.2** (+208%) | 34.8 -> **35.4** (+1.7%) |

</details>

</details>


<details>
<summary><b>Drafter Benchmarks (`2x NV130`, `--spec-type draft-mtp`, `KV = f16`)</b></summary>

| Model (`2x NV130 tensor`) | Quant | KV | Drafter = `none` | Drafter = `draft-mtp` | Speedup |
| :--- | :--- | :---: | ---: | ---: | ---: |
| `waseigo/Qwen3.8-27B-NVFP4-QAD-MTP-GGUF` | `NVFP4` | `f16` | 39.9 t/s | **61.5 t/s** (`draft-mtp`, chat) | **+54.1%** |
| `waseigo/Qwen3.8-27B-NVFP4-QAD-MTP-GGUF` | `NVFP4` | `f16` / `fp8` | 42.5 t/s (code) | **49.6-51.1 t/s** (`draft-dflash2 Q8_0 n_max=3`) | **+16.8..+20.2%** |
| `unsloth/Qwen4-35B-A3B-GGUF` | `UD-Q4_K_M` | `f16` | 74.5 t/s (code) | **80.3 t/s** (`draft-mtp n_max=2`) | **+7.8%** |
| `unsloth/Qwen4-35B-A3B-GGUF` | `UD-Q6_K_XL` | `f16` | 75.3 t/s (code) | **78.3 t/s** (`draft-mtp n_max=2`) | **+4.0%** |
| `unsloth/Qwen3.6-35B-A3B-MTP-GGUF` | `UD-Q4_K_XL` | `f16` | 88.0 t/s | **136.6 t/s** | **+55.2%** |
| `Jackrong/Qwopus3.6-35B-A3B-Coder-MTP-GGUF` | `Q4_K_M` | `f16` | 86.4 t/s | **119.3 t/s** | **+38.1%** |
| `Jackrong/Qwopus3.8-27B-Flash-V2-GGUF` | `Q4_K_M` | `f16` | 29.4 t/s | **42.4 t/s** | **+44.2%** |
| `Jackrong/Qwopus3.8-27B-Coder-Flash-GGUF` | `Q4_K_M` | `f16` | 29.3 t/s | **39.3 t/s** | **+34.1%** |

</details>

<details>
<summary><b>Long-Context & KV Cache Matrix (`NV130`: `f16` vs `q8_0` vs `f8_e4m3` vs `q4_0`, 4k/16k + `PPL (<)`)</b></summary>

`f8_e4m3` KV cuts VRAM in half vs `f16`, matches `f16` `PPL (<)`, and beats both `q8_0` and `q4_0` by `+13..15%` at `16k`.

| Model (`NV130`) | KV | PPL (<) (16 ch) | pp4k (up -> pushin-P) | tg@4k (up -> pushin-P) | tg@16k (up -> pushin-P) |
| :--- | :---: | ---: | ---: | ---: | ---: |
| `waseigo/Qwen3.8-27B-NVFP4-QAD-MTP-GGUF` (`2x`) | `f16` | `7.3219` | 187 -> **301** (+61%) | 20.7 -> **39.4** (+90%) | 20.0 -> **38.3** (+92%) |
| `waseigo/Qwen3.8-27B-NVFP4-QAD-MTP-GGUF` (`2x`) | `q8_0` | `7.3212` | 184 -> **298** (+62%) | 20.1 -> **37.7** (+88%) | 18.9 -> **33.9** (+79%) |
| `waseigo/Qwen3.8-27B-NVFP4-QAD-MTP-GGUF` (`2x`) | **`f8_e4m3`** | **`7.3390`** | 184 -> **299** (+62%) | 20.3 -> **39.2** (+93%) | 19.2 -> **38.1** (+98%) |
| `waseigo/Qwen3.8-27B-NVFP4-QAD-MTP-GGUF` (`2x`) | `q4_0` | `7.3553` | 187 -> **301** (+60%) | 20.2 -> **37.8** (+87%) | 19.0 -> **33.8** (+78%) |
| `unsloth/Qwen3.6-35B-A3B-MTP-GGUF` (`2x`) | `f16` | `7.1151` | 873 -> **1311** (+50%) | 63.1 -> **88.9** (+41%) | 61.7 -> **86.3** (+40%) |
| `unsloth/Qwen3.6-35B-A3B-MTP-GGUF` (`2x`) | `q8_0` | `7.1283` | 873 -> **1312** (+50%) | 60.4 -> **84.2** (+39%) | 56.2 -> **76.6** (+36%) |
| `unsloth/Qwen3.6-35B-A3B-MTP-GGUF` (`2x`) | **`f8_e4m3`** | **`7.1172`** | 873 -> **1317** (+51%) | 61.5 -> **89.9** (+46%) | 58.3 -> **87.5** (+50%) |
| `unsloth/Qwen3.6-35B-A3B-MTP-GGUF` (`2x`) | `q4_0` | `7.1542` | 872 -> **1308** (+50%) | 59.5 -> **82.9** (+39%) | 55.7 -> **76.0** (+36%) |
| `unsloth/Qwen3.5-4B-GGUF` (`Q4_K_M`, `1x`) | `f16` | `11.1298` | 967 -> **969** (+0.2%) | 57.4 -> **76.3** (+33%) | 54.6 -> **71.8** (+32%) |
| `unsloth/Qwen3.5-4B-GGUF` (`Q4_K_M`, `1x`) | `q8_0` | `11.1161` | 934 -> **944** (+1.0%) | 54.7 -> **72.2** (+32%) | 49.5 -> **63.1** (+28%) |
| `unsloth/Qwen3.5-4B-GGUF` (`Q4_K_M`, `1x`) | **`f8_e4m3`** | **`11.1295`** | 933 -> **944** (+1.2%) | 53.9 -> **74.8** (+39%) | 48.0 -> **72.8** (+52%) |
| `unsloth/Qwen3.5-4B-GGUF` (`Q4_K_M`, `1x`) | `q4_0` | `11.1243` | 957 -> **960** (+0.3%) | 55.8 -> **72.8** (+30%) | 50.3 -> **64.0** (+27%) |

</details>

<details>
<summary><b>Commit Ledger (`bins/00_0bdfeab` .. `bins/23_05b130e`)</b></summary>

| Snapshot | Notes |
| :--- | :--- |
| `00_0bdfeab` | Original `llama.cpp b12886` (`db503b89fd11`, `2026-12-01`) baseline |
| `01_99860d1` | `sensenova_loop` architecture support |
| `02_1713c3d` | Merge upstream `llama.cpp b12926` |
| `03_92eb985` | `NV168` TU116 non-TC fix, `NV134` zero-`HMUL2` `Q8_0->F16`, `NV130` `no_dp4a` 2-acc |
| `04_12ca7c6` | `NV168` cuBLAS `PEDANTIC`, `BF16->F16/F32`, wire `no_fp8`/`no_fp4`/`no_bf16` |
| `05_cbac88c` | `NV130` GP100 `MMVQ` 4-row/`small_k` + Pascal `MMQ` `occ=3`/`stream_k` |
| `06_e431fa8` | `NV130` `nv130-fp4` `HFMA2` GEMV/MTP/prefill + `GROUP_M=8` |
| `07_ff920c6` | `NV130` `nv130-q-hfma2` subnormal `HFMA2` GEMM/MMID + `GROUP_M=8` |
| `08_085a90c` | `NV130` 2-GPU P2P `FP16` wire AllReduce (`2x P100`) |
| `09_01d2635` | `NV130`/`NV168` native `F8_E4M3` KV `HFMA2` FlashAttention + `-ctk/-ctv fp8/f8` |
| `10_21ca3e5` | `NV130`/`NV168` `64x` F8 `q_scale` PPL fix + `NV134` native `F8->FP32` TILE FA |
| `11_fb4d18d` | `NV130` fused `RMSNorm+Mul+NVFP4` activation pack |
| `12_1dcb5d6` | `NV130`/`NV168` native `HFMA2` `F8_E4M3` GEMV/GEMM + `NV168` `PEDANTIC` HGEMM |
| `13_8da26fb` | SASS-upgraded `no-dp4a`/`no-fp4`/`no-fp8`/`no-bf16` headers |
| `14_19149c4` | `NV130` lazy in-place GPU `super4` repack (`NVFP4`/`MXFP4`, 0% VRAM) |
| `15_0451395` | `NV130`/`NV134`/`NV168` lazy in-place GPU `super4` repack (`Q4_0`/`Q8_0`/`Q6_K`, 0% VRAM) |
| `16_a080a31` | `NV130` `q-hfma2` `N=9..128` crossover + `FP8` `scale_fold` fix |
| `17_089ae42` | `NV130` `fp4_pair` fusion + `add_alloc_deps` / `ggml_backend_meta_graph_optimize` |
| `18_acf1657` | `NV130`/`NV168` load-time inplace `BF16->F16` weight conversion (`NV134` untouched) |
| `19_1ebb99a` | `NV130` `F16 mr4` GEMV (`+39.8%` TG on `BF16->F16`) + `Qwen3.5` `graph_mtp kv_only` prefill |
| `20_9ce3557` | Merge original `llama.cpp` `upstream/master` (`59b716523`, `2026-12-04`) + full 3-chip sweep |
| `21_4bedce0` | `Qwen4` `f8_e4m3` KV + QSA scale wiring + 2-slot LRU `q8_1_cache` + `hc_post` fusion |
| `22_2a3f323` | `NV130` 3:1 `no_dp4a_gemm` in all MMQ quants + `xmad_s16` GEMM |
| `23_05b130e` | `NV130` Norm/Act/HC/shexp/GDN fusions, `q8_1_cache` AllReduce survival, `Q6_K` `N=1` `HFMA2` GEMV+GLU, `K=512` `super_q6_K_x4`, 16B `fattn-tile`, flat `im2col`, `DFlash2`/`DSpark` `-sm tensor` fix (`+18.4%` Qwen4 Q6, `+17.6%` Qwen4 Q4, `+6%` 27B raw, `51 t/s` 27B `DFlash2`) |

</details>
