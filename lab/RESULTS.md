# el-diablo Benchmark Results (`pushin-P`)

## Test Environment
- **Upstream Base**: `llama.cpp b12886` (`db503b89fd11` / `1f1e6cb26`, `2026-12-01`)
- **OS / CUDA**: `Ubuntu 24.04.5 LTS (Linux 7.0.0-44-generic)`, `Driver 580.178.04`, `CUDA 12.9`
- **Host**: `EVGA Z690 CLASSIFIED`, `Intel Core i9-14900K` (8 P-cores `0-7` @ `5.5 GHz`), `64 GB DDR5`
- **Metrics**: `PPL (v)` = lower is better (`wikitext-2`, `--chunks 32`); `pp/tg` = `tok/s` (higher is better); `Max PP / Max TG` = practical roofline from **measured Read-Only VRAM BW** and exact active GGUF tensor bytes/FLOPs.

## Hardware & Measured Bandwidth
| Chip | GPU | Arch | TDP | PCIe Bus | Spec BW | Read BW | R+W Copy BW | FP64 | FP32 | FP16 | INT8 (dp4a) |
| :--- | :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `NV130` | Tesla P100-PCIE-16GB | `sm_60` | 150 W | Gen3 x8 CPU Root (P2P 6.06 GB/s) | 732 GB/s | 595.57 GB/s | 521.03 GB/s | 4.76 TF | 9.52 TF | 19.04 TF | none (no dp4a) |
| `NV134` | NVIDIA P104-100 8GB | `sm_61` | 150 W | Gen1 x4 PCH | 320 GB/s | 298.70 GB/s | 287.23 GB/s | 0.23 TF | 7.34 TF | 0.11 TF (1:64) | 29.35 TOPS |
| `NV168` | GeForce GTX 1650 SUPER 4GB | `sm_75` | 75 W | Gen3 x4 PCH | 192 GB/s | 180.47 GB/s | 164.71 GB/s | 0.17 TF | 5.38 TF | 10.75 TF | 21.50 TOPS |

## Commits (`bins/`)
| Snapshot | Notes |
| :--- | :--- |
| `00_0bdfeab` | Upstream `llama.cpp b12886` (`db503b89fd11` / `1f1e6cb26`, `2026-12-01`) built for `sm_60;61;75` |
| `01_99860d1` | `SenseNova-Loop-9B` + `MTP` / `DFlash2` support |

## CLI Commands
- **1x GPU (`llama-bench`)**: `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<id> taskset -c 0-7 llama-bench -m <model> -p 32,256,1024,2048,4096 -n 64,128 -r 3 -fa on -ngl 99 -t 8 -o json`
- **2x Tesla P100 (`llama-bench`)**: `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 GGML_CUDA_P2P=1 taskset -c 0-7 llama-bench -m <model> -p 32,256,1024,2048,4096 -n 64,128 -r 3 -fa on -ngl 99 -t 8 -sm tensor|layer -o json`
- **Perplexity (`llama-perplexity`)**: `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<id> taskset -c 0-7 llama-perplexity -m <model> -f wiki.test.raw -c 512 -b 512 --chunks 32 -fa on -ngl 99 -t 8`


<br>

---

# NV130 - Tesla P100-PCIE-16GB (GP100, sm_60 | PCIe Gen3 x8, CPU Root P2P)

<details>
<summary><b>Show Benchmarks (7 models)</b></summary>

## waseigo/Qwen3.8-27B-NVFP4-QAD-MTP (2x Tesla P100, Gen3 x8 CPU P2P)

| Quant / Mode | Ver | PPL (v) | Max PP | pp32 | pp256 | pp1k | pp2k | pp4k | Max TG | tg64 | tg128 | vs b12886 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| NVFP4-QAD (tensor) | `00_0bdfeab` | 5.5659 | 689 | 74.4 | 193.2 | 193.4 | 191.9 | 188.9 | 62 | 21.6 | 21.9 | base |
| NVFP4-QAD (layer) | `00_0bdfeab` | 5.5632 | 345 | 46.1 | 109.6 | 147.1 | 170.2 | 183.0 | 31 | 13.2 | 13.2 | base |

<details><summary>Patch History (per quant)</summary>

#### NVFP4-QAD (tensor)

| Ver | Notes | PPL (v) | pp32 | pp256 | pp1k | pp2k | pp4k | tg64 | tg128 | vs b12886 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `00_0bdfeab` | Baseline `b12886` | 5.5659 | 74.4 | 193.2 | 193.4 | 191.9 | 188.9 | 21.6 | 21.9 | base |

#### NVFP4-QAD (layer)

| Ver | Notes | PPL (v) | pp32 | pp256 | pp1k | pp2k | pp4k | tg64 | tg128 | vs b12886 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `00_0bdfeab` | Baseline `b12886` | 5.5632 | 46.1 | 109.6 | 147.1 | 170.2 | 183.0 | 13.2 | 13.2 | base |

</details>

## unsloth/Qwen3.8-27B (2x Tesla P100, Gen3 x8 CPU P2P)

| Quant / Mode | Ver | PPL (v) | Max PP | pp32 | pp256 | pp1k | pp2k | pp4k | Max TG | tg64 | tg128 | vs b12886 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| UD-Q6_K (tensor) | `00_0bdfeab` | 5.6144 | 688 | 66.8 | 260.1 | 216.6 | 218.4 | 206.4 | 54 | 18.5 | 18.7 | base |
| UD-Q5_K_M (tensor) | `00_0bdfeab` | 5.6267 | 689 | 64.5 | 253.8 | 205.0 | 206.6 | 214.4 | 60 | 19.2 | 19.4 | base |
| UD-Q4_K_XL (tensor) | `00_0bdfeab` | 5.6098 | 690 | 62.9 | 249.6 | 213.8 | 212.9 | 206.2 | 67 | 20.6 | 20.8 | base |
| Q4_0 (tensor) | `00_0bdfeab` | 5.7301 | 691 | 64.9 | 254.0 | 212.2 | 215.9 | 209.4 | 74 | 24.2 | 24.8 | base |

<details><summary>Patch History (per quant)</summary>

#### UD-Q6_K (tensor)

| Ver | Notes | PPL (v) | pp32 | pp256 | pp1k | pp2k | pp4k | tg64 | tg128 | vs b12886 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `00_0bdfeab` | Baseline `b12886` | 5.6144 | 66.8 | 260.1 | 216.6 | 218.4 | 206.4 | 18.5 | 18.7 | base |

#### UD-Q5_K_M (tensor)

| Ver | Notes | PPL (v) | pp32 | pp256 | pp1k | pp2k | pp4k | tg64 | tg128 | vs b12886 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `00_0bdfeab` | Baseline `b12886` | 5.6267 | 64.5 | 253.8 | 205.0 | 206.6 | 214.4 | 19.2 | 19.4 | base |

#### UD-Q4_K_XL (tensor)

| Ver | Notes | PPL (v) | pp32 | pp256 | pp1k | pp2k | pp4k | tg64 | tg128 | vs b12886 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `00_0bdfeab` | Baseline `b12886` | 5.6098 | 62.9 | 249.6 | 213.8 | 212.9 | 206.2 | 20.6 | 20.8 | base |

#### Q4_0 (tensor)

| Ver | Notes | PPL (v) | pp32 | pp256 | pp1k | pp2k | pp4k | tg64 | tg128 | vs b12886 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `00_0bdfeab` | Baseline `b12886` | 5.7301 | 64.9 | 254.0 | 212.2 | 215.9 | 209.4 | 24.2 | 24.8 | base |

</details>

## sensenova/SenseNova-Loop-9B (1x Tesla P100, Gen3 x8 CPU)

| Quant / Mode | Ver | PPL (v) | Max PP | pp32 | pp256 | pp1k | pp2k | pp4k | Max TG | tg64 | tg128 | vs b12886 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Q8_0 | `01_99860d1` | 13.3623 | 1018 | 103.6 | 312.3 | 374.0 | 369.8 | 362.8 | 61 | 19.2 | 19.1 | base |
| Q5_K_M | `01_99860d1` | 13.2244 | 1023 | 83.9 | 282.6 | 353.1 | 348.9 | 340.5 | 89 | 19.1 | 19.1 | base |
| Q4_K_M | `01_99860d1` | 13.4442 | 1025 | 78.0 | 274.4 | 342.8 | 340.3 | 335.6 | 103 | 20.5 | 20.5 | base |

<details><summary>Patch History (per quant)</summary>

#### Q8_0

| Ver | Notes | PPL (v) | pp32 | pp256 | pp1k | pp2k | pp4k | tg64 | tg128 | vs b12886 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `01_99860d1` | Baseline `b12886` | 13.3623 | 103.6 | 312.3 | 374.0 | 369.8 | 362.8 | 19.2 | 19.1 | base |

#### Q5_K_M

| Ver | Notes | PPL (v) | pp32 | pp256 | pp1k | pp2k | pp4k | tg64 | tg128 | vs b12886 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `01_99860d1` | Baseline `b12886` | 13.2244 | 83.9 | 282.6 | 353.1 | 348.9 | 340.5 | 19.1 | 19.1 | base |

#### Q4_K_M

| Ver | Notes | PPL (v) | pp32 | pp256 | pp1k | pp2k | pp4k | tg64 | tg128 | vs b12886 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `01_99860d1` | Baseline `b12886` | 13.4442 | 78.0 | 274.4 | 342.8 | 340.3 | 335.6 | 20.5 | 20.5 | base |

</details>

## unsloth/NVIDIA-Nemotron-3.5-Bolt-E4B (1x Tesla P100, Gen3 x8 CPU)

| Quant / Mode | Ver | PPL (v) | Max PP | pp32 | pp256 | pp1k | pp2k | pp4k | Max TG | tg64 | tg128 | vs b12886 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| BF16 | `00_0bdfeab` | 97.7943 | 2308 | 205.3 | 980.1 | 1210.7 | 1215.5 | 1190.2 | 74 | 33.6 | 33.5 | base |
| UD-Q8_K_XL | `00_0bdfeab` | 97.5924 | 2340 | 367.7 | 1446.3 | 1557.7 | 1551.9 | 1511.9 | 137 | 46.8 | 46.9 | base |
| UD-Q4_K_XL | `00_0bdfeab` | 100.1107 | 2355 | 317.2 | 1341.9 | 1501.8 | 1499.0 | 1451.9 | 222 | 46.7 | 46.8 | base |
| UD-IQ2_M | `00_0bdfeab` | 58.3181 | 2363 | 269.8 | 1242.8 | 1434.1 | 1430.6 | 1390.6 | 318 | 46.5 | 46.6 | base |

<details><summary>Patch History (per quant)</summary>

#### BF16

| Ver | Notes | PPL (v) | pp32 | pp256 | pp1k | pp2k | pp4k | tg64 | tg128 | vs b12886 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `00_0bdfeab` | Baseline `b12886` | 97.7943 | 205.3 | 980.1 | 1210.7 | 1215.5 | 1190.2 | 33.6 | 33.5 | base |

#### UD-Q8_K_XL

| Ver | Notes | PPL (v) | pp32 | pp256 | pp1k | pp2k | pp4k | tg64 | tg128 | vs b12886 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `00_0bdfeab` | Baseline `b12886` | 97.5924 | 367.7 | 1446.3 | 1557.7 | 1551.9 | 1511.9 | 46.8 | 46.9 | base |

#### UD-Q4_K_XL

| Ver | Notes | PPL (v) | pp32 | pp256 | pp1k | pp2k | pp4k | tg64 | tg128 | vs b12886 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `00_0bdfeab` | Baseline `b12886` | 100.1107 | 317.2 | 1341.9 | 1501.8 | 1499.0 | 1451.9 | 46.7 | 46.8 | base |

#### UD-IQ2_M

| Ver | Notes | PPL (v) | pp32 | pp256 | pp1k | pp2k | pp4k | tg64 | tg128 | vs b12886 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `00_0bdfeab` | Baseline `b12886` | 58.3181 | 269.8 | 1242.8 | 1434.1 | 1430.6 | 1390.6 | 46.5 | 46.6 | base |

</details>

## unsloth/Qwen3.5-4B (1x Tesla P100, Gen3 x8 CPU)

| Quant / Mode | Ver | PPL (v) | Max PP | pp32 | pp256 | pp1k | pp2k | pp4k | Max TG | tg64 | tg128 | vs b12886 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| BF16 | `00_0bdfeab` | 8.1472 | 2195 | 165.0 | 683.7 | 778.9 | 769.2 | 745.8 | 71 | 36.8 | 36.8 | base |
| Q4_K_M | `00_0bdfeab` | 8.2670 | 2241 | 211.9 | 934.1 | 969.5 | 953.3 | 929.5 | 218 | 56.8 | 56.9 | base |
| Q4_0 | `00_0bdfeab` | 8.3210 | 2242 | 223.6 | 961.2 | 972.4 | 963.2 | 937.1 | 232 | 65.5 | 65.5 | base |

<details><summary>Patch History (per quant)</summary>

#### BF16

| Ver | Notes | PPL (v) | pp32 | pp256 | pp1k | pp2k | pp4k | tg64 | tg128 | vs b12886 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `00_0bdfeab` | Baseline `b12886` | 8.1472 | 165.0 | 683.7 | 778.9 | 769.2 | 745.8 | 36.8 | 36.8 | base |

#### Q4_K_M

| Ver | Notes | PPL (v) | pp32 | pp256 | pp1k | pp2k | pp4k | tg64 | tg128 | vs b12886 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `00_0bdfeab` | Baseline `b12886` | 8.2670 | 211.9 | 934.1 | 969.5 | 953.3 | 929.5 | 56.8 | 56.9 | base |

#### Q4_0

| Ver | Notes | PPL (v) | pp32 | pp256 | pp1k | pp2k | pp4k | tg64 | tg128 | vs b12886 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `00_0bdfeab` | Baseline `b12886` | 8.3210 | 223.6 | 961.2 | 972.4 | 963.2 | 937.1 | 65.5 | 65.5 | base |

</details>

## unsloth/Qwen3.5-2B (1x Tesla P100, Gen3 x8 CPU)

| Quant / Mode | Ver | PPL (v) | Max PP | pp32 | pp256 | pp1k | pp2k | pp4k | Max TG | tg64 | tg128 | vs b12886 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Q8_0 | `00_0bdfeab` | 10.6842 | 4976 | 728.1 | 2597.1 | 2948.5 | 2903.3 | 2824.1 | 298 | 112.5 | 112.9 | base |
| Q6_K | `00_0bdfeab` | 10.7263 | 4994 | 665.8 | 2483.9 | 2874.4 | 2840.0 | 2762.8 | 381 | 99.0 | 99.8 | base |
| Q5_K_M | `00_0bdfeab` | 10.7949 | 5000 | 618.1 | 2389.7 | 2814.8 | 2775.4 | 2703.6 | 418 | 102.7 | 103.1 | base |
| Q4_K_M | `00_0bdfeab` | 10.9723 | 5006 | 574.9 | 2325.0 | 2744.7 | 2718.5 | 2650.0 | 469 | 107.2 | 107.7 | base |
| Q4_0 | `00_0bdfeab` | 11.2024 | 5009 | 616.7 | 2396.0 | 2801.3 | 2763.7 | 2696.3 | 495 | 119.2 | 119.6 | base |
| IQ4_XS | `00_0bdfeab` | 11.0307 | 5011 | 603.7 | 2360.3 | 2775.0 | 2751.1 | 2677.1 | 513 | 117.8 | 118.3 | base |
| UD-IQ2_M | `00_0bdfeab` | 14.0279 | 5024 | 507.5 | 2183.1 | 2651.7 | 2618.9 | 2551.0 | 702 | 108.8 | 109.3 | base |

<details><summary>Patch History (per quant)</summary>

#### Q8_0

| Ver | Notes | PPL (v) | pp32 | pp256 | pp1k | pp2k | pp4k | tg64 | tg128 | vs b12886 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `00_0bdfeab` | Baseline `b12886` | 10.6842 | 728.1 | 2597.1 | 2948.5 | 2903.3 | 2824.1 | 112.5 | 112.9 | base |

#### Q6_K

| Ver | Notes | PPL (v) | pp32 | pp256 | pp1k | pp2k | pp4k | tg64 | tg128 | vs b12886 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `00_0bdfeab` | Baseline `b12886` | 10.7263 | 665.8 | 2483.9 | 2874.4 | 2840.0 | 2762.8 | 99.0 | 99.8 | base |

#### Q5_K_M

| Ver | Notes | PPL (v) | pp32 | pp256 | pp1k | pp2k | pp4k | tg64 | tg128 | vs b12886 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `00_0bdfeab` | Baseline `b12886` | 10.7949 | 618.1 | 2389.7 | 2814.8 | 2775.4 | 2703.6 | 102.7 | 103.1 | base |

#### Q4_K_M

| Ver | Notes | PPL (v) | pp32 | pp256 | pp1k | pp2k | pp4k | tg64 | tg128 | vs b12886 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `00_0bdfeab` | Baseline `b12886` | 10.9723 | 574.9 | 2325.0 | 2744.7 | 2718.5 | 2650.0 | 107.2 | 107.7 | base |

#### Q4_0

| Ver | Notes | PPL (v) | pp32 | pp256 | pp1k | pp2k | pp4k | tg64 | tg128 | vs b12886 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `00_0bdfeab` | Baseline `b12886` | 11.2024 | 616.7 | 2396.0 | 2801.3 | 2763.7 | 2696.3 | 119.2 | 119.6 | base |

#### IQ4_XS

| Ver | Notes | PPL (v) | pp32 | pp256 | pp1k | pp2k | pp4k | tg64 | tg128 | vs b12886 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `00_0bdfeab` | Baseline `b12886` | 11.0307 | 603.7 | 2360.3 | 2775.0 | 2751.1 | 2677.1 | 117.8 | 118.3 | base |

#### UD-IQ2_M

| Ver | Notes | PPL (v) | pp32 | pp256 | pp1k | pp2k | pp4k | tg64 | tg128 | vs b12886 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `00_0bdfeab` | Baseline `b12886` | 14.0279 | 507.5 | 2183.1 | 2651.7 | 2618.9 | 2551.0 | 108.8 | 109.3 | base |

</details>

## unsloth/Qwen3.5-0.8B (1x Tesla P100, Gen3 x8 CPU)

| Quant / Mode | Ver | PPL (v) | Max PP | pp32 | pp256 | pp1k | pp2k | pp4k | Max TG | tg64 | tg128 | vs b12886 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| BF16 | `00_0bdfeab` | 15.4848 | 12270 | 530.8 | 3898.0 | 4451.1 | 4380.6 | 4192.7 | 396 | 102.0 | 102.4 | base |

<details><summary>Patch History (per quant)</summary>

#### BF16

| Ver | Notes | PPL (v) | pp32 | pp256 | pp1k | pp2k | pp4k | tg64 | tg128 | vs b12886 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `00_0bdfeab` | Baseline `b12886` | 15.4848 | 530.8 | 3898.0 | 4451.1 | 4380.6 | 4192.7 | 102.0 | 102.4 | base |

</details>

</details>


<br>

---

# NV134 - NVIDIA P104-100 8GB (GP104, sm_61 | PCIe Gen1 x4, PCH)

<details>
<summary><b>Show Benchmarks (4 models)</b></summary>

## unsloth/NVIDIA-Nemotron-3.5-Bolt-E4B (1x P104-100, Gen1 x4 PCH)

| Quant / Mode | Ver | PPL (v) | Max PP | pp32 | pp256 | pp1k | pp2k | pp4k | Max TG | tg64 | tg128 | vs b12886 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| UD-Q4_K_XL | `00_0bdfeab` | 99.4414 | 3554 | 618.2 | 1269.8 | 1288.8 | 1244.3 | 1166.8 | 111 | 38.6 | 38.6 | base |
| UD-IQ2_M | `00_0bdfeab` | 57.8905 | 3588 | 693.7 | 1518.3 | 1529.3 | 1471.9 | 1367.2 | 160 | 38.1 | 38.1 | base |

<details><summary>Patch History (per quant)</summary>

#### UD-Q4_K_XL

| Ver | Notes | PPL (v) | pp32 | pp256 | pp1k | pp2k | pp4k | tg64 | tg128 | vs b12886 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `00_0bdfeab` | Baseline `b12886` | 99.4414 | 618.2 | 1269.8 | 1288.8 | 1244.3 | 1166.8 | 38.6 | 38.6 | base |

#### UD-IQ2_M

| Ver | Notes | PPL (v) | pp32 | pp256 | pp1k | pp2k | pp4k | tg64 | tg128 | vs b12886 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `00_0bdfeab` | Baseline `b12886` | 57.8905 | 693.7 | 1518.3 | 1529.3 | 1471.9 | 1367.2 | 38.1 | 38.1 | base |

</details>

## unsloth/Qwen3.5-4B (1x P104-100, Gen1 x4 PCH)

| Quant / Mode | Ver | PPL (v) | Max PP | pp32 | pp256 | pp1k | pp2k | pp4k | Max TG | tg64 | tg128 | vs b12886 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Q4_K_M | `00_0bdfeab` | 8.2430 | 3384 | 544.8 | 934.3 | 959.2 | 932.9 | 884.5 | 109 | 46.4 | 46.4 | base |
| Q4_0 | `00_0bdfeab` | 8.2940 | 3390 | 583.6 | 1172.8 | 1199.6 | 1161.5 | 1087.9 | 116 | 52.3 | 52.4 | base |

<details><summary>Patch History (per quant)</summary>

#### Q4_K_M

| Ver | Notes | PPL (v) | pp32 | pp256 | pp1k | pp2k | pp4k | tg64 | tg128 | vs b12886 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `00_0bdfeab` | Baseline `b12886` | 8.2430 | 544.8 | 934.3 | 959.2 | 932.9 | 884.5 | 46.4 | 46.4 | base |

#### Q4_0

| Ver | Notes | PPL (v) | pp32 | pp256 | pp1k | pp2k | pp4k | tg64 | tg128 | vs b12886 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `00_0bdfeab` | Baseline `b12886` | 8.2940 | 583.6 | 1172.8 | 1199.6 | 1161.5 | 1087.9 | 52.3 | 52.4 | base |

</details>

## unsloth/Qwen3.5-2B (1x P104-100, Gen1 x4 PCH)

| Quant / Mode | Ver | PPL (v) | Max PP | pp32 | pp256 | pp1k | pp2k | pp4k | Max TG | tg64 | tg128 | vs b12886 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Q8_0 | `00_0bdfeab` | 10.6731 | 7420 | 1192.2 | 2637.5 | 2897.0 | 2817.3 | 2644.1 | 149 | 70.6 | 70.6 | base |
| Q6_K | `00_0bdfeab` | 10.7179 | 7499 | 1078.2 | 2143.7 | 2244.2 | 2196.6 | 2090.9 | 191 | 81.5 | 81.7 | base |
| Q5_K_M | `00_0bdfeab` | 10.7777 | 7525 | 1054.4 | 2136.7 | 2241.1 | 2199.1 | 2091.8 | 210 | 83.2 | 83.1 | base |
| Q4_K_M | `00_0bdfeab` | 10.9400 | 7554 | 1099.1 | 2218.6 | 2345.0 | 2288.9 | 2178.5 | 235 | 84.8 | 85.0 | base |
| Q4_0 | `00_0bdfeab` | 11.1806 | 7566 | 1179.5 | 2633.4 | 2903.5 | 2818.7 | 2646.1 | 248 | 92.9 | 93.1 | base |
| IQ4_XS | `00_0bdfeab` | 11.0113 | 7574 | 1210.8 | 2603.4 | 2828.1 | 2754.7 | 2592.8 | 257 | 89.2 | 89.3 | base |
| UD-IQ2_M | `00_0bdfeab` | 13.9873 | 7633 | 1081.1 | 2247.6 | 2393.7 | 2338.7 | 2221.8 | 352 | 80.6 | 80.9 | base |

<details><summary>Patch History (per quant)</summary>

#### Q8_0

| Ver | Notes | PPL (v) | pp32 | pp256 | pp1k | pp2k | pp4k | tg64 | tg128 | vs b12886 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `00_0bdfeab` | Baseline `b12886` | 10.6731 | 1192.2 | 2637.5 | 2897.0 | 2817.3 | 2644.1 | 70.6 | 70.6 | base |

#### Q6_K

| Ver | Notes | PPL (v) | pp32 | pp256 | pp1k | pp2k | pp4k | tg64 | tg128 | vs b12886 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `00_0bdfeab` | Baseline `b12886` | 10.7179 | 1078.2 | 2143.7 | 2244.2 | 2196.6 | 2090.9 | 81.5 | 81.7 | base |

#### Q5_K_M

| Ver | Notes | PPL (v) | pp32 | pp256 | pp1k | pp2k | pp4k | tg64 | tg128 | vs b12886 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `00_0bdfeab` | Baseline `b12886` | 10.7777 | 1054.4 | 2136.7 | 2241.1 | 2199.1 | 2091.8 | 83.2 | 83.1 | base |

#### Q4_K_M

| Ver | Notes | PPL (v) | pp32 | pp256 | pp1k | pp2k | pp4k | tg64 | tg128 | vs b12886 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `00_0bdfeab` | Baseline `b12886` | 10.9400 | 1099.1 | 2218.6 | 2345.0 | 2288.9 | 2178.5 | 84.8 | 85.0 | base |

#### Q4_0

| Ver | Notes | PPL (v) | pp32 | pp256 | pp1k | pp2k | pp4k | tg64 | tg128 | vs b12886 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `00_0bdfeab` | Baseline `b12886` | 11.1806 | 1179.5 | 2633.4 | 2903.5 | 2818.7 | 2646.1 | 92.9 | 93.1 | base |

#### IQ4_XS

| Ver | Notes | PPL (v) | pp32 | pp256 | pp1k | pp2k | pp4k | tg64 | tg128 | vs b12886 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `00_0bdfeab` | Baseline `b12886` | 11.0113 | 1210.8 | 2603.4 | 2828.1 | 2754.7 | 2592.8 | 89.2 | 89.3 | base |

#### UD-IQ2_M

| Ver | Notes | PPL (v) | pp32 | pp256 | pp1k | pp2k | pp4k | tg64 | tg128 | vs b12886 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `00_0bdfeab` | Baseline `b12886` | 13.9873 | 1081.1 | 2247.6 | 2393.7 | 2338.7 | 2221.8 | 80.6 | 80.9 | base |

</details>

## unsloth/Qwen3.5-0.8B (1x P104-100, Gen1 x4 PCH)

| Quant / Mode | Ver | PPL (v) | Max PP | pp32 | pp256 | pp1k | pp2k | pp4k | Max TG | tg64 | tg128 | vs b12886 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| BF16 | `00_0bdfeab` | 15.4864 | 4763 | 681.0 | 2854.2 | 3242.7 | 3155.1 | 2939.9 | 198 | 71.7 | 71.9 | base |

<details><summary>Patch History (per quant)</summary>

#### BF16

| Ver | Notes | PPL (v) | pp32 | pp256 | pp1k | pp2k | pp4k | tg64 | tg128 | vs b12886 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `00_0bdfeab` | Baseline `b12886` | 15.4864 | 681.0 | 2854.2 | 3242.7 | 3155.1 | 2939.9 | 71.7 | 71.9 | base |

</details>

</details>


<br>

---

# NV168 - GeForce GTX 1650 SUPER 4GB (TU116, sm_75 | PCIe Gen3 x4, PCH)

<details>
<summary><b>Show Benchmarks (2 models)</b></summary>

## unsloth/Qwen3.5-2B (1x GTX 1650 SUPER, Gen3 x4 PCH)

| Quant / Mode | Ver | PPL (v) | Max PP | pp32 | pp256 | pp1k | pp2k | pp4k | Max TG | tg64 | tg128 | vs b12886 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Q8_0 | `00_0bdfeab` | 10.6637 | 5380 | 481.7 | 617.7 | 619.4 | 604.3 | 582.7 | 90 | 74.2 | 74.1 | base |
| Q6_K | `00_0bdfeab` | 10.7186 | 5449 | 513.1 | 623.9 | 623.2 | 612.1 | 589.9 | 115 | 88.4 | 88.4 | base |
| Q5_K_M | `00_0bdfeab` | 10.7815 | 5472 | 512.3 | 616.7 | 616.3 | 605.2 | 583.4 | 127 | 94.9 | 94.9 | base |
| Q4_K_M | `00_0bdfeab` | 10.9411 | 5497 | 515.9 | 618.3 | 617.2 | 606.2 | 584.3 | 142 | 103.8 | 103.8 | base |
| Q4_0 | `00_0bdfeab` | 11.1815 | 5508 | 507.8 | 615.3 | 614.9 | 603.8 | 582.0 | 150 | 107.0 | 107.0 | base |
| IQ4_XS | `00_0bdfeab` | 11.0155 | 5514 | 519.6 | 613.0 | 612.1 | 601.6 | 579.9 | 155 | 103.9 | 104.1 | base |
| UD-IQ2_M | `00_0bdfeab` | 13.9821 | 5566 | 496.8 | 616.9 | 613.2 | 602.3 | 580.7 | 213 | 87.2 | 87.1 | base |

<details><summary>Patch History (per quant)</summary>

#### Q8_0

| Ver | Notes | PPL (v) | pp32 | pp256 | pp1k | pp2k | pp4k | tg64 | tg128 | vs b12886 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `00_0bdfeab` | Baseline `b12886` | 10.6637 | 481.7 | 617.7 | 619.4 | 604.3 | 582.7 | 74.2 | 74.1 | base |

#### Q6_K

| Ver | Notes | PPL (v) | pp32 | pp256 | pp1k | pp2k | pp4k | tg64 | tg128 | vs b12886 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `00_0bdfeab` | Baseline `b12886` | 10.7186 | 513.1 | 623.9 | 623.2 | 612.1 | 589.9 | 88.4 | 88.4 | base |

#### Q5_K_M

| Ver | Notes | PPL (v) | pp32 | pp256 | pp1k | pp2k | pp4k | tg64 | tg128 | vs b12886 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `00_0bdfeab` | Baseline `b12886` | 10.7815 | 512.3 | 616.7 | 616.3 | 605.2 | 583.4 | 94.9 | 94.9 | base |

#### Q4_K_M

| Ver | Notes | PPL (v) | pp32 | pp256 | pp1k | pp2k | pp4k | tg64 | tg128 | vs b12886 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `00_0bdfeab` | Baseline `b12886` | 10.9411 | 515.9 | 618.3 | 617.2 | 606.2 | 584.3 | 103.8 | 103.8 | base |

#### Q4_0

| Ver | Notes | PPL (v) | pp32 | pp256 | pp1k | pp2k | pp4k | tg64 | tg128 | vs b12886 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `00_0bdfeab` | Baseline `b12886` | 11.1815 | 507.8 | 615.3 | 614.9 | 603.8 | 582.0 | 107.0 | 107.0 | base |

#### IQ4_XS

| Ver | Notes | PPL (v) | pp32 | pp256 | pp1k | pp2k | pp4k | tg64 | tg128 | vs b12886 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `00_0bdfeab` | Baseline `b12886` | 11.0155 | 519.6 | 613.0 | 612.1 | 601.6 | 579.9 | 103.9 | 104.1 | base |

#### UD-IQ2_M

| Ver | Notes | PPL (v) | pp32 | pp256 | pp1k | pp2k | pp4k | tg64 | tg128 | vs b12886 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `00_0bdfeab` | Baseline `b12886` | 13.9821 | 496.8 | 616.9 | 613.2 | 602.3 | 580.7 | 87.2 | 87.1 | base |

</details>

## unsloth/Qwen3.5-0.8B (1x GTX 1650 SUPER, Gen3 x4 PCH)

| Quant / Mode | Ver | PPL (v) | Max PP | pp32 | pp256 | pp1k | pp2k | pp4k | Max TG | tg64 | tg128 | vs b12886 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| BF16 | `00_0bdfeab` | 15.4860 | 6751 | 545.1 | 1971.1 | 1798.1 | 1707.1 | 1540.4 | 120 | 76.7 | 76.7 | base |

<details><summary>Patch History (per quant)</summary>

#### BF16

| Ver | Notes | PPL (v) | pp32 | pp256 | pp1k | pp2k | pp4k | tg64 | tg128 | vs b12886 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `00_0bdfeab` | Baseline `b12886` | 15.4860 | 545.1 | 1971.1 | 1798.1 | 1707.1 | 1540.4 | 76.7 | 76.7 | base |

</details>

</details>

