# Benchmark Reference Suite

- **Small Cross-Chip Suite (`1x GPU` on `NV130`, `NV134`, `NV168`)**:
  - `unsloth/Qwen3.5-2B-GGUF`: `Q4_0`, `Q4_K_M`, `Q5_K_M`, `Q6_K`, `Q8_0`, `IQ4_XS`, `UD-IQ2_M`
  - `unsloth/Qwen3.5-0.8B-GGUF`: `BF16` (`1x GPU` BF16 smoke/perf check incl. `4 GB` `NV168`)
  - `unsloth/Qwen3.5-4B-GGUF`: `Q4_0`, `Q4_K_M`, `BF16` (`NV130` / `NV134`)
  - `unsloth/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF`: `UD-Q4_K_XL`, `UD-Q8_K_XL`, `UD-IQ2_M`, `BF16` + `dflash-Q8_0`
  - `sensenova/SenseNova-Loop-9B-GGUF`: `Q8_0` + `DFlash2-Q8_0` (`NV130`)
- **Large Tensor-Parallel Suite (`2x NV130`, `--split-mode tensor`)**:
  - `Qwen3.8-27B-NVFP4-QAD-MTP`
  - `unsloth/Qwen3.8-27B-GGUF`: `Q4_0`, `UD-Q4_K_XL`, `UD-Q5_K_M`, `UD-Q6_K`
  - `Qwen3.8-Flash-Next-GSQ-RCO-Coder-MTP`: `Q4_K_M`

---

# NV130 (`Tesla P100-PCIE-16GB`, `sm_60`)

## Qwen3.5-2B (`1x NV130`)
### Patch Versions
| Patch (`bins/`) | Quant | Summary | pp64 | pp512 | pp2048 | tg64 |
|---|---|---|---|---:|---:|---:|---:|

## Qwen3.5-4B / 0.8B (`1x NV130`)
### Patch Versions
| Patch (`bins/`) | Model / Quant | Summary | pp64 | pp512 | pp2048 | tg64 |
|---|---|---|---|---:|---:|---:|---:|

## NVIDIA-Nemotron-3.5-Bolt-E4B (`1x NV130`)
### Patch Versions
| Patch (`bins/`) | Quant | Summary | pp64 | pp512 | pp2048 | tg64 |
|---|---|---|---|---:|---:|---:|---:|

## SenseNova-Loop-9B-Q8_0 (`1x NV130`)
### Patch Versions
| Patch (`bins/`) | Summary | pp64 | pp512 | pp2048 | tg64 |
|---|---|---:|---:|---:|---:|

## Qwen3.8-27B-NVFP4-QAD-MTP (`2x NV130`, `-sm tensor`)
### Patch Versions
| Patch (`bins/`) | Summary | pp64 | pp128 | pp512 | pp2048 | tg64 |
|---|---|---:|---:|---:|---:|---:|

## Qwen3.8-27B (`2x NV130`, `-sm tensor`)
### Patch Versions
| Patch (`bins/`) | Quant | Summary | pp64 | pp512 | pp2048 | tg64 |
|---|---|---|---|---:|---:|---:|---:|

## Qwen3.8-Flash-Next-Coder-MTP-Q4_K_M (`2x NV130`, `-sm tensor`)
### Patch Versions
| Patch (`bins/`) | Summary | pp512 | pp2048 | tg64 |
|---|---:|---:|---:|---:|

---

# NV134 (`NVIDIA P104-100 8GB`, `sm_61`)

## Qwen3.5-2B (`1x NV134`)
### Patch Versions
| Patch (`bins/`) | Quant | Summary | pp64 | pp512 | pp2048 | tg64 |
|---|---|---|---|---:|---:|---:|---:|

## Qwen3.5-4B / 0.8B (`1x NV134`)
### Patch Versions
| Patch (`bins/`) | Model / Quant | Summary | pp64 | pp512 | pp2048 | tg64 |
|---|---|---|---|---:|---:|---:|---:|

## NVIDIA-Nemotron-3.5-Bolt-E4B (`1x NV134`)
### Patch Versions
| Patch (`bins/`) | Quant | Summary | pp64 | pp512 | pp2048 | tg64 |
|---|---|---|---|---:|---:|---:|---:|

---

# NV168 (`GTX 1650 SUPER 4GB`, `sm_75`)

## Qwen3.5-2B (`1x NV168`)
### Patch Versions
| Patch (`bins/`) | Quant | Summary | pp64 | pp512 | pp2048 | tg64 |
|---|---|---|---|---:|---:|---:|---:|

## Qwen3.5-0.8B-BF16 (`1x NV168`)
### Patch Versions
| Patch (`bins/`) | Summary | pp64 | pp512 | pp2048 | tg64 |
|---|---|---:|---:|---:|---:|
