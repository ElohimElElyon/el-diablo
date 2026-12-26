# KV Cache Quantization Benchmark on 2x Tesla P100 (`sm_60`)

Comparison of 5 KV cache formats (`f16/f16`, `q8_0/q8_0`, `q8_0/f8_e4m3`, `f8_e4m3/f8_e4m3`, `q8_0/q4_0`) measuring paired WikiText-2 KL-Divergence (KLD), Top-1 agreement, perplexity (PPL), long-context decode throughput (`d=32768`), and KV VRAM footprint on `el-diablo`.

## Setup

- **Hardware**: 2x NVIDIA Tesla P100-PCIE-16GB (`GP100`, `sm_60`, HBM2 732 GB/s, native FP16 `HFMA2`, PCIe 3.0 x8 P2P) + Intel i9-14900K (pinned to 8 P-cores via `taskset -c 0-7`)
- **Engine**: `el-diablo` (`bins/31_ed92b1f`, commit `ed92b1f0f`, branch `pushin-P`) with native `sm_60` `HFMA2` `F8_E4M3` and `Q8_0` FlashAttention (`flash_attn_tile_hfma2`)
- **Model**: `Qwen3.8-27B-NVFP4-QAD-MTP.gguf` (64 layers: 48 Gated Delta Net + 16 full-attention layers with `QK-Norm`, `4` KV heads, `head_dim=256`, `-sm tensor`)
- **Dataset**: `wikitext-2-raw/wiki.test.raw` (`-c 2048 --chunks 4` = 8,192 tokens evaluated, 4,096 scored positions for KLD/Top-1 against `f16/f16` reference logits)

## Results

Best quantized KV candidate in each metric column is highlighted in **bold** (`f16/f16` is the unquantized reference baseline).

| KV Format (`K / V`) | Mean KLD (vs `f16`) | Top-1 Match | RMS `dp` | PPL (`c=2048`) | `tg64 @ d=32k` | KV VRAM @ 64k |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `f16 / f16` *(base)* | `0.000000` | `100.00%` | `0.000%` | `6.3299` | `38.51 t/s` | `4.00 GiB` |
| `q8_0 / q8_0` | **`0.000197`** | **`99.27%`** | **`0.389%`** | **`6.3269`** | `34.14 t/s` | `2.13 GiB` |
| `q8_0 / f8_e4m3` | `0.000265` | `99.22%` | `0.457%` | `6.3308` | `30.63 t/s` | `2.06 GiB` |
| `f8_e4m3 / f8_e4m3` | `0.000506` | `98.78%` | `0.648%` | `6.3392` | **`38.51 t/s`** | `2.00 GiB` |
| `q8_0 / q4_0` | `0.001022` | `98.39%` | `0.907%` | `6.3337` | `28.85 t/s` | **`1.63 GiB`** |

## Key Takeaways

1. **Native `f8_e4m3 / f8_e4m3` matches `f16 / f16` speed at half the KV VRAM**: `38.51 t/s` vs `38.51 t/s` at `d=32k`, **+12.8% faster** than `q8_0 / q8_0` (`34.14 t/s`) and **+33.5% faster** than `q8_0 / q4_0` (`28.85 t/s`).
2. **`f8_e4m3 / f8_e4m3` beats `q8_0 / q4_0` by 2x on fidelity**: `0.000506` vs `0.001022` Mean KLD (`98.78%` vs `98.39%` Top-1 agreement).
3. **Why this differs from non-QK-Norm / stock-FA benchmarks**:
   - Models with `QK-Norm` (Qwen3 / Qwen4) keep `K` projections well-bounded with minimal outlier channels, fitting cleanly inside `f8_e4m3` dynamic range without per-block scales. Models without `QK-Norm` suffer `K` outliers where unscaled `f8_e4m3` degrades faster.
   - Upstream `llama.cpp` and forks without a native `sm_60` `f8_e4m3` FlashAttention kernel fall back to dequantizing FP8 KV to FP16 on every step. `el-diablo` unpacks `f8_e4m3` directly in-register into native `sm_60` `HFMA2` inside `flash_attn_tile_hfma2`, eliminating the FP16 conversion penalty.
4. **Recommendation on `el-diablo` (P100)**:
   - **Default (best speed/VRAM/quality balance)**: `-ctk f8_e4m3 -ctv f8_e4m3` (`38.51 t/s`, `0.0005` KLD, `2.00 GiB` @ 64k).
   - **Max fidelity**: `-ctk q8_0 -ctv q8_0` (`0.0002` KLD, `99.27%` Top-1, `34.14 t/s`).
   - **Skip `q8_0 / q4_0` on P100**: slowest (`28.85 t/s`) and highest KLD (`0.0010`) of all tested pairs.

## Reproduction Commands

### 1. Paired KLD, Top-1 Agreement, and PPL (`c=2048`)

```bash
BIN=./bins/31_ed92b1f
MODEL=/path/to/Qwen3.8-27B-NVFP4-QAD-MTP.gguf
WIKI=./scratch/wikitext-2-raw/wiki.test.raw
ENV="LD_LIBRARY_PATH=$BIN CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1"

# Save f16/f16 reference logits
env $ENV taskset -c 0-7 $BIN/llama-perplexity \
  -m "$MODEL" -f "$WIKI" \
  -ngl 99 -sm tensor -fa on -ctk f16 -ctv f16 \
  -c 2048 -b 512 -ub 512 -t 8 -tb 8 --chunks 4 \
  --save-all-logits /tmp/kld_27b_f16.bin

# Evaluate each KV pair against the reference logits
for pair in "q8_0 q8_0" "q8_0 q4_0" "q8_0 f8_e4m3" "f8_e4m3 f8_e4m3"; do
  set -- $pair
  env $ENV taskset -c 0-7 $BIN/llama-perplexity \
    -m "$MODEL" -f "$WIKI" \
    -ngl 99 -sm tensor -fa on -ctk "$1" -ctv "$2" \
    -c 2048 -b 512 -ub 512 -t 8 -tb 8 --chunks 4 \
    --kl-divergence --kl-divergence-base /tmp/kld_27b_f16.bin
done
rm -f /tmp/kld_27b_f16.bin
```

### 2. Long-Context Decode Throughput (`tg64 @ d=32768`)

```bash
for pair in "f16 f16" "q8_0 q8_0" "q8_0 q4_0" "q8_0 f8_e4m3" "f8_e4m3 f8_e4m3"; do
  set -- $pair
  env $ENV taskset -c 0-7 $BIN/llama-bench \
    -m "$MODEL" -ngl 99 -sm tensor -fa 1 \
    -ctk "$1" -ctv "$2" -t 8 \
    -p 0 -n 64 -d 32768 -r 1
done
```

## Single-P100 Pure Full-Attention Check: `Nanbeige4.3-3B-Q8_0`

Direct apples-to-apples check on `1x Tesla P100` (`CUDA_VISIBLE_DEVICES=0`, `Nanbeige4.3-3B-Q8_0.gguf`, 44 effective full-attention layers, `WikiText-2` `-c 512 --chunks 30` paired KLD vs `f16/f16`, `llama-bench` `d=0` and `d=32768`). Best quantized candidate per column in **bold**.

| KV Format (`K / V`) | Mean KLD (vs `f16`) | Top-1 Match | RMS `dp` | PPL (`c=512`) | `pp512 @ 0` | `tg64 @ 0` | `tg64 @ d=32k` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `f16 / f16` *(base)* | `0.000000` | `100.00%` | `0.000%` | `30.35` | `744.09 t/s` | `57.89 t/s` | `35.48 t/s` |
| `q8_0 / q8_0` | **`0.023703`** | **`94.04%`** | **`3.681%`** | `30.18` | `733.42 t/s` | `54.76 t/s` | `26.84 t/s` |
| `q8_0 / f8_e4m3` | `0.026653` | `93.41%` | `3.832%` | `30.23` | `743.40 t/s` | `55.38 t/s` | `14.92 t/s` |
| `f8_e4m3 / f8_e4m3` | `0.058325` | `90.43%` | `5.664%` | `30.63` | `745.61 t/s` | **`57.58 t/s`** | **`37.57 t/s`** |
| `q8_0 / q4_0` | `0.054818` | `90.25%` | `5.720%` | **`29.98`** | **`752.25 t/s`** | `54.89 t/s` | `13.09 t/s` |

- On pure full-attention `Nanbeige4.3-3B` (1x P100), native `sm_60` `HFMA2` `f8_e4m3/f8_e4m3` reaches **`37.57 t/s` at `d=32k`** -- **faster than `f16/f16` (`35.48 t/s`, +5.9%)**, **+40.0% faster than `q8_0/q8_0` (`26.84 t/s`)**, and **2.87x faster than `q8_0/q4_0` (`13.09 t/s`)** at half the KV VRAM, with virtually tied KLD (`0.0583` vs `0.0548`) and higher Top-1 (`90.43%` vs `90.25%`) than `q8_0/q4_0`.

## Multi-Model KV KLD Ladder (`2026-12-26`, `bins/210_657b132`, `2x P100`)

WikiText-2 paired KLD vs `f16/f16` (`-c 2048 --chunks 8 --top-k 0`, `3.8 Flash-Next` `--chunks 6`):

| Model | Base PPL (`f16/f16`) | KV Pair | PPL(Q) | Max KLD | 99.9% KLD | Same Top-1 | Verdict |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | :--- |
| `Qwen4-35B-A3B UD-Q4_K_XL` | `5.3161` | `f16 / f8_e4m3` | `5.3265` | `2.48` | - | `94.00%` | Stop: keep `f16/f16` (pinned `1M`) |
| `Qwen4-35B-A3B UD-Q4_K_XL` | `5.3161` | `f8_e4m3 / f8_e4m3` | `5.3381` | `2.05` | - | `93.60%` | Rejected |
| `3.8 Flash-Next` | `4.3353` | `f8_e4m3 / f8_e4m3` | `4.3445` | `1.18` | - | `95.70%` | Stop: keep `f16/f16` (pinned `160k`) |
| `Qwen3.8-27B-NVFP4-QAD` | `5.0008` | `f16 / f8_e4m3` | `5.0002` | `0.309` | `0.0488` | `98.84%` | Clean |
| `Qwen3.8-27B-NVFP4-QAD` | `5.0008` | **`f8_e4m3 / f8_e4m3`** | `5.0046` | **`0.381`** | `0.0984` | **`98.75%`** | **Recommended (`262k @ -ub 2048`)** |
| `Qwen3.8-27B-NVFP4-QAD` | `5.0008` | `q8_0 / q8_0` | `5.0062` | `0.364` | `0.0317` | `98.88%` | Clean (slower than `f8/f8`) |
| `Qwen3.8-27B-NVFP4-QAD` | `5.0008` | `f8_e4m3 / nvfp4` | `5.0078` | `0.552` | `0.1468` | `97.86%` | Usable |
| `Qwen3.8-27B-NVFP4-QAD` | `5.0008` | `nvfp4 / nvfp4` | `5.0075` | `2.806` | `0.3043` | `97.48%` | Stop |
| `Qwen3.8-27B-UD-Q6_K` | `5.0532` | `f16 / f8_e4m3` | `5.0542` | `5.860` | `0.9150` | `97.20%` | Stop: `f16/f16` only (`96k` max) |
| `Qwen3.8-27B-UD-Q6_K` | `5.0532` | `f8_e4m3 / f8_e4m3` | `5.0534` | `7.545` | `1.1020` | `96.57%` | Rejected |
| `Muse-Glimmer-1.5 INT4` | - | `f16 / f16` | - | `0.000` | `0.0000` | `100.00%` | Fits `832k` (`15.4 GiB/GPU`, `-ub 2048`) |

