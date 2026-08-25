# local-llm-bench-m1max

Measuring what actually limits local LLM inference on an Apple M1 Max, across four models.

Companion data and scripts for **[I decided to write a basics book while setting up Meta Muse Glimmer 30B locally on my M1 Max](https://rajeeja.github.io/blog/muse-glimmer-30b-local-setup/)**. Every number in that write-up regenerates from what is here.

## The result, in one table

Mean of two benchmark passes, flash attention on, `llama.cpp` Metal backend:

| Model | tok/s (decode) | Bytes/token | Achieved GB/s | % of measured 340 GB/s |
|---|---|---|---|---|
| Muse Glimmer 30B | 6.55 | 18.884 GB | 123.6 | 36.4% |
| Gemma 4 31B | 6.36 | 19.583 GB | 124.5 | 36.6% |
| Qwen3-32B | 7.02 | 19.319 GB | 135.7 | 39.9% |
| Gemma 3n E4B | 50.45 | 2.771 GB | 139.8 | 41.1% |

Four models, four architectures, three release years, sizes spanning 7× and speeds spanning 8× — all extracting between 36% and 41% of the machine's memory bandwidth.

The 8× spread in tokens per second is explained entirely by the 6.8× spread in bytes read per token. Divide that out and the models are indistinguishable. On this hardware, throughput is a property of model size and runtime efficiency, not of architecture.

Useful shorthand that follows from it:

```
tok/s  ≈  (machine GB/s × 0.36) ÷ model GB
```

On this machine that predicts 6.5 tok/s for Muse Glimmer. Measured: 6.55.

## Reproducing

Requires a `llama-bench` binary built with Metal, and the four GGUF models.

```bash
BIN=/path/to/llama-bench ./run_pass.sh pass1
BIN=/path/to/llama-bench ./run_pass.sh pass2   # reverse order, thermal control

python3 stream_bw.py            # measures the bandwidth denominator
python3 gguf_btok.py model.gguf # measures bytes streamed per token
python3 analyze.py --rgpu 340   # regenerates every table above
```

`analyze.py` reads `data/` by default and runs against the committed data with no benchmarking required:

```bash
python3 analyze.py --rgpu 340
```

## Layout

| Path | What it is |
|---|---|
| `run_pass.sh` | One full benchmark pass over all four models. Power pre-gate, background-load sampling. |
| `analyze.py` | Reads both passes, computes achieved bandwidth, roofline efficiency, per-layer figures, and applies the scoring rule. |
| `gguf_btok.py` | Parses a GGUF tensor table to get bytes streamed per generated token. Not the file size — see below. |
| `stream_bw.py` | Sweeps GPU working-set size to measure streaming read bandwidth above cache. |
| `data/*_pass{1,2}.json` | Raw `llama-bench` output, four models, two passes. |
| `data/*_pass{1,2}.load.json` | Background CPU load recorded during each measurement window. |
| `data/vmstat_*.txt` | Pageout counters at the start and end of each pass. |
| `METHOD.md` | The protocol, and why each choice was made. |

## Two measurements worth stealing

**Bytes per token is not file size.** A GGUF contains tokenizer arrays, metadata, and tensors that are *gathered* rather than streamed — the embedding table is read one row per token, not in full. `gguf_btok.py` walks the tensor table and classifies each tensor. For the three 30B models file size overstates by 2–4%; for Gemma 3n, whose Per-Layer Embeddings are a 1.762 GB gathered tensor, it overstates by **64%**. Comparing models on file size systematically mis-ranks anything using sparse or gathered structures.

**The bandwidth denominator is not the datasheet.** The M1 Max is marketed at 400 GB/s, which is the pin rate and unreachable. It is also easy to accidentally measure the 48 MB system-level cache and get a flattering number from a working set that fits in it. `stream_bw.py` sweeps working-set size from below cache to 2 GB and reports the raw largest-size read rate — a measured lower bound, since instrument overhead can only depress it. Two runs gave 336.3 and 343.3 GB/s; this repo uses **340**.

## Hardware

Apple M1 Max, 10-core CPU (8P + 2E), 32-core GPU, 64 GB unified memory, 512-bit bus. macOS 26.6.1 (25G76). All runs on AC power with Low Power Mode off. Benchmark binary built from `llama.cpp` at commit `8cb03844d`.

## Models

All Q4_K quantizations.

| Model | File | Source |
|---|---|---|
| Muse Glimmer 30B | `Muse-Glimmer-30B-KQuant-Dynamic-Q4_K_XL.gguf` | `meta-models/Muse-Glimmer-30B-GGUF` |
| Qwen3-32B | `Qwen3-32B-Q4_K_M.gguf` | Unsloth GGUF conversion |
| Gemma 4 31B | `google_gemma-4-31B-it-Q4_K_M.gguf` | Gemma 4 31B instruction-tuned |
| Gemma 3n E4B | `gemma-3n-E4B-it-Q4_K_M.gguf` | Gemma 3n E4B instruction-tuned |

## Licence

MIT for the scripts. The data is measurement output; use it freely.
