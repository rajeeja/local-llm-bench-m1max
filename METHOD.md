# Method

The protocol these measurements were taken under, and why each choice was made.

## What is being measured

Decode throughput (tokens per second while generating), prefill throughput (tokens per second while reading a prompt), and the fraction of the machine's memory bandwidth each model manages to keep busy.

The last of those is the point. Decode must read every weight in the model to produce every token, so:

```
achieved bandwidth = tok/s × bytes read per token
efficiency         = achieved bandwidth ÷ measured streaming bandwidth
```

Both terms on the right of the first line are measured rather than assumed. `gguf_btok.py` gets the numerator by parsing the tensor table; `stream_bw.py` gets the denominator by streaming a working set far larger than cache.

## The benchmark

```bash
llama-bench -m "$MODEL" -ngl 99 -p 512 -n 128 -d 0 -fa on,off \
            -t 8 -b 2048 -ub 512 -ctk f16 -ctv f16 -lm auto \
            -r 5 --delay 8 --progress -o json
```

| Flag | Why |
|---|---|
| `-ngl 99` | All layers on the GPU. Any CPU offload measures something else entirely. |
| `-p 512` | Prefill over a 512-token prompt. |
| `-n 128` | Decode 128 tokens. Long enough that per-run fixed costs are amortised. |
| `-d 0` | Empty KV cache at the start of each run, so no run inherits another's state. |
| `-fa on,off` | Flash attention both ways, since its benefit is context-length dependent. |
| `-ctk f16 -ctv f16` | Uncompressed KV cache. Quantized KV would change bytes-per-token and confound the roofline. |
| `-r 5` | Five repetitions per cell. Within-window CV is 0.9–2.3%, so more repetitions buy little. |
| `--delay 8` | Idle between repetitions so thermals settle. |

### Synthetic tokens, deliberately

`llama-bench` generates from synthetic input rather than real text. This is correct for the question being asked. Decode speed is set by bytes read per token, which is fixed by architecture and identical for every token regardless of content. What varies with real text — early stopping, tokenizer behaviour, prompt cache hits — are properties of the workload, not the hardware.

The caveat: this measures raw generation speed. It does not measure the wall-clock experience of a reasoning model that emits several hundred thinking tokens before its first visible word. That cost is real and is a property of the model's behaviour.

## Two passes, reversed

Pass 1 runs muse → qwen3 → gemma4 → gemma3n. Pass 2 runs the same four in reverse.

A machine warming up across a pass would bias whichever model runs last. Reversing the order in the second pass makes that bias show up as a systematic pass-1-versus-pass-2 difference rather than hiding inside a single ranking. Every reported figure is the mean of the two passes, and `analyze.py` prints the pass-to-pass spread (`p1-p2%`) beside every result so the disagreement is visible rather than averaged away.

Where that spread exceeds 3%, `analyze.py` flags the cell. In this dataset Gemma 4 is flagged: its two passes differ by 11.7% on `fa=on`. The load sidecars show why — pass 2's Gemma 4 window ran under substantially heavier background load than pass 1's. It is reported as the mean with the spread shown, not silently smoothed.

## Gating

The pre-gate checks two conditions before each model:

- **On AC power.** Sampled twice, because a single `pmset` read raced and reported "not on AC" on a machine that was plugged in.
- **Low Power Mode off.** This caps GPU clocks outright and voids a measurement.

Those are the only two conditions that *invalidate* a run rather than merely shift it.

## Background load is a covariate, not a gate

Background CPU load is recorded, not gated on. A sampler writes foreign CPU usage every three seconds while the benchmark runs, and per-cell statistics land in `data/<model>_<pass>.load.json`:

```json
{"n": 106, "min": 4.1, "median": 22.99, "p90": 31.4, "max": 45.16, "mean": 21.8}
```

"Foreign" excludes `llama-bench`'s own CPU use, which is legitimate work:

```
foreign% = (100 - system_idle%) - bench_cpu% / NCPU
```

Two reasons for recording rather than rejecting. A peak-load threshold is not sample-size invariant — a maximum grows with the number of draws, so a longer window is more likely to be rejected for the same underlying load. And a machine with no background activity is a machine nobody actually uses; throughput under normal desktop load is the number a reader wants.

## The bandwidth denominator

`stream_bw.py` sweeps a GPU working set from 16 MB to 2 GB, timing a read-only reduction (`sum`) and a read-write in-place add.

Straddling the 48 MB system-level cache is the point. Measuring bandwidth with a buffer that fits in cache reports cache bandwidth, which is much higher and irrelevant: decode streams roughly 19 GB per token, some 400× the cache, and reuses nothing.

The raw curve rises with working-set size, which looks like a cache knee and is not one. Fitting `time = overhead + bytes/bandwidth` over the large sizes recovers about 0.3 ms of fixed per-iteration cost — the synchronisation required to time GPU work rather than enqueue time. Subtract it and the curve is flat from 256 MB up, so no knee is resolvable and none is claimed.

**The reported number is the raw measurement at the largest working set**, not the overhead-corrected extrapolation. The extrapolation is a two-parameter fit over a short lever arm and moved by 46 GB/s between two runs. The raw number is a measured lower bound — instrument overhead can only depress it — which makes every efficiency figure conservative.

Two runs at 2 GB: 336.3 and 343.3 GB/s. **340 GB/s** is used throughout.

`stream_bw.py` uses PyTorch MPS, which is not a hand-tuned bandwidth benchmark. It sets a floor on achievable bandwidth, not a ceiling. Since it reports well above measured decode throughput, the gap it identifies is real.

## Bytes per token

`gguf_btok.py` walks the GGUF tensor table and sums only tensors that decode streams in full.

Excluded as **gathered**: `token_embd.weight` and `per_layer_token_embd.weight`. These are lookup tables read one row per token, not multiplied in full.

The exception that must be handled: when a model has **tied embeddings** — no separate `output.weight`, the embedding matrix reused transposed as the output head — then `token_embd` *is* fully streamed for the output projection and must be counted.

Also excluded: GGUF metadata and tokenizer arrays, which are megabytes, scale with vocabulary size, and are read once at load.

| Model | B_tok | File | File overstates |
|---|---|---|---|
| Muse Glimmer | 18.884 GB | 19.654 GB | +4.1% |
| Qwen3-32B | 19.319 GB | 19.762 GB | +2.3% |
| Gemma 4 31B | 19.583 GB | 19.598 GB | +0.1% |
| Gemma 3n E4B | 2.771 GB | 4.539 GB | **+63.8%** |

Both corrections correlate with vocabulary size and with architecture, so using file size does not merely add noise — it tilts a cross-model comparison systematically.

## Kernel-level check

```bash
test-backend-ops perf -o MUL_MAT
```

One q4_K matrix shape (m=4096, k=14336) at batch 1, 8, and 512, to locate the compute/memory crossover empirically rather than by calculation.

| Batch | Time | Throughput | Intensity | Effective GB/s |
|---|---|---|---|---|
| 1 | 157 µs | 0.75 TFLOP/s | 3.6 FLOP/byte | 210 |
| 8 | 868 µs | 1.08 TFLOP/s | 28.4 FLOP/byte | 190 |
| 512 | 12,742 µs | 4.72 TFLOP/s | 1,820 FLOP/byte | 11 |

The ridge point for this machine is 10.4 TFLOP/s ÷ 340 GB/s = 30.6 FLOP/byte. Batch 8 lands at 28.4, right at the crossover, and is the worst of both worlds — neither limit saturated. Theory and measurement agree on where the line is.

This bounds the loss. One isolated kernel reaches 210 GB/s, or 62% of streaming bandwidth; full decode reaches 124, or 36%. So roughly 38% is lost inside the operation itself (dequantization, launch overhead, poor register reuse) and roughly 41% of what remains is lost to everything around it (52–64 sequential layer dispatches per token, norms, attention, synchronisation).

## Memory pressure

`vm_stat` pageout counters are captured at the start and end of each pass. Across the full run they moved from 2,019 to 2,473 — about 7 MB. Nothing was swapping, so no result is contaminated by paging.
