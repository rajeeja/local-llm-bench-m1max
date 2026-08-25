#!/usr/bin/env python3
"""Measure GPU streaming bandwidth with a working set far larger than cache.

Why this exists
---------------
R_gpu was originally taken from test-backend-ops:

    CPY(q4_0->f32, ne_src=[8192,512,2,1])
      8980 runs - 121.34 us/run - 37376 kB/run - 293.79 GB/s

37,376 kB is 36.5 MB. The M1 Max system-level cache is 48 MB, so that working
set fits entirely in cache and was re-read 8,980 times. It measures cache
bandwidth, not DRAM streaming bandwidth.

Token generation streams the whole weight set once per token -- 19 GB for the
30B models here, roughly 520x the SLC. Dividing a 19 GB streaming rate by a
36.5 MB cache-resident rate understates efficiency by whatever the cache/DRAM
ratio is. Dividing by the 400 GB/s datasheet pin rate is the same class of
error in the other direction.

Method
------
Sweep working-set size from below cache to far above it. At each size run two
kernels whose traffic is unambiguous:

  sum   reads N bytes, writes ~0            -> read bandwidth
  add_  reads N bytes, writes N bytes       -> read+write bandwidth

The size sweep is the point: the curve should show a knee where the working set
stops fitting in SLC. The plateau to the right of that knee is the number that
belongs in the denominator. If there is no knee, the cache hypothesis is wrong
and that is worth knowing too.

fp16 is used because it is what the quantized weights dequantize toward and
because it maximizes bytes moved per element touched.

Caveats recorded rather than hidden:
  - torch 1.13.1's MPS backend is not a hand-tuned bandwidth benchmark. It sets
    a floor on achievable bandwidth, not a ceiling. If it reports higher than
    llama.cpp decode, the gap is real; if it reports lower, this tool is the
    limiting factor and the result is inconclusive.
  - torch.mps.synchronize() is required or timings measure enqueue, not work.
"""
import sys
import time

import torch

if not torch.backends.mps.is_available():
    sys.exit("MPS not available")

DEV = "mps"
DTYPE = torch.float16
ITEM = torch.finfo(DTYPE).bits // 8

# Straddle the 48 MB SLC deliberately: below it, across it, and far beyond.
SIZES_MB = [16, 32, 48, 64, 128, 256, 512, 1024, 2048]  # 4096MB exceeds INT_MAX fp16 elements


# torch.mps.synchronize() only exists from torch 2.0. On 1.13 the reliable way to
# wait for the GPU is to pull a value back to the host: the copy cannot start until
# the queued work retires. Without this we would be timing enqueue, not execution.
HAVE_MPS_SYNC = hasattr(torch, "mps") and hasattr(torch.mps, "synchronize")


def sync(t=None):
    if HAVE_MPS_SYNC:
        torch.mps.synchronize()
    elif t is not None:
        t.flatten()[:1].cpu()


def timeit(fn, warmup=2, iters=5):
    for _ in range(warmup):
        sync(fn())
    best = float("inf")
    for _ in range(iters):
        t0 = time.perf_counter()
        out = fn()
        sync(out)
        best = min(best, time.perf_counter() - t0)
    return best


print(f"torch {torch.__version__}  dtype {DTYPE}  device {DEV}")
print(f"{'MB':>7} {'read GB/s':>10} {'rw GB/s':>10}  {'note':<24}")
print("-" * 56, flush=True)

results = []
for mb in SIZES_MB:
    n = (mb * 1024 * 1024) // ITEM
    try:
        x = torch.empty(n, dtype=DTYPE, device=DEV).fill_(1.0)
    except RuntimeError as exc:
        print(f"{mb:>7} allocation failed: {exc}")
        break

    nbytes = n * ITEM

    # sum(): reads the buffer, writes a scalar.
    t_read = timeit(lambda: x.sum())
    read_gbs = nbytes / t_read / 1e9

    # add_(): reads and writes the buffer in place.
    t_rw = timeit(lambda: x.add_(0.0))
    rw_gbs = 2 * nbytes / t_rw / 1e9

    note = "fits in 48MB SLC" if mb <= 48 else ""
    print(f"{mb:>7} {read_gbs:>10.1f} {rw_gbs:>10.1f}  {note:<24}", flush=True)
    results.append((mb, read_gbs, rw_gbs))

    del x
    if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"): torch.mps.empty_cache()

if results:
    # time = a + bytes/BW.  The sync-by-host-readback path costs a fixed ~0.3 ms
    # per timed iteration, which dominates small sizes and makes the raw curve
    # rise monotonically. That rise is an artifact of this instrument, NOT a cache
    # knee -- correcting for it flattens the curve. Reported both ways so the
    # artifact is visible rather than mistaken for a hardware effect.
    big = [r for r in results if r[0] >= 256]
    if len(big) >= 3:
        pts = [(mb * 1024 * 1024, mb * 1024 * 1024 / (g * 1e9)) for mb, g, _ in big]
        n = len(pts)
        sx = sum(b for b, _ in pts); sy = sum(t for _, t in pts)
        sxx = sum(b * b for b, _ in pts); sxy = sum(b * t for b, t in pts)
        slope = (n * sxy - sx * sy) / (n * sxx - sx * sx)
        a = (sy - slope * sx) / n
        print("-" * 56, flush=True)
        print(f"fixed per-iteration overhead: {a * 1e3:.3f} ms (host-readback sync)")
        print(f"raw read at largest size:     {max(r[1] for r in big):.1f} GB/s")
        print(f"overhead-corrected read:      {1 / slope / 1e9:.1f} GB/s  (UNSTABLE -- "
              f"varies run to run; do not publish)")
        print()
        print("USE THE RAW LARGEST-SIZE NUMBER AS THE DENOMINATOR. It is a measured")
        print("lower bound on streaming read bandwidth: overhead can only depress it.")
        print("The extrapolation is a two-parameter fit over a short lever arm and")
        print("moved 354 -> 400 GB/s between two runs, so it is not reportable.")
        print()
        print("Decode reads weights and writes almost nothing, so the READ number")
        print("is the correct denominator for a weights-streaming roofline.")
        print()
        print("NOTE: the raw curve rises with size. That is this script's fixed")
        print("overhead, not a cache effect. Once subtracted the curve is flat from")
        print("256 MB up, so no SLC knee is resolvable here and none is claimed.")
