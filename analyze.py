#!/usr/bin/env python3
"""Turn llama-bench JSON + measured B_tok + measured R_gpu into the verdict.

The scoring rule is fixed in code and applied mechanically, so that reading the
result cannot influence how it is scored. See METHOD.md for the rule itself.

Usage:
  analyze.py --rgpu <GB/s> [--dir DIR]
"""
import argparse
import glob
import json
import os
import statistics
import sys

# Measured by gguf_btok.py from the tensor tables. Not file sizes.
B_TOK_GB = {
    "muse": 18.884376576,
    "qwen3": 19.319,
    "gemma4": 19.583,
    # 2.771, not the 4.539 file size: per_layer_token_embd (1.762 GB) is a
    # per-token lookup table, gathered a row at a time, not streamed. Using the
    # file size would overstate B_tok by 63.8%.
    "gemma3n": 2.770880448,
}

ARCH_AGE = {
    "muse": ("muse-glimmer", "~2 weeks"),
    "qwen3": ("qwen3", "~16 months"),
    "gemma4": ("gemma4", "~5 months"),
    "gemma3n": ("gemma3n", "~14 months"),
}

LABEL = {
    "muse": "Muse Glimmer 30B",
    "qwen3": "Qwen3-32B",
    "gemma4": "Gemma 4 31B",
    "gemma3n": "Gemma 3n E4B",
}

# The three size-matched models the rule is scored on. gemma3n is displayed
# alongside them but is NOT one of them: it exists to answer the small-model and
# phone-comparison questions, and it cannot move the A/B/C verdict.
RULE_MODELS = ("muse", "qwen3", "gemma4")
DISPLAY_MODELS = RULE_MODELS + ("gemma3n",)

# Pixel 10 Pro XL, user-reported: 9.74 tok/s decode, 557 ms TTFT.
PHONE_TPS = 9.74
PHONE_TTFT_MS = 557


def load_runs(path):
    """Return {(tag, fa): [tg tok/s per rep]} from one llama-bench JSON file."""
    with open(path) as fh:
        rows = json.load(fh)
    out = {}
    for row in rows:
        # Only the generation rows carry the roofline signal; skip prompt rows.
        if int(row.get("n_gen", 0)) == 0:
            continue
        fa = row.get("flash_attn")
        fa = bool(fa) if fa is not None else None
        samples = row.get("samples_ts")
        if samples:
            ts = list(samples)
        else:
            ts = [float(row["avg_ts"])]
        out.setdefault(fa, []).extend(ts)
    return out


def headline(samples):
    """Median of reps 2..N -- rep 1 absorbs page-cache warmup."""
    usable = samples[1:] if len(samples) > 1 else samples
    med = statistics.median(usable)
    mean = statistics.fmean(usable)
    cv = (statistics.pstdev(usable) / mean * 100) if len(usable) > 1 and mean else 0.0
    return med, cv, len(usable)


def collect(outdir, passname):
    res = {}
    for path in sorted(glob.glob(os.path.join(outdir, f"*_{passname}.json"))):
        tag = os.path.basename(path).rsplit(f"_{passname}.json", 1)[0]
        try:
            res[tag] = load_runs(path)
        except Exception as exc:
            print(f"  ! {tag}: {type(exc).__name__}: {exc}", file=sys.stderr)
    return res


def verdict(M, Q, G):
    """Scoring rule. Percentages of R_gpu."""
    if Q is None or G is None or M is None:
        return "INCOMPLETE", "Not all three models produced a number."
    spread = max(M, Q, G) - min(M, Q, G)
    if Q <= 35 and spread <= 8:
        return "A", (
            "llama.cpp Metal is inefficient here for every model. Post stands and "
            "gets stronger: measured denominator, two controls, per-op numbers."
        )
    if Q >= 55 and G >= 55 and M <= 35:
        return "B", (
            "Dense kernels extract most of the bandwidth; the GDN path does not. "
            "Rewrite to 'new architecture, unoptimized kernels' -- not 'backend "
            "maturity in general'. Drop the 15 tok/s generalization."
        )
    if Q >= 55 and G <= 40 and M <= 35:
        return "C", (
            "Recency, not exoticism, predicts kernel efficiency. Rewrite as a "
            "maturity curve, and state the falsifiable prediction: same hardware "
            "gets faster as kernels age."
        )
    if 35 < Q < 55:
        return "INDETERMINATE", (
            f"Q={Q:.1f}% falls in the dead band (35-55%). Do not "
            "force a verdict. Report the interval and escalate to MUL_MAT to "
            "separate kernel cost from graph-dispatch cost."
        )
    return "UNCLASSIFIED", (
        f"M={M:.1f}% Q={Q:.1f}% G={G:.1f}% matches no branch of the rule. "
        "Report as-is rather than inventing a rule after the fact."
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rgpu", type=float, required=True, help="measured GB/s")
    ap.add_argument("--dir", default="data")
    ap.add_argument("--spec", type=float, default=400.0)
    args = ap.parse_args()

    passes = {}
    for p in ("pass1", "pass2"):
        got = collect(args.dir, p)
        if got:
            passes[p] = got

    if not passes:
        sys.exit("no *_pass*.json found in " + args.dir)

    print(f"\nR_gpu = {args.rgpu:.1f} GB/s (measured)   spec = {args.spec:.0f} GB/s\n")

    # Per fa setting, per model, per pass
    combined = {}
    for fa in (True, False):
        rows = []
        for tag in DISPLAY_MODELS:
            if B_TOK_GB.get(tag) is None:
                continue
            per_pass = []
            for p, data in passes.items():
                if tag in data and fa in data[tag]:
                    med, cv, n = headline(data[tag][fa])
                    per_pass.append((p, med, cv, n))
            if not per_pass:
                continue
            tps = statistics.fmean(m for _, m, _, _ in per_pass)
            bw = tps * B_TOK_GB[tag]
            pct = 100 * bw / args.rgpu
            pct_spec = 100 * bw / args.spec
            worst_cv = max(c for _, _, c, _ in per_pass)
            if len(per_pass) == 2:
                a, b = per_pass[0][1], per_pass[1][1]
                repro = 100 * abs(a - b) / ((a + b) / 2)
            else:
                repro = None
            rows.append((tag, tps, bw, pct, pct_spec, worst_cv, repro))
            if tag in RULE_MODELS:
                combined.setdefault(fa, {})[tag] = pct

        if not rows:
            continue
        print(f"--- flash_attn = {'on' if fa else 'off'} ---")
        print(f"{'model':<18} {'arch':<14} {'age':<11} {'tok/s':>7} {'GB/s':>7} "
              f"{'%R_gpu':>7} {'%spec':>7} {'CV%':>5} {'p1-p2%':>7}")
        for tag, tps, bw, pct, pct_spec, cv, repro in rows:
            arch, age = ARCH_AGE[tag]
            r = f"{repro:.1f}" if repro is not None else "-"
            flag = "" if (repro is None or repro <= 3) else "  <-- >3%, NOT REPRODUCIBLE"
            print(f"{LABEL[tag]:<18} {arch:<14} {age:<11} {tps:>7.2f} {bw:>7.1f} "
                  f"{pct:>7.1f} {pct_spec:>7.1f} {cv:>5.1f} {r:>7}{flag}")
        print()

    # Verdict on the fa setting that has all three, preferring on.
    for fa in (True, False):
        got = combined.get(fa, {})
        if len(got) == 3:
            v, why = verdict(got.get("muse"), got.get("qwen3"), got.get("gemma4"))
            print("=" * 72)
            print(f"VERDICT ({'fa=on' if fa else 'fa=off'}): {v}")
            print("=" * 72)
            print(why)
            break
    else:
        print("Not enough data for a verdict yet.")

    # Phone comparison. Outside the decision rule.
    g3n = []
    for data in passes.values():
        for fa in (True, False):
            if "gemma3n" in data and fa in data["gemma3n"]:
                g3n.append(headline(data["gemma3n"][fa])[0])
    if g3n and B_TOK_GB.get("gemma3n"):
        mac = max(g3n)
        print("=" * 72)
        print("PHONE COMPARISON (outside the decision rule)")
        print("=" * 72)
        print(f"Gemma 3n E4B, same model both sides:")
        print(f"  M1 Max (this run)     {mac:6.2f} tok/s")
        print(f"  Pixel 10 Pro XL       {PHONE_TPS:6.2f} tok/s   (user-reported)")
        print(f"  ratio                 {mac / PHONE_TPS:6.2f}x")
        print(f"\nB_tok = {B_TOK_GB['gemma3n']:.3f} GB -> Mac reaches "
              f"{100 * mac * B_TOK_GB['gemma3n'] / args.rgpu:.1f}% of R_gpu here.")
        print("Phone bandwidth is NOT measured -- do not quote a phone %roofline.")

    if len(passes) < 2:
        print("\nNOTE: only one pass present. The 3% reproducibility bound -- which "
              "doubles as the thermal control -- is unverified until pass 2 runs.")


if __name__ == "__main__":
    main()
