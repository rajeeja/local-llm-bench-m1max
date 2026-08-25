#!/bin/bash
# Benchmark pass runner.
#
# Usage: run_pass.sh <pass1|pass2> [model ...]
#   pass1 -> muse, qwen3, gemma4, gemma3n
#   pass2 -> gemma3n, gemma4, qwen3, muse   (reverse order = the thermal control)
#
# PROTOCOL: background load is a COVARIATE, not a rejection criterion.
#
# Every measurement window is kept. A sampler runs alongside the benchmark and
# writes its stats to a sidecar .load.json per cell, so throughput can be reported
# as a function of the load it ran under. Rejecting windows on a peak-load
# threshold would not be sample-size invariant -- a max grows with the number of
# draws -- and it would measure a quiet machine that no actual user has.
#
# "Foreign" load excludes llama-bench's own CPU use, which is legitimate work:
#
#   foreign% = (100 - system_idle%) - bench_cpu% / NCPU
#
# The pre-gate is now power state only. Power state genuinely invalidates a
# measurement (Low Power Mode caps GPU clocks); background load merely shifts it,
# and shifting it is now the thing being measured.

set -u

PASS="${1:?usage: run_pass.sh <pass1|pass2> [model ...]}"
BIN="${BIN:-$HOME/src/llamacpp-head/build-A/bin/llama-bench}"
OUT="${OUT:-$(cd "$(dirname "$0")" && pwd)/data}"
MUSE="$HOME/Models/Muse-Glimmer-30B-GGUF/Muse-Glimmer-30B-KQuant-Dynamic-Q4_K_XL.gguf"
QWEN="$HOME/Models/Qwen3-32B-GGUF/Qwen3-32B-Q4_K_M.gguf"
GEMMA="$HOME/Models/gemma-4-31B-it-GGUF/google_gemma-4-31B-it-Q4_K_M.gguf"
GEMMA3N="$HOME/Models/gemma-3n-E4B-it-GGUF/gemma-3n-E4B-it-Q4_K_M.gguf"

NCPU=$(sysctl -n hw.ncpu)

# --delay is pure sleep for thermal settling, and the reverse-order pass 2 already
# controls for thermal drift, so it is kept short. Within-window CV is 0.9-2.3%,
# so -r 5 loses little: the variance that matters is between windows, not inside
# them.
REPS=${REPS:-5}
DELAY=${DELAY:-8}

case "$PASS" in
  pass1) ORDER=("muse:$MUSE" "qwen3:$QWEN" "gemma4:$GEMMA" "gemma3n:$GEMMA3N") ;;
  pass2) ORDER=("gemma3n:$GEMMA3N" "gemma4:$GEMMA" "qwen3:$QWEN" "muse:$MUSE") ;;
  *) echo "bad pass: $PASS" >&2; exit 2 ;;
esac

# Optional model filter, so an aborted pass can resume without re-running models
# that already completed. Order within the pass is preserved either way.
if [ "$#" -gt 1 ]; then
  shift
  WANT=" $* "
  FILTERED=()
  for pair in "${ORDER[@]}"; do
    case "$WANT" in *" ${pair%%:*} "*) FILTERED+=("$pair") ;; esac
  done
  ORDER=("${FILTERED[@]}")
  echo "subset: ${ORDER[*]%%:*}"
fi

loadavg() { uptime | sed 's/.*load averages: *//' | awk '{print $1}'; }

# Power state only. This is the one condition that voids a measurement outright
# rather than shifting it: Low Power Mode caps GPU clocks.
pre_gate() {
  local who="$1" fail=0

  # Sampled twice: a single pmset read raced and reported "not on AC" on a machine
  # that was plugged in and reading 100%/charged a moment later.
  if ! pmset -g batt | grep -q "AC Power"; then
    sleep 3
    pmset -g batt | grep -q "AC Power" \
      || { echo "GATE FAIL [$who]: not on AC (two consecutive reads)" >&2; fail=1; }
  fi

  local lpm
  lpm=$(pmset -g | awk '/lowpowermode/{print $2}')
  [ "$lpm" = "0" ] || { echo "GATE FAIL [$who]: lowpowermode=$lpm" >&2; fail=1; }

  [ "$fail" -eq 0 ] || return 1
  local pct
  pct=$(pmset -g batt | grep -o '[0-9]\+%' | tr -d '%')
  echo "pre-gate ok [$who]: AC, lpm=0, batt=${pct}% (loadavg=$(loadavg), informational)"
}

# Samples foreign CPU load every ~5s while $1 (a pid) lives. One line per sample:
#   <unix_seconds> <system_idle%> <bench_cpu%> <foreign%>
sampler() {
  local pid="$1" trace="$2"
  : > "$trace"
  while kill -0 "$pid" 2>/dev/null; do
    local raw idle bench
    raw=$(top -l 2 -s 2 -pid "$pid" -stats pid,cpu -n 5 2>/dev/null \
          | grep -E 'CPU usage|^ *[0-9]+ +[0-9.]+ *$' | tail -2)
    idle=$(printf '%s\n' "$raw" | grep 'CPU usage' | grep -oE '[0-9.]+% idle' | grep -oE '[0-9.]+')
    bench=$(printf '%s\n' "$raw" | grep -vE 'CPU usage' | awk '{print $2}')
    [ -n "${idle:-}" ] || continue
    awk -v t="$(date -u +%s)" -v i="$idle" -v b="${bench:-0}" -v n="$NCPU" \
        'BEGIN{printf "%d %.2f %.1f %.2f\n", t, i, b, (100-i)-(b/n)}' >> "$trace"
    sleep 3
  done
}

# Reads a trace, writes <out>.load.json, echoes a one-line human summary.
# Python, not awk: quantiles need a sort and macOS awk has no asort().
trace_stats() {
  python3 -c "
import sys, json, statistics
trace, dest = sys.argv[1], sys.argv[2]
try:
    v = [float(l.split()[3]) for l in open(trace) if l.strip()]
except OSError:
    v = []
if v:
    s = sorted(v)
    p = lambda q: s[min(len(s) - 1, int(q * len(s)))]
    d = {'n': len(v), 'min': round(min(v), 2), 'median': round(statistics.median(v), 2),
         'p90': round(p(0.90), 2), 'max': round(max(v), 2),
         'mean': round(statistics.fmean(v), 2)}
else:
    d = {'n': 0, 'min': 0, 'median': 0, 'p90': 0, 'max': 0, 'mean': 0}
json.dump(d, open(dest, 'w'), indent=2)
print(f\"n={d['n']} median={d['median']}% p90={d['p90']}% max={d['max']}%\")
" "$1" "$2"
}

mkdir -p "$OUT" "$OUT/discarded"

vm_stat | awk '/[Pp]ageouts/{print}' > "$OUT/vmstat_${PASS}_start.txt"

echo "=== $PASS | $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
echo "binary: $BIN"
echo "protocol: load recorded, not gated"
echo "reps: $REPS   delay: ${DELAY}s   ncpu: $NCPU"
git -C "$(dirname "$BIN")/../.." rev-parse HEAD 2>/dev/null | sed 's/^/HEAD: /' || true

for pair in "${ORDER[@]}"; do
  tag=${pair%%:*}
  m=${pair#*:}

  [ -f "$m" ] || { echo "MISSING MODEL [$tag]: $m" >&2; exit 1; }

  pre_gate "$tag" || { echo "aborting $PASS at $tag" >&2; exit 1; }

  echo "--- $tag | $(date -u +%H:%M:%SZ) ---"
  json="$OUT/${tag}_${PASS}.json"
  trace="$OUT/${tag}_${PASS}.trace"
  load="$OUT/${tag}_${PASS}.load.json"

  "$BIN" -m "$m" -ngl 99 -p 512 -n 128 -d 0 -fa on,off -t 8 \
         -b 2048 -ub 512 -ctk f16 -ctv f16 -lm auto \
         -r "$REPS" --delay "$DELAY" --progress -o json \
       > "$json" 2> "$OUT/${tag}_${PASS}.stderr" &
  bench_pid=$!

  sampler "$bench_pid" "$trace" &
  samp_pid=$!

  wait "$bench_pid"; rc=$?
  kill "$samp_pid" 2>/dev/null; wait "$samp_pid" 2>/dev/null

  if [ $rc -ne 0 ]; then
    echo "FAILED [$tag] rc=$rc -- see $OUT/${tag}_${PASS}.stderr" >&2
    tail -20 "$OUT/${tag}_${PASS}.stderr" >&2
    exit 1
  fi

  echo "ok [$tag] -> $json   (load: $(trace_stats "$trace" "$load"))"
done

vm_stat | awk '/[Pp]ageouts/{print}' > "$OUT/vmstat_${PASS}_end.txt"

echo "=== $PASS complete | $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
echo "pageouts start: $(cat "$OUT/vmstat_${PASS}_start.txt")"
echo "pageouts end:   $(cat "$OUT/vmstat_${PASS}_end.txt")"
