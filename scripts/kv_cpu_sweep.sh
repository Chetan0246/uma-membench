#!/bin/sh
# M4.4 KV size x selectivity sweep, pinned to physical cores.
#
# All seven operations across token counts {256,1024,4096,16384,32768,65536} and
# selectivities {0.01,0.05,0.10,0.25,0.50}. Combinations whose working set exceeds the
# memory budget are skipped by the tool itself (it prints which ones and why) - nothing is
# silently shrunk to fit.
#
# Selectivity only applies to the selective operations (topk, gather, compact, quant); for
# the others the tool runs one configuration per token count and says so.
set -eu

BIN=${1:-./build/uma-bench}
OUT=${2:-samples/kv-sweep}
PROFILE=${3:-experiments/kv_profiles/llama3_8b_4k.json}
TOKENS=${TOKENS:-256,1024,4096,16384,32768,65536}
SELECTIVITY=${SELECTIVITY:-0.01,0.05,0.10,0.25,0.50}
REPS=${REPS:-10}
WARMUP=${WARMUP:-3}

for op in scan scoring topk gather compact quant metadata; do
    echo "== $op"
    "$BIN" kv --profile "$PROFILE" --op "$op" --dtype fp16 --fp16-conv auto \
        --pin physical --threads 8 --warmup "$WARMUP" --repetitions "$REPS" \
        --sweep-tokens "$TOKENS" --sweep-selectivity "$SELECTIVITY" \
        --out "$OUT/$op" --force >/dev/null
done

echo
echo "results in $OUT (one directory per operation, each with kv-sweep-summary.csv)"
echo "  python3 analysis/analyze.py --input $OUT --output reports/kv-sweep"
