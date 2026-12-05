#!/bin/sh
# KV workload matrix for the reference machine.
#
#   ops     : every operation on the Llama-3-8B-shaped geometry (256 MiB pool)
#   patterns: sequential / strided / random block order for the same operation
#   dtype   : fp16 vs fp32 storage at identical geometry
#   threads : worker scaling for the scan
#
# Every run validates itself against the single-threaded reference and records the
# reference cost separately from the measured repetitions.
set -eu

BIN=${1:-./build/uma-bench}
OUT=${2:-samples/kv}
PROFILE=${3:-experiments/kv_profiles/llama3_8b_4k.json}
REPS=${REPS:-10}
WARMUP=${WARMUP:-3}

run() {
    label=$1; shift
    echo "== $label"
    "$BIN" kv --profile "$PROFILE" --out "$OUT" --force \
        --name "$label" --repetitions "$REPS" --warmup "$WARMUP" "$@" >/dev/null
}

for op in scan scoring topk gather compact quant metadata; do
    run "llama3-8b-4k--$op" --op "$op" --threads 8
done

for access in sequential strided random; do
    run "llama3-8b-4k--scan--$access" --op scan --access "$access" --stride-blocks 4 --threads 8
done

run "llama3-8b-4k--scan--fp32" --op scan --dtype fp32 --threads 8

for threads in 1 2 4 8; do
    run "llama3-8b-4k--scan--t$threads" --op scan --threads "$threads"
done

echo
echo "results in $OUT"
echo "  PYTHONPATH=python python3 -m uma_membench kv-summary $OUT"
echo "  PYTHONPATH=python python3 -m uma_membench kv-plot $OUT --kind ops --out $OUT/ops.png"
