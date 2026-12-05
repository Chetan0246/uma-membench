#!/bin/sh
# Controlled contention matrix for the reference machine.
#
# Design (see docs/contention_methodology.md):
#   A. CPU thread sweep        - does more CPU pressure change the interference?
#   B. Access-pattern matrix   - sequential vs random on either side
#   C. GPU working-set sizes   - carveout/L3-resident vs DRAM-sized GPU footprint
#   D. Latency stream          - pointer chase instead of throughput
#
# Every scenario runs the conditions {cpu_only, gpu_only, concurrent} in a randomised
# order with a recorded seed, repeatedly (`--sets`), with a cooldown between
# conditions. Workload definitions are identical between a baseline and its
# concurrent counterpart: only the start gate differs.
set -eu

BIN=${1:-./build/uma-bench}
OUT=${2:-samples/contention}
REPS=${REPS:-10}
WARMUP=${WARMUP:-3}
COOL=${COOL:-800}

run() {
    scenario=$1; shift
    echo "== $scenario"
    "$BIN" contention --scenario "$scenario" --out "$OUT/$scenario" \
        --repetitions "$REPS" --warmup "$WARMUP" --cooldown-ms "$COOL" --force "$@" >/dev/null
}

# A. CPU thread sweep, identical GPU load.
for threads in 1 4 8; do
    run "threads${threads}-seq-cpu__seq-gpu" \
        --cpu-workload sequential-read --cpu-size 64MiB --threads "$threads" \
        --gpu-workload strided-read --gpu-size 64MiB --gpu-stride 8B \
        --sets 2 --order-seed 11
done

# B. Access-pattern matrix at 4 CPU threads.
run "random-cpu__seq-gpu" \
    --cpu-workload random-read --cpu-size 64MiB --cpu-stride 64B --threads 4 \
    --gpu-workload strided-read --gpu-size 64MiB --gpu-stride 8B \
    --sets 2 --order-seed 23

run "seq-cpu__random-gpu" \
    --cpu-workload sequential-read --cpu-size 64MiB --threads 4 \
    --gpu-workload random-read --gpu-size 64MiB --gpu-stride 64B \
    --sets 2 --order-seed 31

# C. GPU working-set size: 16 MiB (L3-sized) vs 256 MiB (DRAM-sized).
for gpu_size in 16MiB 256MiB; do
    run "threads4-seq-cpu__seq-gpu-${gpu_size}" \
        --cpu-workload sequential-read --cpu-size 64MiB --threads 4 \
        --gpu-workload strided-read --gpu-size "$gpu_size" --gpu-stride 8B \
        --sets 1 --order-seed 41
done

# D. Latency stream under GPU load.
run "latency-cpu__seq-gpu" \
    --cpu-workload pointer-chase --cpu-size 64MiB --cpu-stride 64B --threads 1 \
    --gpu-workload strided-read --gpu-size 64MiB --gpu-stride 8B \
    --sets 2 --order-seed 53

echo
echo "results in $OUT (one directory per scenario)"
echo "  PYTHONPATH=python python3 -m uma_membench contention-summary $OUT/threads4-seq-cpu__seq-gpu"
echo "  PYTHONPATH=python python3 -m uma_membench contention-matrix  $OUT --out-csv $OUT/matrix.csv"
echo "  PYTHONPATH=python python3 -m uma_membench contention-plot    $OUT/threads4-seq-cpu__seq-gpu --kind ratios --out $OUT/ratios.png"
