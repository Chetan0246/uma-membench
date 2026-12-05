#!/bin/sh
# Reproducible working-set sweep: one experiment per size per workload.
# Usage: scripts/sweep.sh [binary] [outdir] [sizes...]
# Every run is an independent, self-describing experiment, so a partial sweep is
# still valid data.
set -eu

BIN=${1:-./build/uma-bench}
OUT=${2:-results}
shift 2 2>/dev/null || true
SIZES=${*:-32KiB 1MiB 16MiB 256MiB}

for workload in sequential-read random-read pointer-chase; do
    echo "== $workload"
    "$BIN" cpu --workload "$workload" --threads 1 --repetitions 10 \
        --out "$OUT" --sweep "$(echo "$SIZES" | tr ' ' ',')" \
        --experiment-id "sweep-$workload" >/dev/null
done

echo
echo "results in $OUT — analyse with:"
echo "  PYTHONPATH=python python3 -m uma_membench verify $OUT"
echo "  PYTHONPATH=python python3 -m uma_membench plot $OUT --metric effective_bandwidth_gbps --out bw.png"
echo "  PYTHONPATH=python python3 -m uma_membench plot $OUT --metric latency_ns_per_access --out lat.png"
