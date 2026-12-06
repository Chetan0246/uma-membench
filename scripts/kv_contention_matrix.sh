#!/bin/sh
# KV contention matrix (M6): a KV operation as the primary stream against a sustained
# memory aggressor on the other engine of the same UMA die.
#
#   CPU KV ops vs GPU aggressor : the CPU-executed ops, with a sequential-read or
#                                 random-read background (64 MiB sustained streaming)
#   GPU KV ops vs CPU aggressor : the five ops with a device kernel, pinned 4/8-thread
#                                 sequential-read / random-read background
#   points                      : cache-fit (1024 tokens) and DRAM-bound (16384 tokens),
#                                 selectivity 5 % and 25 %
#
# Every condition set runs primary_only / aggressor_only / concurrent in randomised order,
# SETS times with a cooldown, and every KV pass is reference-verified before metadata.json
# is written.
#
# Non-negotiable: the GPU device is selected explicitly (--vulkan-device 0) and the run
# aborts if that device is not the AMD integrated GPU. llvmpipe numbers are never recorded.
#
# Memory: the 16384-token pool is 1 GiB, so staged mode (which duplicates device and
# staging copies) is used only at 1024 tokens; the DRAM point runs zero-copy.
#
# Grid overrides (used by the smoke run): TOKENS, SELECTIVITIES, AGGRESSORS, OPS, GPU_OPS.
set -eu

BIN=${1:-./build/uma-bench}
OUT=${2:-results/kv_contention}
PROFILE=${3:-experiments/kv_profiles/llama3_8b_4k.json}
SETS=${SETS:-3}
COOLDOWN_MS=${COOLDOWN_MS:-1000}
REPS=${REPS:-10}
WARMUP=${WARMUP:-3}
DEVICE=${DEVICE:-0}
GPU_AGGRESSOR_MIB=${GPU_AGGRESSOR_MIB:-64}
CPU_AGGRESSOR_MIB=${CPU_AGGRESSOR_MIB:-256}
CPU_AGGRESSOR_THREADS=${CPU_AGGRESSOR_THREADS:-8}
TOKENS=${TOKENS:-"1024 16384"}
SELECTIVITIES=${SELECTIVITIES:-"0.05 0.25"}
AGGRESSORS=${AGGRESSORS:-"sequential-read random-read"}
OPS=${OPS:-"scan scoring topk gather compact quant metadata"}
GPU_OPS=${GPU_OPS:-"scan scoring gather compact quant"}
STAGED=${STAGED:-1}

mkdir -p "$OUT"

# ---- device guard ---------------------------------------------------------
# The device name is what the probe recorded, not what the flag asked for.
DEVICE_LINE=$("$BIN" --print-hardware | awk -F': ' '/^vulkan / {print $2; exit}')
case "$DEVICE_LINE" in
    *[Rr][Aa][Dd][Vv]*|*Radeon*) ;;
    *)
        echo "refusing to measure: selected Vulkan device is not the AMD integrated GPU" >&2
        echo "  probe said: ${DEVICE_LINE:-<nothing>}" >&2
        echo "  (llvmpipe / CPU fallback is never used for paper measurements)" >&2
        exit 3
        ;;
esac
echo "GPU device: $DEVICE_LINE (explicit index $DEVICE)"

run() {
    label=$1; shift
    echo "== $label"
    # One directory per scenario: each set writes its own contention.json/CSVs, so a
    # matrix never overwrites the previous scenario's report.
    "$BIN" contention --out "$OUT/$label" --force --scenario "$label" \
        --sets "$SETS" --cooldown-ms "$COOLDOWN_MS" \
        --repetitions "$REPS" --warmup "$WARMUP" \
        --pin physical --vulkan-device "$DEVICE" "$@" >/dev/null
}

# ---- CPU KV primary stream vs GPU aggressor -------------------------------
for tokens in $TOKENS; do
    for sel in $SELECTIVITIES; do
        for aggressor in $AGGRESSORS; do
            for op in $OPS; do
                run "kv-${op}-cpu-t${tokens}-sel${sel}__${aggressor}-gpu" \
                    --kv-op "$op" --kv-profile "$PROFILE" --kv-tokens "$tokens" \
                    --kv-selectivity "$sel" --kv-backend cpu \
                    --gpu-workload "$aggressor" --gpu-size "${GPU_AGGRESSOR_MIB}MiB"
            done
        done
    done
done

# ---- GPU KV primary stream vs CPU aggressor -------------------------------
for tokens in $TOKENS; do
    for sel in $SELECTIVITIES; do
        for aggressor in $AGGRESSORS; do
            for op in $GPU_OPS; do
                run "kv-${op}-gpu-t${tokens}-sel${sel}__${aggressor}-cpu" \
                    --kv-op "$op" --kv-profile "$PROFILE" --kv-tokens "$tokens" \
                    --kv-selectivity "$sel" --kv-backend gpu --gpu-memory zero-copy \
                    --cpu-workload "$aggressor" --cpu-size "${CPU_AGGRESSOR_MIB}MiB" \
                    --threads "$CPU_AGGRESSOR_THREADS"
            done
        done
    done
done

# Staged mode only at the cache-fit point (memory cap on a 13.7 GiB UMA host).
if [ "$STAGED" = "1" ]; then
    for sel in $SELECTIVITIES; do
        for aggressor in $AGGRESSORS; do
            for op in $GPU_OPS; do
                run "kv-${op}-gpu-staged-t1024-sel${sel}__${aggressor}-cpu" \
                    --kv-op "$op" --kv-profile "$PROFILE" --kv-tokens 1024 \
                    --kv-selectivity "$sel" --kv-backend gpu --gpu-memory staged \
                    --cpu-workload "$aggressor" --cpu-size "${CPU_AGGRESSOR_MIB}MiB" \
                    --threads "$CPU_AGGRESSOR_THREADS"
            done
        done
    done
fi

echo
echo "results in $OUT (one directory per scenario)"
echo "  analysis: python3 analysis/analyze.py --input $OUT --output reports/kv_contention"
