#!/bin/sh
# Full paper dataset for UMA-KVScope (M4 + M5 + M6) on the reference machine.
#
#   scripts/run_paper_dataset.sh <out_dir>            # full dataset (hours)
#   scripts/run_paper_dataset.sh <out_dir> --smoke    # fast end-to-end check (minutes)
#
# Order: GPU baseline -> CPU peak baseline -> M4 CPU KV sweep -> M5 Vulkan KV sweep ->
#        M6 KV contention matrix.
#
# The power/thermal state is *recorded*, never assumed: if the machine is on battery or the
# governor is `powersave`, the run warns loudly and continues (the numbers carry the state
# in their metadata). Nothing here fabricates a condition it cannot observe.
#
# Guru rule enforced: the Vulkan device is chosen explicitly (--vulkan-device 0) and the
# script aborts when that device is not the AMD integrated GPU (llvmpipe is never measured).
set -eu

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

BIN=${BIN:-./build/uma-bench}
OUT=${1:-results/paper_dataset}
MODE=${2:-}
PROFILE=${PROFILE:-experiments/kv_profiles/llama3_8b_4k.json}
SETS=${SETS:-3}
COOLDOWN_MS=${COOLDOWN_MS:-1000}
REPS=${REPS:-10}
WARMUP=${WARMUP:-3}

if [ "$MODE" = "--smoke" ]; then
    REPS=${SMOKE_REPS:-3}
    WARMUP=${SMOKE_WARMUP:-1}
    SETS=${SMOKE_SETS:-3}
    COOLDOWN_MS=${SMOKE_COOLDOWN_MS:-0}
    TOKENS=${TOKENS:-"256 1024 4096"}
    SELECTIVITIES=${SELECTIVITIES:-"0.05 0.25"}
else
    TOKENS=${TOKENS:-"256 1024 4096 16384 32768 65536"}
    SELECTIVITIES=${SELECTIVITIES:-"0.01 0.05 0.10 0.25 0.50"}
fi

mkdir -p "$OUT"
LOG="$OUT/run_paper_dataset.log"
: > "$LOG"
log() { echo "$@" | tee -a "$LOG"; }
warn() { echo "WARNING: $*" | tee -a "$LOG" >&2; }

# ---- environment record ---------------------------------------------------
{
    echo "== UMA-KVScope paper dataset"
    echo "date_utc        : $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "kernel          : $(uname -r)"
    echo "git_commit      : $(git rev-parse HEAD 2>/dev/null || echo unknown)"
    echo "git_dirty       : $(git status --porcelain 2>/dev/null | wc -l) modified file(s)"
    echo "binary          : $(readlink -f "$BIN")"
    echo "governor        : $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo unavailable)"
    echo "epp             : $(cat /sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference 2>/dev/null || echo unavailable)"
    echo "mode            : ${MODE:-full}"
    echo "tokens          : $TOKENS"
    echo "selectivities   : $SELECTIVITIES"
    echo "sets / cooldown : $SETS / ${COOLDOWN_MS} ms"
} >> "$LOG"
log "$(sed -n '2,10p' "$LOG")"

# ---- AC power / governor checks (recorded, never faked) -------------------
POWER_STATE="unknown"
for supply in /sys/class/power_supply/*; do
    [ -e "$supply" ] || continue
    type=$(cat "$supply/type" 2>/dev/null || echo "")
    if [ "$type" = "Mains" ] || [ "$type" = "USB" ]; then
        online=$(cat "$supply/online" 2>/dev/null || echo "")
        [ "$online" = "1" ] && POWER_STATE="ac"
    fi
done
if [ "$POWER_STATE" = "unknown" ]; then
    for supply in /sys/class/power_supply/BAT*; do
        [ -e "$supply/status" ] || continue
        status=$(cat "$supply/status" 2>/dev/null || echo "")
        case "$status" in
            Discharging) POWER_STATE="battery" ;;
            Charging|Full) [ "$POWER_STATE" = "unknown" ] && POWER_STATE="ac" ;;
        esac
    done
fi
log "power_state     : $POWER_STATE"
if [ "$POWER_STATE" = "battery" ]; then
    warn "the machine reports it is running on battery: the iGPU/CPU power budget is not the"
    warn "plugged-in configuration, so absolute numbers will not be comparable to the paper's."
    warn "continuing (the state is recorded); re-run plugged in for the real dataset."
fi
GOVERNOR=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo unknown)
if [ "$GOVERNOR" != "performance" ]; then
    warn "CPU governor is '$GOVERNOR', not 'performance': DVFS will move underneath the"
    warn "measurements. The state is recorded in every metadata.json, but the paper run should"
    warn "use: sudo cpupower frequency-set -g performance"
fi

# ---- GPU device guard ----------------------------------------------------
DEVICE_LINE=$("$BIN" --print-hardware | awk -F': ' '/^vulkan / {print $2; exit}')
case "$DEVICE_LINE" in
    *[Rr][Aa][Dd][Vv]*|*Radeon*) ;;
    *) warn "selected Vulkan device is not the AMD integrated GPU: ${DEVICE_LINE:-<none>}"
       warn "refusing to record GPU measurements (llvmpipe/CPU fallback is never used)"
       exit 3 ;;
esac
log "gpu_device      : $DEVICE_LINE"

# ---- a) GPU baseline -----------------------------------------------------
log ""
log "== (a) GPU baseline: B_gpu_peak, T_dispatch_min, F_gpu_peak"
scripts/gpu_baseline.sh "$BIN" "$OUT/baseline" >> "$LOG" 2>&1
# One canonical baseline per dataset: a nested copy would be a second, possibly older
# calibration and the analysis would have to guess which one is current.
mv "$OUT/baseline/gpu_baseline.json" "$OUT/gpu_baseline.json"
log "   $(tr -d '\n ' < "$OUT/gpu_baseline.json" | cut -c1-160)..."

# ---- b) CPU peak baseline ------------------------------------------------
log ""
log "== (b) CPU peak baseline (sequential-read / random-read, 1 and 8 threads, pinned)"
for workload in sequential-read random-read; do
    for threads in 1 8; do
        "$BIN" cpu --workload "$workload" --size 256MiB --threads "$threads" \
            --pin physical --repetitions "$REPS" --warmup "$WARMUP" \
            --out "$OUT/cpu_baseline" --name "cpu-peak-$workload-t$threads" \
            --force >> "$LOG" 2>&1
    done
done

# ---- c) M4 CPU KV sweep -------------------------------------------------
log ""
log "== (c) M4 CPU KV sweep (pin physical, f16c; scalar comparison for scoring/quant)"
for op in scan scoring topk gather compact quant metadata; do
    "$BIN" kv --profile "$PROFILE" --op "$op" --backend cpu --pin physical --fp16-conv f16c \
        --sweep-tokens "$(echo "$TOKENS" | tr ' ' ',')" \
        --sweep-selectivity "$(echo "$SELECTIVITIES" | tr ' ' ',')" \
        --repetitions "$REPS" --warmup "$WARMUP" --out "$OUT/cpu_kv" --force >> "$LOG" 2>&1
done
for op in scoring quant; do
    "$BIN" kv --profile "$PROFILE" --op "$op" --backend cpu --pin physical --fp16-conv scalar \
        --sweep-tokens "$(echo "$TOKENS" | tr ' ' ',')" \
        --sweep-selectivity 0.05 \
        --repetitions "$REPS" --warmup "$WARMUP" --out "$OUT/cpu_kv_scalar" --force >> "$LOG" 2>&1
done

# ---- d) M5 Vulkan KV sweep ----------------------------------------------
# The 16384-token pool is 1 GiB, so staged mode (device + staging copy) is capped at the
# smaller points: total allocation stays well under 4 GiB on this 13.7 GiB UMA host.
log ""
log "== (d) M5 Vulkan KV sweep (--vulkan-device 0, zero-copy; staged under the memory cap)"
for op in scan scoring gather compact quant; do
    "$BIN" kv --profile "$PROFILE" --op "$op" --backend vulkan --gpu-memory zero-copy \
        --vulkan-device 0 \
        --sweep-tokens "$(echo "$TOKENS" | tr ' ' ',')" \
        --sweep-selectivity "$(echo "$SELECTIVITIES" | tr ' ' ',')" \
        --repetitions "$REPS" --warmup "$WARMUP" --out "$OUT/gpu_kv_zero_copy" \
        --force >> "$LOG" 2>&1
done
STAGED_TOKENS=${STAGED_TOKENS:-"256 1024 4096"}
for op in scan scoring gather compact quant; do
    "$BIN" kv --profile "$PROFILE" --op "$op" --backend vulkan --gpu-memory staged \
        --vulkan-device 0 \
        --sweep-tokens "$(echo "$STAGED_TOKENS" | tr ' ' ',')" \
        --sweep-selectivity "$(echo "$SELECTIVITIES" | tr ' ' ',')" \
        --repetitions "$REPS" --warmup "$WARMUP" --out "$OUT/gpu_kv_staged" \
        --force >> "$LOG" 2>&1
done

# ---- e) M6 KV contention matrix -----------------------------------------
log ""
log "== (e) M6 KV contention matrix (pinned, --vulkan-device 0, sets $SETS)"
if [ "$MODE" = "--smoke" ]; then
    TOKENS="$TOKENS" SELECTIVITIES="$SELECTIVITIES" AGGRESSORS=sequential-read \
    OPS="scan gather" GPU_OPS="scan" STAGED=0 SETS="$SETS" COOLDOWN_MS="$COOLDOWN_MS" \
    REPS="$REPS" WARMUP="$WARMUP" \
        scripts/kv_contention_matrix.sh "$BIN" "$OUT/kv_contention" "$PROFILE" \
        >> "$LOG" 2>&1
else
    TOKENS="$TOKENS" SELECTIVITIES="$SELECTIVITIES" SETS="$SETS" \
    COOLDOWN_MS="$COOLDOWN_MS" REPS="$REPS" WARMUP="$WARMUP" \
        scripts/kv_contention_matrix.sh "$BIN" "$OUT/kv_contention" "$PROFILE" \
        >> "$LOG" 2>&1
fi

log ""
log "dataset complete: $OUT"
log "  audit : python3 analysis/tests/audit_paper_dataset.py $OUT --out $OUT/paper"
log "  paper : scripts/reproduce_paper.sh $OUT $OUT/paper"
