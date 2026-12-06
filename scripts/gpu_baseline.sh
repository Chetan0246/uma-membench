#!/bin/sh
# GPU baseline calibration for the KV roofline (M5.4, extended in M7).
#
# Records, into <out>/gpu_baseline.json:
#   B_gpu_peak     best measured streaming-read bandwidth (kernel time), taken as the
#                  maximum over {64 MiB, 256 MiB} for two coalesced readers
#   T_dispatch_min median e2e of an empty 1-workgroup dispatch (100 reps)
#   F_gpu_peak     FLOP peak: NOT calibrated (no FMA micro-shader in M5); reported as null
#                  rather than estimated, so the roofline uses the memory term only.
#
# Why several sizes: the peak was measured at 256 MiB only, and a 64 MiB kernel is
# measurably faster per byte on this device, which made a legitimate 64 MiB run exceed the
# roofline by 5 % (flagged by the M7 paper audit). B_gpu_peak is therefore the best
# coalesced streaming rate observed anywhere, and every candidate is recorded in sources.
set -eu

BIN=${1:-./build/uma-bench}
OUT=${2:-results/gpu_baseline}
SIZES=${SIZES:-"64MiB 256MiB"}
# Three repeats per candidate and the maximum of the medians: a single run varies by ~10 %
# with the iGPU clock, and a baseline that moves run to run turns into false roofline
# anomalies (observed: 1.054 on a legitimate 1024-token scan).
REPEATS=${REPEATS:-3}
mkdir -p "$OUT"

median_kernel_bw() {  # $1 = output root for one workload (contains the experiment dir)
    awk -F, '$3=="measured" && $12=="kernel_bandwidth_gbps" {print $13}' "$1"/*/raw.csv \
        | sort -n | awk '{a[NR]=$1} END {if (NR) print (NR%2 ? a[(NR+1)/2] : (a[NR/2]+a[NR/2+1])/2); else print 0}'
}
median_metric() {  # $1 = output root, $2 = metric
    awk -F, -v m="$2" '$3=="measured" && $12==m {print $13}' "$1"/*/raw.csv \
        | sort -n | awk '{a[NR]=$1} END {if (NR) print (NR%2 ? a[(NR+1)/2] : (a[NR/2]+a[NR/2+1])/2); else print 0}'
}

BPEAK=0
WINNER="none"
CANDIDATES=""
for SIZE in $SIZES; do
    echo "== coalesced read (strided-read, stride 4 B, $SIZE)"
    TAG=$(echo "$SIZE" | tr -d ' ')
    BW_MEMTOUCH=0
    for attempt in $(seq 1 "$REPEATS"); do
        "$BIN" gpu --workload strided-read --size "$SIZE" --stride 4B --repetitions 10 \
            --warmup 2 --out "$OUT/memtouch_peak_${TAG}_r$attempt" --force >/dev/null
        CANDIDATE=$(median_kernel_bw "$OUT/memtouch_peak_${TAG}_r$attempt")
        BW_MEMTOUCH=$(awk -v a="$BW_MEMTOUCH" -v b="$CANDIDATE" 'BEGIN {print (a>b?a:b)}')
    done

    # The KV scan kernel on the same footprint: tokens per layer for this pool size.
    TOKENS=$(awk -v s="$SIZE" 'BEGIN {
        split(s, a, "i"); value = a[1] + 0;
        printf "%d", value * 1024 * 1024 / 131072  # 32 layers * 8 heads * 128 dim * 2 B * 2
    }')
    BW_SCAN=0
    if [ "$TOKENS" -ge 16 ]; then
        echo "== KV scan kernel on the same footprint ($SIZE = $TOKENS tokens, kernel time)"
        for attempt in $(seq 1 "$REPEATS"); do
            "$BIN" kv --backend vulkan --gpu-memory zero-copy --vulkan-device 0 \
                --profile experiments/kv_profiles/llama3_8b_4k.json --op scan \
                --tokens "$TOKENS" --repetitions 10 --warmup 2 \
                --out "$OUT/kv_scan_peak_${TAG}_r$attempt" --force >/dev/null
            CANDIDATE=$(median_kernel_bw "$OUT/kv_scan_peak_${TAG}_r$attempt")
            BW_SCAN=$(awk -v a="$BW_SCAN" -v b="$CANDIDATE" 'BEGIN {print (a>b?a:b)}')
        done
    fi
    CANDIDATES="$CANDIDATES $TAG:memtouch=$BW_MEMTOUCH,kv_scan=$BW_SCAN"
    if [ "$(awk -v a="$BW_MEMTOUCH" -v b="$BPEAK" 'BEGIN {print (a>b?1:0)}')" = "1" ]; then
        BPEAK=$BW_MEMTOUCH
        WINNER="memtouch_strided_read@$SIZE"
    fi
    if [ "$(awk -v a="$BW_SCAN" -v b="$BPEAK" 'BEGIN {print (a>b?1:0)}')" = "1" ]; then
        BPEAK=$BW_SCAN
        WINNER="kv_scan@$SIZE"
    fi
done

echo "== empty dispatch (T_dispatch_min, 100 reps)"
"$BIN" gpu --workload empty-dispatch --repetitions 100 --warmup 5 \
    --out "$OUT/empty_dispatch" --force >/dev/null
T_DISPATCH=$(median_metric "$OUT/empty_dispatch" "e2e_ms")

cat > "$OUT/gpu_baseline.json" <<JSON
{
  "schema": "uma-membench/gpu-baseline/1.1",
  "measured_at": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
  "sizes": "$SIZES",
  "b_gpu_peak_gbps": $BPEAK,
  "t_dispatch_min_ms": $T_DISPATCH,
  "f_gpu_peak_gflops": null,
  "unavailable_reason": "",
  "sources": {
    "candidates": "$CANDIDATES",
    "b_peak_from": "$WINNER",
    "f_peak": "not calibrated: no FMA micro-shader in M5, so the roofline uses the memory term only",
    "note": "B_gpu_peak is the best measured streaming-read rate over the listed sizes, not a hardware datasheet peak"
  }
}
JSON

echo
cat "$OUT/gpu_baseline.json"
