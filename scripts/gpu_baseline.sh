#!/bin/sh
# GPU baseline calibration for the KV roofline (M5.4).
#
# Records, into <out>/gpu_baseline.json:
#   B_gpu_peak     best measured streaming-read bandwidth (kernel time, 256 MiB)
#   T_dispatch_min median e2e of an empty 1-workgroup dispatch (100 reps)
#   F_gpu_peak     FLOP peak: NOT calibrated (no FMA micro-shader in M5); reported as null
#                  rather than estimated, so the roofline uses the memory term only.
#
# B_gpu_peak is the *largest* of two coalesced streaming reads, because the existing
# memtouch kernel with 16 nodes per invocation is slower than the KV scan kernel's
# grid-stride layout; using the slower one as "peak" would make a legitimate kernel look
# faster than peak. Which one won is recorded in sources.
set -eu

BIN=${1:-./build/uma-bench}
OUT=${2:-results/gpu_baseline}
SIZE=${SIZE:-256MiB}
mkdir -p "$OUT"

median_kernel_bw() {  # $1 = output root for one workload (contains the experiment dir)
    awk -F, '$3=="measured" && $12=="kernel_bandwidth_gbps" {print $13}' "$1"/*/raw.csv \
        | sort -n | awk '{a[NR]=$1} END {if (NR) print (NR%2 ? a[(NR+1)/2] : (a[NR/2]+a[NR/2+1])/2); else print 0}'
}
median_metric() {  # $1 = output root, $2 = metric
    awk -F, -v m="$2" '$3=="measured" && $12==m {print $13}' "$1"/*/raw.csv \
        | sort -n | awk '{a[NR]=$1} END {if (NR) print (NR%2 ? a[(NR+1)/2] : (a[NR/2]+a[NR/2+1])/2); else print 0}'
}

echo "== coalesced read (strided-read, stride 4 B, $SIZE)"
"$BIN" gpu --workload strided-read --size "$SIZE" --stride 4B --repetitions 10 --warmup 2 \
    --out "$OUT/memtouch_peak" --force >/dev/null
BW_MEMTOUCH=$(median_kernel_bw "$OUT/memtouch_peak")

echo "== KV scan kernel on the same footprint (kernel time)"
"$BIN" kv --backend vulkan --gpu-memory zero-copy \
    --profile experiments/kv_profiles/llama3_8b_4k.json --op scan \
    --repetitions 10 --warmup 2 --out "$OUT/kv_scan_peak" --force >/dev/null
BW_SCAN=$(median_kernel_bw "$OUT/kv_scan_peak")

echo "== empty dispatch (T_dispatch_min, 100 reps)"
"$BIN" gpu --workload empty-dispatch --repetitions 100 --warmup 5 \
    --out "$OUT/empty_dispatch" --force >/dev/null
T_DISPATCH=$(median_metric "$OUT/empty_dispatch" "e2e_ms")

BPEAK=$(awk -v a="$BW_MEMTOUCH" -v b="$BW_SCAN" 'BEGIN {print (a>b?a:b)}')
if [ "$(awk -v a="$BW_MEMTOUCH" -v b="$BW_SCAN" 'BEGIN {print (a>b?1:0)}')" = "1" ]; then
    WINNER="memtouch_strided_read"
else
    WINNER="kv_scan"
fi

cat > "$OUT/gpu_baseline.json" <<JSON
{
  "schema": "uma-membench/gpu-baseline/1.0",
  "measured_at": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
  "size": "$SIZE",
  "b_gpu_peak_gbps": $BPEAK,
  "t_dispatch_min_ms": $T_DISPATCH,
  "f_gpu_peak_gflops": null,
  "unavailable_reason": "",
  "sources": {
    "memtouch_peak_gbps": $BW_MEMTOUCH,
    "kv_scan_peak_gbps": $BW_SCAN,
    "b_peak_from": "$WINNER",
    "f_peak": "not calibrated: no FMA micro-shader in M5, so the roofline uses the memory term only",
    "note": "B_gpu_peak is the best measured streaming-read rate, not a hardware datasheet peak"
  }
}
JSON

echo
cat "$OUT/gpu_baseline.json"
