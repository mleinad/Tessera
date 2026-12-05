#!/bin/bash
# In-core -> out-of-core baseline: managed (oversubscribed UVM) vs pinned (level-1 slab streamer),
# same kernel (block3d), same sizes, one process per point. Last check before the out-of-core strategies.
# Run from the directory that contains Tessera, with VS Code closed (the large points need ~12 GB free RAM):
#   cd bin/linux-Release && ../../tools/oocsweep.sh ooc_v1 [GB ...]
# Output: tools/results/<tag>/ooc.csv (+ ooc.log, env.txt, monitor.txt). Points that don't fit exit 2 (skipped).
set -u

BIN=./Tessera
if [ ! -x "$BIN" ]; then
    echo "Run this from the directory that contains Tessera (e.g. bin/linux-Release)"
    exit 1
fi

TAG=${1:-ooc_v1}
shift $(($# > 0 ? 1 : 0))
SIZES_GB=${*:-"1 2 4 6 7 8.5 9.5 10.5"} # working set (both fields); VRAM free is ~7.66 GB
SLAB=64                                 # streamer slab in z-planes (n=512 profile: 99.8% of the serial model)
SLOTS=3                                 # streamer CUDA streams (1 = serialized level 1)

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
DIR=$SCRIPT_DIR/results/$TAG
if [ -e "$DIR" ]; then
    echo "$DIR already exists: pick a new tag so runs never mix"
    exit 1
fi
mkdir -p "$DIR"
CSV=$DIR/ooc.csv
LOG=$DIR/ooc.log

nvidia-smi --query-gpu=timestamp,pstate,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu \
           --format=csv -l 1 > "$DIR/monitor.txt" &
MONITOR_PID=$!
trap 'kill $MONITOR_PID 2>/dev/null' EXIT

{
    date; uname -a; nvidia-smi; head -3 /proc/meminfo
    git -C "$SCRIPT_DIR/.." rev-parse HEAD
    git -C "$SCRIPT_DIR/.." status --porcelain | head -20
    journalctl -k -b 2>/dev/null | grep -m1 "Default domain" # iommu=pt should say Passthrough
    echo "sizes_gb: $SIZES_GB  slab: $SLAB  slots: $SLOTS"
} > "$DIR/env.txt" 2>&1

# Largest n with 2 * (n+2)^3 * 4 bytes <= gb * 1e9 (same rule as SizeForGB)
size_for_gb() { awk -v gb="$1" 'BEGIN { n = int((gb * 1e9 / 8) ^ (1/3)) - 2; while (8 * (n + 3) ^ 3 <= gb * 1e9) n++; while (8 * (n + 2) ^ 3 > gb * 1e9) n--; print n }'; }

run() { # label, then the Tessera arguments
    local label=$1; shift
    echo "### $label: $* $(date +%H:%M:%S)" | tee -a "$LOG"
    $BIN "$@" < /dev/null 2>&1 | tee -a "$LOG"
    local status=${PIPESTATUS[0]}
    [ "$status" -ne 0 ] && echo "### $label exited with status $status" | tee -a "$LOG" # 2 = skipped, 137 = killed
}

for gb in $SIZES_GB; do
    n=$(size_for_gb "$gb")
    run "n=$n (${gb} GB) managed" run "$n" block3d "$CSV" "ooc-managed" --memory=managed
    run "n=$n (${gb} GB) pinned"  stream "$n" "$SLAB" "$CSV" "ooc-pinned-b$SLAB-s$SLOTS" --slots=$SLOTS
done

echo "Done: $DIR" | tee -a "$LOG"
