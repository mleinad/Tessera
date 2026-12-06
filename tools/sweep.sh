#!/bin/bash
# Final sweep, one process per configuration, with GPU monitoring.
# Run from the directory that contains Tessera:
#   cd bin/macosx-Release && caffeinate -i ../../tools/sweep.sh metal_v2b     (macOS)
#   cd bin/linux-Release  && ../../tools/sweep.sh cuda_v2                     (Linux)
# All output goes to tools/results/<tag>/ (tracked in git). Set MONITOR=0 to skip GPU monitoring.
# KERNELS picks the kernels (default: the original naive + tiled25d plan), e.g.
#   KERNELS="block3d tiled25d_zchunk" ../../tools/sweep.sh cuda_v3
# Second argument "ooc": in-core -> out-of-core sweep (sizes from `Tessera oocplan`, block3d, ascending,
# dense past the fast-memory limit). Linux runs the pinned streamer for each entry of SLOTS (managed only if
# MANAGED=1 below: slow, and already measured in results/oversub-test), macOS runs shared memory.
# Close VS Code / other apps first: the biggest points need most of the RAM.
#   ../../tools/sweep.sh cuda_ooc1 ooc        caffeinate -di ../../tools/sweep.sh metal_ooc1 ooc
# On Linux the script blocks idle/screen sleep itself while it runs.
set -u
KERNELS=${KERNELS:-}
REPS=3      # ooc mode: timed reps per point (rep-to-rep spread was <1% out of core; the default 10 takes hours)
SLAB=64     # ooc mode, Linux: streamer slab in z-planes (at least 4k: temporal blocking prefers big slabs)
SLOTS="1 2 3" # ooc mode, Linux: streamer CUDA streams, one run per entry (1 = serialized level 1)
REPS_1SLOT=1  # ooc mode, Linux: reps for slots=1 (slow, fully serialized, steady: rep spread <1%)
K="1 8 32"    # ooc mode, Linux: temporal blocking factors (steps per transfer); k > 1 runs only with 2+ slots
MANAGED=0   # ooc mode, Linux: 1 = also run oversubscribed managed memory per size (~2 s/step past VRAM)

# Keep the machine awake: re-run this script under an idle/sleep inhibitor (GNOME, else logind).
# caffeinate does this on macOS (see the usage above).
if [ "$(uname)" != "Darwin" ] && [ -z "${TESSERA_AWAKE:-}" ]; then
    export TESSERA_AWAKE=1 # internal guard against re-running twice, not a setting
    if command -v gnome-session-inhibit > /dev/null; then
        exec gnome-session-inhibit --inhibit idle:suspend --reason "Tessera sweep" "$0" "$@"
    elif command -v systemd-inhibit > /dev/null; then
        exec systemd-inhibit --what=idle:sleep --why="Tessera sweep" "$0" "$@"
    fi
fi

BIN=./Tessera
if [ ! -x "$BIN" ]; then
    echo "Run this from the directory that contains Tessera (e.g. bin/macosx-Release)"
    exit 1
fi

if [ "$(uname)" = "Darwin" ]; then OS=mac; DEFAULT_TAG=metal_v2; else OS=linux; DEFAULT_TAG=cuda_v2; fi
TAG=${1:-$DEFAULT_TAG}
MODE=${2:-final}
if [ "$MODE" != final ] && [ "$MODE" != ooc ]; then
    echo "unknown mode $MODE (final or ooc)"
    exit 1
fi
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd) # tools/, wherever the script is called from
DIR=$SCRIPT_DIR/results/$TAG
if [ -e "$DIR" ]; then
    echo "$DIR already exists: pick a new tag so runs never mix"
    exit 1
fi
mkdir -p "$DIR"
LOG=$DIR/sweep.log
CSV=$DIR/$MODE.csv

# ---- GPU monitoring: started before anything runs, stopped on exit (also on Ctrl-C) ----
MONITOR_PID=""
PCIE_PID=""
KEEPALIVE_PID=""
stop_monitor() {
    if [ -n "$MONITOR_PID" ]; then
        if [ "$OS" = mac ]; then sudo kill -INT "$MONITOR_PID" 2>/dev/null; else kill "$MONITOR_PID" 2>/dev/null; fi
        wait "$MONITOR_PID" 2>/dev/null
    fi
    [ -n "$PCIE_PID" ] && kill "$PCIE_PID" 2>/dev/null
    [ -n "$KEEPALIVE_PID" ] && kill "$KEEPALIVE_PID" 2>/dev/null
}
trap stop_monitor EXIT

if [ "${MONITOR:-1}" = 1 ]; then
    if [ "$OS" = mac ]; then
        echo "powermetrics needs sudo:"
        sudo -v || { echo "no sudo: run with MONITOR=0 to skip monitoring"; exit 1; }
        # Keep the sudo timestamp fresh, so stopping powermetrics at the end doesn't ask again
        ( while true; do sudo -n true; sleep 60; done ) 2>/dev/null &
        KEEPALIVE_PID=$!
        sudo powermetrics --samplers gpu_power,thermal -i 1000 -o "$DIR/monitor.txt" &
        MONITOR_PID=$!
    else
        nvidia-smi --query-gpu=timestamp,pstate,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu \
                   --format=csv -l 1 > "$DIR/monitor.txt" &
        MONITOR_PID=$!
        # PCIe rx/tx MB/s once per second (NVML samples a short window, so read it as a trend, not a total)
        nvidia-smi dmon -s t -o T > "$DIR/pcie.txt" &
        PCIE_PID=$!
    fi
    sleep 3 # a few idle samples before the first measurement
    if [ ! -s "$DIR/monitor.txt" ]; then
        echo "monitor is not writing to $DIR/monitor.txt: stopping"
        exit 1
    fi
    echo "monitoring to $DIR/monitor.txt"
fi

# ---- Environment record ----
{
    date; uname -a
    if [ "$OS" = mac ]; then
        sw_vers; sysctl -n machdep.cpu.brand_string; pmset -g; pmset -g batt; pmset -g therm
        pmset -g assertions | grep -i -E "PreventUserIdleSystemSleep|PreventSystemSleep" # background apps holding the machine awake
        xcrun metal --version
    else
        nvidia-smi; nvcc --version; head -3 /proc/meminfo
    fi
    git -C ../.. rev-parse HEAD
    git -C ../.. status --porcelain | head -20 # uncommitted changes, if any
    grep -E "define TILE_(X|Y)" ../../src/common/WaveCommon.h
    [ "$OS" = linux ] && journalctl -k -b 2>/dev/null | grep -m1 "Default domain" # iommu=pt: Passthrough
    echo "mode: $MODE"; [ "$MODE" = ooc ] && echo "reps: $REPS (slots=1: $REPS_1SLOT)  slab: $SLAB (>= 4k)  slots: $SLOTS  k: $K  managed: $MANAGED"
} > "$DIR/env.txt" 2>&1

# ---- The plan comes from the program itself (same sizes and order on both machines) ----
if [ "$MODE" = ooc ]; then
    PLAN=$($BIN oocplan 2>/dev/null)
else
    PLAN=$($BIN plan $KERNELS 2>/dev/null) # unquoted on purpose: one argument per kernel
fi
if [ -z "$PLAN" ]; then
    echo "Empty plan: check that '$BIN plan' / '$BIN oocplan' works"
    exit 1
fi
echo "$PLAN" > "$DIR/plan.txt"
TOTAL=$(echo "$PLAN" | wc -l | tr -d ' ')

# ---- Calibration, sweep, calibration ----
$BIN bandwidth 2>&1 | tee -a "$LOG"

measure() { # what, then the Tessera arguments
    local what=$1; shift
    echo "### [$i/$TOTAL] n=$n $what $(date +%H:%M:%S)" | tee -a "$LOG"
    $BIN "$@" < /dev/null 2>&1 | tee -a "$LOG"
    local status=${PIPESTATUS[0]}
    if [ "$status" -ne 0 ]; then
        echo "### n=$n $what exited with status $status" | tee -a "$LOG" # 2 = skipped, 137 = killed
    fi
}

i=0
while read -r n kernel; do
    i=$((i + 1))
    if [ "$MODE" = final ]; then
        measure "$kernel" run "$n" "$kernel" "$CSV" "final-$TAG"
    elif [ "$OS" = linux ]; then
        for k in $K; do
            b=$(( SLAB > 4 * k ? SLAB : 4 * k ))
            for s in $SLOTS; do
                [ "$k" -gt 1 ] && [ "$s" = 1 ] && continue # lagged write-back needs 2+ slots
                r=$REPS; [ "$s" = 1 ] && r=$REPS_1SLOT
                measure "pinned stream b$b s$s k$k" stream "$n" "$b" "$CSV" "ooc-pinned-b$b-s$s-k$k-$TAG" --slots=$s --k=$k --reps=$r
            done
        done
        if [ "$MANAGED" = 1 ]; then
            measure "$kernel managed" run "$n" "$kernel" "$CSV" "ooc-managed-$TAG" --memory=managed --reps=$REPS
        fi
    else
        measure "$kernel shared" run "$n" "$kernel" "$CSV" "ooc-shared-$TAG" --reps=$REPS
    fi
done <<< "$PLAN"

$BIN bandwidth 2>&1 | tee -a "$LOG"
sleep 3 # a few idle samples after the last measurement
echo "Done: $DIR"