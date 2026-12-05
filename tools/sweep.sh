#!/bin/bash
# Final sweep, one process per configuration, with GPU monitoring.
# Run from the directory that contains Tessera:
#   cd bin/macosx-Release && caffeinate -i ../../tools/sweep.sh metal_v2b     (macOS)
#   cd bin/linux-Release  && ../../tools/sweep.sh cuda_v2                     (Linux)
# All output goes to tools/results/<tag>/ (tracked in git). Set MONITOR=0 to skip GPU monitoring.
# KERNELS picks the kernels (default: the original naive + tiled25d plan), e.g.
#   KERNELS="block3d tiled25d_zchunk" ../../tools/sweep.sh cuda_v3
set -u
KERNELS=${KERNELS:-}

BIN=./Tessera
if [ ! -x "$BIN" ]; then
    echo "Run this from the directory that contains Tessera (e.g. bin/macosx-Release)"
    exit 1
fi

if [ "$(uname)" = "Darwin" ]; then OS=mac; DEFAULT_TAG=metal_v2; else OS=linux; DEFAULT_TAG=cuda_v2; fi
TAG=${1:-$DEFAULT_TAG}
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd) # tools/, wherever the script is called from
DIR=$SCRIPT_DIR/results/$TAG
if [ -e "$DIR" ]; then
    echo "$DIR already exists: pick a new tag so runs never mix"
    exit 1
fi
mkdir -p "$DIR"
LOG=$DIR/sweep.log
CSV=$DIR/final.csv

# ---- GPU monitoring: started before anything runs, stopped on exit (also on Ctrl-C) ----
MONITOR_PID=""
KEEPALIVE_PID=""
stop_monitor() {
    if [ -n "$MONITOR_PID" ]; then
        if [ "$OS" = mac ]; then sudo kill -INT "$MONITOR_PID" 2>/dev/null; else kill "$MONITOR_PID" 2>/dev/null; fi
        wait "$MONITOR_PID" 2>/dev/null
    fi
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
} > "$DIR/env.txt" 2>&1

# ---- The plan comes from the program itself (same sizes and order on both machines) ----
PLAN=$($BIN plan $KERNELS 2>/dev/null) # unquoted on purpose: one argument per kernel
if [ -z "$PLAN" ]; then
    echo "Empty plan: check that '$BIN plan' works"
    exit 1
fi
echo "$PLAN" > "$DIR/plan.txt"
TOTAL=$(echo "$PLAN" | wc -l | tr -d ' ')

# ---- Calibration, sweep, calibration ----
$BIN bandwidth 2>&1 | tee -a "$LOG"

i=0
while read -r n kernel; do
    i=$((i + 1))
    echo "### [$i/$TOTAL] n=$n $kernel $(date +%H:%M:%S)" | tee -a "$LOG"
    $BIN run "$n" "$kernel" "$CSV" "final-$TAG" < /dev/null 2>&1 | tee -a "$LOG"
    status=${PIPESTATUS[0]}
    if [ "$status" -ne 0 ]; then
        echo "### n=$n $kernel exited with status $status" | tee -a "$LOG" # 2 = skipped, 137 = killed
    fi
done <<< "$PLAN"

$BIN bandwidth 2>&1 | tee -a "$LOG"
sleep 3 # a few idle samples after the last measurement
echo "Done: $DIR"