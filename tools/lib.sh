# Shared by sweep.sh and tune.sh: source it, don't run it. Every function writes into $DIR (new_results_dir).
TOOLS=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd) # tools/
ROOT=$(dirname "$TOOLS")
if [ "$(uname)" = Darwin ]; then OS=mac; else OS=linux; fi

# keep_awake "$0" "$@": re-runs the calling script under an idle/sleep inhibitor (Linux).
# On macOS start the script under `caffeinate -di` instead.
keep_awake() {
    if [ "$OS" != linux ] || [ -n "${TESSERA_AWAKE:-}" ]; then return 0; fi
    export TESSERA_AWAKE=1 # guard against re-running twice, not a setting
    if command -v gnome-session-inhibit > /dev/null; then
        exec gnome-session-inhibit --inhibit idle:suspend --reason "Tessera benchmark" "$@"
    elif command -v systemd-inhibit > /dev/null; then
        exec systemd-inhibit --what=idle:sleep --why="Tessera benchmark" "$@"
    fi
}

# enter_bin_dir: cd to the Release binary (the Metal build loads default.metallib from the working directory)
enter_bin_dir() {
    cd "$ROOT/bin/$([ "$OS" = mac ] && echo macosx || echo linux)-Release" 2> /dev/null || true
    BIN=./Tessera
    if [ ! -x "$BIN" ]; then
        echo "no Release build in $(pwd): build it first"
        exit 1
    fi
}

# new_results_dir TAG: sets DIR (tools/results/TAG) and LOG. Refuses an existing tag, so runs never mix.
new_results_dir() {
    DIR=$TOOLS/results/$1
    LOG=$DIR/sweep.log
    if [ -e "$DIR" ]; then
        echo "$DIR already exists: pick a new tag"
        exit 1
    fi
    mkdir -p "$DIR"
}

# start_monitors / stop_monitors: GPU clocks, power and temperature once per second (monitor.txt), plus PCIe
# rx/tx on Linux (pcie.txt; NVML samples a short window: a trend, not a total). MONITOR=0 skips them.
# Call stop_monitors from the script's EXIT trap.
MONITOR_PIDS=""
start_monitors() {
    [ "${MONITOR:-1}" = 1 ] || return 0
    if [ "$OS" = mac ]; then
        echo "powermetrics needs sudo (MONITOR=0 skips monitoring):"
        sudo -v || exit 1
        ( while true; do sudo -n true; sleep 60; done ) 2> /dev/null & # keep sudo fresh for the stop
        MONITOR_PIDS="$MONITOR_PIDS $!"
        sudo powermetrics --samplers gpu_power,thermal -i 1000 -o "$DIR/monitor.txt" &
        MONITOR_PIDS="$MONITOR_PIDS $!"
    else
        nvidia-smi --query-gpu=timestamp,pstate,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu \
                   --format=csv -l 1 > "$DIR/monitor.txt" &
        MONITOR_PIDS="$MONITOR_PIDS $!"
        nvidia-smi dmon -s t -o T > "$DIR/pcie.txt" &
        MONITOR_PIDS="$MONITOR_PIDS $!"
    fi
    sleep 3 # a few idle samples before the first measurement
    if [ ! -s "$DIR/monitor.txt" ]; then
        echo "monitor is not writing to $DIR/monitor.txt"
        exit 1
    fi
}
stop_monitors() {
    for pid in $MONITOR_PIDS; do
        if [ "$OS" = mac ]; then sudo kill -INT "$pid" 2> /dev/null; else kill "$pid" 2> /dev/null; fi
    done
    MONITOR_PIDS=""
}

# record_env [line ...]: machine, toolchain and git state, then the given lines, into env.txt
record_env() {
    {
        date; uname -a
        if [ "$OS" = mac ]; then
            sw_vers; sysctl -n machdep.cpu.brand_string; pmset -g; pmset -g batt; pmset -g therm
            pmset -g assertions | grep -i -E "PreventUserIdleSystemSleep|PreventSystemSleep"
            xcrun metal --version
        else
            nvidia-smi; nvcc --version; head -3 /proc/meminfo
            journalctl -k -b 2> /dev/null | grep -m1 "Default domain" # iommu=pt should say Passthrough
        fi
        git -C "$ROOT" rev-parse HEAD
        git -C "$ROOT" status --porcelain | head -20 # uncommitted changes, if any
        printf '%s\n' "$@"
    } > "$DIR/env.txt" 2>&1
}

# measure WHAT ARGS...: one Tessera process (no state carries over between points), output into $LOG.
# $STEP prefixes the progress line. Exit status 2 = skipped (doesn't fit), 137 = killed.
measure() {
    local what=$1
    shift
    echo "### ${STEP:-} $what $(date +%H:%M:%S)" | tee -a "$LOG"
    "$BIN" "$@" < /dev/null 2>&1 | tee -a "$LOG"
    local status=${PIPESTATUS[0]}
    [ "$status" -eq 0 ] || echo "### $what exited with status $status" | tee -a "$LOG"
}
