#!/bin/bash
# Benchmark sweeps: one Tessera process per point, GPU monitoring, output in tools/results/<tag>/.
#   tools/sweep.sh <tag>        final: the kernel comparison plan (`Tessera plan`); KERNELS="block3d tiled25d_zchunk"
#                               picks the kernels (default: the original naive + tiled25d plan)
#   tools/sweep.sh <tag> ooc    in-core -> out-of-core sizes (`Tessera oocplan`, block3d). Linux: the pinned
#                               streamer for every K x SLOTS below. macOS: shared memory.
# Build Release first. Close VS Code and other apps for the big points. macOS: start it under `caffeinate -di`.
# Oversubscribed managed memory isn't in the sweep any more (slow, measured in results/oversub-test): run it by
# hand with `Tessera run <n> block3d <csv> <label> --memory=managed`.
set -u
source "$(dirname "$0")/lib.sh"
keep_awake "$0" "$@"

# ooc mode, Linux
REPS=3       # timed reps per point (rep-to-rep spread <1% out of core)
REPS_1SLOT=1 # slots=1: the slow, fully serialized level-1 baseline
SLOTS="1 2 3"
K="1 8 32"   # temporal blocking factors; k > 1 needs 2+ slots and runs best with 3
SLAB=64      # slab planes; 4k when that's bigger (temporal blocking prefers big slabs)

TAG=${1:?usage: sweep.sh <tag> [final|ooc]}
MODE=${2:-final}
case $MODE in
    final) PLAN_ARGS="plan ${KERNELS:-}" ;;
    ooc)   PLAN_ARGS="oocplan" ;;
    *)     echo "unknown mode $MODE (final or ooc)"; exit 1 ;;
esac

enter_bin_dir
new_results_dir "$TAG"
CSV=$DIR/$MODE.csv
trap stop_monitors EXIT
start_monitors
record_env "mode: $MODE" "kernels: ${KERNELS:-default}" \
           "ooc (Linux): reps $REPS (slots=1: $REPS_1SLOT), slots $SLOTS, k $K, slab max($SLAB, 4k)"

PLAN=$($BIN $PLAN_ARGS 2> /dev/null) # unquoted on purpose: "plan" plus one argument per kernel
if [ -z "$PLAN" ]; then
    echo "empty plan from '$BIN $PLAN_ARGS'"
    exit 1
fi
echo "$PLAN" > "$DIR/plan.txt"
TOTAL=$(wc -l <<< "$PLAN" | tr -d ' ')

$BIN bandwidth 2>&1 | tee -a "$LOG" # calibration before ...

i=0
while read -r n kernel; do
    i=$((i + 1))
    STEP="[$i/$TOTAL] n=$n"
    if [ "$MODE" = final ]; then
        measure "$kernel" run "$n" "$kernel" "$CSV" "final-$TAG"
    elif [ "$OS" = mac ]; then
        measure "$kernel shared" run "$n" "$kernel" "$CSV" "ooc-shared-$TAG" --reps=$REPS
    else
        for k in $K; do
            b=$((SLAB > 4 * k ? SLAB : 4 * k))
            for s in $SLOTS; do
                [ "$k" -gt 1 ] && [ "$s" = 1 ] && continue # the lagged write-back needs 2+ slots
                r=$REPS; [ "$s" = 1 ] && r=$REPS_1SLOT
                measure "pinned b$b s$s k$k" stream "$n" "$b" "$CSV" "ooc-pinned-b$b-s$s-k$k-$TAG" --slots=$s --k=$k --reps=$r
            done
        done
    fi
done <<< "$PLAN"

$BIN bandwidth 2>&1 | tee -a "$LOG" # ... and after: did the machine drift?
sleep 3                             # a few idle samples after the last measurement
echo "Done: $DIR"
