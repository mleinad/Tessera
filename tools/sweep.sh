#!/bin/bash
# Benchmark sweeps: one Tessera process per point, GPU monitoring, output in tools/results/<tag>/.
#   tools/sweep.sh <tag>        final: the kernel comparison plan (`Tessera plan`); KERNELS="block3d tiled25d_zchunk"
#                               picks the kernels (default: the original naive + tiled25d plan)
#   tools/sweep.sh <tag> ooc    in-core -> out-of-core sizes (`Tessera oocplan`, block3d). Linux: the pinned
#                               streamer for every K x SLOTS below. macOS: shared memory.
#   tools/sweep.sh <tag> tb     temporal blocking benchmark (CUDA): per TB_N size the in-core reference (where it
#                               fits) and the streamer for every TB_K (3 slots, largest slab that fits), the slab
#                               trade-off at TB_SLAB_N, then nsys engine utilisation (tools/nsys_engines.py) at
#                               TB_PROFILE_N into engines.csv; profiled runs go to profiled.csv, not tb.csv.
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

# tb mode (Linux)
TB_N="976 1019 1076 1144" # 7.5 GB (fits in VRAM: a measured in-core reference), 8.5, 10, 12 GB
TB_K="1 2 4 8 16 32"      # 3 slots, slab 0 = the largest that fits in VRAM (Tessera picks and logs it)
TB_SLAB_N=1076            # slab trade-off: every k in TB_SLAB_K with slab k, 2k and 4k
TB_SLAB_K="16 32"
TB_PROFILE_N=1076         # nsys at this size for every k in TB_PROFILE_K (upload-bound -> kernel-bound)
TB_PROFILE_K="1 8 32"

TAG=${1:?usage: sweep.sh <tag> [final|ooc|tb]}
MODE=${2:-final}
case $MODE in
    final | ooc) ;;
    tb) [ "$OS" = linux ] || { echo "tb is CUDA only (no streamer on unified memory)"; exit 1; } ;;
    *)  echo "unknown mode $MODE (final, ooc or tb)"; exit 1 ;;
esac

enter_bin_dir
new_results_dir "$TAG"
CSV=$DIR/$MODE.csv
trap stop_monitors EXIT
start_monitors
record_env "mode: $MODE" "kernels: ${KERNELS:-default}" \
           "ooc (Linux): reps $REPS (slots=1: $REPS_1SLOT), slots $SLOTS, k $K, slab max($SLAB, 4k)" \
           "tb: n $TB_N, k $TB_K, slots 3, auto slab; slab trade-off n=$TB_SLAB_N k $TB_SLAB_K; nsys n=$TB_PROFILE_N k $TB_PROFILE_K"

case $MODE in
    final) PLAN=$($BIN plan ${KERNELS:-} 2> /dev/null) ;; # unquoted on purpose: one argument per kernel
    ooc)   PLAN=$($BIN oocplan 2> /dev/null) ;;
    tb)    PLAN=$(printf '%s block3d\n' $TB_N) ;;
esac
if [ -z "$PLAN" ]; then
    echo "empty plan for mode $MODE"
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
    elif [ "$MODE" = tb ]; then
        measure "in-core device" run "$n" block3d "$CSV" "tb-incore" --reps=$REPS # exit 2 past VRAM
        for k in $TB_K; do # no label: Tessera labels it stream-b<chosen slab>-s3-k<k>
            measure "stream auto slab k$k" stream "$n" 0 "$CSV" --slots=3 --k=$k --reps=$REPS
        done
        if [ "$n" = "$TB_SLAB_N" ]; then
            for k in $TB_SLAB_K; do
                for b in $k $((2 * k)) $((4 * k)); do
                    measure "stream slab $b k$k" stream "$n" "$b" "$CSV" --slots=3 --k=$k --reps=$REPS
                done
            done
        fi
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

# tb: where does the time go? nsys per k (separate from the timed runs above; its overhead is <1%)
if [ "$MODE" = tb ] && command -v nsys > /dev/null; then
    mkdir -p "$DIR/nsys"
    for k in $TB_PROFILE_K; do
        out=$DIR/nsys/n$TB_PROFILE_N-k$k
        echo "### [profile] nsys n=$TB_PROFILE_N k=$k $(date +%H:%M:%S)" | tee -a "$LOG"
        nsys profile --trace=cuda -f true -o "$out" \
            "$BIN" stream $TB_PROFILE_N 0 "$DIR/profiled.csv" --slots=3 --k=$k --reps=2 >> "$LOG" 2>&1
        if [ ! -f "$out.nsys-rep" ] && [ -f "$out.qdstrm" ]; then # the apt nsys can't import its own capture
            /usr/lib/nsight-systems/host-linux-x64/QdstrmImporter -i "$out.qdstrm" >> "$LOG" 2>&1
        fi
        python3 -I "$TOOLS/nsys_engines.py" "$out.nsys-rep" --label "n$TB_PROFILE_N-k$k" --csv "$DIR/engines.csv" 2>&1 | tee -a "$LOG"
        rm -f "$out.qdstrm" "$out.sqlite"
    done
fi

$BIN bandwidth 2>&1 | tee -a "$LOG" # ... and after: did the machine drift?
sleep 3                             # a few idle samples after the last measurement
echo "Done: $DIR"
