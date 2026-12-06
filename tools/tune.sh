#!/bin/bash
# Kernel tuning: rebuilds Tessera for every configuration of the kernel tunables (premake options -> the same -D
# for host code, nvcc and the Metal compiler), checks that the startup banner shows the values, then benchmarks.
# Output in tools/results/<tag>/: tune.csv, sweep.log, build.log, plan.txt, env.txt, monitor files, and on Linux
# profile.csv (ncu per configuration at PROFILE_N: DRAM bytes per cell, cache hit rates, occupancy).
#   tools/tune.sh <tag> [block3d] [tiled] [chunk]     (default: all three groups)
#     block3d  BLOCK3D_Y x BLOCK3D_Z (block 32 x Y x Z, 128..1024 threads)                  kernel block3d
#     tiled    TILE_X x TILE_Y (TILE_X a multiple of 32, <= 1024 threads)            tiled25d, tiled25d_zchunk
#     chunk    TILE_Z_CHUNK at the tile CHUNK_TILE                                         tiled25d_zchunk
# The default build is restored at the end, also on Ctrl-C. macOS: start it under `caffeinate -di`.
set -u
source "$(dirname "$0")/lib.sh"
keep_awake "$0" "$@"

SIZES="394 512 791 976" # 394: z-reuse still fits in L2 (behaves differently); 976: largest in-VRAM sweep size
REPS=5
SEED=20261206           # configurations run in a shuffled, reproducible order: drift can't favour one of them
PROFILE=1               # Linux: ncu metrics per configuration and kernel (about 10 s each)
PROFILE_N=512
CHUNK_TILE="32 16"      # TILE_X TILE_Y for the chunk group: set it to the tiled winner

TAG=${1:?usage: tune.sh <tag> [block3d] [tiled] [chunk]}
shift
TUNE_GROUPS=${*:-block3d tiled chunk} # not GROUPS: that is a read-only bash variable

# One line per configuration: group|name|premake options|kernels|banner text that proves the build
configs() {
    for g in $TUNE_GROUPS; do
        case $g in
            block3d)
                for y in 1 2 4 8; do for z in 1 2 4 8 16; do
                    t=$((32 * y * z))
                    [ $t -ge 128 ] && [ $t -le 1024 ] || continue
                    echo "block3d|32x${y}x${z}|--block3d-y=$y --block3d-z=$z|block3d|BLOCK3D 32x${y}x${z}"
                done; done ;;
            tiled)
                for x in 32 64; do for y in 4 8 16 32; do
                    [ $((x * y)) -le 1024 ] || continue
                    echo "tiled|${x}x${y}|--tile-x=$x --tile-y=$y|tiled25d tiled25d_zchunk|TILE ${x}x${y},"
                done; done ;;
            chunk)
                set -- $CHUNK_TILE
                for c in 32 64 128 256; do
                    echo "chunk|${1}x${2}-c$c|--tile-x=$1 --tile-y=$2 --tile-z-chunk=$c|tiled25d_zchunk|TILE ${1}x${2}, TILE_Z_CHUNK $c,"
                done ;;
            *) echo "unknown group $g (block3d, tiled, chunk)" >&2; exit 1 ;;
        esac
    done
}

# premake 5.0 calls the GNU make action "gmake", the betas "gmake2"
ACTION=gmake
premake5 --help 2> /dev/null | grep -q "^ *gmake2 " && ACTION=gmake2
JOBS=$( [ "$OS" = mac ] && sysctl -n hw.ncpu || nproc )
build() { # premake options...; output appended to build.log
    premake5 --file="$TOOLS/premake5.lua" $ACTION "$@" >> "$DIR/build.log" 2>&1 &&
        make -B -C "$ROOT/build" config=release -j"$JOBS" >> "$DIR/build.log" 2>&1
}

cleanup() {
    stop_monitors
    echo "restoring the default build..."
    build > /dev/null 2>&1 || echo "restore failed: run premake5 --file=tools/premake5.lua $ACTION and rebuild"
}

PLAN=$(configs | awk -v seed=$SEED 'BEGIN { srand(seed) } { print rand() "\t" $0 }' | sort -n | cut -f2-)
[ -n "$PLAN" ] || exit 1
new_results_dir "$TAG"
CSV=$DIR/tune.csv
echo "$PLAN" > "$DIR/plan.txt"
TOTAL=$(wc -l <<< "$PLAN" | tr -d ' ')
trap cleanup EXIT
start_monitors
record_env "groups: $TUNE_GROUPS" "sizes: $SIZES  reps: $REPS  seed: $SEED  profile: $PROFILE at n=$PROFILE_N" \
           "chunk tile: $CHUNK_TILE"

PROFILING=0
if [ "$OS" = linux ] && [ "$PROFILE" = 1 ] && command -v ncu > /dev/null; then
    PROFILING=1
    echo "label,kernel,n,dram_read_B_per_cell,dram_write_B_per_cell,l2_hit_pct,l1_hit_pct,occupancy_pct,smem_bank_conflicts,kernel_ms" \
        > "$DIR/profile.csv"
fi
METRICS=dram__bytes_read.sum,dram__bytes_write.sum,lts__t_sector_hit_rate.pct,l1tex__t_sector_hit_rate.pct,sm__warps_active.avg.pct_of_peak_sustained_active,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,gpu__time_duration.sum

profile() { # label kernel: one launch under ncu, condensed into one profile.csv row
    ncu --csv --print-units base -k regex:wave_step -c 1 --metrics $METRICS \
        "$BIN" run $PROFILE_N "$2" /dev/null ncu --reps=1 2> /dev/null |
        python3 -I -c '
import csv, sys
label, kernel, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
rows = csv.DictReader(l for l in sys.stdin if l.startswith(chr(34)))
m = {r["Metric Name"]: float(r["Metric Value"].replace(",", "")) for r in rows}
if not m:
    sys.exit("no ncu data")
cells = n ** 3
read, write = m["dram__bytes_read.sum"] / cells, m["dram__bytes_write.sum"] / cells
l2, l1 = m["lts__t_sector_hit_rate.pct"], m["l1tex__t_sector_hit_rate.pct"]
occ = m["sm__warps_active.avg.pct_of_peak_sustained_active"]
bank = m["l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum"]
ms = m["gpu__time_duration.sum"] / 1e6
print("%s,%s,%d,%.2f,%.2f,%.1f,%.1f,%.1f,%.0f,%.3f" % (label, kernel, n, read, write, l2, l1, occ, bank, ms))
' "$1" "$2" $PROFILE_N >> "$DIR/profile.csv" || echo "### ncu failed for $1 $2" | tee -a "$LOG"
}

i=0
while IFS='|' read -r group name options kernels expect; do
    i=$((i + 1))
    STEP="[$i/$TOTAL] $group $name"
    echo "### $STEP: building with $options" | tee -a "$LOG"
    echo "===== $group $name: $options" >> "$DIR/build.log"
    if ! build $options; then
        echo "### build failed for $group $name (see build.log)" | tee -a "$LOG"
        continue
    fi
    enter_bin_dir
    banner=$($BIN 2>&1 | grep "Kernel tunables")
    if [[ "$banner" != *"$expect"* ]]; then # a stale or mismatched build would measure the wrong configuration
        echo "### build check failed for $group $name: $banner" | tee -a "$LOG"
        continue
    fi
    for kernel in $kernels; do
        for n in $SIZES; do
            measure "$kernel n=$n" run "$n" "$kernel" "$CSV" "tune-$group-$name" --reps=$REPS
        done
        [ $PROFILING = 1 ] && profile "tune-$group-$name" "$kernel"
    done
done <<< "$PLAN"

sleep 3 # a few idle samples after the last measurement
echo "Done: $DIR"
if [ "$OS" = mac ]; then
    echo "Profile the winners in Xcode: a GPU capture (.gputrace) shows memory traffic, cache hits, occupancy"
fi
