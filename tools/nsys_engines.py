#!/usr/bin/env python3
"""How busy each GPU engine is in an nsys profile of the streamer (CUDA only).

The streamer overlaps three engines: the host-to-device copy engine (uploads), the device-to-host copy engine
(downloads) and the SMs (kernels). The busiest one is the bottleneck. For the steady part of the run (the
warm-up is skipped) this prints, per engine: busy % of the time, GB/s while busy and while averaged over the
window, how often uploads and downloads overlap, and the idle gaps in the upload stream (the drain at the end
of each streamer call).

  python3 tools/nsys_engines.py run.nsys-rep [--from 0.5] [--label X] [--csv out.csv]

Input: an .nsys-rep (exported with `nsys stats`) or the cuda_gpu_trace CSV that `nsys stats --report
cuda_gpu_trace --format csv` writes. --from: the fraction of the trace to skip (default 0.5: analyse the
second half). --csv appends one machine-readable row (with --label) to a CSV file.
Analysis only: it reads the profile afterwards, so it adds nothing to the run.
"""
import argparse
import csv
import os
import statistics
import subprocess
import sys


def load_trace(path):
    if path.endswith(".nsys-rep"):
        prefix = path[: -len(".nsys-rep")] + "_engines"
        subprocess.run(["nsys", "stats", "--report", "cuda_gpu_trace", "--format", "csv", "--force-export=true",
                        "--force-overwrite=true", "-o", prefix, path],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        path = prefix + "_cuda_gpu_trace.csv"
    events = []  # (start ns, end ns, engine, MB)
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            name = row["Name"]
            engine = "upload" if "Host-to-Device" in name else "download" if "Device-to-Host" in name else "kernel"
            if engine == "kernel" and name.startswith("[CUDA"):
                continue  # memsets and other copies: not part of the pipeline
            start = int(row["Start (ns)"])
            events.append((start, start + int(row["Duration (ns)"]), engine, float(row["Bytes (MB)"] or 0)))
    if not events:
        sys.exit(f"no GPU events in {path}")
    return events


def union_ns(intervals):
    """Total time covered by a set of possibly overlapping intervals (concurrent streams count once)."""
    total, cur_s, cur_e = 0, None, None
    for s, e in sorted(intervals):
        if cur_s is None:
            cur_s, cur_e = s, e
        elif s <= cur_e:
            cur_e = max(cur_e, e)
        else:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
    return total + (cur_e - cur_s if cur_s is not None else 0)


def overlap_ns(a, b):
    """Time during which an interval of `a` and an interval of `b` run at once."""
    a, b = sorted(a), sorted(b)
    total, j = 0, 0
    for s, e in a:
        while j < len(b) and b[j][1] <= s:
            j += 1
        k = j
        while k < len(b) and b[k][0] < e:
            total += max(0, min(e, b[k][1]) - max(s, b[k][0]))
            k += 1
    return total


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trace", help=".nsys-rep or cuda_gpu_trace CSV")
    ap.add_argument("--from", dest="skip", type=float, default=0.5, help="fraction of the trace to skip (warm-up)")
    ap.add_argument("--label", default="", help="label for the --csv row")
    ap.add_argument("--csv", help="append one summary row to this CSV")
    args = ap.parse_args()

    events = load_trace(args.trace)
    t0, t1 = min(e[0] for e in events), max(e[1] for e in events)
    w0 = t0 + args.skip * (t1 - t0)
    window = t1 - w0
    clip = {eng: [(max(s, w0), e) for s, e, g, _ in events if g == eng and e > w0] for eng in ("upload", "download", "kernel")}
    mb = {eng: sum(m for s, e, g, m in events if g == eng and s >= w0) for eng in ("upload", "download")}

    print(f"{os.path.basename(args.trace)}: window {window / 1e6:.1f} ms (trace after the first {args.skip:.0%})")
    row = {"label": args.label, "window_ms": round(window / 1e6, 1)}
    for eng in ("upload", "download", "kernel"):
        busy = union_ns(clip[eng])
        line = f"  {eng:<9} busy {busy / window * 100:5.1f}%"
        row[f"{eng}_busy_pct"] = round(busy / window * 100, 1)
        if eng in mb:
            while_busy = mb[eng] / 1e3 / (busy / 1e9) if busy else 0.0
            line += f"   {while_busy:6.2f} GB/s while busy, {mb[eng] / 1e3 / (window / 1e9):6.2f} GB/s averaged"
            row[f"{eng}_gbps_busy"] = round(while_busy, 2)
        print(line)
    both = overlap_ns(clip["upload"], clip["download"])
    print(f"  upload and download at once: {both / window * 100:.1f}% of the window")
    row["up_down_overlap_pct"] = round(both / window * 100, 1)

    ups = sorted(clip["upload"])
    gaps = [ups[i + 1][0] - ups[i][1] for i in range(len(ups) - 1) if ups[i + 1][0] - ups[i][1] > 100_000]  # > 0.1 ms
    if gaps:
        print(f"  upload gaps > 0.1 ms: {len(gaps)}, {sum(gaps) / 1e6:.1f} ms in total "
              f"({sum(gaps) / window * 100:.1f}%), median {statistics.median(gaps) / 1e6:.2f} ms")
    row["upload_gap_pct"] = round(sum(gaps) / window * 100, 1)

    busiest = max(("upload", "download", "kernel"), key=lambda g: row[f"{g}_busy_pct"])
    print(f"  busiest: {busiest}")
    row["busiest"] = busiest

    if args.csv:
        new = not os.path.exists(args.csv) or os.path.getsize(args.csv) == 0
        with open(args.csv, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)


if __name__ == "__main__":
    main()
