"""Engine busy % per k from the nsys GPU traces (cuda_tb1, n = 1076, 3 slots, automatic slab).

Window = second half of each trace (warm-up skipped), as in engines.csv. Busy = union of that engine's
intervals in the window. PCIe busy (either direction) = union of H2D and D2H intervals.
"""
import re
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "tools" / "results" / "cuda_tb1"
OUT = ROOT / "report" / "figures"
NAME = "nsys_busy"
N = 1076
SKIP = 0.5  # fraction of the trace skipped as warm-up (same as engines.csv)


def merge(iv):
    out = []
    for s, e in sorted(iv):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def length(iv):
    return sum(e - s for s, e in iv)


def intersect(a, b):
    i = j = tot = 0
    while i < len(a) and j < len(b):
        tot += max(0, min(a[i][1], b[j][1]) - max(a[i][0], b[j][0]))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return tot


prof = pd.read_csv(RES / "profiled.csv")
print("n values in profiled.csv:", sorted(prof.n.unique()))
assert N in prof.n.values, f"n={N} missing from profiled.csv"
ks = sorted({int(re.search(r"-k(\d+)", l).group(1)) for l in prof[prof.n == N].label})
print(f"k values at n={N}:", ks)

rows = []
for k in ks:
    t = pd.read_csv(RES / "nsys" / f"n{N}-k{k}_engines_cuda_gpu_trace.csv")
    t["end"] = t["Start (ns)"] + t["Duration (ns)"]
    t["eng"] = ["h2d" if "Host-to-Device" in s else "d2h" if "Device-to-Host" in s
                else None if s.startswith("[CUDA") else "kernel" for s in t.Name]
    t = t[t.eng.notna()]
    t0, t1 = t["Start (ns)"].min(), t["end"].max()
    w0 = t0 + SKIP * (t1 - t0)
    win = t1 - w0
    iv = {g: merge([(max(s, w0), e) for s, e in zip(t["Start (ns)"][t.eng == g], t["end"][t.eng == g]) if e > w0])
          for g in ("h2d", "d2h", "kernel")}
    h, d, kb = (100 * length(iv[g]) / win for g in ("h2d", "d2h", "kernel"))
    ov = 100 * intersect(iv["h2d"], iv["d2h"]) / win
    un = 100 * length(merge(iv["h2d"] + iv["d2h"])) / win
    rows.append(dict(k=k, window_ms=win / 1e6, h2d=h, d2h=d, kernel=kb, pcie_union=un, overlap=ov))
r = pd.DataFrame(rows)

print("PCIe busy method: union of H2D and D2H intervals (interval data present)")
print(r.round(1).to_string(index=False))
for x in r.itertuples():
    ok = max(x.h2d, x.d2h) <= x.pcie_union <= 100
    ident = abs(x.pcie_union - (x.h2d + x.d2h - x.overlap)) < 1e-6
    print(f"check k={x.k}: max(H2D,D2H)={max(x.h2d, x.d2h):.1f} <= union={x.pcie_union:.1f} <= 100: "
          f"{'PASS' if ok else 'FAIL'}; union == H2D+D2H-overlap: {'PASS' if ident else 'FAIL'}")
    assert ok

bars = [("h2d", "H2D busy", "#2166ac", ""), ("d2h", "D2H busy", "#92c5de", "///"),
        ("kernel", "kernel busy", "#00c060", ""), ("pcie_union", "PCIe busy (either direction)", "0.45", "...")]
plt.rcParams.update({"font.size": 7, "hatch.linewidth": 0.5})
fig, ax = plt.subplots(figsize=(3.33, 2.2))
w = 0.2
for i, (col, lab, c, hatch) in enumerate(bars):
    x = [j + (i - 1.5) * w for j in range(len(r))]
    b = ax.bar(x, r[col], w, label=lab, color=c, edgecolor="black", linewidth=0.4, hatch=hatch)
    if col == "kernel":
        ax.bar_label(b, labels=[f"{v:.0f}" for v in r[col]], padding=1, fontsize=6)
ax.set_xticks(range(len(r)), [f"k = {k}" for k in r.k])
ax.set_ylim(0, 100)
ax.set_ylabel("busy (% of pass time)")
ax.grid(axis="y", color="0.9", lw=0.5)
ax.set_axisbelow(True)
fig.legend(loc="lower center", ncol=2, frameon=False, fontsize=6)
fig.tight_layout(rect=(0, 0.17, 1, 1))

OUT.mkdir(parents=True, exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"{NAME}.{ext}", dpi=300 if ext == "png" else None)
