"""CUDA managed memory vs explicit pinned streamer (oversub-test, same run, same sizes, block3d 32x2x8).

Pinned = level-1 streamer (slab 64, 1 slot, k=1). Reference line = PCIe upload limit on effective
bandwidth at k=1: 12 B/cell * H2D rate / H2D bytes per cell per step, both from the nsys trace
cuda_tb1/nsys/n1076-k1 (median per-copy H2D throughput; bytes rounded to the 8 B/cell of u + u_prev).
"""
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "tools" / "results"
OUT = ROOT / "report" / "figures"
NAME = "pinned_vs_managed"
VRAM_GB = 8.04  # usable CUDA VRAM (README sec. 1)

# --- PCIe reference from the k=1 nsys trace ---
tr = pd.read_csv(RES / "cuda_tb1/nsys/n1076-k1_engines_cuda_gpu_trace.csv")
up = tr[tr.Name.str.contains("Host-to-Device")]
kern = tr[~tr.Name.str.contains("memcpy")]
h2d_gbps = (up["Bytes (MB)"] * 1e6 / up["Duration (ns)"]).median()  # MB/ns*1e6 = GB/s
prof = pd.read_csv(RES / "cuda_tb1/profiled.csv")
prof = prof[prof.label.str.endswith("-k1")].iloc[0]
n_tr = int(prof.n)
slab = int(prof.label.split("-")[1][1:])           # stream-b256-s3-k1 -> 256
slabs_per_step = -(-n_tr // slab)                  # ceil
steps = len(kern) / slabs_per_step                 # one kernel per slab per step at k=1
up_B_cell = up["Bytes (MB)"].sum() * 1e6 / (n_tr**3 * steps)
pcie_bound = 12 * h2d_gbps / round(up_B_cell)

# --- benchmark data ---
d = pd.read_csv(RES / "oversub-test/ooc.csv")
agg = lambda x: x.groupby("grid_gb").gbps.agg(med="median", lo="min", hi="max", reps="size").reset_index()
series = [("CUDA managed (cudaMallocManaged)", agg(d[d.label == "ooc-managed"]),
           dict(color="#d7191c", marker="X", ls="-")),
          ("CUDA pinned streamer, level 1 (slab 64, 1 slot)", agg(d[d.label == "ooc-pinned-b64"]),
           dict(color="#92c5de", marker="o", ls="--", mfc="white"))]

plt.rcParams.update({"font.size": 8, "axes.titlesize": 9})
fig, ax = plt.subplots(figsize=(6.4, 4.2))
for lab, g, st in series:
    ax.errorbar(g.grid_gb, g.med, yerr=[g.med - g.lo, g.hi - g.med], label=lab, ms=5, lw=1.3,
                mec=st["color"], capsize=1.5, elinewidth=0.8, **st)
ax.axhline(pcie_bound, color="0.25", ls=":", lw=1.2,
           label=f"PCIe upload limit, k=1 (model): 12 B × {h2d_gbps:.1f} GB/s ÷ {round(up_B_cell)} B")
ax.axvline(VRAM_GB, color="0.4", ls="--", lw=0.9)
ax.text(VRAM_GB + 0.12, 60, f"← CUDA VRAM\n    {VRAM_GB} GB usable", ha="left", va="center",
        fontsize=6.5, color="0.3")
ax.set_yscale("log")
ax.set_yticks([5, 10, 20, 50, 100, 200, 400], ["5", "10", "20", "50", "100", "200", "400"])
ax.set_ylim(5, 450)
ax.set_xlim(0, 11.2)
ax.set_xlabel("grid size, 2·(n+2)³·4 B  [GB]")
ax.set_ylabel("effective bandwidth, 12 B·n³ / step time  [GB/s]")
ax.set_title("CUDA: managed vs pinned streaming")
ax.grid(which="both", axis="y", color="0.9", lw=0.5)
ax.legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=1, frameon=False)
fig.tight_layout()

OUT.mkdir(parents=True, exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"{NAME}.{ext}", dpi=300 if ext == "png" else None)

print(f"nsys k=1: H2D {h2d_gbps:.2f} GB/s per copy, {up_B_cell:.2f} B/cell/step uploaded over {steps:.0f} steps"
      f" -> PCIe limit {pcie_bound:.1f} GB/s effective")
m, p = series[0][1].set_index("grid_gb"), series[1][1].set_index("grid_gb")
print(f"{'GB':>6} {'managed':>8} {'pinned':>7} {'man/pin':>7}  reps(m,p)")
for gb in m.index:
    print(f"{gb:6.2f} {m.med[gb]:8.1f} {p.med[gb]:7.1f} {m.med[gb]/p.med[gb]:7.2f}  {m.reps[gb]},{p.reps[gb]}")
