"""Effective (useful) bandwidth vs grid size: Metal unified vs CUDA out-of-core strategies.

Series (median over reps, bars = min-max):
  Metal naive, shared       mac_ooc1 + metal_slots1 pooled (same plan run twice)
  CUDA managed              oversub-test, label ooc-managed, block3d 32x2x8
  CUDA streamer level 1/2   cuda_slots1, slab 64, k=1, slots 1 / 2, block3d 32x2x8
  CUDA temporal blocking    cuda_tb1, 3 slots, automatic slab, k = 4/8/32, block3d 32x1x16
"""
import re
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "tools" / "results"
OUT = ROOT / "report" / "figures"
NAME = "bandwidth_vs_size"
VRAM_GB = 8.04        # free CUDA VRAM at start (decimal GB; banner printed 7.66 GiB total)
METAL_WS_GB = 19.07   # Metal recommendedMaxWorkingSetSize, 17.76 GiB in decimal GB
K_SHOW = [4, 8, 32]

KMAP = {"naive3d": "block3d", "tiled": "tiled25d", "tiled_chunked": "tiled25d_zchunk"}


def load(path):
    d = pd.read_csv(RES / path)
    d["kernel"] = d["kernel"].replace(KMAP)
    return d


def agg(d):
    g = d.groupby("n").agg(gb=("grid_gb", "first"), med=("gbps", "median"),
                           lo=("gbps", "min"), hi=("gbps", "max"), reps=("gbps", "size"))
    return g.reset_index().sort_values("gb")


series = []  # (legend label, aggregated frame, style)

metal = pd.concat([load("mac_ooc1/final.csv"), load("metal_slots1/final.csv")])
series.append(("Metal naive, unified memory", agg(metal[metal.kernel == "naive"]),
               dict(color="black", marker="D", ls="-")))

ov = load("oversub-test/ooc.csv")
series.append(("CUDA managed (cudaMallocManaged)", agg(ov[ov.label == "ooc-managed"]),
               dict(color="#d7191c", marker="X", ls="-")))

sl = load("cuda_slots1/ooc.csv")
sl["slots"] = sl.label.str.extract(r"-s(\d+)-").astype(int)
series.append(("CUDA streamer, level 1 (1 slot)", agg(sl[sl.slots == 1]),
               dict(color="#92c5de", marker="o", ls="--", mfc="white")))
series.append(("CUDA streamer, level 2 (2 slots)", agg(sl[sl.slots == 2]),
               dict(color="#2166ac", marker="o", ls="-")))

tb = load("cuda_tb1/tb.csv")
tb = tb[tb.buffer_mode == "pinned"].copy()
tb[["slab", "slots", "k"]] = tb.label.str.extract(r"b(\d+)-s(\d+)(?:-k(\d+))?").fillna(1).astype(int)
# automatic slab = largest slab run for each (n, k); the smaller ones are the slab trade-off at n=1076
tb = tb[tb.slab == tb.groupby(["n", "k"]).slab.transform("max")]
tb_styles = {4: dict(color="#a6dba0", marker="^", ls=":"),
             8: dict(color="#1b7837", marker="v", ls="-."),
             32: dict(color="#00c060", marker="s", ls="-")}
for k in K_SHOW:
    series.append((f"CUDA temporal blocking, k={k}", agg(tb[tb.k == k]), tb_styles[k]))

plt.rcParams.update({"font.size": 8, "axes.titlesize": 9})
fig, ax = plt.subplots(figsize=(6.4, 4.6))
for lab, g, st in series:
    ax.errorbar(g.gb, g.med, yerr=[g.med - g.lo, g.hi - g.med], label=lab, ms=4.5, lw=1.3,
                mec=st["color"], capsize=1.5, elinewidth=0.8, **st)
for x in (VRAM_GB, METAL_WS_GB):
    ax.axvline(x, color="0.4", ls="--", lw=0.9)
ax.text(VRAM_GB + 0.15, 30, f"← CUDA VRAM\n    {VRAM_GB} GB usable", ha="left", va="center",
        fontsize=6.5, color="0.3")
ax.text(METAL_WS_GB - 0.15, 30, f"Metal GPU working set →\n{METAL_WS_GB} GB", ha="right",
        va="center", fontsize=6.5, color="0.3")
ax.set_yscale("log")
ax.set_yticks([5, 10, 20, 50, 100, 200, 400], ["5", "10", "20", "50", "100", "200", "400"])
ax.set_ylim(5, 450)
ax.set_xlim(0, 20.0)
ax.set_xlabel("grid size, 2·(n+2)³·4 B  [GB]")
ax.set_ylabel("effective bandwidth, 12 B·n³ / step time  [GB/s]")
ax.set_title("Effective bandwidth vs grid size")
ax.grid(which="both", axis="y", color="0.9", lw=0.5)
ax.legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, frameon=False)
fig.tight_layout()

OUT.mkdir(parents=True, exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"{NAME}.{ext}", dpi=300 if ext == "png" else None)

print("TB rows used (label per n):")
for (k, n), lab in tb[tb.k.isin(K_SHOW)].groupby(["k", "n"]).label.first().items():
    print(f"  k={k:2d} n={n}: {lab}")
for lab, g, _ in series:
    print(f"\n{lab}  (reps/size: {sorted(g.reps.unique())})")
    print("  " + "  ".join(f"{gb:.2f}GB:{m:.1f}" for gb, m in zip(g.gb, g.med)))
