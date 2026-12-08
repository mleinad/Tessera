"""CUDA tuning explained by DRAM traffic (cuda_tune1, n = 512).

(a) block3d 32xYxZ: ncu DRAM reads per cell vs block depth Z, with the 8 + 8/Z model.
(b) all 32 configs: useful bandwidth (tune.csv, median of 5 reps at n=512; NOT ncu kernel_ms) vs ncu DRAM
    bytes per cell (read + write). Curve = 12 B * ceiling / bytes (DRAM moving the ncu bytes at the update_stream ceiling), ceiling = median update_stream.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "tools" / "results"
OUT = ROOT / "report" / "figures"
NAME = "dram_traffic"
N = 512

pat = re.compile(r"update_stream [\d.]+ GB/buffer: median\s+([\d.]+) GB/s")
ceiling = float(np.median([float(m) for d in ("cuda_v3", "cuda_slots1", "cuda_tb1")
                           for m in pat.findall((RES / d / "sweep.log").read_text())]))

KMAP = {"naive3d": "block3d", "tiled": "tiled25d", "tiled_chunked": "tiled25d_zchunk"}
STYLE = {"block3d": dict(color="#1f4e9c", marker="o"),
         "tiled25d": dict(color="#e08214", marker="s"),
         "tiled25d_zchunk": dict(color="#4dac26", marker="^")}

prof = pd.read_csv(RES / "cuda_tune1/profile.csv")
prof["kernel"] = prof.kernel.replace(KMAP)
tune = pd.read_csv(RES / "cuda_tune1/tune.csv")
tune["kernel"] = tune.kernel.replace(KMAP)
bw = tune[tune.n == N].groupby(["label", "kernel"]).gbps.agg(["median", "min", "max"]).reset_index()
d = prof.merge(bw, on=["label", "kernel"])
d["bytes"] = d.dram_read_B_per_cell + d.dram_write_B_per_cell
d["ns_cell"] = 12 / d["median"]                     # ns per cell from useful bandwidth
d["dram_gbps"] = d["median"] * d["bytes"] / 12      # implied DRAM throughput
b3 = d[d.kernel == "block3d"].copy()
b3[["Y", "Z"]] = b3.label.str.extract(r"32x(\d+)x(\d+)").astype(int)

plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.5), layout="constrained",
                             gridspec_kw=dict(width_ratios=[1, 1.4]))

# (a) reads vs Z
z = np.array([1, 2, 4, 8, 16])
a1.plot(z, 8 + 8 / z, ls="--", color="0.4", lw=1.0, label="model 8 + 8/Z")
ymark = {1: "o", 2: "s", 4: "^", 8: "D"}
for y, gy in b3.groupby("Y"):
    gy = gy.sort_values("Z")
    a1.plot(gy.Z, gy.dram_read_B_per_cell, ls="none", marker=ymark[y], ms=4.5, mfc="none",
            mec="#1f4e9c", mew=1.0, label=f"block3d 32×{y}×Z")
a1.set_xscale("log", base=2)
a1.set_xticks(z, [str(v) for v in z])
a1.minorticks_off()
a1.set_xlabel("block depth Z")
a1.set_ylabel("DRAM reads [B/cell]")
a1.set_title("(a) DRAM reads vs block depth")
a1.grid(color="0.9", lw=0.5)
a1.legend(frameon=False, fontsize=6)

# (b) bandwidth vs DRAM bytes
xb = np.linspace(11.5, 19.5, 100)
a2.plot(xb, 12 * ceiling / xb, color="0.3", lw=1.0, ls="--",
        label=f"DRAM at stream ceiling: 12 B × {ceiling:.1f} GB/s ÷ bytes")
for k, st in STYLE.items():
    m = d.kernel == k
    a2.errorbar(d.bytes[m], d["median"][m], yerr=[d["median"][m] - d["min"][m], d["max"][m] - d["median"][m]],
                ls="none", ms=4, mec="black", mew=0.4, elinewidth=0.6, label=k, **st)
best = b3.loc[b3["median"].idxmax()]
a2.annotate(f"32×{best.Y}×{best.Z}", (best.bytes, best["median"]), xytext=(8, -2), textcoords="offset points",
            fontsize=6, va="center")
a2.set_xlabel("DRAM traffic (ncu, read + write) [B/cell]")
a2.set_ylabel("effective bandwidth [GB/s]")
a2.set_title(f"(b) bandwidth vs DRAM traffic, n = {N}")
a2.set_xlim(11.5, 19.5)
a2.set_ylim(200, 380)
a2.grid(color="0.9", lw=0.5)
a2.legend(frameon=False, fontsize=6, loc="upper right")

OUT.mkdir(parents=True, exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"{NAME}.{ext}", dpi=300 if ext == "png" else None)

# --- statistics ---
print(f"CUDA ceiling {ceiling:.1f} GB/s")
res = b3.dram_read_B_per_cell - (8 + 8 / b3.Z)
print("\n(a) block3d reads vs 8+8/Z:")
for zz, gz in b3.groupby("Z"):
    print(f"  Z={zz:2d}: measured {gz.dram_read_B_per_cell.min():.2f}-{gz.dram_read_B_per_cell.max():.2f}"
          f"  model {8 + 8 / zz:.2f}")
print(f"  |residual| Z>=2: max {res[b3.Z >= 2].abs().max():.2f} B/cell; Z=1: {res[b3.Z == 1].mean():+.2f} B/cell")
print("\n(b) block3d, ns/cell vs DRAM bytes (OLS):")
lr = stats.linregress(b3.bytes, b3.ns_cell)
print(f"  slope {lr.slope * 1e3:.3f} ps/B -> {1 / lr.slope:.0f} GB/s, intercept {lr.intercept * 1e3:.1f} ps/cell, "
      f"R^2 = {lr.rvalue**2:.3f}, p = {lr.pvalue:.1g}, n = {len(b3)}")
for k in STYLE:
    s = d[d.kernel == k]
    rho, p = stats.spearmanr(s.bytes, s["median"])
    print(f"  Spearman(bytes, GB/s) {k:<16} rho = {rho:+.2f} (p = {p:.2g}, n = {len(s)});"
          f"  implied DRAM throughput {100 * s.dram_gbps.min() / ceiling:.0f}-{100 * s.dram_gbps.max() / ceiling:.0f}% of ceiling")
print(f"\n  best block3d 32x{best.Y}x{best.Z}: {best.bytes:.2f} B/cell, {best['median']:.1f} GB/s, "
      f"DRAM {best.dram_gbps:.0f} GB/s ({100 * best.dram_gbps / ceiling:.0f}% of ceiling)")
w = b3.loc[b3["median"].idxmin()]
print(f"  worst block3d 32x{w.Y}x{w.Z}: {w.bytes:.2f} B/cell, {w['median']:.1f} GB/s, "
      f"occupancy {w.occupancy_pct}%")
print("  block3d 12.56 B/cell group:", b3[b3.bytes.round(2) == 12.56][["label", "median", "occupancy_pct"]].values.tolist())
