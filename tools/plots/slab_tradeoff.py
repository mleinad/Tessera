"""Temporal blocking: effect of the slab size b at fixed k (cuda_tb1, n = 1076, 3 slots, block3d 32x1x16).

Points: median of 3 reps (bars = min-max) for k = 16, 32 at b = k, 2k, 4k and the automatic slab.
Lines: PCIe limit from Eq. 3 split into upload 8*cells*(1+(2k-1)/b)/k and download 8*cells/k, each over its
median nsys copy rate (full duplex), evaluated continuously in b. Grey: in-core (tb-incore, n=976).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "tools" / "results" / "cuda_tb1"
OUT = ROOT / "report" / "figures"
NAME = "slab_tradeoff"
N = 1076
KS = [16, 32]
STY = {16: dict(color="#1b7837", marker="v"), 32: dict(color="#00c060", marker="s")}

tb = pd.read_csv(RES / "tb.csv")
incore = tb[tb.label == "tb-incore"].gbps.median()
tb = tb[(tb.n == N) & (tb.buffer_mode == "pinned")].copy()
tb[["b", "k"]] = tb.label.str.extract(r"b(\d+)-s\d+(?:-k(\d+))?").fillna(1).astype(int)
g = tb[tb.k.isin(KS)].groupby(["k", "b"]).agg(med=("gbps", "median"), lo=("gbps", "min"),
                                                hi=("gbps", "max"), reps=("rep", "nunique")).reset_index()

rates = {"Host-to-Device": [], "Device-to-Host": []}
for k in (1, 8, 32):
    t = pd.read_csv(RES / "nsys" / f"n{N}-k{k}_engines_cuda_gpu_trace.csv")
    for d in rates:
        c = t[t.Name.str.contains(d)]
        rates[d].append(c["Bytes (MB)"] * 1e6 / c["Duration (ns)"])
h2d, d2h = (pd.concat(v).median() for v in rates.values())


def pcie_limit(k, b):
    cells = (N + 2) ** 3
    up = 8 * cells * (1 + (2 * k - 1) / b) / k
    down = 8 * cells / k
    return 12 * N**3 / max(up / (h2d * 1e9), down / (d2h * 1e9)) / 1e9


plt.rcParams.update({"font.size": 7})
fig, ax = plt.subplots(figsize=(3.33, 2.4), layout="constrained")
for k in KS:
    d = g[g.k == k].sort_values("b")
    r = np.geomspace(0.9, 16, 200)
    ax.plot(r, [pcie_limit(k, x * k) for x in r], ls=":", lw=1.0, color=STY[k]["color"])
    ax.errorbar(d.b / k, d.med, yerr=[d.med - d.lo, d.hi - d.med], lw=1.3, ms=4, capsize=1.2,
                mec="black", mew=0.4, label=f"k = {k} (measured)", **STY[k])
ax.axhline(incore, color="0.55", ls="-.", lw=0.9)
ax.text(0.95, incore * 1.04, f"in-core, n=976 ({incore:.0f} GB/s)", fontsize=6, color="0.4", va="bottom")
ax.plot([], [], ls=":", color="0.3", label="PCIe limit (model, Eq. 3)")
ax.set_xscale("log", base=2)
ax.set_xticks([1, 2, 4, 8, 16], ["1", "2", "4", "8", "16"])
ax.minorticks_off()
ax.set_xlim(0.9, 16)
ax.set_ylim(0, 420)
ax.set_xlabel("slab / k  (b/k)")
ax.set_ylabel("effective bandwidth [GB/s]")
ax.grid(color="0.9", lw=0.5)
ax.legend(frameon=False, fontsize=6, loc="lower right")

OUT.mkdir(parents=True, exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"{NAME}.{ext}", dpi=300 if ext == "png" else None)

print(f"n={N}; nsys copy rates H2D {h2d:.2f} GB/s, D2H {d2h:.2f} GB/s; in-core {incore:.1f} GB/s")
print(f"{'k':>3} {'b':>4} {'b/k':>5} {'GB/s':>6} {'min-max spread':>14} {'PCIe limit':>10} {'% of limit':>10}")
for r in g.itertuples():
    L = pcie_limit(r.k, r.b)
    print(f"{r.k:3d} {r.b:4d} {r.b / r.k:5.2f} {r.med:6.1f} {100 * (r.hi - r.lo) / r.med:13.2f}% {L:10.1f} "
          f"{100 * r.med / L:9.0f}%")
for k in KS:
    d = g[g.k == k].sort_values("b")
    print(f"k={k}: automatic slab vs b=k: {d.med.iloc[-1] / d.med.iloc[0]:.2f}x")
