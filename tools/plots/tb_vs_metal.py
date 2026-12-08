"""RQ2: effective bandwidth vs temporal-blocking factor k, CUDA (cuda_tb1) vs Metal unified, per grid size.

CUDA: cuda_tb1, 3 slots, automatic slab (largest slab run per n, k), tuned block3d 32x1x16, median of 3 reps.
Metal: naive, mac_ooc1 + metal_slots1 pooled; interpolated linearly in n on ns/cell where n differs.
In-core: tb-incore, device mode, n = 976 (only size measured; same GB/s assumed for larger n = extrapolated).
PCIe limit (model): Eq. 3 split into its upload part 8*cells*(1+(2k-1)/b)/k  [k=1: 8*cells*(1+1/b)]
  and download part 8*cells/k  [k=1: 4*cells], each over its own median per-copy nsys rate
  (full-duplex link): step time >= max(up/H2D, down/D2H).
k*: crossing of CUDA and Metal, linear interpolation in log2(k).
"""
import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "tools" / "results"
OUT = ROOT / "report" / "figures"
NAME = "tb_vs_metal"
VRAM_GB = 8.04
KS = [1, 2, 4, 8, 16, 32]

# --- CUDA temporal blocking ---
tb = pd.read_csv(RES / "cuda_tb1/tb.csv")
incore = tb[tb.label == "tb-incore"]
incore_gbps, incore_n = incore.gbps.median(), int(incore.n.iloc[0])
tb = tb[tb.buffer_mode == "pinned"].copy()
tb[["b", "k"]] = tb.label.str.extract(r"b(\d+)-s\d+(?:-k(\d+))?").fillna(1).astype(int)
tb = tb[tb.b == tb.groupby(["n", "k"]).b.transform("max")]
cu = tb.groupby(["n", "k"]).agg(med=("gbps", "median"), lo=("gbps", "min"), hi=("gbps", "max"),
                                b=("b", "first"), gb=("grid_gb", "first")).reset_index()
sizes = sorted(cu.n.unique())

# --- Metal, interpolated in n on ns/cell ---
me = pd.concat([pd.read_csv(RES / f) for f in ("mac_ooc1/final.csv", "metal_slots1/final.csv")])
me = me[me.kernel == "naive"]
me_ns = (me.ms_per_step * 1e6 / me.n**3).groupby(me.n).median()


def metal_gbps(n):
    return 12 / np.interp(n, me_ns.index, me_ns.values)


# --- PCIe limit from Eq. 3 (upload / download parts) and nsys copy rates ---
rates = {"Host-to-Device": [], "Device-to-Host": []}
for k in (1, 8, 32):
    t = pd.read_csv(RES / f"cuda_tb1/nsys/n1076-k{k}_engines_cuda_gpu_trace.csv")
    for d in rates:
        c = t[t.Name.str.contains(d)]
        rates[d].append(c["Bytes (MB)"] * 1e6 / c["Duration (ns)"])  # GB/s
h2d, d2h = (pd.concat(v).median() for v in rates.values())


def pcie_limit_gbps(n, k, b):
    cells = (n + 2) ** 3
    up = 8 * cells * (1 + 1 / b) if k == 1 else 8 * cells * (1 + (2 * k - 1) / b) / k
    down = 4 * cells if k == 1 else 8 * cells / k
    t = max(up / (h2d * 1e9), down / (d2h * 1e9))
    return 12 * n**3 / t / 1e9


def kstar(g, ref):
    for (k0, y0), (k1, y1) in zip(g[["k", "med"]].values[:-1], g[["k", "med"]].values[1:]):
        if y0 < ref <= y1:
            x0, x1 = math.log2(k0), math.log2(k1)
            return 2 ** (x0 + (ref - y0) / (y1 - y0) * (x1 - x0))
    return None


# --- plot ---
plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5})
fig, axes = plt.subplots(1, len(sizes), figsize=(7.0, 2.5), sharey=True, layout="constrained")
summary = []
for ax, n in zip(axes, sizes):
    g = cu[cu.n == n].sort_values("k")
    mref = metal_gbps(n)
    lim = [pcie_limit_gbps(n, k, b) for k, b in zip(g.k, g.b)]
    ax.plot(g.k, lim, ls=":", color="0.35", lw=1.1, label="CUDA PCIe limit (model, Eq. 3)")
    ax.axhline(incore_gbps, color="0.55", ls="-.", lw=0.9,
               label=f"CUDA in-core (n={incore_n}; extrapolated for larger n)")
    ax.axhline(mref, color="black", ls="-", lw=1.2, label="Metal unified, naive (interpolated to same n)")
    ax.errorbar(g.k, g.med, yerr=[g.med - g.lo, g.hi - g.med], color="#00c060", marker="s", ms=3.5,
                mec="#006b35", mew=0.5, lw=1.3, capsize=1.2, elinewidth=0.7,
                label="CUDA temporal blocking (measured)")
    ks = kstar(g, mref)
    if ks:
        ax.axvline(ks, color="#006b35", ls="--", lw=0.7)
        ax.text(ks * 0.93, 13, f"k*≈{ks:.0f}", ha="right", va="bottom", fontsize=6.5, color="#006b35")
    gb = g.gb.iloc[0]
    ax.set_title(f"n = {n} ({gb:.1f} GB{', fits VRAM' if gb < VRAM_GB else ''})")
    ax.set_xscale("log", base=2)
    ax.set_xticks(KS, [str(k) for k in KS])
    ax.minorticks_off()
    ax.set_xlabel("k (steps per transfer)")
    ax.grid(color="0.9", lw=0.5)
    summary.append((n, gb, g, lim, mref, ks, n in me_ns.index))
ax0 = axes[0]
ax0.set_yscale("log")
ax0.set_yticks([10, 20, 50, 100, 200, 400], ["10", "20", "50", "100", "200", "400"])
ax0.set_ylim(10, 500)
ax0.set_ylabel("effective bandwidth [GB/s]")
h, l = ax0.get_legend_handles_labels()
order = [3, 2, 0, 1]
fig.legend([h[i] for i in order], [l[i] for i in order], loc="outside lower center", ncol=2, frameon=False,
           fontsize=6.5)
fig.get_layout_engine().set(w_pad=0.02, wspace=0.02)

OUT.mkdir(parents=True, exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"{NAME}.{ext}", dpi=300 if ext == "png" else None)

print(f"nsys copy rates (median per copy, k=1/8/32 traces): H2D {h2d:.2f} GB/s, D2H {d2h:.2f} GB/s")
print(f"CUDA in-core n={incore_n}: {incore_gbps:.1f} GB/s")
for n, gb, g, lim, mref, ks, exact in summary:
    lo_hi = me_ns.index[me_ns.index <= n].max(), me_ns.index[me_ns.index >= n].min()
    src = "exact" if exact else f"interpolated between n={lo_hi[0]} and {lo_hi[1]}"
    print(f"\nn={n} ({gb:.2f} GB): Metal {mref:.1f} GB/s ({src}); k* = {ks:.1f}" if ks else
          f"\nn={n}: Metal {mref:.1f}; no crossing")
    for (k, b, m), L in zip(g[["k", "b", "med"]].values, lim):
        print(f"  k={int(k):2d} b={int(b):3d}  CUDA {m:6.1f}  PCIe limit {L:6.1f}  ({100 * m / L:4.0f}% of limit)"
              f"  CUDA/Metal {m / mref:5.3f}")
