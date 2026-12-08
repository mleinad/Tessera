"""In-core kernel comparison per platform: % of measured ceiling vs grid size.

cuda_v3 (device) and metal_v3 (shared), final mode, 10 reps, old default tunables (block3d 32x2x8,
tile 32x16). Median over reps, bars = min-max. Ceiling = median update_stream in the primary sweeps.
Paired comparison of the two best kernels per platform across sizes: per-size ratio of medians,
exact Wilcoxon signed-rank test and sign count.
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
NAME = "incore_kernels"

KMAP = {"naive3d": "block3d", "tiled": "tiled25d", "tiled_chunked": "tiled25d_zchunk"}
STYLE = {"naive": dict(color="black", marker="D"),
         "block3d": dict(color="#1f4e9c", marker="o"),
         "tiled25d": dict(color="#e08214", marker="s")}
PLAT = {"cuda": ("cuda_v3", ["cuda_v3", "cuda_slots1", "cuda_tb1"], "CUDA, RTX 3070 Ti (device memory)"),
        "metal": ("metal_v3", ["metal_v3", "mac_ooc1", "metal_slots1"], "Metal, M4 Pro (unified memory)")}
pat = re.compile(r"update_stream [\d.]+ GB/buffer: median\s+([\d.]+) GB/s")

plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5})
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5), sharey=True, layout="constrained")
report = []
for ax, (p, (folder, ceil_dirs, title)) in zip(axes, PLAT.items()):
    ceiling = float(np.median([float(m) for d in ceil_dirs for m in pat.findall((RES / d / "sweep.log").read_text())]))
    d = pd.read_csv(RES / folder / "final.csv")
    d["kernel"] = d.kernel.replace(KMAP)
    d["pct"] = 100 * d.gbps / ceiling
    g = d.groupby(["kernel", "n"]).agg(gb=("grid_gb", "first"), med=("pct", "median"), lo=("pct", "min"),
                                       hi=("pct", "max"), reps=("rep", "nunique")).reset_index()
    for k, st in STYLE.items():
        s = g[g.kernel == k].sort_values("gb")
        ax.errorbar(s.gb, s.med, yerr=[s.med - s.lo, s.hi - s.med], lw=1.2, ms=3.5, capsize=1.2,
                    elinewidth=0.6, mec="black", mew=0.3, label=k, **st)
    ax.set_title(f"{title}, ceiling {ceiling:.1f} GB/s")
    ax.set_xlabel("grid size, 2·(n+2)³·4 B  [GB]")
    ax.set_xlim(0, 14.5)
    ax.grid(color="0.9", lw=0.5)
    report.append((p, ceiling, g))
axes[0].set_ylim(0, 105)
axes[0].set_ylabel("effective bandwidth, % of measured ceiling")
axes[0].legend(frameon=False, fontsize=6.5, loc="lower right")

OUT.mkdir(parents=True, exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"{NAME}.{ext}", dpi=300 if ext == "png" else None)

for p, ceiling, g in report:
    print(f"\n== {p.upper()} (ceiling {ceiling:.1f} GB/s), sizes {g.gb.min():.2f}-{g.gb.max():.2f} GB, "
          f"reps/point {sorted(g.reps.unique())}")
    piv = g.pivot(index="n", columns="kernel", values="med")
    summ = piv.agg(["median", "min", "max"]).T.sort_values("median", ascending=False)
    for k, r in summ.iterrows():
        print(f"  {k:<9} % of ceiling: median {r['median']:.1f} [{r['min']:.1f}-{r['max']:.1f}]")
    spread = (100 * (g.hi - g.lo) / g.med).max()
    print(f"  max rep spread (min-max / median): {spread:.1f}%")
    first, second = summ.index[:2]
    ratio = piv[first] / piv[second]
    w = stats.wilcoxon(piv[first], piv[second], method="exact")
    print(f"  {first} vs {second}: ratio median {ratio.median():.3f} [{ratio.min():.3f}-{ratio.max():.3f}], "
          f"{first} faster at {(ratio > 1).sum()}/{len(ratio)} sizes, Wilcoxon signed-rank p = {w.pvalue:.2g}")
