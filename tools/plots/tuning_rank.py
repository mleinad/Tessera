"""Tuning: rank the 32 kernel configs on each platform (cuda_tune1 vs metal_tune1).

Dot = geometric mean over n = 394/512/791/976 of the median-over-reps useful bandwidth,
as % of the platform's measured ceiling (update_stream). Whisker = min-max over n.
Shaded rows = within 1 % of the platform's best (treated as tied).
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import kendalltau

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "tools" / "results"
OUT = ROOT / "report" / "figures"
NAME = "tuning_rank"
TIE = 0.01  # configs within 1 % of the best are drawn as tied

# Measured bandwidth ceiling: median of the update_stream medians in the primary sweeps
# (the tuning sweeps themselves do not run update_stream).
CEIL_SWEEPS = {"cuda": ["cuda_v3", "cuda_slots1", "cuda_tb1"],
               "metal": ["metal_v3", "mac_ooc1", "metal_slots1"]}
pat = re.compile(r"update_stream [\d.]+ GB/buffer: median\s+([\d.]+) GB/s")
ceiling = {p: float(np.median([float(m) for d in dirs
                               for m in pat.findall((RES / d / "sweep.log").read_text())]))
           for p, dirs in CEIL_SWEEPS.items()}

KMAP = {"naive3d": "block3d", "tiled": "tiled25d", "tiled_chunked": "tiled25d_zchunk"}
STYLE = {"block3d": dict(color="#1f4e9c", marker="o"),
         "tiled25d": dict(color="#e08214", marker="s"),
         "tiled25d_zchunk": dict(color="#4dac26", marker="^")}


def config_name(label, kernel):
    shape = label.split("-", 2)[2].replace("x", "×")
    if label.startswith("tune-chunk-"):
        tile, c = shape.split("-")
        return f"zchunk {tile} {c}"
    return {"block3d": "block3d", "tiled25d": "tiled", "tiled25d_zchunk": "zchunk"}[kernel] + " " + shape


def summarise(platform, folder):
    d = pd.read_csv(RES / folder / "tune.csv")
    d["kernel"] = d["kernel"].replace(KMAP)
    med = d.groupby(["label", "kernel", "n"])["gbps"].median().reset_index()
    med["pct"] = 100 * med["gbps"] / ceiling[platform]
    s = med.groupby(["label", "kernel"])["pct"].agg(
        gmean=lambda x: float(np.exp(np.log(x).mean())), lo="min", hi="max").reset_index()
    s["name"] = [config_name(l, k) for l, k in zip(s["label"], s["kernel"])]
    s = s.sort_values("gmean", ascending=False).reset_index(drop=True)
    s["rank"] = np.arange(1, len(s) + 1)
    s["tied"] = s["gmean"] >= (1 - TIE) * s["gmean"].iloc[0]
    return s


S = {"cuda": summarise("cuda", "cuda_tune1"), "metal": summarise("metal", "metal_tune1")}
both = S["cuda"].merge(S["metal"], on=["label", "kernel"], suffixes=("_c", "_m"))
tau, p_tau = kendalltau(both["rank_c"], both["rank_m"])

plt.rcParams.update({"font.size": 7, "axes.titlesize": 8, "axes.labelsize": 7.5})
fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.6), sharex=True)
titles = {"cuda": f"CUDA, RTX 3070 Ti (ceiling {ceiling['cuda']:.1f} GB/s)",
          "metal": f"Metal, M4 Pro (ceiling {ceiling['metal']:.1f} GB/s)"}
for ax, p in zip(axes, ["cuda", "metal"]):
    s = S[p]
    y = s["rank"].to_numpy()
    for i in s.index[s["tied"]]:
        ax.axhspan(y[i] - 0.5, y[i] + 0.5, color="0.88", lw=0, zorder=0)
    for k, st in STYLE.items():
        m = s["kernel"] == k
        ax.hlines(y[m], s["lo"][m], s["hi"][m], color=st["color"], lw=0.9, zorder=1)
        ax.plot(s["gmean"][m], y[m], ls="none", ms=4, mec="black", mew=0.4, zorder=2, **st)
    ax.set_yticks(y, s["name"])
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.set_ylim(len(s) + 0.6, 0.4)
    ax.set_title(titles[p])
    ax.set_xlabel("effective bandwidth, % of measured ceiling")
    ax.grid(axis="x", color="0.85", lw=0.5)
    ax.tick_params(axis="y", length=0, labelsize=6.3)

handles = [plt.Line2D([], [], ls="none", ms=4, mec="black", mew=0.4, **st) for st in STYLE.values()]
handles += [plt.Line2D([], [], color="0.3", lw=0.9),
            plt.Rectangle((0, 0), 1, 1, color="0.88")]
labels = list(STYLE) + ["min–max over the 4 sizes", f"within {TIE:.0%} of best (tied)"]
fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=6.5)
fig.tight_layout(rect=(0, 0.05, 1, 1), w_pad=1.5)

OUT.mkdir(parents=True, exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"{NAME}.{ext}", dpi=300 if ext == "png" else None)

print(f"ceilings: CUDA {ceiling['cuda']:.1f} GB/s, Metal {ceiling['metal']:.1f} GB/s")
for p in ("cuda", "metal"):
    print(f"\n{p.upper()} top 5 (% of ceiling: gmean [min-max over n]):")
    for _, r in S[p].head(5).iterrows():
        print(f"  {r['rank']:2d}. {r['name']:<18} {r['gmean']:5.1f} [{r['lo']:.1f}-{r['hi']:.1f}]"
              f"{'  tied' if r['tied'] else ''}")
    w = S[p].iloc[-1]
    print(f"  worst: {w['name']} {w['gmean']:.1f}")
print(f"\nKendall tau CUDA vs Metal ranks: {tau:.2f} (p = {p_tau:.2g})")
