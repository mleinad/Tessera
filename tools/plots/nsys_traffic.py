"""PCIe traffic per step vs k at n = 1076: nsys measurement, model (Eq. 2) and k=1 traffic / k.

Measured: from cuda_tb1/nsys/n1076-k{k}_engines_cuda_gpu_trace.csv, whole trace:
  bytes = sum of "Bytes (MB)" over H2D + D2H memcpy rows
  steps = kernel launches / ceil(n / slab)   (one launch per slab per step; slab from profiled.csv label)
Model: slab b per k from the automatic-slab labels in cuda_tb1/tb.csv (b = largest slab run at n, k).
"""
import math
import re
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "tools" / "results" / "cuda_tb1"
OUT = ROOT / "report" / "figures"
NAME = "nsys_traffic"
N = 1076
KS = [1, 2, 4, 8, 16, 32]
cells = (N + 2) ** 3

lab = re.compile(r"b(\d+)-s\d+(?:-k(\d+))?")

# slab per k for the model: tb.csv automatic slab
tb = pd.read_csv(RES / "tb.csv")
tb = tb[(tb.n == N) & (tb.buffer_mode == "pinned")].copy()
tb[["b", "k"]] = tb.label.str.extract(lab).fillna(1).astype(int)
b_model = tb.groupby("k").b.max()


def model_gb(k, b):
    if k == 1:
        return 12 * cells * (1 + 2 / (3 * b)) / 1e9
    return (16 / k) * cells * (1 + (k - 0.5) / b) / 1e9


# measured: nsys traces
prof = pd.read_csv(RES / "profiled.csv")
prof = prof[prof.n == N].drop_duplicates("label").copy()
prof[["b", "k"]] = prof.label.str.extract(lab).fillna(1).astype(int)
meas = {}
print("measured = (sum 'Bytes (MB)' of H2D + D2H rows) / steps;  steps = kernel rows / ceil(n / slab_profiled)")
for _, p in prof.sort_values("k").iterrows():
    t = pd.read_csv(RES / "nsys" / f"n{N}-k{p.k}_engines_cuda_gpu_trace.csv")
    is_cp = t.Name.str.contains(r"memcpy (?:Host-to-Device|Device-to-Host)")
    is_kern = ~t.Name.str.startswith("[CUDA")
    steps = is_kern.sum() / math.ceil(N / p.b)
    meas[p.k] = t.loc[is_cp, "Bytes (MB)"].sum() / 1e3 / steps
    print(f"  k={p.k:2d}: {t.loc[is_cp, 'Bytes (MB)'].sum() / 1e3:9.2f} GB over {is_kern.sum()} launches "
          f"/ {math.ceil(N / p.b)} slabs (b={p.b}) = {steps:.0f} steps -> {meas[p.k]:.3f} GB/step")
ref1 = meas[1]

print(f"\n{'k':>3} {'b':>4} {'model GB':>9} {'nsys GB':>8} {'rel diff':>9} {'k=1/k':>7}")
for k in KS:
    m = model_gb(k, b_model[k])
    s = f"{meas[k]:8.3f} {100 * (m - meas[k]) / meas[k]:+8.2f}%" if k in meas else f"{'—':>8} {'':>9}"
    print(f"{k:3d} {b_model[k]:4d} {m:9.3f} {s} {ref1 / k:7.3f}")

plt.rcParams.update({"font.size": 7})
fig, ax = plt.subplots(figsize=(3.33, 2.2))
ax.plot(KS, [model_gb(k, b_model[k]) for k in KS], "-", color="#2166ac", lw=1.2, label="model (Eq. 2)")
ax.plot(KS, [ref1 / k for k in KS], "--", color="0.45", lw=1.0, label="k=1 traffic / k")
mk = sorted(meas)
ax.plot(mk, [meas[k] for k in mk], ls="none", marker="o", ms=5, mfc="white", mec="#d7191c", mew=1.2,
        label="measured (nsys)")
ax.set_xscale("log", base=2)
ax.set_yscale("log")
ax.set_xticks(KS, [str(k) for k in KS])
ax.minorticks_off()
ax.set_yticks([0.5, 1, 2, 5, 10, 20], ["0.5", "1", "2", "5", "10", "20"])
ax.set_xlabel("k (steps per transfer)")
ax.set_ylabel("PCIe traffic per step (GB)")
ax.grid(which="major", color="0.9", lw=0.5)
ax.legend(frameon=False, fontsize=6)
fig.tight_layout()

OUT.mkdir(parents=True, exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"{NAME}.{ext}", dpi=300 if ext == "png" else None)
