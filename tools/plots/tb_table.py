"""Numbers for the temporal-blocking table (tab:tb), n = 1076, cuda_tb1, automatic slab, 3 slots.

PCIe GB/step: measured from the nsys GPU traces for k = 1, 8, 32; for k = 2, 4, 16 (no trace) from the
streamer's transfer pattern, which reproduces the three traces:
  upload per pass   = [(n+2) + 2k(S-1)] + [(n+2) + 2(k-1)(S-1)] planes of u and u_prev
  download per pass = n planes of u (k = 1) or of u and u_prev (k > 1);  plane = (n+2)^2 * 4 B
with S = ceil(n / slab) slabs per pass; per step = per pass / k.
"""
import math
from pathlib import Path

import pandas as pd

RES = Path(__file__).resolve().parents[2] / "tools" / "results"
N = 1076
KS = [1, 2, 4, 8, 16, 32]

tb = pd.read_csv(RES / "cuda_tb1/tb.csv")
tb = tb[(tb.n == N) & (tb.buffer_mode == "pinned")].copy()
tb[["slab", "k"]] = tb.label.str.extract(r"b(\d+)-s\d+(?:-k(\d+))?").fillna(1).astype(int)
tb = tb[tb.slab == tb.groupby("k").slab.transform("max")]  # automatic slab only
med = tb.groupby("k").agg(gbps=("gbps", "median"), slab=("slab", "first"), reps=("rep", "nunique"),
                          gb=("grid_gb", "first"))

plane = (N + 2) ** 2 * 4


def model_gb_per_step(k, slab):
    S = math.ceil(N / slab)
    up = (N + 2 + 2 * k * (S - 1)) + (N + 2 + 2 * (k - 1) * (S - 1))
    down = N * (1 if k == 1 else 2)
    return (up + down) * plane / 1e9 / k


def nsys_gb_per_step(k, slab):
    f = RES / f"cuda_tb1/nsys/n{N}-k{k}_engines_cuda_gpu_trace.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f)
    copies = d[d.Name.str.contains("memcpy")]
    kernels = (~d.Name.str.contains("memcpy")).sum()
    steps = kernels / math.ceil(N / slab)  # one launch per slab per step
    return copies["Bytes (MB)"].sum() / 1e3 / steps


eng = pd.read_csv(RES / "cuda_tb1/engines.csv").set_index("label")

metal = pd.concat([pd.read_csv(RES / f) for f in ("mac_ooc1/final.csv", "metal_slots1/final.csv")])
metal = metal[metal.kernel == "naive"]
n_metal = metal.n.unique()[abs(metal.n.unique() - N).argmin()]
metal_bw = metal[metal.n == n_metal].gbps.median()

k1 = med.gbps[1]
print(f"n={N} ({med.gb.iloc[0]:.2f} GB), reps per k: {sorted(med.reps.unique())}")
print(f"Metal naive pooled at n={n_metal} ({metal[metal.n == n_metal].grid_gb.iloc[0]:.2f} GB): {metal_bw:.1f} GB/s, "
      f"{len(metal[metal.n == n_metal])} reps\n")
print(f"{'k':>3} {'slab':>4} {'GB/s':>6} {'speedup':>7} {'nsys GB/st':>10} {'model GB/st':>11}  bound (nsys)")
for k in KS:
    r = med.loc[k]
    ns, mo = nsys_gb_per_step(k, r.slab), model_gb_per_step(k, int(r.slab))
    lab = f"n{N}-k{k}"
    bound = f"{eng.busiest[lab]} (kernel {eng.kernel_busy_pct[lab]}%, upload {eng.upload_busy_pct[lab]}%)" \
        if lab in eng.index else "not profiled"
    print(f"{k:3d} {int(r.slab):4d} {r.gbps:6.1f} {r.gbps / k1:6.2f}x {ns if ns is None else round(ns, 3)!s:>10} "
          f"{mo:11.3f}  {bound}")

# k = 16 is not profiled: compare its step time with the upload time per step it needs
ms16 = 12 * N**3 / (med.gbps[16] * 1e9) * 1e3
h2d = None
d1 = pd.read_csv(RES / f"cuda_tb1/nsys/n{N}-k1_engines_cuda_gpu_trace.csv")
up1 = d1[d1.Name.str.contains("Host-to-Device")]
h2d = (up1["Bytes (MB)"] * 1e6 / up1["Duration (ns)"]).median()
S16 = math.ceil(N / med.slab[16])
up16 = ((N + 2 + 2 * 16 * (S16 - 1)) + (N + 2 + 2 * 15 * (S16 - 1))) * plane / 1e9 / 16
print(f"\nk=16: step {ms16:.1f} ms; upload needs {up16 / h2d * 1e3:.1f} ms/step at {h2d:.2f} GB/s "
      f"-> upload engine {100 * up16 / h2d * 1e3 / ms16:.0f}% busy (model)")
