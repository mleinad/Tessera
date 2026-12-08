"""GPU power and GPU energy per cell update vs grid size, M4 Pro vs RTX 3070 Ti.

Power: 1 s samples. CUDA: nvidia-smi power.draw (whole board, incl. GDDR6). Metal: powermetrics
gpu_power sampler (GPU cluster only; unified DRAM, CPU and fabric NOT included). Host-side energy of the CUDA
out-of-core modes (host DRAM, PCIe root) is not included either.
Window per configuration and size: from the log time of rep 0 to that of the last rep (reps 1..last),
trimmed by 1 s at each end; power = mean of the samples inside. Rows are matched to sweep.log lines by
(n, rep, ms/step). Energy per cell update = power * median GPU ms/step / n^3.
"""
import re
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "tools" / "results"
OUT = ROOT / "report" / "figures"
NAME = "energy"
VRAM_GB = 8.04  # same line as bandwidth_vs_size; update together
TRIM = timedelta(seconds=1)


def cuda_power(folder):
    m = pd.read_csv(RES / folder / "monitor.txt", skipinitialspace=True)
    t = pd.to_datetime(m["timestamp"], format="%Y/%m/%d %H:%M:%S.%f")
    w = m["power.draw [W]"].str.replace(" W", "").astype(float)
    return pd.Series(w.values, index=t).sort_index()


def metal_power(folder):
    txt = (RES / folder / "monitor.txt").read_text()
    ts = re.findall(r"Sampled system activity \(\w+ (\w+ +\d+ [\d:]+ \d+) \+0000\)", txt)
    pw = re.findall(r"GPU Power: (\d+) mW", txt)
    t = [datetime.strptime(" ".join(s.split()), "%b %d %H:%M:%S %Y") for s in ts]
    return pd.Series(np.array(pw[:len(t)], float) / 1e3, index=pd.DatetimeIndex(t)).sort_index()


LOG = re.compile(r"^\[([\d\- :.]+)\] \[\w+/\w+ - \w+\] n=(\d+) .*? rep (\d+): ([\d.]+) ms/step")


def log_times(folder):
    rows = []
    log = RES / folder / "sweep.log"
    log = log if log.exists() else RES / folder / "ooc.log"
    for line in log.read_text().splitlines():
        m = LOG.match(line)
        if m:
            rows.append((pd.Timestamp(m[1][:26]), int(m[2]), int(m[3]), float(m[4])))
    return pd.DataFrame(rows, columns=["t", "n", "rep", "ms"])


def energy_series(folder, csv, power, select):
    d = pd.read_csv(RES / folder / csv)
    d = d[select(d)].copy()
    d["row"] = range(len(d))
    lt = log_times(folder)
    d = d.merge(lt, on=["n", "rep"], how="inner")
    d = d[(d.ms - d.ms_per_step).abs() < 0.0011]   # log prints ms/step with 3 decimals
    assert d.row.is_unique and len(d) == d.row.max() + 1, f"{folder}: rows not matched exactly once"
    out = []
    for n, g in d.groupby("n"):
        t0, t1 = g.t.min() + TRIM, g.t.max() - TRIM
        s = power[(power.index >= t0) & (power.index <= t1)]
        ms = g.ms_per_step.median()
        out.append(dict(n=n, gb=g.grid_gb.iloc[0], w=s.mean(), w_lo=s.min(), w_hi=s.max(), samples=len(s),
                        nj=s.mean() * ms * 1e-3 / n**3 * 1e9, gbps=g.gbps.median()))
    return pd.DataFrame(out).sort_values("gb")


def label_has(pat):
    return lambda d: d.label.str.contains(pat)


series = []
mp = {f: metal_power(f) for f in ("mac_ooc1", "metal_slots1")}
metal = pd.concat([energy_series(f, "final.csv", mp[f], lambda d: d.kernel == "naive") for f in mp])
metal = metal.groupby("n").agg(gb=("gb", "first"), w=("w", "mean"), w_lo=("w_lo", "min"), w_hi=("w_hi", "max"),
                               samples=("samples", "sum"), nj=("nj", "mean"), gbps=("gbps", "mean")).reset_index()
series.append(("M4 Pro naive, unified", metal, dict(color="black", marker="D", ls="-")))
series.append(("CUDA in-VRAM, block3d 32×2×8", energy_series(
    "cuda_v3", "final.csv", cuda_power("cuda_v3"), lambda d: d.kernel == "naive3d"),
    dict(color="#1f4e9c", marker="o", ls="-")))
series.append(("CUDA managed", energy_series(
    "oversub-test", "ooc.csv", cuda_power("oversub-test"), label_has("ooc-managed")),
    dict(color="#d7191c", marker="X", ls="-")))
series.append(("CUDA streamer, level 2", energy_series(
    "cuda_slots1", "ooc.csv", cuda_power("cuda_slots1"), label_has(r"-s2-")),
    dict(color="#2166ac", marker="o", ls="--", mfc="white")))
def tb_k32_auto(d):
    """k = 32 rows with the automatic slab (largest slab run at that n)."""
    b = d.label.str.extract(r"b(\d+)-s\d+-k32$")[0].astype(float)
    return b.notna() & (b == b.groupby(d.n).transform("max"))


series.append(("CUDA temporal blocking, k=32", energy_series(
    "cuda_tb1", "tb.csv", cuda_power("cuda_tb1"), tb_k32_auto), dict(color="#00c060", marker="s", ls="-")))

plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.7), layout="constrained")
for lab, g, st in series:
    a1.errorbar(g.gb, g.w, yerr=[g.w - g.w_lo, g.w_hi - g.w], ms=3.5, lw=1.2, capsize=1.2, elinewidth=0.6,
                mec=st["color"], label=lab, **st)
    a2.plot(g.gb, g.nj, ms=3.5, lw=1.2, mec=st["color"], **st)
for a in (a1, a2):
    a.axvline(VRAM_GB, color="0.4", ls="--", lw=0.8)
    a.set_xlabel("grid size, 2·(n+2)³·4 B  [GB]")
    a.set_xlim(0, 14.5)
    a.grid(color="0.9", lw=0.5, which="both")
a1.set_ylabel("GPU power [W]")
a1.set_ylim(0, 100)
a1.set_title("(a) average GPU power while running")
a2.set_yscale("log")
a2.set_yticks([0.5, 1, 2, 5, 10, 20, 50, 100], ["0.5", "1", "2", "5", "10", "20", "50", "100"])
a2.set_ylim(0.5, 120)
a2.set_ylabel("GPU energy per cell update [nJ]")
a2.set_title("(b) GPU energy per cell update")
fig.legend(loc="outside lower center", ncol=3, frameon=False, fontsize=6.5)

OUT.mkdir(parents=True, exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"{NAME}.{ext}", dpi=300 if ext == "png" else None)

for lab, g, _ in series:
    print(f"\n{lab}  (samples per size: {g.samples.min()}-{g.samples.max()})")
    for r in g.itertuples():
        print(f"  {r.gb:5.2f} GB  {r.w:5.1f} W [{r.w_lo:.1f}-{r.w_hi:.1f}]  {r.gbps:6.1f} GB/s  "
              f"{r.nj:6.3f} nJ/cell  {r.gbps / r.w:5.2f} GB/s per W")

# break-even: extra (unmeasured) power the M4 Pro could draw before its energy per update matches CUDA's
m = series[0][1]
for lab, g, _ in series[1:]:
    past = g[g.gb > VRAM_GB]
    g, where = (g, "all sizes") if "in-VRAM" in lab else (past, f"past VRAM, {len(past)} sizes")
    ref = g.nj.median()
    extra = ref * 1e-9 / (12 / m.gbps.median() * 1e-9) - m.w.median()
    print(f"{lab} ({where}): median {ref:.2f} nJ/cell = {ref / m.nj.median():.1f}x M4 Pro; M4 Pro break-even extra power "
          f"{extra:.0f} W on top of {m.w.median():.1f} W GPU")
