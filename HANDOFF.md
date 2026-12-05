# Tessera: handoff for a new session (29 Nov 2026)

This file brings a new assistant session up to speed. Read it fully, then **`claude.md`** (the working rules). Where the two differ, the rules in claude.md win. Its deadlines and "Current focus" sections are out of date; this file replaces them.

---

## 0. Your first task: a deep analysis, before any change

Don't edit anything yet. First build an accurate picture of how the project works, then report it back to me.

1. Read every source file in `src/` (about 2,700 lines in total), `tools/premake5.lua` and `tools/sweep.sh`.
2. Report back:
   - the control flow of one measured run (`main` → `RunConfig` → `Simulator` → `Engine` → kernel), including where timing starts and stops;
   - how each backend allocates memory, binds buffers, dispatches and times work;
   - how `CheckFit` decides what may run;
   - what `tools/sweep.sh` records;
   - anything that looks inconsistent or unverified. One known example: the comment in `CudaEngine.hpp:43` mentions a `TESSERA_CUDA_MEMORY` environment variable, but no code reads it, and `CudaEngine.cpp:56` hard-codes `Device` mode.
3. Read the literature in §6 that bears on the next step before proposing any design.
4. Then propose a **minimal-impact plan** for the out-of-core runs (§7). It should list the files touched, why each change is needed, the paper or measurement that supports it, and how it will be validated. Wait for my approval before implementing.

### How I want to work (in addition to claude.md)

- **This is an academic project.** Every design choice must be supported by the literature or by a measurement. Cite which.
- **Measure first, conclude later.** Don't present a hypothesis as a finding. Label claims as *measured* (give the source: a CSV, a log, ncu or nsys) or *hypothesis* (give the experiment that would test it). Several of my earlier guesses were wrong when measured. Example: the theory that tiled was slow at small n because of wave quantization was refuted by `tiled_chunked`.
- **Make minimal, well-founded changes. No big refactors.** Add new variants next to the existing ones, so earlier results stay reproducible. I did this for `naive3d` and `tiled_chunked`: the old kernels were not touched.
- **I implement the out-of-core work myself, at my own pace.** Explain, give me short diffs or snippets, and review my code. Only edit files when I ask you to.
- Don't run `git add` or commit unless I ask. Pushing only works from my VS Code terminal (HTTPS remote, no credential helper).

---

## 1. What I'm studying

This is a master's project for Programação Paralela e Concorrente (FCUL, 2026/27). Per the course brief, it's an *empirical study of a parallel/concurrent system*. It's graded on sound experimental design and statistics: correct timing, warm-up, repetitions, randomised order, and descriptive plus inferential statistics. Novelty isn't required: a rigorous answer to a modest question scores higher than a sloppy answer to an ambitious one.

**Topic:** unified memory vs. a discrete GPU for an **out-of-core 3D stencil**, meaning what happens when the grid outgrows GPU memory.

- **RQ1:** How does the time per step change as the grid grows past 8 GB, on unified memory (M4 Pro) vs. the discrete GPU (RTX 3070 Ti Laptop, 8 GB)?
- **RQ2:** How many time steps per transfer (temporal blocking, K) does the discrete GPU need to match unified memory?

**Workload:**
- 3D acoustic wave equation solved with FDTD and leapfrog time stepping, using a 7-point stencil in float32.
- Two fields: `u` and `u_prev`.
- Grids are (n+2)³ with a zero ghost layer.
- It's memory-bound, at about 12 B per cell per step in the ideal case.

**Hardware:**

| | Apple M4 Pro (MacBook) | RTX 3070 Ti Laptop (i7-12700H) |
|---|---|---|
| API / OS | Metal, macOS | CUDA 12.4, Linux, `sm_86` |
| Memory | unified, `StorageModeShared` | 8 GB GDDR6 + 15.5 GB host RAM |
| Peak / measured DRAM bandwidth | 273 / **256.5 GB/s** | 384 / **360 GB/s** (`update_stream`) |
| Host link | – | PCIe Gen4 **x8** (platform limit), ~12.9 GB/s H2D and 13.2 D2H pinned, 22.6 bidirectional |

**Statistics plan** (from the check-in): about 30 repetitions where feasible (currently 10 per configuration), a fixed-seed randomised order, warm-up runs, and Kruskal–Wallis or Mann–Whitney tests with Cliff's δ.

**Deadlines:**
- Paper: **8 Dec 2026**.
- Presentations: 3–4 and 10–11 Dec.
- Today is 29 Nov. Leave the last ~2 days for writing.

---

## 2. Code map

```
src/main.cpp            modes: bandwidth | plan [kernel...] | run <n> <kernel> [csv] [label]
                        SweepPlan: sizes {0.5..14 GB} x kernels, shuffled with mt19937(20261128)
src/tests.hpp           helpers (SizeForGB, ...), RunStreamBandwidthTest() (backend-neutral, via Engine)
src/common/
  WaveCommon.h          shared by C++, CUDA and Metal: WaveParams (explicit padding), wave_idx (u64),
                        wave_update_values, BIND_* slots, TILE_X/Y, TILE_Z_CHUNK, BLOCK3D_Y/Z
  Engine.hpp            abstract Engine / Buffer / Kernel; singleton Engine::GetInstance();
                        Begin, SetBuffer, SetBytes, Dispatch3D / DispatchColumns / DispatchColumnChunks /
                        DispatchBlocks3D / Dispatch1D, Submit (returns GPU seconds), CheckFit
  Benchmark.cpp/.hpp    one CSV row per rep (columns below), footprint, major-fault count
  NRRDLoader.hpp        obstacle masks (tools/*.nrrd), only for the Obstacles variant
src/sim/Simulator.*     owns the two fields; InitStandingWave, Run(steps, batch), EncodeAndSubmit,
                        MaxErrorVsExact; KernelVariant -> kernel name + dispatch geometry.
                        Must not include Metal or CUDA headers.
src/backends/cuda/      CudaEngine, CudaBuffer (Managed | Device), CudaKernelLibrary, wave_kernels.cu
src/backends/metal/     MetalEngine, MetalBuffer, MetalKernelLibrary, kernel.metal, metal-cpp/
tools/                  premake5.lua, sweep.sh, results/<tag>/, visualizer.py, voxelize.py
```

**One measured run** (`RunConfig` in main.cpp):
1. `CheckFit`.
2. `Simulator(n, 0.5, variant)` and `InitStandingWave`.
3. Warm-up of 2 batches.
4. 10 reps of `Benchmark::Measure`; the last rep is validated against the exact solution.
5. Major faults are counted during timing; a warning means the point must be discarded.

Steps and batch size are chosen for ~1 s of GPU time per rep and ~50 ms per command buffer.

**Kernel variants** (`KernelVariant`):

| Variant | Kernel | Notes |
|---|---|---|
| `naive` | `wave_step` | one thread per cell, CUDA blocks 32×8×1, Metal threadgroups 32×32×1 |
| `tiled` | `wave_step_tiled` | Micikevicius: an x/y tile in shared memory, marching z, 32×16 |
| `naive3d` | `wave_step_3d` | Sai et al.: same code as naive, 3D blocks 32×2×8, so z-neighbours hit L1. **The fastest CUDA kernel.** |
| `tiled_chunked` | `wave_step_tiled_chunked` | Rawat et al.: tiled with z split into chunks of 128 planes; negligible gain |
| `obstacles` | | naive plus a u8 rigid-obstacle mask (visualisation, not in sweeps) |

**Leapfrog:** the kernel writes the new value into `u_prev` and the host swaps the pointers, so each step needs only two fields.

**Validation:** `MaxErrorVsExact` against the exact discrete standing-wave solution. About 1e-6 is correct; about 1e-2 or more is a bug. **Any new path, including the streamer, must reproduce this before its timings count.**

**CSV columns:** `label, backend, device, memory_model, buffer_mode, kernel, build, n, grid_gb, fits_in_gpu_mem, rep, steps, batch, gpu_s, wall_s, ms_per_step, wall_ms_per_step, gbps, pct_peak, max_error`

---

## 3. The Metal implementation (M4 Pro)

- metal-cpp wrappers: `MetalEngine` (singleton), `MetalBuffer` (`newBuffer`, default `MTL::ResourceStorageModeShared`, so CPU and GPU share the same pages) and `MetalKernelLibrary`, which loads `default.metallib` next to the executable.
- The `*_PRIVATE_IMPLEMENTATION` defines live only in `mtl_implementation.cpp`. In C++ files include `<Metal/Metal.hpp>`, never the Objective-C headers.
- **Fast math is off** (`-fno-fast-math`) so floating-point behaviour matches CUDA.
- `CheckFit` uses `recommendedMaxWorkingSetSize` (fits_fast), `maxBufferLength` and host free memory.
- Timing comes from command-buffer GPU timestamps. One command buffer covers `batch` steps.
- **Unified memory needs no transfers.** Past the working-set size, the OS handles residency, which is the "smooth degradation" hypothesis H1. The measured result: there's no cliff at 8 GB.
- **Not yet tested on the Mac:** the `naive3d` and `tiled_chunked` Metal kernels and the new `Dispatch1D` / `DispatchBlocks3D` / `DispatchColumnChunks` have never been built or run there, and the 32×2×8 block shape was tuned only on CUDA. A `metal_v3` sweep is still to do on my side.

---

## 4. Build system

premake5 generates the projects. All paths in `tools/premake5.lua` are absolute from `ROOT` (the parent of `tools/`).

**Linux (CUDA):**
```bash
premake5 --file=tools/premake5.lua gmake          # 'gmake', not 'gmake2', in the installed version
make -C build config=release -j                   # binary: bin/linux-Release/Tessera
```
- premake has no native CUDA support. `.cu` files go through a custom `nvcc` rule: `-std=c++20 -arch=sm_86 -ccbin g++-13` (nvcc 12.4 supports host compilers up to g++ 13). Release adds `-O3 -lineinfo`; Debug adds `-G -g -O0`, which is very slow, so never measure Debug builds.
- `.cu` objects are rebuilt when `WaveCommon.h` changes (`buildinputs`). `CUDA_PATH` overrides the system nvcc.
- If you see "undefined reference to main", an interrupted build left a 0-byte object. Fix it with `find bin-int -name "*.o" -size 0 -delete` and rebuild.

**macOS (Metal):** `premake5 --file=tools/premake5.lua xcode4` (or `gmake`). A post-build step compiles `kernel.metal` → `kernel.air` → `default.metallib` next to the executable (`-fno-fast-math -I src/common`).

**Sweeps** (one process per configuration; output goes to `tools/results/<tag>/`):
```bash
cd bin/linux-Release && KERNELS="naive3d" ../../tools/sweep.sh cuda_vX
cd bin/macosx-Release && KERNELS="naive3d" caffeinate -i ../../tools/sweep.sh metal_vX
```
- Each sweep writes `env.txt`, `plan.txt`, `final.csv`, `sweep.log` and `monitor.txt` (nvidia-smi or powermetrics).
- Every run gets a new tag; the script refuses to overwrite.
- Results are tracked in git under `tools/results/`. Never force-add the ignored `bin/`.

**Before a measurement run on Linux:**
- Close VS Code: big grids risk an OOM kill when run inside it.
- `sudo nvidia-smi -pm 1` (persistence mode resets on reboot).
- `systemd-inhibit --what=idle:sleep ...`
- Leave 9 GB or more of RAM free.
- Check that `iommu=pt` is still active: `journalctl -k -b | grep "Default domain"` should say Passthrough. Without it, pinned copies fall to ~10 GB/s.
- SW power capping has been seen in `monitor.txt`, so check it.
- Never `pkill -f` a pattern that matches your own shell command.

---

## 5. What has been measured so far

Sources: `tools/results/*` and ncu at n=512. Times are the median ms/step over 10 reps.

**In-core:**

| n (GB) | Metal naive | Metal tiled | CUDA naive | CUDA tiled | CUDA naive3d |
|---|---|---|---|---|---|
| 976 (7.48) | 49.2 | 71.2 | 50.6 | 41.3 | **33.2** |
| 989 (7.79) | 52.7 | 74.2 | 52.7 | 42.3 | **34.6** |

**Metal past 8 GB** (`metal_v2b`, naive, which is faster than tiled on Metal):

| n | 1006 | 1038 | 1075 | 1142 | 1203 |
|---|---|---|---|---|---|
| Grid | 8.19 GB | 9.00 GB | 9.99 GB | 11.98 GB | 14.0 GB |
| Time | 52.6 ms | 58.9 ms | 66.3 ms | 82.0 ms | 95.4 ms |

That's roughly linear in the cell count, with no cliff. **This is the target for RQ2.**

**CUDA, ncu:**

| Kernel | DRAM traffic | Notes |
|---|---|---|
| naive | 17.8 B/cell | L2 hit rate 46% |
| tiled | 13.4 B/cell | writes 9% over ideal, likely because rows are unaligned |
| naive3d | 14.1 B/cell | L1 hit rate 52→65% |

- naive3d reaches about 93% of the measured 360 GB/s ceiling, counting useful bytes.
- Fast math or intrinsics gave no measurable gain: nvcc already emits FMA and `LDG.E.CONSTANT`.
- `tiled_chunked` gives only −1 to −2%.

**CUDA past 8 GB:** Device mode skips these sizes (15 skips in `cuda_v3`), so **there are no CUDA out-of-core numbers yet.** Hardware check from 25 Nov:
- Managed memory oversubscribed reaches ~5–6 GB/s per direction.
- Fault-driven H2D migrations are tiny (median 8 KB).
- CPU-side initialisation roughly doubles the eviction traffic: at n=992 a step takes 1.8–2.1 s with CPU init vs 0.85 s with GPU init.

**Host RAM limit:** 15.5 GB physical. `CheckFit` assumes the whole working set sits in host RAM, because init and validation run on the CPU. Grids past about 12 GB are therefore not safe on Linux.

---

## 6. Literature used so far

Local PDFs are in `/home/daniel/Downloads`. Use those, don't search the web for them.

1. **Micikevicius, P.** *3D Finite Difference Computation on GPUs using CUDA.* GPGPU-2, 2009.
   - Source of the `tiled` kernel: a 2D shared-memory tile with z-marching, and a register queue for the z-neighbours.
   - Also the 12 B/cell traffic model and the "read redundancy" metric.
2. **Sai, R., Mellor-Crummey, J., Meng, X. et al.** *Accelerating High-Order Stencils on GPUs.* arXiv:2009.04619, 2020 (Rice).
   - Shows that simple 3D thread blocks rely on L1/L2 for neighbour reuse and are competitive with hand-tiled shared-memory kernels on modern GPUs.
   - Source of `naive3d`. The block shape was tuned on this GPU.
3. **Rawat, P. S., Hong, C., Ravishankar, M., Grover, V., Pouchet, L.-N., Sadayappan, P.** *Effective Resource Management for Enhancing Performance of 2D and 3D Stencils on GPUs.* GPGPU-9, 2016 (`2884045.2884047.pdf`).
   - Concurrent streaming: splitting z into chunks gives `tiled_chunked`, with negligible gain here.
   - **Register-based temporal blocking** ("3.5D"): fusing several time steps while marching z.
   - Relevant to RQ2: the leapfrog pattern fits, because the plane held at level t−1 is the one level t+1 needs. But an out-of-place version needs more fields, which shifts the memory thresholds of RQ1. In-core temporal blocking is therefore **out of scope / future work** unless it's argued otherwise.
4. **Krotkiewski, M., Dabrowski, M.** *Efficient 3D stencil computations using CUDA.* Parallel Computing 39 (2013) 533–548 (`1-s2.0-S016781911300094X-main.pdf`).
   - Reaches ~92.5% of a copy-kernel bandwidth on Fermi through a branch-free halo remap, prefetching and textures.
   - Used as a reference point: naive3d is already at about 93% of our measured ceiling, so further in-core tuning is unlikely to pay off.
5. **Shen, J., Deng, X., Wu, Y., Okita, M., Ino, F.** *Compression-Based Optimizations for Out-of-Core GPU Stencil Computation.* arXiv:2204.11315, 2022.
   - **The main reference for the out-of-core design.**
   - The grid is split into chunks that are streamed host↔device and pipelined with CUDA streams (H2D, compute and D2H overlapped).
   - Several time steps are run per transfer (temporal blocking across chunks, with halo regions that are recomputed or shared). This is the K in RQ2.
   - Compression is used to reduce PCIe volume. **We plan to omit compression** to keep the design minimal and the comparison clean, but that decision should be stated and justified in the paper.

Before designing the streamer, re-read Shen et al. (pipeline structure, halo handling for K>1, how chunk size is chosen) and check whether its related-work section points to a simpler baseline worth citing.

---

## 7. Next steps: getting the out-of-core runs working (primary goal)

This is a proposed order, each step building on the last. Each step's *expected* numbers are hypotheses until measured.

**Step 0: managed-memory baseline (RQ1, discrete side).**
- Run the existing kernels, preferably `naive3d`, with `cudaMallocManaged` past 8 GB. This is the "naive discrete GPU" curve against Metal's unified curve.
- The buffer mode is currently hard-coded to `Device` at `CudaEngine.cpp:56`. Decide with me whether to switch modes via the environment variable the header comment already describes, or some other minimal way.
- Note the known confound: init on the CPU vs. the GPU changes the result about 2×, as measured. Decide whether a `cudaMemPrefetchAsync` or GPU-side init is warranted, and report it either way.
- Constraint: the sizes that fit in host RAM run up to about 12 GB.

**Step 1: explicit streaming with K=1** (Shen et al. without compression).
- Fields stay in pinned host memory.
- The grid is split into z-slabs. Each slab, plus its ghost planes, is copied in, computed with the existing kernel code, and copied out, with streams overlapping H2D, compute and D2H.
- Use a slab-local `WaveParams` so the existing kernels can be reused unchanged.
- Validate with `MaxErrorVsExact`, then check the overlap with an Nsight Systems timeline.
- Hypothesis to test: the run is PCIe-bound. With both fields moved each way per step, expect roughly (2 × grid bytes) / (~13 GB/s per direction, overlapped) per step. Measure it before believing it.

**Step 2: K>1 steps per transfer** (temporal blocking across slabs, RQ2).
- Each slab carries a halo of K planes per side, so K steps run per load. Find the K at which the time per step matches Metal at the same grid size.
- Report the measured curve alongside the simple transfer-time/K model, and say where they diverge.
- Sweep K at 2–3 sizes past 8 GB.

**Later, only if time allows:**
- the `metal_v3` sweep and Metal block-shape check;
- an Nsight Systems figure;
- more repetitions;
- the statistics (Kruskal–Wallis / Mann–Whitney, Cliff's δ).

Keep everything additive: a new variant, mode or option next to the existing paths, not changes to them.

---

## 8. Open questions to settle with measurements, not assumptions

- Is the managed-memory curve dominated by fault handling or by eviction volume? Use `nsys --cuda-um-cpu-page-faults=true --cuda-um-gpu-page-faults=true`.
- What does the streamer actually achieve over PCIe with the given slab size, and how much copy/compute overlap does it get (nsys)?
- How fair is the CUDA-vs-Metal comparison when each platform is normalised to its own in-core speed vs. absolute time? This was raised at the check-in; the paper must state which framing it uses.
- Is the host RAM limit of 15.5 GB (≈12 GB grids) enough to show the crossover, or does RQ2 need the 2–3 largest feasible sizes only?
