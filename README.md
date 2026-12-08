# Tessera

3D acoustic wave simulation (FDTD, 7-point stencil) used to compare unified memory (Apple M-series, Metal)
with discrete GPU memory (NVIDIA, CUDA) when the grid no longer fits in GPU memory.

## Supported platforms

- **macOS, Apple Silicon (ARM64)**: Metal backend. Buffers always use shared (unified) memory.
- **Linux, x86_64, NVIDIA GPU**: CUDA backend. Device, managed and pinned memory, plus the out-of-core streamer.
  - Built for `sm_86` (RTX 30-series). Change `-arch=sm_86` in `tools/premake5.lua` for other GPUs.
- Windows: not supported.

## Requirements

- [premake5](https://premake.github.io/)
- C++20 compiler (needs `<format>`)
- macOS: Xcode command line tools (`xcrun metal`, `xcrun metallib`)
- Linux: CUDA toolkit (tested with 12.4) and `g++-13` (nvcc 12.4 supports host compilers up to 13)
  - `nvcc` comes from `PATH`, or set `CUDA_PATH` to use a custom install
- Python scripts: `pip3 install -r tools/requirements.txt`

## Build

```bash
cd tools
premake5 gmake            # or: premake5 xcode4 (macOS, generates the Xcode project)
cd ../build
make config=release       # config=debug for a debug build
```

- Binary: `bin/linux-Release/Tessera` or `bin/macosx-Release/Tessera`
- macOS: the build also compiles `kernel.metal` into `default.metallib` next to the binary.
  **Run Tessera from the binary's folder**, because it loads `default.metallib` from the working directory.
- Kernel tile sizes are build options (defaults are in `src/common/WaveCommon.h`):
  ```bash
  premake5 gmake --block3d-y=1 --block3d-z=16 --tile-x=32 --tile-y=16 --tile-z-chunk=64
  ```
  The startup banner prints the values that were compiled in.

## Code overview

- `src/main.cpp`: command-line modes (see below). One measured configuration per process.
- `src/common/Engine.hpp`: **backend-neutral interface**. The simulator only uses these types.
  - `Engine`: singleton per backend. Creates buffers, looks up kernels, records dispatches (`Begin` → `Set*` / `Dispatch*` → `Submit`), returns GPU time.
  - `Buffer`: memory both CPU and GPU can see (`As<float>()` gives a host pointer).
  - `Kernel`: opaque handle to a compiled kernel.
  - `CheckFit`: checks before allocating that a size won't crash or run the machine out of RAM.
- `src/backends/metal/`: `MetalEngine`, `MetalBuffer`, `MetalKernelLibrary`, kernels in `kernel.metal`.
- `src/backends/cuda/`: `CudaEngine`, `CudaBuffer` (modes: `Device`, `Managed`, `Pinned`), kernels in `wave_kernels.cu`.
  - `CudaStreamer`: out-of-core stepping. Fields stay in pinned host RAM. Z-slabs are copied to the GPU, stepped and copied back over several CUDA streams ("slots"), optionally with k steps per transfer (temporal blocking).
- `src/common/WaveCommon.h`: shared by host code, CUDA and Metal (parameters, indexing, tile sizes).
- `src/sim/Simulator`: owns the two pressure fields (plus an optional obstacle mask) and runs time steps.
  - `KernelVariant`: which kernel it runs, fixed at construction:
    - `Naive`: one thread per cell
    - `Tiled25D`: 2.5D blocking, x/y tile in shared memory, marches along z
    - `Tiled25DZChunk`: `Tiled25D` with z split into chunks
    - `Block3D`: naive with 3D thread blocks
    - `Obstacles`: naive plus rigid obstacles from a mask
  - `InitStandingWave` (has an exact solution, used to check correctness) / `InitPulse` (Gaussian pulse)
  - `Run(steps, batch)`, `MaxErrorVsExact()`, `LoadMask(path)`, `DumpVolume(path, stride)`
  - `SetStepper(...)`: hands stepping to an external stepper (the `CudaStreamer`)
- `src/common/Benchmark`: times reps, writes one CSV row per rep (GB/s, ms/step, error, footprint).
- `src/common/NRRDLoader.hpp`: reads `.nrrd` obstacle masks.
- `src/tests.hpp`: extra test routines (sine test, profiling, visualization, masked run, oversubscription).

## Running individual kernels

From `bin/<platform>-Release/`:

```bash
./Tessera run <n> <kernel> [csv] [label]
./Tessera run 512 block3d results/my.csv my-test --reps=5
```

- `n`: interior cells per axis (memory used ≈ 2 · (n+2)³ · 4 bytes)
- kernels: `naive`, `tiled25d`, `tiled25d_zchunk`, `block3d`
- `--reps=N`: timed repetitions (default 10). The last rep is checked against the exact solution.
- `--memory=device|managed` (CUDA only): `managed` lets the grid be larger than VRAM (paging).
- Sizes that don't fit in memory are skipped (exit code 2).
- Other modes:
  - `./Tessera bandwidth`: memory bandwidth ceiling (copy/update streams)
  - `./Tessera plan [kernels...]` / `./Tessera oocplan`: print the sweep plan (`n kernel` per line)

CUDA out-of-core streamer:

```bash
./Tessera stream <n> <slab> [csv] [label] --slots=3 --k=8   # slab 0 = largest slab that fits
./Tessera streamcheck <n> <slab> <steps> --slots=3 --k=8    # must print BIT-IDENTICAL vs in-core
```

- `--slots=N`: CUDA streams (default 3; 1 = fully serialized)
- `--k=N`: time steps per transfer (default 1; k > 1 needs 2+ slots)

Running `./Tessera` without arguments prints the usage.

## Running the benchmarks

Build Release first. Close other heavy apps for the large sizes. On macOS, start the scripts under `caffeinate -di`.
Each run writes to a new folder `tools/results/<tag>/` (an existing tag is refused) containing the CSV,
`sweep.log`, `env.txt` (machine and git state), `plan.txt` and GPU monitor logs.
Monitoring needs `nvidia-smi` on Linux and `sudo powermetrics` on macOS; `MONITOR=0` turns it off.

```bash
tools/sweep.sh <tag>          # in-core kernel comparison (default kernels: naive + tiled25d)
KERNELS="block3d tiled25d_zchunk" tools/sweep.sh <tag>
tools/sweep.sh <tag> ooc      # sizes from in-core to past the GPU memory limit
                              # (Linux: pinned streamer; macOS: shared memory)
tools/sweep.sh <tag> tb       # temporal blocking sweep + nsys profiles (CUDA only)
tools/tune.sh <tag> [block3d] [tiled] [chunk]   # rebuilds and benchmarks every tile configuration
```

- Settings (sizes, reps, k, slots) are variables at the top of `sweep.sh` / `tune.sh`.
- `tune.sh` restores the default build when it finishes (also on Ctrl-C). On Linux it also runs `ncu` per configuration.
- `python3 tools/nsys_engines.py run.nsys-rep`: how busy each GPU engine (upload, download, kernels) was in an nsys profile.

## Loading 3D models and running masked kernels

1. Voxelize a mesh (STL, OBJ, PLY, anything `trimesh` reads) into a mask for grid size n:
   ```bash
   python3 tools/voxelize.py tools/models/StanfordBunny_fixed.stl 256 tools/bunny_256.nrrd
   python3 tools/voxelize.py mymodel.obj 256 mymodel_256.nrrd --fraction 0.3
   ```
   - `--fraction`: the model's longest side as a fraction of the box (default 0.4)
   - The mesh should be watertight, otherwise the inside isn't filled correctly.
   - Output: `(n+2)³` uint8 values (1 = solid, 0 = air), model centred in the box.
2. Run the masked simulation. There is **no command-line mode** for it: call it from `main()` in `src/main.cpp`:
   ```cpp
   RunMaskedSimulation("../../tools/bunny_256.nrrd"); // path relative to bin/<platform>-Release/
   ```
   - Creates a 256³ grid, loads the mask, starts a pulse next to the model and writes 240 frames to `frames/`.
   - n in `RunMaskedSimulation` (256) must match the n used for voxelizing.
   - **Known issue:** `LoadMask` only works on a `Simulator` built with `KernelVariant::Obstacles`, but `RunMaskedSimulation` (and the oversubscription tests) construct it with the default `Naive` variant, so loading the mask fails. Pass `KernelVariant::Obstacles` as the third constructor argument.

## Visualizations

**Wave animations** (PyVista):

1. Write frames, either `RunMaskedSimulation(...)` (above) or `RunVisualization()` (free pulse, no model).
   Like the masked run, call it from `main()`. Frames go to `frames/vol_XXXX.bin`.
2. Render them:
   ```bash
   python3 tools/visualizer.py                                   # frames/ -> wave3d.mp4
   python3 tools/visualizer.py frames out.mp4 --mask tools/bunny_256.nrrd
   python3 tools/visualizer.py frames out.mp4 --mode volume --clip 0.2
   python3 tools/visualizer.py frames preview.gif --stride 2 --size 500   # fast preview
   ```
   - `--mode contour` (default, isosurfaces) or `--mode volume`
   - `--mask` draws the model; `--stride` downsamples for speed

**Paper figures** (matplotlib): one script per figure in `tools/plots/`, reading the data in `tools/results/`.

```bash
python3 tools/plots/bandwidth_vs_size.py
python3 tools/plots/tb_vs_metal.py
# ... energy, incore_kernels, tuning_rank, dram_traffic, nsys_busy, nsys_traffic,
#     pinned_vs_managed, slab_tradeoff; tb_table prints the numbers for the TB table
```

- Each script writes `report/figures/<name>.pdf` and `.png`.
- The docstring at the top of each script says which result folders it uses.
