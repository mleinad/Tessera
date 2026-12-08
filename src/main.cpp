#include "tests.hpp"

#include <cmath>
#include <cstring>
#include <format>

#if defined(TESSERA_BACKEND_CUDA)
#include "backends/cuda/CudaEngine.hpp"
#include "backends/cuda/CudaHelper.hpp"
#include "backends/cuda/CudaStreamer.hpp"
#endif


// The sweep plan: shared code, so the CUDA build runs identical n in the same order.
// Dense around the RTX's 7.66 GB VRAM limit. The default kernel list {naive, tiled25d} gives the
// original plan (same configs, same order); other lists, e.g. {block3d, tiled25d_zchunk}, get their own.
static std::vector<std::pair<u32, KernelVariant>> SweepPlan(const std::vector<KernelVariant>& kernels) {
    const double sizes_gb[] = {0.5, 1, 2, 3, 4, 5, 6, 7, 7.5, 7.8, 8.2, 9, 10, 12, 14};

    std::vector<std::pair<u32, KernelVariant>> plan;
    for (double gb : sizes_gb) {
        for (KernelVariant v : kernels) {
            plan.push_back({SizeForGB(gb), v});
        }
    }
    std::mt19937 rng(20261128); // fixed seed: random but reproducible order (report it)
    std::shuffle(plan.begin(), plan.end(), rng);
    return plan;
}

// "n kernel" per line on stdout (log() goes to stderr), for the sweep script to read
static void PrintSweepPlan(const std::vector<KernelVariant>& kernels) {
    for (auto [n, v] : SweepPlan(kernels)) {
        std::printf("%u %s\n", n, Simulator::VariantName(v));
    }
}

// Out-of-core sweep plan, "n block3d" per line like PrintSweepPlan. Sizes are fractions of the fast-memory
// limit L (CUDA: free VRAM, Metal: the GPU's recommended working set), so both machines cross their own limit
// at the same fractions: sparse in-core, then every 0.05 L past it. Ascending, not shuffled: a stopped run
// still leaves a contiguous curve, and the big (paging) points can't disturb the small ones. Points beyond
// host RAM are skipped by CheckFit at run time.
static void PrintOocPlan() {
    const double limit_gb    = Engine::GetInstance()->Info().memory_gb;
    const double fractions[] = {0.125, 0.25, 0.5, 0.75, 0.9, 0.97, 1.03, 1.06, 1.1, 1.15,
                                1.2,   1.25, 1.3, 1.35, 1.4, 1.45, 1.5};
    for (double f : fractions) {
        std::printf("%u %s\n", SizeForGB(f * limit_gb), Simulator::VariantName(KernelVariant::Block3D));
    }
}

// One configuration per process: nothing accumulates between sizes, and a crash loses one point.
// Returns 0 = measured, 2 = skipped (doesn't fit).
static int RunConfig(u32 n, KernelVariant v, const std::string& csv, const std::string& label, u32 reps) {
    std::filesystem::create_directories("results");

    const FitReport fit = Engine::GetInstance()->CheckFit(Simulator::FieldBytes(n), Simulator::TotalBytes(n, v));
    if (!fit.safe) {
        log("skip n={} {}: {}", n, Simulator::VariantName(v), fit.reason);
        return 2;
    }

    // ~1 s of GPU time per rep and ~50 ms per command buffer, from the model at ~230 GB/s
    const double est   = 12.0 * n * n * (double)n / 230e9;
    const u32    steps = std::clamp<u32>((u32)(1.0 / est), 20, 1000);
    const u32    batch = std::clamp<u32>((u32)(0.05 / est), 5, steps);

    Benchmark bench(csv, label);
    Simulator sim(n, 0.5f, v);
    sim.InitStandingWave();
    sim.Run(2 * batch, batch); // warm-up
    log("footprint n={} {}: {:.2f} GB (fields {:.2f} GB)", n, Simulator::VariantName(v), Benchmark::FootprintGB(), Simulator::TotalBytes(n, v) / 1e9);

    const u64 faults0 = Benchmark::MajorFaults();
    for (u32 r = 0; r < reps; ++r) {
        bench.Measure(sim, steps, batch, r, r == reps - 1); // validate the last rep
    }
    if (const u64 d = Benchmark::MajorFaults() - faults0) {
        log("WARNING n={} {}: {} major faults during timing (paging), discard", n, Simulator::VariantName(v), d);
    }
    return 0;
}

#if defined(TESSERA_BACKEND_CUDA)
// Out-of-core streaming: both fields in pinned host RAM, z-slabs of `slab` planes streamed through the GPU
// over `slots` CUDA streams, k steps per transfer (CudaStreamer; 1 slot = level 1, k = 1 = no temporal blocking).
// Same Benchmark rows as RunConfig: buffer_mode "pinned", kernel block3d, batch k (one streamer call
// synchronises); the label records slab, slots and k.
// Slab for `stream <n> 0`: the largest that fits in free VRAM with 10% to spare, as temporal blocking wants few
// big slabs (redundant halo work ~k/slab; Shen et al. 2023: (chunk + halo * k) * streams <= device memory, and
// more chunks than streams). Capped so there are at least slots + 1 slabs. Returns 0 if not even slab = k fits.
static u32 AutoSlab(u32 n, u32 slots, u32 k) {
    size_t free_vram = 0, total_vram = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));
    const double    plane_bytes = (double)(n + 2) * (n + 2) * sizeof(float);
    const double    planes      = 0.9 * (double)free_vram / ((double)slots * 2.0 * plane_bytes); // per slot buffer
    const long long fit         = (long long)planes - 2 * (long long)k;
    const u32       slab        = (u32)std::min<long long>(fit, n / (slots + 1));
    return fit >= (long long)k && slab >= k ? slab : 0;
}

static int RunStreamConfig(u32 n, u32 slab, u32 slots, u32 k, const std::string& csv, const std::string& label, u32 reps) {
    std::filesystem::create_directories("results");

    CudaEngine* engine = CudaEngine::GetInstance();
    engine->SetBufferMode(CudaBuffer::Mode::Pinned);

    const KernelVariant v   = KernelVariant::Block3D;
    const FitReport     fit = engine->CheckFit(Simulator::FieldBytes(n), Simulator::TotalBytes(n, v));
    if (!fit.safe) {
        log("skip n={} stream: {}", n, fit.reason);
        return 2;
    }
    size_t free_vram = 0, total_vram = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));
    if (CudaStreamer::DeviceBytes(n, slab, slots, k) > free_vram) {
        log("skip n={} stream: {} slots of slab {} with k={} need {:.2f} GB of VRAM, {:.2f} GB free", n, slots, slab, k,
            CudaStreamer::DeviceBytes(n, slab, slots, k) / 1e9, free_vram / 1e9);
        return 2;
    }

    // ~1 s per rep: PCIe model (12 B per cell per step at ~13 GB/s, divided by k) but never below the kernel
    // (~300 GB/s); a whole number of streamer calls, so every timed call does k steps
    const double cells = (double)n * n * n;
    const double est   = std::max(12.0 * cells / 13e9 / k, 12.0 * cells / 300e9);
    const u32    steps = (std::clamp<u32>((u32)(1.0 / est), 20, 1000) + k - 1) / k * k;

    Benchmark bench(csv, label);
    Simulator sim(n, 0.5f, v);
    sim.InitStandingWave();

    CudaStreamer streamer(sim.GetParams(), slab, slots, k);
    sim.SetStepper([&streamer](Buffer& curr, Buffer& prev, u32 s) { return streamer.Step(curr.As<float>(), prev.As<float>(), s); }, k);
    sim.Run(2 * k, k); // warm-up: two full calls
    log("footprint n={} stream slab={} slots={} k={}: {:.2f} GB host (fields {:.2f} GB), {:.2f} GB device",
        n, slab, slots, k, Benchmark::FootprintGB(), Simulator::TotalBytes(n, v) / 1e9, CudaStreamer::DeviceBytes(n, slab, slots, k) / 1e9);

    const u64 faults0 = Benchmark::MajorFaults();
    for (u32 r = 0; r < reps; ++r) {
        bench.Measure(sim, steps, k, r, r == reps - 1); // validate the last rep
    }
    if (const u64 d = Benchmark::MajorFaults() - faults0) {
        log("WARNING n={} stream: {} major faults during timing (paging), discard", n, d);
    }
    return 0;
}

// Validation gate for the streamer: after the same number of steps, the streamed field must equal the
// in-core block3d field bit for bit (same kernel, same arithmetic per cell, only the slabbing differs).
// Both runs must fit in VRAM and RAM at the same time: use small n. Returns 0 = identical, 1 = differs.
static int RunStreamCheck(u32 n, u32 slab, u32 slots, u32 k, u32 steps) {
    CudaEngine*         engine = CudaEngine::GetInstance();
    const KernelVariant v      = KernelVariant::Block3D;

    engine->SetBufferMode(CudaBuffer::Mode::Device);
    Simulator incore(n, 0.5f, v);
    incore.InitStandingWave();
    incore.Run(steps, 50);

    engine->SetBufferMode(CudaBuffer::Mode::Pinned);
    Simulator streamed(n, 0.5f, v);
    streamed.InitStandingWave();
    CudaStreamer streamer(streamed.GetParams(), slab, slots, k);
    streamed.SetStepper([&streamer](Buffer& curr, Buffer& prev, u32 s) { return streamer.Step(curr.As<float>(), prev.As<float>(), s); }, k);
    streamed.Run(steps, steps); // the last streamer call takes the remainder when k doesn't divide steps

    const float* a     = incore.CurrentField()->As<float>();
    const float* b     = streamed.CurrentField()->As<float>();
    const u64    cells = Simulator::FieldBytes(n) / sizeof(float); // ghost layer included
    u64          diff  = 0;
    double       worst = 0.0;
    for (u64 i = 0; i < cells; ++i) {
        if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) {
            ++diff;
            worst = std::max(worst, std::abs((double)a[i] - (double)b[i]));
        }
    }
    log("streamcheck n={} slab={} slots={} k={} steps={}: {} ({} of {} cells differ, max |diff| {:.2e}) | error vs exact: in-core {:.2e}, streamed {:.2e}",
        n, slab, slots, k, steps, diff == 0 ? "BIT-IDENTICAL" : "MISMATCH", diff, cells, worst,
        incore.MaxErrorVsExact(), streamed.MaxErrorVsExact());
    return diff == 0 ? 0 : 1;
}
#endif

static bool ParseKernel(const std::string& s, KernelVariant& v) {
    if (s == "naive") {
        v = KernelVariant::Naive;
        return true;
    }
    if (s == "tiled25d") {
        v = KernelVariant::Tiled25D;
        return true;
    }
    if (s == "block3d") {
        v = KernelVariant::Block3D;
        return true;
    }
    if (s == "tiled25d_zchunk") {
        v = KernelVariant::Tiled25DZChunk;
        return true;
    }
    return false;
}

// Removes <prefix><value> (e.g. --memory=managed) from the arguments, so the positional arguments of every
// mode stay as they are. Returns the value, or "" when the flag is absent.
static std::string TakeFlag(int& argc, const char* argv[], const char* prefix) {
    const size_t len = std::strlen(prefix);
    std::string  value;
    int          kept = 0;
    for (int a = 0; a < argc; ++a) {
        if (std::strncmp(argv[a], prefix, len) == 0) {
            value = argv[a] + len;
        } else {
            argv[kept++] = argv[a];
        }
    }
    argc = kept;
    return value;
}

// Buffer memory for this process, chosen before Initialize so the banner and the CSV show the mode used.
// CUDA: --memory=device (default, in-core baseline) or --memory=managed (oversubscription, Step 0).
// The stream modes choose their own buffers (pinned host memory). Metal buffers are always shared.
static bool SelectMemory(const std::string& mode, const std::string& memory) {
#if defined(TESSERA_BACKEND_CUDA)
    CudaBuffer::Mode m = CudaBuffer::Mode::Device;
    if (mode == "stream" || mode == "streamcheck") {
        if (!memory.empty()) {
            log("--memory does not apply to {}: it uses pinned host memory", mode);
            return false;
        }
        m = mode == "stream" ? CudaBuffer::Mode::Pinned : CudaBuffer::Mode::Device; // streamcheck switches itself
    } else if (memory == "managed") {
        m = CudaBuffer::Mode::Managed;
    } else if (!memory.empty() && memory != "device") {
        log("unknown --memory value: {} (use device or managed)", memory);
        return false;
    }
    CudaEngine::GetInstance()->SetBufferMode(m);
    return true;
#else
    (void)mode;
    if (!memory.empty()) {
        log("--memory is CUDA only: Metal buffers always use shared (unified) memory");
        return false;
    }
    return true;
#endif
}

int main(int argc, const char* argv[]) {
    const std::string memory    = TakeFlag(argc, argv, "--memory=");
    const std::string slots_arg = TakeFlag(argc, argv, "--slots=");
    const std::string reps_arg  = TakeFlag(argc, argv, "--reps=");
    const std::string k_arg     = TakeFlag(argc, argv, "--k=");
    if (!SelectMemory(argc > 1 ? argv[1] : "", memory)) {
        return 1;
    }
    // CUDA streams of the out-of-core streamer: 3 overlaps upload, compute and download (Shen et al. 2023),
    // 1 is the serialized level-1 baseline
    const u32 slots = slots_arg.empty() ? 3 : (u32)std::strtoul(slots_arg.c_str(), nullptr, 10);
    if (slots == 0) {
        log("bad --slots value: {}", slots_arg);
        return 1;
    }
    if (!slots_arg.empty() && std::strcmp(argc > 1 ? argv[1] : "", "stream") != 0 && std::strcmp(argc > 1 ? argv[1] : "", "streamcheck") != 0) {
        log("--slots only applies to stream and streamcheck");
        return 1;
    }
    // Temporal blocking: time steps per streamer transfer (default 1 = none). k > 1 needs 2+ slots (lagged
    // write-back) and slab >= k (a halo reaches only the neighbouring slabs).
    const u32 k = k_arg.empty() ? 1 : (u32)std::strtoul(k_arg.c_str(), nullptr, 10);
    if (k == 0 || (!k_arg.empty() && std::strcmp(argc > 1 ? argv[1] : "", "stream") != 0 && std::strcmp(argc > 1 ? argv[1] : "", "streamcheck") != 0)) {
        log("--k must be a positive number and only applies to stream and streamcheck");
        return 1;
    }
    if (k > 1 && slots < 2) {
        log("--k > 1 needs --slots=2 or more (the write-back of a slab waits for the next slab's upload)");
        return 1;
    }
    if (k > 1 && argc > 3 && std::strtoul(argv[3], nullptr, 10) != 0 && std::strtoul(argv[3], nullptr, 10) < k) { // 0 = auto
        log("--k={} needs a slab of at least {} planes", k, k);
        return 1;
    }
    // Timed repetitions per configuration (default 10). Fewer keeps slow out-of-core points affordable.
    const u32 reps = reps_arg.empty() ? 10 : (u32)std::strtoul(reps_arg.c_str(), nullptr, 10);
    if (reps == 0 || (!reps_arg.empty() && std::strcmp(argc > 1 ? argv[1] : "", "run") != 0 && std::strcmp(argc > 1 ? argv[1] : "", "stream") != 0)) {
        log("--reps must be a positive number and only applies to run and stream");
        return 1;
    }

#if defined(TESSERA_BACKEND_METAL)
    NS::AutoreleasePool* pool = NS::AutoreleasePool::alloc()->init();
#endif
    Engine::GetInstance()->Initialize();

    const std::string mode   = argc > 1 ? argv[1] : "";
    int               status = 0;
    KernelVariant     v      = KernelVariant::Naive;

    if (mode == "bandwidth") {
        RunStreamBandwidthTest();
    } else if (mode == "oocplan") {
        PrintOocPlan();
    } else if (mode == "plan") {
        std::vector<KernelVariant> kernels; // plan [kernel ...]; none = the original naive + tiled25d plan
        for (int a = 2; a < argc && status == 0; ++a) {
            if (ParseKernel(argv[a], v)) {
                kernels.push_back(v);
            } else {
                log("unknown kernel: {}", argv[a]);
                status = 1;
            }
        }
        if (kernels.empty()) {
            kernels = {KernelVariant::Naive, KernelVariant::Tiled25D};
        }
        if (status == 0) {
            PrintSweepPlan(kernels);
        }
    } else if (mode == "run" && argc >= 4 && ParseKernel(argv[3], v)) {
        const u32 n = (u32)std::strtoul(argv[2], nullptr, 10);
        if (n == 0) {
            log("bad grid size: {}", argv[2]);
            status = 1;
        } else {
            const std::string backend = Engine::GetInstance()->Info().backend; // "metal" / "cuda"
            status                    = RunConfig(n, v, argc > 4 ? argv[4] : "results/final_" + backend + "_v2.csv", argc > 5 ? argv[5] : "final-v2", reps);
        }
#if defined(TESSERA_BACKEND_CUDA)
    } else if (mode == "stream" && argc >= 4) {
        const u32 n    = (u32)std::strtoul(argv[2], nullptr, 10);
        u32       slab = (u32)std::strtoul(argv[3], nullptr, 10);
        if (n > 0 && slab == 0 && std::strcmp(argv[3], "0") == 0) {
            slab = AutoSlab(n, slots, k);
            log("auto slab for n={} slots={} k={}: {}", n, slots, k, slab == 0 ? std::string("none fits") : std::to_string(slab));
            if (slab == 0) {
                return 2; // skipped, like a point that doesn't fit
            }
        }
        if (n == 0 || slab == 0) {
            log("bad grid or slab size: {} {}", argv[2], argv[3]);
            status = 1;
        } else {
            status = RunStreamConfig(n, slab, slots, k, argc > 4 ? argv[4] : "results/stream_cuda.csv",
                                     argc > 5 ? std::string(argv[5]) : std::format("stream-b{}-s{}-k{}", slab, slots, k), reps);
        }
    } else if (mode == "streamcheck" && argc >= 5) {
        const u32 n     = (u32)std::strtoul(argv[2], nullptr, 10);
        const u32 slab  = (u32)std::strtoul(argv[3], nullptr, 10);
        const u32 steps = (u32)std::strtoul(argv[4], nullptr, 10);
        if (n == 0 || slab == 0 || steps == 0) {
            log("bad grid size, slab size or step count");
            status = 1;
        } else {
            status = RunStreamCheck(n, slab, slots, k, steps);
        }
#endif
    } else {
        log("usage: Tessera bandwidth | plan [kernel ...] | oocplan | run <n> <kernel> [csv] [label]");
        log("       Tessera stream <n> <slab> [csv] [label] | streamcheck <n> <slab> <steps>   (CUDA only; stream slab 0 = auto)");
        log("option: --memory=device|managed   buffer memory for run/bandwidth (CUDA only, default device)");
        log("option: --reps=N                  timed repetitions for run/stream (default 10)");
        log("option: --k=N                     temporal blocking: steps per transfer for stream/streamcheck (default 1)");
        log("option: --slots=N                 CUDA streams for stream/streamcheck (default 3; 1 = serialized level 1)");
        log("kernels: naive, tiled25d, block3d, tiled25d_zchunk");
        status = 1;
    }

#if defined(TESSERA_BACKEND_METAL)
    pool->release();
#endif
    return status;
}
