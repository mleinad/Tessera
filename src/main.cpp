#include "tests.hpp"



// The sweep plan: shared code, so the CUDA build runs identical n in the same order.
// Dense around the RTX's 7.66 GB VRAM limit. The default kernel list {naive, tiled} gives the
// original plan (same configs, same order); other lists, e.g. {naive3d, tiled_chunked}, get their own.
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

// One configuration per process: nothing accumulates between sizes, and a crash loses one point.
// Returns 0 = measured, 2 = skipped (doesn't fit).
static int RunConfig(u32 n, KernelVariant v, const std::string& csv, const std::string& label) {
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
    const u32    reps  = 10;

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

static bool ParseKernel(const std::string& s, KernelVariant& v) {
    if (s == "naive") {
        v = KernelVariant::Naive;
        return true;
    }
    if (s == "tiled") {
        v = KernelVariant::Tiled;
        return true;
    }
    if (s == "naive3d") {
        v = KernelVariant::Naive3D;
        return true;
    }
    if (s == "tiled_chunked") {
        v = KernelVariant::TiledChunked;
        return true;
    }
    return false;
}

int main(int argc, const char* argv[]) {
#if defined(TESSERA_BACKEND_METAL)
    NS::AutoreleasePool* pool = NS::AutoreleasePool::alloc()->init();
#endif
    Engine::GetInstance()->Initialize();

    const std::string mode   = argc > 1 ? argv[1] : "";
    int               status = 0;
    KernelVariant     v      = KernelVariant::Naive;

    if (mode == "bandwidth") {
        RunStreamBandwidthTest();
    } else if (mode == "plan") {
        std::vector<KernelVariant> kernels; // plan [kernel ...]; none = the original naive + tiled plan
        for (int a = 2; a < argc && status == 0; ++a) {
            if (ParseKernel(argv[a], v)) {
                kernels.push_back(v);
            } else {
                log("unknown kernel: {}", argv[a]);
                status = 1;
            }
        }
        if (kernels.empty()) {
            kernels = {KernelVariant::Naive, KernelVariant::Tiled};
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
            status                    = RunConfig(n, v, argc > 4 ? argv[4] : "results/final_" + backend + "_v2.csv", argc > 5 ? argv[5] : "final-v2");
        }
    } else {
        log("usage: Tessera bandwidth | plan [kernel ...] | run <n> <kernel> [csv] [label]");
        log("kernels: naive, tiled, naive3d, tiled_chunked");
        status = 1;
    }

#if defined(TESSERA_BACKEND_METAL)
    pool->release();
#endif
    return status;
}
