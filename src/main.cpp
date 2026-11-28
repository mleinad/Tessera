#include "tests.hpp"

#if defined(TESSERA_BACKEND_METAL)

// Achievable DRAM bandwidth on this GPU. Run before and after the final sweep, same session.
// Ceiling for the stencil = median of update_stream on the plateau (largest sizes).
void RunStreamBandwidthTest() {
    MTL::Device*       dev = MTL::CreateSystemDefaultDevice();
    MTL::CommandQueue* q   = dev->newCommandQueue();
    MTL::Library*      lib = dev->newDefaultLibrary();

    struct Test {
        const char* kernel;
        double      traffic;
        float       expect;
    }; // traffic: DRAM bytes per buffer byte
    const Test   tests[] = {{"copy_stream", 2.0, 1.0f}, {"update_stream", 3.0, 0.5f}};
    const size_t sizes[] = {250'000'000ull, 1'000'000'000ull, 2'000'000'000ull, 4'000'000'000ull}; // per buffer
    const int    reps    = 10;                                                                     // dispatches per command buffer; even, so update_stream returns p to 0.5
    const int    trials  = 15;                                                                     // timed command buffers per point

    for (const Test& t : tests) {
        MTL::Function*             fn  = lib->newFunction(NS::String::string(t.kernel, NS::UTF8StringEncoding));
        NS::Error*                 err = nullptr;
        MTL::ComputePipelineState* pso = dev->newComputePipelineState(fn, &err);

        for (size_t bytes : sizes) {
            const size_t count = bytes / sizeof(float);
            MTL::Buffer* a     = dev->newBuffer(bytes, MTL::ResourceStorageModeShared);
            MTL::Buffer* b     = dev->newBuffer(bytes, MTL::ResourceStorageModeShared);
            std::fill_n(static_cast<float*>(a->contents()), count, 1.0f); // real floats, not denormals
            std::fill_n(static_cast<float*>(b->contents()), count, 0.5f);

            auto run = [&]() {
                MTL::CommandBuffer*         cb  = q->commandBuffer();
                MTL::ComputeCommandEncoder* enc = cb->computeCommandEncoder();
                enc->setComputePipelineState(pso);
                enc->setBuffer(a, 0, 0);
                enc->setBuffer(b, 0, 1);
                for (int r = 0; r < reps; ++r) {
                    enc->dispatchThreads(MTL::Size(bytes / 16, 1, 1), MTL::Size(pso->maxTotalThreadsPerThreadgroup(), 1, 1));
                }
                enc->endEncoding();
                cb->commit();
                cb->waitUntilCompleted();
                if (cb->status() == MTL::CommandBufferStatusError) {
                    log("GPU error in {}", t.kernel);
                }
                return cb->GPUEndTime() - cb->GPUStartTime();
            };

            run();
            run(); // warm-up: page mappings, clocks
            std::vector<double> gbs;
            for (int i = 0; i < trials; ++i) {
                gbs.push_back(t.traffic * bytes * reps / run() / 1e9);
            }
            std::sort(gbs.begin(), gbs.end());

            const float last = static_cast<float*>(b->contents())[count - 1]; // did the kernel really run?
            log("{:13s} {:4.2f} GB/buffer: median {:6.1f} GB/s [min {:6.1f}, max {:6.1f}] {}",
                t.kernel,
                bytes / 1e9,
                gbs[trials / 2],
                gbs.front(),
                gbs.back(),
                last == t.expect ? "ok" : "WRONG RESULT");
            a->release();
            b->release();
        }
        pso->release();
        fn->release();
    }
    lib->release();
    q->release();
    dev->release();
}
#endif


// The sweep plan: shared code, so the CUDA build runs identical n in the same order.
// Dense around the RTX's 7.66 GB VRAM limit.
static std::vector<std::pair<u32, KernelVariant>> SweepPlan() {
    const double sizes_gb[] = {0.5, 1, 2, 3, 4, 5, 6, 7, 7.5, 7.8, 8.2, 9, 10, 12, 14};

    std::vector<std::pair<u32, KernelVariant>> plan;
    for (double gb : sizes_gb) {
        plan.push_back({SizeForGB(gb), KernelVariant::Naive});
        plan.push_back({SizeForGB(gb), KernelVariant::Tiled});
    }
    std::mt19937 rng(20261128); // fixed seed: random but reproducible order (report it)
    std::shuffle(plan.begin(), plan.end(), rng);
    return plan;
}

// "n kernel" per line on stdout (log() goes to stderr), for the sweep script to read
static void PrintSweepPlan() {
    for (auto [n, v] : SweepPlan()) {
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
#if defined(TESSERA_BACKEND_METAL)
        RunStreamBandwidthTest();
#else
        log("bandwidth test not implemented for this backend yet");
#endif
    } else if (mode == "plan") {
        PrintSweepPlan();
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
        log("usage: Tessera bandwidth | plan | run <n> <naive|tiled> [csv] [label]");
        status = 1;
    }

#if defined(TESSERA_BACKEND_METAL)
    pool->release();
#endif
    return status;
}
