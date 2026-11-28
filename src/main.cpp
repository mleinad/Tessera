#include <iostream>
#include <filesystem>
#include <vector>

#include "common/Benchmark.hpp"
#include "common/Engine.hpp"
#include "common/logger.hpp"
#include "sim/Simulator.hpp"

#if defined(TESSERA_BACKEND_METAL)
#include "Foundation/Foundation.hpp"
#include "Metal/Metal.hpp"
#endif

void RunSineTest() {
    Simulator sim(256, 0.5f);
    sim.InitStandingWave();

    sim.Run(10); // warm-up

    const u32 steps = 200;
    RunTiming t     = sim.Run(steps);

    double bytes = 12.0 * sim.InteriorCells() * steps;

    log("Max error vs exact: {:.2e} | GPU: {:.3f} ms/step ({:.1f} GB/s) | Wall: {:.3f} ms/step",
        sim.MaxErrorVsExact(),
        t.gpu_s / steps * 1e3,
        bytes / t.gpu_s / 1e9,
        t.wall_s / steps * 1e3);
}

// Short run for Xcode profiling. Not for benchmark numbers: profiling adds overhead.
// capture = false: run under Instruments (Metal System Trace) and read the timeline.
// capture = true:  writes results/trace_n<n>_<kernel>.gputrace to open in Xcode (counters, shader profiler).
//                  Outside Xcode, run with MTL_CAPTURE_ENABLED=1.
void RunProfileKernel(u32 n, KernelVariant v, bool capture) {
    const char* name  = (v == KernelVariant::Tiled) ? "tiled" : "naive";
    const u32   steps = capture ? 10 : 200;
    const u32   batch = 5;

    Simulator sim(n, 0.5f, v);
    sim.InitStandingWave();
    sim.Run(10, 5); // warm-up, outside the capture

#if defined(TESSERA_BACKEND_METAL)
    MTL::Device*         device = nullptr;
    MTL::CaptureManager* cm     = nullptr;
    if (capture) {
        std::filesystem::create_directories("results");
        char file[96];
        std::snprintf(file, sizeof(file), "results/trace_n%u_%s.gputrace", n, name);
        std::filesystem::remove_all(file); // startCapture fails if the trace already exists
        const std::string path = std::filesystem::absolute(file).string();

        cm = MTL::CaptureManager::sharedCaptureManager();
        if (!cm->supportsDestination(MTL::CaptureDestinationGPUTraceDocument)) {
            log("GPU trace capture not available: run with MTL_CAPTURE_ENABLED=1");
            return;
        }
        device = MTL::CreateSystemDefaultDevice(); // same device as the engine (one GPU on Apple Silicon)

        MTL::CaptureDescriptor* d = MTL::CaptureDescriptor::alloc()->init();
        d->setCaptureObject(device);
        d->setDestination(MTL::CaptureDestinationGPUTraceDocument);
        d->setOutputURL(NS::URL::fileURLWithPath(NS::String::string(path.c_str(), NS::UTF8StringEncoding)));

        NS::Error* err = nullptr;
        const bool ok  = cm->startCapture(d, &err);
        d->release();
        if (!ok) {
            log("startCapture failed: {}", err ? err->localizedDescription()->utf8String() : "unknown");
            device->release();
            return;
        }
        log("capturing to {}", path);
    }
#endif

    const RunTiming t = sim.Run(steps, batch);

#if defined(TESSERA_BACKEND_METAL)
    if (capture) {
        cm->stopCapture();
        device->release();
    }
#endif

    const double bytes = 12.0 * sim.InteriorCells() * steps;
    log("profile n={} {} | {:.3f} ms/step ({:.1f} GB/s, profiled) | max error {:.2e}", n, name, t.gpu_s / steps * 1e3, bytes / t.gpu_s / 1e9, sim.MaxErrorVsExact());
}

void RunVisualization() {
    std::filesystem::create_directories("frames");
    Simulator sim(256, 0.5f);
    sim.InitPulse(3.0f);

    char path[64];
    for (u32 frame = 0; frame < 240; ++frame) {
        std::snprintf(path, sizeof(path), "frames/vol_%04u.bin", frame);
        sim.DumpVolume(path, 2); // middle plane (1-based interior + ghost layer)
        sim.Run(4);              // steps per frame: more = faster motion
    }
}

static u32 SizeForGB(double gb) {
    const double target = gb * 1e9;
    u32          lo = 1, hi = 1u << 13;
    while (lo < hi) {
        const u32 mid = lo + (hi - lo + 1) / 2;
        if (static_cast<double>(Simulator::TotalBytes(mid)) <= target) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    return lo;
}

void RunDeviceMemoryTest(const char* mask_path) {
    std::filesystem::create_directories("results");

    // results/oversub_bunny_960.csv, label "oversub-bunny_960-v1"
    const std::string model = std::filesystem::path(mask_path).stem().string();
    const std::string csv   = "results/oversub_" + model + ".csv";
    const std::string label = "oversub-" + model + "-v1";

    Benchmark bench(csv, label);
    log("recording to {}", csv);

    const double sizes_gb[] = {1.2, 2.5, 3.8};
    const u32    reps       = 3;
    const u32    steps      = 10;
    const u32    batch      = 5;

    for (double gb : sizes_gb) {
        const u32 n = SizeForGB(gb);
        log("target {:.1f} GB -> n={} ({:.2f} GB actual)", gb, n, Simulator::TotalBytes(n) / 1e9);

        const FitReport fit = Engine::GetInstance()->CheckFit(Simulator::FieldBytes(n), Simulator::TotalBytes(n));
        if (!fit.safe) {
            log("skip n={}: {:.2f} GB needed, {:.2f} GB host RAM available: {}", n, fit.host_needed / 1e9, fit.host_available / 1e9, fit.reason);
            continue;
        }

        Simulator sim(n, 0.5f);
        if (!sim.LoadMask(mask_path)) { // resampled from the model's grid to n
            log("could not load {}", mask_path);
            return;
        }
        const double mid = (n + 1) * 0.5;
        sim.InitPulse(3.0f, n / 5.0, mid, mid);

        sim.Run(2, 1); // warm-up: the first steps migrate every page that was created on the CPU

        for (u32 r = 0; r < reps; ++r) {
            bench.Measure(sim, steps, batch, r);
        }
    }
    bench.PrintSummary();
}

void RunMaskedSimulation(const char* mask_path) {
    std::filesystem::create_directories("frames");

    const u32 n = 256; // must match the n the mask was voxelized for
    Simulator sim(n, 0.5f);

    // Load the mask before initializing, so the pulse skips solid cells
    if (!sim.LoadMask(mask_path)) {
        log("could not load {}\n", mask_path);
        return;
    }

    // Pulse on the centre line, a fifth of the way along x: beside a model centred in the box
    const double mid = (n + 1) * 0.5;
    sim.InitPulse(3.0f, n / 5.0, mid, mid);

    char path[64];
    for (u32 frame = 0; frame < 240; ++frame) {
        std::snprintf(path, sizeof(path), "frames/vol_%04u.bin", frame);
        sim.DumpVolume(path, 2); // whole volume, every 2nd cell per axis
        sim.Run(4);              // steps per frame: more = faster motion
    }
}

void RunOversubscriptionTest(const char* mask_path) {
    std::filesystem::create_directories("results");

    // results/oversub_bunny_960.csv, label "oversub-bunny_960-v1"
    const std::string model = std::filesystem::path(mask_path).stem().string();
    const std::string csv   = "results/oversub_" + model + ".csv";
    const std::string label = "oversub-" + model + "-v1";

    Benchmark bench(csv, label);
    log("recording to {}", csv);

    const u32 sizes[] = {512, 640, 768, 864, 928, 960, 992, 1024};
    const u32 reps    = 3;
    const u32 steps   = 10;
    const u32 batch   = 5;

    for (u32 n : sizes) {
        const FitReport fit = Engine::GetInstance()->CheckFit(Simulator::FieldBytes(n), Simulator::TotalBytes(n));
        if (!fit.safe) {
            log("skip n={}: {:.2f} GB needed, {:.2f} GB host RAM available: {}", n, fit.host_needed / 1e9, fit.host_available / 1e9, fit.reason);
            continue;
        }

        Simulator sim(n, 0.5f);
        if (!sim.LoadMask(mask_path)) { // resampled from the model's grid to n
            log("could not load {}", mask_path);
            return;
        }
        const double mid = (n + 1) * 0.5;
        sim.InitPulse(3.0f, n / 5.0, mid, mid);

        sim.Run(2, 1); // warm-up: the first steps migrate every page that was created on the CPU

        for (u32 r = 0; r < reps; ++r) {
            bench.Measure(sim, steps, batch, r);
        }
        // visualize with
        //        char path[64];
        //        std::snprintf(path, sizeof(path), "results/vol_n%u.bin", n);
        //        sim.DumpVolume(path, 4);
    }
    bench.PrintSummary();
}

void RunKernelComparison() {
    std::filesystem::create_directories("results");
    Benchmark bench("results/kernels.csv", "naive-vs-tiled-v1");

    const u32 sizes[] = {256, 512, 768, 1000};
    const u32 reps = 5, steps = 20, batch = 5;

    for (u32 n : sizes) {
        // Alternate which variant goes first, so heat build-up doesn't favour one of them
        const bool          tiled_first = (n / 256) % 2 == 1;
        const KernelVariant order[2]    = {tiled_first ? KernelVariant::Tiled : KernelVariant::Naive, tiled_first ? KernelVariant::Naive : KernelVariant::Tiled};
        for (KernelVariant v : order) {
            Simulator sim(n, 0.5f, v); // one simulator at a time: memory freed when it goes out of scope
            sim.InitStandingWave();
            sim.Run(10, 5); // warm-up
            for (u32 r = 0; r < reps; ++r) {
                bench.Measure(sim, steps, batch, r, r == reps - 1); // validate the last rep
            }
        }
    }
    bench.PrintSummary();
}

void RunBasicBenchmark() {
    struct Row {
        u32    n;
        double gb;
        bool   fast; // whole working set in fast GPU memory (VRAM / Metal working set)
        u32    rep;
        double ms, gbps, err;
    };

    std::vector<Row> rows;

    const u32 sizes[] = {256, 512};
    const u32 reps    = 5;
    const u32 steps   = 20;

    for (u32 n : sizes) {
        double gb = 2.0 * (n + 2.0) * (n + 2.0) * (n + 2.0) * 4.0 / 1e9; // both fields

        // Skip sizes that would exhaust memory instead of crashing / being OOM-killed
        const FitReport fit = Engine::GetInstance()->CheckFit(Simulator::FieldBytes(n), Simulator::TotalBytes(n));
        if (!fit.safe) {
            log("skip n={}: needs {:.2f} GB host RAM (+1 GB headroom), {:.2f} GB available: {}", n, fit.host_needed / 1e9, fit.host_available / 1e9, fit.reason);
            continue;
        }

        Simulator sim(n, 0.5f);
        sim.InitStandingWave();
        sim.Run(5, 5); // warm-up

        const size_t first = rows.size();
        for (u32 r = 0; r < reps; ++r) {
            RunTiming t    = sim.Run(steps, 5); // small batches: large steps take ~50 ms each
            double    ms   = t.gpu_s / steps * 1e3;
            double    gbps = 12.0 * sim.InteriorCells() * steps / t.gpu_s / 1e9;
            rows.push_back({n, gb, fit.fits_fast, r, ms, gbps, 0.0});
        }

        const double err = sim.MaxErrorVsExact(); // after the timed runs, outside timing
        for (size_t i = first; i < rows.size(); ++i) {
            rows[i].err = err;
        }
    }

    std::printf("n,GB,fast,rep,ms_per_step,GBps,max_error\n");
    for (const Row& row : rows) {
        std::printf("%u,%.2f,%d,%u,%.3f,%.1f,%.2e\n", row.n, row.gb, row.fast, row.rep, row.ms, row.gbps, row.err);
    }
}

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

#include <random>

void RunFinalSweep() {
    std::filesystem::create_directories("results");
    Benchmark bench("results/final_metal.csv", "final-v1");

    // SizeForGB is shared code: the CUDA build gets identical n for the same targets.
    // Dense around the RTX's 7.66 GB VRAM limit.
    const double sizes_gb[] = {0.5, 1, 2, 3, 4, 5, 6, 7, 7.5, 7.8, 8.2, 9, 10, 12, 14};

    std::vector<std::pair<u32, KernelVariant>> configs;
    for (double gb : sizes_gb) {
        configs.push_back({SizeForGB(gb), KernelVariant::Naive});
        configs.push_back({SizeForGB(gb), KernelVariant::Tiled});
    }
    std::mt19937 rng(20261128); // fixed seed: random but reproducible order
    std::shuffle(configs.begin(), configs.end(), rng);

    const u32 reps = 10;
    for (auto [n, v] : configs) {
        log("footprint before n={}: {:.2f} GB", n, Benchmark::FootprintGB());

        const FitReport fit = Engine::GetInstance()->CheckFit(Simulator::FieldBytes(n), Simulator::TotalBytes(n));
        if (!fit.safe) {
            log("skip n={}: {}", n, fit.reason);
            continue;
        }
        // ~1 s of GPU time per rep and ~50 ms per command buffer, from the model at ~230 GB/s
        const double est   = 12.0 * n * n * (double)n / 230e9;
        const u32    steps = std::clamp<u32>((u32)(1.0 / est), 20, 1000);
        const u32    batch = std::clamp<u32>((u32)(0.05 / est), 5, steps);

        Simulator sim(n, 0.5f, v);
        sim.InitStandingWave();
        sim.Run(2 * batch, batch); // warm-up

        const u64 faults0 = Benchmark::MajorFaults();
        for (u32 r = 0; r < reps; ++r) {
            bench.Measure(sim, steps, batch, r, r == reps - 1); // validate the last rep
        }

        if (const u64 d = Benchmark::MajorFaults() - faults0) {
            log("WARNING n={}: {} swap-outs during timing, discard", n, d);
        }
    }
    bench.PrintSummary();
}

int main(int argc, const char* argv[]) {
#if defined(TESSERA_BACKEND_METAL)
    NS::AutoreleasePool* pool = NS::AutoreleasePool::alloc()->init();
#endif
    Engine::GetInstance()->Initialize();

    const std::string mode   = argc > 1 ? argv[1] : "";
    int               status = 0;

    if (mode == "bandwidth") {
        RunStreamBandwidthTest();
    }
        RunFinalSweep();
        RunStreamBandwidthTest();

        // #if defined(TESSERA_BACKEND_METAL)
        //     RunOversubscriptionTest("/Users/daniel.malheiro/Documents/fcul/PPC/Projects/Tessera/tools/bunny_256.nrrd");
        //     RunOversubscriptionTest("/Users/daniel.malheiro/Documents/fcul/PPC/Projects/Tessera/tools/bunny_920.nrrd");
        //     RunOversubscriptionTest("/Users/daniel.malheiro/Documents/fcul/PPC/Projects/Tessera/tools/bunny_960.nrrd");
        // #elif defined(TESSERA_BACKEND_CUDA)
        //     RunOversubscriptionTest("/home/daniel/Dev/Tessera/tools/bunny_256.nrrd");
        //     RunOversubscriptionTest("/home/daniel/Dev/Tessera/tools/bunny_920.nrrd");
        //     RunOversubscriptionTest("/home/daniel/Dev/Tessera/tools/bunny_960.nrrd");
        // #endif

#if defined(TESSERA_BACKEND_METAL)
        pool->release();
#endif
    }
