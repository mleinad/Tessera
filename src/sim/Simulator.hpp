#ifndef Simulator_hpp
#define Simulator_hpp
#include "common/WaveCommon.h"
#include "common/Engine.hpp"
#include <functional>
#include <memory>
#include <stdio.h>

struct RunTiming {
    double gpu_s  = 0.0; // GPU execution time, summed over batches
    double wall_s = 0.0; // host elapsed time for the whole run
};

// The kernel a Simulator runs, fixed at construction. Exactly one kernel per simulator.
enum class KernelVariant {
    Naive,     // wave_step: one thread per cell
    Tiled25D,  // wave_step_tiled25d: 2.5D blocking, x/y tile in threadgroup memory, marching z (Micikevicius)
    Obstacles, // wave_step_obstacles: naive + rigid obstacles; allocates the mask, call LoadMask
    Block3D,   // wave_step_block3d: naive with 3D thread blocks (BLOCK3D_Y x BLOCK3D_Z), Sai et al.
    Tiled25DZChunk // wave_step_tiled25d_zchunk: tiled with z split into TILE_Z_CHUNK chunks, Rawat et al.
};

class Buffer;
class Kernel;
class Simulator {
public:
    Simulator(u32 n, float courant, KernelVariant variant = KernelVariant::Naive);

    // Memory a Simulator(n, variant) allocates, ghost layer included: two float32 fields,
    // plus the u8 obstacle mask for KernelVariant::Obstacles. Pass to Engine::CheckFit before constructing.
    static size_t FieldBytes(u32 n) {
        return (size_t)(n + 2) * (n + 2) * (n + 2) * sizeof(float);
    }
    static size_t MaskBytes(u32 n) {
        return (size_t)(n + 2) * (n + 2) * (n + 2);
    }
    static size_t TotalBytes(u32 n, KernelVariant variant = KernelVariant::Naive) {
        return 2 * FieldBytes(n) + (variant == KernelVariant::Obstacles ? MaskBytes(n) : 0);
    }

    void InitStandingWave();

    void InitPulse(float sigma_cells, double cx, double cy, double cz);
    void InitPulse(float sigma_cells);

    RunTiming Run(u32 steps, u32 batch = 50); // returns GPU seconds for the batch
    double    MaxErrorVsExact();

    double EncodeAndSubmit(u32 steps);

    // Optional external stepper (e.g. CudaStreamer for grids larger than GPU memory). When set, steps run
    // through it instead of the engine dispatch, up to max_steps per call (temporal blocking). A call that
    // advances s steps leaves the newest field in prev and the one before it in curr (for s = 1 that is the
    // kernel convention); the simulator then swaps the two once. Returns GPU seconds for the call.
    using Stepper = std::function<double(Buffer& curr, Buffer& prev, u32 steps)>;
    void SetStepper(Stepper stepper, u32 max_steps = 1) {
        m_stepper           = std::move(stepper);
        m_stepper_max_steps = max_steps;
    }

    u64 InteriorCells() const {
        return (u64)m_params.nx * m_params.ny * m_params.nz;
    }

    bool LoadMask(const char* path); // KernelVariant::Obstacles only

    bool DumpSliceZ(u32 z, const char* path);
    bool DumpVolume(const char* path, u32 stride);

    // Newest field, for comparisons outside the timed region (e.g. streamed vs in-core)
    Buffer* CurrentField() {
        return m_curr.get();
    }

    WaveParams GetParams() const {
        return m_params;
    }
    // True when the obstacle kernel runs (it reads the mask every step, loaded or not)
    bool HasObstacles() const {
        return m_variant == KernelVariant::Obstacles;
    }

    KernelVariant Variant() const {
        return m_variant;
    }

    const char* KernelName() const {
        return VariantName(m_variant);
    }
    static const char* VariantName(KernelVariant variant);

private:
    static const char* KernelFunction(KernelVariant variant); // name in kernel.metal / wave_kernels.cu
    void               Dispatch(Engine* engine) const;        // launch geometry depends on the variant

    WaveParams              m_params{};
    KernelVariant           m_variant = KernelVariant::Naive;
    Kernel*                 m_kernel{nullptr};
    std::unique_ptr<Buffer> m_curr;
    std::unique_ptr<Buffer> m_prev;
    std::unique_ptr<Buffer> m_mask; // KernelVariant::Obstacles only
    Stepper                 m_stepper; // empty: steps run through the engine
    u32                     m_stepper_max_steps{1};

    u64    m_steps_done{0};
    double m_theta{0}; // phase advance per step
};

#endif /* Simulator_hpp */
