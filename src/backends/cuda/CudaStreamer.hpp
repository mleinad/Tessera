#ifndef CudaStreamer_hpp
#define CudaStreamer_hpp

#include "common/WaveCommon.h"

#include <cuda_runtime.h>

#include <vector>

// Out-of-core stepping, level 2: z-slab streaming over `slots` CUDA streams, no temporal blocking (k = 1).
// The two fields stay in pinned host memory (CudaBuffer::Mode::Pinned). The interior z-planes are cut into
// slabs of `slab` planes; slab c goes to slot c % slots. Each slot owns one stream and device buffers for one
// slab, and runs, in order:
//   H2D  u      planes [z0-1, z0+nz+1)  (slab plus one halo plane on each side)
//   H2D  u_prev planes [z0, z0+nz)
//   wave_step_block3d on the slab (unchanged kernel, slab-local nz)
//   D2H  u_prev planes [z0, z0+nz)
// Different slots overlap: one slab uploads while another computes and a third downloads (two copy engines
// plus the SMs; Shen et al. 2023 use 3 streams for this). Reusing a slot's buffers is safe without events,
// because slab c + slots is queued on the same stream as slab c. Slabs of one step are independent: u is only
// read and each slab writes its own u_prev planes. The next step reads them as halos, so Step() joins all
// streams at the end. slots = 1 is exactly level 1 (fully serialized), kept as the baseline.
class CudaStreamer
{
public:
    CudaStreamer(const WaveParams& params, u32 slab, u32 slots = 3);
    ~CudaStreamer();

    CudaStreamer(const CudaStreamer&)            = delete;
    CudaStreamer& operator=(const CudaStreamer&) = delete;

    // One time step over the whole grid. u: newest field (read), u_prev: older field, overwritten with
    // the new one (same convention as the kernels). Both pinned host pointers. Returns GPU seconds,
    // copies included.
    double Step(const float* u, float* u_prev);

    // Device memory this streamer allocates for a given grid, slab size and slot count
    static size_t DeviceBytes(u32 n, u32 slab, u32 slots);

private:
    struct Slot
    {
        float*       u{nullptr};    // slab + 2 * kHalo planes of u (device plane 0 = host plane z0 - kHalo)
        float*       prev{nullptr}; // same shape and mapping, for u_prev
        cudaStream_t stream{nullptr};
        cudaEvent_t  done{nullptr}; // marks the end of this slot's work in a step (join)
    };

    // Halo planes per side. Temporal blocking with k steps per transfer needs k (and both fields' halos).
    static constexpr u32 kHalo = 1;

    // Runs wave_step_block3d on device planes [first, first + count) of a slot. The kernel always starts at its
    // plane 1 (ghost offset), so the pointers are shifted to make plane `first` its plane 1.
    // Temporal blocking: k launches with a shrinking range, swapping u and prev in between.
    void Compute(const Slot& s, u32 first, u32 count) const;

    WaveParams        m_params{};
    u32               m_slab{0};
    size_t            m_plane{0}; // floats per z-plane, ghost layer included: (n+2)^2
    std::vector<Slot> m_slots;
    const void*       m_kernel{nullptr};
    cudaEvent_t       m_start{nullptr}; // GPU timing for Step(), on slot 0's stream
    cudaEvent_t       m_stop{nullptr};
};

#endif /* CudaStreamer_hpp */
