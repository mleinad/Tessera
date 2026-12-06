#ifndef CudaStreamer_hpp
#define CudaStreamer_hpp

#include "common/WaveCommon.h"

#include <cuda_runtime.h>

#include <vector>

// Out-of-core stepping: z-slab streaming over `slots` CUDA streams with temporal blocking of up to `k` steps
// per transfer (overlapped tiling: Shen et al. 2020, PACC; 3 streams and few large chunks: Shen et al. 2023).
// The two fields stay in pinned host memory (CudaBuffer::Mode::Pinned). The interior z-planes are cut into
// slabs of `slab` planes; slab c goes to slot c % slots, which owns one stream and device buffers for one slab
// plus k halo planes per side. One call advances s <= k steps; per slab, in order:
//   H2D  u      planes [z0-s, z0+nz+s)       (clipped to the ghost planes 0 and n+1)
//   H2D  u_prev planes [z0-s+1, z0+nz+s-1)
//   s launches of the unchanged block3d kernel; launch j computes [z0-(s-j), z0+nz+(s-j)), shrinking by one
//   plane per side each time, so after s steps the slab's own planes are exact (the halo work is redundant)
//   D2H  newest field -> u_prev planes [z0, z0+nz), and for s > 1 the one before it -> u
// Different slots overlap: one slab uploads while another computes and a third downloads. A slot's buffers are
// reused safely without events because slab c + slots is queued on the same stream as slab c.
// s = 1 is exactly level 2 (the old field is still on the host, u_prev is only read on the slab's own planes,
// so each slab writes back at once). For s > 1 the write-back of slab c overwrites planes that slabs c - 1 and
// c + 1 still upload as halos, so it is issued after slab c + 1's upload and waits for both neighbours' uploads
// (lagged write-back; needs slots >= 2 and slab >= k). All streams join at the end of the call: the next call
// reads these planes as halos.
class CudaStreamer
{
public:
    CudaStreamer(const WaveParams& params, u32 slab, u32 slots = 3, u32 k = 1);
    ~CudaStreamer();

    CudaStreamer(const CudaStreamer&)            = delete;
    CudaStreamer& operator=(const CudaStreamer&) = delete;

    // Advances `steps` (1..k) time steps over the whole grid. u: newest field (time t), u_prev: time t-1. On
    // return u_prev holds t+steps and u holds t+steps-1, so the caller swaps once, as for one kernel step.
    // Both pinned host pointers. Returns GPU seconds, copies included.
    double Step(float* u, float* u_prev, u32 steps);

    u32 K() const { return m_k; }

    // Device memory this streamer allocates for a given grid, slab size, slot count and blocking factor
    static size_t DeviceBytes(u32 n, u32 slab, u32 slots, u32 k);

private:
    struct Slot
    {
        float*       u{nullptr};    // slab + 2k planes; device plane d = host plane `lo` + d (see Step)
        float*       prev{nullptr}; // same shape and mapping
        cudaStream_t stream{nullptr};
        cudaEvent_t  uploaded{nullptr}; // after this slot's latest uploads (lagged write-back waits on it)
        cudaEvent_t  done{nullptr};     // marks the end of this slot's work in a call (join)
    };

    // Runs block3d on device planes [first, first + count) of the buffers u (read) and prev (overwritten with
    // the new field). The kernel always starts at its plane 1 (ghost offset), so the pointers are shifted.
    void Compute(cudaStream_t stream, float* u, float* prev, u32 first, u32 count) const;

    // Uploads slab c and runs its `steps` launches
    void UploadAndCompute(const float* u, const float* u_prev, u32 c, u32 steps) const;
    // Downloads slab c's newest field to u_prev and, for steps > 1, the previous one to u
    void WriteBack(float* u, float* u_prev, u32 c, u32 steps, u32 slabs) const;

    WaveParams        m_params{};
    u32               m_slab{0};
    u32               m_k{1};
    size_t            m_plane{0}; // floats per z-plane, ghost layer included: (n+2)^2
    std::vector<Slot> m_slots;
    const void*       m_kernel{nullptr};
    cudaEvent_t       m_start{nullptr}; // GPU timing for Step(), on slot 0's stream
    cudaEvent_t       m_stop{nullptr};
};

#endif /* CudaStreamer_hpp */
