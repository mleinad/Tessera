#include "CudaStreamer.hpp"
#include "CudaHelper.hpp"
#include "CudaKernels.hpp"

#include <algorithm>
#include <cassert>
#include <utility>

size_t CudaStreamer::DeviceBytes(u32 n, u32 slab, u32 slots, u32 k)
{
    const size_t plane = (size_t)(n + 2) * (n + 2);
    return (size_t)slots * 2 * (std::min(slab, n) + 2 * k) * plane * sizeof(float);
}

CudaStreamer::CudaStreamer(const WaveParams& params, u32 slab, u32 slots, u32 k)
    : m_params(params), m_slab(std::min(slab, params.nz)), m_k(k), m_plane((size_t)params.sz)
{
    assert(m_slab > 0 && slots > 0 && k > 0);
    assert((k == 1 || slots >= 2) && "temporal blocking needs 2+ slots (lagged write-back)");
    assert((k <= m_slab) && "a halo of k planes must not reach past the neighbouring slab");
    const size_t bytes = (size_t)(m_slab + 2 * m_k) * m_plane * sizeof(float);

    m_slots.resize(slots);
    for (Slot& s : m_slots)
    {
        CUDA_CHECK(cudaMalloc(&s.u, bytes));
        CUDA_CHECK(cudaMalloc(&s.prev, bytes));
        // Non-blocking: a plain cudaMemcpy on the legacy default stream elsewhere can't serialize the pipeline
        CUDA_CHECK(cudaStreamCreateWithFlags(&s.stream, cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreateWithFlags(&s.uploaded, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&s.done, cudaEventDisableTiming));
    }
    CUDA_CHECK(cudaEventCreate(&m_start));
    CUDA_CHECK(cudaEventCreate(&m_stop));

    m_kernel = FindCudaKernel("wave_step_block3d"); // the fastest in-core kernel, unchanged
    assert(m_kernel && "wave_step_block3d not found in wave_kernels.cu");
}

CudaStreamer::~CudaStreamer()
{
    cudaEventDestroy(m_stop);
    cudaEventDestroy(m_start);
    for (Slot& s : m_slots)
    {
        cudaEventDestroy(s.done);
        cudaEventDestroy(s.uploaded);
        cudaStreamDestroy(s.stream);
        cudaFree(s.prev);
        cudaFree(s.u);
    }
}

void CudaStreamer::Compute(cudaStream_t stream, float* u, float* prev, u32 first, u32 count) const
{
    const dim3 block(32, BLOCK3D_Y, BLOCK3D_Z); // as CudaEngine::DispatchBlocks3D

    WaveParams p = m_params;
    p.nz         = count; // slab-local: strides and C stay the same
    const dim3 grid((p.nx + block.x - 1) / block.x, (p.ny + block.y - 1) / block.y, (count + block.z - 1) / block.z);

    float* ku     = u + (first - 1) * m_plane; // the kernel's plane 1 = device plane `first`
    float* kprev  = prev + (first - 1) * m_plane;
    void*  args[] = {&ku, &kprev, &p};         // order of wave_step_block3d's parameters
    CUDA_CHECK(cudaLaunchKernel(m_kernel, grid, block, args, 0, stream));
}

// Host planes of slab c for a call of s steps. All ranges are [first, last) in host planes; the device buffers
// map host plane lo + d to device plane d. Clipping to [0, n+2) makes the boundary slabs upload the zero ghost
// planes (never written: every compute range stays inside [1, n]).
struct SlabRanges
{
    u32 z0, nz;     // the slab's own interior planes
    u32 lo, hi;     // u upload: s halo planes per side
    u32 plo, phi;   // u_prev upload: s-1 halo planes per side (step 1 reads u_prev only where it computes)
};

static SlabRanges RangesOf(u32 c, u32 slab, u32 n, u32 s)
{
    SlabRanges r;
    r.z0  = 1 + c * slab;
    r.nz  = std::min(slab, n + 1 - r.z0);
    r.lo  = r.z0 > s ? r.z0 - s : 0;
    r.hi  = std::min(r.z0 + r.nz + s, n + 2);
    r.plo = r.z0 + 1 > s ? r.z0 + 1 - s : 0;
    r.phi = std::min(r.z0 + r.nz + s - 1, n + 2);
    return r;
}

void CudaStreamer::UploadAndCompute(const float* u, const float* u_prev, u32 c, u32 steps) const
{
    const u32        n     = m_params.nz;
    const size_t     bytes = m_plane * sizeof(float); // one z-plane
    const Slot&      s     = m_slots[c % m_slots.size()];
    const SlabRanges r     = RangesOf(c, m_slab, n, steps);

    CUDA_CHECK(cudaMemcpyAsync(s.u, u + r.lo * m_plane, (r.hi - r.lo) * bytes, cudaMemcpyHostToDevice, s.stream));
    CUDA_CHECK(cudaMemcpyAsync(s.prev + (r.plo - r.lo) * m_plane, u_prev + r.plo * m_plane, (r.phi - r.plo) * bytes,
                               cudaMemcpyHostToDevice, s.stream));
    CUDA_CHECK(cudaEventRecord(s.uploaded, s.stream));

    float* cur = s.u;    // newest field so far
    float* old = s.prev; // the one before it; each launch overwrites it with the next field
    for (u32 j = 1; j <= steps; ++j)
    {
        const u32 shrink = steps - j; // extra planes per side this launch must still produce
        const u32 first  = std::max(r.z0 > shrink ? r.z0 - shrink : 1u, 1u);
        const u32 last   = std::min(r.z0 + r.nz + shrink, n + 1);
        Compute(s.stream, cur, old, first - r.lo, last - first);
        std::swap(cur, old);
    }
}

void CudaStreamer::WriteBack(float* u, float* u_prev, u32 c, u32 steps, u32 slabs) const
{
    const u32        n     = m_params.nz;
    const size_t     bytes = m_plane * sizeof(float);
    const Slot&      s     = m_slots[c % m_slots.size()];
    const SlabRanges r     = RangesOf(c, m_slab, n, steps);

    // After `steps` launches the newest field is in prev for an odd count, in u for an even one
    const float* newest = (steps % 2 == 1) ? s.prev : s.u;
    const float* older  = (steps % 2 == 1) ? s.u : s.prev;
    const size_t off    = (r.z0 - r.lo) * m_plane;

    if (steps > 1)
    {
        // Both neighbours must have uploaded their halos (old values of this slab's edge planes) first.
        // The events hold their latest uploads; with 2 slots slab c - 1 shares slab c + 1's stream, whose
        // upload is queued later, so waiting on it covers both.
        if (c + 1 < slabs)
        {
            CUDA_CHECK(cudaStreamWaitEvent(s.stream, m_slots[(c + 1) % m_slots.size()].uploaded));
        }
        if (c > 0)
        {
            CUDA_CHECK(cudaStreamWaitEvent(s.stream, m_slots[(c - 1) % m_slots.size()].uploaded));
        }
        CUDA_CHECK(cudaMemcpyAsync(u + r.z0 * m_plane, older + off, r.nz * bytes, cudaMemcpyDeviceToHost, s.stream));
    }
    CUDA_CHECK(cudaMemcpyAsync(u_prev + r.z0 * m_plane, newest + off, r.nz * bytes, cudaMemcpyDeviceToHost, s.stream));
}

double CudaStreamer::Step(float* u, float* u_prev, u32 steps)
{
    assert(steps >= 1 && steps <= m_k);
    const u32 n     = m_params.nz;
    const u32 slabs = (n + m_slab - 1) / m_slab;

    // Every stream starts after m_start, so the elapsed time covers all of them
    CUDA_CHECK(cudaEventRecord(m_start, m_slots[0].stream));
    for (size_t i = 1; i < m_slots.size(); ++i)
    {
        CUDA_CHECK(cudaStreamWaitEvent(m_slots[i].stream, m_start));
    }

    for (u32 c = 0; c < slabs; ++c)
    {
        UploadAndCompute(u, u_prev, c, steps);
        if (steps == 1)
        {
            WriteBack(u, u_prev, c, steps, slabs); // level 2: safe at once
        }
        else if (c > 0)
        {
            WriteBack(u, u_prev, c - 1, steps, slabs); // lagged: after slab c's upload is queued
        }
    }
    if (steps > 1)
    {
        WriteBack(u, u_prev, slabs - 1, steps, slabs);
    }

    // Join: slot 0's stream waits for the others, then one event marks the end of the call
    for (size_t i = 1; i < m_slots.size(); ++i)
    {
        CUDA_CHECK(cudaEventRecord(m_slots[i].done, m_slots[i].stream));
        CUDA_CHECK(cudaStreamWaitEvent(m_slots[0].stream, m_slots[i].done));
    }
    CUDA_CHECK(cudaEventRecord(m_stop, m_slots[0].stream));
    CUDA_CHECK(cudaEventSynchronize(m_stop)); // the next call reads these planes as halos
    CUDA_CHECK(cudaGetLastError());

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, m_start, m_stop));
    return ms / 1e3;
}
