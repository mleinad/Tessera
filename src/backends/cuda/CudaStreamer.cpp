#include "CudaStreamer.hpp"
#include "CudaHelper.hpp"
#include "CudaKernels.hpp"

#include <algorithm>
#include <cassert>

size_t CudaStreamer::DeviceBytes(u32 n, u32 slab, u32 slots)
{
    const size_t plane = (size_t)(n + 2) * (n + 2);
    return (size_t)slots * 2 * (std::min(slab, n) + 2 * kHalo) * plane * sizeof(float);
}

CudaStreamer::CudaStreamer(const WaveParams& params, u32 slab, u32 slots)
    : m_params(params), m_slab(std::min(slab, params.nz)), m_plane((size_t)params.sz)
{
    assert(m_slab > 0 && slots > 0);
    const size_t bytes = (size_t)(m_slab + 2 * kHalo) * m_plane * sizeof(float);

    m_slots.resize(slots);
    for (Slot& s : m_slots)
    {
        CUDA_CHECK(cudaMalloc(&s.u, bytes));
        CUDA_CHECK(cudaMalloc(&s.prev, bytes));
        // Non-blocking: a plain cudaMemcpy on the legacy default stream elsewhere can't serialize the pipeline
        CUDA_CHECK(cudaStreamCreateWithFlags(&s.stream, cudaStreamNonBlocking));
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
        cudaStreamDestroy(s.stream);
        cudaFree(s.prev);
        cudaFree(s.u);
    }
}

void CudaStreamer::Compute(const Slot& s, u32 first, u32 count) const
{
    const dim3 block(32, BLOCK3D_Y, BLOCK3D_Z); // as CudaEngine::DispatchBlocks3D

    WaveParams p = m_params;
    p.nz         = count; // slab-local: strides and C stay the same
    const dim3 grid((p.nx + block.x - 1) / block.x, (p.ny + block.y - 1) / block.y, (count + block.z - 1) / block.z);

    float* u      = s.u + (first - 1) * m_plane; // the kernel's plane 1 = device plane `first`
    float* prev   = s.prev + (first - 1) * m_plane;
    void*  args[] = {&u, &prev, &p};             // order of wave_step_block3d's parameters
    CUDA_CHECK(cudaLaunchKernel(m_kernel, grid, block, args, 0, s.stream));
}

double CudaStreamer::Step(const float* u, float* u_prev)
{
    const u32    n     = m_params.nz;
    const size_t bytes = m_plane * sizeof(float); // one z-plane

    // Every stream starts after m_start, so the elapsed time covers all of them
    CUDA_CHECK(cudaEventRecord(m_start, m_slots[0].stream));
    for (size_t i = 1; i < m_slots.size(); ++i)
    {
        CUDA_CHECK(cudaStreamWaitEvent(m_slots[i].stream, m_start));
    }

    u32 c = 0; // slab index
    for (u32 z0 = 1; z0 <= n; z0 += m_slab, ++c) // z0: first interior plane of the slab
    {
        const u32   nz = std::min(m_slab, n + 1 - z0);
        const Slot& s  = m_slots[c % m_slots.size()];

        // Device plane d holds host plane z0 - kHalo + d, for both fields
        float* dev_u    = s.u;
        float* dev_prev = s.prev + kHalo * m_plane;
        CUDA_CHECK(cudaMemcpyAsync(dev_u, u + (z0 - kHalo) * m_plane, (nz + 2 * kHalo) * bytes, cudaMemcpyHostToDevice, s.stream));
        CUDA_CHECK(cudaMemcpyAsync(dev_prev, u_prev + z0 * m_plane, nz * bytes, cudaMemcpyHostToDevice, s.stream));

        Compute(s, kHalo, nz); // the slab's own planes

        // In-place write-back is safe at k = 1: no other slab of this step reads u_prev. With temporal
        // blocking both fields are written back while neighbours still read their halos from the host, so
        // the write-back must wait for the next slab's upload (event) or go to a second pair of host arrays.
        CUDA_CHECK(cudaMemcpyAsync(u_prev + z0 * m_plane, dev_prev, nz * bytes, cudaMemcpyDeviceToHost, s.stream));
    }

    // Join: slot 0's stream waits for the others, then one event marks the end of the step
    for (size_t i = 1; i < m_slots.size(); ++i)
    {
        CUDA_CHECK(cudaEventRecord(m_slots[i].done, m_slots[i].stream));
        CUDA_CHECK(cudaStreamWaitEvent(m_slots[0].stream, m_slots[i].done));
    }
    CUDA_CHECK(cudaEventRecord(m_stop, m_slots[0].stream));
    CUDA_CHECK(cudaEventSynchronize(m_stop)); // the next step reads this step's planes as halos
    CUDA_CHECK(cudaGetLastError());

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, m_start, m_stop));
    return ms / 1e3;
}
