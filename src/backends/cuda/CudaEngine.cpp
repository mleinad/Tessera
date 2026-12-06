#include "CudaEngine.hpp"
#include "common/logger.hpp"
#include "common/WaveCommon.h"

#include "CudaHelper.hpp"
#include "CudaBuffer.hpp"
#include "CudaKernelLibrary.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>

CudaEngine *CudaEngine::m_instance = nullptr;

// The shared code asks for Engine::GetInstance(); the CUDA build answers with CudaEngine
Engine *Engine::GetInstance()
{
    return CudaEngine::GetInstance();
}

CudaEngine::CudaEngine()
{
}

// For the CSV buffer_mode column
static const char *BufferModeName(CudaBuffer::Mode mode)
{
    switch (mode)
    {
        case CudaBuffer::Mode::Managed: return "managed";
        case CudaBuffer::Mode::Device:  return "device";
        case CudaBuffer::Mode::Pinned:  return "pinned";
    }
    return "?";
}

// For the startup banner
static const char *BufferModeDescription(CudaBuffer::Mode mode)
{
    switch (mode)
    {
        case CudaBuffer::Mode::Managed: return "managed (cudaMallocManaged; can oversubscribe)";
        case CudaBuffer::Mode::Device:  return "device (VRAM only, cudaMalloc; capped by free VRAM)";
        case CudaBuffer::Mode::Pinned:  return "pinned (cudaHostAlloc host RAM; z-slabs streamed to the GPU)";
    }
    return "?";
}

CudaEngine::~CudaEngine()
{
}

bool CudaEngine::Initialize()
{
    if (m_initialized)
    {
        return false;
    }

    CUDA_CHECK(cudaSetDevice(m_device)); // also creates the CUDA context

    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, m_device);

    size_t free_bytes = 0;
    size_t total_bytes = 0;

    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));

    CUDA_CHECK(cudaStreamCreate(&m_stream));
    CUDA_CHECK(cudaEventCreate(&m_start));
    CUDA_CHECK(cudaEventCreate(&m_stop));
    m_kernels = std::make_unique<CudaKernelLibrary>();
    m_initialized = true;

    // Peak DRAM bandwidth: the stencil is memory-bound, so this is the roofline to compare GB/s against
    int mem_clock_khz = 0, bus_width_bits = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, m_device));
    CUDA_CHECK(cudaDeviceGetAttribute(&bus_width_bits, cudaDevAttrGlobalMemoryBusWidth, m_device));
    const double peak_gbs = 2.0 * mem_clock_khz * 1e3 * (bus_width_bits / 8.0) / 1e9; // x2: double data rate

    int driver = 0;
    int runtime = 0;
    CUDA_CHECK(cudaDriverGetVersion(&driver));
    CUDA_CHECK(cudaRuntimeGetVersion(&runtime));

    // Largest cubic grid whose two float32 fields fit in free VRAM: 2 * (n+2)^3 * 4 bytes
    const u64 n_fit = (u64)std::cbrt(free_bytes / 8.0) - 2;

    constexpr double GB = 1024.0 * 1024.0 * 1024.0;

    log("==== Tessera | CUDA backend ====");
    log("Device              : {} (sm_{}{}, {} SMs)", prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    log("Driver / runtime    : {}.{} / {}.{}", driver / 1000, (driver % 1000) / 10, runtime / 1000, (runtime % 1000) / 10);
    log("Memory model        : {}", prop.integrated ? "integrated (GPU shares system RAM)" : "discrete (separate VRAM; managed memory migrates pages over PCIe)");
    log("VRAM                : {:.2f} GB total, {:.2f} GB free", total_bytes / GB, free_bytes / GB);    log("Peak DRAM bandwidth : {:.0f} GB/s", peak_gbs);
    log("Oversubscription    : {}", prop.concurrentManagedAccess ? "supported (managed memory can exceed VRAM)" : "NOT supported (grids larger than VRAM will fail)");
    log("Largest in-VRAM grid: {}^3 interior cells (2 x float32 fields)", n_fit);
    log("Buffer memory       : {}", BufferModeDescription(m_buffer_mode));
    log("Kernel tunables     : TILE {}x{}, TILE_Z_CHUNK {}, BLOCK3D 32x{}x{}", TILE_X, TILE_Y, TILE_Z_CHUNK, BLOCK3D_Y, BLOCK3D_Z);
    if (prop.major * 10 + prop.minor != 86)
    {
        log("WARNING: kernels are built for sm_86 but this device is sm_{}{}", prop.major, prop.minor);
    }

    m_info.backend = "cuda";
    m_info.device = prop.name;
    m_info.memory_model = prop.integrated ? "unified" : "discrete";
    m_info.buffer_mode = BufferModeName(m_buffer_mode);
    m_info.driver = std::to_string(driver) + " / " + std::to_string(runtime);
    m_info.peak_gbs = peak_gbs;
    m_info.memory_gb = free_bytes / 1e9; // what the grid can use without oversubscribing

    return true;
}
CudaEngine *CudaEngine::GetInstance()
{
    if (!m_instance)
    {
        m_instance = new CudaEngine();
    }
    return m_instance;
}

void CudaEngine::SetBufferMode(CudaBuffer::Mode mode)
{
    m_buffer_mode      = mode;
    m_info.buffer_mode = BufferModeName(mode);
}

std::unique_ptr<Buffer> CudaEngine::CreateBuffer(size_t bytes)
{
    return std::make_unique<CudaBuffer>(bytes, m_buffer_mode);
}
Kernel *CudaEngine::GetKernel(const std::string &name)
{
    return m_kernels->Get(name);
}

bool CudaEngine::Begin()
{
    CUDA_CHECK(cudaEventRecord(m_start, m_stream));
    return true;
}
void CudaEngine::SetBuffer(Buffer *buffer, uint32_t index)
{
    assert(index < kMaxBinds);
    m_buffer_slots[index] = static_cast<CudaBuffer *>(buffer)->DevicePtr(); // Device mode: uploads if the host copy is newer
    m_args[index] = &m_buffer_slots[index];
}
void CudaEngine::SetBytes(const void *data, size_t bytes, uint32_t index)
{
    assert(index < kMaxBinds && bytes <= kMaxBindBytes);
    std::memcpy(m_byte_slots[index], data, bytes);
    m_args[index] = m_byte_slots[index];
}

void CudaEngine::Dispatch3D(Kernel *kernel, size_t x, size_t y, size_t z)
{
    // 32 wide in x (one warp, contiguous in memory) like Metal's threadExecutionWidth; 32 x 8 = 256 threads
    const dim3 block(32, 8, 1);
    const dim3 grid((unsigned)((x + block.x - 1) / block.x), (unsigned)((y + block.y - 1) / block.y), (unsigned)z);
    CUDA_CHECK(cudaLaunchKernel(static_cast<CudaKernel *>(kernel)->Get(), grid, block, m_args, 0, m_stream));
}

// Column kernels (wave_step_tiled25d): one TILE_X x TILE_Y block per x/y tile, each marching the whole z
// column. The block shape must match the kernel's shared-memory tile, as in MetalEngine::DispatchColumns.
void CudaEngine::DispatchColumns(Kernel *kernel, size_t x, size_t y)
{
    const dim3 block(TILE_X, TILE_Y, 1);
    const dim3 grid((unsigned)((x + TILE_X - 1) / TILE_X), (unsigned)((y + TILE_Y - 1) / TILE_Y), 1);
    CUDA_CHECK(cudaLaunchKernel(static_cast<CudaKernel *>(kernel)->Get(), grid, block, m_args, 0, m_stream));
}

// wave_step_tiled25d_zchunk: as DispatchColumns, plus one block per TILE_Z_CHUNK planes in z
void CudaEngine::DispatchColumnChunks(Kernel *kernel, size_t x, size_t y, size_t z)
{
    const dim3 block(TILE_X, TILE_Y, 1);
    const dim3 grid((unsigned)((x + TILE_X - 1) / TILE_X), (unsigned)((y + TILE_Y - 1) / TILE_Y),
                    (unsigned)((z + TILE_Z_CHUNK - 1) / TILE_Z_CHUNK));
    CUDA_CHECK(cudaLaunchKernel(static_cast<CudaKernel *>(kernel)->Get(), grid, block, m_args, 0, m_stream));
}

// wave_step_block3d: one thread per cell in 32 x BLOCK3D_Y x BLOCK3D_Z blocks (Dispatch3D uses 32 x 8 x 1)
void CudaEngine::DispatchBlocks3D(Kernel *kernel, size_t x, size_t y, size_t z)
{
    const dim3 block(32, BLOCK3D_Y, BLOCK3D_Z);
    const dim3 grid((unsigned)((x + block.x - 1) / block.x), (unsigned)((y + block.y - 1) / block.y),
                    (unsigned)((z + block.z - 1) / block.z));
    CUDA_CHECK(cudaLaunchKernel(static_cast<CudaKernel *>(kernel)->Get(), grid, block, m_args, 0, m_stream));
}

// Flat kernels (copy_stream, update_stream): 256-thread blocks, the kernel bounds-checks the tail
void CudaEngine::Dispatch1D(Kernel *kernel, size_t count)
{
    const dim3 block(256, 1, 1);
    const dim3 grid((unsigned)((count + block.x - 1) / block.x), 1, 1);
    CUDA_CHECK(cudaLaunchKernel(static_cast<CudaKernel *>(kernel)->Get(), grid, block, m_args, 0, m_stream));
}

double CudaEngine::Submit()
{
    CUDA_CHECK(cudaEventRecord(m_stop, m_stream));
    CUDA_CHECK(cudaEventSynchronize(m_stop)); // host may touch managed buffers after this
    CUDA_CHECK(cudaGetLastError());           // errors raised while the kernels ran

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, m_start, m_stop));
    return ms / 1e3;
}

struct HostMemory
{
    size_t available = 0; // MemAvailable: what the kernel can hand out without swapping anything
    size_t swap_free = 0; // SwapFree: room to push other programs' memory out to make space
};

static HostMemory ReadHostMemory()
{
    HostMemory m;
    std::FILE *f = std::fopen("/proc/meminfo", "r");
    if (!f)
    {
        return m;
    }
    char   line[256];
    size_t kb = 0;
    while (std::fgets(line, sizeof(line), f))
    {
        if (std::sscanf(line, "MemAvailable: %zu kB", &kb) == 1)
        {
            m.available = kb * 1024;
        }
        else if (std::sscanf(line, "SwapFree: %zu kB", &kb) == 1)
        {
            m.swap_free = kb * 1024;
        }
    }
    std::fclose(f);
    return m;
}

FitReport CudaEngine::CheckFit(size_t bytes_per_buffer, size_t total_bytes) const
{
    (void)bytes_per_buffer; // CUDA has no per-allocation limit below free memory

    size_t free_vram = 0, total_vram = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));

    const HostMemory mem = ReadHostMemory();

    FitReport r;
    r.fits_fast = total_bytes <= free_vram;
    r.host_available = mem.available;

    // The simulator initialises and validates on the CPU, so every page is in host RAM at some point:
    // Managed pages are first created on the CPU, Device mode keeps a host mirror of each buffer.
    // Peak host use is therefore the whole working set. Lower this to (total - free VRAM) once
    // initialisation and validation run on the GPU.
    r.host_needed = total_bytes;

    if (m_buffer_mode == CudaBuffer::Mode::Device && !r.fits_fast)
    {
        r.reason = "device mode needs the whole working set in free VRAM";
    }
    else if (m_buffer_mode == CudaBuffer::Mode::Pinned)
    {
        // Pinned pages cannot be swapped out, so swap does not count: the fields must fit in free RAM
        r.safe = r.host_needed + kHostHeadroom <= mem.available;
        if (!r.safe)
        {
            r.reason = "pinned mode needs the whole working set in free RAM (pinned pages cannot be swapped)";
        }
    }
    else if (r.host_needed + kHostHeadroom <= mem.available)
    {
        r.safe = true; // fits in free RAM
    }
    else if (r.host_needed + kHostHeadroom <= mem.available + mem.swap_free)
    {
        // Like the Metal version, low free RAM alone is not a reason to skip: Linux can push other
        // programs' memory to swap to make room. Our own managed pages are driver-owned and stay in RAM,
        // so this only works if other programs have that much memory to give up; past RAM + swap the
        // OOM killer is certain, which is the hard limit below.
        r.safe = true;
        log("note: needs {:.1f} GB, only {:.1f} GB free; relying on {:.1f} GB of swap. Close other apps "
            "(and VS Code), expect a slow start, and check the major-fault count for swapping during timing",
            (r.host_needed + kHostHeadroom) / 1e9, mem.available / 1e9,
            (r.host_needed + kHostHeadroom - mem.available) / 1e9);
    }
    else
    {
        r.reason = "not enough RAM even counting swap (the process would be OOM-killed)";
    }
    return r;
}
