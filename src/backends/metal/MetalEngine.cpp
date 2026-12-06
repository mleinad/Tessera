#include "MetalEngine.hpp"
#include "MetalBuffer.hpp"
#include "MetalKernelLibrary.hpp"
#include "common/logger.hpp"
#include "common/WaveCommon.h"

#include <cassert>
#include <cmath>
#include <mach/mach.h> // host_statistics64: free RAM for CheckFit

MetalEngine* MetalEngine::m_instance = nullptr;

// The shared code asks for Engine::GetInstance(); the Metal build answers with MetalEngine
Engine* Engine::GetInstance() {
    return MetalEngine::GetInstance();
}

MetalEngine::MetalEngine() {
}

MetalEngine::~MetalEngine() {
}

MetalEngine* MetalEngine::GetInstance() {
    if (!m_instance) {
        m_instance = new MetalEngine(); // declares a local; the static stays null
    }
    return m_instance;
}

bool MetalEngine::Initialize() {
    if (m_initialized) {
        return false;
    }
    m_device = MTL::CreateSystemDefaultDevice();

    assert(m_device);
    if (!m_device) {
        log("Metal: no device available");
        return false;
    }

    m_info.backend      = "metal";
    m_info.device       = m_device->name()->utf8String();
    m_info.memory_model = m_device->hasUnifiedMemory() ? "unified" : "discrete";
    m_info.buffer_mode  = "shared";
    m_info.peak_gbs     = m_info.device.find("M4 Pro") != std::string::npos ? 273.0 : 0.0;   // Apple's spec
    m_info.memory_gb    = m_device->recommendedMaxWorkingSetSize() / 1e9;

    m_command_queue = m_device->newCommandQueue();
    m_kernels       = std::make_unique<MetalKernelLibrary>(m_device);
    m_initialized   = true;

    const double working_set = (double)m_device->recommendedMaxWorkingSetSize();
    const double ram         = (double)NS::ProcessInfo::processInfo()->physicalMemory();

    // Largest cubic grid whose two float32 fields fit in the working set: 2 * (n+2)^3 * 4 bytes
    const u64 n_fit = (u64)std::cbrt(working_set / 8.0) - 2;

    constexpr double GB = 1024.0 * 1024.0 * 1024.0;

    log("==== Tessera | Metal backend ====");
    log("Device              : {}", m_device->name()->utf8String());
    log("Memory model        : {}", m_device->hasUnifiedMemory() ? "unified (CPU and GPU share one memory pool, no transfers)" : "discrete (separate VRAM)");
    log("Physical RAM        : {:.2f} GB", ram / GB);
    log("GPU working set     : {:.2f} GB (recommended max before paging)", working_set / GB);
    log("Max buffer length   : {:.2f} GB (per field)", m_device->maxBufferLength() / GB);
    log("Largest in-set grid : {}^3 interior cells (2 x float32 fields)", n_fit);
    log("Kernel tunables     : TILE {}x{}, TILE_Z_CHUNK {}, BLOCK3D 32x{}x{}", TILE_X, TILE_Y, TILE_Z_CHUNK, BLOCK3D_Y, BLOCK3D_Z);

    return true;
}

std::unique_ptr<Buffer> MetalEngine::CreateBuffer(size_t bytes) {
    return std::make_unique<MetalBuffer>(bytes);
}

Kernel* MetalEngine::GetKernel(const std::string& name) {
    return m_kernels->Get(name);
}

bool MetalEngine::Begin() {
    m_pool                    = NS::AutoreleasePool::alloc()->init(); // per-batch objects die with this pool
    m_command_buffer          = m_command_queue->commandBuffer();
    m_compute_command_encoder = m_command_buffer->computeCommandEncoder(); // serial by default: dispatches run in order

    return true;
}

void MetalEngine::SetBuffer(Buffer* buffer, uint32_t index) {
    m_compute_command_encoder->setBuffer(static_cast<MetalBuffer*>(buffer)->Get(), 0, index);
}

void MetalEngine::SetBytes(const void* data, size_t bytes, uint32_t index) {
    m_compute_command_encoder->setBytes(data, bytes, index);
}

double MetalEngine::Submit() {
    m_compute_command_encoder->endEncoding();
    m_command_buffer->commit();
    m_command_buffer->waitUntilCompleted();
    if (m_command_buffer->status() == MTL::CommandBufferStatusError) {
        log("GPU error: {}", m_command_buffer->error()->localizedDescription()->utf8String());
    }

    // extract out in seperate metrics layer
    double gpu = m_command_buffer->GPUEndTime() - m_command_buffer->GPUStartTime();
    m_pool->release(); // frees m_cmd and m_encoder

    m_command_buffer          = nullptr;
    m_compute_command_encoder = nullptr;
    m_pool                    = nullptr;

    return gpu;
}

void MetalEngine::Dispatch3D(Kernel* kernel, size_t x, size_t y, size_t z) {
    Dispatch3D(static_cast<MetalKernel*>(kernel)->Get(), MTL::Size(x, y, z));
}

void MetalEngine::DispatchColumns(Kernel* kernel, size_t x, size_t y) {
    MTL::ComputePipelineState* pso = static_cast<MetalKernel*>(kernel)->Get();
    m_compute_command_encoder->setComputePipelineState(pso);
    m_compute_command_encoder->dispatchThreadgroups(MTL::Size((x + TILE_X - 1) / TILE_X, (y + TILE_Y - 1) / TILE_Y, 1), // Thread group grid
                                                    MTL::Size(TILE_X, TILE_Y, 1));                                      // Threads per thread group
}

// wave_step_tiled25d_zchunk: as DispatchColumns, plus one threadgroup per TILE_Z_CHUNK planes in z
void MetalEngine::DispatchColumnChunks(Kernel* kernel, size_t x, size_t y, size_t z) {
    MTL::ComputePipelineState* pso = static_cast<MetalKernel*>(kernel)->Get();
    m_compute_command_encoder->setComputePipelineState(pso);
    m_compute_command_encoder->dispatchThreadgroups(MTL::Size((x + TILE_X - 1) / TILE_X, (y + TILE_Y - 1) / TILE_Y,
                                                              (z + TILE_Z_CHUNK - 1) / TILE_Z_CHUNK),
                                                    MTL::Size(TILE_X, TILE_Y, 1));
}

// wave_step_block3d: one thread per cell in 32 x BLOCK3D_Y x BLOCK3D_Z threadgroups (Dispatch3D uses 32 x 32 x 1)
void MetalEngine::DispatchBlocks3D(Kernel* kernel, size_t x, size_t y, size_t z) {
    MTL::ComputePipelineState* pso = static_cast<MetalKernel*>(kernel)->Get();
    m_compute_command_encoder->setComputePipelineState(pso);
    m_compute_command_encoder->dispatchThreads(MTL::Size(x, y, z), MTL::Size(32, BLOCK3D_Y, BLOCK3D_Z));
}

void MetalEngine::Dispatch1D(Kernel* kernel, size_t count) {
    MTL::ComputePipelineState* pso = static_cast<MetalKernel*>(kernel)->Get();
    m_compute_command_encoder->setComputePipelineState(pso);
    m_compute_command_encoder->dispatchThreads(MTL::Size(count, 1, 1), MTL::Size(pso->maxTotalThreadsPerThreadgroup(), 1, 1));
}

void MetalEngine::Dispatch3D(MTL::ComputePipelineState* pso, MTL::Size grid) {
    NS::UInteger w = pso->threadExecutionWidth(); // 32 on Apple GPUs
    NS::UInteger h = pso->maxTotalThreadsPerThreadgroup() / w;

    m_compute_command_encoder->setComputePipelineState(pso);
    m_compute_command_encoder->dispatchThreads(grid, MTL::Size(w, h, 1)); // x is contiguous in memory
}

// RAM macOS can hand out without swapping: free + inactive + purgeable + speculative pages.
// Conservative: the memory compressor can usually free a bit more.
static size_t AvailableHostBytes() {
    vm_size_t page = 0;
    host_page_size(mach_host_self(), &page);

    vm_statistics64_data_t vm{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&vm, &count) != KERN_SUCCESS) {
        return 0;
    }
    return (size_t)(vm.free_count + vm.inactive_count + vm.purgeable_count + vm.speculative_count) * page;
}

FitReport MetalEngine::CheckFit(size_t bytes_per_buffer, size_t total_bytes) const {
    FitReport r;
    r.fits_fast      = total_bytes <= m_device->recommendedMaxWorkingSetSize();
    r.host_needed    = total_bytes;
    r.host_available = AvailableHostBytes();

    if (bytes_per_buffer > m_device->maxBufferLength()) {
        r.reason = "a buffer exceeds maxBufferLength (newBuffer would fail)";
    } else if (!r.fits_fast && total_bytes + kHostHeadroom > NS::ProcessInfo::processInfo()->physicalMemory()) {
        // Past the working set macOS pages GPU memory: that is the out-of-core regime the ooc sweep measures.
        // Past physical RAM it would also swap to SSD, which measures the disk, not the memory system.
        r.reason = "exceeds physical RAM (macOS would swap to SSD)";
    } else {
        r.safe = true;
        if (!r.fits_fast) {
            log("note: {:.2f} GB exceeds the GPU's recommended working set ({:.2f} GB): out-of-core, macOS pages GPU memory",
                total_bytes / 1e9, m_device->recommendedMaxWorkingSetSize() / 1e9);
        }
        if (r.host_needed + kHostHeadroom > r.host_available) {
            // Not a reason to skip: macOS reclaims cached files and compresses memory on demand.
            // Close other apps for clean timings, and watch for swapping (below).
            log("note: only {:.1f} GB looks free right now. MacOS will reclaim caches, but close other apps",
                r.host_available / 1e9);
        }
    }
    return r;
}



