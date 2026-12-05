#ifndef Engine_hpp
#define Engine_hpp

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

// Backend-neutral interface. The simulator only talks to these types;
// each backend (backends/metal, backends/cuda) provides the implementation.

// Opaque handle to a compiled kernel (Metal: pipeline state, CUDA: kernel function).
class Kernel {
public:
    virtual ~Kernel() = default;
};

class Buffer {
public:
    virtual ~Buffer() = default;

    virtual size_t Size() const = 0;
    virtual void*  Contents()   = 0; // host-visible pointer (shared / managed memory)

    template <class T> T* As() {
        return static_cast<T*>(Contents());
    }
};

// Result of Engine::CheckFit: can a working set run without crashing, and will it stay in fast memory?
struct FitReport {
    bool        safe           = false; // allocating and running should not exhaust memory (no crash / OOM kill)
    bool        fits_fast      = false; // whole working set stays in fast GPU memory (no paging / migration)
    size_t      host_needed    = 0;     // estimated peak host RAM for this run
    size_t      host_available = 0;     // host RAM available right now
    const char* reason         = "";    // why it is not safe (empty when safe)
};

struct EngineInfo {
    std::string backend;        // "metal" | "cuda"
    std::string device;
    std::string memory_model;   // "unified" | "discrete"
    std::string buffer_mode;    // "shared" | "managed" | "device"
    std::string driver;         // versions, "" if not applicable
    double      peak_gbs  = 0;  // theoretical memory bandwidth, 0 if unknown
    double      memory_gb = 0;  // GPU-usable memory in decimal GB
};

class Engine {
public:
    virtual ~Engine() = default;

    static Engine* GetInstance(); // defined by the active backend
    
    virtual EngineInfo Info() const = 0;
    
    virtual bool Initialize() = 0;

    virtual std::unique_ptr<Buffer> CreateBuffer(size_t bytes) = 0;
    virtual Kernel*                 GetKernel(const std::string& name) = 0;

    // One batch of work: Begin, then any number of Set*/Dispatch3D, then Submit.
    virtual bool   Begin() = 0;
    virtual void   SetBuffer(Buffer* buffer, uint32_t index) = 0;
    virtual void   SetBytes(const void* data, size_t bytes, uint32_t index) = 0;
    virtual void   Dispatch3D(Kernel* kernel, size_t x, size_t y, size_t z) = 0;
    
    virtual void DispatchColumns(Kernel* kernel, size_t x, size_t y) = 0;

    // DispatchColumns with z split into chunks of TILE_Z_CHUNK planes: one TILE_X x TILE_Y block
    // per (x/y tile, z chunk). For wave_step_tiled25d_zchunk.
    virtual void DispatchColumnChunks(Kernel* kernel, size_t x, size_t y, size_t z) = 0;

    // One thread per cell like Dispatch3D, but in 32 x BLOCK3D_Y x BLOCK3D_Z blocks. For wave_step_block3d.
    virtual void DispatchBlocks3D(Kernel* kernel, size_t x, size_t y, size_t z) = 0;

    // One thread per element of a flat array (count threads, no 2D/3D shape)
    virtual void Dispatch1D(Kernel* kernel, size_t count) = 0;
    
    virtual double Submit() = 0; // waits for completion, returns GPU seconds

    // Check before allocating. bytes_per_buffer: the largest single buffer; total_bytes: all buffers together.
    virtual FitReport CheckFit(size_t bytes_per_buffer, size_t total_bytes) const = 0;

    bool CanFit(size_t bytes_per_buffer, size_t total_bytes) const {
        return CheckFit(bytes_per_buffer, total_bytes).safe;
    }

protected:
    // Host RAM always left free for the OS, the driver and other programs
    static constexpr size_t kHostHeadroom = size_t(1) << 30; // 1 GiB
    
    EngineInfo m_info;
};

#endif /* Engine_hpp */
