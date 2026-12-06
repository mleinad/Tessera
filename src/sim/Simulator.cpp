#include <cmath>
#include <cstring>
#include <vector>
#include <algorithm>
#include <cassert>
#include <chrono>

#include "Simulator.hpp"
#include "common/Benchmark.hpp"
#include "common/Engine.hpp"

#include "common/NRRDLoader.hpp"

// sin(pi * i / (n+1)) for i = 0..n+1; zero exactly on the ghost layer
static std::vector<double> SineTable(u32 n) {
    std::vector<double> t(n + 2);
    for (u32 i = 0; i < n + 2; ++i) {
        t[i] = std::sin(M_PI * i / (n + 1));
    }
    t[0]     = 0.0;
    t[n + 1] = 0.0;
    return t;
}

const char* Simulator::KernelFunction(KernelVariant variant) {
    switch (variant) {
        case KernelVariant::Naive:          return "wave_step";
        case KernelVariant::Tiled25D:       return "wave_step_tiled25d";
        case KernelVariant::Obstacles:      return "wave_step_obstacles";
        case KernelVariant::Block3D:        return "wave_step_block3d";
        case KernelVariant::Tiled25DZChunk: return "wave_step_tiled25d_zchunk";
    }
    return "wave_step";
}

const char* Simulator::VariantName(KernelVariant variant) {
    switch (variant) {
        case KernelVariant::Naive:          return "naive";
        case KernelVariant::Tiled25D:       return "tiled25d";
        case KernelVariant::Obstacles:      return "obstacles";
        case KernelVariant::Block3D:        return "block3d";
        case KernelVariant::Tiled25DZChunk: return "tiled25d_zchunk";
    }
    return "naive";
}

Simulator::Simulator(u32 n, float courant, KernelVariant variant) : m_variant(variant) {
    Engine* engine = Engine::GetInstance();

    m_params.nx = m_params.ny = m_params.nz = n;
    m_params.sy                             = n + 2;
    m_params.sz                             = (u64)(n + 2) * (n + 2);
    m_params.C                              = courant * courant;

    m_kernel = engine->GetKernel(KernelFunction(variant));
    m_curr   = engine->CreateBuffer(FieldBytes(n));
    m_prev   = engine->CreateBuffer(FieldBytes(n));

    if (variant == KernelVariant::Obstacles) {
        m_mask = engine->CreateBuffer(MaskBytes(n));
        std::memset(m_mask->As<u8>(), 0, MaskBytes(n)); // all air until LoadMask
    }
}

void Simulator::InitStandingWave() {
    const auto tx = SineTable(m_params.nx), ty = SineTable(m_params.ny), tz = SineTable(m_params.nz);

    // Exact phase advance per leapfrog step: sin^2(theta/2) = C * sum sin^2(pi / (2(n+1)))
    auto h = [](u32 n) {
        double s = std::sin(M_PI / (2.0 * (n + 1)));
        return s * s;
    };
    const double arg = m_params.C * (h(m_params.nx) + h(m_params.ny) + h(m_params.nz));
    assert(arg <= 1.0 && "unstable: reduce the Courant number");
    m_theta      = 2.0 * std::asin(std::sqrt(arg));
    m_steps_done = 0;

    float* cur  = m_curr->As<float>();
    float* prev = m_prev->As<float>();
    std::memset(cur, 0, m_curr->Size()); // ghost layer must be exactly zero
    std::memset(prev, 0, m_prev->Size());

    const double c = std::cos(m_theta); // u at t = -dt is S * cos(theta)
    for (u32 z = 1; z <= m_params.nz; ++z) {
        for (u32 y = 1; y <= m_params.ny; ++y) {
            const double tyz = ty[y] * tz[z];
            for (u32 x = 1; x <= m_params.nx; ++x) {
                const u64    i = wave_idx(x, y, z, m_params.sy, m_params.sz);
                const double s = tx[x] * tyz;
                cur[i]         = (float)s;       // t = 0
                prev[i]        = (float)(s * c); // t = -dt
            }
        }
    }
}

void Simulator::InitPulse(float sigma_cells, double cx, double cy, double cz) {
    float* cur  = m_curr->As<float>();
    float* prev = m_prev->As<float>();

    std::memset(cur, 0, m_curr->Size()); // ghost layer must be exactly zero
    std::memset(prev, 0, m_prev->Size());

    // Solid cells stay at zero: a pulse starting inside an object would be wiped on the first step
    const u8* mask = m_mask ? m_mask->As<u8>() : nullptr;

    const double k = 1.0 / (2.0 * sigma_cells * sigma_cells);
    for (u32 z = 1; z <= m_params.nz; ++z) {
        for (u32 y = 1; y <= m_params.ny; ++y) {
            for (u32 x = 1; x <= m_params.nx; ++x) {
                const u64 i = wave_idx(x, y, z, m_params.sy, m_params.sz);
                if (mask && mask[i]) {
                    continue; // inside an object: leave at 0
                }
                const double r2 = (x - cx) * (x - cx) + (y - cy) * (y - cy) + (z - cz) * (z - cz);
                cur[i] = prev[i] = (float)std::exp(-r2 * k); // equal values: starts at rest
            }
        }
    }
    m_steps_done = 0;
}

void Simulator::InitPulse(float sigma_cells) {
    // Centre of the box (interior cells run from 1 to n)
    InitPulse(sigma_cells, (m_params.nx + 1) * 0.5, (m_params.ny + 1) * 0.5, (m_params.nz + 1) * 0.5);
}

RunTiming Simulator::Run(u32 steps, u32 batch) {
    RunTiming  timing;
    const auto start = std::chrono::steady_clock::now();

    for (u32 done = 0; done < steps; done += batch) {
        timing.gpu_s += EncodeAndSubmit(std::min(batch, steps - done));
    }

    timing.wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return timing;
}

double Simulator::MaxErrorVsExact() {
    const auto   tx = SineTable(m_params.nx), ty = SineTable(m_params.ny), tz = SineTable(m_params.nz);
    const double amp = std::cos(m_theta * (double)m_steps_done); // exact amplitude now
    const float* u   = m_curr->As<float>();                      // newest field after the swaps

    double max_err = 0.0;
    for (u32 z = 1; z <= m_params.nz; ++z) {
        for (u32 y = 1; y <= m_params.ny; ++y) {
            const double tyz = ty[y] * tz[z];
            for (u32 x = 1; x <= m_params.nx; ++x) {
                const u64    i     = wave_idx(x, y, z, m_params.sy, m_params.sz);
                const double exact = amp * tx[x] * tyz;
                max_err            = std::max(max_err, std::abs((double)u[i] - exact));
            }
        }
    }
    return max_err;
}

double Simulator::EncodeAndSubmit(u32 steps) {
    if (m_stepper) {
        double gpu_s = 0.0;
        for (u32 done = 0; done < steps;) {
            const u32 s = std::min(m_stepper_max_steps, steps - done); // the last call takes the remainder
            gpu_s += m_stepper(*m_curr, *m_prev, s);
            std::swap(m_curr, m_prev);
            done += s;
        }
        m_steps_done += steps;
        return gpu_s;
    }

    Engine* engine = Engine::GetInstance();
    engine->Begin();
    engine->SetBytes(&m_params, sizeof(m_params), BIND_PARAMS);

    if (m_mask) {
        engine->SetBuffer(m_mask.get(), BIND_MASK); // constant for the whole batch
    }

    for (u32 s = 0; s < steps; ++s) {
        engine->SetBuffer(m_curr.get(), BIND_U_CURR);
        engine->SetBuffer(m_prev.get(), BIND_U_PREV);
        Dispatch(engine);
        std::swap(m_curr, m_prev);
    }
    m_steps_done += steps;
    return engine->Submit();
}

void Simulator::Dispatch(Engine* engine) const {
    if (m_variant == KernelVariant::Tiled25D) {
        engine->DispatchColumns(m_kernel, m_params.nx, m_params.ny); // one threadgroup per x/y tile, marches z
    } else if (m_variant == KernelVariant::Tiled25DZChunk) {
        engine->DispatchColumnChunks(m_kernel, m_params.nx, m_params.ny, m_params.nz); // per x/y tile and z chunk
    } else if (m_variant == KernelVariant::Block3D) {
        engine->DispatchBlocks3D(m_kernel, m_params.nx, m_params.ny, m_params.nz); // one thread per cell, 3D blocks
    } else {
        engine->Dispatch3D(m_kernel, m_params.nx, m_params.ny, m_params.nz); // one thread per cell
    }
}

bool Simulator::LoadMask(const char* path) {
    if (!m_mask) {
        std::printf("LoadMask: this simulator runs the %s kernel; construct it with KernelVariant::Obstacles\n",
                    KernelName());
        return false;
    }
    const size_t side  = (size_t)m_params.nx + 2; // ghost layer included
    const size_t cells = side * side * side;
    u8*          mask  = m_mask->As<u8>();

    if (loader::LoadNrrdU8(path, side, mask) == false) {
        return false;
    }

    // Sanity check: how much of the grid is solid
    size_t solid = 0;
    for (size_t i = 0; i < cells; ++i) {
        solid += (mask[i] != 0);
    }
    std::printf("mask: %zu solid cells (%.1f%% of the grid)\n", solid, 100.0 * solid / cells);

    return true;
}

bool Simulator::DumpSliceZ(u32 z, const char* path) {
    const u32    w = m_params.nx + 2, h = m_params.ny + 2; // include the ghost layer
    const float* plane = m_curr->As<float>() + (u64)z * m_params.sz;

    FILE* f = std::fopen(path, "wb");
    if (!f) {
        return false;
    }
    const u64 step = m_steps_done;
    std::fwrite(&w, sizeof(w), 1, f); // 16-byte header: w, h, step
    std::fwrite(&h, sizeof(h), 1, f);
    std::fwrite(&step, sizeof(step), 1, f);
    std::fwrite(plane, sizeof(float), (size_t)w * h, f);
    std::fclose(f);
    return true;
}

bool Simulator::DumpVolume(const char* path, u32 stride) {
    const u32 W = m_params.nx + 2, H = m_params.ny + 2, D = m_params.nz + 2; // with ghost layer
    const u32 w = (W + stride - 1) / stride;
    const u32 h = (H + stride - 1) / stride;
    const u32 d = (D + stride - 1) / stride;

    const float*       u = m_curr->As<float>();
    std::vector<float> out((size_t)w * h * d);
    size_t             o = 0;
    for (u32 z = 0; z < D; z += stride) {
        for (u32 y = 0; y < H; y += stride) {
            for (u32 x = 0; x < W; x += stride) {
                out[o++] = u[wave_idx(x, y, z, m_params.sy, m_params.sz)];
            }
        }
    }

    FILE* f = std::fopen(path, "wb");
    if (!f) {
        return false;
    }
    const u64 step = m_steps_done;

    std::fwrite(&w, sizeof(u32), 1, f); // 24-byte header: w, h, d, stride, step
    std::fwrite(&h, sizeof(u32), 1, f);
    std::fwrite(&d, sizeof(u32), 1, f);
    std::fwrite(&stride, sizeof(u32), 1, f);
    std::fwrite(&step, sizeof(u64), 1, f);
    std::fwrite(out.data(), sizeof(float), out.size(), f); // x fastest, as VTK expects
    std::fclose(f);
    return true;
}
