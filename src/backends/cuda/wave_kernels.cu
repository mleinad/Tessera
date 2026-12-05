#include "common/WaveCommon.h"
#include "CudaKernels.hpp"

// Parameter order must match the bind indices: BIND_U_CURR (0), BIND_U_PREV (1), BIND_PARAMS (2)
__global__ void wave_step(const float *__restrict__ u,
                          float *__restrict__ u_prev,
                          WaveParams p)
{
    const u32 x = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 y = blockIdx.y * blockDim.y + threadIdx.y;
    const u32 z = blockIdx.z;
    if (x >= p.nx || y >= p.ny || z >= p.nz)
        return;
    u64 i = wave_idx(x + 1, y + 1, z + 1, p.sy, p.sz); // +1 skips the ghost layer
    wave_update(u, u_prev, i, p.sy, p.sz, p.C);
}

// Same as wave_step, with rigid obstacles from a per-cell solid mask (see wave_update_obstacles)
// Parameter order must match: BIND_U_CURR (0), BIND_U_PREV (1), BIND_PARAMS (2), BIND_MASK (3)
__global__ void wave_step_obstacles(const float *__restrict__ u,
                                    float *__restrict__ u_prev,
                                    WaveParams p,
                                    const u8 *__restrict__ solid)
{
    const u32 x = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 y = blockIdx.y * blockDim.y + threadIdx.y;
    const u32 z = blockIdx.z;
    if (x >= p.nx || y >= p.ny || z >= p.nz)
        return;
    u64 i = wave_idx(x + 1, y + 1, z + 1, p.sy, p.sz); // +1 skips the ghost layer
    wave_update_obstacles(u, u_prev, solid, i, p.sy, p.sz, p.C);
}

// Micikevicius-style single pass (same design as wave_step_tiled25d in kernel.metal):
// a TILE_X x TILE_Y block holds the current z-slice plus a 1-cell x/y halo in shared memory and
// marches along z, keeping the z-1 / z+1 neighbours in registers. Launch with DispatchColumns.
__global__ void wave_step_tiled25d(const float *__restrict__ u,
                                float *__restrict__ u_prev,
                                WaveParams p)
{
    __shared__ float tile[TILE_Y + 2][TILE_X + 2];

    const u32  tx     = threadIdx.x, ty = threadIdx.y;
    const u32  x      = blockIdx.x * TILE_X + tx + 1; // +1 skips the ghost layer
    const u32  y      = blockIdx.y * TILE_Y + ty + 1;
    const bool active = (x <= p.nx) && (y <= p.ny);

    u64   i       = wave_idx(x, y, 1, p.sy, p.sz);
    float below   = active ? u[i - p.sz] : 0.0f;
    float current = active ? u[i] : 0.0f;

    for (u32 z = 1; z <= p.nz; ++z, i += p.sz)
    {
        const float above = active ? u[i + p.sz] : 0.0f;

        tile[ty + 1][tx + 1] = current;
        if (active)
        {
            if (tx == 0)                       tile[ty + 1][0]      = u[i - 1];
            if (tx == TILE_X - 1 || x == p.nx) tile[ty + 1][tx + 2] = u[i + 1];
            if (ty == 0)                       tile[0][tx + 1]      = u[i - p.sy];
            if (ty == TILE_Y - 1 || y == p.ny) tile[ty + 2][tx + 1] = u[i + p.sy];
        }
        __syncthreads(); // every thread reaches both barriers: inactive threads don't return early

        if (active)
        {
            u_prev[i] = wave_update_values(current, tile[ty + 1][tx], tile[ty + 1][tx + 2],
                                           tile[ty][tx + 1], tile[ty + 2][tx + 1],
                                           below, above, u_prev[i], p.C);
        }
        __syncthreads(); // the next slice overwrites the tile

        below   = current;
        current = above;
    }
}

// block3d: wave_step with 3D blocks (DispatchBlocks3D). Identical arithmetic; only z comes from the
// block shape, so threads of one block cover BLOCK3D_Z planes and share z-neighbours through L1.
__global__ void wave_step_block3d(const float *__restrict__ u,
                             float *__restrict__ u_prev,
                             WaveParams p)
{
    const u32 x = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 y = blockIdx.y * blockDim.y + threadIdx.y;
    const u32 z = blockIdx.z * blockDim.z + threadIdx.z;
    if (x >= p.nx || y >= p.ny || z >= p.nz)
        return;
    u64 i = wave_idx(x + 1, y + 1, z + 1, p.sy, p.sz); // +1 skips the ghost layer
    wave_update(u, u_prev, i, p.sy, p.sz, p.C);
}

// tiled25d_zchunk: wave_step_tiled25d marching only planes [z0, z1] of its chunk (DispatchColumnChunks).
// Same arithmetic per cell as wave_step_tiled25d; the prologue loads the plane below the chunk,
// so each chunk reads its 2 boundary planes again.
__global__ void wave_step_tiled25d_zchunk(const float *__restrict__ u,
                                        float *__restrict__ u_prev,
                                        WaveParams p)
{
    __shared__ float tile[TILE_Y + 2][TILE_X + 2];

    const u32  tx     = threadIdx.x, ty = threadIdx.y;
    const u32  x      = blockIdx.x * TILE_X + tx + 1; // +1 skips the ghost layer
    const u32  y      = blockIdx.y * TILE_Y + ty + 1;
    const bool active = (x <= p.nx) && (y <= p.ny);
    const u32  z0     = blockIdx.z * TILE_Z_CHUNK + 1;
    const u32  z1     = min(z0 + TILE_Z_CHUNK - 1, p.nz);

    u64   i       = wave_idx(x, y, z0, p.sy, p.sz);
    float below   = active ? u[i - p.sz] : 0.0f;
    float current = active ? u[i] : 0.0f;

    for (u32 z = z0; z <= z1; ++z, i += p.sz)
    {
        const float above = active ? u[i + p.sz] : 0.0f;

        tile[ty + 1][tx + 1] = current;
        if (active)
        {
            if (tx == 0)                       tile[ty + 1][0]      = u[i - 1];
            if (tx == TILE_X - 1 || x == p.nx) tile[ty + 1][tx + 2] = u[i + 1];
            if (ty == 0)                       tile[0][tx + 1]      = u[i - p.sy];
            if (ty == TILE_Y - 1 || y == p.ny) tile[ty + 2][tx + 1] = u[i + p.sy];
        }
        __syncthreads();

        if (active)
        {
            u_prev[i] = wave_update_values(current, tile[ty + 1][tx], tile[ty + 1][tx + 2],
                                           tile[ty][tx + 1], tile[ty + 2][tx + 1],
                                           below, above, u_prev[i], p.C);
        }
        __syncthreads();

        below   = current;
        current = above;
    }
}

// Achievable DRAM bandwidth with pure streaming copy, 16 B per thread (as copy_stream in kernel.metal)
__global__ void copy_stream(const float4 *__restrict__ src, float4 *__restrict__ dst, size_t count)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        dst[i] = src[i];
}

// Same DRAM mix as the stencil (read u, read u_prev, write u_prev in place), no neighbours
__global__ void update_stream(const float4 *__restrict__ u, float4 *__restrict__ p, size_t count)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
    {
        const float4 a = u[i], b = p[i];
        p[i] = make_float4(2.0f * a.x - b.x, 2.0f * a.y - b.y, 2.0f * a.z - b.z, 2.0f * a.w - b.w);
    }
}

const void *FindCudaKernel(const std::string &name)
{
    if (name == "copy_stream")
        return (const void *)copy_stream;
    if (name == "update_stream")
        return (const void *)update_stream;
    if (name == "wave_step")
        return (const void *)wave_step;
    if (name == "wave_step_obstacles")
        return (const void *)wave_step_obstacles;
    if (name == "wave_step_tiled25d")
        return (const void *)wave_step_tiled25d;
    if (name == "wave_step_block3d")
        return (const void *)wave_step_block3d;
    if (name == "wave_step_tiled25d_zchunk")
        return (const void *)wave_step_tiled25d_zchunk;
    return nullptr;
}
