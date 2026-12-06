#ifndef Wave_Common_hpp
#define Wave_Common_hpp

#if defined(__METAL_VERSION__)
#define WAVE_FN     inline
#define WAVE_GLOBAL device
typedef uint  u32;
typedef ulong u64;
#else
#include <cstdint>
#if defined(__CUDACC__)
#define WAVE_FN __host__ __device__ inline
#else
#define WAVE_FN inline
#endif
#define WAVE_GLOBAL
typedef uint32_t u32;
typedef uint64_t u64;
#endif

#if defined(__METAL_VERSION__)
  typedef uchar u8;
#else
  typedef uint8_t u8;
#endif

// Bind indices: one source of truth for host and kernels
#define BIND_U_CURR 0
#define BIND_U_PREV 1
#define BIND_PARAMS 2
#define BIND_MASK   3

// https://developer.download.nvidia.com/CUDA/CUDA_Zone/papers/gpu_3dfd_rev.pdf
// Kernel tunables, with tuned defaults per platform. Each can be overridden for every compiler at once
// (premake5 gmake --tile-x=N ...; tools/tune.sh sweeps them); the startup banner prints the values compiled in.
//   TILE_X x TILE_Y   tiled25d / tiled25d_zchunk: block (threadgroup) of one thread per x/y column marching z,
//                     and the shared (threadgroup) tile of (TILE_Y+2) x (TILE_X+2) floats. TILE_X a multiple of 32.
//   TILE_Z_CHUNK      tiled25d_zchunk (concurrent streaming, Rawat et al. GPGPU'16): z planes per block. Smaller =
//                     more independent z-marches, but each chunk re-reads 2 boundary planes (2/TILE_Z_CHUNK of u).
//   BLOCK3D_Y/_Z      block3d (Sai et al. 2020): the naive kernel in 32 x Y x Z blocks, so a block spans Z planes
//                     and reads Z+2 planes of u for Z planes of output.
// Tuned with tools/tune.sh at n = 394, 512, 791, 976, 5 reps (CUDA: tools/results/cuda_tune1, Metal: metal_tune,
// 2026-12-06). The best values differ per platform (block3d rank correlation between them: -0.86), so each has
// its own. Both the Metal shader compiler (__METAL_VERSION__) and the macOS host code (TESSERA_BACKEND_METAL)
// must take the Metal branch, or dispatch and kernels disagree.
#if defined(__METAL_VERSION__) || defined(TESSERA_BACKEND_METAL)
// Apple M4 Pro. The block shape barely matters (block3d 210-224 GB/s for every shape): the caches already supply
// the z-neighbours, so z = 1 is best; 32x4x1, 32x8x1 and 32x8x2 tie within 0.2% at every size (224 GB/s at
// n=976, 87% of the 256.6 GB/s ceiling). Badly chosen threadgroup tiles cost up to 2x; z-chunks recover it, best
// at the 32x4 tile with small chunks (metal_chunk2, n=976: c32 223.9, c64 225.7, c128 221.1, c256 190.7 GB/s;
// c32 and c64 tie within 1.2% at every size, c64 leads at the large ones). Tuned, zchunk ties block3d.
#ifndef TILE_X
#define TILE_X 32
#endif
#ifndef TILE_Y
#define TILE_Y 4
#endif
#ifndef TILE_Z_CHUNK
#define TILE_Z_CHUNK 64
#endif
#ifndef BLOCK3D_Y
#define BLOCK3D_Y 4
#endif
#ifndef BLOCK3D_Z
#define BLOCK3D_Z 1
#endif
#else
// RTX 3070 Ti Laptop. The 4 MB L2 can't hold the neighbouring z-planes of a large grid (3.8 MB each at n=976),
// so block3d needs deep z: DRAM reads are 8 + 8/Z B/cell (ncu), and 32x1x16 is best at every size (349.8 GB/s at
// n=976, 97% of the 360.5 GB/s ceiling; old default 32x2x8: 336.4; naive-like z=1: 220). 1024-thread blocks
// lose: one per SM (1536 threads max), 51% occupancy. Tiled: 64-wide tiles win (64x8: tiled25d 289.9,
// zchunk 304.2 GB/s; old 32x16: 271.1 / 276.5); chunk 128 = 256 > 64 > 32.
#ifndef TILE_X
#define TILE_X 64
#endif
#ifndef TILE_Y
#define TILE_Y 8
#endif
#ifndef TILE_Z_CHUNK
#define TILE_Z_CHUNK 128
#endif
#ifndef BLOCK3D_Y
#define BLOCK3D_Y 1
#endif
#ifndef BLOCK3D_Z
#define BLOCK3D_Z 16
#endif
#endif

struct WaveParams {
    // interior size (grid is (n+2)^3 with a zero ghost layer)
    u32 nx;
    u32 ny;
    u32 nz;

    u32   pad_;   // explicit padding so the layout is identical everywhere
    u64   sy, sz; // strides in elements: sy = nx+2, sz = (nx+2)*(ny+2)
    float C;      // (c*dt/dx)^2
};

WAVE_FN u64 wave_idx(u32 x, u32 y, u32 z, u64 sy, u64 sz) {
    return (u64)x + (u64)y * sy + (u64)z * sz;
}

// part of Micikevicius's improvements 
WAVE_FN float wave_update_values(float c, float xm, float xp, float ym, float yp,
                                 float zm, float zp, float prev, float C) {
    float lap = xm + xp + ym + yp + zm + zp - 6.0f * c;
    return 2.0f * c - prev + C * lap;
}

WAVE_FN void wave_update(const WAVE_GLOBAL float* u, WAVE_GLOBAL float* u_prev,
                         u64 i, u64 sy, u64 sz, float C) {
    u_prev[i] = wave_update_values(u[i], u[i - 1], u[i + 1], u[i - sy], u[i + sy],
                                   u[i - sz], u[i + sz], u_prev[i], C);
}


// Rigid (sound-hard) obstacles: a solid neighbour reflects by mirroring the centre value
WAVE_FN float wave_nb(const WAVE_GLOBAL float* u, const WAVE_GLOBAL u8* solid, u64 i, u64 j) {
    return solid[j] ? u[i] : u[j];
}

WAVE_FN void wave_update_obstacles(const WAVE_GLOBAL float* u, WAVE_GLOBAL float* u_prev,
                                   const WAVE_GLOBAL u8* solid, u64 i, u64 sy, u64 sz, float C) {
    if (solid[i]) { u_prev[i] = 0.0f; return; }          // no pressure inside objects
    const float c = u[i];
    float lap = wave_nb(u, solid, i, i - 1)  + wave_nb(u, solid, i, i + 1)
              + wave_nb(u, solid, i, i - sy) + wave_nb(u, solid, i, i + sy)
              + wave_nb(u, solid, i, i - sz) + wave_nb(u, solid, i, i + sz) - 6.0f * c;
    u_prev[i] = 2.0f * c - u_prev[i] + C * lap;
}

#endif
