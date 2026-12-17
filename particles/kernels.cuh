#pragma once
#include <cuda_runtime.h>
#include <thrust/execution_policy.h>
#include <thrust/sort.h>
#include <thrust/binary_search.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/tuple.h>

constexpr float RADIUS  = 0.005f;
constexpr float GRAVITY = 1.0f;

__global__ void integrate(float2* pos, float2* vel, int n, float dt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    float2 p = pos[i], v = vel[i];
    v.y -= GRAVITY * dt;
    p.x += v.x * dt;
    p.y += v.y * dt;

    // bounce off the four walls, losing some energy
    const float L = 1.0f - RADIUS;
    if (p.x < -L) { p.x = -L; v.x *= -0.8f; }
    if (p.x >  L) { p.x =  L; v.x *= -0.8f; }
    if (p.y < -L) { p.y = -L; v.y *= -0.8f; }
    if (p.y >  L) { p.y =  L; v.y *= -0.8f; }

    pos[i] = p;
    vel[i] = v;
}

constexpr float STIFFNESS = 20000.0f;
constexpr float DAMPING   = 40.0f;
constexpr int   SUBSTEPS  = 8;

// acceleration on particle a caused by particle b
__device__ float2 contact(float2 pa, float2 va, float2 pb, float2 vb) {
    float dx = pb.x - pa.x, dy = pb.y - pa.y;
    float d2 = dx * dx + dy * dy;
    float minDist = 2.0f * RADIUS;
    if (d2 >= minDist * minDist || d2 < 1e-12f) return make_float2(0.0f, 0.0f);

    float d = sqrtf(d2);
    float nx = dx / d, ny = dy / d;
    float closing = (vb.x - va.x) * nx + (vb.y - va.y) * ny;
    float a = -STIFFNESS * (minDist - d) + DAMPING * closing;
    return make_float2(a * nx, a * ny);
}

__global__ void collideAll(const float2* pos, const float2* vel,
                           float2* velOut, int n, float dt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    float2 acc = make_float2(0.0f, 0.0f);
    for (int j = 0; j < n; j++) {
        if (j == i) continue;
        float2 a = contact(pos[i], vel[i], pos[j], vel[j]);
        acc.x += a.x;
        acc.y += a.y;
    }
    velOut[i] = make_float2(vel[i].x + acc.x * dt, vel[i].y + acc.y * dt);
}

constexpr int   GRID  = (int)(1.0f / RADIUS);   // cells per side
constexpr float CELL  = 2.0f / GRID;            // about one particle diameter
constexpr int   CELLS = GRID * GRID;

__device__ int cellCoord(float v) {
    int c = (int)((v + 1.0f) / CELL);
    return c < 0 ? 0 : (c >= GRID ? GRID - 1 : c);
}

__global__ void hashParticles(const float2* pos, int* cell, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    cell[i] = cellCoord(pos[i].y) * GRID + cellCoord(pos[i].x);
}

__global__ void collideGrid(const float2* pos, const float2* vel, float2* velOut,
                            const int* start, const int* end, int n, float dt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    float2 p = pos[i], v = vel[i];
    float2 acc = make_float2(0.0f, 0.0f);
    int cx = cellCoord(p.x), cy = cellCoord(p.y);

    for (int y = cy - 1; y <= cy + 1; y++) {
        for (int x = cx - 1; x <= cx + 1; x++) {
            if (x < 0 || y < 0 || x >= GRID || y >= GRID) continue;
            int c = y * GRID + x;
            for (int j = start[c]; j < end[c]; j++) {
                if (j == i) continue;
                float2 a = contact(p, v, pos[j], vel[j]);
                acc.x += a.x;
                acc.y += a.y;
            }
        }
    }
    velOut[i] = make_float2(v.x + acc.x * dt, v.y + acc.y * dt);
}

void buildGrid(float2* pos, float2* vel, int* cell, int* start, int* end, int n) {
    hashParticles<<<(n + 255) / 256, 256>>>(pos, cell, n);

    // reorder positions and velocities together
    thrust::sort_by_key(thrust::device, cell, cell + n,
        thrust::make_zip_iterator(thrust::make_tuple(pos, vel)));

    // for every cell: first index, and one past the last index
    thrust::counting_iterator<int> first(0);
    thrust::lower_bound(thrust::device, cell, cell + n, first, first + CELLS, start);
    thrust::upper_bound(thrust::device, cell, cell + n, first, first + CELLS, end);
}
