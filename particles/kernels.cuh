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

// Step 6: tiled version of collideAll using shared memory and __syncthreads()
__global__ void collideAllTiled(const float2* pos, const float2* vel,
                                float2* velOut, int n, float dt) {
    extern __shared__ float2 tile[];
    float2* sPos = tile;
    float2* sVel = tile + blockDim.x;

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float2 pi = i < n ? pos[i] : make_float2(0.0f, 0.0f);
    float2 vi = i < n ? vel[i] : make_float2(0.0f, 0.0f);
    float2 acc = make_float2(0.0f, 0.0f);

    for (int base = 0; base < n; base += blockDim.x) {
        int j = base + threadIdx.x;
        sPos[threadIdx.x] = j < n ? pos[j] : make_float2(0.0f, 0.0f);
        sVel[threadIdx.x] = j < n ? vel[j] : make_float2(0.0f, 0.0f);
        __syncthreads();

        if (i < n) {
            int count = min(blockDim.x, n - base);
            for (int k = 0; k < count; k++) {
                if (base + k == i) continue;
                float2 a = contact(pi, vi, sPos[k], sVel[k]);
                acc.x += a.x;
                acc.y += a.y;
            }
        }
        __syncthreads();
    }

    if (i < n)
        velOut[i] = make_float2(vi.x + acc.x * dt, vi.y + acc.y * dt);
}

constexpr float VIEW_RANGE    = 0.05f;
constexpr float PROTECT_RANGE = 0.015f;
constexpr float MAX_SPEED     = 0.65f;
constexpr float MIN_SPEED     = 0.15f;
constexpr float SEP_WEIGHT    = 60.0f;
constexpr float ALI_WEIGHT    = 5.0f;
constexpr float COH_WEIGHT    = 3.5f;

constexpr int   GRID  = (int)(2.0f / VIEW_RANGE) - 1; // cells >= VIEW_RANGE wide
constexpr float CELL  = 2.0f / GRID;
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

void buildGrid(float2* pos, float2* vel, int* cell, int* start, int* end, int n,
               int blockSize = 256) {
    hashParticles<<<(n + blockSize - 1) / blockSize, blockSize>>>(pos, cell, n);

    // reorder positions and velocities together
    thrust::sort_by_key(thrust::device, cell, cell + n,
        thrust::make_zip_iterator(thrust::make_tuple(pos, vel)));

    // for every cell: first index, and one past the last index
    thrust::counting_iterator<int> first(0);
    thrust::lower_bound(thrust::device, cell, cell + n, first, first + CELLS, start);
    thrust::upper_bound(thrust::device, cell, cell + n, first, first + CELLS, end);
}

__device__ float4 boidColor(float speed, int count) {
    float sNorm = fminf(fmaxf((speed - MIN_SPEED) / (MAX_SPEED - MIN_SPEED), 0.0f), 1.0f);
    float dNorm = fminf((float)count / 24.0f, 1.0f);
    float t = fminf(fmaxf(0.40f * sNorm + 0.60f * dNorm, 0.0f), 1.0f);

    // Deep electric blue -> glowing cyan -> warm soft gold
    float r, g, b;
    if (t < 0.5f) {
        float u = t * 2.0f;
        r = 0.08f + (0.15f - 0.08f) * u;
        g = 0.36f + (0.85f - 0.36f) * u;
        b = 0.92f + (1.00f - 0.92f) * u;
    } else {
        float u = (t - 0.5f) * 2.0f;
        r = 0.15f + (1.00f - 0.15f) * u;
        g = 0.85f + (0.84f - 0.85f) * u;
        b = 1.00f + (0.45f - 1.00f) * u;
    }
    return make_float4(r, g, b, 0.55f + 0.30f * t);
}

__global__ void boidsGrid(const float2* pos, const float2* vel, float2* velOut,
                          const int* start, const int* end, int n, float dt,
                          float4* colorOut = nullptr) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    float2 p = pos[i], v = vel[i];
    float2 sep    = make_float2(0.0f, 0.0f);
    float2 posSum = make_float2(0.0f, 0.0f);
    float2 velSum = make_float2(0.0f, 0.0f);
    int count = 0;

    int cx = cellCoord(p.x), cy = cellCoord(p.y);
    for (int y = cy - 1; y <= cy + 1; y++) {
        for (int x = cx - 1; x <= cx + 1; x++) {
            if (x < 0 || y < 0 || x >= GRID || y >= GRID) continue;
            int c = y * GRID + x;
            for (int j = start[c]; j < end[c]; j++) {
                if (j == i) continue;
                float2 pj = pos[j];
                float dx = pj.x - p.x;
                float dy = pj.y - p.y;
                float d2 = dx * dx + dy * dy;

                if (d2 < VIEW_RANGE * VIEW_RANGE && d2 > 1e-12f) {
                    posSum.x += pj.x;
                    posSum.y += pj.y;
                    velSum.x += vel[j].x;
                    velSum.y += vel[j].y;
                    count++;

                    if (d2 < PROTECT_RANGE * PROTECT_RANGE) {
                        float d = sqrtf(d2);
                        float w = (PROTECT_RANGE - d) / d;
                        sep.x -= dx * w;
                        sep.y -= dy * w;
                    }
                }
            }
        }
    }

    float2 dv = make_float2(sep.x * SEP_WEIGHT, sep.y * SEP_WEIGHT);
    if (count > 0) {
        float inv = 1.0f / count;
        float2 avgPos = make_float2(posSum.x * inv, posSum.y * inv);
        float2 avgVel = make_float2(velSum.x * inv, velSum.y * inv);
        dv.x += (avgPos.x - p.x) * COH_WEIGHT + (avgVel.x - v.x) * ALI_WEIGHT;
        dv.y += (avgPos.y - p.y) * COH_WEIGHT + (avgVel.y - v.y) * ALI_WEIGHT;
    }

    v.x += dv.x * dt;
    v.y += dv.y * dt;

    float speed2 = v.x * v.x + v.y * v.y;
    if (speed2 > MAX_SPEED * MAX_SPEED) {
        float s = MAX_SPEED * rsqrtf(speed2);
        v.x *= s;
        v.y *= s;
    } else if (speed2 > 1e-12f && speed2 < MIN_SPEED * MIN_SPEED) {
        float s = MIN_SPEED * rsqrtf(speed2);
        v.x *= s;
        v.y *= s;
    }

    velOut[i] = v;
    if (colorOut != nullptr)
        colorOut[i] = boidColor(sqrtf(v.x * v.x + v.y * v.y), count);
}

__global__ void integrateBoids(float2* pos, float2* vel, int n, float dt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    float2 p = pos[i], v = vel[i];
    p.x += v.x * dt;
    p.y += v.y * dt;

    const float L = 1.0f - RADIUS;
    if (p.x < -L) { p.x = -L; v.x =  fabsf(v.x); }
    if (p.x >  L) { p.x =  L; v.x = -fabsf(v.x); }
    if (p.y < -L) { p.y = -L; v.y =  fabsf(v.y); }
    if (p.y >  L) { p.y =  L; v.y = -fabsf(v.y); }

    pos[i] = p;
    vel[i] = v;
}
