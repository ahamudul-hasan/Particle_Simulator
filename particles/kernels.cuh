#pragma once
#include <cuda_runtime.h>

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
