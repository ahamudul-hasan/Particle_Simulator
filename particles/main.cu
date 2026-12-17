#include <cstdio>
#include <vector>
#include <cuda_runtime.h>

__global__ void integrate(float2* pos, float2* vel, int n, float dt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;              // the last block may have spare threads
    vel[i].y -= 1.0f * dt;           // gravity
    pos[i].x += vel[i].x * dt;
    pos[i].y += vel[i].y * dt;
}

int main() {
    const int n = 1000;
    const size_t bytes = n * sizeof(float2);
    std::vector<float2> pos(n, make_float2(0.0f, 0.0f));
    std::vector<float2> vel(n, make_float2(0.5f, 0.0f));

    float2 *dPos, *dVel;
    cudaMalloc(&dPos, bytes);
    cudaMalloc(&dVel, bytes);
    cudaMemcpy(dPos, pos.data(), bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dVel, vel.data(), bytes, cudaMemcpyHostToDevice);

    for (int step = 0; step < 60; step++)
        integrate<<<(n + 255) / 256, 256>>>(dPos, dVel, n, 1.0f / 60);

    cudaMemcpy(pos.data(), dPos, bytes, cudaMemcpyDeviceToHost);
    printf("%s\n", cudaGetErrorString(cudaGetLastError()));
    printf("x=%.3f y=%.3f\n", pos[0].x, pos[0].y);

    cudaFree(dPos);
    cudaFree(dVel);
}
