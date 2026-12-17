#define NOMINMAX
#include <glad/glad.h>        // must come before GLFW and CUDA-GL
#include <GLFW/glfw3.h>
#include <cuda_gl_interop.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <vector>
#include "kernels.cuh"

#define CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
    printf("CUDA error line %d: %s\n", __LINE__, cudaGetErrorString(e)); \
    exit(1); } } while (0)

static void initParticles(std::vector<float2>& pos, std::vector<float2>& vel, int n) {
    int side = (int)ceilf(sqrtf((float)n));
    float gap = 1.8f / side;
    for (int i = 0; i < n; i++) {
        pos[i] = make_float2(-0.9f + (i % side) * gap, -0.9f + (i / side) * gap);
        vel[i] = make_float2((rand() % 100 - 50) / 150.0f,
                             (rand() % 100 - 50) / 150.0f);
    }
}

static int runBenchmark() {
    const int n = 10000;
    const size_t bytes = n * sizeof(float2);
    const float dt = 1.0f / 60.0f;

    std::vector<float2> pos(n), vel(n);
    initParticles(pos, vel, n);

    float2 *dPos, *dVel, *dVelOut;
    int *dCell, *dStart, *dEnd;
    CHECK(cudaMalloc(&dPos, bytes));
    CHECK(cudaMalloc(&dVel, bytes));
    CHECK(cudaMalloc(&dVelOut, bytes));
    CHECK(cudaMalloc(&dCell, n * sizeof(int)));
    CHECK(cudaMalloc(&dStart, CELLS * sizeof(int)));
    CHECK(cudaMalloc(&dEnd, CELLS * sizeof(int)));
    CHECK(cudaMemcpy(dPos, pos.data(), bytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dVel, vel.data(), bytes, cudaMemcpyHostToDevice));

    cudaEvent_t t0, t1;
    CHECK(cudaEventCreate(&t0));
    CHECK(cudaEventCreate(&t1));

    printf("=== Block size benchmark (boids: buildGrid + boidsGrid + integrateBoids, n=%d) ===\n", n);
    const int blockSizes[] = { 64, 128, 256, 512 };
    for (int b : blockSizes) {
        int grid = (n + b - 1) / b;
        // warmup
        for (int w = 0; w < 5; w++) {
            buildGrid(dPos, dVel, dCell, dStart, dEnd, n, b);
            boidsGrid<<<grid, b>>>(dPos, dVel, dVelOut, dStart, dEnd, n, dt);
            integrateBoids<<<grid, b>>>(dPos, dVelOut, n, dt);
        }
        CHECK(cudaDeviceSynchronize());

        const int iters = 100;
        CHECK(cudaEventRecord(t0));
        for (int k = 0; k < iters; k++) {
            buildGrid(dPos, dVel, dCell, dStart, dEnd, n, b);
            boidsGrid<<<grid, b>>>(dPos, dVel, dVelOut, dStart, dEnd, n, dt);
            float2* tmp = dVel; dVel = dVelOut; dVelOut = tmp;
            integrateBoids<<<grid, b>>>(dPos, dVel, n, dt);
        }
        CHECK(cudaEventRecord(t1));
        CHECK(cudaEventSynchronize(t1));
        float ms = 0.0f;
        CHECK(cudaEventElapsedTime(&ms, t0, t1));
        printf("  block=%3d : %.3f ms / step\n", b, ms / iters);
    }

    // Reset state for collision benchmarks
    CHECK(cudaMemcpy(dPos, pos.data(), bytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dVel, vel.data(), bytes, cudaMemcpyHostToDevice));

    printf("\n=== Collision kernel comparison (n=%d, block=256) ===\n", n);
    const int b = 256;
    const int grid = (n + b - 1) / b;
    const int iters = 50;

    // 1. collideAll (naive global memory)
    collideAll<<<grid, b>>>(dPos, dVel, dVelOut, n, dt);
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaEventRecord(t0));
    for (int k = 0; k < iters; k++)
        collideAll<<<grid, b>>>(dPos, dVel, dVelOut, n, dt);
    CHECK(cudaEventRecord(t1));
    CHECK(cudaEventSynchronize(t1));
    float msAll = 0.0f;
    CHECK(cudaEventElapsedTime(&msAll, t0, t1));
    printf("  collideAll      : %.3f ms / call\n", msAll / iters);

    // 2. collideAllTiled (shared memory + __syncthreads())
    size_t smem = 2 * b * sizeof(float2);
    collideAllTiled<<<grid, b, smem>>>(dPos, dVel, dVelOut, n, dt);
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaEventRecord(t0));
    for (int k = 0; k < iters; k++)
        collideAllTiled<<<grid, b, smem>>>(dPos, dVel, dVelOut, n, dt);
    CHECK(cudaEventRecord(t1));
    CHECK(cudaEventSynchronize(t1));
    float msTiled = 0.0f;
    CHECK(cudaEventElapsedTime(&msTiled, t0, t1));
    printf("  collideAllTiled : %.3f ms / call (%.2fx vs collideAll)\n",
           msTiled / iters, msAll / msTiled);

    // 3. buildGrid + collideGrid (uniform spatial grid)
    buildGrid(dPos, dVel, dCell, dStart, dEnd, n, b);
    collideGrid<<<grid, b>>>(dPos, dVel, dVelOut, dStart, dEnd, n, dt);
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaEventRecord(t0));
    for (int k = 0; k < iters; k++) {
        buildGrid(dPos, dVel, dCell, dStart, dEnd, n, b);
        collideGrid<<<grid, b>>>(dPos, dVel, dVelOut, dStart, dEnd, n, dt);
    }
    CHECK(cudaEventRecord(t1));
    CHECK(cudaEventSynchronize(t1));
    float msGrid = 0.0f;
    CHECK(cudaEventElapsedTime(&msGrid, t0, t1));
    printf("  collideGrid     : %.3f ms / call (%.2fx vs collideAll)\n",
           msGrid / iters, msAll / msGrid);

    cudaEventDestroy(t0);
    cudaEventDestroy(t1);
    cudaFree(dPos);
    cudaFree(dVel);
    cudaFree(dVelOut);
    cudaFree(dCell);
    cudaFree(dStart);
    cudaFree(dEnd);
    return 0;
}

int main(int argc, char** argv) {
    if (argc > 1 && strcmp(argv[1], "--bench") == 0)
        return runBenchmark();

    const int n = 4000;
    const int blockSize = 64;   // fastest in Step 6 benchmark on RTX 3060 Ti
    const int gridSize = (n + blockSize - 1) / blockSize;
    const size_t bytes = n * sizeof(float2);

    if (!glfwInit()) return 1;
    GLFWwindow* window = glfwCreateWindow(900, 900, "Particles", nullptr, nullptr);
    if (!window) return 1;
    glfwMakeContextCurrent(window);
    glfwSwapInterval(0);   // vsync off to observe real frame rate
    if (!gladLoadGLLoader((GLADloadproc)glfwGetProcAddress)) return 1;

    std::vector<float2> pos(n), vel(n);
    initParticles(pos, vel, n);

    GLuint vbo;
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, bytes, pos.data(), GL_DYNAMIC_DRAW);

    cudaGraphicsResource* res;
    CHECK(cudaGraphicsGLRegisterBuffer(&res, vbo, cudaGraphicsRegisterFlagsNone));

    GLuint vboColor;
    glGenBuffers(1, &vboColor);
    glBindBuffer(GL_ARRAY_BUFFER, vboColor);
    glBufferData(GL_ARRAY_BUFFER, n * sizeof(float4), nullptr, GL_DYNAMIC_DRAW);

    cudaGraphicsResource* resColor;
    CHECK(cudaGraphicsGLRegisterBuffer(&resColor, vboColor, cudaGraphicsRegisterFlagsWriteDiscard));

    float2* dVel;
    CHECK(cudaMalloc(&dVel, bytes));
    CHECK(cudaMemcpy(dVel, vel.data(), bytes, cudaMemcpyHostToDevice));
    float2* dVelOut;
    CHECK(cudaMalloc(&dVelOut, bytes));
    int *dCell, *dStart, *dEnd;
    CHECK(cudaMalloc(&dCell,  n * sizeof(int)));
    CHECK(cudaMalloc(&dStart, CELLS * sizeof(int)));
    CHECK(cudaMalloc(&dEnd,   CELLS * sizeof(int)));

    cudaEvent_t gpuStart, gpuStop;
    CHECK(cudaEventCreate(&gpuStart));
    CHECK(cudaEventCreate(&gpuStop));

    glEnableClientState(GL_VERTEX_ARRAY);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glVertexPointer(2, GL_FLOAT, 0, nullptr);

    glEnableClientState(GL_COLOR_ARRAY);
    glBindBuffer(GL_ARRAY_BUFFER, vboColor);
    glColorPointer(4, GL_FLOAT, 0, nullptr);

    glClearColor(0.02f, 0.03f, 0.05f, 1.0f);
    glEnable(GL_POINT_SMOOTH);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE);
    glPointSize(4.5f);

    const float SIM_SPEED = 3.0f;   // matches Step 5 pace on a 180 Hz monitor
    double prevTime = glfwGetTime();
    double lastTitleTime = prevTime;
    int frames = 0;
    float gpuMsAccum = 0.0f;

    while (!glfwWindowShouldClose(window)) {
        double frameNow = glfwGetTime();
        float dt = (float)(frameNow - prevTime);
        prevTime = frameNow;
        if (dt > 0.05f) dt = 0.05f;
        dt *= SIM_SPEED;

        float2* dPos;
        float4* dColor;
        size_t size;
        cudaGraphicsResource* resources[2] = { res, resColor };
        CHECK(cudaGraphicsMapResources(2, resources));
        CHECK(cudaGraphicsResourceGetMappedPointer((void**)&dPos, &size, res));
        CHECK(cudaGraphicsResourceGetMappedPointer((void**)&dColor, &size, resColor));

        CHECK(cudaEventRecord(gpuStart));
        buildGrid(dPos, dVel, dCell, dStart, dEnd, n, blockSize);
        boidsGrid<<<gridSize, blockSize>>>(dPos, dVel, dVelOut, dStart, dEnd, n, dt, dColor);
        float2* tmp = dVel; dVel = dVelOut; dVelOut = tmp;   // swap
        integrateBoids<<<gridSize, blockSize>>>(dPos, dVel, n, dt);
        CHECK(cudaEventRecord(gpuStop));
        CHECK(cudaGetLastError());

        CHECK(cudaGraphicsUnmapResources(2, resources));

        float gpuMs = 0.0f;
        CHECK(cudaEventSynchronize(gpuStop));
        CHECK(cudaEventElapsedTime(&gpuMs, gpuStart, gpuStop));
        gpuMsAccum += gpuMs;
        frames++;

        double now = glfwGetTime();
        if (now - lastTitleTime >= 0.5) {
            double fps = frames / (now - lastTitleTime);
            char title[128];
            snprintf(title, sizeof(title), "Particles | %.0f FPS | GPU %.2f ms (block=%d)",
                     fps, gpuMsAccum / frames, blockSize);
            glfwSetWindowTitle(window, title);
            lastTitleTime = now;
            frames = 0;
            gpuMsAccum = 0.0f;
        }

        glClear(GL_COLOR_BUFFER_BIT);
        glDrawArrays(GL_POINTS, 0, n);
        glfwSwapBuffers(window);
        glfwPollEvents();
    }

    cudaEventDestroy(gpuStart);
    cudaEventDestroy(gpuStop);
    cudaGraphicsUnregisterResource(res);
    cudaGraphicsUnregisterResource(resColor);
    cudaFree(dVel);
    cudaFree(dVelOut);
    cudaFree(dCell);
    cudaFree(dStart);
    cudaFree(dEnd);
    glDeleteBuffers(1, &vbo);
    glDeleteBuffers(1, &vboColor);
    glfwTerminate();
}
