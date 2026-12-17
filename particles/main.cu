#define NOMINMAX
#include <glad/glad.h>        // must come before GLFW and CUDA-GL
#include <GLFW/glfw3.h>
#include <cuda_gl_interop.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include "kernels.cuh"

#define CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
    printf("CUDA error line %d: %s\n", __LINE__, cudaGetErrorString(e)); \
    exit(1); } } while (0)

int main() {
    const int n = 10000;
    const size_t bytes = n * sizeof(float2);

    if (!glfwInit()) return 1;
    GLFWwindow* window = glfwCreateWindow(900, 900, "Particles", nullptr, nullptr);
    if (!window) return 1;
    glfwMakeContextCurrent(window);
    glfwSwapInterval(1);
    if (!gladLoadGLLoader((GLADloadproc)glfwGetProcAddress)) return 1;

    // start on an evenly spaced grid so nothing overlaps
    std::vector<float2> pos(n), vel(n);
    int side = (int)ceilf(sqrtf((float)n));
    float gap = 1.8f / side;
    for (int i = 0; i < n; i++) {
        pos[i] = make_float2(-0.9f + (i % side) * gap, -0.9f + (i / side) * gap);
        vel[i] = make_float2((rand() % 100 - 50) / 500.0f,
                             (rand() % 100 - 50) / 500.0f);
    }

    GLuint vbo;
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, bytes, pos.data(), GL_DYNAMIC_DRAW);

    cudaGraphicsResource* res;
    CHECK(cudaGraphicsGLRegisterBuffer(&res, vbo, cudaGraphicsRegisterFlagsNone));

    float2* dVel;
    CHECK(cudaMalloc(&dVel, bytes));
    CHECK(cudaMemcpy(dVel, vel.data(), bytes, cudaMemcpyHostToDevice));
    float2* dVelOut;
    CHECK(cudaMalloc(&dVelOut, bytes));
    int *dCell, *dStart, *dEnd;
    CHECK(cudaMalloc(&dCell,  n * sizeof(int)));
    CHECK(cudaMalloc(&dStart, CELLS * sizeof(int)));
    CHECK(cudaMalloc(&dEnd,   CELLS * sizeof(int)));

    glEnableClientState(GL_VERTEX_ARRAY);
    glVertexPointer(2, GL_FLOAT, 0, nullptr);
    glPointSize(4.0f);

    while (!glfwWindowShouldClose(window)) {
        float2* dPos;
        size_t size;
        CHECK(cudaGraphicsMapResources(1, &res));
        CHECK(cudaGraphicsResourceGetMappedPointer((void**)&dPos, &size, res));

        float dt = 1.0f / 60 / SUBSTEPS;
        for (int s = 0; s < SUBSTEPS; s++) {
            buildGrid(dPos, dVel, dCell, dStart, dEnd, n);
            collideGrid<<<(n + 255) / 256, 256>>>(dPos, dVel, dVelOut, dStart, dEnd, n, dt);
            float2* tmp = dVel; dVel = dVelOut; dVelOut = tmp;   // swap
            integrate<<<(n + 255) / 256, 256>>>(dPos, dVel, n, dt);
        }
        CHECK(cudaGetLastError());

        CHECK(cudaGraphicsUnmapResources(1, &res));

        glClear(GL_COLOR_BUFFER_BIT);
        glDrawArrays(GL_POINTS, 0, n);
        glfwSwapBuffers(window);
        glfwPollEvents();
    }

    cudaGraphicsUnregisterResource(res);
    cudaFree(dVel);
    cudaFree(dVelOut);
    cudaFree(dCell);
    cudaFree(dStart);
    cudaFree(dEnd);
    glDeleteBuffers(1, &vbo);
    glfwTerminate();
}
