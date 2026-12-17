# GPU Particle Simulator in CUDA C++ (Windows)

A step-by-step guide to learning CUDA by building a 2D particle simulator. Finish each checkpoint before moving on.

| Step | You build                     | You learn                         |
| ---- | ----------------------------- | --------------------------------- |
| 0    | Setup                         | Toolchain                         |
| 1    | Moving particles, text output | Kernels, threads, GPU memory      |
| 2    | Real-time window              | CUDA-OpenGL interop               |
| 3    | Collisions, brute force       | Race conditions, double buffering |
| 4    | Collisions with a grid        | Parallel sorting and searching    |
| 5    | Particle interactions         | Neighbor algorithms               |
| 6    | Faster simulation             | Profiling and optimization        |

---

## Step 0: Setup

### What and why

- **What this step is:** Installing the C++ compiler, NVIDIA driver, and CUDA toolkit, then running three quick terminal commands to check they work.
- **Why we do it:** Your computer needs special tools to turn CUDA C++ code into instructions your graphics card can run. Checking that everything is installed and connected first saves you from confusing build errors later.

You need an NVIDIA GPU. Install in this order:

1. Visual Studio Community (2022 or 2026) with **Desktop development with C++**
2. The latest NVIDIA driver
3. The CUDA Toolkit, with Visual Studio integration selected

Open **Developer PowerShell for VS** and check:

```powershell
nvidia-smi
nvcc --version
cmake --version
```

**Checkpoint:** all three commands print version information.

---

## Step 1: Move particles on the GPU

### What and why

- **What this step is:** Writing your first small GPU program that drops 1,000 invisible particles under gravity and prints one particle's final position as text.
- **Why we do it:** Before worrying about graphics or windows, you want to prove your GPU code runs and learn the three core habits of CUDA: copying data to the GPU, running math on many particles at the same time, and copying the result back.

### Ideas

- A **kernel** (`__global__`) is a function that many GPU threads run at once.
- Threads are grouped into **blocks**. Here, each thread handles one particle.
- The CPU and GPU have separate memory, so you allocate and copy explicitly.

### Files

```
particles/
  CMakeLists.txt
  main.cu
```

`CMakeLists.txt`

```cmake
cmake_minimum_required(VERSION 3.24)
project(particles LANGUAGES CXX CUDA)
add_executable(particles main.cu)
```

`main.cu`

```cpp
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
```

### Build and run

```powershell
cmake -S . -B build
cmake --build build --config Release
.\build\Release\particles.exe
```

**Checkpoint:** you see `no error` and `x=0.500 y=-0.508`.

**Try it:** change the block size to 64, then 1024. The answer should stay the same.

---

## Step 2: Draw them in a window

### What and why

- **What this step is:** Opening a real-time graphics window and drawing 10,000 particles bouncing off the edges of the screen.
- **Why we do it:** Numbers in a terminal are hard to visualize, and copying thousands of particle positions back to the CPU every frame would slow things down. Connecting CUDA directly to OpenGL lets the GPU both move the particles and draw them without sending data back and forth.

### Ideas

OpenGL owns a vertex buffer. CUDA **maps** it, writes positions into it, then **unmaps** it so OpenGL can draw. The positions never travel through the CPU.

### Install GLFW and GLAD

```powershell
git clone https://github.com/microsoft/vcpkg C:\vcpkg
C:\vcpkg\bootstrap-vcpkg.bat
C:\vcpkg\vcpkg install glfw3 glad --triplet x64-windows
```

`CMakeLists.txt`

```cmake
cmake_minimum_required(VERSION 3.24)
project(particles LANGUAGES CXX CUDA)
set(CMAKE_CUDA_STANDARD 17)

find_package(glfw3 CONFIG REQUIRED)
find_package(glad CONFIG REQUIRED)
find_package(OpenGL REQUIRED)

add_executable(particles main.cu)
target_link_libraries(particles PRIVATE glfw glad::glad OpenGL::GL)
```

`kernels.cuh` (new file)

```cpp
#pragma once
#include <cuda_runtime.h>

const float RADIUS  = 0.005f;
const float GRAVITY = 1.0f;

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
```

`main.cu` (replace everything)

```cpp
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

    glEnableClientState(GL_VERTEX_ARRAY);
    glVertexPointer(2, GL_FLOAT, 0, nullptr);
    glPointSize(4.0f);

    while (!glfwWindowShouldClose(window)) {
        float2* dPos;
        size_t size;
        CHECK(cudaGraphicsMapResources(1, &res));
        CHECK(cudaGraphicsResourceGetMappedPointer((void**)&dPos, &size, res));

        integrate<<<(n + 255) / 256, 256>>>(dPos, dVel, n, 1.0f / 60);
        CHECK(cudaGetLastError());

        CHECK(cudaGraphicsUnmapResources(1, &res));

        glClear(GL_COLOR_BUFFER_BIT);
        glDrawArrays(GL_POINTS, 0, n);
        glfwSwapBuffers(window);
        glfwPollEvents();
    }

    cudaGraphicsUnregisterResource(res);
    cudaFree(dVel);
    glDeleteBuffers(1, &vbo);
    glfwTerminate();
}
```

### Build

Delete the old `build` folder first, then:

```powershell
cmake -S . -B build -DCMAKE_TOOLCHAIN_FILE=C:/vcpkg/scripts/buildsystems/vcpkg.cmake
cmake --build build --config Release
.\build\Release\particles.exe
```

**Checkpoint:** 10,000 points fall and bounce.

**Try it:** add a mouse attractor. Read the cursor with `glfwGetCursorPos`, convert it to the -1 to 1 range (flip y), and pass it to the kernel.

---

## Step 3: Collisions, the slow way

### What and why

- **What this step is:** Making particles bump into each other and pile up by having each particle check every other particle on the screen.
- **Why we do it:** Particles shouldn't pass through one another like ghosts. Starting with the simplest "check all pairs" approach lets us focus on getting the bounce physics right and keeping GPU threads from stepping on each other's data—before we worry about making it fast.

### Ideas

Each thread checks all other particles. If threads changed velocities while others were reading them, results would depend on timing (a **race condition**). So read from `vel`, write to `velOut`, then swap.

Overlapping particles push apart like stiff springs. Springs need small time steps, so run several **substeps** per frame.

Add to `kernels.cuh`:

```cpp
const float STIFFNESS = 20000.0f;
const float DAMPING   = 40.0f;
const int   SUBSTEPS  = 8;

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
```

In `main.cu`, allocate a second buffer after `dVel`:

```cpp
float2* dVelOut;
CHECK(cudaMalloc(&dVelOut, bytes));
```

Replace the `integrate` launch with:

```cpp
float dt = 1.0f / 60 / SUBSTEPS;
for (int s = 0; s < SUBSTEPS; s++) {
    collideAll<<<(n + 255) / 256, 256>>>(dPos, dVel, dVelOut, n, dt);
    float2* tmp = dVel; dVel = dVelOut; dVelOut = tmp;   // swap
    integrate<<<(n + 255) / 256, 256>>>(dPos, dVel, n, dt);
}
```

**Checkpoint:** particles pile up at the bottom instead of passing through each other. It may run slowly.

**Try it:** run with n = 2,000, 5,000 and 10,000 and time each. Doubling n should roughly quadruple the collision work.

---

## Step 4: Collisions with a uniform grid

### What and why

- **What this step is:** Dividing the screen into a grid of small squares, grouping particles by which square they are in, and only checking nearby squares for collisions.
- **Why we do it:** In Step 3, checking every particle against every other particle wastes huge amounts of time on particles that are nowhere near each other. Skipping distant particles makes the simulation dramatically faster so you can run 100,000+ particles smoothly.

### Ideas

A particle can only touch particles in nearby cells. Each substep:

1. Compute every particle's cell number.
2. Sort particles by cell number, so neighbors sit together in memory.
3. Find where each cell starts and ends.
4. Check only the 3×3 cells around each particle.

Add to the top of `kernels.cuh`:

```cpp
#include <thrust/execution_policy.h>
#include <thrust/sort.h>
#include <thrust/binary_search.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/iterator/counting_iterator.h>
```

Add at the bottom:

```cpp
const int   GRID  = (int)(1.0f / RADIUS);   // cells per side
const float CELL  = 2.0f / GRID;            // about one particle diameter
const int   CELLS = GRID * GRID;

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
```

In `main.cu`, allocate:

```cpp
int *dCell, *dStart, *dEnd;
CHECK(cudaMalloc(&dCell,  n * sizeof(int)));
CHECK(cudaMalloc(&dStart, CELLS * sizeof(int)));
CHECK(cudaMalloc(&dEnd,   CELLS * sizeof(int)));
```

In the substep loop, replace the `collideAll` line with:

```cpp
buildGrid(dPos, dVel, dCell, dStart, dEnd, n);
collideGrid<<<(n + 255) / 256, 256>>>(dPos, dVel, dVelOut, dStart, dEnd, n, dt);
```

**Checkpoint:** it looks much like Step 3 but runs far faster.

**Scaling up to 100,000:** change `n`, and also set `RADIUS = 0.0016f`, `SUBSTEPS = 32`, `STIFFNESS = 200000.0f` and `DAMPING = 120.0f`. Use `glPointSize(1.5f)`. Smaller particles need smaller time steps, or they pass through each other or explode.

**Try it:** replace `lower_bound` and `upper_bound` with your own kernel that finds where the sorted cell number changes.

---

## Step 5: Particle interactions

### What and why

- **What this step is:** Reusing the fast grid from Step 4 to make particles flock like birds (boids) or flow like liquid (SPH fluid) instead of only bouncing.
- **Why we do it:** Finding nearby particles quickly is the hardest part of almost every particle simulation. Once that grid works, swapping out the collision math lets you create lifelike swarms, fluids, and other cool effects.

Reuse the grid and change what neighbors do to each other. Try **boids** (flocking) first:

| Rule       | Each particle...                            |
| ---------- | ------------------------------------------- |
| Separation | steers away from very close neighbors       |
| Alignment  | matches the average neighbor velocity       |
| Cohesion   | steers toward the average neighbor position |

How to build it:

1. Copy `collideGrid` to a new kernel, `boidsGrid`.
2. In the neighbor loop, add up positions, velocities and a count.
3. After the loop, divide by the count and combine the three rules.
4. Turn off gravity and limit the maximum speed.
5. Make cells at least as wide as the boid's viewing distance.

After boids, try **SPH fluid**: one kernel pass computes density, a second computes pressure forces.

**Checkpoint:** groups form and move together.

---

## Step 6: Optimize

### What and why

- **What this step is:** Using timing and profiling tools to see which parts of your GPU code are slow, then testing small tweaks to speed them up.
- **Why we do it:** Guessing why GPU code is slow rarely works. Measuring first shows you where the graphics card is actually spending its time, and experimenting with memory layout and block sizes teaches you how to write truly fast CUDA code.

Measure first, change one thing, measure again.

- Turn off vsync with `glfwSwapInterval(0)` to see the real frame rate.
- Use **Nsight Systems** to find which part of the frame takes longest.
- Use **Nsight Compute** to find why a particular kernel is slow.
- Compare block sizes of 64, 128, 256 and 512.
- Remove the sort for a test and compare. Without it you also need an index array, and memory access becomes scattered.
- Use `float` literals such as `0.5f` to avoid accidental `double` math.
- Try **shared memory** and `__syncthreads()` in a tiled version of `collideAll`. This is the best exercise here for learning thread synchronization.

---

## Common problems

| Problem                                   | What to check                                                 |
| ----------------------------------------- | ------------------------------------------------------------- |
| `No CUDA toolset found`                 | Reinstall CUDA after Visual Studio, with integration selected |
| CMake can't find `glfw3` or `glad`    | Delete `build` and configure again with the toolchain file  |
| Error at `cudaGraphicsGLRegisterBuffer` | Set the app to High performance in Windows Graphics settings  |
| Black window                              | Positions must be between -1 and 1; check for CUDA errors     |
| Particles explode                         | Increase `SUBSTEPS` or lower `STIFFNESS`                  |
| `invalid device function`               | Your GPU may be too old for your CUDA version                 |

## Where to go next

- Color particles by speed
- Move to 3D with `float4` and a 27-cell search
- Compare your grid with NVIDIA's `particles` sample in the `cuda-samples` repository
