# GPU Particle Simulator

![2D GPU Particle Flocking Visualization](assets/hero.jpg)

A real-time **2D particle simulator** powered by an NVIDIA graphics card. Instead of making the computer's main processor move particles one by one, thousands of particles calculate their motion, avoid neighbors, and draw straight onto the screen **all at the same time** on the GPU—reaching over **1,780 frames per second** on an RTX 3060 Ti.

> For the step-by-step learning roadmap, see the [Learning Guide](Guide.md). For installed tools and environment details, see [Requirements](requirements.md).

---

## Why This Project Exists

Simulating thousands of moving, interacting particles is hard for a normal processor because every particle has to look at the particles around it dozens of times per second. A modern GPU has thousands of tiny cores built to do the same math across thousands of particles simultaneously.

This project explores how to unlock that speed in stages—starting from simple falling dots and building up to spatial grids, lifelike flocking behavior, and GPU performance tuning.

---

## How It Works (Zero-Copy GPU Loop)

Normally, moving data back and forth between the CPU and the graphics card every frame creates a bottleneck. Here, the simulation and the graphics window **share the exact same GPU memory**, so particle positions never leave the graphics card.

```mermaid
flowchart LR
    A["1. Assign Grid Cells"] --> B["2. Sort Particles by Cell"]
    B --> C["3. Find Cell Boundaries"]
    C --> D["4. Check Nearby 3x3 Cells"]
    D --> E["5. Update Velocities & Positions"]
    E --> F["6. Draw Straight to Screen"]
    F -. "Next Frame (Stays on GPU)" .-> A
```

1. **Assign Grid Cells:** The screen is divided into a grid of small squares, and each particle figures out which square it is standing in.
2. **Sort Particles by Cell:** Particles are grouped together in GPU memory by square number so neighbors sit right next to each other.
3. **Find Cell Boundaries:** The GPU marks where each square starts and ends in the sorted list.
4. **Check Nearby Cells:** Instead of checking every particle on the entire screen, each particle only looks inside its own square and the eight squares touching it.
5. **Update & Draw:** New velocities and positions are written straight into shared graphics memory and drawn immediately on screen.

---

## From Collisions to Living Flocks

Once the GPU can find nearby particles quickly, changing a single interaction rule transforms the entire simulation:

- **Hard Collisions:** Overlapping particles push apart like tiny stiff springs so they stack and pile up instead of passing through each other.
- **Flocking (Boids):** Turning off gravity and adding three simple steering rules makes thousands of particles organize themselves into sweeping, bird-like swarms:

```mermaid
flowchart TD
    N["Nearby Neighbors (3x3 Grid Cells)"] --> S["Separation: Steer away from crowded neighbors"]
    N --> A["Alignment: Match the group's average direction"]
    N --> C["Cohesion: Steer toward the group's center"]
    S --> V["Combine Forces & Limit Speed"]
    A --> V
    C --> V
    V --> M["Smooth Lifelike Flocks"]
```

---

## What Changed Performance the Most

Every optimization in this project was measured directly on an **NVIDIA GeForce RTX 3060 Ti** using CUDA timing events and **Nsight Systems** before keeping it.

### Collision Method Comparison (10,000 Particles)

| Approach | Time per Step | Speedup | Why |
| --- | --- | --- | --- |
| **Brute Force** | 0.923 ms | 1.0x | Every particle checks all 9,999 other particles |
| **Shared-Memory Tiling** | 0.834 ms | 1.11x | Groups of threads load particle chunks into fast on-chip memory together |
| **Uniform Spatial Grid** | **0.177 ms** | **5.21x** | Skips distant particles and checks only neighboring grid squares |

### Thread Block Size Tuning (Boids, 10,000 Particles)

| Threads per Block | Time per Step | Notes |
| --- | --- | --- |
| **64 threads** | **0.204 ms** | Fastest — best scheduling across GPU cores for this workload |
| 128 threads | 0.232 ms | Good balance, slightly slower scheduling |
| 256 threads | 0.249 ms | Default baseline |
| 512 threads | 0.258 ms | Larger blocks leave fewer flexible scheduling slots |

### Key Takeaways

- **Better algorithms beat micro-tweaks:** Skipping distant particles with a spatial grid delivered a **5.21x** speedup, far outweighing shared-memory tuning on brute-force loops.
- **Always measure first:** Smaller **64-thread** blocks beat the usual 256-thread default by ~18% on this workload, and **Nsight Systems** showed that sorting particles takes most of the remaining grid time while the collision check itself takes only ~0.015 ms.
- **Real-time smoothness:** Disabling vsync and tying physics steps to real elapsed frame time lets the window render at ~1,780+ FPS while keeping flock motion smooth and consistent.
