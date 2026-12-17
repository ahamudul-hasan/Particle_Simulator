# CUDA Particle Simulator (Windows)

A 2D GPU particle simulator built step-by-step in CUDA C++ following [Guide.md](Guide.md).

## Installed Toolchain & Environment (Reproducible Setup)

Install in this exact order on a fresh Windows PC so CUDA integrates with Visual Studio properly.

### 1. Visual Studio Community 2026 (C++ Compiler & CMake)
- **Installed version:** `18.13.1` (MSVC `19.52.37032.0`, Windows SDK `10.0.26100.0`)
- **Workload:** `Desktop development with C++` (`Microsoft.VisualStudio.Workload.NativeDesktop` + recommended components)
- **Bundled CMake:** `4.3.1-msvc1`
- **Install command (PowerShell):**
  ```powershell
  winget install --exact --id Microsoft.VisualStudio.Community --accept-source-agreements --accept-package-agreements --override "--wait --passive --add Microsoft.VisualStudio.Workload.NativeDesktop --includeRecommended"
  ```
- **Optional PATH fix** (to use `cmake` in regular PowerShell without opening *Developer PowerShell for VS*):
  Add `C:\Program Files\Microsoft Visual Studio\18\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin` to your Windows User `Path`:
  ```powershell
  $cmDir = "C:\Program Files\Microsoft Visual Studio\18\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin"
  $userPath = [Environment]::GetEnvironmentVariable("Path", "User")
  [Environment]::SetEnvironmentVariable("Path", "$userPath;$cmDir", "User")
  ```

### 2. NVIDIA Driver
- **Tested GPU:** NVIDIA GeForce RTX 3060 Ti (8192 MiB)
- **Tested Driver:** `621.40` (CUDA UMD `13.5`)
- Install the latest NVIDIA Game Ready or Studio Driver from [nvidia.com/drivers](https://www.nvidia.com/Download/index.aspx) (or NVIDIA App).

### 3. NVIDIA CUDA Toolkit
- **Installed version:** `13.5` (`nvcc` `V13.5.79`)
- **Includes:** `nvcc`, CUDA Runtime (`cuda_runtime.h`), Thrust/CUB, Nsight Systems / Nsight Compute, and **Visual Studio MSBuild integration** (`CUDA 13.5.props` / `.targets`).
- **Install command (PowerShell — run *after* Visual Studio is installed):**
  ```powershell
  winget install --exact --id Nvidia.CUDA --silent --accept-source-agreements --accept-package-agreements
  ```

### 4. Git
- **Installed version:** `2.55.0.windows.1` (`winget install --exact --id Git.Git`)

### 5. vcpkg & OpenGL Libraries (Step 2+)
- **vcpkg:** installed at `C:\vcpkg` (`vcpkg` tool `2026-11-30`)
- **Installed packages (`x64-windows`):**
  - `glfw3` (`3.5.1`) — window creation & input
  - `glad` (`0.1.36`, `core,loader`) — OpenGL function loader
- **System library:** `OpenGL::GL` (provided by Windows / NVIDIA driver)
- **Install commands (PowerShell):**
  ```powershell
  git clone https://github.com/microsoft/vcpkg C:\vcpkg
  C:\vcpkg\bootstrap-vcpkg.bat
  C:\vcpkg\vcpkg install glfw3 glad --triplet x64-windows
  ```

---

## Verify Setup

Run in PowerShell:
```powershell
nvidia-smi
nvcc --version
cmake --version
```

## Build & Run (Current: Step 6 — Optimized)

```powershell
cd particles
cmake -S . -B build -DCMAKE_TOOLCHAIN_FILE=C:/vcpkg/scripts/buildsystems/vcpkg.cmake
cmake --build build --config Release
.\build\Release\particles.exe
```

Optional Step 6 benchmark mode (CUDA event timings for block sizes `64/128/256/512` and `collideAll` vs `collideAllTiled` vs `collideGrid`):
```powershell
.\build\Release\particles.exe --bench
```

Expected behavior for Step 6: vsync is disabled (`glfwSwapInterval(0)`), the window title displays live FPS and GPU step time (`ms`), and `blockSize = 64` is applied from the RTX 3060 Ti benchmark.
