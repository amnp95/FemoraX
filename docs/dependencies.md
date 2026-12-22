# Pinned versions

Every external version FemoraX builds against or ports from. Change a pin only together with
this file.

## Build dependencies

| Dependency | Version | Source | SHA-256 | Used for |
|---|---|---|---|---|
| Kokkos | 5.1.0 | `github.com/kokkos/kokkos/releases/download/5.1.0/kokkos-5.1.0.tar.gz` (FetchContent) | `7bdbdfc88033ed7d940c7940ed8919e1f2b78a9656c69276beb76ad45c41ec4e` | launch layer (`src/exec/`) |
| GoogleTest | 1.17.0 | `github.com/google/googletest/releases/download/v1.17.0/googletest-1.17.0.tar.gz` (FetchContent) | `65fab701d9829d38cb77c14acdc431d2108bfdbf8979e40eb8ae567edf10b27c` | tests only |
| HDF5 | system (`libhdf5-dev`, 1.10.10 here) | apt | n/a | model reader, VTKHDF recorder |
| HDF5 (reference build only) | 1.14.6 | `github.com/HDFGroup/hdf5/releases/download/hdf5_1.14.6/hdf5-1.14.6.tar.gz` (`tests/reference/build_hdf5.sh`) | `e4defbac30f50d64e1556374aa49e574417c9e72c6b1de7a4ff88c4b1bea6e9b` | OpenSees' VTKHDF recorder, which OpenSees compiles only with HDF5 >= 1.12 |
| Eigen | 3.4.0 (system `libeigen3-dev`) | apt | n/a | tests: reference solutions (`SimplicialLDLT`, `SparseLU`) on host-assembled matrices (`tests/common/reference_assembly.hpp`). In FemoraX itself only the setup of the pile-soil interface (`src/compile/pile_table.cpp`, private to the compile library, host code before the run; approved 2026-11-26): since then Eigen is needed to build FemoraX, not only its tests |
| HDF5 (pip wheels) | 1.14.6, static, thread-safe, zlib | the same tarball and hash as the reference build (`scripts/wheel_deps.sh`) | `e4defbac30f50d64e1556374aa49e574417c9e72c6b1de7a4ff88c4b1bea6e9b` | the wheels' model reader and recorders. FemoraX needs a **thread-safe** HDF5 in every build (H5DRM prefetch and recorder writer threads); CMake warns otherwise |
| Eigen (pip wheels) | 3.4.0 | `gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz` (`scripts/wheel_deps.sh`) | `8586084f71f9bde545ee7fa6d00288b264a2b7ac3607b974e54d13e7162c1c72` | as above, in the wheels |
| LLVM OpenMP (macOS wheels) | 19.1.7, static | `github.com/llvm/llvm-project/releases/download/llvmorg-19.1.7/openmp-19.1.7.src.tar.xz` and `cmake-19.1.7.src.tar.xz` (`scripts/wheel_deps.sh`) | `bd7e6901ab086fd268750363017935fd4a717c153dad3c2aab86cb0140d9e3fe`, `11c5a28f90053b0c43d0dec3d0ad579347fc277199c005206b963c19aae514e3` | OpenMP in the macOS wheel (Apple's compiler has none); on Linux the compiler's own `libgomp.a` |
| manylinux image (Linux wheels) | `manylinux_2_28` (AlmaLinux 8, GCC 14 `gcc-toolset-14`, glibc 2.28) | `quay.io/pypa/manylinux_2_28_<arch>` | n/a (pulled by tag; 2026-12-20 on Vista) | builds the Linux wheels (docs/release.md) |
| scikit-build-core | >= 0.11 | PyPI (build requirement in `pyproject.toml`) | n/a | builds the `femorax` wheel from CMake |
| MPI (optional) | system (Vista: OpenMPI 5.0.5, module `openmpi/5.0.5`) | TACC modules | n/a | several processes of one run, multi-GPU and multi-node (`src/parallel/`, `FEMORAX_ENABLE_MPI`, off by default; docs/design.md, "Multi-node: the plan"); MPI's C interface only, in `src/parallel/comm.cpp` |

### macOS CPU development

Use Apple Clang with the command line tools installed. The Serial preset needs
CMake, Ninja, Eigen and the HDF5 C library. Kokkos and GoogleTest use the pins above.

```sh
brew install cmake ninja eigen hdf5
python3 -m venv .venv
.venv/bin/python -m pip install numpy h5py
export CMAKE_PREFIX_PATH="$(brew --prefix)${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
cmake --preset macos
cmake --build --preset macos --parallel
ctest --preset macos --output-on-failure
```

For the threaded build, install `libomp` and make its headers and library visible
to CMake. The two presets use separate build directories.

```sh
brew install libomp
export CMAKE_PREFIX_PATH="$(brew --prefix libomp):$CMAKE_PREFIX_PATH"
cmake --preset macos-openmp
cmake --build --preset macos-openmp --parallel
ctest --preset macos-openmp --output-on-failure
```

Both presets disable floating-point contraction and retain warnings as errors.
Use `-DFEMORAX_PYTHON=/absolute/path/to/python` at configure time to select an
existing Python environment. Some system tests also require Femora. Live comparisons
require `-DFEMORAX_OPENSEES=/absolute/path/to/OpenSees`. On macOS, `scripts/check.sh`
runs the Serial preset. Use TACC for performance baselines.

### Windows CPU development

Visual Studio 2022 (MSVC 19.40 or newer, the "Desktop development with C++" workload), CMake
and Ninja. The `windows` preset builds the Serial backend and Kokkos' Threads backend (on
`std::thread`; MSVC's OpenMP is version 2.0, too old for Kokkos) with MSVC (`cl`); Kokkos and
GoogleTest use the pins above. Threads takes its thread count from `OMP_NUM_THREADS`, as the
OpenMP builds do, and every hardware thread without it (`src/exec/runtime.cpp`); `femorax info`
and the run summary name it. HDF5 (thread-safe), Eigen, Ninja and a Python
with numpy and h5py from conda-forge, in an environment of their own (conda-forge's `hdf5` is
built thread-safe):

```bat
conda create -n femorax_win -c conda-forge hdf5=1.14.6 eigen=3.4.0 ninja numpy h5py python=3.12
conda activate femorax_win
"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
cmake --preset windows -DHDF5_DIR=%CONDA_PREFIX%\Library\cmake ^
  -DEigen3_DIR=%CONDA_PREFIX%\Library\share\eigen3\cmake -DFEMORAX_PYTHON=%CONDA_PREFIX%\python.exe
cmake --build --preset windows
ctest --preset windows
```

Run the commands from the developer environment (`vcvars64.bat`, or the "x64 Native Tools"
prompt): Ninja needs `cl` and its `INCLUDE` and `LIB` paths. Add `-B <dir>` to configure the
build tree elsewhere than `build\windows`. The program links HDF5 dynamically here: run it with
the environment active, or with `%CONDA_PREFIX%\Library\bin` on `PATH`.

MSVC specifics, all in the CMake files: `_USE_MATH_DEFINES` (`M_PI`), `NOMINMAX` and `/utf-8`
for every target; the physics purity check compiles with `/EHs-c- /GR-` (the GCC/Clang
`-fno-exceptions -fno-rtti`); the tests and benchmarks see `cmake/msvc_compat/unistd.h` (the
`getpid`, `gethostname`, `setenv` and `unsetenv` they use). MSVC does not contract
multiply-adds unless `/fp:contract` is given, so the default `/fp:precise` matches the other
presets' `-ffp-contract=off`. The warning flags (`cmake/FemoraXWarnings.cmake`) are GCC and
Clang flags only, so `FEMORAX_WERROR` has no effect with MSVC.

### Kokkos 5.1.0 and CUDA 13

- Kokkos 5.x requires NVCC 12.2 or newer (`KOKKOS_NVCC_MINIMUM` in
  `cmake/kokkos_compiler_id.cmake`).
- CUDA 13 support arrived in 4.7.01 (kokkos#8298, kokkos#8707). A CUDA 13.1 compile fix
  (mdspan) is in 5.0.2 (kokkos#8801), so 5.1.0 has it.
- The development machine has CUDA 13.1 installed (no GPU). Compile check result:
  see "CUDA compile check" below.

### Kokkos 5.1.0 and SYCL (Intel GPUs)

2026-11-11, Stampede3 `pvc` node (Intel Data Center GPU Max 1550, "Ponte Vecchio"; 4 cards
of 2 tiles, one tile used): Intel oneAPI 2026.0.0 (`icpx -fsycl`, module `intel/26.0`),
`-DKokkos_ENABLE_SYCL=ON -DKokkos_ARCH_INTEL_PVC=ON` (ahead-of-time code for the GPU),
`-fp-model=precise`; preset `s3-sycl-pvc`, environment `scripts/stampede3_sycl_env.sh`.
Kokkos 5.1.0 wants oneAPI 2025.1.1 or newer for SYCL; `intel/24.0` (TACC's default) is too
old. Pitfalls: TACC's `python/3.12.11` module carries an older SYCL runtime library
(`libur_loader`) ahead of the compiler's, which breaks linking (the environment script puts
the compiler's library directory first); Intel's compilers default to fast floating-point
math, never acceptable here (`-fp-model=precise` in the preset). The first build takes about
15 minutes (the largest kernel files compile for the GPU on one core each).

### CUDA compile check

2026-11-05, compile only (no GPU on the machine): CUDA 13.1.115, GCC 13.3 as host compiler,
Kokkos `nvcc_wrapper`, `-DKokkos_ENABLE_CUDA=ON -DKokkos_ENABLE_SERIAL=ON
-DKokkos_ARCH_ADA89=ON`. Kokkos, `femorax_exec`, the `femorax` program and the unit tests
all build. The only warnings are `-Wundef` notes in the CUDA and glibc system headers, not in
FemoraX or Kokkos code. Running on a GPU waits for the hardware.

## Reference code (read-only, never built into FemoraX)

| Repository | Commit | Date | Used for |
|---|---|---|---|
| OpenSees (`../OpenSees`) | `955ceb0a55f7b5764856ea82fc9a9cc7f07a1eea` | 2026-10-31 | source of every port; reference drivers in `tests/reference/` |
| Femora (`../Femora`) | `79bd4f67f59b5c27560bc0a2e4b483627aa07df8` | 2026-10-30 | model description and Tcl export behaviour; test-only cross-validation (`femora.results` reads FemoraX's VTKHDF output) |

`.venv` sees `../Femora/src` through a `.pth` file (`femora_readonly.pth`, which also
sends bytecode caches to `.venv/pycache`), so nothing is written into the clone. Femora's
runtime dependencies are installed in `.venv` (pyvista 0.49.2, vtk 9.7.2, ...).
Vista's `.venv-vista` is set up the same way (2026-11-21; pyvista 0.49.2, vtk 9.7.2; every
dependency has an aarch64 wheel except pymetis, which pip builds from source there).

Each ported file names its OpenSees source file and this commit in its header comment. A
port made against a different commit records that commit there and in this table.
