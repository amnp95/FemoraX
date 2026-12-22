#!/usr/bin/env bash
# Build one GPU program of the GPU wheels (docs/design.md, "GPU wheels"):
#
#   scripts/build_cuda_program.sh <Kokkos arch> <PTX: ON|OFF> <work dir>
#
# for example `AMPERE80 OFF work`. The program, with what it needs beside it, goes to
# <work dir>/program/, described by program.json (its compute capability and whether it holds
# PTX), for scripts/pack_cuda_wheel.py. Dependencies as the CPU wheel's (scripts/wheel_deps.sh,
# reused by later runs in the same work dir); Kokkos' pinned source by cmake/FetchKokkosSource.cmake.
#  - Linux: run inside a manylinux_2_28 image (as scripts/build_wheel.sh), so the program runs on
#    glibc 2.28 and newer. CUDA 13.1.2 by scripts/cuda_toolkit.sh; nvcc_wrapper the C++ compiler;
#    HDF5 and the CUDA runtime linked statically: the program needs the NVIDIA driver only.
#  - Windows: Git for Windows' bash, with MSVC's environment (the developer prompt's) and CUDA
#    installed (CUDA_PATH; .github/workflows/gpu-wheels.yml). Kokkos and FemoraX compiled as
#    CMake's CUDA language (the windows-cuda preset); hdf5.dll and the Visual C++ runtime DLLs
#    the program names are copied next to it.
set -euo pipefail
ARCH=${1:?usage: build_cuda_program.sh <Kokkos arch> <ON|OFF> <work dir>}
PTX=${2:?usage: build_cuda_program.sh <Kokkos arch> <ON|OFF> <work dir>}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
W=$(mkdir -p "${3:?usage: build_cuda_program.sh <Kokkos arch> <ON|OFF> <work dir>}" && cd "$3" && pwd)
case "$ARCH" in
  TURING75) CC=7.5 ;; AMPERE80) CC=8.0 ;; AMPERE86) CC=8.6 ;; ADA89) CC=8.9 ;; HOPPER90) CC=9.0 ;;
  BLACKWELL100) CC=10.0 ;; BLACKWELL103) CC=10.3 ;; BLACKWELL120) CC=12.0 ;; BLACKWELL121) CC=12.1 ;;
  *) echo "build_cuda_program.sh: unknown Kokkos architecture $ARCH" >&2; exit 1 ;;
esac
case "$PTX" in ON | OFF) ;; *) echo "build_cuda_program.sh: PTX must be ON or OFF" >&2; exit 1 ;; esac
WINDOWS=0
case "$(uname -s)" in MINGW* | MSYS* | CYGWIN*) WINDOWS=1 ;; esac

if [ "$WINDOWS" = 1 ]; then
  JOBS=${JOBS:-2}
  PREFIX=$(cygpath -m "$W")
  # wheel_deps.sh builds with the Visual Studio generator; it must not see the Ninja build's cl.
  JOBS=$JOBS "$ROOT/scripts/wheel_deps.sh" "$W/deps" > "$W/deps.defines"
  CUDA=$(cygpath -m "${CUDA_PATH:?CUDA_PATH: the CUDA installation}")
  COMPILER=(-DCMAKE_CXX_COMPILER=cl "-DCMAKE_CUDA_COMPILER=$CUDA/bin/nvcc.exe"
            -DKokkos_ENABLE_COMPILE_AS_CMAKE_LANGUAGE=ON -DHDF5_USE_STATIC_LIBRARIES=OFF)
else
  JOBS=${JOBS:-$(nproc)}
  PREFIX=$W
  JOBS=$JOBS "$ROOT/scripts/wheel_deps.sh" "$W/deps" > "$W/deps.defines"
  "$ROOT/scripts/cuda_toolkit.sh" "$W/cuda"
  export PATH="$W/cuda/bin:$PATH" CUDA_ROOT="$W/cuda"
  cmake -P "$ROOT/cmake/FetchKokkosSource.cmake"
  KOKKOS=$ROOT/build/_kokkos/kokkos-5.1.0
  COMPILER=("-DCMAKE_CXX_COMPILER=$KOKKOS/bin/nvcc_wrapper" "-DFETCHCONTENT_SOURCE_DIR_KOKKOS=$KOKKOS"
            "-DCUDAToolkit_ROOT=$W/cuda" -DHDF5_USE_STATIC_LIBRARIES=ON
            -DCMAKE_CXX_FLAGS=-ffp-contract=off -DCMAKE_C_FLAGS=-ffp-contract=off
            -DCMAKE_EXE_LINKER_FLAGS=-ldl)  # static HDF5 calls dlopen (libdl in glibc 2.28)
fi
DEFINES=()
while IFS= read -r line; do
  case "$line" in HDF5_* | Eigen3_*) DEFINES+=("-D$line") ;; esac
done < "$W/deps.defines"

rm -rf "$W/build" "$W/stage" "$W/program"
GEN=(-G Ninja)  # Makefiles where there is no ninja (the manylinux images)
command -v ninja > /dev/null || GEN=(-G "Unix Makefiles")
cmake "${GEN[@]}" -S "$ROOT" -B "$PREFIX/build" -DCMAKE_BUILD_TYPE=Release "${COMPILER[@]}" "${DEFINES[@]}" \
  -DKokkos_ENABLE_SERIAL=ON -DKokkos_ENABLE_OPENMP=OFF -DKokkos_ENABLE_CUDA=ON "-DKokkos_ARCH_$ARCH=ON" \
  "-DFEMORAX_CUDA_PTX=$PTX" -DFEMORAX_WHEEL=ON -DFEMORAX_BUILD_TESTS=OFF -DFEMORAX_BUILD_BENCHMARKS=OFF -DFEMORAX_ENABLE_MPI=OFF \
  -DFEMORAX_WERROR=ON
cmake --build "$PREFIX/build" --target femorax -j "$JOBS"
cmake --install "$PREFIX/build" --component femorax --prefix "$PREFIX/stage" --strip
mkdir -p "$W/program"
cp -a "$W/stage/femorax/bin/." "$W/program/"
# HDF5's notice goes with every binary that holds it (Windows: the install rule copies it with hdf5.dll).
if [ "$WINDOWS" = 0 ]; then cp "$W/deps/src/hdf5-1.14.6/COPYING" "$W/program/HDF5_COPYING.txt"; fi
if [ "$WINDOWS" = 1 ]; then
  # The Visual C++ runtime DLLs the program names (the CUDA language builds with the DLL runtime).
  REDIST=$(cygpath -u "${VCToolsRedistDir:?VCToolsRedistDir: the MSVC environment}")
  for dll in $(dumpbin -nologo -dependents "$W/program/femorax.exe" | tr -d '\r' | awk '{print $1}' |
               grep -iE '^(msvcp|vcruntime|concrt)[0-9_]*\.dll$' || true); do
    found=$(find "$REDIST/x64" -iname "$dll" | head -1)
    [ -n "$found" ] || { echo "build_cuda_program.sh: $dll not found in $REDIST" >&2; exit 1; }
    cp "$found" "$W/program/"
  done
  OBJDUMP="$(cygpath -u "$CUDA")/bin/cuobjdump.exe"; EXE=$W/program/femorax.exe
else
  OBJDUMP=$W/cuda/bin/cuobjdump; EXE=$W/program/femorax
fi
# The machine code must be the architecture's; PTX only when asked for.
SM=sm_${CC/./}
ELF=$("$OBJDUMP" -lelf "$EXE")
PTXLIST=$("$OBJDUMP" -lptx "$EXE" 2>/dev/null || true)
grep -q "\.$SM\.cubin" <<< "$ELF" || { echo "build_cuda_program.sh: no $SM machine code" >&2; exit 1; }
OTHER=$(grep -v "\.$SM\.cubin" <<< "$ELF" || true)
[ -z "$OTHER" ] || { echo "build_cuda_program.sh: machine code for another architecture: $OTHER" >&2; exit 1; }
NPTX=$(grep -c "\.ptx" <<< "$PTXLIST" || true)
if [ "$PTX" = ON ] && [ "$NPTX" = 0 ]; then echo "build_cuda_program.sh: no PTX" >&2; exit 1; fi
if [ "$PTX" = OFF ] && [ "$NPTX" != 0 ]; then echo "build_cuda_program.sh: $NPTX PTX entries" >&2; exit 1; fi
printf '{"kokkos_arch": "%s", "capability": "%s", "ptx": %s}\n' "$ARCH" "$CC" \
  "$([ "$PTX" = ON ] && echo true || echo false)" > "$W/program/program.json"
ls -la "$W/program"
