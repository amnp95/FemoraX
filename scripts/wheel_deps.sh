#!/usr/bin/env bash
# The femorax wheel's dependencies, built from pinned sources into <prefix> (docs/release.md):
#
#   scripts/wheel_deps.sh <prefix>
#
#   HDF5 1.14.6   static, thread-safe (FemoraX reads H5DRM files and writes recorders from
#                 different threads), with zlib
#   Eigen 3.4.0   headers
#   OpenMP        Linux: the compiler's own static libgomp.a, put alone in <prefix>/gomp so the
#                 linker takes it before the base system's shared libgomp (GCC 8 in the
#                 manylinux_2_28 image, with which the solver ran 1.7 times slower);
#                 macOS: LLVM 19.1.7's libomp, static (Apple's compiler has none)
#
# Then it prints the CMake definitions for scikit-build-core, one per line, which the callers
# pass as -Ccmake.define.<name>=<value> (or SKBUILD_CMAKE_DEFINE). Done steps are skipped.
# Linux: run inside a manylinux_2_28 image. macOS: needs cmake and ninja on PATH, and
# MACOSX_DEPLOYMENT_TARGET (11.0) set by the caller.
set -euo pipefail
P=$(mkdir -p "${1:?usage: wheel_deps.sh <prefix>}" && cd "$1" && pwd)
OS=$(uname -s)
if [ "$OS" = Darwin ]; then JOBS=${JOBS:-$(sysctl -n hw.ncpu)}; else JOBS=${JOBS:-$(nproc)}; fi
GEN=(); command -v ninja >/dev/null && GEN=(-G Ninja)
mkdir -p "$P/src" "$P/logs"

HDF5_URL=https://github.com/HDFGroup/hdf5/releases/download/hdf5_1.14.6/hdf5-1.14.6.tar.gz
HDF5_SHA=e4defbac30f50d64e1556374aa49e574417c9e72c6b1de7a4ff88c4b1bea6e9b
EIGEN_URL=https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz
EIGEN_SHA=8586084f71f9bde545ee7fa6d00288b264a2b7ac3607b974e54d13e7162c1c72
LLVM=https://github.com/llvm/llvm-project/releases/download/llvmorg-19.1.7
OMP_SHA=bd7e6901ab086fd268750363017935fd4a717c153dad3c2aab86cb0140d9e3fe
LLVM_CMAKE_SHA=11c5a28f90053b0c43d0dec3d0ad579347fc277199c005206b963c19aae514e3

sha256() { if command -v sha256sum >/dev/null; then sha256sum "$@"; else shasum -a 256 "$@"; fi; }
fetch() {  # url sha256 file
  [ -f "$3" ] || curl -sSLf -o "$3" "$1"
  [ "$(sha256 "$3" | cut -d' ' -f1)" = "$2" ] || { echo "checksum mismatch: $3" >&2; exit 1; }
}
logged() {  # name command...: run quietly, stop at the first failed step and show the log's end
  local name=$1 rc; shift
  echo "-- $name (log: $P/logs/$name.log)" >&2
  # A subshell with its own set -e, not in an || list (where bash would ignore set -e).
  set +e; (set -e; "$@") > "$P/logs/$name.log" 2>&1; rc=$?; set -e
  if [ "$rc" -ne 0 ]; then tail -40 "$P/logs/$name.log" >&2; exit 1; fi
}

build_hdf5() {
  rm -rf "$P/src/hdf5-1.14.6" "$P/build-hdf5"
  tar xzf "$P/src/hdf5-1.14.6.tar.gz" -C "$P/src"
  cmake -S "$P/src/hdf5-1.14.6" -B "$P/build-hdf5" ${GEN[@]+"${GEN[@]}"} -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$P/hdf5" -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
    -DBUILD_SHARED_LIBS=OFF -DBUILD_STATIC_LIBS=ON -DBUILD_TESTING=OFF \
    -DHDF5_BUILD_CPP_LIB=OFF -DHDF5_BUILD_FORTRAN=OFF -DHDF5_BUILD_JAVA=OFF -DHDF5_BUILD_HL_LIB=OFF \
    -DHDF5_BUILD_TOOLS=OFF -DHDF5_BUILD_EXAMPLES=OFF \
    -DHDF5_ENABLE_Z_LIB_SUPPORT=ON -DHDF5_ENABLE_SZIP_SUPPORT=OFF -DHDF5_ENABLE_THREADSAFE=ON
  cmake --build "$P/build-hdf5" -j "$JOBS"
  cmake --install "$P/build-hdf5"
}
if ! grep -q "define H5_HAVE_THREADSAFE 1" "$P/hdf5/include/H5pubconf.h" 2>/dev/null; then
  fetch "$HDF5_URL" "$HDF5_SHA" "$P/src/hdf5-1.14.6.tar.gz"
  logged hdf5 build_hdf5
fi

build_eigen() {
  rm -rf "$P/src/eigen-3.4.0" "$P/build-eigen"
  tar xzf "$P/src/eigen-3.4.0.tar.gz" -C "$P/src"
  cmake -S "$P/src/eigen-3.4.0" -B "$P/build-eigen" -DCMAKE_INSTALL_PREFIX="$P/eigen" -DBUILD_TESTING=OFF
  cmake --install "$P/build-eigen"
}
if [ ! -f "$P/eigen/share/eigen3/cmake/Eigen3Config.cmake" ]; then
  fetch "$EIGEN_URL" "$EIGEN_SHA" "$P/src/eigen-3.4.0.tar.gz"
  logged eigen build_eigen
fi

build_omp() {
  rm -rf "$P/src/llvm" "$P/build-omp" && mkdir -p "$P/src/llvm"
  tar xJf "$P/src/openmp-19.1.7.src.tar.xz" -C "$P/src/llvm" && mv "$P/src/llvm/openmp-19.1.7.src" "$P/src/llvm/openmp"
  tar xJf "$P/src/cmake-19.1.7.src.tar.xz" -C "$P/src/llvm" && mv "$P/src/llvm/cmake-19.1.7.src" "$P/src/llvm/cmake"
  cmake -S "$P/src/llvm/openmp" -B "$P/build-omp" ${GEN[@]+"${GEN[@]}"} -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$P/omp" -DLIBOMP_ENABLE_SHARED=OFF -DOPENMP_ENABLE_LIBOMPTARGET=OFF \
    -DLIBOMP_OMPD_SUPPORT=OFF -DLIBOMP_OMPT_SUPPORT=OFF -DOPENMP_ENABLE_OMPT_TOOLS=OFF \
    -DLIBOMP_INSTALL_ALIASES=OFF -DLIBOMP_USE_HWLOC=OFF
  cmake --build "$P/build-omp" -j "$JOBS"
  cmake --install "$P/build-omp"
}
if [ "$OS" = Darwin ]; then
  if [ ! -f "$P/omp/lib/libomp.a" ]; then
    fetch "$LLVM/openmp-19.1.7.src.tar.xz" "$OMP_SHA" "$P/src/openmp-19.1.7.src.tar.xz"
    fetch "$LLVM/cmake-19.1.7.src.tar.xz" "$LLVM_CMAKE_SHA" "$P/src/cmake-19.1.7.src.tar.xz"
    logged openmp build_omp
  fi
else
  mkdir -p "$P/gomp" && ln -sf "$(g++ -print-file-name=libgomp.a)" "$P/gomp/libgomp.a"
fi

echo "HDF5_ROOT=$P/hdf5"
echo "Eigen3_DIR=$P/eigen/share/eigen3/cmake"
if [ "$OS" = Darwin ]; then
  echo "CMAKE_OSX_ARCHITECTURES=arm64"
  echo "OpenMP_CXX_FLAGS=-Xclang -fopenmp -I$P/omp/include"
  echo "OpenMP_CXX_LIB_NAMES=omp"
  echo "OpenMP_omp_LIBRARY=$P/omp/lib/libomp.a"
else
  echo "CMAKE_EXE_LINKER_FLAGS=-L$P/gomp -ldl"  # libgomp.a calls dlopen (libdl in glibc 2.28)
fi
