# Lonestar6 (TACC; AMD EPYC 7763 "Milan", x86-64) build environment for FemoraX. Source it, do
# not run it:
#
#   source scripts/ls6_env.sh
#
# GCC 13.2, CMake, Ninja, Python 3.12 (for .venv-ls6: /work is shared with Stampede3's .venv and
# Vista's .venv-vista, each with its own packages), HDF5 1.14.6 and Eigen 3.4.0 from TACC's
# modules. Kokkos and GoogleTest are not taken from modules: the presets use the pinned sources
# in build/_kokkos and build/_gtest (docs/dependencies.md).
export LMOD_PAGER=cat
# No pipes after `module load`: a pipe runs it in a subshell and the load is lost.
module load gcc/13.2.0 > /dev/null 2>&1
module load cmake/4.1.1 ninja/1.12.1 python/3.12.11 > /dev/null 2>&1
module load hdf5/1.14.6 eigen/3.4.0 > /dev/null 2>&1
for m in gcc/13.2.0 cmake python/3.12.11 hdf5/1.14.6 eigen/3.4.0 ninja; do
  module is-loaded "$m" || echo "ls6_env.sh: module $m did not load" >&2
done
# TACC's usage tracking (XALT) preloads a library into every program through LD_PRELOAD, which
# the sanitizer builds refuse.
# gpu-a100 nodes: CUDA for the ls6-cuda-ampere80 preset (12.8: its nvcc takes GCC 13.2; the
# nodes' driver 570 supports it).
if command -v nvidia-smi > /dev/null && nvidia-smi -L > /dev/null 2>&1; then
  module load cuda/12.8 > /dev/null 2>&1
  module is-loaded cuda/12.8 || echo "ls6_env.sh: module cuda/12.8 did not load" >&2
fi
module unload xalt > /dev/null 2>&1
unset LD_PRELOAD
export HDF5_ROOT=$TACC_HDF5_DIR
export Eigen3_ROOT=$TACC_EIGEN_DIR
