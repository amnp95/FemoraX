# TACC Vista: source it. GCC 13, HDF5, CUDA (gh nodes) and this project's Python environment (.venv).
export LMOD_PAGER=cat
module load gcc/13.2.0 > /dev/null 2>&1
module load cmake/4.1.1 hdf5/1.14.6 ninja/1.12.1 python3/3.11.8 > /dev/null 2>&1
if command -v nvidia-smi > /dev/null && nvidia-smi -L > /dev/null 2>&1; then module load cuda/12.6 > /dev/null 2>&1; fi
module unload xalt > /dev/null 2>&1; unset LD_PRELOAD
export HDF5_ROOT=$TACC_HDF5_DIR
_fw=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
[ -d "$_fw/../build/_kokkos/kokkos-5.1.0" ] && export FW_KOKKOS_SOURCE=${FW_KOKKOS_SOURCE:-$(cd "$_fw/../build/_kokkos/kokkos-5.1.0" && pwd)}  # as FemoraX fetched it
export FW_KOKKOS_SOURCE=${FW_KOKKOS_SOURCE:-/work/08189/amnp95/dev/FemoraX/build/_kokkos/kokkos-5.1.0}
export PATH=$_fw/.venv/bin:$PATH PYTHONPATH=$_fw/python
