#!/bin/bash
# The multi-node check on two Vista gh nodes (docs/design.md, "Multi-node: the plan"): the pieces test with one process
# per node (each its node's H200), then with two per node, against the whole model on one process; and the explicit
# timing of a larger column on 1 and 2 nodes. Needs the CUDA build with MPI:
#
#   source scripts/vista_env.sh && module load openmpi/5.0.5
#   cmake --preset vista-cuda-hopper90 -B build/vista-cuda-hopper90-mpi -DFEMORAX_ENABLE_MPI=ON \
#         -DMPI_CXX_COMPILER=/opt/apps/gcc14/cuda12/openmpi/5.0.5/bin/mpicxx
#   cmake --build build/vista-cuda-hopper90-mpi -j 32
#
# Submit from the repository: sbatch -A <allocation> scripts/vista_two_node_check.sbatch
#SBATCH -J femorax-2node
#SBATCH -p gh
#SBATCH -N 2
#SBATCH --ntasks-per-node=2
#SBATCH -t 00:40:00
#SBATCH -o femorax-2node.%j.out
set -u
REPO=${SLURM_SUBMIT_DIR:-$PWD}
source "$REPO/scripts/vista_env.sh" > /dev/null 2>&1
module load openmpi/5.0.5 > /dev/null 2>&1
BIN=$REPO/build/vista-cuda-hopper90-mpi
# The launcher of the MPI the build was configured with (the gh nodes' default mpiexec is another OpenMPI).
MPIEXEC=$(grep -E '^MPIEXEC_EXECUTABLE:' "$BIN/CMakeCache.txt" | head -1 | cut -d= -f2)
OUT=${SCRATCH:-/tmp}/femorax_two_node_$SLURM_JOB_ID
mkdir -p "$OUT"
export OMP_PROC_BIND=false OMP_NUM_THREADS=8
echo "== the pieces test, one process per node"
"$MPIEXEC" -n 2 --map-by ppr:1:node "$BIN/tests/femorax_pieces_mpi_test" "$OUT/one_per_node"
echo "exit $?"
echo "== the pieces test, two processes per node"
"$MPIEXEC" -n 4 --map-by ppr:2:node "$BIN/tests/femorax_pieces_mpi_test" "$OUT/two_per_node"
echo "exit $?"
if [ -x "$BIN/benchmarks/femorax_bench_pieces" ]; then
  echo "== explicit timing, one node and two nodes"
  "$MPIEXEC" -n 1 "$BIN/benchmarks/femorax_bench_pieces" 80 400 5
  "$MPIEXEC" -n 2 --map-by ppr:1:node "$BIN/benchmarks/femorax_bench_pieces" 80 400 5
fi
