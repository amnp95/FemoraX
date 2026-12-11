#!/bin/bash
# A fully plastic scaling run on Vista (docs/design.md, "Fully plastic scaling jobs"): a layered sand box written by
# benchmarks/scaling/make_box.py (once, kept in $SCRATCH), then `femorax run --distributed`, one process per node (gh:
# its H200; gg: its 144 cores). The node count, partition and time come from sbatch; the box from the environment:
#
#   ELEMENTS   elements wanted (the box is NX x NX x NZ with NX = round(sqrt(ELEMENTS / NZ)))
#   NZ         bricks in depth (100)
#   ELEMENT    SSPbrick (default) or stdBrick
#   BUILD      the build directory under build/: vista-cuda-hopper90-mpi (gh) or vista-cpu-release-mpi (gg)
#   GENERATE_ONLY=1   write the box and stop (one node)
#   DURATION   the dynamic step's final time in s (1.0)
#   FORCE_SETTINGS  the force kernels' settings (FEMORAX_FORCE_SETTINGS, as the run summary prints them, for example
#              flat_gather_cached): without it every process times every kernel variant on its own piece at start-up
#              (the auto-tune; its cache is per host, so each node of a job tunes again). Tune once on the one-node job
#              of each node type, then pass its choice to the larger jobs.
#
# Builds (once, on a node of each type), with parallel HDF5 so that VTKHDF recorders are written by every process
# (docs/design.md, "Scale-out", part 6); load the modules without a pipe after them (a pipe runs them in a subshell):
#   gh: source scripts/vista_env.sh; module load openmpi/5.0.5; module load phdf5/1.14.6
#       cmake --preset vista-cuda-hopper90 -B build/vista-cuda-hopper90-mpi -DFEMORAX_ENABLE_MPI=ON \
#             -DMPI_CXX_COMPILER=/opt/apps/gcc14/cuda12/openmpi/5.0.5/bin/mpicxx -DHDF5_ROOT=$TACC_HDF5_DIR
#       cmake --build build/vista-cuda-hopper90-mpi -j 32
#   gg: source scripts/vista_env.sh; module load openmpi/5.0.5; module load phdf5/1.14.6
#       cmake --preset vista-cpu-release -B build/vista-cpu-release-mpi -DFEMORAX_ENABLE_MPI=ON -DMPI_CXX_COMPILER=$(which mpicxx) \
#             -DHDF5_ROOT=$TACC_HDF5_DIR
#       cmake --build build/vista-cpu-release-mpi -j 64
# Check that `grep FEMORAX_HAVE_PARALLEL_HDF5 build/<dir>/build.ninja` finds it.
# Then record the commit the build was made from, which every job prints (`femorax-commit:`, read by collect.py):
#   git rev-parse --short HEAD > build/<dir>/femorax-commit.txt
#
# Submit from a Vista login node, in the repository: every job of the plan with benchmarks/scaling/vista_submit.sh, or
# one by hand, for example the weak-scaling case on 8 gh nodes (10 million elements per H200 keep the geometry cache;
# its box written first by a one-node job with GENERATE_ONLY=1):
#   sbatch -A <allocation> -p gh -N 8 -t 00:30:00 \
#          --export=ALL,ELEMENTS=80000000,BUILD=vista-cuda-hopper90-mpi benchmarks/scaling/vista_scaling.sbatch
#SBATCH -J femorax-scaling
#SBATCH --ntasks-per-node=1
#SBATCH -o femorax-scaling.%j.out
set -u
REPO=${SLURM_SUBMIT_DIR:-$PWD}
source "$REPO/scripts/vista_env.sh" > /dev/null 2>&1
module load openmpi/5.0.5 > /dev/null 2>&1
module load phdf5/1.14.6 > /dev/null 2>&1
NZ=${NZ:-100}
ELEMENT=${ELEMENT:-SSPbrick}
DURATION=${DURATION:-1.0}
NX=$(python3 -c "import math; print(max(1, round(math.sqrt(${ELEMENTS} / ${NZ}))))")
WORK=${SCRATCH:-/tmp}/femorax_scaling
MODEL=$WORK/box_${ELEMENT}_${NX}x${NX}x${NZ}_${DURATION}s.femorax.h5
mkdir -p "$WORK"
echo "== $(date): ${SLURM_JOB_NUM_NODES} ${SLURM_JOB_PARTITION} nodes; the box ${NX} x ${NX} x ${NZ} ${ELEMENT} ($((NX * NX * NZ)) elements)"
if [ ! -f "$MODEL" ]; then
  echo "== writing $MODEL"
  # Moved into place only when the generator succeeded: a partial file must not be taken for the model by later jobs.
  LOG=$WORK/make_box_${SLURM_JOB_ID}.log
  if ! /usr/bin/time -v "$REPO/.venv-vista/bin/python" "$REPO/benchmarks/scaling/make_box.py" "$MODEL.part" \
    --n "$NX" "$NX" "$NZ" --element "$ELEMENT" --soil pdmy --duration "$DURATION" > "$LOG" 2>&1; then
    tail -20 "$LOG"
    echo "the model generator failed (log: $LOG)"
    rm -f "$MODEL.part"
    exit 1
  fi
  grep -E "Elapsed|Maximum resident" "$LOG"
  mv "$MODEL.part" "$MODEL"
fi
ls -la "$MODEL"
[ "${GENERATE_ONLY:-0}" = 1 ] && exit 0
BIN=$REPO/build/${BUILD:?the build directory}
MPIEXEC=$(grep -E '^MPIEXEC_EXECUTABLE:' "$BIN/CMakeCache.txt" | head -1 | cut -d= -f2)
RUN=$WORK/run_${SLURM_JOB_ID}
mkdir -p "$RUN"
cd "$RUN" || exit 1
if [ "${SLURM_JOB_PARTITION}" = gg ]; then
  export OMP_NUM_THREADS=144 OMP_PROC_BIND=spread OMP_PLACES=cores
else
  export OMP_NUM_THREADS=8 OMP_PROC_BIND=false
fi
[ -n "${FORCE_SETTINGS:-}" ] && export FEMORAX_FORCE_SETTINGS=$FORCE_SETTINGS
# The commit the build was made from (written beside the binaries when the build was made), else the checkout's.
echo "femorax-commit: $(cat "$BIN/femorax-commit.txt" 2>/dev/null || git -C "$REPO" rev-parse --short HEAD)"
echo "== $(date): femorax run --distributed on ${SLURM_JOB_NUM_NODES} processes"
"$MPIEXEC" -n "${SLURM_JOB_NUM_NODES}" --map-by ppr:1:node --bind-to none "$BIN/src/app/femorax" run "$MODEL" --distributed
echo "exit $?"
echo "== $(date): done"
command -v nvidia-smi > /dev/null && nvidia-smi --query-gpu=name,memory.total --format=csv
sacct -j "${SLURM_JOB_ID}" --format=JobID,Elapsed,NNodes,MaxRSS,State
