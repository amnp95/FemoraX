#!/bin/bash
# Submits the fully plastic scaling jobs of docs/design.md ("Fully plastic scaling jobs") from a Vista login node, in
# the repository:
#
#   benchmarks/scaling/vista_submit.sh <allocation> [--dry-run] [--only weak-gh|weak-gg|strong-gh|strong-gg|std-gh|std-gg]
#
# Each box not yet in $SCRATCH/femorax_scaling is written once by a one-node gg job (GENERATE_ONLY=1 of
# vista_scaling.sbatch), and every run of that box waits for it (--dependency=afterok), so no large job idles while a
# box is written; a box already there (written by an earlier job, or on an interactive node with the same arguments)
# is used as it is. The runs' sizes keep the geometry
# cache (the model, the cache and the work vectors within 80 % of a device's free memory: 10 million SSPbrick per H200,
# 25 million per gg node); their time limits come from the Lonestar6 measurements (docs/design.md). The node-hours of
# the time limits are added up before anything is submitted and must stay within the budget of 400.
# --dry-run prints the sbatch commands only. Needs the builds of vista_scaling.sbatch's header.
set -eu
ACCOUNT=${1:?usage: vista_submit.sh <allocation> [--dry-run] [--only <group>]}
shift
DRY=0
ONLY=
while [ $# -gt 0 ]; do
  case $1 in
    --dry-run) DRY=1 ;;
    --only) ONLY=$2; shift ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
  shift
done
cd "$(dirname "$0")/../.."
SCRIPT=benchmarks/scaling/vista_scaling.sbatch
BUDGET=400
GH_BUILD=vista-cuda-hopper90-mpi
GG_BUILD=vista-cpu-release-mpi

# group partition nodes elements element time-limit
CASES="
weak-gh gh 1 10000000 SSPbrick 00:30:00
weak-gh gh 2 20000000 SSPbrick 00:30:00
weak-gh gh 4 40000000 SSPbrick 00:30:00
weak-gh gh 8 80000000 SSPbrick 00:30:00
weak-gh gh 16 160000000 SSPbrick 00:30:00
weak-gh gh 32 320000000 SSPbrick 00:30:00
weak-gg gg 1 25000000 SSPbrick 01:30:00
weak-gg gg 2 50000000 SSPbrick 01:30:00
weak-gg gg 4 100000000 SSPbrick 01:30:00
weak-gg gg 8 200000000 SSPbrick 01:30:00
weak-gg gg 16 400000000 SSPbrick 01:30:00
strong-gh gh 50 500000000 SSPbrick 00:45:00
strong-gh gh 64 500000000 SSPbrick 00:45:00
strong-gg gg 20 500000000 SSPbrick 01:30:00
strong-gg gg 32 500000000 SSPbrick 01:00:00
std-gh gh 64 128000000 stdBrick 00:30:00
std-gg gg 32 160000000 stdBrick 01:30:00
"

hours() { IFS=: read -r h m s <<< "$1"; echo "$((10#$h * 3600 + 10#$m * 60 + 10#$s))"; }
for b in $GH_BUILD $GG_BUILD; do
  if [ "$DRY" = 0 ] && ! grep -q FEMORAX_HAVE_PARALLEL_HDF5 "build/$b/build.ninja" 2> /dev/null; then
    echo "build/$b is missing or has no parallel HDF5: build it as vista_scaling.sbatch's header says"
    exit 1
  fi
done

# The boxes (one per element count and type), each written once: vista_scaling.sbatch's file name.
box_file() {
  local nx
  nx=$(python3 -c "import math; print(max(1, round(math.sqrt($1 / 100))))")
  echo "${SCRATCH:-/tmp}/femorax_scaling/box_$2_${nx}x${nx}x100_1.0s.femorax.h5"
}
declare -A BOX_JOB
seconds=0
boxes=0
while read -r group part nodes elements element limit; do
  [ -z "$group" ] && continue
  [ -n "$ONLY" ] && [ "$group" != "$ONLY" ] && continue
  seconds=$((seconds + nodes * $(hours "$limit")))
  key="$elements $element"
  [ -n "${BOX_JOB[$key]+x}" ] && continue
  if [ -f "$(box_file "$elements" "$element")" ]; then
    BOX_JOB[$key]=written
  else
    BOX_JOB[$key]=pending
    boxes=$((boxes + 1))
  fi
done <<< "$CASES"
seconds=$((seconds + boxes * $(hours 00:30:00)))
node_hours=$(awk -v s="$seconds" 'BEGIN { printf "%.1f", s / 3600 }')
echo "== the plan's time limits: $node_hours node-hours ($boxes boxes to write, one gg node each; the others written)"
if awk -v h="$node_hours" -v b="$BUDGET" 'BEGIN { exit !(h > b) }'; then
  echo "more than the budget of $BUDGET node-hours: not submitted"
  exit 1
fi

submit() {
  echo "sbatch $*" >&2
  if [ "$DRY" = 1 ]; then
    echo "dry-$RANDOM"
  else
    sbatch --parsable "$@"
  fi
}

for key in "${!BOX_JOB[@]}"; do
  [ "${BOX_JOB[$key]}" = written ] && continue
  read -r elements element <<< "$key"
  id=$(submit -A "$ACCOUNT" -p gg -N 1 -t 00:30:00 \
    --export=ALL,ELEMENTS="$elements",ELEMENT="$element",GENERATE_ONLY=1 "$SCRIPT")
  BOX_JOB[$key]=$id
done
while read -r group part nodes elements element limit; do
  [ -z "$group" ] && continue
  [ -n "$ONLY" ] && [ "$group" != "$ONLY" ] && continue
  build=$GG_BUILD
  [ "$part" = gh ] && build=$GH_BUILD
  after=()
  [ "${BOX_JOB[$elements $element]}" != written ] && after=(--dependency=afterok:"${BOX_JOB[$elements $element]}")
  submit -A "$ACCOUNT" -p "$part" -N "$nodes" -t "$limit" "${after[@]}" \
    --export=ALL,ELEMENTS="$elements",ELEMENT="$element",BUILD="$build" "$SCRIPT"
done <<< "$CASES"
