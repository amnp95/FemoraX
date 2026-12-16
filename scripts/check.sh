#!/usr/bin/env bash
# Pre-commit check: build every preset and run its correctness tests (unit tests, OpenSees
# comparisons, small models). Stops at the first failure, so a failed build is never hidden
# by stale test binaries. Benchmarks are not part of it: performance is measured on TACC
# (benchmarks/README.md).
#
#   scripts/check.sh            # laptop: cpu-debug, cpu-release, cpu-asan
#                               # (plus cuda-ampere86 when nvidia-smi sees a GPU)
#                               # Stampede3: s3-cpu-debug, s3-cpu-release, s3-cpu-ubsan
#                               # (ASan cannot run on its compute nodes: CMakePresets.json)
#                               # (source scripts/stampede3_env.sh first; on a compute node)
#                               # Lonestar6: ls6-cpu-debug, ls6-cpu-release, ls6-cpu-ubsan
#                               # (plus ls6-cuda-ampere80 on gpu-a100 nodes)
#                               # (source scripts/ls6_env.sh first; on a compute node)
#                               # Vista: vista-cpu-debug, vista-cpu-release, vista-cpu-ubsan
#                               # (plus vista-cuda-hopper90 on gh nodes)
#                               # (source scripts/vista_env.sh first; on a compute node)
set -euo pipefail
cd "$(dirname "$0")/.."
# Apple ships Bash 3 without associative arrays. Run the Serial suite directly.
if [[ "$(uname -s)" == Darwin ]]; then
  jobs=$(getconf _NPROCESSORS_ONLN)
  cmake --preset macos
  cmake --build --preset macos -j"$jobs"
  ctest --preset macos -j"$jobs" 2>&1 | tee build/macos.test.log
  exit 0
fi
# Build jobs: every core. TACC sets OMP_NUM_THREADS=1, which nproc obeys.
jobs=$(env -u OMP_NUM_THREADS nproc)
presets="cpu-debug cpu-release cpu-asan"
host="$(hostname -f 2>/dev/null || hostname)"
if [[ "${host}" == *.stampede3.tacc.utexas.edu ]]; then
  presets="s3-cpu-debug s3-cpu-release s3-cpu-ubsan"
elif [[ "${host}" == *.ls6.tacc.utexas.edu ]]; then
  presets="ls6-cpu-debug ls6-cpu-release ls6-cpu-ubsan"
  # gpu-a100 nodes: the A100 too
  if command -v nvidia-smi > /dev/null && nvidia-smi -L > /dev/null 2>&1; then
    presets="${presets} ls6-cuda-ampere80"
  fi
elif [[ "${host}" == *.vista.tacc.utexas.edu ]]; then
  presets="vista-cpu-debug vista-cpu-release vista-cpu-ubsan"
  # gh nodes: the H200 too
  if command -v nvidia-smi > /dev/null && nvidia-smi -L > /dev/null 2>&1; then
    presets="${presets} vista-cuda-hopper90"
  fi
elif command -v nvidia-smi > /dev/null && nvidia-smi -L > /dev/null 2>&1 && [ -x /usr/local/cuda-13.1/bin/nvcc ]; then
  cmake -P cmake/FetchKokkosSource.cmake > /dev/null  # nvcc_wrapper for the CUDA preset
  presets="${presets} cuda-ampere86"
fi
# Build each preset in turn (each build uses every core), then run the test suites of all
# presets at the same time, the cores split between them (each case runs 2 OpenMP threads).
for preset in ${presets}; do
  echo "== ${preset}: build"
  [ -d "build/${preset}" ] || cmake --preset "${preset}" > /dev/null
  cmake --build --preset "${preset}" -j"${jobs}" > "build/${preset}.build.log" 2>&1 || {
    grep -E "error|FAILED" "build/${preset}.build.log" | head -20
    echo "build failed: ${preset} (full log: build/${preset}.build.log)"
    exit 1
  }
done
n=$(echo ${presets} | wc -w)
test_jobs=$(( jobs / n > 1 ? jobs / n : 1 ))
# A GPU preset's suite: one ctest per GPU, each seeing only its own device (CUDA_VISIBLE_DEVICES) and taking every
# G-th test, at most 6 at a time per GPU. Kokkos puts every process of one ctest on the same device (its random mapping
# is seeded by the process id, and nearby ids give the same device): on Lonestar6's three A100s all tests went to one
# card and 28 ran out of its memory (2026-12-10); and a GPU time-sliced among 10 processes starved the braced frame's
# 20,000 small Krylov iterations past their 600 s (50 s alone).
gpu_suite() {  # <preset> <jobs>: the suite split over the GPUs; the logs build/<preset>.gpu<k>.test.log
  local preset=$1 jobs_=$2 devices g k per rc=0
  devices=${CUDA_VISIBLE_DEVICES:-$(nvidia-smi -L | awk '{printf "%s%d", (NR > 1 ? "," : ""), NR - 1}')}
  IFS=, read -r -a gpus <<< "${devices}"
  g=${#gpus[@]}
  per=$(( jobs_ / g )); per=$(( per > 6 ? 6 : (per < 1 ? 1 : per) ))
  local -a chunk
  # The fixture setups (io.make_fixtures) once, first: ctest adds a selected test's setup to every share, and three
  # shares writing the same fixture files at once corrupted them (2026-12-10). The shares then leave them out.
  local setups
  setups=$(ctest --preset "${preset}" --show-only=json-v1 2>/dev/null | python3 -c '
import json, sys
names = [t["name"] for t in json.load(sys.stdin)["tests"]
         if any(p["name"] == "FIXTURES_SETUP" for p in t.get("properties", []))]
print("|".join(n.replace(".", "[.]") for n in names))')
  rm -f "build/${preset}".gpu*.test.log
  local -a skip=()
  if [ -n "${setups}" ]; then
    skip=(-FS ".*" -E "^(${setups})\$")
    CUDA_VISIBLE_DEVICES=${gpus[0]} ctest --preset "${preset}" -R "^(${setups})\$" > "build/${preset}.gpu-setup.test.log" 2>&1 \
      || rc=1
  fi
  for k in $(seq 0 $(( g - 1 ))); do
    CUDA_VISIBLE_DEVICES=${gpus[$k]} ctest --preset "${preset}" -I "$(( k + 1 )),,${g}" -j"${per}" \
      "${skip[@]}" > "build/${preset}.gpu${k}.test.log" 2>&1 &
    chunk[$k]=$!
  done
  for k in $(seq 0 $(( g - 1 ))); do wait "${chunk[$k]}" || rc=1; done
  cat "build/${preset}".gpu*.test.log > "build/${preset}.test.log"
  # One summary line for the whole suite, as ctest's own.
  awk '/tests passed, .* tests failed out of/ { f += $4; t += $NF }
       END { printf "%d%% tests passed, %d tests failed out of %d\n", t ? int(100 * (t - f) / t) : 100, f, t }' \
    "build/${preset}".gpu*.test.log >> "build/${preset}.test.log"
  return ${rc}
}
declare -A pids
for preset in ${presets}; do
  echo "== ${preset}: test (log: build/${preset}.test.log)"
  case ${preset} in
    *cuda*) gpu_suite "${preset}" "${test_jobs}" &;;
    *) ctest --preset "${preset}" -j"${test_jobs}" > "build/${preset}.test.log" 2>&1 &;;
  esac
  pids[${preset}]=$!
done
failed=0
for preset in ${presets}; do
  if wait "${pids[${preset}]}"; then status=passed; else status=FAILED; failed=1; fi
  echo "== ${preset}: tests ${status}: $(grep -E "tests passed|tests failed" "build/${preset}.test.log" | tail -1)"
  [ "${status}" = passed ] || grep -m 20 -E "\*\*\*(Failed|Timeout|Exception)" "build/${preset}.test.log" || true
done
exit ${failed}
