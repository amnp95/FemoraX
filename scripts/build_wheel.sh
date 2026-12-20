#!/usr/bin/env bash
# Build the femorax CPU wheel inside a manylinux_2_28 container, so the wheel runs on most Linux
# machines (glibc 2.28 and newer; docs/release.md):
#
#   apptainer exec --cleanenv manylinux_2_28_<arch>.sif scripts/build_wheel.sh <work dir>
#
# The dependencies are built by scripts/wheel_deps.sh into <work dir>/deps (reused by later
# runs); the repaired wheel goes to <work dir>/dist. Kokkos is fetched by CMake (its pin).
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
W=$(mkdir -p "${1:?usage: build_wheel.sh <work dir>}" && cd "$1" && pwd)
JOBS=${JOBS:-$(nproc)}
PY=${PY:-/opt/python/cp312-cp312/bin/python}
mkdir -p "$W/dist"

JOBS=$JOBS "$ROOT/scripts/wheel_deps.sh" "$W/deps" > "$W/deps.defines"
DEFINES=()
while IFS= read -r line; do DEFINES+=("-Ccmake.define.$line"); done < "$W/deps.defines"

rm -rf "$W/raw" && rm -f "$W"/dist/femorax-*.whl
CMAKE_BUILD_PARALLEL_LEVEL=$JOBS "$PY" -m pip wheel "$ROOT" --no-deps -w "$W/raw" \
  -Cbuild-dir="$W/build-femorax" "${DEFINES[@]}"
auditwheel repair --plat "$AUDITWHEEL_PLAT" -w "$W/dist" "$W"/raw/femorax-*.whl
# OpenMP must be linked in (scripts/wheel_deps.sh), never the image's shared GCC 8 libgomp.
if unzip -l "$W"/dist/femorax-*.whl | grep -q libgomp; then echo "a shared libgomp was bundled" >&2; exit 1; fi
auditwheel show "$W"/dist/femorax-*.whl
