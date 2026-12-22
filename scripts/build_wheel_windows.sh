#!/usr/bin/env bash
# Build and test the femorax CPU wheel on Windows x86-64 (docs/release.md), from Git for Windows'
# bash:
#
#   bash -o igncr scripts/build_wheel_windows.sh <work dir>
#
# Needs Visual Studio 2022 (the C++ workload; CMake's Visual Studio generator finds it, so no
# developer prompt), CMake 3.25 or newer, a Python 3.9+ (PYTHON, default: python) and internet
# access. The dependencies are built by scripts/wheel_deps.sh with the static MSVC runtime; the
# wheel holds femorax.exe and HDF5's DLL (thread-safe HDF5 is a DLL on Windows), and needs nothing
# else outside Windows. Kokkos is fetched by CMake (its pin). The wheel goes to <work dir>/dist,
# the logs to <work dir>/logs; a second run reuses the built dependencies. `-o igncr` lets bash run
# a checkout whose scripts have CRLF line ends.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
W=$(mkdir -p "${1:?usage: build_wheel_windows.sh <work dir>}" && cd "$1" && pwd)
case "$(uname -s)" in MINGW* | MSYS* | CYGWIN*) ;; *) echo "run this with Git for Windows' bash" >&2; exit 1 ;; esac
PY=${PYTHON:-python}
JOBS=${JOBS:-${NUMBER_OF_PROCESSORS:-4}}
mkdir -p "$W/dist" "$W/logs"

echo "== dependencies in $W/deps (zlib, HDF5, Eigen; about 10 minutes the first time)"
JOBS=$JOBS bash -o igncr "$ROOT/scripts/wheel_deps.sh" "$W/deps" > "$W/deps.defines"
DEFINES=()
while IFS= read -r line; do DEFINES+=("-Ccmake.define.${line%$'\r'}"); done < "$W/deps.defines"

echo "== build tools in $W/tools"
if [ ! -x "$W/tools/Scripts/python.exe" ]; then
  "$PY" -m venv "$W/tools"
  "$W/tools/Scripts/python.exe" -m pip install -q --upgrade pip
fi

echo "== femorax wheel (log: $W/logs/femorax.log)"
rm -rf "$W/raw" && rm -f "$W"/dist/femorax-*.whl
CMAKE_BUILD_PARALLEL_LEVEL=$JOBS "$W/tools/Scripts/python.exe" -m pip wheel "$(cygpath -w "$ROOT")" --no-deps \
  -w "$(cygpath -w "$W/raw")" -Cbuild-dir="$(cygpath -m "$W/build-femorax")" "${DEFINES[@]}" \
  > "$W/logs/femorax.log" 2>&1 || { tail -40 "$W/logs/femorax.log"; exit 1; }
cp "$W"/raw/femorax-*.whl "$W/dist/"
WHL=$(ls "$W"/dist/femorax-*.whl)
echo "wheel: $WHL"

echo "== checks (log: $W/logs/test.log)"
checks() {
  rm -rf "$W/test" && "$PY" -m venv "$W/test"
  local VPY="$W/test/Scripts/python.exe"
  "$VPY" -m pip install -q "$(cygpath -w "$WHL")" numpy h5py
  EXE=$("$VPY" -c "import femorax; print(femorax.executable())")
  echo "program: $EXE"
  echo "-- files next to it:"; ls "$(dirname "$(cygpath -u "$EXE")")"
  # HDF5's license notice goes with hdf5.dll (src/app/CMakeLists.txt).
  grep -q "HDF5 (Hierarchical Data Format 5)" "$(dirname "$(cygpath -u "$EXE")")/HDF5_COPYING.txt"
  # Only Windows' own libraries and the wheel's bin folder: PATH cut down to System32.
  echo "-- runs with PATH = System32 only:"
  PATH="/c/Windows/System32" "$(cygpath -u "$EXE")" --version
  "$W/test/Scripts/femorax.exe" --version
  "$VPY" -m femorax info
  "$VPY" "$ROOT/schema/v0/make_example.py" "$(cygpath -w "$W/test/models")"
  cd "$W/test/models"
  for m in *.femorax.h5; do
    "$W/test/Scripts/femorax.exe" check "$m"
    "$W/test/Scripts/femorax.exe" run "$m"
  done
  echo "ALL CHECKS PASSED"
}
# A subshell with its own set -e, not in an || list (where bash would ignore set -e).
set +e; (set -e; checks) > "$W/logs/test.log" 2>&1; rc=$?; set -e
if [ "$rc" -ne 0 ]; then tail -30 "$W/logs/test.log"; echo "checks failed: $W/logs/test.log" >&2; exit 1; fi
tail -3 "$W/logs/test.log"
echo "done: $WHL"
