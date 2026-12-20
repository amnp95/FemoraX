#!/usr/bin/env bash
# Build and test the femorax CPU wheel on an Apple Silicon Mac (docs/release.md):
#
#   scripts/build_wheel_macos.sh <work dir>
#
# Needs only Xcode's command-line tools (xcode-select --install), python3 and internet access;
# nothing from Homebrew or Conda. The dependencies are built by scripts/wheel_deps.sh for macOS
# 11 and newer and linked statically, so the wheel needs only the system's libraries. Kokkos is
# fetched by CMake (its pin). The wheel goes to <work dir>/dist, the logs to <work dir>/logs; a
# second run reuses the built dependencies.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
W=$(mkdir -p "${1:?usage: build_wheel_macos.sh <work dir>}" && cd "$1" && pwd)
[ "$(uname -s)-$(uname -m)" = "Darwin-arm64" ] || { echo "an Apple Silicon Mac is needed" >&2; exit 1; }
export MACOSX_DEPLOYMENT_TARGET=11.0
JOBS=${JOBS:-$(sysctl -n hw.ncpu)}
mkdir -p "$W/dist" "$W/logs"

echo "== build tools (CMake, Ninja) in $W/tools"
if [ ! -x "$W/tools/bin/cmake" ]; then
  python3 -m venv "$W/tools"
  "$W/tools/bin/pip" install -q --upgrade pip "cmake>=3.25,<5" ninja
fi
export PATH="$W/tools/bin:$PATH"

echo "== dependencies in $W/deps (HDF5, Eigen, OpenMP; about 10 minutes the first time)"
JOBS=$JOBS "$ROOT/scripts/wheel_deps.sh" "$W/deps" > "$W/deps.defines"
DEFINES=()
while IFS= read -r line; do DEFINES+=("-Ccmake.define.$line"); done < "$W/deps.defines"

echo "== femorax wheel (log: $W/logs/femorax.log)"
rm -rf "$W/raw" && rm -f "$W"/dist/femorax-*.whl
CMAKE_BUILD_PARALLEL_LEVEL=$JOBS "$W/tools/bin/python" -m pip wheel "$ROOT" --no-deps -w "$W/raw" \
  -Cbuild-dir="$W/build-femorax" "${DEFINES[@]}" \
  > "$W/logs/femorax.log" 2>&1 || { tail -40 "$W/logs/femorax.log"; exit 1; }
cp "$W"/raw/femorax-*.whl "$W/dist/"
WHL=$(ls "$W"/dist/femorax-*.whl)
echo "wheel: $WHL"

echo "== checks (log: $W/logs/test.log)"
checks() {
  rm -rf "$W/test" && python3 -m venv "$W/test"
  "$W/test/bin/pip" install -q "$WHL" numpy h5py
  EXE=$("$W/test/bin/python" -c "import femorax; print(femorax.executable())")
  echo "program: $EXE"
  echo "-- libraries (only /usr/lib and /System are allowed):"
  otool -L "$EXE"
  if otool -L "$EXE" | tail -n +2 | grep -v -E "^[[:space:]]+(/usr/lib/|/System/)"; then
    echo "FAIL: the program needs a library outside the system"; return 1
  fi
  echo "-- minimum macOS:"; otool -l "$EXE" | grep -A3 LC_BUILD_VERSION | grep minos
  "$W/test/bin/femorax" --version
  "$W/test/bin/python" -m femorax info
  "$W/test/bin/python" "$ROOT/schema/v0/make_example.py" "$W/test/models"
  cd "$W/test/models"
  for m in *.femorax.h5; do
    "$W/test/bin/femorax" check "$m"
    OMP_NUM_THREADS=4 "$W/test/bin/femorax" run "$m"
  done
  echo "ALL CHECKS PASSED"
}
# A subshell with its own set -e, not in an || list (where bash would ignore set -e).
set +e; (set -e; checks) > "$W/logs/test.log" 2>&1; rc=$?; set -e
if [ "$rc" -ne 0 ]; then tail -30 "$W/logs/test.log"; echo "checks failed: $W/logs/test.log" >&2; exit 1; fi
tail -3 "$W/logs/test.log"
echo "done: $WHL"
