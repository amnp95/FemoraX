#!/bin/bash
# scripts/build.sh <preset> [jobs]: configure once, build, print only what went wrong (all of it: build/<preset>.log)
cd "$(dirname "$0")/.." && source scripts/vista_env.sh || exit 1
preset=${1:?preset}; jobs=${2:-16}; log=build/$preset.log; mkdir -p build
{ [ -f "build/$preset/build.ninja" ] || cmake --preset "$preset" -DFETCHCONTENT_SOURCE_DIR_KOKKOS=$FW_KOKKOS_SOURCE; } > "$log" 2>&1 && cmake --build "build/$preset" -j "$jobs" >> "$log" 2>&1
code=$?
[ $code = 0 ] || grep -nE "error|Error" "$log" | cut -c1-300 | head -12
echo "build $preset: exit $code"
exit $code
