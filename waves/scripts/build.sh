#!/bin/bash
# scripts/build.sh <preset>: configures (once) and builds; the errors only on the screen, everything in build/<preset>.log
cd "$(dirname "$0")/.." && source scripts/vista_env.sh && p=$1
[ -f build/$p/build.ninja ] || cmake --preset $p -DFETCHCONTENT_SOURCE_DIR_KOKKOS=$FW_KOKKOS_SOURCE > build/$p.log 2>&1
cmake --build --preset $p -j ${2:-40} >> build/$p.log 2>&1; r=$?
[ $r -ne 0 ] && grep -n "error" build/$p.log | cut -c1-230 | tail -${3:-14}
echo "build $p: exit $r"; exit $r
