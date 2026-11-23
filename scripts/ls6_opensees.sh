#!/usr/bin/env bash
# The OpenSees reference build on Lonestar6 (TACC; AMD EPYC 7763, x86-64), with GCC: the serial
# OpenSees at the pinned commit and the reference drivers of tests/reference, in
# build/reference-ls6. Run on a compute node:
#
#   scripts/ls6_opensees.sh
#
# The counterpart of scripts/ls6_opensees.sh, with what Lonestar6 has: GCC 13.2 and gfortran,
# Intel's MKL for BLAS and LAPACK (sequential, LP64, the gfortran interface) and the system's Tcl
# 8.6 (/usr/include/tcl.h, /usr/lib64/libtcl8.6.so). ../OpenSees is read only; everything is built
# in build/reference-ls6, so the other machines' reference builds on the shared /work are
# untouched. -ffp-contract=off: generic x86-64 has no FMA, so the flag changes nothing here; it
# is kept so the three GCC reference builds use the same flags.
#
# It also writes build/reference-ls6/OpenSees.sh, a launcher that starts OpenSees with the
# library paths it was built with, so it runs from any environment.
set -euo pipefail
cd "$(dirname "$0")/.."
export LMOD_PAGER=cat
module load gcc/13.2.0 > /dev/null 2>&1
module load mkl/24.1 cmake/4.1.1 hdf5/1.14.6 eigen/3.4.0 ninja/1.12.1 python/3.12.11 > /dev/null 2>&1
module unload xalt > /dev/null 2>&1
unset LD_PRELOAD OMP_NUM_THREADS
for m in gcc/13.2.0 mkl/24.1 cmake/4.1.1 hdf5/1.14.6 eigen/3.4.0; do
  module is-loaded "$m" || { echo "ls6_opensees.sh: module $m did not load" >&2; exit 1; }
done
[ -f /usr/include/tcl.h ] && [ -f /usr/lib64/libtcl8.6.so ] && [ -f /usr/share/tcl8.6/init.tcl ] || {
  echo "ls6_opensees.sh: the system's Tcl 8.6 (tcl.h, libtcl8.6.so, init.tcl) was not found" >&2
  exit 1
}
N=$TACC_MKL_LIB
MKL="$N/libmkl_gf_lp64.so;$N/libmkl_sequential.so;$N/libmkl_core.so"
B=build/reference-ls6
FP="-ffp-contract=off"

CC=gcc CXX=g++ FC=gfortran cmake -S tests/reference -B "$B" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_FLAGS="$FP -Wno-error=implicit-int -Wno-error=implicit-function-declaration" \
  -DCMAKE_CXX_FLAGS="$FP" -DCMAKE_Fortran_FLAGS="$FP" \
  -DHDF5_ROOT="$TACC_HDF5_DIR" -DCMAKE_PREFIX_PATH="$TACC_EIGEN_DIR" \
  -DLAPACK_LIBRARIES="$MKL" -DBLAS_LIBRARIES="$MKL" \
  -DTCL_INCLUDE_PATH=/usr/include -DTCL_LIBRARY=/usr/lib64/libtcl8.6.so > "$B.configure.log" 2>&1 || {
  tail -20 "$B.configure.log"; exit 1; }
cmake --build "$B" -j"$(nproc)" > "$B.build.log" 2>&1 || { grep -E " error|FAILED" "$B.build.log" | head -20; exit 1; }

cat > "$B/OpenSees.sh" <<EOT
#!/usr/bin/env bash
# Written by scripts/ls6_opensees.sh: OpenSees with the library paths of its build.
export LD_LIBRARY_PATH="$LD_LIBRARY_PATH"
export TCL_LIBRARY=/usr/share/tcl8.6
unset LD_PRELOAD
exec "$PWD/$B/opensees/OpenSees" "\$@"
EOT
chmod +x "$B/OpenSees.sh"
echo "OpenSees: $PWD/$B/OpenSees.sh; drivers: $PWD/$B/drivers/"
