#!/usr/bin/env bash
# FourNodeTetrahedron and TenNodeTetrahedron (schema 1.23; docs/design.md, "Tetrahedra").
# 1. A shaken elastic layer against its exact solution, with bricks and both tetrahedra (wave.py; no other program).
# 2. Soil boxes of tetrahedra (make_tets.py: gravity, the switch to the soil's own law, shaking; both Tcl names of each
#    element) through the converter and FemoraX, against stored runs of OpenSees 7c26b36 of the same Tcl: the displacements
#    and accelerations of the box's axis, and for the 4-node element the VTKHDF file of the whole box: mesh and displacements
#    against OpenSees' file, the stresses against its element recorder (its VTKHDF files have zeros for the stresses of
#    tetrahedra, and no cell type for the 10-node ones). Elastic boxes within TOL; boxes that yield
#    within YTOL (displacements) and 100 YTOL (accelerations), about ten times what OpenSees' own runs differ by when only
#    its linear solver changes (UmfPack to BandGeneral: 5e-10 and 6e-8; docs/deviations.md, "Tetrahedra").
#
# Regenerate the references with OpenSees at 7c26b36 or later (older ones have the wrong 10-node element): make the boxes as
# below, <OpenSees.sh> tets.tcl in each folder; copy disp.txt, accel.txt and tet4_elastic's box.vtkhdf as opensees_<case>_*,
# and the Tcls' sha256 as tcl.sha256, to tests/reference/data/system/tetrahedra/. tet4_elastic's stress.txt comes from a
# second run with its line `recorder vtkhdf ...` replaced by
#   recorder Element -file stress.txt -precision 17 -time -dT 0.05 -ele 1 2 ... 72 stresses
#   tests/system/tetrahedra/tets_check.sh <femorax> <python> <work dir> [TOL] [YTOL]
set -euo pipefail
FX=$1; PY=$2; W=$3; TOL=${4:-1e-12}; YTOL=${5:-5e-9}
HERE=$(cd "$(dirname "$0")" && pwd)
DATA=$HERE/../../reference/data/system/tetrahedra
rm -rf "$W"
mkdir -p "$W"
cd "$W"
OMP_NUM_THREADS=4 "$PY" "$HERE/wave.py" "$FX" wave --check
"$PY" "$HERE/make_tets.py" tet4_elastic --nodes 4 --soil elastic > /dev/null
"$PY" "$HERE/make_tets.py" tet10_elastic --nodes 10 --soil elastic > /dev/null
"$PY" "$HERE/make_tets.py" tet4_sand --nodes 4 --soil sand > /dev/null
"$PY" "$HERE/make_tets.py" tet10_clay --nodes 10 --soil clay --dt 0.01 --until 0.34 > /dev/null
if ! sha256sum --quiet -c "$DATA/tcl.sha256"; then
  echo "tetrahedra: the stored references are out of date (a Tcl changed); regenerate them"
  exit 1
fi
for c in tet4_elastic tet10_elastic tet4_sand tet10_clay; do
  (cd $c && "$PY" "$HERE/../femora_example/tcl_to_femorax.py" tets.tcl m.femorax.h5 > conv.log && "$FX" check m.femorax.h5 > check.log &&
     OMP_NUM_THREADS=4 "$FX" run m.femorax.h5 > run.log 2>&1) || { cat $c/*.log; exit 1; }
done
"$PY" - "$DATA" "$TOL" "$YTOL" <<'PY'
import sys

import h5py
import numpy as np

data, tol, ytol = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
ok = True


def report(what, ref, run, bound):
    global ok
    assert ref.shape == run.shape, (what, ref.shape, run.shape)
    d = np.abs(run - ref).max() / np.abs(ref).max()
    good = bool(d <= bound)
    print(f"== tetrahedra, {what}: {d:.2e} of the peak {np.abs(ref).max():.4g} (bound {bound:g}){'' if good else ' FAILED'}")
    ok &= good


for case in ("tet4_elastic", "tet10_elastic", "tet4_sand", "tet10_clay"):
    for resp in ("disp", "accel"):
        a, b = np.loadtxt(f"{data}/opensees_{case}_{resp}.txt"), np.loadtxt(f"{case}/{resp}.txt")
        assert np.abs(a[:, 0] - b[:, 0]).max() < 1e-9
        bound = tol if case.endswith("elastic") else ytol * (100 if resp == "accel" else 1)
        report(f"{case} {resp}", a[:, 1:], b[:, 1:], bound)
with h5py.File(f"{data}/opensees_tet4_elastic_box.vtkhdf") as a, h5py.File("tet4_elastic/femorax.vtkhdf") as b:
    a, b = a["VTKHDF"], b["VTKHDF"]
    for name in ("Connectivity", "Offsets", "Types", "Points", "CellData/eleTags", "PointData/nodeTags"):
        same = name in a and name in b and np.array_equal(a[name][()], b[name][()])
        print(f"== tetrahedra, tet4_elastic VTKHDF {name}: {'the same' if same else 'DIFFERENT'}")
        ok &= same
    report("tet4_elastic VTKHDF displacement", a["PointData/displacement"][()], b["PointData/displacement"][()], tol)
    stress = np.loadtxt(f"{data}/opensees_tet4_elastic_stress.txt")[:, 1:]
    report("tet4_elastic VTKHDF stress3D6", stress, b["CellData/stress3D6"][()].reshape(stress.shape), tol)
sys.exit(0 if ok else 1)
PY
echo "tetrahedra: ok"
