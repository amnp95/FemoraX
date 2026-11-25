#!/usr/bin/env bash
# Femora's SteelConcentricallyBracedFrame3D example (examples/buildings/
# steel_concentrically_braced_frame_3d.py: earthquake, nonlinear; 5 storeys, 3 x 3 bays, 200
# nonlinearBeamColumn with W-shape fiber sections of 160 Steel01 fibers, 40 trussSection braces,
# rigid diaphragms with floor-mass nodes, a gravity stage of nodal loads with loadConst, the
# global rayleigh command, the Kobe record, Newmark with Newton) through the converter and
# FemoraX, against OpenSees 955ceb0's run of the same Tcl. The stored Tcl is Femora's export with
# the results folder made relative and the run cut to its first 10 s (the first yielding is at
# 5.4 s); the stored reference holds four nodes' displacements and the roof node's acceleration
# (extract_histories.py). Regenerate:
#   cd <dir> && cp tests/reference/data/system/femora_frame/model.tcl . && <OpenSees.sh> model.tcl
#   python tests/system/femora_frame/extract_histories.py results/response0.vtkhdf \
#          tests/reference/data/system/femora_frame/opensees_nodes.txt
# Before any member yields the two programs agree to rounding; after, within the force beams'
# element tolerance (Femora's -iter 10 1e-12; docs/deviations.md).
#   tests/system/femora_frame/frame_check.sh <femorax> <python> <work dir> [tolerance after yielding]
set -euo pipefail
FX=$1; PY=$2; W=$3; TOL=${4:-1e-6}
HERE=$(cd "$(dirname "$0")" && pwd)
DATA=$HERE/../../reference/data/system/femora_frame
rm -rf "$W"; mkdir -p "$W"; cd "$W"
"$PY" "$HERE/../femora_example/tcl_to_femorax.py" "$DATA/model.tcl" frame.femorax.h5 --responses "disp accel"
OMP_NUM_THREADS=2 "$FX" run frame.femorax.h5 --quiet > frame.log 2>&1 || { cat frame.log; exit 1; }
"$PY" "$HERE/extract_histories.py" femorax.vtkhdf femorax_nodes.txt
# Every element of the frame is a beam or a brace: VTK_LINE (3), as OpenSees' recorder writes them.
"$PY" -c 'import h5py, sys; t = h5py.File("femorax.vtkhdf", "r")["VTKHDF/Types"][...]; sys.exit(0 if len(t) == 240 and (t == 3).all() else "VTK cell types of the frame: " + str(set(t.tolist())))'
"$PY" - "$DATA/opensees_nodes.txt" femorax_nodes.txt "$TOL" <<'PY'
import sys
import numpy as np
o, f, tol = np.loadtxt(sys.argv[1]), np.loadtxt(sys.argv[2]), float(sys.argv[3])
assert open(sys.argv[1]).readline() == open(sys.argv[2]).readline(), "the two files name different nodes"
o = o[int(np.argmin(np.abs(o[:, 0] - f[0, 0]))):]   # OpenSees also records the stage's start
assert o.shape == f.shape, (o.shape, f.shape)
assert np.abs(o[:, 0] - f[:, 0]).max() < 1e-9
ok = True
for name, cols in (("displacements", slice(1, 13)), ("roof acceleration", slice(13, 16))):
    d = np.abs(o[:, cols] - f[:, cols]).max(axis=1) / np.abs(o[:, cols]).max()
    early = o[:, 0] < 5.0
    print(f"== Femora's braced frame, {name}, FemoraX against OpenSees: {d[early].max():.2e} of the peak "
          f"{np.abs(o[:, cols]).max():.3e} before 5 s, {d.max():.2e} over the {len(d)} steps")
    ok &= d[early].max() <= 1e-9 and d.max() <= tol * (100.0 if cols.start == 13 else 1.0)
sys.exit(0 if ok else 1)
PY
echo "femora frame: ok"
