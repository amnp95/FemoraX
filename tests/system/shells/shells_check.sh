#!/usr/bin/env bash
# FourNodeShell and ThreeNodeShell (schema 1.24; docs/design.md, "Shells") in a whole model: a wall-and-slab building of both
# shells on elastic soil (make_building.py: skew cells, three sections, -local), loaded statically, then shaken with Newmark
# and Rayleigh damping, through the converter and FemoraX against stored runs of OpenSees 7c26b36: the displacements and
# rotations of six nodes, the roof's accelerations (within TOL), and the shells' section forces (shellForce8) against the mean
# of OpenSees' values at the Gauss points (within TOL). The OpenSees runs have the shells' rotary inertia as nodal masses
# (--rotary; FemoraX's shells have it of their own): without them OpenSees' peaks move by 5e-4 (translations) and 1e-3.
#
# Regenerate the references with OpenSees 7c26b36: make_building.py run --rotary; make_building.py forces --rotary --forces;
# <OpenSees.sh> building.tcl in each; copy run/disp.txt, run/accel.txt, forces/forces4.txt and forces/forces3.txt as
# opensees_*, and the Tcls' sha256 (`sha256sum run/building.tcl plain/building.tcl`, plain without options) as tcl.sha256, to
# tests/reference/data/system/shells/.
#   tests/system/shells/shells_check.sh <femorax> <python> <work dir> [TOL]
set -euo pipefail
FX=$1; PY=$2; W=$3; TOL=${4:-1e-9}
HERE=$(cd "$(dirname "$0")" && pwd)
DATA=$HERE/../../reference/data/system/shells
rm -rf "$W"
mkdir -p "$W"
cd "$W"
"$PY" "$HERE/make_building.py" plain > /dev/null
"$PY" "$HERE/make_building.py" run --rotary > /dev/null
if ! sha256sum --quiet -c "$DATA/tcl.sha256"; then
  echo "shells: the stored references are out of date (a Tcl changed); regenerate them"
  exit 1
fi
cd plain
"$PY" "$HERE/../femora_example/tcl_to_femorax.py" building.tcl m.femorax.h5 --responses "disp shellForce8 stress3D6" > conv.log
"$FX" check m.femorax.h5 > check.log || { cat check.log; exit 1; }
OMP_NUM_THREADS=8 "$FX" run m.femorax.h5 > run.log 2>&1 || { cat run.log; exit 1; }
cd ..
"$PY" - "$DATA" "$TOL" <<'PY'
import sys

import h5py
import numpy as np

data, tol = sys.argv[1], float(sys.argv[2])
ok = True


def report(what, ref, run, bound):
    global ok
    assert ref.shape == run.shape, (what, ref.shape, run.shape)
    d = np.abs(run - ref).max() / np.abs(ref).max()
    good = bool(d <= bound)
    print(f"== shells, {what}: {d:.2e} of the peak {np.abs(ref).max():.4g} (bound {bound:g}){'' if good else ' FAILED'}")
    ok &= good


disp, run = np.loadtxt(f"{data}/opensees_disp.txt"), np.loadtxt("plain/disp.txt")
assert np.abs(disp[:, 0] - run[:, 0]).max() < 1e-9
a, b = disp[:, 1:].reshape(-1, 6, 6), run[:, 1:].reshape(-1, 6, 6)
report("displacements", a[..., :3], b[..., :3], tol)
report("rotations", a[..., 3:], b[..., 3:], tol)
report("the roof's accelerations", np.loadtxt(f"{data}/opensees_accel.txt")[:, 1:], np.loadtxt("plain/accel.txt")[:, 1:], tol)
with h5py.File("plain/femorax.vtkhdf") as f:
    f = f["VTKHDF"]
    tags, times = f["CellData/eleTags"][()], f["Steps/Values"][()]
    forces = f["CellData/shellForce8"][()].reshape(len(times), len(tags), 8)
    stress = f["CellData/stress3D6"][()].reshape(len(times), len(tags), 6)
    kinds = f["Types"][()]
shell = (kinds == 9) | (kinds == 5)
ok &= bool(np.all(forces[:, ~shell] == 0.0) and np.all(stress[:, shell] == 0.0) and np.any(stress[:, ~shell] != 0.0))
print(f"== shells: {np.count_nonzero(kinds == 9)} quads, {np.count_nonzero(kinds == 5)} triangles, {np.count_nonzero(~shell)} bricks")
for points, name in ((4, "FourNodeShell"), (3, "ThreeNodeShell")):
    text = f"{data}/opensees_forces{points}.txt"
    listed = np.array(open(text).readline().split()[1:], dtype=int)  # the element tags, added when the file was stored
    r = np.loadtxt(text)
    at = [int(np.argmin(np.abs(times - t))) for t in r[:, 0]]
    assert np.abs(times[at] - r[:, 0]).max() < 1e-9, (times, r[:, 0])
    r = r[:, 1:].reshape(len(at), len(listed), points, 8).mean(axis=2)
    mine = forces[at][:, np.searchsorted(tags, listed)]
    for what, part in (("membrane forces", slice(0, 3)), ("moments", slice(3, 6)), ("transverse shears", slice(6, 8))):
        report(f"{name} {what}", r[..., part], mine[..., part], tol)
sys.exit(0 if ok else 1)
PY
echo "shells: ok"
