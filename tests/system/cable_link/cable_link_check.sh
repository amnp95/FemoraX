#!/usr/bin/env bash
# Cables, links and yielding steel plates (schema 1.26; docs/design.md, "Cables, links and yielding steel") in a whole model
# (make_model.py: a steel panel with stays, a block on dampers and bearings, a cable bridge whose hangers go slack), loaded
# statically, then shaken with Newmark, through the converter and FemoraX against stored runs of OpenSees 7c26b36: the
# displacements of the recorded nodes, the tension of every cable (localForce3D) and the end forces of every link (force3D),
# within TOL of their peaks. The OpenSees runs have the shells' rotary inertia as nodal masses (--rotary). Then 0.4 s of it
# explicit (20 us a step) against Newmark at 0.5 ms, within 0.5 %: Newmark's error. (Over the whole run Newmark is 5 % off at the
# 2.5 ms of the OpenSees comparison, 0.2 % at 0.5 ms and 0.03 % at 0.25 ms in the panel; halving the explicit step moves it by 1e-5.)
#
# Regenerate the references with OpenSees 7c26b36: make_model.py run --rotary; make_model.py forces --rotary --forces;
# <OpenSees.sh> model.tcl in each; copy run/solid.txt, run/bridge.txt and forces/{cables,links,small}.txt as opensees_*, the
# element tags that make_model.py prints as tags.txt, and the Tcls' sha256 (`sha256sum run/model.tcl plain/model.tcl`, plain
# without options) as tcl.sha256, to tests/reference/data/system/cable_link/.
# T_END: the comparison with OpenSees stops there and the explicit one at half of it (GPUs, slow in many small solves).
#   tests/system/cable_link/cable_link_check.sh <femorax> <python> <work dir> [TOL [T_END]]
set -euo pipefail
FX=$1; PY=$2; W=$3; TOL=${4:-1e-9} T_END=${5:-}
HERE=$(cd "$(dirname "$0")" && pwd)
DATA=$HERE/../../reference/data/system/cable_link
rm -rf "$W"
mkdir -p "$W"
cd "$W"
"$PY" "$HERE/make_model.py" plain > /dev/null
"$PY" "$HERE/make_model.py" run --rotary > /dev/null
if ! sha256sum --quiet -c "$DATA/tcl.sha256"; then
  echo "cable_link: the stored references are out of date (a Tcl changed); regenerate them"
  exit 1
fi
HALF=0.4
if [ -n "$T_END" ]; then
  # The record keeps its shape (--t-end would taper it earlier): only the loop over the steps ends sooner.
  "$PY" - plain/model.tcl "$T_END" <<'PY'
import re
import sys

text, n = re.subn(r"\[getTime\] < [0-9.]+", f"[getTime] < {float(sys.argv[2]) - 1.25e-3:.6f}", open(sys.argv[1]).read())
assert n == 1
open(sys.argv[1], "w").write(text)
PY
  HALF=$("$PY" -c "print(0.5 * $T_END)")
fi
"$PY" "$HERE/make_model.py" fine --t-end "$HALF" --dt 5.0e-4 > /dev/null
cp -r fine explicit
for run in plain fine explicit; do
  (
    cd "$run"
    "$PY" "$HERE/../femora_example/tcl_to_femorax.py" model.tcl m.femorax.h5 --responses "disp force3D localForce3D stress3D6" --solver-max-iterations 20000 \
      $([ "$run" = explicit ] && echo "--explicit 2.0e-5") > conv.log
    "$FX" check m.femorax.h5 > check.log || { cat check.log; exit 1; }
    OMP_NUM_THREADS=4 "$FX" run m.femorax.h5 > run.log 2>&1 || { cat run.log; exit 1; }
  ) &
  pids="${pids:-} $!"
done
for p in $pids; do wait "$p"; done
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
    print(f"== cables, links, steel, {what}: {d:.2e} of the peak {np.abs(ref).max():.4g} (bound {bound:g}){'' if good else ' FAILED'}")
    ok &= good


def displacements(path):
    s, b = np.loadtxt(path.format("solid")), np.loadtxt(path.format("bridge"))
    times, s = s[:, 0], s[:, 1:].reshape(len(s), 3, 6)
    return {"times": times, "panel": s[:, :2, :3], "panel's rotations": s[:, :2, 3:], "block": s[:, 2, :3], "block's rotations": s[:, 2, 3:],
            "bridge": b[:, 1:]}


reference, implicit, fine, explicit = (
    displacements(p) for p in (data + "/opensees_{}.txt", "plain/{}.txt", "fine/{}.txt", "explicit/{}.txt"))
times = [m.pop("times") for m in (reference, implicit, fine, explicit)]
n = len(times[1])
assert n > 50 and np.abs(times[0][:n] - times[1]).max() < 1e-9
for what, r in reference.items():
    report(what, r[:n], implicit[what], tol)
tags = {line.split()[0]: np.array(line.split()[1:], dtype=int) for line in open(f"{data}/tags.txt")}
with h5py.File("plain/femorax.vtkhdf") as f:
    f = f["VTKHDF"]
    cells, written = f["CellData/eleTags"][()], f["Steps/Values"][()]
    local, glob, stress = (f["CellData/" + k][()].reshape(len(written), len(cells), -1) for k in ("localForce3D", "force3D", "stress3D6"))
for name, listed in tags.items():
    r = np.loadtxt(f"{data}/opensees_{name}.txt")
    r = r[r[:, 0] < times[1][-1] + 1e-9]
    at = [int(np.argmin(np.abs(written - t))) for t in r[:, 0]]
    assert np.abs(written[at] - r[:, 0]).max() < 1e-9, (written, r[:, 0])
    cell = np.searchsorted(cells, listed)
    r = r[:, 1:].reshape(len(at), len(listed), -1)
    if name == "cables":  # the axial force
        ok &= bool(np.array_equal(local[:, cell, 6], -local[:, cell, 0]) and np.count_nonzero(local[:, cell][:, :, [1, 2, 3, 4, 5]]) == 0)
        report("the cables' tension", r[..., 0], local[at][:, cell, 6], tol)
        slack = np.count_nonzero(local[:, cell[4:], 6] == 0.0)
        ok &= slack > 0
        print(f"== {slack} of {local[:, cell[4:], 6].size} recorded forces of the bridge's cables are zero (slack)")
    else:  # 6 values a node, or 3
        components = [0, 1, 2, 6, 7, 8] if r.shape[2] == 6 else list(range(12))
        mine = glob[at][:, cell][..., components]
        force = [i for i, c in enumerate(components) if c % 6 < 3]
        report(f"the links' forces ({name})", r[..., force], mine[..., force], tol)
        if len(components) == 12:
            moment = [i for i in range(12) if i % 6 > 2]
            report(f"the links' moments ({name})", r[..., moment], mine[..., moment], tol)
ok &= bool(np.all(stress == 0.0))  # a solid's response: none here
at = np.searchsorted(times[3], times[2] - 1e-6)  # both record every step
same = at < len(times[3])
assert np.abs(times[3][at[same]] - times[2][same]).max() < 1e-9 and np.count_nonzero(~same) <= 1
for what, r in fine.items():
    report(f"{what}, explicit against implicit", r[same], explicit[what][at[same]], 5e-3)
sys.exit(0 if ok else 1)
PY
echo "cable_link: ok"
