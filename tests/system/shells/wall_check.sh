#!/usr/bin/env bash
# Shells with a layered section of concrete and bars (schema 1.25; docs/design.md, "Shells") in a whole model: two reinforced
# concrete walls under a cyclic push (make_wall.py: one of quads, one of triangles; the concrete cracks on both sides, the
# cracks close, the bars yield) through the converter and FemoraX against a stored run of OpenSees 7c26b36: the
# displacements and rotations of three nodes of each wall at every step.
#   Newmark at 1 ms with ModifiedNewton -initial, as OpenSees (its other algorithms do not balance the quads' internal modes,
#     and Newton finds another answer for the triangles: past cracking a step of 1 ms has several): the displacements of the
#     triangles over the whole run and of the quads to 0.31 s within TOL of each wall's peak; the rotations, which only the
#     drilling stiffness holds where a shell has cracked, within 5 and 50 TOL. At 0.31 s one quad's modes have several stable
#     balances and the two programs take different ones (docs/deviations.md, "Shells"): within 5 % (rotations 20 %) to the end.
#   ExplicitDifference at 2e-5 s, the way FemoraX runs such models: the displacements within 1 % through the first push and 15 %
#     to the end. Steps of 5e-6 s say that both implicit runs are 3 to 6 % off by then: the answer of cracked concrete depends
#     on the time step.
#
# Regenerate the reference with OpenSees 7c26b36: make_wall.py run; <OpenSees.sh> wall.tcl in run (3 minutes); copy
# run/disp.txt as opensees_wall_disp.txt and `sha256sum run/wall.tcl` as wall.sha256 to tests/reference/data/system/shells/.
#   tests/system/shells/wall_check.sh <femorax> <python> <work dir> [TOL [END]]   (END: where the implicit run stops, s)
set -euo pipefail
FX=$1; PY=$2; W=$3; TOL=${4:-1e-6}; END=${5:-0.4}
HERE=$(cd "$(dirname "$0")" && pwd)
DATA=$HERE/../../reference/data/system/shells
rm -rf "$W"
mkdir -p "$W/implicit" "$W/explicit"
cd "$W"
"$PY" "$HERE/make_wall.py" run > /dev/null
if ! sha256sum --quiet -c "$DATA/wall.sha256"; then
  echo "shells: the wall's stored reference is out of date (its Tcl changed); regenerate it"
  exit 1
fi
convert() { "$PY" "$HERE/../femora_example/tcl_to_femorax.py" "$1" m.femorax.h5 --responses "disp shellForce8" \
              --solver-max-iterations 20000 "${@:2}" > conv.log; }
run() { "$FX" check m.femorax.h5 > check.log || { cat check.log; exit 1; }
        OMP_NUM_THREADS=8 "$FX" run m.femorax.h5 > run.log 2>&1 || { cat run.log; exit 1; }; }
"$PY" - "$END" <<'PY'
import sys
from pathlib import Path

tcl = Path("run/wall.tcl").read_text()
until = "[getTime] < 0.399500"
assert tcl.count(until) == 1
Path("implicit/wall.tcl").write_text(tcl.replace(until, f"[getTime] < {float(sys.argv[1]) - 0.0005:.6f}"))
PY
( cd implicit; convert wall.tcl --solver-tolerance 1e-3; run ) & implicit=$!
( cd explicit; convert ../run/wall.tcl --explicit 2.0e-5; run ) & explicit=$!
wait $implicit
wait $explicit
"$PY" - "$DATA" "$TOL" "$END" <<'PY'
import sys

import numpy as np

ref = np.loadtxt(f"{sys.argv[1]}/opensees_wall_disp.txt")
tol, end = map(float, sys.argv[2:])
ok = True


def check(scheme, wall, until, bound, bound_rotations=None):
    """The largest difference of the wall's displacements and rotations up to a time, over their peaks in the whole run."""
    global ok
    run = np.loadtxt(f"{scheme}/disp.txt")
    want = ref[ref[:, 0] < until + 1e-6]
    got = np.column_stack([np.interp(want[:, 0], run[:, 0], column) for column in run.T])
    assert run[-1, 0] > want[-1, 0] - 1e-3, f"the {scheme} run ends at {run[-1, 0]}"
    first = 1 if wall == "quads" else 10
    for what, columns, bound in (("displacements", [0, 1, 3, 4, 6, 7], bound), ("rotations", [2, 5, 8], bound_rotations)):
        if bound is None:
            continue
        c = [first + k for k in columns]
        peak = np.abs(ref[:, c]).max()
        d = np.abs(got[:, c] - want[:, c]).max() / peak
        good = bool(d <= bound)
        ok &= good
        print(f"== {scheme}, the wall of {wall} to {until:g} s, {what}: {d:.2e} of the peak {peak:.4g} (bound {bound:g})"
              f"{'' if good else ' FAILED'}")


check("implicit", "triangles", end, tol, 5 * tol)
check("implicit", "quads", min(end, 0.31), tol, 50 * tol)
if end > 0.31:
    check("implicit", "quads", end, 0.05, 0.2)
for wall in ("quads", "triangles"):
    check("explicit", wall, 0.12, 0.01)
    check("explicit", wall, 0.4, 0.15)
sys.exit(0 if ok else 1)
PY
