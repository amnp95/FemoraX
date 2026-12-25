#!/usr/bin/env bash
# Uniform damping on shells (docs/design.md, "Shells", step 7) in a whole model: the wall-and-slab building of shells_check.sh with
# `damping Uniform` (5 % over 0.5-20 Hz, OpenSees' fit) on its triangles, and on every shell, against stored runs of OpenSees
# 7c26b36: the displacements and rotations of six nodes and the roof's accelerations. With the triangles alone the two programs
# agree to rounding (within TOL). With the quads too they differ by up to 1.6e-4: FemoraX damps every nodal force of a shell,
# OpenSees all but the quads' drilling stiffness (docs/deviations.md, "Shells"); the bound is 3e-4. The damping itself changes the
# motion by 1 to 5 %, which the check asks for.
#
# Regenerate the references with OpenSees 7c26b36: make_building.py <case>/run --rotary --uniform <case> for the cases all and
# triangles; <OpenSees.sh> building.tcl in each; copy disp.txt and accel.txt as opensees_uniform_<case>_{disp,accel}.txt, and
# `sha256sum all/run/building.tcl triangles/run/building.tcl` as uniform.sha256, to tests/reference/data/system/shells/.
#   tests/system/shells/uniform_check.sh <femorax> <python> <work dir> [TOL]
set -euo pipefail
FX=$1; PY=$2; W=$3; TOL=${4:-1e-9}
HERE=$(cd "$(dirname "$0")" && pwd)
DATA=$HERE/../../reference/data/system/shells
rm -rf "$W"
mkdir -p "$W"
cd "$W"
for c in all triangles; do
  "$PY" "$HERE/make_building.py" $c/run --rotary --uniform $c > /dev/null
  "$PY" "$HERE/make_building.py" $c/plain --uniform $c > /dev/null
done
if ! sha256sum --quiet -c "$DATA/uniform.sha256"; then
  echo "damped shells: the stored references are out of date (a Tcl changed); regenerate them"
  exit 1
fi
pids=()
for c in all triangles; do
  (
    cd $c/plain
    "$PY" "$HERE/../femora_example/tcl_to_femorax.py" building.tcl m.femorax.h5 --uniform-fit opensees > conv.log
    "$FX" check m.femorax.h5 > check.log || { cat check.log; exit 1; }
    OMP_NUM_THREADS=8 "$FX" run m.femorax.h5 > run.log 2>&1 || { cat run.log; exit 1; }
  ) &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
"$PY" - "$DATA" "$TOL" <<'PY'
import sys

import numpy as np

data, tol = sys.argv[1], float(sys.argv[2])
ok = True
undamped = {k: np.loadtxt(f"{data}/opensees_{k}.txt") for k in ("disp", "accel")}
for case, bound in (("triangles", tol), ("all", 3e-4)):
    for what, name, part in (("displacements", "disp", slice(0, 3)), ("rotations", "disp", slice(3, 6)), ("accelerations", "accel", slice(None))):
        ref, run = np.loadtxt(f"{data}/opensees_uniform_{case}_{name}.txt"), np.loadtxt(f"{case}/plain/{name}.txt")
        assert np.abs(ref[:, 0] - run[:, 0]).max() < 1e-9
        a, b, c = (x[:, 1:].reshape(len(x), -1, 6 if name == "disp" else x.shape[1] - 1)[..., part] for x in (ref, run, undamped[name]))
        peak = np.abs(a).max()
        d, damping = np.abs(b - a).max() / peak, np.abs(c - a).max() / peak
        good = bool(d <= bound and damping > 1e-3)
        print(f"== damped shells ({case}), {what}: {d:.2e} of the peak {peak:.4g} (bound {bound:g}); the damping changes them by "
              f"{damping:.2e}{'' if good else ' FAILED'}")
        ok &= good
sys.exit(0 if ok else 1)
PY
echo "damped shells: ok"
