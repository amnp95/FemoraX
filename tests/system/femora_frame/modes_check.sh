#!/usr/bin/env bash
# The modes of Femora's SteelConcentricallyBracedFrame3D example (frame_check.sh's model, at its
# undeformed state) against OpenSees 955ceb0's `eigen`: the 12 lowest eigenvalues omega^2 and the
# shapes at the five floor-mass nodes (the diaphragms' retained nodes 97-101: x, y and the
# rotation about z). The test tool femorax_test_modes
# (tests/tools/modes.cpp) forms K and M column by column from the matrix-free operator (every
# constraint applied, T^T K T and T^T M T) and solves the dense problem with Eigen.
# The stored reference: the model's Tcl up to its first pattern, then
#   constraints Transformation; numberer RCM; system BandGeneral; set lam [eigen 12]
# and nodeEigenvector for nodes 97-101, DOFs 1 2 6 (opensees_eigen.txt, opensees_shapes.txt;
# `eigen -fullGenLapack` gives the same values within 3e-14).
#   tests/system/femora_frame/modes_check.sh <femorax_test_modes> <python> <work dir> [tolerance] [femorax]
set -euo pipefail
TOOL=$1; PY=$2; W=$3; TOL=${4:-1e-9}
HERE=$(cd "$(dirname "$0")" && pwd)
DATA=$HERE/../../reference/data/system/femora_frame
rm -rf "$W"; mkdir -p "$W"; cd "$W"
"$PY" "$HERE/../femora_example/tcl_to_femorax.py" "$DATA/model.tcl" frame.femorax.h5 --responses "disp accel"
OMP_NUM_THREADS=2 "$TOOL" frame.femorax.h5 12 97 98 99 100 101 > modes.txt
if [[ -n ${5:-} ]]; then
  OMP_NUM_THREADS=2 "$5" modes frame.femorax.h5 12 > initial.json
  for count in 0 1.5 256; do
    if "$5" modes frame.femorax.h5 "$count"; then exit 1; fi
  done
fi
"$PY" - "$DATA" "$TOL" <<'PY'
import json
from pathlib import Path
import sys
import numpy as np
data, tol = sys.argv[1], float(sys.argv[2])
lam_o = np.loadtxt(f"{data}/opensees_eigen.txt")
shp_o = np.loadtxt(f"{data}/opensees_shapes.txt")
rows = [np.array(l.split(), float) for l in open("modes.txt")]
n = len(lam_o)
lam_f = np.array([r[0] for r in rows[:n]])
shp_f = np.array(rows[n:2 * n]).reshape(n, 5, 6)[:, :, [0, 1, 5]].reshape(n, 15)
if Path("initial.json").exists():
    result = json.loads(Path("initial.json").read_text())
    np.testing.assert_allclose((2*np.pi*np.array(result["frequencies"]))**2, lam_o, rtol=tol)
    tags = result["node_tags"]
    vectors = np.asarray(result["eigenvectors"])
    assert vectors.shape == (12, 101, 6)
    retained = vectors[:, [tags.index(t) for t in range(97, 102)]]
    shape = retained[:, :, [0, 1, 5]].reshape(n, 15)
    for a, b in zip(shp_o, shape):
        i = np.argmax(abs(a))
        np.testing.assert_allclose(a/a[i], b/b[i], atol=1e3*tol, rtol=0)
    # The top floor's average in-plane translation equals its master's.
    roof = vectors[:, [tags.index(t) for t in range(81, 97)], :2]
    np.testing.assert_allclose(roof.mean(axis=1), retained[:, -1, :2], atol=1e-12)
ok = True
worst_l = worst_s = 0.0
for k in range(n):
    dl = abs(lam_f[k] - lam_o[k]) / lam_o[k]
    a, b = shp_o[k], shp_f[k]
    i = int(np.argmax(np.abs(a)))
    a, b = a / a[i], b / b[i]            # the same scale and sign
    ds = np.abs(a - b).max()
    worst_l, worst_s = max(worst_l, dl), max(worst_s, ds)
    print(f"== mode {k + 1:2d}: {np.sqrt(lam_o[k]) / (2 * np.pi):9.6f} Hz (OpenSees), "
          f"{np.sqrt(lam_f[k]) / (2 * np.pi):9.6f} Hz (FemoraX); omega^2 differs by {dl:.2e}, the shape by {ds:.2e}")
    ok &= dl <= tol and ds <= 1e3 * tol
print(f"== modes of Femora's braced frame, FemoraX against OpenSees: omega^2 within {worst_l:.2e}, shapes within {worst_s:.2e}")
sys.exit(0 if ok else 1)
PY
# Uniform damping on the whole frame (beams and braces, 5 % over 0.5-20 Hz, FemoraX's default
# fit), measured: the tool's --decay gives each mode a velocity in its shape and steps the damped
# model with the production force kernel; the damping ratio from the decay of the modal
# coordinate must be the target within the fit's 5 %, and the frequency within 5 % of the
# undamped one (the stiffness correction). The three lowest modes here (the test's time); eight
# modes and both fits are in docs/design.md. OpenSees' fit on the same frame: 0.80-0.87 of the
# target and frequencies 8-14 % higher (docs/design.md).
OMP_NUM_THREADS=8 "$TOOL" frame.femorax.h5 3 --decay 0.05 0.5 20 femorax > decay.txt
"$PY" - <<'PY'
import sys
import numpy as np
d = np.loadtxt("decay.txt")
for k, f0, fr, z, steps, dt in d:
    print(f"== Uniform damping, mode {int(k)} ({f0:.3f} Hz): measured damping {z:.4f} of the target, "
          f"frequency {fr:.4f} of the undamped one ({int(steps)} steps)")
ok = np.all(np.abs(d[:, 3] - 1.0) <= 0.05) and np.all(np.abs(d[:, 2] - 1.0) <= 0.05)
sys.exit(0 if ok else 1)
PY
echo "femora frame modes: ok"
