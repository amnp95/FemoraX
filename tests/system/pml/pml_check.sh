#!/usr/bin/env bash
# PML (schema 1.20; docs/design.md, "PML"): Lamb's problem in a soil box with OpenSees' `element PML`
# (PML3DVISCOUS) around it (make_pml_box.py), through the converter and FemoraX.
#
# 1. Implicit (Newmark with Newton), against the stored runs of OpenSees 955ceb0 of the same Tcl, a box of
#    4 x 4 x 3 m with a layer of 2 elements, 100 steps (regenerate with
#      python make_pml_box.py <dir>/<case> --half 2 --depth 3 --layers 2 --t-end 0.1 --dt 1e-3 <options>
#    and `<OpenSees.sh> pml.tcl` in each case's folder; copy disp.txt as opensees_<case>.txt and the Tcls'
#    sha256 to tests/reference/data/system/pml/; the force's Ricker series are stored there too, as
#    ricker_f<f0>_dt<dt>_t<t-end>.txt: a new one is the ricker.txt of a run without --ricker on Linux):
#    - general_a0 (--alpha-m 0): no mass-proportional damping in the layer, so OpenSees' two errors in
#      ubarbar (docs/deviations.md, "PML") have no effect: within TOL;
#    - general (the layer's Rayleigh damping as Femora writes it): within 1e-4, the size of those errors here;
#    - box (--pml Box): OpenSees' Box mesh type stretches nothing (it classifies every element as if its
#      centre were the origin); FemoraX's run of the same layer without stretching (--no-stretch) gives
#      OpenSees' Box run within TOL, and OpenSees' Box run differs from its General run by far more.
# 2. Explicit (FemoraX's own scheme): the 10 Hz case in a box of 8 x 8 x 8 m with a layer of 3 elements,
#    against the stored run of a box 19 times wider and 10 times deeper without a layer (no reflection
#    reaches the receivers before 0.4 s; regenerate with
#      python make_pml_box.py <dir> --pml none --half 76 --depth 80 --t-end 0.4 --dt 5e-4 --f0 10
#    converted with --explicit 5e-4: femorax_wide_box.txt); the same box without a layer must be far
#    worse. Then 6 s (12,000 steps) without any damping: the motion must die out.
#   tests/system/pml/pml_check.sh <femorax> <python> <work dir> [tolerance]
set -euo pipefail
FX=$1; PY=$2; W=$3; TOL=${4:-1e-7}
HERE=$(cd "$(dirname "$0")" && pwd)
DATA=$HERE/../../reference/data/system/pml
CONV=$HERE/../femora_example/tcl_to_femorax.py
rm -rf "$W"
mkdir -p "$W"
cd "$W"
# The Ricker force's values come from stored files (made by make_pml_box.py on Linux; their SHA-256 are the
# ricker.txt lines of tcl.sha256), so the inputs do not depend on the platform's exp (Windows' differs in the
# last bit from glibc's).
small="--half 2 --depth 3 --layers 2 --t-end 0.1 --dt 1e-3 --ricker $DATA/ricker_f25_dt1e-3_t0.1.txt"
wave="--t-end 0.4 --dt 5e-4 --f0 10 --ricker $DATA/ricker_f10_dt5e-4_t0.4.txt"
"$PY" "$HERE/make_pml_box.py" general_a0 $small --alpha-m 0 > /dev/null
"$PY" "$HERE/make_pml_box.py" general $small > /dev/null
"$PY" "$HERE/make_pml_box.py" box $small --pml Box > /dev/null
"$PY" "$HERE/make_pml_box.py" nostretch $small --no-stretch > /dev/null
"$PY" "$HERE/make_pml_box.py" layer $wave > /dev/null
"$PY" "$HERE/make_pml_box.py" nolayer --pml none $wave > /dev/null
"$PY" "$HERE/make_pml_box.py" long --t-end 6 --dt 5e-3 --f0 10 --alpha-m 0 --beta-k 0 \
  --ricker "$DATA/ricker_f10_dt5e-3_t6.txt" > /dev/null
if ! sha256sum --quiet -c "$DATA/tcl.sha256"; then
  echo "pml: the stored references are out of date (a Tcl changed); regenerate them"
  exit 1
fi
for c in general_a0 general nostretch; do
  (cd $c && "$PY" "$CONV" pml.tcl m.femorax.h5 > conv.log && OMP_NUM_THREADS=4 "$FX" run m.femorax.h5 > run.log 2>&1) ||
    { cat $c/conv.log $c/run.log; exit 1; }
done
for c in layer nolayer long; do
  (cd $c && "$PY" "$CONV" pml.tcl m.femorax.h5 --explicit 5e-4 > conv.log &&
     OMP_NUM_THREADS=4 "$FX" run m.femorax.h5 > run.log 2>&1) || { cat $c/conv.log $c/run.log; exit 1; }
done
grep -q "ExplicitDifference" layer/run.log || { cat layer/run.log; exit 1; }
"$PY" - "$DATA" "$TOL" <<'PY'
import sys
import numpy as np
data, tol = sys.argv[1], float(sys.argv[2])
ok = True


def worst(ref, run):
    """The largest difference of each response over the response's peak, the worst response."""
    assert ref.shape == run.shape, (ref.shape, run.shape)
    assert np.abs(ref[:, 0] - run[:, 0]).max() < 1e-9
    out = []
    for c in range(1, ref.shape[1]):
        pk = np.abs(ref[:, c]).max()
        if pk > 1e-12:
            out.append(np.abs(run[:, c] - ref[:, c]).max() / pk)
    return max(out)


for case, against, bound in (("general_a0", "general_a0", tol), ("general", "general", 1e-4),
                             ("nostretch", "box", tol)):
    d = worst(np.loadtxt(f"{data}/opensees_{against}.txt"), np.loadtxt(f"{case}/disp.txt"))
    print(f"== pml, implicit {case} against OpenSees' {against}: {d:.2e} of the peak (bound {bound:g})")
    ok &= d <= bound
d = worst(np.loadtxt(f"{data}/opensees_general.txt"), np.loadtxt(f"{data}/opensees_box.txt"))
print(f"== pml, OpenSees' Box run against its General run: {d:.2e} of the peak (the layer that does not stretch)")
ok &= d > 0.1
wide = np.loadtxt(f"{data}/femorax_wide_box.txt")
d_layer = worst(wide, np.loadtxt("layer/disp.txt"))
d_none = worst(wide, np.loadtxt("nolayer/disp.txt"))
print(f"== pml, explicit: the layer {d_layer:.3f} and the fixed box {d_none:.3f} from the wide box (of each peak)")
ok &= d_layer <= 0.12 and d_none >= 0.5
u = np.loadtxt("long/disp.txt")
peak = np.abs(u[:, 1:]).max()
late = [np.abs(u[(u[:, 0] > t - 1.0) & (u[:, 0] <= t), 1:]).max() / peak for t in (4.0, 5.0, 6.0)]
print("== pml, explicit without damping, 6 s: the largest motion of the seconds 3-4, 4-5, 5-6 over the peak:",
      " ".join(f"{v:.1e}" for v in late))
ok &= np.all(np.isfinite(u)) and late[2] <= 1e-5 and late[2] <= late[0]
sys.exit(0 if ok else 1)
PY
echo "pml: ok"
