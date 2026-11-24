#!/usr/bin/env bash
# Yielding members with fiber sections (make_fiber.py) through the converter (schema 1.4: uniaxial
# materials, fiber sections with every patch and layer turned into fibers as OpenSees does) and
# FemoraX, against the stored OpenSees output (OpenSees 955ceb0, Vista build; regenerate with
#   python make_fiber.py <dir> && cd <dir> && for f in *.tcl; do build/reference-vista/OpenSees.sh $f; done
# and copy opensees_*.txt and the Tcls' sha256 to tests/reference/data/system/fiber_beams/).
#   - rc_rect_disp: displacement beams, to rounding;
#   - tier2_disp: schema 1.5's Concrete01, ENT, Steel02 and ElasticPP in one section, to rounding;
#   - hardening_disp: Hardening fibers, to rounding until OpenSees' HardeningMaterial commits a
#     stale plastic strain (docs/deviations.md);
#   - agg_elastic_force, agg_fiber_force: `section Aggregator` (schema 1.6) with a yielding shear
#     spring: on the elastic section to rounding; on the fiber section to the force beams'
#     tolerance until the concrete softens (below);
#   - par_disp, par_force: `section Parallel` (schema 1.6), an elastic jacket acting with the RC
#     fiber section, yielding: displacement beams to rounding, force beams within their tolerance;
#   - rc_circ_force, fiber_frame: force beams, within the element iteration's tolerance (their
#     -iter 30 1e-16; docs/deviations.md, "Force-based beams with yielding sections").
#   tests/system/fiber_beams/fiber_check.sh <femorax> <python> <work dir> [disp tolerance] [force tolerance]
set -euo pipefail
FX=$1; PY=$2; W=$3; TOLD=${4:-1e-12}; TOLF=${5:-1e-9}
HERE=$(cd "$(dirname "$0")" && pwd)
DATA=$HERE/../../reference/data/system/fiber_beams
rm -rf "$W"
"$PY" "$HERE/make_fiber.py" "$W"
cd "$W"
if ! sha256sum --quiet -c "$DATA/tcl.sha256"; then
  echo "fiber beams: the stored OpenSees references are out of date (a Tcl changed); regenerate them"
  exit 1
fi
for m in rc_rect_disp rc_circ_force fiber_frame tier2_disp hardening_disp agg_fiber_force agg_elastic_force \
         par_disp par_force; do
  "$PY" "$HERE/../femora_example/tcl_to_femorax.py" $m.tcl $m.femorax.h5
  OMP_NUM_THREADS=2 "$FX" run $m.femorax.h5 --quiet > $m.log 2>&1 || { cat $m.log; exit 1; }
done
"$PY" - "$DATA" "$TOLD" "$TOLF" <<'PY'
import sys
import numpy as np
data, told, tolf = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
ok = True
for name, tol in (("rect_tip", told), ("rect_mid", told), ("circ_tip", tolf), ("circ_mid", tolf),
                  ("frame_floor1", tolf), ("frame_floor2", tolf), ("tier2_tip", told),
                  ("agge_tip", told), ("agge_mid", told), ("pard_tip", told), ("parf_tip", tolf)):
    o, f = np.loadtxt(f"{data}/opensees_{name}.txt"), np.loadtxt(f"femorax_{name}.txt")
    assert o.shape == f.shape, (name, o.shape, f.shape)
    assert np.abs(o[:, 0] - f[:, 0]).max() < 1e-12
    d = np.abs(o[:, 1:] - f[:, 1:]).max() / np.abs(o[:, 1:]).max()
    print(f"== fiber beams {name}, FemoraX against OpenSees: {d:.2e} of the peak {np.abs(o[:, 1:]).max():.3e}")
    ok &= d <= tol
# Hardening: OpenSees commits the plastic strain of an earlier Newton iterate when the step's last
# iterate is elastic (docs/deviations.md, "HardeningMaterial"); in this run that first happens
# after the shaking, at step 575. Before it the two programs agree to rounding.
o, f = np.loadtxt(f"{data}/opensees_hardening_tip.txt"), np.loadtxt("femorax_hardening_tip.txt")
assert o.shape == f.shape
d = np.abs(o[:, 1:] - f[:, 1:]).max(axis=1) / np.abs(o[:, 1:]).max()
print(f"== fiber beams hardening_tip, FemoraX against OpenSees: {d[:500].max():.2e} of the peak over the first "
      f"500 steps, {d.max():.2e} over all {len(d)} (OpenSees' stale plastic strain from step {int(np.argmax(d > 1e-9))})")
ok &= d[:500].max() <= told and d.max() <= 1e-3
# The Aggregator on the fiber section: to the force beams' tolerance until the pier's concrete
# softens (step 474). From there OpenSees' own result depends on its path of Newton iterates (its
# test at 1e-9 instead of 1e-12 changes it by 2.7e-4 of the peak from that step; FemoraX's changes
# by 8.5e-10 over the whole run): docs/deviations.md, "Force-based beams with yielding sections".
for name in ("aggf_tip", "aggf_mid"):
    o, f = np.loadtxt(f"{data}/opensees_{name}.txt"), np.loadtxt(f"femorax_{name}.txt")
    assert o.shape == f.shape
    d = np.abs(o[:, 1:] - f[:, 1:]).max(axis=1) / np.abs(o[:, 1:]).max()
    print(f"== fiber beams {name}, FemoraX against OpenSees: {d[:470].max():.2e} of the peak over the first 470 "
          f"steps, {d.max():.2e} over all {len(d)} (OpenSees' path dependence once the concrete softens)")
    ok &= d[:470].max() <= tolf and d.max() <= 1e-2
sys.exit(0 if ok else 1)
PY
echo "fiber beams: ok"
