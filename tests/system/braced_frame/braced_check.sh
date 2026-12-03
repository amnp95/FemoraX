#!/usr/bin/env bash
# A two-storey 3D frame with trussSection braces (make_braced.py: elastic braces, Steel01 fiber
# braces that yield, and the same after a gravity stage of nodal loads, schema 1.8) through the converter (schema 1.7) and FemoraX, against the stored
# output of OpenSees (955ceb0; regenerate with
#   python make_braced.py <dir> && cd <dir> && for f in braced_*.tcl; do <OpenSees.sh> $f; done
# and copy opensees_*.txt and the Tcls' sha256 to tests/reference/data/system/braced_frame/).
#   tests/system/braced_frame/braced_check.sh <femorax> <python> <work dir> [tolerance]
set -euo pipefail
FX=$1; PY=$2; W=$3; TOL=${4:-1e-12}
HERE=$(cd "$(dirname "$0")" && pwd)
DATA=$HERE/../../reference/data/system/braced_frame
rm -rf "$W"
"$PY" "$HERE/make_braced.py" "$W"
cd "$W"
if ! sha256sum --quiet -c "$DATA/tcl.sha256"; then
  echo "braced frame: the stored OpenSees references are out of date (a Tcl changed); regenerate them"
  exit 1
fi
# The Uniform damping models (braced_ud*) with OpenSees' fit: FemoraX's default fit is a
# deliberate difference (docs/deviations.md).
for m in braced_elastic braced_steel braced_gravity braced_udf braced_udd braced_udg braced_elf braced_eld; do
  "$PY" "$HERE/../femora_example/tcl_to_femorax.py" $m.tcl $m.femorax.h5 --uniform-fit opensees
  OMP_NUM_THREADS=2 "$FX" run $m.femorax.h5 --quiet > $m.log 2>&1 || { cat $m.log; exit 1; }
done
"$PY" - "$DATA" "$TOL" <<'PY'
import sys
import numpy as np
data, tol = sys.argv[1], float(sys.argv[2])
ok = True
for name in ("bel_floor1", "bel_floor2", "bst_floor1", "bst_floor2", "bgr_floor1", "bgr_floor2",
             "udf_floor1", "udf_floor2", "udd_floor1", "udd_floor2", "udg_floor1", "udg_floor2",
             "elf_floor1", "elf_floor2", "eld_floor1", "eld_floor2"):
    o, f = np.loadtxt(f"{data}/opensees_{name}.txt"), np.loadtxt(f"femorax_{name}.txt")
    assert o.shape == f.shape, (name, o.shape, f.shape)
    assert np.abs(o[:, 0] - f[:, 0]).max() < 1e-12
    d = np.abs(o[:, 1:] - f[:, 1:]).max() / np.abs(o[:, 1:]).max()
    print(f"== braced frame {name}, FemoraX against OpenSees: {d:.2e} of the peak {np.abs(o[:, 1:]).max():.3e}")
    ok &= d <= tol
sys.exit(0 if ok else 1)
PY
# Staged construction through the file (schema 1.16; the converter's --activate-after): the braces inactive during the
# gravity stage, activated stress-free before the shaking. While they are inactive the frame must deflect as the same
# frame without braces (the gravity rows, to rounding); then the run goes on through the shaking with the braces.
mkdir -p staged nobrace
"$PY" "$HERE/../femora_example/tcl_to_femorax.py" braced_gravity.tcl staged/m.femorax.h5 --uniform-fit opensees \
  --activate-after gravity:truss000000,truss000001
grep -v "^element trussSection" braced_gravity.tcl > nobrace_gravity.tcl
"$PY" "$HERE/../femora_example/tcl_to_femorax.py" nobrace_gravity.tcl nobrace/m.femorax.h5 --uniform-fit opensees
for d in staged nobrace; do
  (cd $d && OMP_NUM_THREADS=2 "$FX" run m.femorax.h5 > run.log 2>&1) || { cat $d/run.log; exit 1; }
done
grep -q "activate region activated_after_gravity, 8 elements named" staged/run.log || { cat staged/run.log; exit 1; }
# OpenSees' form of the same: the brace elements written after the gravity stage become an activate step (the
# converter), and the run gives the same bits as --activate-after.
mkdir -p late
awk '/^element trussSection/ {t = t $0 "\n"; next} {print} /^loadConst/ {printf "%s", t}' braced_gravity.tcl \
  > late_gravity.tcl
grep -c "^element trussSection" late_gravity.tcl | grep -qx 8 || { echo "late_gravity.tcl: braces not moved"; exit 1; }
"$PY" "$HERE/../femora_example/tcl_to_femorax.py" late_gravity.tcl late/m.femorax.h5 --uniform-fit opensees
(cd late && OMP_NUM_THREADS=2 "$FX" run m.femorax.h5 > run.log 2>&1) || { cat late/run.log; exit 1; }
for f in femorax_bgr_floor1.txt femorax_bgr_floor2.txt; do
  cmp -s staged/$f late/$f || { echo "braced frame: the late braces differ from --activate-after ($f)"; exit 1; }
done
echo "== braced frame: braces written after gravity, the same bits as --activate-after"
"$PY" - <<'PY'
import sys
import numpy as np
ok = True
for name in ("bgr_floor1", "bgr_floor2"):
    s, n = np.loadtxt(f"staged/femorax_{name}.txt"), np.loadtxt(f"nobrace/femorax_{name}.txt")
    g = 4  # the gravity stage's four LoadControl steps
    d = np.abs(s[:g, 1:] - n[:g, 1:]).max() / np.abs(n[:g, 1:]).max()
    print(f"== braced frame, staged braces {name}: gravity within {d:.2e} of the frame without braces; "
          f"{len(s)} rows, peak {np.abs(s[:, 1:]).max():.3e}")
    ok &= d <= 1e-12 and np.all(np.isfinite(s)) and len(s) == len(n)
sys.exit(0 if ok else 1)
PY
echo "braced frame: ok"
