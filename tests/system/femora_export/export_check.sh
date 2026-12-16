#!/usr/bin/env bash
# Femora's direct export (model.export) against its Tcl export, on Femora's own examples: each
# example runs once and writes both; the Tcl is converted (tcl_to_femorax.py); both model files
# must pass `femorax check`, and FemoraX's runs of the two must agree.
#   - the nonlinear layered soil column (2 s of shaking): identical;
#   - the braced frame (2 s of the earthquake; its global `rayleigh` Tcl action, which the direct
#     export cannot express, given as Rayleigh damping on the building's region instead): within
#     1e-8, because the Tcl export writes nodal masses with 8 digits and the direct export exactly;
#   - the braced frame built in stages (schema 1.16 and Femora's model.actions.activate): its braces
#     activated right after gravity through the API, against its Tcl converted with --activate-after
#     (the braces' trussSection groups): the same runs within 1e-8 (the masses' digits, as above);
#   - the laterally loaded pile (its pile-force recorder left out: FemoraX has no element
#     recorder): the model files only, the pile interface the same and the nodes within the Tcl's
#     rounding of the coordinates (not run: its static stage with OpenSees' exact tie converges
#     too slowly for a test, docs/design.md, "The pile interface");
#   - the elastic cantilever fixture (elasticBeamColumn, written as a dispBeamColumn; the converter
#     does not read it, and OpenSees 955ceb0 fails on its section form, docs/deviations.md): the
#     direct export alone, its tip deflection against P L^3 / (3 E I) within 1e-10.
#   tests/system/femora_export/export_check.sh <femorax> <python> <Femora clone> <work dir>
# Exit 77 (skipped) when the femora package has no Model.export.
set -euo pipefail
FX=$1; PY=$2; FEMORA=$3; W=$4
# Femora's examples call FemoraX themselves (building.get_modes() for the damping): this build's.
export FEMORA_FEMORAX=$FX
# Femora's examples as of the commit these cases were written for (the examples were rewritten after it to run
# FemoraX themselves with purpose stages; whether these cases follow them is for the user to decide).
export FEMORA_EXAMPLES_COMMIT=${FEMORA_EXAMPLES_COMMIT:-3e7882d4}
HERE=$(cd "$(dirname "$0")" && pwd)
CONVERT=$HERE/../femora_example/tcl_to_femorax.py
rm -rf "$W"
status=0
check_case() {  # <name> <tolerance> <example> [old=>new ...]
  local name=$1 tol=$2 example=$3; shift 3
  echo "== $name"
  local rc=0 tcl
  tcl=$("$PY" "$HERE/direct_export.py" "$example" "$W/$name" "$@") || rc=$?
  [ $rc -eq 77 ] && exit 77
  [ $rc -ne 0 ] && { echo "  FAIL the example did not export"; status=1; return; }
  local d; d=$(dirname "$tcl")
  "$PY" "$CONVERT" "$tcl" "$d/converted.femorax.h5" > "$d/convert.log" 2>&1 || { cat "$d/convert.log"; status=1; return; }
  for m in direct converted; do
    "$FX" check "$d/$m.femorax.h5" || { echo "  FAIL $m.femorax.h5 is not a valid model"; status=1; return; }
    (cd "$d" && OMP_NUM_THREADS=2 "$FX" run "$m.femorax.h5" > "run_$m.log" 2>&1) ||
      { tail -5 "$d/run_$m.log"; echo "  FAIL the run of $m.femorax.h5"; status=1; return; }
  done
  "$PY" "$HERE/compare_runs.py" "$d/direct.femorax.h5" "$d/converted.femorax.h5" --tol "$tol" || status=1
}
check_files() {  # <name> <example> [old=>new ...]: valid files, equal interfaces and nodes
  local name=$1 example=$2; shift 2
  echo "== $name"
  local rc=0 tcl
  tcl=$("$PY" "$HERE/direct_export.py" "$example" "$W/$name" "$@") || rc=$?
  [ $rc -eq 77 ] && exit 77
  [ $rc -ne 0 ] && { echo "  FAIL the example did not export"; status=1; return; }
  local d; d=$(dirname "$tcl")
  "$PY" "$CONVERT" "$tcl" "$d/converted.femorax.h5" > "$d/convert.log" 2>&1 || { cat "$d/convert.log"; status=1; return; }
  for m in direct converted; do
    "$FX" check "$d/$m.femorax.h5" || { echo "  FAIL $m.femorax.h5 is not a valid model"; status=1; return; }
  done
  "$PY" "$HERE/../../../schema/v0/compare_models.py" "$d/direct.femorax.h5" "$d/converted.femorax.h5" \
    --group interfaces || status=1
  "$PY" "$HERE/../../../schema/v0/compare_models.py" "$d/direct.femorax.h5" "$d/converted.femorax.h5" \
    --group nodes --rtol 1e-6 || status=1
}
check_activation() {  # <name> <tolerance> <example> [old=>new ...]: braces activated after gravity
  local name=$1 tol=$2 example=$3; shift 3
  echo "== $name"
  local rc=0 tcl groups
  tcl=$("$PY" "$HERE/direct_export.py" "$example" "$W/$name" "$@") || rc=$?
  [ $rc -eq 77 ] && exit 77
  [ $rc -ne 0 ] && { echo "  FAIL the example did not export"; status=1; return; }
  local d; d=$(dirname "$tcl")
  "$PY" "$CONVERT" "$tcl" "$d/plain.femorax.h5" > "$d/convert.log" 2>&1 || { cat "$d/convert.log"; status=1; return; }
  groups=$("$PY" -c 'import h5py, sys
f = h5py.File(sys.argv[1], "r")
print(",".join(k for k in sorted(f["elements"]) if f["elements"][k].attrs["type"] == "trussSection"))' "$d/plain.femorax.h5")
  "$PY" "$CONVERT" "$tcl" "$d/converted.femorax.h5" --activate-after "gravity:$groups" > "$d/convert.log" 2>&1 ||
    { cat "$d/convert.log"; status=1; return; }
  "$PY" - "$d" <<'PYEOF' || { status=1; return; }
import sys
import h5py
import numpy as np

d = sys.argv[1]
with h5py.File(f"{d}/direct.femorax.h5", "r") as a, h5py.File(f"{d}/converted.femorax.h5", "r") as b:
    steps = [a["process"][k] for k in sorted(a["process"])]
    direct = [s for s in steps if s.attrs["kind"] == "activate"]
    converted = np.sort(b["regions"][next(iter(b["regions"]))]["elements"][()])
    ok = len(direct) == 1 and np.array_equal(np.sort(direct[0]["elements"][()]), converted)
print(f"  the activate step names the {converted.size} braces{'' if ok else ': FAIL'}")
sys.exit(int(not ok))
PYEOF
  for m in direct converted; do
    "$FX" check "$d/$m.femorax.h5" || { echo "  FAIL $m.femorax.h5 is not a valid model"; status=1; return; }
    (cd "$d" && OMP_NUM_THREADS=2 "$FX" run "$m.femorax.h5" > "run_$m.log" 2>&1) ||
      { tail -5 "$d/run_$m.log"; echo "  FAIL the run of $m.femorax.h5"; status=1; return; }
  done
  "$PY" "$HERE/compare_runs.py" "$d/direct.femorax.h5" "$d/converted.femorax.h5" --tol "$tol" || status=1
}
check_cantilever() {  # <name> <example>: the direct export runs and bends as Euler-Bernoulli says
  local name=$1 example=$2
  echo "== $name"
  local rc=0 tcl
  tcl=$("$PY" "$HERE/direct_export.py" "$example" "$W/$name") || rc=$?
  [ $rc -eq 77 ] && exit 77
  [ $rc -ne 0 ] && { echo "  FAIL the example did not export"; status=1; return; }
  local d; d=$(dirname "$tcl")
  "$FX" check "$d/direct.femorax.h5" || { echo "  FAIL direct.femorax.h5 is not a valid model"; status=1; return; }
  (cd "$d" && OMP_NUM_THREADS=2 "$FX" run direct.femorax.h5 > run_direct.log 2>&1) ||
    { tail -5 "$d/run_direct.log"; echo "  FAIL the run of direct.femorax.h5"; status=1; return; }
  "$PY" - "$d" <<'PYEOF' || status=1
import sys
import h5py
import numpy as np

d = sys.argv[1]
with h5py.File(f"{d}/direct.femorax.h5", "r") as f:
    section = next(iter(f["sections"].values())).attrs
    stiffness = section["E"] * section["Iy"]
    length = np.ptp(f["nodes/coords"][:, 0])
    load = np.abs(next(iter(f["patterns"].values()))["value"][()]).sum()
    tip = np.loadtxt(next(iter(f["recorders"].values())).attrs["file"])[-1, 1]
exact = load * length**3 / (3.0 * stiffness)
error = abs(abs(tip) - exact) / exact
print(f"tip deflection {tip:.12e}, P L^3 / (3 E I) {exact:.12e}: {error:.1e}{'  FAIL' if error > 1e-10 else ''}")
sys.exit(int(error > 1e-10))
PYEOF
}
check_case soil_column 0 "$FEMORA/examples/site_response/nonlinear_layered_soil_column.py" \
  "DYNAMIC_FINAL_TIME = 40.0=>DYNAMIC_FINAL_TIME = 2.0"
check_case braced_frame 1e-8 "$FEMORA/examples/buildings/steel_concentrically_braced_frame_3d.py" \
  "final_time = 42.01=>final_time = 2.01" \
  '    model.process.add_step(model.actions.tcl(f"rayleigh {alpha_m} 0 0 0"))=>    building.region.damping = model.damping.rayleigh(alphaM=alpha_m)'
# The braces activated after gravity through Femora's API, inserted after the example's Tcl export
# (OpenSees has no form for activation yet, so the Tcl is the model without it).
check_activation braced_frame_staged 1e-8 "$FEMORA/examples/buildings/steel_concentrically_braced_frame_3d.py" \
  "final_time = 42.01=>final_time = 2.01" \
  '    model.process.add_step(model.actions.tcl(f"rayleigh {alpha_m} 0 0 0"))=>    building.region.damping = model.damping.rayleigh(alphaM=alpha_m)' \
  'model.export_to_tcl(str(output / "model.tcl"))=>model.export_to_tcl(str(output / "model.tcl"))\nfrom femora.components.element.truss import TrussElement\nbraces = [model.get_start_ele_tag() + i for i, d in enumerate(model.assembled_mesh.cell_data["ElementTag"]) if isinstance(model.element.get(int(d)), TrussElement)]\nat = [i for i, s in enumerate(model.process) if (s["component"]() if callable(s["component"]) else s["component"]) is gravity]\nmodel.process.insert_step(at[0] + 1, model.actions.activate(elements=braces), "Place the braces")'
check_files laterally_loaded_pile "$FEMORA/examples/soil_structure_interaction/laterally_loaded_pile.py" \
  'model.process.add_step(pile_force_recorder, "Record pile forces and moments")\n=>'
cantilever="$FEMORA/tests/fixtures/elastic_cantilever_export.py"
# Older Femora branches keep the elasticBeamColumn case in the tutorial.
if ! git -C "$FEMORA" cat-file -e "$FEMORA_EXAMPLES_COMMIT:tests/fixtures/elastic_cantilever_export.py" 2>/dev/null; then
    cantilever="$FEMORA/examples/tutorials/elastic_cantilever.py"
fi
check_cantilever elastic_cantilever "$cantilever"
exit $status
