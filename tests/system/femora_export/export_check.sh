#!/usr/bin/env bash
# Femora's direct export (model.export) against its Tcl export, on Femora's own examples: each
# example runs once and writes both; the Tcl is converted (tcl_to_femorax.py); both model files
# must pass `femorax check`, and FemoraX's runs of the two must agree.
#   - the nonlinear layered soil column (2 s of shaking): identical;
#   - the braced frame (2 s of the earthquake; its global `rayleigh` Tcl action, which the direct
#     export cannot express, given as Rayleigh damping on the building's region instead): within
#     1e-8, because the Tcl export writes nodal masses with 8 digits and the direct export exactly;
#   - the laterally loaded pile (its pile-force recorder left out: FemoraX has no element
#     recorder): the model files only, the pile interface the same and the nodes within the Tcl's
#     rounding of the coordinates (not run: its static stage with OpenSees' exact tie converges
#     too slowly for a test, docs/design.md, "The pile interface").
#   tests/system/femora_export/export_check.sh <femorax> <python> <Femora clone> <work dir>
# Exit 77 (skipped) when the femora package has no Model.export.
set -euo pipefail
FX=$1; PY=$2; FEMORA=$3; W=$4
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
check_case soil_column 0 "$FEMORA/examples/site_response/nonlinear_layered_soil_column.py" \
  "DYNAMIC_FINAL_TIME = 40.0=>DYNAMIC_FINAL_TIME = 2.0"
check_case braced_frame 1e-8 "$FEMORA/examples/buildings/steel_concentrically_braced_frame_3d.py" \
  "final_time = 42.01=>final_time = 2.01" \
  '    model.process.add_step(model.actions.tcl(f"rayleigh {alpha_m} 0 0 0"))=>    building.building_region.damping = model.damping.rayleigh(alphaM=alpha_m)'
check_files laterally_loaded_pile "$FEMORA/examples/soil_structure_interaction/laterally_loaded_pile.py" \
  'model.process.add_step(pile_force_recorder, "Record pile forces and moments")\n=>'
exit $status
