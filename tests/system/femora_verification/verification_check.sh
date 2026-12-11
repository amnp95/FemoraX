#!/usr/bin/env bash
# One page of Femora's verification gallery (Femora's examples/verification/<case>.py): the script
# builds one model with purpose stages, writes it for OpenSees (Tcl) and for FemoraX (model file),
# runs both solvers and fails when a comparison is beyond its tolerance (the same procedure in both
# solvers, or a closed form). The page's numbers come from these runs.
#   tests/system/femora_verification/verification_check.sh <femorax> <OpenSees> <python> <Femora clone> <work dir> <case>
# Exit 77 (skipped) when the femora package has no purpose stages (model.analysis.gravity).
set -euo pipefail
FX=$1; OS=$2; PY=$3; FEMORA=$4; W=$5; CASE=$6
SCRIPT=$FEMORA/examples/verification/$CASE.py
[ -f "$SCRIPT" ] || { echo "no $SCRIPT: the Femora clone has no verification case $CASE"; exit 77; }
"$PY" -c 'import femora, sys; sys.exit(0 if hasattr(femora.Model().analysis, "gravity") else 77)' || exit $?
rm -rf "$W"; mkdir -p "$W"
cd "$W"
export FEMORA_OPENSEES=$OS FEMORA_FEMORAX=$FX OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} OMP_PROC_BIND=false
"$PY" "$SCRIPT" > run.log 2>&1 || { tail -25 run.log; echo "FAIL $CASE"; exit 1; }
grep -E "^  " run.log || true
echo "ok $CASE"
