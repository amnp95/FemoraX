#!/usr/bin/env bash
# The rotated two-pile bent's gravity (Femora's examples/soil_structure_interaction/experimental/rotated_two_pile_bent.py,
# the bent at 0 degrees in purpose stages: the sand settles, the piles and the cap are activated, then soil and bent are
# balanced, elastic and with the sand's own law; docs/design.md, "General gravity"). The piles are tied by OpenSees'
# exact interface, whose tie groups are relaxation's mass blocks; the sand's balance stalls and goes on in pieces. The
# pile heads' settlement against an independent method's, the Mac's damped implicit gravity (3.9696 mm), within 0.1 %.
#   tests/system/bent_gravity/bent_gravity_check.sh <femorax> <python> <Femora clone> <work dir>
# Exit 77 (skipped) when the clone has no such example or the femora package no purpose stages.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
FX=$1; PY=$2; FEMORA=$3; W=$4
SCRIPT=$FEMORA/examples/soil_structure_interaction/experimental/rotated_two_pile_bent.py
[ -f "$SCRIPT" ] || { echo "no $SCRIPT"; exit 77; }
"$PY" -c 'import femora, sys; sys.exit(0 if hasattr(femora.Model().analysis, "gravity") else 77)' || exit $?
rm -rf "$W"; mkdir -p "$W"
cd "$W"
"$PY" "$SCRIPT" > export.log 2>&1 || { tail -20 export.log; echo "FAIL: the export"; exit 1; }
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-16} OMP_PROC_BIND=false
"$FX" run model.femorax.h5 > run.log 2>&1 || { tail -30 run.log; echo "FAIL: the run"; exit 1; }
grep -E "^femorax: (stage|done)" run.log | cut -c1-170
"$PY" "$HERE/heads.py" response0.vtkhdf
