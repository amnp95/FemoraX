#!/usr/bin/env bash
# PML and gravity (docs/design.md, "PML"): the layer is elastic soil in static stages and absorbs only the motion
# since then. A soil box with its layer (make_pml_box.py, 4 x 4 x 3 m, 2 elements), the soil's weight as body forces, the
# layer's as nodal loads (gravity_model.py):
# 1. the settlement after gravity equals that of the same box with bricks in the layer's place, whether the balance
#    is found by dynamic relaxation or by Newton;
# 2. gravity, then the 25 Hz force: the motion since gravity equals the run without gravity, explicit and implicit;
# 3. gravity, then shaking without any load: nothing moves.
#   tests/system/pml/gravity_check.sh <femorax> <python> <work dir>
set -euo pipefail
FX=$1; PY=$2; W=$3
HERE=$(cd "$(dirname "$0")" && pwd)
CONV=$HERE/../femora_example/tcl_to_femorax.py
RICKER=$HERE/../../reference/data/system/pml/ricker_f25_dt1e-3_t0.1.txt
rm -rf "$W"
mkdir -p "$W"
cd "$W"
box="--t-end 0.1 --dt 1e-3 --ricker $RICKER"
"$PY" "$HERE/make_pml_box.py" layer --half 2 --depth 3 --layers 2 $box > /dev/null
"$PY" "$HERE/make_pml_box.py" bricks --pml none --half 4 --depth 5 $box > /dev/null
(cd layer && "$PY" "$CONV" pml.tcl implicit.h5 > conv.log && "$PY" "$CONV" pml.tcl explicit.h5 --explicit 2.5e-4 >> conv.log)
(cd bricks && "$PY" "$CONV" pml.tcl implicit.h5 > conv.log)
"$PY" "$HERE/gravity_model.py" layer/explicit.h5 bricks/implicit.h5 layer/implicit.h5
pids=()
for d in run_*; do
  (cd "$d" && OMP_NUM_THREADS=4 "$FX" run m.femorax.h5 > run.log 2>&1 || { echo "$d failed"; tail -5 run.log; exit 1; }) & pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
"$PY" "$HERE/gravity_model.py" --compare
echo "pml gravity: ok"
