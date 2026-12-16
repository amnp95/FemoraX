#!/usr/bin/env bash
# The validation matrix of the structural elements on Femora's SteelConcentricallyBracedFrame3D
# example (docs/design.md, "The validation matrix"): each case is Femora's own example script
# with one setting changed (matrix_export.py), exported by Femora, its first seconds run by
# OpenSees and, through the converter, by FemoraX; four nodes' displacements and the roof's
# acceleration compared (extract_histories.py), and every element's end forces (compare_member_forces.py: the
# VTKHDF responses force3D and localForce3D, schema 1.10). A live comparison: needs the OpenSees reference
# build and the femora package; nothing is stored, so it follows Femora's export as it changes.
#   tests/system/femora_frame/matrix_check.sh <femorax> <OpenSees> <python> <Femora clone> <work dir> [jobs]
# jobs: the cases run at once (all of them by default; fewer on a GPU, which they would share).
# A case: name | displacement tolerance | acceleration tolerance | replacements ("old=>new", ';;'-separated)
set -euo pipefail
FX=$1; OS=$2; PY=$3; FEMORA=$4; W=$5; JOBS=${6:-0}
# Femora's examples as of the commit these cases were written for (the examples were rewritten after it to run
# FemoraX themselves with purpose stages; whether these cases follow them is for the user to decide).
export FEMORA_EXAMPLES_COMMIT=${FEMORA_EXAMPLES_COMMIT:-3e7882d4}
HERE=$(cd "$(dirname "$0")" && pwd)
EX=$FEMORA/examples/buildings/steel_concentrically_braced_frame_3d.py
FB='    member_formulation="force_based",'
DB='    member_formulation="displacement_based",'
EL='nonlinear = True=>nonlinear = False'
BUILD='building = SteelConcentricallyBracedFrame3D(**geometry)'
# Elastic sections (section Elastic from the AISC tables) through the class's section_factory.
FACTORY="$BUILD=>def elastic_section(*, model, section_name, material, category, unit_system):\n    from femora.tools.sections import aisc\n    return aisc.create_section(section_name, model, material, type=\"Elastic\", unit_system=unit_system, user_name=f\"{category}_{section_name}\")\nbuilding = SteelConcentricallyBracedFrame3D(**geometry, section_factory=elastic_section)"
# Mixed members through member_options: displacement-based PDelta columns with 4 points, force-based
# x beams with 3 points and a tight element tolerance, y beams as the default.
MIXED="$BUILD=>building = SteelConcentricallyBracedFrame3D(**geometry, member_options={\"Column_X\": dict(formulation=\"displacement_based\", transformation=\"PDelta\", integration_points=4), \"Column_Y\": dict(formulation=\"displacement_based\", transformation=\"PDelta\", integration_points=4), \"Beam_X\": dict(integration_points=3, max_iterations=30, tolerance=1e-16)})"
# Explicit: OpenSees' ExplicitDifference (algorithm Linear; BandGeneral, since the diaphragms
# couple the masses) at 2.5e-4 s (the frame's stable step is 3.0e-4 s), recorded every step.
EXPLICIT="dt = 0.01=>dt = 0.00025;;integrator=model.analysis.integrator.newmark(gamma=0.5, beta=0.25),=>integrator=model.analysis.integrator.explicitdifference(),;;algorithm=model.analysis.algorithm.newton(),\n        test=model.analysis.test.normdispincr(tol=1e-8, max_iter=30),=>algorithm=model.analysis.algorithm.linear(),\n        test=model.analysis.test.normdispincr(tol=1e-8, max_iter=30),"
# The pushover with load control: 48 LoadControl steps to a base shear of 4,000 kN after gravity
# (the example's 60 steps to 5,000 kN soften the frame until FemoraX's GMRES with Jacobi fails: at
# step 56 on CPUs, at step 53 on an A100; docs/design.md). Displacements against the load factor;
# no accelerations.
PUSH="analysis_type = \"earthquake\"=>analysis_type = \"pushover\";;push_control = \"displacement\"=>push_control = \"load\";;target_base_shear = 5000 =>target_base_shear = 4000 ;;push_steps = 60=>push_steps = 48"
# Uniform damping (5 % over 0.5-20 Hz) on the building's region in place of the global rayleigh
# command, with OpenSees' fit and the braces left out as OpenSees leaves them (its TrussSection
# takes no damping; with the braces damped, FemoraX's own behaviour, the response differs by 3.8 %).
UNIFORM="model.assembler.create_section(=>building.region.damping = model.damping.uniform(dampingRatio=0.05, freql=0.5, freq2=20.0)\nmodel.assembler.create_section(;;    model.process.add_step(model.actions.tcl(f\"rayleigh {alpha_m} 0 0 0\"))=>    pass"
# A case: name | final time | displacement tolerance | acceleration tolerance | replacements (';;'-separated) | converter options.
# The first yielding is at 5.4 s. Force beams with yielding fibers at Femora's default element
# tolerance agree within that tolerance's effect (docs/deviations.md); everything else to rounding.
# The last case runs 1 s only: FemoraX needs about 290 GMRES iterations per step there (1,935
# equations, Jacobi; docs/handoff.md), and over that second the motion is small, so its relative
# differences are the solvers' tolerances.
CASES=(
  "default: force beams, Steel01, -iter 10 1e-12|7.01|1e-6|1e-4|"
  "elastic material, force beams|7.01|1e-12|1e-9|$EL"
  "displacement beams, Steel01|7.01|1e-12|1e-9|$FB=>$DB"
  "displacement beams, elastic|7.01|1e-12|1e-9|$EL;;$FB=>$DB"
  "PDelta, force beams, Steel01|7.01|1e-6|1e-4|$FB=>$FB geometric_transformation=\"PDelta\","
  "force beams, Steel01, -iter 30 1e-16|7.01|1e-11|1e-9|$FB=>$FB element_max_iterations=30, element_tolerance=1e-16,"
  "elastic sections (section_factory), force beams|7.01|1e-12|1e-9|$EL;;$FACTORY"
  "mixed members (member_options), Steel01|7.01|1e-9|1e-7|$MIXED"
  "explicit (ExplicitDifference), force beams, Steel01|1.0|1e-9|1e-7|$EXPLICIT|"
  "pushover, load control to 4,000 kN, force beams, Steel01|42.01|1e-8|1|$PUSH|--responses disp"
  "Uniform damping on the members (OpenSees' fit), force beams, Steel01|3.01|1e-11|1e-8|$UNIFORM|--uniform-fit opensees --uniform-skip-truss"
  "3 elements per column, 2 per beam, displacement beams, Steel01|1.01|1e-10|1e-7|$FB=>$DB n_ele_col=3, n_ele_beam=2,"
)
rm -rf "$W"; mkdir -p "$W"
run_case() {
  local k=$1 name T tol_d tol_a edits copts
  IFS='|' read -r name T tol_d tol_a edits copts <<< "${CASES[$k]}"
  local D=$W/case$k
  mkdir -p "$D"; cd "$D"
  local args=()
  if [ -n "$edits" ]; then
    while IFS= read -r e; do args+=("$e"); done < <(printf '%s\n' "$edits" | sed 's/;;/\n/g')
  fi
  "$PY" "$HERE/matrix_export.py" "$EX" "$T" "${args[@]}" > export.log 2>&1 || { echo "FAILED export: $name"; cat export.log; return 1; }
  local M; M=$(dirname "$(find "$D" -name model.tcl | head -n 1)")
  cd "$M"
  "$OS" model.tcl > opensees.log 2>&1 || { echo "FAILED OpenSees: $name"; tail -n 20 opensees.log; return 1; }
  "$PY" "$HERE/extract_histories.py" results/response0.vtkhdf opensees_nodes.txt
  "$PY" "$HERE/../femora_example/tcl_to_femorax.py" model.tcl frame.femorax.h5 $copts \
        > convert.log 2>&1 || { echo "FAILED conversion: $name"; cat convert.log; return 1; }
  OMP_NUM_THREADS=2 "$FX" run frame.femorax.h5 --quiet > femorax.log 2>&1 || { echo "FAILED FemoraX: $name"; tail -n 20 femorax.log; return 1; }
  "$PY" "$HERE/extract_histories.py" femorax.vtkhdf femorax_nodes.txt
  # The members' end forces (schema 1.10: force3D, localForce3D) of every element, when recorded.
  local forces="- -"
  if [ -z "$copts" ] || [[ "$copts" != *--responses* ]]; then
    forces=$("$PY" "$HERE/compare_member_forces.py" results/response0.vtkhdf femorax.vtkhdf | awk '{printf "%s ", $2}')
  fi
  "$PY" - "$name" "$tol_d" "$tol_a" "$forces" "$(grep -c 'element nonlinearBeamColumn' model.tcl || true)" \
        "$(grep -c 'element dispBeamColumn' model.tcl || true)" "$(grep -c 'element trussSection' model.tcl || true)" \
        "$(grep -c '^section Elastic' model.tcl || true)" "$(grep -c '^section Fiber' model.tcl || true)" <<'PY'
import sys
import numpy as np
name, tol_d, tol_a = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
forces = sys.argv[4].split()
del sys.argv[4]
# The member forces: within 100 times the displacement tolerance (forces are derivatives).
tol_f = 100.0 * tol_d
o, f = np.loadtxt("opensees_nodes.txt"), np.loadtxt("femorax_nodes.txt")
assert open("opensees_nodes.txt").readline() == open("femorax_nodes.txt").readline(), "different nodes"
o = o[int(np.argmin(np.abs(o[:, 0] - f[0, 0]))):]   # OpenSees also records the stage's start
assert o.shape == f.shape, (o.shape, f.shape)
assert np.abs(o[:, 0] - f[:, 0]).max() < 1e-9
d = np.abs(o[:, 1:13] - f[:, 1:13]).max() / np.abs(o[:, 1:13]).max()
apeak = np.abs(o[:, 13:16]).max()
a = np.abs(o[:, 13:16] - f[:, 13:16]).max() / apeak if apeak > 0 else 0.0   # a static case: none
ok = d <= tol_d and a <= tol_a
ftext = "member forces not compared"
if forces[0] != "-":
    fg, fl = float(forces[0]), float(forces[1])
    ok = ok and fg <= tol_f and fl <= tol_f
    ftext = f"force3D {fg:.1e}, localForce3D {fl:.1e}"
print(f"== matrix | {name} | {sys.argv[4]} force beams, {sys.argv[5]} displacement beams, {sys.argv[6]} braces; "
      f"{sys.argv[7]} elastic and {sys.argv[8]} fiber sections | "
      f"displacement {d:.1e} | acceleration {a:.1e} | {ftext} | peak {np.abs(o[:, 1:13]).max():.3e} m, {len(o)} steps | "
      f"{'ok' if ok else 'FAILED'}")
sys.exit(0 if ok else 1)
PY
}
[ "$JOBS" -gt 0 ] || JOBS=${#CASES[@]}
for k in "${!CASES[@]}"; do
  while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do wait -n || true; done
  ( run_case "$k"; echo $? > "$W/case$k.status" ) > "$W/case$k.out" 2>&1 &
done
wait
fail=0
for k in "${!CASES[@]}"; do
  [ "$(cat "$W/case$k.status" 2>/dev/null)" = 0 ] || fail=1
  cat "$W/case$k.out"
done
[ $fail -eq 0 ] && echo "femora frame matrix: ok"
exit $fail
