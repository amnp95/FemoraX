# Adaptive gravity and the two-pile bent

Read CLAUDE.md first. Use amnp95/FemoraX branch experimental/adaptive-gravity and amnp95/Femora branch verification-readable (pilot export at 9220b7c2). The macos branch carries the Mac build and progress logging. The experiment is opt-in, single-process CPU only. Production gravity still uses dynamic relaxation. Leave OpenSees read-only, ask before schema changes, and coordinate with the separate Vista scaling session. Do not edit docs/handoff.md, the design scaling section, benchmarks/scaling or Femora scaling assets.

## Reproduce the pilot

Use sibling checkouts, a CPU-only static build with Eigen 3.4, and a Python environment with Femora, NumPy, h5py and Matplotlib. Use a compute node on TACC. Load the site environment first. Check the selected preset against CMakePresets.json and disable MPI for this prototype. Run from FemoraX. Set PRESET to macos-openmp on the development Mac or vista-cpu-release on Vista.

```bash
set -eu
repo=$PWD
src=$repo/experiments/adaptive-gravity
build=$repo/build/bent-host
bin=$build/experiments/adaptive-gravity
cmake --preset "$PRESET" -B "$build" -DFEMORAX_ENABLE_MPI=OFF -DFEMORAX_BENT_PILOT=ON
cmake --build "$build" --target bent_gravity bent_dynamic bent_limits -j 8
work=$(mktemp -d "$repo/build/bent-run.XXXXXX")
cd "$work"
export PYTHONPATH="$repo/../Femora/src${PYTHONPATH:+:$PYTHONPATH}"
python "$repo/../Femora/examples/soil_structure_interaction/experimental/rotated_two_pile_bent.py"
bash "$src/run.sh" "$bin" limits
bash "$src/run.sh" "$bin" elastic > elastic.log
bash "$src/run.sh" "$bin" dynamic > dynamic.log
python "$src/verify.py"
```

The elastic run makes hybrid-elastic.bin locally. Use it only with the same model, build and numbering. It contains displacements alone. Each replay recomputes soil settlement, activates both piles and cap, checks the elastic residual, commits the elastic state and activates plasticity. The dynamic pilot reruns method D and transfers committed history in memory. Artificial damping ends before shaking. Velocity, acceleration and time reset to zero. Verify both VTKHDF files. The standalone driver generates a modified copy of the explicit runner in the build directory and links static libraries. Keep it pinned to this revision. Never point this driver at arbitrary input files.

To repeat the comparison in the same work directory after the elastic run:

```bash
for variant in A B C D; do
  bash "$src/run.sh" "$bin" "$variant" > "$variant.log"
done
python "$src/compare.py"
```

The [recorded CSV](../experiments/adaptive-gravity/results/results.csv) and [convergence curves](../experiments/adaptive-gravity/results/comparison.svg) are development observations from one eight-thread Apple Silicon run per case. Compare solver work and results. Do not use Mac times for scaling claims. Tiny rounding differences can change the adaptive path. The CSV compares the six committed element-averaged stress components over 18,900 soil bricks. It cannot establish equivalent plastic strain histories.

## What worked

The 0° model has 19,152 elements and 54,126 active equations. Soil equilibrates elastically before installation. The elastic structural solve uses up to 250 block-scaled relaxation updates and matrix-free Newton–GMRES. Switching directly to static Newton after activating plasticity stalled near 1.69 kN. The hybrid static correction also stalled near 3.36 kN. Small rejected updates concentrated horizontal residuals near surface nodes 21057 and 21050. The cause remains open.

During plastic gravity use implicit Newmark with artificial mass damping. Halve failed time steps and retry without committing. Increase successful steps by 50% when at most six corrections suffice. The cap changes from 0.01 to 0.1 s after 50 steps. Require a dynamic residual below 0.1301 N per accepted step. Require peak static imbalance excluding inertia and damping below 1.301 N plus velocity and acceleration norms below 1e-6 and 1e-4 to finish. The preconditioner uses initial stiffness diagonal entries and four dense constraint blocks of sizes 81, 81, 378 and 378. Host Eigen operations and direct device-pointer access prevent using this prototype on GPUs.

A uses gamma 0.6, beta 0.3025, alpha 2000/s and dt 0.001 s. B changes gamma to 0.9 and beta to 0.49. C adds 0.0005 s times the initial stiffness to A's damping. D estimates omega from the median positive local square root of stiffness diagonal over mass diagonal. Set alpha to 2 omega and initial dt to min(0.01, 1/omega). This is a heuristic. D needed 119 steps and 55,308 GMRES iterations, reaching 0.959 N. B used the fewest iterations. All four settled near 3.970 mm.

The explicit pilot covered only 0.05 s, with 957 steps in 23.79 s and two VTKHDF recorders. The beam limit was 58.08 microseconds, the cap limit 111.05 and the initial elastic soil limit 782.18. Safety 0.9 gave 52.25 microseconds. The full 50 s record and remaining angles have not been validated.

## Next work on TACC

1. Reproduce the CPU case and resolve the test issues below. Compare settlement, stress, reactions and residual motion with an independent reference. Verify the handoff through meaningful shaking.
2. Propose a production design for approval before integrating. Remove hard-coded stage, layout and snapshot assumptions. Handle inactive equations, distributed reductions, failed trials and material history. Keep artificial damping confined to gravity. Test elastic and plastic soil, structures, pile interfaces and activation before considering a default change.
3. Validate GPU and MPI behavior with correctness checks before benchmarking. Investigate the cost of explicit stepping and local time stepping for nonlinear interfaces. Existing local stepping has restrictions. Defer preconditioner work until later. Candidates include mass-aware blocks and a coarse soil correction.

## Mac check results

The Mac scripts/check.sh run reported four failures. The legacy Tcl column path was corrected in 755a36d and system.femora_example_vs_stored_opensees passed on rerun. Three remain open.

- system.femora_direct_export edits literal strings from earlier soil, frame and pile examples. Replace these assumptions with stable export fixtures, preserving the checks and tolerances.
- unit.PressureDependMultiYieldReference.MatchesOpenSeesAlongStrainPaths exceeds the 1e-14 reference tolerance on this Mac.
- system.nonlinear_vs_stored_opensees also has reference discrepancies. Both numerical failures were recorded in the earlier Mac test history. Investigate compiler and platform effects before attributing them to physics. Keep all existing tolerances.

Run the site checks in scripts/check.sh on the appropriate nodes. H200 and MPI validation are outstanding. The packaged CPU targets built on macOS and the regenerated elastic snapshot matched the pilot byte for byte. The comparison and dynamic results above came from the original standalone runs. The full suite of experiments was not rerun after packaging.
