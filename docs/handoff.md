# Handoff: where FemoraX stands (updated 2026-12-29)

## Everything in master and main (asked by the user, 2026-12-29)

`master` now holds the branches of the three sections below (`elem/cable-link-steel` was there before; `contact/solved-in-step` and
`feat/pml-gravity` came with `feat/many-gpus`) and `feat/waves`: FemoraWaves, the program in `waves/` with its own CMake project, tests and
license. Femora's `main` (1e6be32fb) holds its side: bridges, sites (`femora.tools.sites`), `femora.waves`, cables, links, contacts. Where the
sections below say "not pushed", that is over. No release and no tag: PyPI still has 0.4.0 of both.
Femora states in a model file only the version the model needs (1.25; 1.26 with cables, links or yielding steel plates, 1.27 with contacts
solved in the step), so femorax 0.4.0 runs every model without the new parts. A new schema version therefore needs `out.needs(major, minor)`
in the exporter of the part that uses it, not a higher number for every file.
The whole test suites on the merge (2026-12-29, Vista): vista-cpu-release 736, debug 720, ubsan 720, the H200 724, all passed. The parallel tests
were not repeated: `src/`, `tests/` and `waves/` are those of the two branches, unchanged by the merge.

## Piles, embedded nodes, contacts and absorbing layers on several processes (asked by the user, 2026-12-27; branch `feat/many-gpus`, not pushed)

Every part of a model now runs on several processes, with the file read whole or in blocks (`--distributed`): docs/design.md, "Every part
of a model on several processes". The branch is `contact/solved-in-step` and `feat/pml-gravity` merged, then three steps: PML layers, contacts
and embedded nodes, the setup in blocks. `scripts/check.sh` on the CPU node (21f68fe): debug 717, release 724, ubsan 717, all
passed. The H200 (2026-12-28, the CUDA build with MPI): 754 of 754 after one fix, message buffers with a block of memory of their own (docs/design.md,
same section); the message for a full graphics card was seen (exit 4). Two gh nodes (2026-12-28): the bridge 1.92 times faster than on one, after a second
fix: small records are written by the first process.

## Contacts solved in the step (plan approved by the user, 2026-12-27; branch `contact/solved-in-step`, not pushed)

Gaps, stops and friction without springs, explicit without a smaller step (docs/design.md, "Contacts solved in the step"): the solve, many
contacts and their speed, gravity, Femora's foundations, schema 1.27 (approved by the user), long runs, the speed of models without
contacts (unchanged, the same bits). Femora's side is on its local branch `feat/contacts-solved` (on top of `feat/cables-links-steel`, worktree
`build/femora-cables`): `element.special.node_contact`, `solved=True` on contact `node_interface` and `embedded_node_contact`; its suite 1,635
passed. The changed pages (Interfaces, Mesh Parts, Release Notes) are in the private docs preview for the user's review. It writes model file
1.27, so Femora's main needs a femorax release that reads it: both go out together.
The full check on 4010fe1 (2026-12-27): vista-cpu-release 735, debug 720, ubsan 720, the H200 723, the parallel tests 28, all
passed.
To ask the user: pushing either branch; the fix for memory that released 0.4.0 reads out of bounds on CPUs with shells (3d84228, on this
branch); whether `solved` becomes Femora's default. Later, each with the user's yes: dampers, bolts that break, soil that separates from a
pile and slips along it, several processes. Logs: /work/08189/amnp95/femorax_logs/solved_contacts_20261227/.

## Cables, links and yielding steel plates (asked by the user, 2026-12-27; branch `elem/cable-link-steel`, not pushed)

The safe parts of what a suspension bridge needs, explicit without a smaller step: Cable, Link and PlasticSteel are built, verified,
run through the kernels, are optimized and can be named in a model file (schema 1.26, approved by the user; docs/design.md, "Cables, links
and yielding steel"). Femora's side is on its local branch `feat/cables-links-steel` (worktree `build/femora-cables`): `element.beam.cable`,
`element.special.link`, `nd.plastic_steel`, `uniaxial.elastic_pp`. It writes model file 1.26, so Femora's main needs a femorax release that
reads it: both go out together. The full check on 94209bd (2026-12-27): vista-cpu-release 720, debug 705, ubsan 705, the H200 708, all
passed; the parallel tests of cables, shells, walls and tetrahedra on 2 and 3 processes; Femora's suite 1,618 passed. Waiting for the user's decision: gaps and stops, viscous dampers, bolts that break. Logs:
/work/08189/amnp95/femorax_logs/cable_link_steel_20261227/.

## Release 0.4.0: prepared 2026-12-25, not tagged

Branches `release/0.4.0` in both repositories (versions, Femora's changelog). Femora's tests on GitHub have been red since its main
writes model file 1.22 (2026-12-24): they install femorax 0.3.0, which reads up to 1.21; the nine failing tests pass with 0.4.0. A
change of the model file therefore needs a femorax release before Femora's main is green again.
Built on Vista with the release's scripts: the aarch64 CPU wheel and the Hopper program; Femora's whole suite with both 0.4.0 packages
installed 1,599 passed; `pip install femora[cuda]` with the local wheels and `model.run()` on the H200. Against the 0.3.0 programs: a
million plastic SSPbricks 123.7 -> 9.1 s (H200), 216,000 41.1 -> 10.4 s (72 Grace cores), the results within what another node order
changes. clang 22 with libc++ and Kokkos Threads builds the solver without an error. Not seen yet: MSVC, Apple's clang, x86-64 and
the other GPU programs, which a push to the branch `gpu-wheels` builds (docs/release.md). Then the steps of docs/release.md.
GitHub's first runs of all eleven GPU programs (run 51801602972): the Linux programs for 7.5, 8.0 and 9.0 passed; Windows 7.5 and 8.0
failed at a 4 GB library, Blackwell did not finish. Both fixed on `release/0.4.0` (docs/design.md, "GPU wheels", "The builds of 0.4.0");
the fixes change the sources, so all eleven are built again at the next push to `gpu-wheels`.
Logs and scripts: /work/08189/amnp95/femorax_logs/release_040/.

## Tetrahedra, then shells (asked by the user, 2026-12-24)

Built, optimized and in the model file (schema 1.23, approved 2026-12-24): FourNodeTetrahedron and TenNodeTetrahedron
(OpenSees 7c26b36, after its own fixes) on the code stdBrick has, with every nD material (docs/design.md, "Tetrahedra").
Checked on the H200 (2026-12-24: the whole suite, 639 tests; against OpenSees within 2.4e-13 elastic, 3.7e-10 yielding). Logs: /work/08189/amnp95/femorax_logs/tetrahedra_20261224/.
The shells FourNodeShell and ThreeNodeShell (OpenSees' ASDShellQ4 and ASDShellT3; plan and names approved by the user,
2026-12-24; docs/design.md, "Shells"; branch `elem/shells`, on `elem/tetrahedra`) are in the model file with the elastic section
(schema 1.24, approved 2026-12-25), on CPUs and the H200, checked against theory and against OpenSees in a whole building. The
layered section (elastic, bar and concrete layers) and the shells that carry it are verified as physics (design.md, "Shells",
step 6 a to c), run through the kernels on CPUs and the H200, 4 to 5 times faster than as first built for cracked quads (d), in the
model file (schema 1.25, approved 2026-12-25; e) and compared with OpenSees on two cyclic walls (f). Merged into master and
pushed with the user's yes (d233992, 2026-12-25). Then, both asked for by the user that day: Uniform damping on shells (design.md,
"Shells", step 7; branch `elem/shell-damping`) and Femora's side, tetrahedra, shells, layered concrete sections, surface mesh parts,
export and Tcl (Femora's branch `feat/shells-and-tetrahedra`, from its main 81b081ee), checked end to end by
`system.femora_shells_and_tetrahedra`. Both merged and pushed with the user's yes (FemoraX fb1d294, Femora 0adf7a268, 2026-12-25).
Later: `-crackPlanes` and `-eta` if the user wants them, PlasticDamageConcrete in bricks. The full check on b8f38ff (2026-12-25): vista-cpu-debug 667,
release 672, ubsan 667; the H200's suite 670 on the same sources. The full check of the damping (52c2b67, 2026-12-25): debug 676,
release 681, ubsan 676, the H200 679. Both ran in a git worktree without the Femora clone beside it, so CMake had left out, without
a message, the tests that run Femora's examples (the direct export, the frame matrix, the verification gallery); they passed
afterwards on 52c2b67, and CMake warns now. In a worktree, link the clone: `ln -s <Femora clone> <worktree>/../Femora`.
Logs: /work/08189/amnp95/femorax_logs/shells_20261224/.
For H200 test runs: NVIDIA's sharing service (`nvidia-cuda-mps-control -d`, its two directories set to folders of one's own)
lets many tests share the card: groups that took minutes take seconds. Never kill a test under it while a kernel runs: every
later test then hangs until the service is restarted.

## Five soil materials, then speed (goals set by the user, 2026-12-23)

Done: PressureDependMultiYield02 and 03, DruckerPrager, J2CyclicBoundingSurface and ManzariDafalias ported from OpenSees
955ceb0 (schema 1.22), OpenSees' errors fixed and recorded (docs/deviations.md), the four open points decided with the
user and built (PDMY03's horizontal shear, J2's stress beyond its strength, ManzariDafalias' void ratio and constants in
kPa). Then the soil kernels, the stable step, the memory order and the Krylov solvers made faster (docs/design.md, "What
costs time in the soil kernels on a GPU", "Stable time step", memory contract rule 2, "Linear solvers"): a million plastic
SSPbricks on the H200 from 122 to 8.2 s, the last fifth by storing the bricks' geometry once per shape (approved by the
user, 2026-12-24; docs/design.md, "Geometry cache"), and 216,000 on 72 Grace cores from 28 to 5.3 s. The full check on c41a120 passed: the
three Vista CPU presets (592, 1,054, 592), the H200 (592) and the 18 GPU + MPI tests. All local, not pushed; logs in
/work/08189/amnp95/femorax_logs/nd_materials_20261223/.
Known: ManzariDafalias' cyclic runs into liquefaction agree between CPU and GPU only
statistically (docs/deviations.md); two Newmark pile tests take more than an hour each on the H200.

## PML (goal set by the user, 2026-12-19): done 2026-12-19

OpenSees' `element PML` (PML3DVISCOUS) ported (d006d5c; docs/design.md, "PML"): implicit stages as OpenSees, explicit
stages with FemoraX's own staggered scheme, schema 1.20, OpenSees' five errors fixed and recorded (docs/deviations.md).
Femora: `PML3DElement.export` (0d2e435c) and the two PML examples migrated to purpose stages (5f2588ed), both local, not
pushed; the pages wait in the docs preview artifact (9kUUt6XrzH2RK96ZXmAknM). The morning report: artifact
D73JFNY8mtzQ1R9t3kvPmR (sources and data in /work/08189/amnp95/femorax_logs/pml_20261219/).
Open, for the user: reporting OpenSees' errors upstream; Femora's OpenSees export writes `Box` (no absorber in
OpenSees: `General` would fix it); the examples' beam density (explicit stages need it; the bent's first peak 6.6 -> 7.9 mm);
the bent's 0.16 m cap beams (its step 9.0e-6 s). Not built: PML on several processes, with CentralDifference, a better
lumping for coarse meshes at high frequency.
Since (2026-12-19, evening): the PML kernel applies per-element precomputed operators (3.9x on the H200, the pile example
0.85 -> 0.30 ms a step; docs/design.md, "The PML's precomputed operators"); Femora's absorber writes `General` per region
(3117aaf3: OpenSees then agrees with FemoraX within 5.8e-6 of the peak; with `Box` up to 23 % off) and the bent's cap has
five elements a side (its step 7.8e-5 s); OpenSees' PML errors in tests/reference/opensees_issues (cf307e6). With 5 %
Uniform damping in the soil the PML needs no damping of its own (stable undamped, alphaM only and with Femora's Rayleigh;
the pile head within 0.85 % between them). The big box with Rayleigh layers (to show their answer depends on the box;
the PML's moves by 6 % from the box 3 x 6 times as large) is not to be run: the user declined it.
Femora's pages (uncommitted on Femora's main, shown in the docs preview artifact): clickable plot legends, the incident
wave as a Femora plot, a 3D mesh viewer and a to-scale section and plan of the two PML examples, and the dynamic pile's
three boundaries in one movie (`scripts/dynamic_pile_movie.py`).

## Goal (set by the user, 2026-12-01): a multi-node FemoraX

Work on without waiting, session after session, until FemoraX runs one model on several GPUs / nodes. The path
(designs: docs/design.md, "Stages, Femora's export and multi-GPU"):
1. Close milestone 4: the full check (CPU presets on gg, the H200 on gh), the GPU checks owed, the Hercules campaign
   report, the milestone review (findings list first), CLAUDE.md's milestone line.
2. Activation / deactivation (general staged construction): `/regions/<name>`, `activate` / `deactivate` actions,
   stress-free activation, frozen nodes, ties connected without force; replaces FEMORAX_PILE_CONNECT_AFTER.
3. Multi-node: FemoraX cuts the whole model at start-up; one process per GPU or CPU node; border exchange; one file
   per recorder; explicit, then implicit.
4. Femora's direct export.
Stop points: the exact schema text of every file change (build in memory meanwhile), a new dependency beyond MPI,
anything that moves the stored OpenSees comparisons beyond rounding, batch jobs on the allocation unless allowed.
Progress (newest last):
- 2026-12-01, gg node: schema 1.15 (a4115ae), todo 23 (a61d0ab); the full check's CPU presets started; the Hercules
  campaign at 601 / 640 cases, no failure.
- 2026-12-01, gg node (later): the full check's CPU presets passed (debug 415, release 418, UBSan 412); the campaign
  finished (640 cases, no failure; report artifact SKZnWzxABG7stASEsR4pAd; results copied to
  /work/08189/amnp95/femorax_logs/hercules_campaign/). Activation, steps 1-2 done (03b7b0c, f30dde4, 897e3da): batches
  by activity signature, masses for any set of active batches, stress-free activation in the kernels (u_ref),
  deactivation, rows held and connected, inactive equations skipped (explicit) or identity rows (implicit, relaxation);
  tests against the closed forms of a column built in a lift and an excavation (explicit, Newton, relaxation). On the
  Hercules pile case (site 0, r1, plastic, 5 storeys) the construction sequence (FEMORAX_ACTIVATE_AFTER: the cap,
  building, piles and braces activated after the soil's elastic gravity, then the plastic re-equilibration with the
  structure's weight) runs, and its earthquake response equals the prototype's within 0.5 % (base acceleration 3.38 /
  3.40, drift 0.444 / 0.445 %, base shear 12.46 / 12.48 MN in x). Owed: schema 1.16 (approval), the H200 check,
  removing the pile prototype after 1.16. Multi-node, steps 1-3 done (55c5097, d994e6d, and the piece compile): the
  optional MPI build and src/parallel/ (OpenMPI 5.0.5 on Vista, tests on 2 and 4 processes), the cutter, each piece's
  compile step. Next: step 4, explicit stages across pieces (the force exchange of shared equations, summed masses,
  reductions, node recorders gathered; DRM, element output, implicit stages refused at first).
- 2026-12-01, gg then gh node: multi-node steps 4 and 6-8 (13d1de7, 1fb6b45, 89429c3): explicit stages, relaxation,
  Newton / ModifiedNewton / Linear with LoadControl and Newmark (CG and GMRES), staged construction, H5DRM, element output,
  constraint rows with mass blocks (OpenSees' exact pile tie) and beams across pieces; recorders gathered to the first
  process. `parallel.pieces_mpi_{2,3,4}` within rounding of one process on the CPU and on the H200 (2-4 processes sharing
  it, device-aware and host-staged exchange; the Krylov and relaxation cases to their tolerances; the explicit pile with
  OpenSees' tie to 1.5e-6 on the H200, that case's own rounding sensitivity: docs/design.md). Four hangs on two processes
  taught one rule: every decision before a collective call must be the whole model's (`combine_over_pieces`, the Krylov
  limit, the ground mass); an error on one process ends all (`Comm::abort`). The Hercules mat model on four processes
  (gravity by ModifiedNewton with GMRES, one explicit second) within its gravity stage's tolerance of one process. One node,
  1-8 processes, 72 Grace cores: the pieces cost nothing measurable (`femorax_bench_pieces`, design.md step 8).
  Step 4 of the path, FemoraX side: `schema/v0/compare_models.py` built (b77011a); the package / ModelFile proposal
  written in design.md ("Femora's direct export: the FemoraX side"), **waiting for the user's approval**.
  Owed, the user's: a run on two nodes (`scripts/vista_two_node_check.sbatch`: a batch job on the allocation), the
  approval of schema 1.16 and of the direct-export proposal, the decision on todo 24. Owed, ours: the milestone-4 close
  (full check, review), the exchange overlapped with the interior only if the two-node numbers ask for it.
- 2026-12-02, gh node: the Hercules mat model shaken 5 s from rest on four processes against one (displacements within
  9.8e-15 of the peak, accelerations 2.2e-9; design.md); the CUDA + MPI build's whole suite: 465 of 475 passed before it
  was stopped to give the full check the GPU (one timeout, `system.femora_example_vs_stored_opensees`, from the two suites
  sharing the H200: alone it passes in 25 s; the rest repeat the full check's tests or passed on their own). **Milestone 4 closed:** the full
  check on a2285bb (vista-cpu-debug 429, release 432, ubsan 426, vista-cuda-hopper90 427; logs /work/08189/amnp95/femorax_logs/gh_check_20261202/); CLAUDE.md's milestone
  line now names the multi-node goal; the review's findings and cleanup plan in docs/review-milestone4.md, **waiting for
  the user's choice** (nothing changed). Report page (multi-node results and the review): artifact QjayGSNXtaA2bhT1rHpydy.
  Next, once the user answers: the two-node run, schema 1.16 (then the pile prototype's removal), the direct export's
  package, the review's cleanups in the order chosen; the stages by purpose (design.md) after the `run_model` split.
- 2026-12-02, login node then gh node: the user approved schema 1.16 as proposed and the two-node job; asked to discuss
  the direct-export plan ("not a good plan, discuss first") and to have todo 24 explained (both before any decision).
  Schema 1.16 built (a09a207: reader, ten fixtures, README 3.11 / 3.12, the DRM layer refused in a step); the
  converter's `--activate-after STAGE:GROUP,...` writes it, the app's FEMORAX_ACTIVATE_AFTER removed (62234c4; the
  braced frame with braces activated after gravity, gravity within 1.7e-16 of the frame without braces). The two-node
  job 1189149 failed at once (the script took two lines from the CMake cache; fixed in d3cd865); **resubmit it from a
  login node** (`sbatch -A DesignSafe-SimCenter scripts/vista_two_node_check.sbatch`: sbatch is refused on compute
  nodes). Checks: vista-cpu-release and the affected tests (between milestones, the user's rule).
  Later on the same node: the converter reads OpenSees' form of staged construction (elements created after a stage,
  `remove element`; 96a5caf) and the pile prototype is removed (ae130c2: activation replaces pile_connect_after).
  Activation is complete (steps 1-5). Left for the goal, all the user's: the two-node job (submit from a login node),
  the direct-export discussion, todo 24.
- 2026-12-02, gh node (later): **the two-node job passed** (1189824, two gh nodes: every case of `parallel.pieces_mpi` on
  2 and 4 processes within rounding of one; explicit 1.94x and implicit 1.59x faster on two nodes; design.md, multi-node
  step 8). The user chose option A for todo 24 (CentralDifference refuses stiffness damping in `run_model` too). The
  user asked for Femora's direct export on a new Femora branch (after `git pull`), clean, with Femora's docstring
  standard, changing nothing else: `feat/femorax-export` from main 97a5dc91, **committed locally (6a9c8d65), not pushed: for
  the user's review** (design.md, "Femora's direct export"). Its run found that FemoraX wrote `$pid` literally in recorder
  file names (fixed). Femora's pytest suite on the branch: the same 4 failures as on main (pre-existing, unrelated) and
  10 new tests passing. Next: the user's review of the branch; then the remaining components (sections, beams, Uniform
  damping, Plain patterns, H5DRM, regions and activation steps, constraints of other kinds) one family at a time.
- 2026-12-02, gh node (later still): Femora's export, steps 2 and 3, **committed locally on `feat/femorax-export`
  (707fcb25 structures, c3878444 soil-structure), not pushed: for the user's review** (design.md, "Femora's direct
  export"). FemoraX: `system.femora_direct_export` (the soil column identical, the braced frame within 1.1e-10, the pile's
  interface equal), `compare_models.py --group`, the converter drops nonexistent tags from Rayleigh regions. To tell the
  user (Femora's side, not changed): the Tcl export rounds masses to 8 digits and coordinates to about 6; `EqualDOF` and
  `RigidLink` `to_tcl` join several slaves without newlines; `eleLoad -beamUniform` without Wz and `-beamPoint` without Pz
  are invalid in 3D OpenSees; GlobalRegion damping writes nothing in Tcl, so examples use a Tcl `rayleigh` action, which
  cannot be exported. Waiting on the user: the branch's review; an activate/deactivate API in Femora; schema forms for
  the remaining actions. Then step 4 (10c77b07): embedded nodes as `/constraints/mp/embedded_node`; every Femora component
  with a schema form is exported (design.md lists the rest).
- 2026-12-02, gh node (end of the session): the user's decisions on the export: Femora's actions without a schema form
  stay refused; elasticBeamColumn is written as a dispBeamColumn with two points (Femora 61d03bbd; docs/deviations.md:
  OpenSees 955ceb0 fails on Femora's elastic cantilever tutorial, uninitialized `Avy`, `Avz` in ElasticBeam3d's section
  constructor); the Femora branch stays local (5 commits on main 97a5dc91: 6a9c8d65, 707fcb25, c3878444, 10c77b07,
  61d03bbd); Femora's suite there: the 4 failures of main, 1041 passing. **Next session (the user, a 6-hour gh node):**
  (1) write the plan for activation in Femora (`model.actions.activate` / `deactivate` by mesh parts or element tags; the
  FemoraX export as schema 1.16's steps; the OpenSees Tcl: `remove element`, and activated elements created at their
  step, which changes Femora's Tcl exporter, with a warning that OpenSees' late elements are not stress-free) and wait
  for approval (written: design.md, "Activation in Femora: the plan"; approved the same day with the API as written and
  **FemoraX only for now**: `to_tcl` refuses, `export_tcl.py` unchanged); (2) build it on `feat/femorax-export`; (3) the full `scripts/check.sh` at the end of the node; (4) a plan
  for merging Femora and FemoraX (the user's idea: FemoraX as Femora's solver, Femora still alive; suggested: Femora
  brought into FemoraX by `git subtree` with its history, Femora installable as pure Python, FemoraX an optional
  backend; to settle first: FemoraX's license, since its OpenSees-derived code limits use while Femora is Apache-2.0;
  the direction; CLAUDE.md rule 5 and the schema contract change). Still open: the milestone-4 review items.

A note for a new Claude Code session (for example on TACC) that does not have the earlier
conversation. `CLAUDE.md`, `docs/design.md` (Roadmap), `docs/todo.md` and the git log are the
full record; this file adds what they do not say yet. Read it after `CLAUDE.md`.

- 2026-12-04, gh node (2 hours): the user approved the plan "Stages by purpose" (docs/design.md): purpose stages
  `gravity` / `static` / `dynamic` in Femora with `to_tcl` defaults for OpenSees, schema 1.17 as proposed, `static()`'s
  components optional; activation's actions part of it. The next long goal: that milestone (A FemoraX, B Femora's
  branch, C both backends compared, D close). Asked by the user: a very large run (about 500 million elements) as a
  Slurm job. Then decided (docs/design.md, "Stages by purpose", extensions): FemoraX first (A, then scale-out E toward
  10-15 billion elements: parallel read / cut / numbering, 64-bit global numbers, one VTKHDF file per recorder written
  by every process with parallel HDF5, region recorders, a generator; F1 fully plastic scaling jobs on gh and gg),
  then Femora's API in one pass (B), the verification tutorials (C), the benchmark page (F2), close (D). VTKHDF is the
  one output (text and MPCO deprecated in Femora). The user sets the goal text (in this session's transcript; it mirrors
  the extensions) at the start of the next session and pushes at the end. **The full check.sh is owed:** started at
  19:2x, stopped at 19:45 when the node ended (the three CPU presets built, the CUDA build in internal_force.cpp, no test
  run); run it first next session.

- 2026-12-10, Lonestar6 gpu-a100 node (job 3664882): the user set the goal of the stages milestone (A, E, F1, B, C, F2,
  D; the goal text in this session's transcript). The owed full check.sh started first (43821eb; the A100 preset's
  first test-suite run). **A done** (schema 1.17: the reader, 24 fixtures, `io/purpose_stages`, the adaptive explicit
  step; `PurposeStages.*`; `parallel.pieces_mpi_*` on 2-4 processes with Intel MPI 21.19); the purpose steps' Newton
  test tightened from 1e-6 to 1e-8 of the largest unbalanced force after the pieces showed 8e-4 of the peak
  acceleration at 1e-6 (3.6e-6 at 1e-8, 2.8 Newton iterations a step). The H200 check of A is owed. E started: the plan
  in design.md ("Scale-out: each process its part"); schema 1.18 (64-bit tags, region and station VTKHDF recorders)
  drafted and asked; Lonestar6 has `phdf5/1.14.6` for gcc 13.2 + impi 21.19.
  The owed full check on 43821eb: the three CPU presets passed (433 / 436 / 433); the A100 preset's first suite run
  failed 30 tests, all out of the card's memory: Kokkos maps every process of one ctest to the same GPU (its "random"
  mapping seeds a linear congruential generator with the process id, and nearby ids give the same device), so 32 tests
  shared one A100 while two sat idle. Rerun as one ctest per GPU (`CUDA_VISIBLE_DEVICES`, `-I k,,3`, 10 each): 432 of
  434 pass; the two failures are timeouts of the frame models (`system.femora_direct_export`,
  `system.femora_braced_frame_matrix_vs_opensees`), whose many small launches starve on a time-sliced GPU (the first
  passes alone in 50 s). `scripts/check.sh` now splits a GPU preset that way, at most 6 tests per GPU. Scale-out parts
  1-6 committed (77350e6, 7a9bb6a): `femorax run --distributed`, global equation numbers 64-bit, recorders without
  whole-model vectors, one VTKHDF file written by every process (phdf5) or by the first (serial HDF5). A bug found by
  the 3-piece box test and fixed in part 6: a laminar side node held by a piece that does not own its equation was
  recorded by nobody (`Subdomain::reports_node`). The sand box's differences across cuts (4e-4 of the peak
  acceleration) are its own rounding sensitivity (one process with another node order: the same). F1: the plan and
  `benchmarks/scaling/vista_scaling.sbatch` are ready; Vista jobs cannot be submitted from Lonestar6, so F1 needs a
  Vista session. Femora's `feat/femorax-export` is already on Femora's current main (97a5dc91, fetched 2026-12-10).
  Scale-out part 8, the first measurement: a 10-million-element sand box (SSPbrick, PDMY) on one CPU node, one process
  65.9 GB, four processes reading the whole model 17.6 GB each, four with `--distributed` 16.9 GB each (compile 40 s ->
  3 s); about 232 s of each run went to the explicit stage's start (every element's exact stable step and its 13
  reference eigenvalues: 2.8 ms of core time per element), recorded in design.md (part 8). **B done on Femora's branch**
  (two local commits, not pushed: 00f268f5 purpose stages and activation actions, de547dd1 the node and MPCO recorders
  deprecated; design.md "B, Femora's API"). Femora's suite: 1063 passed, 3 failures that the branch head had before.
  Decided here (to confirm with the user): the FemoraX export keeps writing Node recorders until VTKHDF recorders of a
  selection exist (schema 1.18, asked), instead of refusing them now, so no station output is lost meanwhile; the
  cantilever tutorial keeps its node recorder (an existing tutorial; new ones use VTKHDF). `system.femora_direct_export`
  gained the braced frame with its braces activated after gravity through `model.actions.activate`, against
  `--activate-after` (passes with the wtE MPI build at 7a9bb6a; pytest for Femora's suite installed with `pip --target`
  in the session's scratch folder, not in `.venv-ls6`). C started: the pattern (each case a Femora script that writes
  `opensees/<case>.tcl` and `femorax/<case>.femorax.h5`, runs whichever of FEMORA_OPENSEES and FEMORA_FEMORAX is set,
  overlays both VTKHDF outputs and fails beyond its tolerance; a shared `backends.py`); a first cantilever draft in the
  session's scratch (femora.results found no points in the beam's VTKHDF: to look at). The A100 preset is being rebuilt
  at 7a9bb6a (the writer now writes 1.17, which the 43821eb build cannot read) to rerun the frame matrix test alone.
  **C, the verification gallery** (Femora's branch: `examples/verification/<case>.py`, `website/docs/verification/`;
  FemoraX: `system.femora_verification.<case>`, `tests/system/femora_verification/verification_check.sh`). Each page
  compares the same procedure in both programs and each program's own default. Done: the cantilever (closed form within
  1.2e-15), the layered elastic column (2.1e-10; the transfer function within 1.4 % in frequency), the nonlinear column,
  the braced frame (the Kobe record 1.2e-7: the force beams' element tolerance; a pushover 6.2e-9), an RC fiber column
  (Concrete02, added to Femora: 6.5e-11), staged construction (FemoraX against the closed form, 3.8e-11), Uniform damping
  (1.8e-12 / 3.7e-11 with OpenSees' fit; FemoraX's fit 5.00 / 5.05 % for a 5 % target; Femora gained
  `uniform(..., fit=)`). Findings to keep:
  - The implicit purpose stage lets each program use its own Newton test (OpenSees' default procedure: an absolute
    EnergyIncr of 1e-8; FemoraX: 1e-8 of the largest unbalanced force), so "the same procedure" on each page is a
    detailed analysis given to both. On small motions OpenSees' absolute test stops Newton before it has converged: on
    the Uniform-damped oscillators (millimetre motion) it lost part of the damping force (4.39 % against 4.49 % with a
    tight test, which equals FemoraX's). Femora's default OpenSees procedure may be too loose for small models: to tell
    the user, not changed.
  - The loose sand of the nonlinear column depends on the Newton test once it yields: FemoraX alone moves by 1.3e-3 of
    the peak acceleration between EnergyIncr 1e-8 and 1e-10 (neither program converges below about 1e-10), so OpenSees
    and FemoraX agree there to 6.3e-4, not to rounding (the test allows 2e-3).
  - OpenSees 955ceb0 aborts in `wipeAnalysis` (`TransformationFE::~TransformationFE`, munmap_chunk) with
    EmbeddedBeamInterfaceP elements under the Transformation handler; Femora's pile example uses the Penalty handler,
    and the pile page gives OpenSees that procedure through the stage's `opensees=` override.
  - The pile with OpenSees' exact tie: neither of FemoraX's static solvers reaches it on Femora's pile mesh (the
    Krylov solve, as design.md found; dynamic relaxation: the unbalanced force still 0.25 of the largest after 1,000,000
    pseudo steps, its lumped density-scaled masses do not see the tie's mass blocks). The page reaches the static
    state by a damped explicit run to rest (the load ramped over 1 s by a Linear series, `load_const`, alphaM 40 until
    3 s): FemoraX 7.277 mm, 951 kN m; OpenSees at penalties 1e8 / 1e10 / 1e12 / 1e14: head 3.2 / 0.12 / 0.015 /
    9.7e-4 from it, moment profile 0.90 / 0.10 / 0.098 / 7.1e-3. A Plain pattern with a Path series is still refused.
  - Femora's `TransferFunction.createDRM` writes the H5DRM acceleration dataset in the record's unit (g for a record
    in g) and the displacements in metres. OpenSees (`drm_direct_read`) and FemoraX both read both datasets, so they
    agree with each other either way (1.6e-8), but a consistent-mass DRM layer then follows the free field within
    1.9e-3 of the peak displacement instead of 2.5e-4 (a lumped-mass layer: no effect, the mass couples no node across
    the layer). Femora's to fix (existing behaviour: for the user); the DRM page makes the file consistent. OpenSees
    also stops with an HDF5 error at the DRM file's last sample: the page ends before it.
  - The A100 and the frame matrix: alone on one A100 the test still timed out (its 12 cases share the GPU), and its
    pushover's GMRES with Jacobi stopped at step 53 of 54 (4,500 kN; step 56 on CPUs). The matrix pushover now goes to
    4,000 kN in 48 steps (CPU 1.5e-14) and `matrix_check.sh` takes how many cases run at once.
  - F1's OpenSees side: `benchmarks/scaling/make_box_tcl.py` writes the scaling box as OpenSees Tcl (gravity with
    ProfileSPD: UmfPack's 32-bit memory fails near 300,000 equations and SparseSYM diverges on this model; the
    shaking with ExplicitDifference and a diagonal system at FemoraX's step). On the 4 x 4 x 100 column the two
    programs' top displacements agree within 8.8e-6 of the peak to 0.5 s (FemoraX then shortens its step), peaks and
    final settlement (-0.494 m) to four digits; OpenSees takes 18.8 ms a step on one core for 1,600 PDMY bricks.
  **The milestone's code review** (366836c..HEAD, the code-review skill at high effort): seven findings, each checked
  in the code and fixed: (1) the distributed setup kept one retained node per constrained node (harmless in accepted
  models, which FemoraX refuses when a node has two equalDOF commands, but the refusal then came as a crash); (2) a
  model read in blocks skipped the reader's validation: the checks that need no whole model now run in the reader, and
  the references to nodes and elements (masses, fixes, ties, loads, damping regions, recorders, regions, activation
  steps; the uniform excitation's DOF) are checked by the setup through its directories, each process its share
  (`parallel.distributed_refused_2`); (3) an explicit purpose stage could re-step after its last step; (4) nodes no
  element uses were given to piece 0 without the nodes they are tied to (a crash, reproduced with the old binary);
  (5) a nodal mass on a piece border took the damping region of its owner's elements only (4.6 % of the peak on 3
  processes with the old binary, reproduced), now resolved over every piece holding the node; (6) equal steps could
  exceed the stable step by 1e-12 at a safety factor of 1; (7) the scaling job kept a failed generator's partial file
  as the model. Tests: `parallel.distributed_box_ties_{2,3,4}` (tests/parallel/add_ties.py), the refusal test.
  The fix of (6) first made equal steps strict, which broke the DRM gallery case on every preset: its record step,
  a difference of two times, sits a rounding below 0.4 / 400, so the implicit stage took 401 steps where OpenSees
  takes 400 (2.4e-3 apart instead of 2e-12). Equal steps keep their rule (a span within rounding of a multiple takes
  the multiple; `PurposeStages.EqualStepsTakeTheMultipleWithinRounding`), and only the explicit stage, whose bound is
  the stable step, takes one more step when its step would exceed the stable step itself.
  The full check on 08e1c88 (2026-12-10) also showed: the GPU suite's three shares each ran the fixture setup
  (`io.make_fixtures`) at once and corrupted the fixtures (check.sh now runs the setups once, then the shares
  without them: each test once, 483 + 1); the gallery's cases past their timeouts in Debug and UBSan builds (now
  registered on Release host builds only); `system.femora_direct_export` past 600 s on a shared A100 (1,800 s on
  device builds); check.sh ended with 141 in its own `grep | head` listing of failures (now `grep -m`). UBSan found
  no runtime error. The full check on 21234c0 then passed: Debug 442, Release 454, UBSan 442, the A100 443 (its three
  shares and the fixture setup; the frame matrix 1,425 s, the direct export 753 s). The F2 page's one-node section is
  on Femora's branch (d85391e8).
  The milestone's report page: artifact LsK5w8Gwt37Q29xp83WtRN ("Purpose stages milestone").
  **What is left of the goal, and where:** (1) on a Vista gh node: the H200 check of A (`scripts/check.sh` there, with
  `FEMORAX_MODULES` as CLAUDE.md says) and of everything since; (2) F1 from a Vista login node, within the budget
  (64 gh / 32 gg nodes and 2 hours a job, 400 node-hours): build the two phdf5 builds of
  `benchmarks/scaling/vista_scaling.sbatch`'s header (on a gh and a gg node), then from a login node
  `benchmarks/scaling/vista_submit.sh <allocation> --dry-run` and, if right, without `--dry-run`: the corrected plan of
  design.md (10 million SSPbrick per H200 and 25 million per gg node, which keep the geometry cache; 15 million per
  H200, the first plan, would have been refused by the memory check), 344.5 node-hours of time limits; its gg weak
  series includes scale-out part 8's 100-million-element box on 4 gg nodes; (3) F2: the Vista section of
  `website/docs/verification/performance-and-scaling.md` on Femora's branch from the jobs' outputs, collected by
  `benchmarks/scaling/collect.py` (the Lonestar6
  section is done); (4) part 7 (region recorders) when schema 1.18 is answered. D was done on Lonestar6.
- 2026-12-11, Vista gh node (idev, DesignSafe-SimCenter): the user approved schema 1.18 as drafted (the rigid diaphragm's
  `master` may be int64 too), the scaling jobs on DesignSafe-SimCenter and the plan. The owed full check.sh started on
  b51024d (the H200 check of A and of everything since). **Schema 1.18 built** (branch `schema-1.18`, worktree
  `build/wt-schema-1.18`): `io::Tag` (int64) from the reader through the compile step, the distributed setup and the
  recorders; a `-Wconversion` audit against the tree before found 45 silent narrowings of tags to int32 and none after
  the fix (design.md, part 7); VTKHDF recorders of a region (attr `region`, with `elements` the union) and of stations
  (`nodes`, VTK_VERTEX cells, node responses only), on one process and across pieces; `make_box.py --tag-offset`; 18
  fixtures; tests `system.vtkhdf_recorders_of_a_selection_{elastic,big}` and the box tests' variant `big` with the three
  new recorders in every variant (each recorder holds the whole-box recorder's values bit for bit); `femora.results`
  reads the station and region files. Femora's branch: `model.recorder.vtkhdf(..., nodes=[...])` (FemoraX only: its
  `to_tcl` refuses, naming `model.export`), the exporter writes 1.18; its export, signature and stage tests pass (361).
  Not done, for the user: whether the FemoraX export should now refuse Node recorders (the plan of 2026-12-10) or keep
  writing them (the gallery's cantilever and the export tests use them).
  The checks: the owed full check.sh on b51024d (`/work/08189/amnp95/femorax_logs/gh_check_20261211/`): vista-cpu-release
  454 of 454, the H200 440 of 440 (A's H200 check), vista-cpu-debug 442 of 442 and vista-cpu-ubsan 439 of 439 once
  `system.femora_direct_export` was run again: it had failed on both because Femora's exporter had been raised to 1.18
  while the check ran a FemoraX that reads 1.17 (Femora's working copy was set back to 1.17 until the check ended; never
  change Femora's exporter version while a check of an older FemoraX runs). Then check.sh on the schema 1.18 commit
  (04c7f1b, in its worktree): the H200 443 of 443, the CPU presets all but the two Tcl conversion tests, which asserted
  1.17 (fixed in the commit); the tests that need the Femora clone beside the tree (the direct export, the braced-frame
  matrix) passed on the merge into dynamic-relaxation on the three CPU presets and the H200. The MPI build:
  `parallel.distributed_box_*` (elastic, pdmy, ties, big), `pieces_mpi_*`, `comm_mpi_*` on 2-4 processes passed.
  One node measured with the jobs' own builds (design.md, "One node measured on Vista"): every limit holds; the stdBrick
  limits lowered (the plan 305.5 node-hours); an nsys profile names the start of an explicit stage (the stable step's
  reference eigenvalues, 25 s per million SSPbrick on the H200). Femora's suite on the branch (6936a315) on Vista: 1,076
  passed, 24 skipped, 4 failed: the three of the branch head before this work and `test_aisc_examples_execute` (from
  Femora's main, 7fed3a49: two fiber-section areas compared with `==`, which differ by 1.2e-16 on aarch64 and agree on
  Lonestar6's x86; Femora's to fix, not changed here). Report page updated (artifact LsK5w8Gwt37Q29xp83WtRN). **Next:**
  the user submits the jobs from a Vista login node (`benchmarks/scaling/vista_submit.sh DesignSafe-SimCenter`; both MPI
  builds are made at 7363e22 with `femorax-commit.txt`); then `benchmarks/scaling/collect.py` on the outputs and F2's
  Vista section on Femora's branch; the Node-recorder question stays open.
  Later the same day: Femora's branch gained F2's one-node Vista section (898942c5: the four runs above, with their CSV,
  `performance-vista-onenode.csv`); the Femora branch is not behind Femora's main (97a5dc91). A review of 04c7f1b by a
  separate agent found two faults, fixed in 3abe0d0 (design.md, end of "Part 7 and 64-bit tags"): a station on a fully
  fixed node was written by no piece when several processes cut the whole model (without `--distributed`), and a piece's
  region / list / station recorder staged every node it reports; also tags of 2^53 or more refused (exit 3), a
  non-negative `dir_of`, the writer's int64 limited to tag names. Each fix's test was seen failing without it. The full
  check on 3abe0d0 (this is the milestone's final check, point D): vista-cpu-debug 445, release 457 (the gallery's nine
  cases, the direct export, the frame matrix), ubsan 442, the H200 443, all passed; the CPU MPI build
  (`build/vista-cpu-release-mpi-dev`, made for this: the jobs' builds stay at 7363e22, whose `--distributed` runs with
  Node recorders these fixes do not touch) passed pieces_mpi 2-4, distributed_box_*, the fixtures. Found on the way: the
  MPI tests run together under `ctest -j` slowed each other 30-100 times and timed out; `parallel.pieces_mpi_*` now share
  a RESOURCE_LOCK, and run the MPI build's tests with `OMPI_MCA_hwloc_base_binding_policy=none` (without it every
  `mpiexec` binds its ranks from core 0). Job submission from compute nodes is refused ("Job submission is not allowed
  from this host"), so **next** is unchanged: the user submits from a login node. Ready for the outputs:
  `collect.py` checked on the four real one-node logs wrapped in the job script's header (every field parsed), and
  Femora's `examples/verification/scaling_plot.py` (5a5e4094: weak and strong scaling figure, the page's table with
  node-hours per simulated second), checked on synthetic rows: collect the outputs into
  `website/docs/assets/verification/performance-vista-scaling.csv`, run the script from Femora's root, write the section.
- 2026-12-11, gh node (idev to 17:53): the user submitted the 17 jobs at 12:17 (DesignSafe-SimCenter, 305.5
  node-hours of limits). Finished by 15:40, all exit 0 (`femorax-scaling.<job>.out` in the repository root, untracked):
  gh weak 1, 2, 4, 8, 16 nodes (10 million SSPbrick a node: 232, 237, 242, 243, 248 ms a shaking step, about 16 min a
  run), gg weak 1, 2, 4 (25 million a node: 567, 624, 558 ms; the 2-node run 10-20 % slower in gravity and shaking alike
  with a balanced cut and fewer border nodes than the 4-node run: most likely two slower nodes, reported as measured),
  gg strong 500 million on 32 nodes (411 ms, 32 min, 99 GB a node). 24.8 node-hours used by those six. Still queued
  (Priority) at 15:40: gg 8, 16, 20, 32 stdBrick; gh 32, 50, 64, 64 stdBrick. **Next:** when every job has left the
  queue, `collect.py` into Femora's `performance-vista-scaling.csv`, `scaling_plot.py`, the page's "Many nodes (Vista)"
  section, then the report artifact (LsK5w8Gwt37Q29xp83WtRN) and CLAUDE.md's milestone line.
  OpenSees / OpenSeesMP where they can run, done the same day: `make_box_tcl.py --parts` (2fb2418) and the one-node
  comparison (design.md, "Fully plastic scaling jobs"; Femora 44d5a270): at 102,400 elements OpenSeesMP 32.2 ms a step
  on 72 Grace processes, FemoraX 5.31 ms on the same cores, 2.31 ms on the H200; OpenSeesMP's gravity 1,442 s. The
  group's OpenSees module is in `/home1/08189/amnp95/modulefiles` (a `module reset` drops that path: `module use` it
  first); its OpenSeesMP's `system Mumps` crashes in MUMPS' initialization, use `ParallelProfileSPD`.
  Agreed with the user for what follows: the user works on a Mac with their own agent, through GitHub (Vista needs a
  GitHub SSH key first; the 86 commits of `dynamic-relaxation` and Femora's branch are not on GitHub yet): Femora
  branch `verification-readable` from `feat/femorax-export` (readable verification scripts, the pages' wording; the
  scripts keep their names, `FEMORA_OPENSEES` / `FEMORA_FEMORAX`, the current folder and a failing exit, the contract
  of `system.femora_verification.*`), FemoraX branch `macos` from `dynamic-relaxation` (a macOS CPU preset). Ours
  meanwhile: only `performance-and-scaling.md` and its files in Femora; `docs/`, `benchmarks/scaling/` in FemoraX.
  On handback: fetch, the full check for FemoraX (src changes), the nine verification cases for Femora, then merge.
  Later the same day (17:20): gg weak 8 nodes (200 million, 630 ms, 49 min) and 16 nodes (400 million, 586 ms, 44 min)
  finished, so both weak series are complete (gh 1-16: efficiency 0.94 at 16; gg 1-16: 0.97 at 16, the runs within
  +-6 %); 52.5 node-hours used by the eleven finished jobs. Running at 17:20: gg 20 (500 million, strong) and gg 32
  stdBrick; queued: gh 32, 50, 64, 64 stdBrick. Both branches pushed to GitHub at the user's request (FemoraX
  `dynamic-relaxation` 2eeaf80 to origin; Femora `feat/femorax-export` 44d5a270 to the user's fork `fork`); later
  local commits are not pushed (Femora abcb5b3e: the weak panel of `scaling_plot.py` on a linear axis from zero, the
  log axis exaggerated the gg spread). The report artifact shows the interim results (version 1797030918-7ca7).
  Asked by the user at the end of the session: more plots for the page, all from data at hand (efficiency beside the
  times; throughput, element-steps per second per node or GPU, against model size from the one-node sweeps; cost and
  energy per simulated second, GPU nodes against CPU nodes; each run's time breakdown), and a roofline of the main
  kernels on the H200 and Grace from one `benchmarks/run_all.sh` run on each node type (an interactive node, about an
  hour each; not decided). `collect.py` now reads each job's energy from sacct (`energy_mj`; the average power per
  node varies from 307 to 571 W between similar jobs: understand that before the page uses it). At 17:40 the gg 20
  and gg 32 stdBrick jobs were still shaking; the four gh jobs still queued.
  17:44: both finished, exit 0. gg 20 nodes, 500 million SSPbrick (strong): 703.0 ms a step, 47.3 min (against 410.7
  ms on 32 gg nodes: 1.71 times faster on 1.6 times the nodes; at 20 nodes each node holds 25 million, as the weak
  series, yet its step is 12-24 % above that series' 567-630 ms: look at its border sizes when writing the section).
  gg 32 nodes, stdBrick 160 million: 616.8 ms a step, 52.9 min (setup 575 s, most of it the force kernels'
  auto-tune on stdBrick). Left: the four gh jobs (32, 50, 64, 64 stdBrick), queued.
  Femora 82d3513e: the page's "Many nodes (Vista)" section written from these 13 runs, marked interim (CSV with
  energy, figure, table, three findings). **Next:** when the four gh jobs finish, run collect.py and scaling_plot.py
  again (the same commands), replace the interim note and add the gh strong-scaling and GPU-against-CPU findings,
  the extra plots if the user wants them, then the report artifact and CLAUDE.md's milestone line.
- **2026-12-15: the goal of 2026-12-04 done.** The four gh jobs ran on 2026-12-11/12 (exit 0): weak 32 nodes 248.4 ms
  (efficiency 0.93), 500 million on 50 and 64 nodes 250.3 and 194.5 ms (1.29 for 1.28 times the nodes; the whole run
  11.9 min on 64), stdBrick 128 million on 64 nodes 83.1 ms. Femora 3e7882d4: the page's "Many nodes (Vista)" section
  final (17 runs, 143 node-hours; the table of the largest runs; GPU against CPU: SSPbrick the same node-hours, stdBrick
  three times cheaper on the H200). docs/design.md: "The 17 jobs". Femora's suite on feat/femorax-export (Vista gh,
  pytest installed with `pip --target` in scratch): 1,076 passed, 4 failed: the three of the branch head before (two
  interface-manager tests, the workflow-docs test) and `test_aisc_examples_execute`, which fails on Femora's main on this
  aarch64 node too (an exact float equality of two fiber-section areas, 0.016854934032000064 against ...31999946).
  FemoraX: no source change since the full check on 3abe0d0 (benchmark scripts and docs only), so it stands.
  **The user's Mac work (report pasted 2026-12-15) is on GitHub, not merged:** FemoraX `origin/macos` (macOS presets,
  `femorax modes`, MPI capability report, gravity progress log) and `origin/experimental/adaptive-gravity` (an opt-in
  CPU implicit gravity for the two-pile bent; production gravity stays dynamic relaxation); Femora
  `fork/verification-readable` (45 commits: `model.run()`, a macOS wheel, `fm.info()`, saved-run results, tutorials and
  examples reworked, the Verification gallery retired from navigation, the scaling page moved under Technical Reference
  with its file path unchanged, so 3e7882d4 does not conflict with it). Its report lists three open failures of
  FemoraX's suite on the Mac (`system.femora_direct_export`: substitutions written for the scripts before
  verification-readable; PressureDependMultiYield's strain paths beyond 1e-14 on Apple Clang; the stored nonlinear
  stdBrick comparison). **Next, decided by the user:** whether and how to merge the Mac branches (the agreed handback:
  fetch, the full check for FemoraX, the verification cases for Femora, then merge), and the next milestone.
- **2026-12-15, later (gh-dev c642-082). Decided with the user:** the Mac is no longer used; everything continues on
  TACC. Order: (1) merge the Mac branches here (FemoraX `origin/macos` into `dynamic-relaxation`; Femora
  `fork/verification-readable` into `feat/femorax-export`; both trial-merged without conflicts; every Femora path the
  FemoraX tests run exists on verification-readable, the nine verification scripts included), then the full check and
  the nine cases on the merged code; (2) fix what fails (`system.femora_direct_export` substitutions for the rewritten
  scripts; Femora's 4 failures; the Apple Clang numerical differences only if macOS stays a target); (3) into the main
  branches (FemoraX `master` is a fast-forward of 94 commits; Femora a pull request to GeotechUW/Femora main), asking
  before each push; (4) a scalable gravity option from the Mac experiment (`experimental/adaptive-gravity`: damped
  implicit steps with adaptive size converged on the two-pile bent where dynamic relaxation stalls at 1.7-3.4 kN; the
  prototype uses host Eigen and dense blocks, so plan it on the device with the constraint blocks as a preconditioner;
  plan first); (5) the license (FemoraX has none; OpenSees-derived code; Femora is Apache-2.0); (6) last, the PyPI
  release (Femora 0.1.0.7 is on PyPI). Pushed today: FemoraX dynamic-relaxation db6d9a6, Femora feat/femorax-export
  3e7882d4 (the user's yes).
  **The confirming full check on db6d9a6 passed:** vista-cpu-debug 445, release 457, ubsan 442, the H200
  (vista-cuda-hopper90) 443 tests (66 min for the H200 suite: the node also converted the DRM files and ran a CPU case).
  **The first Hercules campaign is on record:** job 1185710, 8 gh nodes, 2026-12-01 11:35-17:45, 640 cases (8 sites x
  10 realizations of set L x {no_basin, plastic} x {five, ten storey} x {mat, pile}), all with 1,751 finite samples;
  the report `/scratch/08189/amnp95/femorax_hercules/hercules_campaign_report/index.html` (2 December). /scratch is
  purged: the user was told to copy it to /work or Corral.
  **Two more realization sets, M and R, ready to submit** (the user's friend's raw Hercules output,
  `/scratch/08458/wz_tacc/share/Pedro/Result_for_Amin/outputfiles_{M,R}/sourcefiles1-10/drm_boxes_fullDomain`: the
  same 8 boxes, 5,254 points, 4,500 steps at 0.02 s as set L): `/scratch/08189/amnp95/femorax_hercules_{M,R}/`
  (README.txt), each the first campaign's layout with the same `bin/femorax` (sha256 a4ed3cab..., 74db892), the same
  `frozen/`, the case script with only C and SRC_DRM changed, and `prepare_drm.sh` running the user's
  `convert_v2_all_boxes.py` then `drm_for_femorax.py`, both unchanged (the user's choice: exactly the first campaign's
  procedure). The frames, checked in the files (the user asked): the raw output is (North, East, down); the converter
  keeps positions raw and writes the motion (East, North, down) for OpenSees, which turns positions only and negates z;
  the FemoraX copy swaps x and y back, and FemoraX turns positions and motion with the model's transform
  [[0,1,0],[1,0,0],[0,0,-1]] to (East, North, up). All 160 DRM files made (6 s a box) and checked: datasets, shapes,
  metadata, positions, internal flags and data locations as the first campaign's file of the same site, bit for bit;
  the FemoraX copy equals the raw motion exactly (box 0). One case end to end on the CPU build (`femorax_cpu`, set M,
  site 0, realization 1, plastic, five storey, pile): 12.5 min, the stable step and gravity as the old run,
  check_format.py 0 differences, 1,751 finite samples; its run and results deleted so the job reruns it on the GPU
  (its model kept; logs in `logs/test_cpu_20261215/`). M1 moves site 0 more than L1 (peak East ground displacement
  1.26 against 0.39 m): the input. **To do:** the user submits from a login node `sbatch
  /scratch/08189/amnp95/femorax_hercules_M/scripts/all_sites.slurm` and the same for `_R` (8 gh nodes each, 9 h
  limit, about 50 node-hours each as the first campaign's 6 h 10 min), then the report (`scripts/report_hercules_campaign.py
  --input-dir .../results --output-dir ...`) per set.
  **2026-12-16, gh node (the FEMORA AI session, item 9 of its goal):** the Mac merge (dc668ee) failed two Femora tests
  (`system.femora_direct_export`, `system.femora_braced_frame_matrix_vs_opensees`): Femora's rewritten examples run FemoraX
  themselves. Fixed in 4a49613 (the tests read the examples as of Femora 3e7882d4 with `git show`, `FEMORA_EXAMPLES_COMMIT`;
  the converter reads `region -nodeOnly ... -rayleigh`; `building.region`); CLAUDE.md gained the two Eigen exceptions
  (ad091ed). **The full check on ad091ed passed:** vista-cpu-debug 445, release 457, ubsan 442, the H200 443. Femora: the
  earthquake frame case skips without FemoraX (c6118223); its suite 1,120 passed, 36 skipped, the four older failures
  (explained in `/work/08189/amnp95/dev/femora-ai/docs/for_the_user.md`). Found by FEMORA AI's models, not changed: no
  caller of `crd_transf_3d_geometry` reads its status, so a beam whose `vecxz` lies along it passes `femorax check`
  (schema 3.3.2 says it is checked) and the run fails in the solver ("Jacobi: N zero diagonal entries") without naming it;
  the fix is a host check naming the element (invalid, exit 4) with a fixture. Sets M and R (jobs 1232304, 1232312) were
  running at 00:50. Nothing pushed. The full check on 1b4eca4 (this branch's head, docs only since ad091ed) passed too:
  445 / 457 / 442 / H200 443.
  **The fix, on the local branch `fix/beam-orientation-check` (merged into dynamic-relaxation on 2026-12-17,
  approved by the user):** `io::check_beam_geometry` (model_reader.cpp) runs every beam element's transformation through the
  physics' own `crd_transf_3d_geometry` when the model is read (`read_model`) and on each piece's model in the
  distributed setup; a zero length or a vecxz along the member is invalid (exit 4), naming the element, its direction
  and the transformation. Two reader fixtures, a beam case in `parallel.distributed_refused_2`, the schema's sentence
  (3.3.2: "checked when the model is read"). The full check passed (445 / 457 / 442 / H200 443) and the MPI build's 18
  parallel tests.
  **2026-12-17, gg node: a general gravity (the user's goal, `/work/08189/amnp95/dev/goals/femorax-general-gravity.md`).**
  The rotated two-pile bent's plastic balance stalled (79 min, a ratio of 1.06e-2) and the plastic basin wandered at
  1e-4 to 2e-4. A study (docs/design.md, "General gravity": committing every pseudo step records the pseudo motion as the
  materials' history, 1-2 % off) gave the plan the user approved. Built: 974c919 (relaxation's reference kept across an
  activation; a recorder file that cannot be opened stops the run instead of crashing), ca7e6ff (a stalled load step
  goes on in pieces), 17c13d6 (the tie groups' stiffness blocks as relaxation's mass; a diverging piece doubles the
  mass), 3f7ecbe (`system.bent_gravity`, Femora's experimental bent example: heads 3.9708 mm against the damped
  implicit 3.9696 mm). The bent's gravity now 1 min 25 s on 64 threads; at 30 and 60 degrees it needed two more rule
  changes (a divergence must pass twice the reference force; pieces down to 1/256 that grow back), then all four angles
  converge (docs/design.md, "General gravity", "The bent at every angle"). Femora ff44ac42 (`feat/femorax-export`, not
  pushed): `beam_force` exports as a VTKHDF `force3D` recorder. Owed: the H200 check of the block kernels; blocks across
  pieces. Waiting for the user: the website bent example on `model.run()` (an existing Femora file: the diff first) and
  the basin in purpose stages (a proposed diff keeps its OpenSees Tcl identical through the stages' `opensees=`; its
  shaking implicit with the bricks' consistent mass, or explicit with lumped bricks: the user's choice). Proposals and
  logs: `/work/08189/amnp95/femorax_logs/general_gravity_20261217/`.
  **2026-12-17, later, gh node:** decided with the user: merged `fix/beam-orientation-check` (f6cc910) and the Mac's
  `experimental/adaptive-gravity` (3595f59, opt-in, off by default); the full check on 3595f59 passed (453 / 466 / 450 /
  H200 451) and the bent's gravity on the H200 (heads 3.9706 mm; docs/design.md, "General gravity"); master to be
  pushed to amnp95/FemoraX (the user: only the original repositories, master for FemoraX and GeotechUW `main` for
  Femora). Why 30 and 60 degrees are slower: the piles' positions in the soil bricks (design.md). Decided: Femora is
  released as `v0.1.0.7-alpha` (GeotechUW `main` as it is, the last OpenSees-only version; notes in
  `/work/08189/amnp95/femorax_logs/femora_release_20261217/`), then `feat/femorax-export` with version `0.2.0` goes to
  GeotechUW `main` after its checks; the bent's website example waits for its FemoraX runs; the basin's uncommitted
  edits wait for the user (undo, or a full move to explicit and `model.run()` later). Plan for review: FemoraX lumps
  the mass of consistent-mass elements in explicit stages (implicit stages unchanged; reported; a deviation).

  **2026-12-18, gg node (overnight, the user's plan; `/work/08189/amnp95/femorax_logs/overnight_20261218/plan.md`).**
  The goal's items 1 and 2 were committed before the night: 5aa4ca5 (explicit stages lump consistent-mass elements),
  da1061c (relaxation's tie blocks on several processes), 912bdae (docs: the gravity sweep, the plan below). Tonight:
  - *The basin on SW4's real field* (Femora 235bab98, local): the website's DRM files had x negated by mistake, and
    OpenSees negates z when it reads an H5DRM file, so OpenSees saw x and z flipped. SW4's field in two copies,
    `/work/08189/amnp95/drm_inputs/sw4_field/{femorax,opensees}/` (FemoraX's as SW4 wrote it, OpenSees' with z
    negated; made and checked by `make_sw4_field.py` there). `basin.py` runs FemoraX (purpose stages, `run_case`) and
    keeps the OpenSees workflow (`--opensees`); the page shows FemoraX's nine runs on the correct field (elastic centre
    2.10-4.35, plastic 0.60-1.06 horizontal and 1.49-1.88 vertical; the 4 m bricks carry about 4.7 Hz). Logs:
    `/work/08189/amnp95/femorax_logs/basin_20261218/`.
  - *The bent* (Femora 21a46b00, local): the script runs FemoraX in purpose stages (soil settled, the bent activated,
    balanced, shaken explicitly); its OpenSees route writes the earlier Tcl apart from recorders (checked line by line),
    so the page keeps the OpenSees figures, with a note on why FemoraX differs (penalty 1e9: OpenSees' bent at 1.34 Hz,
    the exact tie's limit 1.98 Hz; 0.125 m soil only -7 %). design.md: "The rotated two-pile bent against the
    experiment" and "Plan: the bent's missing flexibility", **for the user's approval**. Logs:
    `/work/08189/amnp95/femorax_logs/bent_20261218/`.
  - *Relaxation that tells a transient from an instability* (plan steps 1 and 2, approved for the night): the
    divergence watch measures the tangent's lambda_max and doubles the mass only when the mass no longer holds it; the
    stall window in pseudo time. Found by the MPI tests: the first version's finite-difference step came from the
    diagonal mass and was rounding with tie blocks (fixed before the commit; the pieces test now requires elastic stages
    to keep their mass). The sweep again on the CPU: every bent model converges, the one that failed in 3.7 min (both its
    checks found transients, the mass kept); the 0.5 m bent in 35,110 pseudo steps (142,557 on the H200 before)
    (design.md, "General gravity", "Built"). The 0.5 m push still fails: it stalls near 1.1e-5 at every piece size, apparently a rounding
    floor just above the tolerance. Not met: the plan's item 3 (the plastic balances still spread 4.6 times across pile
    positions at 0 degrees, 8.3 times with 30 degrees): kinetic damping at a stall is the next candidate, **for the
    user's approval**. Checks: the CPU presets' `scripts/check.sh`, the MPI build's parallel tests; the H200 the same
    evening on gh node c634-012, run over ssh from the gg session: the full `scripts/check.sh` on ff44646 (vista-cpu-debug
    456, release 469, ubsan 453, vista-cuda-hopper90 454) and the CUDA + MPI build's 18 parallel tests, all passed.
  Waiting for the user: the bent interface plan and kinetic damping (approvals); a `tolerance` attribute on purpose
  `static` steps (a schema question: a push solved by relaxation takes the default 1e-5 today), and whether relaxation
  should recognise a rounding floor (the same stall at every piece size) and say so; pushes (FemoraX master,
  Femora main: nothing pushed tonight); the GitHub release page of v0.1.0.7-alpha
  (`/work/08189/amnp95/femorax_logs/femora_release_20261217/v0.1.0.7-alpha.md`, pre-release); the jupytext question.
  Morning report: artifact XmowDVExvD6WJqQMbvXvGS (https://claude.ai/artifact/XmowDVExvD6WJqQMbvXvGS).

  **2026-12-18, day (gg node; the user approved the report's three decisions).** (1) The bent's plan, step 1 (the soil
  alone against the measured free field, no code): a 1 m column reproduces the 3D model's free field; a Latin hypercube
  and then differential evolution fit the sand's parameters (one sand, PressureDependMultiYield, Rayleigh or Uniform
  damping) to the four buried sensors: the score from 1.16 (the example's sand) to about 0.47; step 2, the bent on the
  first fit (0.62): the top's peak 0.505 g against 0.452 g measured (0.83 g before), its resonance 1.46 Hz against
  1.08 Hz (2.22 Hz before). Scripts, runs and figures: `/work/08189/amnp95/femorax_logs/bent_freefield_20261218/`;
  the searches' trials in `/scratch/08189/amnp95/bent_sand_de/`. (3) Schema 1.19 (a `static` step's `tolerance`) and the
  rounding-limit message of relaxation (design.md, "General gravity", "Both decided"). (2) Kinetic damping: deferred by
  the user as a future idea (not started). The bent on the chosen sand (the Uniform-damping fit, Uniform 5.47 % over
  0.54-8.46 Hz on the soil), 14 pile elements per pile on the soil layers (the zig-zag gone; stable step 5.81e-5 ->
  7.23e-5 s) and the bent's Uniform damping at 6 % over 0.5-15 Hz: top peak 0.418 g against 0.452 g measured, the
  ringing after 30 s mostly gone, the moment at the top gauge within 5 %, 13-35 % low below the ground; still 1.44 Hz
  against 1.08 Hz. The experiment's moment gauges are measured from the ground surface (Shin 2007, Figures 4.4, 5.18,
  5.23): the -1.15 m shift in Femora's example postprocessor (`THESIS_MOMENT_ELEVATION_CORRECTION`) is wrong, not yet
  removed (the user's decision). Femora 38790543 (local): `model.analysis.static(tolerance=...)`, writing schema 1.19.

## Working rules agreed with the user (beyond CLAUDE.md)

- `../Femora` and `../OpenSees` are read-only. Femora reaches the venv through a `.pth` file.
- Ask before any schema change. One commit per step, only after `scripts/check.sh` passes on
  every preset; commit trailer `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Nonlinear OpenSees references stay tiny, run once, stored in the repository; OpenSees never
  runs in the normal check.
- Never update a benchmark baseline to hide a regression. Benchmarks run on TACC only.
- Long runs and their results go to a permanent folder (for example
  `/home/aminp/femorax_runs/` on the laptop, `$SCRATCH` or `$WORK` on TACC), never to `/tmp`
  or a session scratch folder: a 5.5 GB basin result was lost that way.
- Do not edit files while `scripts/check.sh` runs; grep its log for `FAILED`.

## Current work (2026-11-11): Uniform damping

Approved with the user and taken **before H5DRM streaming**. The plan, the decisions and every
finding are in `docs/design.md`, "Frequency-independent ("Uniform") damping"; the user's
target hardware is in Claude Code's memory (NVIDIA/AMD GPUs and CPUs; Intel GPUs only need to
build and run).

Done (all on master, each after `scripts/check.sh`):
- `ff72e25` step 1: OpenSees' UniformDamping ported (`physics/damping/uniform_damping.hpp`),
  against stored OpenSees records within 1.3e-14 (OpenSees' command doubles the ratio: the
  class works with the loss factor 2 zeta).
- `ea651a6` step 2a: FemoraX's fit (`compile/uniform_damping_fit.hpp`): 5 % gives 5 % across
  the band (OpenSees' fit drops to about 3.4 % at 10 Hz for 0.1-10 Hz), the default
  (`fit = "femorax"`, `"opensees"` reproduces OpenSees).
- `32c7882` step 2b-1: the damping force in solid elements (`physics/damping/element_damping.hpp`).
- `c12c2ed` the plan of 2b-2; `89d0a19` (i) the step context (time, step size, static or
  dynamic) reaches every material update, no change in results, benchmarks within noise.
- `9e01b2e` (ii)-a the wrapper `UniformDamped<Mat, NF>` (`physics/damping/uniform_damped.hpp`).
- `ee74746` (ii)-b damped batches from `io::Model::uniform` regions through the real force
  kernels (registry entries for ElasticIsotropic, buckets 8 and 32).
- `a015feb` (iii)-a the stable step: the damped step is the undamped one over
  `sqrt(1 + 2 eta sum alpha_i)` (0.793 for 5 % over 0.1-10 Hz).
- (iii)-b the stiffness correction (default with FemoraX's fit; docs/deviations.md): the
  frequency at the band's geometric mean is kept (x1.002 for 5 %), the damping stays within
  5 % of the target, gravity stresses are untouched; the stable step is 0.890 of the
  undamped one.
- (iv) PressureIndependMultiYield and PressureDependMultiYield wrapped (20-surface buckets,
  filter buckets 8 and 32): the material stage reaches them, a yielding point stops adding
  damping, every kernel variant gives the same bits. The compacted path is not wrapped.
- Step 3, implicit stages: no code change needed (the wrapper's tangent is consistent);
  Newmark + Newton through `run_model` matches a host recurrence within 2e-13, 1.6 Newton
  iterations per step.
- Step 4, schema 0.7 (2026-11-12): `/damping/uniform` read, checked and run; the converter
  reads `damping Uniform` and `region ... -damp`; the run summary reports the fit. `-fact`
  is refused as unsupported until implemented.

**Start here (2026-11-12):** the cheap stable-step re-check is committed (fixes 2 and 3:
`stability_may_change` / `STABILITY_CONSTANT` and `ScaledStability` in `contracts.hpp`,
`max_omega_sq_reference` / `max_omega_sq_bound` in stdBrick and SSPbrick; docs/design.md
"Stable time step"). Then:
- The elastic basin with Uniform damping on all soil (regions 1-7): its DRM layer is damped
  too; supported since 2026-11-18 (the user decided the layer is soil and is damped).
- Confirmed (2026-11-12, Vista gg node, 144 threads, `flat_gather_cached`): the full
  plastic basin's explicit stage runs at 0.805 ms/step against 0.792 for the elastic basin
  (137,000 steps; whole runs 2 min 52 s and 2 min 41 s). Before the re-check fixes the
  plastic basin took 2.61 ms/step on Stampede3 (twice its elastic step). Logs:
  `run_vista.log` in each basin folder.
- Data on Vista: the DRM file and the basin models are in Vista's scratch at the same paths
  as on Stampede3 (`/scratch/08189/amnp95/drm_inputs`, `.../femorax_runs/basin_site2_*`;
  Stampede3's copies remain there). Scratch is purged after inactivity; to copy again, run
  `/work2/08189/amnp95/femorax_data/copy_from_stampede3.sh` on Stampede3, then move the files
  from /work to Vista's scratch.
- Push from Stampede3 (the repository is shared): Vista's SSH key is not on GitHub.

**Start here:** the typed-batch split is committed (2026-11-19); its GPU tests have not run
since the split (only the H200 build, 2 min 15 s): run check.sh on the next gh node.

**PML: on hold (the user, 2026-11-19):** the PML formulation needs to change before FemoraX
implements it; do not plan or port OpenSees' PML3D until the user brings the new
formulation. The absorber experiments (docs/todo.md item 13) show why an absorber better than
mass damping is needed; meanwhile the basin keeps its Rayleigh absorber.

**SW4's attenuation for Site 2 (2026-11-19):** the H5DRM file carries no Q values (its
metadata: the box, dt 0.0108 s, t to 27.5 s). Matching the box's soil damping to SW4's
(Uniform ratio 1/(2Q) per layer) removes the scattered field the medium mismatch makes; asked
the user for SW4's input (`attenuation`, `block`/`rfile` Qs, Qp). Without it: run the box
without the basin (SW4's layered medium only) at a few Uniform ratios and take the one with
the smallest motion outside the DRM layer (needs the site's layer velocities, check model.tcl).

**DRM frame (2026-11-19): done, schema 1.0** (docs/deviations.md, first H5DRM entry). FemoraX
reads a DRM file as it is (no z flip), turns the motions with the stations under a
transformation, and needs no `drmbox_*`; H5DRM patterns in 0.x files are refused with an
explanation. Models made before (the Site 2 runs in Stampede3's
`/scratch/08189/amnp95/femorax_runs/`) must be exported again as 1.0 with a DRM file in one
frame (the user's: `drm_inputs/site2_natural/Site2_DRMinput_1km/OpenSeesDRMinput.h5drm`).
Femora's exporter should write 1.0 and its OpenSees export warn about OpenSees' z flip.

**Local time stepping (2026-11-19): approved; step 1 started.** The literature review
(`docs/research/time_step_remedies/`) chose the stabilized leapfrog LTS of Grote, Michel &
Sauter; a numpy reproduction of their 1D test matches their critical steps
(`prototype/`). Next: the C++ host prototype and its tests (docs/design.md, "Local time
stepping", Verification): one level bit for bit, the eigenvalue sweep (the paper's 0.7104 h_c
for p = 2 without stabilization, none with nu = 0.01), the conserved modified energy over long
runs, second-order convergence (the paper's Gaussian on (0, 1)), then levels in the compile
step. Still to discuss with the user: the constraints their models need, their interface idea.
Done today besides: the DRM frame (schema 1.0), nodal masses damped by their region (item 21),
the mass and damping standard for structures (docs/design.md, "Structures").

**LTS (2026-11-19):** steps 1, 2 and 3a committed (b555557): the host reference scheme, the
levels, and the 3D brick column with a stiff inclusion. 3b done: the scheme in `run_model`
(`RunOptions::local_time_stepping`), two levels, undamped and stateless only, matching the host
reference within 7e-13 (docs/design.md). Next: 3c, the recursive multilevel scheme; then step 4,
damping (mass, stiffness, Uniform); step 5, the substeps' vector work and gather restricted to
the fine equations, and Kokkos Graph capture, with benchmarks.

**Beams (2026-11-19, plan in docs/design.md, "Beams"):** steps 1, 2 and the first part of 3
committed: the Section contract and ElasticSection3d (179510f); the Linear and PDelta
transformations with joint offsets, bit for bit against OpenSees through a new driver
(tests/reference/drivers/crd_transf.cpp, fb4776e); DispBeam3d<Section, NIP> physics with the
lumped mass (physical rotary inertia) and the stable step, verified against Euler-Bernoulli
cantilevers (53dea5b), and bit for bit against OpenSees DispBeamColumn3d through a new driver
(tests/reference/drivers/disp_beam_column.cpp, 03c269b). 2026-11-20: step 3 finished (Rayleigh
damping in the basic system, the consistent mass with torsional and rotary inertia, c1464a0);
step 4a, beams in explicit stages through the real kernels (583e640; found: cached geometry gave
a beam no force at all); 4b, the implicit operator (91d11e2); 4c = todo 22, nodal masses in the
element's stable step (30752ab); step 5, schema 1.1 approved by the user with option (a) for
mass_per_length (b2bed66); step 6's first part, the Tcl converter for beams and a converted
cantilever run end to end (c4df103); the LTS checkpoint passed (cf5cf8a): a pile tied into a
soil column (step ratio 17.6), LTS at the soil's step within 3.05e-3 of a global run at the
pile's step, 40 of 136 elements in the substeps; the pile in a soil column against OpenSees
within 1.9e-15 (daf88b2, stored OpenSees output; Femora's exports should give beams their rotary
inertia: without it the pile's twist is a massless rigid mode and the implicit solve is
singular). Next: step 7,
TACC benchmarks of the beam kernels; then the agreed order (rigid links and diaphragms and the
exact embedded tie, the force-based beam, fiber sections, LTS 3c and damping). Earlier plan text:
step 3's Rayleigh damping terms and the consistent mass; then step 4 (registry, batches with 6-DOF nodes,
kernels), step 5 (schema 1.1, ask the user with the exact text), step 6 (system tests and the
LTS checkpoint: an undamped pile in soil). The OpenSees reference build on Stampede3 is
build/reference-s3-intel (scripts/stampede3_opensees.sh; a driver alone:
`cmake --build build/reference-s3-intel --target <driver>` with the Intel modules).

**check.sh (2026-11-19):** about 5 minutes on a Stampede3 spr node (was about 40): the presets
build in turn, then their test suites run at the same time; the whole-binary repeats run in
release presets only (25c4890).

**Seismo-VLab** cloned read-only in ../SVL (GPL: read, never copy). Reviewed with the user: not
better than OpenSees in general; worth noting a Timoshenko option for thick piles, rotational
lumped mass from the consistent diagonal, equivalent-linear soil quads, Composite Bathe. OpenSees'
ASDPlasticMaterial3D (yield function + flow + elasticity + hardening as templates) is the
candidate design for "more soil materials" (a FemoraX rewrite: closed-form returns where they
exist, the compacted corrector, small state), to decide with the user then.

**2026-11-20, pvc node:** the Intel GPU (Max 1550) passes all 268 tests run one at a time; the
s3-sycl-pvc test preset now does that (283a49c: 8 tests at once ran 80-200x slower and the Intel
runtime's free-memory report fell to 0). The constraints plan (u = T q: rigid links,
diaphragms, the embedded node in any supported solid host with its own shape functions) approved
and in design.md (3175786); step 1's first part, the resolver and the generators, committed
(a43ad59; check.sh: debug 271/271, release 274/274, UBSan 271/271; the commit message's counts
are wrong); step 1 finished, the constraints in the DOF numbering (fe47386; compile_model refuses
them until step 2); step 2's first part, embedded nodes in explicit stages (fa8d975: the embedded
pile runs as the equalDOF pile within 5.2e-13), and in implicit stages (7416837: Newmark within
1.8e-15). Next: the block masses for rigid links and diaphragms (6 x 6 / 3 x 3 per master, exact,
inverted once per stage; against OpenSees on a small frame with a diaphragm floor), the rot rows'
mass, then schema 1.2 (ask the user with the exact text), the reader, the converter and Femora's
export; embedded nodes with H5DRM and with velocity / acceleration recorders (VTKHDF) are still
refused.

**Embedded piles (2026-11-19):** literature review in docs/research/embedded_and_constraints/.
The user's own element, `EmbeddedBeamContact3D` (OpenSees C++, with a theory document, tests
and studies), is in /work2/08189/amnp95/uploads/embedded_beam/ (not in the repository): surface
patch coupling of a Hermite beam to Hex8 hosts, unilateral normal penalty, Coulomb friction
with cohesion, no mass. The user's evidence: bonded, it reproduces a conforming 3D solid pile
(merged nodes) where OpenSees' EmbeddedBeamInterface (point-wise penalty, used by Femora)
overpredicts the displacement. Seen in its runs: no true bonded mode (imitated with cohesion
and an interference gap, which pre-compresses the soil by kn |g0|: B2's 1.8 mm, stiffer than
the tie); with contact, the beam is about 17 % stiffer than the solid pile with contact (one
mesh only: a mesh series is still needed). Design consequence: perimeter bonding cannot be
plain elimination (more surface points than beam DOFs): a soft bonded surface law, or a
kinematic coupling slaving the beam node to its perimeter. Order agreed: beams first (after
LTS 3b), then rigid links / diaphragms, then embedded piles.

**Curated components and the performance gate (the user, 2026-11-19):** Femora supports only
the OpenSees components judged useful, so one model runs in both solvers; each new component
passes a gate first: its explicit stable step (declared; cost; isolable by LTS), GPU fit
(compile-time sizes, no divergent iterations), the mass standard, and a TACC GPU benchmark.
Candidates noted with their risks (docs/design.md, "What Femora can emit" for the agreed list):
u-p elements for liquefaction (water's fast P wave shrinks the step: LTS or reduced fluid
compressibility), zeroLength with PySimple1 / TzSimple1 / QzSimple1 springs and viscous
dashpots (zero mass, stiff springs), Steel02 and cyclic concretes (divergent branches), shells
(step ~ thickness^2), tetrahedra (locking, small elements), bearings / joints / MVLEM (on
request only).

Next, in order:
1. Step 5: the remaining verification (plane-wave attenuation, the basin with Uniform;
   yielding is done) and benchmarks of the damped kernels.
2. Open: a damped DRM layer is refused today (DRM elements must have no state); decide what
   the DRM forces do with Uniform damping.

Other findings of 2026-11-11 (the user asked; not started):
- A mass-proportional-only (alphaM) absorber: tested, see "The basin example" below.
- Implicit plastic basin in FemoraX against the user's OpenSees run (same scheme, 96 cores
  each): displacements within 0.2 %, 12 min against 32 min.
- The 2-day OpenSees explicit runs were the basin-with-buildings study (beams, fiber sections,
  embedded nodes, dt 5e-5, 700,000 steps), not the pure basin; their stdout had 78 million
  H5DRM lines.

## Milestone 4 (DRM basin and dynamic pile-soil interaction): H5DRM

Done (commits `14de063`, `b4a32fa`, `5024299`):

1. Schema 0.6: the `H5DRM` pattern (`schema/v0/README.md`).
2. The DRM file reader (`io/drm_file`) and the compile step (`compile/drm`): OpenSees'
   coordinate transformation, nearest-station matching (first station on ties), the DRM
   elements and their boundary masks; DRM elements with a history material are refused
   ("valid only if the DRM layer stays linear").
3. The DRM forces on the device (`exec/drm_load`, `kernels::launch_drm_forces`):
   `Peff_b = -M_be a_e - K_be u_e`, `Peff_e = M_eb a_b + K_eb u_b` from the element's own
   operator; OpenSees' interpolation (`i1 = floor((t - tstart)/dt)`), the file's z components
   negated, no forces outside `[tstart, tend]`; factor other than 1 refused (OpenSees stores
   it but never applies it). `test_drm_free_field`: a box inside a DRM layer reproduces a
   free field to 2.2e-14 (explicit).

Next steps (in order; each one commit; step 4 done):

4. Stream the DRM histories in time blocks. Done (2026-11-17, Vista gh): `DrmLoad` keeps a
   window of W samples on the device (W from a 256 MB budget, `RunOptions::
   drm_window_samples` to set it), moves it forward when the interpolation's samples leave
   it (consecutive windows share a sample), reads each window with one HDF5 read through an
   `io::DrmReader` that keeps the file open, and reads the next window ahead on a thread when
   HDF5 is thread-safe (`io::hdf5_thread_safe`; synchronously otherwise). The host-to-device
   copy of a window is synchronous (about 30 MB, sub-millisecond on GH200). Tests: the DRM
   box with W = 2 and W = 7 equals the whole history bit for bit; the Site 2 basin (5000
   steps, H200) writes bit-identical output; its run takes 4.7 s (elastic) and 10.6 s
   (plastic) instead of 8.7 and 14.5 s, setup 0.13 s, the history window 256 MB instead of
   0.6 GB. Before this step the setup read every node's history with its own file open
   (50 s; fixed first, commit f2e8f22).
4b. The damped DRM layer: step 1 (Rayleigh terms) done 2026-11-17, step 2 (Uniform damping:
   the element's own force with a DRM state per side) done 2026-11-18 (docs/design.md). Next:
   the basin with Uniform damping in all its soil against Rayleigh (Uniform verification 7);
   a file's velocity dataset when present.
   Basin with Uniform damping (5 % over 0.1-10 Hz) in all its soil, DRM layer included,
   absorber Rayleigh (2026-11-18, H200, full 27.4 s, 108.7 s against 44.7 s with Rayleigh):
   surface-centre displacement peak 0.136 -> 0.133 m, acceleration 9.69 -> 8.50 m/s2; surface
   acceleration spectra Uniform / Rayleigh 1.00 (0.2-1 Hz), 0.81 (1-3), 0.73 (3-6), 0.60
   (6-10): the basin's Rayleigh (alphaM 0.94, betaK 5.3e-4 in region 1) damps 15 % at 0.5 Hz
   but only 2-3 % at 3-15 Hz. DRM exterior node: acceleration peak 0.86 -> 1.18 m/s2 (+38 %):
   the DRM is exact only when the box's soil is the medium of the free field (SW4's, with its
   Q); Uniform's dispersion (x0.93-1.09 over the band) and 5 % differ from it, as Rayleigh
   does differently. Next: Uniform damping matched to SW4's Q for Site 2 (ask the user for
   the SW4 attenuation settings), then compare the scattered fields.
   Effect on the elastic Site 2 basin (full 27.4 s, H200; its soil regions, DRM layer
   included, have light Rayleigh damping): surface-centre displacement within 0.14 % of its
   peak, acceleration 1.2 %; a DRM exterior node (scattered field) 0.84 % / 0.91 % (its
   acceleration peak 0.859 -> 0.856); largest nodal change 3.4e-4 m at 10 s. The whole run
   now takes 44.7 s on the H200 (96.6 s before the DRM reader fix and streaming).
5. A tiny stored OpenSees DRM box reference (run once, stored), compared in the check.
6. H5DRM in implicit stages: verified 2026-11-19 (Newmark free-field box, 2.7e-14; the
   record-end rounding fixed). Was: `form_unbalance` applies the forces, not verified yet
   (docs/todo.md item 10): a free field from the same Newmark recurrence, and the step-5
   reference.
7. DRM output: one summary block per pattern at setup (file, stations matched, nodes,
   DRM elements, largest match distance, dt, samples, `[tstart, tend]`, device memory),
   nothing per step, one warning if the stage runs past `tend`; a line in
   `docs/deviations.md` that OpenSees' per-step H5DRM prints (several lines per step and per
   rank) are deliberately not reproduced. Agreed with the user, not done.

## The basin example (Femora `examples/domain_reduction_method/basin.py`)

The user wants Femora's basin run in FemoraX as written. No FemoraX exporter in Femora yet
(the user does not want one now): `tests/system/femora_example/tcl_to_femorax.py` converts
the Tcl that `basin.py` exports (it merges the 96 OpenSeesMP partitions).

- Run recipe: `/home/aminp/femorax_runs/run_basin.sh` on the laptop (export with
  `basin.build_model(drm_file=..., output_dir=..., material="elastic")`, convert with
  `--explicit 2e-4 --recorder results/basin_response_explicit.vtkhdf`, `femorax check`,
  `femorax run ... --vtkhdf-precision single`). The DRM file: `HaywardFault_SW4_DRM_Site2.h5drm`
  (300 MB, 4906 stations, 2552 samples, dt 0.0108 s, float32), from the user (on TACC:
  `/scratch/08189/amnp95/drm_inputs/`, the path `basin.py` uses).
- Elastic case, laptop RTX 3050 Ti (2026-11-09): 46,080 stdBrick, 50,421 nodes, 132,540
  equations; gravity (2 static stages) about 20 s; shaking ExplicitDifference, 137,000 steps
  of 2e-4 s (stable step 2.18e-4, set by the absorber's betaK = 0.015), 5.19 ms/step, 711 s;
  total 12 min 16 s; device memory 0.74 GB; VTKHDF every 0.02 s with all responses: 5.5 GB
  in single precision. Explicit needs lumped mass (the example has consistent mass), so it is
  not identical to the implicit example.
- Sanity checks of that run against the DRM file: boundary nodes follow the free field
  within 0.5-1.8 % of its peak (0.12-0.15 m); exterior nodes carry only the scattered field
  (about 1 %); the absorber surface moves at most 4e-4 m. No OpenSees comparison yet.
- Plastic case: the converter needs PressureIndependMultiYield materials (a few lines);
  then the same recipe with `material="plastic"`. Implicit case: after step 6 above.
- Threads on spr nodes: use all 112 cores (`OMP_NUM_THREADS=112 OMP_PROC_BIND=spread
  OMP_PLACES=threads`): the elastic basin's explicit step takes 1.37 ms with 112 threads and
  2.12 ms with 56 (2026-11-12, 3000-step runs, `flat_gather_cached`).
- Absorber experiment (Stampede3 pvc node, CPU presets, 2026-11-11): the elastic basin with
  the absorber region's Rayleigh damping (alphaM 2.36, betaK 0.015: 95 % at 0.2 and 20 Hz)
  replaced by mass-only damping (alphaM 23.9: 95 % at 2 Hz, betaK 0). The stable step grows
  10x (2.2e-3 against 2.2e-4); dt 1e-3, 27,400 steps in 52 s (1.91 ms/step), 2 min 15 s in
  all. Against the Rayleigh absorber: surface-centre displacement within 2.3 % of its peak,
  surface-centre acceleration peak 10.3 against 9.7 (20 % largest difference), a DRM
  exterior node (scattered field only) 14.5 % in displacement and twice the acceleration
  peak (1.72 against 0.86): mass damping falls as 1/f, so the layer reflects the high
  frequencies. No late-time ringing difference (soil RMS velocity equal at 20-27 s).
  Model `$SCRATCH/femorax_runs/basin_site2_elastic/massonly.femorax.h5`, script and plot
  `/work2/08189/amnp95/femorax_plots/compare_absorbers.py`,
  `absorber_rayleigh_vs_massonly.png`. Conclusion: fine for displacements and long periods
  at a tenth of the cost; for accelerations a graded layer or PML (docs/todo.md item 13).

## TACC

Decided with the user (2026-11-10): **development moves to Stampede3**; Vista later, for
ARM and Grace-Hopper.

- Why Stampede3: x86 like the laptop, so the stored OpenSees reference data and the
  bit-identity tests behave as on the laptop (on ARM, libm `exp`/`pow` may differ in the
  last bit), and OpenSees runs there (on Vista it compiles but crashes without a message;
  untried suspects: unsigned `char` on ARM (`-fsigned-char`), the Tcl setup, undefined
  behaviour; get a gdb backtrace on a `gg` node). Stampede3 has H100 nodes (`h100`, few,
  queues) for the CUDA build and `spr` / `icx` / `skx` CPU nodes. Intel GPU (`pvc`): not
  supported.
- Layout: everything in `/work2/08189/amnp95/dev/` (`$STOCKYARD/dev`, the same path on
  Vista and Stampede3): `FemoraX`, `Femora` (pinned commit `79bd4f67`), `OpenSees` (pinned
  `955ceb0a`), both checked out detached and read-only. Claude Code's configuration (sessions,
  memory, settings) in `/work2/08189/amnp95/claude-home` through
  `export CLAUDE_CONFIG_DIR=/work2/08189/amnp95/claude-home` in `~/.bashrc` on both machines;
  one Claude Code install per machine (ARM and x86 binaries). Never one session on both
  machines at once.
- Python: a venv per machine; Femora reached read-only through a `.pth` file as on the
  laptop (`docs/dependencies.md`), not `pip install -e` (it writes into the clone).
- Builds are per machine and node type (x86 and ARM objects do not mix).
- Done on Stampede3 (2026-11-10, `spr` node): `scripts/stampede3_env.sh`; the presets
  `s3-cpu-debug` (197 tests), `s3-cpu-release` (198, the laptop's full set) and
  `s3-cpu-ubsan` (197), all passing, through `scripts/check.sh`; the Intel OpenSees reference
  build (`scripts/stampede3_opensees.sh`, `tests/reference/README.md`), with the two live
  OpenSees comparisons passing. Pitfalls met: TACC sets `OMP_NUM_THREADS=1`, which `nproc`
  obeys (check.sh now counts cores without it); TACC's XALT preloads a library that
  AddressSanitizer refuses (the env script unloads it); the compute nodes use strict memory
  accounting (`vm.overcommit_memory = 2`), so ASan cannot reserve its shadow memory there at
  all: Stampede3 runs UBSan only, ASan stays on the laptop (and maybe Vista); a `module load`
  inside a pipe (`module load x | tail`) runs in a subshell and changes nothing.
- Next on Stampede3: a `s3-cuda-hopper90` preset and the tests on an `h100` node; the first
  Stampede3 benchmark baselines (`benchmarks/run_all.sh`); then milestone 4 (above): the
  plastic basin, steps 4-7, the implicit basin, and FemoraX against the user's 96-rank
  OpenSees basin run.

- `benchmarks/run_all.sh` already detects Vista and Stampede3 nodes and configures the
  build: Grace CPUs with `-DKokkos_ARCH_ARMV9_GRACE=ON`, Hopper GPUs with
  `-DKokkos_ARCH_HOPPER90=ON` (Kokkos 5.1.0 has both), Sapphire Rapids with
  `Kokkos_ARCH_SPR`. It builds without tests (`FEMORAX_BUILD_TESTS=OFF`) and has not been run
  yet. Before benchmarks on Vista: build with tests on a `gg` (Grace-Grace) and a `gh` node and run
  the unit and system tests once (CPU and GPU results agree to rounding only; GPU tests
  compare at a tolerance).
- Compute nodes may have no internet access: fetch the dependencies on a login node first
  (`benchmarks/run_all.sh --build-only`, or one configure). Claude Code itself runs on a login
  node; heavy work goes to `idev` sessions or jobs.
- The user's earlier rule: no job submission from Claude without asking.

## Laptop notes

- WSL keeps Linux in one disk file on C: (`C:\Users\aminp\AppData\Local\wsl\{77eeef0c-...}\ext4.vhdx`,
  53 GB for 37 GB used, set sparse on 2026-11-10). C: was nearly full: free space inside
  Linux comes back to C: only after `sudo fstrim -av` (sparse) or a `diskpart` compaction.

## 2026-11-20 (pvc node, second half)

Done and pushed: constraints complete (rigid links and diaphragms with exact block masses,
c865b78; H5DRM and every recorder with constraints, 8894b1b; the embedded rotation tie with the
dominant lumping, ac3c4dd + 32b7cb6 (ac3c4dd was pushed with a failing test; fixed and noted);
schema 1.2, reader, fixtures, converter, 79d8a1a; against OpenSees, 19513ad: the diaphragm frame to
3.4e-15, the embedded pile converging to OpenSees' penalty as 1 / K; LTS with embedded nodes,
d41014d; the targeted contraction and the constraint benchmarks, c67d827). Benchmarks still to be
measured on TACC spr / gh (`benchmarks/run_all.sh`).

Next: the force-based beam (plan approved, design.md "Beams: the force-based beam"). The element
point-state extension is done (`POINT_STATE`, `point_state_size<E>()`), and step 1's physics with
its closed-form test (`force_beam_3d.hpp`, `test_force_beam_3d`). Step 1 done with the OpenSees
driver (`force_beam_column`: 3.4e-16). Next: step 2 (mass, damping, stable step, mirroring
`disp_beam_3d.hpp`), step 3 (registry, kernels, the failed-iteration flag that fails the step). Step 1 as planned: the
physics header `physics/elements/force_beam_3d.hpp` (`ForceBeam3d<Section, NIP>`, NIP 3-7, Lobatto
points and weights from `LobattoBeamIntegration.cpp`), porting `ForceBeamColumn3d::update()`
(lines 954-1420 of OpenSees 955ceb0: the three schemes, the subdivision, `f` and `vr` integration
by the section codes, `kv = f^-1`, convergence on |dW| < tol), `getInitialFlexibility` (2425),
`getTangentStiff` / `getResistingForce` (759, 909) through the transformation, from the committed
state each evaluation (design.md). Mirror `disp_beam_3d.hpp` for the transformation, mass and
damping parts; tests: one element of an elastic cantilever exact for end loads; then an OpenSees
driver like `tests/reference/drivers/disp_beam_column.cpp`.

## 2026-11-21 (Vista: gg, then gh with the H200)

Done, committed locally (419b64a, dc19b1c, 4b417b6, 646ba62; NOT pushed: the compute nodes have
no GitHub key, the user pushes):
- Schema 1.3 (`forceBeamColumn` groups), reader, fixtures; the Tcl converter
  (`nonlinearBeamColumn`); `system.force_beam_cantilever_conversion`;
  `system.force_beam_pile_in_soil_vs_stored_opensees` against OpenSees' own nonlinearBeamColumn
  run (2.1e-15).
- The beams' first GPU build (vista-cuda-hopper90): four nvcc problems fixed; the worst, a
  `std::array` index in a device kernel (warning 20013 only), made the beams' implicit operator
  return zero on GPUs. design.md, "First GPU build of the beams".
- Vista is self-sufficient: `scripts/vista_opensees.sh` (OpenSees and the drivers in
  `build/reference-vista`, equal to Stampede3's within 9e-16), Femora in `.venv-vista`, every
  system test registered there (they were silently skipped before), all passing on the CPU
  presets and on the H200.
- The first gh baseline (`benchmarks/baselines/tacc-vista-gh-cuda270336.json`, approved by the
  user). A full-thread CPU run on the gh node's 72 Grace cores is in
  `benchmarks/results/vista-gh-cpu72-20261121T122531Z-646ba62ef237` (not a baseline: record the gg
  baseline on a gg node). 40^3: stdBrick explicit force 771 us (CPU) / 103 us (H200); PDMY plastic
  60 ms / 13.6 ms; 100 embedded piles +11 % / +8 %.

Next, in order:
1. Wire Vista's OpenSees into the Vista presets (`FEMORAX_OPENSEES` =
   `build/reference-vista/OpenSees.sh` in CMakePresets.json's four vista presets). Tried by hand in
   build/vista-cpu-release (its cache has the variable now): `system.vtkhdf_vs_opensees` and
   `system.implicit_vs_opensees` both pass with Vista's OpenSees. Then a full check on a gh node.
2. A force-beam frame against OpenSees (stored from the Vista build), completing the force
   beam's verification list; beam-kernel benchmarks.
3. First optimizations the numbers ask for: one launch for the two constraint expands; the
   multi-yield kernel (50-130 x the elastic one).
4. nvcc warning 20013 as an error in new code; seven old instances to clean up.
5. The fiber-section plan (Steel01, Concrete02, Fiber section, the force beam's nonlinear path):
   a plan for the user's approval first.
Notes: on gh nodes `benchmarks/run_all.sh` needs FEMORAX_MODULES with gcc/13.2.0 and cuda/12.6
(CLAUDE.md); check.sh takes about 12 minutes there with four presets.

## 2026-11-21, later (Vista gh): fiber sections started

Commits of this node (all after `scripts/check.sh` on the four Vista presets, the H200 included;
not pushed: the nodes have no GitHub key, the user pushes):
- `d59a827` the Vista presets run the live OpenSees comparisons (`FEMORAX_OPENSEES` =
  `build/reference-vista/OpenSees.sh`).
- `c4e0d9e` force-beam step 5: `system.force_beam_frame_vs_stored_opensees` (2.9e-15).
- `a195495` force-beam step 6: `explicit_force_beams/<n>^3/{disp,force}` benchmarks (H200: 22 us
  and 407 us for 64,000 beams; not in the gh baseline: ask the user before recording).
- `307ee29` `expand_slots(u, v)` in one launch (a small gain: 270 -> 268 us).
- Fiber sections (plan approved by the user 2026-11-21: docs/design.md, "Fiber sections and
  uniaxial materials"; the user chose a team of threads over the fibers as the GPU layout, and
  wants the uniaxial materials in tiers): `65f2506` step 1 (Elastic, Steel01, Concrete02: bit for
  bit), `0a1a68e` step 2 (`FiberSection3d<NF>`: bit for bit), `6eea3f7` step 3 (both beams with
  the fiber section against OpenSees: dispBeamColumn bit for bit, forceBeamColumn 5.8e-15).

Step 4's first part is done too (the commit after `2c1c881`: the fiber section registered in
size class 32 and run through the kernels with elastic fibers, CPU and H200); what remains of
step 4: a yielding member through the kernels against a host recurrence, the team layout over
the fibers, the classes 128 and 512, `check_supported` for too many fibers.

Next, in order:
1. Fiber step 4: in memory first (`io::FiberSection3dData` holding its fibers and its uniaxial
   parameter sets, resolved; the schema is step 5), registry entries `FiberSection3dEntry<NF>`
   (size classes; each is one more instantiation of every beam kernel: watch the nvcc build
   time), batches with the fiber state, a `test_beam_kernels` case (a fiber cantilever, explicit
   and implicit, against a host recurrence), then the team layout (a team per element, lanes over
   the fibers: the section's `update(ctx, ..., work)` with the work array in team scratch),
   bit-identical to the flat layout; CPU and H200. Check first how the kernels hand the element's
   `Params` to the physics (by reference from the device array: the section's fiber table is in
   `Params`, about 28 bytes per fiber of the size class).
2. Step 5: schema 1.4 (ask the user with the exact text): `/uniaxial_materials/<tag>`, fiber
   sections as explicit fiber lists (y, z, area, material tag) with `GJ` and the centroid flag;
   the Tcl converter discretizes `patch` and `layer` as OpenSees does.
3. Step 6: system tests against OpenSees (cyclic pushover of an RC cantilever; a yielding frame
   under shaking); here the force beam's iteration from the committed state differs from
   OpenSees' warm start: measure it, docs/deviations.md.
4. Step 7: benchmarks, flat against team by fiber count.
Then Steel02, Concrete01 and the next tiers; RC, WF, Aggregator, Parallel sections; Truss.
Building a reference driver in `build/reference-vista` re-runs part of the OpenSees build
(2-4 minutes): start it in the background.

## 2026-11-22 (Vista gg: CPU presets only)

Commits of this node (each after `scripts/check.sh` on the three Vista CPU presets; **none has run
on a GPU**: the first thing on the next gh node is `scripts/check.sh` there, since several are
kernel changes):
- `fa58675` a yielding Steel01 fiber cantilever through the kernels against a host recurrence.
- `d75dc03` schema 1.4 (uniaxial materials, fiber sections with explicit fibers; approved by the
  user), the Tcl converter (patches and layers discretized as OpenSees does, exact),
  `system.fiber_beams_vs_stored_opensees` (docs/deviations.md: the force beam iterates from the
  committed state; the difference from OpenSees is the element tolerance's).
- `2f93744`, `3622c07` Steel02, Concrete01, ElasticPP, ENT, Hardening (bit for bit; Hardening
  deviates from an OpenSees bug: docs/deviations.md). A fiber has 10 doubles of state now.
- `7a31bfe` fiber-beam benchmarks (CPU numbers in benchmarks/README.md).
- `0578d6e` schema 1.5 (the five materials; approved by the user), two more system models.
- `f679edb` the beams' stored operator (6x on the implicit fiber frame).

Open, in order:
1. On a gh node: `scripts/check.sh` (H200) of all the above; then the team layout over the fibers
   (the user's choice for GPUs), bit-identical to the flat one, with `explicit_force_fiber_beams`
   flat against team; the size class 512 if the nvcc build time allows.
2. Implicit structural models are slow against OpenSees on small models (2-6x after the stored
   operator): (a) fuse the force evaluation and `store_tangents` for beams (two state
   determinations per Newton iterate today); (b) a small-model direct solver behind `LinearSolver`
   (a plan for the user first: an architectural change).
3. Asked of the user, not answered yet: Femora's default `-iter 10 1e-12` for force beams leaves
   1e-9 (up to 1e-4 with crushing concrete) between runs; `-iter 30 1e-16` costs 7 % (FemoraX) /
   3 % (OpenSees) on the fiber frame and brings the programs within 1e-10. Femora's side.
4. Next sections Femora writes: RC, WF, Aggregator, Parallel (a plan for the user first); Truss;
   the third tier of uniaxial materials (Concrete04/06, ReinforcingSteel, Hysteretic, SteelMPF,
   ConcreteCM, the wrappers) on request; Uniform damping on beams; Corotational.
5. Femora's side: the FemoraX export for schema 1.2 to 1.5 (the converter
   `tests/system/femora_example/tcl_to_femorax.py` has the fiber discretization to copy), Concrete02
   and the tier-2 materials in Femora.
The gg CPU baseline (`benchmarks/run_all.sh` on a gg node) is still not recorded: ask the user.

### Later on the same gg node (2026-11-22)

- `0906142`, `2543ea3` timings against OpenSees (docs/design.md, end of "Fiber sections"): implicit
  frames break even near 650 force beams on one core and win beyond (4,500 beams: 53 s against
  34 s, 3.6 s on 16 threads); explicit frames are 3 to 6 times faster on one core at every size.
- The user approved (2026-11-22): the Aggregator and Parallel plan (docs/design.md, "Aggregator and
  Parallel sections"); dropping Femora's `section RC` and `WFSection2d` (OpenSees rejects both as
  Femora writes them; Femora builds them as Fiber sections); Femora's force-beam default
  `-iter 30 1e-16` (Femora's side; N and mm models still to be tried).
- `31580b6`, `a74027e` Aggregator step 1 (physics; Timoshenko closed form; OpenSees element driver
  within 3.4e-16). Next: step 2, registry and kernels (the combinations Vy and Vy + Vz on the
  Elastic and Fiber sections: each is one more instantiation of the force-beam kernels; the
  displacement beam ignores shear responses, as OpenSees'), then the schema text (ask), the
  converter (`section Aggregator tag mat code ... -section base`), a system test, then Parallel.
The list "Open, in order" above still holds; its first item (the H200 check of everything since
`9eae1b7`) comes before any new kernel work on a gh node.

## 2026-11-22, two gh nodes (H200)

Commits (each after `scripts/check.sh` on the four Vista presets, the H200 included):
- `7aa6bb7`, `5b91ebd` the H200 check of the gg node's work; one nvcc fix (a device lambda may not
  first-capture inside `if constexpr`: the stored operator's branch is a helper).
- `8d09ad9` fiber steps 4 and 7: the lane layout (a team per element, its vector lanes over the
  fibers: the user's choice), `ForceSettings::fibers` (Auto picks it for small beam batches on
  devices), the H200 table flat against lanes.
- `d07f298` one pass over the fibers (`inner_reduce_n`); the fiber state contiguous per point on
  devices (`state_of`, `kDeviceSpace`; CPUs keep the structure of arrays: mixed results there).
- `9d07370` the force beam's initial flexibility formed only when its first scheme fails; the beam
  benchmarks now time a step from a committed state (not comparable with earlier numbers).

Decided with the user (docs/design.md, end of "Fiber sections"): **the first version before any
more optimization.** Next, in order: (1) Aggregator step 2 (registry and kernels: watch the nvcc
build time; a displacement beam can run an aggregated section as its base section), step 3 (schema
text: ask), step 4 (an OpenSees system test); (2) the Parallel section; (3) beam output for
recorders (ask the schema text); (4) Uniform damping on beams; (5) element loads on beams. After
the first version: the nonlinear soil kernel on the H200 and local time stepping's remaining steps
(the user's target model is soil-dominated: a million nonlinear bricks, 100,000 fiber force beams).
Not pushed: the nodes have no GitHub key; the user pushes from Stampede3.

## 2026-11-22, a third gh node (H200)

Commits (each after `scripts/check.sh` on the four Vista presets, the H200 included):
- `12532db` Aggregator step 2: the lanes through the aggregator; explicit and implicit runs with a
  yielding shear spring against a host recurrence (1.5e-12, 3.1e-13).
- The next commit: schema 1.6 (approved by the user for both types: `Aggregator`, `Parallel`), the
  reader, 23 fixtures, the converter; the Aggregator on both fiber classes (17 material entries:
  `kSplitUnits` 16 -> 20); two Aggregator piers against OpenSees (elastic base 3.9e-15; RC fiber
  base 4.6e-11 until the concrete softens, then OpenSees' Newton-path dependence:
  docs/deviations.md); the Parallel section's physics with its OpenSees driver (displacement beam
  bit for bit, force beam 3.9e-16). One commit for both steps: they share one check.

**The order, changed with the user (2026-11-22):** (1) Parallel in the kernels (registry entries:
an Elastic with a Fiber section first; lift `check_supported`'s refusal; a host-recurrence run; a
system test); (2) **Truss** (Femora's braced frame needs it); (3) **Femora's
SteelConcentricallyBracedFrame3D, fixed base, as the verification model** (`../Femora/src/femora/
tools/buildings/steel_concentrically_braced_frame_3d.py`: fiber W sections, force or displacement
beams, truss braces, rigid diaphragms with floor mass nodes): modes (K and M assembled on the host
in a test, Eigen's eigen solve, against OpenSees' `eigen` and Femora's `estimate_fixed_base_period`:
FemoraX has no eigen solver), gravity, a load-controlled push, base shaking explicit and implicit;
elastic fibers first (to rounding), then Steel01 (about 1e-10 at `-iter 30 1e-16`); the results kept
as a table in the repository and the test in the regular check; (4) beam output for recorders;
(5) Uniform damping on beams; (6) element loads on beams. Needs a plan and the user's approval
first: displacement control (pushover past the peak), an eigen solver inside FemoraX, and the
embedded beam with an interface (the user's EmbeddedBeamContact3D: the user calls it crucial; ask
where its source is and whether the first version needs slip and gap; it could move ahead of
items 4 to 6). Not covered by the braced frame: soil, embedded piles, DRM, concrete, brace buckling
(needs Corotational).
Estimates given to the user (not measured): milestone 4's remaining items 8 to 13 sessions, most
of it PML; multi-GPU 8 to 12 sessions; the embedded beam 6 to 10 sessions.
Not pushed: the nodes have no GitHub key; the user pushes from Stampede3.
- The commit after it: Parallel in the kernels (`ParallelSectionEntry`: an Elastic with a Fiber
  section of either class, either order; 19 material entries of 20 units; the force kernel against
  the host elements bit for bit on the CPU, 9.0e-17 on the H200). Still open for Parallel: runs
  against a host recurrence, a system test against OpenSees.
- Read for the Truss (OpenSees `TrussSection.cpp`, what Femora writes: `element trussSection tag i j
  secTag [-rho rho] [-cMass flag] [-doRayleigh flag]`): only the section's P response is used;
  Rayleigh damping is off unless `-doRayleigh 1`; the mass is translational (rho per length, lumped
  or consistent); small displacements (a brace yields but cannot buckle).
- The user (2026-11-22): Femora should stop depending on OpenSees in the future, not now. What
  Femora gets only from OpenSees today (`get_modes`: an eigen solver; displacement-controlled
  pushover) is later work, each with a plan first. For large models the proposal would be a
  matrix-free LOBPCG on the existing operator (with multigrid for big soil models); not scheduled.
- The Truss, first part, committed on the next node (2026-11-22): `physics/elements/
  truss_section_3d.hpp` (`TrussSection3d<Sec, NDF>`, NDF 3 or 6: force, tangent, lumped and
  consistent mass, the bar's frequency with end masses) and `test_truss_section_3d` (closed forms;
  a Steel01 fiber section yields at fy A). Still to do: an OpenSees driver (TrussSection in a
  Domain), the Rayleigh terms (only with `-doRayleigh 1`: Femora's `doRayleigh`, default 0; the
  user agreed the default stays off; stiffness damping on a truss refused in explicit stages as on
  beams), the operator, the stable step with nodal masses, the registry and kernels, the schema
  text (ask; an optional `do_rayleigh`), the converter (`element trussSection`). To read then:
  whether OpenSees applies Uniform damping to a truss.
- The check rule changed with the user (2026-11-22, CLAUDE.md "Workflow"): a light check for
  changes no kernel uses yet, the full check for kernel, reader and registry changes and once at
  the end of every node.

## 2026-11-22, Lonestar6 (the user moved the session there; CPU node, no GPU)

- `6829116` Truss step 2 (kernels), committed there after its full Vista check had passed
  (316 / 321 / 316 / 317 H200).
- Lonestar6 set up for CPU work: `scripts/ls6_env.sh`, presets `ls6-cpu-*`, `.venv-ls6` (with
  Femora), `scripts/ls6_opensees.sh` (`build/reference-ls6`: GCC, MKL, system Tcl), `scripts/
  check.sh` (CLAUDE.md, "Build and test"). Claude Code there: its own install in `~/.local/bin`
  (x86-64; Vista is aarch64) with `CLAUDE_CONFIG_DIR=/work2/08189/amnp95/claude-home`, started
  from `/work/08189/amnp95/dev/FemoraX` so the session is found.
- Schema 1.7 (trussSection; approved), reader, 11 fixtures, converter; the braced frame against
  OpenSees within 2.6e-15 (elastic and yielding braces).
- Approved and not started: schema 1.8, nodal loads (pattern `Plain` with `node` / `dof` /
  `value` rows; time series `Constant` and `Linear`; the applied force factor x series(t) x
  value, held by `load_const`; a load on a fixed DOF ignored, on a constrained DOF through T^T).
  Where it enters: next to `motions.apply_drm(time, force.f)` in the implicit stage and the
  explicit loops (external loads subtracted from the force), through the slots' contraction.
- Femora's SteelConcentricallyBracedFrame3D example exports (run with the machine's venv and
  `PYVISTA_OFF_SCREEN=true`): 101 nodes, 200 nonlinearBeamColumn, 40 trussSection, 5 fiber
  sections (112 cells), 80 rigidDiaphragm, a Plain gravity pattern with `load`, LoadControl,
  `loadConst`, `setTime`, a global `rayleigh a 0 0 0`, UniformExcitation (Kobe), Newmark with
  Newton and retries, `recorder vtkhdf` with member-end forces. Still needed to run it: the
  global `rayleigh` command in the converter (earthquake stage), nodal loads (gravity), beam
  output (member-end forces), displacement control (its pushover variant).
- Owed on the next GPU node: the GPU check of schema 1.7's reader work is not needed (no kernel
  change), but the end-of-node full check there should confirm it.
- `e9fa682` the Lonestar6 setup, schema 1.7, the braced frame against OpenSees (2.6e-15).
- The commit after it: nodal loads (schema 1.8), the fiber class 256, the converter for Femora's
  frame (docs/design.md, "Truss", the last paragraphs). **Owed on the next GPU node:** the full
  check there (the class 256 is a new kernel instantiation, and `plain_load` a new device loop).
- Femora's braced-frame example: its Tcl and OpenSees' VTKHDF output (56 s serial on Lonestar6)
  are in `/work/08189/amnp95/femorax_logs/cbf_reference/` (223 MB: not in the repository; a test
  would store a few node histories extracted from it). Next: compare FemoraX's run of the
  converted model with it (roof and floor displacements), elastic fibers first, then Steel01;
  then modes (K and M assembled in a test against OpenSees' `eigen`), the pushover with load
  control, beam output (member-end forces), and the remaining items of the structural list.
- **Femora's braced frame in FemoraX (2026-11-23, Lonestar6, CPU):** the converted example
  (schema 1.8, `--responses "disp accel"`) runs its gravity stage and 4,201 Newmark steps in
  132 s on 16 threads (OpenSees: 56 s serial; 2.2 Newton and 64 GMRES iterations per step on 255
  equations: the small-model direct solver would help here). Against OpenSees' run of Femora's
  own Tcl it differs by 31 % of the peak: Femora writes the global `rayleigh a 0 0 0`, which in
  OpenSees damps every node's mass, the five floor-mass nodes (250 t each, on no element)
  included; the converter's region of every element damps the elements' nodes only. Shown by an
  OpenSees run with `region -ele <all> -rayleigh a 0 0 0` in its place: FemoraX then agrees within
  1.2e-7 of the peak displacement and 8.7e-6 of the peak acceleration over the whole run (below
  1e-10 until the first yielding at step 447; after it the force beams' `-iter 10 1e-12`
  tolerance, docs/deviations.md). Schema 1.9 (approved 2026-11-23, after an explanation with the floor-mass example): an optional
  `nodes` dataset in `/damping/rayleigh/<index>` (OpenSees' `region -node`; the global command =
  every element and every node); done in the next commit.
- With schema 1.9, Femora's braced frame agrees with OpenSees' run of Femora's own Tcl within
  1.2e-8 (displacement) and 9.5e-7 (acceleration) over the whole run (docs/design.md, "Truss").
  Stored as `system.femora_braced_frame_vs_stored_opensees` (its first 10 s: 8.8e-16 before
  yielding, 1.3e-8 after; 23 s).
- The user's question on damping (2026-11-23, an opinion asked, nothing to change): only
  Rayleigh's stiffness part cuts the explicit step; mass damping does not, but it acts on the
  mass's own velocity (a spurious force on a building riding on soil) and falls with frequency;
  modal damping needs modes and couples everything. My recommendation given: Uniform damping on
  beams, braces and soil for soil-structure runs (2 to 3 % for steel), no betaK; so "Uniform
  damping on beams (and trusses: OpenSees applies none there, a deliberate difference)" would
  move ahead of beam recorders and element loads if the user agrees (not yet answered).

### Decided with the user, 2026-11-23 (the order from here)

1. **Uniform damping on beams and braces** moves ahead of beam recorders and element loads (the
   user agreed: their soil-structure runs are explicit, Rayleigh's stiffness part cuts the step,
   and mass damping acts on a building riding on soil). On the basic forces of both beams; on
   the truss's axial force (OpenSees applies none to TrussSection: a deliberate difference to
   record). OpenSees supports it on beam-columns: compare with `fit = "opensees"`.
   **Done 2026-11-23** (Lonestar6, CPUs; the H200 run is owed): as a section wrapper
   (`UniformDampedSection`; docs/design.md, "Uniform damping on beams and braces"); against
   OpenSees within 2.9e-13 on the damped braced frames. Open: explicit run of a damped frame as
   a stored test, the damped Aggregator / Parallel sections and the 32-filter bucket (each when a
   model asks), Femora's frame with Uniform damping in the validation matrix.
2. **Modes against OpenSees** right after (the user asked): Femora's frame with elastic fibers; K
   and M column by column from the matrix-free operator in a test, Eigen's generalized
   eigen solve, against OpenSees' `eigen` (frequencies and shapes). To confirm then: that
   OpenSees' `eigen` treats the diaphragm nodes' floor masses as its transient analysis does.
   **Done 2026-11-23** (Lonestar6, CPU): `system.femora_braced_frame_modes_vs_stored_opensees`,
   the 12 lowest modes within 8.3e-15 (omega^2) and 6.1e-13 (shapes), with the model's own
   Steel01 fibers (their initial tangent is elastic); a test tool, no eigen solver in FemoraX
   (docs/design.md, "Modes against OpenSees"). The measured damping of each mode with Uniform
   damping on the whole frame: done the same day (0.991-1.011 of the target with FemoraX's fit,
   0.80-0.87 with OpenSees'; the table in design.md). **Decided with the user (2026-11-23):** the
   default fit's lower static stiffness (below the band (1 - kcorr) of the stiffness; an offset
   after a removed static load) stays as it is, documented (docs/deviations.md): FemoraX is an
   SSI solver, gravity then shaking is exact. A fading correction was rejected (negative damping
   below the band).
   End-of-node check, Lonestar6: 325 / 328 / 325 pass (2026-11-23). The H200 check of everything
   since `6829116` is still owed.
3. **A validation matrix on Femora's SteelConcentricallyBracedFrame3D** (the user: "check all
   the structure elements we implemented ... so we can make sure we are closing the structure
   parts"). Proposed, each case against OpenSees on a short window, the Tcl exported by Femora's
   own class through a small script, the results in one table in the repository: elastic
   material; `member_formulation = "displacement_based"` (elastic and Steel01); `n_ele_col`,
   `n_ele_beam` > 1; `geometric_transformation = "PDelta"`; elastic sections through
   `section_factory`; mixed members through `member_options`; `-iter 30 1e-16`; explicit
   integration; then Uniform damping, modes, the pushover with load control. Not possible yet:
   Corotational, displacement control, member-end forces. **Asked, not answered:** whether the
   cases that need nothing new (about one session) come before the damping or right after it.
   The class's options: `../Femora/src/femora/tools/buildings/
   steel_concentrically_braced_frame_3d.py` (constructor arguments).
   **Done 2026-11-23, nine cases** as the live test `system.femora_braced_frame_matrix_vs_opensees`
   (docs/design.md, "The validation matrix"): the six of the first pass, elastic sections, mixed
   members, several elements per member (290 GMRES iterations per step: the slow case's
   reason), and a tenth, explicit integration (ExplicitDifference, 3.7e-14 over 4,000 steps).
   Uniform damping on the frame through Femora's own API is the twelfth (1.1e-14 with OpenSees'
   fit and the braces undamped as in OpenSees; 3.8 % apart with the braces damped, FemoraX's
   own behaviour). The matrix is complete for what is supported; Femora's side: its building
   region names five element tags that do not exist (the load-control pushover is the eleventh case: 54 steps to
   4,500 kN, 3.1e-11; with the example's 60 steps to 5,000 kN FemoraX follows OpenSees for 55
   steps, then GMRES with Jacobi fails on the softened frame; design.md). **Two results now ask for the small-model direct solver**
   (a plan for the user): this pushover, and the 290 GMRES iterations per step of the
   several-elements case.
4. Then beam output for recorders, element loads on beams, and the plans that need approval
   first (the embedded beam with an interface, displacement control, Corotational).
The OpenSees model of the 1.2e-8 comparison is Femora's example script run unmodified
(`examples/buildings/steel_concentrically_braced_frame_3d.py`, earthquake, nonlinear); FemoraX
ran that Tcl through the test converter (member-end forces dropped from the recorder).

### The validation matrix, a first pass in scratch (2026-11-23, Lonestar6; not stored as tests yet)

Femora's example with one setting changed by `sed`, exported by Femora, its first 10 s run by
OpenSees and by FemoraX (converted), four nodes' displacements and the roof's acceleration
(`tests/system/femora_frame/extract_histories.py`); largest differences of the peak:

| Case | displacement | acceleration |
|---|---|---|
| default: force-based, Steel01, `-iter 10 1e-12` (the stored test) | 1.3e-8 | 8.7e-7 |
| elastic material (`nonlinear = False`), force-based | 2.3e-15 | 1.0e-12 |
| `member_formulation="displacement_based"`, Steel01 (200 dispBeamColumn, yielding) | 2.2e-15 | 1.7e-12 |
| displacement-based, elastic | 2.7e-15 | 1.1e-12 |
| `geometric_transformation="PDelta"`, force-based, Steel01 | 8.6e-9 | 1.2e-7 |
| `element_max_iterations=30, element_tolerance=1e-16`, force-based, Steel01 | 2.2e-14 | 1.8e-12 |

So everything is at rounding except force beams with yielding fibers at Femora's default element
tolerance, and those reach rounding at `-iter 30 1e-16` (the deviation of docs/deviations.md,
confirmed on a whole building). Each case was checked to have changed the Tcl as intended.
`n_ele_col=3, n_ele_beam=2` with displacement-based members (480 beams, Steel01): displacement
3.8e-14, acceleration 6.4e-12, so it agrees to rounding too; but FemoraX took several minutes on 8
threads for 1,001 steps (OpenSees: seconds): look at its Krylov iteration count first (more
equations, and small rotational masses at the members' interior nodes; the run was `--quiet`, so
the count was not recorded).
The helper (`run_case.sh <name> <sed expressions>`: export, both runs, compare) was in the node's
scratch and is gone with it: about 30 lines, to be rewritten as the matrix's script in
`tests/system/femora_frame/` when the cases become stored tests. Still to run: elastic sections
through `section_factory`, mixed members through `member_options`, explicit integration.


### Beam output for recorders: schema 1.10 approved by the user (2026-11-23), to implement next

**Approved text** (asked with the dialog, "Approve"): two more values of the VTKHDF recorder's
`responses` attribute, `force3D` and `localForce3D`: cell data, 12 numbers per element and step, as
OpenSees' VTKHDF recorder writes them. `force3D`: the end forces and moments in global axes (node
i: Fx Fy Fz Mx My Mz, then node j); `localForce3D`: the same in the member's local axes (N, Vy,
Vz, T, My, Mz at each end). dispBeamColumn, forceBeamColumn and trussSection give their values (a
truss on 3-DOF nodes fills the three forces of each end and leaves the moments zero). Bricks in
the same file get zeros: a deviation to record (OpenSees writes the first 12 of a brick's 24
nodal forces there). A backward-compatible addition: schema_version 1.10, 1.0 to 1.9 still read.

**Read in OpenSees 955ceb0 (`SRC/recorder/VTKHDF_Recorder.cpp`):** the datasets
`CellData/force3D` and `CellData/localForce3D` (12 columns, with offsets like the other cell
data); each element is asked for its `"force"` and `"localForce"` responses; an answer of 12
values is copied, one of 6 goes to the slots 0-2 and 6-8, anything else is copied up to 12 values.
The beams answer `force` with their global resisting force and `localForce` with the end forces
in local axes (`ForceBeamColumn3d.cpp` around line 2933, `DispBeamColumn3d.cpp` the same
responses, `TrussSection.cpp` line 1091): read each `getResponse` before writing the physics
function (signs, element loads, whether the damping force is included).

**Steps (one commit each):** (1) the elements' output functions in physics (`recorded_force`,
`recorded_local_force` from the committed state, as `recorded_stress`), against the element
drivers; (2) the element-output kernel and the VTKHDF writer (today element output is refused
for beams: `stress3D6` only), schema 1.10, reader, fixtures, the converter (it drops these two
responses today: the frame tests pass `--responses "disp accel"`); (3) Femora's braced frame
compared on member forces too (the matrix and the stored test without `--responses`). Step 2
touches `src/exec`: full check, and the H200.

**The responses as OpenSees computes them (read 2026-11-23, 955ceb0), for step 1:**
- Beams, `force`: `getResistingForce()` (the 12 global nodal forces, without the damping force
  and without inertia). `localForce` from the basic forces `Se` (force beam) or `q`
  (displacement beam), with L the initial length and p0 the element-load reactions (0 until
  element loads): `[0] = -N + p0[0]`, `[6] = N`; `[3] = -T`, `[9] = T`; `[5] = M1z`,
  `[11] = M2z`, `Vy = (M1z + M2z) / L`, `[1] = Vy + p0[1]`, `[7] = -Vy + p0[2]`; `[4] = M1y`,
  `[10] = M2y`, `Vz = (M1y + M2y) / L`, `[2] = -Vz + p0[3]`, `[8] = Vz + p0[4]`
  (N = Se(0), Mz ends Se(1), Se(2), My ends Se(3), Se(4), T = Se(5)). Joint offsets do not enter
  (the basic system's length).
- TrussSection, `force`: `getResistingForce()` (6 or 12 values); `localForce`: a vector of the
  nodes' DOFs with `-P` in slot 0 and `P` in slot numDOF / 2 (P the section's axial force), so in
  the file the slots 0 and 6 for both node sizes.
- With Uniform damping OpenSees' `force` and `localForce` leave the damping force out (separate
  responses `dampingForce`, `localDampingForce`): FemoraX's damped section adds the damping to
  its resultants, so the recorded force needs the section's own resultants (as `recorded_stress`
  of the damped material gives the material's own stress). Decide and record it with step 1.

**Done 2026-11-23 (the next Lonestar6 node), steps 1 to 3:** the sections' `recorded_resultant`,
the elements' `recorded_force` / `recorded_local_force`, the member-output kernel, the 6- or
12-value cell responses in the recorders and the writer, schema 1.10 with its reader and
fixtures, and the comparison with OpenSees' recorder in every case of the validation matrix
(docs/design.md, "Beam output for recorders"). The stored frame test still converts with
`--responses "disp accel"` (its stored reference has no member forces). Next: element loads on
beams (schema text to ask). Owed: the H200 check (now also the member-output kernel).

### Element loads on beams: schema 1.11 approved (2026-11-23); step 1 (physics) done

The approved text, the design and what remains are in docs/design.md, "Element loads on beams".
Next steps, one commit each: (2) `io::Model` data, reader 1.11, fixtures, schema/v0/README.md;
(3) the compile step's parameter sets and slots, the registry's adapters, the time loops' load
factors (find every place `InternalForce::step` is set), `loadConst`; a kernel test against the
host; (4) the converter's `eleLoad`, an OpenSees element driver (both beams, both load types,
Linear and PDelta), a system test against OpenSees. Step 3 touches `src/exec`: full check and the
H200.

**Done 2026-11-23 (the next Lonestar6 node): steps 2 to 4** (docs/design.md, "Element loads on
beams"): reader and schema 1.11, the compile step's slots and parameter sets, the load factors
in the time loops, the converter's `eleLoad`, and the braced frame with element loads against
OpenSees (4.3e-15). Left: an element driver with eleLoad, Femora's frame with element loads in
the matrix, member forces with loads against OpenSees' recorder. With this the structural first
version's five items are in (Aggregator, Parallel, beam output, Uniform damping on beams,
element loads); owed: the Parallel section's system test and the H200 check of everything since
`6829116`.

Parallel section's system test done (2026-11-23): two columns in
`system.fiber_beams_vs_stored_opensees` (4.3e-15 and 2.4e-11). The structural first version is
complete on CPUs; owed: the H200 check of everything since `6829116`.

### Local time stepping with mass damping: host prototypes done (2026-11-23)

docs/design.md, "Local time stepping", step 4: the published LTS-LFCN2 keeps the unstabilized
scheme's unstable steps; FemoraX's variant (the damping in the coarse update only, the
stabilized substeps unchanged) is second order, as accurate, stable over the whole sweep and
costs nothing extra (`test_lts_damped`, 1D). Done the same day in the CentralDifference LTS path
(`Lts3D.MassDampingMatchesTheHostReference`, 5.6e-13). Next for LTS: ExplicitDifference's
lagged damping, stiffness damping, Uniform damping, material state, multilevel. The paper's PDF is not in the repository
(arXiv:1205.0654).

### State after the Vista gh node of 2026-11-24

**FIRST FULL SSI RUN (2026-11-26, Vista gh, H200): the five-storey building on its mat in the
nonlinear Site 2 basin: 6 min 54 s.** The user chose the SW4-verified basin over the Hercules
input. No official example has both, so the model is COMPOSED (the script kept at
`/work/08189/amnp95/femorax_logs/ssi_site2_five_story_mat_script_20261126.py`; run folder
`/scratch/08189/amnp95/femorax_runs/ssi_site2_five_story_mat/`, purged in time): Femora's
Hercules example (building, mat, 721 embedded-node ties, rigid diaphragms, absorber, dampings,
stages) with the soil layers of `examples/domain_reduction_method/basin.py` and the one-frame
Site 2 DRM file (`/work/08189/amnp95/femorax_data/drm_one_frame/DRMmotions.zip`, unpacked to
`/scratch/08189/amnp95/drm_inputs/one_frame/Site2_DRMinput_1km/OpenSeesDRMinput.h5drm`; identity
transformation), 27.4 s. The two examples share the box (128 x 128 x 48 m, 4 m grid), the basin's
shape and its PressureIndependMultiYield material. Exported by Femora (8 s), converted
(`--explicit 5e-5 --responses "disp accel"`), `femorax check`: valid, every component supported.
52,060 nodes, 47,224 elements, 135,294 equations. Log:
`/work/08189/amnp95/femorax_logs/ssi_site2_five_story_mat_h200_20261126.log`:
- gravity_elastic: 10 LoadControl steps, 1.1 Newton and 3,066 GMRES + Jacobi iterations per step;
  gravity_reequilibrate: 10 steps, 2.1 Newton and 4,014 iterations per step; the two together
  about 70 s (static stages are where a better preconditioner would pay);
- earthquake_response: ExplicitDifference, 548,000 steps of 5e-5 s in 341 s: 0.623 ms per step;
  **the stable step is 2.12e-4 s**, 4.2 times the example's 5e-5 (OpenSees' penalty ties are
  exact ties here), so the same model could take about 137,000 steps;
- 413.97 s in all (wall 6:54), 1,370 records (whole mesh, displacement and acceleration, single
  precision, 1.7 GB); device memory estimate 0.55 GB; kernel `team_gather_ept2_cached` (tuned).
- Sanity only (no OpenSees comparison of this model exists): every value finite; peak displacement
  0.12-0.19 m and a final offset of about 0.10 / 0.07 / 0.035 m shared by the roof, the mat and
  the ground surface (the record's static offset); roof peak acceleration 2.4 / 5.2 / 4.3 m/s^2.
- **At 2e-4 s (0.94 of the stable step): 2 min 43 s** (162.8 s; the shaking 137,000 steps in
  89.5 s, 0.653 ms per step; log `ssi_site2_five_story_mat_h200_dt2e-4_20261126.log`). Against
  the 5e-5 s run, over the DRM box and the building: displacements within 1.9e-4 m (0.10 % of the
  0.196 m peak), accelerations within 0.48 m/s^2 (3.9 % of the 12.2 peak), the roof's peak
  displacement the same to four digits and its peak acceleration within 0.1 %.
- A movie (pyvista, off screen on the node): `/work/08189/amnp95/femorax_plots/ssi_site2/
  ssi_site2_five_story_mat_dt5e-5.mp4`, script `/work/08189/amnp95/femorax_logs/
  ssi_movie_20261126.py`. Found by it: the VTKHDF writer gives every cell the type 12
  (hexahedron), the two-node beams and braces too (the script takes the type from the node
  count). Fixed (2026-11-25): beams and trusses are VTK_LINE (3), as OpenSees' recorder writes
  them; the stored frame test checks it and the live matrix compares the types with OpenSees'
  element by element.
- No automatic step exists: a stage's dt is given and checked. An option to take a fraction of
  the stable step would be a schema matter (to ask first).
The user's OpenSees run of the Hercules case: 32 hours on 88 ranks (their figure; another input
and 35 s, so not the same run). The converter gained `-lumped` on bricks and merges several
VTKHDF recorders into one whole-mesh file.

**The Hercules SSI example (the user, 2026-11-26: OpenSees takes 32 hours on it; how long does
FemoraX take?).** Femora's `examples/soil_structure_interaction/high_fidelity_ssi_basin_hercules.py`
(the clone moved to origin/main 97a5dc91 at the user's request): a 128 x 128 x 48 m box on a 4 m
grid with a PressureIndependMultiYield basin, an 8-layer Rayleigh absorber, a concrete mat tied to
the soil and the five-storey braced frame tied to the mat by ASDEmbeddedNodeElement (721 ties),
rigid diaphragms, Uniform damping on the building, frequency Rayleigh in the soil, H5DRM
(`Hercules_V2_DRM_Box_<site>.h5drm`), two static gravity stages, then ExplicitDifference at
5e-5 s to 35 s (700,000 steps), 88 OpenSeesMP ranks. A dry run on Vista (scratch:
`/scratch/08189/amnp95/femorax_runs/hercules_dryrun/`: a copy of the script with the DRM file's
checks skipped, site 0, plastic basin, five storeys, mat): Femora exports it in 30 s (52,060
nodes, 47,950 cells: 46,984 stdBrick, 200 dispBeamColumn, 40 trussSection); the converter turns
it into a model file (after one fix: `element stdBrick ... -lumped`); `femorax check` stops only
at the missing DRM file. NOT RUN YET: the Hercules DRM files are on Stampede3's scratch
(`/scratch/08189/amnp95/drm_inputs/h5drm/`); the user is asked to copy one to Vista. To watch
when it runs: FemoraX reads the DRM file in one frame and turns stations and motions alike
(OpenSees flips the z motion and does not turn the horizontals: docs/deviations.md), so with the
example's transform the motions will differ from OpenSees' unless the file is prepared for it;
the exact ties replace the penalty K = 1e6 (the stable step may differ); the absorber's betaK
sets the explicit step.

**DECISION (the user, 2026-11-26): FemoraX runs models at the smallest stable step; local time
stepping is not pursued further for now.** Reasons: no LTS method is ready for yielding materials
(the two-part coupling of Gravouil & Combescure worked in 1D prototypes only), and any LTS gives
the soil only its own step's accuracy (undamped long runs 7-34 % off where a small-step run is
1-4 % off; below 1 % with 5 % damping). The committed LTS (elastic materials, Uniform or mass
damping, beams; 2.4-7.9x on the test columns) stays as a developer option, off by default; the
plan for the two-part method in the solver is NOT approved and not to be started. The notes below
are the record of the study. Next work: the agreed order before this study: the full nonlinear
model at the smallest step for a profile, then kernel optimization; the small open items
(passivity acceptance test of the fit, the fit's slow refusal, re-reading the second review's
proof) only if they matter to something else.

**Nonlinear materials under LTS: an idea, written down, not verified** (`/work/08189/amnp95/
femorax_logs/lts_nonlinear_argument_20261124.md`; a third review was started at the end of the node,
its files would be `lts_review_20261124/r3_*`). The scheme of the Uniform damping commit, with any
history-dependent element force f: u~ = Q* u_n, F = f(u~ history) - K_ref (u~ - u_n),
u'' = -Q M^-1 F, is algebraically the ordinary central-difference scheme for a modified model (the
elements evaluated at u~ with their forces pulled back by Q, plus a spring Q A - Q A Q* >= 0), whose
stiffest response obeys the step limit when K_ref bounds every element's stiffness. So LTS would be
"as stable as the ordinary explicit scheme" for yielding soil and fiber beams. Open: stiffening
materials (dilation; K_ref with a margin, a periodic check and a stop first), non-symmetric
tangents, accuracy, a kernel for K_ref v without touching state. The user wants this pursued
(2026-11-24); the agreed order stays: review, a 1D prototype with yielding elements, then the
solver; and a profile of the full nonlinear model without LTS. Ideas from the user for later: pick
LTS or the global step automatically by timing both at the start of a stage (as the kernels'
auto-tune; a deterministic mode with a fixed choice).
**The third review's result (2026-11-24, a subagent's 1D tests, `lts_review_20261124/r3_*`; not
yet understood):** the equivalence is an exact identity for any force function (confirmed to 8e-13
on elastoplastic bars), a K_ref below the elastic stiffness blows up as predicted, and all 72
yielding runs (p 2-8, cyclic loading to 3-50 yield strains) stayed bounded. BUT the accuracy is
bad when the FINE elements yield: displacements off by 0.4-0.9 of the peak and plastic strains by
0.9-1.3 against a run at dt/64 (yielding in the coarse region only: 0.08-0.19 and 0.05-0.29, about
the coarse step's own level). Our reading, to be tested: plastic flow localized in a fine (stiff or
small) element is a high mode of the elastic reference operator, and u~ = Q* u shrinks exactly
those components, so the material of a fine element is fed too small a strain increment. If so,
the state of fine elements must advance with the true strain (in the substeps, or from u_n), and
the adjoint structure that gives the guarantee is lost there: more work, no result yet. The bound
of Claim 2 also needs a symmetric tangent. Stable is not the same as right: nonlinear LTS is NOT
ready; do not put it in the solver. (The linear Uniform damping case is not affected in the 3D
test: 3.95e-2 against the global 4.00e-2 with the inclusion damped.)
**Nonlinear materials under LTS: where the 1D study stands (2026-11-25, third gh node; prototypes
in `/work/08189/amnp95/femorax_logs/`: `lts_nonlinear_schemes_prototype_20261125.cpp`,
`lts_physical_stability_prototype_20261125.cpp`, `lts_physical_stability_damped_prototype_
20261125.cpp`, `lts_gc_coupling_prototype_20261125.cpp`).** Elastoplastic bar (return mapping,
hardening 5 % and perfectly plastic), small or stiff fine elements, p = 2, 3, 5, 8, dt 0.3-0.9 h_c,
yielding in the fine region / the coarse region / everywhere, cyclic load, against a global run at
dt / (32 p); mean error of the plastic strain over 28 runs per row (a global run at dt / p: 1-6 %):
- S1, the committed scheme's form (state driven by u~ = Q* u): 33-97 %. Out for yielding.
- S2, the polynomial on the nonlinear force with the state driven by u_n: 6-34 %; bad when fine
  elements yield (the elastic reference operator's polynomial scales the force of the fine
  region's modes as if they were stiff, while a yielded element is soft). Out as it is.
- S3, physical substeps (nodal subcycling: the coarse nodes one step, the fine nodes p real steps
  with the coarse nodes moved at their step velocity, fine and ring materials updated every
  substep): 2-27 %, as S2 for coarse yielding and 3-11 % for fine yielding; the best. No run blew
  up with yielding. BUT elastic and undamped it has unstable steps, as the literature says of
  subcycling: 91 of 1,300 runs (10 meshes x 130 steps, 40,000 coarse steps) grow, from 0.42 h_c.
  Mass damping does not cure it (49 at 2 %, 24 at 5 % of the first mode). **A very small
  stiffness-proportional damping does: 0.5 % at the coarse mesh's highest frequency (beta = 0.01
  / w_c, about 3e-5 at 10 Hz for a mesh frequency of 1.6 kHz): 0 of 1,300.** More stiffness
  damping fails at the upper steps for the usual reason (it cuts the explicit step, p times more
  in the fine elements): 25 at 2 %, 127 at 5 %.
- An element-partition coupling with an interface multiplier (Gravouil & Combescure's form, from
  memory): our quick implementation is unstable and lets the interface displacements drift: taken
  as OUR ERROR until the papers are read (asked of the user: Gravouil & Combescure 2001, Prakash &
  Hjelmstad 2004, Daniel 1997 / 1998, Smolinski, Belytschko & Lu 1993).
A closer look at that damping (`lts_physical_damped_study_prototype_20261125.cpp`) says it is NOT
a robust cure: in every element, 0.05 / 0.1 / 0.25 / 0.5 / 1.0 % leave 94 / 68 / 24 / 0 / 4 of 1,300
runs growing (too little does not remove the resonances, too much cuts the explicit step); in the
fine and ring elements only it never clears them (185 / 175 / 130 / 94 / 49). With yielding over
longer runs (T = 40) S3's errors stay at 5-27 % of the plastic strain with hardening, with or
without the damping, but reach 46-54 % for perfectly plastic small fine elements (drift
accumulates there; the global run at dt / p was not measured over T = 40). So: no scheme for
yielding fine elements is ready. S3 is the most accurate of the three and is what production
codes do, with the known caveat of unstable steps. Next, in this order: read the published stable
couplings (papers asked of the user), not more trials of our own; meanwhile the full nonlinear
model runs without LTS. Nothing of this is in
the solver; the solver still refuses yielding materials under LTS.

**Later the same day (2026-11-25): the published coupling works, and where to go.** The user
uploaded Gravouil & Combescure 2001 and three more papers (renamed in the papers folder). Our
implementation's error: the FREE velocity of the coarse subdomain must be interpolated (its value
at the step's start is the total velocity less the link part of the last multiplier; eqs 12-25).
Corrected (`lts_gc_coupling_prototype_20261125.cpp`): element partition, each subdomain the
ordinary central difference at its own step, a multiplier on the interface velocity at every fine
step (a scalar per interface node with lumped masses): 0 of 2,600 undamped elastic runs grow (the
method is proved stable for linear problems; it dissipates at the interface: the random start's
energy fell to 1e-6..1e-3 in 40,000 steps); with yielding (336 runs) none blew up, plastic strains
within 3-10 % (fine yielding) of dt / (32 p), the coarse step's own error for coarse yielding,
interface displacement gap under 1 % of the peak. The papers: GC "exhibits excessive numerical
damping" (Karimi & Nakshatrala, arXiv 1305.6355, who also dispute Prakash-Hjelmstad's energy
claim and give their own method); MGC and BGC-macro tie at the coarse step with zero interface
pseudo-energy (Fekak et al. 2017's review); our reading, to confirm: those need the link problem
over a whole coarse step, exact for linear subdomains only. Also tried and rejected: the one-piece
scheme with the substeps on each element's current tangent (accurate when it survives, blows up
in 22 of 28 runs with fine yielding: an element can unload inside the step).
**The two-part method, second round (2026-11-25, the user: "continue the paper two part";
`lts_gc_coupling_damped_prototype_20261125.cpp`, 1D):**
- The interface's dissipation on SMOOTH motion: the elastic bar released in its mode 1, 2, 4, 8
  (0.5-4 Hz in its units), 20 periods, small-element and stiff fine parts, 2 / 4 / 8 small steps,
  dt 0.5 and 0.9 h_c: an equivalent damping ratio of 0.002 % to 0.6 % (most below 0.2 %; two
  entries read -0.13 / -0.15 %: the noise of this energy measure). Small beside a physical 5 %.
- With Uniform damping (5 % over 0.3-30 Hz, both fits; each subdomain's filters at its own step;
  the coarse step 0.30-0.95 h_c / sqrt(kappa)): 0 of 7,800 elastic runs grow (both parts damped,
  the soil only, the fine part only; 10 meshes x 130 steps x 20,000 steps each). Against the
  damped global run at dt / (32 p), both parts damped (24 runs each): elastic, displacement within
  0.3 % of the peak (max 0.7 %); the fine part yielding: displacement 0.5 % (max 1.1 %), plastic
  strain 1.1 %. (The comparison with a reference was made for "both parts damped" only.)
- Long runs at the basin's ratio (2026-11-26, `lts_gc_coupling_long_prototype_20261126.cpp`: 4
  small steps, 10,000 coarse steps, a slowly modulated cyclic load, the fine part yielding with
  5 % hardening): with 5 % Uniform damping the displacement stays within 0.2-0.9 % of the peak of
  the damped run at dt / 128, the plastic strain within 2.5-4.4 %, the interface gap below 0.3 %
  and not growing (its last 500 steps are below its maximum). Without any damping the errors
  are the coarse step's accumulated phase error (5-30 % of the peak over 10,000 steps), the gap
  still below 0.9 %.
- The user's objection (2026-11-26): the undamped long-run errors are bad. Checked
  (`lts_gc_coupling_undamped_check_prototype_20261126.cpp`, the same run without damping, against
  dt / 128): elastic: the two-part coupling 6.8-30 % of the peak, the PROVEN one-piece LTS
  9.1-34 % (slightly worse), the ordinary scheme at dt / 4 1.2-4.1 % and at dt / 8 0.3-1.3 %. So
  the error is the coarse step's own accumulated phase error (second order in the step), common
  to both LTS methods, not the coupling's: under LTS the coarse part has the accuracy of a run at
  ITS step, where a small-step run gives it the fine step's accuracy for free. With the fine part
  yielding and no damping the case itself is ill-conditioned: the ordinary scheme at dt / 4 and
  dt / 8 is 29-33 % and 13-30 % from the reference in plastic strain (the two-part 45-55 %).
  With 5 % damping everything is below 1 % (displacement). To put plainly to the user: LTS trades
  the soil's accuracy at the small step for speed; how much that matters is to be seen on a
  damped, realistic model, and the coarse step can be lowered (0.5 of the limit instead of 0.9).
- **A plan for the solver was put to the user on 2026-11-26 (below in the conversation, not yet
  approved; nothing coded):** the element partition from the LTS levels (no ring), batches split
  by part, each part's own force vector, masses and step context, Newmark-explicit steps with the
  interface multiplier per shared equation, a host reference first.
So in 1D the method is stable, accurate with yielding in the fine part, adds little damping of
its own on smooth motion, and takes Uniform damping as it is. The user's goal for it (2026-11-25):
a full soil-structure model run both ways, the smallest step everywhere against this method, to
see the difference in results and run time. That needs the method in the solver: a plan for the
user's approval first (a new stepping mechanism: element partition into two subdomains, duplicated
interface nodes with split lumped masses, each subdomain's ordinary explicit step, the multiplier
per interface equation at every fine step; how it sits with constraints, DRM, recorders, LTS
levels, GPU launches). Not started.

**Ideas put to the user (2026-11-25), none decided:** (1) the structure implicit and the soil
explicit at the soil's step, tied by the same paper's multiplier (explicit-implicit is its
subject; no interface dissipation at equal steps; yielding beams by the verified implicit path;
cost of the structure's solve per step unknown): **REJECTED by the user (2026-11-25: "do not
check implicit-explicit idea i don't like it"); not to be prototyped or proposed again unless the
user raises it**; (2) opt-in mass scaling of a few
stiff elements, reported; (3) the explicit-explicit two-part method above. Until then: nonlinear
models run at the smallest step; the solver refuses yielding materials under LTS.
Committed this node: LTS timings (`415cae4`), linear beams with state under LTS and the fix of the
stable-step re-check (this commit).

**Another route for yielding fine elements, a first 1D look (2026-11-24, the last minutes of the
node; `/work/08189/amnp95/femorax_logs/lts_physical_substeps_prototype_20261124.cpp`):** physical
substeps (classical nodal subcycling, the form of Rietmann's Newmark LTS): the coarse nodes take
one step, the fine nodes p real steps dt/p with the coarse nodes moved at their step velocity, and
the fine and ring elements' materials updated at every substep with their true strain. 36 short
runs (elastoplastic bar with hardening, small or stiff fine elements, p = 2, 4, 8, 0.5 and 0.8 of
the coarse limit, yielding in the fine region / the coarse region / everywhere): all bounded;
yielding in the fine region: plastic strains within 4-14 % and displacements within 2-4 % of a run
at dt/(32 p) (the smoothed scheme: about 100 % and 40-90 %); yielding in the coarse region or
everywhere: 7-35 % and 2-8 %, the coarse step's own error (a global run at dt/p: 1-16 %). No
stabilization, no stability argument (subcycling is known to have narrow unstable steps), no
damping, short runs only. Idea to examine: this form for the elements with history, the proved
polynomial form for the linear part, and how the two meet; the published analyses to read first:
Rietmann et al. 2017 (in the papers folder), Belytschko / Smolinski / Daniel on subcycling.

**Uniform damping under LTS is in the solver (2026-11-24, second gh node; committed `2f14c2d` after
the full check, H200 included):** docs/design.md, "Local
time stepping", step 4, Uniform damping (the scheme, what is proved and by whom, the time loop's
recipe, the 3D test). Next there: re-read the second review's energy proof, a passivity acceptance
test in the fit, a test with damped beams under LTS, then the full nonlinear model without LTS
for a profile (agreed with the user) before any nonlinear LTS.

**The fit guard (committed 2026-11-24, after the full check on a gh node, H200 included).**
FemoraX's fit accepts only weights with 1 - kcorr > 0 and 1 + 2 eta sum alpha - kcorr > 0 and gives
up a filter count whose iteration leaves that range; the refusal's message names the ratio and the
ways out (`FemoraxFitIsRefusedWhenItsStiffnessWouldBeNegative`). Every fit at 0.5-15 % over six
bands is unchanged bit for bit (one exception: 15 % over 0.05-50 Hz had kcorr 266 and is now
refused); 20 % over 0.5-20 Hz now has a physical fit (13 filters, kcorr 0.53; before: kcorr 29);
20 % over 0.1-10 Hz and every 30 % case are refused (a refusal can take up to a minute: the search
tries every filter count; to shorten). To add: docs/design.md ("Frequency-independent damping":
the fit's range).

Committed: mass damping in the CentralDifference LTS path, and the cheaper stability sweeps of
`test_lts_damped` (h_c = 0.1, 150 and 125 samples, seconds in every preset). The full check ran on
a gh node (H200 included: everything since `6829116`, i.e. the fiber class 256, nodal and element
loads, damped sections, member output, the LTS change). It found two test problems, no solver
problem: (1) on h_c = 0.1 the stabilization nu = 0.01 leaves 4 of 125 steps unstable even without
damping (none on h_c = 0.05), so the outer-damping sweep now runs at the solver's nu = 0.05;
(2) `BeamKernels.UniformDampingOnBeamsAndBraces` compared a damped and an undamped static force bit
for bit, which holds on hosts only (two kernels on the H200: 3.5e-16), now a tolerance on devices.
After the fixes the affected tests passed in all four presets.

**Uniform damping under LTS: prototypes only, outside the repository** (`/work/08189/amnp95/
femorax_logs/`: `lts_uniform_derivation_20261124.md` and four `lts_uniform_*prototype*.cpp`; an
independent review in `lts_review_20261124/`). Findings on the 1D bar: evaluating the damped
elements as they are in every substep is unstable; applying the LTS polynomial of the unrelaxed
operator to the whole force with the filters driven by the plain strain is stable except when
damped coarse elements touch undamped fine ones (radius 1.0003-1.0014, p >= 3); driving the filters
with the strain of u~ = Q* u (the adjoint of the force's polynomial, a side recursion of the
substeps, no extra products) gave no unstable step in 192 configurations x 80 steps and second
order, at the cost of two polynomial passes over the elements touching fine DOFs. Not proven; not
in 3D; nothing in the solver. Agreed with the user (2026-11-24): finish this piece (review, 3D
column, elastic beams), then run the full nonlinear model without LTS for a profile and optimize
kernels first; nonlinear materials under LTS (idea: the elastic stiffness in the substeps, the
material updated once per coarse step) only if the profile asks for it. No Lean proof.
**Weights of mixed sign (2026-11-24; the addendum and the second review in
`lts_uniform_derivation_20261124.md`, `lts_review_20261124/r2_*`).** FemoraX's fit has negative
weights from 5 % and OpenSees' has one for a narrow band (1-5 Hz). The scheme is stable for any
passive fit: the loss sum_i c_i w_i w / (w^2 + w_i^2) >= 0 at every frequency, in and out of the
band (our spectral argument; the second review reports a full energy proof through the
positive-real lemma, an exact passivity certificate, 672 direct runs of 200,000 steps without
growth, and that the condition is sharp: 0.1 % of negative loss destabilizes the global scheme and
LTS alike). Every fit of both kinds at 1-20 % over five bands is passive. A candidate acceptance
test for the fit (not in the code yet). The review's proofs are a subagent's; ours to re-read.

**The independent review (2026-11-24; `lts_review_20261124/REPORT.md`, `PROOFS.md`; a subagent's
work, its proofs not yet re-read by us):** it reports both open steps proved for filter weights
>= 0 (A~ <= A under the fine condition dt^2 lmax(Pi_f A Pi_f) <= omega (delta + 1); a
non-increasing energy for leapfrog with trapezoidal filters when dt^2 S < 4 strictly and the
relaxed operator is >= 0), no counterexample in about 640,000 samples of its own implementation
(1D bars and random general systems, p 2-12), and no one-pass variant with the same guarantee.
Gaps it found: (1) FemoraX's fit has negative weights (min alpha -0.014 at 5 %, -0.99 at 10 % over
0.5-20 Hz), which the proofs do not cover: tested stable on a small sample only; (2) **a fit
problem, separate from LTS, to fix:** `uniform_damping_fit_femorax` at 20-30 % returns ok with
kcorr of 29 and more (a negative relaxed stiffness; our own prototype blew up at 20 % from it):
the fit must fail, or the reader refuse, when kcorr >= 1; (3) its long-run growth test was
inconclusive (flagged cases with radius <= 1, probably roundoff of its squaring: to be redone by
direct stepping).
The literature search on LTS with damping: `/work/08189/amnp95/femorax_logs/
lts_damping_literature.md` (to be summarized in `docs/research/time_step_remedies/`); the papers
are in `/work/08189/amnp95/femorax_papers/` (never in the repository).

## Embedded beam: research before any code (2026-11-25, Vista gh)

Order agreed with the user: the VTKHDF line cells (done, 415ce71), then the embedded beam, then
optimization. The user's decisions: Femora generates the interface points (the file carries them);
perfect bonding first; the mesh dependence ("locking") must be solved before the element is built.
Target set by the user: within 10 % of a solid pile that shares its nodes with the soil, in every
situation (coarse or fine mesh, any pile position, elastic or nonlinear soil).

Study outside the repository: `/work/08189/amnp95/femorax_logs/embedded_beam_study_20261125/`
(scripts, logs; plots in `/work/08189/amnp95/femorax_plots/embedded_beam/`), built on the user's own
bonded surface-mortar prototype `tests/reference/ebsm.py` inside the uploaded EmbeddedBeamContact3D
package (`/work2/08189/amnp95/uploads/embedded_beam/`). Elastic soil, lateral head load. Findings:
- Locking comes from the spacing of the conditions along the pile: more than one condition node per
  soil element along the pile over-constrains (two per element: 0.57-0.72 of the true head
  displacement; four: 0.004). The beam mesh itself may be finer. In OpenSees'
  EmbeddedBeamInterfaceP the conditions sit on the beam nodes: the fault.
- Around the pile, force and moment (6 conditions per node, EmbeddedBeamInterfaceP's space) give
  the same result as Fourier m = 1 (9); more modes only lock coarse meshes.
- Even so, soil elements wider than about the pile radius give a stiff pile (0.44 with 2 m elements
  around a 1 m pile; 0.86-0.88 for a 1.6 m pile in 0.5 m elements): the mesh sees a wider pile.
- A soft bonded law in place of the rigid tie removes it: a spring whose compliance is the
  difference between two 2D plane-strain problems on the horizontal mesh layout at the pile (the
  embedded section on the actual mesh, and a rigid disc on a fine fitted mesh), nothing fitted (the
  idea of Peaceman's well correction; not found in the pile literature in a short search). 51 cases
  (three pile shapes, element sizes 2 m to 0.125 m, three positions): head displacement within
  3.2 % of the beam tied to an excavated hole. Against a solid pile sharing nodes (0.8 and 0.6 m
  piles in a 4 m box): head 0.97-1.01, largest moment 0.975-1.04, the profiles of displacement, shear
  and moment on the solid pile's; the rigid tie gives 0.51-0.93 and wild shear near the base.
Not done: nonlinear soil (the spring is elastic; idea: build it from the soil model at sample points
across the missing ring), axial load and torsion (one spring for every direction so far), other
stiffness ratios, layered soil, inclined piles, the explicit stable step, the exact (eliminated)
form for the part that stays a tie. No plan for the element is approved yet.

**Embedded beam, second session (2026-11-25): very coarse elements and a pile group.** The user's
target use: regions with many buildings on piles, coarse soil elements, layered nonlinear soil.
Model: a 12 m box, piles 0.6 m wide and 8 m long (bending length about 2 m), elastic soil; the
true model now a beam tied to the nodes of its section in a fine tiled mesh (8-node bricks model a
slender pile's bending badly: the solid pile's head moved 14 % between 8 and 16 layers; the tied
beam 2 %, 0.6 % at 32). Ratios to the true model (head displacement, largest moment):
- The flat-slice spring of the first session: one pile, elements 0.5 / 1 / 2 / 4 m wide: 1.00 /
  1.00 / 1.08 / 1.14-1.19 in the head and up to 1.40 in the moment: fine up to about half the
  pile's bending length, too soft beyond. A 2 x 2 group 2 m apart: 1.01 (0.5 m), 1.05 (1 m), 1.44
  (2 m), 1.2 (4 m); the group's own slice matrix is worse (1.7-2.1). Three repairs tried, none
  works (a slice varying along the pile; the moments tied rigidly: 0.31-0.62; the moments' springs
  from an anti-plane slice).
- What works: **the missing flexibility measured in 3D on a patch** (`patch3d.py`). Per pile node
  (6 values, glue nodes = beam nodes): F_true (the soil's flexibility on the pile in a fine patch)
  minus F_coarse (the same through the coarse patch, the soil seen by a pile node being the
  hat-weighted mean displacement and rotation over the pile's surface), inverted to a spring matrix
  between the pile nodes and that mean; a group's piles in one matrix. Exact by construction when
  the patch is the whole model (1.000, 1.000). Smaller patches: one pile, 2 m elements, patch 3 x 3
  elements: 0.996, 1.001; the pile's own element only: 0.875, 0.992 (2 m) and 0.855, 0.979 (4 m).
  Group: 2 m elements, patch 4 x 4 elements: 0.997, 1.002; 2 x 2 elements: 0.959, 1.027; all four
  piles in one 4 m element, patch = that element: 0.863, 1.016. The missing flexibility had no
  negative eigenvalue in any case. Rigid ties on the same meshes: 0.12-0.26.
- With the spring the glue nodes may be as dense as the beam nodes (no locking: the rigid tie with
  four condition nodes per element gave 0.006).
- Explicit stable step (lumped masses): joined by the spring it equals the pile's own (7.73e-5 s
  for 0.5 m Euler-Bernoulli elements; the soil 3e-3 to 3e-2 s): the spring costs nothing (its
  stiffness eigenvalues 1e6 to 2e8 N/m for elements from 4 m to 0.5 m).
Open: the patch size needed for 4 m elements (the test box was too small for a 3 x 3 patch),
layered soil, axial load and torsion (in the matrix but not loaded yet), dynamics, the cost of the
patch solves for thousands of piles (independent, reusable for equal layouts and profiles; 2-26 s
each in Python), the dense matrix of a large group, and nonlinear soil (the measurement is elastic;
no idea tested yet). No plan for the element is approved yet.
- Axial load and torsion with the same patch springs (2026-11-25, `axial_twist.py`; head settlement and
  head twist over the true model's): one pile, 2 m elements with a 3 x 3 patch: 0.999 and 1.001
  (rigid tie 0.91 and 0.16); 1 m elements, 4 x 4 patch: 0.999, 1.003; 4 m elements, the pile's own
  element: 0.989, 0.981 (rigid 0.80, 0.025). The 2 x 2 group: 1.000 and 1.001 (2 m, 4 x 4 patch),
  0.992 and 0.991 (all piles in one 4 m element). So the small patch's error (0.855-0.875) is in the
  lateral response only. An explanation page for the user: `embedded_beam_explained.html` in the
  study folder.
- Layered soil with the patch springs (`layered.py`: E 10 / 30 / 80 MPa in layers the coarse elements
  follow; lateral, axial, torsion): one pile, 2 m elements, 3 x 3 patch: 0.997 (moment 1.000), 0.999,
  1.001; 1 m elements: 0.990, 0.999, 1.002; the pile's own element only: 0.886 (moment 0.960), 0.994,
  0.993. The 2 x 2 group, 2 m elements: 4 x 4 patch 0.998 / 1.000 / 1.001, 2 x 2 patch 0.968 / 0.998 /
  0.999. No negative eigenvalue. The rigid tie: 0.14-0.50 lateral.
- How local the missing flexibility is (`locality.py`, 2 m elements, lateral): between two pile nodes
  0.5 / 1 / 2 m apart 5 % / 3 % / 0 % of a node's own value; between neighbouring piles of the group
  -1.7 % and -0.6 %; and it is 91 % of the true soil flexibility at a node. So on coarse elements the
  spring is nearly a set of local springs per depth (a narrow band per pile would do: large groups
  need no full matrix), and it carries almost the whole near-field response: in effect p-y springs
  derived from the fine continuum, the coarse mesh giving the far field and the interaction. Hence
  nonlinear soil cannot be an afterthought: the spring's law must itself be nonlinear (idea, not
  tested: the measured elastic spring as initial stiffness, the backbone from the soil model).
- Cutting the spring table down (`banded.py`; the missing flexibility kept only between nodes of one
  pile at most w nodes apart, every pile-to-pile term dropped; head, largest moment): one pile, 2 m
  elements: full 0.996 / 1.001, up to 1 m apart 0.992 / 1.003, up to 0.5 m 0.974 / 1.012, each depth
  alone 0.940 / 1.007; 1 m elements: 0.988 / 1.002, 0.985 / 1.005, 0.974 / 0.984, 1.112 / 1.030; the
  2 x 2 group (2 m): 0.997 / 1.002, 1.022 / 1.053, 1.010 / 1.058, 0.986 / 1.050. Still positive
  definite in every case. So a band of about 1 m along each pile, with no pile-to-pile terms, stays
  within about 5 %: the cost per pile does not grow with the group, and purely local springs are
  already near the 10 % target (the starting point for a nonlinear law).
- **Nonlinear soil, first test** (2026-11-25, `nonlin.py`, `nonlin2.py`; a hyperbolic soil, G = G0 / (1 +
  gamma / gamma_ref), su 30 kPa, monotonic; one pile in a 6 m box where the elastic patch spring is exact;
  loads 1 / 50 / 100 / 200 / 300 kN, the true head 0.017 / 0.94 / 2.17 / 5.65 / 10.75 mm, strain up to 14
  gamma_ref). Head (moment) over the true model: rigid tie 0.19 ... 0.09; the elastic spring 1.00, 0.88
  (0.90), 0.77 (0.82), 0.60 (0.69), 0.475 (0.60): too stiff once the soil yields, as expected. A ring
  spring (each depth's part of the table softened like a ring of the same soil between the pile and the
  radius the mesh sees, strain falling as 1 / r, its surface strain per unit force from the fine 2D
  slice, nothing fitted to the nonlinear truth): stress-driven 1.00, 1.05 (1.04), 1.15 (1.11), 1.29
  (1.135), 1.10 (0.94, its cap reached); strain-driven 1.00, 1.035 (1.03), 1.07 (1.05), 1.20 (1.13),
  1.42 (1.20). So the direction is right and moderate yielding is within 5-15 %, but both rules are too
  soft at large loads: not within the target yet. Not understood yet: whether the surface strain is
  overestimated (the mean over the first ring of elements), whether the 1 / r shape holds in 3D near the
  head, or whether the coarse elements' own softening is counted twice. Next: measure the strain shape
  on the fine patch instead of assuming it; the fallback is curves measured on the nonlinear patch.
  Cyclic loading and layers with different strengths: not started.
- **Nonlinear soil, the rule that works** (2026-11-25, third session; `nonlin3.py`, `nonlin4.py`; the same
  hyperbolic soil and model). Diagnosis first: with the true model's field of secant moduli, the fine
  soil's flexibility on the pile minus the coarse soil's (its own secant field) is the table that makes
  the coarse model exact at that load (checked: 1.000, 1.000 at every load, positive definite). Its
  diagonal over the elastic one, depth by depth, against the spring's force per length p / (su D), falls
  on one curve for all depths and loads (0.5: 1.08, 1.3: 1.19, 2.9: 1.44, 5.2: 1.99, 8.4: 3.41, 10.9:
  5.32): a p-y law. The coarse elements themselves hardly soften (softest point 0.79 G0, mean 0.94, at
  300 kN, where the fine soil reaches 0.07 G0): no double counting; the ring rules of the first test were
  too soft because their capacity was about 4.9 su D (the surface strain taken too high). The elastic
  table scaled depth by depth with the exact softening gives 1.03-1.09 (head), 1.02-1.04 (moment): the
  scaling form is good enough.
  The rule: push a rigid disc through the fine 2D slice with the real soil law (a numerical p-y curve);
  softening(p) = (the slice's secant flexibility - the coarse slice's elastic one) / (the same,
  elastic); each depth's part of the elastic patch table is scaled by it at its own spring force. It
  reproduces the exact values (2.9: 1.37, 5.2: 1.95, 8.4: 3.31, 10.9: 4.92), and the 3D coarse model
  with it gives head 1.000, 1.012, 1.033, 1.041 and moment 1.004, 1.012, 1.018, 1.011 at 50, 100, 200,
  300 kN (the elastic spring: 0.88 ... 0.47). Nothing uses the 3D nonlinear true model.
  Not done: cyclic loading (the law tested has no memory: a plastic soil model is needed in the test
  code), layers of different strength, pressure-dependent strength, a pile off the box centre, coarser
  and finer boxes, groups.
- Layers of different strength (`nonlin5.py`: su 15 / 30 / 60 kPa, the one slice curve used at each depth
  with that depth's strength): head 1.01-1.04, moment 1.00-1.02 at 50 to 300 kN (true head 17.3 mm at 300 kN,
  the top spring softened 10.7 times; the elastic spring 0.30).
- **Cyclic loading** (`nonlin6.py`): the true model's soil with memory (nested yield surfaces: parallel
  elastic - perfectly plastic parts on the same hyperbolic backbone; a fixed-matrix iteration with
  Anderson acceleration, 7-16 iterations a step); the coarse model's spring = the elastic table with, at
  each depth, a slider in series whose first loading is the slice curve and which turns by Masing's rule
  (the coarse soil kept elastic). One cycle of +-200 kN in 50 kN steps: head at the peak 5.49 against
  5.71 mm (0.96), left at zero load 1.25 against 1.34 mm, the energy lost 650 against 699 J (0.93), the
  largest difference over the whole path 3.9 % of the peak (the elastic spring: 42 %, no loop); moments
  within 3-7 %. Plot `nonlinear_results.png`; the explanation page has a section on it.
  Open: pressure-dependent and degrading soils (the curve then changes during the run: the slice
  measurement would have to be redone or parametrized; the ring of material points remains the idea for
  that), many cycles, two lateral directions at once (the slider is scalar so far), groups, other
  element sizes and pile positions, dynamics. No plan for the element is approved yet.
- The nonlinear spring on 1 m elements (`nonlin7.py`, `nonlin8.py`; the pile on a grid line). With the
  curve as first defined (the coarse slice elastic): 1.04, 1.07, 1.11, 1.11 (head) at 50 to 300 kN: too
  soft, because 1 m elements carry 80 % of the slice's flexibility and soften themselves (their softest
  point 0.36 G0), which was counted twice. Refined rule: softening(p) = (the fine slice's secant
  flexibility - the coarse slice's secant flexibility at the same force) / (the same, elastic), the coarse
  slice pushed with the same nonlinear law. Then 1 m elements: head 1.00, 1.02, 1.04, 1.05, moment 1.01
  to 1.04; 2 m elements: head 1.00, 1.005, 1.03, 1.03, moment 1.00 to 1.015 (hardly changed: there the
  coarse slice carries 31 % and softens little).
- Two pages for the user in the study folder: `embedded_beam_explained.html` (overview) and
  `embedded_beam_step_by_step.html` (one example in 18 steps, with figures of the meshes, the surface
  points, the flexibility tables, the slice and the slider; `make_figs.py`, `make_html2.py`).
- The nonlinear spring with the pile elsewhere in its element (`nonlin9.py`, the coarse grid moved; 2 m:
  a quarter element off-centre, and 0.2 m from a grid line; 1 m: the middle of an element, and a quarter
  off a grid line; 50 to 300 kN): head 0.985-1.04, moment 1.00-1.024 (the elastic spring 0.48-0.60 at
  300 kN, the rigid tie 0.12-0.34).
- **First shaking test** (`dyn.py`, elastic, the whole soil block shaken with a 3 Hz Ricker pulse, 5 %
  Rayleigh damping, Newmark; the coarse beam's density reduced by the soil's, which fills the pile's
  volume there). Peak head (relative) and peak moment over the true model: 2 m elements: rigid tie 0.94
  and 4.06, with the spring 0.875 and 0.93; 1 m elements: rigid 1.03 and 2.00, spring 0.98 and 1.00. The
  12 % of the 2 m head is the soil mesh, not the spring (`dyn_check.py`: the soil's free motion at the
  pile's place under a static body force is 0.88-0.95 of the fine mesh's with 2 m elements, 1.025-1.035
  with 1 m): the spring makes the soil's stiffness on the pile exact, the motion the soil brings to the
  pile is the coarse mesh's own. The pulse is slow for this block (quasi-static dragging): waves, faster
  motion and nonlinear shaking are not tested.
- The layered-strength and cyclic tests rerun with the refined curve (`nonlin5b.py`, `nonlin6b.py`, 2 m
  elements): see `nonlin5b.log`; the cycle: peak 5.456 against 5.713 mm (0.955), left at zero load 1.236
  against 1.340 mm, energy lost 0.921, the largest difference over the path 4.5 % of the peak (3.9 % with
  the first curve; the coarse soil is kept elastic in that test).
- **Shaking with a travelling wave** (`dyn2.py`: the block as a shear column, its sides free sideways,
  the base shaken with a 5 Hz Ricker pulse; the column's own frequency about 2.5 Hz; elastic, 5 % damping,
  Newmark; the elastic table measured with the same side conditions). Peak head, peak moment, and the rms
  difference of the head and moment histories over the true peak: 2 m elements with the spring 0.97,
  1.05, 5 %, 8 %; 1 m elements 0.99, 1.01, 2.5 %, 3 %; the rigid tie 0.92-0.96, 5.7 and 2.8, 46-54 % and
  118-230 % (it also changes the soil column's motion: the surface history is 46-56 % off). Plot
  `dyn2_5Hz.png`.
- **A group in nonlinear soil** (`nlgroup.py`, `nlgroup2.py`: four piles 2 m apart in an 8 m block, 2 m
  elements, each pile in the middle of its own element, the same load on each head, 52,464 unknowns in
  the true model). With the single-pile curve: head 0.964 / 0.935 / 0.874, moment 0.983 / 0.961 / 0.934
  at 50 / 100 / 200 kN (the elastic spring 0.89 / 0.79 / 0.63; the rigid tie 0.21 / 0.18 / 0.14): too
  stiff, the soil between the piles being strained by all of them. With the curve measured for the group
  (all four discs pushed together through the fine and the coarse flat slices; 20-25 % softer): head
  0.990 / 0.977 / 0.934, moment 1.010 / 0.999 / 0.979. Open: piles of a group carrying different loads
  (the group curve assumes equal loads), larger groups.
- **The pile of solid elements as the true model** (asked by the user, 2026-11-25; `solid_dyn.py`,
  `solid_dyn2.py`): concrete bricks sharing their nodes with the soil, the beam models given the mesh's
  section (a 16-sided polygon: 0.95 of the circle's inertia). Static, 100 kN: head 1.6584 / 1.6848 /
  1.6899 mm with 32 / 64 / 96 layers of solids (200,736 unknowns at 96); the beam tied to the hole 1.6669
  (0.986 of the 96-layer solid), moment 49.63 against 50.08 kN m. The travelling-wave test against the
  64-layer solid pile (139,968 unknowns, 9 minutes): the tied beam: peak head 0.998, peak moment 0.990,
  histories within 0.2 % and 1.6 %; coarse 2 m with the spring 0.970, 1.044 (5 %, 8 %); 1 m 0.986, 1.001
  (3 %, 4 %); the rigid tie 0.92-0.96 and 5.6 / 2.8. Moments compared at the beam models' 16 depths (0 to
  7.5 m): the pile is clamped at its base in this test, and the solid pile's moment reaches 91 kN m just
  above the base against 70 at 7.5 m (a beam model should report the base node's moment too).
- **Nonlinear soil under shaking, the coarse model explicit** (2026-11-26, gg node; `nldyn_truth.py`,
  `nldyn_coarse.py`, plots `nldyn_4.png`, `nldyn_4_m20.png`). Shear column, base Ricker 5 Hz with peak
  4 m/s2; the soil with memory (nested surfaces, su 30 kPa) in the fine and the coarse elements. True
  model: the tied beam in the fine mesh, Newmark dt 2.5 ms, a fixed-matrix iteration with Anderson (3.5
  iterations a step, 33,120 unknowns, 4.5 minutes); peak head 14.6 mm, peak moment 197 kN m (about a third
  below four times the elastic test's). Coarse: central differences, lumped masses, dt 25 microseconds
  (48,000 steps; the beam's own limit 77), the elastic table with a slider in series at each depth, now a
  chain of spring-and-friction parts fitted to the slice curve (series Iwan: any number of reversals; the
  spring forces by Newton on 96 values, 1.8 iterations a step); stiffness-proportional damping on the
  soil elements only. Peak head, peak moment, rms of the head and moment histories: 1 m elements 0.987,
  1.000, 0.6 %, 1.4 % (the elastic spring 0.982, 1.021, 0.7 %, 4.5 %); 2 m: 0.965, 1.088, 1.9 %, 4.8 %
  (0.965, 1.112, 2.0 %, 6.6 %). The soil drags the pile here and the yielding is mostly in the soil mass,
  so the slider changes little. With a 20 t mass on the pile head (inertial loading from above): 1 m
  1.013, 0.999, 1.1 %, 4.1 % (elastic spring 0.957, 1.018, 1.9 %, 5.0 %); 2 m 0.956, 1.078, 1.8 %, 5.4 %
  (0.904, 1.104, 3.5 %, 7.0 %). Stable throughout at the beam's step.
  Materials tested so far: the hyperbolic law and the nested-surface plasticity of the same backbone
  (pressure-independent, PIMY-like), in the test scripts' own code, not FemoraX's. Pressure-dependent
  strength (a curve per depth) and degrading soils (the curve changing during the run) are open.
- **A first plan for the element was proposed and not approved** (2026-11-26): the user's models have
  irregular all-brick meshes, piles with free tips (as the Hercules example), irregular pile layouts,
  layers sloping through a group and piles of different lengths, so a first version limited to regular
  meshes and a tile generator for the fine mesh is too narrow. Three tests of the general route (elastic):
  (1) `freetip.py`: a 5 m pile with a free tip in an 8 m deep block (the tip section carries the hole's
  base nodes; soil fills the hole below): 2 m elements with a 3 x 3 patch: head 0.996, moment 1.001, tip
  movement 1.016, axial settlement 0.991 (rigid tie 0.27, 0.63, the tip's sign wrong, 0.34); 1 m: 0.988,
  1.003, 0.992, 0.992; the pile's own element as patch 0.87, 1.00, 0.735, 0.914. No tip points needed:
  the end bearing is in the measured table. (2) `stair.py`: the fine mesh as plain small bricks (a tensor
  grid fine near the pile), every node within R + hf / 2 above the tip tied to the pile's section,
  against the fitted mesh: hf = R/2: 0.983 / 0.990 / 0.986 (head, moment, settlement); R/3: 1.016 /
  1.010 / 1.017; R/4: 0.987 / 0.991 / 0.987; R/6: 1.002 / 1.000 / 1.000 (nodes within R only: 1.05-1.11,
  too soft). (3) `stairN.py`: three piles at (0.6, 0.9), (-1.3, 0.4), (0.2, -1.5), 5 / 3 / 6.5 m, free
  tips, in a 12 m block with 2 m elements, true model and patch (8 m) of small bricks (10 cm): the group
  table: heads 0.995-1.000, moments 1.001-1.003, settlements 0.995-0.996 (rigid tie 0.36-0.41,
  0.45-0.90, 0.24-0.29); without pile-to-pile terms 1.00-1.03, 1.02-1.04, 1.00-1.015; no negative
  eigenvalue. So the general route is: refine the model's own elements near the piles and tie the fine
  nodes in each pile's circle (plus half a fine element). Still to test: distorted coarse elements (needs
  a general host search in the test code), sloping layers, inclined piles, these with nonlinear soil.
  The plan is to be rewritten around this route.
- **The combined test, stage A** (asked by the user, 2026-11-26; `final.py`, `final_3.py`; elastic, static):
  a 16 m x 8 m deep block; nine piles 0.6 m wide in an irregular 3 x 3 layout (about 2 m apart), lengths 3
  to 6.5 m, free tips; coarse bricks of 2 m distorted by a smooth mapping (up to 0.25 m sideways);
  layers of 10 / 30 / 80 MPa with wavy boundaries (up to 0.3 m); the fine meshes plain small bricks
  (15 cm near the piles) mapped the same way, nodes within R + hf / 2 tied; the coarse surface points
  found by a search of their brick. True model 228,222 unknowns (13 minutes). The group definitions:
  (3) every pile measured alone in its own 6 m patch, the other piles absent (nine patches of about
  14,000 unknowns, 39 s in all, no negative eigenvalue): sideways heads 1.018-1.056, settlements
  0.972-1.046 of the true model, pile by pile (the rigid tie: 0.17-0.29 and 0.29-0.56). Definitions (1)
  all nine together with the full table and (2) without pile-to-pile terms: see `final_A.log` (the 12 m
  patch was still computing when this was written). Stage B (the same model with yielding soil and
  shaking) is not started.
- **Decisions with the user (2026-11-26) for the element's plan:** (1) grouping is the user's, through
  Femora's interfaces: one interface names the pile beam elements and the soil bricks that may be
  involved, and all piles of one interface are considered together; a pile in an interface of its own is
  alone. Proposed additions on FemoraX's side (not yet confirmed one by one): a warning when piles of
  different interfaces are closer than the distance at which they affect each other; inside an interface
  no joint patch for all piles but a neighbour share that fades with distance (to be measured with two
  discs in a slice; the elastic table per pile alone, as the combined test supports). (2) FemoraX, not
  Femora, generates the surface points and does all the setup (patches, the fine mesh of small bricks,
  the tables, the softening curves): this replaces the earlier decision that Femora generates the
  points. Femora writes only the interface (beam elements, candidate bricks, radius).
- The combined test, stage A, complete (`final_A.log`; worst pile / mean of the nine, ratio to the true
  model: sideways head, largest moment, settlement): the rigid tie 0.170 / 0.235, 0.321 / 0.618, 0.292 /
  0.439; (1) all nine measured together in a 12 m patch (201,342 unknowns, 861 s; a 582 x 582 table, no
  negative eigenvalue) 1.003 / 1.001, 0.997 / 0.999, 0.996 / 0.997; (2) the same without pile-to-pile
  terms 1.042 / 1.019, 0.975 / 0.995, 0.973 / 0.998; (3) each pile alone in its own 6 m patch (36 s for
  the nine) 1.056 / 1.034, 0.981 / 0.998, 1.046 / 1.012. So for elastic soil each pile's table can be
  measured alone. Next: stage B (yielding soil, shaking) and the two-disc neighbour test, then the plan
  rewritten (any brick mesh and layout, free tips, small-brick fine mesh, per-pile tables, grouping by
  Femora's interfaces, points and setup in FemoraX).
- Pictures of the later tests' models (`make_figs2.py`: `fig_combined_model.png`, `fig_other_models.png`,
  in the step-by-step page). Seen while drawing them: in the combined test the mapping's distortion is
  strongest away from the centre lines: at the four corner piles the bricks are shifted about 20 cm and
  the layer boundaries 10-18 cm, at the five piles near the middle lines less than 5 cm. So the combined
  test has distorted bricks and layers changing across the group only mildly; to rerun with a mapping
  that is strong at every pile before the claim "distorted bricks" is relied on.
- **The neighbour test** (2026-11-26, `neighbour.py`: two discs in a 14 m x 10 m flat slice of small
  elements (5 cm), the hyperbolic soil, pushed together; the movement for the same force on a disc, pair
  over single, at p / (su D) = 0.5, 2, 4, 6, 8; the elastic interaction is the first value): in line with
  the push (front and rear disc equal with this law): 1.5 D: 1.68, 1.77, 2.02, 2.65, 3.95; 2 D: 1.60,
  1.66, 1.82, 2.23, 3.18; 3 D: 1.47, 1.50, 1.58, 1.73, 2.15; 4 D: 1.37, 1.39, 1.42, 1.48, 1.63; 6 D: 1.23,
  1.24, 1.25, 1.25, 1.28; 8 D: 1.13, 1.14, 1.14, 1.14, 1.15. Side by side: 1.5 D: 1.52 falling to 1.48;
  2 D: 1.42 to 1.27; 3 D: 1.28 to 1.12; 4 D: 1.19 to 1.05; 6 D: 1.06 to 0.99; 8 D: 0.97 to 0.95. So the
  extra softening from yielding (beyond the elastic interaction, which the coarse mesh carries) exists
  only for neighbours in line with the push: +22 % / +140 % at 1.5 D (p / (su D) = 4 / 8), +15 % / +100 %
  at 2 D, +8 % / +47 % at 3 D, +4 % / +19 % at 4 D, +2 % / +4 % at 6 D, +1 % / +2 % at 8 D; none (slightly
  negative) side by side. A plane-strain slice overstates interaction and its range; the law is the same
  in push and pull, so no front / shadow difference. Suggested distance for grouping and for the warning:
  about 4 to 6 pile widths.
- **The combined test with strong distortion and yielding soil** (2026-11-26, `final_B.py`, `final_B2.py`,
  logs `final_B_full.log`, `final_B2.log`): the nine-pile model with the coarse bricks shifted 6-31 cm
  sideways and the layer boundaries up to 28 cm at the piles; the fine mesh an exact refinement of the
  coarse bricks (the mapping trilinear inside each brick); nested-surface soil, G0 from E 10 / 30 / 80
  MPa, su 15 / 30 / 60 kPa; true model 228,081 unknowns (14 minutes to factorize; each push 10-35
  fixed-matrix iterations, 14-48 s). Coarse: each pile's table alone (nine 6 m patches and their slice
  curves, 65 s), series slider chains per depth with that depth's strength. Worst pile / mean, ratio to
  the true model. Elastic: head 1.055 / 1.041, moment 1.034 / 1.004, settlement 1.039 / 1.014 (the rigid
  tie: head 0.151 / 0.207). Yielding, 25 / 50 / 100 kN on each head (true heads up to 18 mm): the elastic
  spring: head 0.942, 0.835, 0.588 (worst); the slider with the single-pile curve: head 1.053 / 1.026,
  1.043 / 1.006, 0.864 / 0.936, moment 0.980, 0.965, 0.897 (worst); with each pile's curve multiplied by
  the neighbour test's extra softening, rho(spacing, x) ^ cos^2(angle to the push) over its neighbours:
  head 1.060 / 1.034, 1.059 / 1.025, 0.917 / 0.990 (piles 0.92-1.07), moment 1.026, 1.027, 0.900 (worst).
  Found on the way: the two flat slices behind a softening curve must have the same size (the coarse one
  was 8 m against the fine one's 6 m: 5-16 % too soft). Not done: this model under shaking (the true
  model's cost in the test code: every residual takes about 5 s).
- **The plan for the pile-soil interface is approved** (2026-11-26, "all approve": Eigen in the setup
  code, PDMY around piles refused in the first version, straight bonded piles first): docs/design.md,
  "Embedded piles"; CLAUDE.md records the Eigen exception. Next: step 0 (a run-time form without a solve
  per pile and step; the band with yielding soil and shaking), in the Python tests.
- Step 0 of the pile-soil interface's plan done (2026-11-26, Python): the table as the banded Cholesky
  factor of each pile's stiffness (2 nodes), and the run-time form with the sliders' stretches as the
  only unknowns (docs/design.md, "Embedded piles", "Step 0 done"). Next: step 1 in FemoraX (surface
  points and the search of their brick for any hexahedron; host code, with unit tests).
- Step 1 of the pile-soil interface done (2026-11-26, gg node): `src/compile/pile_interface.{hpp,cpp}`,
  `tests/unit/test_pile_interface.cpp` (7 tests). Check: vista-cpu-debug build, the new tests, the
  LinearConstraints tests and physics_purity. Next: step 2 (each pile node's shadow as weighted sums of
  soil DOFs, through the constraint machinery: hat weights along the pile, the mean displacement and the
  mean rotation over the surface).
- Step 2 of the pile-soil interface done (2026-11-26, gg node): `pile_shadows` (the local dual mean; the
  Python study's combined small case gives the same numbers with it: `final.py` with DUAL=1,
  `final_B_small_dual.log`). 10 PileInterface tests. Check: vista-cpu-debug, the new tests,
  LinearConstraints, physics_purity. Not yet wired into the DOF numbering (the shadows become virtual
  nodes with slots when the kernels arrive, step 8). Next: step 3 (patches and their refinement into
  small bricks), step 4 (Eigen in the compile target, the two flexibilities, the banded Cholesky table).
- Step 3, first part, of the pile-soil interface done (2026-11-26, gg node): `src/compile/pile_patch.{hpp,cpp}`
  (`patch_bricks`, `brick_sheets`), `tests/unit/test_pile_patch.cpp` (4 tests). Check: vista-cpu-debug,
  the PilePatch and PileInterface tests, physics_purity. Next (step 3, second part): the cuts of each
  sheet (fine near the piles across them, coarse along them and away), the small bricks with merged
  nodes, which small nodes are tied to which pile (the circle plus half a small brick, above the tip),
  and which lie on the faces where the patch was cut from the mesh (fixed) as against the mesh's own
  boundary (free, as the ground surface).
- Step 3, second part, done (2026-11-26, gg node): `refine_patch` (`src/compile/pile_patch.{hpp,cpp}`), 6
  PilePatch tests. Check: vista-cpu-debug, the PilePatch / PileInterface / LinearConstraints tests,
  physics_purity. Next (step 3, last part): `patch_cuts` (per sheet: small bricks of R/3 to R/2 where a
  pile crosses the layer, growing away from it; along the pile the beam's node spacing) and
  `pile_tied_nodes` (small nodes within R + half a small brick of the axis, between head and tip); then
  step 4 (Eigen in the compile target, the small bricks' stiffness from the stdBrick physics, the two
  flexibilities, the banded Cholesky table, against the study's stored numbers).
- Step 3 of the pile-soil interface done (2026-11-26, gg node): `patch_cuts`, `pile_tied_nodes`; 7
  PilePatch tests. Check: vista-cpu-debug, the PilePatch / PileInterface / LinearConstraints tests,
  physics_purity. Next: step 4: Eigen for the compile target (CMake; the exception is in CLAUDE.md), the
  small bricks' and the patch's own bricks' stiffness from the stdBrick physics (ElasticIsotropic per
  parent), the fine flexibility on the pile (tied nodes eliminated onto the pile's section DOFs, held
  nodes fixed) and the coarse one through the shadows, their difference, its inverse, the banded
  Cholesky factor; compared with the study's stored numbers (`patch3d.py`, `final_B3.py`). First question
  there: h_along against cubes of h_near.
- Step 4, first part, done (2026-11-26, gg node): `src/compile/pile_table.{hpp,cpp}` (the fine and the
  coarse flexibility; Eigen private to the compile library), `tests/unit/test_pile_table.cpp`. Next in
  step 4: (a) the table: dF = fine - coarse, K = dF^-1 per pile, its Cholesky factor cut to a band of 2
  nodes; (b) the proof test "exact when the patch is the model": a coarse model (beam + table + coarse
  bricks, assembled in the test with Eigen) against the fine model (beam tied to the small bricks), heads
  and moments equal to rounding with the whole table; (c) the study's numbers through the C++ (export one
  of the study's meshes to a text file, or rebuild `patch3d.py`'s case); (d) h_along against cubes;
  (e) SSPbrick as the coarse element; (f) pile nodes above the ground.
- Step 4, second part, done (2026-11-26, gg node): `pile_spring_table` and its proof test. The node's full
  `scripts/check.sh` passed on ffe1d21 (vista-cpu-debug 363, release 366, ubsan 360; log
  `/work/08189/amnp95/femorax_logs/check_20261126_gg_piles.log`); no GPU check owed (host setup code
  only). Left in step 4: the study's numbers through the C++, h_along against cubes, SSPbrick as the
  coarse element, pile nodes above the ground, the patch cut from a larger mesh with one ring (within
  1 % in the study). Then step 5 (the slice curves with FemoraX's PIMY).
- OPEN, first thing next session (2026-11-26): the fine flexibility jumps with the small-brick size (head
  sideways +-5 %, rocking up to 30 %: docs/design.md, "Small-brick sizes"): the tied set (nodes within
  R + half a brick) depends on where the cuts fall. Fix in `patch_cuts` / `pile_tied_nodes`: cuts placed
  symmetrically about the pile's axis and on its tip plane (as the study's `lines()` did), a tied set
  of the pile's area; then rerun `PileTable.DISABLED_SmallBrickSizes` (release build, 7 s) and compare
  one of the study's cases through the C++.
- The cuts are now placed on the pile's axis, radius and tip (2026-11-26, `patch_cuts`); the size table is
  in docs/design.md ("The cuts placed on the pile"). The earlier OPEN item is half closed: the jumps are
  gone, but the fine flexibility converges only first order with the brick size, from above with "nodes
  within R" and from below with "a quarter brick more"; their mean is within 1.5 % at every size
  (head sideways). NEXT: decide the rule with a solid-pile FemoraX model as the judge (head sideways,
  rocking, axial), then the study's case through the C++. Measurement: `PileTable.DISABLED_SmallBrickSizes`
  (release build, 110 s).
- Decided with the user (2026-11-26): the default for "which small nodes are inside the pile" is the mean
  of two rules (`PileTieRule::Mean`), the other rules kept as options for later comparisons. Done in
  `pile_fine_flexibility(refinement, E, nu, pile_nodes, radius, small_brick, rule)`. NEXT: the solid-pile
  judge (a FemoraX model: pile of stdBricks sharing nodes with the soil, against beam + table on the
  coarse mesh, in a test with Eigen or through run_model once the kernels exist), then step 5. The two
  PileTable tests take 36 s in a debug build (ten fine condensations): shorten if the check gets slow.
- The solid-pile judge is done (2026-11-26): the default tie rule (the mean) is within 2.5 % (head), 0.4 %
  (rotation), 4 % (settlement) of a solid pile on a fitted mesh at every small-brick size; table in
  docs/design.md ("The judge"). NEXT: what is left of step 4 (a patch cut from a larger mesh with one
  ring; pile nodes above the ground; SSPbrick as the coarse element; the study's case through the C++),
  then step 5 (the slice curves with FemoraX's PIMY).
- The patch-against-model test is in (2026-11-26): one ring within 0.3 % (head), 2.2 % (settlement) of the
  whole model refined. Left in step 4: pile nodes above the ground (a free length: the table over the
  embedded nodes only), SSPbrick as the coarse element, one of the study's cases through the C++. Then
  step 5.
- Free lengths above the ground done (2026-11-26): `PileSpringTable::active`, `pile_embedded_segments`.
  Left in step 4: SSPbrick as the coarse element (the coarse flexibility must use the model's own
  element: pass the element type, use SSPbrick's stiffness), one of the study's cases through the C++
  (optional: the patch-against-model and judge tests already reproduce its findings). Then step 5: the
  slice curves with FemoraX's PressureIndependMultiYield.
- Step 4 done (2026-11-26): SSPbrick as the model's element in the coarse flexibility (`PileSoilElement`).
  NEXT: step 5, the slice curves with FemoraX's PressureIndependMultiYield (the Python: `nonlin8.py`,
  `nonlin9.py`, `neighbour.py` in the study folder): two flat slices of the same size (fine and coarse)
  with the real soil law, the softening curve against p / (su D), the chain fitted to it.
- The node's second full check passed (2026-11-26, on 8e53da5: vista-cpu-debug 366, release 369, ubsan 363; log /work/08189/amnp95/femorax_logs/check_20261126_gg_piles2.log).
- `patch_cuts` refines along the pile only at a head or tip inside a layer (2026-11-26); the solid-pile
  judge rerun: the default rule within 1.5 % (head), 1.2 % (rotation), 2.8 % (settlement). Note: compare
  pile responses (beam included), never the soil-alone flexibility terms across different layouts along
  the pile (docs/design.md). No full check after this commit (the node's ran on 8e53da5). NEXT: step 5;
  notes for it: FemoraX's PIMY starts in stage 1 from `initial_state`; host elements take state as
  `PointArray{base, 1, NSTATE}`; a slab one brick thick with the displacement along the pile fixed is
  the slice; fully integrated bricks may lock at the limit load with the J2 flow (try SSPbrick for the
  fine slice, compare the limit with Randolph & Houlsby's 9.1 to 11.9 su D).
- Step 5, first part (2026-11-26, the end of the gg node): `src/compile/pile_slice.{hpp,cpp}`
  (`pile_slab_push`), `tests/unit/test_pile_slice.cpp` (23 s in a debug build). It runs and softens, but
  its force passes the theoretical limit (17.9 su D at 30 mm against about 13.8): OPEN, see
  docs/design.md "Step 5, first part" (locking of stdBrick under plastic flow: try SSPbrick; Newton's
  convergence near the limit; then the coarse slice and the softening curve). No full check after this
  commit (new host setup code and a test; debug build, the test and physics_purity only).
- The slice with SSPbrick gives the same curve as with stdBrick (2026-11-26): the too-high force is NOT
  locking. FIRST THING NEXT SESSION: find why the slice passes 13.8 su D (docs/design.md, "The limit
  load by element": a uniform fine slab; the staircase section; one element in simple shear against the
  cohesion; the held sides). Measurement: `PileSlice.DISABLED_TheLimitLoadByElement` (release, 45 s).
- A third measurement was added but did NOT finish in 7 minutes (2026-11-26, the node's end): `PileSlice.DISABLED_AUniformFineSlab` (growth 0.5 / 0.15 / 0: small bricks everywhere; run it detached with a log, release build, give it 20 minutes or use a 3 x 3 m slab). It is the first check of why the slice passes 13.8 su D.
- Step 5 done as far as the curve (2026-11-26): `pile_slab_load`, `pile_section_mean`, `pile_softening`;
  the slice solver cuts failed steps; the soil law's strength checked on one brick. The slice's limit
  load: mostly the small bricks' size (R / 3: 18.8, R / 6: 17.1, R / 12: 16.3 su D at 30 mm, theory 13.8),
  about 14 % unexplained; the curve is within 7 % up to 10 su D (docs/design.md, "Step 5, the rest").
  NEXT: step 6 (the neighbour factor from two sections in a slice; the warning), step 7 (the chain of
  spring-and-friction parts fitted to the softening curve, physics). Logs: pile_slice_*_20261126.log.
- Step 6 done as far as the table (2026-11-26): `merge_patch_cuts`, `pile_neighbour_table`,
  `pile_neighbour_factor`; the table for the test clay is in docs/design.md. NEXT: step 7, the chain of
  spring-and-friction parts fitted to a softening curve and the run-time form of step 0 (physics:
  `src/physics`, framework-free: the banded factor products and the Newton on the sliders' stretches),
  with tests against the Python study's run-time numbers (`nldyn_coarse2.py`, `final_B5.py`).
- Step 7, first part (2026-11-26): `src/physics/interfaces/slider_chain.hpp` (new physics folder) and
  `pile_slider_chain` (the fit). NEXT: the pile's run-time form as physics (per pile: forces
  lambda = K_b (gap - E g), Newton on g with (I + C S) dg = -F, S = E^T K_b E; compile-time sizes: a
  bucket of pile nodes, the band of 2 nodes; decide dense or banded solve), a test against a dense host
  reference with yielding and reversals; then step 8 (registry, kernels: needs a plan for how a pile
  (many beam nodes and shadows) becomes a batch entry: propose to the user first, it is an
  architectural change of the kernels).
- Step 7 done (2026-11-26): `src/physics/interfaces/pile_spring.hpp` (`PileSpring<NN>`), `tests/unit/
  test_pile_spring.cpp`. NEXT, in this order: (1) the slice's limit load (open, step 5); (2) the tangent
  operator of PileSpring; (3) the host function filling its Params; (4) THE PLAN FOR STEP 8, to propose
  to the user before any kernel code: a pile is not an element of a batch today (variable node count,
  its shadows are constraint slots: the shadows' 6 values as slots of the constraint machinery, the
  spring as a batch of PileSpring<NN> "elements" whose DOFs are n pile nodes x 6 + n shadows x 6); how
  gather / scatter, state commit, the stable step (no mass, no stiffness added to the step: check) and
  the operator fit the existing kernels; the H200 check.
- The whole chain with yielding soil judged on the host (2026-11-26): the sliders keep the head within
  1 % to half the load and 6.3 % at 150 kN, moments within 4 % (docs/design.md). `pile_tie`,
  `PileSoilBlock` added. The plan for step 8 (kernels) is to be proposed to the user next.
- Step 8's plan approved by the user (2026-11-26; docs/design.md, "Step 8, the plan"); the full check
  passed on 8442a12 (374 / 377 / 371). NEXT: 8a, the element wrapper `PileSpringElement<NN>`.
- Step 8a done (2026-11-26): `src/physics/elements/pile_spring_element.hpp`, `MaterialKind::None`. NEXT:
  8b: `io::PileInterface` in memory; `compile/pile_setup` (pile nodes from the beam elements' chain,
  steps 1 to 7 per pile, refusals); virtual shadow nodes (6 DOFs) appended to the numbering with their
  rows (a generator beside the embedded node's in `dof_numbering.cpp`); then 8c (a `NoMaterial` entry
  of kind None and `PileSpringEntry<16|32|64>` in the registry, one parameter set a pile; the batch's
  connectivity [pile nodes, shadows, padding]). Watch: kernels' stack use for NN = 64 (HALF = 384
  doubles per local array; the Newton's band matrix 128 x 11) on the H200; Params 68 KB a pile at
  NN = 64 (the chains could share thresholds).
- The full check on 9a3bb0b FAILED in the release build (2026-11-26): -Werror=maybe-uninitialized in
  `pile_spring_element.hpp` (`operator_apply`'s work arrays, seen only at -O3); fixed by initializing
  them, the check run again (see the next entry). Lesson: a new physics header gets a release build
  before its commit, not only the debug one.
  Design for 8b: the setup as a transformation of `io::Model` before `number_dofs`: append the virtual
  shadow nodes (6 DOFs) to the nodes, add in-memory weighted constraints (a new `io::Model` field: node,
  dof, terms; their `LinearConstraint` rows with exact = false in `dof_numbering.cpp`), add one
  PileSpring element a pile with its Params held by the compile step.
- The full check passed on 2194a64 (2026-11-26: vista-cpu-debug 375, release 378, ubsan 372; log check_20261126_gg_piles5.log).
- Step 8b, first part (2026-11-26): `io::WeightedDof` / `Model::weighted_dofs` and their rows in
  `dof_numbering.cpp`. NEXT: `compile/pile_setup.{hpp,cpp}` (`io::PileInterface` in memory: pile beam
  element tags in order or as a set to be chained, radius, options; per pile: nodes, surface points,
  shadows -> virtual nodes + weighted DOFs; patch, table (soil E, nu from the bricks' materials:
  ElasticIsotropic, or PIMY's G and K), slices and chains for PIMY, neighbour factors; refusals), then
  8c. Places that test `embedded_nodes.empty()` for refusals (LTS, recorders) need `weighted_dofs` too.
- The full check passed on f792ec9 (2026-11-26: vista-cpu-debug 376, release 379, ubsan 373; log check_20261126_gg_piles6.log). No GPU check owed yet: nothing of the interface runs in a kernel (the element is not registered); the H200 check comes with 8c to 8f.
- Step 8b, second part (2026-11-26): `io::PileInterface`, `compile/pile_setup.{hpp,cpp}`
  (`add_pile_shadows`), `tests/unit/test_pile_setup.cpp`. NEXT: in pile_setup, per pile: the patch (one
  ring), its refinement, the table (E, nu from the bricks' materials: ElasticIsotropic; PIMY: E and nu
  from its G and K), the chains from slices for PIMY bricks (refuse PDMY), the neighbour factor over
  the interface's piles; then the spring element (a new element type in memory, with its Params held
  per pile) and 8c.
- Step 8b done, 8c first part (2026-11-27, gg node): the spring element in the registry and the setup
  `add_pile_springs`; a static push through `run_model` equals the host's answer to 6e-14
  (`tests/unit/test_pile_run.cpp`). NEXT: 8d (an explicit run: the stable step with the spring, against
  a host recurrence or a long-time static limit), the sliders in the setup, 8e, then 8f on a gh node.
- The full check passed on f9aea0d (2026-11-27: vista-cpu-debug 379, release 382, ubsan 376).
- Sliders in the setup (2026-11-27): PIMY soil around a pile gets fitted chains; a yielding push through
  run_model gives 4.02 mm at 150 kN (the fine host model 3.93). The sliders now follow the soil's
  material stage (off while elastic). OPEN: the neighbour factor is not applied yet; friction angle refused.
- Step 8e (2026-11-27): Newmark with Newton follows CentralDifference for the pile, elastic and yielding
  clay (time-discretization level). NEXT: 8f, the H200 run of every PileRun / PileSpring test on a gh node
  (with FEMORAX_MODULES for gcc 13.2 + cuda 12.6, see CLAUDE.md); then step 9, the schema text (ask the user).
- The full check passed on the sliders-follow-the-stage commit (2026-11-27: vista-cpu-debug 382, release 385, ubsan 379). This node's work still owes its H200 run (8f).
- Where the embedded pile stands (end of the 2026-11-27 gg session), next in order:
  1. 8f on a gh node: build vista-cuda-hopper90 (FEMORAX_MODULES with gcc 13.2 / cuda 12.6), run
     PileRun.* and PileSpring.*, watch for nvcc warning 20013 in pile_spring*.hpp, no_material.hpp.
  2. Size classes 32 and 64 pile nodes (today more than 16 nodes is refused): PileSpringEntry<NN>
     picked by the group (an `accepts` hook as the beams' point counts), io's node count per class.
  3. The neighbour factor in the setup (all piles of an interface; per lateral axis, the in-line
     neighbours; pile_neighbour_table costs ~2 min per soil in release: compute once per soil).
  3b. The node-spacing study (docs/design.md, "The pile's node spacing"): Delta / D 0.5-3, h / D 1-4,
     two stiffness contrasts, elastic and yielding clay, against fine models; then a warning in the
     setup. Also a force-beam pile with the spring (only displacement beams tested so far).
  4. Step 9: the schema text for the interface (ask the user with the exact text), reader, fixtures.
  5. Step 10: system tests against fine FemoraX models (solid piles), groups, layers, shaking.
- End of the 2026-11-27 gg session (second node):
  * Committed: the node-spacing study, elastic part (docs/design.md, "The node-spacing study"): a
    spacing of 2 h or more is refused by the setup, the active length sets the spacing (Delta <= L_a / 4),
    bricks of 4 D cost 3-5 % in the head. Not yet: the yielding part, the warning in the setup.
  * The size classes 32 and 64: committed on 2026-11-27 after the full check (debug 383, release 386,
    ubsan 380); the patch in the logs is no longer needed.
  * The "15 minutes for a 3 m pile of 20 segments" was most likely the same self-calling node_count
    (it ran with that edit): time it again after applying the patch. Small bricks longer than a segment
    do break the tie (no small node in a segment): that part is real.
- 2026-11-27, 6-hour gg session: committed the size classes 32/64 (full check passed), the neighbour factor and
  the warnings in the setup, the reuse of translated patch problems, the yielding node-spacing study, a benchmark
  with 100 piles. STEP 9 NEEDS THE USER: the proposed schema 1.12 text is in docs/design.md ("Step 9, the schema
  text: a proposal"); ask for approval before touching schema/.
- The full check passed on b393ba1 (the parallel setup; 2026-11-27: debug 389, release 392, ubsan 386).
- Session summary, 2026-11-27 (6-hour gg node; CPU only). Committed, every step with its check:
  * size classes 32 / 64 (piles up to 64 nodes), every class through the solver;
  * the neighbour factor and the warnings in the setup (interfaces closer than 6 D, node spacing
    outside the rule, bricks narrower than the pile); soil looked up outside the sections' tag space;
  * reuse of translated patch problems, the setup in parallel threads, the brick adjacency built once
    (100 piles: setup 4.7 s -> 1.5 s), the neighbour table in threads (2 min -> 29 s);
  * run_model sets up pile interfaces itself (the reader's hook for schema 1.12);
  * studies (docs/design.md, "Embedded piles"): node spacing with yielding clay; one load cycle; two
    piles in line (static); layers; shaking through run_model against fine FemoraX models (one pile,
    a pair, bigger box, distorted bricks, bricks smaller than the pile); a push at 45 degrees;
    benchmark explicit_force_pile_springs (100 piles; +61 % on 144 threads, a later candidate).
  * deviation entry and support-table row.
- Waiting for the user (not started): (1) schema 1.12 text (docs/design.md, "Step 9 ... a proposal");
  (2) the slider answering the resultant force (the 45-degree study: 4-10 % stiff); (3) groups under
  shaking: mostly the piles' position near the box's fixed walls (a single pile 2.5 m from a wall is
  already 6-20 % high), the second pile adds ~5 %; tables measured together would not remove the larger part; (4) GPU check (gh node).
- The final full check of the session passed on b06aba8 (2026-11-27: vista-cpu-debug 390, release 393, ubsan 387).
- 2026-11-27, later: schema 1.12 (pile interfaces) and the slider in the lateral plane are committed (both approved by the
  user); full checks passed (the plane slider: debug 391, release 394, ubsan 388). The user decided: bonded first, slip and
  gap later. Also done: OpenSees' embedded beam interface (Femora's) compared on the shaking model (tests/reference/
  embedded_beam_interface/, docs/design.md); a FemoraX mortar tie as a test case. Next: the GPU check (gh node), an
  independent fine reference (OpenSees with 0.25 m bricks), a longer pile in layered soil with distant boundaries.
- 2026-11-27, end of the night: a longer pile (6 m, 10 D) in an 11 x 11 x 10 m box under shaking
  (`PileShake.DISABLED_ALongerPileFarFromTheWalls`): the spring 7-13 % high in head and moment, the rigid tie 4 % / 39 %
  (elastic) and 3 % / -7 % (yielding), the spring model's soil 2.5 m away 4-6 % above the fine model's (the rigid tie's
  within 1 %). The open question for the next session (docs/design.md, the paragraph before "Known weak spots"): why the
  spring restrains the soil less than the real pile under kinematic loading; away from the resonance it is the same (4 Hz: 9-15 %); the soil mass left in the coarse bricks where the pile
  stands is a third to a half of it (`DISABLED_ALongerPileWithItsNetDensity`: elastic 1.044 / 1.033, yielding 1.075 /
  1.103); next the table's band on a long pile, then propose the net mass as a setup option. OpenSees on 0.25 m bricks: UmfPack fails (its 32-bit limit), so no fine OpenSees reference.
  The pile springs on many threads (+61 % on 144): a perf profile of the benchmark mixed in the other benchmarks' setup;
  profile the run itself next time.
- 2026-11-27, last: 20 m and 30 m piles (`PileShake.DISABLED_A20mPile`, `DISABLED_A30mPile`): the same excess as the 6 m pile
  (spring 1.07 / 1.11-1.13 in head / moment elastic, 1.10 / 1.11 yielding); it does not grow with the length.
- 2026-11-27, night 2 (gg node): the profile suite (`tests/unit/test_pile_profiles.cpp`, docs/design.md "The connections
  along the pile"): the spring is the one connection that follows the fine model's displacement, moment and shear profiles
  (within 3 %, no zig-zag); the ties (shadow, OpenSees' mortar, rigid) zig-zag with two pile nodes a brick, the point-by-point
  bond locks, an interface material fits one mesh only. Fixed in the setup: the tip section on distorted bricks, the
  floor for a missing flexibility that is not positive. Open, to propose to the user: the run-time band (one brick, or the
  whole table when floored). Not yet: shaking profiles, yielding soil profiles, the H200.
- 2026-11-27, night 3 (gg node; all six items approved by the user): per-pile band (2-8, about one brick), the floor 0.3
  with a band of at least 4, the soil mass in the pile's volume taken off the bricks, the spring's tighter omega^2 bound,
  the ring check against Baguelin's closed form, envelope profiles under shaking and static yielding profiles. Report:
  https://claude.ai/artifact/Mh789R91Fi4kn6JWeVqrZh (profiles of the connections: https://claude.ai/artifact/MMZTik4oQg7orjNisLvd96).
  Open: the long piles' 4-8 % excess under shaking (soil mass a third to a half; the inclusion effect rejected), the
  near-surface wedge for yielding (to measure with 3D slices with a free top), the H200 check of the spring's changes.
- 2026-11-27, night 4 (gg node; the user asked: sand, Femora's examples, meshes that change along the pile). Done:
  * the shaking references were biased (explicit runs lump the tied nodes' masses): every shaking case rerun with
    Newmark references; long piles have no excess (docs/design.md, "The shaking references were biased");
  * decided with the user: the exact patch correction dropped, the pile-end correction on hold;
  * sand: the confined slice (`pile_slab_push` / `pile_slab_load` with an `io::NDMaterial` and sigma_v) and sliders
    per depth behind `PileSetupOptions::pressure_dependent_elastic`; a 3 m pile shaken in sand with the elastic spring:
    0.986 / 0.957 of the fine sand model (the rigid tie 3.6 in the moment). Not done: the sand sliders in a shaking
    run (their setup takes one slice per depth in turn, > 50 min: parallelize, fewer depths);
  * Femora's laterally loaded pile (converter: generateInterfacePoints -> /interfaces/piles): its bricks are 0.4 D, the
    spring fails (head 62 mm against a judge's 8 mm); the section tie (`section_tie_when_resolved`, off by default) is
    within 3 % (OpenSees 8-9 %); decided per segment, a pile wholly in bricks under 0.5 D takes the tie, any other the
    spring (funnel mesh: spring 0.95 / 1.02; the mixed form 0.84 / 0.83, kept as `section_tie_partial`);
  * judge tests: `PileFemora.DISABLED_TheModelsPileWithItsSectionTied` (any model file), `DISABLED_AFunnelMeshAlongThePile`.
  Waiting for the user: the section tie on by default; sand out of its test switch. Open: why the mixed form is worse;
  the sand sliders' run; the H200 check of everything since 2026-11-26. Report:
  https://claude.ai/artifact/EYDHfHj4JV9p1aZHk8wp2r (shaking rechecked: https://claude.ai/artifact/WJxc8dDZmAbha2ufFBhWzc).
- 2026-11-27, night 5 (gg node; the user asked why the agreed references, the pile modelled explicitly, were not
  used): every shaking reference had been the staircase fine model. Built the agreed ones
  (`PileShake.DISABLED_TheTruthReferences`, docs/design.md "The truth references with a round pile"): a mesh fitted
  to the pile's circle, the pile as bricks and as a beam in a round hole, two mesh sizes each; they agree within 1 %
  (head) and 3 % (moment profile). Against them: the staircase reference was 10 % high in the moment for the 3 m pile
  (3 % for the 6 m pile), so the "short-pile moment shortfall" was the reference's; the spring is within 3 % in the
  moment and along both profiles for both piles, elastic and yielding clay; the 3 m pile's elastic head is 7 % low, of
  which about 5 % is the 1 m soil mesh itself (no pile: 0.953 of the round mesh's ground motion). Also: the sand slices
  of the setup run in threads. Blocked: the sand truth (the bonded weightless pile holds the sand up after gravity:
  retries and substeps at every step; without the pile none); needs the pile placed after gravity or a gap and slip,
  for the user to decide. Report: https://claude.ai/artifact/57VxdmGQT1ZcEAbR5K8mc1. Still on the staircase reference:
  groups, walls, distorted and small bricks, the 20 and 30 m piles (each needs its own round-pile truth).
- 2026-11-27, night 5, last: the sand truth runs explicit (the user's procedure: elastic gravity by Newton, the switch
  to plastic, one second explicit without shaking, then the pulse explicit). The coarser solid pile in sand: head
  0.515 mm, moment 0.685 kN m, no retries; one settling second is enough (head 0.0002 mm without the pulse). Next
  node: `FEMORAX_TRUTH_SAND=1 FEMORAX_TRUTH_EXPLICIT=1 FEMORAX_TRUTH_CASES=sand FEMORAX_PILE_DT=1e-5` with
  `FEMORAX_TRUTH_KINDS="spring rigid mortar"` (and sB at dt 5e-6, about 8 times sA's 17 minutes), then the report
  page's sand section. Also proposed to the user, not started: the sliders' vertical stress from the weight of every
  layer above (today the node's own brick's unit weight times the depth).
- 2026-11-28 (gh-dev node): (1) the report the user asked for, one truth (the pile made of bricks) against FemoraX's
  spring and OpenSees' interface: https://claude.ai/artifact/KfXnbui62CjDwvYpocCfqm (generator
  `/work/08189/amnp95/femorax_logs/pile_truth_20261127/report.py`); to be extended with every later test the same
  way. (2) The H200 check: scripts/check.sh found that every pile setup filled the memory on the CUDA build (Eigen
  3.4's sparse block iterator recurses forever under nvcc); fixed in 12d6e42; all pile tests pass on the H200.
  (3) Sand baseline: the truth (explicit, the user's stages) head 0.515 mm, moment 0.685 kN m (profile in
  `/work/08189/amnp95/femorax_logs/pile_sand_baseline_20261128/truth_sand.csv`); OpenSees' interface (Newmark, the
  same stages, `make_sand_tcl.py`) head 0.654 mm, moment 2.62 kN m, zig-zag. FemoraX's spring with sand sliders did
  not finish: its setup ran over 35 minutes (one slab push per pile node depth, in parallel; the shallow ones are
  slow). Next: that run first (`FEMORAX_TRUTH_SAND=1 FEMORAX_TRUTH_EXPLICIT=1 FEMORAX_TRUTH_CASES=sand
  FEMORAX_TRUTH_KINDS="spring mortar" FEMORAX_PILE_DT=1e-5`), timing the slab pushes; then the approved interface
  update from the model's own stresses (docs/design.md, "The interface from the model's own stresses").
- 2026-11-28, second gh-dev node: the sand slab speed fixed (85fde9c: a diverging sand step gives up at once; the
  setup's slabs 4-7 s each, the shallow ones over 50 min before). Sand case C against the truth (design.md, "Sand
  against the truth, the baseline"): FemoraX's spring head 1.26 / moment 3.07 times the truth, without sliders 1.27 /
  3.76 (option `sliders`, fdfc49e), OpenSees 1.27 / 3.82; the coarse sand mesh alone 1.03. In sand no joint on the
  coarse mesh is right yet. Next: the approved two-stage update (the spring from the model's real stresses after
  gravity), then case C again; the finer sand truth (sB, dt 5e-6). Report updated:
  https://claude.ai/artifact/KfXnbui62CjDwvYpocCfqm. The curves of the sand slabs stop at 0.6-2.5 mm (Newton stalls
  behind the bonded section): a gap behind the pile is the likely fix, a later decision.
- 2026-11-28, later: the sand stress check (design.md, "The sand stresses after gravity"): the bonded pile leaves the
  sand next to it less confined (p' 24-32 kPa against 28-35 without the pile at 1-3 m), so extra confinement does not
  explain the truth's restraint, and the two-stage update would make the spring softer, not stiffer. Even the
  stiffest coarse tie lets the pile move more than the free sand. Next session first: print the sand pile's table
  (floored motions, fine against coarse flexibility); if the coarse sand is softer than the fine, the joint needs to
  stiffen too: a design question for the user before the update is built.
- 2026-11-28, last: the sand pile's spring table (`report_flexibilities`, FEMORAX_PILE_REPORT): fine / coarse
  sideways flexibility at the 7 pile nodes 3.9-7.4 in sand, 3.7-7.3 in elastic clay, nothing floored: in the setup the
  coarse sand is stiffer than the fine, as in clay, so the spring softens the right way. The sand difference must come
  from the run: the coarse bricks around the pile end up much less confined near the surface (p' 5.3 kPa against 8.2
  farther out at 0-1 m), since the pile, joined to whole coarse bricks, holds the whole brick up in gravity. Next idea
  to test: the joint free (or not carrying vertical load) during the elastic gravity stage, set at the switch to
  plastic; and how the truth should handle gravity (a pile placed after gravity would need staged construction).
- 2026-11-28, direction agreed with the user (end of the second gh-dev node):
  * The user does not want gravity changed for the interface (the whole soil-structure system goes into gravity
    together: a joint free in gravity would leave the structure unsupported) and rejected an initial geostatic stress
    (K0) procedure.
  * The first version of the pile interface becomes OpenSees' EmbeddedBeamInterfaceP (what Femora already writes):
    ported in an exact form (FemoraX's constraint slots: no penalty, no time-step cost) and in the penalty form for
    comparisons with OpenSees; verified on its own (rigid motion, uniform strain, balance, tangent), against OpenSees'
    element by a driver, and against the truth (the report's cases), since the user is not sure OpenSees' element is
    right. Its accuracy is reported plainly (on coarse clay 17-26 % low in the moment; in sand far off).
  * FemoraX's measured spring is kept, hidden: not the default, reachable by a developer switch only, its fast tests
    kept in the regular check, nothing deleted.
  * Open, for the user: the model file. (1) recommended: schema 1.12's `/interfaces/piles` text changed to mean
    OpenSees' formulation, the spring behind a switch outside the file; (2) an optional `formulation` attribute (1.13).
  * Next session: hide the spring; read EmbeddedBeamInterfaceP's source and write down what it ties and with which
    weights, before porting. Also recorded as a design item: a minimum adhesion for the joint, with slip and gap later.
- 2026-11-28, third gh-dev node:
  * The spring hidden: `/interfaces/piles` is refused as unsupported (`check_supported`, `run_model`) until OpenSees'
    EmbeddedBeamInterfaceP is ported; FemoraX's spring runs with `Capabilities::pile_spring` /
    `RunOptions::pile_spring` (the app: `FEMORAX_PILE_SPRING=1`). The pile tests turn it on; the two valid interface
    fixtures now expect the refusal, and `ReaderFixtures.PileInterfacesRunOnlyWithTheHiddenSpring` reads them with
    the option. The schema text is unchanged until the user picks option 1 or 2 (both keep this default).
  * OpenSees' EmbeddedBeamInterfaceP read (design.md, "The pile interface: OpenSees' EmbeddedBeamInterfaceP"): a
    mortar tie with 6 conditions per beam node (the hat-weighted mean gap, the section tilt, the twist), penalty
    1e12; four coding points (the first beam's axes for all points, the beam's initial displacement not
    subtracted, a non-converged point search kept, the midpoint rule). Found by a numpy re-implementation
    (`/work/08189/amnp95/femorax_logs/ebip_reading_20261128/ebip_check.py`): the tie is nearly singular, worse as the
    pile is refined (B's condition 1.4e4 at 1 m elements, 1.4e6 at 0.125 m): the two tilt conditions per node nearly
    repeat the force conditions, so the exact form as OpenSees states it is ill-posed and the penalty form's
    interaction forces are badly determined (the zig-zag); without the tilts the condition is 4.0 at every
    refinement (`reduced_check.py`). Next: the port's plan for the user (exact form
    with slaved beam DOFs, whose rows are dense along the pile and whose explicit masses need care; the penalty form
    for comparisons), then a reference driver of OpenSees' element.
  * The user approved the port (docs/design.md, "The port"): OpenSees' element as it is, then the exact tie without
    the tilt conditions for production. Step (a) done: `compile/embedded_beam_interface.hpp` and the reference
    driver `embedded_beam_interface` (OpenSees' tangent bit for bit). Found on the way: OpenSees' point search keeps
    points whose Newton search did not converge, in bricks that do not hold them (25 of 400 points with 5 cm of
    distortion in 1 m bricks; docs/deviations.md). Next: step (b), the penalty form through the kernels (propose
    the kernel layout first: A and B are sparse per interface; the force is eps [A g; -B g], g = A^T u_s - B^T u_b).
    The reference build needs the `python3/3.11.8` module to reconfigure (scripts/vista_opensees.sh loads it).
  * The profile study with the port's own OpenSees tie and the reduced tie (design.md, "OpenSees' tie and the reduced
    tie in the profile study"): the reduced tie zig-zags as much as OpenSees' (the zig-zag comes from the exact tie to
    coarse bricks, not from the tilt conditions), and every exact tie locks on bricks larger than the pile (OpenSees'
    tie: head 0.14 of the fine model's on bricks of 4 D). Step (c) dropped pending the user's decision; step (b)
    (OpenSees' penalty form in the kernels) is for reproducing OpenSees.
  * Decided with the user: OpenSees' tie in its exact form (no penalty: the user's basin models needed 1e-8 s steps at
    penalty 1e8-1e10 in OpenSees), each pile's mass as an exact block. Step (b') done: the rows W = B^-T A^T stay
    accurate on 20 and 30 m piles (a rigid motion within 1e-9 even at condition 3e6). Next: (c') the rows as
    constraint slots and the mass blocks (extend the rigid-link block masses beyond 12 equations; plan the kernel
    side first: dense rows per pile, one block solve per pile per explicit step).
  * Step (c') planned in docs/design.md ("Step (c'), the plan"), not yet approved in detail (the user said to
    continue). Corrected on the way: the explicit step with the exact tie is not the soil's but limited by the pile's
    own beam elements (as in every model with pile beams); the penalty form adds its limit on top. Start of the next
    node: confirm the plan with the user in plain words, then build 1 (setup) and 2 (large mass blocks).
  * Report updated (section 11, https://claude.ai/artifact/KfXnbui62CjDwvYpocCfqm; generator
    /work/08189/amnp95/femorax_logs/pile_truth_20261127/report.py): the port, the OpenSees point-search bug, and the
    static profiles of OpenSees' tie (zig-zag, locking). Those profiles are against the profile study's fine model, not
    the truth (the pile made of bricks): marked so in the report; checking them against the truth is owed.
  * End of node: the full check on d519800 was started with about 38 minutes left (log
    /work/08189/amnp95/femorax_logs/gh_check_end_20261128/check.log). It finished in time: exit 0
    (vista-cpu-debug 402, vista-cpu-release 405, vista-cpu-ubsan 399, vista-cuda-hopper90 400 tests, all passed). The commits since the last complete full check (5744526) are
    compile-step code, tests and docs only (d7b6c09, 23c6657, ca6ea30), each with its CPU-preset check.
- 2026-11-28, fourth gh-dev node (the user asleep; asked to build steps 1 and 2 and check only at the end):
  * Steps 1 and 2 of the exact OpenSees interface (design.md, "Steps 1 and 2 of (c') done"): the setup
    `add_embedded_beam_interfaces` (exact rows W on the interface's beam DOFs), `io::WeightedDof::exact`, mass blocks
    beyond 12 equations (work vectors in the block kernels). Static push and explicit run through the solver agree
    with a dense host solve and with each other within 1.7e-7 and 3.0e-7 (the tie's conditioning, not rounding).
  * Not yet: `run_model` does not set an interface up (still refused until the user decides the schema wording:
    change 1.12's meaning, or a `formulation` attribute); a team of threads for large blocks; implicit dynamics and
    the stable step tested; OpenSees runs (at the user's 1e6 and a high penalty) and the truth; Femora's lateral pile.
  * Against OpenSees' own runs of the same model (make_push.py, stored): OpenSees converges onto FemoraX's exact form
    as 1 / penalty (1.0001 at 1e12, 1 + 1e-8 at 1e16); at the user's 1e6 its head moves 1.59 times as much. Newmark
    against CentralDifference with the exact tie: 4e-3 of the peak, elastic and yielding clay.
  * Femora's laterally loaded pile with OpenSees' exact tie: set up (a fixed tip handled: its DOFs keep their fix,
    their own conditions dropped), but its static stage does not converge with CG and Jacobi (200,000 iterations; the
    tie's condition 7.9e6, squared in T^T K T). Static stages with OpenSees' interface need the small-model direct
    solver (to plan with the user); explicit stages are not affected. Next: that plan; OpenSees' run of the same Tcl
    (7.38 mm) as the comparison once it runs; the report.
  * The same static stage with FEMORAX_PRECONDITIONER=chebyshev:8 did not finish in 13 minutes on 64 threads (log
    /work/08189/amnp95/femorax_logs/femora_lateral_pile/ebip/chebyshev.log): a stronger polynomial preconditioner does not
    rescue it either, so the direct solver is the way. Report updated (section 12).
  * End of node: the last full check (all four presets, the H200 included) passed on the code of bad36f9; 453e59f
    (compile-step code: the held beam DOFs) was checked on vista-cpu-release only. First thing on the next gh node:
    scripts/check.sh.

- 2026-11-29, fifth gh-dev node (the user asleep; "continue the plan"):
  * The full check owed on 453e59f ran first (on 7f05a90; log /work/08189/amnp95/femorax_logs/gh_check_20261129/check.log):
    vista-cpu-debug 405, release 408, ubsan 402 passed (the H200's result: below). While its H200 tests ran,
    `tests/system/femora_example/tcl_to_femorax.py` was edited (lists after `-beamEle`; Femora's form parsed as before,
    checked: the same interface groups for Femora's pile), against the handoff's "do not edit while the check runs".
  * Femora's laterally loaded pile with OpenSees' exact tie, explicit (dynamic relaxation, `FEMORAX_FEMORA_EXPLICIT`):
    head 7.28 mm against OpenSees' 7.38 and the judge's 8.05; 20 s on 16 threads. The static solve is still owed (direct
    solver plan).
  * OpenSees' tie against the truth under shaking (kind `ebip` in `PileShake.DISABLED_TheTruthReferences`): the
    displacements within 2-7 %, the moments zig-zag and are 62-81 % of the truth's at the largest (design.md table).
  * Against OpenSees' own runs under shaking: equal once both have consistent soil mass (OpenSees' -lumped brick keeps
    the consistent inertia) and the same rotary inertia: `PileRunOpenSeesInterface.NewmarkFollowsOpenSees` (stored),
    1.4e-7 / 1.5e-6. The zig-zag is OpenSees' own.
  * A warning when an interface's beams have no mass of their own (the explicit step bound would not cover them).
  * The report: section 13.
  * The small-model direct solver: a plan written in design.md ("A direct solver for small models"), not approved
    yet: the user decides Eigen in production, the size limit and the order.
  * The owed full check passed on 7f05a90 (vista-cpu-debug 405, release 408, ubsan 402, vista-cuda-hopper90 403).
  * The 0.5 m-brick truth case (one pile node per brick, OpenSees' tie's own ground): the spring 0.99 / 0.95 (head /
    moment over the truth); OpenSees' tie not finished (stopped after 45 minutes of the elastic case, implicit CG slow):
    to run again, explicit (minutes).
  * Explicit with the exact tie (design.md): the stable step is the pile beams' (7.15e-5 s, as with the rigid tie and
    the spring); explicit equals Newmark within 0.1 %; the tie costs 3-13 % a step on the one-pile truth models.
  * End of node: the full check on bc16b0d (log /work/08189/amnp95/femorax_logs/gh_check_end_20261129/check.log):
    exit 0: vista-cpu-debug 406, release 409, ubsan 403, vista-cuda-hopper90 404 tests, all passed (the new
    NewmarkFollowsOpenSees included). On the shared H200 the two PileRunOpenSeesInterface Newmark tests took 2,606 s and
    3,623 s (one implicit step of these small models is many tiny launches: CG with the exact tie, about 100-900
    iterations a step); they test host logic, so consider marking them GPU-slow or shortening them on GPUs.
  * Next: the user's decisions (the direct solver plan, the schema wording for OpenSees' interface, a better interface
    later); with approval, the direct solver's step 1 (the probed matrix) and Femora's pile static against OpenSees.
- 2026-11-29, a sixth gh-dev node (55 minutes; the user awake):
  * Decided with the user: no direct solver for now; `/interfaces/piles` (schema 1.12) now means OpenSees'
    EmbeddedBeamInterfaceP in exact form (the format unchanged, the version stays 1.12; schema/v0/README.md 3.6.1
    rewritten); FemoraX's spring stays a developer option (`FEMORAX_PILE_SPRING=1`).
  * Built: `check_supported` takes interfaces; `run_model` sets them up (`add_embedded_beam_interfaces`) and prints
    each report; the two interface fixtures valid; `PileRunOpenSeesInterface.RunModelSetsUpTheInterface`; the
    converter's note; the support table.
  * On the branch `ebip-default`, NOT on master: the change touches `src/exec`, so it owes `scripts/check.sh` (every
    preset and the H200, about an hour), which did not fit. Checked: the whole vista-cpu-release suite in a separate
    build tree: 410 tests passed; on the H200 (incremental vista-cuda-hopper90 build) the reader, EmbeddedBeamInterface
    and PileRunOpenSeesInterface tests except the two slow Newmark ones: 20 passed. First thing on the next gh node:
    check out the branch, run `scripts/check.sh`, then fast-forward master to it.
- 2026-11-30, gh-dev (2 hours; the user: "use the full 2 hours to progress the plan"):
  * The full check of the branch `ebip-default` ran first (log /work/08189/amnp95/femorax_logs/gh_check_20261130/).
  * Found by timing 100 piles: the setup tied an interface's piles together (dense rows, 10 GB, no end) and searched
    every brick for every point. Fixed (each pile on its own, binned search; 1.3 s); docs/deviations.md, design.md
    "Many piles". Explicit cost on 32 Grace threads: OpenSees' tie 1.79 times the soil alone, the rigid tie 1.07.
    Timing models: /work/08189/amnp95/femorax_logs/ebip_timing_20261130/ (gen.py, soil and ebip model files; the rigid
    conversion through tcl_to_femorax.py is too slow for 2,100 pile nodes, use the in-memory test).
  * The full check of `ebip-default` passed (debug 407, release 410, ubsan 404, H200 405); master fast-forwarded to it and to
    the setup fix (5551769, compile-step code checked on vista-cpu-release).
  * The mass blocks as teams of threads (H200: 19.05 -> 0.771 ms a step with 100 piles of OpenSees' tie; CPU unchanged):
    on the branch `block-teams`, NOT on master. Checked: the whole vista-cpu-release suite (411) and on the H200 the 19
    mass-block, constraint, braced-frame and interface tests. Owed: `scripts/check.sh` on the branch, then fast-forward.

- Node of 2026-12-01 (Vista gh, c642-031):
  * The owed full check of `block-teams` passed on db119cb (debug 408, release 411, ubsan 405, H200 406; log
    /work/08189/amnp95/femorax_logs/gh_check_block_teams_20261201/); master fast-forwarded to it.
  * OpenSees' tie against the truth on 0.5 m bricks (design.md, after "OpenSees' tie against the truth under shaking"):
    head 1.03, moment 1.33-1.34 of the truth's (on 1 m bricks 0.62-0.81): mesh dependent both ways. Its Newmark stage
    needs 5,019 CG iterations a step there (explicit runs are cheap).
  * Optimizing OpenSees' tie on the H200 (approved by the user, 2026-12-01). Profile of the 100-pile timing model
    (nsys, 300 steps; /work/08189/amnp95/femorax_logs/ebip_gpu_rows_20261201/, `before_kern.csv`, `unit_before` = the
    binary of db119cb): per step the mass blocks' kernel 194 us (more than the soil's force kernel, 156 us), the expand
    of u and v 34.5 us, the contract 29.6 us, the gather 86 us. Tried and REVERTED (slower, not committed): the
    constraint rows in sliced storage (SELL-32; expand 34.5 -> 58.3 us, contract 29.6 -> 33.5) and the blocks stored
    column by column (194 -> 275 us): the row-per-thread layout gains from each thread walking its own row in cache.
    Also tried and REVERTED: each block row's sum split over a warp of vector lanes (TeamPolicy(count, AUTO, 32)):
    194 -> 510 us (the automatic team size leaves few rows in flight over 100 blocks). So no kernel change is committed;
    master is db119cb plus this docs commit. The vista-cuda-hopper90 build tree holds the last experiment: it rebuilds from master's sources
    at the next build. Next ideas, to measure one at a time: the block rows over a whole team with an explicit team size
    (for example 256 threads a block, one row a thread, as now, but with more blocks' rows in flight: a league over row
    groups instead of blocks); the expand and contract fused with the gather; and first a kernel-level look (ncu) at why
    the row-per-thread kernels are memory bound (the x gathers over the pile's ~250 soil equations should hit cache).
- Node of 2026-11-29 (Lonestar6 gpu-a100-small, v330-004; the connection dropped and a second Claude process resumed the
  same session: the first was stopped by its PID, so only one edits the tree):
  * A preset for Lonestar6's A100 nodes, `ls6-cuda-ampere80` (CUDA 12.8 loaded by scripts/ls6_env.sh when a GPU is seen;
    scripts/check.sh adds it there). It built master cleanly; its test suite has not run yet (owed on the next A100 node).
  * The A100 profile of OpenSees' tie (100 piles): the soil 0.446 ms, the tie 1.71 ms a step, the four expands 494 us.
    The node ended before the warp-per-row build finished there.
- Node of 2026-11-30 (Vista gh, c642-071):
  * The tie's GPU cost, found and fixed (design.md, "Many piles", the paragraph from "That profile mixed"): a warp a row
    for long constraint rows and large mass blocks on GPUs, and the recorders' slots filled only when a recorder is due.
    H200: OpenSees' tie with 100 piles 0.815 -> 0.391 ms a step (3.16 -> 1.51 times the soil alone). CPUs unchanged.
  * The full check passed on 677e36c (vista-cpu-debug 408, release 411, ubsan 405, vista-cuda-hopper90 406; log
    /work/08189/amnp95/femorax_logs/gh_check_lanes_20261130/); master fast-forwarded. The H200's two Newmark tests of
    OpenSees' tie take about an hour each (small, ill-conditioned systems: launch-bound CG on the GPU).
  * Asked by the user: an honest review of the code. Given in the session (ratings and evidence): the layering and the
    verification strong; run_model (514 lines) and add_pile_springs (741 lines) too long; LTS (shelved) inside the main
    loop; 40 disabled study tests with 57 environment switches in the unit tests; design.md (4,700 lines) a log rather
    than a design document; implicit stages without multigrid or a direct solver. Proposed, not decided: an outside
    review, refactors with no behaviour change, design.md split into a design and a research log, the hidden spring's fate.
- Node of 2026-11-30 (Lonestar6 development, c304-006, 128 cores): **FemoraX's free field against SW4, Sites 2 and 3**
  (asked by the user; references for milestone 4 are SW4, not OpenSees). Femora's `basin.py` with `material="no_basin"`
  (SW4's six layers, no basin), Uniform damping per layer at the example's ratios over 0.1-10 Hz in the soil and the DRM
  layer, the example's Rayleigh absorber, the one-frame DRM files of `DRMmotions.zip` (Site 1 has none: not run),
  ExplicitDifference at 2e-4 s (stable 2.18e-4), VTKHDF every 0.02 s and node recorders at SW4's two stations (x = y = 0,
  surface and 20 m). Against SW4 (both sites, both stations, x / y / z): acceleration correlation 0.992-0.999, peaks within
  about 3 %, velocity 0.986-0.9997, displacement 0.9986-1.0000 against SW4's own displacement at the nearest DRM station
  (60 m out; SW4's station acceleration integrated twice does not reproduce SW4's own displacement), Fourier ratios
  0.84-1.10 over 0.5-6 Hz; SW4's station samples read on the DRM file's time base (first sample at t = dt: with t = 0 the
  correlations fall to 0.95-0.98). One node, 128 threads: shaking 348 s (Site 2) and 366 s (Site 3), 2.54 and 2.67 ms a
  step, whole runs 372 and 384 s, 2-3.7 GB. Everything in /work/08189/amnp95/femorax_logs/sw4_sites_20261130/ (scripts,
  model files, logs, station records, plots, metrics.json, the report's source); report:
  https://claude.ai/artifact/GferXRSZeUEvotaSn13MnS (the user wants to continue this artifact). Next: Site 1 when its
  one-frame file exists; the basin itself against FemoraX's own convergence (box, absorber, mesh).
  * Same node, later: **the report** changed at the user's request to accelerations only (SW4's station files hold
    acceleration only; the plots 3 x 1), and the records named by distance (1 km, 18 km): SW4's slide numbers the 1 km
    site Site 1 and the 18 km site Site 2, the archive's folders Site 2 and Site 3; the third record (about 1 km from
    the fault, 20 km along it) is not in the archive. SW4's layers from the user (README beside the DRM files): `xi_s`
    equals Femora's `basin.py` ratios, `xi_p = xi_s / 2`. A run with every layer at `xi_p` (1 km record): horizontal
    motion overshoots SW4 by 2-7 % (needs `xi_s`), vertical moves 3-15 % closer in most bands (needs the lower P damping).
  * **Per-group Uniform damping** (the agreed form, recorded in design.md "Per-group ratios" and in memory: Femora's
    `damping Uniform tag ratio f1 f2 [-volume r] [-shear r]`, `-axial` / `-bending` / `-torsion` for beams, ...; model
    file `ratio_<group>`). Step 1 (physics) on the branch `uniform-groups` (4539f79): the wrapper splits mean and
    deviatoric stress; tests `UniformDampedGroups` (SW4's layer 1: P 1.44-1.50 % for 1.48 %, S 2.89-2.93 % for 2.96 %).
    Checked: ls6-cpu-release, 49 damping / purity / memory / DRM / beam / LTS tests. The full scripts/check.sh started
    on this node (log /work/08189/amnp95/femorax_logs/ls6_check_groups_20261130/); if it did not finish, it is owed,
    and the H200 run too (a physics header the kernels include), before master moves to the branch.
    Next steps: (2) `ratio_volume` / `ratio_shear` in `io::UniformDampingRegion` and the registry adapter (the volume
    fit, the larger of the two fits' filter counts in the NF bucket); (3) schema 1.13 (show the exact text first), the
    reader, fixtures, the converter (`-volume`, `-shear` on `damping Uniform`); (4) the SW4 runs again with `ratio` =
    `xi_s` and `-volume` = (M xi_p - 4/3 G xi_s) / K per layer (layer 1: 0.606 %), the report updated.
  * Same node, end: **per-group Uniform damping, steps 1-3 on the branch `uniform-groups`** (master unchanged at
    b8932cf). 4539f79 step 1 (the wrapper's split): the full scripts/check.sh passed on Lonestar6 (debug 411, release
    414, UBSan 411). 68eedec step 2 (the region's `ratio_volume` / `ratio_shear`, `registry::uniform_damping_fits`, the
    bucket by the larger fit, beams refused) and 7a1e62b step 3 (schema 1.13, approved with the text as proposed: reader,
    `check_supported`, five fixtures, writer, the converter's `-volume` / `-shear`): tested in a separate release tree
    (`build/ls6-step2`, 49 reader / fixture / conversion / damping / purity tests). **Owed before master moves to the
    branch:** one full scripts/check.sh on the branch's head and the H200 run (`vista-cuda-hopper90`: the wrapper is a
    physics header the kernels include). Checked by hand: the 1 km site's Tcl with `-volume 0.006 -shear 0.0296`
    on every `damping Uniform` converts to a 1.13 file with both attributes and `femorax check` accepts it (46,080
    elements); not run yet.
    Step 4: the 1 km and 18 km records again (`/work/08189/amnp95/femorax_logs/sw4_sites_20261130/`, scripts
    `export_site.py`, `run_sites.sh`, `compare.py`, `plot_accel.py`, `sw4_report.py`), every layer with `ratio` = `xi_s`
    and `-volume` = (M xi_p - 4/3 G xi_s) / K (SW4's table in `femorax_data/drm_one_frame/README.txt`; layer 1:
    0.606 %), and the artifact (GferXRSZeUEvotaSn13MnS) updated with the vertical motion's change.
  * Same node, last minutes: **the Site 1 record arrived** (README beside the DRM files, "Site 1"): unpacked to
    `/scratch/08189/amnp95/drm_inputs/one_frame/Site1_DRMinput/`. Its stations are not the 4 m grid of the other two
    (1,808 of 6,250 off it: a refined bottom near the centre, irregular points, a level at -12.5 m), so it was made for
    another mesh. Deleted at the user's request (the zip and the unpacked copy); the user is uploading a new one,
    `/home1/08189/amnp95/ex3_uniformGrid4m.zip`: check that its stations are the 4 m grid, unpack it beside the others,
    ask which SW4 point (depth) its comparison motion is.
  * Node 2026-11-29 (Lonestar6, c307-006): **Site 1** arrived (`ex3_uniformGrid4m.zip`, the user: "that one is site 1"),
    filed as `/scratch/08189/amnp95/drm_inputs/one_frame/Site1_DRMinput_1km/` (the same layout and 4,906 stations as the
    others; its acceleration agrees with its displacement as Site 2's does; a near-fault record, 0.46 m peak displacement).
    **Per-group damping step 4:** the three sites with SW4's xi_s and xi_p (`-volume`), FemoraX against SW4 at P0 and P1:
    correlation 0.994-0.999, peaks 0.975-1.023; the motion outside the DRM layer 1.1 % (Site 1), 1.3 %, 1.4 % of the peak
    inside (no sign of an error in Site 1's file). The runs: 6.7-7.2 min each (elastic gravity 6.5-7.2 s, plastic gravity
    7.6-8.6 s: the implicit stages now print their wall time, 4b44cc6). The report (mesh figures, run times by stage, the
    leak check) updated: artifact GferXRSZeUEvotaSn13MnS; files `/work/08189/amnp95/femorax_logs/sw4_sites_20261130/qpqs/`.
    The user does not want the xi_s-only comparison. Open: the site numbering (the folders Site 2 = 1 km and Site 3 = 18 km
    against the slide's Site 2 = 18 km, Site 3 = 1 km); the full check of the branch `uniform-groups` and its H200 run,
    then master moves to it.
  * Same node, later: **Femora's basin, elastic and plastic, three sites** (4 m mesh; the user did not want a refined basin:
    hanging nodes tied by embedded nodes were refused, and splitting bricks with their faces kept adds no resolution; a
    conforming refinement with transition templates in a box around the basin is the option if needed later). The six runs:
    5.5-5.8 min elastic, 6.6-6.9 min plastic (elastic gravity 2.9-9.4 s, plastic gravity 4.9-29 s: PIMY's plastic gravity
    takes 3 Newton iterations a step with GMRES). At P0 (basin centre, surface) the elastic basin multiplies the peaks by
    2.0-4.0 over the model without the basin; the plastic basin keeps the horizontal at 0.6-1.06 and the vertical 1.5-1.8.
    The 4 m bricks resolve the basin (Vs 150 m/s) only to about 5 Hz. Report: the same artifact (GferXRSZeUEvotaSn13MnS),
    the user asked for surface acceleration only, basin against the original; files
    `/work/08189/amnp95/femorax_logs/sw4_sites_20261130/basin/`.
    The full check of the branch head was stopped by hand to free the node for these runs (no failure: debug 448/452,
    release 453/455, UBSan 448/452): still owed, with the H200, before master moves to `uniform-groups`.
  * Same node, end: **the basin against Femora's published OpenSees results** (`../Femora/website/docs/examples/basin.md`,
    peak ratio basin / no basin at the centre). Elastic: close (Site 1 1.99 / 2.16 / 2.68 against 2.00 / 2.06 / 2.31; Site 2's
    elastic Y peak 28.1 against 27.6 m/s^2). Plastic: far apart (FemoraX X 0.57-0.87, Y 0.84-1.06; OpenSees X 1.03-1.13,
    Y 1.47-1.77). Not the sampling (FemoraX's ratios read every 0.02 s as Femora's postprocessor does: within 0.03). The
    published runs differ in three settings: Rayleigh damping (3 and 15 Hz) in the six soil layers (ours: Uniform with xi_s,
    xi_p), consistent mass (ours lumped), implicit Newmark at 0.01 s with factor-once Modified Newton (the initial tangent),
    EnergyIncr 1e-4 and at most 8 iterations (ours explicit at 2e-4). The suspect for the plastic difference: the factor-once
    initial tangent with a loose energy test in a yielding soil (steps accepted before the soil has yielded fully). Planned
    for the next node: FemoraX with the published settings exactly (implicit, consistent mass, Rayleigh layers; plastic and
    no basin, Site 1), then one setting at a time, and a converged reference (Newton with a tight tolerance; explicit at
    1e-4 against 2e-4). The site numbering is settled: the website's Site 2 is 1 km (20 km along the fault), Site 3 18 km,
    as the folders say.
  * Node 2026-11-29 afternoon (Lonestar6 c303-006), **the source of the difference from Femora's published OpenSees basin
    ratios** (Site 1, P0, first 10 s; `/scratch/08189/amnp95/femorax_runs/sw4_sites_ls6/orig/`, `ratios.py`, `lowpass.py`,
    `orig_report.py`; the models from a plain copy of Femora's `basin.py`, `basin_orig.py`). FemoraX with the published
    settings (implicit Newmark 0.01 s, factor-once Modified Newton, EnergyIncr 1e-4 / 8, consistent mass, Rayleigh layers)
    reproduces the published table: elastic 2.00 / 2.06 / 2.31 exactly, plastic 1.03 / 1.77 / 1.60 (1.59). One change at a
    time (plastic): full Newton 1.03 / 1.77 / 1.60 (not the factor-once tangent); dt 0.0025 0.95 / 1.58 / 1.52 (the step
    somewhat); **lumped mass 1.01 / 0.85 / 1.48** (the explicit runs' answer: 0.92 / 0.84 / 1.47 with the published damping,
    0.85 / 0.82 / 1.50 with SW4's, the same at half the step). So the cause is the mass matrix: on 4 m bricks the soft basin
    (Vs 150) has 7.5 elements per S wavelength at 5 Hz, below the usual 10-20, and the yielding makes fast motion where
    consistent (too stiff) and lumped (too soft) mass differ; low-passed at 3 Hz the two come closer (Y 0.95 / 0.79).
    Neither is converged on 4 m. The judge: a uniform 2 m mesh (conforming; `basin_2m.py`, the 4 m staircase kept, a 32 m
    absorber of 16 rows) driven by SW4's free field interpolated trilinearly onto a 2 m DRM layer (`make_drm_2m.py`;
    `/scratch/08189/amnp95/drm_inputs/one_frame_2m/Site1_2m_interpolated.h5drm`, 20,042 stations), explicit at 5e-5 s, the
    first 7 s; its ratio uses the 4 m no-basin run (the layers are resolved there). Its result: see the next entry or the
    artifact (GferXRSZeUEvotaSn13MnS, section "Why the plastic basin differs"). Not yet: a 2 m no-basin run (checks the
    interpolated DRM by its leak and the denominator), a 2 m consistent-mass run, a 1 m mesh.
  * The same node, **the 2 m judge** (`m2_plastic`: 368,640 bricks, 1,083,000 equations, lumped, ExplicitDifference at 5e-5 s
    (stable 5.48e-5 s), 7 s, 51 minutes on 56 cores): at P1 (20 m below the basin) its peaks 4.10 / 5.00 / 2.90 m/s2 against
    3.89-4.03 / 4.93-5.01 / 2.25-2.29 on 4 m, horizontal correlation 0.996-0.997 with the 4 m run (the interpolated DRM input
    arrives); at P0 the peaks fall to 1.65 / 1.71 / 3.96 m/s2, **ratio 0.25 / 0.20 / 1.76** (4 m lumped 0.92 / 0.82 / 1.48,
    4 m consistent = published 1.03 / 1.77 / 1.60; low-passed at 3 Hz 0.20 / 0.18 against 0.80 / 0.78 and 0.91 / 0.95). So
    the plastic basin's horizontal surface motion is not converged on 4 m with either mass; the published plastic ratios
    reflect the mesh. Candidate reasons, not separated: the yielding zone unresolved by four bricks over the 15 m depth,
    and the fully integrated brick's stiffness under isochoric plastic flow (locking; pressure carries what the capped shear
    of 8 kPa cannot). Next, to settle it: SSPbrick on 4 m (separates locking), a 2 m no-basin run (denominator and the DRM
    leak), 2 m consistent mass, 1 m. The tight-test run (Newton, EnergyIncr 1e-10) did not finish (5.7 s of shaking at the node's end).
    Saved: `/work/08189/amnp95/femorax_logs/sw4_sites_20261130/basin_vs_opensees/` (scripts, logs, P0 / P1 records);
    artifact GferXRSZeUEvotaSn13MnS version 6. The 2 m models export from `basin_2m.py` (Femora's basin.py with 65 x 65 x 5
    grid lines, the 4 m staircase, 16 absorber rows) and need the 1.2 GB interpolated DRM file in `/scratch` (regenerated by
    `make_drm_2m.py` in 12 s).
  * Node 2026-11-30 (Vista gh c642-011): **the buildings on the SW4 basin, continued.** Option 1 for the pile heads (a pile
    DOF held by another tie keeps it; docs/design.md, docs/deviations.md; test `AHeadHeldByACapKeepsItsTie`); the Tcl
    converter's `--separate-recorders` (each Femora VTKHDF recorder its own file, `-region` as its element list, missing
    tags dropped: Femora's building region lists its floor-mass point cells); found: CentralDifference with damped lumped
    constraint rows (docs/todo.md 23, not in ExplicitDifference). The 12 models (3 sites x 5 / 10 storeys x mat / piles;
    piles split at the block's underside: 5 elements of 1.2 m in the soil, 1 of 1 m in the block) exported on Vista with
    the scripts in `/work/08189/amnp95/femorax_logs/sw4_sites_20261130/ssi/` (`ssi_basin.py`, `pad_drm.py`,
    `add_volume.py`), converted with separate recorders, valid: `/scratch/08189/amnp95/femorax_runs/sw4_ssi_vista/runs/`
    (Vista scratch; DRM files extended to 35 s in `/scratch/08189/amnp95/drm_inputs/one_frame_35s/`; Site 1's file copied by
    the user to `/work/08189/amnp95/drm_inputs/one_frame/`). Not run yet. The pile models' static gravity does not converge
    (GMRES 10,000 iterations, residual halved): dynamic relaxation for static stages, plan approved (docs/design.md, schema
    1.14 text approved), next. The three mat models run on Lonestar6 before (Site 1 both, Site 2 five-storey; merged
    recorders, Lonestar6 scratch) are superseded by the re-runs with separate recorders. Femora's BuildingResults reads
    FemoraX's VTKHDF directly (drift, floor motion, base shear; tested on Site 1's five-storey mat).
    Implementation notes for dynamic relaxation (step 1, next node): a branch beside the explicit stage in
    `src/exec/explicit_analysis.cpp` for a Static `AnalysisStep` with `solution = relaxation` (in memory first, the schema
    is step 2), reusing the explicit setup (lumped mass, stable step, loads, DRM off). Per LoadControl step: time += incr
    (the patterns' factors), v = 0; pseudo steps with the elements' velocity kept 0 (no Rayleigh forces) and
    `StepContext{time, dt, 0}` (Uniform filters track only); `v += dt (r + f_d) / m`, `u += dt v`, `f_d = -alpha |r| sign(v)`;
    no `commit_state` until the ratio max|r| / (reference force) < tol, checked every 10 steps by one reduction; then commit,
    record, next load step. Mass: a diagonal that dominates T^T M T for every constraint row (dominant lumping for the
    exact rows too, `m |w_i| sum_j |w_j|`), so the element stable-step bound holds and no block solve is needed (the inertia
    is fictitious). The reference force: to settle (the applied loads include the elements' body forces, which sit inside
    the element force; candidates: the largest |f| of the elements' gather at the step's start from a zero state, or a
    body-force pass).
    The H200 check of 97865dc ended: 410 of 411 passed; `system.femora_example_vs_stored_opensees` timed out (900 s) while
    the braced frame (2,551 s) shared the GPU. To do first on the next gh node: that test alone on the H200, then
    `git fetch . uniform-groups:master` (the user pushes master).
    Done 2026-11-30 (gh c642-002): `system.femora_example_vs_stored_opensees` alone on the H200 passed (21.6 s; the
    timeout was the GPU shared with the braced frame), so the full check of 97865dc is complete; master fast-forwarded
    to uniform-groups.
  * 2026-11-30 (gh c642-002), **dynamic relaxation, step 1** (branch `dynamic-relaxation`): the stage method with FLAC's
    density scaling and local damping (docs/design.md, "Dynamic relaxation for static stages", with the two changes the
    first runs forced and the measurements); the app's developer switch `FEMORAX_STATIC_RELAXATION` until schema 1.14 is
    read. The full check was stopped at the user's decision (checks at milestones); the relaxation and pile tests pass on
    vista-cpu-release. On the pile building (Site 2, 5 storeys, H200): elastic gravity in 41 s; the plastic stage has no
    equilibrium (the piles carry about 1/40 of the block and building once the basin yields; the block is not tied to the
    soil): questions to the user. Next: schema 1.14 (step 2) once the user answers; the 12 models.
    **Why the pile building's plastic gravity has no equilibrium (2026-11-30, H200; `/scratch/.../sw4_ssi_vista/
    gravity_probe/`, `gravity_state.py` in the ssi folder):** the piles are tied (the corner pile settles 27.9 mm with the
    soil beside it at 27.0 mm), but the soil column compresses under its own weight (27 / 23 / 16 mm at -4 / -24 / -48 m),
    and a steel pile tied exactly to it is forced to shorten with it: its axial force 2.1 MN in the block, 7.0 MN just below
    it, 27.2 MN at the tip; the block puts a few MN into each pile, the rest is the soil's own settlement dragging the pile
    (a shaft shear of about 1.7 MPa against the basin's 8 kPa). At the plastic switch the soil cannot hold it: no
    equilibrium. OpenSees converges because its tie is a soft penalty (1e6): the soil slides past the pile. 66 % of the
    basin elements are above 8 kPa in the elastic state (the mat model too, which converges). Options put to the user: the
    tie from a reference state (the piles follow the soil's motion only after the soil's own gravity settlement: a pile
    installed into settled soil; my recommendation), a softer tie during gravity, or the pile cases' basin elastic in
    gravity. The mat runs on the H200 (separate recorders): Site 1, 2, 3 five-storey done (about 8 min each:
    gravity 80 s with GMRES, shaking 385 s at 1.1 ms a step); Site 1 ten-storey running at the node's end; Sites 2, 3
    ten-storey to run.
    **Open, check first next session:** in the same recorded state the nine cap elements (-4 to -3 m) carry 24 MN in
    total, while the block (48 MN, its body force 23.57 kN/m^3 over 32 x 32 x 2 m) and the building (17.6 MN of nodal
    loads) weigh 66 MN, and the block shares no node and no equalDOF with the soil (checked); 34 embedded nodes (column
    bases at z = -2 among them). Either `gravity_state.py` reads the forces wrong or another path carries the block.
    The user asked whether option 1 (the tie from a reference state) changes the time step (no: the same rows plus a
    constant offset) and whether it is correct (physically yes: wished-in-place piles in soil already settled under its
    own weight; but it is staged gravity, which the user ruled out on 2026-11-28, and would need a schema addition).
  * 2026-11-30 (gh), **the piles connected after gravity (prototype, uncommitted to the schema)**: the load-path question
    resolved (the block hangs on two pile nodes, -3 and -4 m); `FEMORAX_PILE_CONNECT_AFTER=<stage>` holds the pile
    interface's rows until that stage ends and connects them from that state (docs/design.md, the pile building's gravity).
    The Site 2 5-storey pile model runs through gravity (40 s) and 35 s of shaking (`/scratch/.../sw4_ssi_vista/
    connect_full/`); the other five pile models were started with it (`connect_runs/`, `run_pile_connect.sh`; log
    `run_pile_connect.log`). First look (relative roof displacement, not yet Femora's BuildingResults): piles 58 / 125 mm,
    mat 17 / 32 mm (x / y) at Site 2 5 storeys. Next: the geostatic stage as a plan with the schema text (the user's
    idea); the pile runs' post-processing; a test of hold / connect (none yet: only the affected tests ran).
    All 12 SSI models ran on the H200 (2026-11-30, 35 s of shaking each, separate building / pile / whole-model
    recorders): the six mat models in `/scratch/08189/amnp95/femorax_runs/sw4_ssi_vista/runs/site*_mat/results/`
    (gravity by GMRES, about 8-9 min each, 1.10-1.11 ms a step), the six pile models with the connection prototype
    (`connect_full/` for Site 2 5 storeys, `connect_runs/site*_pile/` for the others; gravity by relaxation at 1e-4,
    about 40 s; 443-459 s each, 1.15-1.17 ms a step; the stable step 1.09e-4 s against 2.12e-4 s with the mat). Next:
    the building results (Femora's BuildingResults: drift, floor accelerations, base shear) and report part 3.
    The building responses of the 12 runs (`/work/08189/amnp95/femorax_logs/sw4_sites_20261130/ssi/building_results.py`,
    `.json`, `.png`) are in report part 3 (artifact GferXRSZeUEvotaSn13MnS, version 8). At Sites 1 and 2 the piled buildings
    respond 2-4 times more than on the mat (5-storey roof 17-22 against 5 m/s^2; base shear 20-28 against 6-7 MN): to be
    checked first (the floor-mean drifts include the block's rocking; accelerations sampled every 0.02 s can alias the block's
    high-frequency motion; the pile models run at 0.92 of their stable step), then against OpenSees' runs of the pile models.
    **The piled buildings' large response, checked (2026-11-30, gh; `ssi/rocking_check.py` and inline checks):** the
    drifts in the report come from my own script (floor-mean displacements), not Femora's BuildingResults (still to run).
    Not the cause: rocking (the piled block rocks 0.01-0.02 %, the mat 0.02-0.22 %; drifts unchanged with it removed),
    aliasing (the roof peaks are the same below 5 Hz), the building (its frequencies are the same on both foundations:
    1.74-1.91 Hz and 0.57-0.60 Hz). The cause: the input at the building's base. Site 1, 5 storeys: the mat's block
    2.3 m/s^2 at 0.54 Hz, moving with the soil beside it (22-28 mm relative); the piled block 6.1 m/s^2 at 1.46 Hz, close
    to the free field 28 m away (6.7 m/s^2, the same in both models), and moving 95 mm relative to the soil at its own depth
    4 m beside it (181 mm to the surface there): the block touches no soil (the user's model: on the piles only, no
    contact at its sides or base), so it sways on the nine piles in the soft basin, near the building's 1.8 Hz. To decide
    with the user: OpenSees' runs of the same pile models as the check; whether the cap's sides should bear on the soil.
  * 2026-11-30 (gh), **Hercules Site 0 against OpenSees** (the user's package, read in place:
    `/work2/08189/amnp95/stampede3/hercules_site0_transfer/`: 80 OpenSees cases, 10 realizations x no basin / plastic x
    5 / 10 storeys x mat / pile, each with its own `model.tcl.gz`, BuildingResults CSVs, `building.structure.h5`; the 10
    DRM files). The DRM files' coordinates are north-east-down and their motions east-north-down: OpenSees turns the
    coordinates only and negates z, FemoraX turns the motions too, so FemoraX gets a copy with the x and y motion rows
    swapped (`/work/08189/amnp95/femorax_logs/hercules_site0/drm_for_femorax.py`; checked: FemoraX's T m' equals
    OpenSees' (m_x, m_y, -m_z)). Runs in `/scratch/08189/amnp95/hercules_site0/runs/` (converted with `--separate-recorders
    --uniform-fit opensees --uniform-skip-truss`; schema version patched to 1.13 for the GPU binary of this node);
    comparison `compare_case.py` (Femora's BuildingResults on FemoraX's file with OpenSees' metadata, against OpenSees'
    CSVs). Realization 1, no basin, 5 storeys, mat (Newmark 0.01 s, consistent mass, 11 min on the H200): the base
    displacement within 0.1 % (correlation 1.000) and the base acceleration within 2 % (0.98-0.995): the earthquake and
    the soil are OpenSees'. The building is not: OpenSees' roof rings at 1.56 Hz, FemoraX's at 2.04-2.08 Hz (Femora's
    fixed-base value 2.06 Hz); drift ratios 0.35-1.16, correlations 0.1-0.4. Not the damping (OpenSees' fit and
    undamped braces changed little). Suspects: OpenSees' penalty ties (ASDEmbeddedNodeElement -K 1e6 -KP 1e6 at the
    column bases, about the first-storey braces' axial stiffness; the mat-soil node interface K 1e6), which FemoraX
    ties exactly; a rough estimate gives less than the observed drop, so to be confirmed by OpenSees with larger
    penalties (the user's side, OpenSeesMP on Stampede3). The pile case (exact tie, implicit Newmark) runs about
    7 hours at 0.01 s steps (GMRES on the exact tie): stopped; explicit or a better solver needed. In the same summary
    table, OpenSees' piled buildings respond only 1.1-1.25 times the mat's (median, plastic basin).
    Uncommitted in the tree: schema 1.14 (the reader, fixtures, README, the converter's `--relaxation`), not built or
    tested yet; 1.15 (the interface's `n_peri`, `n_long`, approved) not started.
    **The source of the building difference (2026-11-30, gh; `/scratch/08189/amnp95/hercules_site0/fixed_base/`,
    `fixed_base_building.py`, `compare_fixed.py` in the hercules_site0 log folder):** the Hercules buildings on a fixed
    base, shaken in x and y by the structural base acceleration OpenSees recorded in the no-basin SSI case (Femora's
    export; OpenSees on Vista, FemoraX on the CPU: 72 s and 45 s): OpenSees and FemoraX identical (roof 66.6 / 66.8 mm,
    correlation 1.000, drifts 0.437 / 0.235 % both, base shear within 0.3 %; 10 storeys the same). OpenSees' fixed-base
    eigen: 0.485 s and 1.532 s, on the user's targets (0.482 and 1.523 s): the brace scaling is right. FemoraX's SSI
    (exact ties) behaves nearly as the fixed base (2.04-2.08 Hz, 0.68 Hz; correlation with the fixed base 0.73-0.97);
    OpenSees' SSI rings at 1.56 Hz and 0.56 Hz (correlation 0.12-0.47 with its own fixed base) with the same base motion.
    So the source is OpenSees' penalty connections at 1e6 (`ASDEmbeddedNodeElement -K 1e6 -KP 1e6` at the column and
    brace bases, and the mat-soil node interface), which make the building's base soft. To find which: an OpenSees SSI run
    with a higher penalty on each (the user's side). The converter now takes several UniformExcitation patterns and Path
    series (needed for x and y shaking; uncommitted, in the tree with schema 1.14's reader, fixtures, README and
    `--relaxation`, none of it built or tested yet).
    The ground motions (no basin, realization 1, both mat cases): the mat's 48 corner nodes within 0.97-1.02 of
    OpenSees' peak acceleration (correlation 0.977-1.000), displacements 1.000; the borehole under the centre within
    0.93-1.01 (correlation 0.98-1.000) from -4 to -32 m, displacements within 3 % at every depth. Near the DRM layer the
    accelerations differ: -36 m 1.05-1.31, -40 m 0.31-0.71, -44 m 2.8-4.8 (z correlation -0.98), -48 m (flagged by the
    user's post-processing) anti-correlated (-0.97 to -0.99) with equal peaks. Likely how each program treats the DRM
    layer's nodes (total against scattered motion), not the wave field: to check next (OpenSees' H5DRMLoadPattern and
    FemoraX's DRM node sets, internal flags under the transformation).
    Correction, the same day: the DRM-layer difference is not total against scattered motion (the displacements agree at
    every depth, -48 m included: 1.5 mm in both, the exterior node's scattered field). Accelerations derived from each
    program's recorded displacements (second differences at 0.02 s) agree at every depth within 1-2 % (correlation
    0.98-1.000, -32 to -48 m). So the wave field is the same; the recorded accelerations near the DRM layer carry
    high-frequency content (Newmark without numerical damping, the DRM forcing from 0.02 s data at 0.01 s steps) that
    the 0.02 s recording aliases differently in the two programs. Local to the layer; gone above about -32 m.
    **Confirmed: the column-base ties at 1e6 (the user's cheaper test, 2026-11-30):** the Hercules 5-storey building
    on its concrete block, the block's bottom fixed, no soil (`block_building.py`, `compare_block.py`; results in
    `/work/08189/amnp95/femorax_logs/hercules_site0/block_test/`), shaken by the recorded base motion. OpenSees
    (serial, Vista) with the 16 column-base ASDEmbeddedNodeElement ties at K = KP = 1e6: 1.56 / 1.64 Hz, roof 77 / 74
    mm, base shear 10.5 / 9.3 MN: OpenSees' SSI run's own numbers (1.56 Hz, 78.5 / 75.4 mm, 10.0 / 9.4 MN). At 1e8:
    2.08 Hz, 69.0 / 35.8 mm (correlation 0.995 with 1e10); at 1e10: 68.07 / 35.54 mm, equal to FemoraX's exact tie to
    four digits (68.06 / 35.54 mm, correlation 1.000, base shear 14.50 / 7.21 MN both). So the 1e6 building ties alone
    account for OpenSees' softer building; the mat-soil ties add little. FemoraX reproduces OpenSees in the penalty's
    limit. Advice for Femora's Hercules runs: the building ties at 1e8 or more (implicit: no cost; explicit: a rough
    estimate puts 1e8 inside the 5e-5 s step, 1e10 not; to check with the real nodal masses).
    **FemoraX's mat-surface motion on OpenSees' fixed-base building (2026-11-30; `fx_base_motion/` in the same work
    folder):** FemoraX's SSI structural base acceleration (x, y) applied to the fixed-base building in OpenSees, against
    FemoraX's SSI building: 10 storeys within 1-4 % (roof, drifts, base shear; correlation 0.97-0.98), 5 storeys y within
    3-5 % (0.965-0.975), 5 storeys x 15-17 % lower on the fixed base (roof 68 / 82 mm, drift 0.448 / 0.527 %, correlation
    0.82). The mat rocks in FemoraX's SSI run (0.033 % about y for the 5-storey building, 0.010 % about x): removing the
    rigid tilt takes the drift to 0.495 %; the rest is the rocking's rotational input at the building's own 2 Hz (about
    h theta'' = 12 m x 0.05 rad/s^2 = 0.6 m/s^2 against 3.2 m/s^2 at the base), which a fixed base cannot give. An SSI
    effect, not a program difference (fixed base: OpenSees and FemoraX equal).
    **The pile case's cap (2026-11-30, the user's question: is it again only the building's connection?).** FemoraX
    explicit (1e-4 s, lumped; `runs/r1_nobasin_five_{mat,pile}_explicit/`, `compare_ground.py`): the explicit mat run
    against OpenSees' implicit one gives the building's base 1.03 / 1.00 (correlation 0.98 / 0.995), the corners
    0.95-1.05, as the implicit run: the scheme does not move the horizontal motions. The pile case: the cap's displacement
    and the soil under it (-4 to -32 m) match OpenSees, but the cap's acceleration does not (corners 0.65-1.04 / 0.68-0.79,
    correlation 0.61-0.80; the building's base 0.85 / 0.68, correlation 0.66 / 0.79). FemoraX's piled cap moves as its mat
    (3.20 / 2.41 against 3.18 / 2.40 m/s^2); OpenSees' piled cap 1.2 / 1.5 times its mat (3.76 / 3.57 against
    3.08 / 2.40). So in the pile cases the 1e6 pile connections (the interface and / or the cap-to-pile ties) change the
    cap's motion too, not only the building's ties. To separate: OpenSees with `--ties piles` (the interface only);
    `make_penalty_case.py --ties building` changes the column bases and the pile heads together (split on request).
    **Plastic basin, pile against mat (2026-11-30; `runs/r1_plastic_five_{mat,pile}/`, `compare_mat_pile.py`):** FemoraX
    explicit at OpenSees' 5e-5 s (the pile case with the piles held during the elastic gravity, then connected; relaxation
    at 1e-4). FemoraX piles / mat: the building's base 3.40 / 2.16 and 3.15 / 2.24 m/s^2 (x / y), the building at 1.88
    against 2.08 / 2.00 Hz, roof 70 / 31 and 44 / 33 mm, drift 0.445 / 0.179 and 0.282 / 0.199 %, base shear 12.5 / 5.1 and
    8.6 / 5.7 MN. OpenSees: 2.80 / 2.08 and 2.80 / 2.38 m/s^2, 1.40-1.44 against 1.52-1.56 Hz (its soft column ties),
    roof 59 / 41 and 57 / 59 mm, drift 0.349 / 0.242 and 0.331 / 0.346 %, base shear 6.5 / 4.4 and 7.0 / 6.4 MN. The mat:
    FemoraX against OpenSees within 4-6 % at the base and the same rocking (0.155 / 0.206 against 0.155 / 0.205 %: the
    mat tilts on the plastic basin, much of its drift); the piled cap rocks 0.03-0.04 % in both. On this basin FemoraX's
    piled cap shakes 12-21 % more than OpenSees' (no basin: 15-32 % less): exact tie against penalty, the gravity
    procedure, 8 x 10 against 8 x 4 points; to separate.
    **The FemoraX Hercules campaign (asked by the user, 2026-11-30): set up, not submitted.** All 8 sites x 10 realizations
    x 8 cases again with FemoraX, explicit at 1e-4 s, in the workflow's output format, organized per case into building /
    soil / foundation / piles: `/scratch/08189/amnp95/femorax_hercules/` (README.txt; scripts/hercules_case.py,
    scripts/site.slurm: one gh node per site, `sbatch --array=0-7`). The user copied the original DRM files to
    `/work/08189/amnp95/stampede3/canonical_drm/sourcefiles<r>/h5drm/` (80 files, 127 GB). Tested: the model step (Femora's
    build_model, the converter, the pile connection stage; 3 min), the DRM copies. Open: (1) Femora's `compact_recorder`
    refuses FemoraX's recorder times (FemoraX samples at dt, dt + 0.02, ..., 34.98005; OpenSees at 0, 0.02, ..., 35): either
    FemoraX's recorder takes OpenSees' sampling (a solver change, to check against the system tests) or the campaign keeps
    FemoraX's times with a relaxed check; (2) one realization end to end, then submit.
    **The recorder times fixed (74db892, 2026-11-30).** OpenSees' `initialize` commits the domain before the first step
    (DirectIntegrationAnalysis::initialize -> integrator commit -> Domain::commit), so Femora's earthquake recorders start
    at t = 0; FemoraX read the flag and did nothing. Now an analysis with `initialize` records its starting state (Femora's
    braced frame: 0, 0.01, ... where it was one step late). Schema 1.14 committed (318bec4). Check: vista-cpu-release,
    the io, recorder and system tests (32). Next: finish the vista-cuda-hopper90 build (stopped at 85/92 when the node
    ended), copy it to the campaign's `bin/femorax`, run one realization of Site 0 (8 cases) through
    `scripts/hercules_case.py`, check every output against the workflow's format, then the user submits
    `scripts/all_sites.slurm`.
    **The campaign tested and ready (2026-12-01).** One case end to end on a gg node with the CPU build (site 0,
    sourcefiles1, plastic, five_story, pile: 7.8 min, 1.2 ms a step at 1e-4 s): Femora's own `compact_recorder` accepts the
    files and every output matches the OpenSees package's format (`scripts/check_format.py`: 0 differences; 1,751 samples,
    0 to 35 s). Found on the way: the converter's explicit rewrite dropped `initialize` (0af6e18). The GPU binary of
    74db892 is the campaign's `bin/femorax`. The user submits `scripts/all_sites.slurm` (8 gh nodes, one site each).
