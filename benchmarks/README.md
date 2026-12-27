# Benchmarks

Performance is the top priority after correctness. Every change is checked against a
per-machine baseline, so slowdowns are caught at the change that causes them.

## Where and when

Benchmarks never block a commit and never run in `scripts/check.sh`. Performance is
measured on TACC only (Vista, Stampede3); laptop timings are not representative (thermal
throttling, weak FP64 on consumer GPUs). The suite still builds everywhere, and the
`bench.smoke` test runs it once on tiny models as a correctness check.

## Run on TACC

`benchmarks/run_all.sh` detects the machine (Vista or Stampede3) and the node type, loads
the modules, builds FemoraX in `build/tacc-<machine>-<node>`, runs the full suite on the
40^3, 64^3 and 96^3 soil columns, and writes `benchmarks/results/<machine>-<node>-<date>-
<commit>/` (`meta.json` with the commit, machine, node, CPU, GPU, modules and date, and one
result file per size). It submits no jobs.

```
# 1. Get a compute node (interactive):
idev -p gh-dev -N 1 -n 1 -t 01:00:00            # Vista Grace-Hopper (H200)
idev -p gg -N 1 -n 1 -t 01:00:00                # Vista Grace-Grace (CPU)
idev -p h100 -N 1 -n 1 -t 01:00:00              # Stampede3 H100 nodes
idev -p spr -N 1 -n 1 -t 01:00:00               # Stampede3 Sapphire Rapids (CPU)
# 2. Build and run (on the compute node, so the build targets its CPU and GPU):
cd $WORK/FemoraX
benchmarks/run_all.sh
benchmarks/run_all.sh --no-build --sizes "40 128" --reps 10   # rerun, other sizes

# 3. Compare with the baseline of the same machine and node type (or record one):
python3 benchmarks/check.py --no-build --preset tacc-vista-gh
python3 benchmarks/check.py --no-build --preset tacc-vista-gh --update-baseline
```

`femorax_bench --distorted` moves every node of the solid columns by up to a tenth of a brick (cases `<n>^3_distorted`): no
two bricks have the same shape, so each keeps its own stored geometry (docs/design.md, "Geometry cache").

Modules default to `gcc cuda cmake hdf5` (GPU nodes) or `gcc cmake hdf5` (CPU nodes);
override with `FEMORAX_MODULES="gcc/13.2.0 cuda/12.6 cmake hdf5"`. The configure step
downloads Kokkos and GoogleTest; if the compute node has no internet access, run
`benchmarks/run_all.sh --build-only` once on a login node first (it fetches the sources;
the build on the compute node then reuses them). Check the names with
`module spider` on the machine. Intel GPU (Stampede3 `pvc`) nodes are not supported yet.

`check.py` compares one run (40^3 by default) with `baselines/<host>-<cpu>-<space><threads>.json`
for the same machine; baselines are recorded on TACC only. It reports each case relative
to the machine state measured in the same run (below), and exits 1 when a gated case is
slower than the tolerance (default 10%), as information: nothing blocks a commit.

**Machine state.** The FP64 peak (`peak/fp64_fma`) and STREAM triad (`stream/triad`)
references run before and after the benchmarks; their mean time against the baseline is
the machine's state. Each benchmark's time is divided by the slowdown of its bounding
reference (peak for compute-bound, triad for memory-bound, from the roofline of the
baseline machine or the benchmark's declared `bound`), and the report shows the raw change
and the change relative to the reference ("vs ref"). A case over the tolerance is re-run
once, after a pause (`--cooldown`, default 30 s), next to freshly measured references.

Gated cases are the paths that run in production: each backend's default layout and its
deterministic form, and the default operator and solvers. Other variants are reported,
marked "not gated", because they decide the defaults.

## What is measured

For each benchmark, per call (a kernel launch) or per step (a whole time step):

- **time**: minimum, median and maximum over the timed runs, each bracketed by fences, so
  asynchronous device launches are timed completely;
- **achieved bandwidth**: `bytes / minimum time`, where `bytes` is the **compulsory
  traffic** counted from the data structures (every array the kernel must read or write,
  once). It is a model, not a hardware counter: it leaves out cache misses and
  write-allocate traffic, so a kernel near the triad bandwidth is close to the hardware
  limit;
- **%triad**: achieved bandwidth as a fraction of `stream/triad` on the same run, the
  practical memory-bandwidth ceiling of the machine. Bandwidth-bound kernels (most explicit
  FEM kernels) are judged by this number;
- **GFLOP/s**, when the benchmark counts its floating-point operations.

## Baselines (TACC only)

`baselines/<host>-<cpu>-<space><threads>.json`, one per TACC machine, node type and
backend, committed. A baseline is created on the first run on a new machine.

Update a baseline (`--update-baseline`) only:

- when a change makes things faster, or
- when a change is knowingly slower (more physics, a correctness fix), with the reason and
  the before/after numbers in the commit message.

Never update a baseline to make a regression disappear.

## Adding a benchmark

Every new kernel comes with its benchmark in the same change.

1. Write `bench_<area>.cpp` with a `register_<area>(Registry&, const Options&)` function
   that adds one `Benchmark` per case: a unique `group/case` name, `unit` (`call` or
   `step`), the compulsory `bytes` (and `flops`, `items` when known), and a `run`
   callable that launches the kernel once. Solver kernels live in `src/exec/`; reference
   kernels used only by benchmarks (STREAM, FP64 peak, timing) live in
   `benchmarks/kernels/`, the only benchmark code that uses Kokkos directly.
2. Declare the function in `harness.hpp`, call it in `bench_main.cpp`, and add the file to
   `CMakeLists.txt`.
3. Size the problem so its arrays do not fit in cache; give `--quick` a small size for the
   `bench.smoke` test.
4. Run `check.py --filter <group> --update-baseline` to add the new cases to the baseline.

Current:

- `stream/*`: copy and triad, the bandwidth reference.
- `solvers/dot`, `solvers/axpy`: the solver vector kernels on 2^25 entries (the
  deterministic chunked dot product, and axpy), judged by %triad.
- `solvers/spmv/<n>^3`: CSR y = A x on the n x n x n soil column's pattern (one thread
  per row), judged by %triad. Not gated: assembled operators exist only in tests; it is
  the reference for the matrix-free operator.
- `operator/<n>^3/<scatter>_<geometry>_<tangent>`: the matrix-free implicit operator
  y = K_eff x (stiffness, Rayleigh damping, consistent mass) in every scatter, geometry and
  tangent-source variant; the default is gated. Compare with `solvers/spmv/<n>^3`.
- `solvers/cg20/<n>^3`: 20 CG iterations with Jacobi on a Newmark step (dt = 1e-3) with
  the default operator: the implicit solver's cost per solve; `solvers/gmres20/<n>^3`, the
  same with GMRES(30), the cost of a non-symmetric stage; `solvers/cg20_chebyshev4/<n>^3`,
  CG with the degree-4 Chebyshev-Jacobi preconditioner.
- `explicit_force/<n>^3/<layout>_<scatter>[_ept<k>]`: stdBrick + ElasticIsotropic internal
  and Rayleigh damping force on an n x n x n Femora-style soil column (renumbering on), in
  every layout and scatter mode; team variants for each elements-per-team that fits the
  backend's scratch. The fastest variants per backend, element, material and batch size go into
  `InternalForce::Batch::choose` (`src/exec/internal_force_batch.hpp`), the default of a GPU run.
- `explicit_force_ssp/<n>^3/<variant>` and `operator_ssp/<n>^3/<variant>`: the same with
  SSPbrick (one integration point, lumped mass, the hourglass term `Kstab` from the element
  constants, cached with the geometry, or recomputed). FLOPs are not counted for SSPbrick
  yet (`bound` = compute). Laptop orientation, 40^3, gather scatter: explicit force cached
  11.9 ms (stdBrick 19.1 ms) on 8 threads, 1.67 ms (stdBrick 6.2 ms) on the RTX 3050 Ti;
  recomputed 47 ms / 10.7 ms (the stabilization's setup runs in every call); operator
  7.6 ms / 1.10 ms (stdBrick, consistent mass: 18.9 ms / 4.8 ms). Not baselines.
- `explicit_force_tet4/<n>^3/<variant>`, `explicit_force_tet10/...` and `explicit_force_<mat>_tet4|_tet10/<n>^3/<mix>/<variant>`:
  the same with the column's bricks cut into six tetrahedra each, so 6 n^3 elements (`--size 22`: 63,888) with one
  (tet4) or four (tet10) integration points. `operator_tet4/<n>^3/<variant>`, `operator_tet10/...`: the implicit operator on
  the same meshes, lumped mass, with the constant and with stored tangents.
- `explicit_force[_ssp|_tet4|_tet10]/<n>^3/stable_step`: the exact stable step, every element's stiffness formed and its
  largest eigenvalue found (24 x 24 for a brick, 12 x 12 and 30 x 30 for the tetrahedra): once an explicit stage, and at
  the periodic checks of materials without a cheap bound.
- `explicit_force_pdmy[_ssp]/<n>^3/<mix>/<variant>`: PressureDependMultiYield (dense below,
  loose above, plastic stage) under a shear field, `elastic` (no point yields), `mixed`
  (the upper part yields: 56% of the points) and `plastic` (every point), each reached in one
  call from the initial state, and `step`: one explicit step (2e-6 of shear) of a soil that was
  compressed (growing with depth) and sheared to 1e-3 in 140 committed steps. `step` is what a step
  of a run costs and the case to optimize for: PressureDependMultiYield02 and 03 split the 2e-3 of
  `plastic` into about 160 sub-increments (one per 1e-5 of octahedral shear), a run's step into one. `reverse` is the step back (a load reversal) and
  `unload` the third step back, an elastic step of a soil that has yielded (each call of `elastic` repeats the one
  switch to the material's own law). The gather
  variants, fused with cached and with recomputed geometry, and with the compacted plastic corrector
  (`src/exec/compacted_kernels.hpp`; cached). The run prints the number of plastic points per mix.
  Compulsory traffic adds the material state (committed read, trial written) and, for the
  compacted path, 48 doubles per point written and read, plus a flag and a list entry. The
  column's Rayleigh damping has betaK, so every point forms its tangent; `<mix>_alphaM` is the
  same case with alphaM only (a model damped by Uniform or mass damping alone), where no force
  reads the tangent (docs/design.md, "Material traits": why the kernels form it anyway).
- `explicit_force_<mat>[_ssp]/<n>^3/<mix>/<variant>`: the same cases for the soil materials of schema 1.22
  (`pdmy02`: PressureDependMultiYield02, a medium-dense sand below and a loose one above; `pdmy03`:
  PressureDependMultiYield03, the same sands with the contraction factor's parameters; `pimy`:
  PressureIndependMultiYield, the basin's clay below and a frictional soil above; `dp`: DruckerPrager, a
  cohesive sand with mixed hardening below and a frictional one above; `j2cyclic`: J2CyclicBoundingSurface, a stiff
  clay below and a soft one above, no predictor / corrector split; `manzari`: ManzariDafalias, Toyoura sand, dense
  below and loose above), each with its own dense and
  loose parameter sets (`bench_explicit.cpp`).
  Laptop orientation, 16^3 (32768 points for stdBrick), RTX 3050 Ti, fused team ept4
  against compacted team ept4: elastic 8.5 / 9.1 ms, mixed 18.3 / 22.3 ms, plastic
  34.1 / 40.3 ms; SSPbrick (flat or ept8) 1.9 / 1.8, 4.1 / 4.5, 5.5 / 6.3 ms. On this card
  the compacted path does not pay: the fused team layout already runs one thread per point,
  and compaction adds a scan, a count copied to the host, the per-point results and a
  second predictor pass in the corrector. CPU (8 threads): no gain either, as expected
  without warp divergence. The question for TACC is the H100/H200 balance. Not baselines.
- `explicit_force_shells/<n>^3/{quad,tri}`: shells alone, a wall of n x n^2 cells (0.3 m, elastic section, no damping, its
  base fixed), each cell a FourNodeShell (n^3) or two ThreeNodeShells (2 n^3). Equal shapes keep one stiffness; with
  `--distorted` every shell keeps its own. `operator_quad/<n>^3/<variant>`, `operator_tri/...`: the implicit operator on the
  same walls. Traffic: u, v, f, the maps, the kept stiffnesses (170 or 103 doubles each) and the gather's slots.
  `{quad,tri}_uniform`: with Uniform damping, whose filters are read and written in every evaluation: (filters + 2) times 18
  doubles a quad, 12 a triangle.
- `explicit_force_layered_shells/<m>^3/{quad,tri}_{uncracked,cracked,unloading}_{flat,team}` (m = n / 2 and n / 4): the same
  wall of reinforced concrete (eight layers of concrete, four of bars), a step of 1 % from a committed state, after one like it: before cracking,
  further along it after cracking, and back; one thread per shell (`flat`) or a team per shell whose vector lanes share the
  layers (`team`). Traffic adds the state, committed read and trial written: 10 doubles per layer and point (16 layers, the size
  class), 8 per point, and the quads' 4 internal modes. `..._uniform_{flat,team}`: with Uniform damping.
  `{quad,tri}_steel_{elastic,yielding,unloading}_{flat,team}`: a 40 mm steel plate instead (eight layers of PlasticSteel).
- `explicit_force_cables/<n>^3/{3dof,6dof}`: n x n chains of n cables under tension, masses on their nodes, a step from a
  committed state. Traffic: u, the coordinates, v when alphaM acts, f, the maps, the gather's slots.
- `explicit_force_links/<n>^3/{3dof,6dof}`: the same chains of links of zero length, each three springs (elastic, friction,
  yielding) on 3-DOF nodes and three elastic ones more on 6-DOF nodes. Traffic adds the springs' state, committed read and
  trial written: 10 doubles a direction.
- `solved_contacts/<m>^2/{host,team,range}` (m = n / 6, n, 4 n): one solve of five sweeps of (m + 1)^2 contacts solved in the step
  (docs/design.md), a slab of bricks standing on a layer of bricks shifted against it: on one host thread, on one team of threads
  in one launch, or a launch a part. Traffic: the contacts' terms and forces and the equations' entries, once a sweep.
- `operator_disp_beam/<n>^3/<variant>`, `operator_force_beam/...`: the implicit operator on n^3 beams alone (elastic section;
  the beams of `explicit_force_beams`), their stiffness recomputed at every application or stored.
- `explicit_force_beams/<n>^3/{disp,force}`: beams alone, n x n vertical cantilevers of n
  elements each (elastic section, PDelta, their own lumped mass, no damping): `disp` is
  dispBeamColumn with 3 Gauss-Legendre points, `force` forceBeamColumn with 5 Lobatto points
  (one element iteration for the elastic section). Traffic: u, v, f, the maps (2 nodes, 12
  equations, 1 parameter index), the coordinates (beams recompute their geometry), the
  gather's slots and the force beam's point state (committed read, trial written); `bound` =
  compute (64,000 beams fit in the caches). Vista gh, 40^3 (64,000 beams), 2026-11-21, not in
  the baseline yet: H200 `disp` 22 us, `force` 407 us (undamped stdBrick, 64,000 elements:
  99 us); Grace, 72 threads: 102 us and 958 us (stdBrick 769 us). The force beam costs 9
  (CPU) to 19 (GPU) displacement beams: its update from the committed state forms and
  inverts the 6 x 6 flexibility and reads and writes 5 points' state, the first candidate if
  a model with many force beams shows it.
- `explicit_force_fiber_beams/<m>^3/{disp,force}_<nf>_{flat,team}` (m = n / 2 and n / 4): the
  same cantilevers with a reinforced-concrete fiber section of `nf` fibers (Concrete02 and eight
  Steel01 bars; 32: the size class 32, 100: the class 128), in both layouts: `flat` (one thread per
  element) and `team` (a team per element, its vector lanes over the fibers:
  `ForceSettings::fibers`); `bound` = compute. Traffic adds the fiber state (10 doubles per fiber
  and point; committed read, trial written). Vista gh, H200, 2026-11-22 (not in the baseline yet),
  us per call, flat / team: 1,000 beams: displacement beam 175 / 50 (32 fibers) and 550 / 104
  (100), force beam 1,684 / 700 and 5,714 / 1,475; 8,000 beams: 256 / 311, 820 / 785, 2,212 /
  4,276, 7,593 / 9,249; the full table from 343 to 27,000 beams is in docs/design.md ("Fiber
  sections", step 7): the lanes win below about 3,000 (32 fibers) to 8,000 (100 fibers) beams,
  which is what `FiberLayout::Auto` takes. Vista gg, 144 Grace threads, 8,000 beams, one thread
  per element: displacement beam 148 us and 373 us, force beam 643 us and 2,129 us: faster than
  the H200 for fiber beams at this size (docs/design.md lists the candidates).
  After the first two GPU fixes (one pass over the fibers; the fiber state contiguous per
  point on devices; docs/design.md), H200, team: 1,000 beams: 37 / 84 us (displacement beam, 32 /
  100 fibers) and 486 / 729 us (force beam); 8,000 beams: 217 / 548 us and 2,977 / 4,425 us. This
  gh node's 72 Grace threads, flat: 1,000 beams 40 / 79 us and 142 / 349 us; 8,000 beams 358 / 869 us
  and 1,103 / 3,288 us.
  Since 2026-11-22 the beam benchmarks time a step from a committed state at a new displacement
  (before: a fresh state at every call), so later numbers are not comparable with those above:
  H200, team, 1,000 force beams 374 / 447 us (32 / 100 fibers), 8,000: 2,508 / 2,676 us.
- `explicit_force_pile_springs/<n>^3/{soil,springs}`: the undamped soil column alone and with a
  0.6 m pile every 4 bricks (in plan) down half its depth, joined by the pile-soil spring
  (docs/design.md, "Embedded piles"; elastic soil, no sliders): the default force evaluation
  (expand the shadows' slots, the soil, the beams and the springs, contract). Traffic: the soil's
  (bound memory), so the piles' cost shows as a lower bandwidth. The setup's time and the number of
  patch problems it solved are printed at registration; the setup runs only when the filter asks
  for these benchmarks. Vista gg, 2026-11-27, 40^3 with 100 piles of 21 nodes (one patch problem
  solved, the other 99 reused; setup 4.7 s), us per call, soil / springs: 1 thread 37,387 /
  38,795 (+3.8 %), 16 threads 2,504 / 2,996 (+18 %), 144 threads 348 / 561 (+61 %). The piles' work
  is small but does not spread over many threads (100 spring elements, one thread each, and the
  slots' expand and contract): the candidate if a model with piles shows it. Not in the baseline.

Outside the registry (a program of its own, because it needs several processes):

- `femorax_bench_pieces <n> [explicit steps] [implicit steps]` (`bench_pieces.cpp`, the MPI build;
  `mpiexec -n P`): an n^3 elastic column cut into one piece per process (docs/design.md, "Multi-node:
  the plan"), an ExplicitDifference stage at half the stable step, then Newmark with Newton and CG at
  four times that step; one JSON line with the time per step of each stage (the time loop's wall
  time, the border exchange and the reductions included), Newton and CG iterations, compile and
  setup time. Strong scaling: one n on 1, 2, 4, ... processes with the same cores in all; weak
  scaling: n^3 / P fixed. The exchange's compulsory traffic is 2 x 8 bytes per shared equation and
  neighbour each way per force evaluation, small next to the elements'. Not in the baseline (no
  multi-process baseline yet). `scripts/vista_two_node_check.sbatch` runs it on two gh nodes.

Planned: the explicit step (time per step and DOFs per second) and the recorders' per-step
cost.
