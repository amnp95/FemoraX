# FemoraX design

## Purpose and scope

- FemoraX reads a model exported by Femora and runs the whole analysis on the GPU,
  or on the CPU through the same Kokkos code.
- Correct physics first, verified against analytical solutions, manufactured solutions
  and published benchmarks. OpenSees is where the first formulations come from and the
  main cross-check: FemoraX matches it where OpenSees is correct, and deviates deliberately,
  with the reason and the evidence in `docs/deviations.md`, where we know better (bug
  fixes, better algorithms, new elements and materials). FemoraX is its own solver.
- Scope is what Femora can emit, not all of OpenSees. The list is at the end of this file.
- Arbitrary Tcl (Femora's `model.actions.tcl`) is not supported. The reader rejects it.

## Architecture

Host side, once per analysis stage:

1. Read the model file.
2. Number DOFs, folding `fix`, `equalDOF` and the laminar boundary into the numbering
   (slave DOFs map to their master's equation; fixed DOFs map to -1). Any number of DOFs
   per node, and element-owned DOFs (see "DOF numbering").
3. Group elements into batches by (element type, material type).
4. Renumber nodes and elements for memory locality (RCM or a space-filling curve).
5. Build the per-element equation maps (no global sparsity pattern: matrix-free).
6. Allocate device memory for all state.

Device side, every Newton iteration:

1. State determination: one kernel per batch computes stress, internal force and the
   residual (and stores the Gauss-point tangent when the operator uses stored tangents).
2. Linear solve with the matrix-free operator: each CG iteration applies `K_eff v`
   element by element (no global matrix).
4. Update displacements; compute the convergence norm (one scalar returns to the host).
5. On convergence: commit state (swap buffers), copy recorder data asynchronously.

## Three code layers

1. **Physics** (`src/physics/`): element and material math as framework-free functions.
   This is most of the code and must outlive any framework choice.
2. **Launch** (`src/exec/`): Kokkos `parallel_for`, Views and Graphs that apply the physics
   functions over batches. Small and replaceable.
3. **Native** (`src/native/`): CUDA or HIP versions of a kernel, only when profiling shows
   the portable kernel losing real time.

The solvers (`src/solvers/`) are launch-layer code too: Kokkos is allowed there, and only
there besides `src/exec/` (CLAUDE.md rule 3).

## Data layout

- Structure of arrays for everything indexed by element, Gauss point or node.
- Material state is double-buffered: committed and trial.
  `commitState` = swap the two buffers, `revertToLastCommit` = copy committed into trial.
  This keeps OpenSees semantics, so retry-with-smaller-step algorithms work unchanged.
- State size is fixed per batch (for example, the maximum number of yield surfaces in a
  PressureDependMultiYield batch).

## Element and material contract

Adding an element is one header in `src/physics/elements/` plus one line in
`src/exec/element_registry.hpp`. Adding a material is the same with
`src/physics/materials/` and `src/exec/material_registry.hpp`. The concepts in
`src/physics/contracts.hpp` check every entry at compile time, so a missing or inconsistent
trait is a compile error, not a runtime surprise.

### Element traits

Every size is a compile-time constant, so the launch layer and the compiler see fixed-size
local arrays.

| Trait | Meaning |
|---|---|
| `NDM` | spatial dimension of the node coordinates the element reads |
| `NNODE` | number of nodes |
| `NODE_NDF` | `std::array<int, NNODE>`: DOFs per node, node by node (3 for a brick, 6 for a 3D beam, 4 at the corner nodes of a u-p element, 9 or more for PML) |
| `NEXTRA` | DOFs the element owns that belong to no node (0 for most elements) |
| `NDOF` | `sum(NODE_NDF) + NEXTRA`; checked by the concept |
| `NGP` | integration points |
| `NSTATE` | doubles of history state per element (material state at every point plus element state) |
| `MASS` | `Consistent`, `Lumped` or `Selectable` (chosen per element group, as stdBrick's `-lumped`) |
| `EXPLICIT` | whether the element may appear in an explicit stage (needs a lumped mass and `critical_dt`) |
| `GEOMETRY_CACHEABLE` | whether its geometry (shape-function derivatives, det J) may be computed once and reused: true only for small-strain elements. Large-deformation or corotational elements must recompute or update it |
| `MATERIAL_KIND` | which material contract it calls (`NDMaterial3D`, `NDMaterialPlaneStrain`, `Uniaxial`, `Section...`) |
| `Params` | plain struct: material `Params` plus element data (body force, mass type, ...) |

Element DOF order is the OpenSees order: node 0's DOFs, node 1's DOFs, ..., then the extra
DOFs.

```cpp
template <class Mat>
struct StdBrick {
  static constexpr int NDM = 3, NNODE = 8, NEXTRA = 0, NGP = 8;
  static constexpr std::array<int, NNODE> NODE_NDF = {3, 3, 3, 3, 3, 3, 3, 3};
  static constexpr int NDOF = 24;
  static constexpr int NSTATE = NGP * Mat::NSTATE;
  static constexpr MassType MASS = MassType::Selectable;
  static constexpr bool EXPLICIT = true;
  static constexpr MaterialKind MATERIAL_KIND = MaterialKind::NDMaterial3D;
  struct Params { typename Mat::Params mat; double b[3]; MassType mass; };

  // Internal force plus all four Rayleigh damping forces of this element
  //   fe = f_int(ue) + alphaM*Me*ve + (betaK*Kt + betaKinit*K0 + betaKcomm*Kc)*ve,
  // the same as OpenSees getResistingForce + getRayleighDampingForces.
  // WantK = false is the explicit path: Ke is never formed (pass nullptr).
  template <bool WantK>
  FEMORAX_HD static void compute(const Params& p, const Rayleigh& damp,
                                 const double xe[NNODE][NDM], const double ue[NDOF],
                                 const double ve[NDOF],
                                 const double* committed, double* trial,
                                 double fe[NDOF], double (*Ke)[NDOF]);

  // Me as a diagonal (lumped) or a full matrix (consistent), per p.mass.
  FEMORAX_HD static void mass(const Params& p, const double xe[NNODE][NDM], double* Me);

  // Upper bound of the element's largest eigenvalue omega^2 of K*phi = omega^2*M*phi with the
  // lumped mass. The element eigenvalue theorem makes the largest element value an upper
  // bound for the assembled model.
  FEMORAX_HD static double max_omega_sq(const Params& p, const double xe[NNODE][NDM],
                                        const double* committed);

  // Stable step for this element under the given scheme and damping (see "Stable time step").
  FEMORAX_HD static double critical_dt(const Params& p, const Rayleigh& damp,
                                       ExplicitScheme scheme,
                                       const double xe[NNODE][NDM], const double* committed);
};
```

Most elements implement `critical_dt` as one call to the shared
`physics/explicit_stability.hpp` helper with their `max_omega_sq`.

### Material traits

```cpp
struct ElasticIsotropic {
  static constexpr MaterialKind KIND = MaterialKind::NDMaterial3D;
  static constexpr int NSTRAIN = 6;   // OpenSees order: 11 22 33 12 23 31, engineering shear
  static constexpr int NSTATE = 0;    // doubles of history per integration point
  struct Params { double E, nu, rho; };
  // Same math as setTrialStrain + getStress + getTangent.
  FEMORAX_HD static void update(const Params& p, const double* committed, double* trial,
                                const double eps[NSTRAIN],
                                double sig[NSTRAIN], double D[NSTRAIN][NSTRAIN]);
  // getInitialTangent, for betaKinit damping.
  FEMORAX_HD static void initial_tangent(const Params& p, double D[NSTRAIN][NSTRAIN]);
  FEMORAX_HD static double density(const Params& p);
};
```

The committed tangent that `betaKcomm` damping needs comes from `update` at the committed
state, or from a stored copy when the material is expensive; the material decides. An
optional `stability_tangent(p, committed, D)` gives the stable step its tangent ("Stable
time step"); without it the committed tangent serves.

An explicit force reads no tangent unless stiffness-proportional damping acts, yet every kernel
has the material form it. Skipping it was measured and dropped (2026-12-23, H200, the eight soil
materials, `explicit_force_<mat>/40^3/<mix>[_alphaM]`): a tangent formed under a run-time flag
grows a large kernel's stack by about 288 bytes per thread (36 doubles), in the fused kernels when
the material skips it (the fused stdBrick kernel with PDMY 14 % slower with betaK) and in the
compacted path's `Replay` when only the stored tangent is skipped (1-3 % slower with betaK);
without betaK the gain was at most 3 % on the fused kernels and 3-11 % on the compacted path,
which is the slower variant in most of those cases. A compile-time choice (a kernel per damping
kind) would avoid the stack but doubles the force kernels' instantiations.

### Registration

`src/compile/registry.hpp` is the one place that maps model types onto physics types:

```cpp
struct StdBrickEntry {                     // the element's adapter
  template <class Mat> using Element = StdBrick<Mat>;
  static constexpr io::ElementType type = io::ElementType::StdBrick;
  template <class Mat>
  static typename Element<Mat>::Params params(const io::ElementGroup&, const typename Mat::Params&);
};
using Elements  = TypeList<StdBrickEntry>;          // one line per element
using Materials = TypeList<ElasticIsotropicEntry>;  // one line per material
```

Adding an element is its physics header, its adapter (model data to `Params`) and one line
in the list. Batches are built for every registered pair whose material kinds match; the
compile step (batches, lumped mass, parameter sets stored as the element's own `Params`)
and the kernels (`src/exec/element_kernels.hpp`: every layout x scatter x geometry, generic
over the element) are generic over the entries. A pair that is not registered is an
unsupported component.

### Element-level terms and element constants

Most elements are sums over integration points of `B^T D B` and point masses. Some also have
a stiffness of their own: SSPbrick's hourglass stabilization `Kstab`, later beams' element
matrices and interface elements. The contract has an optional part for them
(`ElementTermElement` in `contracts.hpp`), used by every kernel generically:

- **Element constants:** `NCONST` doubles per element, built once from the coordinates and
  the parameters by `element_constants(p, xl, c)`. They live in the element-constants array
  (per element, memory contract rule 2), built together with the geometry cache;
  without the cache every kernel recomputes them with the same function, so both paths give
  the same bits. The element's geometry sources carry them (`geometry.constants()`), made
  by the element's own factories `recomputed_geometry(xl, p)` and `cached_geometry(g, c)`.
- **The term `K_el v` without forming `K_el`** (performance rule 3a): an element-wide
  reduction `element_term_reduce(p, c, v, z)` (`NTERM` values; for SSPbrick `z = interior *
  (Mben v)`, 12 values) and a per-node expansion `element_term_node(p, c, z, j, out)`, so the
  reduction runs once per element and the nodes split across lanes. `element_term_entry(p, c,
  a, b)` gives single entries for diagonals (Jacobi) and test references.
- **Semantics:** `K_el` is constant and part of the current, initial and committed
  stiffness alike, so every stiffness-proportional damping term includes it
  (`physics/common/element_term.hpp`). An element whose initial stiffness is its tangent
  (`INITIAL_STIFFNESS_IS_TANGENT`, as SSPbrick's `getInitialStiff`) uses `D_t` for
  `betaKinit`.
- **Where it enters:** the force (the element's `compute` starts from `K_el u` and the
  damping from `(betaK + betaKinit + betaKcomm) K_el v`, then adds the point terms; the team
  layout writes the same initial values in an extra stage), the matrix-free operator and its
  diagonal (`cK + cC (betaK + betaKinit + betaKcomm)` times `K_el`), the stable step, and the
  host reference assembly of the tests.

Adding SSPbrick took its physics header, its registry adapter and list entry, and this
generic extension (written once for every later element that needs it).

## DOF numbering

Nothing assumes a fixed number of DOFs per node.

1. **DOF space.** Each node has `ndf[node]` DOFs, read from `/nodes`. Each element's
   `NODE_NDF[i]` must equal the `ndf` of its node `i` (as in OpenSees), checked when the
   model is read. Node DOFs are numbered by a prefix sum, `dof_offset[node]`, so node `n`'s
   DOF `d` is `dof_offset[n] + d`. Elements with `NEXTRA > 0` get their DOFs after all node
   DOFs, through `extra_offset[element]`.
2. **Constraints.** `equalDOF` (and the laminar boundary, which Femora writes as equalDOF
   pairs) joins DOFs in a union-find over DOF ids. Each DOF named in a constraint must exist
   on both nodes. `fix` marks DOFs; if any DOF of a joined group is fixed, the whole group is
   fixed. The result is checked against an emulation of OpenSees' Transformation handler;
   patterns that OpenSees silently mishandles are refused (docs/deviations.md,
   "Constraint handling"). `src/compile/dof_numbering.cpp`.
3. **Equations.** Each surviving group gets one equation, numbered deterministically (in
   order of the group's lowest DOF id after renumbering). The result is `eq[dof]`, with -1
   for fixed DOFs.
4. **Element maps.** Every batch stores, per element, its `NDOF` equation numbers
   (`int32`, structure of arrays `[k * nelem + e]`), built from `NODE_NDF` and the
   offsets. The launch layer never computes DOF positions on the fly.
5. **Lumped mass and loads** sum through the same maps, so a slave's mass lands on its
   master's equation and fixed DOFs drop out.

Indices are 32-bit (nodes, elements, DOFs, equations, map entries). A count that can pass
2^31 (the nonzeros of a large stiffness matrix) uses 64-bit row offsets; the compile step
checks this.

## Stable time step

Each explicit scheme has its own stability limit for a mode with frequency `omega` and
Rayleigh damping. With `alpha = alphaM` and
`beta = betaK + betaKinit + betaKcomm` (conservative: all stiffness terms at the largest
`omega`):

- **ExplicitDifference** (OpenSees; damping uses the half-step velocity, so it is lagged).
  For one mode the update has trace `2 - W^2 - 2*xi*W` and determinant `1 - 2*xi*W`, with
  `W = omega*dt`. Stability requires `W^2 + 4*xi*W <= 4`. With
  `xi = alpha/(2*omega) + beta*omega/2` this is
  `omega^2*dt^2 + 2*(alpha + beta*omega^2)*dt - 4 <= 0`, so

  `dt_crit = (sqrt(c^2 + 4*omega^2) - c) / omega^2`, with `c = alpha + beta*omega^2`.

  Without damping this is `2/omega`. Stiffness-proportional damping lowers it, which
  matters for soil columns with `betaK` damping on fine meshes.
- **CentralDifference** (OpenSees; damping is centred and implicit). The limit is
  `omega*dt <= 2`, unaffected by damping. In milestone 1a only the diagonal case
  (lumped mass, `alphaM` only) is accepted; the general case needs the solver (1b).

`omega^2` is the largest `max_omega_sq` over all elements, a min-reduction of
`critical_dt` gives the stage's stable step, and both are checked at the start of each
explicit stage. A step above `dt_crit` stops the run with the two values and the element
that sets the limit; `allow_unstable_dt` turns the stop into a warning. When a material
has history, the step is re-checked every `stable_step_check_interval` steps (100 by
default, `exec::RunOptions`): a limit below `dt` stops the run with the step, the time, the
new limit and the one at the start of the stage (with `allow_unstable_dt`, one warning per
stage), and the stage summary reports the smallest limit seen. The element's `omega^2`
reads the material's stability tangent (`stability_tangent` in `contracts.hpp`, optional;
the committed tangent when absent): the stiffest response the next step can show. An
elastoplastic tangent is softer than the elastic unloading stiffness and would overstate
the step, so PressureDependMultiYield gives its elastic moduli at the committed
confinement (reference moduli times `getModulusFactor` of the committed stress). Tests run
a single mode and a column just below and just above `dt_crit` for both schemes, with and
without each damping term.

**The periodic re-check, made cheap (2026-11-12).** The exact check builds each element's
24 x 24 stiffness and solves its eigenproblem (about 110 ms for the 46,080-element basin on a
112-core spr node, against 1.3 ms for a force evaluation), so re-checking every 100 steps
doubled the step time of plastic models. Two rules make it cheap without ever overstating
the step:
- Only batches whose stable step can change are re-checked (`stability_may_change` in
  `contracts.hpp`: a material without state cannot, and a material declares
  `STABILITY_CONSTANT` when its stable tangent is fixed despite state; Uniform damping on
  ElasticIsotropic is). The others keep the value from the start of the stage.
- A material whose stability tangent is a fixed reference times one factor per point
  (`ScaledStability`: PressureDependMultiYield, PressureIndependMultiYield and the damped
  wrapper of either) lets elements bound their omega^2 from the factors alone: at the start
  of each explicit stage every element stores reference eigenvalues
  (`max_omega_sq_reference`), and each re-check only reads its points' factors
  (`max_omega_sq_bound`). stdBrick: the largest factor times the reference (exact when every
  point has the same factor). SSPbrick (with its constant Kstab): the eigenvalue at 5
  factors, 0 and half to twice the point's own at the start of the stage, interpolated
  linearly, an upper bound because the eigenvalue is convex in the factor (13 fixed factors
  from 0.25 to 16 until 2026-12-24). The bound is never below the true value; when it puts the step below
  `dt`, the exact check decides, so a run stops only when the stable step itself is below
  `dt`. The stage summary's smallest limit is the bound's (within about 1 % of the exact one
  on the test columns).

The eigenproblem itself was solved by Jacobi rotations until 2026-12-23. It is now reduced to tridiagonal
form and its largest eigenvalue found by bisection, from above (`max_eigenvalue_lower`: the same value within
1e-14, 24 to 41 times less time), and SSPbrick's 13 matrices are combined from two parts formed once: 1,681 to
59 us per element on a Grace core for SSPbrick's reference values, 125 to 8 us for stdBrick's. In a run of a
million plastic SSPbricks on the H200 (gravity, 274 steps) that table and three exact checks were 29 of
34 s of GPU time.

The exact check solves only the elements that can set the step (2026-12-24, `min_critical_dt_selected`). An
element's bound is never above its own step, so (1) the own steps of the elements whose bound is within 0.1 % of the
lowest give a step m that is the answer or above it, and (2) of the others only those with a bound below m can lower
it. The value is that of the check over every element (test `TheStableStepBoundNeverOverstatesTheStep`).
With the smaller table (5 eigenvalues an element, not 13) it takes the run of a million plastic SSPbricks (2,279
shaking steps, its step shortened 9 times) from 11.3 to 10.3 s, the shaking from 1.90 to 1.71 ms a step, with the same
output bit for bit.

## Element kernels

Applies from the stdBrick kernel on. The goal is that every element runs in the thread
layout that is fastest for it on each backend, with the physics written once.

### Pointwise physics functions

Each element exposes its work at one integration point as separate physics functions, in
the style of libCEED's pointwise QFunctions. The whole-element `compute` is built from
them, so the one-thread-per-element path and the team paths run the same arithmetic.

```cpp
template <class Mat>
struct StdBrick {
  struct PointShape { double shp[4][8]; double dvol; };  // dN/dx, dN/dy, dN/dz, N; w*det(J)
  // Shape functions of point gp (OpenSees order gp = 4i + 2j + k) from coordinates xl[3][8].
  FEMORAX_HD static void point_geometry(const double xl[3][8], int gp, PointShape& s);
  // B u: strain from nodal displacements, or strain rate from nodal velocities.
  FEMORAX_HD static void point_strain(const PointShape& s, const double u[NDOF],
                                      double strain[6]);
  // This point's share of node j's force: B_j^T (stress * dvol).
  FEMORAX_HD static void point_node_force(const PointShape& s, const double stress[6],
                                          int j, double fj[3]);
  // This point's body force at node j, component q: dvol * b[q] * N_j.
  FEMORAX_HD static double point_body_force(const Params& p, const PointShape& s, int j, int q);
  // This point's share of the 3x3 block of node pair (J, K): B_J^T (D * dvol) B_K.
  FEMORAX_HD static void point_block_tangent(const PointShape& s, const double (*D)[6],
                                             int J, int K, double KJK[3][3]);
};
```

The material update sits between `point_strain` and `point_node_force` (in `compute`, or
in the launch layer's point threads). Stiffness-proportional damping is a damping stress
`(betaK*Dt + betaKinit*D0 + betaKcomm*Dc) * strain_rate` pushed through
`point_node_force`; mass-proportional damping is `alphaM * N_j * dvol * rho * v` per point
(consistent: v interpolated at the point; lumped: the node's own v). The `PointwiseElement`
concept in `contracts.hpp` checks these functions.

### Thread layouts

The launch layer offers several layouts per element; each is one fused
gather-compute-scatter kernel.

- **Explicit stdBrick, team layout:** a team of 8 threads per element, one per Gauss point,
  and several elements per team (for example 4 elements = 32 threads). Each thread does
  `point_geometry` and `point_update`; the element's force is reduced over its 8 points in
  team scratch (shared) memory in a fixed order; then one scatter per node.
- **Explicit stdBrick, flat layout:** one thread per element runs the whole element.
- **SSPbrick** (one integration point): one thread per element.
- **Implicit assembly:** never hold the full 24x24 tangent in one thread. A team per element
  first runs `point_update` for every point (stress and `D` into scratch memory), then its
  threads compute the 64 node-pair 3x3 blocks in parallel (`point_block_tangent` summed
  over the points) and scatter each block directly through the assembly map. The force is
  reduced as in the explicit team layout.

Reductions within a team use a fixed order, and the team layout reduces in the same order
as the flat one, so all layouts give the same bits on a given backend (tested on OpenMP and
CUDA). Across backends results agree to rounding only: nvcc fuses multiply-adds
(`--fmad=true`), the host compiler does not (GCC with `-std=c++20` does not contract), so GPU
results are verified against host references and OpenSees at a documented tolerance.

### Settings, defaults and auto-tune

Everything above the kernels (the time loop, future elements and materials) asks for forces
through one interface, `ExplicitForce::compute(ForceSettings)`, with layout, scatter,
elements per team and geometry mode as settings. No code assumes a variant; every variant
stays in the code, the tests and the benchmarks.

- **The default** (`default_force_settings`) leaves the layout and the geometry source to each batch
  (`Layout::Auto`, `Geometry::Auto`; `InternalForce::Batch::choose`), a rule of its element,
  material and size measured by benchmark, never a timing, so a model gives the same bits in
  every run. CPUs: one thread per element, cached geometry. GPUs: one thread per element, but a
  team per element (a thread per Gauss point) for batches of elements with several points too
  small to fill the device (`exec::team_share`; stdBrick: at most a 24th of its threads in elements
  with a history material, a 64th without, 11,264 and 4,224 on an H200; the 10-node tetrahedron a
  16th, 16,896, and never without history); cached geometry, except stdBrick with a material
  without history, whose 200 stored values take longer to read than its 24 coordinates to work out.
  A rule changes only with benchmark numbers in the commit message.
- **Auto-tune** (`exec::autotune`) times every valid variant on the actual model and hardware at
  startup and returns the fastest: CPU backends only, where every variant gives the same bits. On
  GPUs the kernels of two layouts, and of cached and recomputed geometry, differ in the last bit,
  and a choice by timing could change from run to run.
- **Scatter modes:** atomic (production); colored (one launch per color); gather (each
  element writes its 24 values to its own slots in locality order, then each equation adds
  its slots in a fixed precomputed order). Colored and gather are deterministic. Elements
  are never sorted globally by color: production needs the locality order. If coloring
  stays needed, the compile step uses color order only for deterministic runs.

### Geometry cache

- The recompute path is permanent. Cached geometry (25 doubles per Gauss point, 1.6 KB per
  stdBrick; SSPbrick: 33 doubles at its one point plus 110 element constants, 1.1 KB) is
  used only for elements with `GEOMETRY_CACHEABLE`, and only if it fits: with
  `GeometryCache::Auto` the cache is built when the model, the cache and the work vectors
  fit in 80% of the device's free memory (`exec::device_free_memory_bytes`). Otherwise
  `Geometry::Cached` falls back to recomputing, with the same bits on host backends; on
  GPUs the two are different kernel instantiations, which nvcc may contract differently
  (seen with PressureIndependMultiYield on SSPbrick: last bits).
- **One row per shape (2026-12-24).** The geometry of a small-strain element depends only on where its nodes lie relative
  to each other, and most meshes repeat a few shapes: of Femora's website models, the basin's 46,080 bricks have one a
  layer, the two-pile bent's 18,900 have 3, the laterally loaded pile's graded 6,400 have 64. The compile step finds them
  (`compile/shapes.hpp`: the nodes' offsets from the first node, equal within the coordinates' own rounding; the parameter
  set too where the values depend on it, SSPbrick's element constants), the launch layer stores each shape's geometry once
  and gives every element its row (`kernels::StoredGeometry`, which every kernel reads through). Not shared when more than
  half of the elements would keep a shape of their own. With 16 elements a shape or more, a device reads stdBrick's stored
  geometry even where it would otherwise recompute it. The most this could gain had been measured first, with every
  element reading the same 32's, and it gains that. H200, 64,000 bricks, us, before and after (stdBrick / SSPbrick):

  | kernel | stdBrick | SSPbrick |
  |---|---|---|
  | elastic force | 69.5 -> 59.9 | 59.2 -> 36.4 |
  | PDMY step | 646 -> 577 | 152 -> 134 |
  | PIMY step | 410 -> 340 | 96.9 -> 77.7 |
  | DruckerPrager step | 276 -> 207 | 87.7 -> 66.1 |
  | ManzariDafalias step | 540 -> 468 | 114 -> 95.5 |
  | implicit operator, constant tangent | 80.9 -> 69.6 | 76.0 -> 51.3 |
  | implicit operator, stored tangents | 107 -> 97.1 | |

  A million plastic PDMY SSPbricks: 1.71 -> 1.40 ms a step of shaking, the whole run 10.4 -> 8.2 s, 5.98 -> 4.84 GB of
  device memory, the same output bit for bit. On a mesh without two equal bricks (`femorax_bench --distorted`) every
  kernel keeps its time (within 1.5 %, ManzariDafalias in stdBrick 3 % less).

  Hosts keep OpenSees' bits, so their elements share a row only where all its computed values are equal
  (`kernels::share_equal_rows`: the rows formed as before, hashed, and cut to the different ones when there are at least 16
  elements a row). SSPbrick forms its geometry from sums of coordinates, exact on a mesh of whole or half metres, and shares
  there; a mesh of 0.3 m bricks may keep its own rows. 72 Grace cores, 64,000 bricks, us a step: SSPbrick elastic 410 -> 345,
  PDMY 985 -> 906, PIMY 762 -> 660, DruckerPrager 624 -> 543, ManzariDafalias 1,036 -> 959; stdBrick 0 to 6 % less. A run of
  216,000 plastic PDMY SSPbricks, whose own rows (250 MB) no longer fit in the caches: 5.1 -> 3.6 ms a step of shaking, the
  whole run 8.6 -> 5.3 s, the same output files bit for bit. The memory estimate before a run counts every element's
  geometry there, an upper bound (`test_memory_estimate`).

### What costs time in the soil kernels on a GPU (2026-12-23, H200)

Found with hardware counters and stall samples (ncu), each fixed on its own and measured
(`explicit_force_<mat>[_ssp]/40^3/{step,reverse,unload}`, 64,000 bricks; the commits have the numbers).
PDMY's explicit step went from 2,480 to about 650 us in stdBrick and from 450 to 153 us in SSPbrick; a run of a
million plastic PDMY SSPbricks (gravity, 2,279 steps of shaking) from 122 to 8.2 s, a step of its shaking from 20.97
to 1.40 ms (2026-12-24, the geometry per shape included).

- **History copied for nothing.** A trial buffer must hold what the next commit keeps, but most of
  a multi-yield point's state does not change in a step. The state names what differs from the
  committed buffer (`STATE::GEN`, `STATE::MOVED`), and only those yield surfaces are copied.
- **Registers.** What is live across the material's update goes to the thread's stack and back.
  Whatever needs the shape functions (strain, strain rate) is computed before the update and the
  shape is read from the cache again after it (`kReadShapeAgain`): cheaper than keeping 30 doubles.
- **Division.** A GPU has no double division: each one tests its numerator, and a zero (a stress
  component often is) goes through a slow routine that was 16 % of the instructions executed.
  Tensors divided by one number use `Divisor` (one reciprocal, each quotient corrected).
- **Two sums per node.** The element kept the internal and the damping force apart (48 values on the thread's
  stack, read and written at every point) and pushed the stress and the damping stress through B^T one after
  the other. Devices add the two stresses first and keep one sum (`force_sum.hpp`): 4 to 34 % off every
  explicit kernel. Hosts keep OpenSees' order, and its bits.
- **The gather's long rows.** An equation tied along the sides of a laminar box has up to 632 slots; one
  thread summing them set the gather's time (87 us of every step, 15 after). `SlotGather` splits
  them into chunks on devices and adds the chunks in order.
- **The wrong thread layout and memory order**, the largest factor for elastic bricks ("Settings,
  defaults and auto-tune", memory contract rule 2), and an address computed for every value: with the blocks'
  constant distances (rule 2) a soil's step is 1 to 17 % shorter, except in stdBrick with DruckerPrager and
  ManzariDafalias (4 % longer; their updates, rewritten next, won it back, but ManzariDafalias' elastic steps stayed
  9 % longer until the geometry was stored once per shape: 344 -> 264 us).

Tried and dropped, no gain or a loss: skipping the tangent under a run-time flag (above), square roots in
place of powers with exponent 0.5, a gather that reads 8 or 16 slots at once, limits on the
registers, the plastic update as a function of its own (not inlined: elastic steps up to 20 % faster with
ManzariDafalias, plastic ones 10 % slower; with PDMY 2.5 times slower). On CPUs a copy of a benchmark binary can land in memory so that its kernel waits for its own
instructions (up to 5 times slower, about one copy in five, on Grace): compare medians over
several fresh copies.

### Later

- **Matrix-free operator:** now the implicit path itself ("Linear solvers").
- **libCEED comparison:** implement elastic stdBrick in libCEED as a speed benchmark for
  our kernels (benchmark code only, never a dependency of FemoraX).

## Machine-learned constitutive models (design note, no code yet)

- **Small networks** run inline at each Gauss point like any material. Their weights are
  material parameters, held once in a shared device array that every point reads.
- **Larger networks** use a **batched material path**: the element kernel writes the
  Gauss-point inputs to a buffer, one batched GEMM (or a short sequence of them) evaluates
  the network for all points, and a second element kernel finishes (force, tangent,
  scatter). The batched path is an official material option in the material contract, not
  an ML special case; the elastic-predictor / plastic-corrector split of the multi-yield
  materials uses the same mechanism (predict everywhere, then correct the compacted set).
- **Tangent:** the analytic derivative of the network, a network that outputs the tangent
  as well, or finite differences, chosen per material. Explicit analysis needs stress only.
- **Precision:** an exception to the FP64 rule. An ML material may compute internally in
  FP32 or lower; its inputs and outputs are converted to and from FP64 at the material
  boundary, so element, state and assembly code stay FP64.
- **History:** hidden states of recurrent networks are ordinary material state, in the
  committed/trial buffers, so commit and revert work unchanged.
- **Training** happens outside FemoraX. FemoraX loads exported weights from a file named in
  the model (a schema addition when the first ML material arrives).

## Memory and parallelism contract

Rules every kernel follows, so the same physics code is fast on every backend. Tested in
`tests/unit/test_memory_contract.cpp`.

1. **Strided state access.** Physics code never receives the state of a point as a plain
   contiguous pointer. It gets `Strided<T>` (`src/physics/common/strided.hpp`): value `k`
   of the point is `ref[k] = base[k * stride]`. An element gets `PointArray<T>`, whose
   `point(gp)` is that reference for point `gp`. With `stride = nPoints` the storage is
   structure of arrays and coalesced; the launch layer may pick another stride per backend
   (contiguous per point for some CPU kernels, a padded stride) without touching physics
   code. Offsets are computed in 64 bits; indices stay 32-bit. The same rule applies to
   any per-element or per-point array physics code reads from global memory.
2. **Storage order follows the thread mapping** (`src/exec/layout.hpp`: the index maps, the output
   slots, the geometry, the element constants, the state, the stored tangents). Hosts: per element
   `value[k * nElements + e]`, per Gauss point `value[k * nPoints + (e * NGP + gp)]`. Devices: the
   elements in blocks of a warp (B = 32; 64 on AMD), each block's values together,
   `value[(e / B) * B * n + i * B + e % B]` with n values an element and i = k, or k * NGP + gp per
   point. Neighbouring threads of the flat layout (thread = element), which run the same point at the
   same time, read consecutive addresses; with the hosts' order a warp read every 8th double, and flat
   stdBrick kernels with a history material took twice as long (H200, PDMY's step 1,847 against
   910 us). The blocks (2026-12-24) came after `value[(k * NGP + gp) * nElements + e]`: a warp's data
   lies in a few pages, not one for every value (PDMY in SSPbrick, a million elements: 2.62 -> 2.06
   ms), and the distances are constants, so an address is one base and a number in the instruction
   (64,000 elements: PDMY 739 -> 651 us in stdBrick, 182 -> 152 in SSPbrick). The blocks' size does not
   matter (32 to 4,096 within 4 %); with the same order and distances read at run time the kernels
   were slower than before. A team that shares one element's fibers or layers reads each point's state in one piece
   instead (`kernels::state_of`, `by_point`); a batch's buffers have the order of the layout it runs in, and are
   moved when settings name the other one (2026-12-27).
3. **Inner loops through our own helpers.** Work inside an element or point that can use
   several threads (node-pair tangent blocks, yield surfaces, fibers, network neurons) is
   written with `inner_for(ctx, n, f)` and `inner_reduce(ctx, n, f)`
   (`src/physics/common/inner.hpp`). `SerialInner` runs plain loops; the launch layer's
   `exec::VectorLanes` (`src/exec/inner_kokkos.hpp`) maps them to
   `Kokkos::ThreadVectorRange`. Three levels: team = group of elements, team thread =
   element or Gauss point, vector lane = work inside a point; the mapping is chosen per
   element-material pair. To give the same bits under every mapping:
   - outputs of an `inner_for` go to memory the caller provides (team scratch in
     lane-parallel layouts), because locals are private per lane on a GPU;
   - a lane reads only what the same index wrote (combine with an `inner_for` over the
     same index space); there is no lane barrier;
   - `inner_reduce` adds terms in index order, whatever the split;
   - code outside inner loops runs redundantly on every lane; its state writes are pure
     functions of the inputs.
4. **Team sizes come from the backend at run time** (`exec::simd_width()`: 32 on NVIDIA,
   64 on AMD data-center GPUs, 1 on CPU backends); nothing assumes 32. The team layout fills
   a warp or wavefront with several elements (`elements_per_team = simd_width / NGP`).
5. **Nodal gathers.** Nodes and elements are renumbered for cache locality in the compile
   step (it can be turned off). In the team layout, the element's threads load its nodal
   coordinates and values cooperatively into team scratch once, and all Gauss points read
   from there.
6. **Memory management.**
   - Everything is allocated once in the compile step; nothing is allocated in the time
     loop.
   - All data is device-resident; host copies exist only for I/O (recorders, reader).
   - Per-element and per-point work arrays live in Kokkos team scratch, not global memory.
   - Batches are padded to a multiple of the SIMD width; padding elements are inert
     (zero mass and stiffness, scattered nowhere). On hosts (width 1) they are padded to an odd count:
     with a stride that is a multiple of a large power of two (64,000 elements) an element's values
     compete for a few sets of the first cache, and one more element made every force kernel 11 to 34 %
     faster on 72 Grace threads (2026-12-23).
   - Before a run, a memory estimate (state, maps, vectors, recorder buffers, per backend)
     is compared with the device's free memory; the run stops with a clear message naming
     the estimate and the available memory if the model will not fit.

## Multi-GPU (plan; one subdomain today)

Femora already partitions models with METIS. FemoraX will run one subdomain per GPU:

- **Compile step:** each subdomain gets its owned elements, its owned nodes and its ghost
  nodes (nodes of owned elements that another subdomain owns). Today the model is one
  subdomain: every node owned, no ghosts (`compile::Subdomain`). Everything after the
  compile step works in the subdomain's local numbering (local nodes, local equations);
  global tags live only in the compile step's maps, for input and output.
- **Explicit step:** each GPU computes its element forces into its local vector, then
  exchanges border-node forces with its neighbours (halo exchange: send the force
  contributions of ghost nodes to their owners, receive the owners' summed values back),
  overlapping the exchange with interior work. Lumped masses are exchanged the same way
  once per stage.
- **Constraints across subdomains:** a tie whose nodes sit in different subdomains is
  resolved by the owner of the retained node; the constrained node becomes a ghost of
  that subdomain, so the shared equation has one owner.
- **Global reductions:** the stable step (minimum), the NaN/instability check (maximum) and
  convergence norms in 1b are MPI reductions of per-subdomain values; one scalar each.
- **Output:** each subdomain writes its owned nodes and elements (a VTKHDF part per
  subdomain, as OpenSeesMP with Femora's `$pid` file names); `femora.results` already reads
  partitioned output.
- **Determinism:** the gather scatter stays deterministic within a subdomain; across
  subdomains the halo sums are added in a fixed (rank) order.

## Assembly

There is no production assembly of global matrices: the implicit path is matrix-free
("Linear solvers"). Global vectors (internal force, the operator's product, its diagonal)
are added into equations through the force kernels' scatter (gather by default,
deterministic; atomic; colored), which handles any merged equations from the constraints.
Constraints use DOF elimination (transformation), not penalty, because penalty ruins
iterative-solver convergence. Assembled matrices are built only in tests, on the host from
element matrices, for small reference models.

## Frequency-independent ("Uniform") damping (plan approved 2026-11-11, with schema 0.7; before H5DRM streaming)

Rayleigh damping (supported) is accurate at two frequencies only, and its stiffness part
(`betaK`) cuts the explicit stable step (7x in Femora's basin, through the absorber). Uniform
damping gives one damping ratio over a frequency band to every element, and leaves the step
almost unchanged at normal damping levels. It is what Femora's `model.damping.uniform`
already exports for OpenSees (`damping Uniform <tag> <ratio> <f1> <f2> [-activateTime Ta]
[-deactivateTime Td] [-fact tsTag]`, attached to element regions with `region ... -damp tag`;
Femora attaches every damping through regions).

### Decisions taken with the user

- Damping for FemoraX: Rayleigh (supported), Uniform (this plan), PML for absorbing
  boundaries (milestone 4). Modal damping is not planned: it needs an eigen solve, couples
  the whole model, damps a building's rigid motion with the soil unless that is removed, and
  Uniform gives nearly the same per-mode damping without these problems. Secant-stiffness
  damping is not planned either (Uniform already follows yielding).
- Compatibility levels: (1) the same Femora input means the same thing in both programs and
  FemoraX matches OpenSees where OpenSees is correct; (2) where OpenSees is incomplete or wrong,
  FemoraX does the right thing and records it in docs/deviations.md (and Femora's OpenSees
  export should warn); (3) FemoraX-only options are optional, off by default, and never an
  error: Femora's OpenSees export writes the closest OpenSees equivalent with a warning.
- The fit: each Uniform damping definition chooses how the filter weights are computed,
  `fit = "femorax"` (the default: the measured damping ratio equals the target across the
  band) or `fit = "opensees"` (OpenSees' weights, which reproduce an OpenSees run to rounding;
  for a 5 % target over 0.1-10 Hz they give 4.7 % at 0.1 Hz down to 2.8 % at 10 Hz). The run
  summary names the fit and how to switch. Decided with the user, 2026-11-11.
- Not for absorbing layers: frequency-independent damping must stiffen the response at high
  frequency to stay causal; at high ratios over a wide band the element stiffens several
  times and explicit runs go unstable (the user saw it at 95 %). Normal use: up to about
  10-20 %. Absorbers are PML's job.

### Findings that shape the design (OpenSees `955ceb0`, Stampede3, 2026-11-11)

Scripts and records: `/work2/08189/amnp95/femorax_plots/damping_test/`.

1. Element support: OpenSees filters stdBrick (6 stresses per Gauss point), `quad` (3),
   the beam-column elements (basic forces: 3 in 2D, 6 in 3D), the shells MITC4, DKGQ/DKGT
   and their NL versions, ASDShellQ4/T3 (8 section resultants per point) and zeroLength
   (one force per spring). Every other element, SSPbrick included, prints "Damping is yet to
   be implemented" and runs **undamped** (a 1 x 1 x 10 column: 0.00 % on SSPbrick). This is
   the "no effect" the user saw.
2. Level: on single-mode systems (a mass on a zeroLength spring, 5 % over 0.1-10 Hz) the
   measured damping falls from 4.69 % at 0.1 Hz to 4.45 % at 1 Hz, 3.71 % at 3 Hz and 2.79 % at
   10 Hz, the same at 50, 400 and 3200 steps per period. OpenSees fits its filters so that
   the damping term is flat within 5 %, but the filters also add stiffness that grows with
   frequency, and the damping ratio is the damping relative to the total stiffness, so the
   measured ratio drops at high frequency. The port reproduces these histories to 1.3e-14
   (step 1, `test_uniform_damping`), so the drop is the formulation's, not a bug in a
   particular element. Note: OpenSees' command passes `zeta * 2.0` to the class, which works
   with the loss factor `eta = 2 zeta` (`TclDampingCommand.cpp`).
   Correction (step 2a): the peak-to-peak decay above is biased at high frequency by the
   filters' slow relaxation; with that part removed the oscillation's damping is 4.75 % at
   0.1 Hz, 4.21 % at 1 Hz and 3.42 % at 10 Hz, and the continuous-limit formula
   (`uniform_damping_mode`) gives 4.69 / 4.18 / 3.37 %. The same formula shows the
   stiffening: the natural frequency rises by 4 % at 0.1 Hz and 19 % at 10 Hz (OpenSees fit,
   5 % over 0.1-10 Hz).
4. Stiffening is the price of causal frequency-independent damping and grows with the ratio
   and the band (FemoraX fit: up to x1.08 for 2 %, x1.22 for 5 %, x1.49 for 10 % over 0.1-10 Hz,
   at the top of the band). For buildings this shortens the periods. Default (proposed to the
   user in plain terms, 2026-11-11, who left the technical choice to us): with
   `fit = "femorax"` FemoraX scales each damped element's stiffness so the damped response has
   the specified stiffness at a reference frequency, the band's geometric mean
   `sqrt(f1 f2)` (as SW4 does for its moduli), and the run summary always reports how much the
   damping stiffens the response at f1 and f2; `fit = "opensees"` keeps OpenSees' behaviour
   (no correction). Designed and verified in step 2b.
3. Stability: the element stiffness is multiplied by `1 + sum_i 4 alpha_i xi / (2 + w_i dt)`
   (`UniformDamping::getStiffnessMultiplier`), which grows with the ratio and the band width.

### Formulation

- Mechanism (Huang, Sturt & Willford 2019; OpenSees `SRC/damping/UniformDamping.cpp`): a
  set of first-order filters at frequencies `w_i` spread over the band with weights
  `alpha_i`; each element filters its own damping quantities `q` (below) and adds the
  filtered difference as a damping force. Static stages track `q` without damping; damping
  is applied for `Ta < t < Td`, times the optional time-series factor. Rigid motion gives
  `q = 0`, hence no damping; a yielding member's `q` stops growing, and so does its damping.
- **Deliberate difference: the fit target.** FemoraX fits `alpha_i` so that the damping
  ratio as measured (the damping relative to the stiffened response) equals the target over
  the band, within the same 5 %, instead of the damping term alone (step 2). The OpenSees fit
  stays available (the port of step 1) for comparisons with OpenSees; the difference is
  recorded in docs/deviations.md with this evidence.
- **Damping quantities per element type** (element contract, `contracts.hpp`: an optional
  `DampedElement` part, like `ElementTermElement`): the element declares `NDAMPQ` values
  per point (or per element), how to compute them from its state (stresses for solids,
  basic forces for beams, section resultants for shells, spring forces for zero-length
  elements), how to turn a damping quantity back into nodal forces (the element's `B^T`
  for solids, its basic-to-global transformation for beams), and a **group label** per
  value (`volume` / `shear` for solids, `axial` / `bending` / `torsion` for beams,
  `membrane` / `bending` / `transverse_shear` for shells). First version: one ratio for
  every group; per-group ratios are a later, optional extension that needs no redesign.
- State: per point (or per element) `NDAMPQ * (nFilter + 2)` doubles, in the committed and
  trial buffers like material state (commit swaps; retries and substeps work unchanged);
  about 5.4 KB per stdBrick with 5 filters, 0.7 KB per SSPbrick or 3D beam. `nFilter` is
  fixed per damping definition, so it is a compile-time bucket like the yield surfaces.
- **Zero cost when unused:** damped and undamped elements are different batches, so an
  undamped element keeps exactly today's code, state and memory (tested: the same bits and
  memory estimate as before). A ratio of 0 is no damping.
- Explicit stages: the damping force joins the element force in the same fused kernel. The
  stable step uses the stiffened response (`1 + km`, exact per element): a step above it
  stops the run with a message, as for Rayleigh damping.
- Implicit stages: the operator gets the stiffened tangent (`(1 + km) K_t` plus the damping
  term), so Newton stays consistent; the matrix-free operator, its Jacobi diagonal and the
  stored-tangent path include it. Symmetry: unchanged (a scalar multiple per element).

### The step context and the damped-material wrapper (plan for step 2b-2, 2026-11-11; approved by the user, who left the implementation choices to us)

**The blocker.** The filters need the step size `dT`, the trial time `t` and whether the stage
is dynamic, at every step and every substep. Nothing passes them today: a material's
`update(p, committed, trial, eps, sig, D)` and an element's `compute` / `compute_with` /
`point_update_shape` see parameters, state, strains and velocities only, and the parameter
sets on the device (`pr.p`, `pr.damp`) are fixed for a stage.

**Options.**
1. *Recommended:* a plain struct `StepContext { double t, dT; int dynamic; }`
   (`physics/step_context.hpp`), passed by value from the time loop to every kernel launch
   (a launch argument: no device copy, nothing allocated, the same value for every thread,
   so determinism is unchanged), and on to the elements and materials. Materials that ignore
   it keep their current `update`; the material concept accepts either form, and a small
   adapter calls the old one, so ElasticIsotropic, PressureDependMultiYield and
   PressureIndependMultiYield do not change. Elements forward it from `compute`,
   `compute_with` and `point_update_shape` (stdBrick, SSPbrick, and the compacted path's
   `Replay`). Substeps and retries pass their own `dT` and `t`; static stages pass
   `dynamic = 0`.
2. Store `dT` and `t` in the device parameter sets and update them every step: a host-to-
   device copy per step and per substep, against "nothing in the time loop"; rejected.
3. A device-wide "current step" value read by the physics: global mutable state, forbidden
   in the physics layer (CLAUDE.md rule 2); rejected.

**The damping as a material wrapper.** With the step context, Uniform damping becomes a
material wrapper `UniformDamped<Mat, NF>` (NF = a compile-time bucket of filters, for
example 8, 16 and 32): its state is `Mat`'s state followed by the filter state of the 6
stresses; its `update` calls `Mat::update` (stress `sig`, tangent `D`), filters `sig`
(`uniform_damping_update`), returns `sig + qd` and `D * (1 + km)` (OpenSees' Brick:
`dd *= getStiffnessMultiplier()`). The element force `B^T sig dvol` then includes the damping
force exactly as `uniform_damping_element_force` computes it (step 2b-1), and:
- every kernel variant (flat, team, compacted; cached and recomputed geometry; the implicit
  operator and its stored tangents) includes the damping with no kernel change beyond
  forwarding the context, so bit-identity across variants is kept by construction
  (`test_memory_contract` extended to a damped material);
- damped and undamped elements are different batches automatically (a different material
  type), so undamped models keep today's code, state and bits;
- recorders: `stress3D6` reports the material's own stress, without the damping stress (as
  OpenSees' `getStress`); the wrapper keeps the material stress in its state for this;
- the stable step: the wrapper's stability tangent is `Mat`'s times the largest multiplier,
  `1 + 2 eta sum_i alpha_i` (its limit as `dT -> 0`), a conservative bound with no `dT`;
- the stiffness correction (default with `fit = "femorax"`) lives in the wrapper too: it
  stores the stress at activation and subtracts `R_ref (sig - sig_activation)` from the
  damping stress, so gravity stresses are untouched.

**Cost to watch.** Each (element, material, NF bucket) triple is one more instantiation of
every kernel: 2 elements x 5 material entries x 3 buckets = 30 more, which lengthens the
CUDA and SYCL builds. Mitigation: the buckets 8 and 32 only at first; registration of the
damped wrapper for ElasticIsotropic and PressureIndependMultiYield first (the basin's
materials), the others when a model needs them.

**Steps of 2b-2 (one commit each):** (i) the step context through the time loops, kernels,
elements and the material concept, no behaviour change (all tests unchanged, bit for bit).
Done (2026-11-11), with less plumbing than planned: `StepContext` (`physics/contracts.hpp`)
travels inside the `Rayleigh` struct every element already receives where it updates its
material, and inside each batch's `DevBatch::step`, which every kernel already captures;
`InternalForce::step` is set by the time loops (ExplicitDifference and CentralDifference at
the force evaluation, every implicit attempt and substep) and handed to the batches before
each launch. Elements and kernel helpers call materials through `material_update<Mat>`,
which passes the step to a material whose `update` takes one and calls the others as
before; no element, material or kernel signature changed. All tests unchanged, and the
explicit force kernels within run-to-run noise (40^3 stdBrick, 96 threads: flat_gather
1261 / 1116 us, flat_atomic 1335 / 1347 us before / after);
(ii)-a the wrapper as physics. Done (2026-11-11): `physics/damping/uniform_damped.hpp`,
`UniformDamped<Mat, NF>` (state: the material's, then the filters'; the update with the step:
the material's stress plus the damping stress and its tangent times the multiplier; static
without a step; the stability tangent with the bound `1 + 2 eta sum alpha_i`; the recorded
stress is the material's own). Tests through the element's own `compute<true>` with the step
in the `Rayleigh` struct: static steps equal the undamped stdBrick bit for bit (force and
tangent), a damped stdBrick mode decays like the single-mode spring within 9e-15 (both fits),
and recorders read the material's stress.
(ii)-b damped batches. Done (2026-11-11): `io::UniformDampingRegion` and `Model::uniform`
(built by tests until the schema 0.7 reader, step 4); the registry's damped entries
`UniformDampedEntry<Base, NF>` (ElasticIsotropic in the buckets 8 and 32 so far),
`registry::pair_index(type, material, filters)` picking the smallest bucket that holds a
region's fit (undamped entries for elements outside any region), and
`registry::uniform_damping_filters` (the region's fit, once per region, `fit = "femorax"` by
default); batches key their parameter sets by (group, Rayleigh region, Uniform region). Test
through the real force kernels (stdBrick and SSPbrick columns): a static step of the damped
column equals the undamped column bit for bit, a dynamic step at a changed displacement gives
the damping force, and every tunable kernel variant gives the same bits.
Open for the next steps: the DRM layer refuses materials with state, so a damped elastic DRM
layer is refused today (decide what DRM forces do with Uniform damping); the H5DRM kernel and
the constant-tangent operator need CONSTANT_TANGENT; a free-vibration run through
`run_model` once the schema reader exists;
(ii) the wrapper for ElasticIsotropic with the free-vibration tests through the real
kernels; (iii) the stable step and the stiffness correction; (iv) PressureIndependMultiYield
and PressureDependMultiYield.
(iii)-a the stable step. Done (2026-11-11): through the real kernels the damped column's
stable explicit step is the undamped one over `sqrt(1 + 2 eta sum alpha_i)`, to 1e-12, for
stdBrick and SSPbrick (5 % over 0.1-10 Hz, FemoraX's fit: 0.7932 of the undamped step, a 21 %
smaller step: the stiffening at the mesh's highest frequencies; Rayleigh `betaK` cost 7x in
the basin). Next: the stiffness correction (iii)-b.
(iii)-b the stiffness correction. Done (2026-11-11): `UniformDampingFilters::kcorr`, the
filters' stiffening at `w_r = 2 pi sqrt(f1 f2)`, `sum_i 2 eta alpha_i w_r^2 / (w_r^2 +
omegac_i^2)` (`uniform_damping_correction`), set by FemoraX's fit, which now refits the
weights with the correction on (0 for OpenSees' fit). The wrapper stores the material
stress when the damping starts to act (6 more values per point; it follows the stress in
static steps and before `ta`) and, while the damping acts, subtracts `kcorr (sig - sig_act)`
from the stress and `kcorr D` from the tangent; the stability tangent uses
`1 + 2 eta sum alpha_i - kcorr`. 5 % over 0.1-10 Hz: kcorr 0.206 with 7 filters, damping
0.962-1.015 of the target, frequency x1.002 at the reference and x0.93-x1.09 over the band
(without the correction up to x1.19), the stable step 0.890 of the undamped one (0.793
before). A gravity stress at activation gives the material's stress bit for bit.
(iv) the multi-yield materials wrapped. Done (2026-11-11): registry entries
`UniformDampedEntry<PressureDependMultiYieldEntry<20>, NF>` and the same for
PressureIndependMultiYield, NF 8 and 32 (the 40-surface buckets are not wrapped yet: a damped
material with more than 20 surfaces is an unsupported pair; one line each when a model needs
it). The material stage reaches the wrapped Params (`set_material_stage` looks for
`mat.loadStage` too); the wrapper forwards `recorded_strain`. A wrapped material runs the
fused update (the compacted predictor / corrector path needs a split wrapper, later). Tests: a
wrapped PIMY point equals the plain material bit for bit in static steps through the stage
switch and into yielding; under shear at a constant rate onto the perfectly plastic surface
the damping stress dies out (1.7e-8 after 24 s on the plateau, against 159 for the elastic
material at the same rate; its largest value 2.0) (verification item 5); damped PIMY and PDMY
columns through the real kernels take the stage, equal the undamped column in static
evaluations bit for bit, and give the same bits in every kernel variant.

### Verification

1. Single-mode free vibration (a mass on a spring, then a brick, then a beam) at 8-10
   frequencies across the band: the measured ratio equals the target within 5 % (the
   design accuracy); outside the band it falls off as the fit predicts.
2. The same systems against OpenSees on the elements OpenSees supports (stdBrick first,
   beams with milestone 3): the force history at the OpenSees fit (a test-only option) to
   rounding, so the mechanism itself is verified; the default fit then differs only by the
   documented target change.
3. SSPbrick damped as specified (OpenSees: none; a documented deviation).
4. Rigid motion: a block translating and rotating gets no damping force.
5. Yielding: a PressureIndependMultiYield column, damping force bounded by the stress.
6. Stable step: the check refuses a ratio and band whose stiffening breaks the explicit step,
   and a run just below the limit is stable.
7. Plane-wave attenuation in an elastic column against the analytical constant-Q solution
   (frequency-independent attenuation over the band), and the Hayward basin with Uniform in
   the soil against Rayleigh. Plane wave done (2026-11-12,
   `UniformDampingWave.PlaneWaveAttenuationIsTheConstantQOne`): a 2 Hz Ricker S wave in a
   600 m column (Vs 200 m/s, 5 % over 0.1-10 Hz): the spectral ratio between 100 and 300 m
   matches the damped material's complex modulus within 0.2 % over 0.7-4 Hz, and the measured
   damping is 0.963-0.976 of the target (the fit's range: 0.962-1.015). The basin: next.
8. Undamped models: bit-identical and the same memory as before.

### Schema 0.7 (proposal; asks the user before any change)

`/damping/uniform/<index>` (optional), one per Femora damping region, like
`/damping/rayleigh/<index>`: attrs `ratio` (float64, > 0), `freq1`, `freq2` (float64,
0 < f1 < f2), optional `activate_time`, `deactivate_time` (float64), optional `factor_series`
(int32, a time-series tag), optional `fit` (string, `"femorax"` by default or `"opensees"`);
dataset `elements` (int32 tags). An element in both a Rayleigh
and a Uniform region gets both (as OpenSees allows). Later, optional: per-group ratios
(`ratio_axial`, ... ) as more attributes.

**Per-group ratios (decided with the user, 2026-11-30; to be planned and built).** Femora's command
gains optional group keywords, FemoraX-only (compatibility level 3: OpenSees' export leaves them out
with a warning, OpenSees having one ratio): `damping Uniform tag ratio f1 f2 [-<group> ratio_group ...]`,
the group names those of the damping quantities above: `-volume` and `-shear` for solid elements (the
mean and the deviatoric stress), `-axial`, `-bending` and `-torsion` for beams, `-membrane`, `-bending`
and `-transverse_shear` for shells. `ratio` applies to every group not named, so without a keyword the
command means what it means in OpenSees. In the model file: optional attributes `ratio_<group>`
(`ratio_volume`, ...) beside `ratio` (a minor schema version; the exact text asked first). The reason it
came up: SW4's layered media damp P waves at half the S-wave ratio (`xi_p = xi_s / 2`), which one ratio
cannot give; with `ratio` = `xi_s` and `-volume` set so that P waves get `xi_p`, the box reproduces SW4's
medium (the SW4 comparison of 2026-11-30, docs/handoff.md: horizontal motion needs `xi_s`, vertical
motion moves 3-15 % closer to SW4 in most bands with the lower damping).
Step 1 done (2026-11-30, the physics): `UniformDamped<Mat, NF>` with `Params::split` filters the
deviatoric stress with the shear group's fit (`fl`, `eta`) and the mean stress with the volume group's
(`flv`, `etav`), each with its own multiplier and stiffness correction; the tangent (a_s P_dev + a_v P_vol) D,
its symmetric part returned (exact for an isotropic tangent); the stable step's multiplier the larger of
the two; the mean stress's filter state after the activation stress (NF + 2 more doubles per point and
buffer). Without `split` the update is today's, bit for bit. Tests (`UniformDampedGroups`): equal group
ratios give the one-ratio wrapper within 1.8e-15; a deviatoric path sees only the shear ratio and a
volumetric path only the volume ratio (to rounding); SW4's layer 1 (`xi_s` 2.96 %, `xi_p` 1.48 %, the volume
ratio 0.606 % from Vp / Vs): a harmonic P-wave strain is damped at 1.44-1.50 % and a shear strain at
2.89-2.93 % over 0.5-5 Hz, one ratio damps the P wave at 2.9 %. Next: the region's `ratio_volume` /
`ratio_shear` in memory and the registry (the second fit), schema 1.13 (the exact text asked first), the
reader and the converter (`-volume`, `-shear`), then the SW4 runs again.
Step 2 done (2026-11-30, in memory and the registry): `io::UniformDampingRegion::ratio_volume`,
`ratio_shear` (optional; a group not given takes `ratio`); `registry::uniform_damping_fits` (the shear
group's fit and, with group ratios, the volume group's; a ratio of 0 has no filters), the filter bucket
chosen by the larger fit, the entry filling the wrapper's `split`, `flv`, `etav`; group ratios on a section
(beams, braces) refused as unsupported until their groups are built; the run summary names each group's
ratio. Test (`UniformDampedGroups.TheRegionsGroupRatiosReachTheKernels`, stdBrick and SSPbrick columns
through the real force kernels): equal group ratios give the one-ratio column within 4.6e-17 of the force,
a 1 % volume ratio changes it by 2 %, every kernel variant gives the same bits. Next: step 3 (schema 1.13,
the exact text asked first).
Step 3 done (2026-11-30, schema 1.13 approved by the user with the text as proposed): `ratio_volume`,
`ratio_shear` in `/damping/uniform` (`schema/v0/README.md` 3.7.1), the reader (1.13; 1.0 to 1.12 still
read; each >= 0 and finite), `check_supported` (group ratios on beams and braces), five fixtures, the
writer's version, the converter (`damping Uniform ... -volume r -shear r`). Next: step 4, the two SW4
records again with `ratio` = `xi_s` and `-volume` from `xi_p` per layer.
Step 4 done (2026-11-30, Lonestar6, CPU): the three SW4 records (Site 1 arrived that day, the same 4,906 stations)
with SW4's medium, every layer `damping Uniform tag xi_s 0.1 10 -volume r` (r 0.42-0.61 %): at P0 and P1 every
component's acceleration within correlation 0.994-0.999 and peaks within 0.975-1.023 of SW4's; the spectra within 1-3.5 %
on average over 0.5-10 Hz except the vertical at 20 m (10-15 %, above 7 Hz). The volume group's filters cost the explicit
step 5-15 % (2.77-2.94 ms against 2.54-2.67 ms with one ratio). Report: artifact GferXRSZeUEvotaSn13MnS; files
`/work/08189/amnp95/femorax_logs/sw4_sites_20261130/qpqs/`.

### Steps (one commit each, after approval)

1. The filter fit and the single-mode tests (host, physics only). Done (2026-11-11):
   `physics/damping/uniform_damping.hpp` (OpenSees' update and stiffness multiplier, state
   through `Strided` views) and `compile/uniform_damping_fit.hpp` (the fits, host code), `test_uniform_damping` against stored OpenSees records
   (`tests/reference/damping/`, `tests/reference/data/damping/`): within 1.3e-14.
2. (a) FemoraX's fit. Done (2026-11-11): `uniform_damping_mode` (the oscillation's damping
   and frequency, the continuous limit of the filter, confirmed against step-by-step
   histories within 1.5 %) and `uniform_damping_fit_femorax` (Gauss-Newton on OpenSees'
   filters, from OpenSees' weights, one more filter when needed): within 0.95-1.05 of the
   target over the band for 2, 5 and 10 % over 0.1-10, 0.5-20 and 0.2-2 Hz (2-12 filters);
   step by step, 5 % over 0.1-10 Hz gives 4.98 / 5.03 / 4.87 % at 0.1 / 1 / 10 Hz.
   (b-1) Inside solid elements, physics only. Done (2026-11-11):
   `physics/damping/element_damping.hpp` (the `UniformDampedSolid` concept: the point
   stresses are the damping quantities; the damping force `B^T qd dvol` through the element's
   own `point_node_force`, generic over stdBrick and SSPbrick); a stdBrick started in one of
   its modes decays exactly like the single-mode spring of that frequency (within 5e-15,
   both fits) and rigid motion gives no damping force (stdBrick and SSPbrick).
   (b-2) The kernels: damping state per batch (committed and trial, the number of filters a
   compile-time bucket), damped and undamped batches, the damping force in every force-kernel
   variant (bit-identical across layouts), the stable step with the stiffened response, and
   the stiffness correction at the band's geometric mean. The correction must act only on the
   change of the damping quantities since the damping was activated: applied to the full
   stress it would push on the gravity stresses when shaking starts.
3. Implicit stages (operator, diagonal), tests against the reference assembly and OpenSees.
   Done (2026-11-11), with no code change: the wrapper's tangent `D (km - kcorr)` is the exact
   derivative of its stress, and the stored-tangent operator, its Jacobi diagonal and every
   implicit attempt and substep already carry it and the step context. Test
   (`Implicit.UniformDampingNewmarkMatchesTheHostRecurrence`): Newmark with Newton on the
   damped column (Rayleigh damping and a base motion too) through `run_model` against the
   host recurrence whose residual comes from the production force kernel: within 9e-14
   (stdBrick) and 2.1e-13 (SSPbrick) of the peak, 1.6 Newton iterations per step (the
   consistent tangent; 5-7 with the host's approximate matrix). The OpenSees comparison of an
   implicit damped stdBrick is the single-mode test of step 2b (Newmark with Newton through
   the element's own `compute<true>`, against the spring that matches OpenSees' records).
4. Schema 0.7, reader and fixtures; the converter; support table.
   Done (2026-11-12): `/damping/uniform/<index>` as proposed (schema/v0/README.md 3.7.1),
   reader 0.7; `factor_series` is read and refused as unsupported until `-fact` is
   implemented; a damped multi-yield material with more than 20 surfaces is refused by
   `check_supported` with a message that says so; 14 fixtures. The converter reads
   `damping Uniform` and `region ... -damp`. The run summary names each region's fit, the
   damping range over the band, the frequency change at f1 and f2 and how to switch fits.
5. Tests 5-7; benchmarks of the damped kernels.
Beams, shells and springs get it with their own milestones by declaring their damping
quantities.

## Damped DRM layer (plan approved by the user, 2026-11-12)

**Decision with the user (2026-11-12):** the DRM layer is soil. Damping assigned to the soil
applies to the DRM-layer elements too, and the DRM forces include the layer's damping, so
the free field is reproduced by a damped layer exactly as by an undamped one. A deliberate
difference from OpenSees, whose H5DRMLoadPattern forces use the layer's mass and stiffness
only (with a damped layer there the forces are inconsistent by about the damping ratio times
the stiffness forces). Today FemoraX refuses a damped DRM-layer element (unsupported).

**Formulation.** For a DRM element with boundary nodes b and exterior nodes e, with the free
field u0 (and its velocity v0, acceleration a0) at its nodes, the effective forces are the
element's own response to the free field restricted to one side,
`Peff_b = -[M a0_e + F(u0_e, v0_e)]_b` and `Peff_e = [M a0_b + F(u0_b, v0_b)]_e`, where `F` is
the element's force for a linear material: today `K u`; with damping
`K u + C v` (Rayleigh: `alphaM M v + (betaK + betaKinit + betaKcomm) K v`, the layer's
coefficients) plus the Uniform damping stress of the restricted field. The Uniform filters
are linear but have memory, so each of the two restricted fields of a DRM element has its
own filter state per Gauss point, updated at every load evaluation with the step context,
committed and reverted with the model's state (the stiffness correction acts on the change
since activation, as in the wrapper). The layer's material must still be linear (elastic,
with or without damping); a material that can yield stays refused.

**Inputs.** The velocity of the free field: the H5DRM file's velocity dataset when it has
one (to be checked in OpenSees' format and SW4's files), otherwise from the displacement
samples (central difference), verified against a file that carries both.

**Cost** (estimate, to be measured with a benchmark): the DRM layer is a one-element shell,
a few percent of the elements; per DRM element the force kernel about doubles (one more
strain-to-stress pass and the filter update). Memory: two filter states per Gauss point,
about 15 KB per damped stdBrick DRM element with 8 filters (both buffers); about 50 MB for a
basin-sized layer. Reading the histories stays the expensive part of DRM (streaming, step 4
of milestone 4).

**Verification.** The free-field test (`test_drm_free_field`) with damping: the free field of
a damped laminar column, computed by FemoraX, drives a damped box inside a damped DRM layer;
the box must move as the free field to rounding (2.2e-14 today without damping), for
Rayleigh and for Uniform damping, explicit and implicit, and the scattered field outside must
vanish. The same run with the old forces measures the inconsistency they leave.

**Steps (one commit each, after approval):** (1) the free-field velocity input and the
Rayleigh terms; (2) the Uniform damping state and terms; (3) the deviation entry, the
support table and the basin with Uniform damping in all its soil. To be done together with
the H5DRM streaming rework of the same kernel.
Step 1 done (2026-11-17): the free field's velocity from central differences of the
displacement samples (the Site 2 file has no velocity dataset; reading one when present is
for step 2), the window kept at 4 samples or more; the kernel applies
`M (a + alphaM v) + K (u + beta v)`; only when a DRM element has Rayleigh damping, so undamped
layers keep their bits. A damped box inside a damped layer: 8.5e-4 of the peak displacement
from the free field, against 4.1e-2 with OpenSees' forces.
Step 2 done (2026-11-18) with a simpler design than planned: a DRM element whose material is
linear with state (Uniform-damped elastic, `kernels::kLinearWithState`) gets its forces from
its own `compute<false>` (stiffness, Rayleigh and the Uniform damping stress, no body force)
for the free field restricted to each side, from a state of its own per side (committed and
trial, held by the DRM pattern, committed with the model); the mass term from the element's
own mass. No DRM-specific damping code: any later linear element or damping works the same
way. The DRM setup accepts these elements; a material that can yield stays refused. A
Uniform-damped box inside a Uniform-damped layer follows the free field within 1.9e-14 (the
filters follow the stress history, so no velocity estimate enters). A file's velocity
dataset: still for later (the Rayleigh terms use central differences).

## DRM motions from a few places (2026-12-30)

**Why.** An H5DRM file holds a motion for every node of the DRM layer. The island of Alameda (11 x 3.5 km, a layer of 4 m
bricks) has about 6 million of them: 40 s at 200 values a second are 1.2 TB, for waves whose lengths need a point every 30 m or more.
**What.** The file may hold the motions of a few places and, for every station, which of them make its motion and with what
weights (`DRM_Data/mix`, schema/v0/README.md 3.9). Where the places lie and which weights suit is the writer's choice (cubic
between neighbouring lines, for example); FemoraX only mixes. A file without it is read as before, bit for bit.
**How.** `compile::setup_drm` finds the rows its matched nodes need, each once (`DrmSetup::row`), and every node's terms over
them; on several processes each keeps the stations near its own nodes only. `exec::DrmLoad` streams these rows in windows as
before, finds their values at the step's time, and one kernel (`drm_mix`) sums every node's terms into the arrays that
the force kernels read. Rows that lie close together in the file are read in one piece.
**Tests.** `DrmFreeField.MixedMotionsMoveTheBoxAsTheFreeField` (the free-field box from three histories a level, some
weights negative, undamped, turned with Uniform damping, and Rayleigh: the box follows the free field as before),
`DrmSetup.AMixOfHistoriesIsReadAndNarrowedToWhatTheModelNeeds` (the rows, the terms, what is refused). On the Alameda
test window (a wave from the Hayward fault, 5 Hz, a place every 32 m, every 4 m in depth) mixed motions differ from the
computed ones by at most 1.3e-5 of the peak displacement and 1.4e-4 of the peak acceleration at 300 random stations.
**On the H200** (2026-12-30): the DRM, embedded-node, partition, memory-contract and relaxation tests pass (44, the two new ones
included). The full check is owed.

## Time integration and algorithms

- Explicit: ExplicitDifference and CentralDifference (lumped mass), no solver.
- Implicit (`src/exec/implicit_stage.cpp`): Newmark (form D) for Transient stages and
  LoadControl for Static ones, each with the Linear, Newton or ModifiedNewton algorithm
  and the NormUnbalance, NormDispIncr or EnergyIncr test, as OpenSees runs them. Every
  linear solve is matrix-free (CG or GMRES from the declared tangent symmetry, Jacobi).
  Solver settings are automatic unless the model sets them (schema 0.3): relative
  tolerance 1e-12 (Newton-type algorithms accept a solve that hit the iteration limit
  after reducing the residual by six orders), at most min(n, 10000) iterations (at least
  200), the Jacobi preconditioner; each solve starts from the previous increment.
- Later: KrylovNewton, Femora's retry and substep recovery (a failed step stops the run
  today), Newmark forms V and A.
- The Newton loop stays on the device; only norms come back to the host.
  Kokkos::Graph can capture the iteration later to cut launch overhead.
- Staged analysis: the material stage (elastic/plastic) is a flag in `Params`; element
  activation uses masks.

## Explicit analysis

Explicit dynamics uses the same physics functions, data layout and batches. It is where the
GPU gains most, because almost all the work is element state determination.

- **No global matrix and no solver.** Each step: element kernels compute internal and damping
  forces → acceleration = (external − internal − damping force) / lumped mass → update
  velocity and displacement → commit. An explicit-only stage builds no sparsity pattern.
- **Force-only element path.** `compute<false>` never forms `Ke`, which removes most of the
  arithmetic and register pressure.
- **Lumped (diagonal) mass after DOF elimination.** A slave DOF's mass is added to its
  master's equation; fixed DOFs drop out.
- **Stable time step.** Every element provides `critical_dt` (characteristic length over the
  dilatational wave speed). A min-reduction over all elements gives the critical step, which
  is checked against the user's step at the start of each stage. Pressure-dependent soil
  moduli grow with confinement, so nonlinear runs re-check it periodically.
- **Damping without a matrix.** Mass-proportional damping is a diagonal term.
  Stiffness-proportional damping is computed inside the same element kernel from the
  velocity (strain rate times the material tangent), so no stiffness matrix is formed.
  It also lowers the stable step; `critical_dt` accounts for it.
- **Many small steps.** Run many steps per launch sequence (Kokkos::Graph) without returning
  to the host. Check stability and NaNs every N steps. Recorders sample every k-th step and
  copy asynchronously.
- **Match OpenSees.** Implement OpenSees `CentralDifference` and `ExplicitDifference` exactly
  (Femora exposes both), so results can be compared step by step.
- **Limits.** Stiff components shrink the stable step: penalty-type interfaces and contact
  (ASDEmbeddedNode, contact elements), nearly incompressible or saturated materials, and very
  small elements. PML3D carries its own integration parameters; check its OpenSees
  implementation before supporting it in explicit runs.

## Structures: mass and damping standard (decided with the user, 2026-11-19)

The rules every element, the explicit and implicit stages and Femora's export follow, from
the first beam on. Context: OpenSees' beams give no rotational mass and OpenSees' explicit
integrators refuse a massless DOF (`DiagonalDirectSolver`: "aii = 0"), so Femora today sets
the elements' density to 0 and writes every element's mass, translational and (scaled)
rotational, as nodal masses (`line_meshpart_base.py`: rho A L / 2 (L / 2)^2 per node;
`steel_frame.py`: rho I L).

**Mass.**
1. An element with a density computes its own mass, translational **and rotational** (beams:
   rho A per length and the rotary inertia rho I, lumped to the nodes; OpenSees has no
   rotational part). Physical rotary inertia by default; an optional rotary inertia scaling
   with Femora's formula, reported when used (to be finalised with the beams).
2. An element with density 0 has no mass, translational or rotational.
3. An element group may give its mass explicitly (for example a mass per length): it
   replaces the computed mass, per element group, never per node.
4. Nodal masses (`/mass`) always add to the element masses: they are additional masses
   (floors, equipment, caps), or the whole mass when the elements have density 0.
5. In an explicit stage every free DOF must have mass: otherwise the run stops before it
   starts, naming the node and the DOF. Negative masses are refused.
6. The run summary reports the element mass and the additional mass separately, so a double
   count is visible at once.
7. Explicit stages use every element's lumped mass (added 2026-12-17, decided with the user): an element that asks for
   a consistent one (stdBrick without `-lumped`, Femora's default; beams and trusses with `-cMass`) is switched to its
   lumped form for each explicit stage (`InternalForce::set_explicit_mass`: the batches' parameter sets on the device,
   so its nodal masses, alphaM force, stable step, ground-motion and DRM loads are the lumped element's, bit for bit) and
   back for implicit and static stages, which keep the consistent mass. The run summary names how many elements are
   lumped. So a Femora model with default bricks runs `gravity()` then explicit `dynamic()` unchanged (docs/deviations.md).

**Femora's export.** For FemoraX: the element densities and sections, and only the real
additional masses as nodal masses (FemoraX computes the element masses). For OpenSees: the
masses computed explicitly on the nodes, as today. The two give the same total mass, which
FemoraX's run summary lets one check.

**Mass-proportional damping.** A damped region's alphaM acts on all the mass in it: the
masses its elements compute, through each element's own region, and the nodal masses on the
nodes of its elements, as OpenSees does for `region -ele` (the nodes join the region;
`-eleOnly` keeps them out). So the same region damps the same mass whether it comes from
densities or from nodes (done 2026-11-19; before, FemoraX damped element masses only).
A node in several regions with different alphaM (a column meeting the soil): its nodal mass
takes the last region's alphaM, as in OpenSees, and FemoraX warns, naming the nodes and the
mass involved; with densities the question does not arise (each element mass is damped by
its own element's region), one reason to prefer densities. Stiffness-proportional and
Uniform damping do not depend on where the mass is.

**The stable step** uses each element's share of its nodes' masses (a partition of the
assembled mass keeps the element eigenvalue bound valid), so elements whose mass is on their
nodes get a correct step (docs/todo.md item 22); local time stepping uses the same
per-element step to choose levels.

**Decided with the user, to design next (2026-11-19):**
- Short structural elements: force-based beams (one element per member) avoid most small
  steps; local time stepping is the general answer for whatever remains (short
  displacement-based members, short force-based members, small bricks), and comes before the
  beams (tested with bricks). No ElasticBeamColumn: an elastic section in a displacement- or
  force-based beam (a closed-form path only if benchmarks ask for it).
- Damping of beams: no Rayleigh betaK on beams in explicit stages (it cuts the step and
  gives spurious damping forces in yielding frames); mass-proportional and Uniform damping on
  the basic forces instead.
- Still to discuss: the constraints the models need (rigidDiaphragm, rigidLink: exact
  transformation with block masses for rigid bodies) and the user's embedded interface.

**What Femora can emit, and the order agreed with the user (2026-11-19).** The user is a
geotechnical engineer; structural users come later, so the structural toolbox is generic
(the constraints as one u = T q form with block masses). Femora's components
(`../Femora/src/femora/components/`): elements stdBrick, SSPbrick, SSPquad, PML3D,
DispBeamColumn, ForceBeamColumn, ElasticBeamColumn, Truss, ASDEmbeddedNodeElement, embedded-node
contact, ZeroLengthContactASDimplex; nD materials ElasticIsotropic, PDMY, PIMY, DruckerPrager,
J2CyclicBoundingSurface, LinearElasticGGmax; uniaxial Elastic, Steel01 and Concrete02 (inside
the RC section); sections Elastic, Uniaxial, WFSection2d, Fiber (patches, layers), RC,
Aggregator, Parallel, ElasticMembranePlate, PlateFiber, Bidirectional, Isolator2Spring;
transformations Linear, PDelta, Corotational. The user's buildings connect columns to the soil
with embedded nodes (ASDEmbeddedNodeElement, a penalty): FemoraX gives it an exact tie (no
time-step cost; a single node is a pinned base unless its rotation is tied). Order: (1) LTS
step 3b; (2) the displacement-based beam with the elastic section, Linear and PDelta, the mass
standard; (3) constraints u = T q (rigidLink, rigidDiaphragm) and the exact embedded-node tie;
(4) the force-based beam; (5) fiber sections with Elastic, Steel01, Concrete02, then RC, WF,
Aggregator, Parallel, Truss; (6) more soil materials (DruckerPrager, J2Cyclic, GGmax) as models
need them; (7) the embedded beam (the user's EmbeddedBeamContact3D, after the rest). All
sections are wanted: no hard limit, but each combination is a kernel instantiation (build time:
register what models use), mixed-material fiber sections need fibers grouped by material on
GPUs, and each port needs its OpenSees verification.

## Beams: the displacement-based beam (plan approved by the user, 2026-11-19)

**What Femora writes:** `element dispBeamColumn tag i j nIP secTag transfTag [-mass rhoA]`
(OpenSees' legacy form: Gauss-Legendre points, `TclForceBeamColumnCommand.cpp`; Femora's
default nIP = 5), `section Elastic tag E A Iz Iy G J`, `geomTransf Linear|PDelta tag vecxz
[-jntOffset ...]`. Ports from OpenSees 955ceb0: `DispBeamColumn3d.cpp`, `LinearCrdTransf3d.cpp`,
`PDeltaCrdTransf3d.cpp`, `ElasticSection3d.cpp`, names kept close to the originals.

**Decisions with the user (2026-11-19):**
- *Mass:* the beam computes its own lumped mass from its density and the section (rho A L / 2
  per translation, physical rotary inertia rho (Iy + Iz) L / 2 in torsion (the polar moment) and rho Iz L / 2,
  rho Iy L / 2 in bending; "Structures"); no scaling option: a model that wants Femora's scaled rotary
  inertia gives the beam density 0 and writes all its masses as nodal masses. With physical
  rotary inertia the stable step stays of the order of the axial L / c (measured in step 3:
  0.58 L / c for a typical section), so scaling the rotations gains little. The consistent mass (`-cMass`) for implicit stages only.
- *Integration points:* compile-time buckets 2 to 5 (each count is a kernel instantiation; a
  displacement-based beam's curvature is linear, so more points add no accuracy: more elements
  do); another count is refused with that message. The force-based beam gets its own range.
- *Joint offsets:* implemented with the transformations (OpenSees handles them in the same
  classes); refused with a message only if they turn out harder.
- *Schema 1.1* (minor): `/sections/<tag>`, `/transformations/<tag>` (referenced by tag, shared
  like materials), an element-group type `DispBeamColumn` (section, transformation, points,
  optional mass per length, consistent-mass flag). Asked again with the exact text at step 5.

**Design.** Sections are a contract of their own (`Section` in `contracts.hpp`,
`MaterialKind::Section3d`): deformations in, resultants and tangent out, named by compile-time
OpenSees codes (`CODE`, getType order), plus the section geometry for the mass. The element
`DispBeam3d<Section, NIP>`: 2 nodes x 6 DOFs; basic deformations v(6) from the transformation,
section deformations at each point, basic forces q(6), global forces through the
transformation (Linear or PDelta per parameter set). Stable step: the exact 12 x 12 element
eigenvalue with the lumped mass, element mass plus its share of nodal mass (todo 22). Damping:
alphaM; betaK in implicit stages, refused on beams in explicit stages; Uniform on the basic
forces later. Kernels: one thread per element for the force; the operator through kb (6 x 6)
and the transformation, tangent blocks per node pair (6 x 6). 6-DOF beam nodes tie to 3-DOF
soil nodes through equalDOF until the exact embedded tie.

**Verification:** analytical (cantilever tip deflection and rotation under force and moment,
PDelta amplification, rigid-body motion with zero force, cantilever frequencies converging
with the mesh); OpenSees element drivers (force, tangent, mass); bit-identity across kernel
variants; a dynamic cantilever and a pile in a soil column against OpenSees; the LTS
checkpoint (an undamped pile in soil, LTS against a global small step).

**Steps (one commit each):** (1) the section contract and the elastic section; (2) the Linear
and PDelta transformations with joint offsets; (3) the element physics (mass, stable step);
(4) registry, batches and kernels; (5) schema 1.1, reader, fixtures, the Tcl converter, the
support table; (6) system tests and the LTS checkpoint; (7) TACC benchmarks. Then rigid links
and diaphragms, the force-based beam, fiber sections, damping on beams, and LTS steps 3c-6.
Step 1 done (2026-11-19): `physics/sections/elastic_section_3d.hpp`, `test_elastic_section_3d`.
Step 2 done (2026-11-19): `physics/transformations/crd_transf_3d.hpp` (Linear and PDelta, rigid
joint offsets; the geometry once per element, the basic displacements, the global force with
PDelta's leaning-column terms, the tangent and initial stiffness), against OpenSees' classes
through a new reference driver (`tests/reference/drivers/crd_transf.cpp`, data in
`tests/reference/data/transf/`): bit for bit for six geometries x three states, both types; rigid
motion gives no basic deformation, force and stiffness are the transpose of the kinematics,
PDelta's geometric stiffness is the derivative of its force. Not ported: nodal displacements
present when an element is created (OpenSees' `nodeIInitialDisp`, staged construction).
Step 3, first part done (2026-11-19): `physics/elements/disp_beam_3d.hpp`,
`DispBeam3d<Section, NIP>` (OpenSees' update / getTangentStiff / getResistingForce with
LegendreBeamIntegration's constants, 2 to 5 points; the lumped mass from the masses per length
the adapter gives: rhoA, and the rotary inertia rho (Iy + Iz) in torsion (the polar moment, not
the torsion constant J, which for a rectangle is much smaller), rho Iy and rho Iz in bending, the
diagonal of the rotated tensor in global axes, exact for members along the global axes; the
stable step from the exact 12 x 12 element eigenvalue, massless DOFs held fixed, which is
conservative). Tests (`test_disp_beam_3d`): a one-element cantilever reproduces the
Euler-Bernoulli tip deflections and rotations for end forces and moments in every direction to
1e-12, for 2-5 points; force = tangent x displacement; rotating the member rotates its forces;
the lumped mass; omega^2 against closed forms (axial 4 E / (rho L^2), torsion
4 G J / (rho Ip L^2)). Measured: with physical rotary inertia the largest mode of a typical
section (A 0.05, Iz 4e-4, L 3) is 3.0 times the axial omega^2, a step of 0.58 L / c (the
estimate above said 0.71); scaling the rotations could gain at most about 1.7x. Against
OpenSees (2026-11-19): a reference driver calls DispBeamColumn3d with ElasticSection3d in a real
Domain (`tests/reference/drivers/disp_beam_column.cpp`, data in `tests/reference/data/element/`):
force, tangent, initial stiffness and the lumped mass (no rotary inertia, as OpenSees) bit for
bit for four geometries (offsets included) x 2, 3, 5 points x two states, Linear and PDelta.
Step 3 done (2026-11-19): the Rayleigh damping terms in `compute` (the brick's signature: the
damping and the nodal velocities), formed in the basic system, and the consistent mass
(OpenSees' plus the torsional mass and the rotary inertia of bending), both against the same
driver (each Rayleigh factor alone, a second element with `-cMass`): the consistent mass and
alphaM bit for bit, betaK / betaK0 / betaKc within 4.3e-14; betaKc with PDelta leaves out the
geometric term (2.2e-2, docs/deviations.md); the consistent mass gives the exact kinetic energy
of rigid translations and rotations. Next: step 4.
Step 4a done (2026-11-19): beams in explicit stages through the real kernels. In memory (the
schema is step 5): `io::ElementType::DispBeamColumn`, the group's beam data
(`ElementGroup::beam`: transformation, points, density or mass per length, consistent mass),
and `io::ElasticSection3dData` in the materials table. Registry: `ElasticSection3dEntry`,
`DispBeam3dEntry<2..5>` (picked by the group's point count, `accepts`), every entry with its
material kind, checked before an element type is formed with a material (a beam with a soil
material or a brick with a section is never instantiated). Batches: a per-DOF lumped mass
(`lumped_mass_dof`, the rotations' own masses). Kernels: the flat force kernel (the team layout
falls back to it); cached geometry only for elements with a cache (a run asks for cached
geometry whenever the model has a cache, and a beam must recompute: found by the explicit test,
where the beam got no force at all); element output (stress3D6) refused for beams. Refused for
now with a message: beams in implicit stages (step 4b), Rayleigh stiffness damping on beams in
explicit stages (by design), beams without a mass of their own (density 0: their nodal masses do
not reach the element's stable step yet, todo 22). Tests (`test_beam_kernels`): a six-element
vertical cantilever, the force kernel equal to the host reference (K u for Linear, the elements'
own force for PDelta) in every variant, bit for bit between the deterministic ones; the lumped
mass (rho A on the translations, the rotary inertia on the rotations, global axes); an explicit
CentralDifference run under base shaking through `run_model` equal to the host recurrence
within 9.3e-13 of the peak; the refusals. Next: 4b, the implicit operator for beams.
Step 4b done (2026-11-20): the implicit operator. `DispBeam3d::operator_apply` (cK K_t + cC C +
cM M, or cK K_0 with `initial`): every stiffness in the basic system (T^T kb T x, plus PDelta's
geometric stiffness of the current axial force with K_t), the tangent from the trial
displacements (any tangent source: the beam recomputes), K_c from the committed section
tangent; its diagonal from the same function on unit vectors. The launch layer runs it for
elements that apply their operator themselves (`launch_element_operator`, one thread per element,
the force's scatter; the solids keep their pointwise operator), the UniformExcitation mass term
included. Implicit stages now take beams (Rayleigh stiffness damping and nodal masses alone are
fine there). Tests: the operator, its diagonal and M r_d equal the host reference within 1e-12
(Linear and PDelta at a displaced state, lumped and consistent mass, all four Rayleigh terms, the
initial-stiffness variant); Newmark with Newton under base shaking with Rayleigh damping through
`run_model` equals host Newmark on the reference matrices (Eigen LDLT) within 1.5e-12 (lumped)
and 9.8e-13 (consistent) of the peak. Next: step 5 (schema 1.1, asked first), step 6 (system tests
and the LTS checkpoint), todo 22 (nodal masses in the element's stable step).
Step 4c done (2026-11-20): todo 22. Each equation's nodal mass is split equally among the
element DOFs that touch it (`Compiled::nodal_mass_share`, a partition of the assembled mass, so
the element eigenvalue bound stays valid); an element with `NODAL_MASS_IN_STEP` (the beam) adds
its share to its own mass in its stable step (`critical_dt`'s extra mass, gathered by the
stable-step kernels; also the levels of local time stepping), the solids keep their own mass
only (conservative; their bits unchanged). Beams with density 0 run in explicit stages; an
explicit stage refuses a free DOF without any mass, naming the node and the DOF (rule 5 of
"Structures"). Test: a density-0 cantilever whose element masses sit on its nodes gets the same
stable step as the beam with its density (1.660910e-04 both) and runs.
Step 5 done (2026-11-20, approved by the user with option a for `mass_per_length`): schema 1.1
(`schema/v0/README.md` 3.3.1, 3.3.2, 3.4.1), the reader (`/sections`, `/transformations` with
Corotational read and refused by the build, `dispBeamColumn` groups; sections in their own tag
space, materials looked up by kind and tag; beam nodes must have 6 DOFs), `check_supported`
(Corotational, point counts outside 2-5), the writer's version, 13 fixtures, the support table.
Not yet: the Tcl converter (`section Elastic`, `geomTransf`, `element dispBeamColumn`) and
Femora's exporter (the user's side).
Step 6, first part done (2026-11-20): the Tcl converter (`tests/system/femora_example/
tcl_to_femorax.py`) reads `node ... -ndf 6`, `section Elastic`, `geomTransf Linear|PDelta|
Corotational [-jntOffset]`, `element dispBeamColumn ... [-mass m] [-cMass]` and the nodal `mass`
command, and writes schema 1.1; `system.beam_cantilever_conversion` converts a Femora-style Tcl
cantilever (PDelta with a joint offset, -mass plus a nodal mass, base shaking), checks the file's
beam groups, validates it and runs it implicit (Newmark) and explicit (`--explicit`): explicit
against implicit within 1.4e-4 of the peak (their step sizes). Next: the pile in a soil column
against OpenSees and the LTS checkpoint.
The LTS checkpoint done (2026-11-20, `BeamKernels.LocalTimeSteppingWithAPileInSoil`): a steel pile
along the centre line of an undamped 4 x 4 x 8 soil column, its 6-DOF nodes tied to the soil in
x, y, z (equalDOF), a smooth base pulse. The pile's stable step is 17.6 times smaller than the
soil's: LTS takes 6 levels (32 substeps of the fine equations with the two-level scheme), 40 of
the 136 elements in the substeps, an estimated 3.2x over a global run at the pile's step; the
pile's motion under LTS at 0.9 of the soil's step equals a global run at dt / 32 within 3.05e-3
of the peak (the coarse step's time discretization). So the substepping works for beams tied
into soil (the user's question, 2026-11-19); the multilevel scheme (3c) would gain more here,
since every fine equation now takes the finest level's 32 substeps.
The pile in soil against OpenSees done (2026-11-20, `system.pile_in_soil_vs_stored_opensees`,
`tests/system/pile_in_soil/`): a Femora-style Tcl model (a 4 x 4 x 8 stdBrick column, two elastic
layers; an elastic steel pile of seven dispBeamColumn elements on its centre line, its nodes tied
to the soil in x, y, z; nodal masses with the pile's rotary inertia; a base pulse; Newmark with
Newton) run by OpenSees 955ceb0 and, through the converter and schema 1.1, by FemoraX: the pile's
displacements within 1.9e-15 of the peak over 200 steps (stored OpenSees output). Found on the
way: without rotational mass the pile's twist about its axis is a massless rigid mode (the ties
hold only translations), and OpenSees' implicit solve is singular there, as it should be.

## Beams: the force-based beam (plan approved by the user, 2026-11-20)

**What Femora writes:** `element nonlinearBeamColumn tag i j nIP secTag transfTag [-mass m] -iter
maxIters tol` (`force_beam_column.py`; defaults nIP 5, maxIters 10, tol 1e-12), which OpenSees runs
as `ForceBeamColumn3d` with `LobattoBeamIntegration` (`TclForceBeamColumnCommand.cpp`). Ports from
OpenSees 955ceb0: `ForceBeamColumn3d.cpp`, `LobattoBeamIntegration.cpp`, names kept close to the
originals.

**Decisions with the user (2026-11-20):**
- `ForceBeam3d<Section, NIP>`, reusing the elastic section, the Linear and PDelta transformations
  (joint offsets), the mass standard (its own lumped mass with rotary inertia; `-mass` as
  `mass_per_length`, option a), Rayleigh damping in the basic system and the displacement beam's
  matrix-free operator path.
- Integration points: Lobatto 3 to 7 (compile-time buckets; more is refused with a message).
- A non-converged element iteration fails the step: implicit stages retry and substep as Femora's
  recovery does; explicit stages stop, naming the element. This is OpenSees' behaviour too
  (`update()` prints a warning and returns -1, which fails the analysis step).

**Where each update starts (read in OpenSees, 2026-11-20).** OpenSees' `update()` is incremental
from the last *trial* state: `dv = getBasicIncrDeltaDisp()` (the change since the last Newton
iterate), its trial `Se`, `kv`, `vs`, `fs`, `Ssr` carried from iterate to iterate (a warm start),
and three schemes in turn (Newton; the initial flexibility; the initial flexibility first, then
Newton), each with `maxIters` (10 x for the second), then subdivision of `dv` (`maxSubdivisions`,
1 by default: none). FemoraX's element contract computes the trial state from the committed state
(`compute(committed, trial)`), which keeps every kernel variant, the LTS substeps and repeated
evaluations at the same displacement deterministic. So each FemoraX evaluation iterates from the
committed state with the whole increment `v - v_committed`, the same three schemes and the
subdivision. For the elastic section the element is linear: the same result to rounding. For
nonlinear sections (later), the section materials depend only on the committed and the trial
strain, so the converged state is the same within the element tolerance, but not bit for bit
with OpenSees across Newton iterations (docs/deviations.md, with that step's evidence).
State per element: committed `Se` (6), `kv` (36), the basic displacement `v` (6) and per point the
section deformations `vs`, flexibility `fs` and resisting forces `Ssr` (ORDER, ORDER^2, ORDER), and the
section's own state.

**First, a generic contract extension: the element's point state (done 2026-11-20).** History
state existed only as the material's `NSTATE` per integration point. An element may now declare
`POINT_STATE` (doubles per point, at least its material's `NSTATE`; `NSTATE = NGP * POINT_STATE`):
the kernels allocate, commit (swap) and revert that much per point (`point_state_size<E>()` in
`contracts.hpp`; `init_state`, `has_state`), and the element reads it through the same point views.
Chosen over a separate per-element buffer (planned first) because no kernel signature changes: every
kernel already passes the element its points' committed and trial views. The force beam keeps each
point's section data (`vs`, `fs`, `Ssr`, the section's own state) there, and spreads its element
values (`Se`, `kv`, `v`, a flag for a fresh state) over the points' extra slots (a few doubles per
point). An element that declares `POINT_STATE` starts from zeros (its update knows a fresh state).
Existing elements declare nothing: the same state and bits.

**Design.** Element state: the committed basic forces `Se` (6), the element stiffness `kv` (6 x 6,
the inverse of the integrated flexibility) and each point's section deformations and section
state; the element iteration (Neuenhofer-Filippou: from the basic deformation increment, the
section force increments `b(x) dSe`, the section's residual deformations integrated back to the
element, until the basic deformation residual meets `tol`) in fixed-size loops with `maxIters`.
One thread per element first; a team per element with threads over fibers when fiber sections
come (docs/design.md, "Hard parts"). Stable step: the exact 12 x 12 element eigenvalue with the
lumped mass, as the displacement beam. Kernels: the beam's flat force kernel, the operator through
`kv` and the transformation, tangent blocks per node pair.

**Step 1, first part done (2026-11-20):** `physics/elements/force_beam_3d.hpp`, `ForceBeam3d<Sec, NIP>`
(Lobatto 3-7; update from the committed state with OpenSees' three schemes, the integration of `f`
and `vr` by the section codes, `kv = f^-1`, convergence on |dW| < tol; the point state with the
element values in the points' extra slots; a fresh state formed as setDomain does; getResistingForce
and getTangentStiff through the transformation). Test (`test_force_beam_3d`): one element of an
elastic cantilever gives Euler-Bernoulli's tip flexibilities in both planes, axial and torsion to
1e-12 for 3-7 points; force = K u; a committed state gives the same force and scales linearly; rigid
translation gives no force. Against OpenSees (2026-11-20): a reference driver calls ForceBeamColumn3d
with ElasticSection3d and LobattoBeamIntegration in a real Domain (`tests/reference/drivers/
force_beam_column.cpp`, data in `tests/reference/data/element/`): force within 3.4e-16, tangent within
1.6e-16 and initial stiffness within 4.0e-17 for four geometries (offsets included) x 3, 5, 7 points x
two states, Linear and PDelta. Step 1 done. Step 2 done (2026-11-20): the mass, the Rayleigh
damping force, the matrix-free operator and the stable step, shared with the displacement beam
(`physics/elements/beam_common_3d.hpp`, moved from `disp_beam_3d.hpp` unchanged: its OpenSees
comparisons and kernel tests unchanged), with the force beam's own basic stiffnesses: the trial `kv`,
`kv0` from the initial flexibility and the committed `kv` from its state (exact; the damping's
committed stiffness without PDelta's geometric term, as the displacement beam). Tests: an elastic
prismatic member has the displacement beam's mass bit for bit, its stiffness within 8.2e-16 and the
same largest omega^2 (both elements are exact there); the damping force (each factor alone) within
4.9e-16 and the operator and its diagonal within 1.0e-15 of their matrices, Linear and PDelta.
Step 3, first part done (2026-11-20): the force beam through the kernels. In memory (the schema is
step 4): `io::ElementType::ForceBeamColumn` (`io::is_beam` for every beam check), the group's
`max_iterations` and `tolerance`; `ForceBeam3dEntry<3..7>` (the shared beam data from the
displacement beam's adapter); `check_supported` refuses other point counts and Corotational; Rayleigh
stiffness damping refused on force beams in explicit stages as on every beam. The contract keeps
`compute` returning nothing: a failed element iteration is recorded in the trial state (the state flag
-1, `ForceBeam3d::converged`), for the failure check (next part). Test
(`BeamKernels.ForceBeamCantileverRunsAsTheDisplacementBeam`): the elastic cantilever of six force
beams runs as the cantilever of displacement beams under base shaking with alphaM damping:
CentralDifference within 5.0e-13 of the peak, Newmark with Newton within 2.1e-14, Linear and PDelta.
Step 3 done (2026-11-20): the failure check. Batches whose elements record convergence
(`Elem::converged`) answer `first_failed` (a min-reduction over their trial or committed flags);
`InternalForce::failed_element` names the element; only those batches are read, so models without
force beams pay nothing. Implicit stages: after every force evaluation of an attempt (Newton,
ModifiedNewton, Linear), a failed element fails the attempt with a message naming it, so Femora's
retry and substeps take over. Explicit stages: checked on the committed state with the NaN check
(`nan_check_interval`) and at the end of the stage; the run stops naming the element and the step.
Test (`BeamKernels.ForceBeamFailedIterationFailsTheStep`, an impossible tolerance): the element
reports it, CentralDifference stops at the first check, Newmark fails its first step, both naming the
element. Step 4, first part done (2026-11-21, approved by the user with the text as proposed):
schema 1.3 (`schema/v0/README.md` 3.4.2): `forceBeamColumn` element groups (the displacement beam's
attributes, Lobatto `integration_points` 3 to 7, optional `max_iterations` (default 10) and
`tolerance` (default 1e-12)); the reader (1.3; 1.0 to 1.2 still read), 7 fixtures, the writer's
version. Not yet: the Tcl converter (`nonlinearBeamColumn`), the OpenSees system test.
**First GPU build of the beams (Vista gh, 2026-11-21): four nvcc problems, none visible on CPUs.**
(1) A device kernel may not read an element's or section's static `std::array` (`NODE_NDF`, the
section's `CODE`): the section's codes are now a function `code(j)`, and the beam operator's launch
captures the node DOFs as a plain array. (2) `std::array::operator[]` is a host function for nvcc
(warning 20013, not an error): the kernel body then silently did nothing, so the beams' implicit
operator returned zero on the GPU (forces and explicit runs were right); found with a device-side
stage test, fixed with the plain array. (3) A function-local type in a device lambda (DRM's rotation)
and (4) a braced list in a range-for (the reader) do not compile. Rule from now on: a kernel change
is checked on a GPU node before it counts as done, and warning 20013 in new code is treated as an
error (seven old instances remain: implicit constructors and quiet_NaN, in code whose GPU tests
pass). Step 4 done (2026-11-21): the Tcl converter reads `element nonlinearBeamColumn|forceBeamColumn
tag i j nIP secTag transfTag [-mass m] [-iter maxIters tol]` and writes schema 1.3 groups;
`system.force_beam_cantilever_conversion` (the Tcl cantilever as force beams, converted, checked and
run: against its displacement-beam run within 1.4e-12 implicit, 2e-18 explicit). Step 5, first part
(2026-11-21): `system.force_beam_pile_in_soil_vs_stored_opensees`: the pile in soil with force beams
against the stored OpenSees output within 1.9e-15 of the peak. Indirect: the stored output is
OpenSees' dispBeamColumn run; for this elastic prismatic pile OpenSees' two beams are the same member.
Still to do on Stampede3 (the OpenSees reference build is there): store OpenSees' own
nonlinearBeamColumn run of the pile and of a frame.
System tests on Vista (2026-11-21): `tests/CMakeLists.txt` named Stampede3's `.venv`, which does not
resolve on Vista, so CMake registered no system test there (found when two new tests did not change
the count). They now use the preset's interpreter; five run on Vista's CPU and GPU builds (the two
beam conversions, the two piles, the constraints: all pass, the H200 included), and the four that
need the `femora` package are registered only when it is installed.
First H200 numbers (2026-11-21, Vista gh, 40^3, `benchmarks/results/vista-gh-20261121T114509Z-
419b64af4294`, no baseline recorded yet): stdBrick explicit force 103 us (flat atomic) and 171 us
(flat gather); SSPbrick 139 us (flat gather, cached); the undamped column 247 us, with 100 embedded
piles 270 us (+9 %); expand 9.0 us and contract 8.9 us, so the piles' cost on the GPU is the three
small launches (expand u, expand v, contract), not arithmetic: fusing the two expands is the first
optimization candidate. Done (2026-11-21, `expand_slots(u, v)`: one launch, the same bits): the piles
column 270 -> 268 us on the H200 (+9 % -> +8.5 % over the soil alone), 626 -> 614 us on 72 Grace
threads: a small gain, so the piles' remaining cost is the beam batch's own launch and the
contraction, not the expands. OpenSees on Vista (2026-11-21, asked by the user: no more trips to Stampede3 for OpenSees work):
`scripts/vista_opensees.sh` builds the reference OpenSees and the drivers in `build/reference-vista`
with GCC 13.2, NVPL (BLAS / LAPACK) and the system's Tcl 8.6, `-ffp-contract=off`; `../OpenSees` is
read only and Stampede3's `build/reference-s3-intel` is untouched. Checked: the pile against the
stored Stampede3 output within 9.0e-16, the `force_beam_column` driver against its stored data
within 1.2e-18. With it the force beam has its direct reference: OpenSees' nonlinearBeamColumn run
of the pile (stored, `opensees_force_pile.txt`), FemoraX within 2.1e-15 of the peak (and OpenSees'
two beams within 9.0e-16 of each other there). The first gh baseline is recorded
(`benchmarks/baselines/`, approved by the user; its file is named after the node's hostname, which
ties it to one node: to be changed to the node type). Femora in `.venv-vista` (2026-11-21): the four system tests
that need it (single-precision VTKHDF, nonlinear, wide column, Femora's example) now run on Vista
too. `benchmarks/run_all.sh` ignores an inherited OMP_NUM_THREADS; baselines are named by machine
and node type (`tacc-vista-gh-cuda270336.json`). The live OpenSees tests run on Vista
(2026-11-21: the presets' FEMORAX_OPENSEES points at `build/reference-vista`). Step 5 done
(2026-11-21): `system.force_beam_frame_vs_stored_opensees` (`tests/system/force_beam_frame/`): a
two-storey, one-bay 3D frame, one force beam per member (PDelta columns with 5 and 3 points, Linear
girders with 7 and 4 points, the first floor's x girders with rigid joint offsets), unequal nodal
masses so the floors twist, a base pulse, Newmark with Newton, against OpenSees' own
nonlinearBeamColumn run (stored from the Vista build): within 2.9e-15 of the peak on the CPU and
2.1e-15 on the H200 (displacements and rotations of a node per floor, every joint's x). Step 6 done
(2026-11-21): `explicit_force_beams/<n>^3/{disp,force}` (`benchmarks/bench_explicit.cpp`,
benchmarks/README.md): 64,000 beams alone, Vista gh: the displacement beam (3 points) 22 us on the
H200 and 102 us on 72 Grace threads, the force beam (5 points) 407 us and 958 us (the undamped
stdBrick column of 64,000 elements: 99 us and 769 us). The force beam's cost is its update from the
committed state (the 6 x 6 flexibility formed and inverted, five points' state read and written):
an optimization candidate only if a model with many force beams shows it. Not in the gh baseline
yet (a baseline changes only with the user's approval).

**Verification:** closed forms (one element of an elastic member is exact for end forces and
moments: tip deflections and rotations to 1e-12 with one element, unlike the displacement beam);
an OpenSees driver (ForceBeamColumn3d with ElasticSection3d in a Domain: force, tangent, initial
stiffness and mass, bit for bit, both transformations, 3-7 points); bit-identity across kernel
variants; system tests against OpenSees (a cantilever and a frame, then the pile in soil); the LTS
gain from one element per member.

**Steps (one commit each):** (1) the physics with the elastic section, closed forms and the
OpenSees driver; (2) mass, damping, stable step; (3) registry, kernels, operator; (4) schema 1.3
(asked with the exact text), reader, converter; (5) system tests against OpenSees; (6) benchmarks.

## Fiber sections and uniaxial materials (plan approved by the user, 2026-11-21)

**What Femora writes** (`../Femora/src/femora/components/section/fiber/`): `section Fiber tag
[-GJ GJ] { fiber y z A mat; patch rect|quad|circ ...; layer straight|circ ... }`: every building
block of OpenSees' fiber section command; `section RC`, `Aggregator`, `Parallel`. Uniaxial
materials in Femora today: Elastic and Steel01 only (no concrete: Femora's side to add). Ports from
OpenSees 955ceb0: `FiberSection3d.cpp`, `ElasticMaterial.cpp`, `Steel01.cpp`, `Concrete02.cpp`.

**Decisions with the user (2026-11-21):**
- The fiber section is complete from the start: every patch and layer is a list of fibers
  (y, z, area, material), and the section takes any list.
- Uniaxial materials in tiers, not all of OpenSees' (about 165 headers, most of them not fiber
  materials): first Elastic, Steel01, Concrete02; then Steel02, Concrete01, ElasticPP, Hardening,
  ENT; then Concrete04/06, ReinforcingSteel, Hysteretic, SteelMPF, ConcreteCM and the wrappers
  (MinMax, InitStrain, Parallel, Series); any other when a model names it. Each is one header, one
  case in the dispatcher and one OpenSees strain-path test. Anything not ported is refused with a
  message.
- Mixed materials in one section: the material is chosen per fiber at run time from the registered
  list (`physics/materials/uniaxial/uniaxial.hpp`: a type and up to 7 parameters per material,
  `kUniaxialState` = 8 doubles of state per fiber and buffer), fibers grouped by material: one
  section kernel, not one instantiation per material combination.
- Fiber counts: compile-time size classes (for example up to 32, 128 and 512 fibers); a section
  takes the smallest class that holds it, more is refused with a message.
- **GPU layout: a team of threads per beam element, the threads sharing the fibers** (the user's
  choice). The fiber loops are written with `inner_for` / `inner_reduce` from the start (each
  fiber reads and writes its own state only; the sums over fibers in a fixed order, so every lane
  split gives the same bits). The one-thread-per-element layout stays: CPUs use it, and it is the
  reference the team layout is tested against bit for bit. The force beam's element iteration is
  sequential; the fiber work inside each pass is what the team shares, and its convergence
  decision is a pure function of the reduced values, the same on every lane.
- Known difference from OpenSees: the force beam iterates from the committed state (OpenSees: from
  the last Newton iterate), so with yielding fibers results agree within the element tolerance, not
  bit for bit; measured and recorded in docs/deviations.md at step 3.

**Steps (one commit each):** (1) the uniaxial contract (`UniaxialMaterial` in `contracts.hpp`) with
Elastic, Steel01, Concrete02, each bit for bit against the OpenSees class along strain paths with
commits and thrown-away trials; (2) the fiber section (`FiberSection3d`: P, Mz, My from the fibers,
elastic torsion GJ), against OpenSees along moment-curvature paths in both axes with axial load;
(3) both beams with the fiber section (the force beam's nonlinear iteration; element drivers);
(4) kernels, state, the team layout; CPU and H200; (5) schema 1.4 (asked with the exact text):
uniaxial materials, fiber sections as explicit fiber lists; the converter discretizes patches and
layers as OpenSees does; (6) system tests against OpenSees: a cyclic pushover of an RC cantilever,
a yielding frame under shaking; (7) benchmarks (flat against team, by fiber count). Then the next
material tiers and the RC, WF, Aggregator and Parallel sections.
Step 1 done (2026-11-21): `physics/materials/uniaxial/` (`elastic_uniaxial.hpp`, `steel01.hpp`,
`concrete02.hpp`, the dispatcher `uniaxial.hpp`), the `UniaxialMaterial` concept. A state of zeros
is each material's initial state (Steel01 keeps its shifts minus one and which of its two tangents
is current; Concrete02 a flag for its tangent), so fresh buffers need no initialization. Against
OpenSees (reference driver `uniaxial_material`, data in `tests/reference/data/uniaxial/`, from the
Vista build): 8 parameter sets x 6 strain paths, every stress and tangent bit for bit (14,080
values), through the dispatcher and strided state; closed forms (Steel01's bilinear kinematic
law, Concrete02's envelopes).
Step 2 done (2026-11-21): `physics/sections/fiber_section_3d.hpp`, `FiberSection3d<NF>` (NF the
size class; each fiber's strain `d0 - y d1 + z d2` from the centroid as OpenSees accumulates it,
the material by the dispatcher, the resultants and the tangent summed in the section's fiber
order, elastic torsion; one `inner_for` over the fibers writing each fiber's two results to the
caller's work array, then `inner_reduce` per entry). Fibers are kept in the section's order, not
grouped by material: OpenSees sums in that order and a regrouping would change the last bits.
The uniaxial materials gained their committed tangent (Elastic keeps its strain for it). Against
OpenSees (reference driver `fiber_section`, data in `tests/reference/data/section/`): three
sections (an RC rectangle off the origin with core, cover and bars: 84 fibers; a Steel01 I shape;
elastic, steel and concrete fibers with -noCentroid) x four paths (bending about z under
compression, about y, biaxial cycles, a random walk; commits and thrown-away trials): the initial
tangent, every resultant and every tangent entry bit for bit (43,032 values); a reversed lane
order gives the same bits and state; the committed tangent equals the tangent just computed.
Closed forms: elastic fibers give EA, EIz, EIy of the rectangle; the tangent is the derivative of
the resultants on a yielding section. Open for step 4: the section's Params hold the fiber table
(28 bytes per fiber of the size class per parameter set); check how the kernels pass Params
before choosing the classes.
Step 3 done (2026-11-21): both beams take the fiber section with no change to their code
(`ForceBeam3d<FiberSection3d<32>, 5>`, `DispBeam3d<FiberSection3d<32>, 3>`). Against OpenSees
(reference driver `fiber_beam_column`: ForceBeamColumn3d and DispBeamColumn3d with a 32-fiber RC
section in a Domain, Linear and PDelta; a 3 m column driven through lateral cycles of 0.3 %, 1 %
and 2.5 % drift in both directions with axial shortening and twist, one update and one commit per
step, 120 steps; the tangent's first entry goes from 26,769 to -360:
the column softens): the displacement beam's force and tangent bit for bit (18,864 values per file); the
force beam's force within 3.2e-15, its tangent within 5.8e-15 and its initial stiffness within
8.8e-18 of the peak (the element iteration converged at every step; the last bits are the 6 x 6
inversions). So the force beam's nonlinear iteration (written with the elastic section, first run
with yielding fibers here) agrees with OpenSees when both start from a committed state; the
difference across Newton iterates (OpenSees warm-starts from its last trial state) shows only in
system runs and is measured at step 6.
Step 4, first part (2026-11-21): the fiber section through the kernels, in memory
(`io::FiberSection3dData`: the fibers, each fiber's material index and the section's uniaxial
parameter sets, resolved; `io::UniaxialData`), the registry's `FiberSection3dEntry<NF>` (the
smallest size class that holds the fibers; class 32 only so far: each class is one more
instantiation of the nine beam kernels), the section's `initial_state` (zeros). Test
(`BeamKernels.ForceBeamCantileverRunsAsTheDisplacementBeam`): the cantilever with a fiber section of
four elastic fibers placed to give the elastic section's EA, EIz, EIy runs as the elastic-section
cantilever, CentralDifference within 6.2e-14 and Newmark with Newton within 3.2e-15 of the peak,
both beams, Linear and PDelta: the fiber state is allocated, updated and committed by the kernels.
Not yet: a yielding member through the kernels against a host recurrence, the team layout over the
fibers, the classes 128 and 512, `check_supported` messages (more fibers than the largest class).
Size class 128 and the refusals (2026-11-21): `FiberSection3dEntry<128>` (a section takes the
smallest class that holds its fibers; the cantilever with 48 fibers, 44 of them without area, runs
as the elastic section's); `check_supported` refuses a section with more than 128 fibers
(`io::kMaxFibers`), more than 4 uniaxial materials, no fibers, or a material index or type it does
not know, each with a message. Class 512 waits for the build-time numbers on nvcc.
A yielding member through the kernels (2026-11-22, gg node: CPU presets only; the H200 run of this
test is owed on the next gh node): `BeamKernels.YieldingFiberCantileverFollowsTheHostRecurrence`:
the cantilever with a section of 24 Steel01 fibers under a base cycle that yields it (the peak
falls from 1.48e-5 to 1.17e-5; 15,504 to 19,872 fiber-steps on the hardening branch),
CentralDifference through `run_model` against a host recurrence that calls the element's own
`compute<false>` and commits after every step: within 2.1e-12 of the peak, displacement and force
beams, Linear and PDelta (2.1e-12 on the H200 too).
Step 5 done (2026-11-22, approved by the user with the text as proposed: explicit fibers in the
file, the limits the build's): schema 1.4 (`schema/v0/README.md` 3.3.1, 3.3.3):
`/materials/uniaxial/<tag>` (Elastic, Steel01, Concrete02 with OpenSees' optional arguments and
defaults; Concrete02's signs and short form as OpenSees' constructors) and `/sections/<tag>` of
type `Fiber` (`GJ`, `compute_centroid`, `fibers`, `fiber_materials`); the reader (1.4; 1.0 to 1.3
still read; each section holds its resolved uniaxial parameter sets), 23 fixtures, the writer's
version. The Tcl converter reads `uniaxialMaterial` and `section Fiber tag -GJ GJ [-noCentroid]
{ fiber; patch rect|quad|circ; layer straight|circ }` and turns patches and layers into fibers
with OpenSees' own operations in OpenSees' order (the single fibers, then the patches' cells, then
the layers' bars: QuadPatch / QuadCell, CircPatch / CircSectionCell, StraightReinfLayer,
CircReinfLayer), exact to the last digit (the code for Femora's export to copy).
Step 6 done (2026-11-22, CPU; the H200 run is owed): `system.fiber_beams_vs_stored_opensees`
(`tests/system/fiber_beams/`, OpenSees 955ceb0 from the Vista build, stored): (i) a 3 m RC column
of six dispBeamColumn elements (rect patches, straight layers, PDelta) under a base burst to 2 %
drift: within 6.6e-15 of the peak; (ii) a circular RC pier of two force beams (circ patches, a circ
layer, a single fiber): 1.1e-10; (iii) a two-storey frame, one force beam per member, RC columns
and steel I girders (quad patches, Steel01 with isotropic hardening), 0.114 m at the roof
(1.8 % of its height): 7.3e-11. The
force-beam cases run at `-iter 30 1e-16`: the difference from OpenSees' warm start is the element
tolerance's (1e-12: up to 8e-5 after the pier's cover crushes; 1e-20: 1.9e-13; docs/deviations.md,
"Force-based beams with yielding sections"). The circular section with displacement beams agrees
within 4.5e-15, so the converter's circular cells and bars are OpenSees'.
The second tier of uniaxial materials, physics (2026-11-22): `steel02.hpp` (Giuffre-Menegotto-Pinto
with isotropic hardening; its tangent is not stored: the committed one is the same expression of
the stored values), `concrete01.hpp` (OpenSees' `setTrial`, the function a fiber section calls,
which differs from `setTrialStrain` in one comparison), `elastic_pp.hpp` (OpenSees moves the plastic
strain in commitState: the trial state holds what the commit would give), `ent.hpp`. A fiber now
has 10 doubles of state per buffer and up to 10 parameters (Steel02's; 8 and 7 before). Against
OpenSees (the `uniaxial_material` driver, now calling `setTrial` as a fiber section does; the first
three materials' data unchanged bit for bit): 10 more parameter sets x 6 strain paths, every stress
and tangent bit for bit (31,680 values for the seven materials), and each committed tangent equal
to the tangent just computed. Not reachable from a model file until their schema types are added
(asked first). Not ported: Steel02's initial stress.
Hardening (2026-11-22): `hardening.hpp`, from the committed state. OpenSees' HardeningMaterial keeps
its trial plastic strain from one setTrialStrain to the next (an elastic trial does not reset it,
revertToLastCommit does nothing), so a plastic iterate followed by an elastic one commits the
plastic iterate's plastic strain: wrong, and dependent on the path of iterations. With one trial
per commit FemoraX is OpenSees bit for bit (18 paths, 5,280 values); with the driver's discarded
trials OpenSees' own stresses change in 1,928 steps by up to 7.6 times the peak while FemoraX's do
not change (docs/deviations.md, "HardeningMaterial").
Step 7, first part (2026-11-22, CPU): `explicit_force_fiber_beams/<m>^3/{disp,force}_<nf>`
(benchmarks/README.md): 8,000 beams with an RC fiber section on 144 Grace threads, one thread per
element: the displacement beam 148 us (32 fibers) and 373 us (100 fibers), the force beam 643 us
and 2,129 us; about 20 ns per fiber update and core. The H200 numbers, flat against the team
layout, come with the team layout on a gh node.
Schema 1.5 (2026-11-22, approved by the user with the text as proposed): the `/materials/uniaxial`
types `Steel02` (OpenSees' three constructors: the transition and the isotropic-hardening
parameters optional in groups; `sigInit` refused when not 0), `Concrete01`, `ElasticPP` (`epsyP`,
optional `epsyN`, `eps0`), `ENT`, `Hardening` (`E`, `sigmaY`, `H_iso`, `H_kin`); the reader (1.0 to
1.4 still read), 11 fixtures, the converter. `system.fiber_beams_vs_stored_opensees` gained two
columns of displacement beams: Concrete01, ENT, Steel02 and ElasticPP in one section, within
4.9e-15 of OpenSees; a steel box of Hardening fibers, within 1.8e-15 for the first 575 steps, then
7.5e-5: there OpenSees commits a plastic strain from an earlier Newton iterate (the first
unloading iterates after the shaking), the deviation of docs/deviations.md seen in a real run.
The beams' stored operator (2026-11-22, CPU; the H200 run is owed). Found by timing the fiber
system models: every Krylov iteration updated every section of every beam again (the beams'
`operator_apply` recomputed the element state at each application: the full element iteration of a
force beam over all its fibers), 13 to 27 times per Newton iterate. Now a beam declares `NTANGENT`
(114 doubles per element: the basic force and the current, initial and committed basic
stiffnesses), `store_tangent` (one state determination) and `operator_apply_stored`; with
`TangentSource::Stored` (what a stage with history state uses) the batch keeps these per element
(`launch_element_store_tangent`) and the operator and its diagonal apply them. The same numbers as
before, so the same bits (`BeamKernels.OperatorEqualsTheReferenceAssembly`: stored against
recomputed, bit for bit; the system results unchanged to the last digit). One Grace core, the whole
run: the two-storey fiber frame 7.17 s -> 1.21 s (OpenSees 0.65 s), the RC pier of force beams
0.60 s -> 0.24 s, the RC column of six displacement beams 2.10 s -> 0.78 s (OpenSees 0.13 s). What
remains against OpenSees on such small models: two state determinations per Newton iterate (the
force, then the stored tangent: to be fused), and the Krylov iterations of a 48-equation system
that a direct solve does at once (a small-model direct solver behind `LinearSolver` is the
candidate: to be planned with the user).
Larger frames (2026-11-22, Vista gg, asked by the user; orientation, not a baseline): regular 3D
frames, one force beam per member (5 points, `-iter 30 1e-16`), 100 Newmark steps with Newton under
a base motion, OpenSees with UmfPack on one core against FemoraX (GMRES or CG with Jacobi):
16 elements (fiber sections) 0.12 s against 0.19 s (1 thread); 650 elements 4.7 s against 4.8 s
(1 thread) and 1.25 s (16 threads); 4,500 elements 53.1 s against 33.8 s and 3.6 s; 4,500 elements
with elastic sections 34.6 s against 27.7 s and 2.9 s. The Krylov iterations per step stay near 25
from 650 to 4,500 elements (the mass term dominates at this step, as in the soil columns), so the
iterative solver overtakes the sparse direct one between 650 and 4,500 elements on one core, and
threads add about 9x at 4,500. The displacements agree within 1e-11 (16 elements), 2.5e-13 and
1.0e-13 (fiber), 5.4e-15 (elastic). Every element iteration converged at 1e-16 in both programs.
The same frames explicit (asked by the user: the structures of an SSI run are explicit):
ExplicitDifference, 500 steps of 1e-3 s (the stable step 1.1e-3 to 1.6e-3 with these nodal masses),
OpenSees with `system Diagonal` and `algorithm Linear` on one core against FemoraX: 16 fiber beams
0.26 s against 0.069 s (1 thread); 650 fiber beams 5.5 s against 1.87 s (1 thread) and 0.20 s
(16 threads); 4,500 fiber beams 37.5 s against 13.9 s and 1.07 s; 4,500 elastic beams 9.0 s against
1.56 s and 0.14 s. So an explicit step of force beams costs FemoraX 2.7 to 5.8 times less than
OpenSees on one core, and 27 to 65 times less on 16 threads of a gg node. The displacements agree
within 6.9e-12, 1.8e-13, 3.8e-14 (fiber) and 2.5e-15 (elastic). The H200 numbers are owed.
The H200 check of the gg node's work (2026-11-22, Vista gh): one nvcc problem, in the beams' stored
operator: a device lambda may not first-capture a variable inside `if constexpr` (the host compilers
accept it); the stored form is now a helper function (`element_operator_stored`). Then all four
presets pass (305 / 310 / 305 / 306 tests). On the H200: the RC column of displacement beams within
3.9e-15 of OpenSees, the tier-2 column 2.6e-15, the pier and the frame of force beams 1.1e-10 and
7.3e-11 (as on the CPU), the Hardening column 9.3e-15 before OpenSees' stale plastic strain; the
yielding cantilever through the kernels within 2.4e-12 of the host recurrence; no warning 20013 in
the fiber, uniaxial or aggregator code.

Step 4 done (2026-11-22, H200): **the lane layout** (the user's choice for GPUs). `section_update`
(`contracts.hpp`) hands a section the launch layer's inner-loop context and work memory when the
section takes them (FiberSection3d; every other section its plain update); both beams have
`compute_lanes` (the old `compute` is its serial case); `launch_lanes` (`element_kernels.hpp`)
runs one team per element with `simd_width()` vector lanes, the fibers' work array and the
reductions' terms in team scratch, every lane running the element's own code with the same values
and one lane emitting. `ForceSettings::fibers` (Auto, Flat, Lanes; `_fibersflat`, `_fiberslanes`
in the settings' text). Test (`BeamKernels.FiberBeamsLaneLayoutGivesTheFlatLayoutsBits`: a
yielding cantilever of Steel01 and Concrete02 fibers, loaded, reversed and reloaded with commits,
both beams): bit for bit on CPU backends (one lane), within 2.5e-16 of the peak on the H200 with
32 lanes (two different kernels, which nvcc contracts differently, as cached against recomputed
geometry).
Step 7 done (2026-11-22, H200; `explicit_force_fiber_beams/<m>^3/{disp,force}_<nf>_{flat,team}`,
us per force evaluation, flat / lanes):

| beams | disp, 32 fibers | disp, 100 fibers | force, 32 fibers | force, 100 fibers |
|---|---|---|---|---|
| 343 | 178 / 44 | 561 / 87 | 1,726 / 492 | 5,305 / 1,030 |
| 1,000 | 175 / 50 | 550 / 104 | 1,684 / 700 | 5,714 / 1,475 |
| 2,744 | 179 / 123 | 732 / 311 | 1,825 / 1,670 | 6,497 / 3,637 |
| 3,375 | 178 / 157 | 748 / 393 | 1,933 / 2,085 | 6,762 / 4,576 |
| 8,000 | 256 / 311 | 820 / 785 | 2,212 / 4,276 | 7,593 / 9,249 |
| 27,000 | 424 / 968 | 1,425 / 2,441 | 3,813 / 14,132 | 12,588 / 29,851 |

As expected from how a GPU works: with few beams one thread per element leaves the device idle
(the flat time hardly changes from 343 to 3,375 beams: it is one thread's time through an
element), and the lanes use it (4 to 6 times faster at 343 beams, 2.4 to 5 at 1,000); with many
beams the flat layout already fills the device and the lanes' repeated element code costs (2 to 4
times slower at 27,000). The crossover is near 3,000 beams with 32 fibers and 8,000 with 100, so
Auto takes the lanes for a batch of at most 80 elements per fiber of its size class
(`fiber_lanes_share`: 2,560 for the class 32, 10,240 for the class 128) on devices with
`simd_width() > 1`.
What these numbers also say: fiber beams are expensive on the GPU. 8,000 force beams with 100
fibers take 7.6 ms on the H200 against 2.1 ms on 144 Grace threads (and 1,000 take 1.5 ms with the
lanes, several times the 0.1 to 0.25 ms of a 64,000-element soil column), so the structure, not
the soil, would set the cost of an explicit SSI step with fiber beams on a GPU. Candidates, to be
measured: one pass for the section's nine reductions (each is a lane loop and a synchronization
today), several elements per team when a section has fewer fibers than lanes, the force beam's
element iteration (the elastic start costs a full pass), and the team's scratch traffic.
GPU fiber kernels, first two fixes (2026-11-22, H200; decided with the user: one fix at a time,
each measured, kept only if it helps, nothing made slower):
(a) One pass over the fibers. `inner_reduce_n` (`physics/common/inner.hpp`, `exec/inner_kokkos.hpp`):
N sums in one lane loop and one synchronization; FiberSection3d's update is one such pass (each
fiber's material update and its nine terms), where it was ten lane loops and nine
synchronizations. The same sums in the same order: CPU results unchanged bit for bit (the OpenSees
comparisons included). H200, 1,000 beams, lanes: displacement beam 50 -> 43 us (32 fibers),
104 -> 96 us (100); force beam 700 -> 664 us and 1,475 -> 1,494 us; the flat layout gained 10 to
14 %. A small gain: the reductions were not the cost.
(b) The fiber state contiguous per section point, on devices. `state_of` gives elements with
lane-parallel sections `value[(e NGP + gp) POINT_STATE + k]` (stride 1) instead of the structure of
arrays `value[k nPoints + e NGP + gp]`, which put every value of every fiber nPoints doubles apart
(one cache line and page per value, for a team working on one element). No physics change (the
strided views). H200, lanes, after (a): 1,000 beams: displacement beam 43 -> 37 us and 96 -> 84 us,
force beam 664 -> 486 us and 1,494 -> 729 us; 8,000 beams: force beam with 100 fibers 9,400 ->
4,425 us (now below the flat layout's 5,405 us), with 32 fibers 4,069 -> 2,977 us (flat 1,743 us).
On CPU backends the same layout was mixed (72 Grace threads, 8,000 displacement beams: 32 fibers
357 -> 154 us, 100 fibers 856 -> 1,290 us; the rest within 10 %), so CPUs keep the structure of
arrays (`kDeviceSpace`) until that is understood.
Where fiber force beams stand on the H200 after both (100 fibers): 1,000 beams 729 us (5,714 us with
one thread per element at the start of the day), 8,000 beams 4,425 us, against 327 us and 3,236 us
on this node's 72 Grace threads. Still open: several elements per team for small sections, the
force beam's element iteration, the single lane's ordered sums (900 additions per section update
with 100 fibers).
(c) Two experiments (H200, 1,000 beams, 100 fibers) that say where a force beam's time goes after
(a) and (b): with elastic fibers the lanes take 290 us (flat 305 us; Concrete02 and Steel01: 730
and 5,138 us), and with one pass forced (an infinite element tolerance) 351 us (flat 1,339 us). So
in the lane layout the fibers' materials are no longer the cost; what remains is the number of
passes (about 3.8 from a fresh state) and what each evaluation repeats on every lane. One such
item removed: `update()` formed the sections' initial flexibility at every evaluation (a serial
pass over all the fibers, on each lane) though only the second and third schemes use it; it is now
formed when the first scheme has not converged (the same values when used: the same bits).
The benchmark changed with it: `explicit_force_beams` and `explicit_force_fiber_beams` now time a
step from a committed state at a new displacement (before: a fresh state at every call, which costs
a force beam its initial stiffness and more passes, once in a real run), so their numbers are not
comparable with the earlier ones. H200, the new benchmark, eager -> lazy: 1,000 force beams, lanes:
393 -> 374 us (32 fibers), 488 -> 447 us (100 fibers); 8,000 beams: 2,620 -> 2,508 us and 2,909 ->
2,676 us: 5 to 8 %. The new benchmark's other numbers (H200): 1,000 displacement beams 37 / 84 us
(lanes), 8,000: 217 / 548 us; one thread per element, 1,000 force beams: 1,081 / 3,088 us.
H200 against this gh node's 72 Grace threads, the new benchmark, force beams (us, the H200's better
layout / CPU): 1,000 beams 374 / 124 (32 fibers) and 447 / 242 (100 fibers); 8,000 beams 1,267 /
1,071 and 2,676 / 2,437; displacement beams with 100 fibers, 1,000: 84 / 78. So fiber force beams
on the H200 are level with 72 CPU cores at 8,000 beams and 2 to 3 times slower at 1,000.

**Decided with the user (2026-11-22): the first version before optimization.** The user's target
is a million nonlinear soil bricks with 100,000 nonlinear fiber force beams over 30 s of shaking,
explicit. Scaled from the separate benchmarks (not a combined run): the soil 80 to 210 ms per step
(PDMY in stdBrick), the beams 15 to 45 ms, so 4 to 10 hours at the soil's step of 2e-4 s and 17 to
42 hours at the 5e-5 s the structure imposed on the user's basin; local time stepping (soil at its
own step) would bring the second to about 6 to 16 hours once it takes damping and material state.
The soil is 70 to 90 % of a step there, so the fiber-beam fixes stop here, and optimization as a
whole (the nonlinear soil kernel on the H200, local time stepping's remaining steps, the force
beam's repeated element work) waits for the first version: the model must run end to end before
its real profile is measured. The order for completing the beams: (1) the Aggregator section's
kernels, schema and OpenSees system test; (2) the Parallel section; (3) beam output for recorders
(element output is refused for beams today: section forces, fiber stress and strain); (4) Uniform
damping on beams (on the basic forces); (5) element loads on beams; then (6) Corotational, (7)
Truss, (8) more uniaxial materials as models ask. Items 1 to 5 are the structural first version.
To watch at (1): every Aggregator combination is one more section entry times the nine beam
kernels in the nvcc build; the displacement beam ignores shear responses, so an aggregated section
there can run as its base section (no new instantiation), which leaves the five force beams.

## Aggregator and Parallel sections (plan approved by the user, 2026-11-22)

**Decisions with the user (2026-11-22):**
- `section Aggregator` (a base section plus uniaxial materials as further responses, typically the
  shears Vy and Vz) and `section Parallel` (sections acting together) are ported. Each with its
  OpenSees comparison, one commit per step; the schema text asked first.
- Femora's `section RC` and `section WFSection2d` are dropped from FemoraX's target: OpenSees
  (955ceb0) rejects both as Femora writes them ("could not create section RC"; WFSection2d's
  material tag comes first), and both are 2D sections. Femora builds RC and wide-flange sections as
  `section Fiber` (rect or quad patches, bar layers), which both programs run in 3D
  (`tests/system/fiber_beams/make_fiber.py` has examples). Femora's side.
- Femora's force-beam default becomes `-iter 30 1e-16` (Femora's side): 7 % (FemoraX) and 3 %
  (OpenSees) slower on the fiber frame than `-iter 10 1e-12`, and the two programs then agree within
  1e-10 instead of 1e-9 to 1e-4 (docs/deviations.md). Tested in kN and m only: the test is an
  absolute energy, so N and mm models are to be tried before relying on it.

**Design.** `SectionAggregator<Base, Codes...>`: the added responses are compile-time, as every
section's `code(j)` (one instantiation per combination a model uses: Vy; Vy and Vz first); each
addition is a uniaxial material chosen at run time by the fiber dispatcher; state: the base's, then
`kUniaxialState` per addition. The force-based beam already integrates every response by its code
(a Timoshenko member with shear springs); the displacement-based beam ignores shear responses, as
OpenSees' DispBeamColumn3d does. OpenSees calls an addition's `setTrialStrain`, a fiber section
`setTrial`: they differ for Concrete01 only (one comparison), which is refused as an addition.
Parallel: restricted at first to Elastic and Fiber sections of the same responses, the rest
refused with a message.

**Steps (one commit each):** (1) the Aggregator's physics; closed forms; an OpenSees element driver
(ForceBeamColumn3d with a SectionAggregator); (2) registry, kernels (CPU and H200); (3) schema
(asked with the exact text), reader, converter; (4) a system test against OpenSees; then the same
for Parallel.
Step 1, first part done (2026-11-22): `physics/sections/section_aggregator.hpp`. Tests
(`test_section_aggregator`): the base's block with the additions on the diagonal (update, initial
and committed tangent, the additions' state after the base's); one force-based element of a
cantilever with elastic shear springs Vy and Vz has the Timoshenko tip flexibility
`L^3 / (3 E I) + L / (G As)` in both planes within 1e-12 for 3, 5 and 7 points, and unchanged axial,
torsional and rotational flexibilities.
Step 1 done (2026-11-22): against OpenSees (reference driver `aggregator_beam_column`:
ForceBeamColumn3d with a SectionAggregator of an ElasticSection3d and elastic Vy, Vz in a Domain;
four geometries with joint offsets x 3, 5, 7 points x two displacement fields, Linear and PDelta):
the force within 3.4e-16, the tangent within 4.0e-17, the initial stiffness within 2.0e-17. Next:
step 2 (registry and kernels: the combinations Vy and Vy + Vz on the Elastic and Fiber sections).
Step 2, first part (2026-11-22): in memory (`io::AggregatorSectionData`: a copy of the base
section, the added uniaxial materials and their codes, resolved) and the registry's
`SectionAggregatorEntry<Base, Codes...>`, registered for Vy and Vz (in that order) on the Elastic
section and on the fiber class 32; any other combination is an unsupported pair. Test
(`BeamKernels.AggregatorSectionsRunThroughTheKernels`): a cantilever of force beams with shear
springs, on an elastic and on a fiber base: the force kernel equals the elements' own host forces
bit for bit on the CPU, and the springs change the force by half its peak. Not yet: explicit and
implicit runs against a host recurrence, the lane layout for an aggregated fiber section (it runs
one thread per element: the aggregator does not forward the lanes yet), the displacement beam
running an aggregated section as its base section (it compiles the full combination today).
Step 2 done (2026-11-22, H200): the runs and the lanes. The aggregator hands the launch layer's
lanes and work memory to its base section (`NWORK`, `MAX_FIBERS` from the base; a beam is
lane-parallel when its section has work memory), its additions running on every lane with the same
values. Tests: `BeamKernels.AggregatorCantileverFollowsTheHostRecurrence` (the PDelta cantilever of
force beams with an elastic Vy spring and a Steel01 Vz spring that yields, on the elastic base and
on a base of 24 yielding Steel01 fibers): CentralDifference through `run_model` against the host
recurrence with the elements' own `compute<false>` within 7.7e-13 and 1.3e-12 of the peak, Newmark
with Newton against host Newmark with Newton on the elements' own force and tangent within 8.0e-14
and 3.1e-13 (CPU; the H200: 7.6e-13, 1.5e-12, 8.0e-14, 3.1e-13); the lane layout of an aggregated
fiber section against the flat one, bit for bit on CPUs and within 1.5e-16 of the peak on the H200
(`FiberBeamsLaneLayoutGivesTheFlatLayoutsBits`, its third case). Seen while writing the
test: at four times that step Newton cycles between the two branches of a bilinear Steel01 fiber,
in the host reference at the same step as in the run (the material's corner, not a kernel matter;
Femora's retry and substeps are the answer in a model). Still open: the displacement beam running
an aggregated section as its base section (build time on nvcc).
Steps 3 and 4 done (2026-11-22; schema 1.6 approved by the user for both section types, with the
text as proposed): `/sections/<tag>` of type `Aggregator` (attr `section`, datasets `materials`,
`responses` in OpenSees' codes) and of type `Parallel` (dataset `sections`); the reader resolves
sections made of sections after the others (a missing part, a section inside itself or a cycle is
invalid), 23 fixtures; the converter reads `section Aggregator tag mat code ... -section base` and
`section Parallel tag sec ...`. The registry's Aggregator entries take Vy and Vz in either order
of the command, on the Elastic section and on both fiber classes (the class 128 added: a real RC
section has more than 32 fibers; 17 material entries now, so the kernels' generated translation
units went from 16 to 20); `check_supported` names what is refused (another combination of
responses, Concrete01 as an addition, every Parallel section until its kernels). Against OpenSees
(`system.fiber_beams_vs_stored_opensees`, two more models: a 2 m squat pier of two force beams with
a Steel01 shear spring Vy that yields and an elastic Vz): on an elastic base section within 3.9e-15
of the peak; on the RC fiber section (68 fibers) within 4.6e-11 for the 473 steps before its
concrete softens, 2.0e-3 after: from that step OpenSees' own result changes by 2.7e-4 when only its
Newton tolerance changes, FemoraX's by 8.5e-10 (docs/deviations.md, "Force-based beams with
yielding sections").
Parallel, step 1 done (2026-11-22): `physics/sections/parallel_section.hpp`,
`ParallelSection<Secs...>` (sections of the same responses; the resultants and tangents added from
zero in the command's order, as OpenSees; the sections' states one after the other; the lanes and
work memory handed to each section with an inner loop; the mass properties added). Tests
(`test_parallel_section`): two elastic sections are the elastic section of the summed stiffnesses;
against OpenSees (reference driver `parallel_beam_column`: an ElasticSection3d, a steel jacket,
acting with the 32-fiber RC section in ForceBeamColumn3d and DispBeamColumn3d, the column of
`fiber_beam_column` through the same yielding cycles, Linear and PDelta): the displacement beam's
force and tangent bit for bit (18,864 values per file), the force beam's within 3.0e-16 and
3.9e-16 of the peak. Next: the registry entries (which combinations: each is one more
instantiation of the nine beam kernels), `check_supported`, a system test.
Parallel, step 2, first part (2026-11-22): the registry's `ParallelSectionEntry<A, B>`, registered
for an Elastic section with a Fiber section of either class, named in either order (19 material
entries); `check_supported` refuses other Parallel sections with a message. Test
(`BeamKernels.ParallelSectionsRunThroughTheKernels`): a cantilever of force beams with an elastic
section acting with 24 yielding Steel01 fibers, three force evaluations with commits: the kernel
equals the elements' own host force bit for bit on the CPU and within 9.0e-17 of the peak on the
H200. Not yet: runs against a host
recurrence.
Parallel, the system test (2026-11-23, Lonestar6, CPU): `system.fiber_beams_vs_stored_opensees`
gained two models, a 3 m column whose section is `section Parallel` of an elastic jacket and the
68-fiber RC section (the jacket named first), shaken to 4 % drift (0.129 m): six displacement
beams within 4.3e-15 of OpenSees, two force beams (`-iter 30 1e-16`) within 2.4e-11. With it
the five items of the structural first version are in (Aggregator, Parallel, beam output,
Uniform damping on beams, element loads).
The order after Parallel, changed with the user (2026-11-22): Truss, then Femora's
SteelConcentricallyBracedFrame3D on a fixed base as the verification model of the structural
toolbox (modes from the host-assembled K and M against OpenSees' `eigen`, gravity, a push, shaking;
elastic fibers first, then Steel01; the results kept as a table and the test in the regular check),
then beam output, Uniform damping on beams and element loads (docs/handoff.md).

## Truss (the braces; agreed with the user, 2026-11-22)

**What Femora writes:** `element trussSection tag i j secTag [-rho rho] [-cMass flag] [-doRayleigh
flag]` (`../Femora/src/femora/components/element/truss.py`; its braced frames give the braces
`rho = 0` and put the mass on the nodes). Port of OpenSees 955ceb0 `TrussSection.cpp`.

**What the element is (read in OpenSees):** the axial strain along the bar's initial direction is
the section's P deformation, every other deformation zero; the force and the stiffness are the
section's P response along the direction cosines (a fiber section works as an axial spring).
Small displacements: a brace yields but cannot buckle (that needs a fiber beam with an
imperfection and Corotational). Mass: rho per length on the translations only, lumped or
consistent; on 6-DOF nodes the rotations get nothing from the bar.

**Decisions with the user (2026-11-22):**
- Rayleigh damping follows OpenSees' flag: none unless `-doRayleigh 1` (Femora's `doRayleigh`,
  default 0), so the same Femora model means the same in both programs; with the flag, stiffness
  damping is refused in explicit stages as on every beam.
- Uniform damping: OpenSees' TrussSection has no `setDamping` ("Damping is yet to be
  implemented": braces run undamped there, as SSPbrick). Whether FemoraX damps braces is decided
  with Uniform damping on beams.

**Steps (one commit each):** (1) the physics, closed forms, the OpenSees driver; (2) registry,
kernels (CPU and H200); (3) the schema text (asked), reader, converter; (4) Femora's braced frame
as the system test ("Aggregator and Parallel sections", the order after Parallel).
Step 1 done (2026-11-22): `physics/elements/truss_section_3d.hpp`, `TrussSection3d<Sec, NDF>`
(NDF 3 or 6): the force and tangent, the Rayleigh damping force with `doRayleigh`, the matrix-free
operator and its stored form (three section stiffnesses per element), the lumped and consistent
mass, and the stable step from the bar's one frequency with the lumped masses of its ends (its own
and its share of the nodal masses), `omega^2 = (AE / L) sum_i c_i^2 (1 / m1_i + 1 / m2_i)`, with
the larger of the initial and the committed section stiffness (a yielded brace unloads
elastically). Tests (`test_truss_section_3d`): closed forms (a skew elastic bar, rigid motion,
the frequency with end masses against K phi = omega^2 M phi, each damping term and the operator
against their matrices, the stored operator bit for bit, a Steel01 fiber section yielding at
fy A). Against OpenSees (reference driver `truss_section`: TrussSection in a Domain with an
ElasticSection3d and with four Steel01 fibers; three geometries x 3 and 6 DOFs per node x three
committed states: elastic, beyond yield, unloading): the force, the tangent and both masses bit
for bit, the initial stiffness within 8.1e-17, each Rayleigh damping force within 5.4e-14 of the
peak, and no damping force without `-doRayleigh` in both programs.
Step 2 done (2026-11-22): the truss through the kernels. In memory (the schema is step 3):
`io::ElementType::TrussSection`, the group's `truss` data (rho, consistent mass, `do_rayleigh`,
the DOFs of its nodes), `io::uses_section` (the sections' tag space); the registry's
`TrussSection3dEntry<3>` and `<6>` (picked by the nodes' DOFs), paired with the Elastic and Fiber
sections only (a new optional hook, an entry's `takes<Material>`: a truss uses the axial response,
so aggregated and parallel sections would cost their kernels for nothing; `check_supported`
refuses them with a message); no kernel change (the beams' flat force kernel and their
element-operator path are generic). An explicit stage refuses Rayleigh stiffness damping on a
truss only with `do_rayleigh` (without it the truss adds no damping force). Test
(`BeamKernels.TrussBraceFollowsTheHostRecurrence`): the cantilever of displacement beams with a
brace from its tip to a fixed node (elastic, and four Steel01 fibers that yield; its own mass per
length): the force kernel equals the elements' own host forces; CentralDifference through
`run_model` within 1.7e-12 of the host recurrence and Newmark with Newton within 4.0e-14 (CPU).
Steps 3 and 4, first part, done (2026-11-22, Lonestar6; schema 1.7 approved by the user with the
text as proposed): `trussSection` element groups (`schema/v0/README.md` 3.4.3: `section`, optional
`rho`, `consistent_mass`, `do_rayleigh`; every node of a group with the same DOFs), the reader
(1.7; 1.0 to 1.6 still read; the group's node DOFs from its first node, every node checked), 11
fixtures, the converter (`element trussSection tag i j secTag [-rho] [-cMass] [-doRayleigh]`, one
group per section, options and node DOFs). `system.braced_frame_vs_stored_opensees`
(`tests/system/braced_frame/`): the two-storey frame of force beams with eight trussSection braces
on its 6-DOF nodes, against OpenSees 955ceb0 (the Lonestar6 build, stored): elastic braces (half
with their own mass, two with -cMass) within 2.4e-15 of the peak, Steel01 fiber braces that yield
(0.059 m at the roof against 0.051 m elastic) within 2.6e-15: a truss has no element iteration
and the frame's members stay elastic, so the two programs agree to rounding. Next: Femora's
SteelConcentricallyBracedFrame3D example (its export runs: 200 force beams, 40 braces, 5 fiber
sections, 80 diaphragm ties): the earthquake stage first (the converter must map the global
`rayleigh` command), then its gravity stage with nodal loads (schema 1.8, approved: the pattern
type `Plain` with `node`, `dof`, `value` rows and the time-series types `Constant` and `Linear`).
Nodal loads done (2026-11-22, Lonestar6; schema 1.8 approved by the user with the text as
proposed): `/patterns/<tag>` of type `Plain` (`time_series`, optional `factor`, rows `node`,
`dof`, `value` as `/mass`) and the time-series types `Constant` and `Linear`
(`schema/v0/README.md` 3.8, 3.9); the reader (1.8; 1.0 to 1.7 still read) and 12 fixtures. The
compile step contracts each pattern's loads onto the equations (`Compiled::plain_loads`: a fixed
DOF dropped, a constrained DOF through its row's weights, T^T P); `GroundMotions` holds them on
the device and subtracts `factor x series(t) x P` from the force wherever the DRM forces are
applied (every implicit attempt, both explicit schemes), and `load_const` holds each active
pattern at its factor of that moment. A Plain pattern with a Path series is refused for now.
Tests: `BeamKernels.NodalLoadsOnACantilever` (a tip force and a twisting moment in four
LoadControl steps: Euler-Bernoulli's deflection, rotation and twist within 5.8e-16 at every load
level; a load on a fixed DOF changes nothing; held by loadConst through 20 Newmark steps within
7.2e-16); `system.braced_frame_vs_stored_opensees` gained a third model, the yielding braced frame
after a gravity stage (floor weights with a horizontal part, a Linear series, four LoadControl
steps, loadConst, setTime 0), within 2.6e-15 of OpenSees.
The fiber class 256 (2026-11-22): Femora's AISC W shapes have 160 fibers per section (two
flanges of 12 x 4 and a web), above the class 128: `FiberSection3dEntry<256>` (20 material entries,
the limit of the kernels' generated translation units), `io::kMaxFibers` 256; inside an Aggregator
or a Parallel section the limit stays 128 (`io::kMaxCompositeFibers`). Its GPU build and check are
owed (set up on a CPU node).
The converter for Femora's frame (2026-11-22): several time series (`Constant`, `Linear`, a Path
with `-values {..} -time {..}`), `pattern Plain` with Femora's one-line guards
(`if {($pid == 0)} { load ... }`), `loadConst`, the global `rayleigh` command (a region of every
element), regions without damping (ignored), `remove recorders`. With these Femora's
SteelConcentricallyBracedFrame3D example (earthquake, nonlinear) converts and validates; its
recorder's member-end forces (`force3D`, `localForce3D`) are not supported yet, so it is converted
with `--responses "disp accel"`.
The nodes of a Rayleigh region (2026-11-23; schema 1.9 approved by the user): the first comparison
of Femora's frame with OpenSees was off by 31 % of the peak. Femora writes the global
`rayleigh a 0 0 0`, which in OpenSees damps every node's mass; a FemoraX region named elements
only, so a nodal mass was damped only on a node of one of those elements, and the five floor
masses (250 t each, on the diaphragms' master nodes, which no element touches) were not. Shown by
an OpenSees run with `region -ele <all> -rayleigh` in its place: FemoraX then agreed within 1.2e-7.
Now a region has an optional `nodes` dataset (`io::RayleighRegion::nodes`: those nodes' masses
take the region's alphaM as if one of its elements held them; OpenSees' `region -node`), the
converter writes the global command as one region with every element and every node, and
`BeamKernels.RayleighRegionNodesDampMassesOffTheElements` checks a mass on a node off the
elements (damped only when named).
**Femora's SteelConcentricallyBracedFrame3D example against OpenSees (2026-11-23, Lonestar6,
CPU):** the earthquake, nonlinear case as Femora exports it (5 storeys, 3 x 3 bays: 200
nonlinearBeamColumn with W-shape fiber sections of 160 Steel01 fibers, 40 trussSection braces, 80
rigid-diaphragm ties to five floor-mass nodes, a gravity stage of nodal loads with loadConst, the
global `rayleigh` (alphaM only), the Kobe record, Newmark with Newton and Femora's retries),
converted (`--responses "disp accel"`) and run by FemoraX, against OpenSees 955ceb0's run of
Femora's own Tcl: over all 96 recorded nodes and 4,201 steps the displacements within 1.2e-8 of
the peak (7.4 cm) and the accelerations within 9.5e-7 (43.7 m/s^2); below 1e-10 until the first
yielding (step 543), then the force beams' element tolerance (Femora's `-iter 10 1e-12`;
docs/deviations.md). Run times: OpenSees 56 s on one core, FemoraX 130 s on 16 threads (255
equations, 2.1 Newton and 66 GMRES iterations per step: the small-model direct solver's case).
Stored as a test (2026-11-23): `system.femora_braced_frame_vs_stored_opensees`
(`tests/system/femora_frame/`; the Tcl as Femora exports it, with the results folder made relative
and the run cut to its first 10 s, in `tests/reference/data/system/femora_frame/` with four nodes'
displacements and the roof node's acceleration from OpenSees): before any member yields (5 s)
FemoraX agrees within 8.8e-16 of the peak displacement and 1.8e-12 of the peak acceleration, over
the 1,001 steps within 1.3e-8 and 8.7e-7; 23 s in the regular check. The full 42 s run's output
(223 MB) stays outside the repository (`/work/08189/amnp95/femorax_logs/cbf_reference/`).

## Modes against OpenSees (asked by the user, 2026-11-23)

`femorax modes model.femorax.h5 6` returns initial undamped frequencies and nodal
eigenvectors as JSON. This single-process command supports up to 2,000 independent
equations. It skips the process timeline and uses the undeformed tangent. The CLI
and the decay test probe the constrained operators column by column to form
T^T K T and T^T M T. The host solves M phi = mu K phi with Eigen, so massless
DOFs are allowed when stiffness is positive definite. The command restores fixed
and constrained components with T. Match nodes by tag and compare shapes up to
scale and sign. The main time integrators remain matrix-free.

`system.femora_braced_frame_modes_vs_stored_opensees` (`tests/system/femora_frame/modes_check.sh`):
Femora's SteelConcentricallyBracedFrame3D example (255 equations: fiber force beams, truss
braces, rigid diaphragms with floor-mass nodes) against OpenSees 955ceb0's `eigen` with the
Transformation handler: the 12 lowest modes (1.760, 1.765, 2.904, 5.551, 5.566, 9.123, 9.842,
9.869, 13.275, 13.311, 15.879, 15.899 Hz), omega^2 within 8.3e-15 and the shapes at the five
floor-mass nodes (x, y, rotation about z) within 6.1e-13 (Lonestar6, CPU). OpenSees' `eigen`
takes the diaphragm nodes' floor masses as its transient analysis does (the question left open
on 2026-11-23): the frequencies would not agree otherwise. So the stiffness, the mass and the
constraints of the whole structural toolbox are OpenSees' on this model, independently of any
time integration.

**Uniform damping measured on the whole building (2026-11-23, Lonestar6, CPU).** The tool's
`--decay ratio f1 f2 fit` puts every element of the frame (beams and braces) in one Uniform
damping region, gives the undeformed model a velocity in a mode's shape and steps it with the
central difference scheme on the host (forces from the production kernel with its step context,
the dense M inverted), then reads the damping ratio from the decay of the modal coordinate's
peaks. 5 % over 0.5-20 Hz, eight modes:

| mode | undamped Hz | FemoraX's fit: damping / target | frequency / undamped | OpenSees' fit: damping / target | frequency / undamped |
|---|---|---|---|---|---|
| 1 | 1.760 | 0.996 | 0.982 | 0.869 | 1.085 |
| 2 | 1.765 | 0.996 | 0.982 | 0.869 | 1.085 |
| 3 | 2.904 | 1.011 | 0.998 | 0.858 | 1.100 |
| 4 | 5.551 | 0.991 | 1.020 | 0.812 | 1.120 |
| 5 | 5.566 | 0.991 | 1.020 | 0.812 | 1.120 |
| 6 | 9.123 | 1.003 | 1.036 | 0.801 | 1.134 |
| 7 | 9.842 | 1.007 | 1.038 | 0.801 | 1.136 |
| 8 | 9.869 | 1.008 | 1.038 | 0.801 | 1.137 |

So with the default fit a building gets the damping it asks for (within 1.2 %) and keeps its
periods within 4 %; with OpenSees' fit it gets 80-87 % of it and is 8-14 % stiffer in frequency.
The test (`modes_check.sh`, the three lowest modes) requires 0.95-1.05 for both ratios.
Found while writing it, to keep in mind: with FemoraX's fit the stiffness correction refers to
the forces at the moment the damping starts to act (the end of the static stages), so (i) a
model released from a shape that a static stage held with loads that are then removed swings
about -kcorr / (1 - kcorr) of that shape (seen: -0.26; loads that stay, as gravity, are handled
exactly), and (ii) below the band the damped response has (1 - kcorr) of the stiffness (slow
load changes during a dynamic stage, residual drifts). Both follow from the correction being a
constant; neither arises with `fit = "opensees"`.
**Decided with the user (2026-11-23): no code change; reported** (docs/deviations.md, "Uniform
damping — the static stiffness with FemoraX's fit"). A correction that fades below the band was
considered and rejected: a stiffness that falls with rising frequency gives negative damping
there (causality: for 5 % over 0.1-10 Hz about -5 % where it fades), so a mode or a drift at that
frequency would grow. The lower static stiffness is inherent to frequency-independent damping
(the relaxed modulus of a constant-Q material; SW4 specifies moduli at a reference frequency the
same way). The only real choice is the frequency at which the stiffness is exact: a possible
later option, `reference_frequency` per region (0 = static exact, the band then stiffer), not
needed now: FemoraX's runs are gravity then shaking, where the loads stay.

## The validation matrix on Femora's braced frame (asked by the user, 2026-11-23)

`system.femora_braced_frame_matrix_vs_opensees` (`tests/system/femora_frame/matrix_check.sh`): each
case is Femora's own example script (`../Femora/examples/buildings/
steel_concentrically_braced_frame_3d.py`: 5 storeys, 3 x 3 bays, 40 braces, diaphragms with floor
masses, gravity, the Kobe record, Newmark with Newton) with one setting changed
(`matrix_export.py`: every replacement must match the script exactly once), exported by Femora and
run by OpenSees 955ceb0 and, through the converter, by FemoraX. Four nodes' displacements and the
roof's acceleration, the largest difference of the peak. A live test (the OpenSees reference
build, the femora package and the clone; nothing stored, so it follows Femora's export); the
cases run at once, 50 s in all. Lonestar6, CPU, 2026-11-23, the first 7 s (the first yielding is
at 5.4 s):

| Case | members | displacement | acceleration |
|---|---|---|---|
| default: force beams, Steel01 fibers, `-iter 10 1e-12` | 200 force beams | 2.1e-9 | 2.0e-8 |
| elastic material, force beams | 200 force beams | 1.1e-15 | 1.2e-12 |
| displacement beams, Steel01 | 200 displacement beams | 2.9e-15 | 1.7e-12 |
| displacement beams, elastic | 200 displacement beams | 2.0e-15 | 1.2e-12 |
| PDelta, force beams, Steel01 | 200 force beams | 1.9e-10 | 5.5e-9 |
| force beams, Steel01, `-iter 30 1e-16` | 200 force beams | 3.1e-15 | 1.8e-12 |
| elastic sections (`section_factory`, `section Elastic`), force beams | 200 force beams | 9.6e-16 | 9.8e-13 |
| mixed (`member_options`): displacement-based PDelta columns with 4 points, x beams with 3 points | 120 force, 80 displacement beams | 9.1e-15 | 1.7e-12 |
| 3 elements per column, 2 per beam, displacement beams, Steel01 (1 s) | 480 displacement beams | 2.5e-13 | 3.6e-9 |
| explicit: ExplicitDifference at 2.5e-4 s, 4,000 steps (1 s), force beams, Steel01 | 200 force beams | 3.7e-14 | 6.9e-9 |
| Uniform damping (5 % over 0.5-20 Hz, OpenSees' fit) on the members in place of Rayleigh, braces undamped as in OpenSees (3 s) | 200 force beams | 1.1e-14 | 1.6e-10 |
| pushover: load control, 48 steps to a base shear of 4,000 kN (59 mm at the roof), force beams, Steel01 | 200 force beams | 1.5e-14 | (static) |

Everything is at rounding except force beams with yielding fibers at Femora's default element
tolerance, which agree within that tolerance's effect and reach rounding at `-iter 30 1e-16`
(docs/deviations.md, "Force-based beams with yielding sections"). The last case runs one second
only: FemoraX needs about 290 GMRES iterations per step there (1,935 equations, Jacobi; the
members' interior nodes have small rotational masses, so the stiffness dominates), 0.26 s per
step on 8 threads against seconds for OpenSees' whole run: the small-model direct solver's case
(to be planned with the user). The explicit case: OpenSees' ExplicitDifference with algorithm
Linear and BandGeneral (the diaphragms couple the masses; FemoraX solves their exact mass
blocks), the gravity stage implicit before it, the stable step 3.3e-4 s; the converter now reads
`integrator ExplicitDifference|CentralDifference`. The two short cases compare small motions
(2.3 mm), so their relative accelerations are at the solvers' tolerances. The cases run at once,
70 s in all. Together with the modes (above) and the damped frames ("Uniform damping on beams
and braces"). **The load-control pushover, a first run in scratch (2026-11-23, not a test yet):**
the example with `analysis_type = "pushover"`, `push_control = "load"` (60 LoadControl steps to a
base shear of 5,000 kN after gravity, Newton, EnergyIncr 1e-8; the converter now takes a VTKHDF
recorder without `-dT`). FemoraX follows OpenSees for 55 steps: 1.6e-13 at 5 mm, 1.1e-15 at
38 mm, 4.5e-12 at 72 mm, 9.7e-8 at 93 mm (the frame yielding; the Newton and element
tolerances), and stops at step 56: GMRES with Jacobi does not converge in its 255 iterations on
the softened frame, where OpenSees' direct solver goes on to 137 mm. So a pushover to collapse
needs the small-model direct solver (to be planned with the user). In the matrix the pushover
went to 4,500 kN in 54 steps (3.1e-11) until the A100 (2026-12-10), where GMRES stopped at step 53:
it now goes to 4,000 kN in 48 steps (the row above), below the solver's edge on every backend. Timing of the explicit case on a Lonestar6 node
(orientation): OpenSees' whole run 58 s on one core; FemoraX's explicit stage 10.7 s on one
thread, 5.7 s on 2, 2.7 s on 16 (240 elements: a small model for threads). The Uniform damping
case uses Femora's own API (`model.damping.uniform` on the building's region); the converter
drops the region's element tags that do not exist (Femora names five more than the frame has;
OpenSees ignores them) and, with `--uniform-skip-truss`, the braces. With the braces damped
too (FemoraX's own behaviour, docs/deviations.md) the same run differs from OpenSees by 3.8 % of
the peak displacement: the size of that deliberate difference on this building. The matrix is
complete for what FemoraX supports today (twelve cases); every case that records them also
compares the members' end forces ("Beam output for recorders"). Not possible yet:
Corotational, displacement control.

## Beam output for recorders (schema 1.10 approved by the user, 2026-11-23)

**What it is.** Two more VTKHDF responses, `force3D` and `localForce3D`: 12 values per element
and step, as OpenSees' VTKHDF recorder writes them from the elements' `force` and `localForce`
responses (`VTKHDF_Recorder.cpp`, 955ceb0). Femora's building recorders ask for both.

**Physics (step 1).** A section gives a recorder its own resultants at the committed state
without changing any state, `recorded_resultant(p, committed, e, s)` (the fiber section updates
each fiber into a scratch state that is thrown away; a damped section gives the wrapped
section's, without the damping). The elements: `recorded_force` (OpenSees' `getResistingForce`:
the 12 global end forces) and `recorded_local_force` (`beam3d::local_force`: N, the shears from
the end moments over the initial length, T and the end moments, OpenSees' signs). The
displacement beam integrates the sections' recorded resultants; the force beam reads its
committed basic forces Se (with a damped section Se holds the damping too, so it takes the
sections' own resultants at its two Lobatto end points, where s = b Se gives P, -M_i, M_j and T
directly); the truss gives -P, P along the bar and its direction cosines.
**Kernel and files (step 2).** `launch_member_output` (one thread per element, the element's
own functions) beside the solids' `launch_element_output`; a response an element type does not
have is zeros (`launch_zero_output`: a brick's member forces, a member's stress; before, element
output with a beam in the recorder aborted). The recorders and the writer take 6 or 12 values
per cell response (`exec::cell_response_width`). Schema 1.10, the reader (1.0 to 1.9 still
read), two fixtures; the converter keeps the two responses and takes the recorder's `-region`
as the whole mesh.
**Deviations (docs/deviations.md):** solid elements get zeros in `force3D` / `localForce3D`
(OpenSees writes the first 12 of a brick's 24 nodal forces); with Uniform damping the recorded
member forces leave the damping force out, as OpenSees' (its own damping responses are not
ported).

**Verification (2026-11-23, Lonestar6, CPU; the H200 run is owed):**
- `test_beam_output` (physics): the recorded force equals the committed step's force bit for
  bit, elastic and with yielding Steel01 fibers through reversals, Linear and PDelta with joint
  offsets, both beams; a member along x with its local axes on the global ones has local forces
  equal to its global ones in all 12 components; an oblique member's local forces are in
  equilibrium; a damped member's recorded forces are the undamped member's (0 and 1.3e-16)
  while its own force carries a damping force of 25 %; the truss on 3-DOF and 6-DOF nodes.
- `BeamKernels.MemberForcesThroughTheOutputKernel`: the kernel's values equal the elements' own
  on the host bit for bit (beams and a yielding fiber brace); the stress response of members is
  zeros.
- Against OpenSees' recorder, every element of Femora's braced frame at every step
  (`compare_member_forces.py`, in each case of the validation matrix that records them):
  `force3D` and `localForce3D` within 3e-15 to 2e-12 of the peak for the elastic, displacement
  beam, tight-tolerance, elastic-section, mixed, explicit, Uniform-damped and several-elements
  cases, and 4.4e-9 / 1.4e-9 for force beams with yielding fibers at Femora's default element
  tolerance (Linear / PDelta: the level of their displacements).
Not yet: section forces and fiber stress and strain as responses; the damping-force responses;
the recorder's `-region` as an element list in the converter.

## Element loads on beams (schema 1.11 approved by the user, 2026-11-23)

**What Femora writes** (`model.load.element`): `eleLoad -ele tags -type -beamUniform Wy Wz Wx`
and `-beamPoint Py Pz xL Px`, inside a `pattern Plain`. Ports from OpenSees 955ceb0:
`DispBeamColumn3d::addLoad`, `ForceBeamColumn3d::computeReactions` and `computeSectionForces`.

**Approved schema text (1.11, a backward-compatible addition):** a `/patterns/<tag>` of type
`Plain` may have a group `element_loads/<index>`, one per `eleLoad` command: attr `type`
(`"beamUniform"` or `"beamPoint"`), dataset `elements` (int32 tags of dispBeamColumn or
forceBeamColumn elements); beamUniform: attrs `Wy` (required), `Wz`, `Wx` (optional, 0): force per
length in the member's local y, z, x; beamPoint: attrs `Py`, `xL` (required, 0 to 1 from node
i), `Pz`, `Px` (optional, 0). Scaled by the pattern's series and factor as its nodal loads, held
by loadConst. A Plain pattern may have nodal loads, element loads or both. Other element types
are refused.

**Design.**
- *Physics (step 1, done):* `beam3d::BeamLoad3d` in each beam's Params (a uniform load, one
  point load, the pattern's load-factor slot; none by default). The displacement beam adds the
  fixed-end forces q0 to its basic forces and the reactions p0 to its global force; the force
  beam adds the load's section forces sp(x) to `b Se` inside its element iteration (s = b Se +
  sp) and the reactions p0 to its global force; the recorded forces take the same terms (a
  damped force beam's end sections with sp taken out). The tangent does not change.
- *The load factor* reaches the kernels in the step context (`StepContext::load[kLoadSlots]`,
  4 slots: one per pattern with element loads), as the time and the step size reach the
  damping filters: nothing is copied to the device per step. No factor, no load: models
  without element loads keep their bits.
- *The model and the compile step (steps 2 and 3, done):* `io::ElementLoad` in
  `io::PlainPattern`; the reader (1.11; 1.0 to 1.10 still read; the nodal rows optional when a
  pattern has element loads), 11 fixtures; `check_supported` refuses more than four patterns with
  element loads, an element loaded by two patterns and a second point load on an element. The
  compile step gives each pattern with element loads a slot (`Compiled::load_slot_pattern`),
  sums an element's uniform loads and keys the batches' parameter sets by the element's load
  too; `GroundMotions::load_factors` writes the slots' factors (`factor x series(t)`, or the
  value `loadConst` held; 0 for a pattern that is not active) into the step context at the four
  places the time loops set it (ExplicitDifference, CentralDifference, the local-time-stepping
  path, every implicit attempt). Local time stepping refuses element loads for now.
- *Not yet:* an OpenSees element driver with eleLoad (the system comparison below covers both
  beams and both load types); Femora's frame with element loads in the validation matrix; the
  recorded member forces with loads against OpenSees' recorder (the physics carries the
  reactions; in an explicit stage the recorder reads the load factor of the step's force
  evaluation); more than one point load per element; the H200.

**Verification (2026-11-23, Lonestar6, CPU; the H200 run is owed).**
- `test_beam_loads` (physics): a cantilever of one element under a uniform load has the tip
  deflection w L^4 / (8 E I) and rotation w L^3 / (6 E I) in both planes and w L^2 / (2 E A)
  axially, within 5.5e-16 (displacement beam) and 7.6e-16 (force beam); the two beams' fixed-end
  forces agree within 1e-12, balance the load and are -+ w L^2 / 12; they scale with the load
  factor and vanish without it (zero bits); a point load on the displacement beam's cantilever
  gives P a^2 (3 L - a) / (6 E I) and P a^2 / (2 E I), and both beams' fixed-end forces balance
  it in force and moment; the recorded local forces carry the reactions.
- `BeamKernels.ElementLoadsOnACantilever` (through `run_model`): the six-element cantilever
  under a uniform load given as two element loads of one pattern, in four LoadControl steps:
  the tip within 6.4e-16 (displacement beams) and 3.6e-16 (force beams) of the closed forms at
  every load level; held by loadConst through 20 Newmark steps (7.2e-16) and through 20
  CentralDifference steps (4.3e-15).
- Against OpenSees 955ceb0 (`system.braced_frame_vs_stored_opensees`, two more models): the
  braced frame's gravity stage with element loads in its pattern (two uniform loads on four
  girders, which add up, one on the other four, a point load with all three components on two
  columns and one on a girder), then loadConst and the shaking that yields the braces: force
  beams within 4.3e-15 of the peak, displacement beams within 2.1e-15 (the element loads change
  the response by 15 % of the peak). The converter reads `eleLoad` (OpenSees needs Wy and Wz in
  3D).

## Uniform damping on beams and braces (agreed with the user, 2026-11-23)

**What OpenSees does (955ceb0):** DispBeamColumn3d and ForceBeamColumn3d filter their six basic
forces (`theDamping->update(q)` / `update(Se)`), add the damping force T^T qd in
getResistingForceIncInertia and multiply the basic stiffness by the filters' stiffness
multiplier. TrussSection has no `setDamping`: braces run undamped there.

**Design: a section wrapper, no damping code in the elements.**
`UniformDampedSection<Sec, NF>` (`physics/damping/uniform_damped_section.hpp`) filters the
section's resultants, as `UniformDamped<Mat, NF>` filters a soil material's stresses (the same
filter, stiffness correction and activation rules). The filter is linear in its input's history
with the same coefficients at every point of a member, so filtering the sections gives OpenSees'
member: a displacement beam's q is the integral of B^T s; in a force beam the sections'
equilibrium s(x) + qd(s(x)) = b(x) (Se + qd(Se)) holds with the undamped member's deformations;
the stiffness is the member's times the same multiplier. The elements pass the step context of
their `Rayleigh` struct to the section (`section_update` with a step, `contracts.hpp`); a section
that takes no step is called as before (the same bits). The stable step uses the section's
`stability_multiplier` (1 + 2 eta sum alpha_i - kcorr) on the basic stiffness (beams) or AE
(truss). State: the section's own first, then NSTRAIN (NF + 2) filter values and NSTRAIN
activation values per section point (elastic section, 8 filters: 66 doubles per point and buffer).
- **Braces are damped** (the truss's section is wrapped like any other): a deliberate difference
  from OpenSees (docs/deviations.md); a region that leaves the braces out reproduces OpenSees.
- Registered: the Elastic section and the Fiber classes 32, 128, 256 in the filter bucket 8 (28
  material entries; each is one more instantiation of the beam kernels). A fit with more than 8
  filters, or an Aggregator or Parallel section in a damped region, is refused with a message.
- Not ported: OpenSees multiplies the beams' initial stiffness by the current multiplier
  (FemoraX: the section's own initial tangent; it enters betaKinit damping and the force beam's
  fallback schemes only); the `-fact` series (refused, as for soil).

**Verification (2026-11-23, Lonestar6, CPU; the H200 run is owed):**
- `BeamKernels.UniformDampingOnBeamsAndBraces` (the braced cantilever, every element in a
  region, FemoraX's fit, through the kernels; displacement beams, force beams, and a yielding
  fiber brace): a static evaluation equals the undamped model bit for bit; one dynamic step from
  rest equals the filter's closed form `f(u2) + (km - 1 - kcorr)(f(u2) - f(u1))` within 2.2e-16
  of the peak force, the brace included; the stable step is the undamped one over sqrt(km)
  (0.8979 for 5 % over 0.5-30 Hz).
- `system.braced_frame_vs_stored_opensees`, three more models with `damping Uniform 1 0.05 0.5
  30` on the 16 frame members (OpenSees' fit; the damping changes the response by 32 % of the
  peak): force beams within 2.9e-14 of OpenSees, displacement beams within 2.9e-13, force beams
  with yielding fiber braces after a gravity stage (the filters track the static stage) within
  3.3e-15. The displacement-beam model runs at `test NormDispIncr 1e-15`: OpenSees' damped
  DispBeamColumn3d forms PDelta's geometric stiffness from the undamped basic force, an inexact
  tangent, so its Newton stops at the tolerance (2.4e-10 at 1e-12; OpenSees' own result changes
  by that much between the two tolerances, FemoraX's by 1.9e-15).
- The converter's `--uniform-fit opensees|femorax` sets the fit of every region.

## Exact constraints u = T q: rigid links, rigid diaphragms, embedded nodes (plan approved by the user, 2026-11-20)

Backed by the literature review `docs/research/embedded_and_constraints/` ("eliminate the tie,
model the slip softly"). What Femora writes (`../Femora/src/femora/components/constraint/
mp_constraints.py`, `element/asd_embedded_node.py`, `interface/embedded_node_interface.py`):
`rigidLink beam|bar master slave`, `rigidDiaphragm dir master slave...`, and
`element ASDEmbeddedNodeElement C R1 R2 R3 R4 [-rot] [-p] [-K K] [-KP KP]`: OpenSees embeds a node
only in a tetrahedron (or a triangle), with a penalty, so Femora splits brick meshes into
tetrahedra for it.

**Decisions with the user (2026-11-20):**
- Every constrained DOF is a fixed weighted sum of retained DOFs, exact (DOF elimination, no
  penalty, no time-step cost, CG-friendly): equalDOF (weight 1, as today), `rigidLink beam`
  (the slave follows the master rigidly: u_s = u_m + theta_m x r, theta_s = theta_m), `rigidLink
  bar` (equal translations), `rigidDiaphragm dir` (the in-plane translations and the rotation
  about dir follow the master rigidly), and the embedded node.
- The embedded node's host is any supported solid element, and its weights are that element's
  own shape functions at the node (8-node brick: trilinear, at natural coordinates found once
  by Newton; 4-node tetrahedron: barycentric, then the same tie as OpenSees' but exact); the
  element contract gains an optional "shape-function values at a point inside me". So the node
  follows the soil it sits in, in bricks and in tetrahedra of a mixed mesh. An unsupported host
  (tetrahedra until a tetrahedron element is added) is refused with a message.
- Femora's FemoraX export names each embedded node and its host element (no tetrahedralization
  for FemoraX); its OpenSees export keeps the tetrahedra (OpenSees' only option) and should warn.
  A file that lists 4 tetrahedron corners (the Tcl converter, comparisons with OpenSees) can be
  read in a tetrahedron mode with exactly those corners (recorded as a deviation from the
  penalty only).
- `-rot`: the node's rotations tied to the soil's local rotation (half the curl of the host's
  displacement gradient at the node, linear in the host DOFs). `-K`, `-KP`: ignored (the tie is
  exact; a deviation). `-p` and the contact options: refused until the soft interfaces
  (slip, gap, friction as element batches with physical or FLAC3D-bounded stiffness: a later
  step, as the review recommends).

**Design.**
- *Compile step:* the general T from every constraint (chains resolved by substitution; a cycle
  or a DOF constrained twice refused with a message; a fixed retained DOF drops out of the sum;
  checked against the emulation of OpenSees' Transformation handler as equalDOF is today).
- *Kernels unchanged:* each constrained DOF gets a slot after the equations; an expand kernel
  fills the slots before an element evaluation (u_s = T q) and a contract kernel adds their forces
  back to the retained equations (f_q += T^T f_s), in a fixed order (deterministic). The implicit
  operator, its diagonal and the ground-motion term use the same expand / contract.
- *Mass:* implicit: T^T M T exactly, matrix-free. Explicit: an embedded node's mass row-sum lumped
  onto its host's nodes (total mass, centre of mass and momentum exact); a rigid link or diaphragm
  group keeps its exact block mass (6 x 6 or 3 x 3 per master), inverted once per stage.
- *Stable step and LTS:* elements see the masses after the constraint (constraints do not lower
  the step); a constraint group sits in one LTS level by construction.

**Verification:** patch tests (a node embedded in a distorted brick under uniform strain and rigid
motion: exact); the pile in soil with embedded nodes where the pile nodes coincide with soil
nodes (weights reduce to equalDOF: today's result to rounding), then a pile whose nodes are not
at soil nodes against a refined conforming model; rigid links and a diaphragm floor against
OpenSees (static, dynamic); embedded nodes against OpenSees' ASDEmbeddedNodeElement with growing
K (converging to the exact tie); explicit runs with block masses (the step, stability), LTS with
an embedded pile; benchmarks of the expand and contract kernels.

**Steps (one commit each):** (1) the compile step: T from every constraint type, the host search
and natural coordinates, conflicts; host tests. (2) Kernels: expand / contract in the force, the
operator, its diagonal, the ground-motion term; tests against the assembled T^T K T. (3) Explicit:
lumped and block masses, the stable step. (4) Schema 1.2 (asked with the exact text), reader,
converter, the OpenSees comparisons. (5) LTS, benchmarks.
Step 1, first part done (2026-11-20): `compile/linear_constraints.hpp` (host code): the resolver
(every constrained DOF in unconstrained DOFs; chains substituted, a cycle or a DOF constrained
twice refused with a message naming both constraints) and the generators: `rigidLink beam`
(OpenSees RigidBeam), `rigidLink bar` (RigidRod), `rigidDiaphragm` (each normal direction), the
embedded node in an 8-node brick (natural coordinates by Newton, the trilinear weights, the
rotation tie as half the curl of the brick's gradient at the node). Tests
(`test_linear_constraints`): the slaves move rigidly with any small rigid motion of the master;
the embedded node reproduces any linear field exactly (the patch test of the tie), its weights
sum to one, and with rot it takes a rigid rotation of the brick and no rotation under pure
strain; the resolver's chain, cycle and double rules.
Step 1 done (2026-11-20): the wiring into the DOF numbering. In memory (schema 1.2 later):
`io::RigidLink`, `io::RigidDiaphragm`, `io::EmbeddedNode` (node, host element tag, rot) in
`io::Model`. `number_dofs` builds the constraints (the embedded node's host looked up by tag: an
8-node brick so far, another host refused as unsupported), resolves them, and gives each
constrained DOF no equation but a slot after the equations (`eq[dof] = num_equations + k`,
`DofNumbering::num_slots`), with its row in equations (`con_start / con_eq / con_weight`: through
equalDOF groups, fixed DOFs dropped); a constrained DOF that is also fixed or tied by equalDOF is
refused; the Transformation-handler check skips the slots. Until the kernels have them (step 2),
`compile_model` refuses these constraints as unsupported. Tests: the slots and rows of a rigid
link, through an equalDOF group with a fixed DOF, the refusals, an embedded node in a brick
element of a model (8 weights summing to one), the compile step's refusal.
Found while planning step 2 (2026-11-20), to settle before its masses: (i) row-sum lumping of
T^T M T is right only for rows whose weights sum to one (the embedded node's translations: the
total mass and the centre of mass kept); a rigid link's translation rows carry rotation terms
with lever arms, so a row sum mixes translations and rotations: rigid links and diaphragms take
their exact block mass (6 x 6 / 3 x 3 per master, as planned) from the start; (ii) the embedded
node's rotation rows (rot) have weights that sum to zero (shape-function derivatives), so a row
sum would drop the node's rotary inertia (a pile head's): those rows need another lumping (for
example the diagonal of T^T M T), checked against the exact T^T M T eigenvalues of a small model.
Step 2's mechanics otherwise: the force object sizes u, v, f to num_slots; compute expands u and
v into the slots before the kernels, gathers into all slots, then contracts the slots into the
equations in a fixed order; the time loops keep their num_equations sizes; recorders read a
constrained node after an expand.
Step 2, first part done (2026-11-20): embedded nodes' translations in explicit stages.
`InternalForce`'s u, v, f span the slots; `compute` and `compute_subset` expand u and v into the
slots before the kernels and contract the slots' forces onto their equations after (each
equation's slots in a fixed order: deterministic); the gather's targets include the slots. The
compile step contracts the slots' masses (row-sum lumping, the embedded translations: exact total
mass and centre of mass) and keeps the nodal-mass shares of the slots for the stable step (an
element on a constrained DOF sees that DOF's own nodal mass: conservative). The explicit loop
copies the equation part only and refreshes the slots before recording. Refused for now with a
message: implicit stages, H5DRM, and recorders other than node displacements with embedded
nodes; rigid links, diaphragms and the rotation tie (their masses). Test
(`BeamKernels.EmbeddedPileRunsAsTheEqualDofPile`): the pile tied into the soil column by
embedded nodes (each in a brick of which its soil node is a corner) runs as the pile tied by
equalDOF within 5.2e-13 of the peak (explicit, 300 steps); its force at the same field within
5.7e-14. Found by it: the contract step had first landed in the wrong function, so the beam's
forces never reached the soil. Next: the implicit operator (extended copies of the solver's
vectors), the block masses for rigid links and diaphragms, the rotation tie's mass.
Step 2, second part done (2026-11-20): embedded nodes in implicit stages. The implicit stage
works on the equation part of the force object's u and v (views of the same memory); the
operator, its diagonal, the ground-motion term and the stored tangents copy the solver's
equation-long vectors into work vectors with the slots, expand, run, and contract (the diagonal
with the squared weights: T^T A T's diagonal without the cross terms, a Jacobi preconditioner's);
the recorder gets the force object's u after an expand. Test: Newmark with Newton on the
embedded pile equals the equalDOF pile within 1.8e-15 of the peak (40 steps). Next: the block
masses for rigid links and diaphragms, the rotation tie's mass, then schema 1.2 (asked first).
Step 3 done (2026-11-20): rigid links and diaphragms in explicit and implicit stages, with their
exact masses. Each constraint row is exact (rigid links, diaphragms) or row-sum lumped (the
embedded translations); an embedded row through a rigid one is refused for now. The compile step
couples the equations of exact rows with two or more terms into mass blocks (union-find; at most
12 equations, refused beyond), each with its dense T^T M T and alphaM M (the equations' own masses
on the diagonal plus every exact slot's m w_i w_j); lumped_mass keeps the blocks' diagonals (the
mass check). The explicit stages solve each block with the inverse of M (ExplicitDifference) or
of c3 M + c2 C (CentralDifference), by Cholesky on the host once per stage (a block that is not
positive definite stops the run, naming its node), one thread per block; the diagonal kernels
skip the block equations; the ground motion is -M r ag per block. The nodal masses (and their
alphaM) now keep their slots: the operator, its diagonal, the ground-motion term and the nodal
damping force apply them before the contraction (T^T M T exactly in implicit stages, for every
constraint type), and eq_dof spans the slots. Local time stepping with any of these constraints:
refused for now. Tests: the explicit masses (blocks and diagonal) equal the columns of the
implicit operator's mass within 1.9e-16 (`BeamKernels.RigidMassBlocksAreTheOperatorsExactMass`:
a one-storey frame of four dispBeamColumn columns, a diaphragm with an off-centre master, an
eccentric mass on a rigid link off a slave column top: a chain; one block of 6 equations); under
base shaking CentralDifference and ExplicitDifference follow Newmark within 2.5e-6 of the peak,
the floor twisting (`RigidDiaphragmFrameExplicitFollowsNewmark`); with the blocks' off-diagonal
terms dropped the same test is off by 13.5 %. Next: the rotation tie's mass, the embedded nodes
with H5DRM and with velocity / acceleration recorders, OpenSees comparisons (with the converter,
after schema 1.2, asked first).
Step 3b done (2026-11-20): constraints with H5DRM and every recorder. The DRM forces span the
force object's slots (a layer element on a constrained DOF adds there) and are contracted before
they join the equations; the recorders get the velocity and acceleration copied with their slots
expanded (work vectors only in models with constraints), so node recorders of any response and
VTKHDF record constrained nodes. Test (`DrmFreeField.AnEmbeddedNodeInsideTheBoxFollowsItsHost`):
a node embedded at the centre of a brick inside the DRM box (no mass, no element): the box still
follows the free field (2.2e-14 explicit, 2.7e-14 Newmark), and the node's recorded displacement,
velocity and acceleration equal the mean of its host's corners exactly.
Step 4 done (2026-11-20): the rotation tie's mass. Every row that is not exact is lumped with
the dominant lumping `m |w_i| sum_j |w_j|`, never below the exact `m w w^T` (Cauchy-Schwarz), so
the element stable step stays an upper bound: for the embedded translations (weights >= 0 summing
to one) it is the row-sum lumping, for the rotation tie (weights summing to zero) it keeps the
rotary inertia. The explicit ground motion acts on `Compiled::ground_mass`, (T^T M R)_q: each
equation's own mass plus `w m` of the slots in its translational direction, so the rotary inertia
takes no ground load. Test (`BeamKernels.EmbeddedRotationTieLumpsADominantMass`, the pile with
`-rot`): lumped minus the operator's exact T^T M T is positive semidefinite (smallest eigenvalue
-1.8e-18 of masses ~1), the ground mass equals the translational mass, CentralDifference at half
the stable step follows Newmark within 5.9e-4 of the peak (rotations 6.5e-4). docs/deviations.md
records the exact tie against OpenSees' penalty. Next: schema 1.2 (asked first), the converter
and the OpenSees comparisons (rigid links and diaphragms; embedded nodes against growing K).
Step 5, first part done (2026-11-20, approved by the user with the text as proposed, `corners`
included): schema 1.2 (`schema/v0/README.md` 3.6): `/constraints/mp/rigid_link` (master, slave,
type 1 beam / 2 bar), `/constraints/mp/rigid_diaphragm/<index>` (attrs perp, master; slaves),
`/constraints/mp/embedded_node` (node, host, rot; optional corners where host = -1). The reader
(1.2; 1.0 and 1.1 still read), its rules and 27 fixtures; `check_supported` (a host that is not an
8-node brick); the four-corner mode (`embedded_in_tet4`: the tetrahedron's barycentric weights, with
rot half the curl of the linear field; a node outside or flat corners refused), so OpenSees'
`ASDEmbeddedNodeElement C R1 R2 R3 R4` converts one to one without tetrahedron elements; the Tcl
converter reads `rigidLink`, `rigidDiaphragm` and `ASDEmbeddedNodeElement` (`-K`, `-KP` ignored with a
warning; `-p` and the triangle form refused). Next: the OpenSees comparisons.
Step 5 done (2026-11-20): the OpenSees comparisons (`system.constraints_vs_stored_opensees`,
`tests/system/constraints/`; OpenSees 955ceb0 run once, its output stored). A one-storey frame (four
elastic dispBeamColumn columns, a rigid diaphragm with an off-centre master, an eccentric mass on a
rigid link off a free column node; Newmark with Newton; OpenSees' Transformation handler): FemoraX
within 3.4e-15 of the peak (master, mass, column). A pile through a soil column off the soil nodes,
each pile node embedded with `ASDEmbeddedNodeElement -rot` in a Kuhn tetrahedron of its brick: FemoraX's
exact tie against OpenSees' penalty at K = 1e8, 1e10, 1e12 differs by 1.65e-3, 1.68e-5, 1.69e-7 of the
peak displacement (rotations 1.80e-3, 1.82e-5, 1.82e-7): exactly 1 / K, so FemoraX is the limit of
OpenSees' penalty. The converter reads `fix node flags...` too. Next: LTS with constraints, benchmarks
of the expand and contract kernels (TACC), Femora's export (the user's side).
LTS with embedded nodes done (2026-11-20): an element on a constrained DOF takes, and gives, the
levels of the equations of the slot's row (`lts_levels.cpp`), so a constraint group sits in one
level; the substeps expand and contract the slots like every force evaluation, and the ground
motion acts on the ground mass. Rigid links and diaphragms stay refused under LTS (the substep's
update is diagonal; their block masses would need the block solve per substep). Test
(`BeamKernels.LocalTimeSteppingWithAnEmbeddedPile`): the embedded pile at 0.9 of the soil's step
(6 levels, 32 substeps) against a global run at dt/32: 3.0e-3 of the peak (translations; 39 of 135
elements in the substeps, an estimated 3.21x) and 3.1e-3 with the rotation tie (71 elements, 1.85x:
the tie's rows span the whole host brick, so the host bricks join the fine level); the equalDOF pile
gives 3.05e-3. Next: benchmarks of the expand and contract kernels (TACC), Femora's export (the
user's side).
Benchmarks (2026-11-20, `benchmarks/bench_explicit.cpp`): `constraints/<n>^3/{expand,contract}` and
`explicit_force_piles/<n>^3/{soil,piles}` (the undamped column with a pile line every 4 bricks, each
pile node embedded at a brick centre, elastic beams between them). The contraction now loops over the
equations that receive slots only (before: every equation, a pass over the whole vector per force
evaluation; the same bits). Orientation on a pvc node's CPU (16 threads, not a baseline machine),
40^3 with 100 piles (4,000 embedded nodes): soil 3063 us, with the piles 3148 us (+2.8 %: expand 8 us
twice and contract 10 us, the rest the beams). Baselines: TACC spr and gh (`benchmarks/run_all.sh`).

## Embedded piles: the measured soft bonded interface (plan approved by the user, 2026-11-26)

A bonded connection of pile beams to soil bricks that is right on a coarse soil mesh. OpenSees has no
counterpart (its EmbeddedBeamInterfaceP ties the beam nodes by a penalty and locks or stiffens with
the mesh): a deliberate difference, verified against fine FemoraX models and recorded in
docs/deviations.md when built. The study behind it (Python prototypes on the user's `ebsm.py`, four
sessions, 2026-11-25/26): `/work/08189/amnp95/femorax_logs/embedded_beam_study_20261125/` (scripts,
logs, two explanation pages) and docs/handoff.md ("Embedded beam").

**The problem.** A pile tied rigidly to the bricks it stands in grabs their nodes: the soil feels a
pile as wide as the brick (head displacement 0.12 to 0.6 of a fine model's for bricks of 4 to 1 m
around a 0.6 m pile; moments under shaking 2 to 6 times too large), and several rigid conditions per
brick along the pile lock.

**The method.** Between each pile node and the soil's mean motion there (the mean displacement and
rotation of the bricks over the pile's surface near that node), a spring table that stands for the soil
the coarse bricks cannot resolve, measured before the run:
- *Elastic table:* on a patch (the pile's bricks, one ring of bricks around and below), the soil's
  flexibility on the pile from a fine mesh minus the same through the patch's own coarse bricks; the
  inverse is the spring. Exact by construction when the patch is the model; with one ring of bricks
  within 1 % (the pile's own brick alone: 12-15 % stiff in the head). Each pile measured alone, the
  other piles absent (nine piles of an irregular group: within 6 %; all together: 0.4 %); a band of
  about 1 m along the pile without pile-to-pile terms keeps about 5 %.
- *The fine mesh* is a refinement of the patch's own bricks into small bricks (a third to a half of
  the pile radius near the pile), every small node within the pile's circle plus half a small brick
  tied to the pile's section, the tip section included: no mesh fitted to the pile (within 2 % of a
  fitted one), any brick shape, layout, length, free tips, layers (each small brick has its parent's
  soil).
- *Yielding soil:* at each depth a slider in series with the elastic spring (a chain of
  spring-and-friction parts: any number of reversals), fitted to a softening curve measured with the
  real soil law on two flat slices of the same size: softening(p) = (the fine slice's secant
  flexibility - the coarse slice's at the same force) / (the same, elastic), used with each depth's
  strength. Neighbours in line with the load soften a pile further (two discs in a slice: +8 % / +47 %
  at 3 pile widths under moderate / high load, under 5 % at 6 widths; none side by side): each curve is
  multiplied by that factor over the pile's neighbours.
- Tested (elastic unless said): bricks 0.125 to 4 m, any pile position, groups, layers, lateral, axial
  and torsional loads, free tips, distorted bricks; yielding soil one way, layered strength, one cycle,
  the nine-pile combined model (heads within 8 %, the worst moment 0.90 at the heaviest load); shaking,
  elastic (also against a pile of solid elements) and with yielding soil, the coarse model explicit at
  the beam's own stable step (the spring does not lower it).

**Decisions with the user (2026-11-26).**
- Femora writes only the interface: the pile beam elements, the bricks that may be involved, the pile
  radius. All piles of one interface are considered together (the neighbour factor); a pile in an
  interface of its own is alone. FemoraX generates the surface points and does the whole setup.
- The setup's patch problems are assembled and factorized with Eigen on the host (CLAUDE.md,
  "Conventions": the one exception to "Eigen in tests only"); never in the time loop.
- First version: straight piles (inclined: refused), bonded (no gap, no slip), soil around piles
  ElasticIsotropic (the spring) and PressureIndependMultiYield (the spring with the slider);
  PressureDependMultiYield around a pile is refused with a message (an elastic spring in yielding sand
  would be too stiff unnoticed).
- A warning when piles of different interfaces are closer than about 4 to 6 pile widths.

**Design in FemoraX.**
- *Compile step (host, no Kokkos):* surface points and the search of their brick (any hexahedron);
  each pile node's shadow, a virtual node whose six values are weighted sums of soil DOFs, through
  the constraint machinery (slots, expand / contract: "Exact constraints"); patches, their refinement,
  the two flexibilities (Eigen), the banded table; the slice curves with FemoraX's own material
  functions; the neighbour factors and the warning; equal cases solved once, patches in parallel, the
  result saved to a file beside the model and reused.
- *Kernels:* per pile, the banded Cholesky factor of its stiffness table between the pile nodes and
  their shadows, and the sliders' state in the committed / trial buffers like material state (step 0
  below gives the run-time form); explicit and implicit stages (its tangent in the matrix-free
  operator). No mass.
- *Model file:* an interface group (asked with the exact text at that step; a minor version).

**To settle in the Python tests before any kernel (step 0):** a run-time form without a solve per
pile and step (each depth its own nonlinear spring plus the band's linear links, checked against the
existing cases); the band with yielding soil and under shaking.

**Steps (one commit each):** (0) the two points above; (1) surface points and the brick search;
(2) the shadows; (3) patches and their refinement; (4) the host solver and the table (against stored
numbers of the study); (5) the slice curves with FemoraX's materials; (6) the neighbour factor and the
warning; (7) the spring element with slider, physics; (8) registry, kernels, explicit and implicit
(CPU, then the H200); (9) the schema text (asked), reader, fixtures; (10) system tests against fine
FemoraX models (single pile, group, layers, free tips, distorted bricks, a cycle, shaking; within
10 %); (11) reuse, parallel setup, the saved setup file, a benchmark with many piles; (12)
deviations, support table.

Step 0 done (2026-11-26, in the Python tests; `final_B3.py` to `final_B5.py`, `nldyn_coarse2.py`):
- *The table cut down.* Banding the missing flexibility itself is not safe: with free tips it loses
  positive definiteness (8 to 21 negative eigenvalues of 582 in the nine-pile model for bands of 1 m and
  0.5 m) and the axial response with it (settlement 0.58 to 1.38 of the true one); keeping the axial
  and torsional parts whole but apart from the lateral ones costs 16 % in the settlement (the cross
  terms matter in distorted bricks). What works: each pile's **stiffness** table (the inverse of its
  missing flexibility), its Cholesky factor cut to a band along the pile, K_b = L_b L_b^T: positive
  definite whatever is dropped. Nine-pile model, worst pile (head, moment, settlement; elastic): whole
  table 1.055, 1.034, 1.039; band of 3 nodes (1.5 m) 1.051, 1.025, 1.042; 2 nodes 1.056, 1.030, 1.050;
  1 node 1.069, 1.044, 1.056; 0 nodes 1.070, 1.074, 1.262. With yielding soil the band changes nothing
  (100 kN: head 0.916 to 0.926, moment 0.897 to 0.898). Default: 2 nodes.
- *The run-time form.* Forces lambda = K_b (gap - E g), g the sliders' stretches (one value per depth
  and lateral direction), each a chain function of its own force: Newton on g alone, (I + C S) dg = -F
  with S = E^T K_b E (banded) and C the active chain compliances. In the explicit shaking test with
  yielding soil and the head mass: the same results as the dense form (1 m elements: head 1.018,
  moment 0.998; 2 m: 0.961, 1.078) with 0.89 Newton steps a time step. Per pile and step: two products
  with the banded factor and a banded solve of one unknown per depth, of the order of one brick's work;
  memory about 15 KB a pile.

Step 1 done (2026-11-26): `compile/pile_interface.hpp` (host): the frame of a straight pile (its
second axis the global axis least aligned with the pile, so the frame is the same on every machine),
the surface points (Gauss-Legendre along each segment, equal sectors around; weights adding up to the
cylinder's area), and `BrickSearch` (bins over the bricks' bounding boxes, then the natural coordinates
of `linear_constraints`; a point on a shared face goes to the lower index; a point in no brick, as on a
pile's free length above the ground, keeps -1). Tests (`test_pile_interface`): the points on the
cylinder of vertical and inclined piles; every point found in straight and in strongly distorted
bricks, its shape functions mapping the brick's nodes back to it within 1e-12 and 1e-10; the part above
the ground in no brick; the shared-face rule; bad input refused.

Step 2 done (2026-11-26): `pile_shadows` in the same header: each pile node's shadow, the soil's mean
displacement U and mean rotation omega over the surface near the node, as weighted sums of the
bricks' nodal displacements: U_a = sum w psi_a u / D_a, omega_a = (2 / R^2)(I - e e^T / 2) sum w psi_a
(r x u) / D_a, with psi_a the dual of the hat function (2 N_own - N_other in each segment) and D_a the
hat's own integral. Chosen over the L2 projection onto the hats of the study (the inverse of a matrix
of the whole pile, so every shadow depending on every brick along the pile): the dual has the hat's
support (about 180 weights a node, 2 KB) and still reproduces any field linear along the pile node by
node. The spring table is measured with whichever mean is used, so the method is unchanged: the
study's small combined case gives the same numbers to three digits with either (elastic 1.013 / 0.980
/ 0.981; yielding 1.041, 1.070, 1.093). A segment is embedded when all its points lie in a brick; a
node without an embedded segment has no shadow (a free length above the ground). Tests: a rigid
motion of the soil gives every shadow that translation and rotation (2e-14; vertical and inclined
piles, straight and distorted bricks); a uniform strain gives U = E x_a and omega = -e x (E e) (1e-15);
a pile standing out of the ground has shadows on its embedded nodes only, their translation weights
summing to one. Needs at least two Gauss points along a segment.

Step 3, first part done (2026-11-26): `compile/pile_patch.hpp`: `patch_bricks` (the bricks of a pile's
surface points and rings of neighbours through shared nodes) and `brick_sheets`. A graded refinement
(small bricks only near the pile) of a brick mesh of any shape and node order must cut alike every
edge of a "sheet": the four parallel edges of a brick and, through shared faces, those of its
neighbours (a layer of bricks one brick thick). `brick_sheets` finds the sheets with a union-find over
the bricks' local directions and the mesh's edges that carries an orientation bit, so each local
direction knows its sheet and whether it runs with or against it; a sheet that meets itself reversed
is reported as twisted (to be cut symmetrically). Tests (`test_pile_patch`): the rings in a grid (27,
125, 8 at a corner); a grid's sheets are its nx + ny + nz layers, also with bricks numbered in other
valid orders and distorted, and the flips align every brick's direction within a sheet; a band of
bricks closed with a half turn has two twisted sheets.

Step 3, second part done (2026-11-26): `refine_patch` in the same header: given the cuts of every sheet
(positions from 0 to 1 in the sheet's orientation; symmetric in a twisted sheet), each brick of the
patch is cut into small bricks with its own shape functions, so the small bricks fill the patch
exactly whatever its shape; nodes on shared faces are merged (by position, 1e-9 of the patch's size);
each small brick knows its parent (its soil), each small node the mesh node at its place, and whether
it lies on a face shared with a brick outside the patch (held in the patch problems) as against the
mesh's own boundary (free: the ground surface). Tests: with uneven cuts, another number per sheet,
bricks numbered in other orders and distorted: the counts of small bricks and merged nodes, each
brick's small bricks adding up to its volume (1e-12), every small brick the right way round, the
mesh's nodes kept bit for bit; a corner patch of a larger grid holds exactly the nodes of its three
cut sides; bad cuts refused. Next: the choice of the cuts (fine across the piles near them, coarse
elsewhere) and the small nodes tied to each pile.

Step 3 done (2026-11-26): `patch_cuts` and `pile_tied_nodes`. The cuts of each sheet from a size
wanted at each place: `h_near` across the pile over its extent in the layer (from its surface points,
plus half a small brick), `h_along` along it (`h_near` again towards a head or tip inside the patch),
and `h_near + growth x distance` elsewhere, never above the layer's thickness; the number of pieces is
the integral of thickness / size and the cuts sit at its equal parts. The tied nodes: the small nodes
within R + margin of the axis between the first and last pile node, each with its segment, its position
in it and its offset from the axis. Test: a 0.6 m pile with a free tip in a 3 x 3 x 6 patch of 1 m
bricks (h_near 0.15, h_along 0.5): small bricks at most 0.15 across the pile, above 0.3 at the patch's
sides, at most 0.5 along it and 0.25 just below the tip; the same refinement with the bricks numbered
in other orders; every node inside the cylinder tied, none below the tip. To check in step 4: the
study's fine meshes were cubes of `h_near`; small bricks longer along the pile (`h_along`) are new
and must reproduce the study's numbers before they are the default.

Step 4, first part done (2026-11-26): `compile/pile_table.hpp` (Eigen private to `pile_table.cpp`; the
compile library now needs Eigen to build, docs/dependencies.md). `pile_fine_flexibility`: the small
bricks' stiffness from the stdBrick physics with each parent's E and nu, the tied nodes following the
pile's cross-sections as an Euler-Bernoulli beam's (the study's tie: cubic deflection, the section
turning with its slope), the cut faces held, bricks inside the pile left out; the soil's stiffness
condensed onto the pile's 6 DOFs a node (sparse LDLT) and inverted. `pile_coarse_flexibility`:
P K^-1 P^T through the patch's own bricks and the shadows. Test (`test_pile_table`: a 0.6 m pile, 3 m
long with a free tip, in a 3 x 3 x 5 patch of 1 m bricks, straight and distorted; 1,300 small bricks,
2 s a case in a debug build): the fine flexibility positive definite, the coarse one not negative
(rank-deficient: few coarse nodes), both halving with twice the stiffness, x as y for the centred pile;
the coarse bricks too stiff at every pile node (head, sideways: fine / coarse 2.7 straight, 2.4
distorted; axial 4.1), and the difference positive definite (smallest eigenvalue 4.8e-6 against a
head flexibility of 3.1e-5). Not yet: the comparison with the study's numbers (the same model through
both codes), the stiffness table and its banded Cholesky factor, pile nodes without soil (a free
length), soil elements other than stdBrick in the coarse flexibility (SSPbrick models need their own
element there), h_along against cubes.

Step 4, second part done (2026-11-26): `pile_spring_table`: K = (fine - coarse)^-1, its Cholesky factor
cut to a band of nodes along the pile, K_b = L_b L_b^T (refused with a message when the difference is
not positive definite). Test "the table makes the coarse patch answer as the fine one" (the same pile,
an Euler-Bernoulli beam of 30 GPa under a head force, a vertical load and a head moment; the coarse side
is the beam on coarse flexibility + table flexibility): head sideways / settlement over the fine
model's: rigid tie 0.38 / 0.49 (straight bricks) and 0.43 / 0.50 (distorted); whole table 1.000000 /
1.000000; band of 2 nodes 0.998 / 0.995 and 1.000 / 1.002; band of 1 node 0.942 / 0.977 and 0.953 /
0.988 (with the cuts placed on the pile, below: rigid tie 0.40 / 0.52 and 0.37 / 0.43;
band of 2 nodes 0.998 / 1.001 and 0.999 / 0.995; band of 1 node 0.940 / 0.989 and 0.970 / 0.970); K_b positive definite and zero outside its band. The full check of the node (three Vista CPU
presets, 363 / 366 / 360 tests) passed on the commit before this one.

Small-brick sizes, a first measurement (2026-11-26, `PileTable.DISABLED_SmallBrickSizes`; the same pile
and patch; the fine flexibility's head sideways / head rocking / axial / mid-pile sideways terms):

| h_near | h_along | small bricks | head sideways | rocking | axial | mid-pile sideways |
|---|---|---|---|---|---|---|
| 0.20 | 0.50 | 1,296 | 3.142e-5 | 6.03e-4 | 4.48e-5 | 1.382e-5 |
| 0.20 | 0.20 | 1,539 | 3.157e-5 | 5.82e-4 | 4.58e-5 | 1.291e-5 |
| 0.15 | 0.50 | 2,420 | 2.853e-5 | 5.27e-4 | 4.55e-5 | 1.207e-5 |
| 0.15 | 0.15 | 3,146 | 2.879e-5 | 5.25e-4 | 4.51e-5 | 1.145e-5 |
| 0.10 | 0.50 | 5,888 | 3.101e-5 | 7.38e-4 | 5.19e-5 | 1.311e-5 |
| 0.10 | 0.10 | 8,960 | 3.124e-5 | 7.09e-4 | 5.24e-5 | 1.231e-5 |

Two findings. (i) Bricks longer along the pile change the head terms by under 1 % (sideways) and 1 to
4 % (rocking, axial), and the mid-pile sideways term by 5 to 7 %: usable, with h_along of about the
pile's node spacing or less; to be judged on the pile's response, not on single terms. (ii) **The
result does not converge smoothly with h_near** (head sideways 3.14, 2.85, 3.10 e-5; rocking and axial
by up to 30 % and 15 %): which small nodes fall within R + half a brick changes with the cuts, so the
pile's effective radius and tip section jump. The study's meshes had the same rule but lines placed
on each pile (`lines()` in `final.py`), which this refinement does not do yet. To fix before the
table is trusted: place cuts symmetrically about the pile's axis and at its tip, and choose the tied
set so that its area is the pile's (or weight the rim nodes); then repeat this table and compare with
the study's numbers.

The cuts placed on the pile (2026-11-26, the fix of finding (ii)): `patch_cuts` now puts cut planes
through the pile's axis and every R / m from it across the pile (m = ceil(R / h_near)), and through
its head and tip along it (from a line fitted to the surface points' positions in the layer), so the
small nodes sit on the axis, at the radius and on the tip plane whatever the size. The same pile and
patch, h_along 0.5, the fine flexibility's head sideways term (e-5) against the small brick's size and
the rule for the tied nodes (within R + margin):

| small brick | R / 2 = 0.15 | R / 3 = 0.10 | R / 4 = 0.075 | R / 5 = 0.06 | R / 6 = 0.05 |
|---|---|---|---|---|---|
| margin 0 (nodes within R) | 3.84 | 3.61 | 3.64 | 3.45 | 3.49 |
| margin a quarter brick | 2.87 | 3.19 | 3.19 | 3.29 | 3.37 |
| margin half a brick (the study's rule) | 2.87 | 3.19 | 2.97 | 3.13 | 3.11 |
| mean of the first two | 3.36 | 3.40 | 3.41 | 3.37 | 3.43 |

So the limit is near 3.4e-5; "within R" comes down to it and "a quarter brick more" comes up to it,
each first order in the brick size (a staircase circle: 13 % and 15 % off at R / 2, 6 % at R / 3,
1 to 3 % at R / 6), and their mean is within 1.5 % of it at every size. The study's rule (half a
brick) stays 8 to 15 % stiff. The head rocking term (limit near 1.0e-3) and the axial term (near
6e-5, still rising at R / 6) converge more slowly with every rule (rocking 5.5 / 7.5 / 7.9 / 8.8 /
9.3 e-4 and axial 4.7 / 5.1 / 5.4 / 5.5 / 5.8 e-5 with a quarter brick). **Open, to settle next
with a pile of solid elements as the judge (a FemoraX model, step 10's first case brought forward):**
which rule and size the setup uses: the mean of the two rules (two condensations a pile, R / 3
bricks), or one rule with bricks of R / 5 or less; and whether rocking and axial need more (smaller
bricks at the head and the tip). Until then the tests use a quarter brick. These are errors of the
soil's flexibility; in a pile's response they are diluted by the pile's own flexibility (the study:
heads within 2 % of a fitted mesh with R / 3 to R / 2), to be measured the same way.

**Decided with the user (2026-11-26): the mean of the two rules is the default, the others stay
open.** `PileTieRule` (`compile/pile_table.hpp`): `Mean` (the default: the mean of the fine
flexibilities with the nodes within R and within R + a quarter brick; two condensations a pile),
`Within`, `QuarterBrick`, `HalfBrick` (the Python study's rule), chosen by an argument of
`pile_fine_flexibility`, so a later choice (smaller bricks with one rule, a tie fitted to the circle,
weights at the rim nodes) is one more value, and each can be compared in
`PileTable.DISABLED_SmallBrickSizes`. Still to do: the judge, a pile of solid elements in FemoraX
(head displacement, rotation, settlement), which may change the default; the rocking and axial terms.
The same test pile with the default (bricks of R / 2 across the pile): head sideways, fine / coarse
2.9 (straight bricks) and 3.3 (distorted); the rigid tie gives 0.37 / 0.48 and 0.35 / 0.41 of the fine
model's head displacement / settlement, the whole table 1.000000, a band of 2 nodes 0.998 / 0.994 and
0.999 / 0.994, a band of 1 node 0.955 / 0.972 and 0.974 / 0.965.

**The judge: a pile of solid elements (2026-11-26, `PileTable.DISABLED_ASolidPileJudgesTheTieRules`,
release build, 150 s; log `/work/08189/amnp95/femorax_logs/pile_judge_20261126.log`).** The same pile
(0.6 m, 3 m long, 30 GPa, free tip) as stdBricks on a mesh fitted to its circle (a square core, rings
to the circle and out to the 3 x 3 x 5 box; the head section rigid), sharing its nodes with the soil
(30 MPa): the head's flexibility with 3,150 / 7,040 / 17,400 bricks: sideways 1.538 / 1.556 / 1.565
e-5, rocking 9.75 / 9.71 / 9.65 e-6, settlement 6.48 / 6.54 / 6.57 e-6 (converged within about 1 %).
The Euler-Bernoulli beam on the fine patch's soil, over the solid pile's (finest mesh), head sideways /
rocking / settlement:

| rule | bricks of R / 2 | R / 3 | R / 4 |
|---|---|---|---|
| within R | 1.098 / 1.043 / 1.125 | 1.061 / 1.023 / 1.077 | 1.063 / 1.025 / 1.075 |
| a quarter brick more | 0.931 / 0.954 / 0.952 | 0.988 / 0.985 / 1.002 | 0.985 / 0.983 / 0.999 |
| half a brick more (the study's) | 0.931 / 0.954 / 0.952 | 0.988 / 0.985 / 1.002 | 0.946 / 0.962 / 0.960 |
| the mean (the default) | 1.015 / 1.000 / 1.039 | 1.025 / 1.004 / 1.040 | 1.025 / 1.004 / 1.037 |

So in the pile's response the errors are smaller than in the soil's flexibility alone, as expected:
the default is within 2.5 % of the solid pile in the head's displacement, 0.4 % in its rotation and
4 % in the settlement at every brick size, R / 2 included; "a quarter brick more" is as close with
bricks of R / 3 or R / 4 (within 2 %, one condensation instead of two) but 5 to 7 % stiff at R / 2;
the study's rule jumps between sizes; "within R" is 6 to 12 % soft. The default stands
(`PileTieRule::Mean` with bricks of R / 2 to R / 3); the cheaper candidate for later is
`QuarterBrick` with R / 3. This is one short, nearly rigid pile in uniform elastic soil: a slender
pile and layers are for step 10's system tests.

The patch against the whole model (2026-11-26, `PileTable.APatchWithOneRingStandsForTheWholeModel`): a
5 x 5 x 7 model of 1 m bricks, the pile off the centre of its brick column, 3 m long with a free tip.
The pile on the model's coarse bricks through a table measured on a patch only, head sideways /
rocking / settlement over the same pile on the whole model refined: rigid tie 0.45 / 0.32 / 0.52; the
table from the pile's own 3 bricks 0.85 / 0.93 / 0.96; with one ring (36 bricks) 0.997 / 1.000 / 0.978;
with two rings (125 bricks) 1.000 / 1.000 / 0.996. The study's numbers (one ring within 1 %, the own
bricks alone 12 to 15 % stiff in the head) reproduced by the C++; the settlement with one ring is 2 %
short. One ring stays the default.

A free length above the ground (2026-11-26): a pile node without soil has zero rows in both
flexibilities and no spring (`PileSpringTable::active`); the table is formed over the other nodes.
Only the segments wholly in the soil count (`pile_embedded_segments`, the shadows' rule, also for the
tied nodes): the soil along a segment that the ground surface cuts is left out, so a pile node at the
ground surface is best (Femora's side; to be said in the schema text). Test
(`PileTable.AFreeLengthAboveTheGroundHasNoSpring`): a pile standing 1 m out of the ground has no
spring on its two upper nodes, and the table of its embedded part equals the table of the same pile
cut off at the surface (1e-8).

The model's own element in the coarse flexibility (2026-11-26): `PileSoilElement` (StdBrick, SSPbrick),
an argument of `pile_coarse_flexibility`; the fine patch always uses stdBrick. The 5 x 5 x 7 model with
SSPbrick as its element, the table from a patch with one ring: 0.997 / 1.000 / 0.979 of the refined
model's head sideways / rocking / settlement (rigid tie 0.48 / 0.33 / 0.54); with stdBrick's coarse
flexibility in the table by mistake 1.021 / 1.015 / 0.989, so the element matters by about 2 % here.
**Step 4 done** (the study's own meshes were not run through the C++: its findings are reproduced by
the patch-against-model test and the solid-pile judge).

Along the pile: refinement only at a head or tip (2026-11-26). `patch_cuts` took the outermost
surface points of a layer as the pile's ends in it, so every layer the pile passed through was refined
to `h_near` at both its faces; the pile's extent along a layer is now where its axis enters and leaves
it (the fitted line taken to the pile's ends), and only a head or tip inside a layer is refined and
anchored. With `h_along` 0.5 the test patch has 1,440 small bricks (2,304 before). The judge again
(log `pile_judge2_20261126.log`), the default rule, bricks of R / 2, R / 3, R / 4: head sideways 1.007 /
1.015 / 1.014, rocking 0.988 / 0.991 / 0.991, settlement 1.028 / 1.028 / 1.025 of the solid pile's
(before: 1.015-1.025, 1.000-1.004, 1.037-1.040); a quarter brick: 0.92 at R / 2, 0.98 at R / 3 and
R / 4. So small bricks as long as the pile's segments are enough for the pile's response.
A lesson for reading the tables above: the soil's flexibility on the pile's DOFs alone (no beam) is
not comparable between layouts along the pile. With small nodes only at the pile nodes' levels each
pile node is a disc of its own in the soil (the head sideways term 4.5e-5, the mid-pile one 2.2e-5);
with small nodes between them the tie's cubic interpolation links neighbouring pile nodes through the
soil nodes (3.4e-5, 1.3e-5). With the beam's own stiffness added the two agree within about 1 %. The
judge is the pile's response; the size tables above were measured with the earlier cuts.

Step 5, first part (2026-11-26): `compile/pile_slice.hpp`, `pile_slab_push`: a slab of bricks one brick
thick, the displacement across it held (plane strain), the nodes of the pile's section moved together
step by step along a direction, the soil FemoraX's own PressureIndependMultiYield (20 surfaces, the
plastic stage from `initial_state`) in stdBrick elements; Newton with a sparse factorization per
iteration, the state committed after each converged step; the result is the force per length against
the displacement. The slab's small bricks come from the patch machinery (a pile segment through a slab
gives one layer). Test (`test_pile_slice`: a 0.6 m section in a 5 x 5 m slab, cohesion 30 kPa, G
11.5 MPa): the first step elastic (twice the modulus, twice the force), the force rising and the
secant stiffness falling to under half. Numbers (release build, small bricks of R / 3, 400 bricks, 25
steps to 30 mm, 4.5 s): elastic stiffness 5.2 G; p = 2.4 / 6.7 / 10.4 / 13.4 / 15.9 / 17.9 su D at
0.8 / 3.3 / 7.5 / 13 / 21 / 30 mm, the secant at 0.87 / 0.61 / 0.42 / 0.30 / 0.23 / 0.18 of the
elastic one. **Open before the curve is used:** (i) the limit load: a rough disc in rigid-plastic
Tresca soil has 11.9 su D (Randolph & Houlsby 1984), J2 in plane strain 2 / sqrt(3) of it (13.8); the
slice is at 17.9 su D at 30 mm and still rising, and with bricks of R / 2 it is higher still (16.0 at
17 mm against 14.5): fully integrated bricks lock under the isochoric plastic flow, so try SSPbrick
for the slice and say what the model's own elements do (the user's models have the same bricks);
(ii) Newton stops converging with large steps near the limit (10 of 13 steps in the test's coarser
run): a line search or smaller steps; (iii) the coarse slice (loaded through the shadow's weights) and
the softening curve; (iv) the chain fitted to it (step 7).

The limit load by element (2026-11-26, `PileSlice.DISABLED_TheLimitLoadByElement`, release build, 45 s;
`pile_slab_push` takes the slab's element): pushed to 60 mm (10 % of the diameter), p in su D at 1.7 /
6.7 / 15 / 27 / 42 / 60 mm: stdBrick with bricks of R / 2: 4.4 / 10.6 / 15.3 / 19.0 / 21.9 / (stopped);
R / 3: 4.2 / 9.9 / 14.1 / 17.3 / 19.7 / 21.7; R / 4: 4.2 / 9.7 / 13.7 / 16.8 / 19.0 / 20.9; SSPbrick,
R / 2: 4.4 / 10.6 / 15.5 / 19.4 / 22.5 / 25.1; R / 4: 4.2 / 9.8 / 13.9 / 17.1 / 19.5 / (stopped). So it
is **not** locking of the fully integrated brick (SSPbrick gives the same or more), and the force is
still rising at 21 su D, above the 13.8 of the theory. Not explained yet. To check next, in this order:
the slab's bricks away from the section (they grow to the slab's 1 m bricks within about one diameter,
where the flow mechanism of the limit load lies: a uniform fine slab); the section's staircase (the
tied nodes reach R + a quarter brick); the material's strength in plane strain against its cohesion
(one element in simple shear); the slab's sides (2.2 m from the section, held). Until then the curve is
trustworthy only in its early part (it agrees between elements and sizes within 3 % up to about
7 mm, 10 su D).

Step 5, the rest (2026-11-26). (a) The slice solver cuts a step that does not converge (halves from the
last converged state, up to ten times). (b) The soil law alone: one brick in simple shear, plane strain,
gives the shear modulus at a very small strain and 2 / sqrt(3) of the cohesion at 30 %, flat at the end
(stdBrick and SSPbrick): the material's strength is the theory's. (c) The coarse slice
(`pile_slab_load`: the slab's own bricks loaded through the section's mean, `pile_section_mean`) and
the softening curve (`pile_softening`: (fine secant flexibility - coarse at the same force) / (the same,
elastic)). A 0.6 m section in 1 m bricks, clay of 30 kPa: the coarse bricks have 61 % of the fine
slice's elastic flexibility; softening 1.17 / 1.73 / 2.68 / 3.96 / 5.48 at 1.5 / 4.9 / 8.4 / 11.4 / 13.9
su D (`PileSlice.TheMissingFlexibilitySoftensWithTheForce`).
(d) **The limit load, what is known.** With a soil that reaches its strength at 1 % strain
(`DISABLED_TheLimitLoadWithAStiffBackbone`, `...WithVerySmallBricks`; stdBrick, p in su D at 3.3 /
7.5 / 13.3 / 20.8 / 30 mm):

| small bricks | 3.3 mm | 7.5 mm | 13.3 mm | 20.8 mm | 30 mm |
|---|---|---|---|---|---|
| R / 3 (676 bricks) | 7.30 | 11.49 | 14.45 | 16.83 | 18.80 |
| R / 6 (1,600) | 7.00 | 10.76 | 13.40 | 15.47 | 17.09 |
| R / 12 (3,600; 9 minutes) | 6.99 | 10.53 | 13.00 | 14.90 | 16.31 |

The growth of the bricks away from the section changes it by under 2 % and SSPbrick gives the same
within 1.5 %. So the excess over the theory's 13.8 su D is mostly the small bricks' size, converging
slowly (about first order: the limit of the sequence near 15.7 at 30 mm), and a remainder of about
14 % that is not explained (the force still rises with the displacement). In numbers that matter: at
forces up to 10 su D the curve with bricks of R / 3 is within 7 % of the finest one (4 % up to 7 su D);
at 14 su D and above it is 10 to 15 % high. **Consequence, to tell the user:** the slider's curve is
good for moderate yielding and too strong near the limit load, on the side of a pile that is too
stiff there; a fine FemoraX model with the same bricks has the same excess (it is the element's and
the mesh's, not the method's). Options for later: finer slices with an extrapolation in the brick
size (slices are per soil and pile size, not per pile), or a cap at the theory's limit.
**Step 5 done as far as the curve; its limit-load accuracy is open.**

Step 6 done as far as the table (2026-11-26): `merge_patch_cuts` (a patch refined for several piles),
`pile_slab_push`'s `measured` nodes (the force on one of several sections), and
`pile_neighbour_table(soil, spacings, forces)` / `pile_neighbour_factor(table, spacing, force, cos2)`
(`compile/pile_slice.hpp`). Two sections one behind the other, pushed together through a fine slab
(lengths in diameters, so a table belongs to a soil: 24 x 16 diameters, small bricks of a sixth),
against one alone: (displacement of the pair / of the single one at the same force) / (the same in the
elastic step); the factor on a pile's softening is the table's value to the power cos^2 of the angle
between the line of the two piles and the force. For the test clay (cohesion 30 kPa, G / c = 385;
release build, 2 minutes for a single section and four pairs), at 2 / 4 / 6 / 8 / 10 c D:

| spacing | elastic interaction | 2 | 4 | 6 | 8 | 10 |
|---|---|---|---|---|---|---|
| 2 D in line | 1.55 | 1.04 | 1.11 | 1.24 | 1.50 | 1.95 |
| 3 D in line | 1.42 | 1.02 | 1.05 | 1.11 | 1.22 | 1.47 |
| 4 D in line | 1.34 | 1.01 | 1.03 | 1.05 | 1.11 | 1.21 |
| 6 D in line | 1.21 | 1.00 | 1.00 | 1.01 | 1.01 | 1.03 |
| 3 D side by side | 1.26 | 0.99 | 0.97 | 0.94 | 0.90 | 0.87 |

The elastic interaction agrees with the Python study's (1.58 / 1.46 / 1.37 / 1.23 in line, 1.28 side by
side at 3 D); the extra softening is the same in kind and smaller at a given force (the study, 3 D in
line: 1.08 / 1.18 / 1.47 at 4 / 6 / 8 su D; here 1.05 / 1.11 / 1.22): another soil law, with a higher
force for the same yielding. Side by side the pair is slightly stiffer than the elastic interaction
says (0.87 to 0.99), which the cos^2 rule takes as 1: on the stiff side by up to about 10 % of the
missing flexibility at high loads; noted, not modelled. Not yet: the warning for piles of different
interfaces closer than 4 to 6 diameters (with the reader, step 9); the table per soil computed at
setup and reused (step 11); the limit-load caveat of step 5 applies to these slices too.

Step 7, first part (2026-11-26): the slider's chain. Physics: `physics/interfaces/slider_chain.hpp`,
`SliderChain<NP>` (NP parts in series, each a spring of compliance c_j beside a friction block of
threshold lam_j; state: the parts' stretches; `update(params, committed, trial, force, stretch,
compliance)`), FemoraX's own, no OpenSees counterpart. The fit (host):
`pile_slider_chain(curve, cohesion x diameter, tributary length, missing flexibility, neighbour factor,
chain)`: 14 parts joining at 0, 0.25, 0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 12, 15 c D, their compliances the
increases of the slope of (factor - 1) F0 x force. Test: on first loading the chain's stretch is the
curve's at its thresholds (1e-12), in both directions; after a reversal Masing's curve
h(fa) - 2 h((fa - f) / 2); the loop closes; a small cycle inside a large one leaves no trace once
closed; the tangent compliance is the stretch's derivative; the committed state is not touched; a
neighbour factor scales the first-loading stretch. One slider per pile node and lateral direction,
the two directions independent (a first version: a load at 45 degrees yields each direction alone;
"two lateral directions at once" stays on the list). Next: the pile's run-time form (the banded
table, the Newton on the sliders' stretches: step 0) as physics with fixed sizes, then the kernels.

Step 7 done (2026-11-26): the pile's run-time form as physics. `physics/interfaces/pile_spring.hpp`,
`PileSpring<NN>` (NN: a compile-time bucket of pile nodes, n used, as the fiber sections' classes; the
band `kPileBand` = 2 nodes): Params hold the banded factor L (18 values a row), the pile's frame, the
banded S = E^T K_b E (`setup`, once) and a chain per slider (2 a node: the two lateral axes); state:
the chains' parts and a convergence flag (as the force beam's). `compute(params, committed, trial, gap,
lambda)`: lambda = K_b gap without sliders; with them Newton on the stretches g from the committed
ones, F = g - chain(E^T K_b gap - S g), (I + C S) dg = -F by banded elimination without pivoting, then
lambda = K_b (gap - E g). Memory for NN = 64: Params about 68 KB (the chains 14 KB, L 55 KB), state
14 KB a buffer. Tests (`test_pile_spring`, 7 nodes, a random banded factor): S against the dense
E^T K E and zero outside its band; without sliders K_b gap (1e-12); along a path with reversals (to
+1, -1, back to 0, to +1) every step converges, lambda = K (gap - E g) (1e-10), each chain's stretch
is its own update under its own force, the committed state is untouched, the lateral force falls
below 0.8 of the elastic one, a force stays at zero gap, and the force at the second +1 equals the
first's. Not yet: the tangent for implicit stages (K_b - K_b E (I + C S)^-1 C E^T K_b), the host
function that fills Params from `PileSpringTable` and the chains, and step 8 (how a pile becomes a
batch entry in the kernels: an architectural change, to be proposed to the user first).

The spring's tangent and its parameters from a table (2026-11-26): `PileSpring::tangent_apply`
(dlambda = K_b dgap - K_b E (I + C S)^-1 C E^T K_b dgap at the forces of a computed state; test: equal
to the finite difference of `compute` within 1e-5 on the way up and after a reversal, symmetric to
1e-10, positive definite, softer than the elastic table) and `pile_spring_params<Spring>(table,
pile_nodes)` (`compile/pile_table.hpp`: the banded factor, the frame and S from a `PileSpringTable`
cut to the run-time band; a table with entries outside the band is refused; test: the physics gives
the table's forces for the patch's real table, 1e-11). What steps 5 to 7 still lack together: a
yielding fine model in 3D to judge the whole chain (slices, neighbour factor, sliders) in FemoraX,
as the Python study did; it needs the host slab solver in 3D with the pile's beam, or the kernels.

**The whole chain with yielding soil, on the host (2026-11-26,
`PileYield.DISABLED_TheSlidersAgainstAFineYieldingModel`, release build, 19 s; log
`pile_yield_20261126.log`).** The 0.6 m pile, 3 m long with a free tip, at the centre of a 3 x 3 x 5
block of clay (PressureIndependMultiYield, cohesion 30 kPa, G 11.5 MPa; sides and bottom held), a
sideways force on its head in 12 steps to 150 kN. The reference: the beam tied to the block refined
(small bricks of R / 2, the soil yielding; the head moves 0.39 / 0.85 / 1.41 / 2.09 / 2.91 / 3.93 mm at
25 / 50 / 75 / 100 / 125 / 150 kN). The method: the beam on the block's own 1 m bricks (yielding too)
through `PileSpring` with the table of step 4 (band of 2 nodes) and the chains of step 7 fitted to the
slices of step 5 (a slab of the block's plan). Head displacement / largest moment over the
reference's:

| head force (kN) | 25 | 50 | 75 | 100 | 125 | 150 |
|---|---|---|---|---|---|---|
| the elastic spring | 0.934 / 0.961 | 0.861 / 0.930 | 0.790 / 0.900 | 0.721 / 0.873 | 0.654 / 0.849 | 0.590 / 0.827 |
| the spring with sliders | 1.007 / 1.000 | 1.008 / 0.999 | 0.998 / 0.990 | 0.983 / 0.982 | 0.962 / 0.972 | 0.937 / 0.961 |

So the C++ chain reproduces the Python study's finding with FemoraX's own soil law: the sliders keep
the head within 1 % up to half the load and within 6.3 % at the largest (the elastic spring: 7 to
41 % stiff), the moments within 4 %. For this the fine patch's tie exposes itself (`pile_tie`) and the
host has a block of yielding soil (`PileSoilBlock`, `compile/pile_slice.hpp`). One pile, one direction,
a monotonic push, the patch the whole model, the reference a beam tied to the fine mesh (not a solid
pile): cycles, two directions, groups and layers remain for step 10.

**Step 8, the plan (approved by the user, 2026-11-26).** The spring runs in the real solver through
what exists:
- *The shadows are virtual nodes* (6 DOFs, no mass, the pile node's place) whose values are constraint
  slots, their rows the weights of `pile_shadows` (the machinery of "Exact constraints": expand /
  contract; a new generator beside the embedded node's).
- *Each pile's spring is one element* of a batch: `PileSpringElement<NN>` (NN pile nodes at most: size
  classes 16, 32, 64, later 128, as the fiber sections'), its nodes the pile's nodes then their shadows
  (2 NN nodes of 6 DOFs; unused ones padded and scattered nowhere), its Params the spring's (one
  parameter set a pile), its state the sliders' (`POINT_STATE`, committed and swapped like material
  state), the force through the beams' flat kernel and the operator through `operator_apply` /
  `tangent_apply` (the beams' element-operator path), the convergence flag checked like the force
  beam's. No mass. It needs no material: a material kind of its own with one empty entry.
- *The stable step:* the spring adds stiffness between the pile and the soil's mean; its element bound
  uses K_b (the elastic table: the stiffest response) with its nodes' shares of the nodal and element
  masses; to be measured against the beam's own step (the Python study: the spring did not lower it).
- *The setup* (`compile/pile_setup`): from an interface in memory (`io::PileInterface`: the pile's beam
  elements, the radius, options) to the virtual nodes, their rows and each pile's Params (steps 1 to
  7), with the refusals (inclined piles, PressureDependMultiYield around a pile, piles longer than the
  largest class); the model file's text is asked separately (step 9).
- *Sub-steps (one commit each):* (a) the element wrapper as physics, with tests against `PileSpring`;
  (b) the setup in memory and the virtual nodes in the DOF numbering; (c) registry, batches, the
  explicit run against a host recurrence; (d) the stable step; (e) the implicit operator and Newmark
  against the host model of `PileYield`; (f) the H200; then step 9.
The node's full check passed on 8442a12 (vista-cpu-debug 374, release 377, ubsan 371).

Step 8a done (2026-11-26): `physics/elements/pile_spring_element.hpp`, `PileSpringElement<NN>` (2 NN
nodes of 6 DOFs: the pile's, then their shadows; one point whose state is the spring's; no mass; force
[lambda; -lambda]; `operator_apply` with the spring's tangent, or the elastic table with `initial`,
and its diagonal; the stable step's bound: the shadows and massless DOFs held, the largest row sum of
|M^-1 K_b| with the nodes' shares of the nodal masses; `converged`), and `MaterialKind::None` in
`contracts.hpp`. Test (`PileSpring.AsAnElement`, 7 nodes in the class 8): the element's force and
state are the spring's bit for bit, the unused node gets nothing, the pile and its shadows moving
together give no force, the operator is the derivative of the force (1e-5) and its diagonal the
operator's, the initial operator the table's; the omega^2 bound is above the exact eigenvalue (2.7
times it here: a row-sum bound; an exact eigenvalue at the start of a stage if it ever sets the step).
Next: 8b (the setup in memory, the virtual nodes in the DOF numbering).

Step 8b, first part (2026-11-26): `io::WeightedDof` and `Model::weighted_dofs` (in memory only: a
node's DOF as a weighted sum of other nodes' DOFs) and their rows in `number_dofs` (constraint slots,
not exact rows for the explicit mass: the shadows carry none; a DOF the node does not have, a
weighted DOF that is also fixed, are refused). Test (`LinearConstraints.WeightedDofsGetSlotsWithTheir
Rows`): a virtual 6-DOF node on a brick's nodes gets six slots with its rows, a term on a fixed DOF
dropped; the compile step takes the model. Next: `compile/pile_setup` (an interface in memory to the
virtual nodes, their weighted DOFs and each pile's Params), then 8c.

Step 8b, second part (2026-11-26): `io::PileInterface` and `Model::pile_interfaces` (in memory: the
beam elements of the interface's piles, the radius, optionally the bricks), and `compile/pile_setup.hpp`,
`add_pile_shadows(model)`: each connected chain of the interface's beams is a pile, walked from its
head (the end higher along z), refused when it branches, closes a loop, is not straight or has no
segment in the bricks; its surface points located in the bricks; one virtual 6-DOF node a pile node
(new tags after the largest), its DOFs `WeightedDof`s from `pile_shadows`, or fixed above the ground.
Tests (`test_pile_setup`): a pile of six beams listed out of order and from their lower nodes in a
3 x 3 x 5 grid: found from its head, 7 virtual nodes, 42 weighted DOFs and 42 constraint slots; a rigid
motion of the soil gives every shadow that translation and rotation (2e-14); a pile 1 m out of the
ground: the two upper shadows fixed; a branching pile, a brick in the interface and a radius of 0
refused. Next: the rest of 8b (each pile's table and chains from its patch, the soil's moduli from the
bricks' materials; the spring elements added to the model in memory), then 8c.

Step 8b done and 8c, first part (2026-11-27): the spring in the solver. In memory:
`io::ElementType::PileSpring` (2 x `io::kPileSpringNodes` = 32 nodes: the class of 16 pile nodes
first), `io::NoMaterialData`, `ElementGroup::element_params` (the element's own parameters as bytes).
Physics: `physics/materials/no_material.hpp` (`NoMaterial`, `MaterialKind::None`, accepted by
`CompatiblePair`). Registry: `NoMaterialEntry` (29 material entries: one more generated kernel unit)
and `PileSpringEntry` (its Params copied from the group's bytes). The setup,
`compile/pile_setup.hpp`, `add_pile_springs(model)`: the shadows, then for each pile its patch (one
ring; faces whose four nodes have their translations fixed in the model are held, an option of
`refine_patch`), the refinement (R / 2 across, the shortest segment along), the fine flexibility with
the default tie rule, the coarse one with the model's element, the table in the run-time band, and one
`PileSpring` element (the pile's nodes and their shadows, padded by repeating the last) with one
material without data; soil moduli from ElasticIsotropic or PressureIndependMultiYield (G, K: its
yielding not yet), PressureDependMultiYield refused, mixed brick types refused, more than 16 pile
nodes refused. Test (`PileRun.AStaticPushOnThePilesHeadGivesTheHostsAnswer`): the 0.6 m pile in a
3 x 3 x 5 grid of 1 m bricks with fixed sides and base, a 10 kN push on the head in one LoadControl
step through `run_model`: the head's displacement and rotation equal the host's (Kb + (Fc + K_b^-1)^-1)^-1 f
for the same table within 6e-14. The static stage needs `solver_max_iterations` 20,000 (GMRES with
Jacobi on a small stiff system: the small-model direct solver's case again). `test_material_state`
instantiates every registered pair with 24-value arrays: it now skips elements with more DOFs
(gcc's release build flagged the bounds).
Not yet: the sliders in the setup (PressureIndependMultiYield soil: slices, chains, neighbour factors);
explicit runs and the stable step (8d); implicit dynamics (8e); the H200 (8f); size classes 32 and 64.

Step 8d, first part (2026-11-27): an explicit run (`PileRun.AnExplicitRunSettlesAtTheStaticAnswer`): the
same model with masses (soil 2 t/m3, the pile 2.5 t/m3 with its rotary inertia), alphaM 40 on every
element, a constant 10 kN head force, CentralDifference at 2e-5 s for 1.2 s: it settles at the static
run's head displacement within 3.5e-12 and its rotation likewise. The stage's stable step is 7.15e-5 s
(correction, 2026-11-27: the fine model and the rigid tie, which have no spring, have the same step, so
the pile's own beam elements set it, not the spring). The spring's bound is now the smaller of the row
sums of |M^-1 K_b| and of |M^-1/2 K_b M^-1/2| (both upper bounds; the second much tighter when a node's
rotational masses are far below its translational ones): 1.40 times the exact eigenvalue in
`PileSpring.AsAnElement` (2.7 before).

The sliders in the setup (2026-11-27): `add_pile_springs` fits a chain per pile node and lateral axis
when the brick holding the node is PressureIndependMultiYield: the softening curve of that soil from a
fine and a coarse slab of 3 x 3 bricks of the node's brick's plan size, one brick thick (once per
material), the chain from it with the node's tributary length and its missing flexibility in that
axis; no neighbour factor yet (1); a friction angle refused (the curve is fitted to cohesive soil).
Test (`PileRun.YieldingClayAroundThePileSoftensTheHead`, the pile in the 3 x 3 x 5 grid, clay of
30 kPa, G 11.5 MPa, the material stage switched to plastic, a head force in six LoadControl steps):
the head at 25 / 75 / 150 kN 0.424 / 1.535 / 4.016 mm against 0.393 / 1.178 / 2.356 mm with elastic
soil of the same moduli; PileYield's host model (the pile at the block's centre, the beam tied to the
refined yielding block) gave 0.39 and 3.93 mm at 25 and 150 kN. 4 s in a release build.
The sliders follow the soil's material stage (2026-11-27): the spring's Params name the soils its
sliders were fitted to (`slider_material`, up to `kPileSliderSoils` = 4, the model's material
indices), and the element's own `set_material_stage` (called by the batches' stage update for an
element that has it) turns the sliders on while any of them is plastic. So in the elastic stage
(gravity) the spring is elastic, as the soil is; tested: the yielding-clay model without the switch
gives the elastic run within 1e-9. The chains start from zero stretch at the switch, whatever the
lateral force then (normally near zero after gravity).

Step 8e (2026-11-27): implicit dynamics (`PileRun.NewmarkFollowsCentralDifference`): a sudden 100 kN
head force, alphaM 5, 0.1 s; Newmark with Newton at 1e-4 s (the spring's tangent, and with yielding
clay the sliders' tangent, in the matrix-free operator) against CentralDifference at 2e-5 s: the head
histories within 1.7e-2 of the peak (elastic, 2.76 mm) and 7.9e-3 (yielding clay, 4.23 mm); halving
both steps takes the elastic difference over 0.2 s from 1.97e-2 to 7.95e-3, so it is the schemes'
time discretization. Every Newton iteration converged at NormDispIncr 1e-12. Not a comparison with
an independent host recurrence (the static runs are: 6e-14); the explicit kernels and the implicit
operator agree with each other.

**The pile's node spacing, a dimensionless rule (added to the plan with the user, 2026-11-27; before
step 10).** The spring acts at the pile's nodes only (one table row and one slider per node, as p-y
springs), so the node spacing Delta sets how finely the soil reaction is resolved, and the pile's
elements set the explicit step (pile step / soil step about 0.58 (Delta / h) (Vp / c_pile)). The
procedure does not depend on the beam's section (elastic or fiber, displacement or force beam: the
table is the soil's alone, the tie a fixed cubic shape between rigid discs), so the rule is about
the soil and the geometry. Candidate: Delta about 1 to 2 D, near the soil brick size h, and at least
4 nodes over the pile's active length (Randolph 1981: about D (E_pile / E_soil)^(2/7)); evidence so far
two points of the Python study (1 m elements of a 0.6 m pile in 1 m bricks: head 1.02, moment 1.00;
2 m: 0.96, 1.08). The study, in FemoraX against fine models: Delta / D = 0.5, 1, 1.5, 2, 3; h / D = 1
to 4; two stiffness contrasts E_pile / E_soil; elastic and yielding clay; lateral head loads (head,
largest moment and its depth). Then the rule in the setup: a warning naming the pile when its spacing
is outside it. Also to test in step 10: a pile that yields itself (a fiber section in a force beam)
against a fine model; so far every comparison had an elastic pile.

The node-spacing study, yielding part (2026-11-27, `PileYield.DISABLED_TheNodeSpacingWithYieldingClay`,
release build, about 10 minutes; logs `pile_spacing_yield_20261127.log` and `..._yield2_...`): the 3 x 3 x 5
block of clay (cohesion 30 kPa, G 11.5 MPa, 1 m bricks), a 3 m pile at its centre pushed at its head;
the reference: the pile with nodes every 0.25 m tied to the block refined (2,448 small bricks of R / 2);
the method at spacings of 0.5 to 1.5 m with its chains (each node's tributary length). Head / largest
moment over the reference's:

| E_pile / E_soil (L_a / 4) | Delta / D | 1/3 of the load | 2/3 | the full load |
|---|---|---|---|---|
| 1000 (1.08 m = 1.8 D), to 150 kN | 0.83 | 0.998 / 1.004 | 0.971 / 0.979 | 0.921 / 0.945 |
| | 1.25 | 0.987 / 0.967 | 0.957 / 0.945 | 0.906 / 0.931 |
| | 1.67 | 0.969 / 1.017 | 0.945 / 0.992 | 0.890 / 0.960 |
| | 2.5 | 0.998 / 1.109 | 0.993 / 1.088 | 0.968 / 1.070 |
| 100 (0.56 m = 0.93 D), to 75 kN | 0.83 | 0.981 / 0.979 | 0.963 / 0.970 | 0.933 / 0.955 |
| | 1.25 | 0.976 / 1.095 | 0.957 / 1.063 | 0.930 / 1.031 |
| | 1.67 | 0.910 / 1.067 | 0.891 / 1.038 | 0.864 / 1.012 |
| | 2.5 | 0.904 / 1.021 | 0.891 / 0.984 | 0.876 / 0.957 |

So the elastic rule holds in yielding clay: within Delta <= L_a / 4 (the rows down to 1.67 for the stiff
pile, 0.83 for the softer one) the head is within 3 % and the moment within 3-4 % at a third of the load;
beyond it the moment (+7 to +11 %) or the head (-9 to -10 %) goes off. At the largest loads every
spacing is 5 to 11 % stiff in the head: the sliders' own error with heavy yielding (the slices' limit
load, step 5), which the spacing does not change. The softer pile was taken to 75 kN: at 150 kN the
soil at its head fails and the fine model has no solution. Both the reference and the method use the
quarter-brick tie here (the setup's default is the mean rule).

The size classes 32 and 64 (2026-11-27): `ElementGroup::pile_class` and `io::node_count(group)` (a
pile spring's nodes are twice its class), `PileSpringEntry<16>`, `<32>`, `<64>` (picked by the group's
class, `accepts`), the setup's choice of the smallest class that holds the pile (more than 64 nodes
refused); `PileSpring::used(p)` bounds the used nodes by the class (gcc's array-bounds warnings);
the tests' reference assembly keeps its element buffers on the heap (the class 64's 768 DOFs
overflowed the thread-local storage the aarch64 linker allows). Test
(`PileRun.LongerPilesTakeTheLargerSizeClasses`, piles of 0.5 m segments standing out of the ground:
21 and 37 nodes): the group's class, connectivity and table, and the compile step's batch. Through
the solver (`PileRun.EverySizeClassGivesTheSameRun`, `PileSetupOptions::min_class`): the 7-node pile
set up in the classes 16, 32 and 64 (the unused nodes padded) gives the same static head displacement
and rotation to 10 digits.

The node-spacing study, elastic part (2026-11-27, `PileTable.DISABLED_TheNodeSpacingStudy`, release
build, 25 minutes; log `/work/08189/amnp95/femorax_logs/pile_spacing2_20261127.log`). A 0.6 m pile 12 D
long in a 7.2 x 7.2 x 9.6 m box of elastic soil, a sideways head force; the method as the setup builds
it (spring nodes every Delta, the table from the pile's bricks and one ring, banded, on the model's
bricks of size h) against the pile with nodes every D / 4 tied to the whole box refined (26,620 small
bricks). Head displacement / largest moment over the reference's (the moment read at the nodes):

| E_pile / E_soil, h / D | Delta / D 0.5 | 1.0 | 1.5 | 2.0 | 3.0 |
|---|---|---|---|---|---|
| 1000, 1 | 0.993 / 1.001 | 0.984 / 0.985 | 0.981 / 1.008 | refused | refused |
| 1000, 2 | 1.007 / 0.997 | 0.997 / 0.990 | 0.996 / 1.010 | 0.972 / 1.004 | 0.963 / 1.171 |
| 1000, 4 | 0.965 / 1.003 | 0.970 / 0.980 | 0.964 / 0.997 | 0.946 / 0.997 | 0.944 / 1.153 |
| 100, 1 | 0.989 / 0.991 | 0.969 / 1.036 | 0.964 / 1.164 | refused | refused |
| 100, 2 | 1.002 / 1.003 | 0.983 / 1.042 | 0.978 / 1.163 | 0.920 / 1.043 | 0.902 / 1.023 |
| 100, 4 | 0.968 / 0.997 | 0.954 / 1.031 | 0.934 / 1.140 | 0.889 / 1.037 | 0.879 / 0.990 |

What it says. (i) A spacing of twice the brick size or more is refused by the setup (the fine patch is
then not softer than the coarse bricks: the tie spreads a pile node over two bricks); 1.5 h worked.
(ii) The pile's active length L_a = D (E_pile / E_soil)^(2/7) (Randolph 1981: 4.3 m and 2.2 m here) sets
the spacing: with Delta <= L_a / 4 (Delta / D up to 1.5 for the stiff contrast, up to 0.5-1 for the
softer one) the head is within 3.5 % and the moment within 4 %; at L_a / Delta of about 2.5 the moment
is 14-17 % off. (iii) Bricks of 4 D cost about 3-5 % in the head at every spacing (the patch with one
ring, not the spacing). Proposed rule for the setup's warning: Delta <= min(L_a / 4, 1.5 h), and
refuse Delta >= 2 h (as now). Still to do: the yielding part (sliders), and a warning in the setup.
(iv) The tie needs a small node in every pile segment: small bricks longer than a segment are refused
(no small node inside the pile), so the small bricks along the pile stay as long as its shortest
segment. (A 3 m pile of 20 segments seemed to take the setup more than 15 minutes; that run had the
size-class edit's self-calling node_count, so it is not a measurement: to be timed again.)

The neighbour factor and the warnings in the setup (2026-11-27). `add_pile_springs(model, options)`:
for a pile node in yielding clay, every other pile of the same interface whose axis passes within
6 D at that depth multiplies the node's softening curve by `pile_neighbour_factor` (spacing, force,
cos^2 of the angle between the line to it and the slider's axis), per lateral axis, before the chain
is fitted; the neighbour table is computed once per soil (`pile_neighbour_table` at 2, 3, 4, 6 D and
2 to 10 c D, about 2 minutes in a release build) or given by `PileSetupOptions::neighbour_table`
(tests). Warnings in `PileOfInterface::warnings`: piles of different interfaces closer than 6 D (they
do not soften each other), and a node spacing above 1.5 times the soil bricks' size along the pile or
above a quarter of the active length D (E_pile / E_soil)^(2/7) (elastic sections only). Also fixed:
the setup looked soil materials up by tag in the shared table, where a section of the same tag
(sections have their own tag space) could have been taken for the soil. Tests:
`PileRun.NeighboursInLineSoftenEachOthersSliders` (two piles 3 D apart in x, a synthetic table: the
chains along x twice as compliant with both piles in one interface, those along y unchanged; two
interfaces: no factor and the warning), `PileRun.ANodeSpacingOutsideTheRuleIsWarned`. Not yet: a run
of a pile group with the real table against a fine yielding model (step 10); the warnings printed by
the run (they are returned; there is no caller in the run yet, since the reader has no interface:
step 9).

Step 11, first part: reuse (2026-11-27). The setup gathers each interface's bricks and builds their
search once (before: for every pile, over every brick of the model), and a pile whose patch problem is
a translated copy of an earlier pile's (the patch's bricks, their soil and held faces, the pile's nodes
and embedded segments, all relative to the pile's head, positions rounded to 1e-7 R; the patch bricks
in the same order) reuses that pile's two flexibilities (`PileOfInterface::table_reused`). A regular
group on a regular mesh is solved once per distinct position in the bricks. Test
(`PileRun.ATranslatedPileReusesThePatchProblem`, two piles 3 m apart in a 9 x 3 x 5 grid): the second
reuses the first's problem (the two springs bit for bit the same), and its table equals the table of
the same pile set up alone within 1.9e-15. The benchmark (`explicit_force_pile_springs`,
benchmarks/README.md; Vista gg, 40^3 column with 100 piles of 21 nodes): the setup 4.7 s (one patch
problem solved, 99 reused); the force evaluation 348 us without and 561 us with the piles on 144
threads (+61 %), +18 % on 16 threads, +3.8 % on one: little work that spreads badly (100 spring
elements, one thread each), a candidate for later.
The setup in parallel (2026-11-27): a first pass finds each pile's patch problem and its key, the
distinct problems are solved in threads (`PileSetupOptions::threads`; 0: the machine's, at most 16,
each holding a sparse factorization), and a second pass builds the springs; each problem is solved
alone and kept by its key, so the springs do not depend on the threads (`PileRun.TheParallelSetupGivesTheSameSprings`:
three distinct piles, one thread against three, bit for bit). A patch's search for its neighbouring
bricks built a map over every brick of the mesh at each call; each interface's brick adjacency is now
built once (`brick_adjacency`; the same patches). The benchmark's setup (100 piles, one distinct
problem): 4.7 s -> 1.5 s. Not yet: a saved setup file (with the reader).

One load cycle, step 10 (2026-11-27, `PileYield.DISABLED_OneLoadCycle`, release build, 45 s; log
`pile_cycle3_20261127.log`): the stiff pile in the clay block pushed to +100 kN, reversed to -100 kN and
back to 0 in steps of 12.5 kN; the method (nodes every 0.5 m, the sliders' Masing unloading) against
the reference (nodes every 0.25 m, the soil yielding; its Newton needs the load step cut in halves at
the first unloading, the soil's reversal corner, so both solvers now bisect a step that does not
converge): the head 2.055 / 2.117 mm at +100 kN, 0.338 / 0.398 mm back at 0, -2.055 / -2.108 mm at
-100 kN, -0.338 / -0.389 mm at the end; within 2.9 % of the peak over the whole cycle. The permanent
offset after unloading is about 15 % small: the chain's Masing unloading is a little stiffer than the
yielding soil's, a known limit of the chain (noted, not modelled).

Layers, step 10 (2026-11-27, `PileYield.DISABLED_TwoLayersOfClay`; log `pile_layers_20261127.log`): the
clay block with a soft upper layer (cohesion 15 kPa above z = 4, 30 kPa below, the same moduli; the host
soil block now takes a soil per brick), the stiff pile pushed to 100 kN, each pile node's chain from its
own layer's curve (as the setup does: a node on a layer face takes the lower brick's soil). Head /
moment over the fine model's: 25 kN 0.995 / 1.010 (0.42 mm), 50 kN 0.965 / 0.984, 75 kN 0.923 / 0.950,
100 kN 0.867 / 0.915 (2.97 mm). So within 3.5 % to half the load and 13 % stiff at the largest, where
the soft layer at the head is near its limit load: the known weakness near the limit (step 5), larger
here because 100 kN is a heavier load for 15 kPa clay than 150 kN is for 30 kPa.

Shaking, step 10, through the real solver (2026-11-27, `PileShake.DISABLED_TheSpringAgainstAFineModelUnderShaking`,
release build, 35 s; log `pile_shake2_20261127.log`): the 3 x 3 x 5 box of clay (sides and bottom fixed),
the pile at its centre, a one-sine base pulse of 0.25 s (2 m/s^2 elastic, 6 m/s^2 yielding), alphaM 1,
CentralDifference at 2e-5 s for 0.8 s, all through `run_model`. Three FemoraX models: the fine reference
(the box refined around the pile, small bricks of R / 2, the beams tied to the small nodes in the pile's
circle as weighted DOFs, the bricks inside the pile left out: 0.1-0.5 ms a step), the method (the box's
own bricks and the setup's spring, run_model setting the interface up) and the rigid tie (each pile node
embedded in its brick with its rotations). Peaks over the fine model's, the head (relative to the base) /
the largest bending moment (EI times each element's mean curvature):

| clay | the spring | the rigid tie |
|---|---|---|
| elastic (head 0.126 mm, moment 0.50 kN m) | 1.031 / 1.145 | 0.931 / 1.387 |
| yielding (0.408 mm, 1.44 kN m) | 0.954 / 1.042 | 0.879 / 1.562 |

So the spring removes most of the rigid tie's excess moment (39 % and 56 % to 14.5 % and 4 %). The head
histories differ by about 30 % of the peak for both coarse models: after the pulse the coarse and the
fine soil ring at different frequencies (the soil's own motion is the coarse mesh's, a known limit), so
peaks and moments are the measures. The small box's elastic 14.5 % in the moment was the box: in a
7 x 7 x 7 m box under a 0.5 s pulse (`PileShake.DISABLED_ABiggerBoxAndALongerPulse`, 2 minutes; log
`pile_shake_big_20261127.log`; the fine model 0.2-0.8 ms a step):

| clay | the spring | the rigid tie |
|---|---|---|
| elastic (head 0.659 mm, moment 1.77 kN m) | 1.033 / 0.998 | 1.016 / 2.717 |
| yielding (2.152 mm, 6.04 kN m) | 1.093 / 1.058 | 1.032 / 2.605 |

So under shaking the spring gives the pile's moments within 6 % where the rigid tie overstates them 2.6
to 2.7 times (the Python study: 2 to 6 times), and the head within 3 % (elastic) and 9 % (yielding).
A group under shaking (`PileShake.DISABLED_TwoPilesInLine`, log `pile_shake_group2_20261127.log`): two
piles 2 m (3.3 D) apart along the shaking in the same box, both in one interface; the first pile's head /
the largest moment of either, over the fine model's: elastic, the spring 1.070 / 1.095, the rigid tie
1.022 / 2.795; yielding, the spring 1.156 / 1.163 (without the neighbour factor 1.155 / 1.173), the rigid
tie 1.027 / 2.557. So in a group the spring still removes almost all of the rigid tie's excess, but is
soft by 7 to 16 %: more than for one pile, and the neighbour factor (fitted to piles pushed together one
way) hardly changes it under shaking. Each pile's table is measured with the other pile absent; the
elastic interaction through the coarse bricks between them is what the group adds (the Python study:
within 6 % for an irregular static group). Open: a group's tables measured together (one patch for
neighbouring piles, the table across them), to be compared on this case.
The same on coarse bricks of 0.5 m, smaller than the pile (`DISABLED_TwoPilesInLineOnSmallerBricks`,
`DISABLED_OnePileOnSmallerBricks`; logs `pile_shake_group_small_20261127.log`), head / moment over the
fine model's:

| case | the spring | the rigid tie |
|---|---|---|
| one pile, elastic | 1.052 / 1.085 | 0.861 / 1.048 |
| one pile, yielding | 1.072 / 1.092 | 0.839 / 0.910 |
| two piles, elastic | 1.082 / 1.139 | 0.840 / 0.868 |
| two piles, yielding | 1.115 / 1.168 | 0.825 / 0.804 |

Two findings. (i) With bricks smaller than the pile the spring is 8-9 % high in the moment for one pile
(on 1 m bricks: 0.2-6 %), and the rigid tie is about as good (5 % high to 9 % low): the method is for
bricks larger than the pile (its premise: the coarse bricks cannot resolve the pile), so the setup
should say so (done: a warning when the bricks around a pile are narrower than its diameter,
`PileRun.APileWiderThanItsBricksIsWarned`). (ii) The group adds
5-8 % on both brick sizes, so it is not the coarse soil between the piles: each pile's table measured
with the other pile absent misses part of their near-field interaction under shaking (statically the
same pair was within 1.4 % at a third of the load). The neighbour factor's setup with yielding soil took
130 s here (`pile_neighbour_table`, once per soil): to be cached in the saved setup file. Its single
section and pairs are now solved in threads (the same table: `PileSlice.DISABLED_TheNeighbourTableOfAClay`
gives the stored values; 29 s instead of about 2 minutes on a gg node).
Where the pair's extra error comes from (`PileShake.DISABLED_TwoPilesFarApart`, `DISABLED_OnePileOffCentre`;
logs `pile_shake_far_20261127.log`): in a 9 x 9 x 7 m box, head / moment over the fine model's:

| case | elastic | yielding |
|---|---|---|
| one pile at the centre (4.5 m from the fixed walls) | 1.080 / 1.020 | 1.089 / 1.071 |
| one pile 2.5 m from a wall | 1.075 / 1.061 | 1.050 / 1.199 |
| two piles 4 m (6.7 D) apart, each 2.5 m from a wall | 1.108 / 1.111 | 1.098 / 1.248 |

(the rigid tie: 3.1-3.8 times in the moment in every case). So the pair's excess does not fade with the
spacing: most of it is the position near a fixed wall, where the coarse soil moves differently from the
fine (and yields more, near the wall), and the second pile adds about 5 %. Measuring neighbours' tables
together would not remove the larger part. What would: finer coarse bricks near walls, or a wider box
(a model's real boundaries are far from its piles, or absorbing).

Distorted bricks under shaking (`PileShake.DISABLED_OnePileInDistortedBricks`: the 7 m box's interior
nodes moved by up to 0.12 m, the same pulse; the fine model refines the same distorted bricks), head /
moment over the fine model's: elastic, the spring 1.370 / 1.048, the rigid tie 1.293 / 1.504; yielding,
the spring 1.524 / 1.144, the rigid tie 1.384 / 1.685. The moments: the spring within 5 % (elastic) and
14 % (yielding), the rigid tie 50-69 % high. The heads (relative to the base) are 30-50 % high for both
coarse models alike: the soil's own motion in the distorted coarse bricks next to the pile, which the
fine model resolves (its head is 0.50 mm here against 0.66 mm in the straight box: the far field is
the same coarse distorted bricks in every model, the near field is not). Not the interface's error, but
a reminder that a coarse, distorted mesh around a pile moves differently from a fine one.

A pile group, step 10 (2026-11-27, `PileYield.DISABLED_TwoPilesInLine`, release build, a few minutes;
log `pile_group_20261127.log`): two piles 2 m (3.3 D) apart in x in a 5 x 3 x 5 block of the clay, both
pushed along x (in line) to 150 kN. The reference: both piles tied to the block refined (2,090 small
bricks; the host solvers now take several piles: a combined tie, one spring per pile). The method
without and with the neighbour factor (the real table, `pile_neighbour_table` at 2, 3, 4, 6 D), head over
the reference's (both piles alike: the layout is symmetric): 50 kN 1.000 / 1.014 (1.05 mm), 100 kN
0.952 / 0.982 (2.62 mm), 150 kN 0.875 / 0.938 (5.06 mm). So the neighbour factor halves the group's
error at the largest load (12.5 % to 6.2 % stiff) and costs 1.4 % (soft) at a third of it; what is left
at 150 kN is the single pile's own yielding error (about 6-8 % at that load).

`run_model` sets up a model's pile interfaces itself (2026-11-27): a model that still has interfaces
gets its springs and virtual nodes in a copy (`add_pile_springs`, which clears the interfaces it set
up, so a model set up by hand is not set up twice), the warnings and the setup's summary printed with
the run. Test: `PileRun.RunModelSetsUpTheInterfaces` (bit for bit the run of the model set up by
hand). What the reader will feed once schema 1.12 is approved.

**Against OpenSees' embedded beam interface (2026-11-27, asked by the user).** What Femora writes for
OpenSees, `EmbeddedBeamSolidInterface` -> `generateInterfacePoints -gPenalty -shape circle -nP 8 -nL 10
-penaltyParam 1e12` (OpenSees 955ceb0's `EmbeddedBeamInterfaceP`: points on the pile's surface tied to
the bricks around them by a penalty), on the shaking test's model (the 7 m box, the 0.5 s pulse), built
by `tests/reference/embedded_beam_interface/make_tcl.py` and run by the Vista OpenSees build with
Newmark, Newton and UmfPack (one core; NormDispIncr 1e-8 m elastic, 1e-7 m yielding: the penalty
leaves increments of 1e-10 m of rounding, and Newton missed 1e-8 m in yielding clay; no step needed
the retries the script has). Logs: `/work/08189/amnp95/femorax_logs/opensees_ebi_20261127/`. Peaks over
the fine FemoraX model's on the same bricks, head / largest moment:

| connection | 1 m bricks, elastic | 1 m bricks, yielding | 0.5 m bricks, elastic |
|---|---|---|---|
| FemoraX spring (explicit at 2e-5 s) | 1.033 / 0.998 | 1.093 / 1.058 | 1.052 / 1.085 |
| FemoraX spring (Newmark at 1e-3 s) | 1.033 / 0.996 | 1.093 / 1.060 | |
| OpenSees embedded beam interface | 1.108 / 0.807 | 1.020 / 0.733 | 1.063 / 1.421 (Newmark at 5e-3 s) |
| rigid tie (FemoraX embedded nodes) | 1.016 / 2.717 | 1.032 / 2.605 | 0.861 / 1.048 |

So on these meshes OpenSees' interface gives the pile's moments 19-27 % low on 1 m bricks and 42 %
high on 0.5 m bricks (its moment 1.43 -> 2.28 kN m between the two): strongly mesh dependent, where the
spring stays within 6 % on bricks larger than the pile. Not separated yet: the two programs' other
differences (OpenSees' beams have no rotary inertia; its stdBrick is OpenSees' own), which an OpenSees
run with a rigid tie would measure.
What OpenSees' element enforces (read in `EmbeddedBeamInterfaceP::setDomain`): not a gap at each surface
point but, per beam node and DOF, the integral over the pile's surface of (soil displacement - the
pile surface's), weighted by the beam's force-interpolation functions (the 8 x 10 points are its
integration points): a mortar tie, by a penalty (`-gLagrange`: the same integral by multipliers). The
same kind of tie in FemoraX, for testing only (`Kind::MortarTie` in `test_pile_shake.cpp`: each pile node's
six DOFs equal to its shadow's, the method's spring made infinitely stiff), in the 7 m box: head / moment
0.994 / 0.644 (elastic) and 1.012 / 0.609 (yielding). So a mortar tie to coarse bricks gives too little
bending (the pile is made to follow the coarse bricks' averaged motion, which has almost no curvature
within a brick), OpenSees' 0.81 / 0.73 lies on that side, and the strict tie at the axis (the embedded
nodes with their rotations, which jump from brick to brick) gives far too much (2.6-2.7 times). The
measured spring between the pile and the same average is what brings the moment to the fine model's
(0.998 / 1.058). Run times (1,200 steps of 1e-3 s): OpenSees 376 s (elastic) and
279 s (yielding) on one core; FemoraX with the spring and Newmark about 28 s each on one thread
(57 s for both, setups included) and about 10 s each on 16 threads; FemoraX explicit (60,000 steps of
2e-5 s) 4.9 s and 7.8 s on 32 threads. The penalty makes an explicit OpenSees run impractical (a stable
step far below the pile's). The 0.5 m OpenSees run: 15 minutes for 240 steps. On 0.25 m bricks (21,952 bricks, about
66,000 equations) OpenSees' UmfPack stops at the first step ("numeric analysis returns -1", its
out-of-memory code, with 200 GB of the node free: the 32-bit version's limit), so OpenSees cannot give
that mesh's answer with this solver.

**Step 9 done (2026-11-27, schema 1.12 approved by the user with the text below):** `/interfaces/piles/<index>`
(`schema/v0/README.md` 3.6.1), the reader (1.12; 1.0 to 1.11 still read; `read_interfaces`: the
invalid rules; another interface type unsupported), 11 fixtures, the writer's version; `run_model` sets
the interfaces up. Decided with the user: the first version is bonded; slip and gap later. The text as
proposed: Schema 1.12, a backward-compatible addition, as `schema/v0/README.md` would
gain it (a new section 3.6.1 after the constraints):

> ### 3.6.1 `/interfaces/piles/<index>` *(optional, 1.12)*
> One group per pile-soil interface (Femora's `EmbeddedBeamSolidInterface` written for FemoraX):
> FemoraX's measured spring between the piles' beam elements and the soil bricks around them
> (docs/design.md, "Embedded piles"). FemoraX finds the piles, measures each pile's spring and adds
> the springs and their virtual nodes itself; the file names the parts only.
>
> | name | kind | type | meaning |
> |---|---|---|---|
> | `radius` | attr | float64 > 0 | the piles' outer radius |
> | `elements` | dataset | int32 [M] | tags of the `dispBeamColumn` / `forceBeamColumn` elements of the interface's piles; each connected chain of them is one pile |
> | `bricks` | dataset, optional | int32 [B] | tags of the `stdBrick` / `SSPbrick` elements the piles may lie in; absent: every brick of the model |
> | `name` | attr, optional | string | for messages |
>
> Rules (invalid, exit 4): an element that is not a beam, or in two interfaces; a chain that branches
> or closes; a radius that is not positive; a brick tag that is not a brick. Unsupported (exit 3): a
> pile that is not straight; a pile with more than 64 nodes; a pile in no brick; soil around a pile
> other than ElasticIsotropic and PressureIndependMultiYield without friction; a patch that mixes
> stdBrick and SSPbrick. Advice (warnings, not errors): a pile node at the ground surface (a segment
> cut by the ground surface is left out of the soil); every pile of one interface softens its
> neighbours, so piles closer than 6 diameters belong in one interface; node spacing at most a
> quarter of the pile's active length and 1.5 times the brick size along it. Femora's OpenSees-only
> options (`penalty_param`, `n_peri`, `n_long`, `g_penalty`, `scale_start`, `scale_end`,
> `selection_margin`, `shape` other than circle) are not written for FemoraX.

With it: the reader (1.12; 1.0 to 1.11 still read), fixtures, `check_supported`, and the call of
`add_pile_springs` in `run_model` (and `femorax check`) with its warnings printed; the Tcl converter
cannot produce it (OpenSees' EmbeddedBeamInterfaceP is a different interface), so Femora's FemoraX
export writes it.

The two lateral directions at once (2026-11-27, `PileYield.DISABLED_APushAt45Degrees`; log
`pile_45deg_20261127.log`): the pile pushed at 45 degrees to the block's axes (and to its sliders' axes)
against the fine model; head along the load / largest moment over the reference's, along x and at 45
degrees: 50 kN 0.998 / 1.004 and 0.955 / 0.987; 100 kN 0.970 / 0.979 and 0.896 / 0.956; 150 kN 0.921 /
0.945 and 0.823 / 0.923. So the independent sliders are 4 to 10 % stiffer at 45 degrees than along an
axis: each sees its component of the force (F / sqrt 2) and yields later than the soil, which yields
under the resultant. **Built (approved by the user, 2026-11-27): the slider in the lateral plane.** Each
node's two sliders are one chain in the lateral plane (`SliderChain::update_plane`): each part's friction
block slides when the length of its force passes its threshold, along that force (circular thresholds);
along one axis it is the axis chain bit for bit. The spring's Newton couples a node's two sliders (C is
2 x 2 per node; the banded system's half band grows by one); the same storage (the x parts of slider 2 a,
the y parts of 2 a + 1); the setup fits one chain per node to the mean of the two axes' missing
flexibilities and curves (so the neighbour factor is the mean of the in-line and side-by-side ones).
The same study after it: at 45 degrees 1.002 / 1.005 (50 kN), 0.984 / 0.983 (100 kN), 0.948 / 0.952
(150 kN), along an axis unchanged: the 45-degree case is now as close as the axis-aligned one. Tests:
`PileSpring.ThePlaneChainYieldsUnderTheResultant` (along an axis the axis chain bit for bit; at 45 degrees
the parts below the force's length move; the compliance is the stretch's derivative and symmetric); the
path test's loop closes within 1e-4 (exactly only for loads of a fixed direction).

A longer pile far from the walls under shaking (2026-11-27, `PileShake.DISABLED_ALongerPileFarFromTheWalls`,
release build, 4 minutes on 64 threads; log `pile_shake_long_20261127.log`): a 6 m pile (10 D, 12 segments
of 0.5 m; longer than its active length of about 4.3 m) at the centre of an 11 x 11 x 10 m box (5.5 m from
each wall, 4 m below the tip), the 0.5 s pulse (near the layer's first mode, about 1.9 Hz: the head moves
2.0 mm elastic and 8.7 mm yielding, three to four times as much as in the 7 m box). Peaks over the fine
model's, head / largest moment / the ground 2.5 m from the pile (3 m from the walls):

| clay | the spring | the rigid tie | the mortar tie |
|---|---|---|---|
| elastic (2.03 mm, 10.9 kN m, ground 1.56 mm) | 1.069 / 1.070 / 1.040 | 1.036 / 1.385 / 1.012 | 1.037 / 0.622 / - |
| yielding (8.75 mm, 51.6 kN m, ground 6.81 mm) | 1.104 / 1.129 / 1.063 | 1.034 / 0.929 / 1.006 | 1.045 / 0.562 / - |

A different picture from the short pile. For a long, flexible pile in a resonating layer the moments
come mostly from the soil's own motion along the pile (kinematic interaction), and the rigid tie is
much closer than for the short pile (1.39 and 0.93 in the moment, against 2.6-2.7), in yielding clay
closer than the spring. The spring is 7 to 13 % high, and the soil around it moves 4 to 6 % more than
the fine model's 2.5 m away, where the rigid tie's soil agrees within 1 %: through the spring the pile
holds the soil around it back less than the real pile does. Not explained yet; to look at (handoff):
whether the table, measured with loads on the pile alone, misses the pile's restraint of a soil that
moves by itself (the spring's mean over the surface against the soil's motion between the shadows),
and the same case with the pile's head mass (inertial loading).
Away from the resonance (`DISABLED_ALongerPileAwayFromResonance`, a 0.25 s pulse; the head moves 3.6 and
17.6 mm): the spring 1.089 / 1.132 / 1.053 elastic and 1.115 / 1.150 / 1.056 yielding, the rigid tie
1.040 / 1.241 / 1.014 and 1.057 / 0.755 / 1.019, the mortar tie 0.636 and 0.481 in the moment. So the
excess is not the resonance's: for this long pile the spring model's soil moves about 5 % more than the
fine model's at every frequency tried. Candidates to test first: the soil mass left in the coarse bricks
where the pile stands (the fine model has the pile instead; with a 6 m pile 3.4 t against the pile's
4.2 t, and through the spring this soil moves apart from the pile), and the table's band along a pile
longer than its patch's depth.
The first candidate measured (`DISABLED_ALongerPileWithItsNetDensity`: the coarse models' pile with the
density rho_pile - rho_soil, so every model has the same mass; the 0.5 s pulse): the spring 1.044 / 1.033 /
1.030 elastic and 1.075 / 1.103 / 1.048 yielding (before 1.069 / 1.070 / 1.040 and 1.104 / 1.129 / 1.063),
the rigid tie 1.057 / 1.420 / 1.025 and 1.086 / 0.979 / 1.036. So the soil mass the coarse bricks keep
where the pile stands is about a third to a half of the spring's excess on this pile; the rest, and the
coarse models' ground 3 to 5 % above the fine model's, are still open. A possible option for the setup
(to be proposed to the user, not built): take the soil's mass in the pile's volume off the pile's
density (or off the bricks' lumped masses), as a fine model does.
Very long piles (2026-11-27, `PileShake.DISABLED_A20mPile`, `DISABLED_A30mPile`: 20 m in an 11 x 11 x 25 m
box, 30 m in an 11 x 11 x 35 m box, 41 and 61 pile nodes (the class 64), the 0.5 s pulse, 1.5 s; about
8 minutes each on 64 threads; logs `pile_shake_20m_20261127.log`, `pile_shake_30m_...`). Head / largest
moment / the ground 2.5 m away over the fine model's:

| pile | clay | the spring | the rigid tie | the mortar tie (moment) |
|---|---|---|---|---|
| 6 m | elastic | 1.069 / 1.070 / 1.040 | 1.036 / 1.385 / 1.012 | 0.622 |
| 20 m | elastic | 1.067 / 1.129 / 1.039 | 1.011 / 1.329 / 1.003 | 0.909 |
| 30 m | elastic | 1.067 / 1.108 / 1.039 | 1.011 / 1.035 / 1.003 | 0.708 |
| 6 m | yielding | 1.104 / 1.129 / 1.063 | 1.034 / 0.929 / 1.006 | 0.562 |
| 20 m | yielding | 1.097 / 1.113 / 1.058 | 1.015 / 0.863 / 0.995 | 0.595 |
| 30 m | yielding | 1.097 / 1.111 / 1.058 | 1.014 / 0.868 / 0.995 | 0.596 |

The head and the ground are the same for the 20 m and 30 m piles to four digits (and close to the 6 m
pile's): under this pulse they peak in the upper soil before the deeper soil matters, and below its
active length (about 4.3 m) a pile follows the soil. So the spring's excess does not grow with the
pile's length: 7 % in the head and 11-13 % in the moment, with the spring model's soil 4-6 % above the
fine model's, as for the 6 m pile. The rigid tie's moment depends on where the largest moment is (1.33
to 1.04 elastic, 0.86-0.93 yielding).
**The connections along the pile (2026-11-27, asked by the user: the profiles of displacement, moment
and shear with depth, not only the peaks; `tests/unit/test_pile_profiles.cpp`, release build; logs,
CSV profiles and plots in `/work/08189/amnp95/femorax_logs/pile_profiles_20261127/`).** Every way of
joining the same Euler-Bernoulli pile (0.6 m, 7.2 m long, free tip; E_pile / E_soil 1000 and 100) to the
same coarse bricks of a 7.2 x 7.2 x 9.6 m elastic box, static head loads (sideways and axial), against
the fine model (the box refined to R / 2 bricks near the pile, pile nodes every D / 4): FemoraX's spring;
the shadow tie (the spring infinitely stiff); OpenSees' mortar tie, exactly (each pile DOF's surface
integral of the gap, weighted by its own surface shape, zero: EmbeddedBeamInterfaceL / P's limit);
the rigid tie of embedded nodes; and Turello's interaction surface, every surface point tied by springs
k per area (k R / G = 1 and 10: an interface material; 1e4: the bond enforced point by point; 8 x 10 and
16 x 20 points per segment). Bricks of h / D = 0.5, 1, 2, 4, straight and distorted, stdBrick and
SSPbrick, two pile positions, node spacings D / 2 and D. Head / largest moment over the fine model's, the
worst over the cases (lateral load):

| connection | h / D 1 | h / D 2 | h / D 4 | shear profile |
|---|---|---|---|---|
| FemoraX spring | 0.97-1.03 / 1.00-1.08 | 0.97-1.02 / 0.99-1.06 | 0.91-1.05 / 0.95-1.06 | smooth (variation 1.0) |
| shadow tie | 0.55-0.82 / 0.59-1.35 | 0.35-0.53 / 0.63-1.13 | 0.11-0.17 / 0.26-0.53 | zig-zag (variation up to 86) |
| OpenSees mortar, exact | 0.63-0.83 / 0.57-1.17 | 0.47-0.64 / 0.69-1.28 | 0.14-0.21 / 0.25-0.73 | zig-zag with two nodes a brick (up to 24) |
| rigid tie | 0.69-1.20 / 0.78-1.77 | 0.46-0.72 / 0.79-1.60 | 0.12-0.18 / 0.29-0.71 | zig-zag (up to 99) |
| points, k R / G = 1 | 1.37-1.57 / 1.17-1.39 | 1.33-1.45 / 1.15-1.37 | 0.97-1.12 / 1.07-1.34 | smooth |
| points, k R / G = 10 | 0.75-0.88 / 0.70-0.95 | 0.64-0.75 / 0.55-0.81 | 0.29-0.37 / 0.54-0.61 | smooth |
| points, k R / G = 1e4 | 0.37-0.63 / 0.15-0.70 | 0.18-0.39 / 0.06-0.31 | 0.09-0.15 / 0.02-0.10 | locked |

What it shows. (i) The zig-zag the user saw comes from tying a pile exactly to bricks that cannot follow it:
with two pile nodes or more in a brick the pile's forces alternate from node to node (the shadow tie, the
mortar tie and the rigid tie alike); more surface points change nothing (8 x 10 against 16 x 20). (ii) The
point-by-point bond locks (head 0.1-0.6): more constraints than the bricks have motions; a 100-fold stiffer
spring cuts the gap at the points only 10-fold. (iii) An interface material in series fits one mesh only:
k R / G = 1 is right on bricks of 4 D and 35-57 % too soft on bricks of 1-2 D; k R / G = 10 is too stiff on
all. The flexibility the connection must add depends on the mesh, which is what the spring measures.
(iv) The spring follows the fine model's profiles within 3 % (moments 8 %) on bricks of 1-2 D, straight or
distorted, stdBrick or SSPbrick; axially within 4 %; on bricks of 0.5 D within 6 % (warned).
Found and fixed on the way (both in the setup; straight meshes keep their bits):
- *The tip section on distorted bricks.* The cut through the tip follows the bricks' shape, so its small
  nodes lie a little beyond the tip and the tie left them out: the tip turned almost freely (rocking
  flexibility 0.84 against 1e-3; head 5-7 times too soft once the table was accepted). Nodes within a
  quarter of a small brick beyond the head or the tip now belong to that end's section (`pile_tied_nodes`,
  `end_tolerance`).
- *A missing flexibility that is not positive in every motion.* On distorted bricks with two pile nodes a
  brick the coarse bricks are as soft as the fine soil in 1 to 3 of 150 motions (-1e-4 of the largest
  value), and the setup refused the pile. The motions below kPileFlexibilityFloor (0.3) times the fine
  soil's smallest flexibility are now raised to it, with a band of at least 4 nodes (`PileSpringTable::
  floored`; the setup warns). Measured on the distorted cases (stdBrick and SSPbrick, both positions):
  the floor 0.3 keeps the head within 0.99-1.03, the moments within 1.00-1.08 and the shear smooth
  (variation 0.93-1.04); 0.1 left some wiggle (up to 1.43); 1.0 also raised legitimate small values
  (one SSPbrick case 10 % soft); 0.01 (nearly a tie) needed the whole table, since the band's Cholesky
  factor carries stiff motions far along the pile.
**The run-time band (approved by the user, 2026-11-27).** A band of 2 pile nodes was too short when several
pile nodes share a brick: bricks of 4 D with nodes every D / 2 gave the settlement 0.87 (band 2), 0.92 (3),
0.94 (4), 0.96 (6), 0.97 (8), 0.98 (whole table); with nodes every D 0.94 (2) to 0.97 (4) and 0.98 (whole).
The band only needs to reach about one brick. Now each pile has its own band (`PileSpring::Params::band`,
kPileBand = 2 to kPileMaxBand = 8; storage for 8, the loops over the pile's own band, so a pile with
band 2 keeps its bits): the setup takes ceil(brick size along the pile / node spacing), at least 4 when
motions were floored. The setup's rule on the sweep: within 3 % in the head and 1 % in the moments on bricks
of 1-2 D; on bricks of 4 D 0.95-0.98 (pile off the brick's centre) and 0.91-0.94 (the pile at the centre of
a 2.4 m brick, the box only 3 bricks across: the patch is the whole box, so what remains is the coarse soil
far from the pile, not the connection; larger far-field bricks in the patch cost little: growth 0.5 to
0.25, 0.965 to 0.971). Memory: the class 64's parameters grow from about 80 to 216 KB a pile (the factor L 55 -> 166 KB, S 11 -> 36 KB).

**The soil mass in the pile's volume (approved by the user, 2026-11-27).** The coarse bricks hold soil where
the pile stands, so a pile's model carried that soil's mass as well as the pile's. The setup now takes it
off (`PileSetupOptions::remove_soil_mass`, on by default): each brick the pile passes through takes the
density rho (1 - V_pile / V_brick) (V_pile from the surface points of the embedded segments, w R / 2 a
point), through a copy of its material in a group of its own right after the brick's group; the
material-stage steps name the copies too; a brick more than 90 % filled keeps 10 % (warned). Only the mass:
a brick's body force is per volume and stays. The pile keeps its own mass, so its stable step does not
change (taking the mass off the pile instead would have cut it by up to 2.5 times). The run summary names
the mass taken off. Test: `PileRun.TheSoilMassInThePilesVolumeIsTakenOff` (rho pi R^2 L off, within the
1e-6 rounding of the filled fractions; tags kept; the stage step names the copies). Under shaking
(`PileShake`, elastic clay; head / moment over the fine model's): the 6 m pile 1.069 / 1.070 -> 1.051 /
1.037; the 3 m pile in the 7 m box 1.033 / 0.998 -> 1.009 / 0.946.

**The physics under the slices, against a closed form (2026-11-27, asked by the user).** A rigid disc of
radius R pushed sideways in an elastic ring held at Ro, plane strain, has the stiffness per length
k = 8 pi G (1 - nu) / [(3 - 4 nu) ln(Ro / R) - (Ro^2 - R^2) / ((3 - 4 nu) (Ro^2 + R^2))] (Baguelin, Frank
& Said 1977; derived again here from Navier's equations for the mode u_r = f(r) cos t, u_t = g(r) sin t).
FemoraX's slab solver (the one the sliders' curves come from) on a polar mesh refined twice:
`PileSlice.ADiscInARingHasTheClosedFormStiffness`, Ro = 10 R: nu 0.3 1.028 / 1.007 / 1.002 of the closed
form, nu 0.45 1.083 / 1.021 / 1.005 (trilinear bricks slightly stiff near incompressibility). So the soil
mechanics the spring is measured with converges to exact elasticity.

**Profiles under shaking and with yielding soil (2026-11-27).** The shaking test now records the envelopes
along the pile (each node's largest displacement, each element's largest moment over the run; CSV with
FEMORAX_PILE_PROFILES). Largest difference over the fine model's largest value, displacement / moment:

| case | the spring | the rigid tie | the mortar tie |
|---|---|---|---|
| 3 m pile, 7 m box, elastic | 0.008 / 0.079 | 0.049 / 2.50 | 0.012 / 0.36 |
| 3 m pile, yielding | 0.044 / 0.030 | 0.040 / 2.39 | 0.023 / 0.39 |
| 6 m pile, 11 m box, elastic | 0.048 / 0.054 | 0.034 / 1.31 | 0.035 / 0.38 |
| 6 m pile, yielding | 0.078 / 0.107 | 0.033 / 0.90 | 0.047 / 0.45 |
| 20 m pile, elastic | 0.046 / 0.110 | 0.015 / 0.86 | 0.029 / 0.39 |
| 20 m pile, yielding | 0.073 / 0.094 | 0.020 / 0.70 | 0.039 / 0.43 |

The spring follows the shapes (the rigid tie zig-zags, the mortar tie is a staircase, one value a brick);
on the long piles its whole displacement profile, the tip included, is 4-8 % above the fine model's, as is
the soil 2.5 m away (3-5 %), while the rigid tie's soil agrees within 1 %. Static, yielding clay
(`PileYield.DISABLED_TheSlidersAgainstAFineYieldingModel` at 150 kN): the spring with sliders within 6.3 %
in displacement and 6.2 % in moment along the pile (without sliders 41 % and 21 %).
Two hypotheses for the long piles' remaining excess, tested: the soil mass in the pile's volume (a third
to a half of it, now taken off) and the inclusion effect (the pile's rigid cross-section stiffening the
soil around it, which the spring does not give): the bricks around the pile stiffened by (1 + f) / (1 - f)
or 1 + 2 f (f = 0.28) barely changed the soil's motion (1.030 -> 1.027) and made the moments worse (1.037
-> 1.09-1.11): rejected (`FEMORAX_PILE_INCLUSION` in test_pile_shake.cpp, kept as the record). Also
rejected (the same case, elastic): a band of 8 (`PileSetupOptions::band`, test only; 1.051 / 1.035, as with
2) and two rings in the patch (`PileSetupOptions::rings`; 1.051 / 1.033). With a pile as soft as the soil
(`FEMORAX_PILE_EP_FACTOR` 1e-3) the spring model's ground 2.5 m away is still 1.028 of the fine model's
(the rigid tie's 1.010), as with the real pile: the remaining excess is not the pile's restraint of the
soil but the spring model's soil itself (where the spring's forces land through the shadows' dual
weights, which have negative lobes, or the soil-mass correction, worth about 1 %). The shadows with plain
hat weights instead of the dual ones (`PileSetupOptions::dual_shadows`, test only): head 1.054, moment
0.993, the ground 1.030: not the weights either. To find next. The 20 m pile in yielding clay with the soil
mass taken off: 1.075 / 1.089 (before 1.097 / 1.113).
**Yielding near the pile's ends (2026-11-27).** The slices are plane strain at every depth. A first test of
the end effects (`FEMORAX_PILE_HEAD_DEPTH` in `PileYield.DISABLED_TheSlidersAgainstAFineYieldingModel`):
with the head at the ground surface the spring with sliders is 6 % stiff at 150 kN (head 0.937); with the
head 1 m below the surface it is 14 % soft (1.142; the profiles: displacement 0.142, moment 0.056). So the
slices are not simply too strong near the surface (Matlock's wedge): near either end the 3D mechanism
differs from a flat slice (the wedge at the ground, the soil above a buried head), in opposite directions.
A measured correction needs 3D slices at the ends (a free top; a head under soil); not built.

**The shaking references were biased: every shaking comparison repeated with Newmark references
(2026-11-27, gg node; logs `/work/08189/amnp95/femorax_logs/pile_long_puzzle_20261127/` and
`pile_shake_implicit_20261127/`).** The puzzle of the long piles (the spring model's ground 3 % above the
fine model's) taken apart in `PileShake` (new test-only switches: `FEMORAX_PILE_UNCONNECTED`,
`_RHO_FACTOR`, `_KEEP_SOIL_MASS`, `_FINE_TIE`, `_PULSE`, `_SECONDS`, `_STATIC`, `_LINE`, `_IMPLICIT`, `_DT`):
- Without a pile the coarse and the fine mesh agree at the ground point within 0.4 % (static and
  dynamic): not the coarse soil.
- A static solve (a horizontal body force on the soil) with the same loads in both models (the fine model's
  soil inside the pile kept and fully tied, as the coarse bricks fill the pile's volume): the pile changes
  the ground 0.5 m and 2.5 m from its axis by +1.68 % and -0.06 % in the fine model and by +2.01 % and
  +0.06 % in the spring's: the spring passes the pile's restraint on to the soil (the static runs that
  looked otherwise had less load in the fine model's pile).
- What remained was the fine reference itself. Its pile is tied to the small nodes inside its circle as
  weighted DOFs, and an explicit stage lumps such rows with the dominant lumping
  `m |w_i| sum_j |w_j|` ("Exact constraints", step 4; the Hermite rows' weights sum to more than one in
  magnitude, and their rotation terms give rotary inertia), so the fine model's pile carried more inertia
  and more alphaM damping than the soil it replaces. With Newmark (the exact `T^T M T`) the fine model's
  6 m pile head moves 5 % more (quasi-static: 1.427 -> 1.498 mm) and the spring model, which has no
  weighted rows with mass (the shadows are massless), gives the same result with either scheme (1.498 mm
  both); without a pile the two schemes agree (1.146 mm both). Newmark at 1e-3 s and 5e-4 s agree to
  four digits.

So every shaking ratio above that used an explicit fine reference is superseded. With Newmark references
(head / largest moment over the fine model's; in brackets the envelope errors along the pile,
displacement / moment, over the fine model's largest value):

| case | elastic: spring | elastic: rigid tie | yielding: spring | yielding: rigid tie |
|---|---|---|---|---|
| 3 m pile, 3 x 3 x 5 m box | 0.970 / 0.971 (0.094 / 0.140) | 0.921 / 1.539 | 0.902 / 0.929 (0.103 / 0.182) | 0.864 / 1.569 |
| 3 m pile, 7 m box | 0.965 / 0.885 (0.035 / 0.124) | 1.007 / 2.749 | 0.987 / 0.918 (0.014 / 0.082) | 1.026 / 2.656 |
| the same, distorted bricks | 0.962 / 1.016 (0.050 / 0.180) | 0.950 / 1.445 | 0.982 / 1.065 (0.057 / 0.179) | 0.961 / 1.412 |
| 3 m pile, 9 m box, centre | 1.008 / 0.890 (0.008 / 0.110) | 1.045 / 3.635 | 0.986 / 0.935 (0.015 / 0.065) | 1.021 / 3.580 |
| 3 m pile, 9 m box, 2.5 m from a wall | 1.011 / 0.880 (0.011 / 0.131) | 1.019 / 3.743 | 0.949 / 0.981 (0.051 / 0.039) | 0.962 / 3.074 |
| two 3 m piles 2 m apart, 7 m box | 0.964 / 0.888 (0.037 / 0.145) | 1.002 / 2.824 | 0.983 / 0.901 (0.017 / 0.117) | 1.007 / 2.612 |
| two 3 m piles 4 m apart, 9 m box | 1.026 / 0.884 (0.026 / 0.130) | 1.036 / 3.684 | 0.955 / 0.973 (0.045 / 0.049) | 0.962 / 2.954 |
| 3 m pile on 0.5 m bricks, 7 m box | 0.985 / 0.979 (0.014 / 0.024) | 1.040 / 1.537 | 0.990 / 0.984 (0.010 / 0.018) | 1.046 / 1.569 |
| two 3 m piles on 0.5 m bricks | 0.999 / 0.987 (0.001 / 0.015) | 1.065 / 1.571 | | |
| 6 m pile, 11 m box, 0.5 s pulse | 0.997 / 0.962 (0.007 / 0.049) | 1.031 / 1.390 | 0.982 / 0.991 (0.018 / 0.016) | 1.030 / 0.930 |
| 6 m pile, 0.25 s pulse | 0.997 / 1.026 (0.003 / 0.034) | 1.036 / 1.231 | 0.964 / 1.052 (0.036 / 0.064) | 1.044 / 0.713 |
| 20 m pile | 0.998 / 1.034 (0.007 / 0.054) | 1.004 / 1.334 | 0.984 / 0.986 (0.016 / 0.027) | 1.003 / 0.849 |
| 30 m pile | 0.998 / 1.086 (0.007 / 0.086) | 1.004 / 1.063 | 0.984 / 0.986 (0.016 / 0.022) | 1.002 / 0.857 |

The ground 2.5 m from the long piles: the spring's model 1.000-1.005 of the fine model's (the coarse
mesh's own 1.008). Two earlier conclusions change: (i) the long piles have no excess (the soil mass in the
pile's volume, taken off since 2026-11-27, still helps the short pile's moment: kept, 0.934 instead of
0.885 in the 7 m box, but the shortfall below is not inertial); (ii) on bricks smaller than the pile the
spring is within 2.4 % in every envelope, so the setup's warning for bricks narrower than the pile rests on
the biased reference (to be decided with the user).
**Open: the short pile's moment on bricks a third of its length** (resolved 2026-11-27 by the truth references below: the staircase reference was 10 % high in the moment; against a round pile the spring is within 3 %). A 3 m pile (L / D = 5) on 1 m
bricks gets 9-12 % less moment than the fine model in elastic clay (2-8 % in yielding clay), the same
shape along the pile. It is static, not inertial (a 4 s pulse: 0.880), and no setup option moves it (a band
of 8 nodes 0.887, two rings 0.884, hat shadows 0.769); on 0.5 m bricks it is gone (0.979). The head-load
suites (static, loads on the pile) are within 3 %: the shortfall is in the loading by the soil's own
motion (kinematic interaction), which the table, measured with loads on the pile, does not check.
Two static checks (a body force on the soil, the pile unloaded; `FEMORAX_PILE_STATIC`, logs
`/work/08189/amnp95/femorax_logs/pile_short_20261127/`): the spring's largest moment is 0.935 of the fine
model's with the pile's volume empty (0.832 with the soil in it kept and tied, which puts that soil's load
on the pile), so the shortfall is static. With a pile of almost no stiffness (`FEMORAX_PILE_EP_FACTOR` 1e-4:
each model's pile follows the soil's input motion) the input rotations differ in shape along the pile
between the fine tie and the shadows (the fine sections' tilt grows with depth, the shadows' falls), on
1 m and on 0.5 m bricks alike, while the real pile's moment is right on 0.5 m bricks: the input motion alone
does not explain it. Not solved; the next idea is a table measured with the soil moving (an imposed strain on
the patch's boundary) beside the one measured with loads on the pile.
**Decided with the user (2026-11-27):** the exact patch correction (the pile joined to every coarse node of
its patch through the fine patch condensed onto them, statically exact but 1-15 MB a pile and not positive)
is dropped; the short pile's shortfall stays a known limit. The pile-end correction in yielding soil (3D
slices at a head at the ground and at a buried head) is on hold: not every pile has its head at the
ground surface.

**Sand around a pile (2026-11-27, asked by the user: the sliders for any soil that does not degrade, not
clay alone; logs `/work/08189/amnp95/femorax_logs/pile_sand_20261127/`).** The elastic table needs only the
soil's moduli; the sliders need the soil's yielding curve, which for a pressure-dependent soil depends on
the depth. So the slice is run with the model's own material at the vertical effective stress of each pile
node's depth (`pile_slab_push` / `pile_slab_load` with an `io::NDMaterial` and `sigma_v`, PressureDependMultiYield
so far): the slab is first given a uniform strain across it in the material's elastic stage
(sigma_v = (K + 4 G / 3) strain, the lateral stresses K0 sigma_v), switched to the plastic stage, then pushed.
Its Newton test is looser than clay's (2e-3 of the push's own first imbalance, 60 iterations): behind the
pile the sand goes towards no confinement and Newton stalls near 1e-3 there; and shallow sand reaches its
limit within the steps, where the curve stops (beyond its last force the slider keeps its last softening).
The setup (`PileSetupOptions::pressure_dependent_elastic`, a test option for now) takes the moduli of each
brick at its geostatic confinement for the table and, for a node in PressureDependMultiYield bricks, a curve
at sigma_v = (the brick's vertical body force) x (the node's depth, at least a quarter of its tributary
length), one per soil and depth; the chain's force scale is the curve's last force over 15 (cohesion x
diameter for clay); no neighbour factor for sand yet. `PileSlice.DISABLED_ASandSliceAtTwoDepths` (OpenSees'
medium dense sand at 19 and 57 kPa, 21 s): the small-strain stiffness 1.66e5 and 2.83e5 kN/m per m (about
5.5 G at the confinement, sqrt(3) apart as the material's d = 0.5 says), the secant at 0.4 % of the diameter
0.39-0.40 of it, the coarse slice too stiff (softening 2.5-4.0 at the curve's end). Clay's slices keep their
numbers to the last digit.
Shaking in sand (`PileShake.DISABLED_SandAround3mPile`: the 7 m box of OpenSees' medium dense sand,
drained, its own weight, an elastic gravity stage, the switch to plastic, the clock set to 0, a 0.3 g pulse of
0.5 s, 0.8 s; Newmark references with Femora's retries and substeps). The elastic spring (moduli at each
brick's confinement, no sliders) against the fine sand model: head 0.986, largest moment 0.957, along the pile
0.039 / 0.131 (displacement / moment over the fine model's largest); the rigid tie 0.950 / 3.64; the mortar tie
0.960 / 0.70; the ground 1 m from the walls 1.08. The fine sand model is hard to solve (52 Newton iterations
a step on average, 780 of 800 steps cut into substeps: the bonded section pulls the sand behind it towards
no confinement). The run with the sand sliders was stopped: their setup measures one sand slice per pile
node depth in turn, and shallow slices are slow (more than 50 minutes for seven depths). Next: the depths in
parallel and fewer of them (interpolated), then that run, then stronger shaking and longer piles.

**Femora's laterally loaded pile, and the section tie (2026-11-27, asked by the user: Femora's examples;
logs `/work/08189/amnp95/femorax_logs/femora_lateral_pile/`).** Femora's example (`laterally_loaded_pile.py`:
a 1 m pile, 11 m long, 1 m above the ground, E_pile / E_soil = 50, in elastic soil whose bricks are graded
to 0.4 x 0.4 x 0.3 m around the pile; 1 MN at the head, static) exported by Femora, converted by
`tcl_to_femorax.py` (`generateInterfacePoints` read as `/interfaces/piles`; `--pile-interface rigid` for the
rigid tie) and run by FemoraX, against OpenSees 955ceb0's run of Femora's own Tcl (its embedded beam
interface) and a judge: the same model with the pile's cross-sections tied to the soil nodes inside its
circle as the fine references are (`PileFemora.DISABLED_TheModelsPileWithItsSectionTied`, a test reading the
model file: on the model's own mesh and on the mesh refined to 0.24 m around the pile). Head / ground /
largest moment: the judge refined 8.05 mm / 3.89 mm / 940 kN m, on the model's own mesh 7.87 / 3.79 / 911
(within 2-3 %: converged); OpenSees 7.38 / 3.54 / 1,021 (0.92 / 1.09); the rigid tie 13.6 / 7.3 / 1,342; the
spring 62 / 45 / 2,175 with zig-zag profiles, and 12,400 GMRES iterations per load step (the section tie:
4.5). The spring is wrong there by construction: with bricks of 0.4 D the mesh resolves the pile, the coarse
model's soil inside the pile's volume is soft soil, and a spring in series can only add flexibility (the
setup warned: bricks narrower than the pile, 18 floored motions). Femora's pile examples are all built
that way (bricks of 0.24-0.67 m around piles of 1 m). **The section tie** (`PileSetupOptions::
section_tie_when_resolved`, off by default until decided with the user): a pile whose bricks are narrower
than its diameter gets no spring; the soil nodes of the bricks within R + a quarter brick of its axis (every
segment, the one the ground cuts included) follow its cross-sections as an Euler-Bernoulli beam's
(`pile_tie` on the model's own mesh; weighted DOFs of the pile's nodes), the bricks inside it are left out
(by tag, after the soil mass of the other piles is taken off). On Femora's example it gives the judge's
own-mesh numbers exactly. Where it takes over (`section_tie_below`, 0.5 of the diameter): on the shaking
test's 0.5 m bricks around a 0.6 m pile (0.83 D, Newmark reference) the section tie gives head / moment
0.982 / 1.183 (elastic) and 0.981 / 1.185 (yielding) where the spring gives 0.985 / 0.979 and 0.990 / 0.984;
on Femora's 0.4 D the section tie is within 3 % and the spring is useless. Test:
`PileRun.ASectionTieWhenTheMeshResolvesThePile`.
**Bricks that change along the pile (asked by the user, 2026-11-27).** The choice is made segment by
segment (a segment's width: the narrowest brick its surface points lie in, across the pile). A funnel mesh
(`PileFemora.DISABLED_AFunnelMeshAlongThePile`; logs `/work/08189/amnp95/femorax_logs/pile_funnel_20261127/`):
the bricks around the pile's column 0.12 m (0.2 D) at the ground widening to 1.2 m (2 D) at 8 m depth, a
0.6 m pile 6 m long, 100 kN at its head, against the judge (the pile's sections tied to the mesh refined to
0.02 m near it; 108,000 bricks). Head / largest moment, and the largest difference along the pile over the
judge's largest (displacement / moment): the spring alone 0.950 / 1.018 (0.050 / 0.030); the section tie
on the top two segments and the spring below 0.836 / 0.834 (0.164 / 0.180), also with the tie in the spring's
coarse patch problem (`pile_coarse_flexibility`'s `tie`: the coarse model then has the tie's sections too);
the section tie all along on the model's own mesh 0.945 / 0.551. So a pile only partly in narrow bricks takes
the spring (the default; `section_tie_partial` keeps the mixed form as an experiment); the section tie is
for a pile wholly in narrow bricks. Two more findings: on Femora's mesh the spring is wrong whatever its
patch (refined to half the model's own bricks instead of R / 2: head 54 mm against 62 mm, the judge 8 mm; the
coarse bricks there are softer than the fine soil in 18 motions, which a spring in series cannot stiffen),
and that refinement made the patch problems very large on fine meshes, so it was left out. The mixed form's
shortfall is to be understood (the tie's staircase on bricks of 0.2-0.3 D at the top is the first
suspect). To keep in mind: in
explicit stages the tied nodes' masses are lumped with the dominant lumping, which gives the pile extra
inertia (the bias of the explicit fine references above); exact in implicit stages.

**The truth references with a round pile (2026-11-27, asked by the user; `PileShake.DISABLED_TheTruthReferences`,
logs `/work/08189/amnp95/femorax_logs/pile_truth_20261127/`).** Every shaking reference above was the staircase
fine model (the pile tied to the small nodes of a refined grid inside its circle, a staircase of about a quarter
small brick, with the tie rule that was 8 % stiff against the static solid pile). The references agreed with the
user beforehand are now built: the box meshed to fit the pile's circle (a square core, rings to the circle, graded
rings out to the box; 16 and 24 elements around, layers of 0.125 and 0.0625 m along the pile), used two ways:
the pile made of bricks (its modulus and density scaled so the meshed polygon has the round section's EI and mass;
its sections read by virtual 6-DOF nodes, the area-weighted mean and least-squares rotation of each section), and
the beam in a round hole (the soil outside the circle only, the beam's cross-sections carrying the nodes on the
circle and the soil on the tip's plane). The 3 m pile at the centre of the 7 m box, the 0.5 s pulse, Newmark at
1e-3 s; ratios over the finer solid pile, head / largest moment (in brackets the envelopes along the pile,
displacement / moment, over the truth's largest value):

| model | elastic clay | yielding clay |
|---|---|---|
| solid pile, coarser mesh | 0.992 / 0.997 (0.007 / 0.039) | 0.998 / 0.973 (0.002 / 0.027) |
| beam in a round hole, coarser / finer mesh | 0.992 / 1.011, 1.000 / 0.995 | 0.998 / 0.991, 1.001 / 0.999 |
| the staircase fine model (the old reference) | 0.964 / 1.100 (0.034 / 0.100) | 0.991 / 1.086 (0.008 / 0.086) |
| **the spring** | **0.931 / 0.973 (0.066 / 0.053)** | **0.978 / 0.998 (0.021 / 0.034)** |
| the rigid tie | 0.971 / 3.022 | 1.017 / 2.885 |
| the mortar tie (OpenSees' kind) | 0.935 / 0.702 | 0.977 / 0.655 |

So the truth is converged (two kinds of reference, two sizes: within 1 % in the head and 3 % along the moment
profile), the staircase reference was 9-10 % high in the moment, and the "short pile's moment shortfall" (above,
0.885 of the staircase) was mostly the reference's: against the truth the spring's moment is within 3 %. The
elastic head is 7 % low; most of it is the coarse soil mesh itself: without a pile (the solid pile's bricks soil,
against the coarse models with a pile of 1e-4 times the stiffness and mass, tied by the mortar tie) the soil at
the pile's place moves 0.658 mm in the round mesh, 0.651 (0.989) on 0.5 m bricks and 0.627 (0.953) on the 1 m
bricks: the 1 m soil mesh alone is 5 % stiff, which no connection changes, so the spring's own part is about
2 %. The earlier check that "without a pile the coarse and the fine mesh agree within 0.4 %" compared meshes
with the same far field (the staircase mesh is refined only near the pile), so it could not show this.

The 6 m pile (12 segments) at the centre of an 11 x 11 x 10 m box, the same pulse (log `long_elastic.log`,
`long_yielding.log`; in yielding clay the coarser solid pile is the truth: the finer one would not finish on the
node, and in elastic clay the coarser one's moment was 0.975 of the finer one's):

| model | elastic clay | yielding clay |
|---|---|---|
| solid pile, coarser mesh | 0.999 / 0.975 (0.002 / 0.025) | the truth |
| beam in a round hole, coarser / finer mesh | 0.999 / 0.995, 1.000 / 1.011 | 1.000 / 1.023 (coarser) |
| the staircase fine model | 1.001 / 1.029 (0.006 / 0.030) | 0.986 / 1.038 (0.014 / 0.046) |
| **the spring** | **0.998 / 0.990 (0.003 / 0.020)** | **0.969 / 1.029 (0.031 / 0.032)** |
| the rigid tie | 1.032 / 1.430 (0.031 / 1.361) | 1.015 / 0.965 (0.033 / 0.928) |
| the mortar tie | 1.018 / 0.633 (0.020 / 0.367) | 0.997 / 0.562 (0.034 / 0.438) |

So for both piles the spring follows the round pile's displacement and moment profiles within about 3 % (the 3 m
pile's elastic head aside: the coarse soil mesh's own 5 %). The staircase reference's error was largest for the
short pile (10 % in the moment) and small for the long one (3 %). The Newmark table above ("The shaking
references were biased") rests on the staircase reference: its 3 m cases in the 7 m box are superseded by these
numbers; the others (groups, walls, distorted and smaller bricks, the 20 and 30 m piles) still compare with the
staircase model and would need their own round-pile truth.

The sand truth (the same models in OpenSees' medium dense sand, gravity first) could not run: after the elastic
gravity stage the bonded, weightless pile holds the sand around it up, and when the sand turns plastic those
stresses lie beyond its strength, so every step needs retries and substeps (53 Newton iterations a step, 0.025 s
of the 1.2 s in 30 minutes with 64 threads); without the pile the same sand runs in 10 iterations a step and no
retries (`sand_probe.log`, `sand_probe_nopile.log`). The staircase sand reference above had the same cause. A
correct sand reference needs the pile placed after gravity (staged construction) or a gap and slip at the pile:
both new features, for the user to decide.

**The sand truth, explicit (the user's procedure, 2026-11-27):** gravity static and elastic (Newton, 2 iterations),
the switch to plastic, one second of CentralDifference with no shaking for the sand to settle, the clock set to 0,
then the pulse, all explicit (`FEMORAX_TRUTH_EXPLICIT`; dt 1e-5 s, the solid pile's stable step 1.25e-5 s;
`sand_e1.log`, `sand_e3.log`). The coarser solid pile in sand runs through without retries (settling 556 s, shaking
425 s on 48 threads): head 0.515 mm, largest moment 0.685 kN m. Without the pulse the head moves at most
0.0002 mm in the 1.2 s after the settling second (0.04 % of the shaken run) and the largest moment is 0.038 kN m
(5.5 %, a bending left from gravity): one second settles the sand. Not finished when the node ended: the finer solid
pile (dt 5e-6 s) and the spring (sliders), rigid and mortar ties against it: the next node.

**Sand against the truth, the baseline (2026-11-28, gh-dev; logs `/work/08189/amnp95/femorax_logs/pile_sand_baseline_20261128/`).**
The setup's sand slabs first: in shallow sand the slab's Newton diverged, and PressureDependMultiYield splits a
strain into sub-steps of 1e-4 shear and 1e-5 volume without a bound (as OpenSees), so a diverging iterate cost
thousands of sub-steps a call (the 3 m pile's slabs at 1 and 9 kPa ran over 50 minutes); a sand slab's attempt now
fails once an increment moves a node by more than 10 times the step (85fde9c): every depth in 4-7 s. The curves
still stop after 4-7 of their 25 steps (0.6-2.5 mm of push), where Newton stalls (the bonded section pulls the sand
behind it towards no confinement). Case C (the 3 m pile in the 7 m sand box, the stages of the explicit truth),
head / largest moment over the coarser solid pile: FemoraX's spring 1.256 / 3.07, the same without sliders 1.270 /
3.76 (`PileSetupOptions::sliders`), the OpenSees-type tie 1.189 / 2.43, OpenSees' own interface (Newmark, the same
stages, `make_sand_tcl.py`) 1.270 / 3.82. Without a pile the coarse 1 m mesh's sand moves 1.030 of the round mesh's
at the pile's place: not the mesh. Along the pile (mm, no pile / truth / spring): 0.575 / 0.515 / 0.646 at the
head, 0.430 / 0.427 / 0.490 at 1.5 m, 0.329 / 0.347 / 0.359 at the tip: the real pile straightens the sand's motion,
FemoraX's pile moves more than the free sand at every depth. So in sand no joint on the coarse mesh is right yet;
the sliders help a little; the suspect is the elastic table measured from the estimated stresses, which the
two-stage update below replaces. Its test: this case.

The sand stresses after gravity and the settling second (2026-11-28, `FEMORAX_TRUTH_STRESS`;
`/work/08189/amnp95/femorax_logs/pile_sand_stress_20261128/`, `compare.py`): next to the pile (0.30-0.45 m from its
axis) the truth's p' is 8.3 / 24.3 / 31.5 kPa at 0-1 / 1-2 / 2-3 m against 8.4 / 27.8 / 34.8 without the pile (the
vertical stress 32.6 against 45.7 at 2-3 m): the bonded pile does hang the sand up, but that leaves the sand next to
it less confined, not more. So the truth's restraint of the pile is not extra confinement, and the real stresses
near the pile are below the estimate: measured from them the spring would be softer still. And even the stiffest
coarse connection (the OpenSees-type tie: 0.612 mm) lets the pile move more than the free sand (0.592), where the
truth's pile moves less (0.515): a spring in series can only add flexibility, so in sand the coarse bricks next to the
pile seem to be too soft, not too stiff. To check first: the sand pile's table (how many motions the setup floors,
fine against coarse flexibility at the head). If the coarse sand is softer than the fine, the joint must be able to
stiffen as well (a new design question, for the user); the two-stage update alone would not be enough.

**The interface from the model's own stresses (plan approved by the user, 2026-11-28).** Today a pile's spring is
measured once, before the run, from estimated stresses (unit weight times depth, the sideways stress from the
soil's elasticity). FemoraX runs staged models (elastic gravity, then updateMaterialStage, then the next phases),
so the interface follows the same workflow:
1. *Elastic gravity:* the spring measured from the estimate, as today (no rigid tie: switching a constraint in
   the middle of a run would change the DOF numbering, which is fixed in the compile step).
2. *At the update to plastic* (the updateMaterialStage step that names the soil around a pile): the soil
   bricks' stresses are copied to the host (the stress output the recorders use), the elastic table is
   measured again with each brick's stiffness at its own stress, the sliders' slabs are confined to the actual
   vertical and sideways stresses at each node's depth (not an estimate with an assumed ratio), and the spring's
   parameters on the device are replaced, keeping the force it carried at that moment (a reference gap and
   force in its state), so the pile does not jump.
3. *The next phases* (plastic gravity or settling, then shaking) with the updated spring.
It gains the real stress state: layers of different weight, the pile's own effect in gravity, sloping ground,
loads from structures, and the same starting stresses as the truth models. For soils whose stiffness and
strength do not depend on the stress (the clay tested so far) it changes nothing. No schema change: the
existing step triggers it. Steps: (1) the stresses to the host and the table from them; (2) slabs confined to a
given stress tensor; (3) the spring's parameters replaced on the device with the force kept; (4) tests: the sand
against the truth (against the baseline with the estimate), a layered sand, a case where the estimate is
clearly wrong. The baseline (the estimate) is measured first.

**Known weak spots (from the tests, updated 2026-11-27 with the Newmark references):** heavy yielding near
the soil's limit load (the slices' limit load is about 14 % high: 5-13 % stiff in the head at the largest
loads, more in a soft layer); a short pile on bricks a third of its length under shaking (9-12 % low in the
moment against the staircase reference, within 3 % against the round-pile truth: the reference's error); the pile's ends in yielding soil (6 % stiff at a head at the ground, 14 %
soft at a buried head); pressure-dependent and degrading soils, friction, gaps: refused or later. Under
shaking, in groups, near walls, on distorted bricks and on bricks smaller than the pile the spring's
moments are within 0.9-1.07 of the fine model's where the rigid tie is 1.2-3.7 times too high.

**The spring hidden (2026-11-28, agreed with the user).** In sand the spring is far off the truth (head 1.26,
moment 3.07), so it is not the first version of the interface. `/interfaces/piles` now means OpenSees'
EmbeddedBeamInterfaceP (below; ported and set up by `run_model` since 2026-11-29). The spring runs only as a developer option (`io::Capabilities::pile_spring`,
`exec::RunOptions::pile_spring`; the app sets both from `FEMORAX_PILE_SPRING=1`). Nothing is deleted, and the pile
tests turn the option on, so the spring's tests stay in the regular check.

## The pile interface: OpenSees' EmbeddedBeamInterfaceP (agreed with the user, 2026-11-28)

The first version of the pile-soil interface. It is what Femora writes for OpenSees
(`generateInterfacePoints ... -gPenalty -shape circle -nP 8 -nL 10 -penaltyParam 1e12`), and it runs in every
soil. The user is not sure OpenSees' implementation is right, so it is checked on its own, against OpenSees and
against the truth before it counts as done. The plan for the port comes after this reading, for approval.

**What OpenSees does, read in the source (955ceb0: `SRC/element/UWelements/EmbeddedBeamInterfaceP.cpp`,
`Tcl_generateInterfacePoints.cpp`).**
- *Points.* For each beam element of length L the generator places nL x nP points on the pile's surface: nL at the
  midpoints of equal lengths along the element (rho = (2i + 1) / nL - 1) and nP at the midpoints of equal angles
  around it (theta = (j + 1/2) 2 pi / nP), from the element's local axes (the transformation named in the command).
  Each point has the area 2 pi R L / (nL nP): a midpoint rule over the cylinder. Each point goes to the first brick
  of the list that contains it (natural coordinates by Newton from the deformed coordinates, residual 1e-10
  absolute, inside if every coordinate is within [-1, 1]). A point in no brick is dropped (the free length above
  the ground). All points of one command form one element, for every pile in the command.
- *The pile's surface motion.* At a point, u_b = u_c(x) + phi(x) x r(theta), with r = R (cos theta e2 + sin theta
  e3) and the section rigid; u_c and phi from the beam element's two nodes: cubic Hermite for the lateral
  displacement and the bending rotations (phi_y, phi_z the slopes of the cubic), linear for the axial
  displacement and the twist (`ComputeBphiAndBu`, matrix Hb, 3 x 12). The soil's motion is u_s = sum N_k u_k, the
  brick's trilinear shape functions.
- *The multipliers.* lambda: 6 values per beam node (the nodes of the elements with points), a nodal force and
  moment in global axes. Their traction on the surface (`ComputeHf`, matrix Hf, 3 x 12): each node's force spread
  evenly around the circumference, f / (2 pi R), times the linear hat N_a along the element; each bending moment as
  an axial traction linear across the section, m (sin theta, -cos theta) . (m_y, m_z) / (pi R^2); the twist as an
  even tangential traction, T / (2 pi R^2). So a node's lambda is the traction that is statically equivalent to a
  nodal force and moment, interpolated linearly along the element.
- *The tie.* G = sum over points of Hf^T (u_s - u_b) area = A^T u_soil - B^T u_beam, with A = sum N_k Hf area
  (soil DOFs x lambda) and B = sum Hb^T Hf area (beam DOFs x lambda). For each beam node and each of its 6 values,
  G is the work of that value's traction on the gap. So the tie asks, node by node, that the hat-weighted
  circumferential mean of the gap be zero (3 forces), that the gap's axial first moment across the section be zero
  (2 bending moments: the soil's section tilt equals the beam's rotation) and that the mean tangential gap be zero
  (twist). It is a mortar tie: 6 conditions per beam node, as many as the beam's own DOFs.
- *The penalty.* lambda = eps G, eps = 1e12 by default; forces f_soil = A lambda, f_beam = -B lambda; stiffness
  eps [A A^T, -A B^T; -B A^T, B B^T]: constant, symmetric, linear. `getInitialStiff` is the same matrix. No mass,
  no damping, no state. EmbeddedBeamInterfaceL (`-gLagrange`) enforces G = 0 with the multipliers as unknowns.

**First judgement, from the reading (to be confirmed by tests, not yet run):**
- Consistent: a rigid motion of soil and pile together gives G = 0 (the trilinear and the Hermite fields reproduce
  it), and the forces balance in force and moment (the hat functions sum to one and Hb reproduces rigid motion).
- In the exact limit the pile has no freedom of its own: the conditions equal the beam's DOFs, so the beam's motion
  is the projection of the soil's (B^T u_beam = A^T u_soil). Its rotations come from the soil's section tilt, which
  in coarse bricks includes the soil's shear strain, and its translations from the soil's mean: the zig-zag and the
  low moments seen in the profile study ("The connections along the pile") with two pile nodes or more in a brick.
  A property of the formulation, not a coding error.
- **The tie is nearly singular, worse as the pile is refined** (checked numerically by an independent numpy
  re-implementation of the matrices as read, `/work/08189/amnp95/femorax_logs/ebip_reading_20261128/ebip_check.py`:
  a 6 m vertical pile, R 0.3 m, nP 8, nL 10; a rigid motion gives G = 0 to 1.6e-16 and the forces balance to
  2.2e-15, as the reading says). B's condition number is 9e1, 1.4e4, 5.5e4, 2.7e5 and 1.4e6 for elements of 2, 1,
  0.5, 0.25 and 0.125 m. The near-null motions are the bending rotations with the translations held: in each
  element the section tilt of a constant nodal rotation is (3 rho^2 - 1) / 2 (the Legendre P2), which every linear
  hat integrates to zero, and its lateral bubble's force work cancels between the two elements of an interior
  node. So the two tilt conditions per node nearly repeat what the force conditions already say (the mortar's
  inf-sup condition fails). With the penalty the beam's own bending stiffness fixes those motions, but the
  multipliers there (the interaction forces) are badly determined: the likely source of the zig-zag shear of the
  profile study. In an exact form that slaves every beam DOF the inverse of B multiplies the soil's motion by up to
  1e2 along the whole pile (12 elements), without decay. Without the two tilt conditions (the three force
  conditions and the twist per node, `reduced_check.py` beside it) the condition number is 4.0 for 6 to 48
  elements: the tilts alone make the tie ill-posed. In exact form (the beam's translations and twist slaved, 4 per
  node; the bending rotations left to the beam's stiffness) the square block's condition is 3.9-4.0 and its inverse
  falls about 4 times per node along the pile (`reduced_slave_check.py`), so the rows could be cut to a few nodes.
  How close such a reduced tie comes to the truth is not known (not run).
- eps = 1e12 makes the tie exact in practice (by a rough estimate, eps A A^T is some 1e7 times a soil brick's
  stiffness in the test models; to be measured), at the price of a stiff system (the explicit step) and of units that differ between the force and the
  moment conditions (eps multiplies displacement x length in the first, displacement in the second).
- Coding points: (i) the element takes the local axes of the first point's beam element for every point: right
  for straight piles with one transformation, wrong for inclined piles in one command with vertical ones, or for
  curved ones; (ii) the soil's displacement when the element is made is subtracted, the beam's is not (commented
  out): an initial force if the beam has moved before (not with Femora's whole-system gravity, where both start at
  zero); (iii) a point whose Newton search does not converge in 20 iterations is kept as inside with whatever
  coordinates it reached; then `updateShapeFuncs` refuses them and the shape functions of the previous point are
  used silently (rare: Newton converges for points near a brick); (iv) the midpoint rule integrates the products
  of the cubic, the linear and the trilinear functions approximately (to second order in 1 / nL).

**Consequences for the port, to settle in the plan:**
- *Exact form.* Slaving the beam's DOFs of the nodes with multipliers, u_E = B_EE^-T (A^T u_soil - B_FE^T u_F)
  (F: beam DOFs without multipliers, such as a free length), makes each such beam DOF a weighted sum of every soil
  DOF along the pile (B_EE^-T is dense along the pile), and B_EE is nearly singular (above): as OpenSees states it,
  the exact form is ill-posed. An exact form would need fewer conditions (for example without the two tilt
  conditions, leaving the bending rotations to the beam's stiffness), a deliberate difference to decide with the
  user. The rows are long (an
  estimate: a pile of 40 nodes in 30 bricks, about 240 rows of about 600 weights).
- *Explicit masses.* The slaved beam rows have weights of both signs, so the dominant lumping of explicit stages
  ("Exact constraints") would give the pile several times its mass on the soil's nodes (the bias found in the
  explicit fine references); implicit stages are exact (T^T M T). The exact form in explicit stages needs a mass
  treatment of its own (for example the pile's mass blocks, as rigid bodies have), or the penalty form there.
- *Penalty form.* OpenSees' own, for the comparisons with OpenSees (a reference driver of EmbeddedBeamInterfaceP),
  and possibly the production form with eps chosen from the soil's stiffness instead of 1e12 (a near-exact tie
  whose explicit step is measured).

**The port, approved by the user (2026-11-28):** (1) OpenSees' element as it is, with a reference driver against
OpenSees' own generator and element; (2) for production, an exact tie without the two tilt conditions (the three
force conditions and the twist per node; the bending rotations left to the beam's stiffness), a deliberate
difference recorded with the evidence above; both against the truth on the report's cases. Steps (one commit
each): (a) the host part: OpenSees' points and the matrices A and B, the driver; (b) the penalty form through the
kernels (explicit and implicit), against host recurrences and OpenSees runs; (c) the reduced exact tie as
constraint rows (the slaved block's inverse cut along the pile), with its explicit masses; (d) both against the
truth; (e) the schema text (asked), the reader, the converter.
Step (a) done (2026-11-28): `compile/embedded_beam_interface.hpp` (OpenSees' generator and setDomain; the point
search as OpenSees', except that a search that does not converge is not in the brick: docs/deviations.md),
reference driver `embedded_beam_interface` (OpenSees' own `generateInterfacePoints` called in its global domain,
data in `tests/reference/data/interface/`). Tests (`test_embedded_beam_interface`): OpenSees' tangent bit for bit
for a vertical pile standing out of the soil and for two piles in one command (416 and 640 points), within
7.1e-17 for a skew pile in distorted bricks (399 points), the force within 3.8e-16; a rigid motion gives no gap
(1e-14) and the forces balance; B's condition 1.4e4 with 6 elements and 2.7e5 with 24, without the tilts 3.9 and
4.0.

**OpenSees' tie and the reduced tie in the profile study (2026-11-28,
`PileProfiles.DISABLED_TheConnectionsAlongThePile` with FEMORAX_PILE_PROFILE_ONLY=ebip; logs
`/work/08189/amnp95/femorax_logs/ebip_profiles_20261128/`).** The same static head loads, pile and fine reference as
"The connections along the pile" (pile position (3.31, 3.46)), with OpenSees' tie built from the port's own A and B
(OpenSees' 8 x 10 points), the reduced tie (no tilt conditions), both as penalties at 1e6 and 1e8 times the soil's
stiffness (the same numbers to three digits: the exact limit), the least-squares mortar of the earlier study and the
spring. Lateral load, E_pile / E_soil 1000, head / largest moment over the fine model's, and the shear's variation
(1: as smooth as the fine model):

| bricks, node spacing (pile nodes per brick) | OpenSees' tie | reduced tie | least-squares mortar | spring |
|---|---|---|---|---|
| h 1 D, nodes every 0.5 D (2) | 0.67 / 1.36 / 83 | 0.70 / 1.49 / 86 | 0.83 / 1.17 / 24 | 0.99 / 1.00 / 1.00 |
| h 1 D, every 1 D (1) | 0.83 / 0.91 / 0.85 | 0.87 / 0.96 / 0.92 | 0.84 / 0.91 / 1.02 | 0.98 / 1.00 / 1.00 |
| h 2 D, every 0.5 D (4) | 0.39 / 0.07 / 4.5 | 0.56 / 1.60 / 57 | 0.63 / 1.27 / 19 | 1.00 / 1.01 / 1.00 |
| h 2 D, every 1 D (2) | 0.54 / 1.03 / 19 | 0.62 / 1.33 / 21 | 0.64 / 1.10 / 12 | 1.00 / 1.01 / 1.00 |
| h 4 D, every 0.5 D (8) | 0.14 / 0.003 / 0.12 | 0.21 / 1.25 / 21 | 0.21 / 0.73 / 6.3 | 0.98 / 0.99 / 1.00 |
| h 4 D, every 1 D (4) | 0.14 / 0.07 / 1.0 | 0.23 / 0.91 / 7.9 | 0.21 / 0.65 / 4.0 | 0.97 / 0.99 / 1.00 |

Axial (settlement over the fine model's): OpenSees' tie 0.84 (1 D), 0.62 (2 D), 0.33 (4 D); the spring 0.97-1.01. The
softer pile (E ratio 100) and distorted bricks: the same picture. What it says:
- Leaving out the tilt conditions does not remove the zig-zag: the reduced tie zig-zags as much as OpenSees' tie
  or more. The zig-zag comes from tying the pile exactly to soil that moves linearly inside each brick, with two or
  more pile nodes in a brick; the near-singular tilt conditions are a flaw of their own, not its cause.
- Every exact tie locks on bricks larger than the pile: OpenSees' tie gives 0.54-0.83 of the head's displacement
  on bricks of 1-2 D and 0.14 on bricks of 4 D, where the pile hardly bends (the largest moment 0.003-0.07 of the fine
  model's: the pile's six conditions per node leave it no freedom inside a brick). It is close only with one pile node
  per brick of about the pile's size (head 0.83, moment 0.91, smooth).
- So the reduced exact tie is not worth building as the production form (step (c) dropped, pending the user).
  OpenSees' element (step (b)) remains the form that reproduces OpenSees; on coarse bricks it reproduces OpenSees'
  locking too.

**Decided with the user (2026-11-28): OpenSees' tie in its exact form is the interface for now; a better interface
later.** The penalty form is not built for runs: in the user's basin models with piles, OpenSees needed steps of about
1e-8 s at penaltyParam 1e8-1e10 (so the user runs 1e6, a tie that is not exact). The exact form: the beam DOFs of the
interface slaved to the soil, u_beam = W u_soil with W = B^-T A^T (`embedded_beam_interface_rows`), through the
constraint slots; each pile's mass as an exact block T^T M T over the soil DOFs it couples (the block-mass machinery
of rigid links, extended beyond 12 equations), so the explicit step is the soil's (a constraint with the exact mass
does not raise the highest frequency). The penalty form stays in the tests (comparisons with OpenSees' matrices);
OpenSees runs are compared at the user's 1e6 and at a high penalty. A warning names a pile on bricks larger than
it or with more than one pile node per brick (OpenSees' tie locks there). Steps: (b') the rows (done, below); (c')
the rows as constraint slots and the mass blocks, explicit and implicit, against host recurrences; (d') against
OpenSees runs and the truth; (e') the schema text (asked), the reader, the converter, the warning.
Step (b') done (2026-11-28): `TheExactRowsStayAccurateOnLongPiles`: piles of 20 and 30 m with elements of 1 to
0.125 m in 2 m bricks (slightly distorted): B's condition 2.9e3 to 3.0e6, the largest weight 67 to 1,800; a rigid
motion of the soil gives the pile that motion within 2.3e-11 to 1.0e-9, the tie holds within 7e-15 to 4e-13. The rows
are dense along the pile: (6 beam nodes) x (3 soil nodes) weights (the 30 m pile of 1 m elements in one column of
bricks: 186 x 192 weights, 0.3 MB; more where the pile crosses brick columns).

**Step (c'), the plan (for the user's approval, 2026-11-28).** What exists: constraint rows of any length
(`io::WeightedDof`, the slots, expand / contract around every force evaluation, the operator, its diagonal and the
ground-motion term; "Exact constraints"), and exact mass blocks for rows marked exact (`Compiled::mass_blocks`, the
block's T^T M T and alphaM M, inverted once per stage on the host; `ed_block` / `cd_block` in the explicit update), so
far limited to 12 equations per block and solved by one thread per block. The changes:
1. *Setup* (compile step, host): `add_embedded_beam_interfaces(model)` turns each interface into OpenSees' points,
   A, B and W (steps a, b'), and gives every beam DOF of the interface's nodes a row W over the soil's DOFs (fixed
   soil DOFs drop out), marked exact; a beam node of the interface that is fixed, tied by equalDOF or in another
   interface is refused with a message. The pile's beam elements stay as they are (their DOFs are now slots).
2. *Mass blocks beyond 12 equations:* each pile's soil equations form one block (its beam mass T^T M_b T on them, the
   soil's own masses on the diagonal); the host inverts it once per stage (Cholesky; a few hundred equations per
   pile: about 0.03 s per pile). The limit becomes a memory check (n^2 doubles per block: 600 equations 2.9 MB).
   The explicit update solves a large block with a team of threads (the product with the stored inverse, rows split
   over the lanes, sums in a fixed order: deterministic); small blocks keep one thread.
3. *The stable step:* unchanged. A constraint with its exact mass does not raise the highest frequency, so the
   element bound stays an upper bound; the step is limited by the pile's own beam elements, as in every model with
   pile beams (measured before: a pile's elements 17.6 times below the soil's step; the penalty form adds its own
   limit on top, 1e-8 s in the user's OpenSees runs).
4. *Implicit stages:* already exact (T^T M T and T^T K T through the slots); a test only.
Cost per explicit step (estimates, to be measured by a benchmark): per pile two or three products with W (about
0.1 million operations for 200 x 200 weights) and one with the block's inverse (0.04-0.4 million); 100 piles about
40 million, against about 10,000 million for a million soil bricks: well under 1 %. Memory: the block inverses, up
to about 3 MB per pile.
Tests: the rows through the kernels (a rigid motion of the soil moves the piles rigidly, no force); explicit and
implicit runs against a host recurrence with the same T; the step against the element bound; then OpenSees runs
(at the user's 1e6 and at a high penalty) and the truth.
Steps 1 and 2 of (c') done (2026-11-28, Vista gh; the user asked to build both and check at the end):
`compile::add_embedded_beam_interfaces(model, nP = 8, nL = 10)` (`compile/embedded_beam_interface.hpp`: OpenSees'
points and W for each io::PileInterface, an exact io::WeightedDof for each of the 6 DOFs of every beam node of the
interface; the interfaces consumed; a report per interface with the tie's condition and a warning when bricks are
wider than 1.5 pile diameters or a brick touches more than 3 pile nodes); `io::WeightedDof::exact` (the rows'
explicit mass: the exact block, not the lumping the spring's massless shadows use); the mass blocks without the
12-equation limit (`kMaxBlock` 3000 in the compile step; the explicit block kernels keep their right-hand sides
and solutions in work vectors, one slot per block equation, instead of fixed local arrays; the host's Cholesky on
the heap). Not yet: `run_model` sets up an interface itself (it still refuses one: the schema text is the user's
decision), a team of threads for large blocks (one thread per block today), the stable step's check against the
exact block, OpenSees runs and the truth. Tests (`PileRunOpenSeesInterface`, the 0.6 m pile of 6 elements in the
3 x 3 x 5 grid of 1 m bricks; 480 points, the tie's condition 4.7e4): a static push through `run_model` against a
dense host solve of (K + W^T Kb W) u = W^T f within 1.7e-7 of the head's displacement (both form W^T Kb W from
weights near 1e2 with heavy cancellation, in different orders: about cond(B)^2 eps, not rounding); an explicit run
(CentralDifference, the pile's 2.5 t/m3 as one exact block of 48 soil equations, alphaM 40, 1.2 s) settles at the
static run's answer within 3.0e-7.
Against OpenSees' own runs (`tests/reference/embedded_beam_interface/make_push.py`: the same model in OpenSees
955ceb0, `generateInterfacePoints -gPenalty -nP 8 -nL 10` as Femora writes it, the static push; stored in
`tests/reference/data/interface/EBIP_push_opensees.txt`): OpenSees' head displacement over FemoraX's exact form is
1.590 at penalty 1e6 (the user's value), 1.108 at 1e8, 1.0094 at 1e10, 1.0001 at 1e12, 1 + 1.03e-6 at 1e14 and
1 + 1.03e-8 at 1e16: OpenSees converges onto the exact form as 1 / penalty, so the port is OpenSees' tie in its
limit, verified in a whole run (the rotation likewise, within 3.9e-8 at 1e16). At the user's 1e6 the tie is far from
exact (59 % more head displacement on this model). Implicit dynamics (`NewmarkFollowsCentralDifference`: a sudden
100 kN head force, alphaM 5, 0.1 s; Newmark at 1e-4 s against CentralDifference at 2e-5 s): 4.1e-3 of the peak in
elastic clay and 3.8e-3 in yielding clay (PressureIndependMultiYield), the schemes' time discretization.
Femora's laterally loaded pile (2026-11-28; `PileFemora.DISABLED_OpenSeesInterfaceOnTheModel`, its model converted from
Femora's Tcl; log `/work/08189/amnp95/femorax_logs/femora_lateral_pile/ebip/`): the setup takes it (1,456 points, 20 beam
nodes, 220 soil nodes; the tie's condition 7.9e6: 0.55 m elements, the pile finely divided) and warns (bricks up to
0.77 m around the 1 m pile, up to 6 pile nodes touching a brick). Its pile tip lies on the fixed base, so three beam
DOFs are fixed: they keep their fix and their own conditions are dropped (`embedded_beam_interface_rows` with
`held`; docs/deviations.md). The static stage did not converge: CG with Jacobi stopped at 200,000 iterations
(residual 71 of 1e4) on its 6,756 equations. The exact tie's rows square the tie's condition in T^T K T, which an
iterative solver with a diagonal preconditioner cannot handle at this size: the small-model direct solver (planned
with the user before, for pushovers) is needed for static stages with OpenSees' interface. Explicit stages are not
affected (no solve). With the Chebyshev preconditioner of degree 8 the stage did not finish in 13 minutes on 64
threads either. Not yet compared with OpenSees' run of the same Tcl (head 7.38 mm at penalty 1e12).
Explicit instead (2026-11-29, `FEMORAX_FEMORA_EXPLICIT` in the same test: the static stage replaced by dynamic
relaxation, the soil's masses lumped, the pile's beams given a density of 2.5 t/m3, alphaM 20 on every element and node,
the load ramped over 1 s by its Linear series with CentralDifference at 1e-4 s (the stable step 1.17e-4 s: the soil's and
the beams', not raised by the tie), then held for 2 s; 30,000 steps in 20 s on 16 threads; the head changes by 7.6e-6 of
itself over the last 0.25 s): head 7.28 mm, the pile at the ground 3.51 mm, the largest moment 951 kN m, against OpenSees'
run of Femora's Tcl at penalty 1e12, 7.38 mm, 3.54 mm and 1,021 kN m (within 1.4 % in the displacements; the moment 7 % below
OpenSees', whose penalty tie and static Newton differ from the exact tie), and the judge's 8.05 mm, 3.89 mm and 940 kN m.
So on Femora's own example (bricks of 0.4-0.8 D) OpenSees' tie in its exact form runs explicit and is within 10 % of the
judge in the head and 1 % in the moment. A beam without a mass of its own is now warned about by the setup: through the
tie its stiffness acts on the soil's masses, which the element bound of the stable step does not see.

**OpenSees' tie against the truth under shaking (2026-11-29, `PileShake.DISABLED_TheTruthReferences` with the kind
`ebip`: OpenSees' interface in FemoraX's exact form, Femora's 8 x 10 points; logs
`/work/08189/amnp95/femorax_logs/ebip_truth_20261129/`).** The report's cases (the 3 m pile in the 7 m box and the 6 m
pile in the 11 m box, 1 m bricks, the 0.5 s pulse, Newmark at 1e-3 s), over the finest solid pile, head / largest
moment (the envelope errors along the pile, displacement / moment, over the truth's largest value):

| case | FemoraX's spring (hidden) | OpenSees' tie, exact | the mortar tie | the rigid tie |
|---|---|---|---|---|
| 3 m pile, elastic clay | 0.931 / 0.973 (0.066 / 0.053) | 0.936 / 0.812 (0.060 / 0.643) | 0.935 / 0.702 | 0.971 / 3.022 |
| 3 m pile, yielding clay | 0.978 / 0.998 (0.021 / 0.034) | 0.978 / 0.765 (0.021 / 0.611) | 0.977 / 0.655 | 1.017 / 2.885 |
| 6 m pile, elastic clay | 0.998 / 0.990 (0.003 / 0.020) | 1.015 / 0.726 (0.018 / 0.455) | 1.018 / 0.633 | 1.032 / 1.430 |
| 6 m pile, yielding clay | 0.969 / 1.029 (0.031 / 0.032) | 0.994 / 0.624 (0.033 / 0.516) | 0.997 / 0.562 | 1.015 / 0.965 |

The displacements are as close as the spring's (within 2-7 %), but the moments zig-zag from element to element (two pile
nodes in a brick): on the 6 m pile in elastic clay 6.0 / 0.5 / 7.7 / 4.1 / 8.2 kN m in the top five elements where the
truth has 1.0 / 3.8 / 6.8 / 9.3 / 10.8, the largest moment often in the wrong element (the 3 m pile: in the head's and the
tip's elements, where the truth's moment is smallest), and the largest value 62-81 % of the truth's. The static profile
study said the same ("OpenSees' tie and the reduced tie in the profile study"). So on bricks larger than the pile with two
pile nodes in a brick, OpenSees' interface gives the pile's displacement but not its bending moments.
On bricks of 0.5 m (0.83 D, one pile node per brick; the 3 m pile in the 7 m box; 2026-12-01, logs `small2*` in the same
folder; elastic with Newmark, yielding with CentralDifference at 5e-5 s), head / largest moment over the truth (the envelope
errors, displacement / moment): OpenSees' tie 1.030 / 1.329 (0.028 / 0.329) elastic and 1.027 / 1.339 (0.026 / 0.339)
yielding; the mortar tie 1.030 / 1.318 and 0.965 / 1.205; the rigid tie 1.045 / 1.486 and 0.942 / 1.228; FemoraX's spring
0.990 / 0.947 and 0.994 / 0.957. So OpenSees' tie gives 0.62-0.81 of the truth's moment on 1 m bricks and 1.33-1.34 on
0.5 m bricks: mesh dependent in both directions, as in OpenSees' own runs (its moment 1.43 -> 2.28 kN m between the two
meshes). And on 0.5 m bricks its implicit stage is slow: 5,019 CG iterations a Newmark step (the other ties 52-58), the
tie's rows squaring its condition in T^T K T as in the static stages; explicit, it costs as much as the other ties.
Against OpenSees' own runs under shaking (2026-11-29; `/work/08189/amnp95/femorax_logs/ebip_vs_opensees_20261128/shake/`):
the 3 m pile's elastic case written for OpenSees by `make_tcl.py` (penalty 1e12, 1e14, 1e16) and the same Tcl converted
for FemoraX (`tcl_to_femorax.py`, which now reads `-beamEle` / `-solidEle` lists after one flag and `-solidEleRange`, as
OpenSees does; Femora writes one tag per flag) and run with OpenSees' tie in exact form (the converted model equals the
shaking test's own within 3.8e-11). First 41 % apart, and as far apart without the pile: the script's `-lumped` bricks,
whose inertia force in OpenSees is the consistent mass's (docs/deviations.md, "Newmark with lumped stdBrick"). With
consistent mass in both: the pile's displacements within 1.9e-4 of the peak over 1,200 steps, its rotations within
2.8e-3, and its moment envelope (OpenSees' zig-zag, 1.44 / 0.18 / 1.00 / 1.06 / 0.13 / 1.33 kN m) within 7.6e-5 at
penalty 1e16 (1.8e-3 at 1e12). What is left is the beam's rotary inertia, which FemoraX's beam has and OpenSees'
dispBeamColumn has not: on the small model of the static push, under a sudden head force (alphaM 5, Newmark, 0.1 s;
`make_push.py 1e16 newmark`), it is 7.1e-3 of the head's peak, and with OpenSees given the same rotary inertia as nodal
masses FemoraX agrees within 1.4e-7 (head) and 1.5e-6 (rotation): `PileRunOpenSeesInterface.NewmarkFollowsOpenSees`
(stored, `tests/reference/data/interface/EBIP_newmark_opensees.txt`). So the port is OpenSees' interface in dynamics as
in statics, zig-zag included.
The exact tie in explicit stages (2026-11-29, the same truth cases with CentralDifference at 5e-5 s, 24,000 steps, 8
threads; `explicit*.log` in the same folder): the stable step is 7.15e-5 s with OpenSees' tie as with the rigid tie and
the spring (the pile's 0.5 m beams set it; the tie with its exact mass blocks does not lower it, as the element bound
says when every beam has a mass of its own), and the runs agree with the Newmark runs within 0.1 % in the head and the
largest moment (6 m pile, yielding clay: 9.701 / 34.48 against 9.705 mm / 34.51 kN m). The cost over the rigid tie:
0.066 / 0.060 ms a step (3 m pile, elastic, 343 bricks), 0.144 / 0.128 (6 m pile, elastic, 1,210 bricks), 0.176 / 0.171
and 0.689 / 0.660 (yielding clay): 3-13 % on these small models with one pile, where the pile's block (one thread) and
the expand / contract of its 42-78 rows are a visible part of a cheap step.
**Step (e') done (2026-11-29, decided with the user):** `/interfaces/piles` (schema 1.12) now means OpenSees'
interface; the format is unchanged, so the version stays 1.12 (`schema/v0/README.md` 3.6.1 rewritten). `check_supported`
takes interfaces, `run_model` sets them up with `add_embedded_beam_interfaces` (Femora's 8 x 10 points) in a copy of the
model and prints each interface's report and warnings; FemoraX's spring only with the developer option
(`RunOptions::pile_spring`, `FEMORAX_PILE_SPRING=1`). Test: `PileRunOpenSeesInterface.RunModelSetsUpTheInterface` (a
model that still has its interface runs as the model set up by hand, bit for bit, static and explicit; the spring
option gives another answer); the two interface fixtures are valid now. Not decided: the direct solver for static
stages (the user: not now); a better interface for bricks larger than the pile (later).
**Many piles (2026-11-30).** The setup took every pile of an interface as one tie, as one OpenSees command makes one
element, so the exact form's rows were dense across the interface's piles, and each surface point tried every brick
in turn: with 100 piles in a 40^3 column (Femora puts an interface's piles in one interface) the setup used 10 GB and
did not finish in 10 minutes. Now each pile (a connected chain of the interface's beams) is tied on its own, and the
point search tries only the bricks whose bounding box holds the point (bins, in the list's order: the same brick takes
the point): 1.3 s for the 100 piles (160,000 points, 2,100 beam nodes; docs/deviations.md for the local axes). The cost
in explicit stages on 32 Grace threads (`PileRunOpenSeesInterface.DISABLED_TimingWithManyPiles`, 1,000 steps of 5e-5 s
of the column under its own weight): the soil alone 1.24 ms a step, with the 100 piles tied rigidly (embedded nodes)
1.33 ms, with OpenSees' exact tie 2.22 ms (1.79 times the soil). The tie's own cost is the 100 mass blocks of about 250
soil equations each, solved one thread per block (two dense products of about 63,000 terms a step per pile), and the
expand and contract of 12,600 rows of about 250 weights. On the H200 the same model took 19.05 ms a step against
0.178 ms for the soil alone (107 times): one GPU thread per block of 250 equations. The blocks' kernels now run a team of
threads per block (`ed_block`, `cd_block`: the threads split the block's rows, each row's sum over the columns in order on
one thread, so the bits do not change; one thread a team on CPU backends): 0.771 ms a step on the H200 (25 times faster;
4.3 times the soil alone), the CPU unchanged (2.23 ms on 32 threads). The H200's rigid tie and the rest of the gap (the
expand / contract of the long rows, the row sums on one thread) are for later.
A profile of that model on the H200 (2026-12-01, nsys, 300 steps; `/work/08189/amnp95/femorax_logs/ebip_gpu_rows_20261201/`):
per step the blocks' kernel 194 us (the soil's force kernel 156 us), the expand of u and v 34.5 us, the contract 29.6 us,
the gather 86 us. Three layout changes were measured and dropped, each slower: the constraint rows in sliced storage
(SELL-32: neighbouring threads read neighbouring terms; expand 58.3 us, contract 33.5 us), the blocks stored column by
column (275 us), and each block row's sum split over a warp of vector lanes (510 us). The kernels with one thread a row,
walking its own row through the cache, stay.
That profile mixed the three runs of the test (soil alone, rigid tie, OpenSees' tie); split by run (2026-11-30, Vista gh,
`/work/08189/amnp95/femorax_logs/ebip_gpu_lanes_h200_20261130/`, `split.py`) OpenSees' tie's step on the H200 was 771 us
of kernels: four expands of 64 us (256 us), the blocks and small kernels 203 us, the soil's force 157 us, the gather
87 us, the contract 55 us. What was wrong was the work in flight, not the layout: 100 teams (one a block) and about 400
warps for the expand. Two changes, each measured:
- *A warp a row, every row in flight* (`InternalForce::row_lanes`, `MassBlocks::lanes`): on GPUs, for rows of 32 weights
  or more on average, the expand and the contract run a team of 256 threads over 8 rows, a row's sum split over the
  warp's lanes (lane l the terms l, l + 32, ...) and combined by Kokkos' vector reduction (a fixed order: the same bits
  run after run, not the bits of one thread a row); the blocks run as two launches over every block's rows, the
  right-hand sides then the products with the inverses and the updates. CPU backends and short rows (embedded nodes,
  rigid links, small blocks) keep the kernels with one thread a row and their bits. H200, per step: expand 256 -> 63 us,
  blocks 203 -> 83 us, contract 55 -> 20 us; the step 0.815 -> 0.471 ms.
- *The recorders' slots only when a recorder is due* (`Recorders::due`): after every step a model with constraints
  filled the constrained nodes' displacement, velocity and acceleration for the recorders (three expands), recorded or
  not. Now only when a recorder records at that step (and at an explicit stage's last step); the same recorded values.
  H200: 4 -> 1 expand a step, the step 0.471 -> 0.391 ms.
Together: OpenSees' tie with 100 piles 0.815 -> 0.391 ms a step on the H200 (3.16 -> 1.51 times the soil alone, 0.258 ms;
300 steps, kernel times from nsys). The rigid tie's kernels did not change (its wall time in these short runs varies
between 0.33 and 0.53 ms with the same kernels: host noise of 300-step stages). On the A100 (Lonestar6, before the
change): the soil 0.446 ms, OpenSees' tie 1.71 ms a step, the expands 494 us of it.


**A pile node held by another tie (2026-11-30, decided with the user).** A pile head cast into a cap (Femora's pile
foundations: the head nodes tied to the concrete block by `ASDEmbeddedNodeElement`, the element below reaching into the
soil) is a node of the interface and of another tie; FemoraX ties exactly, and a DOF can follow one rule only, so the
setup refused such models. Now every beam DOF that another tie defines (a fix, an equalDOF, an embedded node, a rigid
link or diaphragm slave, another interface's row) keeps that tie, its own condition is dropped, and the other pile
nodes are solved from the remaining conditions with its motion as known (`B(E, E)^T u_E = A(:, E)^T u_soil -
B(H, E)^T u_H`; the rows carry terms on the held DOFs, resolved through the other tie by the DOF numbering). The pile
tip on a fixed base was the first case of the rule. Test: `PileRunOpenSeesInterface.AHeadHeldByACapKeepsItsTie` (a
rigid motion of soil and cap moves the pile within 5.2e-13; an explicit run settles at the static answer within
3.9e-11); docs/deviations.md. Found with it: CentralDifference with damped lumped constraint rows (docs/todo.md 23).

**The rotated two-pile bent against the experiment (2026-12-18; runs, eigen analyses and push tests copied to
`/work/08189/amnp95/femorax_logs/bent_20261218/`).** Femora's website example (`rotated_two_pile_bent.py`: an aluminum
bent on two piles in sand, 30 x 30 x 28 m of stdBrick with 1 m spacing, PressureDependMultiYield, the cap's piles tied
by OpenSees' interface, a 50 s base record) ran with FemoraX at its four angles (19,152 elements, 54,126 equations;
gravity in purpose stages, then explicit shaking at 5.2e-5 s, 956,591 steps, 78 min per angle with four on one H200).
- *The free field* is the same in both programs and above the measured one in both: peak accelerations 1.66, 1.79, 2.16
  and 1.27 times the measured at 0.5, 2.6, 5.88 and 21 m depth. So the soil's own response near the surface is off before
  any pile.
- *The bent* is stiffer in FemoraX than in OpenSees and than measured: the bent-top peak at 0 degrees 0.83 g against
  0.45 g measured (OpenSees' near the measured), its response near 1.5 Hz (the transfer function, 1.46-1.56 Hz) against
  1.08 Hz measured; the pile moments zig-zag from element to element, 1.5-2 times the measured at 0 degrees (the exact
  tie with two pile nodes in a brick, "OpenSees' tie against the truth under shaking"); OpenSees' are smooth.
- *Why:* the example sets `penalty_param=1.0e9` (N/m), and OpenSees' tie is then compliant. OpenSees' `eigen` at small
  strain (the bent at 0 degrees, elastic gravity first), the first in-plane mode by penalty: 1e7 0.383 Hz, 1e8 0.731, 1e9
  1.337, 1e10 1.751, 1e12 1.957, 1e14 1.984 (out of plane 0.291 to 0.740 Hz). FemoraX's exact tie is the limit, about
  1.98 Hz. The penalty's compliance, not the physics, brought OpenSees near the experiment.
- *Not the mesh:* the cap's lateral stiffness at small strain with FemoraX's exact tie (a static push of 100 kN in two
  steps after the gravity stages; the soil spacing refined in the central 10 x 10 m square, growing by 1.25 a cell to
  the example's 1 m): 108.9 MN/m with 1 m bricks (19,152), 96.5 with 0.25 m (86,268), 93.4 with 0.125 m (254,352):
  converging, the frequency 7.4 % lower at 0.125 m, still far from 1.34 Hz or the measured 1.1 Hz. (0.5 m, 37,296
  bricks: its elastic push stalls near 1.1e-5, just above the tolerance, at every piece size, apparently a rounding
  floor of the exact tie on that mesh; "General gravity", "Relaxation that tells a transient from an instability".)
So FemoraX's bent is the bonded pile's converged answer, and the experiment's flexibility needs physics neither tie has.
The page keeps OpenSees' figures, with a note (Femora's `rotated-two-pile-bent.md`).

**Plan: the bent's missing flexibility (for the user's approval, 2026-12-18).** No code before the first step's result.
1. *The free field first* (no code): the soil column alone (the example's layers, a 1 x 1 column, laminar sides) under the
   base record against the measured free-field channels, in FemoraX. Then the soil's parameters at low confinement (the
   thesis's measured shear-wave velocities, if reported; PressureDependMultiYield's reference pressure and exponent) until
   the shallow soil's 1.7-2.2 times is understood. Every pile comparison rests on it.
2. *Then the bent with the corrected soil*, exact tie: how much of the gap to the measured bent is left.
3. *If a gap remains, a pile-soil interface with gap and slip* (FemoraX's own; a deviation). Two candidates, both
   without a penalty in the explicit step:
   (a) kinematic contact at OpenSees' interface points (the same points and mortar weights as the exact tie): each
   explicit step predicts the motion without the tie, then each pile's block (its beam DOFs and the soil DOFs it follows,
   the mass blocks that exist) enforces the tie only at the points in compression and below the friction limit
   (Coulomb, the sand's friction angle, the normal stress of the soil there), released elsewhere: explicit codes'
   forward-increment Lagrange multipliers (Carpenter, Taylor & Katona 1991), an active set per step;
   (b) FemoraX's measured spring ("Embedded piles") with a slider for sand: its table needs the soil's stresses at the
   switch to plastic (the approved, unbuilt plan "The interface from the model's own stresses"), and it adds the
   flexibility only on coarse bricks, not the gap.
   Recommended: (a); its verification: a pile pulled out of and pushed into elastic soil with friction against closed
   forms, a laterally loaded pile with a gap behind it against a fine solid model with contact (to be found: FemoraX has
   no solid contact), then the bent.

## PML: OpenSees' element PML, implicit and explicit (goal set by the user, 2026-12-19; schema 1.20)

**What Femora writes** (its absorbing layer, `PML3DElement`): `element PML <tag> <8 nodes> <matTag> <thick> Box XC YC
ZC L W H -Newmark 0.5 0.25 1/12 1/48 -m 2 -R 1e-8`, the layer's nodes with 9 DOFs (the three displacements, then the
time integrals S of the six stresses), tied to the soil's interface nodes by `equalDOF 1 2 3`, the outer faces fixed in
all 9 DOFs, a Rayleigh region on the layer. OpenSees runs it as PML3DVISCOUS (W. Zhang, E. Taciroglu, A. Pakzad,
P. Arduino; Fathi, Poursartip and Kallivokas' hybrid displacement-stress PML, symmetric form, with Rayleigh damping in
the layer): `M d'' + C d' + K d + G dbar + H dbarbar = f`, d = [u; S], the matrices of `pml_3d.f` (27 Gauss points) and
OpenSees' extended Newmark (gamma, beta, eta, keisi) for the two time integrals.

**Decided with the user (2026-12-19):** implicit stages identical to OpenSees (the reference); explicit stages are the
main deliverable (FemoraX's production solver), with a scheme of FemoraX's own, verified against the implicit run, a
large-domain reference and long runs; OpenSees' bugs fixed and recorded (docs/deviations.md, "PML3DVISCOUS"; the user
may report them upstream); schema 1.20 as approved (`schema/v0/README.md` 3.4.4); Femora's export of the element; then
Femora's two pile examples with PML run on FemoraX.

**OpenSees' errors found reading and running it (955ceb0):** (1) the Box mesh type's element centre is computed in a
commented-out block, so every element is classified as if its centre were the origin: for Femora's boxes no element
stretches at all (shown by a run: OpenSees' Box run equals its run without stretching bit for bit); (2) `int c5`
truncates dt^4 keisi to 0; (3) `commitState` never commits ubarbar; (4) for m >= 3 `pml_3d.f` sets up 27 points and
loops over 64 (37 unset: it integrates with 27); (5) the 27-point constants are single precision. (2) and (3) act only
through H = alphaM M_d.

**The element** (`physics/elements/pml_3d.hpp`, `Pml3d`): 8 nodes x 9 DOFs, one "point" whose state is the committed
u, v, a, dbar, dbarbar (360 doubles a buffer); the matrices applied point by point without forming them (`combine`; the
test-only `form_matrices` forms them for the comparison with OpenSees' own); an ElasticIsotropic layer only (as
OpenSees); alpha = alphaM, beta = max(betaK, betaK0, betaKc) of the element's region.
- *Implicit* (phase 0 of `StepContext::pml_phase`): the force K d + C d' + G dbar + H dbarbar at the trial state, dbar
  and dbarbar from the committed state and the trial acceleration (Newmark's relation with the element's own beta), the
  operator cK (K + eta dt / beta G + keisi dt^2 / beta H) + cC C + cM M through the element-operator path (GMRES: the
  matrices are not symmetric as a whole).
- *Explicit* (ExplicitDifference only; `exec/pml_explicit.{hpp,cpp}`): a staggered scheme. u at the steps t(n), its
  velocity at t(n + 1/2); S at t(n + 1/2), sigma = S' at t(n). Every mass-like matrix (M_x, N_x) lumped by row sums,
  the A matrices consistent. Each step: (i) the displacement equations' predictor (the stress equations skipped); (ii)
  phase 2, the PML elements alone (`compute_subset`): the stress rows f_S = N_b sigma^n + N_c S^{n+1/2} + N_d
  Sbar^{n+1/2} - A_e^T v^{n+1/2} - A_p^T u^{n+1/2} - A_w^T ubar^{n+1/2}, then per node sigma' = -((W_a + dt/2 W_b) C)^-1
  f_S (a 6 x 6 block, fixed DOFs removed), sigma += dt sigma', S += dt sigma; (iii) phase 1, the full force: the PML
  displacement rows from S^{n+1}, the lagged beta A_eu sigma', ubar, ubarbar and Sbar by the trapezoidal rule; (iv) the
  corrector with m + dt/2 rho (W_b + alpha W_a) on the PML's displacement equations. In the regular domain it is
  ExplicitDifference itself; the layer's attenuation enters through the trapezoidal terms only, so the stable step is
  the soil's (the StdBrick bound of the layer's nodes, betaK = max beta). Lumping only M_a and N_a (consistent M_b ..
  M_d against the lumped left-hand side) gave growing modes (e-fold in about 15 ms in a 3-layer box at any step); a
  nodal quadrature of the lumped matrices (the stretch at the nodes) was no better. Refused with a message: CentralDifference,
  local time stepping, a stress DOF tied to another DOF (several processes until 2026-12-27: "Every part of a model on
  several processes").

**Plain patterns take Path series** (needed for the tests' Ricker force; `GroundMotions`, OpenSees' PathSeries and
PathTimeSeries on the host).

**Verification (2026-12-19, Vista gg, CPU):**
- Matrices: OpenSees' own matrices through a reference driver (`tests/reference/drivers/pml_element.cpp`, six elements:
  faces, edges, corners, skewed, damped, m = 3) within 1e-13 with OpenSees' rule; the matrix-free products against the
  formed matrices; symmetry, rigid motion, the lumped weights (`test_pml_3d`).
- Implicit against OpenSees (Lamb's problem, a vertical Ricker force on a soil box, `tests/system/pml/make_pml_box.py`):
  without mass-proportional damping in the layer within 1.1e-8 of the peak (a 4 x 4 x 3 m box, 100 steps; an 8 x 8 x 8 m
  box, 200 steps), with Femora's 10 % within 1.1e-5 and 5.8e-6 (OpenSees' ubarbar errors).
- Explicit against a box 19 times wider without a layer (10 Hz, 1 m elements, a layer of 3 elements, 0.4 s): within
  0.061 / 0.103 / 0.015 of each response's peak in the three thirds of the run, the implicit consistent layer on the
  same lumped soil 0.044 / 0.117 / 0.017, the box without a layer 0.39 / 1.12 / 0.92; Box and General give the same bits. At 25 Hz (3 elements per
  shortest wavelength) the lumped layer reflects more (0.11 / 0.56 / 0.27 against 0.04 / 0.21 / 0.19), and the implicit
  layer lumped the same way gives the explicit run within 7e-4: the lumping, not the scheme. More layers help at 25 Hz
  (5: 0.08 / 0.46 / 0.25; 8: 0.06 / 0.33 / 0.25).
- Long runs: 30,000 steps with and without damping, the motion dies out to 5e-8 of the peak (15 s) at 0.5 and 1 ms.
- `system.pml_vs_stored_opensees`: the three implicit cases against stored OpenSees runs, OpenSees' Box run against
  FemoraX's run without stretching, the explicit layer against the stored wide box, 12,000 undamped steps.
  The same numbers on the H200 (2026-12-19).
- Femora's two PML examples, explicit (their beams given a density of 2,400 kg/m3: an explicit stage needs mass on
  every free DOF). The dynamic pile (12 s; stable step 8.15e-5 s): against the same pile in a box 3 x 6 times as wide
  with the same PML, the pile head within 0.047 / 0.064 / 0.057 of the peak over 0-1 / 1-3 / 3-12 s, against 0.30 / 0.41 /
  0.40 for the 95 % Rayleigh layers and 0.51 / 1.07 / 1.11 for fixed faces; after 8 s the pile moves 0.09 mm (Rayleigh
  layers 1.09 mm, fixed faces 8.56 mm of an 8.6 mm peak). The two-pile bent (4 s): stable, its stable step 9.0e-6 s set
  by the cap's 0.16 m beams. A PML step costs about 4 times a Rayleigh-layer step there (no benchmark or tuning yet).

**The PML's precomputed operators (2026-12-19, the user: "we can optimize it a lot").** The layer is linear, so every
matrix of an element is constant: its force and its operator need only A_e, A_p, A_w (3 x 8 x 8 x 3 values), the lumped
weights (4 x 8) and the consistent mass-like blocks over rho (4 x 8 x 8): 864 doubles (6.9 KB) an element, built once by
`Pml3d::precompute` and applied by `compute_pre` and `operator_apply_pre` without Gauss points (`PrecomputedElement` in
`contracts.hpp`). A batch keeps them in its element-constants array when the geometry cache would be kept (the same memory
check, counted in its bytes); otherwise every evaluation builds them with the same function. Results move at rounding
only: the combination within 1e-14 of the Gauss-point one (`Pml3d.MatrixFreeEqualsTheMatrices`), the pile example's
displacements within 1.7e-11 of the peak over every point and step. `explicit_force_pml/20^3` (8,000 elements, a new
benchmark): on 72 Grace threads the stress pass 882 -> 171 us and the displacement pass 1,108 -> 260 us; on the H200 105
and 161 us after (nsys on the pile example: the PML kernel 368 -> 95 us a launch). The pile example's step: 24 Grace
threads 1.50 -> 0.93 ms, the H200 0.85 -> 0.30 ms (the 12 s run 138 -> 49 s).

**Gravity (2026-12-26, approved by the user).** The PML's equations describe waves and have no static form, so static stages
refused it and a model with its own weight could not have one. Now, in static stages (gravity and load steps, by relaxation
or Newton), a PML element is elastic soil: stdBrick's stiffness of the layer's material on the displacements, the stress
DOFs held at zero (`Pml3d::is_static`; 300 more kept values an element, read in static stages only). It carries the
ground beside it as ordinary elements would. When the first dynamic stage starts the solver keeps the layer's static force
(`InternalForce::begin_dynamic_pml`; `compute` adds it from then on) and measures the layer's motion from the displacement
at that moment, as staged construction does (`u_ref`): the layer absorbs what moves after gravity and never sees gravity
itself. A static stage after a dynamic one is refused. A PML element has no weight (OpenSees' has none, and the file
format gives it none); a model that wants the layer's weight gives it as nodal loads, an eighth of each element's weight a
node, which is a regular brick's own body force.
`system.pml_gravity` (tests/system/pml/gravity_check.sh; CPU): the settlement equals the one with bricks in the layer's place
within 2.4e-12 (relaxation) and 1.5e-12 (Newton); the motion since gravity equals the run without gravity within 4.4e-13
(explicit) and 3.4e-13 (Newmark) of its peak; without a load nothing moves (7.7e-12 of the settlement in 2,000 steps).
The same on the H200 (1.8e-12, 3.4e-13, 5.8e-12); `explicit_force_pml/20^3` keeps its time there (99 and 148 us).

## EmbeddedNodeContact: penalty contact of an embedded node (agreed with the user, 2026-12-19; schema 1.21)

The user's OpenSees element (pull request #1828, 326aaf6), which Femora's embedded-node interface writes with
`contact=True`: an embedded node (a block's surface node) against the host tetrahedron it lies in, a penalty
Mohr-Coulomb law (Kn in compression only, Kt, mu; stick, slip, separation), implicit with a numerical tangent or IMPL-EX.
Ported as `physics/elements/embedded_node_contact.hpp` (3-DOF nodes; 2D and 4- or 6-DOF nodes not yet): one point
whose state is the committed contact state (11 doubles), no mass, the force B^T sig, the operator B^T C B (the initial
operator OpenSees' diag(Kn, Kt, Kt) when the gap is closed), through the generic element-operator path as the pile
spring. IMPL-EX's commit-time correction is computed in each update and written as the trial state. Each element's
normal enters its parameter set (the reader splits a group's normals into distinct values). The stable step takes the
nodes' assembled lumped masses, shared among the contact elements on each node (`ASSEMBLED_MASS_IN_STEP`,
`InternalForce::set_assembled_masses`). Refused on several processes until 2026-12-27. Femora writes the elements as
`EmbeddedNodeContact` groups with each element's normal from its orient map. Verification and the open question of
contact rattling: docs/deviations.md ("EmbeddedNodeContact"), docs/todo.md 25.

## Tetrahedra: FourNodeTetrahedron and TenNodeTetrahedron (asked by the user, 2026-12-24)

**Why.** Shapes that bricks cannot mesh (piles through layers, pits, dams, foundations of any plan); mesh generators
make tetrahedra of anything.

**Ports of OpenSees 7c26b36** (`SRC/element/tetrahedron/`; not the 955ceb0 of the other ports: the 10-node element's
integration weights and its Jacobian on curved elements were fixed in October 2026). The 4-node element has linear shape
functions and one integration point, the 10-node one quadratic shape functions, straight or curved edges and four points.

**Shared code.** `physics/elements/solid_element.hpp`, `SolidElement<Shape, Mat>`, is what stdBrick had apart from its
shape functions: the force, the tangent, damping, mass, the operator's point functions, the stored geometry, the stable
step. A `Shape` gives nodes, points, shape functions and the lumping weights. `StdBrick<Mat>` is `SolidElement<Brick8Shape,
Mat>`, with the bits it had. So every nD material, Uniform damping, both thread layouts, the compacted path and the shared
geometry work for tetrahedra with no code of their own, and a later solid element (a 20-node brick, a wedge) is a `Shape`
and a registry line.

**Which one to use.** The 4-node element has one strain in the whole element: it locks where the soil deforms at constant
volume (undrained clay, plastic flow) and is too stiff in bending. The 10-node element is right for those; its cost is
four points an element and a smaller stable step (below).

**Mass.** Implicit stages with a consistent mass use OpenSees' (the stiffness' integration points: the total is exact, the
split between nodes approximate). Explicit stages, and `lumped`, use a lumped mass, which OpenSees does not have:
rho V / 4 a node for the 4-node element; Hinton, Rock and Zienkiewicz' (1976) for the 10-node one, the consistent mass'
diagonal scaled to the total, 1/36 at a corner and 4/27 at an edge node (its row sums are negative at the corners).
Frequency of the first mode of a box on rollers against the exact one: 4-node, 12 cells a side: OpenSees' mass 1.71 %,
an exactly integrated one 1.48 %, lumped 0.58 %; 10-node, 6 cells a side: 0.068 %, 0.057 %, -0.62 %.

**Is OpenSees' element right?** (asked by the user) Matching it bit for bit shows a faithful copy only, so its numbers were
checked against the definition, with shape functions and integration of our own (`tests/reference/independent/`):
- `tetrahedron_matrices.py`: the stiffness against the integral of B^T D B with 512 points: within 2.6e-15 for every element
  with straight edges. With strongly curved edges (the test's edge nodes) four points leave 1.2 to 1.8 % of the largest
  entry, and a four-point rule of our own gives OpenSees' numbers within 2.1e-15: the rule, not an error. The mass:
  the total exact, entries up to 38 % (4-node) and 28 % (10-node) of the largest from the exact integral's.
- `tetrahedron_meshes.py`: OpenSees run on distorted meshes with known answers, every boundary node given the exact motion:
  a constant strain is reproduced to 2e-16 by both elements, pure bending to 3e-16 by the 10-node one; the 4-node one is
  1.33, 0.42 and 0.14 % off in bending with 4, 8 and 16 cells a side. With curved edges the 10-node one misses the constant
  strain by 3.8e-5 and bending by 0.41 and 0.15 % (2 and 4 cells a side).

**Tests.** Against OpenSees (`TetrahedraReference`: 22 files, three shapes, two materials): force, tangent, initial tangent
and mass bit for bit, Rayleigh damping within 4.3e-15. Closed forms and patch tests on distorted meshes (`Tetrahedra`,
`Tet10Exactness`), whole runs (`TetrahedraRun`: a layered column under its weight, the stable step, explicit against
Newmark, VTKHDF), and the bricks' kernel tests run on tetrahedra too. An element turned inside out, which mesh generators
do write, stops the compile step with its tag.

**Speed.** What the profile showed on an H200 for a 4-node element was the gather (58 of 103 us), for a 10-node one its
stored geometry (992 bytes an element, read twice with a history material). Each change measured alone:
- *The gather's list in 32 bits.* Every equation adds its slots through a list of slot numbers, 64-bit until now: as much
  memory as the slots themselves. 32 bits hold 4.29 billion slots; a larger batch keeps the wide list (`SlotGather`). Every
  element gains, the bricks too (table).
- *Ten numbers a point, not 31* (`Tet10CornerPoint`). Every derivative of the 10 shape functions is a combination of the
  gradients of the four corner coordinates at the point, on curved edges too, and those add up to zero: nine numbers and
  the volume. The strain comes from the four corner sums of the displacements, a third of the arithmetic. The loops over the
  nodes are unrolled (`unrolled_for`): which corners an edge node lies between is then settled by the compiler; left as a
  loop the same code took 6.5 times longer. GPU builds only (`FEMORAX_GPU_BUILD`): a host keeps the values at the nodes and
  OpenSees' bits. The two agree within 4e-15 (`Tet10Corners`).
- *The implicit operator's mass after its stiffness.* Every node of every point asked whether there is a mass, which kind,
  and a consistent one summed the motion at the point anew for every node; now once a point, in a loop of its own, the
  same sums in the same order (`Elem::point_motion`). H200, constant and stored tangents, every element with a shape of its
  own: 10 nodes (lumped) 397 -> 357 and 458 -> 418 us, stdBrick (consistent) 77.4 -> 69.1 and 106 -> 98.0, stdBrick on a
  regular mesh 62.2 -> 53.3 and 94.7 -> 88.2; 4 nodes and SSPbrick unchanged.
- *Defaults of their own* ("Settings, defaults and auto-tune").

H200, us for one force evaluation, before and after; 384,000 elements (elastic, 64,000 bricks) and 162,000 (soils, 27,000
bricks), every element with a shape of its own / a regular mesh:

| | stdBrick | SSPbrick | 4 nodes | 10 nodes |
|---|---|---|---|---|
| elastic, own shapes | 81.8 -> 79.2 | 61.6 -> 59.2 | 103 -> 87.3 | 362 -> 261 |
| elastic, regular | 60.3 -> 56.3 | 38.1 -> 34.3 | 101 -> 83.3 | 289 -> 241 |
| PDMY step, own shapes | | 82.0 -> 80.5 | 209 -> 206 | 987 -> 947 |
| DruckerPrager step, own shapes | | | 91.1 -> 86.9 | 547 -> 400 |

The 32-bit list on 72 Grace cores, 384,000 elastic elements: 4 nodes 659 -> 633 us, 10 nodes 4,748 -> 4,111.

Tried and dropped: the ten numbers on hosts too (72 Grace cores, elastic: 13 % faster, for OpenSees' bits); a node's three
slots side by side (4 nodes 2 to 3 % faster, everything else slower), padded to four (slower); the gather's list interleaved
over 32 rows (elastic: 4 nodes 11 % faster, 10 nodes 5 to 6 % and bricks up to 4 % slower; soils the same); the
mass-proportional damping in a loop of its own in the explicit force too (no gain); the compacted path as ManzariDafalias'
default (162,000 elements with 10 nodes: 12 % faster while yielding, 9 and 15 % slower on reversal and unloading; in every
other element slower on all three).

**In the model file** (schema 1.23, approved by the user 2026-12-24 with the text as proposed): the element types
`FourNodeTetrahedron` and `TenNodeTetrahedron` (schema/v0/README.md 3.4), 14 fixtures, the Tcl converter
(`FourNodeTetrahedron`, `SSPtet`, `TenNodeTetrahedron`, `TenNodeTetrahedronStd`). `femorax check` finds an element turned
inside out, and with it a 10-node one with its edge nodes in VTK's order (of 224 random elements written that way none kept
a positive volume at its four points). `system.tetrahedra` (tests/system/tetrahedra/):
- *Against theory, for whole runs* (the user: do not always trust OpenSees). An elastic layer on a base that moves by a
  smooth pulse; the surface's exact motion is the sum of the wave's reflections. Explicit, 1.2 s, the largest error of the
  surface's motion, in cells of the height (a brick, or six tetrahedra):

  | cells | stdBrick, SSPbrick | 4 nodes | 10 nodes |
  |---|---|---|---|
  | 2 m | 36 % | 38 % | 7.4 % |
  | 1 m | 12.5 % | 13.4 % | 1.8 % |
  | 0.5 m | 3.1 % | 3.3 % | 0.44 % |

- *Against OpenSees 7c26b36.* Boxes of distorted elements, the 10-node ones curved, gravity then shaking: elastic, within
  2.5e-15 of the peak displacement and 1.5e-13 of the peak acceleration, the stresses of the VTKHDF file within 9e-16 (from
  OpenSees' element recorder). With yielding sand or clay within 5.5e-10 and 5.6e-8: as far as OpenSees' own runs lie apart
  when only its equation solver changes (docs/deviations.md).
- *Read in blocks and cut into pieces* (`femorax run --distributed`, `parallel.distributed_tetrahedra_{2,3}`): the layer on
  2 and 3 processes moves as on one within 2.1e-15.

**Which element for which ground.** On an H200 a 4-node mesh costs what stdBrick costs a step (87 against 79 us for the same
nodes, elastic) at 0.67 of its stable step, and is no more accurate: 1.7 times the cost of a second of shaking for the same
answer, and it locks in undrained soil. A 10-node mesh in cells twice as large has about the nodes of the brick mesh and 0.63 of
its stable step, and is more accurate (2 m cells 7.4 %, 1 m bricks 12.5 %); scaled from the measured 261 us for 384,000
elements it costs about 0.65 of stdBrick's second of shaking (not measured at that size). So: bricks where the ground takes
them, SSPbrick first; 10-node tetrahedra where it does not; 4-node ones only to fill.

**Not yet.** Embedded nodes hosted by a tetrahedron, piles in tetrahedra, H5DRM layers of tetrahedra (untested), Femora's
elements and meshes.

## Shells: FourNodeShell and ThreeNodeShell (plan approved by the user, 2026-12-24)

**Decided with the user (2026-12-24).** The order below, elastic sections first; FemoraX's names say what the elements are,
as its tetrahedra's do: **FourNodeShell** (OpenSees' ASDShellQ4) and **ThreeNodeShell** (ASDShellT3). The sources name
OpenSees' elements and their authors; Femora keeps writing OpenSees' names in its Tcl.

**Why these two.** The user asked for shells for walls, slabs, tanks and tunnel linings in buildings on soil. OpenSees
has about ten shell elements; the ones by ASDEA (M. Petracca, G. Camata) are the current state of the art there:
ASDShellQ4 (4 nodes: MITC4 against shear locking, the AGQ6-I membrane with 4 internal modes, a drilling rotation, warped
shapes) and ASDShellT3 (3 nodes: MITC3 and the ANDeS membrane). Both have 6 DOFs a node, so walls and slabs meet beams
and columns without special ties, and both take the same sections. Read at OpenSees 7c26b36. The others there:

| Element | Nodes | What it is | Against it here |
|---|---|---|---|
| ShellMITC4 | 4 | the classic one, thick and thin plates | plain bilinear membrane (stiff in in-plane bending: walls); the drilling rotation held by a penalty stiffness |
| ShellMITC9 | 9 | the same with 9 nodes | the same penalty; a node inside each element, a mesh few tools make |
| ShellDKGQ, ShellDKGT | 4, 3 | discrete Kirchhoff bending, a good membrane with a true drilling rotation (GQ12, GT9) | thin plates only: no shear deformation (its shear B matrix is zero), so not for thick mats and linings |
| ShellNLDKGQ, ShellNLDKGT | 4, 3 | the same two with large displacements | the same; much used for collapse of shear-wall buildings with layered sections |
| ShellMITC4Thermal, ShellNLDKGQThermal, ShellNLDKGTThermal | 4, 4, 3 | fire | not needed |

**What Femora would write.** `element ASDShellQ4 tag i j k l secTag [-corotational] [-noeas] [-drillingStab s]
[-drillingNL] [-local x y z] [-damp tag]`, `element ASDShellT3 tag i j k secTag [...]`; `section
ElasticMembranePlateSection tag E nu h rho [Ep_mod]`; later `section LayeredShell`. Femora has no shell element or mesh
part yet: its side is a plan of its own.

**What the reading says for an explicit GPU solver.**
1. *Mass.* OpenSees gives a shell translational mass only. An explicit stage needs mass on every DOF ("Structures"), so
   FemoraX adds rotary inertia: the section's own, rho h^3 / 12, in implicit stages; in explicit ones scaled up so that
   the rotations do not set the step (Hughes, Cohen and Haroun 1978: at least the element's area over 8 in place of
   h^2 / 12), which every explicit shell code does and which leaves the motions a mesh can resolve unchanged. The drilling
   rotation takes the same value. The run summary names the scaling.
2. *The internal modes* of ASDShellQ4 (4 values an element, condensed out). OpenSees moves them from one Newton iterate
   to the next, so a result depends on the iterations; FemoraX's elements start every evaluation from the committed state
   (as the force-based beam does). With an elastic section the condensation is exact and both agree to rounding; with a
   yielding one the internal modes are iterated to balance from the committed state. State: 4 values and their matrices
   (about 230 doubles) an element, kept only with sections that can yield.
3. *The kernel.* 4 Gauss points of 8 resultants with a 24 x 24 stiffness: the elastic one costs about what a stdBrick
   does. The geometry (B matrices) is constant for small displacements and stored once per shape, as the bricks'.
4. *Layered sections* are fiber sections in another form: up to some 30 layers a point, each a plane-stress material
   (a 3D material with the stress across the layer condensed to zero, an inner iteration) or a smeared rebar layer (the
   uniaxial materials that exist). They reuse the fiber sections' thread layout. Concrete walls need ASDConcrete3D
   (plastic-damage with crack-band regularization), a port of its own.

**Steps (one commit each, each with its OpenSees comparison; the schema text asked before it is written).**
1. The section contract for shells (8 resultants) and ElasticMembranePlateSection.
2. ASDShellQ4, small displacements, elastic section: patch tests, rigid motion, OpenSees' element (force, stiffness,
   mass), the standard benchmarks (Scordelis-Lo roof, pinched cylinder, twisted beam, hemisphere), a plate's frequencies.
3. Its mass and stable step; kernels, implicit operator, explicit runs; the H200.
4. ASDShellT3 the same way.
5. Schema (element types, the section type), reader, converter, recorders (VTK_QUAD, VTK_TRIANGLE, section forces), a wall
   and slab building on soil against OpenSees.
6. The layered section with elastic layers and rebar, then ASDConcrete3D (a cyclic wall test).
7. Uniform damping; `-corotational` when a model needs it.
Steps 1 to 5 give elastic walls, slabs and linings; step 6 gives reinforced concrete that cracks and crushes.

Corotational kinematics are left for later, Femora's shell elements and its wall and slab mesh parts planned after step 3.

**Steps 1 and 2, and step 4's physics, done (2026-12-24).** `ShellSection` in `contracts.hpp` (the moments with the sign that
makes resultant times deformation the work; OpenSees' sections have the other one, and recorders write OpenSees'),
`physics/sections/elastic_shell_section.hpp`, `physics/elements/shell_element.hpp` (what the two share) with the shapes in
`four_node_shell.hpp` and `three_node_shell.hpp`.
- *The element keeps its stiffness* (`PrecomputedElement`), not its B matrices: with an elastic section it is linear. In the
  element's own axes the DOFs fall into two groups of 12 (9) that do not couple, (u, v, rz) and (w, rx, ry), so it keeps
  two packed matrices, the axes, the warpage and the nodes' areas: 170 doubles (103), against 300 (171) for the packed
  matrix in global axes; the force is about 330 multiply-adds and two rotations a node.
- *Against OpenSees 7c26b36* (reference driver `shell_element`: square, skew and warped quads, right and skew triangles,
  turned in space, a 0.2 m slab and a thin section with `Ep_mod` 0.35): force, stiffness, translational mass, Rayleigh
  damping forces and section resultants within 2.0e-15 of the largest value.
- *Against theory* (`test_shells`): rigid motion gives no force and the stiffness has exactly six rigid modes; constant
  strains and curvatures are exact on distorted meshes (1e-14 and 1e-12); a square plate's first four frequencies at
  16 x 16 within 1.1 % of Mindlin's, thin (h / a 0.01) and thick (0.1). The classic problems, displacement over the
  reference's, quads / triangles:

  | cells | Scordelis-Lo roof | pinched cylinder | hemisphere |
  |---|---|---|---|
  | 4 x 4 | 1.045 / 1.035 | 0.387 / 0.501 | 0.975 / 0.063 |
  | 8 x 8 | 1.005 / 1.006 | 0.754 / 0.794 | 0.987 / 0.397 |
  | 16 x 16 | 0.998 / 1.000 | 0.932 / 0.932 | 0.990 / 0.897 |
  | 32 x 32 | 0.997 / 0.998 | 0.989 / 0.986 | 0.994 / 0.990 |

  The beam twisted by 90 degrees (warped quads), 12 x 2 cells: 0.998 in plane and 1.002 out of plane (triangles 0.992,
  1.000). So quads are the element to use; triangles lock on coarse, thin, doubly curved shells (the hemisphere).
- *The rotary inertia of explicit stages* is the least that keeps the rotations from setting the step, found by a scan over
  shapes (eight quads, five triangles) and thicknesses: quads, the element's area A over 8 about the shell's own axes
  (Hughes, Cohen and Haroun) and A / 40 about its normal; triangles A / 12 and A / 2. The step is then the membrane's
  whatever the thickness: 0.91 L / c for a square of side L, 0.57 for its half (0.20 and 0.10 with the section's own
  inertia at h = 0.2 L), c the plane-stress wave speed. The normal's value matters: OpenSees' quad holds rotations about
  the normal that alternate from node to node with 1 % of its drilling stiffness, so with A / 8 there they swing at 0.046
  cs / L (17 Hz in a 1 m concrete mesh; with A / 40, 37 Hz), slow motions beside the real ones, which they do not touch
  (their share of translation is 0.00); the triangle's rotations are part of its membrane and stiff, and with A / 8 they
  cut its step to 0.40 L / c. What it costs: a simply supported thin plate's first frequency 3.4 % lower at 6 x 6 quads and
  0.8 % at 12 x 12 (triangles less); a clamped wall's first in-plane one 0.0 % at 16 x 16 (triangles 0.1 %).

**Step 3 (and 4) in the solver, done (2026-12-24, CPUs and the H200).** In memory (the schema is step 5):
`io::ElementType::FourNodeShell` and `ThreeNodeShell`, `io::ElasticShellSectionData`, the group's `shell.axis` (`-local`);
the registry's `ElasticShellSectionEntry` and `ShellEntry`. No kernel is new: the shells run through the kernels of the
elements that keep their operators (`PrecomputedElement`, the PML's).
- *One stiffness per shape.* The kept values depend on where the nodes lie relative to each other and on the section
  (`OPERATOR_PER_SHAPE`), so the bricks' shape table serves them: a wall of equal elements keeps one, a lining one for each
  position around its ring. Hosts share by shape too (solids share equal bits only there, to keep OpenSees'; the shells agree
  with OpenSees to rounding, not to the bit).
- *Two masses.* Implicit and static stages use the section's rotary inertia, explicit ones the larger one:
  `InternalForce::set_explicit_mass` switches the parameter sets on the device, and the masses that the compile step
  assembles, which only explicit stages read, take the larger one always. The run says so once.
- *Several processes.* A shell is cut as the soil is (a lining can be long); beams and braces stay in one piece with what
  they connect to (`io::is_member`).
- *Refused with a message:* Rayleigh stiffness damping on shells in explicit stages (as on beams), Uniform damping on
  shells, a beam's section in a shell and the other way round. Element output for shells: step 5.
- *Verified* (`test_shell_kernels`; a curved, distorted panel of two thicknesses unless said): the force in every kernel
  variant, the implicit operator, its diagonal and the ground motion's mass equal the host assembly (1e-12);
  CentralDifference within 1.4e-12 and Newmark within 5.1e-13 of the host recurrences' peaks under base shaking with
  damping; a simply supported plate (16 x 16) under a load put on at once: its deflection within 0.5 % and its period within
  0.8 % of Mindlin's plate, static, explicit and implicit, thin (h / a 0.02) and thick (0.1); a run at 0.999 of the
  element bound follows the one at half of it, one at twice the bound grows without limit.
- *Cost* (`explicit_force_shells/40^3`, `operator_{quad,tri}/40^3`; 72 Grace cores): 64,000 quads 169 us a force
  evaluation (225 when every shell keeps its own stiffness) and 190 us an operator application; 128,000 triangles 221
  (309) and 252 us. For scale, 64,000 displacement beams 104 us.
- *On the H200*, us, the first version and the tuned one (a wall of n^3 quads or 2 n^3 triangles):

  | | quads, 64,000 | triangles, 128,000 | quads, 262,144 | triangles, 524,288 |
  |---|---|---|---|---|
  | force | 34.9 -> 31.2 | 50.6 -> 48.2 | 106 -> 96 | 148 -> 129 |
  | implicit operator | 54.1 -> 45.9 | 80.4 -> 61.9 | 190 -> 150 | 277 -> 201 |

  For scale, 262,144 elastic SSPbricks: 111 us. Two changes. (i) Kernels of their own for the kept stiffness, which read
  neither the coordinates nor, in the operator, the displacements (`kKeptKernels`); not for the PML, whose kernel does less
  that way and takes longer (150 -> 188 us for 8,000 elements), so it keeps the one it had. (ii) The operator of every element that applies
  its own (beams, braces, shells, PML) gathers over the element's DOFs, a constant count, not over each node's, a number read
  at run time, which put the values on the thread's stack: 64,000 displacement beams 43.4 -> 37.3 us (from stored tangents
  69.6 -> 64.3), force beams from stored tangents 76.6 -> 74.2. What is left is memory: the force of the larger walls moves 2.8 TB/s, 78 % of
  the card's STREAM triad.

**Step 5 done (2026-12-25, schema 1.24 approved by the user with the text as proposed).** The element types `FourNodeShell` and
`ThreeNodeShell`, the section type `ElasticMembranePlate`, the VTKHDF response `shellForce8` (`schema/v0/README.md` 3.3.1, 3.4.6,
3.10); the reader (1.0 to 1.23 still read; shells without area or lying across their `local_axis` are invalid), 21 fixtures; files
read in blocks check each group's material or section too, which they did not. Recorders: one output kernel for members and shells
(`launch_output`). The converter reads `section ElasticMembranePlateSection` and `element ASDShellQ4 | ASDShellT3 [-local]`.
- `system.shells` (`tests/system/shells/`): a building of walls and slabs (80 quads, 32 triangles, skew cells, three sections) on a
  block of soil (192 stdBricks), loaded, then shaken, against OpenSees 7c26b36 with the shells' rotary inertia given as nodal masses:
  displacements and rotations within 3.3e-13 of their peaks, the roof's acceleration 1.6e-12, the section forces 3.5e-13 (H200: 1.6e-13,
  2.1e-12, 2.2e-13). Without those masses OpenSees' peaks move by 5e-4 (displacements) and 1e-3 (rotations).
- `parallel.shells_{2,3}`: the same building cut into pieces, the file read whole or in blocks: 8.5e-13 of one process, the same
  mesh in the VTKHDF file.

**Step 6, the layered section: the parts (2026-12-24).** (a) the section with elastic and bar layers; (b) the elements with
sections that have a history: the strain matrices kept per shape in place of the stiffness, the internal modes brought to
balance in every evaluation from the committed state (a predictor with the committed stiffness, corrected while they are out
of balance), a tangent stored per element for implicit stages; (c) ASDConcrete3D and its layer (the stress through the
thickness condensed to zero); (d) the kernels, lanes sharing the layers on GPUs; (e) the model file; (f) a wall under cyclic
load against OpenSees and a test.
- *(a) done, as physics (2026-12-24):* `physics/sections/layered_shell_section.hpp`, `LayeredShellSection<NL>` (OpenSees'
  LayeredShellFiberSection; NL the size class): each layer an elastic plate or bars at an angle with any of the uniaxial
  materials, chosen at run time as a fiber's. Against OpenSees 7c26b36 (reference driver `layered_shell_section`: five
  elastic layers, a wall with two unequal meshes of Steel02 bars, bars at 30 and -52.5 degrees; in-plane shear cycles,
  bending, a random walk of the eight deformations, with commits and thrown-away trials): every resultant and every
  stiffness entry bit for bit. Against theory: equal elastic layers are ElasticShellSection (the bending less 1 / n^2, one
  point a layer), bars carry their yield force along their direction, the stiffness is the resultants' derivative. FemoraX's
  own: the shear correction 5/6, which OpenSees' layered section leaves out (docs/deviations.md, "Shells").
- *(b) done, as physics (2026-12-25):* `physics/elements/inelastic_shell_element.hpp`, `InelasticShellElement<Shape, Sec>`:
  `FourNodeShell<Sec>` and `ThreeNodeShell<Sec>` are it for a section with a history and the elastic form (`ShellElement`)
  otherwise; the two share the Shapes, the masses and the DOF groups (`ShellBase`). Kept per shape: the strain matrices in the
  section's axes (499 values a quad, 233 a triangle). State beside the layers': the quad's internal modes q = q0 + M d (their
  condensation M, 4 x 24, at the committed state, and q0 with what was still out of balance there), spread over the points. An
  evaluation predicts q from the committed state and corrects it while Bq^T s is above 1e-9 of its terms (at most 24 passes);
  the force is (B + Bq M)^T s, so what is left enters it to second order. Checks: with an elastic section it is the elastic
  form (force, tangent, each damping term, operator, masses, stable step; 1e-13). Against OpenSees 7c26b36 with a
  LayeredShell section whose bars yield (reference driver `layered_shell_element`: a skew and a warped quad, a skew triangle,
  bars along and across the shell, 60 steps of growing cycles): triangles to rounding (force 1.2e-15), quads within 2.8e-12
  in the force and 3e-11 in the points' resultants (1.8e-15 and 1.8e-13 with the balance at 1e-13). A yielded patch of
  distorted cells carries the closed form's force; the tangent is the force's derivative; lanes sharing the layers give the
  same bits. Found on the way: in Newton's call order OpenSees never balances the quad's modes (docs/deviations.md, "Shells").
- *(c) done, as physics (2026-12-25):* `physics/materials/plastic_damage_concrete.hpp`, `PlasticDamageConcrete` (OpenSees'
  ASDConcrete3D: cracking, crushing, permanent strains, cracks that close; the tension and compression laws given by points or
  made from the strength, and stretched to the element's size so that the fracture energy does not depend on the mesh:
  `compile/concrete_laws.hpp`), and its layer, whose stress through the thickness is zero (OpenSees' PlateFiberMaterial). At
  most two concretes a section; 10 doubles a layer. Checks: the laws are OpenSees'; the 3D material along 12 strain paths
  within 1.7e-10 of the stress (OpenSees' own 1e-8 absolute limit for the principal directions); the layered wall within
  1.0e-9 of the resultants; whole elements over 600 steps of growing cycles (skew and warped quads 6.3e-9 in the force, a skew
  triangle 9.6e-10). Against theory: uniaxial closed forms, the energy of a crack for four element sizes, a cracked patch of
  distorted cells that carries its law's force, a layer that unloads along its committed stiffness.
  *The two iterations, as first built* (faster ones under (d)). (1) The strain through the thickness: from the committed one, the secant stiffness first, then the slope
  between the last two values, and once the solution is bracketed the regula falsi, started from the end where the crack is
  closed (that side is up to a hundred times stiffer, and the plain rule took up to 40 passes there): 5.4 to 8.3 passes a layer
  on average, 24 at most. (2) The quad's modes: with the secant stiffness that concrete returns a pass gains little (33 to 41
  on average); corrected by what each step did to the residual (Broyden's method) 8 to 12, and as few as before with bars.
  A layer that softens much in one step can be without stress through its thickness at three strains: the driver therefore
  takes ten commits between two compared steps.
- *(d) done (2026-12-25):* the kernels, in memory (`io::LayeredShellSectionData`; no file can name the section before (e)). The
  registry's `LayeredShellSectionEntry<NL>` for at most 16 and at most 32 layers; `check_supported` refuses more, more than eight
  materials or two concretes, and Uniform damping. A concrete whose fracture energy belongs to a size of element is fitted in the
  compile step to each element's own (`crack_band`: the least distance between two nodes, half of it for quads, as OpenSees):
  one parameter set per size, sizes within 1e-9 of each other as one. The force: one thread per shell, or a team per shell
  whose vector lanes share the layers (`ForceSettings::fibers`, as fiber beams); implicit stages store the section stiffnesses
  at the points and the modes' condensation, of the current and the committed state (704 doubles a quad, 384 a triangle), with
  GMRES (concrete's stiffness is not symmetric). The stable step is the untouched section's, formed once. Checks
  (`test_layered_shell_kernels`: a curved, distorted panel, reinforced concrete below, plates with yielding bars above, taken
  into cracking and back): the force in every kernel variant is the elements' own on the host, on CPUs within 2e-16 and with the
  same bits in every layout, on the H200 within 2.2e-9 (quads, whose modes are balanced to 1e-9) and 2.3e-14; the section forces; the
  operator and its diagonal within 3e-15; explicit and Newmark runs within 4e-12 and 5e-15 of host recurrences (H200 the same).
- *(d), made faster (2026-12-25).* A cracked quad's evaluation updated each concrete layer about 45 times: some 10 passes over
  its internal modes, each with 5 to 8 passes over the strain through the layer's thickness, both led by the secant stiffness,
  which says little about where the balance lies. Now both are Newton's method with the stress's own derivative
  (`PlasticDamageConcrete::tangent`: how the principal stresses' weights, the two laws and the principal directions change
  with the strain; checked against differences of the stress). What a section reports to implicit stages and damping stays
  OpenSees' secant stiffness (`SectionStiffness`, `section_update_for` in `contracts.hpp`: none, the derivative or the reported
  one, chosen at compile time, so an explicit force forms no stiffness it does not use). A search through the thickness starts
  from the strain that the last pass over the modes found; the laws keep their slopes; what depends on the committed state
  alone is formed once a layer.
  A layer without transverse shear needs no search: its stress through the thickness is zero where the effective stress there
  is, a closed form (2.1 to 2.6 passes a layer before, 1 now); a search that leaves the range of the strains it started from
  stops (it once ran to a strain of 1e12 and gave a force that is no number).
  *What the quad's modes need beyond Newton's method.* Cracking concrete softens, so the modes' stiffness can vanish or turn
  negative, and a plain Newton step then jumps anywhere: in a benchmark of coarse steps a few of 1,000 quads ran away and set
  the time of the whole kernel (1.3 s). And where a crack opens on one side of a shell the modes have several balances, stable
  ones and unstable ones between them. Kept, each found with 2,000 quads taken through random paths far past cracking, in 60
  steps (3e-5 in strain each) or, for 400 of them, in 600 as an explicit run would:
  (1) the search only goes downhill: the stiffness is factored as L D U and the sizes of the pivots are used, which is
  Newton's step where it is positive (`downhill_inverse`).
  (2) No step strains the shell by more than 0.3 of what it is strained already. (3) After five passes a step that overshoots
  is taken back to where the residual along it crosses zero. (4) The modes are in balance when the next step would do less than
  1e-18 of the shell's work, not when each is small against its own terms, which are rounding in a uniform strain.
  With (3), (4) and a limit on a step's work alone 474 of the 120,000 coarse steps end out of balance and 431 in an unstable one, and of the 240,000 fine
  ones 19 and 323; with (1) 99 and 62, 89 and 1; with (2) too 9 and 5, and none of the fine ones.
  Tried and dropped: a line search from the second pass on, which cost the H200 more than the derivative had gained (a second
  stiffness in the code slowed uncracked shells from 0.69 to 1.73 ms); that limit on a step's work, which (2) replaces.
  *A quad's own state is 4 values, not 101.* An evaluation starts from where the modes were committed plus what an untouched
  section's modes would follow (M, kept per shape). It started with the cracked section's M, a 4 x 24 matrix in the state,
  which costs its reading and writing and is a worse guess where the stiffness is almost gone.
  `explicit_force_layered_shells` (8,000 quads or 16,000 triangles, then 1,000 and 2,000, of eight concrete and four bar
  layers, a step of 1 % beyond the committed state), ms, before and after:

  | shells | 72 Grace cores: uncracked | cracked | closing | H200: uncracked | cracked | closing |
  |---|---|---|---|---|---|---|
  | 8,000 quads | 3.59 -> 2.45 | 70.2 -> 17.5 | 56.4 -> 15.9 | 0.84 -> 0.58 | 30.4 -> 6.11 | 19.2 -> 4.74 |
  | 16,000 triangles | 5.60 -> 3.24 | 14.7 -> 10.5 | 13.1 -> 9.24 | 0.85 -> 0.80 | 3.33 -> 2.22 | 3.42 -> 2.05 |
  | 1,000 quads | 0.47 -> 0.32 | 10.2 -> 2.40 | 7.17 -> 2.01 | 0.65 -> 0.40 | 7.60 -> 1.89 | 5.35 -> 1.58 |
  | 2,000 triangles | 0.67 -> 0.40 | 1.71 -> 1.26 | 1.58 -> 1.12 | 0.82 -> 0.19 | 2.56 -> 0.53 | 2.37 -> 0.48 |

  On the H200 the layout is the one a run takes: a thread per shell for the large meshes, a team per shell for the small ones.
  That choice was the beams' rule (80 elements a layer of the size class); measured for shells it is 128 for quads and 512 for
  triangles (`fiber_lanes_share`), so 2,000 triangles now take the team, 3 to 4 times faster. (256 for quads since 2026-12-27, when
  these kernels became faster once more: "Cables, links and yielding steel", "Speed".)
- *(e) done (2026-12-25, schema 1.25 approved by the user with the text as proposed):* the section type `LayeredShell` and the
  layer materials `PlasticDamageConcrete` and `SmearedRebar` (`schema/v0/README.md` 3.3 to 3.3.3); the reader (1.0 to 1.24 still
  read), 28 fixtures; files read in blocks; the converter reads `nDMaterial ASDConcrete3D` (laws by points or from `-fc` and
  `-ft`), `PlateRebar`, `PlateFiber` around concrete and `section LayeredShell`, and refuses `-implex`, `-crackPlanes`, `-eta`
  and `-tangent` by name.
- *(f) done (2026-12-25):* `system.shell_walls` (`tests/system/shells/`): two reinforced concrete walls, 1.2 x 2.4 m, of quads and
  of triangles, under their load and one cycle of a sideways push as a dynamic stage: cracks on both sides, cracks that close,
  bars at 1.2 to 1.5 of their yield strain. Against a stored run of OpenSees 7c26b36, both with Newmark at 1 ms and
  ModifiedNewton with the initial stiffness: the triangles' displacements within 2.5e-7 of the peak over the whole run, the
  quads' within 4.4e-7 to 0.31 s. There one quad's modes have several stable balances, the two programs take different ones, and
  the walls end 2.4 % apart. Past cracking a step of 1 ms has several answers for the wall as well: Newton's method with the
  current stiffness finds another one for the triangles, 1 % away. Explicit runs with steps from 2e-5 down to 5e-6 s, which
  follow the cracks as they open, stay within 1 % (quads) and 5 % (triangles) of each other; both programs' implicit runs are
  3 to 6 % from them, OpenSees' quads a little nearer (3.1 % against 4.6 %). The explicit stage (20,000 steps) takes 2.9 s on 8 Grace cores,
  OpenSees' whole run 173 s on one.
  `parallel.shell_walls_{2,3}`: the first push, explicit, on two and three processes, the file read whole or in blocks: within
  2.5e-13 of one process.
  *What it asks of an implicit run.* A static push of these walls past cracking does not converge with GMRES(30) and Jacobi
  (dynamic relaxation does), and Newton's method with the secant stiffness takes 53 iterations a step in the dynamic one, 189
  with the initial stiffness; loose linear solves (1e-3) are enough for both.
  *`-crackPlanes`, OpenSees' memory of each crack's direction, left out of FemoraX.* OpenSees with 4 planes per 90 degrees on
  such walls: no difference until they crack, 0.2 % of the peak by 0.48 s of two cycles; there, and at 0.09 s of the walls above,
  its solver stops converging, so no whole cycle could be compared.

**Step 7, Uniform damping, done (2026-12-25).** `UniformDampedShellSection<Sec, NF>` (`physics/damping/uniform_damped_shell.hpp`)
marks a section as damped, the elastic and the layered one; the element keeps the filters and applies them to its internal nodal
forces.
- *Why the nodal forces.* OpenSees filters the eight resultants at every point. The filters are linear, with the same
  coefficients at every point, and the nodal forces are sums of the resultants with constant weights, so filtering these is the
  same element. The last node's follow from the others by equilibrium: 18 values for a quad and 12 for a triangle in place of 32
  and 24. The quad's internal modes stay in balance without a term of their own (where Bq^T s is zero at all times, so is what the
  filters make of it).
- *State:* each value now, the value when the damping started to act, and one per filter: (NF + 2) 18 doubles a quad, 180 with the
  8 filters of the only size class. OpenSees' recursion for the damping force follows from the filters' own states and need not be
  kept.
- *The rest of the element:* the stiffness, the operator and damping by the current stiffness times the filters' multiplier; the
  stable step with its limit for a small step; section forces recorded without the damping, as OpenSees does.
- *Checks.* Single elements against OpenSees 7c26b36 (elastic, bars that yield, concrete that cracks; static steps, damped ones,
  the damping switched off again). Through the kernels: within 2.1e-16 of the elements' own forces, the same bits in every layout
  on CPUs; explicit and Newmark runs within 1.1e-12 and 2.1e-14 of host recurrences. A plate's free vibration dies out at 5.15 %
  where 5 % is asked (what the filters give at its frequency) and keeps its frequency within 0.13 %. The wall-and-slab building of
  `system.shells` with damped shells against OpenSees (`system.damped_shells`): with the triangles damped within 4.3e-12 of the
  peaks, with the quads too within 1.6e-4, because FemoraX damps their drilling stiffness and OpenSees does not (docs/deviations.md).
  On two and three processes (`parallel.damped_shells_{2,3}`, explicit) the displacements are those of one within 4e-14 and the
  accelerations within 1.5e-10 (the forces' rounding over the masses).
- *Cost* (`explicit_force_shells/40^3/{quad,tri}[_uniform]`, `explicit_force_layered_shells/...[_uniform]_{flat,team}`), us for one
  force evaluation, without -> with damping (5 % over 0.5-20 Hz: 5 filters). As first built the 64,000 elastic quads took 163 us on
  the H200 with it: every value was read just before its use, so a thread waited for its memory 126 times. Now a filter's values
  are read together, in unrolled loops, and lie side by side in memory:

  | shells | H200 | with damping, first version | now | 72 Grace cores | first version | now |
  |---|---|---|---|---|---|---|
  | 64,000 elastic quads | 30 | 163 | 83 | 164 | 888 | 441 |
  | 128,000 elastic triangles | 47 | 216 | 100 | 214 | 1,258 | 744 |
  | 8,000 quads of concrete and bars, before cracking | 579 | 680 | 680 | 2,439 | 2,480 | 2,471 |
  | the same, cracked | 6,094 | 6,386 | 6,418 | 17,438 | 17,485 | 17,470 |
  | 16,000 triangles, before cracking | 797 | 828 | 820 | 3,223 | 3,273 | 3,272 |
  | the same, cracked | 2,207 | 2,226 | 2,224 | 10,410 | 10,511 | 10,453 |

  What is left for the elastic ones is the filters' memory (126 doubles read and written a quad): 53 us at 2.3 TB/s on the H200, and
  490 GB/s on the CPU.
  Concrete shells pay 1 to 17 % there and at most 2 % on CPUs.
- *Found by the new tests:* a model of damped elastic shells alone stopped in implicit stages, asked for stored tangents it does
  not need (`InternalForce::has_stored_tangents` looked at their size, which is zero for elements that keep their stiffness).

## Cables, links and yielding steel (asked by the user, 2026-12-27; the safe parts first)

**Why.** Suspension bridges, tie-downs, dampers and sliding bearings, steel towers whose plates yield. The user's condition:
"explicit without reducing the time step". So three parts now, and gaps and stops, viscous dampers and bolts that break wait
for a decision.

**Cable** (`physics/elements/cable_3d.hpp`, the geometry of OpenSees' `corotTruss`): a straight piece between two nodes that moves
and turns without limit, carries tension only (or both signs with `compression`), and may start under tension:
N = T0 + (EA + T0)(Ln - Lo) / Lo, Lo and Ln the distance between its nodes in the model and as displaced. T0 is the tension in the
model's own geometry; a piece of unstretched length L has T0 = EA (Lo / L - 1), negative when it is longer than Lo and hangs loose. No
state. km = (EA + T0) / Lo is at least its tangent in every direction at every displacement, so the stable step found at the start of
a stage holds for all of it. A cable that goes slack and snaps tight again and again gains energy when the step is large for it (1.09
times in 50,000 steps at a tenth of its own limit, growth without end above about a fifth): the run warns when a tension-only cable's own limit
is less than five times the step.

**Link** (`physics/elements/link_3d.hpp`, OpenSees' `twoNodeLink`): up to six springs between two nodes, each a uniaxial law along
one local direction, acting at a chosen place between the nodes, so its end forces balance in force and moment for any axes.
The laws: Elastic, ElasticPP (friction and slip), Steel01, Steel02, Hardening (yielding dampers, bearings). These are stiffest when
untouched, which the time step rests on; laws that open and close (ENT, the concretes) are refused.

**PlasticSteel** (`physics/materials/plastic_steel.hpp`, OpenSees' `J2PlateFibre`): von Mises steel with isotropic and kinematic hardening
as a layer of the section LayeredShell. Its elastic stiffness is its largest: no smaller step.

**The time step.** A link has no mass, so it is stable or not by the masses of its nodes: its own limit takes their assembled masses, shared
equally among the links on them. Two parts of a model that act on the same masses add their limits as
1 / dt^2 <= 1 / rest^2 + 1 / links^2. A dynamic purpose step does not let links shorten it: when the links' limit is less than three times
the rest's, the run stops and says which link it is and how much softer it must be; above that the limit with them is at least 0.949 of the one
without, so the step at the safety factor 0.9 is the rest's own. A detailed step (its dt given) is checked against the limit of both together. A
model of links and masses alone takes the links' limit.

**In the solver** (`io::ElementType::Cable`, `Link`, `io::PlasticSteelData`): one parameter set for each different tension of a group; nodes with 3 or 6 DOFs. A node between cables alone has no rotational stiffness: use 3 DOFs, or hold its
rotations. Refused with a message: Rayleigh stiffness damping on cables in explicit stages (as on beams; a link has no damping of its own),
Uniform damping on both, local time stepping.

**In the model file** (schema 1.26, approved by the user 2026-12-27 with the text as proposed; `schema/v0/README.md` 3.3, 3.4.7, 3.4.8, 3.10): the
element groups `Cable` and `Link`, the layer material `PlasticSteel`, the end forces of both elements in `force3D` and `localForce3D`; the reader
(1.0 to 1.25 still read; files read in blocks), 42 fixtures. The converter reads `corotTruss` with an Elastic or elastic-perfectly-plastic law
inside `InitStrainMaterial` or `InitStressMaterial`, `twoNodeLink` and `J2PlateFibre`. OpenSees refers a stressed bar's strain to its stressed
length, so its stiffness is EA + T0 and the converter takes T0 off.

**Gravity by dynamic relaxation with cables.** Three changes, only for models with cables. (i) A cable's stiffness turns with it, so the
pseudo mass is scaled with km in every direction (`OperatorCoefficients::stiffest`): stable wherever it goes, loose cables included. (ii) That
mass is EA / T too heavy for its sideways motion, so its swings are sqrt(EA / T) slower, and a stall is judged after 20 times as many pseudo
steps. (iii) Cables that carry the loads in the model's geometry leave an unbalanced force of rounding only at the start, so the reference
force takes the applied loads too, or the cables' tension when there are none.

**Verification** (`test_cable_3d`, `test_link_3d`, `test_plastic_steel`, `test_cable_link_kernels`, `test_layered_shell_kernels`):
- Against OpenSees 7c26b36: cables 6.9e-14, links 1.9e-15, layered steel sections 3.5e-15, triangles of steel plates 1.1e-14 and quads 2.1e-11
  in the force (docs/deviations.md: two flaws of `J2PlateFibre`).
- Through the kernels: nets of cables, some slack, and of links that slip and yield, on 3- and 6-DOF nodes: the force within 2e-16 of the
  elements' own in every kernel variant, the operator within 4e-16; explicit and Newmark runs within 1e-11 and 4e-14 of host recurrences;
  panels of yielding steel shells within 3e-12.
- Against theory: a cable of 40 pieces, let go from the straight line between its ends, settles within 5.4 mm of the elastic catenary (sag 17.6 m;
  20 pieces 21.6 mm: second order); a block sliding on friction; a suspension bridge of 200 m whose dead load is in balance stays where
  it is under gravity, and its first antisymmetric mode has 0.24455 Hz where the theory of a cable that does not stretch gives 0.24461.

- Whole models: `system.cable_link` (`tests/system/cable_link/`): a panel of yielding steel plates held by four stays, a block of 40 t on dampers
  and bearings, a cable bridge whose hangers go slack and tight, loaded, then shaken for 1 s. Against a stored run of OpenSees 7c26b36 (Newmark):
  panel, block and links within 2.2e-13 of their peaks, the bridge and the cables' tension within 3.6e-10; the H200 the same. Explicit against Newmark
  with a fine step: 1e-3. A net that flaps harder is not a test: with loads half as large again OpenSees' own runs with two equation solvers end
  1e-4 of the peak apart. `parallel.cable_link_{2,3}`: on two and three
  processes, the file read whole or in blocks, within 2.4e-14 of one process.

**Speed** (asked by the user, 2026-12-27: "optimize the elements or material you added aggressively"; each change measured alone).
One force evaluation, us, before and after:

| | H200 | 72 Grace cores |
|---|---|---|
| 64,000 cables, 3 and 6 DOFs a node | 13.7, 16.1 | 43.5, 56.3 |
| 64,000 links, 3 springs | 19.0 -> 15.6 | 58.6 -> 43.4 |
| 64,000 links, 6 springs | 43.2 -> 20.4 | 121.7 -> 65.0 |
| 64,000 steel quads (8 layers), elastic | 981 -> 78 | 2,805 -> 381 |
| the same, yielding | 2,860 -> 760 | 16,805 -> 8,362 |
| the same, unloading | 983 -> 242 | 2,804 -> 1,444 |
| 128,000 steel triangles, elastic | 873 -> 96 | 1,827 -> 438 |
| the same, yielding | 831 -> 335 | 5,405 -> 4,848 |
| the same, unloading | 881 -> 240 | 1,732 -> 1,117 |
| 1,000 steel quads, elastic / yielding / unloading | 40 / 271 / 136 -> 26 / 261 / 74 | 63 / 292 / 62 -> 26 / 157 / 41 |

- *Cables* cost little more than their launches (1,000 of them 11.5 us).
- *Links* turn the nodes' relative motion into the local axes and the springs' force and moment back, in place of a 6 x 12 matrix; only
  the five laws that a link takes are in the kernel, and an elastic spring keeps no state.
- *A steel plate that has never yielded* needs no layer: its stress is linear over the thickness, so the lowest or the highest layer yields
  first; those are checked, and the resultants come from the section's stiffness (`LayeredShellSection::untouched`).
- *Steel's history* is written when it changes only (state value 6 counts its plastic steps), and the return to the yield surface makes one
  division a pass.
- *The quad's internal modes start from where the last step led* (`dq0` in the state): 2.0 passes a plastic step, not 3; with concrete 1 to
  30 % fewer. The balance is three times tighter for it (kBalance 3e-10, no more passes). Their search takes the derivative of the three
  membrane forces only, 9 values a point, not 24.
- *Two memory orders on a GPU* (memory contract, rule 2). Shells and fiber beams kept each point's state in one piece, which suits a team
  sharing an element and not a thread per element: 1,941 -> 1,278 us for yielding quads, 840 -> 327 for triangles. Fiber beams with a thread each
  gained too: 1,000 of 100 fibers 698 -> 444 us (displacement beams) and 3,126 -> 2,765 (force beams).
- *What shells of one shape share* lies in one piece: a warp reads it from a sixteenth of the cache lines (elastic quads 247 -> 133 us).
- *Stiffness damping has a kernel of its own* (`kMassDampingOnly`): explicit stages refuse it on shells, yet its code took half of the thread's
  stack and half of the time of elastic quads (133 -> 64 us). Implicit stages that have it form the shells' operators again in every force
  evaluation.
- *The layout*: steel plates always run a thread per shell; concrete quads take the team up to 256 a layer of the size class (128 before).

Layered concrete gained with them (us; a team per shell for the small meshes, a thread for the large): 1,000 quads uncracked, cracked and closing
404 -> 139, 1,831 -> 831, 1,479 -> 672 on the H200 and 314 -> 291, 2,274 -> 1,978, 1,812 -> 1,619 on the CPU; 8,000 quads 648 -> 463, 6,616 -> 5,227,
4,523 -> 4,438 and, on the CPU, 2,377 -> 2,196, 16,450 -> 15,830 and 13,578 -> 14,274 (5 % longer); triangles within 7 % everywhere. Every other
element keeps its time (within 2 % on the H200).
Of 120,000 steps of 3e-5 in strain along straight paths far past cracking the search left 8 out of balance before, none now.
Tried and dropped: a looser balance (the force's error follows it), saving a pass where the next one's result can be told ahead (large steps only), an
order of the shared values chosen at run time (64 -> 153 us).

## Contacts solved in the step (plan approved by the user, 2026-12-27)

**Why.** Gaps, stops, pounding decks, foundations that slide and lift off: with springs their stiffness shortens the explicit
step, overlaps, and rattles (docs/todo.md 25). The user's condition: "explicit without reducing the time step".

**Method.** Explicit difference moves the nodes with x = v(n-1/2) + dtv a. The motion x0 without contact forces comes first; then
the forces F for which the end of the step keeps the contact law, x = x0 + dtv M^-1 H^T F: no overlap at u(n+1), no sliding below
mu times the pressure (Coulomb). The forward increment Lagrange multiplier method (Carpenter, Taylor and Katona 1991; with friction
Dureisseix, Larousse, Gravouil and Di Stasio 2024, "CD-Lagrange"). No stiffness, so nothing to choose and no smaller step. FemoraX's
own; OpenSees has only springs in explicit steps.

**Code.** `physics/interfaces/contact_law.hpp` (the projection on the friction cone), `compile/contacts` (each contact as the motion
of its two sides, w = H u, in equations: a node of a rigid floor goes through its constraint rows), `exec/solved_contacts` (the
solve; owned by the run, so stages hand their forces on). A contact is not a batch of elements: a model without contacts runs
the same kernels.
- *Sweeps.* Contacts that share nodes are found together: every contact corrects its force from the motion that the last sweep
  left, then every equation adds the corrections in a fixed order (the same bits whatever the threads). The correction is the error
  over the sum of |H M^-1 H^T| along the contact's row, which cannot overshoot. A step starts from the last step's forces.
- *After an impact* a contact starts from nothing: the force that stopped its nodes in one step is far above the one that
  follows, and friction beside it was driven into the wall.
- *Overlap* that the sweeps leave is taken back over some steps. Sliding that they leave is not: pulled back to a remembered
  place, a block at a wall made friction and wall push against each other harder with every sweep (tried, dropped).
- *A rigid floor* takes the forces through the inverse of its exact mass block.
- *Stages.* When the step changes, the stage ends or contacts are activated, the last solve is taken out of the accelerations
  and made again. A contact activated later takes its gap from the place its nodes then have.

**In the model file** (step 6; schema 1.27, approved by the user 2026-12-27 with the text as proposed; `schema/v0/README.md` 3.4.5, 3.4.9): the
element groups `NodeContact` (two nodes, `normals`, optional `gaps` and `mu`; without `gaps` a contact closes after the nodes' distance along
the normal) and the attribute `solved` of `EmbeddedNodeContact` (Kn, Kt, int_type not needed). The reader (1.0 to 1.26 still read), 25
fixtures; the converter's `--solved-contacts`. `system.contacts` (`tests/system/contacts/`): blocks that slide, stop at a wall and stand,
through a file: a sliding block follows (P - mu W) t^2 / (2 m) within 1e-5 m of 7.1 mm when it is a hundred times as stiff as concrete;
an elastic one swings while it slides and is 6.1e-5 m ahead, whatever the step.

**Limits.** ExplicitDifference and dynamic relaxation; CentralDifference, Newton's method and local time stepping are refused with a message
(several processes until 2026-12-27: "Every part of a model on several processes"). Contact directions stay those of the undeformed model (small sliding).

**Against exact answers** (`test_solved_contacts`, step 1): a bar pressed against a stop gives the wave's force within 1.7 % and none
after it; a bar bounces off a stop with 99.0 % of its energy at 50 elements and 99.7 % at 200 (what a node loses when it stops
within one step); two equal bars exchange their speeds within 0.3 %; a block sticks at 0.99 of the friction limit without
moving, slides within 2e-4 of the exact distance and comes to rest within 1e-3 of it; a rigid floor hit off its centre takes the
impulse of rigid bodies to rounding. What the contacts report as lost is what the model loses, to rounding.

**Gravity** (step 3). Dynamic relaxation makes the same solve with its own mass and a pseudo step of 1. Friction there holds a contact at
the place of the last commit, not at its last pseudo step, so the answer does not depend on the pseudo motion's path. Tests: a bar
that nothing holds comes down a gap onto another one, both within 1e-10 of the exact displacements; a node pushed against friction
and springs, forth and back, goes (P - mu V) / k in one load step or four; a block of bricks on a slope is held with mu 0.5 and does
not come to rest with 0.3. The explicit stage takes the contacts' forces over: nothing moves when it starts (2e-9 of the deformation).

**How many sweeps** (step 2). A step stops when no contact changes the motion by more than 1e-4 of the largest motion a contact force
makes (at most 200 sweeps; the summary counts the steps that ended before). Femora's block at 150 kN (45 contacts) and its excavated
foundation (85), the error of the displacements over their peak against steps solved to 1e-12 (5,000 sweeps at most):

| sweeps a step | 1 | 2 | 3 | 5 | 20 | tolerance 1e-3 | 1e-4 (5.0 and 4.0 sweeps) | 1e-6 (23 and 27) |
|---|---|---|---|---|---|---|---|---|
| block | 0.75 | 1.3e-2 | 2.7e-3 | 2.2e-3 | 1.4e-5 | 1.1e-3 | 3.7e-5 | 3.0e-6 |
| foundation | 0.14 | 0.12 | 2.3e-3 | 1.4e-3 | 7.0e-4 | 1.7e-3 | 1.2e-3 | 2.9e-4 |

One or two sweeps are not a cheaper answer: the forces that are left wrong put energy in (3.4 kJ in the block with one).
The limit was 50 at first: under strong shaking (below) 6,655 and 8,828 of some 80,000 steps ended there, with 200 208 and 324, for 6 to 7 %
more time.

**Speed** (`solved_contacts/<m>^2`, a solve of five sweeps, us):

| contacts | H200, one team in one launch | H200, two launches a sweep | first version (three launches and a wait a sweep) |
|---|---|---|---|
| 49 | 22 | 44 | 56 |
| 625 | 63 | 62 | |
| 1,681 | 306 | 95 | 172 |
| 25,921 | 4,210 | 154 | 187 |

Up to 512 contacts one team of 1,024 threads takes the whole solve in one launch. More take a launch a part, and the host waits
for none of them: the device keeps the last sweep that was needed and the later ones do nothing, and the host asks after as many
sweeps as the last solve took. What cost most was found with the profiler: a Kokkos reduction with two results waits for the device
twice and copies them one by one (48 us a sweep, 16 of them work); the two maxima are now raised by atomics in 32 places, each in a
cache line of its own (in one place 25,921 contacts wait for each other: 485 us). Hosts take a thread for every 512 equations: on 72
Grace threads 1,681 contacts take 96 us so and 240 with all of them. Every way gives the same bits on a host.

*Models without solved contacts* (step 8; the program before this work, 3029a48, against 4010fe1; the median of five runs on the H200 and three
on 72 Grace cores, the explicit stage in s): the same output values bit for bit, in the same time.

| model | H200, before / after | 72 cores, before / after |
|---|---|---|
| a million plastic SSPbricks | 1.640 / 1.640 | |
| 64,000 plastic SSPbricks | 0.155 / 0.156 | 2.93 / 2.92 (two runs, one) |
| the thesis's five-story building on soil with PML | 15.44 / 15.50 | |
| walls and slabs on soil | 1.598 / 1.566 | |
| a cable bridge, stays, links | 3.718 / 3.720 | 8.03 / 8.06 |
| Femora's block on contact springs | 1.346 / 1.352 | 3.49 / 3.47 |

**Femora's foundations** (step 4; `EmbeddedNodeContact` solved in the step against the same elements as springs with `int_type` 0):
- *The block at 80 kN* (nothing slides): 0.212 mm, OpenSees 0.213.
- *At 150 kN* (it slides): 131.12 to 131.16 mm at 0.98 s for 13 steps from 0.95 to 0.10 of the stable one; the springs 131.18.
- *The four cases of the foundation example* (7,808 bricks, 25 or 85 contacts): the slide within 1.1e-3 of the springs' over the
  whole run, and within 7.9e-4 when the step is halved.
- *The step* is the bricks' own, 1.0e-4 s: 5 times the springs' in the block, 4 to 8 times in the four cases.
So springs with `int_type` 0 give one answer as well: the scatter of docs/todo.md 25 was IMPL-EX's. What the solve gains is the step
and no stiffness to choose.

**Long runs** (Femora's block, nothing damped, 20 s of a sine on its top and 60 s left alone, 795,000 steps; 60 and 150 kN at 2 Hz, 220 at 3 Hz,
150 at 7 Hz; at most 50 sweeps): once the load is gone the motion only decays. In the three strong cases impacts take 14 to 36 kJ and friction
257 to 1,165. At 60 kN, where hardly anything slides (friction takes 1.6e-3 kJ), the pressures put energy in, as much as the tolerance
allows: 3.1e-4, 4.8e-5 and 1.9e-6 kJ with 1e-4, 1e-5 and 1e-6.

**Shaking far beyond the friction limit** has no single answer to compute, with springs or without: the block slides back and forth and rocks,
and where it stops each time depends on the last details. Its top under 150 kN at 2 Hz and 220 kN at 3 Hz for 8 s, the largest displacement
in mm (steps of 0.9, 0.7 and 0.5 of the stable one; springs 0.9 and 0.45):

| | contacts solved in the step | springs, `int_type` 0 |
|---|---|---|
| 150 kN, no damping | 24.4, 22.4, 23.9 | 47.1, 32.8 |
| 150 kN, 5 % Uniform damping in the bricks | 64.4, 64.7, 64.3 | 93.3, 84.9 |
| 220 kN, no damping | 35.8, 35.2, 41.5 | 40.9, 42.5 |
| 220 kN, 5 % damping | 64.4, 54.0, 62.9 | 88.3, 86.2 |

Both methods agree over the first second (within 1 % at 150 kN), and that damping lets the block slide further. For such a case run several
steps or records and give the range.

## Local time stepping (plan 2026-11-17; approved by the user 2026-11-19 after a literature review)

**The problem.** An explicit stage steps every element at the smallest stable step of the
model. A few stiff or small elements set it for everything: structures in soil (beams and
columns: dt ~ L/c with c ~ 3500-5100 m/s, and ~ L^2 in bending; the user's basin-with-
buildings run needed 5e-5 against 2e-4 for the soil), refined meshes near a structure,
penalty interfaces and contact, and the damping stiffening. Discussed with the user
(2026-11-12): production explicit codes scale rotary inertia and mass for this; the modern
answer is local time stepping (LTS), where each part of the mesh advances at its own stable
step, explicit throughout (no Newton, so no convergence problems), with the cost in
proportion to the stiff part.

**Why LTS (literature review, 2026-11-19: `docs/research/time_step_remedies/`).** Compared with subcycling and implicit-explicit
coupling (pays off only at step ratios of 100 or more; FemoraX's are 2-20; a solve per step),
mass scaling (conventional scaling distorts the inertia: 0.8 % added mass gave a 19 % peak-
force error in an LS-DYNA benchmark; selective scaling needs a solve per step and is
inaccurate at low frequencies; reciprocal mass matrices gain 1.25-1.5x), and Chebyshev,
exponential or multirate integrators (they pay off only as LTS, or need global Krylov
reductions), stabilized multilevel leapfrog LTS is the one multi-rate explicit method proven
on GPUs at scale (SPECFEM3D: Rietmann et al., J. Comput. Phys. 334, 2017,
doi:10.1016/j.jcp.2016.11.012; SeisSol's clustered LTS with graph-captured GPU kernels).
Complements: one force-based element per member (cuts the step ratio before LTS starts),
opt-in conventional mass scaling for isolated tiny elements (reported, alphaM from the
physical mass), implicit-explicit coupling kept in reserve for ratios in the hundreds.

**Method.** Multilevel explicit LTS for second-order systems: Diaz & Grote (2009, energy-
conserving leapfrog LTS; SIAM J. Sci. Comput. 31(3), doi:10.1137/070709414) **with the
Grote-Michel-Sauter stabilization** (Math. Comp. 2021, doi:10.1090/mcom/3650,
arXiv:2005.13350): the original scheme "may become unstable at certain discrete values of the
time step"; the stabilized one replaces its polynomial by a Chebyshev-damped one (nu = 0.05),
is stable under a condition set by the coarse mesh only, stays explicit, second order and
energy-conserving, and with nu = 0 is the original scheme. Step ratio 2 between levels.
Reproduced in 1D before any FemoraX code (`docs/research/time_step_remedies/prototype/`): one
level is exactly leapfrog, the unstabilized scheme's first unstable step appears at 0.7097 h_c
for p = 2 (the paper: 0.7104 h_c), and nu = 0.01 removes every unstable step. The fine
substeps apply the stiffness to the fine DOFs' values only (A Pi_f z, a column restriction): the
elements touching a fine DOF, evaluated with the coarse DOFs set to zero. Levels
p = 0..L with steps dt_p = dt / m^p (m = 2 by default): each element gets the coarsest level
whose step is at most its own stable step (`critical_dt`), and each equation the finest level
of the elements that touch it (an element takes the coarsest level whose step is at most 0.9
of its own stable step). One coarse step: the coarse elements' forces are evaluated
once; the fine equations take m^p substeps. The fine substeps apply the stiffness rows of the
fine equations, so in matrix-free form they evaluate **every element touching a fine
equation: the fine elements plus the ring of coarse elements around them**,
with the coarse contribution held as in the method (so the scheme is second order and
conserves a discrete energy without damping); then the coarse equations advance. With one
level the stage is today's ExplicitDifference / CentralDifference, bit for bit.

**What changes in FemoraX** (the physics layer does not: elements and materials never see
time steps beyond the `StepContext` they already receive):
- *Compile step:* levels per element and per equation; batches split by level (a batch key
  gains the level); index lists of each level's equations; the lumped mass per level.
- *Explicit time loop:* the multilevel step; forces per level (the force kernels already run
  per batch; the gather sums each level's slots); state commits per batch at the batch's
  own substeps (commit is a per-batch buffer swap); the `StepContext` per batch carries the
  level's `dT`, so Uniform damping's filters see their own step.
- *Stable-step checks* per level; the run summary reports the levels, their elements and the
  cost saved against a single step.
- *Loads:* ground motion and H5DRM forces evaluated at the substep times of the equations they
  load (the DRM layer is soil: normally the coarse level).
- *Recorders* sample at coarse steps.
- *GPU:* a fine level of a few thousand elements runs m^p small launches per coarse step;
  launch overhead can rival the soil's step (0.3 ms for the basin on an H200). Mitigation:
  capture the substeps in a Kokkos Graph, or fuse small levels into one launch; measured
  before choosing.
- *Multi-GPU (later):* the fine equations' halo is exchanged at every substep.

**Constraints, nonlinearity and interfaces.** DOF elimination already merges a constraint
group (equalDOF, later rigid links and diaphragms) into one equation, so a group sits in one
level by construction. The scheme's split of the force into coarse and fine parts is proven for
linear operators only: the level boundary is placed in elastic soil (plastic elements and
penalty interfaces, with the soil attached to them, stay inside one level). Not covered by any
published analysis: plasticity across levels, penalty interfaces, constraints spanning levels.

**Damping (the research part).** The published schemes are undamped, or with diagonal (mass-
type) damping only (Grote & Mitkova, arXiv:1205.0654: second order; an Adams-Bashforth LTS for
higher order). Rayleigh stiffness damping, ExplicitDifference's half-step velocity and the Uniform
filters need their own derivation and stability analysis: first the undamped scheme, then
mass damping, then stiffness damping and Uniform, each with its stability limit per level.

**Options and defaults.** Off by default (FemoraX-only option, compatibility level 3: an
OpenSees run of the same model uses one step); a schema addition when it is ready (asked
first): an explicit stage's `local_time_stepping` (levels, ratio), or automatic levels from
the elements' stable steps.

**Verification** (each check is a proven property of the published scheme; read the arXiv
papers in full before coding, to reproduce their recurrence and experiments exactly):
(0) one level gives today's scheme bit for bit; an exact stability check on small models:
the spectral radius of the scheme's one-step propagation matrix at most 1 over a fine sweep of
the step up to the predicted limit, showing the unstabilized scheme's narrow unstable steps
and none for the stabilized one (the key result of Grote, Michel & Sauter); the conserved
quantity is the scheme's modified energy (with respect to its modified operator), not the plain
kinetic plus strain energy; reproduce one published experiment (Diaz & Grote, or Grote,
Michel & Sauter) against their reported results; long runs (millions of steps) for slow
instabilities. (1) A 1D bar with a refined (or stiffer) segment: LTS against a single-step
run at the fine step and the analytical wave solution, second-order convergence (Grote,
Mehlin & Sauter, SIAM J. Numer. Anal. 2018, arXiv:1703.07965), stability
up to each level's limit, energy conservation without damping. (2) A soil column with a stiff
inclusion (later: a beam), against the single-step run. (3) With one level, today's results
bit for bit. (4) Timing: the basin-with-buildings shape (soil coarse, structure fine) against
a single step.

**Steps (one commit each, after approval).** (1) A host prototype of the undamped multilevel
scheme on a 1D bar, the tests of (1). Done (2026-11-19) for two levels:
`compile/local_time_stepping.hpp` (the coefficients and one coarse step, generic over the
operator; the reference the device implementation will be tested against) and
`test_local_time_stepping.cpp` on the paper's 1D test: the coefficients reduce to Diaz & Grote's
for nu = 0, p = 1 is leapfrog (1e-14), the first unstable step without stabilization 0.7098 h_c
(the paper: 0.7104 h_c) and none with nu = 0.01, the modified energy constant to 4.8e-14 over
32,321 coarse steps, second order for p = 2, 3, 5 with errors within 5 % of leapfrog's at the
same coarse step. Lessons: the nodal error after a full period superconverges (order 4, even
for leapfrog) and the paper's continuous L2 error is dominated by the interpolation error, so
convergence is measured against d'Alembert's solution at a generic time; at 0.99 of the
stable step the fine region's highest modes make the error irregular (stable, but orders
0.3-8 for p = 3, 5), at 0.9 it is clean (FemoraX's margin); without stabilization p = 5 at
0.99 h_c blows up (1e35) on the finest mesh. Multilevel (more than two levels): step 3.
(2) Done (2026-11-19), at the start of an explicit stage rather than in the compile step (the
stable steps depend on the scheme, the damping and the material state):
`InternalForce::element_critical_dts` (every element's own stable step from the device; their
minimum is the stage's stable step, bit for bit) and `compile/lts_levels.hpp` (each element's
level, each equation the finest of its elements, each element's touched level up to the finest
of its equations, the elements beyond the last level reported, the work estimate
global / LTS); nothing uses them yet. Found by its test: a laminar boundary's ties merge each
level's side nodes into one equation, so a fine element on the side pulls the elements around
the whole tied perimeter into its level's substeps (correct: a constraint group sits in one
level; a cost to remember for fine elements at laminar boundaries).
(3) The undamped LTS in the explicit time loop, tests (2)-(3). 3a done (2026-11-19,
`test_lts_3d`): the host scheme on a 4 x 4 x 8 stdBrick column with one stiff element, its levels
from the device's element steps: 16x stiffer, LTS at the soil's step as accurate as the global
step (0.165 against 0.167 of the peak); 256x, the global coarse step blows up and LTS stays
stable at the same accuracy; the modified energy constant to 2.8e-14 over 5,000 steps.
3b done (2026-11-19): in `run_model` (`RunOptions::local_time_stepping`, a developer option
until step 6), both schemes, two levels (every equation above level 0 takes ratio^(levels-1)
substeps; the recursive multilevel scheme is step 3c). At the start of an explicit stage the
levels come from the elements' own steps (more than `max_levels` needed: the run stops; one
level: the usual stage, bit for bit); the substeps evaluate only the elements touching a fine
equation (`InternalForce::compute_subset`: those elements write their own gather slots, the
others keep the slots of the coarse step's full evaluation, so the force at the mixed field
coarse u_n / fine z_k is bit for bit a full evaluation there); the loads and the DRM forces are
held at the step's time; CentralDifference takes u(n+1) = -u(n-1) + 2 z_p and
ExplicitDifference the step's acceleration 2 (z_p - u_n) / dt^2. Refused for now (step 4):
Rayleigh damping, material state, Uniform damping. Tests: the run equals the host reference
recurrence within 7e-13 of the peak (256x inclusion, gravity from rest, 16 substeps, 27 of 128
elements in the substeps), ExplicitDifference the same one step later; with 16x it is as
accurate as the global coarse step against a run at dt/64 (5.7 % against 5.8 %, mostly the
start from rest); the subset force equals the full force bit for bit; one level gives the usual
run bit for bit. Not yet: vector work over the fine equations only and a gather of the ring's
equations only (each substep still gathers and updates every equation: step 5).
(4) Mass then stiffness
damping, then Uniform, each with the same checks (the eigenvalue sweep, the energy decaying
steadily, a global small-step reference). (5) The GPU launch strategy (each coarse step's
launches captured in a Kokkos Graph, as SeisSol captures CUDA/HIP graphs; measured), benchmarks.
**Step 4, mass damping, the host prototypes (2026-11-23; `compile/local_time_stepping.hpp`,
`test_lts_damped`, the 1D test).** Two schemes for u'' + D u' + A u = 0 with D diagonal
(Rayleigh's alphaM with the lumped mass):
- *The published scheme,* Grote & Mitkova's LTS-LFCN2(p) (arXiv:1205.0654, section 3.3, the
  algorithm read from the paper; `lts_step_damped`): the damping inside the local steps, which
  are integrated forward and backward from t_n (the damped problem is not symmetric in time)
  from an estimate of the velocity at t_n: 2 p - 1 products with A Pi_f against p. Reproduced:
  p = 1 is leapfrog / Crank-Nicolson (2.2e-15), D = 0 is the unstabilized leapfrog LTS
  (2.8e-14), second order (2.16, 2.04), the energy decays as exp(-sigma t). But it is built on
  the unstabilized LTS and keeps its unstable steps: 98 of 600 sampled steps in dt / h_c =
  0.4-1.0 for p = 2 without damping and with sigma = 0.5, 56 with sigma = 5.
- *FemoraX's variant, the damping in the coarse update only* (`lts_step_outer_damping`): the
  substeps are the undamped stabilized ones, and the coarse update is the leapfrog /
  Crank-Nicolson one with the scheme's operator, `(I + dt/2 D) u_next = 2 z_p - (I - dt/2 D)
  u_prev` (lts_step is `u_next = 2 z_p - u_prev`, `2 z_p = 2 u - dt^2 A^{p,nu} u`). Second order
  (2.16, 2.04; `A^{p,nu} = A + O(dt^2)`), errors within 0.3 % of the published scheme's at
  sigma = 2 and 18 % above them at sigma = 20 (7.4e-5 of a 0.13 peak); with nu = 0.01 no
  unstable step among 500 in dt / h_c = 0.4-0.9 for p = 2, 3, 5 and sigma = 0, 0.5, 5, 50
  (14 to 44 without stabilization); the energy decays as exp(-sigma t); p products with A Pi_f,
  no backward pass. For D >= 0 it is stable exactly when the undamped scheme is (the
  leapfrog / Crank-Nicolson energy argument with the M-symmetric A^{p,nu}). This is FemoraX's
  CentralDifference with alphaM applied to the LTS step, so the device change is the coarse
  update's diagonal factors only.
**Step 4, mass damping in the time loop (2026-11-23, Lonestar6, CPU; the H200: 2026-11-24, Vista gh).**
The outer-damping variant in `run_model`'s CentralDifference LTS path: the substeps run
without a velocity (so the elements' and the nodal masses' alphaM forces vanish there) and the
coarse update is `(1 + d) u(n+1) = 2 z_p - (1 - d) u(n-1)`, `d = dt/2 C/M` per equation from
the assembled alphaM M (`cd_lts_finish`; without damping the same bits as before). An LTS
stage now takes Rayleigh's alphaM with CentralDifference; it refuses alphaM with
ExplicitDifference (its lagged damping has no scheme yet), Rayleigh stiffness damping, Uniform
damping, material state, element loads and mass blocks, each with a message.
`Lts3D.MassDampingMatchesTheHostReference`: the column with the 256 times stiffer inclusion (5
levels, 16 substeps), alphaM = 6: the run within 5.6e-13 of the host reference
`lts_step_outer_damping` over 200 steps, the damping changing the response by 22 % of the peak.
The stabilization value: on a coarse 1D mesh (h_c = 0.1) nu = 0.01 leaves 4 of 125 steps in
dt / h_c = 0.4-0.9 unstable, with or without damping (none on h_c = 0.05); nu = 0.05, the solver's
default (`RunOptions::lts_nu`), leaves none, and the sweep of `test_lts_damped` runs at it.
**Step 4, Uniform damping (2026-11-24; prototypes, derivation and two independent reviews in
`/work/08189/amnp95/femorax_logs/`: `lts_uniform_derivation_20261124.md`, `lts_review_20261124/`).**
The filters are a generalized Maxwell model: per element `sigma = (1 - kcorr) q + sum_i c_i (q - r_i)`,
`r_i' = w_i (q - r_i)`, `c_i = 2 eta alpha_i`, which the explicit scheme integrates by the
trapezoidal rule (OpenSees' update is this, shown by induction). Its stability is set by the
unrelaxed stiffness `kappa = 1 - kcorr + sum c_i` (the stable-step check's multiplier; exact for one
oscillator). Under LTS, on the 1D test:
- *Evaluating the damped elements as they are in every substep* is unstable (26 to 120 of 120
  sampled steps, radius up to 2): the trapezoid's stiffness depends on the step, and the substeps
  then see another stiffness than the one that sets the stable step.
- *The polynomial of the unrelaxed operator on the whole force, the filters driven by the strain
  of u_n* (the form of Vasanthan, Imperiale & Imperiale's leapfrog-Chebyshev Zener scheme, HAL
  hal-05003766v2, whose polynomial is of the whole operator): stable except when damped coarse
  elements touch undamped fine ones (radius 1.0003-1.0014 for p >= 3). With LTS's `Q = Q(dt^2 A_u
  Pi_f)` the force's coupling `Q B^T` and the filters' drive `B` are not adjoint.
- **The scheme adopted:** `u(n+1) = 2 u(n) - u(n-1) - dt^2 Q [A_u u(n) - M^-1 B^T C r(n)]` with the
  filters driven by the strain of `u~ = Q* u(n)` (`Q* = Q(dt^2 Pi_f A_u)`, the M-adjoint). It is a
  generalized Maxwell system with the unrelaxed stiffness `Q A_u` (the LTS operator) and the
  branch stiffness `G G*`, `G = Q M^-1 B^T sqrt(c)`. One level gives today's scheme; elements that
  touch no fine equation are unchanged. Reported proved by the reviews (to be re-read by us; the
  first one we did): `A~ <= A` under the fine condition `dt^2 lmax(Pi_f A Pi_f) <= omega (delta + 1)`;
  a non-increasing, non-negative energy when `dt^2 Q A_u < 4` (Grote, Michel & Sauter's condition
  for the unrelaxed operator) and `1 - kcorr >= 0`, for any mix of damped and undamped elements,
  for weights of either sign as long as the fit is **passive**: its loss
  `sum_i c_i w_i w / (w^2 + w_i^2) >= 0` at every frequency, in and out of the band (the
  positive-real lemma gives the energy's quadratic form). The condition is sharp (0.1 % of
  negative loss destabilizes the global scheme and LTS alike) and every fit of both kinds at
  1-20 % over five bands satisfies it (FemoraX's fit has negative weights from 5 %, OpenSees' for
  a narrow band). 1D numbers: no unstable step in 192 configurations x 80 steps (our prototype)
  and in about 640,000 samples and 672 runs of 200,000 steps of an independent implementation;
  second order, the global scheme's error at the same coarse step. No one-pass variant with the
  same guarantee was found (the map contains `Q A_c Q*`, of twice the degree).
- **In the time loop** (`explicit_analysis.cpp`, `lts_uniform_substeps`; CentralDifference): no
  kernel or physics change. Every operator product is a difference of two force evaluations of
  the substep elements from the committed state under an "elastic" step context (dT negligible:
  the filters' multiplier at its limit, so the difference is `A_u` times the difference of the
  fields): (1) `u~` from an elastic pass on the fine equations (a side recursion of the substeps,
  `u~ = u(n) - N A_u u(n)`); (2) `F = f(u~) - K_u (u~ - u(n))`, with `f(u~)` the one full, damped
  evaluation, whose trial state is the step's; (3) the substeps `Q M^-1 (F + loads)` with the
  unrelaxed operator; (4) the substep elements' trial state restored. Cost per coarse step: every
  element once and the substep elements 2 p + 4 times (p - 1 without damping). An LTS stage takes
  Uniform damping on elastic materials with CentralDifference; refused with a message:
  ExplicitDifference, Rayleigh mass damping together with Uniform damping, H5DRM with Uniform
  damping, materials that can yield.
- `Lts3D.UniformDampingFollowsTheGlobalSmallStep` (the 4 x 4 x 8 column, 5 % over 3.9-196 Hz; the
  inclusion 16 and 256 times stiffer: 2 and 8 substeps; every element, the soil only, the
  inclusion only damped): against a global run at dt/64 the LTS run is off by 2.33e-2 of the peak,
  the global run at the same step by 2.33e-2 (inclusion only: 3.95e-2 and 4.00e-2), and by 1.13e-2
  at half the step (the start from rest is first order in both); the damping changes the run by
  38 %; 4,000 steps of the soil-only case with 8 substeps decay (0.575 of the first peak: the
  static value). CPU and the H200 (2026-11-24, Vista gh; the test takes 314 s there beside the
  other tests, 24 s on 16 Grace threads: 20,000 small launches of a 128-element model, to shorten).
  Each substep still updates every equation.
- **Beams (2026-11-25).** An LTS stage takes every element whose response is linear in its
  displacement history (`InternalForce::state_is_linear`: no state, Uniform damping around a
  material or section without state, the force-based beam's element state with such a section);
  the periodic stable-step re-check is skipped under LTS (it compared the model's smallest stable
  step with the coarse step and stopped the first damped-beam run: linear elements' steps do not
  change). `BeamKernels.LocalTimeSteppingWithAPileInSoil`, with 5 % Uniform damping (16 substeps),
  against a global run at dt / 16: soil and pile damped 5.96e-4 of the peak, soil only 6.00e-4, a
  pile of force-based beams 5.96e-4; the damping changes the run by 24 %.
- **First timings** (2026-11-25, Vista gh, orientation, not a baseline; `Lts3D.DISABLED_Timing`:
  a column with a block of 256 times stiffer elements, the time loop of 40 coarse steps against
  the global scheme at the fine step; s LTS / s global, the gain, and in brackets the estimate
  from element evaluations):

  | model (elements; in the substeps) | substeps | 72 Grace threads | H200 |
  |---|---|---|---|
  | 16,000; 125, no damping | 16 | 0.072 / 0.304: 4.2x (14.3x) | 0.014 / 0.067: 4.8x |
  | 16,000; 125, Uniform damping | 8 | 0.117 / 0.336: 2.9x (6.9x) | 0.029 / 0.071: 2.4x |
  | 64,000; 216, no damping | 16 | 0.143 / 1.017: 7.1x (15.2x) | 0.027 / 0.216: 7.9x |
  | 64,000; 216, Uniform damping | 8 | 0.383 / 2.136: 5.6x (7.5x) | 0.052 / 0.185: 3.6x |

  So LTS pays on both backends, more as the model grows, and reaches a half to three quarters of
  the estimate: the rest is the substeps' work on every equation (the vector updates and the
  gather), the first optimization candidate (docs/design.md step 5). These are favourable cases
  (step ratios of 8 and 16, a small stiff block); the user's basin has a ratio of about 4.
**Decided with the user (2026-11-26): LTS stops here; models run at the smallest stable step.**
For yielding materials no scheme is ready (a 1D study, docs/handoff.md: the scheme above is
inaccurate when fine elements yield, since the material sees the smoothed u~; nodal subcycling
has unstable steps; the element-partition coupling of Gravouil & Combescure 2001 with a multiplier
on the interface velocity was stable and accurate in 1D, with a small interface dissipation, but
is not in the solver), and every LTS gives the coarse part only its own step's accuracy: in
undamped runs of 10,000 coarse steps both LTS methods were 7-34 % from a reference where the
global scheme at the fine step was 1-4 % (below 1 % with 5 % damping). With a step ratio of
about 4 in the user's basin the possible gain did not justify it. What is committed stays as a
developer option (`RunOptions::local_time_stepping`, off by default). Not done and not planned:
the passivity acceptance test in the fit, ExplicitDifference's lagged damping, stiffness damping,
Rayleigh with Uniform, material state across levels, the multilevel scheme, the GPU launch
strategy, the schema option.
(6) The schema option. Multi-GPU later: partitions weighted by each element's substeps
(Rietmann et al., IPDPS 2015), the fine halo exchanged at every substep. Before the beams
(milestone 3), which are its first real use (decided with the user, 2026-11-19).

## Linear solvers

Decided for milestone 1b (2026-11-06): **the implicit path is matrix-free.** Goals: every
CPU and GPU (NVIDIA, AMD, Intel), very large models (billions of elements), few
dependencies, and any element, material (elastic or plastic) and constraint (laminar
boundary, rigid diaphragm, equalDOF, embedded nodes, contact), with the tangent changing
every Newton iteration. A global matrix would be rebuilt every iteration and would not fit
at the target scale; a direct solver (memory ~ n^(4/3), work ~ n^2 on 3D meshes) is out.
No Trilinos (it would pin our Kokkos version and is too heavy).

### The interface

Everything outside `src/solvers/` sees only `femorax::LinearSolver` and the operator and
preconditioner types beside it (`src/solvers/linear_solver.hpp`); no solver-library type
appears anywhere else (CLAUDE.md rule 6). Vectors are device-resident FP64 views in the
compile step's equation numbering.

- `LinearOperator`: `apply(x, y)` (y = A x) and `diagonal(d)`, plus a description:
  symmetry (`SymmetricPositiveDefinite`, `Symmetric`, `General`) and fields (equation
  ranges, for coupled problems such as u-p). Matrix-free in production; an assembled
  operator (`CsrOperator`) exists for tests and exposes its CSR arrays.
- `Preconditioner`: `setup(operator)`, `apply(r, z)`.
- `LinearSolver`: `setup(operator, preconditioner)` when the operator changes,
  `solve(b, x)` with `x` holding the initial guess; returns converged, iterations and the
  residual norms. Options: relative and absolute tolerance, maximum iterations.

Non-symmetric operators and block structure need no change for callers.

### The matrix-free operator

`K_eff v = c1 K_t v + c2 C v + c3 M v` (the Newmark and Rayleigh factors of the step) is
computed element by element, in the same kernel shape as the internal force:

- at each Gauss point, the tangent times the strain of `v`: `B^T D_t (B v) dvol` (the
  stiffness-proportional damping terms use `D_t`, `D_0` and the committed `D_c` the same
  way, as the explicit damping force already does); the mass term is
  `rho N_j N_k dvol v_k` per point (consistent) or the node's lumped mass times `v`;
- each element's result is added into the equations with the existing deterministic
  force gather (or atomic or colored scatter), so merged equations from any constraint
  are handled the way the force already is.

The material tangent `D_t` comes from the state determination of the current Newton
iterate. Two modes, benchmarked against each other per element-material pair:
**stored** (each state determination writes `D_t` per Gauss point, 21 values when the
tangent is symmetric, 36 otherwise; elastic materials need one copy per material) and
**recomputed** (`apply` calls the material's tangent again from the trial state). The
pieces are composable kernel parts (`point_strain`, the material tangent product,
`point_node_force`, the mass and damping terms), so every element and material that
provides the pointwise functions gets the operator, its diagonal and the preconditioners
without new kernel code.

### Symmetry of the tangent, and the solver choice

Plastic soil models with non-associative flow, frictional contact and u-p elements give
non-symmetric or indefinite tangents; CG needs a symmetric positive definite operator.
So symmetry is declared, not assumed:

- Every material declares its tangent: `TANGENT = SymmetricPositiveDefinite`,
  `Symmetric` (possibly indefinite) or `General`; every element declares what its own
  terms add (u-p coupling, contact). The concepts in `contracts.hpp` require it. Elastic
  ElasticIsotropic is `SymmetricPositiveDefinite`.
- The stage's operator takes the weakest declaration over all element-material pairs in
  it (and over the constraints, which never break symmetry under DOF elimination).
- The solver follows automatically; users never choose:
  `SymmetricPositiveDefinite` → CG; `Symmetric` or `General` → GMRES. If CG detects a
  non-positive curvature (`p^T A p <= 0`), it stops and the solve is repeated with GMRES,
  with a warning naming the stage (a declaration was too optimistic).
- Tangent storage follows the declaration too: the packed 21-value form only when the
  material declares a symmetric tangent, the full 36 values otherwise.

### Preconditioners (all matrix-free)

1. **Jacobi** (first): the diagonal of `K_eff`, gathered element by element like a force
   vector (each element's diagonal entries, through the same scatter).
2. **Chebyshev with Jacobi** (next, after the CG iteration study): a fixed polynomial in
   the Jacobi-scaled operator; needs only `apply` and an eigenvalue estimate.
3. **Matrix-free geometric multigrid** (a later milestone; plan only): for static gravity
   and big models. Smoothing by Chebyshev-Jacobi on every level, transfers between
   levels, and only the small coarsest level stored and solved directly.

### Solvers

- **CG** (our own, in Kokkos, all backends): for symmetric positive definite stages. Each solve
  starts from the previous solution. Dot products use a fixed-chunk two-stage reduction,
  so results are bit-identical for any thread count on a backend
  (`src/solvers/vector_ops.hpp`). On a GPU waiting for a sum costs as much as forming it, so an iteration
  waits twice, not three times: with a diagonal preconditioner one kernel (`cg_update`) updates x, r and z and
  forms r . r and r . z, and the last level of a sum writes where the host reads (2026-12-23: 20 iterations over
  182,640 equations on an H200 4.2 -> 2.8 ms). Implicit dynamics suits it: at practical steps `K_eff`
  is dominated by `M/dt^2`, so its condition number stays bounded as the mesh grows.
- **GMRES(m)** (our own, in Kokkos, all backends): for symmetric indefinite and
  non-symmetric stages. Restarted GMRES with right preconditioning in its flexible form
  (FGMRES), so preconditioners that change between iterations (Chebyshev, later
  multigrid) are allowed. Orthogonalization by classical Gram-Schmidt with one
  re-orthogonalization (CGS2): all dot products of one iteration are fused into one
  deterministic multi-dot reduction, so an iteration needs two global reductions instead
  of k, which matters at scale (and across GPUs). Restart length m = 30 by default
  (memory: about 2m vectors); the residual norm never increases, and it stays robust for
  indefinite and strongly non-normal tangents. Chosen over BiCGStab, whose memory is
  fixed (about 7 vectors) and which needs no restart, but whose residual is irregular and
  which can break down or stagnate on indefinite and non-normal systems (plasticity,
  contact), exactly the cases it would be there for; BiCGStab can be added behind the same
  interface if memory ever forces it.
- **Eigen `SimplicialLDLT`**, and `SparseLU` for non-symmetric cases: in tests only, as the
  reference solution on small models,
  with the global matrix assembled on the host from element matrices
  (`compile/sparsity.hpp` gives the pattern).

### Krylov iteration study (milestone 1b step 10, 2026-11-07)

CG with Jacobi, relative tolerance 1e-12, consistent mass, n x n x 40 soil columns
(`tests/system/soil_column/krylov_study.py`; GPU, average iterations per solve). Implicit
dynamic steps at multiples of the explicit stable step (5.28e-4 s for this mesh, with
damping):

| column | equations | static gravity | 0.5 dt_crit | 1 dt_crit | 4 dt_crit | 16 dt_crit |
|---|---|---|---|---|---|---|
| 10x10x40, Rayleigh damping | ~14.5k | 145 | 42 | 39 | 41 | 77 |
| 20x20x40, Rayleigh damping | ~53k | 214 | 43 | 39 | 41 | 90 |
| 40x40x40, Rayleigh damping | ~202k | 319 | 43 | 38 | 41 | 95 |
| 10x10x40, no damping | ~14.5k | 145 | 47 | 43 | 38 | 74 |
| 20x20x40, no damping | ~53k | 214 | 47 | 43 | 38 | 86 |
| 40x40x40, no damping | ~202k | 319 | 47 | 42 | 38 | 90 |

What it shows:
- **Dynamic steps up to a few times the explicit step:** about 40 iterations, flat in the
  model size, as the theory says (`M/dt^2` dominates `K_eff`). The count is set by the
  tolerance and the consistent mass's own conditioning, not by the mesh.
- **Larger steps** (16 dt_crit): 75-95, growing slowly with the model.
- **Static gravity:** 145 -> 214 -> 319 as the column widens (about n^0.55 here); at the
  target scale this becomes thousands. Static and gravity stages need multigrid.
- **Explicit versus implicit on this mesh:** one implicit step costs about as many
  operator applications as its CG iterations, each about one explicit force evaluation.
  At 16 dt_crit an implicit step (~90 applies) costs more than the 16 explicit steps it
  replaces. With Jacobi, implicit dynamics pays only where the explicit step is very
  small for other reasons (stiff pore water, contact, tiny elements), or with a better
  preconditioner.
- **Next:** Chebyshev-Jacobi (step 11) to cut the dynamic counts; matrix-free multigrid
  (later milestone) for static gravity and large steps.

Chebyshev-Jacobi (step 11, `src/solvers/chebyshev.hpp`; 40x40x40, damped; CG iterations,
and operator applications = iterations x degree):

| preconditioner | static gravity | 1 dt_crit | 16 dt_crit | GPU wall time, 10 steps at 1 / 16 dt_crit |
|---|---|---|---|---|
| Jacobi | 319 (319) | 38 (38) | 95 (95) | 4.4 s / 7.1 s |
| Chebyshev degree 2 | 167 (334) | 21 (42) | 50 (101) | 4.7 s / 7.4 s |
| Chebyshev degree 4 | 89 (356) | 19 (76) | 26 (105) | 6.3 s / 7.4 s |
| Chebyshev degree 8 | 52 (416) | 10 (78) | 15 (116) | 6.5 s / 8.0 s |

It cuts the CG iterations (and with them the global reductions: two dot products per
iteration) by the degree, but not the operator applications, so on one GPU it is no
faster. Jacobi stays the automatic choice. Chebyshev is for later: across many GPUs, where
each global reduction is a synchronization of every device, and as the smoother inside
matrix-free multigrid. It stays available behind the developer override
`FEMORAX_PRECONDITIONER=chebyshev[:degree]` for such studies.

### Optional for the future: hypre BoomerAMG

Not on the main path. hypre's BoomerAMG would be an optional preconditioner for an
assembled matrix, should a stage ever need one. Notes from the hypre documentation and
changelog (checked 2026-11-06):

- Current release 3.2.1 (2026-11-02); GPU backends CUDA, HIP and SYCL, one per build;
  ROCm 7.0 from 3.1.0. CUDA 13: no changelog entry names it; 2.x tags do not build with
  it, and PETSc builds hypre 3.x with CUDA 13.x.
- GPU-supported BoomerAMG options: PMIS coarsening; interpolation direct, BAMG-direct,
  extended, extended+i, extended+e; aggressive coarsening; smoothers Jacobi, l1-Jacobi,
  hybrid Gauss-Seidel/SSOR, two-stage Gauss-Seidel, Chebyshev. Systems AMG, nodal
  coarsening and rigid-body interpolation vectors are not listed as GPU-supported.
- The IJ interface copies values into hypre's storage; zero-copy needs hypre's internal
  ParCSR structures. Full 64-bit integers are not supported on the GPU; mixed 32/64-bit
  carries no documented GPU restriction.

### A direct solver for small models (plan, 2026-11-29; not wanted: decided with the user, 2026-11-30)

**Not built.** FemoraX's solvers must scale to billions of elements and add no library (the user, 2026-11-30); a
static stage that the Krylov solve cannot do is solved by dynamic relaxation (next section), and matrix-free
multigrid stays the long-term static solver. The plan as it was proposed:

**Why.** Three cases where the matrix-free Krylov solvers fail or are slow, all on small models:
1. Static stages with OpenSees' exact pile tie: on Femora's laterally loaded pile (6,756 equations) CG with Jacobi did
   not converge in 200,000 iterations, and Chebyshev of degree 8 did not finish in 13 minutes ("The pile interface").
   The tie's rows square its condition number (7.9e6) in T^T K T.
2. Pushovers to collapse: GMRES with Jacobi stopped converging at step 56 of the braced frame's pushover, where
   OpenSees' direct solver goes on to 137 mm ("The validation matrix").
3. Small structural models in implicit dynamics: Femora's braced frame (255 equations) takes 66 GMRES iterations a
   step, 130 s on 16 threads against OpenSees' 56 s on one core.

**What.** `femorax::DirectSolver` behind `femorax::LinearSolver` (`src/solvers/direct.{hpp,cpp}`), host only:
- *The matrix from the operator, by probing.* The sparsity pattern comes from the elements' connectivity through the
  constraint rows (the pattern of T^T K T, slots included; `compile/sparsity.hpp` extended). The matrix entries come
  from the matrix-free operator applied to probe vectors, one per color of a distance-2 coloring of that pattern
  (Curtis, Powell & Reid): about 81 applications for a brick mesh (27 nodes x 3 DOFs), more where a constraint couples
  many DOFs (a pile with OpenSees' tie couples all its soil DOFs: about 660 on Femora's pile), independent of the model's
  size, exact
  (no approximation), and generic for every element, material and constraint that the operator already handles, so
  no element needs a new function. The diagonal-block and the stored-tangent paths stay as they are.
- *The factorization:* Eigen's SimplicialLDLT for symmetric stages (positive definite or not), SparseLU for general
  ones (the declared tangent symmetry, as the Krylov choice uses), with a fill-reducing ordering (AMD). Re-formed when
  the operator changes: every Newton iteration with Newton, once a step with ModifiedNewton (the existing tangent
  source rules), once a stage with Linear.
- *On GPUs:* the probes run on the device, the matrix and the factor live on the host; each solve copies two vectors
  (small models only, so cheap). No vendor solver library.
- *When it is used:* automatically below a size (proposed: 50,000 equations and a fill estimate within a memory
  limit, checked before the stage), or always when the model asks for a direct system and is small enough (Femora
  writes `system BandGeneral`, `UmfPack`, `SparseSYM`, ...; today FemoraX ignores it); above the limit the Krylov
  solvers as now, with a message when a direct system was asked for. A developer override for studies.

**Decisions for the user:** (a) Eigen in production for this solver (today Eigen is allowed in tests and in the pile
setup only: CLAUDE.md, "Conventions"); (b) the size limit and whether the model's `system` chooses it; (c) the order
against other work.

**Verification:** the probed matrix against the tests' reference assembly (to rounding, with constraints and OpenSees'
tie); solves against Eigen on the reference matrix; Femora's laterally loaded pile static against OpenSees (7.38 mm)
and against the explicit relaxation (7.28 mm); the braced frame's pushover to collapse against OpenSees; the braced
frame's run time against OpenSees'; the stages' results unchanged where the Krylov solvers converge (within their
tolerance).

**Steps (one commit each):** (1) the pattern of T^T K T and the probing, against the reference assembly; (2) the solver
behind `LinearSolver`, its choice in the implicit stage, the memory check; (3) the system tests and timings.

### Dynamic relaxation for static stages (plan approved by the user, 2026-11-30)

**Why.** The static gravity stages of the buildings on the SW4 basin with piles (OpenSees' embedded beam interface held
exactly, the pile heads tied into the block) do not converge: GMRES with Jacobi halves the residual in 10,000
iterations (137,000 equations). The exact tie's rows make the static system badly conditioned; an implicit dynamic or
an explicit stage is not affected (the mass term). A direct solver is not wanted (scale, dependencies). Dynamic
relaxation solves a static step with the explicit machinery alone: no linear solve, the same kernels, constraints and
mass blocks as the explicit stages, so it scales like them and is insensitive to stiff inclusions (FLAC computes its
static states this way). Multigrid stays the long-term static solver for huge models (relaxation's step count grows
with the model's size, as CG's iteration count does).

**Design.**
1. A solution method of a Static stage, not a stage of its own: the stage keeps its patterns, its LoadControl steps
   and its semantics; only how each load step reaches equilibrium changes. The same Femora analysis means the same in
   OpenSees, which runs it with its usual solver.
2. Each load step: from rest, explicit pseudo-time steps (ExplicitDifference's update) with the lumped mass at the
   stage's stable step, until the largest unbalanced force over the largest applied force is below the tolerance
   (1e-5 by default, FLAC's ratio); then commit, as a converged static step.
3. Its own damping: FLAC's local damping, at each DOF a force `-alpha |f_unbalanced| sign(v)` (alpha 0.8 by default):
   independent of frequency and mesh, near quasi-static. The model's own damping is off: no Rayleigh forces, and the
   Uniform filters track the stress as in a static stage (the step context's `dynamic = 0`), so Uniform damping's
   reference stays at the end of gravity, as today.
4. The material: each pseudo step updates the trial state from the committed state (as Newton's iterates do) and the
   load step commits at convergence, so plasticity follows the static load path and no dynamic overshoot is
   committed.
5. The convergence check is one reduction every few steps (10 by default) to keep host round-trips rare on GPUs.
6. A load step that reaches the step limit fails the stage with a message (the ratio reached, the steps), as a static
   step that does not converge.

**Schema 1.14 (approved with this text, a backward-compatible addition):** `/process/<index>` analysis steps of
`type = "Static"` may have `solution` (string, optional: `"krylov"`, the default, a Newton-type algorithm with the
matrix-free Krylov solve; or `"relaxation"`, each load step solved by dynamic relaxation, the algorithm, test and solver
attributes then unused), `relaxation_tolerance` (float64 > 0, default 1e-5: the largest unbalanced force over the
largest applied force at convergence), `relaxation_damping` (float64, 0 < alpha < 1, default 0.8: the local damping
coefficient), `relaxation_max_steps` (int32 > 0, default 1,000,000: the pseudo-time steps per load step). FemoraX-only
(compatibility level 3): Femora's OpenSees export writes the static stage as today, with a warning. The Tcl converter's
`--relaxation` sets it on every static stage (tests).

**Verification.** Against the static Krylov solve where both converge: the mat building-on-basin models' elastic and
plastic gravity, the pile test (the head in a cap included), a PIMY column switched to plastic; Uniform damping's filter
state after relaxation equal to the static stage's; bit-identical across kernel variants; CPU and the H200; a timing on
the pile building models' gravity.

**Steps (one commit each):** (1) the stage method in the time loop, in-memory tests; (2) schema 1.14, the reader,
fixtures, the converter's flag; (3) the comparisons above and the pile models' gravity.
Step 1 done (2026-11-30, Vista gh): `StaticSolution`, `AnalysisStep::solution` and the three settings in memory;
`ImplicitStage::run` solves a Static stage's load steps by relaxation in place of Newton (`relax_update`; the load
step's time, loads, commit, record and retries unchanged). Two changes to the plan, both forced by the first runs:
(i) **FLAC's density scaling** instead of the lumped mass at the stable step (listed in the plan as optional): with the
real masses the pile's tiny rotary inertia and the stiff cap set the step and the soft soil's slow modes took over
1,000,000 steps; now each equation's mass is lambda_max (D^-1 K_0) (1 + alpha) D_qq / 4 with D the diagonal of the
initial stiffness (an upper bound of every tangent's) and a pseudo step of 1, lambda_max by power iteration (Chebyshev's
setup, 50 iterations, safety 1.25; 3.48 against the exact 2.80 on the test column); (ii) **the factor (1 + alpha)**: in
the fastest mode the local damping force points with the unbalanced force (both change sign every step), so it acts as
(1 + alpha) times the stiffness; without it the column diverged (the residual growing 2.3 times a step). The reference
force: the largest unbalanced force at the start of a load step so far in the run (the first relaxation stage starts
unloaded: the applied force). Tests: `Implicit.DynamicRelaxationReachesTheStaticSolution` (the soil column under
gravity, every Rayleigh term in the model and none acting: within 2.8e-7 of the exact static solution at tolerance
1e-5 in about 110 pseudo steps, 1.75e-11 at 1e-9 in about 200). **Finding, to decide with the user:** on a badly
conditioned model local damping is slow. The pile-in-cap model (`DISABLED_DynamicRelaxationOnTheCapModel`) converges
to the Krylov answer (4.1e-7 at tolerance 1e-5, 1.2e-8 at 1e-6) but takes about 495,000 pseudo steps where CG takes
1,686 iterations: local damping removes the slowest mode at a rate of about 1 / condition, CG at about
1 / sqrt(condition). The SSI pile models are worse conditioned still (GMRES halves their residual in 10,000
iterations). A prototype of Underwood's adaptive viscous damping (critical damping of the slowest mode estimated as it
runs, sqrt(condition) in theory) converged on the column and stalled on the cap model at a ratio of 3e-3: not kept.
Candidates: the adaptive damping done properly, Chebyshev acceleration of the relaxation (needs lambda_min), or a
preconditioner (mass) that treats each pile's coupled equations as a block (the explicit mass blocks' machinery).
**On the building on the SW4 basin with piles (2026-11-30, the H200; Site 2, 5 storeys; `FEMORAX_STATIC_RELAXATION=1`,
a developer switch of the app until schema 1.14 is read).** The elastic gravity stage, where GMRES stalled: 10 load steps,
84,020 pseudo steps in all (the first step nearly all of them), 40.6 s, the ratio 9.8e-6. The plastic re-equilibration did
not converge in 1,000,000 pseudo steps (the ratio stayed at 1.4e-3, 10 min): most likely no equilibrium exists. In the
pile case the concrete block is tied only to the piles (not to the soil it sits on; no contact), so the nine piles carry
the block (about 48 MN) and the building (about 18 MN), while their capacity in the basin's soil once it is plastic
(cohesion 8 kPa) is about 1.5 MN (shaft about 136 m^2 x 9 kPa, tips about 0.3 MN): the foundation plunges. Elastic soil
has no strength limit, which is why the elastic stage converged. To settle with the user (the model, not the solver).
**Why, and the piles connected after gravity (prototype, 2026-11-30, the user's go-ahead "just do to see if it
works").** The first explanation above (the piles' capacity) was wrong. The piles are tied and the block hangs on them (the
cap tie embeds both pile nodes inside the block, at -3 and -4 m: 74 MN in the nine piles below the block, the block and the
building 66 MN). But the soil column compresses under its own weight (27 / 23 / 16 mm at -4 / -24 / -48 m), and a steel
pile tied exactly to it shortens with it: 27 MN at a corner pile's tip, 221 MN at the nine tips; the plastic soil cannot hold
that drag. Real piles go into soil that settled long ago. The prototype: the interface's rows are switchable
(`io::WeightedDof::switchable`, `DofNumbering::con_switch`); `InternalForce::hold_switchable_rows` zeroes their weights (the
piles held where they are, their reactions dropped) and `connect_switchable_rows(u)` restores them with an offset c = -W u,
so u_beam = W u + c starts where the piles are and follows the soil's motion from then on (displacements only; velocities,
the operator's directions and the mass blocks unchanged). `RunOptions::pile_connect_after` (the app's
`FEMORAX_PILE_CONNECT_AFTER`): held from the start until that stage ends. On the Site 2 5-storey pile model, an elastic
static stage inserted after the connection: the nine tips 94 MN (221 before), the corner pile's tip 7.4 MN (27);
relaxation at 1e-4: held gravity 0.8 s, the connection 18 s, the plastic stage 21 s; from 1e-4 to 6e-5 the settlements change
by at most 0.008 mm (a balance; below about 5e-5, 1 kN at the worst node against a reference of 18,890 kN, relaxation stops
improving). The whole leftover (a new measurement in the summary: sum |r| over the whole applied load) 41-69 kN of 5.8e7 kN.
The full model with 35 s of shaking ran (444 s; the explicit stage 1.15 ms a step, the stable step 1.09e-4 s). The user's
proposal, to be planned with the schema text: a general geostatic stage (every soil-structure tie held during it,
connected stress-free at its end).

### General gravity: relaxation that converges for every model (plan approved by the user, 2026-12-17)

**Why.** The website's rotated two-pile bent and the plastic basin did not reach the purpose `gravity` step's tolerance
(1e-5) by dynamic relaxation. The bent's plastic balance stalled at a ratio of 1.06e-2 after 553,000 pseudo steps (79 min);
the plastic basin wanders between 1e-4 and 2e-4 for ever (its earlier runs passed only with a tolerance of 1e-4, or with
OpenSees' EnergyIncr test). Newton fails on the plastic basin too: its 8 kPa clay, beyond its strength after the elastic
balance, must flow until the host rock carries the difference, a near-collapse problem. The goal (the user): one gravity
procedure that works for every model and stays general.

**What a study found** (experiment build on a gg node, developer switches, 2026-12-17; runs in
`/scratch/08189/amnp95/femorax_bent_20261216/`):
1. *The tie groups make the diagonal mass far too heavy.* OpenSees' exact pile tie couples each pile with all the soil it
   follows; the density scaling's lambda_max of D^-1 K_0 was 231 with the bent against 4.2 for the soil alone, so the whole
   model carried a 55 times heavier mass. Using each tie group's own stiffness block as the mass (the blocks of the bent: 81,
   81, 378 and 378 equations, probed through the operator and factorized, 2.4 MB, 1.4 s) brings lambda_max to 4.19 and the
   bent's elastic balance from 330,000 pseudo steps to 11,090. After a switch to the materials' own law the block mass needs
   a factor of 2 (with 1 it diverges; 2, 4 and 16 converge). A local diagonal mass (each block's row sums) does not help:
   the slow motion is the pile and its soil moving together.
2. *Committing the materials every pseudo step converges but is wrong for materials with memory.* The pseudo motion
   overshoots and swings back, and the materials keep that path as history: the RC fiber column's axial balance settles
   0.47129 mm against Newton's 0.46650 mm (+1.0 %); the bent's pile heads 3.979-3.982 mm against 3.9696 mm from an
   independent damped implicit method (the Mac branch `experimental/adaptive-gravity`); the plastic basin 2.2 % from its
   converged answer. Rejected.
3. *Without commits yielding soil does not settle,* even with the right mass: the bent's plastic balance with the block mass
   oscillates between ratios of 0.2 and 0.8.
4. *Sub-stepping converges and gives the monotonic answer.* A balance is split into N pieces: piece k relaxes the
   unbalanced force b - (1 - k/N) b0 (b0 the unbalanced force at the balance's start) from rest without commits, and commits
   when it has settled. A load step and a material switch are the same case. RC column, 10 pieces: 0.46650 mm, Newton's to
   every printed digit. Plastic basin: 10, 20 and 40 pieces within 7e-4 of each other (basin-centre settlement 43.319,
   43.299, 43.289 mm; 1.5 to 3.1 min). Bent (blocks, factor 2): 10 and 20 pieces within 2.2e-4, the heads 3.9683 and 3.9679 mm
   against 3.9696 mm. Every other converted website example (braced frame, the four site columns, embankment, staged
   construction, elastic basin) gives production's answer within the tolerance, but sub-stepping a balance that converges
   anyway costs 7-10 times its pseudo steps.
5. *The stop rule's reference resets at an activation* (the stage object is made again), so the bent's balance after the
   structure's activation was measured against the structure's 32 kN imbalance instead of the soil's weight.
6. *A crash:* FemoraX segfaults when HDF5 cannot open a recorder file (two runs writing one file), instead of stopping with
   a message.

**Design.**
1. *The reference:* the largest unbalanced force at a balance's start, kept for the whole run (across stage objects and
   activations), so every balance is measured against the model's full weight.
2. *Adaptive sub-stepping:* each balance first in one piece; when it stops making progress (its best ratio not halved within
   a window of pseudo steps) it returns to the committed state and is done again in 4 pieces, a piece that stalls is split
   in two, to a depth limit; the stage summary reports the pieces. A model that converges today keeps its cost and its bits.
3. *Tie blocks in relaxation's mass:* the groups of equations coupled by exact constraint rows (pile interfaces, rigid links
   and diaphragms, embedded nodes) found from the rows; each block's stiffness probed through the matrix-free operator, its
   dense Cholesky factor formed on the host (FemoraX's own code: no Eigen in production) once per balance, its inverse factor
   applied on the device by team kernels as the explicit mass blocks are; the other equations keep the diagonal mass; a
   balance that starts to diverge returns to the committed state with the block mass doubled, up to a limit; groups above a
   size limit keep the diagonal mass, with a message.
4. *The recorder crash:* a recorder file that cannot be opened stops the run with a message naming the file.
No schema change: it acts inside the `gravity` step and every static stage solved by relaxation.

**Verification.** Unit tests: a small model's tie block equals its probed stiffness; the RC column's balance equals Newton;
a stalled balance takes sub-steps and converges; a diverging block balance doubles its mass. System tests: the bent's
gravity against the damped implicit reference (pile heads within 0.1 %), the plastic basin's answer independent of the
pieces (a reduced model), every converted website example unchanged. The full check; the block kernels on the H200.

**Steps (one commit each):** (1) the reference across stages and the recorder crash; (2) adaptive sub-stepping; (3) the tie
blocks (host, then device); (4) the system tests; (5) docs, support table, handoff. Then the examples: the bent's
`beam_force` recorder exported as VTKHDF `force3D` (Femora), the bent and the basin on FemoraX (the basin's consistent-mass
bricks: implicit shaking or lumped bricks, the user's choice).

**Built (2026-12-17, gg node; 974c919, ca7e6ff, 17c13d6, 3f7ecbe).**
- *The reference* (974c919): kept by the run across stage objects (an activation makes the stage again), so the bent's
  balance after the structure's activation is measured against the soil's weight (before: the structure's 32 kN). A
  recorder file that cannot be opened stops the run with a message naming it (it crashed in the writer thread).
- *Pieces* (ca7e6ff): a load step stalls when its best ratio has not improved by 10 % for as many pseudo steps as it took
  to get there (at least 2,000); it goes back to its committed state and goes on in quarters, a stalled piece halved, down
  to 1/64 (then the step fails with the ratio; since the bent's other angles, below: 1/256, and pieces grow back). The coarse basin (`PurposeStages.AStalledBalanceGoesOnInPiecesAndConverges`:
  basin.py's layers and its clay bowl on 768 bricks) stalls at 1.45e-4 and converges in 4 pieces, within 6.9e-3 of 32
  pieces; Femora's plastic basin (46,080 elements): 13 pieces, 12,060 pseudo steps, 34 s on 32 threads, the basin's centre
  within 6.9e-4 of 40 pieces. A load step in N pieces is LoadControl in N steps (8: 2.1e-8 on the sand column). Every
  converted website example converged without a stall and kept its bits.
- *Tie blocks* (17c13d6, `exec/relax_blocks.{hpp,cpp}`): the groups by a union-find over the active rows' equations; groups
  that share an element in different colours, each colour probed together (the bent: 4 blocks of up to 378 equations, one
  colour, 378 operator applications, 0.23 s; the braced frame's diaphragms 5 blocks of 3 in 2 colours); FemoraX's own
  Cholesky on the host, the inverse factors applied on the device (one thread a row; on GPUs a warp a row for blocks of
  32 equations or more on average, the explicit blocks' layout). Two changes from the plan, both forced by the bent:
  (i) the safety factor 2 multiplies the whole model's mass when blocks are used, not the blocks' alone (with 2 on the
  blocks only the sand around them diverged and the stage ended at 16 times the mass, 61,687 pseudo steps; with 2
  everywhere 16,940 and no divergence): with the blocks the soil next to the piles is no longer over-massed by the ties'
  scaling, and after its switch to its own law it needs the margin too; (ii) a divergence is a tenfold growth of the
  unbalanced force over the piece's start, checked every pseudo step for the first 100 (a diverging motion strains a
  multi-yield sand so far within a few steps that one force evaluation took minutes), and it doubles the whole mass, up
  to 16 times. A strong transient read as divergence costs a restart, never the answer. Groups above 3,000 equations or
  not positive definite keep the diagonal, with a message. Off with several processes for now: a block's equation shared
  with another piece would be updated otherwise by its other holders.
- *Results.* The bent's gravity (elastic, the switch, plastic) 1 min 25 s on 64 Grace threads and 4.4 min on 16 (the
  plastic balance did not converge in 79 min before); its pile heads 3.9708 mm, 1.0003 of the damped implicit 3.9696 mm
  (`system.bent_gravity`). The cap model's static push 640 pseudo steps (495,000 with the diagonal; CG 1,686 iterations)
  at the Krylov solve's head displacement within 7.2e-8. The tie block is exact to its condition number (the pile's
  block 4.5e10: S^-1 K S^-T within 1.1e-6 of the identity; the small blocks 4e-16). Models without ties keep their bits.
- *The bent at every angle* (Femora's experimental example through `model.run()`, 0, 30, 60 and 90 degrees, gravity
  only): 0 and 90 degrees as above (4 pieces each), but 30 and 60 degrees failed twice, each time on a rule above, and
  two rules changed. (i) Divergence: after the sand's switch to its own law the unbalanced force rose to 0.66 of the
  reference at every mass from 1 to 16 times: a transient, not a divergence, yet ten times the piece's start; the stage
  ended at 16 times the mass and stalled. A divergence must now also pass twice the reference force (a stable pseudo
  motion from rest swings the unbalanced force between about plus and minus the applied load). (ii) Pieces: at 60
  degrees pieces of 1/64 still stalled just above the tolerance (1.1-1.8e-5) for part of the load path (its OpenSees
  procedure takes 500 load steps); pieces now go down to 1/256 and, after two in a row that settle, double again up to
  a quarter (adaptive load stepping). Then every angle converges: plastic balances of 16,940 / 141,110 / 176,060 /
  15,780 pseudo steps (4 / 28 / 32 / 4 pieces), 2.6 / 10.3 / 14.4 / 2.3 min on 64 threads; pile heads 3.9708 / 3.9922
  / 3.9916 / 3.9684 mm (no independent reference at 30 and 60 degrees). Femora's plastic basin in purpose stages (its
  bricks' consistent mass kept, the shaking implicit) now takes 8 pieces and 15,130 pseudo steps, its centre 43.336 mm,
  1.1e-3 from 40 pieces (13 pieces and 6.9e-4 before the regrowth). The unit tests' numbers did not change.
- *The H200 (2026-12-17, gh node):* the full check on 3595f59 passed (vista-cpu-debug 453, release 466, ubsan 450, the
  H200 451), the tie-block and relaxation tests included. The bent at 0 degrees through `system.bent_gravity`'s script
  with the CUDA build: pile heads 3.9706 mm (1.00024 of the damped implicit 3.9696 mm; the CPU 3.9708 mm), the gravity
  and 0.05 s of shaking in 30 s (154 s on 64 Grace threads); its plastic balance took 21,120 pseudo steps in 4 pieces
  (the CPU 16,940: the GPU's rounding takes another path to the same balance).
- *Why 30 and 60 degrees are slower (2026-12-17, three runs):* not the piles' material (the script halves their yield
  stress at 30 and 60 degrees; swapped, the counts follow the angle: the piles do not yield in gravity), not the
  orientation (the whole 0-degree model turned by 30 degrees: 7,220 / 17,450 pseudo steps, as at 0 degrees), but where
  the piles sit in the 1 m soil bricks: at 0 and 90 degrees on a plane of brick faces, at 30 and 60 degrees through the
  bricks off-centre (the exact tie's condition 4.6e3 against 3.5e3); the plastic balance then creeps just above the
  tolerance (stalls at 1.0-2.2e-5) and goes on in more pieces.
- *Tie groups on several processes (2026-12-18).* The cutter keeps a tie group in one piece: a constraint row's
  constrained node goes with every element at its retained equations' nodes (`compile/partition.cpp`), so a group's
  equations are held by one piece only. Each piece builds its own blocks from its own rows (a group with an equation
  that another piece holds keeps the diagonal: a safeguard, counted in the summary). The rest is keeping the
  processes in step, since every operator application, norm and maximum is a collective call: whether any piece has
  rows and whether any has a block are the whole model's decisions; every piece applies the operator as often as the
  piece with the most probes (the others with zero probes, whose products they ignore: their block equations are their
  own, so other pieces' probes never reach them); the estimate's norms are the whole model's (each equation counted by
  its owner) and its start vector uses each equation's number in the whole model, so lambda_max is the same on every
  piece and on any cut; a piece without a block keeps its vectors and updates its equations by the diagonal in the
  blocks' coordinates (shared equations always by the diagonal, so their holders update them alike). Test:
  `parallel.pieces_mpi_*`, case `pile_gravity`.
- *Femora (ff44ac42 on `feat/femorax-export`):* `beam_force` recorders export as VTKHDF `force3D` / `localForce3D`
  recorders of their mesh parts' line elements (before: refused); on the bent each pile's recorder equals the region
  force recorder bit for bit.

- *The sweep (2026-12-18, gh node; the H200, the CUDA build of 3595f59, whose gravity code is the committed one):*
  gravity on models nobody tuned the rules on, Femora's experimental bent through `model.export` with one change each
  (`/scratch/08189/amnp95/femorax_sweep_20261218/make_bent.py`): the piles moved inside the 1 m soil bricks (`px`: the
  piles' distance from the bent's centre, 3.809 m in the example; `dy`: both piles and the cap moved across it), the
  bent turned to 30 degrees, PressureIndependMultiYield clay in place of the sand, and soil bricks of half the size. The
  elastic balance, then the plastic one (pseudo steps; pieces when it stalled):

  | model | elastic | plastic | pieces | time | converged |
  |---|---|---|---|---|---|
  | 0 degrees, px 3.809 (the example) | 7,270 | 21,120 | 4 | 30 s | yes |
  | 0 degrees, px 3.809, dy 0.25 | 9,800 | 73,340 | 14 | 80 s | yes |
  | 0 degrees, px 3.809, dy 0.5 | 6,340 | 25,720 | 5 | 33 s | yes |
  | 0 degrees, px 3.5, dy 0.5 (brick centres) | 7,820 | stalled at 4.7e-5 | 1/256 | 67 s | **no** |
  | 0 degrees, px 4, dy 0 (brick faces) | 6,350 | 17,500 | 4 | 25 s | yes |
  | 0 degrees, px 3.75, dy 0.25 | 9,770 | 35,290 | 6 | 44 s | yes |
  | 30 degrees, px 3.809 (the example) | 12,920 | 64,750 | 8 | 75 s | yes |
  | 30 degrees, px 3.809, dy 0.25 | 21,540 | 86,800 | 13 | 104 s | yes |
  | 30 degrees, px 3.809, dy 0.5 | 24,230 | 75,780 | 6 | 99 s | yes |
  | 0 degrees, clay | 8,010 | 11,610 | 1 | 19 s | yes |
  | 0 degrees, bricks of 0.5 m (8 times the bricks) | 8,770 | 142,557 | 7 | 13.4 min | yes |

  The basin, plastic, built by its website script at each of its three sites (the release build of da1061c, 24 Grace
  threads): 880 pseudo steps for
  the elastic balance and 15,130 in 8 pieces for the plastic one at every site, the same balance (the DRM wave starts
  after gravity), 63-64 s each. The ten converted website examples (the braced frame, the four site-response columns,
  the embankment, staged construction, the RC fiber column, the elastic and the plastic basin; the same build, 12
  threads): 200 to 2,660 pseudo steps
  per balance, no stall except the plastic basin's, every answer bit for bit that of their tie-block runs of 2026-12-17
  (the plastic basin within 3.9e-4 of its peak displacement: since the regrowth of pieces it takes 8 pieces where it took
  13).

  So the rules converge on 10 of the 11 bent models, but not on every pile position, and the spread across positions
  (17,500 to 86,800 plastic pseudo steps, 5.0 times) is at the limit the goal set. Two kinds of trouble:
  (i) *a transient read as a divergence.* In the failed model and in the model of small bricks the unbalanced force
  rose to 2.1-2.4 times the reference within the first pseudo steps after the sand's switch, at every mass from 1 to 16
  times (2.43, 2.40, 2.13, 2.13 in the failed one): a motion that more mass does not stop is no instability, yet each
  time the rule doubled the mass. At 16 times the mass every mode is 4 times slower (frequencies go as one over the
  square root of the mass), the stall window's minimum of 2,000 pseudo steps is a quarter as long in pseudo time, the
  balance stalls again and again, and the pieces shrink to 1/256: the failure, and the 13 minutes of the small bricks. The other nine never tripped the rule.
  (ii) *slow plastic balances.* Without a false trip the plastic balance still took 4 to 14 pieces in most positions:
  local damping removes the slowest mode at a rate of about one over the condition number, and yielding sand next to an
  exactly tied pile softens the slowest modes most.

**Relaxation that tells a transient from an instability (plan approved by the user, 2026-12-18).** No fixed number of
the rules is changed to fit a case.
1. *Divergence from the stability bound, not from the force's size.* The pseudo motion is stable when the mass meets the
   density scaling's own bound for the current tangent (each equation's mass at least (1 + alpha) lambda_max D_qq / 4,
   each tie block's at least its stiffness block's). An instability grows without bound; a transient does not, and more
   mass does not remove it. So when the unbalanced force passes today's threshold, the run measures lambda_max of the
   scaled current tangent at the trial state (a power iteration on differences of the force kernel,
   (f(u + e v) - f(u)) / e, about 30 force evaluations, the cost of 30 pseudo steps; the trial state is formed again by
   the next pseudo step) and doubles the mass only when the bound is broken; otherwise it goes on. A force that is not
   finite still doubles the mass at once.
2. *The stall window in pseudo time.* A mass s times larger slows every mode by sqrt(s), so the window's minimum becomes
   2,000 sqrt(s) pseudo steps (the same pseudo time as 2,000 at the base mass). With item 1 the mass stays at its base
   in every model above, so this only keeps the stall rule consistent where the mass must grow.
3. *Then measure again* (this sweep, the examples, the basin): if the plastic balances still spread more than 5 times
   across pile positions, the next candidate is kinetic damping at a stall (Cundall's: the velocities set to zero at
   each peak of the kinetic energy, no parameter), tried on the same sweep before any change to the default.
Verification: the unit tests of relaxation unchanged in their answers (a genuine instability, a mass deliberately too
small, still doubles it: a new test); the sweep above, every model converged; the converted examples and the basin
within the tolerance of today's answers; the bent's pile heads against the damped implicit reference; the H200 and the
MPI pieces. Steps (one commit each): (1) and (2) with their tests; (3) the sweep again, its table here.

**Built (2026-12-18, gg node; checked on the H200 the same evening).** Steps 1 and 2 as planned (`unstable` in
`exec/implicit_stage.cpp`). When the unbalanced force passes the old threshold (or is not finite), 30 power iterations
on differences of the force measure lambda_max of the current tangent in the mass's coordinates (D^-1/2 K_t D^-1/2, or
S^-1 K_t S^-T with the tie blocks; the estimate's start vector, the same on any cut; the step of a Jacobian-vector
product, e = sqrt(eps) (1 + |u|) / |w| in max norms); u and the unbalanced force are restored; the mass doubles only
when 1.25 lambda passes what it holds. A first version took e from the diagonal mass (a force change of 1e-6 of the
reference): with tie blocks, whose equations the diagonal does not describe, e was 1e-15, the difference rounding, and
on 3 processes the elastic pile of `parallel.pieces_mpi_*` (case `pile_gravity`) read lambda 1,537 for 2.48 and doubled
its mass at a transient; with the step above it reads 2.48235 at every state (1.25 lambda 3.103, the estimate 3.121).
The test now requires that case's elastic stages to keep their mass. After a transient the piece measures again only
once its unbalanced force has doubled past the last measured value (an instability grows on). The stall window is 2,000
sqrt(mass factor) pseudo steps. A stage reports its checks (`relaxation_probes`, `relaxation_unstable`; the summary
names the transients passed). Tests: the relaxation unit tests give their answers unchanged (the coarse basin makes no
check; every check of the diverging column finds it unstable, and it doubles as before:
`PurposeStages.ADivergingRelaxationDoublesItsMass`); the ten converted website examples bit for bit their earlier
answers, no check; the MPI build's parallel tests; the CPU presets' check. Seen on the way, not changed: an elastic
model's relaxation has a rounding floor (the pile in `PileRunOpenSeesInterface`: about 1.5e-7 of the reference), and a
tolerance below it makes a balance stall, which pieces cannot help: started in pieces at a tolerance of 1e-7 the pieces
shrank to 1/256 and the stage failed (at the default 1e-5 the floor is far below).

The sweep again (the CPU, 36 Grace cores a model, four models at once; the H200's numbers are in the table above this
plan; pseudo steps of the elastic and the plastic balance, the plastic balance's pieces, its stability checks, the whole
run):

| model | elastic | plastic | pieces | checks | run |
|---|---|---|---|---|---|
| 0 degrees, px 3.809 (the example) | 7,190 | 16,940 | 4 | 0 | 2.7 min |
| 0 degrees, px 3.809, dy 0.25 | 9,810 | 77,850 | 16 | 0 | 11.0 min |
| 0 degrees, px 3.809, dy 0.5 | 7,240 | 28,120 | 5 | 0 | 4.0 min |
| 0 degrees, px 3.5, dy 0.5 (brick centres; failed before) | 7,820 | 33,410 | 5 | 2 transients | 3.7 min |
| 0 degrees, px 4, dy 0 (brick faces) | 7,280 | 17,560 | 4 | 0 | 2.1 min |
| 0 degrees, px 3.75, dy 0.25 | 9,840 | 36,400 | 6 | 0 | 4.8 min |
| 30 degrees, px 3.809 (the example) | 13,190 | 141,110 | 28 | 0 | 18.4 min |
| 30 degrees, px 3.809, dy 0.25 | 23,140 | 91,360 | 18 | 0 | 13.2 min |
| 30 degrees, px 3.809, dy 0.5 | 24,840 | 59,880 | 6 | 0 | 7.6 min |
| 0 degrees, clay | 8,090 | 11,490 | 1 | 0 | 1.7 min |
| 0 degrees, bricks of 0.5 m (144 cores) | 8,760 | 35,110 | 5 | 1 transient | 13.3 min |
| the basin, plastic, Sites 1, 2, 3 (24 threads) | 880 | 15,130 | 8 | 0 | 23-34 s |

What it shows. (i) The model that failed converges. Its unbalanced force passed the watch twice (2.6 and 5.8 times the
reference); both checks found a transient (1.25 lambda 6.80 and 6.81 against the 8.44 the mass holds), the mass stayed,
and 5 pieces followed. Before, every trip doubled the mass, to 16 times, and its pieces shrank to 1/256 without
converging. (With the first version's step the first check read 9.37 and doubled the mass once: 53,718 pseudo steps.)
The bent on 0.5 m bricks, whose plastic balance took 142,557 pseudo steps on the H200 before (every trip doubling the
mass, to 16 times), takes 35,110 on the CPU: its one trip a transient, the mass kept. (ii) Where the watch did not fire,
the run is the same, bit for bit: the 0 and 30 degree models took the pseudo steps of 2026-12-17's CPU runs (16,940 and
141,110), the basin those of its earlier runs. (iii) The CPU and the H200 reach the same balance by different paths
(rounding in yielding sand): 30 degrees took 141,110 pseudo steps on the CPU against 64,750 on the H200. (iv) Item 3 of
the plan is not met: the plastic balances still spread 4.6 times across pile positions at 0 degrees (16,940 to 77,850)
and 8.3 times with 30 degrees (to 141,110), above the 5 times the plan set. So, as the plan says, kinetic damping at a
stall is the next candidate, tried on this sweep before any change to the default: for the user's approval.

The push on 0.5 m bricks (the stiffness study's missing point) still fails, with no check: its elastic push stalls at
2.7, 4.3, 1.6, 1.4, then 1.16, 1.13, 1.15 e-5 as the pieces shrink from the whole step to 1/256, apparently a rounding floor of the
exact tie on that mesh just above the tolerance of 1e-5, which pieces cannot lower. Two questions for the user: a
`tolerance` attribute on purpose `static` steps (a schema addition; `gravity` has one), and whether relaxation should
recognise a floor (the same stall at every piece size) and stop saying so, instead of shrinking the pieces.

**Both decided with the user (2026-12-18) and built the same day.** (i) Schema 1.19, approved with this text:
`static` steps take an optional `tolerance` float64, the largest unbalanced force over the largest force applied so
far at which a load step has converged, in (0, 1); without it 1e-8 with Newton and 1e-5 with relaxation, as before
(`io::StaticStep::tolerance`; the reader, 1.0 to 1.18 still read; three fixtures; the writer's version;
`schema/v0/README.md` 3.11.1). Femora's `model.analysis.static()` does not write it yet (Femora's side, to be asked).
(ii) The floor is named in the failure message, not found by an earlier stop. Checked against every relaxation log of
2026-12-16 to 18 with stalls (103 logs): a rule that stops a load step after three stalls at one point within 1.5
times each other and below ten times the tolerance fires on the failed 0.5 m push (at 0.25 of its load step, where it
then failed), but also on the same push's first run (before the divergence watch) at 0.75 of its load step, where after
five stalls (2.72, 2.09, 1.09, 1.57, 1.27e-5) a piece settled and the step went on; and the bent at 60 degrees stalled
at 1.05, 1.85, 1.48e-5 at one point and converged. So an early stop could refuse a balance that still progresses: a
step still goes down to 1/256, and when it fails there its message adds, if it stalled at least three times at that
point and never above ten times the tolerance, the stalls' range, the pieces it tried and the tolerance that lets it
pass (`exec::relaxation_floor_hint`; test `PurposeStages.AStallAtTheRoundingLimitSaysSo`, the push's own stalls). No
run that converges changes.
Kinetic damping at a stall (item 3 of the plan above) is deferred by the user as a future idea (2026-12-18): not built.

## Stages, Femora's export and multi-GPU: decisions with the user (2026-12-01; plans to follow)

**Stages by purpose.** Femora states what a stage is for; each backend decides how. Three kinds: *geostatic* (the
model at rest and in balance under its permanent loads, time reset to 0, those loads held after it), *static* (loads
applied slowly: a pushover, a surcharge) and *dynamic* (to a final time). In FemoraX: geostatic by dynamic relaxation
with a fixed internal sequence (soil weight with the soil elastic and the soil-structure ties held; the ties connected
stress-free; the soil to its own law and balanced again), every element, material, tie and damping declaring what it
does in each stage kind (as materials declare their material stage today); dynamic explicit at a safety factor of the
stable step, implicit only on request. The recording interval belongs to each recorder, not to the stage. For
OpenSees, Femora writes a default analysis for each stage kind (today's gravity sequence for geostatic). Open: whether
the structure's weight comes after the ties connect (a construction sequence), and whether geostatic always includes
the switch to the materials' own law. The detailed per-step settings stay available. This replaces the prototype
switches FEMORAX_PILE_CONNECT_AFTER and FEMORAX_STATIC_RELAXATION; the plan and its schema text come for approval.

**Femora's direct export.** Femora writes FemoraX's model file itself: `model.export(path)` (the main export; the
format from the extension or `format=`, HDF5 first) calls `export(out)` on every component, each writing its own part
into a format-neutral writer; OpenSees stays the translation (`to_tcl()`, `export_to_tcl()`). The schema
specification stays in FemoraX; the shared Python writer (`schema/v0/writer.py`) becomes a small package Femora
imports for the export. The Tcl converter becomes the test reference: for every Femora example the direct export and
the converted Tcl give the same model file. FemoraX never imports Femora; Femora imports only the writer.

**Multi-GPU and multi-node.** One process per separate memory: one per GPU, or one per CPU node (later perhaps one per
Grace chip) with threads inside; no pieces within one memory. Femora's partitions are for OpenSees only: the export
writes the whole model, and FemoraX cuts it at start-up into as many pieces as processes (a geometric cut weighted by
each element type's cost measured at start-up, plastic materials at their yielding cost; tie groups such as a
building with its floors or a pile group with its cap kept in one piece; METIS (Apache-2.0) only if the borders prove
too large; ParMETIS is not usable). Every element in one piece; border nodes with one owner and ghost copies; each
step the border forces are summed by the owner (in piece order: deterministic) and the new values sent back, the
border elements first so the exchange overlaps the interior's work. Each recorder still writes one file, whatever the
number of pieces. The run reports the pieces' imbalance and border sizes. Test: the same model on 1, 2 and 4 pieces
gives the same answer to rounding. Femora's job description becomes backend-neutral (nodes, GPUs or cores per node),
translated per backend (OpenSees: one process per core; FemoraX: one per GPU or node).

**The order (agreed 2026-12-01):** (1) close milestone 4 (schema 1.15, todo 23, the GPU checks owed, the full check,
the milestone review); (2) the stages by purpose (plan and schema text first); (3) multi-GPU and multi-node (plan
first), explicit then implicit; (4) Femora's direct export (the FemoraX side: the writer package, a model-file
comparison tool; the Femora side after). Until (4), the Tcl converter feeds FemoraX, with an option that turns a
Femora-style gravity sequence into a geostatic stage.

## Activation and deactivation: staged construction (design agreed with the user 2026-12-01; schema text awaiting approval)

**What the user decided.** Not a geotechnical "geostatic" stage but a general tool for any model (soil, dams, tunnels,
mechanical assemblies, soil-structure systems): parts of the model are activated and deactivated during the analysis.
- Process actions `activate` and `deactivate` name a region (`/regions/<name>`: element tags, defined once, resolved by
  FemoraX) or list element tags; everything inside FemoraX works on element tags.
- Activation is stress-free: an element's starting shape is the current deformed shape (its displacements at the
  action are its reference), its material starts from its initial state, its mass, weight and damping switch on.
- Nodes that no active element uses are frozen; a node that becomes active starts at zero displacement in its own
  terms (new parts: their nodes are at their original coordinates), with zero velocity. At an activation the run
  prints how far the shared nodes had moved.
- Ties connect without force when both sides are active, and are held while either side is inactive (the prototype's
  offset c = -W u, generalized to every constraint row).
- Every element, material and tie declares what activation means for it; a new component adds that declaration.
- Femora offers recipes built from the actions (an SSI initial state: the soil at rest, elastic then plastic; the piles,
  cap and building activated; at rest again); OpenSees gets the closest equivalent, with a warning where it differs.

**Semantics in detail.**
- An element named in an `activate` action is inactive from the start until that action (unless a `deactivate` names it
  first); every other element starts active. Actions take effect between analysis stages, in process order.
- `deactivate`: the element's force, mass, weight and damping switch off, so the forces it carried are released onto
  what remains (an excavation unloads its walls); its state is kept but unused. Activated again, it starts afresh
  (stress-free from that moment).
- An equation is active when an active element touches it, directly or through a constraint row. Inactive equations
  keep their displacement, have zero velocity and acceleration, take no load, and are left out of the explicit updates
  and of the implicit and relaxation solves (identity rows). Nodal masses and loads on them wait until they are active.
- `equalDOF` (and the laminar boundary) merges equations in the DOF numbering, so it always acts: a node of an inactive
  element tied by `equalDOF` moves with its group. Ties to parts built later use constraint rows (embedded nodes, rigid
  links and diaphragms, the pile interface), which hold and connect as above.
- Recorders: frozen nodes report their held values; inactive elements report zeros in element output.
- Refused for now, with a message: DRM-layer elements and FemoraX's (hidden) pile spring elements in an action.

**Design in FemoraX.**
1. *Compile step:* each element's activity signature (the actions that name it) from the process; batches keyed by
   (pair, signature), so elements that switch together share batches and a batch is wholly active or inactive; per
   batch its element masses kept on the host, so the lumped mass, the ground mass, the nodal-mass shares and the
   explicit mass blocks can be formed for any set of active batches. A model without actions has one signature: the
   same batches, the same bits as today.
2. *Kernels:* inactive batches are not launched (force, subset, operator, diagonal, stored tangent, stable step; element
   output gives zeros); a batch that turns inactive has its gather slots zeroed once. A batch activated late holds a
   reference displacement per element and DOF (`u_ref`, `ndof x padded`), subtracted in one shared gather helper that
   every kernel uses (`ue = u(q) - u_ref`); batches without it read as today.
3. *Equations and rows:* an equation activity mask on the device used by the explicit updates, the implicit and
   relaxation solves and the loads; every constraint row with an offset (zero at the start) and an activity flag.
4. *Process actions in run_model:* `activate` / `deactivate` set the batch flags, store `u_ref` (from the current u),
   reset the material state of the activated elements, update the equation and row masks (connecting rows with their
   offsets), and recompute the masses on the host for the next stage.
5. The pile prototype (`FEMORAX_PILE_CONNECT_AFTER`) becomes "activate the piles' beams after the soil's gravity", and
   the switch is removed.

**Schema 1.16, proposed text (a backward-compatible addition; to be approved before any reader change):**
- `/regions/<name>` *(optional, 1.16)*: dataset `elements` int32 [N]: element tags (each must exist, each at most once);
  attr `label` string *(optional)*. A named set of elements for process actions (and later for damping).
- `/process/<index>` kinds *(1.16)*: `activate` and `deactivate`, with attr `region` string (a `/regions` name) and/or
  dataset `elements` int32 [K] (element tags); the elements named are the union, at least one. Meaning as above
  (stress-free activation; release on deactivation; frozen nodes; ties held and connected without force). Invalid
  (exit 4): an unknown region or element, an empty action, a region with a duplicate tag. Unsupported (exit 3):
  DRM-layer elements, pile spring elements.
- FemoraX-only (compatibility level 3): Femora's OpenSees export writes the closest equivalent (elements created after
  the earlier stages, `remove element`) and warns.

**Verification.**
- A column built in lifts (elastic, 1D): each lift activated on the column at rest, then balanced; the stresses equal the
  whole column's, the displacements equal the closed form of staged construction (a point moves only under the lifts
  placed after it existed).
- Excavation: the top layer deactivated from a column at rest; the rest rebounds by the closed form.
- Stress-free activation: an element activated on displaced nodes gives no force; its material state is the initial one.
- The pile model of the SW4 basin (5 storeys): the piles' beams activated after the soil's gravity equal the
  prototype's run (the nine tips 94 MN).
- Frozen parts: an explicit run with an inactive building keeps its nodes still, without a division by its zero mass.
- Every kernel variant gives the same bits with active and inactive batches; a model without actions gives today's
  bits; the H200.

**Steps (one commit each):** (1) the compile step: signatures, batch keys, activity of batches, equations and rows, the
masses for a set of active batches; host tests. (2) the kernels and run_model's actions, in memory (`io::ProcessStep`
gains the two actions before the reader does); the tests above. (3) the pile prototype replaced. (4) schema 1.16
after its approval: reader, fixtures, writer, converter. (5) the H200, the support table, docs/deviations.md.
Step 4 done (2026-12-02, the text approved by the user as proposed): the reader (1.16; 1.0 to 1.15 still read;
`/regions/<name>`, the kinds `activate` and `deactivate`), ten fixtures, the writer's version, schema/v0/README.md
(3.11, 3.12), the DRM setup refuses a DRM-layer element named by a step (UnsupportedComponent). The converter's
`--activate-after STAGE:GROUP,...` writes a region and an activate step (it replaces the app's developer switch
FEMORAX_ACTIVATE_AFTER, removed: the same run bit for bit); `system.braced_frame_vs_stored_opensees` runs the braced
frame with its braces activated after gravity, whose gravity deflection equals the frame without braces within 1.7e-16.
The converter reads OpenSees' form too: an element created after the first analysis stage is activated where it
appears, `remove element tag` deactivates (the braced frame with its braces written after gravity: the same bits as
`--activate-after`; `remove element` checked by hand). Step (3) done (2026-12-02): the prototype removed
(`RunOptions::pile_connect_after`, FEMORAX_PILE_CONNECT_AFTER, the switchable rows); the piles are activated after the
soil's gravity with an activate step instead (the rows' offsets are activation's own).

## Femora's direct export: Femora writes it (decided with the user, 2026-12-02)

The first proposal (2026-12-01: a `femorax_schema` Python package in this repository holding a `ModelFile` writer that
Femora would import) is dropped. The user: the export is Femora's to implement, not FemoraX's. That is the contract this
document already states ("Model file": Femora owns the exporter, FemoraX owns the reader and the specification), and
it keeps the dependency one way: FemoraX never imports Femora, and Femora needs nothing from FemoraX to write a file.

- **Femora (the user's side; `../Femora` is read-only here):** `model.export(path)` and `export(out)` on each
  component (the names decided 2026-12-01), with its own small HDF5 writer (h5py) following `schema/v0/README.md`.
- **FemoraX (nothing new to build):** the specification and its version, the reader, `femorax check` (exit 0 valid,
  3 unsupported, 4 invalid, with a message naming the item), the example files (`schema/v0/make_example.py`), the
  comparison tool `schema/v0/compare_models.py` (built 2026-12-01: two model files entry by entry, floats within a
  tolerance of each dataset's scale), and the Tcl converter as the test reference.
- **Keeping the two in step without shared code:** Femora's tests run `femorax check` on what they export; FemoraX's
  system tests compare Femora's direct export of each example with the file converted from Femora's Tcl
  (`compare_models.py`, exit 0), once the export exists.

**Built on Femora's side at the user's request (2026-12-02):** on a branch of Femora (`feat/femorax-export`, local, not
pushed), first step: `femora/io/model_file.py` (`ModelFile` / `ModelFileGroup`: the file's types), `femora/io/
export_model.py` (the layout: nodes, element groups, masses, constraints, damping, time series, the process with the
patterns and recorders it names), `Model.export`, and `export(out)` on the components of the site-response examples
(ElasticIsotropic, PressureDependMultiYield, PressureIndependMultiYield, stdBrick, SSPbrick, Rayleigh, Path, Constant,
Linear, UniformExcitation, the Node and VTKHDF recorders, the analysis and its components, the actions), each component
without one refused by name. Femora's nonlinear layered soil column exported directly is `compare_models.py`-equal to the
file converted from its Tcl (only metadata and the recorder's name differ), and the two give identical VTKHDF output in
FemoraX. Found with it: FemoraX wrote recorder files with a literal `$pid`, against the schema's path rule (`$pid` is 0);
fixed (`resolve_pid` in `exec/recorders.cpp`, test `Implicit.PidInARecorderFileIsPartitionZero`).
Second step (707fcb25, the same day): structures: uniaxial Elastic and Steel01; Elastic, Fiber, Aggregator and Parallel
sections (a fiber section's patches and layers written as the fibers OpenSees cuts them into, `section/fiber/_cells.py`,
bit for bit the converter's on every patch and layer type); 3D transformations with joint offsets; dispBeamColumn,
nonlinearBeamColumn, trussSection; rigid links and diaphragms; Plain patterns with nodal and beam element loads;
ghost-node cells (the floor-mass nodes) left out of element groups, damping regions and recorders. Femora's braced frame
(its global Tcl `rayleigh` action given as Rayleigh damping on the building's region: a Tcl action cannot be exported)
runs in FemoraX as the converted file within 1.1e-10 of the peak displacement, and bit for bit once the masses agree: the
Tcl export writes nodal masses with 8 digits (and coordinates with about 6). Third step (c3878444): Uniform damping,
H5DRM patterns, the embedded beam-solid interface as `/interfaces/piles` (the exporter no longer refuses every
interface), Penalty and Lagrange handlers written as Transformation. Femora's laterally loaded pile exports the same
interface as its converted Tcl. The system test `system.femora_direct_export` (tests/system/femora_export/) runs the
soil column and the frame both ways and compares the runs, and compares the pile's interface and nodes
(`compare_models.py --group`); skipped while femora has no `Model.export`. Femora's suite on the branch: the 4 failures of
main, 1037 passing (17 export tests). Fourth step (10c77b07): embedded nodes (the `ASDEmbeddedNodeElement` cells of
Femora's embedded-node interface) written as `/constraints/mp/embedded_node` rows (host -1, the four corners), the same
rows as the converter's on Femora's embedded-foundation test model; `/process` written even without steps. With it every
Femora component that has a form in the schema is exported. Decided with the user (2026-12-02): the actions below stay
refused; elasticBeamColumn is written as a dispBeamColumn with two Gauss points and its Elastic section (61d03bbd; the
same stiffness, the rotary inertia added; docs/deviations.md), which Femora's elastic cantilever tutorial checks against
P L^3 / (3 E I) in `system.femora_direct_export` (OpenSees 955ceb0 fails on the tutorial's section form: uninitialized
`Avy`, `Avz` in ElasticBeam3d); an activation API in Femora is planned first; the branch stays local. Refused
by name, each needing a schema form or FemoraX support first: Femora's actions wipe, reset, exit, setParameter, removing
patterns and Tcl; element recorders
(beam_force, the interface's); algorithms other than Linear, Newton and ModifiedNewton, convergence tests other than
NormUnbalance, NormDispIncr and EnergyIncr, integrators other than Newmark, the explicit ones and LoadControl; time series
other than Path, Constant and Linear; multiple-support patterns and imposed displacements; PML3D, SSPquad, contact
elements; DruckerPrager, J2CyclicBoundingSurface, LinearElasticGGmax; Uniaxial, shell and special
sections; modal and secant-stiffness damping; node regions. Activation and deactivation have no Femora API yet (the
user's to design).

## Activation in Femora: the plan (for the user's approval, 2026-12-02)

**What exists.** FemoraX runs staged construction (schema 1.16, "Activation and deactivation"): `activate` and
`deactivate` process steps naming elements, stress-free activation, frozen nodes, ties held until both sides are active.
Femora has no such action, so today only the Tcl converter reaches it (`--activate-after`, or OpenSees' form: elements
created after the first analysis stage, `remove element`).

**Femora's API (additions only).** `model.actions.activate(meshparts=None, elements=None)` and
`model.actions.deactivate(meshparts=None, elements=None)`: mesh parts by object, name or tag (the unit users think in:
"piles", "cap", "building") and element tags, their union, at least one element; added to the timeline with
`model.process.add_step(action, "...")`. The actions are model-aware like `update_material_stage_to_plastic`, so the
mesh parts are resolved when the model is exported: the cells of the parts (`MeshPartTag_celldata`) give element tags
(start tag + cell index); ghost-node and embedded-node cells are left out (they are not elements); a tag that does not
exist is refused.

**The FemoraX export.** `export(out)` writes the step: `kind` `activate` or `deactivate` and the dataset `elements`
(sorted tags). No `/regions` group (optional in the schema; a region per mesh part could be added later for messages).

**The OpenSees Tcl: the hard part.** OpenSees has no stress-free activation; its elements compute strains from the
nodes' total displacements. Option A (recommended): every element is written at the start as today, so every node,
constraint, interface, mass and load stays where it is; right after the elements, Femora removes the elements that an
`activate` step names before any `deactivate` (`remove element <tag>`), and fixes the DOFs of nodes that only those
elements use (so static solves are not singular); at the `activate` step the action writes the elements again with their
own `to_tcl` and frees those DOFs (`remove sp <node> <dof>`); `deactivate` writes `remove element`. This needs one added
block in `femora/io/export_tcl.py` after the elements (the only change to existing code), and the action's `to_tcl` reads
the mesh. Option B, creating the elements only at their step (OpenSees' own form, which the converter reads), would move
nodes, constraints, masses and interfaces of those elements later in the Tcl: much more of the exporter changes.
Differences OpenSees keeps, written as a warning by the Tcl export and recorded in docs/deviations.md: a re-created
element starts from the nodes' current displacements (not stress-free: under gravity it carries load at once); the fixed
nodes carry reactions until their elements are active; an interface (embedded beam or embedded node) that ties an
element activated later is refused for OpenSees in this first version.

**Tests.** Femora: the steps' export (tags; the union of mesh parts and tags; ghost cells left out; refusals); the Tcl
text (the removal block, the re-creation, `remove sp`). FemoraX: `system.femora_direct_export` gains Femora's braced frame
with its braces activated after gravity through the new API: the direct export equals the file the converter makes with
`--activate-after` (and runs the same), and FemoraX's converter learns option A's Tcl (an element removed before the
first analysis and created again later is activated there), so Femora's Tcl converts to the same file. An OpenSees run of
the same Tcl checks that it runs, its difference (the braces' gravity load) reported, not compared.

**Steps (one commit each):** (1) the actions, their export and Femora's tests; (2) the Tcl translation and its tests;
(3) the converter and the system test; (4) docs/deviations.md, the support table, Femora's docstrings. About 2 to 4 hours.
**Decided with the user (2026-12-02):** the API as written; **FemoraX only for now**: the actions' `to_tcl` raises
NotImplementedError (naming the FemoraX export as the way to run them) until OpenSees' form is decided, so options A and B
wait and `export_tcl.py` is not changed; built in the next session. The steps become: (1) the actions, their export and
Femora's tests, `to_tcl` refusing; (2) the system test: the braced frame with its braces activated after gravity through
the API, the direct export against the converter's `--activate-after` file (equal, and the same run); (3) the docs.

## Stages by purpose: the plan (approved by the user, 2026-12-04)

**The principle.** The model says what each stage is for; each backend decides how. Femora's process today holds the
*how* (integrator, algorithm, test, system: OpenSees' vocabulary); it gains stages that state the *what* (bring the
model to rest, push it, shake it to a final time), and each backend turns them into its own procedure. Nothing is
removed: the detailed OpenSees components stay the expert path, and FemoraX keeps reading them.

**Three layers in Femora's process.**
1. *Purpose stages* (new): `model.analysis.gravity()`, `model.analysis.static(steps=...)`,
   `model.analysis.dynamic(final_time=...)`. Each has `export(out)` (one step of the FemoraX file) and `to_tcl()` (the
   default OpenSees procedure, written once and spelled out in its docstring), and an `opensees=` override (a detailed
   `Analysis`) for users who want to tune the OpenSees side.
2. *Actions between stages*: `activate` / `deactivate` (the approved plan, "Activation in Femora"), load patterns,
   recorders, `set_time` (existing).
3. *The detailed components* (unchanged): `Analysis(...)`, `model.analysis.transient(...)`, `static(...)` with its
   components. `model.analysis.static()` takes its components as optional arguments: with them it is today's detailed
   analysis (every existing call unchanged), without them the purpose stage (approved by the user, 2026-12-04).

**Which parts are active** (schema 1.16's rule, unchanged): an element named in an `activate` step is inactive from the
start until that step (unless a `deactivate` step names it first); every other element starts active. A construction
sequence needs no special stage:

```python
model.process.add_step(model.analysis.gravity())                   # the soil at rest
model.process.add_step(model.actions.activate(meshparts=["piles", "cap", "building"]))
model.process.add_step(model.analysis.gravity())                   # balanced again with the structure's weight
model.process.add_step(drm_pattern)
model.process.add_step(model.analysis.dynamic(final_time=35.0))
```

**Decided with the user (2026-12-04).** The names `gravity`, `static`, `dynamic` under `model.analysis`; `gravity()`
switches stage-capable materials to their own law by default (`plastic=False` keeps them elastic); OpenSees' `dynamic`
takes the time step of the loads' records by default, or a `dt` given for OpenSees; Femora's partition count stays in
the assembler for OpenSees (the FemoraX export ignores it, FemoraX cuts the model itself) and moves to a backend-neutral
job description later.

**Schema 1.17 (approved by the user, 2026-12-04, as proposed; a backward-compatible addition to `/process/<index>`):**

| `kind` | Attributes | Meaning |
|---|---|---|
| `gravity` | `plastic` uint8 *(optional, 1)*; `tolerance` float64 *(optional, 1e-5)* | Brings the model to rest under the loads active at this point (element body forces and the active patterns), then holds them (`loadConst`) and sets the time to 0. With `plastic` = 1, materials with an elastic stage that are still elastic are balanced first, then switched to their own law and balanced again. FemoraX balances by dynamic relaxation; `tolerance` is the largest unbalanced force over the largest applied force |
| `static` | `steps` int32 > 0; `solution` string *(optional: `"newton"` (default) or `"relaxation"`)* | Applies loads in `steps` equal steps: pseudo-time from t to t + 1, the patterns following their own time series (LoadControl at 1 / `steps`); loads held before stay; the loads are held after it |
| `dynamic` | `final_time` float64; `scheme` string *(optional: `"explicit"` (default) or `"implicit"`)*; `dt` float64 *(required for implicit)*; `safety` float64 *(optional, 0.9)* | Runs from the current time to `final_time`. Explicit: ExplicitDifference at `safety` times the stable step FemoraX computes; implicit: Newmark (average acceleration) with Newton, at `dt` |

**Steps (one commit each).**
- *A. FemoraX.* (1) Schema 1.17: the reader, a fixture per rule, the writer's version, README 3.11. (2) `run_model`: each
  new step on the existing machinery (relaxation, the material-stage switch, `loadConst`, `setTime`, LoadControl with
  Newton, the explicit stage with its stable step, Newmark), on pieces too. (3) Tests: each new step against the
  detailed steps it stands for; the construction sequence against the closed forms of staged construction; several
  processes; the H200.
- *B. Femora's branch `feat/femorax-export`* (additions only, Femora's docstring standard). (1) The activation actions
  (their `to_tcl` refuses). (2) The three purpose stages with `export`, `to_tcl` and the `opensees=` override; the
  optional components of `static()`. (3) Optional: `model.process.summary()` (which parts are active at each stage).
  (4) Femora's tests.
- *C. One model, both backends.* Purpose-based versions of the soil column, the braced frame (gravity then shaking;
  gravity then a pushover) and the pile building built in stages (FemoraX only); each through OpenSees (`to_tcl`) and
  FemoraX (`export`), compared and stored as system tests with their tolerances explained.
- *D. Close.* Docs (this section, the support table, deviations, CLAUDE.md's milestone line); the full `check.sh` and
  Femora's suite; the milestone review; a report page; the Femora branch ready for the user's review (not pushed).

**A, steps 1-3 done (2026-12-10, Lonestar6).** Schema 1.17 is read (`/process` kinds `gravity`, `static`, `dynamic`;
`schema/v0/README.md` 3.11.1; 24 fixtures). Each step runs as the detailed stages it stands for
(`io/purpose_stages.hpp`), so it works wherever they do (pieces of a multi-node run included):
- `gravity`: dynamic relaxation in one load step of the active patterns (pseudo-time t to t + 1); with `plastic` (the
  default) the materials with an elastic stage that are still elastic are switched to their own law and balanced again
  (relaxation in a load step without an increment); then `loadConst` and the time set to 0.
- `static`: LoadControl in `steps` equal steps, each solved by Newton (an internal convergence test: the largest
  unbalanced force over the largest force applied so far in the run, relaxation's measure, 1e-8 in at most 25
  iterations) or by relaxation; the loads held after it.
- `dynamic`, implicit: Newmark (average acceleration) with Newton and the same test, Femora's recovery (3 sublevels of 4
  substeps), in equal steps of at most `dt` to `final_time`. Explicit: ExplicitDifference in equal steps of at most
  `safety` times the stable step; when the periodic re-check finds the stable step lower (a soil that stiffens under
  confinement), the rest of the stage goes in equal steps of at most `safety` times the new one, the velocity bridging
  the two steps with their mean (OpenSees' explicit schemes keep a step: a FemoraX choice, reported in the summary).
Tests (`PurposeStages.*`): each step against the detailed steps it stands for, bit for bit (gravity with elastic
materials and with PressureDependMultiYield's switch; explicit and implicit dynamic steps); a construction sequence
(gravity, a layer activated, gravity) against the closed form of staged construction within 1e-9; a static step's load
path and its held loads; the explicit step shortening in a sand column under a growing surcharge.

**B, Femora's API (2026-12-10, Femora's branch `feat/femorax-export`, already on Femora's main 97a5dc91; not pushed).**
Additions only. `model.analysis.gravity(plastic=True, tolerance=None, opensees=None)`,
`model.analysis.dynamic(final_time, scheme="explicit", dt=None, safety=None, opensees=None)` and
`model.analysis.static(steps=..., solution=None, opensees=None)`, whose analysis components became optional: with every
component it is today's registered Analysis (every existing call unchanged), with none the purpose stage, with some a
ValueError naming the missing ones (`components/analysis/stages.py`: `GravityStage`, `StaticStage`, `DynamicStage`,
process actions, not registered). Each writes its schema 1.17 step (`export`; the exporter now writes 1.17) and a
default OpenSees procedure (`to_tcl`), spelled out in its docstring, or the Tcl of the `opensees` components: gravity as
Femora's basin example (static, ModifiedNewton factored once, EnergyIncr 1e-8, LoadControl 0.1 for 10 steps; with
`plastic` the material stage switched and 10 steps of LoadControl 0 at EnergyIncr 1e-5; `loadConst -time 0.0`); static
as Newton with LoadControl 1 / steps and `loadConst`; dynamic as Newmark (1/2, 1/4) with Newton, EnergyIncr 1e-8 and
Femora's recovery (3 levels of 2 substeps) at `dt`, or at the smallest time step of the model's records (its uniform
excitations' Path series, its H5DRM files) when `dt` is not given; UmfPack with RCM, or Mumps with ParallelRCM for a
model partitioned for OpenSeesMP. `model.actions.activate(meshparts=None, elements=None)` and `deactivate`
(`components/actions/activation.py`): mesh parts by object, name or tag and element tags, resolved to the element cells'
tags at export (ghost-node and embedded-node cells left out), written as schema 1.16's steps; their `to_tcl` raises
NotImplementedError naming `model.export` (OpenSees' form is for later). Tests (`tests/analysis/test_purpose_stages.py`,
`tests/actions/test_activation_actions.py`): 16, the exported steps' attributes, the default procedures, the refusals;
the docstring examples run in Femora's documentation tests. FemoraX's `system.femora_direct_export` gained the braced
frame with its braces activated after gravity through the API, against its Tcl converted with `--activate-after`.
`model.recorder.node`, `mpco` and `pile_mpco` warn as deprecated (DeprecationWarning: shown to scripts that call them,
not to Femora's own tools), kept for OpenSees runs; nothing is removed. The FemoraX export keeps writing Node recorders
until VTKHDF recorders of a node or element selection exist (part 7 of "Scale-out", schema 1.18, asked), so no model
loses its station output meanwhile; then it refuses them, naming VTKHDF. Femora's suite: 1,063 passed, the 3 failures
those of the branch head before (an interface manager and a workflow-docs test). Commits 00f268f5 and de547dd1 on the
branch.

**Stop points** (the long run halts only for these): schema text not approved; pushing or opening a pull request; batch
jobs; a new dependency; changes to existing Femora behaviour beyond the approved `static()`; results that move the
stored OpenSees comparisons beyond rounding. **Later:** the partition count in a job description, activation's OpenSees
form, the merge of Femora and FemoraX (a plan first).

**Extensions (decided with the user, 2026-12-04).**
- *Order: FemoraX first, then Femora's API in one pass,* so Femora writes against a schema that has stopped moving:
  (A) the stages in FemoraX; (E) scale-out; (F1) the scaling jobs; (B) Femora's API, its branch first brought up to
  Femora's main (`git pull`); (C) the verification tutorials; (F2) the benchmark page; (D) close. Until B, FemoraX's
  tests build their models as today (the Tcl converter, models made in the tests).
- *(E) Scale-out toward 10 to 15 billion elements* (the user's long-term size): each process reads, cuts and numbers
  only its part (no whole-model structure on any process); global node, element and equation numbers in 64 bits, each
  piece's local numbers 32-bit (performance rule 4); **each recorder stays one file** (the decision of 2026-12-01),
  written by every process at once with parallel HDF5 (`phdf5/1.14.6` on Vista: the same HDF5, built with MPI)
  instead of gathered to the first process; VTKHDF recorders of a region of the model (a few nodes, a surface, a
  section), so a small node region replaces a station recorder; a generator that writes large layered boxes directly
  in chunks (Femora builds meshes in memory). Schema additions it needs (region recorders, 64-bit tags) are drafted and
  asked first; work that does not depend on them goes on meanwhile.
- *(F1) Scaling jobs* on Vista, **fully plastic soil** (the worst case, the user: gravity, the switch to plastic, then
  shaking that yields the soil everywhere; the stepping timed apart from the setup): 500 million SSPbrick elements with
  PressureDependMultiYield (about 4.5 KB per element, 2.3 TB: about 28 gh or 12 gg nodes) on gh and on gg nodes, GPU
  against CPU in time and node-hours (a gg node holds about 2.5 times a gh node's 96 GB); stdBrick fully plastic as large
  as one job allows (about 27 KB per element: about 200 million on 64 gh nodes, 250 million on 32 gg nodes); 500 million
  stdBrick (13.5 TB) needs a larger job than Vista's limits (gh 64 nodes, gg 32 nodes, 48 h per job: checked
  2026-12-04), so later, by a request to TACC. Weak and strong scaling; OpenSees and OpenSeesMP on the same models where
  they can run. The budget (set with the goal): jobs of up to 64 gh or 32 gg nodes and 2 hours each, 400 node-hours in
  total, the OpenSeesMP runs included.
- *Recorders: VTKHDF is the one output.* OpenSees has a VTKHDF recorder too, so both backends write the same files and
  `femora.results` reads both. FemoraX keeps reading the Node recorder (removing it is a major schema version; the stored
  OpenSees comparisons use it) with no new features; new work goes into VTKHDF only (regions, every response the solver
  has, interval and single precision per recorder, parallel writing). In Femora the text and MPCO recorders are
  deprecated, not removed (OpenSees users keep them): the new API, the FemoraX export and every new tutorial use VTKHDF,
  and the FemoraX export refuses the others with a message naming VTKHDF.
- *(C) Verification: OpenSees and FemoraX,* a tutorial gallery on Femora's branch, in the style of the existing learning
  cards: the elastic cantilever (closed form), the layered elastic soil column (with the analytical transfer function),
  the nonlinear layered soil column, the steel braced frame (gravity then shaking; gravity then a pushover), an RC fiber
  column under cyclic push, the laterally loaded pile with the embedded beam interface (OpenSees converging to FemoraX
  as its penalty grows), the DRM box (the free field), Uniform damping (a mode's decay, the two fits), construction in
  stages (FemoraX against the closed form; not in OpenSees yet). Each page: the model in purpose stages, both runs
  overlaid with the same procedure (rounding), each backend's own defaults beside it with the reason for their
  difference, the largest difference, the deliberate deviations with their evidence; each page backed by a FemoraX
  system test so it stays true.
- *(F2) Performance and scaling,* a page on Femora's branch: one node (OpenSees on one core and OpenSeesMP on a node
  against FemoraX on the Grace CPU and the H200, soil columns of 10 thousand to 30 million elements, the frames), weak
  and strong scaling from the jobs, the hardware, versions, commands and raw CSV for every number.

## Multi-node: the plan (design agreed with the user 2026-12-01; the goal set that day)

The decisions are in "Stages, Femora's export and multi-GPU". The plan in detail:

**Processes and devices.** One MPI process per separate memory: per GPU (Vista gh: 1 a node; Stampede3 h100: 4; Lonestar6
gpu-a100: 3), or per CPU node (later perhaps per Grace chip) with OpenMP threads inside. Launched as any MPI program
(`srun -n N femorax run model.h5`, `ibrun`); each process picks its GPU from its local rank. One process is today's run,
unchanged.

**Build.** MPI optional (`FEMORAX_ENABLE_MPI`; Vista: OpenMPI 5.0.5 with UCX, CUDA-aware). A thin layer `src/parallel/`
(`Comm`: rank, size, reductions of scalars and short vectors, the border exchange of device buffers, staged through the
host when MPI is not CUDA-aware); no MPI type outside it, as no solver type outside `src/solvers/`. Without MPI the layer
is a one-process stub, so every test and build keeps working.

**Reading and cutting.** Every process reads the whole model file (the host model is small next to the device state;
reading only its part comes later). The DOF numbering stays global (deterministic, as today); FemoraX then cuts the
elements into as many pieces as processes:
- a weighted recursive coordinate bisection over the element centroids (deterministic: the same pieces for the same
  model and process count), each element weighted by its type's cost (a table from the benchmarks: elastic brick 1,
  plastic soil brick, beams by sections and fibers; later measured at start-up);
- tie groups kept whole: elements coupled by an exact constraint row with a mass block (a rigid diaphragm's floor, a pile
  of OpenSees' interface with the soil it follows, a building's members) are joined first and cut as one unit;
- a report: each piece's weight against the mean, its elements and its border equations.

**Each piece.** Its own elements; a node is owned by the piece of its lowest-numbered element (a fixed rule), the others
that touch it hold a ghost copy; an equation is owned by the owner of its lowest DOF's node. Each piece compiles its own
part (batches, maps, masses, geometry) in a local equation numbering, with the lists of equations it shares with each
neighbour. Constraint rows: the piece owning a constrained node computes the slot, its retained equations being local
or ghost.

**Explicit step.** Each piece computes its elements' forces into its local vector; the ghosts' contributions go to their
owners, which add them in piece order (deterministic) and update their equations; the new displacements and velocities
of shared equations go back to the ghosts. The masses are summed the same way once per stage. Then: the border elements
first, the exchange started, the interior elements while the messages travel, then the update. The stable step (min),
the NaN check (max), relaxation's ratio and the stage summaries: reductions.

**Implicit and static stages.** The operator and its diagonal exchange like the force; every dot product is each piece's
sum over its owned equations, gathered in piece order and added the same way on every process (bit-identical run to
run for a given process count).

**Output, DRM, staged construction.** Each recorder's values are gathered to one process, which writes the one file;
parallel HDF5 for whole-domain recorders later. Each piece reads the DRM histories of its own DRM nodes. Activation and
deactivation act on each piece's batches; the masses and the equation activity are exchanged as above.

**Determinism and tests.** For a given number of pieces, the same bits run after run; across piece counts, rounding. The
tests run the same models on 1, 2 and 4 processes (one CPU node first, then gh nodes) and compare to rounding: soil
columns, the DRM box, Uniform damping, beams and fiber frames, the pile models with OpenSees' interface, staged
construction, implicit and static stages.

**Steps (one commit each).** (1) the build option and `src/parallel/` with its tests; (2) the cutter with tie groups and
its tests; (3) each piece's compile step (owned and ghost nodes and equations, local numbering, exchange lists, masses);
(4) explicit stages across pieces (forces, updates, reductions, recorders, DRM); (5) the exchange overlapped with the
interior, GPU memory sent directly, gh nodes; (6) implicit and static stages; (7) staged construction, constraints and
beams across pieces; (8) scaling benchmarks, the support table. Local time stepping stays refused with several pieces.
Steps 1-3 done (2026-12-01, gg node): the optional MPI build and `src/parallel/` (55c5097), the cutter (d994e6d), each
piece's compile step (c3b9d60).
Step 4 done (2026-12-01, gg node, CPU): explicit stages across pieces. With several processes `run_model` cuts the
model (`RunOptions::pieces_from_processes`, on by default; off: every process runs the whole model, for tests) and
compiles this process's piece. `exec::PieceExchange` (`src/exec/pieces.hpp`): each shared equation's value is replaced
by the sum of every holder's value in piece order, so the holders get the same bits and update it the same way, and
nothing is sent back after the update; it sums the lumped, ground and alphaM masses once (host) and the force every
step (device, after the loads and the DRM forces, before the update). Loads and nodal masses on a shared equation are
counted by its owner only. The stable step, the NaN check and a failed beam iteration are reductions over the pieces.
The recorders keep the whole model's numbering (`Subdomain::global`): when one is due the owned values are gathered
into the whole model's vectors (`gather_global`: one sum over the processes, each value from one piece) and the first
process writes the files (`Recorders::set_writes`; the others keep the schedule). H5DRM: each piece reads its own nodes'
histories and applies its own DRM elements' forces; a piece may hold none. Refused with several processes, with a
message: implicit and static stages, activation, element output, local time stepping, a mass block of exact constraints
cut between pieces (the cutter keeps them whole). Test (`parallel.explicit_mpi_{2,3,4}`, now `parallel.pieces_mpi_*`, the MPI build): a laminar soil
column with two Rayleigh regions, base shaking, nodal masses and loads on its top (CentralDifference with alphaM only,
docs/todo.md 24; ExplicitDifference with the full Rayleigh damping), and a column driven by an H5DRM file whose layer is
its bottom row: on 2, 3 and 4 pieces every node's displacement within 5e-16 to 5e-14 and acceleration within 6e-14 to
6.5e-13 of the peak of the whole model on one process. The app on two processes runs the explicit cantilever (one
structure: one piece holds it, the other idles) with the same recorder file, byte for byte. Not yet: GPUs (step 5:
device-aware messages, the GPU per local rank, gh nodes), the overlap of the exchange with the interior, gathering to
one process instead of every process at record steps.
Step 6, first part (2026-12-01, gg node, CPU): static stages by dynamic relaxation across pieces. The solvers' interface
gained `solvers::Pieces` (each equation's weight in a dot product, 1 where this process owns it; the processes' sum; each
equation's number in the whole model), which a `LinearOperator` reports (`pieces()`) and `VectorOps`, Chebyshev's
estimate and CG take, so the solvers stay free of MPI; `MatrixFreeOperator::set_pieces` sums its products and diagonal
over the holders. `ImplicitStage::set_pieces` gives the relaxation the force exchange, the reductions (the largest
unbalanced force, the owned unbalanced sum), a collective stop, and the recorders in the whole model's numbering; M r is
summed once. Chebyshev's power iteration starts from a vector of the equations' numbers in the whole model, so its
estimate is the same on any cut (by the local index it was not: lambda_max 4.177 / 4.185 / 4.23 on 2 / 3 / 4 pieces,
4.225 on all of them now). Relaxation agrees across cuts within its tolerance, not to rounding: FLAC's local damping
uses sign(v), so a rounding difference in a velocity near zero takes another pseudo path to the same equilibrium
(tolerance 1e-9: 1.1e-9 of the peak; 1e-12: 1.4e-12 to 1.9e-12; `parallel.pieces_mpi_*` (then `explicit_mpi_*`) uses 1e-12, then shaking).
Newton, ModifiedNewton, Linear and Newmark stages stay refused on several processes (GMRES's block reductions, the
stored tangents' Krylov solves: the rest of step 6).
Element output across pieces (2026-12-01): each piece selects the elements it holds (`select_elements(tags, true)`),
writes their rows of a due recorder with the other rows zeroed, and the element output is summed over the processes
(each value from one piece), so every process computes and the first writes (`Recorders::set_pieces`). The test adds a
VTKHDF recorder of the whole mesh: on 2-4 pieces its displacements within 7.6e-16 to 1.9e-12 and its elements'
stresses within 2.0e-15 to 5.2e-13 of the peak of one process.
Step 6 done and step 7 (2026-12-01, gh node, CPU): implicit stages, staged construction, constraints and beams across
pieces. Newton, ModifiedNewton and Linear with LoadControl and Newmark run on pieces: the operator and its diagonal are
summed over the holders (`MatrixFreeOperator::set_pieces`), the inertia term M a too, GMRES's block of dot products takes
the owned equations and one sum over the processes (`BlockOps` with `Pieces::sums`), and the convergence tests' norms
are the whole model's. Every decision taken before a collective call must be the same on every process; four were not,
each found as a hang on two processes: (i) the solver (CG or GMRES) from the weakest tangent declaration of the piece's
own batches (a piece of elastic bricks chose CG, a piece of PIMY bricks GMRES); (ii) the tangent source (stored or
constant), which decides whether Jacobi is set up again every Newton iteration; (iii) the Krylov iteration limit,
min(n, 10000) with the piece's own n; (iv) the ground-motion mass, which only pieces with constraint rows had. Now
`InternalForce::combine_over_pieces` gives the tangent symmetry, constant_tangents, has_state, state_is_linear and
stability_may_change for the whole model (the stable step's periodic re-check was another such decision), the limit
takes the whole model's equations, and every piece sums a ground-motion mass when any piece has one (its own lumped
mass when it has no rows). An error seen by one process ends every process (`Comm::abort`, the app and the test), so a
divergence fails at once instead of hanging. Constraint rows and beams: the cutter keeps a row's constrained node, its
retained equations' elements and its mass block in one piece (the block's equations then belong to no other piece), so
OpenSees' exact pile tie runs on pieces unchanged. The recorders' data go to the first process only
(`Comm::gather_to_first`: each process's owned values, their positions sent once), for nodes and element output alike;
before, every process held and summed a whole-model vector at every record (an `MPI_Allgather` of P x N values).
Test (`parallel.pieces_mpi_{2,3,4}`, which also runs a single case by name): worst over 2, 3 and 4 pieces, of the peak of
the whole model on one process (displacement / acceleration):

| case | displacement | acceleration |
|---|---|---|
| CentralDifference (alphaM), ExplicitDifference (Rayleigh), VTKHDF stresses | 4.7e-14, 7.6e-16, 7.0e-14 | 6.5e-13, 7.1e-14 |
| gravity by relaxation (tolerance 1e-12), then ExplicitDifference | 1.9e-12 | 6.2e-12 |
| staged construction (the upper layer activated after gravity) | 2.5e-12 | 5.3e-12 |
| H5DRM | 8.6e-16 | 1.1e-13 |
| gravity by Newton (CG), Newmark with Newton and ModifiedNewton | 2.9e-15 | 1.2e-13 |
| the same with a PIMY layer (GMRES in the static stage) | 3.3e-15 | 1.3e-13 |
| a pile tied to soil by OpenSees' exact interface (rows, a mass block), CentralDifference | 2.7e-14 | 1.4e-12 |
| the same pile, Newmark with Newton (210 CG iterations a solve) | 8.9e-13 | 3.3e-10 |

The last row agrees to its solve's tolerance (the dot products are summed in another order), the relaxation rows to
relaxation's ("Step 6, first part"), the others to rounding.
The H200 (2026-12-01, gh node; the CUDA + MPI build `vista-cuda-hopper90-mpi` with the cuda12 OpenMPI, 2, 3 and 4
processes sharing the GPU, device-aware exchange and, with `FEMORAX_MPI_DEVICE_AWARE=0`, through the host): every case
within the CPU's bounds except the explicit pile on 3 and 4 pieces, 1.5e-6 of the peak acceleration (6.8e-10 of the
displacement), the same with either exchange and every force-kernel variant, deterministic. Not a fault of the pieces:
OpenSees' exact tie amplifies rounding (the tie's condition 4.7e4, weights near 1e2 that cancel), and on one process
the same run moves by 2e-6 between the H200's kernel layouts for the rows and the mass block (a warp a row or a thread
a row: 5e-11 after the first step) and by 2.2e-6 between the CPU and the H200. The pieces sum some terms in another
order, so this case agrees to that sensitivity (the test's tolerance for it: 1e-5); on CPUs it happens to agree to
1.4e-12. The nvcc build needed one change in the test (a braced list of pairs in a range-for, design.md's nvcc rule).
A real model on four processes (the same day, the H200 shared by all four): the Hercules site 0 mat case (plastic
basin, five storeys; 47,224 elements, 135,294 equations: PIMY bricks, fiber force beams, braces, Uniform damping,
H5DRM), its two static gravity stages by ModifiedNewton with GMRES, then one second of ExplicitDifference. Against one
process: the displacements within 2.5e-5 of the peak, the stresses 3.0e-5, the member forces 1.5e-5, which is the
plastic stage's own test (EnergyIncr 1e-4: GMRES takes 3,333 / 4,404 iterations a step on pieces against 2,999 /
4,410, its dot products summed in another order); the first second of the DRM record is still quiet. The same model
without its gravity stages, shaken from rest for 5 s (the DRM motion arrives near 2 s and peaks by 5 s; 50,000
ExplicitDifference steps): four processes against one, the displacements within 9.8e-15 of the peak, the velocities
9.2e-12, the accelerations 2.2e-9, the stresses and strains 5.0e-15, the member forces 6.8e-13. Four processes on
one GPU are slow (the explicit step 3.3 ms against 0.91 ms, the gravity stages 18 minutes against 76 s): a check of the
pieces on a real model, not a timing; one GPU per process is the configuration (`scripts/vista_two_node_check.sbatch`).
Step 8, on one node (2026-12-01, gh node's 72 Grace cores, `femorax_bench_pieces`, the elastic column, the cores split
evenly among the processes, `--map-by slot:PE=T --bind-to core`; time per step, explicit / Newmark with Newton and CG):

| column | 1 x 72 threads | 2 x 36 | 4 x 18 | 8 x 9 |
|---|---|---|---|---|
| 40^3 (64,000 bricks, 182,640 equations) | 610 us / 74.9 ms | 624 us / 75.8 ms | 589 us / 68.5 ms | 585 us / 68.1 ms |
| 80^3 (512,000 bricks, 1,498,080 equations) | 6.02 ms / 703 ms | 6.34 ms / 736 ms | 6.13 ms / 688 ms | 5.79 ms / 663 ms |

So the pieces cost nothing measurable where they share a node: the same CG iterations (43.3 a Newton iteration on every
split), and the time per step within -5 % to +5 % of one process (the smaller pieces fit the caches a little better).
What more nodes give is more memory bandwidth and devices; the scaling across nodes is the two-node job's to measure
(`scripts/vista_two_node_check.sbatch`).
**Two nodes (2026-12-02, job 1189824, two gh nodes, one H200 each; the CUDA + MPI build, device-aware exchange over the
network; log in /work/08189/amnp95/femorax_logs/two_node_20261202/).** `parallel.pieces_mpi` on 2 processes (one a node) and on 4 (two a node, sharing each H200): every case passed,
against the whole model on one process, worst of the peak (displacement / acceleration): CentralDifference 4.4e-14 /
3.6e-13 (2 pieces) and 5.9e-14 / 5.0e-13 (4), ExplicitDifference 6.5e-16 / 5.2e-14, gravity by relaxation then shaking
9.6e-13 / 4.0e-12, staged construction 1.8e-12 / 4.1e-12, Newmark with CG 2.2e-15 / 9.3e-14 and with GMRES 2.5e-15 /
1.1e-13, H5DRM 7.7e-16 / 1.0e-13, the pile with OpenSees' exact tie explicit 2.1e-16 / 3.4e-14 on 2 pieces and 6.8e-10 /
1.5e-6 on 4 (its own sensitivity, as on one node) and 6.5e-13 / 2.1e-10 with Newmark; the VTKHDF stresses likewise. The 80^3 column (512,000 bricks, 1,498,080
equations), per step, one H200 against two on two nodes:

| | 1 node | 2 nodes | speed-up |
|---|---|---|---|
| explicit (ExplicitDifference) | 1.68 ms | 0.865 ms | 1.94 |
| implicit (Newmark, Newton, CG with Jacobi; 43.2 CG iterations a Newton iteration on both) | 131 ms | 82.1 ms | 1.59 |

The explicit step scales almost perfectly; the implicit one less, as every CG iteration waits for two sums over the
nodes. The exchange is not yet overlapped with the interior's work (step 5): not needed at this size for explicit stages.

## Scale-out: each process its part (plan, 2026-12-10; the goal of 2026-12-04, extension E)

**Why.** Today every process reads the whole model file, numbers the whole model's DOFs (`number_dofs` over every node),
cuts it, then compiles its piece; the recorders keep the whole model's numbering on every process
(`Subdomain::global`) and gather every record to the first process, which writes. For 500 million elements the
io::Model alone is about 35 GB on every process (coordinates 12 GB, connectivity 16 GB), the whole numbering as much
again, and a whole-domain record of 1.5 billion values passes through one process; at 10-15 billion elements none of it
fits. Each of the four parts below removes one whole-model structure.

**What stays.** The physics, the kernels, the batches, the exchange of shared equations (`PieceExchange`: lists of
local equations shared with each neighbour, summed in piece order), the solvers' `Pieces` hooks, the stages. A piece is
still compiled by `compile_model` from an io::Model, but from *its own* io::Model (its elements and the nodes they
touch) and a map to the whole model, made without any process holding the whole model.

**The parts (one commit each, tests each).**
1. **The generator** (`benchmarks/scaling/make_box.py`): a layered box written in chunks (h5py, a z-layer of elements at
   a time; no whole-model array): SSPbrick or stdBrick, ElasticIsotropic or PressureDependMultiYield per layer, the
   laminar boundary or fixed sides, gravity then shaking (`gravity`, `dynamic` steps, schema 1.17), a base motion that
   yields the soil everywhere, Node recorders on the centre line (region recorders when approved). Node tags 1..N in
   file order, element tags 1..E.
2. **Reading by blocks** (`io::read_model_block(path, rank, size)`): the small groups whole (materials, sections,
   damping, series, patterns, recorders, process, regions, constraints: the boundary is O(N^(2/3)): 1.5 GB of equalDOF
   rows at 15 billion elements), the large datasets (`/nodes`, each element group's tags and connectivity) as one
   contiguous block per process (HDF5 hyperslabs). The reader's whole-model checks become distributed ones (unique
   tags, nodes that exist, DOF counts) through a node directory (below). Whole-model reading stays the default; `femorax
   run --distributed` asks for the blocks.
3. **The node directory and the cut** (`compile/distributed.hpp`; `parallel::Comm` gains all-to-all exchanges of
   int64 and double rows): node tag -> its directory process by a hash (tag mod processes), which holds the node's
   coordinates and DOF count; a process asks only for the nodes its elements use. The weighted recursive coordinate
   bisection in parallel, every part of a level at once: the axis from the parts' bounding boxes (min / max
   reductions), the cut found by bisection, first on the coordinate value (the ordered bit pattern of the double: at
   most 64 iterations), then among units with that value on the unit's number (at most 32), each iteration one sum
   of the weights below the trial cut (a vector, one entry per part, summed in rank order): the first unit whose
   cumulative weight reaches the part's share closes the first side, as the serial cutter's rule up to half a unit;
   deterministic for a given number of processes. The tie groups (constraint rows, connected members) are few (the
   structures, not the soil): their elements are gathered to every process, joined as today and cut as units (a
   unit's centroid and weight). Then the elements move to their piece (all-to-all).
4. **Numbering in pieces**: each piece numbers its own model's DOFs as today (`number_dofs`, its RCM order); a piece
   holds the nodes of its elements and, for every node tied by `equalDOF` (the laminar boundary), the retained node's
   whole chain, so a merged group has the same root in every piece. Each equation is named by its root DOF (node tag
   and DOF), its holders are found at the root's directory process, the lowest holder owns it and numbers its owned
   equations in its local order after the lower pieces' (an exclusive scan): global equation numbers 64-bit, local ones
   32-bit (performance rule 4). Constraint rows (rigid links, diaphragms, embedded nodes, the
   pile tie): built by the piece that holds the constrained node's units, which the cut keeps whole. The piece's
   io::Model plus its map (local node -> global node and tag, local equation -> global equation, owned flags, shared
   lists per neighbour, found through the directory) feed `compile_model` as today's `Subdomain` does.
   `Subdomain::global` (the whole numbering) goes.
5. **Recorders without whole-model vectors.** Today a piece's recorders read the whole model's displacement, velocity
   and acceleration (`gather_global` into three device vectors of every equation on every process: 36 GB at 1.5
   billion equations). Each recorder's columns are resolved per piece instead (its owned columns' local equations and
   their positions in the record, sent to the first process once, as the element output already is); a record packs
   the owned columns and gathers them to the first process (Node recorders, small VTKHDF recorders).
6. **Recorders written by every process** (parallel HDF5: `phdf5/1.14.6`, the same HDF5 built with MPI, in the MPI
   presets): a VTKHDF recorder is one file whatever the number of processes, its points and cells in the model's order
   (the same file from any cut); each process sends its owned rows to the process that writes that block of rows,
   and the blocks are written in collective writes. The Node recorder (text) gathers its few nodes to the first
   process as today.
7. **Region recorders** (schema 1.18, done 2026-12-11): a VTKHDF recorder of a set of elements or nodes (a surface, a
   section, a few stations), so a station recorder of a 10-billion-element model is small.
8. **Tests and the first large runs**: the same models through the block reader and the serial one give the same
   answer to rounding on 1-4 processes (`parallel.pieces_mpi_*` gains the block path); a 100-million-element box on
   one and two gg nodes (memory per process reported); then F1's jobs.

**Status (2026-12-10, Lonestar6).** Parts 1-5 written: the generator; `io::read_model_block`; `parallel::Comm`'s
`all_to_all`, `min`, `max`; `compile::distributed_setup` (the directory, the parallel bisection, the elements moved,
the piece's model, its numbering; `CompileOptions::given` hands its order, numbering and subdomain to
`compile_model`); `run_model(DistributedPiece)` and `femorax run --distributed`; the recorders resolve their columns
per piece and gather the owned values only (`gather_global` and `Subdomain::global` removed). Refused in the
distributed setup until 2026-12-27, with a message: embedded nodes, pile interfaces, rigid links and diaphragms on solid
elements' nodes ("Every part of a model on several processes"; VTKHDF recorders: part 6, below). The solvers' global equation numbers (`Pieces::global`,
`Subdomain::global_equation`) are 64-bit. Tests (`parallel.distributed_box_{elastic,pdmy}_{2,3,4}`: a 6 x 5 x 8 layered
box, gravity at tolerance 1e-12 then 0.3 s of explicit shaking, `--distributed` on 2-4 processes against one process
reading the whole model): elastic within 1.5e-12 of the peak displacement and acceleration; sand
(PressureDependMultiYield, yielding in the shaking) within 2.6e-5 and 4.4e-4. The sand's difference is its sensitivity
to rounding, not the distributed setup's: on one process the same box with another node order (`--renumbering off`)
differs by 3.2e-5 and 4.2e-4, and the whole model cut into two pieces without `--distributed` by 2.0e-5 and 3.5e-4.
After the milestone's review (2026-12-10): a model read in blocks runs the reader's checks that need no whole model,
and the setup checks every reference to a node or an element (masses, fixes, ties, loads, damping regions, recorders,
regions, activation steps, the uniform excitation's DOF) through its node and element directories, each process its
share of each list; a nodal mass on a piece border takes the Rayleigh region the whole model would give it (the largest
region index over every piece holding the node, at the node's directory process); a node that no element uses goes to
piece 0 with the nodes it is tied to (`parallel.distributed_box_ties_*`, `parallel.distributed_refused_2`).

**Part 6 (2026-12-10, Lonestar6).** A VTKHDF recorder of a run on several processes is one file in one process's order
(points in ascending node tag, cells in ascending element tag or the recorder's list order), made without a whole-model
array anywhere (`exec::PieceVtkhdf`, `exec/vtkhdf_blocks.hpp`): each piece gives its cells and their nodes, their rows
are their ranks over every piece (`parallel::distinct_ranks`, a parallel bucket sort), the rows are split into one
contiguous block per writing process, and each record sends every value to the process writing its row. With a
parallel HDF5 (`phdf5`, `FEMORAX_HAVE_PARALLEL_HDF5`, found by CMake's `HDF5_IS_PARALLEL`) every process writes its
blocks in collective writes (`io::VtkhdfWriter`'s block mode: the index datasets int64, a chunk of at most 2^20 rows);
otherwise the first process writes one process's file (int32 indices, refused past 2^31). A node's values come from the
lowest piece holding it (`Subdomain::reports_node`, for every recorder): in the distributed setup a piece may hold a
laminar side node whose equation another piece owns without holding the node, so equation ownership could not decide
it (found by the box test on 3 pieces: 58 of 378 points zero). An element list's node owned by a piece holding none of
the listed cells is found through the node's directory process. Tests: the distributed box records the whole box
(displacement, acceleration, stress, strain every 0.05 s): the same mesh datasets bit for bit and the values within
3e-12 (elastic) on 2-4 processes, with and without parallel HDF5; `parallel.pieces_mpi_*`'s VTKHDF cases (every case,
2-4 pieces) within 2e-15 to 8e-12 of one process (Newton's own 1e-8 for `purpose_implicit`).

**Part 8, the first measurement (2026-12-10, Lonestar6, one CPU node of 128 cores).** A box of 9,985,600 SSPbrick
elements of sand (PressureDependMultiYield, 20 surfaces; 29,767,800 equations; `make_box.py --n 316 316 100
--no-gravity`, 0.01 s of shaking), each run on 120 threads in all: one process 65.9 GB of memory and 461 s; four
processes reading the whole model 17.6 GB each (70.4 GB in all), 389 s, the compile step 40 s; four processes with
`--distributed` 16.9-17.0 GB each, 258 s, the compile step 3.0 s. So at 10 million elements the device state (FemoraX's
estimate 57 GB, 14.3 GB a piece) is nearly all of a process's memory, and the distributed setup saves the whole-model
structures (0.65 GB a process here; they grow with the model, the pieces' share does not) and most of the compile time.
In all three runs about 232 s went to the start of the explicit stage: every element's exact stable step
(`min_critical_dt`, the 24 x 24 eigenproblem) and its reference eigenvalues at 13 factors (`prepare_stability_bounds`,
"Stable time step"), about 2.8 ms of core time per element, the same total for any split. For the F1 jobs this is part
of the setup, timed apart from the stepping (about 4 minutes for 12.5 million elements on a gg node; the H200 to be
measured); since the elements of a regular box are translates of one another, sharing it between identical elements (as
"Geometry cache, Later" proposes for the geometry) is the candidate if it matters.

**Part 7 and 64-bit tags (2026-12-11, schema 1.18 approved by the user that day).** Node and element tags are `io::Tag`
(int64) from the reader through the compile step, the distributed setup and the recorders; local indices, equations
and batches stay 32-bit. A `-Wconversion` audit of the tree against the one before (`-Wno-sign-conversion
-Wno-float-conversion`, every translation unit) found 45 silent narrowings of a tag to `int32` in code that kept a tag in
an `int32` map key, set or return value (the pile interface's maps, the partition's and renumbering's node maps,
`check_supported`'s maps, the failed force beam's tag); each would have mixed up tags past 2^31 without a message; after
the fix the audit finds none. A VTKHDF recorder of a region, of an element list or of stations
(`exec/recorders.cpp`, `Selection`): on one process the mesh as schema/v0/README.md 3.10 says; on several each piece
gives its cells (a region's: those of its part of the region; stations: the vertex cells of the listed nodes it
reports, keyed by the list position), and the file is the one process's file. `nodeTags` and `eleTags` stay int32
unless a tag passes int32 (decided over every process). Tests: `system.vtkhdf_recorders_of_a_selection_{elastic,big}`
(one process) and `parallel.distributed_box_*` (2-4 processes, the variant `big` with tags from 3e9): each recorder
holds the whole-model recorder's values at its nodes and cells bit for bit, and the same file on every number of
processes; 18 reader fixtures.
A review of the commit (2026-12-11) found two faults the tests had missed, both fixed: (i) with several processes
cutting the whole model (without `--distributed`) a station on a node whose DOFs are all fixed was written by no piece
(the piece reporting a node was the lowest holder of its equations, and such a node has none): it is now the lowest
piece whose elements touch it, as `--distributed` already did (`parallel.pieces_mpi_*`: a station recorder with fixed
base nodes, against one process); (ii) a piece's region, list or station recorder staged every node the piece reports
on the device and in pinned host memory (about 1.2 GB and 2.4 GB for a 25-million-node piece with two responses),
where the memory estimate counted the file's points: the staging is now laid out when the file's points are known, and
a station recorder gathers only its stations' components (`Partition.SelectionRecordersStageOnlyTheirPoints`: a piece's
recorder of one brick stages at most 48 values, 2,160 before). Each fix was checked by its test failing without it. And
FemoraX refuses node and element tags of 2^53 or more
(unsupported, exit 3; two fixtures): the setup's keys (tag x 64 + DOF) and the reduction of a failed element's tag
through a double are exact below it; the schema allows any positive int64.

**Limits kept for now.** Local time stepping and FemoraX's pile spring stay refused on several processes. A model whose
node tags are not unique or whose elements name missing nodes is refused with the first offender found (the message
names the process's block).

## Every part of a model on several processes (asked by the user, 2026-12-27; branch `feat/many-gpus`)

PML layers and contacts were refused on several processes, embedded nodes dragged their hosts into one piece, and `--distributed`
took none of embedded nodes, piles and rigid links on soil. Now every element, tie and interface runs in both ways of reading a file.

**What must stay in one piece, and what may be cut.** An equation is *kept* when something reads it that only one piece can do: a mass
block of exact rows (rigid links, diaphragms, the piles' ties) or a contact, with or without springs. All elements at the nodes of a
kept equation go to one piece, contacts that share an equation too. Everything else is summed over its holders and may be cut:
- *Embedded nodes* have lumped rows, so any piece that holds the node holds the row: its retained equations then are shared ones, and
  what the row's slot collects (force, mass, damping) is summed over the slot's holders before it is spread (`Subdomain::shared_slot`).
  A mesh transition of thousands of embedded nodes is cut anywhere; the rule before pulled a whole transition into one piece.
  Under a contact, the bricks at the host's nodes follow the contact.
- *PML layers*: the stress equations are a node's own six, solved by every holder from the same sums. The displacement and the stress
  pass each exchange once; static and implicit stages as every element.
- *Contacts solved in the step* lie in one piece each, so the solve is one process's; the largest change over the contacts, by which
  the sweeps stop, is the whole model's, so every process makes the same number of sweeps.

**The distributed setup** (`compile/distributed.cpp`). The structures, contacts and ties are read by every process; the soil never is.
Each process finds which of its bricks touch a kept node, and those pairs only are shared; a union-find over them gives the units
that the cut may not divide. The piles are tied by the processes in turn, each from a small model of the pile's beams and the bricks near
them, and its rows are sent to the piece that gets the pile. A piece holds an embedded node's host nodes (`EmbeddedNode::host_nodes`)
even when the host is elsewhere. Holders of rows are found as those of equations are, in the node directory.
`tests/parallel/distributed_refused.sh` has a host that does not exist and a beam among an interface's bricks.

**Checks.** `parallel.soil_structure_{2,3,4}` (`tests/parallel/soil_structure.py`): one model with a mesh transition, a PML layer, three
piles in two interfaces, a cap on a rigid link, a diaphragm, columns embedded in bricks and by four corners, a stop that closes, a
sliding block and an activate step. Its gravity to 1e-12, then 1,733 explicit steps; both ways of reading, against one process, of
the peaks: displacements within 1e-12, accelerations 2e-10, stresses 2e-10, the same mesh in the VTKHDF file; the H200 the same. With contact springs
(`parallel.soil_structure_springs_{1,2}`) the same. In implicit stages contact springs make Newton's method split steps, and which
steps depends on rounding: until the first split two processes follow one within 1.1e-9; after it they are 1e-2 apart, as one process
is from itself with its nodes numbered in another order.
`parallel.pieces_mpi_*` gained PML layers (explicit, implicit, under gravity), contacts and mesh transitions (both explicit schemes,
Newmark).
The Golden Gate Bridge on its ground (3,100,744 elements, 14,131,819 equations; the bridge's beams, shells, cables and stops, absorbing
layers, tetrahedra on the slopes, a wave through an H5DRM file), 0.5 s of shaking, read in blocks by two processes: pieces of 1,497,362 and
1,603,386 elements, 5,383 border nodes, the same mesh in the files. Of one process, of the peaks: accelerations within 1.1e-12, displacements
5.6e-14, member forces 8.4e-14, the ground 1.8e-13, on CPUs and on the H200. The compile step takes 2.9 s in place of 10.9. A step took 197 ms on
70 Grace threads and 190 ms on 2 x 35; on the H200 14.9 ms, and 18.8 ms with two processes sharing the card.

**A full graphics card.** CUDA refuses to launch a kernel when the card has no memory left for the kernel itself, and a Kokkos release
build does not say so: the kernel's results stay zero. It happened with two processes of this model that had filled the card. The run
now asks the runtime for errors after the setup and stops with a message that names the free memory (`exec::require_device_ok`, exit 4).

**Message buffers have a block of their own** (2026-12-28). On the H200 with MPI's default routes `parallel.soil_structure_4` stopped each
time when the contacts' exchange began: UCX could not register its 1.2 KB buffer with the network card (`ibv_reg_dmabuf_mr failed: Invalid
argument`). The buffer lay across the end of a 64 KB page, in memory that CUDA shares out among small arrays. With UCX's registration cache or
its dmabuf route switched off the run went through. Small programs with the same placement did not fail, so the cause inside UCX or the driver is
not known. The buffers of `PieceExchange` now take 2 MB or more each on a device, which CUDA gives a block of their own: the test
passes. If the message comes back: `UCX_CUDA_COPY_DMABUF=no`, or `FEMORAX_MPI_DEVICE_AWARE=0` (through the host).

**Two nodes** (2026-12-28, two Vista gh nodes, one H200 each). `tests/parallel/soil_structure.py` on 2 and 4 processes: of one process as on one node
(displacements 6e-14, accelerations 1.2e-10 of the peaks); every case of `parallel.pieces_mpi_*` on 2 processes passed. The Golden Gate Bridge on its
ground (3,101,104 elements, gravity, then 90,697 steps): 7.77 ms a step against 14.9 on one H200 (1.92 times), the whole run 752 s against 1,447.
The state at rest is 0.46 mm from one process's (relaxation stops at 1e-6, on another path), the bridge's motion from there within 0.8 mm of 53 cm.

**Small records are written by the first process** (2026-12-28). Every process wrote its rows of each VTKHDF record, in collective calls for some twenty
small datasets; on Vista's /scratch (NFS) that took 0.2 s a record of 1 MB in a short run and 0.9 s in a long one, two thirds of the first
two-node run (24.7 ms a step). A record of 256 MB or less now goes to the first process, which writes one process's file (`FEMORAX_ONE_WRITER_MB`, a
developer switch; 0: always together, as two of the parallel tests ask).

**Limits kept.** While contacts act in a gravity stage the piles' tie blocks are not used (contacts take the diagonal mass), so a model with
piles whose contacts are closed under gravity relaxes slowly, on one process too: activate the contacts after gravity. Structures
and contacts are read whole by every process: fine for cities of buildings, not for billions of beams.

## Fully plastic scaling jobs (plan, 2026-12-10; the goal of 2026-12-04, extension F1)

**What is measured.** The time of a step of an explicit stage of a soil model that yields everywhere, by node type and
node count, against the node-hours it costs; on Vista's gh nodes (one H200 a node, one process a node) and gg nodes (two
Grace chips, 144 cores, one process a node with OpenMP threads), weak and strong scaling. The setup (reading, cutting,
numbering, compiling) and the gravity stage are timed apart from the stepping.

**The model** (`benchmarks/scaling/make_box.py`, written in chunks: a million elements in 0.5 s and 70 MB): a layered
box of loose sand (PressureDependMultiYield, 20 surfaces, its moduli growing with depth, four layers), fixed base,
laminar sides, its own weight, then the purpose steps (schema 1.17): `gravity` (elastic balance, the switch to plastic,
the second balance), `dynamic` explicit at 0.9 of the stable step under a base burst strong enough that every element
yields (checked on a small column with the same profile and motion before the large runs:
`benchmarks/scaling/yield_fraction.py` reads the box's VTKHDF stresses: PressureDependMultiYield's automatic surfaces
divide the strength in equal stress steps (OpenSees' `stressInc = peakShear / numOfSurfaces`) and are placed at the
gravity stress when the sand switches to its own law, so a deviatoric stress change of twice the first surface, 2 M p' /
20, cannot happen without yielding; the stress ratio alone says nothing, since the gravity state already stands at 0.80
of the strength). Checked 2026-12-10 on a 4 x 4 x 100 column of the box's profile and motion (0.4 g, 2 Hz, 3 cycles):
every element yields, the smallest change 0.55 M p'0 and the median 0.84 (the threshold 0.10). Node recorders on the centre line only (region
recorders after schema 1.18). Run with `femorax run --distributed` (each process reads its block of the file).

**Sizes** (FemoraX's own device-memory estimate, a 40^3 box, 2026-12-10): SSPbrick 6.3 KB per element (the geometry
cache included; 5.2 KB without), stdBrick 34 KB. So 500 million SSPbrick take about 3.1 TB: at least 37 gh nodes (about
85 GB usable on an H200) or 16 gg nodes (about 200 GB of a node's 240 GB); stdBrick about 160 million on 64 gh nodes and
190 million on 32 gg nodes (the goal's estimates were 200 and 250 million). A 2,000 x 2,500 x 100 box of 1 m bricks is
500 million elements, 505 million nodes, 1.5 billion equations: within int32 (no 64-bit tags needed).

**Jobs** (each at most 2 hours and 64 gh or 32 gg nodes; 400 node-hours in all; submitted from a Vista login node).
Corrected 2026-12-10 after the Lonestar6 measurements: a run refuses a model above 90 % of the device's free memory and
keeps the geometry cache only within 80 % (`internal_force.cpp`), and the box takes 6.31 GB of device memory per
million SSPbrick elements, so 15 million per H200 (95 GB) would have been refused and 500 million on 40 gh or 16 gg nodes
would have run without the cache. The sizes below keep the cache; the time limits come from the Lonestar6 runs (the 5
million box on an A100: 14 minutes for gravity and 1 s of shaking; 10 million on 128 EPYC cores: 35 minutes), scaled to
the H200's and the Grace node's memory bandwidth with a margin, and the one-node jobs check them:

| case | nodes | time limit | node-hours (limits) |
|---|---|---|---|
| weak, SSPbrick, 10 million elements per gh node | 1, 2, 4, 8, 16, 32 gh | 30 min | 31.5 |
| weak, SSPbrick, 25 million elements per gg node | 1, 2, 4, 8, 16 gg | 1 h 30 | 46.5 |
| strong, 500 million SSPbrick | 50, 64 gh | 45 min | 85.5 |
| strong, 500 million SSPbrick | 20, 32 gg | 1 h 30, 1 h | 62 |
| stdBrick, 128 million (2 million per H200) | 64 gh | 30 min | 32 |
| stdBrick, 160 million (5 million per gg node) | 32 gg | 1 h 30 | 48 |
| writing the 14 boxes | done on the gh node, 2026-12-11 | | 0 |
| total | | | 305.5 |

OpenSees and OpenSeesMP are not in the jobs: on Lonestar6 OpenSees' direct solvers already failed or took 33 minutes for
the gravity of 102,400 elements (UmfPack, SparseSYM, ProfileSPD), and its one-core times are measured there (F2's
first section). `benchmarks/scaling/vista_submit.sh <allocation>` submits the whole table (each box written once by a
one-node job, every run of it after that job: `--dependency=afterok`), adds up the limits' node-hours first and refuses
more than 400; `--dry-run` prints the commands, `--only <group>` submits one group.

The job script is `benchmarks/scaling/vista_scaling.sbatch` (its header: the builds with `phdf5`, the variables, an
example). The model files are written to `$SCRATCH` by one-node jobs before the runs (about 4 minutes for 500 million). Each job's output: the run summary (setup, gravity and step times, the pieces' imbalance and border sizes),
`nvidia-smi` memory and the Slurm accounting, collected as CSV for the performance page (F2) by `benchmarks/scaling/collect.py out.csv femorax-scaling.*.out` (one row per run, the columns of the page's Lonestar6 CSV first, then the nodes, the pieces' heaviest weight over the mean, the job's elapsed time and node-hours). The force kernels'
settings: every process times every variant on its own piece at start-up unless given (FEMORAX_FORCE_SETTINGS; the
auto-tune's cache is per host), so the one-node job of each node type tunes and the larger jobs take its choice
(`FORCE_SETTINGS`).

**One node measured (2026-12-10, Lonestar6 `gpu-a100`, the F2 page's first section).** The box above, 10 thousand to
10 million SSPbrick elements of sand, 2 s of shaking (2,279 steps): a step of FemoraX on the node's 128 EPYC cores 0.75 /
5.38 / 46.8 / 286 / 423 ms (10k / 102k / 1M / 5M / 10M), on its A100 0.66 / 3.90 / 36.7 / 179 ms (to 5M: 6.3 GB per
million elements), OpenSees on one core 107 / 938 ms (10k / 102k; its gravity by ProfileSPD took 33 minutes at 102k,
UmfPack failed). FemoraX's gravity by relaxation (about 3,900 pseudo steps) costs about as much as the shaking.
Measurements: Femora's `website/docs/assets/verification/performance-lonestar6.csv`; runs in
`$SCRATCH/femorax_scale/onenode/`.

**One node measured on Vista (2026-12-11, gh node, 7363e22, the builds and commands of the jobs, one process).** The
box of the jobs, 1 s of shaking (1,120 steps; the stable step re-checked and the step shortened 6 times as the sand
stiffens, the same steps on every backend):

| box | device | total | setup | gravity, elastic (pseudo steps) | shaking, per step | the rest |
|---|---|---|---|---|---|---|
| 10 million SSPbrick | H200 | 16.5 min | 17 s | 405 s (3,800) | 232 ms | 248 s |
| 10 million SSPbrick | 72 Grace cores | 33.6 min | 87 s | 1,039 s (3,800) | 447 ms | 325 s |
| 2 million stdBrick | H200 | 5.6 min | 4 s | 219 s (3,880) | 80 ms | 9 s |
| 2 million stdBrick | 72 Grace cores | 30.2 min | 267 s | 1,121 s (3,900) | 360 ms | 9 s |

Device memory (FemoraX's estimate): 63.0 GB for the SSPbrick box, 67.8 GB for the stdBrick box, of 101.5 GB free on the
H200 (the geometry cache kept). The setup is the compile step and the setup the run summary names (on the CPU most
of it the auto-tune); the rest is the run's total less the setup and the stages. Where the rest goes, from an nsys profile of a 1-million-element
SSPbrick box on the H200: one launch of `reference_omega_sq`, the reference eigenvalues at 13 factors per element for
the stable step's periodic bound ("Stable time step"), 22.9 s, against 46.4 s for every force evaluation of the run
(4,373); `min_critical_dt` 2.0 s. So about 25 s per million SSPbrick elements on the H200, about as on Lonestar6's 120
EPYC cores: a quarter of a gh job of 1 s of shaking. stdBrick needs no such table (its bound is the largest factor times
one reference eigenvalue). Not
changed: the limits leave room, and the candidate fix (one table per distinct element shape, "Geometry cache, Later")
is for when it matters. The limits above follow: a gg node holds 2.5 times the Grace measurement's elements on twice the
cores, so its jobs take about 41 min (SSPbrick, 25 million) and 38 min (stdBrick, 5 million) if 144 threads scale as
72 do. Runs in `$SCRATCH/femorax_scaling/onenode_*_20261211/`.

**OpenSees and OpenSeesMP on one node (2026-12-11, Vista gh).** The goal's "OpenSees / OpenSeesMP where they can run",
on the Lonestar6 boxes (10,000 and 102,400 elements, gravity and 2 s of shaking), with the group's OpenSees 3.8.0 module
on Vista (93f7e8e, GCC 14.2, NVPL, Open MPI 5.0.5) and FemoraX 7363e22 (the jobs' builds). OpenSeesMP's script:
`make_box_tcl.py --parts PX PY` (2fb2418), gravity with `ParallelProfileSPD` (`system Mumps` crashes inside MUMPS'
initialization in that build, on one process too), the shaking with `MPIDiagonal`; OpenSeesMP follows OpenSees within
2e-6 of the peak displacement (the gravity solves' tolerance), and at 102,400 elements OpenSeesMP and FemoraX give the
top's peak (0.297 m), final displacement (0.236 m) and settlement (0.494 m) to four digits. Shaking step (ms) /
gravity (s):

| elements | OpenSees, 1 core | OpenSeesMP, 8 | OpenSeesMP, 72 | FemoraX, 72 cores | FemoraX, H200 |
|---|---|---|---|---|---|
| 10,000 | 66.6 / 1.0 | 10.5 / 1.0 | 3.20 / 1.2 | 0.483 / 0.7 | 0.429 / 1.2 |
| 102,400 | | 103.6 / 1,413 | 32.2 / 1,442 | 5.31 / 16.5 | 2.31 / 4.7 |

So on the same 72 cores FemoraX's step is 6.1 times shorter, the H200's 14 times; OpenSeesMP's gravity is a direct solve
gathered on its first process (8.7 GB there, under 0.5 GB on the others), the same time on 8 and 72 processes, 95 % of
its run. Femora's page: "OpenSees, OpenSeesMP and FemoraX on one node (Vista)" (Femora 44d5a270).

**The 17 jobs (2026-12-11 and 12, Vista, FemoraX 7363e22; 143 node-hours of the 305.5 in limits).** All exit 0, every
piece within 1.000 of the mean weight. Shaking step (ms), the whole run (min) and memory a process (GB):

| case | nodes | elements | step | run | memory |
|---|---|---|---|---|---|
| weak, SSPbrick, gh | 1, 2, 4, 8, 16, 32 | 10 million a node | 232, 237, 242, 243, 248, 248 | 15.5-16.0 | 63 |
| weak, SSPbrick, gg | 1, 2, 4, 8, 16 | 25 million a node | 567, 624, 558, 630, 586 | 39-49 | 158 |
| strong, SSPbrick, gh | 50, 64 | 500 million | 250.3, 194.5 | 16.1, 11.9 | 63, 49 |
| strong, SSPbrick, gg | 20, 32 | 500 million | 703.0, 410.7 | 47.3, 32.0 | 158, 99 |
| stdBrick, gh | 64 | 128 million | 83.1 | 5.1 | 68 |
| stdBrick, gg | 32 | 160 million | 616.8 | 52.9 | 171 |

Weak efficiency 0.93 at 32 gh nodes and 0.97 at 16 gg nodes (the gg jobs scatter by up to 13 %); strong scaling of the
500 million box 1.29 times faster for 1.28 times the gh nodes, 1.71 for 1.60 times the gg nodes (the 20-node run 12-24 %
slower per step than the weak runs at the same 25 million a node, with border sizes like theirs: its nodes, not the cut).
GPU against CPU in node-hours per simulated second: SSPbrick the same (3.9 on gh, 4.1 on gg for 500 million; 24.8 and
23.5 ms a step per million elements a node), stdBrick three times cheaper on the H200 (13 against 38 per billion
elements). The goal's stdBrick sizes (200 and 250 million) assumed 27 KB an element; at the measured 34 KB with the
geometry cache kept a job holds 2 million per H200 and 5 million per gg node. Energy from Slurm's accounting
(`collect.py`'s `energy_mj`) gives 310-570 W a node between similar jobs: in the CSV, not interpreted. Femora's page:
"Many nodes (Vista)" (Femora 3e7882d4); the outputs `femorax-scaling.<job>.out` in the repository's root (not committed).

## Precision and hardware

- FP64 throughout (one exception: the internals of machine-learned materials, see
  "Machine-learned constitutive models"). Laptop and consumer GPUs have weak FP64; they are for development and
  medium models. Large runs go to data-center GPUs (for example through Femora's TACC jobs).
- Apple GPUs have no FP64; on Macs FemoraX runs on the CPU backend.
- Kokkos enables one device backend per build, so FemoraX ships separate builds
  (CPU, CUDA, ROCm).

## Hard parts (later milestones)

- PressureDependMultiYield / PressureIndependMultiYield: branchy return mapping. Use an
  elastic predictor on all points, then compact the yielding points and run the plastic
  corrector only on those. OpenSees uses static workspaces and dynamic yield surfaces here;
  rewrite both as fixed-size local data. Done for PressureDependMultiYield (2026-11-09):
  `MaterialPath::Compacted` (`src/exec/compacted_kernels.hpp`), for any `SplitMaterial`
  in an element with `WithMaterial`: predictor one thread per point, a scan of the plastic
  points, the corrector one thread per plastic point, then any force-kernel variant with
  the element instantiated on `Replay<Mat>` (reads the stored stress and tangent).
  Bit-identical to the fused path on host backends (in the auto-tune there), rounding on
  GPUs; slower than the fused team layout on the laptop GPU (benchmarks/README.md), kept
  for the TACC benchmarks. Not yet in the stored-tangent state determination of implicit
  stages, which runs the fused update.
- ForceBeamColumn with fiber or RC sections: iterates inside the element. Use one team
  (thread block) per element, threads over fibers.
- PML3D: extra DOFs and its own integration parameters; needs its own kernel.
- H5DRM: large HDF5 input every step; prefetch to the device asynchronously (done: the
  streamed window). The DRM file is read in its own frame and a coordinate transformation
  turns stations and motions alike (schema 1.0, 2026-11-19; OpenSees flips the z motion and
  never turns it: docs/deviations.md).
- Contact (ZeroLengthContactASDimplex, embedded node contact): branchy state updates.
- Modal damping: needs an eigenvalue solve; do it last.

## Progress for Femora (asked by the user, 2026-12-22)

Femora's `model.run()` shows a run as a tree (asked by the user the same day): the model's size, the solver's setup
messages, then a branch per stage with its progress bar and its summary. Femora's OpenSees scripts print
`FEMORA_PROGRESS` records that `femora.runtime` turns into bars; `femorax run --progress` prints the same records and
more (`src/exec/progress.hpp`), one line each on standard output, which leaves line by line also through a pipe
(`main`):

    FEMORA_PROGRESS|MODEL|<key>=<value>|...
    FEMORA_PROGRESS|START|<stage>|<total>|<unit>|<initial>|<process step>
    FEMORA_PROGRESS|UPDATE|<stage>|<current>|<total>|<unit>
    FEMORA_PROGRESS|END|<stage>|<current>|<total>|<unit>|<key>=<value>|...
    FEMORA_PROGRESS|DONE|<key>=<value>|...
    FEMORA_PROGRESS|LOG|<line>

- *Units:* a dynamic stage (explicit or implicit) in simulated seconds, from its start to its end time; a static stage
  solved by Newton in load steps; a stage solved by dynamic relaxation in percent of its balance: over its load steps
  and pieces, how far the unbalanced force has fallen from the piece's start towards the tolerance, on a log scale
  (relaxation's convergence is about exponential in pseudo steps, so the percent grows about evenly). A purpose
  `gravity` step is two stages, `(elastic)` and `(plastic)`.
- *The process step* is the stage's group name in `/process`, so Femora can number its stages.
- *Numbers, not text:* MODEL gives the model's size, memory and device, END the stage's numbers (steps, step size,
  stable step, iterations, wall time) and DONE the run's totals, as `key=value` fields (listed in `progress.hpp`).
  Femora writes its summaries from them, so rewording a FemoraX line never breaks Femora's screen.
- *LOG* carries FemoraX's own line that a record stands for (the model's line, a stage's summary, the run's totals):
  Femora writes it to `run.log` only, and keeps no record there, so `run.log` reads as a run without `--progress`.
  A pile interface's report is a LOG line too, with a short line for the screen.
- *Cost:* a clock read per step; an update at most twice a second; relaxation's from the check every 10 pseudo steps
  (no reduction added). Only the first process prints.
- *The periodic lines the bars replace* are left out with `--progress`: relaxation's line every 1,000 pseudo steps and
  an explicit stage's line at each shortening of its step (END counts them). Without `--progress` the output is
  unchanged.
Tests: `app.run_progress.*` (FemoraX); `tests/results/test_run.py` (Femora's tree).

## GPU wheels (decided with the user, 2026-12-22)

**What users install.** `pip install "femora[cuda]" --extra-index-url https://femora.io/whl/`. Femora's `cuda`
extra names `femorax-cuda==X.Y.Z`, whose wheels (Linux x86-64, Linux aarch64, Windows x86-64, 250-500 MB each,
above PyPI's 100 MB per file) are attached to FemoraX's GitHub release of the tag; https://femora.io/whl/ is a pip
index (PEP 503) that points at them with each wheel's SHA-256, so pip, uv and lock files treat them like PyPI's.
No CUDA installation: the programs carry the CUDA runtime; the NVIDIA driver must be 580 or newer (CUDA 13).
`model.run()` uses the GPU when femorax-cuda is installed and has a program for the card (`device="auto"`;
`"gpu"` requires it, `"cpu"` refuses it), otherwise the CPU with a line saying why; `fm.info()` names the choice.
There is no `femora install-gpu` command (decided with the user): the extra and the index are the one way in.

**One program per GPU generation.** Kokkos builds for one architecture. Machine code runs on its generation's
newer cards (8.0 on 8.6, 8.7, 8.9), never across generations, and Kokkos refuses code newer than the card. The
programs:
- Linux x86-64: 7.5, 8.0, 9.0, 10.0 with PTX, 12.0;
- Linux aarch64: 9.0, 10.0 with PTX, 12.0 (Grace Hopper, Grace Blackwell, DGX Spark's 12.1);
- Windows x86-64: 7.5, 8.0, 12.0 with PTX (desktop and workstation cards).

PTX, the portable form the driver compiles for a newer card on its first start (minutes, cached by the driver),
is kept in one program per platform: from 10.0 every later card runs, from 12.0 every later desktop card. The
others hold machine code only (`FEMORAX_CUDA_PTX=OFF`), half their size. Not built: 8.6 and 8.9 (the 8.0
program runs there; its speed there against a native build is to be measured on the laptop's 3050 Ti), 7.0 and
older (CUDA 13 dropped them), 11.0 (Jetson Thor: no Kokkos 5.1 option; the 10.0 PTX covers it), 9.0 and 10.0 on
Windows (data-center cards; those run on the CPU, with the message).

**The choice** (`python/femorax_cuda`, `select()`): the compute capability of the first card CUDA programs see
(`nvidia-smi`, following `CUDA_VISIBLE_DEVICES`); the program of the same major version with the highest minor
not above the card's; otherwise the PTX program not newer than the card; otherwise none, with the reason. A
driver older than 580 runs none. Tests: `tests/python/test_femorax_cuda.py` (every rule, a fake `nvidia-smi`);
Femora's `tests/results/test_run.py` and `tests/test_info.py` (the device choice, the run's and `fm.info()`'s
lines).

**Building** (`.github/workflows/gpu-wheels.yml`, on GitHub's machines; FemoraX's repository is public): one job
per program, `scripts/build_cuda_program.sh` (Linux in the manylinux_2_28 image, CUDA 13.1.2 from NVIDIA's
redistributable archives by `scripts/cuda_toolkit.sh`, HDF5 and the CUDA runtime linked statically; Windows with
MSVC and NVIDIA's installer, as the windows-cuda preset, with hdf5.dll and the Visual C++ runtime DLLs beside the
program). It checks that the program holds machine code for its architecture only, and PTX only when asked. Each
program is named by a hash of the sources it is built from, and a later run takes an earlier run's program built
from the same sources: the tag reuses the test branch's programs. `scripts/pack_cuda_wheel.py` packs one
`py3-none-<platform>` wheel per platform; each is installed and every program in it started on its own platform
(GitHub's machines have no GPU, so nothing runs on a card there); a tag attaches the wheels and `SHA256SUMS` to its
release. `scripts/cuda_wheel_index.py` writes the index pages into Femora's website (`website/public/whl/`), which
Femora's release deploys.

**Build time.** The planned split of `internal_force.cpp`: its kernels were already split into 29 units, but it
declared only 16 of them extern and so compiled the other 13 a second time (93 of the Windows CUDA build's 295
minutes of compiler time, the longest single file); the declarations are now generated with the units
(`src/exec/CMakeLists.txt`), which completes the split. A Hopper program then builds in 5
minutes on 48 Grace cores (30 before) and its `internal_force.cpp.o` is 1 MB (102 MB).

**The builds of 0.4.0 (2026-12-25).** The concrete shells are the largest kernels so far, and two things broke:
- *Blackwell.* From PTX of 10.0 or newer nvcc 13.1 did not finish: one kernel of 200,000 lines took its assembler 18
  minutes and 10 GB, a file has ten such kernels, and there are four files (GitHub's machines ran out of memory, then of
  time). From PTX of 9.0 a file takes 104 s. So Blackwell's machine code is made from PTX of 9.0 (`-arch=compute_90
  -code=sm_100`, CMakeLists.txt), the PTX that the H200's own machine code is made from, and the program that carries PTX
  carries that one. The 10.0 program with PTX then builds in 10 minutes on 20 Grace cores and is 387 MB. It has not run
  on a Blackwell card (none here).
- *Windows.* `femorax_exec.lib` passed 4 GB, the limit of Microsoft's library files (LNK1248). There the kernels' units
  are in four libraries of their own (`FEMORAX_SPLIT_KERNEL_LIBS`). Checked on Linux with the same CMake settings (the
  CUDA language, 12.0 with PTX): it links and holds machine code of 12.0 only.

**Released with 0.3.0 (2026-12-22).** Three wheels on the v0.3.0 release (Linux x86-64 470 MB, Linux aarch64 330 MB,
Windows 300 MB), each installed and its programs started on GitHub's machines (no GPU there). On a card: the Linux
aarch64 wheel on a Vista GH200 (driver 615), the release's own Hopper program, in an environment without modules or
CUDA, against the CPU build on the node's 72 Grace cores: Femora's soil columns (explicit and implicit) within 4e-13
of the peak in their VTKHDF output (7e-10 in the text recorder: its printed digits); boxes of layered sand
(PressureDependMultiYield, gravity, then shaking) of 18,000 SSPbrick or stdBrick within 9e-6 (displacement) to 5e-4
(acceleration) of the peak; of 200,000 SSPbrick 1.1e-5 and 1.6e-3 until the two runs shorten their explicit step at
slightly different times (the stable step differs in its last digits), 1.1e-3 and 2.2e-2 after (a yielding sand's
sensitivity); that box 5.8 ms a step against 9.5 ms on the CPU. `pip install "femora[cuda]"` from PyPI
and the index on that node, then `model.run()` on a cantilever: the GPU program chosen and the tip exact. Found by
the first Windows 12.0 build: Kokkos 5.1.0 turns on desul's 16-byte device atomics (`__int128`) for 9.0 and newer,
which MSVC lacks; patched under MSVC (docs/dependencies.md, "Windows CUDA development").

**Not yet.** No x86-64 or Windows program and no Blackwell program has run on a card, nor any PTX on a newer card:
the next tests are the 8.0 program on the laptop's 3050 Ti (8.6: its speed against a native 8.6 build), Colab's T4
(7.5) and L4 (8.9, the 8.0 program), Lonestar6's A100 (8.0) and Stampede3's H100 (9.0, x86-64). The name
`femorax-cuda` should be reserved on PyPI with a placeholder 0.0.0, so that `--extra-index-url` cannot install a
stranger's package of that name (the PyPI token is the user's).

## Model file (the contract with Femora)

- HDF5 with a top-level `schema_version`.
- Planned groups: `/nodes` (coordinates, ndf), `/elements/<batch>` (type, connectivity,
  material reference, parameters), `/materials`, `/sections`, `/constraints` (sp, mp),
  `/mass`, `/damping`, `/time_series`, `/patterns`, `/recorders`, `/process` (ordered steps).
- Femora owns the exporter. FemoraX owns the reader and the specification in `schema/`.
- An unsupported component makes the reader stop with a message that names it and suggests
  the OpenSees backend.

## Verification

Correctness is checked against physics first and OpenSees second.

1. **Analytical and manufactured solutions:** closed-form material responses, patch tests
   (linear fields reproduced exactly), rigid-body modes, energy conservation, wave speeds
   and natural frequencies of soil columns, manufactured solutions for the time
   integrators.
2. **Published benchmarks:** standard site-response and soil-structure problems with
   published results, as the elements and materials that need them arrive.
3. **OpenSees comparisons** (the main bug-finding tool): small drivers built against the
   OpenSees source call each ported class directly (materials along strain paths with
   commit and revert; elements in a real Domain; the constraint handler), and Femora
   examples run through both programs. FemoraX matches OpenSees where OpenSees is
   correct; every deliberate difference is in `docs/deviations.md`. Reference data lives
   in `tests/reference/`.

## Supported-component target (from Femora's API)

- Elements: SSPbrick, stdBrick, PML3D, SSPquad, ElasticBeamColumn, DispBeamColumn,
  ForceBeamColumn, Truss, ASDEmbeddedNodeElement3D, embedded node contact
  (ZeroLengthContactASDimplex removed from Femora, 2026-12-24).
- nD materials: ElasticIsotropic, DruckerPrager, J2CyclicBoundingSurface,
  PressureDependMultiYield, PressureIndependMultiYield (LinearElasticGGmax removed from Femora,
  2026-12-19).
- Uniaxial materials: Elastic, Steel01.
- Sections: Elastic, Uniaxial, Fiber, Aggregator, Parallel (WFSection2d and RC dropped 2026-11-22:
  "Aggregator and Parallel sections"),
  ElasticMembranePlate, PlateFiber, Bidirectional, Isolator2Spring.
- Constraints: fix, equalDOF, laminar boundary, rigidDiaphragm, rigidLink.
- Damping: Rayleigh, frequency Rayleigh, modal, secant stiffness proportional, uniform.
- Patterns: Plain, UniformExcitation, MultipleSupport, H5DRM.
- Recorders: node, VTKHDF (so `femora.results` reads FemoraX output unchanged), MPCO later.

## Roadmap

1. **Layered elastic soil column** (CPU backend), in two steps:
   - **1a, explicit:** stdBrick and SSPbrick, ElasticIsotropic, fix, laminar boundary,
     Rayleigh damping, UniformExcitation, CentralDifference, node and VTKHDF recorders.
     Needs no solver, so the whole pipeline runs end to end early.
   - **1b, implicit:** the same model with Newmark + Newton, matrix-free operator and our
     CG with Jacobi behind `LinearSolver` (Eigen only as the test reference); gravity
     stages.
   Milestone 1b plan (approved 2026-11-06; one commit per step):
   1. `LinearSolver` interface, deterministic vector kernels (done).
   2. Sparsity pattern and CSR operator, for tests and as the reference (done).
   3. Reference assembly for tests: global K, M, C on the host from element matrices;
      Eigen `SimplicialLDLT` / `SparseLU` (test-only dependency).
   4. Matrix-free operator `K_eff v` with its Jacobi diagonal: state determination that
      can store the Gauss-point tangent (packed only when declared symmetric), stored and
      recomputed modes, gather / atomic / colored scatter; tangent-symmetry traits on
      materials and elements. Tests against step 3, bit-identity across variants;
      benchmarks.
   5. CG with Jacobi; tests against Eigen on the soil column (static and dynamic).
   6. GMRES(m) (FGMRES, CGS2) with Jacobi and the automatic choice from the operator's
      symmetry (with CG's fall-back on non-positive curvature); tests against Eigen
      `SparseLU` on an artificial non-symmetric operator, and the same answer as CG on the
      symmetric soil column.
   7. Schema 0.3: Static analysis with LoadControl, ModifiedNewton, optional solver
      attributes (tolerance, maximum iterations, preconditioner).
   8. Newmark (OpenSees form D), Newton, ModifiedNewton, Linear, the convergence tests,
      Static with LoadControl; true lumped mass when lumped is requested.
   9. System tests against OpenSees: implicit-dynamic gravity, static gravity, shaking;
      consistent mass; CPU and GPU.
   10. Krylov iteration study (static, and dynamic at 0.5-16x the explicit stable step, on
       three column sizes).
   11. Chebyshev with Jacobi.
   Later milestone: matrix-free geometric multigrid (plan first).
2. **Nonlinear layered soil column**. Plan approved 2026-11-07 (one commit per step, a
   report after each):
   1. SSPbrick through the element registry, verified against OpenSees like stdBrick, with
      the generic element-term extension ("Element-level terms and element constants")
      (done).
   2. Schema 0.4 (approved): PressureDependMultiYield and PressureIndependMultiYield with
      Femora's parameters and optional `pairs` (nd = 3 only), the `updateMaterialStage`
      action (stage 0 or 1), `stress3D6` and `strain3D6` in VTKHDF. Then PDMY, then PIMY:
      fixed-size state with a compile-time maximum number of yield surfaces per batch
      (buckets 20 and 40, a new bucket is one line), automatic surfaces (positive N) and
      user backbones (negative N with pairs); no heap and no static workspaces; state
      through the strided views; surface loops through `inner_for` / `inner_reduce`; the
      material stage as OpenSees' `updateMaterialStage`; the tangent symmetry declared from
      the OpenSees source; a fused kernel and a compacted plastic-corrector variant, both
      kept for TACC benchmarks; the state size per point reported. `pa` per material (a
      deviation: OpenSees keeps one global `pAtm`, the last constructed material's), with
      a standalone OpenSees issue example.
      Done so far: schema 0.4 (reader, fixtures; the build refuses the new items until each
      runs); the PressureDependMultiYield material (`physics/materials/pressure_depend_multi_yield.hpp`,
      bit-identical to OpenSees along 32 strain paths; state 69 + 6 NS doubles per buffer,
      2.95 KiB per Gauss point for NS = 20 with both buffers, 4.8 KiB for NS = 40; Params
      544 / 864 bytes per parameter set). Its surface loops are written with `inner_for`,
      but later code reads surfaces another index wrote (the copy of the committed surfaces,
      `updateInnerSurface`), which needs a lane barrier the `VectorLanes` context does not
      have: until the lane-parallel corrector is designed and benchmarked, the material
      runs one thread per point. Material state in the kernels: two buffers per batch
      (committed and trial, the per-point layout of the geometry cache), commit swaps them,
      nothing to revert; the stage action updates the parameter sets on the device;
      implicit stages with Linear and a history material are refused (OpenSees commits a
      stress inconsistent with the strain there); the recomputed operator tangent falls
      back to the stored one for history materials. Single elements run against stored
      OpenSees output (`tests/system/soil_column/nonlinear_check.sh`). Element output: the
      VTKHDF recorder writes `stress3D6` and `strain3D6` as OpenSees does (each element's
      average over its points of the material's getStress / getStrain after the commit,
      Brick's and SSPbrick's averaging rules), computed on the device by an element-output
      kernel and copied with the node data. Steps 4 and 5 done (2026-11-09): Femora's
      retry and substep recovery (schema 0.5; ModifiedNewton as OpenSees runs it, the
      stored tangent kept across steps with -factoronce and formed afresh after a failed
      attempt or a new step size), and Femora's example column, exported by Femora, on the
      first 2 s of its shaking against stored OpenSees output
      (`tests/system/femora_example/`): the same retries, fields within 1.1e-11 on the CPU
      and 5.6e-5 on the GPU. Event sequences compare retries and substeps; active surfaces
      are not compared yet (docs/todo.md). Compacted-corrector kernel done (2026-11-09).
      PressureIndependMultiYield done (2026-11-09): bit-identical to OpenSees along 34
      strain paths; per-point moduli and surfaces (paramScaling at the switch) in the
      state, 22 + 8 NS doubles per buffer (2.84 KiB per point for NS = 20 with both
      buffers); stored system cases (docs/deviations.md).
   3. Verification against OpenSees: strain paths at the Gauss-point level (the OpenSees
      material called directly, no domain), then single elements, then the system test.
   4. System test: Femora's nonlinear layered soil column (its own 1x1x25 column, staged
      elastic gravity, the switch to plastic, shaking with FrequencySweep from 1.9 to
      3.9 s stored as a trimmed record), FemoraX against OpenSees on CPU and GPU, explicit
      and implicit where the example allows. Tolerances: exact event sequences (active
      surfaces, substeps, retries) plus value tolerances set from the first runs and
      justified in docs/deviations.md; how often GPU and CPU take different plastic paths
      is reported.
   5. Femora's retry and substep recovery, tested on a case that needs it.
   OpenSees references for nonlinear materials stay tiny (material paths; the 1x1x25
   column, 1-2 s): run once, stored in the repository, compared against by the tests;
   OpenSees never runs in the normal check. Bigger nonlinear models run only in FemoraX.
3. **Laterally loaded pile**: beams, sections, embedded interfaces.
4. **DRM basin and dynamic pile-soil interaction**: H5DRM, PML, absorbing boundaries.
5. **Rotated two-pile bent**: fiber sections, ForceBeamColumn, multi-GPU using Femora's
   METIS partitions.

## Open decisions

- Test framework (GoogleTest or Catch2).
- Python bindings (nanobind or pybind11).
- Solver: decided ("Linear solvers"): matrix-free operator, own CG (symmetric positive
  definite) and GMRES (otherwise), chosen from the declared tangent symmetry; Jacobi, then
  Chebyshev and matrix-free multigrid; Eigen in tests only; hypre optional; no Trilinos.
- Details of the HDF5 schema v0.
- FemoraX license: settled with the user, 2026-12-20. FemoraX is research software under OpenSees'
  terms (noncommercial educational, research and non-profit use; `COPYRIGHT`), since code ported
  from OpenSees is a derivative work; the ported files are listed there with OpenSees' notice.
  Femora stays Apache 2.0: the two are separate programs, and FemoraX ships as its own package.
