# Deviations from OpenSees

FemoraX matches OpenSees where OpenSees is correct and deviates deliberately where we know
better (CLAUDE.md rule 1). Every difference from the OpenSees class a component comes
from, with the reason and the evidence, and every tolerance looser than the default, is
listed here. A component is not finished until its deviations are.

Default tolerances (until a component states otherwise):

- Material strain-path tests: relative 1e-14 on stress and tangent.
- Element tests: relative 1e-12 on force, stiffness and mass.
- System tests (Femora-style models run through both programs, every recorded value):
  relative 1e-12 of the largest magnitude of each response (displacement, velocity,
  acceleration), for every renumbering, layout and backend. Bit-identity is not expected
  even without renumbering: FemoraX sums element contributions in its own order (the
  gather scatter) and sums damping forces point by point (stdBrick entry below), and the
  differences then grow through the time steps. The first system test
  (`tests/system/soil_column`, 10x10x40 column, 4000 steps) shows 4.8e-13 at most
  (acceleration; 1.8e-15 on displacement), with renumbering off or on, on the CPU and the
  GPU. The same column with SSPbrick: 5.8e-13 (acceleration; 1.8e-14 displacement), CPU
  with renumbering off and on, GPU.
- Implicit system tests (Newmark, LoadControl): relative 1e-8, for the same reason plus the
  iterative solves (FemoraX's Krylov solves stop at a relative residual of 1e-12, OpenSees
  solves directly; the acceleration, c3 dU with c3 = 1/(beta dt^2), amplifies the
  difference most). Observed: 2x2x10 column, all four gravity/algorithm variants, 6.5e-10;
  10x10x40 column (9840 equations, 500 steps): implicit-dynamic gravity and Linear,
  4.2e-9 (acceleration; 8e-12 displacement), CPU and GPU, renumbering off and on; static
  gravity and Newton, 5.6e-9 (acceleration; 8.8e-12 displacement), CPU and GPU. With
  SSPbrick (lumped mass): 2x2x10, all four variants, 1.4e-10; 10x10x40, dynamic gravity
  and Linear 2.5e-10, static gravity and Newton 2.9e-10 (acceleration; 4.4e-12
  displacement), CPU (renumbering off and on) and GPU.

- Nonlinear system tests (PressureDependMultiYield; stored OpenSees output,
  `tests/system/soil_column/nonlinear_check.sh`): explicit stages relative 1e-12 (observed
  1.4e-13 and 2.4e-13 on one SSPbrick of dense and of loose sand, 1000 steps with plastic
  flow); implicit stages per case from the first runs: one stdBrick 1e-6 (observed
  2.8e-7), one SSPbrick 5e-5 (observed 1.9e-5, acceleration; displacement 4.7e-7). The
  implicit cases agree to 1e-16 for the first 45 shaking steps, then a rounding-level
  difference changes a plastic decision and the Newton iterates converge, within the
  NormDispIncr 1e-10 test, to slightly different answers. It is not FemoraX-specific: a
  host replica of OpenSees' algorithm with FemoraX's physics and exact 3 x 3 solves
  differs from itself by 4.7e-7 (SSPbrick) and 1.8e-7 (stdBrick) in displacement when only
  the pivoting of the linear solve changes, and from OpenSees by 1.8e-7 and 2.5e-7. The
  Newton iteration counts agree step by step for the stdBrick case (482 in 100 steps) and
  differ in one step of the SSPbrick case (95: 6 against 5). The explicit cases, with no
  linear solve, stay at rounding: the material, state, commit and stage logic are those of
  OpenSees. On the GPU (fused multiply-adds, CUDA's pow, exp and log) the same rounding
  sensitivity changes plastic decisions in every case: explicit 7.1e-7 and 1.2e-6,
  implicit 1.9e-4 (stdBrick) and 7.3e-5 (SSPbrick); tolerances 5e-6 (explicit), 5e-4 and
  2e-4 (implicit). The Gauss-point paths (test_pdmy_reference, DeviceBackend) separate
  rounding from branch flips: 31 of 32 within 2.3e-11, one flipped.

- Nonlinear system tests, PressureIndependMultiYield (same stored-output checks): one
  frictional SSPbrick, explicit, 1e-12 (observed 6.0e-14); a 4-SSPbrick layered column
  (frictional below, Femora's basin clay above), explicit, re-equilibrated with Newton,
  1e-12 (observed 6.5e-14). With Femora's ModifiedNewton -factoronce re-equilibration the
  clay's first plastic step takes OpenSees' `isLoadReversal` at a zero strain increment,
  where the sign of a rounding-level difference (`setTrialStress` recomputes the deviator)
  decides between a load reversal (elastic tangent) and loading (plastic tangent): a host
  replica of OpenSees' algorithm with FemoraX's physics and exact solves follows OpenSees
  (one iteration, residual 9.8e-17), FemoraX's CG solutions of the elastic gravity stage
  differ in the last bits and take the other branch (active surface 2), and ModifiedNewton
  keeps that tangent for the whole stage, which then ends within the NormUnbalance 1e-7
  test but apart. Tolerances from the runs: the explicit 4-element column 1e-6 (observed
  7.9e-8; stress3D6 1.3e-8), one clay stdBrick implicit 1e-5 (observed 2.0e-6), the
  4-element stdBrick column implicit 5e-6 (observed 6.5e-7). On the GPU: the explicit
  frictional element 7.0e-14 and the Newton-re-equilibrated column 5.5e-14 (tolerance 5e-6,
  as the other explicit cases), the ModifiedNewton column 7.9e-8 (1e-6), the implicit clay
  element 5.6e-6 (5e-5) and column 1.7e-6 (2e-5).

- Femora's nonlinear soil column (its example `nonlinear_layered_soil_column.py`, exported
  by Femora unchanged, on the first 2 s of shaking, 1.9-3.9 s of FrequencySweep; stored
  OpenSees output, `tests/system/femora_example/femora_example_check.sh`): retry events
  equal and in order (OpenSees and FemoraX both retry re-equilibration steps 4 and 5 once);
  displacement, stress3D6 and strain3D6 relative to their largest values, and the surface
  PGA and 5% response spectrum (100 periods, 0.02-5 s) relative to their peaks: 1e-9 on
  host backends (observed 4.2e-13, 9.2e-13, 1.1e-11; 6.9e-13 and 1.8e-12), 5e-4 on GPUs
  (observed 3.0e-6, 8.7e-6, 5.6e-5; 2.1e-6 and 2.8e-5: fused multiply-adds change plastic
  decisions, which the implicit steps carry forward). Acceleration and velocity histories
  are reported, not compared step by step: the shaking stage converges to NormDispIncr
  1e-5 m, which allows up to 40 m/s^2 of acceleration at dt = 0.001, so step values carry
  that slack (on the CPU they still agree to 2.6e-11 and 1.3e-12; on the GPU 7.0e-3 and
  9.9e-5); the PGA and the spectrum are what site response uses.

- Wide columns (`tests/system/soil_column/wide_column_check.sh`, ctest
  `system.wide_column_vs_stored_opensees`): an n x n x 25 SSPbrick column with laminar sides,
  the layers and motion of `column25_ssp_explicit`, against that case's stored 1 x 1 x 25
  OpenSees output; every node against the reference node at its height, every element
  against the reference element of its layer, over the first 0.5 s of shaking. Relative
  2e-5 (observed: 30 x 30 on the GPU 3.1e-6 in acceleration, 2.5e-7 in displacement,
  1.1e-6 in strain; 6 x 6 on the CPU 3.4e-6, 2.7e-7, 6.4e-7). Not at rounding, for two
  reasons found on the laptop runs (2026-11-09):
  - The re-equilibration cannot use the single column's test. Its NormUnbalance 1e-7 is an
    absolute force norm, which grows with the number of columns; scaled by the square root
    of the equations, Newton still stalls in a 2-cycle (CPU: 1.3e-4 and 1.6e-4) or at 3e-4
    (GPU) in the first plastic steps, and ModifiedNewton -factoronce fails at step 2. The
    test uses NormDispIncr 1e-9 (2e-9 at 60 x 60): the cycle there moves the solution by
    about 6e-10 in norm, 2e-12 per DOF. A 1 x 1 x 25 FemoraX run with that test differs
    from the stored OpenSees run by only 2.7e-8.
  - The columns do not stay identical. Rounding-level differences between columns
    (different summation orders at interior and side nodes, the iterative solves) decide
    some plastic loading or unloading branches differently from column to column in the
    re-equilibration, so at the start of shaking the columns already differ by 5e-9
    (displacement) and later plastic events spread that to 1e-7 (displacement) and up to
    7e-6 (acceleration, at 2 s) between columns. The explicit shaking itself stays at
    rounding (1 x 1 x 25: 6e-13 against OpenSees).

## Entry format

```
### <Component> — <one-line summary>
- OpenSees: <file>, commit <hash>
- Difference: <what FemoraX does differently>
- Why: <reason>
- Effect on results: <none / roundoff / bounded by ...>
- Test: <test that covers it>
```

## Entries

### DispBeamColumn3d — the beam's own rotary inertia, lumped and consistent (decided with the user, 2026-11-19)
- OpenSees: `SRC/element/dispBeamColumn/DispBeamColumn3d.cpp` (`getMass`), commit 955ceb0: the
  lumped mass is `0.5 rho L` on the three translations of each node and nothing on the
  rotations; the consistent mass (`-cMass`) is the cubic Hermite / linear axial matrix with no
  torsional mass (the lines are commented out: "CURRENTLY NO TORSIONAL MASS") and no rotary
  inertia of bending.
- Difference: FemoraX's beam computes its rotary inertia from the density and the section
  (docs/design.md, "Structures" and "Beams"): lumped, `rho (Iy + Iz) L / 2` about the member
  axis (the polar moment, not the torsion constant J) and `rho Iy L / 2`, `rho Iz L / 2` about the
  transverse axes, in global axes the diagonal of the rotated tensor (exact for members along
  the global axes); consistent, OpenSees' matrix plus the torsional mass
  `rho Ip L / 6 [2 1; 1 2]` and the Rayleigh-beam rotary inertia `rho I / (30 L) [36 3L -36 3L;
  ...]`. A model that wants OpenSees' behaviour (or Femora's scaled rotary inertia) gives the
  beam density 0 and its masses as nodal masses. With OpenSees' `-mass` (schema 1.1
  `mass_per_length`, decided with the user 2026-11-20, option a), the translational mass is the
  given mass per length and the rotary inertia comes from the density it implies,
  `mass_per_length / A`; OpenSees gives these rotations no mass (Femora's OpenSees export should
  warn).
- Why: a rotation without mass has no inertia, and OpenSees' explicit integrators refuse a
  massless DOF (`DiagonalDirectSolver`: "aii = 0"); Femora works around it with scaled nodal
  masses. The physical rotary inertia keeps the stable step of the order of the axial one
  (measured: 0.58 L / c for a typical section).
- Effect on results: the translational mass equals OpenSees' bit for bit (and the whole
  matrix when the rotary inertia is zero); the rotations gain their physical inertia, which is
  small for slender members (its effect on bending frequencies is of order (r / L)^2).
- Test: `DispBeam3dReference.MatchesOpenSees` (lumped and consistent mass with zero rotary
  inertia: bit for bit), `DispBeam3d.LumpedMassHasTheRotaryInertia`,
  `DispBeam3d.ConsistentMassGivesTheRigidKineticEnergy` (translation, torsion and both
  bending rotations: exact).

### DispBeamColumn3d — Rayleigh damping formed in the basic system; betaKcomm without PDelta's geometric term (2026-11-19)
- OpenSees: `SRC/element/Element.cpp` (`getRayleighDampingForces`), commit 955ceb0:
  `(alphaM M + betaK Kt + betaK0 K0 + betaKc Kc) v` with 12 x 12 matrices; `Kc` is
  `getTangentStiff()` at the last `commitState`, which for PDelta includes the geometric
  stiffness of the committed axial force.
- Difference: FemoraX forms the stiffness terms in the basic system (`(betaK kb_t + betaK0 kb_0
  + betaKc kb_c) T v` through the transformation, plus `betaK` times PDelta's geometric stiffness
  of the current axial force), so no 12 x 12 matrix is held in a thread (performance rule 3a).
  `kb_c` is the sections' committed tangent: the geometric term is left out of `betaKc`,
  because it needs the committed axial force, which the element does not store.
- Why: the kernels' register and memory budget; `betaKc` with PDelta is rare, and Rayleigh
  stiffness damping is refused on beams in explicit stages (docs/design.md, "Structures").
- Effect on results: alphaM bit for bit; betaK, betaK0 and betaKc (Linear) within 4.3e-14 of
  the largest damping force; betaKc with PDelta differs by the geometric term, 2.2e-2 of the
  damping force in the test cases (axial forces of the order of 1e3 with these sections).
- Test: `DispBeam3dReference.MatchesOpenSees` (each Rayleigh factor alone, 24 cases per
  transformation).

### H5DRM — the DRM file is read in its own frame; a transformation turns its motions too (decided with the user, 2026-11-19; schema 1.0)
- OpenSees: `SRC/domain/pattern/drm/H5DRMLoadPattern.cpp`, commit 955ceb0: every z
  displacement and acceleration read from the file is negated (lines 1122-1125,
  1302-1305) while the station coordinates are not, and the coordinate transformation
  (`lam_transform`) moves the stations only, never the motion vectors.
- Difference: FemoraX reads the file's stations and motions in one frame, as they are (no
  flip of z), and with the transformation on turns the motions with the stations
  (`u_model = T u_file`, for displacement, acceleration and the velocity derived from them;
  `crd_scale` scales coordinates only). The box description `drmbox_*` is optional
  (`drmbox_x0` the origin when absent). Schema 1.0: an H5DRM pattern in a 0.x file is
  refused with a message that explains the change (`io/model_reader.cpp`).
- Why: displacement and acceleration are vectors; a change of frame applies to points and
  vectors alike, or the file no longer describes a wave field that satisfies the equations
  of motion. OpenSees' z flip forces DRM files to be prepared with negated z motion, and a
  file prepared that way for Site 2 (`HaywardFault_SW4_DRM_Site2.h5drm`) ended with x and y
  inconsistent with each other.
- Effect on results: against SW4's two stations of Site 2 (the free field: the box in SW4's
  layered medium, Uniform damping at SW4's ratios, Stampede3 2026-11-19), the user's file in
  one frame read as is correlates 0.996-0.999 in every component, its Fourier amplitudes
  within 0.90-1.02 over 0.5-6 Hz, with 0.04-0.11 m/s2 leaking out of the DRM box; the file
  prepared for OpenSees' flip gives 0.65-0.70 in z (a spurious vertical burst of 2.6x SW4's
  vertical motion) and 0.24-0.51 m/s2 leaking out. A file made for OpenSees must have its z
  motion negated before FemoraX reads it (the converter warns).
- Test: `DrmFreeField.AFileInATurnedFrameMovesAsTheFreeField` (a file turned by 40 degrees
  about an oblique axis, turned back by the transformation: 2.3e-14, as the unturned file),
  its Uniform- and Rayleigh-damped variants; the fixtures `h5drm_in_0_7_file` and
  `h5drm_file_without_box` (`tests/io/make_fixtures.py`).

### H5DRM — the DRM forces include the layer's Rayleigh damping (decided with the user, 2026-11-12)
- OpenSees: `SRC/domain/pattern/drm/H5DRMLoadPattern.cpp` (`CalculateBoundaryForces`),
  commit 955ceb0
- Difference: OpenSees' effective forces use the DRM elements' mass and stiffness only
  (`-M_be a_e - K_be u_e`, `M_eb a_b + K_eb u_b`), even when the elements have Rayleigh
  damping; FemoraX adds the layer's damping, `C v` with `C = alphaM M + (betaK + betaKinit +
  betaKcomm) K` for the elastic layer, applied as `M (a + alphaM v) + K (u + beta v)`. The
  free field's velocity: central differences of the file's displacement samples,
  interpolated like the displacement (a file's own velocity dataset: later). Undamped DRM
  layers are unchanged, bit for bit.
- Why: the DRM layer is soil; with damping in the layer and not in the forces the free field
  is not reproduced (docs/design.md, "Damped DRM layer").
- Effect on results: models whose DRM layer has Rayleigh damping (Femora's basin: its soil
  regions include the layer) differ from OpenSees by the damping force of the free field in
  the layer. A damped box inside a damped layer follows the damped free field within 8.5e-4
  of its peak displacement; with OpenSees' forces within 4.1e-2.
- Uniform damping in the layer (2026-11-18): the forces are the layer elements' own force of
  the free field (with the damping filters' state per element and side), so a Uniform-damped
  box follows the free field within 1.9e-14. OpenSees has no counterpart here: its
  UniformDamping acts on stdBrick (not SSPbrick) and its DRM forces ignore it.
- Test: `DrmFreeField.ADampedBoxInsideADampedLayerMovesAsTheFreeField`,
  `DrmFreeField.AUniformDampedBoxInsideAUniformDampedLayerMovesAsTheFreeField`.

### H5DRM — a time that reaches the record's end by rounding still gets its forces (2026-11-19)
- OpenSees: `SRC/domain/pattern/drm/H5DRMLoadPattern.cpp` (`CalculateBoundaryForces`:
  `currentTime > tend` gives no forces), commit 955ceb0
- Difference: FemoraX compares with a tolerance of 1e-9 of the sample interval and clamps the
  time to `[tstart, tend]`: a step whose accumulated time lands on the last sample (400 steps
  of 2e-4 give 0.08000000000000002 against tend = 0.08) gets the last sample's forces.
- Why: OpenSees drops the DRM forces of that step, a rounding artefact; found by the implicit
  free-field test, whose last step lost its forces (2.6e-4 of the peak displacement at the
  last step, rounding before it).
- Effect on results: only a step at the record's last sample; the Site 2 basin's stages end
  before it.
- Test: `DrmFreeField.ImplicitBoxInsideTheLayerMovesAsTheFreeField` (2.7e-14).

### H5DRM — a pattern factor other than 1 is refused (2026-11-10, milestone 4)
- OpenSees: `SRC/domain/pattern/drm/H5DRMLoadPattern.cpp`, commit 955ceb0
- Difference: OpenSees reads the pattern's `factor` and stores it, but never applies it to
  the DRM forces. FemoraX refuses a factor other than 1 as an unsupported component, with a
  message to scale the DRM file instead (`io/support.cpp`).
- Why: a model with factor 2 would run at factor 1 in OpenSees and at factor 2 in a FemoraX
  that applied it: the same input would mean different things. Refusing keeps the meaning
  unambiguous until Femora and OpenSees agree.
- Effect on results: none for factor 1 (Femora's default).
- Test: the fixture `h5drm_factor` (`tests/io/make_fixtures.py`).

### Tolerances of other compilers and GPUs — Intel's and Windows' math libraries, borderline retries (decided 2026-11-11; MSVC 2026-12-21)

**What.** Three checks are looser outside the GCC host builds, and only there:

1. The PressureDependMultiYield strain-path test (`tests/unit/test_pdmy_reference.cpp`)
   allows a relative difference of 1e-13 (instead of 1e-14) when compiled with Intel's
   compilers (`__INTEL_LLVM_COMPILER`, the `s3-sycl-pvc` preset's host code), and on machines
   whose glibc is older than 2.34 (Lonestar6: 2.28; 2026-11-22), and 3e-12 when compiled with
   MSVC (`_MSC_VER`; 2026-12-21, below).
2. The Femora example system test (`tests/system/femora_example/femora_example_check.sh`)
   compares the retry and substep events exactly on host builds and only reports a
   difference on GPU builds; its field tolerances are unchanged on every backend.
3. A TenNodeTetrahedron with Uniform damping equals the undamped one in a static step within
   1e-14 of the largest force on GPU builds (2026-12-24;
   `UniformDampedKernels.DampedMultiYieldColumnsTakeTheStageAndEveryVariantAgrees`); bit for bit
   on hosts, and for every other element on GPUs too.

**Why.** The checks are bug detectors that rely on one compiler's arithmetic (the first two on GCC
builds reproducing OpenSees bit for bit); no physical result depends on these last digits.

1. Intel's compilers, even with `-fp-model=precise`, call Intel's own math library (`pow`,
   `exp`, ...), whose last bits differ from glibc's. The differences are at rounding level
   and change no plastic branch. An older glibc has the same effect: on Lonestar6 (glibc 2.28)
   the test differs from the stored data in 3 of its 32 files by up to 6.2e-14, OpenSees built
   on that machine (`scripts/ls6_opensees.sh`) differs from the stored data in the same three
   files, and against that OpenSees' own data FemoraX is bit for bit in all 32 (208,152
   values). Every other reference comparison passes there unchanged.
2. A Newton iteration whose convergence test lands on the edge of its tolerance passes or
   fails on the last bits of the residual, so a retry can appear on one backend and not on
   another while every field stays within tolerance.
3. The two elements are two kernels, and nvcc merges other multiply-adds in one than in the other
   (`--fmad=true`). H200: one unit in the last place (-489.79964709476218 against
   -489.79964709476224); the same test with `--fmad=false` is bit for bit.

**Evidence.** (1) The Intel-built OpenSees against the stored GCC data: up to 5.8e-14 of a
file's largest value (`tests/reference/README.md`); FemoraX built with `icpx`: up to 5.8e-14
on the same paths, most files still bit-identical. (2) Intel GPU (Data Center GPU Max 1550,
2026-11-11): OpenSees retries once at step 10 of the re-equilibration and FemoraX converges
without the retry, while displacement agrees within 1.9e-6, stress within 1.9e-5, strain
within 4.8e-5, the surface PGA within 6.0e-6 and the 5 % surface spectrum within 4.1e-5 of
its peak (tolerance 5e-4). CPU and CUDA builds reproduced the event sequence exactly.

**MSVC builds (approved by the user, 2026-12-21).** The same PressureDependMultiYield test
allows 3e-12 (instead of 1e-14) when compiled with MSVC (`_MSC_VER`: the `windows` preset and the
Windows wheel), for the same reason as Intel's: Windows' C runtime (UCRT) has its own `pow` and
`exp`. OpenSees' own Windows release is built with MSVC too, so it calls the same UCRT functions
at the same points of the same code (the port keeps OpenSees' operation order): OpenSees on Windows
differs from OpenSees on Linux in the same way. The difference belongs to the C runtime's math
library, not to either program. (No Windows build of OpenSees was run for this entry.)

*Evidence (Windows 11, VS 2022, MSVC 19.40, UCRT; branch `windows`).*
- The build uses MSVC's default `/fp:precise`: no `/fp:` or `/arch:` option in any compile
  command (`build.ninja`), so no `/fp:contract`, no `/fp:fast`, and SSE2 code with no FMA
  instruction (`dumpbin /disasm`: 0 `vfmadd`/`vfmsub`/`vfnmadd`/`vfnmsub` in
  `femorax_unit_tests.exe` and `femorax.exe`). Multiply-adds are not contracted.
- 27 of the 32 files are bit for bit; 5 differ (203,404 of 208,152 values bit for bit), first at
  step 40 (backbone, random reversals), 46 (dense Ottawa, tension), 76 (dense Ottawa, cyclic
  1e-3), 107 (dense Ottawa, random reversals) and 132 (dense Monterey, random reversals). The
  largest difference, 1.39e-12 of the file's largest value, is in dense Ottawa, random reversals,
  and grows with the step after the first difference (its first: `sig4` at step 107,
  14.889795944778776 against OpenSees' 14.889795944778777); the other four stay below 6.2e-14.
- The cause, found by logging every `pow`, `exp`, `log`, `sin`, `cos` and `asin` call of the 32
  paths and evaluating each with glibc 2.35 (WSL, Ubuntu 22.04): 43 distinct calls of `pow(x, 0.5)`,
  `pow(x, 0.7)` and `exp(x)` return a different last bit, every one an argument whose exact result
  lies within 0.012 ULP of the midpoint between two doubles, where the two libraries round opposite
  ways (sometimes MSVC is the correctly rounded one, sometimes glibc). In the worst file the first
  output difference (step 107) comes from the dilatancy rule's
  `std::exp(dilateParam2 * cumuDilateStrainOcta)` (`pressure_depend_multi_yield.hpp`):
  `exp(0.021338414018725157)` is 0x1.0585760fd552fp+0 from UCRT (0.509 ULP from the exact value)
  and 0x1.0585760fd5530p+0 from glibc (0.491 ULP); with glibc's value for that one call the first
  difference moves to step 170 (the next such call). In the tension path it is
  `pow(0.4267449850272821, 0.5)` at step 46: 0x1.4e77bab2d0777p-1 from UCRT (correctly rounded),
  0x1.4e77bab2d0778p-1 from glibc (0.5005 ULP). With glibc's values for the 43 calls, all 32 files
  are bit for bit with OpenSees on MSVC: nothing else differs.
- Why 3e-12 and not 1e-13: the material's history (surface centres, accumulated strains)
  carries a last-bit difference into every later step, where it grows (the worst file from
  1 ULP at step 107 to 1.39e-12 later in the path); 3e-12 leaves about twice the observed
  largest value, as 1e-13 does for Intel's 5.8e-14 and 6.2e-14. Every other unit test
  (OpenSees comparisons included) passes on MSVC at its usual tolerance.

### CentralDifference with lumped stdBrick — lumped mass in the residual too
- OpenSees: `SRC/analysis/integrator/CentralDifference.cpp`,
  `SRC/analysis/integrator/TransientIntegrator.cpp` (`formEleResidual`),
  `SRC/element/brick/Brick.cpp` (`formInertiaTerms`), commit 955ceb0
- Difference: OpenSees forms the CentralDifference residual with
  `getResistingForceIncInertia`, and `Brick::formInertiaTerms` computes the inertia force
  `M*a` with the consistent mass whatever `massType` says; the system matrix
  `c3*M + c2*C` uses the lumped mass (`getMass`). The step solved is
  `M_L*U/dt^2 = P - K*u + M_C*(2u - u_prev)/dt^2 - ...`, which carries the spurious term
  `(M_L - M_C)*(2u - u_prev)/dt^2`: an artificial stiffness that grows as `1/dt^2`.
  FemoraX uses the lumped mass in both places (textbook central difference with a lumped
  mass, the same mass ExplicitDifference uses).
- Why: OpenSees' result is wrong and depends on the step size. On a 2x2x10 column under
  gravity and a base motion, alphaM damping only, the peak settlement of the top is
  1.620e-3 for ExplicitDifference (FemoraX and OpenSees agree to 7e-15) and for FemoraX
  CentralDifference (1.620e-3 at dt = 2.5e-4, 1.620e-3 at 1.25e-4), but 2.73e-4 for
  OpenSees CentralDifference at dt = 2.5e-4 and 8.19e-5 at 1.25e-4. The closed form of
  the first steps confirms the cause: after step 1 (identical in both), the step-2
  displacement next to the fixed base differs by exactly `u1/3`, the consistent-mass
  coupling to the base nodes.
- Effect on results: FemoraX does not match OpenSees for CentralDifference with lumped
  stdBrick elements; it matches ExplicitDifference and the physics. Consistent-mass models
  run their explicit stages with the lumped mass (the next entry but one).
- Also in Newmark: see the next entry.
- Test: `tests/system/soil_column/make_models.py <dir> 2 2 10 1.0 2.5e-4 --integrator
  CentralDifference` (and the same with `ExplicitDifference --mass-damping-only`), compared
  with `compare.py`.

### Newmark with lumped stdBrick — a true lumped mass (decided 2026-11-06, milestone 1b)
- OpenSees: `SRC/analysis/integrator/Newmark.cpp` (`formEleTangent`: `addMtoTang`, which
  uses `getMass()`), `TransientIntegrator::formEleResidual` (`getResistingForceIncInertia`),
  `SRC/element/brick/Brick.cpp` (`formInertiaTerms`), commit 955ceb0
- Difference: OpenSees honours `-lumped` only in the tangent; the residual's inertia force
  uses the consistent mass. With Newton the analysis silently converges to the
  consistent-mass answer; with Linear each step solves `(c1*K + c3*M_L) dU = R(M_C)`,
  which is neither model. FemoraX uses a true lumped mass (in residual and tangent alike)
  when the model asks for lumped mass, as its explicit integrators do; consistent mass
  is the consistent mass in both places, as in OpenSees.
- Why: the requested model is the lumped one, and OpenSees' Linear result is wrong and
  depends on the step size.
- Evidence: 2x2x10 column, gravity plus the x sweep, Newmark 0.5/0.25, no damping; largest
  top x displacement: consistent with Newton or Linear 1.835e-3 (dt 2.5e-4); `-lumped`
  with Newton the same to 1e-9; `-lumped` with Linear 2.69e-4, 7.13e-4, 1.42e-3 at dt =
  2.5e-4, 1e-3, 5e-3 (97%, 77%, 28% off); a true lumped mass (massless bricks + nodal
  masses) 1.856e-3, 2% from consistent, a genuine modelling difference. Standalone
  reproduction: `tests/reference/opensees_issues/5_newmark_lumped_brick.tcl`.
- Effect on results: models with lumped stdBrick in implicit stages differ from OpenSees
  (about 2% here against `-lumped` with Newton). Femora's default is consistent mass
  (`lumped=False`), and the system tests against OpenSees use consistent mass.
- Test: to come with the Newmark step (lumped against OpenSees with nodal masses and
  massless elements, which is the same model).

### Explicit stages — a consistent mass is lumped for them (decided with the user, 2026-12-17)
- OpenSees: `SRC/analysis/integrator/ExplicitDifference.cpp`, `CentralDifference.cpp`,
  `SRC/element/brick/Brick.cpp` (`getMass`, `formInertiaTerms`), `DispBeamColumn3d.cpp`, `ForceBeamColumn3d.cpp`,
  `TrussSection.cpp` (`-cMass`), commit 955ceb0
- Difference: an explicit stage of a model whose elements ask for a consistent mass (stdBrick without `-lumped`, the
  default in Femora; beams and trusses with `-cMass`) runs with those elements' lumped mass: their nodal masses, their
  alphaM damping force, the stable step, the ground-motion and DRM loads. Implicit and static stages of the same run keep
  the consistent mass. OpenSees solves its explicit integrators with the mass the elements give, so with a consistent
  mass it solves a full mass matrix every step (and with `system Diagonal` it fails). Before, FemoraX refused such
  models in explicit stages.
- Why: explicit integration is a diagonal update; a consistent mass would need a linear solve per step, which takes the
  point out of an explicit stage. Every explicit code lumps. The user's Femora models keep their bricks' default mass and
  run gravity (relaxation, which uses no mass) then explicit shaking without a change.
- Effect on results: an explicit stage of a consistent-mass model gives the lumped-mass model's result, bit for bit (a
  modelling difference from the consistent mass of the order of the mesh's discretization error: 2 % on the 2x2x10
  column above); implicit stages are unchanged.
- Test: `InternalForce.ExplicitStagesLumpAConsistentMass`,
  `PurposeStages.ExplicitStagesLumpAConsistentMassAndImplicitOnesKeepIt`,
  `BeamKernels.ExplicitStagesLumpTheConsistentMassOfMembers`.

### Stage end time — the Tcl loop's rounding of getTime
- OpenSees: `SRC/tcl/commands.cpp` (`getTime` prints the domain time with `"%f"`);
  Femora: `src/femora/components/analysis/analysis.py` (`while {[getTime] < %f}`)
- Difference: none intended; recorded because it is easy to get wrong. A stage with
  `final_time` runs while `time < final_time` with both rounded to six decimals, as the
  Tcl loop compares them. With the accumulated time `0.9999999999999176` after 4000 steps
  of 2.5e-4, the loop prints `1.000000` and stops, so a 1 s stage has 4000 steps, not 4001.
- Test: `tests/system/soil_column` (both programs record the same 4000 steps).

### stdBrick — Rayleigh damping forces summed point by point
- OpenSees: `SRC/element/Element.cpp` (`getRayleighDampingForces`) with
  `SRC/element/brick/Brick.cpp`, commit 955ceb0
- Difference: OpenSees forms the element damping matrix
  `C = alphaM*M + betaK*K + betaK0*K0 + betaKc*Kc` and multiplies it by the nodal
  velocities. FemoraX never forms `C`: at each Gauss point it pushes the damping stress
  `(betaK*Dt + betaK0*D0 + betaKc*Dc) * (B v)` through `B^T`, and adds
  `alphaM * rho * N_j * dvol * v` per point (consistent mass: `v` interpolated at the point;
  lumped mass: the node's `v`).
- Why: the explicit path must not form matrices (docs/design.md, "Explicit analysis";
  CLAUDE.md, Performance), and the matrix-free form is what the GPU kernels run.
- Effect on results: rounding only. Against OpenSees on 4 geometries x 2 materials x 4
  velocity fields, the largest difference is 2.0e-15 of the largest entry; 271 of 1,536
  values are bit-identical. Internal force, tangent, initial tangent and both mass
  matrices are bit-identical (47,119 of 48,384 values in total).
- Test: `tests/unit/test_std_brick_reference.cpp` (gate: relative 1e-12, the element
  default).

### PressureDependMultiYield — per-material pAtm, and the port's structure
- OpenSees: `SRC/material/nD/soil/PressureDependMultiYield.cpp` (with `T2Vector.cpp`,
  `MultiYieldSurface.cpp`), commit 955ceb0
- Difference:
  - `pAtm` (Femora's `pa`): OpenSees keeps one static `pAtm`, set by each constructor, so
    at run time every PressureDependMultiYield material uses the last constructed one's
    (`isCriticalState`, lines 2047-2051; the surfaces are set up with each material's own).
    FemoraX uses each material's own `pa` everywhere. Femora's example gives every soil
    the same `pa`, so it makes no difference there.
  - The per-material static arrays are Params and the static workspaces are locals; every
    workspace was checked to be written before it is read within one call, so none carries
    a value between calls or between points (OpenSees' would carry it between points if
    any function read one first; none does).
  - `elast2Plast` (the switch to the plastic stage) changes the committed state on the
    first `getStress`/`getTangent` after the switch, and a revert does not undo it. FemoraX
    runs it inside the update on a copy of the committed state, and the result becomes
    committed at the commit. Being a pure function of the committed state, it gives the
    same values, and a reverted step that is redone sees the same input.
  - Recursion (`stressCorrection`, `deviatorScaling`) is a loop; OpenSees' `exit()` on
    impossible states (`secondOrderEqn`'s complex or negative roots, "error in surface
    motion") makes the stress NaN instead, so the step fails and the analysis can retry.
    A conversion of an out-of-range double to int in `setSubStrainRate` (undefined in C++;
    only at zero confinement) is clamped. `strainPTOcta` starts at 0 (OpenSees leaves it
    unset if no pair of surfaces brackets the phase-transformation ratio).
  - Load stage 2 (elastic with the initial pressure, for u-p elements) is not ported:
    schema 0.4 has stages 0 and 1.
- Why: correctness (`pa`), GPU kernels without static or global state (CLAUDE.md rule 2),
  and a failed step instead of a stopped program.
- Effect on results: none on the verification data: 208,152 of 208,152 stress and tangent
  values bit-identical to OpenSees along 32 strain paths (Femora's dense Ottawa, loose
  Ottawa and dense Monterey, and a user G/Gmax backbone; consolidation in the elastic
  stage, the switch, monotonic and cyclic shear from 1e-5 to 1e-2, reversals, confinement
  changes, extension, switching back and forth, discarded trials). Different `pa` values
  across materials change the critical-state terms. On the GPU (nvcc fuses multiply-adds;
  CUDA's pow, exp and log are not glibc's) the same paths agree with the host to 2.3e-11
  or better in 31 of 32 files; in one (loose Ottawa, random reversals near liquefaction) a
  different plastic branch is taken and the result differs by 3.2e-6 of the largest value
  (`PressureDependMultiYieldReference.DeviceBackend` reports both).
- Test: `tests/unit/test_pdmy_reference.cpp` (gate: relative 1e-14, the material default;
  observed: bit-identical), `tests/unit/test_pdmy.cpp`; the standalone OpenSees example
  `tests/reference/opensees_issues/7_pdmy_global_patm.tcl` (an unused second material with
  another `pa` changes the first one's stress by 4%).

### PressureIndependMultiYield — the port's structure, and the initial tangent
- OpenSees: `SRC/material/nD/soil/PressureIndependMultiYield.cpp` (with `T2Vector.cpp`,
  `MultiYieldSurface.cpp`), commit 955ceb0
- Difference:
  - As PressureDependMultiYield: the static arrays are Params, the static workspaces
    locals; `elast2Plast` runs inside the update on a copy of the committed state; the
    recursions are loops; impossible states (`secondOrderEqn`, "error in (direction of)
    surface motion") give NaN stress instead of `exit()`.
  - The instance members `refShearModulus`, `refBulkModulus` and the surfaces' sizes and
    moduli change at the switch to the plastic stage (`paramScaling`: by the confinement
    then, when the friction angle is positive). They are point state (`STATE::G`, `K`,
    `SIZES`, `MODULI`), so every point keeps its own, as each OpenSees instance does.
  - `getInitialTangent` returns the instance's moduli, scaled after the switch. The
    material contract's initial tangent has no state, so FemoraX returns the reference
    moduli (what SSPbrick's stabilization reads when the element is created, before any
    switch, in both programs). The two things that would read it after the switch are
    refused with this material (`io/support.cpp`): `betaKinit` damping on its elements and
    ModifiedNewton `-initial`. Femora's examples use neither.
  - Up to 40 surfaces (the schema's limit and FemoraX's buckets 20 and 40; OpenSees allows
    100).
- Why: GPU kernels without static or global state (CLAUDE.md rule 2), a failed step instead
  of a stopped program, and a stateless initial tangent in the material contract.
- Effect on results: none on the verification data: 201,516 of 201,516 stress and tangent
  values bit-identical to OpenSees along 34 strain paths (Femora's basin clay, friction 0;
  a frictional material with pressure-dependent moduli, friction 30; user G/Gmax
  backbones with and without friction; consolidation in the elastic stage, the switch,
  also with no strain increment, monotonic and cyclic shear from 1e-4 to 1e-2, reversals,
  confinement changes, extension, switching back and forth, discarded trials).
- Test: `tests/unit/test_pimy_reference.cpp` (gate: relative 1e-14; observed:
  bit-identical), `tests/unit/test_pimy.cpp`, `test_material_state` (columns of both
  elements, both force paths), the stored system cases in
  `tests/system/soil_column/nonlinear_cases.sh`.

### PressureDependMultiYield02 — the elastic-step tangent, uncommitted members
- OpenSees: `SRC/material/nD/soil/PressureDependMultiYield02.cpp` (with `T2Vector.cpp`, `MultiYieldSurface.cpp`),
  commit 955ceb0. Port: `physics/materials/pressure_depend_multi_yield02.hpp`, on a copy of the PressureDependMultiYield
  port (the same structure: static arrays as Params, workspaces as locals, `elast2Plast` inside the update, `pAtm`
  per material).
- Differences:
  - **The tangent of an elastic step in the plastic stage (a fix).** OpenSees' `getTangent` takes its moduli from
    `updatedTrialStress` when no surface is active at the end of a step. That member is not committed and is never set
    by `getStress`'s elastic branch: it holds the stress at the start of the last sub-increment of an earlier update, of a
    discarded trial, or zero in a new material. FemoraX starts every plastic-stage update with `updatedTrialStress` at
    the committed stress, as the sub-increment loop's first pass does, so the tangent of an elastic step is the
    derivative of its stress (within 1e-11; `ElasticStepTangentIsTheDerivativeOfTheStress`). The stresses do not change.
    Evidence: after isotropic consolidation to 100 kPa OpenSees' tangent is 0.0399 G (the modulus factor of a zero
    stress) where the response is 0.995-1.07 G; along the reference paths OpenSees' tangent at 52 of the 54 elastic
    plastic-stage steps differs from FemoraX's by a shear-modulus ratio of 0.036 to 2.71
    (`OpenSeesTangentAfterTheSwitchReadsAZeroStress`). Effect: implicit convergence only.
  - **`damage` and the trial stress read with Hv (judgement calls).** OpenSees' `damage` is not committed and is read
    stale in `updatePPZ` (onPPZ = 2), and with `Hv` `setTrialStress` reads the previous trial stress. FemoraX keeps both
    as committed state, which is OpenSees' value with one trial per commit (bit for bit at the 414 reference steps with
    damage). With discarded trials OpenSees' stress changes through Hv by up to 1.9e-3 of its peak; FemoraX's does not.
    The schema has no `Hv` (OpenSees' default 0), so only damage acts in a model file.
  - Kept as OpenSees (decided with the user, 2026-12-23): the plastic tangent (not the derivative of the stress update: it lacks the coupling of the
    normal's deviatoric and volumetric parts and the contraction and dilation flow; about 6 times the incremental
    response at the median of the reference paths); PTAng above the friction angle is not reset for automatic surfaces
    (OpenSees' reset is commented out); OpenSees' resets of negative cohesion, pressDependCoe and volLimit1.
  - Not ported: stage 2, `updateParameter` 12 and 13, `initPress`.
- Evidence: `test_pdmy02_reference` (4 parameter sets x 6 paths with stage switches and discarded trials, strided state:
  7,872 stresses and 45,288 tangent values bit for bit outside the fixed steps), `test_pdmy02` (11 formulation checks:
  elastic stage, purity, the tangent against differences, the yield surfaces, objectivity, step size, the backbone,
  buckets); the kernels: `MaterialState.*` columns against the host reference, bit for bit in every layout.

### PressureDependMultiYield03 — the elastic-path tangent, uncommitted members, the C factor's shear ratio
- OpenSees: `SRC/material/nD/soil/PressureDependMultiYield03.cpp`, commit 955ceb0 (Khosravifar, Elgamal, Lu and Li
  2018, Soil Dyn. Earthq. Eng. 110:43-52). Port: `physics/materials/pressure_depend_multi_yield03.hpp`, on a copy of the
  PressureDependMultiYield port (static arrays as Params, workspaces as locals, `elast2Plast` inside the update, `pAtm`
  per material).
- Differences:
  - **The tangent after an update that crosses no surface (a fix)**, as in PressureDependMultiYield02: OpenSees takes
    its moduli from `updatedTrialStress`, set only inside the sub-increment loop; right after the switch that is a zero
    stress, so the tangent is 0.167 of the elastic one at 101 kPa while the stress uses the committed confinement.
    FemoraX uses the committed stress: the exact derivative there (`ElasticPathTangentIsTheDerivativeOfTheStress`). It
    changes the tangent at 16 of the 1,274 plastic-stage steps of the reference paths and never the stress.
    `Params::tangentFromUpdated = 1` reproduces OpenSees (tests only).
  - **`damage` and `updatedTrialStress` are committed state.** OpenSees neither commits nor reverts them, so a discarded
    trial leaves its values for the next call. With one trial per commit the results are the same bit for bit; with
    discarded trials that reverse the increment OpenSees' stress changes by up to 4.6e-5 of its peak and FemoraX's does
    not (`FemoraXDiffersOnlyByItsTwoFixes`).
  - **The contraction factor's shear ratio (a fix, decided with the user 2026-12-23).** C = (1 + (|CSR - CSR0| cd)^3)
    (1 + ce CSR0)^2 measures the static shear ratio (the K-alpha effect). The 2D original takes tau12, the shear on the
    horizontal plane there; OpenSees' 3D form adds all three shears, sqrt(tau12^2 + tau23^2 + tau13^2), so tau12 (the
    shear on a vertical plane, z vertical) enters and the response depends on how the model is turned in plan once
    sigma_xx and sigma_yy differ (bidirectional shaking). FemoraX takes the horizontal plane's shear,
    sqrt(tau23^2 + tau13^2), over OpenSees' mean stress at the switch (so calibrations keep their meaning); z is
    vertical, as in Femora's models. `Params::cFactorAllShears = 1` restores OpenSees' sum (the comparison tests
    only). Evidence (`ObjectiveAboutTheVerticalAxis`, cd 16, ce 2, a history with all six strains): turned about z the
    response is the same within 6.3e-15 of the largest stress (OpenSees' factor: 0.28); where tau12 stays 0 the two
    factors agree (7.9e-16). Along the reference paths the stress changes in the 4 random walks (which carry tau12),
    by up to 0.17 of the largest stress, and nowhere else. A rotation that tilts z changes the problem (0.58), by
    design.
  - PTAng above the friction angle is kept for automatic surfaces (OpenSees' reset is commented out); stages 2 and 3
    and `updateParameter` 10 to 13 are not ported.
- Evidence: `test_pdmy03_reference` (four sands, mType 0, 1 and 2 and a user backbone, 23 strain-path files with stage
  switches and discarded trials, strided state: 58,758 values bit for bit in OpenSees' mode), `test_pdmy03` (14
  formulation checks: the mType slopes, setup, purity, the tangent against differences, objectivity about the vertical
  axis, step size, the undrained plateau, the C factor's closed form); the kernels: `MaterialState.*` columns, bit for
  bit in every layout.

### DruckerPrager — the tension cutoff, the back stress, the consistent tangent, the stage
- OpenSees: `SRC/material/nD/UWmaterials/DruckerPrager.cpp`, `DruckerPrager3D.cpp`, commit 955ceb0. Port:
  `physics/materials/drucker_prager.hpp` (`update`, the corrected form FemoraX runs; `update_as_opensees`, OpenSees'
  arithmetic, for the tests only).
- Differences (each a fix, shown by a test; the multi-surface return map of Simo and Hughes 1998, sections 3.3 and 5.2,
  and de Souza Neto et al. 2008, section 8.3):
  - **The tension cutoff is never enforced in OpenSees.** `plastic_integrator` assembles the residual and the Jacobian
    with `if (Jact(i)==1) ... else if (Jact(i)==2) ...`, and Jact only holds 0 or 1, so the cutoff's terms are never
    formed: a cutoff-only return solves the cone's equation (in the test a trial I1 = 302 kPa goes outwards to 379.5
    where the cutoff To is 52.0), and at the corner Newton pairs R(0) = 0 with a relation that is not even dimensionally
    consistent (the apex test ends at I1 = 34.6 with 4 kPa of deviatoric stress; the correct return is 52.0 with none).
    FemoraX assembles each active surface's own terms (`ReturnToTheCutoffAlone`, `ReturnToTheApex`).
  - **Kinematic hardening moves the back stress the wrong way.** OpenSees updates `mBeta_n1 = mBeta_n - (2/3) H' gamma
    n` while its residual and Jacobian assume `+`; the committed state lies outside its own surface by (4/3) H' gamma.
    Von Mises in simple shear to 10 yield strains (sigma_y 60, H 3000): with theta 0 OpenSees ends at 2.14 kPa (the
    closed form 62.98), with theta 0.4 at 29.4. FemoraX uses `+` (`SimpleShearWithLinearHardeningIsTheClosedForm`, within
    3.8e-16 of the closed form).
  - **The consistent tangent.** OpenSees' n-derivative term uses the updated deviatoric norm where the trial norm is
    right: one von Mises step to 5 yield strains gives a tangent 0.20 of the elastic stiffness away from finite
    differences (FemoraX 6.1e-12), and a hydrostatic return to the apex gives entries of -2.1e14. FemoraX uses the trial
    norm, and for a trial on the hydrostatic axis with the cone active the apex limit (no deviatoric stiffness at a
    perfectly plastic apex).
  - **The return-mapping loop** never ends in OpenSees for a NaN strain; FemoraX stops after 20 passes (`ANaNStrainEnds`).
  - **The stage-1 moduli** (mElastFlag 1: K and G from the confinement) are point state, committed: OpenSees keeps them
    and the flag as members set by the first trial and not restored by a revert, so a discarded trial decides them (it
    moves K by 6.8 % and stresses by up to 20 % in the reference). Kept as OpenSees: the switch step's stress uses the
    old moduli and its tangent the new ones.
  - **The stage** (deliberate, schema 1.22): OpenSees' `updateMaterialStage` has no effect on DruckerPrager (its
    `setParameter` returns -1; the state changes only through `setParameter ... materialState`), and it starts
    elastoplastic. FemoraX starts it elastoplastic too, and applies the model file's `update_material_stage` step:
    stage 0 is mElastFlag 0 (elastic), stage 1 is mElastFlag 2 (elastoplastic). Femora writes no stage step for
    DruckerPrager, so a Femora model behaves as in OpenSees.
- Evidence: `test_drucker_prager_reference` (4 parameter sets x 7 paths with discarded trials and commits, strided
  state): `update_as_opensees` gives OpenSees' 64,400 values bit for bit; `update` gives OpenSees' bits wherever no fix
  acts (26,294 values); `test_drucker_prager` (18 formulation checks: surfaces, closed forms, apex and cutoff returns,
  the consistent tangent against differences over 1,246 plastic steps within 3e-10, objectivity, step size). On other
  machines (x86, MKL) OpenSees' last bits differ (its 2 x 2 inverse is LAPACK's), so the tests use 1e-13 there. The
  kernels: `MaterialState.*` DruckerPrager columns, bit for bit in every layout and on the compacted path.

### J2CyclicBoundingSurface — OpenSees' errors fixed
- OpenSees: `SRC/material/nD/UWmaterials/J2CyclicBoundingSurface.cpp`, `J2CyclicBoundingSurface3D.cpp`, commit 955ceb0
  (Borja and Amies 1994; Restrepo and Taborda 2018, eqs. 3-8). Port: `physics/materials/j2_cyclic_bounding_surface.hpp`
  (`J2CyclicBoundingSurface`, the form FemoraX runs; `J2CyclicBoundingSurfaceOpenSees`, OpenSees' arithmetic, for the
  tests only; each fix marked "FIX n" where it is made).
- Differences (each a fix, shown in OpenSees' own output by `test_j2cyclic_reference`):
  1. **The elastic moduli:** OpenSees' `m_Ce` has G where 2G belongs in its normal deviatoric terms, in the initial
     tangent, the elastic and visco-elastic stages and the viscous matrix too. Its elastic K0 is 0.684 where
     nu / (1 - nu) is 0.478 (Femora's parameters), 0.647 for 0.429, 0.903 for 0.818.
  2. **The plastic tangent:** `1/3` is an integer division, so OpenSees' tangent is K 1 x 1 + 0.5 psi I; FemoraX's is
     K 1 x 1 + psi (I - 1 x 1 / 3) (psi / 2 on the engineering-shear diagonal).
  3. **A stale stress:** a deviatoric increment below 1e-10 returns the previous trial's stress (isotropic compression
     from rest gives 0 at every step; after a discarded trial, that trial's stress). FemoraX computes the stress on
     every path.
  4. **The local Newton:** its first iterate can take kappa below 0, where pow(kappa, m + 1) is NaN (step 39 of a
     monotonic shear with the Lotung parameters: stress 0 and a NaN state committed), and it accepts roots with kappa
     < 0 (the stress freezes). FemoraX brackets kappa > 0 with a bisection; a step that starts on the surface stays on
     it, and a step that starts outside it starts from the surface (below; OpenSees commits a NaN state there).
  5. **The Newton tolerance** is relative to a first residual of about 1e10 (kappa starts at 1e10 after a reversal), so
     image points 2-30 % off the bounding surface are accepted on ordinary paths, up to 15 R after large steps. FemoraX
     caps the relative part: the image point stays on the surface within 1.8e-10 over 3,600 random multiaxial steps.
  - Shared problems, fixed in both forms: `m_ElastFlag` is static in OpenSees (one stage switch changes every
    J2CyclicBoundingSurface material); FemoraX keeps each material's own stage. `m_psi_np1` is never initialized and the
    elastic stage commits it (the tangent at the switch changed from 386,667 to -297,524,055 with the memory's previous
    contents in the test); FemoraX initializes it.
  - The explicit stable step includes the viscous term chi Ce deps / dT as betaKinit = chi (contracts.hpp, `kViscous`;
    `MaterialState.AViscousMaterialLowersTheStableStepAsBetaKinit`); OpenSees has no stable-step check.
  - Kept as OpenSees: `h0` (`k_in`) is read and unused; the viscous term uses dT in static stages too and keeps the
    committed viscous stress when dT = 0; the formulation's own limits (the stress increment is parallel to the strain
    increment, so on the surface the stress does not flow along it; the cyclic loops are not Masing's).
  - **A stress beyond the strength at the switch (a fix, decided with the user 2026-12-23).** An elastic stage can
    leave a stress outside the bounding surface (Femora's parameters under oedometric gravity reach ||s|| / R = 1.155
    with the corrected moduli). From there the plastic equations have no root: OpenSees' Newton fails or ends at
    kappa < 0, and FemoraX's step failed with a NaN stress. Now a plastic step that starts outside the surface starts
    from the stress scaled back onto it, the deviatoric part divided by ||s|| / R and the mean stress kept
    (`onto_bounding_surface`; a stress on or inside it is left alone, bit for bit), and at the switch to the
    material's own law the run warns, naming the material, how many of its points lie outside and the largest
    ||s|| / R (`strength_ratio`, contracts.hpp `kStrengthRatio`; a reduction over the committed state when the stage
    switches). The scaled stress no longer balances the loads: the next stage takes the difference (the plastic
    balance of a purpose `gravity` step re-equilibrates it; a dynamic stage right after the switch sees it as a
    sudden load). Tests: `AStressBeyondTheStrengthStartsFromTheSurface` (a start at ||s|| / R = 1.58 with
    consolidation and unequal normal stresses: the step stays on the surface within 1e-8 with the mean stress taking
    only the volumetric increment, then unloads inside it; OpenSees' form stays at 1.58);
    `PurposeStages.AStressBeyondJ2sStrengthIsNamedAndBalancedAgain` (a column under an elastic, then a plastic gravity
    balance, up to ||s|| / R = 1.495: the warning names 64 of 96 points, and the column settles by the closed form,
    the lost vertical stress over K, within 8e-11; with twice the strength no warning and no movement). Along the
    reference paths 39 steps start outside (OpenSees' own states), Femora's oedometric path among them (1.1547).
- Evidence: `test_j2cyclic_reference` (5 parameter sets x 10 paths with stage switches, viscous steps and discarded
  trials: OpenSees' form 80,088 values bit for bit; FemoraX's form OpenSees' bits wherever no fix acts), `test_j2cyclic`
  (the moduli, the strengths 2 su / sqrt(3) and q = 2 su, the bounding surface, monotonic shear against the closed form
  at second order for beta 0.5, the steady cyclic loop, objectivity). The kernels: `MaterialState.*` J2 columns, bit
  for bit in every layout.

### ManzariDafalias — alpha in an elastic sub-step, the sub-steps' void ratio, constants in kPa, per-material stages
- OpenSees: `SRC/material/nD/UWmaterials/ManzariDafalias.cpp`, `ManzariDafalias3D.cpp`, commit 955ceb0 (Dafalias and
  Manzari 2004). Port: `physics/materials/manzari_dafalias.hpp`, IntScheme 1 (modified Euler with error control and
  Stress_Correction) with TanType 0 (the elastic tangent); the other schemes and tangents are refused (unsupported).
- Difference, a fix (`ManzariDafaliasInput::unloadingAlpha`, 1 by default; 0 reproduces OpenSees for the tests): in a
  sub-step of ModifiedEuler whose plastic multiplier comes out negative, OpenSees moves alpha by the change of
  3 dev / tr(sigma), a stress ratio without the yield function's Presidual. Near p = 0 it has no bound: alpha jumps
  (1.1 to 19.5 in a measured case, later 677) and the stress leaves the yield surface for good (f / (p + Presidual)
  up to 630, q / p up to 13), and the next steps start from there. FemoraX moves alpha by dev / (p + Presidual), the
  yield function's ratio, which keeps a stress on the surface on it; where p >> Presidual the two differ by a step-size
  effect only.
- Shared problems, fixed in both forms: OpenSees' stage (`mElastFlag`) is static, so one `updateMaterialStage` switches
  every ManzariDafalias material of the program; FemoraX keeps each material's own. Elastic2Plastic runs once, at the
  switch (OpenSees runs it at every `updateMaterialStage 1`, which can raise Mc again); the raised Mc is per point
  (OpenSees' member belongs to one Gauss point's instance anyway). Values that OpenSees leaves from the previous trial
  in some branches (fabric in the elastic stage, alpha at p near 0) are the committed ones: OpenSees' values after one
  trial per commit.
- **The sub-steps' void ratio (a fix, decided with the user 2026-12-23; `substepVoidRatio`, 1 by default, 0
  OpenSees').** ModifiedEuler's sub-steps take the void ratio at NextStrain + T dStrain, one whole strain increment
  beyond the sub-step's start. FemoraX takes it at the strain each evaluation stands for: CurStrain + T dStrain for the
  first, CurStrain + (T + dT) dStrain for the second and for Stress_Correction. Evidence
  (`TheSubstepsTakeTheirOwnVoidRatio`): one update against its own equations (the committed moduli held) in 4,000
  updates, 24 steps of 1e-3 and 3e-3 on dense to loose sand: 7.1e-4 of the stress with OpenSees' (up to 8.6e-3), 9.1e-6
  with FemoraX's (up to 5.3e-4). What it does not change: the scheme holds the elastic moduli over each update (as
  OpenSees), an error of first order in the strain step that is as large or larger over a whole drained path. OpenSees'
  void ratio, wrong by one step, happens to cancel part of it on some paths (loose sand compressed to 4 %: 2 to 6
  times closer to the converged stress at 200 to 800 steps) and adds to it on others (medium sand near constant volume:
  2 to 30 times further); both forms converge at first order. Moduli that follow the stress would remove the error itself. Along the
  reference paths the stress changes by up to 3.1e-3 (0.16 on the walk to p near 0), and not where the volume is kept.
- **Constants in kPa (a fix, decided with the user 2026-12-23; `scaleStressConstants`, 1 by default, 0 OpenSees').**
  OpenSees writes TolF (1e-7), the guards of 1e-10 on stresses, the sub-step error's switch at a stress norm of 0.5 and
  the dilatancy limit at small p, 1 / (1 + exp(7.6349 - 7.2713 p)), as numbers in kPa, so a model in another unit is
  another material at low pressure: a loose sand in MPa differs from the same sand in kPa by 5.2e-2 of the largest
  stress on a random walk and by 0.22 on the reference path into liquefaction. FemoraX takes them in the model's own
  unit, 1 kPa = P_atm / 101.325, or the power of ten within 1.5 % of it (P_atm 100 and 101.3 kPa: exactly 1, 1e5 Pa:
  1000). So a kPa model keeps OpenSees' numbers (the 24 reference files in kPa bit for bit), and `TolF` in a model file
  is in kPa whatever the model's units. Evidence (`TheResponseDoesNotDependOnTheUnitOfStress`): in a unit of 1 / 1024 kPa
  the stresses are the kPa model's bits, so no such constant is left; in Pa, MPa and psi they agree within 3.2e-6
  (dense) and 3.0e-9 (loose), near the level at which a relative 1e-15 on the strains moves the kPa model (4.4e-7, 6.6e-9).
- Kept as OpenSees: the elastic moduli from the initial void ratio, held over each update; `getInitialTangent` is the
  stiffness of a new material at p = P_atm (OpenSees: its current mCe).
- Evidence: `test_manzari_dafalias_reference` (33 paths: drained and undrained triaxial and simple shear, cyclic, random
  walks, the stage switch, discarded trials; strided state): with the three fixes off OpenSees' 69,930 values bit for
  bit; with the alpha fix alone the 27 paths where no elastic sub-step occurs near p = 0 are OpenSees' bits, the other 6
  stay on the yield surface. `test_manzari_dafalias` (the critical state reached in drained and undrained shear, the moduli,
  objectivity, step-size convergence). The kernels: `MaterialState.*` MD columns, bit for bit in every layout and on the
  compacted path.
- Found by the H200 (2026-12-23), a property of the integration, both alpha rules, kept (decided with the user,
  2026-12-23): the result jumps at the rounding level. ModifiedEuler's error-controlled sub-steps, Stress_Correction's iterations and, above all, the
  alpha update of a sub-step whose plastic multiplier is negative (alpha moved by the change of the stress ratio, against
  about nothing for a multiplier slightly positive: a jump at a zero multiplier, which an increment tangent to the yield
  surface reaches) make a stress that is not a continuous function of the strain. On the test column's cyclic path
  (loose sand to p of 0.01-0.6 kPa, a reversal and a zero crossing of the shear) a relative 1e-15 on every displacement
  moves the column's force by up to 8e-2 of its largest value after three cycles on the host (stdBrick: 9.0e-3, 4.5e-2,
  8.0e-2 at the last three steps; OpenSees' rule 3.8e-3, 1.8e-2), and the H200, whose multiply-adds are fused, differs
  from the host by as much (7.3e-2, 3.8e-2). One point on the same kind of path: OpenSees' rule 9e-15, FemoraX's
  6e-3. Keeping alpha in those sub-steps (the formulation's elastic unloading) removes the jump at moderate shear and
  is worse at large shear (the next sub-steps then start inside the surface, which ModifiedEuler does not handle). So
  runs of MD on a CPU and on a GPU agree to rounding on paths that stay away from the jumps (a shear ramp and an
  unloading: within 1.8e-11 on the host's perturbation) and only statistically on cyclic paths into liquefaction. The
  kernel test keeps the cyclic path on the host (bits) and takes the ramp and unloading on devices
  (`device_shear` in `test_material_state.cpp`). Notes: `femorax_logs/nd_materials_20261223/md_sensitivity/`.
  In 10-node tetrahedra (2026-12-24) the same nudge moves the ramp and unloading too: 1e-12 at the switch to the material's
  own law (step 5), 7e-9 at step 7, 7e-5 at step 14, and more with a random part 3 to 30 times larger (5e-2 to 2e-1); with none, every
  element's column moves by 0.2 to 0.3 (all points of a level sit on the same jump). There a device is held to the host's
  values (1e-9) for as long as a nudged copy of the host reference stays within 1e-10 of it, at least through step 5
  (`Nudged`); the bricks for all 14 steps, as before.

### SSPbrick — Kstab applied matrix-free, damping summed term by term
- OpenSees: `SRC/element/UWelements/SSPbrick.cpp` with `SRC/element/Element.cpp`
  (`getRayleighDampingForces`), commit 955ceb0
- Difference: OpenSees forms the 24 x 24 stabilization `Kstab = Mben^T interior Mben` once
  and multiplies it by the displacements; FemoraX stores the hourglass vectors and the
  upper triangle of the 12 x 12 `interior` (element constants) and applies
  `Mben^T (interior (Mben v))`, so `Kstab` is exactly symmetric (OpenSees' product
  `KuT FeCFe^-1 FeCFhg` is symmetric to rounding only). The 3 x 3 and 9 x 9 inverses are
  an LU with partial pivoting (OpenSees: LAPACK). Damping forces are summed term by term,
  as for stdBrick: `(betaK + betaK0) Dt + betaKc Dc` through the point (OpenSees'
  `getInitialStiff` returns the tangent, so `betaK0` uses `Dt`, kept), `(betaK + betaK0 +
  betaKc) Kstab v`, and `alphaM` times the lumped mass. As for stdBrick, there is no
  `eleLoad` body-force path (`applyLoad`, `appliedB`; schema v0 has no `eleLoad`).
- Why: performance rule 3a (no full element matrix in one thread; the explicit path forms
  no matrices) and the matrix-free implicit operator.
- Effect on results: rounding only. Against OpenSees on 4 geometries x 2 materials x 4
  fields (with OpenSees' mass formula, entry below): mass within 2.0e-16, tangent and
  initial tangent within 9.0e-15 of the largest entry, force within 1.2e-14, damping
  within 3.2e-14; 49,007 of 81,408 values bit-identical.
- Test: `tests/unit/test_ssp_brick_reference.cpp` (gate: relative 1e-12, the element
  default); the system tests above.

### Uniform damping — FemoraX's fit and stiffness correction (decided 2026-11-11, `fit = "femorax"`)
- OpenSees: `SRC/damping/UniformDamping.cpp` (`Initialize`, `getStiffnessMultiplier`),
  commit 955ceb0
- Difference: OpenSees fits the filter weights so the damping term alone is flat within 5 %,
  and leaves the filters' extra stiffness in place. FemoraX's default fit
  (`uniform_damping_fit_femorax`) fits the weights so the damping ratio of the oscillation
  is the target within 5 %, with a stiffness correction `kcorr` (the filters' stiffening at
  the band's geometric mean) subtracted from the stiffness while the damping acts, on the
  change of the stress since the damping started to act (`UniformDamped`). `fit = "opensees"`
  keeps OpenSees' weights and no correction, and reproduces OpenSees to rounding.
- Why: with OpenSees' weights 5 % over 0.1-10 Hz gives 4.7 % at 0.1 Hz and 3.4 % at 10 Hz,
  and the response is 4-19 % stiffer (natural frequencies up by as much). With FemoraX's fit
  the damping is 4.8-5.1 % across the band, the frequency at the band's geometric mean is
  the specified one (x1.002 for 5 %, the damping's own (1 + (2 zeta)^2)^(1/4)), and x0.93 at
  f1 to x1.09 at f2 (FemoraX's fit, 5 %, 0.1-10 Hz). Gravity stresses are untouched. The
  stable explicit step is 0.890 of the undamped one (0.793 without the correction).
- Effect on results: a different damping and stiffness with the default fit, by design;
  none with `fit = "opensees"`.
- Also: OpenSees damps only some element types with Uniform damping and leaves the others,
  SSPbrick included, undamped with a "Damping is yet to be implemented" warning per element
  (a 1 x 1 x 10 SSPbrick column: 0.00 %). FemoraX damps SSPbrick through the same material
  wrapper as stdBrick, so a Uniform region means the same damping on both elements.
- Test: `UniformDamping.FemoraxFitGivesTheTargetAcrossTheBand`,
  `UniformDampedMaterial.TheCorrectionActsOnlyOnTheChangeSinceActivation`,
  `UniformDampedMaterial.ADampedStdBrickModeDecaysLikeTheSingleModeSpring`,
  `UniformDampingReference.SingleModeFreeVibrationMatchesOpenSees` (OpenSees' fit),
  `UniformDampedKernels.TheStableStepAccountsForTheStiffening`.

### Uniform damping — the static stiffness with FemoraX's fit (found and decided with the user, 2026-11-23)

A limitation of the default fit (`fit = "femorax"`), kept deliberately.

- **What happens.** The fit subtracts a constant share `kcorr` of the stiffness while the damping
  acts, so that the damped response has the specified stiffness in the middle of the band
  (`sqrt(f1 f2)`). The filters' stiffening it cancels exists only for vibration; for slow
  response there is nothing to cancel. So during a dynamic stage:
  1. response much slower than `f1` sees `(1 - kcorr)` of the stiffness (5 % over 0.1-10 Hz:
     kcorr 0.206, so about 80 %, and 25 % more slow displacement);
  2. the correction refers to the forces at the end of the static stages. Loads that stay
     (gravity) are handled exactly. A static load that is removed when the dynamic stage starts
     (push, then release) leaves the model swinging about `-kcorr / (1 - kcorr)` of the held
     shape (seen in a test setup: -0.26) instead of about zero.
- **Why it is kept.** It is inherent to frequency-independent damping: the static (relaxed)
  stiffness of such a material is below its stiffness in the band, whatever the implementation.
  A correction that fades below the band would be negatively damped there (about -5 % for the
  case above), so it was rejected. Without the correction (`fit = "opensees"`) the static
  stiffness is exact and the band is stiffer instead (frequencies +8 to +14 % on Femora's braced
  frame, with 80-87 % of the damping asked for; FemoraX's fit: 99-101 %, frequencies -2 to +4 %;
  docs/design.md, "Modes against OpenSees").
- **When it matters.** Not for gravity followed by shaking, FemoraX's normal use (peak responses
  are inside the band). It matters for: a static push followed by free vibration (snap-back);
  residual (permanent) displacements after yielding, whose elastic part sees the softer
  stiffness and may be overestimated; motion well below `f1`.
- **What to do then.** Start the band below the slowest response of interest, or run with
  `fit = "opensees"` for that study. A per-region reference frequency (0 = static exact) is a
  possible later option; not planned now.

### VTKHDF member forces — zeros where an element has no such response (schema 1.10, 2026-11-23)

- `force3D` / `localForce3D` of a solid element are zeros. OpenSees' VTKHDF recorder asks every
  element for its `force` response and copies the first 12 values of whatever comes back, so a
  brick gets the nodal forces of its first four nodes there, which is not a member force.
  `stress3D6` / `strain3D6` of a beam or a truss are zeros (as in OpenSees, which gets no
  response from them).
- With Uniform damping the recorded member forces are the member's own, without the damping
  force, as OpenSees' `force` and `localForce`; OpenSees' separate `dampingForce` responses are
  not ported. Evidence: the damped case of the validation matrix (2.0e-14 of OpenSees' recorder).

### Uniform damping on beams and braces — braces are damped; the tangent is consistent (2026-11-23)

- **TrussSection in a Uniform damping region is damped** (its section's axial force is filtered,
  as a beam's basic forces). OpenSees (955ceb0): TrussSection has no `setDamping`, so a brace in
  a `region -damp` runs undamped. Reason: the same Femora input should damp the structure it
  names; an undamped brace in a damped frame is an omission, as SSPbrick's. To reproduce
  OpenSees, leave the braces out of the region. Evidence: the closed-form filter step through
  the kernels (`BeamKernels.UniformDampingOnBeamsAndBraces`, 2.2e-16).
- **The damping is applied on the sections' resultants**, not on the element's basic forces:
  the same member, because the filter is linear with the same coefficients at every point
  (docs/design.md). Against OpenSees with its fit: force beams 2.9e-14, displacement beams
  2.9e-13 of the peak (`system.braced_frame_vs_stored_opensees`).
- **A consistent tangent with PDelta.** OpenSees' damped beams form the geometric stiffness from
  the undamped basic force; FemoraX from the damped one (the force actually applied). The
  converged results agree; OpenSees' Newton converges more slowly and its result moves with the
  test tolerance (2.4e-10 of the peak between 1e-12 and 1e-15; FemoraX 1.9e-15).
- **The initial stiffness** of a damped beam is its own (OpenSees multiplies it by the current
  stiffness multiplier); it enters betaKinit damping only.

### SSPbrick — exact lumped mass and body force (decided 2026-11-07, milestone 2)
- OpenSees: `SRC/element/UWelements/SSPbrick.cpp` (`getMass`, `getResistingForce`),
  commit 955ceb0
- Difference: OpenSees gives node i the mass `density * J[0] * (1 + (... + J[7] + J[8] +
  J[9])/3 + (...)/9 + (...)/27)` and the body force `b` times the same weight (`polyJac`).
  The bracket adds 1 to terms with units of volume, so it is exact only when `J[4..19]`
  vanish, i.e. for parallelepipeds. FemoraX weights node i by the integral of `N_i` over
  the element (2 x 2 x 2 Gauss on the trilinear map, exact; the same points as stdBrick's
  lumped mass): mass `rho * w_i`, body force `b * w_i`, so the totals are `rho V` and `b V`
  for every shape. OpenSees' formula stays as a test-only variant
  (`SSPbrick<Mat, SSPbrickMass::OpenSees>`).
- Why: OpenSees' mass and gravity load are wrong for distorted elements: the totals are
  off by 3.6e-4, 3.6e-3 and 1.7e-2 relative with nodes moved by up to 5%, 15% and 30% of
  the edge (0.46% and 2.1% in the OpenSees example at 13% and 26%), and the nodal split
  differs from the consistent-mass row sums by up to 20%. The stable step uses the same
  masses.
- Effect on results: rounding only for parallelepiped elements (every Femora grid):
  against OpenSees on the cube and soil-column geometries the production element's mass
  is within 6.6e-16, force within 5.4e-16, damping within 4.0e-15, tangent bit-identical.
  On distorted elements FemoraX's mass and gravity load are the exact ones, OpenSees' are
  not (above).
- Test: `SSPbrick.TotalMassAndBodyForceAreRhoVAndBVOnDistortedElements` (totals rho V and
  b V to 1e-13, nodal masses equal stdBrick's lumped mass), `SSPbrickReference.*` (every
  geometry through the OpenSees-formula variant; the production element on the
  parallelepipeds); the standalone OpenSees example
  `tests/reference/opensees_issues/6_sspbrick_distorted_mass.tcl`.

### Tetrahedra — a lumped mass, inside-out elements refused (2026-12-24)
- OpenSees: `SRC/element/tetrahedron/FourNodeTetrahedron.cpp`, `TenNodeTetrahedron.cpp`, commit 7c26b36
- Difference: (i) OpenSees' tetrahedra have a consistent mass only. FemoraX adds a lumped one, used in every explicit stage
  and in implicit ones when the model asks for it: rho V / 4 a node (4 nodes); Hinton, Rock and Zienkiewicz' (10 nodes:
  rho V / 36 at a corner, 4 rho V / 27 at an edge node). (ii) An element without positive volume at every integration point
  stops the run with its tag; OpenSees runs it with a negative mass and stiffness. (iii) VTKHDF files have the 10-node cell
  (VTK_QUADRATIC_TETRA, its last two nodes in VTK's order); OpenSees' recorder has no cell type for it. They have the
  stresses and strains of both elements; OpenSees' have zeros there (its tetrahedra do not answer `stress3D6` and `strain3D6`,
  only `stresses` and `strains`: its element recorder's stresses are FemoraX's within 9e-16). (iv) Not ported: the
  4-node element's `-doInitDisp`, element Damping objects (Uniform damping is FemoraX's own), `eleLoad`.
  (v) GPU builds keep the 10-node element's shape functions as the gradients of the corner coordinates and work the
  derivatives at the nodes out of them: the same values within 4e-15, not bit for bit (`Tet10Corners`); CPU builds keep
  OpenSees' arithmetic.
- Why: explicit stages need a diagonal mass; the 10-node element's row sums are negative at its corners.
- Kept as OpenSees': the consistent mass is integrated with the stiffness' points (one and four), so its split between nodes
  is approximate (docs/design.md, "Tetrahedra": the frequencies converge as with the exact mass).
- Effect on results: implicit stages with the consistent mass: none (force, tangents and mass bit for bit, damping within
  4.3e-15). Explicit stages: the lumped mass' model.
- Whole runs (2026-12-24, `system.tetrahedra`), Newmark with Newton to 1e-12, boxes of 72 elements. Elastic: within 2.5e-15
  (displacement) and 1.5e-13 (acceleration) of the peak. Soil that yields is held to 5e-9 and 5e-7 on hosts, ten times what
  OpenSees' own runs differ by when only its equation solver changes (UmfPack to BandGeneral), because the multi-yield
  materials decide a load reversal on rounding when an increment is about zero ("PressureDependMultiYield" above):

  | box | FemoraX against OpenSees | OpenSees against itself |
  |---|---|---|
  | 4 nodes, sand switched to its own law | 5.5e-10, 5.6e-8 | 4.8e-10, 5.5e-8 |
  | 10 nodes, clay from rest | 1.7e-10, 2.8e-8 | 4.1e-10, 3.8e-8 |
  | 10 nodes, sand switched to its own law (not in the test) | 8.8e-7, 3.3e-4 | 8.8e-7, 3.3e-4 |

  Where OpenSees' Newton iteration fails (clay coming to rest) FemoraX's fails at the same step.
- Test: `TetrahedraReference.MatchOpenSees`, `Tetrahedra.*`, `Tet10Corners.*`, `TetrahedraRun.*`, `system.tetrahedra`.

### Shells — rotary inertia, one option left out for a bug (2026-12-24)
- OpenSees: `SRC/element/shell/ASDShellQ4.cpp`, `ASDShellT3.cpp`, `SRC/material/section/ElasticMembranePlateSection.cpp`,
  commit 7c26b36 (FemoraX: FourNodeShell, ThreeNodeShell, ElasticShellSection)
- Difference: (i) OpenSees' shells have translational mass only. FemoraX's rotations have the section's rotary inertia,
  rho h^3 / 12 per area; in explicit stages at least the node's mass times a part of the element's area A: quads A / 8 about
  the shell's axes and A / 40 about its normal, triangles A / 12 and A / 2, as the diagonal in global axes. (ii) Not
  ported: `-corotational`, `-drillingStab`, `-drillingNL`, T3's `-reducedIntegration` and Q4's `-noeas`.
- Why: (i) an explicit stage needs mass on every DOF, and with the section's own inertia the thickness would set the step
  (0.20 L / c for a square with h = 0.2 L, against 0.91). (ii) `-noeas` is wrong in OpenSees: the drilling matrix at the
  element's centre takes the Jacobian of the last point of whichever element was computed before (ASDShellQ4.cpp, line
  1957, before the loop that calculates it): an element that shares no node with another changes its displacements by 19 %
  (`tests/reference/opensees_issues/13_asdshellq4_noeas_other_element.tcl`). The default (internal modes on) is right.
- Effect on results: none in statics (within 2.0e-15 on single elements). In dynamics the rotary inertia: a thin plate's
  first frequency 0.8 % lower at 12 x 12 quads with explicit stages' values (docs/design.md, "Shells").
- Test: `ShellsReference.MatchOpenSees`, `Shells.*`, `ShellKernels.*`.

### Layered shell section — the shear correction, the initial stiffness, the bars' mass (2026-12-24)
- OpenSees: `SRC/material/section/LayeredShellFiberSection.cpp`, `.h`, `SRC/material/nD/PlateRebarMaterial.cpp`, commit 7c26b36
  (FemoraX: `LayeredShellSection`)
- Difference: (i) FemoraX multiplies the transverse shear stiffness by 5/6; OpenSees' layered section has the factor in
  lines that are commented out. (ii) FemoraX's initial stiffness is the untouched section's; OpenSees' `getInitialTangent()`
  returns the current one. (iii) FemoraX's bars may have a density, and the section has rotary inertia.
- Why: (i) a section of equal elastic layers must be the elastic section (OpenSees' own `ElasticMembranePlateSection` and
  `PlateFiber` section have the factor): without it a shell is 20 % too stiff in transverse shear. (ii) damping by the
  initial stiffness would follow the current one. (iii) as every shell ("Shells" above).
- Effect on results: thick shells deflect more in shear, by up to 20 % of that part (thin walls: none to speak of). With
  `Params::shear = 1` the section is OpenSees', bit for bit.
- Test: `LayeredShellSection.*`.

### Shells with a layered section — the quad's internal modes, stiffnesses that stay behind (2026-12-25)
- OpenSees: `SRC/element/shell/ASDShellQ4.cpp`, `ASDShellT3.cpp`, commit 7c26b36 (FemoraX: `FourNodeShell`, `ThreeNodeShell`
  with a `LayeredShellSection`: `InelasticShellElement`)
- Difference: (i) FemoraX balances the quad's four internal modes in every evaluation, from the committed state. OpenSees moves
  them once per `update()` with the residual of the call before, but `getTangentStiff()` clears that residual
  (`AGQIbeginGaussLoop`), and Newton's method calls it between `getResistingForce()` and `update()`: the correction is lost and
  the modes stay out of balance. (ii) The triangle's transverse shear factor comes from the untouched section; OpenSees asks
  its section for the initial tangent, and the layered one returns the current (above). (iii) Damping by the committed
  stiffness (`betaKcomm`) uses the committed stiffness; OpenSees' shells do not call `Element::commitState()`, so theirs stays
  the one at the time the factors were set. (iv) The angle between the element's and the section's axes: OpenSees' arc
  cosine gives about 1e-8 where they coincide; FemoraX uses the cosine and sine themselves.
- Why: (i) the modes' equation is part of the element's equilibrium; without it the result depends on the solver's calls.
  FemoraX solves it with Newton's method, to 3e-10 (1e-9 until 2026-12-27). Where a crack opens on one side of a shell the equation can have several
  stable solutions; FemoraX goes downhill from the committed state's, OpenSees from its last call's, so the two can part there
  (the wall of `system.shell_walls`, 0.32 s). A load step that opens a crack at once can leave a shell unbalanced after 24
  passes: 9 of 120,000 evaluations with steps of 3e-5 in strain, none of 240,000 with steps of 3e-6 (docs/design.md, "Shells").
  Since the search starts from where the last step led (2026-12-27) none does on such paths, where the code before it left 8.
- Effect on results: (i) with bars that yield, up to 1.0e-5 of the largest force (the driver's second element, called in
  Newton's order, 6 iterations a step); with concrete that cracks and crushes up to 7.7e-2 (600 steps of growing cycles, a warped
  quad), and 1.5e-4 for triangles, whose only cause is the stress through the thickness ("PlasticDamageConcrete" below). With
  the calls in an order that keeps the residual, repeated 12 times (bars) or 200 times (concrete, whose stiffness is the secant
  one), OpenSees converges to FemoraX's values within 1.8e-15 and 6.3e-9.
- Tolerance: with bars, quads 1e-11 (force) and 1e-10 (tangent, resultants), the modes' balance of 3e-10; triangles 1e-13 and
  1e-12. With concrete, quads 3e-8 and triangles 3e-9.
- Test: `InelasticShells.*`.

### Uniform damping on shells — the quads' drilling stiffness is damped, the initial stiffness stays the initial one (2026-12-25)
- OpenSees: `SRC/element/shell/ASDShellQ4.cpp`, `ASDShellT3.cpp`, commit 7c26b36 (`-damp`; FemoraX: `ShellBase::add_damping`,
  `physics/damping/uniform_damped_shell.hpp`)
- Difference: (i) FemoraX filters a shell's internal nodal forces, OpenSees the eight resultants at its integration points. The
  filters are linear with the same coefficients at every point, so the two are the same element (triangles: within 1e-13), but
  for the drilling stiffness of the quads: its forces are nodal forces too, and FemoraX damps them; OpenSees adds them beside
  the resultants, undamped. (ii) The stiffness correction of FemoraX's fit ("Uniform damping — FemoraX's fit" above).
  (iii) Damping by the initial stiffness (`betaK0`) uses the section's own; OpenSees multiplies it by the filters' multiplier,
  as in its beams. (iv) Per-group ratios are refused.
- Why: (i) 18 values an element are filtered instead of 32 (triangles 12 instead of 24): less state to read and write in every
  step, and every deformation of the element is damped alike. (iii) the initial stiffness of the undamped element is what
  Rayleigh's coefficient names.
- Effect on results: (i) a wall-and-slab building, 5 % over 0.5-20 Hz in all its shells: 1.3e-5 (displacements), 1.6e-4
  (rotations) and 6.7e-5 (accelerations) of the peaks; with the triangles alone damped 4.3e-12.
- Tolerance: `system.damped_shells` allows 3e-4 for the case with the quads and 1e-10 for the triangles.
- Test: `DampedShells.*`, `DampedShellKernels.*`, `system.damped_shells`.

### PlasticDamageConcrete — the stress through a shell's thickness, laws that outlive their model (2026-12-25)
- OpenSees: `SRC/material/nD/ASDConcrete3DMaterial.cpp`, `SRC/material/nD/PlateFiberMaterial.cpp`, commit 7c26b36
- Difference: (i) in a shell FemoraX brings the stress through the thickness to zero in every evaluation: Newton's method with
  the stress's own derivative, until the next step is below 1e-9 of the largest effective stress's strain; what that step
  would do is added. OpenSees stops after 21 passes with the secant stiffness, wherever it is then; a cracked layer can need
  more than 1,000. The stiffness a layer reports (implicit stages, `betaK` damping) is OpenSees' secant one.
  (ii) OpenSees keeps the laws it fits to the elements' sizes under the material's tag for the whole process, and only the first
  laws a tag had: after `wipe`, a new material with that tag and other laws is fitted from the old ones. FemoraX fits a model's
  own laws.
  (iii) A recorder reads the stress that the step computed; its stiffness for `betaKcomm` is that of a step without
  further damage. (iv) The principal stresses down to rounding (OpenSees: 1e-8 in the model's stress units).
  (v) Not ported, and refused by the converter: `-implex`, `-crackPlanes`, `-eta`, `-tangent` (all off by default in OpenSees).
- Why: (i) a layer with stress left through its thickness is no plate, and what is left depends on the solver's calls. (ii) a
  model's result must not depend on the model before it in the same process.
- Effect on results: (i) OpenSees' layered wall called once a step is off by 1.5 to 2 % of the largest resultant in bending and 4
  to 8 % on a random walk of the deformations; called 300 times a step it converges to FemoraX's values within 1.0e-9.
- Tolerance: stresses 1e-9 of the strength where shears turn the principal directions (OpenSees' (iv)), 1e-12 otherwise; the
  section 5e-9 (resultants) and 2e-8 (stiffness).
- Test: `PlasticDamageConcrete.*`, `LayeredShellSection.MatchesOpenSeesAlongDeformationPaths`, `InelasticShells.*`.

### PlasticSteel — one unknown, no units, no stale hardening, the derivative as tangent (2026-12-27)
- OpenSees: `SRC/material/nD/J2PlateFibre.cpp`, commit 7c26b36
- Difference: (i) the return to the yield surface solves one equation for the plastic multiplier (Simo & Taylor 1986); OpenSees
  solves six for the stresses and it. (ii) Tolerances relative to the yield stress; OpenSees' are 1e-14 and 2e-14 in the model's
  stress units, which stresses in kPa or Pa cannot meet, so it always makes all 25 passes. (iii) Every evaluation starts from the
  committed state. OpenSees keeps the hardening variable `alphan1` of an earlier trial that yielded when a later trial of the
  same step is elastic (`getStress` resets the plastic strains only), and commits it. (iv) The tangent is the stress's derivative.
  OpenSees' lacks a factor `1 - (2/3) Hiso dg` in one term, which matters only when both hardenings are there. (v) Not ported:
  the other yield stress in compression (`sigmaYn`).
- Why: (i) speed. (iii) a result must not depend on the path of the iterations: isotropic hardening from motions that never
  happened. (iv) Newton's method.
- Effect on results: (iii) ASDShellQ4 with yielding steel layers, whose internal modes make several trials a step: the force off by
  up to 2.7e-3 of the largest over 60 steps, the moments at the points by 6.5e-2; with OpenSees' trials started from the
  committed state (the driver's `Steel`) the two agree within 3.2e-14 when FemoraX's modes are balanced to 1e-13, 2.1e-11 as they
  are (3e-10). (iv) up to 3e-4 of a tangent entry; FemoraX's equals a derivative taken with 60 digits in all 15 of its own.
- Test: `PlasticSteel.*`, `LayeredShellSection.MatchesOpenSeesAlongDeformationPaths`,
  `InelasticShells.FollowOpenSeesThroughYieldingSteelPlates`.

### Cable (Cable3d) — the tension in the element, the stiffness of the unstressed cable (2026-12-27)
- OpenSees: `SRC/element/truss/CorotTruss.cpp`, `SRC/material/uniaxial/InitStressMaterial.cpp`, commit 7c26b36
- Difference: (i) the tension at the model's own geometry and "tension only" belong to the element; OpenSees takes them from an
  elastic uniaxial material without a compression modulus, wrapped in `InitStressMaterial`. (ii) `EA` is the stiffness of the
  cable without tension, whose length is then `Lo / (1 + T0 / EA)`; OpenSees refers the strain to the stressed length `Lo`, so
  FemoraX's cable is its corotTruss with the stiffness `EA + T0`. (iii) The elongation is formed from the displacements,
  OpenSees' from the difference of two lengths. (iv) No mass across the nodes' rotations, as OpenSees.
- Why: (ii) a bridge's drawings give the area and the modulus of the wire, and the tension follows from the dead load. (iii) a
  cable of 65 m stretched by micrometres keeps its digits.
- Effect on results: (ii) `T0 / EA` of the stiffness, 0.27 % for a bridge's main cable at its dead load. (iii) rounding: the force
  within 6.9e-14 of the largest, the tangent within 8.7e-16 (240 states of three bars: small motions, turns beyond a right angle,
  stretches, slack).
- A cable that goes slack and tight again in explicit steps: up to about `(omega dt)^2 / 8` of the motion's energy, gained or lost,
  each time. A weight thrown on an undamped cable keeps its energy within 0.6 % over 100,000 steps at a twentieth of the cable's
  own stable step, within 9 % over 50,000 at a tenth, and gains without end at a third.
- Test: `Cable3d.*`.

### Link (Link3d) — end forces in equilibrium for any axes (2026-12-27)
- OpenSees: `SRC/element/twoNodeLink/TwoNodeLink.cpp`, `SRC/element/zeroLength/ZeroLength.cpp`, commit 7c26b36
- Difference: (i) the springs sit at one point between the nodes, `position` of the way from node i to node j, and each node moves
  it as a rigid arm. OpenSees has a distance for each transverse direction (`-shearDist`), measured along the local x axis, and no
  arms across it. (ii) No P-Delta moments (`-pDelta`), no Rayleigh damping (`-doRayleigh`) and no mass (`-mass`) in the link.
- Why: (i) OpenSees' end moments balance the end forces only when the local x axis lies along the nodes. (ii) left out until a
  model needs them; masses are the nodes'.
- Effect on results: none where OpenSees' form is right (the local x axis along the nodes, or nodes at one place): forces within
  1.9e-15, tangents within 1.4e-15 through 120 steps with springs that slip and yield.
- Test: `Link3d.*`.

### stdBrick — features not ported
- OpenSees: `SRC/element/brick/Brick.cpp`, commit 955ceb0
- Difference: no `eleLoad` body-force path (`applyLoad`, `appliedB`: schema v0 has no
  `eleLoad`; the constant body force `b` is applied every step, as OpenSees does without
  one), and no element `Damping` objects (`-damp`, `theDamping`).
- Why: Femora's milestone-1 models use neither. Schema v0 has no field for either, so
  strict reading rejects any file that tries to carry them.
- Effect on results: none for supported models.
- Test: none specific (strict reading, `tests/io`, covers unknown items in general).

### Constraint handling — refuse what OpenSees' Transformation handler silently gets wrong
- OpenSees: `SRC/analysis/handler/TransformationConstraintHandler.cpp`,
  `SRC/analysis/dof_grp/TransformationDOF_Group.cpp`, commit 955ceb0
- Difference: FemoraX numbers DOFs from the constraints as written (union-find; a group
  with a fixed DOF is fixed). It also emulates the handler (first MP per constrained node,
  `addSP_Constraint` position arithmetic, `doneID` in ascending tag order). Where the two
  agree, the model runs, including chains in ascending tag order over all DOFs and fixed
  DOFs inside a fixed group (laminar bounds that include a fixed base). Where they
  disagree, OpenSees is wrong, and FemoraX refuses the model with a message that says what
  is wrong and how to fix it:
  1. a node constrained by more than one `equalDOF` command (OpenSees applies only the
     first; command boundaries come from schema 0.2's `command` field, or from distinct
     node pairs without it);
  2. a chain whose intermediate node has a larger tag (OpenSees fixes the tied node);
  3. a partial chain (OpenSees connects DOFs crosswise);
  4. a fix on a tied DOF whose retained DOF is free (OpenSees loses the fix).
- Why: the four patterns are OpenSees bugs: its results contradict the constraints, without
  a warning. FemoraX does not copy a wrong answer (rule 1) and does not silently give a
  different one either; it asks for a model both programs read the same way. Femora's
  laminar boundary (a star at each elevation, base excluded) never produces them.
- Evidence: `tests/reference/opensees_issues/` holds a standalone OpenSees script per
  pattern with hand-computed correct displacements; all four reproduce at commit 955ceb0
  (for example, issue 2 leaves a loaded, free node at zero displacement), and the control
  script shows the related correct patterns. Prepared for reporting to the OpenSees
  developers.
- Effect on results: none for accepted models: FemoraX's DOF classes equal OpenSees' on all
  accepted cases, also after renumbering.
- Test: `tests/unit/test_dof_numbering.cpp` against the `dof_numbering` driver on 11 cases
  (1x1, 2x2, 3x2 soil columns with corner, edge and face nodes; chains; a fixed base in the
  laminar bounds; the refused patterns, each checked for its specific message). The
  emulation reproduces OpenSees in all 9 cases it applies to, including the 3 where
  OpenSees is wrong.

### ASDEmbeddedNodeElement — an exact tie to the host brick instead of a penalty (decided with the user, 2026-11-20)
- OpenSees: `SRC/element/HUelements/ASDEmbeddedNodeElement.cpp`, commit 955ceb0: the embedded
  node is tied to a tetrahedron (or triangle) by a penalty stiffness `K` (`-K`, `-KP`), its
  rotations (`-rot`) to the tetrahedron's rotation; Femora splits brick meshes into tetrahedra for
  it.
- Difference: FemoraX eliminates the tie (u = T q, docs/design.md "Exact constraints u = T q"):
  the node's translations are its host brick's shape functions at the node (natural coordinates
  by Newton), with `-rot` its rotations are half the curl of the brick's displacement at the node;
  `-K` and `-KP` are ignored. Explicit stages lump the constrained masses onto the host's
  equations with the dominant lumping `m |w_i| sum_j |w_j|` (the row sum for the translations:
  exact total mass and centre of mass; for the rotation tie it keeps the rotary inertia, which a
  row sum would drop, and the ground motion does not act on it); implicit stages use the exact
  T^T M T.
- Why: a penalty adds a stiffness that cuts the explicit step (or ruins the conditioning of CG)
  and leaves an error of order 1 / K; the exact tie has neither, and the brick host needs no
  tetrahedra. The dominant lumping is never below the exact mass (Cauchy-Schwarz), so the
  element stable step stays an upper bound.
- Effect on results: against OpenSees, the penalty's error, which falls as 1 / K: a pile embedded
  with -rot in a soil column differs by 1.65e-3, 1.68e-5, 1.69e-7 of the peak at K = 1e8, 1e10,
  1e12 (OpenSees' default is 1e18 times the cube root of the tetrahedron's volume, where its
  solve's rounding grows instead); explicit against implicit, the lumping of the rotary inertia
  (5.9e-4 of the peak for a pile in a soil column).
- Test: `BeamKernels.EmbeddedPileRunsAsTheEqualDofPile`, `BeamKernels.EmbeddedRotationTieLumpsADominantMass`,
  `LinearConstraints.EmbeddedNodeInABrickReproducesLinearFields`,
  `DrmFreeField.AnEmbeddedNodeInsideTheBoxFollowsItsHost`, `system.constraints_vs_stored_opensees`.

### Embedded piles — a measured spring instead of a penalty tie (plan approved with the user, 2026-11-26; in memory only until schema 1.12)
- OpenSees: `EmbeddedBeamInterfaceP` / `EmbeddedBeamInterfaceL` (commit 955ceb0), Femora's
  `EmbeddedBeamSolidInterface` for OpenSees: the beam's points tied to the solid elements around them
  by a penalty (`penalty_param`, 1e12 by default) over surface points of the pile; the pile then grabs
  the nodes of the bricks it stands in, and the soil reacts as if the pile were as wide as the bricks.
- Difference: FemoraX joins each pile node to the soil's mean motion around it (a virtual node: a
  weighted sum of the bricks' DOFs, exact) through a spring table measured before the run: the soil's
  flexibility on the pile from a fine mesh of the pile's patch minus the same through the patch's own
  coarse bricks, banded along the pile; in PressureIndependMultiYield clay a slider per node and
  lateral axis, fitted to a softening curve measured with the soil law on slices, softened by the
  neighbouring piles of the same interface (docs/design.md, "Embedded piles").
- Why: on a coarse soil mesh a tied pile is 2 to 8 times too stiff in the head and its moments under
  shaking 2 to 6 times too large (the Python study and the C++ tests: the rigid tie gives 0.32 to
  0.52 of the refined model's head displacement, rotation and settlement); the measured spring is
  right on the coarse mesh, needs no penalty (no step cost from a stiff tie) and no mesh fitted to the
  pile.
- Effect on results: no OpenSees comparison is meaningful (the two interfaces model different
  things); against fine FemoraX models: elastic, the pile's head within 1.5 % (displacement), 1.2 %
  (rotation) and 2.8 % (settlement) of a pile of solid elements; a table from one ring of bricks within
  2 % of the whole model's; yielding clay, the head within 1 % up to half the load and 5 to 11 % stiff at
  the largest loads (the slices' limit load is about 14 % high, docs/design.md, step 5); with a node
  spacing of at most a quarter of the pile's active length, within 3.5 % (head) and 4 % (moment).
  Limits: straight piles only, bonded (no gap or slip), clay without friction for the sliders,
  PressureDependMultiYield around a pile refused.
- Test: `PileTable.*`, `PileSlice.*`, `PileSpring.*`, `PileSetup.*`, `PileRun.*`, and the
  measurements `PileTable.DISABLED_ASolidPileJudgesTheTieRules`, `PileTable.DISABLED_TheNodeSpacingStudy`,
  `PileYield.DISABLED_*`.

### Force-based beams with yielding sections — each update iterates from the committed state (2026-11-22)
- OpenSees: `SRC/element/forceBeamColumn/ForceBeamColumn3d.cpp`, commit 955ceb0: `update()` is
  incremental from the element's last *trial* state (the basic forces, the section deformations
  and flexibilities of the previous Newton iterate: a warm start).
- Difference: FemoraX's `ForceBeam3d` iterates from the committed state with the whole increment of
  the step, at every evaluation (docs/design.md, "Beams: the force-based beam"), with OpenSees'
  three schemes and its convergence test (`|dW| < tol`).
- Why: an element's trial state must be a function of its committed state and the trial
  displacements only, so that every kernel variant, repeated evaluations, substeps and retries give
  the same bits; a warm start makes the result depend on the path of Newton iterates.
- Effect on results: none for elastic sections (rounding). With yielding fibers both programs stop
  their element iteration somewhere inside the tolerance, at different points, so the results
  differ by about the square root of the tolerance (the test is on an energy), and softening
  concrete amplifies the difference once a section passes its peak. Measured on an RC pier of two
  force beams and a two-storey RC / steel frame, both driven to 2-3 % drift (peak displacement
  differences): `-iter 10 1e-12` (Femora's default) 3.6e-9 before the cover crushes and up to
  8.0e-5 after on the pier (1.0e-3 in the vertical displacement), 1.3e-8 on the frame;
  `-iter 30 1e-16`: 6.3e-11 and 1.8e-11; `-iter 30 1e-20`: 1.9e-13 and 1.7e-13. So the two programs
  converge to the same solution as the tolerance tightens, and neither is the more accurate at a
  given tolerance. When both start from a committed state (one update per step) they agree within
  5.8e-15 (`FiberBeam3d.ForceBeamMatchesOpenSeesThroughYieldingCycles`). Displacement-based beams
  have no element iteration: the same RC column agrees within 6.6e-15.
- A stronger case (2026-11-22): a 2 m squat RC pier of two force beams whose section is an
  Aggregator (the RC fiber section with a yielding Steel01 shear spring), `-iter 30 1e-16`. The two
  programs agree within 3.2e-11 of the peak for 473 steps; at step 474 the concrete starts to
  soften and they part, by 1.7e-3 of the peak at the end. Which side moves: OpenSees run again with
  only its Newton test changed (NormDispIncr 1e-9 instead of 1e-12) differs from its own first run
  by 7.6e-10 before that step and by 2.7e-4 after; with only the element tolerance changed
  (1e-14) by 2.1e-14. FemoraX with the same change of the Newton test differs from itself by
  8.5e-10 over the whole run. So once a section softens, OpenSees' answer depends on its path of
  Newton iterates (the warm start), and FemoraX's does not. The same pier on an elastic base
  section (the shear spring yields, nothing softens) agrees within 3.9e-15.
- Test: `system.fiber_beams_vs_stored_opensees` (the force-beam cases at `-iter 30 1e-16`, tolerance
  1e-9 on CPUs; the Aggregator pier on the fiber section over its first 470 steps, and within 1e-2
  after).

### HardeningMaterial — every update starts from the committed state (2026-11-22)
- OpenSees: `SRC/material/uniaxial/HardeningMaterial.cpp`, commit 955ceb0. `setTrialStrain`
  writes the trial plastic strain and hardening variable only in a plastic step; an elastic step
  leaves them as the previous `setTrialStrain` left them. `revertToLastCommit` does nothing, and the
  "no change" test compares the strain with the last *trial* strain. `commitState` then commits
  whatever the trial variables hold.
- Difference: FemoraX's `Hardening` computes the trial state from the committed state at every
  update (the trial plastic strain and hardening variable start from the committed ones; the "no
  change" test compares with the committed strain).
- Why: OpenSees is wrong here. When a Newton iterate (or a discarded trial) of a step is plastic and
  the step's last iterate is elastic, OpenSees commits the plastic strain of the earlier iterate with
  the stress of the elastic one: a state that is on no stress-strain path, and that depends on the
  path of the iterations.
- Effect on results: with one trial per commit, none (bit for bit: 5,280 stresses and tangents along
  18 strain paths, kinematic, isotropic and mixed hardening). With the reference driver's discarded
  trials (every 7th step first tries the strain `-2.5 eps + eps_y` and reverts) OpenSees' own
  committed stresses change in 1,928 of the 5,280 steps, by up to 7.6 times the peak stress of the
  path, while FemoraX gives the same values as without the discarded trials. In a converged implicit
  analysis the effect is smaller (the iterates are close to each other), but it is there whenever an
  iterate overshoots into yielding.
  In a run: a steel box column of Hardening fibers under a base burst (Newmark with Newton) agrees
  with OpenSees within 1.8e-15 for 575 steps; from the step where an iterate of OpenSees yields and
  its last iterate does not, the two differ by 7.5e-5 of the peak displacement
  (`system.fiber_beams_vs_stored_opensees`, `hardening_disp`).
- Test: `UniaxialReference.HardeningIsOpenSeesWithOneTrialPerCommitAndIgnoresDiscardedTrials`
  (data: `tests/reference/data/uniaxial/HardeningSingle_*`, one trial per commit, and `Hardening_*`,
  with discarded trials).

### EmbeddedBeamInterfaceP — a point whose search does not converge is not in the brick (2026-11-28)
- OpenSees: `SRC/element/UWelements/Tcl_generateInterfacePoints.cpp` (`invIsoMapping` and the point loop of
  `TclCommand_GenerateInterfacePoints`), `SRC/element/UWelements/EmbeddedBeamInterfaceP.cpp`
  (`updateShapeFuncs`), commit 955ceb0: the point search sets `inBounds = true` before its Newton iteration
  and leaves it so when the iteration does not converge in 20 steps; the generator does not look at the
  return value, so the point is taken as inside the brick it was testing, with natural coordinates outside
  [-1, 1]. `updateShapeFuncs` then prints "Error in shape function." and returns without computing, and the
  element uses the shape functions of the previous point for this one (the return value is ignored too).
- Difference: FemoraX takes a search that does not converge as "not in this brick" and goes on to the next
  brick of the list; every search that converges is OpenSees' own (the same Newton, the same 1e-10 tolerance
  and bounds).
- Why: OpenSees is wrong here: the point is tied to a brick that does not hold it, through the shape
  functions of another point. It happens when the bricks are not parallelepipeds (a parallelepiped's map is
  affine, and Newton converges in one step): the generator tries every listed brick in turn, and for a brick
  far from the point the trilinear map's Newton iteration need not converge.
- Effect on results: none for bricks that are parallelepipeds and for every point whose searches all
  converge. Measured with OpenSees' search reproduced in numpy
  (`/work/08189/amnp95/femorax_logs/ebip_reading_20261128/point_search.py`; a straight pile 3.6 m long in a
  3 x 3 x 4 grid of 1 m bricks whose interior nodes are moved at random by up to d): d = 2 cm, no point;
  5 cm, 25 of 400 points in a brick that does not hold them; 8 cm, 140; 15 cm, 220. OpenSees' own run of the
  15 cm case prints the error for the same 220 points. The size of the effect on a pile's response is not
  measured.
- Test: `EmbeddedBeamInterface.TheTangentAndForceAreOpenSees` (the 2 cm case, where OpenSees is right: the
  tangent within 7.1e-17 of OpenSees'); the deviation itself is visible in `ebip_inv_iso_mapping`'s return value.

### EmbeddedBeamInterfaceP — a beam DOF that another tie defines keeps that tie; its own tie condition is dropped (2026-11-28; any tie since 2026-11-30)
- OpenSees: `SRC/element/UWelements/EmbeddedBeamInterfaceP.cpp`, commit 955ceb0: the tie is a penalty on every
  condition (6 per beam node), whatever else holds the node: a fixed beam DOF (a pile tip on a fixed base) stays fixed
  and its conditions still pull the soil around it towards it; a beam node also tied to a cap by an
  `ASDEmbeddedNodeElement` (a pile head cast into a concrete block, Femora's pile foundations) carries both penalties,
  and neither holds exactly.
- Difference: FemoraX applies the tie exactly (the beam's DOFs slaved to the soil), and a DOF can follow one rule only.
  A beam DOF that another tie of the model defines keeps that tie: a fix (held at zero), an equalDOF, an embedded node
  (translations, and rotations with `-rot`), a rigid link or diaphragm slave, another interface's row. The condition of
  the same node and DOF is dropped, and the other beam DOFs are solved from the remaining conditions with the held
  DOFs' motion as known: `B(E, E)^T u_E = A(:, E)^T u_soil - B(H, E)^T u_H` (`embedded_beam_interface_rows` with
  `held`; the rows then carry terms on the held DOFs, which the DOF numbering resolves through the other tie). The
  setup's report counts the held DOFs.
- Why: the exact form needs as many conditions as slaved DOFs, and a DOF cannot be slaved twice. Pairing each held
  DOF with its own condition is the natural choice: at a fixed base the soil there is fixed too, so that condition
  holds anyway; at a pile head in a cap the head moves with the cap, and the soil along the element below it still
  acts through the next node's conditions (an element's points enter the conditions of both its nodes).
- Effect on results: none where the soil at the fixed beam node is fixed too; at a pile head in a cap not measured
  against OpenSees (OpenSees' two penalties there do not converge to one answer as they grow: the node is
  over-constrained).
- Tests: `PileFemora.DISABLED_OpenSeesInterfaceOnTheModel` (Femora's laterally loaded pile: three tip DOFs held);
  `PileRunOpenSeesInterface.AHeadHeldByACapKeepsItsTie` (a pile head tied with its rotations into a cap brick: no
  row for the head, the head's DOFs in every other row; a rigid motion of soil and cap moves the pile within 5.2e-13;
  an explicit run settles at the static push's answer within 3.9e-11, Newmark to rest at it within 3e-6).

### EmbeddedBeamInterfaceP — each pile of a command is tied on its own, with its own local axes (2026-11-30)
- OpenSees: `SRC/element/UWelements/EmbeddedBeamInterfaceP.cpp` (setDomain) and `Tcl_generateInterfacePoints.cpp`,
  commit 955ceb0: one command makes one element for all its piles, and the element takes the local axes of its first
  point's beam element for every point (`mQa`).
- Difference: FemoraX sets up each connected chain of an interface's beam elements (each pile) on its own, with the
  local axes of that pile's first point's beam element.
- Why: the tie couples only the beam DOFs of one chain, so the piles' ties are independent; solved together, the exact
  form's rows became dense across all the piles of an interface (100 piles: a dense system of 12,600 beam DOFs, 10 GB and
  no end after 10 minutes; tied pile by pile, 1.3 s). With one axis system for all, a pile whose axes differ from the
  first one's (an inclined pile beside vertical ones) would have its surface points' tractions in the wrong frame.
- Effect on results: none for piles parallel to the first one with the same transformation (the usual case: the same
  axes); for piles of other directions FemoraX uses each pile's own frame, where OpenSees' tractions are rotated.
- Test: `PileRunOpenSeesInterface.EachPileOfAnInterfaceIsTiedOnItsOwn` (two piles in one interface get, bit for bit,
  the rows each gets alone); the stored OpenSees tangents (`EmbeddedBeamInterface.*`, two piles in one command)
  compare the generator itself, which is unchanged.


### elasticBeamColumn — written by Femora's export as a displacement-based beam (decided with the user, 2026-12-02)
- OpenSees: `SRC/element/elasticBeamColumn/ElasticBeam3d.cpp`, commit 955ceb0: an element of closed-form stiffness;
  its lumped mass `rho L / 2` on the translations only.
- Difference: FemoraX has no elastic beam-column element (decided earlier: an elastic section in a displacement- or
  force-based beam). Femora's direct export writes `element elasticBeamColumn tag i j secTag transfTag [-mass m]
  [-cMass]` as a `dispBeamColumn` with two Gauss points, the same Elastic section and transformation, `mass_per_length`
  m and the consistent-mass flag. Another section, or a 2D element, is refused by the export.
- Why: for a prismatic member the displacement beam's cubic deflection is exact under end forces and two points
  integrate its stiffness exactly, so the stiffness is the elastic beam-column's; one element less to port and verify.
- Effect on results: the same stiffness (Femora's elastic cantilever tutorial: the tip deflection equals OpenSees'
  explicit-form `elasticBeamColumn` to every digit printed, 8.000000002e-4 = P L^3 / (3 E I)); the mass gains the
  rotary inertia of `mass_per_length / A` (the DispBeamColumn3d entry above). Found on the way: OpenSees 955ceb0's
  section form of the command (the form Femora writes) gives a non-finite stiffness, because that constructor leaves
  `Avy` and `Avz` uninitialized (the explicit-property constructors set them), so Femora's tutorial fails in OpenSees
  ("BandGenLinLapackSolver::solve() - non-finite value in matrix A"); to report to OpenSees.
- Test: Femora's `test_elastic_beam_columns_are_written_as_displacement_beams` (the export);
  `system.femora_direct_export` (the tutorial exported directly and run: the tip deflection against the closed form).

### PML3DVISCOUS — the Box mesh type classifies each element by its own centre (2026-12-19; schema 1.20)
- OpenSees: `SRC/element/PML/PML3DVISCOUS.cpp` (`OPS_PML3DVISCOUS`), commit 955ceb0: the element's centre, which the
  Box mesh type compares with the box to decide which faces, edges or corner the element belongs to (and so its
  reference point and normal), is computed in a block that is commented out (`/* ... */`, lines 309-327), so every
  element is classified with the centre (0, 0, 0).
- Difference: FemoraX classifies each element by the mean of its nodes' coordinates, as the code intends.
- Why: with the centre at the origin the classification has nothing to do with the element. For the boxes Femora writes
  (the regular domain centred at x = y = 0 with its top at z = 0, so the origin is the centre of its top face) every
  element gets the type of the box's interior: a normal of zero, no stretching anywhere. OpenSees' layer is then an
  elastic layer of the hybrid formulation, with only its Rayleigh damping (Femora's 5-10 %) and its fixed outer faces
  to absorb.
- Effect on results: in OpenSees, `Box` gives exactly the run of the same layer without stretching (`-alphabeta 0 0`),
  bit for bit, and 0.52 of the peak away from its own `General` run of the same layer (the 4 x 4 x 3 m box of
  `system.pml_vs_stored_opensees`); FemoraX's `Box` run equals its `General` run bit for bit (the 8 x 8 x 8 m box with a
  layer of 3 elements). To compare FemoraX with OpenSees on a Femora model, write the OpenSees model with `General`
  (one reference point and normal per element; Femora's OpenSees export does) or fix OpenSees (to report upstream: the
  centre belongs in `setDomain`, as the comment there says; `tests/reference/opensees_issues/`, issue 8, with a
  standalone script and the patch, and issues 9-12 for the errors below).
- Test: `system.pml_vs_stored_opensees` (OpenSees' stored `Box` run against FemoraX's run without stretching: 3.3e-8 of
  the peak; OpenSees' `Box` against its `General` run: 0.52); `Pml3d.BoxFrameFollowsTheElementsCentre`.

### PML3DVISCOUS — ubarbar, the second time integral, is integrated and committed (2026-12-19; schema 1.20)
- OpenSees: `SRC/element/PML/PML3DVISCOUS.cpp` (`update`, `commitState`), commit 955ceb0: the extended Newmark update of
  the second time integral is `ubarbar = ubarbart + ... + atpdt * c5` with `int c5 = dt * dt * dt * dt * keisi`
  (line 914): the integer truncates dt^4 keisi to 0 for every practical step; and `commitState` copies `ubar` into
  `ubart` but never `ubarbar` into `ubarbart`, so every step adds its increment to the value of the start of the
  analysis (`revertToLastCommit` does copy it back).
- Difference: FemoraX keeps `c5` a double and commits ubarbar with ubar.
- Why: both are coding errors; ubarbar is the time integral of ubar, and the element's last matrix (H = alphaM M_d)
  acts on it.
- Effect on results: none without mass-proportional damping in the layer (H = 0): FemoraX and OpenSees agree within
  1.1e-8 of the peak there (the quadrature constants, below). With Femora's frequency Rayleigh damping (10 %, alphaM
  0.249) 1.1e-5 of the peak over 100 steps (the 4 x 4 x 3 m box) and 5.8e-6 over 200 steps (an 8 x 8 x 8 m box):
  small, because H is the smallest term of the layer; it grows with alphaM and with time.
- Test: `system.pml_vs_stored_opensees` (`general_a0`: 1.1e-8; `general`: 1.1e-5).

### PML3DVISCOUS — exact Gauss points, and 64 of them when m >= 3 (2026-12-19; schema 1.20)
- OpenSees: `SRC/element/PML/pml_3d.f`, commit 955ceb0: the 27-point rule's points and weights are single-precision
  literals with truncated weights (`abq_UEL_3D_integrationpoints`); for m >= 3 the code calls the rule with
  `n_points = 27` (line 109) and only then sets `n_points = 64` (line 140), so it loops over 64 points of which the
  last 37 were never written (zero coordinates and weights in the build checked): it integrates with the 27-point rule.
- Difference: FemoraX uses the exact Gauss-Legendre constants, 27 points for m < 3 and 64 for m >= 3, as the code
  intends. `Pml3d::Params::quadrature = 1` (tests only) reproduces OpenSees' rule.
- Why: the single-precision constants put a relative error of about 1e-7 into every matrix; with m >= 3 the stretch
  profile is a polynomial of degree m + 1 the 27 points do not integrate exactly.
- Effect on results: about 1e-7 of each matrix entry for m < 3 (responses within about 1e-8: the test above); for m = 3,
  a few times 1e-3 of the matrices. Femora writes m = 2.
- Test: `Pml3d.MatricesAreOpenSees` (OpenSees' rule: every matrix within 1e-13 of OpenSees' own, six elements, m = 2
  and 3), `Pml3d.ExactQuadratureIsCloseToOpenSees`.

### PML3DVISCOUS — explicit stages with FemoraX's own scheme (2026-12-19; schema 1.20)
- OpenSees: `SRC/element/PML/PML3DVISCOUS.cpp`, commit 955ceb0: the element integrates its own time integrals with the
  extended Newmark parameters and the integrator's trial acceleration; the forms with a mass-like M and the integrals
  were written for Newmark.
- Difference: in an ExplicitDifference stage FemoraX advances the layer with its own staggered scheme (docs/design.md,
  "PML"): the displacements at the steps, their velocity and the stress integrals at the half steps, the stress rate at
  the steps, every mass-like matrix of the layer (M_x and N_x) lumped by row sums and each node's six stress rows solved
  together. CentralDifference with PML elements is refused.
- Why: no linear solve and the explicit stable step of the soil (the layer's attenuation enters only through the
  trapezoidal velocity terms, so it never limits the step); the regular domain is unchanged (ExplicitDifference's
  leapfrog). Lumping only M_a and N_a (the matrices the scheme inverts) and keeping the others consistent gave the
  layer growing modes (e-fold in about 15 ms in a 3-layer box at any step size), so all are lumped.
- Effect on results: in an 8 x 8 x 8 m box with a layer of 3 elements under a 10 Hz Ricker force the explicit layer is
  as close to a box 19 times wider (no reflection) as the implicit, consistent one: 0.061 / 0.103 / 0.015 of each
  response's peak in the three thirds of 0.4 s against 0.044 / 0.117 / 0.017 (the implicit run's soil lumped as the
  explicit run's; the same box without a layer: 0.39 / 1.12 / 0.92). At 25 Hz, where the 1 m elements hold about 3 per shortest wavelength, the lumped layer reflects more
  (0.11 / 0.56 / 0.27 against 0.04 / 0.21 / 0.19 implicit, consistent); the implicit layer lumped the same way gives
  the explicit results within 7e-4. Without damping the motion dies out (30,000 steps: 5e-8 of the peak at 15 s).
- Test: `system.pml_vs_stored_opensees` (explicit against the stored wide box; 12,000 steps without damping).

### EmbeddedNodeContact, NodeContact — contacts solved in the step, without springs (2026-12-27; schema 1.27)
- OpenSees: contact in explicit steps has a penalty stiffness (EmbeddedNodeContact of pull request #1828, ZeroLengthContactASDimplex and
  others); it has no counterpart to NodeContact there.
- Difference: with `solved` = 1 an EmbeddedNodeContact, and every NodeContact, has no stiffness: each explicit step finds the forces that
  keep the sides from overlapping and hold them against sliding with at most mu times the pressure (forward increment Lagrange
  multipliers). `solved` = 0, the default, keeps OpenSees' springs.
- Why: the springs set the step (4 to 8 times smaller in Femora's foundations), overlap, and need a stiffness to be chosen.
- Effect on results: Femora's block and foundations within 1.1e-3 of the springs' slide; an impact takes the energy of the nodes that
  stop (1 % in a bar of 50 elements, 0.3 % in one of 200), which the summary reports. Only ExplicitDifference and dynamic relaxation.
- Test: `test_solved_contacts` (closed forms), `system.contacts`; docs/design.md, "Contacts solved in the step".

### PML3DVISCOUS — elastic soil in static stages (2026-12-26; schema 1.20)
- OpenSees: `SRC/element/PML/PML3DVISCOUS.cpp`, commit 955ceb0: a static analysis assembles the PML's K, whose stretched
  mass-like terms act as springs to the ground and whose stress rows are indefinite: the layer gives the ground beside it
  no meaningful support, and what it holds then enters the wave equations.
- Difference: in static stages FemoraX's PML element is a stdBrick of the layer's material (stress DOFs held at zero). From
  the first dynamic stage on its static force is held constant and the layer absorbs the motion since then.
- Why: a model can be brought to rest under its own weight before the shaking, without a layer of another kind.
- Test: `system.pml_gravity` (the settlement of the same box with bricks in the layer's place; superposition; rest).

### EmbeddedNodeContact — IMPL-EX's correction in the update, the gap from activation, the stable step (2026-12-19; schema 1.21)
- OpenSees: the user's pull request #1828 (amnp95/OpenSees, branch EmbeddedNodeContact, 326aaf6:
  `SRC/element/CEqElement/EmbeddedNodeContact.cpp`), the 3D form with 3-DOF nodes. Ported in
  `physics/elements/embedded_node_contact.hpp` with OpenSees' names, the same law and the same numerical tangent.
- Differences:
  - IMPL-EX's implicit correction: OpenSees runs it in `commitState()`; FemoraX commits by swapping state buffers, so
    every update computes the correction from the committed state at the same strain and writes it as the trial state.
    The committed state is the same.
  - The initial gap: OpenSees subtracts the nodes' displacements when the element is created; FemoraX's elements take
    their displacements from their activation (stress-free activation), so the gap is the geometric one at the start.
  - The stable step: the element has no mass. Its bound is max(Kn, Kt) sum_i w_i^2 / m_i (w = 1, -N_1..-N_4) with
    each node's assembled lumped mass shared equally among the contact elements on it: exact for one contact with equal
    masses on a node's DOFs, a bound among the contacts, but not a strict bound of the assembled model (the bricks'
    bounds use their own share of the same nodes). OpenSees' explicit schemes take the user's step. On Femora's
    embedded block example the stage takes 2.0e-5 s (0.9 of 2.24e-5 s; the example's OpenSees step is 1e-5 s); giving
    each element its node's whole mass went unstable there (edge nodes carry a contact element per face).
  - VTKHDF recorders leave the elements out of their cells, as OpenSees' recorder (no VTK cell type).
  - IMPL-EX in explicit stages: its contact state lags one step (it is decided at the commit), and in an explicit stage
    that lag feeds energy into the contact's own oscillation when that oscillation spans only a few steps. In Femora's
    four-case foundation example (soil nodes of 0.016 t on Kn = 1e8 kN/m: about 3 steps a period) the base-only cases
    diverged near 0.6 s at 0.9 of the stable step (2.38e-5 s) with IMPL-EX; they ran with IMPL-EX at half the step
    (`safety` 0.45) and with the in-step law (`int_type` 0) at the full step, the three within 3e-5 of the peak (top
    slide 0.761 mm). FemoraX does not change the law per stage; Femora's contact interfaces default to `int_type` 0 since
    2026-12-19 (Femora b90af6d0), and OpenSees' implicit gravity, which does not converge with 0 there (the contacts
    chatter between Newton iterations), keeps 1 in the examples' OpenSees instructions.
- Evidence: the pull request's own closed-form checks T1 to T3 (compression, stick, slip, unloading, reverse slip,
  separation; the IMPL-EX path within its tolerance; a linear field gives no force), the operator against the force's
  derivative, the stable step against the eigenvalue (`test_embedded_node_contact`). Femora's embedded block example
  (45 contacts, IMPL-EX, Kn = Kt = 1e8, explicit) against OpenSees built from the pull request, with 80 kN on the
  block's top (no sliding): the block-top displacement within 0.11 % of the peak at OpenSees' step and 0.5 % at
  FemoraX's own, the rocking within 0.02 %; six FemoraX runs with the step and the gravity tolerance changed give the
  same answer to three digits. With the example's 150 kN the block slides and both programs scatter (docs/todo.md 25).

