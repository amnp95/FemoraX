# Supported components

A component is **supported** only when its port and its verification test against OpenSees
pass (CLAUDE.md rule 1). Anything not marked supported makes the model reader stop with a
message that names it and suggests the OpenSees backend.

Status: **supported**, **in progress** (milestone named), or **planned**.

## Elements

| Femora / OpenSees | Status | Notes |
|---|---|---|
| stdBrick | **supported** | consistent and lumped mass; force, tangent and masses bit-identical to OpenSees `955ceb0`, damping forces within 2.3e-15 (matrix-free, docs/deviations.md). Explicit force kernels (flat and team layouts; gather, atomic and colored scatter) verified against the physics. Lumped mass runs end to end in explicit stages; system test against OpenSees within 4.8e-13 (`tests/system/soil_column`); implicit stages (1b) within 5.6e-9 |
| SSPbrick | **supported** | port of OpenSees `SSPbrick.cpp` at `955ceb0` through the element registry plus the generic element-term extension (docs/design.md). Against OpenSees: force, tangent, initial tangent within 1.2e-14, damping within 3.2e-14, mass within 2e-16 with OpenSees' mass formula (`test_ssp_brick_reference`, 4 geometries x 2 materials x 4 fields). Every layout, scatter and geometry mode of the force kernels and the matrix-free operator verified against the host physics. System tests against OpenSees on the 10x10x40 column: explicit 5.8e-13, implicit (dynamic gravity + Linear, static gravity + Newton) 2.9e-10, CPU and GPU. FemoraX uses the exact lumped mass and body force (OpenSees' formula is exact for parallelepipeds only; docs/deviations.md) |
| dispBeamColumn (3D) | **supported** (schema 1.1, 2026-11-20): Elastic section, Linear and PDelta transformations with joint offsets, 2-5 Gauss-Legendre points | port of OpenSees `DispBeamColumn3d.cpp`, `LinearCrdTransf3d.cpp`, `PDeltaCrdTransf3d.cpp`, `ElasticSection3d.cpp` at `955ceb0`: force, tangent, initial stiffness, lumped and consistent mass bit for bit, Rayleigh damping within 4.3e-14 (reference drivers `crd_transf`, `disp_beam_column`); Euler-Bernoulli cantilevers exact. FemoraX's own rotary inertia (lumped and consistent; also with `mass_per_length`), damping in the basic system, betaKcomm without PDelta's geometric term (docs/deviations.md). Explicit and implicit stages through the real kernels against host recurrences (9.3e-13, 1.5e-12); nodal masses enter the stable step; a pile tied into a soil column against OpenSees within 1.9e-15 (`system.pile_in_soil_vs_stored_opensees`); local time stepping with the pile in soil within 3.05e-3 of a global fine-step run. Refused: Rayleigh stiffness damping on beams in explicit stages, the Corotational transformation (not yet), other point counts, element output. Next: TACC benchmarks |
| forceBeamColumn / nonlinearBeamColumn (3D) | **supported with the Elastic section** (schema 1.3, 2026-11-21): Linear and PDelta transformations with joint offsets, 3-7 Lobatto points, the element iteration's `max_iterations` and `tolerance` | port of OpenSees `ForceBeamColumn3d.cpp` and `LobattoBeamIntegration.cpp` at `955ceb0`: force within 3.4e-16, tangent 1.6e-16, initial stiffness 4.0e-17 (reference driver `force_beam_column`); one element is the exact Euler-Bernoulli cantilever. Each evaluation iterates from the committed state (OpenSees: from the last trial state; the same result for the elastic section). The mass, damping, operator and stable step are the displacement beam's (`beam_common_3d.hpp`). A non-converged element iteration fails the step (as OpenSees). Explicit and implicit stages on CPUs and GPUs; the pile in soil as force beams against OpenSees' own nonlinearBeamColumn run within 2.1e-15 (`system.force_beam_pile_in_soil_vs_stored_opensees`, stored from the Vista OpenSees build) and a two-storey 3D frame, one element per member, within 2.9e-15 (`system.force_beam_frame_vs_stored_opensees`). Not yet: nonlinear (fiber) sections, element loads, subdivision of the increment, benchmarks |
| trussSection | **supported** (schema 1.7, 2026-11-22; CPUs and the H200) with Elastic and Fiber sections on nodes with 3 or 6 DOFs, explicit and implicit stages; `-rho`, `-cMass` (implicit), `-doRayleigh` (without it no Rayleigh damping force, as OpenSees; with it stiffness damping is refused in explicit stages as on beams). Small displacements: a brace yields but cannot buckle. Uniform damping: none yet (OpenSees: none either) | port of `TrussSection.cpp` (`955ceb0`): against OpenSees' TrussSection in a Domain (elastic and Steel01 fiber sections, 3 and 6 DOFs per node, three committed states) the force, tangent and masses bit for bit, each Rayleigh damping force within 5.4e-14 (reference driver `truss_section`); through the kernels against a host recurrence within 1.7e-12 (explicit) and 4.0e-14 (Newmark); a two-storey braced frame against OpenSees within 2.6e-15 with elastic and with yielding braces (`system.braced_frame_vs_stored_opensees`); Femora's SteelConcentricallyBracedFrame3D example (200 fiber force beams, 40 braces, diaphragms, gravity, Kobe) within 8.8e-16 before yielding and 1.3e-8 after (`system.femora_braced_frame_vs_stored_opensees`) |
| PML3D, SSPquad, ElasticBeamColumn, ASDEmbeddedNodeElement3D, embedded node contact, ZeroLengthContactASDimplex | planned | |

## nD materials

| Femora / OpenSees | Status | Notes |
|---|---|---|
| ElasticIsotropic | **supported** | `ThreeDimensional` form; bit-identical to OpenSees `955ceb0` on 76,650 stress/tangent values (`test_elastic_isotropic_reference`) |
| PressureDependMultiYield | in progress (milestone 2): material verified | 3D port of OpenSees `955ceb0` (`physics/materials/pressure_depend_multi_yield.hpp`); bit-identical to OpenSees on 208,152 stress and tangent values along 32 strain paths (Femora's three soils and a user backbone; stage switches, discarded trials; `test_pdmy_reference`). In the kernels (committed and trial state, commit as a swap, the stage action, element output) and run end to end against stored OpenSees output: single elements and SSPbrick columns of 4 and 25 elements through Femora's staging (explicit shaking within 6.4e-13, implicit within 2.8e-7 for stdBrick and 1.9e-5 for SSPbrick: rounding-amplified plastic decisions, docs/deviations.md), and Femora's own example column with its retry recovery (fields within 1.1e-11 on the CPU, 5.6e-5 on the GPU). Next: the compacted corrector kernel. `pa` per material (docs/deviations.md) |
| PressureIndependMultiYield | **supported** (milestone 2) | 3D port of OpenSees `955ceb0` (`physics/materials/pressure_independ_multi_yield.hpp`); bit-identical to OpenSees on 201,516 stress and tangent values along 34 strain paths (Femora's basin clay, a frictional material, user backbones; `test_pimy_reference`); in both elements, both force paths (fused and compacted corrector), stored OpenSees comparisons of single elements and 4-element columns (explicit at rounding; with ModifiedNewton re-equilibration a rounding-decided reversal at the switch, docs/deviations.md). Up to 40 surfaces; `betaKinit` damping and ModifiedNewton `-initial` refused with it (docs/deviations.md) |
| DruckerPrager, J2CyclicBoundingSurface, LinearElasticGGmax | planned | |

## Uniaxial materials and sections

| Femora / OpenSees | Status | Notes |
|---|---|---|
| section Elastic (3D) | **supported** (schema 1.1) | port of `ElasticSection3d.cpp` (`955ceb0`); with dispBeamColumn and forceBeamColumn |
| uniaxialMaterial Elastic, Steel01, Concrete02 | **supported** (schema 1.4, 2026-11-22), as the fibers of a fiber section | ports of `ElasticMaterial.cpp`, `Steel01.cpp`, `Concrete02.cpp` (`955ceb0`): stress and tangent bit for bit along 48 strain paths with commits, thrown-away trials and repeated iterates (reference driver `uniaxial_material`; 14,080 values). Not ported: Elastic's `eta` (refused when not 0), the energies and sensitivities |
| uniaxialMaterial Steel02, Concrete01, ElasticPP, ENT | **supported** (schema 1.5, 2026-11-22), as the fibers of a fiber section | ports of `Steel02.cpp`, `Concrete01.cpp`, `ElasticPPMaterial.cpp`, `ENTMaterial.cpp` (`955ceb0`): stress and tangent bit for bit along 60 strain paths (17,600 values); the four in one section of an RC column against an OpenSees run within 4.9e-15 (`system.fiber_beams_vs_stored_opensees`). Not ported: Steel02's initial stress (refused) |
| uniaxialMaterial Hardening | **supported** (schema 1.5, 2026-11-22) | port of `HardeningMaterial.cpp` (`955ceb0`), from the committed state: bit for bit with one trial per commit (18 paths). OpenSees commits the plastic strain of an earlier iterate when the last one is elastic, FemoraX does not (docs/deviations.md): a steel column agrees within 1.8e-15 until OpenSees does so (step 575 of 600), then 7.5e-5 |
| section Fiber (3D) | **supported** (schema 1.4, 2026-11-22; CPUs and the H200; on GPUs a team per element with its lanes over the fibers for small beam batches) with dispBeamColumn and forceBeamColumn: explicit fibers (the writer turns `patch` and `layer` into fibers as OpenSees does), elastic torsion `GJ`, up to 256 fibers (128 inside an Aggregator or a Parallel section) and 4 uniaxial materials per section | port of `FiberSection3d.cpp` (`955ceb0`): initial tangent, resultants and tangent bit for bit for three sections x four deformation paths (reference driver `fiber_section`; 43,032 values); an RC column through yielding cycles at the element level: dispBeamColumn bit for bit, forceBeamColumn within 5.8e-15 (`fiber_beam_column`); through the kernels against a host recurrence within 2.1e-12; against OpenSees runs (`system.fiber_beams_vs_stored_opensees`): an RC column of displacement beams within 6.6e-15, an RC pier and a yielding two-storey frame of force beams within 1.1e-10 at `-iter 30 1e-16` (the force beam iterates from the committed state: docs/deviations.md). Not ported: `-torsion` with another material, section integrations |
| section Aggregator | **supported** (schema 1.6, 2026-11-22; CPUs and the H200) with forceBeamColumn and dispBeamColumn (which ignores shear responses, as OpenSees'): the shears Vy and Vz, both, added to an Elastic or a Fiber section (up to 128 fibers); the added materials any supported uniaxial material but Concrete01; on GPUs the base section's fibers run on the lanes. Another combination of responses is refused with a message | port of `SectionAggregator.cpp` (`955ceb0`): a force beam with shear springs Vy, Vz is the Timoshenko cantilever to 1e-12, and against OpenSees' ForceBeamColumn3d with a SectionAggregator within 3.4e-16 (force) and 4.0e-17 (tangent) (reference driver `aggregator_beam_column`); through the kernels against a host recurrence with a yielding shear spring within 1.5e-12 (explicit) and 3.1e-13 (Newmark with Newton); against OpenSees runs (`system.fiber_beams_vs_stored_opensees`): a squat pier with a yielding shear spring on an elastic base within 3.9e-15, on an RC fiber base within 4.6e-11 until the concrete softens (then OpenSees' result depends on its Newton path: docs/deviations.md) |
| section Parallel | in progress (2026-11-22; through the kernels: an Elastic section acting with a Fiber section; no system test against OpenSees yet): read (schema 1.6), other combinations refused (docs/design.md, "Aggregator and Parallel sections") | port of `ParallelSection.cpp` (`955ceb0`), sections of the same responses: an elastic section with an RC fiber section through yielding cycles at the element level, dispBeamColumn bit for bit and forceBeamColumn within 3.9e-16 (reference driver `parallel_beam_column`) |
| section RC, WFSection2d | **not planned** (2026-11-22) | OpenSees rejects both as Femora writes them, and both are 2D; Femora builds them as `section Fiber` |
| all others | planned | uniaxial materials in tiers (docs/design.md) |

## Constraints

| Femora / OpenSees | Status | Notes |
|---|---|---|
| fix | in progress (1a) | |
| equalDOF | in progress (1a) | |
| laminar boundary | in progress (1a) | Femora exports it as equalDOF pairs |
| rigidDiaphragm, rigidLink (beam, bar) | in progress | exact (u = T q), explicit with exact block masses and implicit; schema 1.2; against OpenSees' Transformation handler within 3.4e-15 (a diaphragm frame with a rigid link; docs/design.md, "Exact constraints u = T q") |
| ASDEmbeddedNodeElement (embedded node) | in progress | an exact tie to its host brick's shape functions (not OpenSees' penalty); `-rot`: the rotations tied to half the curl of the host's displacement; `-K`, `-KP` ignored; schema 1.2 (a host brick, or OpenSees' four corners); OpenSees' penalty converges to it as 1 / K (1.7e-7 at K = 1e12); docs/deviations.md |

## Damping

| Femora / OpenSees | Status | Notes |
|---|---|---|
| Rayleigh, frequency Rayleigh (per region) | in progress (1a) | |
| Rayleigh and Uniform in the H5DRM layer | supported, deviation | the DRM forces include the layer's damping (OpenSees omits it; docs/deviations.md) |
| Uniform (`damping Uniform`, per region with `-damp`) | supported (schema 0.7) | stdBrick and SSPbrick with ElasticIsotropic, PressureIndependMultiYield and PressureDependMultiYield (20 surfaces); explicit and implicit stages; `-activateTime`, `-deactivateTime`; FemoraX's fit by default, OpenSees' with `fit = "opensees"` (docs/deviations.md); not yet: `-fact`, multi-yield materials with more than 20 surfaces |
| Uniform on beams and braces | supported (2026-11-23; CPUs, the H200 owed), deviation | dispBeamColumn, forceBeamColumn and trussSection with Elastic and Fiber sections (up to 8 filters), explicit and implicit; braces are damped (OpenSees: not; docs/deviations.md); Aggregator and Parallel sections refused; against OpenSees within 2.9e-13 |
| Uniform, default fit: static stiffness | limitation, documented (2026-11-23) | response slower than the band sees (1 - kcorr) of the stiffness (about 80 % for 5 % over 0.1-10 Hz); a static load removed at the start of a dynamic stage leaves an offset; gravity then shaking is exact. Use `fit = "opensees"` or a lower band for snap-back and residual-drift studies (docs/deviations.md) |
| modal, secant stiffness proportional | not planned | Uniform damping covers them (docs/design.md) |

## Patterns and time series

| Femora / OpenSees | Status | Notes |
|---|---|---|
| UniformExcitation | in progress (1a) | runs on the device; `-accel`, `-fact`, `-vel0`; matches OpenSees in the system test |
| Path time series | in progress (1a) | uniform `-dt` and `-time` forms, evaluated on the device exactly as PathSeries / PathTimeSeries (`test_ground_motion`); `-time` with `use_last` or `prepend_zero` refused (OpenSees ignores them) |
| H5DRM | in progress (milestone 4) | schema 0.6, meaning changed in 1.0: the DRM file is read in its own frame (no z flip, unlike OpenSees) and the coordinate transformation turns the motions with the stations (docs/deviations.md); explicit and implicit stages, verified against SW4's stations for Site 2 (OpenSees H5DRMLoadPattern otherwise: nearest-station matching, linear interpolation, forces from the DRM elements' own K and M). The DRM layer must be linear elastic; factor other than 1 refused (OpenSees never applies it). Histories held whole on the device for now (streaming: next step). Verified: a box inside a DRM layer reproduces a given free field to 2e-14 |
| Plain (nodal loads) | **supported** (schema 1.8, 2026-11-22; CPU; the GPU check is owed) with Constant and Linear time series, in static (LoadControl), implicit and explicit stages; `loadConst` holds the loads; a load on a constrained DOF goes to its retained DOFs. Not yet: a Path series, element loads | a cantilever's tip deflection, rotation and twist within 5.8e-16 of Euler-Bernoulli; a braced frame with a gravity stage of nodal loads, then shaking, within 2.6e-15 of OpenSees (`system.braced_frame_vs_stored_opensees`) |
| MultipleSupport | planned | |

## Integrators

| Femora / OpenSees | Status | Notes |
|---|---|---|
| CentralDifference | in progress (1a) | lumped mass, alphaM damping only (others need the 1b solver); deliberately differs from OpenSees for lumped stdBrick (docs/deviations.md) |
| ExplicitDifference | in progress (1a) | all four Rayleigh terms; stable-step check per stage; matches OpenSees within 4.8e-13 on every recorded value (`tests/system/soil_column`) |
| Newmark | in progress (1b) | form D, matrix-free with CG or GMRES (chosen from the tangent symmetry) and Jacobi; Linear, Newton, ModifiedNewton; NormUnbalance, NormDispIncr, EnergyIncr; equals the OpenSees recurrence with exact solves to 1e-8 (`test_implicit`); against OpenSees within 5.6e-9 on the 10x10x40 column, CPU and GPU (`system.implicit_vs_opensees`, `make_implicit.py`) |
| LoadControl (Static) | in progress (1b) | adaptive increment as OpenSees; static gravity equals the exact solution (`test_implicit`) |

## Recorders

| Femora / OpenSees | Status | Notes |
|---|---|---|
| Node | in progress (1a) | disp, vel, accel; OpenSees recording rule and text format; device gather, asynchronous copies, writer thread; `-timeSeries` refused for now |
| VTKHDF | in progress (1a) | `disp vel accel stress3D6 strain3D6` (element output since milestone 2: 4-element PressureDependMultiYield column within 3.4e-14 of OpenSees' file, explicit), whole model or an element list; OpenSees' layout dataset for dataset (types, chunks, offsets, tags), `femora.results` returns the same arrays as for OpenSees' file (`system.vtkhdf_vs_opensees`, `compare_vtkhdf.py`); FemoraX writes with the system HDF5 (1.10 file format objects), OpenSees with its own; optional single-precision responses (`femorax run --vtkhdf-precision single`, a FemoraX option: float32 response datasets, the rest unchanged; `system.vtkhdf_single_precision`) |
| MPCO | planned | |
