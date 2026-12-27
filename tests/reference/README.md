# OpenSees reference build and drivers

FemoraX ports are verified against the OpenSees classes they port (CLAUDE.md rule 1). This
directory builds the **full OpenSees at the pinned commit** with OpenSees' own CMake
project, and small driver programs linked against that build that call the OpenSees
classes directly and write reference data.

- `CMakeLists.txt`: a separate CMake project. It includes `../OpenSees` unchanged with
  `add_subdirectory` (outputs go to `build/reference/opensees`), checks that the checkout
  is clean and at the pinned commit (`docs/dependencies.md`), and adds the drivers.
- `drivers/`: one program per component family.
- `data/`: the generated reference data, committed, so the normal FemoraX test suite never
  needs OpenSees.

The same build provides the OpenSees executable for the system tests
(`build/reference/opensees/OpenSees`).

## Build (once per pinned commit)

System packages: `tcl-dev`, `libeigen3-dev`, plus what FemoraX already needs
(`gfortran`, `libhdf5-dev`, `liblapack-dev`, `zlib1g-dev`).

```
tests/reference/build_hdf5.sh              # HDF5 1.14.6, for OpenSees' VTKHDF recorder
cmake -S tests/reference -B build/reference -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DHDF5_ROOT=$PWD/build/_hdf5/install
cmake --build build/reference -j8          # OpenSees executable and all drivers
```

OpenSees compiles its HDF5 recorders (VTKHDF, MPCO) only with HDF5 1.12 or newer; with the
system HDF5 1.10 `recorder vtkhdf` is "not found".

### Stampede3 (TACC)

`scripts/stampede3_opensees.sh` (on a compute node, about 3 minutes) builds the same project
in `build/reference-s3-intel` with the Intel compilers, following the user's own Stampede3
OpenSees build: `icx`/`icpx`/`ifx`, MKL linked statically as BLAS/LAPACK, Tcl 8.6.11 from
Conan (`~/.conan`), TACC's HDF5 1.14.6 and Eigen 3.4.0, and `-fp-model=precise` so the
compiler keeps the order of floating-point operations. It writes a launcher,
`build/reference-s3-intel/OpenSees.sh`, that sets the Intel runtime, HDF5 and Tcl paths;
the `s3-*` presets use it for the live comparisons (`system.vtkhdf_vs_opensees`,
`system.implicit_vs_opensees`, both passing).

On Vista, `scripts/vista_opensees.sh` (on a compute node, about 3 minutes) builds it with GCC 13.2,
NVIDIA's NVPL for BLAS and LAPACK and the system's Tcl 8.6 into `build/reference-vista`, with
`-ffp-contract=off` (aarch64); its `OpenSees.sh` launcher and `drivers/` work like Stampede3's. Its
output equals the stored reference data to rounding (the pile test within 9e-16, the
`force_beam_column` driver within 1.2e-18).

The stored data stays the GCC data from the laptop. The Intel drivers agree with it to
rounding (2026-11-10): constraints 11 of 11 files identical; elements 22 of 32 identical,
the others within 8.4e-15 of each file's largest value; materials 57 of 86 identical, the
others within 5.8e-14, with no plastic path taking a different branch. The remaining
differences are most likely Intel's own math library (`exp`, `pow`, ...).

## Regenerate reference data

```
build/reference/drivers/nd_material tests/reference/data/nd
build/reference/drivers/soil_material tests/reference/data/nd
build/reference/drivers/pdmy02_material tests/reference/data/nd/PressureDependMultiYield02
build/reference/drivers/pdmy03_material tests/reference/data/nd/PressureDependMultiYield03
build/reference/drivers/drucker_prager_material tests/reference/data/nd/drucker_prager
build/reference/drivers/j2_cyclic_bounding_surface_material tests/reference/data/nd/j2_cyclic_bounding_surface
build/reference/drivers/manzari_dafalias_material tests/reference/data/nd/manzari_dafalias
build/reference/drivers/brick_element tests/reference/data/element
build/reference/drivers/crd_transf tests/reference/data/transf
build/reference/drivers/disp_beam_column tests/reference/data/element
build/reference/drivers/force_beam_column tests/reference/data/element
build/reference/drivers/uniaxial_material tests/reference/data/uniaxial
build/reference/drivers/fiber_section tests/reference/data/section
build/reference/drivers/fiber_beam_column tests/reference/data/element
build/reference/drivers/aggregator_beam_column tests/reference/data/element
build/reference/drivers/parallel_beam_column tests/reference/data/element
build/reference/drivers/truss_section tests/reference/data/element
build/reference/drivers/embedded_beam_interface tests/reference/data/interface
.venv/bin/python tests/reference/make_constraint_cases.py tests/reference/data/constraints/cases
for f in tests/reference/data/constraints/cases/*.txt; do
  build/reference/drivers/dof_numbering $f tests/reference/data/constraints/$(basename $f)
done
```

Commit the data with the port it verifies. Each file records the OpenSees commit that
produced it; a port's tests check that it matches the pinned commit.

## Notes on the build

- **Version label.** OpenSees reads its git version with `git log` in
  `CMAKE_SOURCE_DIR`, which here is this wrapper project, so the version string built into
  this OpenSees (and printed by `version`) names a FemoraX commit, not OpenSees'. The code
  itself is the pinned commit: configuration fails unless `../OpenSees` is a clean checkout
  of it, and every data file records the pinned commit.
- **Tk.** OpenSees calls `find_package(TCL REQUIRED)`, and CMake's FindTCL then also
  demands Tk. OpenSees never uses Tk on Linux, so the wrapper sets `TK_LIBRARY` and
  `TK_INCLUDE_PATH` to a marker value instead of requiring `tk-dev`; nothing links it.
- **Serial only.** MPI is disabled (OpenSeesSP/MP would need MUMPS), and MKL is disabled so a
  Windows oneAPI install visible through WSL is never used; LAPACK/BLAS come from the
  system (OpenBLAS).
- `CMAKE_FIND_PACKAGE_TARGETS_GLOBAL` makes the imported targets OpenSees finds visible to
  the drivers.

## Drivers

| Driver | Covers | Output |
|---|---|---|
| `uniaxial_material` | Uniaxial materials of fiber sections (Elastic, Steel01, Concrete02, Steel02, Concrete01, ElasticPP, ENT, Hardening; the copy a fiber gets, called with `setTrial` as a fiber section does; Hardening also with one trial per commit, `HardeningSingle_*`) along strain paths (monotonic, growing cycles, compression cycles into tension, random reversals, steps around DBL_EPSILON), with commits, thrown-away trials and repeated iterates | `data/uniaxial/<Material>_<case>_<path>.txt` |
| `fiber_section` | `FiberSection3d` with Elastic, Steel01 and Concrete02 fibers and elastic torsion: an RC rectangle, a steel I shape, a three-material section without centroid; deformation paths (bending about each axis, biaxial cycles, a random walk) with commits and thrown-away trials; the initial tangent | `data/section/FiberSection3d_<section>_<path>.txt` |
| `fiber_beam_column` | `ForceBeamColumn3d` (5 Lobatto points) and `DispBeamColumn3d` (3 Gauss-Legendre points) with a reinforced-concrete `FiberSection3d` in a Domain, Linear and PDelta: a column through growing lateral cycles to 2.5 % drift, one update and commit per step; force, tangent, initial stiffness | `data/element/FiberBeam3d_<element>_<type>.txt` |
| `aggregator_beam_column` | `ForceBeamColumn3d` with a `SectionAggregator` (ElasticSection3d plus elastic Vy, Vz) in a Domain, Linear and PDelta: force, tangent, initial stiffness | `data/element/AggregatorBeam3d_<type>.txt` |
| `parallel_beam_column` | `ForceBeamColumn3d` and `DispBeamColumn3d` with a `ParallelSection` (ElasticSection3d and an RC FiberSection3d) in a Domain, Linear and PDelta, through yielding cycles: force and tangent at every step | `data/element/ParallelBeam3d_<element>_<type>.txt` |
| `truss_section` | `TrussSection` in a Domain with an ElasticSection3d and with a Steel01 FiberSection3d, 3 and 6 DOFs per node, three committed states: force, tangent, initial stiffness, lumped and consistent mass, each Rayleigh damping force with `-doRayleigh 1`, none without | `data/element/TrussSection3d_<section>.txt` |
| `embedded_beam_interface` | `EmbeddedBeamInterfaceP` made by OpenSees' own `generateInterfacePoints` (`-gPenalty -shape circle -nP 8 -nL 10 -radius 0.3 -penaltyParam 1`, as Femora calls it) in OpenSees' global domain: a vertical pile standing out of a 3 x 3 x 4 grid of Bricks, a skew pile in the grid with its interior nodes moved by up to 2 cm, two piles in one command (DispBeamColumn3d, elastic section, LinearCrdTransf3d): the tangent, and the force at a pseudo-random displacement of every node | `data/interface/EBIP_<case>_{K,uf}.txt` |
| `embedded_beam_interface/make_push.py` (a Tcl model run by the OpenSees executable) | FemoraX's `PileRunOpenSeesInterface` model in OpenSees: a 3 x 3 x 5 brick grid, a six-element elastic pile, `generateInterfacePoints -gPenalty -nP 8 -nL 10`, a 10 kN static head push, at penalties 1e6 to 1e16: the head's x displacement and rotation about y | `data/interface/EBIP_push_opensees.txt` |
| `embedded_beam_interface/make_push.py 1e16 newmark FILE` | the same model dynamic: a sudden 100 kN head force, alphaM 5, Newmark at 1e-4 s for 1,000 steps, the soil's mass consistent, the beam's rotary inertia as nodal masses (FemoraX's beam has it): the head's six displacements every 5th step | `data/interface/EBIP_newmark_opensees.txt` |
| `nd_material` | nD materials along strain paths (monotonic, cyclic, volumetric load/unload, random reversals), with commit and revert | `data/nd/<Material>_<case>_<path>.txt` |
| `soil_material` | PressureDependMultiYield and PressureIndependMultiYield (the copy an element gets) along strain paths at the Gauss-point level: elastic-stage consolidation, the switch to the plastic stage (`updateParameter`, as `updateMaterialStage` does), then monotonic and cyclic constant-volume shear at several amplitudes and confinements, random reversals, confinement changes, extension, a switch with sheared stress, switching back and forth; every 7th step a discarded trial; Femora's three soils and a user G/Gmax backbone; for PressureIndependMultiYield Femora's basin clay, a frictional material and user backbones, with a switch at rest (no strain increment). Columns: stage, the discarded trial, strain, stress, tangent | `data/nd/PressureDependMultiYield_<case>_<path>.txt`, `data/nd/PressureIndependMultiYield_<case>_<path>.txt` |
| `pdmy02_material` | PressureDependMultiYield02 (the copy an element gets) along strain paths at the Gauss-point level: elastic-stage oedometric (or isotropic) consolidation, the switch to the plastic stage (`updateParameter`), then monotonic and cyclic constant-volume shear, oedometric loading, unloading and reloading followed by triaxial compression and unloading, a random walk in all six components, a switch with sheared stress and back, isotropic compression after the switch; four sands (Dr 30 %, Dr 50 % with liquefac2 and Hv, Pv, Dr 75 % with liquefac1 = 0, 30 surfaces and cs3 = 0, a user G/Gmax backbone). Each path is run twice on new materials: one trial per commit (columns `sig`, `D`: the reference), and with a discarded trial every 7th step (`pre` = 1; columns `dsig`, `dD33`: evidence that OpenSees' results depend on discarded trials). Columns: stage, the discarded trial's flag, strain, stress, tangent, the second run's stress and D33 | `data/nd/PressureDependMultiYield02/PressureDependMultiYield02_<case>_<path>.txt` |
| `pdmy03_material` | PressureDependMultiYield03 (nd 3, the copy an element gets) along strain paths at the Gauss-point level: oedometric or isotropic consolidation in the elastic stage, the switch to the plastic stage (`updateParameter(1)`, as `updateMaterialStage` does), then monotonic constant-volume shear, cyclic shear of growing amplitude, triaxial compression, unloading and oedometric reloading, a random multiaxial walk, cycles about an elastic static shear (the contraction factor's CSR0), shear starting on the elastic path after the switch; every 7th step a discarded trial of three times the increment (every 3rd step, reversed, in the `cyclic_reversed_trials` paths), and paths without discarded trials (`_clean`); four sands: mType 0, 1 and 2 with their own contraction and dilation parameters, and a user G/Gmax backbone. Columns: stage, the discarded trial, strain, stress, tangent | `data/nd/PressureDependMultiYield03/PressureDependMultiYield03_<case>_<path>.txt` |
| `drucker_prager_material` | DruckerPrager (the copy an element gets, DruckerPrager3D) along strain paths at the Gauss-point level: four parameter sets (`sand`, `clay`, `rock`, `mixed`: friction and cohesion, isotropic, kinematic and saturating hardening, the tension cutoff); monotonic, cyclic and random-walk shear, triaxial compression, tension, stage switches and stages back and forth, the stage set as `setParameter ... materialState` does (OpenSees' `updateMaterialStage` has no effect on it); every 7th step a discarded trial of three times the increment. Columns: stage, the discarded trial, strain, stress, tangent, the committed hardening variables and moduli | `data/nd/drucker_prager/DruckerPrager_<set>_<path>.txt` |
| `j2_cyclic_bounding_surface_material` | J2CyclicBoundingSurface (J2CyclicBoundingSurface3D, `m_psi_np1` initialized by a subclass) along strain paths at the Gauss-point level: five parameter sets (`femora`, `lotung`, `hercules`, `hercules_pa` in Pa, `opensees_doc`); the stages through `updateParameter(1, ...)`, monotonic and cyclic shear, isotropic, oedometric and triaxial compression, random multiaxial walks, large steps, tiny increments, viscous steps, the step's `ops_Dt` set as `Domain::update` does; every 7th step a discarded trial. Columns: stage, the discarded trial's stress, strain, stress, tangent, kappa, psi | `data/nd/j2_cyclic_bounding_surface/J2CyclicBoundingSurface_<set>_<path>.txt` |
| `manzari_dafalias_material` | ManzariDafalias (OpenSees' Tcl defaults IntScheme 1, TanType 0, JacoType 1; the copy an element gets, ManzariDafalias3D) along strain paths at the Gauss-point level: Toyoura sand dense, medium (in Pa and MPa) and loose, and a variant sand: undrained triaxial compression and extension, drained-like and oedometric paths, cyclic shear and liquefaction, random walks (one to zero p), Elastic2Plastic at the switch (above Mc, at low p, after shear), stages back and forth (the static flag set through a dummy material), discarded trials. Columns: stage, the discarded trial, strain, stress, tangent, alpha, fabric | `data/nd/manzari_dafalias/ManzariDafalias_<case>_<path>.txt` |
| `dof_numbering` | OpenSees `TransformationConstraintHandler` + `PlainNumberer` on node/fix/equalDOF cases (`make_constraint_cases.py`): each nodal DOF's equation through the transformation matrix | `data/constraints/<case>.txt` |
| `tetrahedron_element` (OpenSees 7c26b36, built by `scripts/vista_opensees.sh` with `OPENSEES_COMMIT` and `OPENSEES_BUILD`) | `FourNodeTetrahedron`, `TenNodeTetrahedron` and `TenNodeTetrahedronStd` in a Domain: force with body force, tangent, initial tangent, consistent mass, Rayleigh damping forces, for a unit, a skew and (10 nodes) a curved element, two materials | `data/element/<element>_<geometry>_<material>_{state,mass}.txt` |
| `shell_element` (OpenSees 7c26b36, as above) | `ASDShellQ4` and `ASDShellT3` with an `ElasticMembranePlateSection` in a Domain: force, tangent, initial tangent, diagonal mass, Rayleigh damping forces and the section resultants at the points, for square, skew and warped quads and right and skew triangles, a slab and a thin section with `Ep_mod` | `data/element/ASDShell{Q4,T3}_<geometry>_<section>_{state,mass}.txt` |
| `layered_shell_section` (OpenSees 7c26b36, as above) | `LayeredShellFiberSection` with elastic layers and `PlateRebarMaterial` layers of Steel01 and Steel02, or with yielding `J2PlateFibre` layers (each trial started from the committed state): the resultants and the tangent along paths of the eight section deformations (in-plane shear cycles, bending, a random walk), with commits and thrown-away trials | `data/section/LayeredShell_<section>_<path>.txt` |
| `layered_shell_element` (OpenSees 7c26b36, as above) | `ASDShellQ4` and `ASDShellT3` with those sections (their initial tangent made the untouched one) through 60 steps of growing membrane and bending cycles that yield the bars: the force with the quad's internal modes balanced and the force in Newton's call order; every 10th step the tangent, the damping force and the resultants at the points | `data/element/LayeredShell{Q4,T3}_<geometry>_<section>_{path,tangent}.txt` |
| `damped_shell_element` (OpenSees 7c26b36, as above) | the same shells, with an elastic slab section, bars that yield and concrete that cracks, with `damping Uniform` (5 % over 0.5-20 Hz, active from 0.1 to 0.5 s) through 60 steps: the force, and its part from the quad's drilling stiffness, which OpenSees does not damp; every 10th step the tangent and the Rayleigh damping force | `data/element/DampedShell{Q4,T3}_<geometry>_<section>_{path,tangent}.txt` |
| `corot_truss` (OpenSees 7c26b36, as above) | `CorotTruss` with an `InitStressMaterial` around an elastic and a tension-only material: the force and the tangent of three bars, on nodes of 3 and 6 DOFs, in 40 states each (small motions, turns, stretches, slack) | `data/element/CorotTruss_{bar,cable}.txt` |
| `two_node_link` (OpenSees 7c26b36, as above) | `TwoNodeLink` with elastic, ElasticPP, Steel01 and Steel02 springs in every direction: the force through 120 steps of growing cycles and every 10th step the tangent, for a skew link, one of no length, and one on 3-DOF nodes | `data/element/TwoNodeLink_{long,zero,solid}.txt` |
| `brick_element` | OpenSees `Brick` (stdBrick) and `SSPbrick` in a real Domain: internal force with body force, tangent, initial tangent, mass (consistent and lumped for Brick), Rayleigh damping forces (all four terms) for 4 geometries x 2 materials x 4 fields. `getRayleighDampingForces` is protected in OpenSees, so the driver re-exports it from subclasses (`BrickProbe`, `SSPbrickProbe`) | `data/element/Brick_<geometry>_<material>_{state,mass}.txt`, `data/element/SSPbrick_<geometry>_<material>_{state,mass}.txt` |

## OpenSees against the definition

`independent/` checks OpenSees itself, with no formula of OpenSees or FemoraX: `tetrahedron_matrices.py
tests/reference/data/element` (the stored stiffness and mass against their integrals) and `tetrahedron_meshes.py
<OpenSees.sh> <work directory>` (OpenSees run on distorted meshes with known answers). Results: docs/design.md,
"Tetrahedra".
