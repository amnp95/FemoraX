# FemoraX model file, schema version 1.27

Status: **0.0, 0.1 and 0.2 approved 2026-11-05; 0.3 approved 2026-11-06; 0.4 approved 2026-11-07; 0.5 and 0.6 approved 2026-11-09; 1.1 and 1.2 approved 2026-11-20; 1.3 approved 2026-11-21; 1.4 to 1.8 approved 2026-11-22; 1.9 approved 2026-11-23; 1.10 approved 2026-11-23; 1.11 approved 2026-11-23; 1.12 approved 2026-11-27; 1.13, 1.14 and 1.15 approved 2026-11-30; 1.16 approved 2026-12-02; 1.17 approved 2026-12-04; 1.18 approved 2026-12-11; 1.19 approved 2026-12-18; 1.20 and 1.21 approved 2026-12-19; 1.22 approved 2026-12-23; 1.23 and 1.24 approved 2026-12-24; 1.25 approved 2026-12-25; 1.26 and 1.27 approved 2026-12-27**. Every change bumps the version (CLAUDE.md rule 9); see
"Versioning".

Scope: what milestone 1 needs to run Femora's layered elastic soil column
(`examples/site_response/layered_elastic_soil_column.py`) in both forms:

- **1a, explicit:** stdBrick (lumped) and SSPbrick, ElasticIsotropic, fix, equalDOF (and the
  laminar boundary, which Femora writes as equalDOF), per-region Rayleigh damping,
  UniformExcitation with a Path time series, ExplicitDifference and CentralDifference
  (diagonal case), node and VTKHDF recorders.
- **1b, implicit:** the same, plus consistent mass, the gravity stage, Newmark with the
  Linear and Newton algorithms, convergence tests, and `loadConst`/`setTime` actions.
  The schema describes these now so 1b needs no format change; the 1a reader rejects them
  with "available in milestone 1b".
- **2, nonlinear soil column (0.4):** the PressureDependMultiYield and
  PressureIndependMultiYield materials, the `update_material_stage` action, and the VTKHDF
  element responses `stress3D6` and `strain3D6`. The reader accepts them; a build runs
  them once each is ported and verified (milestone 2), and until then refuses them as
  "not available yet".
- **4, DRM basin (0.6):** the `H5DRM` pattern (the Domain Reduction Method input motion), its
  data in its own HDF5 file.

Everything else stops the reader with a message that names the component and suggests the
OpenSees backend (see "Unsupported components").

Reference versions: Femora `79bd4f6`, OpenSees `955ceb0` (`docs/dependencies.md`).

---

## 1. Versioning

`schema_version` is a pair `[major, minor]`.

- **Minor** bump: a backward-compatible addition, such as a new optional attribute or
  dataset, or a new accepted value of a string attribute. A reader accepts every file with
  its own major version and a minor version up to its own; older minor versions read the
  same as before.
- **Major** bump: any breaking change (a renamed, removed or newly required item, or a
  change of meaning). A reader rejects other major versions with a message naming both
  versions.
- Each major version has its own directory, `schema/v<major>/`; this README is updated in
  place for minor versions, and the history below records what each minor version added.
  Exception: 1.0 changed only what an H5DRM pattern means, so it stays documented here
  (the tools keep their `schema/v0/` paths). A 1.0 reader also reads the 0.x files (up to
  0.7) except their H5DRM patterns, which it refuses with a message that explains the
  change.

| Version | Change |
|---|---|
| 0.0 | first version |
| 0.1 | VTKHDF recorder: optional `elements` dataset (the element tags to record); `region` stays rejected |
| 0.2 | equalDOF: optional `command` dataset (which `equalDOF` command each row comes from) |
| 0.4 | nD materials `PressureDependMultiYield` and `PressureIndependMultiYield` (with the optional `pairs` dataset); process step `update_material_stage`; VTKHDF responses `stress3D6`, `strain3D6` |
| 0.5 | Femora's retry and substep recovery defined: `max_retries`, `num_sublevels`, `num_substeps` (attributes since 0.0) with their rules |
| 0.6 | pattern type `H5DRM` (the DRM data in its own file) |
| 0.7 | optional `/damping/uniform` (Uniform damping per element region, section 3.7.1) |
| 1.0 | H5DRM: the DRM file is read as it is, its stations and motions in one frame (no flip of the z motion, which OpenSees and FemoraX 0.x applied), and a coordinate transformation turns the motions with the stations; the box description `drmbox_*` is optional. Breaking: an H5DRM pattern in a 0.x file is refused (section 3.9) |
| 1.1 | beams: optional `/sections/<tag>` (Elastic, section 3.3.1) and `/transformations/<tag>` (Linear, PDelta, Corotational; section 3.3.2), element type `"dispBeamColumn"` (section 3.4.1). Sections have their own tag space (a section and an nD material may share a tag) |
| 1.3 | element type `"forceBeamColumn"`: the force-based beam (section 3.4.2) |
| 1.4 | fiber sections: optional `/materials/uniaxial/<tag>` (Elastic, Steel01, Concrete02; section 3.3.3) and section type `"Fiber"` with explicit fibers (section 3.3.1). Uniaxial materials have their own tag space |
| 1.5 | uniaxial material types `"Steel02"`, `"Concrete01"`, `"ElasticPP"`, `"ENT"`, `"Hardening"` (section 3.3.3) |
| 1.6 | section types `"Aggregator"` and `"Parallel"` (section 3.3.1) |
| 1.7 | element type `"trussSection"`: an axial bar with a section (section 3.4.3) |
| 1.8 | nodal loads: pattern type `"Plain"` (section 3.9) and the time-series types `"Constant"` and `"Linear"` (section 3.8) |
| 1.9 | optional `nodes` in a Rayleigh region: nodal masses damped on nodes that no element of the region touches (section 3.7) |
| 1.10 | VTKHDF responses `force3D` and `localForce3D`: the members' end forces, 12 values per element (section 3.10) |
| 1.11 | element loads on beams: optional `element_loads/<index>` groups in a `Plain` pattern (`beamUniform`, `beamPoint`; section 3.9) |
| 1.12 | pile-soil interfaces: optional `/interfaces/piles/<index>` groups (`radius`, `elements`, optional `bricks`, `name`; section 3.6.1): OpenSees' EmbeddedBeamInterfaceP in exact form (until 2026-11-29: FemoraX's measured spring) |
| 1.13 | per-group Uniform damping ratios: optional `ratio_volume`, `ratio_shear` in `/damping/uniform` (section 3.7.1) |
| 1.14 | dynamic relaxation for static stages: optional `solution`, `relaxation_tolerance`, `relaxation_damping`, `relaxation_max_steps` in Static analysis steps (section 3.11) |
| 1.15 | /interfaces/piles: optional n_peri, n_long (the interface's points, section 3.6.1) |
| 1.16 | staged construction: optional `/regions/<name>` (section 3.12) and the process steps `activate`, `deactivate` (section 3.11) |
| 1.17 | stages by purpose: the process steps `gravity`, `static`, `dynamic` (section 3.11.1) |
| 1.18 | 64-bit node and element tags: every dataset of node or element tags, and a rigid diaphragm's `master`, may be `int32` or `int64` (section 2); VTKHDF recorders of a region (attr `region`, a `/regions` name) or of nodes (`nodes`: stations; section 3.10) |
| 1.19 | an optional `tolerance` on the purpose `static` step (section 3.11.1) |
| 1.20 | the element type `PML` (OpenSees' `element PML`, PML3DVISCOUS; section 3.4.4) |
| 1.21 | the element type `EmbeddedNodeContact` (OpenSees pull request #1828; section 3.4.5) |
| 1.22 | the nD material types `DruckerPrager`, `J2CyclicBoundingSurface`, `PressureDependMultiYield02`, `PressureDependMultiYield03` and `ManzariDafalias` (section 3.3) |
| 1.23 | the element types `FourNodeTetrahedron` and `TenNodeTetrahedron` (section 3.4) |
| 1.24 | shells: the element types `FourNodeShell` and `ThreeNodeShell` (section 3.4.6), the section type `ElasticMembranePlate` (section 3.3.1), the VTKHDF response `shellForce8` (section 3.10) |
| 1.25 | reinforced concrete shells: the section type `LayeredShell` (section 3.3.1) and the nD material types `PlasticDamageConcrete` and `SmearedRebar` of its layers (section 3.3) |
| 1.26 | cables, links and steel plates that yield: the element types `Cable` (section 3.4.7) and `Link` (section 3.4.8), the nD material type `PlasticSteel` of a `LayeredShell`'s layers (section 3.3); `force3D` and `localForce3D` of cables and links (section 3.10) |
| 1.27 | gaps, stops and friction solved inside each explicit step: the element type `NodeContact` (section 3.4.9), the attribute `solved` of `EmbeddedNodeContact` groups (section 3.4.5) |
| 1.2 | constraints: optional `/constraints/mp/rigid_link`, `/constraints/mp/rigid_diaphragm/<index>` and `/constraints/mp/embedded_node` (section 3.6) |
| 0.3 | analysis: `analysis_type` `"Static"` with the `LoadControl` integrator (`load_increment`, optional `num_iter`, `min_increment`, `max_increment`); `algorithm` `"ModifiedNewton"` (optional `modified_newton_initial`, `modified_newton_factor_once`); optional FemoraX solver attributes `solver_tolerance`, `solver_max_iterations`, `preconditioner` |

## 2. Conventions

- **File:** HDF5, written with the file format of HDF5 1.10 or older (h5py:
  `h5py.File(path, "w", libver=("earliest", "v110"))`), so FemoraX's HDF5 1.10 library can
  read it. Any file name (`.femorax.h5` suggested). One file holds the whole model; the
  reader never opens other files (time series values are stored inline).
- **Strings:** UTF-8 attributes, fixed or variable length (h5py's default `str` is fine).
- **Booleans:** `uint8`, 0 or 1.
- **Integers:** tags and indices are `int32` (OpenSees tags are `int`); counts are `int64`. Since 1.18 node and
  element tags may be `int32` or `int64`, chosen per dataset (an exporter writes `int32` when every tag of the
  dataset fits): `/nodes/tags`, the element groups' `tags` and `connectivity`, and every dataset or attribute that
  names nodes or elements (`/mass/node`, the `/constraints` node columns and a rigid diaphragm's `master` and
  `slaves`, `/constraints/mp/embedded_node`'s `node`, `host` and `corners`, damping regions' `elements` and `nodes`,
  `/regions/<name>/elements`, the `Plain` patterns' `node` and element loads' `elements`, the recorders' `nodes` and
  `elements`, the process steps' `elements`, `/interfaces/piles`' `elements` and `bricks`). Tags of materials,
  sections, transformations, time series and patterns stay `int32`.
- **Reals:** `float64` everywhere (rule 4).
- **Arrays:** row-major, as h5py/numpy write them. `coords[N,3]` means N rows of 3. The
  reader converts to FemoraX's structure-of-arrays layout; the file does not need to.
- **Tags:** positive `int32` (node and element tags `int64` too since 1.18), unique within their kind (node, element, material, time
  series, pattern), exactly as in the OpenSees Tcl file Femora would write, so results can
  be compared tag by tag. FemoraX renumbers internally and maps results back to these
  tags. Groups that are only containers (element groups, damping regions) are named by the
  exporter, not by Femora tags; Femora's tag and name are kept as metadata.
- **DOF numbers:** 1-based, as in OpenSees (`dof = 1` is x translation for a 3-DOF node).
- **Ordered children:** groups whose order matters (`/process`) name their children with
  zero-padded indices, `000000`, `000001`, ...; the reader sorts by name.
- **Strictness:** unknown groups, datasets or attributes are errors, not warnings, so an
  exporter/reader mismatch is caught at once. An item added in a later minor version than
  the file declares is also an error. Optional items are marked *(optional)*; everything
  else is required.
- **Metadata:** attributes `femora_tag` (int32) and `femora_name` (string) are allowed,
  *optional*, on every group that comes from a Femora object. They are informational and
  never used to resolve references.
- **Paths** (recorder output files) are used as written; relative paths resolve against
  the directory FemoraX runs in, as OpenSees does. `$pid` in a path is replaced by the
  partition id (always `0` in v0), as in Femora's Tcl.

---

## 3. Layout

```
/                                  attrs: schema_version, ndm, generator, model_name, ...
/nodes/                            tags, coords, ndf
/materials/nd/<tag>/               one group per nD material
/materials/uniaxial/<tag>/         (optional, 1.4) one group per uniaxial material
/elements/<id>/                    one group per Femora element definition
/mass/                             (optional) nodal masses
/constraints/sp/fix/               (optional) one row per fixed DOF
/constraints/mp/equal_dof/         (optional) one row per tied DOF pair
/constraints/mp/rigid_link/        (optional, 1.2) one row per rigidLink
/constraints/mp/rigid_diaphragm/<index>/  (optional, 1.2) one group per rigidDiaphragm
/constraints/mp/embedded_node/     (optional, 1.2) one row per embedded node
/damping/rayleigh/<index>/         (optional) per element region, in file order
/time_series/<tag>/                (optional)
/interfaces/piles/<index>/         (optional, 1.12) pile-soil interfaces: radius, elements, bricks
/patterns/<tag>/                   (optional)
/recorders/<name>/                 (optional)
/process/<index>/                  ordered analysis steps and actions
```

### 3.1 Root attributes

| Attribute | Type | Meaning |
|---|---|---|
| `schema_version` | `[2]` int32 | `[1, 0]` (a reader of 1.0 also reads 0.0 to 0.7, except H5DRM patterns there) |
| `ndm` | int32 | spatial dimension; must be `3` in v0 |
| `generator` | string | e.g. `"femora 0.9.1"`; informational |
| `model_name` | string | Femora `model_name`; informational |
| `units` | string *(optional)* | informational only; FemoraX is unit-agnostic |

### 3.2 `/nodes`

| Dataset | Shape, type | Meaning |
|---|---|---|
| `tags` | `[N]` int32 | node tags |
| `coords` | `[N, ndm]` float64 | coordinates, full precision (never rounded) |
| `ndf` | `[N]` int32 | DOFs per node (`node ... -ndf <n>`); any positive value |

Femora source: `assembled_mesh.points`, `point_data["ndf"]` (ghost-node sentinels
`>= 1000` resolved with `GhostNodeElement.resolve_ndf`), tags
`start_node_tag + point index`.

### 3.3 `/materials/nd/<tag>`

One group per material; the group name is the material tag (the OpenSees tag, which
element groups reference). `femora_name` metadata may hold Femora's `user_name`.

| Attribute | Type | Meaning |
|---|---|---|
| `type` | string | `"ElasticIsotropic"`, `"PressureDependMultiYield"` *(since 0.4)*, `"PressureIndependMultiYield"` *(since 0.4)*, `"DruckerPrager"`, `"J2CyclicBoundingSurface"`, `"PressureDependMultiYield02"`, `"PressureDependMultiYield03"` or `"ManzariDafalias"` *(since 1.22)*, `"PlasticDamageConcrete"` or `"SmearedRebar"` *(since 1.25, for the layers of a `LayeredShell` section only)*, `"PlasticSteel"` *(since 1.26, for those layers only)* |
| `E`, `nu`, `rho` | float64 | `nDMaterial ElasticIsotropic <tag> E nu rho` |

**PressureDependMultiYield** *(since 0.4)*: `nDMaterial PressureDependMultiYield <tag> nd rho
refShearModul refBulkModul frictionAng peakShearStra refPress pressDependCoe PTAng contrac
dilat1 dilat2 liquefac1 liquefac2 liquefac3 [noYieldSurf [gamma Gs ...] e cs1 cs2 cs3 pa c]`,
as Femora's `pressure_depend_multi_yield` writes it (`liquefac3` is OpenSees'
`liquefactionParam4`). Attribute names are Femora's and OpenSees' Tcl names. Not in the
schema: OpenSees' `hv` and `pv` (Femora never writes them; OpenSees' defaults 0 and 1, the
volumetric-plasticity branch off).

| Item | Type | Meaning |
|---|---|---|
| attr `nd` | int32 | `3` (`2`, plane strain, is unsupported: no plane elements) |
| attrs `rho`, `refShearModul`, `refBulkModul`, `frictionAng`, `peakShearStra`, `refPress`, `pressDependCoe`, `PTAng`, `contrac`, `dilat1`, `dilat2`, `liquefac1`, `liquefac2`, `liquefac3` | float64 | as in the Tcl command (`refPress` positive; FemoraX applies OpenSees' sign convention internally) |
| attr `noYieldSurf` | int32 *(optional)* | number of yield surfaces, default 20; negative: `abs(noYieldSurf)` user-defined surfaces from `pairs` |
| `pairs` | `[K, 2]` float64 *(only with noYieldSurf < 0)* | `K = abs(noYieldSurf)` rows of (shear strain gamma > 0, G/Gmax in (0, 1]) |
| attrs `e`, `cs1`, `cs2`, `cs3`, `pa`, `c` | float64 *(optional)* | defaults of OpenSees' Tcl parser: 0.6, 0.9, 0.02, 0.7, 101, 0.3 (Femora writes the same defaults) |

Rules (invalid otherwise): every value finite; `rho >= 0`; `refShearModul`, `refBulkModul`,
`peakShearStra`, `refPress`, `pa` positive; `0 < frictionAng < 90`; `0 < PTAng <= 90`;
`pressDependCoe`, `e`, `cs1`, `cs2`, `cs3`, `c` not negative; `noYieldSurf` non-zero with
`abs(noYieldSurf) < 40` (Femora's rule). `PTAng > frictionAng` with automatic surfaces is
accepted with a warning: OpenSees sets `PTAng = frictionAng`, and so does FemoraX.

**PressureIndependMultiYield** *(since 0.4)*: `nDMaterial PressureIndependMultiYield <tag> nd rho
refShearModul refBulkModul cohesi peakShearStra frictionAng refPress pressDependCoe
noYieldSurf [gamma Gs ...]`, as Femora's `pressure_independ_multi_yield` writes it (OpenSees'
parser requires all of them).

| Item | Type | Meaning |
|---|---|---|
| attr `nd` | int32 | `3` |
| attrs `rho`, `refShearModul`, `refBulkModul`, `cohesi`, `peakShearStra`, `frictionAng`, `refPress`, `pressDependCoe` | float64 | as in the Tcl command |
| attr `noYieldSurf` | int32 | number of yield surfaces; negative: user-defined surfaces from `pairs` |
| `pairs` | `[K, 2]` float64 *(only with noYieldSurf < 0)* | as for PressureDependMultiYield |

Rules: as above, with `cohesi >= 0`, `0 <= frictionAng < 90`, and `cohesi > 0` when
`frictionAng = 0` (OpenSees: fatal).

**Schema 1.22's materials.** Attribute names are Femora's where Femora has the material, OpenSees' Tcl names
otherwise; an optional attribute takes OpenSees' default. The `update_material_stage` step (section 3.11) applies to
all five. Every value must be finite (invalid otherwise), and a value OpenSees' constructor refuses is invalid; an
option FemoraX has not ported is unsupported, with a message naming it.

**DruckerPrager** *(since 1.22)*: `nDMaterial DruckerPrager <tag> K G sigma_y rho rho_bar Kinf Ko delta1 delta2 H
theta [massDensity [atm]]`, as Femora's `drucker_prager` names it.

| Item | Type | Meaning |
|---|---|---|
| attrs `k`, `G`, `sigmaY`, `rho`, `rhoBar`, `Kinf`, `Ko`, `delta1`, `delta2`, `H`, `theta` | float64 | as in the Tcl command (`rho`, `rhoBar` are the friction parameters of the yield surface and the plastic potential, not a density) |
| attr `density` | float64 *(optional)* | the mass density, default 0 |
| attr `atmPressure` | float64 *(optional)* | the atmospheric pressure, default 101 |

Rules: `k`, `G`, `atmPressure` positive; `sigmaY`, `rho`, `rhoBar`, `Kinf`, `Ko`, `delta1`, `delta2`, `H`, `density`
not negative; `0 <= theta <= 1`.

**J2CyclicBoundingSurface** *(since 1.22)*: `nDMaterial J2CyclicBoundingSurface <tag> G K su rho h m k_in chi beta`,
as Femora's `j2_cyclic_bounding_surface` names it.

| Item | Type | Meaning |
|---|---|---|
| attrs `G`, `K`, `Su`, `Den`, `h`, `m`, `h0`, `chi`, `beta` | float64 | as in the Tcl command: `Den` is OpenSees' `rho` (the mass density), `h0` OpenSees' `k_in` |

Rules: `G`, `K`, `Su`, `h` positive (so the Poisson ratio stays below 0.5, which OpenSees requires); `Den`, `m`, `h0`,
`chi` not negative; `0 <= beta <= 1`.

**PressureDependMultiYield02** *(since 1.22)*: `nDMaterial PressureDependMultiYield02 <tag> nd rho refShearModul
refBulkModul frictionAng peakShearStra refPress pressDependCoe PTAng contrac1 contrac3 dilat1 dilat3 [noYieldSurf
[gamma Gs ...] contrac2 dilat2 liquefac1 liquefac2 e cs1 cs2 cs3 pa c]` (OpenSees' `contractionParam1` ...
`volLimit3`, `Atmospheric_pressure`, `cohesi`). Not in the schema: OpenSees' `Hv` and `Pv` (defaults 0 and 1).

| Item | Type | Meaning |
|---|---|---|
| attr `nd` | int32 | `3` (`2` is unsupported) |
| attrs `rho`, `refShearModul`, `refBulkModul`, `frictionAng`, `peakShearStra`, `refPress`, `pressDependCoe`, `PTAng`, `contrac1`, `contrac3`, `dilat1`, `dilat3` | float64 | as in the Tcl command |
| attr `noYieldSurf`, `pairs` | | as for PressureDependMultiYield |
| attrs `contrac2`, `dilat2`, `liquefac1`, `liquefac2`, `e`, `cs1`, `cs2`, `cs3`, `pa`, `c` | float64 *(optional)* | defaults of OpenSees' Tcl parser: 5.0, 3.0, 1.0, 0.0, 0.6, 0.9, 0.02, 0.7, 101, 0.1 |

Rules: as for PressureDependMultiYield (`e`, `cs1`, `cs2`, `cs3`, `c` not negative).

**PressureDependMultiYield03** *(since 1.22)*: `nDMaterial PressureDependMultiYield03 <tag> nd rho refShearModul
refBulkModul frictionAng peakShearStra refPress pressDependCoe PTAng mType ca cb cc cd ce da db dc [noYieldSurf
[gamma Gs ...] liquefac1 liquefac2 pa c]`.

| Item | Type | Meaning |
|---|---|---|
| attr `nd` | int32 | `3` (`2` is unsupported) |
| attrs `rho`, `refShearModul`, `refBulkModul`, `frictionAng`, `peakShearStra`, `refPress`, `pressDependCoe`, `PTAng` | float64 | as in the Tcl command |
| attr `mType` | int32 | the stress path the friction angles refer to: `0` triaxial compression, `1` triaxial extension, `2` direct shear |
| attrs `ca`, `cb`, `cc`, `cd`, `ce`, `da`, `db`, `dc` | float64 | the contraction and dilation parameters |
| attr `noYieldSurf`, `pairs` | | as for PressureDependMultiYield |
| attrs `liquefac1`, `liquefac2`, `pa`, `c` | float64 *(optional)* | defaults of OpenSees' Tcl parser: 1.0, 0.0, 101, 1.73 |

Rules: as for PressureDependMultiYield, and `mType` 0, 1 or 2.

**ManzariDafalias** *(since 1.22)*: `nDMaterial ManzariDafalias <tag> G0 nu e_init Mc c lambda_c e0 ksi P_atm m h0 Ch
nb A0 nd z_max cz Rho [IntScheme TanType JacoType TolF TolR]`.

| Item | Type | Meaning |
|---|---|---|
| attrs `G0`, `nu`, `e_init`, `Mc`, `c`, `lambda_c`, `e0`, `ksi`, `P_atm`, `m`, `h0`, `Ch`, `nb`, `A0`, `nd`, `z_max`, `cz`, `Rho` | float64 | as in the Tcl command (`nd` is the dilatancy exponent, `Rho` the mass density) |
| attrs `IntScheme`, `TanType`, `JacoType` | int32 *(optional)* | OpenSees' integration scheme, tangent and Jacobian, defaults 1, 0, 1 |
| attrs `TolF`, `TolR` | float64 *(optional)* | the yield-function and residual tolerances, default 1e-7 (`TolF` in kPa whatever the model's units: FemoraX scales it by the unit `P_atm` is given in) |

Rules: `G0`, `e_init`, `Mc`, `c`, `P_atm`, `TolF`, `TolR` positive; `-1 < nu < 0.5`; `m`, `Rho` not negative. Unsupported:
the `IntScheme` and `TanType` values FemoraX has not ported (the run's message names those it has). `JacoType` selects the
Jacobian of OpenSees' implicit schemes, which the modified Euler scheme does not read: any value is accepted.

**PlasticDamageConcrete** *(since 1.25)*: concrete that cracks and crushes, for the layers of a `LayeredShell` section
(section 3.3.1): `nDMaterial ASDConcrete3D <tag> E nu -Te .. -Ts .. [-Td ..] -Ce .. -Cs .. [-Cd ..] [-rho rho] [-Kc Kc]
[-cdf cdf] [-autoRegularization lch_ref]`.

| Item | Type | Meaning |
|---|---|---|
| attrs `E`, `nu` | float64 | `E` positive, 0 <= `nu` < 0.5 |
| attrs `rho`, `Kc`, `cdf` | float64 *(optional)* | mass per volume (0), the shape of the failure surface (2/3), the damage from tension that counts in compression (0); `rho` >= 0, 2/3 <= `Kc` <= 1, `cdf` >= 0 |
| attr `lch_ref` | float64 *(optional)* | the element size that the laws' fracture energy belongs to, positive: each element's laws are fitted to its own size; absent: the laws are used as given |
| `tension_strain`, `tension_stress` | `[K]` float64 | the law in tension: total strains, which grow from point to point, and stresses; not negative, with a point above zero |
| `tension_damage` | `[K]` float64 *(optional)* | the damage at the points, 0 to 1; absent: 0 |
| `compression_strain`, `compression_stress`, `compression_damage` | `[J]` float64 | the same in compression, positive |

1 to 15 points a law (more: unsupported). The laws that OpenSees makes from `-fc` and `-ft` hold in N and mm only, so a writer
turns them into points. Not in the schema: `-implex`, `-crackPlanes`, `-eta`, `-tangent`.

**SmearedRebar** *(since 1.25)*: a layer of parallel bars in a `LayeredShell` section: `nDMaterial PlateRebar <tag> uniTag
angle`. The layer's thickness is the bars' area per width.

| Item | Type | Meaning |
|---|---|---|
| attr `uniaxial` | int32 | the bars' material, a tag of `/materials/uniaxial` |
| attr `angle` | float64 | the bars' direction in degrees from the section's x axis |
| attr `rho` | float64 *(optional)* | the steel's mass per volume, >= 0 (0; OpenSees has none) |

**PlasticSteel** *(since 1.26, for the layers of a `LayeredShell` section only)*: `nDMaterial J2PlateFibre <tag> E nu sigmaY Hiso Hkin`: steel that yields (von Mises).

| attr | type | meaning |
|---|---|---|
| `E`, `nu` | float64 | elastic constants, `E` > 0, 0 <= `nu` < 0.5 |
| `fy` | float64 | yield stress, > 0 |
| `Hiso`, `Hkin` | float64 *(optional, default 0)* | isotropic and kinematic hardening moduli, >= 0 |
| `rho` | float64 *(optional, default 0)* | density, >= 0 |

A `PlasticDamageConcrete`, a `SmearedRebar` or a `PlasticSteel` as the material of a solid element is unsupported.

### 3.3.1 `/sections/<tag>` *(optional, 1.1)*

One group per section; the group name is the section tag (the OpenSees tag: sections have their
own tag space, so `/sections/1` and `/materials/nd/1` may both exist). `femora_name` metadata may
hold Femora's name.

| Attribute | Type | Meaning |
|---|---|---|
| `type` | string | `"Elastic"`: `section Elastic <tag> E A Iz Iy G J` (3D); `"Fiber"` (1.4, below); `"Aggregator"`, `"Parallel"` (1.6, below); `"ElasticMembranePlate"` (1.24, below); `"LayeredShell"` (1.25, below). Another type is unsupported |
| `E`, `A`, `Iz`, `Iy`, `G`, `J` | float64 | as in the Tcl command; finite and positive |

An **elastic shell section** *(1.24)*: `section ElasticMembranePlateSection <tag> E nu h rho [Ep_mod]`, for shells only.

| Item | Shape, type | Meaning |
|---|---|---|
| attr `type` | string | `"ElasticMembranePlate"` |
| attr `E`, `nu`, `h` | float64 | Young's modulus, Poisson's ratio, thickness; `E` and `h` positive, -1 < `nu` < 0.5 |
| attr `rho` | float64 | mass per volume, >= 0 |
| attr `Ep_mod` | float64 *(optional, 1)* | the modulus in bending over `E`; positive |

A **layered shell section** *(1.25)*: `section LayeredShell <tag> n mat1 h1 ... matn hn`, for shells only.

| Item | Shape, type | Meaning |
|---|---|---|
| attr `type` | string | `"LayeredShell"` |
| `thickness` | `[N]` float64 | the layers' thicknesses from the bottom face to the top one (along the shell's normal); each positive |
| `materials` | `[N]` int32 | each layer's material: a tag of `/materials/nd` of type `ElasticIsotropic`, `PlasticDamageConcrete`, `SmearedRebar` or, since 1.26, `PlasticSteel` |

The mass comes from the layers' `rho`. Unsupported (exit 3): a layer of another material; more than 32 layers, 8 different
materials or 2 different concretes in one section.

A **fiber section** *(1.4)*: `section Fiber <tag> -GJ GJ { fiber ...; patch ...; layer ... }` (3D),
with every `patch` and `layer` already turned into fibers by the writer (as OpenSees discretizes
them: the same positions and areas, and the same order for agreement to the last digit).

| Item | Shape, type | Meaning |
|---|---|---|
| attr `type` | string | `"Fiber"` |
| attr `GJ` | float64 | elastic torsional stiffness; finite and positive (OpenSees also refuses a 3D fiber section without torsion) |
| attr `compute_centroid` | int32 *(optional)* | default `1`; `0` is OpenSees' `-noCentroid` (the fibers' y, z are then taken from the origin) |
| `fibers` | `[n, 3]` float64 | y, z and area of each fiber, in the section's fiber order; n >= 1, areas positive |
| `fiber_materials` | `[n]` int32 | each fiber's uniaxial material: a tag of `/materials/uniaxial` |

The schema sets no maximum; a build refuses what it cannot run (today: more than 256 fibers or
more than 4 different uniaxial materials in one section), with a message.

An **aggregator section** *(1.6)*: `section Aggregator <tag> mat1 code1 mat2 code2 ... -section base`:
a base section with uniaxial materials added as further responses (typically the shears Vy and Vz).

| Item | Shape, type | Meaning |
|---|---|---|
| attr `type` | string | `"Aggregator"` |
| attr `section` | int32 | the base section: a tag of `/sections` (an Elastic or a Fiber section) |
| `materials` | `[n]` int32 | the added uniaxial materials: tags of `/materials/uniaxial`; n >= 1 |
| `responses` | `[n]` int32 | the response each material adds, by OpenSees' code: 1 Mz, 2 P, 3 Vy, 4 My, 5 Vz, 6 T; each at most once, and none that the base section already has (an Elastic or a Fiber section has P, Mz, My and T) |

A **parallel section** *(1.6)*: `section Parallel <tag> sec1 sec2 ...`: sections acting together on
the same deformations; their resultants add.

| Item | Shape, type | Meaning |
|---|---|---|
| attr `type` | string | `"Parallel"` |
| `sections` | `[n]` int32 | the sections: tags of `/sections`, n >= 2; a section may not contain itself, directly or through other sections |

The schema sets no limit on the combinations; a build refuses what it cannot run, with a message
(today: an Aggregator must add Vy and Vz, both, to an Elastic or a Fiber section, and Concrete01
is not accepted as an added response; a Parallel section must be an Elastic section acting with a
Fiber section).

### 3.3.3 `/materials/uniaxial/<tag>` *(optional, 1.4)*

One group per `uniaxialMaterial`; the group name is the OpenSees tag (uniaxial materials have
their own tag space). All values float64 and finite. Another `type` is unsupported.

| `type` | Attributes | Tcl form |
|---|---|---|
| `"Elastic"` | `E` (> 0); optional `Eneg` (> 0, default `E`); optional `eta` (default 0; a non-zero value is unsupported) | `uniaxialMaterial Elastic tag E <eta> <Eneg>` |
| `"Steel01"` | `fy` (> 0), `E0` (> 0), `b`; optional `a1` (0), `a2` (55), `a3` (0), `a4` (55) | `uniaxialMaterial Steel01 tag fy E0 b <a1 a2 a3 a4>` |
| `"Concrete02"` | `fc`, `epsc0`, `fcu`, `epscu` (any sign: taken as compression, as OpenSees; `fc` and `epsc0` not zero); optional `rat`, `ft`, `Ets` (all three or none; OpenSees' defaults 0.1, 0.1 \|fc\|, 0.1 fc / epsc0) | `uniaxialMaterial Concrete02 tag fc epsc0 fcu epscu <rat ft Ets>` |
| `"Steel02"` *(1.5)* | `Fy` (> 0), `E0` (> 0), `b`; optional `R0`, `cR1`, `cR2` (all three or none; 15, 0.925, 0.15); optional `a1`, `a2`, `a3`, `a4` (all four or none, and only with `R0`, `cR1`, `cR2`; 0, 1, 0, 1); optional `sigInit` (default 0; a non-zero value is unsupported) | `uniaxialMaterial Steel02 tag Fy E0 b <R0 cR1 cR2 <a1 a2 a3 a4 <sigInit>>>` |
| `"Concrete01"` *(1.5)* | `fpc`, `epsc0`, `fpcu`, `epscu` (any sign: taken as compression, as OpenSees; `fpc` and `epsc0` not zero) | `uniaxialMaterial Concrete01 tag fpc epsc0 fpcu epscu` |
| `"ElasticPP"` *(1.5)* | `E` (> 0), `epsyP` (> 0); optional `epsyN` (default `-epsyP`; any sign: taken as negative, as OpenSees) and `eps0` (default 0) | `uniaxialMaterial ElasticPP tag E epsyP <epsyN eps0>` |
| `"ENT"` *(1.5)* | `E` (> 0); optional `a` (default 0) and `b` (default 1) | `uniaxialMaterial ENT tag E <a b>` |
| `"Hardening"` *(1.5)* | `E` (> 0), `sigmaY` (> 0), `H_iso`, `H_kin` | `uniaxialMaterial Hardening tag E sigmaY H_iso H_kin` |

### 3.3.2 `/transformations/<tag>` *(optional, 1.1)*

One group per `geomTransf <type> <tag> vecxz_x vecxz_y vecxz_z [-jntOffset dXi dYi dZi dXj dYj dZj]`.

| Attribute | Type | Meaning |
|---|---|---|
| `type` | string | `"Linear"`, `"PDelta"` or `"Corotational"` (accepted by the schema; refused by builds that do not run it yet) |
| `vecxz` | `[3]` float64 | the vector in the local x-z plane; not zero, and not parallel to a member that uses it (with the joint offsets; a member of zero length is invalid too): checked when the model is read |
| `joint_offset_i`, `joint_offset_j` | `[3]` float64 *(optional)* | the rigid joint offsets, global coordinates; absent: none |

### 3.4 `/elements/<id>`

One group per **Femora element definition** (one `model.element.brick.std(...)` call): all
elements in it share type, material and parameters. `<id>` is chosen by the exporter (any
unique name; zero-padded indices suggested). Femora's element class tag
(`cell_data["ElementTag"]`) and name may be stored as `femora_tag` / `femora_name`
metadata. FemoraX forms its own batches from these groups.

| Item | Shape, type | Meaning |
|---|---|---|
| attr `type` | string | `"stdBrick"`, `"SSPbrick"` or *(1.23)* `"FourNodeTetrahedron"`, `"TenNodeTetrahedron"` |
| attr `material` | int32 | tag of a `/materials/nd/` group |
| attr `body_force` | `[3]` float64 | `b1 b2 b3` |
| attr `lumped` | uint8 | stdBrick (OpenSees' `-lumped`) and the tetrahedra: `1` for a lumped mass; absent or `0` means consistent mass. SSPbrick always lumps (the attribute must be absent) |
| `tags` | `[M]` int32 | element tags |
| `connectivity` | `[M, 8]` int32; tetrahedra `[M, 4]`, `[M, 10]` | node tags in OpenSees order for the type |

**Tetrahedra** *(since 1.23)*: `element FourNodeTetrahedron <tag> n1 .. n4 <matTag> <b1 b2 b3>` (alias `SSPtet`) and
`element TenNodeTetrahedron <tag> n1 .. n10 <matTag> <b1 b2 b3>`. Nodes 1 to 4 are the corners, with
(n2 - n1, n3 - n1, n4 - n1) right-handed; the 10-node element then adds the edge nodes 1-2, 2-3, 3-1, 1-4, 3-4, 2-4
(OpenSees' `TenNodeTetrahedron` and gmsh; VTK's order and OpenSees' `TenNodeTetrahedronStd` have the last two the other
way round). Every node has 3 DOFs. An element turned inside out (no positive volume at an integration point) is invalid
(exit 4); edge nodes in VTK's order give one too. An explicit stage lumps a consistent mass, as for every element.

### 3.4.1 `dispBeamColumn` groups *(1.1)*

`element dispBeamColumn <tag> <iNode> <jNode> <numIntgrPts> <secTag> <transfTag> [-mass m] [-cMass]`
(OpenSees' legacy form: Gauss-Legendre points). Instead of `material`, `body_force` and `lumped`:

| Item | Shape, type | Meaning |
|---|---|---|
| attr `type` | string | `"dispBeamColumn"` |
| attr `section` | int32 | tag of a `/sections` group |
| attr `transformation` | int32 | tag of a `/transformations` group |
| attr `integration_points` | int32 | Gauss-Legendre points; builds run 2 to 5 (another count is unsupported: use more elements) |
| attr `density` | float64 *(optional)* | mass per volume (>= 0): FemoraX computes the beam's lumped mass from the section, `rho A L / 2` per translation and the rotary inertia `rho (Iy + Iz) L / 2`, `rho Iy L / 2`, `rho Iz L / 2` per rotation (docs/design.md, "Structures") |
| attr `mass_per_length` | float64 *(optional)* | OpenSees' `-mass` (>= 0): the translational mass per length; the rotary inertia from `mass_per_length / A` (OpenSees gives the rotations no mass: docs/deviations.md). Not with `density` |
| attr `consistent_mass` | uint8 *(optional)* | `1`: `-cMass`, the consistent mass (implicit and static stages; explicit stages lump it) |
| `tags` | `[M]` int32 | element tags |
| `connectivity` | `[M, 2]` int32 | node tags I and J; both nodes must have `ndf = 6` |

Without `density` and `mass_per_length` the beams have no mass of their own: all their mass is
nodal (`/mass`), as Femora's OpenSees export writes it; every free DOF of an explicit stage must
have mass. No element loads (`eleLoad -beamUniform`) yet. Rayleigh stiffness damping on beams is
refused in explicit stages (docs/design.md, "Structures").

Body force semantics (both elements, from `Brick.cpp` and `SSPbrick.cpp`): while no
`eleLoad` pattern acts on the element, `b` is applied as a **constant** body force in every
step, independent of any time series. v0 has no `eleLoad`, so `b` is always applied.

### 3.4.2 `forceBeamColumn` groups *(1.3)*

`element nonlinearBeamColumn <tag> <iNode> <jNode> <numIntgrPts> <secTag> <transfTag> [-mass m]
-iter maxIters tol` (Femora's force-based beam; OpenSees' `ForceBeamColumn3d` with
`LobattoBeamIntegration`). The same attributes as `dispBeamColumn` (section 3.4.1), with the
Lobatto point count and the element iteration's settings:

| Item | Shape, type | Meaning |
|---|---|---|
| attr `type` | string | `"forceBeamColumn"` |
| attr `section` | int32 | tag of a `/sections` group |
| attr `transformation` | int32 | tag of a `/transformations` group |
| attr `integration_points` | int32 | Lobatto points; builds run 3 to 7 (another count is unsupported) |
| attr `density` / `mass_per_length` / `consistent_mass` | as `dispBeamColumn` | the same mass standard |
| attr `max_iterations` | int32 *(optional, default 10)* | the element iteration's maximum (OpenSees `-iter`), at least 1 |
| attr `tolerance` | float64 *(optional, default 1e-12)* | the element iteration's tolerance, finite and > 0 |
| `tags` | `[M]` int32 | element tags |
| `connectivity` | `[M, 2]` int32 | node tags I and J; both nodes must have `ndf = 6` |

A non-converged element iteration fails the step (docs/design.md, "Beams: the force-based
beam"): implicit attempts retry through Femora's recovery, explicit runs stop naming the element.

### 3.4.3 `trussSection` groups *(1.7)*

`element trussSection <tag> <i> <j> <secTag> [-rho rho] [-cMass flag] [-doRayleigh flag]`
(OpenSees' `TrussSection`; Femora's braces): an axial bar whose force and stiffness are the
section's axial response (a fiber section works as an axial spring; its bending is not used).
Small displacements: the bar's direction is its initial one.

| Item | Shape, type | Meaning |
|---|---|---|
| attr `type` | string | `"trussSection"` |
| attr `section` | int32 | tag of a `/sections` group |
| attr `rho` | float64 *(optional, default 0)* | mass per length (`-rho`), finite and >= 0; on the translations only |
| attr `consistent_mass` | uint8 *(optional, default 0)* | `-cMass`: the consistent mass (implicit and static stages; explicit stages lump it) |
| attr `do_rayleigh` | uint8 *(optional, default 0)* | `-doRayleigh`: without it the bar adds no Rayleigh damping force, whatever its damping region's factors (OpenSees' default) |
| `tags` | `[M]` int32 | element tags |
| `connectivity` | `[M, 2]` int32 | node tags I and J; every node of one group has the same `ndf` (the writer makes one group per `ndf`) |

A build refuses what it cannot run, with a message (today: nodes with other than 3 or 6 DOFs; a
section that is not Elastic or Fiber; with `do_rayleigh`, Rayleigh stiffness damping in an
explicit stage, as on every beam).

### 3.4.4 `PML` groups *(1.20)*

`element PML <tag> <n1> .. <n8> <matTag> <thick> Box|General <p1> .. <p6> [-Newmark gamma beta eta keisi]
[-alphabeta alpha0 beta0 | -m m -R R [-Cp Cp]]` (OpenSees' PML3DVISCOUS, what Femora's absorber writes): a
hybrid displacement-stress perfectly matched layer of 8-node hexahedra. Every node has `ndf` = 9: the three
displacements, then the time integrals of the six stresses (11 22 33 12 13 23). The layer's nodes are its own,
tied to the soil's interface nodes by `equalDOF` 1 2 3. Rayleigh regions apply as in OpenSees: alphaM, and
the largest of the three stiffness factors.

| Item | Shape, type | Meaning |
|---|---|---|
| attr `type` | string | `"PML"` |
| attr `material` | int32 | tag of an ElasticIsotropic `/materials/nd` group |
| attr `thickness` | float64 > 0 | the layer's thickness |
| attr `mesh_type` | string | `"Box"` or `"General"` |
| attr `mesh_parameters` | `[6]` float64 | Box: XC YC ZC (the box's top centre) L W H (each > 0), each element classified by its centre against the box; General: Xref Yref Zref n1 n2 n3, the reference point and outward normal of every element of the group |
| attr `m` | float64 *(optional, default 2)* | the stretch profile's exponent, > 0 |
| attr `R` | float64 *(optional, default 1e-8)* | the target reflection, in (0, 1) |
| attr `Cp` | float64 *(optional)* | the reference P-wave speed, > 0; default: the material's |
| attr `alpha0`, `beta0` | float64 *(optional, together)* | the stretch profile's scales, >= 0, in place of `m`, `R` and `Cp` |
| attr `newmark` | `[4]` float64 *(optional, default 0.5 0.25 1/12 1/48)* | the element's gamma, beta, eta and keisi (implicit stages) |
| `tags` | `[M]` int32 | element tags |
| `connectivity` | `[M, 8]` int32 | node tags, in stdBrick's order |

Without `alpha0` and `beta0`: alpha0 = (m + 1) / 2 log10(1 / R), beta0 = (m + 1) Cp / (2 thickness)
log10(1 / R) (OpenSees' formulas). A build refuses what it cannot run, with a message (today: a material other
than ElasticIsotropic; CentralDifference in a stage with PML elements; a static stage after a dynamic one). In
static stages the layer is elastic soil of its material, without weight; a layer that should weigh gets its
weight as nodal loads.

### 3.4.5 `EmbeddedNodeContact` groups *(1.21)*

OpenSees' `element EmbeddedNodeContact` (pull request #1828): penalty Mohr-Coulomb contact (stick, slip,
separation) between an embedded node and the host tetrahedron it lies in.

| Item | Shape, type | Meaning |
|---|---|---|
| attr `type` | string | `"EmbeddedNodeContact"` |
| attr `Kn`, `Kt` | float64 > 0 | the normal and tangential penalty stiffness (force per length) |
| attr `mu` | float64 >= 0 | the friction coefficient |
| attr `int_type` | int32 *(optional, default 0)* | `0` implicit, `1` IMPL-EX |
| attr `solved` | uint8 *(optional, default 0; 1.27)* | `0`: the springs `Kn` and `Kt`; `1`: the contact forces are solved inside each step (section 3.4.9), and `Kn`, `Kt` and `int_type` are not needed |
| `tags` | `[M]` int32 | element tags |
| `connectivity` | `[M, 5]` int32 | the embedded node, then the four corners of its host tetrahedron; every node with `ndf` = 3 |
| `orient` | `[M, 3]` float64 *(optional)* | each element's contact normal, pointing from the host towards the embedded node; default global x; normalized by the reader |

The group has no material attribute. Invalid (exit 4): `Kn` or `Kt` not positive, `mu` negative, a zero normal, a
degenerate tetrahedron. Unsupported (exit 3): nodes with other than 3 DOFs. A build refuses what it cannot run,
with a message (today: with `solved`, the stages of section 3.4.9). VTKHDF recorders leave these elements out of
their cells, as OpenSees' recorder does.

### 3.4.6 `FourNodeShell` and `ThreeNodeShell` groups *(1.24)*

Shells for walls, slabs, mats and linings: OpenSees' `element ASDShellQ4 <tag> i j k l <secTag> [-local x y z]` and
`element ASDShellT3 <tag> i j k <secTag> [-local x y z]`, small displacements. Their nodes have 6 DOFs.

| Item | Shape, type | Meaning |
|---|---|---|
| attr `type` | string | `"FourNodeShell"` or `"ThreeNodeShell"` |
| attr `section` | int32 | a shell section of `/sections` (`"ElasticMembranePlate"` or, since 1.25, `"LayeredShell"`) |
| attr `local_axis` | `[3]` float64 *(optional)* | the section's x axis is this direction's part in the shell; absent: the element's default, OpenSees' (four nodes: from the middle of side 1-4 to the middle of side 2-3; three nodes: along side 1-2) |
| `tags` | `[M]` int32 | element tags |
| `connectivity` | `[M, 4]` or `[M, 3]` int32 | the nodes in order around the shell, counter-clockwise about its normal |

The mass comes from the section's `rho` and `h`, with the section's rotary inertia, which OpenSees' shells leave out
(docs/deviations.md, "Shells"). Invalid (exit 4): a shell without a positive area at every integration point (nodes not in
order around it, or on a line), a zero `local_axis`, a shell that lies across its `local_axis`.

### 3.4.7 `Cable` groups *(1.26)*

A straight piece of cable between two nodes that moves and turns without limit and carries tension only. OpenSees' `element corotTruss`
is the same bar with a stiffness of `EA` + `tension` (its tension and "tension only" come from its material).

| Item | Shape, type | Meaning |
|---|---|---|
| attr `type` | string | `"Cable"` |
| attr `EA` | float64 | axial stiffness of the unstressed cable, > 0 |
| attr `rho` | float64 | mass per length, > 0, on the translations |
| attr `compression` | uint8 *(optional, default 0)* | 1: carries compression too (a rocker link) |
| `tension` | `[1]` or `[M]` float64 *(optional, default 0)* | the force in the model's own geometry, one for the group or one per element. A piece of unstretched length L between nodes at the distance d has EA (d / L - 1): negative when it hangs loose. EA + tension must be > 0 |
| `tags` | `[M]` int64 | element tags |
| `connectivity` | `[M, 2]` int64 | nodes i and j, at different places; every node of one group has the same `ndf`, 3 or 6 |

### 3.4.8 `Link` groups *(1.26)*

OpenSees' `element twoNodeLink`: springs between two nodes, which may be at one place: bearings that slide, dampers that yield, ties.

| Item | Shape, type | Meaning |
|---|---|---|
| attr `type` | string | `"Link"` |
| `directions` | `[S]` int32 | the springs' local directions, each at most once: 1, 2, 3 displacement along the local x, y, z; 4, 5, 6 rotation about them (6-DOF nodes only) |
| `materials` | `[S]` int32 | each spring's law: a tag of `/materials/uniaxial` of type `Elastic`, `ElasticPP`, `Steel01`, `Steel02` or `Hardening`, in force and displacement (moment and rotation) |
| attr `x` | `[3]` float64 *(optional, default 1 0 0)* | the local x axis |
| attr `yp` | `[3]` float64 *(optional, default 0 1 0)* | a vector in the local x-y plane, not parallel to `x` |
| attr `position` | float64 *(optional, default 0.5)* | where the springs act, as a share of the way from node i to node j, 0 to 1 |
| `tags` | `[M]` int64 | element tags |
| `connectivity` | `[M, 2]` int64 | nodes i and j; every node of one group has the same `ndf`, 3 or 6. With 3, a displacement spring must lie along the line between the nodes, unless they are at one place |

A link has no mass and no damping of its own.

### 3.4.9 `NodeContact` groups *(1.27)*

A gap or a stop between two nodes, with friction. It has no stiffness: each step finds the forces that keep the nodes from
overlapping and, while they touch, hold them against sliding with at most `mu` times the pressure, so it does not shorten an
explicit step. OpenSees has no counterpart.

| Item | Shape, type | Meaning |
|---|---|---|
| attr `type` | string | `"NodeContact"` |
| attr `mu` | float64 *(optional, default 0)* | the friction coefficient, >= 0 |
| `tags` | `[M]` int64 | element tags |
| `connectivity` | `[M, 2]` int64 | the first and the second node, each with 3 or more DOFs (the contact acts on the first three) |
| `normals` | `[M, 3]` float64 | the contact direction, from the first node to the second; normalized by the reader |
| `gaps` | `[M]` float64 *(optional)* | how far the nodes can close along the normal before they touch, >= 0; absent: their distance along it |

Invalid (exit 4): a negative `mu` or gap, a zero normal, a second node behind the first one along the normal when `gaps` is absent.
Contacts solved in the step (these and `EmbeddedNodeContact` with `solved`) run in `gravity` steps, static ones solved by relaxation
and explicit ones with ExplicitDifference; implicit stages, static ones solved by Newton and CentralDifference are unsupported
(exit 3). An impact takes a little energy out of the motion, which the run's summary
reports. VTKHDF recorders leave these elements out of their cells.

### 3.5 `/mass` *(optional)*

One row per nonzero nodal mass DOF (`mass <node> m1 m2 ...`).

| Dataset | Shape, type |
|---|---|
| `node` | `[K]` int32 |
| `dof` | `[K]` int32 (1-based) |
| `value` | `[K]` float64 |

Femora source: `point_data["Mass"]`. Absent when every nodal mass is zero (the soil
column's case).

### 3.6 `/constraints`

Both use one row per DOF, so any number of DOFs per node needs no padding.

`/constraints/sp/fix` *(optional)*: `fix <node> <flags...>` becomes one row per flag that is 1.

| Dataset | Shape, type |
|---|---|
| `node` | `[K]` int32 |
| `dof` | `[K]` int32 (1-based) |

`/constraints/mp/equal_dof` *(optional)*: `equalDOF <retained> <constrained> <dofs...>`
becomes one row per DOF.

| Dataset | Shape, type | Meaning |
|---|---|---|
| `retained` | `[K]` int32 | retained node |
| `constrained` | `[K]` int32 | constrained node |
| `dof` | `[K]` int32 | 1-based; the same DOF on both nodes, as in OpenSees |
| `command` | `[K]` int32 *(optional, since 0.2)* | index of the `equalDOF` command the row comes from: rows with the same value are one command (one OpenSees MP constraint), and commands are numbered in the order they appear in the Tcl file, from 0. All rows of one command have the same retained and constrained node. Absent: each (retained, constrained) pair is one command, which is how Femora writes them |

The laminar boundary is not a separate item: `laminar_boundary()` emits plain equalDOF
pairs (first node at each elevation retained, the others constrained), so it arrives here.

Rules checked by the reader: every node exists; `dof <= ndf` of each node involved;
no duplicate rows; the rows of one `command` share their retained and constrained node.

Rules checked when the model is compiled (`docs/deviations.md`, "Constraint handling"):
a joined group with a fixed DOF is fixed as a whole, and four patterns that OpenSees'
Transformation handler silently mishandles are refused with a message saying what is wrong
and how to fix the model: a node named by more than one `equalDOF` command, a chain through
a constrained node with a larger tag, a partial chain, and a fix on a constrained DOF whose
retained DOF is free. Chains in ascending tag order over all DOFs are accepted.

### 3.6.1 `/interfaces/piles/<index>` *(optional, 1.12)*

One group per pile-soil interface (Femora's `EmbeddedBeamSolidInterface` written for FemoraX):
OpenSees' `EmbeddedBeamInterfaceP` between the piles' beam elements and the soil bricks around them, in
exact form (docs/design.md, "The pile interface"). FemoraX places OpenSees' points on the piles (`n_peri`
around and `n_long` along each beam element; Femora's 8 and 10 by default), forms OpenSees' tie and holds it exactly, without a penalty: each
beam DOF of the interface follows the soil, the pile's mass going with the soil it follows. The file names
the parts only. Until 2026-11-29 this group meant FemoraX's measured spring (decided with the user to change
its meaning; the format is unchanged, so the version stays 1.12); the spring is now a developer option
(`FEMORAX_PILE_SPRING=1`).

| name | kind | type | meaning |
|---|---|---|---|
| `radius` | attr | float64 > 0 | the piles' outer radius |
| `elements` | dataset | int32 [M] | tags of the `dispBeamColumn` / `forceBeamColumn` elements of the interface's piles; each connected chain of them is one pile |
| `bricks` | dataset, optional | int32 [B] | tags of the `stdBrick` / `SSPbrick` elements the piles may lie in; absent: every brick of the model |
| `name` | attr, optional | string | for messages |
| `n_peri` | attr, optional (1.15) | int32 ≥ 3 | points around the pile in each ring (OpenSees' `-nP`, Femora's `n_peri`); default 8 |
| `n_long` | attr, optional (1.15) | int32 ≥ 1 | rings of points along each beam element (OpenSees' `-nL`, Femora's `n_long`); default 10 |

Rules (invalid, exit 4): an element that does not exist, is not a beam, appears twice or is in two
interfaces; a radius that is not positive; a brick tag that does not exist or is not a brick; `n_peri` < 3 or
`n_long` < 1. Another
group under `/interfaces` is unsupported (exit 3). Found when the run sets the interface up
(unsupported, the run stops with a message): an interface element that is not a dispBeamColumn or
forceBeamColumn; no point of the piles in a brick. A beam DOF that is fixed keeps its fix and its own tie condition is dropped (a
pile tip on a fixed base; docs/deviations.md). Advice (warnings, not errors): bricks wider than 1.5 pile
diameters or a brick touching more than 3 pile nodes (OpenSees' tie then locks: the pile too stiff, its
moments zig-zag from element to element); beams without a mass of their own (in explicit stages the stable
step does not cover them through the tie). Femora's OpenSees-only options (`penalty_param`, `g_penalty`,
`scale_start`, `scale_end`, `selection_margin`, `shape` other than circle) are not written for FemoraX: the
tie is exact. `n_peri` and `n_long` are written (1.15); without them FemoraX uses Femora's defaults of 8 and 10. The interface is bonded:
no slip or gap.

### 3.7 `/damping/rayleigh/<index>` *(optional)*

Rayleigh damping per element region, as Femora writes
`region <tag> -ele <tags...> -rayleigh alphaM betaK betaKinit betaKcomm`. Children are
ordered (`000000`, `000001`, ...) in the order the `region` commands appear in the Tcl
file. `frequency_rayleigh` is exported with its computed `alphaM` and `betaK` and zeros for
the other two. Femora's region tag and the damping's `user_name` may be kept as
`femora_tag` / `femora_name` metadata.

| Item | Shape, type | Meaning |
|---|---|---|
| attr `alphaM`, `betaK`, `betaKinit`, `betaKcomm` | float64 | coefficients |
| `elements` | `[M]` int32 | element tags in the region |
| `nodes` | `[K]` int32 *(optional, 1.9)* | node tags whose nodal masses take the region's `alphaM` too (below) |

Element damping force, as OpenSees `Element::getRayleighDampingForces`:
`alphaM*M*v + (betaK*K_current + betaKinit*K_initial + betaKcomm*K_committed)*v`, with the
element's own mass matrix (lumped or consistent). An element in no region has no damping.
Nodal masses (`/mass`) are damped by `alphaM` too: as OpenSees' `region -ele` puts the
elements' nodes in the region, each node takes the `alphaM` of the last region (file order)
that holds one of its elements, and its nodal mass gets the damping force `alphaM m v`. The
reader warns when a node with a nodal mass lies in regions with different `alphaM`.
An element in several regions takes the coefficients of the last region in file order,
matching OpenSees, where the last `region` command wins. The reader prints a warning that
names the regions and the number of elements affected.

**Nodes of a region** *(1.9)*: the optional `nodes` dataset names nodes whose nodal masses are
damped by the region's `alphaM` besides the nodes of its elements (OpenSees' `region -node`). It
is for masses on nodes that no element touches: a floor mass on a rigid diaphragm's master node.
OpenSees' global `rayleigh alphaM betaK betaKinit betaKcomm` command is one region with every
element and every node. A node named here takes this region's `alphaM` as if one of the region's
elements held it (the last region in file order wins); each tag exists and appears once.

Not in v0: damping types other than Rayleigh and Uniform (3.7.1).

### 3.7.1 `/damping/uniform/<index>` *(optional, 0.7)*

Uniform (frequency-independent) damping per element region, as Femora writes
`damping Uniform <tag> <ratio> <freq1> <freq2> [-activateTime Ta] [-deactivateTime Td]
[-fact tsTag]` and attaches it with `region <tag> -ele <tags...> -damp <tag>`. One child per
region command that names a Uniform damping, ordered like `/damping/rayleigh`. Femora's
region and damping tags may be kept as `femora_tag` / `femora_name` metadata.

| Item | Shape, type | Meaning |
|---|---|---|
| attr `ratio` | float64 | damping ratio over the band (> 0); Femora's `dampingRatio` (OpenSees' class works with twice it) |
| attr `freq1`, `freq2` | float64 | the band in Hz, 0 < `freq1` < `freq2` |
| attr `activate_time`, `deactivate_time` | float64, optional | the damping acts for `activate_time` < t < `deactivate_time` (defaults 0 and 1e20, as OpenSees); `activate_time` < `deactivate_time` |
| attr `factor_series` | int32, optional | `-fact`: a time series whose value scales the damping; must exist. FemoraX refuses it as unsupported until implemented |
| attr `fit` | string, optional | `"femorax"` (default) or `"opensees"`: how the filter weights are fitted (docs/design.md, docs/deviations.md) |
| attr `ratio_volume` | float64, optional (1.13) | Femora's `-volume`: the damping ratio of the mean stress of solid elements (>= 0); without it, `ratio` |
| attr `ratio_shear` | float64, optional (1.13) | Femora's `-shear`: the damping ratio of the deviatoric stress of solid elements (>= 0); without it, `ratio` |
| `elements` | `[M]` int32 | element tags in the region |

With `fit = "femorax"` the measured damping ratio is `ratio` within 5 % over the band and the
stiffness at `sqrt(freq1 freq2)` is the specified one; `"opensees"` reproduces OpenSees'
filters (the damping falls off towards `freq2` and the response stiffens). An element in
several Uniform regions takes the last one in file order, as in OpenSees (the reader warns);
an element may be in a Rayleigh region and a Uniform region at once, and gets both. Every
element type FemoraX supports is damped, SSPbrick included (OpenSees leaves SSPbrick
undamped: docs/deviations.md).

**Per-group ratios** (1.13; FemoraX only: Femora's OpenSees export leaves `-volume` and `-shear`
out with a warning, OpenSees having one ratio): with either attribute, a solid element filters its
mean stress at `ratio_volume` and its deviatoric stress at `ratio_shear`, each with its own fit;
`ratio` keeps the band's other uses and any group not given. A ratio of 0 leaves that group
undamped. For a medium given as S- and P-wave damping (`xi_s`, `xi_p`, as SW4's),
`ratio_shear = xi_s` and `ratio_volume = (M xi_p - 4/3 G xi_s) / K` with G = rho Vs^2,
M = rho Vp^2, K = M - 4G/3. A region that gives group ratios to beams, braces or shells is unsupported
(exit 3) until their groups (`-axial`, `-bending`, `-torsion`; `-membrane`, `-bending`, `-transverse_shear`) are built.

### 3.8 `/time_series/<tag>` *(optional)*

| Item | Shape, type | Meaning |
|---|---|---|
| attr `type` | string | `"Path"` |
| attr `factor` | float64 | `-factor` (default 1.0) |
| attr `dt` | float64 | uniform spacing (`-dt`); exactly one of `dt` or dataset `time` |
| `time` | `[K]` float64 | non-uniform times (`-time` / `-fileTime`) |
| `values` | `[K]` float64 | values (`-values` / `-filePath`), stored inline |
| attr `use_last` | uint8 *(optional)* | `-useLast` |
| attr `prepend_zero` | uint8 *(optional)* | `-prependZero` |

OpenSees uses two classes here: `PathSeries` (uniform `dt`) and `PathTimeSeries` (`time`
array). FemoraX ports both, with their interpolation and end-of-record behaviour.

**Constant and Linear** *(1.8)*: `timeSeries Constant <tag> [-factor f]` (the value `f` at every
time) and `timeSeries Linear <tag> [-factor f]` (the value `f t`): attr `type` = `"Constant"` or
`"Linear"`, attr `factor` float64 *(optional, default 1)*, no datasets. They serve Plain patterns
(which take Path series too); a UniformExcitation needs a Path series.

### 3.9 `/patterns/<tag>` *(optional)*

Defining a pattern here does not activate it; a `pattern` step in `/process` does, at that
point in the timeline (Femora's `process.add_step(pattern)`).

| Attribute | Type | Meaning |
|---|---|---|
| `type` | string | `"UniformExcitation"` |
| `dof` | int32 | direction, 1-based |
| `accel` | int32 | time series tag (`-accel`) |
| `vel0` | float64 *(optional)* | `-vel0` |
| `factor` | float64 *(optional)* | `-fact` |

Effective load `-M * r * factor * a_g(t)` through each element's mass, as OpenSees'
`addInertiaLoadToUnbalance`, plus nodal masses from `/mass`. Responses are relative to the
ground, as in OpenSees.

**Plain** *(1.8)*: `pattern Plain <tag> <tsTag> [-fact f] { load <node> v1 v2 ... }`: nodal loads.

| Item | Shape, type | Meaning |
|---|---|---|
| attr `type` | string | `"Plain"` |
| attr `time_series` | int32 | a time series: Constant, Linear or Path (a Path series since FemoraX's reader of 1.20; the file format is unchanged) |
| attr `factor` | float64 *(optional, default 1)* | `-fact` |
| `node` | `[K]` int32 *(optional since 1.11 when the pattern has element loads)* | the loaded node of each row |
| `dof` | `[K]` int32 *(as `node`)* | its DOF, 1-based, within the node's `ndf` |
| `value` | `[K]` float64 *(as `node`)* | the reference load at that DOF |
| `element_loads/<index>` | groups *(optional, 1.11)* | element loads on beams, one group per `eleLoad` command (below) |

One row per loaded DOF, the layout of `/mass`: a `load` command becomes one row per non-zero
component; a DOF may appear more than once and the values add. The applied force is
`factor x series(t) x value` (in a Static stage `t` is LoadControl's load factor). A `load_const`
step holds every active Plain pattern at its load factor of that moment from then on, as
OpenSees' `loadConst`. A load on a fixed DOF is ignored; a load on a constrained DOF acts on its
retained DOFs with the constraint's weights (OpenSees' Transformation handler).

**Element loads** *(1.11)*: `eleLoad -ele <tags> -type -beamUniform Wy Wz [Wx]` and
`eleLoad -ele <tags> -type -beamPoint Py Pz xL [Px]`, in the member's local axes, on
`dispBeamColumn` and `forceBeamColumn` elements (another element type is unsupported). Each
`element_loads/<index>` group (the indices order the commands):

| Item | Shape, type | Meaning |
|---|---|---|
| attr `type` | string | `"beamUniform"` or `"beamPoint"` |
| `elements` | `[M]` int32 | the loaded element tags, each once |
| attr `Wy` | float64 | beamUniform: force per length along local y |
| attr `Wz`, `Wx` | float64 *(optional, default 0)* | beamUniform: along local z, and along the member (x) |
| attr `Py` | float64 | beamPoint: force along local y |
| attr `xL` | float64 | beamPoint: the position from node i as a fraction of the length, 0 to 1 |
| attr `Pz`, `Px` | float64 *(optional, default 0)* | beamPoint: along local z, and along the member |

The loads are scaled by `factor x series(t)` and held by `load_const` as the pattern's nodal
loads. A pattern may have nodal loads, element loads or both. Limits of this build, each refused
with a message: at most four patterns with element loads; an element's loads from one pattern
(its uniform loads add up); one `beamPoint` load per element; no element loads with local time
stepping.

**H5DRM** *(since 0.6; its meaning changed in 1.0)*: `pattern H5DRM <tag> "<file>" <factor> <crdScale> <distanceTolerance>
<doCoordinateTransformation> <T00> ... <T22> <x00> <x01> <x02>`, Femora's
`model.pattern.h5drm`.

| Item | Shape, type | Meaning |
|---|---|---|
| attr `type` | string | `"H5DRM"` |
| attr `file` | string | the DRM file (OpenSees' H5DRM layout: `DRM_Data/xyz`, `internal`, `data_location`, `displacement`, `acceleration`, `DRM_Metadata/dt`, `tstart`, `tend`, optional `drmbox_x0` (the origin when absent) and `drmbox_*min`/`max` (the stations' bounding box when absent)); FemoraX also reads `DRM_Data/mix` in place of `data_location`, below; a relative path is relative to the model file's folder. It must exist when the model is read |
| attr `factor` | float64 | `<factor>` |
| attr `crd_scale` | float64 | `<crdScale>`, finite and non-zero |
| attr `distance_tolerance` | float64 | `<distanceTolerance>`, positive: a mesh node matches the nearest DRM station closer than this |
| attr `do_coordinate_transformation` | int32 | 0 or 1 |
| `transform` | `[3, 3]` float64 *(required when the transformation is on)* | `T` (row-major `T00 T01 T02 / T10 ...`) |
| `origin` | `[3]` float64 *(required when the transformation is on)* | `x0` |

**The DRM file's frame (1.0).** The file's stations and its motions are in one frame, and
FemoraX reads both as they are: the z component is the z of the stations' frame (no flip;
OpenSees negates every z motion it reads, so a file made for OpenSees has its z motion
negated and must be converted). With the transformation on, each station `x` is placed at
`T (crd_scale (x - drmbox_x0)) + x0`, as OpenSees does, and each motion vector `u`
(displacement, acceleration, and the velocity derived from them) becomes `T u` (OpenSees
never turns the motions); `crd_scale` scales coordinates only. The DRM elements are the elements all of whose nodes match a station; each
one with both boundary (`internal`) and exterior nodes receives the effective forces
`-M_be a_e - K_be u_e` (boundary nodes) and `M_eb a_b + K_eb u_b` (exterior nodes), with the
motion interpolated linearly in time between the file's samples (OpenSees
`H5DRMLoadPattern::CalculateBoundaryForces`). The DRM layer must stay linear: FemoraX refuses
DRM elements whose material has history state.

**`DRM_Data/mix`** *(optional, FemoraX only, in the DRM file)*: the motions of a few places, from which every station's
motion is mixed. A large model has millions of stations and its waves need far fewer (docs/design.md, "DRM motions from
a few places"). `displacement` and `acceleration` (and `velocity`) then have any number of rows, three (x, y, z) for each
place, and the motion of station s is the sum over its terms k = `start[s]` .. `start[s + 1]` - 1 of `weight[k]` times the
rows `row[k]`, `row[k]` + 1, `row[k]` + 2. A file has `mix` or `data_location`; with both, `mix` is used.

| Item | Shape, type | Meaning |
|---|---|---|
| `mix/start` | `[S + 1]` int64 | the first term of each of the S stations, rising; every station has at least one |
| `mix/row` | `[K]` int32 | the first row of the term's place |
| `mix/weight` | `[K]` float64 | its weight, finite |

### 3.10 `/recorders/<name>` *(optional)*

Like patterns, a recorder starts recording when a `recorder` step in `/process` activates
it. `<name>` is any unique string chosen by the exporter.

**Node recorder** (`recorder Node`):

| Item | Shape, type | Meaning |
|---|---|---|
| attr `type` | string | `"Node"` |
| attr `file` | string | `-file`; plain text in OpenSees' exact layout (large output belongs in VTKHDF) |
| attr `response` | string | `"disp"`, `"vel"` or `"accel"` |
| attr `time` | uint8 *(optional)* | `-time`: first column is the time |
| attr `dT` | float64 *(optional)* | `-dT` |
| attr `precision` | int32 *(optional)* | `-precision` (OpenSees default 6) |
| attr `close_on_write` | uint8 *(optional)* | `-closeOnWrite` |
| `nodes` | `[K]` int32 | `-node` (a `-nodeRange` is expanded by the exporter) |
| `dofs` | `[D]` int32 | `-dof` |
| `time_series` | `[D]` int32 *(optional)* | `-timeSeries`, one per DOF, for absolute response |

**VTKHDF recorder** (`recorder vtkhdf`):

| Item | Shape, type | Meaning |
|---|---|---|
| attr `type` | string | `"VTKHDF"` |
| attr `file` | string | file name as Femora writes it (with `$pid`) |
| attr `dT` | float64 *(optional)* | `-dT` |
| attr `rTolDt` | float64 *(optional)* | `-rTolDt` |
| attr `responses` | string | space-separated; any of `disp vel accel` (node data) and, since 0.4, `stress3D6 strain3D6` (element data: each element's stress or strain averaged over its integration points, as OpenSees' `stress3D6` / `strain3D6` element responses) and, since 1.10, `force3D localForce3D` (element data, 12 values per element: the end forces and moments of `dispBeamColumn`, `forceBeamColumn` and `trussSection` elements, as OpenSees' `force` and `localForce` responses; see below) and, since 1.24, `shellForce8` (element data, 8 values per element: the section forces of shells; see below) |
| `elements` | `[M]` int32 *(optional, since 0.1)* | record only these elements (and their nodes), in this order; no tag twice |
| attr `region` | string *(optional, since 1.18)* | the name of a `/regions/<name>` group: record its elements and their nodes; with `elements`, the union of the two. Before 1.18 an (int32) `region` is rejected as unsupported |
| `nodes` | `[K]` int32 *(optional, since 1.18)* | stations: record only these nodes, as points, each with a single-point cell (`VTK_VERTEX`). Node responses only (`disp vel accel`); not together with `elements` or `region`; no tag twice |

**Member forces (since 1.10).** `force3D`: the element's 12 end forces in global axes, node i
then node j, each `Fx Fy Fz Mx My Mz` (OpenSees' `force`: the resisting force, without damping
and inertia forces). `localForce3D`: the same in the member's local axes, each end
`N Vy Vz T My Mz` (OpenSees' `localForce`). A `trussSection` element fills the three forces of
each end and leaves the moments zero, on 3-DOF and 6-DOF nodes alike (its local force: `-P` and
`P` in the first slot of each end). Cables and links *(1.26)*: as for the other members, 12 values per
element (nodes with 3 DOFs: the moments zero). Written as `CellData/force3D` and `CellData/localForce3D`,
`[steps * elements, 12]`. An element type without the response has zeros: solid elements in
`force3D` / `localForce3D`, members in `stress3D6` / `strain3D6`.

**Shell forces (since 1.24).** `shellForce8`: `N11 N22 N12 M11 M22 M12 Q13 Q23`, forces and moments per length in the
section's axes with OpenSees' signs, the average over the element's integration points, without damping forces. Written as
`CellData/shellForce8`, `[steps * elements, 8]`; zeros for elements that are not shells.

**What a VTKHDF recorder records (1.18).** None of `elements`, `region`, `nodes`: the whole model, its cells in
ascending tag order. `elements` alone: those elements, their cells in the list's order (OpenSees' `-ele`). `region`
(with or without `elements`): the region's elements and the listed ones, their cells in ascending tag order. `nodes`:
the listed nodes; the cells are one `VTK_VERTEX` a node, in the list's order, and each cell's `eleTags` entry is its
node's tag. In every case the points are the recorded cells' nodes (every node for the whole model) in ascending tag
order, with their tags in `nodeTags`; `nodeTags` and `eleTags` are `int32`, or `int64` when a tag passes `int32`.
Invalid (exit 4): an unknown region, a node or element that does not exist, a tag listed twice, an element response
with `nodes`, `nodes` together with `elements` or `region`.

The output layout follows OpenSees' `VTKHDF_Recorder.cpp`, so `femora.results` reads it
unchanged.

### 3.11 `/process/<index>`

The ordered timeline, one child group per step, in Femora `process.add_step` order. Every
step has attrs `kind` (string) and `label` (string, *optional*, Femora's description).

| `kind` | Other attributes | Meaning |
|---|---|---|
| `analysis` | see below | run a transient analysis stage |
| `pattern` | `tag` int32 | activate `/patterns/<tag>` |
| `recorder` | `name` string | activate `/recorders/<name>` |
| `set_time` | `time` float64 | `setTime` |
| `load_const` | `time` float64 *(optional)* | `loadConst [-time t]` (1b) |
| `wipe_analysis` | | `wipeAnalysis` (no effect on state) |
| `update_material_stage` *(since 0.4)* | `stage` int32 (0 elastic, 1 plastic); dataset `materials` `[K]` int32 | `updateMaterialStage -material <tag> -stage <stage>` for each listed material, in order (Femora's `update_material_stage_to_elastic` / `_to_plastic` actions list every stage-capable material). Each tag must name a PressureDependMultiYield or PressureIndependMultiYield material (since 1.22 also DruckerPrager, J2CyclicBoundingSurface, PressureDependMultiYield02, PressureDependMultiYield03, ManzariDafalias), at most once |
| `activate`, `deactivate` *(since 1.16)* | `region` string *(optional)*: a `/regions` name; dataset `elements` `[K]` int32 *(optional)*: element tags | Staged construction (section 3.12): the elements named, the union of the region and the tags, at least one, are activated or deactivated |
| `gravity`, `static`, `dynamic` *(since 1.17)* | section 3.11.1 | stages by purpose: what the stage is for, FemoraX choosing how |

`analysis` step attributes:

| Attribute | Type | Meaning |
|---|---|---|
| `name` | string | Femora analysis name |
| `analysis_type` | string | `"Transient"`, or `"Static"` *(since 0.3)* |
| `dt` | float64 | step size (Transient only) |
| `num_steps` | int32 | Transient: exactly one of `num_steps` or `final_time`; Static: required (`analyze num_steps`) |
| `final_time` | float64 | step while `time < final_time`, exactly as Femora's `while {[getTime] < final_time}` loop. Time advances by adding `dt` to the domain time in double precision at each step, in the same place and order as the OpenSees integrator, so the number of steps and the time stamps match OpenSees bit for bit |
| `integrator` | string | Transient: `"ExplicitDifference"`, `"CentralDifference"` or `"Newmark"`; Static: `"LoadControl"` *(since 0.3)* |
| `gamma`, `beta` | float64 | Newmark only |
| `newmark_form` | string *(optional)* | Newmark `-form`: `"D"` (default), `"V"`, `"A"` |
| `load_increment` | float64 | LoadControl only *(since 0.3)*: `integrator LoadControl <incr>` |
| `num_iter` | int32 *(optional)* | LoadControl `<numIter>` (default 1) |
| `min_increment`, `max_increment` | float64 *(optional)* | LoadControl `<minIncr> <maxIncr>` (default: `load_increment`) |
| `algorithm` | string | `"Linear"` (required for the explicit integrators), `"Newton"` or `"ModifiedNewton"` *(since 0.3)* |
| `modified_newton_initial`, `modified_newton_factor_once` | uint8 *(optional, since 0.3)* | ModifiedNewton `-initial`, `-factoronce`. As OpenSees, matrix-free: the stored Gauss-point tangent (and the preconditioner built from it) is formed once per step after the first unbalance; `-initial` puts the initial stiffness in the stiffness term; `-factoronce` keeps the tangent across steps until a step fails its convergence test or the step size changes (Femora issues the algorithm again then) |
| `constraint_handler` | string | `"Transformation"`; `"Plain"` only when there are no MP constraints |
| `numberer` | string | recorded, ignored (FemoraX numbers its own equations) |
| `system` | string | recorded, ignored (explicit: lumped diagonal; 1b: Eigen) |
| `test_type` | string *(optional)* | `"NormUnbalance"`, `"NormDispIncr"`, `"EnergyIncr"` (1b) |
| `test_tol` | float64 *(optional)* | |
| `test_max_iter` | int32 *(optional)* | |
| `max_retries`, `num_sublevels`, `num_substeps` | int32 *(optional; defined since 0.5)* | Femora's retry and substep recovery, below |
| `initialize` | uint8 *(optional)* | `initialize` after `analysis` |
| `allow_unstable_dt` | uint8 *(optional)* | FemoraX only: warn instead of stop when `dt` exceeds the stable step |
| `solver_tolerance` | float64 *(optional, since 0.3)* | FemoraX only: relative tolerance of each Krylov solve, in (0, 1). Absent: FemoraX chooses (1e-12) |
| `solver_max_iterations` | int32 *(optional, since 0.3)* | FemoraX only: maximum Krylov iterations per solve. Absent: FemoraX chooses (the number of equations, between 200 and 10000) |
| `preconditioner` | string *(optional, since 0.3)* | FemoraX only: `"auto"` (default: FemoraX chooses; Jacobi today) or `"jacobi"`. The solver itself (CG or GMRES) follows from the declared tangent symmetry and is never chosen in the file |
| `solution` | string *(optional, since 1.14; Static only)* | FemoraX only: `"krylov"` (the default: a Newton-type algorithm with the matrix-free Krylov solve) or `"relaxation"` (each load step solved by dynamic relaxation; the algorithm, test and solver attributes are then unused) |
| `relaxation_tolerance` | float64 *(optional, since 1.14)* | > 0, default 1e-5: the largest unbalanced force over the largest applied force at convergence |
| `relaxation_damping` | float64 *(optional, since 1.14)* | 0 < alpha < 1, default 0.8: the local damping coefficient |
| `relaxation_max_steps` | int32 *(optional, since 1.14)* | > 0, default 1,000,000: the pseudo-time steps per load step |

The relaxation attributes are FemoraX-only (Femora's OpenSees export writes the static stage as
before, with a warning). They are invalid on a Transient analysis, and the three settings are
invalid unless `solution` is `"relaxation"`.

Femora's retry and substep recovery (defined in 0.5; the three attributes exist since 0.0
and keep this meaning in every 0.x file). An implicit step fails when its convergence test
is not met within `test_max_iter` iterations or a linear solve fails. A failed step goes
back to the committed state and time (and the solver's initial guess) and:

1. is retried at the same size, up to `max_retries` times (absent: 0);
2. then, in Transient stages while its level is below `num_sublevels` (absent: no
   substeps), is replaced by `num_substeps` steps of `dt / num_substeps` one level down,
   each committed and recorded and each with the same recovery; the domain time adds each
   substep's size in double precision, as OpenSees does;
3. else stops the run, naming the step, the time and the last failure.

Rules (Femora's own): `max_retries >= 0`; `num_sublevels` and `num_substeps` together,
`num_sublevels >= 1`, `num_substeps >= 2`, Transient stages only. Static stages retry only
(LoadControl rescales its increment by the failed attempt's iterations, as OpenSees does).
Explicit stages ignore all three: a Linear explicit step never fails. A retry differs from
the failed attempt only through the tangent: with ModifiedNewton -factoronce it is formed
afresh (as OpenSees resets factorOnce after a failed test); with Newton, or ModifiedNewton
per step, a retry repeats the attempt. The stage summary counts retries and substepped
steps.

Users and exporters need not set any of the three solver attributes: absent, FemoraX chooses. They exist for
studies and for cases where the automatic choice needs overriding.

Rules for explicit stages (decided for milestone 1a):

- Explicit stages use every element's lumped mass. An element that asks for a consistent mass (stdBrick without
  `lumped`, a beam or truss with `consistent_mass`) is lumped for them; implicit and static stages keep its consistent
  mass (since 2026-12-17; before, such models were rejected in explicit stages; docs/deviations.md: OpenSees would
  solve with the full mass matrix).
- `CentralDifference`: `betaK = betaKinit = betaKcomm = 0` in every damping
  region, so the OpenSees system matrix `M/dt^2 + C/(2*dt)` is diagonal. Anything else is
  rejected until 1b adds the solver.
- At the start of each explicit stage, `dt` is checked against the stable step, including
  stiffness-proportional damping (`docs/design.md`, "Stable time step"). With a history
  material (PressureDependMultiYield), it is checked again every 100 steps, because the
  soil stiffens with confinement; `allow_unstable_dt` turns either stop into a warning.

#### 3.11.1 Stages by purpose *(1.17)*

A purpose step says what a stage is for; each backend decides how (docs/design.md, "Stages by purpose"). The detailed
`analysis` steps stay: they are the expert's path, and FemoraX reads both.

| `kind` | Attributes | Meaning |
|---|---|---|
| `gravity` | `plastic` uint8 *(optional, 1)*; `tolerance` float64 *(optional, 1e-5)* | Brings the model to rest under the loads active at this point (element body forces and the active patterns), then holds them (`loadConst`) and sets the time to 0. With `plastic` = 1, materials with an elastic stage that are still elastic are balanced first, then switched to their own law and balanced again. FemoraX balances by dynamic relaxation; `tolerance` is the largest unbalanced force over the largest applied force |
| `static` | `steps` int32 > 0; `solution` string *(optional: `"newton"` (default) or `"relaxation"`)*; `tolerance` float64 *(optional, since 1.19: 1e-8 with Newton, 1e-5 with relaxation)* | Applies loads in `steps` equal steps: pseudo-time from t to t + 1, the patterns following their own time series (LoadControl at 1 / `steps`); loads held before stay; the loads are held after it. `tolerance` is the largest unbalanced force over the largest force applied so far at which a load step has converged |
| `dynamic` | `final_time` float64; `scheme` string *(optional: `"explicit"` (default) or `"implicit"`)*; `dt` float64 *(required for implicit)*; `safety` float64 *(optional, 0.9)* | Runs from the current time to `final_time`. Explicit: ExplicitDifference at `safety` times the stable step FemoraX computes; implicit: Newmark (average acceleration) with Newton, at `dt` |

Rules checked by the reader: `plastic` is 0 or 1; `tolerance` in (0, 1) (on `static` only in 1.19 files and later); `steps` > 0; `final_time` finite; `dt` > 0, and
only with the implicit scheme; `safety` in (0, 1], and only with the explicit scheme. Checked when the step runs:
`final_time` after the current time. An explicit `dynamic` step uses every element's lumped mass, as the explicit
`analysis` steps do (an element that asks for a consistent mass is lumped for it).

How FemoraX runs them (`src/io/purpose_stages.hpp`):

- `gravity`: the velocities and accelerations set to zero; one load step by dynamic relaxation (the pseudo-time from t
  to t + 1, so a pattern on a `Linear` series reaches its full value); with `plastic`, the materials with an elastic
  stage still elastic switched to their own law and a second balance at the same loads; then `loadConst` and the time
  0. Dynamic relaxation's other settings are its defaults (section 3.11).
- `static`: `steps` LoadControl steps of 1 / `steps`, each by Newton with the matrix-free Krylov solve or by dynamic
  relaxation at the step's `tolerance` (default 1e-5); then `loadConst` (the time stays at t + 1). Newton's test is
  FemoraX's own: the largest unbalanced force at most `tolerance` (default 1e-8) times the largest unbalanced force at the start of a step so far in the run (the
  measure dynamic relaxation converges on), in at most 25 iterations.
- `dynamic`, explicit: ExplicitDifference in equal steps of at most `safety` times the stable step at the start of the
  stage, ending at `final_time`. When the periodic re-check finds the stable step lower (a material stiffening), the
  rest of the stage takes equal steps of at most `safety` times the new stable step (the velocity bridging the two
  steps with their mean).
- `dynamic`, implicit: Newmark with gamma 1/2 and beta 1/4 (form D) and Newton in equal steps of at most `dt` ending at
  `final_time`, with the test above; a step that fails is split into 4 substeps, up to 3 levels.

---

`/constraints/mp/rigid_link` *(optional, 1.2)*: `rigidLink beam|bar <master> <slave>`, one row
per command. `beam` (OpenSees RigidBeam): the slave follows the master rigidly,
`u_s = u_m + theta_m x (x_s - x_m)`, `theta_s = theta_m`; both nodes 6 DOFs. `bar` (RigidRod):
equal translations; both nodes 3 DOFs or more.

| Dataset | Shape, type | Meaning |
|---|---|---|
| `master` | `[K]` int32 | retained node |
| `slave` | `[K]` int32 | constrained node |
| `type` | `[K]` int32 | 1 = beam, 2 = bar |

`/constraints/mp/rigid_diaphragm/<index>` *(optional, 1.2)*: `rigidDiaphragm <perp> <master>
<slaves...>`, one group per command (`<index>` zero-padded, file order). The two in-plane
translations and the rotation about `perp` of each slave follow the master rigidly; all nodes
6 DOFs.

| Item | Kind, type | Meaning |
|---|---|---|
| `perp` | attr int32 | 1, 2 or 3: the axis normal to the diaphragm's plane |
| `master` | attr int32 (or int64, since 1.18) | retained node |
| `slaves` | dataset `[S]` int32 | constrained nodes, at least one |

`/constraints/mp/embedded_node` *(optional, 1.2)*: a node tied exactly to the solid it sits in
(Femora's embedded node; OpenSees' `ASDEmbeddedNodeElement` ties it with a penalty instead,
docs/deviations.md). Its translations are the host's shape functions at the node; with `rot`
its rotations are half the curl of the host's displacement there.

| Dataset | Shape, type | Meaning |
|---|---|---|
| `node` | `[K]` int32 | the embedded node (3 DOFs or more; 6 with `rot`) |
| `host` | `[K]` int32 | the element it sits in (an 8-node brick so far), or -1 for `corners` |
| `rot` | `[K]` int32 | 0 or 1: tie the rotations too |
| `corners` | `[K, 4]` int32 *(optional)* | used where `host` is -1: four nodes spanning a tetrahedron around the node (OpenSees' corners), whose barycentric coordinates are the weights |

Rules checked by the reader: every node and host element exists; a `beam` link's and a
diaphragm's nodes have 6 DOFs; `perp` is 1, 2 or 3; no node is tied to itself; a diaphragm
has slaves; `rot` needs 6 DOFs; a node is embedded once; `host` is -1 only with `corners`.
Checked by `check_supported`: the host is a stdBrick or SSPbrick. Checked when the model is
compiled: the node lies inside its host (or its tetrahedron); a DOF constrained twice, or also
fixed or tied by equalDOF, and a cycle of constraints are refused with a message naming the
constraints; `-K`, `-KP` (OpenSees' penalty) have no counterpart, and `-p` (the pressure tie) is
not part of the schema.

### 3.12 `/regions/<name>` *(optional, 1.16)*

A named set of elements for the `activate` and `deactivate` process steps (and later for damping). The group's name is
the region's name.

| Name | Kind | Type | Meaning |
|---|---|---|---|
| `elements` | dataset | int32 `[N]` | element tags; each must exist, each at most once |
| `label` | attr, optional | string | for messages |

Meaning of the steps (docs/design.md, "Activation and deactivation"). An element named in an `activate` step is
inactive from the start until that step (unless a `deactivate` step names it first); every other element starts
active. Actions take effect between analysis stages, in process order.
- `activate` is stress-free: the element's starting shape is the current deformed shape (its displacements at the step
  are its reference), its material starts from its initial state, and its mass, weight and damping switch on.
- `deactivate` releases the forces the element carried onto what remains; its mass, weight and damping switch off. Its
  state is kept but unused; activated again, it starts afresh.
- Nodes that no active element uses are frozen (their displacement held, zero velocity and acceleration, no load). A
  node that becomes active starts at zero displacement in its own terms, with zero velocity.
- Ties (constraint rows: embedded nodes, rigid links and diaphragms, the pile interface) are held while either side is
  inactive and connect without force when both sides are active. `equalDOF` merges equations, so it always acts.

Invalid (exit 4): an unknown region or element, a step that names no element, a region with a duplicate tag.
Unsupported (exit 3): elements of an H5DRM pattern's DRM layer, FemoraX's pile spring elements. FemoraX-only
(compatibility level 3): Femora's OpenSees export writes the closest equivalent (elements created after the earlier
stages, `remove element`) and warns.

## 4. Unsupported components

The reader stops on these, naming the component and suggesting the OpenSees backend:

- any element type other than those of section 3.4, any material other than
  `ElasticIsotropic`, `PressureDependMultiYield` and `PressureIndependMultiYield` (and those
  two with `nd = 2`), any section or transformation;
- `ndm != 3`;
- other time series (`Linear`, `Constant`, `Trig`, ...), patterns (`Plain`, `MultipleSupport`),
  loads (`load`, `eleLoad`, `sp` in patterns);
- MP constraints other than equalDOF, rigidLink, rigidDiaphragm and the embedded node, node regions,
  global `rayleigh`, other damping types;
- recorders other than Node and VTKHDF, Node recorder output other than `-file`
  (`-xml`, `-binary`, `-tcp`), VTKHDF responses other than `disp vel accel stress3D6 strain3D6 force3D localForce3D shellForce8`;
- analyses other than `Transient` and `Static` (`VariableTransient`, ramped `dt_min`/`dt_max`),
  static integrators other than `LoadControl` (`DisplacementControl`, ...), other
  integrators, algorithms, handlers;
- other process actions (`remove recorders`, `remove loadPattern`, `updateParameter`,
  arbitrary Tcl from `model.actions.tcl`);
- partitioned models (`num_partitions > 1`); v0 runs one partition.

---

## 5. Example: the 1a soil column

The explicit variant of Femora's layered elastic column (5 mesh parts, 1 x 1 x 18 m,
`lumped=True`, ExplicitDifference, no gravity stage). Values abbreviated.

```
/                       schema_version=[0,1] ndm=3 generator="femora ..."
/nodes/tags             [N]           int32
/nodes/coords           [N,3]         float64
/nodes/ndf              [N]           int32   all 3
/materials/nd/1         type="ElasticIsotropic" E=377000.0 nu=0.3 rho=2.0285...
                        femora_name="dense_ottawa_lower_material"
  ... one per layer (5)
/elements/000000        type="stdBrick" material=1 body_force=[0,0,-19.9] lumped=1
/elements/000000/tags   [2]           int32
/elements/000000/connectivity [2,8]   int32
  ... one per layer (5)
/constraints/sp/fix/node, dof          base nodes x 3 DOFs
/constraints/mp/equal_dof/retained, constrained, dof     laminar ties, 3 DOFs per pair
/damping/rayleigh/000000 alphaM=... betaK=... betaKinit=0 betaKcomm=0
                        femora_tag=1 femora_name="soil_damping"
/damping/rayleigh/000000/elements [M]
/time_series/1          type="Path" factor=9.81 ; time [K], values [K]
/patterns/2             type="UniformExcitation" dof=1 accel=1
/recorders/site         type="VTKHDF" file="results/site_response$pid.vtkhdf" dT=0.01
                        responses="accel disp vel"
/process/000000         kind="pattern"  tag=2
/process/000001         kind="recorder" name="site"
/process/000002         kind="set_time" time=0.0
/process/000003         kind="analysis" name="frequency_sweep" analysis_type="Transient"
                        integrator="ExplicitDifference" algorithm="Linear"
                        constraint_handler="Transformation" dt=... final_time=50.0
```

---

## 6. Cross-validation with OpenSees

System tests run the same Femora model through both backends. The FemoraX file holds
full-precision coordinates, and the Tcl file for OpenSees is exported with enough decimals
that both see the same geometry: `export_to_tcl(decimals=30)`. Femora passes each
coordinate through Python's `round(x, decimals)` and prints the shortest repr; with 30
decimal places every coordinate with |x| >= 1e-12 comes back unchanged (checked on 200,000
random values), while 17 decimals already loses digits below |x| = 0.1. Each system test
also asserts that the coordinates in the Tcl file equal those in the FemoraX file bit for
bit. Femora's default `decimals=5` would give OpenSees rounded
coordinates and is not used for comparisons.

## 7. Decisions

Recorded at approval (2026-11-05):

1. Coordinates are full precision; comparison tests export Tcl with `decimals=30` and
   check that both files hold identical coordinates.
2. Container groups (element groups, damping regions) are named by the exporter; Femora
   tags and names are metadata only.
3. Overlapping damping regions: the last region wins, as in OpenSees, with a warning.
4. Strict validation, with `[major, minor]` versions (section 1).
5. Node recorder output is plain text in OpenSees' exact layout; large output goes to
   VTKHDF.
6. Body forces are applied as OpenSees does (constant, every step, while no `eleLoad` acts).
7. Time accumulates exactly as in OpenSees.
