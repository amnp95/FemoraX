# OpenSees issues found while building FemoraX

Issues 1-4: OpenSees TransformationConstraintHandler, four silently wrong constraint
patterns. Issue 5: Newmark with stdBrick `-lumped`. Issue 6: SSPbrick's mass and body force
on distorted elements. Issue 7: PressureDependMultiYield's global pAtm. Issues 8-12: the PML
element (all below the table). Issue 13: ASDShellQ4 with `-noeas`. Then other errors found later, without a script yet.

Standalone examples for the OpenSees developers. Each is a few nodes in 2D, every free
node held by unit springs (`zeroLength`) to its own fixed ground node, one unit load, and
a check against the displacement the constraints imply (worked out by hand in each
script). Found while building FemoraX's DOF numbering and confirmed with OpenSees at commit
`955ceb0a55f7b5764856ea82fc9a9cc7f07a1eea` (2026-10-31), built from source.

Run one with `OpenSees 1_two_mp_constraints_on_one_node.tcl`, or all with `./run.sh
[path/to/OpenSees]`. Each script prints every node's displacement and DOF equation numbers
(`nodeDOFs`), then either `correct` or a `WRONG:` line per wrong value. None of the four
produces a warning.

| # | Pattern | What OpenSees does | Where |
|---|---|---|---|
| 1 | a node constrained by two `equalDOF` commands | keeps only the first MP_Constraint that names the node; the second tie is ignored | `TransformationConstraintHandler::handle` (`constrainedNodesMP.getLocation` returns the first) |
| 2 | a chain whose intermediate node has a larger tag than the node tied to it | the node tied to it becomes fixed | `TransformationDOF_Group::doneID` runs in ascending tag order and copies the intermediate node's IDs before they are set (-1) |
| 3 | a partial chain (the inner tie covers fewer DOFs, or another order) | DOFs get connected crosswise | `doneID` indexes the retained node's transformed ID (`otherID(dof)`), whose layout is not the nodal DOF order |
| 4 | a `fix` on a DOF that an `equalDOF` constrains, retained DOF free | the fix is lost (the node moves with the retained node); the node then also reports zero displacement | `TransformationDOF_Group::addSP_Constraint` puts the -1 at `loc` = number of unconstrained DOFs below the fixed DOF, a retained-node entry that `doneID` overwrites |

### 5. Newmark with stdBrick `-lumped`

`5_newmark_lumped_brick.tcl` (3D, one brick, no constraint involved). `Brick::formInertiaTerms`
computes the residual's inertia force `M*a` with the consistent mass whatever `massType`
says; only `getMass()`, which the Newmark tangent uses, honours `-lumped`. With Newton the
analysis silently converges to the consistent-mass answer; with Linear (one solve per step)
the step solves `(c1*K + c3*M_L) dU = R(M_C)`, which is neither model, and the error grows
as `dt` shrinks (51%, 70%, 90% of the peak at dt = 0.004, 0.001, 0.00025). The same mix
appears in CentralDifference. Suggested fix: use the mass of `massType` in
`formInertiaTerms`' residual as well (`resid += mass * accel` with the assembled `mass`).

### 6. SSPbrick mass and body force on distorted elements

`6_sspbrick_distorted_mass.tcl` (3D, one element, no analysis: `eleForce` at zero
displacement). `SSPbrick::getMass` and the body force of `getResistingForce` use, at node i,
`J[0] * (1 + (J[1] xi_i + ... + J[7] + J[8] + J[9])/3 + (...)/9 + (...)/27)`: the bracket
adds 1 to terms that have units of volume (the `J[k]` are triple products of the nodal
coordinate moments). It is exact when `J[4..19]` vanish, i.e. for parallelepipeds (all
Femora grids); for other shapes the element's total mass and body force are not `rho*V`
and `b*V` (`V` = SSPbrick's own `mVol`, equal to stdBrick's volume): 0.46% off with nodes
moved by up to 13% of the edge, 2.1% at 26%. Suggested fix: integrate `N_i det J` (the
row sums of the consistent mass), or use `J[0] + (...)/3 + ...` with the bracket's terms
scaled to the same units.

### 7. PressureDependMultiYield: one global pAtm

`7_pdmy_global_patm.tcl` (one SSPbrick driven through its nodes). PressureDependMultiYield
keeps the atmospheric pressure (`pa`) in one static member that every constructor
overwrites; the surfaces are set up with each material's own value, but `isCriticalState`
reads the static at run time, so every material uses the `pa` of the last one defined.
Defining a second, unused material with another `pa` changes the first one's stress (here
by 4%, from -304.8 to -317.0 in sigma_11). Suggested fix: make `pAtm` a per-material array
like the other parameters (`pAtmx[matN]`).

`0_control_correct_patterns.tcl` shows the related patterns the handler resolves correctly
(a full chain in ascending tag order; a fixed retained node with a tied node).

Suggested fixes: warn or error on patterns 1-4; for 2-3, resolve chains to the final
retained node before building the DOF groups; for 4, either apply the fix to the retained
node's group or reject it.

## Issues 8-12: PML3DVISCOUS (`element PML`), found 2026-12-19

Files: `SRC/element/PML/PML3DVISCOUS.cpp`, `SRC/element/PML/pml_3d.f`. Issue 8 matters for every Femora model with a
PML; 9 and 10 only with mass-proportional damping in the layer; 11 and 12 are small. Only 8 has a script: the others are
plain from the code (FemoraX's comparison measures their effect, `docs/deviations.md`, "PML3DVISCOUS"). The patches are
sketches for a report, not tested builds.

### 8. PML3DVISCOUS: the Box mesh type stretches nothing

**What happens.** A PML element must know where it sits in the layer (on a side face, an edge or a corner of the box)
to know in which directions to absorb. With `Box`, OpenSees finds this by comparing the element's centre with the box.
The centre is computed in a block that is commented out (`OPS_PML3DVISCOUS`, lines 307-327, "THIS SHOULD BE DONE IN
setDomain()"), so every element is classified with the centre (0, 0, 0). For the boxes Femora writes (centred at
x = y = 0, top at z = 0) the origin is inside the box: every element gets a normal of zero and no stretching. The layer
is then plain elastic soil in the PML formulation, with only its Rayleigh damping and its fixed outer faces.

**Fix.** The block was probably commented out because `OPS_GetNodeCrd` exists for the Tcl interpreter only
(`SRC/api/elementAPI_TCL.cpp`; OpenSeesPy has none), so uncommenting it would break OpenSeesPy's link. Do what the
comment says: keep the box parameters in the element and classify it in `setDomain`, where the nodes are known.

```diff
 // PML3DVISCOUS.h: two members
+	bool   isBox;           // meshType Box: classified in setDomain
+	double boxParams[6];    // XC YC ZC L W H

 // OPS_PML3DVISCOUS: pass the box to the element instead of classifying here
-		OPS_PML3DVISCOUS_Box(boxParams, elementCenter, Xref, Normal);
+		isBox = true;   // and hand boxParams to the constructor (one more argument)

 // PML3DVISCOUS::setDomain, after the coordinates are read
+	if (isBox) {
+		double center[3] = {0.0, 0.0, 0.0};
+		for (int i = 0; i < PML3DVISCOUS_NUM_NODES; i++)
+			for (int j = 0; j < 3; j++) center[j] += coords[i * 3 + j] / PML3DVISCOUS_NUM_NODES;
+		double X[3], N[3];
+		OPS_PML3DVISCOUS_Box(boxParams, center, X, N);
+		xref = X[0]; yref = X[1]; zref = X[2];
+		nx = N[0]; ny = N[1]; nz = N[2];
+	}
```

The element's `sendSelf` / `recvSelf` must carry the two new members (or the classified `xref`, `nx`, ...) for
OpenSeesSP. Until then, writing `General` with each element's own reference point and normal (what the Box rule would
give from the element's real centre) gives the intended layer; Femora's OpenSees export does this.

**How to show it.** `8_pml_box_stretches_nothing.tcl`: one layer element defined three times at the same place (Box;
General with the reference point and normal the Box rule should give; Box with `-alphabeta 0 0`), a pulse at a top
corner, 20 Newmark steps. Box moves as the unstretched element (to 1e-15), not as the General one (-2.1e-3 against
3.0e-4 m). After the fix it prints `correct`. On a whole box: `tests/system/pml/make_pml_box.py` writes the three
variants (OpenSees' Box run 0.52 of the peak away from its General run).

### 9. PML3DVISCOUS: `int c5` truncates a term of the second time integral to zero

**What happens.** In `update` the element integrates its displacements twice in time (ubar, ubarbar) with the extended
Newmark rule. The last coefficient is declared an integer:

```cpp
    int c5 = dt * dt * dt * dt * keisi;   // line 914
```

dt^4 keisi is far below 1 for any practical step, so `c5` is always 0 and the trial acceleration's term is lost.

**Fix.** `double c5 = dt * dt * dt * dt * keisi;`

### 10. PML3DVISCOUS: `commitState` never commits ubarbar

**What happens.** `commitState` copies ubar into its committed copy ubart, but not ubarbar into ubarbart (lines
1101-1104). So ubarbart stays 0 and the second integral never accumulates: each step's ubarbar is only that step's
increment. (`revertToLastCommit` does copy ubarbar back, so the omission is not intended.)

**Fix.**

```diff
 	for (int i = 0; i < PML3DVISCOUS_NUM_DOF; i++) {
 		ubart(i) = ubar(i);
+		ubarbart(i) = ubarbar(i);
 	}
```

**Effect of 9 and 10.** ubarbar enters the force only through the matrix H = alphaM M_d, so both act only with
mass-proportional Rayleigh damping in the layer. With Femora's 10 % frequency Rayleigh damping (alphaM 0.249) they
change the response by about 1e-5 of the peak over 100-200 steps; the error grows with alphaM and with time.

### 11. PML3DVISCOUS: for m >= 3 the integration loop reads 37 points that were never set

**What happens.** In `pml_3d.f` the 27-point rule is set up first (line 109, `n_points = 27` from the node count), and
only afterwards is `n_points` changed to 64 for m >= 3 (lines 137-141). The loop over the points then runs to 64, and
points 28-64 were never written (zero in the build checked, so the element still integrates with 27 points; with
another compiler they could be anything). Femora writes m = 2, which is not affected.

**Fix.** Choose `n_points` from `afp` (PROPS(16)) before `call abq_UEL_3D_integrationpoints(...)`: move lines 137-141
above line 109.

### 12. PML3DVISCOUS: single-precision Gauss points

**What happens.** The 27-point rule's constants (`abq_UEL_3D_integrationpoints`, lines 747-752) are written as
`x1D(1) = -0.7745966692` (no `D0`: a single-precision literal) with truncated weights (`0.888888888D0`). Every matrix
entry is off by about 1e-7 relative; responses by about 1e-8 of the peak. Harmless for engineering, but it makes
comparisons with other codes stop at 1e-8.

**Fix.**

```fortran
            x1D(1) = -dsqrt(0.6D0)
            x1D(2) = 0.D0
            x1D(3) = dsqrt(0.6D0)
            w1D(1) = 5.D0/9.D0
            w1D(2) = 8.D0/9.D0
            w1D(3) = 5.D0/9.D0
```

(and the same care for the 64-point rule's constants).

### PML3DVISCOUS, minor

The `-Newmark` option's error message says "gamma, beta, dt, alpha_f", but the option reads gamma, beta, eta and keisi.

## 13. ASDShellQ4 `-noeas`: an element depends on the one computed before it (2026-12-24)

`13_asdshellq4_noeas_other_element.tcl` (one distorted element, alone and beside a held element that shares no node with
it). `ASDShellQ4::calculateAll` forms the drilling matrix at the element's centre (line 1957) with `jac.invJ`, but `jac`,
one object for all elements, is calculated only in the loop over the points (line 1971): the centre's matrix takes the
Jacobian of the last point of whichever element was computed before. The displacement changes by 18.8 %. With the default
options the area-coordinate gradients replace that Jacobian and nothing is wrong. Suggested fix:
`jac.calculate(reference_cs, dN);` before line 1957. Same at 955ceb0 and 7c26b36.

## Other OpenSees errors found while porting (no standalone script yet; details in `docs/deviations.md`)

- **HardeningMaterial:** an elastic trial does not reset the trial plastic strain and `revertToLastCommit` does
  nothing, so a plastic Newton iterate followed by an elastic one commits the plastic iterate's plastic strain.
- **H5DRMLoadPattern:** every z displacement and acceleration read from the file is negated while the station
  coordinates are not, and the coordinate transformation moves the stations but never turns the motions.
- **EmbeddedBeamInterfaceP:** a surface point whose Newton search does not converge is taken as inside the brick with
  coordinates outside [-1, 1], and its shape functions are then silently those of the previous point; one command's
  element takes the first pile's local axes for every pile.
- **ElasticBeam3d** (section form): `Avy` and `Avz` uninitialized, so Femora's elastic cantilever tutorial fails.
- **DispBeamColumn3d with Uniform damping:** PDelta's geometric stiffness is formed from the undamped basic force, an
  inexact tangent (Newton then stops at the tolerance instead of converging quadratically).

## Output at commit 955ceb0

### 13_asdshellq4_noeas_other_element.tcl
```
default  node 3, x displacement: alone -1.487528e-06, beside an unconnected element -1.487528e-06
correct
-noeas   node 3, x displacement: alone -1.299825e-06, beside an unconnected element -1.544275e-06
WRONG: -noeas, 18.8 % apart
```

### 8_pml_box_stretches_nothing.tcl
```
loaded corner, x displacement: Box -0.002120313983253571  General 0.00030335653215891992  no stretching -0.0021203139832535675
WRONG: the Box element moves as the unstretched one, not as the General element it should equal
```

### 7_pdmy_global_patm.tcl
```
material 1 alone: stress -304.80030848130763843074 -130.99253030734038816263 -486.75302182207281020965 -0.00000000000000490936 0.00000000000002706776 230.08027709342954381100 0.99999999999999988898
material 1, then unused 2: stress -317.02970607269543279472 -132.69059083074753857545 -503.79262723562737846805 0.00000000000000368351 0.00000000000000105038 236.47607368920722592520 1.00000000000000022204
WRONG: defining an unused PressureDependMultiYield material with another pa changed the stress of the first
```

### 6_sspbrick_distorted_mass.tcl
```
amp 0.0  total body force z: SSPbrick 10.000000000000  stdBrick (= b*V) 10.000000000000  relative 1.776e-16
amp 1.0  total body force z: SSPbrick 10.180534584538  stdBrick (= b*V) 10.133474166667  relative 4.644e-03
WRONG: amp 1.0: SSPbrick's body force (and mass) total is 4.644e-03 off b*V
amp 2.0  total body force z: SSPbrick 10.317029576158  stdBrick (= b*V) 10.107126666667  relative 2.077e-02
WRONG: amp 2.0: SSPbrick's body force (and mass) total is 2.077e-02 off b*V
```

### 5_newmark_lumped_brick.tcl
```
dt 0.004    peak top uz: consistent -8.303442e-03  true lumped -8.312953e-03  -lumped Newton -8.303442e-03  -lumped Linear -4.051145e-03
WRONG: dt 0.004: -lumped with Newton gives the consistent-mass answer -8.303442e-03, not the lumped-mass one -8.312953e-03
WRONG: dt 0.004: -lumped with Linear gives -4.051145e-03, 51.3% from the lumped-mass answer -8.312953e-03
dt 0.001    peak top uz: consistent -8.331352e-03  true lumped -8.332053e-03  -lumped Newton -8.331352e-03  -lumped Linear -2.471102e-03
WRONG: dt 0.001: -lumped with Linear gives -2.471102e-03, 70.3% from the lumped-mass answer -8.332053e-03
dt 0.00025  peak top uz: consistent -8.333215e-03  true lumped -8.333255e-03  -lumped Newton -8.333215e-03  -lumped Linear -8.393286e-04
WRONG: dt 0.00025: -lumped with Linear gives -8.393286e-04, 89.9% from the lumped-mass answer -8.333255e-03
```

### 1_two_mp_constraints_on_one_node.tcl
```
node 1 disp 0.00000000000000000000 0.00000000000000000000 DOF equations 0 1 
node 2 disp 0.00000000000000000000 0.00000000000000000000 DOF equations 2 3 
node 3 disp 0.00000000000000000000 1.00000000000000000000 DOF equations 4 0 
WRONG: node 2 DOF 2 is 0, the constraints give 0.5
WRONG: node 3 DOF 2 is 1, the constraints give 0.5
```
### 2_chain_with_larger_intermediate_tag.tcl
```
node 1 disp 0.00000000000000000000 0.00000000000000000000 DOF equations 0 1 
node 2 disp 0.00000000000000000000 0.00000000000000000000 DOF equations -1 -1 
node 3 disp 0.00000000000000000000 0.00000000000000000000 DOF equations 0 1 
WRONG: node 1 DOF 1 is 0, the constraints give 0.333333
WRONG: node 2 DOF 1 is 0, the constraints give 0.333333
WRONG: node 3 DOF 1 is 0, the constraints give 0.333333
```
### 3_partial_chain.tcl
```
node 1 disp 0.00000000000000000000 0.00000000000000000000 DOF equations 0 1 
node 2 disp 0.00000000000000000000 0.50000000000000000000 DOF equations 2 0 
node 3 disp 0.50000000000000000000 0.00000000000000000000 DOF equations 2 0 
WRONG: node 1 DOF 1 is 0, the constraints give 0.333333
WRONG: node 2 DOF 1 is 0, the constraints give 0.333333
WRONG: node 3 DOF 1 is 0.5, the constraints give 0.333333
WRONG: node 2 DOF 2 is 0.5, the constraints give 0
```
### 4_fix_on_constrained_dof.tcl
```
node 1 disp 0.50000000000000000000 0.00000000000000000000 DOF equations 0 1 
node 2 disp 0.00000000000000000000 0.00000000000000000000 DOF equations 0 1 
WRONG: node 1 DOF 1 is 0.5, the constraints give 0
```
### 0_control_correct_patterns.tcl
```
node 1 disp 0.33333333333333331483 0.00000000000000000000 DOF equations 0 1 
node 2 disp 0.33333333333333331483 0.00000000000000000000 DOF equations 0 1 
node 3 disp 0.33333333333333331483 0.00000000000000000000 DOF equations 0 1 
node 4 disp 0.00000000000000000000 0.00000000000000000000 DOF equations -1 2 
node 5 disp 0.00000000000000000000 0.00000000000000000000 DOF equations -1 2 
correct
```

## FemoraX

FemoraX refuses all four patterns with a message saying what is wrong and how to fix the
model (`src/compile/dof_numbering.cpp`, `docs/deviations.md` "Constraint handling"), and
accepts the control patterns. Its emulation of the handler reproduces OpenSees on these
patterns (`tests/unit/test_dof_numbering.cpp`).
