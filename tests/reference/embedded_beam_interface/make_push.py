"""OpenSees model of FemoraX's PileRunOpenSeesInterface tests (tests/unit/test_pile_run.cpp, pile_model): a
3 x 3 x 5 grid of 1 m stdBricks (ElasticIsotropic 30e3, 0.3; sides and base fixed), a 0.6 m elastic pile of six
dispBeamColumn elements from the ground surface (z = 5) to z = 2 at (1.45, 1.55), OpenSees' embedded beam interface
(generateInterfacePoints -gPenalty -shape circle -nP 8 -nL 10) at a given penalty, a 10 kN head push in one
static step. Prints the head's x displacement and rotation about y.
With a second argument `newmark`: the dynamic case of PileRunOpenSeesInterface.NewmarkFollowsOpenSees instead (the
pile's mass 2.5 t/m3 as -mass, alphaM 5 on everything, a sudden 100 kN head force, Newmark 0.5 / 0.25 at 1e-4 s for
1,000 steps with Newton; the soil's mass consistent, since OpenSees' -lumped stdBrick keeps the consistent mass in its
inertia force: docs/deviations.md; the beam's rotary inertia as nodal masses, as FemoraX's beam has it); writes the head's six displacements every step to the file named third."""
import math, sys
pen = sys.argv[1]
newmark = len(sys.argv) > 2 and sys.argv[2] == "newmark"
out = sys.argv[3] if newmark else None
nx, ny, nz = 3, 3, 5
R, Es, nus, Ep = 0.3, 30.0e3, 0.3, 30.0e6
sid = lambda i, j, k: 1 + (i * (ny + 1) + j) * (nz + 1) + k
L = []
w = L.append
w("wipe")
w("model basic -ndm 3 -ndf 3")
for i in range(nx + 1):
    for j in range(ny + 1):
        for k in range(nz + 1):
            w(f"node {sid(i,j,k)} {i}.0 {j}.0 {k}.0")
            if i in (0, nx) or j in (0, ny) or k == 0:
                w(f"fix {sid(i,j,k)} 1 1 1")
w(f"nDMaterial ElasticIsotropic 1 {Es} {nus} 2.0")
e = 1
for i in range(nx):
    for j in range(ny):
        for k in range(nz):
            n = [sid(i,j,k), sid(i+1,j,k), sid(i+1,j+1,k), sid(i,j+1,k), sid(i,j,k+1), sid(i+1,j,k+1), sid(i+1,j+1,k+1), sid(i,j+1,k+1)]
            w(f"element stdBrick {e} {' '.join(map(str, n))} 1 0.0 0.0 0.0")
            e += 1
nsolid = e - 1
w("model basic -ndm 3 -ndf 6")
A, I = math.pi * R * R, math.pi * R ** 4 / 4
w(f"section Elastic 2 {Ep} {A!r} {I!r} {I!r} {Ep/2.4!r} {2*I!r}")
w("geomTransf Linear 1 1 0 0")
for a in range(7):
    w(f"node {1000+a} 1.45 1.55 {5.0 - 3.0*a/6!r}")
for s in range(6):
    w(f"element dispBeamColumn {500+s} {1000+s} {1001+s} 3 2 1" + (f" -mass {2.5*A!r}" if newmark else ""))
w(f"generateInterfacePoints -beamEle {' '.join(str(500+s) for s in range(6))} -solidEleRange 1 {nsolid} -gPenalty -shape circle "
  f"-nP 8 -nL 10 -crdTransf 1 -radius {R} -penaltyParam {pen}")
if not newmark:
    w("timeSeries Linear 1")
    w("pattern Plain 1 1 { load 1000 10.0 0 0 0 0 0 }")
    w("constraints Plain")
    w("numberer RCM")
    w("system UmfPack")
    w("test NormDispIncr 1e-14 20")
    w("algorithm Newton")
    w("integrator LoadControl 1.0")
    w("analysis Static")
    w("set ok [analyze 1]")
    w('puts "RESULT $ok [format %.10e [nodeDisp 1000 1]] [format %.10e [nodeDisp 1000 5]]"')
else:
    # FemoraX's beam carries its rotary inertia (rho Iy L / 2 and rho Iz L / 2 in bending, rho (Iy + Iz) L / 2 in torsion,
    # per end; OpenSees' dispBeamColumn none): the same here as nodal masses, so the two models have the same mass.
    Le = 3.0 / 6
    for a in range(7):
        ends = 1 if a in (0, 6) else 2
        ib, it = ends * 2.5 * I * Le / 2, ends * 2.5 * 2 * I * Le / 2
        w(f"mass {1000+a} 0 0 0 {ib!r} {ib!r} {it!r}")
    w("rayleigh 5.0 0.0 0.0 0.0")
    w("timeSeries Constant 1")
    w("pattern Plain 1 1 { load 1000 100.0 0 0 0 0 0 }")
    w(f"recorder Node -file {out} -precision 12 -time -node 1000 -dof 1 2 3 4 5 6 disp")
    w("constraints Plain")
    w("numberer RCM")
    w("system UmfPack")
    w("test NormDispIncr 1e-12 40")
    w("algorithm Newton")
    w("integrator Newmark 0.5 0.25")
    w("analysis Transient")
    w("set ok [analyze 1000 1.0e-4]")
    w('puts "RESULT $ok"')
print("\n".join(L))
