"""OpenSees model of FemoraX's PileRunOpenSeesInterface tests (tests/unit/test_pile_run.cpp, pile_model): a
3 x 3 x 5 grid of 1 m stdBricks (ElasticIsotropic 30e3, 0.3; sides and base fixed), a 0.6 m elastic pile of six
dispBeamColumn elements from the ground surface (z = 5) to z = 2 at (1.45, 1.55), OpenSees' embedded beam interface
(generateInterfacePoints -gPenalty -shape circle -nP 8 -nL 10) at a given penalty, a 10 kN head push in one
static step. Prints the head's x displacement and rotation about y."""
import math, sys
pen = sys.argv[1]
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
    w(f"element dispBeamColumn {500+s} {1000+s} {1001+s} 3 2 1")
w(f"generateInterfacePoints -beamEle {' '.join(str(500+s) for s in range(6))} -solidEleRange 1 {nsolid} -gPenalty -shape circle "
  f"-nP 8 -nL 10 -crdTransf 1 -radius {R} -penaltyParam {pen}")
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
print("\n".join(L))
