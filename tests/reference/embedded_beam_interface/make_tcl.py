#!/usr/bin/env python3
"""OpenSees model of FemoraX's shaking test (tests/unit/test_pile_shake.cpp): a box of clay (sides and
bottom fixed), a 0.6 m pile 3 m long at the centre, joined by Femora's EmbeddedBeamSolidInterface as
OpenSees runs it (generateInterfacePoints -gPenalty -shape circle -nP 8 -nL 10 -penaltyParam 1e12), a one-sine
base pulse, Newmark with Newton. Writes <out>.tcl. Usage:
  make_tcl.py out box depth brick yielding(0/1) dt seconds [pulse] [penalty] [piles dx,...]
"""
import math, sys

out, box, depth, brick = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
yielding, dt, seconds = int(sys.argv[5]), float(sys.argv[6]), float(sys.argv[7])
pulse = float(sys.argv[8]) if len(sys.argv) > 8 else 0.5
penalty = float(sys.argv[9]) if len(sys.argv) > 9 else 1e12
dxs = [float(v) for v in sys.argv[10].split(",")] if len(sys.argv) > 10 else [0.0]
nx = ny = round(box / brick)
nz = round(depth / brick)
R, Es, nus, rhos, Ep, rhop, su = 0.3, 30.0e3, 0.3, 2.0, 30.0e6, 2.5, 30.0
L = []
w = L.append
w("wipe")
w("model basic -ndm 3 -ndf 3")
nid = lambda i, j, k: 1 + (i * (ny + 1) + j) * (nz + 1) + k
for i in range(nx + 1):
    for j in range(ny + 1):
        for k in range(nz + 1):
            w(f"node {nid(i,j,k)} {brick*i:.12g} {brick*j:.12g} {brick*k:.12g}")
            if i == 0 or i == nx or j == 0 or j == ny or k == 0:
                w(f"fix {nid(i,j,k)} 1 1 1")
G, K = Es / (2 * (1 + nus)), Es / (3 * (1 - 2 * nus))
if yielding:
    w(f"nDMaterial PressureIndependMultiYield 1 3 {rhos} {G:.12g} {K:.12g} {su} 0.1 0.0 100.0 0.0 20")
else:
    w(f"nDMaterial ElasticIsotropic 1 {Es} {nus} {rhos}")
e = 0
for i in range(nx):
    for j in range(ny):
        for k in range(nz):
            e += 1
            n = [nid(i,j,k), nid(i+1,j,k), nid(i+1,j+1,k), nid(i,j+1,k), nid(i,j,k+1), nid(i+1,j,k+1), nid(i+1,j+1,k+1), nid(i,j+1,k+1)]
            w(f"element stdBrick {e} {' '.join(map(str, n))} 1 0.0 0.0 0.0 -lumped")
nsolid = e
w("model basic -ndm 3 -ndf 6")
A, I = math.pi * R * R, math.pi * R ** 4 / 4
w(f"section Elastic 2 {Ep} {A:.12g} {I:.12g} {I:.12g} {Ep/2.4:.12g} {2*I:.12g}")
w("geomTransf Linear 1 1 0 0")
off = 0.25 if brick < 1.0 else 0.0
beams, heads = [], []
for p, dx in enumerate(dxs):
    for a in range(7):
        w(f"node {100000 + 100*p + a} {0.5*nx*brick + dx + off:.12g} {0.5*ny*brick + off:.12g} {nz*brick - 0.5*a:.12g}")
    heads.append(100000 + 100 * p)
    for s in range(6):
        t = 90000 + 100 * p + s
        beams.append(t)
        w(f"element dispBeamColumn {t} {100000+100*p+s} {100000+100*p+s+1} 3 2 1 -mass {rhop*A:.12g}")
w(f"set t0 [clock milliseconds]")
w(f"set last [generateInterfacePoints -beamEle {' '.join(map(str, beams))} -solidEleRange 1 {nsolid} -gPenalty -shape circle -nP 8 -nL 10 "
  f"-crdTransf 1 -radius {R} -penaltyParam {penalty:.6g} -startTag 200000]")
w('puts "interface elements 200000 to $last, setup [expr [clock milliseconds] - $t0] ms"')
w("rayleigh 1.0 0.0 0.0 0.0")
pile_nodes = " ".join(str(100000 + 100 * p + a) for p in range(len(dxs)) for a in range(7))
w(f"recorder Node -file {out}_disp.txt -time -node {pile_nodes} -dof 1 5 disp")
n = int(round(seconds / dt))
vals = []
amp = 6.0 if yielding else 2.0
for k in range(n + 3):
    t = k * dt
    vals.append(f"{(amp*math.sin(2*math.pi*t/pulse) if t < pulse else 0.0):.10g}")
w(f"timeSeries Path 1 -dt {dt} -values {{{' '.join(vals)}}}")
w("pattern UniformExcitation 2 1 -accel 1")
if yielding:
    w("updateMaterialStage -material 1 -stage 1")
w("constraints Plain")
w("numberer RCM")
w("system UmfPack")
w(f"test NormDispIncr {1e-7 if yielding else 1e-8} 30")
w("algorithm Newton")
w("integrator Newmark 0.5 0.25")
w("analysis Transient")
w("set t0 [clock milliseconds]")
w(f"set nsteps {n}")
w(f"set dt {dt}")
w("set ok 0")
w("set retries 0")
w("""for {set i 0} {$i < $nsteps} {incr i} {
  set r [analyze 1 $dt]
  if {$r != 0} {
    incr retries
    foreach sub {2 4 8} {
      set r [analyze $sub [expr $dt / $sub]]
      if {$r == 0} break
    }
  }
  if {$r != 0} {
    algorithm KrylovNewton
    set r [analyze 8 [expr $dt / 8]]
    algorithm Newton
  }
  if {$r != 0} { set ok $r; puts "failed at step $i"; break }
}
puts {retried steps:} ; puts $retries""")
w('puts "analyze returned $ok, [expr [clock milliseconds] - $t0] ms"')
w("wipe")
open(out + ".tcl", "w").write("\n".join(L) + "\n")
