#!/usr/bin/env python3
"""Write a two-layer soil box of tetrahedra (Tcl, run by OpenSees and converted for FemoraX).

    make_tets.py <out_dir> --nodes 4|10 --soil elastic|clay|sand [--t-end 0.4] [--until T] [--dt 5e-3] [--amp 0.3]

A box of 2 x 2 x 3 m of 1 m bricks, each cut into 6 tetrahedra around its diagonal, the inner nodes moved so
that no two elements are alike: elastic soil below, and above it `--soil`: elastic, clay
(PressureIndependMultiYield) or dense sand (PressureDependMultiYield). The base is fixed, the nodes of the sides at one
height move together (the laminar box).

`--nodes 4`: `element FourNodeTetrahedron`, every third one written `SSPtet` (OpenSees' other name for it).
`--nodes 10`: `element TenNodeTetrahedron`, every third one written `TenNodeTetrahedronStd` (its last two
nodes the other way round); the edge nodes inside the box lie off the middle of their edges (curved elements).

Stages, in Femora's analysis blocks (tests/system/femora_example/tcl_to_femorax.py reads them): the soil elastic under its
weight (10 steps of 1 s, damped Newmark), the sand on its own law (5 steps), then the base shaken (a triangle wave of 5 Hz
under a tent), Newmark 0.5 / 0.25 with Newton. The clay has its own law and no weight, and is shaken from rest: as clay comes
to rest, under a weight or after the shaking, Newton jumps between its loading and unloading (`--until` ends the run before
that). OpenSees' tetrahedra have a consistent mass only.

Recorders: the displacement and acceleration of the nodes on the box's axis (Node, 17 digits), and for
`--nodes 4` a VTKHDF recorder of the whole box (disp, stress3D6, strain3D6; OpenSees writes zeros for the last two).
"""
import argparse
import itertools
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--nodes", type=int, choices=(4, 10), required=True)
ap.add_argument("--soil", choices=("elastic", "clay", "sand"), required=True)
ap.add_argument("--t-end", type=float, default=0.4)
ap.add_argument("--until", type=float, help="end the run at T, the motion still that of --t-end")
ap.add_argument("--dt", type=float, default=5.0e-3)
ap.add_argument("--amp", type=float, default=0.3)
o = ap.parse_args()
out = Path(o.out)
out.mkdir(parents=True, exist_ok=True)
NX, NY, NZ = 2, 2, 3
G = 9.81

# Everything below is exact in decimal (no sin, no platform's libm), so the Tcl is the same everywhere.
corner = {}
for k in range(NZ + 1):
    for j in range(NY + 1):
        for i in range(NX + 1):
            x = [float(i), float(j), float(k)]
            if 0 < i < NX and 0 < j < NY and 0 < k < NZ:  # inside: moved by up to 0.12 m
                x = [x[0] + 0.12 * (-1) ** k, x[1] + 0.03 * k, x[2] - 0.05 * k]
            corner[(i, j, k)] = x
tag = {c: n + 1 for n, c in enumerate(sorted(corner, key=lambda c: (c[2], c[1], c[0])))}
xyz = {tag[c]: x for c, x in corner.items()}
side = {tag[c] for c in corner if c[0] in (0, NX) or c[1] in (0, NY)}
tets = []  # (corner tags, layer)
for k, j, i in itertools.product(range(NZ), range(NY), range(NX)):
    for p in itertools.permutations(range(3)):
        c = [i, j, k]
        v = [tuple(c)]
        for axis in p:
            c[axis] += 1
            v.append(tuple(c))
        if p in ((0, 2, 1), (1, 0, 2), (2, 1, 0)):  # an odd permutation is left-handed
            v[1], v[2] = v[2], v[1]
        tets.append(([tag[q] for q in v], 0 if k == 0 else 1))
EDGES = ((0, 1), (1, 2), (2, 0), (0, 3), (2, 3), (1, 3))
if o.nodes == 10:
    middle = {}
    for n, (v, layer) in enumerate(tets):
        for a, b in EDGES:
            key = tuple(sorted((v[a], v[b])))
            if key not in middle:
                t = middle[key] = len(xyz) + 1
                xyz[t] = [0.5 * (p + q) for p, q in zip(xyz[key[0]], xyz[key[1]])]
                x = xyz[t]
                if x[0] in (0.0, 2.0) or x[1] in (0.0, 2.0):
                    side.add(t)
                elif 0.0 < x[2] < 3.0:  # inside: off the middle
                    xyz[t] = [x[0] + 0.02 * (-1) ** t, x[1] - 0.015, x[2] + 0.02 * (-1) ** (t // 2)]
        tets[n] = (v + [middle[tuple(sorted((v[a], v[b])))] for a, b in EDGES], layer)

E, nu, rho = 1.2e5, 0.3, 2.0
Gs, rs = 9.0e4, 1.9
sand = (f"nDMaterial PressureDependMultiYield 2 3 {rs} {Gs} 2.2e5 40.0 0.1 80.0 0.5 27.0 0.03 0.8 5.0 0.0 0.0 0.0 20 "
        "0.45 0.9 0.02 0.7 101.0 0.3")
clay = "nDMaterial PressureIndependMultiYield 2 3 1.8 4.05e4 1.08e5 8.0 0.1 0.0 100.0 0.0 20"
upper = {"clay": clay, "sand": sand, "elastic": "nDMaterial ElasticIsotropic 2 6.0e4 0.3 1.9"}[o.soil]
rs = 1.8 if o.soil == "clay" else rs
weight = 0.0 if o.soil == "clay" else -G
L = ["wipe", "model BasicBuilder -ndm 3 -ndf 3", f"nDMaterial ElasticIsotropic 1 {E} {nu} {rho}",
     upper]
L += [f"node {t} {x[0]!r} {x[1]!r} {x[2]!r} -ndf 3" for t, x in sorted(xyz.items())]
names = {4: ("FourNodeTetrahedron", "SSPtet"), 10: ("TenNodeTetrahedron", "TenNodeTetrahedronStd")}[o.nodes]
for e, (v, layer) in enumerate(tets, start=1):
    other = e % 3 == 0
    if other and o.nodes == 10:
        v = v[:8] + [v[9], v[8]]
    L.append(f"element {names[other]} {e} {' '.join(map(str, v))} {layer + 1} 0.0 0.0 {weight * (rs if layer else rho)!r}")
levels = {}
for t in sorted(xyz):
    if xyz[t][2] == 0.0:
        L.append(f"fix {t} 1 1 1")
    elif t in side:
        levels.setdefault(xyz[t][2], []).append(t)
for z, ts in sorted(levels.items()):
    L += [f"equalDOF {ts[0]} {t} 1 2 3" for t in ts[1:]]
L.append(f'eval "region 1 -ele {" ".join(str(e + 1) for e in range(len(tets)))} -rayleigh 0.8 4.0e-4 0.0 0.0"')
# The base motion: a triangle wave of 5 Hz under a tent, piecewise linear between multiples of 1 / 80 s.
n = round(o.t_end * 80)
wave = [0.0, 0.25, 0.5, 0.75, 1.0, 0.75, 0.5, 0.25]
wave += [-v for v in wave]
acc = [wave[s % 16] * min(1.0, s / 16.0, (n - s) / 8.0) for s in range(n + 1)]
L.append("timeSeries Path 1 -time {" + " ".join(repr(s * 0.0125) for s in range(n + 1)) + "} -values {" +
         " ".join(repr(v) for v in acc) + f"}} -factor {o.amp * G!r}")


def stage(name, gamma, beta, dt, end, test):
    return f"""puts "Starting analysis : {name}"
constraints Transformation
numberer RCM
system UmfPack
test {test}
algorithm Newton
integrator Newmark {gamma} {beta}
analysis Transient
proc FemoraAnalyzeTransientStep {{dt level}} {{
	set Ok [analyze 1 $dt]
	return $Ok
}}
set FemoraAnalysisStep 0
while {{[getTime] < {end:.6f}}} {{
	set Ok [FemoraAnalyzeTransientStep {dt} 0]
	if {{$Ok != 0}} {{
		error "analysis failed"
	}}
	incr FemoraAnalysisStep
}}
wipeAnalysis""".splitlines()


if o.soil == "clay":  # its own law from the start
    L.append("updateMaterialStage -material 2 -stage 1")
else:
    if o.soil == "sand":
        L.append("updateMaterialStage -material 2 -stage 0")
    L += stage("elastic_gravity", 0.6, 0.3025, 1.0, 9.5, "NormDispIncr 1e-12 30")
    if o.soil == "sand":
        L.append("updateMaterialStage -material 2 -stage 1")
    L += stage("plastic_gravity", 0.6, 0.3025, 0.01, 10.045, "NormDispIncr 1e-12 50")
axis = [t for t in sorted(xyz) if t == tag.get((1, 1, 1)) or t == tag.get((1, 1, 2)) or t == tag.get((1, 1, 3))]
axis.append(tag[(0, 0, NZ)])
for name, resp in (("disp", "disp"), ("accel", "accel")):
    L.append(f"recorder Node -file {name}.txt -precision 17 -time -node {' '.join(map(str, axis))} -dof 1 2 3 {resp}")
if o.nodes == 4:
    L.append("recorder vtkhdf box.vtkhdf -dT 0.05 disp stress3D6 strain3D6")
L.append("pattern UniformExcitation 1 1 -accel 1")
L.append("setTime 0.0")
L += stage("shaking", 0.5, 0.25, o.dt, (o.until or o.t_end) - 0.5 * o.dt, "NormDispIncr 1e-12 50")
L.append("exit")
(out / "tets.tcl").write_text("\n".join(L) + "\n", newline="\n")
print(f"{out / 'tets.tcl'}: {len(tets)} elements of {o.nodes} nodes, {len(xyz)} nodes")
