#!/usr/bin/env python3
"""Write two reinforced concrete walls under a cyclic push (Tcl, run by OpenSees and converted for FemoraX).

    make_wall.py <out_dir> [--crack-planes N] [--push N] [--static STEPS]

Two cantilever walls, 1.2 m wide, 2.4 m high and 150 mm thick (N, mm, s), of 300 mm cells: one of ASDShellQ4, one of
ASDShellT3. Concrete of 30 MPa (nDMaterial ASDConcrete3D -fc -ft, its fracture energy fitted to the cells), two meshes of
Steel02 bars of 240 MPa in each direction (nDMaterial PlateRebar), four times as many vertical bars in the outer 300 mm of
the wall (section LayeredShell, 10 layers). The base is fixed and the walls stay in their planes. All mass is nodal (the
shells have none): the wall's own with its rotary inertia, and a floor of 10 t on the top.

Stages, in Femora's analysis blocks: a vertical load on the top (5 % of the concrete's strength) in 10 static steps and held;
then a sideways load on the top that goes to one side, back, to the other and back, 0.1 s a quarter cycle: Newmark (0.5,
0.25), 1 ms a step. The walls crack on both sides, the cracks close, the outer bars reach 1.2 to 1.5 times their yield strain.

ModifiedNewton -initial: OpenSees' shells clear the residual of their internal modes whenever their stiffness is formed
(docs/deviations.md, "Shells"), so only an algorithm that forms none during a step brings the quads to balance.

--static STEPS: the push without mass, STEPS load steps a quarter cycle, an elastic bar holding the top of each wall sideways,
so that the push has one balance at every load, also where the wall loses strength. --crack-planes N: ASDConcrete3D's
-crackPlanes N N 45 (OpenSees only; the converter refuses it).

Recorders: Node, 17 digits, the displacements of the top corners and of a point at mid-height; VTKHDF, the displacements.
"""
import argparse
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--crack-planes", type=int, default=0)
ap.add_argument("--push", type=float, default=1.5e5, metavar="N", help="the largest push on a wall")
ap.add_argument("--static", type=int, default=0, metavar="STEPS")
o = ap.parse_args()
out = Path(o.out)
out.mkdir(parents=True, exist_ok=True)
NX, NZ, S, T = 4, 8, 300.0, 150.0
COVER, MESH, EDGE = 25.0, 0.4, 1.6  # mm; mm2 of bars a mm: each mesh, and the edges' vertical bars
RHO, FLOOR, SPRING = 2.4e-9, 10.0, 5.0e4  # t/mm3, t a wall, N/mm

planes = f" -crackPlanes {o.crack_planes} {o.crack_planes} 45.0" if o.crack_planes else ""
L = ["wipe", "model BasicBuilder -ndm 3 -ndf 6",
     f"nDMaterial ASDConcrete3D 1 28000.0 0.2 -fc 30.0 -ft 2.5{planes} -autoRegularization {S!r}",
     "uniaxialMaterial Steel02 1 240.0 200000.0 0.01 20.0 0.925 0.15",
     "nDMaterial PlateRebar 2 1 90.0", "nDMaterial PlateRebar 3 1 0.0"]
if o.static:
    L.append(f"section Elastic 10 {SPRING * 1000.0!r} 1.0 1.0 1.0 1.0 1.0")
for tag, vertical in ((1, MESH), (2, EDGE)):  # the web, the edges: cover, bars, core, bars, cover
    core = (T - 2.0 * COVER - 2.0 * (MESH + vertical)) / 4.0
    layers = [(1, COVER), (3, MESH), (2, vertical), (1, core), (1, core), (1, core), (1, core), (2, vertical), (3, MESH), (1, COVER)]
    L.append(f"section LayeredShell {tag} {len(layers)} " + " ".join(f"{m} {h!r}" for m, h in layers))
walls, elements = [], 0
for wall, y in enumerate((0.0, 1000.0)):
    node = {}
    for k in range(NZ + 1):
        for i in range(NX + 1):
            t = node[(i, k)] = 1000 * (wall + 1) + (NX + 1) * k + i
            L.append(f"node {t} {S * i!r} {y!r} {S * k!r} -ndf 6")
    walls.append(node)
share = [0.5 if i in (0, NX) else 1.0 for i in range(NX + 1)]
for wall, node in enumerate(walls):
    for k in range(NZ):
        for i in range(NX):
            a, b, c, d = node[(i, k)], node[(i + 1, k)], node[(i + 1, k + 1)], node[(i, k + 1)]
            section = 2 if i in (0, NX - 1) else 1
            for v in ([(a, b, c, d)] if wall == 0 else [(a, b, c), (a, c, d)] if (i + k) % 2 else [(a, b, d), (b, c, d)]):
                elements += 1
                L.append(f"element {'ASDShellQ4' if wall == 0 else 'ASDShellT3'} {elements} {' '.join(map(str, v))} {section} "
                         "-local 1.0 0.0 0.0")
    L += [f"fix {t} {'1 1 1 1 1 1' if k == 0 else '0 1 0 1 0 1'}" for (_, k), t in node.items()]
    if o.static:
        elements += 1
        L += [f"node {9000 + wall} {S * NX + 1000.0!r} {1000.0 * wall!r} {S * NZ!r} -ndf 6", f"fix {9000 + wall} 1 1 1 1 1 1",
              f"element trussSection {elements} {node[(NX, NZ)]} {9000 + wall} 10"]
    else:
        for (i, k), t in node.items():
            own = RHO * T * S * S * share[i] * (0.5 if k in (0, NZ) else 1.0)
            m = own + (FLOOR * share[i] / NX if k == NZ else 0.0)
            L.append(f"mass {t} {m!r} {m!r} {m!r} " + " ".join([repr(own * S * S / 12.0)] * 3))
weight = 0.05 * 30.0 * T * S
L += ["timeSeries Linear 1", "pattern Plain 1 1 {"]
L += [f"  load {node[(i, NZ)]} 0.0 0.0 {-weight * s!r} 0.0 0.0 0.0" for node in walls for i, s in enumerate(share)] + ["}"]


def analysis(name, setup, before, loop):  # Femora's analysis block
    return f"""puts "Starting analysis : {name}"
constraints Transformation
numberer RCM
system UmfPack
test NormDispIncr 1.0e-9 5000 0
algorithm ModifiedNewton -initial
{setup}
{before}
{loop}
	if {{$Ok != 0}} {{
		error "analysis failed"
	}}
	incr FemoraAnalysisStep
}}
wipeAnalysis""".splitlines()


def load_steps(name, n, increment):
    return analysis(name, f"integrator LoadControl {increment!r} 1 {increment!r} {increment!r}\nanalysis Static",
                    f"set FemoraAnalysisStep 0\nset FemoraAnalysisTotal {n}",
                    "while {$FemoraAnalysisStep < $FemoraAnalysisTotal} {\n\tset Ok [analyze 1]")


L += load_steps("weight", 10, 0.1)
L.append("loadConst -time 0.0")
points = [node[p] for node in walls for p in ((0, NZ), (NX, NZ), (NX // 2, NZ // 2))]
L += [f"recorder Node -file disp.txt -precision 17 -time -node {' '.join(map(str, points))} -dof 1 3 5 disp",
      "recorder vtkhdf wall.vtkhdf disp"]
path = [0.0, 1.0, 0.0, -1.0, 0.0]
quarter = 1.0 if o.static else 0.1
L += ["timeSeries Path 2 -time {" + " ".join(repr(q * quarter) for q in range(len(path))) + "} -values {" +
      " ".join(repr(v) for v in path) + f"}} -factor {o.push / NX!r}", "pattern Plain 2 2 {"]
L += [f"  load {node[(i, NZ)]} {s!r} 0.0 0.0 0.0 0.0 0.0" for node in walls for i, s in enumerate(share)] + ["}"]
if o.static:
    L += load_steps("push", o.static * (len(path) - 1), 1.0 / o.static)
else:
    L += analysis("push", "integrator Newmark 0.5 0.25\nanalysis Transient",
                  "proc FemoraAnalyzeTransientStep {dt level} {\n\tset Ok [analyze 1 $dt]\n\treturn $Ok\n}\nset FemoraAnalysisStep 0",
                  f"while {{[getTime] < {quarter * (len(path) - 1) - 0.0005:.6f}}} {{\n\tset Ok [FemoraAnalyzeTransientStep 0.001 0]")
L.append("exit")
(out / "wall.tcl").write_text("\n".join(L) + "\n")
print(f"{len(walls[0])} nodes a wall, {elements} elements")
