#!/usr/bin/env python3
"""Write a small wall-and-slab building on soil (Tcl, run by OpenSees and converted for FemoraX).

    make_building.py <out_dir> [--rotary] [--forces] [--t-end 0.5] [--dt 5e-3] [--amp 0.3]

Soil: 8 x 8 x 3 m of 1 m stdBrick (elastic), the base fixed, the nodes of the sides at one height moving together. On it a
building of 4 x 4 m in plan and 4 m high, all shells of 1 m cells: a mat on the ground, two slabs, two walls along x and one
across them, whose inner nodes are moved so that the cells are skew. The mat, the slabs and the walls along x are
ASDShellQ4, the wall across is ASDShellT3; the upper slab's section bends with 0.35 of its modulus (Ep_mod). Every shell
node has 6 DOFs; the mat's are tied to the soil's nodes in x, y, z.

Stages, in Femora's analysis blocks (tests/system/femora_example/tcl_to_femorax.py reads them): loads on the slabs, partly
sideways, in 4 static steps and held, then the base shaken in x (a triangle wave of 4 Hz under a tent), Newmark 0.5 / 0.25
with Newton, Rayleigh damping on everything.

--rotary: for OpenSees only. FemoraX's shells have the section's rotary inertia (docs/deviations.md, "Shells"), OpenSees' none;
this writes it as nodal masses, so both programs run the same model.

--forces: for OpenSees only; every 5th shell's `stresses` (8 values at each Gauss point) every 0.1 s, in forces4.txt (quads) and
forces3.txt (triangles), in place of the VTKHDF recorder: the reference of FemoraX's shellForce8.

--uniform all | triangles: `damping Uniform` (5 % over 0.5-20 Hz) on every shell, or on the triangles only, beside the Rayleigh
damping, whose stiffness part then stays with the soil.

Recorders: Node, 17 digits, the displacements of six building nodes (all six DOFs) and the accelerations of the roof's corner;
VTKHDF, the displacements of the whole model every 0.1 s.
"""
import argparse
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--rotary", action="store_true")
ap.add_argument("--forces", action="store_true")
ap.add_argument("--uniform", choices=("all", "triangles"))
ap.add_argument("--t-end", type=float, default=0.5)
ap.add_argument("--dt", type=float, default=5.0e-3)
ap.add_argument("--amp", type=float, default=0.3)
o = ap.parse_args()
out = Path(o.out)
out.mkdir(parents=True, exist_ok=True)
G = 9.81
N, D, B0, B1, H = 8, 3, 2, 6, 4  # the soil's cells, its depth, the building's plan, its height

# Everything below is exact in decimal (no sin, no platform's libm), so the Tcl is the same everywhere.
L = ["wipe", "model BasicBuilder -ndm 3 -ndf 3", "nDMaterial ElasticIsotropic 1 6.0e4 0.3 1.8"]
soil = {}
for k in range(D + 1):
    for j in range(N + 1):
        for i in range(N + 1):
            t = soil[(i, j, k - D)] = len(soil) + 1
            L.append(f"node {t} {float(i)!r} {float(j)!r} {float(k - D)!r} -ndf 3")
node, xyz = {}, {}


def shell_node(i, j, k):
    """The building's node at a grid place, made when first asked for; inside a wall it is moved in the wall's plane."""
    if (i, j, k) not in node:
        x = [float(i), float(j), float(k)]
        if j in (B0, B1) and B0 < i < B1 and k in (1, 3):
            x = [x[0] + 0.11 * (-1) ** i, x[1], x[2] + 0.07 * (-1) ** (i + k // 2)]
        elif i == 4 and B0 < j < B1 and k in (1, 3):
            x = [x[0], x[1] - 0.09 * (-1) ** j, x[2] + 0.06]
        elif k in (0, 2, 4) and i in (3, 5) and j in (3, 5):
            x = [x[0] + 0.08 * (-1) ** (j // 2), x[1] - 0.05 * (i - 4), x[2]] if k else x
        t = node[(i, j, k)] = 1000 + len(node) + 1
        xyz[t] = x
        L.append(f"node {t} {x[0]!r} {x[1]!r} {x[2]!r} -ndf 6")
    return node[(i, j, k)]


quads, tris = [], []  # (nodes, section, local axis)
for k, sec in ((0, 1), (2, 2), (4, 3)):  # the mat and the slabs
    for j in range(B0, B1):
        for i in range(B0, B1):
            quads.append(([shell_node(i, j, k), shell_node(i + 1, j, k), shell_node(i + 1, j + 1, k), shell_node(i, j + 1, k)],
                          sec, "-local 1.0 0.0 0.0" if k == 4 else ""))
for j in (B0, B1):  # the walls along x
    for k in range(H):
        for i in range(B0, B1):
            quads.append(([shell_node(i, j, k), shell_node(i + 1, j, k), shell_node(i + 1, j, k + 1), shell_node(i, j, k + 1)],
                          2, ""))
for k in range(H):  # the wall across, of triangles whose diagonals alternate
    for j in range(B0, B1):
        a, b, c, d = shell_node(4, j, k), shell_node(4, j + 1, k), shell_node(4, j + 1, k + 1), shell_node(4, j, k + 1)
        for v in (((a, b, c), (a, c, d)) if (j + k) % 2 else ((a, b, d), (b, c, d))):
            tris.append((list(v), 2, "-local 0.0 1.0 0.0" if k > 1 else ""))
sections = {1: (3.0e7, 0.2, 0.5, 2.5, 1.0), 2: (3.0e7, 0.2, 0.2, 2.5, 1.0), 3: (3.0e7, 0.2, 0.18, 2.5, 0.35)}
for t, s in sections.items():
    L.append(f"section ElasticMembranePlateSection {t} " + " ".join(repr(v) for v in (s if s[4] != 1.0 else s[:4])))
elements = 0
watched = {"ASDShellQ4": [], "ASDShellT3": []}
for k in range(D):
    for j in range(N):
        for i in range(N):
            z, elements = k - D, elements + 1
            v = [soil[p] for p in ((i, j, z), (i + 1, j, z), (i + 1, j + 1, z), (i, j + 1, z), (i, j, z + 1), (i + 1, j, z + 1),
                                   (i + 1, j + 1, z + 1), (i, j + 1, z + 1))]
            L.append(f"element stdBrick {elements} {' '.join(map(str, v))} 1 0.0 0.0 0.0")
for name, cells in (("ASDShellQ4", quads), ("ASDShellT3", tris)):
    for v, sec, local in cells:
        elements += 1
        if elements % 5 == 0:
            watched[name].append(elements)
        L.append(f"element {name} {elements} {' '.join(map(str, v))} {sec} {local}".rstrip())
for (i, j, z), t in soil.items():
    if z == -D:
        L.append(f"fix {t} 1 1 1")
for z in range(-D + 1, 1):
    ring = [t for (i, j, k), t in soil.items() if k == z and (i in (0, N) or j in (0, N))]
    L += [f"equalDOF {ring[0]} {t} 1 2 3" for t in ring[1:]]
L += [f"equalDOF {soil[(i, j, 0)]} {t} 1 2 3" for (i, j, k), t in node.items() if k == 0]


def node_areas(v):
    """The integral of each node's shape function over the cell (flat cells: 2 x 2 points for a quad)."""
    x = [xyz[t] for t in v]

    def cross(a, b):
        c = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
        return sum(q * q for q in c) ** 0.5
    if len(v) == 3:
        return [cross([x[1][q] - x[0][q] for q in range(3)], [x[2][q] - x[0][q] for q in range(3)]) / 6.0] * 3
    s, area = 3.0 ** -0.5, [0.0] * 4
    corner = ((-1, -1), (1, -1), (1, 1), (-1, 1))
    for g, h in corner:
        r, t = g * s, h * s
        shape = [0.25 * (1 + a * r) * (1 + b * t) for a, b in corner]
        dr = [sum(0.25 * a * (1 + b * t) * x[n][q] for n, (a, b) in enumerate(corner)) for q in range(3)]
        dt = [sum(0.25 * b * (1 + a * r) * x[n][q] for n, (a, b) in enumerate(corner)) for q in range(3)]
        area = [w + f * cross(dr, dt) for w, f in zip(area, shape)]
    return area


if o.rotary:
    rotary = dict.fromkeys(xyz, 0.0)
    for v, sec, _ in quads + tris:
        _, _, h, rho, _ = sections[sec]
        for t, a in zip(v, node_areas(v)):
            rotary[t] += rho * h ** 3 / 12.0 * a
    L += [f"mass {t} 0.0 0.0 0.0 {m!r} {m!r} {m!r}" for t, m in sorted(rotary.items())]
bricks = N * N * D
if o.uniform:
    listed = [" ".join(map(str, range(1, bricks + 1))), " ".join(map(str, range(bricks + 1, elements + 1)))]
    damped = listed[1] if o.uniform == "all" else " ".join(map(str, range(bricks + len(quads) + 1, elements + 1)))
    L += [f'eval "region 1 -ele {listed[0]} -rayleigh 0.6 5.0e-4 0.0 0.0"', f'eval "region 2 -ele {listed[1]} -rayleigh 0.6 0.0 0.0 0.0"',
          "damping Uniform 1 0.05 0.5 20.0", f'eval "region 3 -ele {damped} -damp 1"']
else:
    L.append(f'eval "region 1 -ele {" ".join(str(e + 1) for e in range(elements))} -rayleigh 0.6 5.0e-4 0.0 0.0"')
n = round(o.t_end * 80)
wave = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 0.8, 0.6, 0.4, 0.2]
wave += [-v for v in wave]
acc = [wave[s % 20] * min(1.0, s / 10.0, (n - s) / 10.0) for s in range(n + 1)]
L += ["timeSeries Linear 1", "pattern Plain 1 1 {"]
for (i, j, k), t in node.items():
    if k in (2, 4) and 2 < i < 6:
        L.append(f"  load {t} {3.0 * k!r} {-1.5 * (j - 3)!r} -12.0 0.0 {0.5 * (i - 4)!r} 0.0")
L.append("}")


def analysis(name, setup, before, loop):  # Femora's analysis block
    return f"""puts "Starting analysis : {name}"
constraints Transformation
numberer RCM
system UmfPack
test NormDispIncr 1.0e-12 20 0
algorithm Newton
{setup}
{before}
{loop}
	if {{$Ok != 0}} {{
		error "analysis failed"
	}}
	incr FemoraAnalysisStep
}}
wipeAnalysis""".splitlines()


L += analysis("load", "integrator LoadControl 0.25 1 0.25 0.25\nanalysis Static", "set FemoraAnalysisStep 0\nset FemoraAnalysisTotal 4",
              "while {$FemoraAnalysisStep < $FemoraAnalysisTotal} {\n\tset Ok [analyze 1]")
L.append("loadConst -time 0.0")
corners = [node[p] for p in ((2, 2, 4), (6, 6, 4), (4, 4, 4), (3, 2, 3), (4, 3, 1), (2, 6, 0))]
L += [f"recorder Node -file disp.txt -precision 17 -time -node {' '.join(map(str, corners))} -dof 1 2 3 4 5 6 disp",
      f"recorder Node -file accel.txt -precision 17 -time -node {corners[1]} -dof 1 2 3 accel",
      *([f"recorder Element -file forces{n}.txt -precision 17 -time -dT 0.1 -ele {' '.join(map(str, watched[name]))} stresses"
         for n, name in ((4, "ASDShellQ4"), (3, "ASDShellT3"))] if o.forces
        else ["recorder vtkhdf building.vtkhdf -dT 0.1 disp"]),
      "timeSeries Path 2 -time {" + " ".join(repr(s * 0.0125) for s in range(n + 1)) + "} -values {" +
      " ".join(repr(v) for v in acc) + f"}} -factor {o.amp * G!r}", "pattern UniformExcitation 2 1 -accel 2"]
L += analysis("shake", "integrator Newmark 0.5 0.25\nanalysis Transient",
              "proc FemoraAnalyzeTransientStep {dt level} {\n\tset Ok [analyze 1 $dt]\n\treturn $Ok\n}\nset FemoraAnalysisStep 0",
              f"while {{[getTime] < {o.t_end - 0.5 * o.dt:.6f}}} {{\n\tset Ok [FemoraAnalyzeTransientStep {o.dt!r} 0]")
L.append("exit")
(out / "building.tcl").write_text("\n".join(L) + "\n")
print(f"{len(soil)} soil and {len(node)} shell nodes, {N * N * D} bricks, {len(quads)} quads, {len(tris)} triangles")
