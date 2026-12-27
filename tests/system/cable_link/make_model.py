#!/usr/bin/env python3
"""Write a model of cables, links and yielding steel plates (Tcl, run by OpenSees and converted for FemoraX).

    make_model.py <out_dir> [--rotary] [--forces] [--t-end 1.0] [--dt 2.5e-3]

Three parts, joined by a friction link and shaken together (kN, m, t, s):
- a steel panel, 2.4 m wide and 3 m high, of ASDShellT3 with four plates of nDMaterial J2PlateFibre (section LayeredShell), 60 t on
  its top, its nodes held in its plane; four stays (corotTruss under tension: two that carry tension only, two that carry both
  signs) from its top to the ground, one pair with -doRayleigh. It yields under the shaking.
- a block of 40 t, a node of 6 DOFs, on four twoNodeLinks to the ground, each with other axes (-orient comes last: OpenSees
  reads six numbers after it whenever that many words follow) and springs: Steel01, Hardening,
  Steel02, ElasticPP and Elastic; a link with a friction spring joins it to the panel's top.
- a cable bridge of 12 m, nodes of 3 DOFs: a main cable of six pieces, five hangers that carry tension only, the deck's masses
  joined by links along it, sliding on friction bearings between nodes at one place at its ends. The tensions balance the
  deck's weight; loads that go up and down take the hangers slack and tight. (Loads half as large again make the net flap so
  that rounding grows: OpenSees' runs with two equation solvers end 1e-4 of the peak apart, with these 4e-11.)

Stages, in Femora's analysis blocks (tests/system/femora_example/tcl_to_femorax.py reads them): the weights and sideways loads in 4
static steps and held; then the base shaken in x (a triangle wave of 4 Hz under a tent) with the deck's loads, Newmark 0.5 / 0.25
with Newton and mass-proportional damping.

--rotary: for OpenSees only. FemoraX's shells have the section's rotary inertia (docs/deviations.md, "Shells"), OpenSees' none;
this writes it as nodal masses, so both programs run the same model.

--forces: for OpenSees only; the forces of every cable (axialForce) and link (globalForce) every 0.05 s in text files, in place of
the VTKHDF recorder: the reference of FemoraX's localForce3D and force3D.

Recorders: Node, 17 digits, the displacements of the panel's top corners and the block (six DOFs) and of the bridge's nodes;
VTKHDF, the displacements of the whole model every 0.05 s.
"""
import argparse
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--rotary", action="store_true")
ap.add_argument("--forces", action="store_true")
ap.add_argument("--t-end", type=float, default=1.0)
ap.add_argument("--dt", type=float, default=2.5e-3)
o = ap.parse_args()
out = Path(o.out)
out.mkdir(parents=True, exist_ok=True)

# Everything below is exact in decimal or one square root, so the Tcl is the same everywhere.
L = ["wipe", "model BasicBuilder -ndm 3 -ndf 6"]
elements = 0


def element(text):
    global elements
    elements += 1
    name, rest = text.split(" ", 1)
    L.append(f"element {name} {elements} {rest}")
    return elements


def node(tag, x, ndf):
    L.append(f"node {tag} {x[0]!r} {x[1]!r} {x[2]!r} -ndf {ndf}")
    place[tag] = x


place = {}
# The panel: four plates of 1.5 mm, in the plane y = 0.
NX, NZ, S, PLATE, RHO = 4, 5, 0.6, 1.5e-3, 7.85
L += [f"nDMaterial J2PlateFibre 1 2.0e8 0.3 2.5e5 0.0 2.0e6 {RHO!r}",
      "section LayeredShell 1 4 " + " ".join(f"1 {PLATE!r}" for _ in range(4))]
panel = {}
for k in range(NZ + 1):
    for i in range(NX + 1):
        inside = 0 < i < NX and 0 < k < NZ
        panel[(i, k)] = 100 + (NX + 1) * k + i
        node(panel[(i, k)], (round(S * i + (0.07 * (-1) ** k if inside else 0.0), 6), 0.0,
                             round(S * k + (0.05 * (-1) ** i if inside else 0.0), 6)), 6)
rotary = dict.fromkeys(panel.values(), 0.0)
for k in range(NZ):
    for i in range(NX):
        a, b, c, d = panel[(i, k)], panel[(i + 1, k)], panel[(i + 1, k + 1)], panel[(i, k + 1)]
        for v in (((a, b, c), (a, c, d)) if (i + k) % 2 else ((a, b, d), (b, c, d))):
            element(f"ASDShellT3 {v[0]} {v[1]} {v[2]} 1")
            (x0, _, z0), (x1, _, z1), (x2, _, z2) = (place[t] for t in v)
            for t in v:
                rotary[t] += RHO * (4 * PLATE) ** 3 / 12.0 * 0.5 * ((x1 - x0) * (z2 - z0) - (x2 - x0) * (z1 - z0)) / 3.0
L += [f"fix {t} {'1 1 1 1 1 1' if k == 0 else '0 1 0 1 0 1'}" for (i, k), t in panel.items()]
for i in range(NX + 1):
    m, about_y = 60.0 / NX * (0.5 if i in (0, NX) else 1.0), rotary.pop(panel[(i, NZ)])
    L.append(f"mass {panel[(i, NZ)]} {m!r} 0.0 {m!r} 0.0 {about_y if o.rotary else 0.0!r} 0.0")  # one command a node: a second replaces it

# The stays: 500 mm2, 160 MPa and 120 MPa at the start.
L += ["uniaxialMaterial Elastic 1 2.0e8 0.0 0.0", "uniaxialMaterial InitStressMaterial 2 1 1.6e5",
      "uniaxialMaterial Elastic 3 2.0e8", "uniaxialMaterial InitStressMaterial 4 3 1.2e5"]
cables = []
for t, x in ((201, (-2.5, 0.0, 0.0)), (202, (4.9, 0.0, 0.0)), (203, (-1.8, 1.4, 0.0)), (204, (4.2, 1.4, 0.0))):
    node(t, x, 6)
    L.append(f"fix {t} 1 1 1 1 1 1")
left, right = panel[(0, NZ)], panel[(NX, NZ)]
cables += [element(f"corotTruss 201 {left} 5.0e-4 2 -rho 0.004"), element(f"corotTruss 202 {right} 5.0e-4 2 -rho 0.004"),
           element(f"corotTruss {left} 203 5.0e-4 4 -rho 0.004 -doRayleigh 1"),
           element(f"corotTruss {right} 204 5.0e-4 4 -rho 0.004 -doRayleigh 1")]

# The block and its links.
L += ["uniaxialMaterial Steel01 11 90.0 2.5e4 0.05", "uniaxialMaterial Hardening 12 3.0e4 70.0 500.0 1500.0",
      "uniaxialMaterial Steel02 13 60.0 2.0e4 0.02 18.0 0.925 0.15", "uniaxialMaterial ElasticPP 14 2.0e4 1.5e-3",
      "uniaxialMaterial Elastic 15 6.0e4", "uniaxialMaterial Elastic 16 4.0e4", "uniaxialMaterial ElasticPP 17 5.0e4 8.0e-4"]
block = 300
node(block, (5.0, 0.3, 3.0), 6)
L.append(f"mass {block} 40.0 40.0 40.0 30.0 35.0 25.0")
links = []
for t, x, mats, dirs, orient in ((301, (4.2, -0.6, 2.0), "15 11 12 16 16 16", "1 2 3 4 5 6", "-orient 0.0 0.0 1.0"),
                                 (302, (6.1, -0.5, 2.0), "15 13 14", "1 2 3", ""),
                                 (303, (6.0, 1.4, 1.9), "15 14 11 16", "1 3 2 5", "-shearDist 0.3 0.3 -orient 1.0 0.0 0.2"),
                                 (304, (4.1, 1.2, 2.1), "15 12 13", "1 2 3", "-shearDist 0.8 0.8 -orient 0.0 1.0 0.0")):
    node(t, x, 6)
    L.append(f"fix {t} 1 1 1 1 1 1")
    links.append(element(f"twoNodeLink {t} {block} -mat {mats} -dir {dirs} {orient}".rstrip()))
links.append(element(f"twoNodeLink {right} {block} -mat 17 -dir 1"))

# The bridge: 12 m, a sag of 1.5 m, the deck's weight of 50 kN every 2 m, so 300 kN across every piece of the main cable.
SPAN, SAG, WEIGHT, PIECES = 12.0, 1.5, 50.0, 6
H = WEIGHT / 2.0 * SPAN ** 2 / (8.0 * SAG)
Y = 4.0
L.append("model BasicBuilder -ndm 3 -ndf 3")
for i in range(PIECES + 1):
    x = 2.0 * i
    node(400 + i, (x, Y, 6.0 - 4.0 * SAG * x * (SPAN - x) / SPAN ** 2), 3)
    node(500 + i, (x, Y, 3.0), 3)
L += ["fix 400 1 1 1", "fix 406 1 1 1", "node 510 0.0 4.0 3.0 -ndf 3", "node 516 12.0 4.0 3.0 -ndf 3", "fix 510 1 1 1", "fix 516 1 1 1"]
area, hanger, tag = 1.0e-3, 1.0e-4, 20
for i in range(PIECES):
    a, b = place[400 + i], place[401 + i]
    length = sum((q - p) ** 2 for p, q in zip(a, b)) ** 0.5
    L.append(f"uniaxialMaterial InitStressMaterial {tag + i} 1 {H * length / 2.0 / area!r}")
    cables.append(element(f"corotTruss {400 + i} {401 + i} {area!r} {tag + i} -rho 0.008"))
L.append(f"uniaxialMaterial InitStressMaterial 30 1 {WEIGHT / hanger!r}")
for i in range(1, PIECES):
    cables.append(element(f"corotTruss {400 + i} {500 + i} {hanger!r} 30 -rho 0.001"))
L += ["uniaxialMaterial Elastic 31 2.0e5", "uniaxialMaterial ElasticPP 32 2.0e4 2.0e-4", "uniaxialMaterial Elastic 33 5.0e4"]
small = []
for i in range(PIECES):
    small.append(element(f"twoNodeLink {500 + i} {501 + i} -mat 31 -dir 1"))
for a, b in ((510, 500), (516, 506)):
    small.append(element(f"twoNodeLink {a} {b} -mat 32 32 33 -dir 1 2 3 -orient 0.6 0.8 0.0 -0.8 0.6 0.0"))
for i in range(PIECES + 1):
    if 0 < i < PIECES:
        L.append(f"mass {400 + i} 0.2 0.2 0.2")
    L.append(f"mass {500 + i} 5.0 5.0 5.0")

if o.rotary:  # the panel's other nodes
    L += [f"mass {t} 0.0 0.0 0.0 0.0 {m!r} 0.0" for t, m in sorted(rotary.items())]
L.append("rayleigh 0.4 0.0 0.0 0.0")
n = round(o.t_end * 80)
wave = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 0.8, 0.6, 0.4, 0.2]
wave += [-v for v in wave]
acc = [wave[s % 20] * min(1.0, s / 10.0, (n - s) / 10.0) for s in range(n + 1)]
times = " ".join(repr(s * 0.0125) for s in range(n + 1))
L += ["timeSeries Linear 1", "pattern Plain 1 1 {"]
L += [f"  load {panel[(i, NZ)]} 0.0 0.0 -40.0 0.0 0.0 0.0" for i in range(NX + 1)]
L += [f"  load {block} 15.0 25.0 -120.0 2.0 0.0 5.0"]
L += [f"  load {500 + i} 0.0 {1.5 * i!r} {-WEIGHT!r}" for i in range(1, PIECES)]
L.append("}")


def analysis(name, setup, before, loop):  # Femora's analysis block
    return f"""puts "Starting analysis : {name}"
constraints Transformation
numberer RCM
system UmfPack
test NormDispIncr 1.0e-12 30 0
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
bridge = [401, 403, 405, 500, 501, 503, 506]
L += [f"recorder Node -file solid.txt -precision 17 -time -node {left} {right} {block} -dof 1 2 3 4 5 6 disp",
      f"recorder Node -file bridge.txt -precision 17 -time -node {' '.join(map(str, bridge))} -dof 1 2 3 disp",
      *([f"recorder Element -file {name}.txt -precision 17 -time -dT 0.05 -ele {' '.join(map(str, tags))} {what}"
         for name, tags, what in (("cables", cables, "axialForce"), ("links", links, "globalForce"), ("small", small, "globalForce"))]
        if o.forces else ["recorder vtkhdf model.vtkhdf -dT 0.05 disp"]),
      f"timeSeries Path 2 -time {{{times}}} -values {{" + " ".join(repr(v) for v in acc) + "} -factor 9.0",
      "pattern UniformExcitation 2 1 -accel 2",
      f"timeSeries Path 3 -time {{{times}}} -values {{" + " ".join(repr(v) for v in acc) + "} -factor 1.0",
      "pattern Plain 3 3 {"]
L += [f"  load {500 + i} 0.0 {4.0 * (i - 2)!r} {60.0 if i % 2 else 40.0!r}" for i in range(1, PIECES)]
L.append("}")
L += analysis("shake", "integrator Newmark 0.5 0.25\nanalysis Transient",
              "proc FemoraAnalyzeTransientStep {dt level} {\n\tset Ok [analyze 1 $dt]\n\treturn $Ok\n}\nset FemoraAnalysisStep 0",
              f"while {{[getTime] < {o.t_end - 0.5 * o.dt:.6f}}} {{\n\tset Ok [FemoraAnalyzeTransientStep {o.dt!r} 0]")
L.append("exit")
(out / "model.tcl").write_text("\n".join(L) + "\n")
print(f"{len(place)} nodes, {elements} elements: {len(cables)} cables, {len(links) + len(small)} links; H {H!r}")
print("cables", *cables)
print("links", *links)
print("small", *small)
