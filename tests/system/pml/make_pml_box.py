#!/usr/bin/env python3
"""Write a soil box with a perfectly matched layer (Tcl, run by OpenSees and converted for FemoraX).

    make_pml_box.py <out_dir> [--half 4] [--depth 8] [--h 1] [--layers 3] [--pml General|Box|none]
                    [--damping 0.10] [--f0 25] [--t-end 0.3] [--dt 0.001] [--alpha-m A --beta-k B]
                    [--no-stretch] [--ricker <file>]

Lamb's problem in a box: elastic soil (Vs 200 m/s, nu 0.25, rho 2000) in stdBrick elements over
[-half, half]^2 x [-depth, 0], a vertical Ricker force (f0, t0 = 1.2 / f0) on the top centre node.
Around the sides and below it, `layers` layers of OpenSees' `element PML` (PML3DVISCOUS: m = 2,
R = 1e-8, the default Newmark parameters) on their own 9-DOF nodes, tied to the soil's interface nodes
by equalDOF 1 2 3, the outer faces fixed in all 9 DOFs, a Rayleigh region on the PML elements (Femora's
frequency Rayleigh between 0.2 and 20 Hz at the given ratio) -- as Femora's absorber writes it, except
that with `--pml General` each element gets its own reference point and normal (OpenSees' Box mesh type
classifies every element as if its centre were the origin: docs/deviations.md, "PML"). With
`--pml none` the box is the soil alone, its outer faces fixed (a large box is the reference). With
`--no-stretch` the layer's elements get `-alphabeta 0.0 0.0` (no stretching: what OpenSees' Box mesh type
gives every element). With `--ricker` the force's values are read from a stored file (one value per step,
tests/reference/data/system/pml/ricker_*.txt) instead of computed: math.exp is the platform's C library's,
whose last bits differ (Windows against glibc), and the stored OpenSees runs check the inputs' SHA-256.

Recorders: the vertical and radial displacement of surface nodes at 0, 1, 2, 3 m from the source and
of the node 3 m below it (Node recorder, `disp.txt`). Newmark (0.5, 0.25) with Newton, Femora's
analysis block form, so the converter (tests/system/femora_example/tcl_to_femorax.py) reads it.
"""
import argparse
import math
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--half", type=float, default=4.0)
ap.add_argument("--depth", type=float, default=8.0)
ap.add_argument("--h", type=float, default=1.0)
ap.add_argument("--layers", type=int, default=3)
ap.add_argument("--pml", choices=("General", "Box", "none"), default="General")
ap.add_argument("--damping", type=float, default=0.10)
ap.add_argument("--alpha-m", type=float, default=None)
ap.add_argument("--beta-k", type=float, default=None)
ap.add_argument("--f0", type=float, default=25.0)
ap.add_argument("--t-end", type=float, default=0.3)
ap.add_argument("--dt", type=float, default=0.001)
ap.add_argument("--force", type=float, default=1.0e6)
ap.add_argument("--no-stretch", action="store_true")
ap.add_argument("--ricker", help="the force's values, one per step, from this file (made by this script on Linux)")
o = ap.parse_args()
out = Path(o.out)
out.mkdir(parents=True, exist_ok=True)

E, nu, rho = 2.0e8, 0.25, 2000.0
h = o.h
n_half = round(o.half / h)
n_depth = round(o.depth / h)
nl = o.layers if o.pml != "none" else 0
T = nl * h
# Femora's frequency Rayleigh: the damping ratio at 0.2 and 20 Hz.
w1, w2 = 2 * math.pi * 0.2, 2 * math.pi * 20.0
alpha_m = 2 * o.damping * w1 * w2 / (w1 + w2) if o.alpha_m is None else o.alpha_m
beta_k = 2 * o.damping / (w1 + w2) if o.beta_k is None else o.beta_k

# Grid indices: i, j in [-n_half - nl, n_half + nl], k in [-n_depth - nl, 0] (k = 0 the surface).
I = range(-n_half - nl, n_half + nl + 1)
K = range(-n_depth - nl, 1)
nI = len(I)


def gid(i, j, k):
    return (i + n_half + nl) + nI * ((j + n_half + nl) + nI * (k + n_depth + nl))


def in_soil_node(i, j, k):
    return abs(i) <= n_half and abs(j) <= n_half and k >= -n_depth


def in_soil_elem(i, j, k):  # element with lower corner (i, j, k)
    return -n_half <= i < n_half and -n_half <= j < n_half and k >= -n_depth


L = ["wipe", "model BasicBuilder -ndm 3 -ndf 3"]
soil_tag = {}
for k in K:
    for j in I:
        for i in I:
            if in_soil_node(i, j, k):
                t = 1 + gid(i, j, k)
                soil_tag[(i, j, k)] = t
                L.append(f"node {t} {i * h} {j * h} {k * h} -ndf 3")
pml_tag = {}
offset = 10 ** (len(str(nI ** 3)) + 1)
if nl:
    L.append("model BasicBuilder -ndm 3 -ndf 9")
    for k in K:
        for j in I:
            for i in I:
                on_pml = not (abs(i) < n_half and abs(j) < n_half and k > -n_depth)
                if on_pml:
                    t = offset + 1 + gid(i, j, k)
                    pml_tag[(i, j, k)] = t
                    L.append(f"node {t} {i * h} {j * h} {k * h} -ndf 9")
L.append(f"nDMaterial ElasticIsotropic 1 {E} {nu} {rho}")
e = 1
pml_elements = []
for k in range(-n_depth - nl, 0):
    for j in range(-n_half - nl, n_half + nl):
        for i in range(-n_half - nl, n_half + nl):
            corners = [(i, j, k), (i + 1, j, k), (i + 1, j + 1, k), (i, j + 1, k),
                       (i, j, k + 1), (i + 1, j, k + 1), (i + 1, j + 1, k + 1), (i, j + 1, k + 1)]
            if in_soil_elem(i, j, k):
                n = " ".join(str(soil_tag[c]) for c in corners)
                L.append(f"element stdBrick {e} {n} 1 0.0 0.0 0.0")
            else:
                n = " ".join(str(pml_tag[c]) for c in corners)
                if o.pml == "Box":
                    mesh = f"Box 0.0 0.0 0.0 {2 * o.half} {2 * o.half} {o.depth}"
                else:
                    cx, cy, cz = (i + 0.5) * h, (j + 0.5) * h, (k + 0.5) * h
                    sx = -1 if cx < -o.half else (1 if cx > o.half else 0)
                    sy = -1 if cy < -o.half else (1 if cy > o.half else 0)
                    sz = -1 if cz < -o.depth else 0
                    xr = (sx * o.half, sy * o.half, -o.depth if sz else 0.0)
                    mesh = f"General {xr[0]} {xr[1]} {xr[2]} {float(sx)} {float(sy)} {float(sz)}"
                prof = "-alphabeta 0.0 0.0" if o.no_stretch else "-m 2.0 -R 1e-8"
                L.append(f"element PML {e} {n} 1 {T} {mesh} -Newmark 0.5 0.25 {1 / 12} {1 / 48} {prof}")
                pml_elements.append(e)
            e += 1
if pml_elements:
    L.append(f'eval "region 1 -ele {" ".join(map(str, pml_elements))} -rayleigh {alpha_m} {beta_k} 0.0 0.0"')
    for (c, t) in pml_tag.items():
        if c in soil_tag:
            L.append(f"equalDOF {soil_tag[c]} {t} 1 2 3")
    # The outer faces: every DOF (Femora's absorber).
    for (c, t) in pml_tag.items():
        i, j, k = c
        if abs(i) == n_half + nl or abs(j) == n_half + nl or k == -n_depth - nl:
            L.append(f"fix {t} 1 1 1 1 1 1 1 1 1")
else:
    for (c, t) in soil_tag.items():
        i, j, k = c
        if abs(i) == n_half or abs(j) == n_half or k == -n_depth:
            L.append(f"fix {t} 1 1 1")
# The Ricker force on the top centre node.
t0 = 1.2 / o.f0
nt = round(o.t_end / o.dt)
times = [n * o.dt for n in range(nt + 1)]
if o.ricker:
    vals = [float(v) for v in Path(o.ricker).read_text(encoding="utf-8").split()]
    if len(vals) != len(times):
        raise SystemExit(f"{o.ricker}: {len(vals)} values, {len(times)} steps")
else:
    vals = []
    for t in times:
        a = (math.pi * o.f0 * (t - t0)) ** 2
        vals.append((1 - 2 * a) * math.exp(-a))
(out / "ricker.txt").write_text("\n".join(f"{v:.17g}" for v in vals) + "\n", newline="\n")
(out / "ricker_time.txt").write_text("\n".join(f"{t:.17g}" for t in times) + "\n", newline="\n")
L.append("timeSeries Path 1 -filePath ricker.txt -fileTime ricker_time.txt -factor 1.0")
L.append("pattern Plain 1 1 {")
L.append(f"  load {soil_tag[(0, 0, 0)]} 0.0 0.0 {-o.force}")
L.append("}")
obs = [soil_tag[(r, 0, 0)] for r in range(0, min(4, n_half + 1))] + [soil_tag[(0, 0, -min(3, n_depth))]]
L.append(f"recorder Node -file disp.txt -precision 16 -time -node {' '.join(map(str, obs))} -dof 1 3 disp")
L += f"""puts "Starting analysis : dynamic"
constraints Transformation
numberer RCM
system UmfPack
test NormDispIncr 1e-12 20
algorithm Newton
integrator Newmark 0.5 0.25
analysis Transient
proc FemoraAnalyzeTransientStep {{dt level}} {{
	set Ok [analyze 1 $dt]
	return $Ok
}}
set FemoraAnalysisStep 0
while {{[getTime] < {o.t_end - 0.5 * o.dt:.6f}}} {{
	set Ok [FemoraAnalyzeTransientStep {o.dt} 0]
	if {{$Ok != 0}} {{
		error "analysis failed"
	}}
	incr FemoraAnalysisStep
}}
wipeAnalysis""".splitlines()
L.append("exit")
(out / "pml.tcl").write_text("\n".join(L) + "\n", newline="\n")
print(f"{out / 'pml.tcl'}: {e - 1} elements ({len(pml_elements)} PML), {len(soil_tag)} soil nodes, "
      f"{len(pml_tag)} PML nodes; Rayleigh in the PML alphaM {alpha_m:.6g} betaK {beta_k:.6g}")
