#!/usr/bin/env python3
"""A soil-structure model with every part that must be found again when a model is cut, on several processes against one:

    soil_structure.py <femorax> <work dir> --mpiexec <path> --processes N [--tolerance 1e-8] [--springs 1|2] [--implicit dt] [--write-only]

- a block of soil in 2 m bricks with a hole of 4 x 4 x 4 m in the middle of its surface, filled with 1 m bricks whose outer nodes
  are embedded in the coarse bricks around them (a mesh transition), and an absorbing layer (PML) around the block;
- three piles in two interfaces, one in the fine bricks and two in the coarse ones, the first with a cap on a rigid link;
- a frame on that cap and on a column whose base is embedded in the fine bricks, a rigid diaphragm on top; a column beside it
  embedded by four corners with its rotations, and a stop between the two (NodeContact) that closes when they sway;
- a block of two bricks that rests on the ground (EmbeddedNodeContact, solved in the step) and slides; a rigid link between two nodes
  of the ground.

At rest under its weight first (relaxation), then the block set down and the stop put in (an activate step), then two short forces,
on the frame and on the block, explicit. The mesh, the
displacements, accelerations and stresses of the VTKHDF file and the recorded nodes must be those of one process within the
tolerance (of each one's peak; 1e-5 for the nodes' text file), however the file is read: whole by every process, or its part by each (--distributed).
--springs: the block on contact springs (1: updated in the step, 2: IMPL-EX) in place of contacts solved in the step; --implicit: Newmark
at dt in place of the explicit stage, with contact springs and without the stop.
"""
import argparse
import itertools
import os
import shutil
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "schema" / "v0"))
import writer as w  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("femorax")
ap.add_argument("work")
ap.add_argument("--mpiexec")
ap.add_argument("--processes", type=int, default=2)
ap.add_argument("--tolerance", type=float, default=1e-8)
ap.add_argument("--springs", type=int, default=0)
ap.add_argument("--implicit", type=float, default=0.0)
ap.add_argument("--write-only", action="store_true")
o = ap.parse_args()
if o.implicit and not o.springs:
    o.springs = 1
work, femorax = Path(o.work).resolve(), str(Path(o.femorax).resolve())
shutil.rmtree(work, ignore_errors=True)
work.mkdir(parents=True)

xyz, ndf, elements, group = {}, {}, {}, {}
next_node, next_element = itertools.count(1), itertools.count(1)


def node(x, y, z, dofs=3):
    n = next(next_node)
    xyz[n], ndf[n] = (float(x), float(y), float(z)), dofs
    return n


def element(name, *nodes):
    e = next(next_element)
    elements[e] = nodes
    group.setdefault(name, []).append(e)
    return e


def brick(grid, i, j, k):
    return [grid[c] for c in ((i, j, k), (i + 1, j, k), (i + 1, j + 1, k), (i, j + 1, k),
                              (i, j, k + 1), (i + 1, j, k + 1), (i + 1, j + 1, k + 1), (i, j + 1, k + 1))]


# The coarse block: 2 m bricks over [-6, 6] x [-6, 6] x [-8, 0] without the hole; indices from its corner.
def hole(i, j, k):
    return i in (2, 3) and j in (2, 3) and k in (2, 3)


cells = [c for c in itertools.product(range(6), range(6), range(4)) if not hole(*c)]
corners = sorted({(i + a, j + b, k + c) for i, j, k in cells for a, b, c in itertools.product((0, 1), repeat=3)}, key=lambda c: c[::-1])
coarse = {c: node(2 * c[0] - 6, 2 * c[1] - 6, 2 * c[2] - 8) for c in corners}
coarse_brick = {c: element("coarse", *brick(coarse, *c)) for c in sorted(cells, key=lambda c: c[::-1])}
# The fine bricks in the hole, on nodes of their own; the outer ones embedded in the coarse brick beside or below them.
fine = {(i, j, k): node(i - 2, j - 2, k - 4) for k in range(5) for j in range(5) for i in range(5)}
for k, j, i in itertools.product(range(4), repeat=3):
    element("fine", *brick(fine, i, j, k))
embedded = []  # node, host, rot, corners
for (i, j, k), n in fine.items():
    if i in (0, 4) or j in (0, 4) or k == 0:
        at = [1 if i == 0 else 4 if i == 4 else 2 + i // 2, 1 if j == 0 and i not in (0, 4) else 4 if j == 4 and i not in (0, 4) else min(2 + j // 2, 3),
              min(2 + k // 2, 3)]
        if i not in (0, 4) and j not in (0, 4):
            at[2] = 1
        embedded.append((n, coarse_brick[tuple(at)], 0, (0, 0, 0, 0)))
# The absorbing layer: one row of 2 m bricks around the block, on nodes of its own, tied to it.
layer = {}
ties, fixes = [], []
for k, j, i in itertools.product(range(-1, 4), range(-1, 7), range(-1, 7)):
    if 0 <= i < 6 and 0 <= j < 6 and k >= 0:
        continue
    for a, b, c in itertools.product((0, 1), repeat=3):
        q = (i + a, j + b, k + c)
        if q not in layer:
            layer[q] = node(2 * q[0] - 6, 2 * q[1] - 6, 2 * q[2] - 8, 9)
            if q in coarse:
                ties.append((coarse[q], layer[q]))
            if q[0] in (-1, 7) or q[1] in (-1, 7) or q[2] == -1:
                fixes.append(layer[q])
    element("layer", *brick(layer, i, j, k))


def member(name, *points):
    """Beams through the points (nodes, or places of new 6-DOF nodes); the nodes."""
    ns = [p if isinstance(p, int) else node(*p, 6) for p in points]
    for a, b in zip(ns, ns[1:]):
        element(name, a, b)
    return ns


piles = [member("piles", *((0.5, 0.4, -z) for z in range(4))), member("piles", *((-4.9, -4.8, -2.0 * z) for z in range(4))),
         member("piles", *((4.9, -3.1, -2.0 * z) for z in range(3)))]
pile_elements = [group["piles"][:3], group["piles"][3:]]  # the third pile with the second
cap = node(0.7, 0.5, 0.5, 6)
first = member("columns", cap, (0.7, 0.5, 2.0), (0.7, 0.5, 3.5))
second = member("columns", (-1.4, 0.6, -0.5), (-1.4, 0.6, 1.5), (-1.4, 0.6, 3.5))
embedded.append((second[0], next(e for e in group["fine"] if elements[e][0] == fine[(0, 2, 3)]), 0, (0, 0, 0, 0)))
floor = node(-0.3, 0.55, 3.5, 6)  # the diaphragm's master: only its motion in the plane has a stiffness
beside = member("columns", (2.9, 0.7, -0.4), (2.9, 0.7, 1.5), (2.9, 0.7, 3.5))
links = [(piles[0][0], cap, 1)]  # master, slave, type


def corner_tetrahedron(at, x):
    """Four corners of a coarse brick around x."""
    c = [coarse[tuple(np.add(at, d))] for d in itertools.product((0, 1), repeat=3)]  # x slowest, z fastest
    for path in itertools.permutations((4, 2, 1)):
        t = [c[0], c[path[0]], c[path[0] + path[1]], c[7]]
        p = np.array([xyz[n] for n in t])
        s = np.linalg.solve((p[1:] - p[0]).T, np.subtract(x, p[0]))
        if min(s.min(), 1 - s.sum()) > -1e-9:
            if np.linalg.det((p[1:] - p[0]).T) < 0:
                t[1], t[2] = t[2], t[1]
            return t
    raise ValueError(x)


embedded.append((beside[0], -1, 1, tuple(corner_tetrahedron((4, 3, 3), xyz[beside[0]]))))
if not o.implicit:
    element("stops", first[-1], beside[-1])
# The block on the ground.
resting = {(i, j, k): node(3.2 + i, 3.3 + j, k) for k in range(2) for j in range(2) for i in range(3)}
for i in range(2):
    element("block", *brick(resting, i, 0, 0))
for (i, j, k), n in resting.items():
    if k == 0:
        x = xyz[n]
        element("contacts", n, *corner_tetrahedron((int(x[0] + 6) // 2, int(x[1] + 6) // 2, 3), x))
links.append((coarse[(1, 4, 4)], coarse[(1, 5, 4)], 2))

E, nu, rho = 1.2e5, 0.3, 1.9
times = np.linspace(0.0, 0.3, 301)
pulse = np.where(times < 0.1, np.sin(np.pi * times / 0.1) ** 2, 0.0)
material = {"type": "ElasticIsotropic", "E": w.f64(E), "nu": w.f64(nu), "rho": w.f64(rho)}
hard = material | {"E": w.f64(3.0e6), "rho": w.f64(2.4)}


def solid(name, tag, weight):
    return w.node({"type": "stdBrick", "material": w.i32(tag), "body_force": w.f64([0.0, 0.0, -9.81 * weight]), "lumped": w.u8(True)}, listed(name))


def listed(name):
    e = group[name]
    return {"tags": w.i32(e), "connectivity": w.i32([elements[x] for x in e])}


def beams(name):
    return w.node({"type": "dispBeamColumn", "section": w.i32(1 if name == "piles" else 2), "transformation": w.i32(1),
                   "integration_points": w.i32(3), "density": w.f64(2.5)}, listed(name))


def section(e, a, i):
    return w.node({"type": "Elastic", "E": w.f64(e), "A": w.f64(a), "Iz": w.f64(i), "Iy": w.f64(i), "G": w.f64(e / 2.5), "J": w.f64(2 * i)})


def forces(series, rows):
    n, d, v = zip(*rows)
    return w.node({"type": "Plain", "time_series": w.i32(series)}, {"node": w.i32(n), "dof": w.i32(d), "value": w.f64(v)})


def table(rows, names):
    return w.node(data={name: w.i32(np.array(column)) for name, column in zip(names, zip(*rows))})


every = sorted(xyz)
rows = [(floor, d, 6.0) for d in (1, 2)] + [(floor, 6, 2.0)] + [(cap, d, 1.5) for d in (1, 2, 3)] + \
       [(beside[-1], d, 3.0) for d in (1, 2, 3)] + [(fine[(4, 2, 4)], d, 0.8) for d in (1, 2, 3)] + [(coarse[(6, 3, 4)], 1, 0.7)]
mass = w.node(data={"node": w.i32([r[0] for r in rows]), "dof": w.i32([r[1] for r in rows]), "value": w.f64([r[2] for r in rows])})
stations = [floor, first[-1], second[0], beside[-1], cap, piles[0][2], piles[1][3], fine[(4, 4, 4)], fine[(2, 2, 2)], coarse[(1, 5, 4)], resting[(0, 0, 0)],
            resting[(2, 1, 1)]]
steps = [("recorder", {"name": "stations"}), ("gravity", {"plastic": w.u8(False), "tolerance": w.f64(1e-12)}), ("activate", {}),
         ("recorder", {"name": "model"}), ("pattern", {"tag": w.i32(1)}), ("dynamic", {"final_time": w.f64(0.25)} | ({"scheme": "implicit", "dt": w.f64(o.implicit)} if o.implicit else {}))]
later = w.i32(sorted(group["block"] + group["contacts"] + group.get("stops", [])))  # what the activate step adds
tree = w.node(w.root_attrs("soil_structure", "tests/parallel/soil_structure.py"), groups={
    "nodes": w.node(data={"tags": w.i32(every), "coords": w.f64([xyz[n] for n in every]), "ndf": w.i32([ndf[n] for n in every])}),
    "materials": w.node(groups={"nd": w.node(groups={"1": w.node(material), "2": w.node(hard)})}),
    "sections": w.node(groups={"1": section(3.0e7, 0.25, 5.0e-3), "2": section(3.0e7, 0.09, 6.8e-4)}),
    "transformations": w.node(groups={"1": w.node({"type": "Linear", "vecxz": w.f64([1.0, 0.0, 0.0])})}),
    "elements": w.node(groups={
        "a_contacts": w.node({"type": "EmbeddedNodeContact", "mu": w.f64(0.4)} |
                             ({"Kn": w.f64(4.0e5), "Kt": w.f64(2.0e5), "int_type": w.i32(o.springs - 1)} if o.springs else {"solved": w.u8(True)}),
                             listed("contacts") | {"orient": w.f64([[0.0, 0.0, 1.0]] * len(group["contacts"]))}),
        "b_coarse": solid("coarse", 1, rho), "c_columns": beams("columns"), "d_fine": solid("fine", 1, rho),
        "e_layer": w.node({"type": "PML", "material": w.i32(1), "thickness": w.f64(2.0), "mesh_type": "Box",
                           "mesh_parameters": w.f64([0.0, 0.0, 0.0, 12.0, 12.0, 8.0])}, listed("layer")),
        "f_piles": beams("piles"),
        "h_block": solid("block", 2, 2.4)} | ({} if o.implicit else {
        "g_stops": w.node({"type": "NodeContact", "mu": w.f64(0.3)}, listed("stops") | {"normals": w.f64([[1.0, 0.0, 0.0]]), "gaps": w.f64([2.0e-4])})})),
    "mass": mass,
    "constraints": w.node(groups={
        "sp": w.node(groups={"fix": table([(n, d) for n in fixes for d in range(1, 10)] + [(floor, d) for d in (3, 4, 5)], ("node", "dof"))}),
        "mp": w.node(groups={
            "equal_dof": table([(a, b, d) for a, b in ties for d in (1, 2, 3)], ("retained", "constrained", "dof")),
            "rigid_link": table(links, ("master", "slave", "type")),
            "rigid_diaphragm": w.node(groups={"000000": w.node({"perp": w.i32(3), "master": w.i32(floor)}, {"slaves": w.i32([first[-1], second[-1]])})}),
            "embedded_node": table(embedded, ("node", "host", "rot", "corners"))})}),
    "interfaces": w.node(groups={"piles": w.node(groups={
        f"{i:06d}": w.node({"radius": w.f64(0.3), "name": name}, {"elements": w.i32(e)}) for i, (name, e) in enumerate(zip(("cap", "ground"), pile_elements))})}),
    "damping": w.node(groups={"rayleigh": w.node(groups={
        f"{i:06d}": w.node({"alphaM": w.f64(a), "betaK": w.f64(0.0), "betaKinit": w.f64(0.0), "betaKcomm": w.f64(0.0)},
                           {"elements": w.i32(sorted(sum((group[g] for g in names), [])))})
        for i, (a, names) in enumerate(((0.5, ("coarse", "fine", "block")), (1.0, ("piles", "columns")), (0.25, ("layer",))))})}),
    "time_series": w.node(groups={"1": w.node({"type": "Path"}, {"time": w.f64(times), "values": w.f64(pulse)})}),
    "patterns": w.node(groups={"1": forces(1, [(floor, 1, 300.0), (floor, 2, 90.0), (coarse[(1, 1, 4)], 3, -80.0), (fine[(4, 1, 4)], 1, 40.0)] +
                                           [(resting[(i, j, 1)], 1, 14.0) for i in range(3) for j in range(2)])}),
    "recorders": w.node(groups={
        "stations": w.node({"type": "Node", "file": "stations.txt", "response": "disp", "time": w.u8(True)}, {"nodes": w.i32(stations), "dofs": w.i32([1, 2, 3])}),
        "model": w.node({"type": "VTKHDF", "file": "model.vtkhdf", "dT": w.f64(0.01), "responses": "disp accel stress3D6 force3D"})}),
    "process": w.node(groups={f"{i:06d}": w.node({"kind": kind} | attrs, {"elements": later} if kind == "activate" else {}) for i, (kind, attrs) in enumerate(steps)})})
w.write(work / "m.femorax.h5", tree)
if o.write_only:
    sys.exit(0)


def run(name, launcher, options):
    d = work / name
    d.mkdir()
    r = subprocess.run(launcher + [femorax, "run", str(work / "m.femorax.h5")] + options, cwd=d, text=True, capture_output=True,
                       env={**os.environ, "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "2"), "OMP_PROC_BIND": "false",
                            "FEMORAX_CONTACT_TOLERANCE": "1e-12", "FEMORAX_CONTACT_SWEEPS": "5000"})
    (d / "run.log").write_text(r.stdout + r.stderr)
    if r.returncode:
        sys.exit(f"{name}: exit {r.returncode}\n{r.stdout[-6000:]}\n{r.stderr[-6000:]}")
    with h5py.File(d / "model.vtkhdf") as f:
        f = f["VTKHDF"]
        mesh = {k: f[k][()] for k in ("Connectivity", "Offsets", "Types", "Points", "CellData/eleTags", "PointData/nodeTags", "Steps/Values")}
        fields = {k: f[k][()] for k in ("PointData/displacement", "PointData/acceleration", "CellData/stress3D6", "CellData/force3D")}
    return mesh, fields | {"stations": np.loadtxt(d / "stations.txt")[:, 1:]}


mesh, one = run("one", [], [])
sway = one["stations"].reshape(len(one["stations"]), -1, 3)
print(f"== {len(every)} nodes, {len(elements)} elements; the floor sways {1e3 * np.abs(sway[:, 0, 0] - sway[0, 0, 0]).max():.2f} mm, "
      f"the block slides {1e3 * np.abs(sway[:, 10, 0] - sway[0, 10, 0]).max():.2f} mm")
ok = True
if o.mpiexec:
    mpi = [o.mpiexec, "-n", str(o.processes), "--bind-to", "none", "--oversubscribe"]
    for name, options in (("whole", []), ("blocks", ["--distributed"])):
        other, many = run(name, mpi, options)
        same = all(np.array_equal(mesh[k], other[k]) for k in mesh)
        off = {k: np.abs(many[k] - one[k]).max() / np.abs(one[k]).max() for k in one}
        good = same and all(v <= (1e-5 if k == "stations" else o.tolerance) for k, v in off.items())  # (that file has six digits)
        print(f"== {o.processes} processes ({name}): mesh {'the same' if same else 'DIFFERENT'}; of the peak: " +
              ", ".join(f"{k.split('/')[-1]} {v:.1e}" for k, v in off.items()) + ("" if good else " FAILED"))
        ok &= good
sys.exit(0 if ok else 1)
