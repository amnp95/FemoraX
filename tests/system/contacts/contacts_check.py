#!/usr/bin/env python3
"""Contacts solved in the step (schema 1.27; docs/design.md, "Contacts solved in the step") through a model file.

    contacts_check.py <femorax> <work dir>

Three blocks, 2 x 2 x 1 m of four stdBricks (kN, m, t, s), a hundred times as stiff as concrete, stand on the ground with friction
0.3. After a gravity step every node is pushed sideways by a share of its own weight, all at once:
- "stop": NodeContact pairs with fixed ground nodes, pushed by 0.4 of its weight, a wall 2 mm away (NodeContact without `gaps`);
- "tetrahedron": EmbeddedNodeContact with `solved` on one fixed tetrahedron, pushed by 0.4 of its weight, no wall;
- "stands": as the first, pushed by 0.2 of its weight: friction holds it.
Against the closed form: a sliding rigid block moves by (0.4 - 0.3) g t^2 / 2; no node passes the ground or the wall; the VTKHDF file
holds the bricks only. An elastic block swings while it slides and parts of it stick for moments: after 0.12 s and 7.1 mm it is
6.1e-5 m ahead with concrete's stiffness, 9.9e-6 with 100 times it and 1.1e-6 with 10,000 times, whatever the step.
"""
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "schema" / "v0"))
import writer as w  # noqa: E402

G, RHO, MU, WALL, T_END = 9.81, 2.4, 0.3, 2.0e-3, 0.12
femorax, work = sys.argv[1], Path(sys.argv[2])
work.mkdir(parents=True, exist_ok=True)

xyz, fixed, bricks, loads, elements = [], [], [], [], {}
next_element = 1


def node(p, fix=False):
    xyz.append(p)
    if fix:
        fixed.append(len(xyz))
    return len(xyz)


def group(name, attrs, connectivity, **data):
    global next_element
    tags = w.i32(np.arange(next_element, next_element + len(connectivity)))
    next_element += len(connectivity)
    elements[name] = w.node(attrs=attrs, data={"tags": tags, "connectivity": w.i32(connectivity), **data})
    return tags


def block(name, y0, push, wall, tetrahedron):
    """Returns the block's nodes, those on the ground and those facing the wall."""
    n = {(i, j, k): node((float(i), y0 + j, float(k))) for k in range(2) for j in range(3) for i in range(3)}
    corners = [(0, 0), (1, 0), (1, 1), (0, 1)]
    bricks.extend([[n[i + a, j + b, k] for k in (0, 1) for a, b in corners] for j in range(2) for i in range(2)])
    share = {key: RHO * 0.125 * (1 + (key[0] == 1)) * (1 + (key[1] == 1)) for key in n}
    loads.extend((n[key], push * G * m) for key, m in share.items())
    feet = [n[key] for key in n if key[2] == 0]
    up = np.tile([0.0, 0.0, 1.0], (len(feet), 1))
    if tetrahedron:
        host = [node((x, y0 + y, z), fix=True) for x, y, z in ((-10.0, -10.0, 0.0), (20.0, -10.0, 0.0), (0.0, 30.0, 0.0), (0.0, 0.0, -10.0))]
        group(name + "_ground", {"type": "EmbeddedNodeContact", "solved": w.u8(1), "mu": w.f64(MU)}, [[f, *host] for f in feet], orient=w.f64(up))
    else:
        ground = [node(xyz[f - 1], fix=True) for f in feet]
        group(name + "_ground", {"type": "NodeContact", "mu": w.f64(MU)}, list(zip(ground, feet)), normals=w.f64(up))
    front = [n[key] for key in n if key[0] == 2]
    if wall:
        stops = [node((xyz[f - 1][0] + WALL, *xyz[f - 1][1:]), fix=True) for f in front]
        group(name + "_wall", {"type": "NodeContact"}, list(zip(front, stops)), normals=w.f64(np.tile([1.0, 0.0, 0.0], (len(front), 1))))
    return list(n.values()), feet, front


blocks = {"stop": block("stop", 0.0, 0.4, True, False), "tetrahedron": block("tetrahedron", 50.0, 0.4, False, True),
          "stands": block("stands", 100.0, 0.2, False, False)}
group("blocks", {"type": "stdBrick", "material": w.i32(1), "lumped": w.u8(1), "body_force": w.f64([0.0, 0.0, -RHO * G])}, bricks)
moving = [t for nodes, _, _ in blocks.values() for t in nodes]
steps = [("gravity", {}), ("pattern", {"tag": w.i32(1)}), ("recorder", {"name": "nodes"}), ("recorder", {"name": "mesh"}),
         ("dynamic", {"final_time": w.f64(T_END)})]
w.write(work / "model.femorax.h5", w.node(attrs=w.root_attrs("contacts"), groups={
    "nodes": w.node(data={"tags": w.i32(np.arange(1, len(xyz) + 1)), "coords": w.f64(np.array(xyz)), "ndf": w.i32(np.full(len(xyz), 3))}),
    "materials": w.node(groups={"nd": w.node(groups={"1": w.node(attrs={
        "type": "ElasticIsotropic", "E": w.f64(3.0e9), "nu": w.f64(0.2), "rho": w.f64(RHO)})})}),
    "elements": w.node(groups=elements),
    "constraints": w.node(groups={"sp": w.node(groups={"fix": w.node(data={
        "node": w.i32(np.repeat(fixed, 3)), "dof": w.i32(np.tile([1, 2, 3], len(fixed)))})})}),
    "time_series": w.node(groups={"1": w.node(attrs={"type": "Constant"})}),
    "patterns": w.node(groups={"1": w.node(attrs={"type": "Plain", "time_series": w.i32(1)}, data={
        "node": w.i32([t for t, _ in loads]), "dof": w.i32(np.ones(len(loads))), "value": w.f64([f for _, f in loads])})}),
    "recorders": w.node(groups={
        "nodes": w.node(attrs={"type": "Node", "file": "nodes.txt", "response": "disp", "time": w.u8(1)},
                        data={"nodes": w.i32(moving), "dofs": w.i32([1, 2, 3])}),
        "mesh": w.node(attrs={"type": "VTKHDF", "file": "mesh.vtkhdf", "dT": w.f64(0.02), "responses": "disp"})}),
    "process": w.node(groups={f"{i:06d}": w.node(attrs={"kind": kind, **attrs}) for i, (kind, attrs) in enumerate(steps)}),
}))

for command in ("check", "run"):
    done = subprocess.run([femorax, command, "model.femorax.h5"], cwd=work, capture_output=True, text=True)
    print(done.stdout + done.stderr)
    if done.returncode:
        sys.exit(f"femorax {command} ended with exit code {done.returncode}")
out = np.loadtxt(work / "nodes.txt")
t, u = out[:, 0], out[:, 1:].reshape(len(out), len(moving), 3)
at = {tag: i for i, tag in enumerate(moving)}
of = {name: [u[:, [at[x] for x in part]] for part in parts] for name, parts in blocks.items()}
failed = False


def check(what, value, limit):
    global failed
    good = value <= limit
    failed |= not good
    print(f"{'ok  ' if good else 'FAIL'} {what}: {value:.3e} (limit {limit:.1e})")


free = 0.5 * (0.4 - MU) * G * t**2
sliding = free < 0.95 * WALL
print(f"{len(t)} records to {t[-1]:.4f} s")
for name in ("stop", "tetrahedron"):
    until = sliding if name == "stop" else np.full(len(t), True)
    mean = of[name][0][:, :, 0].mean(axis=1)
    check(f"{name}: slides as the closed form, m", np.abs(mean - free)[until].max(), 2.0e-5)
check("stop: past the wall, m", (of["stop"][2][:, :, 0] - WALL).max(), 1.0e-9)
check("stop: short of the wall at its nearest, m", WALL - of["stop"][2][:, :, 0].max(), 1.0e-9)
check("stands: moves, m", np.abs(of["stands"][0][:, :, 0]).max(), 5.0e-6)
for name, (_, feet, _) in of.items():
    check(f"{name}: into the ground, m", -feet[:, :, 2].min(), 1.0e-9)
with h5py.File(work / "mesh.vtkhdf", "r") as f:
    cells = int(f["VTKHDF/NumberOfCells"][0])
check("cells in the VTKHDF file that are not bricks", abs(cells - len(bricks)), 0)
sys.exit(1 if failed else 0)
