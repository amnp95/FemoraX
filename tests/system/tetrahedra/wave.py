#!/usr/bin/env python3
"""A shaken soil layer against its exact solution, with bricks and with tetrahedra; no other program is involved.

    wave.py <femorax> <work dir> [--cells 20 40] [--elements stdBrick FourNodeTetrahedron ...] [--check]
            [--mpiexec <program> --processes N]

An elastic layer (H 20 m, Vs 200 m/s, nu 0.3) stands on a rigid base that moves by g(t) = exp(-((t - 6 tau) / tau)^2),
tau 0.03 s (up to about 15 Hz). The surface's exact motion is the sum of the wave's reflections,

    u(t) = 2 [g(t - H/c) - g(t - 3 H/c) + g(t - 5 H/c) - ...],

and the recorder gives it relative to the base, u - g. The model is a column of 2 x 2 cells, N cells high, the sides tied
level by level (the layer's motion depends on the depth only); each cell is a brick or six tetrahedra. Explicit, at 0.9 of
the stable step FemoraX finds, for 1.2 s (six passages of the wave up and down).

Prints each run's largest error over the surface's largest motion. With --check: with the finest cells every element's
error must be below its bound (BOUNDS, for 0.5 m), and a third or less of that with cells twice as large (second order: a
quarter). With --processes: each model also on N processes, each reading its part of the file (femorax run --distributed),
whose surface motion must be the one process's within 1e-9 of its largest.
"""
import argparse
import itertools
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "schema" / "v0"))
import writer as w  # noqa: E402

H, C, NU, RHO, TAU, T_END = 20.0, 200.0, 0.3, 2.0, 0.03, 1.2
EDGES = ((0, 1), (1, 2), (2, 0), (0, 3), (2, 3), (1, 3))
# The largest error allowed with 40 cells (0.5 m); the runs give 0.0307, 0.0307, 0.0332 and 0.0044 (2026-12-24).
BOUNDS = {"stdBrick": 0.035, "SSPbrick": 0.035, "FourNodeTetrahedron": 0.037, "TenNodeTetrahedron": 0.005}


def base(t):
    return np.exp(-((t - 6 * TAU) / TAU) ** 2)


def surface(t):
    """The exact motion of the surface relative to the base."""
    u = np.zeros_like(t)
    for n in range(int(T_END * C / (2 * H)) + 2):
        s = t - (2 * n + 1) * H / C
        u += np.where(s > 0, 2 * (-1) ** n * base(s), 0.0)
    return u - base(t)


def mesh(kind, n):
    """Nodes (on a grid of half cells), connectivity, for a column of 2 x 2 x n cells."""
    index = {}

    def node(p):
        return index.setdefault(p, len(index) + 1)

    conn = []
    for k, j, i in itertools.product(range(n), range(2), range(2)):
        a = (2 * i, 2 * j, 2 * k)
        if kind.endswith("rick"):
            c = [(0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0), (0, 0, 2), (2, 0, 2), (2, 2, 2), (0, 2, 2)]
            conn.append([node(tuple(p + q for p, q in zip(a, d))) for d in c])
            continue
        for order in itertools.permutations(range(3)):
            v = [a]
            for axis in order:
                v.append(tuple(x + 2 * (d == axis) for d, x in enumerate(v[-1])))
            if order in ((0, 2, 1), (1, 0, 2), (2, 1, 0)):
                v[1], v[2] = v[2], v[1]
            if kind == "TenNodeTetrahedron":
                v += [tuple((p + q) // 2 for p, q in zip(v[x], v[y])) for x, y in EDGES]
            conn.append([node(p) for p in v])
    return index, conn


def write(path, kind, n):
    index, conn = mesh(kind, n)
    h = H / n
    G = RHO * C * C
    levels, fix = {}, []
    for p, t in index.items():
        if p[2] == 0:
            fix.append(t)
        elif p[0] in (0, 4) or p[1] in (0, 4):
            levels.setdefault(p[2], []).append(t)
    top = index[(0, 0, 2 * n)]
    ties = [(ts[0], t) for ts in levels.values() for t in ts[1:]]
    dts = 1.0e-4
    t = np.arange(round(T_END / dts) + 1) * dts
    x = (t - 6 * TAU) / TAU
    acc = (4 * x * x - 2) / TAU ** 2 * base(t)  # g''
    group = {"type": kind, "material": w.i32(1), "body_force": w.f64([0.0, 0.0, 0.0])}
    if kind != "SSPbrick":
        group["lumped"] = w.u8(True)
    tags = list(index.values())
    tree = w.node(attrs=w.root_attrs("tetrahedra_wave"), groups={
        "nodes": w.node(data={"tags": w.i32(tags), "coords": w.f64([[0.5 * h * q for q in p] for p in index]),
                              "ndf": w.i32([3] * len(tags))}),
        "materials": w.node(groups={"nd": w.node(groups={"1": w.node(
            attrs={"type": "ElasticIsotropic", "E": w.f64(2 * G * (1 + NU)), "nu": w.f64(NU), "rho": w.f64(RHO)})})}),
        "elements": w.node(groups={"000000": w.node(attrs=group, data={
            "tags": w.i32(list(range(1, len(conn) + 1))), "connectivity": w.i32(conn)})}),
        "constraints": w.node(groups={
            "sp": w.node(groups={"fix": w.node(data={"node": w.i32([f for f in fix for _ in range(3)]),
                                                     "dof": w.i32([1, 2, 3] * len(fix))})}),
            "mp": w.node(groups={"equal_dof": w.node(data={
                "retained": w.i32([r for r, _ in ties for _ in range(3)]),
                "constrained": w.i32([c for _, c in ties for _ in range(3)]), "dof": w.i32([1, 2, 3] * len(ties))})})}),
        "time_series": w.node(groups={"1": w.node(attrs={"type": "Path", "factor": w.f64(1.0), "dt": w.f64(dts)},
                                                  data={"values": w.f64(acc)})}),
        "patterns": w.node(groups={"1": w.node(attrs={"type": "UniformExcitation", "dof": w.i32(1), "accel": w.i32(1)})}),
        "recorders": w.node(groups={"top": w.node(
            attrs={"type": "Node", "file": "top.txt", "response": "disp", "time": w.u8(True), "precision": w.i32(17)},
            data={"nodes": w.i32([top]), "dofs": w.i32([1])})}),
        "process": w.node(groups={
            "000000": w.node(attrs={"kind": "pattern", "tag": w.i32(1)}),
            "000001": w.node(attrs={"kind": "recorder", "name": "top"}),
            "000002": w.node(attrs={"kind": "dynamic", "final_time": w.f64(T_END)})}),
    })
    w.write(path, tree)
    return len(conn), len(tags)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("femorax")
    ap.add_argument("work")
    ap.add_argument("--cells", type=int, nargs="+", default=[20, 40])
    ap.add_argument("--elements", nargs="+", default=list(BOUNDS))
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--mpiexec", default="mpiexec")
    ap.add_argument("--processes", type=int, default=1)
    o = ap.parse_args()
    femorax = os.path.abspath(o.femorax)
    ok, error = True, {}

    def run(d, *command):
        """The surface's motion (time, displacement) of a run in folder d."""
        r = subprocess.run(command, cwd=d, capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stdout + r.stderr)
            sys.exit(1)
        return np.loadtxt(d / "top.txt")

    for kind in o.elements:
        for n in o.cells:
            d = Path(o.work) / f"{kind}_{n}"
            d.mkdir(parents=True, exist_ok=True)
            ne, nn = write(d / "m.femorax.h5", kind, n)
            u = run(d, femorax, "run", "m.femorax.h5")
            exact = surface(u[:, 0])
            e = error[kind, n] = np.abs(u[:, 1] - exact).max() / np.abs(exact).max()
            print(f"== wave: {kind}, {n} cells of {H / n:g} m: {ne} elements, {nn} nodes, {len(u)} steps, "
                  f"error {100 * e:.2f} % of the surface's motion")
            if o.processes > 1:
                (d / "many").mkdir(exist_ok=True)
                v = run(d / "many", o.mpiexec, "-n", str(o.processes), femorax, "run", "../m.femorax.h5", "--distributed")
                off = np.abs(v[:, 1] - u[:, 1]).max() / np.abs(u[:, 1]).max() if v.shape == u.shape else np.inf
                ok &= bool(off <= 1e-9)
                print(f"== wave: {kind}, {n} cells on {o.processes} processes: within {off:.1e} of one process"
                      + ("" if off <= 1e-9 else " FAILED"))
        if o.check:
            a, b = (error[kind, n] for n in o.cells[-2:])
            good = b <= BOUNDS[kind] and a >= 3 * b
            ok &= good
            if not good:
                print(f"wave: {kind}: {a:.4f} then {b:.4f}, bound {BOUNDS[kind]}: FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
