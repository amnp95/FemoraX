#!/usr/bin/env python3
"""Write a large layered soil box as a FemoraX model file, a z-layer of nodes and elements at a time (no whole-model
array in memory), for the scaling runs (docs/design.md, "Scale-out: each process its part"; the goal's F1 jobs).

    .venv/bin/python benchmarks/scaling/make_box.py out.femorax.h5 --n 800 800 800 [options]

The box: nx x ny x nz bricks of size h (m), the ground at z = 0, the base fixed, the sides a laminar boundary (Femora's
equalDOF: at each elevation the first side node retained, the others tied in x, y, z). Soil in `--layers` equal
layers, each its own material: ElasticIsotropic or PressureDependMultiYield (a loose sand whose moduli grow with depth),
in units of kN, m, s, t. Process: gravity (plastic: the sand switched to its own law), then a horizontal base motion (a
sine burst in x, `--amplitude` g at `--frequency` Hz for `--cycles` cycles, then quiet to `--duration`), explicit, its
step from the stable step. Recorders: the displacement and acceleration of the nodes on the vertical line at the box's
centre (a Node recorder), and optionally a VTKHDF recorder of the whole box every `--vtkhdf-dt` seconds.

Node tags 1..N in file order (x fastest, then y, then z from the base up), element tags 1..E likewise; `--tag-offset`
moves both up (int64 datasets when a tag passes int32, schema 1.18).
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "schema" / "v0"))
import writer as w  # noqa: E402

GRAVITY = 9.81


def sand(depth_mid: float) -> dict:
    """A loose sand (PressureDependMultiYield, 20 surfaces; Femora's loose sand: its moduli grow with the confinement
    from 75 MPa at 80 kPa)."""
    del depth_mid
    return {
        "type": "PressureDependMultiYield", "nd": w.i32(3), "rho": w.f64(19.1 / GRAVITY),
        "refShearModul": w.f64(75.0e3), "refBulkModul": w.f64(162.5e3), "frictionAng": w.f64(29.0),
        "peakShearStra": w.f64(0.1), "refPress": w.f64(80.0), "pressDependCoe": w.f64(0.5), "PTAng": w.f64(29.0),
        "contrac": w.f64(0.21), "dilat1": w.f64(0.0), "dilat2": w.f64(0.0), "liquefac1": w.f64(10.0),
        "liquefac2": w.f64(0.02), "liquefac3": w.f64(1.0), "noYieldSurf": w.i32(20), "e": w.f64(0.85),
    }


def elastic(depth_mid: float) -> dict:
    vs = 150.0 + 2.0 * depth_mid
    rho = 19.1 / GRAVITY
    G = rho * vs * vs
    return {"type": "ElasticIsotropic", "E": w.f64(2.0 * G * 1.3), "nu": w.f64(0.3), "rho": w.f64(rho)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--n", type=int, nargs=3, required=True, metavar=("NX", "NY", "NZ"))
    ap.add_argument("--h", type=float, default=1.0, help="brick size (m)")
    ap.add_argument("--element", choices=("SSPbrick", "stdBrick"), default="SSPbrick")
    ap.add_argument("--soil", choices=("pdmy", "elastic"), default="pdmy")
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--amplitude", type=float, default=0.4, help="base acceleration (g)")
    ap.add_argument("--frequency", type=float, default=2.0, help="Hz")
    ap.add_argument("--cycles", type=float, default=3.0)
    ap.add_argument("--duration", type=float, default=2.0, help="the dynamic step's final time (s)")
    ap.add_argument("--alpha-m", type=float, default=0.0, help="Rayleigh mass damping on every element")
    ap.add_argument("--vtkhdf-dt", type=float, default=0.0, help="a whole-box VTKHDF recorder every this many s")
    ap.add_argument("--no-gravity", action="store_true", help="shake from rest without a gravity step")
    ap.add_argument("--gravity-tolerance", type=float, default=1e-5, help="the gravity step's tolerance")
    ap.add_argument("--tag-offset", type=int, default=0, help="add this to every node and element tag (tests of 64-bit tags)")
    a = ap.parse_args()
    nx, ny, nz = a.n
    NX, NY, NZ = nx + 1, ny + 1, nz + 1
    n_nodes, n_elems = NX * NY * NZ, nx * ny * nz
    # Node and element tags: 1..N and 1..E, moved up by --tag-offset; int64 when a tag passes int32 (schema 1.18).
    off = a.tag_offset
    tag_t = np.int64 if off + max(n_nodes, n_elems) > np.iinfo(np.int32).max else np.int32
    depth = nz * a.h
    t0 = time.time()
    with h5py.File(a.out, "w", libver=("earliest", "v110")) as f:
        for k, v in w.root_attrs(f"box_{nx}x{ny}x{nz}_{a.element}_{a.soil}", "femorax benchmarks/scaling/make_box.py").items():
            f.attrs[k] = v
        # /nodes, a z-level at a time.
        g = f.create_group("nodes")
        chunk = min(n_nodes, 1 << 20)
        tags = g.create_dataset("tags", (n_nodes,), tag_t, chunks=(chunk,))
        coords = g.create_dataset("coords", (n_nodes, 3), np.float64, chunks=(chunk, 3))
        ndf = g.create_dataset("ndf", (n_nodes,), np.int32, chunks=(chunk,))
        ii, jj = np.meshgrid(np.arange(NX), np.arange(NY), indexing="xy")
        ii, jj = ii.ravel(), jj.ravel()
        per_level = NX * NY
        for k in range(NZ):
            lo = k * per_level
            tags[lo:lo + per_level] = off + np.arange(lo + 1, lo + per_level + 1, dtype=np.int64)
            c = np.empty((per_level, 3))
            c[:, 0], c[:, 1], c[:, 2] = ii * a.h, jj * a.h, -depth + k * a.h
            coords[lo:lo + per_level] = c
            ndf[lo:lo + per_level] = 3
        # Materials and element groups: one per layer.
        mats = f.create_group("materials").create_group("nd")
        els = f.create_group("elements")
        bounds = [round(nz * L / a.layers) for L in range(a.layers + 1)]
        ei, ej = np.meshgrid(np.arange(nx), np.arange(ny), indexing="xy")
        ei, ej = ei.ravel(), ej.ravel()
        per_elem_level = nx * ny
        base_node = ei + NX * ej  # the element's first node at level 0 (index, 0-based)
        offsets = np.array([0, 1, 1 + NX, NX, per_level, per_level + 1, per_level + 1 + NX, per_level + NX])
        for L in range(a.layers):
            k0, k1 = bounds[L], bounds[L + 1]
            mid = depth - 0.5 * (k0 + k1) * a.h  # the layer's mid-depth below the ground
            m = mats.create_group(str(L + 1))
            for key, v in (sand(mid) if a.soil == "pdmy" else elastic(mid)).items():
                m.attrs[key] = v
            rho = float(m.attrs["rho"])
            eg = els.create_group(f"{L:06d}")
            eg.attrs["type"] = a.element
            eg.attrs["material"] = w.i32(L + 1)
            eg.attrs["body_force"] = w.f64([0.0, 0.0, -GRAVITY * rho])
            if a.element == "stdBrick":
                eg.attrs["lumped"] = w.u8(True)
            count = (k1 - k0) * per_elem_level
            ch = min(count, 1 << 18)
            et = eg.create_dataset("tags", (count,), tag_t, chunks=(ch,))
            ec = eg.create_dataset("connectivity", (count, 8), tag_t, chunks=(ch, 8))
            for k in range(k0, k1):
                lo = (k - k0) * per_elem_level
                first = k * per_elem_level
                et[lo:lo + per_elem_level] = off + np.arange(first + 1, first + per_elem_level + 1, dtype=np.int64)
                ec[lo:lo + per_elem_level] = off + (base_node[:, None] + k * per_level + offsets[None, :] + 1).astype(np.int64)
        # The base fixed; the laminar boundary: at each level above the base, the side nodes tied to the level's first.
        side = np.flatnonzero((ii == 0) | (ii == nx) | (jj == 0) | (jj == ny))
        base = np.arange(per_level, dtype=np.int64) + 1
        cons = f.create_group("constraints")
        sp = cons.create_group("sp").create_group("fix")
        sp.create_dataset("node", data=(off + np.repeat(base, 3)).astype(tag_t))
        sp.create_dataset("dof", data=np.tile(np.array([1, 2, 3], np.int32), per_level))
        eq = cons.create_group("mp").create_group("equal_dof")
        n_rows = (NZ - 1) * (len(side) - 1) * 3
        rr = eq.create_dataset("retained", (n_rows,), tag_t)
        rc = eq.create_dataset("constrained", (n_rows,), tag_t)
        rd = eq.create_dataset("dof", (n_rows,), np.int32)
        rows_per_level = (len(side) - 1) * 3
        for k in range(1, NZ):
            lo = (k - 1) * rows_per_level
            level = side + k * per_level + 1
            rr[lo:lo + rows_per_level] = np.full(rows_per_level, off + level[0], np.int64)
            rc[lo:lo + rows_per_level] = off + np.repeat(level[1:], 3).astype(np.int64)
            rd[lo:lo + rows_per_level] = np.tile(np.array([1, 2, 3], np.int32), len(side) - 1)
        if a.alpha_m > 0.0:
            r = f.create_group("damping").create_group("rayleigh").create_group("000000")
            for key, v in (("alphaM", a.alpha_m), ("betaK", 0.0), ("betaKinit", 0.0), ("betaKcomm", 0.0)):
                r.attrs[key] = w.f64(v)
            r.create_dataset("elements", data=(off + np.arange(1, n_elems + 1, dtype=np.int64)).astype(tag_t), chunks=True)
        # The base motion: a sine burst, then quiet.
        dt_ts = 1.0 / (a.frequency * 200.0)
        t = np.arange(0.0, a.duration + 2 * dt_ts, dt_ts)
        burst = a.cycles / a.frequency
        acc = np.where(t < burst, a.amplitude * np.sin(2 * np.pi * a.frequency * t), 0.0)
        ts = f.create_group("time_series").create_group("1")
        ts.attrs["type"] = "Path"
        ts.attrs["factor"] = w.f64(GRAVITY)
        ts.create_dataset("time", data=t.astype(np.float64))
        ts.create_dataset("values", data=acc.astype(np.float64))
        pat = f.create_group("patterns").create_group("2")
        pat.attrs["type"] = "UniformExcitation"
        pat.attrs["dof"] = w.i32(1)
        pat.attrs["accel"] = w.i32(1)
        # Recorders: the centre line, and the whole box when asked.
        rec = f.create_group("recorders")
        line = (nx // 2) + NX * (ny // 2) + per_level * np.arange(NZ) + 1
        for name, resp in (("line_disp", "disp"), ("line_accel", "accel")):
            r = rec.create_group(name)
            r.attrs["type"] = "Node"
            r.attrs["file"] = f"results/{name}.txt"
            r.attrs["response"] = resp
            r.attrs["time"] = w.u8(True)
            r.create_dataset("nodes", data=(off + line).astype(tag_t))
            r.create_dataset("dofs", data=np.array([1, 2, 3], np.int32))
        if a.vtkhdf_dt > 0.0:
            r = rec.create_group("box")
            r.attrs["type"] = "VTKHDF"
            r.attrs["file"] = "results/box$pid.vtkhdf"
            r.attrs["dT"] = w.f64(a.vtkhdf_dt)
            r.attrs["responses"] = "disp accel stress3D6 strain3D6"
        steps = [("recorder", "the centre line", {"name": "line_disp"}),
                 ("recorder", "the centre line", {"name": "line_accel"})]
        if not a.no_gravity:
            steps.append(("gravity", "the box at rest under its weight",
                          {"plastic": w.u8(a.soil == "pdmy"), "tolerance": w.f64(a.gravity_tolerance)}))
        if a.vtkhdf_dt > 0.0:  # after gravity, which sets the time to 0: the shaking from t = 0
            steps.append(("recorder", "the whole box", {"name": "box"}))
        steps += [("pattern", "the base motion", {"tag": w.i32(2)}),
                  ("dynamic", "shaking", {"final_time": w.f64(a.duration)})]
        proc = f.create_group("process")
        for i, (kind, label, attrs) in enumerate(steps):
            s = proc.create_group(f"{i:06d}")
            s.attrs["kind"] = kind
            s.attrs["label"] = label
            for key, v in attrs.items():
                s.attrs[key] = v
    size = Path(a.out).stat().st_size
    print(f"{a.out}: {n_nodes:,} nodes, {n_elems:,} {a.element} elements ({a.soil}), {a.layers} layers, "
          f"{size / 1e9:.2f} GB, {time.time() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
