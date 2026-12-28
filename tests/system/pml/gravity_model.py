#!/usr/bin/env python3
"""The models of gravity_check.sh from the converted boxes, and the comparison of their runs.

    gravity_model.py <layer, explicit> <bricks> <layer, implicit>    writes run_<case>/m.femorax.h5
    gravity_model.py --compare                                       reads run_<case>/disp.txt

The soil's weight is the bricks' body force. A PML element has none (OpenSees' has none either), so the layer's
weight enters as nodal loads, an eighth of each element's at each of its nodes (a regular box: the bricks' own).
The Node recorder comes first, so its first line is the state after gravity.
"""
import shutil
import sys
from pathlib import Path

import h5py
import numpy as np

G = 9.81


def write(source, case, gravity=None, force=True, dynamic=True, end=None):
    """gravity: None, "relaxation" (the gravity step) or "newton" (a static step)."""
    out = Path(f"run_{case}")
    out.mkdir()
    shutil.copy(source, out / "m.femorax.h5")
    with h5py.File(out / "m.femorax.h5", "r+") as h:
        steps = [dict(h["process"][k].attrs) for k in sorted(h["process"])]
        pattern, recorder, analysis = steps
        new = [recorder]
        if gravity:
            tags, xyz = h["nodes/tags"][:], h["nodes/coords"][:]
            row = np.full(tags.max() + 1, -1)
            row[tags] = np.arange(len(tags))
            weight = np.zeros(len(tags))
            for g in h["elements"].values():
                rho_g = G * h[f"materials/nd/{g.attrs['material']}"].attrs["rho"]
                if g.attrs["type"] == "stdBrick":
                    g.attrs["body_force"] = np.array([0.0, 0.0, -rho_g])
                    continue
                nodes = row[g["connectivity"][:]]
                volume = np.prod(xyz[nodes].max(axis=1) - xyz[nodes].min(axis=1), axis=1)
                np.add.at(weight, nodes, -rho_g * volume[:, None] / 8)
            loaded = np.flatnonzero(weight)
            new.append(dict(kind="gravity", tolerance=1e-10) if gravity == "relaxation" else
                       dict(kind="static", steps=np.int32(1), tolerance=1e-10))
            if len(loaded):
                s = h.create_group("time_series/2")
                s.attrs.update(type="Linear", factor=1.0)
                p = h.create_group("patterns/2")
                p.attrs.update(type="Plain", time_series=np.int32(2), factor=1.0)
                p["node"] = tags[loaded].astype(np.int32)
                p["dof"] = np.full(len(loaded), 3, np.int32)
                p["value"] = weight[loaded]
                new.insert(1, dict(kind="pattern", tag=np.int32(2)))
        if force:
            new.append(pattern)
        if dynamic:
            if end:
                analysis["final_time"] = end
            new.append(analysis)
        del h["process"]
        for i, a in enumerate(new):
            h.create_group(f"process/{i:06d}").attrs.update(a)
        if not force:
            del h["patterns/1"]
            del h["time_series/1"]


def compare():
    run = {p.parent.name[4:]: np.loadtxt(p, ndmin=2)[:, 1:] for p in Path().glob("run_*/disp.txt")}
    settled = np.delete(run["bricks"][0], [6, 7])  # its fourth surface node lies where the other box has its layer
    size = np.abs(settled).max()
    ok = True

    def check(text, value, bound):
        nonlocal ok
        print(f"== pml gravity, {text}: {value:.1e} (bound {bound:g})")
        ok &= bool(value <= bound)

    print(f"== pml gravity, the largest settlement of the recorded nodes: {size:.4e}")
    for case in ("explicit", "newton"):
        check(f"settlement ({case}) against bricks in the layer's place", np.abs(run[case][0] - settled).max() / size, 1e-8)
    for scheme, bound in (("explicit", 1e-6), ("implicit", 1e-6)):
        moved, alone = run[scheme][1:] - run[scheme][0], run[f"{scheme}_no_gravity"]
        assert moved.shape == alone.shape, (moved.shape, alone.shape)
        check(f"{scheme} motion since gravity against the run without gravity",
              np.abs(moved - alone).max() / np.abs(alone).max(), bound)
    check("rest: the largest motion after gravity without a load, over the settlement",
          np.abs(run["rest"][1:] - run["rest"][0]).max() / size, 1e-7)
    return ok


if sys.argv[1] == "--compare":
    sys.exit(0 if compare() else 1)
layer, bricks, implicit = sys.argv[1:4]
write(bricks, "bricks", "relaxation", force=False, dynamic=False)
write(implicit, "newton", "newton", force=False, dynamic=False)
write(layer, "explicit", "relaxation")
write(layer, "explicit_no_gravity")
write(implicit, "implicit", "relaxation")
write(implicit, "implicit_no_gravity")
write(layer, "rest", "relaxation", force=False, end=0.5)
