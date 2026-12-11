"""Adds to a box of benchmarks/scaling/make_box.py (written with --vtkhdf-dt) the VTKHDF recorders of schema 1.18 that
tests/parallel/distributed_box.sh checks against the whole-box recorder, on one process and across pieces:

- `upper`: a region (`/regions/upper`: the bricks of the upper half of the box) together with an element list (two
  bricks low in the box), displacement, acceleration and stress;
- `listed`: an element list in no particular order (its cells in the list's order), displacement and stress;
- `stations`: a few nodes in no particular order (the centre of the ground surface, two corners, a node inside and a
  laminar side node), displacement and acceleration.

They record from the same step as the whole-box recorder, every same interval.

    add_recorders.py <box.femorax.h5> <nx> <ny> <nz>
"""
import sys

import h5py
import numpy as np


def main() -> int:
    path, nx, ny, nz = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    NX, NY = nx + 1, ny + 1
    per_level, per_elem_level = NX * NY, nx * ny

    with h5py.File(path, "r+") as f:
        node_off = int(f["nodes/tags"][0]) - 1
        groups = list(f["elements"].values())
        ele_off = min(int(g["tags"][0]) for g in groups) - 1
        tag_t = f["nodes/tags"].dtype

        def node(i: int, j: int, k: int) -> int:
            return node_off + k * per_level + j * NX + i + 1

        def element(i: int, j: int, k: int) -> int:
            return ele_off + k * per_elem_level + j * nx + i + 1

        upper = [element(i, j, k) for k in range(nz // 2, nz) for j in range(ny) for i in range(nx)]
        f.require_group("regions").create_group("upper").create_dataset("elements", data=np.array(upper, tag_t))
        box = f["recorders/box"]
        dT = box.attrs["dT"]
        recorders = {
            "upper": ({"region": "upper", "responses": "disp accel stress3D6"},
                      {"elements": [element(1, 1, 0), element(nx - 1, 0, 1)]}),
            "listed": ({"responses": "disp stress3D6"},
                       {"elements": [element(nx - 1, ny - 1, nz - 1), element(0, 0, 0), element(nx // 2, 1, nz // 2),
                                     element(1, ny - 1, 2)]}),
            "stations": ({"responses": "disp accel"},
                         {"nodes": [node(nx // 2, ny // 2, nz), node(0, 0, nz), node(nx, ny, nz // 2),
                                    node(2, 2, 2), node(0, ny // 2, nz - 1)]}),
        }
        for name, (attrs, data) in recorders.items():
            r = f["recorders"].create_group(name)
            r.attrs["type"] = "VTKHDF"
            r.attrs["file"] = f"results/{name}.vtkhdf"
            r.attrs["dT"] = dT
            for k, v in attrs.items():
                r.attrs[k] = v
            for k, v in data.items():
                r.create_dataset(k, data=np.array(v, tag_t))
        # Their recorder steps right after the whole box's.
        proc = f["process"]
        steps = [dict(proc[k].attrs) for k in sorted(proc)]
        at = next(i for i, s in enumerate(steps) if s.get("kind") == "recorder" and s.get("name") == "box") + 1
        new = [{"kind": "recorder", "label": f"the {name} recorder", "name": name} for name in recorders]
        steps = steps[:at] + new + steps[at:]
        for k in list(proc):
            del proc[k]
        for i, s in enumerate(steps):
            g = proc.create_group(f"{i:06d}")
            for k, v in s.items():
                g.attrs[k] = v
    return 0


if __name__ == "__main__":
    sys.exit(main())
