"""Adds to a box of benchmarks/scaling/make_box.py what the distributed setup must handle across pieces
(tests/parallel/distributed_box.sh, the variant "ties"):

- two nodes that no element uses, with nodal masses, tied by equalDOF to an interior node low in the box and to one
  high in it (piece 0 holds them, and must hold the nodes they are tied to, wherever those are);
- nodal masses on every interior node, and two Rayleigh regions in alternating layers of bricks (the even layers
  alphaM 0.5, the odd ones 3.0), so a mass node on a piece border takes the later region, whichever piece owns it.

    add_ties.py <box.femorax.h5> <nx> <ny> <nz>
"""
import sys

import h5py
import numpy as np


def main() -> int:
    path, nx, ny, nz = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    NX, NY, NZ = nx + 1, ny + 1, nz + 1
    per_level = NX * NY

    def node(i: int, j: int, k: int) -> int:
        return k * per_level + j * NX + i + 1

    with h5py.File(path, "r+") as f:
        nodes = f["nodes"]
        n_nodes = nodes["tags"].shape[0]
        h = float(nodes["coords"][1, 0] - nodes["coords"][0, 0])
        extra = [n_nodes + 1, n_nodes + 2]
        added = {"tags": np.array(extra, np.int32), "ndf": np.array([3, 3], np.int32),
                 "coords": np.array([[0.5 * nx * h, 0.5 * ny * h, h], [0.5 * nx * h, 0.5 * ny * h, 2 * h]])}  # no element there
        for name, row in added.items():
            old = nodes[name][()]
            del nodes[name]
            nodes.create_dataset(name, data=np.concatenate([old, row]))
        a, b = node(2, 2, 2), node(nx - 2, ny - 2, nz - 2)
        eq = f["constraints/mp/equal_dof"]
        rows = [(r, x, d) for r, x in ((a, extra[0]), (b, extra[1])) for d in (1, 2, 3)]
        for name, col in (("retained", 0), ("constrained", 1), ("dof", 2)):
            d = eq[name]
            old = d[()]
            del eq[name]
            eq.create_dataset(name, data=np.concatenate([old, np.array([r[col] for r in rows], np.int32)]))
        inner = [node(i, j, k) for k in range(1, NZ) for j in range(1, ny) for i in range(1, nx)]
        mass_nodes = np.array(inner + extra, np.int32)
        m = f.create_group("mass")
        m.create_dataset("node", data=np.repeat(mass_nodes, 3))
        m.create_dataset("dof", data=np.tile(np.array([1, 2, 3], np.int32), len(mass_nodes)))
        m.create_dataset("value", data=np.where(np.repeat(mass_nodes, 3) > n_nodes, 500.0, 200.0))
        per_layer = nx * ny
        layer = (np.arange(nx * ny * nz) // per_layer)
        tags = np.arange(1, nx * ny * nz + 1, dtype=np.int32)
        ray = f.require_group("damping").create_group("rayleigh")
        for r, (parity, alpha) in enumerate(((0, 0.5), (1, 3.0))):
            g = ray.create_group(f"{r:06d}")
            for key, v in (("alphaM", alpha), ("betaK", 0.0), ("betaKinit", 0.0), ("betaKcomm", 0.0)):
                g.attrs[key] = np.float64(v)
            g.create_dataset("elements", data=tags[layer % 2 == parity])
    return 0


if __name__ == "__main__":
    sys.exit(main())
