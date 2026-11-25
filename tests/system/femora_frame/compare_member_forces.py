#!/usr/bin/env python3
"""Member end forces of two VTKHDF files (OpenSees' and FemoraX's): CellData/force3D and
CellData/localForce3D of every element, matched by element tag, at the steps the two files share.

    compare_member_forces.py <opensees.vtkhdf> <femorax.vtkhdf>

Prints, per response, the largest difference over the largest value, and the same for the frame's
members (line cells of 12 values with moments) and its braces apart; exits 0.
"""
import sys

import h5py
import numpy as np


def load(path):
    f = h5py.File(path, "r")["VTKHDF"]
    tags = f["CellData/eleTags"][...]
    t = f["Steps/Values"][...]
    out = {"Types": f["Types"][...]}
    for name in ("force3D", "localForce3D"):
        if name in f["CellData"]:
            out[name] = f["CellData"][name][...].reshape(len(t), len(tags), 12)
    return t, tags, out


def main() -> None:
    to, go, o = load(sys.argv[1])
    tf, gf, f = load(sys.argv[2])
    start = int(np.argmin(np.abs(to - tf[0])))   # OpenSees also records the stage's start
    assert len(to) - start == len(tf) and np.abs(to[start:] - tf).max() < 1e-9, (len(to), start, len(tf))
    order = {int(t): i for i, t in enumerate(gf)}
    idx = np.array([order[int(t)] for t in go])
    # The VTK cell types (lines for beams and braces) must be OpenSees', element by element.
    assert np.array_equal(o["Types"], f["Types"][idx]), "the two files give different VTK cell types"
    for name in ("force3D", "localForce3D"):
        a, b = o[name][start:], f[name][:, idx, :]
        peak = np.abs(a).max()
        brace = np.abs(a[:, :, [3, 4, 5, 9, 10, 11]]).max(axis=(0, 2)) == 0.0   # no moments ever: a truss
        d = np.abs(a - b)
        print(f"{name} {d.max() / peak:.3e} {peak:.6e} members {d[:, ~brace].max() / peak:.3e} "
              f"braces {d[:, brace].max() / peak:.3e} {int(brace.sum())} of {len(go)}")


if __name__ == "__main__":
    main()
