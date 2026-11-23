#!/usr/bin/env python3
"""Node histories from a VTKHDF file of the braced-frame run, as a text table.

    extract_histories.py <response.vtkhdf> <out.txt>

Four nodes are taken from the file's own geometry (so OpenSees' and FemoraX's files give the same
nodes): the recorded node at each of four heights (the lowest above the base, one and two thirds
up, the roof) with the largest x and y. Columns: time, then each node's displacement (x, y, z),
then the roof node's acceleration (x, y, z). The header names the node tags.
"""
import sys

import h5py
import numpy as np


def main() -> None:
    f = h5py.File(sys.argv[1], "r")["VTKHDF"]
    t = f["Steps/Values"][...]
    tags = f["PointData/nodeTags"][...]
    xyz = f["Points"][...]
    n = len(tags)
    levels = np.unique(np.round(xyz[:, 2], 6))
    levels = levels[levels > levels.min()]
    pick = [levels[0], levels[len(levels) // 3], levels[2 * len(levels) // 3], levels[-1]]
    rows = []
    for z in pick:
        at = np.where(np.abs(xyz[:, 2] - z) < 1e-6)[0]
        rows.append(at[np.lexsort((xyz[at, 1], xyz[at, 0]))[-1]])
    d = f["PointData/displacement"][...].reshape(-1, n, 3)
    # A static run may record no acceleration: zeros then.
    a = f["PointData/acceleration"][...].reshape(-1, n, 3) if "acceleration" in f["PointData"] else np.zeros_like(d)
    table = np.column_stack([t] + [d[:, r, :] for r in rows] + [a[:, rows[-1], :]])
    header = "nodes " + " ".join(str(int(tags[r])) for r in rows) + "; time, disp xyz per node, accel xyz of the last"
    np.savetxt(sys.argv[2], table, fmt="%.17g", header=header)


if __name__ == "__main__":
    main()
