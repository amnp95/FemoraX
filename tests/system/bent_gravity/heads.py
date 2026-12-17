"""The rotated two-pile bent's pile heads after gravity: the first record of the response recorder (made after the
balance), the nodes at (+-3.809, 0, 5.6). Their settlement against the Mac's damped implicit gravity, 3.9696 mm
(docs/design.md, "General gravity"), within 0.1 %."""
import sys

import h5py
import numpy as np

REFERENCE_MM = 3.9696
g = h5py.File(sys.argv[1], "r")["VTKHDF"]
points = g["Points"][:]
n = points.shape[0]
first = g["Steps/PointDataOffsets/displacement"][0]
u = g["PointData/displacement"][first:first + n]
ok = True
for x in (-3.809, 3.809):
    at = np.where(np.linalg.norm(points - np.array([x, 0.0, 5.6]), axis=1) < 1e-3)[0]
    if len(at) != 1:
        print(f"FAIL: {len(at)} points at the head x = {x}")
        sys.exit(1)
    settlement = -1000.0 * float(u[at[0], 2])
    ratio = settlement / REFERENCE_MM
    print(f"  pile head at x = {x:+.3f}: settlement {settlement:.4f} mm, {ratio:.5f} of the damped implicit {REFERENCE_MM} mm")
    ok = ok and abs(ratio - 1.0) < 1e-3
print("ok" if ok else "FAIL: a pile head beyond 0.1 % of the reference")
sys.exit(0 if ok else 1)
