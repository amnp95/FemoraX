#!/usr/bin/env python3
"""How far the shaking takes each element of a box from benchmarks/scaling/make_box.py towards the sand's strength
(docs/design.md, "Fully plastic scaling jobs": every element must yield).

    .venv/bin/python benchmarks/scaling/yield_fraction.py results/box0.vtkhdf [--friction 29] [--surfaces 20]

From the box's VTKHDF recorder (`--vtkhdf-dt`, stress3D6): each element's largest q / (M p') over the recorded steps,
q = sqrt(3/2 s:s), p' = -trace(sigma) / 3 (compression positive), M = 6 sin(phi) / (3 - sin(phi)), PressureDependMultiYield's
cone. Its automatic surfaces divide the strength in equal stress steps, so the first is at 1 / surfaces of it: an element
above that ratio has yielded. Prints the fraction of the elements above several ratios.
"""

from __future__ import annotations

import argparse
import math
import sys

import h5py
import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("vtkhdf")
    ap.add_argument("--friction", type=float, default=29.0, help="the sand's friction angle (degrees)")
    ap.add_argument("--surfaces", type=int, default=20, help="the sand's yield surfaces")
    a = ap.parse_args()
    s = math.sin(math.radians(a.friction))
    M = 6.0 * s / (3.0 - s)
    with h5py.File(a.vtkhdf) as f:
        v = f["VTKHDF"]
        cells = int(v["NumberOfCells"][0])
        steps = int(v["Steps"].attrs["NSteps"])
        stress = v["CellData/stress3D6"]
        peak = np.zeros(cells)
        for k in range(steps):
            sig = stress[k * cells:(k + 1) * cells].astype(np.float64)  # 11 22 33 12 23 31
            p = -(sig[:, 0] + sig[:, 1] + sig[:, 2]) / 3.0
            s11, s22, s33 = sig[:, 0] + p, sig[:, 1] + p, sig[:, 2] + p
            j2 = 0.5 * (s11 ** 2 + s22 ** 2 + s33 ** 2) + sig[:, 3] ** 2 + sig[:, 4] ** 2 + sig[:, 5] ** 2
            q = np.sqrt(3.0 * j2)
            ratio = np.where(p > 0.0, q / (M * np.maximum(p, 1e-30)), np.inf)  # no confinement: at the cone's apex
            peak = np.maximum(peak, ratio)
    first = 1.0 / a.surfaces
    print(f"{cells} elements, {steps} steps, M = {M:.4f}; the largest q / (M p') of each element:")
    for r in (first, 0.25, 0.5, 0.8, 0.95):
        print(f"  above {r:5.3f}{' (the first surface: yielded)' if r == first else ''}: {np.mean(peak > r):7.2%}")
    print(f"  the smallest: {peak.min():.3f}; the median: {np.median(peak):.3f}")
    return 0 if np.all(peak > first) else 1


if __name__ == "__main__":
    sys.exit(main())
