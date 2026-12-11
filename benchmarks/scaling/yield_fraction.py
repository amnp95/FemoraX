#!/usr/bin/env python3
"""Whether the shaking makes every element of a box from benchmarks/scaling/make_box.py yield (docs/design.md, "Fully
plastic scaling jobs": every element must yield).

    .venv/bin/python benchmarks/scaling/yield_fraction.py results/box0.vtkhdf [--friction 29] [--surfaces 20]

From the box's VTKHDF recorder (`--vtkhdf-dt`, stress3D6). PressureDependMultiYield's automatic surfaces divide the
strength M p' into `surfaces` equal steps of q, and when the sand switches to its own law they are placed at its gravity
stress, so its elastic region is the innermost surface: a deviatoric stress change of q = 2 M p' / surfaces from the
start, in any direction, cannot be reached without yielding. For each element: the largest change of the deviatoric
stress from the first record, sqrt(3/2 (s - s0):(s - s0)), over M p'0 (its confinement at the first record); above
2 / surfaces the element has yielded. Also prints the stress ratio q / (M p') at the first record (the gravity state:
how close the sand starts to its strength) and its largest value.
"""

from __future__ import annotations

import argparse
import math
import sys

import h5py
import numpy as np


def deviator(sig: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return p' (compression positive) and the deviatoric stress (11 22 33 12 23 31) of stresses in OpenSees' order."""
    p = -(sig[:, 0] + sig[:, 1] + sig[:, 2]) / 3.0
    dev = sig.copy()
    dev[:, :3] += p[:, None]
    return p, dev


def q_of(dev: np.ndarray) -> np.ndarray:
    """Return sqrt(3/2 s:s) of deviatoric stresses in OpenSees' order (engineering shear terms counted twice)."""
    return np.sqrt(1.5 * (np.sum(dev[:, :3] ** 2, axis=1) + 2.0 * np.sum(dev[:, 3:] ** 2, axis=1)))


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
        steps = int(np.asarray(v["Steps"].attrs["NSteps"]).ravel()[0])
        stress = v["CellData/stress3D6"]
        p0, dev0 = deviator(stress[0:cells].astype(np.float64))
        start_ratio = q_of(dev0) / (M * np.maximum(p0, 1e-30))
        largest_ratio = start_ratio.copy()
        change = np.zeros(cells)
        for k in range(1, steps):
            p, dev = deviator(stress[k * cells:(k + 1) * cells].astype(np.float64))
            largest_ratio = np.maximum(largest_ratio, np.where(p > 0.0, q_of(dev) / (M * np.maximum(p, 1e-30)), np.inf))
            change = np.maximum(change, q_of(dev - dev0) / (M * np.maximum(p0, 1e-30)))
    limit = 2.0 / a.surfaces
    print(f"{cells} elements, {steps} records, M = {M:.4f}")
    print(f"  the stress ratio q / (M p') at the first record: {start_ratio.min():.3f} to {start_ratio.max():.3f}; "
          f"its largest value: {largest_ratio.min():.3f} to {largest_ratio.max():.3f}")
    print(f"  the largest deviatoric stress change over M p'0: smallest {change.min():.3f}, median {np.median(change):.3f}")
    for r in (limit, 0.25, 0.5, 1.0):
        print(f"  above {r:5.3f}{' (twice the first surface: yielded)' if r == limit else ''}: {np.mean(change > r):7.2%}")
    return 0 if np.all(change > limit) else 1


if __name__ == "__main__":
    sys.exit(main())
