"""Random ruptures of several magnitudes and stations on rock out to 60 km, for the comparison with real records.

Use: python run.py <folder>, then compare.py <folder>. About a minute on a graphics card.
"""

import os
import sys

import numpy as np

from femora import waves as fw

D = sys.argv[1]
os.makedirs(D, exist_ok=True)
rock = fw.Crust.bay_area(); rng = np.random.default_rng(5); out = {}
for mag in (6.0, 6.5, 7.0):
    for seed in range(8):
        area = 1e6 * 10 ** (mag - 3.99); W = min((area / 1.5) ** 0.5, 12000.); L = area / W  # m², Leonard (2014)
        f = fw.Fault.straight((0., 0.), 0., L, top=3000., bottom=3000. + W, in_meters=True)
        q = fw.Earthquake(f, fw.RandomSlip(mag, seed)).points(rock, fmax=2.0)
        side = rng.permutation(np.repeat([-1, 1], 24)); x = side * np.repeat(np.array([1, 2, 5, 10, 15, 20, 30, 40, 50, 60, 3, 7]) * 1e3, 4); y = rng.uniform(-L / 2, L / 2, len(x))
        st = fw.Stations(np.stack([x, y, 0 * x], -1))
        m = fw.simulate(rock, q, st, fmax=2.0, duration=80., step=.05, start=0., output=f"{D}/r.h5", verbose=False)
        out[f"a_{mag}_{seed}"] = m.read("acceleration")[:, :2].astype("f4"); out[f"v_{mag}_{seed}"] = m.read("velocity")[:, :2].astype("f4"); out[f"x_{mag}_{seed}"] = np.abs(x); d = q.details; out[f"top_{mag}"] = 3000.; out[f"width_{mag}"] = d["down"][-1] + d["down"][0] if d["down"][0] > 0 else d["down"][-1]
        print(mag, seed, q, "length km", round(L / 1000, 1), "slip max", round(float(d["slip"].max()), 2), "pgv max", float(np.abs(out[f"v_{mag}_{seed}"]).max()), flush=True)
np.savez(f"{D}/runs.npz", dt=.05, **out)
