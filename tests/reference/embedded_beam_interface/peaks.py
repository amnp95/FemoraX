#!/usr/bin/env python3
"""Peaks of an OpenSees run of make_tcl.py: the first pile's head x displacement and the largest bending
moment of any pile element (EI times the element's mean curvature from its nodes' rotations about y),
as tests/unit/test_pile_shake.cpp reads FemoraX's. Usage: peaks.py disp.txt [piles]"""
import math, sys
piles = int(sys.argv[2]) if len(sys.argv) > 2 else 1
R, Ep = 0.3, 30.0e6
EI = Ep * math.pi * R ** 4 / 4
head = mom = 0.0
rows = 0
for line in open(sys.argv[1]):
    v = [float(x) for x in line.split()]
    if len(v) != 1 + 14 * piles:
        continue
    rows += 1
    head = max(head, abs(v[1]))
    for p in range(piles):
        o = 1 + 14 * p
        for a in range(6):
            mom = max(mom, abs(EI * (v[o + 2 * a + 3] - v[o + 2 * a + 1]) / 0.5))
print(f"rows {rows}  head peak {1e3*head:.4f} mm  largest moment {mom:.4f} kN m")
