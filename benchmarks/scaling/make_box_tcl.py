#!/usr/bin/env python3
"""Write the box of benchmarks/scaling/make_box.py as an OpenSees Tcl script, to time OpenSees on the same model
(docs/design.md, "Fully plastic scaling jobs": OpenSees where it can run).

    .venv/bin/python benchmarks/scaling/make_box_tcl.py box.tcl --n 20 20 100 --dt 9e-4 [options]

The same nodes, elements, materials, base fixity, laminar boundary (equalDOF), body forces and base motion as
make_box.py with the same options. The process: gravity as a static step (ModifiedNewton with the initial tangent,
ProfileSPD: UmfPack runs out of its 32-bit memory near 300,000 equations, and SparseSYM diverges here), with
PressureDependMultiYield switched to its own law (`updateMaterialStage -stage 1`) and balanced again, `loadConst -time
0`; then the base motion, explicit (ExplicitDifference with a diagonal system), `--steps` steps of `--dt` (FemoraX
chooses its step from the stable step; give OpenSees the step FemoraX's run summary prints). The script prints the
gravity's and the shaking's wall time (`FEMORAX_BENCH ...` lines) and records the centre line as make_box.py does.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_box  # noqa: E402

GRAVITY = make_box.GRAVITY
PDMY_ORDER = ["nd", "rho", "refShearModul", "refBulkModul", "frictionAng", "peakShearStra", "refPress",
              "pressDependCoe", "PTAng", "contrac", "dilat1", "dilat2", "liquefac1", "liquefac2", "liquefac3",
              "noYieldSurf", "e"]


def number(v) -> str:
    """A value as Tcl text, exact for doubles."""
    v = np.asarray(v).item()
    return str(int(v)) if isinstance(v, (int, np.integer)) else repr(float(v))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--n", type=int, nargs=3, required=True, metavar=("NX", "NY", "NZ"))
    ap.add_argument("--h", type=float, default=1.0, help="brick size (m)")
    ap.add_argument("--element", choices=("SSPbrick", "stdBrick"), default="SSPbrick")
    ap.add_argument("--soil", choices=("pdmy", "elastic"), default="pdmy")
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--amplitude", type=float, default=0.4, help="base acceleration (g)")
    ap.add_argument("--frequency", type=float, default=2.0, help="Hz")
    ap.add_argument("--cycles", type=float, default=3.0)
    ap.add_argument("--duration", type=float, default=2.0, help="the base motion's length (s)")
    ap.add_argument("--dt", type=float, required=True, help="the explicit step (s)")
    ap.add_argument("--steps", type=int, default=0, help="explicit steps to run (default: to --duration)")
    ap.add_argument("--no-gravity", action="store_true")
    a = ap.parse_args()
    nx, ny, nz = a.n
    NX, NY, NZ = nx + 1, ny + 1, nz + 1
    per_level, depth = NX * NY, nz * a.h
    steps = a.steps if a.steps > 0 else int(round(a.duration / a.dt))
    t0 = time.time()
    with open(a.out, "w") as f:
        f.write(f"# {Path(a.out).name}: benchmarks/scaling/make_box_tcl.py, the box of make_box.py "
                f"({nx} x {ny} x {nz} {a.element}, {a.soil})\n")
        f.write("wipe\nmodel BasicBuilder -ndm 3 -ndf 3\nfile mkdir results\n")
        ii, jj = np.meshgrid(np.arange(NX), np.arange(NY), indexing="xy")
        ii, jj = ii.ravel(), jj.ravel()
        for k in range(NZ):
            tags = np.arange(k * per_level + 1, (k + 1) * per_level + 1)
            z = float(-depth + k * a.h)
            f.write("".join(f"node {t} {float(x)!r} {float(y)!r} {z!r}\n"
                            for t, x, y in zip(tags, ii * a.h, jj * a.h)))
        bounds = [round(nz * L / a.layers) for L in range(a.layers + 1)]
        ei, ej = np.meshgrid(np.arange(nx), np.arange(ny), indexing="xy")
        base_node = (ei + NX * ej).ravel()
        offsets = np.array([0, 1, 1 + NX, NX, per_level, per_level + 1, per_level + 1 + NX, per_level + NX])
        per_elem_level = nx * ny
        for L in range(a.layers):
            k0, k1 = bounds[L], bounds[L + 1]
            mid = depth - 0.5 * (k0 + k1) * a.h
            if a.soil == "pdmy":
                m = make_box.sand(mid)
                f.write(f"nDMaterial PressureDependMultiYield {L + 1} " + " ".join(number(m[k]) for k in PDMY_ORDER) + "\n")
            else:
                m = make_box.elastic(mid)
                f.write(f"nDMaterial ElasticIsotropic {L + 1} {number(m['E'])} {number(m['nu'])} {number(m['rho'])}\n")
            b3 = repr(-GRAVITY * float(m["rho"]))
            lumped = " -lumped" if a.element == "stdBrick" else ""
            for k in range(k0, k1):
                first = k * per_elem_level
                conn = base_node[:, None] + k * per_level + offsets[None, :] + 1
                f.write("".join(f"element {a.element} {first + e + 1} " + " ".join(map(str, conn[e]))
                                + f" {L + 1} 0.0 0.0 {b3}{lumped}\n" for e in range(per_elem_level)))
        for t in range(1, per_level + 1):
            f.write(f"fix {t} 1 1 1\n")
        side = np.flatnonzero((ii == 0) | (ii == nx) | (jj == 0) | (jj == ny))
        for k in range(1, NZ):
            level = side + k * per_level + 1
            f.write("".join(f"equalDOF {level[0]} {c} 1 2 3\n" for c in level[1:]))
        f.write("set clock0 [clock milliseconds]\n")
        if not a.no_gravity:
            f.write("constraints Transformation\nnumberer RCM\nsystem ProfileSPD\ntest NormDispIncr 1.0e-8 50\n"
                    "algorithm ModifiedNewton -initial\nintegrator LoadControl 1.0\nanalysis Static\n"
                    "if {[analyze 1] != 0} {puts \"FEMORAX_BENCH gravity failed\"; exit 1}\n")
            if a.soil == "pdmy":
                for L in range(a.layers):
                    f.write(f"updateMaterialStage -material {L + 1} -stage 1\n")
                f.write("if {[analyze 1] != 0} {puts \"FEMORAX_BENCH plastic gravity failed\"; exit 1}\n")
            f.write("loadConst -time 0.0\nwipeAnalysis\n")
        f.write("puts \"FEMORAX_BENCH gravity_s [expr {([clock milliseconds] - $clock0) / 1000.0}]\"\n")
        dt_ts = 1.0 / (a.frequency * 200.0)
        tt = np.arange(0.0, a.duration + 2 * dt_ts, dt_ts)
        burst = a.cycles / a.frequency
        acc = np.where(tt < burst, a.amplitude * np.sin(2 * np.pi * a.frequency * tt), 0.0)
        f.write(f"timeSeries Path 1 -dt {dt_ts!r} -values {{{' '.join(repr(float(v)) for v in acc)}}} "
                f"-factor {GRAVITY!r}\n")
        f.write("pattern UniformExcitation 2 1 -accel 1\n")
        line = (nx // 2) + NX * (ny // 2) + per_level * np.arange(NZ) + 1
        nodes = " ".join(map(str, line))
        for name, resp in (("line_disp", "disp"), ("line_accel", "accel")):
            f.write(f"recorder Node -file results/{name}.txt -time -node {nodes} -dof 1 2 3 {resp}\n")
        f.write("constraints Transformation\nnumberer RCM\nsystem Diagonal\nalgorithm Linear\n"
                "integrator ExplicitDifference\nanalysis Transient\n"
                "set clock1 [clock milliseconds]\n"
                f"if {{[analyze {steps} {a.dt!r}] != 0}} {{puts \"FEMORAX_BENCH shaking failed\"; exit 1}}\n"
                "set ms [expr {[clock milliseconds] - $clock1}]\n"
                f"puts \"FEMORAX_BENCH shaking_s [expr {{$ms / 1000.0}}] steps {steps} "
                f"ms_per_step [expr {{$ms / double({steps})}}]\"\n"
                "wipe\n")
    print(f"{a.out}: {NX * NY * NZ:,} nodes, {nx * ny * nz:,} {a.element} elements ({a.soil}), {steps} explicit "
          f"steps of {a.dt}, {Path(a.out).stat().st_size / 1e6:.1f} MB, {time.time() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
