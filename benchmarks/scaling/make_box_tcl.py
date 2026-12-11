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

`--parts PX PY` writes the script for OpenSeesMP instead, the box cut into PX x PY blocks of element columns, one per
process (`$pid` blocks; run it on PX x PY processes): each process defines the nodes, elements, fixes and laminar ties
of its block, the nodes on a cut in both neighbours' blocks (OpenSeesMP shares nodes by tag), and the laminar
boundary's retained node of each level wherever a block has side nodes tied to it. Gravity uses the parallel profile
solver (`numberer ParallelRCM`, `system ParallelProfileSPD`: `system Mumps` crashed in MUMPS' initialization in the
OpenSees 3.8.0 build on Vista, on one process too), the shaking the parallel diagonal system (`system MPIDiagonal`);
the clocks are read on process 0 after a barrier. The centre line is recorded by the lowest process holding it.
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
    ap.add_argument("--parts", type=int, nargs=2, default=None, metavar=("PX", "PY"),
                    help="write an OpenSeesMP script for PX x PY processes")
    a = ap.parse_args()
    nx, ny, nz = a.n
    NX, NY, NZ = nx + 1, ny + 1, nz + 1
    per_level, depth = NX * NY, nz * a.h
    steps = a.steps if a.steps > 0 else int(round(a.duration / a.dt))
    t0 = time.time()
    PX, PY = a.parts if a.parts else (1, 1)
    parallel = a.parts is not None
    if PX < 1 or PY < 1 or PX > nx or PY > ny:
        ap.error(f"--parts {PX} {PY}: each must be between 1 and the box's elements along it ({nx}, {ny})")
    cx = [round(nx * p / PX) for p in range(PX + 1)]  # element columns [cx[p], cx[p + 1]) along x
    cy = [round(ny * p / PY) for p in range(PY + 1)]
    ii, jj = np.meshgrid(np.arange(NX), np.arange(NY), indexing="xy")
    ii, jj = ii.ravel(), jj.ravel()
    bounds = [round(nz * L / a.layers) for L in range(a.layers + 1)]
    ei, ej = np.meshgrid(np.arange(nx), np.arange(ny), indexing="xy")
    ei, ej = ei.ravel(), ej.ravel()
    base_node = ei + NX * ej
    offsets = np.array([0, 1, 1 + NX, NX, per_level, per_level + 1, per_level + 1 + NX, per_level + NX])
    per_elem_level = nx * ny
    layer_of_level = np.searchsorted(bounds, np.arange(nz), side="right") - 1
    side = np.flatnonzero((ii == 0) | (ii == nx) | (jj == 0) | (jj == ny))  # side[0]: the corner (0, 0), retained
    line_col = (nx // 2) + NX * (ny // 2)
    with open(a.out, "w") as f:
        f.write(f"# {Path(a.out).name}: benchmarks/scaling/make_box_tcl.py, the box of make_box.py "
                f"({nx} x {ny} x {nz} {a.element}, {a.soil})"
                + (f", for OpenSeesMP on {PX} x {PY} processes" if parallel else "") + "\n")
        f.write("wipe\nmodel BasicBuilder -ndm 3 -ndf 3\nfile mkdir results\n")
        f.write("set pid [getPID]\n" if parallel else "set pid 0\n")
        rho = []
        for L in range(a.layers):
            mid = depth - 0.5 * (bounds[L] + bounds[L + 1]) * a.h
            if a.soil == "pdmy":
                m = make_box.sand(mid)
                f.write(f"nDMaterial PressureDependMultiYield {L + 1} " + " ".join(number(m[k]) for k in PDMY_ORDER) + "\n")
            else:
                m = make_box.elastic(mid)
                f.write(f"nDMaterial ElasticIsotropic {L + 1} {number(m['E'])} {number(m['nu'])} {number(m['rho'])}\n")
            rho.append(float(m["rho"]))
        lumped = " -lumped" if a.element == "stdBrick" else ""
        line_rank = None
        for py in range(PY):
            for px in range(PX):
                r = px + PX * py
                cols = np.flatnonzero((ii >= cx[px]) & (ii <= cx[px + 1]) & (jj >= cy[py]) & (jj <= cy[py + 1]))
                ecols = np.flatnonzero((ei >= cx[px]) & (ei < cx[px + 1]) & (ej >= cy[py]) & (ej < cy[py + 1]))
                mine = np.zeros(per_level, bool)
                mine[cols] = True
                my_side = side[mine[side]]
                constrained = my_side[my_side != side[0]]
                extra = [side[0]] if (len(constrained) and not mine[side[0]]) else []
                if parallel:
                    f.write(f"if {{$pid == {r}}} {{\n")
                for k in range(NZ):
                    z = float(-depth + k * a.h)
                    f.write("".join(f"node {k * per_level + c + 1} {float(ii[c] * a.h)!r} {float(jj[c] * a.h)!r} {z!r}\n"
                                    for c in list(cols) + ([] if k == 0 else extra)))
                for k in range(nz):
                    L = int(layer_of_level[k])
                    b3 = repr(-GRAVITY * rho[L])
                    conn = base_node[ecols, None] + k * per_level + offsets[None, :] + 1
                    tags = k * per_elem_level + ecols + 1
                    f.write("".join(f"element {a.element} {t} " + " ".join(map(str, c)) + f" {L + 1} 0.0 0.0 {b3}{lumped}\n"
                                    for t, c in zip(tags, conn)))
                f.write("".join(f"fix {c + 1} 1 1 1\n" for c in cols))
                for k in range(1, NZ):
                    f.write("".join(f"equalDOF {k * per_level + side[0] + 1} {k * per_level + c + 1} 1 2 3\n"
                                    for c in constrained))
                if line_rank is None and mine[line_col]:
                    line_rank = r
                if parallel:
                    f.write("}\n")
        if parallel:
            f.write("barrier\n")
        f.write("set clock0 [clock milliseconds]\n")
        numberer = "ParallelRCM" if parallel else "RCM"
        if not a.no_gravity:
            f.write(f"constraints Transformation\nnumberer {numberer}\nsystem {'ParallelProfileSPD' if parallel else 'ProfileSPD'}\n"
                    "test NormDispIncr 1.0e-8 50\n"
                    "algorithm ModifiedNewton -initial\nintegrator LoadControl 1.0\nanalysis Static\n"
                    "if {[analyze 1] != 0} {puts \"FEMORAX_BENCH gravity failed\"; exit 1}\n")
            if a.soil == "pdmy":
                for L in range(a.layers):
                    f.write(f"updateMaterialStage -material {L + 1} -stage 1\n")
                f.write("if {[analyze 1] != 0} {puts \"FEMORAX_BENCH plastic gravity failed\"; exit 1}\n")
            f.write("loadConst -time 0.0\nwipeAnalysis\n")
        if parallel:
            f.write("barrier\n")
        f.write("if {$pid == 0} {puts \"FEMORAX_BENCH gravity_s [expr {([clock milliseconds] - $clock0) / 1000.0}]\"}\n")
        dt_ts = 1.0 / (a.frequency * 200.0)
        tt = np.arange(0.0, a.duration + 2 * dt_ts, dt_ts)
        burst = a.cycles / a.frequency
        acc = np.where(tt < burst, a.amplitude * np.sin(2 * np.pi * a.frequency * tt), 0.0)
        f.write(f"timeSeries Path 1 -dt {dt_ts!r} -values {{{' '.join(repr(float(v)) for v in acc)}}} "
                f"-factor {GRAVITY!r}\n")
        f.write("pattern UniformExcitation 2 1 -accel 1\n")
        nodes = " ".join(map(str, line_col + per_level * np.arange(NZ) + 1))
        f.write(f"if {{$pid == {line_rank}}} {{\n")
        for name, resp in (("line_disp", "disp"), ("line_accel", "accel")):
            f.write(f"recorder Node -file results/{name}.txt -time -node {nodes} -dof 1 2 3 {resp}\n")
        f.write("}\n")
        f.write(f"constraints Transformation\nnumberer {numberer}\nsystem {'MPIDiagonal' if parallel else 'Diagonal'}\n"
                "algorithm Linear\nintegrator ExplicitDifference\nanalysis Transient\n"
                + ("barrier\n" if parallel else "") +
                "set clock1 [clock milliseconds]\n"
                f"if {{[analyze {steps} {a.dt!r}] != 0}} {{puts \"FEMORAX_BENCH shaking failed\"; exit 1}}\n"
                + ("barrier\n" if parallel else "") +
                "set ms [expr {[clock milliseconds] - $clock1}]\n"
                f"if {{$pid == 0}} {{puts \"FEMORAX_BENCH shaking_s [expr {{$ms / 1000.0}}] steps {steps} "
                f"ms_per_step [expr {{$ms / double({steps})}}]\"}}\n"
                "wipe\n")
    print(f"{a.out}: {NX * NY * NZ:,} nodes, {nx * ny * nz:,} {a.element} elements ({a.soil}), {steps} explicit "
          f"steps of {a.dt}, {Path(a.out).stat().st_size / 1e6:.1f} MB, {time.time() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
