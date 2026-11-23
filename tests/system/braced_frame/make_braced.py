#!/usr/bin/env python3
"""Write the braced-frame comparison models (Tcl, run by OpenSees and converted for FemoraX).

    make_braced.py <out_dir>

The two-storey, one-bay 3D frame of tests/system/force_beam_frame (one nonlinearBeamColumn per
member, elastic sections, PDelta columns, nodal masses unequal over the plan so the floors twist)
with concentric braces: one `element trussSection` diagonal in each face of each storey (8
braces), on the frame's 6-DOF nodes. A sin^2 base pulse in x, Newmark with Newton.

braced_elastic.tcl: the braces with an elastic section; half of them with their own mass (-rho)
and two of those with -cMass.
braced_steel.tcl: the braces with a fiber section of four Steel01 fibers; the pulse yields them.
The frame's members stay elastic and a truss has no element iteration, so the two programs
should agree to rounding in both models.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "force_beam_frame"))
import make_frame as mf  # noqa: E402


def braced(steel: bool, name: str, factor: float) -> str:
    a, b, h = 6.0, 4.0, 3.2
    xy = [(0.0, 0.0), (a, 0.0), (a, b), (0.0, b)]
    node = lambda c, k: 10 * (c + 1) + k  # column line c (0..3), level k (0 base, 1, 2)
    L = ["wipe", "model BasicBuilder -ndm 3 -ndf 6"]
    for c, (x, y) in enumerate(xy):
        for k in range(3):
            L.append(f"node {node(c, k)} {x} {y} {h * k} -ndf 6")
        L.append(f"fix {node(c, 0)} 1 1 1 1 1 1")
    L.append("section Elastic 1 2.0e8 0.02 5.0e-4 3.0e-4 7.7e7 6.0e-4")   # columns
    L.append("section Elastic 2 2.0e8 0.012 4.0e-4 6.0e-5 7.7e7 2.0e-5")  # girders
    if steel:
        L.append("uniaxialMaterial Steel01 1 3.45e5 2.0e8 0.02")
        L.append("section Fiber 3 -GJ 50.0 {")
        L.append("    patch rect 1 2 2 -0.04 -0.02 0.04 0.02")
        L.append("}; # brace: 80 x 40 mm, four fibers")
    else:
        L.append("section Elastic 3 2.0e8 3.2e-3 1.7e-6 4.3e-7 7.7e7 1.0e-6")  # braces
    L.append("geomTransf PDelta 1 1.0 0.0 0.0")
    L.append("geomTransf Linear 2 0.0 0.0 1.0")
    e = 1
    for c in range(4):
        for k in (0, 1):
            L.append(f"element nonlinearBeamColumn {e} {node(c, k)} {node(c, k + 1)} 5 1 1 -iter 10 1e-12"); e += 1
    for k in (1, 2):
        for c in range(4):
            i, j = node(c, k), node((c + 1) % 4, k)
            if c == 2 or c == 3:
                i, j = j, i  # every girder runs towards +x or +y
            L.append(f"element nonlinearBeamColumn {e} {i} {j} 5 2 2 -iter 10 1e-12"); e += 1
    # one diagonal per face and storey, alternating direction
    n = 0
    for k in (0, 1):
        for c in range(4):
            c2 = (c + 1) % 4
            i, j = (node(c, k), node(c2, k + 1)) if (c + k) % 2 == 0 else (node(c2, k), node(c, k + 1))
            opts = ""
            if n % 2 == 0:
                opts += " -rho 0.025"
            if n in (2, 4) and not steel:
                opts += " -cMass 1"
            L.append(f"element trussSection {e} {i} {j} 3{opts}"); e += 1; n += 1
    for k, m0 in ((1, 8.0), (2, 6.0)):
        for c, f in enumerate((1.0, 1.6, 0.7, 1.2)):
            m = m0 * f
            L.append(f"mass {node(c, k)} {m} {m} {m} {0.02 * m} {0.02 * m} {0.03 * m}")
    L.append(f"timeSeries Path 1 -filePath accel.txt -fileTime time.txt -factor {factor}")
    L.append("pattern UniformExcitation 2 1 -accel 1")
    L.append(f"recorder Node -file opensees_{name}_floor1.txt -precision 16 -time -node {node(1, 1)} -dof 1 2 3 4 5 6 disp")
    L.append(f"recorder Node -file opensees_{name}_floor2.txt -precision 16 -time -node {node(2, 2)} -dof 1 2 3 4 5 6 disp")
    L += mf.ANALYSIS.format(T=0.3, dt=0.001).splitlines()
    L.append("exit")
    return "\n".join(L) + "\n"


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    mf.motion(out)
    (out / "braced_elastic.tcl").write_text(braced(False, "bel", 3.0))
    (out / "braced_steel.tcl").write_text(braced(True, "bst", 90.0))


if __name__ == "__main__":
    main()
