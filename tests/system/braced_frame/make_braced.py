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
braced_gravity.tcl: braced_steel with a gravity stage first (schema 1.8): floor weights as nodal
loads of a Plain pattern with a Linear series, four LoadControl steps, loadConst and setTime 0,
then the same pulse. The recorders start before the gravity stage.
The frame's members stay elastic and a truss has no element iteration, so the two programs
should agree to rounding in both models.
braced_udf.tcl, braced_udd.tcl, braced_udg.tcl: Uniform damping on the frame's members
(`damping Uniform`, a region with -damp; converted with --uniform-fit opensees): braced_elastic
with force beams, with displacement beams, and braced_gravity with the damping.
braced_elf.tcl, braced_eld.tcl: braced_gravity with element loads in the gravity pattern (eleLoad
-beamUniform on the girders, -beamPoint on two columns and a girder), force and displacement
beams (schema 1.11).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "force_beam_frame"))
import make_frame as mf  # noqa: E402


GRAVITY = """pattern Plain 5 4 -fact 0.5 {{
{loads}
}}
puts "Starting analysis : gravity"
constraints Transformation
numberer Plain
system BandGeneral
test NormDispIncr 1e-12 30
algorithm Newton
integrator LoadControl 0.25 1 0.25 0.25
analysis Static
set FemoraAnalysisStep 0
set FemoraAnalysisTotal 4
while {{$FemoraAnalysisStep < $FemoraAnalysisTotal}} {{
	set Ok [analyze 1]
	if {{$Ok != 0}} {{
		error "analysis failed"
	}}
	incr FemoraAnalysisStep
}}
wipeAnalysis
loadConst
setTime 0"""


def braced(steel: bool, name: str, factor: float, gravity: bool = False, damped: str = "",
           ele_loads: str = "") -> str:
    # ele_loads: "" (none), or the gravity stage's pattern also carries element loads (schema
    # 1.11): a uniform load on the eight girders (two eleLoad commands on the first four, which
    # add up), a point load with all three components on two columns and on one girder; the
    # frame's members are then "force" or "disp" elements.
    if ele_loads:
        damped_member = ele_loads
    else:
        damped_member = damped
    # damped: "" (none), or Uniform damping (5 % over 0.5-30 Hz) on the 16 frame members, which
    # are then "force" (nonlinearBeamColumn) or "disp" (dispBeamColumn) elements. The braces stay
    # out of the region: OpenSees' TrussSection takes no Uniform damping.
    member = "dispBeamColumn" if damped_member == "disp" else "nonlinearBeamColumn"
    it = "" if damped_member == "disp" else " -iter 10 1e-12"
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
            L.append(f"element {member} {e} {node(c, k)} {node(c, k + 1)} 5 1 1{it}"); e += 1
    for k in (1, 2):
        for c in range(4):
            i, j = node(c, k), node((c + 1) % 4, k)
            if c == 2 or c == 3:
                i, j = j, i  # every girder runs towards +x or +y
            L.append(f"element {member} {e} {i} {j} 5 2 2{it}"); e += 1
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
    if damped:
        L.append("damping Uniform 1 0.05 0.5 30.0")
        L.append('eval "region 1 -ele ' + " ".join(str(k) for k in range(1, 17)) + ' -damp 1"')
    shaking = [f"timeSeries Path 1 -filePath accel.txt -fileTime time.txt -factor {factor}",
               "pattern UniformExcitation 2 1 -accel 1"]
    if not gravity:
        L += shaking
    L.append(f"recorder Node -file opensees_{name}_floor1.txt -precision 16 -time -node {node(1, 1)} -dof 1 2 3 4 5 6 disp")
    L.append(f"recorder Node -file opensees_{name}_floor2.txt -precision 16 -time -node {node(2, 2)} -dof 1 2 3 4 5 6 disp")
    if gravity:
        # Floor weights as nodal loads (a Linear series with factor 2 and -fact 0.5: the load
        # factor is LoadControl's), with a horizontal part so the braces carry load; four steps,
        # then loadConst and setTime 0, as Femora writes a gravity stage.
        L.append("timeSeries Linear 4 -factor 2.0")
        loads = []
        for k, m0 in ((1, 8.0), (2, 6.0)):
            for c, f in enumerate((1.0, 1.6, 0.7, 1.2)):
                w = 9.81 * m0 * f
                loads.append(f"\tload {node(c, k)} {0.2 * w} 0.0 {-w} 0.0 0.0 0.0")
        if ele_loads:
            loads.append("\teleLoad -ele 9 10 11 12 -type -beamUniform -9.0 1.5 0.4")
            loads.append("\teleLoad -ele 9 10 11 12 -type -beamUniform -6.0 0.5")
            loads.append("\teleLoad -ele 13 14 15 16 -type -beamUniform -12.0 0.0")
            loads.append("\teleLoad -ele 1 4 -type -beamPoint 20.0 -8.0 0.35 5.0")
            loads.append("\teleLoad -ele 13 -type -beamPoint -30.0 0.0 0.6")
        L += GRAVITY.format(loads="\n".join(loads)).splitlines()
        L += shaking
    analysis = mf.ANALYSIS.format(T=0.3, dt=0.001)
    if damped == "disp":
        # OpenSees' damped DispBeamColumn3d has an inexact tangent with PDelta (the geometric
        # stiffness from the undamped basic force), so its Newton stops at the test's tolerance:
        # at 1e-12 the two programs differ by 2.4e-10 of the peak, at 1e-15 by 2.9e-13.
        analysis = analysis.replace("test NormDispIncr 1e-12 20", "test NormDispIncr 1e-15 20")
    L += analysis.splitlines()
    L.append("exit")
    return "\n".join(L) + "\n"


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    mf.motion(out)
    (out / "braced_elastic.tcl").write_text(braced(False, "bel", 3.0), newline="\n")
    (out / "braced_steel.tcl").write_text(braced(True, "bst", 90.0), newline="\n")
    (out / "braced_gravity.tcl").write_text(braced(True, "bgr", 90.0, gravity=True), newline="\n")
    # Uniform damping on the members (docs/design.md, "Uniform damping on beams and braces")
    (out / "braced_udf.tcl").write_text(braced(False, "udf", 3.0, damped="force"), newline="\n")
    (out / "braced_udd.tcl").write_text(braced(False, "udd", 3.0, damped="disp"), newline="\n")
    (out / "braced_udg.tcl").write_text(braced(True, "udg", 90.0, gravity=True, damped="force"), newline="\n")
    # Element loads on the members (docs/design.md, "Element loads on beams")
    (out / "braced_elf.tcl").write_text(braced(True, "elf", 90.0, gravity=True, ele_loads="force"), newline="\n")
    (out / "braced_eld.tcl").write_text(braced(True, "eld", 90.0, gravity=True, ele_loads="disp"), newline="\n")


if __name__ == "__main__":
    main()
