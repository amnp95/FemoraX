#!/usr/bin/env python3
"""Write the fiber-section comparison models (Tcl, run by OpenSees and converted for FemoraX).

    make_fiber.py <out_dir>

Units kN, m, t. Each model: nodal masses (the elements massless), a base acceleration burst in x
strong enough to yield the members (2 to 3 % drift), Newmark with Newton (NormDispIncr 1e-12).
The force beams iterate to 1e-16 (-iter 30 1e-16), tighter than Femora's default 1e-12: the two
programs start the element iteration from different states (FemoraX from the committed state,
OpenSees from its last trial state), so they agree to about the square root of that tolerance,
and softening concrete amplifies the difference (docs/deviations.md, "Force-based beams with
yielding sections").

rc_rect_disp.tcl: a 3 m reinforced-concrete cantilever column of six dispBeamColumn elements
(3 points, PDelta) with a 0.5 x 0.4 rectangular fiber section: `patch rect` core (Concrete02,
confined) and four cover patches (Concrete02, the short form), two `layer straight` of bars
(Steel01); a tip mass with rotary inertia.

rc_circ_force.tcl: a 4 m circular pier of two nonlinearBeamColumn elements (5 Lobatto points,
Linear) with a fiber section of `patch circ` core and cover, a `layer circ` of bars and one
single `fiber` at the centre; a tip mass.

tier2_disp.tcl, hardening_disp.tcl: the rc_rect_disp column with the uniaxial materials of schema
1.5 (Concrete01, ENT, Steel02, ElasticPP in one section; a steel box of Hardening fibers).

agg_fiber_force.tcl, agg_elastic_force.tcl: a 2 m squat pier of two nonlinearBeamColumn elements
whose section is `section Aggregator` (schema 1.6): the rectangular RC fiber section, or an elastic
section, with a Steel01 shear spring Vy that yields and an elastic Vz.

fiber_frame.tcl: the two-storey, one-bay 3D frame of tests/system/force_beam_frame, one
nonlinearBeamColumn per member: RC columns (the rectangular section, PDelta) and steel girders
(an I shape of `patch quad` flanges and web, Steel01 with isotropic hardening; Linear, joint
offsets on the first floor's x girders), unequal floor masses so the floors twist.
"""
import math
import sys
from pathlib import Path

ANALYSIS = """puts "Starting analysis : shake"
constraints Transformation
numberer Plain
system BandGeneral
test NormDispIncr 1e-12 30
algorithm Newton
integrator Newmark 0.5 0.25
analysis Transient
proc FemoraAnalyzeTransientStep {{dt level}} {{
	set Ok [analyze 1 $dt]
	return $Ok
}}
set FemoraAnalysisStep 0
while {{[getTime] < {T:.6f}}} {{
	set Ok [FemoraAnalyzeTransientStep {dt} 0]
	if {{$Ok != 0}} {{
		error "analysis failed"
	}}
	incr FemoraAnalysisStep
}}
wipeAnalysis"""

MATERIALS = [
    "uniaxialMaterial Concrete02 1 -35000.0 -0.004 -28000.0 -0.014 0.25 2800.0 1.4e6",  # confined core
    "uniaxialMaterial Concrete02 2 28000.0 0.002 5600.0 0.006",                          # cover, short form
    "uniaxialMaterial Steel01 3 4.2e5 2.0e8 0.01",                                       # bars
    "uniaxialMaterial Steel01 4 3.45e5 2.0e8 0.02 0.05 30.0 0.08 20.0",                  # girder steel
    "uniaxialMaterial Elastic 5 2.0e8",
]


def motion(out: Path, name: str, dt: float, n: int, freq: float, cycles: float, amp: float):
    """A sine burst whose amplitude grows linearly to amp over `cycles` cycles, then stops."""
    T = cycles / freq
    t = [i * dt for i in range(n)]
    a = [(amp * (x / T) * math.sin(2 * math.pi * freq * x) if x < T else 0.0) for x in t]
    (out / f"{name}_time.txt").write_text("\n".join(f"{x:.6f}" for x in t) + "\n", newline="\n")
    (out / f"{name}_accel.txt").write_text("\n".join(f"{x:.12e}" for x in a) + "\n", newline="\n")


def rc_rect_section(tag: int) -> list[str]:
    h, b, c = 0.5, 0.4, 0.04  # y depth, z width, cover
    y, z = h / 2, b / 2
    return [f"section Fiber {tag} -GJ 2.0e5 {{",
            f"    patch rect 1 6 6 {-y + c} {-z + c} {y - c} {z - c}",
            f"    patch rect 2 1 6 {-y} {-z} {-y + c} {z}",
            f"    patch rect 2 1 6 {y - c} {-z} {y} {z}",
            f"    patch rect 2 6 1 {-y + c} {-z} {y - c} {-z + c}",
            f"    patch rect 2 6 1 {-y + c} {z - c} {y - c} {z}",
            f"    layer straight 3 3 5.1e-4 {-y + c} {-z + c} {-y + c} {z - c}",
            f"    layer straight 3 3 5.1e-4 {y - c} {-z + c} {y - c} {z - c}",
            f"    layer straight 3 2 5.1e-4 0.0 {-z + c} 0.0 {z - c}; # side bars",
            "}; # rc_rect"]


def rc_circ_section(tag: int) -> list[str]:
    return [f"section Fiber {tag} -GJ 1.5e5 {{",
            "    fiber 0.0 0.0 1.0e-4 5",
            "    patch circ 1 8 4 0.0 0.0 0.0 0.25 0.0 360.0; # core",
            "    patch circ 2 8 1 0.0 0.0 0.25 0.3 0.0 360.0; # cover",
            "    layer circ 3 8 5.1e-4 0.0 0.0 0.25",
            "}; # rc_circ"]


def steel_i_section(tag: int) -> list[str]:
    d, bf, tf, tw = 0.30, 0.20, 0.016, 0.010  # depth (y), flange width (z)
    y = d / 2
    return [f"section Fiber {tag} -GJ 60.0 {{",
            f"    patch quad 4 2 8 {y - tf} {-bf / 2} {y} {-bf / 2} {y} {bf / 2} {y - tf} {bf / 2}",
            f"    patch quad 4 2 8 {-y} {-bf / 2} {-y + tf} {-bf / 2} {-y + tf} {bf / 2} {-y} {bf / 2}",
            f"    patch quad 4 8 1 {-y + tf} {-tw / 2} {y - tf} {-tw / 2} {y - tf} {tw / 2} {-y + tf} {tw / 2}",
            "}; # steel_i"]


def rc_rect_disp(out: Path) -> str:
    H, ne = 3.0, 6
    L = ["wipe", "model BasicBuilder -ndm 3 -ndf 6"]
    for k in range(ne + 1):
        L.append(f"node {k + 1} 0.0 0.0 {H * k / ne} -ndf 6")
    L.append("fix 1 1 1 1 1 1 1")
    L += MATERIALS + rc_rect_section(1)
    L.append("geomTransf PDelta 1 0.0 1.0 0.0")
    for e in range(ne):
        L.append(f"element dispBeamColumn {e + 1} {e + 1} {e + 2} 3 1 1")
    for k in range(1, ne):
        L.append(f"mass {k + 1} 0.24 0.24 0.24 0.01 0.01 0.01")
    L.append(f"mass {ne + 1} 40.0 40.0 40.0 2.0 2.0 2.0")
    motion(out, "rect", 0.002, 601, 2.5, 2.5, 7.0)
    L.append("timeSeries Path 1 -filePath rect_accel.txt -fileTime rect_time.txt -factor 1.0")
    L.append("pattern UniformExcitation 2 1 -accel 1")
    L.append(f"recorder Node -file opensees_rect_tip.txt -precision 16 -time -node {ne + 1} -dof 1 3 5 disp")
    L.append(f"recorder Node -file opensees_rect_mid.txt -precision 16 -time -node {ne // 2 + 1} -dof 1 3 5 disp")
    L += ANALYSIS.format(T=1.2, dt=0.002).splitlines()
    L.append("exit")
    return "\n".join(L) + "\n"


def rc_circ_force(out: Path) -> str:
    H = 4.0
    L = ["wipe", "model BasicBuilder -ndm 3 -ndf 6"]
    for k in range(3):
        L.append(f"node {k + 1} 0.0 0.0 {H * k / 2} -ndf 6")
    L.append("fix 1 1 1 1 1 1 1")
    L += MATERIALS + rc_circ_section(1)
    L.append("geomTransf Linear 1 1.0 0.0 0.0")
    for e in range(2):
        L.append(f"element nonlinearBeamColumn {e + 1} {e + 1} {e + 2} 5 1 1 -iter 30 1e-16")
    L.append("mass 2 1.4 1.4 1.4 0.05 0.05 0.05")
    L.append("mass 3 30.0 30.0 30.0 1.5 1.5 1.5")
    motion(out, "circ", 0.002, 601, 2.0, 2.0, 5.0)
    L.append("timeSeries Path 1 -filePath circ_accel.txt -fileTime circ_time.txt -factor 1.0")
    L.append("pattern UniformExcitation 2 1 -accel 1")
    L.append("recorder Node -file opensees_circ_tip.txt -precision 16 -time -node 3 -dof 1 3 5 disp")
    L.append("recorder Node -file opensees_circ_mid.txt -precision 16 -time -node 2 -dof 1 3 5 disp")
    L += ANALYSIS.format(T=1.2, dt=0.002).splitlines()
    L.append("exit")
    return "\n".join(L) + "\n"


def fiber_frame(out: Path) -> str:
    a, b, h = 6.0, 4.0, 3.2
    xy = [(0.0, 0.0), (a, 0.0), (a, b), (0.0, b)]
    node = lambda c, k: 10 * (c + 1) + k
    L = ["wipe", "model BasicBuilder -ndm 3 -ndf 6"]
    for c, (x, y) in enumerate(xy):
        for k in range(3):
            L.append(f"node {node(c, k)} {x} {y} {h * k} -ndf 6")
        L.append(f"fix {node(c, 0)} 1 1 1 1 1 1")
    L += MATERIALS + rc_rect_section(1) + steel_i_section(2)
    L.append("geomTransf PDelta 1 1.0 0.0 0.0")
    L.append("geomTransf Linear 2 0.0 0.0 1.0")
    L.append("geomTransf Linear 3 0.0 0.0 1.0 -jntOffset 0.25 0.0 0.0 -0.25 0.0 0.0")
    e = 1
    for c in range(4):
        L.append(f"element nonlinearBeamColumn {e} {node(c, 0)} {node(c, 1)} 5 1 1 -iter 30 1e-16"); e += 1
        L.append(f"element nonlinearBeamColumn {e} {node(c, 1)} {node(c, 2)} 4 1 1 -iter 30 1e-16"); e += 1
    for k in (1, 2):
        for c in range(4):
            i, j = node(c, k), node((c + 1) % 4, k)
            along_x = c in (0, 2)
            if c == 2 or c == 3:
                i, j = j, i
            tr = 3 if (along_x and k == 1) else 2
            L.append(f"element nonlinearBeamColumn {e} {i} {j} 5 2 {tr} -iter 30 1e-16"); e += 1
    for k, m0 in ((1, 20.0), (2, 15.0)):
        for c, f in enumerate((1.0, 1.6, 0.7, 1.2)):
            m = m0 * f
            L.append(f"mass {node(c, k)} {m} {m} {m} {0.02 * m} {0.02 * m} {0.03 * m}")
    motion(out, "frame", 0.002, 601, 2.0, 2.5, 9.0)
    L.append("timeSeries Path 1 -filePath frame_accel.txt -fileTime frame_time.txt -factor 1.0")
    L.append("pattern UniformExcitation 2 1 -accel 1")
    L.append(f"recorder Node -file opensees_frame_floor1.txt -precision 16 -time -node {node(1, 1)} -dof 1 2 3 4 5 6 disp")
    L.append(f"recorder Node -file opensees_frame_floor2.txt -precision 16 -time -node {node(2, 2)} -dof 1 2 3 4 5 6 disp")
    L += ANALYSIS.format(T=1.4, dt=0.002).splitlines()
    L.append("exit")
    return "\n".join(L) + "\n"


def column_of(section: list[str], materials: list[str], name: str, out: Path, amp: float) -> str:
    """The rc_rect_disp column (six dispBeamColumn elements, PDelta) with another section."""
    H, ne = 3.0, 6
    L = ["wipe", "model BasicBuilder -ndm 3 -ndf 6"]
    for k in range(ne + 1):
        L.append(f"node {k + 1} 0.0 0.0 {H * k / ne} -ndf 6")
    L.append("fix 1 1 1 1 1 1 1")
    L += materials + section
    L.append("geomTransf PDelta 1 0.0 1.0 0.0")
    for e in range(ne):
        L.append(f"element dispBeamColumn {e + 1} {e + 1} {e + 2} 3 1 1")
    for k in range(1, ne):
        L.append(f"mass {k + 1} 0.24 0.24 0.24 0.01 0.01 0.01")
    L.append(f"mass {ne + 1} 40.0 40.0 40.0 2.0 2.0 2.0")
    motion(out, name, 0.002, 601, 2.5, 2.5, amp)
    L.append(f"timeSeries Path 1 -filePath {name}_accel.txt -fileTime {name}_time.txt -factor 1.0")
    L.append("pattern UniformExcitation 2 1 -accel 1")
    L.append(f"recorder Node -file opensees_{name}_tip.txt -precision 16 -time -node {ne + 1} -dof 1 3 5 disp")
    L += ANALYSIS.format(T=1.2, dt=0.002).splitlines()
    L.append("exit")
    return "\n".join(L) + "\n"


def tier2_disp(out: Path) -> str:
    """Schema 1.5's materials in one section: a Concrete01 core, an ENT cover (no tension), Steel02
    bars with isotropic hardening, and an ElasticPP plate on one face."""
    h, b, c = 0.5, 0.4, 0.04
    y, z = h / 2, b / 2
    mats = ["uniaxialMaterial Concrete01 1 -35000.0 -0.004 -28000.0 -0.014",
            "uniaxialMaterial ENT 2 2.8e7",
            "uniaxialMaterial Steel02 3 4.2e5 2.0e8 0.01 18.0 0.925 0.15 0.02 1.0 0.02 1.0",
            "uniaxialMaterial ElasticPP 4 2.0e8 0.0015 -0.001 0.0"]
    sec = ["section Fiber 1 -GJ 2.0e5 {",
           f"    patch rect 1 6 6 {-y + c} {-z + c} {y - c} {z - c}",
           f"    patch rect 2 1 6 {-y} {-z} {-y + c} {z}",
           f"    patch rect 2 1 6 {y - c} {-z} {y} {z}",
           f"    layer straight 3 3 5.1e-4 {-y + c} {-z + c} {-y + c} {z - c}",
           f"    layer straight 3 3 5.1e-4 {y - c} {-z + c} {y - c} {z - c}",
           f"    patch rect 4 1 4 {y} {-z} {y + 0.004} {z}",
           "}"]
    return column_of(sec, mats, "tier2", out, 7.0)


def hardening_disp(out: Path) -> str:
    """A steel box of Hardening fibers (kinematic and isotropic hardening)."""
    mats = ["uniaxialMaterial Hardening 1 2.0e8 3.45e5 2.0e6 4.0e6"]
    sec = ["section Fiber 1 -GJ 4.0e4 {",
           "    patch rect 1 2 8 0.13 -0.1 0.15 0.1",
           "    patch rect 1 2 8 -0.15 -0.1 -0.13 0.1",
           "    patch rect 1 8 1 -0.13 -0.1 0.13 -0.088",
           "    patch rect 1 8 1 -0.13 0.088 0.13 0.1",
           "}"]
    return column_of(sec, mats, "hardening", out, 9.0)


def aggregator_pier(out: Path, name: str, fiber: bool) -> str:
    """A 2 m squat pier of two nonlinearBeamColumn elements (PDelta) whose section is an Aggregator
    (schema 1.6): the base section (the rectangular RC fiber section, or an elastic one) with a
    Steel01 shear spring Vy (the shaking's direction) that yields and an elastic Vz."""
    H = 2.0
    L = ["wipe", "model BasicBuilder -ndm 3 -ndf 6"]
    for k in range(3):
        L.append(f"node {k + 1} 0.0 0.0 {H * k / 2} -ndf 6")
    L.append("fix 1 1 1 1 1 1 1")
    L += MATERIALS + ["uniaxialMaterial Steel01 6 60.0 2.0e6 0.05", "uniaxialMaterial Elastic 7 1.6e6"]
    L += rc_rect_section(1) if fiber else ["section Elastic 1 3.0e7 0.2 4.17e-3 2.67e-3 1.25e7 5.5e-3"]
    L.append("section Aggregator 2 6 Vy 7 Vz -section 1")
    L.append("geomTransf PDelta 1 0.0 1.0 0.0")
    for e in range(2):
        L.append(f"element nonlinearBeamColumn {e + 1} {e + 1} {e + 2} 5 2 1 -iter 30 1e-16")
    L.append("mass 2 1.0 1.0 1.0 0.05 0.05 0.05")
    L.append("mass 3 40.0 40.0 40.0 2.0 2.0 2.0")
    motion(out, name, 0.002, 601, 2.5, 2.5, 5.0)
    L.append(f"timeSeries Path 1 -filePath {name}_accel.txt -fileTime {name}_time.txt -factor 1.0")
    L.append("pattern UniformExcitation 2 1 -accel 1")
    L.append(f"recorder Node -file opensees_{name}_tip.txt -precision 16 -time -node 3 -dof 1 3 5 disp")
    L.append(f"recorder Node -file opensees_{name}_mid.txt -precision 16 -time -node 2 -dof 1 3 5 disp")
    L += ANALYSIS.format(T=1.2, dt=0.002).splitlines()
    L.append("exit")
    return "\n".join(L) + "\n"


def parallel_column(out: Path, name: str, force: bool) -> str:
    """A 3 m column whose section is `section Parallel` (schema 1.6): an elastic section (a steel
    jacket) acting with the rectangular RC fiber section, named jacket first. Six dispBeamColumn
    elements, or two nonlinearBeamColumn elements (-iter 30 1e-16), PDelta; the shaking yields the
    fibers."""
    H, ne = 3.0, (2 if force else 6)
    L = ["wipe", "model BasicBuilder -ndm 3 -ndf 6"]
    for k in range(ne + 1):
        L.append(f"node {k + 1} 0.0 0.0 {H * k / ne} -ndf 6")
    L.append("fix 1 1 1 1 1 1 1")
    L += MATERIALS + rc_rect_section(1)
    L.append("section Elastic 2 2.0e8 4.0e-3 1.2e-4 0.9e-4 7.7e7 1.5e-4")
    L.append("section Parallel 3 2 1")
    L.append("geomTransf PDelta 1 0.0 1.0 0.0")
    for e in range(ne):
        if force:
            L.append(f"element nonlinearBeamColumn {e + 1} {e + 1} {e + 2} 5 3 1 -iter 30 1e-16")
        else:
            L.append(f"element dispBeamColumn {e + 1} {e + 1} {e + 2} 3 3 1")
    for k in range(1, ne):
        L.append(f"mass {k + 1} 0.24 0.24 0.24 0.01 0.01 0.01")
    L.append(f"mass {ne + 1} 40.0 40.0 40.0 2.0 2.0 2.0")
    motion(out, name, 0.002, 601, 2.5, 2.5, 9.0)
    L.append(f"timeSeries Path 1 -filePath {name}_accel.txt -fileTime {name}_time.txt -factor 1.0")
    L.append("pattern UniformExcitation 2 1 -accel 1")
    L.append(f"recorder Node -file opensees_{name}_tip.txt -precision 16 -time -node {ne + 1} -dof 1 3 5 disp")
    L += ANALYSIS.format(T=1.2, dt=0.002).splitlines()
    L.append("exit")
    return "\n".join(L) + "\n"


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    (out / "rc_rect_disp.tcl").write_text(rc_rect_disp(out), newline="\n")
    (out / "rc_circ_force.tcl").write_text(rc_circ_force(out), newline="\n")
    (out / "fiber_frame.tcl").write_text(fiber_frame(out), newline="\n")
    (out / "tier2_disp.tcl").write_text(tier2_disp(out), newline="\n")
    (out / "hardening_disp.tcl").write_text(hardening_disp(out), newline="\n")
    (out / "agg_fiber_force.tcl").write_text(aggregator_pier(out, "aggf", True), newline="\n")
    (out / "agg_elastic_force.tcl").write_text(aggregator_pier(out, "agge", False), newline="\n")
    (out / "par_disp.tcl").write_text(parallel_column(out, "pard", False), newline="\n")
    (out / "par_force.tcl").write_text(parallel_column(out, "parf", True), newline="\n")


if __name__ == "__main__":
    main()
