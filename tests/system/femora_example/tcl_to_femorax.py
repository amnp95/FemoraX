#!/usr/bin/env python3
"""Convert the Tcl that Femora exports for a soil column into a FemoraX model file.

    .venv/bin/python tests/system/femora_example/tcl_to_femorax.py <model.tcl> <model.femorax.h5>
        [--explicit DT] [--recorder-dt DT] [--recorder FILE] [--responses "disp vel ..."]

A test tool, not the Femora exporter (Femora owns that): it reads the subset of Femora's
Tcl export that its nonlinear layered soil column and its DRM basin use, so OpenSees and
FemoraX run the same model, and stops on anything else. Partitioned (OpenSeesMP) exports
are merged into one model: the `if {$pid == k}` guards are skipped and nodes repeated in
several partitions are kept once (their coordinates must agree). Recognised:

  set NAME VALUE                     (only to resolve $NAME in fixX / fixY / fixZ)
  nDMaterial PressureDependMultiYield tag nd rho ... c   (Femora's 22 values)
  nDMaterial PressureIndependMultiYield tag nd rho G K cohesi peakShearStra frictionAng
             refPress pressDependCoe noYieldSurf             (Femora's 10 values, no pairs)
  nDMaterial ElasticIsotropic tag E nu rho
  nDMaterial DruckerPrager | J2CyclicBoundingSurface | PressureDependMultiYield02 | PressureDependMultiYield03
             | ManzariDafalias tag ...   (schema 1.22; OpenSees' positional optionals, pairs after a negative
                                          noYieldSurf)
  node tag x y z -ndf 3 (or -ndf 6: beam nodes)
  element stdBrick tag n1 .. n8 mat b1 b2 b3 [-lumped]
  element FourNodeTetrahedron|SSPtet tag n1 .. n4 mat [b1 b2 b3]; element TenNodeTetrahedron|TenNodeTetrahedronStd
          tag n1 .. n10 mat [b1 b2 b3]   (schema 1.23; Std has its last two nodes the other way round)
  element ASDShellQ4 tag n1 .. n4 secTag [-local x y z]; element ASDShellT3 tag n1 .. n3 secTag [-local x y z]
          (schema 1.24: FourNodeShell, ThreeNodeShell); section ElasticMembranePlateSection tag E nu h rho [Ep_mod]
  section LayeredShell tag n mat1 h1 ... matn hn                     (schema 1.25)
  nDMaterial ASDConcrete3D tag E nu -Te .. -Ts .. [-Td ..] -Ce .. -Cs .. [-Cd ..] | -fc fc [-ft ft]
          [-rho rho] [-Kc Kc] [-cdf cdf] [-autoRegularization lch_ref]   (schema 1.25: PlasticDamageConcrete; the laws of
          -fc and -ft as OpenSees makes them, in N and mm; -implex, -crackPlanes, -eta and -tangent are refused)
  nDMaterial PlateRebar tag uniTag angle                             (schema 1.25: SmearedRebar)
  nDMaterial J2PlateFibre tag E nu sigmaY Hiso Hkin [rho [sigmaYn]]  (schema 1.26: PlasticSteel; sigmaYn = sigmaY only)
  section Elastic tag E A Iz Iy G J                                  (schema 1.1)
  uniaxialMaterial Elastic tag E [eta [Eneg]] | Steel01 tag fy E0 b [a1 a2 a3 a4]
                   | Concrete02 tag fc epsc0 fcu epscu [rat ft Ets]   (schema 1.4)
                   | Steel02 | Concrete01 | ElasticPP | ENT | Hardening (schema 1.5)
  section Aggregator tag mat1 code1 ... -section base; section Parallel tag sec1 sec2 ...  (schema 1.6)
  section Fiber tag -GJ GJ [-noCentroid] { fiber y z A mat; patch rect|quad|circ ...;
      layer straight|circ ... }                                      (schema 1.4: every patch and
      layer turned into fibers as OpenSees does: fibers, then patches, then layers)
  geomTransf Linear|PDelta|Corotational tag vx vy vz [-jntOffset dXi dYi dZi dXj dYj dZj]
  element dispBeamColumn tag i j nIP secTag transfTag [-mass m] [-cMass]
  element trussSection tag i j secTag [-rho rho] [-cMass flag] [-doRayleigh flag]  (schema 1.7)
  element corotTruss tag i j A matTag -rho rho [-cMass 0] [-doRayleigh flag]  (schema 1.26: Cable; its material Elastic
          with Eneg = E (carries compression) or 0 (tension only), or uniaxialMaterial InitStressMaterial tag other sig0, or
          InitStrainMaterial tag other eps0, of one: the tension sig0 A, or E eps0 A (negative: a cable that hangs loose). OpenSees refers EA to the stressed length: the Cable's EA is E A less the tension)
  element twoNodeLink tag i j -mat m1 .. -dir d1 .. [-orient [x1 x2 x3] y1 y2 y3] [-shearDist s s]  (schema 1.26: Link;
          one group per materials, directions, axes and position; -pDelta, -doRayleigh and -mass are refused)
  element PML tag n1 .. n8 matTag thick Box|General p1 .. p6 [-Newmark g b e k]
        [-alphabeta a0 b0 | -m m -R R [-Cp Cp]]                                  (schema 1.20)
  element nonlinearBeamColumn|forceBeamColumn tag i j nIP secTag transfTag [-mass m]
          [-iter maxIters tol]                                       (schema 1.3: Lobatto points)
  mass node m1 .. m_ndf                                              (nodal masses)
  equalDOF retained constrained dofs...
  rigidLink beam|bar master slave                                    (schema 1.2)
  rigidDiaphragm perp master slaves...                               (schema 1.2)
  element ASDEmbeddedNodeElement tag C R1 R2 R3 R4 [-rot] [-K K] [-KP KP]   (schema 1.2: the
      node embedded in the tetrahedron of its four corners, an exact tie; -K and -KP are
      OpenSees' penalty and have no counterpart; -p and the triangle form are refused)
  element EmbeddedNodeContact tag C R1 R2 R3 R4 Kn Kt mu [-orient x y z] [-intType 0|1]   (schema 1.21:
      one group per Kn, Kt, mu and intType, each element's normal in orient; the 2D form is refused)
  fixX / fixY / fixZ coordinate dofs... -tol tol
  fix node flags...
  region tag -ele ... -rayleigh alphaM betaK betaKinit betaKcomm    (inside eval "...")
  region tag -nodeOnly nodes -rayleigh alphaM betaK betaKinit betaKcomm (nodal masses only; schema 1.9 nodes)
  damping Uniform tag ratio freq1 freq2 [-activateTime Ta] [-deactivateTime Td] [-fact ts]
                    [-volume r] [-shear r]                         (FemoraX's group ratios, schema 1.13)
  region tag -ele ... -damp dampingTag                               (inside eval "...")
  timeSeries Path tag -filePath f -fileTime f -factor x | -values {..} -time {..} | -dt dt
  timeSeries Constant|Linear tag [-factor f]; pattern Plain tag ts [-fact f] { load ...; eleLoad
  -ele tags -type -beamUniform Wy Wz [Wx] | -beamPoint Py Pz xL [Px] (schema 1.11) };
  loadConst [-time t]                                                (schema 1.8)
  rayleigh aM bK bK0 bKc (the global command: a region of every element and every node, schema 1.9)
  pattern UniformExcitation tag dof -accel series
  pattern H5DRM tag "file" factor crdScale distanceTolerance doTransform T00..T22 x0 x1 x2
  recorder vtkhdf file -dT dt responses...
  recorder Node -file f -precision p -time -node tags -dof dofs response   (opensees_* -> femorax_*)
  updateMaterialStage -material tag -stage s
  setTime t
  the analysis blocks of Femora's Analysis.to_tcl (test, algorithm, integrator Newmark or
  LoadControl, its FemoraAnalyzeTransientStep procedure: max retries, sublevels, substeps;
  the loop: a number of steps or a final time)

Options (FemoraX studies; each changes the model and says so):
  --explicit DT     every Transient stage runs ExplicitDifference (algorithm Linear) at step
                    DT, and every stdBrick and tetrahedron gets lumped mass (ExplicitDifference needs it);
                    static stages are unchanged
  --recorder-dt DT  the VTKHDF recorder's interval
  --recorder FILE   the VTKHDF file FemoraX writes (default femorax.vtkhdf)
  --responses R     the VTKHDF responses (default: the Tcl's)

Femora's helper procedures, progress output and MPI guards are skipped.
"""

from __future__ import annotations

import math
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "schema" / "v0"))
import writer as w  # noqa: E402

PDMY_ORDER = ["nd", "rho", "refShearModul", "refBulkModul", "frictionAng", "peakShearStra", "refPress",
              "pressDependCoe", "PTAng", "contrac", "dilat1", "dilat2", "liquefac1", "liquefac2", "liquefac3",
              "noYieldSurf", "e", "cs1", "cs2", "cs3", "pa", "c"]
PIMY_ORDER = ["nd", "rho", "refShearModul", "refBulkModul", "cohesi", "peakShearStra", "frictionAng", "refPress",
              "pressDependCoe", "noYieldSurf"]

# Schema 1.23's elements: Tcl name -> node count, and the solids' type in the model file by node count.
TETRAHEDRA = {"FourNodeTetrahedron": 4, "SSPtet": 4, "TenNodeTetrahedron": 10, "TenNodeTetrahedronStd": 10}
SOLIDS = {8: "stdBrick", 4: "FourNodeTetrahedron", 10: "TenNodeTetrahedron"}
# Schema 1.24's shells: Tcl name -> node count and type in the model file.
SHELLS = {"ASDShellQ4": (4, "FourNodeShell"), "ASDShellT3": (3, "ThreeNodeShell")}

# Schema 1.22's materials: (required names, optional names with OpenSees' defaults) in Tcl order. "noYieldSurf" is
# followed by 2 |noYieldSurf| pair values when negative.
NEW_MATERIALS = {
    "DruckerPrager": (["k", "G", "sigmaY", "rho", "rhoBar", "Kinf", "Ko", "delta1", "delta2", "H", "theta"],
                      [("density", 0.0), ("atmPressure", 101.0)]),
    "J2CyclicBoundingSurface": (["G", "K", "Su", "Den", "h", "m", "h0", "chi", "beta"], []),
    "PressureDependMultiYield02": (["nd", "rho", "refShearModul", "refBulkModul", "frictionAng", "peakShearStra",
                                    "refPress", "pressDependCoe", "PTAng", "contrac1", "contrac3", "dilat1", "dilat3"],
                                   [("noYieldSurf", 20), ("contrac2", 5.0), ("dilat2", 3.0), ("liquefac1", 1.0),
                                    ("liquefac2", 0.0), ("e", 0.6), ("cs1", 0.9), ("cs2", 0.02), ("cs3", 0.7),
                                    ("pa", 101.0), ("c", 0.1)]),
    "PressureDependMultiYield03": (["nd", "rho", "refShearModul", "refBulkModul", "frictionAng", "peakShearStra",
                                    "refPress", "pressDependCoe", "PTAng", "mType", "ca", "cb", "cc", "cd", "ce", "da",
                                    "db", "dc"],
                                   [("noYieldSurf", 20), ("liquefac1", 1.0), ("liquefac2", 0.0), ("pa", 101.0),
                                    ("c", 1.73)]),
    "ManzariDafalias": (["G0", "nu", "e_init", "Mc", "c", "lambda_c", "e0", "ksi", "P_atm", "m", "h0", "Ch", "nb",
                         "A0", "nd", "z_max", "cz", "Rho"],
                        [("IntScheme", 1), ("TanType", 0), ("JacoType", 1), ("TolF", 1.0e-7), ("TolR", 1.0e-7)]),
}
NEW_MATERIAL_INTS = {("PressureDependMultiYield02", "nd"), ("PressureDependMultiYield02", "noYieldSurf"),
                     ("PressureDependMultiYield03", "nd"), ("PressureDependMultiYield03", "noYieldSurf"),
                     ("PressureDependMultiYield03", "mType"), ("ManzariDafalias", "IntScheme"),
                     ("ManzariDafalias", "TanType"), ("ManzariDafalias", "JacoType")}


def parse_new_material(kind: str, values: list[str], line: str) -> dict:
    """One of schema 1.22's materials from its Tcl values (after the tag), OpenSees' positional optionals."""
    required, optional = NEW_MATERIALS[kind]
    if len(values) < len(required):
        raise Unsupported(line)
    out = {"type": kind}
    out.update(zip(required, (float(x) for x in values[:len(required)])))
    rest = [float(x) for x in values[len(required):]]
    for name, default in optional:
        out[name] = rest.pop(0) if rest else default
        if name == "noYieldSurf" and out[name] < 0:
            n = int(-out[name])
            if len(rest) < 2 * n:
                raise Unsupported(line)
            out["pairs"] = [[rest[2 * k], rest[2 * k + 1]] for k in range(n)]
            del rest[:2 * n]
    if rest:
        raise Unsupported(line)
    return out


class Unsupported(Exception):
    pass


def concrete_laws_from_strength(E: float, fc: float, ft: float, lch_ref: float | None) -> dict:
    """The laws of nDMaterial ASDConcrete3D's -fc and -ft (OpenSees 7c26b36, ASDConcrete3DMaterial.cpp; N and mm: the
    fracture energy 0.073 fc^0.18 N/mm holds in those units), operation by operation."""
    def damage(strain, stress, plastic):
        d = [1.0 - s / ((x - min(p, x - s / E)) * E) for x, s, p in list(zip(strain, stress, plastic))[2:]]
        return [0.0, 0.0] + [min(1.0, max(0.0, v)) for v in d]  # as OpenSees' HardeningLaw does with them

    def bezier3(x, x0, x1, x2, y0, y1, y2):
        A = x0 - 2.0 * x1 + x2
        if abs(A) < 1.0e-12:
            x1 = x1 + 1.0e-6 * (x2 - x0)
            A = x0 - 2.0 * x1 + x2
        if A == 0.0:
            return 0.0
        B, C = 2.0 * (x1 - x0), x0 - x
        t = (math.sqrt(B * B - 4.0 * A * C) - B) / (2.0 * A)
        return (y0 - 2.0 * y1 + y2) * t * t + 2.0 * (y1 - y0) * t + y0

    ec, ec1 = 2 * fc / E, fc / E
    ec_pl = (ec - ec1) * 0.4 + ec1
    Gt = 0.073 * fc ** 0.18
    Gc = 2 * Gt * (fc * fc) / (ft * ft)
    if lch_ref is None:
        lch_ref = min(0.01 * Gc / (0.5 * fc * (ec - ec_pl)), 0.01 * Gt / (0.5 * ft * (ft / E)))
    Gt, Gc = Gt / lch_ref, Gc / lch_ref
    e1 = 1.5 * ft / E
    ep = e1 - ft / E
    f2, f3, w2 = 0.2 * ft, 1.0e-3 * ft, Gt / ft
    e2 = w2 + f2 / E + ep
    e2 = 1.001 * e1 if e2 <= e1 else e2
    e3 = 5.0 * w2 + f3 / E + ep
    e3 = 1.001 * e2 if e3 <= e2 else e3
    Te, Ts = [0.0, 0.9 * ft / E, e1, e2, e3, 10.0 * e3], [0.0, 0.9 * ft, ft, f2, f3, f3]
    fc0, fcr = 0.5 * fc, 0.1 * fc
    ec0, Gc1 = fc0 / E, 0.5 * fc * (ec - ec_pl)
    ecr = ec + 2.0 * max(0.01 * Gc1, Gc - Gc1) / (fc + fcr)
    Ce, Cs, Cp = [0.0, ec0], [0.0, fc0], [0.0, 0.0]
    for i in range(9):
        x = ec0 + (i + 1) * ((ec - ec0) / 9)
        Ce.append(x)
        Cs.append(bezier3(x, ec0, ec1, ec, fc0, fc, fc))
        Cp.append(Cp[-1] + 0.7 * (x - Cp[-1]))
    Ce, Cs, Cp = Ce + [ecr, ecr + ec0], Cs + [fcr, fcr], Cp + [Cp[-1] + 0.7 * (ecr - Cp[-1])] * 2
    return {"tension": (Te, Ts, damage(Te, Ts, [0.0, 0.0, ep, 0.9 * e2, 0.8 * e3, 0.8 * e3])),
            "compression": (Ce, Cs, damage(Ce, Cs, Cp))}


def plastic_damage_concrete(tok: list[str], line: str) -> dict:
    """nDMaterial ASDConcrete3D tag E nu options -> PlasticDamageConcrete (schema 1.25)."""
    out = {"type": "PlasticDamageConcrete", "E": float(tok[3]), "nu": float(tok[4])}
    options: dict[str, list[float]] = {}
    name = None
    for t in tok[5:]:
        try:
            value = float(t)
        except ValueError:
            name = t
            if name in options or name not in ("-Te", "-Ts", "-Td", "-Ce", "-Cs", "-Cd", "-fc", "-ft", "-rho", "-Kc", "-cdf",
                                               "-autoRegularization"):
                raise Unsupported(f"{line} (option {t})") from None
            options[name] = []
            continue
        if name is None:
            raise Unsupported(line)
        options[name].append(value)
    for option, key in (("-rho", "rho"), ("-Kc", "Kc"), ("-cdf", "cdf"), ("-autoRegularization", "lch_ref")):
        if option in options:
            out[key], = options[option]
    if "-fc" in options:
        fc, = options["-fc"]
        ft, = options.get("-ft", [0.1 * fc])
        laws = concrete_laws_from_strength(out["E"], fc, ft, out.get("lch_ref"))
    else:
        laws = {"tension": [options.get(k, []) for k in ("-Te", "-Ts", "-Td")],
                "compression": [options.get(k, []) for k in ("-Ce", "-Cs", "-Cd")]}
    for side in ("tension", "compression"):
        for part, values in zip(("strain", "stress", "damage"), laws[side]):
            if values:
                out[f"{side}_{part}"] = values
    return out


def logical_lines(text: str) -> list[str]:
    out = []
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("#") or not line:
            continue
        out.append(line)
    return out


def parse_analysis(lines: list[str], i: int) -> tuple[dict, int]:
    """An analysis block from 'Starting analysis : name' to its wipeAnalysis."""
    name = re.search(r'Starting analysis : ([^"]+)"', lines[i]).group(1)
    a: dict = {"name": name, "analysis_type": "Transient", "max_retries": 0}
    level_limit = substeps = None
    while not lines[i].startswith("wipeAnalysis"):
        s = lines[i]
        tok = s.split()
        if tok[0] == "constraints":
            a["constraint_handler"] = tok[1]
            if tok[1] == "Penalty":
                # FemoraX eliminates every constraint exactly (no penalty): Transformation is its
                # counterpart; a model whose constraints differ under the two would differ anyway.
                print(f"note: analysis {name}: constraints Penalty written as Transformation (FemoraX's exact elimination)")
                a["constraint_handler"] = "Transformation"
        elif tok[0] == "numberer":
            a["numberer"] = tok[1]
        elif tok[0] == "system":
            a["system"] = tok[1]
        elif tok[0] == "test":
            a["test_type"], a["test_tol"], a["test_max_iter"] = tok[1], float(tok[2]), int(tok[3])
        elif tok[0] == "algorithm":
            a["algorithm"] = tok[1]
            if a["algorithm"] not in ("Newton", "ModifiedNewton", "Linear"):
                raise Unsupported(f"algorithm {tok[1]}")
            if "-factoronce" in tok:
                a["modified_newton_factor_once"] = 1
            if "-initial" in tok:
                a["modified_newton_initial"] = 1
        elif tok[0] == "integrator":
            if tok[1] == "Newmark" and len(tok) == 4:
                a["integrator"], a["gamma"], a["beta"] = "Newmark", float(tok[2]), float(tok[3])
            elif tok[1] == "LoadControl" and len(tok) == 6:
                a["integrator"], a["load_increment"] = "LoadControl", float(tok[2])
                a["num_iter"], a["min_increment"], a["max_increment"] = int(tok[3]), float(tok[4]), float(tok[5])
            elif tok[1] in ("ExplicitDifference", "CentralDifference") and len(tok) == 2:
                a["integrator"] = tok[1]
            else:
                raise Unsupported(f"integrator {' '.join(tok[1:])}")
        elif tok[0] == "analysis":
            if tok[1] not in ("Transient", "Static"):
                raise Unsupported(f"analysis {tok[1]}")
            a["analysis_type"] = tok[1]
        elif tok[0] == "initialize":
            a["initialize"] = 1
        elif m := re.search(r"\$FemoraRetry < (\d+)\}", s):
            a["max_retries"] = int(m.group(1))
        elif m := re.match(r"if \{\$level >= (\d+)\}", s):
            level_limit = int(m.group(1))
        elif m := re.search(r"\$dt / double\((\d+)\)", s):
            substeps = int(m.group(1))
        elif m := re.match(r"set FemoraAnalysisTotal (\d+)$", s):
            a["num_steps"] = int(m.group(1))
        elif m := re.match(r"while \{\[getTime\] < ([0-9.eE+-]+)\}", s):
            a["final_time"] = float(m.group(1))
        elif m := re.search(r"\[FemoraAnalyzeTransientStep ([0-9.eE+-]+) 0\]", s):
            a["dt"] = float(m.group(1))
        i += 1
    if level_limit:
        a["num_sublevels"], a["num_substeps"] = level_limit, substeps
    for k in ("algorithm", "integrator", "test_type") + (("dt",) if a["analysis_type"] == "Transient" else ("num_steps",)):
        if k not in a:
            raise Unsupported(f"analysis {name}: no {k}")
    return a, i + 1


def quad_patch_fibers(mat: int, n_ij: int, n_jk: int, vert: list[tuple[float, float]]) -> list[tuple]:
    """OpenSees' QuadPatch::getCells with QuadCell's area and centroid (the same operations in the
    same order, so the fibers agree to the last digit)."""
    out = []
    d_xi, d_eta = 2.0 / n_ij, 2.0 / n_jk
    for j in range(n_jk):
        for i in range(n_ij):
            nat = [(-1.0 + d_xi * i, -1.0 + d_eta * j), (-1.0 + d_xi * (i + 1), -1.0 + d_eta * j),
                   (-1.0 + d_xi * (i + 1), -1.0 + d_eta * (j + 1)), (-1.0 + d_xi * i, -1.0 + d_eta * (j + 1))]
            v = []
            for xi, eta in nat:
                N = [(1.0 - xi) * (1.0 - eta) / 4.0, (1.0 + xi) * (1.0 - eta) / 4.0,
                     (1.0 + xi) * (1.0 + eta) / 4.0, (1.0 - xi) * (1.0 + eta) / 4.0]
                y = z = 0.0
                for k in range(4):
                    y += N[k] * vert[k][0]
                    z += N[k] * vert[k][1]
                v.append((y, z))
            area = 0.0
            for k in range(4):
                k1 = (k + 1) % 4
                area += (v[k1][1] - v[k][1]) * (v[k1][0] + v[k][0])
            area /= 2.0
            cgy = cgz = 0.0
            for k in range(4):
                k1 = (k + 1) % 4
                yi, zi = v[k]
                dyi, dzi = v[k1][0] - yi, v[k1][1] - zi
                integ = yi * zi + (yi * dzi + zi * dyi) / 2.0 + dyi * dzi / 3.0
                cgy -= dyi * integ
                cgz += dzi * integ
            out.append((cgy / area, cgz / area, area, mat))
    return out


def circ_patch_fibers(mat: int, n_circ: int, n_rad: int, yc: float, zc: float, r_int: float, r_ext: float,
                      ang0: float, ang1: float) -> list[tuple]:
    """OpenSees' CircPatch::getCells with CircSectionCell."""
    out = []
    pi = math.acos(-1.0)
    a0, a1 = pi * ang0 / 180.0, pi * ang1 / 180.0
    d_rad, d_theta = (r_ext - r_int) / n_rad, (a1 - a0) / n_circ
    for j in range(n_rad):
        r1 = r_int + d_rad * j
        r2 = r1 + d_rad
        for i in range(n_circ):
            theta = (a0 + d_theta * i) + d_theta / 2.0
            a = d_theta / 2.0
            At, ct = a * r2 * r2, 2.0 * r2 * math.sin(a) / (3.0 * a)
            A1, c1 = a * r1 * r1, 2.0 * r1 * math.sin(a) / (3.0 * a)
            A = At - A1
            c = (At * ct - A1 * c1) / A
            out.append((math.cos(theta) * c + yc, math.sin(theta) * c + zc, A, mat))
    return out


def layer_fibers(tok: list[str]) -> list[tuple]:
    """OpenSees' StraightReinfLayer and CircReinfLayer::getReinfBars."""
    mat, n, area = int(tok[2]), int(tok[3]), float(tok[4])
    x = [float(t) for t in tok[5:]]
    if tok[1] == "straight" and len(x) == 4:
        if n == 1:
            return [((x[0] + x[2]) / 2, (x[1] + x[3]) / 2, area, mat)]
        dy, dz = (x[2] - x[0]) / (n - 1), (x[3] - x[1]) / (n - 1)
        return [(x[0] + dy * i, x[1] + dz * i, area, mat) for i in range(n)]
    if tok[1] == "circ" and len(x) in (3, 5):
        yc, zc, rad = x[:3]
        ang0, ang1 = (x[3], x[4]) if len(x) == 5 else (0.0, 360.0 - 360.0 / n)
        if len(x) == 5 and ang1 - ang0 >= 360.0 and n > 0:
            ang1 = ang0 + 360.0 - 360.0 / n
        pi = math.acos(-1.0)
        a0, a1 = pi * ang0 / 180.0, pi * ang1 / 180.0
        d = (a1 - a0) / (n - 1) if n > 1 else 0.0
        return [(yc + rad * math.cos(a0 + d * i), zc + rad * math.sin(a0 + d * i), area, mat) for i in range(n)]
    raise Unsupported("layer " + " ".join(tok[1:]))


def fiber_section(head: list[str], body: list[str]) -> dict:
    """`section Fiber tag -GJ GJ [-noCentroid] { body }`: OpenSees' fiber order (the single fibers,
    then the patches' cells, then the layers' bars; each in the order of its commands)."""
    opts = head[3:]
    sec = {"GJ": None, "centroid": True}
    i = 0
    while i < len(opts):
        if opts[i] == "-GJ":
            sec["GJ"] = float(opts[i + 1])
            i += 2
        elif opts[i] == "-noCentroid":
            sec["centroid"] = False
            i += 1
        else:
            raise Unsupported("section Fiber option " + opts[i])
    if sec["GJ"] is None:
        raise Unsupported("section Fiber without -GJ (OpenSees refuses a 3D fiber section without torsion)")
    single, patches, layers = [], [], []
    for line in body:
        tok = line.split(";")[0].split()
        if not tok:
            continue
        if tok[0] == "fiber" and len(tok) == 5:
            single.append((float(tok[1]), float(tok[2]), float(tok[3]), int(tok[4])))
        elif tok[0] == "patch" and tok[1] in ("rect", "rectangular") and len(tok) == 9:
            y1, z1, y2, z2 = (float(t) for t in tok[5:9])
            patches += quad_patch_fibers(int(tok[2]), int(tok[3]), int(tok[4]), [(y1, z1), (y2, z1), (y2, z2), (y1, z2)])
        elif tok[0] == "patch" and tok[1] in ("quad", "quadr") and len(tok) == 13:
            c = [float(t) for t in tok[5:13]]
            patches += quad_patch_fibers(int(tok[2]), int(tok[3]), int(tok[4]), [(c[2 * k], c[2 * k + 1]) for k in range(4)])
        elif tok[0] == "patch" and tok[1] == "circ" and len(tok) == 11:
            patches += circ_patch_fibers(int(tok[2]), int(tok[3]), int(tok[4]), *(float(t) for t in tok[5:11]))
        elif tok[0] == "layer":
            layers += layer_fibers(tok)
        else:
            raise Unsupported("in section Fiber: " + line)
    sec["fibers"] = single + patches + layers
    if not sec["fibers"]:
        raise Unsupported("section Fiber without fibers")
    return sec


def take_fiber_sections(lines: list[str]) -> tuple[list[str], dict[int, dict]]:
    """Cut the `section Fiber ... { ... }` blocks out of the lines."""
    rest, found = [], {}
    i = 0
    while i < len(lines):
        tok = lines[i].split()
        if tok[:2] == ["section", "Fiber"]:
            head = lines[i].split("{")[0].split()
            body = [lines[i].split("{", 1)[1]] if "{" in lines[i] else []
            while "}" not in body[-1] if body else True:
                i += 1
                body.append(lines[i])
            body[-1] = body[-1].split("}")[0]
            found[int(head[2])] = fiber_section(head, body)
        else:
            rest.append(lines[i])
        i += 1
    return rest, found


def uniaxial_material(tok: list[str]) -> dict:
    x = [float(t) for t in tok[3:]]
    if tok[1] == "Elastic" and len(x) in (1, 2, 3):
        d = {"type": "Elastic", "E": x[0]}
        if len(x) >= 2:
            d["eta"] = x[1]
        if len(x) == 3:
            d["Eneg"] = x[2]
        return d
    if tok[1] == "Steel01" and len(x) in (3, 7):
        return {"type": "Steel01", **dict(zip(["fy", "E0", "b", "a1", "a2", "a3", "a4"], x))}
    if tok[1] == "Concrete02" and len(x) in (4, 7):
        return {"type": "Concrete02", **dict(zip(["fc", "epsc0", "fcu", "epscu", "rat", "ft", "Ets"], x))}
    if tok[1] == "Steel02" and len(x) in (3, 6, 10, 11):
        return {"type": "Steel02", **dict(zip(["Fy", "E0", "b", "R0", "cR1", "cR2", "a1", "a2", "a3", "a4", "sigInit"], x))}
    if tok[1] == "Concrete01" and len(x) == 4:
        return {"type": "Concrete01", **dict(zip(["fpc", "epsc0", "fpcu", "epscu"], x))}
    if tok[1] == "ElasticPP" and len(x) in (2, 4):
        return {"type": "ElasticPP", **dict(zip(["E", "epsyP", "epsyN", "eps0"], x))}
    if tok[1] == "ENT" and len(x) in (1, 3):
        return {"type": "ENT", **dict(zip(["E", "a", "b"], x))}
    if tok[1] == "Hardening" and len(x) in (4, 5):  # the fifth (eta) is not used by OpenSees either
        return {"type": "Hardening", **dict(zip(["E", "sigmaY", "H_iso", "H_kin"], x[:4]))}
    raise Unsupported(" ".join(tok))


def cable_material(tag: int, uniaxial: dict[int, dict], initial: dict[int, tuple[int, str, float]]) -> tuple[float, float, bool]:
    """The modulus, the stress in the model's geometry and whether it carries compression, of a corotTruss' material."""
    base, kind, value = initial.get(tag, (tag, "stress", 0.0))
    p = uniaxial.get(base, {})
    if p.get("type") != "Elastic" or p.get("eta", 0.0) != 0.0 or p.get("Eneg", p["E"]) not in (p["E"], 0.0):
        raise Unsupported(f"element corotTruss with material {tag}: Elastic with the same modulus in compression or none, or an "
                          "InitStressMaterial or InitStrainMaterial of one")
    return p["E"], value * (p["E"] if kind == "strain" else 1.0), p.get("Eneg", p["E"]) != 0.0


def corot_truss(tok: list[str], uniaxial: dict, initial: dict, line: str) -> tuple:
    """element corotTruss tag i j A matTag options -> (tag, nodes, tension, (EA, rho, compression), whether Rayleigh damping
    acts on it)."""
    options = dict(zip(tok[7::2], tok[8::2]))
    if len(tok) < 7 or len(tok) % 2 == 0 or set(options) - {"-rho", "-cMass", "-doRayleigh"} or int(options.get("-cMass", 0)):
        raise Unsupported(line + " (FemoraX: element corotTruss tag i j A matTag -rho rho [-cMass 0] [-doRayleigh flag])")
    area = float(tok[5])
    modulus, sig0, compression = cable_material(int(tok[6]), uniaxial, initial)
    tension = sig0 * area
    return (int(tok[2]), [int(tok[3]), int(tok[4])], tension,
            (modulus * area - tension, float(options.get("-rho", 0.0)), compression), bool(int(options.get("-doRayleigh", 0))))


def two_node_link(tok: list[str], nodes: dict, line: str) -> tuple:
    """element twoNodeLink tag i j -mat .. -dir .. options -> (tag, nodes, (directions, materials, x, yp, position))."""
    def is_number(t):
        return re.fullmatch(r"[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?", t) is not None

    options, k = {}, 5
    while k < len(tok):
        name, k = tok[k], k + 1
        options[name] = []
        while k < len(tok) and is_number(tok[k]):
            options[name].append(tok[k])
            k += 1
    mats, dirs = options.pop("-mat", []), options.pop("-dir", None) or options.pop("-dof", [])
    orient, share = options.pop("-orient", []), options.pop("-shearDist", ["0.5", "0.5"])
    if options or not mats or len(dirs) != len(mats) or len(orient) not in (0, 3, 6) or len(share) != 2 or share[0] != share[1]:
        raise Unsupported(line + " (FemoraX: element twoNodeLink tag i j -mat .. -dir .. [-orient ..] [-shearDist s s])")
    i, j = int(tok[3]), int(tok[4])
    # OpenSees' default axes: x along the nodes, y towards global Y unless x lies along it.
    x = [b - a for a, b in zip(nodes[i], nodes[j])]
    y = [0.0, 1.0, 0.0]
    if x[0] == 0.0 and x[2] == 0.0 and x[1] != 0.0:
        y = [-1.0 if x[1] > 0.0 else 1.0, 0.0, 0.0]
    if orient:
        y = [float(t) for t in orient[-3:]]
    if len(orient) == 6:
        x = [float(t) for t in orient[:3]]
    if not any(x):
        raise Unsupported(line + ": -orient must give the local x axis of a link between nodes at one place")
    size = math.sqrt(sum(a * a for a in x))
    return (int(tok[2]), [i, j], (tuple(int(d) for d in dirs), tuple(int(t) for t in mats), tuple(a / size for a in x), tuple(y),
                                  float(share[0])))


def convert(tcl: Path, separate_recorders: bool = False) -> dict:
    lines, fiber_sections = take_fiber_sections(logical_lines(tcl.read_text(encoding="utf-8")))
    composite_sections = {}
    uniaxial: dict[int, dict] = {}
    var: dict[str, str] = {}
    materials: dict[int, dict] = {}
    nodes: dict[int, tuple[float, float, float]] = {}
    node_ndf: dict[int, int] = {}
    sections: dict[int, dict] = {}
    transfs: dict[int, dict] = {}
    # (tag, [i, j], (nip, sec, transf, mass, cmass, kind, maxIters, tol)); kind: "dispBeamColumn" or
    # "forceBeamColumn" (maxIters and tol: the force beam's -iter, None for the defaults)
    beams: list[tuple[int, list[int], tuple]] = []
    trusses: list[tuple[int, list[int], tuple]] = []
    pmls: list[tuple[int, list[int], tuple]] = []
    shells: list[tuple[int, list[int], tuple]] = []  # tag, nodes, (type, section, -local or ())
    shell_sections: dict[int, tuple] = {}
    layered_sections: dict[int, tuple] = {}
    initial: dict[int, tuple[int, str, float]] = {}  # InitStressMaterial, InitStrainMaterial: its material, "stress" or "strain", the value
    cables: list[tuple] = []  # corot_truss
    links: list[tuple] = []   # two_node_link
    contacts: list[tuple[int, list[int], tuple, tuple]] = []  # tag, nodes, (Kn, Kt, mu, intType), normal
    masses: list[tuple[int, int, float]] = []       # (node, dof 1-based, value)
    elements: list[tuple[int, list[int], int, tuple[float, float, float]]] = []
    ties: list[tuple[int, int, list[int]]] = []
    rigid_links: list[tuple[int, int, int]] = []        # (master, slave, 1 beam / 2 bar)
    diaphragms: list[tuple[int, int, list[int]]] = []   # (perp, master, slaves)
    embedded: list[tuple[int, list[int], int]] = []     # (node, four corners, rot)
    fixes: list[tuple[int, float, list[int], float]] = []  # (axis, coordinate, dofs, tol)
    node_fixes: list[tuple[int, list[int]]] = []           # fix node flags...
    regions: list[tuple[list[int], list[float]]] = []
    uniform_defs: dict[int, dict] = {}
    uniform_regions: list[tuple[list[int], int]] = []
    drm = None
    pile_faces: dict[str, dict] = {}   # Femora's EmbeddedBeamSolidInterface by name (schema 1.12)
    series = []   # Path time series (tag, times, values, factor): one per UniformExcitation pattern
    pattern = []  # UniformExcitation patterns (tag, dof, series)
    simple_series: dict[int, tuple[str, float]] = {}     # tag -> (Constant | Linear, factor), schema 1.8
    plain_patterns: dict[int, dict] = {}                 # tag -> series, factor, rows (schema 1.8)
    global_rayleigh: list[list[float]] = []              # `rayleigh aM bK bK0 bKc`: every element
    node_only_regions: dict[int, list[int]] = {}          # index in regions -> the nodes of `region -nodeOnly`
    recorder = None
    vtk_recorders: list[dict] = []        # with separate_recorders: each VTKHDF recorder on its own
    region_elements: dict[int, list[int]] = {}  # every region's elements, by tag
    process: list[tuple[str, dict, dict]] = []
    # Staged construction in OpenSees' form (schema 1.16): an element created after the first analysis stage is
    # activated where it appears, `remove element tag` deactivates; (kind, tag, position in process).
    staged: list[tuple[str, int, int]] = []
    node_recorders: dict[str, tuple] = {}
    skip_depth = 0
    i = 0
    while i < len(lines):
        s = lines[i].split(";")[0].strip()
        # Femora's one-line guards, `if {($pid == 0)} { command }`: the command itself.
        g1 = re.match(r"if \{\(?\$pid == \d+\)?\} \{ (.*) \}$", s)
        if g1:
            s = g1.group(1).strip()
        tok = s.split()
        # Femora's helper procedures (getFemoraMax): skipped whole.
        if s.startswith("proc getFemoraMax"):
            skip_depth = 1
            i += 1
            while skip_depth:
                skip_depth += lines[i].count("{") - lines[i].count("}")
                i += 1
            continue
        if "Starting analysis :" in s:
            a, i = parse_analysis(lines, i)
            process.append(("analysis", a, {}))
            continue
        if not tok:
            i += 1
            continue
        head = tok[0]
        if (head == "element" and len(tok) > 2 and any(k == "analysis" for k, _a, _d in process)
                and tok[1] in ("stdBrick", *TETRAHEDRA, *SHELLS, "dispBeamColumn", "nonlinearBeamColumn", "forceBeamColumn", "trussSection",
                               "PML", "corotTruss", "twoNodeLink")):
            staged.append(("activate", int(tok[2]), len(process)))
        if head == "remove" and len(tok) == 3 and tok[1] == "element":
            staged.append(("deactivate", int(tok[2]), len(process)))
            i += 1
            continue
        if head == "set" and len(tok) == 3 and not tok[2].startswith("["):
            var[tok[1]] = tok[2]
        elif head == "nDMaterial":
            if tok[1] == "PressureDependMultiYield" and len(tok) == 3 + len(PDMY_ORDER):
                materials[int(tok[2])] = dict(zip(PDMY_ORDER, (float(x) for x in tok[3:])))
            elif tok[1] == "PressureIndependMultiYield" and len(tok) == 3 + len(PIMY_ORDER):
                materials[int(tok[2])] = {"type": "PressureIndependMultiYield",
                                          **dict(zip(PIMY_ORDER, (float(x) for x in tok[3:])))}
            elif tok[1] in NEW_MATERIALS:
                materials[int(tok[2])] = parse_new_material(tok[1], tok[3:], s)
            elif tok[1] == "ASDConcrete3D" and len(tok) > 5:
                materials[int(tok[2])] = plastic_damage_concrete(tok, s)
            elif tok[1] == "PlateRebar" and len(tok) == 5:
                materials[int(tok[2])] = {"type": "SmearedRebar", "uniaxial": int(tok[3]), "angle": float(tok[4])}
            elif tok[1] == "J2PlateFibre" and len(tok) in (8, 9, 10):
                if len(tok) == 10 and abs(float(tok[9])) != abs(float(tok[5])):
                    raise Unsupported(s + " (FemoraX: one yield stress in tension and compression)")
                materials[int(tok[2])] = {"type": "PlasticSteel", "E": float(tok[3]), "nu": float(tok[4]), "fy": abs(float(tok[5])),
                                          "Hiso": float(tok[6]), "Hkin": float(tok[7]), "rho": float(tok[8]) if len(tok) > 8 else 0.0}
            elif tok[1] == "ElasticIsotropic" and len(tok) == 6:
                materials[int(tok[2])] = {"type": "ElasticIsotropic", "E": float(tok[3]), "nu": float(tok[4]),
                                          "rho": float(tok[5])}
            else:
                raise Unsupported(s)
        elif head == "node":
            if tok[5:] not in (["-ndf", "3"], ["-ndf", "6"], ["-ndf", "9"]):
                raise Unsupported(s)
            x = (float(tok[2]), float(tok[3]), float(tok[4]))
            if nodes.setdefault(int(tok[1]), x) != x:
                raise Unsupported(f"node {tok[1]} appears with different coordinates")
            node_ndf[int(tok[1])] = int(tok[6])
        elif head == "uniaxialMaterial" and tok[1] in ("InitStressMaterial", "InitStress", "InitStrainMaterial", "InitStrain") and len(tok) == 5:
            initial[int(tok[2])] = (int(tok[3]), "stress" if "Stress" in tok[1] else "strain", float(tok[4]))
        elif head == "uniaxialMaterial":
            uniaxial[int(tok[2])] = uniaxial_material(tok)
        elif head == "section" and tok[1] == "Aggregator":
            # section Aggregator tag mat1 code1 ... -section base (schema 1.6)
            if "-section" not in tok or tok.index("-section") != len(tok) - 2 or (len(tok) - 5) % 2 or len(tok) < 7:
                raise Unsupported(s + " (an Aggregator needs `-section base`)")
            pairs = tok[3:-2]
            codes = {"Mz": 1, "P": 2, "Vy": 3, "My": 4, "Vz": 5, "T": 6}
            if any(c not in codes for c in pairs[1::2]):
                raise Unsupported(s)
            composite_sections[int(tok[2])] = {"type": "Aggregator", "section": int(tok[-1]),
                                               "materials": [int(t) for t in pairs[0::2]],
                                               "responses": [codes[c] for c in pairs[1::2]]}
        elif head == "section" and tok[1] == "Parallel":
            # section Parallel tag sec1 sec2 ... (schema 1.6)
            if len(tok) < 5:
                raise Unsupported(s)
            composite_sections[int(tok[2])] = {"type": "Parallel", "sections": [int(t) for t in tok[3:]]}
        elif head == "section" and tok[1] == "ElasticMembranePlateSection":
            if len(tok) not in (7, 8):
                raise Unsupported(s)
            shell_sections[int(tok[2])] = tuple(float(x) for x in tok[3:])
        elif head == "section" and tok[1] == "LayeredShell":
            # section LayeredShell tag n mat1 h1 ... (schema 1.25)
            if len(tok) < 6 or len(tok) != 4 + 2 * int(tok[3]):
                raise Unsupported(s)
            layered_sections[int(tok[2])] = ([int(t) for t in tok[4::2]], [float(t) for t in tok[5::2]])
        elif head == "section":
            if tok[1] != "Elastic" or len(tok) != 9:
                raise Unsupported(s)
            sections[int(tok[2])] = dict(zip(["E", "A", "Iz", "Iy", "G", "J"], (float(x) for x in tok[3:9])))
        elif head == "geomTransf":
            if tok[1] not in ("Linear", "PDelta", "Corotational") or len(tok) not in (6, 13) or \
                    (len(tok) == 13 and tok[6] != "-jntOffset"):
                raise Unsupported(s)
            t = {"type": tok[1], "vecxz": [float(x) for x in tok[3:6]]}
            if len(tok) == 13:
                t["joint_offset_i"] = [float(x) for x in tok[7:10]]
                t["joint_offset_j"] = [float(x) for x in tok[10:13]]
            transfs[int(tok[2])] = t
        elif head == "element" and tok[1] == "dispBeamColumn":
            if len(tok) < 8:
                raise Unsupported(s)
            rest = tok[8:]
            mass, cmass = None, False
            while rest:
                if rest[0] == "-mass" and len(rest) >= 2:
                    mass, rest = float(rest[1]), rest[2:]
                elif rest[0] == "-cMass":
                    cmass, rest = True, rest[1:]
                else:
                    raise Unsupported(s)
            beams.append((int(tok[2]), [int(tok[3]), int(tok[4])],
                          (int(tok[5]), int(tok[6]), int(tok[7]), mass, cmass, "dispBeamColumn", None, None)))
        elif head == "element" and tok[1] in ("nonlinearBeamColumn", "forceBeamColumn"):
            if len(tok) < 8:
                raise Unsupported(s)
            rest = tok[8:]
            mass, iters, tol = None, None, None
            while rest:
                if rest[0] == "-mass" and len(rest) >= 2:
                    mass, rest = float(rest[1]), rest[2:]
                elif rest[0] == "-iter" and len(rest) >= 3:
                    iters, tol, rest = int(rest[1]), float(rest[2]), rest[3:]
                else:
                    raise Unsupported(s)
            beams.append((int(tok[2]), [int(tok[3]), int(tok[4])],
                          (int(tok[5]), int(tok[6]), int(tok[7]), mass, False, "forceBeamColumn", iters, tol)))
        elif head == "element" and tok[1] == "PML":
            # element PML tag n1..n8 matTag thick Box|General p1..p6 [-Newmark g b e k]
            #   [-alphabeta a0 b0 | -m m -R R [-Cp Cp]]  (schema 1.20; OpenSees' PML3DVISCOUS).
            # Femora quotes the mesh type and -Newmark ("Box", "-Newmark"): Tcl drops the quotes.
            tok = [t.strip('"') for t in tok]
            if len(tok) < 20 or tok[13] not in ("Box", "General"):
                raise Unsupported(s + " (FemoraX: the Box or General mesh type)")
            opts = {}
            k = 20
            while k < len(tok):
                if tok[k] == "-Newmark" and k + 4 < len(tok):
                    opts["newmark"] = tuple(float(x) for x in tok[k + 1:k + 5])
                    k += 5
                elif tok[k] == "-alphabeta" and k + 2 < len(tok):
                    opts["alpha0"], opts["beta0"] = float(tok[k + 1]), float(tok[k + 2])
                    k += 3
                elif tok[k] in ("-m", "-R", "-Cp") and k + 1 < len(tok):
                    opts[tok[k][1:]] = float(tok[k + 1])
                    k += 2
                else:
                    raise Unsupported(s)
            pmls.append((int(tok[2]), [int(x) for x in tok[3:11]],
                         (int(tok[11]), float(tok[12]), tok[13], tuple(float(x) for x in tok[14:20]),
                          tuple(sorted(opts.items())))))
        elif head == "element" and tok[1] in SHELLS:
            nn, kind = SHELLS[tok[1]]
            rest = tok[4 + nn:]
            if len(tok) < 4 + nn or (rest and (rest[0] != "-local" or len(rest) != 4)):
                raise Unsupported(s + " (FemoraX: -local is the only option)")
            shells.append((int(tok[2]), [int(x) for x in tok[3:3 + nn]],
                           (kind, int(tok[3 + nn]), tuple(float(x) for x in rest[1:]))))
        elif head == "element" and tok[1] == "corotTruss":
            cables.append(corot_truss(tok, uniaxial, initial, s))
        elif head == "element" and tok[1] == "twoNodeLink":
            links.append(two_node_link(tok, nodes, s))
        elif head == "element" and tok[1] == "trussSection":
            # element trussSection tag i j secTag [-rho rho] [-cMass flag] [-doRayleigh flag] (schema 1.7)
            if len(tok) < 6:
                raise Unsupported(s)
            rest = tok[6:]
            rho, cmass, do_rayleigh = 0.0, 0, 0
            while rest:
                if rest[0] == "-rho" and len(rest) >= 2:
                    rho, rest = float(rest[1]), rest[2:]
                elif rest[0] == "-cMass" and len(rest) >= 2:
                    cmass, rest = int(rest[1]), rest[2:]
                elif rest[0] == "-doRayleigh" and len(rest) >= 2:
                    do_rayleigh, rest = int(rest[1]), rest[2:]
                else:
                    raise Unsupported(s)
            trusses.append((int(tok[2]), [int(tok[3]), int(tok[4])], (int(tok[5]), rho, cmass, do_rayleigh)))
        elif head == "element" and tok[1] == "ASDEmbeddedNodeElement":
            rest = tok[3:]
            nodes_ = []
            while rest and not rest[0].startswith("-"):
                nodes_.append(int(rest[0]))
                rest = rest[1:]
            rot = 0
            while rest:
                if rest[0] == "-rot":
                    rot, rest = 1, rest[1:]
                elif rest[0] in ("-K", "-KP") and len(rest) >= 2:
                    print(f"warning: {s}: {rest[0]} {rest[1]} ignored (FemoraX ties the node exactly; "
                          "docs/deviations.md)", file=sys.stderr)
                    rest = rest[2:]
                else:
                    raise Unsupported(s)
            if len(nodes_) != 5:
                raise Unsupported(s + " (FemoraX: a node and four corners)")
            embedded.append((nodes_[0], nodes_[1:], rot))
        elif head == "element" and tok[1] == "EmbeddedNodeContact":
            # element EmbeddedNodeContact tag C R1 R2 R3 R4 Kn Kt mu [-orient x y z] [-intType 0|1] (schema 1.21)
            if len(tok) < 11:
                raise Unsupported(s + " (FemoraX: the 3D form, a node and four corners)")
            rest = tok[11:]
            normal, int_type = (1.0, 0.0, 0.0), 0
            while rest:
                if rest[0] == "-orient" and len(rest) >= 4:
                    normal, rest = tuple(float(x) for x in rest[1:4]), rest[4:]
                elif rest[0] in ("-intType", "-int_type") and len(rest) >= 2:
                    int_type, rest = int(rest[1]), rest[2:]
                else:
                    raise Unsupported(s)
            contacts.append((int(tok[2]), [int(x) for x in tok[3:8]],
                             (float(tok[8]), float(tok[9]), float(tok[10]), int_type), normal))
        elif head == "rigidLink":
            if tok[1] not in ("beam", "bar") or len(tok) != 4:
                raise Unsupported(s)
            rigid_links.append((int(tok[2]), int(tok[3]), 1 if tok[1] == "beam" else 2))
        elif head == "rigidDiaphragm":
            if len(tok) < 4:
                raise Unsupported(s)
            diaphragms.append((int(tok[1]), int(tok[2]), [int(x) for x in tok[3:]]))
        elif head == "mass":
            for d, v in enumerate(tok[2:], start=1):
                if float(v) != 0.0:
                    masses.append((int(tok[1]), d, float(v)))
        elif head == "element" and tok[1] in TETRAHEDRA:
            nn = TETRAHEDRA[tok[1]]
            if len(tok) not in (4 + nn, 7 + nn):  # -doInitDisp has no counterpart
                raise Unsupported(s)
            conn = [int(x) for x in tok[3:3 + nn]]
            if tok[1] == "TenNodeTetrahedronStd":
                conn[8], conn[9] = conn[9], conn[8]
            bf = tuple(float(x) for x in tok[4 + nn:]) or (0.0, 0.0, 0.0)
            elements.append((int(tok[2]), conn, int(tok[3 + nn]), bf + (0.0,)))
        elif head == "element":
            # `-lumped` (Femora's brick option `lumped=True`): the group's mass type.
            # The body force is optional (OpenSees: 0 0 0).
            lumped = tok[-1] == "-lumped"
            core = tok[:-1] if lumped else tok
            if tok[1] != "stdBrick" or len(core) not in (12, 15):
                raise Unsupported(s)
            bf = tuple(float(x) for x in core[12:15]) if len(core) == 15 else (0.0, 0.0, 0.0)
            elements.append((int(tok[2]), [int(x) for x in tok[3:11]], int(tok[11]), bf + (1.0 if lumped else 0.0,)))
        elif head == "equalDOF":
            ties.append((int(tok[1]), int(tok[2]), [int(x) for x in tok[3:]]))
        elif head == "fix":
            node_fixes.append((int(tok[1]), [int(x) for x in tok[2:]]))
        elif head in ("fixX", "fixY", "fixZ"):
            z = float(var[tok[1][1:]]) if tok[1].startswith("$") else float(tok[1])
            t = tok.index("-tol")
            fixes.append(("XYZ".index(head[-1]), z, [int(x) for x in tok[2:t]], float(tok[t + 1])))
        elif head == "damping":
            if tok[1] != "Uniform" or len(tok) < 6:
                raise Unsupported(s)
            o = dict(zip(tok[6::2], tok[7::2]))
            if set(o) - {"-activateTime", "-deactivateTime", "-fact", "-volume", "-shear"}:
                raise Unsupported(s)
            d = dict(ratio=float(tok[3]), freq1=float(tok[4]), freq2=float(tok[5]))
            if "-activateTime" in o:
                d["activate_time"] = float(o["-activateTime"])
            if "-deactivateTime" in o:
                d["deactivate_time"] = float(o["-deactivateTime"])
            if "-fact" in o:
                d["factor_series"] = int(o["-fact"])
            if "-volume" in o:
                d["ratio_volume"] = float(o["-volume"])
            if "-shear" in o:
                d["ratio_shear"] = float(o["-shear"])
            if uniform_defs.setdefault(int(tok[2]), d) != d:
                raise Unsupported(f"damping {tok[2]} appears with different values")
        elif head == "eval" and "region" in s and "-damp " in s:
            m = re.search(r"region (\d+) -ele ([\d ]+) -damp (\d+)\"", s)
            if not m:
                raise Unsupported(s)
            region_elements[int(m.group(1))] = [int(x) for x in m.group(2).split()]
            uniform_regions.append(([int(x) for x in m.group(2).split()], int(m.group(3))))
        elif head == "eval" and "region" in s and "-rayleigh" not in s:
            # A region of elements without damping (Femora's recorder regions): kept for the recorders.
            m = re.search(r"region (\d+) -ele ([\d ]+)\"", s)
            if not m:
                raise Unsupported(s)
            region_elements[int(m.group(1))] = [int(x) for x in m.group(2).split()]
        elif head == "eval" and "region" in s:
            m = re.search(r"region (\d+) -ele ([\d ]+) -rayleigh ([^\"]+)\"", s)
            if not m:
                raise Unsupported(s)
            region_elements[int(m.group(1))] = [int(x) for x in m.group(2).split()]
            regions.append(([int(x) for x in m.group(2).split()], [float(x) for x in m.group(3).split()]))
        elif head == "region" and "-nodeOnly" in tok and "-rayleigh" in tok:
            # region tag -nodeOnly nodes... -rayleigh aM bK bK0 bKc: nodal masses damped on nodes that no element of
            # a region touches (Femora's diaphragm masters): a Rayleigh region with nodes only (schema 1.9).
            k_nodes, k_ray = tok.index("-nodeOnly"), tok.index("-rayleigh")
            node_only_regions[len(regions)] = [int(x) for x in tok[k_nodes + 1:k_ray]]
            regions.append(([], [float(x) for x in tok[k_ray + 1:k_ray + 5]]))
        elif head == "rayleigh" and len(tok) == 5:
            # The global command: every element (and, through them, every nodal mass) from here on.
            # FemoraX's regions hold for the whole run; static stages have no velocity, so a
            # gravity stage before the command is unaffected.
            global_rayleigh.append([float(x) for x in tok[1:5]])
        elif head == "loadConst":
            a = {}
            if len(tok) == 3 and tok[1] == "-time":
                a["time"] = w.f64(float(tok[2]))
            elif len(tok) != 1:
                raise Unsupported(s)
            process.append(("load_const", a, {}))
        elif head == "timeSeries" and tok[1] in ("Constant", "Linear"):
            o = dict(zip(tok[3::2], tok[4::2]))
            if set(o) - {"-factor"}:
                raise Unsupported(s)
            simple_series[int(tok[2])] = (tok[1], float(o.get("-factor", 1.0)))
        elif head == "timeSeries" and tok[1] == "Path" and "-values" in tok:
            # timeSeries Path tag -values {v ...} -time {t ...} | -dt dt [-factor f]
            lists = dict(re.findall(r"-(values|time) \{([^}]*)\}", s))
            rest = re.sub(r"-(values|time) \{[^}]*\}", "", s).split()[3:]
            o = dict(zip(rest[0::2], rest[1::2]))
            if set(o) - {"-factor", "-dt"} or "values" not in lists or ("time" in lists) == ("-dt" in o):
                raise Unsupported(s[:200])
            vals = np.array([float(x) for x in lists["values"].split()])
            times = (np.array([float(x) for x in lists["time"].split()]) if "time" in lists
                     else float(o["-dt"]) * np.arange(len(vals)))
            series.append((int(tok[2]), times, vals, float(o.get("-factor", 1.0))))
        elif head == "pattern" and tok[1] == "Plain":
            # pattern Plain tag tsTag [-fact f] { load node v1 v2 ... } (schema 1.8)
            if tok[-1] != "{" or len(tok) not in (5, 7) or (len(tok) == 7 and tok[4] != "-fact"):
                raise Unsupported(s)
            rows = []
            ele_loads = []
            i += 1
            while lines[i].split(";")[0].strip() != "}":
                ls = lines[i].split(";")[0].strip()
                g2 = re.match(r"if \{\(?\$pid == \d+\)?\} \{ (.*) \}$", ls)
                lt = (g2.group(1) if g2 else ls).split()
                if lt and lt[0] == "eleLoad":
                    # eleLoad -ele tags... -type -beamUniform Wy Wz [Wx] | -beamPoint Py Pz xL [Px]
                    # (schema 1.11; OpenSees' 3D forms)
                    if lt[1] != "-ele" or "-type" not in lt:
                        raise Unsupported("in pattern Plain: " + ls)
                    t = lt.index("-type")
                    els, kind, v = [int(x) for x in lt[2:t]], lt[t + 1], [float(x) for x in lt[t + 2:]]
                    if kind == "-beamUniform" and 2 <= len(v) <= 3:  # OpenSees in 3D: Wy Wz [Wx]
                        v += [0.0] * (3 - len(v))
                        ele_loads.append({"type": "beamUniform", "elements": els, "Wy": v[0], "Wz": v[1], "Wx": v[2]})
                    elif kind == "-beamPoint" and 3 <= len(v) <= 4:
                        v += [0.0] * (4 - len(v))
                        ele_loads.append({"type": "beamPoint", "elements": els, "Py": v[0], "Pz": v[1], "xL": v[2],
                                          "Px": v[3]})
                    else:
                        raise Unsupported("in pattern Plain: " + ls)
                    i += 1
                    continue
                if not lt or lt[0] != "load":
                    raise Unsupported("in pattern Plain: " + ls)
                rows += [(int(lt[1]), d, float(v)) for d, v in enumerate(lt[2:], start=1) if float(v) != 0.0]
                i += 1
            plain_patterns[int(tok[2])] = {"series": int(tok[3]), "factor": float(tok[5]) if len(tok) == 7 else 1.0,
                                           "rows": rows, "element_loads": ele_loads}
            process.append(("pattern", {"tag": w.i32(int(tok[2]))}, {}))
        elif head == "timeSeries":
            if tok[1] != "Path":
                raise Unsupported(s)
            o = dict(zip(tok[3::2], tok[4::2]))
            base = tcl.parent
            vals = np.loadtxt(base / o["-filePath"]).ravel()
            times = np.loadtxt(base / o["-fileTime"]).ravel()
            series.append((int(tok[2]), times, vals, float(o.get("-factor", 1.0))))
        elif head == "pattern" and tok[1] == "H5DRM":
            m = re.match(r'pattern H5DRM (\d+) "([^"]+)" (.*)$', s)
            v = [float(x) for x in m.group(3).split()] if m else []
            if len(v) != 16 or drm is not None:
                raise Unsupported(s)
            drm = dict(tag=int(m.group(1)), file=m.group(2), factor=v[0], crd_scale=v[1], distance_tolerance=v[2],
                       do_coordinate_transformation=int(v[3]), transform=v[4:13], origin=v[13:16])
            process.append(("pattern", {"tag": w.i32(drm["tag"])}, {}))
            print(f"warning: pattern H5DRM {drm['tag']}: FemoraX (schema 1.0) reads the DRM file "
                  f"{drm['file']} as it is, its stations and motions in one frame; OpenSees negates the "
                  "z motion it reads, so a file made for OpenSees needs its z motion negated first",
                  file=sys.stderr)
        elif head == "pattern":
            if tok[1] != "UniformExcitation" or tok[4] != "-accel":
                raise Unsupported(s)
            pattern.append((int(tok[2]), int(tok[3]), int(tok[5])))
            process.append(("pattern", {"tag": w.i32(pattern[-1][0])}, {}))
        elif "[generateInterfacePoints" in s:
            # Femora's EmbeddedBeamSolidInterface: `set maxEleTag [generateInterfacePoints -beamEle t ...
            # -solidEle t ... -radius r ...]`, one call per beam path and partition, named by the
            # `set EmbeddedBeamSolid_<name>_beam<i>_part<j>_startTag` line after it. FemoraX's own
            # pile-soil interface (schema 1.12, the measured spring) in place of OpenSees' penalty points.
            body = s[s.index("[generateInterfacePoints") + 1:].rstrip("]").split()
            beams_, solids_, radius_ = [], [], None
            n_peri_, n_long_ = 8, 10  # OpenSees' and Femora's defaults
            k = 1
            while k < len(body):
                if body[k] in ("-beamEle", "-solidEle"):
                    # one tag after each flag (Femora) or a list after one flag (OpenSees takes both)
                    dest = beams_ if body[k] == "-beamEle" else solids_
                    k += 1
                    while k < len(body) and not body[k].startswith("-"):
                        dest.append(int(body[k])); k += 1
                elif body[k] in ("-beamEleRange", "-solidEleRange"):
                    dest = beams_ if body[k] == "-beamEleRange" else solids_
                    dest += list(range(int(body[k + 1]), int(body[k + 2]) + 1)); k += 3
                elif body[k] == "-radius":
                    radius_ = float(body[k + 1]); k += 2
                elif body[k] == "-nP":
                    n_peri_ = int(body[k + 1]); k += 2
                elif body[k] == "-nL":
                    n_long_ = int(body[k + 1]); k += 2
                elif body[k] == "-shape" and body[k + 1] != "circle":
                    raise Unsupported(s + " (FemoraX's interface: circular piles only)")
                elif body[k] in ("-gPenalty", "-lagrange"):
                    k += 1
                else:
                    k += 2
            if radius_ is None or not beams_:
                raise Unsupported(s)
            name = "piles"
            for la in lines[i + 1:i + 3]:
                mm = re.match(r"set EmbeddedBeamSolid_(.+)_beam\d+_part\d+_startTag", la.strip())
                if mm:
                    name = mm.group(1)
                    break
            face = pile_faces.setdefault(name, {"radius": radius_, "elements": [], "bricks": [],
                                                "n_peri": n_peri_, "n_long": n_long_})
            if face["radius"] != radius_:
                raise Unsupported(f"interface {name}: two radii")
            if (face["n_peri"], face["n_long"]) != (n_peri_, n_long_):
                raise Unsupported(f"interface {name}: two point counts (-nP, -nL)")
            face["elements"] += [b for b in beams_ if b not in face["elements"]]
            face["bricks"] += [b for b in solids_ if b not in face["bricks"]]
        elif head == "recorder" and tok[1] == "Element":
            # the embedded beam interface's recorders and Femora's beam_force recorders (XML element
            # files): not converted; member forces come with the VTKHDF recorder's force3D / localForce3D
            print("warning: not converted: " + s[:90] + "...")
        elif head == "recorder" and tok[1] == "Node":
            o = {"-precision": tok[tok.index("-precision") + 1], "-file": tok[tok.index("-file") + 1]}
            n0, d0 = tok.index("-node"), tok.index("-dof")
            name = f"node{len(node_recorders)}"
            node_recorders[name] = (o["-file"].replace("opensees", "femorax"), int(o["-precision"]), "-time" in tok,
                                    [int(x) for x in tok[n0 + 1:d0]], [int(x) for x in tok[d0 + 1:-1]], tok[-1])
            process.append(("recorder", {"name": name}, {}))
        elif head == "recorder":
            if tok[1] != "vtkhdf":
                raise Unsupported(s)
            if separate_recorders:
                # Each VTKHDF recorder on its own (schema 0.1's element list for -region): its file named after
                # Femora's without the partition's $pid, in results/.
                region = None
                if "-region" in tok:
                    k = tok.index("-region")
                    region = int(tok[k + 1])
                    tok = tok[:k] + tok[k + 2:]
                if region is not None and region not in region_elements:
                    raise Unsupported(s + "  (its region is not defined before it)")
                dT = float(tok[4]) if tok[3] == "-dT" else None
                resp = " ".join(tok[5:] if tok[3] == "-dT" else tok[3:])
                base = Path(tok[2].replace("$pid", "")).name
                name = f"vtkhdf{len(vtk_recorders)}"
                vtk_recorders.append(dict(name=name, file=f"results/{base}", dT=dT, responses=resp,
                                          elements=region_elements[region] if region is not None else None))
                process.append(("recorder", {"name": name}, {}))
                i += 1  # the loop advances at its end, which this branch skips
                continue
            if "-region" in tok:
                # Femora's building recorders name a region of every element: the whole mesh here
                # (the file then also holds the nodes no element touches, the floor-mass nodes).
                k = tok.index("-region")
                tok = tok[:k] + tok[k + 2:]
            first = recorder is None
            if tok[3] == "-dT":
                new = (tok[2], float(tok[4]), " ".join(tok[5:]))
            else:  # no interval: every committed step (Femora's static recorders)
                new = (tok[2], None, " ".join(tok[3:]))
            if first:
                recorder = new
                process.append(("recorder", {"name": "vtkhdf"}, {}))
            else:
                # Several VTKHDF recorders (Femora's borehole, foundation and building files): one
                # whole-mesh file here with every response any of them asks for, at the first's
                # interval, started where the first one starts.
                if new[1] != recorder[1]:
                    raise Unsupported(s + "  (a second VTKHDF recorder with another interval)")
                merged = recorder[2].split() + [r for r in new[2].split() if r not in recorder[2].split()]
                recorder = (recorder[0], recorder[1], " ".join(merged))
                print("tcl_to_femorax: a further VTKHDF recorder is merged into one whole-mesh file "
                      f"(responses: {recorder[2]})", file=sys.stderr)
        elif head == "updateMaterialStage":
            mat, stage = int(tok[2]), int(tok[4])
            if process and process[-1][0] == "update_material_stage" and process[-1][1]["stage"] == stage:
                process[-1][2]["materials"].append(mat)
            else:
                process.append(("update_material_stage", {"stage": stage}, {"materials": [mat]}))
        elif head == "setTime":
            process.append(("set_time", {"time": w.f64(float(tok[1]))}, {}))
        elif s in ("remove recorders", "record"):
            pass  # the end of a recording: FemoraX's recorders close with the run
        elif head in ("wipe", "model", "if", "}", "exit", "wipeAnalysis", "puts", "flush", "barrier") or head.startswith("set"):
            pass
        else:
            raise Unsupported(s)
        i += 1
    # The staged steps where they appeared: consecutive commands of one kind become one step.
    for pos in sorted({p for _k, _t, p in staged}, reverse=True):
        here = [(k, t) for k, t, p in staged if p == pos]
        steps, kind, tags = [], None, []
        for k, t in here:
            if k != kind and tags:
                steps.append((kind, {}, {"elements": w.i32(tags)}))
                tags = []
            kind = k
            tags.append(t)
        steps.append((kind, {}, {"elements": w.i32(tags)}))
        process[pos:pos] = steps
    return dict(materials=materials, nodes=[(t, *x) for t, x in nodes.items()], node_ndf=node_ndf, sections=sections, fiber_sections=fiber_sections, composite_sections=composite_sections, uniaxial=uniaxial,
                transfs=transfs, beams=beams, trusses=trusses, pmls=pmls, shells=shells, shell_sections=shell_sections, layered_sections=layered_sections, cables=cables, links=links, contacts=contacts, masses=masses, elements=elements, ties=ties,
                rigid_links=rigid_links, diaphragms=diaphragms, embedded=embedded,
                fixes=fixes, node_fixes=node_fixes, regions=regions, node_only_regions=node_only_regions, global_rayleigh=global_rayleigh, simple_series=simple_series, plain_patterns=plain_patterns, uniform_defs=uniform_defs, uniform_regions=uniform_regions, series=series, pattern=pattern, drm=drm, recorder=recorder, vtk_recorders=vtk_recorders,
                node_recorders=node_recorders, process=process, pile_faces=pile_faces)


def rigid_pile_ties(m: dict) -> None:
    """--pile-interface rigid: every node of an interface's beams embedded (with its rotations) in the
    interface brick that holds it (natural coordinates by Newton); a node in no brick stays free."""
    import numpy as np
    xyz = {t: np.array(x) for (t, *x) in m["nodes"]}
    conn = {e: c for (e, c, _mat, _b) in m["elements"]}
    beam_nodes = {e: c for (e, c, _k) in m["beams"]}
    sgn = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], float)
    def locate(p, bricks):
        for b in bricks:
            X = np.array([xyz[n] for n in conn[b]])
            if np.any(p < X.min(0) - 1e-9) or np.any(p > X.max(0) + 1e-9):
                continue
            xi = np.zeros(3)
            for _ in range(30):
                N = 0.125 * np.prod(1 + sgn * xi, axis=1)
                dN = np.stack([0.125 * sgn[:, k] * np.prod(np.delete(1 + sgn * xi, k, axis=1), axis=1) for k in range(3)], 1)
                r = N @ X - p
                if np.linalg.norm(r) < 1e-12:
                    break
                xi -= np.linalg.solve(X.T @ dN, r)
            if np.all(np.abs(xi) <= 1 + 1e-9):
                return b
        return None
    seen = set()
    for (axis, c, dofs, tol) in m["fixes"]:  # nodes on a fixed plane stay as they are (fixed, not embedded)
        for t, x in xyz.items():
            if abs(x[axis] - c) <= tol and any(dofs):
                seen.add(t)
    for (t, flags) in m["node_fixes"]:
        if any(flags):
            seen.add(t)
    m.setdefault("embedded_host", [])
    for face in m["pile_faces"].values():
        for e in face["elements"]:
            for n in beam_nodes[e]:
                if n in seen:
                    continue
                seen.add(n)
                b = locate(xyz[n], face["bricks"])
                if b is not None:
                    m["embedded_host"].append((n, b, 1))
    m["pile_faces"] = {}
    print(f"note: --pile-interface rigid: {len(m['embedded_host'])} pile nodes embedded in their bricks")


def mp_constraints(m: dict) -> dict:
    """Schema 1.2's rigid links, rigid diaphragms and embedded nodes (those present)."""
    g = {}
    if m["rigid_links"]:
        g["rigid_link"] = w.node(data={"master": w.i32([x[0] for x in m["rigid_links"]]),
                                       "slave": w.i32([x[1] for x in m["rigid_links"]]),
                                       "type": w.i32([x[2] for x in m["rigid_links"]])})
    if m["diaphragms"]:
        g["rigid_diaphragm"] = w.node(groups={f"{k:06d}": w.node(attrs={"perp": w.i32(p), "master": w.i32(mm)},
                                                                 data={"slaves": w.i32(sl)})
                                              for k, (p, mm, sl) in enumerate(m["diaphragms"])})
    if m.get("embedded_host"):
        if m["embedded"]:
            raise Unsupported("embedded nodes in tetrahedra and in bricks together")
        g["embedded_node"] = w.node(data={"node": w.i32([x[0] for x in m["embedded_host"]]),
                                          "host": w.i32([x[1] for x in m["embedded_host"]]),
                                          "rot": w.i32([x[2] for x in m["embedded_host"]])})
    elif m["embedded"]:
        g["embedded_node"] = w.node(data={"node": w.i32([x[0] for x in m["embedded"]]),
                                          "host": w.i32([-1] * len(m["embedded"])),
                                          "rot": w.i32([x[2] for x in m["embedded"]]),
                                          "corners": w.i32([x[1] for x in m["embedded"]])})
    return g


def uniform_group(m: dict) -> dict:
    """/damping/uniform (schema 0.7): one child per `region ... -damp` command."""
    if not m["uniform_regions"]:
        return {}
    children = {}
    trusses = {t[0] for t in m["trusses"]} if m.get("uniform_skip_truss") else set()
    # OpenSees ignores a region's element tags that do not exist (Femora's building region names
    # one more tag than the frame has elements); FemoraX's reader refuses them.
    existing = ({e[0] for e in m["elements"]} | {b[0] for b in m["beams"]} | {t[0] for t in m["trusses"]} |
                {p[0] for p in m.get("pmls", [])} | {q[0] for q in m["shells"]})
    # Cables and links: OpenSees' corotTruss and twoNodeLink have no Uniform damping either.
    lines = {c[0] for c in m["cables"]} | {k[0] for k in m["links"]}
    for k, (els, tag) in enumerate(m["uniform_regions"]):
        els = [e for e in els if e not in lines]
        missing = [e for e in els if e not in existing]
        if missing:
            print(f"tcl_to_femorax: region -damp {tag}: {len(missing)} element tags that do not exist are dropped "
                  f"({missing[:5]})", file=sys.stderr)
        els = [e for e in els if e in existing and e not in trusses]
        d = m["uniform_defs"].get(tag)
        if d is None:
            raise Unsupported(f"region -damp {tag}: no damping Uniform {tag}")
        attrs = {key: (w.i32(v) if key == "factor_series" else w.f64(v)) for key, v in d.items()}
        attrs["femora_tag"] = w.i32(tag)
        if m.get("uniform_fit"):
            attrs["fit"] = m["uniform_fit"]
        children[f"{k:06d}"] = w.node(attrs=attrs, data={"elements": w.i32(els)})
    return {"uniform": w.node(groups=children)}


def write_model(m: dict, path: Path, femorax_vtkhdf: str = "femorax.vtkhdf", explicit_dt: float | None = None,
                recorder_dt: float | None = None, responses: str | None = None,
                activate_after: str | None = None) -> None:
    nodes = sorted(m["nodes"])
    mats = {}
    for tag, p in sorted(m["materials"].items()):
        if p.get("type") == "ElasticIsotropic":
            mats[str(tag)] = w.node(attrs={"type": "ElasticIsotropic", "E": w.f64(p["E"]), "nu": w.f64(p["nu"]),
                                           "rho": w.f64(p["rho"])})
            continue
        if p.get("type") in ("PlasticDamageConcrete", "SmearedRebar", "PlasticSteel"):
            mats[str(tag)] = w.node(attrs={k: v if k == "type" else w.i32(v) if k == "uniaxial" else w.f64(v)
                                           for k, v in p.items() if not isinstance(v, list)},
                                    data={k: w.f64(v) for k, v in p.items() if isinstance(v, list)})
            continue
        if p.get("type") in NEW_MATERIALS:
            kind = p["type"]
            attrs = {"type": kind}
            for k, v in p.items():
                if k in ("type", "pairs"):
                    continue
                attrs[k] = w.i32(int(v)) if (kind, k) in NEW_MATERIAL_INTS else w.f64(v)
            data = {"pairs": w.f64(p["pairs"])} if "pairs" in p else None
            mats[str(tag)] = w.node(attrs=attrs, data=data) if data else w.node(attrs=attrs)
            continue
        kind = p.get("type", "PressureDependMultiYield")
        attrs = {"type": kind}
        for k in (PIMY_ORDER if kind == "PressureIndependMultiYield" else PDMY_ORDER):
            attrs[k] = w.i32(int(p[k])) if k in ("nd", "noYieldSurf") else w.f64(p[k])
        mats[str(tag)] = w.node(attrs=attrs)
    groups = {}
    keys = sorted({(mat, b, len(c)) for (_e, c, mat, b) in m["elements"]})
    for gi, (mat, b, nn) in enumerate(keys):
        els = [(e, c) for (e, c, mm, bb) in m["elements"] if (mm, bb, len(c)) == (mat, b, nn)]
        groups[f"{gi:06d}"] = w.node(
            attrs={"type": SOLIDS[nn], "material": w.i32(mat), "body_force": w.f64(list(b[:3])),
                   "lumped": w.u8(explicit_dt is not None or b[3] != 0.0)},
            data={"tags": w.i32([e for e, _ in els]), "connectivity": w.i32([c for _, c in els])})
    fix_node, fix_dof = [], []
    fixed = set()
    for (axis, z, dofs, tol) in m["fixes"]:
        for (t, *xyz) in nodes:
            if abs(xyz[axis] - z) <= tol:
                for d, on in enumerate(dofs, start=1):
                    if on and (t, d) not in fixed:  # OpenSees: a second fix of a DOF is ignored
                        fixed.add((t, d))
                        fix_node.append(t)
                        fix_dof.append(d)
    for (t, flags) in m["node_fixes"]:
        for d, on in enumerate(flags, start=1):
            if on and (t, d) not in fixed:
                fixed.add((t, d))
                fix_node.append(t)
                fix_dof.append(d)
    ret, con, dof = [], [], []
    for (r, c, ds) in m["ties"]:
        for d in ds:
            ret.append(r)
            con.append(c)
            dof.append(d)
    # Beams (schema 1.1): one group per (points, section, transformation, mass, cMass); with
    # --explicit their consistent mass becomes lumped, as the bricks'.
    # Trusses (schema 1.7): one group per (section, rho, cMass, doRayleigh, the nodes' DOFs); with
    # --explicit a consistent mass becomes lumped, as the beams'.
    ndf_of = m["node_ndf"]
    tkeys = sorted({k + (ndf_of[c[0]],) for (_e, c, k) in m["trusses"]}, key=str)
    for ti, key in enumerate(tkeys):
        sec, rho, cmass, do_rayleigh, ndf = key
        els = [(e, c) for (e, c, k) in m["trusses"] if k + (ndf_of[c[0]],) == key]
        attrs = {"type": "trussSection", "section": w.i32(sec)}
        if rho != 0.0:
            attrs["rho"] = w.f64(rho)
        if cmass and explicit_dt is None:
            attrs["consistent_mass"] = w.u8(True)
        if do_rayleigh:
            attrs["do_rayleigh"] = w.u8(True)
        groups[f"truss{ti:06d}"] = w.node(attrs=attrs, data={"tags": w.i32([e for e, _ in els]),
                                                            "connectivity": w.i32([c for _, c in els])})
    # Cables (schema 1.26): one group per (EA, rho, compression, the nodes' DOFs), each with its tension.
    for ci, key in enumerate(sorted({c[3] + (ndf_of[c[1][0]],) for c in m["cables"]})):
        els = [c for c in m["cables"] if c[3] + (ndf_of[c[1][0]],) == key]
        groups[f"cable{ci:06d}"] = w.node(
            attrs={"type": "Cable", "EA": w.f64(key[0]), "rho": w.f64(key[1]), "compression": w.u8(key[2])},
            data={"tags": w.i32([c[0] for c in els]), "connectivity": w.i32([c[1] for c in els]), "tension": w.f64([c[2] for c in els])})
    # Links (schema 1.26): one group per (directions, materials, x, yp, position, the nodes' DOFs).
    for li, key in enumerate(sorted({k[2] + (ndf_of[k[1][0]],) for k in m["links"]})):
        els = [k for k in m["links"] if k[2] + (ndf_of[k[1][0]],) == key]
        dirs, laws, x, yp, position, _ndf = key
        groups[f"link{li:06d}"] = w.node(
            attrs={"type": "Link", "x": w.f64(x), "yp": w.f64(yp), "position": w.f64(position)},
            data={"directions": w.i32(dirs), "materials": w.i32(laws), "tags": w.i32([k[0] for k in els]),
                  "connectivity": w.i32([k[1] for k in els])})
    # Shells (schema 1.24): one group per (type, section, -local).
    for si, key in enumerate(sorted({k for (_e, _c, k) in m["shells"]})):
        kind, sec, local = key
        els = [(e, c) for (e, c, k) in m["shells"] if k == key]
        attrs = {"type": kind, "section": w.i32(sec)}
        if local:
            attrs["local_axis"] = w.f64(list(local))
        groups[f"shell{si:06d}"] = w.node(attrs=attrs, data={"tags": w.i32([e for e, _ in els]),
                                                            "connectivity": w.i32([c for _, c in els])})
    # PML (schema 1.20): one group per (material, thickness, mesh type and parameters, options).
    pkeys = sorted({k for (_e, _c, k) in m.get("pmls", [])}, key=str)
    for pi, key in enumerate(pkeys):
        mat, thick, mesh_type, params, opts = key
        els = [(e, c) for (e, c, k) in m["pmls"] if k == key]
        attrs = {"type": "PML", "material": w.i32(mat), "thickness": w.f64(thick), "mesh_type": mesh_type,
                 "mesh_parameters": w.f64(list(params))}
        for name, value in opts:
            attrs[name] = w.f64(list(value)) if name == "newmark" else w.f64(value)
        groups[f"pml{pi:06d}"] = w.node(attrs=attrs, data={"tags": w.i32([e for e, _ in els]),
                                                          "connectivity": w.i32([c for _, c in els])})
    # EmbeddedNodeContact (schema 1.21): one group per (Kn, Kt, mu, intType), each element's normal in orient
    # (normalized by the reader). Contacts join no damping region and no recorder: they have no mass, and FemoraX's
    # VTKHDF recorders leave them out, as OpenSees' recorder.
    ckeys = sorted({k for (_e, _c, k, _n) in m.get("contacts", [])})
    for ci, key in enumerate(ckeys):
        kn, kt, mu, int_type = key
        els = [(e, c, n) for (e, c, k, n) in m["contacts"] if k == key]
        attrs = {"type": "EmbeddedNodeContact", "Kn": w.f64(kn), "Kt": w.f64(kt), "mu": w.f64(mu),
                 "int_type": w.i32(int_type)}
        if m.get("solved_contacts"):  # schema 1.27: without the springs
            attrs["solved"] = w.u8(1)
        groups[f"contact{ci:06d}"] = w.node(attrs=attrs, data={"tags": w.i32([e for e, _c, _n in els]),
                                                              "connectivity": w.i32([c for _e, c, _n in els]),
                                                              "orient": w.f64([list(n) for _e, _c, n in els])})
    bkeys = sorted({k for (_e, _c, k) in m["beams"]}, key=str)
    for bi, key in enumerate(bkeys):
        nip, sec, tr, mpl, cmass, kind, iters, tol = key
        els = [(e, c) for (e, c, k) in m["beams"] if k == key]
        attrs = {"type": kind, "section": w.i32(sec), "transformation": w.i32(tr),
                 "integration_points": w.i32(nip), "consistent_mass": w.u8(cmass and explicit_dt is None)}
        if iters is not None:  # the force beam's element iteration (schema 1.3)
            attrs["max_iterations"] = w.i32(iters)
            attrs["tolerance"] = w.f64(tol)
        if mpl is not None:
            attrs["mass_per_length"] = w.f64(mpl)  # OpenSees' -mass; without it the beams' mass is nodal
        groups[f"beam{bi:06d}"] = w.node(attrs=attrs, data={"tags": w.i32([e for e, _ in els]),
                                                           "connectivity": w.i32([c for _, c in els])})
    sections = {str(t): w.node(attrs={"type": "Elastic", **{k: w.f64(v) for k, v in p.items()}})
                for t, p in sorted(m["sections"].items())}
    for t, p in sorted(m["shell_sections"].items()):
        sections[str(t)] = w.node(attrs={"type": "ElasticMembranePlate",
                                         **{k: w.f64(v) for k, v in zip(("E", "nu", "h", "rho", "Ep_mod"), p)}})
    for t, (layers, thickness) in sorted(m["layered_sections"].items()):
        sections[str(t)] = w.node(attrs={"type": "LayeredShell"}, data={"thickness": w.f64(thickness), "materials": w.i32(layers)})
    for t, p in sorted(m["fiber_sections"].items()):
        sections[str(t)] = w.node(
            attrs={"type": "Fiber", "GJ": w.f64(p["GJ"]), "compute_centroid": w.i32(1 if p["centroid"] else 0)},
            data={"fibers": w.f64([list(f[:3]) for f in p["fibers"]]), "fiber_materials": w.i32([f[3] for f in p["fibers"]])})
    for t, p in sorted(m["composite_sections"].items()):
        if p["type"] == "Aggregator":
            sections[str(t)] = w.node(attrs={"type": "Aggregator", "section": w.i32(p["section"])},
                                      data={"materials": w.i32(p["materials"]), "responses": w.i32(p["responses"])})
        else:
            sections[str(t)] = w.node(attrs={"type": "Parallel"}, data={"sections": w.i32(p["sections"])})
    # An Elastic material without a modulus in compression is a cable's alone (schema 1.26 has it in the Cable group).
    uniaxial = {str(t): w.node(attrs={k: (v if k == "type" else w.f64(v)) for k, v in p.items()})
                for t, p in sorted(m["uniaxial"].items()) if not (m["cables"] and p.get("Eneg") == 0.0)}
    transfs = {str(t): w.node(attrs={k: (v if k == "type" else w.f64(v)) for k, v in p.items()})
               for t, p in sorted(m["transfs"].items())}
    if m["recorder"] is not None:
        _f, rdt, tcl_responses = m["recorder"]
        rdt = recorder_dt if recorder_dt is not None else rdt
        responses = responses if responses is not None else tcl_responses

    def typed(a: dict) -> dict:
        out = {}
        for k, v in a.items():
            if isinstance(v, str):
                out[k] = v
            elif k.startswith("modified_newton") or k == "initialize":
                out[k] = w.u8(bool(v))
            elif isinstance(v, int):
                out[k] = w.i32(v)
            elif isinstance(v, float):
                out[k] = w.f64(v)
            else:
                out[k] = v
        return out

    all_elements = sorted([e[0] for e in m["elements"]] + [b[0] for b in m["beams"]] + [t[0] for t in m["trusses"]] +
                          [p[0] for p in m.get("pmls", [])] + [q[0] for q in m["shells"]] + [c[0] for c in m["cables"] if c[4]])
    region_nodes = dict(m["node_only_regions"])  # region index -> its nodes (-nodeOnly; the global command: every node)
    for ray in m["global_rayleigh"]:
        region_nodes[len(m["regions"])] = sorted(n[0] for n in m["nodes"])
        m["regions"].append((all_elements, ray))
    # OpenSees ignores a region's element tags that do not exist (Femora's ghost-node cells, which own the
    # floor-mass nodes, have tags but no element); FemoraX's reader refuses them.
    existing = set(all_elements)
    # Links, and cables without -doRayleigh, are not damped, only the masses on their nodes.
    undamped = {e[0]: e[1] for e in m["links"] + [c for c in m["cables"] if not c[4]]}
    for k, (els, ray) in enumerate(m["regions"]):
        if any(e in undamped for e in els):
            region_nodes[k] = sorted(set(region_nodes.get(k, [])) | {n for e in els if e in undamped for n in undamped[e]})
            els = [e for e in els if e not in undamped]
            m["regions"][k] = (els, ray)
        missing = [e for e in els if e not in existing]
        if missing:
            print(f"tcl_to_femorax: Rayleigh region {k}: {len(missing)} element tags that do not exist are dropped "
                  f"({missing[:5]})", file=sys.stderr)
            m["regions"][k] = ([e for e in els if e in existing], ray)
    series_groups, patterns = {}, {}
    for stag, times, vals, factor in m["series"]:
        series_groups[str(stag)] = w.node(attrs={"type": "Path", "factor": w.f64(factor)},
                                          data={"time": w.f64(times), "values": w.f64(vals)})
    for stag, (stype, sfactor) in sorted(m["simple_series"].items()):
        series_groups[str(stag)] = w.node(attrs={"type": stype, "factor": w.f64(sfactor)})
    for ptag, pl in sorted(m["plain_patterns"].items()):
        loads = {f"{k:06d}": w.node(attrs={"type": el["type"],
                                           **{a: w.f64(v) for a, v in el.items() if a not in ("type", "elements")}},
                                    data={"elements": w.i32(el["elements"])})
                 for k, el in enumerate(pl.get("element_loads", []))}
        nodal = {"node": w.i32([r[0] for r in pl["rows"]]), "dof": w.i32([r[1] for r in pl["rows"]]),
                 "value": w.f64([r[2] for r in pl["rows"]])}
        patterns[str(ptag)] = w.node(
            attrs={"type": "Plain", "time_series": w.i32(pl["series"]), "factor": w.f64(pl["factor"])},
            data=nodal if (pl["rows"] or not loads) else {},
            groups={"element_loads": w.node(groups=loads)} if loads else {})
    for ptag, pdof, pseries in m["pattern"]:
        patterns[str(ptag)] = w.node(attrs={"type": "UniformExcitation", "dof": w.i32(pdof), "accel": w.i32(pseries)})
    if m["drm"] is not None:
        d = m["drm"]
        patterns[str(d["tag"])] = w.node(
            attrs={"type": "H5DRM", "file": d["file"], "factor": w.f64(d["factor"]), "crd_scale": w.f64(d["crd_scale"]),
                   "distance_tolerance": w.f64(d["distance_tolerance"]),
                   "do_coordinate_transformation": w.i32(d["do_coordinate_transformation"])},
            data={"transform": w.f64(np.reshape(d["transform"], (3, 3)).tolist()), "origin": w.f64(d["origin"])}
            if d["do_coordinate_transformation"] else {})
    # --activate-after STAGE:GROUP,...: the named element groups of this file in a region, inactive until an activate
    # step right after the analysis stage STAGE (schema 1.16, staged construction).
    regions = {}
    process = list(m["process"])
    if activate_after:
        stage, _, names = activate_after.partition(":")
        wanted = [x for x in names.split(",") if x]
        if not stage or not wanted:
            raise Unsupported(f"--activate-after {activate_after!r}: expected STAGE:GROUP[,GROUP...]")
        unknown = [g for g in wanted if g not in groups]
        if unknown:
            raise Unsupported(f"--activate-after: no element group {unknown} (groups: {sorted(groups)})")
        tags = np.concatenate([np.asarray(groups[g]["data"]["tags"]) for g in wanted])
        regions["activated_after_" + stage] = w.node(attrs={"label": "the groups " + ", ".join(wanted)},
                                                     data={"elements": w.i32(tags)})
        at = [i for i, (kind, a, _d) in enumerate(process) if kind == "analysis" and a.get("name") == stage]
        if len(at) != 1:
            raise Unsupported(f"--activate-after: {len(at)} analysis stages named {stage!r}")
        process.insert(at[0] + 1, ("activate", {"region": "activated_after_" + stage}, {}))
    steps = {}
    for i, (kind, a, d) in enumerate(process):
        if kind == "analysis":
            if explicit_dt is not None and a["analysis_type"] == "Transient":
                a = {k: v for k, v in a.items() if k in ("name", "analysis_type", "final_time", "num_steps",
                                                          "constraint_handler", "numberer", "system", "initialize")}
                a.update(integrator="ExplicitDifference", algorithm="Linear", dt=explicit_dt)
            elif a.get("integrator") in ("ExplicitDifference", "CentralDifference"):
                # An explicit stage as the Tcl has it: no convergence test, retries or substeps.
                a = {k: v for k, v in a.items() if k in ("name", "analysis_type", "final_time", "num_steps", "dt",
                                                          "constraint_handler", "numberer", "system", "integrator",
                                                          "algorithm", "initialize")}
            a = typed(a)
        elif kind == "update_material_stage":
            a = {"stage": w.i32(a["stage"])}
            d = {"materials": w.i32(d["materials"])}
        steps[f"{i:06d}"] = w.node(attrs={"kind": kind, **a}, data=d)
    # A recorder region's element tags that do not exist are dropped, as OpenSees ignores them (Femora's building
    # region names five more than the frame has).
    existing_tags = ({e[0] for e in m["elements"]} | {b[0] for b in m["beams"]} | {t[0] for t in m["trusses"]} |
                     {p[0] for p in m.get("pmls", [])} | {q[0] for q in m["shells"]} | {c[0] for c in m["cables"]} |
                     {k[0] for k in m["links"]})
    for r in m.get("vtk_recorders", []):
        if r["elements"]:
            missing = [e for e in r["elements"] if e not in existing_tags]
            if missing:
                print(f"tcl_to_femorax: recorder {r['file']}: {len(missing)} element tags that do not exist are dropped "
                      f"({missing[:5]})", file=sys.stderr)
                r["elements"] = [e for e in r["elements"] if e in existing_tags]
    tree = w.node(attrs=w.root_attrs("femora_nonlinear_layered_soil_column",
                                     "femorax tests/system/femora_example/tcl_to_femorax.py"), groups={
        "nodes": w.node(data={"tags": w.i32([n[0] for n in nodes]), "coords": w.f64([list(n[1:]) for n in nodes]),
                              "ndf": w.i32([m["node_ndf"].get(n[0], 3) for n in nodes])}),
        "materials": w.node(groups={"nd": w.node(groups=mats), **({"uniaxial": w.node(groups=uniaxial)} if uniaxial else {})}),
        **({"sections": w.node(groups=sections)} if sections else {}),
        **({"transformations": w.node(groups=transfs)} if transfs else {}),
        "elements": w.node(groups=groups),
        **({"regions": w.node(groups=regions)} if regions else {}),
        **({"mass": w.node(data={"node": w.i32([x[0] for x in m["masses"]]), "dof": w.i32([x[1] for x in m["masses"]]),
                                 "value": w.f64([x[2] for x in m["masses"]])})} if m["masses"] else {}),
        "constraints": w.node(groups={
            "sp": w.node(groups={"fix": w.node(data={"node": w.i32(fix_node), "dof": w.i32(fix_dof)})}),
            "mp": w.node(groups={"equal_dof": w.node(data={"retained": w.i32(ret), "constrained": w.i32(con),
                                                           "dof": w.i32(dof)}),
                                 **mp_constraints(m)})}),
        "damping": w.node(groups={"rayleigh": w.node(groups={f"{k:06d}": w.node(
            attrs={"alphaM": w.f64(ray[0]), "betaK": w.f64(ray[1]), "betaKinit": w.f64(ray[2]),
                   "betaKcomm": w.f64(ray[3])},
            data={"elements": w.i32(els), **({"nodes": w.i32(region_nodes[k])} if k in region_nodes else {})})
            for k, (els, ray) in enumerate(m["regions"])}), **uniform_group(m)}),
        "time_series": w.node(groups=series_groups),
        "patterns": w.node(groups=patterns),
        "recorders": w.node(groups={**{r["name"]: w.node(attrs={"type": "VTKHDF", "file": r["file"],
                                                               **({"dT": w.f64(recorder_dt if recorder_dt is not None else r["dT"])}
                                                                  if (recorder_dt if recorder_dt is not None else r["dT"]) is not None else {}),
                                                               "responses": r["responses"]},
                                                        data={"elements": w.i32(r["elements"])} if r["elements"] else {})
                                       for r in m.get("vtk_recorders", [])},
                                    **({"vtkhdf": w.node(attrs={"type": "VTKHDF", "file": femorax_vtkhdf,
                                                               **({"dT": w.f64(rdt)} if rdt is not None else {}),
                                                               "responses": responses})}
                                       if m["recorder"] is not None else {}),
                                    **{name: w.node(attrs={"type": "Node", "file": f, "response": resp,
                                                           "time": w.u8(t), "precision": w.i32(prec)},
                                                    data={"nodes": w.i32(nn), "dofs": w.i32(dd)})
                                       for name, (f, prec, t, nn, dd, resp) in m["node_recorders"].items()}}),
        "process": w.node(groups=steps),
        **({"interfaces": w.node(groups={"piles": w.node(groups={
            f"{k:06d}": w.node(attrs={"radius": w.f64(f["radius"]), "name": name,
                                      "n_peri": w.i32(f["n_peri"]), "n_long": w.i32(f["n_long"])},
                               data={"elements": w.i32(f["elements"]), "bricks": w.i32(f["bricks"])})
            for k, (name, f) in enumerate(m["pile_faces"].items())})})} if m["pile_faces"] else {}),
    })
    if m["pile_faces"]:
        print(f"note: {len(m['pile_faces'])} EmbeddedBeamSolidInterface(s) written as FemoraX's pile-soil interface "
              "(schema 1.12: OpenSees' EmbeddedBeamInterfaceP held exactly, without its penalty)")
    w.write(path, tree)


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tcl", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--explicit", type=float, default=None, metavar="DT")
    ap.add_argument("--recorder-dt", type=float, default=None, metavar="DT")
    ap.add_argument("--recorder", default="femorax.vtkhdf", metavar="FILE")
    ap.add_argument("--responses", default=None)
    ap.add_argument("--separate-recorders", action="store_true",
                    help="keep each VTKHDF recorder as its own file (results/<Femora's name>), a -region recorder "
                         "recording that region's elements; default: one whole-model file with every response")
    ap.add_argument("--uniform-fit", default=None, choices=("femorax", "opensees"),
                    help="the fit of every Uniform damping region (FemoraX's default: femorax)")
    ap.add_argument("--solved-contacts", action="store_true",
                    help="solve the EmbeddedNodeContact elements inside each explicit step, without their springs (schema 1.27)")
    ap.add_argument("--uniform-skip-truss", action="store_true",
                    help="leave trussSection elements out of every Uniform damping region, as OpenSees does "
                         "(its TrussSection takes no damping; FemoraX damps braces: docs/deviations.md)")
    ap.add_argument("--pile-interface", default="spring", choices=("spring", "rigid"),
                    help="Femora's EmbeddedBeamSolidInterface as FemoraX's pile-soil interface (spring, the default) "
                         "or as each pile node embedded with its rotations in the brick it stands in (rigid, a study)")
    ap.add_argument("--relaxation", action="store_true",
                    help="solve every Static stage by dynamic relaxation (schema 1.14's solution = \"relaxation\")")
    ap.add_argument("--activate-after", default=None, metavar="STAGE:GROUP,...",
                    help="the named element groups of the output file inactive until right after the analysis stage "
                         "STAGE (schema 1.16's regions and activate step; staged construction)")
    ap.add_argument("--solver-max-iterations", type=int, default=None, metavar="N",
                    help="every analysis step's Krylov iteration limit (schema 0.3's solver_max_iterations)")
    ap.add_argument("--solver-tolerance", type=float, default=None, metavar="TOL",
                    help="every analysis step's relative Krylov tolerance (schema 0.3's solver_tolerance)")
    o = ap.parse_args()
    try:
        model = convert(o.tcl, separate_recorders=o.separate_recorders)
        for name in ("solver_max_iterations", "solver_tolerance"):
            if getattr(o, name):
                for kind, a, _d in model["process"]:
                    if kind == "analysis":
                        a[name] = getattr(o, name)
        if o.relaxation:
            for kind, a, _d in model["process"]:
                if kind == "analysis" and a.get("analysis_type") == "Static":
                    a["solution"] = "relaxation"
        if o.pile_interface == "rigid":
            rigid_pile_ties(model)
        model["uniform_fit"] = o.uniform_fit
        model["uniform_skip_truss"] = o.uniform_skip_truss
        model["solved_contacts"] = o.solved_contacts
        write_model(model, o.out, femorax_vtkhdf=o.recorder, explicit_dt=o.explicit,
                    recorder_dt=o.recorder_dt, responses=o.responses, activate_after=o.activate_after)
    except Unsupported as e:
        print(f"tcl_to_femorax: not in the recognised subset: {e}", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
