#!/usr/bin/env python3
"""Write the model-reader test fixtures and their manifest.

    .venv/bin/python tests/io/make_fixtures.py out_dir

Each case starts from a valid model (schema/v0/make_example.py), applies one change with
h5py, and records what the reader must do with it:

    valid         reads, and passes check_supported
    warning       reads with a warning containing the text
    invalid       ModelError whose message contains the text
    unsupported   UnsupportedComponent whose message contains the text

manifest.tsv: name <TAB> expectation <TAB> text <TAB> file. CTest runs this script as a
fixture before the reader tests (tests/CMakeLists.txt).
"""

from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "schema" / "v0"))
import make_example  # noqa: E402
import writer as w  # noqa: E402


# ---------------------------------------------------------------------------
# Small h5py helpers for the mutations
# ---------------------------------------------------------------------------
def replace(group: h5py.Group, name: str, data) -> None:
    del group[name]
    group.create_dataset(name, data=data)


def first_element_group(f: h5py.File) -> h5py.Group:
    return f["elements"][sorted(f["elements"])[0]]


def explicit_step(f: h5py.File) -> h5py.Group:
    for name in sorted(f["process"]):
        g = f["process"][name]
        if g.attrs["kind"] == "analysis":
            return g
    raise RuntimeError("no analysis step")


def add_time_series_dt(f: h5py.File) -> None:
    g = f["time_series"]["1"]
    g.attrs["dt"] = np.float64(0.005)


# ---------------------------------------------------------------------------
# Cases: (name, base variant, expectation, text, mutation)
# ---------------------------------------------------------------------------
def m_overlap(f):
    r = f["damping"]["rayleigh"]
    g = r.create_group("000001")
    for k, v in (("alphaM", 0.5), ("betaK", 0.001), ("betaKinit", 0.0), ("betaKcomm", 0.0)):
        g.attrs[k] = np.float64(v)
    g.create_dataset("elements", data=np.array([1, 2, 3], dtype=np.int32))


def m_nodal_mass_two_alphas(f):
    """A nodal mass on a node shared by element 1 and another element, in two disjoint Rayleigh
    regions with different alphaM (element 1 alone in the second one)."""
    r0 = f["damping"]["rayleigh"]["000000"]
    els = r0["elements"][...]
    del r0["elements"]
    r0.create_dataset("elements", data=els[els != 1])
    g = f["damping"]["rayleigh"].create_group("000001")
    for k, v in (("alphaM", 0.5), ("betaK", 0.0), ("betaKinit", 0.0), ("betaKcomm", 0.0)):
        g.attrs[k] = np.float64(v)
    g.create_dataset("elements", data=np.array([1], dtype=np.int32))
    eg = first_element_group(f)
    tags = eg["tags"][...]
    conn = eg["connectivity"][...].reshape(len(tags), -1)
    one = set(conn[list(tags).index(1)].tolist())
    shared = sorted(one & set(conn[tags != 1].ravel().tolist()))
    node = int(shared[0])
    f.create_group("mass")
    f["mass"].create_dataset("node", data=np.array([node] * 3, dtype=np.int32))
    f["mass"].create_dataset("dof", data=np.array([1, 2, 3], dtype=np.int32))
    f["mass"].create_dataset("value", data=np.array([2.0, 2.0, 2.0]))


def m_central_mass_only(f):
    step = explicit_step(f)
    step.attrs["integrator"] = "CentralDifference"
    f["damping"]["rayleigh"]["000000"].attrs["betaK"] = np.float64(0.0)


def m_sspbrick(f):
    g = first_element_group(f)
    g.attrs["type"] = "SSPbrick"
    del g.attrs["lumped"]


def m_beam(section=None, transformation=None, beam=None, ndf=6, version=None, section_tag="1",
           drop_section=False):
    """Add a three-node vertical pile of two dispBeamColumn elements (schema 1.1): new nodes
    9001-9003 with `ndf` DOFs, /sections/<section_tag> (Elastic), /transformations/7, and the
    element group "beam"."""
    def m(f):
        nodes = f["nodes"]
        tags = np.concatenate([nodes["tags"][...], np.array([9001, 9002, 9003], dtype=np.int32)])
        coords = np.concatenate([nodes["coords"][...], np.array([[50.0, 0, 0], [50.0, 0, 1], [50.0, 0, 2]])])
        ndfs = np.concatenate([nodes["ndf"][...], np.full(3, ndf, dtype=np.int32)])
        replace(nodes, "tags", tags)
        replace(nodes, "coords", coords)
        replace(nodes, "ndf", ndfs)
        if not drop_section:
            sg = f.require_group("sections").create_group(section_tag)
            sg.attrs["type"] = "Elastic"
            for k, v in {"E": 2.5e7, "A": 0.5, "Iz": 0.02, "Iy": 0.015, "G": 1.0e7, "J": 0.03}.items():
                sg.attrs[k] = np.float64(v)
            for k, v in (section or {}).items():
                sg.attrs[k] = v
        tg = f.require_group("transformations").create_group("7")
        tg.attrs["type"] = "PDelta"
        tg.attrs["vecxz"] = np.array([1.0, 0.0, 0.0])
        for k, v in (transformation or {}).items():
            tg.attrs[k] = v
        g = f["elements"].create_group("beam")
        g.attrs["type"] = "dispBeamColumn"
        g.attrs["section"] = np.int32(1)
        g.attrs["transformation"] = np.int32(7)
        g.attrs["integration_points"] = np.int32(5)
        g.attrs["density"] = np.float64(2.4)
        for k, v in (beam or {}).items():
            if v is None:
                del g.attrs[k]
            else:
                g.attrs[k] = v
        g.create_dataset("tags", data=np.array([9001, 9002], dtype=np.int32))
        g.create_dataset("connectivity", data=np.array([[9001, 9002], [9002, 9003]], dtype=np.int32))
        if version is not None:
            f.attrs["schema_version"] = np.array(version, dtype=np.int32)
    return m


def m_force_beam(points=5, beam=None, version=None):
    """The m_beam model with its element group as a forceBeamColumn (schema 1.3): Lobatto
    `points` (3 to 7 builds), and `beam` attributes (max_iterations, tolerance, ...)."""
    base = m_beam(beam=beam, version=version)

    def m(f):
        base(f)
        g = f["elements"]["beam"]
        g.attrs["type"] = "forceBeamColumn"
        g.attrs["integration_points"] = np.int32(points)

    return m


def m_fiber(force=False, section=None, uniaxial=None, fibers=None, fiber_materials=None, version=None,
            drop=None, extra_uniaxial=None):
    """The m_beam model with a fiber section (schema 1.4): /materials/uniaxial/3 (Concrete02, the
    short form), /4 (Steel01), /5 (Elastic) and /sections/1 of type Fiber with a 3 x 2 concrete
    grid and two bars. `uniaxial`: {tag: {attr: value or None}} changes; `section`: attribute
    changes; `drop`: a dataset of the section to leave out."""
    base = (m_force_beam if force else m_beam)(version=version)

    def m(f):
        base(f)
        ug = f["materials"].create_group("uniaxial")
        sets = {"3": {"type": "Concrete02", "fc": 28000.0, "epsc0": 0.002, "fcu": 5600.0, "epscu": 0.006},
                "4": {"type": "Steel01", "fy": 4.2e5, "E0": 2.0e8, "b": 0.01},
                "5": {"type": "Elastic", "E": 2.0e8}}
        for tag, more in (extra_uniaxial or {}).items():
            sets[tag] = dict(more)
        for tag, change in (uniaxial or {}).items():
            for k, v in change.items():
                if v is None:
                    del sets[tag][k]
                else:
                    sets[tag][k] = v
        for tag, attrs in sets.items():
            g = ug.create_group(tag)
            for k, v in attrs.items():
                g.attrs[k] = v if isinstance(v, str) else np.float64(v)
        del f["sections"]["1"]
        sg = f["sections"].create_group("1")
        sg.attrs["type"] = "Fiber"
        sg.attrs["GJ"] = np.float64(3.0e5)
        for k, v in (section or {}).items():
            if v is None:
                del sg.attrs[k]
            else:
                sg.attrs[k] = v
        fb = [[-0.2 + 0.2 * i, -0.1 + 0.2 * j, 0.04] for i in range(3) for j in range(2)]
        fb += [[-0.25, 0.0, 5e-4], [0.25, 0.0, 5e-4]]
        fm = [3] * 6 + [4, 4]
        if (drop or "") != "fibers":
            sg.create_dataset("fibers", data=np.array(fibers if fibers is not None else fb, dtype=np.float64))
        if (drop or "") != "fiber_materials":
            sg.create_dataset("fiber_materials",
                              data=np.array(fiber_materials if fiber_materials is not None else fm, dtype=np.int32))
        if version is not None:
            f.attrs["schema_version"] = np.array(version, dtype=np.int32)

    return m


def m_composite(kind="Aggregator", version=None, base=1, materials=(5, 4), responses=(3, 5), sections=(1, 3),
                drop=None, elastic_base=False, second=None, use=2, uniaxial=None):
    """The m_fiber force-beam model (schema 1.6) with /sections/3 (Elastic), /sections/2 of type
    `kind` (an Aggregator of `materials` as `responses` on section `base`, or a Parallel of
    `sections`), and the beam group on section `use`. `elastic_base`: section 1 Elastic instead of
    Fiber. `second`: a function adding more sections. `drop`: an item of /sections/2 to leave out."""
    fiber = m_fiber(force=True, version=version, uniaxial=uniaxial)

    def m(f):
        fiber(f)
        for tag in ["3"] + (["1"] if elastic_base else []):
            if tag in f["sections"]:
                del f["sections"][tag]
            eg = f["sections"].create_group(tag)
            eg.attrs["type"] = "Elastic"
            for k, v in {"E": 2.0e8, "A": 0.01, "Iz": 3.0e-4, "Iy": 2.0e-4, "G": 7.7e7, "J": 4.0e-4}.items():
                eg.attrs[k] = np.float64(v)
        sg = f["sections"].create_group("2")
        sg.attrs["type"] = kind
        if kind == "Aggregator":
            if drop != "section":
                sg.attrs["section"] = np.int32(base)
            if drop != "materials":
                sg.create_dataset("materials", data=np.array(materials, dtype=np.int32))
            if drop != "responses":
                sg.create_dataset("responses", data=np.array(responses, dtype=np.int32))
        elif drop != "sections":
            sg.create_dataset("sections", data=np.array(sections, dtype=np.int32))
        if second is not None:
            second(f)
        f["elements"]["beam"].attrs["section"] = np.int32(use)

    return m


def m_parallel_cycle(f):
    """/sections/4: a Parallel of sections 2 and 3, while section 2 is a Parallel of 1 and 4."""
    sg = f["sections"].create_group("4")
    sg.attrs["type"] = "Parallel"
    sg.create_dataset("sections", data=np.array([2, 3], dtype=np.int32))


def m_truss(base=None, version=None, attrs=None, connectivity=((9001, 9003),), section=1, soil_nodes=False):
    """The m_beam model (or `base`) with an element group "brace" of type trussSection (schema
    1.7) on section `section`: one bar between the beam's end nodes. `attrs`: attribute changes
    (None removes one); `soil_nodes`: the bar between the first two soil nodes (3 DOFs) instead."""
    base = base if base is not None else m_beam(version=version)

    def m(f):
        base(f)
        if version is not None:
            f.attrs["schema_version"] = np.array(version, dtype=np.int32)
        g = f["elements"].create_group("brace")
        g.attrs["type"] = "trussSection"
        g.attrs["section"] = np.int32(section)
        for k, v in (attrs or {}).items():
            if v is None:
                del g.attrs[k]
            else:
                g.attrs[k] = v
        conn = np.array(connectivity, dtype=np.int32)
        if soil_nodes:
            t = f["nodes"]["tags"][...]
            conn = np.array([[t[0], t[1]]], dtype=np.int32)
        g.create_dataset("tags", data=np.arange(9100, 9100 + len(conn), dtype=np.int32))
        g.create_dataset("connectivity", data=conn)

    return m


def m_pml(version=None, attrs=None, ndf=9, material=1):
    """An element group "pml" of type PML (schema 1.20): one hexahedron on new nodes 9501-9508 with
    `ndf` DOFs, material `material`, thickness 3, the General mesh type. `attrs`: attribute changes
    (None removes one)."""
    def m(f):
        nodes = f["nodes"]
        new = np.arange(9501, 9509, dtype=np.int32)
        cube = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]],
                        dtype=np.float64) + np.array([60.0, 0.0, -5.0])
        replace(nodes, "tags", np.concatenate([nodes["tags"][...], new]))
        replace(nodes, "coords", np.concatenate([nodes["coords"][...], cube]))
        replace(nodes, "ndf", np.concatenate([nodes["ndf"][...], np.full(8, ndf, dtype=np.int32)]))
        g = f["elements"].create_group("pml")
        g.attrs["type"] = "PML"
        g.attrs["material"] = np.int32(material)
        g.attrs["thickness"] = np.float64(3.0)
        g.attrs["mesh_type"] = "General"
        g.attrs["mesh_parameters"] = np.array([60.0, 0.0, 0.0, 1.0, 0.0, 0.0])
        for k, v in (attrs or {}).items():
            if v is None:
                del g.attrs[k]
            else:
                g.attrs[k] = v
        g.create_dataset("tags", data=np.array([9500], dtype=np.int32))
        g.create_dataset("connectivity", data=new.reshape(1, 8))
        if version is not None:
            f.attrs["schema_version"] = np.array(version, dtype=np.int32)
    return m


def m_tets(nn=4, version=None, attrs=None, order=None, corners=None, columns=None, ndf=3):
    """An element group "tets" (schema 1.23): one FourNodeTetrahedron (`nn` 4) or TenNodeTetrahedron (10) on new nodes
    9201.., material 1. `order`: the connectivity as positions of the right one (another order: an element inside out);
    `corners`: other corner coordinates; `columns`: the connectivity cut to that many nodes; `ndf`: the nodes' DOFs."""
    def m(f):
        x = np.array(corners if corners is not None else [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
        if nn == 10:
            x = np.vstack([x] + [0.5 * (x[a] + x[b]) for a, b in ((0, 1), (1, 2), (2, 0), (0, 3), (2, 3), (1, 3))])
        nodes = f["nodes"]
        new = np.arange(9201, 9201 + nn, dtype=np.int32)
        tags = np.concatenate([nodes["tags"][...], new])
        coords = np.concatenate([nodes["coords"][...], x + np.array([50.0, 0.0, 0.0])])
        ndfs = np.concatenate([nodes["ndf"][...], np.full(nn, ndf, dtype=np.int32)])
        replace(nodes, "tags", tags)
        replace(nodes, "coords", coords)
        replace(nodes, "ndf", ndfs)
        g = f["elements"].create_group("tets")
        g.attrs["type"] = "FourNodeTetrahedron" if nn == 4 else "TenNodeTetrahedron"
        g.attrs["material"] = np.int32(1)
        g.attrs["body_force"] = np.array([0.0, 0.0, -18.0])
        g.attrs["lumped"] = np.uint8(1)
        for k, v in (attrs or {}).items():
            if v is None:
                del g.attrs[k]
            else:
                g.attrs[k] = v
        conn = new[list(order)] if order is not None else new
        g.create_dataset("tags", data=np.array([9201], dtype=np.int32))
        g.create_dataset("connectivity", data=conn[None, :columns])
        if version is not None:
            f.attrs["schema_version"] = np.array(version, dtype=np.int32)

    return m


def m_shells(nn=4, version=None, attrs=None, section=None, order=None, corners=None, ndf=6, responses=None):
    """An element group "shells" (schema 1.24): one FourNodeShell (`nn` 4) or ThreeNodeShell (3) on new nodes 9301.., with the
    section 71 of type ElasticMembranePlate. `attrs`, `section`: attribute changes of the group and the section (None removes
    one); `order`: the connectivity as positions of the right one; `corners`: other node coordinates; `ndf`: the nodes' DOFs;
    `responses`: a VTKHDF recorder's responses."""
    def change(g, changes):
        for k, v in (changes or {}).items():
            if v is None:
                del g.attrs[k]
            else:
                g.attrs[k] = v

    def m(f):
        x = np.array(corners if corners is not None else [[0, 0, 0], [2, 0, 0], [2, 1, 0.5], [0, 1, 0.5]], dtype=float)[:nn]
        nodes = f["nodes"]
        new = np.arange(9301, 9301 + nn, dtype=np.int32)
        replace(nodes, "tags", np.concatenate([nodes["tags"][...], new]))
        replace(nodes, "coords", np.concatenate([nodes["coords"][...], x + np.array([80.0, 0.0, 0.0])]))
        replace(nodes, "ndf", np.concatenate([nodes["ndf"][...], np.full(nn, ndf, dtype=np.int32)]))
        s = f.require_group("sections").create_group("71")
        s.attrs["type"] = "ElasticMembranePlate"
        for k, v in dict(E=3.0e7, nu=0.2, h=0.3, rho=2.5, Ep_mod=0.35).items():
            s.attrs[k] = np.float64(v)
        change(s, section)
        g = f["elements"].create_group("shells")
        g.attrs["type"] = "FourNodeShell" if nn == 4 else "ThreeNodeShell"
        g.attrs["section"] = np.int32(71)
        g.attrs["local_axis"] = np.array([1.0, 1.0, 0.0])
        change(g, attrs)
        g.create_dataset("tags", data=np.array([9301], dtype=np.int32))
        g.create_dataset("connectivity", data=(new[list(order)] if order is not None else new)[None, :])
        if responses is not None:
            m_responses(responses)(f)
        if version is not None:
            f.attrs["schema_version"] = np.array(version, dtype=np.int32)

    return m


def m_two_nodes(kind, version=None, changes=None, coords=None, ndf=(6, 6, 6), law=None, responses=None):
    """An element group "lines" (schema 1.26) of type `kind`, "Cable" or "Link": elements 9401 and 9402 on new nodes 9401, 9402
    and 9403. The links' laws are the uniaxial materials 91 (ElasticPP) and 92 (Elastic). `changes`: attributes and datasets of
    the group to replace (None removes one); `coords`, `ndf`: the nodes'; `law`: another uniaxial group 91; `responses`: a VTKHDF
    recorder's."""
    def m(f):
        x = np.array(coords if coords is not None else [[0, 0, 0], [3, 0, 4], [6, 0, 8]], dtype=float)
        nodes = f["nodes"]
        replace(nodes, "tags", np.concatenate([nodes["tags"][...], np.arange(9401, 9404, dtype=np.int32)]))
        replace(nodes, "coords", np.concatenate([nodes["coords"][...], x + np.array([90.0, 0.0, 0.0])]))
        replace(nodes, "ndf", np.concatenate([nodes["ndf"][...], np.array(ndf, dtype=np.int32)]))
        g = f["elements"].create_group("lines")
        g.attrs["type"] = kind
        g.create_dataset("tags", data=np.array([9401, 9402], dtype=np.int32))
        g.create_dataset("connectivity", data=np.array([[9401, 9402], [9402, 9403]], dtype=np.int32))
        if kind == "Cable":
            g.attrs["EA"], g.attrs["rho"], g.attrs["compression"] = np.float64(2.0e5), np.float64(0.08), np.uint8(1)
            g.create_dataset("tension", data=np.array([500.0, -20.0]))
        else:
            uni = f["materials"].require_group("uniaxial")
            for tag, data in ((91, law or {"type": "ElasticPP", "E": 1.0e4, "epsyP": 1.0e-3}), (92, {"type": "Elastic", "E": 5.0e3})):
                u = uni.create_group(str(tag))
                for k, v in data.items():
                    u.attrs[k] = v if isinstance(v, str) else np.float64(v)
            g.create_dataset("directions", data=np.array([1, 3, 6], dtype=np.int32))
            g.create_dataset("materials", data=np.array([91, 91, 92], dtype=np.int32))
            g.attrs["x"], g.attrs["yp"] = np.array([0.0, 0.0, 2.0]), np.array([1.0, 0.0, 1.0])
            g.attrs["position"] = np.float64(0.25)
        for k, v in (changes or {}).items():
            data = k in g or k in ("tension", "tags", "connectivity", "directions", "materials")
            where = g if data else g.attrs
            if k in where:
                del where[k]
            if v is not None and data:
                g.create_dataset(k, data=v)
            elif v is not None:
                g.attrs[k] = v
        if responses is not None:
            m_responses(responses)(f)
        if version is not None:
            f.attrs["schema_version"] = np.array(version, dtype=np.int32)

    return m


def m_steel(version=None, steel=None, more=None, tag=86):
    """The shells of m_layered with layers of PlasticSteel `tag` (schema 1.26), concrete and bars between them. `steel`: changes of
    the material's attributes (None removes one); `more`: a further change of the file."""
    def add(f):
        s = f["materials"]["nd"].create_group(str(tag))
        s.attrs["type"] = "PlasticSteel"
        for k, v in dict(E=2.0e8, nu=0.3, fy=2.5e5, Hiso=1.0e6, Hkin=2.0e6, rho=7.85).items():
            s.attrs[k] = np.float64(v)
        for k, v in (steel or {}).items():
            del s.attrs[k]
            if v is not None:
                s.attrs[k] = np.float64(v)
        if more is not None:
            more(f)

    return m_layered(version=version, section=dict(materials=np.array([tag, 82, 81, 82, tag], dtype=np.int32)), more=add)


def m_layered(version=None, concrete=None, rebar=None, section=None, more=None):
    """The shells of m_shells with a LayeredShell section 71 (schema 1.25): concrete 81, bars 82 (of Steel01 83) at 90
    degrees, an elastic layer 84. `concrete`, `rebar`, `section`: changes of their attributes and datasets (None removes
    one); `more`: a further change of the file."""
    def change(g, changes):
        for k, v in (changes or {}).items():
            where = g if k in g else g.attrs
            if k in where:
                del where[k]
            if isinstance(v, np.ndarray):
                g.create_dataset(k, data=v)
            elif v is not None:
                g.attrs[k] = v

    def m(f):
        m_shells()(f)
        nd = f["materials"]["nd"]
        c = nd.create_group("81")
        for k, v in dict(E=3.0e7, nu=0.2, rho=2.4, Kc=0.7, cdf=0.1, lch_ref=0.2).items():
            c.attrs[k] = np.float64(v)
        c.attrs["type"] = "PlasticDamageConcrete"
        for k, v in dict(tension_strain=[1.0e-4, 5.0e-4, 3.0e-3], tension_stress=[3.0e3, 900.0, 30.0], tension_damage=[0.0, 0.7, 0.99],
                         compression_strain=[5.0e-4, 2.0e-3, 1.0e-2], compression_stress=[1.5e4, 3.0e4, 6.0e3],
                         compression_damage=[0.0, 0.1, 0.8]).items():
            c.create_dataset(k, data=np.array(v))
        change(c, concrete)
        steel = f["materials"].require_group("uniaxial").create_group("83")
        steel.attrs["type"] = "Steel01"
        for k, v in dict(fy=4.0e5, E0=2.0e8, b=0.01).items():
            steel.attrs[k] = np.float64(v)
        b = nd.create_group("82")
        b.attrs["type"] = "SmearedRebar"
        b.attrs["uniaxial"], b.attrs["angle"], b.attrs["rho"] = np.int32(83), np.float64(90.0), np.float64(7.8)
        change(b, rebar)
        e = nd.create_group("84")
        e.attrs["type"] = "ElasticIsotropic"
        e.attrs["E"], e.attrs["nu"], e.attrs["rho"] = np.float64(3.0e7), np.float64(0.2), np.float64(2.4)
        del f["sections"]["71"]
        s = f["sections"].create_group("71")
        s.attrs["type"] = "LayeredShell"
        s.create_dataset("thickness", data=np.array([0.05, 0.001, 0.1, 0.001, 0.05]))
        s.create_dataset("materials", data=np.array([81, 82, 81, 82, 84], dtype=np.int32))
        change(s, section)
        if more is not None:
            more(f)
        if version is not None:
            f.attrs["schema_version"] = np.array(version, dtype=np.int32)

    return m


def m_contact(version=None, attrs=None, ndf=3, orient=None, flat=False):
    """An element group "contact" of type EmbeddedNodeContact (schema 1.21): the pull request's tetrahedron on new
    nodes 9601-9604 with the embedded node 9605 inside it, `ndf` DOFs at the embedded node, Kn = Kt = 1e4, mu 0.5.
    `attrs`: attribute changes (None removes one); `orient`: the orient dataset; `flat`: a corner on the others'
    plane (a degenerate tetrahedron)."""
    def m(f):
        nodes = f["nodes"]
        new = np.arange(9601, 9606, dtype=np.int32)
        xyz = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0.2, 0.2, 0.2]], dtype=np.float64)
        if flat:
            xyz[3] = [1.0, 1.0, 0.0]
        xyz += np.array([70.0, 0.0, -5.0])
        replace(nodes, "tags", np.concatenate([nodes["tags"][...], new]))
        replace(nodes, "coords", np.concatenate([nodes["coords"][...], xyz]))
        replace(nodes, "ndf", np.concatenate([nodes["ndf"][...], np.array([3, 3, 3, 3, ndf], dtype=np.int32)]))
        g = f["elements"].create_group("contact")
        g.attrs["type"] = "EmbeddedNodeContact"
        g.attrs["Kn"] = np.float64(1.0e4)
        g.attrs["Kt"] = np.float64(1.0e4)
        g.attrs["mu"] = np.float64(0.5)
        for k, v in (attrs or {}).items():
            if v is None:
                del g.attrs[k]
            else:
                g.attrs[k] = v
        g.create_dataset("tags", data=np.array([9600], dtype=np.int32))
        g.create_dataset("connectivity", data=np.array([[9605, 9601, 9602, 9603, 9604]], dtype=np.int32))
        if orient is not None:
            g.create_dataset("orient", data=np.array([orient], dtype=np.float64))
        if version is not None:
            f.attrs["schema_version"] = np.array(version, dtype=np.int32)
    return m


def m_node_contact(version=None, changes=None, ndf=(3, 3, 3), ends=None, process=None):
    """An element group "stops" of type NodeContact (schema 1.27): elements 9701 and 9702 on new nodes 9701, 9702 and 9703 in a
    line along x, 0.02 and 0.03 apart, mu 0.4. `changes`: attributes and datasets of the group to replace (None removes one);
    `ends`: the nodes' x; `process`: a change of the file after it."""
    def m(f):
        x = np.array([[v, 0.0, 0.0] for v in (ends or (0.0, 0.02, 0.05))])
        nodes = f["nodes"]
        replace(nodes, "tags", np.concatenate([nodes["tags"][...], np.arange(9701, 9704, dtype=np.int32)]))
        replace(nodes, "coords", np.concatenate([nodes["coords"][...], x + np.array([120.0, 0.0, 0.0])]))
        replace(nodes, "ndf", np.concatenate([nodes["ndf"][...], np.array(ndf, dtype=np.int32)]))
        g = f["elements"].create_group("stops")
        g.attrs["type"] = "NodeContact"
        g.attrs["mu"] = np.float64(0.4)
        g.create_dataset("tags", data=np.array([9701, 9702], dtype=np.int32))
        g.create_dataset("connectivity", data=np.array([[9701, 9702], [9702, 9703]], dtype=np.int32))
        g.create_dataset("normals", data=np.array([[2.0, 0.0, 0.0], [3.0, 0.0, 4.0]]))
        g.create_dataset("gaps", data=np.array([0.01, 0.0]))
        for k, v in (changes or {}).items():
            where = g if k in ("tags", "connectivity", "normals", "gaps") else g.attrs
            if k in where:
                del where[k]
            if v is not None and where is g:
                g.create_dataset(k, data=v)
            elif v is not None:
                g.attrs[k] = v
        if process is not None:
            process(f)
        if version is not None:
            f.attrs["schema_version"] = np.array(version, dtype=np.int32)

    return m


def only_step(kind, **attrs):
    """The process is one purpose step of `kind` (schema 1.17)."""
    def m(f):
        p = f["process"]
        for k in list(p):
            del p[k]
        s = p.create_group("000001")
        s.attrs["kind"] = kind
        for k, v in attrs.items():
            s.attrs[k] = v

    return m


def m_truss_mixed_ndf(f):
    """A truss from a soil node (3 DOFs) to a beam node (6 DOFs)."""
    m_beam()(f)
    g = f["elements"].create_group("brace")
    g.attrs["type"] = "trussSection"
    g.attrs["section"] = np.int32(1)
    g.create_dataset("tags", data=np.array([9100], dtype=np.int32))
    g.create_dataset("connectivity", data=np.array([[f["nodes"]["tags"][0], 9001]], dtype=np.int32))


def m_plain(version=None, series_type="Constant", series=None, pattern=None, node=None, dof=(3, 1), value=(-10.0, 2.5),
            drop=None, series_tag="7", ts=7, activate=True):
    """Nodal loads (schema 1.8): /time_series/7 (Constant or Linear) and /patterns/9 of type Plain
    loading the first two nodes, activated by a process step put first. `series`, `pattern`:
    attribute changes; `drop`: a dataset of the pattern to leave out."""
    def m(f):
        if version is not None:
            f.attrs["schema_version"] = np.array(version, dtype=np.int32)
        tg = f.require_group("time_series").create_group(series_tag)
        tg.attrs["type"] = series_type
        if series_type == "Path":
            tg.attrs["dt"] = np.float64(0.1)
            tg.create_dataset("values", data=np.array([0.0, 1.0, 0.0]))
        for k, v in (series or {}).items():
            tg.attrs[k] = v
        g = f.require_group("patterns").create_group("9")
        g.attrs["type"] = "Plain"
        g.attrs["time_series"] = np.int32(ts)
        for k, v in (pattern or {}).items():
            if v is None:
                del g.attrs[k]
            else:
                g.attrs[k] = v
        tags = f["nodes"]["tags"][...]
        data = {"node": np.array(node if node is not None else [tags[0], tags[1]], dtype=np.int32),
                "dof": np.array(dof, dtype=np.int32), "value": np.array(value, dtype=np.float64)}
        for k, v in data.items():
            if k != drop:
                g.create_dataset(k, data=v)
        if activate:
            names = sorted(f["process"])
            for name in reversed(names):  # make room at the front
                f["process"].move(name, f"{int(name) + 1:06d}")
            st = f["process"].create_group(f"{int(names[0]):06d}")
            st.attrs["kind"] = "pattern"
            st.attrs["tag"] = np.int32(9)

    return m


def m_element_loads(kind="beamUniform", attrs=None, elements=(9001, 9002), version=None, nodal=False, loads=1,
                    points=1):
    """Element loads (schema 1.11): the beam fixture's pile, /time_series/7 and /patterns/9 of
    type Plain with `loads` element_loads groups of `kind` on `elements` (and nodal loads with
    `nodal`), activated first. `attrs`: attribute changes of the first load (None deletes)."""
    def m(f):
        m_beam()(f)
        m_plain(drop=None if nodal else "all")(f)
        g = f["patterns"]["9"]
        if not nodal:
            for k in ("node", "dof", "value"):
                if k in g:
                    del g[k]
        lg = g.create_group("element_loads")
        for i in range(loads):
            el = lg.create_group(f"{i:06d}")
            el.attrs["type"] = kind
            if kind == "beamPoint":
                base = {"Py": np.float64(3.0), "xL": np.float64(0.25), "Pz": np.float64(-1.0)}
            else:
                base = {"Wy": np.float64(2.0), "Wz": np.float64(0.5), "Wx": np.float64(-0.1)}
            for k, v in base.items():
                el.attrs[k] = v
            if i == 0:
                for k, v in (attrs or {}).items():
                    if v is None:
                        del el.attrs[k]
                    else:
                        el.attrs[k] = v
            el.create_dataset("elements", data=np.array(elements, dtype=np.int32))
        for i in range(1, points):  # more beamPoint loads on the same elements
            el = lg.create_group(f"{loads + i - 1:06d}")
            el.attrs["type"] = "beamPoint"
            el.attrs["Py"] = np.float64(1.0)
            el.attrs["xL"] = np.float64(0.5)
            el.create_dataset("elements", data=np.array(elements, dtype=np.int32))
        if version is not None:
            f.attrs["schema_version"] = np.array(version, dtype=np.int32)

    return m


def m_piles(attrs=None, elements=(9001, 9002), bricks=None, version=None, second=None, other_type=False):
    """A pile-soil interface (schema 1.12): the beam fixture's pile and /interfaces/piles/000000 with
    `elements` (and `bricks`: True takes the first element group's first tag); `second`: the elements of a
    second interface; `attrs`: attribute changes (None deletes); `other_type`: an /interfaces/sheets group."""
    def m(f):
        m_beam()(f)
        piles = f.require_group("interfaces").require_group("piles")
        g = piles.create_group("000000")
        g.attrs["radius"] = np.float64(0.3)
        g.attrs["name"] = "piles"
        for k, v in (attrs or {}).items():
            if v is None:
                del g.attrs[k]
            else:
                g.attrs[k] = v
        g.create_dataset("elements", data=np.array(elements, dtype=np.int32))
        if bricks is True:
            g.create_dataset("bricks", data=np.array([first_element_group(f)["tags"][0]], dtype=np.int32))
        elif bricks is not None:
            g.create_dataset("bricks", data=np.array(bricks, dtype=np.int32))
        if second is not None:
            h = piles.create_group("000001")
            h.attrs["radius"] = np.float64(0.3)
            h.create_dataset("elements", data=np.array(second, dtype=np.int32))
        if other_type:
            f["interfaces"].create_group("sheets")
        if version is not None:
            f.attrs["schema_version"] = np.array(version, dtype=np.int32)
    return m


def m_minimal(f):
    for name in ("constraints", "damping", "time_series", "patterns", "recorders"):
        del f[name]
    for name in list(f["process"]):
        del f["process"][name]


def m_version(major, minor):
    def m(f):
        f.attrs["schema_version"] = np.array([major, minor], dtype=np.int32)
    return m


def m_dup_node(f):
    tags = f["nodes"]["tags"][...]
    tags[1] = tags[0]
    replace(f["nodes"], "tags", tags)


def m_conn_missing(f):
    g = first_element_group(f)
    c = g["connectivity"][...]
    c[0, 0] = 9999
    replace(g, "connectivity", c)


def m_conn_repeat(f):
    g = first_element_group(f)
    c = g["connectivity"][...]
    c[0, 1] = c[0, 0]
    replace(g, "connectivity", c)


def m_dup_element(f):
    names = sorted(f["elements"])
    g2 = f["elements"][names[1]]
    t = g2["tags"][...]
    t[0] = 1
    replace(g2, "tags", t)


def m_ndf_mismatch(f):
    ndf = f["nodes"]["ndf"][...]
    ndf[0] = 6
    replace(f["nodes"], "ndf", ndf)


def m_fix_dof(f):
    d = f["constraints"]["sp"]["fix"]["dof"][...]
    d[0] = 4
    replace(f["constraints"]["sp"]["fix"], "dof", d)


def m_fix_dup(f):
    g = f["constraints"]["sp"]["fix"]
    n, d = g["node"][...], g["dof"][...]
    replace(g, "node", np.append(n, n[0]).astype(np.int32))
    replace(g, "dof", np.append(d, d[0]).astype(np.int32))


def m_eq_self(f):
    g = f["constraints"]["mp"]["equal_dof"]
    c = g["constrained"][...]
    c[0] = g["retained"][0]
    replace(g, "constrained", c)


def m_eq_twice(f):
    g = f["constraints"]["mp"]["equal_dof"]
    r, c, d = g["retained"][...], g["constrained"][...], g["dof"][...]
    other_master = int(r[-1])
    replace(g, "retained", np.append(r, other_master).astype(np.int32))
    replace(g, "constrained", np.append(c, c[0]).astype(np.int32))
    replace(g, "dof", np.append(d, d[0]).astype(np.int32))


def m_rayleigh_missing(f):
    g = f["damping"]["rayleigh"]["000000"]
    e = g["elements"][...]
    e[0] = 999
    replace(g, "elements", e)


def m_rayleigh_nodes(nodes=None, version=None):
    """The first Rayleigh region with a `nodes` dataset (schema 1.9): the first two node tags, or
    `nodes`."""
    def m(f):
        if version is not None:
            f.attrs["schema_version"] = np.array(version, dtype=np.int32)
        t = f["nodes"]["tags"][...]
        f["damping"]["rayleigh"]["000000"].create_dataset(
            "nodes", data=np.array(nodes if nodes is not None else [t[0], t[1]], dtype=np.int32))

    return m


def m_rayleigh_name(f):
    r = f["damping"]["rayleigh"]
    r.move("000000", "first")


def m_ts_decreasing(f):
    g = f["time_series"]["1"]
    t = g["time"][...]
    t[5] = t[3]
    replace(g, "time", t)


def m_ts_length(f):
    g = f["time_series"]["1"]
    replace(g, "values", g["values"][:-1])


def m_pattern_series(f):
    f["patterns"]["2"].attrs["accel"] = np.int32(9)


def m_recorder_node(f):
    g = f["recorders"]["surface_accel"]
    n = g["nodes"][...]
    n[0] = 9999
    replace(g, "nodes", n)


def m_process_pattern(tag):
    def m(f):
        for name in sorted(f["process"]):
            g = f["process"][name]
            if g.attrs["kind"] == "pattern":
                g.attrs["tag"] = np.int32(tag)
                return
    return m


def m_pattern_twice(f):
    names = sorted(f["process"])
    width = len(names[0])
    g = f["process"].create_group(f"{len(names):0{width}d}")
    g.attrs["kind"] = "pattern"
    g.attrs["tag"] = np.int32(2)


def m_both_steps(f):
    explicit_step(f).attrs["num_steps"] = np.int32(10)


def m_gamma_explicit(f):
    explicit_step(f).attrs["gamma"] = np.float64(0.5)


def m_ssp_lumped(f):
    first_element_group(f).attrs["type"] = "SSPbrick"


def m_bool_2(f):
    first_element_group(f).attrs["lumped"] = np.uint8(2)


def m_material_name(f):
    f["materials"]["nd"].move("1", "01")


def m_int64_attr(f):
    f.attrs["ndm"] = np.int64(3)


def m_float32_coords(f):
    replace(f["nodes"], "coords", f["nodes"]["coords"][...].astype(np.float32))


def m_coords_shape(f):
    replace(f["nodes"], "coords", f["nodes"]["coords"][:, :2])


def m_unknown_attr(f):
    f["nodes"].attrs["colour"] = "blue"


def m_unknown_dataset(f):
    first_element_group(f).create_dataset("extra", data=np.zeros(3))


def m_no_nodes(f):
    del f["nodes"]


def m_no_version(f):
    del f.attrs["schema_version"]


def m_explicit_newton(f):
    explicit_step(f).attrs["algorithm"] = "Newton"


def m_set_attr(path, name, value):
    def m(f):
        f[path].attrs[name] = value
    return m


def m_new_root_group(name):
    def m(f):
        f.create_group(name)
    return m


def m_consistent(f):
    del first_element_group(f).attrs["lumped"]


def m_central_betak(f):
    explicit_step(f).attrs["integrator"] = "CentralDifference"


def m_vtkhdf_region(f):
    """An int32 `region` (before 1.18 it named nothing the file defines)."""
    f["recorders"]["site"].attrs["region"] = np.int32(1)
    f.attrs["schema_version"] = np.array([1, 17], dtype=np.int32)


# --- schema 1.18: 64-bit tags; VTKHDF recorders of a region or of nodes ---
BIG = 3_000_000_000  # past int32


def m_tags64(shift=0, version=None):
    """Every node and element tag dataset of the explicit example as int64, the tags moved up by `shift`."""
    def m(f):
        def moved(path):
            replace(f[path].parent, f[path].name.rsplit("/", 1)[1], f[path][...].astype(np.int64) + shift)
        moved("nodes/tags")
        for g in f["elements"].values():
            moved(g.name + "/tags")
            moved(g.name + "/connectivity")
        for name in ("retained", "constrained"):
            moved("constraints/mp/equal_dof/" + name)
        moved("constraints/sp/fix/node")
        for g in f["damping"]["rayleigh"].values():
            moved(g.name + "/elements")
        for g in f["recorders"].values():
            for name in ("nodes", "elements"):
                if name in g:
                    moved(g.name + "/" + name)
        if version is not None:
            f.attrs["schema_version"] = np.array(version, dtype=np.int32)
    return m


def m_element_tags_from(shift):
    """The explicit example's element tags (only) moved up by `shift`, as int64."""
    def m(f):
        for g in f["elements"].values():
            replace(g, "tags", g["tags"][...].astype(np.int64) + shift)
    return m


def m_vtkhdf_select(region=None, elements=None, nodes=None, responses=None, version=None, region_tags=(1, 2)):
    """The site recorder of a /regions entry ("lift": `region_tags`), and / or an element list, or of nodes."""
    def m(f):
        rec = f["recorders"]["site"]
        f.require_group("regions").create_group("lift").create_dataset("elements", data=np.array(region_tags, dtype=np.int32))
        if region is not None:
            rec.attrs["region"] = region
        if elements is not None:
            rec.create_dataset("elements", data=np.array(elements, dtype=np.int32))
        if nodes is not None:
            rec.create_dataset("nodes", data=np.array(nodes, dtype=np.int32))
        if responses is not None:
            rec.attrs["responses"] = responses
        if version is not None:
            f.attrs["schema_version"] = np.array(version, dtype=np.int32)
    return m


def m_diaphragm_master64(version=None):
    def m(f):
        m_constraint("diaphragm")(f)
        g = f["constraints"]["mp"]["rigid_diaphragm"]["000000"]
        g.attrs["master"] = np.int64(9102)
        if version is not None:
            f.attrs["schema_version"] = np.array(version, dtype=np.int32)
    return m


def m_vtkhdf_elements(tags):
    def m(f):
        f["recorders"]["site"].create_dataset("elements", data=np.array(tags, dtype=np.int32))
    return m


def m_vtkhdf_elements_in_0_0(f):
    m_vtkhdf_elements([1, 2])(f)
    f.attrs["schema_version"] = np.array([0, 0], dtype=np.int32)


def m_commands(kind):
    def m(f):
        g = f["constraints"]["mp"]["equal_dof"]
        r, c = g["retained"][...], g["constrained"][...]
        # One command per (retained, constrained) pair, numbered in row order.
        ids, cmd = {}, []
        for a, b in zip(r, c):
            cmd.append(ids.setdefault((int(a), int(b)), len(ids)))
        cmd = np.array(cmd, dtype=np.int32)
        if kind == "mixed_pairs":
            cmd[3] = cmd[0]  # row 3 belongs to another node pair
        g.create_dataset("command", data=cmd)
        if kind == "old_file":
            f.attrs["schema_version"] = np.array([0, 1], dtype=np.int32)
    return m


def m_unknown_mp(f):
    f["constraints"]["mp"].create_group("contact")


def m_constraint(kind, ndf=6, version=None, **kw):
    """Add new nodes 9101-9104 (`ndf` DOFs; 9101 at the centre of brick 1, the others beside the
    column) and one schema 1.2 constraint: kind "link" (rigid_link), "diaphragm"
    (rigid_diaphragm/000000) or "embedded" (embedded_node); kw overrides its datasets / attrs."""
    def m(f):
        nodes = f["nodes"]
        new = np.array([9101, 9102, 9103, 9104], dtype=np.int32)
        xyz = np.array([[0.5, 0.5, -17.35], [5.0, 0.0, 0.0], [6.0, 0.0, 0.0], [5.0, 1.0, 0.0]])
        replace(nodes, "tags", np.concatenate([nodes["tags"][...], new]))
        replace(nodes, "coords", np.concatenate([nodes["coords"][...], xyz]))
        replace(nodes, "ndf", np.concatenate([nodes["ndf"][...], np.full(4, ndf, dtype=np.int32)]))
        mp = f["constraints"]["mp"]
        if kind == "link":
            g = mp.create_group("rigid_link")
            data = {"master": [9102], "slave": [9103], "type": [1]}
            data.update(kw)
            for k, v in data.items():
                if v is not None:
                    g.create_dataset(k, data=np.array(v, dtype=np.int32))
        elif kind == "diaphragm":
            g = mp.create_group("rigid_diaphragm").create_group("000000")
            attrs = {"perp": 3, "master": 9102}
            attrs.update({k: v for k, v in kw.items() if k != "slaves"})
            for k, v in attrs.items():
                g.attrs[k] = np.int32(v)
            g.create_dataset("slaves", data=np.array(kw.get("slaves", [9103, 9104]), dtype=np.int32))
        else:
            g = mp.create_group("embedded_node")
            data = {"node": [9101], "host": [1], "rot": [0]}
            data.update(kw)
            for k, v in data.items():
                if v is not None:
                    g.create_dataset(k, data=np.array(v, dtype=np.int32))
        if version is not None:
            f.attrs["schema_version"] = np.array(version, dtype=np.int32)
    return m


def m_uniaxial(f):
    f["materials"].create_group("plate")


def m_modal(f):
    f["damping"].create_group("modal")


def m_process_kind(kind):
    def m(f):
        names = sorted(f["process"])
        width = len(names[0])
        g = f["process"].create_group(f"{len(names):0{width}d}")
        g.attrs["kind"] = kind
    return m


def m_activation(kind="activate", region="lift", elements=None, region_tags=None, version=None, label=True):
    """Staged construction (schema 1.16): /regions/<region> with the first two tags of the first element group (or
    `region_tags`), and an activate / deactivate step appended to /process naming `region` and / or `elements`
    (None: no attribute or dataset)."""
    def m(f):
        tags = first_element_group(f)["tags"][...]
        rg = f.require_group("regions").create_group("lift")
        rg.create_dataset("elements", data=np.array(region_tags if region_tags is not None else tags[:2],
                                                    dtype=np.int32))
        if label:
            rg.attrs["label"] = "the upper lift"
        names = sorted(f["process"])
        g = f["process"].create_group(f"{len(names):0{len(names[0])}d}")
        g.attrs["kind"] = kind
        if region is not None:
            g.attrs["region"] = region
        if elements is not None:
            g.create_dataset("elements", data=np.array(elements, dtype=np.int32))
        if version is not None:
            f.attrs["schema_version"] = np.array(version, dtype=np.int32)
    return m


def m_purpose(kind="gravity", attrs=None, version=None):
    """A purpose stage (schema 1.17: gravity, static, dynamic) appended to /process with `attrs` (a dict; None: no
    attribute besides `kind`)."""
    def m(f):
        names = sorted(f["process"])
        g = f["process"].create_group(f"{len(names):0{len(names[0])}d}")
        g.attrs["kind"] = kind
        for k, v in (attrs or {}).items():
            g.attrs[k] = v
        if version is not None:
            f.attrs["schema_version"] = np.array(version, dtype=np.int32)
    return m


def gravity_step(f: h5py.File) -> h5py.Group:
    """The first analysis step of the implicit example (the gravity stage)."""
    return explicit_step(f)


def m_static(extra=None, drop=("dt",), version=None):
    """The gravity stage as a Static LoadControl analysis (schema 0.3)."""
    def m(f):
        g = gravity_step(f)
        for k in drop:
            if k in g.attrs:
                del g.attrs[k]
        for k in ("gamma", "beta"):
            if k in g.attrs:
                del g.attrs[k]
        g.attrs["analysis_type"] = "Static"
        g.attrs["integrator"] = "LoadControl"
        g.attrs["load_increment"] = np.float64(0.1)
        g.attrs["num_steps"] = np.int32(10)
        for k, v in (extra or {}).items():
            g.attrs[k] = v
        if version is not None:
            f.attrs["schema_version"] = np.array(version, dtype=np.int32)
    return m


def m_attrs(values, version=None):
    def m(f):
        g = explicit_step(f)
        for k, v in values.items():
            g.attrs[k] = v
        if version is not None:
            f.attrs["schema_version"] = np.array(version, dtype=np.int32)
    return m


# --- schema 0.4: the multi-yield soil materials, material stages, element responses ---
PDMY = {  # Femora's dense_ottawa in its nonlinear layered soil column example (kN, m, s)
    "nd": np.int32(3), "rho": np.float64(2.0285), "refShearModul": np.float64(145000.0),
    "refBulkModul": np.float64(314166.7), "frictionAng": np.float64(40.0),
    "peakShearStra": np.float64(0.1), "refPress": np.float64(80.0), "pressDependCoe": np.float64(0.5),
    "PTAng": np.float64(27.0), "contrac": np.float64(0.03), "dilat1": np.float64(0.8),
    "dilat2": np.float64(5.0), "liquefac1": np.float64(0.0), "liquefac2": np.float64(0.0),
    "liquefac3": np.float64(0.0), "noYieldSurf": np.int32(20), "e": np.float64(0.45),
    "cs1": np.float64(0.9), "cs2": np.float64(0.02), "cs3": np.float64(0.7), "pa": np.float64(101.0),
    "c": np.float64(0.3)}
PIMY = {"nd": np.int32(3), "rho": np.float64(1.8), "refShearModul": np.float64(6.0e4),
        "refBulkModul": np.float64(3.0e5), "cohesi": np.float64(37.0), "peakShearStra": np.float64(0.1),
        "frictionAng": np.float64(0.0), "refPress": np.float64(100.0), "pressDependCoe": np.float64(0.0),
        "noYieldSurf": np.int32(20)}
PAIRS = [[1e-4, 0.95], [3e-4, 0.85], [1e-3, 0.65], [3e-3, 0.4], [1e-2, 0.2]]


# Schema 1.22's materials (kN, m, s): a Drucker-Prager sand (OpenSees' manual), a clay (J2CyclicBoundingSurface),
# a medium-dense sand (PressureDependMultiYield02, OpenSees' manual), a Khosravifar et al. (2018) sand
# (PressureDependMultiYield03) and Toyoura sand (ManzariDafalias, Dafalias and Manzari 2004).
DP = {"k": np.float64(27777.78), "G": np.float64(9259.26), "sigmaY": np.float64(5.0), "rho": np.float64(0.398),
      "rhoBar": np.float64(0.398), "Kinf": np.float64(0.0), "Ko": np.float64(0.0), "delta1": np.float64(0.0),
      "delta2": np.float64(0.0), "H": np.float64(0.0), "theta": np.float64(1.0), "density": np.float64(1.8),
      "atmPressure": np.float64(101.0)}
J2C = {"G": np.float64(4.0e4), "K": np.float64(1.0e5), "Su": np.float64(40.0), "Den": np.float64(1.7),
       "h": np.float64(1.0), "m": np.float64(1.0), "h0": np.float64(0.0), "chi": np.float64(0.0),
       "beta": np.float64(0.5)}
PDMY02 = {"nd": np.int32(3), "rho": np.float64(1.9), "refShearModul": np.float64(9.0e4),
          "refBulkModul": np.float64(2.2e5), "frictionAng": np.float64(32.0), "peakShearStra": np.float64(0.1),
          "refPress": np.float64(101.0), "pressDependCoe": np.float64(0.5), "PTAng": np.float64(26.0),
          "contrac1": np.float64(0.067), "contrac3": np.float64(0.23), "dilat1": np.float64(0.06),
          "dilat3": np.float64(0.27), "noYieldSurf": np.int32(20), "contrac2": np.float64(5.0),
          "dilat2": np.float64(3.0), "liquefac1": np.float64(1.0), "liquefac2": np.float64(0.0),
          "e": np.float64(0.77), "cs1": np.float64(0.9), "cs2": np.float64(0.02), "cs3": np.float64(0.7),
          "pa": np.float64(101.0), "c": np.float64(0.1)}
PDMY03 = {"nd": np.int32(3), "rho": np.float64(1.9), "refShearModul": np.float64(9.0e4),
          "refBulkModul": np.float64(2.2e5), "frictionAng": np.float64(32.0), "peakShearStra": np.float64(0.1),
          "refPress": np.float64(101.0), "pressDependCoe": np.float64(0.5), "PTAng": np.float64(26.0),
          "mType": np.int32(0), "ca": np.float64(0.067), "cb": np.float64(5.0), "cc": np.float64(0.23),
          "cd": np.float64(16.0), "ce": np.float64(2.0), "da": np.float64(0.06), "db": np.float64(3.0),
          "dc": np.float64(-0.3), "noYieldSurf": np.int32(20), "liquefac1": np.float64(1.0),
          "liquefac2": np.float64(0.0), "pa": np.float64(101.0), "c": np.float64(1.73)}
MD = {"G0": np.float64(125.0), "nu": np.float64(0.05), "e_init": np.float64(0.8), "Mc": np.float64(1.25),
      "c": np.float64(0.712), "lambda_c": np.float64(0.019), "e0": np.float64(0.934), "ksi": np.float64(0.7),
      "P_atm": np.float64(100.0), "m": np.float64(0.01), "h0": np.float64(7.05), "Ch": np.float64(0.968),
      "nb": np.float64(1.1), "A0": np.float64(0.704), "nd": np.float64(3.5), "z_max": np.float64(4.0),
      "cz": np.float64(600.0), "Rho": np.float64(1.42), "IntScheme": np.int32(1), "TanType": np.int32(0),
      "JacoType": np.int32(1), "TolF": np.float64(1e-7), "TolR": np.float64(1e-7)}
MATERIAL_ATTRS = {"PressureDependMultiYield": PDMY, "PressureIndependMultiYield": PIMY, "DruckerPrager": DP,
                  "J2CyclicBoundingSurface": J2C, "PressureDependMultiYield02": PDMY02,
                  "PressureDependMultiYield03": PDMY03, "ManzariDafalias": MD}


def m_soil(kind, overrides=None, drop=(), pairs=None, version=None, tag="1"):
    """Replace /materials/nd/<tag> by a group of one of the soil materials (MATERIAL_ATTRS)."""
    def m(f):
        nd = f["materials"]["nd"]
        del nd[tag]
        g = nd.create_group(tag)
        g.attrs["type"] = kind
        for k, v in MATERIAL_ATTRS[kind].items():
            if k not in drop:
                g.attrs[k] = v
        for k, v in (overrides or {}).items():
            g.attrs[k] = v
        if pairs is not None:
            g.create_dataset("pairs", data=np.array(pairs, dtype=np.float64))
        if version is not None:
            f.attrs["schema_version"] = np.array(version, dtype=np.int32)
    return m


def m_stage(materials, stage, version=None, soil=True, kind="PressureDependMultiYield"):
    def m(f):
        if soil:
            m_soil(kind)(f)
        names = sorted(f["process"])
        g = f["process"].create_group(f"{len(names):0{len(names[0])}d}")
        g.attrs["kind"] = "update_material_stage"
        g.attrs["stage"] = np.int32(stage)
        g.create_dataset("materials", data=np.array(materials, dtype=np.int32))
        if version is not None:
            f.attrs["schema_version"] = np.array(version, dtype=np.int32)
    return m


def m_responses(text, version=None):
    def m(f):
        f["recorders"]["site"].attrs["responses"] = text
        if version is not None:
            f.attrs["schema_version"] = np.array(version, dtype=np.int32)
    return m


SOIL_CASES = [
    # Read correctly (test_model_reader checks the values); PressureIndependMultiYield and the
    # element responses are refused by this build until they are available.
    ("pdmy", "explicit", "valid", "", m_soil("PressureDependMultiYield")),
    ("pdmy_defaults", "explicit", "valid", "",
     m_soil("PressureDependMultiYield", drop=("noYieldSurf", "e", "cs1", "cs2", "cs3", "pa", "c"))),
    ("pdmy_pairs", "explicit", "valid", "",
     m_soil("PressureDependMultiYield", {"noYieldSurf": np.int32(-5)}, pairs=PAIRS)),
    ("pdmy_pt_above_friction", "explicit", "warning", "the phase transformation angle is set to the friction angle",
     m_soil("PressureDependMultiYield", {"PTAng": np.float64(45.0)})),
    ("pimy", "explicit", "valid", "", m_soil("PressureIndependMultiYield")),
    ("pimy_pairs", "explicit", "valid", "",
     m_soil("PressureIndependMultiYield", {"noYieldSurf": np.int32(-5)}, pairs=PAIRS)),
    ("pimy_betakinit", "explicit", "unsupported", "betaKinit damping on PressureIndependMultiYield elements",
     lambda f: (m_soil("PressureIndependMultiYield")(f),
                [g.attrs.__setitem__("betaKinit", np.float64(1e-4)) for g in f["damping"]["rayleigh"].values()])),
    ("pimy_modified_newton_initial", "implicit", "unsupported", "ModifiedNewton -initial",
     lambda f: (m_soil("PressureIndependMultiYield")(f),
                m_attrs({"algorithm": "ModifiedNewton", "modified_newton_initial": np.uint8(1)})(f))),
    ("stage_action", "explicit", "valid", "", m_stage([1], 1)),
    ("vtkhdf_stress", "explicit", "valid", "", m_responses("disp stress3D6 strain3D6")),
    # invalid
    ("pdmy_in_0_3_file", "explicit", "invalid", "was added in schema 0.4",
     m_soil("PressureDependMultiYield", version=[0, 3])),
    ("pdmy_missing_attribute", "explicit", "invalid", "attribute 'PTAng'",
     m_soil("PressureDependMultiYield", drop=("PTAng",))),
    ("pdmy_friction_range", "explicit", "invalid", "must be in (0, 90) degrees",
     m_soil("PressureDependMultiYield", {"frictionAng": np.float64(90.0)})),
    ("pdmy_negative_modulus", "explicit", "invalid", "refShearModul' must be positive",
     m_soil("PressureDependMultiYield", {"refShearModul": np.float64(-1.0)})),
    ("pdmy_surfaces_zero", "explicit", "invalid", "must be non-zero and less than 40 in magnitude",
     m_soil("PressureDependMultiYield", {"noYieldSurf": np.int32(0)})),
    ("pdmy_surfaces_40", "explicit", "invalid", "must be non-zero and less than 40 in magnitude",
     m_soil("PressureDependMultiYield", {"noYieldSurf": np.int32(40)})),
    ("pdmy_pairs_missing", "explicit", "invalid", "noYieldSurf < 0 needs the dataset 'pairs'",
     m_soil("PressureDependMultiYield", {"noYieldSurf": np.int32(-5)})),
    ("pdmy_pairs_rows", "explicit", "invalid", "must have 4 rows (|noYieldSurf|), found 5",
     m_soil("PressureDependMultiYield", {"noYieldSurf": np.int32(-4)}, pairs=PAIRS)),
    ("pdmy_pairs_with_positive", "explicit", "invalid", "allowed only with a negative noYieldSurf",
     m_soil("PressureDependMultiYield", pairs=PAIRS)),
    ("pdmy_pairs_ratio", "explicit", "invalid", "every G/Gmax must be in (0, 1]",
     m_soil("PressureDependMultiYield", {"noYieldSurf": np.int32(-5)},
            pairs=[[1e-4, 0.95], [3e-4, 0.85], [1e-3, 1.5], [3e-3, 0.4], [1e-2, 0.2]])),
    ("pdmy_nd_4", "explicit", "invalid", "must be 2 or 3, found 4", m_soil("PressureDependMultiYield", {"nd": np.int32(4)})),
    ("pimy_no_strength", "explicit", "invalid", "must be positive when frictionAng is 0",
     m_soil("PressureIndependMultiYield", {"cohesi": np.float64(0.0)})),
    ("pimy_missing_surfaces", "explicit", "invalid", "missing attribute 'noYieldSurf'",
     m_soil("PressureIndependMultiYield", drop=("noYieldSurf",))),
    ("stage_in_0_3_file", "explicit", "invalid", "was added in schema 0.4",
     m_stage([1], 0, version=[0, 3], soil=False)),
    ("stage_value", "explicit", "invalid", "must be 0 (elastic) or 1 (plastic), found 2", m_stage([1], 2)),
    ("stage_missing_material", "explicit", "invalid", "material 9 does not exist", m_stage([9], 0)),
    ("stage_elastic_material", "explicit", "invalid", "has no material stage", m_stage([2], 0)),
    ("stage_duplicate", "explicit", "invalid", "appears more than once", m_stage([1, 1], 0)),
    ("vtkhdf_stress_in_0_3", "explicit", "invalid", "was added in schema 0.4",
     m_responses("disp stress3D6", version=[0, 3])),
    # unsupported
    ("pdmy_plane_strain", "explicit", "unsupported", "= 2 (plane strain)",
     m_soil("PressureDependMultiYield", {"nd": np.int32(2)})),
    ("vtkhdf_other_response", "explicit", "unsupported", 'VTKHDF response "stress2D3"', m_responses("disp stress2D3")),
    # schema 1.10: the members' end forces
    ("vtkhdf_member_forces", "explicit", "valid", "", m_responses("disp force3D localForce3D")),
    ("vtkhdf_member_forces_in_1_9_file", "explicit", "invalid", "was added in schema 1.10",
     m_responses("disp force3D", version=[1, 9])),
]

# --- schema 0.5: Femora's retry and substep recovery (the attributes exist since 0.0) ---
I32 = np.int32
RECOVERY_CASES = [
    ("recovery", "implicit", "valid", "",
     m_attrs({"max_retries": I32(1), "num_sublevels": I32(2), "num_substeps": I32(2)})),
    ("recovery_static_retries", "implicit", "valid", "", m_static(extra={"max_retries": I32(10)})),
    ("recovery_negative_retries", "implicit", "invalid", "max_retries' must be non-negative",
     m_attrs({"max_retries": I32(-1)})),
    ("recovery_sublevels_alone", "implicit", "invalid", "num_sublevels and num_substeps must be given together",
     m_attrs({"num_sublevels": I32(2)})),
    ("recovery_sublevels_zero", "implicit", "invalid", "num_sublevels' must be at least 1",
     m_attrs({"num_sublevels": I32(0), "num_substeps": I32(2)})),
    ("recovery_substeps_one", "implicit", "invalid", "num_substeps' must be at least 2",
     m_attrs({"num_sublevels": I32(1), "num_substeps": I32(1)})),
    ("recovery_substeps_static", "implicit", "invalid", "apply only to Transient analyses",
     m_static(extra={"num_sublevels": I32(1), "num_substeps": I32(2)})),
]

# --- schema 0.6: the H5DRM pattern (its data file: write_drm_file) ---
def m_h5drm(attrs=None, drop=(), transform=True, version=None, file="drm_fixture.h5drm"):
    """Add /patterns/7 of type H5DRM (and activate it after the UniformExcitation)."""
    def m(f):
        g = f["patterns"].create_group("7")
        a = {"type": "H5DRM", "file": file, "factor": np.float64(1.0), "crd_scale": np.float64(1.0),
             "distance_tolerance": np.float64(1e-3), "do_coordinate_transformation": np.int32(1)}
        a.update(attrs or {})
        for k, v in a.items():
            if k not in drop:
                g.attrs[k] = v
        if transform:
            g.create_dataset("transform", data=np.eye(3))
            g.create_dataset("origin", data=np.zeros(3))
        names = sorted(f["process"])
        width = len(names[0])
        s = f["process"].create_group(f"{len(names):0{width}d}")
        s.attrs["kind"] = "pattern"
        s.attrs["tag"] = np.int32(7)
        if version is not None:
            f.attrs["schema_version"] = np.array(version, dtype=np.int32)
    return m


def write_drm_file(path: Path, box: bool = True) -> None:
    """A minimal file in OpenSees' H5DRM layout: 8 stations at the corners of a unit cube,
    two time samples of zero motion; box=False leaves out the optional drmbox_* (schema 1.0)."""
    xyz = np.array([[x, y, z] for z in (0.0, 1.0) for y in (0.0, 1.0) for x in (0.0, 1.0)])
    with h5py.File(path, "w", libver=("earliest", "v110")) as f:
        d = f.create_group("DRM_Data")
        d.create_dataset("xyz", data=xyz)
        d.create_dataset("internal", data=np.array([1, 1, 1, 1, 0, 0, 0, 0], dtype=np.int32))
        d.create_dataset("data_location", data=np.arange(0, 24, 3, dtype=np.int32))
        d.create_dataset("displacement", data=np.zeros((24, 2)))
        d.create_dataset("acceleration", data=np.zeros((24, 2)))
        md = f.create_group("DRM_Metadata")
        meta = {"dt": 0.01, "tstart": 0.0, "tend": 0.01}
        if box:
            meta.update({"drmbox_xmin": 0.0, "drmbox_xmax": 1.0, "drmbox_ymin": 0.0, "drmbox_ymax": 1.0,
                         "drmbox_zmin": 0.0, "drmbox_zmax": 1.0})
        for k, v in meta.items():
            md.create_dataset(k, data=np.float64(v))
        if box:
            md.create_dataset("drmbox_x0", data=np.zeros(3))


DRM_CASES = [
    ("h5drm", "explicit", "valid", "", m_h5drm()),
    ("h5drm_no_transform", "explicit", "valid", "",
     m_h5drm({"do_coordinate_transformation": np.int32(0)}, transform=False)),
    # valid in the schema; refused: OpenSees stores the factor but never applies it
    ("h5drm_factor", "explicit", "unsupported", "never applies it", m_h5drm({"factor": np.float64(2.0)})),
    ("h5drm_in_0_5_file", "explicit", "invalid", "was added in schema 0.6", m_h5drm(version=[0, 5])),
    # schema 1.0 changed what an H5DRM pattern means: a 0.x file's pattern is refused
    ("h5drm_in_0_7_file", "explicit", "invalid", "schema 1.0 changed what an H5DRM pattern means",
     m_h5drm(version=[0, 7])),
    # schema 1.0: the DRM file's box description is optional
    ("h5drm_file_without_box", "explicit", "valid", "", m_h5drm(file="drm_fixture_no_box.h5drm")),
    ("h5drm_missing_file", "explicit", "invalid", "does not exist", m_h5drm(file="no_such_file.h5drm")),
    ("h5drm_tolerance", "explicit", "invalid", "distance_tolerance' must be positive",
     m_h5drm({"distance_tolerance": np.float64(0.0)})),
    ("h5drm_crd_scale", "explicit", "invalid", "crd_scale' must be finite and non-zero",
     m_h5drm({"crd_scale": np.float64(0.0)})),
    ("h5drm_transform_flag", "explicit", "invalid", "must be 0 or 1",
     m_h5drm({"do_coordinate_transformation": np.int32(2)})),
    ("h5drm_transform_missing", "explicit", "invalid", "transform", m_h5drm(transform=False)),
    ("h5drm_missing_factor", "explicit", "invalid", "attribute 'factor'", m_h5drm(drop=("factor",))),
]

# --- schema 0.7: Uniform damping regions ---
def m_uniform(attrs=None, drop=(), elements=(1, 2, 3), version=None, second=None):
    """Add /damping/uniform/000000 (5 % over 0.1-10 Hz on the given elements); `second`: the
    elements of a second region."""
    def m(f):
        u = f["damping"].create_group("uniform")
        regions = [elements] + ([second] if second is not None else [])
        for k, els in enumerate(regions):
            g = u.create_group(f"{k:06d}")
            a = {"ratio": np.float64(0.05), "freq1": np.float64(0.1), "freq2": np.float64(10.0)}
            if k == 0:
                a.update(attrs or {})
            for name, v in a.items():
                if not (k == 0 and name in drop):
                    g.attrs[name] = v
            g.create_dataset("elements", data=np.array(els, dtype=np.int32))
        if version is not None:
            f.attrs["schema_version"] = np.array(version, dtype=np.int32)
    return m


UNIFORM_CASES = [
    ("uniform", "explicit", "valid", "", m_uniform()),
    ("uniform_all_attributes", "explicit", "valid", "",
     m_uniform({"fit": "opensees", "activate_time": np.float64(1.0), "deactivate_time": np.float64(5.0)})),
    ("uniform_implicit", "implicit", "valid", "", m_uniform()),
    ("uniform_in_0_6_file", "explicit", "invalid", "was added in schema 0.7", m_uniform(version=[0, 6])),
    ("uniform_missing_ratio", "explicit", "invalid", "attribute 'ratio'", m_uniform(drop=("ratio",))),
    ("uniform_ratio", "explicit", "invalid", "'ratio' must be positive", m_uniform({"ratio": np.float64(0.0)})),
    ("uniform_band", "explicit", "invalid", "0 < freq1 < freq2",
     m_uniform({"freq1": np.float64(10.0), "freq2": np.float64(1.0)})),
    ("uniform_times", "explicit", "invalid", "activate_time must be before deactivate_time",
     m_uniform({"activate_time": np.float64(5.0), "deactivate_time": np.float64(1.0)})),
    ("uniform_fit", "explicit", "invalid", "attribute 'fit' must be", m_uniform({"fit": "exact"})),
    # schema 1.13: per-group ratios (Femora's -volume / -shear)
    ("uniform_groups", "explicit", "valid", "",
     m_uniform({"ratio_volume": np.float64(0.006), "ratio_shear": np.float64(0.0296)})),
    ("uniform_group_zero", "explicit", "valid", "", m_uniform({"ratio_volume": np.float64(0.0)})),
    ("uniform_groups_in_1_12_file", "explicit", "invalid", "was added in schema 1.13",
     m_uniform({"ratio_volume": np.float64(0.01)}, version=[1, 12])),
    ("uniform_ratio_volume_negative", "explicit", "invalid", "'ratio_volume' must not be negative",
     m_uniform({"ratio_volume": np.float64(-0.01)})),
    ("uniform_ratio_shear_nan", "explicit", "invalid", "finite", m_uniform({"ratio_shear": np.float64(np.nan)})),
    ("uniform_missing_element", "explicit", "invalid", "element 999 does not exist", m_uniform(elements=(1, 999))),
    ("uniform_duplicate_element", "explicit", "invalid", "element 2 appears more than once",
     m_uniform(elements=(2, 2))),
    ("uniform_missing_series", "explicit", "invalid", "time series 9 does not exist",
     m_uniform({"factor_series": np.int32(9)})),
    ("uniform_overlap", "explicit", "warning", "the later region's damping applies",
     m_uniform(second=(3, 4))),
    # valid in the schema; refused until the factor is implemented
    ("uniform_factor_series", "explicit", "unsupported", "time-series factor",
     m_uniform({"factor_series": np.int32(1)})),
]

S = "/process/{explicit}"  # placeholder resolved below

CASES = [
    # --- valid -----------------------------------------------------------------------
    ("explicit", "explicit", "valid", "", None),
    ("central_difference_mass_damping", "explicit", "valid", "", m_central_mass_only),
    ("sspbrick_group", "explicit", "valid", "", m_sspbrick),
    ("minimal", "explicit", "valid", "", m_minimal),
    ("overlapping_regions", "explicit", "warning", "share 3 element(s)", m_overlap),
    ("nodal_mass_in_two_damping_regions", "explicit", "warning", "lie in Rayleigh regions with different alphaM",
     m_nodal_mass_two_alphas),
    ("schema_0_0", "explicit", "valid", "", m_version(0, 0)),
    ("schema_0_7", "explicit", "valid", "", m_version(0, 7)),
    ("vtkhdf_elements", "explicit", "valid", "", m_vtkhdf_elements([1, 2, 25])),
    ("equal_dof_commands", "explicit", "valid", "", m_commands("valid")),
    # --- invalid ---------------------------------------------------------------------
    ("not_hdf5", None, "invalid", "as an HDF5 file", None),
    ("no_version", "explicit", "invalid", "missing / attribute 'schema_version'", m_no_version),
    ("major_version", "explicit", "invalid", "this reader reads 1.x files", m_version(2, 0)),
    ("newer_minor", "explicit", "invalid", "newer than this reader", m_version(1, 28)),
    # schema 1.9: the nodes of a Rayleigh region
    ("rayleigh_nodes", "explicit", "valid", "", m_rayleigh_nodes()),
    ("rayleigh_nodes_in_1_8_file", "explicit", "invalid", "was added in schema 1.9", m_rayleigh_nodes(version=[1, 8])),
    ("rayleigh_nodes_unknown", "explicit", "invalid", "nodes", m_rayleigh_nodes(nodes=[987654])),
    ("rayleigh_nodes_twice", "explicit", "invalid", "nodes: node", m_rayleigh_nodes(nodes=[1, 1])),
    # schema 1.8: nodal loads (the Plain pattern; Constant and Linear time series)
    ("plain_pattern", "implicit", "valid", "", m_plain()),
    ("plain_pattern_linear", "implicit", "valid", "",
     m_plain(series_type="Linear", series={"factor": np.float64(2.0)}, pattern={"factor": np.float64(0.5)})),
    ("plain_pattern_explicit", "explicit", "valid", "", m_plain()),
    # schema 1.11: element loads on beams
    ("element_loads_uniform", "implicit", "valid", "", m_element_loads()),
    ("element_loads_point", "implicit", "valid", "", m_element_loads(kind="beamPoint")),
    ("element_loads_with_nodal", "implicit", "valid", "", m_element_loads(nodal=True, loads=2)),
    ("element_loads_in_1_10_file", "implicit", "invalid", "was added in schema 1.11",
     m_element_loads(version=[1, 10])),
    ("element_loads_no_wy", "implicit", "invalid", "Wy", m_element_loads(attrs={"Wy": None})),
    ("element_loads_xl_outside", "implicit", "invalid", "must be between 0 and 1",
     m_element_loads(kind="beamPoint", attrs={"xL": np.float64(1.5)})),
    ("element_loads_other_type", "implicit", "unsupported", 'element load type "beamThermal"',
     m_element_loads(kind="beamUniform", attrs={"type": "beamThermal"})),
    ("element_loads_unknown_element", "implicit", "invalid", "does not exist", m_element_loads(elements=(9001, 777777))),
    ("element_loads_twice", "implicit", "invalid", "appears twice", m_element_loads(elements=(9001, 9001))),
    ("element_loads_on_a_brick", "implicit", "unsupported", "dispBeamColumn and forceBeamColumn elements",
     m_element_loads(elements=(1,))),
    ("element_loads_two_points", "implicit", "unsupported", "more than one beamPoint load",
     m_element_loads(kind="beamPoint", points=2)),
    # schema 1.12: pile-soil interfaces
    ("piles_interface", "implicit", "valid", "", m_piles()),
    ("piles_interface_bricks", "implicit", "valid", "", m_piles(bricks=True)),
    ("piles_in_1_11_file", "implicit", "invalid", "was added in schema 1.12", m_piles(version=[1, 11])),
    ("piles_no_radius", "implicit", "invalid", "radius", m_piles(attrs={"radius": None})),
    ("piles_zero_radius", "implicit", "invalid", "must be positive", m_piles(attrs={"radius": np.float64(0.0)})),
    ("piles_unknown_element", "implicit", "invalid", "does not exist", m_piles(elements=(9001, 777777))),
    ("piles_brick_as_pile", "implicit", "invalid", "is not a dispBeamColumn or forceBeamColumn element", m_piles(elements=(1,))),
    ("piles_element_twice", "implicit", "invalid", "appears twice", m_piles(elements=(9001, 9001))),
    ("piles_in_two_interfaces", "implicit", "invalid", "is in /interfaces/piles/000000 too", m_piles(second=(9002,), elements=(9001, 9002))),
    ("piles_beam_as_brick", "implicit", "invalid", "is not a stdBrick or SSPbrick element", m_piles(bricks=(9001,))),
    ("piles_other_interface_type", "implicit", "unsupported", "the interface type piles", m_piles(other_type=True)),
    # schema 1.17: the purpose stages gravity, static and dynamic
    ("gravity_defaults", "implicit", "valid", "", m_purpose()),
    ("gravity_settings", "implicit", "valid", "",
     m_purpose(attrs={"plastic": np.uint8(0), "tolerance": np.float64(1e-6), "label": "gravity"})),
    ("gravity_in_1_16_file", "implicit", "invalid", "was added in schema 1.17", m_purpose(version=[1, 16])),
    ("gravity_tolerance_one", "implicit", "invalid", "'tolerance' must be in (0, 1)",
     m_purpose(attrs={"tolerance": np.float64(1.0)})),
    ("gravity_plastic_2", "implicit", "invalid", "plastic", m_purpose(attrs={"plastic": np.uint8(2)})),
    ("gravity_unknown_attr", "implicit", "invalid", "steps", m_purpose(attrs={"steps": np.int32(3)})),
    ("static_steps", "implicit", "valid", "", m_purpose("static", {"steps": np.int32(4)})),
    ("static_relaxation", "implicit", "valid", "",
     m_purpose("static", {"steps": np.int32(4), "solution": "relaxation"})),
    ("static_without_steps", "implicit", "invalid", "steps", m_purpose("static")),
    ("static_steps_zero", "implicit", "invalid", "'steps' must be positive", m_purpose("static", {"steps": np.int32(0)})),
    ("static_unknown_solution", "implicit", "invalid", 'must be "newton" or "relaxation"',
     m_purpose("static", {"steps": np.int32(4), "solution": "krylov"})),
    # schema 1.19: a static step's tolerance
    ("static_tolerance", "implicit", "valid", "",
     m_purpose("static", {"steps": np.int32(4), "solution": "relaxation", "tolerance": np.float64(2e-5)})),
    ("static_tolerance_in_1_18_file", "implicit", "invalid", "was added in schema 1.19",
     m_purpose("static", {"steps": np.int32(4), "tolerance": np.float64(2e-5)}, version=[1, 18])),
    ("static_tolerance_one", "implicit", "invalid", "'tolerance' must be in (0, 1)",
     m_purpose("static", {"steps": np.int32(4), "tolerance": np.float64(1.0)})),
    ("dynamic_explicit", "explicit", "valid", "", m_purpose("dynamic", {"final_time": np.float64(2.0)})),
    ("dynamic_explicit_safety", "explicit", "valid", "",
     m_purpose("dynamic", {"final_time": np.float64(2.0), "scheme": "explicit", "safety": np.float64(0.5)})),
    ("dynamic_implicit", "implicit", "valid", "",
     m_purpose("dynamic", {"final_time": np.float64(2.0), "scheme": "implicit", "dt": np.float64(0.01)})),
    ("dynamic_without_final_time", "explicit", "invalid", "final_time", m_purpose("dynamic")),
    ("dynamic_final_time_nan", "explicit", "invalid", "must be finite",
     m_purpose("dynamic", {"final_time": np.float64(np.nan)})),
    ("dynamic_unknown_scheme", "explicit", "invalid", 'must be "explicit" or "implicit"',
     m_purpose("dynamic", {"final_time": np.float64(2.0), "scheme": "central"})),
    ("dynamic_implicit_without_dt", "implicit", "invalid", "dt",
     m_purpose("dynamic", {"final_time": np.float64(2.0), "scheme": "implicit"})),
    ("dynamic_implicit_dt_zero", "implicit", "invalid", "'dt' must be positive",
     m_purpose("dynamic", {"final_time": np.float64(2.0), "scheme": "implicit", "dt": np.float64(0.0)})),
    ("dynamic_implicit_safety", "implicit", "invalid", "applies only to the explicit scheme",
     m_purpose("dynamic", {"final_time": np.float64(2.0), "scheme": "implicit", "dt": np.float64(0.01),
                           "safety": np.float64(0.5)})),
    ("dynamic_explicit_dt", "explicit", "invalid", "applies only to the implicit scheme",
     m_purpose("dynamic", {"final_time": np.float64(2.0), "dt": np.float64(0.01)})),
    ("dynamic_safety_above_one", "explicit", "invalid", "'safety' must be in (0, 1]",
     m_purpose("dynamic", {"final_time": np.float64(2.0), "safety": np.float64(1.5)})),
    # an explicit dynamic step on consistent-mass bricks: valid, the run lumps their mass for it
    ("dynamic_explicit_consistent_mass", "implicit", "valid", "",
     m_purpose("dynamic", {"final_time": np.float64(2.0)})),
    # schema 1.18: 64-bit tags
    ("tags_int64", "explicit", "valid", "", m_tags64()),
    ("tags_past_int32", "explicit", "valid", "", m_tags64(shift=BIG)),
    ("tags_int64_in_1_17_file", "explicit", "invalid", "/nodes/tags must be int32, found int64", m_tags64(version=[1, 17])),
    # FemoraX's limit (not the schema's): node and element tags below 2^53
    ("tags_from_2p53", "explicit", "unsupported", "node and element tags below 2^53", m_tags64(shift=2**53)),
    ("element_tags_from_2p53", "explicit", "unsupported", "/tags: element tag 90071992547409", m_element_tags_from(2**53)),
    ("diaphragm_master_int64", "explicit", "valid", "", m_diaphragm_master64()),
    ("diaphragm_master_int64_in_1_17_file", "explicit", "invalid", "'master' must be int32, found int64",
     m_diaphragm_master64(version=[1, 17])),
    # schema 1.18: VTKHDF recorders of a region or of nodes
    ("vtkhdf_of_region", "explicit", "valid", "", m_vtkhdf_select(region="lift")),
    ("vtkhdf_of_region_and_elements", "explicit", "valid", "", m_vtkhdf_select(region="lift", elements=[2, 25])),
    ("vtkhdf_unknown_region", "explicit", "invalid", 'no region "nowhere"', m_vtkhdf_select(region="nowhere")),
    ("vtkhdf_empty_region_name", "explicit", "invalid", "'region' is empty", m_vtkhdf_select(region="")),
    ("vtkhdf_of_nodes", "explicit", "valid", "", m_vtkhdf_select(nodes=[5, 1, 9])),
    ("vtkhdf_nodes_in_1_17_file", "explicit", "invalid", "was added in schema 1.18",
     m_vtkhdf_select(nodes=[5, 1, 9], version=[1, 17])),
    ("vtkhdf_nodes_unknown", "explicit", "invalid", "node 777777 does not exist", m_vtkhdf_select(nodes=[5, 777777])),
    ("vtkhdf_nodes_twice", "explicit", "invalid", "node 5 appears more than once", m_vtkhdf_select(nodes=[5, 1, 5])),
    ("vtkhdf_nodes_empty", "explicit", "invalid", "/recorders/site/nodes is empty", m_vtkhdf_select(nodes=[])),
    ("vtkhdf_nodes_with_elements", "explicit", "invalid", "takes no 'elements' or 'region'",
     m_vtkhdf_select(nodes=[5], elements=[1])),
    ("vtkhdf_nodes_with_region", "explicit", "invalid", "takes no 'elements' or 'region'",
     m_vtkhdf_select(nodes=[5], region="lift")),
    ("vtkhdf_nodes_element_response", "explicit", "invalid", "takes node responses only",
     m_vtkhdf_select(nodes=[5], responses="disp stress3D6")),
    # schema 1.16: regions and the activate / deactivate process steps
    ("activate_region", "explicit", "valid", "", m_activation()),
    ("deactivate_region_and_elements", "explicit", "valid", "", m_activation(kind="deactivate", elements=(1, 2))),
    ("activate_elements_only", "explicit", "valid", "", m_activation(region=None, elements=(1,))),
    ("regions_in_1_15_file", "explicit", "invalid", "was added in schema 1.16", m_activation(version=[1, 15])),
    ("region_unknown_element", "explicit", "invalid", "does not exist", m_activation(region_tags=(1, 777777))),
    ("region_tag_twice", "explicit", "invalid", "appears twice", m_activation(region_tags=(1, 1))),
    ("activate_unknown_region", "explicit", "invalid", 'no region "nowhere"', m_activation(region="nowhere")),
    ("activate_unknown_element", "explicit", "invalid", "does not exist",
     m_activation(region=None, elements=(777777,))),
    ("activate_nothing", "explicit", "invalid", "names no element", m_activation(region=None)),
    ("activate_empty_region", "explicit", "invalid", "names no element", m_activation(region_tags=())),
    # schema 1.15: the interface's point counts
    ("piles_points", "implicit", "valid", "", m_piles(attrs={"n_peri": np.int32(8), "n_long": np.int32(4)})),
    ("piles_points_in_1_14_file", "implicit", "invalid", "was added in schema 1.15",
     m_piles(attrs={"n_peri": np.int32(8)}, version=[1, 14])),
    ("piles_n_peri_two", "implicit", "invalid", "must be at least 3", m_piles(attrs={"n_peri": np.int32(2)})),
    ("piles_n_long_zero", "implicit", "invalid", "must be at least 1", m_piles(attrs={"n_long": np.int32(0)})),
    ("plain_pattern_in_1_7_file", "implicit", "invalid", "was added in schema 1.8", m_plain(version=[1, 7])),
    ("plain_pattern_no_series", "implicit", "invalid", "time_series", m_plain(pattern={"time_series": None})),
    ("plain_pattern_unknown_series", "implicit", "invalid", "time series 8 does not exist", m_plain(ts=8)),
    ("plain_pattern_path_series", "implicit", "valid", "", m_plain(series_type="Path")),
    ("plain_pattern_no_value", "implicit", "invalid", "value", m_plain(drop="value")),
    ("plain_pattern_lengths_differ", "implicit", "invalid", "must have the same length", m_plain(dof=(3,))),
    ("plain_pattern_unknown_node", "implicit", "invalid", "node", m_plain(node=[987654, 987655])),
    ("plain_pattern_dof_4", "implicit", "invalid", "is out of range (1 to 3)", m_plain(dof=(4, 1))),
    ("plain_pattern_value_nan", "implicit", "invalid", "value", m_plain(value=(float("nan"), 1.0))),
    # schema 1.20: the element type PML
    ("pml", "explicit", "valid", "", m_pml()),
    ("pml_box_alphabeta_newmark", "implicit", "valid", "",
     m_pml(attrs={"mesh_type": "Box", "mesh_parameters": np.array([0.0, 0.0, 0.0, 40.0, 20.0, 15.0]),
                  "alpha0": np.float64(12.0), "beta0": np.float64(900.0),
                  "newmark": np.array([0.5, 0.25, 1.0 / 12.0, 1.0 / 48.0])})),
    ("pml_m_R_Cp", "explicit", "valid", "",
     m_pml(attrs={"m": np.float64(3.0), "R": np.float64(1e-6), "Cp": np.float64(350.0)})),
    ("pml_in_1_19_file", "explicit", "invalid", "was added in schema 1.20", m_pml(version=[1, 19])),
    ("pml_node_ndf_3", "explicit", "invalid", "needs 9 DOFs", m_pml(ndf=3)),
    ("pml_thickness_zero", "explicit", "invalid", "thickness", m_pml(attrs={"thickness": np.float64(0.0)})),
    ("pml_mesh_type", "explicit", "invalid", "must be \"General\" or \"Box\"",
     m_pml(attrs={"mesh_type": "Sphere"})),
    ("pml_box_size", "explicit", "invalid", "L, W and H must be > 0",
     m_pml(attrs={"mesh_type": "Box", "mesh_parameters": np.array([0.0, 0.0, 0.0, 40.0, 0.0, 15.0])})),
    ("pml_alpha_without_beta", "explicit", "invalid", "give alpha0 and beta0 together",
     m_pml(attrs={"alpha0": np.float64(12.0)})),
    ("pml_alphabeta_and_m", "explicit", "invalid", "not both",
     m_pml(attrs={"alpha0": np.float64(12.0), "beta0": np.float64(900.0), "m": np.float64(2.0)})),
    ("pml_R_one", "explicit", "invalid", "must be in (0, 1)", m_pml(attrs={"R": np.float64(1.0)})),
    ("pml_no_mesh_parameters", "explicit", "invalid", "mesh_parameters", m_pml(attrs={"mesh_parameters": None})),
    ("pml_central_difference", "explicit", "unsupported", "CentralDifference",
     lambda f: (m_pml()(f), explicit_step(f).attrs.__setitem__("integrator", "CentralDifference"))),
    # schema 1.21: the element type EmbeddedNodeContact
    ("contact", "implicit", "valid", "", m_contact()),
    ("contact_implex_orient", "explicit", "valid", "",
     m_contact(attrs={"int_type": np.int32(1)}, orient=[0.0, 0.0, 2.0])),
    ("contact_in_1_20_file", "implicit", "invalid", "was added in schema 1.21", m_contact(version=[1, 20])),
    ("contact_Kn_zero", "implicit", "invalid", "Kn", m_contact(attrs={"Kn": np.float64(0.0)})),
    ("contact_mu_negative", "implicit", "invalid", "mu", m_contact(attrs={"mu": np.float64(-0.1)})),
    ("contact_int_type", "implicit", "invalid", "int_type", m_contact(attrs={"int_type": np.int32(2)})),
    ("contact_zero_normal", "implicit", "invalid", "zero normal", m_contact(orient=[0.0, 0.0, 0.0])),
    ("contact_degenerate", "implicit", "invalid", "degenerate host tetrahedron", m_contact(flat=True)),
    ("contact_node_ndf_6", "implicit", "unsupported", "3-DOF nodes", m_contact(ndf=6)),
    # schema 1.7: the element type trussSection
    ("truss_section", "explicit", "valid", "", m_truss()),
    ("truss_section_options", "implicit", "valid", "",
     m_truss(attrs={"rho": np.float64(0.03), "consistent_mass": np.uint8(1), "do_rayleigh": np.uint8(1)})),
    ("truss_section_fiber", "explicit", "valid", "", m_truss(base=m_fiber())),
    ("truss_section_soil_nodes", "explicit", "valid", "", m_truss(soil_nodes=True)),
    ("truss_section_in_1_6_file", "explicit", "invalid", "was added in schema 1.7", m_truss(version=[1, 6])),
    ("truss_section_no_section", "explicit", "invalid", "section", m_truss(attrs={"section": None})),
    ("truss_section_unknown_section", "explicit", "invalid", "section 8 does not exist", m_truss(section=8)),
    ("truss_section_rho_negative", "explicit", "invalid", "'rho' must be finite and >= 0",
     m_truss(attrs={"rho": np.float64(-1.0)})),
    ("truss_section_mixed_ndf", "explicit", "invalid", "DOFs at node", m_truss_mixed_ndf),
    ("truss_section_consistent_explicit", "explicit", "valid", "",  # lumped by the explicit stage
     m_truss(attrs={"consistent_mass": np.uint8(1)})),
    ("truss_section_aggregator", "implicit", "unsupported", "an Elastic or a Fiber section is supported",
     m_truss(base=m_composite(), section=2)),
    # schema 1.6: the section types Aggregator and Parallel
    ("aggregator_section", "implicit", "valid", "", m_composite()),
    ("aggregator_section_elastic_base", "implicit", "valid", "", m_composite(elastic_base=True)),
    ("aggregator_section_vz_first", "implicit", "valid", "", m_composite(responses=(5, 3))),
    ("aggregator_section_in_1_5_file", "implicit", "invalid", "was added in schema 1.6", m_composite(version=[1, 5])),
    ("aggregator_section_no_base", "implicit", "invalid", "section", m_composite(drop="section")),
    ("aggregator_section_unknown_base", "implicit", "invalid", "which /sections does not have", m_composite(base=9)),
    ("aggregator_section_no_materials", "implicit", "invalid", "materials", m_composite(drop="materials")),
    ("aggregator_section_no_responses", "implicit", "invalid", "responses", m_composite(drop="responses")),
    ("aggregator_section_lengths_differ", "implicit", "invalid", "one entry per entry of 'materials'",
     m_composite(responses=(3,))),
    ("aggregator_section_unknown_material", "implicit", "invalid", "which /materials/uniaxial does not have",
     m_composite(materials=(5, 9))),
    ("aggregator_section_response_7", "implicit", "invalid", "a response is 1 (Mz)", m_composite(responses=(3, 7))),
    ("aggregator_section_response_twice", "implicit", "invalid", "twice", m_composite(responses=(3, 3))),
    ("aggregator_section_response_in_base", "implicit", "invalid", "already has", m_composite(responses=(3, 6))),
    ("aggregator_section_vy_only", "implicit", "unsupported", "must be Vy and Vz, both",
     m_composite(materials=(5,), responses=(3,))),
    ("aggregator_section_concrete01", "implicit", "unsupported", "Concrete01 as an added response",
     m_composite(materials=(5, 3),
                 uniaxial={"3": {"type": "Concrete01", "fc": None, "fcu": None, "fpc": 28000.0, "fpcu": 5600.0}})),
    ("parallel_section", "implicit", "valid", "", m_composite(kind="Parallel")),
    ("parallel_section_two_elastic", "implicit", "unsupported", "only an Elastic section acting with a Fiber section",
     m_composite(kind="Parallel", elastic_base=True)),
    ("parallel_section_in_1_5_file", "implicit", "invalid", "was added in schema 1.6",
     m_composite(kind="Parallel", version=[1, 5])),
    ("parallel_section_one", "implicit", "invalid", "at least two sections", m_composite(kind="Parallel", sections=(1,))),
    ("parallel_section_no_sections", "implicit", "invalid", "sections", m_composite(kind="Parallel", drop="sections")),
    ("parallel_section_unknown", "implicit", "invalid", "which /sections does not have",
     m_composite(kind="Parallel", sections=(1, 9))),
    ("parallel_section_itself", "implicit", "invalid", "cycle of sections", m_composite(kind="Parallel", sections=(1, 2))),
    ("parallel_section_cycle", "implicit", "invalid", "cycle of sections",
     m_composite(kind="Parallel", sections=(1, 4), second=m_parallel_cycle)),
    # schema 1.5: the uniaxial materials Steel02, Concrete01, ElasticPP, ENT, Hardening
    ("uniaxial_tier2", "explicit", "valid", "",
     m_fiber(extra_uniaxial={"6": {"type": "Steel02", "Fy": 4.2e5, "E0": 2.0e8, "b": 0.01}},
             uniaxial={"3": {"type": "Concrete01", "fc": None, "fcu": None, "fpc": 28000.0, "fpcu": 5600.0},
                       "4": {"type": "ElasticPP", "fy": None, "E0": None, "b": None, "E": 2.0e8, "epsyP": 0.002},
                       "5": {"type": "ENT"}},
             fiber_materials=[3, 3, 3, 5, 5, 6, 4, 4])),
    ("uniaxial_tier2_all_parameters", "explicit", "valid", "",
     m_fiber(extra_uniaxial={"6": {"type": "Steel02", "Fy": 4.2e5, "E0": 2.0e8, "b": 0.01, "R0": 18.0, "cR1": 0.9,
                                   "cR2": 0.1, "a1": 0.04, "a2": 1.0, "a3": 0.06, "a4": 1.0, "sigInit": 0.0}},
             uniaxial={"4": {"type": "ElasticPP", "fy": None, "E0": None, "b": None, "E": 2.0e8, "epsyP": 0.002,
                             "epsyN": 0.004, "eps0": 1e-4},
                       "5": {"type": "Hardening", "sigmaY": 3.0e5, "H_iso": 1.0e6, "H_kin": 2.0e6}},
             fiber_materials=[3, 3, 3, 5, 5, 6, 4, 4])),
    ("uniaxial_tier2_ent_smooth", "explicit", "valid", "", m_fiber(uniaxial={"5": {"type": "ENT", "a": 0.05, "b": 400.0}})),
    ("uniaxial_steel02_in_1_4_file", "explicit", "invalid", "was added in schema 1.5",
     m_fiber(uniaxial={"4": {"type": "Steel02", "fy": None, "Fy": 4.2e5}}, version=[1, 4])),
    ("uniaxial_steel02_two_of_three", "explicit", "invalid", "all three or none",
     m_fiber(uniaxial={"4": {"type": "Steel02", "fy": None, "Fy": 4.2e5, "R0": 18.0, "cR1": 0.9}})),
    ("uniaxial_steel02_a_without_r", "explicit", "invalid", "need 'R0', 'cR1' and 'cR2'",
     m_fiber(uniaxial={"4": {"type": "Steel02", "fy": None, "Fy": 4.2e5, "a1": 0.0, "a2": 1.0, "a3": 0.0, "a4": 1.0}})),
    ("uniaxial_steel02_sig_init", "explicit", "unsupported", "initial stress",
     m_fiber(uniaxial={"4": {"type": "Steel02", "fy": None, "Fy": 4.2e5, "sigInit": 100.0}})),
    ("uniaxial_concrete01_epsc0_zero", "explicit", "invalid", "'epsc0' must not be zero",
     m_fiber(uniaxial={"3": {"type": "Concrete01", "fc": None, "fcu": None, "fpc": 28000.0, "fpcu": 5600.0,
                             "epsc0": 0.0}})),
    ("uniaxial_elasticpp_epsyp_negative", "explicit", "invalid", "'epsyP' must be positive",
     m_fiber(uniaxial={"5": {"type": "ElasticPP", "epsyP": -0.002}})),
    ("uniaxial_ent_e_zero", "explicit", "invalid", "'E' must be positive",
     m_fiber(uniaxial={"5": {"type": "ENT", "E": 0.0}})),
    ("uniaxial_hardening_no_sigma_y", "explicit", "invalid", "sigmaY",
     m_fiber(uniaxial={"5": {"type": "Hardening", "H_iso": 0.0, "H_kin": 1.0e6}})),
    # schema 1.4: uniaxial materials and fiber sections
    ("fiber_section", "explicit", "valid", "", m_fiber()),
    ("fiber_section_force_beam", "implicit", "valid", "", m_fiber(force=True)),
    ("fiber_section_no_centroid", "explicit", "valid", "", m_fiber(section={"compute_centroid": np.int32(0)})),
    ("fiber_section_all_parameters", "explicit", "valid", "",
     m_fiber(uniaxial={"3": {"rat": 0.2, "ft": 2800.0, "Ets": 1.4e6},
                       "4": {"a1": 0.05, "a2": 30.0, "a3": 0.08, "a4": 20.0}, "5": {"Eneg": 1.0e8, "eta": 0.0}})),
    ("fiber_section_in_1_3_file", "explicit", "invalid", "was added in schema 1.4", m_fiber(version=[1, 3])),
    ("fiber_section_no_gj", "explicit", "invalid", "GJ", m_fiber(section={"GJ": None})),
    ("fiber_section_gj_zero", "explicit", "invalid", "'GJ' must be finite and positive",
     m_fiber(section={"GJ": np.float64(0.0)})),
    ("fiber_section_centroid_2", "explicit", "invalid", "'compute_centroid' must be 0 or 1",
     m_fiber(section={"compute_centroid": np.int32(2)})),
    ("fiber_section_no_fibers", "explicit", "invalid", "fibers", m_fiber(drop="fibers")),
    ("fiber_section_no_fiber_materials", "explicit", "invalid", "fiber_materials", m_fiber(drop="fiber_materials")),
    ("fiber_section_lengths_differ", "explicit", "invalid", "one entry per row of 'fibers'",
     m_fiber(fiber_materials=[3, 3, 4])),
    ("fiber_section_area_zero", "explicit", "invalid", "fiber areas must be positive",
     m_fiber(fibers=[[0.0, 0.0, 0.0]], fiber_materials=[3])),
    ("fiber_section_unknown_material", "explicit", "invalid", "which /materials/uniaxial does not have",
     m_fiber(fiber_materials=[3, 3, 3, 3, 3, 3, 4, 9])),
    ("fiber_section_too_many_fibers", "explicit", "unsupported", "at most 256 per section",
     m_fiber(fibers=[[0.001 * k, 0.0, 0.01] for k in range(257)], fiber_materials=[3] * 257)),
    ("fiber_section_too_many_materials", "explicit", "unsupported", "at most 4 per section",
     m_fiber(extra_uniaxial={"6": {"type": "Elastic", "E": 1.0e8}, "7": {"type": "Elastic", "E": 3.0e8}},
             fiber_materials=[3, 4, 5, 6, 7, 3, 3, 3])),
    ("uniaxial_unknown_type", "explicit", "unsupported", "uniaxial material type",
     m_fiber(uniaxial={"5": {"type": "Concrete04"}})),
    ("uniaxial_elastic_eta", "explicit", "unsupported", "damping tangent",
     m_fiber(uniaxial={"5": {"eta": 0.1}})),
    ("uniaxial_elastic_e_negative", "explicit", "invalid", "'E' must be positive",
     m_fiber(uniaxial={"5": {"E": -1.0}})),
    ("uniaxial_steel01_no_fy", "explicit", "invalid", "fy", m_fiber(uniaxial={"4": {"fy": None}})),
    ("uniaxial_steel01_a2_zero", "explicit", "invalid", "'a2' must not be zero",
     m_fiber(uniaxial={"4": {"a2": 0.0}})),
    ("uniaxial_concrete02_two_of_three", "explicit", "invalid", "all three or none",
     m_fiber(uniaxial={"3": {"rat": 0.1, "ft": 2800.0}})),
    ("uniaxial_concrete02_fc_zero", "explicit", "invalid", "'fc' must not be zero",
     m_fiber(uniaxial={"3": {"fc": 0.0}})),
    # schema 1.1: beams (/sections, /transformations, dispBeamColumn)
    ("beam", "explicit", "valid", "", m_beam()),
    # schema 1.3: forceBeamColumn groups (Lobatto points, the element iteration's settings)
    ("force_beam", "explicit", "valid", "", m_force_beam()),
    ("force_beam_settings", "explicit", "valid", "",
     m_force_beam(beam={"max_iterations": np.int32(20), "tolerance": np.float64(1e-10)})),
    ("force_beam_in_1_2_file", "explicit", "invalid", "was added in schema 1.3", m_force_beam(version=[1, 2])),
    ("force_beam_points_2", "explicit", "unsupported", "3 to 7 Lobatto points", m_force_beam(points=2)),
    ("force_beam_points_8", "explicit", "unsupported", "3 to 7 Lobatto points", m_force_beam(points=8)),
    ("force_beam_max_iterations_0", "explicit", "invalid", "'max_iterations' must be >= 1",
     m_force_beam(beam={"max_iterations": np.int32(0)})),
    ("force_beam_tolerance_0", "explicit", "invalid", "'tolerance' must be finite and > 0",
     m_force_beam(beam={"tolerance": np.float64(0.0)})),
    ("beam_section_tag_shared_with_a_material", "explicit", "valid", "", m_beam()),
    ("beam_mass_per_length_offsets_consistent", "implicit", "valid", "",
     m_beam(transformation={"type": "Linear", "joint_offset_i": np.array([0.0, 0.0, 0.1])},
            beam={"density": None, "mass_per_length": np.float64(1.2), "consistent_mass": np.uint8(1)})),
    ("beam_in_1_0_file", "explicit", "invalid", "was added in schema 1.1", m_beam(version=[1, 0])),
    ("beam_unknown_section", "explicit", "invalid", "section 1 does not exist", m_beam(drop_section=True)),
    ("beam_unknown_transformation", "explicit", "invalid", "transformation 8 does not exist",
     m_beam(beam={"transformation": np.int32(8)})),
    ("beam_node_ndf_3", "explicit", "invalid", "needs 6 DOFs", m_beam(ndf=3)),
    ("beam_density_and_mass_per_length", "explicit", "invalid", "not both",
     m_beam(beam={"mass_per_length": np.float64(1.2)})),
    ("beam_section_negative", "explicit", "invalid", "must be finite and positive",
     m_beam(section={"Iz": np.float64(-1.0)})),
    ("beam_transformation_type", "explicit", "invalid", "is not Linear, PDelta or Corotational",
     m_beam(transformation={"type": "Fancy"})),
    ("beam_corotational", "explicit", "unsupported", "Corotational transformation",
     m_beam(transformation={"type": "Corotational"})),
    ("beam_points", "explicit", "unsupported", "use more elements", m_beam(beam={"integration_points": np.int32(7)})),
    ("beam_section_type", "explicit", "unsupported", "section type", m_beam(section={"type": "WFSection2d"})),
    # a beam's geometry as its transformation computes it (3.3.2): vecxz along the member, or a zero length
    ("beam_vecxz_along_the_member", "explicit", "invalid", "is parallel to it, so its local axes are undefined",
     m_beam(transformation={"vecxz": np.array([0.0, 0.0, 2.0])})),
    ("beam_zero_length_with_offsets", "explicit", "invalid", "has zero length",
     m_beam(transformation={"joint_offset_i": np.array([0.0, 0.0, 1.0])})),
    ("unknown_0_minor", "explicit", "invalid", "and 0.x files up to 0.7", m_version(0, 8)),
    # --- schema 1.14: dynamic relaxation for static stages ---------------------------
    ("relaxation_static", "implicit", "valid", "", m_static({"solution": "relaxation"})),
    ("relaxation_settings", "implicit", "valid", "",
     m_static({"solution": "relaxation", "relaxation_tolerance": np.float64(1e-4),
               "relaxation_damping": np.float64(0.7), "relaxation_max_steps": np.int32(5000)})),
    ("relaxation_krylov", "implicit", "valid", "", m_static({"solution": "krylov"})),
    ("relaxation_in_1_13_file", "implicit", "invalid", "was added in schema 1.14",
     m_static({"solution": "relaxation"}, version=[1, 13])),
    ("relaxation_unknown_solution", "implicit", "invalid", 'must be "krylov" or "relaxation"',
     m_static({"solution": "direct"})),
    ("relaxation_on_transient", "implicit", "invalid", "applies only to Static analyses",
     lambda f: gravity_step(f).attrs.__setitem__("solution", "relaxation")),
    ("relaxation_setting_without_relaxation", "implicit", "invalid", 'applies only when solution is "relaxation"',
     m_static({"relaxation_tolerance": np.float64(1e-4)})),
    ("relaxation_tolerance_zero", "implicit", "invalid", "'relaxation_tolerance' must be positive",
     m_static({"solution": "relaxation", "relaxation_tolerance": np.float64(0.0)})),
    ("relaxation_damping_one", "implicit", "invalid", "'relaxation_damping' must be in (0, 1)",
     m_static({"solution": "relaxation", "relaxation_damping": np.float64(1.0)})),
    ("relaxation_max_steps_zero", "implicit", "invalid", "'relaxation_max_steps' must be positive",
     m_static({"solution": "relaxation", "relaxation_max_steps": np.int32(0)})),
    # --- schema 0.3: Static / LoadControl, ModifiedNewton, solver attributes ---------
    ("static_in_0_2_file", "implicit", "invalid", "was added in schema 0.3",
     m_static(version=[0, 2])),
    ("static_with_dt", "implicit", "invalid", "applies only to Transient analyses",
     m_static(drop=(), extra={"dt": np.float64(1.0)})),
    ("static_without_steps", "implicit", "invalid", "missing",
     lambda f: (m_static()(f), gravity_step(f).attrs.__delitem__("num_steps"))),
    ("static_newmark", "implicit", "invalid", "a Static analysis needs the LoadControl integrator",
     lambda f: (m_static()(f), gravity_step(f).attrs.__setitem__("integrator", "Newmark"))),
    ("transient_load_control", "implicit", "invalid",
     "the LoadControl integrator needs a Static analysis",
     m_attrs({"integrator": "LoadControl", "load_increment": np.float64(0.1)})),
    ("load_increment_on_newmark", "implicit", "invalid", "applies only to the LoadControl integrator",
     m_attrs({"load_increment": np.float64(0.1)})),
    ("modified_newton_in_0_2_file", "implicit", "invalid", "was added in schema 0.3",
     m_attrs({"algorithm": "ModifiedNewton"}, version=[0, 2])),
    ("modified_newton_flag_on_newton", "implicit", "invalid",
     "applies only to the ModifiedNewton algorithm", m_attrs({"modified_newton_initial": np.uint8(1)})),
    ("solver_tolerance_range", "implicit", "invalid", "must be in (0, 1)",
     m_attrs({"solver_tolerance": np.float64(2.0)})),
    ("solver_max_iterations_range", "implicit", "invalid", "must be at least 1",
     m_attrs({"solver_max_iterations": np.int32(0)})),
    ("solver_attribute_in_0_2_file", "implicit", "invalid", "was added in schema 0.3",
     m_attrs({"solver_tolerance": np.float64(1e-8)}, version=[0, 2])),
    ("command_in_0_1_file", "explicit", "invalid", "was added in schema 0.2", m_commands("old_file")),
    ("command_mixed_pairs", "explicit", "invalid", "one equalDOF command ties one node pair",
     m_commands("mixed_pairs")),
    ("vtkhdf_elements_in_0_0", "explicit", "invalid", "was added in schema 0.1, but the file "
     "declares 0.0", m_vtkhdf_elements_in_0_0),
    ("vtkhdf_missing_element", "explicit", "invalid", "element 99 does not exist",
     m_vtkhdf_elements([1, 99])),
    ("vtkhdf_duplicate_element", "explicit", "invalid", "element 2 appears more than once",
     m_vtkhdf_elements([2, 2])),
    ("int64_attribute", "explicit", "invalid", "attribute 'ndm' must be int32, found int64",
     m_int64_attr),
    ("float32_coords", "explicit", "invalid", "/nodes/coords must be float64, found float32",
     m_float32_coords),
    ("coords_shape", "explicit", "invalid", "must have shape [n, 3], found [104, 2]",
     m_coords_shape),
    ("unknown_attribute", "explicit", "invalid", "unknown item(s) in /nodes: attribute 'colour'",
     m_unknown_attr),
    ("unknown_dataset", "explicit", "invalid", "unknown item(s) in /elements/000000: 'extra'",
     m_unknown_dataset),
    ("no_nodes", "explicit", "invalid", "missing group /nodes", m_no_nodes),
    ("duplicate_node", "explicit", "invalid", "node 1 appears more than once", m_dup_node),
    ("missing_connectivity_node", "explicit", "invalid", "node 9999 does not exist",
     m_conn_missing),
    ("repeated_element_node", "explicit", "invalid", "uses a node more than once", m_conn_repeat),
    ("missing_material", "explicit", "invalid", "material 77 does not exist",
     m_set_attr("elements/000000", "material", np.int32(77))),
    ("duplicate_element", "explicit", "invalid", "element 1 appears more than once",
     m_dup_element),
    ("ndf_mismatch", "explicit", "invalid", "needs 3 DOFs at node 1, which has ndf 6",
     m_ndf_mismatch),
    ("fix_dof_range", "explicit", "invalid", "DOF 4 is out of range for node", m_fix_dof),
    ("fix_duplicate", "explicit", "invalid", "appears more than once", m_fix_dup),
    ("equal_dof_self", "explicit", "invalid", "is tied to itself", m_eq_self),
    ("equal_dof_twice", "explicit", "invalid", "is constrained more than once", m_eq_twice),
    ("rayleigh_missing_element", "explicit", "invalid", "element 999 does not exist",
     m_rayleigh_missing),
    ("rayleigh_child_name", "explicit", "invalid", "zero-padded indices", m_rayleigh_name),
    ("series_dt_and_time", "explicit", "invalid",
     "exactly one of attribute 'dt' and dataset 'time'", add_time_series_dt),
    ("series_decreasing_time", "explicit", "invalid", "must not decrease", m_ts_decreasing),
    ("series_length", "explicit", "invalid", "time and values differ in length", m_ts_length),
    ("pattern_missing_series", "explicit", "invalid", "time series 9 does not exist",
     m_pattern_series),
    ("recorder_missing_node", "explicit", "invalid", "node 9999 does not exist",
     m_recorder_node),
    ("process_missing_pattern", "explicit", "invalid", "pattern 42 does not exist",
     m_process_pattern(42)),
    ("pattern_activated_twice", "explicit", "invalid", "pattern 2 is activated twice",
     m_pattern_twice),
    ("steps_and_final_time", "explicit", "invalid",
     "exactly one of 'num_steps' and 'final_time'", m_both_steps),
    ("gamma_on_explicit", "explicit", "invalid", "applies only to the Newmark integrator",
     m_gamma_explicit),
    ("sspbrick_lumped_attribute", "explicit", "invalid", "SSPbrick always lumps",
     m_ssp_lumped),
    ("boolean_2", "explicit", "invalid", "must be 0 or 1, found 2", m_bool_2),
    ("material_tag_name", "explicit", "invalid", "must be a positive integer tag",
     m_material_name),
    ("explicit_newton", "explicit", "invalid", "requires the Linear algorithm",
     m_explicit_newton),
    # --- unsupported -----------------------------------------------------------------
    ("element_type", "explicit", "unsupported", 'element type "SSPquad"',
     m_set_attr("elements/000000", "type", "SSPquad")),
    ("material_type", "explicit", "unsupported", 'nD material type "BoundingCamClay"',
     m_set_attr("materials/nd/1", "type", "BoundingCamClay")),
    ("material_kind", "explicit", "unsupported", 'material kind "plate"', m_uniaxial),
    ("ndm_2", "explicit", "unsupported", "ndm = 2", m_set_attr("/", "ndm", np.int32(2))),
    # a root group no schema defines yet (/sections is schema 1.1's)
    ("unknown_root_group", "explicit", "unsupported", "unsupported component: /contacts",
     m_new_root_group("contacts")),
    ("unknown_mp_constraint", "explicit", "unsupported", 'MP constraint "contact"', m_unknown_mp),
    # schema 1.2: rigid links, rigid diaphragms, embedded nodes
    ("rigid_link_beam", "explicit", "valid", "", m_constraint("link")),
    ("rigid_link_bar", "explicit", "valid", "", m_constraint("link", ndf=3, type=[2])),
    ("rigid_link_in_1_1_file", "explicit", "invalid", "was added in schema 1.2", m_constraint("link", version=[1, 1])),
    ("rigid_link_type", "explicit", "invalid", "must be 1 (beam) or 2 (bar)", m_constraint("link", type=[3])),
    ("rigid_link_lengths", "explicit", "invalid", "master, slave and type differ in length",
     m_constraint("link", slave=[9103, 9104])),
    ("rigid_link_missing_node", "explicit", "invalid", "node 777 does not exist", m_constraint("link", slave=[777])),
    ("rigid_link_beam_ndf_3", "explicit", "invalid", "needs 6 DOFs", m_constraint("link", ndf=3)),
    ("rigid_link_self", "explicit", "invalid", "is tied to itself", m_constraint("link", slave=[9102])),
    ("rigid_link_missing_type", "explicit", "invalid", "type", m_constraint("link", type=None)),
    ("rigid_diaphragm", "explicit", "valid", "", m_constraint("diaphragm")),
    ("rigid_diaphragm_perp", "explicit", "invalid", "perp must be 1, 2 or 3", m_constraint("diaphragm", perp=4)),
    ("rigid_diaphragm_no_slaves", "explicit", "invalid", "has no slaves", m_constraint("diaphragm", slaves=[])),
    ("rigid_diaphragm_ndf_3", "explicit", "invalid", "needs 6 DOFs", m_constraint("diaphragm", ndf=3)),
    ("rigid_diaphragm_repeated_slave", "explicit", "invalid", "appears more than once",
     m_constraint("diaphragm", slaves=[9103, 9103])),
    ("rigid_diaphragm_master_as_slave", "explicit", "invalid", "is tied to itself",
     m_constraint("diaphragm", slaves=[9102])),
    ("embedded_node", "explicit", "valid", "", m_constraint("embedded", ndf=3)),
    ("embedded_node_rot", "explicit", "valid", "", m_constraint("embedded", rot=[1])),
    ("embedded_node_corners", "explicit", "valid", "",
     m_constraint("embedded", ndf=3, host=[-1], corners=[[1, 2, 4, 5]])),
    ("embedded_node_rot_ndf_3", "explicit", "invalid", "rot needs a node with 6 DOFs",
     m_constraint("embedded", ndf=3, rot=[1])),
    ("embedded_node_rot_value", "explicit", "invalid", "must be 0 or 1", m_constraint("embedded", rot=[2])),
    ("embedded_node_missing_host", "explicit", "invalid", "host element 77 does not exist",
     m_constraint("embedded", host=[77])),
    ("embedded_node_host_without_corners", "explicit", "invalid", "needs its four corners",
     m_constraint("embedded", host=[-1])),
    ("embedded_node_missing_corner", "explicit", "invalid", "node 778 does not exist",
     m_constraint("embedded", host=[-1], corners=[[1, 2, 4, 778]])),
    ("embedded_node_twice", "explicit", "invalid", "embedded more than once",
     m_constraint("embedded", node=[9101, 9101], host=[1, 1], rot=[0, 0])),
    ("embedded_node_lengths", "explicit", "invalid", "differ in length", m_constraint("embedded", rot=[0, 0])),
    ("embedded_node_in_1_1_file", "explicit", "invalid", "was added in schema 1.2",
     m_constraint("embedded", version=[1, 1])),
    ("embedded_node_beam_host", "explicit", "unsupported", "the host must be an 8-node brick",
     lambda f: (m_beam()(f), m_constraint("embedded", host=[9001])(f))),
    ("modal_damping", "explicit", "unsupported", 'damping type "modal"', m_modal),
    ("trig_series", "explicit", "unsupported", 'time series type "Trig"',
     m_set_attr("time_series/1", "type", "Trig")),
    ("multiple_support_pattern", "explicit", "unsupported", 'pattern type "MultipleSupport"',
     m_set_attr("patterns/2", "type", "MultipleSupport")),
    ("node_response", "explicit", "unsupported", 'Node recorder response "reaction"',
     m_set_attr("recorders/surface_accel", "response", "reaction")),
    ("vtkhdf_region", "explicit", "unsupported", "VTKHDF recorder -region", m_vtkhdf_region),
    ("hht_integrator", "explicit", "unsupported", 'integrator "HHT"',
     lambda f: explicit_step(f).attrs.__setitem__("integrator", "HHT")),
    ("tcl_action", "explicit", "unsupported", 'process step "tcl"', m_process_kind("tcl")),
    ("explicit_consistent_mass", "explicit", "valid", "",  # the explicit stage lumps the mass
     m_consistent),
    ("central_difference_betak", "explicit", "unsupported", "stiffness-proportional damping",
     m_central_betak),
    ("implicit_newmark", "implicit", "valid", "", None),
    ("static_load_control", "implicit", "valid", "",
     m_static(extra={"num_iter": np.int32(2), "min_increment": np.float64(0.05),
                     "max_increment": np.float64(0.2)})),
    ("modified_newton", "implicit", "valid", "",
     m_attrs({"algorithm": "ModifiedNewton", "modified_newton_factor_once": np.uint8(1),
              "solver_tolerance": np.float64(1e-10), "solver_max_iterations": np.int32(500),
              "preconditioner": "jacobi"})),
    ("preconditioner_auto", "implicit", "valid", "", m_attrs({"preconditioner": "auto"})),
    ("unknown_preconditioner", "implicit", "unsupported", 'preconditioner "ilu"',
     m_attrs({"preconditioner": "ilu"})),
]


# Schema 1.22: DruckerPrager, J2CyclicBoundingSurface, PressureDependMultiYield02 and 03, ManzariDafalias. A material
# this build does not run yet (io::Capabilities) makes its valid files unsupported.
AVAILABLE_1_22 = {"PressureDependMultiYield02", "PressureDependMultiYield03", "DruckerPrager",
                  "J2CyclicBoundingSurface", "ManzariDafalias"}
NOT_YET = "is not available in this build yet"


def valid_if_available(kind):
    return ("valid", "") if kind in AVAILABLE_1_22 else ("unsupported", NOT_YET)


def material_1_22_cases(cases):
    """Each valid case of a material this build does not run yet becomes an unsupported one."""
    out = []
    for name, base, expect, text, mutate in cases:
        kind = KIND_OF_PREFIX[name.split("_")[0]]
        if expect == "valid":
            expect, text = valid_if_available(kind)
        out.append((name, base, expect, text, mutate))
    return out


KIND_OF_PREFIX = {"dp": "DruckerPrager", "j2cyclic": "J2CyclicBoundingSurface", "pdmy02": "PressureDependMultiYield02",
                  "pdmy03": "PressureDependMultiYield03", "manzari": "ManzariDafalias"}

MATERIAL_1_22_CASES = [
    ("dp", "explicit", "valid", "", m_soil("DruckerPrager")),
    ("dp_defaults", "explicit", "valid", "", m_soil("DruckerPrager", drop=("density", "atmPressure"))),
    ("dp_stage", "explicit", "valid", "", m_stage([1], 0, kind="DruckerPrager")),
    ("dp_in_1_21_file", "explicit", "invalid", "was added in schema 1.22", m_soil("DruckerPrager", version=[1, 21])),
    ("dp_missing_attribute", "explicit", "invalid", "attribute 'rhoBar'", m_soil("DruckerPrager", drop=("rhoBar",))),
    ("dp_shear_modulus", "explicit", "invalid", "'G' must be positive",
     m_soil("DruckerPrager", {"G": np.float64(0.0)})),
    ("dp_theta", "explicit", "invalid", "'theta' must be in [0, 1]", m_soil("DruckerPrager", {"theta": np.float64(1.5)})),
    ("dp_not_finite", "explicit", "invalid", "sigmaY", m_soil("DruckerPrager", {"sigmaY": np.float64(np.nan)})),
    ("j2cyclic", "explicit", "valid", "", m_soil("J2CyclicBoundingSurface")),
    ("j2cyclic_stage", "explicit", "valid", "", m_stage([1], 1, kind="J2CyclicBoundingSurface")),
    ("j2cyclic_missing_attribute", "explicit", "invalid", "attribute 'h0'",
     m_soil("J2CyclicBoundingSurface", drop=("h0",))),
    ("j2cyclic_strength", "explicit", "invalid", "'Su' must be positive",
     m_soil("J2CyclicBoundingSurface", {"Su": np.float64(0.0)})),
    ("j2cyclic_hardening", "explicit", "invalid", "'h' must be positive",
     m_soil("J2CyclicBoundingSurface", {"h": np.float64(0.0)})),
    ("j2cyclic_beta", "explicit", "invalid", "'beta' must be in [0, 1]",
     m_soil("J2CyclicBoundingSurface", {"beta": np.float64(2.0)})),
    ("pdmy02", "explicit", "valid", "", m_soil("PressureDependMultiYield02")),
    ("pdmy02_defaults", "explicit", "valid", "",
     m_soil("PressureDependMultiYield02", drop=("noYieldSurf", "contrac2", "dilat2", "liquefac1", "liquefac2", "e",
                                                "cs1", "cs2", "cs3", "pa", "c"))),
    ("pdmy02_pairs", "explicit", "valid", "",
     m_soil("PressureDependMultiYield02", {"noYieldSurf": np.int32(-5)}, pairs=PAIRS)),
    ("pdmy02_stage", "explicit", "valid", "", m_stage([1], 1, kind="PressureDependMultiYield02")),
    ("pdmy02_missing_attribute", "explicit", "invalid", "attribute 'dilat3'",
     m_soil("PressureDependMultiYield02", drop=("dilat3",))),
    ("pdmy02_friction_range", "explicit", "invalid", "must be in (0, 90) degrees",
     m_soil("PressureDependMultiYield02", {"frictionAng": np.float64(0.0)})),
    ("pdmy02_void_ratio", "explicit", "invalid", "'e' must not be negative",
     m_soil("PressureDependMultiYield02", {"e": np.float64(-0.1)})),
    ("pdmy02_surfaces_40", "explicit", "invalid", "must be non-zero and less than 40 in magnitude",
     m_soil("PressureDependMultiYield02", {"noYieldSurf": np.int32(40)})),
    ("pdmy02_nd_2", "explicit", "unsupported", "nd' = 2 (plane strain)",
     m_soil("PressureDependMultiYield02", {"nd": np.int32(2)})),
    ("pdmy03", "explicit", "valid", "", m_soil("PressureDependMultiYield03")),
    ("pdmy03_defaults", "explicit", "valid", "",
     m_soil("PressureDependMultiYield03", drop=("noYieldSurf", "liquefac1", "liquefac2", "pa", "c"))),
    ("pdmy03_direct_shear", "explicit", "valid", "", m_soil("PressureDependMultiYield03", {"mType": np.int32(2)})),
    ("pdmy03_stage", "explicit", "valid", "", m_stage([1], 1, kind="PressureDependMultiYield03")),
    ("pdmy03_mtype", "explicit", "invalid", "must be 0 (triaxial compression)",
     m_soil("PressureDependMultiYield03", {"mType": np.int32(3)})),
    ("pdmy03_missing_attribute", "explicit", "invalid", "attribute 'dc'",
     m_soil("PressureDependMultiYield03", drop=("dc",))),
    ("pdmy03_in_1_21_file", "explicit", "invalid", "was added in schema 1.22",
     m_soil("PressureDependMultiYield03", version=[1, 21])),
    ("manzari_dafalias", "explicit", "valid", "", m_soil("ManzariDafalias")),
    ("manzari_dafalias_defaults", "explicit", "valid", "",
     m_soil("ManzariDafalias", drop=("IntScheme", "TanType", "JacoType", "TolF", "TolR"))),
    ("manzari_dafalias_stage", "explicit", "valid", "", m_stage([1], 1, kind="ManzariDafalias")),
    ("manzari_dafalias_missing_attribute", "explicit", "invalid", "attribute 'z_max'",
     m_soil("ManzariDafalias", drop=("z_max",))),
    ("manzari_dafalias_poisson", "explicit", "invalid", "'nu' must be in (-1, 0.5)",
     m_soil("ManzariDafalias", {"nu": np.float64(0.5)})),
    ("manzari_dafalias_void_ratio", "explicit", "invalid", "'e_init' must be positive",
     m_soil("ManzariDafalias", {"e_init": np.float64(0.0)})),
    ("manzari_dafalias_tolerance", "explicit", "invalid", "'TolF' must be positive",
     m_soil("ManzariDafalias", {"TolF": np.float64(0.0)})),
    ("manzari_dafalias_scheme", "explicit", "unsupported", "IntScheme",
     m_soil("ManzariDafalias", {"IntScheme": np.int32(9)})),
]
MATERIAL_1_22_CASES = material_1_22_cases(MATERIAL_1_22_CASES)

# Schema 1.23: FourNodeTetrahedron and TenNodeTetrahedron.
TETRAHEDRON_CASES = [
    ("tet4", "explicit", "valid", "", m_tets()),
    ("tet10", "explicit", "valid", "", m_tets(10)),
    ("tet10_consistent", "explicit", "valid", "", m_tets(10, attrs={"lumped": None})),
    ("tet4_in_1_22_file", "explicit", "invalid", "was added in schema 1.23", m_tets(version=[1, 22])),
    ("tet10_in_1_22_file", "explicit", "invalid", "was added in schema 1.23", m_tets(10, version=[1, 22])),
    ("tet4_inside_out", "explicit", "invalid", "FourNodeTetrahedron element 9201 has no positive volume",
     m_tets(order=(0, 2, 1, 3))),
    ("tet4_flat", "explicit", "invalid", "has no positive volume",
     m_tets(corners=[[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]])),
    ("tet10_inside_out", "explicit", "invalid", "TenNodeTetrahedron element 9201 has no positive volume",
     m_tets(10, order=(0, 2, 1, 3, 6, 5, 4, 7, 9, 8))),
    ("tet10_vtk_order", "explicit", "invalid", "VTK has the last two the other way round",
     m_tets(10, order=(0, 1, 2, 3, 4, 5, 6, 7, 9, 8))),
    ("tet10_columns", "explicit", "invalid", "connectivity", m_tets(10, columns=8)),
    ("tet4_ndf_6", "explicit", "invalid", "needs 3 DOFs", m_tets(ndf=6)),
    ("tet4_missing_body_force", "explicit", "invalid", "attribute 'body_force'", m_tets(attrs={"body_force": None})),
    ("embedded_node_tetrahedron_host", "explicit", "unsupported", "the host must be an 8-node brick",
     lambda f: (m_tets()(f), m_constraint("embedded", host=[9201])(f))),
    ("piles_tetrahedron_as_brick", "implicit", "invalid", "is not a stdBrick or SSPbrick element",
     lambda f: (m_tets()(f), m_piles(bricks=(9201,))(f))),
]

# Schema 1.24: FourNodeShell, ThreeNodeShell, the section ElasticMembranePlate, the response shellForce8.
SHELL_CASES = [
    ("shell4", "explicit", "valid", "", m_shells()),
    ("shell3", "explicit", "valid", "", m_shells(3)),
    ("shell_defaults", "explicit", "valid", "", m_shells(attrs={"local_axis": None}, section={"Ep_mod": None})),
    ("shell_force8", "explicit", "valid", "", m_shells(responses="disp stress3D6 shellForce8")),
    ("shell4_in_1_23_file", "explicit", "invalid", "ElasticMembranePlate\") was added in schema 1.24", m_shells(version=[1, 23])),
    ("shell_force8_in_1_23_file", "explicit", "invalid", "was added in schema 1.24", m_responses("disp shellForce8", version=[1, 23])),
    ("shell_group_in_1_23_file", "explicit", "invalid", "was added in schema 1.24",
     lambda f: (m_shells(version=[1, 23])(f), f["sections"].__delitem__("71"))),
    ("shell_no_section", "explicit", "invalid", "section 9 does not exist", m_shells(attrs={"section": np.int32(9)})),
    ("shell_material_is_no_section", "explicit", "invalid", "section 1 does not exist", m_shells(attrs={"section": np.int32(1)})),
    ("shell_body_force", "explicit", "invalid", "body_force", m_shells(attrs={"body_force": np.zeros(3)})),
    ("shell_ndf_3", "explicit", "invalid", "needs 6 DOFs", m_shells(ndf=3)),
    ("shell_crossed", "explicit", "invalid", "FourNodeShell element 9301 has no positive area", m_shells(order=(0, 1, 3, 2))),
    ("shell_on_a_line", "explicit", "invalid", "ThreeNodeShell element 9301 has no positive area",
     m_shells(3, corners=[[0, 0, 0], [1, 1, 0], [3, 3, 0]])),
    ("shell_local_axis_zero", "explicit", "invalid", "is zero", m_shells(attrs={"local_axis": np.zeros(3)})),
    ("shell_local_axis_across", "explicit", "invalid", "lies across the group's local_axis",
     m_shells(corners=[[0, 0, 0], [2, 0, 0], [2, 1, 0], [0, 1, 0]], attrs={"local_axis": np.array([0.0, 0.0, 2.0])})),
    ("shell_section_nu", "explicit", "invalid", "between -1 and 0.5", m_shells(section={"nu": np.float64(0.5)})),
    ("shell_section_h", "explicit", "invalid", "must be finite and positive", m_shells(section={"h": np.float64(0.0)})),
    ("shell_section_ep_mod", "explicit", "invalid", "must be finite and positive", m_shells(section={"Ep_mod": np.float64(-1.0)})),
    ("shell_section_rho", "explicit", "invalid", "must be finite and >= 0", m_shells(section={"rho": np.float64(-1.0)})),
    ("shell_with_beam_section", "explicit", "unsupported", "shells take an ElasticMembranePlate or a LayeredShell section",
     lambda f: (m_beam()(f), m_shells(attrs={"section": np.int32(1)})(f))),
    ("beam_with_shell_section", "explicit", "unsupported", "a shell section belongs to shells",
     lambda f: (m_beam()(f), m_shells()(f), f["elements"]["beam"].attrs.__setitem__("section", np.int32(71)))),
]

# Schema 1.25: the section LayeredShell, the materials PlasticDamageConcrete and SmearedRebar of its layers.
LAYERED_CASES = [
    ("layered", "explicit", "valid", "", m_layered()),
    ("layered_defaults", "explicit", "valid", "",
     m_layered(concrete=dict(rho=None, Kc=None, cdf=None, lch_ref=None, tension_damage=None, compression_damage=None), rebar=dict(rho=None))),
    ("layered_in_1_24_file", "explicit", "invalid", "was added in schema 1.25", m_layered(version=[1, 24])),
    ("layered_section_in_1_24_file", "explicit", "invalid", "LayeredShell\") was added in schema 1.25",
     m_layered(version=[1, 24], section=dict(materials=np.full(5, 84, dtype=np.int32)),
               more=lambda f: (f["materials"]["nd"].__delitem__("81"), f["materials"]["nd"].__delitem__("82")))),
    ("layered_no_layers", "explicit", "invalid", "at least one layer", m_layered(section=dict(thickness=np.zeros(0), materials=np.zeros(0, np.int32)))),
    ("layered_lengths", "explicit", "invalid", "one value per value of 'materials'", m_layered(section=dict(thickness=np.ones(4)))),
    ("layered_thickness_zero", "explicit", "invalid", "thickness must be finite and positive",
     m_layered(section=dict(thickness=np.array([0.1, 0.0, 0.1, 0.1, 0.1])))),
    ("layered_no_material", "explicit", "invalid", "names material 99, which /materials/nd does not have",
     m_layered(section=dict(materials=np.array([81, 82, 99, 82, 81], dtype=np.int32)))),
    ("layered_soil_layer", "explicit", "unsupported", "ElasticIsotropic, PlasticDamageConcrete, SmearedRebar and PlasticSteel as layers",
     m_layered(section=dict(materials=np.array([81, 82, 85, 82, 81], dtype=np.int32)),
               more=lambda f: f["materials"]["nd"].create_group("85").attrs.update({"type": "J2CyclicBoundingSurface", **J2C}))),
    ("layered_33_layers", "explicit", "unsupported", "33 layers",
     m_layered(section=dict(thickness=np.full(33, 0.01), materials=np.full(33, 81, dtype=np.int32)))),
    ("layered_concrete_in_brick", "explicit", "unsupported", "PlasticDamageConcrete)",
     m_layered(more=lambda f: next(g for g in f["elements"].values() if g.attrs["type"] == "stdBrick").attrs.__setitem__("material", np.int32(81)))),
    ("concrete_E", "explicit", "invalid", "must be positive", m_layered(concrete=dict(E=np.float64(0.0)))),
    ("concrete_nu", "explicit", "invalid", "must be in [0, 0.5)", m_layered(concrete=dict(nu=np.float64(-0.1)))),
    ("concrete_rho", "explicit", "invalid", "must be finite and >= 0", m_layered(concrete=dict(rho=np.float64(-1.0)))),
    ("concrete_Kc", "explicit", "invalid", "must be in [2/3, 1]", m_layered(concrete=dict(Kc=np.float64(0.6)))),
    ("concrete_cdf", "explicit", "invalid", "must be finite and >= 0", m_layered(concrete=dict(cdf=np.float64(-0.1)))),
    ("concrete_lch_ref", "explicit", "invalid", "must be finite and positive", m_layered(concrete=dict(lch_ref=np.float64(0.0)))),
    ("concrete_implex", "explicit", "invalid", "implex", m_layered(concrete=dict(implex=np.int32(1)))),
    ("concrete_strain_falls", "explicit", "invalid", "grow from point to point", m_layered(concrete=dict(tension_strain=np.array([1e-4, 5e-4, 5e-4])))),
    ("concrete_stress_negative", "explicit", "invalid", "compression_stress must be finite and not negative",
     m_layered(concrete=dict(compression_stress=np.array([1.5e4, -3.0e4, 6.0e3])))),
    ("concrete_law_lengths", "explicit", "invalid", "one value per value of 'tension_strain'", m_layered(concrete=dict(tension_stress=np.ones(2)))),
    ("concrete_damage", "explicit", "invalid", "must lie between 0 and 1", m_layered(concrete=dict(tension_damage=np.array([0.0, 0.7, 1.1])))),
    ("concrete_damage_lengths", "explicit", "invalid", "one value per value of 'compression_strain'",
     m_layered(concrete=dict(compression_damage=np.zeros(2)))),
    ("concrete_no_strength", "explicit", "invalid", "a strain and a stress above zero", m_layered(concrete=dict(tension_stress=np.zeros(3)))),
    ("concrete_16_points", "explicit", "unsupported", "at most 15 points",
     m_layered(concrete=dict(tension_strain=np.linspace(1e-4, 1e-3, 16), tension_stress=np.full(16, 3.0e3), tension_damage=None))),
    ("rebar_no_steel", "explicit", "invalid", "names uniaxial material 99", m_layered(rebar=dict(uniaxial=np.int32(99)))),
    ("rebar_angle", "explicit", "invalid", "angle", m_layered(rebar=dict(angle=np.float64(np.nan)))),
    ("rebar_rho", "explicit", "invalid", "must be finite and >= 0", m_layered(rebar=dict(rho=np.float64(-1.0)))),
]

# Schema 1.26: the element types Cable and Link, the material PlasticSteel of a layered shell's plates.
LINE_CASES = [
    ("cable", "explicit", "valid", "", m_two_nodes("Cable")),
    ("cable_defaults", "implicit", "valid", "", m_two_nodes("Cable", changes=dict(compression=None, tension=None), ndf=(3, 3, 3))),
    ("cable_one_tension", "explicit", "valid", "", m_two_nodes("Cable", changes=dict(tension=np.array([300.0])))),
    ("cable_forces", "explicit", "valid", "", m_two_nodes("Cable", responses="disp force3D localForce3D")),
    ("cable_in_1_25_file", "explicit", "invalid", "Cable\") was added in schema 1.26", m_two_nodes("Cable", version=[1, 25])),
    ("cable_no_EA", "explicit", "invalid", "attribute 'EA'", m_two_nodes("Cable", changes=dict(EA=None))),
    ("cable_EA", "explicit", "invalid", "EA must be positive", m_two_nodes("Cable", changes=dict(EA=np.float64(0.0)))),
    ("cable_rho", "explicit", "invalid", "rho, the mass per length, must be positive", m_two_nodes("Cable", changes=dict(rho=np.float64(0.0)))),
    ("cable_tension_lengths", "explicit", "invalid", "one value, or one per element", m_two_nodes("Cable", changes=dict(tension=np.ones(3)))),
    ("cable_no_tensions", "explicit", "invalid", "one value, or one per element", m_two_nodes("Cable", changes=dict(tension=np.zeros(0)))),
    ("cable_tension_nan", "explicit", "invalid", "tension", m_two_nodes("Cable", changes=dict(tension=np.array([1.0, np.nan])))),
    ("cable_too_loose", "explicit", "invalid", "EA + tension must be positive", m_two_nodes("Cable", changes=dict(tension=np.array([-2.0e5])))),
    ("cable_no_length", "explicit", "invalid", "Cable element 9402 has no length",
     m_two_nodes("Cable", coords=[[0, 0, 0], [3, 0, 4], [3, 0, 4]])),
    ("cable_mixed_ndf", "explicit", "invalid", "needs 6 DOFs at node 9403", m_two_nodes("Cable", ndf=(6, 6, 3))),
    ("cable_ndf_4", "explicit", "invalid", "its nodes must have 3 or 6 DOFs", m_two_nodes("Cable", ndf=(4, 4, 4))),
    ("cable_unknown_attribute", "explicit", "invalid", "section", m_two_nodes("Cable", changes=dict(section=np.int32(1)))),
    ("cable_missing_node", "explicit", "invalid", "node 9999 does not exist",
     m_two_nodes("Cable", changes=dict(connectivity=np.array([[9401, 9402], [9402, 9999]], dtype=np.int32)))),
    ("link", "explicit", "valid", "", m_two_nodes("Link")),
    ("link_defaults", "implicit", "valid", "", m_two_nodes("Link", changes=dict(x=None, yp=None, position=None))),
    ("link_one_place", "explicit", "valid", "",
     m_two_nodes("Link", coords=[[0, 0, 0]] * 3, ndf=(3, 3, 3), changes=dict(directions=np.array([1, 2, 3], dtype=np.int32)))),
    ("link_in_1_25_file", "explicit", "invalid", "Link\") was added in schema 1.26", m_two_nodes("Link", version=[1, 25])),
    ("link_no_directions", "explicit", "invalid", "at least one direction",
     m_two_nodes("Link", changes=dict(directions=np.zeros(0, np.int32), materials=np.zeros(0, np.int32)))),
    ("link_lengths", "explicit", "invalid", "one value per value of 'directions'",
     m_two_nodes("Link", changes=dict(materials=np.array([91, 92], dtype=np.int32)))),
    ("link_direction_twice", "explicit", "invalid", "direction 3 is given twice",
     m_two_nodes("Link", changes=dict(directions=np.array([1, 3, 3], dtype=np.int32)))),
    ("link_direction_0", "explicit", "invalid", "direction 0 is given twice or is not one",
     m_two_nodes("Link", changes=dict(directions=np.array([0, 3, 6], dtype=np.int32)))),
    ("link_rotation_ndf_3", "explicit", "invalid", "direction 6 is given twice or is not one", m_two_nodes("Link", ndf=(3, 3, 3))),
    ("link_across_ndf_3", "explicit", "invalid", "has a spring across the line between its nodes",
     m_two_nodes("Link", ndf=(3, 3, 3), changes=dict(directions=np.array([1, 2, 3], dtype=np.int32)))),
    ("link_no_material", "explicit", "invalid", "names uniaxial material 99",
     m_two_nodes("Link", changes=dict(materials=np.array([91, 99, 92], dtype=np.int32)))),
    ("link_opens_and_closes", "explicit", "unsupported", "not Elastic, ElasticPP, Steel01, Steel02 or Hardening",
     m_two_nodes("Link", law={"type": "ENT", "E": 1.0e4})),
    ("link_axes_parallel", "explicit", "invalid", "axes x and y are zero or parallel",
     m_two_nodes("Link", changes=dict(yp=np.array([0.0, 0.0, -1.0])))),
    ("link_position", "explicit", "invalid", "position must be between 0 and 1", m_two_nodes("Link", changes=dict(position=np.float64(1.5)))),
    ("steel_plates", "explicit", "valid", "", m_steel()),
    # The steel's tag is the first after the solids' materials: a group without a material must not take it.
    ("steel_plates_and_cable", "explicit", "valid", "", lambda f: (m_steel(tag=85)(f), m_two_nodes("Cable")(f))),
    ("steel_plates_defaults", "explicit", "valid", "", m_steel(steel=dict(Hiso=None, Hkin=None, rho=None))),
    ("steel_plates_in_1_25_file", "explicit", "invalid", "PlasticSteel\") was added in schema 1.26", m_steel(version=[1, 25])),
    ("steel_plates_E", "explicit", "invalid", "must be positive", m_steel(steel=dict(E=0.0))),
    ("steel_plates_nu", "explicit", "invalid", "must be in [0, 0.5)", m_steel(steel=dict(nu=0.5))),
    ("steel_plates_fy", "explicit", "invalid", "must be positive", m_steel(steel=dict(fy=0.0))),
    ("steel_plates_Hiso", "explicit", "invalid", "must not be negative", m_steel(steel=dict(Hiso=-1.0))),
    ("steel_plates_Hkin", "explicit", "invalid", "must not be negative", m_steel(steel=dict(Hkin=-1.0))),
    ("steel_plates_rho", "explicit", "invalid", "must not be negative", m_steel(steel=dict(rho=-1.0))),
    ("steel_in_brick", "explicit", "unsupported", "PlasticSteel)",
     m_steel(more=lambda f: next(g for g in f["elements"].values() if g.attrs["type"] == "stdBrick").attrs.__setitem__("material", np.int32(86)))),
]

# Schema 1.27: the element type NodeContact, EmbeddedNodeContact solved in the step.
SOLVED = {"solved": np.uint8(1)}
CONTACT_CASES = [
    ("node_contact", "explicit", "valid", "", m_node_contact()),
    ("node_contact_defaults", "explicit", "valid", "", m_node_contact(changes=dict(mu=None, gaps=None), ndf=(6, 3, 4))),
    ("node_contact_gravity", "explicit", "valid", "", m_node_contact(process=only_step("gravity"))),
    ("node_contact_static_relaxation", "explicit", "valid", "",
     m_node_contact(process=only_step("static", steps=np.int32(2), solution="relaxation"))),
    ("node_contact_static_newton", "explicit", "unsupported", "a static step solved by Newton",
     m_node_contact(process=only_step("static", steps=np.int32(2)))),
    ("node_contact_implicit_step", "explicit", "unsupported", "an implicit dynamic step",
     m_node_contact(process=only_step("dynamic", final_time=np.float64(1.0), scheme="implicit", dt=np.float64(0.01)))),
    ("node_contact_newmark", "implicit", "unsupported", "contacts solved in the step", m_node_contact()),
    ("node_contact_central_difference", "explicit", "unsupported", "an explicit stage with CentralDifference",
     m_node_contact(process=lambda f: explicit_step(f).attrs.__setitem__("integrator", "CentralDifference"))),
    ("node_contact_in_1_26_file", "explicit", "invalid", "NodeContact\") was added in schema 1.27", m_node_contact(version=[1, 26])),
    ("node_contact_mu", "explicit", "invalid", "'mu' must be finite and >= 0", m_node_contact(changes=dict(mu=np.float64(-0.1)))),
    ("node_contact_no_normals", "explicit", "invalid", "normals", m_node_contact(changes=dict(normals=None))),
    ("node_contact_normals_rows", "explicit", "invalid", "normals must have one row per element",
     m_node_contact(changes=dict(normals=np.array([[1.0, 0.0, 0.0]])))),
    ("node_contact_zero_normal", "explicit", "invalid", "normals: element 9702 has a zero normal",
     m_node_contact(changes=dict(normals=np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])))),
    ("node_contact_gaps_rows", "explicit", "invalid", "gaps must have one value per element", m_node_contact(changes=dict(gaps=np.zeros(1)))),
    ("node_contact_negative_gap", "explicit", "invalid", "a gap must be finite and >= 0",
     m_node_contact(changes=dict(gaps=np.array([0.0, -1.0e-3])))),
    ("node_contact_behind", "explicit", "invalid", "element 9702: its second node lies",
     m_node_contact(changes=dict(gaps=None, normals=np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])))),
    ("node_contact_ndf_2", "explicit", "invalid", "needs 3 DOFs at node 9703", m_node_contact(ndf=(3, 3, 2))),
    ("node_contact_one_node_twice", "explicit", "invalid", "uses a node more than once",
     m_node_contact(changes=dict(connectivity=np.array([[9701, 9701], [9702, 9703]], dtype=np.int32)))),
    ("node_contact_stiffness", "explicit", "invalid", "Kn", m_node_contact(changes=dict(Kn=np.float64(1.0e4)))),
    ("contact_solved", "explicit", "valid", "", m_contact(attrs={**SOLVED, "Kn": None, "Kt": None})),
    ("contact_solved_with_springs", "explicit", "valid", "", m_contact(attrs={**SOLVED, "int_type": np.int32(1)})),
    ("contact_solved_0", "implicit", "valid", "", m_contact(attrs={"solved": np.uint8(0)})),
    ("contact_solved_0_no_Kn", "explicit", "invalid", "Kn", m_contact(attrs={"solved": np.uint8(0), "Kn": None})),
    ("contact_solved_in_1_26_file", "explicit", "invalid", "was added in schema 1.27", m_contact(version=[1, 26], attrs=SOLVED)),
    ("contact_solved_newmark", "implicit", "unsupported", "contacts solved in the step", m_contact(attrs=SOLVED)),
]


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 1
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    write_drm_file(out / "drm_fixture.h5drm")
    write_drm_file(out / "drm_fixture_no_box.h5drm", box=False)
    for name, base, expect, text, mutate in CASES + SOIL_CASES + MATERIAL_1_22_CASES + TETRAHEDRON_CASES + SHELL_CASES + LAYERED_CASES + LINE_CASES + CONTACT_CASES + RECOVERY_CASES + DRM_CASES + UNIFORM_CASES:
        path = out / f"{name}.femorax.h5"
        if base is None:
            path.write_text("this is not an HDF5 file\n")
        else:
            w.write(path, make_example.soil_column(base))
            if mutate is not None:
                with h5py.File(path, "r+") as f:
                    mutate(f)
        rows.append(f"{name}\t{expect}\t{text}\t{path.name}")
    (out / "manifest.tsv").write_text("\n".join(rows) + "\n")
    print(f"{len(rows)} fixtures in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
