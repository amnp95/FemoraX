#!/usr/bin/env python3
"""Femora's shells and tetrahedra (model.element.shell, .tetrahedron, model.meshpart.surface) in FemoraX.

    shell_house.py <femorax> <work dir>

1. A small house: a reinforced concrete wall of quads and one of triangles carry an elastic slab, beside a block of 4-node and
   one of 10-node tetrahedra. The model file that Femora writes against the one converted from Femora's Tcl: the same nodes,
   elements, materials and sections, the numbers to the last digit. The house at rest under its weight, then shaken explicitly
   until the walls crack: it runs, and the walls keep standing.
2. Against theory: columns of both tetrahedra between rollers settle under their weight by rho g H^2 / (2 M); simply supported
   square slabs of both shells bend under an even load as Mindlin's plate.

Exit 77 (skipped) when the femora package has no shells.
"""
import math
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

import h5py
import numpy as np

G = 9.81
ok = True


def report(what, value, bound):
    global ok
    good = bool(value <= bound)
    ok &= good
    print(f"== {what}: {value:.1e} (bound {bound:g}){'' if good else ' FAILED'}")


def assemble(model):
    model.assembler.create_section(meshparts=list(model.meshpart.get_all()), num_partitions=0, merge_points=True)
    model.assembler.assemble(merge_points=True, progress_callback=lambda *_: None)
    return np.asarray(model.assembled_mesh.points)


def house(work):
    model = Model(model_name="house", model_path=str(work))
    steel = model.material.uniaxial.steel02(user_name="B420", Fy=4.2e5, E0=2.0e8, b=0.01)
    vertical = model.material.nd.smeared_rebar(user_name="vertical", material=steel, angle=90.0)
    horizontal = model.material.nd.smeared_rebar(user_name="horizontal", material=steel, angle=0.0)
    concrete = model.material.nd.plastic_damage_concrete(
        user_name="C30", E=3.0e7, nu=0.2, rho=2.4, fc=3.0e4, MPa=1000.0, mm=0.001
    )
    soil = model.material.nd.elastic_isotropic(user_name="soil", E=5.0e4, nu=0.3, rho=1.8)
    bars = [(vertical, 0.0005), (horizontal, 0.0005)]
    wall = model.section.shell.layered(
        user_name="wall", layers=[(concrete, 0.03), *bars, (concrete, 0.045), (concrete, 0.045), *bars, (concrete, 0.03)]
    )
    slab = model.section.shell.elastic_membrane_plate(user_name="slab", E=3.0e7, nu=0.2, h=0.2, rho=2.4, Ep_mod=0.35)
    shell, surface = model.element.shell, model.meshpart.surface
    surface.rectangle(
        user_name="long wall", element=shell.four_node(ndof=6, section=wall, local_axis=[1.0, 0.0, 0.0]),
        origin=[0.0, 0.0, 0.0], edge_1=[2.0, 0.0, 0.0], edge_2=[0.0, 0.0, 3.0], n_1=4, n_2=6,
    )
    surface.rectangle(
        user_name="cross wall", element=shell.three_node(ndof=6, section=wall, local_axis=[0.0, 1.0, 0.0]),
        origin=[0.0, 0.0, 0.0], edge_1=[0.0, 2.0, 0.0], edge_2=[0.0, 0.0, 3.0], n_1=4, n_2=6,
    )
    surface.rectangle(
        user_name="slab", element=shell.four_node(ndof=6, section=slab),
        origin=[0.0, 0.0, 3.0], edge_1=[2.0, 0.0, 0.0], edge_2=[0.0, 2.0, 0.0], n_1=4, n_2=4,
    )
    for name, factory, x in (("linear block", "four_node", 4.0), ("quadratic block", "ten_node", 8.0)):
        model.meshpart.volume.uniform_rectangular_grid(
            user_name=name, element=getattr(model.element.tetrahedron, factory)(ndof=3, material=soil, b3=-1.8 * G),
            x_min=x, x_max=x + 2.0, y_min=0.0, y_max=2.0, z_min=-4.0, z_max=-1.0, nx=2, ny=2, nz=3,
        )
    model.mass.meshpart.add_all("slab", [0.2, 0.2, 0.2, 0.0, 0.0, 0.0])
    points = assemble(model)
    model.constraint.sp.fix_z(zCoordinate=0.0, dofs=[1, 1, 1, 1, 1, 1], tol=1.0e-6)
    model.constraint.sp.fix_z(zCoordinate=-4.0, dofs=[1, 1, 1], tol=1.0e-6)
    weight = model.pattern.plain(time_series=model.time_series.linear())
    for node in np.flatnonzero(points[:, 2] > 3.0 - 1.0e-6) + 1:
        weight.add_load.node(node_tag=int(node), values=[0.0, 0.0, -0.2 * G, 0.0, 0.0, 0.0])
    dt, end = 0.002, 0.4
    motion = [5.0 * math.sin(math.pi * i * dt / end) * math.sin(10.0 * math.pi * i * dt) for i in range(201)]
    shaking = model.pattern.uniform_excitation(dof=1, time_series=model.time_series.path(dt=dt, values=motion))
    model.process.add_step(weight, "Weight")
    model.process.add_step(model.analysis.gravity(), "At rest")
    model.process.add_step(model.recorder.vtkhdf(file_base_name="house.vtkhdf", resp_types=["disp", "shellForce8"], delta_t=dt))
    model.process.add_step(shaking, "Shaking")
    model.process.add_step(model.analysis.dynamic(final_time=end), "Shake")
    model.export(str(work / "direct.femorax.h5"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the Tcl leaves shellForce8 out
        model.export_to_tcl(str(work / "house.tcl"))
    subprocess.run([sys.executable, str(CONVERT), "house.tcl", "converted.femorax.h5"], cwd=work, check=True,
                   stdout=subprocess.DEVNULL)
    compare_files(work / "direct.femorax.h5", work / "converted.femorax.h5")
    run(work, "direct.femorax.h5")
    with h5py.File(work / "house0.vtkhdf") as f:
        f = f["VTKHDF"]
        x = f["Points"][()]
        u = f["PointData/displacement"][()].reshape(-1, len(x), 3)
        n = f["CellData/shellForce8"][()].reshape(len(u), -1, 8)
    walls = (x[:, 0] < 3.0) & (x[:, 2] < 2.99)
    # The tensile strength over the wall's thickness, the most its concrete can carry.
    strength = 0.3 * 30.0 ** (2.0 / 3.0) * 1000.0 * 0.15
    print(f"   the walls move by up to {np.abs(u[:, walls]).max():.4f} m, their largest membrane force {n[..., :3].max() / strength:.2f} "
          "of the uncracked concrete's strength")
    report("the shaken walls' largest displacement over their height", np.abs(u[:, walls]).max() / 3.0, 0.02)


def compare_files(a, b):
    def components(group):
        return {tag: (dict(g.attrs), {k: v[()] for k, v in g.items() if isinstance(v, h5py.Dataset)}) for tag, g in group.items()}

    differences, numbers = [], 0
    with h5py.File(a) as fa, h5py.File(b) as fb:
        for path in ("materials/nd", "materials/uniaxial", "sections"):
            one, two = components(fa[path]), components(fb[path])
            if one.keys() != two.keys():
                differences.append(path)
                continue
            for tag in one:
                for x, y in zip(one[tag], two[tag]):
                    for key in (x.keys() | y.keys()) - {"femora_name", "femora_tag"}:
                        numbers += 1
                        if key not in x or key not in y or not np.array_equal(x[key], y[key]):
                            differences.append(f"{path}/{tag} {key}")
        elements = []
        for f in (fa, fb):
            elements.append({})
            for g in f["elements"].values():
                about = tuple(g.attrs.get(k) for k in ("type", "section", "material"))
                about += tuple(tuple(np.ravel(g.attrs.get(k, ()))) for k in ("local_axis", "body_force"))
                for tag, nodes in zip(g["tags"][()], g["connectivity"][()]):
                    elements[-1][int(tag)] = about + tuple(nodes)
        if elements[0] != elements[1]:
            differences.append("elements")
        where = [dict(zip(f["nodes/tags"][()], map(tuple, f["nodes/coords"][()]))) for f in (fa, fb)]
        moved = max(np.abs(np.subtract(where[0][t], where[1][t])).max() for t in where[0]) if where[0].keys() == where[1].keys() else 1.0
    print(f"   {len(elements[0])} elements and {numbers} values of materials and sections compared")
    report(f"the model file against the converted Tcl: differences {differences[:5]}", len(differences), 0)
    report("the nodes' places", moved, 1e-5)  # Femora's Tcl writes coordinates with fewer digits


def run(work, name):
    done = subprocess.run([FX, "check", name], cwd=work, capture_output=True, text=True)
    if done.returncode == 0:
        done = subprocess.run([FX, "run", name], cwd=work, capture_output=True, text=True)
    if done.returncode:
        sys.exit(f"{work / name}: exit {done.returncode}\n{done.stdout[-3000:]}\n{done.stderr[-3000:]}")


def last_displacements(path):
    with h5py.File(path) as f:
        f = f["VTKHDF"]
        x = f["Points"][()]
        return x, f["PointData/displacement"][()].reshape(-1, len(x), 3)[-1]


def column(work, factory, bound):
    work.mkdir()
    model = Model(model_name="column", model_path=str(work))
    E, nu, rho, H = 5.0e4, 0.3, 1.8, 6.0
    soil = model.material.nd.elastic_isotropic(user_name="soil", E=E, nu=nu, rho=rho)
    model.meshpart.volume.uniform_rectangular_grid(
        user_name="column", element=getattr(model.element.tetrahedron, factory)(ndof=3, material=soil, b3=-rho * G),
        x_min=0.0, x_max=2.0, y_min=0.0, y_max=2.0, z_min=-H, z_max=0.0, nx=2, ny=2, nz=6,
    )
    assemble(model)
    fix = model.constraint.sp
    fix.fix_macro_x_min([1, 0, 0]), fix.fix_macro_x_max([1, 0, 0]), fix.fix_macro_y_min([0, 1, 0]), fix.fix_macro_y_max([0, 1, 0])
    fix.fix_macro_z_min([1, 1, 1])
    model.process.add_step(model.recorder.vtkhdf(file_base_name="column.vtkhdf", resp_types=["disp"]))
    model.process.add_step(model.analysis.gravity(tolerance=1.0e-8))
    model.export(str(work / "m.femorax.h5"))
    run(work, "m.femorax.h5")
    x, u = last_displacements(work / "column0.vtkhdf")
    M = E * (1.0 - nu) / ((1.0 + nu) * (1.0 - 2.0 * nu))
    exact = -rho * G / M * (0.5 * H * H - 0.5 * x[:, 2] ** 2)
    report(f"a column of {factory} tetrahedra under its weight, error over the settlement", np.abs(u[:, 2] - exact).max() / -exact.min(), bound)


def plate(work, factory, n=16):
    work.mkdir()
    model = Model(model_name="plate", model_path=str(work))
    E, nu, h, a, q = 3.0e7, 0.2, 0.2, 4.0, 10.0
    section = model.section.shell.elastic_membrane_plate(user_name="slab", E=E, nu=nu, h=h, rho=2.4)
    model.meshpart.surface.rectangle(
        user_name="slab", element=getattr(model.element.shell, factory)(ndof=6, section=section),
        origin=[0.0, 0.0, 0.0], edge_1=[a, 0.0, 0.0], edge_2=[0.0, a, 0.0], n_1=n, n_2=n,
    )
    points = assemble(model)
    along_x, along_y = [1, 1, 1, 0, 1, 1], [1, 1, 1, 1, 0, 1]  # no deflection, no rotation along the edge's normal
    fix = model.constraint.sp
    load = model.pattern.plain(time_series=model.time_series.linear())
    for node, (x, y, _) in enumerate(points, start=1):
        on_x, on_y = min(x, a - x) < 1e-6, min(y, a - y) < 1e-6
        if on_x or on_y:
            fix.fix(node, [int(i or j) for i, j in zip(along_y if on_x else [0] * 6, along_x if on_y else [0] * 6)])
        share = (0.5 if on_x else 1.0) * (0.5 if on_y else 1.0)
        load.add_load.node(node_tag=node, values=[0.0, 0.0, -q * share * (a / n) ** 2, 0.0, 0.0, 0.0])
    model.process.add_step(model.recorder.vtkhdf(file_base_name="plate.vtkhdf", resp_types=["disp"]))
    model.process.add_step(load)
    model.process.add_step(model.analysis.static(steps=1))
    model.export(str(work / "m.femorax.h5"))
    run(work, "m.femorax.h5")
    _, u = last_displacements(work / "plate0.vtkhdf")
    D, shear = E * h**3 / (12.0 * (1.0 - nu * nu)), 5.0 / 6.0 * E / (2.0 * (1.0 + nu)) * h
    w = 0.0
    for m in range(1, 60, 2):  # Navier's series with Mindlin's shear part
        for k in range(1, 60, 2):
            s = (m * m + k * k) * (math.pi / a) ** 2
            w += 16.0 * q / (math.pi**2 * m * k) * (-1) ** ((m + k) // 2 - 1) * (1.0 / (D * s * s) + 1.0 / (shear * s))
    report(f"a slab of {factory} shells, its middle's deflection {-u[:, 2].min():.6f} against Mindlin's {w:.6f}", abs(-u[:, 2].min() - w) / w, 0.01)


if __name__ == "__main__":
    from femora.core.model import Model

    if not hasattr(Model().element, "shell"):
        print("the femora package has no shells: skipped")
        sys.exit(77)
    FX, WORK = str(Path(sys.argv[1]).resolve()), Path(sys.argv[2]).resolve()
    CONVERT = Path(__file__).resolve().parent.parent / "femora_example/tcl_to_femorax.py"
    shutil.rmtree(WORK, ignore_errors=True)
    WORK.mkdir(parents=True)
    column(WORK / "column4", "four_node", 0.1)
    column(WORK / "column10", "ten_node", 1e-6)
    plate(WORK / "plate4", "four_node")
    plate(WORK / "plate3", "three_node")
    (WORK / "house").mkdir()
    house(WORK / "house")
    sys.exit(0 if ok else 1)
