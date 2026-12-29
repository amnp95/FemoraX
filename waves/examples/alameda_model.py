"""The local model at Alameda in Femora: the soil block that takes the motion of alameda_motion.py."""

import os
import sys

import femora as fm
import h5py
import numpy as np

size = float(sys.argv[1])
folder = sys.argv[2]
element = float(sys.argv[3])  # element size in m: 4 or 2
half = size / 2
cells = round(size / element)
os.makedirs(f"{folder}/femora_{size:g}_{element:g}", exist_ok=True)
os.chdir(f"{folder}/femora_{size:g}_{element:g}")

model = fm.Model(model_name="alameda")


# The soil's damping: 2.5 % at all frequencies of the motion (Q = 20), the same as in alameda_motion.py.
damping = model.damping.uniform(dampingRatio=0.025, freql=0.1, freq2=10.0)
region = model.region.element(user_name="soil", damping=damping)


def soil(name, vp, vs, density):
    """Create an elastic soil from its wave speeds."""
    shear = density * vs**2
    poisson = (vp**2 - 2 * vs**2) / (2 * (vp**2 - vs**2))
    material = model.material.nd.elastic_isotropic(user_name=name, E=2 * shear * (1 + poisson), nu=poisson, rho=density)
    return model.element.brick.std(ndof=3, material=material, lumped=True)


fill = soil("fill", 400.0, 180.0, 1800.0)
mud = soil("mud", 400.0, 100.0, 1600.0)
stiff = soil("stiff", 1000.0, 300.0, 1900.0)

model.meshpart.volume.uniform_rectangular_grid(user_name="fill", element=fill, x_min=-half, x_max=half, nx=cells, region=region, y_min=-half, y_max=half, ny=cells, z_min=-4.0, z_max=0.0, nz=round(4 / element))
model.meshpart.volume.uniform_rectangular_grid(user_name="mud", element=mud, x_min=-half, x_max=half, nx=cells, region=region, y_min=-half, y_max=half, ny=cells, z_min=-12.0, z_max=-4.0, nz=round(8 / element))
model.meshpart.volume.uniform_rectangular_grid(user_name="stiff", element=stiff, x_min=-half, x_max=half, nx=cells, region=region, y_min=-half, y_max=half, ny=cells, z_min=-24.0, z_max=-12.0, nz=round(12 / element))
model.assembler.create_section(meshparts=["fill", "mud", "stiff"])
model.interface.boundary.absorber(num_layers=round(40 / element), num_partitions=0, partition_algo="kd-tree", geometry="Rectangular", boundary_type="Rayleigh", rayleigh_damping=0.95, match_damping=False)
model.assembler.assemble(progress_callback=lambda *_: None)

# Damping of the layers around the block. It slows the motion itself and not the strain (alphaM only), which leaves the
# time step of the explicit run as large as the soil allows. (Femora's PML elements became unstable beside this soft,
# layered soil.)
layers = model.region.element(user_name="layers", damping=model.damping.rayleigh(alphaM=10.0))
mesh = model.assembled_mesh
mesh.cell_data["Region"][mesh.cell_data["Region"] != region.tag] = layers.tag

model.constraint.sp.fix_macro_x_min(dofs=[1, 1, 1], tol=0.01)
model.constraint.sp.fix_macro_x_max(dofs=[1, 1, 1], tol=0.01)
model.constraint.sp.fix_macro_y_min(dofs=[1, 1, 1], tol=0.01)
model.constraint.sp.fix_macro_y_max(dofs=[1, 1, 1], tol=0.01)
model.constraint.sp.fix_macro_z_min(dofs=[1, 1, 1], tol=0.01)

wave = model.pattern.h5drm(filepath=f"{folder}/alameda_{size:g}_{element:g}.h5drm", factor=1.0, crd_scale=1.0, distance_tolerance=0.01, do_coordinate_transformation=0, transform_matrix=[1, 0, 0, 0, 1, 0, 0, 0, 1], origin=[0, 0, 0])

# Record the places where alameda_motion.py computed the motion inside the block.
with h5py.File(f"{folder}/alameda_{size:g}_{element:g}_inside.h5") as file:
    places = file["Stations/xyz"][:]
    expected = {"displacement": file["Stations/displacement"][:], "acceleration": file["Stations/acceleration"][:]}
    step = float(file["Metadata/dt"][()])
tags = [int(mesh.find_closest_point(place)) + 1 for place in places]
stations = model.recorder.vtkhdf(name="stations", resp_types=["disp", "accel"], delta_t=0.02, nodes=tags)

model.process.add_step(wave, "earthquake")
model.process.add_step(stations, "record")
model.process.add_step(model.analysis.dynamic(final_time=44.9), "shake")
results = model.run()

# How far is the local model from the motion that went in?
with results.open() as run:
    time = np.asarray(run.times)
    for name in ("displacement", "acceleration"):
        for i, place in enumerate(places):
            node = run.nearest_point(tuple(place), tolerance=0.01)
            local = np.stack([np.asarray(run.point_history(name, node, component=c)) for c in "xyz"])
            wanted = np.stack([np.interp(time, np.arange(expected[name].shape[1]) * step, v) for v in expected[name][3 * i : 3 * i + 3]])
            print(f"RESULT {size:g} m, elements of {element:g} m, {name} at {place}: largest difference {100 * np.abs(local - wanted).max() / np.abs(wanted).max():.2f} % of the peak {np.abs(wanted).max():.3f}")
