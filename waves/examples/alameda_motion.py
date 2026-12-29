"""An earthquake near Alameda, California, as the input of a local model: a made-up example, not a forecast.

What is taken from publications:
  - the deep crust: GIL7 of the U.S. Geological Survey, see Crust.bay_area
  - the size of the earthquake: Aagaard and others (2009, https://www.osti.gov/biblio/950062) use a rupture 54 km long
    for a magnitude of 6.76 on the southern Hayward Fault
  - the thickness of the soil layers under the former Naval Air Station: 1 to 13.5 m of fill, 1 to 15.5 m of soft bay mud
    and 55 to 130 m of stiff clay and sand over rock (U.S. Geological Survey, Open-File Report 92-287)
What is assumed:
  - a straight, vertical fault through Berkeley and Fremont, read from a map, from 3 to 15 km deep
  - the wave speeds, densities and damping of the soil layers. Water would make vp about 1500 m/s; the absorbing
    layers of the local model become unstable with such soil under a soft mud (tested: vp / vs = 14.5), so vp is smaller
"""

import sys

import femora_waves as fw

size = float(sys.argv[1])  # length of the block's sides in m
folder = sys.argv[2]
element = float(sys.argv[3])  # element size in m: 4 or 2
fmax = 2.5  # the softest layer has a wave length of 40 m at this frequency: ten elements

soil = [
    # thickness, vp, vs, density, Qp, Qs
    (4.0, 400.0, 180.0, 1800.0, 20.0, 20.0),  # fill
    (8.0, 400.0, 100.0, 1600.0, 20.0, 20.0),  # soft bay mud
    (48.0, 1000.0, 300.0, 1900.0, 20.0, 20.0),  # stiff sand and clay
    (40.0, 1300.0, 400.0, 2000.0, 20.0, 20.0),  # old bay clay
]
crust = fw.Crust.bay_area().with_soil(soil, name="Alameda")
print(crust)

berkeley = fw.Place(37.871, -122.251)  # north and east are counted from here
fault_middle = berkeley.north_east(37.673, -122.072)
site = berkeley.north_east(37.785, -122.310)

fault = fw.Fault(magnitude=6.8, center=fault_middle, strike=144.0, dip=90.0, rake=180.0, top=3000.0, length=54000.0, bottom=15000.0, spacing=fw.Fault.spacing_for(fmax, crust, 3000.0))
quake = fault.rupture(crust, seed=1, hypocenter=(0.25, 0.6))
print(quake)

block = fw.Block(size=(size, size, 24.0), spacing=element, center=site, heading=90.0)
motions = fw.simulate(crust, quake, block, fmax=fmax, duration=45.0, output=f"{folder}/alameda_{size:g}_{element:g}.h5drm", velocity=False)
print(f"{len(block)} points around the block, {motions.time[0]:.2f} to {motions.time[-1]:.2f} s, step {motions.step} s, start {motions.after_rupture:.2f} s after the rupture")

# The motion at some places inside the block, to compare with the local model.
half = size / 2
inside = [(0.0, 0.0, 0.0), (0.6 * half, 0.4 * half, 0.0), (-0.6 * half, 0.4 * half, 0.0), (0.0, -0.6 * half, 0.0), (0.0, 0.0, -4.0), (0.6 * half, 0.4 * half, -12.0)]
inside = [(round(x / 4) * 4, round(y / 4) * 4, z) for x, y, z in inside]
fw.simulate(crust, quake, fw.Stations(inside, center=site, heading=90.0), fmax=fmax, duration=45.0, step=motions.step, start=motions.after_rupture, output=f"{folder}/alameda_{size:g}_{element:g}_inside.h5", verbose=False)
