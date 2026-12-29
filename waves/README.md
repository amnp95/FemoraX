# FemoraWaves

Earthquake motions for local models of the ground: from a fault to the block of soil under a structure, in seconds to
minutes, on a graphics card or on processors.

A local model in Femora (soil, foundations, buildings) needs the motion of the ground all around it, at every node of the
layer where the waves come in (Domain Reduction Method, DRM). FemoraWaves computes it from an earthquake on a fault in a
crust of flat layers and writes the H5DRM file that Femora reads.

```python
from femora import waves as fw

crust = fw.Crust.bay_area().with_soil([(12.0, 400.0, 150.0, 1700.0, 20.0, 20.0)], name="My site")

fault = fw.Fault.straight(center=(37.67, -122.07), direction=144.0, length=54000.0, top=3000.0)  # a made-up plane
quake = fw.Earthquake(fault, fw.RandomSlip(magnitude=6.8, seed=1))

block = fw.Block(size=(200.0, 200.0, 24.0), spacing=4.0, center=(37.785, -122.310), heading=90.0)
motions = fw.simulate(crust, quake, block, fmax=2.5, duration=45.0, output="site.h5drm")

# In Femora:  wave = model.pattern.h5drm(**motions.pattern())
```

What it takes:

- a crust of flat layers (`Crust`, from a list, a text file or a formula; `Crust.bay_area()` is included)
- an earthquake (`Earthquake`): where the ground breaks (`Fault`, a line on the map and a wall below it), how it breaks, and
  where the break starts. How it breaks is random (`RandomSlip`, the published recipe of Graves and Pitarka 2016) or
  published (`SlipTable`). Also: a single point (`Earthquake.point`), a file in the Standard Rupture Format
  (`Earthquake.from_srf`), or your own pieces (`Rupture`)
- where the motion is wanted: `Block` for a local model, `Stations` for single points, or a list of them

The result is a `Motion`: `read`, `turned` (other directions), `filtered`, `scaled` and `spectrum` work on it.
`Motion.from_record` reads a real record (USGS `.smc`, PEER `.at2`, or two columns) into the same kind of object.

Earthquakes can be added, `first + second.delayed(8.0)`, and `SanAndreas1906()` is ready to use. All places are latitude and
longitude, or m north and east with `in_meters=True`. The software chooses how fine the fault is cut.

## Building

It needs CMake, a C++20 compiler, HDF5 and, for a graphics card, CUDA. Kokkos comes with it.

```
cmake --preset cpu      # or vista-cpu, vista-cuda on TACC's Vista: scripts/build.sh vista-cuda
cmake --build --preset cpu
FEMORA_SRC=../../Femora/src python -m pytest tests
```

The Python part, which describes the earthquake and reads the results, belongs to Femora: `femora.waves`. It finds this
program where Femora's solver is installed, or in the folder `waves/build` of a FemoraX clone beside Femora's;
`FEMORA_WAVES_PROGRAM` names another one, or another build folder.

## Speed

See `docs/results.md`. The documented test case of ShakerMaker (8,178 points, 32,768 pieces of a fault, 25 Hz, 60 s) takes
32 s on one NVIDIA H200.

## How well it is checked

- against the exact solution of a medium without layers: within 0.06 % of the peak
- against a second, slow program written only for the tests: within 0.03 % in random crusts
- against real earthquakes: 24 random ruptures give 0.75 to 1.75 times the median of four published models of recorded
  shaking (NGA-West2), up to 45 km from the fault and for periods of 1 to 5 s
- against stored results of ShakerMaker and of SW4 (`docs/results.md`)
- in Femora: flat ground inside the block moves as this program says; 0.27 % of the peak displacement with 2 m elements
- graphics card and processors give the same motion

## Limits

- The layers are flat and endless. Basins and hills belong into the local model.
- The random rupture has no roughness of the fault, which its authors add for high frequencies.
- See `docs/method.md` for the method and `docs/files.md` for the files.

## License

Apache License 2.0 (`LICENSE`). FemoraWaves is a program of its own in FemoraX's repository: it contains no code from OpenSees,
and FemoraX's own terms (`../COPYRIGHT`) do not apply to this folder.
