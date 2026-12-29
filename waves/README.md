# FemoraWaves

Earthquake motions for local models of the ground: from a fault to the block of soil under a structure, in seconds to
minutes, on a graphics card or on processors.

A local model in Femora (soil, foundations, buildings) needs the motion of the ground all around it, at every node of the
layer where the waves come in (Domain Reduction Method, DRM). FemoraWaves computes it from an earthquake on a fault in a
crust of flat layers and writes the H5DRM file that Femora reads.

```python
import femora_waves as fw

crust = fw.Crust.bay_area().with_soil([(12.0, 400.0, 150.0, 1700.0, 20.0, 20.0)], name="My site")

place = fw.Place(37.871, -122.251)  # zero point of north and east
fault = fw.Fault(magnitude=6.8, center=place.north_east(37.673, -122.072), strike=144.0, dip=90.0, rake=180.0,
                 top=3000.0, length=54000.0, spacing=fw.Fault.spacing_for(2.5, crust, 3000.0))
quake = fault.rupture(crust, seed=1)

block = fw.Block(size=(200.0, 200.0, 24.0), spacing=4.0, center=place.north_east(37.785, -122.310), heading=90.0)
motions = fw.simulate(crust, quake, block, fmax=2.5, duration=45.0, output="site.h5drm")

# In Femora:  wave = model.pattern.h5drm(**motions.pattern())
```

What it takes:

- a crust of flat layers (`Crust`, from a list or a text file; `Crust.bay_area()` is included)
- an earthquake: a random rupture made from a magnitude (`Fault.rupture`, the published recipe of Graves and Pitarka 2016),
  a file in the Standard Rupture Format (`Rupture.from_srf`), a single point (`Rupture.point`), or your own pieces
- where the motion is wanted: `Block` for a local model, `Stations` for single points

## Building

It needs CMake, a C++20 compiler, HDF5 and, for a graphics card, CUDA. Kokkos comes with it.

```
cmake --preset cpu      # or vista-cpu, vista-cuda on TACC's Vista: scripts/build.sh vista-cuda
cmake --build --preset cpu
pip install -e .        # the Python part
python -m pytest tests
```

`femora_waves` finds the program in `build/`; `FEMORA_WAVES_PROGRAM` names another one.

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
