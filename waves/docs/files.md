# Files

The Python package writes and reads these files. They are described here for other programs. All files are HDF5, all units SI.

## The job: `femora-waves run job.h5 out.h5`

Axes of the job are x north, y east, z down, with z = 0 at the ground.

| Name | Shape | Meaning |
|---|---|---|
| `/crust/layers` | layers x 6 | thickness, vp, vs, density, Qp, Qs from the ground down; the thickness of the last one is not used |
| `/crust` attribute `reference_frequency` | | frequency at which the wave speeds hold, Hz |
| `/sources/xyz` | n x 3 | north, east, depth of every piece |
| `/sources/moment` | n x 6 | moment tensor xx, yy, zz, xy, xz, yz in N m |
| `/sources/time` | n | start of every piece, s |
| `/sources/rate` | curves x samples | speed of slip over time; the area under each curve is 1 |
| `/sources` attribute `rate_dt` | | time step of the curves, s |
| `/sources/rate_row` | n | which curve every piece follows |
| `/receivers/xyz` | m x 3 | north, east, depth of every point |
| `/receivers/axes`, `/receivers/origin` | 3 x 3, 3 | frame of the results: its x, y, z axes as rows in north, east, down, and its zero point (optional) |
| `/receivers/internal`, `/receivers/spacing` | m or m - 1, 3 | only for a block: 1 for nodes on the inner side of the DRM layer, 0 on the outer side; element sizes. One more point than `internal` is a station of its own |
| `/run` attributes | | `fmax`, `fstop` (Hz), `dt`, `tstart`, `duration` (s), `accuracy`, `velocity` (0 or 1), `opensees` (0 or 1), `tile` (time steps of a tile, see below; 0: none) |

## The result for a block: an H5DRM file

Femora's pattern `model.pattern.h5drm` reads it as it is. `Motions.pattern()` gives the arguments.

| Name | Shape | Meaning |
|---|---|---|
| `/DRM_Data/xyz` | m x 3 | points in the block's own frame: x and y horizontal, z up, zero at the middle of its surface |
| `/DRM_Data/internal` | m | 1 on the inner side of the DRM layer |
| `/DRM_Data/data_location` | m | first row of every point in the motions |
| `/DRM_Data/displacement`, `acceleration`, `velocity` | 3 m x times | rows x, y, z of the first point, then of the second one, ... (velocity on request) |
| `/DRM_Metadata/dt`, `tstart`, `tend` | | time axis, starting at 0 |
| `/DRM_Metadata/start_after_rupture` | | time between the first slip on the fault and the first value of the file, s |
| `/DRM_Metadata/drmbox_xmin`, ... , `h` | | size of the block and element sizes |
| `/DRM_QA_Data` | | the same for one point in the middle of the surface, to check the local model |

A record is one row of the file. For blocks with more than 1 GB per quantity the rows are stored in tiles (HDF5 chunks) of a
few time steps of many points. Every program that reads HDF5 can read them; Femora, which reads a short time of all points
after the other, reads them much faster.

Femora takes the z motion as it is written here, upwards. OpenSees 955ceb0 turns it around when it reads the file; for it,
make the file with `opensees=True`.

## The result for stations

The same without the block's data: `/Stations/xyz`, `/Stations/displacement`, `velocity`, `acceleration`, and `/Metadata`.
