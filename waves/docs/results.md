# Results

All runs of 2026-12-29 on TACC's Vista: one NVIDIA H200 (GH200 node) or 144 Grace cores (two chips), single programs.

## Speed

The case has the size of the one in ShakerMaker's guide (33c0aac, `docs/web/guides/performance.md`): 8,178 points,
32,768 pieces of a fault at 128 depths, points at 14 depths, four layers, 60 s. The places are ours; the guide does not
give them. Times are for the whole job with the file, in seconds.

| | H200, 25 Hz | 144 cores, 25 Hz | 144 cores, 5 Hz |
|---|---|---|---|
| first version | 52.7 | | 45.6 |
| now | 32.3 | 216.9 | 18 to 19.5 |
| of that: waves through the layers | 2.0 | 23.8 | 5.2 to 6.8 |
| sums over wavenumbers | 10.2 | 147.8 | 3.7 |
| adding the sources | 18.4 | 40.8 | 6.8 |

ShakerMaker's guide gives 6.79 h for its first stage (an estimate for one computer, a lower bound) and 13,300 s for the
second stage on four nodes. Another computer, so this is no exact comparison.

What made it faster, each measured on this case:

- points in small patches of neighbours: adding 25.8 to 18.2 s (H200), 21.9 to 6.9 s (144 cores)
- steps of the wavenumber that grow: half as many wavenumbers, sums 21.1 to 18.4 s (H200)
- the sums stored with the distances last, for the filter: 18.4 to 10.2 s (H200)
- memory made once and not for every part: waves 13.4 to 7.4 s (144 cores)
- eight wavenumbers side by side: waves 15.9 to 13.4 s (144 cores)

On NVIDIA cards the matrix products are done by NVIDIA's library cuBLAS. With the plain loop that stands in for it elsewhere
(`-DFW_VENDOR_BLAS=OFF`) the same case at 5 Hz takes 22.1 s instead of 5.6 s: the sums 16.4 s instead of 0.46 s, with the same
motion to 8e-9 of each peak. On processors our own product is used; NVIDIA's library for Grace gave no gain (3.68 against
3.75 s at 5 Hz).

The Alameda example (`examples/`): magnitude 6.8, 10,368 pieces, 11 layers, 2.5 Hz, 45 s.

| Block | Points | Whole job | of that: file |
|---|---|---|---|
| 200 m x 200 m x 24 m, 4 m elements | 7,162 | 1.7 s | 0.05 s |
| the same, 2 m elements | 29,114 | 4.5 s | |
| 2 km x 2 km x 24 m, 4 m elements | 521,962 | 81 s | 46 s for 56 GB |

The disk takes 1.3 to 1.5 GB/s, whatever the program does. A map of the Bay Area with 14,641 stations up to 1 Hz: 0.8 s.

## Correctness

- Exact solution without layers (`tests/test_waves.py`, six points, one at the source's own depth 3.6 km away, one 100 m
  away): within 0.003 % of the peak.
- A second program written only for the tests: 24 points in 9 random crusts (2 to 5 layers, sources also at a layer border):
  median 0.005 %, largest 0.024 % of the peak.
- Digits (`tests/digits.cpp`, against four times as many digits): the pass through the layers is right to 1.5e-13 or better in
  16,324 random cases, with wavenumbers up to 100,000 times larger than those of the waves. The first version, which
  worked with P and SV amplitudes, lost all digits there: at low frequencies and close to a source that gave errors of 1 %
  and more for single wavenumbers, and in one case no number at all.
- The length of the record: 60 s against 240 s differ by 0.02 % of the peak at most.
- Processors against H200: within 0.002 % (300 points of the case above).
- ShakerMaker's stored exact results (its example 17, 597 points in six cases, 2 Hz): median difference 0.10 to 0.13 % of
  the peak. Points at the source's own depth differ by up to 140 %. There SW4's stored results are 5 to 8 % from this
  program and 7 to 109 % from ShakerMaker (crust LOH.1), 8, 23 and 48 % against 62, 58 and 86 % (the layered crust).
- SW4's stored results, 0.1 to 2 Hz: median correlation 0.9997 to 0.9999 (LOH.1), 0.996, 0.92 and 0.95 (layered crust, where
  ShakerMaker differs from SW4 by as much: the soft top layer is coarse in SW4's grid).
  Settled on 2026-12-29 with 3D bricks (below): they converge to this program in that crust too. Moving SW4's upper layer
  border down by half a cell halves its difference.
- Published records, 2026-12-29. LOH.1 and LOH.3 (Day and others 2001): correlation 0.9989 to 0.9995 and 0.9998 to 0.9999.
  The LOH.3 file is 3 to 4 % smaller than this program; SW4's own LOH.3 result agrees with this program's size (0.999).
- A whole fault, SCEC Broadband Platform's test case (Whittier Narrows, M 5.9, 2,500 pieces, 15 layers, damping; five
  stations 31 to 80 km away, 0.05 to 0.8 Hz): correlation 0.9986 to 0.9998, no time shift beyond 0.012 s, size 0.99 to 1.04 (their
  program takes the nearest entry of a table). UCSB's record for another rupture, one station, below 0.5 Hz: correlation 0.993 to
  0.998, size 1.02 to 1.05, after a shift of 1.1 s (their start of time).
- Permanent movement, Okada's (1985) formula, three faults, 441 points each: at most 0.11 % of the largest movement.
- 3D bricks (FemoraX), the source inside the mesh, differences in rms of the displacement; second order, so the last column is the
  limit of ever smaller bricks (Richardson):

| Crust | Bricks | Coarsest | Finest | Limit |
|---|---|---|---|---|
| Bay Area, source 2 km deep, 7 points | 100, 50, 33 m (37 million) | up to 11.5 % | 0.17 to 1.12 % | 0.08 to 0.11 % |
| 12 m of soil of 150 m/s on it, source 400 m deep, 6 points | 20, 10 m (69 million) | 0.27 to 2.0 % | 0.15 to 0.50 % | 0.07 to 0.11 % |
| the crust of the SW4 comparison, 7 points | 100, 50, 33 m (41 million) | 1.6 to 19 % | 0.21 to 2.3 % | 0.11 to 0.31 % |

- Source and receiver exchanged (Betti), seven random pairs in the Bay Area crust: 0.01 to 0.12 % of the peak.

## Against real earthquakes

24 random ruptures (`RandomSlip`, magnitudes 6.0, 6.5 and 7.0 with 8 seeds each, vertical strike-slip faults from 3 km
depth) in the Bay Area crust without soil, 48 stations each beside the fault, 1 to 60 km away, up to 2 Hz. The response spectra
(5 % damping, median over all directions) against the mean of four NGA-West2 models (ASK14, BSSA14, CB14, CY14; package
pygmm 0.8.0) for Vs30 = 500 m/s. Median of simulated over model:

| Magnitude | Distance | 1 s | 2 s | 3 s | 5 s | PGV |
|---|---|---|---|---|---|---|
| 6.0 | up to 3.5 km | 0.92 | 0.78 | 0.79 | 0.77 | 0.84 |
| | 12 to 25 km | 1.10 | 0.97 | 1.17 | 1.36 | 1.11 |
| | 45 to 60 km | 1.65 | 1.15 | 1.40 | 2.19 | 1.41 |
| 6.5 | up to 3.5 km | 1.13 | 0.88 | 0.84 | 0.75 | 1.03 |
| | 12 to 25 km | 1.54 | 1.06 | 1.05 | 1.18 | 1.55 |
| | 45 to 60 km | 2.37 | 1.68 | 1.48 | 1.78 | 1.90 |
| 7.0 | up to 3.5 km | 1.35 | 1.25 | 1.23 | 1.00 | 1.30 |
| | 12 to 25 km | 1.40 | 1.00 | 1.06 | 1.27 | 1.14 |
| | 45 to 60 km | 2.03 | 1.49 | 1.58 | 1.26 | 1.55 |

Nothing was adjusted. The scatter (0.35 to 0.6 in ln) is a little below that of the records (0.7). Beyond about 45 km the motion
is too strong: in perfectly flat layers the waves lose less than in the real crust. PGV holds only what lies below 2 Hz.
Scripts: `examples/records`.

Recorded time histories (2026-12-29). Nine Bay Area earthquakes, M 4.2 to 6.0, with the source that Berkeley publishes for each, its
crust GIL7, its stations and its band (20 to 50 or 20 to 100 s), a time shift per station as Berkeley does: this program explains
80 to 95 % of the recorded motion, Berkeley's own 76 to 93 %. At the 40 stations whose score Berkeley prints the two differ by 1.5 points
in the median, by at most 5 at 35. Berkeley fitted the source to these records, so this is no prediction: it shows equal records.

A prediction: South Napa 2014 (M 6.0) from the slip that the USGS found with GPS and satellites, rupture speed 2.8 km/s and 1 s of slip
assumed. 42 stations within 45 km, 5 to 20 s: the median of the peak speeds is 1.01 of the recorded, two thirds lie between 0.72 and 1.59;
from 2 s on the curves no longer follow.

How fast a wave flat layers can follow, four of the earthquakes, stations up to 120 km, median correlation: 20 to 50 s 0.92 to 0.94, 10
to 20 s 0.84 to 0.86, 5 to 10 s 0.34 to 0.68, 3 to 5 s 0.20 to 0.50, 1 to 3 s 0.07 to 0.35. The size stays between 0.7 and 2.1. So a
computed motion is a realistic one of the right strength, not the record of a certain place.

## A great earthquake: San Andreas 1906

The two sources of USGS Data Series 413 (Aagaard and others 2009; 468 km, slip and start times read from its figure 14, its slip
curve) against the records of four of its teams, who computed them in the 3D model of the Bay Area (2026-12-29). Crust: Franciscan
rock after Brocher (2005, USGS Open-File Report 2005-1317), 1,200 m/s in the top 100 m. 24,000 pieces of 500 m, 124 stations, 200 s, up to
1.2 Hz: 4 s on one H200. Waves slower than 2 s, the 40 stations nearest to the Golden Gate Bridge, median correlation:

| Source | this program with a team | the teams with each other | time shift |
|---|---|---|---|
| Song, M 7.9 | 0.89 to 0.92 | 0.84 to 0.91 | 0.15 to 0.35 s |
| SongMod, M 7.8 | 0.83 to 0.89 | 0.87 to 0.91 | up to 0.15 s |

Peak horizontal speed (SongMod) at the 21 stations within 20 km of the bridge: 1.13 times the teams' mean in the median, the strongest
team also 1.13. What mattered: the crust (with GIL7 the waves came 1 s late), and for SongMod the report's equation 6 (the break
comes up to 1 s earlier where the slip is large): without it the waves add up too neatly (1.19 in place of 1.13, 0.6 s late).

`SanAndreas1906(version=1)` is SongMod with detail for fast waves, ready to use. For the bridge up to 5 Hz it has 474,000 points and
takes 38 s on one H200. Checks (2026-12-29):

- Against the record of the first scripts, which joined two runs: with the same random numbers and the same size in the recipe the
  one run gives the same record (correlation 0.998 to 1.000 in every band up to 5 Hz, strength within 1 %).
- The first scripts took the size of the slip in the crust GIL7 (M 7.74), the package takes it in the crust of the run (M 7.80 in
  Franciscan rock). Below 0.8 Hz nothing changes; between 0.8 and 5 Hz the motion is 7 to 18 % weaker.
- Against the broadband records of Graves at 40 stations, median of versions 1 and 2 (first scripts in brackets): PGA 0.73 (0.77),
  PGV 1.02 (1.04), response spectrum 0.38 (0.45) at 0.2 s, 0.50 (0.56) at 0.3 s, 0.82 (0.88) at 0.5 s, 1.13 (1.30) at 1 s. Waves
  faster than about 2 Hz are too weak: the roughness of the fault is not part of the recipe here.

First scripts, records and sources:
`/work/08189/amnp95/femorax_logs/san_andreas_1906_20261229`. A scenario, not a forecast.

## A real record

The abutment of the Golden Gate Bridge in 1989 (Loma Prieta, USGS station 1678), read by `Motion.from_record` from the three files with
the acceleration: the velocity is within 0.2 % of the peak of the USGS's own velocity files, the displacement within 1 % (horizontal)
and 3 % (vertical). The files say that nothing slower than 4 s is left in the record; `spectrum` warns when a period is longer.

## In Femora

Flat ground inside a block has to move as this program says for the same place. Largest difference at six places, in % of
the peak there; absorbing layers with mass damping, uniform damping 2.5 % in the soil, FemoraX on the H200.

| Block | Elements | Displacement |
|---|---|---|
| two stiff layers, 200 m x 160 m x 40 m, 4 Hz | 5 m | 0.02 to 0.06 |
| the same | 2.5 m | 0.02 to 0.08 |
| Alameda, 200 m, 2.5 Hz | 4 m | 0.5 to 1.2 |
| the same | 2 m | 0.12 to 0.27 |
| Alameda, 2 km, 2.5 Hz | 4 m | 0.4 to 1.3 |

The 2 km block has 4.3 million elements; its 45 s of shaking took 384 s on one H200 (21,470 steps).

The difference falls with the square of the element size: it is the local model's mesh.

The same check with OpenSees 955ceb0 as the solver, on a file made with `opensees=True`: a block of 40 m x 40 m x 24 m of the
three upper Alameda layers without damping, 4 m elements, a point source 5.4 km away, Newmark with 0.01 s. The displacement at
four places in the block is within 1.0 % of this program's in all three directions.

## Found in FemoraX on the way (nothing changed there)

1. PML elements became unstable beside the soft layered soil of Alameda: with vp = 1450 m/s in a mud of vs = 100 m/s the
   motion grows 30 to 60 times per second, with 400 m/s about 1.7 times per second. The same with half the step and
   without the soil's damping. Files: `/scratch/08189/amnp95/waves/alameda/try`.
2. The motions of an H5DRM file are joined by straight lines. The corners excite single elements: the recorded
   acceleration shows a buzz that falls with the square of the file's time step. A cubic interpolation would remove it, and
   the file could have 5 to 8 times fewer time steps.
3. A file with every record in one piece is read very slowly for large blocks (a window of 10 time steps of 1.5 million
   rows): 100 minutes for the 2 km block, 6 minutes with the tiles this program writes now. The reading uses one thread.
