# How FemoraWaves works

The program computes how the ground moves when many small pieces of a fault slip in a crust of flat layers. It does so for
many points at once: usually the nodes around a block of ground, whose motion is the input of a local model in Femora
(Domain Reduction Method, DRM).

The physics is the usual one of layered media, exact up to the numerical settings. What is new is the order of the work:
all depths are solved together, everything heavy is a matrix product, and each pair of a source and a point reads a small
table. That is what graphics cards are good at. The same code runs on processors.

## One layer

Every motion in a layered medium is a sum over frequencies and over horizontal wavenumbers k. For one frequency and one k
there are only plane waves in each layer: P and SV waves going down and up, and SH waves apart from them.

The time factor is exp(i w t) with a slightly complex frequency, w = 2 pi f - i s. The imaginary part makes the result fade
as exp(-s t). It is taken out at the end, and it makes waves that arrive after the end of the time axis harmless.

The vertical wavenumbers are g with g^2 = k^2 - (w/vp)^2 and n with n^2 = k^2 - (w/vs)^2. Damping makes vp and vs complex:
v(w) = v (1 + ln(i w / w_ref) / (pi Q)), which keeps Q the same at all frequencies.

At a border between two materials, the motion and the stress on both sides are equal. For flat borders the four conditions
of the P and SV waves split into two pairs: one pair needs only the sum of the up and down going waves, the other only their
difference. `layer.hpp` uses this: crossing a border is two products with 2 x 2 matrices.

At low frequencies and large wavenumbers, k much larger than w/vs, the P and the SV wave become the same shape. A program
that works with their two amplitudes then loses all digits. This one works with two other shapes: the P wave, and the
difference SV - P divided by (w/vs)^2. They stay different down to frequency zero, where they are the two static solutions of
the layer. With them the pass through the layers keeps 13 digits or more, up to wavenumbers 100,000 times larger than those
of the waves (`tests/digits.cpp`).

## All depths in two passes

For one frequency and one k, `sweep.hpp` goes through all layers twice.

1. Up from the bottom. It keeps the reflection of everything below: how much of a wave going down comes back up.
2. Down from the ground. It keeps the reflection of everything above, and at every source depth it puts the source between
   the two.

On the way both passes carry along what each receiver depth feels per unit wave. After the two passes the motion is known
at every receiver depth from every source depth. The cost grows with the number of layers and depths, not with the number
of points or fault pieces. All factors that appear are exp(-g h) with a positive real part, so nothing can overflow at
high frequencies.

On a processor, eight wavenumbers go through the layers side by side in the vector units (`pack.hpp`).

## From a fault to points

`Fault` is a line on the map and a wall below it, `RandomSlip` or `SlipTable` says how every part of it slips, and `Earthquake`
cuts the wall into cells. Each cell becomes one point that sends out waves.

- Size of the cells: the front of the break must cross a cell in less than half a period of the fastest wanted wave. Farther
  than 100 km from every point of the motion, four cells become one.
- The direction of the wall at a place is that of the line between the places 1.5 km before and after it.
- A published slip is smooth and gives too little fast shaking. With `detail_seed`, slip patches and start times that the table
  is too coarse to show are added, and each cell slips along a curve made of two: waves slower than `detail_above` come from the
  published curve, faster ones from the quick start of Graves and Pitarka's. The two shares, 1 / (1 + (f / f0)^8) and the rest,
  add up to 1 at every frequency and do not shift the waves. So one run gives what two runs with a filter and a sum gave before.
- The size of the earthquake follows from the slip, the area and the stiffness of the crust, also where the recipe needs it.

## The source

A small piece of a fault that slips is six numbers, the moment tensor. In a layered medium its waves are made of five
patterns, which are jumps of the motion and the stress across the plane of the source. Together with the direction from the
source to the point they give the motion through ten functions of distance: three with the Bessel function J0, four with J1,
two with J2 and one with J3. Sources with the same depth share the ten functions, whatever their mechanism.

## How many frequencies and wavenumbers

- Frequencies: the time axis is the wanted length plus some room, and the frequencies are one over that length apart. The
  room is needed because the low-pass filter rings before the first wave. The filter is 1 up to `fmax` and 0 from `fstop` on. It is
  evaluated at the damped frequency, so that the motion does not depend on the length of the time axis.
- The imaginary part s of the frequency makes a wave at the end of the axis 1000 times smaller.
- Wavenumbers: between two depths a wave with k > w / vs fades. The sum ends where it has faded below the wanted accuracy.
- When a point lies at the depth of a source, nothing fades. The sum is then faded out smoothly behind the slowest wave.
  The width of that is 100 / (distance of the nearest source), which is wide enough to leave no trace at that distance.

## The steps of the wavenumber

A sum with steps dk in place of the integral over k means that the real source is surrounded by rings of further sources,
2 pi / dk apart. Their waves are wrong, so they have to arrive after the end of the time axis.

What has the wavenumber k at the frequency w travels with a slowness of p = k / w, and it cannot arrive before p times the
distance. Steep waves (small k) seem to cross the ground quickly, so their rings must be far away. Slow surface waves
(large k) take long, so their rings can be near. The steps therefore grow with k:

    2 pi / dk = rmax + 1.1 T / sqrt(p^2 + 1/vpmax^2),      p = k / w

where rmax is the largest distance and T a little more than the length of the time axis. This halves the work compared with
equal steps in the case of the README.

Behind the slowest wave (p > 1.6 / vsmin) nothing travels any more. What is left there is felt at once at any distance, so
time does not help and the rings must simply be far away. The steps go back smoothly to those of the steepest waves. The
eight lowest frequencies take steps that are finer still.

The first three terms of the sum carry weights that make it exact for the powers k, k^3 and k^5, with which all functions
start.

## Everything is a matrix product

For a group of frequencies (64 on a graphics card, 32 on a processor) the sums over k are

    table(distance, column) = sum over k of  J(k r) * waves(k, column)

with one column for each frequency, pair of depths and function. That is a product of two large matrices, for which the
graphics card has its fastest routine. On processors the program has a blocked product of its own.

## The distance table

The ten functions are computed at places in distance and read in between. The functions change over a wave length far from
the source and over the depth difference h close to it. The places are therefore equal steps in

    s(r) = a r + b asinh(r / h)

This function is odd, so negative distances work as well, and points above the source need no special treatment.

The matrix products give about four places per shortest wave. A filter (18 values, Kaiser window) makes eight times as many,
and a recursive filter turns these into the coefficients of a cubic spline. Reading the table then takes four neighbours.
The table is kept in single precision, all sums in double precision.

## Adding the sources

For each point and each fault piece: the distance and direction, four neighbours in the table, the ten functions put
together with the moment tensor, times the piece's own spectrum. This is the only part whose work is the number of points
times the number of pieces. Points are handled in small patches of neighbours, because neighbours read the same rows of the
table.

At the end one more matrix product goes back to time, for displacement, velocity and acceleration from the same spectra.

## What is not in it

- The layers are flat and endless. Basins, hills and faults between materials belong into the local model.
- The fault does not feel the waves: its slip is given.
- The recipe for a random rupture has no roughness of the fault. The authors add it for high frequencies.
- Motion at a point that lies on the fault itself (at a distance below about a metre from a piece) is not meant to be used.
