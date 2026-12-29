"""The motion of the ground against exact solutions and against a slow, plain program."""
import subprocess
from pathlib import Path

import layered
import numpy as np
import pytest
from scipy.special import iv

from femora import waves as fw

LAYERS = [(200, 1320, 750, 2400, 60, 30), (800, 2750, 1570, 2500, 200, 100), (0, 5500, 3140, 2500, 600, 300)]
MOMENT = layered.moment_tensor(30, 60, 45) * 1e16 + np.diag([2e15, -1e15, 3e15])  # a fault and an uneven blast


def six(m):
    return [m[0, 0], m[1, 1], m[2, 2], m[0, 1], m[0, 2], m[1, 2]]


def triangle(position, start=0.3, moment=MOMENT):
    t = np.arange(51) * 0.02
    rate = np.interp(t, [0, 0.4, 1.0], [0, 1, 0])
    return fw.Rupture([position], [six(moment)], [start], rate / rate.sum() / 0.02, 0.02)


def stations(north_east_down):
    """Stations whose x, y, z are north, west, up; `ned` turns their motion into north, east, down."""
    x = np.asarray(north_east_down, float)
    return fw.Stations(x * [1, -1, -1], heading=0.0)


def ned(u):
    return u * np.array([1, -1, -1])[:, None]


def in_time(spectrum, rupture, fmax, fstop, duration, step):
    """Displacement over time from spectrum(w) for a unit step of the moment, with the program's own band and damping."""
    period = duration + max(0.1 * duration, 4 / (fstop - fmax))
    sigma, t, u = np.log(1000) / period, np.arange(int(round(duration / step)) + 1) * step, 0.0
    h, rate = rupture.rate_step, rupture.rates[0]
    edge = np.linspace(0, 1, 2001)
    r = np.sqrt(1 - (2 * edge[:-1] + 1 / 2000 - 1) ** 2)
    bump = np.concatenate([[0], np.cumsum(r**2 * iv(2, 4 * np.pi * r))])
    low = 1 - bump / bump[-1]
    slope = np.gradient(low, edge)
    for i in range(int(np.ceil(fstop * period)) + 1):
        f = i / period
        w = 2 * np.pi * f - 1j * sigma
        # the filter at the damped frequency f - i e, from its slope and curvature
        e = sigma / 2 / np.pi / (fstop - fmax)
        fade = [np.interp((f - fmax) / (fstop - fmax), edge, c, left, 0) for c, left in ((low, 1), (slope, 0), (np.gradient(slope, edge), 0))]
        fade = fade[0] - 1j * e * fade[1] - e**2 / 2 * fade[2]
        s = (rate * np.exp(-1j * w * h * np.arange(len(rate)))).sum() * h * np.sinc(w * h / 2 / np.pi) ** 2 * np.exp(-1j * w * rupture.times[0]) / (1j * w)
        u = u + ((1 if i == 0 else 2) / period * fade * (spectrum(w) * s)[:, None] * np.exp(1j * w * t)).real
    return u


def test_moment_tensor():
    for s, d, r in ((30, 60, 45), (325, 90, 180), (200, 25, -80)):
        m = layered.moment_tensor(s, d, r)
        assert np.allclose(fw.moment_tensor(s, d, r), [m[0, 0], m[1, 1], m[2, 2], m[0, 1], m[0, 2], m[1, 2]])


def test_exact_without_layers(simulate):
    """One material and a deep source, so that nothing comes back from the ground within the time: the exact solution of
    a moment tensor in an endless material, also at the source's own depth and close by."""
    crust = fw.Crust([(0, 5500, 3140, 2500, 1e9, 1e9)])
    source = np.array([0.0, 0.0, 60000.0])
    offsets = np.array([[400, 800, 0], [3000, -2000, 0], [150, 40, 0], [400, 800, 1000], [-900, 700, -600], [60, 80, 40]], float)
    rupture = triangle(source)
    motions = simulate(crust, rupture, stations(source + offsets), fmax=3.0, duration=12.0, step=0.02, start=0.0)
    for i, x in enumerate(offsets):
        exact = in_time(lambda w: layered.full_space(MOMENT, x, 5500.0, 3140.0, 2500.0, w), rupture, 3.0, 3.75, 12.0, 0.02)
        assert np.abs(ned(motions.read("displacement", i)) - exact).max() < 1e-3 * np.abs(exact).max(), x


def test_layers_against_the_slow_program(simulate):
    """Three layers with damping, points above and below the source: the plain numpy version of the method."""
    source = np.array([100.0, -50.0, 1500.0])
    points = np.array([[1300, 900, 0], [-700, 1100, 100], [2500, 300, 1200], [900, -1500, 1900]], float)
    rupture = triangle(source)
    motions = simulate(fw.Crust(LAYERS), rupture, stations(points), fmax=1.0, duration=12.0, step=0.05, start=0.0)
    for i, x in enumerate(points):
        d = x[:2] - source[:2]
        r, angle = np.hypot(*d), np.arctan2(d[1], d[0])

        def spectrum(w):
            dk = 2 * np.pi / (r + 5500 * 75.0)
            k = (np.arange(int(0.05 / dk)) + 0.5) * dk
            return layered.combine(layered.distance_functions(*layered.kernels(LAYERS, w, k, source[2], x[2]), k, dk, r), MOMENT, angle)

        slow = in_time(spectrum, rupture, 1.0, 1.25, 12.0, 0.05)
        assert np.abs(ned(motions.read("displacement", i)) - slow).max() < 1e-3 * np.abs(slow).max(), x


@pytest.mark.parametrize("depth", [500.0, 1500.0])
def test_smooth_through_the_depth_of_the_source(simulate, depth):
    """At the source's depth the sum over wavenumbers does not fade by itself: the motion there must lie between the
    motions a little above and below."""
    points = [(x, y, depth + d) for x, y in ((400, 800), (5000, 3000)) for d in (-2, 0, 2)]
    motions = simulate(fw.Crust(LAYERS), triangle((100.0, -50.0, depth)), stations(points), fmax=3.0, duration=12.0, step=0.02, start=0.0)
    u = motions.read("velocity").reshape(2, 3, 3, -1)
    for above, at, below in u:
        assert np.abs(at - 0.5 * (above + below)).max() < 1e-3 * np.abs(at).max()


def test_a_layer_cut_in_two_changes_nothing(simulate):
    """Borders between equal materials are not there."""
    points = [(1300, 900, 0), (2500, 300, 1200)]
    rupture = triangle((100.0, -50.0, 1500.0))
    cut = [LAYERS[0], (300, *LAYERS[1][1:]), (500, *LAYERS[1][1:]), (700, *LAYERS[2][1:]), LAYERS[2]]
    a, b = (simulate(fw.Crust(c), rupture, stations(points), fmax=3.0, duration=12.0, step=0.02, start=0.0).read("velocity") for c in (LAYERS, cut))
    assert np.abs(a - b).max() < 1e-5 * np.abs(a).max()


def test_many_pieces_are_the_sum_of_the_pieces(simulate):
    """A fault of 16 pieces at 5 depths, each with a slip curve of its own, against 16 runs of one piece."""
    rng = np.random.default_rng(4)
    n = 16
    where = np.stack([rng.uniform(-4000, 4000, n), rng.uniform(-500, 500, n), rng.choice([900.0, 1400.0, 2200.0, 5000.0, 9000.0], n)], -1)
    moments = 1e15 * fw.moment_tensor(rng.uniform(0, 360, n), rng.uniform(20, 90, n), rng.uniform(-180, 180, n))
    times, rates = rng.uniform(0, 3, n), rng.uniform(0, 1, (n, 20))
    points = stations([(6000, 5000, 0), (6100, 5000, 40), (-2000, 7000, 0)])
    options = dict(fmax=2.0, duration=20.0, step=0.05, start=0.0)
    together = simulate(fw.Crust(LAYERS), fw.Rupture(where, moments, times, rates, 0.05), points, **options).read("displacement")
    alone = sum(simulate(fw.Crust(LAYERS), fw.Rupture(where[i : i + 1], moments[i : i + 1], times[i : i + 1], rates[i : i + 1], 0.05), points, **options).read("displacement") for i in range(n))
    assert np.abs(together - alone).max() < 2e-4 * np.abs(alone).max()


def test_velocity_and_acceleration_belong_to_the_displacement(simulate):
    motions = simulate(fw.Crust(LAYERS), triangle((100.0, -50.0, 1500.0)), stations([(1300, 900, 0)]), fmax=2.0, duration=12.0, step=0.01, start=0.0)
    u, v, a = (motions.read(n, 0) for n in ("displacement", "velocity", "acceleration"))
    for x, y in ((u, v), (v, a)):
        slope = (x[:, 2:] - x[:, :-2]) / 0.02
        assert np.abs(slope - y[:, 1:-1]).max() < 5e-3 * np.abs(y).max()


def test_later_waves_do_not_come_back(simulate):
    """A short window holds the same motion as a long one: what arrives later must not appear at its start. The
    earthquake is smooth, with nothing left at the edge of the low-pass filter: the filter itself depends a little on
    the length of the window."""
    points, rupture = stations([(3000, 2000, 0)]), fw.Rupture.point((0, 0, 2000), 4.0, 30, 60, 45, rise=3.0, shape="gauss")
    short, long = (simulate(fw.Crust(LAYERS), rupture, points, fmax=2.0, duration=d, step=0.02, start=0.0).read("velocity", 0) for d in (6.0, 40.0))
    assert np.abs(short - long[:, : short.shape[1]]).max() < 1e-3 * np.abs(long).max()


def test_the_length_of_the_record_changes_nothing(simulate):
    """The start of a long record is the short record, up to the highest frequency."""
    crust = fw.Crust.bay_area()
    rupture = fw.Rupture.point((0, 0, 3000.0), 5.0, 30, 70, 110, 0.6)
    where = stations([[6000, 4000, 0], [900, 300, 0], [6000, 4000, 24]])
    short, long = (simulate(crust, rupture, where, fmax=2.5, duration=d, step=0.02, start=0.0).read("velocity") for d in (40.0, 120.0))
    for a, b in zip(short, long):
        assert np.abs(a - b[:, : a.shape[1]]).max() < 3e-4 * np.abs(b).max()


def test_low_frequencies_and_short_distances(simulate):
    """Two points close to a shallow source and a long record: wavenumbers a thousand times larger than those of the waves,
    where P and S waves are nearly the same. One wavenumber of this case once gave no number."""
    crust = fw.Crust.bay_area()
    rupture = fw.Rupture.point((0, 0, 60.0), 5.0, 30, 70, 110, 0.6)
    where = stations([[6000, 4000, 0], [900, 300, 0]])
    short, long = (simulate(crust, rupture, where, fmax=2.5, duration=d, step=0.02, start=0.0).read("velocity") for d in (60.0, 240.0))
    for a, b in zip(short, long):
        assert np.abs(a - b[:, : a.shape[1]]).max() < 3e-4 * np.abs(b).max()


def test_digits():
    """The pass through the layers keeps twelve digits at all wavenumbers (tests/digits.cpp, against a finer number type)."""
    programs = sorted((Path(__file__).resolve().parent.parent / "build").glob("*/digits"))
    if not programs:
        pytest.skip("not built")
    assert subprocess.run([programs[0]]).returncode == 0
