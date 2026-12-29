"""Earthquakes: the recipe's numbers, the slip curves, SRF files."""
import layered
import numpy as np

import femora_waves as fw
from femora_waves.rupture import front_times, moment_of, slip_rate

CRUST = fw.Crust([(1000, 3200, 1500, 2280, 600, 300), (4000, 4800, 2780, 2580, 600, 300), (0, 6210, 3400, 2680, 600, 300)])


def test_moment_tensor():
    for s, d, r in ((30, 60, 45), (325, 90, 180), (200, 25, -80)):
        m = layered.moment_tensor(s, d, r)
        assert np.allclose(fw.moment_tensor(s, d, r), [m[0, 0], m[1, 1], m[2, 2], m[0, 1], m[0, 2], m[1, 2]])


def test_slip_curves_have_area_one_and_no_jumps():
    t = np.linspace(0, 3, 300001)
    s = slip_rate(t, np.array([0.5, 2.7]))
    assert np.allclose(s.sum(1) * t[1], 1, atol=1e-4) and s.min() >= -1e-12
    assert np.abs(np.diff(s, axis=1)).max() < 1e-3 * s.max()


def test_front_runs_at_its_speed():
    z, x = (np.arange(60) + 0.5) * 250, (np.arange(200) + 0.5) * 250
    exact = np.hypot(z[:, None] - 7000, x[None, :] - 20000) / 2500
    assert np.abs(front_times(np.full((60, 200), 2500.0), 250, 250, 7000, 20000) - exact).max() < 0.01 * exact.max()


def test_recipe():
    """Moment, spread of the slip, mean rise time, average speed of the front (Graves and Pitarka 2016)."""
    fault = fw.Fault(6.8, (0, 0), 325, 90, 180, top=0, spacing=400)
    assert np.isclose(fault.length * fault.width, 1e6 * 10 ** (6.8 - 3.99))
    spread = []
    for seed in range(6):
        q = fault.rupture(CRUST, seed, hypocenter=(0.3, 0.6), speed=0.8)
        assert np.isclose(q.magnitude, 6.8, atol=1e-6) and np.isclose(q.moment, moment_of(6.8), rtol=1e-6)
        d = q.details
        spread.append(d["slip"].std() / d["slip"].mean())
        assert np.isclose(d["rise"].mean(), 1.6e-9 * (1e7 * moment_of(6.8)) ** (1 / 3))
        assert d["times"].min() == 0
        k = np.unravel_index(np.argmin(d["times"]), d["times"].shape)
        assert np.hypot(d["down"][k[0]] - 0.6 * fault.width, d["along"][k[1]] - 0.3 * fault.length) < 4000
        # Below 8 km the front runs at about 0.8 vs.
        far = d["times"][-1, -1]
        assert 0.6 < np.hypot(0.4 * fault.width, 0.7 * fault.length) / far / 3400 < 1.0
        assert np.corrcoef(d["slip"].ravel(), (d["rise"] / np.interp(d["down"] / 1e3, [5, 8, 15, 18], [2, 1, 1, 2])[:, None]).ravel())[0, 1] > 0.6
        assert np.allclose(np.hypot(q.positions[:, 0], q.positions[:, 1]).max(), 0.5 * fault.length - 0.5 * fault.length / fault.columns)
    assert 0.65 < np.mean(spread) < 0.9  # 0.85 before negative slip is cut off
    a, b = (fault.rupture(CRUST, 5).moments for _ in range(2))
    assert np.array_equal(a, b)


def test_slope_goes_to_the_right_of_the_strike():
    q = fw.Fault(6.0, (0, 0), strike=0, dip=30, rake=90, top=1000, spacing=1000).rupture(CRUST, 0)
    deep = np.argmax(q.positions[:, 2])
    assert q.positions[deep, 1] > 0 and np.isclose((q.positions[deep, 2] - 1000) / q.positions[deep, 1], np.tan(np.radians(30)))


def test_srf(tmp_path, simulate):
    """A small file by hand: two pieces, one with slip in two directions, against the same earthquake built directly."""
    place = fw.Place(37.8, -122.2)
    lat, lon = place.latitude_longitude(500.0, -300.0)
    rate = [0.0, 20.0, 60.0, 30.0, 10.0]
    text = ["1.0", "PLANE 1", f"{lon} {lat} 1 2 0.5 0.5", "325 80 0 0 0", "POINTS 2"]
    text += [f"{lon} {lat} 4.0 325 80 2.5e9 0.4 0.05", "175 6.0 5 3.0 5 0 0", " ".join(map(str, rate)), " ".join(str(v / 2) for v in rate)]
    text += [f"{lon} {lat} 4.5 325 80 2.5e9 0.9 0.05", "170 12.0 5 0 0 0 0", " ".join(map(str, rate))]
    (tmp_path / "a.srf").write_text("\n".join(text) + "\n")
    q = fw.Rupture.from_srf(tmp_path / "a.srf", place, CRUST)
    mu = CRUST.shear_modulus(4000.0)
    assert len(q) == 3 and np.allclose(q.positions[0], [500, -300, 4000], atol=1e-3) and np.allclose(q.times, [0.4, 0.4, 0.9])
    assert np.allclose(q.moments[0], mu * 2.5e5 * 0.06 * fw.moment_tensor(325, 80, 175)) and np.allclose(q.moments[1], mu * 2.5e5 * 0.03 * fw.moment_tensor(325, 80, 265))
    assert np.allclose(q.moments[2], CRUST.shear_modulus(4500.0) * 2.5e5 * 0.12 * fw.moment_tensor(325, 80, 170))
    assert np.allclose(q.rates[0][:5], np.array(rate) / sum(rate) / 0.05) and np.allclose(q.rates.sum(1) * q.rate_step, 1)
    assert np.isfinite(simulate(CRUST, q, fw.Stations([(0, 0, 0)], center=(3000, 0)), fmax=2.0, duration=10.0).read("velocity")).all()


def test_first_waves():
    """The arrival times: straight in one layer, and along a deeper, faster one far away."""
    one = fw.Crust([(0, 5000, 2800, 2500, 600, 300)])
    assert np.isclose(one.arrival(3000, 4000), 1.0) and np.isclose(one.arrival(3000, 4000, "s"), 5000 / 2800)
    two = fw.Crust([(1000, 2000, 1000, 2000, 100, 50), (0, 6000, 3400, 2700, 600, 300)])
    slow = 2 * 1000 * np.sqrt(1 / 2000**2 - 1 / 6000**2)
    assert np.isclose(two.arrival(20000, 0.0), 20000 / 6000 + slow) and np.isclose(two.arrival(500, 0.0), 0.25)


def test_soil_on_the_crust():
    rock = fw.Crust.bay_area()
    site = rock.with_soil([(4.0, 400.0, 180.0, 1800.0, 20.0, 20.0), (66.0, 1500.0, 300.0, 1900.0, 30.0, 30.0)])
    assert [site.vs(z) for z in (0.0, 5.0, 71.0, 101.0, 20000.0)] == [180.0, 300.0, 800.0, 1500.0, 3980.0]
    np.testing.assert_allclose(site.tops[2:], [70.0, *rock.tops[2:]])
    exact = rock.with_soil([(100.0, 1500.0, 300.0, 1900.0, 30.0, 30.0)])
    np.testing.assert_allclose(exact.tops[1:], rock.tops[2:])
