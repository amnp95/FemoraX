"""The block's file, its axes, and wrong input."""
import h5py
import numpy as np
import pytest

from femora import waves as fw

CRUST = fw.Crust([(1000, 3200, 1500, 2280, 600, 300), (0, 6210, 3400, 2680, 600, 300)])
QUAKE = fw.Rupture.point((0, 0, 6000), 4.0, 30, 70, 110, rise=0.5)


def run(simulate, points, **options):
    return simulate(CRUST, QUAKE, points, fmax=2.0, duration=12.0, step=0.02, start=0.0, **options)


def test_block_points():
    b = fw.Block((40, 30, 20), 5, center=(100, 200), in_meters=True, heading=90)
    assert len(b) == 9 * 7 * 5 - 5 * 3 * 3 and b.inner.sum() == 7 * 5 * 4 - 5 * 3 * 3
    assert np.array_equal(b.points[b.inner].min(0), [-15, -10, -15]) and np.array_equal(b.points[~b.inner].min(0), [-20, -15, -20])
    assert b.points[:, 2].max() == 0
    i = np.argmin(np.abs(b.points - [20, 15, -20]).sum(1))
    assert np.allclose(b.from_place(None)[i], [115, 220, 20])  # x is east, y is north
    same = fw.Block.from_lines(np.arange(-20, 21, 5), np.arange(-15, 16, 5), np.arange(-20, 1, 5), center=(100, 200), in_meters=True)
    assert np.array_equal(same.points, b.points) and np.array_equal(same.inner, b.inner)


def test_block_file(simulate):
    """The file has the layout of OpenSees' H5DRM files, its points move as stations at their places do."""
    block = fw.Block((40, 30, 20), 5, center=(5000, 3000), in_meters=True, heading=90)
    m = run(simulate, block)
    with h5py.File(m.path) as f:
        n = len(block)
        assert f["DRM_Data/displacement"].shape == (3 * n, 601) and f["DRM_Data/acceleration"].shape == (3 * n, 601)
        assert np.array_equal(f["DRM_Data/data_location"][:], 3 * np.arange(n))
        assert np.allclose(f["DRM_Data/xyz"][:], block.points) and set(np.unique(f["DRM_Data/internal"][:])) == {0, 1}
        meta = {k: f["DRM_Metadata"][k][()] for k in f["DRM_Metadata"]}
        assert meta["drmbox_xmin"] == -20 and meta["drmbox_ymax"] == 15 and meta["drmbox_zmin"] == -20 and meta["drmbox_zmax"] == 0
        assert meta["tstart"] == 0 and np.isclose(meta["tend"], 12.0) and meta["dt"] == 0.02
        assert f["DRM_QA_Data/displacement"].shape == (3, 601)
        assert not f["DRM_Data/displacement"][:, 0].any()  # from rest, so that a local model feels no blow at its start
    i = [0, n // 2, n - 1]
    alone = run(simulate, fw.Stations(np.vstack([block.points[i], [[0, 0, 0]]]), center=(5000, 3000), in_meters=True, heading=90))
    assert np.abs(m.read("acceleration", i) - alone.read("acceleration", slice(0, 3))).max() < 1e-4 * np.abs(alone.read("acceleration")).max()
    assert np.abs(m.center("velocity") - alone.read("velocity", 3)).max() < 1e-4 * np.abs(alone.read("velocity")).max()


def test_heading_turns_the_motion(simulate):
    """The same place in two frames: the vectors are the same arrows."""
    a, b = (run(simulate, fw.Stations([(0, 0, 0)], center=(5000, 3000), in_meters=True, heading=h)).read("velocity", 0) for h in (90, 35))
    turn = np.radians(90 - 35)
    c, s = np.cos(turn), np.sin(turn)
    assert np.allclose(b, np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) @ a, atol=1e-5 * np.abs(a).max())


def test_opensees_file_turns_z_only(simulate):
    block = fw.Block((40, 30, 20), 5, center=(5000, 3000), in_meters=True)
    a, b = (run(simulate, block, opensees=o).read("displacement") for o in (False, True))
    assert np.allclose(b, a * np.array([1, 1, -1])[:, None], atol=1e-6 * np.abs(a).max())


def test_first_motion_points_away_or_towards():
    """Signs: slip on a vertical strike-slip fault pushes and pulls quadrants (Aki and Richards, figure 4.5)."""
    m = fw.moment_tensor(0, 90, 0)  # left-lateral on a north-south plane: pushes north-east and south-west
    xy = m[3]
    assert np.isclose(xy, 1) and np.allclose(np.delete(m, 3), 0, atol=1e-15)


def test_wrong_input(simulate, tmp_path):
    with pytest.raises(ValueError, match="duration must be at least"):
        simulate(CRUST, QUAKE, fw.Stations([(0, 0, 0)], center=(90000, 0), in_meters=True), fmax=1.0, duration=5.0, start=0.0)
    with pytest.raises(ValueError, match="whole number"):
        fw.Block((41, 30, 20), 5)
    with pytest.raises(ValueError, match="above the ground"):
        fw.Stations([(0, 0, 1)])
    with pytest.raises(ValueError, match="vp"):
        fw.Crust([(0, 1000, 990, 2000, 100, 50)])
    with pytest.raises(RuntimeError, match="1 / \\(2 fmax\\)"):
        simulate(CRUST, QUAKE, fw.Stations([(0, 0, 0)]), fmax=2.0, duration=12.0, step=0.4, start=0.0)


@pytest.mark.parametrize("tiled_above", [2**30, 0])
def test_several_programs_share_the_points(tmp_path, monkeypatch, tiled_above):
    """Also when the file is stored in tiles, which the programs fill together."""
    crust = fw.Crust([(500.0, 2000.0, 1000.0, 2100.0, 100.0, 50.0), (0.0, 5000.0, 2900.0, 2600.0, 600.0, 300.0)])
    quake = fw.Rupture.point((3000.0, 1000.0, 4000.0), 5.0, 30.0, 70.0, 110.0, 0.5)
    block = fw.Block((40.0, 40.0, 20.0), 5.0)
    options = dict(fmax=2.0, duration=8.0, step=0.02, device="cpu", threads=4, verbose=False)
    alone = fw.simulate(crust, quake, block, output=tmp_path / "alone.h5drm", **options)
    monkeypatch.setattr(fw.run, "_TILED_ABOVE", tiled_above)
    shared = fw.simulate(crust, quake, block, output=tmp_path / "shared.h5drm", devices=3, **options)
    with h5py.File(shared.path) as f:
        assert (f["DRM_Data/displacement"].chunks is not None) == (tiled_above == 0)
    for name in ("displacement", "acceleration"):
        a, b = alone.read(name), shared.read(name)
        assert np.abs(a - b).max() < 1e-5 * np.abs(a).max()
        assert np.abs(alone.center(name) - shared.center(name)).max() < 1e-5 * np.abs(a).max()
