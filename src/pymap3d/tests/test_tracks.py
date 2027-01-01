from math import pi, radians

import pymap3d as pm
import pymap3d.karney as karney
import pytest
from pytest import approx


@pytest.mark.parametrize("lat, lon, azim", [(40, -75, 60), (0, 179, 90), (-90, 0, 20), (80, 0, 0)])
@pytest.mark.parametrize("rng", [0, 1e3, 5e6, 15e6])
def test_track(lat, lon, azim, rng):
    lats, lons = pm.track1(lat, lon, azim, rng, npts=7)
    assert len(lats) == len(lons) == 7

    for i in range(7):
        dist, _, _ = karney.geodesic_inverse(lat, lon, float(lats[i]), float(lons[i]))
        assert dist == approx(rng * i / 6, abs=1e-6)

    end = karney.geodesic_direct(lat, lon, azim, rng)
    assert (lats[-1], lons[-1]) == approx(end[:2])


def test_track_same_as_line():
    dist, azim, _ = karney.geodesic_inverse(40, -75, 50, 10)
    lats, lons = pm.track1(40, -75, azim, dist)
    ref = karney.geodesic_line(40, -75, 50, 10)
    assert list(lats) == approx(ref[0])
    assert list(lons) == approx(ref[1])


@pytest.mark.parametrize("lat, lon", [(40, -75), (0, 180), (90, 0), (-89.9, 20)])
@pytest.mark.parametrize("rng", [10, 1e6, 12e6])
def test_circle(lat, lon, rng):
    lats, lons = pm.scircle1(lat, lon, rng, npts=9)

    for la, lo in zip(lats, lons):
        dist, _, _ = karney.geodesic_inverse(lat, lon, float(la), float(lo))
        assert dist == approx(rng, abs=1e-6)

    assert (lats[0], lons[0]) == (lats[-1], lons[-1])


def test_circle_starts_north_and_goes_east():
    lats, lons = pm.scircle1(40, -75, 1e5, npts=5)
    assert lats[0] > 40.8 and lons[0] == approx(-75)
    assert lons[1] > -74
    assert lats[2] < 39.2
    assert lons[3] < -76


def test_ellipsoid():
    sphere = pm.Ellipsoid(6371e3, 6371e3)
    lats, _ = pm.track1(0, 0, 0, 6371e3 * pi / 2, sphere, npts=3)
    assert list(lats) == approx([0, 45, 90])


def test_radians():
    out = pm.track1(radians(40), radians(-75), radians(60), 1e6, npts=4, deg=False)
    ref = pm.track1(40, -75, 60, 1e6, npts=4)
    assert list(out[0]) == approx([radians(v) for v in ref[0]])

    out = pm.scircle1(radians(40), radians(-75), 1e6, npts=4, deg=False)
    ref = pm.scircle1(40, -75, 1e6, npts=4)
    assert list(out[1]) == approx([radians(v) for v in ref[1]])


def test_npts():
    for func, args in ((pm.track1, (0, 0, 0, 1)), (pm.scircle1, (0, 0, 1))):
        assert len(func(*args)[0]) == 100
        with pytest.raises(ValueError, match="npts"):
            func(*args, npts=1)


def test_arrays():
    np = pytest.importorskip("numpy")

    lat, lon = np.array([10.0, 20.0, 89.0]), [0.0, 5.0, -100.0]
    tracks = pm.track1(lat, lon, 30, [1e5, 1e6, 1e7], npts=5)
    circles = pm.scircle1(lat, lon, 1e6, npts=6)
    assert tracks[0].shape == (5, 3)
    assert circles[0].shape == (6, 3)
    for i in range(3):
        one = pm.track1(lat[i], lon[i], 30, 10 ** (5 + i), npts=5)
        assert np.array(tracks)[..., i] == approx(np.array(one))
        one = pm.scircle1(lat[i], lon[i], 1e6, npts=6)
        assert np.array(circles)[..., i] == approx(np.array(one))
