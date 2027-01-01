from math import cos, hypot, pi, radians, sin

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


@pytest.mark.parametrize("lat, lon", [(40, -75), (0, 180), (89.9, 0)])
def test_circle_through_point(lat, lon):
    lats, lons = pm.scircle2(lat, lon, 50, 10, npts=7)
    radius, _, _ = karney.geodesic_inverse(lat, lon, 50, 10)
    for la, lo in zip(lats, lons):
        assert karney.geodesic_inverse(lat, lon, float(la), float(lo))[0] == approx(radius)

    rad = pm.scircle2(radians(lat), radians(lon), radians(50), radians(10), npts=7, deg=False)
    assert [cos(v) for v in rad[1]] == approx([cos(radians(v)) for v in lons], abs=1e-9)


@pytest.mark.parametrize("lat", [-70, 0, 40])
@pytest.mark.parametrize("azim", [0, 30, 200, -60])
def test_ellipse(lat, azim):
    a, b = 50e3, 10e3
    lats, lons = pm.ellipse1(lat, 20, a, b, azim, npts=13)
    assert (lats[0], lons[0]) == (lats[-1], lons[-1])

    for la, lo in zip(lats, lons):
        dist, direction, _ = karney.geodesic_inverse(lat, 20, float(la), float(lo))
        angle = radians(direction - azim)
        assert hypot(dist * cos(angle) / a, dist * sin(angle) / b) == approx(1, abs=1e-9)

    # ends of the axes: first along azim, then clockwise
    for i, distance, turn in ((0, a, 0), (3, b, 90), (6, a, 180), (9, b, 270)):
        end = karney.geodesic_direct(lat, 20, azim + turn, distance)
        assert (lats[i], lons[i]) == approx(end[:2])


def test_ellipse_with_equal_axes_is_circle():
    ellipse = pm.ellipse1(40, -75, 1e5, 1e5, npts=9)
    circle = pm.scircle1(40, -75, 1e5, npts=9)
    assert list(ellipse[0]) == approx(list(circle[0]))
    assert list(ellipse[1]) == approx(list(circle[1]))


def test_ellipse_radians():
    out = pm.ellipse1(radians(40), radians(-75), 1e5, 1e4, radians(30), npts=5, deg=False)
    ref = pm.ellipse1(40, -75, 1e5, 1e4, 30, npts=5)
    assert list(out[0]) == approx([radians(v) for v in ref[0]])


def test_ellipse_arrays():
    np = pytest.importorskip("numpy")

    lat, a = [10.0, 20.0, 30.0], np.array([1e3, 1e4, 1e5])
    out = np.array(pm.ellipse1(lat, 5, a, 500, [0, 45, 90], npts=6))
    assert out.shape == (2, 6, 3)
    for i in range(3):
        one = pm.ellipse1(lat[i], 5, a[i], 500, 45 * i, npts=6)
        assert out[..., i] == approx(np.array(one))

    assert pm.scircle2(lat, 0, 0, 0, npts=6)[0].shape == (6, 3)


def test_ellipse_from_covariance():
    """The ellipse from a covariance is where 95% of positions are inside"""
    np = pytest.importorskip("numpy")

    cov = np.array(pm.aer2enu_covariance(30, 20, 50e3, 0.2, 0.2, 20))[:2, :2]
    variance, axes = np.linalg.eigh(cov)
    semiminor, semimajor = 2.4477 * np.sqrt(variance)
    azim = np.degrees(np.arctan2(axes[0, 1], axes[1, 1]))
    east, north, _ = pm.geodetic2enu(
        *pm.ellipse1(42, -82, semimajor, semiminor, azim), 0, 42, -82, 0
    )

    # constant Mahalanobis distance
    edge = np.stack((east, north))
    assert np.sum(edge * np.linalg.solve(cov, edge), axis=0) == approx(
        np.full(100, 2.4477**2), rel=1e-5
    )
