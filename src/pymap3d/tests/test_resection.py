from math import cos, isnan, nan, radians, sin

import pymap3d as pm
import pytest
from pymap3d.karney import geodesic_direct, geodesic_inverse
from pytest import approx

LATS, LONS = [42.0, 42.3, 42.1, 41.7], [-82.0, -81.8, -81.4, -81.6]


def seen(lat, lon, lats, lons, heading=0.0):
    return [
        (float(geodesic_inverse(lat, lon, a, b)[1]) - heading) % 360 for a, b in zip(lats, lons)
    ]


@pytest.mark.parametrize("count", [3, 4])
@pytest.mark.parametrize("heading", [0.0, 77.0, 301.0])
@pytest.mark.parametrize(
    "place", [(42.1, -81.7), (41.5, -82.5), (42.9, -81.0), (42.0001, -82.0001), (43.5, -84)]
)
def test_exact(place, heading, count):
    lats, lons = LATS[:count], LONS[:count]
    lat, lon, azimuth, miss = pm.resection(lats, lons, seen(*place, lats, lons, heading))
    assert (lat, lon) == approx(place, abs=1e-9)
    assert azimuth == approx(heading, abs=1e-6) or azimuth == approx(heading + 360, abs=1e-6)
    assert miss == approx(0, abs=1e-7)


@pytest.mark.parametrize("size", [1e-3, 1, 10])
def test_sizes(size):
    """from 100 meters to 1000 kilometers, across the 180 degree meridian"""
    lats, lons = [60 + size * v for v in (0, 1, 0.3)], [179.9999 + size * v for v in (0, 0.5, 2)]
    place = 60 + 0.4 * size, 180 + 0.7 * size - 360
    out = pm.resection(lats, lons, seen(*place, lats, lons, 20))
    assert out[:3] == approx((*place, 20), abs=1e-8)


def test_between():
    """in line with two landmarks: between them, and behind one"""
    for s in (0.3, 1.6):
        dist, azim, _ = geodesic_inverse(LATS[0], LONS[0], LATS[1], LONS[1])
        place = geodesic_direct(LATS[0], LONS[0], azim, dist * s)[:2]
        out = pm.resection(LATS[:3], LONS[:3], seen(*place, LATS[:3], LONS[:3]))
        assert out[:2] == approx(place, abs=1e-8)


def test_circle():
    """all places on the circle through the landmarks have the same angles"""
    points = [geodesic_direct(10, 20, az, 5000.0)[:2] for az in (10, 100, 190, 300)]
    lats, lons = zip(*points[:3])
    out = pm.resection(lats, lons, seen(*points[3], lats, lons))
    # not defined, or not precise
    assert isnan(out[0]) or abs(out[3]) < 1e-6
    # a landmark that isn't on it helps
    lats, lons = [*lats, 10.01], [*lons, 20.02]
    out = pm.resection(lats, lons, seen(*points[3], lats, lons))
    assert out[:2] == approx(points[3], abs=1e-8)


def test_least_squares():
    """no place nearby has smaller errors"""
    place = 42.1, -81.7
    directions = seen(*place, LATS, LONS)
    directions = [d + e for d, e in zip(directions, (0.1, -0.05, 0.02, -0.08))]
    lat, lon, azimuth, miss = pm.resection(LATS, LONS, directions)
    assert 0 < miss < 0.1
    assert (lat, lon) == approx(place, abs=0.002)

    def error(la, lo, az):
        there = seen(la, lo, LATS, LONS, az)
        return (sum(((a - b + 180) % 360 - 180) ** 2 for a, b in zip(there, directions)) / 4) ** 0.5

    assert miss == approx(error(lat, lon, azimuth), abs=1e-9)
    for change in ((1e-5, 0, 0), (0, 1e-5, 0), (0, 0, 1e-3)):
        for sign in (-1, 1):
            moved = (a + sign * b for a, b in zip((lat, lon, azimuth), change))
            assert error(*moved) > miss


def test_missing():
    place = 42.1, -81.7
    directions = seen(*place, LATS, LONS)
    directions[1] = nan
    assert pm.resection(LATS, LONS, directions)[:2] == approx(place, abs=1e-9)
    directions[0] = nan
    assert all(isnan(v) for v in pm.resection(LATS, LONS, directions))


def test_radians():
    place = 42.1, -81.7
    directions = [radians(v) for v in seen(*place, LATS, LONS, 30)]
    out = pm.resection(
        [radians(v) for v in LATS], [radians(v) for v in LONS], directions, deg=False
    )
    assert out[:3] == approx([radians(v) for v in (*place, 30)], abs=1e-10)


def test_arrays():
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(5)
    places = np.stack((rng.uniform(41.5, 42.5, (3, 50)), rng.uniform(-82.5, -81, (3, 50))))
    lats, lons = np.array(LATS)[:, None, None], np.array(LONS)[:, None, None]
    _, directions, _ = geodesic_inverse(*places, lats, lons)
    directions[0, 0, 0] = nan
    lat, lon, azimuth, miss = pm.resection(lats, lons, directions - 12)
    assert lat.shape == (3, 50)
    np.testing.assert_allclose((lat, lon), places, atol=1e-7)
    np.testing.assert_allclose(azimuth, 12, atol=1e-5)
    one = pm.resection(LATS, LONS, directions[:, 1, 2] - 12)
    assert one[:2] == approx((lat[1, 2], lon[1, 2]), abs=1e-9)


def test_errors():
    with pytest.raises(ValueError, match="three landmarks"):
        pm.resection([1, 2], [3, 4], [5, 6])
    with pytest.raises(ValueError):
        pm.resection([1, 2, 3], [3, 4, 3], [5, 6])
    with pytest.raises(ValueError, match="each landmark"):
        pm.resection(1, 2, 3)


def test_many_landmarks():
    """All are used for the result, but not all to start from"""

    where = 42.01, -82.02
    count = 30
    lats = [42 + 0.2 * cos(2.4 * i) for i in range(count)]
    lons = [-82 + 0.3 * sin(2.4 * i) * (1 + i % 3) for i in range(count)]
    found = [geodesic_inverse(*where, *mark)[1] - 30 for mark in zip(lats, lons)]
    lat, lon, azimuth, miss = pm.resection(lats, lons, found)
    assert (lat, lon) == pytest.approx(where, abs=1e-9)
    assert azimuth == pytest.approx(30, abs=1e-7)
    assert miss == pytest.approx(0, abs=1e-7)

    # only the last three are known
    some = [nan] * (count - 3) + found[-3:]
    assert pm.resection(lats, lons, some)[:2] == pytest.approx(where, abs=1e-8)

    np = pytest.importorskip("numpy")
    mixed = np.transpose([found, some, [nan] * count, [nan, *found[1:]]])
    marks = (np.array(v)[:, None] for v in (lats, lons))
    lat, lon, _, _ = pm.resection(*marks, mixed)
    assert lat == pytest.approx([where[0], where[0], nan, where[0]], abs=1e-8, nan_ok=True)
    assert lon == pytest.approx([where[1], where[1], nan, where[1]], abs=1e-8, nan_ok=True)
