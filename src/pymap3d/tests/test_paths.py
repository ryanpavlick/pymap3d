from math import isnan, radians

import pymap3d as pm
import pymap3d.karney as karney
import pytest
from pytest import approx

LATS = [40.0, 42.0, 42.0, 35.0]
LONS = [-75.0, -70.0, 179.0, -170.0]


def legs():
    return [karney.geodesic_inverse(LATS[i], LONS[i], LATS[i + 1], LONS[i + 1]) for i in range(3)]


def test_length():
    a, b, c = (leg[0] for leg in legs())
    assert list(pm.path_length(LATS, LONS)) == approx([0, a, a + b, a + b + c])

    lats, lons = [radians(v) for v in LATS], [radians(v) for v in LONS]
    assert list(pm.path_length(lats, lons, deg=False)) == approx([0, a, a + b, a + b + c])


def test_points():
    (a, azim, arrive), (b, turn, _), (c, _, last) = legs()

    assert pm.path_points(LATS, LONS, 0) == approx((40, -75, azim))
    assert pm.path_points(LATS, LONS, a / 3) == approx(karney.geodesic_direct(40, -75, azim, a / 3))
    # before and after the turn
    assert pm.path_points(LATS, LONS, a - 1e-3)[2] == approx(arrive)
    assert pm.path_points(LATS, LONS, a + 1e-3)[2] == approx(turn)
    assert pm.path_points(LATS, LONS, a + b + c) == approx((35, -170, last))

    for outside in (-1, a + b + c + 1, float("nan")):
        assert all(isnan(v) for v in pm.path_points(LATS, LONS, outside))


def test_repeated_points():
    ref = pm.path_points([0, 1], [0, 1], 1e4)
    assert pm.path_points([0, 0, 1, 1], [0, 0, 1, 1], 1e4) == approx(ref)
    length = float(pm.path_length([0, 1], [0, 1])[-1])
    end = pm.path_points([0, 1], [0, 1], length)
    assert pm.path_points([0, 1, 1], [0, 1, 1], length) == approx(end)
    assert pm.path_nearest(1, 2, [1, 1], [0, 0])[:2] == (1, 0)


@pytest.mark.parametrize("offset", [1.0, 1e4, 1e6])
@pytest.mark.parametrize("side", [90, -90])
def test_nearest_known(offset, side):
    """from a point to the side of the path"""
    (a, azim, _), _, _ = legs()
    lat, lon, heading = karney.geodesic_direct(40, -75, azim, a / 3)
    lat0, lon0, _ = karney.geodesic_direct(lat, lon, heading + side, offset)

    out = pm.path_nearest(lat0, lon0, LATS[:2], LONS[:2])
    assert out == approx((lat, lon, offset, a / 3), abs=1e-5)
    assert pm.path_nearest(lat0, lon0, LATS, LONS)[2] <= offset + 1e-6


def test_nearest_is_end():
    lat, lon, dist, along = pm.path_nearest(30, -90, LATS[:2], LONS[:2])
    assert (lat, lon, along) == (40, -75, 0)
    assert dist == approx(karney.geodesic_inverse(30, -90, 40, -75)[0])

    lat, lon, _, along = pm.path_nearest(45, -50, LATS[:2], LONS[:2])
    assert (lat, lon) == (42, -70)
    assert along == approx(legs()[0][0])


def test_nearest_radians():
    rad = pm.path_nearest(
        radians(41), radians(-72), [radians(v) for v in LATS], [radians(v) for v in LONS], deg=False
    )
    ref = pm.path_nearest(41, -72, LATS, LONS)
    assert rad == approx((radians(ref[0]), radians(ref[1]), *ref[2:]))


def test_invalid():
    for lats, lons in (([1], [1]), ([1, 2], [1]), ([1, float("nan")], [1, 2])):
        with pytest.raises(ValueError, match="path"):
            pm.path_length(lats, lons)


def test_arrays():
    np = pytest.importorskip("numpy")

    lat = np.array([[41.0, 30.0, np.nan], [60.0, -41.0, 42.0]])
    lon = np.array([[-72.0, -90.0, 0.0], [-100.0, 100.0, -70.0]])
    out = np.array(pm.path_nearest(lat, lon, LATS, LONS))
    assert out.shape == (4, 2, 3)
    for i in np.ndindex(lat.shape):
        one = pm.path_nearest(float(lat[i]), float(lon[i]), LATS, LONS)
        assert out[(slice(None),) + i] == approx(np.array(one), nan_ok=True, abs=1e-6)

    along = np.array([-5.0, 0.0, 1e5, 1e6, 5e6, 1e9, np.nan])
    out = np.array(pm.path_points(LATS, np.array(LONS), along))
    for i, s in enumerate(along):
        assert out[:, i] == approx(np.array(pm.path_points(LATS, LONS, float(s))), nan_ok=True)


def test_nearest_by_search():
    np = pytest.importorskip("numpy")

    rng = np.random.default_rng(0)
    for _ in range(20):
        lats, lons = rng.uniform(-80, 80, 4), rng.uniform(-180, 180, 4)
        lat0, lon0 = rng.uniform(-90, 90), rng.uniform(-180, 180)
        along = np.linspace(0, pm.path_length(lats, lons)[-1], 20001)
        lat, lon, _ = pm.path_points(lats, lons, along)
        search = karney.geodesic_inverse(lat0, lon0, lat, lon)[0].min()
        dist = pm.path_nearest(lat0, lon0, lats, lons)[2]
        assert search - 1e4 < dist < search + 1e-6
