from math import inf, isnan, nan, radians

import pymap3d as pm
import pymap3d.karney as karney
import pytest
from pytest import approx

LATS = [40.0, 42.0, 42.0, 35.0]
LONS = [-75.0, -70.0, 179.0, -170.0]
SQUARE = [10.0, 10.0, 11.0, 11.0, 10.0], [20.0, 21.0, 21.0, 20.0, 20.0]


@pytest.mark.parametrize("offset", [0, 1e-3, 1.0, 1e4, 3e5])
@pytest.mark.parametrize("side", [1, -1])
@pytest.mark.parametrize("fraction", [0.1, 0.5, 0.9])
def test_known(offset, side, fraction):
    length, azim, _ = karney.geodesic_inverse(40, -75, 42, -70)
    lat, lon, heading = karney.geodesic_direct(40, -75, azim, fraction * length)
    lat, lon, _ = karney.geodesic_direct(lat, lon, heading + side * 90, offset)

    path = LATS[:2], LONS[:2]
    assert pm.geodetic2path(lat, lon, *path) == approx((fraction * length, side * offset), abs=2e-5)
    assert pm.path2geodetic(fraction * length, side * offset, *path) == approx((lat, lon), abs=1e-9)


@pytest.mark.parametrize("cross", [0, 5e3, -5e3])
def test_extended(cross):
    length = float(pm.path_length(LATS, LONS)[-1])
    for along in (-1e5, -1, length + 1, length + 1e5):
        lat, lon = pm.path2geodetic(along, cross, LATS, LONS)
        assert pm.geodetic2path(lat, lon, LATS, LONS) == approx((along, cross), abs=1e-4)


@pytest.mark.parametrize("turn, side", [(60, -1), (-60, 1), (150, -1), (-150, 1)])
def test_outside_of_corner(turn, side):
    """the corner is the nearest point, and the path turns away"""
    lat2, lon2, _ = karney.geodesic_direct(10, 20, 30, 1e5)
    lat1, lon1, back = karney.geodesic_direct(10, 20, 180, 1e5)
    path = [lat1, 10, lat2], [lon1, 20, lon2]
    corner = float(pm.path_length(*path)[1])
    assert pm.geodetic2path(10, 20, *path) == approx((corner, 0), abs=1e-5)

    # first leg is toward azimuth 0
    lat2, lon2, _ = karney.geodesic_direct(10, 20, turn, 1e5)
    path = [lat1, 10, lat2], [lon1, 20, lon2]
    for share in (0.02, 0.5, 0.98):
        lat, lon, _ = karney.geodesic_direct(10, 20, side * 90 + share * turn, 1e3)
        assert pm.geodetic2path(lat, lon, *path) == approx((corner, side * 1e3), abs=1e-4)
    # the inner side is nearer to a leg
    lat, lon, _ = karney.geodesic_direct(10, 20, turn / 2 - side * 90, 1e3)
    assert pm.geodetic2path(lat, lon, *path)[1] * side < 0


def test_closed():
    length = float(pm.path_length(*SQUARE)[-1])
    assert pm.geodetic2path(10.1, 20.5, *SQUARE)[1] < 0
    assert pm.geodetic2path(9.9, 20.5, *SQUARE)[1] > 0
    # outside the first corner, which isn't an end
    along, cross = pm.geodetic2path(9.9, 19.9, *SQUARE)
    assert along == approx(0, abs=1e-5)
    assert cross == approx(karney.geodesic_inverse(9.9, 19.9, 10, 20)[0])
    # another lap
    ref = pm.path2geodetic(1000, 5, *SQUARE)
    assert pm.path2geodetic(1000 + length, 5, *SQUARE) == approx(ref, abs=1e-10)
    assert pm.path2geodetic(1000 - length, 5, *SQUARE) == approx(ref, abs=1e-10)


def test_radians_repeated_and_invalid():
    lat, lon = 41.0, -72.0
    ref = pm.geodetic2path(lat, lon, LATS, LONS)
    lats, lons = [radians(v) for v in LATS], [radians(v) for v in LONS]
    assert pm.geodetic2path(radians(lat), radians(lon), lats, lons, deg=False) == approx(ref)
    back = pm.path2geodetic(*ref, lats, lons, deg=False)
    assert back == approx((radians(lat), radians(lon)))

    repeated = [LATS[0], *LATS, LATS[-1]], [LONS[0], *LONS, LONS[-1]]
    assert pm.geodetic2path(lat, lon, *repeated) == approx(ref)

    for bad in (nan, inf):
        assert all(isnan(v) for v in pm.geodetic2path(bad, 0, LATS, LONS))
        assert all(isnan(v) for v in pm.path2geodetic(bad, 0, LATS, LONS))
        assert all(isnan(v) for v in pm.path2geodetic(0, bad, LATS, LONS))
    with pytest.raises(ValueError):
        pm.geodetic2path(lat, lon, [1, 1], [2, 2])
    with pytest.raises(ValueError):
        pm.path2geodetic(0, 0, [1], [2])


@pytest.mark.parametrize("path", [(LATS, LONS), SQUARE, (LATS[:2], LONS[:2])])
def test_arrays(path):
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(0)
    lat = np.mean(path[0]) + rng.uniform(-3, 3, (20, 5))
    lon = path[1][0] + rng.uniform(-3, 3, (20, 5))
    lat[3, 2] = np.nan
    lat[0, 0], lon[0, 0] = path[0][1], path[1][1]
    lat[0, 1], lon[0, 1] = path[0][0], path[1][0]

    along, cross = pm.geodetic2path(lat, lon, *path)
    assert along.shape == cross.shape == (20, 5)
    one = [
        pm.geodetic2path(a, b, *path) for a, b in zip(lat.ravel().tolist(), lon.ravel().tolist())
    ]
    np.testing.assert_allclose(np.stack((along, cross), -1).reshape(-1, 2), one, atol=1e-5)
    # the distance is that to the nearest point, except beyond the ends
    dist = pm.path_nearest(lat, lon, *path)[2]
    inside = (along > 0) & (along < pm.path_length(*path)[-1])
    np.testing.assert_allclose(abs(cross[inside]), dist[inside], atol=1e-6)
    assert (abs(cross) <= dist + 1e-6)[~np.isnan(along)].all()

    back = pm.path2geodetic(along, cross, *path)
    two = [pm.path2geodetic(a, b, *path) for a, b in zip(along.ravel(), cross.ravel())]
    np.testing.assert_allclose(np.stack(back, -1).reshape(-1, 2), two, atol=1e-10)
    assert pm.path2geodetic([0, 1e3], 10, *path)[0].shape == (2,)
