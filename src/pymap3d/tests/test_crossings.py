from math import isnan, nan, pi, radians

import pymap3d as pm
import pytest
from pymap3d.karney import geodesic_direct, geodesic_inverse
from pytest import approx

SPHERE = pm.Ellipsoid(6371e3, 6371e3)
DEGREE = 6371e3 * pi / 180


def points(result):
    """(lat, lon) of each crossing"""
    lat, lon = result
    return [(float(a), float(b)) for a, b in zip(lat, lon)]


def distance(p, q, ell=None):
    return geodesic_inverse(*p, *q, ell=ell)[0]


def all_nan(result):
    return all(isnan(v) for p in points(result) for v in p)


def test_sphere():
    first, second = points(pm.gcxgc(0, 0, 90, 0, 30, 0, SPHERE))
    assert first == approx((0, 30), abs=1e-9)
    assert second == approx((0, -150), abs=1e-9)

    assert points(pm.gcxsc(0, 0, 90, 0, 30, 10 * DEGREE, SPHERE)) == [
        approx((0, 20), abs=1e-9),
        approx((0, 40), abs=1e-9),
    ]

    assert points(pm.scxsc(0, 0, 60 * DEGREE, 0, 90, 60 * DEGREE, SPHERE)) == [
        approx((45, 45), abs=1e-9),
        approx((-45, 45), abs=1e-9),
    ]


def test_geodesics_meet_where_made():
    """two geodesics from the same place, each continued from a point further along"""
    place = (41.5, -72)
    for azim1, azim2 in ((30, 100), (200, 201), (0, 90)):
        start1 = geodesic_direct(*place, azim1, 3e6)
        start2 = geodesic_direct(*place, azim2, -4e6)
        first, second = points(pm.gcxgc(*start1, *start2))
        assert distance(first, place) < 1e-5
        # not exactly opposite, and far from it if the angle between them is small
        assert azim2 - azim1 < 10 or 0 < distance(second, (-41.5, 108)) < 50e3


def test_routes():
    """two routes, each between two places"""
    a, b, c, d = (40, -75), (50, 0), (60, -40), (20, -30)
    first, _ = points(pm.gcxgc(*a, geodesic_inverse(*a, *b)[1], *c, geodesic_inverse(*c, *d)[1]))
    for start, end in ((a, b), (c, d)):
        assert distance(start, first) + distance(first, end) == approx(
            distance(start, end), abs=1e-6
        )


def test_same_geodesic():
    assert all_nan(pm.gcxgc(0, 0, 90, 0, 30, 90))
    assert all_nan(pm.gcxgc(10, 20, 0, 50, 20, 180))
    assert all_nan(pm.gcxgc(40, -75, 60, *geodesic_direct(40, -75, 60, 3e6)))


def test_poles():
    first, second = points(pm.gcxgc(40, -75, 0, 10, 20, 0))
    assert (first[0], second[0]) == approx((90, -90))


@pytest.mark.parametrize("radius", [500e3, 2000e3, 9000e3])
def test_geodesic_and_circle(radius):
    start, azim, center = (40, -75), 50, (43, -70)
    enter, leave = points(pm.gcxsc(*start, azim, *center, radius))

    assert distance(enter, center) == approx(radius, abs=1e-6)
    assert distance(leave, center) == approx(radius, abs=1e-6)
    # start is between them, or before both
    along = [geodesic_inverse(*start, *p)[:2] for p in (enter, leave)]
    for dist, heading in along:
        off = (heading - azim + 90) % 180 - 90
        assert dist * radians(off) == approx(0, abs=1e-5)
    assert abs(along[1][1] - azim) < 1


@pytest.mark.parametrize("r1, r2", [(300e3, 400e3), (3000e3, 3100e3), (20, 479.3e3)])
def test_circles(r1, r2):
    a, b = (40, -75), (42, -70)
    d = distance(a, b)
    result = pm.scxsc(*a, r1, *b, r2)
    if not abs(r1 - r2) < d < r1 + r2:
        assert all_nan(result)
        return

    left, right = points(result)
    for p in (left, right):
        assert distance(p, a) == approx(r1, abs=1e-6)
        assert distance(p, b) == approx(r2, abs=1e-6)
    heading = geodesic_inverse(*a, *b)[1]
    sides = [(geodesic_inverse(*a, *p)[1] - heading + 180) % 360 - 180 for p in (left, right)]
    assert sides[0] < 0 < sides[1]


def test_large_circle():
    """almost as far as the far side of the geodesic"""
    start, azim, center = (20, 10), 70, (-35, 60)
    farthest = max(
        distance(geodesic_direct(*start, azim, s * 1e4)[:2], center) for s in range(-2000, 2000)
    )
    for short in (1e3, 50e3, 300e3):
        crossings = points(pm.gcxsc(*start, azim, *center, farthest - short))
        for p in crossings:
            assert distance(p, center) == approx(farthest - short, abs=1e-6)
        assert distance(*crossings) > 1e4


def test_touch():
    place = geodesic_direct(0, 0, 90, 1e6)[:2]
    d = distance((0, 0), (0, 30))
    for p in points(pm.scxsc(0, 0, 1e6, 0, 30, d - 1e6)):
        assert distance(p, place) < 1
    for p in points(pm.gcxsc(0, 0, 90, 10, 30, distance((10, 30), (0, 30)))):
        assert distance(p, (0, 30)) < 1


def test_second_lap():
    """This geodesic misses the circle until it has been around the Earth"""
    start, azim = (20.0, 0.0), 45
    lap = geodesic_direct(*start, azim, 39.5e6)
    # center on the second lap, and a circle that doesn't reach the first
    off = min(
        distance(geodesic_direct(*start, azim, s)[:2], lap[:2]) for s in range(-1_000_000, 0, 5_000)
    )
    assert off > 5e3
    assert all_nan(pm.gcxsc(*start, azim, *lap[:2], off / 2))


def test_nothing():
    assert all_nan(pm.gcxsc(0, 0, 90, 40, 0, 1e5))
    assert all_nan(pm.scxsc(0, 0, 1e5, 0, 30, 1e5))
    assert all_nan(pm.scxsc(0, 0, 1e5, 0, 0, 1e5))
    assert all_nan(pm.scxsc(0, 0, -1, 0, 1, 1e5))
    assert all_nan(pm.gcxsc(0, 0, 90, 0, 1, 2.1e7))
    assert all_nan(pm.gcxgc(nan, 0, 90, 0, 30, 0))
    assert all_nan(pm.scxsc(0, 0, nan, 0, 1, 1e5))


def test_radians():
    args = (40, -75, 50, 43, -70)
    lat, lon = pm.gcxsc(*args, 5e5)
    lat_r, lon_r = pm.gcxsc(*(radians(v) for v in args), 5e5, deg=False)
    assert list(lat_r) == approx([radians(v) for v in lat])
    assert list(lon_r) == approx([radians(v) for v in lon])


def test_arrays():
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(0)
    lat1, lat2 = rng.uniform(-80, 80, (2, 3, 4))
    lon1, lon2, az1, az2 = rng.uniform(-180, 180, (4, 3, 4))
    r1, r2 = rng.uniform(1e6, 1.5e7, (2, 3, 4))
    lat1[0, 0] = nan

    for func, args in (
        (pm.gcxgc, (lat1, lon1, az1, lat2, lon2, az2)),
        (pm.gcxsc, (lat1, lon1, az1, lat2, lon2, r2)),
        (pm.scxsc, (lat1, lon1, r1, lat2, lon2, r2)),
    ):
        lat, lon = func(*args)
        assert lat.shape == lon.shape == (2, 3, 4)
        assert np.isnan(lat[:, 0, 0]).all()
        assert np.isfinite(lat).any()
        for i in np.ndindex(3, 4):
            one = func(*(a[i] for a in args))
            assert lat[(slice(None),) + i] == approx(one[0], abs=1e-9, nan_ok=True)
            assert lon[(slice(None),) + i] == approx(one[1], abs=1e-8, nan_ok=True)

        assert func(*(np.empty(0) for _ in args))[0].shape == (2, 0)

    # one geodesic and many circles
    assert pm.gcxsc(40, -75, 50, 43, -70, np.array([1e6, 2e6, 3e6]))[0].shape == (2, 3)
