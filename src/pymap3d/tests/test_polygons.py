from math import nan, radians

import pytest

import pymap3d as pm
from pymap3d.karney import geodesic_direct, geodesic_inverse

SQUARE = ([40, 40, 50, 50], [0, 10, 10, 0])


def test_point_in_polygon():
    assert pm.point_in_polygon(45, 5, *SQUARE) is True
    assert pm.point_in_polygon(45, 11, *SQUARE) is False
    # the geodesic between two points at the same latitude is nearer to the pole
    assert pm.point_in_polygon(50.05, 5, *SQUARE) is True
    assert pm.point_in_polygon(40.05, 5, *SQUARE) is False
    # opposite side of the Earth
    assert pm.point_in_polygon(-45, -175, *SQUARE) is False
    assert pm.point_in_polygon(nan, 5, *SQUARE) is False


def test_direction_and_closing():
    for lats, lons in (
        (SQUARE[0][::-1], SQUARE[1][::-1]),
        ([*SQUARE[0], 40], [*SQUARE[1], 0]),
        ([40, 40, 40, 50, 50], [0, 0, 10, 10, 0]),
    ):
        assert pm.point_in_polygon(45, 5, lats, lons)
        assert not pm.point_in_polygon(45, 11, lats, lons)


@pytest.mark.parametrize("sign", [1, -1])
def test_pole_and_date_line(sign):
    cap = [80 * sign] * 4, [0, 90, 180, 270]
    assert pm.point_in_polygon(89 * sign, 77, *cap)
    assert pm.point_in_polygon(90 * sign, 0, *cap)
    assert not pm.point_in_polygon(79 * sign, 45, *cap)
    assert not pm.point_in_polygon(-89 * sign, 0, *cap)

    pacific = [-5, -5, 5, 5], [175, -175, -175, 175]
    assert pm.point_in_polygon(0, 180, *pacific)
    assert pm.point_in_polygon(0, -179, *pacific)
    assert not pm.point_in_polygon(0, 0, *pacific)


def test_rings():
    lats = [*SQUARE[0], nan, 44, 44, 46, 46, nan, 0, 0, 5]
    lons = [*SQUARE[1], nan, 4, 6, 6, 4, nan, 0, 5, 0]
    assert pm.point_in_polygon(42, 5, lats, lons)
    assert not pm.point_in_polygon(45, 5, lats, lons)
    assert pm.point_in_polygon(1, 1, lats, lons)

    start, stop = pm.path_in_polygon([45, 45], [-2, 12], lats, lons)
    assert len(start) == len(stop) == 2


def test_radians():
    lats, lons = ([radians(v) for v in values] for values in SQUARE)
    assert pm.point_in_polygon(radians(45), radians(5), lats, lons, deg=False)

    path = [radians(45)] * 2, [radians(-5), radians(20)]
    lat, lon, along, entering = pm.path_polygon_crossings(*path, lats, lons, deg=False)
    want = pm.path_polygon_crossings([45, 45], [-5, 20], *SQUARE)
    assert list(lat) == pytest.approx([radians(v) for v in want[0]])
    assert list(lon) == pytest.approx([radians(v) for v in want[1]], abs=1e-12)
    assert list(along) == pytest.approx(list(want[2]))

    away = [radians(45)] * 2, [radians(12), radians(20)]
    got = pm.path_polygon_distance(*away, lats, lons, deg=False)
    want = pm.path_polygon_distance([45, 45], [12, 20], *SQUARE)
    assert got[0] == pytest.approx(want[0])
    assert got[1:] == pytest.approx([radians(v) for v in want[1:]])


def test_crossings():
    lat, lon, along, entering = pm.path_polygon_crossings([45, 45], [-5, 20], *SQUARE)
    # the other edges follow meridians
    assert list(lon) == pytest.approx([0, 10], abs=1e-9)
    assert list(entering) == [True, False]
    assert along[0] == pytest.approx(geodesic_inverse(45, -5, lat[0], lon[0])[0], abs=1e-6)
    assert along[1] == pytest.approx(geodesic_inverse(45, -5, lat[1], lon[1])[0], abs=1e-6)

    start, stop = pm.path_in_polygon([45, 45], [-5, 20], *SQUARE)
    assert (start[0], stop[0]) == (along[0], along[1])


def test_path_inside():
    path = [44, 45, 46], [2, 3, 2]
    start, stop = pm.path_in_polygon(*path, *SQUARE)
    assert list(start) == [0]
    assert list(stop) == pytest.approx([pm.path_length(*path)[-1]])
    assert all(len(v) == 0 for v in pm.path_polygon_crossings(*path, *SQUARE))


def test_path_outside():
    start, stop = pm.path_in_polygon([30, 35], [0, 10], *SQUARE)
    assert len(start) == len(stop) == 0


def test_corners():
    # along the diagonal, through two corners
    start, stop = pm.path_in_polygon([40, 50], [0, 10], *SQUARE)
    assert len(start) == 1
    assert stop[0] - start[0] == pytest.approx(geodesic_inverse(40, 0, 50, 10)[0])

    # touches one corner, from outside
    lats, lons = [0, -1, 1], [0, 1, 1]
    start, stop = pm.path_in_polygon([-1, 1], [0, 0], lats, lons)
    assert len(start) == 0


def test_distance():
    dist, lat, lon, poly_lat, poly_lon = pm.path_polygon_distance([45, 45], [12, 20], *SQUARE)
    assert (lat, lon) == (45, 12)
    assert poly_lon == pytest.approx(10)
    assert dist == pytest.approx(geodesic_inverse(lat, lon, poly_lat, poly_lon)[0], abs=1e-6)
    assert dist == pytest.approx(pm.path_nearest(45, 12, [40, 50], [10, 10])[2])

    # nearest at a corner of the polygon
    dist, lat, lon, poly_lat, poly_lon = pm.path_polygon_distance([30, 60], [11, 11], *SQUARE)
    assert (poly_lat, poly_lon) == (50, 10)
    assert dist == pytest.approx(pm.path_nearest(50, 10, [30, 60], [11, 11])[2])

    # inside
    assert pm.path_polygon_distance([45, 46], [5, 5], *SQUARE)[0] == 0
    assert pm.path_polygon_distance([30, 60], [5, 5], *SQUARE)[0] == 0


def test_small():
    # one meter on each side of an edge that is 100 km long
    lat, lon, _ = geodesic_direct(60, 10, 90, 100e3)
    mid_lat, mid_lon, azim = geodesic_direct(60, 10, 90, 50e3)
    top = [60, lat, 61], [10, lon, 11]
    for dist, want in ((1, False), (-1, True)):
        a, b, _ = geodesic_direct(mid_lat, mid_lon, azim + 90, dist)
        assert pm.point_in_polygon(a, b, *top) is want


def test_planets():
    ell = pm.Ellipsoid.from_name("saturn")
    lat, lon, along, _ = pm.path_polygon_crossings([45, 45], [-5, 20], *SQUARE, ell=ell)
    assert list(lon) == pytest.approx([0, 10], abs=1e-9)
    assert along[0] == pytest.approx(geodesic_inverse(45, -5, lat[0], lon[0], ell=ell)[0])


@pytest.mark.parametrize(
    "lats, lons",
    [
        ([0, 1], [0, 1]),
        ([0, 1, 0], [0, 1, 0]),
        ([0, 1, 2], [0, 1]),
        ([0, nan, 1], [0, 1, 1]),
        ([], []),
    ],
)
def test_bad_polygon(lats, lons):
    with pytest.raises(ValueError):
        pm.point_in_polygon(0, 0, lats, lons)


def test_bad_path():
    with pytest.raises(ValueError):
        pm.path_in_polygon([45, 45], [5, 5], *SQUARE)
    with pytest.raises(ValueError):
        pm.path_in_polygon([45], [5], *SQUARE)


def test_arrays():
    np = pytest.importorskip("numpy")

    lat, lon = np.meshgrid(np.linspace(38, 52, 15), np.linspace(-2, 12, 13))
    lat[0, 0] = np.nan
    inside = pm.point_in_polygon(lat, lon, *SQUARE)
    assert inside.shape == lat.shape
    assert inside.dtype == bool
    # arrays use a faster way
    want = [pm.point_in_polygon(float(a), float(b), *SQUARE) for a, b in zip(lat.flat, lon.flat)]
    assert inside.ravel().tolist() == want
    assert pm.point_in_polygon([45, 60], 5, *SQUARE).tolist() == [True, False]


@pytest.mark.parametrize("name", ["wgs84", "mars", "saturn"])
def test_arrays_random(name):
    np = pytest.importorskip("numpy")

    ell = pm.Ellipsoid.from_name(name)
    rng = np.random.default_rng(5)
    for _ in range(10):
        lat0, lon0 = np.degrees(np.arcsin(rng.uniform(-1, 1))), rng.uniform(-180, 180)
        size = ell.semimajor_axis * rng.uniform(0.01, 1.2)
        azim = np.sort(rng.uniform(0, 360, 6))
        lats, lons, _ = geodesic_direct(lat0, lon0, azim, size * rng.uniform(0.5, 1, 6), ell=ell)
        # points near the first edge
        dist, az, _ = geodesic_inverse(lats[0], lons[0], lats[1], lons[1], ell=ell)
        a, b, az = geodesic_direct(lats[0], lons[0], az, dist * rng.uniform(0.1, 0.9, 10), ell=ell)
        side = 10.0 ** rng.uniform(-2, 5, 10) * rng.choice([-1, 1], 10)
        lat, lon, _ = geodesic_direct(a, b, az + 90, side, ell=ell)

        got = pm.point_in_polygon(lat, lon, lats, lons, ell)
        want = [pm.point_in_polygon(float(p), float(q), lats, lons, ell) for p, q in zip(lat, lon)]
        assert got.tolist() == want
