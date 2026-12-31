import math

import pymap3d as pm
import pymap3d.karney as karney
import pytest
from pytest import approx

# includes same point, meridian, pole, equator, nearly equatorial, nearly antipodal, antipodal
PAIRS = [
    (10, 20, 30, 40),
    (10, 20, 10, 20),
    (10, 20, 50, 20),
    (90, 0, 45, 30),
    (-20, 10, -90, 0),
    (0, 0, 0, 100),
    (1e-6, 0, -2e-6, 25),
    (0, 0, 0.5, 179.5),
    (30, 0, -30, 180),
    (-41.32, 174.81, 40.96, -5.50),
    (10, 179.9, 11, -179.9),
]


@pytest.mark.parametrize(
    "point1, point2, distance, azimuth",
    [  # from GeographicLib
        (
            (-1.591900801811802e-06, 0.0),
            (1.0816548647652717e-06, -166.80539269595076),
            18568691.37648527,
            -90.0000021494972,
        ),
        (
            (1.5939827086097789e-06, 0.0),
            (1.0829577995564377e-06, 24.952966221968865),
            2777751.4936113292,
            90.00000085074188,
        ),
    ],
)
def test_within_meters_of_equator(point1, point2, distance, azimuth):
    out = karney.geodesic_inverse(*point1, *point2)
    assert out[:2] == approx((distance, azimuth), rel=1e-12)


@pytest.mark.parametrize("deg", [True, False])
@pytest.mark.parametrize("name", ["wgs84", "jupiter", "sphere"])
def test_inverse_same_as_scalar(name, deg):
    np = pytest.importorskip("numpy")

    ell = pm.Ellipsoid(6371e3, 6371e3) if name == "sphere" else pm.Ellipsoid.from_name(name)
    points = np.array(PAIRS, dtype=float)
    if not deg:
        points = np.radians(points)
    ref = np.array([karney.geodesic_inverse(*map(float, p), ell, deg) for p in points]).T

    out = karney.geodesic_inverse(*points.T, ell, deg)

    assert out[0] == approx(ref[0], abs=1e-6)
    turn = 360 if deg else 2 * math.pi
    for a, b in zip(out[1:], ref[1:]):
        assert (a - b + turn / 2) % turn - turn / 2 == approx(np.zeros(a.size), abs=1e-9)


@pytest.mark.parametrize("deg", [True, False])
@pytest.mark.parametrize("name", ["wgs84", "jupiter"])
def test_direct_same_as_scalar(name, deg):
    np = pytest.importorskip("numpy")

    ell = pm.Ellipsoid.from_name(name)
    lat, lon, azi = np.array(
        [[0, 0, 90], [0, 10, -90], [90, 0, 150], [-90, 20, 30], [45, 0, 180], [40, -179, -80]],
        dtype=float,
    ).T
    if not deg:
        lat, lon, azi = np.radians(lat), np.radians(lon), np.radians(azi)
    dist = np.array([1e6, 1e7, -1e6, 1e6, 1.9e7, 0])

    ref = [
        karney.geodesic_direct(*map(float, p), ell, deg) for p in zip(lat, lon, azi, dist)
    ]
    out = np.array(karney.geodesic_direct(lat, lon, azi, dist, ell, deg))
    assert out == approx(np.array(ref).T, abs=1e-11)


def test_shapes():
    np = pytest.importorskip("numpy")

    for func in (karney.geodesic_inverse, karney.geodesic_direct):
        for args, shape in (
            ((10, 20, [30, 31], 40), (2,)),
            ((np.array([10.0]), 20, 30, 40), (1,)),
            ((np.zeros((2, 3)), 1, 30, np.ones((2, 3))), (2, 3)),
            ((np.zeros((2, 1)), 1, np.arange(3), 5), (2, 3)),
            (([], [], [], []), (0,)),
        ):
            assert [v.shape for v in func(*args)] == [shape] * 3

        assert all(isinstance(v, float) for v in func(10, 20, 30, 40))

        with pytest.raises(ValueError):
            func([1, 2], [1, 2], [1, 2, 3], 4)


def test_missing_values():
    np = pytest.importorskip("numpy")

    out = karney.geodesic_inverse([10, np.nan, 20], 0, 20, 5)
    assert np.isnan(out[0]).tolist() == [False, True, False]


def test_random_pyproj():
    np = pytest.importorskip("numpy")
    pyproj = pytest.importorskip("pyproj")

    rng = np.random.default_rng(0)
    geod = pyproj.Geod(ellps="WGS84")
    lat = np.degrees(np.arcsin(rng.uniform(-1, 1, (2, 5000))))
    # also close to the equator
    lat[:, ::5] = rng.normal(0, 1e-6, (2, 1000))
    lon = rng.uniform(-180, 180, (2, 5000))

    dist, azi1, azi2 = karney.geodesic_inverse(lat[0], lon[0], lat[1], lon[1])
    ref = geod.inv(lon[0], lat[0], lon[1], lat[1])
    assert dist == approx(ref[2], abs=1e-6)

    lat2, lon2, _ = karney.geodesic_direct(lat[0], lon[0], azi1, dist)
    assert geod.inv(lon2, lat2, lon[1], lat[1])[2].max() < 1e-6
