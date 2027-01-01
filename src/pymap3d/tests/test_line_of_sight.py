from math import cos, isnan, nan, radians, sin, sqrt

import pymap3d as pm
import pymap3d.los as los
import pytest
from pytest import approx

MODELS = ["wgs84", "jupiter", "moon"]
OBSERVER = (40, -75, 700e3)


def direction(az, el, lat, lon):
    """ECEF unit vector"""
    return pm.enu2uvw(*pm.aer2enu(az, el, 1.0), lat, lon)


def up(lat, lon):
    lat, lon = radians(lat), radians(lon)
    return cos(lat) * cos(lon), cos(lat) * sin(lon), sin(lat)


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("alt", [-100, 0, 10e3, 400e3])
@pytest.mark.parametrize("target", [(41, -74), (35, -75), (40, -75), (50, -90)])
def test_ray_to_known_point(name, alt, target):
    ell = pm.Ellipsoid.from_name(name)
    start = pm.geodetic2ecef(*OBSERVER[:2], 5e6, ell)
    end = pm.geodetic2ecef(*target, alt, ell)
    vector = [b - a for a, b in zip(start, end)]

    *point, srange = pm.ray_intersection(*start, *vector, alt, ell)

    assert point == approx(end, abs=1e-5)
    assert srange == approx(sqrt(sum(v**2 for v in vector)), abs=1e-5)
    assert all(isinstance(v, float) for v in (*point, srange))


@pytest.mark.parametrize("az, tilt", [(0, 0), (30, 20), (200, 60), (90, 70), (0, 90)])
def test_ray_same_as_lookAtSpheroid(az, tilt):
    lat, lon, srange = los.lookAtSpheroid(*OBSERVER, az, tilt)
    out = pm.ray_intersection(
        *pm.geodetic2ecef(*OBSERVER), *direction(az, tilt - 90, *OBSERVER[:2])
    )
    assert out[3] == approx(srange, abs=1e-5, nan_ok=True)
    if not isnan(srange):
        assert pm.ecef2geodetic(*out[:3]) == approx((lat, lon, 0), abs=1e-6)


def test_ray_grazing_at_altitude():
    """
    The target is on the surface, 7 meters above the lowest point of the ray. An ellipsoid with
    longer axes is too low here, by more than that.
    """
    ell = pm.Ellipsoid.from_name("jupiter")
    alt = 2e6
    lowest = pm.geodetic2ecef(45, 0, alt - 7, ell)
    north = pm.enu2uvw(0, 1, 0, 45, 0)
    start = [p - 3e7 * n for p, n in zip(lowest, north)]

    *point, srange = pm.ray_intersection(*start, *north, alt, ell)
    assert pm.ecef2geodetic(*point, ell)[2] == approx(alt, abs=1e-3)
    assert srange < 3e7

    lowest = pm.geodetic2ecef(45, 0, alt + 1, ell)
    start = [p - 3e7 * n for p, n in zip(lowest, north)]
    assert isnan(pm.ray_intersection(*start, *north, alt, ell)[3])


@pytest.mark.parametrize("lat", [-90, -50, 0, 0.1, 40, 89])
@pytest.mark.parametrize("alt", [0, 100e3])
def test_ray_from_surface(lat, alt):
    start = pm.geodetic2ecef(lat, 20, alt)

    for el in (0.001, 30, 90):
        assert isnan(pm.ray_intersection(*start, *direction(80, el, lat, 20), alt)[3])

    assert pm.ray_intersection(*start, *direction(80, -30, lat, 20), alt)[3] == approx(0, abs=1e-5)


def test_ray_from_below():
    start = pm.geodetic2ecef(40, -75, -50)
    assert pm.ray_intersection(*start, *up(40, -75))[3] == approx(50)
    # up through the atmosphere
    assert pm.ray_intersection(*start, *up(40, -75), 100e3)[3] == approx(100050)


def test_ray_invalid():
    start = pm.geodetic2ecef(*OBSERVER)
    assert all(isnan(v) for v in pm.ray_intersection(*start, *up(40, -75)))
    assert all(isnan(v) for v in pm.ray_intersection(*start, 0, 0, 0))
    assert all(isnan(v) for v in pm.ray_intersection(*start, nan, 0, 0))


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("h", [0.01, 2, 10e3, 700e3, 36e6])
@pytest.mark.parametrize("az", [0, 77, 180, 300])
@pytest.mark.parametrize("lat", [-60, 0, 45, 90])
def test_horizon(name, h, az, lat):
    ell = pm.Ellipsoid.from_name(name)
    lat1, lon1, srange = pm.horizon(lat, 10, h, az, ell)

    # the observer is level with the horizon
    _, el, distance = pm.geodetic2aer(lat, 10, h, lat1, lon1, 0, ell)
    assert el == approx(0, abs=1e-7)
    assert srange == approx(distance, abs=1e-4)

    az1, dip, _ = pm.geodetic2aer(lat1, lon1, 0, lat, 10, h, ell)
    assert (az1 - az + 180) % 360 - 180 == approx(0, abs=1e-3)
    assert dip < 0

    rad = pm.horizon(radians(lat), radians(10), h, radians(az), ell, deg=False)
    assert rad == approx((radians(lat1), radians(lon1), srange))


def test_horizon_limits():
    assert pm.horizon(40, -75, 0, 10) == approx((40, -75, 0))
    assert all(isnan(v) for v in pm.horizon(40, -75, -1, 10))


def test_line_of_sight_from_ground():
    """agrees with elevation above the horizon"""
    for lat in (-80, -30, 0, 45):
        ground = pm.geodetic2ecef(lat, 0, 0)
        for dlat in range(0, 90, 3):
            satellite = pm.geodetic2ecef(lat + dlat, 5, 700e3)
            _, el, _ = pm.ecef2aer(*satellite, lat, 0, 0)
            assert pm.line_of_sight(*ground, *satellite) is bool(el > 0)
            assert pm.line_of_sight(*satellite, *ground) is bool(el > 0)


def test_line_of_sight_satellites():
    a = pm.geodetic2ecef(0, 0, 700e3)
    # both see the same horizon at +-25.7 degrees longitude
    assert pm.line_of_sight(*a, *pm.geodetic2ecef(0, 51, 700e3)) is True
    assert pm.line_of_sight(*a, *pm.geodetic2ecef(0, 52, 700e3)) is False
    assert pm.line_of_sight(*a, *a) is True
    assert pm.line_of_sight(*a, nan, 0, 0) is False

    sphere = pm.Ellipsoid(7000e3, 7000e3)
    assert pm.line_of_sight(*a, *pm.geodetic2ecef(0, 51, 700e3), sphere) is False


def test_line_of_sight_below_ellipsoid():
    """such as New York, where sea level is about 30 meters below the ellipsoid"""
    ground = pm.geodetic2ecef(40.7, -74, -30)
    assert pm.line_of_sight(*ground, *pm.geodetic2ecef(45, -70, 700e3)) is True
    assert pm.line_of_sight(*ground, *pm.geodetic2ecef(-45, 106, 700e3)) is False


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("lat", [-70, 0, 30, 90])
@pytest.mark.parametrize("alt", [-1e6, 0, 20e3, 1e6])
@pytest.mark.parametrize("distance", [-2e6, 0, 3e7])
def test_tangent_point(name, lat, alt, distance):
    ell = pm.Ellipsoid.from_name(name)
    if name == "moon":
        alt *= 0.3
    expected = pm.geodetic2ecef(lat, 15, alt, ell)
    u, v, w = pm.enu2uvw(0.6, 0.8, 0, lat, 15)  # level at this point
    start = expected[0] - distance * u, expected[1] - distance * v, expected[2] - distance * w

    *point, out = pm.tangent_point(*start, 5 * u, 5 * v, 5 * w, ell)

    assert point == approx(expected, abs=1e-4)
    assert out == approx(distance, abs=1e-4)


def test_arrays():
    np = pytest.importorskip("numpy")

    lat, lon = np.array([[10.0, 40.0, -80.0]]), np.array([[0.0, 100.0, -170.0]])
    az, el = np.array([[10.0], [200.0]]), np.array([[-80.0], [20.0]])
    p = np.array(pm.geodetic2ecef(lat, lon, 700e3))
    d = np.array(direction(*np.broadcast_arrays(az, el, lat, lon)))
    q = pm.geodetic2ecef(20.0, 30.0, 500e3)

    cases = [
        (pm.ray_intersection, (*p, *d)),
        (pm.ray_intersection, (*p, *d, np.array([[0.0, 1e3, 1e5]]))),
        (pm.tangent_point, (*p, *d)),
        (pm.horizon, (lat, lon, 700e3, az)),
        (pm.line_of_sight, (*p, *q)),
    ]
    for func, args in cases:
        args = [np.asarray(v) for v in args]
        full = np.broadcast_arrays(*args)
        out = np.array(func(*args))
        assert out.shape[-2:] == full[0].shape
        for i in np.ndindex(full[0].shape):
            one = np.array(func(*(float(v[i]) for v in full)), dtype=float)
            assert out[(...,) + i] == approx(one, rel=1e-12, abs=1e-6, nan_ok=True)

    assert pm.line_of_sight(*p, *q).dtype == bool
    assert pm.ray_intersection([7e6], 0, 0, -1, 0, 0)[3].shape == (1,)
    assert pm.ray_intersection([], [], [], [], [], [], 10)[3].shape == (0,)
    assert pm.ray_intersection(7000000, 0, 0, -1, 0, 0)[3] == approx(7e6 - 6378137)


@pytest.mark.parametrize("model", ["wgs84", "jupiter"])
@pytest.mark.parametrize("alt", [-400.0, 12e3, 100e3])
@pytest.mark.parametrize("above", [0.01, 300.0, 700e3])
@pytest.mark.parametrize("lat, az", [(-90, 20), (-35, 300), (0, 90), (50, 0), (70, 190)])
def test_horizon_at_altitude(model, alt, above, lat, az):
    ell = pm.Ellipsoid.from_name(model)
    h0 = alt + above
    hlat, hlon, srange = pm.horizon(lat, 30, h0, az, ell, alt=alt)

    azimuth, _, distance = pm.geodetic2aer(hlat, hlon, alt, lat, 30, h0, ell)
    assert distance == approx(srange, abs=1e-6)
    assert (azimuth - az + 180) % 360 - 180 == approx(0, abs=1e-5)

    # the line is level where it touches the surface
    observer = pm.geodetic2ecef(lat, 30, h0, ell)
    assert pm.ecef2aer(*observer, hlat, hlon, alt, ell)[1] == approx(0, abs=1e-5)


def test_horizon_at_altitude_limits():
    assert pm.horizon(40, 30, 100e3, 20, alt=100e3) == approx((40, 30, 0))
    assert all(isnan(v) for v in pm.horizon(40, 30, 99e3, 20, alt=100e3))


def test_horizon_at_altitudes():
    np = pytest.importorskip("numpy")
    alt = [0, 10e3, 800e3, 700e3]
    out = np.array(pm.horizon(40, 30, 700e3, 20, alt=alt))
    for i, a in enumerate(alt):
        assert out[:, i] == approx(pm.horizon(40, 30, 700e3, 20, alt=a), nan_ok=True)
