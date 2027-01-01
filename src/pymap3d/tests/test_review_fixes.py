"""Bugs found by reviewing all of the code"""

from datetime import datetime, timedelta, timezone
from math import isnan

import pytest
from pytest import approx

import pymap3d as pm

T = datetime(2024, 5, 6, 7, 8, 9)
ENGINES = [True, False]


@pytest.fixture(params=ENGINES, ids=["internal", "astropy"])
def internal(request):
    if not request.param:
        pytest.importorskip("astropy")
    return request.param


@pytest.mark.parametrize("alt", [0, 1e6, 2e7])
def test_geoc2geod(alt):
    for lat in range(-90, 91, 5):
        spherical, _, radius = pm.geodetic2spherical(lat, 0, alt)
        assert pm.geoc2geod(spherical, radius) == approx(lat, abs=3e-6)


@pytest.mark.parametrize("name", ["wgs84", "mars", "jupiter", "saturn"])
def test_latitude_round_trip(name):
    ell = pm.Ellipsoid.from_name(name)

    for lat in (-90, -89.99, -60, -1, 0, 30, 45, 75, 89.9999, 90):
        assert pm.conformal2geodetic(pm.geodetic2conformal(lat, ell), ell) == approx(lat, abs=1e-9)
        assert pm.isometric2geodetic(pm.geodetic2isometric(lat, ell), ell) == approx(lat, abs=1e-9)
        assert pm.rectifying2geodetic(pm.geodetic2rectifying(lat, ell), ell) == approx(
            lat, abs=2e-6
        )


@pytest.mark.parametrize("name", ["wgs84", "saturn"])
def test_rectifying_is_meridian_distance(name):
    ell = pm.Ellipsoid.from_name(name)

    def distance(lat, n=2000):
        # Simpson's rule
        step = lat / n
        values = [pm.meridian(i * step, ell) for i in range(n + 1)]
        return (values[0] + values[-1] + 4 * sum(values[1:-1:2]) + 2 * sum(values[2:-1:2])) * step

    for lat in (10, 40, 70):
        expected = 90 * distance(lat) / distance(90)
        assert pm.geodetic2rectifying(lat, ell) == approx(expected, abs=2e-6)


def test_float32_pole():
    np = pytest.importorskip("numpy")

    for lat in (np.float32(90), np.float32(-90), np.array([90, -90, 45], dtype=np.float32)):
        for func in (
            pm.geodetic2parametric,
            pm.parametric2geodetic,
            pm.conformal2geodetic,
            pm.geodetic2conformal,
            lambda v: pm.geodetic2geocentric(v, 0),
            lambda v: pm.geocentric2geodetic(v, 0),
        ):
            assert func(lat) == approx(func(np.float64(lat)), abs=1e-3)
        np.testing.assert_allclose(
            pm.geodetic2isometric(lat), pm.geodetic2isometric(np.float64(lat)), rtol=1e-5
        )


def test_latitude_lists():
    np = pytest.importorskip("numpy")

    for func in (
        pm.geodetic2isometric,
        pm.isometric2geodetic,
        pm.geodetic2conformal,
        pm.conformal2geodetic,
        pm.geodetic2rectifying,
        pm.rectifying2geodetic,
        pm.geodetic2authalic,
        pm.authalic2geodetic,
        pm.geodetic2parametric,
        pm.parametric2geodetic,
    ):
        np.testing.assert_array_equal(
            func([0.1, 0.2], deg=False), func(np.array([0.1, 0.2]), deg=False)
        )


def test_spherical():
    np = pytest.importorskip("numpy")

    radius = np.array([6400000, 6500000])
    expected = pm.spherical2geodetic(np.array([10, 20]), 0, radius)
    out = pm.spherical2geodetic(np.array([10, 20], np.int32), 0, radius.astype(np.int32))
    for a, b in zip(out, expected):
        assert a == approx(b)

    assert pm.geodetic2spherical(90 - 1e-7, 0, 0)[0] == approx(90 - 1e-7, abs=1e-9)


@pytest.mark.parametrize("lat", [90, -90])
def test_observer_at_pole(lat, internal):
    """the same as very close to the pole"""

    near = lat * (1 - 1e-9)
    for func in (pm.azel2radec, pm.radec2azel):
        out = func(30, 40, lat, 20, T, force_non_astropy=internal)
        assert out == approx(func(30, 40, near, 20, T, force_non_astropy=internal), abs=1e-5)


def test_zenith():
    lat, lon = -30.648291030163413, 103.83433323422554
    ra, dec = pm.azel2radec(10, 90, lat, lon, T, force_non_astropy=True)

    assert pm.radec2azel(ra, dec, lat, lon, T, force_non_astropy=True)[1] == approx(90, abs=1e-6)


def test_string_with_offset(internal):
    text = "2020-01-01T05:00:00+05:00"
    aware = datetime(2020, 1, 1, 5, tzinfo=timezone(timedelta(hours=5)))

    for func, args in (
        (pm.azel2radec, (30, 40, 50, 60)),
        (pm.radec2azel, (30, 40, 50, 60)),
        (pm.eci2ecef, (7e6, 1e6, 2e6)),
        (pm.ecef2teme, (7e6, 1e6, 2e6)),
        (pm.eci2ecef_state, (7e6, 1e6, 2e6, 1e3, 2e3, 3e3)),
        (pm.datetime2sidereal, (0.1,)),
    ):
        args = (text, *args) if func is pm.datetime2sidereal else (*args, text)
        out = func(*args, force_non_astropy=internal)
        args = tuple(aware if v is text else v for v in args)
        assert out == approx(func(*args, force_non_astropy=internal), rel=1e-12)


def test_missing_time(internal):
    pd = pytest.importorskip("pandas")

    times = pd.Series(pd.to_datetime(["2020-01-01T05:00+05:00", None]))
    for time in (times, list(times)):
        x = pm.eci2ecef(7e6, 0, 0, time, force_non_astropy=internal)[0]
        t = datetime(2020, 1, 1)
        assert x[0] == approx(pm.eci2ecef(7e6, 0, 0, t, force_non_astropy=internal)[0])
        assert isnan(x[1])

    assert isnan(pm.eci2ecef(7e6, 0, 0, pd.NaT, force_non_astropy=internal)[0])


@pytest.mark.parametrize("name", ["eci2ecef", "ecef2eci", "teme2ecef", "ecef2teme"])
def test_position_types(name, internal):
    np = pytest.importorskip("numpy")
    pd = pytest.importorskip("pandas")

    v = np.array([6.4e6, 7e6])
    for state in (False, True):
        func = getattr(pm, name + "_state" * state)
        rest = (1.0, 2.0, 3.0) if state else ()
        expected = func(v, v, 0.0, *rest, T, force_non_astropy=internal)
        for kind in (list, pd.Series):
            out = func(kind(v), kind(v), 0.0, *rest, T, force_non_astropy=internal)
            np.testing.assert_allclose(out, expected, rtol=1e-14)


def test_sidereal_array(internal):
    np = pytest.importorskip("numpy")

    times = np.array([T, T + timedelta(hours=1)])
    out = pm.datetime2sidereal(times, 0.1, force_non_astropy=internal)
    expected = [pm.datetime2sidereal(t, 0.1, force_non_astropy=internal) for t in times]
    assert list(out) == approx(expected)


def test_enu2aer_keeps_type():
    np = pytest.importorskip("numpy")

    e, n, u = np.array([1.0, -1e-4, 5.0]), np.array([2.0, -1e-4, -3.0]), np.array([1.0, 2.0, 0.0])
    expected = pm.enu2aer(e, n, u)
    assert expected[0][1] == 0

    masked = pm.enu2aer(np.ma.array(e, mask=[0, 0, 1]), n, u)
    assert masked[2].mask.tolist() == [False, False, True]

    pd = pytest.importorskip("pandas")
    e, n, u = pd.Series(e), pd.Series(n), pd.Series(u)
    for func, args in (
        (pm.enu2aer, (e, n, u)),
        (pm.ned2aer, (n, e, -u)),
        (pm.nwu.nwu2aer, (n, -e, u)),
        (pm.sez.sez2aer, (-n, e, u)),
    ):
        out = func(*args)
        assert all(isinstance(v, pd.Series) for v in out)
        np.testing.assert_allclose(out, expected)
    assert isinstance(pm.geodetic2aer(e, n, u, 0, 0, 0)[0], pd.Series)
    assert isinstance(pm.geodetic2conformal(e), pd.Series)


def test_line_of_sight_missing():
    point, missing = (7e6, 0, 0), (float("nan"),) * 3

    assert pm.line_of_sight(*point, *missing) is False
    assert pm.line_of_sight(*missing, *point) is False


@pytest.mark.parametrize("name", ["wgs84", "mars", "saturn"])
@pytest.mark.parametrize("alt", [-400, -50, 10, 5e5, 2e6])
def test_ray_from_surface_at_altitude(name, alt):
    ell = pm.Ellipsoid.from_name(name)

    for lat in range(-90, 91, 10):
        x = pm.geodetic2ecef(lat, 20, alt, ell)
        for tilt in (0, 40, 80):
            e, n, u = pm.aer2enu(30, tilt - 90, 1)
            down = pm.enu2uvw(e, n, u, lat, 20)
            assert pm.ray_intersection(*x, *down, alt, ell)[3] == approx(0, abs=1e-5)
            # from just below, the ray comes out on the other side
            below = pm.geodetic2ecef(lat, 20, alt - 1, ell)
            end = pm.ray_intersection(*below, *down, alt, ell)
            assert end[3] > 1e5
            assert pm.ecef2geodetic(*end[:3], ell)[2] == approx(alt, abs=1e-3)
        up = pm.enu2uvw(0, 0, 1, lat, 20)
        assert isnan(pm.ray_intersection(*x, *up, alt, ell)[3])


@pytest.mark.parametrize("name", ["wgs84", "saturn", "moon"])
def test_tangent_point_near_center(name):
    """the lowest of points along the line"""

    ell = pm.Ellipsoid.from_name(name)
    a = ell.semimajor_axis

    for lat in (5, 20, 50, 90):
        x = pm.geodetic2ecef(lat, 0, 0.1 * a, ell)
        for tilt in (0, 0.01, 0.3, 3, 14, 40):
            e, n, u = pm.aer2enu(70, tilt - 90, 1)
            d = pm.enu2uvw(e, n, u, lat, 0)
            *point, distance = pm.tangent_point(*x, *d, ell)
            lowest = pm.ecef2geodetic(*point, ell)[2]
            for k in range(-50, 51):
                s = distance + 0.002 * k * a
                p = [i + s * j for i, j in zip(x, d)]
                assert lowest <= pm.ecef2geodetic(*p, ell)[2] + 1e-9 * a


@pytest.mark.parametrize("name", ["wgs84", "jupiter"])
@pytest.mark.parametrize("difference", [0.01, 0.05, 0.1, 0.3, 1, 10])
def test_refraction_close_object(name, difference):
    ell = pm.Ellipsoid.from_name(name)
    air = "optical" if name == "wgs84" else (1e-4, 27e3)

    for h0 in (0, 1000):
        for el in range(1, 90):
            out = pm.apparent_elevation(el, h0, h0 + difference, air, ell)
            assert out == approx(el, abs=0.01)


def test_eci2aer_ellipsoid():
    ell = pm.Ellipsoid.from_name("jupiter")
    aer = (30, 40, 1e7)

    eci = pm.aer2eci(*aer, 10, 20, 30, T, ell)
    assert pm.eci2aer(*eci, 10, 20, 30, T, ell) == approx(aer, rel=1e-6)


def test_vdist_mixed_radians():
    np = pytest.importorskip("numpy")

    lat = np.array([0.3, 0.4])
    expected = pm.vincenty.vdist(np.array([0.1, 0.1]), 0.2, lat, 0.5, deg=False)
    for a, b in ((0.1, lat), (0.1, [0.3, 0.4])):
        np.testing.assert_allclose(pm.vincenty.vdist(a, 0.2, b, 0.5, deg=False), expected)
    pm.vincenty.vdist(lat, 0.2, 0.1, 0.5, deg=False)
    with pytest.raises(ValueError):
        pm.vincenty.vdist(0.1, 0.2, np.array([0.3, 2]), 0.5, deg=False)


def test_vreckon_float32():
    """must end, although rounding keeps the iteration from settling"""

    np = pytest.importorskip("numpy")

    rng = np.random.default_rng(0)
    args = [rng.uniform(a, b, 20000) for a, b in ((-90, 90), (-180, 180), (1, 1e7), (0, 360))]
    lat, _ = pm.vincenty.vreckon(*(v.astype(np.float32) for v in args))
    np.testing.assert_allclose(lat, pm.vincenty.vreckon(*args)[0], atol=1e-2)


def test_direct_shapes():
    pytest.importorskip("numpy")

    for func in (pm.vincenty.vreckon, pm.lox.loxodrome_direct):
        lat, lon = func(10, [20, 30], 1e5, 50)
        assert lat.shape == lon.shape == (2,)


def test_loxodrome_unit_ellipsoid():
    earth = pm.Ellipsoid.from_name("wgs84")
    a = earth.semimajor_axis
    unit = pm.Ellipsoid(1, earth.semiminor_axis / a)

    for lat2 in (10, 10.0001, 60):
        dist, az = pm.lox.loxodrome_inverse(10, 20, lat2, 80, earth)
        assert pm.lox.loxodrome_inverse(10, 20, lat2, 80, unit) == approx((dist / a, az), rel=1e-9)
        assert pm.lox.loxodrome_direct(10, 20, dist / a, az, unit) == approx((lat2, 80), rel=1e-9)


@pytest.mark.parametrize(
    "lat1, lat2, dlon, dist", [(89.9992, 89.99995, 40, 86.385), (89.9995, 89.99995, 40, 52.522)]
)
def test_loxodrome_near_pole(lat1, lat2, dlon, dist):
    """reference: numerical integration of isometric latitude"""

    out, az = pm.lox.loxodrome_inverse(lat1, 0, lat2, dlon)
    assert out == approx(dist, abs=1e-3)
    assert pm.lox.loxodrome_direct(lat1, 0, out, az) == approx((lat2, dlon), abs=1e-5)


def test_loxodrome_poles():
    inverse, direct = pm.lox.loxodrome_inverse, pm.lox.loxodrome_direct
    quarter = pm.meridian_dist(90) if hasattr(pm, "meridian_dist") else pm.lox.meridian_dist(90)

    # over the pole, and from the pole
    assert direct(89, 0, 500e3, 0) == approx((86.523439, 180), abs=1e-6)
    assert direct(90, 10, 500e3, 180) == approx((85.523391, 10), abs=1e-6)
    assert direct(0, 10, quarter, 0) == approx((90, 10), abs=1e-6)
    assert isnan(direct(89, 0, 500e3, 45)[1])
    # the same point
    assert inverse(90, 0, 90, 50)[0] == approx(0, abs=1e-6)
    assert inverse(80, 5, 90, 50)[1] == approx(0, abs=1e-6)


def test_loxodrome_azimuth_range():
    for lon in (-0.2, 0.5):
        az = pm.lox.loxodrome_inverse(0.1, 0.2, 0.3, lon, deg=False)[1]
        assert 0 <= az < 6.2832


def test_radian_lists():
    np = pytest.importorskip("numpy")

    for func, n in (
        (pm.lox.departure, 3),
        (pm.lox.meanm, 2),
        (pm.lox.meridian_arc, 2),
        (pm.lox.loxodrome_direct, 4),
        (pm.haversine.anglesep_meeus, 4),
        (pm.haversine.anglesep, 4),
    ):
        args = [[0.1 * i + 0.1, 0.15 * i + 0.2] for i in range(n)]
        expected = func(*(np.array(v) for v in args), deg=False)
        np.testing.assert_array_equal(func(*args, deg=False), expected)


def test_areaquad_all_around():
    full = pm.areaquad(-90, 0, 90, 360)

    for lon in range(-180, 181):
        for lon1 in (lon + 0.18, lon * 1.01):
            assert pm.areaquad(-90, lon1, 90, lon1 + 360) == approx(full)
            west, east = (pm.mathfun.radians(v) for v in (lon1, lon1 + 360))
            half = pm.mathfun.radians(90)
            assert pm.areaquad(-half, west, half, east, deg=False) == approx(full)
    assert pm.areaquad(0, 10, 10, 10) == 0
    assert pm.areaquad(0, 170, 10, -170) == approx(pm.areaquad(0, 0, 10, 20))


def test_scxsc_very_large_circle():
    """results must be on both circles, in either order"""

    ell = pm.Ellipsoid.from_name("saturn")
    first = (0.989626, 10.144663, 169140205.769288)
    second = (27.659984, -75.477096, 97444488.07557)

    lat, lon = pm.scxsc(*first, *second, ell)
    for circle in (first, second):
        for la, lo in zip(lat, lon):
            dist = pm.karney.geodesic_inverse(la, lo, *circle[:2], ell=ell)[0]
            assert dist == approx(circle[2], abs=1e-3)
    other = pm.scxsc(*second, *first, ell)
    assert list(other[0]) == approx(list(lat)[::-1])


def test_geodesic_inverse_rounding():
    args = (-60.053064347668, 0, -60.05306434766799, 1e-9)
    assert pm.karney.geodesic_inverse(*args)[0] == approx(5.57e-5, rel=1e-2)

    np = pytest.importorskip("numpy")
    dist = pm.karney.geodesic_inverse(*(np.array([v, v]) for v in args))[0]
    assert dist == approx(5.57e-5, rel=1e-2)


def test_nvector_precision():
    assert pm.nvector2geodetic(*pm.geodetic2nvector(89.9999999, 10)) == approx(
        (89.9999999, 10), abs=1e-12
    )

    for lat in range(-80, 81, 7):
        a, b = pm.geodetic2nvector(lat, 11), pm.geodetic2nvector(lat / 3 + 1, 77)
        pole = pm.nvector._norm3(*pm.nvector._cross3(*a, *b))
        quarter = pm.nvector_cross_track_distance(*a, *b, *pole, radius=1)
        assert quarter == approx(1.5707963267948966)
