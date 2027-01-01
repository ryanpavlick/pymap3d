"""Edge cases: poles, very large circles, unusual planets and types of input"""

from math import isnan

import pytest
from pytest import approx

import pymap3d as pm
import pymap3d.haversine
import pymap3d.lox
import pymap3d.vincenty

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


def test_vdist_mixed_radians():
    np = pytest.importorskip("numpy")

    lat = np.array([0.3, 0.4])
    expected = pm.vincenty.vdist(np.array([0.1, 0.1]), 0.2, lat, 0.5, deg=False)
    for a, b in ((0.1, lat), (0.1, [0.3, 0.4])):
        np.testing.assert_allclose(pm.vincenty.vdist(a, 0.2, b, 0.5, deg=False), expected)
    pm.vincenty.vdist(lat, 0.2, 0.1, 0.5, deg=False)
    with pytest.raises(ValueError):
        pm.vincenty.vdist(0.1, 0.2, np.array([0.3, 2]), 0.5, deg=False)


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
