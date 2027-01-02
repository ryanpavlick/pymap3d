from math import isnan, nan, radians

import pymap3d as pm
import pytest
from pytest import approx

# latitude, longitude, zone, easting, northing from the exact projection of PyGeodesy 26.12.29
EXACT = [
    (42, -82, 17, 417181.9307516, 4650259.8475773),
    (-33.9, 18.4, 34, 259583.2216604, 6245888.0454408),
    (0, 3, 31, 500000.0, 0.0),
    (60.4, 5.3, 32, 296191.5469547, 6701684.4751258),
    (78.2, 15.6, 33, 513696.945417, 8680760.0531956),
    (-79.5, -179.9, 1, 441025.3573747, 1172753.1372381),
    (83.9, -30, 26, 464424.3198104, 9317856.4661483),
    (51.5, -25, 31, -1423225.2704642, 6086671.2845921),
]


@pytest.mark.parametrize("lat, lon, zone, easting, northing", EXACT)
def test_exact(lat, lon, zone, easting, northing):
    e, n, number, north = pm.geodetic2utm(lat, lon, zone)
    assert (e, n) == approx((easting, northing), abs=1e-6)
    assert number == zone and isinstance(number, int)
    assert north is (lat >= 0)
    assert pm.utm2geodetic(e, n, number, north) == approx((lat, lon), abs=1e-12)

    out = pm.geodetic2utm(radians(lat), radians(lon), zone, deg=False)
    assert out[:2] == approx((easting, northing), abs=1e-6)
    out = pm.utm2geodetic(easting, northing, zone, lat >= 0, deg=False)
    assert out == approx((radians(lat), radians(lon)), abs=1e-12)


@pytest.mark.parametrize(
    "lat, lon, zone",
    [
        (0, -180, 1),
        (0, 180, 1),
        (0, 179.999, 60),
        (0, 0, 31),
        (-10, -0.001, 30),
        (55.9, 5, 31),
        (56, 5, 32),
        (60, 2.9, 31),
        (64, 5, 31),
        (72, 8.9, 31),
        (72, 9, 33),
        (78, 21, 35),
        (84, 33, 37),
        (78, 42, 38),
        (78, -1, 30),
        (71.9, 10, 32),
        (42, 278, 17),
        (nan, 10, 0),
        (10, nan, 0),
    ],
)
def test_zone(lat, lon, zone):
    found = pm.utm_zone(lat, lon)
    assert found == zone and isinstance(found, int)


def test_one_grid():
    """a path over the edge of a zone, and over the equator"""
    a = pm.geodetic2utm(0.001, 5.999)
    b = pm.geodetic2utm(-0.001, 6.001, zone=a[2], north=True)
    assert pm.geodetic2utm(-0.001, 6.001)[2:] == (32, False)
    assert b[2:] == (31, True)
    assert b[1] == approx(-a[1], abs=0.01)
    assert b[0] - a[0] == approx(222.7, abs=0.5)
    assert pm.utm2geodetic(*b) == approx((-0.001, 6.001), abs=1e-12)


def test_far():
    """not within reach of the series"""
    assert all(isnan(v) for v in pm.geodetic2utm(10, 100, 31)[:2])
    assert all(isnan(v) for v in pm.geodetic2utm(nan, 100)[:2])
    assert all(isnan(v) for v in pm.utm2geodetic(5e7, 0, 31))
    assert all(isnan(v) for v in pm.utm2geodetic(5e5, 0, 0))
    lat, lon, zone = 10, 62.9, 31
    e, n, *grid = pm.geodetic2utm(lat, lon, zone)
    assert pm.utm2geodetic(e, n, *grid) == approx((lat, lon), abs=1e-9)
    # a pole is on all meridians
    assert pm.geodetic2utm(90, 50, 31)[0] == approx(500000)


def test_wrong():
    for zone in (61, -1, 10.5):
        with pytest.raises(ValueError, match="zone"):
            pm.geodetic2utm(0, 0, zone)
        with pytest.raises(ValueError, match="zone"):
            pm.utm2geodetic(5e5, 0, zone)
    with pytest.raises(TypeError, match="north"):
        pm.utm2geodetic(5e5, 0, 31, "S")
    with pytest.raises(TypeError, match="zone"):
        pm.utm2geodetic(5e5, 0, None)
    with pytest.raises(TypeError, match="zone"):
        pm.utm2geodetic(5e5, 0, "31N")


def test_arrays():
    np = pytest.importorskip("numpy")
    lat, lon, zone, easting, northing = np.array(EXACT).T
    e, n, number, north = pm.geodetic2utm(lat.reshape(2, 4), lon.reshape(2, 4), zone.reshape(2, 4))
    assert e.shape == n.shape == number.shape == north.shape == (2, 4)
    assert number.dtype.kind == "i" and north.dtype == bool
    assert e.ravel() == approx(easting, abs=1e-6)
    assert n.ravel() == approx(northing, abs=1e-6)
    out = pm.utm2geodetic(e, n, number, north)
    assert out[0].ravel() == approx(lat, abs=1e-12)

    # lists, one zone for all, and single precision
    e, n, number, north = pm.geodetic2utm([42, 43], [-82, -81], 17)
    assert list(number) == [17, 17]
    single = pm.geodetic2utm(np.float32([42, 43]), np.float32([-82, -81]), 17)
    assert single[0] == approx(e, abs=1e-6)
    lat, lon = pm.utm2geodetic(list(e), list(n), 17)
    assert (list(lat), list(lon)) == (approx([42, 43]), approx([-82, -81]))


@pytest.mark.parametrize("model", ["grs80", "clarke1866", "intl"])
def test_proj(model):
    pyproj = pytest.importorskip("pyproj")
    names = {"grs80": "grs80", "clarke1866": "clrk66", "intl": "intl"}
    ell = pm.Ellipsoid.from_name({"intl": "international1924"}.get(model, model))
    for lat, lon, zone, _, _ in EXACT:
        south = "" if lat >= 0 else "+south"
        proj = pyproj.Proj(
            f"+proj=utm +zone={zone} +ellps={names[model].upper() if model == 'grs80' else names[model]} {south}"
        )
        assert pm.geodetic2utm(lat, lon, zone, ell=ell)[:2] == approx(proj(lon, lat), abs=1e-3)
