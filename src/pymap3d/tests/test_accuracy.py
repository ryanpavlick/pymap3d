"""Conversions that had errors of millimeters or more"""

from math import atan, atanh, asin, degrees, hypot, radians, sin, sqrt

import pymap3d as pm
import pymap3d.rsphere as rsphere
import pytest
from pytest import approx

MODELS = ["wgs84", "mars", "jupiter"]
# degrees of latitude for 0.1 mm on Earth
TOL = 1e-9


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("lat", [-80, -45, 1e-6, 10, 45, 75])
def test_authalic(name, lat):
    ell = pm.Ellipsoid.from_name(name)
    e = ell.eccentricity

    def q(s):
        return (1 - e**2) * (s / (1 - (e * s) ** 2) + atanh(e * s) / e)

    exact = degrees(asin(q(sin(radians(lat))) / q(1)))

    tol = 1e-7 if name == "jupiter" else TOL
    assert pm.geodetic2authalic(lat, ell) == approx(exact, abs=tol)
    assert pm.authalic2geodetic(exact, ell) == approx(lat, abs=tol)


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("alt", [-10e3, 0, 100e3, 4e7])
@pytest.mark.parametrize("lat", [-90, -60, 0, 45, 89])
def test_geocentric(name, alt, lat):
    ell = pm.Ellipsoid.from_name(name)
    x, y, z = pm.geodetic2ecef(lat, 0, alt, ell)
    geocentric = degrees(atan(z / hypot(x, y))) if abs(lat) < 90 else lat

    assert pm.geodetic2geocentric(lat, alt, ell) == approx(geocentric, abs=TOL)
    assert pm.geocentric2geodetic(geocentric, alt, ell) == approx(lat, abs=TOL)


def test_equal_volume_radius():
    ell = pm.Ellipsoid.from_name("wgs84")
    assert rsphere.eqavol() ** 3 == approx(ell.semimajor_axis**2 * ell.semiminor_axis, rel=1e-14)


@pytest.mark.parametrize("lat", [-89, -45, 10, 60])
def test_ecef2geodetic_deep(lat):
    alt = -5000e3
    xyz = pm.geodetic2ecef(lat, 20, alt)
    out = pm.ecef2geodetic(*xyz)

    assert out == approx((lat, 20, alt), abs=TOL * 10)
    assert sqrt(sum((a - b) ** 2 for a, b in zip(pm.geodetic2ecef(*out), xyz))) < 1e-6

    np = pytest.importorskip("numpy")
    arrays = pm.ecef2geodetic(*(np.array([v, 7e6]) for v in xyz))
    assert [float(v[0]) for v in arrays] == approx(out)
