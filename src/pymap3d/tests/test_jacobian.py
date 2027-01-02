from math import isnan, radians

import pytest

import pymap3d as pm

MARS = pm.Ellipsoid.from_name("mars")


def _check(matrix, function, inputs, steps):
    """Compare with differences of the conversion"""
    for j, step in enumerate(steps):
        low, high = ([v + s * step * (i == j) for i, v in enumerate(inputs)] for s in (-1, 1))
        for row, a, b in zip(matrix, function(*low), function(*high)):
            size = max(abs(v) for v in row)
            assert row[j] == pytest.approx((b - a) / (2 * step), abs=2e-8 * size)


@pytest.mark.parametrize("deg", [True, False])
@pytest.mark.parametrize("ell", [None, MARS])
def test_differences(deg, ell):
    f = 1 if deg else radians(1)
    small = 1e-4 * f
    site = (40 * f, -100 * f, 300)

    point = (35 * f, -120 * f, 50e3)
    matrix = pm.geodetic2ecef_jacobian(*point, ell, deg=deg)
    _check(matrix, lambda *v: pm.geodetic2ecef(*v, ell, deg=deg), point, (small, small, 1))

    xyz = pm.geodetic2ecef(*point, ell, deg=deg)
    matrix = pm.ecef2geodetic_jacobian(*xyz, ell, deg=deg)
    _check(matrix, lambda *v: pm.ecef2geodetic(*v, ell, deg=deg), xyz, (10, 10, 10))

    look = (70 * f, 33 * f, 200e3)
    matrix = pm.aer2enu_jacobian(*look, deg=deg)
    _check(matrix, lambda *v: pm.aer2enu(*v, deg=deg), look, (small, small, 1))

    enu = pm.aer2enu(*look, deg=deg)
    matrix = pm.enu2aer_jacobian(*enu, deg=deg)
    _check(matrix, lambda *v: pm.enu2aer(*v, deg=deg), enu, (1, 1, 1))

    matrix = pm.aer2ecef_jacobian(*look, *site[:2], deg=deg)
    _check(matrix, lambda *v: pm.aer2ecef(*v, *site, ell, deg=deg), look, (small, small, 1))

    xyz = pm.aer2ecef(*look, *site, ell, deg=deg)
    matrix = pm.ecef2aer_jacobian(*xyz, *site, ell, deg=deg)
    _check(matrix, lambda *v: pm.ecef2aer(*v, *site, ell, deg=deg), xyz, (1, 1, 1))


def test_undefined():
    azimuth, elevation, srange = pm.enu2aer_jacobian(0, 0, 5)
    assert all(isnan(v) for v in azimuth + elevation)
    assert srange == (0, 0, 1)
    assert all(isnan(v) for v in pm.enu2aer_jacobian(0, 0, 0)[2])

    latitude, longitude, altitude = pm.ecef2geodetic_jacobian(0, 0, 6.4e6)
    assert all(isnan(v) for v in longitude)
    assert not any(isnan(v) for v in latitude + altitude)


def test_covariance():
    np = pytest.importorskip("numpy")

    az, el, srange = 70, 33, 200e3
    sigma = 0.1, 0.2, 50
    cov = pm.rotate_covariance(np.diag(np.square(sigma)), pm.aer2enu_jacobian(az, el, srange))
    want = pm.aer2enu_covariance(az, el, srange, *sigma)
    np.testing.assert_allclose(cov, want, rtol=1e-12)


def test_arrays():
    np = pytest.importorskip("numpy")

    lat = [0, 45, 80]
    there = np.moveaxis(pm.geodetic2ecef_jacobian(lat, 10, 1e3), -1, 0)
    back = np.moveaxis(pm.ecef2geodetic_jacobian(*pm.geodetic2ecef(lat, 10, 1e3)), -1, 0)
    assert there.shape == (3, 3, 3)
    np.testing.assert_allclose(back @ there, np.broadcast_to(np.eye(3), (3, 3, 3)), atol=1e-9)
