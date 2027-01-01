from math import cos, hypot, radians, sin

import pymap3d as pm
import pytest
from pytest import approx

ell = pm.Ellipsoid.from_name("wgs84")
A = ell.semimajor_axis


@pytest.mark.parametrize(
    "lat,curvature",
    [(0, A), (90, 0), (-90, 0), (45.0, 4517590.87884893), (-45, 4517590.87884893)],
)
def test_rcurve_parallel(lat, curvature):
    assert pm.parallel(lat) == approx(curvature, abs=1e-9, rel=1e-6)


def test_numpy_parallel():
    pytest.importorskip("numpy")
    assert pm.parallel([0, 90]) == approx([A, 0], abs=1e-9, rel=1e-6)


@pytest.mark.parametrize(
    "lat,curvature",
    [
        (0, 6335439.327),
        (90, 6399593.6258),
        (-90, 6399593.6258),
        (45.0, 6367381.8156),
        (-45, 6367381.8156),
    ],
)
def test_rcurve_meridian(lat, curvature):
    assert pm.meridian(lat) == approx(curvature)


def test_numpy_meridian():
    pytest.importorskip("numpy")
    assert pm.meridian([0, 90]) == approx([6335439.327, 6399593.6258])


def test_numpy_transverse():
    pytest.importorskip("numpy")
    assert pm.transverse([-90, 0, 90]) == approx([6399593.6258, A, 6399593.6258])


@pytest.mark.parametrize("model", ["wgs84", "jupiter", "moon"])
@pytest.mark.parametrize("lat", [-90, -37.5, 0, 12, 45, 80, 90])
@pytest.mark.parametrize("azim", [0, 30, 90, 135, 180, 270, -60])
def test_rcurve_directional(model, lat, azim):
    """compare with the curvature from the equation of the surface, x²/a² + y²/a² + z²/b² = 1"""
    e = pm.Ellipsoid.from_name(model)
    a, b = e.semimajor_axis, e.semiminor_axis
    sl, cl = sin(radians(lat)), cos(radians(lat))
    sa, ca = sin(radians(azim)), cos(radians(azim))

    x, _, z = pm.geodetic2ecef(lat, 0, 0, e)
    # unit vector along the azimuth, at longitude zero
    t = (-sl * ca, sa, cl * ca)
    gradient = hypot(x / a**2, z / b**2)
    radius = gradient / ((t[0] ** 2 + t[1] ** 2) / a**2 + t[2] ** 2 / b**2)

    assert pm.directional(lat, azim, e) == approx(radius, rel=1e-12)
    assert pm.directional(radians(lat), radians(azim), e, deg=False) == approx(radius, rel=1e-12)


@pytest.mark.parametrize("lat", [0, 30, -45, 90])
def test_rcurve_directional_principal(lat):
    assert pm.directional(lat, 0) == approx(pm.meridian(lat), rel=1e-14)
    assert pm.directional(lat, 90) == approx(pm.transverse(lat), rel=1e-14)


def test_numpy_directional():
    np = pytest.importorskip("numpy")
    azim = [0, 45, 90]
    R = pm.directional(45, azim)
    assert R == approx([6367381.8156, 6378092.008, 6388838.290])
    # each latitude with each azimuth
    R2 = pm.directional(np.array([[45], [45]]), azim)
    assert R2.shape == (2, 3)
    assert R2[1] == approx(R)
