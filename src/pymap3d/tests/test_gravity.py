from math import isnan, radians, sin, sqrt

import pytest

import pymap3d as pm


@pytest.mark.parametrize(
    "model, equator, pole",
    [
        # NIMA TR8350.2, and Moritz (2000)
        ("wgs84", 9.7803253359, 9.8321849378),
        ("grs80", 9.7803267715, 9.8321863685),
    ],
)
def test_published(model, equator, pole):
    assert pm.normal_gravity(0, model=model) == pytest.approx(equator, abs=2e-10)
    assert pm.normal_gravity(90, model=model) == pytest.approx(pole, abs=2e-10)
    assert pm.normal_gravity(-90, model=model) == pytest.approx(pole, abs=2e-10)


@pytest.mark.parametrize("lat", [-80, -30, 15, 45, 60])
def test_somigliana(lat):
    """Closed formula for the surface of the ellipsoid, NIMA TR8350.2 equation 4-1"""
    square = sin(radians(lat)) ** 2
    want = 9.7803253359 * (1 + 0.00193185265241 * square) / sqrt(1 - 0.00669437999014 * square)
    assert pm.normal_gravity(lat) == pytest.approx(want, abs=1e-10)
    assert pm.normal_gravity(radians(lat), deg=False) == pytest.approx(want, abs=1e-10)


@pytest.mark.parametrize("lat", [0, 45, 90])
def test_altitude(lat):
    """Series of NIMA TR8350.2 equation 4-3, for small altitudes"""
    alt = 10e3
    a, f, m = 6378137.0, 1 / 298.257223563, 0.00344978650684
    square = sin(radians(lat)) ** 2
    factor = 1 - 2 / a * (1 + f + m - 2 * f * square) * alt + 3 * alt**2 / a**2
    want = pm.normal_gravity(lat) * factor
    assert pm.normal_gravity(lat, alt) == pytest.approx(want, abs=1e-6)


def test_geostationary():
    # gravity and centrifugal acceleration cancel
    assert pm.normal_gravity(0, 35786e3) == pytest.approx(0, abs=1e-4)


@pytest.mark.parametrize("lat", [0, 45, -90])
@pytest.mark.parametrize("alt", [-400, 0, 10e3, 400e3, 10000e3])
def test_geopotential(lat, alt):
    got = pm.altitude2geopotential(lat, alt)
    assert pm.geopotential2altitude(lat, got) == pytest.approx(alt, abs=1e-5)
    # its slope is gravity, which tilts away from the normal of the ellipsoid at high altitude
    slope = pm.altitude2geopotential(lat, alt + 10) - pm.altitude2geopotential(lat, alt - 10)
    assert slope / 20 * 9.80665 == pytest.approx(
        pm.normal_gravity(lat, alt), rel=5e-4 if alt > 1e6 else 2e-5
    )


def test_standard_atmosphere():
    # near latitude 45.5, where gravity is standard
    for alt in (1e3, 11e3, 80e3):
        want = 6356766 * alt / (6356766 + alt)
        assert pm.altitude2geopotential(45.5, alt) == pytest.approx(want, rel=1e-4)


def test_limits():
    assert isnan(pm.geopotential2altitude(0, 5e6))
    with pytest.raises(ValueError):
        pm.normal_gravity(0, model="mars")


def test_arrays():
    np = pytest.importorskip("numpy")

    got = pm.normal_gravity([[0], [90]], [0, 1e5, 2e5])
    assert got.shape == (2, 3)
    assert got[1, 2] == pytest.approx(pm.normal_gravity(90, 2e5))
    alt = pm.geopotential2altitude(10, [1e3, 6e6, np.nan])
    assert np.isnan(alt).tolist() == [False, True, True]
