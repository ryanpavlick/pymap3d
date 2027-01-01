from math import pi, radians, sin

import pymap3d as pm
import pymap3d.karney as karney
import pytest
from pytest import approx


def test_whole_ellipsoid():
    area = 510065621724088.5  # WGS84, from GeographicLib
    assert pm.areaquad(-90, -180, 90, 180) == approx(area, rel=1e-14)
    assert pm.areaquad(0, 0, 90, 360) == approx(area / 2, rel=1e-14)


def test_sphere():
    sphere = pm.Ellipsoid(1, 1)
    expected = (sin(radians(50)) - sin(radians(20))) * radians(30)
    assert pm.areaquad(20, 5, 50, 35, sphere) == approx(expected, rel=1e-14)


@pytest.mark.parametrize("name", ["wgs84", "jupiter"])
@pytest.mark.parametrize("lat", [-89, -30, 0, 45, 75])
def test_small_cell(name, lat):
    """For small cells, parallels are nearly geodesics, and radii of curvature are constant"""
    ell = pm.Ellipsoid.from_name(name)
    size = 1e-3
    area = pm.areaquad(lat - size / 2, 10, lat + size / 2, 10 + size, ell)

    flat = pm.meridian(lat, ell) * pm.parallel(lat, ell) * radians(size) ** 2
    assert area == approx(flat, rel=1e-9)


def test_same_as_polygon():
    """with many points along the parallels, the geodesic polygon follows them"""
    lons = [i / 20 for i in range(201)]
    lats = [30.0] * 201 + [40.0] * 201
    area, _ = karney.geodesic_area(lats, lons + lons[::-1])
    assert pm.areaquad(30, 0, 40, 10) == approx(abs(area), rel=1e-6)


def test_longitude_and_order():
    area = pm.areaquad(0, 0, 1, 20)
    assert pm.areaquad(1, 0, 0, 20) == approx(area)
    assert pm.areaquad(0, 170, 1, -170) == approx(area)
    assert pm.areaquad(0, 350, 1, 10) == approx(area)
    assert pm.areaquad(0, 20, 1, 0) == approx(pm.areaquad(0, 0, 1, 340))
    assert pm.areaquad(0, 5, 1, 5) == 0
    assert isinstance(area, float)
    assert pm.areaquad(0, 0, radians(1), pi / 9, deg=False) == approx(area)


def test_grid():
    np = pytest.importorskip("numpy")

    lat = np.linspace(-90, 90, 181)
    area = pm.areaquad(lat[:-1, None], np.arange(0, 360, 2), lat[1:, None], np.arange(2, 362, 2))
    assert area.shape == (180, 180)
    assert area.sum() == approx(pm.areaquad(-90, 0, 90, 360), rel=1e-13)
    assert pm.areaquad([0, 1], 0, [1, 2], 1).shape == (2,)
