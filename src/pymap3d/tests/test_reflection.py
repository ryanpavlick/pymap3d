from math import isnan

import pymap3d as pm
import pytest
from pytest import approx


@pytest.mark.parametrize("lat, lon, az", [(0, 0, 90), (40, -75, 30), (-89, 10, 200), (90, 0, 0)])
@pytest.mark.parametrize("el", [0.001, 0.5, 14, 16, 60, 89.999, 90])
@pytest.mark.parametrize("r1, r2", [(10, 2e7), (1e6, 1e6), (5e5, 1.5e11), (100, 30)])
@pytest.mark.parametrize("alt", [0, 3000, -50])
def test_known_reflection(lat, lon, az, el, r1, r2, alt):
    """two points in opposite directions at the same elevation"""
    q1 = pm.aer2ecef(az, el, r1, lat, lon, alt)
    q2 = pm.aer2ecef(az + 180, el, r2, lat, lon, alt)
    ref = pm.geodetic2ecef(lat, lon, alt)

    # rounding matters more near the horizon
    tol = 1e-3 if el < 0.01 else 1e-4
    assert pm.reflection_point(*q1, *q2, alt) == approx((*ref, r1 + r2), rel=1e-12, abs=tol)
    assert pm.reflection_point(*q2, *q1, alt) == approx((*ref, r1 + r2), rel=1e-12, abs=tol)


def test_other_ellipsoid():
    ell = pm.Ellipsoid.from_name("jupiter")
    q1 = pm.aer2ecef(30, 20, 1e7, 50, 10, 0, ell)
    q2 = pm.aer2ecef(210, 20, 1e9, 50, 10, 0, ell)
    ref = pm.geodetic2ecef(50, 10, 0, ell)
    assert pm.reflection_point(*q1, *q2, ell=ell)[:3] == approx(ref, abs=0.01)


def test_no_reflection():
    a = pm.geodetic2ecef(0, 0, 5e5)
    for b in (
        pm.geodetic2ecef(0, 180, 5e5),  # behind the Earth
        pm.geodetic2ecef(0, 90, 5e5),
        pm.geodetic2ecef(0, 1, -10),  # below the surface
        (float("nan"),) * 3,
    ):
        assert all(isnan(v) for v in pm.reflection_point(*a, *b))


def test_arrays():
    np = pytest.importorskip("numpy")

    a = pm.geodetic2ecef(10, 20, 5e5)
    lon = np.array([[20.0, 25.0, 30.0], [200.0, np.nan, 10.0]])
    b = pm.geodetic2ecef(np.full(lon.shape, 12.0), lon, np.full(lon.shape, 2e7))

    out = np.array(pm.reflection_point(*a, *b))
    assert out.shape == (4, 2, 3)
    for i in np.ndindex(lon.shape):
        one = pm.reflection_point(*a, *(float(v[i]) for v in b))
        assert out[(slice(None),) + i] == approx(np.array(one), nan_ok=True)


def test_reflection_and_line_of_sight():
    """there is a reflection only if the points can see each other"""
    np = pytest.importorskip("numpy")

    rng = np.random.default_rng(0)
    n = 5000
    a = pm.geodetic2ecef(
        rng.uniform(-90, 90, n), rng.uniform(-180, 180, n), 10 ** rng.uniform(1, 7, n)
    )
    b = pm.geodetic2ecef(
        rng.uniform(-90, 90, n), rng.uniform(-180, 180, n), 10 ** rng.uniform(1, 9, n)
    )
    found = np.isfinite(pm.reflection_point(*a, *b)[0])
    assert 0.2 < found.mean() < 0.8
    assert np.array_equal(found, pm.line_of_sight(*a, *b))
