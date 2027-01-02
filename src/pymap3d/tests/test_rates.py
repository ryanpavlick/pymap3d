from datetime import datetime, timedelta
from math import isnan, radians, sqrt

import pymap3d as pm
import pytest
from pytest import approx

OBSERVER = (42, -82, 200)
# ECEF position and velocity of a target in view of the observer
TARGET = (0.9e6, -5.0e6, 4.9e6, 3000.0, -4000.0, -5000.0)


def moved(state, dt):
    return [p + v * dt for p, v in zip(state[:3], state[3:])]


def test_known():
    # 1 km to the north, moving east, up and away
    assert pm.enu2aer_state(0, 1000, 0, 10, 0, 0, deg=False) == approx((0, 0, 1000, 0.01, 0, 0))
    assert pm.enu2aer_state(0, 1000, 0, 0, 0, 10, deg=False) == approx((0, 0, 1000, 0, 0.01, 0))
    assert pm.enu2aer_state(0, 1000, 0, 0, 10, 0, deg=False) == approx((0, 0, 1000, 0, 0, 10))

    # flying level toward and away from the observer, at 45 degrees elevation
    _, el, srange, az_rate, el_rate, range_rate = pm.enu2aer_state(0, 1000, 1000, 0, -10, 0)
    assert (el, srange) == approx((45, 1000 * sqrt(2)))
    assert (radians(el_rate), range_rate) == approx((0.005, -10 / sqrt(2)))
    assert az_rate == approx(0)
    assert pm.enu2aer_state(0, 1000, 1000, 0, 10, 0)[4] == approx(-el_rate)


@pytest.mark.parametrize("deg", [True, False])
def test_rate_is_change_of_position(deg):
    lat0, lon0, h0 = OBSERVER
    observer = OBSERVER if deg else (radians(lat0), radians(lon0), h0)
    dt = 0.01

    out = pm.ecef2aer_state(*TARGET, *observer, deg=deg)
    assert out[1] > 0
    assert out[:3] == approx(pm.ecef2aer(*TARGET[:3], *observer, deg=deg))

    before, after = (pm.ecef2aer(*moved(TARGET, t), *observer, deg=deg) for t in (-dt, dt))
    for rate, a, b in zip(out[3:], before, after):
        assert abs(rate) > 1e-4
        assert rate == approx((b - a) / (2 * dt), rel=1e-6)


@pytest.mark.parametrize("deg", [True, False])
@pytest.mark.parametrize("ell", [None, pm.Ellipsoid.from_name("mars")])
def test_round_trip(deg, ell):
    lat0, lon0, h0 = OBSERVER
    observer = OBSERVER if deg else (radians(lat0), radians(lon0), h0)

    out = pm.ecef2aer_state(*TARGET, *observer, ell, deg=deg)
    assert pm.aer2ecef_state(*out, *observer, ell, deg=deg) == approx(TARGET)

    enu = (-3000.0, 400.0, 500.0, 60.0, -70.0, 8.0)
    assert pm.aer2enu_state(*pm.enu2aer_state(*enu, deg=deg), deg=deg) == approx(enu)


def test_overhead():
    # straight up, moving up: angles don't change
    assert pm.enu2aer_state(0, 0, 1000, 0, 0, 10) == approx((0, 90, 1000, 0, 0, 10))

    # straight up, moving sideways: azimuth jumps, but the range is known
    *_, az_rate, el_rate, range_rate = pm.enu2aer_state(0, 0, 1000, 5, 0, 10)
    assert isnan(az_rate) and isnan(el_rate)
    assert range_rate == approx(10)

    # also if only overhead except for rounding
    lat0, lon0, h0 = OBSERVER
    x, y, z = pm.geodetic2ecef(lat0, lon0, 700e3)
    v = pm.enu2ecefv(7000, 0, 0, lat0, lon0)
    *_, az_rate, el_rate, range_rate = pm.ecef2aer_state(x, y, z, *v, *OBSERVER)
    assert isnan(az_rate) and isnan(el_rate)
    assert range_rate == approx(0, abs=1e-6)


def test_at_observer():
    assert pm.enu2aer_state(0, 0, 0, 0, 0, 0) == approx((0, 0, 0, 0, 0, 0))
    for v in ((1, 0, 0), (0, 0, 1)):
        assert all(isnan(rate) for rate in pm.enu2aer_state(0, 0, 0, *v)[3:])


def test_negative_range():
    with pytest.raises(ValueError):
        pm.aer2enu_state(0, 0, -1, 0, 0, 0)


def test_satellite_from_eci():
    """the rate includes the rotation of the Earth"""
    t = datetime(2026, 7, 1, 12)
    dt = 0.5
    eci = pm.ecef2eci_state(*TARGET, t, force_non_astropy=True)

    def look(seconds):
        when = t + timedelta(seconds=seconds)
        ecef = pm.eci2ecef(*moved(eci, seconds), when, force_non_astropy=True)
        return pm.ecef2aer(*ecef, *OBSERVER)

    ecef = pm.eci2ecef_state(*eci, t, force_non_astropy=True)
    out = pm.ecef2aer_state(*ecef, *OBSERVER)
    for rate, a, b in zip(out[3:], look(-dt), look(dt)):
        assert rate == approx((b - a) / (2 * dt), rel=1e-4)


def test_arrays():
    np = pytest.importorskip("numpy")

    e = np.array([[0.0, 100.0, 0.0], [-300.0, 0.0, 50.0]])
    with np.errstate(all="raise"):
        out = pm.enu2aer_state(e, 0, 1000, 5, [1, 2, 3], 0)
    assert all(v.shape == e.shape for v in out)
    for i in np.ndindex(e.shape):
        expected = pm.enu2aer_state(e[i], 0, 1000, 5, [1, 2, 3][i[1]], 0)
        assert [v[i] for v in out] == approx(expected, nan_ok=True)
    assert np.isnan(out[3]).tolist() == (e == 0).tolist()

    lat0 = np.array([41.0, 42.0])
    out = pm.ecef2aer_state(*TARGET, lat0, -82, 200)
    assert all(v.shape == (2,) for v in out)
    back = pm.aer2ecef_state(*out, lat0, -82, 200)
    for v, expected in zip(back, TARGET):
        assert v == approx(expected)

    assert all(v.shape == (1,) for v in pm.enu2aer_state([1], [2], [3], [4], [5], [6]))
    assert all(np.ndim(v) == 0 for v in pm.enu2aer_state(1, 2, 3, 4, 5, 6))

    # integers
    ints = [np.array([v]) for v in (3000, 4000, 5000, 10, 20, 30)]
    assert pm.enu2aer_state(*ints)[5] == approx(pm.enu2aer_state(3000, 4000, 5000, 10, 20, 30)[5])
