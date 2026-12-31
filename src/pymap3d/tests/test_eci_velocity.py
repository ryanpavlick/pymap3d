"""Velocity of the pure-Python ECI functions is not limited by the rounding of Julian date"""

from datetime import datetime, timedelta
from math import sqrt

import pymap3d as pm
import pytest
from pytest import approx

T0 = datetime(2019, 1, 4, 0, 0, 0, 123456)


def test_speed_of_earth_rotation():
    """a point fixed to the equator has the same speed in ECI at any time"""

    for i in range(50):
        t = T0 + timedelta(seconds=1234.567891 * i)
        v = pm.ecef2eci_state(6378137.0, 0.0, 0.0, 0.0, 0.0, 0.0, t, True)[3:]
        assert sqrt(sum(c**2 for c in v)) == approx(6378137.0 * 7.292115e-5, abs=5e-4)


def test_velocity_is_change_of_position():
    """over 20 minutes, for a point fixed in ECI"""

    xyz = (7e6, 1e5, 2e6)
    h = 300.0

    def position(seconds):
        return pm.eci2ecef(*xyz, T0 + timedelta(seconds=seconds), True)

    p = {k: position(k * h) for k in (-2, -1, 1, 2)}
    ref = [(8 * (p[1][i] - p[-1][i]) - (p[2][i] - p[-2][i])) / (12 * h) for i in range(3)]

    # the finite difference is good to about 1e-3
    assert pm.eci2ecef_state(*xyz, 0.0, 0.0, 0.0, T0, True)[3:] == approx(ref, abs=2e-3)


@pytest.mark.parametrize("func", [pm.eci2ecef_state, pm.ecef2eci_state])
def test_velocity_astropy(func):
    np = pytest.importorskip("numpy")
    pytest.importorskip("astropy")

    state = (7e6, 1e5, 2e6, 1e3, 7e3, 2e2)
    eop = {"delta_ut1": -0.0385, "xp": 0.0778, "yp": 0.2725}
    times = np.datetime64(T0) + np.arange(50) * np.timedelta64(1234567891, "us")

    out = np.array(func(*state, times, True, **eop))[3:]
    ref = np.array(func(*state, times))[3:]
    assert np.linalg.norm(out - ref, axis=0).max() < 2e-3
