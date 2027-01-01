from datetime import datetime, timedelta
from math import sqrt

import pymap3d as pm
import pytest
from pytest import approx

T0 = datetime(2024, 3, 5, 6, 7, 8)
MOTION = (7e6, 1e5, 2e6, -1e3, 7e3, 2e3, -8.0, 0.5, -3.0)
RATE = 7.292115e-5


@pytest.fixture(params=[True, False], ids=["python", "astropy"])
def force_non_astropy(request):
    if not request.param:
        pytest.importorskip("astropy")
    return request.param


def test_acceleration_is_change_of_velocity(force_non_astropy):
    """for constant acceleration in ECI"""
    r, v, a = MOTION[:3], MOTION[3:6], MOTION[6:]
    h = 20.0

    def velocity(k):
        s = k * h
        position = [p + q * s + w * s**2 / 2 for p, q, w in zip(r, v, a)]
        moving = [q + w * s for q, w in zip(v, a)]
        time = T0 + timedelta(seconds=s)
        return pm.eci2ecef_state(*position, *moving, time, force_non_astropy)[3:]

    u = {k: velocity(k) for k in (-3, -2, -1, 1, 2, 3)}
    ref = [
        (45 * (u[1][i] - u[-1][i]) - 9 * (u[2][i] - u[-2][i]) + (u[3][i] - u[-3][i])) / (60 * h)
        for i in range(3)
    ]

    out = pm.eci2ecef_accel(*MOTION, T0, force_non_astropy)
    assert out[6:] == approx(ref, abs=5e-6)
    assert out[:6] == approx(pm.eci2ecef_state(*MOTION[:6], T0, force_non_astropy))


def test_round_trip(force_non_astropy):
    ecef = pm.eci2ecef_accel(*MOTION, T0, force_non_astropy)
    assert pm.ecef2eci_accel(*ecef, T0, force_non_astropy) == approx(MOTION, rel=1e-9)
    assert all(isinstance(v, float) for v in ecef)


def test_fixed_to_earth(force_non_astropy):
    """a point on the equator accelerates toward the center, by the centripetal acceleration"""
    out = pm.ecef2eci_accel(6378137, 0, 0, 0, 0, 0, 0, 0, 0, T0, force_non_astropy)
    r, a = out[:3], out[6:]

    assert sqrt(sum(v**2 for v in a)) == approx(RATE**2 * 6378137, rel=1e-6)
    assert sum(p * q for p, q in zip(r, a)) == approx(-(RATE**2) * 6378137**2, rel=1e-6)


def test_earth_orientation_parameters():
    """the rotation axis is not exactly the z axis with polar motion"""
    eop = {"delta_ut1": -0.1, "xp": 0.2, "yp": 0.4}
    ecef = pm.eci2ecef_accel(*MOTION, T0, True, **eop)
    assert pm.ecef2eci_accel(*ecef, T0, True, **eop) == approx(MOTION, rel=1e-9)


def test_arrays(force_non_astropy):
    np = pytest.importorskip("numpy")

    times = [T0 + timedelta(hours=h) for h in range(3)]
    motion = np.array(MOTION)[:, None] * np.array([1.0, 1.1, 1.2])
    for func in (pm.eci2ecef_accel, pm.ecef2eci_accel):
        out = np.array(func(*motion, times, force_non_astropy))
        assert out.shape == (9, 3)
        for i, t in enumerate(times):
            one = func(*motion[:, i].tolist(), t, force_non_astropy)
            assert out[:, i] == approx(np.array(one), rel=1e-9)

        # scalars mixed with lists, and one time
        out = func(*MOTION[:8], [1.0, 2.0], T0, force_non_astropy)
        assert [v.shape for v in out] == [(2,)] * 9
