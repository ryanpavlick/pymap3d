from datetime import datetime, timedelta
from math import cos, dist, hypot, isnan, nan, sin

import pymap3d as pm
import pytest
from pytest import approx

LIGHT = 299792458.0
RATE = 7.2921151467e-5
SITE = pm.geodetic2ecef(42, -82, 200)
LOOKS = [(90, 10), (270, 10), (0, 30), (200, 60), (123, 90)]


def satellite(az, el, srange=2.2e7):
    return pm.aer2ecef(az, el, srange, 42, -82, 200)


def turned(x, y, z, angle):
    """position of a point that is fixed to the Earth, after the Earth has turned"""
    return cos(angle) * x - sin(angle) * y, sin(angle) * x + cos(angle) * y, z


@pytest.mark.parametrize("uplink", [False, True])
@pytest.mark.parametrize("look", LOOKS)
def test_axes_that_do_not_rotate(look, uplink):
    """
    The same travel time is found in axes that don't rotate, by bisection

    The axes are those of ECEF when the signal leaves. The one that receives it has moved with the
    Earth when it arrives.
    """
    sat = satellite(*look)
    start, end = (SITE, sat) if uplink else (sat, SITE)

    low, high = 0.0, 1.0
    for _ in range(80):
        time = (low + high) / 2
        if LIGHT * time < dist(start, turned(*end, RATE * time)):
            low = time
        else:
            high = time

    *position, srange = pm.signal_path(*sat, *SITE, uplink=uplink)
    assert srange == approx(LIGHT * time, abs=1e-6)
    assert srange == approx(dist(position, SITE), abs=1e-7)
    assert position == approx(turned(*sat, RATE * time * (1 if uplink else -1)), abs=1e-6)


@pytest.mark.parametrize("look", LOOKS)
def test_known_formula(look):
    """first-order change of the distance (Ashby 2003)"""
    sat = satellite(*look)
    change = RATE * (sat[0] * SITE[1] - sat[1] * SITE[0]) / LIGHT
    srange = pm.signal_path(*sat, *SITE)[3]
    assert srange - dist(sat, SITE) == approx(change, abs=1e-3)
    back = pm.signal_path(*sat, *SITE, uplink=True)[3]
    assert back - dist(sat, SITE) == approx(-change, abs=1e-3)


def test_size():
    """the numbers that are given in the documentation, for GPS"""
    site = pm.geodetic2ecef(0, 0, 0)
    for az, sign in ((90, -1), (270, 1)):
        sat = pm.aer2ecef(az, 0, 25.78e6, 0, 0, 0)
        *position, srange = pm.signal_path(*sat, *site)
        assert hypot(*sat) == approx(26.56e6, rel=1e-3)
        assert 140 < dist(position, sat) < 175
        assert sign * (srange - dist(sat, site)) == approx(40, abs=1)


def test_eci():
    """the same with two times and conversion by way of ECI"""
    pytest.importorskip("numpy")
    sat = satellite(90, 10)
    *position, srange = pm.signal_path(*sat, *SITE)

    sent = datetime(2020, 1, 1, 12)
    received = sent + timedelta(seconds=float(srange) / LIGHT)
    eci = pm.ecef2eci(*sat, sent)
    # times are rounded to a microsecond
    assert pm.eci2ecef(*eci, received) == approx(position, abs=0.02)


def test_special():
    sat = satellite(90, 10)
    assert pm.signal_path(*sat, *SITE, rotation_rate=0) == approx((*sat, 2.2e7))
    assert pm.signal_path(*SITE, *SITE) == approx((*SITE, 0))
    out = pm.signal_path(nan, *sat[1:], *SITE)
    assert isnan(out[0]) and isnan(out[3])


def test_arrays():
    np = pytest.importorskip("numpy")
    az, el = np.array(LOOKS[:4], dtype=float).T.reshape(2, 2, 2)
    sats = satellite(az, el)

    out = pm.signal_path(*sats, *SITE)
    assert all(v.shape == (2, 2) for v in out)
    one = pm.signal_path(*(float(v[1, 0]) for v in sats), *SITE)
    assert [v[1, 0] for v in out] == approx(one, abs=1e-7)
    lists = pm.signal_path(*(v.ravel().tolist() for v in sats), *SITE)
    np.testing.assert_allclose(lists[3], out[3].ravel())
    # one satellite seen from several places
    assert all(v.shape == (3,) for v in pm.signal_path(*one[:3], [6.3e6, 6.4e6, 0], 0, 0))
