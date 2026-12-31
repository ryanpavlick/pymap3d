from datetime import datetime, timedelta, timezone
from math import degrees, hypot, radians, sqrt

import pymap3d as pm
import pytest
from pytest import approx

T0 = datetime(2024, 6, 20, 17, 0)
AU = 149597870700.0


def test_sun_meeus():
    """
    Meeus, Astronomical Algorithms, example 25.a: 1992 October 13, 0h TT
    distance 0.99766 AU, declination -7.78507 degrees of date
    """
    time = datetime(1992, 10, 13) - timedelta(seconds=59.184)
    x, y, z = pm.sun_position(time)

    assert sqrt(x**2 + y**2 + z**2) / AU == approx(0.99766, abs=1e-5)
    # declination is the same in ECEF as in the equator of date
    lat, _, _ = pm.ecef2geodetic(x, y, z)
    assert lat == approx(-7.78507, abs=0.003)  # nutation is not included in the example


def test_sun_frames():
    ecef = pm.sun_position(T0)
    assert all(isinstance(v, float) for v in ecef)
    assert pm.eci2ecef(*pm.sun_position(T0, "eci"), T0, True) == approx(ecef, rel=1e-9)

    with pytest.raises(ValueError, match="frame"):
        pm.sun_position(T0, "teme")


def test_sun_azel():
    # near solstice, the noon Sun is south of 40 N at an elevation of 90 - 40 + 23.44 degrees
    noon = max(pm.sun_azel(40, -75, T0 + timedelta(minutes=m))[::-1] for m in range(-30, 60))
    assert noon == (approx(73.44, abs=0.01), approx(180, abs=0.7))

    az, el = pm.sun_azel(40, -75, T0.replace(tzinfo=timezone.utc))
    assert isinstance(az, float) and isinstance(el, float)

    rad = pm.sun_azel(radians(40), radians(-75), T0, deg=False)
    assert (degrees(rad[0]), degrees(rad[1])) == approx((az, el))


@pytest.mark.parametrize("frame", ["ecef", "eci"])
def test_is_sunlit(frame):
    x, y, z = pm.sun_position(T0, frame)
    r = sqrt(x**2 + y**2 + z**2)
    toward = (x / r, y / r, z / r)
    h = hypot(x, y)
    across = (-y / h, x / h, 0.0)  # parallel to the equator

    def point(along, side):
        return [along * a + side * b for a, b in zip(toward, across)]

    assert pm.is_sunlit(*point(7e6, 0), T0, frame) is True
    assert pm.is_sunlit(*point(-7e6, 0), T0, frame) is False
    assert pm.is_sunlit(*point(-7e6, 6.3e6), T0, frame) is False
    assert pm.is_sunlit(*point(-7e6, 6.5e6), T0, frame) is True
    assert pm.is_sunlit(*point(-4e7, 0), T0, frame) is False


def test_is_sunlit_uses_ellipsoid():
    """Sun is over the equator, so a point above the pole is lit only beyond the polar radius"""
    equinox = datetime(2024, 3, 20, 3, 6)
    x, y, _ = pm.sun_position(equinox)
    h = hypot(x, y)
    behind = [-1e6 * x / h, -1e6 * y / h]

    assert pm.is_sunlit(*behind, 6.350e6, equinox) is False
    assert pm.is_sunlit(*behind, 6.363e6, equinox) is True
    sphere = pm.Ellipsoid(6378137.0, 6378137.0)
    assert pm.is_sunlit(*behind, 6.363e6, equinox, ell=sphere) is False


def test_ground_matches_elevation():
    for hour in range(24):
        t = datetime(2024, 11, 3, hour)
        _, el = pm.sun_azel(35, 20, t)
        assert pm.is_sunlit(*pm.geodetic2ecef(35, 20, 0), t) == (el > 0)


def test_arrays():
    np = pytest.importorskip("numpy")

    times = [T0 + timedelta(hours=h) for h in range(5)]
    lat, lon = np.linspace(-60, 60, 5), np.linspace(-170, 170, 5)
    xyz = pm.geodetic2ecef(lat, lon, 400e3)

    sun = np.array(pm.sun_position(times))
    az, el = pm.sun_azel(lat, lon, times)
    lit = pm.is_sunlit(*xyz, times)
    assert sun.shape == (3, 5)
    assert lit.dtype == bool

    for i, t in enumerate(times):
        assert sun[:, i] == approx(np.array(pm.sun_position(t)))
        assert (az[i], el[i]) == approx(pm.sun_azel(float(lat[i]), float(lon[i]), t))
        assert lit[i] == pm.is_sunlit(*(float(v[i]) for v in xyz), t)

    # one observer or one time
    assert pm.sun_azel(40, -75, times)[0].shape == (5,)
    assert pm.sun_azel(lat.tolist(), lon.tolist(), T0)[0].shape == (5,)
    assert pm.is_sunlit(*xyz, T0).shape == (5,)
    assert pm.is_sunlit(7e6, 0, 0, times[:1]).shape == (1,)
    assert pm.is_sunlit([], [], [], []).shape == (0,)

    # missing
    assert not pm.is_sunlit(np.array([np.nan]), 0.0, 0.0, T0)[0]
    assert not pm.is_sunlit(7e6, 0.0, 0.0, np.array(["NaT"], dtype="datetime64[us]"))[0]


def test_sun_astropy():
    np = pytest.importorskip("numpy")
    pytest.importorskip("astropy")
    from astropy.coordinates import get_sun
    from astropy.time import Time

    times = np.datetime64("1975-01-01T00:00") + np.arange(0, 16000, 97) * np.timedelta64(1, "D")
    ref = get_sun(Time(times)).cartesian.xyz.to_value("m")
    out = np.array(pm.sun_position(times, "eci"))

    unit = [v / np.linalg.norm(v, axis=0) for v in (out, ref)]
    angle = np.linalg.norm(unit[0] - unit[1], axis=0)
    assert np.degrees(angle).max() < 0.0125
    assert np.linalg.norm(out, axis=0) == approx(np.linalg.norm(ref, axis=0), rel=2e-4)
