from math import isnan, nan, radians

import pytest

import pymap3d as pm

TARGET = (65.5, -148, 110e3)
SITES = [(65.1, -147.5, 200), (66.5, -145.3, 300), (64, -150, 100)]
LAT, LON, ALT = ([site[i] for site in SITES] for i in range(3))
LOOKS = [pm.geodetic2aer(*TARGET, *site) for site in SITES]
AZ, EL = ([float(look[i]) for look in LOOKS] for i in range(2))


@pytest.mark.parametrize("n", [2, 3])
def test_exact(n):
    lat, lon, alt, miss = pm.triangulate(LAT[:n], LON[:n], ALT[:n], AZ[:n], EL[:n])
    assert (lat, lon) == pytest.approx(TARGET[:2], abs=1e-11)
    assert alt == pytest.approx(TARGET[2], abs=1e-5)
    assert miss == pytest.approx(0, abs=1e-5)


def test_radians():
    lat, lon, az, el = ([radians(v) for v in values] for values in (LAT, LON, AZ, EL))
    lat, lon, alt, miss = pm.triangulate(lat, lon, ALT, az, el, deg=False)
    assert (lat, lon) == pytest.approx([radians(v) for v in TARGET[:2]])
    assert alt == pytest.approx(TARGET[2], abs=1e-5)


def test_miss():
    # two lines of sight that pass each other at 200 meters, one above the other
    up = pm.enu2geodetic(0, 0, 100, 0, 0, 1000)
    down = pm.enu2geodetic(0, 0, -100, 0, 0, 1000)
    west = pm.enu2geodetic(-5000, 0, 100, 0, 0, 1000)
    south = pm.enu2geodetic(0, -5000, -100, 0, 0, 1000)
    a = pm.geodetic2aer(*up, *west)
    b = pm.geodetic2aer(*down, *south)
    lat, lon, alt, miss = pm.triangulate(*zip(west, south), *zip(a[:2], b[:2]))
    assert (lat, lon) == pytest.approx((0, 0), abs=1e-9)
    assert alt == pytest.approx(1000, abs=1e-3)
    assert miss == pytest.approx(100)


def test_undefined():
    # parallel
    assert all(isnan(v) for v in pm.triangulate([0, 0], [0, 0], [0, 10], [0, 0], [90, 90]))
    # lines meet behind the observers
    behind = pm.triangulate(LAT, LON, ALT, [az + 180 for az in AZ], [-el for el in EL])
    assert all(isnan(v) for v in behind)
    # one observer
    assert all(isnan(v) for v in pm.triangulate(LAT[:1], LON[:1], ALT[:1], AZ[:1], EL[:1]))
    with pytest.raises(ValueError):
        pm.triangulate(65, -147, 0, 20, 30)


def test_missing():
    got = pm.triangulate([*LAT, 60], [*LON, 0], [*ALT, 0], [*AZ, nan], [*EL, 10])
    assert got[:2] == pytest.approx(TARGET[:2], abs=1e-11)


def test_times():
    np = pytest.importorskip("numpy")

    lat, lon, alt = np.array([65.5, 65.6, 65.7]), np.array([-148, -148.1, -148.3]), 1e5
    lat0, lon0, h0 = (np.array(v, dtype=float)[:, None] for v in (LAT, LON, ALT))
    az, el, _ = pm.geodetic2aer(lat, lon, alt, lat0, lon0, h0)
    az[0, 1] = np.nan
    az[:2, 2] = np.nan
    got = pm.triangulate(lat0, lon0, h0, az, el)
    assert got[0].shape == (3,)
    np.testing.assert_allclose(got[0], [65.5, 65.6, np.nan])
    np.testing.assert_allclose(got[1], [-148, -148.1, np.nan])
    np.testing.assert_allclose(got[2], [1e5, 1e5, np.nan])
