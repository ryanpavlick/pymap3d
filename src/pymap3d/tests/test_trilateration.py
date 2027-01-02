from math import nan

import pymap3d as pm
import pytest
from pytest import approx

np = pytest.importorskip("numpy")

LATS, LONS, ALTS = (
    [50.0, 50.3, 50.1, 49.8, 50.2],
    [10.0, 10.1, 10.5, 10.3, 9.7],
    [300.0, 900, 200, 500, 1200],
)
TARGET = 50.15, 10.2, 9000.0


def ranges(target, lats=LATS, lons=LONS, alts=ALTS, error=0.0):
    a, b = np.array(pm.geodetic2ecef(*map(np.array, (lats, lons, alts)))), pm.geodetic2ecef(*target)
    return np.sqrt(sum((p - q) ** 2 for p, q in zip(a, b))) + error


def sky(target, count=7):
    az, el = np.linspace(0, 300, count), np.linspace(15, 80, count)
    return pm.aer2geodetic(az, el, 2.2e7, *target)


@pytest.mark.parametrize("count", [3, 4, 5])
def test_ranges(count):
    sites = [v[:count] for v in (LATS, LONS, ALTS)]
    *place, error, miss = pm.trilaterate(*sites, ranges(TARGET, *sites))
    assert place == approx(TARGET, abs=1e-6)
    assert error == 0
    assert miss == approx(0, abs=1e-6)

    radians = [np.radians(v) for v in sites[:2]]
    lat, lon, alt, _, _ = pm.trilaterate(*radians, sites[2], ranges(TARGET, *sites), deg=False)
    assert (np.degrees(lat), np.degrees(lon), alt) == approx(TARGET, abs=1e-6)


@pytest.mark.parametrize("count", [4, 5])
@pytest.mark.parametrize("error", [-3e5, 0, 1e6])
def test_arrival_times(count, error):
    sites = [v[:count] for v in (LATS, LONS, ALTS)]
    *place, found, miss = pm.trilaterate(*sites, ranges(TARGET, *sites, error), offset=True)
    assert place == approx(TARGET, abs=1e-5)
    assert found == approx(error, abs=1e-4)
    assert miss == approx(0, abs=1e-6)


@pytest.mark.parametrize("target", [(42, -82, -30.0), (-89.9, 0, 2800.0), (0, 180, 12e3)])
@pytest.mark.parametrize("offset, count", [(False, 3), (True, 4), (True, 7)])
def test_satellites(target, offset, count):
    sats = sky(target, count)
    r = ranges(target, *sats, 1e5 if offset else 0)
    lat, lon, alt, error, _ = pm.trilaterate(*sats, r, offset=offset)
    x, y, z = pm.geodetic2ecef(lat, lon, alt)
    assert (x, y, z) == approx(pm.geodetic2ecef(*target), abs=1e-4)


def test_near():
    """a transmitter on the ground, heard by aircraft above it"""
    sites = LATS[:3], LONS[:3], [9000.0, 9500, 8000]
    ground = 50.1, 10.1, 400.0
    r = ranges(ground, *sites)
    assert pm.trilaterate(*sites, r)[2] > 10000
    assert pm.trilaterate(*sites, r, near=(50, 10, 0))[:3] == approx(ground, abs=1e-5)


def test_least_squares():
    """errors of ranges: no other position nearby fits better"""
    r = ranges(TARGET) + np.array([5.0, -8, 3, 7, -4])
    for offset in (False, True):
        lat, lon, alt, error, miss = pm.trilaterate(LATS, LONS, ALTS, r, offset=offset)
        assert miss == approx(np.sqrt(np.mean((r - error - ranges((lat, lon, alt))) ** 2)))
        for step in (
            (1e-5, 0, 0),
            (-1e-5, 0, 0),
            (0, 1e-5, 0),
            (0, -1e-5, 0),
            (0, 0, 1),
            (0, 0, -1),
        ):
            off = r - ranges([a + b for a, b in zip((lat, lon, alt), step)])
            off = off - off.mean() if offset else off
            assert np.sqrt(np.mean(off**2)) > miss


def test_times():
    """fixed stations and a moving target, with measurements missing"""
    targets = [(50.1, 10.1, 5e3), (50.2, 10.2, 6e3), (50.0, 10.3, 7e3)]
    r = np.array([ranges(t, error=100) for t in targets]).T
    r[0, 1] = nan
    r[1:3, 2] = nan
    sites = (np.array(v)[:, None] for v in (LATS, LONS, ALTS))
    out = np.array(pm.trilaterate(*sites, r, offset=True))
    assert out.shape == (5, 3)
    assert out[:3, :2].T == approx(np.array(targets[:2]), abs=1e-5)
    assert np.isnan(out[:, 2]).all()


def test_undetermined():
    # on a line in space
    a, b = np.array(pm.geodetic2ecef(50, 10, 0)), np.array(pm.geodetic2ecef(51, 10, 0))
    line = pm.ecef2geodetic(*(a + np.linspace(0, 1, 5)[:, None] * (b - a)).T)
    assert np.isnan(pm.trilaterate(*line, ranges(TARGET, *line))).all()
    # all at the same place
    same = [50.0] * 4, [10.0] * 4, [0.0] * 4
    assert np.isnan(pm.trilaterate(*same, ranges(TARGET, *same))).all()
    assert np.isnan(pm.trilaterate(LATS, LONS, ALTS, [nan] * 5)).all()


def test_wrong():
    with pytest.raises(ValueError, match="at least 3"):
        pm.trilaterate(LATS[:2], LONS[:2], ALTS[:2], [1, 2])
    with pytest.raises(ValueError, match="at least 4"):
        pm.trilaterate(LATS[:3], LONS[:3], ALTS[:3], [1, 2, 3], offset=True)
    with pytest.raises(ValueError, match="same number"):
        pm.trilaterate(LATS, LONS, ALTS, [1, 2, 3])
    with pytest.raises(ValueError, match="each station"):
        pm.trilaterate(1, 2, 3, 4)
