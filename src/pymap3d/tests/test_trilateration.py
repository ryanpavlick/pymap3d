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


def ground(offset, count, trials=300):
    """targets and stations on flat ground, with range errors of 1 m"""
    rng = np.random.default_rng(count)
    lat = 50 + rng.uniform(-0.05, 0.05, (count, trials))
    lon = 10 + rng.uniform(-0.07, 0.07, (count, trials))
    alt = rng.uniform(200, 260, (count, trials))
    target = (
        50 + rng.uniform(-0.02, 0.02, trials),
        10 + rng.uniform(-0.03, 0.03, trials),
        rng.uniform(200, 260, trials),
    )
    srange = ranges(target, lat, lon, alt, 500.0 * offset) + rng.normal(size=lat.shape)
    return target, (lat, lon, alt, srange)


@pytest.mark.parametrize("offset, count", [(False, 3), (False, 5), (True, 4), (True, 6)])
def test_ground(offset, count):
    """the altitude is uncertain, but there is a position"""
    target, data = ground(offset, count)
    lat, lon, alt, *_ = pm.trilaterate(*data, offset=offset)
    assert np.isnan(lat).mean() < 0.05
    e, n, _ = pm.geodetic2enu(lat, lon, alt, *target)
    assert np.nanmedian(np.hypot(e, n)) < 5

    # better if the altitude is known
    lat, lon, alt, *_ = pm.trilaterate(*data, offset=offset, alt=target[2])
    assert not np.isnan(lat).any()
    assert alt == approx(target[2], abs=1e-6)
    e, n, _ = pm.geodetic2enu(lat, lon, alt, *target)
    assert np.median(np.hypot(e, n)) < 3


@pytest.mark.parametrize("offset, count", [(False, 3), (False, 5), (True, 4), (True, 5)])
@pytest.mark.parametrize("target", [(50.1, 10.2, 250.0), (50.4, 9.7, 9000.0)])
def test_known_altitude(offset, count, target):
    data = (LATS[:count], LONS[:count], ALTS[:count])
    srange = ranges(target, *data, 300.0 * offset)
    found = pm.trilaterate(*data, srange, offset=offset, alt=target[2])
    assert found[:2] == approx(target[:2], abs=1e-9)
    assert found[2:] == approx((target[2], 300 * offset, 0), abs=1e-4)


def test_known_altitude_satellites():
    target = (-33.0, 151.0, 30.0)
    sats = sky(target, 5)
    srange = ranges(target, *sats, 1e5)
    found = pm.trilaterate(*(v[:3] for v in sats), srange[:3], offset=True, alt=30, near=target)
    assert found[:2] == approx(target[:2], abs=1e-7)
    found = pm.trilaterate(*sats, srange, offset=True, alt=30)
    assert found[:2] == approx(target[:2], abs=1e-7)


def test_two_stations():
    target = (50.1, 10.2, 250.0)
    data = (LATS[:2], LONS[:2], ALTS[:2], ranges(target, LATS[:2], LONS[:2], ALTS[:2]))
    found = pm.trilaterate(*data, alt=250, near=(50.11, 10.21, 0))
    assert found[:2] == approx(target[:2], abs=1e-9)
    with pytest.raises(ValueError, match="near"):
        pm.trilaterate(*data, alt=250)


def test_missing_near_and_alt():
    """these don't affect other times"""
    target = (50.1, 10.2, 9000.0)
    data = [np.array(v)[:, None] for v in (LATS, LONS, ALTS)]
    srange = np.stack([ranges(target)] * 2, axis=1)
    for given in ({"near": ([50, np.nan], 10, 9000)}, {"alt": [9000, np.nan]}):
        lat = pm.trilaterate(*data, srange, **given)[0]
        assert lat[0] == approx(50.1, abs=1e-9)
        assert np.isnan(lat[1])
    with pytest.raises(ValueError, match="near"):
        pm.trilaterate(LATS, LONS, ALTS, ranges(target), near=(50, 10))


@pytest.mark.parametrize("known", [False, True])
def test_uncertainty(known):
    """the equation in the documentation"""
    target = (50.1, 10.2, 9000.0)
    az, el, _ = pm.geodetic2aer(np.array(LATS), np.array(LONS), np.array(ALTS), *target)
    unit = np.stack(pm.aer2enu(az, el, 1), axis=1)
    if known:
        unit = unit[:, :2]
    cov = np.linalg.inv(unit.T @ unit)

    srange = ranges(target)[:, None] + np.random.default_rng(1).normal(size=(len(LATS), 4000))
    data = [np.array(v)[:, None] for v in (LATS, LONS, ALTS)]
    lat, lon, alt, *_ = pm.trilaterate(*data, srange, alt=9000 if known else None)
    enu = np.array(pm.geodetic2enu(lat, lon, alt, *target))[: unit.shape[1]]
    assert enu.std(axis=1) == approx(np.sqrt(np.diag(cov)), rel=0.05)
