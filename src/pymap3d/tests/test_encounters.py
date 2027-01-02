from datetime import datetime, timedelta
from math import dist, nan, radians

import pymap3d as pm
import pytest
from pymap3d.karney import geodesic_direct
from pytest import approx


def test_crossing():
    """two aircraft cross over the same place, 300 m apart and 10 seconds after each other"""
    out = pm.closest_approach(
        [0, 1000], [0, 0], [-1, 1], [10000, 10000], [10, 1010], [-1, 1], [0, 0], [10300, 10300]
    )
    time, gap, lat1, lon1, alt1, lat2, lon2, alt2 = out
    # both move about 222 m/s, at a right angle
    assert time == approx(505, abs=0.1)
    assert gap == approx(((222.4 * 5) ** 2 + (221.1 * 5) ** 2 + 300**2) ** 0.5, rel=0.003)
    assert (lat1, lon2) == approx((0, 0), abs=1e-9)
    assert lon1 == approx(0.01, abs=2e-4) and lat2 == approx(-0.01, abs=2e-4)
    assert (alt1, alt2) == approx((10000, 10300))
    there = pm.geodetic2ecef(lat1, lon1, alt1), pm.geodetic2ecef(lat2, lon2, alt2)
    assert gap == approx(dist(*there), abs=1e-6)


def dense(tracks, n=20001):
    """smallest distance at many times"""
    np = pytest.importorskip("numpy")
    (t1, *_), (t2, *_) = tracks
    times = np.linspace(max(t1[0], t2[0]), min(t1[-1], t2[-1]), n)
    xyz = []
    for t, lats, lons, alts in tracks:
        ground = pm.path_length(lats, lons)
        # a turn at each point: not exactly at the end of a leg
        s = np.minimum(np.interp(times, t, ground), ground[-1])
        la, lo, _ = pm.path_points(lats, lons, s)
        xyz.append(np.stack(pm.geodetic2ecef(la, lo, np.interp(times, t, alts))))
    gap = np.linalg.norm(xyz[0] - xyz[1], axis=0)
    return gap.min(), times[gap.argmin()]


@pytest.mark.parametrize("seed", range(12))
def test_random(seed):
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(seed)
    size = [1, 30][seed % 2]
    tracks = []
    for n in rng.integers(2, 9, 2):
        t = np.cumsum(rng.uniform(50, 500, n)) * size
        lats, lons = rng.uniform(-size, size, n), 180 + rng.uniform(-size, size, n)
        tracks.append((t, lats, lons, rng.uniform(0, 12e3, n)))
    if max(t[0][0] for t in tracks) > min(t[0][-1] for t in tracks):
        pytest.skip("no time in common")
    time, gap = pm.closest_approach(*tracks[0], *tracks[1])[:2]
    expected, when = dense(tracks)
    assert gap <= expected + 1e-5
    assert gap == approx(expected, rel=0.02, abs=100 * size)
    swapped = pm.closest_approach(*tracks[1], *tracks[0])
    assert swapped[:2] == approx((time, gap))


def test_far():
    """once around the Earth in both directions, in one leg for each third"""
    east, west = [0, 120, -120, 0], [0, -120, 120, 0]
    t = [0, 1, 2, 3]
    h = [5e5] * 4
    time, gap, *_, lon2, _ = pm.closest_approach(
        t, [0] * 4, east, h, [v + 0.2 for v in t], [0] * 4, west, [6e5] * 4
    )
    assert gap == approx(1e5)
    # they meet where both have moved half of the way around
    assert 0.2 <= time <= 3
    assert abs((lon2 - 120 * time + 180) % 360 - 180) < 1e-3


def test_same_speed():
    """in formation, the first time is given"""
    lat, lon, _ = geodesic_direct(0, 0, 90, 5e5)
    out = pm.closest_approach(
        [5, 105], [0, 0], [0, lon], [1000, 1000], [0, 200], [0, 0], [0, 2 * lon], [900, 900]
    )
    assert out[1] > 100
    out = pm.closest_approach(
        [0, 100], [0, 0], [0, lon], [1000, 1000], [0, 100], [0, 0], [0, lon], [900, 900]
    )
    assert out[:2] == approx((0, 100))
    # neither moves
    out = pm.closest_approach([0, 9], [1, 1], [2, 2], [3, 3], [4, 8], [1, 1], [2, 2], [33, 33])
    assert out[:2] == approx((4, 30))


def test_one_time_in_common():
    out = pm.closest_approach([0, 1], [0, 1], [0, 0], [0, 0], [1, 2], [1, 5], [0, 0], [70, 0])
    assert out[:2] == approx((1, 70))


def test_times():
    start = datetime(2024, 5, 1, 12)
    t1, t2 = [0, 1000], [10, 1010]
    rest1, rest2 = ([0, 0], [-1, 1], [1e4, 1e4]), ([-1, 1], [0, 0], [1e4, 1e4])
    seconds = pm.closest_approach(t1, *rest1, t2, *rest2)
    dates = [[start + timedelta(seconds=v) for v in t] for t in (t1, t2)]
    out = pm.closest_approach(dates[0], *rest1, dates[1], *rest2)
    assert (out[0] - start).total_seconds() == approx(seconds[0], abs=1e-5)
    assert out[1:] == approx(seconds[1:])
    later = pm.closest_approach([v + 1.7e9 for v in t1], *rest1, [v + 1.7e9 for v in t2], *rest2)
    assert later[0] - 1.7e9 == approx(seconds[0], abs=1e-5)

    np = pytest.importorskip("numpy")
    out = pm.closest_approach(
        np.array(dates[0], "datetime64[ms]"), *rest1, np.array(dates[1], "datetime64[s]"), *rest2
    )
    assert (out[0] - np.datetime64(start)) / np.timedelta64(1, "s") == approx(seconds[0], abs=1e-5)


def test_radians():
    args = [0, 1000], [0, 0], [-1, 1], [1e4, 1e4], [10, 1010], [-1, 1], [0, 0], [1e4, 1e4]
    expected = pm.closest_approach(*args)
    turned = [[radians(x) for x in v] if i % 4 in (1, 2) else v for i, v in enumerate(args)]
    out = pm.closest_approach(*turned, deg=False)
    assert out[:2] == approx(expected[:2])
    assert out[3:7] == approx(
        [radians(expected[3]), expected[4], radians(expected[5]), radians(expected[6])], abs=1e-12
    )


def test_errors():
    track = [0, 0], [0, 1], [0, 0]
    with pytest.raises(ValueError, match="in common"):
        pm.closest_approach([0, 1], *track, [2, 3], *track)
    with pytest.raises(ValueError, match="increase"):
        pm.closest_approach([0, 0], *track, [0, 3], *track)
    with pytest.raises(ValueError, match="as many times"):
        pm.closest_approach([0, 1, 2], *track, [0, 3], *track)
    with pytest.raises(ValueError, match="NaN"):
        pm.closest_approach([0, nan], *track, [0, 3], *track)
