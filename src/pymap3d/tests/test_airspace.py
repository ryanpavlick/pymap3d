"""Polygons with a floor and a ceiling"""

import pymap3d as pm
import pytest
from pytest import approx

# one degree square
LATS, LONS = [0, 0, 1, 1], [0, 1, 1, 0]


def test_sides():
    """the same as without altitudes, except that distances are longer"""
    lats, lons, alts = [0.5, 0.5], [-1, 2], [5000, 5000]
    flat = pm.path_in_polygon(lats, lons, LATS, LONS)
    for limits in ({}, {"floor": 4000}, {"ceiling": 6000}, {"floor": 5000, "ceiling": 5001}):
        start, stop = pm.path_in_polygon(lats, lons, LATS, LONS, alts=alts, **limits)
        assert [start[0], stop[0]] == approx([v[0] * (1 + 5000 / 6378137) for v in flat], abs=0.01)
    for limits in ({"floor": 5001}, {"ceiling": 4999}):
        assert len(pm.path_in_polygon(lats, lons, LATS, LONS, alts=alts, **limits)[0]) == 0


def test_climb_through():
    """in through the floor and out through the ceiling"""
    lats, lons, alts = [0.5, 0.5], [0.2, 0.8], [0, 6000]
    lat, lon, along, entering, alt = pm.path_polygon_crossings(
        lats, lons, LATS, LONS, alts=alts, floor=2000, ceiling=4000
    )
    assert list(entering) == [True, False]
    assert list(alt) == approx([2000, 4000], abs=1e-6)
    assert list(lon) == approx([0.4, 0.6], abs=1e-6)
    length = pm.path_length(lats, lons, alts=alts)[-1]
    assert list(along) == approx([length / 3, length * 2 / 3], rel=1e-3)
    start, stop = pm.path_in_polygon(lats, lons, LATS, LONS, alts=alts, floor=2000, ceiling=4000)
    assert [start[0], stop[0]] == approx(list(along))


def test_over():
    """over a low area and back into it, with a side at the start and the floor at the end"""
    lats, lons = [0.5] * 4, [-0.5, 0.25, 0.75, 0.9]
    alts = [1000, 3000, 3000, 0]
    lat, lon, along, entering, alt = pm.path_polygon_crossings(
        lats, lons, LATS, LONS, alts=alts, floor=500, ceiling=2500
    )
    assert list(entering) == [True, False, True, False]
    assert list(lon) == approx([0, 0.0625, 0.775, 0.875], abs=1e-5)
    assert list(alt) == approx([1000 + 2000 * 2 / 3, 2500, 2500, 500], abs=0.1)


def test_straight_up():
    args = [0.5, 0.5], [0.5, 0.5], LATS, LONS
    start, stop = pm.path_in_polygon(*args, alts=[0, 100], floor=20, ceiling=50)
    assert [*start, *stop] == approx([20, 50])
    start, stop = pm.path_in_polygon(*args, alts=[100, 0], floor=20)
    assert [*start, *stop] == approx([0, 80])
    start, stop = pm.path_in_polygon([2, 2], [0.5, 0.5], LATS, LONS, alts=[0, 100])
    assert len(start) == len(stop) == 0
    # a hop: up, along and down
    start, stop = pm.path_in_polygon(
        [0.5] * 4, [0.4, 0.4, 0.6, 0.6], LATS, LONS, alts=[0, 100, 100, 0], floor=40
    )
    length = pm.path_length([0.5] * 4, [0.4, 0.4, 0.6, 0.6], alts=[0, 100, 100, 0])[-1]
    assert [*start, *stop] == approx([40, length - 40])


def test_inside_all_the_way():
    """long legs are divided, which isn't a crossing"""
    lats, lons = [-50, 50, 50, -50], [-60, -60, 60, 60]
    path = [0, 0], [-50, 50]
    start, stop = pm.path_in_polygon(*path, lats, lons, alts=[0, 9000], floor=-1)
    assert [*start, *stop] == [0, pm.path_length(*path, alts=[0, 9000])[-1]]
    out = pm.path_polygon_crossings(*path, lats, lons, alts=[0, 9000], floor=-1)
    assert [len(v) for v in out] == [0] * 5


@pytest.mark.parametrize("seed", range(5))
def test_random(seed):
    """points along the path are inside exactly in the parts found"""
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(seed)
    lats, lons, alts = rng.uniform(-0.5, 1.5, (2, 12)).tolist() + [rng.uniform(0, 9e3, 12)]
    start, stop = pm.path_in_polygon(lats, lons, LATS, LONS, alts=alts, floor=2000, ceiling=6000)
    assert len(start) > 2
    s = np.linspace(0, pm.path_length(lats, lons, alts=alts)[-1], 3000)
    lat, lon, _, alt = pm.path_points(lats, lons, s, alts=alts)
    inside = pm.point_in_polygon(lat, lon, LATS, LONS) & (alt >= 2000) & (alt <= 6000)
    found = ((s[:, None] >= start) & (s[:, None] <= stop)).any(axis=1)
    edge = (np.abs(s[:, None] - np.concatenate((start, stop))) < 0.01).any(axis=1)
    assert (inside == found)[~edge].all()


def test_errors():
    args = [0.5, 0.5], [-1, 2], LATS, LONS
    with pytest.raises(ValueError, match="need alts"):
        pm.path_in_polygon(*args, floor=3)
    with pytest.raises(ValueError, match="above the floor"):
        pm.path_in_polygon(*args, alts=[0, 1], floor=3, ceiling=2)
    with pytest.raises(ValueError, match="different points"):
        pm.path_in_polygon([0, 0], [0, 0], LATS, LONS, alts=[1, 1])
