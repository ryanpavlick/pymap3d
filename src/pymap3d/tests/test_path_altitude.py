"""Paths with altitude"""

from math import dist, hypot, isnan, nan, radians, tan
from time import perf_counter

import pymap3d as pm
import pytest
from pymap3d.karney import geodesic_direct, geodesic_inverse
from pytest import approx

LATS = [42.0, 42.5, 42.5, 43.5, 43.5]
LONS = [-82.0, -82.0, -81.0, -80.0, -80.0]
# climb, level, descend, then go straight up
ALTS = [0.0, 9000.0, 9000.0, 1000.0, 4000.0]


def brute(lat0, lon0, h0, lats, lons, alts, n=4000):
    """nearest of many points along the path"""
    np = pytest.importorskip("numpy")
    ground = pm.path_length(lats, lons)
    target = pm.geodetic2ecef(lat0, lon0, h0)
    best = (float("inf"),)
    for i in range(len(lats) - 1):
        s = np.linspace(0, ground[i + 1] - ground[i], n)
        _, az, _ = geodesic_inverse(lats[i], lons[i], lats[i + 1], lons[i + 1])
        la, lo, _ = geodesic_direct(lats[i], lons[i], az, s)
        h = np.linspace(alts[i], alts[i + 1], n)
        gap = np.linalg.norm(np.subtract(pm.geodetic2ecef(la, lo, h), np.c_[target].T), axis=0)
        k = gap.argmin()
        best = min(best, (gap[k], la[k], lo[k], h[k]))
    return best


def test_length():
    ground = pm.path_length(LATS, LONS)
    along = pm.path_length(LATS, LONS, alts=ALTS)
    assert pm.path_length(LATS, LONS, alts=[0] * 5) == approx(ground, abs=1e-6)
    assert along[0] == 0
    # a climb, neglecting that the curve is longer at altitude, is within 0.1% of the increase
    assert along[1] == approx(hypot(ground[1], 9000) + ground[1] * 4500 / 6.37e6, abs=1)
    assert along[2] - along[1] == approx((ground[2] - ground[1]) * (1 + 9000 / 6.385e6), rel=1e-5)
    assert along[4] - along[3] == approx(3000)
    assert ground[4] == ground[3]


@pytest.mark.parametrize("h", [-4000.0, 0.0, 12e3, 700e3])
def test_length_of_many_chords(h):
    """also for legs of thousands of kilometers, and over a pole"""
    np = pytest.importorskip("numpy")
    lats, lons, alts = [10, 80, 70], [20, 40, -150], [h, h + 50e3, h]
    lengths = pm.path_length(lats, lons, alts=alts)
    for i in range(2):
        total, az, _ = geodesic_inverse(lats[i], lons[i], lats[i + 1], lons[i + 1])
        la, lo, _ = geodesic_direct(lats[i], lons[i], az, np.linspace(0, total, 200001))
        xyz = np.stack(pm.geodetic2ecef(la, lo, np.linspace(alts[i], alts[i + 1], 200001)))
        chords = np.linalg.norm(np.diff(xyz, axis=1), axis=0).sum()
        assert lengths[i + 1] - lengths[i] == approx(chords, abs=0.005)


def test_points():
    along = pm.path_length(LATS, LONS, alts=ALTS)
    for i, s in enumerate(along):
        lat, lon, _, alt = pm.path_points(LATS, LONS, float(s), alts=ALTS)
        assert (lat, lon, alt) == approx((LATS[i], LONS[i], ALTS[i]), abs=1e-6)
    # straight up, with the direction from before
    lat, lon, azim, alt = pm.path_points(LATS, LONS, float(along[3]) + 1000, alts=ALTS)
    assert (lat, lon, alt) == approx((43.5, -80, 2000))
    assert azim == approx(
        pm.path_points(LATS, LONS, float(along[3]) - 0.01, alts=ALTS)[2], abs=1e-5
    )
    assert all(isnan(v) for v in pm.path_points(LATS, LONS, -1.0, alts=ALTS))
    assert all(isnan(v) for v in pm.path_points(LATS, LONS, nan, alts=ALTS))
    # without altitude, at sea level
    s = 70e3
    assert pm.path_points(LATS, LONS, s, alts=[0] * 5)[:3] == approx(pm.path_points(LATS, LONS, s))


def test_points_up_first():
    """the direction is that of the leg after"""
    lat, lon, azim, alt = pm.path_points([0, 0, 0], [0, 0, 1], 500.0, alts=[0, 1000, 1000])
    assert (lat, lon, azim, alt) == approx((0, 0, 90, 500))
    # nothing but up
    lat, lon, _, alt = pm.path_points([3, 3], [4, 4], 250.0, alts=[0, 1000])
    assert (lat, lon, alt) == approx((3, 4, 250))


@pytest.mark.parametrize(
    "point",
    [
        (42.2, -81.9, 3000),
        (42.6, -81.5, 20e3),
        (43.5, -80.01, 2500),
        (41.0, -82.3, 0),
        (44.5, -79, 1e3),
        (42.45, -81.99, 9200),
        (43.0, -80.5, 700e3),
    ],
)
def test_nearest(point):
    lat, lon, gap, along, alt = pm.path_nearest(*point[:2], LATS, LONS, alt0=point[2], alts=ALTS)
    there = pm.geodetic2ecef(lat, lon, alt)
    assert gap == approx(dist(there, pm.geodetic2ecef(*point)), abs=1e-6)
    assert pm.path_points(LATS, LONS, along, alts=ALTS)[::3] == approx((lat, alt), abs=1e-5)
    best = brute(*point, LATS, LONS, ALTS)[0]
    assert best - 1 < gap <= best + 1e-6


def test_nearest_arrays():
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(3)
    lats, lons, alts = [10, 60, 20], [170, -150, -120], [0, 30e3, 5e3]
    la, lo = rng.uniform(0, 70, (4, 10)), rng.uniform(160, 260, (4, 10))
    h = rng.uniform(0, 50e3, (4, 10))
    la[0, 0] = nan
    out = pm.path_nearest(la, lo, lats, lons, alt0=h, alts=alts)
    assert all(v.shape == (4, 10) and isnan(v[0, 0]) for v in out)
    for i in np.ndindex(4, 10):
        if i == (0, 0):
            continue
        one = pm.path_nearest(la[i], lo[i], lats, lons, alt0=h[i], alts=alts)
        assert [v[i] for v in out] == approx(one, abs=1e-5)
        best = brute(la[i], lo[i], h[i], lats, lons, alts)[0]
        assert best - 300 < one[2] <= best + 1e-6


@pytest.mark.parametrize("along", [-20e3, 1e3, 40e3, 100e3, 200e3, 300e3, 400e3])
@pytest.mark.parametrize("cross", [-800.0, 0.0, 500.0])
def test_path_coordinates(along, cross):
    lat, lon, alt = pm.path2geodetic(along, cross, LATS, LONS, up=150.0, alts=ALTS)
    back = pm.geodetic2path(lat, lon, LATS, LONS, alt=alt, alts=ALTS)
    assert back == approx((along, cross, 150), abs=1e-3)


def test_path_coordinates_arrays():
    np = pytest.importorskip("numpy")
    along, cross = np.array([-5e3, 3e4, 1.5e5, 5e5]), np.array([10.0, -20, 30, nan])
    lat, lon, alt = pm.path2geodetic(along, cross, LATS, LONS, up=7, alts=ALTS)
    assert isnan(lat[3]) and isnan(alt[3])
    back = pm.geodetic2path(lat, lon, LATS, LONS, alt=alt, alts=ALTS)
    assert back[0][:3] == approx(along[:3], abs=1e-3)
    assert back[1][:3] == approx(cross[:3], abs=1e-3)
    assert back[2][:3] == approx(7, abs=1e-3)
    one = pm.path2geodetic(3e4, -20.0, LATS, LONS, up=7, alts=ALTS)
    assert [lat[1], lon[1], alt[1]] == approx(one)


def test_closed():
    """a lap at constant altitude is closed, and a climbing one is not"""
    lats, lons = [0, 0, 1, 0], [0, 1, 1, 0]
    lap = float(pm.path_length(lats, lons, alts=[500] * 4)[-1])
    once = pm.path2geodetic(1e4, 5.0, lats, lons, up=0, alts=[500] * 4)
    again = pm.path2geodetic(1e4 + lap, 5.0, lats, lons, up=0, alts=[500] * 4)
    assert again == approx(once, abs=1e-9)
    climb = [500, 600, 700, 800]
    assert pm.path2geodetic(-1e4, 0.0, lats, lons, up=0, alts=climb)[::2] == approx(
        (0, 500), abs=1e-3
    )


def test_radians():
    lats, lons = [radians(v) for v in LATS], [radians(v) for v in LONS]
    kw = {"alts": ALTS, "deg": False}
    degrees_out = pm.path_points(LATS, LONS, 5e4, alts=ALTS)
    out = pm.path_points(lats, lons, 5e4, **kw)
    assert out == approx([*(radians(v) for v in degrees_out[:3]), degrees_out[3]])
    near = pm.path_nearest(42.2, -81.9, LATS, LONS, alt0=10, alts=ALTS)
    out = pm.path_nearest(radians(42.2), radians(-81.9), lats, lons, alt0=10, **kw)
    assert out == approx([radians(near[0]), radians(near[1]), *near[2:]])
    out = pm.geodetic2path(radians(42.2), radians(-81.9), lats, lons, alt=10, **kw)
    assert out == approx(pm.geodetic2path(42.2, -81.9, LATS, LONS, alt=10, alts=ALTS), abs=1e-5)


def test_errors():
    with pytest.raises(ValueError, match="as many altitudes"):
        pm.path_length(LATS, LONS, alts=[1, 2])
    with pytest.raises(ValueError, match="NaN"):
        pm.path_length(LATS, LONS, alts=[1, 2, nan, 3, 4])
    with pytest.raises(ValueError, match="alt0"):
        pm.path_nearest(42, -82, LATS, LONS, alts=ALTS)
    with pytest.raises(ValueError, match="alt and alts"):
        pm.geodetic2path(42, -82, LATS, LONS, alt=3)
    with pytest.raises(ValueError, match="up and alts"):
        pm.path2geodetic(0, 0, LATS, LONS, up=3)


def track(n=400):
    """wavy path with a hill, and a level part"""
    from math import sin

    s = [i / n for i in range(n + 1)]
    lats = [60 + v + 0.02 * sin(20 * v) for v in s]
    lons = [179 + 3 * v for v in s]
    alts = [1000 + 4000 * max(0.0, sin(6 * v)) for v in s]
    return lats, lons, alts


@pytest.mark.parametrize("tolerance, vertical", [(50, None), (500, 20), (20, 2000)])
def test_simplify(tolerance, vertical):
    lats, lons, alts = track()
    keep = pm.path_simplify(lats, lons, tolerance, alts=alts, vertical_tolerance=vertical)
    assert len(keep) == len(lats) and keep[0] and keep[-1]
    assert 3 < sum(keep) < len(lats) / 2
    a, b, c = ([v for v, k in zip(values, keep) if k] for values in (lats, lons, alts))
    for lat, lon, alt in zip(lats[::7], lons[::7], alts[::7]):
        along, cross, up = pm.geodetic2path(lat, lon, a, b, alt=alt, alts=c)
        if vertical:
            # below the largest slope of the path, the nearest point isn't the one below
            assert abs(cross) <= tolerance + 1e-3 and abs(up) <= 1.2 * vertical
        else:
            assert pm.path_nearest(lat, lon, a, b, alt0=alt, alts=c)[2] <= tolerance * 1.002


def test_simplify_straight():
    """level flight for 2000 km, and a steady climb, need only the ends. A bump in altitude stays."""
    along = [i * 1e5 for i in range(21)]
    points = [geodesic_direct(40, -100, 60, s) for s in along]
    lats, lons = [p[0] for p in points], [p[1] for p in points]
    assert sum(pm.path_simplify(lats, lons, 0.01)) == 2
    assert sum(pm.path_simplify(lats, lons, 0.01, alts=[1e4] * 21)) == 2
    assert sum(pm.path_simplify(lats, lons, 0.01, alts=[0.01 * s for s in along])) == 2
    alts = [1e4] * 21
    alts[7] += 100
    assert sum(pm.path_simplify(lats, lons, 50)) == 2
    assert [i for i, k in enumerate(pm.path_simplify(lats, lons, 50, alts=alts)) if k] == [
        0, 6, 7, 8, 20,
    ]  # fmt: skip
    assert sum(pm.path_simplify(lats, lons, 50, alts=alts, vertical_tolerance=200)) == 2


def test_simplify_same_place():
    """up and down again, and out and back"""
    keep = pm.path_simplify([5] * 5, [6] * 5, 1, alts=[0, 50, 100, 50, 0])
    assert list(keep) == [True, False, True, False, True]
    keep = pm.path_simplify([0, 1, 2, 1, 0], [0] * 5, 1)
    assert list(keep) == [True, False, True, False, True]
    assert list(pm.path_simplify([0, 1], [0, 0], 1)) == [True, True]
    for bad in (0, -1, nan):
        with pytest.raises(ValueError, match="tolerance"):
            pm.path_simplify([0, 1], [0, 0], bad)
    with pytest.raises(ValueError, match="needs alts"):
        pm.path_simplify([0, 1], [0, 0], 1, vertical_tolerance=1)


def test_climb_angle():
    """three degrees"""
    ground = float(pm.path_length([0, 0], [0, 0.1])[-1])
    rise = ground * tan(radians(3))
    along = pm.path_length([0, 0], [0, 0.1], alts=[0, rise])[-1]
    assert along == approx(hypot(ground * (1 + rise / 2 / 6378137), rise), abs=1e-3)


@pytest.mark.parametrize("size", [0.01, 1, 30])
@pytest.mark.parametrize("climb", [None, 50, 5000])
def test_simplify_many_kept(size, climb):
    """Zigzags of different sizes, where most points are found by the approximation"""

    lats = [55 + size * i / 60 for i in range(60)]
    lons = [179.9 + size * (i % 2) / 60 for i in range(60)]
    alts = None if climb is None else [climb * (i % 3) for i in range(60)]
    for tolerance in (1e-3, 20, 2000, 20000):
        keep = pm.path_simplify(lats, lons, tolerance, alts=alts)
        kept = [i for i in range(60) if keep[i]]
        options = {} if alts is None else {"alts": [alts[i] for i in kept]}
        path = ([lats[i] for i in kept], [lons[i] for i in kept])
        for i in range(60):
            if alts is not None:
                options["alt0"] = alts[i]
            dist = pm.path_nearest(lats[i], lons[i], *path, **options)[2]
            assert dist <= tolerance * 1.01
        if tolerance == 1e-3:
            assert all(keep)


def test_simplify_speed():
    pytest.importorskip("numpy")
    count = 3000
    lats = [i / count for i in range(count)]
    lons = [0.01 * (i % 2) for i in range(count)]
    start = perf_counter()
    assert all(pm.path_simplify(lats, lons, 1))
    # 0.3 seconds on a desktop computer, and 19 before this was made faster
    assert perf_counter() - start < 8
