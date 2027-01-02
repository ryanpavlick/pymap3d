from dataclasses import FrozenInstanceError
from math import cos, radians, sin
import pickle

import pymap3d as pm
import pytest
from pytest import approx

ORIGIN = 42.0, -82.0, 200.0
POINT = 42.01, -81.98, 350.0


def test_enu():
    frame = pm.LocalFrame(*ORIGIN)
    enu = pm.geodetic2enu(*POINT, *ORIGIN)

    assert frame.geodetic2local(*POINT) == approx(enu, abs=1e-8)
    assert frame.local2geodetic(*enu) == approx(POINT, abs=1e-8)
    xyz = pm.geodetic2ecef(*POINT)
    assert frame.ecef2local(*xyz) == approx(enu, abs=1e-8)
    assert frame.local2ecef(*enu) == approx(xyz, abs=1e-8)
    assert frame.azimuth == approx(0, abs=1e-12)

    assert frame.local2ecefv(1, 2, 3) == approx(pm.enu2ecefv(1, 2, 3, *ORIGIN[:2]))
    assert frame.ecef2localv(*frame.local2ecefv(1, 2, 3)) == approx((1, 2, 3))


@pytest.mark.parametrize("azimuth", [30, -120, 180])
def test_azimuth(azimuth):
    """a point ahead on the y axis, and one to its right on the x axis"""
    frame = pm.LocalFrame(*ORIGIN, azimuth)

    for xyz, az in (((0, 1000, 0), azimuth), ((1000, 0, 0), azimuth + 90)):
        look = pm.geodetic2aer(*frame.local2geodetic(*xyz), *ORIGIN)
        assert look[0] == approx(az % 360)
        assert look[1:] == approx((0, 1000), abs=1e-6)
    assert pm.angle_difference(frame.azimuth, azimuth) == approx(0, abs=1e-10)


def test_matrix():
    """x forward, y right, z down, of a vehicle"""
    yaw, pitch, roll = 40, 10, -5
    frame = pm.LocalFrame(*ORIGIN, matrix=pm.body2enu_matrix(yaw, pitch, roll))
    ref = pm.geodetic2body(*POINT, *ORIGIN, yaw, pitch, roll)
    assert frame.geodetic2local(*POINT) == approx(ref, abs=1e-8)
    for row, expected in zip(frame.enu_matrix, pm.body2enu_matrix(yaw, pitch, roll)):
        assert row == approx(tuple(expected), abs=1e-12)

    with pytest.raises(ValueError):
        pm.LocalFrame(*ORIGIN, matrix=((1, 0, 0), (0, 1, 0), (0, 0, -1)))
    with pytest.raises(ValueError):
        pm.LocalFrame(*ORIGIN, 10, matrix=((1, 0, 0), (0, 1, 0), (0, 0, 1)))


def test_ned():
    """a level vehicle heading north has the axes north, east, down"""
    frame = pm.LocalFrame(*ORIGIN, matrix=pm.body2enu_matrix(0, 0, 0))
    assert frame.geodetic2local(*POINT) == approx(pm.geodetic2ned(*POINT, *ORIGIN), abs=1e-8)


def test_radians_and_ellipsoid():
    ell = pm.Ellipsoid.from_name("mars")
    rad = pm.LocalFrame(
        radians(ORIGIN[0]), radians(ORIGIN[1]), ORIGIN[2], radians(30), ell, deg=False
    )
    deg = pm.LocalFrame(*ORIGIN, 30, ell)
    lat, lon, h = POINT
    local = deg.geodetic2local(*POINT)

    assert rad.geodetic2local(radians(lat), radians(lon), h) == approx(local, abs=1e-8)
    assert rad.local2geodetic(*local) == approx((radians(lat), radians(lon), h), abs=1e-8)
    assert rad.azimuth == approx(radians(30))
    e, n, u = pm.geodetic2enu(*POINT, *ORIGIN, ell)
    c, s = cos(radians(30)), sin(radians(30))
    assert local == approx((c * e - s * n, s * e + c * n, u), abs=1e-8)


def test_immutable():
    frame = pm.LocalFrame(*ORIGIN, 30)
    with pytest.raises(FrozenInstanceError):
        frame.lat0 = 0
    assert frame == pm.LocalFrame(*ORIGIN, 30)
    assert frame != pm.LocalFrame(*ORIGIN, 31)
    assert pickle.loads(pickle.dumps(frame)) == frame


def test_arrays():
    np = pytest.importorskip("numpy")
    frame = pm.LocalFrame(*ORIGIN, 30)
    lat = np.array([[42, 42.1], [41.9, 43]])

    out = frame.geodetic2local(lat, -82.1, 10)
    assert all(v.shape == (2, 2) for v in out)
    one = frame.geodetic2local(43.0, -82.1, 10)
    assert [v[1, 1] for v in out] == approx(one, abs=1e-8)
    back = frame.local2geodetic(*(v.tolist() for v in out))
    np.testing.assert_allclose(back[0], lat, atol=1e-10)
    assert frame.local2ecef([1, 2], 0, 0)[0].shape == (2,)
    assert all(v.shape == (2,) for v in frame.ecef2localv(0, 0, [1, 2]))


def points(np, n=40, flat=False):
    rng = np.random.default_rng(1)
    xyz = rng.uniform(-500, 500, (3, n))
    if flat:
        xyz[2] = 0
    return xyz, rng


@pytest.mark.parametrize("level", [True, False])
def test_fit_exact(level):
    np = pytest.importorskip("numpy")
    xyz, _ = points(np)
    if level:
        frame = pm.LocalFrame(*ORIGIN, 130)
    else:
        frame = pm.LocalFrame(*ORIGIN, matrix=pm.body2enu_matrix(40, 30, -70))

    lla = np.array(frame.local2geodetic(*xyz))
    xyz[1, 3] = np.nan
    lla[0, 7] = np.nan
    found, miss = pm.LocalFrame.fit(*xyz, *lla, level=level)

    assert np.flatnonzero(np.isnan(miss)).tolist() == [3, 7]
    assert np.nanmax(miss) < 1e-6
    assert found.origin == approx(frame.origin, abs=1e-6)
    assert np.array(found.matrix) == approx(np.array(frame.matrix), abs=1e-8)
    assert found.geodetic2local(*lla[:, 0]) == approx(xyz[:, 0], abs=1e-6)

    lat, lon = np.radians(lla[:2])
    rad, _ = pm.LocalFrame.fit(*xyz, lat, lon, lla[2], level=level, deg=False)
    assert rad.origin == approx(found.origin, abs=1e-6)
    assert rad.lat0 == approx(radians(found.lat0))


def test_fit_far_from_origin():
    """up at the origin isn't up at the points"""
    np = pytest.importorskip("numpy")
    xyz, _ = points(np)
    xyz += np.array([[40e3], [-60e3], [0]])
    frame = pm.LocalFrame(*ORIGIN, 130)
    found, miss = pm.LocalFrame.fit(*xyz, *frame.local2geodetic(*xyz))
    assert miss.max() < 1e-6
    assert (found.lat0, found.lon0, found.h0) == approx(ORIGIN, abs=1e-5)


@pytest.mark.parametrize("level", [True, False])
def test_fit_is_least(level):
    """with errors, a small change of the frame doesn't make the sum of squares smaller"""
    np = pytest.importorskip("numpy")
    xyz, rng = points(np)
    frame = pm.LocalFrame(*ORIGIN, 130)
    enu = np.array(frame.local2ecef(*xyz)) + rng.normal(0, 3, xyz.shape)
    lla = pm.ecef2geodetic(*enu)

    found, miss = pm.LocalFrame.fit(*xyz, *lla, level=level)
    assert 3 < np.sqrt((miss**2).mean()) < 7
    assert abs(pm.angle_difference(found.azimuth, 130)) < 0.3

    matrix, origin = np.array(found.matrix), np.array(found.origin)
    up = np.array(pm.enu2ecefv(0, 0, 1, *ORIGIN[:2]))
    axes = [up] if level else [*np.eye(3)]
    for axis in axes:
        for angle in (-1e-3, 1e-3):
            k = np.cross(np.eye(3), axis) * -angle
            turn = np.eye(3) + k + k @ k / 2
            moved = turn @ matrix @ xyz
            moved += (enu - moved).mean(axis=1)[:, None]
            assert ((moved - enu) ** 2).sum() > (miss**2).sum()
    for shift in (*np.eye(3), *-np.eye(3)):
        moved = matrix @ xyz + (origin + 0.01 * shift)[:, None]
        assert ((moved - enu) ** 2).sum() > (miss**2).sum()


def test_fit_flat():
    """tilt is found for points on a plane, without a reflection"""
    np = pytest.importorskip("numpy")
    xyz, _ = points(np, flat=True)
    frame = pm.LocalFrame(*ORIGIN, matrix=pm.body2enu_matrix(40, 30, -70))
    found, _ = pm.LocalFrame.fit(*xyz, *frame.local2geodetic(*xyz), level=False)
    assert np.array(found.matrix) == approx(np.array(frame.matrix), abs=1e-8)


def test_fit_undetermined():
    np = pytest.importorskip("numpy")
    frame = pm.LocalFrame(*ORIGIN, 130)
    x = np.array([0, 100.0, 300.0])
    line = x, 2 * x, 0 * x
    lla = frame.local2geodetic(*line)

    found, miss = pm.LocalFrame.fit(*line, *lla)
    assert found.azimuth == approx(130)
    assert miss.max() < 1e-6
    with pytest.raises(ValueError):
        pm.LocalFrame.fit(*line, *lla, level=False)
    with pytest.raises(ValueError):
        pm.LocalFrame.fit([1], [1], [1], [42], [-82], [0])
    with pytest.raises(ValueError):
        pm.LocalFrame.fit([1, 1], [1, 1], [1, 5], [42, 42], [-82, -82], [0, 4])
    with pytest.raises(ValueError):
        pm.LocalFrame.fit(1, 1, 1, 42, -82, 0)


def test_scale():
    frame = pm.LocalFrame(*ORIGIN, 30, scale=0.25)
    meters = pm.LocalFrame(*ORIGIN, 30)
    x, y, z = frame.geodetic2local(*POINT)
    assert (x / 4, y / 4, z / 4) == approx(meters.geodetic2local(*POINT))
    assert frame.local2geodetic(x, y, z) == approx(POINT, abs=1e-8)
    assert frame.local2ecefv(4, 8, 12) == approx(meters.local2ecefv(1, 2, 3))
    assert frame.ecef2localv(*frame.local2ecefv(1, 2, 3)) == approx((1, 2, 3))
    assert frame.azimuth == approx(30)
    assert meters.scale == 1

    for scale in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="scale"):
            pm.LocalFrame(*ORIGIN, scale=scale)


@pytest.mark.parametrize("level", [True, False])
@pytest.mark.parametrize("scale", [1e-3, 1.0, 37.0])
def test_fit_scale(level, scale):
    np = pytest.importorskip("numpy")
    if level:
        true = pm.LocalFrame(*ORIGIN, 70, scale=scale)
    else:
        true = pm.LocalFrame(*ORIGIN, matrix=pm.body2enu_matrix(20, 50, -100), scale=scale)
    points = np.array([[0, 90, 30, -50, 12], [5, 20, -70, 40, 9], [3, 8, -20, 15, 40.0]]) / scale
    known = true.local2geodetic(*points)

    frame, miss = pm.LocalFrame.fit(*points, *known, level=level, scale=True)
    assert frame.scale == approx(scale, rel=1e-8)
    assert np.array(frame.matrix) == approx(np.array(true.matrix), abs=1e-7)
    assert miss == approx(np.zeros(5), abs=1e-6)
    assert np.array(frame.local2geodetic(*points)[:2]) == approx(np.array(known[:2]), abs=1e-10)

    # with errors, no other scale is better
    known = known[0], known[1], known[2] + np.array([1, -2, 1.5, 0.5, -1])
    frame, miss = pm.LocalFrame.fit(*points, *known, level=level, scale=True)
    fixed, more = pm.LocalFrame.fit(*points * frame.scale * 1.01, *known, level=level)
    assert (more**2).sum() > (miss**2).sum()
    assert fixed.scale == 1
