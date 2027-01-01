from math import acos, atan2, cos, degrees, exp, inf, isnan, nan, radians, sin, sqrt

import pymap3d as pm
import pymap3d.karney
import pymap3d.mathfun
import pytest
from pymap3d.los import lookAtSpheroid
from pytest import approx

ATMOSPHERES = {"optical": (277e-6, 9500.0), "radio": (315e-6, 7350.0)}
RADIUS = (2 * 6378137 + 6356752.314245) / 3


def follow_ray(el, h0, h, air, steps=4000):
    """
    True elevation of the point where a ray going up gets to altitude h, by following it in small steps,
    unlike the module, which integrates a formula
    """
    refractivity, scale = air
    x, y, angle = 0.0, RADIUS + h0, radians(el)

    def rates(x, y, angle):
        r = sqrt(x * x + y * y)
        n = refractivity * exp((RADIUS - r) / scale)
        # only the part of the gradient across the ray turns it
        across = (y * cos(angle) - x * sin(angle)) / r
        return cos(angle), sin(angle), -n / scale / (1 + n) * across

    def distance_left(x, y, angle):
        along = x * cos(angle) + y * sin(angle)
        return sqrt(along**2 + (RADIUS + h) ** 2 - x * x - y * y) - along

    step = distance_left(x, y, angle) / steps
    for i in range(steps + 3):
        if i >= steps:
            step = distance_left(x, y, angle)
        a = rates(x, y, angle)
        b = rates(*(p + step / 2 * q for p, q in zip((x, y, angle), a)))
        c = rates(*(p + step / 2 * q for p, q in zip((x, y, angle), b)))
        d = rates(*(p + step * q for p, q in zip((x, y, angle), c)))
        x, y, angle = (
            p + step / 6 * (q + 2 * r + 2 * s + t)
            for p, q, r, s, t in zip((x, y, angle), a, b, c, d)
        )

    return degrees(atan2(y - RADIUS - h0, x))


@pytest.mark.parametrize("name", ATMOSPHERES)
@pytest.mark.parametrize("el", [0, 0.5, 5, 45, 89])
@pytest.mark.parametrize("h0,h", [(0, 1e3), (-50, 1e4), (3e3, 1e5), (0, 7e5)])
def test_follow_ray(name, el, h0, h):
    true = pm.true_elevation(el, h0, h, name)
    assert true == approx(follow_ray(el, h0, h, ATMOSPHERES[name]), abs=1e-6)
    assert true == pm.true_elevation(el, h0, h, ATMOSPHERES[name])


@pytest.mark.parametrize("apparent", [1, 2, 5, 10, 20, 45, 80, 90])
def test_stars(apparent):
    """Bennett's formula, from observations"""
    bennett = 1 / 60 / pm.mathfun.tan(radians(apparent + 7.31 / (apparent + 4.4)))
    assert apparent - pm.true_elevation(apparent) == approx(bennett, rel=0.06, abs=1e-4)


def test_stars_astropy():
    erfa = pytest.importorskip("erfa")
    a, b = erfa.refco(1013.25, 15, 0, 0.55)
    for apparent in (15, 30, 60):
        t = pm.mathfun.tan(radians(90 - apparent))
        assert apparent - pm.true_elevation(apparent) == approx(degrees(a * t + b * t**3), rel=0.01)


@pytest.mark.parametrize("name", ATMOSPHERES)
@pytest.mark.parametrize(
    "el,h0,h",
    [
        (0, 0, None),
        (1, 0, None),
        (90, 0, None),
        (-1, 1e4, None),
        (-2.9, 1e4, 7e5),
        (-0.05, 10, 12),
        (-0.1, 5e3, 5e3),
        (10, 0, 100),
        (-20, 1e4, 0),
        (-90, 7e5, 0),
        (-1.5, 3e3, 1e3),
        (-25, 7e5, 2e6),
    ],
)
def test_round_trip(name, el, h0, h):
    true = pm.true_elevation(el, h0, h, name)
    assert pm.apparent_elevation(true, h0, h, name) == approx(el, abs=1e-8)
    assert true <= el
    assert isinstance(true, float)

    rad = pm.apparent_elevation(radians(true), h0, h, name, deg=False)
    assert rad == approx(radians(el), abs=1e-10)


@pytest.mark.parametrize("el,h0", [(5, 3e3), (30, 0), (0.5, 0)])
def test_reversed(el, h0):
    """a ray is the same in both directions"""
    h = 2e4
    true = radians(pm.true_elevation(el, h0, h))
    # angle at the center of the Earth, from the straight line between the ends
    r1, r2 = RADIUS + h0, RADIUS + h
    angle = acos(r1 * cos(true) / r2) - true

    n1, n2 = (1 + 277e-6 * exp(-v / 9500) for v in (h0, h))
    down = -degrees(acos(n1 * r1 * cos(radians(el)) / (n2 * r2)))
    expected = degrees(-angle - true)
    assert pm.true_elevation(down, h, h0) == approx(expected, abs=1e-7)
    assert pm.apparent_elevation(expected, h, h0) == approx(down, abs=1e-7)


def test_no_atmosphere():
    for args in ((-3, 1e4), (20, 0, 1e4), (-40, 1e4, 0)):
        assert pm.true_elevation(*args, atmosphere=(0, 8e3)) == approx(args[0], abs=1e-9)
        assert pm.apparent_elevation(*args, atmosphere=(0, 8e3)) == approx(args[0], abs=1e-9)


def test_sun_is_seen_after_it_sets():
    assert pm.apparent_elevation(-0.4) > 0
    assert isnan(pm.apparent_elevation(-0.6))


@pytest.mark.parametrize(
    "el,h0,h",
    [
        (-1, 0, None),
        (-10, 1e4, 7e5),
        (5, 1e4, 0),
        (-1, 1e4, 0),
        (5, 100, 100),
        (91, 0, None),
        (nan, 0, None),
        (inf, 0, None),
        (5, nan, None),
        (5, 0, nan),
    ],
)
def test_not_seen(el, h0, h):
    assert isnan(pm.true_elevation(el, h0, h))
    assert isnan(pm.apparent_elevation(el, h0, h))


@pytest.mark.parametrize("bad", ["light", (-1e-4, 8e3), (3e-4, 0), (3e-3, 8e3), (nan, 8e3)])
def test_bad_atmosphere(bad):
    with pytest.raises(ValueError):
        pm.true_elevation(5, atmosphere=bad)
    with pytest.raises(ValueError):
        lookAtSpheroid(0, 0, 1e3, 0, 0, atmosphere=bad)


def test_arrays():
    np = pytest.importorskip("numpy")
    el = np.array([[5.0, -2.0, -40.0], [-80.0, 90.0, nan]])
    h0 = np.array([[0.0], [1e4]])
    h = np.array([inf, 7e5, 0.0])

    for func in (pm.true_elevation, pm.apparent_elevation):
        out = func(el, h0, h)
        assert out.shape == el.shape
        scalar = [
            [func(float(el[i, j]), float(h0[i, 0]), float(h[j])) for j in range(3)] for i in (0, 1)
        ]
        assert out == approx(np.array(scalar), abs=1e-9, nan_ok=True)
        assert func([5, 10]) == approx([func(5), func(10)], abs=1e-9)
        assert func(np.array([5])).shape == (1,)


def follow_over_ellipsoid(lat, lon, h0, az, tilt, air):
    """Where a ray meets the ellipsoid, by following it in small steps in three dimensions"""
    np = pytest.importorskip("numpy")
    refractivity, scale = air

    direction = np.array(pm.enu2uvw(*pm.aer2enu(az, tilt - 90, 1.0), lat, lon))
    position = np.array(pm.geodetic2ecef(lat, lon, h0))
    if h0 > 16 * scale:
        position = np.array(pm.ray_intersection(*position, *direction, alt=16 * scale)[:3])

    def rates(p, q):
        lat, lon, h = pm.ecef2geodetic(*p)
        n = refractivity * exp(-h / scale)
        return q / (1 + n), -n / scale * np.array(pm.enu2uvw(0.0, 0.0, 1.0, lat, lon))

    q = direction * (1 + refractivity * exp(-pm.ecef2geodetic(*position)[2] / scale))
    for _ in range(3000):
        lat, lon, h = pm.ecef2geodetic(*position)
        if h < 1e-5:
            return lat, lon
        down = -q @ np.array(pm.enu2uvw(0.0, 0.0, 1.0, lat, lon))
        step = min(2e3, h / down * (0.5 if h > 10 else 1))
        a = rates(position, q)
        b = rates(position + step / 2 * a[0], q + step / 2 * a[1])
        c = rates(position + step / 2 * b[0], q + step / 2 * b[1])
        d = rates(position + step * c[0], q + step * c[1])
        position = position + step / 6 * (a[0] + 2 * b[0] + 2 * c[0] + d[0])
        q = q + step / 6 * (a[1] + 2 * b[1] + 2 * c[1] + d[1])

    raise AssertionError("the ray doesn't meet the ellipsoid")


@pytest.mark.parametrize("name", ATMOSPHERES)
@pytest.mark.parametrize("lat,az", [(40, 30), (0, 90), (-70, 200)])
@pytest.mark.parametrize(
    "h0,tilt,tol",
    [(3e3, 80, 1e-3), (12e3, 60, 1e-3), (2e4, 84, 0.1), (7e5, 45, 0.01), (7e5, 62, 0.1)],
)
def test_look(name, lat, az, h0, tilt, tol):
    lat1, lon1, srange = lookAtSpheroid(lat, 20, h0, az, tilt, atmosphere=name)
    expected = follow_over_ellipsoid(lat, 20, h0, az, tilt, ATMOSPHERES[name])
    assert pm.karney.geodesic_inverse(lat1, lon1, *expected)[0] < tol

    *_, distance = pm.geodetic2aer(lat1, lon1, 0, lat, 20, h0)
    assert srange == approx(distance, abs=1e-6)

    # the ray bends toward the ground
    assert srange < lookAtSpheroid(lat, 20, h0, az, tilt)[2]


@pytest.mark.parametrize("h0,tilt", [(1e3, 0), (1e4, 50), (7e5, 0), (7e5, 50)])
def test_look_no_atmosphere(h0, tilt):
    expected = lookAtSpheroid(40, -75, h0, 120, tilt)
    assert lookAtSpheroid(40, -75, h0, 120, tilt, atmosphere=(0, 8e3)) == approx(expected, abs=1e-5)


def test_look_horizon():
    """refraction lets you see beyond the geometric horizon"""
    tilt = 90 - degrees(acos(6378137 / (6378137 + 1e4))) + 0.15
    assert isnan(lookAtSpheroid(0, 0, 1e4, 90, tilt)[0])
    assert lookAtSpheroid(0, 0, 1e4, 90, tilt, atmosphere="optical")[1] > 2.7
    # on the surface already
    assert lookAtSpheroid(40, -75, 0, 90, 30, atmosphere="optical") == approx((40, -75, 0))

    for h0 in (0, 1e4, 7e5):
        for tilt in (90, 120, nan):
            assert all(isnan(v) for v in lookAtSpheroid(0, 0, h0, 90, tilt, atmosphere="radio"))


def test_look_arrays():
    np = pytest.importorskip("numpy")
    h0 = np.array([0.0, 3e3, 2e4, 7e5, 7e5, 1e4])
    tilt = np.array([10.0, 60.0, 30.0, 0.0, 60.0, 90.0])

    out = lookAtSpheroid(40, -75, h0, 45, tilt, atmosphere="optical")
    for i in range(h0.size):
        scalar = lookAtSpheroid(40, -75, float(h0[i]), 45, float(tilt[i]), atmosphere="optical")
        assert [v[i] for v in out] == approx(scalar, abs=1e-6, nan_ok=True)
        assert all(isinstance(v, float) for v in scalar)

    rad = lookAtSpheroid(
        *np.radians((40, -75)),
        h0,
        np.radians(45),
        np.radians(tilt),
        deg=False,
        atmosphere="optical",
    )
    assert np.degrees(rad[0]) == approx(out[0], abs=1e-9, nan_ok=True)
