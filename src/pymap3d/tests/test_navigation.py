from math import cos, hypot, isnan, nan, radians, sin

import pymap3d as pm
import pytest
from pytest import approx

ROTATION = 7.292115e-5


@pytest.mark.parametrize("lat", [-90, -35, 0, 60, 90])
def test_earth_rate(lat):
    """the axis of the Earth in north, east, down"""
    n, e, d = pm.ecef2nedv(0, 0, ROTATION, lat, 17)
    assert pm.earth_rate(radians(lat), deg=False) == approx((n, e, d), abs=1e-18)
    assert [radians(v) for v in pm.earth_rate(lat)] == approx((n, e, d), abs=1e-18)


@pytest.mark.parametrize(
    "lat, alt, vn, ve", [(50, 1e4, 200, -150), (-70, 0, -30, 40), (0, 5e5, 1, 7e3)]
)
def test_transport_rate(lat, alt, vn, ve):
    """from the axes a moment before and after"""
    step = 0.1
    axes = []
    for t in (-step, step):
        la = lat + t * pm.ecef2nedv(0, 0, 0, lat, 0)[0]
        x, y, z = pm.geodetic2ecef(lat, 10, alt)
        u, v, w = pm.ned2ecefv(vn, ve, 0, lat, 10)
        la, lo, _ = pm.ecef2geodetic(x + t * u, y + t * v, z + t * w)
        axes.append(pm.ecef2ned_matrix(la, lo))
    before, after = axes
    # after @ before^T is a turn of the frame by -rate * 2 step
    turn = [[sum(a * b for a, b in zip(r, s)) for s in before] for r in after]
    found = [(turn[1][2] - turn[2][1]), (turn[2][0] - turn[0][2]), (turn[0][1] - turn[1][0])]
    rate = pm.transport_rate(radians(lat), alt, vn, ve, deg=False)
    assert rate == approx([f / 2 / (2 * step) for f in found], rel=1e-4, abs=1e-12)
    assert pm.transport_rate(lat, alt, vn, ve) == approx(
        [v * 180 / 3.141592653589793 for v in rate]
    )


def test_fall():
    """
    Something that moves freely: with the rates and gravity, its velocity in north, east, down changes as
    it does in an inertial frame
    """
    lat, lon, alt, v = 40.0, 5.0, 3000.0, (120.0, 80.0, -10.0)
    w_e, w_t = pm.earth_rate(radians(lat), deg=False), pm.transport_rate(
        radians(lat), alt, *v[:2], deg=False
    )
    w = [2 * a + b for a, b in zip(w_e, w_t)]
    g = pm.normal_gravity(lat, alt)
    # v' = g - (2 earth + transport) x v
    change = (
        -(w[1] * v[2] - w[2] * v[1]),
        -(w[2] * v[0] - w[0] * v[2]),
        g - (w[0] * v[1] - w[1] * v[0]),
    )

    # the same in ECEF: acceleration = gravity - 2 rotation x velocity
    vx, vy, vz = pm.ned2ecefv(*v, lat, lon)
    gx, gy, gz = pm.ned2ecefv(0, 0, g, lat, lon)
    ax, ay, az = gx + 2 * ROTATION * vy, gy - 2 * ROTATION * vx, gz
    x, y, z = pm.geodetic2ecef(lat, lon, alt)
    ends = []
    for t in (-0.01, 0.01):
        la, lo, _ = pm.ecef2geodetic(x + t * vx, y + t * vy, z + t * vz)
        ends.append(pm.ecef2nedv(vx + t * ax, vy + t * ay, vz + t * az, la, lo))
    assert [(b - a) / 0.02 for a, b in zip(*ends)] == approx(change, abs=1e-7)


def test_arrays():
    np = pytest.importorskip("numpy")
    out = pm.transport_rate([10, 20, nan], 0, 100, [[1, 2, 3], [4, 5, 6]])
    assert all(v.shape == (2, 3) for v in out)
    assert out[0][1, 1] == approx(pm.transport_rate(20, 0, 100, 5)[0])
    assert np.isnan(out[0][:, 2]).all()
    assert [v.shape for v in pm.earth_rate([1, 2])] == [(2,)] * 3


def test_sphere():
    ball = pm.Ellipsoid(1e6, 1e6)
    n, e, d = pm.transport_rate(45, 1e3, 10, 20, ball, deg=False)
    lat = 45.0  # radians here
    assert hypot(n, e) == approx(hypot(10, 20) / 1001e3)
    assert d == approx(-n * sin(lat) / cos(lat))
    assert isnan(pm.earth_rate(nan)[0])
