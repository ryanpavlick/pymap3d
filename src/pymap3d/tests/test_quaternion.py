from math import radians, sqrt

import pymap3d as pm
import pytest
from pytest import approx

ANGLES = [
    (0, 0, 0),
    (30, 12, -8),
    (-170, -45, 100),
    (179, 89.999999, -179),
    (-90, -89.9999, 5),
    (10, 0, -180),
]
VERTICAL = [(40, 90, 0), (40, 90, 25), (40, -90, 25), (-120, 90, 170), (0, -90, 0)]


def matrix(ypr):
    return [v for row in pm.body2ned_matrix(*ypr) for v in row]


def test_known_values():
    h = sqrt(0.5)

    assert pm.ypr2quaternion(0, 0, 0) == approx((1, 0, 0, 0))
    assert pm.ypr2quaternion(90, 0, 0) == approx((h, 0, 0, h))
    assert pm.ypr2quaternion(0, 90, 0) == approx((h, 0, h, 0))
    assert pm.ypr2quaternion(0, 0, 90) == approx((h, h, 0, 0))

    # heading east: body x axis is NED east
    assert pm.body2ned(1, 0, 0, *pm.quaternion2ypr((h, 0, 0, h))) == approx((0, 1, 0), abs=1e-12)


@pytest.mark.parametrize("ypr", ANGLES + VERTICAL)
def test_same_attitude(ypr):
    out = pm.quaternion2ypr(pm.ypr2quaternion(*ypr))

    assert matrix(out) == approx(matrix(ypr), abs=1e-12)
    assert all(isinstance(v, float) for v in out)


@pytest.mark.parametrize("ypr", ANGLES[:3])
def test_same_angles(ypr):
    assert pm.quaternion2ypr(pm.ypr2quaternion(*ypr)) == approx(ypr, abs=1e-12)

    rad = tuple(radians(v) for v in ypr)
    assert pm.quaternion2ypr(pm.ypr2quaternion(*rad, deg=False), deg=False) == approx(rad)


@pytest.mark.parametrize("ypr", VERTICAL)
def test_vertical_has_zero_roll(ypr):
    _, pitch, roll = pm.quaternion2ypr(pm.ypr2quaternion(*ypr))

    assert pitch == approx(ypr[1])
    assert roll == approx(0, abs=1e-12)


def test_conventions():
    w, x, y, z = q = pm.ypr2quaternion(30, 12, -8)

    assert pm.ypr2quaternion(30, 12, -8, scalar_first=False) == (x, y, z, w)
    assert pm.ypr2quaternion(30, 12, -8, direction="ned2body") == (w, -x, -y, -z)

    for args, kwargs in (
        ((x, y, z, w), {"scalar_first": False}),
        ((w, -x, -y, -z), {"direction": "ned2body"}),
        ((-x, -y, -z, w), {"scalar_first": False, "direction": "ned2body"}),
        ((-w, -x, -y, -z), {}),
        (tuple(3 * v for v in q), {}),
    ):
        assert pm.quaternion2ypr(args, **kwargs) == approx((30, 12, -8))


def test_invalid():
    with pytest.raises(ValueError, match="direction"):
        pm.quaternion2ypr((1, 0, 0, 0), direction="enu")
    with pytest.raises(ValueError, match="direction"):
        pm.ypr2quaternion(0, 0, 0, direction="enu")
    with pytest.raises(ValueError, match="4 elements"):
        pm.quaternion2ypr((1, 0, 0))
    with pytest.raises(ValueError, match="zeros"):
        pm.quaternion2ypr((0, 0, 0, 0))


@pytest.mark.parametrize("shape", [(1,), (5,), (2, 3), (0,)])
def test_arrays(shape):
    np = pytest.importorskip("numpy")

    yaw = np.linspace(-170, 170, int(np.prod(shape))).reshape(shape)
    q = pm.ypr2quaternion(yaw, 90, 20.0)
    assert q.shape == (*shape, 4)

    out = pm.quaternion2ypr(q)
    assert [v.shape for v in out] == [shape] * 3
    for i in np.ndindex(shape):
        assert q[i] == approx(np.array(pm.ypr2quaternion(float(yaw[i]), 90, 20.0)))
        assert matrix([float(v[i]) for v in out]) == approx(
            matrix((float(yaw[i]), 90, 20)), abs=1e-12
        )


def test_array_input_types():
    np = pytest.importorskip("numpy")

    q = pm.ypr2quaternion([10, 20], [1, 2], [3, 4])
    assert np.array(pm.quaternion2ypr(q.tolist())) == approx(np.array([[10, 20], [1, 2], [3, 4]]))

    # a missing value affects only its own row
    q[0, 1] = np.nan
    yaw, _, _ = pm.quaternion2ypr(q)
    assert np.isnan(yaw[0]) and yaw[1] == approx(20)

    with pytest.raises(ValueError, match="zeros"):
        pm.quaternion2ypr(np.zeros((2, 4)))


def test_scipy():
    np = pytest.importorskip("numpy")
    Rotation = pytest.importorskip("scipy.spatial.transform").Rotation

    q = np.random.default_rng(0).normal(size=(1000, 4))
    rotation = Rotation.from_quat(q)  # scalar last

    ypr = np.column_stack(pm.quaternion2ypr(q, scalar_first=False))
    assert ypr == approx(rotation.as_euler("ZYX", degrees=True), abs=1e-8)

    ours = pm.ypr2quaternion(*ypr.T, scalar_first=False)
    assert (Rotation.from_quat(ours) * rotation.inv()).magnitude().max() < 1e-12

    body2ned = np.moveaxis(np.array(pm.body2ned_matrix(*ypr.T)), -1, 0)
    assert body2ned == approx(rotation.as_matrix(), abs=1e-12)


def test_ros_axes():
    """ROS: ENU, body x forward, y left, z up. This recipe is in the documentation."""
    np = pytest.importorskip("numpy")
    Rotation = pytest.importorskip("scipy.spatial.transform").Rotation

    # not rotated in ROS is facing east, with level wings
    assert pm.quaternion2ypr((1, 0, 0, 1)) == approx((90, 0, 0))

    for x, y, z, w in np.random.default_rng(0).normal(size=(20, 4)):
        ypr = pm.quaternion2ypr((w + z, x + y, x - y, w - z))
        ref = Rotation.from_quat((x, y, z, w)).apply((1, -2, -3))  # y left, z up
        assert pm.body2enu(1, 2, 3, *ypr) == approx(tuple(ref))
