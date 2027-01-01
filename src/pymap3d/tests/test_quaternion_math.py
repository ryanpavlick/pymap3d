"""Quaternion functions, compared with rotation matrices and SciPy"""

from math import isnan, nan, sqrt

import pytest
from pytest import approx

import pymap3d as pm

QUATERNIONS = [
    (1, 0, 0, 0),
    (0, 1, 0, 0),
    (0, 0, 1, 0),
    (0, 0, 0, 1),
    (0.5, -0.5, 0.5, 0.5),
    (1, 2, 3, 4),
    (-0.1, 5, -3, 0.2),
    (1e-9, 1, 1e-9, 0),
    (-3, 1e-7, 0, 0),
]
PAIRS = [(a, b) for a in QUATERNIONS for b in QUATERNIONS]


def unit(q):
    size = sqrt(sum(v * v for v in q))
    return [v / size for v in q]


def same_rotation(a, b, tol=1e-12):
    a, b = unit(a), unit(b)
    return abs(abs(sum(u * v for u, v in zip(a, b))) - 1) < tol


def flat(matrix):
    return [v for row in matrix for v in row]


def matmul(a, b):
    return [sum(a[i][k] * b[k][j] for k in range(3)) for i in range(3) for j in range(3)]


def test_known():
    h = sqrt(0.5)

    # a quarter turn about z takes x to y
    assert pm.quaternion_rotate((h, 0, 0, h), 1, 0, 0) == approx((0, 1, 0), abs=1e-15)
    # i j = k
    assert pm.quaternion_multiply((0, 1, 0, 0), (0, 0, 1, 0)) == approx((0, 0, 0, 1))
    assert pm.quaternion_multiply((1, 2, 3, 4), (5, 6, 7, 8)) == approx((-60, 12, 30, 24))
    assert pm.quaternion_conjugate((1, 2, 3, 4)) == (1, -2, -3, -4)
    assert pm.quaternion_norm((1, 2, 3, 4)) == approx(sqrt(30))
    assert pm.quaternion_normalize((0, 0, 3, 4)) == approx((0, 0, 0.6, 0.8))
    assert pm.quaternion_inverse((0, 0, 0, 2)) == approx((0, 0, 0, -0.5))


@pytest.mark.parametrize("q", QUATERNIONS)
def test_matrix(q):
    matrix = pm.quaternion2matrix(q)
    v = (1.0, -2.0, 3.0)

    assert pm.quaternion_rotate(q, *v) == approx([sum(a * b for a, b in zip(r, v)) for r in matrix])
    back = pm.matrix2quaternion(matrix)
    assert back[0] >= 0
    assert pm.quaternion_norm(back) == approx(1)
    assert flat(pm.quaternion2matrix(back)) == approx(flat(matrix), abs=1e-14)
    assert same_rotation(back, q)


@pytest.mark.parametrize("ypr", [(0, 0, 0), (30, 12, -8), (-170, -45, 100), (40, 90, 25)])
def test_same_as_body(ypr):
    q = pm.ypr2quaternion(*ypr)

    assert flat(pm.quaternion2matrix(q)) == approx(flat(pm.body2ned_matrix(*ypr)), abs=1e-15)
    assert pm.quaternion_rotate(q, 1, 2, 3) == approx(pm.body2ned(1, 2, 3, *ypr))
    assert pm.quaternion_rotate(pm.quaternion_inverse(q), 1, 2, 3) == approx(
        pm.ned2body(1, 2, 3, *ypr)
    )
    assert pm.matrix2quaternion(pm.body2ned_matrix(*ypr)) == approx(q)


@pytest.mark.parametrize("q1, q2", PAIRS)
def test_product(q1, q2):
    product = pm.quaternion_multiply(q1, q2)

    expected = matmul(pm.quaternion2matrix(q1), pm.quaternion2matrix(q2))
    assert flat(pm.quaternion2matrix(product)) == approx(expected, abs=1e-14)
    assert pm.quaternion_norm(product) == approx(pm.quaternion_norm(q1) * pm.quaternion_norm(q2))
    assert pm.quaternion_divide(product, q2) == approx(q1, abs=1e-14)


@pytest.mark.parametrize("q1, q2", PAIRS)
def test_interpolate(q1, q2):
    def angle(a, b):
        w, *v = pm.quaternion_normalize(pm.quaternion_divide(a, b))
        return pm.mathfun.atan2(sqrt(sum(i * i for i in v)), abs(w))

    assert same_rotation(pm.quaternion_interpolate(q1, q2, 0), q1)
    assert same_rotation(pm.quaternion_interpolate(q1, q2, 1), q2)

    part = pm.quaternion_interpolate(q1, q2, 0.3)
    assert pm.quaternion_norm(part) == approx(1)
    total = angle(q2, q1)
    assert angle(part, q1) == approx(0.3 * total, abs=1e-12)
    assert angle(q2, part) == approx(0.7 * total, abs=1e-12)


def test_scalar_last():
    a, b = (1, 2, 3, 4), (-0.1, 5, -3, 0.2)

    def last(q):
        return (*q[1:], q[0])

    for func in (pm.quaternion_multiply, pm.quaternion_divide):
        assert func(last(a), last(b), scalar_first=False) == approx(last(func(a, b)))
    for func in (pm.quaternion_conjugate, pm.quaternion_inverse):
        assert func(last(a), scalar_first=False) == approx(last(func(a)))
    assert pm.quaternion_normalize(last(a)) == approx(last(pm.quaternion_normalize(a)))
    assert pm.quaternion_rotate(last(a), 1, 2, 3, scalar_first=False) == approx(
        pm.quaternion_rotate(a, 1, 2, 3)
    )
    assert pm.quaternion_interpolate(last(a), last(b), 0.2, scalar_first=False) == approx(
        last(pm.quaternion_interpolate(a, b, 0.2))
    )
    matrix = pm.quaternion2matrix(a)
    assert pm.quaternion2matrix(last(a), scalar_first=False) == matrix
    assert pm.matrix2quaternion(matrix, scalar_first=False) == last(pm.matrix2quaternion(matrix))


def test_invalid():
    zero = (0, 0, 0, 0)

    for func in (pm.quaternion2matrix, pm.quaternion_inverse, pm.quaternion_normalize):
        with pytest.raises(ValueError, match="zeros"):
            func(zero)
    with pytest.raises(ValueError, match="zeros"):
        pm.quaternion_rotate(zero, 1, 2, 3)
    with pytest.raises(ValueError, match="zeros"):
        pm.quaternion_divide((1, 0, 0, 0), zero)
    with pytest.raises(ValueError, match="4 elements"):
        pm.quaternion_multiply((1, 0, 0), zero)
    with pytest.raises(ValueError, match="rotation"):
        pm.matrix2quaternion(((1, 0, 0), (0, 1, 0), (0, 0, -1)))

    assert all(isnan(v) for v in pm.quaternion_normalize((1, nan, 0, 0)))


def test_arrays():
    """against SciPy, and broadcasting"""

    np = pytest.importorskip("numpy")
    Rotation = pytest.importorskip("scipy.spatial.transform").Rotation

    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(2, 500, 4))
    ra, rb = (Rotation.from_quat(np.roll(q, -1, axis=-1)) for q in (a, b))
    v = rng.normal(size=(500, 3))

    def check(q, rotation):
        assert q.shape == (500, 4)
        other = np.roll(rotation.as_quat(), 1, axis=-1)
        q = pm.quaternion_normalize(q)
        np.testing.assert_allclose(abs((q * other).sum(axis=-1)), 1, atol=1e-13)

    check(pm.quaternion_multiply(a, b), ra * rb)
    check(pm.quaternion_divide(a, b), ra * rb.inv())
    check(pm.quaternion_inverse(a), ra.inv())
    matrix = np.array(pm.quaternion2matrix(a))
    np.testing.assert_allclose(np.moveaxis(matrix, -1, 0), ra.as_matrix(), atol=1e-14)
    check(pm.matrix2quaternion(matrix), ra)
    np.testing.assert_allclose(
        np.stack(pm.quaternion_rotate(a, *v.T), axis=-1), ra.apply(v), atol=1e-13
    )
    check(
        pm.quaternion_interpolate(a, b, 0.4),
        ra * Rotation.from_rotvec(0.4 * (ra.inv() * rb).as_rotvec()),
    )

    # one quaternion with many vectors, fractions or quaternions
    one = pm.quaternion_rotate(tuple(a[0]), *v.T)
    np.testing.assert_allclose(np.stack(one, axis=-1), ra[0].apply(v), atol=1e-13)
    assert pm.quaternion_interpolate(a[0], b[0], [0, 0.5, 1]).shape == (3, 4)
    np.testing.assert_allclose(
        pm.quaternion_multiply(a[0], b)[7], pm.quaternion_multiply(a[0], b[7]), atol=1e-15
    )
    assert pm.quaternion_norm(a.reshape(5, 100, 4)).shape == (5, 100)


def test_quaternion_range():
    for yaw in range(-180, 181, 12):
        for roll in range(-180, 181, 12):
            q = pm.ypr2quaternion(yaw, 0, roll)
            for v in pm.quaternion2ypr(q)[::2]:
                assert -180 <= v < 180
