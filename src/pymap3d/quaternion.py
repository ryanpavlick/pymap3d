"""Quaternions: attitude as yaw, pitch and roll, rotation matrices, and quaternion math"""

from __future__ import annotations

from math import pi, tau

try:
    from numpy import asarray, stack
except ImportError:
    pass

from .mathfun import atan2, cos, degrees, hypot, radians, sin, sqrt
from .frames import _check_rotation, _cross
from .utils import match_shapes, sequence2array, unwrap_scalar

__all__ = [
    "quaternion2ypr",
    "ypr2quaternion",
    "quaternion2matrix",
    "matrix2quaternion",
    "quaternion_multiply",
    "quaternion_divide",
    "quaternion_conjugate",
    "quaternion_inverse",
    "quaternion_norm",
    "quaternion_normalize",
    "quaternion_rotate",
    "quaternion_interpolate",
]


def quaternion2ypr(
    q, *, scalar_first: bool = True, direction: str = "body2ned", deg: bool = True
) -> tuple:
    """
    Convert an attitude quaternion to yaw, pitch, roll for the functions in ``pymap3d.body``

    The quaternion relates NED (north, east, down) to body axes of x forward, y right, z down.
    ROS uses other axes: ENU, and body y left, z up. Convert a ROS quaternion (x, y, z, w) with
    ``quaternion2ypr((w + z, x + y, x - y, w - z))``, using the defaults for the other parameters.

    Parameters
    ----------
    q : array-like float
        quaternion of 4 elements, or array of shape (..., 4). It need not have unit length.
    scalar_first : bool, optional
        True: q is (w, x, y, z). False: q is (x, y, z, w), as in ROS and by default in SciPy.
    direction : str, optional
        "body2ned": q rotates vectors from body to NED axes. "ned2body": the inverse.
    deg : bool, optional
        degrees output (False: radians out)

    Results
    -------
    yaw : array-like float
        yaw, positive to the right, in [-180, 180) degrees
    pitch : array-like float
        pitch, positive nose up, in [-90, 90] degrees
    roll : array-like float
        roll, positive right wing down, in [-180, 180) degrees

    At a pitch of +/-90 degrees, only a combination of yaw and roll is defined, so roll is zero.

    References
    ----------
    * Bernardes, E., and Viollet, S. (2022). Quaternion to Euler angles conversion: a direct,
      general and computationally efficient method. PLOS ONE 17(11), e0276302.
      https://doi.org/10.1371/journal.pone.0276302
    """

    sign = _direction_sign(direction)

    w, x, y, z = _unpack(q, scalar_first)
    x, y, z = sign * x, sign * y, sign * z

    # In terms of half angles, these have length sin and cos of (pitch/2 + 45 degrees), and
    # direction (roll - yaw)/2 and (roll + yaw)/2. Unlike the usual asin(), this is accurate
    # for pitch near +/-90 degrees.
    up = hypot(w + y, x - z)
    down = hypot(w - y, x + z)
    difference = atan2(x - z, w + y)
    total = atan2(x + z, w - y)

    zero = (up == 0) & (down == 0)
    if zero.any() if hasattr(zero, "any") else zero:
        raise ValueError("quaternion must not be all zeros")

    # roll is zero if pitch is +/-90 degrees
    is_up = down < 1e-12 * up
    is_down = up < 1e-12 * down
    total = total * (1 - is_up) - difference * is_up
    difference = difference * (1 - is_down) - total * is_down

    yaw = (total - difference + pi) % tau - pi
    roll = (total + difference + pi) % tau - pi
    pitch = 2 * atan2(up, down) - pi / 2

    if deg:
        yaw, pitch, roll = degrees(yaw), degrees(pitch), degrees(roll)

    # rounding can give exactly +180 degrees
    half = 180 if deg else pi
    yaw, roll = yaw - 2 * half * (yaw >= half), roll - 2 * half * (roll >= half)

    return unwrap_scalar(yaw, pitch, roll)


def ypr2quaternion(
    yaw,
    pitch,
    roll,
    *,
    scalar_first: bool = True,
    direction: str = "body2ned",
    deg: bool = True,
):
    """
    Convert yaw, pitch, roll as used in ``pymap3d.body`` to a unit quaternion

    The quaternion relates NED (north, east, down) to body axes of x forward, y right, z down.

    Parameters
    ----------
    yaw : array-like float
        yaw, positive to the right
    pitch : array-like float
        pitch, positive nose up
    roll : array-like float
        roll, positive right wing down
    scalar_first : bool, optional
        True: give (w, x, y, z). False: give (x, y, z, w), as in ROS and by default in SciPy.
    direction : str, optional
        "body2ned": the quaternion rotates vectors from body to NED axes. "ned2body": the inverse.
    deg : bool, optional
        degrees input (False: radians in)

    Results
    -------
    q : tuple of float, or array of shape (..., 4) for array input
        quaternion. Of q and -q, which are the same attitude, the one with w >= 0 is given.

    References
    ----------
    * Conversion between quaternions and Euler angles. Wikipedia.
      https://en.wikipedia.org/wiki/Conversion_between_quaternions_and_Euler_angles
    """

    sign = _direction_sign(direction)

    yaw, pitch, roll = match_shapes(*sequence2array(yaw, pitch, roll))

    if deg:
        yaw, pitch, roll = radians(yaw), radians(pitch), radians(roll)

    cy, sy = cos(yaw / 2), sin(yaw / 2)
    cp, sp = cos(pitch / 2), sin(pitch / 2)
    cr, sr = cos(roll / 2), sin(roll / 2)

    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy

    positive = 1 - 2 * (w < 0)
    w = positive * w
    x, y, z = (sign * positive * v for v in (x, y, z))

    return _pack((w, x, y, z), scalar_first)


def quaternion2matrix(q, *, scalar_first: bool = True) -> tuple:
    """
    Rotation matrix that rotates vectors in the same way as a quaternion

    From ``ypr2quaternion()`` with its default direction, this is ``body2ned_matrix()``.

    Parameters
    ----------
    q : array-like float
        quaternion of 4 elements, or array of shape (..., 4). It need not have unit length.
    scalar_first : bool, optional
        True: quaternions are (w, x, y, z). False: (x, y, z, w), as in ROS and by default in SciPy.

    Results
    -------
    matrix : tuple
        3x3 rotation matrix, as a tuple of rows. Its elements are arrays if q is an array of more
        than one quaternion.

    References
    ----------
    * Quaternions and spatial rotation. Wikipedia.
      https://en.wikipedia.org/wiki/Quaternions_and_spatial_rotation
    """

    w, x, y, z = _unpack(q, scalar_first)
    s = 2 / _nonzero_square(w, x, y, z)

    return (
        unwrap_scalar(1 - s * (y * y + z * z), s * (x * y - w * z), s * (x * z + w * y)),
        unwrap_scalar(s * (x * y + w * z), 1 - s * (x * x + z * z), s * (y * z - w * x)),
        unwrap_scalar(s * (x * z - w * y), s * (y * z + w * x), 1 - s * (x * x + y * y)),
    )


def matrix2quaternion(matrix, *, scalar_first: bool = True):
    """
    Unit quaternion that rotates vectors in the same way as a rotation matrix

    Parameters
    ----------
    matrix : tuple or array
        3x3 rotation matrix. The first two dimensions are rows and columns, as in all matrices from
        PyMap3D. Others are kept in the result.
    scalar_first : bool, optional
        True: quaternions are (w, x, y, z). False: (x, y, z, w), as in ROS and by default in SciPy.

    Results
    -------
    q : tuple of float, or array of shape (..., 4) for array input
        quaternion. Of q and -q, which are the same rotation, the one with w >= 0 is given.

    References
    ----------
    * Shepperd, S. W. (1978). Quaternion from rotation matrix. Journal of Guidance and Control 1(3),
      223-224. https://doi.org/10.2514/3.55767b
    """

    _check_rotation(matrix)

    (xx, xy, xz), (yx, yy, yz), (zx, zy, zz) = (_floats(*row) for row in matrix)

    # Each row is a multiple of the quaternion: of 4w, 4x, 4y and 4z. Use the one with the largest
    # multiple, since the others can be close to zero.
    rows = (
        (1 + xx + yy + zz, zy - yz, xz - zx, yx - xy),
        (zy - yz, 1 + xx - yy - zz, xy + yx, xz + zx),
        (xz - zx, xy + yx, 1 - xx + yy - zz, yz + zy),
        (yx - xy, xz + zx, yz + zy, 1 - xx - yy + zz),
    )
    best = rows[0]
    size = rows[0][0]
    for i in (1, 2, 3):
        larger = rows[i][i] > size
        best = tuple(a * (1 - larger) + b * larger for a, b in zip(best, rows[i]))
        size = size * (1 - larger) + rows[i][i] * larger

    length = sqrt(sum(v * v for v in best)) * (1 - 2 * (best[0] < 0))

    return _pack(tuple(v / length for v in best), scalar_first)


def quaternion_multiply(q1, q2, *, scalar_first: bool = True):
    """
    Product of two quaternions

    Rotating by the product is the same as rotating by q2 first, and then by q1, like the product of
    their matrices.

    Parameters
    ----------
    q1 : array-like float
        quaternion of 4 elements, or array of shape (..., 4)
    q2 : array-like float
        quaternion of 4 elements, or array of shape (..., 4)
    scalar_first : bool, optional
        True: quaternions are (w, x, y, z). False: (x, y, z, w), as in ROS and by default in SciPy.

    Results
    -------
    q : tuple of float, or array of shape (..., 4) for array input
        product q1 q2

    References
    ----------
    * Quaternions and spatial rotation. Wikipedia.
      https://en.wikipedia.org/wiki/Quaternions_and_spatial_rotation
    """

    return _pack(_multiply(_unpack(q1, scalar_first), _unpack(q2, scalar_first)), scalar_first)


def quaternion_divide(q1, q2, *, scalar_first: bool = True):
    """
    Product of a quaternion and the inverse of another

    This is the rotation that, after rotating by q2, gives the same as rotating by q1. For two
    attitudes that rotate vectors from body to NED axes, it is the turn from q2 to q1, in NED axes.

    Parameters
    ----------
    q1 : array-like float
        quaternion of 4 elements, or array of shape (..., 4)
    q2 : array-like float
        quaternion of 4 elements, or array of shape (..., 4), to divide by. It can't be all zeros.
    scalar_first : bool, optional
        True: quaternions are (w, x, y, z). False: (x, y, z, w), as in ROS and by default in SciPy.

    Results
    -------
    q : tuple of float, or array of shape (..., 4) for array input
        q1 times the inverse of q2. The other order is the product of the inverse of q2 and q1.

    References
    ----------
    * Quaternions and spatial rotation. Wikipedia.
      https://en.wikipedia.org/wiki/Quaternions_and_spatial_rotation
    """

    return _pack(_multiply(_unpack(q1, scalar_first), _inverse(q2, scalar_first)), scalar_first)


def quaternion_conjugate(q, *, scalar_first: bool = True):
    """
    Conjugate of a quaternion, which for unit length is the opposite rotation

    Parameters
    ----------
    q : array-like float
        quaternion of 4 elements, or array of shape (..., 4)
    scalar_first : bool, optional
        True: quaternions are (w, x, y, z). False: (x, y, z, w), as in ROS and by default in SciPy.

    Results
    -------
    q : tuple of float, or array of shape (..., 4) for array input
        conjugate (w, -x, -y, -z), in the order of the input

    References
    ----------
    * Quaternions and spatial rotation. Wikipedia.
      https://en.wikipedia.org/wiki/Quaternions_and_spatial_rotation
    """

    w, x, y, z = _unpack(q, scalar_first)

    return _pack((w, -x, -y, -z), scalar_first)


def quaternion_inverse(q, *, scalar_first: bool = True):
    """
    Inverse of a quaternion, which is the opposite rotation

    Parameters
    ----------
    q : array-like float
        quaternion of 4 elements, or array of shape (..., 4). It can't be all zeros.
    scalar_first : bool, optional
        True: quaternions are (w, x, y, z). False: (x, y, z, w), as in ROS and by default in SciPy.

    Results
    -------
    q : tuple of float, or array of shape (..., 4) for array input
        inverse: the conjugate, divided by the square of the length

    References
    ----------
    * Quaternions and spatial rotation. Wikipedia.
      https://en.wikipedia.org/wiki/Quaternions_and_spatial_rotation
    """

    return _pack(_inverse(q, scalar_first), scalar_first)


def quaternion_norm(q):
    """
    Length of a quaternion, which is 1 for a rotation

    Parameters
    ----------
    q : array-like float
        quaternion of 4 elements, or array of shape (..., 4)

    Results
    -------
    norm : float, or array
        square root of the sum of the squares of the elements

    References
    ----------
    * Quaternions and spatial rotation. Wikipedia.
      https://en.wikipedia.org/wiki/Quaternions_and_spatial_rotation
    """

    return unwrap_scalar(sqrt(sum(v * v for v in _unpack(q, True))))[0]


def quaternion_normalize(q):
    """
    Scale a quaternion to a length of 1

    Parameters
    ----------
    q : array-like float
        quaternion of 4 elements, or array of shape (..., 4). It can't be all zeros.

    Results
    -------
    q : tuple of float, or array of shape (..., 4) for array input
        quaternion of unit length

    References
    ----------
    * Quaternions and spatial rotation. Wikipedia.
      https://en.wikipedia.org/wiki/Quaternions_and_spatial_rotation
    """

    parts = _unpack(q, True)
    length = sqrt(_nonzero_square(*parts))

    return _pack(tuple(v / length for v in parts), True)


def quaternion_rotate(q, x, y, z, *, scalar_first: bool = True) -> tuple:
    """
    Rotate vectors by a quaternion

    With a quaternion from ``ypr2quaternion()`` and its default direction, this is ``body2ned()``.
    Use ``quaternion_inverse()`` for the opposite rotation, as in Matlab quatrotate().

    Parameters
    ----------
    q : array-like float
        quaternion of 4 elements, or array of shape (..., 4). It need not have unit length.
    x : array-like float
        x component of the vector
    y : array-like float
        y component of the vector
    z : array-like float
        z component of the vector
    scalar_first : bool, optional
        True: quaternions are (w, x, y, z). False: (x, y, z, w), as in ROS and by default in SciPy.

    Results
    -------
    x : array-like float
        x component of the rotated vector
    y : array-like float
        y component of the rotated vector
    z : array-like float
        z component of the rotated vector

    References
    ----------
    * Quaternions and spatial rotation. Wikipedia.
      https://en.wikipedia.org/wiki/Quaternions_and_spatial_rotation
    """

    w, *axis = _unpack(q, scalar_first)
    v = _floats(x, y, z)
    s = 2 / _nonzero_square(w, *axis)

    once = _cross(axis, v)
    twice = _cross(axis, once)

    return unwrap_scalar(*(a + s * (w * b + c) for a, b, c in zip(v, once, twice)))


def quaternion_interpolate(q1, q2, fraction, *, scalar_first: bool = True):
    """
    Turn from one attitude to another at a constant rate, the shorter way around (SLERP)

    Parameters
    ----------
    q1 : array-like float
        quaternion of 4 elements, or array of shape (..., 4), at a fraction of 0
    q2 : array-like float
        quaternion of 4 elements, or array of shape (..., 4), at a fraction of 1
    fraction : array-like float
        part of the turn, from 0 to 1. An array gives one quaternion for each.
    scalar_first : bool, optional
        True: quaternions are (w, x, y, z). False: (x, y, z, w), as in ROS and by default in SciPy.

    Results
    -------
    q : tuple of float, or array of shape (..., 4) for array input
        quaternion of unit length

    For a fraction of 1, this may be -q2, which is the same rotation as q2.

    References
    ----------
    * Shoemake, K. (1985). Animating rotation with quaternion curves. ACM SIGGRAPH Computer
      Graphics 19(3), 245-254. https://doi.org/10.1145/325165.325242
    """

    a = _unpack(quaternion_normalize(q1), scalar_first)
    b = _unpack(quaternion_normalize(q2), scalar_first)
    (fraction,) = _floats(fraction)

    flip = 1 - 2 * (sum(u * v for u, v in zip(a, b)) < 0)
    b = tuple(flip * v for v in b)

    # angle between them, at most 90 degrees, which is accurate for small angles too
    apart = sqrt(sum((u - v) ** 2 for u, v in zip(a, b)))
    total = sqrt(sum((u + v) ** 2 for u, v in zip(a, b)))
    angle = 2 * atan2(apart, total)

    # below this angle, sin(x) is x to double precision
    small = angle < 1e-8
    size = sin(angle) + small
    first = sin((1 - fraction) * angle) / size * (1 - small) + (1 - fraction) * small
    second = sin(fraction * angle) / size * (1 - small) + fraction * small

    parts = tuple(first * u + second * v for u, v in zip(a, b))
    length = sqrt(sum(v * v for v in parts))

    return _pack(tuple(v / length for v in parts), scalar_first)


def _unpack(q, scalar_first: bool) -> tuple:
    """Elements w, x, y, z of a quaternion"""

    try:
        q = asarray(q, dtype=float)
        size = q.shape[-1] if q.shape else 0
        parts = [q[..., i] for i in range(size)]
    except NameError:
        parts = [float(v) for v in q]

    if len(parts) != 4:
        raise ValueError("quaternion must have 4 elements, in the last dimension of an array")

    return tuple(parts) if scalar_first else (parts[3], *parts[:3])


def _pack(q: tuple, scalar_first: bool):
    """A tuple for one quaternion, and an array for more"""

    w, x, y, z = match_shapes(*q)
    q = (w, x, y, z) if scalar_first else (x, y, z, w)

    return stack(q, axis=-1) if getattr(w, "shape", ()) else unwrap_scalar(*q)


def _floats(*values) -> tuple:
    return tuple(1.0 * v for v in sequence2array(*values))


def _nonzero_square(w, x, y, z):
    """Square of the length"""

    square = w * w + x * x + y * y + z * z
    zero = square == 0
    if zero.any() if hasattr(zero, "any") else zero:
        raise ValueError("quaternion must not be all zeros")

    return square


def _inverse(q, scalar_first: bool) -> tuple:
    w, x, y, z = _unpack(q, scalar_first)
    square = _nonzero_square(w, x, y, z)

    return w / square, -x / square, -y / square, -z / square


def _multiply(a, b) -> tuple:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b

    return (
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    )


def _direction_sign(direction: str) -> int:
    """The inverse of a rotation has the opposite sign of x, y, z"""

    if direction == "body2ned":
        return 1
    if direction == "ned2body":
        return -1

    raise ValueError("direction must be 'body2ned' or 'ned2body'")
