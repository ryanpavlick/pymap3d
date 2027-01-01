"""Convert attitude quaternions to and from yaw, pitch, roll"""

from __future__ import annotations

from math import pi, tau

try:
    from numpy import asarray, stack
except ImportError:
    pass

from .mathfun import atan2, cos, degrees, hypot, radians, sin
from .utils import match_shapes, sequence2array, unwrap_scalar

__all__ = ["quaternion2ypr", "ypr2quaternion"]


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

    try:
        q = asarray(q, dtype=float)
        size = q.shape[-1] if q.shape else 0
        parts = [q[..., i] for i in range(size)]
    except NameError:
        parts = [float(v) for v in q]

    if len(parts) != 4:
        raise ValueError("quaternion must have 4 elements, in the last dimension of an array")

    w, x, y, z = parts if scalar_first else (parts[3], *parts[:3])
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

    q = (w, x, y, z) if scalar_first else (x, y, z, w)

    return stack(q, axis=-1) if getattr(w, "shape", ()) else unwrap_scalar(*q)


def _direction_sign(direction: str) -> int:
    """The inverse of a rotation has the opposite sign of x, y, z"""

    if direction == "body2ned":
        return 1
    if direction == "ned2body":
        return -1

    raise ValueError("direction must be 'body2ned' or 'ned2body'")
