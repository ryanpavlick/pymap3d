"""Transforms involving an aerospace body frame."""

from __future__ import annotations

from math import pi, tau

from .ecef import ecef2enu, enu2ecef
from .ellipsoid import Ellipsoid
from .enu import aer2enu, enu2aer, enu2geodetic, geodetic2enu
from .frames import (
    _body2ecef_rotation,
    _body2enu_rotation,
    _body2ned_rotation,
    _body2nwu_rotation,
    _body2sez_rotation,
    _check_rotation,
    _ecef2body_rotation,
    _enu2body_rotation,
    _matvec3,
    _ned2body_rotation,
    _nwu2body_rotation,
    _sez2body_rotation,
    _transpose3,
)
from .mathfun import atan2, cos, degrees, hypot, sin
from .ned import ecef2ned, ned2ecef, ned2geodetic, geodetic2ned
from .nwu import ecef2nwu, geodetic2nwu, nwu2ecef, nwu2geodetic
from .sez import ecef2sez, geodetic2sez, sez2ecef, sez2geodetic
from .utils import sequence2array, unwrap_scalar

__all__ = [
    "body_matrix",
    "matrix2ypr",
    "ned2body_matrix",
    "body2ned_matrix",
    "enu2body_matrix",
    "body2enu_matrix",
    "sez2body_matrix",
    "body2sez_matrix",
    "nwu2body_matrix",
    "body2nwu_matrix",
    "ned2body",
    "body2ned",
    "enu2body",
    "body2enu",
    "sez2body",
    "body2sez",
    "nwu2body",
    "body2nwu",
    "ecef2body",
    "body2ecef",
    "ecef2bodyv",
    "body2ecefv",
    "geodetic2body",
    "body2geodetic",
    "ecef2bodyaer",
    "bodyaer2ecef",
    "geodetic2bodyaer",
    "bodyaer2geodetic",
]


def body_matrix(yaw, pitch, roll, sequence: str = "zyx", deg: bool = True):
    """
    Rotation matrix that maps north, east, down vectors into body axes

    The same as ``ned2body_matrix()``. Body axes are x forward, y right, z down. Yaw, pitch and roll
    are always relative to north, east, down.

    Parameters
    ----------
    yaw : array-like float
        yaw (heading), clockwise from north, positive to the right
    pitch : array-like float
        pitch, positive nose up
    roll : array-like float
        roll, positive right wing down
    sequence : str, optional
        order of rotations. Only "zyx" is supported: yaw, then pitch, then roll.
    deg : bool, optional
        degrees input (False: radians in)

    Results
    -------
    matrix : tuple
        3x3 rotation matrix. Its elements are arrays if the inputs are.

    References
    ----------
    * Conversion between quaternions and Euler angles. Wikipedia.
      https://en.wikipedia.org/wiki/Conversion_between_quaternions_and_Euler_angles
    """

    return _ned2body_rotation(yaw, pitch, roll, sequence=sequence, deg=deg)


def ned2body_matrix(yaw, pitch, roll, sequence: str = "zyx", deg: bool = True):
    """
    Rotation matrix that maps north, east, down vectors into body axes (forward, right, down)

    Body axes are x forward, y right, z down. Yaw, pitch and roll are always relative to north,
    east, down.

    Parameters
    ----------
    yaw : array-like float
        yaw (heading), clockwise from north, positive to the right
    pitch : array-like float
        pitch, positive nose up
    roll : array-like float
        roll, positive right wing down
    sequence : str, optional
        order of rotations. Only "zyx" is supported: yaw, then pitch, then roll.
    deg : bool, optional
        degrees input (False: radians in)

    Results
    -------
    matrix : tuple
        3x3 rotation matrix. Its elements are arrays if the inputs are.

    References
    ----------
    * Conversion between quaternions and Euler angles. Wikipedia.
      https://en.wikipedia.org/wiki/Conversion_between_quaternions_and_Euler_angles
    """

    return _ned2body_rotation(yaw, pitch, roll, sequence=sequence, deg=deg)


def body2ned_matrix(yaw, pitch, roll, sequence: str = "zyx", deg: bool = True):
    """
    Rotation matrix that maps body axes (forward, right, down) vectors into north, east, down

    Body axes are x forward, y right, z down. Yaw, pitch and roll are always relative to north,
    east, down.

    Parameters
    ----------
    yaw : array-like float
        yaw (heading), clockwise from north, positive to the right
    pitch : array-like float
        pitch, positive nose up
    roll : array-like float
        roll, positive right wing down
    sequence : str, optional
        order of rotations. Only "zyx" is supported: yaw, then pitch, then roll.
    deg : bool, optional
        degrees input (False: radians in)

    Results
    -------
    matrix : tuple
        3x3 rotation matrix. Its elements are arrays if the inputs are.

    References
    ----------
    * Conversion between quaternions and Euler angles. Wikipedia.
      https://en.wikipedia.org/wiki/Conversion_between_quaternions_and_Euler_angles
    """

    return _body2ned_rotation(yaw, pitch, roll, sequence=sequence, deg=deg)


def matrix2ypr(matrix, *, direction: str = "ned2body", deg: bool = True) -> tuple:
    """
    Yaw, pitch and roll from a rotation matrix, the inverse of ``ned2body_matrix()``

    Besides NED, the matrix can be from any axes of forward, right, down, such as for the attitude of
    a satellite relative to its orbit axes from ``ecef2lvlh_matrix()``. With NumPy, for a
    satellite whose attitude is known as a matrix from ECEF to body axes:

        matrix2ypr(numpy.array(ecef2body) @ numpy.array(ned2ecef_matrix(lat, lon)))

    Parameters
    ----------
    matrix : tuple or array
        3x3 rotation matrix. The first two dimensions are rows and columns, as in all matrices from
        PyMap3D. Others are kept in the results.
    direction : str, optional
        "ned2body": the matrix maps vectors from NED to body axes. "body2ned": the inverse.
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
    """

    if direction not in ("ned2body", "body2ned"):
        raise ValueError("direction must be 'ned2body' or 'body2ned'")
    _check_rotation(matrix)

    m = matrix if direction == "ned2body" else _transpose3(matrix)

    level = hypot(m[0][0], m[0][1])
    pitch = atan2(-m[0][2], level)

    # if pitch is +/-90 degrees, use yaw for a roll of zero
    steep = level < 1e-12
    yaw = atan2(
        m[0][1] * (1 - steep) - m[1][0] * steep,
        m[0][0] * (1 - steep) + m[1][1] * steep,
    )
    # roll that goes with this yaw, which is accurate for pitch near +/-90 degrees too
    sy, cy = sin(yaw), cos(yaw)
    roll = atan2(sy * m[2][0] - cy * m[2][1], cy * m[1][1] - sy * m[1][0]) * (1 - steep)

    yaw, roll = (yaw + pi) % tau - pi, (roll + pi) % tau - pi
    if deg:
        yaw, pitch, roll = degrees(yaw), degrees(pitch), degrees(roll)

    # rounding can give exactly +180 degrees
    half = 180 if deg else pi
    yaw, roll = yaw - 2 * half * (yaw >= half), roll - 2 * half * (roll >= half)

    return unwrap_scalar(yaw, pitch, roll)


def enu2body_matrix(yaw, pitch, roll, sequence: str = "zyx", deg: bool = True):
    """
    Rotation matrix that maps east, north, up vectors into body axes (forward, right, down)

    Body axes are x forward, y right, z down. Yaw, pitch and roll are always relative to north,
    east, down.

    Parameters
    ----------
    yaw : array-like float
        yaw (heading), clockwise from north, positive to the right
    pitch : array-like float
        pitch, positive nose up
    roll : array-like float
        roll, positive right wing down
    sequence : str, optional
        order of rotations. Only "zyx" is supported: yaw, then pitch, then roll.
    deg : bool, optional
        degrees input (False: radians in)

    Results
    -------
    matrix : tuple
        3x3 rotation matrix. Its elements are arrays if the inputs are.

    References
    ----------
    * Conversion between quaternions and Euler angles. Wikipedia.
      https://en.wikipedia.org/wiki/Conversion_between_quaternions_and_Euler_angles
    """

    return _enu2body_rotation(yaw, pitch, roll, sequence=sequence, deg=deg)


def body2enu_matrix(yaw, pitch, roll, sequence: str = "zyx", deg: bool = True):
    """
    Rotation matrix that maps body axes (forward, right, down) vectors into east, north, up

    Body axes are x forward, y right, z down. Yaw, pitch and roll are always relative to north,
    east, down.

    Parameters
    ----------
    yaw : array-like float
        yaw (heading), clockwise from north, positive to the right
    pitch : array-like float
        pitch, positive nose up
    roll : array-like float
        roll, positive right wing down
    sequence : str, optional
        order of rotations. Only "zyx" is supported: yaw, then pitch, then roll.
    deg : bool, optional
        degrees input (False: radians in)

    Results
    -------
    matrix : tuple
        3x3 rotation matrix. Its elements are arrays if the inputs are.

    References
    ----------
    * Conversion between quaternions and Euler angles. Wikipedia.
      https://en.wikipedia.org/wiki/Conversion_between_quaternions_and_Euler_angles
    """

    return _body2enu_rotation(yaw, pitch, roll, sequence=sequence, deg=deg)


def sez2body_matrix(yaw, pitch, roll, sequence: str = "zyx", deg: bool = True):
    """
    Rotation matrix that maps south, east, zenith vectors into body axes (forward, right, down)

    Body axes are x forward, y right, z down. Yaw, pitch and roll are always relative to north,
    east, down.

    Parameters
    ----------
    yaw : array-like float
        yaw (heading), clockwise from north, positive to the right
    pitch : array-like float
        pitch, positive nose up
    roll : array-like float
        roll, positive right wing down
    sequence : str, optional
        order of rotations. Only "zyx" is supported: yaw, then pitch, then roll.
    deg : bool, optional
        degrees input (False: radians in)

    Results
    -------
    matrix : tuple
        3x3 rotation matrix. Its elements are arrays if the inputs are.

    References
    ----------
    * Conversion between quaternions and Euler angles. Wikipedia.
      https://en.wikipedia.org/wiki/Conversion_between_quaternions_and_Euler_angles
    """

    return _sez2body_rotation(yaw, pitch, roll, sequence=sequence, deg=deg)


def body2sez_matrix(yaw, pitch, roll, sequence: str = "zyx", deg: bool = True):
    """
    Rotation matrix that maps body axes (forward, right, down) vectors into south, east, zenith

    Body axes are x forward, y right, z down. Yaw, pitch and roll are always relative to north,
    east, down.

    Parameters
    ----------
    yaw : array-like float
        yaw (heading), clockwise from north, positive to the right
    pitch : array-like float
        pitch, positive nose up
    roll : array-like float
        roll, positive right wing down
    sequence : str, optional
        order of rotations. Only "zyx" is supported: yaw, then pitch, then roll.
    deg : bool, optional
        degrees input (False: radians in)

    Results
    -------
    matrix : tuple
        3x3 rotation matrix. Its elements are arrays if the inputs are.

    References
    ----------
    * Conversion between quaternions and Euler angles. Wikipedia.
      https://en.wikipedia.org/wiki/Conversion_between_quaternions_and_Euler_angles
    """

    return _body2sez_rotation(yaw, pitch, roll, sequence=sequence, deg=deg)


def nwu2body_matrix(yaw, pitch, roll, sequence: str = "zyx", deg: bool = True):
    """
    Rotation matrix that maps north, west, up vectors into body axes (forward, right, down)

    Body axes are x forward, y right, z down. Yaw, pitch and roll are always relative to north,
    east, down.

    Parameters
    ----------
    yaw : array-like float
        yaw (heading), clockwise from north, positive to the right
    pitch : array-like float
        pitch, positive nose up
    roll : array-like float
        roll, positive right wing down
    sequence : str, optional
        order of rotations. Only "zyx" is supported: yaw, then pitch, then roll.
    deg : bool, optional
        degrees input (False: radians in)

    Results
    -------
    matrix : tuple
        3x3 rotation matrix. Its elements are arrays if the inputs are.

    References
    ----------
    * Conversion between quaternions and Euler angles. Wikipedia.
      https://en.wikipedia.org/wiki/Conversion_between_quaternions_and_Euler_angles
    """

    return _nwu2body_rotation(yaw, pitch, roll, sequence=sequence, deg=deg)


def body2nwu_matrix(yaw, pitch, roll, sequence: str = "zyx", deg: bool = True):
    """
    Rotation matrix that maps body axes (forward, right, down) vectors into north, west, up

    Body axes are x forward, y right, z down. Yaw, pitch and roll are always relative to north,
    east, down.

    Parameters
    ----------
    yaw : array-like float
        yaw (heading), clockwise from north, positive to the right
    pitch : array-like float
        pitch, positive nose up
    roll : array-like float
        roll, positive right wing down
    sequence : str, optional
        order of rotations. Only "zyx" is supported: yaw, then pitch, then roll.
    deg : bool, optional
        degrees input (False: radians in)

    Results
    -------
    matrix : tuple
        3x3 rotation matrix. Its elements are arrays if the inputs are.

    References
    ----------
    * Conversion between quaternions and Euler angles. Wikipedia.
      https://en.wikipedia.org/wiki/Conversion_between_quaternions_and_Euler_angles
    """

    return _body2nwu_rotation(yaw, pitch, roll, sequence=sequence, deg=deg)


def ned2body(n, e, d, yaw, pitch, roll, sequence: str = "zyx", deg: bool = True):
    """
    North, east, down to body axes

    Body axes are x forward, y right, z down. Yaw, pitch and roll are always relative to north,
    east, down.

    Parameters
    ----------
    n : array-like float
        north [meters]
    e : array-like float
        east [meters]
    d : array-like float
        down [meters]
    yaw : array-like float
        yaw (heading), clockwise from north, positive to the right
    pitch : array-like float
        pitch, positive nose up
    roll : array-like float
        roll, positive right wing down
    sequence : str, optional
        order of rotations. Only "zyx" is supported: yaw, then pitch, then roll.
    deg : bool, optional
        degrees input (False: radians in)

    Results
    -------
    xb : array-like float
        forward [meters]
    yb : array-like float
        right [meters]
    zb : array-like float
        down, relative to the vehicle [meters]
    """

    return _matvec3(ned2body_matrix(yaw, pitch, roll, sequence=sequence, deg=deg), (n, e, d))


def body2ned(xb, yb, zb, yaw, pitch, roll, sequence: str = "zyx", deg: bool = True):
    """
    Body axes to north, east, down

    Body axes are x forward, y right, z down. Yaw, pitch and roll are always relative to north,
    east, down.

    Parameters
    ----------
    xb : array-like float
        forward [meters]
    yb : array-like float
        right [meters]
    zb : array-like float
        down, relative to the vehicle [meters]
    yaw : array-like float
        yaw (heading), clockwise from north, positive to the right
    pitch : array-like float
        pitch, positive nose up
    roll : array-like float
        roll, positive right wing down
    sequence : str, optional
        order of rotations. Only "zyx" is supported: yaw, then pitch, then roll.
    deg : bool, optional
        degrees input (False: radians in)

    Results
    -------
    n : array-like float
        north [meters]
    e : array-like float
        east [meters]
    d : array-like float
        down [meters]
    """

    return _matvec3(body2ned_matrix(yaw, pitch, roll, sequence=sequence, deg=deg), (xb, yb, zb))


def enu2body(e, n, u, yaw, pitch, roll, sequence: str = "zyx", deg: bool = True):
    """
    East, north, up to body axes

    Body axes are x forward, y right, z down. Yaw, pitch and roll are always relative to north,
    east, down.

    Parameters
    ----------
    e : array-like float
        east [meters]
    n : array-like float
        north [meters]
    u : array-like float
        up [meters]
    yaw : array-like float
        yaw (heading), clockwise from north, positive to the right
    pitch : array-like float
        pitch, positive nose up
    roll : array-like float
        roll, positive right wing down
    sequence : str, optional
        order of rotations. Only "zyx" is supported: yaw, then pitch, then roll.
    deg : bool, optional
        degrees input (False: radians in)

    Results
    -------
    xb : array-like float
        forward [meters]
    yb : array-like float
        right [meters]
    zb : array-like float
        down, relative to the vehicle [meters]
    """

    return _matvec3(enu2body_matrix(yaw, pitch, roll, sequence=sequence, deg=deg), (e, n, u))


def body2enu(xb, yb, zb, yaw, pitch, roll, sequence: str = "zyx", deg: bool = True):
    """
    Body axes to east, north, up

    Body axes are x forward, y right, z down. Yaw, pitch and roll are always relative to north,
    east, down.

    Parameters
    ----------
    xb : array-like float
        forward [meters]
    yb : array-like float
        right [meters]
    zb : array-like float
        down, relative to the vehicle [meters]
    yaw : array-like float
        yaw (heading), clockwise from north, positive to the right
    pitch : array-like float
        pitch, positive nose up
    roll : array-like float
        roll, positive right wing down
    sequence : str, optional
        order of rotations. Only "zyx" is supported: yaw, then pitch, then roll.
    deg : bool, optional
        degrees input (False: radians in)

    Results
    -------
    e : array-like float
        east [meters]
    n : array-like float
        north [meters]
    u : array-like float
        up [meters]
    """

    return _matvec3(body2enu_matrix(yaw, pitch, roll, sequence=sequence, deg=deg), (xb, yb, zb))


def sez2body(s, e, z, yaw, pitch, roll, sequence: str = "zyx", deg: bool = True):
    """
    South, east, zenith to body axes

    Body axes are x forward, y right, z down. Yaw, pitch and roll are always relative to north,
    east, down.

    Parameters
    ----------
    s : array-like float
        south [meters]
    e : array-like float
        east [meters]
    z : array-like float
        zenith, which is up [meters]
    yaw : array-like float
        yaw (heading), clockwise from north, positive to the right
    pitch : array-like float
        pitch, positive nose up
    roll : array-like float
        roll, positive right wing down
    sequence : str, optional
        order of rotations. Only "zyx" is supported: yaw, then pitch, then roll.
    deg : bool, optional
        degrees input (False: radians in)

    Results
    -------
    xb : array-like float
        forward [meters]
    yb : array-like float
        right [meters]
    zb : array-like float
        down, relative to the vehicle [meters]
    """

    return _matvec3(sez2body_matrix(yaw, pitch, roll, sequence=sequence, deg=deg), (s, e, z))


def body2sez(xb, yb, zb, yaw, pitch, roll, sequence: str = "zyx", deg: bool = True):
    """
    Body axes to south, east, zenith

    Body axes are x forward, y right, z down. Yaw, pitch and roll are always relative to north,
    east, down.

    Parameters
    ----------
    xb : array-like float
        forward [meters]
    yb : array-like float
        right [meters]
    zb : array-like float
        down, relative to the vehicle [meters]
    yaw : array-like float
        yaw (heading), clockwise from north, positive to the right
    pitch : array-like float
        pitch, positive nose up
    roll : array-like float
        roll, positive right wing down
    sequence : str, optional
        order of rotations. Only "zyx" is supported: yaw, then pitch, then roll.
    deg : bool, optional
        degrees input (False: radians in)

    Results
    -------
    s : array-like float
        south [meters]
    e : array-like float
        east [meters]
    z : array-like float
        zenith, which is up [meters]
    """

    return _matvec3(body2sez_matrix(yaw, pitch, roll, sequence=sequence, deg=deg), (xb, yb, zb))


def nwu2body(n, w, u, yaw, pitch, roll, sequence: str = "zyx", deg: bool = True):
    """
    North, west, up to body axes

    Body axes are x forward, y right, z down. Yaw, pitch and roll are always relative to north,
    east, down.

    Parameters
    ----------
    n : array-like float
        north [meters]
    w : array-like float
        west [meters]
    u : array-like float
        up [meters]
    yaw : array-like float
        yaw (heading), clockwise from north, positive to the right
    pitch : array-like float
        pitch, positive nose up
    roll : array-like float
        roll, positive right wing down
    sequence : str, optional
        order of rotations. Only "zyx" is supported: yaw, then pitch, then roll.
    deg : bool, optional
        degrees input (False: radians in)

    Results
    -------
    xb : array-like float
        forward [meters]
    yb : array-like float
        right [meters]
    zb : array-like float
        down, relative to the vehicle [meters]
    """

    return _matvec3(nwu2body_matrix(yaw, pitch, roll, sequence=sequence, deg=deg), (n, w, u))


def body2nwu(xb, yb, zb, yaw, pitch, roll, sequence: str = "zyx", deg: bool = True):
    """
    Body axes to north, west, up

    Body axes are x forward, y right, z down. Yaw, pitch and roll are always relative to north,
    east, down.

    Parameters
    ----------
    xb : array-like float
        forward [meters]
    yb : array-like float
        right [meters]
    zb : array-like float
        down, relative to the vehicle [meters]
    yaw : array-like float
        yaw (heading), clockwise from north, positive to the right
    pitch : array-like float
        pitch, positive nose up
    roll : array-like float
        roll, positive right wing down
    sequence : str, optional
        order of rotations. Only "zyx" is supported: yaw, then pitch, then roll.
    deg : bool, optional
        degrees input (False: radians in)

    Results
    -------
    n : array-like float
        north [meters]
    w : array-like float
        west [meters]
    u : array-like float
        up [meters]
    """

    return _matvec3(body2nwu_matrix(yaw, pitch, roll, sequence=sequence, deg=deg), (xb, yb, zb))


def ecef2body(
    x,
    y,
    z,
    lat0,
    lon0,
    h0,
    yaw,
    pitch,
    roll,
    ell: Ellipsoid | None = None,
    frame: str = "ned",
    sequence: str = "zyx",
    deg: bool = True,
):
    """
    ECEF coordinates of a target to its position in the body axes of a vehicle

    Body axes are x forward, y right, z down. Yaw, pitch and roll are always relative to north,
    east, down.

    Parameters
    ----------
    x : array-like float
        x ECEF coordinate of the target [meters]
    y : array-like float
        y ECEF coordinate of the target [meters]
    z : array-like float
        z ECEF coordinate of the target [meters]
    lat0 : array-like float
        geodetic latitude of the vehicle
    lon0 : array-like float
        longitude of the vehicle
    h0 : array-like float
        altitude of the vehicle above the ellipsoid [meters]
    yaw : array-like float
        yaw (heading), clockwise from north, positive to the right
    pitch : array-like float
        pitch, positive nose up
    roll : array-like float
        roll, positive right wing down
    ell : Ellipsoid, optional
        reference ellipsoid
    frame : str, optional
        local axes used on the way: "ned", "enu", "sez" or "nwu". The result is the same for all, as yaw,
        pitch and roll are always relative to north, east, down.
    sequence : str, optional
        order of rotations. Only "zyx" is supported: yaw, then pitch, then roll.
    deg : bool, optional
        degrees input/output  (False: radians in/out)

    Results
    -------
    xb : array-like float
        forward [meters]
    yb : array-like float
        right [meters]
    zb : array-like float
        down, relative to the vehicle [meters]
    """

    if frame == "ned":
        n, e, d = ecef2ned(x, y, z, lat0, lon0, h0, ell, deg=deg)
        return ned2body(n, e, d, yaw, pitch, roll, sequence=sequence, deg=deg)
    if frame == "enu":
        e, n, u = ecef2enu(x, y, z, lat0, lon0, h0, ell, deg=deg)
        return enu2body(e, n, u, yaw, pitch, roll, sequence=sequence, deg=deg)
    if frame == "sez":
        s, e, z = ecef2sez(x, y, z, lat0, lon0, h0, ell, deg=deg)
        return sez2body(s, e, z, yaw, pitch, roll, sequence=sequence, deg=deg)
    if frame == "nwu":
        n, w, u = ecef2nwu(x, y, z, lat0, lon0, h0, ell, deg=deg)
        return nwu2body(n, w, u, yaw, pitch, roll, sequence=sequence, deg=deg)

    raise ValueError("frame must be one of 'ned', 'enu', 'sez', or 'nwu'")


def body2ecef(
    xb,
    yb,
    zb,
    lat0,
    lon0,
    h0,
    yaw,
    pitch,
    roll,
    ell: Ellipsoid | None = None,
    frame: str = "ned",
    sequence: str = "zyx",
    deg: bool = True,
):
    """
    Position in the body axes of a vehicle to ECEF coordinates

    Body axes are x forward, y right, z down. Yaw, pitch and roll are always relative to north,
    east, down.

    Parameters
    ----------
    xb : array-like float
        forward [meters]
    yb : array-like float
        right [meters]
    zb : array-like float
        down, relative to the vehicle [meters]
    lat0 : array-like float
        geodetic latitude of the vehicle
    lon0 : array-like float
        longitude of the vehicle
    h0 : array-like float
        altitude of the vehicle above the ellipsoid [meters]
    yaw : array-like float
        yaw (heading), clockwise from north, positive to the right
    pitch : array-like float
        pitch, positive nose up
    roll : array-like float
        roll, positive right wing down
    ell : Ellipsoid, optional
        reference ellipsoid
    frame : str, optional
        local axes used on the way: "ned", "enu", "sez" or "nwu". The result is the same for all, as yaw,
        pitch and roll are always relative to north, east, down.
    sequence : str, optional
        order of rotations. Only "zyx" is supported: yaw, then pitch, then roll.
    deg : bool, optional
        degrees input/output  (False: radians in/out)

    Results
    -------
    x : array-like float
        x ECEF coordinate [meters]
    y : array-like float
        y ECEF coordinate [meters]
    z : array-like float
        z ECEF coordinate [meters]
    """

    if frame == "ned":
        n, e, d = body2ned(xb, yb, zb, yaw, pitch, roll, sequence=sequence, deg=deg)
        return ned2ecef(n, e, d, lat0, lon0, h0, ell, deg=deg)
    if frame == "enu":
        e, n, u = body2enu(xb, yb, zb, yaw, pitch, roll, sequence=sequence, deg=deg)
        return enu2ecef(e, n, u, lat0, lon0, h0, ell, deg=deg)
    if frame == "sez":
        s, e, z = body2sez(xb, yb, zb, yaw, pitch, roll, sequence=sequence, deg=deg)
        return sez2ecef(s, e, z, lat0, lon0, h0, ell, deg=deg)
    if frame == "nwu":
        n, w, u = body2nwu(xb, yb, zb, yaw, pitch, roll, sequence=sequence, deg=deg)
        return nwu2ecef(n, w, u, lat0, lon0, h0, ell, deg=deg)

    raise ValueError("frame must be one of 'ned', 'enu', 'sez', or 'nwu'")


def ecef2bodyv(
    x,
    y,
    z,
    lat0,
    lon0,
    yaw,
    pitch,
    roll,
    frame: str = "ned",
    sequence: str = "zyx",
    deg: bool = True,
):
    """
    Rotate a vector, such as a velocity, from ECEF to body axes

    Body axes are x forward, y right, z down. Yaw, pitch and roll are always relative to north,
    east, down.

    Parameters
    ----------
    x : array-like float
        x ECEF component
    y : array-like float
        y ECEF component
    z : array-like float
        z ECEF component
    lat0 : array-like float
        geodetic latitude of the vehicle
    lon0 : array-like float
        longitude of the vehicle
    yaw : array-like float
        yaw (heading), clockwise from north, positive to the right
    pitch : array-like float
        pitch, positive nose up
    roll : array-like float
        roll, positive right wing down
    frame : str, optional
        local axes used on the way: "ned", "enu", "sez" or "nwu". The result is the same for all, as yaw,
        pitch and roll are always relative to north, east, down.
    sequence : str, optional
        order of rotations. Only "zyx" is supported: yaw, then pitch, then roll.
    deg : bool, optional
        degrees input/output  (False: radians in/out)

    Results
    -------
    xb : array-like float
        forward component
    yb : array-like float
        right component
    zb : array-like float
        down component, relative to the vehicle
    """

    rotation = _ecef2body_rotation(
        lat0, lon0, yaw, pitch, roll, sequence=sequence, frame=frame, deg=deg
    )
    return _matvec3(rotation, (x, y, z))


def body2ecefv(
    xb,
    yb,
    zb,
    lat0,
    lon0,
    yaw,
    pitch,
    roll,
    frame: str = "ned",
    sequence: str = "zyx",
    deg: bool = True,
):
    """
    Rotate a vector, such as a velocity, from body axes to ECEF

    Body axes are x forward, y right, z down. Yaw, pitch and roll are always relative to north,
    east, down.

    Parameters
    ----------
    xb : array-like float
        forward component
    yb : array-like float
        right component
    zb : array-like float
        down component, relative to the vehicle
    lat0 : array-like float
        geodetic latitude of the vehicle
    lon0 : array-like float
        longitude of the vehicle
    yaw : array-like float
        yaw (heading), clockwise from north, positive to the right
    pitch : array-like float
        pitch, positive nose up
    roll : array-like float
        roll, positive right wing down
    frame : str, optional
        local axes used on the way: "ned", "enu", "sez" or "nwu". The result is the same for all, as yaw,
        pitch and roll are always relative to north, east, down.
    sequence : str, optional
        order of rotations. Only "zyx" is supported: yaw, then pitch, then roll.
    deg : bool, optional
        degrees input/output  (False: radians in/out)

    Results
    -------
    x : array-like float
        x ECEF component
    y : array-like float
        y ECEF component
    z : array-like float
        z ECEF component
    """

    rotation = _body2ecef_rotation(
        lat0, lon0, yaw, pitch, roll, sequence=sequence, frame=frame, deg=deg
    )
    return _matvec3(rotation, (xb, yb, zb))


def geodetic2body(
    lat,
    lon,
    h,
    lat0,
    lon0,
    h0,
    yaw,
    pitch,
    roll,
    ell: Ellipsoid | None = None,
    frame: str = "ned",
    sequence: str = "zyx",
    deg: bool = True,
):
    """
    Geodetic coordinates of a target to its position in the body axes of a vehicle

    Body axes are x forward, y right, z down. Yaw, pitch and roll are always relative to north,
    east, down.

    Parameters
    ----------
    lat : array-like float
        geodetic latitude of the target
    lon : array-like float
        longitude of the target
    h : array-like float
        altitude of the target above the ellipsoid [meters]
    lat0 : array-like float
        geodetic latitude of the vehicle
    lon0 : array-like float
        longitude of the vehicle
    h0 : array-like float
        altitude of the vehicle above the ellipsoid [meters]
    yaw : array-like float
        yaw (heading), clockwise from north, positive to the right
    pitch : array-like float
        pitch, positive nose up
    roll : array-like float
        roll, positive right wing down
    ell : Ellipsoid, optional
        reference ellipsoid
    frame : str, optional
        local axes used on the way: "ned", "enu", "sez" or "nwu". The result is the same for all, as yaw,
        pitch and roll are always relative to north, east, down.
    sequence : str, optional
        order of rotations. Only "zyx" is supported: yaw, then pitch, then roll.
    deg : bool, optional
        degrees input/output  (False: radians in/out)

    Results
    -------
    xb : array-like float
        forward [meters]
    yb : array-like float
        right [meters]
    zb : array-like float
        down, relative to the vehicle [meters]
    """

    if frame == "ned":
        n, e, d = geodetic2ned(lat, lon, h, lat0, lon0, h0, ell, deg=deg)
        return ned2body(n, e, d, yaw, pitch, roll, sequence=sequence, deg=deg)
    if frame == "enu":
        e, n, u = geodetic2enu(lat, lon, h, lat0, lon0, h0, ell, deg=deg)
        return enu2body(e, n, u, yaw, pitch, roll, sequence=sequence, deg=deg)
    if frame == "sez":
        s, e, z = geodetic2sez(lat, lon, h, lat0, lon0, h0, ell, deg=deg)
        return sez2body(s, e, z, yaw, pitch, roll, sequence=sequence, deg=deg)
    if frame == "nwu":
        n, w, u = geodetic2nwu(lat, lon, h, lat0, lon0, h0, ell, deg=deg)
        return nwu2body(n, w, u, yaw, pitch, roll, sequence=sequence, deg=deg)

    raise ValueError("frame must be one of 'ned', 'enu', 'sez', or 'nwu'")


def body2geodetic(
    xb,
    yb,
    zb,
    lat0,
    lon0,
    h0,
    yaw,
    pitch,
    roll,
    ell: Ellipsoid | None = None,
    frame: str = "ned",
    sequence: str = "zyx",
    deg: bool = True,
):
    """
    Position in the body axes of a vehicle to geodetic coordinates

    Body axes are x forward, y right, z down. Yaw, pitch and roll are always relative to north,
    east, down.

    Parameters
    ----------
    xb : array-like float
        forward [meters]
    yb : array-like float
        right [meters]
    zb : array-like float
        down, relative to the vehicle [meters]
    lat0 : array-like float
        geodetic latitude of the vehicle
    lon0 : array-like float
        longitude of the vehicle
    h0 : array-like float
        altitude of the vehicle above the ellipsoid [meters]
    yaw : array-like float
        yaw (heading), clockwise from north, positive to the right
    pitch : array-like float
        pitch, positive nose up
    roll : array-like float
        roll, positive right wing down
    ell : Ellipsoid, optional
        reference ellipsoid
    frame : str, optional
        local axes used on the way: "ned", "enu", "sez" or "nwu". The result is the same for all, as yaw,
        pitch and roll are always relative to north, east, down.
    sequence : str, optional
        order of rotations. Only "zyx" is supported: yaw, then pitch, then roll.
    deg : bool, optional
        degrees input/output  (False: radians in/out)

    Results
    -------
    lat : array-like float
        geodetic latitude of the target
    lon : array-like float
        longitude of the target
    alt : array-like float
        altitude of the target above the ellipsoid [meters]
    """

    if frame == "ned":
        n, e, d = body2ned(xb, yb, zb, yaw, pitch, roll, sequence=sequence, deg=deg)
        return ned2geodetic(n, e, d, lat0, lon0, h0, ell, deg=deg)
    if frame == "enu":
        e, n, u = body2enu(xb, yb, zb, yaw, pitch, roll, sequence=sequence, deg=deg)
        return enu2geodetic(e, n, u, lat0, lon0, h0, ell, deg=deg)
    if frame == "sez":
        s, e, z = body2sez(xb, yb, zb, yaw, pitch, roll, sequence=sequence, deg=deg)
        return sez2geodetic(s, e, z, lat0, lon0, h0, ell, deg=deg)
    if frame == "nwu":
        n, w, u = body2nwu(xb, yb, zb, yaw, pitch, roll, sequence=sequence, deg=deg)
        return nwu2geodetic(n, w, u, lat0, lon0, h0, ell, deg=deg)

    raise ValueError("frame must be one of 'ned', 'enu', 'sez', or 'nwu'")


def ecef2bodyaer(
    x,
    y,
    z,
    lat0,
    lon0,
    h0,
    yaw,
    pitch,
    roll,
    ell: Ellipsoid | None = None,
    deg: bool = True,
) -> tuple:
    """
    ECEF coordinates of a target to its direction and range as seen from a vehicle

    Azimuth and elevation are relative to the nose and wings of the vehicle, not to north and the
    horizon.

    Parameters
    ----------
    x : array-like float
        x ECEF coordinate of the target [meters]
    y : array-like float
        y ECEF coordinate of the target [meters]
    z : array-like float
        z ECEF coordinate of the target [meters]
    lat0 : array-like float
        geodetic latitude of the vehicle
    lon0 : array-like float
        geodetic longitude of the vehicle
    h0 : array-like float
        altitude of the vehicle above the ellipsoid [meters]
    yaw : array-like float
        yaw (heading), clockwise from north, positive to the right
    pitch : array-like float
        pitch, positive nose up
    roll : array-like float
        roll, positive right wing down
    ell : Ellipsoid, optional
        reference ellipsoid
    deg : bool, optional
        degrees input/output  (False: radians in/out)

    Returns
    -------
    az : array-like float
        azimuth from the nose, clockwise as seen from above the vehicle: 90 degrees is right
    el : array-like float
        elevation above the plane of the nose and wings. Positive is toward the top of the vehicle.
    srange : array-like float
        slant range [meters]
    """

    xb, yb, zb = ecef2body(x, y, z, lat0, lon0, h0, yaw, pitch, roll, ell, deg=deg)

    return enu2aer(yb, xb, -zb, deg=deg)


def bodyaer2ecef(
    az,
    el,
    srange,
    lat0,
    lon0,
    h0,
    yaw,
    pitch,
    roll,
    ell: Ellipsoid | None = None,
    deg: bool = True,
) -> tuple:
    """
    Direction and range of a target as seen from a vehicle to ECEF coordinates

    Azimuth and elevation are relative to the nose and wings of the vehicle, not to north and the
    horizon.

    Parameters
    ----------
    az : array-like float
        azimuth from the nose, clockwise as seen from above the vehicle: 90 degrees is right
    el : array-like float
        elevation above the plane of the nose and wings. Positive is toward the top of the vehicle.
    srange : array-like float
        slant range [meters]. ValueError is raised if negative.
    lat0 : array-like float
        geodetic latitude of the vehicle
    lon0 : array-like float
        geodetic longitude of the vehicle
    h0 : array-like float
        altitude of the vehicle above the ellipsoid [meters]
    yaw : array-like float
        yaw (heading), clockwise from north, positive to the right
    pitch : array-like float
        pitch, positive nose up
    roll : array-like float
        roll, positive right wing down
    ell : Ellipsoid, optional
        reference ellipsoid
    deg : bool, optional
        degrees input/output  (False: radians in/out)

    Returns
    -------
    x : array-like float
        x ECEF coordinate of the target [meters]
    y : array-like float
        y ECEF coordinate of the target [meters]
    z : array-like float
        z ECEF coordinate of the target [meters]
    """

    az, el, srange = sequence2array(az, el, srange)
    right, forward, up = aer2enu(az, el, srange, deg=deg)

    return body2ecef(forward, right, -up, lat0, lon0, h0, yaw, pitch, roll, ell, deg=deg)


def geodetic2bodyaer(
    lat,
    lon,
    h,
    lat0,
    lon0,
    h0,
    yaw,
    pitch,
    roll,
    ell: Ellipsoid | None = None,
    deg: bool = True,
) -> tuple:
    """
    Geodetic coordinates of a target to its direction and range as seen from a vehicle

    Azimuth and elevation are relative to the nose and wings of the vehicle, not to north and the
    horizon.

    Parameters
    ----------
    lat : array-like float
        geodetic latitude of the target
    lon : array-like float
        geodetic longitude of the target
    h : array-like float
        altitude of the target above the ellipsoid [meters]
    lat0 : array-like float
        geodetic latitude of the vehicle
    lon0 : array-like float
        geodetic longitude of the vehicle
    h0 : array-like float
        altitude of the vehicle above the ellipsoid [meters]
    yaw : array-like float
        yaw (heading), clockwise from north, positive to the right
    pitch : array-like float
        pitch, positive nose up
    roll : array-like float
        roll, positive right wing down
    ell : Ellipsoid, optional
        reference ellipsoid
    deg : bool, optional
        degrees input/output  (False: radians in/out)

    Returns
    -------
    az : array-like float
        azimuth from the nose, clockwise as seen from above the vehicle: 90 degrees is right
    el : array-like float
        elevation above the plane of the nose and wings. Positive is toward the top of the vehicle.
    srange : array-like float
        slant range [meters]
    """

    xb, yb, zb = geodetic2body(lat, lon, h, lat0, lon0, h0, yaw, pitch, roll, ell, deg=deg)

    return enu2aer(yb, xb, -zb, deg=deg)


def bodyaer2geodetic(
    az,
    el,
    srange,
    lat0,
    lon0,
    h0,
    yaw,
    pitch,
    roll,
    ell: Ellipsoid | None = None,
    deg: bool = True,
) -> tuple:
    """
    Direction and range of a target as seen from a vehicle to geodetic coordinates

    Azimuth and elevation are relative to the nose and wings of the vehicle, not to north and the
    horizon.

    Parameters
    ----------
    az : array-like float
        azimuth from the nose, clockwise as seen from above the vehicle: 90 degrees is right
    el : array-like float
        elevation above the plane of the nose and wings. Positive is toward the top of the vehicle.
    srange : array-like float
        slant range [meters]. ValueError is raised if negative.
    lat0 : array-like float
        geodetic latitude of the vehicle
    lon0 : array-like float
        geodetic longitude of the vehicle
    h0 : array-like float
        altitude of the vehicle above the ellipsoid [meters]
    yaw : array-like float
        yaw (heading), clockwise from north, positive to the right
    pitch : array-like float
        pitch, positive nose up
    roll : array-like float
        roll, positive right wing down
    ell : Ellipsoid, optional
        reference ellipsoid
    deg : bool, optional
        degrees input/output  (False: radians in/out)

    Returns
    -------
    lat : array-like float
        geodetic latitude of the target
    lon : array-like float
        geodetic longitude of the target
    h : array-like float
        altitude of the target above the ellipsoid [meters]
    """

    az, el, srange = sequence2array(az, el, srange)
    right, forward, up = aer2enu(az, el, srange, deg=deg)

    return body2geodetic(forward, right, -up, lat0, lon0, h0, yaw, pitch, roll, ell, deg=deg)
