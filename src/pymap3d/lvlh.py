"""Orbit axes (LVLH: local vertical, local horizontal) from position and velocity"""

from __future__ import annotations

from ._typing import FloatLike
from .ecef import ecef2geodetic
from .ellipsoid import Ellipsoid, resolve_ellipsoid
from .frames import _transpose3
from .mathfun import cos, sin, sqrt
from .utils import match_shapes, sequence2array

__all__ = ["ecef2lvlh_matrix", "lvlh2ecef_matrix"]


def ecef2lvlh_matrix(
    x: FloatLike,
    y: FloatLike,
    z: FloatLike,
    vx: FloatLike,
    vy: FloatLike,
    vz: FloatLike,
    nadir: str = "geodetic",
    rotation_rate: float = 0.0,
    ell: Ellipsoid | None = None,
) -> tuple:
    """
    Rotation matrix that maps ECEF vectors into orbit axes

    The axes are x forward along the track, y right of the track, z down (nadir). Yaw, pitch and roll
    from these axes are as from NED, so ``ned2body_matrix()`` maps orbit axes to body axes.

    Parameters
    ----------
    x : array-like float
        satellite x ECEF coordinate [meters]
    y : array-like float
        satellite y ECEF coordinate [meters]
    z : array-like float
        satellite z ECEF coordinate [meters]
    vx : array-like float
        satellite velocity, x ECEF component [meters/second]
    vy : array-like float
        satellite velocity, y ECEF component [meters/second]
    vz : array-like float
        satellite velocity, z ECEF component [meters/second]
    nadir : str, optional
        "geodetic": down is perpendicular to the ellipsoid.
        "geocentric": down is toward the center of the Earth. These differ by up to 0.2 degrees.
    rotation_rate : float, optional
        ECEF velocity, as from ``teme2ecef_state()``, is relative to the rotating Earth, so forward is
        along the ground track. For forward along the inertial velocity, give the rotation rate of the
        planet [radians/second], 7.292115e-5 for Earth. These differ by up to about 4 degrees in low
        Earth orbit.
    ell : Ellipsoid, optional
        reference ellipsoid, for geodetic nadir

    Results
    -------
    matrix : tuple
        3x3 rotation matrix. Its elements are arrays if the inputs are.

    With ``nadir="geocentric"``, an inertial position and velocity can be used instead of ECEF. The
    matrix is then from these inertial axes.
    """

    if nadir not in ("geodetic", "geocentric"):
        raise ValueError("nadir must be 'geodetic' or 'geocentric'")

    x, y, z, vx, vy, vz = (1.0 * v for v in match_shapes(*sequence2array(x, y, z, vx, vy, vz)))

    if nadir == "geodetic":
        lat, lon, _ = ecef2geodetic(x, y, z, ell=resolve_ellipsoid(ell), deg=False)
        down = (-cos(lat) * cos(lon), -cos(lat) * sin(lon), -sin(lat))
    else:
        r = sqrt(x**2 + y**2 + z**2)
        down = (-x / r, -y / r, -z / r)

    velocity = (vx - rotation_rate * y, vy + rotation_rate * x, vz)

    right = _cross(down, velocity)
    length = sqrt(right[0] ** 2 + right[1] ** 2 + right[2] ** 2)
    right = (right[0] / length, right[1] / length, right[2] / length)

    return (_cross(right, down), right, down)


def lvlh2ecef_matrix(
    x: FloatLike,
    y: FloatLike,
    z: FloatLike,
    vx: FloatLike,
    vy: FloatLike,
    vz: FloatLike,
    nadir: str = "geodetic",
    rotation_rate: float = 0.0,
    ell: Ellipsoid | None = None,
) -> tuple:
    """
    Rotation matrix that maps vectors in orbit axes into ECEF. See ``ecef2lvlh_matrix()``.
    """

    return _transpose3(ecef2lvlh_matrix(x, y, z, vx, vy, vz, nadir, rotation_rate, ell))


def _cross(a, b) -> tuple:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )
