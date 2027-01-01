"""
Orbit axes from position and velocity

LVLH (local vertical, local horizontal) has an axis that is down. VNB (velocity, normal, binormal) has
an axis along the velocity.
"""

from __future__ import annotations

from ._typing import FloatLike
from .ecef import ecef2geodetic
from .ellipsoid import Ellipsoid, resolve_ellipsoid
from .frames import _transpose3
from .mathfun import cos, sin, sqrt
from .utils import match_shapes, sequence2array

__all__ = ["ecef2lvlh_matrix", "lvlh2ecef_matrix", "ecef2vnb_matrix", "vnb2ecef_matrix"]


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

    right = _unit(_cross(down, velocity))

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
    Rotation matrix that maps vectors in orbit axes (forward, right, down) into ECEF

    The inverse of ``ecef2lvlh_matrix()``, which has more details.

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
        "geodetic" or "geocentric", as in ``ecef2lvlh_matrix()``
    rotation_rate : float, optional
        rotation rate of the planet [radians/second], to use the inertial velocity
    ell : Ellipsoid, optional
        reference ellipsoid, for geodetic nadir

    Results
    -------
    matrix : tuple
        3x3 rotation matrix. Its elements are arrays if the inputs are.
    """

    return _transpose3(ecef2lvlh_matrix(x, y, z, vx, vy, vz, nadir, rotation_rate, ell))


def ecef2vnb_matrix(
    x: FloatLike,
    y: FloatLike,
    z: FloatLike,
    vx: FloatLike,
    vy: FloatLike,
    vz: FloatLike,
    rotation_rate: float = 0.0,
) -> tuple:
    """
    Rotation matrix that maps ECEF vectors into orbit axes aligned with the velocity

    The axes are x along the velocity (V), y normal to the orbit plane (N), along position x velocity,
    and z binormal (B), V x N, which is away from the Earth. These are used for maneuvers. B is radial
    only where the velocity is horizontal, such as in a circular orbit. For an axis that is down, use
    ``ecef2lvlh_matrix()``.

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
    rotation_rate : float, optional
        ECEF velocity, as from ``teme2ecef_state()``, is relative to the rotating Earth. The axes are
        usually of the inertial velocity: for this, give the rotation rate of the planet
        [radians/second], 7.292115e-5 for Earth.

    Results
    -------
    matrix : tuple
        3x3 rotation matrix. Its elements are arrays if the inputs are.

    An inertial position and velocity can be used instead of ECEF, without ``rotation_rate``. The
    matrix is then from these inertial axes.
    """

    x, y, z, vx, vy, vz = (1.0 * v for v in match_shapes(*sequence2array(x, y, z, vx, vy, vz)))

    velocity = _unit((vx - rotation_rate * y, vy + rotation_rate * x, vz))
    normal = _unit(_cross((x, y, z), velocity))

    return (velocity, normal, _cross(velocity, normal))


def vnb2ecef_matrix(
    x: FloatLike,
    y: FloatLike,
    z: FloatLike,
    vx: FloatLike,
    vy: FloatLike,
    vz: FloatLike,
    rotation_rate: float = 0.0,
) -> tuple:
    """
    Rotation matrix that maps vectors in velocity-aligned orbit axes (V, N, B) into ECEF

    The inverse of ``ecef2vnb_matrix()``, which has more details.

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
    rotation_rate : float, optional
        rotation rate of the planet [radians/second], to use the inertial velocity

    Results
    -------
    matrix : tuple
        3x3 rotation matrix. Its elements are arrays if the inputs are.
    """

    return _transpose3(ecef2vnb_matrix(x, y, z, vx, vy, vz, rotation_rate))


def _unit(a) -> tuple:
    length = sqrt(a[0] ** 2 + a[1] ** 2 + a[2] ** 2)
    return (a[0] / length, a[1] / length, a[2] / length)


def _cross(a, b) -> tuple:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )
