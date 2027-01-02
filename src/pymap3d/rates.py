"""Convert velocity to and from the rates of change of azimuth, elevation and slant range"""

from __future__ import annotations

from math import nan

from ._typing import FloatLike
from .aer import aer2ecef
from .ecef import ecef2enu, ecef2enuv
from .ellipsoid import Ellipsoid
from .enu import aer2enu, enu2aer, enu2ecefv
from .los import _where
from .mathfun import cos, degrees, hypot, radians, sin, tan
from .rcurve import meridian, transverse
from .utils import match_shapes, sequence2array, unwrap_scalar

__all__ = ["enu2aer_state", "aer2enu_state", "ecef2aer_state", "aer2ecef_state"]


def enu2aer_state(
    e: FloatLike,
    n: FloatLike,
    u: FloatLike,
    ve: FloatLike,
    vn: FloatLike,
    vu: FloatLike,
    deg: bool = True,
) -> tuple:
    """
    ENU position and velocity to azimuth, elevation, slant range and their rates of change

    Parameters
    ----------
    e : array-like float
        ENU East coordinate [meters]
    n : array-like float
        ENU North coordinate [meters]
    u : array-like float
        ENU Up coordinate [meters]
    ve : array-like float
        velocity, East component [meters/second]
    vn : array-like float
        velocity, North component [meters/second]
    vu : array-like float
        velocity, Up component [meters/second]
    deg : bool, optional
        degrees output  (False: radians out)

    Returns
    -------
    az : array-like float
        azimuth to target, clockwise from north
    el : array-like float
        elevation to target
    srange : array-like float
        slant range [meters]
    az_rate : array-like float
        rate of azimuth, positive clockwise [degrees/second]
    el_rate : array-like float
        rate of elevation [degrees/second]
    range_rate : array-like float
        rate of slant range, positive if the target moves away [meters/second]

    The velocity is relative to the observer's axes, which rotate with the Earth.

    Within 1 millimeter of straight up or down, the rates of azimuth and elevation are NaN if the
    target moves sideways, since azimuth jumps there. Within 1 millimeter of the observer, all rates
    of a moving target are NaN.

    References
    ----------
    * Vallado, D. A. (2013). Fundamentals of Astrodynamics and Applications, 4th ed. Microcosm
      Press.
    """

    e, n, u, ve, vn, vu = match_shapes(*sequence2array(e, n, u, ve, vn, vu))

    az, el, srange = enu2aer(e, n, u, deg=deg)

    horizontal = hypot(e, n)
    distance = hypot(horizontal, u)

    overhead = horizontal < 1e-3
    here = distance < 1e-3
    sideways = (ve != 0) | (vn != 0)
    moving = sideways | (vu != 0)

    # avoid dividing by zero where the result isn't used
    r = _where(overhead, 1.0, horizontal)
    s = _where(here, 1.0, distance)

    outward = (e * ve + n * vn) / r
    az_rate = (n * (ve / r) - e * (vn / r)) / r
    el_rate = (outward * (-u / s) + vu * (horizontal / s)) / s
    range_rate = (e * ve + n * vn + u * vu) / s

    undefined = (overhead & sideways) | (here & moving)
    at_zenith = _where(undefined, nan, 0.0)
    az_rate = _where(overhead, at_zenith, az_rate)
    el_rate = _where(overhead, at_zenith, el_rate)
    range_rate = _where(here, _where(moving, nan, 0.0), range_rate)

    if deg:
        az_rate = degrees(az_rate)
        el_rate = degrees(el_rate)

    return unwrap_scalar(az, el, srange, az_rate, el_rate, range_rate)


def aer2enu_state(
    az: FloatLike,
    el: FloatLike,
    srange: FloatLike,
    az_rate: FloatLike,
    el_rate: FloatLike,
    range_rate: FloatLike,
    deg: bool = True,
) -> tuple:
    """
    Azimuth, elevation, slant range and their rates of change to ENU position and velocity

    Parameters
    ----------
    az : array-like float
        azimuth to target, clockwise from north
    el : array-like float
        elevation to target
    srange : array-like float
        slant range [meters]. ValueError is raised if negative.
    az_rate : array-like float
        rate of azimuth, positive clockwise [degrees/second]
    el_rate : array-like float
        rate of elevation [degrees/second]
    range_rate : array-like float
        rate of slant range, positive if the target moves away [meters/second]
    deg : bool, optional
        degrees input  (False: radians in)

    Returns
    -------
    e : array-like float
        ENU East coordinate [meters]
    n : array-like float
        ENU North coordinate [meters]
    u : array-like float
        ENU Up coordinate [meters]
    ve : array-like float
        velocity, East component [meters/second]
    vn : array-like float
        velocity, North component [meters/second]
    vu : array-like float
        velocity, Up component [meters/second]

    The velocity is relative to the observer's axes, which rotate with the Earth.

    References
    ----------
    * Vallado, D. A. (2013). Fundamentals of Astrodynamics and Applications, 4th ed. Microcosm
      Press.
    """

    az, el, srange, az_rate, el_rate, range_rate = match_shapes(
        *sequence2array(az, el, srange, az_rate, el_rate, range_rate)
    )

    if deg:
        az, el, az_rate, el_rate = (radians(v) for v in (az, el, az_rate, el_rate))

    e, n, u = aer2enu(az, el, srange, deg=False)

    outward = range_rate * cos(el) - srange * sin(el) * el_rate
    across = srange * cos(el) * az_rate

    ve = outward * sin(az) + across * cos(az)
    vn = outward * cos(az) - across * sin(az)
    vu = range_rate * sin(el) + srange * cos(el) * el_rate

    return unwrap_scalar(e, n, u, ve, vn, vu)


def ecef2aer_state(
    x: FloatLike,
    y: FloatLike,
    z: FloatLike,
    vx: FloatLike,
    vy: FloatLike,
    vz: FloatLike,
    lat0: FloatLike,
    lon0: FloatLike,
    h0: FloatLike,
    ell: Ellipsoid | None = None,
    deg: bool = True,
    *,
    velocity0: tuple | None = None,
) -> tuple:
    """
    ECEF position and velocity to azimuth, elevation, slant range and their rates of change

    For a satellite in ECI or TEME, use ``eci2ecef_state()`` or ``teme2ecef_state()`` first.

    Parameters
    ----------
    x : array-like float
        target x ECEF coordinate [meters]
    y : array-like float
        target y ECEF coordinate [meters]
    z : array-like float
        target z ECEF coordinate [meters]
    vx : array-like float
        target velocity, x ECEF component [meters/second]. It is relative to the rotating Earth.
    vy : array-like float
        target velocity, y ECEF component [meters/second]
    vz : array-like float
        target velocity, z ECEF component [meters/second]
    lat0 : array-like float
        Observer geodetic latitude
    lon0 : array-like float
        Observer geodetic longitude
    h0 : array-like float
        observer altitude above geodetic ellipsoid [meters]
    ell : Ellipsoid, optional
        reference ellipsoid
    deg : bool, optional
        degrees input/output  (False: radians in/out)
    velocity0 : tuple, optional
        x, y and z ECEF components of the observer's velocity [meters/second], if it moves relative to
        the Earth

    Returns
    -------
    az : array-like float
        azimuth to target, clockwise from north
    el : array-like float
        elevation to target
    srange : array-like float
        slant range [meters]
    az_rate : array-like float
        rate of azimuth, positive clockwise [degrees/second]
    el_rate : array-like float
        rate of elevation [degrees/second]
    range_rate : array-like float
        rate of slant range, positive if the target moves away [meters/second]

    Rates are NaN for a target straight up or down, or at the observer, as in ``enu2aer_state()``.

    The rates of azimuth and elevation are relative to north and the horizon at the observer, also if it
    moves. They don't include the turning of a vehicle.

    References
    ----------
    * Vallado, D. A. (2013). Fundamentals of Astrodynamics and Applications, 4th ed. Microcosm
      Press.
    """

    x, y, z, vx, vy, vz, lat0, lon0, h0 = match_shapes(
        *sequence2array(x, y, z, vx, vy, vz, lat0, lon0, h0)
    )

    e, n, u = ecef2enu(x, y, z, lat0, lon0, h0, ell, deg=deg)
    if velocity0 is not None:
        vx, vy, vz = (v - v0 for v, v0 in zip((vx, vy, vz), sequence2array(*velocity0)))
    ve, vn, vu = ecef2enuv(vx, vy, vz, lat0, lon0, deg=deg)
    if velocity0 is not None:
        turn = _turning(e, n, u, velocity0, lat0, lon0, h0, ell, deg)
        ve, vn, vu = (v - t for v, t in zip((ve, vn, vu), turn))

    return enu2aer_state(e, n, u, ve, vn, vu, deg=deg)


def aer2ecef_state(
    az: FloatLike,
    el: FloatLike,
    srange: FloatLike,
    az_rate: FloatLike,
    el_rate: FloatLike,
    range_rate: FloatLike,
    lat0: FloatLike,
    lon0: FloatLike,
    h0: FloatLike,
    ell: Ellipsoid | None = None,
    deg: bool = True,
    *,
    velocity0: tuple | None = None,
) -> tuple:
    """
    Azimuth, elevation, slant range and their rates of change to ECEF position and velocity

    Parameters
    ----------
    az : array-like float
        azimuth to target, clockwise from north
    el : array-like float
        elevation to target
    srange : array-like float
        slant range [meters]. ValueError is raised if negative.
    az_rate : array-like float
        rate of azimuth, positive clockwise [degrees/second]
    el_rate : array-like float
        rate of elevation [degrees/second]
    range_rate : array-like float
        rate of slant range, positive if the target moves away [meters/second]
    lat0 : array-like float
        Observer geodetic latitude
    lon0 : array-like float
        Observer geodetic longitude
    h0 : array-like float
        observer altitude above geodetic ellipsoid [meters]
    ell : Ellipsoid, optional
        reference ellipsoid
    deg : bool, optional
        degrees input  (False: radians in)
    velocity0 : tuple, optional
        x, y and z ECEF components of the observer's velocity [meters/second], if it moves relative to
        the Earth

    Returns
    -------
    x : array-like float
        target x ECEF coordinate [meters]
    y : array-like float
        target y ECEF coordinate [meters]
    z : array-like float
        target z ECEF coordinate [meters]
    vx : array-like float
        target velocity, x ECEF component [meters/second]. It is relative to the rotating Earth.
    vy : array-like float
        target velocity, y ECEF component [meters/second]
    vz : array-like float
        target velocity, z ECEF component [meters/second]

    References
    ----------
    * Vallado, D. A. (2013). Fundamentals of Astrodynamics and Applications, 4th ed. Microcosm
      Press.
    """

    az, el, srange, az_rate, el_rate, range_rate, lat0, lon0, h0 = match_shapes(
        *sequence2array(az, el, srange, az_rate, el_rate, range_rate, lat0, lon0, h0)
    )

    position = aer2ecef(az, el, srange, lat0, lon0, h0, ell, deg=deg)
    _, _, _, ve, vn, vu = aer2enu_state(az, el, srange, az_rate, el_rate, range_rate, deg=deg)

    if velocity0 is not None:
        e, n, u = aer2enu(az, el, srange, deg=deg)
        turn = _turning(e, n, u, velocity0, lat0, lon0, h0, ell, deg)
        ve, vn, vu = (v + t for v, t in zip((ve, vn, vu), turn))
    velocity = enu2ecefv(ve, vn, vu, lat0, lon0, deg=deg)
    if velocity0 is not None:
        velocity = tuple(v + v0 for v, v0 in zip(velocity, sequence2array(*velocity0)))

    return unwrap_scalar(*position, *velocity)


def _turning(e, n, u, velocity0: tuple, lat0, lon0, h0, ell, deg: bool) -> tuple:
    """Velocity of a point that is fixed to the east, north, up axes of a moving observer"""

    vx, vy, vz = sequence2array(*velocity0)
    east, north, _ = ecef2enuv(vx, vy, vz, lat0, lon0, deg=deg)
    if deg:
        lat0 = radians(lat0)
    across = transverse(lat0, ell, deg=False) + h0
    # rotation of the axes [radians/second]
    we, wn = -north / (meridian(lat0, ell, deg=False) + h0), east / across
    wu = wn * tan(lat0)

    return wn * u - wu * n, wu * e - we * u, we * n - wn * e
