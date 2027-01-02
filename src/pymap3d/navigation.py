"""Rotation of the north, east, down axes, for inertial navigation"""

from __future__ import annotations

from ._typing import FloatLike
from .ellipsoid import Ellipsoid
from .mathfun import cos, degrees, radians, sin, tan
from .rcurve import meridian, transverse
from .utils import doubles, unwrap_scalar

__all__ = ["earth_rate", "transport_rate"]

# rotation of the Earth [radians/second]
_ROTATION = 7.292115e-5


def earth_rate(lat: FloatLike, deg: bool = True) -> tuple:
    """
    Rotation of the Earth relative to the stars, in north, east, down axes

    Gyroscopes measure this in addition to the rotation of a vehicle relative to the Earth.

    Parameters
    ----------
    lat : array-like float
        geodetic latitude
    deg : bool, optional
        degrees and degrees/second  (False: radians and radians/second)

    Results
    -------
    north : array-like float
        rotation rate about the north axis [degrees/second]
    east : array-like float
        rotation rate about the east axis, which is zero
    down : array-like float
        rotation rate about the down axis [degrees/second]

    References
    ----------
    * Groves, P. D. (2013). Principles of GNSS, Inertial, and Multisensor Integrated Navigation
      Systems, 2nd ed., section 2.4. Artech House.
    """

    (lat,) = doubles(lat)
    if deg:
        lat = radians(lat)
    size = degrees(_ROTATION) if deg else _ROTATION

    return unwrap_scalar(size * cos(lat), 0.0 * lat, -size * sin(lat))


def transport_rate(
    lat: FloatLike,
    alt: FloatLike,
    vn: FloatLike,
    ve: FloatLike,
    ell: Ellipsoid | None = None,
    deg: bool = True,
) -> tuple:
    """
    Rotation of the north, east, down axes of a vehicle relative to the Earth, as it moves over the
    curved Earth

    Parameters
    ----------
    lat : array-like float
        geodetic latitude
    alt : array-like float
        altitude above the ellipsoid [meters]
    vn : array-like float
        velocity to the north, relative to the Earth [meters/second]
    ve : array-like float
        velocity to the east, relative to the Earth [meters/second]
    ell : Ellipsoid, optional
        reference ellipsoid
    deg : bool, optional
        degrees and degrees/second  (False: radians and radians/second)

    Results
    -------
    north : array-like float
        rotation rate about the north axis [degrees/second]
    east : array-like float
        rotation rate about the east axis [degrees/second]
    down : array-like float
        rotation rate about the down axis [degrees/second]

    The rate about the down axis grows without limit towards the poles, where north turns quickly. Use
    other axes near them, such as ECEF.

    References
    ----------
    * Groves, P. D. (2013). Principles of GNSS, Inertial, and Multisensor Integrated Navigation
      Systems, 2nd ed., section 5.4. Artech House.
    """

    lat, alt, vn, ve = doubles(lat, alt, vn, ve)
    if deg:
        lat = radians(lat)

    north = ve / (transverse(lat, ell, deg=False) + alt)
    east = -vn / (meridian(lat, ell, deg=False) + alt)
    down = -north * tan(lat)

    return unwrap_scalar(*(degrees(v) if deg else v for v in (north, east, down)))
