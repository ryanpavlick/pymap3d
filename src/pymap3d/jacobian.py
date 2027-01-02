"""
Partial derivatives (Jacobian matrices) of coordinate conversions

They tell how much each result changes for a small change of each input: for least squares and Kalman
filters, and to convert uncertainty with ``rotate_covariance(cov, matrix)``.
"""

from __future__ import annotations

from math import nan, pi

from ._typing import FloatLike
from .ecef import ecef2enu, ecef2geodetic
from .ellipsoid import Ellipsoid
from .enu import ecef2enu_matrix, enu2ecef_matrix
from .los import _where
from .mathfun import cos, hypot, radians, sin
from .rcurve import meridian, transverse
from .utils import match_shapes, sequence2array

__all__ = [
    "geodetic2ecef_jacobian",
    "ecef2geodetic_jacobian",
    "aer2enu_jacobian",
    "enu2aer_jacobian",
    "aer2ecef_jacobian",
    "ecef2aer_jacobian",
]

_DEGREE = pi / 180


def geodetic2ecef_jacobian(
    lat: FloatLike,
    lon: FloatLike,
    alt: FloatLike,
    ell: Ellipsoid | None = None,
    deg: bool = True,
) -> tuple:
    """
    Partial derivatives of x, y, z ECEF with respect to latitude, longitude and altitude

    Parameters
    ----------
    lat : array-like float
        geodetic latitude
    lon : array-like float
        geodetic longitude
    alt : array-like float
        altitude above the ellipsoid [meters]
    ell : Ellipsoid, optional
        reference ellipsoid
    deg : bool, optional
        angles are in degrees, also in the derivatives  (False: radians)

    Returns
    -------
    matrix : tuple
        3x3 matrix, as a tuple of rows. Rows are x, y and z, columns are
        latitude, longitude and altitude.

    References
    ----------
    * JCGM 102 (2011). Evaluation of measurement data: Supplement 2 to the Guide to the
      expression of uncertainty in measurement. https://doi.org/10.59161/JCGM102-2011
    """

    lat, lon, alt = match_shapes(*sequence2array(lat, lon, alt))
    north, east = _scales(lat, alt, ell, deg)

    # rows of this are x, y, z, and columns are east, north, up
    return tuple((n * north, e * east, u) for e, n, u in enu2ecef_matrix(lat, lon, deg=deg))


def ecef2geodetic_jacobian(
    x: FloatLike,
    y: FloatLike,
    z: FloatLike,
    ell: Ellipsoid | None = None,
    deg: bool = True,
) -> tuple:
    """
    Partial derivatives of latitude, longitude and altitude with respect to x, y, z ECEF

    Parameters
    ----------
    x : array-like float
        x ECEF coordinate [meters]
    y : array-like float
        y ECEF coordinate [meters]
    z : array-like float
        z ECEF coordinate [meters]
    ell : Ellipsoid, optional
        reference ellipsoid
    deg : bool, optional
        angles are in degrees, also in the derivatives  (False: radians)

    Returns
    -------
    matrix : tuple
        3x3 matrix, as a tuple of rows. Rows are latitude, longitude and altitude, columns are
        x, y and z.

    Derivatives of longitude are NaN at the poles.

    References
    ----------
    * JCGM 102 (2011). Evaluation of measurement data: Supplement 2 to the Guide to the
      expression of uncertainty in measurement. https://doi.org/10.59161/JCGM102-2011
    """

    x, y, z = match_shapes(*sequence2array(x, y, z))
    lat, lon, alt = ecef2geodetic(x, y, z, ell, deg=deg)
    north, east = _scales(lat, alt, ell, deg)
    # a pole, as far as rounding can tell
    pole = east < 1e-9 * north
    east = _where(pole, nan, east)

    to_east, to_north, to_up = ecef2enu_matrix(lat, lon, deg=deg)

    return (
        tuple(v / north for v in to_north),
        tuple(v / east for v in to_east),
        to_up,
    )


def aer2enu_jacobian(
    az: FloatLike,
    el: FloatLike,
    srange: FloatLike,
    deg: bool = True,
) -> tuple:
    """
    Partial derivatives of east, north, up with respect to azimuth, elevation and slant range

    Parameters
    ----------
    az : array-like float
        azimuth, clockwise from north
    el : array-like float
        elevation angle
    srange : array-like float
        slant range [meters]
    deg : bool, optional
        angles are in degrees, also in the derivatives  (False: radians)

    Returns
    -------
    matrix : tuple
        3x3 matrix, as a tuple of rows. Rows are east, north and up, columns are
        azimuth, elevation and slant range.

    References
    ----------
    * JCGM 102 (2011). Evaluation of measurement data: Supplement 2 to the Guide to the
      expression of uncertainty in measurement. https://doi.org/10.59161/JCGM102-2011
    """

    az, el, srange = match_shapes(*sequence2array(az, el, srange))
    unit = _DEGREE if deg else 1.0
    if deg:
        az, el = radians(az), radians(el)
    across = srange * cos(el)
    up = srange * sin(el)

    return (
        (across * cos(az) * unit, -up * sin(az) * unit, cos(el) * sin(az)),
        (-across * sin(az) * unit, -up * cos(az) * unit, cos(el) * cos(az)),
        (0.0 * az, across * unit, sin(el)),
    )


def enu2aer_jacobian(
    e: FloatLike,
    n: FloatLike,
    u: FloatLike,
    deg: bool = True,
) -> tuple:
    """
    Partial derivatives of azimuth, elevation and slant range with respect to east, north, up

    Parameters
    ----------
    e : array-like float
        ENU East coordinate [meters]
    n : array-like float
        ENU North coordinate [meters]
    u : array-like float
        ENU Up coordinate [meters]
    deg : bool, optional
        angles are in degrees, also in the derivatives  (False: radians)

    Returns
    -------
    matrix : tuple
        3x3 matrix, as a tuple of rows. Rows are azimuth, elevation and slant range, columns are
        east, north and up.

    Derivatives of azimuth and elevation are NaN straight up or down, and all are NaN at the observer.

    References
    ----------
    * JCGM 102 (2011). Evaluation of measurement data: Supplement 2 to the Guide to the
      expression of uncertainty in measurement. https://doi.org/10.59161/JCGM102-2011
    """

    e, n, u = match_shapes(*sequence2array(e, n, u))
    unit = _DEGREE if deg else 1.0

    srange = hypot(hypot(e, n), u)
    srange = _where(srange == 0, nan, srange)
    across = hypot(e, n)
    # straight up or down, as far as rounding can tell
    across = _where(across > 1e-12 * srange, across, nan)
    turn, tilt = across**2 * unit, across * srange**2 * unit

    return (
        (n / turn, -e / turn, 0.0 * turn),
        (-e * u / tilt, -n * u / tilt, across / (srange**2 * unit)),
        (e / srange, n / srange, u / srange),
    )


def aer2ecef_jacobian(
    az: FloatLike,
    el: FloatLike,
    srange: FloatLike,
    lat0: FloatLike,
    lon0: FloatLike,
    deg: bool = True,
) -> tuple:
    """
    Partial derivatives of x, y, z ECEF with respect to azimuth, elevation and slant range

    Parameters
    ----------
    az : array-like float
        azimuth, clockwise from north
    el : array-like float
        elevation angle
    srange : array-like float
        slant range [meters]
    lat0 : array-like float
        geodetic latitude of the observer
    lon0 : array-like float
        geodetic longitude of the observer
    deg : bool, optional
        angles are in degrees, also in the derivatives  (False: radians)

    Returns
    -------
    matrix : tuple
        3x3 matrix, as a tuple of rows. Rows are x, y and z, columns are
        azimuth, elevation and slant range.

    The observer is known exactly. Their altitude makes no difference.

    References
    ----------
    * JCGM 102 (2011). Evaluation of measurement data: Supplement 2 to the Guide to the
      expression of uncertainty in measurement. https://doi.org/10.59161/JCGM102-2011
    """

    lat0, lon0 = sequence2array(lat0, lon0)

    return _product(
        enu2ecef_matrix(lat0, lon0, deg=deg),
        aer2enu_jacobian(az, el, srange, deg=deg),
    )


def ecef2aer_jacobian(
    x: FloatLike,
    y: FloatLike,
    z: FloatLike,
    lat0: FloatLike,
    lon0: FloatLike,
    h0: FloatLike,
    ell: Ellipsoid | None = None,
    deg: bool = True,
) -> tuple:
    """
    Partial derivatives of azimuth, elevation and slant range with respect to x, y, z ECEF

    Parameters
    ----------
    x : array-like float
        x ECEF coordinate [meters]
    y : array-like float
        y ECEF coordinate [meters]
    z : array-like float
        z ECEF coordinate [meters]
    lat0 : array-like float
        geodetic latitude of the observer
    lon0 : array-like float
        geodetic longitude of the observer
    h0 : array-like float
        altitude of the observer above the ellipsoid [meters]
    ell : Ellipsoid, optional
        reference ellipsoid
    deg : bool, optional
        angles are in degrees, also in the derivatives  (False: radians)

    Returns
    -------
    matrix : tuple
        3x3 matrix, as a tuple of rows. Rows are azimuth, elevation and slant range, columns are
        x, y and z.

    The observer is known exactly. NaN as in ``enu2aer_jacobian()``.

    References
    ----------
    * JCGM 102 (2011). Evaluation of measurement data: Supplement 2 to the Guide to the
      expression of uncertainty in measurement. https://doi.org/10.59161/JCGM102-2011
    """

    lat0, lon0, h0 = sequence2array(lat0, lon0, h0)
    e, n, u = ecef2enu(x, y, z, lat0, lon0, h0, ell, deg=deg)

    return _product(enu2aer_jacobian(e, n, u, deg=deg), ecef2enu_matrix(lat0, lon0, deg=deg))


def _scales(lat, alt, ell: Ellipsoid | None, deg: bool) -> tuple:
    """Distance north for a change of latitude, and east for a change of longitude"""

    unit = _DEGREE if deg else 1.0
    if deg:
        lat = radians(lat)

    return (
        (meridian(lat, ell, deg=False) + alt) * unit,
        (transverse(lat, ell, deg=False) + alt) * cos(lat) * unit,
    )


def _product(a: tuple, b: tuple) -> tuple:
    """Matrix product"""

    return tuple(tuple(sum(row[k] * b[k][j] for k in range(3)) for j in range(3)) for row in a)
