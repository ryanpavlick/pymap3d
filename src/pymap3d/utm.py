"""Universal Transverse Mercator (UTM) map coordinates, without a compiled dependency"""

from __future__ import annotations

from math import nan
from typing import Any

from ._typing import FloatLike
from .ellipsoid import Ellipsoid, resolve_ellipsoid
from .los import _where
from .mathfun import asinh, atan, atan2, atanh, cos, degrees, exp, hypot, radians, sin, sqrt, tan
from .utils import doubles, unwrap_scalar

__all__ = ["geodetic2utm", "utm2geodetic", "utm_zone"]

# scale on the central meridian of a zone, and the coordinates of its crossing with the equator
_SCALE = 0.9996
_EAST = 500000.0
_SOUTH = 10000000.0

# Series of Krueger to 6th order in the third flattening n. Row j has the coefficients of n^j, n^(j+1)...
# Karney (2011) eq. 35, from geodetic
_ALPHA = (
    (1 / 2, -2 / 3, 5 / 16, 41 / 180, -127 / 288, 7891 / 37800),
    (13 / 48, -3 / 5, 557 / 1440, 281 / 630, -1983433 / 1935360),
    (61 / 240, -103 / 140, 15061 / 26880, 167603 / 181440),
    (49561 / 161280, -179 / 168, 6601661 / 7257600),
    (34729 / 80640, -3418889 / 1995840),
    (212378941 / 319334400,),
)
# eq. 36, to geodetic
_BETA = (
    (1 / 2, -2 / 3, 37 / 96, -1 / 360, -81 / 512, 96199 / 604800),
    (1 / 48, 1 / 15, -437 / 1440, 46 / 105, -1118711 / 3870720),
    (17 / 480, -37 / 840, -209 / 4480, 5569 / 90720),
    (4397 / 161280, -11 / 504, -830251 / 7257600),
    (4583 / 161280, -108847 / 3991680),
    (20648693 / 638668800,),
)


def utm_zone(lat: FloatLike, lon: FloatLike, deg: bool = True) -> Any:
    """
    Number of the UTM zone that a place is in

    Zones are 6 degrees of longitude wide. Those of south-west Norway and of Svalbard differ.

    Parameters
    ----------
    lat : array-like float
        geodetic latitude
    lon : array-like float
        geodetic longitude
    deg : bool, optional
        degrees input  (False: radians in)

    Returns
    -------
    zone : array-like int
        zone, 1 to 60. Zero if the latitude or longitude is NaN.

    References
    ----------
    * NGA.SIG.0012 (2014). The Universal Grids and the Transverse Mercator and Polar Stereographic
      Map Projections, version 2.0.0. https://earth-info.nga.mil/
    """

    y, x = doubles(lat, lon)
    if not deg:
        y, x = degrees(y), degrees(x)

    known = abs(y) + abs(x) < 1e300
    y, x = _where(known, y, 0.0), (_where(known, x, 0.0) + 180.0) % 360.0 - 180.0
    zone: Any = (x + 180.0) // 6 + 1
    # a tiny negative longitude can be rounded up to 180 degrees
    zone = _where(zone > 60, 1.0, zone)

    norway = (y >= 56) & (y < 64) & (x >= 3) & (x < 12)
    zone = _where(norway, 32.0, zone)
    svalbard = (y >= 72) & (y <= 84) & (x >= 0) & (x < 42)
    wide = 31.0 + 2 * ((x + 3) // 12)
    zone = _where(svalbard, wide, zone)
    zone = _where(known, zone, 0.0)

    return zone.astype(int)[()] if getattr(zone, "shape", ()) else int(zone)


def geodetic2utm(
    lat: FloatLike,
    lon: FloatLike,
    zone: Any = None,
    north: Any = None,
    ell: Ellipsoid | None = None,
    deg: bool = True,
) -> tuple:
    """
    Geodetic to UTM coordinates

    Parameters
    ----------
    lat : array-like float
        geodetic latitude
    lon : array-like float
        geodetic longitude
    zone : array-like int, optional
        zone to use, 1 to 60, such as to have one grid for all points of a path. The default is the
        zone that each point is in.
    north : array-like bool, optional
        use the grid of the northern hemisphere. The default is that of the hemisphere each point is in.
    ell : Ellipsoid, optional
        reference ellipsoid
    deg : bool, optional
        degrees input  (False: radians in)

    Results
    -------
    easting : array-like float
        easting [meters]
    northing : array-like float
        northing [meters]
    zone : array-like int
        zone
    north : array-like bool
        True for the grid of the northern hemisphere. The northing of the southern one is greater by
        10,000,000 meters.

    For ellipsoids of the Earth, the error is less than a micrometer within 30 degrees of longitude of the
    middle of the zone. It grows with flattening: to about a millimeter for Jupiter and centimeters for
    Saturn.
    Coordinates are NaN more than 60 degrees from it.

    UTM is meant for latitudes from 80 degrees south to 84 degrees north. Near the poles, maps use UPS
    instead, which PyMap3D doesn't have.

    North of the grid isn't true north, except in the middle of a zone. They differ by up to about 3 degrees
    within a zone. Distances on the grid differ from those on the ground by -0.04% to +0.1%.

    References
    ----------
    * Karney, C. F. F. (2011). Transverse Mercator with an accuracy of a few nanometers. Journal of
      Geodesy 85, 475-485. https://doi.org/10.1007/s00190-011-0445-3
    """

    if zone is None:
        zone = utm_zone(lat, lon, deg)
    lat, lon, number = doubles(lat, lon, zone)
    _check_zone(number)
    if north is None:
        north = lat >= 0
    else:
        lat, lon, number, north = doubles(lat, lon, number, north)
        north = north != 0
    if not getattr(north, "shape", ()):
        north = bool(north)

    ell = resolve_ellipsoid(ell)
    if deg:
        lat, lon = radians(lat), radians(lon)
    away = lon - radians(6 * number - 183)
    away = atan2(sin(away), cos(away))

    inside = (abs(away) <= radians(60.0)) & (number > 0) & (abs(lat) <= radians(90.0))
    lat, away = _where(inside, lat, 0.0), _where(inside, away, 0.0)

    # on a sphere with the same angles (conformal), turned so that the middle of the zone is its equator
    tau = _conformal(tan(lat), ell.eccentricity)
    xi = atan2(tau, cos(away))
    eta = asinh(sin(away) / hypot(tau, cos(away)))
    y, x = _series(xi, eta, _ALPHA, ell.thirdflattening, 1)

    size = _SCALE * _rectifying_radius(ell)
    easting = _where(inside, _EAST + size * x, nan)
    northing = _where(inside, size * y + _where(north, 0.0, _SOUTH), nan)
    if getattr(number, "shape", ()):
        zone = number.astype(int)
    else:
        zone = int(number)

    return (*unwrap_scalar(easting, northing), zone, north)


def utm2geodetic(
    easting: FloatLike,
    northing: FloatLike,
    zone: Any,
    north: Any = True,
    ell: Ellipsoid | None = None,
    deg: bool = True,
) -> tuple:
    """
    UTM to geodetic coordinates

    Parameters
    ----------
    easting : array-like float
        easting [meters]
    northing : array-like float
        northing [meters]
    zone : array-like int
        zone, 1 to 60
    north : array-like bool, optional
        True for the grid of the northern hemisphere, False for that of the southern one
    ell : Ellipsoid, optional
        reference ellipsoid
    deg : bool, optional
        degrees output  (False: radians out)

    Results
    -------
    lat : array-like float
        geodetic latitude
    lon : array-like float
        geodetic longitude

    Letters after the zone can mean two things. "N" and "S" can be the hemisphere, or a band of latitude,
    where "S" is from 32 to 40 degrees north.

    References
    ----------
    * Karney, C. F. F. (2011). Transverse Mercator with an accuracy of a few nanometers. Journal of
      Geodesy 85, 475-485. https://doi.org/10.1007/s00190-011-0445-3
    """

    if isinstance(north, str) or isinstance(zone, str) or zone is None or north is None:
        raise TypeError("zone is a number, and north is True or False")
    easting, northing, zone, north = doubles(easting, northing, zone, north)
    _check_zone(zone)

    ell = resolve_ellipsoid(ell)
    size = _SCALE * _rectifying_radius(ell)
    x = (easting - _EAST) / size
    y = (northing - _where(north != 0, 0.0, _SOUTH)) / size
    # 60 degrees from the middle of the zone on the equator. The series isn't valid much beyond.
    east: Any = abs(x)
    up: Any = abs(y)
    inside = (east < 1.33) & (up < 1.6) & (zone > 0)
    x, y = _where(inside, x, 0.0), _where(inside, y, 0.0)

    xi, eta = _series(y, x, _BETA, ell.thirdflattening, -1)
    sinh_eta = _sinh(eta)
    tau = _geodetic_tangent(sin(xi) / hypot(sinh_eta, cos(xi)), ell.eccentricity)
    lat = _where(inside, atan(tau), nan)
    lon = atan2(sinh_eta, cos(xi)) + radians(6 * zone - 183)
    lon = _where(inside, lon, nan)
    if deg:
        lat, lon = degrees(lat), degrees(lon)
    turn = 360.0 if deg else radians(360.0)
    lon = _where(lon >= turn / 2, lon - turn, lon)
    lon = _where(lon < -turn / 2, lon + turn, lon)

    return unwrap_scalar(lat, lon)


def _check_zone(zone: Any) -> None:
    wrong: Any = (zone != zone // 1) | (zone < 0) | (zone > 60)
    if wrong.any() if hasattr(wrong, "any") else wrong:
        raise ValueError("zone must be a whole number from 1 to 60")


def _rectifying_radius(ell: Ellipsoid) -> float:
    """2 pi times this is the length of a meridian. Karney (2011) eq. 14"""
    n = ell.thirdflattening
    return ell.semimajor_axis / (1 + n) * (1 + n**2 / 4 + n**4 / 64 + n**6 / 256)


def _series(xi, eta, table: tuple, n: float, direction: int) -> tuple:
    """Karney (2011) eq. 11 and 15"""
    dx = dy = 0.0
    for j, row in enumerate(table, 1):
        factor = sum(c * n ** (j + i) for i, c in enumerate(row))
        grow = exp(2 * j * eta)
        dx = dx + factor * sin(2 * j * xi) * (grow + 1 / grow) / 2
        dy = dy + factor * cos(2 * j * xi) * (grow - 1 / grow) / 2
    return xi + direction * dx, eta + direction * dy


def _sinh(x):
    return (exp(x) - exp(-x)) / 2


def _conformal(tau, e: float):
    """Tangent of geodetic to conformal latitude. Karney (2011) eq. 7-9"""
    size = sqrt(1 + tau**2)
    sigma = _sinh(e * atanh(e * tau / size))
    return tau * sqrt(1 + sigma**2) - sigma * size


def _geodetic_tangent(conformal, e: float):
    """Tangent of conformal to geodetic latitude, by Newton's method. Karney (2011) eq. 19-21"""
    tau = conformal / (1 - e**2)
    for _ in range(6):
        now = _conformal(tau, e)
        slope = (1 + (1 - e**2) * tau**2) / ((1 - e**2) * sqrt(1 + tau**2))
        tau = tau + (conformal - now) / sqrt(1 + now**2) * slope
    return tau
