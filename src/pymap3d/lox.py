"""Loxodromes (rhumb lines), and distance along meridians and parallels"""

from __future__ import annotations

try:
    from numpy import broadcast_arrays, where
except ImportError:
    pass

from math import nan, pi, tau

from .mathfun import minimum

from ._typing import FloatLike, NDArray

from . import rcurve, rsphere
from .ellipsoid import Ellipsoid, resolve_ellipsoid
from .latitude import (
    authalic2geodetic,
    geodetic2authalic,
    geodetic2isometric,
    geodetic2rectifying,
    rectifying2geodetic,
)
from .mathfun import atan2, cos, degrees, hypot, inf, radians, sin, tan
from .utils import cart2sph, lists2array, match_shapes, sph2cart, unwrap_scalar

__all__ = [
    "loxodrome_inverse",
    "loxodrome_direct",
    "meridian_arc",
    "meridian_dist",
    "departure",
    "meanm",
]

# north-south distance (meters) for Earth, below which isometric latitude is imprecise
SMALL_ARC = 100.0


def meridian_dist(lat: FloatLike, ell: Ellipsoid | None = None, deg: bool = True):
    """
    Computes the ground distance on an ellipsoid from the equator to the input latitude.

    Parameters
    ----------
    lat : array-like float
        geodetic latitude (degrees)
    ell : Ellipsoid, optional
         reference ellipsoid (default WGS84)
    deg : bool, optional
         degrees input/output  (False: radians in/out)

    Results
    -------
    dist : array-like float
         distance (meters)

    References
    ----------
    * Snyder, J. P. (1987). Map Projections: A Working Manual. U.S. Geological Survey
      Professional Paper 1395, eqs. 3-20 to 3-23. https://doi.org/10.3133/pp1395
    """
    return meridian_arc(0.0, lat, ell, deg)


def meridian_arc(
    lat1: FloatLike,
    lat2: FloatLike,
    ell: Ellipsoid | None = None,
    deg: bool = True,
):
    """
    Computes the ground distance on an ellipsoid between two latitudes.

    Parameters
    ----------
    lat1, lat2 : array-like float
        geodetic latitudes
    ell : Ellipsoid, optional
         reference ellipsoid (default WGS84)
    deg : bool, optional
         degrees input/output  (False: radians in/out)

    Results
    -------
    dist : array-like float
         distance (meters)

    References
    ----------
    * Snyder, J. P. (1987). Map Projections: A Working Manual. U.S. Geological Survey
      Professional Paper 1395, eqs. 3-20 to 3-23. https://doi.org/10.3133/pp1395
    """

    lat1, lat2 = lists2array(lat1, lat2)
    if deg:
        lat1, lat2 = radians(lat1), radians(lat2)

    rlat1 = geodetic2rectifying(lat1, ell, deg=False)
    rlat2 = geodetic2rectifying(lat2, ell, deg=False)

    return rsphere.rectifying(ell) * abs(rlat2 - rlat1)


def _mean_inverse_parallel(lat1, lat2, ell: Ellipsoid | None):
    """
    Mean of 1 / (radius of parallel) between nearby latitudes (radians), by Simpson's rule.

    This is the change of longitude per meter of easting. Near due east or west, the ratio of
    isometric latitude difference to meridian distance gives the same, but loses precision.
    """

    return (
        1 / rcurve.parallel(lat1, ell, False)
        + 4 / rcurve.parallel((lat1 + lat2) / 2, ell, False)
        + 1 / rcurve.parallel(lat2, ell, False)
    ) / 6


def _is_short(arc, lat1, lat2, ell: Ellipsoid | None):
    """
    Where the north-south distance is so short that ``_mean_inverse_parallel()`` is better than the
    difference of isometric latitudes. It isn't near a pole, where the parallels change quickly.
    """

    limit = SMALL_ARC / 6378137 * resolve_ellipsoid(ell).semimajor_axis
    first, second = rcurve.parallel(lat1, ell, False), rcurve.parallel(lat2, ell, False)

    return (arc < limit) & (arc < 0.02 * first) & (arc < 0.02 * second)


def _where(condition, yes, no):
    if getattr(condition, "shape", None) is not None:
        return where(condition, yes, no)

    return yes if condition else no


def _any(condition) -> bool:
    return bool(condition.any() if hasattr(condition, "any") else condition)


def loxodrome_inverse(
    lat1: FloatLike,
    lon1: FloatLike,
    lat2: FloatLike,
    lon2: FloatLike,
    ell: Ellipsoid | None = None,
    deg: bool = True,
) -> tuple:
    """
    computes the arc length and azimuth of the loxodrome
    between two points on the surface of the reference ellipsoid

    like Matlab distance('rh',...) and azimuth('rh',...)

    Parameters
    ----------

    lat1 : array-like float
        geodetic latitude of first point
    lon1 : array-like float
        geodetic longitude of first point
    lat2 : array-like float
        geodetic latitude of second point
    lon2 : array-like float
        geodetic longitude of second point
    ell : Ellipsoid, optional
         reference ellipsoid (default WGS84)
    deg : bool, optional
         degrees input/output  (False: radians in/out)

    Results
    -------

    lox_s : array-like float
        distance along loxodrome (meters)
    az12 : array-like float
        azimuth of loxodrome (degrees/radians)

    References
    ----------
    * Deakin, R. E. (2010). The Loxodrome on an Ellipsoid. Lecture notes, RMIT University.
    * Bowring, B. R. (1985). The geometry of the loxodrome on the ellipsoid. The Canadian
      Surveyor 39(3), 223-230. https://doi.org/10.1139/tcs-1985-0025
    * Snyder, J. P. (1987). Map Projections: A Working Manual. U.S. Geological Survey
      Professional Paper 1395, pp. 15 and 46-47. https://doi.org/10.3133/pp1395
    """

    if deg:
        lat1, lon1, lat2, lon2 = radians(lat1), radians(lon1), radians(lat2), radians(lon2)

    try:
        lat1, lon1, lat2, lon2 = broadcast_arrays(lat1, lon1, lat2, lon2)
    except NameError:
        pass

    # compute changes in isometric latitude and longitude between points
    iso1, iso2 = geodetic2isometric(lat1, ell, False), geodetic2isometric(lat2, ell, False)
    # infinite at the poles
    same = iso1 == iso2
    disolat = _where(same, 0.0, iso2) - _where(same, 0.0, iso1)

    dlon = lon2 - lon1
    # the shorter way around, in [-pi, pi]
    dlon = atan2(sin(dlon), cos(dlon))

    az12 = atan2(dlon, disolat)
    arc = meridian_arc(lat2, lat1, deg=False, ell=ell)

    i = _is_short(arc, lat1, lat2, ell)
    # the distance between two points at the same pole is zero
    cosaz = abs(cos(az12))
    dist = arc / _where(i | (cosaz == 0), 1.0, cosaz)
    if _any(i):
        dist = _where(i, hypot(arc, dlon / _mean_inverse_parallel(lat1, lat2, ell)), dist)

    az12 = az12 % tau

    if deg:
        az12 = degrees(az12)

    return unwrap_scalar(dist, az12)


def loxodrome_direct(
    lat1: FloatLike,
    lon1: FloatLike,
    rng: FloatLike,
    a12: FloatLike,
    ell: Ellipsoid | None = None,
    deg: bool = True,
) -> tuple:
    """
    Given starting lat, lon with arclength and azimuth, compute final lat, lon

    like Matlab reckon('rh', ...)
    except that "rng" in meters instead of "arclen" degrees of arc

    Parameters
    ----------
    lat1 : array-like float
        inital geodetic latitude (degrees)
    lon1 : array-like float
        initial geodetic longitude (degrees)
    rng : array-like float
        ground distance (meters)
    a12 : array-like float
        azimuth (degrees) clockwide from north.
    ell : Ellipsoid, optional
          reference ellipsoid
    deg : bool, optional
         degrees input/output  (False: radians in/out)

    Results
    -------
    lat2 : array-like float
        final geodetic latitude (degrees)
    lon2 : array-like float
        final geodetic longitude (degrees)

    References
    ----------
    * Deakin, R. E. (2010). The Loxodrome on an Ellipsoid. Lecture notes, RMIT University.
    * Bowring, B. R. (1985). The geometry of the loxodrome on the ellipsoid. The Canadian
      Surveyor 39(3), 223-230. https://doi.org/10.1139/tcs-1985-0025
    """

    if deg:
        lat1, lon1, a12 = radians(lat1), radians(lon1), radians(a12)

    (a12,) = lists2array(a12)
    a12 = a12 % tau  # type: ignore[operator]

    try:
        lat1, lon1, rng, a12 = broadcast_arrays(lat1, lon1, rng, a12)
        if (abs(lat1) > pi / 2).any():
            raise ValueError("-90 <= latitude <= 90")
        if (rng < 0).any():
            raise ValueError("ground distance must be >= 0")
    except NameError:
        if abs(lat1) > pi / 2:  # type: ignore[operator]
            raise ValueError("-90 <= latitude <= 90")
        if rng < 0:
            raise ValueError("ground distance must be >= 0")

    #   compute rectifying sphere latitude and radius
    sinaz, cosaz = sin(a12), cos(a12)
    # compute the new rectifying latitude
    reclat = geodetic2rectifying(lat1, ell, deg=False)
    reclat2 = reclat + rng / rsphere.rectifying(ell) * cosaz

    # beyond a pole, latitude decreases again
    beyond = cos(reclat2) < -1e-9
    lat2 = atan2(sin(reclat2), abs(cos(reclat2)))
    lat2 = rectifying2geodetic(lat2, ell, False)  # transform to geodetic latitude

    # the difference from lat1 would include the small error of the rectifying latitude series
    iso2 = geodetic2isometric(lat2, ell, False)
    iso1 = geodetic2isometric(rectifying2geodetic(reclat, ell, False), ell, False)

    north_south = abs(sinaz) < 1e-9
    i = _is_short(abs(rng * cosaz), lat1, lat2, ell)
    at_pole = (abs(iso1) == inf) | (abs(iso2) == inf)
    special = i | at_pole | beyond | north_south

    dlon = _where(special, 0.0, tan(a12)) * (_where(special, 0.0, iso2) - _where(special, 0.0, iso1))
    if _any(i):
        dlon = _where(i, rng * sinaz * _mean_inverse_parallel(lat1, lat2, ell), dlon)
    # other lines go around a pole infinitely many times
    dlon = _where((at_pole | beyond) & ~i, nan, dlon)
    dlon = _where(north_south, pi * beyond, dlon)

    lon2 = lon1 + dlon

    if deg:
        lat2, lon2 = degrees(lat2), degrees(lon2)

    return unwrap_scalar(lat2, lon2)


def departure(
    lon1: FloatLike,
    lon2: FloatLike,
    lat: FloatLike,
    ell: Ellipsoid | None = None,
    deg: bool = True,
):
    """
    Computes the distance along a specific parallel between two meridians.

    like Matlab departure()

    Parameters
    ----------
    lon1, lon2 : array-like float
        geodetic longitudes (degrees)
    lat : array-like float
        geodetic latitude (degrees)
    ell : Ellipsoid, optional
          reference ellipsoid
    deg : bool, optional
         degrees input/output  (False: radians in/out)

    Returns
    -------
    dist: float
        ground distance (meters)

    References
    ----------
    * Snyder, J. P. (1987). Map Projections: A Working Manual. U.S. Geological Survey
      Professional Paper 1395, eq. 4-21. https://doi.org/10.3133/pp1395
    """
    lon1, lon2, lat = lists2array(lon1, lon2, lat)
    if deg:
        lon1, lon2, lat = radians(lon1), radians(lon2), radians(lat)

    # Shortest angular difference along the parallel (≤ 180°)
    dlon = (lon2 - lon1) % (2 * pi)
    dlon = minimum(dlon, 2 * pi - dlon)

    adist = rcurve.parallel(lat, ell, False)  # radius of parallel at lat
    return adist * dlon


def meanm(lat: NDArray, lon: NDArray, ell: Ellipsoid | None = None, deg: bool = True) -> tuple:
    """
    Computes geographic mean for geographic points on an ellipsoid

    like Matlab meanm()

    Parameters
    ----------
    lat : array of float
        geodetic latitude (degrees)
    lon : array of float
        geodetic longitude (degrees)
    ell : Ellipsoid, optional
          reference ellipsoid
    deg : bool, optional
         degrees input/output  (False: radians in/out)

    Returns
    -------
    latbar, lonbar: float
        geographic mean latitude, longitude

    This is the direction of the mean of unit vectors on the sphere of equal area (authalic
    latitude).

    References
    ----------
    * Snyder, J. P. (1987). Map Projections: A Working Manual. U.S. Geological Survey
      Professional Paper 1395, eqs. 3-11 and 3-12. https://doi.org/10.3133/pp1395
    """

    lat, lon = lists2array(lat, lon)
    if deg:
        lat, lon = radians(lat), radians(lon)

    lat = geodetic2authalic(lat, ell, deg=False)

    # every point must be counted in each sum
    lat, lon = match_shapes(lat, lon)

    x, y, z = sph2cart(lon, lat, 1.0)
    lonbar, latbar, _ = cart2sph(x.sum(), y.sum(), z.sum())
    latbar = authalic2geodetic(latbar, ell, deg=False)

    if deg:
        latbar, lonbar = degrees(latbar), degrees(lonbar)
    return latbar, lonbar
