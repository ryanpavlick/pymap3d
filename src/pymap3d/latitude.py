"""geodetic transforms to auxiliary coordinate systems involving latitude"""

from __future__ import annotations

from ._typing import FloatLike

from math import pi

from . import rcurve
from .ellipsoid import Ellipsoid, resolve_ellipsoid
from .utils import sequence2array
from .mathfun import (
    asinh,
    atan,
    atan2,
    atanh,
    cos,
    degrees,
    exp,
    inf,
    radians,
    sign,
    sin,
    sqrt,
    tan,
)

COS_EPS = 1e-9  # tolerance for angles near abs([90, 270])

__all__ = [
    "geodetic2isometric",
    "isometric2geodetic",
    "geodetic2rectifying",
    "rectifying2geodetic",
    "geodetic2conformal",
    "conformal2geodetic",
    "geodetic2parametric",
    "parametric2geodetic",
    "geodetic2geocentric",
    "geocentric2geodetic",
    "geodetic2authalic",
    "authalic2geodetic",
    "geod2geoc",
    "geoc2geod",
]


def geoc2geod(
    geocentric_lat: FloatLike,
    geocentric_distance: FloatLike,
    ell: Ellipsoid | None = None,
    deg: bool = True,
):
    """
    convert geocentric latitude to geodetic latitude, consider mean sea level altitude

    like Matlab geoc2geod()

    Parameters
    ----------
    geocentric_lat : float
        geocentric latitude
    geocentric_distance: float
        distance from planet center, meters (NOT altitude above ground!)
    ell : Ellipsoid, optional
         reference ellipsoid (default WGS84)
    deg : bool, optional
         degrees input/output  (False: radians in/out)

    Returns
    -------
    geodetic_lat : float
         geodetic latitude

    References
    ----------
    * Long, S. A. T. (1975). General-altitude transformations between geocentric and geodetic
      coordinates. Celestial Mechanics 12, 225-230. https://doi.org/10.1007/BF01230214
    """

    geocentric_lat, geocentric_distance = sequence2array(geocentric_lat, geocentric_distance)

    ell = resolve_ellipsoid(ell)

    if deg:
        geocentric_lat = radians(geocentric_lat)

    r = geocentric_distance / ell.semimajor_axis

    geodetic_lat = (
        geocentric_lat
        + (sin(2 * geocentric_lat) / r) * ell.flattening
        + ((1 / r**2 + 1 / (4 * r)) * sin(4 * geocentric_lat)) * ell.flattening**2
    )

    return degrees(geodetic_lat) if deg else geodetic_lat


def geodetic2geocentric(geodetic_lat: FloatLike, alt_m: FloatLike, ell: Ellipsoid | None = None, deg: bool = True):
    """
    convert geodetic latitude to geocentric latitude on spheroid surface

    like Matlab geocentricLatitude() with alt_m = 0
    like Matlab geod2geoc()

    Parameters
    ----------
    geodetic_lat : float
        geodetic latitude
    alt_m: float
        altitude above ellipsoid
    ell : Ellipsoid, optional
         reference ellipsoid (default WGS84)
    deg : bool, optional
         degrees input/output  (False: radians in/out)

    Returns
    -------
    geocentric_lat : float
         geocentric latitude

    References
    ----------
    * Snyder, J. P. (1987). Map Projections: A Working Manual. U.S. Geological Survey
      Professional Paper 1395, eq. 3-28, with altitude added. https://doi.org/10.3133/pp1395
    """

    ell = resolve_ellipsoid(ell)

    if deg:
        geodetic_lat = radians(geodetic_lat)

    r = rcurve.transverse(geodetic_lat, ell, deg=False)
    geocentric_lat = atan((1 - ell.eccentricity**2 * (r / (r + alt_m))) * tan(geodetic_lat))

    return degrees(geocentric_lat) if deg else geocentric_lat


geod2geoc = geodetic2geocentric


def geocentric2geodetic(geocentric_lat: FloatLike, alt_m, ell: Ellipsoid | None = None, deg: bool = True):
    """
    converts from geocentric latitude to geodetic latitude

    like Matlab geodeticLatitudeFromGeocentric() when alt_m = 0
    like Matlab geoc2geod() but with sea level altitude rather than planet center distance

    Parameters
    ----------
    geocentric_lat : float
         geocentric latitude
    alt_m: float
        altitude above ellipsoid
    ell : Ellipsoid, optional
         reference ellipsoid (default WGS84)
    deg : bool, optional
         degrees input/output  (False: radians in/out)

    Returns
    -------
    geodetic_lat : float
         geodetic latitude

    References
    ----------
    * Snyder, J. P. (1987). Map Projections: A Working Manual. U.S. Geological Survey
      Professional Paper 1395, eq. 3-28, with altitude added. https://doi.org/10.3133/pp1395
    """

    ell = resolve_ellipsoid(ell)

    if deg:
        geocentric_lat = radians(geocentric_lat)

    # radius of curvature is for geodetic latitude, which is not known yet. Each iteration reduces
    # the error at least a hundredfold for Earth. None is needed for alt_m = 0.
    geodetic_lat = geocentric_lat
    for _ in range(8):
        r = rcurve.transverse(geodetic_lat, ell, deg=False)
        geodetic_lat = atan(tan(geocentric_lat) / (1 - ell.eccentricity**2 * (r / (r + alt_m))))

    return degrees(geodetic_lat) if deg else geodetic_lat


def geodetic2isometric(geodetic_lat: FloatLike, ell: Ellipsoid | None = None, deg: bool = True):
    """
    computes isometric latitude on an ellipsoid


    like Matlab map.geodesy.IsometricLatitudeConverter.forward()

    Parameters
    ----------
    geodetic_lat : float
         geodetic latitude
    ell : Ellipsoid, optional
         reference ellipsoid (default WGS84)
    deg : bool, optional
         degrees input/output  (False: radians in/out)

    Returns
    -------
    isolat : float
         isometric latitude

    Notes
    -----
    Isometric latitude is an auxiliary latitude proportional to the spacing
    of parallels of latitude on an ellipsoidal mercator projection.

    References
    ----------
    * Snyder, J. P. (1987). Map Projections: A Working Manual. U.S. Geological Survey
      Professional Paper 1395, eq. 3-7. https://doi.org/10.3133/pp1395
    * Deakin, R. E. (2010). The Loxodrome on an Ellipsoid. Lecture notes, RMIT University.
    """

    ell = resolve_ellipsoid(ell)

    if deg:
        geodetic_lat = radians(geodetic_lat)

    e = ell.eccentricity

    isometric_lat = asinh(tan(geodetic_lat)) - e * atanh(e * sin(geodetic_lat))
    # same results
    # a1 = e * sin(geodetic_lat)
    # y = (1 - a1) / (1 + a1)
    # a2 = pi / 4 + geodetic_lat / 2
    # isometric_lat = log(tan(a2) * (y ** (e / 2)))
    # isometric_lat = log(tan(a2)) + e/2 * log((1-e*sin(geodetic_lat)) / (1+e*sin(geodetic_lat)))

    coslat = cos(geodetic_lat)
    i = abs(coslat) <= COS_EPS

    try:
        isometric_lat[i] = sign(geodetic_lat[i]) * inf  # type: ignore[index]
    except TypeError:
        if i:
            isometric_lat = sign(geodetic_lat) * inf

    if deg:
        isometric_lat = degrees(isometric_lat)

    return isometric_lat


def isometric2geodetic(isometric_lat: FloatLike, ell: Ellipsoid | None = None, deg: bool = True):
    """
    converts from isometric latitude to geodetic latitude

    like Matlab map.geodesy.IsometricLatitudeConverter.inverse()

    Parameters
    ----------
    isometric_lat : float
         isometric latitude
    ell : Ellipsoid, optional
         reference ellipsoid (default WGS84)
    deg : bool, optional
         degrees input/output  (False: radians in/out)

    Returns
    -------
    geodetic_lat : float
         geodetic latitude

    References
    ----------
    * Snyder, J. P. (1987). Map Projections: A Working Manual. U.S. Geological Survey
      Professional Paper 1395, eqs. 3-5 and 3-9. https://doi.org/10.3133/pp1395
    """

    if deg:
        isometric_lat = radians(isometric_lat)

    conformal_lat = 2 * atan(exp(isometric_lat)) - (pi / 2)
    geodetic_lat = conformal2geodetic(conformal_lat, ell, deg=False)

    return degrees(geodetic_lat) if deg else geodetic_lat


def conformal2geodetic(conformal_lat: FloatLike, ell: Ellipsoid | None = None, deg: bool = True):
    """
    converts from conformal latitude to geodetic latitude

    like Matlab map.geodesy.ConformalLatitudeConverter.inverse()

    Parameters
    ----------
    conformal_lat : float
        conformal latitude
    ell : Ellipsoid, optional
        reference ellipsoid (default WGS84)
    deg : bool, optional
        degrees input/output  (False: radians in/out)

    Returns
    -------
    geodetic_lat : float
        geodetic latitude

    References
    ----------
    * Snyder, J. P. (1987). Map Projections: A Working Manual. U.S. Geological Survey
      Professional Paper 1395, eq. 3-5. https://doi.org/10.3133/pp1395
    """

    ell = resolve_ellipsoid(ell)

    if deg:
        conformal_lat = radians(conformal_lat)

    e = ell.eccentricity
    f1 = e**2 / 2 + 5 * e**4 / 24 + e**6 / 12 + 13 * e**8 / 360
    f2 = 7 * e**4 / 48 + 29 * e**6 / 240 + 811 * e**8 / 11520
    f3 = 7 * e**6 / 120 + 81 * e**8 / 1120
    f4 = 4279 * e**8 / 161280

    geodetic_lat = (
        conformal_lat
        + f1 * sin(2 * conformal_lat)
        + f2 * sin(4 * conformal_lat)
        + f3 * sin(6 * conformal_lat)
        + f4 * sin(8 * conformal_lat)
    )

    return degrees(geodetic_lat) if deg else geodetic_lat


def geodetic2conformal(geodetic_lat: FloatLike, ell: Ellipsoid | None = None, deg: bool = True):
    """
    converts from geodetic latitude to conformal latitude

    like Matlab map.geodesy.ConformalLatitudeConverter.forward()

    Parameters
    ----------
    geodetic_lat : float
         geodetic latitude
    ell : Ellipsoid, optional
         reference ellipsoid (default WGS84)
    deg : bool, optional
         degrees input/output  (False: radians in/out)

    Returns
    -------
    conformal_lat : float
         conformal latitude

    References
    ----------
    * Snyder, J. P. (1987). Map Projections: A Working Manual. U.S. Geological Survey
      Professional Paper 1395, eq. 3-1. https://doi.org/10.3133/pp1395
    """

    ell = resolve_ellipsoid(ell)

    if deg:
        geodetic_lat = radians(geodetic_lat)

    e = ell.eccentricity
    f1 = 1 - e * sin(geodetic_lat)
    f2 = 1 + e * sin(geodetic_lat)
    f3 = 1 - sin(geodetic_lat)
    f4 = 1 + sin(geodetic_lat)

    # atan2 instead of dividing, which would be by zero at +90
    conformal_lat = 2 * atan2(sqrt(f4 * f1**e), sqrt(f3 * f2**e)) - pi / 2

    return degrees(conformal_lat) if deg else conformal_lat


# %% rectifying
def geodetic2rectifying(
    geodetic_lat: FloatLike, ell: Ellipsoid | None = None, deg: bool = True
):
    """
    converts from geodetic latitude to rectifying latitude

    like Matlab map.geodesy.RectifyingLatitudeConverter.forward()

    Parameters
    ----------
    geodetic_lat : float
         geodetic latitude
    ell : Ellipsoid, optional
         reference ellipsoid (default WGS84)
    deg : bool, optional
         degrees input/output  (False: radians in/out)

    Returns
    -------
    rectifying_lat : float
         rectifying latitude

    References
    ----------
    * Snyder, J. P. (1987). Map Projections: A Working Manual. U.S. Geological Survey
      Professional Paper 1395, eq. 3-23. https://doi.org/10.3133/pp1395
    """

    ell = resolve_ellipsoid(ell)

    if deg:
        geodetic_lat = radians(geodetic_lat)

    n = ell.thirdflattening
    f1 = 3 * n / 2 - 9 * n**3 / 16
    f2 = 15 * n**2 / 16 - 15 * n**4 / 32
    f3 = 35 * n**3 / 48
    f4 = 315 * n**4 / 512

    rectifying_lat = (
        geodetic_lat
        - f1 * sin(2 * geodetic_lat)
        + f2 * sin(4 * geodetic_lat)
        - f3 * sin(6 * geodetic_lat)
        + f4 * sin(8 * geodetic_lat)
    )

    return degrees(rectifying_lat) if deg else rectifying_lat


def rectifying2geodetic(rectifying_lat: FloatLike, ell: Ellipsoid | None = None, deg: bool = True):
    """
    converts from rectifying latitude to geodetic latitude

    like Matlab map.geodesy.RectifyingLatitudeConverter.inverse()

    Parameters
    ----------
    rectifying_lat : float
        latitude
    ell : Ellipsoid, optional
        reference ellipsoid (default WGS84)
    deg : bool, optional
        degrees input/output  (False: radians in/out)

    Returns
    -------
    geodetic_lat : float
        geodetic latitude

    References
    ----------
    * Snyder, J. P. (1987). Map Projections: A Working Manual. U.S. Geological Survey
      Professional Paper 1395, eq. 3-26. https://doi.org/10.3133/pp1395
    """

    ell = resolve_ellipsoid(ell)

    if deg:
        rectifying_lat = radians(rectifying_lat)

    n = ell.thirdflattening
    f1 = 3 * n / 2 - 27 * n**3 / 32
    f2 = 21 * n**2 / 16 - 55 * n**4 / 32
    f3 = 151 * n**3 / 96
    f4 = 1097 * n**4 / 512

    geodetic_lat = (
        rectifying_lat
        + f1 * sin(2 * rectifying_lat)
        + f2 * sin(4 * rectifying_lat)
        + f3 * sin(6 * rectifying_lat)
        + f4 * sin(8 * rectifying_lat)
    )

    return degrees(geodetic_lat) if deg else geodetic_lat


# %% authalic
# Coefficients of sin(2k * latitude): rows are k = 1..6, and columns are the powers k..6 of the
# third flattening
_GEODETIC2AUTHALIC = (
    (-4 / 3, -4 / 45, 88 / 315, 538 / 4725, 20824 / 467775, -44732 / 2837835),
    (34 / 45, 8 / 105, -2482 / 14175, -37192 / 467775, -12467764 / 212837625),
    (-1532 / 2835, -898 / 14175, 54968 / 467775, 100320856 / 1915538625),
    (6007 / 14175, 24496 / 467775, -5884124 / 70945875),
    (-23356 / 66825, -839792 / 19348875),
    (570284222 / 1915538625,),
)

_AUTHALIC2GEODETIC = (
    (4 / 3, 4 / 45, -16 / 35, -2582 / 14175, 60136 / 467775, 28112932 / 212837625),
    (46 / 45, 152 / 945, -11966 / 14175, -21016 / 51975, 251310128 / 638512875),
    (3044 / 2835, 3802 / 14175, -94388 / 66825, -8797648 / 10945935),
    (6059 / 4725, 41072 / 93555, -1472637812 / 638512875),
    (768272 / 467775, 455935736 / 638512875),
    (4210684958 / 1915538625,),
)


def _sine_series(lat, table, ell: Ellipsoid):
    """Convert latitude (radians) with a series in the third flattening"""

    n = ell.flattening / (2 - ell.flattening)

    out = lat
    for k, row in enumerate(table, start=1):
        coefficient = sum(c * n ** (k + i) for i, c in enumerate(row))
        out = out + coefficient * sin(2 * k * lat)

    return out


def geodetic2authalic(geodetic_lat: FloatLike, ell: Ellipsoid | None = None, deg: bool = True):
    """
    converts from geodetic latitude to authalic latitude

    like Matlab map.geodesy.AuthalicLatitudeConverter.forward()

    Parameters
    ----------
    geodetic_lat : float
         geodetic latitude
    ell : Ellipsoid, optional
         reference ellipsoid (default WGS84)
    deg : bool, optional
         degrees input/output  (False: radians in/out)

    Returns
    -------
    authalic_lat : float
         authalic latitude

    References
    ----------
    * Karney, C. F. F. (2024). On auxiliary latitudes. Survey Review 56, 165-180.
      https://doi.org/10.1080/00396265.2023.2217604
    * Snyder, J. P. (1987). Map Projections: A Working Manual. U.S. Geological Survey
      Professional Paper 1395, eqs. 3-11 and 3-12, which define it.
      https://doi.org/10.3133/pp1395
    """

    ell = resolve_ellipsoid(ell)

    if deg:
        geodetic_lat = radians(geodetic_lat)

    authalic_lat = _sine_series(geodetic_lat, _GEODETIC2AUTHALIC, ell)

    return degrees(authalic_lat) if deg else authalic_lat


def authalic2geodetic(authalic_lat: FloatLike, ell: Ellipsoid | None = None, deg: bool = True):
    """
    converts from authalic latitude to geodetic latitude

    like Matlab map.geodesy.AuthalicLatitudeConverter.inverse()

    Parameters
    ----------
    authalic_lat : float
        latitude
    ell : Ellipsoid, optional
        reference ellipsoid (default WGS84)
    deg : bool, optional
        degrees input/output  (False: radians in/out)

    Returns
    -------
    geodetic_lat : float
        geodetic latitude

    References
    ----------
    * Karney, C. F. F. (2024). On auxiliary latitudes. Survey Review 56, 165-180.
      https://doi.org/10.1080/00396265.2023.2217604
    * Snyder, J. P. (1987). Map Projections: A Working Manual. U.S. Geological Survey
      Professional Paper 1395, eqs. 3-11 and 3-12, which define it.
      https://doi.org/10.3133/pp1395
    """

    ell = resolve_ellipsoid(ell)

    if deg:
        authalic_lat = radians(authalic_lat)

    geodetic_lat = _sine_series(authalic_lat, _AUTHALIC2GEODETIC, ell)

    return degrees(geodetic_lat) if deg else geodetic_lat


# %% parametric
def geodetic2parametric(geodetic_lat: FloatLike, ell: Ellipsoid | None = None, deg: bool = True):
    """
    converts from geodetic latitude to parametric latitude

    like Matlab parametriclatitude()

    Parameters
    ----------
    geodetic_lat : float
         geodetic latitude
    ell : Ellipsoid, optional
         reference ellipsoid (default WGS84)
    deg : bool, optional
         degrees input/output  (False: radians in/out)

    Returns
    -------
    parametric_lat : float
         parametric latitude

    References
    ----------
    * Snyder, J. P. (1987). Map Projections: A Working Manual. U.S. Geological Survey
      Professional Paper 1395, eq. 3-31. https://doi.org/10.3133/pp1395
    """

    ell = resolve_ellipsoid(ell)

    if deg:
        geodetic_lat = radians(geodetic_lat)

    parametric_lat = atan(sqrt(1 - (ell.eccentricity) ** 2) * tan(geodetic_lat))

    return degrees(parametric_lat) if deg else parametric_lat


def parametric2geodetic(parametric_lat: FloatLike, ell: Ellipsoid | None = None, deg: bool = True):
    """
    converts from parametric latitude to geodetic latitude

    like Matlab geodeticLatitudeFromParametric()

    Parameters
    ----------
    parametric_lat : float
        latitude
    ell : Ellipsoid, optional
        reference ellipsoid (default WGS84)
    deg : bool, optional
        degrees input/output  (False: radians in/out)

    Returns
    -------
    geodetic_lat : float
        geodetic latitude

    References
    ----------
    * Snyder, J. P. (1987). Map Projections: A Working Manual. U.S. Geological Survey
      Professional Paper 1395, eq. 3-31. https://doi.org/10.3133/pp1395
    """

    ell = resolve_ellipsoid(ell)

    if deg:
        parametric_lat = radians(parametric_lat)

    geodetic_lat = atan(tan(parametric_lat) / sqrt(1 - (ell.eccentricity) ** 2))

    return degrees(geodetic_lat) if deg else geodetic_lat
