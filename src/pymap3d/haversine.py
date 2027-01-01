"""
Angle between two directions, or between two points on a sphere
"""

from ._astropy import have_astropy
from ._typing import FloatLike
from .utils import lists2array
from .mathfun import asin, cos, degrees, multiply, radians, sin, sqrt

__all__ = ["anglesep", "anglesep_meeus", "haversine"]


def anglesep_meeus(
    lon0: FloatLike, lat0: FloatLike, lon1: FloatLike, lat1: FloatLike, deg: bool = True
):
    """
    Angular separation from the haversine formula

    Parameters
    ----------

    lon0 : float
        longitude of first point
    lat0 : float
        latitude of first point
    lon1 : float
        longitude of second point
    lat1 : float
        latitude of second point
    deg : bool, optional
          degrees input/output  (False: radians in/out)

    Returns
    -------

    sep_rad : float
        angular separation, in degrees or radians as for the input


    This is accurate all the way to exactly zero. Arrays must be the same size, or one of them a scalar.

    References
    ----------
    * Meeus, J. (1991). Astronomical Algorithms. Willmann-Bell, chapter 16, eq. 16.5.
    * Snyder, J. P. (1987). Map Projections: A Working Manual. U.S. Geological Survey
      Professional Paper 1395, eq. 5-3a. https://doi.org/10.3133/pp1395
    """

    lon0, lat0, lon1, lat1 = lists2array(lon0, lat0, lon1, lat1)
    if deg:
        lon0 = radians(lon0)
        lat0 = radians(lat0)
        lon1 = radians(lon1)
        lat1 = radians(lat1)

    sep_rad = 2 * asin(
        sqrt(haversine(lat0 - lat1) + cos(lat0) * cos(lat1) * haversine(lon0 - lon1))
    )

    return degrees(sep_rad) if deg else sep_rad


def anglesep(
    lon0: FloatLike,
    lat0: FloatLike,
    lon1: FloatLike,
    lat1: FloatLike,
    deg: bool = True,
    force_non_astropy: bool = False,
):
    """
    Angular separation, from Astropy if it is installed

    Parameters
    ----------

    lon0 : float
        longitude of first point
    lat0 : float
        latitude of first point
    lon1 : float
        longitude of second point
    lat1 : float
        latitude of second point
    deg : bool, optional
          degrees input/output  (False: radians in/out)
    force_non_astropy : bool, optional
        if True, force use of Meeus method even if Astropy is available

    Returns
    -------

    sep_rad : float
        angular separation, in degrees or radians as for the input

    Astropy uses Vincenty's formula for a sphere, and otherwise this is ``anglesep_meeus()``. They agree,
    except that rounding errors of the latter grow for nearly opposite directions.
    """

    lon0, lat0, lon1, lat1 = lists2array(lon0, lat0, lon1, lat1)
    if deg:
        lon0 = radians(lon0)
        lat0 = radians(lat0)
        lon1 = radians(lon1)
        lat1 = radians(lat1)

    if not force_non_astropy and have_astropy():
        from astropy.coordinates import angular_separation

        sep_rad = angular_separation(lon0, lat0, lon1, lat1)
    else:
        sep_rad = anglesep_meeus(lon0, lat0, lon1, lat1, deg=False)

    return degrees(sep_rad) if deg else sep_rad


def haversine(theta: FloatLike):
    """
    Compute haversine (half versine) of an angle

    Parameters
    ----------

    theta : array-like float
        angle (radians)

    Results
    -------

    htheta : array-like float
        haversine of `theta`

    References
    ----------
    * Meeus, J. (1991). Astronomical Algorithms. Willmann-Bell, p. 111.
    """
    # Avoid cancellation when cos(theta) rounds to one.
    return sin(multiply(theta, 0.5)) ** 2
