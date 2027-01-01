"""Points along a path from a heading, and around a circle or ellipse. These use Karney's geodesics."""

from __future__ import annotations

from math import tau

from ._typing import FloatLike
from .ellipsoid import Ellipsoid
from .karney import geodesic_direct, geodesic_inverse
from .mathfun import atan2, cos, degrees, hypot, linspace, sin
from .utils import match_shapes, sequence2array

try:
    from numpy import stack
except ImportError:
    pass

__all__ = ["track1", "scircle1", "scircle2", "ellipse1"]


def track1(
    lat1: FloatLike,
    lon1: FloatLike,
    azim: FloatLike,
    rng: FloatLike,
    ell: Ellipsoid | None = None,
    npts: int = 100,
    deg: bool = True,
) -> tuple:
    """
    Points along the geodesic (shortest path) that starts at a point with a heading

    like Matlab track1(), except that the distance is always in meters. For a path of constant
    heading, use ``loxodrome_direct()`` with an array of distances.

    Parameters
    ----------
    lat1 : array-like float
        geodetic latitude of the start
    lon1 : array-like float
        geodetic longitude of the start
    azim : array-like float
        azimuth at the start, clockwise from north
    rng : array-like float
        ground distance from the start to the end [meters]
    ell : Ellipsoid, optional
        reference ellipsoid
    npts : int, optional
        number of evenly spaced points, including the start and end
    deg : bool, optional
        degrees input/output  (False: radians in/out)

    Results
    -------
    lat : array of float, or list if NumPy isn't available
        geodetic latitudes of the points
    lon : array of float, or list if NumPy isn't available
        geodetic longitudes of the points

    Arrays of starts give one track each. The first dimension of the results is along the track.

    References
    ----------
    * Karney, C. F. F. (2013). Algorithms for geodesics. Journal of Geodesy 87, 43-55.
      https://doi.org/10.1007/s00190-012-0578-z
    """

    lat1, lon1, azim, rng = match_shapes(*sequence2array(lat1, lon1, azim, rng))

    return _points([(lat1, lon1, azim, f * rng) for f in _fractions(npts)], ell, deg)


def scircle1(
    lat0: FloatLike,
    lon0: FloatLike,
    rng: FloatLike,
    ell: Ellipsoid | None = None,
    npts: int = 100,
    deg: bool = True,
) -> tuple:
    """
    Points around a small circle: all at the same ground distance from a center

    like Matlab scircle1(), except that the radius is always in meters

    Parameters
    ----------
    lat0 : array-like float
        geodetic latitude of the center
    lon0 : array-like float
        geodetic longitude of the center
    rng : array-like float
        radius: ground distance from the center [meters]
    ell : Ellipsoid, optional
        reference ellipsoid
    npts : int, optional
        number of points, clockwise from north. The last is the same as the first.
    deg : bool, optional
        degrees input/output  (False: radians in/out)

    Results
    -------
    lat : array of float, or list if NumPy isn't available
        geodetic latitudes of the points
    lon : array of float, or list if NumPy isn't available
        geodetic longitudes of the points

    Arrays of centers give one circle each. The first dimension of the results is around the circle.

    References
    ----------
    * Karney, C. F. F. (2013). Algorithms for geodesics. Journal of Geodesy 87, 43-55.
      https://doi.org/10.1007/s00190-012-0578-z
    """

    lat0, lon0, rng = match_shapes(*sequence2array(lat0, lon0, rng))

    # the last azimuth is zero instead of a full turn, so that the circle is exactly closed
    turn = 360.0 if deg else tau
    azimuths = [f * turn for f in _fractions(npts)[:-1]] + [0.0]

    return _points([(lat0, lon0, azim, rng) for azim in azimuths], ell, deg)


def scircle2(
    lat0: FloatLike,
    lon0: FloatLike,
    lat1: FloatLike,
    lon1: FloatLike,
    ell: Ellipsoid | None = None,
    npts: int = 100,
    deg: bool = True,
) -> tuple:
    """
    Points around the small circle that has a center, and goes through another point

    like Matlab scircle2()

    Parameters
    ----------
    lat0 : array-like float
        geodetic latitude of the center
    lon0 : array-like float
        geodetic longitude of the center
    lat1 : array-like float
        geodetic latitude of a point on the circle
    lon1 : array-like float
        geodetic longitude of a point on the circle
    ell : Ellipsoid, optional
        reference ellipsoid
    npts : int, optional
        number of points, clockwise from north. The last is the same as the first.
    deg : bool, optional
        degrees input/output  (False: radians in/out)

    Results
    -------
    lat : array of float, or list if NumPy isn't available
        geodetic latitudes of the points
    lon : array of float, or list if NumPy isn't available
        geodetic longitudes of the points

    Arrays give one circle each. The first dimension of the results is around the circle. The given
    point is on the circle, but usually between two of the results.

    References
    ----------
    * Karney, C. F. F. (2013). Algorithms for geodesics. Journal of Geodesy 87, 43-55.
      https://doi.org/10.1007/s00190-012-0578-z
    """

    radius, _, _ = geodesic_inverse(lat0, lon0, lat1, lon1, ell=ell, deg=deg)

    return scircle1(lat0, lon0, radius, ell, npts, deg)


def ellipse1(
    lat0: FloatLike,
    lon0: FloatLike,
    semimajor: FloatLike,
    semiminor: FloatLike,
    azim: FloatLike = 0.0,
    ell: Ellipsoid | None = None,
    npts: int = 100,
    deg: bool = True,
) -> tuple:
    """
    Points around an ellipse on the ground, such as the uncertainty of a position

    like Matlab ellipse1(), except that the size is given by both semi-axes, in meters, instead of
    semi-major axis and eccentricity

    Parameters
    ----------
    lat0 : array-like float
        geodetic latitude of the center
    lon0 : array-like float
        geodetic longitude of the center
    semimajor : array-like float
        ground distance from the center to the ellipse, in the direction of azim [meters]
    semiminor : array-like float
        ground distance from the center to the ellipse, perpendicular to azim [meters]
    azim : array-like float, optional
        direction of the semi-major axis, clockwise from north
    ell : Ellipsoid, optional
        reference ellipsoid
    npts : int, optional
        number of points, clockwise from azim. The last is the same as the first.
    deg : bool, optional
        degrees input/output  (False: radians in/out)

    Results
    -------
    lat : array of float, or list if NumPy isn't available
        geodetic latitudes of the points
    lon : array of float, or list if NumPy isn't available
        geodetic longitudes of the points

    Arrays give one ellipse each. The first dimension of the results is around the ellipse.

    Distances and directions from the center are those of an ellipse in a plane. This is a true
    ellipse only if it is small compared to the Earth.

    References
    ----------
    * Karney, C. F. F. (2013). Algorithms for geodesics. Journal of Geodesy 87, 43-55.
      https://doi.org/10.1007/s00190-012-0578-z
    """

    lat0, lon0, semimajor, semiminor, azim = match_shapes(
        *sequence2array(lat0, lon0, semimajor, semiminor, azim)
    )

    cases = []
    for angle in [f * tau for f in _fractions(npts)[:-1]] + [0.0]:
        along, across = semimajor * cos(angle), semiminor * sin(angle)
        direction = atan2(across, along)
        if deg:
            direction = degrees(direction)
        cases.append((lat0, lon0, azim + direction, hypot(along, across)))

    return _points(cases, ell, deg)


def _fractions(npts: int) -> list:
    if npts < 2:
        raise ValueError("npts must be greater than 1")

    return [float(f) for f in linspace(0.0, 1.0, int(npts))]


def _points(cases: list, ell: Ellipsoid | None, deg: bool) -> tuple:
    """End points of geodesics"""

    try:
        lat, lon, azim, rng = (
            stack(column) for column in zip(*(match_shapes(*case) for case in cases))
        )
    except NameError:
        points = [geodesic_direct(la, lo, az, r, ell, deg) for la, lo, az, r in cases]
        return [p[0] for p in points], [p[1] for p in points]

    return geodesic_direct(lat, lon, azim, rng, ell, deg)[:2]
