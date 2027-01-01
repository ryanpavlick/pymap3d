"""Area on an ellipsoid"""

from __future__ import annotations

from math import pi

from ._typing import FloatLike
from .ellipsoid import Ellipsoid, resolve_ellipsoid
from .mathfun import atanh, cos, radians, sin
from .utils import match_shapes, sequence2array, unwrap_scalar

__all__ = ["areaquad"]


def areaquad(
    lat1: FloatLike,
    lon1: FloatLike,
    lat2: FloatLike,
    lon2: FloatLike,
    ell: Ellipsoid | None = None,
    deg: bool = True,
):
    """
    Area between two parallels and two meridians, such as the cell of a latitude/longitude grid

    like Matlab areaquad(). For polygons with geodesic edges, use ``karney.geodesic_area()``.

    Parameters
    ----------
    lat1 : array-like float
        geodetic latitude of one parallel
    lon1 : array-like float
        longitude of the western meridian
    lat2 : array-like float
        geodetic latitude of the other parallel
    lon2 : array-like float
        longitude of the eastern meridian. The area is east from lon1 to lon2, also across the
        180 degree meridian. It is all the way around if they are 360 degrees apart.
    ell : Ellipsoid, optional
        reference ellipsoid
    deg : bool, optional
        degrees input (False: radians in)

    Results
    -------
    area : array-like float
        area [meters^2]

    References
    ----------
    * Snyder, J. P. (1987). Map Projections: A Working Manual. U.S. Geological Survey
      Professional Paper 1395, eq. 3-12, which gives the area from the equator.
      https://doi.org/10.3133/pp1395
    """

    ell = resolve_ellipsoid(ell)
    lat1, lon1, lat2, lon2 = match_shapes(*sequence2array(lat1, lon1, lat2, lon2))

    turn = 360.0 if deg else 2 * pi
    width = 1.0 * lon2 - lon1
    # rounding of the longitudes must not turn all the way around into nothing, or the reverse
    rounding = 1e-12 * turn
    outside = (width < -rounding) | (width > turn + rounding)
    width = width - outside * (width // turn) * turn
    width = width - (width > turn) * (width - turn) - (width < 0) * width

    # differences between the parallels are written so that nearly equal numbers aren't subtracted,
    # to keep precision for small cells
    height = 1.0 * lat2 - lat1
    if deg:
        lat1, lat2, height, width = radians(lat1), radians(lat2), radians(height), radians(width)

    e = ell.eccentricity
    s1, s2 = sin(lat1), sin(lat2)
    ds = abs(2 * cos((lat1 + lat2) / 2) * sin(height / 2))
    first = ds * (1 + e**2 * s1 * s2) / ((1 - (e * s1) ** 2) * (1 - (e * s2) ** 2))
    second = atanh(e * ds / (1 - e**2 * s1 * s2)) / e if e else ds

    return unwrap_scalar(ell.semiminor_axis**2 / 2 * width * (first + second))[0]
