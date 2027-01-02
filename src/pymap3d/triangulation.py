"""Position of a target from its directions as seen by two or more observers"""

from __future__ import annotations

from math import nan

from ._typing import FloatLike
from .aer import aer2enu
from .ecef import ecef2geodetic, enu2uvw, geodetic2ecef
from .ellipsoid import Ellipsoid
from .los import _where
from .mathfun import sqrt
from .utils import match_shapes, sequence2array, unwrap_scalar

__all__ = ["triangulate"]


def triangulate(
    lat0: FloatLike,
    lon0: FloatLike,
    h0: FloatLike,
    az: FloatLike,
    el: FloatLike,
    ell: Ellipsoid | None = None,
    deg: bool = True,
) -> tuple:
    """
    Position of a target from its azimuth and elevation as seen by two or more observers

    Lines of sight usually don't meet exactly. This is the point with the least sum of squared
    distances to them.

    Parameters
    ----------
    lat0 : array-like float
        geodetic latitude of each observer. The first dimension is observers. Others, such as time,
        are kept in the results.
    lon0 : array-like float
        geodetic longitude of each observer
    h0 : array-like float
        altitude of each observer above the ellipsoid [meters]
    az : array-like float
        azimuth of the target from each observer, clockwise from north
    el : array-like float
        elevation angle of the target from each observer
    ell : Ellipsoid, optional
        reference ellipsoid
    deg : bool, optional
        degrees input/output  (False: radians in/out)

    Results
    -------
    lat : array-like float
        geodetic latitude of the target
    lon : array-like float
        geodetic longitude of the target
    alt : array-like float
        altitude of the target above the ellipsoid [meters]
    miss : array-like float
        root mean square distance of the lines of sight from the target [meters]. Zero if they meet.

    Observers with NaN values aren't used. Results are NaN if there are fewer than two, if their
    lines of sight are parallel, or if the lines would meet behind any of them.

    If all observers are fixed, give lat0, lon0 and h0 a last dimension of length 1 for each other
    dimension of az and el. The atmosphere bends light and radio waves:
    ``pymap3d.refraction.true_elevation()`` gives the elevation without that.

    References
    ----------
    * Traa, J. (2013). Least-squares intersection of lines. University of Illinois.
    * Hartley, R. I. and Sturm, P. (1997). Triangulation. Computer Vision and Image Understanding
      68(2), 146-157. https://doi.org/10.1006/cviu.1997.0547
    """

    values = match_shapes(*sequence2array(lat0, lon0, h0, az, el))
    try:
        count = {len(v) for v in values}
    except TypeError:
        raise ValueError("lat0, lon0, h0, az and el must have a value for each observer") from None
    if len(count) != 1:
        raise ValueError("lat0, lon0, h0, az and el must have the same number of observers")

    lines = []
    total = 0.0
    for la, lo, h, a, e in zip(*values):
        check = la + lo + h + a + e
        used = check == check
        la, lo, h, a, e = (_where(used, v, 0.0) for v in (la, lo, h, a, e))
        position = geodetic2ecef(la, lo, h, ell, deg=deg)
        east, north, up = aer2enu(a, e, 1.0, deg=deg)
        direction = enu2uvw(east, north, up, la, lo, deg=deg)
        lines.append((1.0 * used, position, direction))
        total = total + 1.0 * used

    index = range(3)
    n = _where(total > 0, total, 1.0)
    # relative to the middle of the observers, to keep precision
    middle = [sum(used * p[i] for used, p, _ in lines) / n for i in index]

    # the sum of I - d d^T, and of that times the position of the observer, for directions d
    xx, yy, zz, xy, xz, yz = (
        sum(used * ((i == j) - d[i] * d[j]) for used, _, d in lines)
        for i, j in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
    )
    right = [0.0, 0.0, 0.0]
    for used, p, d in lines:
        offset = [p[i] - middle[i] for i in index]
        along = sum(offset[i] * d[i] for i in index)
        right = [right[i] + used * (offset[i] - along * d[i]) for i in index]

    cxx, cyy, czz = yy * zz - yz**2, xx * zz - xz**2, xx * yy - xy**2
    cxy, cxz, cyz = xz * yz - xy * zz, xy * yz - xz * yy, xy * xz - yz * xx
    det = xx * cxx + xy * cxy + xz * cxz

    # for two lines at a small angle a, det is a^2 / 2. This limit is about 0.1 arcsecond.
    solved = (total >= 2) & (det > 1e-13 * n**3)
    det = _where(solved, det, 1.0)
    target = [
        sum(c * r for c, r in zip(row, right)) / det
        for row in ((cxx, cxy, cxz), (cxy, cyy, cyz), (cxz, cyz, czz))
    ]

    squares = 0.0
    for used, p, d in lines:
        offset = [target[i] + middle[i] - p[i] for i in index]
        along = sum(offset[i] * d[i] for i in index)
        solved = solved & ((along >= 0) | (used == 0))
        squares = squares + used * sum((offset[i] - along * d[i]) ** 2 for i in index)

    x, y, z = (_where(solved, target[i] + middle[i], 1e7) for i in index)
    lat, lon, alt = ecef2geodetic(x, y, z, ell, deg=deg)

    return unwrap_scalar(*(_where(solved, v, nan) for v in (lat, lon, alt, sqrt(squares / n))))
