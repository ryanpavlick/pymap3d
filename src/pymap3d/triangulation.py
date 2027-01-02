"""Position of a target from directions to it, or of an observer from directions to landmarks"""

from __future__ import annotations

from itertools import combinations
from math import inf, nan

from ._typing import FloatLike
from .aer import aer2enu
from .ecef import ecef2geodetic, enu2uvw, geodetic2ecef
from .ellipsoid import Ellipsoid, resolve_ellipsoid
from .karney import geodesic_direct, geodesic_inverse
from .los import _where
from .mathfun import atan2, cos, degrees, hypot, radians, sin, sqrt, tan
from .utils import doubles, match_shapes, sequence2array, unwrap_scalar

try:
    import numpy
except ImportError:
    pass

__all__ = ["triangulate", "resection"]

# smallest tangent of an angle between landmarks to start with
_SMALL = 1e-6
# largest number of landmarks that all combinations of three are tried for
_STARTS = 8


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
        la, lo, h, a, e = doubles(la, lo, h, a, e)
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


def resection(
    lats: FloatLike,
    lons: FloatLike,
    directions: FloatLike,
    ell: Ellipsoid | None = None,
    deg: bool = True,
) -> tuple:
    """
    Position of an observer from horizontal directions to three or more landmarks

    Only the angles between the landmarks matter, so north doesn't have to be known. This is also
    called the three-point problem. With more than three landmarks, the sum of squared errors of the
    directions is the least possible.

    Parameters
    ----------
    lats : array-like float
        geodetic latitude of each landmark. The first dimension is landmarks. Others, such as time,
        are kept in the results.
    lons : array-like float
        geodetic longitude of each landmark
    directions : array-like float
        horizontal direction of each landmark, clockwise from any direction that is the same for all,
        such as the heading of a vehicle
    ell : Ellipsoid, optional
        reference ellipsoid
    deg : bool, optional
        degrees input/output  (False: radians in/out)

    Results
    -------
    lat : array-like float
        geodetic latitude of the observer
    lon : array-like float
        geodetic longitude of the observer
    azimuth : array-like float
        azimuth of the direction zero, clockwise from north. For directions from the front of a
        vehicle, this is its heading.
    miss : array-like float
        root mean square difference between the directions and those from the position found. Zero if
        they agree, as they always do with three landmarks.

    Landmarks with NaN values aren't used. Results are NaN if there are fewer than three, or if the
    observer is on the circle through all of the landmarks: the angles are the same everywhere on it.
    Near to that circle, small errors of the directions give large errors of the position.

    Landmarks thousands of kilometers apart can have a second position with the same angles, which may be
    the one found. Directions are those of the geodesics to the landmarks. If all landmarks are fixed, give lats and
    lons a last dimension of length 1 for each other dimension of directions.

    References
    ----------
    * Pierlot, V. and Van Droogenbroeck, M. (2014). A new three object triangulation algorithm for
      mobile robot positioning. IEEE Transactions on Robotics 30(3), 566-577.
      https://doi.org/10.1109/TRO.2013.2294061
    """

    values = match_shapes(*sequence2array(lats, lons, directions))
    try:
        count = {len(v) for v in values}
    except TypeError:
        raise ValueError("lats, lons and directions must have a value for each landmark") from None
    if len(count) != 1:
        raise ValueError("lats, lons and directions must have the same number of landmarks")
    if count.pop() < 3:
        raise ValueError("resection needs at least three landmarks")

    marks = []
    for la, lo, direction in zip(*values):
        if not deg:
            la, lo, direction = degrees(la), degrees(lo), degrees(direction)
        check = la + lo + direction
        used = check == check
        marks.append((1.0 * used, *(_where(used, v, 0.0) for v in (la, lo, direction))))

    # Each three landmarks give a position on a flat map that is centered on the first. All of them
    # are tried, because some may be nearly on a circle with the observer. With many landmarks, some
    # that are spread over all directions are enough to start from.
    best: tuple = (inf, 0.0, 0.0, 0.0)
    for chosen in combinations(_spread(marks), 3):
        all_used = chosen[0][0] * chosen[1][0] * chosen[2][0] > 0
        lat, lon = _three_landmarks(chosen, ell)
        for _ in range(2):
            lat, lon, _, _, _ = _adjust(lat, lon, marks, ell)
        _, _, azimuth, miss, good = _adjust(lat, lon, marks, ell)
        better = all_used & good & (miss < best[0])
        best = tuple(_where(better, a, b) for a, b in zip((miss, lat, lon, azimuth), best))

    miss, lat, lon, azimuth = best
    good = miss < inf
    for _ in range(20):
        new_lat, new_lon, _, _, well = _adjust(lat, lon, marks, ell)
        good = good & well
        moved = abs(new_lat - lat) + abs((new_lon - lon + 180) % 360 - 180) * cos(radians(lat))
        lat, lon = _where(good, new_lat, 0.0), _where(good, new_lon, 0.0)
        left = _where(good, moved, 0.0)
        if (left.max(initial=0.0) if hasattr(left, "shape") else left) < 1e-12:
            break
    _, _, azimuth, miss, well = _adjust(lat, lon, marks, ell)
    # directions that no position can have, or not converged
    good = good & well & (left < 1e-7) & (miss < 45)

    out = (lat, lon, azimuth, miss)
    if not deg:
        out = tuple(radians(v) for v in out)
    return unwrap_scalar(*(_where(good, v, nan) for v in out))


def _spread(marks: list) -> list:
    """Landmarks to start from: at most _STARTS that are used, evenly spaced in order of direction"""

    if len(marks) <= _STARTS:
        return marks

    if not getattr(marks[0][0], "shape", ()):
        ordered = sorted((m for m in marks if m[0] > 0), key=lambda m: m[3] % 360)
        if len(ordered) <= _STARTS:
            return ordered
        return [ordered[i * len(ordered) // _STARTS] for i in range(_STARTS)]

    used, lat, lon, direction = (numpy.stack(v) for v in zip(*marks))
    order = numpy.argsort(numpy.where(used > 0, direction % 360, inf), axis=0)
    count = (used > 0).sum(axis=0)
    chosen = []
    for i in range(_STARTS):
        place = numpy.where(count > _STARTS, i * count // _STARTS, i)
        pick = numpy.take_along_axis(order, place[None], axis=0)
        chosen.append(
            tuple(numpy.take_along_axis(v, pick, axis=0)[0] for v in (used, lat, lon, direction))
        )

    return chosen


def _three_landmarks(marks: tuple, ell) -> tuple:
    """Position from three landmarks on a flat map, by the intersection of circles"""

    _, lat0, lon0, _ = marks[1]
    xy = []
    for _, lat, lon, _ in (marks[0], marks[2]):
        dist, azim, _ = geodesic_inverse(lat0, lon0, lat, lon, ell=ell)
        xy.append((dist * sin(radians(azim)), dist * cos(radians(azim))))
    (x1, y1), (x3, y3) = xy

    # the angles are clockwise, and this is for counterclockwise ones
    def cotangent(first, second):
        value = tan(radians(first - second))
        small = abs(value) < _SMALL
        return 1 / _where(small, _SMALL, value)

    a1, a2, a3 = (m[3] for m in marks)
    t12, t23 = cotangent(a1, a2), cotangent(a2, a3)
    total = t12 + t23
    t31 = (1 - t12 * t23) / _where(abs(total) < _SMALL, _SMALL, total)

    x12, y12 = x1 + t12 * y1, y1 - t12 * x1
    x23, y23 = x3 - t23 * y3, y3 + t23 * x3
    x31, y31 = (x3 + x1) + t31 * (y3 - y1), (y3 + y1) - t31 * (x3 - x1)
    k = x1 * x3 + y1 * y3 + t31 * (x1 * y3 - x3 * y1)
    det = (x12 - x23) * (y23 - y31) - (y12 - y23) * (x23 - x31)
    det = _where(det == 0, 1.0, det)
    x, y = k * (y12 - y23) / det, k * (x23 - x12) / det

    # don't go around the Earth if it's not well defined
    dist = hypot(x, y)
    dist = _where(dist < 5e6, dist, 5e6)
    lat, lon, _ = geodesic_direct(lat0, lon0, degrees(atan2(x, y)), dist, ell=ell)

    return lat, lon


def _adjust(lat, lon, marks: list, ell) -> tuple:
    """
    One step of least squares

    Returns the new position, and for the one before the azimuth of zero, the root mean square error,
    and whether the position is well defined.
    """

    ell = resolve_ellipsoid(ell)
    radius = (2 * ell.semimajor_axis + ell.semiminor_axis) / 3

    rows = []
    n = east = north = 0.0
    for used, la, lo, direction in marks:
        dist, azim, _ = geodesic_inverse(lat, lon, la, lo, ell=ell)
        zero = radians(azim - direction)
        n, east, north = n + used, east + used * sin(zero), north + used * cos(zero)
        # change of the azimuth for each meter to the east and north
        reduced = radius * sin(dist / radius)
        reduced = _where(reduced > 1e-3, reduced, 1e-3)
        azim = radians(azim)
        rows.append((used, zero, -cos(azim) / reduced, sin(azim) / reduced))
    n = _where(n > 0, n, 1.0)
    mean = atan2(east, north)

    # differences from the mean direction, which is also adjusted
    errors = [atan2(sin(zero - mean), cos(zero - mean)) for _, zero, _, _ in rows]
    shift, mean_e, mean_n = (
        sum(row[0] * v for row, v in zip(rows, values)) / n
        for values in (errors, [r[2] for r in rows], [r[3] for r in rows])
    )
    ee = nn = en = e_error = n_error = squares = size = 0.0
    for (used, _, e, v), error in zip(rows, errors):
        e, v, error = e - mean_e, v - mean_n, error - shift
        size = size + used * (e**2 + v**2)
        ee, nn, en = ee + used * e * e, nn + used * v * v, en + used * e * v
        e_error, n_error = e_error + used * e * error, n_error + used * v * error
        squares = squares + used * error**2

    # on the circle, a move along it doesn't change the differences
    det = ee * nn - en**2
    well = (det > 1e-14 * size**2) & (size > 0)
    det = _where(well, det, 1.0)
    de, dn = -(nn * e_error - en * n_error) / det, -(ee * n_error - en * e_error) / det
    move = hypot(de, dn)
    move = _where(move < 1e6, move, 1e6)
    lat, lon, _ = geodesic_direct(
        lat, lon, degrees(atan2(de, dn)), _where(well, move, 0.0), ell=ell
    )

    return lat, lon, degrees(mean + shift) % 360, degrees(sqrt(squares / n)), well
