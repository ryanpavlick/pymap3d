"""Distances along, and to, a path of two or more points joined by geodesics"""

from __future__ import annotations

from math import nan
from typing import Any

from ._typing import FloatLike
from .ellipsoid import Ellipsoid, resolve_ellipsoid
from .karney import geodesic_direct, geodesic_inverse
from .mathfun import atan2, cos, degrees, radians, sin
from .utils import match_shapes, sequence2array, unwrap_scalar

try:
    import numpy
except ImportError:
    pass

__all__ = ["path_length", "path_points", "path_nearest"]

# distances beyond the end of a path by less than this are due to rounding [meters]
_ROUNDING = 1e-6


def path_length(lats, lons, ell: Ellipsoid | None = None, deg: bool = True):
    """
    Distance along a path to each of its points

    Parameters
    ----------
    lats : sequence of float
        geodetic latitudes of the points of the path, at least two
    lons : sequence of float
        geodetic longitudes of the points of the path
    ell : Ellipsoid, optional
        reference ellipsoid
    deg : bool, optional
        degrees input  (False: radians in)

    Results
    -------
    along : array of float, or list if NumPy isn't available
        ground distance along the path [meters]. The first is zero, and the last is the length of the
        path.

    References
    ----------
    * Karney, C. F. F. (2013). Algorithms for geodesics. Journal of Geodesy 87, 43-55.
      https://doi.org/10.1007/s00190-012-0578-z
    """

    total = 0.0
    along = [total]
    for segment in _segments(lats, lons, ell, deg):
        total += segment[5]
        along.append(total)

    try:
        return numpy.asarray(along)
    except NameError:
        return along


def path_points(
    lats, lons, along: FloatLike, ell: Ellipsoid | None = None, deg: bool = True
) -> tuple:
    """
    Points at distances along a path, and the direction of the path there

    Parameters
    ----------
    lats : sequence of float
        geodetic latitudes of the points of the path, at least two
    lons : sequence of float
        geodetic longitudes of the points of the path
    along : array-like float
        ground distance along the path from its first point [meters]
    ell : Ellipsoid, optional
        reference ellipsoid
    deg : bool, optional
        degrees input/output  (False: radians in/out)

    Results
    -------
    lat : array-like float
        geodetic latitude
    lon : array-like float
        geodetic longitude
    azim : array-like float
        azimuth of the path, clockwise from north. Where the path turns, this is the new direction.

    Values are NaN before the start and after the end of the path. ``path_length()`` gives its
    length.

    References
    ----------
    * Karney, C. F. F. (2013). Algorithms for geodesics. Journal of Geodesy 87, 43-55.
      https://doi.org/10.1007/s00190-012-0578-z
    """

    (along,) = sequence2array(along)
    segments = _segments(lats, lons, ell, deg)
    # a repeated point has no direction
    segments = [s for s in segments if s[5] > 0] or segments[:1]

    starts = [0.0]
    for segment in segments:
        starts.append(starts[-1] + segment[5])
    length = starts.pop()

    if getattr(along, "ndim", 0):
        i: Any = numpy.searchsorted(starts[1:], along, side="right")
        outside = ~((along >= -_ROUNDING) & (along <= length + _ROUNDING))
        lat, lon, azim, start = (
            numpy.asarray(column)[i]
            for column in zip(*((*s[:2], s[4], t) for s, t in zip(segments, starts)))
        )
        distance = numpy.where(outside, 0.0, along - start)
        out = geodesic_direct(lat, lon, azim, distance, ell=ell)
        out = tuple(numpy.where(outside, nan, v) for v in out)
    else:
        if not -_ROUNDING <= along <= length + _ROUNDING:  # type: ignore[operator]
            return nan, nan, nan
        i = sum(along >= start for start in starts[1:])  # type: ignore[operator]
        lat, lon, _, _, azim, _ = segments[i]
        out = geodesic_direct(lat, lon, azim, float(along) - starts[i], ell=ell)  # type: ignore[arg-type]

    return out if deg else tuple(radians(v) for v in out)


def path_nearest(
    lat0: FloatLike, lon0: FloatLike, lats, lons, ell: Ellipsoid | None = None, deg: bool = True
) -> tuple:
    """
    Nearest point of a path, and the distance to it

    Unlike ``nvector_cross_track_distance()``, this is on the ellipsoid, and the path has ends.

    Parameters
    ----------
    lat0 : array-like float
        geodetic latitude of the point to find the distance from
    lon0 : array-like float
        geodetic longitude of the point to find the distance from
    lats : sequence of float
        geodetic latitudes of the points of the path, at least two
    lons : sequence of float
        geodetic longitudes of the points of the path
    ell : Ellipsoid, optional
        reference ellipsoid
    deg : bool, optional
        degrees input/output  (False: radians in/out)

    Results
    -------
    lat : array-like float
        geodetic latitude of the nearest point of the path
    lon : array-like float
        geodetic longitude of the nearest point of the path
    dist : array-like float
        ground distance to the path [meters]
    along : array-like float
        ground distance along the path, from its first point to the nearest point [meters]

    References
    ----------
    * Karney, C. F. F. (2013). Algorithms for geodesics. Journal of Geodesy 87, 43-55.
      https://doi.org/10.1007/s00190-012-0578-z
    """

    lat0, lon0 = match_shapes(*sequence2array(lat0, lon0))
    if not deg:
        lat0, lon0 = degrees(lat0), degrees(lon0)
    segments = _segments(lats, lons, ell, deg)

    solver = _nearest_arrays if getattr(lat0, "ndim", 0) else _nearest_scalar
    lat, lon, dist, along = solver(lat0, lon0, segments, ell)
    if not deg:
        lat, lon = radians(lat), radians(lon)

    return unwrap_scalar(lat, lon, dist, along)


def _nearest_scalar(lat0, lon0, segments: list, ell) -> tuple:
    if not (lat0 == lat0 and lon0 == lon0):
        return nan, nan, nan, nan

    ends = [segments[0][:2]] + [s[2:4] for s in segments]
    to_ends = [geodesic_inverse(lat0, lon0, la, lo, ell=ell)[0] for la, lo in ends]
    starts = [0.0]
    for segment in segments:
        starts.append(starts[-1] + segment[5])

    k = to_ends.index(min(to_ends))
    best = (*ends[k], to_ends[k], starts[k])

    for i, (lat, lon, _, _, azim, length) in enumerate(segments):
        # by the triangle inequality, the segment is at least this far
        if length == 0 or (to_ends[i] + to_ends[i + 1] - length) / 2 > best[2]:
            continue
        s = _foot(lat0, lon0, lat, lon, azim, length, ell)
        if 0 < s < length:
            la, lo, _ = geodesic_direct(lat, lon, azim, s, ell=ell)
            dist, _, _ = geodesic_inverse(lat0, lon0, la, lo, ell=ell)
            if dist < best[2]:
                best = (la, lo, dist, starts[i] + s)

    return best


def _nearest_arrays(lat0, lon0, segments: list, ell) -> tuple:
    shape = lat0.shape
    lat0, lon0 = lat0.ravel(), lon0.ravel()
    lat1, lon1, lat2, lon2, azim, length = (numpy.asarray(column) for column in zip(*segments))
    end_lat, end_lon = numpy.append(lat1, lat2[-1]), numpy.append(lon1, lon2[-1])
    starts = numpy.append(0.0, numpy.cumsum(length))

    out = numpy.full((4, lat0.size), nan)
    known = numpy.flatnonzero(numpy.isfinite(lat0) & numpy.isfinite(lon0))
    # limit the use of memory
    step = max(1, 1_000_000 // end_lat.size)
    for first in range(0, known.size, step):
        chosen = known[first : first + step]
        la0, lo0 = lat0[chosen], lon0[chosen]
        to_ends, _, _ = geodesic_inverse(la0[:, None], lo0[:, None], end_lat, end_lon, ell=ell)
        k = to_ends.argmin(axis=1)
        nearest = to_ends[numpy.arange(k.size), k]
        best = numpy.stack((end_lat[k], end_lon[k], nearest, starts[k]))

        # by the triangle inequality, the segments are at least this far
        bound = (to_ends[:, :-1] + to_ends[:, 1:] - length) / 2
        i, j = numpy.nonzero((bound <= nearest[:, None]) & (length > 0))
        s = _foot(la0[i], lo0[i], lat1[j], lon1[j], azim[j], length[j], ell)
        inside = (s > 0) & (s < length[j])
        i, j, s = i[inside], j[inside], s[inside]
        la, lo, _ = geodesic_direct(lat1[j], lon1[j], azim[j], s, ell=ell)
        dist, _, _ = geodesic_inverse(la0[i], lo0[i], la, lo, ell=ell)

        # write the farthest first, so that the nearest is kept
        order = numpy.argsort(-dist, kind="stable")
        order = order[dist[order] < nearest[i[order]]]
        best[:, i[order]] = numpy.stack((la, lo, dist, starts[j] + s))[:, order]
        out[:, chosen] = best

    return tuple(v.reshape(shape) for v in out)


def _foot(lat0, lon0, lat1, lon1, azim, length, ell):
    """
    Distance along a geodesic to its nearest point, which may be before or after the segment

    Each iteration solves a right triangle on a sphere. The error of that is proportional to the
    distance left and to the flattening.
    """

    ell = resolve_ellipsoid(ell)
    radius = (2 * ell.semimajor_axis + ell.semiminor_axis) / 3

    s = 0.5 * length
    for _ in range(30):
        lat, lon, heading = geodesic_direct(lat1, lon1, azim, s, ell=ell)
        dist, toward, _ = geodesic_inverse(lat, lon, lat0, lon0, ell=ell)
        angle = dist / radius
        move = radius * atan2(sin(angle) * cos(radians(toward - heading)), cos(angle))
        s = s + move
        if _largest(abs(move)) < 1e-6:
            break

    return s


def _largest(value) -> float:
    return value.max(initial=0.0) if hasattr(value, "shape") else value


def _segments(lats, lons, ell: Ellipsoid | None, deg: bool) -> list:
    """Latitude and longitude of both ends in degrees, azimuth at the start, and length"""

    lats, lons = ([float(v) for v in values] for values in (lats, lons))
    if len(lats) != len(lons):
        raise ValueError("a path needs as many latitudes as longitudes")
    if len(lats) < 2:
        raise ValueError("a path needs at least two points")
    if any(v != v for v in lats + lons):
        raise ValueError("the points of a path can't be NaN")
    if not deg:
        lats, lons = [degrees(v) for v in lats], [degrees(v) for v in lons]

    ends = (lats[:-1], lons[:-1], lats[1:], lons[1:])
    try:
        a, b, c, d = (numpy.asarray(v) for v in ends)
        solved = geodesic_inverse(a, b, c, d, ell=ell)
        lengths, azimuths, _ = (v.tolist() for v in solved)
    except NameError:
        lengths, azimuths, _ = zip(
            *(geodesic_inverse(a, b, c, d, ell=ell) for a, b, c, d in zip(*ends))
        )

    return list(zip(*ends, azimuths, lengths))
