"""Distances along, and to, a path of two or more points joined by geodesics"""

from __future__ import annotations

from bisect import bisect_right
from math import isfinite, nan
from typing import Any

from ._profile import Profile, altitudes, pieces_of, position
from ._typing import FloatLike
from .ecef import enu2uvw, geodetic2ecef
from .ellipsoid import Ellipsoid, resolve_ellipsoid
from .karney import geodesic_direct, geodesic_inverse
from .los import _dot, _where
from .mathfun import atan2, cos, degrees, radians, sin, sqrt
from .utils import doubles, sequence2array, unwrap_scalar

try:
    import numpy
except ImportError:
    pass

__all__ = [
    "path_length",
    "path_points",
    "path_nearest",
    "path_simplify",
    "geodetic2path",
    "path2geodetic",
]

# distances beyond the end of a path by less than this are due to rounding [meters]
_ROUNDING = 1e-6


def path_length(lats, lons, ell: Ellipsoid | None = None, deg: bool = True, *, alts=None):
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
    alts : sequence of float, optional
        altitudes of the points of the path above the ellipsoid [meters]. Between points, altitude
        changes in proportion to ground distance.

    Results
    -------
    along : array of float, or list if NumPy isn't available
        ground distance along the path [meters]. The first is zero, and the last is the length of the
        path. With ``alts``, this is the distance in three dimensions. It is longer because the path
        climbs, and because the Earth's curve is longer at altitude: by 0.16% at 10 km.

    References
    ----------
    * Karney, C. F. F. (2013). Algorithms for geodesics. Journal of Geodesy 87, 43-55.
      https://doi.org/10.1007/s00190-012-0578-z
    """

    segments = _segments(lats, lons, ell, deg)
    if alts is not None:
        along = _along_points(segments, alts, ell)
    else:
        along = [0.0]
        for segment in segments:
            along.append(along[-1] + segment[5])

    try:
        return numpy.asarray(along)
    except NameError:
        return along


def path_points(
    lats,
    lons,
    along: FloatLike,
    ell: Ellipsoid | None = None,
    deg: bool = True,
    *,
    alts=None,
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
        ground distance along the path from its first point [meters]. With ``alts``, this is the
        distance in three dimensions, as given by ``path_length()`` with the same altitudes.
    ell : Ellipsoid, optional
        reference ellipsoid
    deg : bool, optional
        degrees input/output  (False: radians in/out)
    alts : sequence of float, optional
        altitudes of the points of the path above the ellipsoid [meters]. Between points, altitude
        changes in proportion to ground distance.

    Results
    -------
    lat : array-like float
        geodetic latitude
    lon : array-like float
        geodetic longitude
    azim : array-like float
        azimuth of the path, clockwise from north. Where the path turns, this is the new direction.
    alt : array-like float
        altitude above the ellipsoid [meters]. Only with ``alts``.

    Values are NaN before the start and after the end of the path. ``path_length()`` gives its
    length.

    References
    ----------
    * Karney, C. F. F. (2013). Algorithms for geodesics. Journal of Geodesy 87, 43-55.
      https://doi.org/10.1007/s00190-012-0578-z
    """

    (along,) = sequence2array(along)
    segments = _segments(lats, lons, ell, deg)
    if alts is not None:
        return _points_with_altitude(Profile(segments, alts, ell), along, deg)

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
    lat0: FloatLike,
    lon0: FloatLike,
    lats,
    lons,
    ell: Ellipsoid | None = None,
    deg: bool = True,
    *,
    alt0: FloatLike | None = None,
    alts=None,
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
    alt0 : array-like float, optional
        altitude of the point to find the distance from [meters]. Needs ``alts``.
    alts : sequence of float, optional
        altitudes of the points of the path [meters]. Needs ``alt0``. Between points, altitude
        changes in proportion to ground distance.

    Results
    -------
    lat : array-like float
        geodetic latitude of the nearest point of the path
    lon : array-like float
        geodetic longitude of the nearest point of the path
    dist : array-like float
        ground distance to the path [meters]. With altitudes, this is the distance in a straight line.
    along : array-like float
        ground distance along the path, from its first point to the nearest point [meters]. With
        altitudes, this is the distance in three dimensions, as given by ``path_length()``.
    alt : array-like float
        altitude of the nearest point of the path [meters]. Only with altitudes.

    References
    ----------
    * Karney, C. F. F. (2013). Algorithms for geodesics. Journal of Geodesy 87, 43-55.
      https://doi.org/10.1007/s00190-012-0578-z
    """

    _both(alt0, alts, "alt0")
    lat0, lon0, h0 = doubles(lat0, lon0, 0.0 if alt0 is None else alt0)
    if not deg:
        lat0, lon0 = degrees(lat0), degrees(lon0)
    segments = _segments(lats, lons, ell, deg)

    if alts is not None:
        lat, lon, *others = Profile(segments, alts, ell).nearest(lat0, lon0, h0)
        if not deg:
            lat, lon = radians(lat), radians(lon)
        return unwrap_scalar(lat, lon, *others)

    solver = _nearest_arrays if getattr(lat0, "ndim", 0) else _nearest_scalar
    lat, lon, dist, along = solver(lat0, lon0, segments, ell)
    if not deg:
        lat, lon = radians(lat), radians(lon)

    return unwrap_scalar(lat, lon, dist, along)


def path_simplify(
    lats,
    lons,
    tolerance: float,
    ell: Ellipsoid | None = None,
    deg: bool = True,
    *,
    alts=None,
    vertical_tolerance: float | None = None,
):
    """
    Which points of a path to keep, so that it stays within a tolerance of all points

    Parameters
    ----------
    lats : sequence of float
        geodetic latitudes of the points of the path, at least two
    lons : sequence of float
        geodetic longitudes of the points of the path
    tolerance : float
        largest distance of a point from the simplified path [meters]
    ell : Ellipsoid, optional
        reference ellipsoid
    deg : bool, optional
        degrees input  (False: radians in)
    alts : sequence of float, optional
        altitudes of the points of the path above the ellipsoid [meters]. Between points, altitude
        changes in proportion to ground distance.
    vertical_tolerance : float, optional
        largest height of a point above or below the simplified path [meters], the same as
        ``tolerance`` by default. Needs ``alts``.

    Results
    -------
    keep : array of bool, or list if NumPy isn't available
        True for the points to keep, which always include the first and the last. Use it to select the
        same points from latitude, longitude, altitude, time and others.

    Flying level, or climbing at a constant angle, needs only the ends. A point is left out if
    ``(distance / tolerance)**2 + (height / vertical_tolerance)**2`` is at most 1 for a point of the
    simplified path. Only the shape is kept, not the speed: a stop on a straight line is left out.

    References
    ----------
    * Douglas, D. H. and Peucker, T. K. (1973). Algorithms for the reduction of the number of points
      required to represent a digitized line or its caricature. Cartographica 10(2), 112-122.
      https://doi.org/10.3138/FM57-6770-U75U-7727
    """

    if vertical_tolerance is None:
        vertical_tolerance = tolerance
    elif alts is None:
        raise ValueError("vertical_tolerance needs alts")
    if not (tolerance > 0 and vertical_tolerance > 0):
        raise ValueError("tolerances have to be more than zero")

    segments = _segments(lats, lons, ell, deg)
    lats = [segments[0][0]] + [s[2] for s in segments]
    lons = [segments[0][1]] + [s[3] for s in segments]
    count = len(lats)
    scale = tolerance / vertical_tolerance
    heights = [0.0] * count if alts is None else [scale * h for h in altitudes(alts, count)]

    points: Any = [lats, lons, heights, *_on_ellipsoid(lats, lons, ell)]
    try:
        points = numpy.asarray(points)
    except NameError:
        pass
    keep = [False] * count
    keep[0] = keep[-1] = True
    ranges = [(0, count - 1)]
    while ranges:
        # an approximation is enough for most of the points to keep, and much faster
        unsure = []
        while ranges:
            first, last = ranges.pop()
            if last - first < 2:
                continue
            i = _surely_apart(points, first, last, tolerance, ell)
            if i is None:
                unsure.append((first, last))
            else:
                keep[i] = True
                ranges += [(first, i), (i, last)]
        for (first, last), (largest, i) in zip(unsure, _farthest(points, unsure, ell)):
            if largest > tolerance:
                keep[i] = True
                ranges += [(first, i), (i, last)]

    try:
        return numpy.asarray(keep)
    except NameError:
        return keep


def _on_ellipsoid(lats: list, lons: list, ell) -> list:
    """ECEF position at altitude zero, and direction of up, as 6 lists"""

    try:
        lat, lon = numpy.asarray(lats), numpy.asarray(lons)
        rows = (*geodetic2ecef(lat, lon, 0.0 * lat, ell), *enu2uvw(0.0, 0.0, 1.0, lat, lon))
        return [v.tolist() for v in numpy.broadcast_arrays(*rows)]
    except NameError:
        columns = [
            (*geodetic2ecef(lat, lon, 0.0, ell), *enu2uvw(0.0, 0.0, 1.0, lat, lon))
            for lat, lon in zip(lats, lons)
        ]
        return [list(v) for v in zip(*columns)]


def _surely_apart(points, first: int, last: int, tolerance: float, ell) -> int | None:
    """
    Index of the point farthest from a segment, if it's more than the tolerance for sure

    Distances are on a plane, with an allowance for the error of that.
    """

    ell = resolve_ellipsoid(ell)
    if ell.flattening > 0.01:
        return None

    ends = [[float(row[i]) for row in points[2:]] for i in (first, last)]
    (h1, *start), (h2, *end) = ends
    rise = h2 - h1
    chord = [b - a for a, b in zip(start[:3], end[:3])]
    length = sqrt(_dot(chord, chord))
    up = [a + b for a, b in zip(start[3:], end[3:])]
    side = (
        up[1] * chord[2] - up[2] * chord[1],
        up[2] * chord[0] - up[0] * chord[2],
        up[0] * chord[1] - up[1] * chord[0],
    )
    width = sqrt(_dot(side, side))
    size = length**2 + rise**2

    def distance(height, x, y, z) -> tuple:
        offset = (x - start[0], y - start[1], z - start[2])
        far2, climb = _dot(offset, offset), height - h1
        if length > 0:
            along, across2 = _dot(offset, chord) / length, (_dot(offset, side) / width) ** 2
        else:
            along, across2 = 0.0, far2
        part = _clip((along * length + climb * rise) / size, 1.0) if size > 0 else 0.0
        return far2, (along - part * length) ** 2 + across2 + (climb - part * rise) ** 2

    if hasattr(points, "shape"):
        far2, apart2 = distance(*points[2:6, first + 1 : last])
        i = int(apart2.argmax())
        far, apart = sqrt(float(far2.max())), sqrt(float(apart2[i]))
    else:
        found = [distance(*(row[j] for row in points[2:6])) for j in range(first + 1, last)]
        far, (apart, i) = (
            sqrt(max(v[0] for v in found)),
            max((v[1], -j) for j, v in enumerate(found)),
        )
        apart, i = sqrt(apart), -i
    far = max(far, length)
    bend = (far / ell.semiminor_axis) ** 2
    if far > 1e6 or apart <= tolerance * (1.01 + 2 * bend) + far * bend / 2:
        return None

    return first + 1 + i


def _farthest(points, ranges: list, ell) -> list:
    """Largest distance of points between the ends of each range from its segment, and their index"""

    if not ranges:
        return []
    lats, lons, heights = points[0], points[1], points[2]
    if not hasattr(points, "shape"):
        out = []
        for first, last in ranges:
            ends = [(lats[i], lons[i], heights[i]) for i in (first, last)]
            apart = [
                _from_segment(lats[j], lons[j], heights[j], ends, ell)
                for j in range(first + 1, last)
            ]
            out.append((max(apart), first + 1 + apart.index(max(apart))))
        return out

    # all at once, with the ends of its range for each point
    inside = numpy.concatenate([numpy.arange(first + 1, last) for first, last in ranges])
    counts = [last - first - 1 for first, last in ranges]
    both = [points[:3, numpy.repeat([r[k] for r in ranges], counts)] for k in (0, 1)]
    apart = _from_segment(lats[inside], lons[inside], heights[inside], both, ell)
    out = []
    begin = 0
    for (first, _), n in zip(ranges, counts):
        part = apart[begin : begin + n]
        i = int(part.argmax())
        out.append((float(part[i]), first + 1 + i))
        begin += n

    return out


def _from_segment(lat, lon, height, ends, ell):
    """
    Distance of points from a segment, where height may have another scale

    Along the geodesic, to its side and up are used as Cartesian coordinates. So a segment at constant
    altitude is straight, although it follows the curve of the Earth.
    """

    (lat1, lon1, h1), (lat2, lon2, h2) = ends
    length, azim, _ = geodesic_inverse(lat1, lon1, lat2, lon2, ell=ell)
    up, rise = height - h1, h2 - h1
    along = _foot(lat, lon, lat1, lon1, azim, length, ell)
    along = _where(length > 0, along, 0.0)
    near_lat, near_lon, _ = geodesic_direct(lat1, lon1, azim, along, ell=ell)
    side, _, _ = geodesic_inverse(near_lat, near_lon, lat, lon, ell=ell)
    size = length**2 + rise**2
    part = (along * length + up * rise) / _where(size > 0, size, 1.0)
    part = _clip(part, 1.0)

    return sqrt((along - part * length) ** 2 + side**2 + (up - part * rise) ** 2)


def geodetic2path(
    lat: FloatLike,
    lon: FloatLike,
    lats,
    lons,
    ell: Ellipsoid | None = None,
    deg: bool = True,
    *,
    alt: FloatLike | None = None,
    alts=None,
) -> tuple:
    """
    Geodetic coordinates to distances along a path and to its side

    These are also called along-track and cross-track distance, or Frenet coordinates. The path is
    extended in a straight line (geodesic) before its start and after its end, unless it is closed:
    its last point is the same as its first. With altitudes, it goes on at the altitude of the end.

    Parameters
    ----------
    lat : array-like float
        geodetic latitude
    lon : array-like float
        geodetic longitude
    lats : sequence of float
        geodetic latitudes of the points of the path, at least two
    lons : sequence of float
        geodetic longitudes of the points of the path
    ell : Ellipsoid, optional
        reference ellipsoid
    deg : bool, optional
        degrees input  (False: radians in)
    alt : array-like float, optional
        altitude above the ellipsoid [meters]. Needs ``alts``.
    alts : sequence of float, optional
        altitudes of the points of the path [meters]. Needs ``alt``. Between points, altitude
        changes in proportion to ground distance.

    Results
    -------
    along : array-like float
        ground distance along the path from its first point to the nearest point [meters]. It is
        negative before the start, and more than ``path_length()`` after the end. With altitudes, this
        is the distance in three dimensions.
    cross : array-like float
        ground distance from the path, positive to the right and negative to the left [meters]
    up : array-like float
        height above the path [meters], where it is nearest on the ground. Only with altitudes.

    On the outer side of a turn, the nearest point is the corner for all directions between the
    perpendiculars of both legs. All those positions at the same distance have the same coordinates,
    so ``path2geodetic()`` gives only one of them.

    References
    ----------
    * Karney, C. F. F. (2013). Algorithms for geodesics. Journal of Geodesy 87, 43-55.
      https://doi.org/10.1007/s00190-012-0578-z
    """

    _both(alt, alts, "alt")
    point: Any = doubles(lat, lon, 0.0 if alt is None else alt)
    lat, lon = point[:2] if deg else (degrees(v) for v in point[:2])
    segments, starts, closed = _directed_segments(lats, lons, ell, deg, alts)

    if alts is not None:
        along, cross = _ground_path(lat, lon, segments, starts, closed, ell)
        profile = Profile(_segments(lats, lons, ell, deg), alts, ell)
        along, level = profile.from_ground(along)
        return unwrap_scalar(along, cross, point[2] - level)

    return _ground_path(lat, lon, segments, starts, closed, ell)


def _ground_path(lat, lon, segments: list, starts: list, closed: bool, ell) -> tuple:
    """Ground distances along a path and to its side, from degrees"""

    length = starts[-1]

    if getattr(lat, "ndim", 0):
        shape = lat.shape
        lat, lon = (numpy.ravel(v) for v in (lat, lon))
        near_lat, near_lon, dist, along = _nearest_arrays(lat, lon, segments, ell)
        if not closed:
            for segment, start, chosen in (
                (segments[0], 0.0, along <= 0),
                (segments[-1], starts[-2], along >= length),
            ):
                if not chosen.any():
                    continue
                found = _extended(lat[chosen], lon[chosen], segment, start, ell)
                near_lat[chosen], near_lon[chosen], dist[chosen], along[chosen] = found
        before, after = _directions(along, segments, starts, closed, ell)
        known = numpy.isfinite(along)
        side = numpy.full(along.shape, nan)
        _, toward, _ = geodesic_inverse(
            near_lat[known], near_lon[known], lat[known], lon[known], ell=ell
        )
        side[known] = _side(toward, before[known], after[known])
        # + 0.0 is for no negative zeros
        cross = numpy.where(side < 0, -dist, dist) + 0.0
        return along.reshape(shape), cross.reshape(shape)

    lat, lon = float(lat), float(lon)
    near_lat, near_lon, dist, along = _nearest_scalar(lat, lon, segments, ell)
    if not isfinite(along):
        return nan, nan
    if not closed and along <= 0:
        near_lat, near_lon, dist, along = _extended(lat, lon, segments[0], 0.0, ell)
    elif not closed and along >= length:
        near_lat, near_lon, dist, along = _extended(lat, lon, segments[-1], starts[-2], ell)
    before, after = _directions(along, segments, starts, closed, ell)
    _, toward, _ = geodesic_inverse(near_lat, near_lon, lat, lon, ell=ell)
    cross = -dist if _side(toward, before, after) < 0 else dist

    return float(along), float(cross) + 0.0


def path2geodetic(
    along: FloatLike,
    cross: FloatLike,
    lats,
    lons,
    ell: Ellipsoid | None = None,
    deg: bool = True,
    *,
    up: FloatLike | None = None,
    alts=None,
) -> tuple:
    """
    Distances along a path and to its side to geodetic coordinates

    The path is extended in a straight line (geodesic) before its start and after its end. If the
    path is closed, its last point being the same as its first, it is followed again instead.

    Parameters
    ----------
    along : array-like float
        ground distance along the path from its first point [meters]. It may be negative, or more
        than ``path_length()``. With altitudes, this is the distance in three dimensions.
    cross : array-like float
        ground distance from the path, positive to the right and negative to the left [meters]
    lats : sequence of float
        geodetic latitudes of the points of the path, at least two
    lons : sequence of float
        geodetic longitudes of the points of the path
    ell : Ellipsoid, optional
        reference ellipsoid
    deg : bool, optional
        degrees input/output  (False: radians in/out)
    up : array-like float, optional
        height above the path [meters]. Needs ``alts``.
    alts : sequence of float, optional
        altitudes of the points of the path [meters]. Needs ``up``. Between points, altitude
        changes in proportion to ground distance.

    Results
    -------
    lat : array-like float
        geodetic latitude
    lon : array-like float
        geodetic longitude
    alt : array-like float
        altitude above the ellipsoid [meters]. Only with ``alts``.

    The position is at a right angle to the path. Where the path turns, this is from its new
    direction. On the inner side of a turn, another part of the path may be nearer, and then
    ``geodetic2path()`` gives the distances for that part.

    References
    ----------
    * Karney, C. F. F. (2013). Algorithms for geodesics. Journal of Geodesy 87, 43-55.
      https://doi.org/10.1007/s00190-012-0578-z
    """

    _both(up, alts, "up")
    along, cross, above = doubles(along, cross, 0.0 if up is None else up)
    segments, starts, closed = _directed_segments(lats, lons, ell, deg, alts)
    if alts is not None:
        profile = Profile(_segments(lats, lons, ell, deg), alts, ell)
        if closed:
            along = along % profile.along[-1]  # type: ignore[operator]
        known = (along == along) & (cross == cross)
        piece, u, beyond = profile.from_along(_where(known, along, 0.0))
        lat, lon, azim, length, low, rise = piece
        lat, lon, heading = geodesic_direct(lat, lon, azim, u * length + beyond, ell=ell)
        lat, lon, _ = geodesic_direct(lat, lon, heading + 90, _where(known, cross, 0.0), ell=ell)
        if not deg:
            lat, lon = radians(lat), radians(lon)
        out = (lat, lon, low + u * rise + above)
        return unwrap_scalar(*(_where(known, v, nan) for v in out))

    if closed:
        along = along % starts[-1]  # type: ignore[operator]

    if getattr(along, "ndim", 0):
        i: Any = numpy.searchsorted(starts[1:-1], along, side="right")
        lat, lon, azim, start = (
            numpy.asarray(column)[i]
            for column in zip(*((*s[:2], s[4], t) for s, t in zip(segments, starts)))
        )
    else:
        along, cross = float(along), float(cross)  # type: ignore[arg-type]
        if not (isfinite(along) and isfinite(cross)):
            return nan, nan
        i = bisect_right(starts, along, 1, len(starts) - 1) - 1
        (lat, lon, _, _, azim, _), start = segments[i], starts[i]

    lat, lon, heading = geodesic_direct(lat, lon, azim, along - start, ell=ell)
    lat, lon, _ = geodesic_direct(lat, lon, heading + 90, cross, ell=ell)
    if not deg:
        lat, lon = radians(lat), radians(lon)

    return unwrap_scalar(lat, lon)


def _both(one, alts, name: str) -> None:
    if (one is None) != (alts is None):
        raise ValueError(f"{name} and alts have to be given together")


def _along_points(segments: list, alts, ell) -> list:
    """Distance in three dimensions to each point of a path"""

    profile = Profile(segments, alts, ell)
    along = [0.0]
    i = 0
    for segment, h1, h2 in zip(segments, alts, alts[1:]):
        # each segment is one or more pieces, or none if nothing changes
        if segment[5] > 0 or float(h1) != float(h2):
            i += pieces_of(segment[5])
        along.append(profile.along[i])

    return along


def _points_with_altitude(profile: Profile, along, deg: bool) -> tuple:
    good = (along >= -_ROUNDING) & (along <= profile.along[-1] + _ROUNDING)
    piece, u, _ = profile.from_along(_where(good, along, 0.0))
    lat, lon, azim, alt, *_ = position(piece, u, profile.ell)
    if not deg:
        lat, lon, azim = radians(lat), radians(lon), radians(azim)

    return unwrap_scalar(*(_where(good, v, nan) for v in (lat, lon, azim, alt)))


def _directed_segments(lats, lons, ell, deg: bool, alts=None) -> tuple:
    """Segments that have a direction, distance to the start of each and the end, if it is closed"""

    segments = [s for s in _segments(lats, lons, ell, deg) if s[5] > 0]
    if not segments:
        raise ValueError("all points of the path are the same, so it has no direction")

    starts = [0.0]
    for segment in segments:
        starts.append(starts[-1] + segment[5])
    (lat1, lon1), (lat2, lon2) = segments[0][:2], segments[-1][2:4]
    gap, _, _ = geodesic_inverse(lat1, lon1, lat2, lon2, ell=ell)

    if alts is not None:
        heights = altitudes(alts, len(list(lats)))
        gap = max(gap, abs(heights[-1] - heights[0]))

    return segments, starts, gap < _ROUNDING


def _extended(lat, lon, segment: tuple, start: float, ell) -> tuple:
    """Like path_nearest(), for the line through a segment"""

    lat1, lon1, _, _, azim, length = segment
    s = _foot(lat, lon, lat1, lon1, azim, length, ell)
    near_lat, near_lon, _ = geodesic_direct(lat1, lon1, azim, s, ell=ell)
    dist, _, _ = geodesic_inverse(near_lat, near_lon, lat, lon, ell=ell)

    return near_lat, near_lon, dist, start + s


def _directions(along, segments: list, starts: list, closed: bool, ell) -> tuple:
    """Azimuth of the path just before and just after a distance along it. Only corners differ."""

    last = len(segments) - 1
    out = []
    for shift in (-_ROUNDING, _ROUNDING):
        if hasattr(along, "shape"):
            i: Any = numpy.searchsorted(starts[1:-1], along + shift, side="right")
            if closed:
                i = numpy.where(along + shift < 0, last, i)
                i = numpy.where(along + shift >= starts[-1], 0, i)
            lat, lon, azim, length, start = (
                numpy.asarray(column)[i]
                for column in zip(*((*s[:2], *s[4:], t) for s, t in zip(segments, starts)))
            )
        else:
            i = bisect_right(starts, along + shift, 1, last + 1) - 1
            if closed and along + shift < 0:
                i = last
            elif closed and along + shift >= starts[-1]:
                i = 0
            (lat, lon, _, _, azim, length), start = segments[i], starts[i]
        s = along - start
        if closed:
            # the same place, one lap earlier or later
            s = _clip(s, length)
        _, _, heading = geodesic_direct(lat, lon, azim, s, ell=ell)
        out.append(heading)

    return out[0], out[1]


def _clip(s, length):
    if hasattr(s, "shape"):
        return numpy.clip(s, 0, length)
    return min(max(s, 0.0), length)


def _side(toward, before, after):
    """Positive if a direction is to the right of a path, from the mean direction of both legs"""

    return sin(radians(toward - before)) + sin(radians(toward - after))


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
