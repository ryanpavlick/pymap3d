"""
Areas bounded by geodesics: which points are inside, where a path enters and leaves, and how far away
it passes
"""

from __future__ import annotations

from math import inf, isnan, nan, pi

from ._profile import Profile, reach
from ._typing import FloatLike
from .crossings import (
    _SAME,
    _TOUCH,
    _cross,
    _dot,
    _mean_radius,
    _meet,
    _on_sphere,
    _where,
)
from .ecef import geodetic2ecef
from .ellipsoid import Ellipsoid, resolve_ellipsoid
from .karney import geodesic_area, geodesic_direct, geodesic_inverse
from .mathfun import atan2, cos, degrees, radians, sin, sqrt
from .paths import _segments, path_nearest, path_points
from .utils import match_shapes, sequence2array

try:
    import numpy
except ImportError:
    pass

__all__ = [
    "point_in_polygon",
    "path_in_polygon",
    "path_polygon_crossings",
    "path_polygon_distance",
]

# parts of a path that are shorter than this are neglected [meters]
_SHORT = 1e-3


def point_in_polygon(
    lat: FloatLike,
    lon: FloatLike,
    poly_lats,
    poly_lons,
    ell: Ellipsoid | None = None,
    deg: bool = True,
):
    """
    Whether points are inside a polygon whose edges are geodesics

    The polygon may contain a pole or cross the 180 degree meridian.

    Parameters
    ----------
    lat : array-like float
        geodetic latitude of the points
    lon : array-like float
        geodetic longitude of the points
    poly_lats : sequence of float
        geodetic latitudes of the corners of the polygon, at least three, in either direction. The first
        may be repeated at the end. NaN separates the rings of a polygon that has holes or several
        parts.
    poly_lons : sequence of float
        geodetic longitudes of the corners of the polygon
    ell : Ellipsoid, optional
        reference ellipsoid
    deg : bool, optional
        degrees input  (False: radians in)

    Results
    -------
    inside : bool, or array of bool
        True if the point is inside. False if it is NaN.

    The inside of a ring is the smaller of the two areas that it divides the Earth into. A point is
    inside the polygon if it's inside an odd number of rings. For a point exactly on an edge, the
    result may be either.

    Edges that follow a parallel of latitude, or are straight on a map, need points added along them.

    References
    ----------
    * Hormann, K. and Agathos, A. (2001). The point in polygon problem for arbitrary polygons.
      Computational Geometry 20(3), 131-144. https://doi.org/10.1016/S0925-7721(01)00012-8
    * Karney, C. F. F. (2013). Algorithms for geodesics. Journal of Geodesy 87, 43-55.
      https://doi.org/10.1007/s00190-012-0578-z
    """

    lat, lon = match_shapes(*sequence2array(lat, lon))
    if not deg:
        lat, lon = degrees(lat), degrees(lon)

    return _inside(lat, lon, _rings(poly_lats, poly_lons, deg), ell)


def path_in_polygon(
    lats,
    lons,
    poly_lats,
    poly_lons,
    ell: Ellipsoid | None = None,
    deg: bool = True,
    *,
    alts=None,
    floor: float | None = None,
    ceiling: float | None = None,
) -> tuple:
    """
    Parts of a path that are inside a polygon, where both are made of geodesics

    Parameters
    ----------
    lats : sequence of float
        geodetic latitudes of the points of the path, at least two
    lons : sequence of float
        geodetic longitudes of the points of the path
    poly_lats : sequence of float
        geodetic latitudes of the corners of the polygon, as for ``point_in_polygon()``
    poly_lons : sequence of float
        geodetic longitudes of the corners of the polygon
    ell : Ellipsoid, optional
        reference ellipsoid
    deg : bool, optional
        degrees input  (False: radians in)
    alts : sequence of float, optional
        altitudes of the points of the path above the ellipsoid [meters]. Between points, altitude
        changes in proportion to ground distance.
    floor : float, optional
        lowest altitude of the area [meters], which may be an airspace. No limit by default.
    ceiling : float, optional
        highest altitude of the area [meters]. No limit by default.

    Results
    -------
    start : array of float, or list if NumPy isn't available
        ground distance along the path to the start of each part that is inside [meters]
    stop : array of float, or list if NumPy isn't available
        ground distance along the path to the end of each part that is inside [meters]

    These are empty if the path is outside. ``path_points()`` gives the latitudes and longitudes of
    these distances. Parts shorter than 1 millimeter are neglected. For a part that follows an edge,
    the result may be either.

    With ``alts``, distances are in three dimensions, as given by ``path_length()`` with the same
    altitudes, and the path may also enter and leave through the floor and the ceiling. Those are at
    constant altitude above the ellipsoid. Altitude above the sea or the ground has to be converted.

    References
    ----------
    * Karney, C. F. F. (2024). Geodesic intersections. Journal of Surveying Engineering 150(3).
      https://doi.org/10.1061/JSUED2.SUENG-1483
    """

    rings = _rings(poly_lats, poly_lons, deg)
    start, stop, _ = _parts_with_altitude(lats, lons, rings, ell, deg, alts, floor, ceiling)

    return _array(start), _array(stop)


def path_polygon_crossings(
    lats,
    lons,
    poly_lats,
    poly_lons,
    ell: Ellipsoid | None = None,
    deg: bool = True,
    *,
    alts=None,
    floor: float | None = None,
    ceiling: float | None = None,
) -> tuple:
    """
    Where a path enters and leaves a polygon, where both are made of geodesics

    Parameters
    ----------
    lats : sequence of float
        geodetic latitudes of the points of the path, at least two
    lons : sequence of float
        geodetic longitudes of the points of the path
    poly_lats : sequence of float
        geodetic latitudes of the corners of the polygon, as for ``point_in_polygon()``
    poly_lons : sequence of float
        geodetic longitudes of the corners of the polygon
    ell : Ellipsoid, optional
        reference ellipsoid
    deg : bool, optional
        degrees input/output  (False: radians in/out)
    alts : sequence of float, optional
        altitudes of the points of the path above the ellipsoid [meters]. Between points, altitude
        changes in proportion to ground distance.
    floor : float, optional
        lowest altitude of the area [meters], which may be an airspace. No limit by default.
    ceiling : float, optional
        highest altitude of the area [meters]. No limit by default.

    Results
    -------
    lat : array of float, or list if NumPy isn't available
        geodetic latitude of each crossing, in the order of the path
    lon : array of float, or list if NumPy isn't available
        geodetic longitude of each crossing
    along : array of float, or list if NumPy isn't available
        ground distance along the path from its first point [meters]
    entering : array of bool, or list if NumPy isn't available
        True where the path enters the polygon, False where it leaves
    alt : array of float, or list if NumPy isn't available
        altitude of each crossing [meters]. Only with ``alts``.

    These are empty if the path doesn't cross an edge. It may still be inside all the way, which
    ``path_in_polygon()`` tells. Touching an edge or a corner is not a crossing.

    With ``alts``, distances are in three dimensions, as given by ``path_length()`` with the same
    altitudes, and crossings of the floor and the ceiling are included.

    References
    ----------
    * Karney, C. F. F. (2024). Geodesic intersections. Journal of Surveying Engineering 150(3).
      https://doi.org/10.1061/JSUED2.SUENG-1483
    """

    rings = _rings(poly_lats, poly_lons, deg)
    start, stop, length = _parts_with_altitude(lats, lons, rings, ell, deg, alts, floor, ceiling)

    found = [(s, True) for s in start if s > 0] + [(s, False) for s in stop if s < length]
    found.sort()
    along, entering = [s for s, _ in found], [e for _, e in found]
    points = [path_points(lats, lons, s, ell=ell, deg=deg, alts=alts) for s in along]

    out = (
        _array([float(p[0]) for p in points]),
        _array([float(p[1]) for p in points]),
        _array(along),
        _array(entering, bool),
    )
    if alts is None:
        return out

    return (*out, _array([float(p[3]) for p in points]))


def path_polygon_distance(
    lats, lons, poly_lats, poly_lons, ell: Ellipsoid | None = None, deg: bool = True
) -> tuple:
    """
    Shortest distance between a path and a polygon, where both are made of geodesics

    Parameters
    ----------
    lats : sequence of float
        geodetic latitudes of the points of the path, at least two
    lons : sequence of float
        geodetic longitudes of the points of the path
    poly_lats : sequence of float
        geodetic latitudes of the corners of the polygon, as for ``point_in_polygon()``
    poly_lons : sequence of float
        geodetic longitudes of the corners of the polygon
    ell : Ellipsoid, optional
        reference ellipsoid
    deg : bool, optional
        degrees input/output  (False: radians in/out)

    Results
    -------
    dist : float
        ground distance [meters]. Zero if any of the path is inside the polygon.
    lat : float
        geodetic latitude of the nearest point of the path, or of the first point inside
    lon : float
        geodetic longitude of the nearest point of the path
    poly_lat : float
        geodetic latitude of the nearest point of the polygon
    poly_lon : float
        geodetic longitude of the nearest point of the polygon

    For the distance of single points to the edge, use ``path_nearest()``.

    References
    ----------
    * Karney, C. F. F. (2013). Algorithms for geodesics. Journal of Geodesy 87, 43-55.
      https://doi.org/10.1007/s00190-012-0578-z
    """

    rings = _rings(poly_lats, poly_lons, deg)
    start, _, _ = _parts(lats, lons, rings, ell, deg)
    if start:
        lat, lon, _ = path_points(lats, lons, start[0], ell=ell, deg=deg)
        return 0.0, float(lat), float(lon), float(lat), float(lon)

    lats, lons = [float(v) for v in lats], [float(v) for v in lons]
    if not deg:
        lats, lons = [degrees(v) for v in lats], [degrees(v) for v in lons]

    # Geodesics get closer to each other on either side of a common perpendicular, so the shortest
    # distance between two that don't cross is at an end of one of them.
    best = (float("inf"), nan, nan, nan, nan)
    for ring in rings:
        for lat, lon, near_lat, near_lon, dist in _nearest(lats, lons, *ring, ell):
            best = min(best, (dist, lat, lon, near_lat, near_lon))
        for lat, lon, near_lat, near_lon, dist in _nearest(*ring, lats, lons, ell):
            best = min(best, (dist, near_lat, near_lon, lat, lon))

    return best if deg else (best[0], *(float(radians(v)) for v in best[1:]))


def _nearest(lats, lons, path_lats, path_lons, ell) -> list:
    """Each point, the nearest point of a path, and its distance"""

    try:
        found = path_nearest(
            numpy.asarray(lats), numpy.asarray(lons), path_lats, path_lons, ell=ell
        )
        columns = [v.tolist() for v in found[:3]]
    except NameError:
        columns = list(
            zip(
                *(path_nearest(a, b, path_lats, path_lons, ell=ell)[:3] for a, b in zip(lats, lons))
            )
        )

    return list(zip(lats, lons, *columns))


def _rings(lats, lons, deg: bool) -> list[tuple[list, list]]:
    """Closed rings of corners in degrees, from corners separated by NaN"""

    lats, lons = ([float(v) for v in values] for values in (lats, lons))
    if len(lats) != len(lons):
        raise ValueError("a polygon needs as many latitudes as longitudes")
    if not deg:
        lats, lons = [degrees(v) for v in lats], [degrees(v) for v in lons]

    rings: list = [[]]
    for point in zip(lats, lons):
        if isnan(point[0]) != isnan(point[1]):
            raise ValueError("NaN separates rings, so latitude and longitude must both be NaN")
        if isnan(point[0]):
            rings.append([])
        # a repeated corner doesn't make an edge
        elif not rings[-1] or point != rings[-1][-1]:
            rings[-1].append(point)

    closed = []
    for ring in rings:
        if not ring:
            continue
        if ring[0] == ring[-1]:
            ring.pop()
        if len(ring) < 3:
            raise ValueError("a polygon needs at least three different corners")
        ring.append(ring[0])
        closed.append(([p[0] for p in ring], [p[1] for p in ring]))
    if not closed:
        raise ValueError("a polygon needs at least three different corners")

    return closed


def _inside(lat, lon, rings: list[tuple[list, list]], ell):
    """Whether points, in degrees, are inside an odd number of rings"""

    if not getattr(lat, "ndim", 0):
        lat, lon = float(lat), float(lon)
        if isnan(lat) or isnan(lon):
            return False
        return sum(_winds_around(lat, lon, *ring, ell) for ring in rings) % 2 == 1

    inside = numpy.zeros(lat.size, dtype=bool)
    flat_lat, flat_lon = lat.ravel(), lon.ravel()
    known = numpy.flatnonzero(numpy.isfinite(flat_lat) & numpy.isfinite(flat_lon))
    for ring in rings:
        # limit the use of memory
        step = max(1, 1_000_000 // len(ring[0]))
        for first in range(0, known.size, step):
            i = known[first : first + step]
            inside[i] ^= _winds_around(flat_lat[i], flat_lon[i], *ring, ell)

    return inside.reshape(lat.shape)


def _winds_around(lat, lon, lats, lons, ell):
    """
    Whether the azimuth to a point that moves along a ring makes a full turn

    Seen from a point inside, it turns in the direction of the ring. Seen from the opposite side of the
    Earth, it turns the other way.
    """

    area, _ = geodesic_area(lats[:-1], lons[:-1], ell=ell)
    if area == 0:
        return lat != lat

    if not getattr(lat, "ndim", 0):
        azimuth = [geodesic_inverse(lat, lon, a, b, ell=ell)[1] for a, b in zip(lats, lons)]
        turn = sum((b - a + 180) % 360 - 180 for a, b in zip(azimuth, azimuth[1:]))
        return round(turn / 360) * area < 0

    lats, lons = numpy.asarray(lats), numpy.asarray(lons)
    turns, unsure = _turns_on_sphere(lat, lon, lats, lons, resolve_ellipsoid(ell))
    inside = turns * area > 0
    if unsure.any():
        _, azimuths, _ = geodesic_inverse(
            lat[unsure][:, None], lon[unsure][:, None], lats, lons, ell=ell
        )
        change = (numpy.diff(azimuths, axis=1) + 180) % 360 - 180
        inside[unsure] = numpy.rint(change.sum(axis=1) / 360) * area < 0

    return inside


def _turns_on_sphere(lat, lon, lats, lons, ell: Ellipsoid) -> tuple:
    """
    Number of counterclockwise turns of a ring of great circles around points, and where that may
    differ from a ring of geodesics

    The corners are at the same parametric latitudes. This is much faster than geodesics.
    """

    points = numpy.stack(_on_sphere(lat, lon, 0.0 * lat, ell)[0], axis=-1)
    corners = numpy.stack(_on_sphere(lats, lons, 0.0 * lats, ell)[0], axis=-1)
    first, second = corners[:-1], corners[1:]

    normal = numpy.cross(first, second)
    size = numpy.linalg.norm(normal, axis=1)
    length = numpy.arctan2(size, (first * second).sum(axis=1))

    along = points @ corners.T
    volume = points @ normal.T
    turn = numpy.arctan2(volume, (first * second).sum(axis=1) - along[:, :-1] * along[:, 1:])
    turns = numpy.rint(turn.sum(axis=1) / (2 * pi))

    # a geodesic is this near to the great circle, unless it goes almost half way around the Earth
    margin = 2 * abs(ell.flattening) * length + 1e-9
    middle = first + second
    middle /= numpy.maximum(numpy.linalg.norm(middle, axis=1), 1e-9)[:, None]
    # opposite points are unsure too, because the turns are in the other direction there
    near = (abs(volume) <= margin * size) & (
        abs(points @ middle.T) >= numpy.cos(numpy.minimum(length / 2 + 2 * margin, pi / 2))
    )
    unsure = near.any(axis=1) | (length > 2.6).any()

    return turns, unsure


def _parts(lats, lons, rings: list[tuple[list, list]], ell, deg: bool) -> tuple:
    """Distances along a path to the start and end of the parts inside, and its length"""

    path = _segments(lats, lons, ell, deg)
    length = float(sum(s[5] for s in path))
    if length == 0:
        raise ValueError("a path needs at least two different points")
    edges = [edge for ring in rings for edge in _segments(*ring, ell, True)]

    # Divide the path where it meets an edge, and find which parts are inside from their middle. So
    # it doesn't matter if a crossing at a corner is found for none, one or both of its edges, except
    # that the path has to be divided there.
    breaks = [0.0]
    for s in sorted(_crossings(path, edges, resolve_ellipsoid(ell))):
        if s - breaks[-1] > _SHORT and length - s > _SHORT:
            breaks.append(s)
    breaks.append(length)

    middles = [(a + b) / 2 for a, b in zip(breaks, breaks[1:])]
    try:
        lat, lon, _ = path_points(lats, lons, numpy.asarray(middles), ell=ell, deg=deg)
    except NameError:
        lat, lon, _ = zip(*(path_points(lats, lons, s, ell=ell, deg=deg) for s in middles))
        inside = [
            _inside(*((a, b) if deg else (degrees(a), degrees(b))), rings, ell)
            for a, b in zip(lat, lon)
        ]
    else:
        inside = _inside(lat if deg else degrees(lat), lon if deg else degrees(lon), rings, ell)

    start: list = []
    stop: list = []
    for a, b, is_inside in zip(breaks, breaks[1:], inside):
        if not is_inside:
            continue
        if stop and stop[-1] == a:
            stop[-1] = b
        else:
            start.append(a)
            stop.append(b)

    return start, stop, length


def _parts_with_altitude(
    lats, lons, rings: list[tuple[list, list]], ell, deg: bool, alts, floor, ceiling
) -> tuple:
    """The same as _parts(), between two altitudes and with distances in three dimensions"""

    if alts is None:
        if floor is not None or ceiling is not None:
            raise ValueError("floor and ceiling need alts")
        return _parts(lats, lons, rings, ell, deg)
    floor = -inf if floor is None else float(floor)
    ceiling = inf if ceiling is None else float(ceiling)
    if not floor < ceiling:
        raise ValueError("the ceiling has to be above the floor")

    segments = _segments(lats, lons, ell, deg)
    path = Profile(segments, alts, ell)
    if path.along[-1] == 0:
        raise ValueError("a path needs at least two different points")
    if path.ground[-1] > 0:
        parts = list(zip(*_parts(lats, lons, rings, ell, deg)[:2]))
    else:
        parts = [(0.0, 0.0)] if _inside(segments[0][0], segments[0][1], rings, ell) else []

    found: list = []
    for piece, ground, along, end in zip(path.pieces, path.ground, path.along, path.along[1:]):
        length, low, rise = piece[3:]
        # fractions of the piece at which it's between the altitudes
        u1, u2 = 0.0, 1.0
        if rise == 0:
            if not floor <= low <= ceiling:
                continue
        else:
            limits = sorted(((floor - low) / rise, (ceiling - low) / rise))
            u1, u2 = max(u1, limits[0]), min(u2, limits[1])
        for a, b in parts:
            if length > 0:
                v1, v2 = max(u1, (a - ground) / length), min(u2, (b - ground) / length)
            elif a <= ground <= b:
                v1, v2 = u1, u2
            else:
                continue
            if v1 < v2:
                found.append(
                    tuple(along + float(reach(piece, v, ell)) if v < 1 else end for v in (v1, v2))
                )

    # parts of neighboring pieces belong together, and the ends of the path are exact
    start: list = []
    stop: list = []
    for a, b in found:
        if stop and a - stop[-1] < _SHORT:
            stop[-1] = b
        else:
            start.append(a)
            stop.append(b)
    length = path.along[-1]
    kept = [(a, b) for a, b in zip(start, stop) if b - a > _SHORT]
    start = [a if a > _SHORT else 0.0 for a, _ in kept]
    stop = [b if b < length - _SHORT else length for _, b in kept]

    return start, stop, length


def _crossings(path: list, edges: list, ell: Ellipsoid) -> list:
    """Distances along a path to where it meets any of the edges"""

    radius = _mean_radius(ell)
    found: list = []
    start = 0.0
    try:
        columns = [numpy.asarray(v) for v in zip(*(e for e in edges if e[5] > 0))]
        groups = None
    except NameError:
        groups = [e for e in edges if e[5] > 0]

    if groups is None:
        middles = _middle(columns[0], columns[1], columns[4], columns[5], ell)
    else:
        edge_middles = [_middle(e[0], e[1], e[4], e[5], ell) for e in groups]

    for lat, lon, _, _, azim, length in path:
        if length == 0:
            continue
        here = _middle(lat, lon, azim, length, ell)

        if groups is None:
            # farther apart than this, they can't meet
            apart = sqrt(sum((a - b) ** 2 for a, b in zip(middles, here)))
            near = apart <= (columns[5] + length) / 2 * (1 + 1e-9) + 1e-3
            if near.any():
                lat2, lon2, azim2, length2 = (columns[i][near] for i in (0, 1, 4, 5))
                s, good = _cross_edges(
                    lat, lon, azim, length, lat2, lon2, azim2, length2, ell, radius
                )
                found.extend((start + s[good]).tolist())
        else:
            for edge, there in zip(groups, edge_middles):
                apart = sqrt(sum((a - b) ** 2 for a, b in zip(there, here)))
                if apart <= (edge[5] + length) / 2 * (1 + 1e-9) + 1e-3:
                    s, good = _cross_edges(
                        lat, lon, azim, length, edge[0], edge[1], edge[4], edge[5], ell, radius
                    )
                    if good:
                        found.append(start + s)
        start += length

    return found


def _cross_edges(lat1, lon1, azim1, length1, lat2, lon2, azim2, length2, ell, radius) -> tuple:
    """Distance along a segment to where it meets each edge, and whether it does"""

    if getattr(lat2, "ndim", 0):
        lat1, lon1, azim1 = (numpy.full(lat2.shape, v) for v in (lat1, lon1, azim1))

    # start from great circles, at the crossing that is nearer to the middle of the segment
    p1, d1 = _on_sphere(lat1, lon1, azim1, ell)
    p2, d2 = _on_sphere(lat2, lon2, azim2, ell)
    x = _cross(_cross(p1, d1), _cross(p2, d2))
    half = length1 / 2 / radius
    sign = _where(cos(half) * _dot(x, p1) + sin(half) * _dot(x, d1) < 0, -1.0, 1.0)
    s1 = radius * atan2(sign * _dot(x, d1), sign * _dot(x, p1))
    s2 = radius * atan2(sign * _dot(x, d2), sign * _dot(x, p2))

    s1, s2, apart, angle = _meet(lat1, lon1, azim1, s1, lat2, lon2, azim2, s2, ell)
    good = (
        (apart < _TOUCH)
        & (abs(sin(angle)) > _SAME)
        & (s1 >= -_TOUCH)
        & (s1 <= length1 + _TOUCH)
        & (s2 >= -_TOUCH)
        & (s2 <= length2 + _TOUCH)
    )

    return s1, good


def _middle(lat, lon, azim, length, ell) -> tuple:
    """ECEF coordinates of the middle of a geodesic"""

    lat, lon, _ = geodesic_direct(lat, lon, azim, length / 2, ell=ell)
    return geodetic2ecef(lat, lon, 0.0 * lat, ell)


def _array(values: list, dtype=float):
    try:
        return numpy.asarray(values, dtype=dtype)
    except NameError:
        return values
