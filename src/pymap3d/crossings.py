"""Where geodesics and circles on the ellipsoid cross. These use Karney's geodesics."""

from __future__ import annotations

from math import nan, pi
from typing import Any

from ._typing import FloatLike
from .ellipsoid import Ellipsoid, resolve_ellipsoid
from .karney import geodesic_direct, geodesic_inverse
from .mathfun import atan2, cos, degrees, hypot, radians, sin, sqrt
from .paths import _foot
from .utils import match_shapes, sequence2array

try:
    import numpy
except ImportError:
    pass

__all__ = ["gcxgc", "gcxsc", "scxsc"]

# a circle that misses by less than this touches, because of rounding [meters]
_TOUCH = 1e-6
# a point that misses by more than this isn't a crossing [meters]
_WRONG = 1e-3
# rounding of distances [meters]
_CLOSE = 1e-8
# geodesics at a smaller angle than this are the same geodesic [radians]
_SAME = 1e-8


def gcxgc(
    lat1: FloatLike,
    lon1: FloatLike,
    azim1: FloatLike,
    lat2: FloatLike,
    lon2: FloatLike,
    azim2: FloatLike,
    ell: Ellipsoid | None = None,
    deg: bool = True,
) -> tuple:
    """
    Where two geodesics cross, each given by a point and an azimuth

    like Matlab gcxgc(), except that this is on the ellipsoid

    Parameters
    ----------
    lat1 : array-like float
        geodetic latitude of a point of the first geodesic
    lon1 : array-like float
        geodetic longitude of a point of the first geodesic
    azim1 : array-like float
        azimuth of the first geodesic there, clockwise from north
    lat2 : array-like float
        geodetic latitude of a point of the second geodesic
    lon2 : array-like float
        geodetic longitude of a point of the second geodesic
    azim2 : array-like float
        azimuth of the second geodesic there, clockwise from north
    ell : Ellipsoid, optional
        reference ellipsoid
    deg : bool, optional
        degrees input/output  (False: radians in/out)

    Results
    -------
    lat : array of float, or list if NumPy isn't available
        geodetic latitudes of the two crossings
    lon : array of float, or list if NumPy isn't available
        geodetic longitudes of the two crossings

    The first crossing is the nearer to the two points, by the sum of the distances. The other is on
    the opposite side of the Earth. Both directions of the geodesics are included, up to about half
    way around the Earth. ``geodesic_inverse()`` gives the azimuth of a geodesic between two points.

    Values are NaN if both are the same geodesic. The first dimension of the results is the
    crossing.

    References
    ----------
    * Karney, C. F. F. (2024). Geodesic intersections. Journal of Surveying Engineering 150(3).
      https://doi.org/10.1061/JSUED2.SUENG-1483
    """

    lat1, lon1, azim1, lat2, lon2, azim2 = _inputs(deg, (lat1, lon1, azim1, lat2, lon2, azim2))
    ell = resolve_ellipsoid(ell)
    known = _finite(lat1 + lon1 + azim1 + lat2 + lon2 + azim2)
    lat1, lon1, azim1, lat2, lon2, azim2 = (
        _where(known, v, 0.0) for v in (lat1, lon1, azim1, lat2, lon2, azim2)
    )

    # start from great circles through the same parametric latitudes, which have the same azimuths
    p1, d1 = _on_sphere(lat1, lon1, azim1, ell)
    p2, d2 = _on_sphere(lat2, lon2, azim2, ell)
    x = _cross(_cross(p1, d1), _cross(p2, d2))

    radius = _mean_radius(ell)
    found = []
    for sign in (1, -1):
        s1 = radius * atan2(sign * _dot(x, d1), sign * _dot(x, p1))
        s2 = radius * atan2(sign * _dot(x, d2), sign * _dot(x, p2))
        s1, s2, apart, angle = _meet(lat1, lon1, azim1, s1, lat2, lon2, azim2, s2, ell)

        lat, lon, _ = geodesic_direct(lat1, lon1, azim1, s1, ell=ell)
        good = known & (apart < _TOUCH) & (abs(sin(angle)) > _SAME)
        found.append((_where(good, lat, nan), _where(good, lon, nan), abs(s1) + abs(s2)))

    (lat_a, lon_a, sum_a), (lat_b, lon_b, sum_b) = found
    swap = sum_b < sum_a

    first = _where(swap, lat_b, lat_a), _where(swap, lon_b, lon_a)
    second = _where(swap, lat_a, lat_b), _where(swap, lon_a, lon_b)

    return _pair([first, second], deg)


def gcxsc(
    lat1: FloatLike,
    lon1: FloatLike,
    azim1: FloatLike,
    lat2: FloatLike,
    lon2: FloatLike,
    rng2: FloatLike,
    ell: Ellipsoid | None = None,
    deg: bool = True,
) -> tuple:
    """
    Where a geodesic crosses a small circle: all points at the same ground distance from a center

    like Matlab gcxsc(), except that this is on the ellipsoid, and the radius is in meters

    Parameters
    ----------
    lat1 : array-like float
        geodetic latitude of a point of the geodesic
    lon1 : array-like float
        geodetic longitude of a point of the geodesic
    azim1 : array-like float
        azimuth of the geodesic there, clockwise from north
    lat2 : array-like float
        geodetic latitude of the center of the circle
    lon2 : array-like float
        geodetic longitude of the center of the circle
    rng2 : array-like float
        radius of the circle: ground distance from its center [meters]
    ell : Ellipsoid, optional
        reference ellipsoid
    deg : bool, optional
        degrees input/output  (False: radians in/out)

    Results
    -------
    lat : array of float, or list if NumPy isn't available
        geodetic latitudes of the two crossings
    lon : array of float, or list if NumPy isn't available
        geodetic longitudes of the two crossings

    In the direction of the azimuth, the geodesic enters the circle at the first crossing and leaves
    at the second. They may be behind the point given. Both are the same if the geodesic touches the
    circle.

    Values are NaN if they don't meet within about half way around the Earth in either direction, or
    the radius is more than that. The first dimension of the results is the crossing.

    The circle and geodesic are found on a sphere first, then improved on the ellipsoid by
    iteration.

    References
    ----------
    * Karney, C. F. F. (2013). Algorithms for geodesics. Journal of Geodesy 87, 43-55.
      https://doi.org/10.1007/s00190-012-0578-z
    """

    lat1, lon1, azim1, lat2, lon2, rng2 = _inputs(deg, (lat1, lon1, azim1, lat2, lon2), (rng2,))
    ell = resolve_ellipsoid(ell)
    half = pi * ell.semiminor_axis
    known = _finite(lat1 + lon1 + azim1 + lat2 + lon2 + rng2) & (rng2 >= 0) & (rng2 <= half)
    lat1, lon1, azim1, lat2, lon2, rng2 = (
        _where(known, v, 0.0) for v in (lat1, lon1, azim1, lat2, lon2, rng2)
    )

    nearest = _foot(lat2, lon2, lat1, lon1, azim1, 0.0 * lat1, ell)
    radius = _mean_radius(ell)

    case = lat1, lon1, azim1, lat2, lon2, rng2

    def miss(s, lat1, lon1, azim1, lat2, lon2, rng2):
        """How far outside the circle, and how fast that changes along the geodesic"""
        lat, lon, heading = geodesic_direct(lat1, lon1, azim1, s, ell=ell)
        dist, toward, _ = geodesic_inverse(lat, lon, lat2, lon2, ell=ell)
        return dist - rng2, -cos(radians(toward - heading)), lat, lon

    def crossing(nearest, side):
        # right triangle on a sphere
        away = (miss(nearest, *case)[0] + rng2) / radius
        guess = radius * _acos(cos(rng2 / radius), cos(away))
        width = side * _farthest(miss, case, nearest, side * half)
        return _search(miss, case, nearest, width, side * guess, 1.0)

    # A geodesic doesn't come back to the same point after going around the Earth. If a crossing is
    # over half way around, use the one from the other direction instead.
    around = nearest - _where(nearest < 0, -2.0, 2.0) * half
    other = _foot(lat2, lon2, lat1, lon1, azim1, 2 * around, ell)

    found = []
    for side in (-1, 1):
        lat, lon, good, s = crossing(nearest, side)
        lat_b, lon_b, good_b, s_b = crossing(other, side)
        nearer = good_b & (_where(good, abs(s_b) < abs(s), True))
        s = _where(nearer, s_b, s)
        found.append((_where(nearer, lat_b, lat), _where(nearer, lon_b, lon), good | good_b, s))

    # half way around the equator is longer than half way around the poles
    reached = (abs(found[0][3]) <= 1.005 * half) | (abs(found[1][3]) <= 1.005 * half)
    good = known & found[0][2] & found[1][2] & reached
    pair = [(_where(good, lat, nan), _where(good, lon, nan)) for lat, lon, _, _ in found]

    return _pair(pair, deg)


def scxsc(
    lat1: FloatLike,
    lon1: FloatLike,
    rng1: FloatLike,
    lat2: FloatLike,
    lon2: FloatLike,
    rng2: FloatLike,
    ell: Ellipsoid | None = None,
    deg: bool = True,
) -> tuple:
    """
    Where two small circles cross: the points at known ground distances from two places

    like Matlab scxsc(), except that this is on the ellipsoid, and each radius is in meters

    Parameters
    ----------
    lat1 : array-like float
        geodetic latitude of the center of the first circle
    lon1 : array-like float
        geodetic longitude of the center of the first circle
    rng1 : array-like float
        radius of the first circle: ground distance from its center [meters]
    lat2 : array-like float
        geodetic latitude of the center of the second circle
    lon2 : array-like float
        geodetic longitude of the center of the second circle
    rng2 : array-like float
        radius of the second circle: ground distance from its center [meters]
    ell : Ellipsoid, optional
        reference ellipsoid
    deg : bool, optional
        degrees input/output  (False: radians in/out)

    Results
    -------
    lat : array of float, or list if NumPy isn't available
        geodetic latitudes of the two crossings
    lon : array of float, or list if NumPy isn't available
        geodetic longitudes of the two crossings

    Looking from the first center to the second, the first crossing is on the left and the second is
    on the right. Both are the same if the circles touch.

    Values are NaN if the circles don't meet or have the same center, or a radius is over half way
    around the Earth. The first dimension of the results is the crossing.

    The crossings are found on a sphere first, then improved on the ellipsoid by iteration.

    References
    ----------
    * Karney, C. F. F. (2024). Geodesic intersections. Journal of Surveying Engineering 150(3).
      https://doi.org/10.1061/JSUED2.SUENG-1483
    * Karney, C. F. F. (2013). Algorithms for geodesics. Journal of Geodesy 87, 43-55.
      https://doi.org/10.1007/s00190-012-0578-z
    """

    lat1, lon1, lat2, lon2, rng1, rng2 = _inputs(deg, (lat1, lon1, lat2, lon2), (rng1, rng2))
    ell = resolve_ellipsoid(ell)
    half = pi * ell.semiminor_axis
    known = _finite(lat1 + lon1 + lat2 + lon2 + rng1 + rng2)
    known = known & (rng1 >= 0) & (rng1 <= half) & (rng2 >= 0) & (rng2 <= half)
    lat1, lon1, lat2, lon2, rng1, rng2 = (
        _where(known, v, 0.0) for v in (lat1, lon1, lat2, lon2, rng1, rng2)
    )

    # Search around the smaller circle if the other goes almost to the opposite side, where the
    # distance from it may not change steadily along the circle
    swap = (rng1 > rng2) & (rng1 > 0.9 * half)
    lat1, lat2 = _where(swap, lat2, lat1), _where(swap, lat1, lat2)
    lon1, lon2 = _where(swap, lon2, lon1), _where(swap, lon1, lon2)
    rng1, rng2 = _where(swap, rng2, rng1), _where(swap, rng1, rng2)

    between, azim, _ = geodesic_inverse(lat1, lon1, lat2, lon2, ell=ell)
    known = known & (between > _TOUCH)
    radius = _mean_radius(ell)
    # meters around the first circle per degree of azimuth
    scale: Any = abs(sin(rng1 / radius))
    scale = scale * radius * pi / 180

    case = lat1, lon1, azim, rng1, lat2, lon2, rng2, scale

    def miss(turn, lat1, lon1, azim, rng1, lat2, lon2, rng2, scale):
        """How far outside the second circle, and how fast that changes around the first"""
        lat, lon, heading = geodesic_direct(lat1, lon1, azim + turn, rng1, ell=ell)
        dist, toward, _ = geodesic_inverse(lat, lon, lat2, lon2, ell=ell)
        return dist - rng2, -scale * sin(radians(toward - heading)), lat, lon

    # triangle on a sphere with these three sides
    a, b, c = rng1 / radius, rng2 / radius, between / radius
    guess = degrees(_acos(cos(b) - cos(a) * cos(c), sin(a) * sin(c)))

    found = []
    for side in (-1, 1):
        lat, lon, good, _ = _search(miss, case, 0.0 * between, side * 180.0, side * guess, scale)
        good = good & known
        found.append((_where(good, lat, nan), _where(good, lon, nan)))

    # left and right are the other way around when looking from the second center
    first = tuple(_where(swap, b, a) for a, b in zip(*found))
    second = tuple(_where(swap, a, b) for a, b in zip(*found))

    return _pair([first, second], deg)


def _meet(lat1, lon1, azim1, s1, lat2, lon2, azim2, s2, ell: Ellipsoid) -> tuple:
    """
    Distances along two geodesics to where they cross, the distance left, and the angle between them

    Each iteration solves a triangle on a sphere between the points reached so far. This is the
    method of C. F. F. Karney, "Geodesic intersections", 2024.
    """

    radius = _mean_radius(ell)
    for _ in range(30):
        la1, lo1, head1 = geodesic_direct(lat1, lon1, azim1, s1, ell=ell)
        la2, lo2, head2 = geodesic_direct(lat2, lon2, azim2, s2, ell=ell)
        apart, line1, line2 = geodesic_inverse(la1, lo1, la2, lo2, ell=ell)
        # very close to where they cross, this is the angle there
        angle = radians(head1 - line1) - radians(head2 - line2)
        sin1, cos1 = sin(radians(head1 - line1)), cos(radians(head1 - line1))
        sin2, cos2 = sin(radians(head2 - line2)), cos(radians(head2 - line2))
        z = apart / radius
        x1, y1 = sin1 * cos2 - cos1 * sin2 * cos(z), -sin2 * sin(z)
        x2, y2 = sin1 * cos2 * cos(z) - cos1 * sin2, -sin1 * sin(z)
        # the nearer of the two crossings on the sphere
        sign = _where(x1 + x2 < 0, -1.0, 1.0)
        s1 = s1 + radius * atan2(sign * y1, sign * x1)
        s2 = s2 + radius * atan2(sign * y2, sign * x2)
        if _largest(apart) < _TOUCH:
            break

    return s1, s2, apart, angle


def _farthest(miss, case: tuple, start, width):
    """
    How far from start, along a geodesic, it's farthest from the center of a circle

    That is at about half way around the Earth, which is enough to know unless the circle is so
    large that it reaches there.
    """

    def solve(start, width, *case):
        low, high = 0.5 * width, 1.5 * width
        sign = _where(width > 0, 1.0, -1.0)
        for _ in range(35):
            middle = (low + high) / 2
            rising = sign * miss(start + middle, *case)[1] > 0
            low, high = _where(rising, middle, low), _where(rising, high, middle)
        return (abs(low),)

    width = width + 0.0 * start
    near = miss(start + width, *case)[0] < 0

    return _only(near, solve, (abs(width),), start, width, *case)[0]


def _search(miss, case: tuple, start, width, guess, scale) -> tuple:
    """
    Point of a circle between start, where it's nearest, and start + width, where it's farthest

    Scale is meters per unit.
    """

    at_start = miss(start, *case)[0]
    at_end = miss(start + width, *case)[0]
    good = (at_start <= _TOUCH) & (at_end >= -_TOUCH)
    # touching, other than by crossing at a very small angle
    touch_start = good & (at_start >= 0)
    touch_end = good & (at_end <= 0) & (at_start < 0)
    cross = good & (at_start < 0) & (at_end > 0)

    def improve(x, inside, outside, scale, *case):
        """Newton's method, or bisection if that leaves the interval"""
        value, slope, _, _ = miss(x, *case)
        inside, outside = _where(value <= 0, x, inside), _where(value <= 0, outside, x)
        new = x - value / _where(slope == 0, 1.0, slope)
        between = ((new - inside) * (new - outside) < 0) & (slope != 0)
        new = _where(between, new, (inside + outside) / 2)
        new = _where(abs(value) > _CLOSE, new, x)
        return new, inside, outside, abs(new - x) * scale

    scale = scale + 0.0 * start
    x = _where(touch_start, start, _where(touch_end, start + width, start + guess))
    inside, outside, moved = start, start + width, _where(cross, 1.0, 0.0)
    for _ in range(60):
        active = moved > _CLOSE
        if not _largest(1.0 * active):
            break
        x, inside, outside, moved = _only(
            active, improve, (x, inside, outside, moved), x, inside, outside, scale, *case
        )

    value, _, lat, lon = miss(x, *case)

    return lat, lon, good & (abs(value) < _WRONG), x


def _only(chosen, func, otherwise: tuple, *args) -> tuple:
    """Results of func for the chosen elements, and the values given for the others"""

    if not getattr(chosen, "ndim", 0):
        return func(*args) if chosen else otherwise
    if not chosen.any():
        return otherwise

    out = tuple(numpy.array(v) for v in otherwise)
    for v, new in zip(out, func(*(a[chosen] for a in args))):
        v[chosen] = new

    return out


def _inputs(deg: bool, angles: tuple, lengths: tuple = ()) -> tuple:
    """Floats or arrays of the same shape, with angles in degrees"""

    values = match_shapes(*sequence2array(*angles, *lengths))
    if not getattr(values[0], "ndim", 0):
        values = tuple(float(v) for v in values)
    if deg:
        return values

    n = len(angles)
    return *(degrees(v) for v in values[:n]), *values[n:]


def _pair(points: list, deg: bool) -> tuple:
    """Latitudes and longitudes of both crossings"""

    if not deg:
        points = [tuple(radians(v) for v in point) for point in points]
    try:
        return tuple(numpy.stack(v) for v in zip(*points))
    except NameError:
        return tuple(list(v) for v in zip(*points))


def _mean_radius(ell: Ellipsoid) -> float:
    return (2 * ell.semimajor_axis + ell.semiminor_axis) / 3


def _on_sphere(lat, lon, azim, ell: Ellipsoid) -> tuple:
    """Unit vectors of a point at its parametric latitude, and of a direction there"""

    lat, lon, azim = radians(lat), radians(lon), radians(azim)
    across, up = ell.semimajor_axis * cos(lat), ell.semiminor_axis * sin(lat)
    size = hypot(across, up)
    across, up = across / size, up / size

    north, east = cos(azim), sin(azim)
    point = (across * cos(lon), across * sin(lon), up)
    direction = (
        -up * cos(lon) * north - sin(lon) * east,
        -up * sin(lon) * north + cos(lon) * east,
        across * north,
    )
    return point, direction


def _cross(a: tuple, b: tuple) -> tuple:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _dot(a: tuple, b: tuple):
    return sum(x * y for x, y in zip(a, b))


def _acos(x, size):
    """acos(x / size), limited to where that exists"""

    x, size = _where(size < 0, -x, x), abs(size)
    square = (size - x) * (size + x)
    return atan2(sqrt(_where(square > 0, square, 0.0)), x)


def _where(condition, yes, no):
    if getattr(condition, "ndim", 0):
        return numpy.where(condition, yes, no)
    return yes if condition else no


def _finite(value):
    return abs(value) < float("inf")


def _largest(value) -> float:
    return value.max(initial=0.0) if getattr(value, "ndim", 0) else value
