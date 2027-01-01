"""Lines of sight: where they meet or reflect off the ellipsoid, the horizon, what is hidden"""

from __future__ import annotations

from math import nan, pi

from ._typing import FloatLike
from .aer import aer2enu
from .ecef import ecef2geodetic, enu2uvw, geodetic2ecef
from .ellipsoid import Ellipsoid, resolve_ellipsoid
from .frames import _cross, _enu2ecef_rotation
from .mathfun import atan2, cos, radians, sin, sqrt
from .rcurve import meridian, transverse
from .utils import match_shapes, sequence2array, unwrap_scalar

try:
    from numpy import where as _numpy_where
except ImportError:
    pass

__all__ = [
    "lookAtSpheroid",
    "ray_intersection",
    "line_of_sight",
    "horizon",
    "tangent_point",
    "reflection_point",
]

# A point this close to the surface is on it, to allow for rounding. Relative to the radius squared:
# about 0.3 micrometers for Earth.
_ON_SURFACE = 1e-13


def lookAtSpheroid(
    lat0,
    lon0,
    h0,
    az,
    tilt,
    ell: Ellipsoid | None = None,
    deg: bool = True,
    atmosphere: str | tuple[float, float] | None = None,
) -> tuple:
    """
    Calculates line-of-sight intersection with Earth (or other ellipsoid) surface from above surface / orbit

    Parameters
    ----------

    lat0 : float
           observer geodetic latitude
    lon0 : float
           observer geodetic longitude
    h0 : float
        observer altitude (meters)  Must be non-negative since this function doesn't consider terrain
    az : float
        azimuth angle of line-of-sight, clockwise from North
    tilt : float
        tilt angle of line-of-sight with respect to local vertical (nadir = 0)
    ell : Ellipsoid, optional
          reference ellipsoid
    deg : bool, optional
          degrees input/output  (False: radians in/out)
    atmosphere : str or tuple, optional
          include refraction, which bends the line toward the ground: "optical" for visible light,
          "radio" for radio and microwaves, or a tuple of the refractivity (refractive index - 1) at
          zero altitude and its scale height (meters). Neglected if not given.

    Results
    -------

    lat : float
           geodetic latitude where the line-of-sight intersects with the Earth ellipsoid
    lon : float
           geodetic longitude where the line-of-sight intersects with the Earth ellipsoid
    d : float
        slant range (meters) from starting point to intersect point, in a straight line

    Values will be NaN if the line of sight does not intersect. For an observer on the surface, looking
    down, the result is the observer's own position.

    Algorithm based on https://medium.com/@stephenhartzell/satellite-line-of-sight-intersection-with-earth-d786b4a6a9b6 Stephen Hartzell
    """

    lat0, lon0, h0, az, tilt = sequence2array(lat0, lon0, h0, az, tilt)

    ell = resolve_ellipsoid(ell)

    try:
        if (h0 < 0).any():
            raise ValueError("Intersection calculation requires altitude  [0, Infinity)")
    except AttributeError:
        if h0 < 0:
            raise ValueError("Intersection calculation requires altitude  [0, Infinity)")

    if atmosphere is not None:
        from .refraction import look_at_spheroid

        return look_at_spheroid(lat0, lon0, h0, az, tilt, atmosphere, ell, deg)

    el = tilt - 90.0 if deg else tilt - pi / 2

    e, n, u = aer2enu(az, el, srange=1.0, deg=deg)
    u, v, w = enu2uvw(e, n, u, lat0, lon0, deg=deg)
    x, y, z = geodetic2ecef(lat0, lon0, h0, ell=ell, deg=deg)

    x, y, z, u, v, w = _floats(x, y, z, u, v, w)
    d, found = _meet_ellipsoid(x, y, z, u, v, w, ell.semimajor_axis, ell.semiminor_axis)
    # NaN if the line of sight does not point towards Earth
    (d,) = unwrap_scalar(_where(found, d, nan))

    # %% cartesian to ellipsodal
    lat, lon, _ = ecef2geodetic(x + d * u, y + d * v, z + d * w, ell=ell, deg=deg)

    return lat, lon, d


def ray_intersection(
    x: FloatLike,
    y: FloatLike,
    z: FloatLike,
    u: FloatLike,
    v: FloatLike,
    w: FloatLike,
    alt: FloatLike = 0.0,
    ell: Ellipsoid | None = None,
) -> tuple:
    """
    First point where a ray meets the ellipsoid, or a surface at constant altitude above it

    Like ``lookAtSpheroid()``, but the position and direction are ECEF vectors.

    Parameters
    ----------
    x : array-like float
        start of ray, x ECEF coordinate [meters]
    y : array-like float
        start of ray, y ECEF coordinate [meters]
    z : array-like float
        start of ray, z ECEF coordinate [meters]
    u : array-like float
        direction of ray, x ECEF component, of any length
    v : array-like float
        direction of ray, y ECEF component
    w : array-like float
        direction of ray, z ECEF component
    alt : array-like float, optional
        geodetic altitude of the surface [meters]
    ell : Ellipsoid, optional
        reference ellipsoid

    Results
    -------
    x : array-like float
        x ECEF coordinate of the intersection [meters]
    y : array-like float
        y ECEF coordinate of the intersection [meters]
    z : array-like float
        z ECEF coordinate of the intersection [meters]
    srange : array-like float
        distance from the start of the ray [meters]

    Values are NaN if the ray does not meet the surface. From below the surface, this is where the
    ray comes out.

    The axes of the ellipsoid are scaled so that it is a unit sphere, and the quadratic equation for
    the
    distance is solved. For ``alt``, this is repeated with adjusted axes.
    """

    ell = resolve_ellipsoid(ell)
    x, y, z, u, v, w, alt = _floats(x, y, z, u, v, w, alt)

    length = _nonzero(sqrt(u**2 + v**2 + w**2))
    u, v, w = u / length, v / length, w / length

    a, b = ell.semimajor_axis + alt, ell.semiminor_axis + alt
    side = None
    if not _all_zero(alt):
        # whether the ray starts above the surface, on it or below it. This can't be found from a
        # and b, since that ellipsoid is only close to the surface.
        above = ecef2geodetic(x, y, z, ell)[2] - alt
        side = 1.0 * (above > _ON_SURFACE * a) - 1.0 * (above < -_ON_SURFACE * a)
    srange, found = _meet_ellipsoid(x, y, z, u, v, w, a, b, side)

    # An ellipsoid with longer axes isn't exactly at constant altitude, so adjust the axes to have the
    # right altitude where the ray meets it, or is closest to it
    for _ in range(0 if _all_zero(alt) else 50):
        lat, lon, _ = ecef2geodetic(x + srange * u, y + srange * v, z + srange * w, ell)
        px, py, pz = geodetic2ecef(lat, lon, alt, ell)
        rho2, z2 = px**2 + py**2, pz**2
        change = (rho2 / a**2 + z2 / b**2 - 1) / (2 * (rho2 / a**3 + z2 / b**3))
        a, b = a + change, b + change
        srange, found = _meet_ellipsoid(x, y, z, u, v, w, a, b, side)
        # few steps are needed, except for a ray that leaves far from where it started
        if not _any(abs(change) > 1e-15 * a):
            break

    srange = _where(found, srange, nan)

    return unwrap_scalar(x + srange * u, y + srange * v, z + srange * w, srange)


def _meet_ellipsoid(x, y, z, u, v, w, a, b, side=None) -> tuple:
    """
    Distance along a ray to the ellipsoid with semi-axes a, b, and whether they meet.
    If they don't, this is the distance to about the closest point of the ray.
    If it's known whether the ray starts outside, on or inside, side is 1, 0 or -1.
    """

    # the ellipsoid is a unit sphere if distances are divided by its axes
    x, y, z, u, v, w = x / a, y / a, z / b, u / a, v / a, w / b
    along = -(x * u + y * v + z * w)
    dd = u**2 + v**2 + w**2
    outside = x**2 + y**2 + z**2 - 1
    outside = _where(abs(outside) < _ON_SURFACE, 0.0, outside)
    inside = outside < 0
    if side is not None:
        outside = _where(side == 0, 0.0, outside)
        inside = side < 0

    discriminant = along**2 - dd * outside
    found = (discriminant >= 0) & (inside | (along > 0))
    root = sqrt(_where(discriminant > 0, discriminant, 0.0))

    # written so that nearly equal numbers aren't subtracted
    enter = outside / _where(along + root > 0, along + root, 1.0)
    leave = _where(along > 0, (along + root) / dd, -outside / _nonzero(root - along))
    closest = _where(along > 0, along / dd, 0.0)

    return _where(found, _where(inside, leave, enter), closest), found


def line_of_sight(
    x1: FloatLike,
    y1: FloatLike,
    z1: FloatLike,
    x2: FloatLike,
    y2: FloatLike,
    z2: FloatLike,
    ell: Ellipsoid | None = None,
):
    """
    Whether two points can see each other, or the ellipsoid is in the way

    Terrain and atmospheric refraction are neglected.

    Parameters
    ----------
    x1 : array-like float
        first point, x ECEF coordinate [meters]
    y1 : array-like float
        first point, y ECEF coordinate [meters]
    z1 : array-like float
        first point, z ECEF coordinate [meters]
    x2 : array-like float
        second point, x ECEF coordinate [meters]
    y2 : array-like float
        second point, y ECEF coordinate [meters]
    z2 : array-like float
        second point, z ECEF coordinate [meters]
    ell : Ellipsoid, optional
        reference ellipsoid

    Results
    -------
    visible : bool, or array of bool
        True if the line between the points is clear. False if a position is missing (NaN).

    The ground is below the ellipsoid in many places, by up to about 100 meters at sea level. So if a
    point is below the ellipsoid, the surface is lowered to that point.
    """

    ell = resolve_ellipsoid(ell)
    x1, y1, z1, x2, y2, z2 = _floats(x1, y1, z1, x2, y2, z2)

    # the ellipsoid is a unit sphere if distances are divided by its axes
    a, b = ell.semimajor_axis, ell.semiminor_axis
    x1, y1, z1, x2, y2, z2 = x1 / a, y1 / a, z1 / b, x2 / a, y2 / a, z2 / b
    u, v, w = x2 - x1, y2 - y1, z2 - z1

    first = x1**2 + y1**2 + z1**2
    second = x2**2 + y2**2 + z2**2
    dd = u**2 + v**2 + w**2
    along = -(x1 * u + y1 * v + z1 * w)
    between = (along > 0) & (along < dd)

    lowest_end = _where(first < second, first, second)
    lowest = _where(between, first - along**2 / _where(dd > 0, dd, 1.0), lowest_end)
    surface = _where(lowest_end < 1, lowest_end, 1.0)

    # a missing first point isn't less than the second
    visible = (lowest >= surface - _ON_SURFACE) & (first == first)

    return visible if getattr(visible, "shape", ()) else bool(visible)


def horizon(
    lat0: FloatLike,
    lon0: FloatLike,
    h0: FloatLike,
    az: FloatLike,
    ell: Ellipsoid | None = None,
    deg: bool = True,
    alt: FloatLike = 0.0,
) -> tuple:
    """
    Farthest point of the ellipsoid, or of a surface at constant altitude above it, that an observer
    can see in a direction

    Terrain and atmospheric refraction are neglected. Use ``geodetic2aer()`` for the elevation of the
    horizon, which is below zero.

    Parameters
    ----------
    lat0 : array-like float
        observer geodetic latitude
    lon0 : array-like float
        observer geodetic longitude
    h0 : array-like float
        observer altitude [meters]
    az : array-like float
        azimuth clockwise from north
    ell : Ellipsoid, optional
        reference ellipsoid
    deg : bool, optional
        degrees input/output  (False: radians in/out)
    alt : array-like float, optional
        geodetic altitude of the surface [meters], such as the top of the atmosphere or of clouds

    Results
    -------
    lat : array-like float
        geodetic latitude of the horizon
    lon : array-like float
        geodetic longitude of the horizon
    srange : array-like float
        slant range from the observer to the horizon [meters]

    Values are NaN if the observer is below the surface.
    """

    ell = resolve_ellipsoid(ell)
    lat0, lon0, h0, az, alt = _floats(lat0, lon0, h0, az, alt)
    if deg:
        lat0, lon0, az = radians(lat0), radians(lon0), radians(az)

    x, y, z = geodetic2ecef(lat0, lon0, h0, ell=ell, deg=False)
    rows = _enu2ecef_rotation(lat0, lon0, deg=False)
    level = [row[0] * sin(az) + row[1] * cos(az) for row in rows]
    up = [row[2] for row in rows]

    slope, distance = _touch_ellipsoid((x, y, z), level, up, h0, 0.0, ell)

    if not _all_zero(alt):
        # An ellipsoid with longer axes isn't exactly at constant altitude, so adjust the axes until
        # the lowest point of the line is at the altitude. Start with one that is at the altitude
        # below the observer, which matters if the observer is barely above the surface.
        above = h0 - alt
        longer = alt
        foot = geodetic2ecef(lat0, lon0, alt, ell=ell, deg=False)
        for _ in range(2):
            a, b = ell.semimajor_axis + longer, ell.semiminor_axis + longer
            squares = [(value / axis) ** 2 for value, axis in zip(foot, (a, a, b))]
            excess = sum(squares) - 1
            longer = longer + excess / (2 * ((squares[0] + squares[1]) / a + squares[2] / b))

        for _ in range(6):
            slope, _ = _touch_ellipsoid((x, y, z), level, up, None, longer, ell)
            u, v, w = (a + slope * b for a, b in zip(level, up))
            px, py, pz, distance = tangent_point(x, y, z, u, v, w, ell)
            longer = longer + alt - ecef2geodetic(px, py, pz, ell=ell)[2]
        distance = _where(above > 0, distance / sqrt(1 + slope**2), _where(above == 0, 0.0, nan))

    u, v, w = (a + slope * b for a, b in zip(level, up))
    lat, lon, _ = ecef2geodetic(
        x + distance * u, y + distance * v, z + distance * w, ell=ell, deg=deg
    )

    return unwrap_scalar(lat, lon, distance * sqrt(1 + slope**2))


def _touch_ellipsoid(position, level, up, h0, longer, ell: Ellipsoid) -> tuple:
    """
    Line from a position that touches an ellipsoid, with both axes longer by a distance

    Its direction is level + slope * up. Returns the slope and the multiple of the direction to the
    ellipsoid. The altitude h0 is for better precision near the surface, if the axes aren't longer.
    """

    # the ellipsoid is a unit sphere if distances are divided by its axes
    a, b = ell.semimajor_axis + longer, ell.semiminor_axis + longer
    axes = (a, a, b)
    p = [value / axis for value, axis in zip(position, axes)]
    f = [value / axis for value, axis in zip(level, axes)]
    g = [value / axis for value, axis in zip(up, axes)]

    gg, fg, ff = _dot(g, g), _dot(f, g), _dot(f, f)
    if h0 is None:
        outside = _dot(p, p) - 1
        outside = _where(outside >= 0, outside, 0.0)
    else:
        # |p|^2 - 1, written so that nearly equal numbers aren't subtracted
        outside = h0 * (2 * _dot(p, g) - h0 * gg)
        outside = _where(outside >= 0, outside, nan)

    # The line in direction level + slope * up touches the sphere where
    #   (p . d)^2 = outside * (d . d)
    # which is quadratic in slope. The lower solution is ahead of the observer, the other is behind.
    pf, pg = _dot(p, f), _dot(p, g)
    c2 = pg**2 - outside * gg
    c1 = pf * pg - outside * fg
    c0 = pf**2 - outside * ff
    root = c1**2 - c2 * c0
    slope = -(c1 + sqrt(_where(root > 0, root, 0.0))) / c2

    d = [a + slope * b for a, b in zip(f, g)]
    distance = -_dot(p, d) / _dot(d, d)

    return slope, _where(outside > 0, distance, 0.0 * outside)


def tangent_point(
    x: FloatLike,
    y: FloatLike,
    z: FloatLike,
    u: FloatLike,
    v: FloatLike,
    w: FloatLike,
    ell: Ellipsoid | None = None,
) -> tuple:
    """
    Point where a line has its lowest geodetic altitude

    This is where a limb sounder looks, and where a radio signal between two satellites passes
    closest to the surface. Use ``ecef2geodetic()`` for its altitude, which is negative if the line
    goes through the ellipsoid. Atmospheric refraction is neglected.

    Parameters
    ----------
    x : array-like float
        point on the line, x ECEF coordinate [meters]
    y : array-like float
        point on the line, y ECEF coordinate [meters]
    z : array-like float
        point on the line, z ECEF coordinate [meters]
    u : array-like float
        direction of the line, x ECEF component, of any length
    v : array-like float
        direction of the line, y ECEF component
    w : array-like float
        direction of the line, z ECEF component
    ell : Ellipsoid, optional
        reference ellipsoid

    Results
    -------
    x : array-like float
        x ECEF coordinate of the tangent point [meters]
    y : array-like float
        y ECEF coordinate of the tangent point [meters]
    z : array-like float
        z ECEF coordinate of the tangent point [meters]
    distance : array-like float
        distance from the given point [meters]. Negative if the tangent point is behind it.
    """

    ell = resolve_ellipsoid(ell)
    x, y, z, u, v, w = _floats(x, y, z, u, v, w)

    length = _nonzero(sqrt(u**2 + v**2 + w**2))
    u, v, w = u / length, v / length, w / length

    # Start closest to the center, and move until the line is level. Altitude is the distance from a
    # convex surface, so the line has one lowest point, with the line going down before and up after it.
    distance = -(x * u + y * v + z * w)
    a = ell.semimajor_axis
    closest = sqrt(
        (x + distance * u) ** 2 + (y + distance * v) ** 2 + (z + distance * w) ** 2
    )
    # The lowest point isn't further away than this, since the radius changes by less than bulge
    bulge = a - ell.semiminor_axis
    reach = 2 * sqrt(2 * closest * bulge + bulge**2) + 1e-6 * a
    low, high = distance - reach, distance + reach

    for _ in range(60):
        px, py, pz = x + distance * u, y + distance * v, z + distance * w
        lat, lon, alt = ecef2geodetic(px, py, pz, ell=ell, deg=False)
        east = v * cos(lon) - u * sin(lon)
        outward = u * cos(lon) + v * sin(lon)
        north = w * cos(lat) - outward * sin(lat)
        climb = w * sin(lat) + outward * cos(lat)
        low, high = _where(climb <= 0, distance, low), _where(climb >= 0, distance, high)

        # Newton's method, or bisection deep in the planet, where curvature has no meaning
        curvature = north**2 / _nonzero(meridian(lat, ell, deg=False) + alt)
        curvature = curvature + east**2 / _nonzero(transverse(lat, ell, deg=False) + alt)
        new = distance - climb / _where(curvature > 0, curvature, 1.0)
        good = (curvature > 0) & (new >= low) & (new <= high)
        new = _where(good, new, (low + high) / 2)
        moved = _any(abs(new - distance) > 1e-9 * a)
        distance = new
        if not moved:
            break

    return unwrap_scalar(x + distance * u, y + distance * v, z + distance * w, distance)


def reflection_point(
    x1: FloatLike,
    y1: FloatLike,
    z1: FloatLike,
    x2: FloatLike,
    y2: FloatLike,
    z2: FloatLike,
    alt: FloatLike = 0.0,
    ell: Ellipsoid | None = None,
) -> tuple:
    """
    Point of the surface where a signal from one point reflects to another, like a mirror

    This is where a satellite sees the reflection of the Sun (sun glint) or of a navigation satellite.
    The directions to both points have the same elevation and opposite azimuths there, and the
    distance from one point to the surface to the other is shortest. The points may be exchanged.
    Terrain and atmospheric refraction are neglected.

    Parameters
    ----------
    x1 : array-like float
        first point, x ECEF coordinate [meters]
    y1 : array-like float
        first point, y ECEF coordinate [meters]
    z1 : array-like float
        first point, z ECEF coordinate [meters]
    x2 : array-like float
        second point, x ECEF coordinate [meters]
    y2 : array-like float
        second point, y ECEF coordinate [meters]
    z2 : array-like float
        second point, z ECEF coordinate [meters]
    alt : array-like float, optional
        geodetic altitude of the surface, such as of the sea [meters]
    ell : Ellipsoid, optional
        reference ellipsoid

    Results
    -------
    x : array-like float
        x ECEF coordinate of the reflection point [meters]
    y : array-like float
        y ECEF coordinate of the reflection point [meters]
    z : array-like float
        z ECEF coordinate of the reflection point [meters]
    distance : array-like float
        length of the reflected path, from one point to the surface to the other [meters]

    Values are NaN if there is no reflection, because the ellipsoid is in the way or a point is not
    above the surface.
    """

    ell = resolve_ellipsoid(ell)
    x1, y1, z1, x2, y2, z2, alt = _floats(x1, y1, z1, x2, y2, z2, alt)

    q1, q2 = (x1, y1, z1), (x2, y2, z2)
    lat, lon = _equal_elevation(q1, q2, alt, ell)

    # Newton's method in the plane that is level at the point
    for _ in range(8):
        p = geodetic2ecef(lat, lon, alt, ell, deg=False)
        east, north, up = _axes(lat, lon)
        d1, size1 = _direction(p, q1)
        d2, size2 = _direction(p, q2)

        # axes along the path, toward the first point, and across it
        t_e = _dot(d1, east) - _dot(d2, east)
        t_n = _dot(d1, north) - _dot(d2, north)
        level = sqrt(t_e**2 + t_n**2)
        t_e = _where(level > 0, t_e / _where(level > 0, level, 1.0), 1.0)
        t_n = _where(level > 0, t_n / _where(level > 0, level, 1.0), 0.0)
        along = tuple(t_e * a + t_n * b for a, b in zip(east, north))
        across = tuple(t_e * b - t_n * a for a, b in zip(east, north))

        a1, c1, u1 = (_dot(d1, axis) for axis in (along, across, up))
        a2, c2, u2 = (_dot(d2, axis) for axis in (along, across, up))

        # curvature of the surface
        k_east = 1 / (transverse(lat, ell, deg=False) + alt)
        k_north = 1 / (meridian(lat, ell, deg=False) + alt)
        k_along = t_e**2 * k_east + t_n**2 * k_north
        k_across = t_n**2 * k_east + t_e**2 * k_north

        # the length of the path is least
        h_aa = (1 - a1**2) / size1 + (1 - a2**2) / size2 + (u1 + u2) * k_along
        h_cc = (1 - c1**2) / size1 + (1 - c2**2) / size2 + (u1 + u2) * k_across
        h_ac = -(a1 * c1 / size1 + a2 * c2 / size2)
        determinant = _nonzero(h_aa * h_cc - h_ac**2)
        steep_a = ((a1 + a2) * h_cc - (c1 + c2) * h_ac) / determinant
        steep_c = ((c1 + c2) * h_aa - (a1 + a2) * h_ac) / determinant

        # The length hardly changes near the horizon, where h_aa is zero. Use that the elevations are
        # equal instead, which in turn says little if the points are overhead.
        change = a1 * (u1 / size1 + k_along) - a2 * (u2 / size2 + k_along)
        low_a = (u2 - u1) / _nonzero(change)
        low_c = (c1 + c2) / _nonzero(
            (1 - c1**2) / size1
            + (1 - c2**2) / size2
            + _where(u1 + u2 > 0, u1 + u2, 0.0) * k_across
        )

        steep = u1 + u2 > 1
        move_a, move_c = _where(steep, steep_a, low_a), _where(steep, steep_c, low_c)
        px, py, pz = (a + move_a * b + move_c * c for a, b, c in zip(p, along, across))
        lat, lon, _ = ecef2geodetic(px, py, pz, ell, deg=False)

    x, y, z = geodetic2ecef(lat, lon, alt, ell, deg=False)
    sin1, sin2, distance = _sin_elevations(q1, q2, (x, y, z), _axes(lat, lon)[2])
    found = (sin1 > 0) & (sin2 > 0) & (abs(sin1 - sin2) < 1e-6)

    return unwrap_scalar(*(_where(found, v, nan) for v in (x, y, z, distance)))


def _equal_elevation(q1, q2, alt, ell: Ellipsoid) -> tuple:
    """
    Latitude and longitude in radians where two points have the same elevation, on the arc of
    vertical directions between those of the points. This is near reflection_point().
    """

    lat1, lon1, h1 = ecef2geodetic(q1[0], q1[1], q1[2], ell, deg=False)
    lat2, lon2, h2 = ecef2geodetic(q2[0], q2[1], q2[2], ell, deg=False)

    up1, up2 = _axes(lat1, lon1)[2], _axes(lat2, lon2)[2]
    side = _cross(_cross(up1, up2), up1)
    size = sqrt(_dot(side, side))
    side = tuple(v / _where(size > 0, size, 1.0) for v in side)
    total = atan2(size, _dot(up1, up2))

    # bisection: with distance from the first point, its elevation falls, and the other one's rises
    low, high = 0.0 * total, _where((h1 > alt) & (h2 > alt), total, nan)
    for _ in range(30):
        angle = 0.5 * (low + high)
        up = tuple(a * cos(angle) + b * sin(angle) for a, b in zip(up1, side))
        lat, lon = atan2(up[2], sqrt(up[0] ** 2 + up[1] ** 2)), atan2(up[1], up[0])
        sin1, sin2, _ = _sin_elevations(q1, q2, geodetic2ecef(lat, lon, alt, ell, deg=False), up)
        low, high = _where(sin1 > sin2, angle, low), _where(sin1 > sin2, high, angle)

    return lat, lon


def _sin_elevations(q1, q2, p, up) -> tuple:
    """Sines of the elevations of two points seen from p, and the sum of the distances to them"""

    (d1, size1), (d2, size2) = _direction(p, q1), _direction(p, q2)

    return _dot(d1, up), _dot(d2, up), size1 + size2


def _direction(start, end) -> tuple:
    """Unit vector from one point to another, and the distance"""

    d = tuple(b - a for a, b in zip(start, end))
    size = _nonzero(sqrt(_dot(d, d)))

    return tuple(v / size for v in d), size


def _axes(lat, lon) -> tuple:
    """Unit vectors to the east, north and up, in ECEF, from radians"""

    rows = _enu2ecef_rotation(lat, lon, deg=False)
    return tuple(tuple(row[i] for row in rows) for i in range(3))


def _floats(*values) -> tuple:
    """Lists to arrays, all of the same shape, and integers to floats"""

    return tuple(1.0 * v for v in match_shapes(*sequence2array(*values)))


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _where(condition, yes, no):
    """numpy.where, or the same for scalars"""

    if getattr(condition, "shape", ()):
        return _numpy_where(condition, yes, no)

    return yes if condition else no


def _nonzero(value):
    """NaN instead of zero, for division"""

    return _where(value == 0, nan, value)


def _any(condition) -> bool:
    return bool(condition.any() if hasattr(condition, "any") else condition)


def _all_zero(value) -> bool:
    return bool((value == 0).all()) if hasattr(value, "shape") else value == 0
