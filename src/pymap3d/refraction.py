"""
Refraction: how the atmosphere bends light and radio waves, so that objects look higher than they are

The refractive index depends only on altitude: 1 + refractivity * exp(-altitude / scale height).
A ray then stays in a vertical plane, and along it n * r * cos(elevation) is constant, where r is the
distance from the center of the Earth. Here the Earth is a sphere, as the bend is small.
"""

from __future__ import annotations

import math
from typing import Tuple, Union

from ._typing import FloatLike
from .ecef import ecef2enuv, ecef2geodetic, enu2ecef, enu2uvw, geodetic2ecef
from .ellipsoid import Ellipsoid, resolve_ellipsoid
from .los import _floats, _where, ray_intersection
from .mathfun import atan2, cos, degrees, exp, hypot, minimum, radians, sin, sqrt
from .rcurve import directional
from .utils import unwrap_scalar

try:
    import numpy
except ImportError:
    pass

__all__ = ["apparent_elevation", "true_elevation"]

Atmosphere = Union[str, Tuple[float, float]]

# refractivity (refractive index - 1) at zero altitude, and the altitude [meters] over which it falls by
# a factor of e.
# optical: fit to the bending of visible light by the International Standard Atmosphere
# radio: global reference atmosphere of Recommendation ITU-R P.453
_ATMOSPHERES = {"optical": (277e-6, 9500.0), "radio": (315e-6, 7350.0)}

# the bend above this many scale heights is negligible
_TOP = 14

# Gauss-Legendre quadrature with 16 points: (position, weight) from 0 to 1
_HALF_NODES = (
    (0.09501250983763744, 0.1894506104550685),
    (0.2816035507792589, 0.1826034150449236),
    (0.4580167776572274, 0.16915651939500254),
    (0.6178762444026438, 0.14959598881657674),
    (0.755404408355003, 0.12462897125553388),
    (0.8656312023878318, 0.09515851168249279),
    (0.9445750230732326, 0.062253523938647894),
    (0.9894009349916499, 0.027152459411754096),
)
_NODES = [((1 + s * x) / 2, w / 2) for x, w in _HALF_NODES for s in (-1, 1)]


def apparent_elevation(
    el: FloatLike,
    h0: FloatLike = 0.0,
    h: FloatLike | None = None,
    atmosphere: Atmosphere = "optical",
    ell: Ellipsoid | None = None,
    deg: bool = True,
):
    """
    Elevation angle at which an object is seen, from its true elevation angle

    Refraction by the atmosphere makes objects look higher, by about 0.5 degrees at the horizon and
    0.1 degrees at 10 degrees elevation for stars.

    Parameters
    ----------
    el : array-like float
        true elevation angle, of a straight line to the object, such as from ``geodetic2aer()``
    h0 : array-like float, optional
        altitude of the observer [meters]
    h : array-like float, optional
        altitude of the object [meters]. If not given, it's far away, such as a star.
    atmosphere : str or tuple, optional
        "optical" for visible light, "radio" for radio and microwaves, or a tuple of the
        refractivity (refractive index - 1) at zero altitude and its scale height [meters]
    ell : Ellipsoid, optional
        reference ellipsoid, for the size of the planet
    deg : bool, optional
        degrees input/output  (False: radians in/out)

    Results
    -------
    apparent : array-like float
        apparent elevation angle

    Values are NaN if the object is hidden below the horizon. If the object is below the observer,
    it's the nearer of the points at its altitude.

    Notes
    -----
    Weather changes the bend by several percent, and much more within about a degree of the horizon.
    The ionosphere is not included, which matters at frequencies below a few GHz.

    The refractive index at altitude h is n(h) = 1 + refractivity *
    exp(-h / scale height). Then n * r * cos(elevation) is constant along a ray,
    where r is the distance from the center of the Earth (Bouguer's formula). The bend is integrated
    over the
    distance along a straight line, which has no singularity at the horizon.

    References
    ----------
    * Auer, L. H., and Standish, E. M. (2000). Astronomical refraction: computational method for
      all zenith angles. The Astronomical Journal 119, 2472-2474. https://doi.org/10.1086/301325
    * Recommendation ITU-R P.453-14 (2019). The radio refractive index: its formula and
      refractivity data. https://www.itu.int/rec/R-REC-P.453/en
    """

    air, radius = _air(atmosphere, ell)
    el, h0, h = _floats(el, h0, math.inf if h is None else h)
    el = radians(el) if deg else el

    below = h < h0
    surface = _surface(h0, h)

    # The ray is between these. If the object is above, the lowest ray touches the surface. If it's
    # below, the highest ray touches the altitude of the object.
    touching = _touching(h0, _where(below, h, surface), air, radius)
    low = _where(below | (el > touching), el, touching)
    error = _true(low, h0, h, air, radius) - el
    high = _where(below, touching, low - 1.01 * error)

    # a straight line to an object below the observer has to reach its altitude
    straight = _touching(h0, _where(below, h, h0), (0.0, air[1]), radius)
    # rounding of the radius makes a larger angle for a closer object
    tolerance = 1e-9 + 1e-15 * radius / _where(h > h0, h - h0, 1.0)
    visible = _where(below, el <= straight, (error <= tolerance) & ((h > h0) | (el <= 0)))

    # secant method, or bisection if that leaves the limits
    x, slope = low, 1.0
    for _ in range(50):
        new = x - error / slope
        new = _where((new >= low) & (new <= high), new, (low + high) / 2)
        step = new - x
        new_error = _true(new, h0, h, air, radius) - el

        slope = (new_error - error) / _where(step == 0, 1.0, step)
        slope = _where(slope > 0.1, slope, 1.0)
        x, error = new, new_error
        low, high = _where(error <= 0, x, low), _where(error >= 0, x, high)

        if not _any(visible & (abs(step) > 1e-12)):
            break

    return _finish(_where(visible, x, math.nan), deg)


def true_elevation(
    el: FloatLike,
    h0: FloatLike = 0.0,
    h: FloatLike | None = None,
    atmosphere: Atmosphere = "optical",
    ell: Ellipsoid | None = None,
    deg: bool = True,
):
    """
    True elevation angle of an object, from the elevation angle at which it is seen

    The opposite of ``apparent_elevation()``, which describes refraction.

    Parameters
    ----------
    el : array-like float
        apparent elevation angle, such as from a telescope or radar
    h0 : array-like float, optional
        altitude of the observer [meters]
    h : array-like float, optional
        altitude of the object [meters]. If not given, it's far away, such as a star.
    atmosphere : str or tuple, optional
        "optical" for visible light, "radio" for radio and microwaves, or a tuple of the
        refractivity (refractive index - 1) at zero altitude and its scale height [meters]
    ell : Ellipsoid, optional
        reference ellipsoid, for the size of the planet
    deg : bool, optional
        degrees input/output  (False: radians in/out)

    Results
    -------
    true : array-like float
        true elevation angle, of a straight line to the object

    Values are NaN if the ray meets the surface before the object, or never reaches its altitude.

    References
    ----------
    * Auer, L. H., and Standish, E. M. (2000). Astronomical refraction: computational method for
      all zenith angles. The Astronomical Journal 119, 2472-2474. https://doi.org/10.1086/301325
    * Recommendation ITU-R P.453-14 (2019). The radio refractive index: its formula and
      refractivity data. https://www.itu.int/rec/R-REC-P.453/en
    """

    air, radius = _air(atmosphere, ell)
    el, h0, h = _floats(el, h0, math.inf if h is None else h)

    return _finish(_true(radians(el) if deg else el, h0, h, air, radius), deg)


def _air(atmosphere: Atmosphere, ell: Ellipsoid | None) -> tuple:
    """Refractivity and scale height, and the mean radius of the planet"""

    if isinstance(atmosphere, str):
        if atmosphere not in _ATMOSPHERES:
            raise ValueError(f"atmosphere must be a tuple or one of {', '.join(_ATMOSPHERES)}")
        atmosphere = _ATMOSPHERES[atmosphere]

    refractivity, scale = (float(v) for v in atmosphere)
    ell = resolve_ellipsoid(ell)
    radius = (2 * ell.semimajor_axis + ell.semiminor_axis) / 3

    if not (refractivity >= 0 and scale > 0):
        raise ValueError("refractivity can't be negative, and its scale height must be positive")
    if refractivity * radius >= scale:
        raise ValueError("this atmosphere bends rays more than the surface curves")

    return (refractivity, scale), radius


def _finish(el, deg: bool):
    return unwrap_scalar(degrees(el) if deg else el)[0]


def _surface(h0, h):
    """The ground is below the ellipsoid in some places, so lower the surface to the lowest end"""

    return minimum(0.0, minimum(h0, h))


def _touching(h0, h, air: tuple, radius: float):
    """Elevation at altitude h0 of a ray that touches a lower altitude h"""

    n0, n = (air[0] * exp(-v / air[1]) for v in (h0, h))
    c = (1 + n) * (radius + h)
    more = (n0 - n) * (radius + h0) + (1 + n) * (h0 - h)

    return -atan2(sqrt(more * (c + c + more)), c)


def _true(el, h0, h, air: tuple, radius: float):
    """True elevation from apparent elevation [radians]. All have the same shape."""

    far = h == math.inf
    h = _where(far, _where(h0 > 0, h0, 0.0) + _TOP * air[1], h)
    angle, bend = _trace(el, h0, h, air, radius)

    up = h - h0 - 2 * (radius + h) * sin(angle / 2) ** 2
    near = atan2(up, (radius + h) * sin(angle))
    near = _where((h == h0) & (el > 0), math.nan, near)

    return _where(far, el - bend, near)


def _trace(el, h0, h, air: tuple, radius: float) -> tuple:
    """
    Angle at the center of the Earth from an observer at altitude h0 to where a ray gets to altitude h,
    and the angle by which the ray bends. NaN if it doesn't get there.
    """

    refractivity, scale = air
    el = _where(abs(el) <= math.pi / 2, el, math.nan)
    down = el < 0
    direct = down & (h < h0)

    # n * r at the end of the ray, and c = n * r * cos(el) which is the same all along it.
    # Nearly equal numbers are not subtracted.
    n0 = refractivity * exp(-h0 / scale)
    n = refractivity * exp(-h / scale)
    c = (1 + n0) * (radius + h0) * cos(el)
    more = (n - n0) * (radius + h) + (1 + n0) * (h - h0 + 2 * (radius + h0) * sin(el / 2) ** 2)
    more = _where(down | (h >= h0), _where(more >= 0, more, math.nan), math.nan)
    end = atan2(sqrt(more * (c + c + more)), c)

    # the lowest point of a ray that goes down and up again
    turns = down & _not(direct)
    surface = _surface(h0, h)
    above = turns & (el >= _touching(h0, surface, air, radius) - 1e-15)
    lowest = _where(above, surface, h0)
    for _ in range(20 if _any(above) else 0):
        n_low = refractivity * exp(-lowest / scale)
        excess = (1 + n_low) * (radius + lowest) - c
        change = excess / (1 + n_low - n_low * (radius + lowest) / scale)
        lowest = _where(above, lowest - change, lowest)
        if not _any(abs(change) > 1e-6):
            break
    lowest = _where(turns & _not(above), math.nan, lowest)

    start = _where(direct, h, _where(turns, lowest, h0))
    flat = _where(direct, end, _where(turns, 0.0, el))
    bend = _bend(flat, start, _where(direct, h0, h), air, radius)
    if _any(turns):
        bend = bend + _where(turns, _bend(0.0 * flat, start, h0, air, radius), 0.0)

    return _where(direct, -end, end) - el + bend, bend


def _any(value) -> bool:
    return bool(value.any()) if hasattr(value, "any") else bool(value)


def _not(value):
    return ~value if hasattr(value, "shape") else not value


def _bend(el, h1, h2, air: tuple, radius: float):
    """
    Angle by which a ray bends from altitude h1, where its elevation is el >= 0, up to altitude h2

    The integral is over the distance along a straight line, s, which has no singularity at el = 0.
    """

    # math is faster than NumPy for scalars
    m = numpy if getattr(el, "shape", ()) else math
    refractivity, scale = air

    r1 = radius + h1
    n1 = refractivity * m.exp(-h1 / scale)
    r_low, s1 = r1 * m.cos(el), r1 * m.sin(el)
    c = (1 + n1) * r_low
    rise = _where(h2 - h1 < _TOP * scale, h2 - h1, _TOP * scale)
    rise = _where(rise < 0, 0.0, rise)
    length = rise * (2 * r1 + rise) / (m.sqrt(s1**2 + rise * (2 * r1 + rise)) + s1 + 1e-300)

    total = 0.0
    for x, weight in _NODES:
        # closer together near the start
        step = length * x * x
        s = s1 + step
        r = m.sqrt(r_low**2 + s**2)
        up = step * (s1 + s) / (r + r1)
        fall = m.expm1(-up / scale)
        n = n1 * (1 + fall)
        # (n * r)^2 - c^2
        square = (n1 * fall * r + (1 + n1) * s**2 / (r + r_low)) * ((1 + n) * r + c)
        total = total + weight * x * n * s / ((1 + n) * r * m.sqrt(square) + 1e-300)

    return total * 2 * length * c / scale


def look_at_spheroid(lat0, lon0, h0, az, tilt, atmosphere: Atmosphere, ell, deg: bool) -> tuple:
    """lookAtSpheroid() with refraction"""

    ell = resolve_ellipsoid(ell)
    air, _ = _air(atmosphere, ell)
    lat0, lon0, h0, az, tilt = _floats(lat0, lon0, h0, az, tilt)
    if deg:
        lat0, lon0, az, tilt = radians(lat0), radians(lon0), radians(az), radians(tilt)

    x0, y0, z0 = geodetic2ecef(lat0, lon0, h0, ell, deg=False)
    lat, lon, h, el = lat0, lon0, h0, tilt - math.pi / 2

    # from space, the ray is straight down to the top of the atmosphere
    top = _TOP * air[1]
    space = h0 > top
    if _any(space):
        east, north, up = sin(az) * cos(el), cos(az) * cos(el), sin(el)
        u, v, w = enu2uvw(east, north, up, lat0, lon0, deg=False)
        x, y, z, _ = ray_intersection(x0, y0, z0, u, v, w, top, ell)
        lat1, lon1, _ = ecef2geodetic(x, y, z, ell, deg=False)
        east, north, up = ecef2enuv(u, v, w, lat1, lon1, deg=False)
        lat, lon = _where(space, lat1, lat), _where(space, lon1, lon)
        h = _where(space, top, h)
        az = _where(space, atan2(east, north), az)
        el = _where(space, atan2(up, hypot(east, north)), el)

    # Adjust the radius of the sphere until the end of the ray is on the ellipsoid
    radius = directional(lat, az, ell, deg=False)
    for _ in range(5):
        angle, _ = _trace(el, h, 0.0 * h, air, radius)
        # already on the surface
        angle = _where(h == 0, _where(el < 0, 0.0, math.nan), angle)
        drop = 2 * radius * sin(angle / 2) ** 2
        out = radius * sin(angle)
        x, y, z = enu2ecef(out * sin(az), out * cos(az), -h - drop, lat, lon, h, ell, deg=False)
        lat1, lon1, above = ecef2geodetic(x, y, z, ell, deg=False)
        radius = _where(drop > 1e-3, radius * drop / (drop + above + 1e-300), radius)

    srange = sqrt((x - x0) ** 2 + (y - y0) ** 2 + (z - z0) ** 2)
    if deg:
        lat1, lon1 = degrees(lat1), degrees(lon1)

    return unwrap_scalar(lat1, lon1, srange)
