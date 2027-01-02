"""Normal gravity of the Earth, and geopotential altitude"""

from __future__ import annotations

from math import atan, nan
from math import sqrt as _sqrt

from ._typing import FloatLike
from .ecef import geodetic2ecef
from .ellipsoid import Ellipsoid
from .los import _where
from .mathfun import atan as _atan
from .mathfun import atan2, cos, hypot, radians, sin, sqrt
from .utils import match_shapes, sequence2array, unwrap_scalar

__all__ = ["normal_gravity", "altitude2geopotential", "geopotential2altitude"]

# gravity that defines geopotential altitude [meters/second^2]
_STANDARD = 9.80665

# gravitational constant times mass [meters^3/second^2], and rotation rate [radians/second]
_MODELS = {"wgs84": (3.986004418e14, 7.292115e-5), "grs80": (3.986005e14, 7.292115e-5)}


def normal_gravity(lat: FloatLike, alt: FloatLike = 0.0, model: str = "wgs84", deg: bool = True):
    """
    Gravity of an ideal Earth, which has the shape and mass of the reference ellipsoid

    This includes the centrifugal acceleration from the rotation of the Earth. Actual gravity differs
    by about 0.0003 meters/second^2, and by up to 0.005.

    Parameters
    ----------
    lat : array-like float
        geodetic latitude
    alt : array-like float, optional
        altitude above the ellipsoid [meters]
    model : str, optional
        "wgs84" or "grs80"
    deg : bool, optional
        degrees input  (False: radians in)

    Returns
    -------
    gravity : array-like float
        magnitude of gravity [meters/second^2]

    The formula is exact at any altitude above the ellipsoid. It is for a point that rotates with the
    Earth, and neglects the mass of the atmosphere.

    References
    ----------
    * NIMA TR8350.2 (2000). Department of Defense World Geodetic System 1984, 3rd ed., chapter 4.
    * Heiskanen, W. A. and Moritz, H. (1967). Physical Geodesy, section 2-7. W. H. Freeman.
    * Moritz, H. (2000). Geodetic Reference System 1980. Journal of Geodesy 74, 128-133.
      https://doi.org/10.1007/s001900050278
    """

    lat, alt = match_shapes(*sequence2array(lat, alt))
    _, along, across = _field(lat, alt, model, deg)

    return unwrap_scalar(hypot(along, across))[0]


def altitude2geopotential(lat: FloatLike, alt: FloatLike, model: str = "wgs84", deg: bool = True):
    """
    Altitude to geopotential altitude

    Geopotential altitude is the energy to lift a mass from the ellipsoid, divided by the mass and by
    standard gravity, 9.80665 meters/second^2. Weather models and standard atmospheres use it.

    Parameters
    ----------
    lat : array-like float
        geodetic latitude
    alt : array-like float
        altitude above the ellipsoid [meters]. Height above mean sea level gives nearly the same result
        above mean sea level.
    model : str, optional
        "wgs84" or "grs80"
    deg : bool, optional
        degrees input  (False: radians in)

    Returns
    -------
    geopotential : array-like float
        geopotential altitude [meters]

    Standard atmospheres such as ISA neglect the dependence on latitude, and use
    ``6356766 * alt / (6356766 + alt)``. That differs by up to 0.3%.

    References
    ----------
    * Heiskanen, W. A. and Moritz, H. (1967). Physical Geodesy, section 2-7. W. H. Freeman.
    * World Meteorological Organization (2023). Guide to Instruments and Methods of Observation,
      WMO-No. 8, volume I, chapter 12.
    """

    lat, alt = match_shapes(*sequence2array(lat, alt))

    return unwrap_scalar(_lift(lat, alt, model, deg))[0]


def geopotential2altitude(
    lat: FloatLike, geopotential: FloatLike, model: str = "wgs84", deg: bool = True
):
    """
    Geopotential altitude to altitude

    Parameters
    ----------
    lat : array-like float
        geodetic latitude
    geopotential : array-like float
        geopotential altitude [meters]
    model : str, optional
        "wgs84" or "grs80"
    deg : bool, optional
        degrees input  (False: radians in)

    Returns
    -------
    alt : array-like float
        altitude above the ellipsoid [meters]. NaN if the geopotential altitude is more
        than 4500 km, which is about 15,000 km of altitude.

    References
    ----------
    * Heiskanen, W. A. and Moritz, H. (1967). Physical Geodesy, section 2-7. W. H. Freeman.
    """

    lat, geopotential = match_shapes(*sequence2array(lat, geopotential))

    # start from a sphere
    high = geopotential > 4.5e6
    lifted = geopotential * (1 - 1.0 * high)
    radius = 6.37e6
    alt = lifted * radius / (radius - lifted)
    for _ in range(6):
        _, along, across = _field(lat, alt, model, deg)
        error = _lift(lat, alt, model, deg) - lifted
        alt = alt - error * _STANDARD / hypot(along, across)

    return unwrap_scalar(_where(high, nan, alt))[0]


def _lift(lat, alt, model: str, deg: bool):
    surface, _, _ = _field(lat, 0.0 * alt, model, deg)
    potential, _, _ = _field(lat, alt, model, deg)

    return (surface - potential) / _STANDARD


def _field(lat, alt, model: str, deg: bool) -> tuple:
    """Potential of gravity, and its derivatives along and across ellipsoidal coordinate u"""

    if model not in _MODELS:
        raise ValueError(f"unknown model {model!r}. Use one of: {', '.join(_MODELS)}")
    mass, rotation = _MODELS[model]
    ell = Ellipsoid.from_name(model)
    a, b = ell.semimajor_axis, ell.semiminor_axis
    focus = _sqrt((a - b) * (a + b))

    if deg:
        lat = radians(lat)
    p, _, z = geodetic2ecef(lat, 0.0 * lat, alt, ell, deg=False)

    # ellipsoidal coordinates: semiminor axis u of the confocal ellipsoid, and reduced latitude
    half = (p**2 + z**2 - focus**2) / 2
    u2 = half + sqrt(half**2 + (focus * z) ** 2)
    u = sqrt(u2)
    v2 = u2 + focus**2
    v = sqrt(v2)
    beta = atan2(z * v, u * p)
    sine, cosine = sin(beta), cos(beta)

    angle, angle0 = _atan(focus / u), atan(focus / b)
    q = ((1 + 3 * u2 / focus**2) * angle - 3 * u / focus) / 2
    q0 = ((1 + 3 * b**2 / focus**2) * angle0 - 3 * b / focus) / 2
    slope = 3 * (1 + u2 / focus**2) * (1 - u / focus * angle) - 1

    spin = (rotation * a) ** 2
    potential = (
        mass / focus * angle
        + spin / 2 * q / q0 * (sine**2 - 1 / 3)
        + rotation**2 / 2 * v2 * cosine**2
    )
    w = sqrt((u2 + (focus * sine) ** 2) / v2)
    along = (
        -(mass + spin * focus * slope / q0 * (sine**2 / 2 - 1 / 6)) / v2
        + rotation**2 * u * cosine**2
    ) / w
    across = (spin / v * q / q0 - rotation**2 * v) * sine * cosine / w

    return potential, along, across
