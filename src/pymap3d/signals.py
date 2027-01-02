"""Distance that a signal travels between a satellite and a place on the rotating Earth"""

from __future__ import annotations

from ._typing import FloatLike
from .mathfun import cos, sin, sqrt
from .utils import match_shapes, sequence2array, unwrap_scalar

__all__ = ["signal_path"]

# [meters/second]
_LIGHT = 299792458.0


def signal_path(
    x: FloatLike,
    y: FloatLike,
    z: FloatLike,
    x0: FloatLike,
    y0: FloatLike,
    z0: FloatLike,
    *,
    uplink: bool = False,
    rotation_rate: float = 7.2921151467e-5,
) -> tuple:
    """
    Correct the ECEF position of a satellite for the rotation of the Earth while a signal travels

    ECEF axes turn with the Earth, so the position of the satellite when a signal leaves it and the
    position of the receiver when the signal arrives are in different axes. This gives the position of
    the satellite in the axes of the receiver, and the distance that the signal travels. For GPS, the
    position changes by up to about 170 meters and the distance by up to about 40 meters. This is also
    called the Sagnac correction.

    Parameters
    ----------
    x : array-like float
        x ECEF coordinate of the satellite when the signal leaves it [meters]
    y : array-like float
        y ECEF coordinate of the satellite [meters]
    z : array-like float
        z ECEF coordinate of the satellite [meters]
    x0 : array-like float
        x ECEF coordinate of the receiver when the signal arrives [meters]
    y0 : array-like float
        y ECEF coordinate of the receiver [meters]
    z0 : array-like float
        z ECEF coordinate of the receiver [meters]
    uplink : bool, optional
        the signal goes the other way: from the ground at ``x0``, ``y0``, ``z0`` to the satellite, which
        is at ``x``, ``y``, ``z`` when the signal arrives
    rotation_rate : float, optional
        rotation rate of the planet [radians/second]. The default is that of Earth, as used by GPS.

    Results
    -------
    x : array-like float
        x coordinate of the satellite, in the ECEF axes at the time of the receiver [meters]. With
        ``uplink``, this is the time at which the signal leaves the ground.
    y : array-like float
        y coordinate of the satellite [meters]
    z : array-like float
        z coordinate of the satellite, which doesn't change [meters]
    srange : array-like float
        distance that the signal travels [meters]. Divide by the speed of light for the travel time.

    The signal is assumed to travel in a straight line at the speed of light in vacuum. Delays by the
    atmosphere and errors of clocks aren't included.

    References
    ----------
    * IS-GPS-200N (2022). NAVSTAR GPS Space Segment/Navigation User Segment Interfaces, section
      20.3.3.4.3.3.
    * Ashby, N. (2003). Relativity in the Global Positioning System. Living Reviews in Relativity 6,
      1. https://doi.org/10.12942/lrr-2003-1
    """

    x, y, z, x0, y0, z0 = match_shapes(*sequence2array(x, y, z, x0, y0, z0))
    rate = (-rotation_rate if uplink else rotation_rate) / _LIGHT

    # The travel time depends on the distance, which depends on the rotation in that time. Each step
    # reduces the error by a factor of about a million.
    xr, yr = x, y
    for _ in range(4):
        angle = rate * sqrt((xr - x0) ** 2 + (yr - y0) ** 2 + (z - z0) ** 2)  # type: ignore[operator]
        c, s = cos(angle), sin(angle)
        xr, yr = c * x + s * y, c * y - s * x

    srange = sqrt((xr - x0) ** 2 + (yr - y0) ** 2 + (z - z0) ** 2)  # type: ignore[operator]

    return unwrap_scalar(xr, yr, z, srange)
