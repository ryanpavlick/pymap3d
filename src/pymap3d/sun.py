"""
Position of the Sun, and whether it is visible from a point

These don't use Astropy. The direction of the Sun is accurate to about 0.01 degrees.
"""

from __future__ import annotations

from math import pi

from ._typing import FloatLike, TimesLike
from .aer import ecef2aer
from .earth_orientation import (
    cos,
    eci_to_ecef_matrix,
    julian_centuries,
    matvec3,
    mean_obliquity,
    precession_matrix,
    sin,
    transpose3,
    ut1_tt_juliandate,
)
from .ellipsoid import Ellipsoid, resolve_ellipsoid
from .timeconv import str2dt, times2array
from .utils import sequence2array, unwrap_scalar

__all__ = ["sun_position", "sun_azel", "is_sunlit"]

ASTRONOMICAL_UNIT = 149597870700.0  # meters


def sun_position(time: TimesLike, frame: str = "ecef") -> tuple:
    """
    Position of the Sun as it appears from the center of the Earth

    From J. Meeus, Astronomical Algorithms, chapter 25 "low accuracy"

    Parameters
    ----------
    time : datetime.datetime, or a list or array of these
        time of observation (UTC)
    frame : str, optional
        "ecef" or "eci" (J2000), as for ``eci2ecef()``

    Results
    -------
    x : array-like float
        x coordinate [meters]
    y : array-like float
        y coordinate [meters]
    z : array-like float
        z coordinate [meters]
    """

    if frame not in ("ecef", "eci"):
        raise ValueError("frame must be 'ecef' or 'eci'")

    times = times2array(time)
    utc = str2dt(time) if times is None else times

    t = julian_centuries(ut1_tt_juliandate(utc)[1])

    deg = pi / 180
    mean_longitude = 280.46646 + 36000.76983 * t + 0.0003032 * t**2
    mean_anomaly = (357.52911 + 35999.05029 * t - 0.0001537 * t**2) * deg
    eccentricity = 0.016708634 - 0.000042037 * t - 0.0000001267 * t**2
    center = (
        (1.914602 - 0.004817 * t - 0.000014 * t**2) * sin(mean_anomaly)
        + (0.019993 - 0.000101 * t) * sin(2 * mean_anomaly)
        + 0.000289 * sin(3 * mean_anomaly)
    )

    distance = (
        ASTRONOMICAL_UNIT
        * 1.000001018
        * (1 - eccentricity**2)
        / (1 + eccentricity * cos(mean_anomaly + center * deg))
    )

    # 20.5 arcseconds of aberration, from the motion of the Earth
    longitude = (mean_longitude + center - 0.00569) % 360 * deg
    obliquity = mean_obliquity(t)

    # mean equator and equinox of date
    xyz = (
        distance * cos(longitude),
        distance * sin(longitude) * cos(obliquity),
        distance * sin(longitude) * sin(obliquity),
    )

    xyz = matvec3(transpose3(precession_matrix(t)), xyz)
    if frame == "ecef":
        xyz = matvec3(eci_to_ecef_matrix(utc), xyz)

    return unwrap_scalar(*xyz)


def sun_azel(lat0: FloatLike, lon0: FloatLike, time: TimesLike, *, deg: bool = True) -> tuple:
    """
    Azimuth and elevation of the center of the Sun

    Atmospheric refraction is neglected. It raises the Sun by about 0.5 degrees at the horizon.

    Parameters
    ----------
    lat0 : array-like float
        observer geodetic latitude
    lon0 : array-like float
        observer geodetic longitude
    time : datetime.datetime, or a list or array of these
        time of observation (UTC). Use one time for all observers, or one time per observer.
    deg : bool, optional
        degrees input/output  (False: radians in/out)

    Results
    -------
    az : array-like float
        azimuth clockwise from north
    el : array-like float
        elevation above the horizon
    """

    lat0, lon0 = sequence2array(lat0, lon0)
    x, y, z = sun_position(time)
    az, el, _ = ecef2aer(x, y, z, lat0, lon0, 0.0, deg=deg)

    return unwrap_scalar(az, el)


def is_sunlit(
    x: FloatLike,
    y: FloatLike,
    z: FloatLike,
    time: TimesLike,
    frame: str = "ecef",
    ell: Ellipsoid | None = None,
):
    """
    Whether the center of the Sun is visible from a point on or above the Earth's surface

    Atmospheric refraction, terrain, and partial shadow (penumbra) are neglected. A satellite in
    low Earth orbit crosses the penumbra in about 10 seconds.

    Parameters
    ----------
    x : array-like float
        x coordinate [meters]
    y : array-like float
        y coordinate [meters]
    z : array-like float
        z coordinate [meters]
    time : datetime.datetime, or a list or array of these
        time of observation (UTC). Use one time for all points, or one time per point.
    frame : str, optional
        frame of x, y, z: "ecef" or "eci" (J2000). For TEME, use ``teme2ecef()`` first.
    ell : Ellipsoid, optional
        reference ellipsoid

    Results
    -------
    sunlit : bool, or array of bool
        True if in sunlight. False if in shadow, or if the position or time is missing (NaN, NaT).
    """

    ell = resolve_ellipsoid(ell)
    x, y, z = sequence2array(x, y, z)
    sx, sy, sz = sun_position(time, frame)

    # stretch the polar axis, so that the ellipsoid is a sphere
    stretch = ell.semimajor_axis / ell.semiminor_axis
    z = z * stretch
    sx, sy, sz = sx - x, sy - y, sz * stretch - z

    # distance along the line to the Sun, and closest approach of that line to Earth's center
    along = (x * sx + y * sy + z * sz) / (sx**2 + sy**2 + sz**2) ** 0.5
    closest2 = x**2 + y**2 + z**2 - along**2

    sunlit = (along >= 0) | (closest2 > ell.semimajor_axis**2)

    return sunlit if getattr(sunlit, "shape", ()) else bool(sunlit)
