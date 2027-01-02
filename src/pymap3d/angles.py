"""Wrap angles, subtract them, and convert between compass and mathematical angles"""

from __future__ import annotations

from math import floor, isfinite, nan, tau

from ._typing import FloatLike
from .utils import sequence2array

try:
    import numpy
except ImportError:
    pass

__all__ = ["wrap180", "wrap360", "angle_difference", "azimuth2polar", "polar2azimuth"]


def wrap180(angle: FloatLike, deg: bool = True):
    """
    Wrap an angle to -180 up to, but not including, 180 degrees

    Parameters
    ----------
    angle : array-like float
        angle of any size
    deg : bool, optional
        degrees input/output  (False: radians in/out, from -pi to pi)

    Returns
    -------
    angle : array-like float
        the same direction, from -180 to 180 degrees. Angles already in that range are unchanged.
    """

    return _wrap(angle, -0.5, deg)


def wrap360(angle: FloatLike, deg: bool = True):
    """
    Wrap an angle to 0 up to, but not including, 360 degrees

    Parameters
    ----------
    angle : array-like float
        angle of any size
    deg : bool, optional
        degrees input/output  (False: radians in/out, from 0 to 2 pi)

    Returns
    -------
    angle : array-like float
        the same direction, from 0 to 360 degrees. Angles already in that range are unchanged.
    """

    return _wrap(angle, 0.0, deg)


def angle_difference(angle1: FloatLike, angle2: FloatLike, deg: bool = True):
    """
    Smallest turn from one angle to another

    Parameters
    ----------
    angle1 : array-like float
        angle to turn from
    angle2 : array-like float
        angle to turn to
    deg : bool, optional
        degrees input/output  (False: radians in/out)

    Returns
    -------
    difference : array-like float
        ``angle2 - angle1``, from -180 up to, but not including, 180 degrees. For azimuths, this is
        positive if the turn is clockwise.
    """

    angle1, angle2 = sequence2array(angle1, angle2)

    return wrap180(angle2 - angle1, deg=deg)  # type: ignore[operator]


def azimuth2polar(az: FloatLike, deg: bool = True):
    """
    Azimuth, clockwise from north, to the angle counterclockwise from east

    The second is the usual angle in mathematics and robotics, where x is east and y is north.

    Parameters
    ----------
    az : array-like float
        azimuth, clockwise from north
    deg : bool, optional
        degrees input/output  (False: radians in/out)

    Returns
    -------
    angle : array-like float
        angle counterclockwise from east, from -180 up to, but not including, 180 degrees
    """

    (az,) = sequence2array(az)

    return wrap180((90 if deg else tau / 4) - az, deg=deg)  # type: ignore[operator]


def polar2azimuth(angle: FloatLike, deg: bool = True):
    """
    Angle counterclockwise from east to azimuth, clockwise from north

    Parameters
    ----------
    angle : array-like float
        angle counterclockwise from east
    deg : bool, optional
        degrees input/output  (False: radians in/out)

    Returns
    -------
    az : array-like float
        azimuth, clockwise from north, from 0 up to, but not including, 360 degrees
    """

    (angle,) = sequence2array(angle)

    return wrap360((90 if deg else tau / 4) - angle, deg=deg)  # type: ignore[operator]


def _wrap(angle, start: float, deg: bool):
    """start is the lowest angle, in turns"""

    (angle,) = sequence2array(angle)
    turn = 360.0 if deg else tau
    low = start * turn

    if not hasattr(angle, "shape"):
        if not isfinite(angle):
            return nan
        angle = angle - turn * floor((angle - low) / turn)
        # tiny negative angles are rounded up to a whole turn
        return angle - turn if angle >= low + turn else angle

    with numpy.errstate(invalid="ignore"):
        angle = angle - turn * numpy.floor((angle - low) / turn)
        return numpy.where(angle >= low + turn, angle - turn, angle)[()]
