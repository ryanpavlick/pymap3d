"""
Transforms involving DCA (Downrange, Crossrange, Above)

This module provides functions to convert coordinates between DCA and
other coordinate systems such as ENU (East, North, Up), NED (North, East, Down),
ECEF (Earth-Centered, Earth-Fixed), and geodetic coordinates (latitude, longitude, altitude).

It also includes transformations to/from AER (Azimuth, Elevation, Range).

Functions:
----------
- enu2dca: Convert ENU to DCA coordinates.
- dca2enu: Convert DCA to ENU coordinates.
- dca2ned: Convert DCA to NED coordinates.
- ned2dca: Convert NED to DCA coordinates.
- ecef2dca: Convert ECEF to DCA coordinates.
- dca2ecef: Convert DCA to ECEF coordinates.
- geodetic2dca: Convert geodetic to DCA coordinates.
- dca2geodetic: Convert DCA to geodetic coordinates.
- aer2dca: Convert AER to DCA coordinates.
- dca2aer: Convert DCA to AER coordinates.
"""

from __future__ import annotations

from ._typing import FloatLike

from .mathfun import sin, cos, radians
from .ecef import ecef2enu, enu2ecef
from .enu import geodetic2enu, enu2geodetic, aer2enu, enu2aer
from .ellipsoid import Ellipsoid
from .utils import sequence2array

__all__ = [
    "enu2dca",
    "dca2enu",
    "dca2ned",
    "ned2dca",
    "ecef2dca",
    "dca2ecef",
    "geodetic2dca",
    "dca2geodetic",
    "aer2dca",
    "dca2aer",
]


def enu2dca(e: FloatLike, n: FloatLike, u: FloatLike, heading: FloatLike, deg: bool = True):
    """
    East, north, up to downrange, crossrange, above

    Downrange is along the heading, and crossrange is positive to the left of it.

    Parameters
    ----------
    e : array-like float
        east [meters]
    n : array-like float
        north [meters]
    u : array-like float
        up [meters]
    heading : array-like float
        heading of the downrange axis, clockwise from north
    deg : bool, optional
        degrees input/output  (False: radians in/out)

    Results
    -------
    dr : array-like float
        downrange, along the heading [meters]
    cr : array-like float
        crossrange, positive to the left of the heading [meters]
    above : array-like float
        above the observer [meters]
    """

    e, n, u, heading = sequence2array(e, n, u, heading)

    if deg:
        heading = radians(heading)

    dr = e * sin(heading) + n * cos(heading)
    cr = -e * cos(heading) + n * sin(heading)

    return dr, cr, u


def dca2enu(dr: FloatLike, cr: FloatLike, above: FloatLike, heading: FloatLike, deg: bool = True):
    """
    Downrange, crossrange, above to east, north, up

    Downrange is along the heading, and crossrange is positive to the left of it.

    Parameters
    ----------
    dr : array-like float
        downrange, along the heading [meters]
    cr : array-like float
        crossrange, positive to the left of the heading [meters]
    above : array-like float
        above the observer [meters]
    heading : array-like float
        heading of the downrange axis, clockwise from north
    deg : bool, optional
        degrees input/output  (False: radians in/out)

    Results
    -------
    e : array-like float
        east [meters]
    n : array-like float
        north [meters]
    u : array-like float
        up [meters]
    """

    dr, cr, above, heading = sequence2array(dr, cr, above, heading)

    if deg:
        heading = radians(heading)

    e = dr * sin(heading) - cr * cos(heading)
    n = dr * cos(heading) + cr * sin(heading)

    return e, n, above


def dca2ned(dr: FloatLike, cr: FloatLike, above: FloatLike, heading: FloatLike, deg: bool = True):
    """
    Downrange, crossrange, above to north, east, down

    Downrange is along the heading, and crossrange is positive to the left of it.

    Parameters
    ----------
    dr : array-like float
        downrange, along the heading [meters]
    cr : array-like float
        crossrange, positive to the left of the heading [meters]
    above : array-like float
        above the observer [meters]
    heading : array-like float
        heading of the downrange axis, clockwise from north
    deg : bool, optional
        degrees input/output  (False: radians in/out)

    Results
    -------
    n : array-like float
        north [meters]
    e : array-like float
        east [meters]
    d : array-like float
        down [meters]
    """
    e, n, u = dca2enu(dr, cr, above, heading, deg=deg)
    return n, e, -u


def ned2dca(n: FloatLike, e: FloatLike, d: FloatLike, heading: FloatLike, deg: bool = True):
    """
    North, east, down to downrange, crossrange, above

    Downrange is along the heading, and crossrange is positive to the left of it.

    Parameters
    ----------
    n : array-like float
        north [meters]
    e : array-like float
        east [meters]
    d : array-like float
        down [meters]
    heading : array-like float
        heading of the downrange axis, clockwise from north
    deg : bool, optional
        degrees input/output  (False: radians in/out)

    Results
    -------
    dr : array-like float
        downrange, along the heading [meters]
    cr : array-like float
        crossrange, positive to the left of the heading [meters]
    above : array-like float
        above the observer [meters]
    """

    n, e, d, heading = sequence2array(n, e, d, heading)
    dr, cr, above = enu2dca(e, n, -d, heading, deg=deg)
    return dr, cr, above


def ecef2dca(
    x: FloatLike,
    y: FloatLike,
    z: FloatLike,
    lat0: FloatLike,
    lon0: FloatLike,
    h0: FloatLike,
    heading: FloatLike,
    ell: Ellipsoid | None = None,
    deg: bool = True,
):
    """
    ECEF to downrange, crossrange, above from an observer

    Downrange is along the heading, and crossrange is positive to the left of it.

    Parameters
    ----------
    x : array-like float
        x ECEF coordinate [meters]
    y : array-like float
        y ECEF coordinate [meters]
    z : array-like float
        z ECEF coordinate [meters]
    lat0 : array-like float
        geodetic latitude of the observer
    lon0 : array-like float
        longitude of the observer
    h0 : array-like float
        altitude of the observer above the ellipsoid [meters]
    heading : array-like float
        heading of the downrange axis, clockwise from north
    ell : Ellipsoid, optional
        reference ellipsoid
    deg : bool, optional
        degrees input/output  (False: radians in/out)

    Results
    -------
    dr : array-like float
        downrange, along the heading [meters]
    cr : array-like float
        crossrange, positive to the left of the heading [meters]
    above : array-like float
        above the observer [meters]
    """

    e, n, u = ecef2enu(x, y, z, lat0, lon0, h0, ell, deg=deg)
    return enu2dca(e, n, u, heading, deg=deg)


def dca2ecef(
    dr: FloatLike,
    cr: FloatLike,
    above: FloatLike,
    lat0: FloatLike,
    lon0: FloatLike,
    h0: FloatLike,
    heading: FloatLike,
    ell: Ellipsoid | None = None,
    deg: bool = True,
):
    """
    Downrange, crossrange, above to ECEF from an observer

    Downrange is along the heading, and crossrange is positive to the left of it.

    Parameters
    ----------
    dr : array-like float
        downrange, along the heading [meters]
    cr : array-like float
        crossrange, positive to the left of the heading [meters]
    above : array-like float
        above the observer [meters]
    lat0 : array-like float
        geodetic latitude of the observer
    lon0 : array-like float
        longitude of the observer
    h0 : array-like float
        altitude of the observer above the ellipsoid [meters]
    heading : array-like float
        heading of the downrange axis, clockwise from north
    ell : Ellipsoid, optional
        reference ellipsoid
    deg : bool, optional
        degrees input/output  (False: radians in/out)

    Results
    -------
    x : array-like float
        x ECEF coordinate [meters]
    y : array-like float
        y ECEF coordinate [meters]
    z : array-like float
        z ECEF coordinate [meters]
    """

    e, n, u = dca2enu(dr, cr, above, heading, deg=deg)
    return enu2ecef(e, n, u, lat0, lon0, h0, ell, deg=deg)


def geodetic2dca(
    lat: FloatLike,
    lon: FloatLike,
    h: FloatLike,
    lat0: FloatLike,
    lon0: FloatLike,
    h0: FloatLike,
    heading: FloatLike,
    ell: Ellipsoid | None = None,
    deg: bool = True,
):
    """
    Geodetic coordinates to downrange, crossrange, above from an observer

    Downrange is along the heading, and crossrange is positive to the left of it.

    Parameters
    ----------
    lat : array-like float
        geodetic latitude of the target
    lon : array-like float
        longitude of the target
    h : array-like float
        altitude of the target above the ellipsoid [meters]
    lat0 : array-like float
        geodetic latitude of the observer
    lon0 : array-like float
        longitude of the observer
    h0 : array-like float
        altitude of the observer above the ellipsoid [meters]
    heading : array-like float
        heading of the downrange axis, clockwise from north
    ell : Ellipsoid, optional
        reference ellipsoid
    deg : bool, optional
        degrees input/output  (False: radians in/out)

    Results
    -------
    dr : array-like float
        downrange, along the heading [meters]
    cr : array-like float
        crossrange, positive to the left of the heading [meters]
    above : array-like float
        above the observer [meters]
    """
    e, n, u = geodetic2enu(lat, lon, h, lat0, lon0, h0, ell, deg=deg)
    return enu2dca(e, n, u, heading, deg=deg)


def dca2geodetic(
    dr: FloatLike,
    cr: FloatLike,
    above: FloatLike,
    lat0: FloatLike,
    lon0: FloatLike,
    h0: FloatLike,
    heading: FloatLike,
    ell: Ellipsoid | None = None,
    deg: bool = True,
):
    """
    Downrange, crossrange, above to geodetic coordinates from an observer

    Downrange is along the heading, and crossrange is positive to the left of it.

    Parameters
    ----------
    dr : array-like float
        downrange, along the heading [meters]
    cr : array-like float
        crossrange, positive to the left of the heading [meters]
    above : array-like float
        above the observer [meters]
    lat0 : array-like float
        geodetic latitude of the observer
    lon0 : array-like float
        longitude of the observer
    h0 : array-like float
        altitude of the observer above the ellipsoid [meters]
    heading : array-like float
        heading of the downrange axis, clockwise from north
    ell : Ellipsoid, optional
        reference ellipsoid
    deg : bool, optional
        degrees input/output  (False: radians in/out)

    Results
    -------
    lat : array-like float
        geodetic latitude of the target
    lon : array-like float
        longitude of the target
    alt : array-like float
        altitude of the target above the ellipsoid [meters]
    """
    e, n, u = dca2enu(dr, cr, above, heading, deg=deg)
    return enu2geodetic(e, n, u, lat0, lon0, h0, ell, deg=deg)


def aer2dca(az: FloatLike, el: FloatLike, srange: FloatLike, heading: FloatLike, deg: bool = True):
    """
    Azimuth, elevation, slant range to downrange, crossrange, above

    Downrange is along the heading, and crossrange is positive to the left of it.

    Parameters
    ----------
    az : array-like float
        azimuth clockwise from north
    el : array-like float
        elevation above the horizontal
    srange : array-like float
        slant range [meters]
    heading : array-like float
        heading of the downrange axis, clockwise from north
    deg : bool, optional
        degrees input/output  (False: radians in/out)

    Results
    -------
    dr : array-like float
        downrange, along the heading [meters]
    cr : array-like float
        crossrange, positive to the left of the heading [meters]
    above : array-like float
        above the observer [meters]
    """
    e, n, u = aer2enu(az, el, srange, deg=deg)
    return enu2dca(e, n, u, heading, deg=deg)


def dca2aer(dr: FloatLike, cr: FloatLike, above: FloatLike, heading: FloatLike, deg: bool = True):
    """
    Downrange, crossrange, above to azimuth, elevation, slant range

    Downrange is along the heading, and crossrange is positive to the left of it.

    Parameters
    ----------
    dr : array-like float
        downrange, along the heading [meters]
    cr : array-like float
        crossrange, positive to the left of the heading [meters]
    above : array-like float
        above the observer [meters]
    heading : array-like float
        heading of the downrange axis, clockwise from north
    deg : bool, optional
        degrees input/output  (False: radians in/out)

    Results
    -------
    az : array-like float
        azimuth clockwise from north
    el : array-like float
        elevation above the horizontal
    srange : array-like float
        slant range [meters]
    """
    e, n, u = dca2enu(dr, cr, above, heading, deg=deg)
    return enu2aer(e, n, u, deg=deg)
