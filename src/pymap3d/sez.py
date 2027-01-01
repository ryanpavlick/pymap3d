"""Transforms involving SEZ South East Zenith."""

from __future__ import annotations

from .ecef import ecef2enu, ecef2enuv, enu2ecef
from .ellipsoid import Ellipsoid
from .enu import aer2enu, enu2aer, enu2ecefv, geodetic2enu, enu2geodetic
from .frames import _ecef2sez_rotation, _sez2ecef_rotation
from .utils import sequence2array

__all__ = [
    "aer2sez",
    "sez2aer",
    "sez2geodetic",
    "sez2ecef",
    "sez2ecefv",
    "ecef2sez",
    "ecef2sezv",
    "geodetic2sez",
    "ecef2sez_matrix",
    "sez2ecef_matrix",
]


def aer2sez(az, elev, slantRange, deg: bool = True) -> tuple:
    """
    Azimuth, elevation and slant range to south, east, zenith

    Parameters
    ----------
    az : array-like float
        azimuth clockwise from north
    elev : array-like float
        elevation above the horizontal
    slantRange : array-like float
        slant range [meters]
    deg : bool, optional
        degrees input/output  (False: radians in/out)

    Results
    -------
    s : array-like float
        south [meters]
    e : array-like float
        east [meters]
    z : array-like float
        zenith, which is up [meters]
    """

    e, n, u = aer2enu(az, elev, slantRange, deg=deg)
    return -n, e, u


def sez2aer(s, e, z, deg: bool = True) -> tuple:
    """
    South, east, zenith to azimuth, elevation and slant range

    Parameters
    ----------
    s : array-like float
        south [meters]
    e : array-like float
        east [meters]
    z : array-like float
        zenith, which is up [meters]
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

    s, e, z = sequence2array(s, e, z)

    return enu2aer(e, -s, z, deg=deg)


def sez2geodetic(
    s,
    e,
    z,
    lat0,
    lon0,
    h0,
    ell: Ellipsoid | None = None,
    deg: bool = True,
) -> tuple:
    """
    South, east, zenith from an observer to geodetic coordinates of the target

    Parameters
    ----------
    s : array-like float
        south [meters]
    e : array-like float
        east [meters]
    z : array-like float
        zenith, which is up [meters]
    lat0 : array-like float
        geodetic latitude of the observer
    lon0 : array-like float
        longitude of the observer
    h0 : array-like float
        altitude of the observer above the ellipsoid [meters]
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

    s, e, z = sequence2array(s, e, z)

    return enu2geodetic(e, -s, z, lat0, lon0, h0, ell, deg=deg)


def sez2ecef(
    s,
    e,
    z,
    lat0,
    lon0,
    h0,
    ell: Ellipsoid | None = None,
    deg: bool = True,
) -> tuple:
    """
    South, east, zenith from an observer to ECEF coordinates of the target

    Parameters
    ----------
    s : array-like float
        south [meters]
    e : array-like float
        east [meters]
    z : array-like float
        zenith, which is up [meters]
    lat0 : array-like float
        geodetic latitude of the observer
    lon0 : array-like float
        longitude of the observer
    h0 : array-like float
        altitude of the observer above the ellipsoid [meters]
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

    s, e, z = sequence2array(s, e, z)

    return enu2ecef(e, -s, z, lat0, lon0, h0, ell, deg=deg)


def sez2ecefv(s, e, z, lat0, lon0, deg: bool = True) -> tuple:
    """
    Rotate a vector, such as a velocity, from SEZ to ECEF

    Unlike ``sez2ecef()``, the position of the observer isn't added.

    Parameters
    ----------
    s : array-like float
        south [meters]
    e : array-like float
        east [meters]
    z : array-like float
        zenith, which is up [meters]
    lat0 : array-like float
        geodetic latitude of the observer
    lon0 : array-like float
        longitude of the observer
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

    s, e, z = sequence2array(s, e, z)

    return enu2ecefv(e, -s, z, lat0, lon0, deg=deg)


def ecef2sez(
    x,
    y,
    z,
    lat0,
    lon0,
    h0,
    ell: Ellipsoid | None = None,
    deg: bool = True,
) -> tuple:
    """
    ECEF coordinates of a target to south, east, zenith from an observer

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
    ell : Ellipsoid, optional
        reference ellipsoid
    deg : bool, optional
        degrees input/output  (False: radians in/out)

    Results
    -------
    s : array-like float
        south [meters]
    e : array-like float
        east [meters]
    z : array-like float
        zenith, which is up [meters]
    """

    e, n, u = ecef2enu(x, y, z, lat0, lon0, h0, ell, deg=deg)
    return -n, e, u


def ecef2sezv(x, y, z, lat0, lon0, deg: bool = True) -> tuple:
    """
    Rotate a vector, such as a velocity, from ECEF to SEZ

    Unlike ``ecef2sez()``, the position of the observer isn't subtracted.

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
    deg : bool, optional
        degrees input/output  (False: radians in/out)

    Results
    -------
    s : array-like float
        south [meters]
    e : array-like float
        east [meters]
    z : array-like float
        zenith, which is up [meters]
    """

    e, n, u = ecef2enuv(x, y, z, lat0, lon0, deg=deg)
    return -n, e, u


def geodetic2sez(
    lat,
    lon,
    h,
    lat0,
    lon0,
    h0,
    ell: Ellipsoid | None = None,
    deg: bool = True,
) -> tuple:
    """
    Geodetic coordinates of a target to south, east, zenith from an observer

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
    ell : Ellipsoid, optional
        reference ellipsoid
    deg : bool, optional
        degrees input/output  (False: radians in/out)

    Results
    -------
    s : array-like float
        south [meters]
    e : array-like float
        east [meters]
    z : array-like float
        zenith, which is up [meters]
    """

    e, n, u = geodetic2enu(lat, lon, h, lat0, lon0, h0, ell, deg=deg)
    return -n, e, u


def ecef2sez_matrix(lat0, lon0, deg: bool = True):
    """
    Rotation matrix that maps ECEF vectors into SEZ (south, east, zenith)

    Parameters
    ----------
    lat0 : array-like float
        geodetic latitude of the observer
    lon0 : array-like float
        longitude of the observer
    deg : bool, optional
        degrees input (False: radians in)

    Results
    -------
    matrix : tuple
        3x3 rotation matrix. Its elements are arrays if the inputs are.

    References
    ----------
    * Sanz Subirana, J., Juan Zornoza, J. M., and Hernandez-Pajares, M. (2011). Transformations
      between ECEF and ENU coordinates. Navipedia, ESA.
      https://gssc.esa.int/navipedia/index.php/Transformations_between_ECEF_and_ENU_coordinates
    """

    return _ecef2sez_rotation(lat0, lon0, deg=deg)


def sez2ecef_matrix(lat0, lon0, deg: bool = True):
    """
    Rotation matrix that maps SEZ (south, east, zenith) vectors into ECEF

    Parameters
    ----------
    lat0 : array-like float
        geodetic latitude of the observer
    lon0 : array-like float
        longitude of the observer
    deg : bool, optional
        degrees input (False: radians in)

    Results
    -------
    matrix : tuple
        3x3 rotation matrix. Its elements are arrays if the inputs are.

    References
    ----------
    * Sanz Subirana, J., Juan Zornoza, J. M., and Hernandez-Pajares, M. (2011). Transformations
      between ECEF and ENU coordinates. Navipedia, ESA.
      https://gssc.esa.int/navipedia/index.php/Transformations_between_ECEF_and_ENU_coordinates
    """

    return _sez2ecef_rotation(lat0, lon0, deg=deg)
