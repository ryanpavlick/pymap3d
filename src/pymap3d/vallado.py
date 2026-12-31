"""
converts right ascension, declination to azimuth, elevation and vice versa.
Normally do this via AstroPy.
These functions are fallbacks for those without AstroPy.

Implementation of algorithms from D. Vallado
"""

from __future__ import annotations

from datetime import datetime

from ._typing import FloatLike

from .earth_orientation import (
    julian_centuries,
    juliandate,
    matmul3,
    matvec3,
    nutation_matrix,
    precession_matrix,
    transpose3,
    utc_to_tt,
)
from .mathfun import asin, atan2, cos, degrees, hypot, radians, sin
from .sidereal import datetime2sidereal
from .timeconv import str2dt

__all__ = ["azel2radec", "radec2azel"]


def _j2000_to_date_matrix(time):
    """Rotation from mean equator and equinox of J2000 to true equator and equinox of date"""

    if isinstance(time, (tuple, list)):
        from numpy import moveaxis, array

        return moveaxis(array([_j2000_to_date_matrix(t) for t in time]), 0, -1)

    ttt = julian_centuries(juliandate(utc_to_tt(str2dt(time))))
    return matmul3(nutation_matrix(ttt), precession_matrix(ttt))


def _rotate_radec(matrix, ra, dec) -> tuple:
    """Rotate right ascension, declination (radians)"""

    x, y, z = matvec3(matrix, (cos(dec) * cos(ra), cos(dec) * sin(ra), sin(dec)))
    return atan2(y, x), atan2(z, hypot(x, y))


def azel2radec(
    az_deg,
    el_deg,
    lat_deg,
    lon_deg,
    time: datetime,
    *,
    delta_ut1: float = 0.0,
) -> tuple:
    """
    converts azimuth, elevation to right ascension, declination

    Parameters
    ----------

    az_deg : array-like float
        azimuth (clockwise) to point [degrees]
    el_deg : array-like float
        elevation above horizon to point [degrees]
    lat_deg : array-like float
        observer WGS84 latitude [degrees]
    lon_deg : array-like float
        observer WGS84 longitude [degrees]
    time : datetime.datetime
        time of observation


    Results
    -------

    ra_deg : array-like float
        J2000 right ascension to target [degrees]
    dec_deg : array-like float
        J2000 declination of target [degrees]

    from D.Vallado Fundamentals of Astrodynamics and Applications
    p.258-259
    """

    if abs(lat_deg) > 90:
        raise ValueError("-90 <= lat <= 90")

    az = radians(az_deg)
    el = radians(el_deg)
    lat = radians(lat_deg)
    lon = radians(lon_deg)
    # %% Vallado "algorithm 28" p 268
    dec = asin(sin(el) * sin(lat) + cos(el) * cos(lat) * cos(az))

    lha = atan2(
        -(sin(az) * cos(el)) / cos(dec),
        (sin(el) - sin(lat) * sin(dec)) / (cos(dec) * cos(lat)),
    )

    lst = datetime2sidereal(time, lon, force_non_astropy=True, delta_ut1=delta_ut1)  # lon, ra in RADIANS

    # %% sidereal time refers to the equinox of date
    ra, dec = _rotate_radec(transpose3(_j2000_to_date_matrix(time)), lst - lha, dec)

    """ by definition right ascension [0, 360) degrees """
    return degrees(ra) % 360, degrees(dec)


def radec2azel(
    ra_deg,
    dec_deg,
    lat_deg,
    lon_deg,
    time: datetime,
    *,
    delta_ut1: float = 0.0,
) -> tuple:
    """
    converts right ascension, declination to azimuth, elevation

    Parameters
    ----------

    ra_deg : array-like float
        J2000 right ascension to target [degrees]
    dec_deg : array-like float
        J2000 declination to target [degrees]
    lat_deg : array-like float
        observer WGS84 latitude [degrees]
    lon_deg : array-like float
        observer WGS84 longitude [degrees]
    time : datetime.datetime
        time of observation

    Results
    -------

    az_deg : array-like float
        azimuth clockwise from north to point [degrees]
    el_deg : array-like float
        elevation above horizon to point [degrees]


    from D. Vallado "Fundamentals of Astrodynamics and Applications "
       4th Edition Ch. 4.4 pg. 266-268
    """
    if abs(lat_deg) > 90:
        raise ValueError("-90 <= lat <= 90")

    ra = radians(ra_deg)
    dec = radians(dec_deg)
    lat = radians(lat_deg)
    lon = radians(lon_deg)

    # %% sidereal time refers to the equinox of date
    ra, dec = _rotate_radec(_j2000_to_date_matrix(time), ra, dec)

    lst = datetime2sidereal(time, lon, force_non_astropy=True, delta_ut1=delta_ut1)  # RADIANS
    # %% Eq. 4-11 p. 267 LOCAL HOUR ANGLE
    lha = lst - ra
    # %% #Eq. 4-12 p. 267
    el = asin(sin(lat) * sin(dec) + cos(lat) * cos(dec) * cos(lha))
    # %% combine Eq. 4-13 and 4-14 p. 268
    az = atan2(
        -sin(lha) * cos(dec) / cos(el),
        (sin(dec) - sin(el) * sin(lat)) / (cos(el) * cos(lat)),
    )

    return degrees(az) % 360.0, degrees(el)
