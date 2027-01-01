"""
converts right ascension, declination to azimuth, elevation and vice versa.
Normally do this via AstroPy.
These functions are fallbacks for those without AstroPy.

Implementation of algorithms from D. Vallado
"""

from __future__ import annotations

from ._typing import TimesLike

from .earth_orientation import (
    greenwich_apparent_sidereal_time,
    julian_centuries,
    matmul3,
    matvec3,
    nutation_matrix,
    precession_matrix,
    transpose3,
    ut1_tt_juliandate,
)
from .mathfun import asin, atan2, cos, degrees, hypot, radians, sin
from .timeconv import str2dt, times2array
from .utils import sequence2array

__all__ = ["azel2radec", "radec2azel"]


def _sidereal(time, delta_ut1: float) -> tuple:
    """
    Greenwich apparent sidereal time (radians), and rotation from mean equator and equinox of
    J2000 to true equator and equinox of date
    """

    times = times2array(time)
    utc = str2dt(time) if times is None else times

    jd_ut1, jd_tt = ut1_tt_juliandate(utc, delta_ut1)
    ttt = julian_centuries(jd_tt)

    return (
        greenwich_apparent_sidereal_time(jd_ut1, jd_tt),
        matmul3(nutation_matrix(ttt), precession_matrix(ttt)),
    )


def _check_latitude(lat) -> None:
    bad = abs(lat) > 90
    if bad.any() if hasattr(bad, "any") else bad:
        raise ValueError("-90 <= lat <= 90")


def _rotate_radec(matrix, ra, dec) -> tuple:
    """Rotate right ascension, declination (radians)"""

    x, y, z = matvec3(matrix, (cos(dec) * cos(ra), cos(dec) * sin(ra), sin(dec)))
    return atan2(y, x), atan2(z, hypot(x, y))


def azel2radec(
    az_deg,
    el_deg,
    lat_deg,
    lon_deg,
    time: TimesLike,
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
    time : datetime.datetime, or a list or array of these
        time of observation (UTC). Use one time for all, or one time per direction or observer.

    delta_ut1 : float, optional
        UT1-UTC [seconds]

    Results
    -------

    ra_deg : array-like float
        J2000 right ascension to target [degrees]
    dec_deg : array-like float
        J2000 declination of target [degrees]

    References
    ----------
    * Vallado, D. A. (2013). Fundamentals of Astrodynamics and Applications, 4th ed. Microcosm
      Press, pp. 258-259 and algorithm 28, p. 268.
    """

    az_deg, el_deg, lat_deg, lon_deg = sequence2array(az_deg, el_deg, lat_deg, lon_deg)
    _check_latitude(lat_deg)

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

    gst, matrix = _sidereal(time, delta_ut1)
    lst = gst + lon

    # %% sidereal time refers to the equinox of date
    ra, dec = _rotate_radec(transpose3(matrix), lst - lha, dec)

    """ by definition right ascension [0, 360) degrees """
    return degrees(ra) % 360, degrees(dec)


def radec2azel(
    ra_deg,
    dec_deg,
    lat_deg,
    lon_deg,
    time: TimesLike,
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
    time : datetime.datetime, or a list or array of these
        time of observation (UTC). Use one time for all, or one time per direction or observer.
    delta_ut1 : float, optional
        UT1-UTC [seconds]

    Results
    -------

    az_deg : array-like float
        azimuth clockwise from north to point [degrees]
    el_deg : array-like float
        elevation above horizon to point [degrees]

    References
    ----------
    * Vallado, D. A. (2013). Fundamentals of Astrodynamics and Applications, 4th ed. Microcosm
      Press, section 4.4, pp. 266-268.
    """
    ra_deg, dec_deg, lat_deg, lon_deg = sequence2array(ra_deg, dec_deg, lat_deg, lon_deg)
    _check_latitude(lat_deg)

    ra = radians(ra_deg)
    dec = radians(dec_deg)
    lat = radians(lat_deg)
    lon = radians(lon_deg)

    # %% sidereal time refers to the equinox of date
    gst, matrix = _sidereal(time, delta_ut1)
    ra, dec = _rotate_radec(matrix, ra, dec)

    lst = gst + lon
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
