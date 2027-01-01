"""
Azimuth / elevation <==> Right ascension, declination
"""

from __future__ import annotations

from ._astropy import have_astropy
from .vallado import azel2radec as vazel2radec
from .vallado import radec2azel as vradec2azel
from ._typing import FloatLike, TimesLike
from .earth_orientation import warn_eop_ignored
from .eci import _match_times, _missing2nan
from .utils import sequence2array, unwrap_scalar

__all__ = ["radec2azel", "azel2radec"]


def azel2radec(
    az_deg: FloatLike,
    el_deg: FloatLike,
    lat_deg: FloatLike,
    lon_deg: FloatLike,
    time: TimesLike,
    force_non_astropy: bool = False,
    *,
    delta_ut1: float = 0.0,
) -> tuple:
    """
    viewing angle (az, el) to sky coordinates (ra, dec)

    Parameters
    ----------
    az_deg : array-like float
         azimuth [degrees clockwise from North]
    el_deg : array-like float
             elevation [degrees above horizon (neglecting aberration)]
    lat_deg : array-like float
              observer latitude [-90, 90]
    lon_deg : array-like float
              observer longitude [-180, 180] (degrees)
    time : datetime.datetime or str, or a list or array of these
           time of observation. Use one time for all, or one time per direction or observer.
    force_non_astropy : bool
        if True, force use of less accurate Numpy implementation even if Astropy is available
    delta_ut1 : float, optional
        UT1-UTC [seconds], for the pure-Python model

    Returns
    -------
    ra_deg : array-like float
         right ascension (degrees)
    dec_deg : array-like float
         declination (degrees)

    References
    ----------
    * Vallado, D. A. (2013). Fundamentals of Astrodynamics and Applications, 4th ed. Microcosm
      Press, section 4.4, without Astropy.
    """

    if force_non_astropy or not have_astropy():
        return vazel2radec(
            az_deg, el_deg, lat_deg, lon_deg, time, delta_ut1=delta_ut1
        )
    else:
        warn_eop_ignored(delta_ut1)
        return azel2radec_astropy(az_deg, el_deg, lat_deg, lon_deg, time)


def azel2radec_astropy(
    az_deg: FloatLike, el_deg: FloatLike, lat_deg: FloatLike, lon_deg: FloatLike, time: TimesLike
) -> tuple:
    """azel2radec using Astropy
    see azel2radec() for description
    """
    from numpy import errstate
    from astropy import units as u
    from astropy.coordinates import ICRS, AltAz, EarthLocation, SkyCoord
    from astropy.time import Time

    az_deg, el_deg, lat_deg, lon_deg, time = _match_observers(
        az_deg, el_deg, lat_deg, lon_deg, time
    )
    # values are NaN for missing times
    with errstate(invalid="ignore"):
        obs = EarthLocation(lat=lat_deg * u.deg, lon=lon_deg * u.deg)

        direc = AltAz(
            location=obs, obstime=Time(time), az=az_deg * u.deg, alt=el_deg * u.deg
        )

        sky = SkyCoord(direc.transform_to(ICRS()))

        return unwrap_scalar(*_missing2nan(sky.ra.deg, sky.dec.deg))


def _match_observers(lon, lat, lat0, lon0, time) -> tuple:
    """For Astropy: if there is more than one observer or time, expand all to the same shape"""

    lon, lat, lat0, lon0 = sequence2array(lon, lat, lat0, lon0)

    time, lon, lat, lat0, lon0 = _match_times(time, lon, lat, lat0, lon0)
    if getattr(lat0, "shape", ()) or getattr(lon0, "shape", ()):
        from numpy import broadcast_arrays

        lon, lat, lat0, lon0 = broadcast_arrays(lon, lat, lat0, lon0)

    return lon, lat, lat0, lon0, time


def radec2azel(
    ra_deg: FloatLike,
    dec_deg: FloatLike,
    lat_deg: FloatLike,
    lon_deg: FloatLike,
    time: TimesLike,
    force_non_astropy: bool = False,
    *,
    delta_ut1: float = 0.0,
) -> tuple:
    """
    sky coordinates (ra, dec) to viewing angle (az, el)

    Parameters
    ----------
    ra_deg : array-like float
         right ascension (degrees)
    dec_deg : array-like float
         declination (degrees)
    lat_deg : array-like float
              observer latitude [-90, 90]
    lon_deg : array-like float
              observer longitude [-180, 180] (degrees)
    time : datetime.datetime or str, or a list or array of these
           time of observation. Use one time for all, or one time per direction or observer.
    force_non_astropy : bool
        if True, force use of less accurate Numpy implementation even if Astropy is available
    delta_ut1 : float, optional
        UT1-UTC [seconds], for the pure-Python model

    Returns
    -------
    az_deg : array-like float
             azimuth [degrees clockwise from North]
    el_deg : array-like float
             elevation [degrees above horizon (neglecting aberration)]

    References
    ----------
    * Vallado, D. A. (2013). Fundamentals of Astrodynamics and Applications, 4th ed. Microcosm
      Press, section 4.4, without Astropy.
    """

    if force_non_astropy or not have_astropy():
        return vradec2azel(
            ra_deg, dec_deg, lat_deg, lon_deg, time, delta_ut1=delta_ut1
        )
    else:
        warn_eop_ignored(delta_ut1)
        return radec2azel_astropy(ra_deg, dec_deg, lat_deg, lon_deg, time)


def radec2azel_astropy(
    ra_deg: FloatLike,
    dec_deg: FloatLike,
    lat_deg: FloatLike,
    lon_deg: FloatLike,
    time: TimesLike,
) -> tuple:
    """
    radec2azel using Astropy
    see radec2azel() for description
    """

    from numpy import errstate
    from astropy import units as u
    from astropy.coordinates import AltAz, Angle, EarthLocation, SkyCoord
    from astropy.time import Time

    ra_deg, dec_deg, lat_deg, lon_deg, time = _match_observers(
        ra_deg, dec_deg, lat_deg, lon_deg, time
    )
    # values are NaN for missing times
    with errstate(invalid="ignore"):
        obs = EarthLocation(lat=lat_deg * u.deg, lon=lon_deg * u.deg)

        points = SkyCoord(
            Angle(ra_deg, unit=u.deg), Angle(dec_deg, unit=u.deg), equinox="J2000.0"
        )

        altaz = points.transform_to(AltAz(location=obs, obstime=Time(time)))

        return unwrap_scalar(*_missing2nan(altaz.az.degree, altaz.alt.degree))
