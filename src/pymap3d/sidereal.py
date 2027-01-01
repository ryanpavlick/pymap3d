"""manipulations of sidereal time"""

from __future__ import annotations

from datetime import datetime
from math import tau

from ._astropy import have_astropy
from ._typing import FloatLike, DatetimeLike
from .timeconv import single_time, str2dt, times2array
from .utils import sequence2array
from .earth_orientation import (
    greenwich_apparent_sidereal_time,
    greenwich_mean_sidereal_time,
    juliandate as _juliandate,
    ut1_tt_juliandate,
    warn_eop_ignored,
)

__all__ = ["datetime2sidereal", "juliandate", "greenwichsrt"]


def datetime2sidereal(
    time: DatetimeLike,
    lon_radians: FloatLike,
    force_non_astropy: bool = False,
    *,
    delta_ut1: float = 0.0,
):
    """
    Convert ``datetime`` to local sidereal time

    Parameters
    ----------
    time : datetime.datetime
        time to convert
    lon_radians : array-like float
        longitude (radians)
    force_non_astropy : bool
        if True, force use of less accurate Numpy implementation even if Astropy is available
    delta_ut1 : float, optional
        UT1-UTC in seconds for the pure-Python path. Defaults to ``0.0``.

    Results
    -------

    tsr : array-like float
        Local sidereal time

    References
    ----------
    * Vallado, D. A. (2013). Fundamentals of Astrodynamics and Applications, 4th ed. Microcosm
      Press.
    """

    (lon_radians,) = sequence2array(lon_radians)

    if isinstance(time, (tuple, list)):
        return [
            datetime2sidereal(
                t,
                lon_radians,
                force_non_astropy=force_non_astropy,
                delta_ut1=delta_ut1,
            )
            for t in time
        ]

    if not force_non_astropy and have_astropy():
        warn_eop_ignored(delta_ut1)
        return datetime2sidereal_astropy(time, lon_radians)
    else:
        return datetime2sidereal_vallado(time, lon_radians, delta_ut1=delta_ut1)


def datetime2sidereal_astropy(t: DatetimeLike, lon_radians: FloatLike):
    """datetime to sidereal time using astropy
    see datetime2sidereal() for description
    """

    import astropy.units as u
    from astropy.coordinates import Longitude
    from astropy.time import Time

    at = Time(single_time(t))
    tsr = at.sidereal_time(
        kind="apparent", longitude=Longitude(lon_radians, unit=u.radian)
    )
    return tsr.radian


def datetime2sidereal_vallado(
    t: DatetimeLike, lon_radians: FloatLike, *, delta_ut1: float = 0.0
):
    """datetime to sidereal time using Vallado methods
    see datetime2sidereal() for description
    """

    times = times2array(t)
    jd_ut1, jd_tt = ut1_tt_juliandate(str2dt(t) if times is None else times, delta_ut1)
    gst = greenwich_apparent_sidereal_time(jd_ut1, jd_tt)
    return (gst + lon_radians) % tau


def juliandate(time: datetime) -> float:
    """
    Python datetime to Julian time (days since Jan 1, 4713 BCE)

    Parameters
    ----------

    time : datetime.datetime
        time to convert

    Results
    -------

    jd : float
        Julian date (days since Jan 1, 4713 BCE)

    References
    ----------
    * Vallado, D. A. (2013). Fundamentals of Astrodynamics and Applications, 4th ed. Microcosm
      Press, p. 187.
    * Meeus, J. (1991). Astronomical Algorithms. Willmann-Bell, eq. 7.1, p. 61.
    """
    if isinstance(time, (tuple, list)):
        return list(map(juliandate, time))

    return _juliandate(time)


def greenwichsrt(Jdate: float):
    """
    Convert Julian time to sidereal time

    Parameters
    ----------

    Jdate: float
        Julian date (since Jan 1, 4713 BCE)

    Results
    -------

    tsr : float
        Sidereal time

    References
    ----------
    * Vallado, D. A. (2013). Fundamentals of Astrodynamics and Applications, 4th ed. Microcosm
      Press.
    """
    if isinstance(Jdate, (tuple, list)):
        return list(map(greenwichsrt, Jdate))

    return greenwich_mean_sidereal_time(Jdate)
