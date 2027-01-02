"""GPS time: week number and time of week, to and from UTC"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from ._typing import FloatLike, TimesLike
from .earth_orientation import _LEAP_SECONDS, ensure_utc
from .timeconv import str2dt, times2array
from .utils import sequence2array

try:
    import numpy
except ImportError:
    pass

__all__ = ["utc2gps", "gps2utc"]

_EPOCH = datetime(1980, 1, 6, tzinfo=timezone.utc)
_WEEK = 604800
# GPS - UTC from each UTC time on. TAI - GPS is always 19 seconds.
_OFFSETS = tuple((t, total - 19) for t, total in _LEAP_SECONDS if total >= 19)


def utc2gps(time: TimesLike, leap_seconds: float | None = None) -> tuple:
    """
    UTC to GPS week and time of week

    Parameters
    ----------
    time : datetime.datetime or array-like
        time in UTC
    leap_seconds : float, optional
        GPS time minus UTC [seconds], which is 18 since 2017. The default is from a table of all leap
        seconds that were announced before this version of PyMap3D.

    Results
    -------
    week : array-like int
        weeks since 1980-01-06, without rollover
    tow : array-like float
        time of week [seconds], from 0 to 604800. NaN for missing times (NaT).

    Receivers and navigation messages often give the week modulo 1024, or 8192 for newer messages. Times are
    to the microsecond.

    Galileo uses the same time within nanoseconds. That of BeiDou is 14 seconds less.

    References
    ----------
    * IS-GPS-200N (2022). NAVSTAR GPS Space Segment/Navigation User Segment Interfaces, section 3.3.4.
      https://www.gps.gov/technical/icwg/
    * IERS. List of leap seconds. https://hpiers.obspm.fr/iers/bul/bulc/ntp/leap-seconds.list
    """

    _check_leap_seconds(leap_seconds)
    times = times2array(time)
    if times is None:
        t = str2dt(time)
        if not isinstance(t, datetime) or t != t:
            raise ValueError(f"{time!r} is not a time")
        t = ensure_utc(t)
        if t < _EPOCH:
            raise ValueError("GPS time starts at 1980-01-06")
        offset = leap_seconds
        if offset is None:
            offset = [o for start, o in _OFFSETS if t >= start][-1]
        since = t - _EPOCH + timedelta(seconds=offset)
        week = since // timedelta(seconds=_WEEK)
        return week, (since - week * timedelta(seconds=_WEEK)).total_seconds()

    since = times - _datetime64(_EPOCH)
    missing = numpy.isnat(times)
    if (since[~missing] < numpy.timedelta64(0, "us")).any():
        raise ValueError("GPS time starts at 1980-01-06")
    micro = numpy.where(missing, 0, since.astype("int64"))
    if leap_seconds is None:
        starts = numpy.array([_datetime64(start) for start, _ in _OFFSETS])
        index = numpy.maximum(numpy.searchsorted(starts, times, side="right") - 1, 0)
        add = numpy.array([o for _, o in _OFFSETS])[numpy.where(missing, 0, index)] * 1000000
    else:
        add = round(leap_seconds * 1e6)
    week, rest = numpy.divmod(micro + add, _WEEK * 1000000)

    return numpy.where(missing, 0, week), numpy.where(missing, numpy.nan, rest / 1e6)


def gps2utc(week: Any, tow: FloatLike, leap_seconds: float | None = None) -> Any:
    """
    GPS week and time of week to UTC

    Parameters
    ----------
    week : array-like int
        weeks since 1980-01-06. If the week is modulo 1024, add 2048 for times from April 2019 to
        November 2038.
    tow : array-like float
        time of week [seconds]
    leap_seconds : float, optional
        GPS time minus UTC [seconds], which is 18 since 2017. The default is from a table of all leap
        seconds that were announced before this version of PyMap3D.

    Results
    -------
    time : datetime.datetime or array of numpy.datetime64
        time in UTC, to the microsecond. Missing (NaT) in an array for NaN.

    A leap second, 23:59:60, can't be expressed and is given as the first second of the next day.

    References
    ----------
    * IS-GPS-200N (2022). NAVSTAR GPS Space Segment/Navigation User Segment Interfaces, section 3.3.4.
      https://www.gps.gov/technical/icwg/
    * IERS. List of leap seconds. https://hpiers.obspm.fr/iers/bul/bulc/ntp/leap-seconds.list
    """

    week, tow = sequence2array(week, tow)
    _check_leap_seconds(leap_seconds)
    # NaN isn't equal to itself
    part = (week % 1 != 0) & (week == week)
    if part.any() if hasattr(part, "any") else part:
        raise ValueError("week must be a whole number")

    if not getattr(week, "shape", ()) and not getattr(tow, "shape", ()):
        gps = _EPOCH + timedelta(seconds=int(week) * _WEEK) + timedelta(seconds=float(tow))
        if gps < _EPOCH:
            raise ValueError("GPS time starts at 1980-01-06")
        if leap_seconds is None:
            leap_seconds = [o for t, o in _OFFSETS if gps >= t + timedelta(seconds=o)][-1]
        return gps - timedelta(seconds=leap_seconds)

    week, tow = numpy.broadcast_arrays(week, numpy.asarray(tow, dtype=float))
    missing = ~numpy.isfinite(tow) | (week != week)
    week, tow = numpy.where(missing, 0, week), numpy.where(missing, 0.0, tow)
    micro = week.astype("int64") * _WEEK * 1000000 + numpy.rint(tow * 1e6).astype("int64")
    if (micro < 0).any():
        raise ValueError("GPS time starts at 1980-01-06")
    gps = _datetime64(_EPOCH) + micro.astype("timedelta64[us]")
    if leap_seconds is None:
        starts = numpy.array([_datetime64(t + timedelta(seconds=o)) for t, o in _OFFSETS])
        index = numpy.maximum(numpy.searchsorted(starts, gps, side="right") - 1, 0)
        less = numpy.array([o for _, o in _OFFSETS])[index] * 1000000
    else:
        less = round(leap_seconds * 1e6)

    return numpy.where(
        missing, numpy.datetime64("NaT"), gps - numpy.asarray(less, "timedelta64[us]")
    )


def _check_leap_seconds(value: Any) -> None:
    if getattr(value, "shape", ()) or isinstance(value, (list, tuple)):
        raise TypeError("leap_seconds must be one number")


def _datetime64(time: datetime):
    return numpy.datetime64(time.replace(tzinfo=None), "us")
