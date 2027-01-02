"""convert strings to datetime"""

from __future__ import annotations

from datetime import datetime

from .earth_orientation import ensure_utc

try:
    import numpy
except ImportError:
    pass

__all__ = ["str2dt"]


def str2dt(time):
    """
    Converts times in string or list of strings to datetime(s)

    ISO 8601 strings need no other packages. Other formats, such as "January 5, 2020",
    require python-dateutil, which assumes the month is first for dates like 1/5/2020.

    Parameters
    ----------

    time : str or datetime.datetime or numpy.datetime64, or a list, array, pandas or xarray of these

    Results
    -------

    t : datetime.datetime, or list or array of datetime.datetime
    """

    if isinstance(time, datetime):
        return time

    if isinstance(time, str):
        return _parse(time)

    if isinstance(time, (list, tuple)):
        return [str2dt(t) for t in time]

    # pandas, xarray
    if hasattr(time, "to_numpy"):
        time = time.to_numpy()

    if not hasattr(time, "dtype"):
        raise TypeError(f"expected a time, but got {time!r}")

    # 0-D array to scalar
    if getattr(time, "shape", None) == ():
        time = time[()]
        if isinstance(time, (datetime, str)):
            return str2dt(time)

    if time.dtype.kind == "M":
        # NumPy converts to datetime only from microseconds; nanoseconds would become int
        return time.astype("datetime64[us]").astype(datetime)

    if time.size > 0 and isinstance(time.flat[0], str):
        return str2dt(time.tolist())

    return time.astype(datetime)


def times2array(time):
    """
    Convert a list, array, pandas or xarray of times to a UTC datetime64[us] array.
    None is returned for a single time.
    """

    if isinstance(time, (datetime, str)):
        return None

    if isinstance(time, (list, tuple)):
        try:
            time = numpy.array(time, dtype=object)
        except NameError:
            raise ImportError("NumPy is required to use more than one time") from None
    elif hasattr(time, "to_numpy"):
        time = time.to_numpy()

    if not getattr(time, "shape", ()) or not hasattr(time, "dtype"):
        return None

    if time.dtype.kind == "M":
        return time.astype("datetime64[us]")

    if time.dtype.kind not in "OU":
        raise TypeError(f"expected times, but got an array of {time.dtype}")

    utc = []
    for t in time.flat:
        if not isinstance(t, (datetime, str, numpy.datetime64)):
            raise TypeError(f"expected a time, but got {t!r}")
        # the missing time of pandas is a datetime that isn't equal to itself
        t = None if t != t else str2dt(t)
        # None is from NaT
        utc.append(None if t is None else ensure_utc(t).replace(tzinfo=None))

    return numpy.array(utc, dtype="datetime64[us]").reshape(time.shape)


def single_time(time):
    """
    Strings to datetime, for Astropy, which reads few formats and no UTC offsets. Those that only
    Astropy reads, such as day of year, are unchanged, as are other types.
    """

    if getattr(time, "shape", None) == () and hasattr(time, "dtype"):
        time = time[()]

    if isinstance(time, str):
        try:
            return str2dt(time)
        except ValueError:
            pass

    return time


def _parse(time: str) -> datetime:
    """ISO 8601, falling back to python-dateutil for other formats"""

    try:
        return datetime.fromisoformat(time)
    except ValueError:
        try:
            from dateutil.parser import parse
        except ImportError:
            raise ValueError(
                f"{time!r} is not an ISO 8601 time. "
                "To use other formats: pip install python-dateutil"
            ) from None

        return parse(time)
