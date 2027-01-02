"""How near two moving objects get to each other"""

from __future__ import annotations

from bisect import bisect_right
from math import ceil, isfinite
from typing import Any

from ._profile import altitudes, position
from .ellipsoid import Ellipsoid
from .los import _dot, _where
from .mathfun import radians, sqrt
from .paths import _segments

try:
    import numpy
except ImportError:
    pass

__all__ = ["closest_approach"]

# longest distance that either object moves in a step [meters]
_STEP = 100e3


def closest_approach(
    time1,
    lats1,
    lons1,
    alts1,
    time2,
    lats2,
    lons2,
    alts2,
    ell: Ellipsoid | None = None,
    deg: bool = True,
) -> tuple:
    """
    When two moving objects are nearest to each other, and how near

    Between the points of a track, an object follows the geodesic at constant ground speed, and climbs
    or descends at a constant rate.

    Parameters
    ----------
    time1 : sequence of float or datetime
        time at each point of the first track, at least two, each later than the one before. Numbers
        may have any unit and origin that are the same for both tracks.
    lats1 : sequence of float
        geodetic latitudes of the first track
    lons1 : sequence of float
        geodetic longitudes of the first track
    alts1 : sequence of float
        altitudes of the first track above the ellipsoid [meters]
    time2 : sequence of float or datetime
        time at each point of the second track, which may be at other times than the first
    lats2 : sequence of float
        geodetic latitudes of the second track
    lons2 : sequence of float
        geodetic longitudes of the second track
    alts2 : sequence of float
        altitudes of the second track above the ellipsoid [meters]
    ell : Ellipsoid, optional
        reference ellipsoid
    deg : bool, optional
        degrees input/output  (False: radians in/out)

    Results
    -------
    time : float or datetime
        when they are nearest, the first time if there are several. Only the time that both tracks have
        in common is considered.
    dist : float
        distance between them in a straight line [meters]
    lat1 : float
        geodetic latitude of the first object at that time
    lon1 : float
        geodetic longitude of the first object
    alt1 : float
        altitude of the first object [meters]
    lat2 : float
        geodetic latitude of the second object
    lon2 : float
        geodetic longitude of the second object
    alt2 : float
        altitude of the second object [meters]

    Raises ValueError if the tracks have no time in common. The smallest distance often isn't the most
    important time if horizontal and vertical separation have different limits: for these, compare
    positions at many times.

    Datetimes may be from ``datetime``, NumPy or pandas. To find where two paths are nearest at any
    time, use ``path_nearest()``.
    """

    seconds1, seconds2, restore = _seconds(time1, time2)
    first = _Track(seconds1, lats1, lons1, alts1, ell, deg)
    second = _Track(seconds2, lats2, lons2, alts2, ell, deg)

    start = max(seconds1[0], seconds2[0])
    stop = min(seconds1[-1], seconds2[-1])
    if start > stop:
        raise ValueError("the tracks have no time in common")

    # Times at which either of them turns, and some between if they go far, so that there is one
    # minimum at most in each interval
    turns = sorted({start, stop, *(t for t in (*seconds1, *seconds2) if start < t < stop)})
    times = [start]
    for a, b in zip(turns, turns[1:]):
        far = max(track.distance(a, b) for track in (first, second))
        count = max(1, ceil(far / _STEP))
        times += [a + (b - a) * i / count for i in range(1, count)] + [b]
    intervals: Any = list(zip(times, times[1:])) or [(start, start)]

    try:
        lower, upper = (numpy.asarray(v) for v in zip(*intervals))
        found = [
            v.tolist() for v in numpy.broadcast_arrays(*_nearest(first, second, lower, upper, ell))
        ]
        candidates = list(zip(*found))
    except NameError:
        candidates = [_nearest(first, second, a, b, ell) for a, b in intervals]
    # differences by rounding don't matter
    least = min(gap for gap, _ in candidates)
    time = min(t for gap, t in candidates if gap <= least + 1e-7)

    (lat1, lon1, alt1, p), (lat2, lon2, alt2, q) = (
        track.state(time, time, ell)[:4] for track in (first, second)
    )
    offset = tuple(a - b for a, b in zip(p, q))
    out = [sqrt(_dot(offset, offset)), lat1, lon1, alt1, lat2, lon2, alt2]
    if not deg:
        for i in (1, 2, 4, 5):
            out[i] = radians(out[i])

    return (restore(time), *(float(v) for v in out))


def _nearest(first: _Track, second: _Track, lower, upper, ell) -> tuple:
    """Least distance in each interval of time, and when"""

    def relative(t) -> tuple:
        *_, p, v1 = first.state(t, middle, ell)
        *_, q, v2 = second.state(t, middle, ell)
        offset = tuple(a - b for a, b in zip(p, q))
        speed = tuple(a - b for a, b in zip(v1, v2))
        return sqrt(_dot(offset, offset)), _dot(offset, speed), _dot(speed, speed)

    middle = (lower + upper) / 2
    gap1, slope1, _ = relative(lower)
    gap2, slope2, _ = relative(upper)
    best = _where(gap2 < gap1, gap2, gap1)
    time = _where(gap2 < gap1, upper, lower)

    # it's between them only if they get nearer at the start and farther at the end
    between = (slope1 < 0) & (slope2 > 0)
    low, high, t = lower, upper, middle
    for _ in range(60):
        _, slope, square = relative(t)
        low, high = _where(slope <= 0, t, low), _where(slope >= 0, t, high)
        # exact for straight lines at constant speed
        new = t - slope / _where(square > 0, square, 1.0)
        new = _where((new >= low) & (new <= high), new, (low + high) / 2)
        move = _where(between, abs(new - t) * sqrt(square), 0.0)
        t = new
        if (move.max() if hasattr(move, "max") else move) < 1e-7:
            break
    gap, _, _ = relative(t)
    better = between & (gap < best)

    return _where(better, gap, best), _where(better, t, time)


class _Track:
    def __init__(self, seconds: list, lats, lons, alts, ell, deg: bool):
        segments = _segments(lats, lons, ell, deg)
        alts = altitudes(alts, len(segments) + 1)
        if len(seconds) != len(alts):
            raise ValueError("a track needs as many times as latitudes")
        if not all(b > a for a, b in zip(seconds, seconds[1:])):
            raise ValueError("the times of a track have to increase")
        self.seconds = seconds
        self.pieces = [
            (lat, lon, azim, length, h1, h2 - h1)
            for (lat, lon, _, _, azim, length), h1, h2 in zip(segments, alts, alts[1:])
        ]

    def _index(self, time):
        if hasattr(time, "shape"):
            return numpy.searchsorted(self.seconds[1:-1], time, side="right")
        return bisect_right(self.seconds, time, 1, len(self.seconds) - 1) - 1

    def distance(self, start: float, stop: float) -> float:
        """Distance moved between two times of the same segment"""

        i = self._index((start + stop) / 2)
        duration = self.seconds[i + 1] - self.seconds[i]
        _, _, _, length, _, rise = self.pieces[i]
        return (length + abs(rise)) * (stop - start) / duration

    def state(self, time, inside, ell) -> tuple:
        """
        Latitude, longitude, altitude, ECEF position and velocity at a time

        ``inside`` is a time in the same segment, since two of them meet at each point.
        """

        i = self._index(inside)
        seconds: Any
        if hasattr(i, "shape"):
            piece = tuple(numpy.asarray(v)[i] for v in zip(*self.pieces))
            seconds = numpy.asarray(self.seconds)
        else:
            piece, seconds = self.pieces[i], self.seconds
        duration = seconds[i + 1] - seconds[i]
        lat, lon, _, h, p, rate, _ = position(piece, (time - seconds[i]) / duration, ell)

        return lat, lon, h, p, tuple(v / duration for v in rate)


def _seconds(time1, time2) -> tuple:
    """Times as numbers, relative to the first, and a function to convert back"""

    time1, time2 = list(time1), list(time2)
    if not time1 or not time2:
        raise ValueError("a track needs at least two points")
    origin = time1[0]
    if hasattr(origin, "to_pydatetime") or hasattr(origin, "isoformat"):
        from datetime import timedelta

        def numbers(values) -> list:
            return [(t - origin).total_seconds() for t in values]

        def restore(seconds: float):
            return origin + timedelta(seconds=seconds)

    elif hasattr(origin, "dtype") and origin.dtype.kind == "M":

        def numbers(values) -> list:
            return [float((t - origin) / numpy.timedelta64(1, "s")) for t in values]

        def restore(seconds: float):
            return origin + numpy.timedelta64(round(seconds * 1e9), "ns")

    else:

        def numbers(values) -> list:
            return [float(t) - float(origin) for t in values]

        def restore(seconds: float):
            return float(origin) + seconds

    out = numbers(time1), numbers(time2)
    if not all(isfinite(t) for values in out for t in values):
        raise ValueError("the times of a track can't be NaN or infinite")

    return (*out, restore)
