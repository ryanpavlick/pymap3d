"""
Paths with altitude, shared by the functions for paths, polygons and tracks

Between two points, a path follows the geodesic, and its altitude changes in proportion to ground
distance. It is divided into pieces that are short enough to have a single nearest point.
"""

from __future__ import annotations

from bisect import bisect_right
from math import ceil, isfinite, nan
from typing import Any

from .ecef import enu2uvw, geodetic2ecef
from .ellipsoid import Ellipsoid
from .karney import geodesic_direct
from .los import _dot, _where
from .mathfun import cos, radians, sin, sqrt
from .rcurve import meridian, transverse

try:
    import numpy
except ImportError:
    pass

# longest piece [meters]
_PIECE = 500e3

# positions and weights for Gaussian quadrature from 0 to 1
_NODES = (
    (0.033765242898424, 0.0856622461895852),
    (0.1693953067668677, 0.1803807865240693),
    (0.3806904069584015, 0.2339569672863455),
    (0.6193095930415985, 0.2339569672863455),
    (0.8306046932331323, 0.1803807865240693),
    (0.966234757101576, 0.0856622461895852),
)


def altitudes(alts, count: int) -> list[float]:
    """Altitudes of the points of a path as floats"""

    alts = [float(v) for v in alts]
    if len(alts) != count:
        raise ValueError("a path needs as many altitudes as latitudes")
    if not all(isfinite(v) for v in alts):
        raise ValueError("the altitudes of a path can't be NaN or infinite")

    return alts


def pieces_of(length: float) -> int:
    """Number of pieces that a segment is divided into"""

    return max(1, ceil(length / _PIECE))


def position(piece: tuple, u, ell) -> tuple:
    """
    Position at a fraction of a piece, and its derivative with respect to that fraction

    Returns latitude, longitude, azimuth, altitude, ECEF position, derivative, and up.
    """

    lat, lon, azim, length, low, rise = piece
    lat, lon, azim = geodesic_direct(lat, lon, azim, u * length, ell=ell)
    h = low + u * rise
    north, east = _stretch(lat, azim, h, length, ell)

    return (
        lat,
        lon,
        azim,
        h,
        geodetic2ecef(lat, lon, h, ell),
        enu2uvw(east, north, rise, lat, lon),
        enu2uvw(0.0, 0.0, 1.0, lat, lon),
    )


def _stretch(lat, azim, h, length, ell) -> tuple:
    """North and east components of ground distance, at an altitude where the curve is longer"""

    azim = radians(azim)
    north = length * cos(azim) * (1 + h / meridian(lat, ell))
    east = length * sin(azim) * (1 + h / transverse(lat, ell))

    return north, east


def reach(piece: tuple, u, ell):
    """Distance from the start of a piece to a fraction of it, including the change of altitude"""

    lat, lon, azim, length, low, rise = piece
    total = 0.0
    for node, weight in _NODES:
        v = u * node
        la, _, az = geodesic_direct(lat, lon, azim, v * length, ell=ell)
        north, east = _stretch(la, az, low + v * rise, length, ell)
        total = total + weight * sqrt(north**2 + east**2 + rise**2)

    return total * u


def nearest_fraction(piece: tuple, target: tuple, ell):
    """
    Fraction of a piece that is nearest to a point in ECEF coordinates

    The point must be nearer to some of the piece than to its ends.
    """

    low, high = 0.0, 1.0
    _, _, _, length, _, rise = piece
    size = sqrt(length**2 + rise**2)
    u: Any = 0.5
    for _ in range(60):
        *_, p, rate, up = position(piece, u, ell)
        offset = tuple(a - b for a, b in zip(target, p))
        slope = _dot(offset, rate)
        low, high = _where(slope >= 0, u, low), _where(slope <= 0, u, high)
        # Newton's method, with the radius of curvature about that of the Earth
        second = _dot(rate, rate) + _dot(offset, up) * length**2 / 6371e3
        new = u + slope / _where(second > 0, second, 1.0)
        good = (second > 0) & (new >= low) & (new <= high)
        new = _where(good, new, (low + high) / 2)
        step = abs(new - u) * size
        u = new
        if (step.max(initial=0.0) if hasattr(step, "shape") else step) < 1e-7:
            break

    return u


class Profile:
    """A path with altitude, from its segments as given by ``paths._segments()``"""

    def __init__(self, segments: list, alts, ell: Ellipsoid | None):
        alts = altitudes(alts, len(segments) + 1)
        self.ell = ell

        pieces: list = []
        for (lat, lon, _, _, azim, length), h1, h2 in zip(segments, alts, alts[1:]):
            if length == 0 and h1 == h2:
                continue
            count = pieces_of(length)
            size, rise = length / count, (h2 - h1) / count
            for i in range(count):
                la, lo, az = (
                    (lat, lon, azim)
                    if i == 0
                    else geodesic_direct(lat, lon, azim, i * size, ell=ell)
                )
                pieces.append((float(la), float(lo), float(az), size, h1 + i * rise, rise))
        if not pieces:
            lat, lon, _, _, azim, _ = segments[0]
            pieces.append((lat, lon, azim, 0.0, alts[0], 0.0))

        # where the path goes straight up or down, it has the next direction, or else the last
        azim = None
        for i in range(len(pieces) - 1, -1, -1):
            if pieces[i][3] > 0:
                azim = pieces[i][2]
            elif azim is not None:
                pieces[i] = (*pieces[i][:2], azim, *pieces[i][3:])
        self._last_direction(pieces)

        self.pieces = pieces
        try:
            columns = tuple(numpy.asarray(v) for v in zip(*pieces))
            lengths = reach(columns, numpy.ones(len(pieces)), ell).tolist()
        except NameError:
            lengths = [reach(piece, 1.0, ell) for piece in pieces]
        # distance to the start of each piece and to the end: on the ground, and along the path
        self.ground, self.along = [0.0], [0.0]
        for piece, length in zip(pieces, lengths):
            self.ground.append(self.ground[-1] + piece[3])
            self.along.append(self.along[-1] + length)

    def _last_direction(self, pieces: list) -> None:
        """Pieces straight up or down at the end keep the direction at the end of the one before"""

        i = len(pieces)
        while i and pieces[i - 1][3] == 0:
            i -= 1
        if 0 < i < len(pieces):
            lat, lon, azim, length = pieces[i - 1][:4]
            _, _, azim = geodesic_direct(lat, lon, azim, length, ell=self.ell)
            for j in range(i, len(pieces)):
                pieces[j] = (*pieces[j][:2], float(azim), *pieces[j][3:])

    def select(self, i) -> tuple:
        """Columns of one piece, or of an array of them"""

        if hasattr(i, "shape"):
            return tuple(numpy.asarray(v)[i] for v in zip(*self.pieces))
        return self.pieces[i]

    def _index(self, starts: list, value):
        """Piece at a distance, the later one where two meet"""

        if hasattr(value, "shape"):
            return numpy.searchsorted(starts[1:-1], value, side="right")
        return bisect_right(starts, value, 1, len(starts) - 1) - 1

    def _level(self, end: bool) -> float:
        """Distance at the altitude of the start or end for each meter on the ground"""

        lat, lon, azim, length, low, rise = self.pieces[-1 if end else 0]
        if end:
            lat, lon, azim = geodesic_direct(lat, lon, azim, length, ell=self.ell)
            low += rise
        north, east = _stretch(lat, azim, low, 1.0, self.ell)
        return float(sqrt(north**2 + east**2))

    def from_ground(self, ground) -> tuple:
        """
        Distance along the path, and altitude, from ground distance

        The path goes on at the same altitude before its start and after its end.
        """

        total = self.ground[-1]
        i = self._index(self.ground, ground)
        piece = self.select(i)
        start, base = self._at(self.ground, i), self._at(self.along, i)
        length = piece[3]
        flat = length == 0
        u = _where(flat, 1.0, (ground - start) / _where(flat, 1.0, length))
        u = _limit(u)
        along = base + reach(piece, u, self.ell)
        before, after = ground < 0, ground > total
        along = _where(before, ground * self._level(False), along)
        along = _where(after, self.along[-1] + (ground - total) * self._level(True), along)
        alt = piece[4] + u * piece[5]
        # the start of a path that begins by going straight up
        alt = _where(before, self.pieces[0][4], alt)

        return along, alt

    def from_along(self, along) -> tuple:
        """Piece, fraction of it, and ground distance past the ends, from distance along the path"""

        i = self._index(self.along, along)
        piece = self.select(i)
        start, end = self._at(self.along, i), self._at(self.along, i + 1)
        size = _where(end > start, end - start, 1.0)
        want = _limit((along - start) / size) * size
        u = want / size
        for _ in range(4):
            u = _limit(u + (want - reach(piece, u, self.ell)) / size)
        before, after = along < 0, along > self.along[-1]
        beyond = _where(before, along / self._level(False), 0.0)
        beyond = _where(after, (along - self.along[-1]) / self._level(True), beyond)
        u = _where(after, 1.0, u)

        return piece, u, beyond

    @staticmethod
    def _at(values: list, i):
        return numpy.asarray(values)[i] if hasattr(i, "shape") else values[i]

    def nearest(self, lat0, lon0, alt0) -> tuple:
        """
        Nearest point to each of some points, in a straight line

        Returns latitude, longitude, distance, distance along the path and altitude.
        """

        if hasattr(lat0, "shape") and lat0.shape:
            return self._nearest_arrays(lat0, lon0, alt0)

        if not all(isfinite(v) for v in (lat0, lon0, alt0)):
            return nan, nan, nan, nan, nan
        target = geodetic2ecef(lat0, lon0, alt0, self.ell)
        best: tuple = (float("inf"), 0, 0.0)
        ends = []
        for i, piece in enumerate(self.pieces):
            states = [position(piece, u, self.ell) for u in (0.0, 1.0)]
            offsets = [tuple(a - b for a, b in zip(target, s[4])) for s in states]
            gaps = [sqrt(_dot(d, d)) for d in offsets]
            ends.append((gaps, [_dot(d, s[5]) for d, s in zip(offsets, states)]))
            best = min(best, (gaps[0], i, 0.0), (gaps[1], i, 1.0))
        for i, (gaps, slopes) in enumerate(ends):
            bound = (gaps[0] + gaps[1] - self.along[i + 1] + self.along[i]) / 2
            if slopes[0] > 0 > slopes[1] and bound <= best[0]:
                u = nearest_fraction(self.pieces[i], target, self.ell)
                p = position(self.pieces[i], u, self.ell)[4]
                offset = tuple(a - b for a, b in zip(target, p))
                best = min(best, (sqrt(_dot(offset, offset)), i, u))
        dist, i, u = best
        lat, lon, _, h, *_ = position(self.pieces[i], u, self.ell)

        return lat, lon, dist, self.along[i] + reach(self.pieces[i], u, self.ell), h

    def _nearest_arrays(self, lat0, lon0, alt0) -> tuple:
        shape = lat0.shape
        lat0, lon0, alt0 = (numpy.ravel(v) for v in (lat0, lon0, alt0))
        known = numpy.flatnonzero(numpy.isfinite(lat0 + lon0 + alt0))
        count = len(self.pieces)
        columns = self.select(numpy.arange(count))
        states = [position(columns, numpy.full(count, u), self.ell) for u in (0.0, 1.0)]
        size = numpy.diff(self.along)

        out = numpy.full((5, lat0.size), nan)
        # limit the use of memory
        step = max(1, 1_000_000 // count)
        for first in range(0, known.size, step):
            chosen = known[first : first + step]
            target = geodetic2ecef(lat0[chosen], lon0[chosen], alt0[chosen], self.ell)
            gaps, slopes = [], []
            for state in states:
                offset = tuple(a[:, None] - b for a, b in zip(target, state[4]))
                gaps.append(numpy.sqrt(_dot(offset, offset)))
                slopes.append(_dot(offset, state[5]))
            rows = numpy.arange(chosen.size)
            at_end = gaps[1].min(axis=1) < gaps[0].min(axis=1)
            piece = numpy.where(at_end, gaps[1].argmin(axis=1), gaps[0].argmin(axis=1))
            u = 1.0 * at_end
            dist = numpy.where(at_end, gaps[1][rows, piece], gaps[0][rows, piece])

            # no point of a piece can be nearer than this
            bound = (gaps[0] + gaps[1] - size) / 2
            i, j = numpy.nonzero((bound <= dist[:, None]) & (slopes[0] > 0) & (slopes[1] < 0))
            near = tuple(v[i] for v in target)
            pieces = self.select(j)
            v = nearest_fraction(pieces, near, self.ell) * numpy.ones(i.size)
            p = position(pieces, v, self.ell)[4]
            offset = tuple(a - b for a, b in zip(near, p))
            gap = numpy.sqrt(_dot(offset, offset))
            # write the farthest first, so that the nearest is kept
            order = numpy.argsort(-gap, kind="stable")
            order = order[gap[order] < dist[i[order]]]
            piece[i[order]], u[i[order]], dist[i[order]] = j[order], v[order], gap[order]

            pieces = self.select(piece)
            lat, lon, _, h, *_ = position(pieces, u, self.ell)
            along = numpy.asarray(self.along)[piece] + reach(pieces, u, self.ell)
            out[:, chosen] = lat, lon, dist, along, h

        return tuple(v.reshape(shape) for v in out)


def _limit(u):
    return numpy.clip(u, 0.0, 1.0) if hasattr(u, "shape") else min(max(u, 0.0), 1.0)
