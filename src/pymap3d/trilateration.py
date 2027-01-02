"""Position from distances to known places, or from arrival times of a signal"""

from __future__ import annotations

from typing import Any

from ._typing import FloatLike
from .ecef import ecef2geodetic, geodetic2ecef
from .ellipsoid import Ellipsoid
from .utils import sequence2array, unwrap_scalar

try:
    import numpy
except ImportError:
    pass

__all__ = ["trilaterate"]

# stations with a mean altitude above this are satellites [meters]
_SPACE = 100e3
# smallest singular value of the partial derivatives at which a position is well defined
_SINGULAR = 1e-6
# A position with a smaller one is well defined if the sum of squares grows by more than _FLAT at a distance
# of _NUDGE, in units of the size of the network
_NUDGE = 1e-2
_FLAT = 1e-12
# largest distance of the target, in units of the size of the network of stations
_FAR = 1e4


def trilaterate(
    lat0: FloatLike,
    lon0: FloatLike,
    h0: FloatLike,
    srange: FloatLike,
    *,
    offset: bool = False,
    near: tuple | None = None,
    alt: FloatLike | None = None,
    ell: Ellipsoid | None = None,
    deg: bool = True,
) -> tuple:
    """
    Position of a target from its slant range to three or more stations, or from the times that a
    signal arrives at four or more (multilateration)

    This is the position with the least sum of squared errors of the ranges. NumPy is required.

    Parameters
    ----------
    lat0 : array-like float
        geodetic latitude of each station. The first dimension is stations. Others, such as time,
        are kept in the results.
    lon0 : array-like float
        geodetic longitude of each station
    h0 : array-like float
        altitude of each station above the ellipsoid [meters]
    srange : array-like float
        straight distance from each station to the target [meters]
    offset : bool, optional
        All ranges have the same unknown error, which is found too. This needs one more station. Use it
        for pseudoranges of satellite navigation, and for differences of arrival time (TDOA):
        arrival times at the stations, such as since the first one, times the speed of light.
    near : tuple, optional
        latitude, longitude and altitude near to the target, to choose between two positions
        that fit the ranges
    alt : array-like float, optional
        altitude of the target above the ellipsoid [meters], if it is known, such as for a vehicle or
        transmitter on the ground. This needs one station less.
    ell : Ellipsoid, optional
        reference ellipsoid
    deg : bool, optional
        degrees input/output  (False: radians in/out)

    Results
    -------
    lat : array-like float
        geodetic latitude of the target
    lon : array-like float
        geodetic longitude of the target
    alt : array-like float
        altitude of the target above the ellipsoid [meters]
    error : array-like float
        the error that all ranges have [meters]. Zero if ``offset`` is False.
    miss : array-like float
        root mean square difference between the ranges and those from the position found [meters].
        Zero if they agree. It is large if the ranges can't be from one place.

    Stations with NaN values aren't used. Results are NaN if there are too few, or if the stations and
    the target don't determine a position, such as stations on a line. Results are also NaN where ``near``
    or ``alt`` is.

    Stations that are on a plane can't tell which side of it the target is on. This includes any three
    stations, and nearly all stations on the ground. Of two positions that fit about equally, the
    result is the higher one for stations below 100 km of altitude, and the one nearest to the surface
    for satellites. Use ``near`` for a target that is below stations on aircraft.

    For a target near to the plane of the stations, such as both on the ground, the altitude is
    uncertain: small errors of the ranges change it a lot. Give ``alt`` if it is known, which makes the
    horizontal position better too. Of two positions that fit about equally, the result is then the one
    nearest to the middle of the stations. Two stations always have two, so they need ``near``.

    Ranges must be corrected for the atmosphere and for clocks of satellites. The Earth turns while a
    signal travels from a satellite: see ``pymap3d.signals.signal_path()``.

    If all stations are fixed, give lat0, lon0 and h0 a last dimension of length 1 for each other
    dimension of srange.

    References
    ----------
    * Bancroft, S. (1985). An algebraic solution of the GPS equations. IEEE Transactions on Aerospace
      and Electronic Systems AES-21(1), 56-59. https://doi.org/10.1109/TAES.1985.310538
    * Foy, W. H. (1976). Position-location solutions by Taylor-series estimation. IEEE Transactions
      on Aerospace and Electronic Systems AES-12(2), 187-194.
      https://doi.org/10.1109/TAES.1976.308294
    """

    try:
        values = [numpy.asarray(v, dtype=float) for v in sequence2array(lat0, lon0, h0, srange)]
    except NameError:
        raise ImportError("trilaterate() needs NumPy") from None

    if any(v.ndim == 0 for v in values):
        raise ValueError("lat0, lon0, h0 and srange must have a value for each station")
    if len({len(v) for v in values}) != 1:
        raise ValueError("lat0, lon0, h0 and srange must have the same number of stations")
    least = (4 if offset else 3) - (alt is not None)
    if len(values[0]) < least:
        raise ValueError(f"at least {least} stations are needed")
    if least == 2 and len(values[0]) == 2 and near is None:
        raise ValueError("two stations give two positions, so near is needed to choose one")
    if near is not None and len(near) != 3:
        raise ValueError("near must be a latitude, longitude and altitude")

    # stations are the last dimension from here on
    lat, lon, h, r = (numpy.moveaxis(v, 0, -1) for v in numpy.broadcast_arrays(*values))
    used = numpy.isfinite(lat + lon + h + r)
    if not offset:
        used = used & (r >= 0)
    lat, lon, h, r = (numpy.where(used, v, 0.0) for v in (lat, lon, h, r))
    w = used.astype(float)
    count = w.sum(axis=-1)
    n = numpy.maximum(count, 1.0)

    p = numpy.stack(geodetic2ecef(lat, lon, h, ell, deg=deg), axis=-1)
    # relative to the middle of the stations, to keep precision, and in units of their mean distance
    middle = (w[..., None] * p).sum(axis=-2) / n[..., None]
    p = w[..., None] * (p - middle[..., None, :])
    size = numpy.sqrt((p**2).sum(axis=(-2, -1)) / n)
    size = numpy.where(size > 0, size, 1.0)
    p = p / size[..., None, None]
    r = r / size[..., None]
    space = (w * h).sum(axis=-1) / n > _SPACE

    # with two stations, near is needed
    known = (count >= least) & ((count > 2) | (near is not None))

    surface = None
    if alt is not None:
        height = numpy.asarray(alt, dtype=float)
        known = known & numpy.isfinite(height)
        height = numpy.broadcast_to(numpy.where(numpy.isfinite(height), height, 0.0), count.shape)

        def surface(x) -> tuple:
            """The place at the known altitude above or below x, and the directions east and north"""
            xyz = middle + size[..., None] * x
            la, lo, _ = ecef2geodetic(xyz[..., 0], xyz[..., 1], xyz[..., 2], ell, deg=False)
            xyz = numpy.stack(geodetic2ecef(la, lo, height, ell, deg=False), axis=-1)
            east = (-numpy.sin(lo), numpy.cos(lo), 0 * lo)
            north = (-numpy.sin(la) * numpy.cos(lo), -numpy.sin(la) * numpy.sin(lo), numpy.cos(la))
            axes = numpy.stack((numpy.stack(east, axis=-1), numpy.stack(north, axis=-1)), axis=-1)
            return (xyz - middle) / size[..., None], axes

    place = None
    if near is not None:
        spot = [numpy.asarray(v, dtype=float) for v in near]
        given = numpy.isfinite(sum(spot))
        known = known & given
        spot = [numpy.where(given, v, 0.0) for v in spot]
        place = numpy.stack(geodetic2ecef(*spot, ell, deg=deg), axis=-1)  # type: ignore
        place = numpy.broadcast_to((place - middle) / size[..., None], middle.shape)

    # stations on a line can't tell where around it the target is
    spread = numpy.linalg.eigvalsh(numpy.einsum("...ki,...kj->...ij", p, p))
    line = spread[..., 1] <= 1e-12 * spread[..., 2]
    if surface is None:
        known = known & ~line

    starts = _starts(p, r, w, n, offset)
    if surface is not None:
        starts += _search(p, r, w, n, offset, surface)
    if place is not None:
        starts.append(place)

    found = []
    for x in starts:
        x, error, miss, good = _adjust(x, p, r, w, n, offset, surface)
        xyz = middle + size[..., None] * x
        good = good & known
        xyz = numpy.where(good[..., None], xyz, 1e7)
        out = ecef2geodetic(xyz[..., 0], xyz[..., 1], xyz[..., 2], ell, deg=deg)
        # the least is best
        if place is not None:
            rank = ((x - place) ** 2).sum(axis=-1)
        elif surface is not None:
            rank = (x**2).sum(axis=-1)
        else:
            rank = numpy.where(space, abs(out[2]), -out[2])
        found.append((good, miss * size, rank, (*out, error * size, miss * size)))

    # all that fit about as well as the best one
    limit = numpy.min([numpy.where(f[0], f[1], numpy.inf) for f in found], axis=0) * 2 + 1e-5
    rank = numpy.stack([numpy.where(f[0] & (f[1] <= limit), f[2], numpy.inf) for f in found])
    best = rank.argmin(axis=0)[None]
    solved = numpy.isfinite(rank.min(axis=0))
    results = (numpy.stack([f[3][i] for f in found]) for i in range(5))

    return unwrap_scalar(
        *(
            numpy.where(solved, numpy.take_along_axis(v, best, axis=0)[0], numpy.nan)
            for v in results
        )
    )


def _starts(p, r, w, n, offset: bool) -> list[Any]:
    """
    Approximate positions on both sides of the plane that is nearest to the stations

    The square of a range is |x|^2 - 2 p.x + |p|^2. Its difference from the mean of all has no |x|^2,
    so it is linear in x (and in the error of the ranges). That gives the position on the plane,
    which depends linearly on the distance from it. The mean then gives two distances.
    """

    _, axes = numpy.linalg.eigh(numpy.einsum("...ki,...kj->...ij", p, p))
    local = p @ axes  # the first is the distance from the plane

    mean_r = (w * r).sum(axis=-1) / n
    columns = [local[..., 1], local[..., 2]]
    if offset:
        columns.append(-w * (r - mean_r[..., None]))
    matrix = numpy.stack(columns, axis=-1)
    square = (p**2).sum(axis=-1) - r**2
    mean_square = (w * square).sum(axis=-1) / n
    right = w * (square - mean_square[..., None]) / 2

    inverse = numpy.linalg.pinv(matrix, rcond=1e-9)
    fixed = numpy.einsum("...ij,...j->...i", inverse, right)
    slope = -numpy.einsum("...ij,...j->...i", inverse, local[..., 0])

    # |x|^2 + mean(|p|^2 - r^2) + 2 mean(r) b - b^2 = 0, for x = (t, fixed + slope t) and error b
    a = 1 + (slope[..., :2] ** 2).sum(axis=-1)
    b = (fixed[..., :2] * slope[..., :2]).sum(axis=-1)
    c = (fixed[..., :2] ** 2).sum(axis=-1) + mean_square
    if offset:
        a = a - slope[..., 2] ** 2
        b = b - fixed[..., 2] * slope[..., 2] + mean_r * slope[..., 2]
        c = c - fixed[..., 2] ** 2 + 2 * mean_r * fixed[..., 2]
    a = numpy.where(abs(a) > 1e-12, a, 1e-12)
    root = numpy.sqrt(numpy.maximum(b**2 - a * c, 0.0))

    starts = []
    for sign in (1, -1):
        t = (-b + sign * root) / a
        # not on the plane, where the ranges don't change with the distance from it
        t = numpy.where(root > 1e-3 * abs(a), t, t + sign * 1e-2)
        # not farther than the target can be
        t = numpy.clip(t, -_FAR, _FAR)
        plane = fixed[..., :2] + slope[..., :2] * t[..., None]
        x = numpy.concatenate((t[..., None], plane), axis=-1)
        starts.append(numpy.einsum("...ij,...j->...i", axes, x))

    return starts


def _search(p, r, w, n, offset: bool, surface) -> list[Any]:
    """The best of many places at the known altitude, and the best of those that aren't near to it"""

    middle, axes = surface(numpy.zeros(n.shape + (3,)))
    turn = numpy.arange(12) * numpy.pi / 6
    places = [middle]
    for ring in (0.4, 1.0, 2.5, 8.0):
        for t in turn:
            step = axes @ numpy.array((numpy.sin(t), numpy.cos(t)))
            places.append(surface(middle + ring * step)[0])
    tries = numpy.stack(places)
    squares = numpy.stack([_compare(x, p, r, w, n, offset)[4] for x in tries])

    first = numpy.take_along_axis(tries, squares.argmin(axis=0)[None, ..., None], axis=0)[0]
    away = numpy.sqrt(((tries - first) ** 2).sum(axis=-1))
    squares = numpy.where(
        away > 0.7 * numpy.sqrt(((first - middle) ** 2).sum(axis=-1)), squares, 1e300
    )
    squares = numpy.where(away > 0, squares, numpy.inf)
    second = numpy.take_along_axis(tries, squares.argmin(axis=0)[None, ..., None], axis=0)[0]

    return [first, second]


def _compare(x, p, r, w, n, offset: bool) -> tuple:
    """Differences of the ranges from those of position x"""

    away = x[..., None, :] - p
    dist = numpy.sqrt((away**2).sum(axis=-1))
    difference = w * (r - dist)
    # the best error for this position is the mean
    error = difference.sum(axis=-1) / n if offset else numpy.zeros_like(n)
    difference = difference - w * error[..., None]

    return away, dist, difference, error, (difference**2).sum(axis=-1)


def _adjust(x, p, r, w, n, offset: bool, surface=None) -> tuple:
    """
    Least squares by the method of Levenberg and Marquardt, for all positions at once

    With ``surface``, only positions at the known altitude are considered.
    """

    def partials(away, dist, axes):
        unit = w[..., None] * away / numpy.maximum(dist, 1e-12)[..., None]
        if offset:
            unit = unit - w[..., None] * (unit.sum(axis=-2) / n[..., None])[..., None, :]
        return unit @ axes

    size3 = n.shape + (3, 3)
    place = surface or (lambda x: (x, numpy.broadcast_to(numpy.eye(3), size3)))

    x, axes = place(x)
    away, dist, difference, error, squares = _compare(x, p, r, w, n, offset)
    identity = numpy.eye(axes.shape[-1])
    damp = numpy.full(n.shape, 1e-3)
    left = numpy.full(n.shape, numpy.inf)
    for _ in range(200):
        unit = partials(away, dist, axes)
        normal = numpy.einsum("...ki,...kj->...ij", unit, unit)
        gradient = numpy.einsum("...ki,...k->...i", unit, difference)
        size = numpy.trace(normal, axis1=-2, axis2=-1)
        size = numpy.where(size > 0, size, 1.0)
        # the last term only prevents a division by zero
        more = (damp * 1e-3 * size + 1e-15 * size)[..., None, None] * identity
        diagonal = normal * identity * damp[..., None, None]
        move = numpy.linalg.solve(normal + diagonal + more, gradient[..., None])
        move = (axes @ move)[..., 0]

        new_x, new_axes = place(x + move)
        new = (new_x, new_axes, *_compare(new_x, p, r, w, n, offset))
        better = new[6] <= squares
        now = (x, axes, away, dist, difference, error, squares)
        x, axes, away, dist, difference, error, squares = (
            numpy.where(better.reshape(better.shape + (1,) * (a.ndim - better.ndim)), a, b)
            for a, b in zip(new, now)
        )
        length = numpy.sqrt((move**2).sum(axis=-1)) / (1 + numpy.sqrt((x**2).sum(axis=-1)))
        left = numpy.where(better | (length < 1e-9), length, left)
        damp = numpy.where(better, damp / 10, damp * 10)
        damp = numpy.clip(damp, 1e-15, 1e10)
        # rounding doesn't allow much less
        if (left < 1e-12).all() or (~better & (length < 1e-12)).all():
            break

    _, strength, directions = numpy.linalg.svd(partials(away, dist, axes), full_matrices=False)
    good = strength[..., -1] > _SINGULAR
    if surface is None:
        # Near the plane of the stations, ranges hardly change with the distance from it, but both ways they
        # fit worse. That is a position too, if they aren't the same all along a line.
        weak = _NUDGE * directions[..., -1, :]
        worse = [_compare(x + v, p, r, w, n, offset)[4] - squares for v in (weak, -weak)]
        good = good | ((strength[..., 1] > _SINGULAR) & (worse[0] > _FLAT) & (worse[1] > _FLAT))
    good = good & (left < 1e-6) & ((x**2).sum(axis=-1) < _FAR**2)

    return x, error, numpy.sqrt(squares / n), good
