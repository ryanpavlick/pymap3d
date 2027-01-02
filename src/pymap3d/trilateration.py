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
        Zero if they agree, as they always do with the least number of stations.

    Stations with NaN values aren't used. Results are NaN if there are too few, or if the stations and
    the target don't determine a position, such as stations on a line.

    Stations that are on a plane can't tell which side of it the target is on. This includes any three
    stations, and nearly all stations on the ground. Of two positions that fit about equally, the
    result is the higher one for stations below 100 km of altitude, and the one nearest to the surface
    for satellites. Use ``near`` for a target that is below stations on aircraft. For a target near
    to the plane of the stations, such as both on the ground, the altitude is uncertain.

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
    least = 4 if offset else 3
    if len(values[0]) < least:
        raise ValueError(f"at least {least} stations are needed")

    # stations are the last dimension from here on
    lat, lon, alt, r = (numpy.moveaxis(v, 0, -1) for v in numpy.broadcast_arrays(*values))
    used = numpy.isfinite(lat + lon + alt + r)
    if not offset:
        used = used & (r >= 0)
    lat, lon, alt, r = (numpy.where(used, v, 0.0) for v in (lat, lon, alt, r))
    w = used.astype(float)
    count = w.sum(axis=-1)
    n = numpy.maximum(count, 1.0)

    p = numpy.stack(geodetic2ecef(lat, lon, alt, ell, deg=deg), axis=-1)
    # relative to the middle of the stations, to keep precision, and in units of their mean distance
    middle = (w[..., None] * p).sum(axis=-2) / n[..., None]
    p = w[..., None] * (p - middle[..., None, :])
    size = numpy.sqrt((p**2).sum(axis=(-2, -1)) / n)
    size = numpy.where(size > 0, size, 1.0)
    p = p / size[..., None, None]
    r = r / size[..., None]
    space = (w * alt).sum(axis=-1) / n > _SPACE

    starts = _starts(p, r, w, n, offset)
    if near is not None:
        place = numpy.stack(
            numpy.broadcast_arrays(*geodetic2ecef(*near, ell, deg=deg)), axis=-1  # type: ignore
        )
        place = numpy.broadcast_to((place - middle) / size[..., None], middle.shape)
        starts.append(place)

    found = []
    for x in starts:
        x, error, miss, good = _adjust(x, p, r, w, n, offset)
        xyz = middle + size[..., None] * x
        good = good & (count >= least)
        xyz = numpy.where(good[..., None], xyz, 1e7)
        out = ecef2geodetic(xyz[..., 0], xyz[..., 1], xyz[..., 2], ell, deg=deg)
        if near is None:
            # the least is best
            rank = numpy.where(space, abs(out[2]), -out[2])
        else:
            rank = ((x - place) ** 2).sum(axis=-1)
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


def _adjust(x, p, r, w, n, offset: bool) -> tuple:
    """Least squares by the method of Levenberg and Marquardt, for all positions at once"""

    def compare(x):
        away = x[..., None, :] - p
        dist = numpy.sqrt((away**2).sum(axis=-1))
        difference = w * (r - dist)
        # the best error for this position is the mean
        error = difference.sum(axis=-1) / n if offset else numpy.zeros_like(n)
        difference = difference - w * error[..., None]
        return away, dist, difference, error, (difference**2).sum(axis=-1)

    def partials(away, dist):
        unit = w[..., None] * away / numpy.maximum(dist, 1e-12)[..., None]
        if offset:
            unit = unit - w[..., None] * (unit.sum(axis=-2) / n[..., None])[..., None, :]
        return unit

    away, dist, difference, error, squares = compare(x)
    damp = numpy.full(n.shape, 1e-3)
    left = numpy.full(n.shape, numpy.inf)
    for _ in range(100):
        unit = partials(away, dist)
        normal = numpy.einsum("...ki,...kj->...ij", unit, unit)
        gradient = numpy.einsum("...ki,...k->...i", unit, difference)
        size = numpy.trace(normal, axis1=-2, axis2=-1)
        size = numpy.where(size > 0, size, 1.0)
        # the last term only prevents a division by zero
        more = (damp * 1e-3 * size + 1e-15 * size)[..., None, None] * numpy.eye(3)
        diagonal = normal * numpy.eye(3) * damp[..., None, None]
        move = numpy.linalg.solve(normal + diagonal + more, gradient[..., None])[..., 0]

        new = compare(x + move)
        better = new[4] <= squares
        x = numpy.where(better[..., None], x + move, x)
        now = (away, dist, difference, error, squares)
        away, dist, difference, error, squares = (
            numpy.where(better.reshape(better.shape + (1,) * (a.ndim - better.ndim)), a, b)
            for a, b in zip(new, now)
        )
        length = numpy.sqrt((move**2).sum(axis=-1)) / (1 + numpy.sqrt((x**2).sum(axis=-1)))
        left = numpy.where(better | (length < 1e-9), length, left)
        damp = numpy.where(better, damp / 10, damp * 10)
        damp = numpy.clip(damp, 1e-15, 1e10)
        if (left < 1e-13).all() or (~better & (length < 1e-13)).all():
            break

    strength = numpy.linalg.svd(partials(away, dist), compute_uv=False)
    good = (strength[..., 2] > _SINGULAR) & (left < 1e-7) & ((x**2).sum(axis=-1) < _FAR**2)

    return x, error, numpy.sqrt(squares / n), good
