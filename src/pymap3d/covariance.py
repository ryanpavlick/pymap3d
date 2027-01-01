"""Convert the uncertainty (covariance) of a position or velocity between coordinate systems, and dilution
of precision"""

from __future__ import annotations

from math import nan

try:
    from numpy import asarray, broadcast_arrays, moveaxis, stack
except ImportError:
    pass

from .los import _where
from .mathfun import cos, radians, sin, sqrt
from .utils import match_shapes, sequence2array, unwrap_scalar

__all__ = ["rotate_covariance", "aer2enu_covariance", "dop"]


def rotate_covariance(cov, matrix):
    """
    Rotate the 3x3 covariance of a position or velocity to other axes

    ``matrix`` is from any of the functions that give a rotation matrix, for example from ECEF
    to ENU, or from ENU to body axes:

        rotate_covariance(cov, ecef2enu_matrix(lat, lon))
        rotate_covariance(cov, enu2body_matrix(yaw, pitch, roll))

    Parameters
    ----------
    cov : array-like float
        symmetric covariance matrix, or array of shape (..., 3, 3)
    matrix : tuple or array
        rotation matrix. If made from arrays, such as an array of lat, there is one matrix for each.

    Results
    -------
    cov : array of shape (..., 3, 3), or 3x3 tuple if NumPy isn't available
        covariance in the new axes, in the same units

    With a rotation matrix M, this is M @ cov @ M^T.

    References
    ----------
    * JCGM 102 (2011). Evaluation of measurement data: Supplement 2 to the Guide to the
      expression of uncertainty in measurement. https://doi.org/10.59161/JCGM102-2011
    """

    try:
        cov = asarray(cov, dtype=float)
    except NameError:
        shape_ok = len(cov) == 3 and all(len(row) == 3 for row in cov)
    else:
        shape_ok = cov.shape[-2:] == (3, 3)
        cov = moveaxis(cov, (-2, -1), (0, 1)) if shape_ok else cov

    if not shape_ok:
        raise ValueError("covariance must be 3x3, in the last two dimensions of an array")
    if len(matrix) != 3 or any(len(row) != 3 for row in matrix):
        raise ValueError("rotation matrix must be 3x3")

    return _sandwich(matrix, cov)


def aer2enu_covariance(
    az, el, srange, sigma_az, sigma_el, sigma_range, *, deg: bool = True
):
    """
    Position covariance in ENU, from the uncertainty of azimuth, elevation and slant range

    The three errors are assumed to be independent. This is a linear approximation, for angle
    errors that are small (a few degrees or less), and small compared to 90 degrees - elevation
    for azimuth.

    Parameters
    ----------
    az : array-like float
        azimuth clockwise from north
    el : array-like float
        elevation angle above horizon
    srange : array-like float
        slant range [meters]
    sigma_az : array-like float
        standard deviation of azimuth, in the same units as azimuth
    sigma_el : array-like float
        standard deviation of elevation, in the same units as elevation
    sigma_range : array-like float
        standard deviation of slant range [meters]
    deg : bool, optional
        degrees input (False: radians in)

    Results
    -------
    cov : array of shape (..., 3, 3), or 3x3 tuple if NumPy isn't available
        covariance of east, north, up [meters^2]. The square roots of the diagonal are the
        standard deviations of east, north and up.

    References
    ----------
    * JCGM 102 (2011). Evaluation of measurement data: Supplement 2 to the Guide to the
      expression of uncertainty in measurement. https://doi.org/10.59161/JCGM102-2011
    """

    az, el, srange, sigma_az, sigma_el, sigma_range = sequence2array(
        az, el, srange, sigma_az, sigma_el, sigma_range
    )

    if deg:
        az, el = radians(az), radians(el)
        sigma_az, sigma_el = radians(sigma_az), radians(sigma_el)

    # columns are unit vectors in the directions of increasing azimuth, elevation and range
    axes = (
        (cos(az), -sin(el) * sin(az), cos(el) * sin(az)),
        (-sin(az), -sin(el) * cos(az), cos(el) * cos(az)),
        (0.0, cos(el), sin(el)),
    )
    var_az = (srange * cos(el) * sigma_az) ** 2
    var_el = (srange * sigma_el) ** 2
    var_range = sigma_range**2

    return _sandwich(axes, ((var_az, 0.0, 0.0), (0.0, var_el, 0.0), (0.0, 0.0, var_range)))


def dop(az, el, min_el=0.0, *, deg: bool = True) -> tuple:
    """
    Dilution of precision (DOP) of a satellite navigation receiver, from the directions of the
    satellites

    Each is the ratio of a standard deviation of the receiver's solution to that of the range
    measurements, if these have equal and independent errors. The receiver solves for its position
    and for one clock error, so satellites of systems with different clocks can't be mixed.

    Parameters
    ----------
    az : array-like float
        azimuth of each satellite, clockwise from north, such as from ``ecef2aer()``.
        The first dimension is satellites. Others, such as time, are kept in the results.
    el : array-like float
        elevation angle of each satellite above the horizon
    min_el : float, optional
        satellites below this elevation angle aren't used
    deg : bool, optional
        degrees input (False: radians in)

    Results
    -------
    gdop : array-like float
        geometric: position and time together
    pdop : array-like float
        position: horizontal and vertical together
    hdop : array-like float
        horizontal position
    vdop : array-like float
        vertical position
    tdop : array-like float
        time. Multiply by the range error, and divide by the speed of light, for the clock error

    Satellites with NaN azimuth or elevation aren't used. Values are NaN if there are fewer than
    four
    satellites, or if their directions don't determine a position, as for all at the same elevation.

    References
    ----------
    * Sanz Subirana, J., Juan Zornoza, J. M., and Hernandez-Pajares, M. (2011). Positioning
      error. Navipedia, ESA. https://gssc.esa.int/navipedia/index.php/Positioning_Error
    * Santerre, R., Geiger, A., and Banville, S. (2017). Geometry of GPS dilution of precision:
      revisited. GPS Solutions 21, 1747-1763. https://doi.org/10.1007/s10291-017-0649-y
    """

    az, el = match_shapes(*sequence2array(az, el))
    try:
        if len(az) != len(el):
            raise ValueError("az and el must have one value for each satellite")
    except TypeError:
        raise ValueError("az and el must be arrays or lists of satellites") from None

    count = 0.0
    directions = []
    for a, e in zip(az, el):
        used = (e >= min_el) & (a == a)
        a, e = _where(used, a, 0.0), _where(used, e, 0.0)
        if deg:
            a, e = radians(a), radians(e)
        directions.append((used, (cos(e) * sin(a), cos(e) * cos(a), sin(e))))
        count = count + 1.0 * used

    # The clock error is the same for all satellites, so the position depends only on how the
    # directions differ from their mean. This leaves a 3x3 matrix to invert, instead of 4x4.
    enough = count >= 4
    n = _where(enough, count, 1.0)
    index = range(3)
    mean = [sum((used * u[i] for used, u in directions), 0.0 * count) / n for i in index]
    spread = [(used, [u[i] - mean[i] for i in index]) for used, u in directions]
    xx, yy, zz, xy, xz, yz = (
        sum((used * d[i] * d[j] for used, d in spread), 0.0 * count)
        for i, j in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
    )

    cxx, cyy, czz = yy * zz - yz**2, xx * zz - xz**2, xx * yy - xy**2
    cxy, cxz, cyz = xz * yz - xy * zz, xy * yz - xz * yy, xy * xz - yz * xx
    det = xx * cxx + xy * cxy + xz * cxz

    # the limits are for directions that are in one plane, or all the same, except for rounding
    size = (xx + yy + zz) / 3
    solved = enough & (size > 1e-20) & (det > 1e-13 * size**3)
    det = _where(solved, det, 1.0)

    east, north, up = (_where(solved, c / det, nan) for c in (cxx, cyy, czz))
    e, n_, u = mean
    time = (
        1 / n
        + e**2 * east
        + n_**2 * north
        + u**2 * up
        + 2 * (e * n_ * cxy + e * u * cxz + n_ * u * cyz) / det
    )

    return unwrap_scalar(
        sqrt(east + north + up + time),
        sqrt(east + north + up),
        sqrt(east + north),
        sqrt(up),
        sqrt(time),
    )


def _sandwich(a, cov):
    """a @ cov @ a.T, elementwise for matrices whose elements are arrays"""

    index = range(3)
    left = [[sum(a[i][k] * cov[k][j] for k in index) for j in index] for i in index]
    out = [[sum(left[i][k] * a[j][k] for k in index) for j in index] for i in index]

    # exactly symmetric despite rounding
    for i, j in ((0, 1), (0, 2), (1, 2)):
        out[i][j] = out[j][i] = (out[i][j] + out[j][i]) / 2

    try:
        elements = broadcast_arrays(*(v for row in out for v in row))
    except NameError:
        return tuple(tuple(row) for row in out)

    return stack(elements, axis=-1).reshape(*elements[0].shape, 3, 3)
