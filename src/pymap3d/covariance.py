"""Convert the uncertainty (covariance) of a position or velocity between coordinate systems"""

from __future__ import annotations

try:
    from numpy import asarray, broadcast_arrays, moveaxis, stack
except ImportError:
    pass

from .mathfun import cos, radians, sin
from .utils import sequence2array

__all__ = ["rotate_covariance", "aer2enu_covariance"]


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
