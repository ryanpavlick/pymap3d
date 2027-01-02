"""Utility functions

all assume radians"""

from __future__ import annotations

from functools import wraps
from typing import Any, Callable, TypeVar, cast
import warnings

from ._typing import FloatLike

try:
    from numpy import asarray, broadcast_arrays
except ImportError:
    pass

from .mathfun import atan2, cos, hypot, sin

__all__ = ["cart2pol", "pol2cart", "cart2sph", "sph2cart"]


F = TypeVar("F", bound=Callable[..., Any])


def sequence2array(*values) -> tuple:
    """
    Convert lists, tuples, pandas and xarray objects to NumPy arrays.
    Other values are unchanged, and nothing is converted if NumPy isn't available.
    """

    try:
        return tuple(
            asarray(v) if isinstance(v, (list, tuple)) or hasattr(v, "to_numpy") else v
            for v in values
        )
    except NameError:
        return values


def lists2array(*values) -> tuple:
    """Convert lists and tuples to NumPy arrays. Others, such as pandas, are unchanged."""

    try:
        return tuple(asarray(v) if isinstance(v, (list, tuple)) else v for v in values)
    except NameError:
        return values


def match_shapes(*values) -> tuple:
    """Expand scalars to the shape of the arrays they are used with"""

    if len({getattr(v, "shape", ()) for v in values}) == 1:
        return values

    return tuple(broadcast_arrays(*values))


def doubles(*values) -> tuple:
    """
    Lists to arrays, all of the same shape, and any numbers to floats of double precision

    For equations that lose too many digits in single precision.
    """

    return tuple(
        v.astype("float64") if getattr(getattr(v, "dtype", None), "itemsize", 8) < 8 else 1.0 * v
        for v in match_shapes(*sequence2array(*values))
    )


def unwrap_scalar(*values) -> tuple:
    """Convert 0-D arrays to scalars, keeping the shape of all other arrays"""

    return tuple(v[()] if hasattr(v, "shape") else v for v in values)


def renamed_keywords(**renamed: str) -> Callable[[F], F]:
    """Accept old keyword argument names (old="new") with a DeprecationWarning"""

    def decorator(func: F) -> F:
        @wraps(func)
        def wrapper(*args, **kwargs):
            for old in renamed.keys() & kwargs.keys():
                new = renamed[old]
                if new in kwargs:
                    raise TypeError(f"{func.__name__}() got both '{old}' and '{new}'")
                warnings.warn(
                    f"{func.__name__}() argument '{old}' was renamed to '{new}'",
                    DeprecationWarning,
                    stacklevel=2,
                )
                kwargs[new] = kwargs.pop(old)
            return func(*args, **kwargs)

        return cast(F, wrapper)

    return decorator


def cart2pol(x: FloatLike, y: FloatLike) -> tuple:
    """Transform Cartesian to polar coordinates

    Parameters
    ----------

    x : array-like float
        x coordinate
    y : array-like float
        y coordinate

    Returns
    -------

    theta : array-like float
        angle in radians
    rho : array-like float
        radius
    """
    return atan2(y, x), hypot(x, y)


def pol2cart(theta: FloatLike, rho: FloatLike) -> tuple:
    """Transform polar to Cartesian coordinates

    Parameters
    ----------

    theta : array-like float
        angle in radians
    rho : array-like float
        radius

    Returns
    -------

    x : array-like float
        x coordinate
    y : array-like float
        y coordinate
    """
    return rho * cos(theta), rho * sin(theta)


def cart2sph(x: FloatLike, y: FloatLike, z: FloatLike) -> tuple:
    """Transform Cartesian to spherical coordinates

    Parameters
    ----------

    x : array-like float
        x coordinate
    y : array-like float
        y coordinate
    z : array-like float
        z coordinate

    Returns
    -------

    az : array-like float
        azimuth angle in radians
    el : array-like float
        elevation angle in radians
    r : array-like float
        radius
    """
    hxy = hypot(x, y)
    r = hypot(hxy, z)
    el = atan2(z, hxy)
    az = atan2(y, x)
    return az, el, r


def sph2cart(az: FloatLike, el: FloatLike, r: FloatLike) -> tuple:
    """Transform spherical to Cartesian coordinates

    Parameters
    ----------

    az : array-like float
        azimuth angle in radians
    el : array-like float
        elevation angle in radians
    r : array-like float
        radius

    Returns
    -------

    x : array-like float
        x coordinate
    y : array-like float
        y coordinate
    z : array-like float
        z coordinate
    """
    rcos_theta = r * cos(el)
    x = rcos_theta * cos(az)
    y = rcos_theta * sin(az)
    z = r * sin(el)
    return x, y, z
