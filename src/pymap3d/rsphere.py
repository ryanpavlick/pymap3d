"""compute radii of auxiliary spheres"""

from __future__ import annotations

from . import rcurve

from ._typing import FloatLike
from .ellipsoid import Ellipsoid, resolve_ellipsoid
from .mathfun import cos, degrees, log, radians, sin, sqrt
from .utils import sequence2array
from .vincenty import vdist

__all__ = [
    "eqavol",
    "authalic",
    "rectifying",
    "euler",
    "curve",
    "triaxial",
    "biaxial",
]


def eqavol(ell: Ellipsoid | None = None) -> float:
    """
    computes the radius of the sphere with equal volume as the ellipsoid

    Parameters
    ----------
    ell : Ellipsoid, optional
          reference ellipsoid

    Returns
    -------
    radius: float
        radius of sphere

    References
    ----------
    * Earth radius. Wikipedia. https://en.wikipedia.org/wiki/Earth_radius#Volumetric_radius
    """

    ell = resolve_ellipsoid(ell)

    return (ell.semimajor_axis**2 * ell.semiminor_axis) ** (1 / 3)


def authalic(ell: Ellipsoid | None = None) -> float:
    """
    computes the radius of the sphere with equal surface area as the ellipsoid

    Parameters
    ----------
    ell : Ellipsoid, optional
          reference ellipsoid

    Returns
    -------
    radius: float
        radius of sphere

    References
    ----------
    * Snyder, J. P. (1987). Map Projections: A Working Manual. U.S. Geological Survey
      Professional Paper 1395, eqs. 3-12 and 3-13. https://doi.org/10.3133/pp1395
    """

    ell = resolve_ellipsoid(ell)

    e = ell.eccentricity

    if e > 0:
        f1 = ell.semimajor_axis**2 / 2
        f2 = (1 - e**2) / (2 * e)
        f3 = log((1 + e) / (1 - e))
        return sqrt(f1 * (1 + f2 * f3))
    else:
        return ell.semimajor_axis


def rectifying(ell: Ellipsoid | None = None) -> float:
    """
    computes the radius of the sphere with equal meridional distances as the ellipsoid

    Parameters
    ----------
    ell : Ellipsoid, optional
          reference ellipsoid

    Returns
    -------
    radius: float
        radius of sphere

    This is an approximation, which is good to well under a millimeter for Earth.

    References
    ----------
    * Muir, T. (1902). Formula for the perimeter of an ellipse. Nature 66, 174-175.
      https://doi.org/10.1038/066174c0
    * Earth radius. Wikipedia. https://en.wikipedia.org/wiki/Earth_radius#Rectifying_radius
    """

    ell = resolve_ellipsoid(ell)

    return ((ell.semimajor_axis ** (3 / 2) + ell.semiminor_axis ** (3 / 2)) / 2) ** (2 / 3)


def euler(
    lat1: FloatLike,
    lon1: FloatLike,
    lat2: FloatLike,
    lon2: FloatLike,
    ell: Ellipsoid | None = None,
    deg: bool = True,
):
    """
    computes the Euler radii of curvature at the midpoint of the
     great circle arc defined by the endpoints (lat1,lon1) and (lat2,lon2)

    This is one radius to represent the arc. It uses the mean of the two latitudes,
    and the azimuth at the first point.
    For the radius of curvature at a latitude and azimuth, see rcurve.directional()

    Parameters
    ----------
    lat1, lat2 : float
        geodetic latitudes (degrees)
    lon1, lon2 : float
       geodetic longitudes (degrees)
    ell : Ellipsoid, optional
          reference ellipsoid
    deg : bool, optional
          degrees input/output  (False: radians in/out)

    Returns
    -------
    radius: float
        radius of sphere

    References
    ----------
    * Euler's theorem (differential geometry). Wikipedia.
      https://en.wikipedia.org/wiki/Euler%27s_theorem_%28differential_geometry%29
    """
    lat1, lon1, lat2, lon2 = sequence2array(lat1, lon1, lat2, lon2)

    if not deg:
        lat1, lon1, lat2, lon2 = (
            degrees(lat1),
            degrees(lon1),
            degrees(lat2),
            degrees(lon2),
        )

    latmid = lat1 + (lat2 - lat1) / 2  # compute the midpoint

    # compute azimuth
    az = vdist(lat1, lon1, lat2, lon2, ell=ell)[1]

    #   compute meridional and transverse radii of curvature
    rho = rcurve.meridian(latmid, ell, deg=True)
    nu = rcurve.transverse(latmid, ell, deg=True)

    az = radians(az)
    den = rho * sin(az) ** 2 + nu * cos(az) ** 2

    #  compute radius of the arc from point 1 to point 2
    return rho * nu / den


def curve(lat: FloatLike, ell: Ellipsoid | None = None, deg: bool = True, method: str = "mean"):
    """
    computes the arithmetic average of the transverse and meridional
    radii of curvature at a specified latitude point

    Parameters
    ----------
    lat : float
        geodetic latitudes (degrees)
    ell : Ellipsoid, optional
          reference ellipsoid
    deg : bool, optional
          degrees input/output  (False: radians in/out)
    method: str, optional
        "mean" or "norm"

    Returns
    -------
    radius: float
        radius of sphere

    References
    ----------
    * Earth radius. Wikipedia.
      https://en.wikipedia.org/wiki/Earth_radius#Combined_radii_of_curvature
    """

    if deg:
        lat = radians(lat)

    rho = rcurve.meridian(lat, ell, deg=False)
    nu = rcurve.transverse(lat, ell, deg=False)

    if method == "mean":
        return (rho + nu) / 2
    elif method == "norm":
        return sqrt(rho * nu)
    else:
        raise ValueError("method must be mean or norm")


def triaxial(ell: Ellipsoid | None = None, method: str = "mean") -> float:
    """
    computes triaxial average of the semimajor and semiminor axes of the ellipsoid

    Parameters
    ----------
    ell : Ellipsoid, optional
          reference ellipsoid
    method: str, optional
        "mean" or "norm"

    Returns
    -------
    radius: float
        radius of sphere

    References
    ----------
    * Earth radius. Wikipedia. https://en.wikipedia.org/wiki/Earth_radius#Arithmetic_mean_radius
    """

    ell = resolve_ellipsoid(ell)

    if method == "mean":
        return (2 * ell.semimajor_axis + ell.semiminor_axis) / 3
    elif method == "norm":
        return (ell.semimajor_axis**2 * ell.semiminor_axis) ** (1 / 3)
    else:
        raise ValueError("method must be mean or norm")


def biaxial(ell: Ellipsoid | None = None, method: str = "mean") -> float:
    """computes biaxial average of the semimajor and semiminor axes of the ellipsoid

    Parameters
    ----------
    ell : Ellipsoid, optional
          reference ellipsoid
    method: str, optional
        "mean" or "norm"

    Returns
    -------
    radius: float
        radius of sphere
    """

    ell = resolve_ellipsoid(ell)

    if method == "mean":
        return (ell.semimajor_axis + ell.semiminor_axis) / 2
    elif method == "norm":
        return sqrt(ell.semimajor_axis * ell.semiminor_axis)
    else:
        raise ValueError("method must be mean or norm")
