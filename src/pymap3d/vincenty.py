"""
Vincenty's methods for computing ground distance and reckoning
"""

from __future__ import annotations

import warnings

from copy import copy

from .ellipsoid import Ellipsoid, resolve_ellipsoid
from .karney import geodesic_inverse
from .mathfun import isnan, linspace, degrees, radians, sign, sqrt, atan2, cos, sin, tan, asin, atan
from math import pi, tau, nan
from .utils import match_shapes, renamed_keywords, sequence2array

try:
    from numpy import asarray, broadcast_arrays, errstate, where
except ImportError:
    pass


__all__ = ["vdist", "vreckon", "track2"]


@renamed_keywords(Lat1="lat1", Lon1="lon1", Lat2="lat2", Lon2="lon2")
def vdist(lat1, lon1, lat2, lon2, ell: Ellipsoid | None = None, deg: bool = True) -> tuple:
    """
    Using the reference ellipsoid, compute the distance between two points
    within a few millimeters of accuracy, compute forward azimuth,
    and compute backward azimuth, all using a vectorized version of
    Vincenty's algorithm:

    Example:

        dist_m, azimuth_deg = vdist(lat1, lon1, lat2, lon2, ell)

    Parameters
    ----------

    lat1 : float
        Geodetic latitude of first point (degrees)
    lon1 : float
        Geodetic longitude of first point (degrees)
    lat2 : float
        Geodetic latitude of second point (degrees)
    lon2 : float
        Geodetic longitude of second point (degrees)
    ell : Ellipsoid, optional
          reference ellipsoid
    deg : bool, optional
          degrees input/output  (False: radians in/out)

    Results
    -------

    dist_m : float
        distance (meters)
    az : float
        azimuth (degrees) clockwise from first point to second point (forward)



    Original algorithm source:
    T. Vincenty, "Direct and Inverse Solutions of Geodesics on the Ellipsoid
    with Application of Nested Equations", Survey Review, vol. 23, no. 176,
    April 1975, pp 88-93.
    Available at: http://www.ngs.noaa.gov/PUBS_LIB/inverse.pdf

    Notes:

     1. lat1,lon1,lat2,lon2 can be any (identical) size/shape. Outputs will have the same size and shape.
     2. Error correcting code, convergence failure traps, antipodal corrections, polar error corrections, WGS84 ellipsoid parameters, testing, and comments: Michael Kleder, 2004.
     3. Azimuth implementation (including quadrant abiguity resolution) and code vectorization, Michael Kleder, Sep 2005.
     4. Vectorization is convergence sensitive; that is, quantities which have already converged to within tolerance are not recomputed during subsequent iterations (while other quantities are still converging).
     5. Vincenty describes his distance algorithm as precise to within 0.01 millimeters, subject to the ellipsoidal model.
     6. Vincenty's method fails for nearly antipodal points, so Karney's method, as in geodesic_inverse(), is used within 1.8 degrees of antipodal for Earth.
     7. Distance failures for points exactly at the poles are eliminated by moving the points by 0.6 millimeters.
     8. The Vincenty distance algorithm was transcribed verbatim by Peter Cederholm, August 12, 2003. It was modified and translated to English by Michael Kleder. Mr. Cederholm's website is http://www.plan.aau.dk/~pce/
     9. Distances agree with the Mapping Toolbox, version 2.2 (R14SP3) with a max relative difference of about 5e-9, except when the two points are nearly antipodal, and except when one point is near the equator and the two longitudes are nearly 180 degrees apart. This function (vdist) is more accurate in such cases.
        For example, note this difference (as of this writing):

        ```python
        vdist(0.2,305,15,125)
        ```

        > 18322827.0131551

        ```python
        distance(0.2,305,15,125,[6378137 0.08181919])
        ```

        > 0

     10. Azimuths from a pole are those from a point 0.6 millimeters away from it, on the meridian of the longitude given for the pole.
     11. Azimuths agree with the Mapping Toolbox, version 2.2 (R14SP3) to within about a hundred-thousandth of a degree, except when traversing to or from a pole, where the convention for this function is described in (10), and except in the cases noted above in (9).
     12. No warranties; use at your own risk.
     13. The series is for planets about as flat as Earth. Errors are up to about 200 meters for Jupiter and 1 kilometer for Saturn. Use geodesic_inverse() for these.

    References
    ----------
    * Vincenty, T. (1975). Direct and inverse solutions of geodesics on the ellipsoid with
      application of nested equations. Survey Review 23(176), 88-93.
      https://doi.org/10.1179/sre.1975.23.176.88
    """

    lat1, lon1, lat2, lon2 = sequence2array(lat1, lon1, lat2, lon2)

    ell = resolve_ellipsoid(ell)
    # %% Supply WGS84 earth ellipsoid axis lengths in meters:
    a = ell.semimajor_axis
    b = ell.semiminor_axis
    f = ell.flattening

    if deg:
        lat1 = radians(lat1)
        lon1 = radians(lon1)
        lat2 = radians(lat2)
        lon2 = radians(lon2)

    bad = (abs(lat1) > pi / 2) | (abs(lat2) > pi / 2)
    if bad.any() if hasattr(bad, "any") else bad:
        raise ValueError("Input latitudes must be in [-90, 90] degrees.")

    # %% nearly antipodal points, where Vincenty's method is slow, inaccurate or fails
    failed = sin(lat1) * sin(lat2) + cos(lat1) * cos(lat2) * cos(lon2 - lon1) < -cos(
        min(3 * pi * abs(f), pi / 2)
    )
    original = [lat1, lon1, lat2, lon2]
    if getattr(failed, "ndim", 0):
        original = list(broadcast_arrays(*original))
        # Vincenty's method is used for the other pairs, with arbitrary values for these
        lat1, lon1, lat2, lon2 = (where(failed, 0.0, v) for v in original)
    elif failed:
        dist_m, az = _vdist_karney(original, ell)
        return dist_m, degrees(az) if deg else az
    else:
        # these are adjusted in-place near the poles: don't modify caller's 0-D arrays
        lat1, lat2 = copy(lat1), copy(lat2)

    # %% correct for errors at exact poles by adjusting 0.6 millimeters:
    try:
        i = abs(pi / 2 - abs(lat1)) < 1e-10
        lat1[i] = sign(lat1[i]) * (pi / 2 - 1e-10)
    except TypeError:
        if abs(pi / 2 - abs(lat1)) < 1e-10:
            lat1 = sign(lat1) * (pi / 2 - 1e-10)

    try:
        i = abs(pi / 2 - abs(lat2)) < 1e-10
        lat2[i] = sign(lat2[i]) * (pi / 2 - 1e-10)
    except TypeError:
        if abs(pi / 2 - abs(lat2)) < 1e-10:
            lat2 = sign(lat2) * (pi / 2 - 1e-10)

    U1 = atan((1 - f) * tan(lat1))
    U2 = atan((1 - f) * tan(lat2))
    lon1 = lon1 % (2 * pi)
    lon2 = lon2 % (2 * pi)
    L = abs(lon2 - lon1)

    try:
        L[L > pi] = 2 * pi - L[L > pi]
    except TypeError:
        if L > pi:
            L = 2 * pi - L

    lamb = copy(L)  # NOTE: program will fail without copy!
    lambdaold = copy(lamb)
    itercount = 0
    notdone = True
    while notdone:  # force at least one execution
        itercount += 1
        if itercount > 50:
            failed = failed | (abs(lamb - lambdaold) > 1e-12)
            break

        lambdaold = copy(lamb)

        sinsigma = sqrt(
            (cos(U2) * sin(lamb)) ** 2 + (cos(U1) * sin(U2) - sin(U1) * cos(U2) * cos(lamb)) ** 2
        )

        cossigma = sin(U1) * sin(U2) + cos(U1) * cos(U2) * cos(lamb)
        # eliminate rare imaginary portions at limit of numerical precision:
        sinsigma = sinsigma.real
        cossigma = cossigma.real

        sigma = atan2(sinsigma, cossigma)

        try:
            with errstate(divide="ignore", invalid="ignore"):
                # Coincident pairs produce NaN, handled per element below.
                # Keep valid pairs in the same array from taking the fallback.
                sinAlpha = cos(U1) * cos(U2) * sin(lamb) / sin(sigma)

                alpha = asin(sinAlpha)
            alpha[isnan(sinAlpha)] = 0
            alpha[(sinAlpha > 1) | (abs(sinAlpha - 1) < 1e-16)] = pi / 2

        except (ArithmeticError, RuntimeWarning, TypeError, ValueError, NameError):
            try:
                with warnings.catch_warnings(record=True):
                    warnings.simplefilter("error")
                    sinAlpha = cos(U1) * cos(U2) * sin(lamb) / sin(sigma)
            except (ArithmeticError, RuntimeWarning):
                sinAlpha = 0.0

            if isnan(sinAlpha):
                alpha = 0.0
            elif sinAlpha > 1 or abs(sinAlpha - 1) < 1e-16:
                alpha = pi / 2
            else:
                alpha = asin(sinAlpha)

        cos2sigmam = cos(sigma) - 2 * sin(U1) * sin(U2) / cos(alpha) ** 2

        C = f / 16 * cos(alpha) ** 2 * (4 + f * (4 - 3 * cos(alpha) ** 2))

        lamb = L + (1 - C) * f * sin(alpha) * (
            sigma + C * sin(sigma) * (cos2sigmam + C * cos(sigma) * (-1 + 2.0 * cos2sigmam**2))
        )
        # Vincenty's method fails if this happens
        failed = failed | (lamb > pi)

        notdone = (abs(lamb - lambdaold) > 1e-12) & (failed == 0)
        try:
            notdone = notdone.any()
        except AttributeError:
            pass

    u2 = cos(alpha) ** 2 * (a**2 - b**2) / b**2
    A = 1 + u2 / 16384 * (4096 + u2 * (-768 + u2 * (320 - 175 * u2)))
    B = u2 / 1024 * (256 + u2 * (-128 + u2 * (74 - 47 * u2)))
    deltasigma = (
        B
        * sin(sigma)
        * (
            cos2sigmam
            + B
            / 4
            * (
                cos(sigma) * (-1 + 2 * cos2sigmam**2)
                - B / 6 * cos2sigmam * (-3 + 4 * sin(sigma) ** 2) * (-3 + 4 * cos2sigmam**2)
            )
        )
    )

    dist_m = b * A * (sigma - deltasigma)

    # %% From point #1 to point #2
    # correct sign of lambda for azimuth calcs:
    lamb = abs(lamb)

    try:
        i = sign(sin(lon2 - lon1)) * sign(sin(lamb)) < 0
        lamb[i] = -lamb[i]
    except TypeError:
        if sign(sin(lon2 - lon1)) * sign(sin(lamb)) < 0:
            lamb = -lamb

    numer = cos(U2) * sin(lamb)
    denom = cos(U1) * sin(U2) - sin(U1) * cos(U2) * cos(lamb)
    a12 = atan2(numer, denom)
    a12 %= tau

    if getattr(failed, "ndim", 0):
        if failed.any():
            dist_m[failed], a12[failed] = _vdist_karney([v[failed] for v in original], ell)
    elif failed:
        dist_m, a12 = _vdist_karney(original, ell)

    if deg:
        a12 = degrees(a12)

    return dist_m, a12


def _vdist_karney(points, ell: Ellipsoid) -> tuple:
    """Distance and azimuth in radians for nearly antipodal points, where Vincenty's method fails"""

    lat1, lon1, lat2, lon2 = points
    dist_m, az, _ = geodesic_inverse(lat1, lon1, lat2, lon2, ell, deg=False)

    return dist_m, az % tau


@renamed_keywords(Lat1="lat1", Lon1="lon1", Rng="rng", Azim="azim")
def vreckon(
    lat1,
    lon1,
    rng,
    azim,
    ell: Ellipsoid | None = None,
    deg: bool = True,
) -> tuple:
    """
    This is the Vincenty "forward" solution.

    Computes points at a specified azimuth and range in an ellipsoidal earth.
    Using the reference ellipsoid, travel a given distance along a given azimuth starting at a given
    initial point,
    and return the endpoint within a few millimeters of accuracy, using Vincenty's algorithm.

    Example:

        lat2, lon2 = vreckon(lat1, lon1, ground_range_m, azimuth_deg)

    Parameters
    ----------

    lat1 : float
        inital geodetic latitude (degrees)
    lon1 : float
        initial geodetic longitude (degrees)
    rng : float
        ground distance (meters)
    azim : float
        intial azimuth (degrees) clockwide from north.
    ell : Ellipsoid, optional
          reference ellipsoid
    deg : bool, optional
          angular units degrees (default) or radians

    Results
    -------

    lat2 : float
        final geodetic latitude (degrees)
    lon2 : float
        final geodetic longitude (degrees)


    Original algorithm: T. Vincenty, "Direct and Inverse Solutions of Geodesics on the Ellipsoid with Application of Nested Equations", Survey Review, vol. 23, no. 176, April 1975, pp 88-93. http://www.ngs.noaa.gov/PUBS_LIB/inverse.pdf

    Notes:

      1. The Vincenty reckoning algorithm was transcribed verbatim into JavaScript by Chris Veness.
         It was modified and translated to Matlab by Michael Kleder.
         Mr. Veness's website is: http://www.movable-type.co.uk/scripts/latlong-vincenty-direct.html
      2. Error correcting code, polar error corrections, WGS84 ellipsoid parameters, testing, and comments by Michael Kleder.
      3. By convention, when starting at a pole, the longitude of the initial point (otherwise meaningless) determines the longitude line along which to traverse, and hence the longitude of the final point.
      4. The convention noted in (3) above creates a discrepancy with VDIST when the the intial or final point is at a pole. In the VDIST
         function, the azimuth from a pole is that from a point 0.6 mm away from it, on the meridian
         of the longitude given for the pole. In contrast, this VRECKON function uses the azimuth as noted in (3) above when traversing away form a pole.
      5. In testing, where the traversal subtends no more than 178 degrees, this function correctly inverts the VDIST function to within 0.2 millimeters of distance, 5e-10 degrees of forward azimuth,
         and 5e-10 degrees of reverse azimuth. Precision reduces as test
         points approach antipodal because the precision of VDIST is reduced
         for nearly antipodal points.
      6. Tested but no warranty. Use at your own risk.
         Errors are up to about 200 meters for Jupiter and 1 kilometer for Saturn, so use geodesic_direct() for these.
      7. Ver 1.0, Michael Kleder, November 2007. Ver 2.0, Joaquim Luis, September 2008

    Added ellipsoid and vectorized whenever possible. Also, lon2 is always converted to the [-180
    180] interval.
    Joaquim Luis

    References
    ----------
    * Vincenty, T. (1975). Direct and inverse solutions of geodesics on the ellipsoid with
      application of nested equations. Survey Review 23(176), 88-93.
      https://doi.org/10.1179/sre.1975.23.176.88
    """

    lat1, lon1, rng, azim = match_shapes(*sequence2array(lat1, lon1, rng, azim))

    try:
        if (rng < 0.0).any():
            raise ValueError("Ground distance must be positive")
    except AttributeError:
        if rng < 0.0:
            raise ValueError("Ground distance must be positive")

    ell = resolve_ellipsoid(ell)

    a = ell.semimajor_axis
    b = ell.semiminor_axis
    f = ell.flattening

    if deg:
        lat1 = radians(lat1)  # intial latitude in radians
        lon1 = radians(lon1)  # intial longitude in radians
        azim = radians(azim)
    else:
        # latitude is adjusted in-place near the poles: don't modify caller's array
        lat1 = copy(lat1)

    try:
        if (abs(lat1) > pi / 2).any():
            raise ValueError("Input lat. must be between -90 and 90 deg., inclusive.")
    except AttributeError:
        if abs(lat1) > pi / 2:
            raise ValueError("Input lat. must be between -90 and 90 deg., inclusive.")

    # correct for errors at exact poles by adjusting 0.6 millimeters:
    try:
        i = abs(pi / 2 - abs(lat1)) < 1e-10
        lat1[i] = sign(lat1[i]) * (pi / 2 - (1e-10))
    except TypeError:
        if abs(pi / 2 - abs(lat1)) < 1e-10:
            lat1 = sign(lat1) * (pi / 2 - (1e-10))

    alpha1 = azim  # inital azimuth in radians
    sinAlpha1 = sin(alpha1)
    cosAlpha1 = cos(alpha1)

    tanU1 = (1 - f) * tan(lat1)
    cosU1 = 1 / sqrt(1 + tanU1**2)
    sinU1 = tanU1 * cosU1
    sigma1 = atan2(tanU1, cosAlpha1)
    sinAlpha = cosU1 * sinAlpha1
    cosSqAlpha = 1 - sinAlpha * sinAlpha
    uSq = cosSqAlpha * (a**2 - b**2) / b**2
    A = 1 + uSq / 16384 * (4096 + uSq * (-768 + uSq * (320 - 175 * uSq)))
    B = uSq / 1024 * (256 + uSq * (-128 + uSq * (74 - 47 * uSq)))

    sigma = rng / (b * A)
    sigmaP = 2 * pi

    sinSigma = nan
    cosSigma = nan
    cos2SigmaM = nan

    try:
        i = (abs(sigma - sigmaP) > 1e-12).any()
    except AttributeError:
        i = abs(sigma - sigmaP) > 1e-12

    # a few iterations are enough for Earth, but rounding can keep float32 from settling
    for _ in range(50):
        if not i:
            break
        cos2SigmaM = cos(2 * sigma1 + sigma)
        sinSigma = sin(sigma)
        cosSigma = cos(sigma)
        deltaSigma = (
            B
            * sinSigma
            * (
                cos2SigmaM
                + B
                / 4
                * (
                    cosSigma * (-1 + 2 * cos2SigmaM * cos2SigmaM)
                    - B
                    / 6
                    * cos2SigmaM
                    * (-3 + 4 * sinSigma * sinSigma)
                    * (-3 + 4 * cos2SigmaM * cos2SigmaM)
                )
            )
        )
        sigmaP = sigma
        sigma = rng / (b * A) + deltaSigma
        try:
            i = (abs(sigma - sigmaP) > 1e-12).any()
        except AttributeError:
            i = abs(sigma - sigmaP) > 1e-12

    tmp = sinU1 * sinSigma - cosU1 * cosSigma * cosAlpha1
    lat2 = atan2(
        sinU1 * cosSigma + cosU1 * sinSigma * cosAlpha1,
        (1 - f) * sqrt(sinAlpha * sinAlpha + tmp**2),
    )

    lamb = atan2(sinSigma * sinAlpha1, cosU1 * cosSigma - sinU1 * sinSigma * cosAlpha1)

    C = f / 16 * cosSqAlpha * (4 + f * (4 - 3 * cosSqAlpha))
    L = lamb - (
        f
        * (1 - C)
        * sinAlpha
        * (sigma + C * sinSigma * (cos2SigmaM + C * cosSigma * (-1 + 2 * cos2SigmaM * cos2SigmaM)))
    )

    lon2 = lon1 + L
    # Truncates angles into the [-pi pi] range
    # if lon2 > pi:
    #    lon2 = pi*((absolute(lon2)/pi) -
    #       2*ceil(((absolute(lon2)/pi)-1)/2)) * sign(lon2)

    lon2 = (lon2 + pi) % tau - pi  # normalize to [-180, 180) convention

    if deg:
        lat2 = degrees(lat2)
        lon2 = degrees(lon2)

    return lat2, lon2


def track2(
    lat1,
    lon1,
    lat2,
    lon2,
    ell: Ellipsoid | None = None,
    npts: int = 100,
    deg: bool = True,
) -> tuple:
    """
    Points along the geodesic (shortest path) between two points, like Matlab track2()

    track2() REQUIRES NumPy.

    Parameters
    ----------

    lat1 : float
        Geodetic latitude of first point (degrees)
    lon1 : float
        Geodetic longitude of first point (degrees)
    lat2 : float
        Geodetic latitude of second point (degrees)
    lon2 : float
        Geodetic longitude of second point (degrees)
    ell : Ellipsoid, optional
          reference ellipsoid
    npts : int, optional
        number of points (default is 100)
    deg : bool, optional
          angular units degrees (default) or radians

    Results
    -------

    lats : list of float
        latitudes of points along track
    lons : list of float
        longitudes of points along track

    Based on code posted to the GMT mailing list in Dec 1999 by Jim Levens and by Jeff Whitaker
    <jeffrey.s.whitaker@noaa.gov>

    References
    ----------
    * Vincenty, T. (1975). Direct and inverse solutions of geodesics on the ellipsoid with
      application of nested equations. Survey Review 23(176), 88-93.
      https://doi.org/10.1179/sre.1975.23.176.88
    """

    if npts < 2:
        raise ValueError("npts must be greater than 1")
    if npts == 2:
        return [lat1, lat2], [lon1, lon2]

    if deg:
        lat1 = radians(lat1)
        lon1 = radians(lon1)
        lat2 = radians(lat2)
        lon2 = radians(lon2)

    gcarclen = 2.0 * asin(
        sqrt((sin((lat1 - lat2) / 2)) ** 2 + cos(lat1) * cos(lat2) * (sin((lon1 - lon2) / 2)) ** 2)
    )
    # check to see if points are antipodal (if so, route is undefined).
    if abs(gcarclen - pi) < 1e-12:
        raise ValueError(
            "cannot compute intermediate points on a great circle whose endpoints are antipodal"
        )

    distance, azimuth = vdist(lat1, lon1, lat2, lon2, ell, deg=False)
    dists = linspace(0, distance, npts)

    lats, lons = vreckon(lat1, lon1, asarray(dists), azimuth, ell, deg=False)

    if deg:
        lats = degrees(lats)
        lons = degrees(lons)

    return lats, lons
