"""transforms involving ECI earth-centered inertial"""

from __future__ import annotations

from datetime import datetime
from math import tau
import sys

try:
    import numpy
except ImportError:
    pass

from ._astropy import have_astropy
from ._typing import TimesLike
from .earth_orientation import (
    eci_to_ecef_matrix,
    eci_to_ecef_matrix_rate,
    matvec3,
    polar_motion_matrix,
    teme_to_ecef_matrix,
    teme_to_ecef_matrix_rate,
    transpose3,
    warn_eop_ignored,
)
from .timeconv import single_time, str2dt, times2array
from .utils import match_shapes, sequence2array, unwrap_scalar

__all__ = [
    "eci2ecef",
    "eci2ecef_matrix",
    "ecef2eci_matrix",
    "ecef2eci",
    "eci2ecef_state",
    "ecef2eci_state",
    "eci2ecef_accel",
    "ecef2eci_accel",
    "teme2ecef",
    "ecef2teme",
    "teme2ecef_state",
    "ecef2teme_state",
]

# radians per second, relative to the stars (IERS Conventions)
_EARTH_ROTATION_RATE = tau * 1.00273781191135448 / 86400


def eci2ecef(
    x,
    y,
    z,
    time: TimesLike,
    force_non_astropy: bool = False,
    *,
    delta_ut1: float = 0.0,
    xp: float = 0.0,
    yp: float = 0.0,
) -> tuple:
    """
    Observer => Point  ECI  =>  ECEF

    For the Astropy path, this converts from GCRS to ITRS.
    For the pure-Python path, this uses a J2000-like inertial frame with
    precession, truncated nutation, sidereal rotation, and optional polar motion.

    Parameters
    ----------
    x : array-like float
        ECI x-location [meters]
    y : array-like float
        ECI y-location [meters]
    z : array-like float
        ECI z-location [meters]
    time : datetime.datetime, or a list or array of these
        time of observation (UTC). Use one time for all points, or one time per point.
    force_non_astropy : bool
        if True, force use of less accurate Numpy implementation even if Astropy is available
    delta_ut1 : float, optional
        UT1-UTC in seconds for the pure-Python path. Defaults to ``0.0``.
    xp : float, optional
        Polar motion x coordinate in arcseconds for the pure-Python path.
    yp : float, optional
        Polar motion y coordinate in arcseconds for the pure-Python path.

    Results
    -------
    x_ecef : array-like float
        x ECEF coordinate
    y_ecef : array-like float
        y ECEF coordinate
    z_ecef : array-like float
        z ECEF coordinate

    References
    ----------
    * Vallado, D. A. (2013). Fundamentals of Astrodynamics and Applications, 4th ed. Microcosm
      Press.
    * Seidelmann, P. K. (1982). 1980 IAU theory of nutation: the final report of the IAU Working
      Group on Nutation. Celestial Mechanics 27, 79-106. https://doi.org/10.1007/BF01228952
    * Petit, G., and Luzum, B., eds. (2010). IERS Conventions (2010). IERS Technical Note 36.
      https://iers-conventions.obspm.fr
    """

    if not force_non_astropy and have_astropy():
        warn_eop_ignored(delta_ut1, xp, yp)
        xe, ye, ze = eci2ecef_astropy(x, y, z, time)
    else:
        xe, ye, ze = eci2ecef_numpy(x, y, z, time, delta_ut1=delta_ut1, xp=xp, yp=yp)

    return unwrap_scalar(xe, ye, ze)


def eci2ecef_astropy(x, y, z, t: TimesLike) -> tuple:
    """
    eci2ecef using Astropy

    see eci2ecef() for description
    """

    import astropy.units as u
    from astropy.coordinates import GCRS, ITRS, CartesianRepresentation

    t, x, y, z = _match_times(t, x, y, z)
    gcrs = GCRS(CartesianRepresentation(x * u.m, y * u.m, z * u.m), obstime=t)
    itrs = gcrs.transform_to(ITRS(obstime=t))

    x_ecef = itrs.x.value
    y_ecef = itrs.y.value
    z_ecef = itrs.z.value

    return _missing2nan(x_ecef, y_ecef, z_ecef)


def eci2ecef_numpy(
    x,
    y,
    z,
    t: TimesLike,
    *,
    delta_ut1: float = 0.0,
    xp: float = 0.0,
    yp: float = 0.0,
) -> tuple:
    """
    eci2ecef using the internal pure-Python Earth orientation model.

    see eci2ecef() for description
    """

    utc, x, y, z = _match_utc(t, x, y, z)
    rotation = eci_to_ecef_matrix(utc, delta_ut1=delta_ut1, xp=xp, yp=yp)
    return unwrap_scalar(*_apply_rotation(rotation, x, y, z))


def ecef2eci(
    x,
    y,
    z,
    time: TimesLike,
    force_non_astropy: bool = False,
    *,
    delta_ut1: float = 0.0,
    xp: float = 0.0,
    yp: float = 0.0,
) -> tuple:
    """
    Point => Point   ECEF => ECI

    J2000 frame

    Parameters
    ----------

    x : array-like float
        point x ECEF coordinate
    y : array-like float
        point y ECEF coordinate
    z : array-like float
        point z ECEF coordinate
    time : datetime.datetime, or a list or array of these
        time of observation (UTC). Use one time for all points, or one time per point.
    force_non_astropy : bool
        if True, force use of less accurate Numpy implementation even if Astropy is available
    delta_ut1 : float, optional
        UT1-UTC in seconds for the pure-Python path. Defaults to ``0.0``.
    xp : float, optional
        Polar motion x coordinate in arcseconds for the pure-Python path.
    yp : float, optional
        Polar motion y coordinate in arcseconds for the pure-Python path.

    Results
    -------
    x_eci : array-like float
        x ECI coordinate
    y_eci : array-like float
        y ECI coordinate
    z_eci : array-like float
        z ECI coordinate

    References
    ----------
    * Vallado, D. A. (2013). Fundamentals of Astrodynamics and Applications, 4th ed. Microcosm
      Press.
    * Seidelmann, P. K. (1982). 1980 IAU theory of nutation: the final report of the IAU Working
      Group on Nutation. Celestial Mechanics 27, 79-106. https://doi.org/10.1007/BF01228952
    * Petit, G., and Luzum, B., eds. (2010). IERS Conventions (2010). IERS Technical Note 36.
      https://iers-conventions.obspm.fr
    """

    if not force_non_astropy and have_astropy():
        warn_eop_ignored(delta_ut1, xp, yp)
        xe, ye, ze = ecef2eci_astropy(x, y, z, time)
    else:
        xe, ye, ze = ecef2eci_numpy(x, y, z, time, delta_ut1=delta_ut1, xp=xp, yp=yp)

    return unwrap_scalar(xe, ye, ze)


def ecef2eci_astropy(x, y, z, t: TimesLike) -> tuple:
    """ecef2eci using Astropy
    see ecef2eci() for description
    """
    import astropy.units as u
    from astropy.coordinates import GCRS, ITRS, CartesianRepresentation, EarthLocation

    t, x, y, z = _match_times(t, x, y, z)
    itrs = ITRS(CartesianRepresentation(x * u.m, y * u.m, z * u.m), obstime=t)
    gcrs = itrs.transform_to(GCRS(obstime=t))
    eci = EarthLocation(*gcrs.cartesian.xyz)

    return _missing2nan(eci.x.value, eci.y.value, eci.z.value)


def ecef2eci_numpy(
    x,
    y,
    z,
    t: TimesLike,
    *,
    delta_ut1: float = 0.0,
    xp: float = 0.0,
    yp: float = 0.0,
) -> tuple:
    """ecef2eci using Numpy
    see ecef2eci() for description
    """

    utc, x, y, z = _match_utc(t, x, y, z)
    rotation = transpose3(eci_to_ecef_matrix(utc, delta_ut1=delta_ut1, xp=xp, yp=yp))
    return unwrap_scalar(*_apply_rotation(rotation, x, y, z))


def eci2ecef_matrix(
    time: TimesLike,
    force_non_astropy: bool = False,
    *,
    delta_ut1: float = 0.0,
    xp: float = 0.0,
    yp: float = 0.0,
) -> tuple:
    """
    Rotation matrix that maps ECI vectors into ECEF

    It gives the same position as ``eci2ecef()``. It is also for directions, attitudes, and the
    covariance of a position, with ``rotate_covariance()``. It isn't enough for velocity relative to
    the rotating Earth: use ``eci2ecef_state()``.

    Parameters
    ----------
    time : datetime.datetime, or a list or array of these
        time (UTC)
    force_non_astropy : bool
        if True, use the internal implementation even if Astropy is available
    delta_ut1 : float, optional
        UT1-UTC in seconds for the pure-Python path. Defaults to ``0.0``.
    xp : float, optional
        Polar motion x coordinate in arcseconds for the pure-Python path.
    yp : float, optional
        Polar motion y coordinate in arcseconds for the pure-Python path.

    Results
    -------
    matrix : tuple
        3x3 rotation matrix. Its elements are arrays if there is more than one time.

    References
    ----------
    * Vallado, D. A. (2013). Fundamentals of Astrodynamics and Applications, 4th ed. Microcosm
      Press.
    * Seidelmann, P. K. (1982). 1980 IAU theory of nutation: the final report of the IAU Working
      Group on Nutation. Celestial Mechanics 27, 79-106. https://doi.org/10.1007/BF01228952
    * Petit, G., and Luzum, B., eds. (2010). IERS Conventions (2010). IERS Technical Note 36.
      https://iers-conventions.obspm.fr
    """

    if not force_non_astropy and have_astropy():
        warn_eop_ignored(delta_ut1, xp, yp)
        times = times2array(time)
        # each unit vector at all times
        extra = (1,) * (0 if times is None else times.ndim)
        x, y, z = numpy.eye(3).reshape(3, 3, *extra)
        rows = eci2ecef_astropy(x, y, z, time)
        return tuple(unwrap_scalar(*(row[j] for j in range(3))) for row in rows)

    # NaN for missing times
    utc, one = _match_utc(time, 1.0)
    rotation = eci_to_ecef_matrix(utc, delta_ut1=delta_ut1, xp=xp, yp=yp)
    return tuple(unwrap_scalar(*(one * v for v in row)) for row in rotation)


def ecef2eci_matrix(
    time: TimesLike,
    force_non_astropy: bool = False,
    *,
    delta_ut1: float = 0.0,
    xp: float = 0.0,
    yp: float = 0.0,
) -> tuple:
    """
    Rotation matrix that maps ECEF vectors into ECI

    The inverse of ``eci2ecef_matrix()``, which has more details.

    Parameters
    ----------
    time : datetime.datetime, or a list or array of these
        time (UTC)
    force_non_astropy : bool, optional
        use the pure-Python model even if Astropy is installed
    delta_ut1 : float, optional
        UT1-UTC [seconds], for the pure-Python model
    xp : float, optional
        polar motion x [arcseconds], for the pure-Python model
    yp : float, optional
        polar motion y [arcseconds], for the pure-Python model

    Results
    -------
    matrix : tuple
        3x3 rotation matrix. Its elements are arrays if there is more than one time.

    References
    ----------
    * Vallado, D. A. (2013). Fundamentals of Astrodynamics and Applications, 4th ed. Microcosm
      Press.
    * Seidelmann, P. K. (1982). 1980 IAU theory of nutation: the final report of the IAU Working
      Group on Nutation. Celestial Mechanics 27, 79-106. https://doi.org/10.1007/BF01228952
    * Petit, G., and Luzum, B., eds. (2010). IERS Conventions (2010). IERS Technical Note 36.
      https://iers-conventions.obspm.fr
    """

    return transpose3(
        eci2ecef_matrix(time, force_non_astropy, delta_ut1=delta_ut1, xp=xp, yp=yp)
    )


def eci2ecef_state(
    x,
    y,
    z,
    vx,
    vy,
    vz,
    time: TimesLike,
    force_non_astropy: bool = False,
    *,
    delta_ut1: float = 0.0,
    xp: float = 0.0,
    yp: float = 0.0,
) -> tuple:
    """
    ECI position and velocity to ECEF

    Velocity depends on position too, because ECEF rotates with the Earth. ECEF velocity is relative
    to
    the rotating Earth, so that of a point on the ground is zero.

    Parameters
    ----------
    x : array-like float
        x ECI coordinate [meters]
    y : array-like float
        y ECI coordinate [meters]
    z : array-like float
        z ECI coordinate [meters]
    vx : array-like float
        x ECI velocity [meters/second]
    vy : array-like float
        y ECI velocity [meters/second]
    vz : array-like float
        z ECI velocity [meters/second]
    time : datetime.datetime, or a list or array of these
        one UTC time for all points, or one time per point
    force_non_astropy : bool, optional
        use the pure-Python model even if Astropy is installed
    delta_ut1 : float, optional
        UT1-UTC [seconds], for the pure-Python model
    xp : float, optional
        polar motion x [arcseconds], for the pure-Python model
    yp : float, optional
        polar motion y [arcseconds], for the pure-Python model

    Results
    -------
    x : array-like float
        x ECEF coordinate [meters]
    y : array-like float
        y ECEF coordinate [meters]
    z : array-like float
        z ECEF coordinate [meters]
    vx : array-like float
        x ECEF velocity [meters/second]
    vy : array-like float
        y ECEF velocity [meters/second]
    vz : array-like float
        z ECEF velocity [meters/second]

    References
    ----------
    * Vallado, D. A. (2013). Fundamentals of Astrodynamics and Applications, 4th ed. Microcosm
      Press.
    * Seidelmann, P. K. (1982). 1980 IAU theory of nutation: the final report of the IAU Working
      Group on Nutation. Celestial Mechanics 27, 79-106. https://doi.org/10.1007/BF01228952
    * Petit, G., and Luzum, B., eds. (2010). IERS Conventions (2010). IERS Technical Note 36.
      https://iers-conventions.obspm.fr
    """

    if not force_non_astropy and have_astropy():
        warn_eop_ignored(delta_ut1, xp, yp)
        x, y, z, vx, vy, vz = eci2ecef_state_astropy(x, y, z, vx, vy, vz, time)
    else:
        x, y, z, vx, vy, vz = eci2ecef_state_numpy(
            x,
            y,
            z,
            vx,
            vy,
            vz,
            time,
            delta_ut1=delta_ut1,
            xp=xp,
            yp=yp,
        )

    return unwrap_scalar(x, y, z, vx, vy, vz)


def eci2ecef_state_astropy(x, y, z, vx, vy, vz, t: TimesLike) -> tuple:
    """eci2ecef_state using Astropy."""

    import astropy.units as u
    from astropy.coordinates import GCRS, ITRS, CartesianDifferential, CartesianRepresentation

    # Astropy requires position and velocity of the same shape
    x, y, z, vx, vy, vz = match_shapes(*sequence2array(x, y, z, vx, vy, vz))
    t, x, y, z, vx, vy, vz = _match_times(t, x, y, z, vx, vy, vz)

    gcrs = GCRS(
        CartesianRepresentation(
            x * u.m,
            y * u.m,
            z * u.m,
            differentials=CartesianDifferential(vx * u.m / u.s, vy * u.m / u.s, vz * u.m / u.s),
        ),
        obstime=t,
    )
    itrs = gcrs.transform_to(ITRS(obstime=t))
    rep = itrs.cartesian
    diff = rep.differentials["s"]

    return _missing2nan(
        rep.x.to_value(u.m),
        rep.y.to_value(u.m),
        rep.z.to_value(u.m),
        diff.d_x.to_value(u.m / u.s),
        diff.d_y.to_value(u.m / u.s),
        diff.d_z.to_value(u.m / u.s),
    )


def eci2ecef_state_numpy(
    x,
    y,
    z,
    vx,
    vy,
    vz,
    t: TimesLike,
    *,
    delta_ut1: float = 0.0,
    xp: float = 0.0,
    yp: float = 0.0,
) -> tuple:
    """eci2ecef_state using the internal pure-Python Earth orientation model."""

    utc, x, y, z, vx, vy, vz = _match_utc(t, x, y, z, vx, vy, vz)
    rotation = eci_to_ecef_matrix(utc, delta_ut1=delta_ut1, xp=xp, yp=yp)
    rotation_rate = eci_to_ecef_matrix_rate(utc, delta_ut1=delta_ut1, xp=xp, yp=yp)
    return _apply_state_rotation(
            rotation,
            rotation_rate,
            x,
            y,
            z,
            vx,
            vy,
            vz,
            inverse=False,
        )


def ecef2eci_state(
    x,
    y,
    z,
    vx,
    vy,
    vz,
    time: TimesLike,
    force_non_astropy: bool = False,
    *,
    delta_ut1: float = 0.0,
    xp: float = 0.0,
    yp: float = 0.0,
) -> tuple:
    """
    ECEF position and velocity to ECI

    Velocity depends on position too, because ECEF rotates with the Earth. ECEF velocity is relative
    to
    the rotating Earth, so that of a point on the ground is zero.

    Parameters
    ----------
    x : array-like float
        x ECEF coordinate [meters]
    y : array-like float
        y ECEF coordinate [meters]
    z : array-like float
        z ECEF coordinate [meters]
    vx : array-like float
        x ECEF velocity [meters/second]
    vy : array-like float
        y ECEF velocity [meters/second]
    vz : array-like float
        z ECEF velocity [meters/second]
    time : datetime.datetime, or a list or array of these
        one UTC time for all points, or one time per point
    force_non_astropy : bool, optional
        use the pure-Python model even if Astropy is installed
    delta_ut1 : float, optional
        UT1-UTC [seconds], for the pure-Python model
    xp : float, optional
        polar motion x [arcseconds], for the pure-Python model
    yp : float, optional
        polar motion y [arcseconds], for the pure-Python model

    Results
    -------
    x : array-like float
        x ECI coordinate [meters]
    y : array-like float
        y ECI coordinate [meters]
    z : array-like float
        z ECI coordinate [meters]
    vx : array-like float
        x ECI velocity [meters/second]
    vy : array-like float
        y ECI velocity [meters/second]
    vz : array-like float
        z ECI velocity [meters/second]

    References
    ----------
    * Vallado, D. A. (2013). Fundamentals of Astrodynamics and Applications, 4th ed. Microcosm
      Press.
    * Seidelmann, P. K. (1982). 1980 IAU theory of nutation: the final report of the IAU Working
      Group on Nutation. Celestial Mechanics 27, 79-106. https://doi.org/10.1007/BF01228952
    * Petit, G., and Luzum, B., eds. (2010). IERS Conventions (2010). IERS Technical Note 36.
      https://iers-conventions.obspm.fr
    """

    if not force_non_astropy and have_astropy():
        warn_eop_ignored(delta_ut1, xp, yp)
        x, y, z, vx, vy, vz = ecef2eci_state_astropy(x, y, z, vx, vy, vz, time)
    else:
        x, y, z, vx, vy, vz = ecef2eci_state_numpy(
            x,
            y,
            z,
            vx,
            vy,
            vz,
            time,
            delta_ut1=delta_ut1,
            xp=xp,
            yp=yp,
        )

    return unwrap_scalar(x, y, z, vx, vy, vz)


def ecef2eci_state_astropy(x, y, z, vx, vy, vz, t: TimesLike) -> tuple:
    """ecef2eci_state using Astropy."""

    import astropy.units as u
    from astropy.coordinates import GCRS, ITRS, CartesianDifferential, CartesianRepresentation

    # Astropy requires position and velocity of the same shape
    x, y, z, vx, vy, vz = match_shapes(*sequence2array(x, y, z, vx, vy, vz))
    t, x, y, z, vx, vy, vz = _match_times(t, x, y, z, vx, vy, vz)

    itrs = ITRS(
        CartesianRepresentation(
            x * u.m,
            y * u.m,
            z * u.m,
            differentials=CartesianDifferential(vx * u.m / u.s, vy * u.m / u.s, vz * u.m / u.s),
        ),
        obstime=t,
    )
    gcrs = itrs.transform_to(GCRS(obstime=t))
    rep = gcrs.cartesian
    diff = rep.differentials["s"]

    return _missing2nan(
        rep.x.to_value(u.m),
        rep.y.to_value(u.m),
        rep.z.to_value(u.m),
        diff.d_x.to_value(u.m / u.s),
        diff.d_y.to_value(u.m / u.s),
        diff.d_z.to_value(u.m / u.s),
    )


def ecef2eci_state_numpy(
    x,
    y,
    z,
    vx,
    vy,
    vz,
    t: TimesLike,
    *,
    delta_ut1: float = 0.0,
    xp: float = 0.0,
    yp: float = 0.0,
) -> tuple:
    """ecef2eci_state using the internal pure-Python Earth orientation model."""

    utc, x, y, z, vx, vy, vz = _match_utc(t, x, y, z, vx, vy, vz)
    rotation = eci_to_ecef_matrix(utc, delta_ut1=delta_ut1, xp=xp, yp=yp)
    rotation_rate = eci_to_ecef_matrix_rate(utc, delta_ut1=delta_ut1, xp=xp, yp=yp)
    return _apply_state_rotation(
            rotation,
            rotation_rate,
            x,
            y,
            z,
            vx,
            vy,
            vz,
            inverse=True,
        )


def eci2ecef_accel(
    x,
    y,
    z,
    vx,
    vy,
    vz,
    ax,
    ay,
    az,
    time: TimesLike,
    force_non_astropy: bool = False,
    *,
    delta_ut1: float = 0.0,
    xp: float = 0.0,
    yp: float = 0.0,
) -> tuple:
    """
    Transform ECI position, velocity and acceleration to ECEF.

    Acceleration relative to the rotating Earth includes the Coriolis and centrifugal terms, so it
    depends on position and velocity too.

    Parameters
    ----------
    x, y, z : array-like float
        ECI position [meters]
    vx, vy, vz : array-like float
        ECI velocity [meters/second]
    ax, ay, az : array-like float
        ECI acceleration [meters/second^2]
    time : datetime.datetime, or a list or array of these
        one UTC time for all points, or one time per point
    force_non_astropy : bool, optional
        use the pure-Python model even if Astropy is installed
    delta_ut1, xp, yp : float, optional
        Earth orientation parameters for the pure-Python model, as in ``eci2ecef()``

    Results
    -------
    x, y, z, vx, vy, vz, ax, ay, az : array-like float
        ECEF position, velocity and acceleration

    References
    ----------
    * Vallado, D. A. (2013). Fundamentals of Astrodynamics and Applications, 4th ed. Microcosm
      Press.
    * Seidelmann, P. K. (1982). 1980 IAU theory of nutation: the final report of the IAU Working
      Group on Nutation. Celestial Mechanics 27, 79-106. https://doi.org/10.1007/BF01228952
    * Petit, G., and Luzum, B., eds. (2010). IERS Conventions (2010). IERS Technical Note 36.
      https://iers-conventions.obspm.fr
    """

    x, y, z, vx, vy, vz, ax, ay, az = match_shapes(
        *sequence2array(x, y, z, vx, vy, vz, ax, ay, az)
    )
    options = {"delta_ut1": delta_ut1, "xp": xp, "yp": yp}

    state = eci2ecef_state(x, y, z, vx, vy, vz, time, force_non_astropy, **options)
    rotated = eci2ecef(ax, ay, az, time, force_non_astropy, **options)
    rotating = _rotation_acceleration(state, xp, yp)

    return *state, *(a - b for a, b in zip(rotated, rotating))


def ecef2eci_accel(
    x,
    y,
    z,
    vx,
    vy,
    vz,
    ax,
    ay,
    az,
    time: TimesLike,
    force_non_astropy: bool = False,
    *,
    delta_ut1: float = 0.0,
    xp: float = 0.0,
    yp: float = 0.0,
) -> tuple:
    """
    Transform ECEF position, velocity and acceleration to ECI.

    ECEF velocity and acceleration are relative to the rotating Earth. Those of a point on the
    ground
    are zero.

    Parameters
    ----------
    x, y, z : array-like float
        ECEF position [meters]
    vx, vy, vz : array-like float
        ECEF velocity [meters/second]
    ax, ay, az : array-like float
        ECEF acceleration [meters/second^2]
    time : datetime.datetime, or a list or array of these
        one UTC time for all points, or one time per point
    force_non_astropy : bool, optional
        use the pure-Python model even if Astropy is installed
    delta_ut1, xp, yp : float, optional
        Earth orientation parameters for the pure-Python model, as in ``ecef2eci()``

    Results
    -------
    x, y, z, vx, vy, vz, ax, ay, az : array-like float
        ECI position, velocity and acceleration

    References
    ----------
    * Vallado, D. A. (2013). Fundamentals of Astrodynamics and Applications, 4th ed. Microcosm
      Press.
    * Seidelmann, P. K. (1982). 1980 IAU theory of nutation: the final report of the IAU Working
      Group on Nutation. Celestial Mechanics 27, 79-106. https://doi.org/10.1007/BF01228952
    * Petit, G., and Luzum, B., eds. (2010). IERS Conventions (2010). IERS Technical Note 36.
      https://iers-conventions.obspm.fr
    """

    x, y, z, vx, vy, vz, ax, ay, az = (
        1.0 * v for v in match_shapes(*sequence2array(x, y, z, vx, vy, vz, ax, ay, az))
    )
    options = {"delta_ut1": delta_ut1, "xp": xp, "yp": yp}

    state = ecef2eci_state(x, y, z, vx, vy, vz, time, force_non_astropy, **options)
    rotating = _rotation_acceleration((x, y, z, vx, vy, vz), xp, yp)
    total = (ax + rotating[0], ay + rotating[1], az + rotating[2])

    return *state, *ecef2eci(*total, time, force_non_astropy, **options)


def _rotation_acceleration(state: tuple, xp: float, yp: float) -> tuple:
    """
    2 w x v + w x (w x r), for ECEF position and velocity, and the Earth's rotation vector w

    With Astropy, xp and yp are zero here although Astropy uses the actual ones. The effect on
    acceleration is about 2e-6 m/s^2 in low Earth orbit.
    """

    w = tuple(row[2] * _EARTH_ROTATION_RATE for row in polar_motion_matrix(xp, yp))
    coriolis = _cross(w, state[3:])
    centripetal = _cross(w, _cross(w, state[:3]))

    return tuple(2 * a + b for a, b in zip(coriolis, centripetal))


def _cross(a, b) -> tuple:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def teme2ecef(
    x,
    y,
    z,
    time: TimesLike,
    force_non_astropy: bool = False,
    *,
    delta_ut1: float = 0.0,
    xp: float = 0.0,
    yp: float = 0.0,
) -> tuple:
    """
    Point => Point  TEME => ECEF

    TEME (true equator, mean equinox) is the inertial frame of SGP4 output, from two-line
    elements (TLE). It is not the frame used by ``eci2ecef()``, which would be tens of
    kilometers off for a satellite in low Earth orbit.

    SGP4 software typically gives kilometers, which need to be converted to meters.

    Parameters
    ----------
    x : array-like float
        TEME x-location [meters]
    y : array-like float
        TEME y-location [meters]
    z : array-like float
        TEME z-location [meters]
    time : datetime.datetime, or a list or array of these
        time of observation (UTC). Use one time for all points, or one time per point.
    force_non_astropy : bool
        if True, use the internal implementation even if Astropy is available
    delta_ut1 : float, optional
        UT1-UTC in seconds for the pure-Python path. Defaults to ``0.0``.
    xp : float, optional
        Polar motion x coordinate in arcseconds for the pure-Python path.
    yp : float, optional
        Polar motion y coordinate in arcseconds for the pure-Python path.

    Results
    -------
    x_ecef : array-like float
        x ECEF coordinate
    y_ecef : array-like float
        y ECEF coordinate
    z_ecef : array-like float
        z ECEF coordinate

    References
    ----------
    * Vallado, D. A., Crawford, P., Hujsak, R., and Kelso, T. S. (2006). Revisiting Spacetrack
      Report #3. AIAA 2006-6753. https://doi.org/10.2514/6.2006-6753
    """

    if not force_non_astropy and have_astropy():
        warn_eop_ignored(delta_ut1, xp, yp)
        return unwrap_scalar(*_teme_astropy(x, y, z, time, inverse=False))

    utc, x, y, z = _match_utc(time, x, y, z)
    rotation = teme_to_ecef_matrix(utc, delta_ut1=delta_ut1, xp=xp, yp=yp)
    return unwrap_scalar(*_apply_rotation(rotation, x, y, z))


def ecef2teme(
    x,
    y,
    z,
    time: TimesLike,
    force_non_astropy: bool = False,
    *,
    delta_ut1: float = 0.0,
    xp: float = 0.0,
    yp: float = 0.0,
) -> tuple:
    """
    Point => Point  ECEF => TEME

    TEME (true equator, mean equinox) is the inertial frame used by SGP4.

    Parameters
    ----------
    x : array-like float
        x ECEF coordinate [meters]
    y : array-like float
        y ECEF coordinate [meters]
    z : array-like float
        z ECEF coordinate [meters]
    time : datetime.datetime, or a list or array of these
        time of observation (UTC). Use one time for all points, or one time per point.
    force_non_astropy : bool
        if True, use the internal implementation even if Astropy is available
    delta_ut1 : float, optional
        UT1-UTC in seconds for the pure-Python path. Defaults to ``0.0``.
    xp : float, optional
        Polar motion x coordinate in arcseconds for the pure-Python path.
    yp : float, optional
        Polar motion y coordinate in arcseconds for the pure-Python path.

    Results
    -------
    x_teme : array-like float
        x TEME coordinate
    y_teme : array-like float
        y TEME coordinate
    z_teme : array-like float
        z TEME coordinate

    References
    ----------
    * Vallado, D. A., Crawford, P., Hujsak, R., and Kelso, T. S. (2006). Revisiting Spacetrack
      Report #3. AIAA 2006-6753. https://doi.org/10.2514/6.2006-6753
    """

    if not force_non_astropy and have_astropy():
        warn_eop_ignored(delta_ut1, xp, yp)
        return unwrap_scalar(*_teme_astropy(x, y, z, time, inverse=True))

    utc, x, y, z = _match_utc(time, x, y, z)
    rotation = teme_to_ecef_matrix(utc, delta_ut1=delta_ut1, xp=xp, yp=yp)
    return unwrap_scalar(*_apply_rotation(transpose3(rotation), x, y, z))


def _teme_astropy(x, y, z, t: TimesLike, *, inverse: bool) -> tuple:
    """TEME to ECEF using Astropy, or ECEF to TEME if inverse"""

    import astropy.units as u
    from astropy.coordinates import ITRS, TEME, CartesianRepresentation

    source, target = (ITRS, TEME) if inverse else (TEME, ITRS)

    t, x, y, z = _match_times(t, x, y, z)
    point = source(CartesianRepresentation(x * u.m, y * u.m, z * u.m), obstime=t)
    xyz = point.transform_to(target(obstime=t)).cartesian

    return _missing2nan(xyz.x.to_value(u.m), xyz.y.to_value(u.m), xyz.z.to_value(u.m))


def teme2ecef_state(
    x,
    y,
    z,
    vx,
    vy,
    vz,
    time: TimesLike,
    force_non_astropy: bool = False,
    *,
    delta_ut1: float = 0.0,
    xp: float = 0.0,
    yp: float = 0.0,
) -> tuple:
    """
    TEME position and velocity to ECEF

    TEME is the inertial frame of SGP4 output, which is typically in kilometers and
    kilometers/second.

    Velocity depends on position too, because ECEF rotates with the Earth. ECEF velocity is relative
    to
    the rotating Earth, so that of a point on the ground is zero.

    Parameters
    ----------
    x : array-like float
        x TEME coordinate [meters]
    y : array-like float
        y TEME coordinate [meters]
    z : array-like float
        z TEME coordinate [meters]
    vx : array-like float
        x TEME velocity [meters/second]
    vy : array-like float
        y TEME velocity [meters/second]
    vz : array-like float
        z TEME velocity [meters/second]
    time : datetime.datetime, or a list or array of these
        one UTC time for all points, or one time per point
    force_non_astropy : bool, optional
        use the pure-Python model even if Astropy is installed
    delta_ut1 : float, optional
        UT1-UTC [seconds], for the pure-Python model
    xp : float, optional
        polar motion x [arcseconds], for the pure-Python model
    yp : float, optional
        polar motion y [arcseconds], for the pure-Python model

    Results
    -------
    x : array-like float
        x ECEF coordinate [meters]
    y : array-like float
        y ECEF coordinate [meters]
    z : array-like float
        z ECEF coordinate [meters]
    vx : array-like float
        x ECEF velocity [meters/second]
    vy : array-like float
        y ECEF velocity [meters/second]
    vz : array-like float
        z ECEF velocity [meters/second]

    References
    ----------
    * Vallado, D. A., Crawford, P., Hujsak, R., and Kelso, T. S. (2006). Revisiting Spacetrack
      Report #3. AIAA 2006-6753. https://doi.org/10.2514/6.2006-6753
    """

    if not force_non_astropy and have_astropy():
        warn_eop_ignored(delta_ut1, xp, yp)
        return unwrap_scalar(*_teme_state_astropy(x, y, z, vx, vy, vz, time, inverse=False))

    utc, x, y, z, vx, vy, vz = _match_utc(time, x, y, z, vx, vy, vz)
    rotation = teme_to_ecef_matrix(utc, delta_ut1=delta_ut1, xp=xp, yp=yp)
    rotation_rate = teme_to_ecef_matrix_rate(utc, delta_ut1=delta_ut1, xp=xp, yp=yp)
    return unwrap_scalar(
        *_apply_state_rotation(rotation, rotation_rate, x, y, z, vx, vy, vz, inverse=False)
    )


def ecef2teme_state(
    x,
    y,
    z,
    vx,
    vy,
    vz,
    time: TimesLike,
    force_non_astropy: bool = False,
    *,
    delta_ut1: float = 0.0,
    xp: float = 0.0,
    yp: float = 0.0,
) -> tuple:
    """
    ECEF position and velocity to TEME

    TEME is the inertial frame of SGP4 output, which is typically in kilometers and
    kilometers/second.

    Velocity depends on position too, because ECEF rotates with the Earth. ECEF velocity is relative
    to
    the rotating Earth, so that of a point on the ground is zero.

    Parameters
    ----------
    x : array-like float
        x ECEF coordinate [meters]
    y : array-like float
        y ECEF coordinate [meters]
    z : array-like float
        z ECEF coordinate [meters]
    vx : array-like float
        x ECEF velocity [meters/second]
    vy : array-like float
        y ECEF velocity [meters/second]
    vz : array-like float
        z ECEF velocity [meters/second]
    time : datetime.datetime, or a list or array of these
        one UTC time for all points, or one time per point
    force_non_astropy : bool, optional
        use the pure-Python model even if Astropy is installed
    delta_ut1 : float, optional
        UT1-UTC [seconds], for the pure-Python model
    xp : float, optional
        polar motion x [arcseconds], for the pure-Python model
    yp : float, optional
        polar motion y [arcseconds], for the pure-Python model

    Results
    -------
    x : array-like float
        x TEME coordinate [meters]
    y : array-like float
        y TEME coordinate [meters]
    z : array-like float
        z TEME coordinate [meters]
    vx : array-like float
        x TEME velocity [meters/second]
    vy : array-like float
        y TEME velocity [meters/second]
    vz : array-like float
        z TEME velocity [meters/second]

    References
    ----------
    * Vallado, D. A., Crawford, P., Hujsak, R., and Kelso, T. S. (2006). Revisiting Spacetrack
      Report #3. AIAA 2006-6753. https://doi.org/10.2514/6.2006-6753
    """

    if not force_non_astropy and have_astropy():
        warn_eop_ignored(delta_ut1, xp, yp)
        return unwrap_scalar(*_teme_state_astropy(x, y, z, vx, vy, vz, time, inverse=True))

    utc, x, y, z, vx, vy, vz = _match_utc(time, x, y, z, vx, vy, vz)
    rotation = teme_to_ecef_matrix(utc, delta_ut1=delta_ut1, xp=xp, yp=yp)
    rotation_rate = teme_to_ecef_matrix_rate(utc, delta_ut1=delta_ut1, xp=xp, yp=yp)
    return unwrap_scalar(
        *_apply_state_rotation(rotation, rotation_rate, x, y, z, vx, vy, vz, inverse=True)
    )


def _teme_state_astropy(x, y, z, vx, vy, vz, t: TimesLike, *, inverse: bool) -> tuple:
    """Position and velocity from TEME to ECEF using Astropy, or ECEF to TEME if inverse"""

    import astropy.units as u
    from astropy.coordinates import ITRS, TEME, CartesianDifferential, CartesianRepresentation

    source, target = (ITRS, TEME) if inverse else (TEME, ITRS)

    # Astropy requires position and velocity of the same shape
    x, y, z, vx, vy, vz = match_shapes(*sequence2array(x, y, z, vx, vy, vz))
    t, x, y, z, vx, vy, vz = _match_times(t, x, y, z, vx, vy, vz)

    velocity = CartesianDifferential(vx * u.m / u.s, vy * u.m / u.s, vz * u.m / u.s)
    state = source(
        CartesianRepresentation(x * u.m, y * u.m, z * u.m, differentials=velocity), obstime=t
    )
    xyz = state.transform_to(target(obstime=t)).cartesian
    v = xyz.differentials["s"]

    return _missing2nan(
        *(c.to_value(u.m) for c in (xyz.x, xyz.y, xyz.z)),
        *(c.to_value(u.m / u.s) for c in (v.d_x, v.d_y, v.d_z)),
    )


def _match_times(time, *values) -> tuple:
    """
    If there is more than one time, expand the times and values to the same shape

    Values are NaN where the time is missing (NaT).
    """

    values = sequence2array(*values)
    times = times2array(time)
    if times is None:
        time = single_time(time)
        if time != time:  # missing
            return datetime(2000, 1, 1), *(v * float("nan") for v in values)
        return time, *values

    times, *expanded = numpy.broadcast_arrays(times, *values)
    if times.size == 0:
        # Astropy doesn't accept an empty array of times, and any time will do
        return datetime(2000, 1, 1), *expanded

    missing = numpy.isnat(times)
    if missing.any():
        # some versions of Astropy don't accept missing times (NaT)
        times = numpy.where(missing, numpy.datetime64("2000-01-01", "us"), times)
        expanded = [numpy.where(missing, numpy.nan, v) for v in expanded]

    return times, *expanded


def _match_utc(time, *values) -> tuple:
    """As _match_times(), with a single time converted to datetime"""

    time, *matched = _match_times(time, *values)
    if not getattr(time, "shape", ()):
        return str2dt(time), *matched

    return time, *matched


def _missing2nan(*values) -> tuple:
    """Astropy masks the results for missing times (NaT). Give NaN instead."""

    return tuple(v.filled(numpy.nan) if hasattr(v, "unmasked") else v for v in values)


def _same_shape(*values):
    """Convert to float arrays of the same shape. Scalars may be mixed with arrays."""

    arrays = [numpy.asarray(v, dtype=float) for v in values]
    shapes = [v.shape for v in arrays]
    assert len({shape for shape in shapes if shape}) <= 1, f"shape mismatch: {shapes}"

    return numpy.broadcast_arrays(*arrays)


def _apply_rotation(rotation, x, y, z):
    """Apply a 3x3 rotation to scalar or NumPy coordinate inputs."""

    if "numpy" not in sys.modules:
        return matvec3(rotation, (x, y, z))

    x, y, z = _same_shape(x, y, z)

    # matvec3 only adds and multiplies, so it applies elementwise to arrays
    return matvec3(rotation, (x, y, z))


def _apply_state_rotation(
    rotation,
    rotation_rate,
    x,
    y,
    z,
    vx,
    vy,
    vz,
    *,
    inverse: bool,
):
    """Apply a position/velocity frame transform."""

    if "numpy" not in sys.modules:
        return _apply_state_rotation_scalar(
            rotation, rotation_rate, x, y, z, vx, vy, vz, inverse=inverse
        )

    x, y, z, vx, vy, vz = _same_shape(x, y, z, vx, vy, vz)

    # the 3x3 helpers only add and multiply, so they apply elementwise to arrays
    return _apply_state_rotation_scalar(
        rotation, rotation_rate, x, y, z, vx, vy, vz, inverse=inverse
    )


def _apply_state_rotation_scalar(
    rotation,
    rotation_rate,
    x,
    y,
    z,
    vx,
    vy,
    vz,
    *,
    inverse: bool,
):
    """State rotation helper for scalars or same-shape arrays."""

    if inverse:
        position = matvec3(transpose3(rotation), (x, y, z))
        coriolis = matvec3(rotation_rate, position)
        velocity = matvec3(
            transpose3(rotation),
            (vx - coriolis[0], vy - coriolis[1], vz - coriolis[2]),
        )
    else:
        position = matvec3(rotation, (x, y, z))
        spin = matvec3(rotation_rate, (x, y, z))
        rotated_velocity = matvec3(rotation, (vx, vy, vz))
        velocity = tuple(rotated_velocity[i] + spin[i] for i in range(3))

    return *position, *velocity
