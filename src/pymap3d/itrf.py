"""
Versions of the International Terrestrial Reference Frame (ITRF) and of WGS84

ECEF coordinates are in one of these versions, and at an epoch: the date at which the coordinates are valid.
Versions differ by millimeters to centimeters, and the oldest by up to 20 centimeters. Plates of the
Earth move by up to 10 centimeters per year.
"""

from __future__ import annotations

from datetime import date, datetime
from math import nan

from ._typing import FloatLike
from .ecef import ecef2enuv, ecef2geodetic
from .enu import enu2ecefv
from .mathfun import radians
from .timeconv import str2dt
from .utils import doubles, sequence2array, unwrap_scalar

__all__ = ["itrf2itrf", "plate_velocity", "itrf_names", "plate_names"]

# From ITRF2020 to each, at epoch 2015.0: translation x, y, z [millimeters], scale [parts per billion],
# rotation x, y, z [milliarcseconds], and the rates of change of these per year. From IGN and EPSG.
_EPOCH = 2015.0
_FROM_ITRF2020 = {
    "ITRF2020": ((0, 0, 0, 0, 0, 0, 0), (0, 0, 0, 0, 0, 0, 0)),
    "ITRF2014": ((-1.4, -0.9, 1.4, -0.42, 0, 0, 0), (0, -0.1, 0.2, 0, 0, 0, 0)),
    "ITRF2008": ((0.2, 1.0, 3.3, -0.29, 0, 0, 0), (0, -0.1, 0.1, 0.03, 0, 0, 0)),
    "ITRF2005": ((2.7, 0.1, -1.4, 0.65, 0, 0, 0), (0.3, -0.1, 0.1, 0.03, 0, 0, 0)),
    "ITRF2000": ((-0.2, 0.8, -34.2, 2.25, 0, 0, 0), (0.1, 0, -1.7, 0.11, 0, 0, 0)),
    "ITRF97": ((6.5, -3.9, -77.9, 3.98, 0, 0, 0.36), (0.1, -0.6, -3.1, 0.12, 0, 0, 0.02)),
    "ITRF96": ((6.5, -3.9, -77.9, 3.98, 0, 0, 0.36), (0.1, -0.6, -3.1, 0.12, 0, 0, 0.02)),
    "ITRF94": ((6.5, -3.9, -77.9, 3.98, 0, 0, 0.36), (0.1, -0.6, -3.1, 0.12, 0, 0, 0.02)),
    "ITRF93": (
        (-65.8, 1.9, -71.3, 4.47, -3.36, -4.33, 0.75),
        (-2.8, -0.2, -2.3, 0.12, -0.11, -0.19, 0.07),
    ),
    "ITRF92": ((14.5, -1.9, -85.9, 3.27, 0, 0, 0.36), (0.1, -0.6, -3.1, 0.12, 0, 0, 0.02)),
    "ITRF91": ((26.5, 12.1, -91.9, 4.67, 0, 0, 0.36), (0.1, -0.6, -3.1, 0.12, 0, 0, 0.02)),
    "ITRF90": ((24.5, 8.1, -107.9, 4.97, 0, 0, 0.36), (0.1, -0.6, -3.1, 0.12, 0, 0, 0.02)),
    "ITRF89": ((29.5, 32.1, -145.9, 8.37, 0, 0, 0.36), (0.1, -0.6, -3.1, 0.12, 0, 0, 0.02)),
    "ITRF88": ((24.5, -3.9, -169.9, 11.47, 0.1, 0, 0.36), (0.1, -0.6, -3.1, 0.12, 0, 0, 0.02)),
}

# WGS84 versions are named after the GPS week of their start. Each is the same as an ITRF version, to
# about 1 or 2 centimeters for G1150 and later, and 10 or 20 for the others.
_WGS84 = {
    "WGS84 (G2296)": "ITRF2020",
    "WGS84 (G2139)": "ITRF2014",
    "WGS84 (G1762)": "ITRF2008",
    "WGS84 (G1674)": "ITRF2008",
    "WGS84 (G1150)": "ITRF2000",
    "WGS84 (G873)": "ITRF94",
    "WGS84 (G730)": "ITRF92",
}

# ITRF2020 plate motion model: rotation [milliarcseconds/year]
_PLATES = {
    "Amur": (-0.131, -0.551, 0.837),
    "Antarctica": (-0.269, -0.312, 0.678),
    "Arabia": (1.129, -0.146, 1.438),
    "Australia": (1.487, 1.175, 1.223),
    "Caribbean": (0.207, -1.422, 0.726),
    "Eurasia": (-0.085, -0.519, 0.753),
    "India": (1.137, 0.013, 1.444),
    "Nazca": (-0.327, -1.561, 1.605),
    "North America": (0.045, -0.666, -0.098),
    "Nubia": (0.090, -0.585, 0.717),
    "Pacific": (-0.404, 1.021, -2.154),
    "South America": (-0.261, -0.282, -0.157),
    "Somalia": (-0.081, -0.719, 0.864),
}
# origin rate bias of that model [meters/year]
_ORIGIN_RATE = (0.37e-3, 0.35e-3, 0.74e-3)

_MAS = 1 / 3_600_000  # degrees


def itrf_names() -> list[str]:
    """
    Names of the reference frames that ``itrf2itrf()`` accepts

    Returns
    -------
    names : list of str
        versions of ITRF and WGS84, newest first
    """

    return [*_FROM_ITRF2020, *_WGS84]


def plate_names() -> list[str]:
    """
    Names of the plates that ``plate_velocity()`` accepts

    Returns
    -------
    names : list of str
        plates of the ITRF2020 plate motion model
    """

    return list(_PLATES)


def itrf2itrf(
    x: FloatLike,
    y: FloatLike,
    z: FloatLike,
    source: str,
    target: str,
    epoch,
    velocity: tuple | None = None,
    target_epoch=None,
) -> tuple:
    """
    ECEF coordinates in one version of ITRF or WGS84 to another

    Parameters
    ----------
    x : array-like float
        x ECEF coordinate [meters]
    y : array-like float
        y ECEF coordinate [meters]
    z : array-like float
        z ECEF coordinate [meters]
    source : str
        name of the reference frame of the coordinates, such as "ITRF2014" or "WGS84 (G2139)".
        ``itrf_names()`` lists them.
    target : str
        name of the reference frame to convert to
    epoch : array-like float, or datetime.datetime, date, str, numpy.datetime64, or a sequence of these
        when the coordinates are valid, as a year with decimals such as 2015.5, or a date
    velocity : tuple, optional
        x, y and z ECEF components of the velocity of the points in the source frame [meters/year], such
        as from ``plate_velocity()``. Only needed for target_epoch.
    target_epoch : same types as epoch, optional
        when the results are valid. The default is epoch, so that points aren't moved.

    Returns
    -------
    x : array-like float
        x ECEF coordinate [meters]
    y : array-like float
        y ECEF coordinate [meters]
    z : array-like float
        z ECEF coordinate [meters]

    Use ``geodetic2ecef()`` and ``ecef2geodetic()`` for latitude, longitude and altitude.

    "WGS84" without a version is an error, since it may be any of them.

    References
    ----------
    * Altamimi, Z., Rebischung, P., Collilieux, X., Metivier, L., and Chanard, K. (2023). ITRF2020:
      an augmented reference frame refining the modeling of nonlinear station motions. Journal of
      Geodesy 97, 47. https://doi.org/10.1007/s00190-023-01738-w
    * Petit, G. and Luzum, B., eds. (2010). IERS Conventions (2010), chapter 4. IERS Technical Note
      36. https://www.iers.org/IERS/EN/Publications/TechnicalNotes/tn36.html
    * EPSG Geodetic Parameter Dataset, for WGS84. https://epsg.org
    """

    first, second = _FROM_ITRF2020[_frame(source)], _FROM_ITRF2020[_frame(target)]
    if (velocity is None) != (target_epoch is None):
        raise ValueError("velocity and target_epoch must be given together")

    start = _year(epoch)
    if velocity is None:
        x, y, z, start = doubles(x, y, z, start)
    else:
        move = _year(target_epoch) - start
        x, y, z, start, move, *speed = doubles(x, y, z, start, move, *velocity)
        # move the points in the source frame, and convert them at the new epoch
        x, y, z = (p + v * move for p, v in zip((x, y, z), speed))
        start = start + move

    change = [
        b - a + (rb - ra) * (start - _EPOCH)
        for a, b, ra, rb in zip(first[0], second[0], first[1], second[1])
    ]
    tx, ty, tz = (v * 1e-3 for v in change[:3])
    scale = change[3] * 1e-9
    rx, ry, rz = (radians(v * _MAS) for v in change[4:])

    return unwrap_scalar(
        x + tx + scale * x - rz * y + ry * z,
        y + ty + rz * x + scale * y - rx * z,
        z + tz - ry * x + rx * y + scale * z,
    )


def plate_velocity(x: FloatLike, y: FloatLike, z: FloatLike, plate: str) -> tuple:
    """
    Velocity of a point on a plate of the Earth, in ITRF2020

    This is only for places that aren't near the edge of a plate. It is horizontal, and doesn't include
    earthquakes or the rise of land after the ice ages. Typical errors are 0.25 millimeters per year.

    Parameters
    ----------
    x : array-like float
        x ECEF coordinate [meters]
    y : array-like float
        y ECEF coordinate [meters]
    z : array-like float
        z ECEF coordinate [meters]
    plate : str
        name of the plate, such as "North America". ``plate_names()`` lists them.

    Returns
    -------
    vx : array-like float
        x ECEF component of velocity [meters/year]
    vy : array-like float
        y ECEF component of velocity [meters/year]
    vz : array-like float
        z ECEF component of velocity [meters/year]

    References
    ----------
    * Altamimi, Z., Metivier, L., Rebischung, P., Collilieux, X., Chanard, K., and Barneoud, J.
      (2023). ITRF2020 plate motion model. Geophysical Research Letters 50(24), e2023GL106373.
      https://doi.org/10.1029/2023GL106373
    """

    found = [v for name, v in _PLATES.items() if name.lower() == str(plate).strip().lower()]
    if not found:
        raise ValueError(f"unknown plate {plate!r}. Use one of: {', '.join(_PLATES)}")

    x, y, z = doubles(x, y, z)
    wx, wy, wz = (radians(v * _MAS) for v in found[0])
    vx = wy * z - wz * y + _ORIGIN_RATE[0]
    vy = wz * x - wx * z + _ORIGIN_RATE[1]
    vz = wx * y - wy * x + _ORIGIN_RATE[2]

    # the model is only for horizontal velocity
    lat, lon, _ = ecef2geodetic(x, y, z)
    east, north, _ = ecef2enuv(vx, vy, vz, lat, lon)

    return unwrap_scalar(*enu2ecefv(east, north, 0.0 * east, lat, lon))


def _frame(name: str) -> str:
    """Name of the ITRF version"""

    def simple(text: str) -> str:
        return "".join(c for c in text.upper() if c.isalnum())

    for known in _FROM_ITRF2020:
        if simple(str(name)) == simple(known):
            return known
    for known, same in _WGS84.items():
        if simple(str(name)) == simple(known):
            return same

    raise ValueError(f"unknown reference frame {name!r}. Use one of: {', '.join(itrf_names())}")


def _year(epoch):
    """Year with decimals"""

    if isinstance(epoch, str):
        epoch = str2dt(epoch)
    if isinstance(epoch, date):
        if epoch != epoch:  # pandas.NaT
            return nan
        if not isinstance(epoch, datetime):
            epoch = datetime(epoch.year, epoch.month, epoch.day)
        start = datetime(epoch.year, 1, 1, tzinfo=epoch.tzinfo)
        end = datetime(epoch.year + 1, 1, 1, tzinfo=epoch.tzinfo)
        return epoch.year + (epoch - start) / (end - start)

    (epoch,) = sequence2array(epoch)
    kind = getattr(getattr(epoch, "dtype", None), "kind", "")
    if kind == "M":
        years = epoch.astype("datetime64[Y]")
        start, end = (v.astype("datetime64[us]") for v in (years, years + 1))
        fraction = (epoch.astype("datetime64[us]") - start) / (end - start)
        return years.astype("int64") + 1970 + fraction
    if kind in ("O", "U"):
        years = [_year(v) for v in epoch.ravel().tolist()]
        return sequence2array(years)[0].reshape(epoch.shape)

    return epoch
