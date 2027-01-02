"""Local Cartesian coordinates with a fixed origin and any direction of their axes"""

from __future__ import annotations

from dataclasses import dataclass
from math import nan
from typing import Any

from ._typing import FloatLike
from .ecef import ecef2geodetic, geodetic2ecef
from .ellipsoid import Ellipsoid, resolve_ellipsoid
from .frames import (
    _check_rotation,
    _ecef2enu_rotation,
    _enu2ecef_rotation,
    _matmul3,
    _matvec3,
    _transpose3,
)
from .mathfun import atan2, cos, degrees, radians, sin
from .utils import doubles, unwrap_scalar

try:
    import numpy
except ImportError:
    pass

__all__ = ["LocalFrame"]


@dataclass(frozen=True)
class LocalFrame:
    """
    Local Cartesian coordinates with a fixed origin, such as a map of a robot or a site

    The origin is given once, instead of with each conversion. By default x is east, y is north and
    z is up, like ``geodetic2enu()``. The axes can also be turned by an azimuth, or found from points
    that are known in both systems, with ``LocalFrame.fit()``.

    Local coordinates are in meters, unless the frame has a ``scale``, such as for a 3D model that was
    made from photos. They are then in units of ``scale`` meters, and so are local vectors.

    An instance can't be modified.
    """

    lat0: float  # geodetic latitude of the origin
    lon0: float  # geodetic longitude of the origin
    h0: float  # altitude of the origin above the ellipsoid [meters]
    ell: Ellipsoid
    deg: bool  # angles are in degrees
    origin: tuple  # ECEF coordinates of the origin [meters]
    matrix: tuple  # 3x3 rotation matrix from local axes to ECEF
    scale: float  # length of a local unit [meters]

    def __init__(
        self,
        lat0: float,
        lon0: float,
        h0: float = 0.0,
        azimuth: float = 0.0,
        ell: Ellipsoid | None = None,
        deg: bool = True,
        *,
        matrix=None,
        scale: float = 1.0,
    ):
        """
        Define a local frame by its origin and the direction of its axes

        Parameters
        ----------
        lat0 : float
            geodetic latitude of the origin
        lon0 : float
            geodetic longitude of the origin
        h0 : float, optional
            altitude of the origin above the ellipsoid [meters]
        azimuth : float, optional
            azimuth of the y axis, clockwise from north. The x axis is 90 degrees clockwise of it.
        ell : Ellipsoid, optional
            reference ellipsoid
        deg : bool, optional
            angles are in degrees, here and in all conversions  (False: radians)
        matrix : optional
            3x3 rotation matrix from local axes to east, north, up at the origin, in place of
            ``azimuth``, for axes that aren't level
        scale : float, optional
            length of a local unit [meters]
        """

        lat0, lon0, h0, azimuth, scale = (float(v) for v in (lat0, lon0, h0, azimuth, scale))
        if not 0 < scale < float("inf"):
            raise ValueError("scale must be positive")
        ell = resolve_ellipsoid(ell)

        if matrix is None:
            az = radians(azimuth) if deg else azimuth
            c, s = float(cos(az)), float(sin(az))
            local2enu: tuple = ((c, s, 0.0), (-s, c, 0.0), (0.0, 0.0, 1.0))
        elif azimuth:
            raise ValueError("give either an azimuth or a matrix, not both")
        else:
            _check_rotation(matrix)
            local2enu = tuple(tuple(float(v) for v in row) for row in matrix)

        rotation = _matmul3(_enu2ecef_rotation(lat0, lon0, deg=deg), local2enu)

        self._assign(
            lat0=lat0,
            lon0=lon0,
            h0=h0,
            ell=ell,
            deg=bool(deg),
            origin=tuple(float(v) for v in geodetic2ecef(lat0, lon0, h0, ell, deg=deg)),
            matrix=tuple(tuple(float(v) for v in row) for row in rotation),
            scale=scale,
        )

    def _assign(self, **values) -> None:
        # frozen dataclass: assign via object.__setattr__
        for key, value in values.items():
            object.__setattr__(self, key, value)

    @classmethod
    def fit(
        cls,
        x,
        y,
        z,
        lat,
        lon,
        h,
        *,
        level: bool = True,
        scale: bool = False,
        ell: Ellipsoid | None = None,
        deg: bool = True,
    ) -> tuple[LocalFrame, Any]:
        """
        Find the local frame from points that are known in both local and geodetic coordinates

        This is the frame with the least sum of squared distances between the two positions of each
        point. NumPy is required.

        Parameters
        ----------
        x : sequence of float
            local x of the points [meters, unless ``scale`` is True]
        y : sequence of float
            local y of the points [meters, unless ``scale`` is True]
        z : sequence of float
            local z of the points [meters, unless ``scale`` is True]
        lat : sequence of float
            geodetic latitude of the points
        lon : sequence of float
            geodetic longitude of the points
        h : sequence of float
            altitude of the points above the ellipsoid [meters]
        level : bool, optional
            the z axis is known to point up at the origin, so only the azimuth and origin are found.
            This needs two points. With ``level=False`` the tilt is found too, which needs three
            points that aren't on a line, and is uncertain if they nearly are.
        scale : bool, optional
            the length of a local unit isn't known, and is found too. The default is that it's a meter.
        ell : Ellipsoid, optional
            reference ellipsoid
        deg : bool, optional
            degrees input, and in all conversions of the frame  (False: radians)

        Results
        -------
        frame : LocalFrame
            local frame
        miss : array-like float
            distance between the two positions of each point [meters]. It is NaN for points with a
            NaN coordinate, which aren't used.

        References
        ----------
        * Kabsch, W. (1976). A solution for the best rotation to relate two sets of vectors. Acta
          Crystallographica A32, 922-923. https://doi.org/10.1107/S0567739476001873
        * Umeyama, S. (1991). Least-squares estimation of transformation parameters between two point
          patterns. IEEE Transactions on Pattern Analysis and Machine Intelligence 13(4), 376-380.
          https://doi.org/10.1109/34.88573
        """

        try:
            values = [numpy.asarray(v, dtype=float) for v in (x, y, z, lat, lon, h)]
        except NameError:
            raise ImportError("LocalFrame.fit() needs NumPy") from None

        columns = numpy.broadcast_arrays(*values)
        if columns[0].ndim != 1:
            raise ValueError("the coordinates must be sequences of points")

        ell = resolve_ellipsoid(ell)
        options: dict[str, Any] = {"ell": ell, "deg": deg}
        known = numpy.isfinite(numpy.stack(columns)).all(axis=0)
        if known.sum() < (2 if level else 3):
            raise ValueError(f"at least {2 if level else 3} points are needed")
        local = numpy.stack(columns[:3])[:, known]
        lat, lon, h = (c[known] for c in columns[3:])
        ecef = numpy.stack(geodetic2ecef(lat, lon, h, ell, deg=deg))

        local_mean, ecef_mean = local.mean(axis=1), ecef.mean(axis=1)
        a, b = local - local_mean[:, None], ecef - ecef_mean[:, None]

        def unit(matrix) -> float:
            if not scale:
                return 1.0
            size = float((b * (matrix @ a)).sum() / (a**2).sum())
            if not size > 0:
                raise ValueError("these points don't determine the scale of the frame")
            return size

        if level:
            # up at the origin depends on where the origin is, which is first taken to be the mean
            origin = ecef_mean
            for _ in range(20):
                lat0, lon0, _ = ecef2geodetic(*origin.tolist(), **options)
                enu2ecef = numpy.array(_enu2ecef_rotation(lat0, lon0, deg=deg), dtype=float)
                matrix = enu2ecef @ _level_rotation(a, enu2ecef.T @ b)
                last, origin = origin, ecef_mean - unit(matrix) * (matrix @ local_mean)
                if abs(origin - last).max() < 1e-7:
                    break
        else:
            u, strength, vt = numpy.linalg.svd(b @ a.T)
            if strength[1] <= 1e-12 * strength[0]:
                raise ValueError("these points are on a line, so they don't determine the tilt")
            # the nearest rotation, not a reflection
            mirror = numpy.diag((1, 1, numpy.sign(numpy.linalg.det(u) * numpy.linalg.det(vt))))
            matrix = u @ mirror @ vt
            origin = ecef_mean - unit(matrix) * (matrix @ local_mean)

        lat0, lon0, h0 = (float(v) for v in ecef2geodetic(*origin.tolist(), **options))

        frame = cls.__new__(cls)
        frame._assign(
            lat0=lat0,
            lon0=lon0,
            h0=h0,
            ell=ell,
            deg=bool(deg),
            origin=tuple(origin.tolist()),
            matrix=tuple(tuple(row) for row in matrix.tolist()),
            scale=unit(matrix),
        )

        miss = numpy.full(known.shape, nan)
        found = frame.scale * (matrix @ local) + origin[:, None]
        miss[known] = numpy.sqrt(((found - ecef) ** 2).sum(axis=0))

        return frame, miss

    @property
    def enu_matrix(self) -> tuple:
        """3x3 rotation matrix from local axes to east, north, up at the origin"""

        return tuple(
            tuple(float(v) for v in row)
            for row in _matmul3(_ecef2enu_rotation(self.lat0, self.lon0, self.deg), self.matrix)
        )

    @property
    def azimuth(self) -> float:
        """Azimuth of the y axis at the origin, clockwise from north, from -180 to 180 degrees"""

        east, north, _ = self.enu_matrix
        azimuth = atan2(east[1], north[1])

        return float(degrees(azimuth) if self.deg else azimuth)

    def geodetic2local(self, lat: FloatLike, lon: FloatLike, h: FloatLike) -> tuple:
        """
        Geodetic to local coordinates

        Parameters
        ----------
        lat : array-like float
            geodetic latitude
        lon : array-like float
            geodetic longitude
        h : array-like float
            altitude above the ellipsoid [meters]

        Results
        -------
        x : array-like float
            local x [meters, or units of ``scale``]
        y : array-like float
            local y [meters, or units of ``scale``]
        z : array-like float
            local z [meters, or units of ``scale``]
        """

        lat, lon, h = doubles(lat, lon, h)
        return self.ecef2local(*geodetic2ecef(lat, lon, h, self.ell, deg=self.deg))

    def local2geodetic(self, x: FloatLike, y: FloatLike, z: FloatLike) -> tuple:
        """
        Local to geodetic coordinates

        Parameters
        ----------
        x : array-like float
            local x [meters, or units of ``scale``]
        y : array-like float
            local y [meters, or units of ``scale``]
        z : array-like float
            local z [meters, or units of ``scale``]

        Results
        -------
        lat : array-like float
            geodetic latitude
        lon : array-like float
            geodetic longitude
        h : array-like float
            altitude above the ellipsoid [meters]
        """

        x, y, z = self.local2ecef(x, y, z)

        return ecef2geodetic(x, y, z, self.ell, deg=self.deg)

    def ecef2local(self, x: FloatLike, y: FloatLike, z: FloatLike) -> tuple:
        """
        ECEF to local coordinates

        Parameters
        ----------
        x : array-like float
            x ECEF coordinate [meters]
        y : array-like float
            y ECEF coordinate [meters]
        z : array-like float
            z ECEF coordinate [meters]

        Results
        -------
        x : array-like float
            local x [meters, or units of ``scale``]
        y : array-like float
            local y [meters, or units of ``scale``]
        z : array-like float
            local z [meters, or units of ``scale``]
        """

        x, y, z = doubles(x, y, z)
        x0, y0, z0 = self.origin

        return self.ecef2localv(x - x0, y - y0, z - z0)  # type: ignore[operator]

    def local2ecef(self, x: FloatLike, y: FloatLike, z: FloatLike) -> tuple:
        """
        Local to ECEF coordinates

        Parameters
        ----------
        x : array-like float
            local x [meters, or units of ``scale``]
        y : array-like float
            local y [meters, or units of ``scale``]
        z : array-like float
            local z [meters, or units of ``scale``]

        Results
        -------
        x : array-like float
            x ECEF coordinate [meters]
        y : array-like float
            y ECEF coordinate [meters]
        z : array-like float
            z ECEF coordinate [meters]
        """

        return tuple(v + v0 for v, v0 in zip(self.local2ecefv(x, y, z), self.origin))

    def ecef2localv(self, u: FloatLike, v: FloatLike, w: FloatLike) -> tuple:
        """
        ECEF vector, such as a velocity, to local axes

        Parameters
        ----------
        u : array-like float
            x ECEF component
        v : array-like float
            y ECEF component
        w : array-like float
            z ECEF component

        Results
        -------
        x : array-like float
            local x component
        y : array-like float
            local y component
        z : array-like float
            local z component
        """

        return tuple(c / self.scale for c in _rotate(_transpose3(self.matrix), u, v, w))

    def local2ecefv(self, x: FloatLike, y: FloatLike, z: FloatLike) -> tuple:
        """
        Vector in local axes, such as a velocity, to ECEF

        Parameters
        ----------
        x : array-like float
            local x component
        y : array-like float
            local y component
        z : array-like float
            local z component

        Results
        -------
        u : array-like float
            x ECEF component
        v : array-like float
            y ECEF component
        w : array-like float
            z ECEF component
        """

        return tuple(c * self.scale for c in _rotate(self.matrix, x, y, z))


def _level_rotation(a, b):
    """Turn about the z axis from a to b, which are both relative to their mean"""

    c = (a[0] * b[0] + a[1] * b[1]).sum()
    s = (a[0] * b[1] - a[1] * b[0]).sum()
    size = numpy.hypot(c, s)
    if size <= 1e-12 * numpy.sqrt((a**2).sum() * (b**2).sum()):
        raise ValueError("these points don't determine the azimuth of the frame")

    return numpy.array(((c, -s, 0), (s, c, 0), (0, 0, size))) / size


def _rotate(matrix: tuple, x, y, z) -> tuple:
    return unwrap_scalar(*_matvec3(matrix, doubles(x, y, z)))
