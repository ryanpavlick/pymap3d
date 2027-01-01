"""Height of the geoid, to convert between height above mean sea level and above the ellipsoid"""

from __future__ import annotations

from math import floor, isfinite, nan
import mmap
import os
import re
import struct
from typing import Any

try:
    import numpy
except ImportError:
    pass

from ._typing import FloatLike
from .mathfun import degrees
from .utils import match_shapes, sequence2array, unwrap_scalar

__all__ = ["Geoid"]


class Geoid:
    """
    Height of the geoid (mean sea level) above the WGS84 ellipsoid, from a grid in a file

    Altitudes in PyMap3D are above the ellipsoid. To convert to and from height above mean sea level:

        geoid = Geoid("egm96-5.pgm")
        alt = height_above_sea_level + geoid.height(lat, lon)
        height_above_sea_level = alt - geoid.height(lat, lon)

    The files are not part of PyMap3D. Download one from
    https://geographiclib.sourceforge.io/C++/doc/geoid.html
    and give the name of the ".pgm" file in it. EGM84, EGM96 and EGM2008 are available.

    Only the parts of the file that are needed are read, so large files don't use much memory.

    Parameters
    ----------
    path : str or path-like
        name of a file in the PGM format of GeographicLib

    Attributes
    ----------
    path : str
        full name of the file
    description : str
        description of the geoid, from the file

    References
    ----------
    * Karney, C. F. F. Geoid height. GeographicLib.
      https://geographiclib.sourceforge.io/C++/doc/geoid.html
    * Pavlis, N. K., Holmes, S. A., Kenyon, S. C., and Factor, J. K. (2012). The development and
      evaluation of the Earth Gravitational Model 2008 (EGM2008). Journal of Geophysical Research
      117(B4). https://doi.org/10.1029/2011JB008916
    """

    def __init__(self, path: str | os.PathLike[str]):
        self.path = os.path.abspath(path)

        with open(self.path, "rb") as file:
            self.description, offset, scale, shape, start = _read_header(file, self.path)
            self._offset, self._scale = offset, scale
            self._rows, self._columns = shape

            size = os.fstat(file.fileno()).st_size
            if size != start + 2 * shape[0] * shape[1]:
                raise ValueError(f"{self.path} is incomplete, or isn't a geoid file")
            self._data = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ)

        self._start = start
        self._grid: Any = None
        try:
            self._grid = numpy.frombuffer(self._data, dtype=">u2", offset=start).reshape(shape)
        except NameError:
            pass

    def __repr__(self) -> str:
        return f"Geoid({self.path!r})"

    def __reduce__(self):
        # open the file again in another process, instead of copying the grid
        return Geoid, (self.path,)

    def height(self, lat: FloatLike, lon: FloatLike, deg: bool = True):
        """
        Height of the geoid above the WGS84 ellipsoid

        Interpolated linearly between the points of the grid. The largest and typical (RMS) errors
        from this, compared to the same geoid model, are 1.2 and 0.04 meters for egm96-15, 0.14
        and 0.005 meters for egm96-5, and 0.14 and 0.003 meters for egm2008-2_5.

        Parameters
        ----------
        lat : array-like float
            geodetic latitude
        lon : array-like float
            longitude
        deg : bool, optional
            degrees input (False: radians in)

        Results
        -------
        height : array-like float
            height of the geoid [meters]. Negative if it is below the ellipsoid. NaN where lat or lon
            is NaN.
        """

        lat, lon = match_shapes(*sequence2array(lat, lon))
        if not deg:
            lat, lon = degrees(lat), degrees(lon)

        if self._grid is None:
            return self._height_scalar(lat, lon)
        return unwrap_scalar(self._height_array(lat, lon))[0]

    def _height_scalar(self, lat, lon) -> float:
        if not (isfinite(lat) and isfinite(lon)):
            return nan
        if abs(lat) > 90:
            raise ValueError("latitude must be between -90 and 90 degrees")

        y = (90 - lat) * (self._rows - 1) / 180
        x = (lon % 360) * self._columns / 360
        i, j = min(floor(y), self._rows - 2), floor(x)
        u, v = y - i, x - j

        return self._interpolate(self._value, i, j % self._columns, u, v)

    def _height_array(self, lat, lon):
        lat, lon = numpy.asarray(lat, dtype=float), numpy.asarray(lon, dtype=float)
        if (abs(lat) > 90).any():
            raise ValueError("latitude must be between -90 and 90 degrees")

        known = numpy.isfinite(lat) & numpy.isfinite(lon)
        lat, lon = numpy.where(known, lat, 0.0), numpy.where(known, lon, 0.0)

        y = (90 - lat) * (self._rows - 1) / 180
        x = (lon % 360) * self._columns / 360
        i = numpy.minimum(numpy.floor(y).astype(int), self._rows - 2)
        j = numpy.floor(x).astype(int)
        u, v = y - i, x - j

        height = self._interpolate(
            lambda row, column: self._grid[row, column].astype(float), i, j % self._columns, u, v
        )
        return numpy.where(known, height, nan)

    def _interpolate(self, value, i, j, u, v):
        """between rows i and i + 1, and columns j and the next, which is the first after the last"""

        k = (j + 1) % self._columns
        above = (1 - v) * value(i, j) + v * value(i, k)
        below = (1 - v) * value(i + 1, j) + v * value(i + 1, k)

        return self._offset + self._scale * ((1 - u) * above + u * below)

    def _value(self, row: int, column: int) -> int:
        place = self._start + 2 * (row * self._columns + column)
        return struct.unpack_from(">H", self._data, place)[0]


def _read_header(file, path: str) -> tuple:
    """description, offset, scale, (rows, columns), and the position of the first value"""

    error = ValueError(f"{path} isn't a geoid file in the PGM format of GeographicLib")

    if file.readline(100).strip() != b"P5":
        raise error

    comments = {}
    numbers: list[int] = []
    while len(numbers) < 3:
        line = file.readline(1000)
        comment = re.match(rb"#\s*(\S+)\s+(.*)", line)
        if comment:
            comments[comment[1].decode("latin-1")] = comment[2].decode("latin-1").strip()
        elif not line.startswith(b"#"):
            try:
                found = [int(word) for word in line.split()]
            except ValueError:
                raise error from None
            if not found:
                raise error
            numbers += found

    try:
        offset, scale = float(comments["Offset"]), float(comments["Scale"])
        columns, rows, largest = numbers
    except (KeyError, ValueError):
        raise error from None

    # the first and last rows are the poles, so there is an odd number if they are evenly spaced
    # about the equator
    if largest != 65535 or columns < 2 or rows < 3 or rows % 2 == 0:
        raise error

    return comments.get("Description", ""), offset, scale, (rows, columns), file.tell()
