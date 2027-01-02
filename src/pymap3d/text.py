"""Latitude and longitude written as text, in degrees, minutes and seconds"""

from __future__ import annotations

import re
from decimal import Decimal
from math import isfinite

from ._typing import FloatLike
from .mathfun import degrees, radians
from .utils import sequence2array

try:
    import numpy
except ImportError:
    pass

__all__ = ["geodetic2text", "text2geodetic"]

_SYMBOLS = {
    "°": "d", "º": "d", "˚": "d", "d": "d", "deg": "d", "degree": "d", "degrees": "d",
    "'": "m", "′": "m", "’": "m", "‘": "m", "´": "m", "m": "m", "min": "m",
    '"': "s", "″": "s", "”": "s", "“": "s", "''": "s", "′′": "s", "’’": "s", "sec": "s",
}  # fmt: skip
_WORDS = {"north": "N", "south": "S", "east": "E", "west": "W"}

_TOKEN = re.compile(
    r"\s*(?:(?P<number>(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]\d{2,3}(?![\d.]))?)"
    r"|(?P<sign>[+\-−])|(?P<separator>[,;/:])"
    r"|(?P<symbol>''|′′|’’|[°º˚'′’‘´\"″”“])|(?P<word>[A-Za-z]+))"
)


def text2geodetic(text, deg: bool = True) -> tuple:
    """
    Read latitude and longitude from text

    Parameters
    ----------
    text : str, or sequence of str
        a latitude and a longitude in degrees, in degrees and minutes, or in degrees, minutes and
        seconds
    deg : bool, optional
        degrees output  (False: radians out)

    Results
    -------
    lat : float, or array of float for a sequence
        geodetic latitude
    lon : float, or array of float for a sequence
        geodetic longitude. It isn't changed if it is more than 180 degrees.

    All of these are read as the same position::

        42.5, -82.25
        42.5N 82.25W
        N42° 30.0' W082° 15.0'
        42°30′00″N 82°15′00″W
        82:15:00 W, 42:30:00 N
        42 30 00 N 82 15 00 W
        423000N0821500W

    Without N, S, E or W, latitude is first. Digits without spaces, as used in aviation and by ISO 6709,
    are degrees and minutes if there are 4 for latitude or 5 for longitude, and degrees, minutes and
    seconds if there are 6 or 7, not counting decimals. Decimals need a point, not a comma.

    Raises ValueError if the text can't be read for certain, or is out of range. "S" alone is south,
    not seconds.

    References
    ----------
    * ISO 6709:2022. Standard representation of geographic point location by coordinates.
    """

    if isinstance(text, str):
        lat, lon = _read(text)
        return (lat, lon) if deg else (float(radians(lat)), float(radians(lon)))

    found = [_read(t) for t in text]
    lats, lons = ([v[i] if deg else float(radians(v[i])) for v in found] for i in (0, 1))
    try:
        return numpy.asarray(lats, dtype=float), numpy.asarray(lons, dtype=float)
    except NameError:
        return lats, lons


def geodetic2text(
    lat: FloatLike, lon: FloatLike, form: str = "dms", digits: int | None = None, deg: bool = True
):
    """
    Write latitude and longitude as text, such as 42°30′00.0″N 82°15′00.0″W

    Parameters
    ----------
    lat : array-like float
        geodetic latitude, from -90 to 90 degrees
    lon : array-like float
        geodetic longitude, from -180 to 360 degrees. It is written as 0 to 180 degrees east or west.
    form : str, optional
        "dms" for degrees, minutes and seconds, "dm" for degrees and minutes, "d" for degrees
    digits : int, optional
        number of decimals of the last part. By default 1 for "dms", 3 for "dm" and 5 for "d", which
        are steps of about 3, 2 and 1 meters.
    deg : bool, optional
        degrees input  (False: radians in)

    Results
    -------
    text : str, or list of str for arrays
        latitude and longitude, which ``text2geodetic()`` can read. Arrays of more than one dimension
        give a list in the order of ``ravel()``.
    """

    try:
        parts, default = {"d": (1, 5), "dm": (2, 3), "dms": (3, 1)}[form]
    except KeyError:
        raise ValueError(f"form must be 'd', 'dm' or 'dms', not {form!r}") from None
    if digits is None:
        digits = default
    if not 0 <= digits <= 12:
        raise ValueError("digits must be from 0 to 12")

    lat, lon = sequence2array(lat, lon)
    if not deg:
        lat, lon = degrees(lat), degrees(lon)
    if getattr(lat, "ndim", 0) or getattr(lon, "ndim", 0):
        lats, lons = (v.ravel().tolist() for v in numpy.broadcast_arrays(lat, lon))
        return [_write(a, b, parts, digits) for a, b in zip(lats, lons)]
    if isinstance(lat, (list, tuple)):
        return [_write(a, b, parts, digits) for a, b in zip(lat, lon)]  # type: ignore[arg-type]

    return _write(float(lat), float(lon), parts, digits)  # type: ignore[arg-type]


def _write(lat: float, lon: float, parts: int, digits: int) -> str:
    if not (-90 <= lat <= 90 and -180 <= lon <= 360):
        raise ValueError(f"latitude {lat} or longitude {lon} is out of range")
    if lon > 180:
        lon -= 360

    return (
        f"{_angle(abs(lat), parts, digits)}{'S' if lat < 0 else 'N'} "
        f"{_angle(abs(lon), parts, digits)}{'W' if lon < 0 else 'E'}"
    )


def _angle(value: float, parts: int, digits: int) -> str:
    """Count whole units of the last decimal, so that 59.99 seconds can't be rounded to 60"""

    units = round(value * 60 ** (parts - 1) * 10**digits)
    last = units % (60 * 10**digits) if parts > 1 else units
    whole, decimals = divmod(last, 10**digits)
    text = f"{whole:02d}" if parts > 1 else f"{whole}"
    if digits:
        text += f".{decimals:0{digits}d}"
    if parts == 1:
        return f"{text}°"
    rest = units // (60 * 10**digits)
    if parts == 2:
        return f"{rest}°{text}′"

    return f"{rest // 60}°{rest % 60:02d}′{text}″"


def _read(text: str) -> tuple[float, float]:
    def wrong(why: str) -> ValueError:
        return ValueError(f"can't read latitude and longitude from {text!r}: {why}")

    # kinds of tokens: number, sign, separator, d, m, s, and hemisphere
    tokens: list[tuple[str, str]] = []
    end = 0
    rest = text.rstrip()
    while end < len(rest):
        match = _TOKEN.match(rest, end)
        if not match:
            raise wrong(f"unexpected {rest[end:].strip()[0]!r}")
        end = match.end()
        kind, value = str(match.lastgroup), str(match[str(match.lastgroup)])
        if "e" in value.lower() and kind == "number":
            # Python writes small numbers like 1.5e-05
            value = f"{Decimal(value):f}"
        if kind in ("symbol", "word"):
            low = value.lower()
            if low in _SYMBOLS:
                kind = _SYMBOLS[low]
            elif value.upper() in ("N", "S", "E", "W") or low in _WORDS:
                kind, value = "hemisphere", _WORDS.get(low, value.upper())
            else:
                raise wrong(f"unexpected {value!r}")
        tokens.append((kind, value))

    angles = _split(tokens)
    if angles is None:
        raise wrong("it isn't clear where latitude ends and longitude starts")

    values = []
    letters = []
    for angle in angles:
        letter = [v for k, v in angle if k == "hemisphere"]
        signs = [v for k, v in angle if k == "sign"]
        if len(letter) > 1 or len(signs) > 1 or (letter and signs):
            raise wrong("more than one sign or direction")
        letters.append(letter[0] if letter else "")
        values.append((angle, signs))
    if all(letters):
        if sorted(v in "NS" for v in letters) != [False, True]:
            raise wrong("it needs one of N or S and one of E or W")
    elif any(letters):
        raise wrong("only one of them has a direction")

    out = {}
    for i, ((angle, signs), direction) in enumerate(zip(values, letters)):
        is_lat = direction in "NS" if direction else i == 0
        size = _size(angle, 2 if is_lat else 3)
        if isinstance(size, str):
            raise wrong(size)
        if size > (90 if is_lat else 360):
            raise wrong("out of range")
        negative = direction in ("S", "W") or (bool(signs) and signs[0] != "+")
        out[is_lat] = -size if negative else size

    return out[True], out[False]


def _split(tokens: list) -> tuple[list, list] | None:
    """Divide into two angles, if there is only one way to do that"""

    while tokens and tokens[-1] == ("separator", "/"):
        tokens = tokens[:-1]
    kinds = [k for k, _ in tokens]
    numbers = [i for i, k in enumerate(kinds) if k == "number"]
    if len(numbers) < 2:
        return None

    breaks = [i for i, (k, v) in enumerate(tokens) if k == "separator" and v != ":"]
    if breaks:
        if len(breaks) > 1:
            return None
        first, second = tokens[: breaks[0]], tokens[breaks[0] + 1 :]
    else:
        letters = [i for i, k in enumerate(kinds) if k == "hemisphere"]
        signs = [i for i, k in enumerate(kinds) if k == "sign"]
        degree = [i for i, k in enumerate(kinds) if k == "d"]
        if len(letters) == 2:
            # letters are either before both angles or after both
            at = letters[1] if letters[0] == 0 else letters[0] + 1
        elif len(signs) == 2 or (len(signs) == 1 and signs[0] > 0):
            at = signs[-1]
        elif len(degree) == 2:
            at = degree[1] - 1
        elif len(numbers) % 2 == 0 and ":" not in [v for _, v in tokens]:
            at = numbers[len(numbers) // 2]
        elif len(numbers) % 2 == 0:
            # two groups of numbers joined by colons
            at = next((b for a, b in zip(numbers, numbers[1:]) if b == a + 1), 0)
        else:
            return None
        first, second = tokens[:at], tokens[at:]

    if not all(any(k == "number" for k, _ in part) for part in (first, second)):
        return None
    return first, second


def _size(angle: list, width: int) -> float | str:
    """Degrees from the tokens of one angle, or what is wrong"""

    angle = list(angle)
    # the direction is at the start or the end, and the sign at the start
    if angle[0][0] in ("hemisphere", "sign"):
        angle = angle[1:]
    elif angle[-1][0] == "hemisphere":
        angle = angle[:-1]
    if any(k in ("hemisphere", "sign", "separator") and v != ":" for k, v in angle):
        return "a sign or direction is in the wrong place"

    parts: list[str] = []
    units: list[str] = []
    previous = ""
    for kind, value in angle:
        if kind == "number":
            parts.append(value)
            units.append("")
        elif previous != "number":
            return f"unexpected {value!r}"
        elif value != ":":
            units[-1] = kind
        previous = kind
    if previous == "separator":
        return "unexpected ':'"
    if len(parts) > 3:
        return "more than three numbers for one angle"
    if any(unit and unit != expected for unit, expected in zip(units, "dms")):
        return "degrees, minutes and seconds are in the wrong order"
    if any("." in part for part in parts[:-1]):
        return "only the last number of an angle can have decimals"

    if len(parts) == 1 and not units[0]:
        whole, _, decimals = parts[0].partition(".")
        if len(whole) in (width + 2, width + 4):
            ends = range(width, len(whole), 2)
            parts = [whole[:width]] + [whole[i : i + 2] for i in ends]
            parts[-1] += f".{decimals}"
        elif len(whole) > width:
            return f"{whole!r} has an unexpected number of digits"

    values = [float(part) for part in parts]
    if any(v >= 60 for v in values[1:]):
        return "minutes and seconds have to be less than 60"
    size = sum(v / 60**i for i, v in enumerate(values))

    return size if isfinite(size) else "out of range"
