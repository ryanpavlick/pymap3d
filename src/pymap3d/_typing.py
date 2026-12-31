"""Typing helpers for pymap3d.

NumPy is strictly optional at runtime.
"""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Any, Sequence, Union

# typing.Union is for Python 3.9. Python 3.10+ can use the | operator for unions.

if TYPE_CHECKING:
    # Only loaded by type checkers (mypy, pyright, etc.)
    import numpy as np
    import numpy.typing as npt

    ArrayLike = npt.ArrayLike
    NDArray = npt.NDArray

    DatetimeLike = Union[str, datetime, np.datetime64]
    # one time, or a sequence or array of times
    TimesLike = Union[DatetimeLike, Sequence[DatetimeLike], npt.NDArray[Any]]
    # scalar or N-D array, since most functions accept either
    FloatLike = Union[
        float, np.floating, np.integer, npt.NDArray[np.floating], npt.NDArray[np.integer]
    ]

    FloatArray = npt.NDArray[np.floating]
    DatetimeArray = Union[npt.NDArray[np.datetime64], np.datetime64, datetime]
else:
    ArrayLike = Any
    NDArray = Any

    DatetimeLike = Union[str, datetime]
    TimesLike = Any
    FloatLike = float

    FloatArray = float
    DatetimeArray = datetime


__all__ = [
    "ArrayLike",
    "NDArray",
    "FloatArray",
    "FloatLike",
    "DatetimeArray",
    "DatetimeLike",
    "TimesLike",
]
