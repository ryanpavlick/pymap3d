"""Directions that the pixels of a camera look in, and where a direction is in the image"""

from __future__ import annotations

from math import isfinite, nan, pi
from math import tan as _tan

from ._typing import FloatLike
from .los import _where
from .mathfun import sqrt
from .utils import doubles, sequence2array, unwrap_scalar

__all__ = ["pixel2camera", "camera2pixel"]


def pixel2camera(
    px: FloatLike,
    py: FloatLike,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    distortion=None,
) -> tuple:
    """
    Pixel to the direction that it looks in, as a unit vector in the axes of the camera

    The axes are those of OpenCV: x to the right of the image, y down, and z forward from the lens.

    Parameters
    ----------
    px : array-like float
        column of the pixel, from the left
    py : array-like float
        row of the pixel, from the top
    fx : float
        focal length divided by the width of a pixel [pixels]
    fy : float
        focal length divided by the height of a pixel [pixels]
    cx : float
        column of the optical axis, about the middle of the image [pixels]
    cy : float
        row of the optical axis [pixels]
    distortion : sequence of float, optional
        coefficients of the lens in the order of OpenCV: k1, k2, p1, p2, then k3, then k4, k5, k6.
        Give none, 4, 5 or 8 of them, or the array that OpenCV gives. Fisheye coefficients are a
        different model.

    Results
    -------
    x : array-like float
        component to the right
    y : array-like float
        component down
    z : array-like float
        component forward, always positive

    Values are NaN for pixels that the distortion can't produce.

    ``px`` and ``py`` can have decimals. They have the same origin as ``cx`` and ``cy``, which for OpenCV
    is the middle of the first pixel.

    For a camera that looks forward in a vehicle or gimbal, ``body2ned(z, x, y, yaw, pitch, roll)`` gives
    north, east and down. Note the order: the axes of a body are forward, right, down.

    References
    ----------
    * Brown, D. C. (1966). Decentering distortion of lenses. Photogrammetric Engineering 32(3), 444-462.
    * OpenCV. Camera calibration and 3D reconstruction.
      https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html
    """

    k = _coefficients(distortion)
    _check(fx, fy, cx, cy)
    px, py = doubles(px, py)
    a, b = (px - cx) / fx, (py - cy) / fy
    if any(k):
        a, b = _undistort(a, b, k)
    size = sqrt(a**2 + b**2 + 1)

    return unwrap_scalar(a / size, b / size, 1 / size)


def camera2pixel(
    x: FloatLike,
    y: FloatLike,
    z: FloatLike,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    distortion=None,
) -> tuple:
    """
    Direction or position in the axes of the camera to the pixel where it is seen

    The axes are those of OpenCV: x to the right of the image, y down, and z forward from the lens.

    Parameters
    ----------
    x : array-like float
        component to the right, of a vector from the camera of any length
    y : array-like float
        component down
    z : array-like float
        component forward
    fx : float
        focal length divided by the width of a pixel [pixels]
    fy : float
        focal length divided by the height of a pixel [pixels]
    cx : float
        column of the optical axis, about the middle of the image [pixels]
    cy : float
        row of the optical axis [pixels]
    distortion : sequence of float, optional
        coefficients of the lens, as for ``pixel2camera()``

    Results
    -------
    px : array-like float
        column of the pixel, from the left. It may be outside of the image, whose size isn't known here.
    py : array-like float
        row of the pixel, from the top

    Values are NaN for points beside or behind the camera. They are also NaN so far from the optical axis
    that the distortion would fold them back into the image, where other software may show them.

    For a camera that looks forward in a vehicle or gimbal, ``ned2body()`` gives its forward, right and
    down, which are z, x and y here.

    References
    ----------
    * Brown, D. C. (1966). Decentering distortion of lenses. Photogrammetric Engineering 32(3), 444-462.
    * OpenCV. Camera calibration and 3D reconstruction.
      https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html
    """

    k = _coefficients(distortion)
    _check(fx, fy, cx, cy)
    x, y, z = doubles(x, y, z)
    front = (z > 0) & (x == x) & (y == y)
    depth = _where(front, z, 1.0)
    a, b = _where(front, x / depth, nan), _where(front, y / depth, nan)
    if any(k):
        good = a**2 + b**2 < _limit(k) ** 2
        a, b = (_where(good, v, nan) for v in (a, b))
        a, b, _ = _distort(a, b, k)

    return unwrap_scalar(fx * a + cx, fy * b + cy)


def _check(fx: float, fy: float, cx: float, cy: float) -> None:
    if not (fx > 0 and fy > 0 and isfinite(fx + fy + cx + cy)):
        raise ValueError("fx and fy have to be more than zero, and cx and cy can't be NaN")


def _coefficients(distortion) -> tuple:
    """k1, k2, p1, p2, k3, k4, k5, k6"""

    if distortion is None:
        distortion = ()
    (values,) = sequence2array(distortion)
    # OpenCV gives an array with one row or one column
    k = tuple(float(v) for v in (values.ravel() if hasattr(values, "ravel") else values))
    if len(k) not in (0, 4, 5, 8):
        raise ValueError("distortion needs 4, 5 or 8 coefficients: k1, k2, p1, p2, k3, k4, k5, k6")
    if not all(isfinite(v) for v in k):
        raise ValueError("the coefficients of distortion can't be NaN or infinite")

    return k + (0.0,) * (8 - len(k))


def _radial(q, k: tuple) -> tuple:
    """Factor of the distance from the optical axis, and its derivative, for the squared distance q"""

    k1, k2, _, _, k3, k4, k5, k6 = k
    top, below = 1 + q * (k1 + q * (k2 + q * k3)), 1 + q * (k4 + q * (k5 + q * k6))
    top_rate, below_rate = k1 + q * (2 * k2 + q * 3 * k3), k4 + q * (2 * k5 + q * 3 * k6)
    factor = top / below

    return factor, (top_rate - factor * below_rate) / below


def _distort(a, b, k: tuple) -> tuple:
    """Distorted coordinates, and their partial derivatives: aa, ab = ba, bb"""

    p1, p2 = k[2:4]
    q = a**2 + b**2
    factor, rate = _radial(q, k)
    first = a * factor + 2 * p1 * a * b + p2 * (q + 2 * a**2)
    second = b * factor + p1 * (q + 2 * b**2) + 2 * p2 * a * b
    partial = (
        factor + 2 * a**2 * rate + 2 * p1 * b + 6 * p2 * a,
        2 * a * b * rate + 2 * p1 * a + 2 * p2 * b,
        factor + 2 * b**2 * rate + 6 * p1 * b + 2 * p2 * a,
    )

    return first, second, partial


def _limit(k: tuple) -> float:
    """
    Distance from the optical axis, up to which a larger distance is also larger in the image

    Beyond that the model has no meaning. It was fitted to points in the image only.
    """

    def grows(r: float) -> bool:
        q = r * r
        below = 1 + q * (k[5] + q * (k[6] + q * k[7]))
        if below <= 0:
            return False
        factor, rate = _radial(q, k)
        return factor + 2 * q * rate > 0

    steps = 900
    last = 0.0
    for i in range(1, steps):
        r = _tan(pi / 2 * i / steps)
        if not grows(r):
            low, high = last, r
            for _ in range(50):
                middle = (low + high) / 2
                low, high = (middle, high) if grows(middle) else (low, middle)
            return low
        last = r

    return last


def _undistort(first, second, k: tuple) -> tuple:
    """Newton's method, from the solution for radial distortion only"""

    limit = _limit(k)
    far = sqrt(first**2 + second**2)
    low, high = 0.0 * far, 0.0 * far + limit
    r = _where(far < limit, far, limit)
    for _ in range(60):
        factor, rate = _radial(r**2, k)
        error = r * factor - far
        low, high = _where(error <= 0, r, low), _where(error >= 0, r, high)
        slope = factor + 2 * r**2 * rate
        new = r - error / _where(slope > 0, slope, 1.0)
        new = _where((slope > 0) & (new >= low) & (new <= high), new, (low + high) / 2)
        move = abs(new - r)
        r = new
        if _largest(move) < 1e-9:
            break

    scale = r / _where(far > 0, far, 1.0)
    a, b = first * scale, second * scale
    for _ in range(20):
        now_a, now_b, (aa, ab, bb) = _distort(a, b, k)
        det = aa * bb - ab**2
        det = _where(det > 0, det, 1.0)
        off_a, off_b = first - now_a, second - now_b
        step_a, step_b = (bb * off_a - ab * off_b) / det, (aa * off_b - ab * off_a) / det
        a, b = a + step_a, b + step_b
        if _largest(abs(step_a) + abs(step_b)) < 1e-14:
            break

    now_a, now_b, _ = _distort(a, b, k)
    good = (abs(now_a - first) + abs(now_b - second) < 1e-9) & (a**2 + b**2 < limit**2)

    return _where(good, a, nan), _where(good, b, nan)


def _largest(value) -> float:
    """Largest value, except NaN"""

    if getattr(value, "shape", ()):
        return _where(value == value, value, 0.0).max(initial=0.0)
    return value if value == value else 0.0
