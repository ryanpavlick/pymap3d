from math import inf, isnan, nan, pi, radians

import pymap3d as pm
import pytest
from pytest import approx


@pytest.mark.parametrize(
    "angle, half, whole",
    [
        (0, 0, 0),
        (179, 179, 179),
        (180, -180, 180),
        (-180, -180, 180),
        (-10.1, -10.1, 349.9),
        (360, 0, 0),
        (725, 5, 5),
        (-725, -5, 355),
        (-1e-20, -1e-20, 0),
        (-180 - 1e-14, -180, 180),
    ],
)
def test_wrap(angle, half, whole):
    assert pm.wrap180(angle) == approx(half, rel=1e-12)
    assert pm.wrap360(angle) == approx(whole, rel=1e-12)
    assert -180 <= pm.wrap180(angle) < 180
    assert 0 <= pm.wrap360(angle) < 360

    assert pm.wrap180(radians(angle + 1), deg=False) == approx(radians(pm.wrap180(angle + 1)))
    assert pm.wrap360(radians(angle + 1), deg=False) == approx(radians(pm.wrap360(angle + 1)))


def test_unchanged_in_range():
    assert pm.wrap180(-10.1) == -10.1
    assert pm.wrap360(10.1) == 10.1


@pytest.mark.parametrize("func", [pm.wrap180, pm.wrap360, pm.azimuth2polar, pm.polar2azimuth])
def test_not_finite(func):
    assert isnan(func(nan))
    assert isnan(func(inf))


def test_difference():
    assert pm.angle_difference(350, 10) == 20
    assert pm.angle_difference(10, 350) == -20
    assert pm.angle_difference(0, 180) == -180
    assert pm.angle_difference(0.1, 2 * pi - 0.1, deg=False) == approx(-0.2)


@pytest.mark.parametrize("az, angle", [(0, 90), (90, 0), (180, -90), (270, -180), (45, 45)])
def test_polar(az, angle):
    assert pm.azimuth2polar(az) == angle
    assert pm.polar2azimuth(angle) == az
    assert pm.azimuth2polar(radians(az), deg=False) == approx(radians(angle))
    assert pm.polar2azimuth(radians(angle + 1), deg=False) == approx(radians((az - 1) % 360))


def test_arrays():
    np = pytest.importorskip("numpy")

    angle = np.array([[0, 180, 725.0], [-1e-20, nan, inf]])
    for func in (pm.wrap180, pm.wrap360, pm.azimuth2polar, pm.polar2azimuth):
        one = [[func(v) for v in row] for row in angle.tolist()]
        np.testing.assert_array_equal(func(angle), one)
        np.testing.assert_array_equal(func(angle.tolist()), one)
    assert pm.angle_difference([350, 10], 0).tolist() == [10, -10]
    assert pm.wrap180(np.array([190])).tolist() == [-170]
