from math import isnan, nan, radians, sqrt

import pymap3d as pm
import pytest
from pytest import approx


def test_dop_known():
    """
    One satellite overhead and three on the horizon, 120 degrees apart. By hand, the directions
    differ from their mean (0, 0, 1/4) with squares summing to 3/2, 3/2, 3/4
    """
    gdop, pdop, hdop, vdop, tdop = pm.dop([0, 0, 120, 240], [90, 0, 0, 0])

    assert hdop == approx(sqrt(4 / 3))
    assert vdop == approx(sqrt(4 / 3))
    assert pdop == approx(sqrt(8 / 3))
    assert tdop == approx(sqrt(1 / 4 + 1 / 16 * 4 / 3))
    assert gdop == approx(sqrt(3))


def test_dop_radians():
    az, el = [10, 80, 170, 260, 300], [20, 75, 35, 50, 12]
    rad = pm.dop([radians(a) for a in az], [radians(e) for e in el], radians(15), deg=False)
    assert rad == approx(pm.dop(az, el, 15))
    assert rad == approx(pm.dop(az[:4], el[:4]))


@pytest.mark.parametrize("bad", [(50, -3), (nan, 40), (50, nan), (nan, nan)])
def test_dop_unused(bad):
    az, el = [10, 80, 170, 260, 300], [20, 75, 35, 50, 12]
    assert pm.dop(az + [bad[0]], el + [bad[1]]) == approx(pm.dop(az, el))


@pytest.mark.parametrize(
    "az, el",
    [
        ([], []),
        ([0, 90, 180], [10, 50, 30]),
        ([0, 90, 180, 270], [10, 50, 30, -1]),
        ([0, 72, 144, 216, 288], [35] * 5),  # same elevation
        ([0, 0, 180, 180, 0], [10, 50, 30, 70, 90]),  # in one vertical plane
        ([33] * 6, [47] * 6),  # same direction
    ],
)
def test_dop_undetermined(az, el):
    assert all(isnan(v) for v in pm.dop(az, el))


@pytest.mark.parametrize("az, el", [(10, 20), ([1, 2, 3, 4], [1, 2, 3, 4, 5])])
def test_dop_bad_input(az, el):
    with pytest.raises(ValueError):
        pm.dop(az, el)


def test_dop_arrays():
    """compare with the 4x4 matrix inverse, for a different number of satellites at each time"""
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(0)
    az, el = rng.uniform(0, 360, (12, 200)), rng.uniform(-60, 90, (12, 200))

    out = np.array(pm.dop(az, el, 5))
    assert out.shape == (5, 200)

    for i in range(200):
        used = el[:, i] >= 5
        if used.sum() < 4:
            assert np.isnan(out[:, i]).all()
            continue
        a, e = np.radians(az[used, i]), np.radians(el[used, i])
        H = np.stack([np.cos(e) * np.sin(a), np.cos(e) * np.cos(a), np.sin(e), 1 + 0 * a], axis=1)
        q = np.diag(np.linalg.inv(H.T @ H))
        expected = np.sqrt([q.sum(), q[:3].sum(), q[:2].sum(), q[2], q[3]])
        assert out[:, i] == approx(expected, rel=1e-6)
        assert pm.dop(az[:, i], el[:, i], 5) == approx(expected, rel=1e-6)

    # one more dimension, such as receivers
    more = pm.dop(az.reshape(12, 10, 20), el.reshape(12, 10, 20), 5)
    assert more[0].shape == (10, 20)
    assert np.array_equal(more[0].ravel(), out[0], equal_nan=True)
