"""Edge cases: poles, very large circles, unusual planets and types of input"""


import pytest
from pytest import approx

import pymap3d as pm
import pymap3d.haversine
import pymap3d.lox
import pymap3d.vincenty

def test_spherical():
    np = pytest.importorskip("numpy")

    radius = np.array([6400000, 6500000])
    expected = pm.spherical2geodetic(np.array([10, 20]), 0, radius)
    out = pm.spherical2geodetic(np.array([10, 20], np.int32), 0, radius.astype(np.int32))
    for a, b in zip(out, expected):
        assert a == approx(b)

    assert pm.geodetic2spherical(90 - 1e-7, 0, 0)[0] == approx(90 - 1e-7, abs=1e-9)


def test_enu2aer_keeps_type():
    np = pytest.importorskip("numpy")

    e, n, u = np.array([1.0, -1e-4, 5.0]), np.array([2.0, -1e-4, -3.0]), np.array([1.0, 2.0, 0.0])
    expected = pm.enu2aer(e, n, u)
    assert expected[0][1] == 0

    masked = pm.enu2aer(np.ma.array(e, mask=[0, 0, 1]), n, u)
    assert masked[2].mask.tolist() == [False, False, True]

    pd = pytest.importorskip("pandas")
    e, n, u = pd.Series(e), pd.Series(n), pd.Series(u)
    for func, args in (
        (pm.enu2aer, (e, n, u)),
        (pm.ned2aer, (n, e, -u)),
        (pm.nwu.nwu2aer, (n, -e, u)),
        (pm.sez.sez2aer, (-n, e, u)),
    ):
        out = func(*args)
        assert all(isinstance(v, pd.Series) for v in out)
        np.testing.assert_allclose(out, expected)
    assert isinstance(pm.geodetic2aer(e, n, u, 0, 0, 0)[0], pd.Series)
    assert isinstance(pm.geodetic2conformal(e), pd.Series)


@pytest.mark.parametrize(
    "lat1, lat2, dlon, dist", [(89.9992, 89.99995, 40, 86.385), (89.9995, 89.99995, 40, 52.522)]
)
def test_loxodrome_near_pole(lat1, lat2, dlon, dist):
    """reference: numerical integration of isometric latitude"""

    out, az = pm.lox.loxodrome_inverse(lat1, 0, lat2, dlon)
    assert out == approx(dist, abs=1e-3)
    assert pm.lox.loxodrome_direct(lat1, 0, out, az) == approx((lat2, dlon), abs=1e-5)


def test_nvector_precision():
    assert pm.nvector2geodetic(*pm.geodetic2nvector(89.9999999, 10)) == approx(
        (89.9999999, 10), abs=1e-12
    )

    for lat in range(-80, 81, 7):
        a, b = pm.geodetic2nvector(lat, 11), pm.geodetic2nvector(lat / 3 + 1, 77)
        pole = pm.nvector._norm3(*pm.nvector._cross3(*a, *b))
        quarter = pm.nvector_cross_track_distance(*a, *b, *pole, radius=1)
        assert quarter == approx(1.5707963267948966)
