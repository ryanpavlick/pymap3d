"""Azimuths near due east and west, where isometric latitude differences lose precision"""

import pytest
from pytest import approx

import pymap3d.lox as lox

RNG = 1e6


# reference values computed with 40 digits by mpmath
@pytest.mark.parametrize(
    "lat1,az,lat2,lon2",
    [
        (50.0, 90.0000001, 49.9999999843087, 13.9478274430755),
        (50.0, 90.000001, 49.9999998430869, 13.9478274226471),
        (50.0, 89.999, 50.0001569130554, 13.9478501415095),
        (-60.0, 270.0000001, -59.9999999843345, -17.9211464441533),
        (-60.0, 269.99, -60.0015665498613, -17.9215698212433),
        (45.0, 91.0, 44.8429553830257, 12.6636126367634),
    ],
)
def test_near_east_west(lat1, az, lat2, lon2):
    out = lox.loxodrome_direct(lat1, 0.0, RNG, az)
    # 1e-10 degree is about 0.01 millimeter
    assert out == approx((lat2, lon2), rel=0, abs=1e-10)

    dist, az12 = lox.loxodrome_inverse(lat1, 0.0, lat2, lon2)
    assert dist == approx(RNG, rel=0, abs=1e-5)
    assert az12 == approx(az, rel=0, abs=1e-9)


def test_array():
    np = pytest.importorskip("numpy")

    az = [90.0, 90.0000001, 91.0, 30.0]
    lat2, lon2 = lox.loxodrome_direct(50.0, 0.0, RNG, np.array(az))
    dist, _ = lox.loxodrome_inverse(50.0, 0.0, lat2, lon2)

    for i, a in enumerate(az):
        assert (lat2[i], lon2[i]) == approx(lox.loxodrome_direct(50.0, 0.0, RNG, a), rel=1e-14)
    assert dist == approx(np.full(4, RNG), rel=0, abs=1e-5)


def test_coincident():
    assert lox.loxodrome_inverse(5.0, 1.0, 5.0, 1.0)[0] == 0
