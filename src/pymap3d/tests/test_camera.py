from math import cos, isnan, nan, radians, sin, sqrt, tan

import pymap3d as pm
import pytest
from pytest import approx

CAMERA = 1000.0, 1100.0, 959.5, 539.5
BARREL = -0.28, 0.09, 0.001, -0.0005, -0.01
RATIONAL = 0.5, 0.1, -0.001, 0.0005, 0.002, 0.8, 0.2, 0.01

# from cv2.projectPoints(), version 5.1.0
OPENCV: list = [
    ((0.3, -0.2, 1), BARREL, (1248.754709000, 327.475213400)),
    ((0.3, -0.2, 1), BARREL[:4], (1248.761300000, 327.470380000)),
    ((0.3, -0.2, 1), RATIONAL, (1248.747140983, 327.290096612)),
    ((-4, 2.5, 6), BARREL, (385.549067019, 934.558670938)),
    ((-4, 2.5, 6), BARREL[:4], (383.975115741, 935.640762442)),
    ((-4, 2.5, 6), RATIONAL, (389.703050739, 930.767998103)),
]


def test_axes():
    """right of the middle is x, below it is y"""
    assert pm.pixel2camera(959.5, 539.5, *CAMERA) == (0, 0, 1)
    assert pm.pixel2camera(1959.5, 539.5, *CAMERA) == approx((sqrt(0.5), 0, sqrt(0.5)))
    assert pm.pixel2camera(959.5, 1639.5, *CAMERA) == approx((0, sqrt(0.5), sqrt(0.5)))
    assert pm.camera2pixel(0, 0, 7, *CAMERA) == (959.5, 539.5)
    assert pm.camera2pixel(3, -3, 3, *CAMERA) == approx((1959.5, 539.5 - 1100))


@pytest.mark.parametrize("vector, distortion, pixel", OPENCV)
def test_opencv(vector, distortion, pixel):
    assert pm.camera2pixel(*vector, *CAMERA, distortion) == approx(pixel, abs=1e-6)


@pytest.mark.parametrize("distortion", [(), BARREL, BARREL[:4], RATIONAL, (0.2, 0.1, 0, 0)])
def test_round_trip(distortion):
    for px in range(0, 1920, 173):
        for py in range(0, 1080, 97):
            vector = pm.pixel2camera(px, py, *CAMERA, distortion)
            assert sum(v**2 for v in vector) == approx(1)
            assert vector[2] > 0
            assert pm.camera2pixel(*vector, *CAMERA, distortion) == approx((px, py), abs=1e-7)


def test_behind():
    for vector in ((0, 0, -1), (1, 0, 0), (0, 0, 0), (nan, 0, 1), (0, 0, nan)):
        assert all(isnan(v) for v in pm.camera2pixel(*vector, *CAMERA))
        assert all(isnan(v) for v in pm.camera2pixel(*vector, *CAMERA, BARREL))


def test_folding():
    """this distortion is largest at sqrt(1 / 0.9), and would bring farther points back"""
    k = (-0.3, 0, 0, 0)
    edge = sqrt(1 / 0.9)
    near = pm.camera2pixel(edge - 1e-3, 0, 1, *CAMERA, k)[0]
    assert near == approx(959.5 + 1000 * edge * 2 / 3, abs=0.01)
    assert isnan(pm.camera2pixel(edge + 1e-3, 0, 1, *CAMERA, k)[0])
    assert isnan(pm.camera2pixel(1.8, 0, 1, *CAMERA, k)[0])
    assert isnan(pm.pixel2camera(near + 1, 539.5, *CAMERA, k)[0])
    x, _, z = pm.pixel2camera(near, 539.5, *CAMERA, k)
    assert x / z == approx(edge - 1e-3, abs=1e-6)


def test_arrays():
    np = pytest.importorskip("numpy")
    px, py = np.meshgrid(np.linspace(0, 1919, 7), np.linspace(0, 1079, 5))
    px[0, 0] = nan
    for k in ((), BARREL, RATIONAL):
        out = pm.pixel2camera(px, py, *CAMERA, k)
        assert all(v.shape == (5, 7) and isnan(v[0, 0]) for v in out)
        one = pm.pixel2camera(px[2, 3], py[2, 3], *CAMERA, k)
        assert [v[2, 3] for v in out] == approx(one, abs=1e-12)
        back = pm.camera2pixel(*out, *CAMERA, k)
        np.testing.assert_allclose(back[0], px, atol=1e-7)
        np.testing.assert_allclose(back[1], py + 0 * px, atol=1e-7)
    x, _, _ = pm.pixel2camera([0, 959.5], [539.5, 539.5], *CAMERA)
    assert x[0] < 0 == x[1]


def test_errors():
    with pytest.raises(ValueError, match="coefficients"):
        pm.pixel2camera(1, 2, *CAMERA, (1, 2, 3))
    with pytest.raises(ValueError, match="NaN"):
        pm.camera2pixel(1, 2, 3, *CAMERA, (1, 2, 3, nan))
    with pytest.raises(ValueError, match="more than zero"):
        pm.pixel2camera(1, 2, 0, 1, 1, 1)


def look(px, py, yaw, pitch, roll, lat0, lon0):
    """ECEF direction of a pixel, for a camera on a gimbal"""
    x, y, z = pm.pixel2camera(px, py, *CAMERA, BARREL)
    north, east, down = pm.body2ned(z, x, y, yaw, pitch, roll)
    return pm.ned2ecefv(north, east, down, lat0, lon0)


def test_gimbal():
    """straight down, the top of the image is in the direction of yaw"""
    u, v, w = look(959.5, 100, 90, -90, 0, 45, 10)
    east, north, up = pm.ecef2enuv(u, v, w, 45, 10)
    assert east > 0.3 and abs(north) < 0.01 and up < -0.8
    # to the right is south
    u, v, w = look(1500, 539.5, 90, -90, 0, 45, 10)
    east, north, up = pm.ecef2enuv(u, v, w, 45, 10)
    assert north < -0.3 and abs(east) < 0.01


def test_target_to_pixel():
    """back from a place on the ground"""
    lat0, lon0, h0 = 45, 10, 900
    attitude = 30, -50, 3
    start = pm.geodetic2ecef(lat0, lon0, h0)
    hit = pm.ray_intersection(*start, *look(300, 800, *attitude, lat0, lon0), 200)
    lat, lon, alt = pm.ecef2geodetic(*hit[:3])
    assert alt == approx(200, abs=1e-5)
    ned = pm.geodetic2ned(lat, lon, alt, lat0, lon0, h0)
    forward, right, down = pm.ned2body(*ned, *attitude)
    assert pm.camera2pixel(right, down, forward, *CAMERA, BARREL) == approx((300, 800), abs=1e-5)


def ground_position(x0, y0, z0, u, v, w, terrain, alt=0.0):
    """the example in the documentation"""
    for _ in range(50):
        x, y, z, _ = pm.ray_intersection(x0, y0, z0, u, v, w, alt)
        lat, lon, _ = pm.ecef2geodetic(x, y, z)
        height = terrain(lat, lon)
        if abs(height - alt) < 0.01:
            return lat, lon, height
        alt = height
    return nan, nan, nan


def test_terrain():
    """a slope of 10 degrees to the north, seen at 45 degrees"""
    lat0, lon0 = 45, 10

    def terrain(lat, lon):
        return 300 + (lat - lat0) * 111132 * tan(radians(10))

    start = pm.geodetic2ecef(lat0, lon0, 1300)
    down = pm.ned2ecefv(cos(radians(45)), 0, sin(radians(45)), lat0, lon0)
    lat, lon, height = ground_position(*start, *down, terrain)
    assert height == approx(terrain(lat, lon), abs=0.02)
    north = 1000 / (1 + tan(radians(10)))
    assert (lat - lat0) * 111132 == approx(north, abs=1)
    # a cliff that faces the camera doesn't settle
    flat = pm.ned2ecefv(-cos(radians(8)), 0, sin(radians(8)), lat0, lon0)
    assert isnan(ground_position(*start, *flat, lambda a, b: 300 if a < 44.928 else 0)[0])


def test_missing_pixel():
    """A single NaN, with distortion"""

    lens = (1000, 1100, 959.5, 539.5, (-0.28, 0.09, 0.001, -0.0005))
    assert all(isnan(v) for v in pm.pixel2camera(nan, 20.0, *lens))
    assert all(isnan(v) for v in pm.pixel2camera(20.0, nan, *lens))


def test_coefficients_of_opencv():
    """It gives an array with one row or one column, or None"""

    camera = (1000, 1100, 959.5, 539.5)
    k = (-0.28, 0.09, 0.001, -0.0005, -0.01)
    assert pm.pixel2camera(10, 20, *camera, None) == pm.pixel2camera(10, 20, *camera)
    np = pytest.importorskip("numpy")
    for shape in ((1, 5), (5, 1), (5,)):
        array = np.reshape(k, shape)
        assert pm.pixel2camera(10, 20, *camera, array) == pm.pixel2camera(10, 20, *camera, k)
        assert pm.camera2pixel(1, 2, 9, *camera, array) == pm.camera2pixel(1, 2, 9, *camera, k)
