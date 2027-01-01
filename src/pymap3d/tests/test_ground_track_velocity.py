from math import radians

import pymap3d as pm
import pytest
from pymap3d.karney import geodesic_inverse
from pytest import approx


@pytest.mark.parametrize("model", ["wgs84", "jupiter"])
@pytest.mark.parametrize("lat", [-80, -33, 0, 20, 65])
@pytest.mark.parametrize("alt", [0, 12e3, 700e3])
@pytest.mark.parametrize("velocity", [(200, 0, 0), (0, -7000, 0), (-3000, 5000, 40), (1, 2, -50)])
def test_same_as_distance_moved(model, lat, alt, velocity):
    """measure the geodesic between the points on the ground a little before and after"""
    ell = pm.Ellipsoid.from_name(model)
    position = pm.geodetic2ecef(lat, 170, alt, ell)
    v = pm.enu2uvw(*velocity, lat, 170)

    speed, course, climb = pm.ground_track_velocity(*position, *v, ell)

    dt = 0.1
    lat1, lon1, alt1 = pm.ecef2geodetic(*(p - dt * d for p, d in zip(position, v)), ell)
    lat2, lon2, alt2 = pm.ecef2geodetic(*(p + dt * d for p, d in zip(position, v)), ell)
    distance, _, _ = geodesic_inverse(lat1, lon1, lat2, lon2, ell)
    # on arrival at the position, since the azimuth changes along the way
    azimuth = geodesic_inverse(lat1, lon1, lat, 170, ell)[2]

    assert speed == approx(distance / (2 * dt), rel=1e-6)
    assert course == approx(azimuth % 360, abs=1e-4)
    assert climb == approx((alt2 - alt1) / (2 * dt), abs=1e-5)
    assert climb == approx(velocity[2], abs=1e-9)

    rad = pm.ground_track_velocity(*position, *v, ell, deg=False)
    assert rad == approx((speed, radians(course), climb))


def test_on_surface():
    """not scaled at zero altitude"""
    v = pm.enu2uvw(30, 40, 5, 50, 20)
    speed, course, climb = pm.ground_track_velocity(*pm.geodetic2ecef(50, 20, 0), *v)
    assert (speed, course, climb) == approx((50, 36.869897645844, 5))


def test_limits():
    x, y, z = pm.geodetic2ecef(50, 20, 1000)
    assert pm.ground_track_velocity(x, y, z, 0, 0, 0) == approx((0, 0, 0))

    # north, except for rounding
    course = pm.ground_track_velocity(7e6, 0, 0, 0, -1e-30, 7000)[1]
    assert course == 0


def test_arrays():
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(0)
    state = np.concatenate((rng.normal(0, 5e6, (3, 2, 4)), rng.normal(0, 5e3, (3, 2, 4))))
    out = np.array(pm.ground_track_velocity(*state))
    assert out.shape == (3, 2, 4)
    assert out[:, 1, 2] == approx(pm.ground_track_velocity(*state[:, 1, 2].tolist()))

    # lists, and one velocity for all
    speed, _, _ = pm.ground_track_velocity([7e6, 8e6], 0, 0, 0, 0, 7000)
    assert speed.shape == (2,) and speed[1] < speed[0]
