from math import radians

import pytest

import pymap3d as pm

VEHICLE = (40, -75, 10e3)


@pytest.mark.parametrize(
    "ned, ypr, az, el",
    [
        ((1, 0, 0), (0, 0, 0), 0, 0),
        ((1, 0, 0), (90, 0, 0), 270, 0),
        ((0, 1, 0), (0, 0, 0), 90, 0),
        ((0, 1, 0), (30, 0, 0), 60, 0),
        ((0, 0, 1), (30, 0, 0), None, -90),
        # nose up: the horizon ahead is below the nose
        ((1, 0, 0), (0, 10, 0), 0, -10),
        # right wing down: the horizon to the right is above the wing
        ((0, 1, 0), (0, 0, 20), 90, 20),
    ],
)
def test_direction(ned, ypr, az, el):
    target = pm.ned2ecef(*(1000 * v for v in ned), *VEHICLE)
    got = pm.ecef2bodyaer(*target, *VEHICLE, *ypr)
    if az is not None:
        assert got[0] == pytest.approx(az, abs=1e-6)
    assert got[1] == pytest.approx(el, abs=1e-6)
    assert got[2] == pytest.approx(1000)


@pytest.mark.parametrize("deg", [True, False])
def test_round_trip(deg):
    f = 1 if deg else radians(1)
    ell = pm.Ellipsoid.from_name("mars")
    where = (VEHICLE[0] * f, VEHICLE[1] * f, VEHICLE[2], 33 * f, 5 * f, -20 * f, ell)
    target = (40.1 * f, -75.2 * f, 1e3)
    look = pm.geodetic2bodyaer(*target, *where, deg=deg)
    assert pm.bodyaer2geodetic(*look, *where, deg=deg) == pytest.approx(target)

    x = pm.geodetic2ecef(*target, ell, deg=deg)
    assert pm.ecef2bodyaer(*x, *where, deg=deg) == pytest.approx(look)
    assert pm.bodyaer2ecef(*look, *where, deg=deg) == pytest.approx(x)


def test_arrays():
    np = pytest.importorskip("numpy")

    roll = np.array([-20.0, 0, 20])
    az, el, srange = pm.geodetic2bodyaer([40.1] * 3, -75.2, 1e3, *VEHICLE, 33, 5, roll)
    assert az.shape == el.shape == srange.shape == (3,)
    lat, _, _ = pm.bodyaer2geodetic(az.tolist(), el, srange, *VEHICLE, 33, 5, roll)
    np.testing.assert_allclose(lat, 40.1)


# moving observer


def _moved(lat, lon, alt, enu, t):
    position = pm.geodetic2ecef(lat, lon, alt)
    velocity = pm.enu2ecefv(*enu, lat, lon)
    return [p + v * t for p, v in zip(position, velocity)], velocity


@pytest.mark.parametrize("lat", [0, 60, -75])
@pytest.mark.parametrize("deg", [True, False])
def test_moving_observer(lat, deg):
    f = 1 if deg else radians(1)
    target = (lat + 0.5, 11, 12000, (-200, 50, -3))
    observer = (lat, 10, 9000, (120, -180, 5))

    def look(t):
        where = pm.ecef2geodetic(*_moved(*observer, t)[0], deg=deg)
        return pm.ecef2aer(*_moved(*target, t)[0], *where, deg=deg)

    position, velocity = _moved(*target, 0)
    velocity0 = _moved(*observer, 0)[1]
    where = (lat * f, 10 * f, 9000)
    state = pm.ecef2aer_state(*position, *velocity, *where, deg=deg, velocity0=velocity0)
    assert state[:3] == pytest.approx(look(0))
    want = [(b - a) / 0.1 for a, b in zip(look(-0.05), look(0.05))]
    assert state[3:] == pytest.approx(want, rel=2e-6, abs=1e-7)

    back = pm.aer2ecef_state(*state, *where, deg=deg, velocity0=velocity0)
    assert back[:3] == pytest.approx(position)
    assert back[3:] == pytest.approx(velocity, abs=1e-9)


def test_not_moving():
    position, velocity = _moved(45, 11, 12000, (-200, 50, -3), 0)
    want = pm.ecef2aer_state(*position, *velocity, 45, 10, 0)
    got = pm.ecef2aer_state(*position, *velocity, 45, 10, 0, velocity0=(0, 0, 0))
    assert got == pytest.approx(want)
