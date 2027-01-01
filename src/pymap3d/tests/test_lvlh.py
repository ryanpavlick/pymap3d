from datetime import datetime
from math import acos, degrees

import pymap3d as pm
import pytest
from pymap3d.frames import _matmul3, _matvec3
from pytest import approx

POSITION = pm.geodetic2ecef(50, 30, 700e3)


def flat(matrix):
    return [v for row in matrix for v in row]


@pytest.mark.parametrize("heading", [0, 80, 190, 300])
@pytest.mark.parametrize("climb", [0, -200, 3000])
def test_same_as_ned_turned_to_heading(heading, climb):
    velocity = pm.enu2uvw(*pm.aer2enu(heading, 0, 7000), 50, 30)
    velocity = [v + climb * n for v, n in zip(velocity, pm.enu2uvw(0, 0, 1, 50, 30))]

    expected = _matmul3(pm.ned2body_matrix(heading, 0, 0), pm.ecef2ned_matrix(50, 30))
    matrix = pm.ecef2lvlh_matrix(*POSITION, *velocity)

    assert flat(matrix) == approx(flat(expected), abs=1e-12)
    assert flat(_matmul3(matrix, pm.lvlh2ecef_matrix(*POSITION, *velocity))) == approx(
        [1, 0, 0, 0, 1, 0, 0, 0, 1], abs=1e-15
    )


def test_geocentric():
    velocity = (-3000.0, 2000.0, 5000.0)
    r = sum(v**2 for v in POSITION) ** 0.5

    forward, right, down = pm.ecef2lvlh_matrix(*POSITION, *velocity, nadir="geocentric")
    assert down == approx([-v / r for v in POSITION])
    # perpendicular to the orbit plane
    assert sum(a * b for a, b in zip(right, velocity)) == approx(0, abs=1e-9)
    assert sum(a * b for a, b in zip(forward, velocity)) > 0

    with pytest.raises(ValueError, match="nadir"):
        pm.ecef2lvlh_matrix(*POSITION, *velocity, nadir="center")


def test_inertial_velocity():
    """from ECEF with the rotation rate, or from the inertial state"""
    time = datetime(2024, 5, 1, 3)
    teme = (-3.0e6, 5.5e6, 3.2e6, -4000.0, -5000.0, 4500.0)
    ecef = pm.teme2ecef_state(*teme, time, force_non_astropy=True)

    from_teme = pm.ecef2lvlh_matrix(*teme, nadir="geocentric")[0]
    forward = pm.teme2ecef(*from_teme, time, force_non_astropy=True)

    matrix = pm.ecef2lvlh_matrix(*ecef, nadir="geocentric", rotation_rate=7.292115e-5)
    assert matrix[0] == approx(forward, abs=1e-8)

    relative = pm.ecef2lvlh_matrix(*ecef, nadir="geocentric")[0]
    assert 1 < degrees(acos(sum(a * b for a, b in zip(relative, forward)))) < 5


def test_point_camera():
    """A camera pointed down, then rolled: right wing down looks left of the track"""
    velocity = pm.enu2uvw(0, 7000, 0, 50, 30)  # northward
    to_ecef = pm.lvlh2ecef_matrix(*POSITION, *velocity)

    look = _matvec3(to_ecef, (0, 0, 1))
    lat, lon, _ = pm.ecef2geodetic(*pm.ray_intersection(*POSITION, *look)[:3])
    assert (lat, lon) == approx((50, 30))

    look = _matvec3(_matmul3(to_ecef, pm.body2ned_matrix(0, 0, 20)), (0, 0, 1))
    lat, lon, _ = pm.ecef2geodetic(*pm.ray_intersection(*POSITION, *look)[:3])
    assert lon < 29 and lat == approx(50, abs=0.1)

    # nose up looks ahead
    look = _matvec3(_matmul3(to_ecef, pm.body2ned_matrix(0, 20, 0)), (0, 0, 1))
    lat, lon, _ = pm.ecef2geodetic(*pm.ray_intersection(*POSITION, *look)[:3])
    assert lat > 51 and lon == approx(30)


def test_arrays():
    np = pytest.importorskip("numpy")

    rng = np.random.default_rng(0)
    state = np.concatenate((rng.normal(0, 5e6, (3, 2, 4)), rng.normal(0, 5e3, (3, 2, 4))))
    for nadir in ("geodetic", "geocentric"):
        out = np.array(pm.ecef2lvlh_matrix(*state, nadir=nadir))
        assert out.shape == (3, 3, 2, 4)
        assert np.linalg.det(np.moveaxis(out, (0, 1), (-2, -1))) == approx(np.ones((2, 4)))
        one = pm.ecef2lvlh_matrix(*state[:, 1, 2].tolist(), nadir=nadir)
        assert out[:, :, 1, 2] == approx(np.array(one))


def test_vnb_known():
    # east along the equator, climbing at 45 degrees
    v, n, b = pm.ecef2vnb_matrix(7e6, 0, 0, 5000, 5000, 0)
    half = 0.5**0.5
    assert v == approx((half, half, 0))
    assert n == approx((0, 0, 1))
    assert b == approx((half, -half, 0))

    # circular: B is up, and N is left
    state = (7e6, 0, 0, 0, 0, 7500)
    forward, right, down = pm.ecef2lvlh_matrix(*state)
    v, n, b = pm.ecef2vnb_matrix(*state)
    assert v == approx(forward)
    assert n == approx([-value for value in right])
    assert b == approx([-value for value in down])


def test_vnb_inertial_velocity():
    """from ECEF with the rotation rate, or from the inertial state"""
    time = datetime(2024, 5, 1, 3)
    teme = (-3.0e6, 5.5e6, 3.2e6, -4000.0, -5000.0, 4500.0)
    ecef = pm.teme2ecef_state(*teme, time, force_non_astropy=True)

    matrix = pm.ecef2vnb_matrix(*ecef, rotation_rate=7.292115e-5)
    for row, axis in zip(matrix, pm.ecef2vnb_matrix(*teme)):
        assert row == approx(pm.teme2ecef(*axis, time, force_non_astropy=True), abs=1e-8)

    back = pm.vnb2ecef_matrix(*ecef, rotation_rate=7.292115e-5)
    assert flat(_matmul3(matrix, back)) == approx([1, 0, 0, 0, 1, 0, 0, 0, 1], abs=1e-15)


def test_vnb_arrays():
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(0)
    state = np.concatenate((rng.normal(0, 5e6, (3, 2, 4)), rng.normal(0, 5e3, (3, 2, 4))))
    out = np.array(pm.ecef2vnb_matrix(*state))
    assert out.shape == (3, 3, 2, 4)
    assert np.linalg.det(np.moveaxis(out, (0, 1), (-2, -1))) == approx(np.ones((2, 4)))
    assert out[:, :, 1, 2] == approx(np.array(pm.ecef2vnb_matrix(*state[:, 1, 2].tolist())))
