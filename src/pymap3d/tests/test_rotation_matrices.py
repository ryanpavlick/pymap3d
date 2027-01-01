from datetime import datetime, timedelta
from math import nan, radians

import pymap3d as pm
import pytest
from pymap3d.frames import _matmul3, _matvec3
from pytest import approx

TIME = datetime(2024, 5, 1, 3, 20)


def flat(matrix):
    return [v for row in matrix for v in row]


@pytest.mark.parametrize("yaw", [-180, -100, 0, 35, 179])
@pytest.mark.parametrize("pitch", [-89.9999, -40, 0, 75, 89.9999])
@pytest.mark.parametrize("roll", [-180, -90, 0, 20, 140])
def test_matrix2ypr(yaw, pitch, roll):
    # angles near -180 may round to the other side
    def same(angles):
        y, p, r = angles
        assert p == approx(pitch, abs=1e-9)
        assert (y - yaw + 180) % 360 - 180 == approx(0, abs=1e-8)
        assert (r - roll + 180) % 360 - 180 == approx(0, abs=1e-8)

    same(pm.matrix2ypr(pm.ned2body_matrix(yaw, pitch, roll)))
    same(pm.matrix2ypr(pm.body2ned_matrix(yaw, pitch, roll), direction="body2ned"))


def test_matrix2ypr_radians():
    matrix = pm.ned2body_matrix(10, 20, 30)
    assert pm.matrix2ypr(matrix, deg=False) == approx([radians(a) for a in (10, 20, 30)])


@pytest.mark.parametrize("pitch, yaw", [(90, 15), (-90, 65)])
def test_matrix2ypr_vertical(pitch, yaw):
    """yaw and roll combined, as quaternion2ypr()"""
    matrix = pm.ned2body_matrix(40, pitch, 25)
    angles = pm.matrix2ypr(matrix)
    assert angles == approx((yaw, pitch, 0), abs=1e-9)
    assert angles == approx(pm.quaternion2ypr(pm.ypr2quaternion(40, pitch, 25)), abs=1e-6)
    assert flat(pm.ned2body_matrix(*angles)) == approx(flat(matrix), abs=1e-12)


def test_matrix2ypr_orbit_axes():
    state = (7e6, 1e5, 2e5, 100.0, 5000.0, 5500.0)
    to_body = _matmul3(pm.ned2body_matrix(5, -10, 20), pm.ecef2lvlh_matrix(*state))
    relative = _matmul3(to_body, pm.lvlh2ecef_matrix(*state))
    assert pm.matrix2ypr(relative) == approx((5, -10, 20))


def test_matrix2ypr_bad():
    with pytest.raises(ValueError, match="direction"):
        pm.matrix2ypr(pm.ned2body_matrix(1, 2, 3), direction="enu2body")
    with pytest.raises(ValueError, match="3x3"):
        pm.matrix2ypr(((1, 0), (0, 1)))
    for diagonal in ((1, 1, -1), (2, 2, 2), (0, 0, 1)):
        with pytest.raises(ValueError, match="rotation"):
            pm.matrix2ypr([[v if i == j else 0 for j in range(3)] for i, v in enumerate(diagonal)])


def test_matrix2ypr_arrays():
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(0)
    angles = rng.uniform(-90, 90, (3, 4, 5))
    angles[1, 0, 0] = 90
    angles[2, 0, 0] = 0
    angles[0, 2, 2] = nan
    matrix = pm.ned2body_matrix(*angles)

    out = np.array(pm.matrix2ypr(matrix))
    assert out[:, 2, 2] == approx([nan] * 3, nan_ok=True)
    out[:, 2, 2] = angles[:, 2, 2] = 0
    assert out == approx(angles, abs=1e-6)


@pytest.mark.parametrize("force", [True, False])
def test_eci_matrix(force):
    if not force:
        pytest.importorskip("astropy")
    eci = (4e6, -5e6, 3e6)

    matrix = pm.eci2ecef_matrix(TIME, force)
    assert _matvec3(matrix, eci) == approx(pm.eci2ecef(*eci, TIME, force), abs=1e-5)

    back = pm.ecef2eci_matrix(TIME, force)
    assert _matvec3(back, eci) == approx(pm.ecef2eci(*eci, TIME, force), abs=1e-5)
    assert flat(_matmul3(matrix, back)) == approx([1, 0, 0, 0, 1, 0, 0, 0, 1], abs=1e-14)


def test_eci_matrix_earth_orientation():
    eop = dict(delta_ut1=0.3, xp=0.2, yp=0.4)
    eci = (4e6, -5e6, 3e6)
    matrix = pm.eci2ecef_matrix(TIME, True, **eop)
    assert _matvec3(matrix, eci) == approx(pm.eci2ecef(*eci, TIME, True, **eop), abs=1e-6)
    assert flat(matrix) != flat(pm.eci2ecef_matrix(TIME, True))


@pytest.mark.parametrize("force", [True, False])
def test_eci_matrix_times(force):
    np = pytest.importorskip("numpy")
    if not force:
        pytest.importorskip("astropy")

    times = [TIME + timedelta(hours=i) for i in range(6)]
    out = np.array(pm.eci2ecef_matrix(times, force))
    assert out.shape == (3, 3, 6)
    for i, t in enumerate(times):
        assert out[:, :, i] == approx(np.array(pm.eci2ecef_matrix(t, force)), abs=1e-13)

    grid = np.array(times, dtype="datetime64[us]").reshape(2, 3)
    grid[1, 1] = "NaT"
    out2 = np.array(pm.eci2ecef_matrix(grid, force))
    assert out2.shape == (3, 3, 2, 3)
    assert np.isnan(out2[:, :, 1, 1]).all()
    assert np.array_equal(out2[:, :, 1, 2], out[:, :, 5])

    # for each time, a position covariance
    cov = pm.rotate_covariance(np.diag([1.0, 4.0, 9.0]), pm.eci2ecef_matrix(times, force))
    assert cov.shape == (6, 3, 3)
    assert np.trace(cov, axis1=1, axis2=2) == approx(np.full(6, 14.0))

    assert np.array(pm.eci2ecef_matrix([], force)).shape == (3, 3, 0)
