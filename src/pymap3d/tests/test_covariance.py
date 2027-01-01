from math import radians

import pymap3d as pm
import pytest
from pytest import approx

COV = ((4.0, 1.0, -0.5), (1.0, 9.0, 2.0), (-0.5, 2.0, 16.0))


def flat(cov):
    return [float(v) for row in cov for v in row]


def test_rotate_known_values():
    # NED is ENU with north and east exchanged, and up reversed
    enu2ned = ((0, 1, 0), (1, 0, 0), (0, 0, -1))
    assert flat(pm.rotate_covariance(COV, enu2ned)) == approx(
        [9, 1, -2, 1, 4, 0.5, -2, 0.5, 16]
    )

    # at lat, lon = 0, ENU is ECEF y, z, x
    out = pm.rotate_covariance(COV, pm.ecef2enu_matrix(0, 0))
    assert flat(out) == approx([9, 2, 1, 2, 16, -0.5, 1, -0.5, 4])


@pytest.mark.parametrize(
    "there, back",
    [
        (pm.ecef2enu_matrix(40, -70), pm.enu2ecef_matrix(40, -70)),
        (pm.ecef2ned_matrix(40, -70), pm.ned2ecef_matrix(40, -70)),
        (pm.enu2body_matrix(10, 20, 30), pm.body2enu_matrix(10, 20, 30)),
    ],
)
def test_rotate_round_trip(there, back):
    out = pm.rotate_covariance(COV, there)

    assert flat(out) != approx(flat(COV))
    assert sum(out[i][i] for i in range(3)) == approx(29)  # total variance doesn't change
    assert all(out[i][j] == out[j][i] for i in range(3) for j in range(3))
    assert flat(pm.rotate_covariance(out, back)) == approx(flat(COV))


def test_aer_known_values():
    # looking north at the horizon: azimuth error is east, elevation error is up
    out = pm.aer2enu_covariance(0, 0, 1000, 1, 2, 30)
    assert flat(out) == approx(
        [(1000 * radians(1)) ** 2, 0, 0, 0, 900, 0, 0, 0, (1000 * radians(2)) ** 2]
    )

    # looking up: azimuth doesn't matter
    out = pm.aer2enu_covariance(0, 90, 1000, 1, 2, 30)
    assert flat(out) == approx(
        [0, 0, 0, 0, (1000 * radians(2)) ** 2, 0, 0, 0, 900], abs=1e-9
    )

    args = (30, 40, 1000, 0.1, 0.2)
    out = pm.aer2enu_covariance(*(radians(v) if i != 2 else v for i, v in enumerate(args)), 5, deg=False)
    assert flat(out) == approx(flat(pm.aer2enu_covariance(*args, 5)))


def test_invalid():
    with pytest.raises(ValueError, match="covariance"):
        pm.rotate_covariance(((1, 0), (0, 1)), pm.ecef2enu_matrix(0, 0))
    with pytest.raises(ValueError, match="rotation"):
        pm.rotate_covariance(COV, ((1, 0), (0, 1)))


def test_aer_monte_carlo():
    np = pytest.importorskip("numpy")

    aer, sigma = (60.0, 35.0, 5e4), (0.1, 0.05, 40.0)
    sample = np.random.default_rng(0).normal(aer, sigma, size=(200000, 3))
    ref = np.cov(np.array(pm.aer2enu(*sample.T)))
    out = pm.aer2enu_covariance(*aer, *sigma)

    assert out == approx(ref, abs=0.01 * np.trace(ref))


def test_arrays():
    np = pytest.importorskip("numpy")

    lat, lon = np.array([10.0, 40.0]), np.array([20.0, -70.0])
    covs = np.array([COV, 2 * np.array(COV)])

    one = [pm.rotate_covariance(c, pm.ecef2enu_matrix(a, b)) for c, a, b in zip(covs, lat, lon)]
    assert pm.rotate_covariance(covs, pm.ecef2enu_matrix(lat, lon)) == approx(np.array(one))

    # one covariance with several matrices, or the reverse
    assert pm.rotate_covariance(COV, pm.ecef2enu_matrix(lat, lon))[0] == approx(one[0])
    assert pm.rotate_covariance(covs, pm.ecef2enu_matrix(10, 20))[0] == approx(one[0])
    assert pm.rotate_covariance(COV, np.array(pm.ecef2enu_matrix(10, 20))) == approx(one[0])

    grid = pm.rotate_covariance(COV, pm.ecef2enu_matrix(np.zeros((2, 5)), 0.0))
    assert grid.shape == (2, 5, 3, 3)

    out = pm.aer2enu_covariance([10, 20], 30, [1e3, 2e3], 0.1, 0.1, 5)
    assert out.shape == (2, 3, 3)
    assert out[1] == approx(pm.aer2enu_covariance(20, 30, 2e3, 0.1, 0.1, 5))
