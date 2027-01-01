from datetime import datetime

import pymap3d as pm
import pytest
from pymap3d.frames import _matmul3, _matvec3
from pytest import approx

TIME = datetime(2024, 5, 1, 3, 20)


def flat(matrix):
    return [v for row in matrix for v in row]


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
