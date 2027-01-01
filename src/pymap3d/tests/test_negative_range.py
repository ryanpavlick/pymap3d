import pytest

import pymap3d as pm


@pytest.mark.parametrize("func", [pm.aer2enu, pm.aer2ned, pm.aer2nwu, pm.aer2sez])
def test_scalar(func):
    with pytest.raises(ValueError, match="Slant range"):
        func(10.0, 20.0, -1.0)
    assert func(10.0, 20.0, 0.0) == (0, 0, 0)


@pytest.mark.parametrize("func", [pm.aer2ecef, pm.aer2geodetic])
def test_observer(func):
    with pytest.raises(ValueError, match="Slant range"):
        func(10.0, 20.0, -1.0, 1.0, 2.0, 3.0)


def test_array():
    np = pytest.importorskip("numpy")

    with pytest.raises(ValueError, match="Slant range"):
        pm.aer2enu(10.0, 20.0, np.array([1.0, -1.0]))

    # missing values are not an error
    e, _, _ = pm.aer2enu(10.0, 20.0, np.array([1.0, np.nan]))
    assert np.isnan(e).tolist() == [False, True]
