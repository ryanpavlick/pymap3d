"""Inputs accepted by version 3.2.0 beyond scalars and NumPy arrays"""


import pytest
from pytest import approx

import pymap3d as pm
import pymap3d.los
import pymap3d.rsphere
from pymap3d import dca, latitude, nvector, nwu, sez

FUNCS = [
    (pm.ecef2geodetic, (7e6, 1e6, 1e6)),
    (pymap3d.rsphere.euler, (0.1, 0.2, 0.3, 0.4)),
]


@pytest.mark.parametrize("deg", [True, False])
@pytest.mark.parametrize("kind", ["list", "tuple", "pandas", "xarray"])
@pytest.mark.parametrize("func,args", FUNCS)
def test_sequences(func, args, kind, deg):
    np = pytest.importorskip("numpy")
    if kind == "pandas":
        convert = pytest.importorskip("pandas").Series
    elif kind == "xarray":
        convert = pytest.importorskip("xarray").DataArray
    else:
        convert = {"list": list, "tuple": tuple}[kind]

    values = [[a, a * 1.01] for a in args]

    out = func(*map(convert, values), deg=deg)
    ref = func(*map(np.array, values), deg=deg)

    assert np.asarray(out) == approx(np.asarray(ref))


@pytest.mark.parametrize(
    "func, args",
    [
        (pm.enu2aer, 3),
        (pm.ned2aer, 3),
        (pm.ned2geodetic, 6),
        (pm.ned2ecef, 6),
        (nwu.nwu2aer, 3),
        (nwu.nwu2geodetic, 6),
        (nwu.nwu2ecef, 6),
        (nwu.nwu2ecefv, 5),
        (sez.sez2aer, 3),
        (sez.sez2geodetic, 6),
        (sez.sez2ecef, 6),
        (sez.sez2ecefv, 5),
        (dca.enu2dca, 4),
        (dca.dca2enu, 4),
        (dca.dca2ned, 4),
        (dca.ned2dca, 4),
        (dca.dca2aer, 4),
        (latitude.geoc2geod, 2),
        (nvector.nvector_distance, 6),
        (nvector.nvector_cross_track_distance, 9),
    ],
)
def test_lists(func, args):
    np = pytest.importorskip("numpy")

    values = [[0.1 * i + 0.3, 0.6 - 0.05 * i] for i in range(args)]
    expected = func(*(np.array(v) for v in values))
    np.testing.assert_array_equal(func(*values), expected)
