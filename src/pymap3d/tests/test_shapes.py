"""Output arrays have the same shape as input arrays, and scalars give scalars"""

from datetime import datetime
from itertools import product

import pytest
from pytest import approx

import pymap3d as pm

np = pytest.importorskip("numpy")

t0 = datetime(2020, 1, 1)
xyz = (7e6, 1e6, 1e6)
obs = (1.0, 2.0, 3.0)

FUNCS = {
    "ecef2geodetic": (pm.ecef2geodetic, xyz),
    "enu2geodetic": (lambda a, b, c: pm.enu2geodetic(a, b, c, *obs), (1e3, 2e3, 3e3)),
    "aer2geodetic": (lambda a, b, c: pm.aer2geodetic(a, b, c, *obs), (1.0, 2.0, 3e3)),
}


def check(func, args, shape):
    ref = func(*args)
    out = func(*(np.full(shape, a) for a in args))

    assert [np.shape(r) for r in ref] == [()] * len(ref)
    assert [np.shape(o) for o in out] == [shape] * len(ref)
    for o, r in zip(out, ref):
        assert o == approx(np.full(shape, r), rel=1e-9, abs=1e-6)


@pytest.mark.parametrize("shape", [(), (1,), (3,), (1, 3), (3, 1), (1, 1)])
@pytest.mark.parametrize("name", FUNCS)
def test_shape(name, shape):
    check(*FUNCS[name], shape)


def test_eci_shape_mismatch():
    with pytest.raises(AssertionError, match="shape mismatch"):
        pm.eci2ecef(np.ones(2), np.ones(3), np.ones(3), t0, force_non_astropy=True)


def check_mixed(func, args):
    """each combination of scalar and array arguments"""
    for shape in [(1,), (3,), (2, 3)]:
        ref = func(*(np.full(shape, a) for a in args))
        for is_array in product([True, False], repeat=len(args)):
            if not any(is_array):
                continue
            out = func(*(np.full(shape, a) if i else a for i, a in zip(is_array, args)))
            for o, r in zip(out, ref):
                assert np.broadcast_to(o, shape) == approx(r, rel=1e-9, abs=1e-6)


@pytest.mark.parametrize("name", FUNCS)
def test_mixed(name):
    check_mixed(*FUNCS[name])
