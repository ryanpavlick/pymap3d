"""Output arrays have the same shape as input arrays, and scalars give scalars"""

from datetime import datetime

import pytest
from pytest import approx

import pymap3d as pm
import pymap3d.los
import pymap3d.lox
import pymap3d.vincenty

np = pytest.importorskip("numpy")

t0 = datetime(2020, 1, 1)
xyz = (7e6, 1e6, 1e6)
obs = (1.0, 2.0, 3.0)

FUNCS = {
    "ecef2geodetic": (pm.ecef2geodetic, xyz),
    "enu2geodetic": (lambda a, b, c: pm.enu2geodetic(a, b, c, *obs), (1e3, 2e3, 3e3)),
    "aer2geodetic": (lambda a, b, c: pm.aer2geodetic(a, b, c, *obs), (1.0, 2.0, 3e3)),
    "lookAtSpheroid": (pymap3d.los.lookAtSpheroid, (1.0, 2.0, 3e5, 4.0, 5.0)),
    "vdist": (pymap3d.vincenty.vdist, (1.0, 2.0, 3.0, 4.0)),
    "vreckon": (pymap3d.vincenty.vreckon, (1.0, 2.0, 3e3, 4.0)),
    "loxodrome_inverse": (pymap3d.lox.loxodrome_inverse, (1.0, 2.0, 3.0, 4.0)),
    "loxodrome_inverse_east": (pymap3d.lox.loxodrome_inverse, (1.0, 2.0, 1.0, 4.0)),
    "loxodrome_direct": (pymap3d.lox.loxodrome_direct, (1.0, 2.0, 3e3, 4.0)),
    "loxodrome_direct_east": (pymap3d.lox.loxodrome_direct, (1.0, 2.0, 3e3, 90.0)),
    "geodetic2isometric": (lambda a: (pm.geodetic2isometric(a),), (45.0,)),
    "eci2geodetic": (lambda a, b, c: pm.eci2geodetic(a, b, c, t0), xyz),
    "geodetic2eci": (lambda a, b, c: pm.geodetic2eci(a, b, c, t0), obs),
    "eci2aer": (lambda a, b, c: pm.eci2aer(a, b, c, *obs, t0), xyz),
    "aer2eci": (lambda a, b, c: pm.aer2eci(a, b, c, *obs, t0), (1.0, 2.0, 3e5)),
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


@pytest.mark.parametrize("force_non_astropy", [True, False])
@pytest.mark.parametrize("shape", [(), (1,), (3,), (1, 3), (3, 1), (1, 1)])
@pytest.mark.parametrize("func", [pm.eci2ecef, pm.ecef2eci, pm.eci2ecef_state, pm.ecef2eci_state])
def test_shape_eci(func, shape, force_non_astropy):
    if not force_non_astropy:
        pytest.importorskip("astropy")

    args = (*xyz, *obs) if func in (pm.eci2ecef_state, pm.ecef2eci_state) else xyz
    check(lambda *a: func(*a, t0, force_non_astropy=force_non_astropy), args, shape)


def test_eci_shape_mismatch():
    with pytest.raises(AssertionError, match="shape mismatch"):
        pm.eci2ecef(np.ones(2), np.ones(3), np.ones(3), t0, force_non_astropy=True)
