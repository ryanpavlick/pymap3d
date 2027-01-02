"""Single precision input is converted with double precision"""

from __future__ import annotations

import pytest

import pymap3d as pm

np = pytest.importorskip("numpy")

CAMERA = (1000, 1100, 959.5, 539.5, (-0.28, 0.09, 0.001, -0.0005, -0.01))
FRAME = pm.LocalFrame(42, -82, 100, 30)
PATH = ([42, 42.5, 43.5], [-82, -81, -80])
ECEF = ([6e6, 1e6], [1e6, 6e6], [2e6, -2e6])


@pytest.mark.parametrize(
    "func, columns",
    [
        (pm.normal_gravity, ([0, 45, 90], [0, 1000, 20000])),
        (pm.altitude2geopotential, ([0, 45, 90], [100, 1000, 20000])),
        (pm.geopotential2altitude, ([0, 45, 90], [100, 1000, 20000])),
        (lambda x, y: pm.pixel2camera(x, y, *CAMERA), ([0, 700, 1919], [0, 300, 1079])),
        (lambda x, y, z: pm.camera2pixel(x, y, z, *CAMERA), ([0, 1, 2], [1, -1, 0], [5, 6, 7])),
        (FRAME.local2geodetic, ([1, 2, 3], [4, 5, 6], [7, 8, 9])),
        (FRAME.local2ecef, ([1, 2, 3], [4, 5, 6], [7, 8, 9])),
        (FRAME.geodetic2local, ([42, 43], [-82, -81], [100, 200])),
        (FRAME.ecef2local, ECEF),
        (
            lambda la, lo, h: pm.path_nearest(la, lo, *PATH, alt0=h, alts=[0, 9000, 1000]),
            ([42, 43], [-81, -80], [2000, 3000]),
        ),
        (
            lambda la, lo, h: pm.geodetic2path(la, lo, *PATH, alt=h, alts=[0, 9000, 1000]),
            ([42, 43], [-81, -80], [2000, 3000]),
        ),
        (
            lambda a, c, h: pm.path2geodetic(a, c, *PATH, up=h, alts=[0, 9000, 1000]),
            ([1000, 90000], [100, 20], [1, 2]),
        ),
        (lambda x, y, z: pm.itrf2itrf(x, y, z, "ITRF2020", "ITRF93", 2010), ECEF),
        (lambda x, y, z: pm.plate_velocity(x, y, z, "Pacific"), ECEF),
    ],
)
@pytest.mark.parametrize("dtype", ["float32", "int32"])
def test_same_as_double(func, columns, dtype):
    # all of these values are exact in single precision
    def run(dtype, index=slice(None)):
        return np.asarray(func(*(np.asarray(v, dtype=dtype)[index] for v in columns)))

    expected = run("float64")
    assert run(dtype) == pytest.approx(expected, rel=1e-12, abs=1e-8)
    assert run(dtype, 0) == pytest.approx(expected[..., 0], rel=1e-12, abs=1e-8)


@pytest.mark.parametrize("dtype", ["float32", "int32"])
def test_triangulate(dtype):
    values = [[42, 43], [-82, -81], [0, 100], [45, 200], [20, 10]]
    expected = pm.triangulate(*values)
    found = pm.triangulate(*(np.array(v, dtype=dtype) for v in values))
    assert found == pytest.approx(expected, rel=1e-12, abs=1e-8)
