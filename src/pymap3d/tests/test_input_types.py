"""Inputs accepted by version 3.2.0 beyond scalars and NumPy arrays"""

from datetime import datetime
from math import radians
import warnings

import pytest
from pytest import approx

import pymap3d as pm
import pymap3d.los
import pymap3d.rsphere
import pymap3d.vincenty as vincenty
from pymap3d import dca, latitude, nvector, nwu, sez
from pymap3d.timeconv import str2dt

t0 = datetime(2020, 1, 5, 10)
iso = "2020-01-05T10:00:00"

FUNCS = [
    (pm.ecef2geodetic, (7e6, 1e6, 1e6)),
    (vincenty.vdist, (0.1, 0.2, 0.3, 0.4)),
    (vincenty.vreckon, (0.1, 0.2, 3e3, 0.4)),
    (pymap3d.los.lookAtSpheroid, (0.1, 0.2, 3e5, 0.4, 0.5)),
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


def test_vdist_vreckon_old_keywords():
    with pytest.warns(DeprecationWarning, match="'Lat1' was renamed to 'lat1'"):
        out = vincenty.vdist(Lat1=1.0, Lon1=2.0, Lat2=3.0, Lon2=4.0)
    assert out == vincenty.vdist(1.0, 2.0, 3.0, 4.0)

    with pytest.warns(DeprecationWarning, match="'Rng' was renamed to 'rng'"):
        out = vincenty.vreckon(1.0, 2.0, Rng=3e3, Azim=radians(4), deg=True)
    assert out == vincenty.vreckon(1.0, 2.0, 3e3, radians(4))

    with pytest.raises(TypeError, match="both 'Lat1' and 'lat1'"):
        vincenty.vdist(lat1=1.0, Lat1=1.0, lon1=2.0, lat2=3.0, lon2=4.0)


def test_new_keywords_do_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        vincenty.vdist(lat1=1.0, lon1=2.0, lat2=3.0, lon2=4.0)


@pytest.mark.parametrize("text", ["January 5, 2020 10:00", "1/5/2020 10:00", "5 Jan 2020 10:00"])
def test_str2dt_free_form(text):
    pytest.importorskip("dateutil")
    assert str2dt(text) == t0


def test_str2dt_invalid():
    with pytest.raises(ValueError):
        str2dt("not a date")


@pytest.mark.parametrize("times", [[iso, iso], (iso, iso), [t0, t0], [iso, t0]])
def test_str2dt_sequence(times):
    assert str2dt(times) == [t0, t0]


def test_str2dt_empty():
    assert str2dt([]) == []


@pytest.mark.parametrize("dtype", [None, object])
def test_str2dt_string_array(dtype):
    np = pytest.importorskip("numpy")
    assert str2dt(np.array([iso, iso], dtype=dtype)) == [t0, t0]


def test_str2dt_pandas():
    pd = pytest.importorskip("pandas")
    times = pd.to_datetime([iso, iso])

    for obj in (times, pd.Series(times)):
        assert list(str2dt(obj)) == [t0, t0]
    assert str2dt(pd.Series([iso, iso])) == [t0, t0]


def test_str2dt_xarray():
    xr = pytest.importorskip("xarray")
    np = pytest.importorskip("numpy")
    times = xr.DataArray(np.array([iso, iso], dtype="datetime64[ns]"))

    assert list(str2dt(times)) == [t0, t0]
    assert str2dt(times[0]) == t0
    assert isinstance(str2dt(times[0]), datetime)


@pytest.mark.parametrize(
    "func, args",
    [
        (pm.enu2aer, 3),
        (pm.ned2aer, 3),
        (pm.ned2geodetic, 6),
        (pm.ned2ecef, 6),
        (pm.ned2ecefv, 5),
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
