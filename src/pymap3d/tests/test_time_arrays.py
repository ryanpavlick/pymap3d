"""More than one time in the ECI and TEME functions, and TEME itself"""

import datetime

import pymap3d as pm
import pytest
from pytest import approx

UTC = datetime.timezone.utc
T0 = datetime.datetime(2019, 1, 4, 12, tzinfo=UTC)
XYZ = (-2981784.0, 5207055.0, 3161595.0)
VEL = (100.0, -250.0, 50.0)

# leap second, leap day, century and pre-1972 boundaries
TIMES = [
    datetime.datetime(1970, 5, 1, 1, 2, 3, 456789, tzinfo=UTC),
    datetime.datetime(1999, 12, 31, 23, 59, 59, 999999, tzinfo=UTC),
    datetime.datetime(2016, 12, 31, 23, 59, 59, tzinfo=UTC),
    datetime.datetime(2017, 1, 1, tzinfo=UTC),
    datetime.datetime(2020, 2, 29, 18, 30, tzinfo=UTC),
    T0,
]

POSITION = [pm.eci2ecef, pm.ecef2eci, pm.teme2ecef, pm.ecef2teme]
STATE = [pm.eci2ecef_state, pm.ecef2eci_state, pm.teme2ecef_state, pm.ecef2teme_state]


@pytest.fixture(params=[True, False], ids=["python", "astropy"])
def force_non_astropy(request):
    pytest.importorskip("numpy")
    if not request.param:
        pytest.importorskip("astropy")
    return request.param


@pytest.mark.parametrize("func", POSITION + STATE)
def test_same_as_one_at_a_time(func, force_non_astropy):
    np = pytest.importorskip("numpy")

    point = XYZ + (VEL if func in STATE else ())
    points = [v * np.linspace(0.9, 1.1, len(TIMES)) for v in point]
    ref = [
        func(*(float(v[i]) for v in points), t, force_non_astropy) for i, t in enumerate(TIMES)
    ]

    out = func(*points, TIMES, force_non_astropy)

    assert np.array(out).T == approx(np.array(ref), rel=1e-12, abs=1e-7)


@pytest.mark.parametrize("func", POSITION)
def test_kinds_of_times(func, force_non_astropy):
    np = pytest.importorskip("numpy")

    ref = np.array(func(*XYZ, TIMES, force_non_astropy))
    naive = [t.replace(tzinfo=None) for t in TIMES]
    tokyo = datetime.timezone(datetime.timedelta(hours=9))

    for times in (
        tuple(TIMES),
        naive,
        np.array(naive),
        np.array(naive, dtype="datetime64[us]"),
        np.array(naive, dtype="datetime64[ns]"),
        list(np.array(naive, dtype="datetime64[us]")),
        [t.isoformat() for t in naive],
        [t.astimezone(tokyo) for t in TIMES],
    ):
        assert np.array(func(*XYZ, times, force_non_astropy)) == approx(ref, abs=1e-7)


@pytest.mark.parametrize("func", POSITION)
def test_pandas_times(func, force_non_astropy):
    np = pytest.importorskip("numpy")
    pd = pytest.importorskip("pandas")

    times = pd.date_range("2020-01-01", periods=3, freq="h")
    ref = np.array(func(*XYZ, times.to_numpy(), force_non_astropy))

    for t in (times, pd.Series(times), times.tz_localize("UTC").tz_convert("Asia/Tokyo")):
        assert np.array(func(*XYZ, t, force_non_astropy)) == approx(ref, abs=1e-7)


@pytest.mark.parametrize("func", POSITION)
@pytest.mark.parametrize(
    "position, times, shape",
    [
        ((), (), ()),
        ((), (1,), (1,)),
        ((), (6,), (6,)),
        ((1,), (1,), (1,)),
        ((6,), (), (6,)),
        ((2, 3), (2, 3), (2, 3)),
        ((4, 1), (6,), (4, 6)),
        ((0,), (0,), (0,)),
    ],
)
def test_time_shapes(func, position, times, shape, force_non_astropy):
    np = pytest.importorskip("numpy")

    n = int(np.prod(times))
    t = np.resize(np.array("2020-01-01", dtype="datetime64[us]"), n).reshape(times)[()]
    xyz = [np.full(position, v)[()] for v in XYZ]

    out = func(*xyz, t, force_non_astropy)

    assert [np.shape(v) for v in out] == [shape] * 3


@pytest.mark.parametrize("func", POSITION)
def test_bad_times(func, force_non_astropy):
    np = pytest.importorskip("numpy")

    xyz = [np.full(4, v) for v in XYZ]

    with pytest.raises(ValueError):
        func(*xyz, TIMES[:3], force_non_astropy)
    with pytest.raises(TypeError):
        func(*xyz, [1.0, 2.0, 3.0, 4.0], force_non_astropy)
    with pytest.raises(TypeError):
        func(*xyz, np.arange(4.0), force_non_astropy)


@pytest.mark.parametrize("func", POSITION)
def test_missing_time_is_nan(func, force_non_astropy):
    np = pytest.importorskip("numpy")

    out = func(*XYZ, np.array(["2020-01-01", "NaT"], dtype="datetime64[us]"), force_non_astropy)

    for v in out:
        assert type(v) is np.ndarray
        assert np.isnan(v).tolist() == [False, True]


@pytest.mark.filterwarnings("error:invalid value:RuntimeWarning")
@pytest.mark.parametrize(
    "func, other", [(pm.azel2radec, (30, 40, 50, -70)), (pm.radec2azel, (30, 40, 50, -70))]
)
def test_missing_time_azel(func, other):
    np = pytest.importorskip("numpy")
    pytest.importorskip("astropy")

    times = np.array(["2020-01-01", "NaT"], dtype="datetime64[us]")
    for v, one in zip(func(*other, times), func(*other, times[0])):
        assert v[0] == approx(one)
        assert np.isnan(v[1])


def test_functions_using_eci():
    np = pytest.importorskip("numpy")

    observer = (40.0, -70.0, 100.0)
    for func, args in (
        (pm.eci2geodetic, XYZ),
        (pm.geodetic2eci, observer),
        (pm.eci2aer, (*XYZ, *observer)),
        (pm.aer2eci, (30.0, 40.0, 1e6, *observer)),
    ):
        ref = np.array([func(*args, t) for t in TIMES]).T
        assert np.array(func(*args, TIMES)) == approx(ref, rel=1e-9)


def test_several_times_need_numpy():
    try:
        import numpy  # noqa: F401
    except ImportError:
        with pytest.raises(ImportError, match="NumPy"):
            pm.teme2ecef(*XYZ, TIMES)


def test_teme_vallado():
    """
    Vallado et al., "Revisiting Spacetrack Report #3", AIAA 2006-6753, Appendix C.
    Also used by Astropy to test TEME.
    """
    teme = (5094180.16210, 6127644.65950, 6380344.53270)
    itrf = (-1033479.38300, 7901295.27540, 6380356.59580)
    time = datetime.datetime(2004, 4, 6, 7, 51, 28, 386009)
    eop = {"delta_ut1": -0.439961, "xp": -0.140682, "yp": 0.333309}

    # Julian date in one float has a resolution of 40 microseconds, 2 cm of Earth rotation
    assert pm.teme2ecef(*teme, time, True, **eop) == approx(itrf, abs=0.05)
    assert pm.ecef2teme(*itrf, time, True, **eop) == approx(teme, abs=0.05)


def test_teme_astropy():
    np = pytest.importorskip("numpy")
    pytest.importorskip("astropy")

    # UT1-UTC and polar motion on this day
    eop = {"delta_ut1": -0.0385, "xp": 0.0778, "yp": 0.2725}
    times = np.datetime64("2019-01-04T00:00") + np.arange(0, 1440, 97) * np.timedelta64(1, "m")

    for func in (pm.teme2ecef, pm.ecef2teme):
        assert np.array(func(*XYZ, times, True, **eop)) == approx(
            np.array(func(*XYZ, times)), abs=0.5
        )


def test_teme_round_trip():
    out = pm.ecef2teme(*pm.teme2ecef(*XYZ, T0, True), T0, True)

    assert out == approx(XYZ, abs=1e-6)
    assert all(isinstance(v, float) for v in out)


def test_teme_state_vallado():
    """As test_teme_vallado()"""
    teme = (5094180.16210, 6127644.65950, 6380344.53270, -4746.131487, 785.818041, 5531.931288)
    itrf = (-1033479.38300, 7901295.27540, 6380356.59580, -3225.636520, -2872.451450, 5531.924446)
    time = datetime.datetime(2004, 4, 6, 7, 51, 28, 386009)
    eop = {"delta_ut1": -0.439961, "xp": -0.140682, "yp": 0.333309}

    out = pm.teme2ecef_state(*teme, time, True, **eop)
    assert out[:3] == approx(itrf[:3], abs=0.05)
    assert out[3:] == approx(itrf[3:], abs=1e-4)

    out = pm.ecef2teme_state(*itrf, time, True, **eop)
    assert out[:3] == approx(teme[:3], abs=0.05)
    assert out[3:] == approx(teme[3:], abs=1e-4)


def test_teme_state_astropy():
    np = pytest.importorskip("numpy")
    pytest.importorskip("astropy")

    eop = {"delta_ut1": -0.0385, "xp": 0.0778, "yp": 0.2725}
    times = np.datetime64("2019-01-04T00:00") + np.arange(0, 1440, 97) * np.timedelta64(1, "m")

    for func in (pm.teme2ecef_state, pm.ecef2teme_state):
        out = np.array(func(*XYZ, *VEL, times, True, **eop))
        ref = np.array(func(*XYZ, *VEL, times))
        assert out[:3] == approx(ref[:3], abs=0.5)
        assert out[3:] == approx(ref[3:], abs=1e-3)


def test_teme_state_stationary():
    """a point fixed to the Earth moves only in TEME"""
    state = (6378137.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    teme = pm.ecef2teme_state(*state, T0, True)

    assert sum(v**2 for v in teme[3:]) ** 0.5 == approx(465.1, abs=0.1)
    assert pm.teme2ecef_state(*teme, T0, True) == approx(state, abs=1e-6)
