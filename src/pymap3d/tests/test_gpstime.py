from datetime import datetime, timedelta, timezone
from math import nan

import pymap3d as pm
import pytest
from pytest import approx

UTC = timezone.utc

TIMES = [
    (datetime(1980, 1, 6, tzinfo=UTC), 0, 0.0),
    (datetime(1981, 6, 30, 23, 59, 59, tzinfo=UTC), 77, 259199.0),
    (datetime(1981, 7, 1, tzinfo=UTC), 77, 259201.0),
    # rollover of 10 bits
    (datetime(1999, 8, 21, 23, 59, 47, tzinfo=UTC), 1024, 0.0),
    (datetime(2019, 4, 6, 23, 59, 42, tzinfo=UTC), 2048, 0.0),
    (datetime(2016, 12, 31, 23, 59, 59, tzinfo=UTC), 1930, 16.0),
    (datetime(2017, 1, 1, tzinfo=UTC), 1930, 18.0),
    (datetime(2024, 2, 29, 12, 0, 0, 123456, tzinfo=UTC), 2303, 388818.123456),
]


@pytest.mark.parametrize("time, week, tow", TIMES)
def test_one(time, week, tow):
    found = pm.utc2gps(time)
    assert found == (week, approx(tow, abs=1e-9))
    assert isinstance(found[0], int)
    assert pm.gps2utc(week, tow) == time
    assert pm.utc2gps(time.replace(tzinfo=None)) == found
    assert pm.utc2gps(time.astimezone(timezone(timedelta(hours=-5)))) == found
    assert pm.utc2gps(time.isoformat()) == found


def test_leap_second():
    """23:59:60 is the first second of the next day"""
    out = [pm.gps2utc(1930, tow).isoformat()[:19] for tow in (16, 17, 18, 19)]
    day = "2017-01-01T00:00:0"
    assert out == ["2016-12-31T23:59:59", day + "0", day + "0", day + "1"]


def test_given():
    """a leap second that this version doesn't know"""
    time = datetime(2035, 1, 1, tzinfo=UTC)
    week, tow = pm.utc2gps(time)
    assert pm.utc2gps(time, leap_seconds=19) == (week, tow + 1)
    assert pm.gps2utc(week, tow + 1, leap_seconds=19) == time


def test_out_of_week():
    assert pm.gps2utc(2300, 604800) == pm.gps2utc(2301, 0)
    assert pm.gps2utc(2300, -1) == pm.gps2utc(2299, 604799)


def test_before():
    with pytest.raises(ValueError, match="1980"):
        pm.utc2gps(datetime(1979, 12, 31))
    with pytest.raises(ValueError, match="1980"):
        pm.gps2utc(-1, 0)
    with pytest.raises(ValueError):
        pm.gps2utc(2300, nan)


def test_arrays():
    np = pytest.importorskip("numpy")
    times, weeks, tows = zip(*TIMES)
    week, tow = pm.utc2gps(list(times))
    assert week.dtype.kind == "i"
    assert list(week) == list(weeks)
    assert tow == approx(np.array(tows), abs=1e-9)

    utc = pm.gps2utc(week.reshape(2, 4), tow.reshape(2, 4))
    assert utc.shape == (2, 4) and utc.dtype == "datetime64[us]"
    naive = [t.replace(tzinfo=None) for t in times]
    assert utc.ravel().tolist() == naive
    assert pm.gps2utc(list(weeks), list(tows)).tolist() == naive
    assert pm.utc2gps(utc)[1].shape == (2, 4)

    # one week, missing values, and a leap second that isn't known
    utc = pm.gps2utc(2300, [0, nan, 5], leap_seconds=20)
    assert np.isnat(utc).tolist() == [False, True, False]
    week, tow = pm.utc2gps(utc, leap_seconds=20)
    assert tow == approx(np.array([0, nan, 5]), nan_ok=True)
    assert week.tolist() == [2300, 0, 2300]

    with pytest.raises(ValueError, match="1980"):
        pm.utc2gps(np.array(["1979-01-01", "2000-01-01"], dtype="datetime64[s]"))
    with pytest.raises(ValueError, match="1980"):
        pm.gps2utc([-1, 5], 0)


def test_pandas():
    pd = pytest.importorskip("pandas")
    times = pd.Series(pd.to_datetime(["2017-01-01", None]))
    week, tow = pm.utc2gps(times)
    assert (week[0], tow[0]) == (1930, 18)
    assert tow[1] != tow[1]
    with pytest.raises(ValueError):
        pm.utc2gps(pd.NaT)


def test_astropy():
    time = pytest.importorskip("astropy.time")
    np = pytest.importorskip("numpy")
    times = [datetime(1980, 1, 7) + timedelta(days=61.7 * i) for i in range(280)]
    week, tow = pm.utc2gps(times)
    assert week * 604800.0 + tow == approx(time.Time(times, scale="utc").gps, abs=2e-6)
    assert (np.array(pm.gps2utc(week, tow)) == np.array(times, dtype="datetime64[us]")).all()


def test_wrong():
    with pytest.raises(ValueError, match="whole"):
        pm.gps2utc(2300.5, 0)
    with pytest.raises(TypeError, match="time"):
        pm.utc2gps(1.5e9)
    with pytest.raises(TypeError, match="one number"):
        pm.utc2gps(datetime(2020, 1, 1), leap_seconds=[18, 19])

    pytest.importorskip("numpy")
    with pytest.raises(ValueError, match="whole"):
        pm.gps2utc([2300, 2300.5], 0)
