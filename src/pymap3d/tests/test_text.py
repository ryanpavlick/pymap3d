from math import nan, radians

import pymap3d as pm
import pytest
from pytest import approx

SAME = [
    "42.5, -82.25",
    "42.5 -82.25",
    "+42.5-82.25",
    "+42.5-082.25/",
    "+4230-08215/",
    "+423000-0821500/",
    "42.5;-82.25",
    "42.5N 82.25W",
    "42.5 N, 82.25 W",
    "N 42.5 W 82.25",
    "W82.25 N42.5",
    "42.5° -82.25°",
    "42.5°, -82.25°",
    "N42° 30.0' W082° 15.0'",
    "N42°30.0′ W082°15.0′",
    "42°30′00″N 82°15′00″W",
    "42°30'00\"N, 82°15'00\"W",
    "42°30'00''N, 82°15'00''W",
    "42° 30’ 00” north 82° 15’ 00” west",
    "82:15:00 W, 42:30:00 N",
    "42:30:00 -82:15:00",
    "42:30 -82:15",
    "42 30 00 N 82 15 00 W",
    "42 30 N 82 15 W",
    "42 30 00 -82 15 00",
    "42 30, -82 15",
    "42d30m00sec N 82d15m00sec W",
    "42 deg 30 min N 82 deg 15 min W",
    "423000N0821500W",
    "423000.00N0821500.00W",
    "4230N 08215W",
    "4230.000N,08215.000W",
    "N423000 W0821500",
    "  42.5,−82.25\n",
    "42.5n 82.25w",
    "42°30′ -82°15′",
]


@pytest.mark.parametrize("text", SAME)
def test_read(text):
    assert pm.text2geodetic(text) == approx((42.5, -82.25), abs=1e-12)


def test_read_other():
    assert pm.text2geodetic("-0 30 00, 0 00 36") == approx((-0.5, 0.01))
    assert pm.text2geodetic("0:30:0S 0:30:0E") == approx((-0.5, 0.5))
    assert pm.text2geodetic("10:30 20:15") == approx((10.5, 20.25))
    assert pm.text2geodetic("10 20") == (10, 20)
    assert pm.text2geodetic("10 30 20 15") == approx((10.5, 20.25))
    assert pm.text2geodetic("10° 20° 30′") == approx((10, 20.5))
    assert pm.text2geodetic("10, 350") == (10, 350)
    assert pm.text2geodetic(".5, 7.") == (0.5, 7)
    assert pm.text2geodetic("10, 20", deg=False) == approx((radians(10), radians(20)))
    lat, lon = pm.text2geodetic(["1N 2E", "3S 4W"])
    assert list(lat) == [1, -3] and list(lon) == [2, -4]


@pytest.mark.parametrize(
    "text",
    [
        "",
        "42.5",
        "42.5N",
        "42,5 82,25",
        "42.5N 82.25",
        "42.5N 82.25N",
        "-42.5N 82.25W",
        "42.5 N S 82.25",
        "91, 0",
        "0, 361",
        "42 60 N 82 15 W",
        "42 30 61 N 82 15 00 W",
        "42.5 30 N 82 15 W",
        "42 30 00 82 15",
        "1 2 3 4 5 6 7 8",
        "42 30 00 00 N 82 W",
        "30′42°N 82°W",
        "423N 0821500W",
        "42.5N 82.25W 3",
        "42.5, 82.25, 100",
        "42.5 x 82.25",
        "42.5N 82.25W!",
        "42::30 N 82 W",
        "42: N 82 W",
        "nan, nan",
        "--42, 3",
        "3 -",
    ],
)
def test_unclear(text):
    with pytest.raises(ValueError, match="can't read"):
        pm.text2geodetic(text)


def test_write():
    assert pm.geodetic2text(42.5, -82.25) == "42°30′00.0″N 82°15′00.0″W"
    assert pm.geodetic2text(42.5, -82.25, "dm") == "42°30.000′N 82°15.000′W"
    assert pm.geodetic2text(42.5, -82.25, "d") == "42.50000°N 82.25000°W"
    assert pm.geodetic2text(-42.5, 277.75, digits=0) == "42°30′00″S 82°15′00″W"
    assert pm.geodetic2text(radians(-5), radians(7), "d", 2, deg=False) == "5.00°S 7.00°E"
    assert pm.geodetic2text([1, 2], [3, 4], "d", 0) == ["1°N 3°E", "2°N 4°E"]
    # no 60 seconds
    assert pm.geodetic2text(9.99999999, 1.0166666666) == "10°00′00.0″N 1°01′00.0″E"
    assert pm.geodetic2text(89.9999999999, -179.9999999999, "dm") == "90°00.000′N 180°00.000′W"


def test_write_arrays():
    np = pytest.importorskip("numpy")
    assert pm.geodetic2text(np.array([1.0, 2]), 3, "d", 0) == ["1°N 3°E", "2°N 3°E"]
    assert pm.geodetic2text(np.float64(1), np.array(3.0), "d", 0) == "1°N 3°E"


@pytest.mark.parametrize("form, digits, step", [("d", 8, 1e-8), ("dm", 6, 2e-8), ("dms", 4, 3e-8)])
def test_round_trip(form, digits, step):
    for i in range(200):
        lat, lon = (37.77777 * i) % 180 - 90, (91.2345678 * i) % 360 - 180
        text = pm.geodetic2text(lat, lon, form, digits)
        assert pm.text2geodetic(text) == approx((lat, lon), abs=step)


def test_bad_write():
    for lat, lon in ((91, 0), (0, 361), (nan, 0), (0, nan)):
        with pytest.raises(ValueError, match="out of range"):
            pm.geodetic2text(lat, lon)
    with pytest.raises(ValueError, match="form"):
        pm.geodetic2text(0, 0, "x")
    with pytest.raises(ValueError, match="digits"):
        pm.geodetic2text(0, 0, digits=-1)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("42.5, -1.5e-05", (42.5, -1.5e-05)),
        ("1e-05 -2E-07", (1e-05, -2e-07)),
        ("4.25e+01N 8.225e+01W", (42.5, -82.25)),
        # E is a direction here
        ("12.5E45.2N", (45.2, 12.5)),
        ("12E45N", (45, 12)),
    ],
)
def test_exponent(text, expected):
    assert pm.text2geodetic(text) == pytest.approx(expected, rel=1e-15)


@pytest.mark.parametrize("text", ["12.5E-45.2N", "1e+20, 3", "42.5e-05"])
def test_not_an_exponent(text):
    with pytest.raises(ValueError):
        pm.text2geodetic(text)
