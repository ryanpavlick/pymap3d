from datetime import date, datetime, timezone

import pytest

import pymap3d as pm
from pymap3d.itrf import itrf_names, plate_names

X = (-1266623.309, -4727102.545, 4079949.327)


def test_published():
    """Values of PROJ 9.8 with its file of EPSG parameters"""
    # fmt: off
    want = {
        "ITRF2014": (-1266623.309868, -4727102.544865, 4079949.328586),
        "ITRF2000": (-1266623.312424, -4727102.559776, 4079949.290093),
        "ITRF93": (-1266623.497429, -4727102.493077, 4079949.320017),
    }
    # fmt: on
    for name, values in want.items():
        got = pm.itrf2itrf(*X, "ITRF2020", name, 2024.5)
        assert got == pytest.approx(values, abs=2e-6)


@pytest.mark.parametrize("name", itrf_names())
def test_round_trip(name):
    there = pm.itrf2itrf(*X, "ITRF2020", name, 2024.5)
    assert there == pytest.approx(X, abs=0.35)
    assert pm.itrf2itrf(*there, name, "ITRF2020", 2024.5) == pytest.approx(X, abs=1e-6)


def test_names():
    want = pm.itrf2itrf(*X, "ITRF2014", "ITRF2000", 2020)
    assert pm.itrf2itrf(*X, "itrf2014", "WGS84 (G1150)", 2020) == want
    assert pm.itrf2itrf(*X, "wgs84(g2139)", "wgs84 g1150", 2020) == want
    assert pm.itrf2itrf(*X, "ITRF2014", "ITRF2014", 2020) == pytest.approx(X)
    for bad in ("WGS84", "NAD83", "", None):
        with pytest.raises(ValueError):
            pm.itrf2itrf(*X, bad, "ITRF2014", 2020)


def test_epoch():
    want = pm.itrf2itrf(*X, "ITRF2020", "ITRF93", 2020.5)
    # 183 of 366 days
    for epoch in (
        date(2020, 7, 2),
        datetime(2020, 7, 2),
        datetime(2020, 7, 2, tzinfo=timezone.utc),
    ):
        assert pm.itrf2itrf(*X, "ITRF2020", "ITRF93", epoch) == pytest.approx(want, abs=1e-9)


def test_move():
    velocity = pm.plate_velocity(*X, "North America")
    got = pm.itrf2itrf(*X, "ITRF2020", "ITRF2020", 2010, velocity, 2020)
    assert got == pytest.approx([x + 10 * v for x, v in zip(X, velocity)], abs=1e-8)

    got = pm.itrf2itrf(*X, "ITRF2020", "ITRF2000", 2010, velocity, 2020)
    moved = [x + 10 * v for x, v in zip(X, velocity)]
    assert got == pytest.approx(pm.itrf2itrf(*moved, "ITRF2020", "ITRF2000", 2020), abs=1e-8)

    with pytest.raises(ValueError):
        pm.itrf2itrf(*X, "ITRF2020", "ITRF2000", 2010, target_epoch=2020)


@pytest.mark.parametrize(
    "plate, lat, lon, east, north",
    # approximate velocity of GNSS stations [millimeters/year]: Algonquin, Honolulu, Alice Springs, Potsdam
    [
        ("North America", 45.96, -78.07, -16, 2),
        ("pacific", 21.3, -157.9, -62, 35),
        ("Australia", -23.67, 133.89, 32, 59),
        ("Eurasia", 52.38, 13.07, 19, 15),
    ],
)
def test_plates(plate, lat, lon, east, north):
    velocity = pm.plate_velocity(*pm.geodetic2ecef(lat, lon, 0), plate)
    got = [v * 1e3 for v in pm.ecef2enuv(*velocity, lat, lon)]
    assert got[0] == pytest.approx(east, abs=2)
    assert got[1] == pytest.approx(north, abs=2)
    assert got[2] == pytest.approx(0, abs=1e-9)


def test_plate_names():
    assert len(plate_names()) == 13
    with pytest.raises(ValueError, match="North America"):
        pm.plate_velocity(*X, "Juan de Fuca")


def test_arrays():
    np = pytest.importorskip("numpy")

    x, y, z = (np.array([v, v]) for v in X)
    got = pm.itrf2itrf(x, y, z, "ITRF2020", "ITRF93", [2000.0, 2024.5])
    want = [pm.itrf2itrf(*X, "ITRF2020", "ITRF93", t) for t in (2000, 2024.5)]
    np.testing.assert_allclose(np.transpose(got), want, rtol=0, atol=1e-8)
    assert pm.plate_velocity(x, y, z, "Nubia")[0].shape == (2,)
