"""More than one observer or time in azel2radec() and radec2azel()"""

from datetime import datetime, timedelta

import pymap3d as pm
import pytest
from pytest import approx

T0 = datetime(2024, 3, 1, 5)
LAT = [-70.0, 0.0, 45.0]
LON = [-170.0, 10.0, 100.0]
TIMES = [T0, T0 + timedelta(hours=7), T0 + timedelta(days=100)]


@pytest.fixture(params=[True, False], ids=["python", "astropy"])
def force_non_astropy(request):
    pytest.importorskip("numpy")
    if not request.param:
        pytest.importorskip("astropy")
    return request.param


@pytest.mark.parametrize("func", [pm.azel2radec, pm.radec2azel])
def test_one_to_one(func, force_non_astropy):
    np = pytest.importorskip("numpy")

    a, b = [20.0, 120.0, 300.0], [10.0, 40.0, 60.0]
    for lat, lon, time in (
        (LAT, LON, T0),
        (np.array(LAT), np.array(LON), np.array(TIMES)),
        (40.0, -70.0, TIMES),
        (LAT, 10.0, T0),
    ):
        ref = [
            func(
                a[i],
                b[i],
                lat[i] if hasattr(lat, "__len__") else lat,
                lon[i] if hasattr(lon, "__len__") else lon,
                time[i] if hasattr(time, "__len__") else time,
                force_non_astropy,
            )
            for i in range(3)
        ]
        out = np.array(func(a, b, lat, lon, time, force_non_astropy))
        assert out == approx(np.array(ref).T, abs=1e-9)


@pytest.mark.parametrize("func", [pm.azel2radec, pm.radec2azel])
def test_one_direction_many_observers(func, force_non_astropy):
    np = pytest.importorskip("numpy")

    ref = [func(30.0, 40.0, lat, lon, T0, force_non_astropy) for lat, lon in zip(LAT, LON)]
    out = np.array(func(30.0, 40.0, LAT, LON, T0, force_non_astropy))
    assert out == approx(np.array(ref).T, abs=1e-9)

    # each direction from each observer
    az = np.array([[10.0], [20.0]])
    assert func(az, 40.0, LAT, LON, T0, force_non_astropy)[0].shape == (2, 3)


@pytest.mark.parametrize("func", [pm.azel2radec, pm.radec2azel])
def test_invalid_latitude(func):
    pytest.importorskip("numpy")

    with pytest.raises(ValueError, match="lat"):
        func(30.0, 40.0, [0.0, 95.0], 0.0, T0, True)
