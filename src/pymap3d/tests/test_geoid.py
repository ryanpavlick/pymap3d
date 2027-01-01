from math import isnan, nan, radians
import pickle
import struct

import pymap3d as pm
import pytest
from pytest import approx

# 45 degree spacing of latitude, 90 degrees of longitude from zero. The poles have one value each
GRID = (
    (1000, 1000, 1000, 1000),
    (2000, 3000, 4000, 5000),
    (0, 10000, 20000, 65535),
    (100, 200, 300, 400),
    (7000, 7000, 7000, 7000),
)
HEADER = (
    "P5\n# Geoid file in PGM format\n# Description made up\n# Offset -108\n# Scale 0.003\n"
    "# Origin 90N 0E\n4 5\n65535\n"
)


def write(path, header=HEADER, grid=GRID):
    values = [v for row in grid for v in row]
    path.write_bytes(header.encode() + struct.pack(f">{len(values)}H", *values))
    return path


@pytest.fixture
def geoid(tmp_path):
    return pm.Geoid(write(tmp_path / "test.pgm"))


@pytest.mark.parametrize(
    "lat, lon, value",
    [
        (90, 0, 1000),
        (90, 123, 1000),
        (-90, -77, 7000),
        (45, 0, 2000),
        (45, 90, 3000),
        (45, 180, 4000),
        (45, -180, 4000),
        (45, 270, 5000),
        (45, -90, 5000),
        (45, 360, 2000),
        (45, -1e-20, 2000),
        (0, -90, 65535),
        (45, 45, 2500),
        (45, -45, 3500),  # between the last column and the first
        (22.5, 90, 6500),
        (22.5, 45, (2000 + 3000 + 0 + 10000) / 4),
        (-67.5, 180, 3650),
    ],
)
def test_height(geoid, lat, lon, value):
    height = geoid.height(lat, lon)
    assert height == approx(-108 + 0.003 * value)
    assert geoid.height(radians(lat), radians(lon), deg=False) == approx(height)


def test_nan(geoid):
    assert isnan(geoid.height(nan, 0))
    assert isnan(geoid.height(0, nan))


@pytest.mark.parametrize("lat", [90.1, -100])
def test_bad_latitude(geoid, lat):
    with pytest.raises(ValueError, match="latitude"):
        geoid.height(lat, 0)


def test_attributes(geoid):
    assert geoid.description == "made up"
    assert "test.pgm" in repr(geoid)

    again = pickle.loads(pickle.dumps(geoid))
    assert again.height(10, 20) == geoid.height(10, 20)


def test_arrays(geoid):
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(0)
    lat, lon = rng.uniform(-90, 90, (20, 5)), rng.uniform(-400, 400, (20, 5))
    lat[3, 2] = nan

    height = geoid.height(lat, lon)
    assert height.shape == (20, 5)
    # the code that is used without NumPy
    expected = [geoid._height_scalar(a, b) for a, b in zip(lat.flat, lon.flat)]
    assert height.ravel() == approx(expected, nan_ok=True)

    assert geoid.height([45, 90], 90) == approx([-99, -105])
    with pytest.raises(ValueError, match="latitude"):
        geoid.height([0, 91], 0)


@pytest.mark.parametrize(
    "header",
    [
        "",
        "P6" + HEADER[2:],
        "P5\n",
        HEADER.replace("# Scale 0.003\n", ""),
        HEADER.replace("# Offset -108", "# Offset x"),
        HEADER.replace("65535", "255"),
        HEADER.replace("4 5", "5 4"),
        HEADER.replace("4 5", "4 7"),
        HEADER.replace("4 5", "4 five"),
    ],
)
def test_bad_file(tmp_path, header):
    with pytest.raises(ValueError, match="bad.pgm"):
        pm.Geoid(write(tmp_path / "bad.pgm", header))


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        pm.Geoid(tmp_path / "missing.pgm")
