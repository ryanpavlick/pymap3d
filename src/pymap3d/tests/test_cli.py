import json
import subprocess
import sys

import pymap3d as pm
from pytest import approx


def run(*args: str) -> str:
    return subprocess.run(
        [sys.executable, "-m", "pymap3d", *args], check=True, stdout=subprocess.PIPE, text=True
    ).stdout


def test_text():
    out = run("--precision", "3", "geodetic2ecef", "40", "--", "-105", "1600")
    assert [float(v) for v in out.split()] == approx(pm.geodetic2ecef(40, -105, 1600), abs=1e-3)


def test_json():
    assert json.loads(run("--output", "json", "geodetic2ecef", "40", "105", "1600")) == approx(
        pm.geodetic2ecef(40, 105, 1600)
    )


def test_one_value():
    assert float(run("greenwichsrt", "2459000.5")) == approx(pm.greenwichsrt(2459000.5))


def test_time():
    assert float(run("datetime2sidereal", "2024-05-01T03:20:00", "0")) == approx(
        pm.datetime2sidereal(pm.str2dt("2024-05-01T03:20:00"), 0), abs=1e-4
    )


def test_optional_without_default():
    assert float(run("apparent_elevation", "10")) == approx(pm.apparent_elevation(10))


def test_matrix():
    out = run("--precision", "2", "enu2ecef_matrix", "40", "100")
    assert out.strip() == "[-0.98, 0.11, -0.13] [-0.17, -0.63, 0.75] [0.00, 0.77, 0.64]"
    out = json.loads(run("--output", "json", "enu2ecef_matrix", "40", "100"))
    assert out[2] == approx(pm.enu2ecef_matrix(40, 100)[2])


def test_array_result():
    out = json.loads(run("--output", "json", "path_length", "40,41", "105,104"))
    assert out == approx(list(pm.path_length([40, 41], [105, 104])))


def test_negative_numbers():
    out = run("ecef2geodetic", "-1.2e6", "-4.7e6", "4.07e6")
    assert [float(v) for v in out.split()] == approx(pm.ecef2geodetic(-1.2e6, -4.7e6, 4.07e6))
