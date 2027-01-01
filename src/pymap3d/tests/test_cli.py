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
