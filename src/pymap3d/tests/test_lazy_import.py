import subprocess
import sys

import pymap3d as pm
import pytest


def run(code: str) -> None:
    """in a new process, since other tests import everything"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_import_is_lazy():
    run(
        "import sys, pymap3d\n"
        "modules = {'pymap3d.' + m for m in pymap3d._LAZY.values()} | {'pymap3d.karney'}\n"
        "assert not modules & set(sys.modules), modules & set(sys.modules)\n"
        "assert pymap3d.horizon is sys.modules['pymap3d.los'].horizon\n"
        "assert 'horizon' in vars(pymap3d)"
    )


@pytest.mark.parametrize(
    "code",
    [
        "from pymap3d import *; track1, Geoid, geodetic2ecef",
        "from pymap3d import gcxgc, path_length",
        "import pymap3d.los; pymap3d.horizon",
        "import pymap3d; assert set(pymap3d.__all__) <= set(dir(pymap3d))",
    ],
)
def test_ways_to_import(code):
    run(code)


def test_names():
    assert len(pm.__all__) == len(set(pm.__all__))
    assert set(pm._LAZY) <= set(pm.__all__)
    for name in pm.__all__:
        assert callable(getattr(pm, name))


def test_unknown_name():
    with pytest.raises(AttributeError, match="no attribute 'nothing'"):
        pm.nothing
    with pytest.raises(ImportError):
        from pymap3d import nothing  # noqa: F401
