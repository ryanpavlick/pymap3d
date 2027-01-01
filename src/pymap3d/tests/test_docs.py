"""Every public function describes its parameters and results"""

from __future__ import annotations

import importlib
import inspect
import pkgutil
import re

import pytest

import pymap3d

# helpers that are not meant for users
INTERNAL = {"earth_orientation", "ellipsoid", "frames", "mathfun", "tests", "utils"}


def public_functions():
    for info in pkgutil.iter_modules(pymap3d.__path__):
        if info.name.startswith("_") or info.name in INTERNAL:
            continue
        module = importlib.import_module(f"pymap3d.{info.name}")
        defined = [
            name
            for name, func in vars(module).items()
            if name[0] != "_" and getattr(func, "__module__", None) == module.__name__
        ]
        for name in getattr(module, "__all__", defined):
            func = getattr(module, name)
            # *_astropy and *_numpy are variants of functions that are documented
            if inspect.isfunction(func) and not name.endswith(("_astropy", "_numpy")):
                yield pytest.param(func, id=f"{info.name}.{name}")


def documented_parameters(doc: str) -> set[str]:
    section = re.search(r"^Parameters\n-+\n(.*?)(?=^\w+\n-{3,}$|\Z)", doc, re.MULTILINE | re.DOTALL)
    names: set[str] = set()
    if section:
        for line in re.findall(r"^(\w[\w, ]*?) *:", section[1], re.MULTILINE):
            names.update(re.split(r", *", line))
    return names


@pytest.mark.parametrize("func", public_functions())
def test_documented(func):
    doc = inspect.getdoc(func)
    assert doc, "no docstring"
    assert not re.match(r"\w+\n-{3,}", doc), "no summary"
    parameters = set(inspect.signature(func).parameters)
    assert documented_parameters(doc) == parameters
    assert re.search(r"^(Results|Returns)\n-{3,}\n+\w+[\w, ]* *:", doc, re.MULTILINE), "no results"
