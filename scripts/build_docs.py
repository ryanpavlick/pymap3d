"""
Build the HTML API documentation with pdoc

    pip install -e .[docs]
    python scripts/build_docs.py

The default output directory is "site", which Git ignores.
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import pkgutil
import re
from pathlib import Path

import pdoc
import pdoc.render

import pymap3d

# some docstrings use the heading "Results", but numpydoc only recognizes "Returns"
RESULTS = re.compile(r"^([ \t]*)Results[ \t]*\n[ \t]*-{3,}[ \t]*$", re.MULTILINE)


def public_modules() -> list[str]:
    """Names of all public modules, since pymap3d.__all__ doesn't list them"""
    return ["pymap3d"] + [
        f"pymap3d.{m.name}"
        for m in pkgutil.iter_modules(pymap3d.__path__)
        if not m.name.startswith("_") and m.name != "tests"
    ]


def fix_headings(module) -> None:
    for obj in vars(module).values():
        if inspect.isfunction(obj) and obj.__doc__:
            obj.__doc__ = RESULTS.sub(r"\1Returns\n\1-------", obj.__doc__)


def main() -> None:
    p = argparse.ArgumentParser(description="Build the HTML API documentation")
    p.add_argument("-o", "--output", type=Path, default=Path("site"))
    output = p.parse_args().output

    names = public_modules()
    for name in names:
        fix_headings(importlib.import_module(name))

    pdoc.render.configure(docformat="numpy", footer_text=f"pymap3d {pymap3d.__version__}")
    pdoc.pdoc(*names, output_directory=output)
    print(f"Documented {len(names)} modules in {output.resolve()}")


if __name__ == "__main__":
    main()
