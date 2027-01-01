"""
Build the HTML API documentation with pdoc

    pip install -e .[docs]
    python scripts/build_docs.py

The default output directory is "site", which Git ignores. Text, equations and figures in the "docs"
directory are added to the pages of the modules. Equations are drawn by MathJax, which the browser
downloads, so they need an internet connection.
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
from make_figures import make_figures

DEVELOPMENT = """
> **Development version.** These pages describe the `dev` branch of
> [ryanpavlick/pymap3d](https://github.com/ryanpavlick/pymap3d/tree/dev), a fork. Many of these functions
> are not in version {version}, which is what `pip install pymap3d` installs. See the
> [changes](https://github.com/ryanpavlick/pymap3d/blob/dev/CHANGELOG.md), and the
> [official documentation](https://geospace-code.github.io/pymap3d/).
""".strip()

DOCS = Path(__file__).resolve().parents[1] / "docs"

# some docstrings use the heading "Results", but numpydoc only recognizes "Returns"
RESULTS = re.compile(r"^([ \t]*)Results[ \t]*\n[ \t]*-{3,}[ \t]*$", re.MULTILINE)

# sections that are lists of names
LISTS = ("Parameters", "Returns", "Attributes")


def public_modules() -> list[str]:
    """Names of all public modules, since pymap3d.__all__ doesn't list them"""
    return ["pymap3d"] + [
        f"pymap3d.{m.name}"
        for m in pkgutil.iter_modules(pymap3d.__path__)
        if not m.name.startswith("_") and m.name != "tests"
    ]


def fix_docstring(doc: str) -> str:
    """Make numpydoc sections that pdoc recognizes"""
    lines: list[str] = []
    in_list = False
    source = RESULTS.sub(r"\1Returns\n\1-------", inspect.cleandoc(doc)).split("\n")
    for i, line in enumerate(source):
        following = source[i + 1] if i + 1 < len(source) else ""
        if following.startswith("---"):
            in_list = line.strip() in LISTS
        elif in_list and line and line[0].isalpha() and not source[i - 1]:
            # text after the list would become an item of the list
            if " : " not in line and ": " not in line and not following.startswith(" "):
                lines += ["Notes", "-----"]
                in_list = False
        lines.append(line)
    return "\n".join(lines)


def fix_headings(module) -> None:
    for obj in vars(module).values():
        if getattr(obj, "__module__", None) != module.__name__ or not obj.__doc__:
            continue
        if inspect.isfunction(obj):
            obj.__doc__ = fix_docstring(obj.__doc__)
        elif inspect.isclass(obj):
            for member in (obj, *filter(inspect.isfunction, vars(obj).values())):
                if member.__doc__:
                    member.__doc__ = fix_docstring(member.__doc__)


def add_guide(name: str, module) -> None:
    """Add docs/MODULE.md to the docstring of the module"""
    guide = DOCS / f"{name.rpartition('.')[2]}.md"
    if guide.is_file():
        text = guide.read_text(encoding="utf-8")
        text = text.replace("\\", "\\\\")  # Markdown removes one of these
        if name != "pymap3d":
            # pages of submodules are one directory down
            text = text.replace("](figures/", "](../figures/")
        module.__doc__ = f"{inspect.cleandoc(module.__doc__ or '')}\n\n{text}"


def main() -> None:
    p = argparse.ArgumentParser(description="Build the HTML API documentation")
    p.add_argument("-o", "--output", type=Path, default=Path("site"))
    p.add_argument(
        "--development", action="store_true", help="say that this is not a released version"
    )
    args = p.parse_args()
    output = args.output

    names = public_modules()
    for name in names:
        module = importlib.import_module(name)
        fix_headings(module)
        add_guide(name, module)

    version = pymap3d.__version__
    if args.development:
        pymap3d.__doc__ = f"{DEVELOPMENT.format(version=version)}\n\n{pymap3d.__doc__}"
        version = f"development version, after {version}"

    pdoc.render.configure(docformat="numpy", math=True, footer_text=f"pymap3d {version}")
    pdoc.pdoc(*names, output_directory=output)
    make_figures(output / "figures")
    print(f"Documented {len(names)} modules in {output.resolve()}")


if __name__ == "__main__":
    main()
