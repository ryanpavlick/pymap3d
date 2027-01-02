"""
Build the HTML API documentation with pdoc

    pip install -e .[docs]
    python scripts/build_docs.py

The default output directory is "site", which Git ignores. Text, equations and figures in the "docs"
directory are added to the pages of the modules. The notebooks in Examples/notebooks become pages too, with
the results that are saved in them: they aren't run. A table links each function to the notebooks that use it. Equations are drawn by MathJax, which the browser
downloads, so they need an internet connection.
"""

from __future__ import annotations

import argparse
import ast
import html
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

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
NOTEBOOKS = ROOT / "Examples" / "notebooks"

# above each notebook
NOTEBOOK_HEADER = """
<style>
  body.jp-Notebook {{ max-width: 1000px; margin: 0 auto; }}
  .back {{ font: 14px system-ui, sans-serif; padding: 12px 0; }}
  .back a {{ color: #2a5db0; text-decoration: underline; }}
</style>
<nav class="back"><a href="../pymap3d.html">PyMap3D documentation</a> ·
<a href="{name}" download>Download this notebook</a>{data}</nav>
"""

FUNCTIONS = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Which tutorial uses which function?</title>
<style>
  body {{ max-width: 1000px; margin: 0 auto; padding: 0 16px 48px; font: 16px/1.5 system-ui, sans-serif; color: #222; background: #fff; }}
  a {{ color: #2a5db0; }}
  nav {{ font-size: 14px; padding: 12px 0; }}
  table {{ border-collapse: collapse; width: 100%; }}
  th, td {{ text-align: left; vertical-align: top; padding: 5px 16px 5px 0; border-bottom: 1px solid #ddd; }}
  th[colspan] {{ padding-top: 28px; }}
  code {{ font-size: 14px; }}
</style>
</head>
<body>
<nav><a href="../pymap3d.html">PyMap3D documentation</a></nav>
<h1>Which tutorial uses which function?</h1>
<p>The names link to their documentation. {used} of {total} functions and classes are in a tutorial. For the
others, such as an inverse or the same for other axes, this gives the tutorials of a similar function, with its
name in front. Functions that are mostly for use inside PyMap3D aren't listed.</p>
<table>
<thead><tr><th>Function</th><th>What it does</th><th>Tutorials</th></tr></thead>
<tbody>
{rows}
</tbody>
</table>
</body>
</html>
"""

# mostly for use inside PyMap3D, so they aren't in the table of functions
INTERNAL = {
    "earth_orientation",
    "ellipsoid.Model",
    "ellipsoid.clear_ellipsoid_caches",
    "ellipsoid.ellipsoid_cache_key",
    "ellipsoid.get_cached_geodesic",
    "ellipsoid.resolve_ellipsoid",
}

# Similar functions that are in a tutorial, for functions that aren't. similar_function() finds inverses,
# and the same for other axes.
SIMILAR = {
    "Geoid": "load_geoid",
    "azimuth2polar": "polar2azimuth",
    "body2ecef": "body2geodetic",
    "body2ecefv": "body2ned",
    "body_matrix": "ned2body",
    "bodyaer2ecef": "geodetic2bodyaer",
    "cart2sph": "cart2pol",
    "dca2ecef": "dca2geodetic",
    "dca2ned": "enu2dca",
    "ecef2body": "geodetic2bodyaer",
    "ecef2bodyaer": "geodetic2bodyaer",
    "ecef2bodyv": "ned2body",
    "ecef2dca": "geodetic2dca",
    "ecef2enu": "geodetic2enu",
    "ecef2ned": "geodetic2ned",
    "aer2dca": "enu2dca",
    "dca2aer": "enu2dca",
    "eci2aer": "ecef2aer",
    "aer2eci": "aer2ecef",
    "eci2geodetic": "ecef2geodetic",
    "enu2aer_state": "ecef2aer_state",
    "aer2enu_state": "aer2ecef_state",
    "enu2uvw": "enu2ecefv",
    "uvw2enu": "ecef2enuv",
    "geodesic_line": "track2",
    "geodetic2body": "geodetic2bodyaer",
    "geodetic2eci": "ecef2eci",
    "geoc2geod": "geocentric2geodetic",
    "geod2geoc": "geodetic2geocentric",
    "greenwichsrt": "datetime2sidereal",
    "haversine": "anglesep",
    "juliandate": "datetime2sidereal",
    "matrix2quaternion": "quaternion2matrix",
    "ned2ecef": "enu2ecef",
    "quaternion_divide": "quaternion_multiply",
    "quaternion_norm": "quaternion_normalize",
    "ecef2nvector": "geodetic2nvector",
    "nvector2ecef": "nvector2geodetic",
}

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


def functions_used(notebook) -> set[tuple[str, str]]:
    """Module and name of each PyMap3D function and class that the code of a notebook uses"""
    code = "\n".join(c.source for c in notebook.cells if c.cell_type == "code")
    nodes = list(ast.walk(ast.parse(code)))

    # what each imported name stands for
    names: dict[str, object] = {}
    for node in nodes:
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] == "pymap3d":
                    importlib.import_module(a.name)
                    names[a.asname or "pymap3d"] = (
                        importlib.import_module(a.name) if a.asname else pymap3d
                    )
        elif isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "pymap3d":
            module = importlib.import_module(str(node.module))
            for a in node.names:
                names[a.asname or a.name] = getattr(module, a.name)

    def find(node):
        if isinstance(node, ast.Name):
            return names.get(node.id)
        if isinstance(node, ast.Attribute):
            return getattr(find(node.value), node.attr, None) if find(node.value) else None
        return None

    return {
        (obj.__module__, obj.__name__)
        for obj in map(find, nodes)
        if (inspect.isfunction(obj) or inspect.isclass(obj))
        and obj.__module__.startswith("pymap3d.")
    }


def similar_function(name: str, used: set[str]) -> str | None:
    """A function in a tutorial that does nearly the same as one that isn't in any"""

    def inverse(n: str) -> str:
        stem, mark, suffix = n.partition("_")
        start, two, end = stem.partition("2")
        if end.endswith("v") and not mark:  # such as ecef2enuv
            return f"{end[:-1]}2{start}v"
        return f"{end}2{start}{mark}{suffix}" if two else n

    names = [name, inverse(name)]
    for axes in ("nwu", "sez", "ned", "enu"):
        for other in ("ned", "enu"):
            names += [n.replace(axes, other) for n in names[:2] if axes in n]
    names += [n.replace("_matrix", "") for n in names if n.endswith("_matrix")]
    found = [n for n in (SIMILAR.get(name), *names, *map(SIMILAR.get, names)) if n in used]
    return found[0] if found else None


def make_function_table(output: Path, tutorials: dict[str, tuple[str, set]]) -> None:
    """Write a page that links each function to the tutorials that use it"""
    rows = []
    total = used = 0
    in_tutorials = {n for _, uses in tutorials.values() for _, n in uses}
    for name in public_modules()[1:]:
        module = importlib.import_module(name)
        short = name.rpartition(".")[2]
        if short in INTERNAL:
            continue
        public = [
            (n, obj)
            for n, obj in vars(module).items()
            if not n.startswith("_")
            and (inspect.isfunction(obj) or inspect.isclass(obj))
            and obj.__module__ == name
            and n in getattr(module, "__all__", [n])
            and f"{short}.{n}" not in INTERNAL
        ]
        if public:
            rows.append(
                f'<tr><th colspan="3"><a href="../pymap3d/{short}.html">{name}</a></th></tr>'
            )
        for n, obj in public:
            pages = [p for p, (_, uses) in tutorials.items() if (name, n) in uses]
            total += 1
            used += bool(pages)
            similar = None if pages else similar_function(n, in_tutorials)
            if similar:
                pages = [p for p, (_, uses) in tutorials.items() if similar in {u for _, u in uses}]
            links = ", ".join(
                f'<a href="{page}">{html.escape(tutorials[page][0])}</a>' for page in pages
            )
            if similar:
                links = f"<code>{similar}</code>: {links}"
            doc = " ".join(inspect.cleandoc(obj.__doc__ or "").partition("\n\n")[0].split())
            doc = html.escape(doc).replace("``", "")
            rows.append(
                f'<tr><td><a href="../pymap3d/{short}.html#{n}"><code>{n}</code></a></td>'
                f"<td>{doc}</td><td>{links or '–'}</td></tr>"
            )
    page = FUNCTIONS.format(used=used, total=total, rows="\n".join(rows))
    (output / "functions.html").write_text(page, encoding="utf-8")


def make_tutorials(output: Path) -> int:
    """Write each notebook as a page, a copy to download, and a table of the functions they use"""
    import nbformat
    from nbconvert import HTMLExporter

    output.mkdir(parents=True, exist_ok=True)
    exporter = HTMLExporter()
    files = sorted(NOTEBOOKS.glob("*.ipynb"))
    tutorials = {}
    for file in files:
        text = file.read_text(encoding="utf-8")
        notebook = nbformat.reads(text, as_version=4)
        title = notebook.cells[0].source.partition("\n")[0].lstrip("# ")
        page, _ = exporter.from_notebook_node(notebook, {"metadata": {"name": html.escape(title)}})
        data = " (it also needs the files in Examples/notebooks/data)" if "data/" in text else ""
        header = NOTEBOOK_HEADER.format(name=file.name, data=data)
        page, count = re.subn(r"<body[^>]*>", lambda m: m[0] + header, page, count=1)
        if not count:
            raise ValueError(f"{file.name}: no body in the page")
        (output / file.with_suffix(".html").name).write_text(page, encoding="utf-8")
        (output / file.name).write_text(text, encoding="utf-8")
        tutorials[file.with_suffix(".html").name] = (title, functions_used(notebook))
    make_function_table(output, tutorials)
    return len(files)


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
    count = make_tutorials(output / "tutorials")
    print(f"Documented {len(names)} modules, and {count} notebooks, in {output.resolve()}")


if __name__ == "__main__":
    main()
