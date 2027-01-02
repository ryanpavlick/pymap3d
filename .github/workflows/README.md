# GitHub Actions CI workflows

Definitions for GitHub Actions (continuous integration) workflows

## Leap seconds

`leap_seconds.yml` compares the table in `src/pymap3d/earth_orientation.py` with the official list each month.
If it fails because of a new leap second, add one line to the table. GitHub runs scheduled workflows only
from the default branch, and in forks only after they are enabled.

## Notebooks

`notebooks.yml` runs the tutorial notebooks in `Examples/notebooks`. It installs the packages that they use, which no
other workflow needs. If it fails, one of those packages may have changed rather than PyMap3D.

## Publishing

To publish a new version of the `pymap3d` package to PyPI, create and publish a
release in GitHub (preferably from a Git tag) for the version; the workflow
will automatically build and publish an sdist and wheel from the tag.

Requires the repo secret `PYPI_API_TOKEN` to be set to a PyPI API token: see
[PyPI's help](https://pypi.org/help/#apitoken) for instructions on how to
generate one.
