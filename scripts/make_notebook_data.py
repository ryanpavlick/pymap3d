"""
Make the sample data of the notebooks in Examples/notebooks/data from public files of NOAA and the USGS

    pip install arm_pyart rasterio
    python scripts/make_notebook_data.py

The samples are in the repository, so this is needed only to change them.
"""

from __future__ import annotations

from pathlib import Path
import tempfile
from urllib.request import urlretrieve

import numpy as np

DATA = Path(__file__).parents[1] / "Examples" / "notebooks" / "data"
RADAR = "https://unidata-nexrad-level2.s3.amazonaws.com/2011/05/20/KVNX/KVNX20110520_103628_V06.gz"
TERRAIN = (
    "https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/1/TIFF/current/n37w113/"
    "USGS_1_n37w113.tif"
)


def radar() -> None:
    """Reflectivity of a NEXRAD volume, each kilometer to 230 km, in steps of 1 dBZ"""
    import pyart

    with tempfile.TemporaryDirectory() as tmp:
        name = str(Path(tmp) / "volume.gz")
        urlretrieve(RADAR, name)
        volume = pyart.io.read_nexrad_archive(name, include_fields=["reflectivity"])

    # lower elevations are measured twice, and only the first time as far as needed
    angles = volume.fixed_angle["data"]
    sweeps = [i for i, a in enumerate(angles) if not any(abs(a - b) < 0.1 for b in angles[:i])]
    volume = volume.extract_sweeps(sweeps)

    meters = volume.range["data"]
    first = np.argmin(abs(meters - 2125))
    gates = np.arange(first, np.searchsorted(meters, 230e3), 4)
    volume.range["data"] = meters[gates]
    volume.range["meters_between_gates"] = 1000.0
    volume.range["meters_to_center_of_first_gate"] = float(meters[first])
    volume.ngates = len(gates)
    field = volume.fields["reflectivity"]
    field["data"] = np.ma.masked_less(field["data"][:, gates], 10)
    field["_Write_as_dtype"] = "int8"
    field["scale_factor"], field["add_offset"], field["_FillValue"] = 1.0, 30.0, -128
    pyart.io.write_cfradial(str(DATA / "radar.nc"), volume)


def terrain() -> None:
    """Part of the Grand Canyon, each arcsecond, in steps of 0.1 m"""
    import rasterio
    from rasterio.windows import from_bounds

    with rasterio.open("/vsicurl/" + TERRAIN) as source:
        window = from_bounds(-112.16, 36.03, -112.04, 36.13, source.transform)
        window = window.round_offsets().round_lengths()
        height = source.read(1, window=window)
        options = {
            "driver": "GTiff",
            "width": height.shape[1],
            "height": height.shape[0],
            "count": 1,
            "dtype": "int16",
            "crs": source.crs,
            "transform": source.window_transform(window),
            "compress": "deflate",
            "predictor": 2,
        }
    with rasterio.open(DATA / "terrain.tif", "w", **options) as out:
        out.write(np.rint(height * 10).astype("int16"), 1)
        out.scales = (0.1,)


if __name__ == "__main__":
    DATA.mkdir(parents=True, exist_ok=True)
    radar()
    terrain()
