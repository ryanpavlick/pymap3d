"""
Make the sample data of the notebooks in Examples/notebooks/data from public files of NOAA, the USGS
and the NGA

    pip install arm_pyart eccodes netcdf4 rasterio xarray
    python scripts/make_notebook_data.py

The samples are in the repository, so this is needed only to change them.
"""

from __future__ import annotations

from pathlib import Path
import tempfile
from urllib.request import Request, urlopen, urlretrieve

import numpy as np

DATA = Path(__file__).parents[1] / "Examples" / "notebooks" / "data"
RADAR = "https://unidata-nexrad-level2.s3.amazonaws.com/2011/05/20/KVNX/KVNX20110520_103628_V06.gz"
TERRAIN = (
    "https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/1/TIFF/current/n37w113/"
    "USGS_1_n37w113.tif"
)
WEATHER = "https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.20260701/12/atmos/gfs.t12z.pgrb2.1p00.f000"

GEOID = "https://cdn.proj.org/us_nga_egm96_15.tif"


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


def weather() -> None:
    """Temperature and height of the 500 hPa level of a global weather model, in steps of 0.1 K and 1 m"""
    import eccodes
    import xarray as xr

    with urlopen(WEATHER + ".idx") as response:
        index = [line.split(":") for line in response.read().decode().splitlines()]

    fields = {}
    for name, variable, level, units, long_name in (
        ("t2m", "TMP", "2 m above ground", "K", "air temperature 2 m above ground"),
        ("z500", "HGT", "500 mb", "gpm", "geopotential height of the 500 hPa level"),
    ):
        i = next(i for i, line in enumerate(index) if line[3:5] == [variable, level])
        part = Request(
            WEATHER, headers={"Range": f"bytes={index[i][1]}-{int(index[i + 1][1]) - 1}"}
        )
        with urlopen(part) as response:
            message = eccodes.codes_new_from_message(response.read())
        # from north to south, and from 0 to 359 degrees east
        values = eccodes.codes_get_values(message).reshape(181, 360)
        values = np.roll(values[::-1], 180, axis=1).astype("float32")
        fields[name] = (("lat", "lon"), values, {"units": units, "long_name": long_name})

    data = xr.Dataset(
        fields,
        coords={"lat": np.arange(-90.0, 91), "lon": np.arange(-180.0, 180)},
        attrs={"source": "NOAA GFS analysis", "time": "2026-07-01T12:00Z"},
    )
    packed = {"dtype": "int16", "zlib": True, "complevel": 9, "shuffle": True, "_FillValue": -32768}
    encoding = {"t2m": {**packed, "scale_factor": 0.1}, "z500": {**packed, "scale_factor": 1.0}}
    data.to_netcdf(DATA / "weather.nc", encoding=encoding)


def geoid() -> None:
    """Each degree of the EGM96 geoid, in steps of 3 mm, in the format that pymap3d.Geoid reads"""
    import rasterio

    with rasterio.open("/vsicurl/" + GEOID) as source:
        height = source.read(1)  # each 15 minutes, from north to south and from -180 degrees east
        assert height.shape == (721, 1440)
        assert np.allclose((source.transform * (0.5, 0.5)), (-180, 90))
    height = np.roll(height[::4, ::4], 180, axis=1)  # from 0 degrees east

    header = "P5\n# Description WGS84 EGM96, 1-degree grid\n# Offset -108\n# Scale 0.003\n360 181\n65535\n"
    values = np.rint((height + 108) / 0.003).astype(">u2")
    (DATA / "geoid.pgm").write_bytes(header.encode() + values.tobytes())


if __name__ == "__main__":
    DATA.mkdir(parents=True, exist_ok=True)
    radar()
    terrain()
    weather()
    geoid()
