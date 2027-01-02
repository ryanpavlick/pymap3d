# Tutorial notebooks

Each notebook does a whole task, and shows how PyMap3D works together with other packages.
GitHub shows them with their results, so there is no need to install anything to read them.

| Notebook | Task | Other packages |
|---|---|---|
| [Satellite passes](01_satellite_passes.ipynb) | When can I see the space station, and where? | sgp4, Skyfield, pandas, Cartopy |
| [Flight tracks](02_flight_tracks.ipynb) | Simplify a track, find when it's in an airspace, and how near another aircraft came | pandas, Cartopy |
| [Aircraft location](03_aircraft_location.ipynb) | Locate an aircraft from the arrival times of its signal | SciPy |
| [Weather radar](04_weather_radar.ipynb) | Put radar data on a map, and make a slice through a storm | Py-ART, Cartopy |
| [Camera and terrain](05_camera_terrain.ipynb) | Find the place that a pixel of a photo shows | rasterio, SciPy, GeoPandas |
| [Local site](06_local_site.ipynb) | Connect the plan of a building site with GPS | Shapely, GeoPandas |
| [GPS and motion sensors](07_gps_inertial.ipynb) | Follow a car through a tunnel with a Kalman filter | FilterPy, SciPy, pandas |
| [Laser scan](08_laser_scan.ipynb) | Line up a scan with surveyed targets, and save it in UTM | laspy, pyproj, Open3D |

## Run them

They use functions that are newer than PyMap3D 3.2.0. In a clone of this repository:

```sh
pip install . -r Examples/notebooks/requirements.txt jupyterlab
jupyter lab Examples/notebooks
```

Maps download coastlines from [Natural Earth](https://www.naturalearthdata.com) when they are first drawn.

## Data

Most data are simulated. The others are small parts of public domain files of the United States government, which
`scripts/make_notebook_data.py` makes:

* `data/radar.nc`: [NEXRAD](https://registry.opendata.aws/noaa-nexrad/) weather radar KVNX, 20 May 2011 10:36 UTC, from NOAA
* `data/terrain.tif`: [3D Elevation Program](https://www.usgs.gov/3d-elevation-program), part of the Grand Canyon, from the
  U.S. Geological Survey
