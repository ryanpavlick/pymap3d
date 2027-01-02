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
| [Fireball](09_fireball.ipynb) | Find the path of a meteor from two cameras, and where it came from | SciPy, Astropy |
| [Satellite camera](10_satellite_camera.ipynb) | Find what a satellite sees, and turn it to a target | sgp4, SciPy, Cartopy |
| [Ship](11_ship.ipynb) | Plan a voyage around a protected area, and find a position from landmarks | Cartopy, Folium |
| [Moving ground](12_moving_ground.ipynb) | Compare GPS stations from different years and reference frames | pyproj, pandas, Cartopy |
| [Two radars](13_two_radars.ipynb) | Track an aircraft with a Kalman filter that uses angles and distances | FilterPy, pandas |
| [Rocket](14_rocket.ipynb) | Simulate a launch, and see what the rotation of the Earth does | SciPy |
| [Reflections](15_reflections.ipynb) | Find where GPS signals bounce off the sea and pass through the air | sgp4, xarray, Cartopy |
| [Global average](16_global_average.ipynb) | Average a weather map with the true area of each cell | xarray, Cartopy |
| [Search aircraft](17_search_aircraft.ipynb) | Find where a boat is as seen from a turning aircraft, and which part of the sea was scanned | SciPy, pandas |
| [Arctic buoys](18_arctic_buoys.ipynb) | Average, interpolate and find neighbors near the pole and the 180° meridian | SciPy, pandas, Cartopy |
| [Planets](19_planets.ipynb) | Use the right latitude and radius on the Earth, the Moon and Mars | pyproj, pandas, Cartopy |

## Run them

They use functions that are newer than PyMap3D 3.2.0. In a clone of this repository:

```sh
pip install . -r Examples/notebooks/requirements.txt jupyterlab
jupyter lab Examples/notebooks
```

Maps download coastlines from [Natural Earth](https://www.naturalearthdata.com) when they are first drawn. The map to zoom in to, in the ship notebook, gets its background from
[OpenStreetMap](https://www.openstreetmap.org/copyright).

## Data

Most data are simulated. The others are small parts of public domain files of the United States government, which
`scripts/make_notebook_data.py` makes:

* `data/radar.nc`: [NEXRAD](https://registry.opendata.aws/noaa-nexrad/) weather radar KVNX, 20 May 2011 10:36 UTC, from NOAA
* `data/terrain.tif`: [3D Elevation Program](https://www.usgs.gov/3d-elevation-program), part of the Grand Canyon, from the
  U.S. Geological Survey
* `data/weather.nc`: [Global Forecast System](https://registry.opendata.aws/noaa-gfs-bdp-pds/), analysis of 1 July 2026 12:00 UTC,
  from NOAA
* `data/geoid.pgm`: EGM96 geoid, one value per degree, from the National Geospatial-Intelligence Agency, by way of
  [PROJ](https://cdn.proj.org/us_nga_README.txt)
