## Tutorials

Each does a whole task, together with other packages.

| Tutorial | Other packages |
|---|---|
| [When can I see the space station?](tutorials/01_satellite_passes.html) | sgp4, Skyfield, pandas, Cartopy |
| [Flight tracks, airspaces and closest approach](tutorials/02_flight_tracks.html) | pandas, Cartopy |
| [Locate an aircraft from arrival times of its signal](tutorials/03_aircraft_location.html) | SciPy |
| [Put weather radar data on a map](tutorials/04_weather_radar.html) | Py-ART, Cartopy |
| [Where on the ground is this pixel?](tutorials/05_camera_terrain.html) | rasterio, SciPy, GeoPandas |
| [A building site in local coordinates](tutorials/06_local_site.html) | Shapely, GeoPandas |
| [Combine GPS with motion sensors](tutorials/07_gps_inertial.html) | FilterPy, SciPy, pandas |
| [Line up a laser scan with the real world](tutorials/08_laser_scan.html) | laspy, pyproj, Open3D |
| [Track down a fireball](tutorials/09_fireball.html) | SciPy, Astropy |
| [Point a satellite's camera](tutorials/10_satellite_camera.html) | sgp4, SciPy, Cartopy |
| [Navigate a ship across the Atlantic](tutorials/11_ship.html) | Cartopy, Folium |
| [Ground that moves](tutorials/12_moving_ground.html) | pyproj, pandas, Cartopy |
| [Track an aircraft with two radars](tutorials/13_two_radars.html) | FilterPy, pandas |
| [Launch a rocket](tutorials/14_rocket.html) | SciPy |
| [GPS signals that bounce off the sea](tutorials/15_reflections.html) | sgp4, xarray, Cartopy |
| [Average a global weather map](tutorials/16_global_average.html) | xarray, Cartopy |
| [What a search aircraft sees](tutorials/17_search_aircraft.html) | SciPy, pandas |
| [Buoys around the North Pole](tutorials/18_arctic_buoys.html) | SciPy, pandas, Cartopy |
| [The shape of the Earth, the Moon and Mars](tutorials/19_planets.html) | pyproj, pandas, Cartopy |

To find an example of a function, see [which tutorial uses which function](tutorials/functions.html).

## Where to find things

| Module | What it is for |
|---|---|
| `pymap3d.aer` `pymap3d.enu` `pymap3d.ned` `pymap3d.nwu` `pymap3d.sez` `pymap3d.dca` | directions and positions as seen by an observer |
| `pymap3d.localframe` | positions on a local map with one origin |
| `pymap3d.rates` | rates of azimuth, elevation and range, from velocity |
| `pymap3d.ecef` `pymap3d.spherical` `pymap3d.nvector` | positions relative to the Earth |
| `pymap3d.eci` `pymap3d.azelradec` `pymap3d.sidereal` | positions and directions relative to the stars |
| `pymap3d.body` `pymap3d.quaternion` `pymap3d.lvlh` | axes of vehicles and orbits |
| `pymap3d.karney` `pymap3d.vincenty` `pymap3d.lox` | distance and azimuth between points |
| `pymap3d.tracks` `pymap3d.paths` `pymap3d.crossings` `pymap3d.area` | tracks, circles, paths, crossings and areas |
| `pymap3d.encounters` | when two moving objects are nearest to each other |
| `pymap3d.angles` `pymap3d.text` | wrap and subtract angles, latitude and longitude as text |
| `pymap3d.polygons` | points and paths inside a polygon or airspace, and distance to it |
| `pymap3d.los` `pymap3d.refraction` | lines of sight, the horizon, bending by the atmosphere |
| `pymap3d.camera` | directions that the pixels of a camera look in |
| `pymap3d.signals` | distance that a signal from a satellite travels while the Earth turns |
| `pymap3d.ellipsoid` `pymap3d.latitude` `pymap3d.rcurve` `pymap3d.rsphere` `pymap3d.geoid` | the shape of the Earth and other planets |
| `pymap3d.triangulation` | position from directions measured at two or more places, or to three or more landmarks |
| `pymap3d.trilateration` | position from distances, or from arrival times of a signal |
| `pymap3d.utm` | UTM map coordinates, without a compiled dependency |
| `pymap3d.navigation` | rotation of north, east, down axes, for inertial navigation |
| `pymap3d.gpstime` | GPS week and time of week, to and from UTC |
| `pymap3d.itrf` | versions of ITRF and WGS84, motion of plates |
| `pymap3d.gravity` | normal gravity, geopotential altitude |
| `pymap3d.covariance` `pymap3d.jacobian` | uncertainty, dilution of precision, partial derivatives |

Most functions are available directly, such as `pymap3d.geodetic2ecef()`. Some are only in their
module, such as `pymap3d.los.lookAtSpheroid()`.

![Globe with ECEF axes x, y, z from its center, and the axes east, north, up at a point of its surface](figures/axes.svg)

*ECEF axes start at the center of the Earth and rotate with it: x goes through latitude 0, longitude 0;
y through latitude 0, longitude 90° east; z through the north pole. Local axes, here east, north and
up, start at an observer.*
