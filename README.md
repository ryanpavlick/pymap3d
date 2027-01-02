# Python 3-D coordinate conversions

[![image](https://zenodo.org/badge/DOI/10.5281/zenodo.213676.svg)](https://doi.org/10.5281/zenodo.213676)
[![image](http://joss.theoj.org/papers/10.21105/joss.00580/status.svg)](https://doi.org/10.21105/joss.00580)
[![codecov](https://codecov.io/gh/geospace-code/pymap3d/branch/main/graph/badge.svg?token=DFWBW6TKNr)](https://codecov.io/gh/geospace-code/pymap3d)
![Actions Status](https://github.com/geospace-code/pymap3d/workflows/ci/badge.svg)
![Actions Status](https://github.com/geospace-code/pymap3d/workflows/ci_stdlib_only/badge.svg)
[![image](https://img.shields.io/pypi/pyversions/pymap3d.svg)](https://pypi.python.org/pypi/pymap3d)
[![PyPi Download stats](http://pepy.tech/badge/pymap3d)](http://pepy.tech/project/pymap3d)

Pure Python (no prerequistes beyond Python itself) 3-D geographic coordinate conversions and geodesy.
Function syntax is roughly similar to Matlab Mapping Toolbox.
PyMap3D is intended for non-interactive use on massively parallel (HPC) and embedded systems.

[API docs](https://geospace-code.github.io/pymap3d/)

Thanks to our [contributors](./.github/contributors.md).

## Similar toolboxes in other code languages

* [Matlab, GNU Octave](https://github.com/geospace-code/matmap3d)
* [Fortran](https://github.com/geospace-code/maptran3d)
* [Rust](https://github.com/gberrante/map_3d)
* [C++](https://github.com/ClancyWalters/cppmap3d)

## Prerequisites

Numpy and AstroPy are optional.
Algorithms from Vallado and Meeus are used if AstroPy is not present.

## Install

```sh
python3 -m pip install pymap3d
```

or for the latest development code:

```sh
git clone https://github.com/geospace-code/pymap3d

pip install -e pymap3d
```

One can verify Python functionality after installation by:

```sh
pytest pymap3d
```

Build the API documentation for the installed version in the `site` directory by:

```sh
pip install -e .[docs]

python scripts/build_docs.py
```

The text, equations and figures on those pages are in [docs](./docs) and
[scripts/make_figures.py](./scripts/make_figures.py).

Changes in each version are in the [changelog](./CHANGELOG.md).

## Usage

Where consistent with the definition of the functions, all arguments may
be arbitrarily shaped (scalar, N-D array).

```python
import pymap3d as pm

x,y,z = pm.geodetic2ecef(lat,lon,alt)

az,el,range = pm.geodetic2aer(lat, lon, alt, observer_lat, observer_lon, 0)
```

[Python](https://www.python.org/dev/peps/pep-0448/)
[argument unpacking](https://docs.python.org/3/tutorial/controlflow.html#unpacking-argument-lists)
can be used for compact function arguments with scalars or arbitrarily
shaped N-D arrays:

```python
aer = (az,el,slantrange)
obslla = (obs_lat ,obs_lon, obs_alt)

lla = pm.aer2geodetic(*aer, *obslla)
```

where tuple `lla` is comprised of scalar or N-D arrays `(lat,lon,alt)`.

Example scripts are in the [examples](./Examples) directory.

[Tutorial notebooks](./Examples/notebooks) show whole tasks, such as finding satellite passes, putting weather radar data on a map, or
lining up a laser scan, together with packages such as pandas, Cartopy, Shapely and SciPy.

Native Python float is typically [64 bit](https://docs.python.org/3/library/stdtypes.html#typesnumeric).
Numpy can select real precision bits: 32, 64, 128, etc.

There is also a command-line interface (CLI) for quick conversions without writing a Python script.

```sh
python -m pymap3d geodetic2ecef 40.0 -105.0 1600.0
```

> -1266643.1360426995 -4727176.53876973 4079014.032375875

### Satellite tracks

The ECI and TEME functions accept one time for all points, or an array with one time per point.
For example, the ground track of a satellite from its two-line elements (TLE), using the
[sgp4](https://pypi.org/project/sgp4/) package and NumPy:

```python
import numpy as np
import pymap3d as pm
from sgp4.api import Satrec
from sgp4.conveniences import jday_datetime
from datetime import datetime, timedelta, timezone

sat = Satrec.twoline2rv(
    "1 25544U 98067A   19343.69339541  .00001764  00000-0  38792-4 0  9991",
    "2 25544  51.6439 211.2001 0007417  17.6667  85.6398 15.50103472202482",
)
start = datetime(2019, 12, 9, 17, tzinfo=timezone.utc)
times = [start + timedelta(minutes=m) for m in range(90)]

jd, fr = np.array([jday_datetime(t) for t in times]).T.copy()
error, r, v = sat.sgp4_array(jd, fr)

# SGP4 output is TEME, in kilometers
x, y, z = pm.teme2ecef(*(r.T * 1000), times)

lat, lon, alt = pm.ecef2geodetic(x, y, z)
az, el, srange = pm.ecef2aer(x, y, z, 42.4, -71.5, 100)

# with velocity, relative to the rotating Earth
x, y, z, vx, vy, vz = pm.teme2ecef_state(*(r.T * 1000), *(v.T * 1000), times)

# speed and direction of the point below the satellite, over the ground
speed, course, climb = pm.ground_track_velocity(x, y, z, vx, vy, vz)
```

### Lines of sight

Where a satellite's camera looks when it is rolled 20 degrees from straight down, using the positions
and velocities from above. Positive roll is right side down, so the camera looks left of the track:

```python
to_ecef = np.array(pm.lvlh2ecef_matrix(x, y, z, vx, vy, vz))  # orbit axes: forward, right, down
boresight = np.array(pm.body2ned_matrix(yaw=0, pitch=0, roll=20)) @ [0, 0, 1]
look = np.einsum("ij...,j->i...", to_ecef, boresight)

*ground, distance = pm.ray_intersection(x, y, z, *look)
lat, lon, _ = pm.ecef2geodetic(*ground)
```

`line_of_sight` tells whether the Earth is between two points, `horizon` gives the farthest visible
point of the surface, `tangent_point` the lowest point of a line, and `reflection_point` where a signal
reflects off the surface. Terrain and refraction are neglected.

### Refraction

The atmosphere bends light and radio waves, so objects look higher than they are. Coordinate
conversions neglect this. To get the elevation at which an object is seen, or the opposite:

```python
az, el, _ = pm.geodetic2aer(lat, lon, alt, lat0, lon0, h0)

apparent = pm.apparent_elevation(el, h0, alt)
el = pm.true_elevation(apparent, h0, alt)

pm.apparent_elevation(10)  # a star: 10.086
pm.apparent_elevation(el, h0, alt, atmosphere="radio")
```

`lookAtSpheroid` has the same option, for the point of the ground that a camera or radar sees:

```python
from pymap3d.los import lookAtSpheroid

lat, lon, srange = lookAtSpheroid(lat0, lon0, h0, az, tilt, atmosphere="optical")
```

The atmosphere is an average one. Weather changes the bend by several percent, and much more within
about a degree of the horizon. For other conditions or planets, `atmosphere` can be a tuple of the
refractivity (refractive index - 1) at zero altitude and the altitude in meters over which it falls by a
factor of e.

### Cameras

The direction that a pixel looks in, from the focal length and the middle of the image in pixels, and the
pixel where something is seen. Lens distortion can be given with the coefficients of OpenCV:

```python
right, down, forward = pm.pixel2camera(px, py, fx, fy, cx, cy, distortion)
px, py = pm.camera2pixel(right, down, forward, fx, fy, cx, cy, distortion)

# with the attitude of the camera
north, east, below = pm.body2ned(forward, right, down, yaw, pitch, roll)
```

The API documentation of `pymap3d.camera` has examples of where that is on the ground, also with a
terrain model.

### Signals from satellites

A GPS signal travels for about 0.07 seconds, in which the Earth turns. This corrects the position of the
satellite, and the distance to it by up to about 40 meters:

```python
x0, y0, z0 = pm.geodetic2ecef(lat0, lon0, h0)
x, y, z, distance = pm.signal_path(x, y, z, x0, y0, z0)
```

The first `x, y, z` are the ECEF position of the satellite when the signal leaves it. Use `uplink=True`
for a signal from the ground to a satellite.

### Paths

How far an aircraft is from its planned route, and how far along it:

```python
lats, lons = [40, 42, 45], [-75, -70, -69]

lat, lon, distance, along = pm.path_nearest(41.5, -72, lats, lons)
lat, lon, heading = pm.path_points(lats, lons, along + 10e3)  # 10 km ahead on the route
length = pm.path_length(lats, lons)[-1]
```

Positions can also be given as the distance along the route, and to its right (positive) or left:

```python
along, cross = pm.geodetic2path(41.5, -72, lats, lons)
lat, lon = pm.path2geodetic(along + 10e3, 500, lats, lons)  # 10 km ahead, 500 m to the right
```

With altitudes, distances are in three dimensions. Each function then also gives an altitude, or the
height above the path:

```python
alts = [0, 9000, 1000]

length = pm.path_length(lats, lons, alts=alts)[-1]
lat, lon, heading, alt = pm.path_points(lats, lons, 100e3, alts=alts)
lat, lon, distance, along, alt = pm.path_nearest(41.5, -72, lats, lons, alt0=5000, alts=alts)
along, cross, up = pm.geodetic2path(41.5, -72, lats, lons, alt=5000, alts=alts)
```

Leave out the points of a recorded track that aren't needed for its shape, here to within 50 meters to
the side and 10 meters in altitude. `lats`, `lons`, `alts` and `times` are NumPy arrays:

```python
keep = pm.path_simplify(lats, lons, 50, alts=alts, vertical_tolerance=10)
lats, lons, alts, times = lats[keep], lons[keep], alts[keep], times[keep]
```

### Two moving objects

When two aircraft are nearest to each other, and how near. The times of both tracks can be different,
and are numbers or datetimes:

```python
time, distance, lat1, lon1, alt1, lat2, lon2, alt2 = pm.closest_approach(
    times1, lats1, lons1, alts1, times2, lats2, lons2, alts2
)
```

### Coordinates as text

```python
pm.text2geodetic("42°30′00″N 82°15′00″W")  # 42.5, -82.25
pm.text2geodetic("N42 30.0 W082 15.0")
pm.text2geodetic("423000N0821500W")

pm.geodetic2text(42.5, -82.25)  # 42°30′00.0″N 82°15′00.0″W
pm.geodetic2text(42.5, -82.25, "dm")  # 42°30.000′N 82°15.000′W
```

Text that could have more than one meaning raises an error.

### Crossings

Where two routes cross, where a route enters and leaves a circle, and the two places that are at known
distances from two others:

```python
lat, lon = pm.gcxgc(40, -75, 50, 45, -75, 120)  # two points, each with a heading
lat, lon = pm.gcxsc(40, -75, 50, 43, -70, 200e3)  # a point with a heading, and 200 km around another
lat, lon = pm.scxsc(40, -75, 300e3, 42, -70, 400e3)  # 300 km from one, and 400 km from the other
```

Each gives two latitudes and two longitudes, which are NaN if they don't meet.

### Local maps

A map of a site or a robot has one origin, which is given once:

```python
site = pm.LocalFrame(42, -82, 200)  # x is east, y is north, z is up
x, y, z = site.geodetic2local(lat, lon, alt)
lat, lon, alt = site.local2geodetic(x, y, z)

site = pm.LocalFrame(42, -82, 200, azimuth=30)  # y points 30 degrees clockwise from north
site = pm.LocalFrame(42, -82, 200, matrix=pm.body2enu_matrix(0, 0, 0))  # north, east, down
```

If the origin isn't known, find it from points that are known in both, such as the track of a robot on
its own map and from GPS:

```python
site, miss = pm.LocalFrame.fit(x, y, z, lat, lon, alt)
site.lat0, site.lon0, site.h0, site.azimuth
```

`miss` is the distance in meters by which each point disagrees.

### Angles

```python
pm.wrap180(190)  # -170
pm.wrap360(-10)  # 350
pm.angle_difference(350, 10)  # 20: clockwise
pm.azimuth2polar(0)  # 90: from clockwise of north to counterclockwise of east
pm.polar2azimuth(90)  # 0
```

### Uncertainty on a map

The ellipse that contains a position with 95% probability, from its covariance in ENU:

```python
import numpy as np
import pymap3d as pm

cov = np.array(pm.aer2enu_covariance(az=30, el=20, srange=50e3, sigma_az=0.2, sigma_el=0.2, sigma_range=20))
lat, lon, _ = pm.aer2geodetic(30, 20, 50e3, 42, -82, 200)

variance, axes = np.linalg.eigh(cov[:2, :2])  # east and north, smallest first
semiminor, semimajor = 2.4477 * np.sqrt(variance)
azimuth = np.degrees(np.arctan2(axes[0, 1], axes[1, 1]))

lats, lons = pm.ellipse1(lat, lon, semimajor, semiminor, azimuth)
```

## PyMap3D functions

Functions include the
following, where the source coordinate system (before the "2") is
converted to the desired coordinate system:

```sh
python3 -m pymap3d -h
```

```
aer2ecef  aer2enu  aer2geodetic  aer2ned
         aer2nwu  aer2sez
body2ecef body2ecefv body2enu body2geodetic body2ned
         body2nwu body2sez
ecef2aer  ecef2enu  ecef2enuv  ecef2geodetic  ecef2ned  ecef2nedv
ned2ecefv
         ecef2body ecef2bodyv
         ecef2nwu  ecef2nwuv  ecef2sez  ecef2sezv
ecef2eci  eci2ecef ecef2eci_state eci2ecef_state ecef2eci_accel eci2ecef_accel
         eci2ecef_matrix ecef2eci_matrix
         eci2aer aer2eci geodetic2eci eci2geodetic
teme2ecef ecef2teme teme2ecef_state ecef2teme_state
enu2aer  enu2ecef   enu2geodetic
         enu2body  enu2body_matrix
         ecef2enu_matrix  enu2ecef_matrix
geodetic2aer  geodetic2body  geodetic2ecef  geodetic2enu  geodetic2ned
              geodetic2nwu  geodetic2sez
ned2aer  ned2ecef   ned2geodetic
         ned2body  ned2body_matrix
nwu2body nwu2body_matrix
sez2body sez2body_matrix
         ecef2ned_matrix  ned2ecef_matrix
nwu2aer  nwu2ecef   nwu2geodetic
         ecef2nwu_matrix  nwu2ecef_matrix
sez2aer  sez2ecef   sez2geodetic
         ecef2sez_matrix  sez2ecef_matrix
quaternion2ypr ypr2quaternion matrix2ypr
quaternion2matrix matrix2quaternion
quaternion_multiply quaternion_divide quaternion_conjugate quaternion_inverse
quaternion_norm quaternion_normalize quaternion_rotate quaternion_interpolate
ecef2aer_state aer2ecef_state enu2aer_state aer2enu_state
ecef2bodyaer bodyaer2ecef geodetic2bodyaer bodyaer2geodetic
point_in_polygon path_in_polygon path_polygon_crossings path_polygon_distance
triangulate resection trilaterate
geodetic2utm utm2geodetic utm_zone
earth_rate transport_rate
utc2gps gps2utc
itrf2itrf plate_velocity
normal_gravity altitude2geopotential geopotential2altitude
geodetic2ecef_jacobian ecef2geodetic_jacobian aer2enu_jacobian enu2aer_jacobian
         aer2ecef_jacobian ecef2aer_jacobian
rotate_covariance aer2enu_covariance dop
Geoid
body_matrix body2enu_matrix body2ned_matrix body2nwu_matrix body2sez_matrix
azel2radec radec2azel
ground_track_velocity
lookAtSpheroid ray_intersection line_of_sight horizon tangent_point reflection_point
apparent_elevation true_elevation
pixel2camera camera2pixel
signal_path
path_length path_points path_nearest path_simplify geodetic2path path2geodetic
closest_approach
geodetic2text text2geodetic
LocalFrame
wrap180 wrap360 angle_difference azimuth2polar polar2azimuth
ecef2lvlh_matrix lvlh2ecef_matrix
ecef2vnb_matrix vnb2ecef_matrix
areaquad
track1 track2 scircle1 scircle2 ellipse1 departure meanm
gcxgc gcxsc scxsc
rcurve rsphere
parallel meridian transverse directional geocentric_radius
geod2geoc geoc2geod
geodetic2spherical spherical2geodetic


usage: pymap3d [-h]
               [--ellipsoid {maupertuis,plessis,everest1830,everest1830m,everest1967,airy,bessel,clarke1866,clarke1878,clarke1860,helmert,hayford,international1924,krassovsky1940,wgs66,australian,international1967,grs67,sa1969,wgs72,grs80,wgs84,wgs84_mean,iers1989,pz90.11,iers2003,gsk2011,mercury,venus,moon,mars,jupiter,io,saturn,uranus,neptune,pluto,jupyter}]
               [--output {text,json}] [--precision PRECISION]
               {aer2dca,aer2ecef,aer2eci,aer2enu,aer2geodetic,aer2ned,authalic2geodetic,azel2radec,conformal2geodetic,datetime2sidereal,dca2aer,dca2ecef,dca2enu,dca2geodetic,dca2ned,ecef2aer,ecef2dca,ecef2eci,ecef2enu,ecef2enuv,ecef2geodetic,ecef2ned,ecef2nedv,ecef2nvector,eci2aer,eci2ecef,eci2geodetic,enu2aer,enu2dca,enu2ecef,enu2ecefv,enu2geodetic,enu2uvw,geoc2geod,geocentric2geodetic,geocentric_radius,geod2geoc,geodetic2aer,geodetic2authalic,geodetic2conformal,geodetic2dca,geodetic2ecef,geodetic2eci,geodetic2enu,geodetic2geocentric,geodetic2isometric,geodetic2ned,geodetic2nvector,geodetic2parametric,geodetic2rectifying,geodetic2spherical,greenwichsrt,isometric2geodetic,meridian,ned2aer,ned2dca,ned2ecef,ned2geodetic,nvector2ecef,nvector2geodetic,parallel,parametric2geodetic,radec2azel,rectifying2geodetic,spherical2geodetic,str2dt,transverse,uvw2enu} ...

pymap3d CLI - Geographic coordinate conversions

positional arguments:
  {aer2dca,aer2ecef,aer2eci,aer2enu,aer2geodetic,aer2ned,authalic2geodetic,azel2radec,conformal2geodetic,datetime2sidereal,dca2aer,dca2ecef,dca2enu,dca2geodetic,dca2ned,ecef2aer,ecef2dca,ecef2eci,ecef2enu,ecef2enuv,ecef2geodetic,ecef2ned,ecef2nedv,ecef2nvector,eci2aer,eci2ecef,eci2geodetic,enu2aer,enu2dca,enu2ecef,enu2ecefv,enu2geodetic,enu2uvw,geoc2geod,geocentric2geodetic,geocentric_radius,geod2geoc,geodetic2aer,geodetic2authalic,geodetic2conformal,geodetic2dca,geodetic2ecef,geodetic2eci,geodetic2enu,geodetic2geocentric,geodetic2isometric,geodetic2ned,geodetic2nvector,geodetic2parametric,geodetic2rectifying,geodetic2spherical,greenwichsrt,isometric2geodetic,meridian,ned2aer,ned2dca,ned2ecef,ned2geodetic,nvector2ecef,nvector2geodetic,parallel,parametric2geodetic,radec2azel,rectifying2geodetic,spherical2geodetic,str2dt,transverse,uvw2enu}
                        Conversion command
    aer2dca             Converts AER (Azimuth, Elevation, Range) coordinates to DCA (Downrange,
                        Crossrange, Above).
    aer2ecef            converts target azimuth, elevation, range from observer at lat0,lon0,alt0
                        to ECEF coordinates.
    aer2eci             gives ECI of a point from an observer at az, el, slant range
    aer2enu             Azimuth, Elevation, Slant range to target to East, North, Up
    aer2geodetic        gives geodetic coordinates of a point with az, el, range
    aer2ned             converts azimuth, elevation, range to target from observer to North, East,
                        Down
    authalic2geodetic   converts from authalic latitude to geodetic latitude
    azel2radec          viewing angle (az, el) to sky coordinates (ra, dec)
    conformal2geodetic  converts from conformal latitude to geodetic latitude
    datetime2sidereal   Convert ``datetime`` to local sidereal time
    dca2aer             Converts DCA (Downrange, Crossrange, Above) coordinates to AER (Azimuth,
                        Elevation, Range).
    dca2ecef            Converts DCA (Downrange, Crossrange, Above) coordinates to ECEF (Earth-
                        Centered, Earth-Fixed) coordinates.
    dca2enu             Converts DCA (Downrange, Crossrange, Above) coordinates to ENU (East,
                        North, Up).
    dca2geodetic        Converts DCA (Downrange, Crossrange, Above) coordinates to geodetic
                        coordinates (latitude, longitude, altitude).
    dca2ned             Converts DCA (Downrange, Crossrange, Above) coordinates to NED (North,
                        East, Down).
    ecef2aer            compute azimuth, elevation and slant range from an Observer to a Point
                        with ECEF coordinates.
    ecef2dca            Converts ECEF (Earth-Centered, Earth-Fixed) coordinates to DCA (Downrange,
                        Crossrange, Above).
    ecef2eci            Point => Point ECEF => ECI
    ecef2enu            from observer to target, ECEF => ENU
    ecef2enuv           VECTOR from observer to target ECEF => ENU
    ecef2geodetic       convert ECEF (meters) to geodetic coordinates
    ecef2ned            Convert ECEF x,y,z to North, East, Down
    ecef2nedv           for VECTOR between two points
    ecef2nvector        Convert ECEF coordinates to an n-vector.
    eci2aer             takes Earth Centered Inertial x,y,z ECI coordinates of point and gives az,
                        el, slant range from Observer
    eci2ecef            Observer => Point ECI => ECEF
    eci2geodetic        convert Earth Centered Internal ECI to geodetic coordinates
    enu2aer             ENU to Azimuth, Elevation, Range
    enu2dca             Converts ENU (East, North, Up) coordinates to DCA (Downrange, Crossrange,
                        Above).
    enu2ecef            ENU to ECEF
    enu2ecefv           VECTOR from observer to target ENU => ECEF
    enu2geodetic        East, North, Up to target to geodetic coordinates
    enu2uvw             Parameters
    geoc2geod           convert geocentric latitude to geodetic latitude, consider mean sea level
                        altitude
    geocentric2geodetic
                        converts from geocentric latitude to geodetic latitude
    geocentric_radius   compute geocentric radius at geodetic latitude
    geod2geoc           convert geodetic latitude to geocentric latitude on spheroid surface
    geodetic2aer        gives azimuth, elevation and slant range from an Observer to a Point with
                        geodetic coordinates.
    geodetic2authalic   converts from geodetic latitude to authalic latitude
    geodetic2conformal  converts from geodetic latitude to conformal latitude
    geodetic2dca        Converts geodetic coordinates (latitude, longitude, altitude) to DCA
                        (Downrange, Crossrange, Above) coordinates.
    geodetic2ecef       point transformation from Geodetic of specified ellipsoid (default WGS-84)
                        to ECEF
    geodetic2eci        convert geodetic coordinates to Earth Centered Internal ECI
    geodetic2enu        Parameters
    geodetic2geocentric
                        convert geodetic latitude to geocentric latitude on spheroid surface
    geodetic2isometric  computes isometric latitude on an ellipsoid
    geodetic2ned        convert latitude, longitude, altitude of target to North, East, Down from
                        observer
    geodetic2nvector    Convert geodetic coordinates (latitude, longitude) to an n-vector.
    geodetic2parametric
                        converts from geodetic latitude to parametric latitude
    geodetic2rectifying
                        converts from geodetic latitude to rectifying latitude
    geodetic2spherical  point transformation from Geodetic of specified ellipsoid (default WGS-84)
    greenwichsrt        Convert Julian time to sidereal time
    isometric2geodetic  converts from isometric latitude to geodetic latitude
    meridian            computes the meridional radius of curvature for the ellipsoid
    ned2aer             converts North, East, Down to azimuth, elevation, range
    ned2dca             Converts NED (North, East, Down) coordinates to DCA (Downrange,
                        Crossrange, Above).
    ned2ecef            North, East, Down to target ECEF coordinates
    ned2geodetic        Converts North, East, Down to target latitude, longitude, altitude
    nvector2ecef        Convert an n-vector to ECEF coordinates.
    nvector2geodetic    Convert an n-vector back to geodetic coordinates (latitude, longitude).
    parallel            computes the radius of the small circle encompassing the globe at the
                        specified latitude
    parametric2geodetic
                        converts from parametric latitude to geodetic latitude
    radec2azel          sky coordinates (ra, dec) to viewing angle (az, el)
    rectifying2geodetic
                        converts from rectifying latitude to geodetic latitude
    spherical2geodetic  point transformation from geocentric spherical of specified ellipsoid
    str2dt              Converts times in string or list of strings to datetime(s)
    transverse          computes the radius of the curve formed by a plane
    uvw2enu             Parameters

options:
  -h, --help            show this help message and exit
  --ellipsoid {maupertuis,plessis,everest1830,everest1830m,everest1967,airy,bessel,clarke1866,clarke1878,clarke1860,helmert,hayford,international1924,krassovsky1940,wgs66,australian,international1967,grs67,sa1969,wgs72,grs80,wgs84,wgs84_mean,iers1989,pz90.11,iers2003,gsk2011,mercury,venus,moon,mars,jupiter,io,saturn,uranus,neptune,pluto,jupyter}
                        Ellipsoid model to use (default: wgs84)
  --output {text,json}  Output format (default: text)
  --precision PRECISION
                        Decimal places for floating-point text output (default: None)
```

Vincenty functions "vincenty.vreckon" and "vincenty.vdist" are accessed like:

```python
import pymap3d.vincenty as pmv

lat2, lon2 = pmv.vreckon(lat1, lon1, ground_range_m, azimuth_deg)
dist_m, azimuth_deg = pmv.vdist(lat1, lon1, lat2, lon2)
```

Karney's method is accurate to nanometers, for any two points, and also accepts arrays:

```python
import pymap3d.karney as pmk

dist_m, azimuth1_deg, azimuth2_deg = pmk.geodesic_inverse(lat1, lon1, lat2, lon2)
lat2, lon2, azimuth2_deg = pmk.geodesic_direct(lat1, lon1, azimuth1_deg, dist_m)
```

Additional functions:

* loxodrome_inverse: rhumb line distance and azimuth between ellipsoid points (lat,lon)  akin to Matlab `distance('rh', ...)` and `azimuth('rh', ...)`
* loxodrome_direct
* geodetic latitude transforms to/from: parametric, authalic, isometric, and more in pymap3d.latitude

Abbreviations:

* [AER: Azimuth, Elevation, Range](https://en.wikipedia.org/wiki/Spherical_coordinate_system)
* [ECEF: Earth-centered, Earth-fixed](https://en.wikipedia.org/wiki/ECEF)
* [ECI: Earth-centered Inertial using IERS](https://www.iers.org/IERS/EN/Home/home_node.html) via `astropy`
* [ENU: East North Up](https://en.wikipedia.org/wiki/Axes_conventions#Ground_reference_frames:_ENU_and_NED)
* [NED: North East Down](https://en.wikipedia.org/wiki/North_east_down)
* NWU: North West Up
* SEZ: South East Zenith
* [radec: right ascension, declination](https://en.wikipedia.org/wiki/Right_ascension)

### Local Frames

PyMap3D includes several local tangent-plane frames:

* `ENU` East, North, Up
* `NED` North, East, Down
* `NWU` North, West, Up
* `SEZ` South, East, Zenith

For vector-only workflows, explicit 3x3 rotation matrices are also available:

```python
import pymap3d as pm

r_ecef_to_enu = pm.ecef2enu_matrix(lat0, lon0)
r_enu_to_ecef = pm.enu2ecef_matrix(lat0, lon0)
```

### Rates of azimuth, elevation and range

How fast an antenna or telescope has to turn to follow a target, and how fast its distance changes:

```python
az, el, srange, az_rate, el_rate, range_rate = pm.ecef2aer_state(x, y, z, vx, vy, vz, lat0, lon0, h0)
```

Velocity is in meters/second relative to the rotating Earth, and angle rates are in degrees/second.
For a satellite in ECI or TEME, use `eci2ecef_state()` or `teme2ecef_state()` first. The range rate gives
the Doppler shift of a signal from the target, `-range_rate / 299792458 * frequency`.

If the observer moves too, such as an aircraft, add its ECEF velocity: `velocity0=(vx0, vy0, vz0)`.
For directions relative to the nose of a vehicle instead of north:

```python
az, el, srange = pm.geodetic2bodyaer(lat, lon, alt, lat0, lon0, h0, yaw, pitch, roll)
```

### Polygons

Edges are geodesics. Polygons can contain a pole, cross the 180 degree meridian, and have holes:

```python
inside = pm.point_in_polygon(lat, lon, poly_lats, poly_lons)

# ground distances along a path where it enters and leaves, and the positions of these
start, stop = pm.path_in_polygon(lats, lons, poly_lats, poly_lons)
lat, lon, azimuth = pm.path_points(lats, lons, start)

# how near a path passes, and the nearest points
dist, lat, lon, poly_lat, poly_lon = pm.path_polygon_distance(lats, lons, poly_lats, poly_lons)
```

An airspace also has a floor and a ceiling. Altitudes are above the ellipsoid:

```python
lat, lon, along, entering, alt = pm.path_polygon_crossings(
    lats, lons, poly_lats, poly_lons, alts=alts, floor=2000, ceiling=4000
)
```

### Position from directions

From the azimuth and elevation of a target as seen from two or more places. `miss` tells how well the
lines of sight meet:

```python
lat, lon, alt, miss = pm.triangulate(site_lats, site_lons, site_alts, az, el)
```

The other way around, where an observer is who sees three or more landmarks. Directions can be from any
zero, such as the heading of a boat, which is found too:

```python
lat, lon, heading, miss = pm.resection(landmark_lats, landmark_lons, directions)
```

### Position from distances or arrival times

From the distances to three or more stations:

```python
lat, lon, alt, _, miss = pm.trilaterate(site_lats, site_lons, site_alts, distances)
```

Or from the times that a signal arrives at four or more stations (TDOA, multilateration). Pseudoranges of
GPS satellites work the same way:

```python
ranges = (arrival_times - arrival_times.min()) * 299792458
lat, lon, alt, error, miss = pm.trilaterate(site_lats, site_lons, site_alts, ranges, offset=True)
```

For a target on the ground, give its altitude if it is known. Ranges from other places on the ground don't
tell it well:

```python
lat, lon, alt, _, miss = pm.trilaterate(site_lats, site_lons, site_alts, distances, alt=250)
```

### UTM

In pure Python, so that UTM alone doesn't need a compiled dependency such as PROJ. NumPy is optional:

```python
easting, northing, zone, north = pm.geodetic2utm(lat, lon)
lat, lon = pm.utm2geodetic(easting, northing, zone, north)
```

For other projections, national grids and datums, use [pyproj](https://pyproj4.github.io/pyproj/). Results
for UTM are the same.

### GPS time

```python
week, tow = pm.utc2gps(time)
time = pm.gps2utc(week, tow)
```

Leap seconds are from a built-in table. Give `leap_seconds` if a newer one isn't in it yet.

### Inertial navigation

How north, east, down axes turn with the Earth, and with the motion of a vehicle, in degrees/second:

```python
north, east, down = pm.earth_rate(lat)
north, east, down = pm.transport_rate(lat, alt, v_north, v_east)
```

### Versions of ITRF and WGS84

ECEF coordinates differ by centimeters between versions of ITRF and WGS84, and points on the ground move
with the plates of the Earth:

```python
x, y, z = pm.itrf2itrf(x, y, z, "ITRF2014", "WGS84 (G2296)", 2026.5)
vx, vy, vz = pm.plate_velocity(x, y, z, "North America")  # meters per year
```

### Gravity

```python
g = pm.normal_gravity(lat, alt)
geopotential_altitude = pm.altitude2geopotential(lat, alt)
```

### Uncertainty

Rotate the 3x3 covariance of a position or velocity with any of the rotation matrices,
or get it from the standard deviations of azimuth, elevation and slant range:

```python
cov_enu = pm.aer2enu_covariance(az, el, srange, sigma_az, sigma_el, sigma_range)
cov_ecef = pm.rotate_covariance(cov_enu, pm.enu2ecef_matrix(lat0, lon0))
```

Partial derivatives convert it between coordinates that aren't a rotation apart, such as ECEF to latitude,
longitude and altitude. They are also what Kalman filters and least squares need:

```python
cov_geodetic = pm.rotate_covariance(cov_ecef, pm.ecef2geodetic_jacobian(x, y, z))
```

Dilution of precision of a satellite navigation receiver, from the azimuth and elevation of each
satellite. For arrays, the first dimension is satellites, and others can be times:

```python
az, el, _ = pm.ecef2aer(x, y, z, lat0, lon0, h0)
gdop, pdop, hdop, vdop, tdop = pm.dop(az, el, min_el=10)
```

### Height above mean sea level

Altitudes in PyMap3D are above the ellipsoid, which differs from mean sea level (the geoid) by up to
about 100 meters. To convert, download a geoid file from
[GeographicLib](https://geographiclib.sourceforge.io/C++/doc/geoid.html), such as `egm96-5`, and give
the name of the `.pgm` file in it:

```python
geoid = pm.Geoid("egm96-5.pgm")

alt = height_above_sea_level + geoid.height(lat, lon)
height_above_sea_level = alt - geoid.height(lat, lon)
```

### Body Frame

PyMap3D also includes an aerospace body frame:

* `x` forward
* `y` right
* `z` down

The default body attitude uses yaw / pitch / roll with `sequence="zyx"`:

* positive yaw turns right
* positive pitch is nose up
* positive roll is right wing down

```python
import pymap3d as pm

xb, yb, zb = pm.ned2body(n, e, d, yaw, pitch, roll)
n, e, d = pm.body2ned(xb, yb, zb, yaw, pitch, roll)
```

Convert an attitude quaternion to yaw, pitch, roll for these functions:

```python
yaw, pitch, roll = pm.quaternion2ypr((w, x, y, z))
w, x, y, z = pm.ypr2quaternion(yaw, pitch, roll)
```

By default, the scalar `w` is first, and the quaternion rotates vectors from the body axes above to NED.
Use `scalar_first=False` for `(x, y, z, w)`, and `direction="ned2body"` for the inverse rotation.

ROS uses other axes: ENU, with body `y` left and `z` up. For a ROS quaternion `x, y, z, w`:

```python
yaw, pitch, roll = pm.quaternion2ypr((w + z, x + y, x - y, w - z))
```

Combine, apply and interpolate quaternions, for one or for arrays of shape `(..., 4)`:

```python
q = pm.quaternion_multiply(q_ned_from_body, q_body_from_camera)  # the right one is applied first
n, e, d = pm.quaternion_rotate(q, x, y, z)
q = pm.quaternion_interpolate(q1, q2, fraction)
matrix = pm.quaternion2matrix(q)
```

Matlab `quatrotate()` does the opposite rotation, since it rotates the axes instead of the vector.

The composed body transforms can use any of the supported local parent frames:
`frame="ned"`, `frame="enu"`, `frame="nwu"`, or `frame="sez"`.

### Ellipsoid

Numerous functions in pymap3d use an ellipsoid model.
The default is WGS84 Ellipsoid.
Numerous other ellipsoids are available in pymap3d.Ellipsoid.

Print available ellipsoid models:

```python
import pymap3d as pm

print(pm.Ellipsoid.models)
```

Specify GRS80 ellipsoid:

```python
import pymap3d as pm

ell = pm.Ellipsoid.from_name('grs80')
```

#### Ellipsoid Cache Behavior

pymap3d caches named ellipsoid instances returned by `Ellipsoid.from_name()`.
This means repeated calls like `Ellipsoid.from_name("wgs84")` reuse the same object.

Karney geodesic objects are also cached by ellipsoid geometry
(`semimajor_axis`, `flattening`) to avoid repeated setup cost.

For deterministic tests or long-running processes, clear both caches with:

```python
from pymap3d.ellipsoid import clear_ellipsoid_caches

clear_ellipsoid_caches()
```

### array vs scalar

Use of pymap3d on embedded systems or other streaming data applications often deal with scalar position data.
These data are handled efficiently with the Python math stdlib module.
Vector data can be handled via list comprehension.

Those needing multidimensional data with SIMD and other Numpy and/or PyPy accelerated performance can do so automatically by installing Numpy.
pymap3d seamlessly falls back to Python's math module if Numpy isn't present.
To keep the code clean, only scalar data can be used without Numpy.
As noted above, use list comprehension if you need vector data without Numpy.

### Caveats

* Atmospheric refraction is neglected, also when Astropy is used, except in `apparent_elevation`,
  `true_elevation`, and `lookAtSpheroid` if its `atmosphere` option is given. Signal delays and the
  ionosphere are not modeled.
* Without Astropy, the ECI functions include precession, the main terms of nutation, and the Earth
  orientation parameters `delta_ut1`, `xp` and `yp` if you pass them.

## Compare to Matlab Mapping and Aerospace Toolbox

The tests in files tests/test_matlab*.py selected by

```sh
pytest -k matlab
# run from pymap3d/ top-level directory
```

use
[Matlab Engine for Python](https://www.mathworks.com/help/matlab/matlab_external/install-the-matlab-engine-for-python.html)
to compare Python PyMap3D output with Matlab output using Matlab functions.

```sh
python -m pip install matlabengine
```

## Notes

As compared to [PyProj](https://github.com/jswhit/pyproj):

* PyMap3D does not require anything beyond pure Python for most transforms
* Astronomical conversions are done using (optional) AstroPy for established accuracy
* PyMap3D API is similar to Matlab Mapping Toolbox, while PyProj's interface is quite distinct
* PyMap3D intrinsically handles local coordinate systems such as ENU,
  while PyProj ENU requires some [additional effort](https://github.com/jswhit/pyproj/issues/105).
* PyProj is oriented towards points on the planet surface, while PyMap3D handles points on or above the planet surface equally well, particularly important for airborne vehicles and remote sensing.

### AstroPy.Units.Quantity

At this time,
[AstroPy.Units.Quantity](http://docs.astropy.org/en/stable/units/)
is not supported.
Let us know if this is of interest.
Impacts on performance would have to be considered before making Quantity a first-class citizen.
For now, you can workaround by passing in the `.value` of the variable.
