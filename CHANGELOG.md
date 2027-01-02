# Changelog

## Unreleased (`dev` branch)

Changes since version 3.2.0. The version number has not been changed yet.

### Behavior changes

Check these before upgrading from 3.2.0.

* `vreckon()` returns longitude in [-180, 180) degrees instead of [0, 360).
* `vdist()` and `vreckon()` arguments are lowercase: `lat1`, `lon1`, `lat2`, `lon2`, `rng`, `azim`.
  The old keywords, such as `Lat1=`, still work but give a `DeprecationWarning`.
* `Ellipsoid` instances cannot be modified. Create a new `Ellipsoid` instead.
* `Ellipsoid.from_name()` returns the same instance each time for a given model.
* The radii of Mars, Jupiter and Io changed, so results for them change too.
  Io was in kilometers instead of meters.
* `str2dt()` returns an array of `datetime` for pandas times, instead of the pandas object.
* Output arrays have the same shape as the input arrays. The ECI functions, `vdist()`, `vreckon()`,
  `lookAtSpheroid()`, `loxodrome_inverse()`, `loxodrome_direct()` and `geodetic2isometric()`
  returned scalars for length-1 arrays, and some also dropped length-1 dimensions of larger arrays.
  Scalar input still gives scalar output.
* Without Astropy, ECI, sidereal time, and azimuth/elevation to right ascension/declination results
  change, because the Earth orientation model is more accurate.
* A `UserWarning` is given if `delta_ut1`, `xp` or `yp` are passed while Astropy is used, since
  Astropy applies its own values.
* `loxodrome_inverse()` gives azimuth in [0, 2 pi) with `deg=False`, like [0, 360) in degrees.
* `vreckon()` and `loxodrome_direct()` give a latitude for each point if only the longitude is an array.
* `pymap3d.eci.R3()` was removed.
* The `core` extra requires NumPy 1.21 or newer, and the `full` extra no longer installs xarray.

### Added

* ECI/ECEF position and velocity transforms: `eci2ecef_state()`, `ecef2eci_state()`,
  and with acceleration: `eci2ecef_accel()`, `ecef2eci_accel()`.
* TEME, the inertial frame of SGP4 output from two-line elements (TLE): `teme2ecef()`, `ecef2teme()`,
  and with velocity: `teme2ecef_state()`, `ecef2teme_state()`.
* Arrays of times in the ECI and TEME functions, with one time per point: `eci2ecef()`, `ecef2eci()`,
  `eci2ecef_state()`, `ecef2eci_state()`, `eci2geodetic()`, `geodetic2eci()`, `eci2aer()`, `aer2eci()`,
  and the TEME functions. Lists, NumPy, pandas and xarray times are accepted.
* Rates of azimuth, elevation and slant range from position and velocity, and back: `ecef2aer_state()`,
  `aer2ecef_state()`, `enu2aer_state()`, `aer2enu_state()`. The observer can move too, with `velocity0`.
* Direction and distance of a target relative to the nose and wings of a vehicle: `geodetic2bodyaer()`,
  `ecef2bodyaer()`, and back: `bodyaer2geodetic()`, `bodyaer2ecef()`.
* Polygons with geodesic edges, also over a pole or the 180 degree meridian: whether points are inside,
  `point_in_polygon()`; where a path enters and leaves, `path_polygon_crossings()`, `path_in_polygon()`;
  and how near it passes, `path_polygon_distance()`. Where a path with altitude enters and leaves an
  airspace, with `floor` and `ceiling`.
* Position from azimuth and elevation measured at two or more places: `triangulate()`.
* Position and heading of an observer from horizontal directions to three or more landmarks:
  `resection()`.
* Position from distances to three or more stations, or from arrival times of a signal at four or more
  (TDOA, and pseudoranges of satellite navigation): `trilaterate()`. Give `alt` for targets of known altitude.
* UTM coordinates in pure Python, for programs that don't want a compiled dependency: `geodetic2utm()`,
  `utm2geodetic()`, `utm_zone()`.
* Rotation of north, east, down axes with the Earth and with the motion of a vehicle, for inertial
  navigation: `earth_rate()`, `transport_rate()`.
* Nineteen tutorial notebooks in `Examples/notebooks`, which combine PyMap3D with other packages.
* GPS week and time of week to and from UTC: `utc2gps()`, `gps2utc()`.
* Versions of ITRF and WGS84, such as ITRF2014 and WGS84 (G2139), at any date: `itrf2itrf()`, and the
  velocity of points on 13 plates: `plate_velocity()`.
* Normal gravity at any altitude: `normal_gravity()`, and geopotential altitude: `altitude2geopotential()`,
  `geopotential2altitude()`.
* Partial derivatives of conversions, for filters, least squares and uncertainty:
  `geodetic2ecef_jacobian()`, `ecef2geodetic_jacobian()`, `aer2enu_jacobian()`, `enu2aer_jacobian()`,
  `aer2ecef_jacobian()`, `ecef2aer_jacobian()`.
* Direction that a pixel of a camera looks in, and back, with lens distortion as in OpenCV:
  `pixel2camera()`, `camera2pixel()`.
* Correction for the rotation of the Earth while a signal travels from or to a satellite (Sagnac):
  `signal_path()`.
* NWU and SEZ local frames: `pymap3d.nwu`, `pymap3d.sez`.
* Body frame transforms from yaw, pitch and roll: `pymap3d.body`.
* Attitude quaternions to and from yaw, pitch and roll: `quaternion2ypr()`, `ypr2quaternion()`.
* Quaternion math: `quaternion_multiply()`, `quaternion_divide()`, `quaternion_conjugate()`,
  `quaternion_inverse()`, `quaternion_norm()`, `quaternion_normalize()`, `quaternion_rotate()` for vectors,
  and `quaternion_interpolate()` (SLERP); and to and from rotation matrices: `quaternion2matrix()`,
  `matrix2quaternion()`.
* Yaw, pitch and roll from a rotation matrix: `matrix2ypr()`.
* Rotation matrices between ECI and ECEF: `eci2ecef_matrix()`, `ecef2eci_matrix()`.
* Rotation matrices for local frames, such as `ecef2enu_matrix()`.
* Uncertainty: rotate a covariance matrix between ECEF, local and body axes with `rotate_covariance()`,
  and get the ENU covariance from azimuth, elevation and range errors with `aer2enu_covariance()`.
* Karney's geodesic algorithms: `geodesic_inverse()`, `geodesic_direct()`, `geodesic_line()` and
  `geodesic_area()` in `pymap3d.karney`. The first two accept arrays, and are more accurate and faster
  than `vdist()` for large arrays.
* Arrays of observers and times in `azel2radec()` and `radec2azel()`, with one of each per direction.
* Lines of sight from ECEF positions, for arrays too: where a ray meets the ellipsoid or a constant
  altitude above it, `ray_intersection()`; whether the Earth is between two points, `line_of_sight()`;
  the horizon of an observer, also at an altitude such as the top of the atmosphere, `horizon()`;
  and the lowest point of a line, `tangent_point()`.
* Speed and direction over the ground of the point below a satellite or aircraft:
  `ground_track_velocity()`.
* Orbit axes (LVLH: forward, right, down) from position and velocity: `ecef2lvlh_matrix()`,
  `lvlh2ecef_matrix()`.
* Orbit axes aligned with the velocity (VNB: velocity, normal, binormal): `ecef2vnb_matrix()`,
  `vnb2ecef_matrix()`.
* Point where a signal reflects off the ellipsoid, such as sun glint: `reflection_point()`.
* Paths of two or more points: `path_length()`, `path_points()` for positions and headings along it,
  and `path_nearest()` for the distance to it.
* Distance along a path and to its right or left, and back to geodetic coordinates: `geodetic2path()`,
  `path2geodetic()`.
* Altitude in all of these functions for paths, with distances in three dimensions: `alts`.
* Leave out the points of a path that its shape doesn't need, also in three dimensions:
  `path_simplify()`.
* When two moving objects are nearest to each other, and how near: `closest_approach()`.
* Latitude and longitude from and to text in degrees, minutes and seconds: `text2geodetic()`,
  `geodetic2text()`.
* Local coordinates with a fixed origin and azimuth: `LocalFrame`, also found from points that are known
  in both local and geodetic coordinates: `LocalFrame.fit()`. The scale can be found too, such as for a 3D
  model made from photos.
* Wrap and subtract angles, and convert azimuths to angles counterclockwise from east: `wrap180()`,
  `wrap360()`, `angle_difference()`, `azimuth2polar()`, `polar2azimuth()`.
* Points along a geodesic from a heading, and around a small circle or ellipse, like Matlab:
  `track1()`, `scircle1()`, `scircle2()`, `ellipse1()`.
* Crossings of two geodesics, of a geodesic and a circle, and of two circles, on the ellipsoid:
  `gcxgc()`, `gcxsc()`, `scxsc()`.
* Atmospheric refraction of light and radio waves: `apparent_elevation()` and `true_elevation()` for
  stars, satellites and objects in the atmosphere, and the `atmosphere` option of `lookAtSpheroid()`.
* Vectors from NED to ECEF: `ned2ecefv()`.
* Dilution of precision (GDOP, PDOP, HDOP, VDOP, TDOP) from satellite directions: `dop()`.
* Height of the geoid, to convert to and from height above mean sea level: `Geoid`. It reads an EGM84,
  EGM96 or EGM2008 file that you download.
* Radius of curvature at a latitude in the direction of an azimuth: `directional()` in `pymap3d.rcurve`.
* Area of a cell of a latitude/longitude grid, like Matlab: `areaquad()`.
* n-vector distance, interpolation, mean, intersection and cross-track distance.
* `delta_ut1`, `xp` and `yp` Earth orientation parameters for the pure-Python ECI functions.
* The ECI functions work without NumPy.
* Command-line interface: `python -m pymap3d -h`.
* Type annotations are available to type checkers (`py.typed`).
* API documentation: parameters and results of all functions, sources of equations, equations and figures.

### Fixed

* `geodetic2conformal()`: an array with a latitude of 90 degrees gave a single 90 instead of an array.
  Errors of up to a millimeter near the poles.
* `lookAtSpheroid()`: an observer at zero altitude gave NaN for about half of the directions toward the
  ground, from rounding.
* `eci2aer()`: accepts the ellipsoid, `ell`, like `aer2eci()`.
* `departure()`: takes the shorter way around across the 180 degree meridian.
* `geoc2geod()`: a term had the wrong sign, which gave errors up to 36 meters near the surface of Earth.
* `conformal2geodetic()`, `isometric2geodetic()`, `geodetic2rectifying()` and `rectifying2geodetic()`:
  errors for flat planets, up to 2 km for Saturn. The rectifying latitudes of Saturn are still off by
  up to 1 meter.
* `azel2radec()` and `radec2azel()` without Astropy: wrong results for an observer exactly at a pole, and
  sometimes NaN for the zenith.
* Latitudes of 90 degrees in float32 gave -90 degrees, or about -1000 for `geodetic2isometric()`.
* `spherical2geodetic()`: integer overflow for int32 input. `geodetic2spherical()`: errors of
  centimeters within a meter of the poles.
* Time strings with a UTC offset, or not in ISO 8601 format, work with Astropy too.
* A missing time (NaT) in pandas times with a time zone, in a list, or by itself gives NaN.
* `ecef2eci()` accepts pandas and xarray positions with Astropy.
* `datetime2sidereal()` accepts an array of times without Astropy.
* `vreckon()`: never ended for some float32 arrays.
* `loxodrome_direct()`: latitude above 90 degrees for a line over a pole, and infinite longitude for a line
  from a pole. Latitude now decreases beyond the pole. Longitude is NaN, except due north or south.
* `loxodrome_inverse()`: NaN azimuth for two points at the same pole.
* `nvector2geodetic()`: errors of centimeters within a few meters of the poles.
* Lists are accepted in radians by `departure()`, `meanm()`, `meridian_arc()`, `loxodrome_direct()`,
  `anglesep()` and `anglesep_meeus()`.
* Lists are accepted by the latitude functions in radians, the NED, NWU, SEZ and DCA functions, `enu2aer()`, `geoc2geod()`,
  `datetime2sidereal()` and the n-vector distances. They gave a `TypeError`.
* The command-line interface works with Python 3.9.
* Missing times (NaT) give NaN with older versions of Astropy too.
* `ecef2geodetic()`: latitude error that grew with altitude, tens of meters at GNSS altitude.
* `ecef2geodetic()`: NaN near the center of the Earth on 32-bit ARM, from rounding.
* `ecef2geodetic()`: integer overflow that gave NaN for int32 input.
* `vdist()`: identical or nearly antipodal pairs no longer affect other pairs in the same array.
* `vdist()`: nearly antipodal points, which had errors up to 66 km in distance and 80 degrees in azimuth.
  Karney's method is used for these. For opposite points on the equator, the path is now over a pole,
  which is shorter, instead of along the equator. Nothing is logged for these points any more.
* `geocentric2geodetic()`, `geodetic2authalic()`, `authalic2geodetic()` and `rsphere.eqavol()`: errors
  of millimeters to centimeters, and more for flatter planets.
* `ecef2geodetic()`: latitude error for points thousands of kilometers below the surface, about 1 cm for
  Earth and about 100 meters for Uranus.
* `ecef2geodetic()` and the functions that use it, and the pure-Python ECI functions, accept scalars
  mixed with arrays.
* `loxodrome_direct()`: longitude error for azimuths very close to, but not exactly, due east or west,
  up to hundreds of meters per 1000 km. `loxodrome_inverse()` had errors of centimeters.
* `azel2radec()` and `radec2azel()` without Astropy: right ascension and declination are J2000, as with
  Astropy, instead of the equinox of date. The difference was about 0.3 degrees in 2026.
  Annual aberration, up to 21 arcseconds, is still neglected.
* `meanm()`: wrong latitude when a scalar latitude was used with an array of longitudes.
* `vdist()`, `vreckon()` and `enu2aer()` no longer modify input arrays.
* `loxodrome_inverse()`: takes the shorter way around across the 180 degree meridian.
* `lookAtSpheroid()`: uses the selected ellipsoid throughout.
* `anglesep_meeus()` and `haversine()`: precision for very small angles.
* `str2dt()`: `datetime64` values of any unit become `datetime`.
* `str2dt()`: ISO 8601 strings no longer require python-dateutil.

### Performance

* `import pymap3d` no longer imports Astropy, which is loaded when first needed.
* Functions for paths, lines of sight, orbit axes and uncertainty are loaded when first used.
* The pure-Python ECI transforms are vectorized.
* `geodesic_inverse()` and `geodesic_direct()` don't use NumPy for single points, which is slower.
