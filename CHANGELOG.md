# Changelog

## Unreleased (`dev` branch)

Changes since version 3.2.0. The version number has not been changed yet.

### Behavior changes

Check these before upgrading from 3.2.0.

* `vreckon()` returns longitude in [-180, 180) degrees instead of [0, 360).
* `vdist()` and `vreckon()` arguments are lowercase: `lat1`, `lon1`, `lat2`, `lon2`, `rng`, `azim`.
  Calls that used `Lat1=` and similar keywords must be updated.
* `Ellipsoid` instances cannot be modified. Create a new `Ellipsoid` instead.
* `Ellipsoid.from_name()` returns the same instance each time for a given model.
* The radii of Mars, Jupiter and Io changed, so results for them change too.
  Io was in kilometers instead of meters.
* `str2dt()` accepts only ISO 8601 strings, such as `2020-01-05T10:00:00`.
  Free-form dates and lists of strings are no longer accepted.
* `ecef2geodetic()`, `vreckon()`, `lookAtSpheroid()` and `rsphere.euler()` no longer accept lists.
  Use NumPy arrays.
* `vdist()`, `vreckon()` and `geodetic2isometric()` return length-1 arrays for length-1 array input,
  instead of scalars. `lookAtSpheroid()` does so for longitude and range, but not latitude, and
  `ecef2geodetic()` now returns a scalar latitude.
* `aer2enu()` no longer raises `ValueError` for a negative slant range.
* Without Astropy, ECI, sidereal time, and azimuth/elevation to right ascension/declination results
  change, because the Earth orientation model is more accurate.
* A `UserWarning` is given if `delta_ut1`, `xp` or `yp` are passed while Astropy is used, since
  Astropy applies its own values.
* `pymap3d.eci.R3()` was removed.
* The `core` extra requires NumPy 1.21 or newer, and the `full` extra no longer installs xarray.

### Added

* ECI/ECEF position and velocity transforms: `eci2ecef_state()`, `ecef2eci_state()`.
* NWU and SEZ local frames: `pymap3d.nwu`, `pymap3d.sez`.
* Body frame transforms from yaw, pitch and roll: `pymap3d.body`.
* Rotation matrices for local frames, such as `ecef2enu_matrix()`.
* Karney's geodesic algorithms: `geodesic_inverse()`, `geodesic_direct()`, `geodesic_line()` and
  `geodesic_area()` in `pymap3d.karney`.
* n-vector distance, interpolation, mean, intersection and cross-track distance.
* `delta_ut1`, `xp` and `yp` Earth orientation parameters for the pure-Python ECI functions.
* The ECI functions work without NumPy.
* Command-line interface: `python -m pymap3d -h`.
* Type annotations are available to type checkers (`py.typed`).

### Fixed

* `ecef2geodetic()`: latitude error that grew with altitude, tens of meters at GNSS altitude.
* `ecef2geodetic()`: integer overflow that gave NaN for int32 input.
* `vdist()`: identical or nearly antipodal pairs no longer affect other pairs in the same array.
* `vdist()`, `vreckon()` and `enu2aer()` no longer modify input arrays.
* `loxodrome_inverse()`: takes the shorter way around across the 180 degree meridian.
* `lookAtSpheroid()`: uses the selected ellipsoid throughout.
* `anglesep_meeus()` and `haversine()`: precision for very small angles.
* `str2dt()`: `datetime64` values of any unit become `datetime`.

### Performance

* `import pymap3d` no longer imports Astropy, which is loaded when first needed.
* The pure-Python ECI transforms are vectorized.
