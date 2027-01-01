Thanks to those who contributed code and ideas, including:

* @ryanpavlick
  * auxiliary latitudes (`latitude`), radii of curvature (`rcurve`) and auxiliary spheres (`rsphere`),
    loxodromes (`lox`), `track2()`, and line of sight to the ground (`los`)
  * geodesics with Karney's method (`karney`), and tracks, circles, paths, crossings and areas on the ellipsoid
    (`tracks`, `paths`, `crossings`, `area`)
  * n-vectors (`nvector`), and downrange, crossrange, above coordinates (`dca`)
  * local and body axes, quaternions and orbit axes (`nwu`, `sez`, `body`, `quaternion`, `lvlh`)
  * ECI without Astropy: precession, nutation and polar motion (`earth_orientation`), TEME, and conversion of velocity
    and acceleration
  * geometry of the horizon, limb and reflections (`los`), and atmospheric refraction (`refraction`)
  * uncertainty and dilution of precision (`covariance`), and geoid height (`geoid`)
  * array support, accuracy and speed of existing functions, type annotations, tests, and the API documentation
* @aldebaran1 (robustness)
* @cchuravy (Ellipsoid parameters)
* @jprMesh (more conversion functions)
* @Fil (docs)
* @SamuelMarks (docs)
* @Yozh2 (numerous ellipsoids and tests)
* @anthonymerx, @benmccann, @binggao1230, @jdhruv555, @loaff123, @Nezhinskiy, @raidwaleed, @starkbbk, @yonitenna
  (fixes and tests)
