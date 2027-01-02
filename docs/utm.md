**Why it is here.** Robots, drones and surveys often need latitude and longitude as UTM, and nothing else of a map library.
This is pure Python, and doesn't even need NumPy, so it works where a compiled dependency is unwelcome: small computers, new
versions of Python and platforms without prebuilt packages, and programs that have to stay small.

Use [pyproj](https://pyproj4.github.io/pyproj/) for all other projections, national grids and datums. It is also faster for
large arrays: a million points take it about 0.1 seconds, and this 0.25. The results of both agree within 0.00001 mm.

```python
easting, northing, zone, north = pymap3d.geodetic2utm(42, -82)  # 417181.9 m, 4650259.8 m, 17, True
lat, lon = pymap3d.utm2geodetic(easting, northing, zone, north)
```

Coordinates jump where a path enters another zone. Keep one zone for all of it, and one hemisphere if it crosses the equator:

```python
zone = pymap3d.utm_zone(lats[0], lons[0])
easting, northing, _, _ = pymap3d.geodetic2utm(lats, lons, zone, lats[0] >= 0)
```

![In a zone, lines of the grid and meridians are parallel only in the middle](figures/utm.svg)

**Grid north isn't true north.** East of the middle of a zone, in the northern hemisphere, the grid points to the right of true
north, by nearly \((\lambda - \lambda_0)\sin\varphi\). That is up to 2.3° at 50° latitude. Don't subtract UTM coordinates to get
an azimuth or an exact distance: use `pymap3d.karney.geodesic_inverse()`, or `pymap3d.enu.geodetic2enu()` for local coordinates.

UTM coordinates have no altitude. Keep it as it is.

## Equations

With the conformal latitude \(\varphi'\), the longitude \(\lambda\) from the middle of the zone and the third flattening \(n\),

$$\xi' = \arctan\frac{\tan\varphi'}{\cos\lambda}, \qquad \eta' = \operatorname{arsinh}\frac{\sin\lambda}{\sqrt{\tan^2\varphi' + \cos^2\lambda}}$$

$$\xi = \xi' + \sum_{j=1}^{6} \alpha_j \sin 2j\xi' \cosh 2j\eta', \qquad \eta = \eta' + \sum_{j=1}^{6} \alpha_j \cos 2j\xi' \sinh 2j\eta'$$

Easting is \(500\,000 + 0.9996 A \eta\) and northing \(0.9996 A \xi\), plus 10,000,000 in the southern hemisphere, where
\(2\pi A\) is the length of a meridian. The \(\alpha_j\) are polynomials in \(n\) to 6th order (Karney 2011, eq. 35).
