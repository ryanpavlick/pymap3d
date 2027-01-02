An ECEF position \(x\) in ITRF2020 at epoch \(t\) is, in another version,

$$x' = x + T + D\,x + R \times x, \qquad P(t) = P(2015) + \dot P\,(t - 2015)$$

with translation \(T\), scale \(D\), small rotation \(R\), and each of these 7 parameters \(P\) changing linearly. Conversions between
two other versions go through ITRF2020. Rotations are in the position vector convention.

| WGS84 version | same as | agreement |
|---|---|---|
| G2296 | ITRF2020 | 1 cm |
| G2139 | ITRF2014 | 1 cm |
| G1762, G1674 | ITRF2008 | 1 cm |
| G1150 | ITRF2000 | 2 cm |
| G873 | ITRF94 | 10 cm |
| G730 | ITRF92 | 20 cm |

**Plates.** Coordinates of a point on the ground change with time, since plates move by centimeters per year:

$$\dot x = \omega \times x + \dot o$$

with the rotation \(\omega\) of the plate and the origin rate bias \(\dot o\) of the model. Only the horizontal part is used.
To find where a point was at another time, give `itrf2itrf()` the velocity and both epochs:

```python
velocity = pymap3d.plate_velocity(x, y, z, "North America")
pymap3d.itrf2itrf(x, y, z, "ITRF2020", "ITRF2014", 2026.5, velocity, 2010.0)
```

National datums such as NAD83 and ETRS89 aren't included: use pyproj.
