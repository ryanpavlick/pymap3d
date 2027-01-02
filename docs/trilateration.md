![Circles around three stations with the measured ranges meet at the target](figures/trilateration.svg)

`pymap3d.trilateration.trilaterate()` finds a position from distances, and `pymap3d.triangulation.triangulate()` from directions.
What it is called depends on the field:

| You have | Also called | Use |
|---|---|---|
| distances to three or more stations | trilateration, multilateration, ranging | `trilaterate(lat0, lon0, h0, srange)` |
| times that a signal arrives at four or more stations | TDOA, hyperbolic positioning, MLAT | `srange = time * 299792458`, `offset=True` |
| distances to a target of known altitude | | `alt=altitude`, with one station less |
| pseudoranges from four or more satellites | GPS/GNSS single point positioning | `offset=True` |

**Arrival times.** When the signal was sent isn't known, so each range has the same error \(b\), which is found too. Times can
be counted from any moment that is the same for all stations, but subtract the first one from times that are counted from
1970 or 1980, which lose too many digits:

```python
first = arrival_times.min()
lat, lon, alt, error, miss = pymap3d.trilaterate(
    site_lats, site_lons, site_alts, (arrival_times - first) * 299792458, offset=True
)
sent = first + error / 299792458  # time that the signal was sent
```

**Equations.** With stations at \(p_i\) and ranges \(\rho_i\), the position \(x\) and error \(b\) have the least

$$\sum_i \left(\rho_i - |x - p_i| - b\right)^2$$

Differences of \(|x - p_i|^2 = (\rho_i - b)^2\) between stations are linear in \(x\) and \(b\), which gives one position on each side
of the plane of the stations to start from. Least squares improves both.

**Two positions.** Stations on a plane can't tell which side of it a target is on. For stations on the ground, the result is
the higher position. Use `near` if the target is below them, or if a position with three ranges, or four times, isn't the expected one.
One more station usually settles it.

**Targets on the ground.** Stations on the ground give the altitude of a target poorly, unless it is nearly above one of them. For
ranges with errors of 10 m, the altitude can be off by hundreds of meters although `miss` is small. Give `alt` if it is known, for
example for vehicles:

```python
lat, lon, alt, _, miss = pymap3d.trilaterate(site_lats, site_lons, site_alts, distances, alt=250)
```

An error of `alt` matters little for a target at about the height of the stations. Two stations are enough with `near`, which chooses
between the two places where the circles around them cross.

**Uncertainty.** The directions of the stations as seen from the target tell how errors of the ranges affect the position. For
`offset=True`, use `pymap3d.covariance.dop()`. It overstates the uncertainty of plain distances, which have no common error to find. For those,
with independent errors of `sigma` meters:

```python
east, north, up = pymap3d.aer2enu(az, el, 1)  # directions of the stations
unit = numpy.stack((east, north, up), axis=1)
cov = sigma**2 * numpy.linalg.inv(unit.T @ unit)  # covariance in ENU. Leave out up if alt is given
```
