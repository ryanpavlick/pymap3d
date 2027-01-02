![Three points, each joined to the nearest point of a path with three legs](figures/nearest.svg)

*`path_nearest()` gives the distance to the path, and how far along the path the nearest point is.*

![A path with a turn. One point is to the left of the first leg, one is to the right of the second, and one is beyond the end](figures/path_coordinates.svg)

*`geodetic2path()` gives the distance along the path, and the distance to its right (positive) or left (negative).*

## Altitude

With `alts`, altitude changes in proportion to ground distance \(s\) between two points. At altitude \(h\), the
curve is longer than on the ground, so for azimuth \(\alpha\) and radii of curvature \(M\) and \(N\) the length is

$$\int \sqrt{\cos^2\alpha \left(1 + \frac{h}{M}\right)^2 + \sin^2\alpha \left(1 + \frac{h}{N}\right)^2
+ \left(\frac{dh}{ds}\right)^2}\, ds$$

All distances along the path are then this length, as given by `path_length()` with the same altitudes.
`path_nearest()` finds the shortest straight line to this curve. `geodetic2path()` uses the nearest point on the ground
instead, so that distance to the side and height above the path are separate.

## Simplifying

![A track from the side with many points, and the few that are kept within a tolerance](figures/path_simplify.svg)

*`path_simplify()` with a tolerance of 200 meters.*

The point farthest from a straight leg is kept if it is beyond the tolerance, and the same is repeated for the legs
before and after it. Here "straight" means along the geodesic with altitude changing evenly. A straight line in ECEF
is 196 meters lower than that in the middle of 100 km, so level flight would need many points.
