![A path crosses an area that has a hole. The parts inside are highlighted, and another path outside is joined to the area by the shortest line](figures/polygon.svg)

Edges are geodesics, the shortest lines between corners. On a map they are curved: halfway between two points
10° of longitude apart at latitude 50°, the geodesic is 12 km nearer to the pole than the parallel. For an edge
that follows a parallel, add points along it.

**Inside.** Seen from a point, let \(\alpha_i\) be the azimuth of corner \(i\). Going around the polygon, with
each change between -180° and 180°, the changes add up to one full turn if the point is inside, and to zero if not:

$$w = \frac{1}{360°} \sum_i (\alpha_{i+1} - \alpha_i)$$

Seen from the opposite side of the Earth the turn is in the other direction, so its sign is compared with that of
the area from `pymap3d.karney.geodesic_area()`. This works at the poles and across the 180° meridian.

A closed line divides the Earth in two areas. The inside is the smaller one.

**Crossings.** Each segment of the path is intersected with each edge that is near enough, by Newton's method on
the ellipsoid as in `pymap3d.crossings`. The middle of each part between two crossings tells if it's inside.

**Distance.** If a path doesn't meet a polygon, the shortest distance is at a corner of one of them, so it is the
least of the distances from `pymap3d.paths.path_nearest()` for all corners.

**Floor and ceiling.** With altitudes, a path may also enter and leave from below or above.

![Side view of a path that climbs over an airspace and descends into it, with the parts inside highlighted](figures/airspace.svg)
