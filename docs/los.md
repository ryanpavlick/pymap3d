![A satellite looking down to the ground, to the horizon, by reflection to another satellite, and past the Earth to it](figures/lines_of_sight.svg)

*View in the plane of the equator, from `lookAtSpheroid()`, `horizon()`, `reflection_point()` and `tangent_point()`.*

Dividing coordinates by the semi-axes turns the ellipsoid into a sphere with radius 1. A ray from \(p\) in
direction \(d\), both divided this way, then meets it at the distance \(t\) that solves

$$(d \cdot d)\, t^2 + 2 (p \cdot d)\, t + (p \cdot p) - 1 = 0$$

The smaller root is the near side. If there is no root, the ray misses. Lines are straight, except with the
`atmosphere` of `lookAtSpheroid()`, which uses `pymap3d.refraction`.
