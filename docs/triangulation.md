![Three lines of sight that nearly meet, and the point with the least squared distances to them](figures/triangulation.svg)

Observer \(i\) at \(p_i\) sees the target in the direction of the unit vector \(d_i\), both in ECEF. The squared distance
of a point \(x\) from that line is \(|(I - d_i d_i^T)(x - p_i)|^2\). The sum for all observers is least where

$$\sum_i (I - d_i d_i^T)\, x = \sum_i (I - d_i d_i^T)\, p_i$$

An angle error moves a line more at long range, so the nearest observers should count more if their angles have the same error.
This result doesn't weight them. Lines that are almost parallel give a position that is uncertain along them, even if `miss` is small.

`pymap3d.refraction.true_elevation()` removes the bending by the atmosphere from measured elevations.

## Resection

![An observer sees three landmarks. The angles between them put the observer on two circles, which cross there](figures/resection.svg)

An observer who measures the angle between two landmarks is on a circle through both. Two angles between three landmarks
give two circles, which cross at a landmark and at the observer. `pymap3d.triangulation.resection()` starts from that on a flat map, and then
minimizes the squared differences of all directions with the azimuths of geodesics.

If all landmarks and the observer are on one circle, the two circles are the same, and the position can't be found. Choose
landmarks so that the one in the middle is nearest, or so that the observer is inside their triangle.

Landmarks thousands of kilometers apart can have a second position with the same angles, which may be the one found.
