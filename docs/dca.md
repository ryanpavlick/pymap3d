![Downrange is the distance along the heading, crossrange the distance to the left of it](figures/dca.svg)

With heading \(h\), clockwise from north:

$$d = e \sin h + n \cos h, \qquad c = -e \cos h + n \sin h$$

Crossrange \(c\) is positive to the left of the heading. Above is the same as up. This is a rotation of
the axes of `pymap3d.enu` about the vertical.
