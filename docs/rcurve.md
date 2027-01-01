![Radii of curvature grow from the equator to the poles, where they are all 6400 km. The distance from the center shrinks from 6378 to 6357 km](figures/radii.svg)

With semimajor axis \(a\), eccentricity \(e\) and geodetic latitude \(\varphi\):

$$M = \frac{a (1 - e^2)}{(1 - e^2\sin^2\varphi)^{3/2}}, \qquad
N = \frac{a}{\sqrt{1 - e^2\sin^2\varphi}}, \qquad
\frac{1}{R(\alpha)} = \frac{\cos^2\alpha}{M} + \frac{\sin^2\alpha}{N}$$

\(M\) is `meridian()`, \(N\) is `transverse()`, and \(R(\alpha)\) is `directional()` at azimuth \(\alpha\)
(Euler's theorem). `parallel()` is the radius of a circle of latitude, \(N \cos\varphi\).

Source: [Snyder (1987)](https://doi.org/10.3133/pp1395), eqs. 4-18, 4-20 and 4-21
