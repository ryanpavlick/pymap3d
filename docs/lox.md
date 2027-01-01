![Between New York and Moscow, the loxodrome at a heading of 78 degrees is 8371 km, and the geodesic 7531 km](figures/geodesic_loxodrome.svg)

*A loxodrome, or rhumb line, has the same heading all the way. The geodesic (`pymap3d.karney`) is shorter.*

With isometric latitude \(\psi\) (`pymap3d.latitude`), longitude \(\lambda\), and distance \(M\) from the
equator along a meridian, the azimuth \(\alpha\) and length \(s\) are

$$\tan\alpha = \frac{\lambda_2 - \lambda_1}{\psi_2 - \psi_1}, \qquad s = \left|\frac{M_2 - M_1}{\cos\alpha}\right|$$

Near due east or west, both are close to zero, so the length is found from the radius of the parallel instead.

Sources: [Bowring (1985)](https://doi.org/10.1139/tcs-1985-0025); Deakin (2010), lecture notes
