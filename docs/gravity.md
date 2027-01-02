The potential of gravity of a rotating ellipsoid with mass \(GM\), semi-major axis \(a\) and rotation rate \(\omega\) has an exact
formula in ellipsoidal coordinates \(u, \beta\), with \(E = \sqrt{a^2 - b^2}\):

$$U = \frac{GM}{E}\arctan\frac{E}{u} + \frac{\omega^2 a^2}{2}\,\frac{q}{q_0}\left(\sin^2\beta - \frac13\right)
+ \frac{\omega^2}{2}(u^2 + E^2)\cos^2\beta$$

$$q = \frac12\left[\left(1 + 3\frac{u^2}{E^2}\right)\arctan\frac{E}{u} - 3\frac{u}{E}\right]$$

and \(q_0\) is \(q\) at the surface, \(u = b\). Gravity is the gradient of \(U\): 9.7803 m/s² at the equator and 9.8322 m/s² at the
poles, for WGS84.

Geopotential altitude is the difference of potential from the surface, in units of standard gravity \(g_0 = 9.80665\) m/s²:

$$H = \frac{U_0 - U(h)}{g_0}$$

| altitude | geopotential altitude at the equator | latitude 45° | pole |
|---|---|---|---|
| 10 km | 9.957 km | 9.984 km | 10.010 km |
| 100 km | 98.182 km | 98.446 km | 98.713 km |
