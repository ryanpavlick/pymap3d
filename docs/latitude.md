![Geodetic latitude is the angle between the vertical and the equator, geocentric and parametric latitude are angles at the center](figures/latitude_definitions.svg)

*Flattening is exaggerated. Geodetic latitude, on maps and from GPS, is the angle of the vertical. Parametric
latitude is that of the point moved parallel to the axis onto a sphere.*

The others make a sphere keep one property of the ellipsoid: authalic latitude keeps area, rectifying latitude
distance along a meridian, and conformal latitude angles.

![Differences are zero at the equator and poles, and largest at 45 degrees: about 6 arcminutes for parametric, 8 for authalic, 9 for rectifying, 12 for geocentric and conformal latitude](figures/latitudes.svg)

With geodetic latitude \(\varphi\) and eccentricity \(e\):

| Latitude | Equation | Snyder (1987) |
|---|---|---|
| geocentric, on the surface | \(\tan\varphi_g = (1 - e^2) \tan\varphi\) | 3-28 |
| parametric | \(\tan\eta = \sqrt{1 - e^2} \tan\varphi\) | 3-31 |
| isometric | \(\psi = \ln\left[\tan\left(\frac{\pi}{4} + \frac{\varphi}{2}\right) \left(\frac{1 - e\sin\varphi}{1 + e\sin\varphi}\right)^{e/2}\right]\) | 3-7 |
| conformal | \(\chi = 2\arctan e^{\psi} - \frac{\pi}{2}\), where this \(e\) is 2.718… | 3-1 |
| authalic | \(\sin\beta = q / q_p\), where \(q = (1 - e^2)\left[\frac{\sin\varphi}{1 - e^2\sin^2\varphi} + \frac{1}{e}\operatorname{artanh}(e\sin\varphi)\right]\), and \(q_p\) is \(q\) at the pole | 3-11, 3-12 |
| rectifying | \(\mu = \frac{\pi}{2} \frac{M}{M_p}\), where \(M\) is the distance from the equator, and \(M_p\) that of the pole | 3-20 |
