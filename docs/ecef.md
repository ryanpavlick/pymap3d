From geodetic latitude \(\varphi\), longitude \(\lambda\) and altitude \(h\), on an ellipsoid with semi-axes
\(a\) and \(b\):

$$N = \frac{a^2}{\sqrt{a^2 \cos^2\varphi + b^2 \sin^2\varphi}}$$

$$x = (N + h) \cos\varphi \cos\lambda, \qquad y = (N + h) \cos\varphi \sin\lambda, \qquad
z = \left(\frac{b^2}{a^2} N + h\right) \sin\varphi$$

There is no simple formula for the way back. `ecef2geodetic()` starts from You's solution, and improves it
with Newton's method.

Source: [Navipedia, Ellipsoidal and Cartesian coordinates conversion](https://gssc.esa.int/navipedia/index.php/Ellipsoidal_and_Cartesian_Coordinates_Conversion)
