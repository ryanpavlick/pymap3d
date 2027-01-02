![Azimuth is the angle from north towards east, elevation the angle above the horizontal, slant range the straight distance](figures/aer.svg)

With position \((e, n, u)\) and velocity \((\dot e, \dot n, \dot u)\) from the observer, horizontal distance
\(r = \sqrt{e^2 + n^2}\) and slant range \(\rho = \sqrt{r^2 + u^2}\):

$$\dot\rho = \frac{e \dot e + n \dot n + u \dot u}{\rho}, \qquad \dot a = \frac{n \dot e - e \dot n}{r^2}$$

$$\dot\varepsilon = \frac{r \dot u - u \dot r}{\rho^2}, \qquad \dot r = \frac{e \dot e + n \dot n}{r}$$

Azimuth turns very fast if a target passes nearly overhead, and its rate is undefined at the zenith.

The observer's axes rotate with the Earth, so a satellite's velocity in ECI or TEME has to be converted
with `pymap3d.eci.eci2ecef_state()` or `pymap3d.eci.teme2ecef_state()` first.
