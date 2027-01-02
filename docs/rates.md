![Azimuth is the angle from north towards east, elevation the angle above the horizontal, slant range the straight distance](figures/aer.svg)

With position \((e, n, u)\) and velocity \((\dot e, \dot n, \dot u)\) from the observer, horizontal distance
\(r = \sqrt{e^2 + n^2}\) and slant range \(\rho = \sqrt{r^2 + u^2}\):

$$\dot\rho = \frac{e \dot e + n \dot n + u \dot u}{\rho}, \qquad \dot a = \frac{n \dot e - e \dot n}{r^2}$$

$$\dot\varepsilon = \frac{r \dot u - u \dot r}{\rho^2}, \qquad \dot r = \frac{e \dot e + n \dot n}{r}$$

Azimuth turns very fast if a target passes nearly overhead, and its rate is undefined at the zenith.

The observer's axes rotate with the Earth, so a satellite's velocity in ECI or TEME has to be converted
with `pymap3d.eci.eci2ecef_state()` or `pymap3d.eci.teme2ecef_state()` first.

**Moving observer.** Give `velocity0`, the observer's own velocity. Besides the difference of the velocities, north and up turn
as the observer moves over the curved Earth. With its velocity \((v_e, v_n)\), latitude \(\varphi\), altitude \(h\), and
radii of curvature \(M\) and \(N\), the local axes rotate with

$$\omega_e = \frac{-v_n}{M + h}, \qquad \omega_n = \frac{v_e}{N + h}, \qquad \omega_u = \frac{v_e \tan\varphi}{N + h}$$

and \(\omega \times (e, n, u)\) is subtracted from the relative velocity. The turning of the vehicle itself isn't included.
