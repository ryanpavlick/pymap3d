Gyroscopes measure the rotation of a vehicle relative to the stars. To keep its attitude and velocity in north, east, down axes,
an inertial navigation system subtracts how these axes turn themselves: with the Earth, \(\omega_{ie}\), and with the motion of the vehicle over
the curved Earth, \(\omega_{en}\).

$$\omega_{ie} = \Omega \begin{pmatrix} \cos\varphi \\ 0 \\ -\sin\varphi \end{pmatrix}, \qquad
\omega_{en} = \begin{pmatrix} v_e / (N + h) \\ -v_n / (M + h) \\ -v_e \tan\varphi / (N + h) \end{pmatrix}$$

\(M\) and \(N\) are the radii of curvature `pymap3d.rcurve.meridian()` and `pymap3d.rcurve.transverse()`.
The Earth turns 15° per hour. An airplane at 250 m/s adds about 8° per hour.

Velocity changes with the specific force \(f\) that accelerometers measure, gravity \(g\), and the rotation of the axes:

$$\dot v = f + g - (2\omega_{ie} + \omega_{en}) \times v$$

```python
import numpy as np
import pymap3d as pm

earth = np.array(pm.earth_rate(np.radians(lat), deg=False))  # radians/second
transport = np.array(pm.transport_rate(np.radians(lat), alt, v[0], v[1], deg=False))
gravity = np.array((0, 0, pm.normal_gravity(lat, alt)))

acceleration = f + gravity - np.cross(2 * earth + transport, v)
```

`pymap3d.gravity.normal_gravity()` includes the centrifugal acceleration, so don't add that.
