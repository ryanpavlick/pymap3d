![Positive yaw turns forward from north to east, positive pitch lifts the nose, positive roll lowers the right wing](figures/body.svg)

With yaw \(\psi\), pitch \(\theta\) and roll \(\phi\), body axes to north, east, down is

$$R = R_z(\psi)\, R_y(\theta)\, R_x(\phi)$$

$$R_z = \begin{bmatrix} \cos\psi & -\sin\psi & 0 \\ \sin\psi & \cos\psi & 0 \\ 0 & 0 & 1 \end{bmatrix}, \quad
R_y = \begin{bmatrix} \cos\theta & 0 & \sin\theta \\ 0 & 1 & 0 \\ -\sin\theta & 0 & \cos\theta \end{bmatrix}, \quad
R_x = \begin{bmatrix} 1 & 0 & 0 \\ 0 & \cos\phi & -\sin\phi \\ 0 & \sin\phi & \cos\phi \end{bmatrix}$$

`body2ned_matrix()` gives \(R\), and `ned2body_matrix()` its transpose. Other local axes differ only in
the order and signs of their rows or columns.

`geodetic2bodyaer()` and `ecef2bodyaer()` give the direction and distance of a target as seen from a vehicle. From its
forward, right, down coordinates \((x, y, z)\), azimuth from the nose is \(\operatorname{atan2}(y, x)\), and elevation is
\(\operatorname{atan2}(-z, \sqrt{x^2 + y^2})\). For rates of change as seen from a moving vehicle, relative to north and the
horizon, see `pymap3d.rates`.
