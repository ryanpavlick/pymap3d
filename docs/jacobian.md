Each matrix \(J\) has the derivative of output \(i\) with respect to input \(j\) in row \(i\), column \(j\). For small changes,

$$\Delta y = J\,\Delta x, \qquad \Sigma_y = J\,\Sigma_x\,J^T$$

The second is `pymap3d.covariance.rotate_covariance()`, for covariance \(\Sigma\). For example, from the errors of azimuth, elevation
and range to those of an ECEF position:

```python
matrix = pymap3d.aer2ecef_jacobian(az, el, srange, lat0, lon0)
cov_ecef = pymap3d.rotate_covariance(cov_aer, matrix)
```

A change of latitude moves a point north by \(M + h\) per radian, and of longitude east by \((N + h)\cos\varphi\), with the radii of
curvature \(M\) and \(N\) from `pymap3d.rcurve`. So with the unit vectors \(\hat e, \hat n, \hat u\) in ECEF,

$$\frac{\partial(x, y, z)}{\partial(\varphi, \lambda, h)} =
\begin{bmatrix} (M + h)\,\hat n & (N + h)\cos\varphi\,\hat e & \hat u \end{bmatrix}$$

With `deg=True`, derivatives are per degree, or in degrees.
