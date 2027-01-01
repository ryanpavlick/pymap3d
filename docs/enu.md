At an observer with geodetic latitude \(\varphi\) and longitude \(\lambda\), the difference in ECEF
position between target and observer is rotated to east, north, up:

$$\begin{bmatrix} e \\ n \\ u \end{bmatrix} =
\begin{bmatrix}
-\sin\lambda & \cos\lambda & 0 \\
-\sin\varphi \cos\lambda & -\sin\varphi \sin\lambda & \cos\varphi \\
\cos\varphi \cos\lambda & \cos\varphi \sin\lambda & \sin\varphi
\end{bmatrix}
\begin{bmatrix} x - x_0 \\ y - y_0 \\ z - z_0 \end{bmatrix}$$

`ecef2enu_matrix()` gives this matrix. Its inverse is its transpose. Up is perpendicular to the ellipsoid,
so the line down does not pass exactly through the center of the Earth.

Source: [Navipedia, Transformations between ECEF and ENU coordinates](https://gssc.esa.int/navipedia/index.php/Transformations_between_ECEF_and_ENU_coordinates)
