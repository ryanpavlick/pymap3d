A signal that leaves a satellite at \(p\) arrives after the time \(\tau\). The Earth, and with it the ECEF axes, turns by
\(\omega\tau\) in that time. In the axes at the time of arrival, the place that the signal came from is

$$p' = \begin{pmatrix} \cos\omega\tau & \sin\omega\tau & 0 \\ -\sin\omega\tau & \cos\omega\tau & 0 \\ 0 & 0 & 1 \end{pmatrix} p,
\qquad c\,\tau = |p' - p_0|$$

where \(p_0\) is the receiver. Each equation needs the result of the other, so they are repeated until they agree.

To first order, the distance changes by \(\omega\,(x y_0 - y x_0) / c\). It is shorter for satellites in the east and longer
for those in the west, and doesn't change for those due north, south or overhead.

Use the corrected position for the direction too: `pymap3d.ecef2aer()`. That changes by less than 0.001° for GPS.
