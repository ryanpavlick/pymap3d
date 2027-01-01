![Error ellipses of a sensor: narrow and along the line of sight nearby, wide across it far away](figures/measurement.svg)

*The same errors in angle and range make a different ellipse at each distance.*

If a vector is rotated by a matrix \(M\), its covariance \(C\) becomes \(M C M^T\). `rotate_covariance()` does this
with any matrix of this package, such as `pymap3d.enu.ecef2enu_matrix()`.

![Satellites spread over the sky give a PDOP of 2.0, and satellites that are all in the south-west 7.5](figures/sky.svg)

*Dilution of precision is lower if the satellites are spread over the sky. North is up, and the zenith is the center.*

With a row \((e_i, n_i, u_i, 1)\) of \(G\) for each satellite, where \(e_i, n_i, u_i\) is the direction to it,

$$Q = (G^T G)^{-1}$$

$$\text{HDOP} = \sqrt{Q_{11} + Q_{22}}, \quad \text{VDOP} = \sqrt{Q_{33}}, \quad \text{TDOP} = \sqrt{Q_{44}}$$

$$\text{PDOP} = \sqrt{Q_{11} + Q_{22} + Q_{33}}, \quad \text{GDOP} = \sqrt{Q_{11} + Q_{22} + Q_{33} + Q_{44}}$$

Source: [Navipedia, Positioning error](https://gssc.esa.int/navipedia/index.php/Positioning_Error)
