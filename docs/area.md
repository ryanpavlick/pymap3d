![A cell of 1 by 1 degree is 12300 square kilometers at the equator, and near zero at the pole](figures/cell_area.svg)

Between latitudes \(\varphi_1\) and \(\varphi_2\), and over a difference in longitude \(\Delta\lambda\) in radians,

$$A = \frac{a^2}{2}\, \Delta\lambda\, |q(\varphi_2) - q(\varphi_1)|$$

where \(a\) is the semimajor axis, and \(q\) is that of authalic latitude, in `pymap3d.latitude`.

Source: [Snyder (1987)](https://doi.org/10.3133/pp1395), eq. 3-12
