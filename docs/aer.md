![Azimuth is the angle from north towards east, elevation the angle above the horizontal, slant range the straight distance](figures/aer.svg)

With azimuth \(a\), elevation \(\varepsilon\) and slant range \(\rho\):

$$e = \rho \cos\varepsilon \sin a, \qquad n = \rho \cos\varepsilon \cos a, \qquad u = \rho \sin\varepsilon$$

`pymap3d.rates` has the rates of change of these. `pymap3d.enu` has the rest of the way, to ECEF.
