ECI axes point to the same stars all the time. Here they are those of the year 2000 (J2000, or GCRS with Astropy). ECEF
axes rotate with the Earth. Without Astropy, the rotation between them is

$$r_\text{ECEF} = W\, R_z(\theta)\, N\, P\, r_\text{ECI}$$

where \(P\) is precession and \(N\) nutation, the slow motions of the Earth's axis, \(\theta\) is apparent sidereal
time, and \(W\) is polar motion.

![The error grows from 0 in 2000 to between 17 and 43 km in 2030](figures/earth_orientation.svg)

*Sidereal time alone is not enough: this is the error without precession and nutation.*

Velocity needs the rotation rate \(\omega\) of the Earth too. In ECEF axes, with \(R\) the rotation above,

$$v_\text{ECEF} = R\, v_\text{ECI} - \omega \times r_\text{ECEF}$$

TEME, the axes of SGP4 satellite positions, needs only mean sidereal time and polar motion:
\(r_\text{ECEF} = W\, R_z(\theta_\text{mean})\, r_\text{TEME}\).

Sources: Vallado (2013), Fundamentals of Astrodynamics and Applications;
[Vallado et al. (2006)](https://doi.org/10.2514/6.2006-6753), for TEME
