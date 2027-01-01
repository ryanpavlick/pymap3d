Vincenty's method solves for the difference in longitude by iteration, which does not converge if the points are
nearly on opposite sides of the Earth. `vdist()` then uses the method of `pymap3d.karney` instead.
