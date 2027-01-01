![Between New York and Moscow, the geodesic goes up to 65 degrees latitude and is shorter than the loxodrome, which is at constant heading](figures/geodesic_loxodrome.svg)

*The geodesic is the shortest path. A loxodrome (`pymap3d.lox`) has the same heading all the way, and is longer.*

These functions are accurate to nanometers for Earth, and always find a solution, unlike Vincenty's method.
