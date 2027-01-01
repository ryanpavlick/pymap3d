One radius can't replace an ellipsoid. Choose the sphere that keeps what matters: for an ellipsoid with
semi-axes \(a\) and \(b\),

| Function | Keeps | Radius |
|---|---|---|
| `eqavol()` | volume | \(\sqrt[3]{a^2 b}\) |
| `authalic()` | surface area | \(a \sqrt{q_p / 2}\), with \(q_p\) of `pymap3d.latitude` |
| `rectifying()` | length of the meridians | about \(\left(\frac{a^{3/2} + b^{3/2}}{2}\right)^{2/3}\) |
| `triaxial()` | mean of the three axes | \(\frac{2a + b}{3}\), or the geometric mean |
| `biaxial()` | mean of the two axes | \(\frac{a + b}{2}\), or the geometric mean |

`euler()` is the radius of curvature halfway between two points, in their direction. `curve()` is a mean of the
two radii of curvature at a latitude.
