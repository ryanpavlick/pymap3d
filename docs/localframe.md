With the rotation matrix \(R\) from local axes to ECEF, and the origin \(p_0\) in ECEF, a point at \(x\) on the local map is at

$$p = p_0 + R\,x$$

`LocalFrame.fit()` finds the \(R\) and \(p_0\) with the least \(\sum_i |p_0 + R\,x_i - p_i|^2\). The mean of the points then agrees exactly,
so only the rotation is left to find. With \(a_i\) and \(b_i\) the local and geodetic positions relative to their means,

* if z is up (`level=True`), the turn \(\theta\) about it has \(\tan\theta = \sum (a_x b_y - a_y b_x) / \sum (a_x b_x + a_y b_y)\).
* otherwise, \(R = U D V^T\) from the singular value decomposition \(U S V^T = \sum b_i a_i^T\), where
  \(D = \mathrm{diag}(1, 1, \pm 1)\) makes it a rotation and not a mirror image.

With `scale=True`, local lengths are multiplied by a factor \(s\) that is found too, for a 3D model whose size isn't known, such
as from photos: \(p = p_0 + s R\,x\), with \(s = \sum b_i \cdot R\,a_i / \sum |a_i|^2\). This is also called a similarity or Helmert
transformation, or the method of Umeyama. `frame.scale` is the length of a local unit in meters.

```python
frame, miss = pymap3d.LocalFrame.fit(x, y, z, lat, lon, h, level=False, scale=True)
```

Local z is the height above a flat plane, not above the ellipsoid. The ground falls below the plane by about 8 cm at 1 km from the
origin, and 8 m at 10 km.

```python
site = pymap3d.LocalFrame(42, -82, 200)
site.local2geodetic(10e3, 0, 0)[2]  # 207.8 m
```
