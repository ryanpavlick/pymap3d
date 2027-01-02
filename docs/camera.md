![Side view of a camera, terrain, and a line of sight that is followed to three assumed heights, each nearer to where it meets the terrain](figures/camera_terrain.svg)

*Finding where a pixel is on the ground: the height of the terrain below each point is the next assumed height.*

With \(x\) to the right of the image, \(y\) down and \(z\) forward from the lens, a point is seen at \(a = x/z\), \(b = y/z\)
from the optical axis. The lens moves that, with \(q = a^2 + b^2\), to

$$a' = a\,\frac{1 + k_1 q + k_2 q^2 + k_3 q^3}{1 + k_4 q + k_5 q^2 + k_6 q^3} + 2 p_1 a b + p_2 (q + 2 a^2)$$

$$b' = b\,\frac{1 + k_1 q + k_2 q^2 + k_3 q^3}{1 + k_4 q + k_5 q^2 + k_6 q^3} + p_1 (q + 2 b^2) + 2 p_2 a b$$

and the pixel is \(f_x a' + c_x\), \(f_y b' + c_y\). `pixel2camera()` solves this for \(a\) and \(b\) by Newton's method, so both
functions are the exact inverse of each other.

Far from the axis, \(a'\) may get smaller again. Points there would seem to be in the image although the camera can't see
them, so `camera2pixel()` gives NaN.

If only the horizontal field of view \(\theta\) of an image with \(w\) columns is known, \(f_x = f_y = \frac{w}{2} / \tan\frac{\theta}{2}\)
and \(c_x = \frac{w - 1}{2}\) are a good start. The same works for \(c_y\).

## From a pixel to the ground

`yaw`, `pitch` and `roll` are those of the camera, not of the aircraft. With a pitch of -90° it looks straight down, and the top of
the image is in the direction of yaw.

```python
import pymap3d as pm

# where the pixel looks
right, down, forward = pm.pixel2camera(px, py, fx, fy, cx, cy)
north, east, below = pm.body2ned(forward, right, down, yaw, pitch, roll)
u, v, w = pm.ned2ecefv(north, east, below, lat0, lon0)

# where that meets the ground at a height of 200 meters above the ellipsoid
x0, y0, z0 = pm.geodetic2ecef(lat0, lon0, h0)
x, y, z, distance = pm.ray_intersection(x0, y0, z0, u, v, w, 200)
lat, lon, alt = pm.ecef2geodetic(x, y, z)
```

If the height is wrong by \(\Delta h\), the position is wrong by \(\Delta h / \tan\delta\) for a camera that looks \(\delta\) below the
horizontal: the same as the error of the height at 45°, and almost 6 times that at 10°.

## With terrain

PyMap3D doesn't read terrain models. With any function `terrain(lat, lon)` that gives the height of the ground, this looks up
the height where the ray lands, and tries again with it:

```python
def ground_position(x0, y0, z0, u, v, w, terrain, alt=0.0):
    for _ in range(50):
        x, y, z, _ = pm.ray_intersection(x0, y0, z0, u, v, w, alt)
        lat, lon, _ = pm.ecef2geodetic(x, y, z)
        height = terrain(lat, lon)
        if abs(height - alt) < 0.01:
            return lat, lon, height
        alt = height
    return nan, nan, nan
```

Start with a height near that of the target. Some things to look out for:

* It settles if the ground is less steep than the line of sight. Toward a steep slope or cliff it may not.
* It can find a point behind a hill that is in the way. To be certain, follow the ray in steps shorter than the detail of the terrain,
  and stop at the first one below the ground.
* Most terrain models give height above sea level. Add the height of the geoid to get altitude above the ellipsoid: `pymap3d.geoid`.

## From the ground to a pixel

This needs no terrain, since the altitude of the point is known:

```python
north, east, below = pm.geodetic2ned(lat, lon, alt, lat0, lon0, h0)
forward, right, down = pm.ned2body(north, east, below, yaw, pitch, roll)
px, py = pm.camera2pixel(right, down, forward, fx, fy, cx, cy)
```
