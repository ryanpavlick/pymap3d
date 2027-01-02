"""
Draw the figures of the API documentation, with PyMap3D itself

    pip install -e .[docs]
    python scripts/make_figures.py

scripts/build_docs.py runs this too. The default output directory is "site/figures", which Git ignores.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

import pymap3d as pm
from pymap3d import latitude, rcurve, sidereal
from pymap3d.area import areaquad
from pymap3d.covariance import aer2enu_covariance, dop
from pymap3d.crossings import gcxsc
from pymap3d.los import horizon, lookAtSpheroid, reflection_point, tangent_point
from pymap3d.lox import loxodrome_direct, loxodrome_inverse
from pymap3d.lvlh import ecef2lvlh_matrix, ecef2vnb_matrix
from pymap3d.karney import geodesic_inverse
from pymap3d.paths import (
    geodetic2path,
    path2geodetic,
    path_length,
    path_nearest,
    path_points,
    path_simplify,
)
from pymap3d.polygons import path_in_polygon, path_polygon_crossings, path_polygon_distance
from pymap3d.refraction import apparent_elevation
from pymap3d.tracks import ellipse1, scircle1, track1
from pymap3d.triangulation import resection, triangulate
from pymap3d.trilateration import trilaterate
from pymap3d.utm import utm2geodetic
from pymap3d.vincenty import track2, vdist

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
YELLOW, MAGENTA = "#f2a600", "#ee7fac"
INK, GRAY, LIGHT = "#191919", "#666666", "#d9d9d9"

plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": GRAY,
        "axes.edgecolor": LIGHT,
        "axes.titlesize": 11,
        "axes.titlecolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": "#ececec",
        "xtick.color": GRAY,
        "ytick.color": GRAY,
        "lines.linewidth": 2,
        "legend.frameon": False,
        "svg.hashsalt": "pymap3d",
    }
)

WGS84 = pm.Ellipsoid.from_name("wgs84")


def arrow(ax, start, end, color=INK, text="", shift=(0, 0), width=2.0, **kwargs):
    """Arrow in a flat drawing, with text at its end"""
    ax.annotate(
        "",
        end,
        start,
        arrowprops={"arrowstyle": "-|>", "color": color, "lw": width, "shrinkA": 0, "shrinkB": 0},
    )
    if text:
        ax.text(
            end[0] + shift[0], end[1] + shift[1], text, **{"ha": "center", "va": "center"} | kwargs
        )


def arc(ax, center, radius, start, end, color=GRAY, text="", grow=1.3):
    """Arc between mathematical angles in degrees, with text at its middle"""
    t = np.radians(np.linspace(start, end, 50))
    ax.plot(center[0] + radius * np.cos(t), center[1] + radius * np.sin(t), color=color, lw=1.2)
    t = np.radians((start + end) / 2)
    ax.text(
        center[0] + grow * radius * np.cos(t),
        center[1] + grow * radius * np.sin(t),
        text,
        ha="center",
        va="center",
    )


def drawing(width=6.0, height=4.0, columns=1):
    """Axes for a drawing that is to scale and has no ticks"""
    fig, axes = plt.subplots(1, columns, figsize=(width, height))
    for ax in np.atleast_1d(axes):
        ax.set_aspect("equal")
        ax.axis("off")
    return fig, axes


def space(width=5.5, height=5.0, elev=22, azim=35):
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_subplot(projection="3d")
    ax.view_init(elev, azim)
    ax.set_axis_off()
    ax.set_box_aspect((1, 1, 1))
    return fig, ax


def vector(ax, start, step, color, text="", size=1.12, **kwargs):
    ax.quiver(*start, *step, color=color, lw=2, arrow_length_ratio=0.12, **kwargs)
    if text:
        ax.text(*(np.add(start, np.multiply(size, step))), text, ha="center", va="center")


def axes_ecef():
    """ECEF axes, and the local axes at a point"""
    fig, ax = space()
    r = WGS84.semimajor_axis
    line = np.linspace(-180, 180, 181)
    for lat in range(-60, 61, 30):
        ax.plot(
            *(np.array(pm.geodetic2ecef(0 * line + lat, line, 0 * line)) / r), color=LIGHT, lw=0.8
        )
    line = np.linspace(-90, 90, 91)
    for lon in range(0, 360, 30):
        ax.plot(
            *(np.array(pm.geodetic2ecef(line, 0 * line + lon, 0 * line)) / r), color=LIGHT, lw=0.8
        )
    for step, text in zip(np.eye(3) * 1.45, ("x", "y", "z")):
        vector(ax, (0, 0, 0), step, GRAY, text)
    lat, lon = 40, 50
    p = np.array(pm.geodetic2ecef(lat, lon, 0)) / r
    ax.plot(*zip((0, 0, 0), p), color=INK, lw=1, ls=":")
    for enu, color, text in (
        ((0.6, 0, 0), BLUE, "east"),
        ((0, 0.6, 0), ORANGE, "north"),
        ((0, 0, 0.6), AQUA, "up"),
    ):
        vector(ax, p, pm.enu2uvw(*enu, lat, lon), color, text, 1.25)
    ax.scatter(*p, color=INK, s=25)
    ax.set(xlim=(-0.8, 1.2), ylim=(-0.8, 1.2), zlim=(-0.8, 1.2))
    return fig


def aer():
    """Azimuth, elevation and slant range"""
    fig, ax = space(elev=28, azim=-115)
    az, el, srange = 50, 35, 1.3
    e, n, u = pm.aer2enu(az, el, srange)
    for step, text in zip(np.eye(3), ("east", "north", "up")):
        vector(ax, (0, 0, 0), step, GRAY, text)
    vector(ax, (0, 0, 0), (e, n, u), BLUE)
    ax.text(e * 0.72, n * 0.72, u * 0.72, "slant range  ", ha="right")
    ax.scatter(e, n, u, color=BLUE, s=40)
    ax.text(e, n, u + 0.08, "target", ha="center")
    ax.plot((0, e, e), (0, n, n), (0, 0, u), color=GRAY, lw=1, ls=":")
    a = np.linspace(0, az, 40)
    ax.plot(*pm.aer2enu(a, 0 * a, 0 * a + 0.45), color=ORANGE)
    ax.text(*pm.aer2enu(az / 2, 0, 0.62), "azimuth", ha="center", va="center")
    a = np.linspace(0, el, 40)
    ax.plot(*pm.aer2enu(0 * a + az, a, 0 * a + 0.6), color=AQUA)
    ax.text(*pm.aer2enu(az, el / 2, 0.66), " elevation", ha="left", va="center")
    ax.set(xlim=(0, 1), ylim=(0, 1), zlim=(0, 1))
    return fig


def dca():
    """Downrange and crossrange from above"""
    fig, ax = drawing(5, 4.6)
    heading = 35
    e, n = 0.45, 1.25
    dr, cr, _ = pm.enu2dca(e, n, 0, heading)
    along = np.array(pm.dca2enu(1, 0, 0, heading)[:2])
    left = np.array(pm.dca2enu(0, 1, 0, heading)[:2])
    arrow(ax, (0, 0), (0, 1.55), GRAY, "north", (0, 0.07))
    arrow(ax, (0, 0), (1.3, 0), GRAY, "east", (0.15, 0))
    arrow(ax, (0, 0), 1.75 * along, LIGHT, "heading", (0.05, 0.07))
    arrow(ax, (0, 0), dr * along, BLUE)
    arrow(ax, dr * along, (e, n), ORANGE)
    ax.text(*(0.6 * dr * along + (0.09, -0.05)), "downrange", ha="left")
    ax.text(*(dr * along + 0.5 * cr * left + (0.03, 0.06)), "crossrange", ha="left")
    ax.plot(e, n, "o", color=INK)
    ax.text(e - 0.06, n + 0.06, "target", ha="right")
    arc(ax, (0, 0), 0.42, 90, 90 - heading, text="h")
    ax.set(xlim=(-0.3, 1.6), ylim=(-0.15, 1.75))
    return fig


def body():
    """Positive yaw, pitch and roll"""
    fig, axes = drawing(8.5, 3.3, 3)
    # first and second axis of each view, as north, east, down
    views = (
        (
            "yaw, from above",
            (30, 0, 0),
            (0, 1, 0),
            (1, 0, 0),
            ("east", "north"),
            ((0, "forward (x)"), (1, "right (y)")),
        ),
        (
            "pitch, from the right",
            (0, 25, 0),
            (1, 0, 0),
            (0, 0, -1),
            ("north", "up"),
            ((0, "forward (x)"), (2, "down (z)")),
        ),
        (
            "roll, from behind",
            (0, 0, 25),
            (0, 1, 0),
            (0, 0, -1),
            ("east", "up"),
            ((1, "right (y)"), (2, "down (z)")),
        ),
    )
    for ax, (title, ypr, across, up, names, shown) in zip(axes, views):
        ax.set_title(title)
        arrow(ax, (0, 0), (1, 0), LIGHT, names[0], (0.0, -0.12))
        arrow(ax, (0, 0), (0, 1), LIGHT, names[1], (0, 0.1))
        matrix = np.array(pm.body2ned_matrix(*ypr))
        for i, text in shown:
            end = np.array((matrix[:, i] @ across, matrix[:, i] @ up))
            arrow(
                ax,
                (0, 0),
                end,
                (BLUE, ORANGE, AQUA)[i],
                text,
                0.13 * end + (0.12 * (i == 0), 0.06 * np.sign(end[1])),
            )
        ax.set(xlim=(-0.75, 1.45), ylim=(-1.25, 1.25))
    return fig


def latitude_definitions():
    """Geodetic, geocentric and parametric latitude, with the flattening exaggerated"""
    ell = pm.Ellipsoid(1.0, 0.65)
    fig, ax = drawing(5.6, 4.0)
    t = np.linspace(-8, 98, 200)
    x, _, z = pm.geodetic2ecef(t, 0 * t, 0 * t, ell)
    ax.plot(x, z, color=INK, lw=1.5)
    ax.plot(np.cos(np.radians(t)), np.sin(np.radians(t)), color=LIGHT, lw=1.2)
    arrow(ax, (0, 0), (1.45, 0), GRAY, "equator", (0.0, -0.06), width=1)
    arrow(ax, (0, 0), (0, 1.1), GRAY, "pole", (0, 0.05), width=1)
    lat = 42
    x, _, z = pm.geodetic2ecef(lat, 0, 0, ell)
    up = np.array(pm.geodetic2ecef(lat, 0, 0.42, ell))[[0, 2]]
    foot = x - z / np.tan(np.radians(lat))
    arrow(ax, (foot, 0), up, BLUE, "up", (0.05, 0.03))
    ax.plot((0, x), (0, z), color=ORANGE)
    beta = latitude.geodetic2parametric(lat, ell)
    ax.plot((0, np.cos(np.radians(beta))), (0, np.sin(np.radians(beta))), color=AQUA)
    ax.plot((x, x), (z, np.sin(np.radians(beta))), color=GRAY, lw=1, ls=":")
    arc(ax, (foot, 0), 0.16, 0, lat, BLUE)
    arc(ax, (0, 0), 0.3, 0, latitude.geodetic2geocentric(lat, 0, ell), ORANGE)
    arc(ax, (0, 0), 0.2, 0, beta, AQUA)
    ax.plot(x, z, "o", color=INK)
    for y, color, text in (
        (0.98, BLUE, "geodetic latitude"),
        (0.89, ORANGE, "geocentric latitude"),
        (0.8, AQUA, "parametric latitude"),
    ):
        ax.plot((0.98, 1.06), (y, y), color=color)
        ax.text(1.09, y, text, va="center")
    ax.set(xlim=(-0.1, 1.7), ylim=(-0.12, 1.2))
    return fig


def latitudes():
    """Auxiliary latitudes minus geodetic latitude"""
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    lat = np.linspace(0, 90, 181)
    series = (
        (latitude.geodetic2parametric(lat), BLUE, "parametric", "-"),
        (latitude.geodetic2authalic(lat), ORANGE, "authalic", "-"),
        (latitude.geodetic2rectifying(lat), AQUA, "rectifying", "-"),
        (latitude.geodetic2geocentric(lat, 0), YELLOW, "geocentric", "-"),
        (
            latitude.geodetic2conformal(lat),
            INK,
            "conformal (almost the same as geocentric)",
            (0, (1, 2)),
        ),
    )
    for values, color, name, style in series:
        ax.plot(lat, (values - lat) * 60, color=color, label=name, ls=style)
    ax.set(
        xlabel="geodetic latitude [degrees]",
        ylabel="difference [arcminutes]",
        xlim=(0, 90),
        ylim=(-12.5, 0),
    )
    ax.set_xticks(range(0, 91, 15))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.28), ncols=3)
    return fig


def radii():
    """Radii of curvature"""
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    lat = np.linspace(0, 90, 181)
    series = (
        (rcurve.transverse(lat), BLUE, "transverse, east-west: N"),
        (rcurve.directional(lat, 45), ORANGE, "directional, azimuth 45°"),
        (rcurve.meridian(lat), AQUA, "meridian, north-south: M"),
        (rcurve.geocentric_radius(lat), GRAY, "distance from the center"),
    )
    for values, color, name in series:
        ax.plot(
            lat,
            np.asarray(values) / 1e3,
            color=color,
            label=name,
            ls="--" if color == GRAY else "-",
        )
    ax.set(xlabel="geodetic latitude [degrees]", ylabel="radius [km]", xlim=(0, 90))
    ax.set_xticks(range(0, 91, 15))
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncols=2)
    return fig


def refraction():
    """Bend by elevation, and shift on the ground by off-nadir angle"""
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(8.5, 3.6), layout="constrained")
    el = np.linspace(0, 45, 300)
    for atmosphere, color in (("optical", BLUE), ("radio", ORANGE)):
        ax.plot(
            el,
            (apparent_elevation(el, atmosphere=atmosphere) - el) * 60,
            color=color,
            label=atmosphere,
        )
        tilt = np.linspace(0, 67, 300)
        where = lookAtSpheroid(0, 0, 500e3, 90, tilt)
        bent = lookAtSpheroid(0, 0, 500e3, 90, tilt, atmosphere=atmosphere)
        shift = vdist(where[0], where[1], bent[0], bent[1])[0]
        bx.plot(tilt[1:], np.asarray(shift)[1:], color=color, label=atmosphere)
    ax.set(
        xlabel="true elevation [degrees]", ylabel="bend [arcminutes]", yscale="log", xlim=(0, 45)
    )
    ax.set_title("Object in space, seen from the ground")
    bx.set(
        xlabel="angle from straight down [degrees]",
        ylabel="shift on the ground [m]",
        yscale="log",
        xlim=(0, 67),
        ylim=(0.1, None),
    )
    bx.set_title("Ground, seen from 500 km altitude")
    for a in (ax, bx):
        a.legend()
        a.yaxis.set_major_formatter("{x:g}")
    return fig


def lines_of_sight():
    """Where lines of sight meet or pass the surface, in the plane of the equator"""
    fig, ax = drawing(7.2, 4.4)
    r = WGS84.semimajor_axis

    def at(lon, alt=0.0):
        x, y, _ = pm.geodetic2ecef(0, lon, alt)
        return np.array((y, x)) / r

    t = np.linspace(-62, 62, 200)
    ax.plot(*at(t, 0 * t), color=INK, lw=1.5)
    ax.fill_between(*at(t, 0 * t), at(62)[1], color="#f4f4f4")
    alt = 2.2e6
    sat = at(-15, alt)
    other_lon, other_alt = 42, 3.6e6
    other = at(other_lon, other_alt)
    _, lon, _ = lookAtSpheroid(0, -15, alt, 90, -22)
    looked = at(lon)
    _, lon, _ = horizon(0, -15, alt, -90)
    edge = at(lon)
    p1, p2 = pm.geodetic2ecef(0, -15, alt), pm.geodetic2ecef(0, other_lon, other_alt)
    x, y, z, _ = reflection_point(*p1, *p2)
    mirror = np.array((y, x)) / r
    x, y, z, _ = tangent_point(*p1, *np.subtract(p2, p1))
    lowest = np.array((y, x)) / r
    for point, color in ((looked, BLUE), (edge, ORANGE)):
        ax.plot(*zip(sat, point), color=color)
    ax.plot(*zip(sat, mirror, other), color=AQUA)
    ax.plot(*zip(sat, other), color=YELLOW)
    for point, text, shift in (
        (sat, "satellite", (0, 0.07)),
        (other, "another satellite", (0, 0.07)),
        (looked, "lookAtSpheroid()", (-0.02, -0.08)),
        (edge, "horizon()", (-0.17, 0.03)),
        (mirror, "reflection_point()", (0.06, -0.08)),
        (lowest, "tangent_point()", (0.02, 0.07)),
    ):
        ax.plot(*point, "o", color=INK, ms=5)
        ax.text(*(point + shift), text, ha="center", va="center")
    ax.set(xlim=(-1.15, 1.35), ylim=(0.45, 1.42))
    return fig


def geodesic_loxodrome():
    """Shortest path and constant heading"""
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    start, end = (40.6, -73.8), (55.75, 37.6)
    lat, lon = track2(*start, *end, npts=200)
    short = vdist(*start, *end)[0]
    ax.plot(lon, lat, color=BLUE, label=f"geodesic, {short / 1e3:.0f} km")
    dist, az = loxodrome_inverse(*start, *end)
    lat, lon = loxodrome_direct(*start, np.linspace(0, dist, 200), az)
    ax.plot(lon, lat, color=ORANGE, label=f"loxodrome, {dist / 1e3:.0f} km at azimuth {az:.1f}°")
    for (lat0, lon0), text, align in ((start, "New York", "left"), (end, "Moscow", "right")):
        ax.plot(lon0, lat0, "o", color=INK)
        ax.text(lon0, lat0 - 3.5, text, ha=align)
    ax.set(xlabel="longitude [degrees]", ylabel="latitude [degrees]", ylim=(33, 75))
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncols=2)
    return fig


def local_map(ax):
    ax.set_aspect(1 / np.cos(np.radians(50)))
    ax.set(xlabel="longitude [degrees]", ylabel="latitude [degrees]")


def circles():
    """Small circle, ellipse, and where a track crosses the circle"""
    fig, ax = plt.subplots(figsize=(5.8, 4.6))
    lat0, lon0, radius = 50, 10, 200e3
    lat, lon = scircle1(lat0, lon0, radius)
    ax.plot(lon, lat, color=BLUE, label="scircle1(), 200 km")
    lat, lon = ellipse1(lat0, lon0, 120e3, 50e3, 60)
    ax.plot(lon, lat, color=ORANGE, label="ellipse1(), 120 by 50 km, azimuth 60°")
    lat, lon = track1(51.2, 5.6, 85, 620e3)
    ax.plot(lon, lat, color=AQUA, label="track1(), azimuth 85°")
    lat, lon = gcxsc(51.2, 5.6, 85, lat0, lon0, radius)
    ax.plot(lon, lat, "o", color=INK, ms=8, mec="white", mew=1.5, label="gcxsc()")
    ax.plot(lon0, lat0, "+", color=INK, ms=9)
    local_map(ax)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncols=2)
    return fig


def nearest():
    """Nearest point of a path"""
    fig, ax = plt.subplots(figsize=(5.8, 3.8))
    lats, lons = [49, 50.2, 49.6, 50.8], [7, 9, 11, 13.5]
    ax.plot(lons, lats, "-o", color=BLUE, label="path", mec="white", ms=8)
    for i, (lat0, lon0) in enumerate(((50.7, 7.8), (49.0, 10.2), (51.0, 11.9))):
        lat, lon, dist, along = path_nearest(lat0, lon0, lats, lons)
        ax.plot(
            (lon0, lon),
            (lat0, lat),
            color=ORANGE,
            label="" if i else "shortest distance to the path",
        )
        ax.plot(lon0, lat0, "o", color=INK)
        ax.annotate(
            f"{dist / 1e3:.0f} km, {along / 1e3:.0f} km along",
            (lon0, lat0),
            (0, 8 if lat0 > lat else -15),
            textcoords="offset points",
            ha="center",
        )
    local_map(ax)
    ax.set(xlim=(6.5, 14), ylim=(48.7, 51.35))
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncols=2)
    return fig


def path_coordinates():
    """Distance along a path and to its side"""
    fig, ax = plt.subplots(figsize=(5.8, 3.8))
    lats, lons = [49, 50.4, 49.7], [7, 9.4, 12]
    ax.plot(lons, lats, "-o", color=BLUE, label="path", mec="white", ms=8)
    points = (50.5, 7.9), (49.45, 10.3), (50.0, 13.1)
    for i, (lat0, lon0) in enumerate(points):
        along, cross = geodetic2path(lat0, lon0, lats, lons)
        lat, lon = path2geodetic(along, 0, lats, lons)
        if i == 2:
            ax.plot((lons[-1], lon), (lats[-1], lat), "--", color=BLUE, label="extended")
        ax.plot((lon0, lon), (lat0, lat), color=ORANGE, label="" if i else "distance to the side")
        ax.plot(lon0, lat0, "o", color=INK)
        ax.annotate(
            f"along {along / 1e3:.0f} km\ncross {cross / 1e3:+.0f} km",
            (lon0, lat0),
            (0, 8 if cross < 0 else -30),
            textcoords="offset points",
            ha="center",
        )
    local_map(ax)
    ax.set(xlim=(6.3, 14.2), ylim=(48.7, 51.1))
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncols=3)
    return fig


def simplify():
    """A recorded flight from the side, and the points that are kept"""
    fig, ax = plt.subplots(figsize=(5.8, 3.2))
    s = np.linspace(0, 1, 120)
    lats, lons = 50 + 0 * s, 8 + 3 * s
    alts = np.interp(s, (0, 0.2, 0.55, 0.7, 1), (300, 7500, 7500, 4000, 500))
    alts += 90 * np.sin(61 * s) * np.cos(23 * s)
    along = path_length(lats, lons) / 1e3
    keep = path_simplify(lats, lons, 200, alts=alts)
    ax.plot(along, alts / 1e3, ".", color=BLUE, ms=5, label=f"{s.size} points recorded")
    ax.plot(
        along[keep],
        alts[keep] / 1e3,
        "-o",
        color=ORANGE,
        mec="white",
        ms=8,
        label=f"{keep.sum()} points kept",
    )
    ax.set(xlabel="distance along the path [km]", ylabel="altitude [km]")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncols=2)
    return fig


def airspace():
    """A path through an airspace with a floor and a ceiling, from the side"""
    fig, ax = plt.subplots(figsize=(5.8, 3.2))
    lats, lons, alts = [50] * 4, [7.5, 8.6, 9.5, 10.5], [1500, 5500, 5500, 500]
    area = [49, 49, 51, 51], [8, 10, 10, 8]
    limits = {"alts": alts, "floor": 2000, "ceiling": 4500}
    length = path_length(lats, lons, alts=alts)[-1]
    sides = path_polygon_crossings(lats, lons, *area, alts=alts)[2] / 1e3
    ax.fill_between(sides, 2, 4.5, color=LIGHT, label="airspace", lw=0)
    for i, (a, b) in enumerate([(0, length), *zip(*path_in_polygon(lats, lons, *area, **limits))]):
        s = np.linspace(a, b, 200)
        alt = path_points(lats, lons, s, alts=alts)[3]
        color, label = ((BLUE, "path"), (ORANGE, "inside"), (ORANGE, ""))[i]
        ax.plot(s / 1e3, alt / 1e3, color=color, lw=2 if i == 0 else 4, label=label)
    along, entering, alt = path_polygon_crossings(lats, lons, *area, **limits)[2:]
    ax.plot(along / 1e3, alt / 1e3, "o", color=INK, mec="white", ms=8)
    for s, h, enters in zip(along, alt, entering):
        ax.annotate(
            "enters" if enters else "leaves",
            (s / 1e3, h / 1e3),
            (-9 if s < length / 2 else 9, 2),
            textcoords="offset points",
            ha="right" if s < length / 2 else "left",
        )
    ax.set(xlabel="distance along the path [km]", ylabel="altitude [km]", ylim=(0, 6.2))
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncols=3)
    return fig


def polygon():
    """Parts of a path inside a polygon, and the distance of another path"""
    fig, ax = plt.subplots(figsize=(6, 4.6))
    outer = [48.8, 48.6, 50.0, 51.0, 50.4], [7.5, 11.5, 12.6, 10.0, 7.2]
    hole = [49.5, 49.5, 50.1, 50.1], [9.3, 10.4, 10.4, 9.3]
    for lats, lons in (outer, hole):
        ax.fill(lons, lats, color="#eef4fc" if lats is outer[0] else "white")
        ax.plot([*lons, lons[0]], [*lats, lats[0]], color=GRAY, lw=1.2)
    poly = [*outer[0], np.nan, *hole[0]], [*outer[1], np.nan, *hole[1]]

    path = [49.2, 49.9, 50.1], [6.3, 9.9, 13.8]
    ax.plot(path[1], path[0], color=ORANGE, lw=1.5, label="path")
    for i, (start, stop) in enumerate(zip(*path_in_polygon(*path, *poly))):
        lat, lon, _ = path_points(*path, np.linspace(start, stop, 30))
        ax.plot(lon, lat, color=BLUE, lw=3.5, label="" if i else "inside the polygon")
    lat, lon, _, _ = path_polygon_crossings(*path, *poly)
    ax.plot(lon, lat, "o", color=INK, ms=7, mec="white", label="crossings")

    path = [51.3, 51.5], [10.6, 13.2]
    ax.plot(path[1], path[0], color=ORANGE, lw=1.5)
    dist, lat, lon, poly_lat, poly_lon = path_polygon_distance(*path, *poly)
    ax.plot((lon, poly_lon), (lat, poly_lat), color=AQUA, label="shortest distance")
    ax.text((lon + poly_lon) / 2 + 0.12, (lat + poly_lat) / 2 - 0.04, f"{dist / 1e3:.0f} km")
    local_map(ax)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncols=4, columnspacing=1.2)
    return fig


def camera_terrain():
    """A line of sight, followed to the height of the terrain below the last point"""
    fig, ax = plt.subplots(figsize=(5.8, 3.2))

    def terrain(x):
        return 40 + 0.33 * x + 25 * np.sin(x / 130)

    east = np.linspace(0, 2000, 300)
    ax.fill_between(east, 0, terrain(east), color=LIGHT, lw=0, label="terrain")
    top, slope = 1100, np.tan(np.radians(35))
    ax.plot((0, top / slope), (top, 0), color=BLUE, label="line of sight")
    height = 0.0
    for i in range(3):
        x = (top - height) / slope
        new = terrain(x)
        ax.plot((x, x), (height, new), ":", color=INK, lw=1.3)
        ax.plot(x, height, "o", color=ORANGE, mec="white", ms=9, label="" if i else "tries")
        ax.annotate(str(i + 1), (x, height), (-12, -11), textcoords="offset points")
        height = new
    ax.plot(0, top, "s", color=INK, ms=9, label="camera")
    ax.set(xlabel="distance [m]", ylabel="altitude [m]", xlim=(-60, 1800), ylim=(-60, 1200))
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncols=4)
    return fig


def triangulation():
    """Lines of sight from three places, seen from above"""
    fig, ax = plt.subplots(figsize=(5.8, 4.4))
    lat0, lon0 = 50, 10
    sites = np.array(((-30e3, -20e3, 0), (5e3, -32e3, 0), (38e3, -12e3, 0)))
    target = np.array((4e3, 18e3, 20e3))
    lat, lon, alt = pm.enu2geodetic(*sites.T, lat0, lon0, 0)
    az, el, _ = pm.geodetic2aer(*pm.enu2geodetic(*target, lat0, lon0, 0), lat, lon, alt)
    az = az + np.array((3, -3, 3.5))
    for i, (site, a) in enumerate(zip(sites, np.radians(az))):
        far = site[:2] + 62e3 * np.array((np.sin(a), np.cos(a)))
        ax.plot(
            *(np.array((site[:2], far)).T / 1e3),
            color=BLUE,
            lw=1.5,
            label="" if i else "line of sight",
        )
    ax.plot(*(sites[:, :2].T / 1e3), "^", color=INK, ms=9, label="observer")
    found = pm.geodetic2enu(*triangulate(lat, lon, alt, az, el)[:3], lat0, lon0, 0)
    ax.plot(
        found[0] / 1e3, found[1] / 1e3, "o", color=ORANGE, ms=9, mec="white", label="triangulate()"
    )
    ax.set_aspect("equal")
    ax.set(xlabel="east [km]", ylabel="north [km]", xlim=(-36, 44), ylim=(-36, 30))
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncols=3)
    return fig


def resection_circles():
    """An observer, three landmarks, and the circles that the angles between them give"""
    fig, ax = plt.subplots(figsize=(5.8, 4.8))
    lat0, lon0 = 50, 10
    marks = np.array(((-18e3, 9e3), (1e3, 14e3), (20e3, 4e3)))
    place = np.array((3e3, -12e3))
    lats, lons, _ = pm.enu2geodetic(*marks.T, 0, lat0, lon0, 0)
    here = pm.enu2geodetic(*place, 0, lat0, lon0, 0)
    _, directions, _ = geodesic_inverse(*here[:2], lats, lons)
    found = pm.geodetic2enu(*resection(lats, lons, directions - 30)[:2], 0, lat0, lon0, 0)
    for i in (0, 1):
        # the center is at the same distance from the landmarks and the observer
        a, b = marks[i], marks[i + 1]
        center = np.linalg.solve(
            2 * np.array((b - a, place - a)), (b @ b - a @ a, place @ place - a @ a)
        )
        radius = np.linalg.norm(a - center)
        turn = np.linspace(0, 2 * np.pi, 200)
        ax.plot(
            (center[0] + radius * np.cos(turn)) / 1e3,
            (center[1] + radius * np.sin(turn)) / 1e3,
            "--",
            color=GRAY,
            lw=1.2,
            label="" if i else "same angle",
        )
    for i, mark in enumerate(marks):
        line = np.array((found[:2], mark)).T / 1e3
        ax.plot(*line, color=BLUE, lw=1.5, label="" if i else "direction")
    ax.plot(*(marks.T / 1e3), "^", color=INK, ms=9, label="landmark")
    ax.plot(
        found[0] / 1e3, found[1] / 1e3, "o", color=ORANGE, ms=9, mec="white", label="resection()"
    )
    ax.set_aspect("equal")
    ax.set(xlabel="east [km]", ylabel="north [km]")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncols=4)
    return fig


def trilateration():
    """Circles around three stations, which meet at the target"""
    fig, ax = plt.subplots(figsize=(5.8, 4.8))
    lat0, lon0 = 50, 10
    sites = np.array(((-20e3, -8e3, 0), (22e3, -14e3, 0), (6e3, 24e3, 0)))
    target = np.array((3e3, 2e3, 200))
    lat, lon, alt = pm.enu2geodetic(*sites.T, lat0, lon0, 0)
    srange = np.linalg.norm(sites - target, axis=1)
    found = pm.geodetic2enu(*trilaterate(lat, lon, alt, srange)[:3], lat0, lon0, 0)
    turn = np.linspace(0, 2 * np.pi, 200)
    for i, (site, r) in enumerate(zip(sites, srange)):
        ax.plot(
            (site[0] + r * np.cos(turn)) / 1e3,
            (site[1] + r * np.sin(turn)) / 1e3,
            color=BLUE,
            lw=1.5,
            label="" if i else "measured distance",
        )
        ax.plot(*(np.array((site, target))[:, :2].T / 1e3), ":", color=GRAY, lw=1.2)
    ax.plot(*(sites[:, :2].T / 1e3), "^", color=INK, ms=9, label="station")
    ax.plot(
        found[0] / 1e3, found[1] / 1e3, "o", color=ORANGE, ms=9, mec="white", label="trilaterate()"
    )
    ax.set_aspect("equal")
    ax.set(xlabel="east [km]", ylabel="north [km]")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncols=3)
    return fig


def utm_grid():
    """Lines of the grid of a zone, on a map with straight meridians and parallels"""
    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    for i, easting in enumerate(range(100000, 1000000, 100000)):
        lat, lon = utm2geodetic(easting, np.linspace(6.2e6, 7.5e6, 100), 32)
        ax.plot(lon, lat, color=BLUE, lw=1.3, label="" if i else "UTM grid, every 100 km")
    for northing in range(6200000, 7600000, 100000):
        lat, lon = utm2geodetic(np.linspace(1e5, 9e5, 100), northing, 32)
        ax.plot(lon, lat, color=BLUE, lw=1.3)
    for i, edge in enumerate((6, 12)):
        ax.axvline(edge, color=INK, lw=1.5, label="" if i else "edge of zone 32")
    ax.axvline(9, color=ORANGE, lw=1.5, ls="--", label="middle of the zone")
    ax.set(xlabel="longitude [degrees]", ylabel="latitude [degrees]", xlim=(5, 13), ylim=(58, 66))
    ax.set_aspect(1 / np.cos(np.radians(62)))
    ax.grid(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncols=3, columnspacing=1.2)
    return fig


def orbit_axes():
    """LVLH and VNB axes on an eccentric orbit, in the plane of the orbit"""
    fig, ax = drawing(5.6, 4.4)
    a, e = 1.0, 0.45
    true = np.radians(np.linspace(0, 360, 300))
    r = a * (1 - e**2) / (1 + e * np.cos(true))
    ax.plot(r * np.cos(true), r * np.sin(true), color=LIGHT)
    ax.add_patch(plt.Circle((0, 0), 0.2, color="#eeeeee"))
    ax.text(0, 0, "Earth", ha="center", va="center")
    v = np.radians(95)
    r = a * (1 - e**2) / (1 + e * np.cos(v))
    p = np.array((r * np.cos(v), r * np.sin(v), 0))
    velocity = np.array((-np.sin(v), e + np.cos(v), 0))
    lvlh = np.array(ecef2lvlh_matrix(*(p * 1e7), *(velocity * 1e3), nadir="geocentric"))
    vnb = np.array(ecef2vnb_matrix(*(p * 1e7), *(velocity * 1e3)))
    for axis, color, text, shift in (
        (lvlh[0], BLUE, "LVLH forward", (-0.05, -0.06)),
        (lvlh[2], BLUE, "LVLH down", (0.02, -0.08)),
        (vnb[0], ORANGE, "V (velocity)", (0, 0.06)),
        (vnb[2], ORANGE, "B", (0.05, 0.05)),
    ):
        arrow(ax, p[:2], p[:2] + 0.45 * axis[:2], color, text, shift)
    ax.plot(*p[:2], "o", color=INK)
    ax.set(xlim=(-1.6, 0.85), ylim=(-0.95, 1.5))
    return fig


def earth_orientation():
    """Error from using only the daily rotation of the Earth"""
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    times = [datetime(2000, 1, 1, 12) + timedelta(days=20 * i) for i in range(550)]
    x, y, z = pm.geodetic2ecef(45, 0, 0)
    full = np.array(pm.ecef2eci(x, y, z, times, force_non_astropy=True))
    angle = np.array([sidereal.greenwichsrt(sidereal.juliandate(t)) for t in times])
    simple = np.array(
        (
            x * np.cos(angle) - y * np.sin(angle),
            x * np.sin(angle) + y * np.cos(angle),
            0 * angle + z,
        )
    )
    error = np.linalg.norm(full - simple, axis=0)
    ax.plot([t.year + t.timetuple().tm_yday / 365.25 for t in times], error / 1e3, color=BLUE)
    ax.set(xlabel="year", ylabel="distance [km]", ylim=(0, None))
    ax.set_title("ECI position of a point at 45° latitude: error if only sidereal time is used")
    return fig


def sky():
    """Satellites above a receiver, and dilution of precision"""
    fig, axes = plt.subplots(
        1, 2, figsize=(7.5, 3.9), subplot_kw={"projection": "polar"}, layout="constrained"
    )
    for ax, title, az, el in (
        (axes[0], "spread over the sky", [10, 95, 170, 260, 320, 40], [20, 35, 15, 30, 55, 80]),
        (
            axes[1],
            "all in the south-west",
            [185, 205, 225, 245, 265, 215],
            [30, 60, 20, 45, 30, 75],
        ),
    ):
        gdop, pdop, hdop, vdop, tdop = dop(az, el)
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
        ax.plot(np.radians(az), 90 - np.array(el), "o", color=BLUE, ms=9)
        ax.set_rlim(0, 90)
        ax.set_rticks([30, 60, 90], ["60°", "30°", ""])
        ax.set_thetagrids([0, 90, 180, 270], ["N", "E", "S", "W"])
        ax.set_title(f"{title}\nHDOP {hdop:.1f}, VDOP {vdop:.1f}, PDOP {pdop:.1f}")
    return fig


def cell_area():
    """Area of a grid cell"""
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    lat = np.arange(0, 90)
    ax.plot(lat + 0.5, areaquad(lat, 0, lat + 1, 1) / 1e6, color=BLUE)
    ax.set(
        xlabel="latitude of the middle of the cell [degrees]",
        ylabel="area [km²]",
        xlim=(0, 90),
        ylim=(0, None),
    )
    ax.set_xticks(range(0, 91, 15))
    ax.set_title("Cells of 1° by 1°")
    return fig


def measurement():
    """Uncertainty of a position from azimuth and range"""
    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    t = np.linspace(0, 2 * np.pi, 100)
    az = 55
    for i, srange in enumerate((2e3, 5e3, 9e3)):
        cov = np.array(aer2enu_covariance(az, 0, srange, 2, 2, 250))[:2, :2]
        e, n, _ = pm.aer2enu(az, 0, srange)
        values, vectors = np.linalg.eigh(cov)
        points = vectors @ (np.sqrt(values)[:, None] * np.array((np.cos(t), np.sin(t))))
        ax.fill(
            (e + points[0]) / 1e3,
            (n + points[1]) / 1e3,
            fc=BLUE + "40",
            ec=BLUE,
            label="" if i else "1 standard deviation",
        )
        ax.plot(e / 1e3, n / 1e3, "o", color=INK, ms=4)
    ax.plot(0, 0, "^", color=INK, ms=9)
    ax.text(0.3, -0.1, "sensor", va="center")
    ax.set_aspect("equal")
    ax.set(xlabel="east [km]", ylabel="north [km]", xlim=(-0.5, 8.5), ylim=(-0.6, 6))
    ax.set_title("Errors of 2° in azimuth and 250 m in range")
    ax.legend(loc="upper left")
    return fig


def geoid():
    """Altitude above the ellipsoid, and height above sea level"""
    fig, ax = drawing(6.2, 3.2)
    x = np.linspace(0, 10, 300)
    ground = 3.0 + 0.9 * np.exp(-((x - 6.3) ** 2) / 2.2) + 0.12 * np.sin(2.1 * x)
    sea = 1.3 + 0.35 * np.sin(0.55 * x - 0.6)
    ax.fill_between(x, 0, ground, color="#f4f4f4")
    ax.plot(x, ground, color=INK)
    ax.plot(x, sea, color=BLUE)
    ax.plot(x, 0 * x, color=ORANGE)
    ax.text(0.1, 3.3, "ground")
    ax.text(0.1, sea[0] - 0.4, "geoid (mean sea level)")
    ax.text(0.1, -0.42, "ellipsoid")
    i, j = np.searchsorted(x, (5.9, 7.3))
    both = {"arrowstyle": "<->", "color": INK, "shrinkA": 0, "shrinkB": 0}
    for k, low, high, text in (
        (i, 0, ground[i], "h"),
        (j, sea[j], ground[j], "H"),
        (j, 0, sea[j], "N"),
    ):
        ax.annotate("", (x[k], high), (x[k], low), arrowprops=both)
        ax.text(x[k] + 0.15, (low + high) / 2, text, va="center", style="italic", fontsize=12)
    ax.set(xlim=(0, 10), ylim=(-0.6, 4.3))
    return fig


FIGURES = {
    "axes": axes_ecef,
    "aer": aer,
    "dca": dca,
    "body": body,
    "latitude_definitions": latitude_definitions,
    "latitudes": latitudes,
    "radii": radii,
    "refraction": refraction,
    "lines_of_sight": lines_of_sight,
    "geodesic_loxodrome": geodesic_loxodrome,
    "circles": circles,
    "nearest": nearest,
    "path_coordinates": path_coordinates,
    "path_simplify": simplify,
    "polygon": polygon,
    "airspace": airspace,
    "camera_terrain": camera_terrain,
    "triangulation": triangulation,
    "resection": resection_circles,
    "trilateration": trilateration,
    "utm": utm_grid,
    "orbit_axes": orbit_axes,
    "earth_orientation": earth_orientation,
    "sky": sky,
    "cell_area": cell_area,
    "measurement": measurement,
    "geoid": geoid,
}


def make_figures(output: Path, suffix: str = ".svg") -> None:
    output.mkdir(parents=True, exist_ok=True)
    for name, func in FIGURES.items():
        fig = func()
        metadata = {"Date": None} if suffix == ".svg" else None
        fig.savefig(output / (name + suffix), bbox_inches="tight", metadata=metadata)
        plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Draw the figures of the API documentation")
    p.add_argument("-o", "--output", type=Path, default=Path("site/figures"))
    p.add_argument("--suffix", default=".svg", help=".svg or .png")
    args = p.parse_args()
    make_figures(args.output, args.suffix)
    print(f"Drew {len(FIGURES)} figures in {args.output.resolve()}")
