"""
PyMap3D provides coordinate transforms and geodesy functions with a similar API
to the Matlab Mapping Toolbox, but was of course independently derived.

The default units of all functions are:

* distance: meters
* angles: degrees. Use radians with ``deg=False``.
* time: ``datetime.datetime`` in UTC

These functions may be used with any planetary body, provided the appropriate
reference ellipsoid is defined. The default ellipsoid is WGS84.

Most functions accept scalar float or NumPy arrays.

Other languages
---------------

Companion packages exist for:

* Matlab / GNU Octave: [Matmap3D](https://github.com/geospace-code/matmap3d)
* Fortran: [Maptran3D](https://github.com/geospace-code/maptran3d)
* Rust: [map_3d](https://github.com/gberrante/map_3d)
* C++: [cppmap3d](https://github.com/ClancyWalters/cppmap3d)
"""

__version__ = "3.2.0"

from typing import TYPE_CHECKING

from .aer import aer2ecef, aer2geodetic, ecef2aer, geodetic2aer
from .body import (
    bodyaer2ecef,
    bodyaer2geodetic,
    ecef2bodyaer,
    geodetic2bodyaer,
    body2ecef,
    body2ecefv,
    body2enu,
    body2enu_matrix,
    body2geodetic,
    body2ned,
    body2ned_matrix,
    body2nwu,
    body2nwu_matrix,
    body2sez,
    body2sez_matrix,
    body_matrix,
    ecef2body,
    ecef2bodyv,
    enu2body,
    enu2body_matrix,
    geodetic2body,
    ned2body,
    matrix2ypr,
    ned2body_matrix,
    nwu2body,
    nwu2body_matrix,
    sez2body,
    sez2body_matrix,
)
from .dca import (
    enu2dca,
    dca2enu,
    dca2ned,
    ned2dca,
    ecef2dca,
    dca2ecef,
    geodetic2dca,
    dca2geodetic,
    aer2dca,
    dca2aer,
)

from .ecef import (
    ecef2enu,
    ecef2enuv,
    ground_track_velocity,
    ecef2geodetic,
    eci2geodetic,
    enu2ecef,
    enu2uvw,
    geodetic2ecef,
    geodetic2eci,
    uvw2enu,
)
from .ellipsoid import Ellipsoid
from .enu import (
    aer2enu,
    enu2aer,
    enu2geodetic,
    geodetic2enu,
    enu2ecefv,
    ecef2enu_matrix,
    enu2ecef_matrix,
)
from .ned import (
    aer2ned,
    ecef2ned,
    ecef2nedv,
    ned2ecefv,
    ecef2ned_matrix,
    geodetic2ned,
    ned2ecef_matrix,
    ned2aer,
    ned2ecef,
    ned2geodetic,
)
from .nwu import (
    aer2nwu,
    ecef2nwu,
    ecef2nwuv,
    ecef2nwu_matrix,
    geodetic2nwu,
    nwu2aer,
    nwu2ecef,
    nwu2ecefv,
    nwu2ecef_matrix,
    nwu2geodetic,
)
from .sez import (
    aer2sez,
    ecef2sez,
    ecef2sezv,
    ecef2sez_matrix,
    geodetic2sez,
    sez2aer,
    sez2ecef,
    sez2ecefv,
    sez2ecef_matrix,
    sez2geodetic,
)
from .sidereal import datetime2sidereal, greenwichsrt
from .spherical import geodetic2spherical, spherical2geodetic
from .timeconv import str2dt

from .latitude import (
    geodetic2isometric,
    isometric2geodetic,
    geodetic2rectifying,
    rectifying2geodetic,
    geodetic2conformal,
    conformal2geodetic,
    geodetic2parametric,
    parametric2geodetic,
    geodetic2geocentric,
    geocentric2geodetic,
    geodetic2authalic,
    authalic2geodetic,
    geod2geoc,
    geoc2geod,
)

from .nvector import (
    geodetic2nvector,
    nvector2geodetic,
    ecef2nvector,
    nvector2ecef,
    nvector_distance,
    nvector_interpolate,
    nvector_mean,
    nvector_cross_track_distance,
    nvector_intersection,
)

from .rcurve import parallel, meridian, transverse, directional, geocentric_radius

if TYPE_CHECKING:
    from .angles import angle_difference, azimuth2polar, polar2azimuth, wrap180, wrap360
    from .area import areaquad
    from .covariance import aer2enu_covariance, dop, rotate_covariance
    from .crossings import gcxgc, gcxsc, scxsc
    from .geoid import Geoid
    from .localframe import LocalFrame
    from .los import horizon, line_of_sight, ray_intersection, reflection_point, tangent_point
    from .lvlh import ecef2lvlh_matrix, ecef2vnb_matrix, lvlh2ecef_matrix, vnb2ecef_matrix
    from .paths import (
        geodetic2path,
        path2geodetic,
        path_length,
        path_nearest,
        path_points,
        path_simplify,
    )
    from .quaternion import (
        matrix2quaternion,
        quaternion2matrix,
        quaternion2ypr,
        quaternion_conjugate,
        quaternion_divide,
        quaternion_interpolate,
        quaternion_inverse,
        quaternion_multiply,
        quaternion_norm,
        quaternion_normalize,
        quaternion_rotate,
        ypr2quaternion,
    )
    from .gravity import altitude2geopotential, geopotential2altitude, normal_gravity
    from .itrf import itrf2itrf, plate_velocity
    from .jacobian import (
        aer2ecef_jacobian,
        aer2enu_jacobian,
        ecef2aer_jacobian,
        ecef2geodetic_jacobian,
        enu2aer_jacobian,
        geodetic2ecef_jacobian,
    )
    from .polygons import (
        path_in_polygon,
        path_polygon_crossings,
        path_polygon_distance,
        point_in_polygon,
    )
    from .triangulation import resection, triangulate
    from .trilateration import trilaterate
    from .utm import geodetic2utm, utm2geodetic, utm_zone
    from .navigation import earth_rate, transport_rate
    from .gpstime import gps2utc, utc2gps
    from .rates import aer2ecef_state, aer2enu_state, ecef2aer_state, enu2aer_state
    from .camera import camera2pixel, pixel2camera
    from .encounters import closest_approach
    from .signals import signal_path
    from .text import geodetic2text, text2geodetic
    from .refraction import apparent_elevation, true_elevation
    from .tracks import ellipse1, scircle1, scircle2, track1

# These are imported when first used, so that importing PyMap3D is fast
_LAZY = {
    "wrap180": "angles",
    "wrap360": "angles",
    "angle_difference": "angles",
    "azimuth2polar": "angles",
    "polar2azimuth": "angles",
    "areaquad": "area",
    "aer2enu_covariance": "covariance",
    "dop": "covariance",
    "rotate_covariance": "covariance",
    "gcxgc": "crossings",
    "gcxsc": "crossings",
    "scxsc": "crossings",
    "Geoid": "geoid",
    "LocalFrame": "localframe",
    "horizon": "los",
    "line_of_sight": "los",
    "ray_intersection": "los",
    "reflection_point": "los",
    "tangent_point": "los",
    "ecef2lvlh_matrix": "lvlh",
    "ecef2vnb_matrix": "lvlh",
    "lvlh2ecef_matrix": "lvlh",
    "vnb2ecef_matrix": "lvlh",
    "path_length": "paths",
    "path_nearest": "paths",
    "path_points": "paths",
    "path_simplify": "paths",
    "geodetic2path": "paths",
    "path2geodetic": "paths",
    "quaternion2ypr": "quaternion",
    "ypr2quaternion": "quaternion",
    "quaternion2matrix": "quaternion",
    "matrix2quaternion": "quaternion",
    "quaternion_multiply": "quaternion",
    "quaternion_divide": "quaternion",
    "quaternion_conjugate": "quaternion",
    "quaternion_inverse": "quaternion",
    "quaternion_norm": "quaternion",
    "quaternion_normalize": "quaternion",
    "quaternion_rotate": "quaternion",
    "quaternion_interpolate": "quaternion",
    "enu2aer_state": "rates",
    "aer2enu_state": "rates",
    "ecef2aer_state": "rates",
    "aer2ecef_state": "rates",
    "apparent_elevation": "refraction",
    "true_elevation": "refraction",
    "camera2pixel": "camera",
    "pixel2camera": "camera",
    "closest_approach": "encounters",
    "resection": "triangulation",
    "signal_path": "signals",
    "geodetic2text": "text",
    "text2geodetic": "text",
    "ellipse1": "tracks",
    "scircle1": "tracks",
    "scircle2": "tracks",
    "track1": "tracks",
    "triangulate": "triangulation",
    "trilaterate": "trilateration",
    "geodetic2utm": "utm",
    "utm2geodetic": "utm",
    "utm_zone": "utm",
    "earth_rate": "navigation",
    "transport_rate": "navigation",
    "utc2gps": "gpstime",
    "gps2utc": "gpstime",
    "point_in_polygon": "polygons",
    "path_in_polygon": "polygons",
    "path_polygon_crossings": "polygons",
    "path_polygon_distance": "polygons",
    "itrf2itrf": "itrf",
    "plate_velocity": "itrf",
    "normal_gravity": "gravity",
    "altitude2geopotential": "gravity",
    "geopotential2altitude": "gravity",
    "geodetic2ecef_jacobian": "jacobian",
    "ecef2geodetic_jacobian": "jacobian",
    "aer2enu_jacobian": "jacobian",
    "enu2aer_jacobian": "jacobian",
    "aer2ecef_jacobian": "jacobian",
    "ecef2aer_jacobian": "jacobian",
}

__all__ = [
    "aer2ecef",
    "aer2geodetic",
    "ecef2aer",
    "geodetic2aer",
    "enu2aer_state",
    "aer2enu_state",
    "ecef2aer_state",
    "aer2ecef_state",
    "areaquad",
    "track1",
    "gcxgc",
    "gcxsc",
    "scxsc",
    "scircle1",
    "scircle2",
    "ellipse1",
    "ray_intersection",
    "line_of_sight",
    "horizon",
    "tangent_point",
    "reflection_point",
    "camera2pixel",
    "pixel2camera",
    "closest_approach",
    "resection",
    "trilaterate",
    "geodetic2utm",
    "utm2geodetic",
    "utm_zone",
    "earth_rate",
    "transport_rate",
    "utc2gps",
    "gps2utc",
    "signal_path",
    "geodetic2text",
    "text2geodetic",
    "apparent_elevation",
    "true_elevation",
    "path_length",
    "path_nearest",
    "path_points",
    "path_simplify",
    "geodetic2path",
    "path2geodetic",
    "LocalFrame",
    "wrap180",
    "wrap360",
    "angle_difference",
    "azimuth2polar",
    "polar2azimuth",
    "triangulate",
    "point_in_polygon",
    "path_in_polygon",
    "path_polygon_crossings",
    "path_polygon_distance",
    "itrf2itrf",
    "plate_velocity",
    "normal_gravity",
    "altitude2geopotential",
    "geopotential2altitude",
    "geodetic2ecef_jacobian",
    "ecef2geodetic_jacobian",
    "aer2enu_jacobian",
    "enu2aer_jacobian",
    "aer2ecef_jacobian",
    "ecef2aer_jacobian",
    "ecef2lvlh_matrix",
    "lvlh2ecef_matrix",
    "ecef2vnb_matrix",
    "vnb2ecef_matrix",
    "rotate_covariance",
    "aer2enu_covariance",
    "dop",
    "Geoid",
    "quaternion2ypr",
    "ypr2quaternion",
    "quaternion2matrix",
    "matrix2quaternion",
    "quaternion_multiply",
    "quaternion_divide",
    "quaternion_conjugate",
    "quaternion_inverse",
    "quaternion_norm",
    "quaternion_normalize",
    "quaternion_rotate",
    "quaternion_interpolate",
    "body_matrix",
    "matrix2ypr",
    "ned2body_matrix",
    "body2ned_matrix",
    "enu2body_matrix",
    "body2enu_matrix",
    "ned2body",
    "body2ned",
    "enu2body",
    "body2enu",
    "sez2body",
    "body2sez",
    "nwu2body",
    "body2nwu",
    "sez2body_matrix",
    "body2sez_matrix",
    "nwu2body_matrix",
    "body2nwu_matrix",
    "ecef2body",
    "body2ecef",
    "ecef2bodyv",
    "body2ecefv",
    "geodetic2body",
    "body2geodetic",
    "ecef2bodyaer",
    "bodyaer2ecef",
    "geodetic2bodyaer",
    "bodyaer2geodetic",
    "ecef2enu",
    "ecef2enuv",
    "ground_track_velocity",
    "ecef2geodetic",
    "eci2geodetic",
    "enu2ecef",
    "enu2uvw",
    "geodetic2ecef",
    "geodetic2eci",
    "uvw2enu",
    "Ellipsoid",
    "aer2enu",
    "enu2aer",
    "enu2geodetic",
    "enu2ecefv",
    "geodetic2enu",
    "ecef2enu_matrix",
    "enu2ecef_matrix",
    "aer2ned",
    "ecef2ned",
    "ecef2nedv",
    "ned2ecefv",
    "ecef2ned_matrix",
    "geodetic2ned",
    "ned2aer",
    "ned2ecef",
    "ned2ecef_matrix",
    "ned2geodetic",
    "aer2sez",
    "ecef2sez",
    "ecef2sezv",
    "ecef2sez_matrix",
    "geodetic2sez",
    "sez2aer",
    "sez2ecef",
    "sez2ecefv",
    "sez2ecef_matrix",
    "sez2geodetic",
    "aer2nwu",
    "ecef2nwu",
    "ecef2nwuv",
    "ecef2nwu_matrix",
    "geodetic2nwu",
    "nwu2aer",
    "nwu2ecef",
    "nwu2ecefv",
    "nwu2ecef_matrix",
    "nwu2geodetic",
    "datetime2sidereal",
    "greenwichsrt",
    "geodetic2spherical",
    "spherical2geodetic",
    "str2dt",
    "azel2radec",
    "radec2azel",
    "parallel",
    "meridian",
    "transverse",
    "directional",
    "geocentric_radius",
    "geodetic2isometric",
    "isometric2geodetic",
    "geodetic2rectifying",
    "rectifying2geodetic",
    "geodetic2conformal",
    "conformal2geodetic",
    "geodetic2parametric",
    "parametric2geodetic",
    "geodetic2geocentric",
    "geocentric2geodetic",
    "geodetic2authalic",
    "authalic2geodetic",
    "geod2geoc",
    "geoc2geod",
    "nvector2geodetic",
    "geodetic2nvector",
    "ecef2nvector",
    "nvector2ecef",
    "enu2dca",
    "dca2enu",
    "dca2ned",
    "ned2dca",
    "ecef2dca",
    "dca2ecef",
    "geodetic2dca",
    "dca2geodetic",
    "aer2dca",
    "dca2aer",
    "nvector_distance",
    "nvector_interpolate",
    "nvector_mean",
    "nvector_cross_track_distance",
    "nvector_intersection",
]


from .aer import aer2eci, eci2aer
from .azelradec import azel2radec, radec2azel
from .eci import (
    ecef2eci,
    ecef2eci_accel,
    ecef2eci_state,
    ecef2teme,
    ecef2teme_state,
    eci2ecef,
    eci2ecef_accel,
    eci2ecef_matrix,
    ecef2eci_matrix,
    eci2ecef_state,
    teme2ecef,
    teme2ecef_state,
)

__all__ += [
    "aer2eci",
    "eci2aer",
    "ecef2eci",
    "eci2ecef",
    "ecef2eci_state",
    "eci2ecef_state",
    "eci2ecef_accel",
    "eci2ecef_matrix",
    "ecef2eci_matrix",
    "ecef2eci_accel",
    "teme2ecef",
    "ecef2teme",
    "teme2ecef_state",
    "ecef2teme_state",
]


def __getattr__(name: str):
    """Import a function when it's first used"""

    if name not in _LAZY:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    from importlib import import_module

    value = getattr(import_module(f".{_LAZY[name]}", __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list:
    return sorted({*globals(), *_LAZY})
